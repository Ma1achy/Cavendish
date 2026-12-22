use super::gravity::{cube_field_over_g, sphere_sample};
use super::*;
use crate::voxel::Leaf;
use crate::voxel::kernel::cube_potential;
use crate::voxel::morton;
use crate::voxel::world::{ChunkCells, ChunkKey, WorldGrid};

fn test_dims(n: usize) -> FluidDims {
    FluidDims::new(n, n, n, 0.1, Vec3::ZERO).expect("valid test dims")
}

#[test]
fn f1_hydrostatic_rest_invariance_holds_and_warm_parcel_control_moves() {
    let dims = test_dims(10);
    // Include an internal solid block to verify obstacle masks introduce zero spurious currents.
    let mut solid = vec![0u8; dims.cell_count()];
    for k in 3..5 {
        for j in 4..6 {
            for i in 4..6 {
                solid[dims.cell_idx(i, j, k)] = 1;
            }
        }
    }
    let mask = SolidMask::from_solid_cells(dims, &solid).unwrap();
    let params_f64 = FluidParams::default();
    let params_f32 = FluidParams {
        pressure_solver: PressureSolver::Multigrid {
            v_cycles: 12,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
            omega: 1.0,
        },
        ..FluidParams::default()
    };

    let dt = 0.05;
    for test_mask in [SolidMask::sealed_box(dims), mask.clone()] {
        let mut f64_grid = FluidGridF64::new(dims, params_f64, test_mask.clone()).unwrap();
        let mut f32_grid = FluidGridF32::new(dims, params_f32, test_mask).unwrap();
        for _ in 0..50 {
            let r64 = f64_grid.step(dt).unwrap();
            let r32 = f32_grid.step(dt).unwrap();
            assert_eq!(r64.max_div_after, 0.0);
            assert_eq!(r32.max_div_after, 0.0);
        }
        assert_eq!(f64_grid.max_speed(), 0.0, "f64 hydrostatic rest must have zero spurious velocity");
        assert_eq!(f32_grid.max_speed(), 0.0, "f32 hydrostatic rest must have zero spurious velocity");
    }

    // Control: 1 K warm parcel produces upward motion (max |u| > 0).
    let mut warm = FluidGridF64::new(dims, params_f64, mask).unwrap();
    warm.add_thermal_blob(Vec3::new(0.5, 0.5, 0.25), 0.16, 1.0);
    warm.step(dt).unwrap();
    assert!(warm.max_speed() > 1e-4, "warm parcel control must accelerate, got {}", warm.max_speed());
    let max_w = warm.w.iter().copied().fold(0.0_f64, f64::max);
    assert!(max_w > 1e-4, "warm parcel must induce upward +w velocity, got {max_w}");
}

#[test]
fn f2_discrete_divergence_free_projection_and_unprojected_control() {
    let dims = test_dims(16);
    let mut solid = vec![0u8; dims.cell_count()];
    for k in 6..10 {
        for j in 6..10 {
            for i in 6..10 {
                solid[dims.cell_idx(i, j, k)] = 1;
            }
        }
    }
    let mask = SolidMask::from_solid_cells(dims, &solid).unwrap();
    let dt = 0.02;

    // MGPCG on f64.
    let mut grid64 = FluidGridF64::new(dims, FluidParams::default(), mask.clone()).unwrap();
    grid64.add_thermal_blob(Vec3::new(0.8, 0.8, 0.35), 0.25, 4.0);
    // Add a non-zero compressible velocity impulse around the obstacle.
    for k in 3..5 {
        for j in 7..9 {
            for i in 3..6 {
                let idx = dims.w_idx(i, j, k);
                if mask.az[idx] > 0.0 {
                    grid64.w[idx] = 0.8;
                }
            }
        }
    }
    let rep64 = grid64.step(dt).unwrap();
    assert!(rep64.max_div_before > 1e-1, "expected large pre-projection divergence");
    assert!(rep64.max_div_after < 1e-10, "MGPCG f64 max |div u| = {} must be < 1e-10", rep64.max_div_after);

    // Multigrid V-cycle on f32 (same parameters as GPU).
    let mg_params = FluidParams {
        pressure_solver: PressureSolver::Multigrid {
            v_cycles: 12,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
            omega: 1.0,
        },
        ..FluidParams::default()
    };
    let mut grid32 = FluidGridF32::new(dims, mg_params, mask.clone()).unwrap();
    grid32.add_thermal_blob(Vec3::new(0.8, 0.8, 0.35), 0.25, 4.0);
    for k in 3..5 {
        for j in 7..9 {
            for i in 3..6 {
                let idx = dims.w_idx(i, j, k);
                if mask.az[idx] > 0.0 {
                    grid32.w[idx] = 0.8;
                }
            }
        }
    }
    let rep32 = grid32.step(dt).unwrap();
    assert!(rep32.max_div_before > 1e-1, "expected large pre-projection divergence on f32");
    assert!(
        rep32.max_div_after <= 1e-5 && rep32.max_div_after <= 1e-6 * rep32.max_div_before,
        "Multigrid f32 max |div u| = {} (before = {})",
        rep32.max_div_after,
        rep32.max_div_before
    );

    // Jacobi-PCG and RB-SOR also converge cleanly on the same compressible impulse.
    let pcg_params = FluidParams {
        pressure_solver: PressureSolver::Pcg { max_iters: 256, tol: 1e-11 },
        ..FluidParams::default()
    };
    let mut grid_pcg = FluidGridF64::new(dims, pcg_params, mask.clone()).unwrap();
    grid_pcg.add_thermal_blob(Vec3::new(0.8, 0.8, 0.35), 0.25, 4.0);
    for k in 3..5 {
        for j in 7..9 {
            for i in 3..6 {
                let idx = dims.w_idx(i, j, k);
                if mask.az[idx] > 0.0 {
                    grid_pcg.w[idx] = 0.8;
                }
            }
        }
    }
    let rep_pcg = grid_pcg.step(dt).unwrap();
    assert!(rep_pcg.max_div_before > 1e-1, "expected large pre-projection divergence on PCG");
    assert!(rep_pcg.max_div_after < 1e-10, "PCG max |div u| = {}", rep_pcg.max_div_after);

    let rbsor_params = FluidParams {
        pressure_solver: PressureSolver::RbSor { iterations: 400, omega: 1.5 },
        ..FluidParams::default()
    };
    let mut grid_rbsor = FluidGridF64::new(dims, rbsor_params, mask.clone()).unwrap();
    grid_rbsor.add_thermal_blob(Vec3::new(0.8, 0.8, 0.35), 0.25, 4.0);
    for k in 3..5 {
        for j in 7..9 {
            for i in 3..6 {
                let idx = dims.w_idx(i, j, k);
                if mask.az[idx] > 0.0 {
                    grid_rbsor.w[idx] = 0.8;
                }
            }
        }
    }
    let rep_rbsor = grid_rbsor.step(dt).unwrap();
    assert!(rep_rbsor.max_div_before > 1e-1, "expected large pre-projection divergence on RB-SOR");
    assert!(rep_rbsor.max_div_after < 1e-6, "RB-SOR max |div u| = {}", rep_rbsor.max_div_after);

    // Helmholtz hook on f64 and f32: div(u^{n+1}) == lambda * dt * p on fluid cells.
    let lambda = -0.5;
    let helm_params = FluidParams { helmholtz_lambda: lambda, ..FluidParams::default() };
    let mut grid_helm = FluidGridF64::new(dims, helm_params, mask.clone()).unwrap();
    grid_helm.add_thermal_blob(Vec3::new(0.8, 0.8, 0.35), 0.25, 4.0);
    grid_helm.step(dt).unwrap();
    let max_helm_err = grid_helm
        .div
        .iter()
        .zip(grid_helm.p.iter())
        .zip(mask.solid.iter())
        .filter(|&((_, _), &s)| s == 0)
        .map(|((&d, &p), _)| (d - lambda * dt * p).abs())
        .fold(0.0_f64, nan_max);
    assert!(max_helm_err < 1e-10, "Helmholtz f64 residual error {max_helm_err}");

    let helm_params32 = FluidParams { helmholtz_lambda: lambda, ..mg_params };
    let mut grid_helm32 = FluidGridF32::new(dims, helm_params32, mask.clone()).unwrap();
    grid_helm32.add_thermal_blob(Vec3::new(0.8, 0.8, 0.35), 0.25, 4.0);
    grid_helm32.step(dt).unwrap();
    let max_helm_err32 = grid_helm32
        .div
        .iter()
        .zip(grid_helm32.p.iter())
        .zip(mask.solid.iter())
        .filter(|&((_, _), &s)| s == 0)
        .map(|((&d, &p), _)| (f64::from(d) - lambda * dt * f64::from(p)).abs())
        .fold(0.0_f64, nan_max);
    assert!(max_helm_err32 < 1e-5, "Helmholtz f32 residual error {max_helm_err32}");

    // Paired failing control: skipping projection leaves max |div u| > 1e-2.
    let mut unproj = FluidGridF64::new(dims, FluidParams::default(), mask).unwrap();
    unproj.skip_projection_control = true;
    unproj.add_thermal_blob(Vec3::new(0.8, 0.8, 0.35), 0.25, 4.0);
    let rep_unproj = unproj.step(dt).unwrap();
    assert!(
        rep_unproj.max_div_after > 1e-2,
        "unprojected control must fail divergence bound, got {}",
        rep_unproj.max_div_after
    );
}

#[test]
fn f3_conservative_flux_scalar_mass_conservation_and_non_conservative_control() {
    let dims = test_dims(12);
    let mask = SolidMask::sealed_box(dims);
    let dt = 0.025;

    for scheme in [AdvectionScheme::TvdVanLeer, AdvectionScheme::Central] {
        let params = FluidParams { advect_scheme: scheme, ..FluidParams::default() };
        let mut grid64 = FluidGridF64::new(dims, params, mask.clone()).unwrap();
        grid64.add_thermal_blob(Vec3::new(0.45, 0.6, 0.35), 0.22, 5.0);
        let initial_mass = grid64.scalar_mass();
        assert!(initial_mass > 0.0);

        for _ in 0..50 {
            grid64.step(dt).unwrap();
        }
        let final_mass = grid64.scalar_mass();
        let rel_err = (final_mass - initial_mass).abs() / initial_mass;
        assert!(
            rel_err < 1e-12,
            "conservative flux-form ({scheme:?}) drifted by relative error {rel_err:.3e}"
        );
    }

    // f32 conservation check.
    let params32 = FluidParams {
        pressure_solver: PressureSolver::Multigrid {
            v_cycles: 8,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
            omega: 1.0,
        },
        ..FluidParams::default()
    };
    let mut grid32 = FluidGridF32::new(dims, params32, mask.clone()).unwrap();
    grid32.add_thermal_blob(Vec3::new(0.45, 0.6, 0.35), 0.22, 5.0);
    let m0_32 = grid32.scalar_mass();
    for _ in 0..50 {
        grid32.step(dt).unwrap();
    }
    let rel_err32 = (grid32.scalar_mass() - m0_32).abs() / m0_32;
    assert!(rel_err32 < 1e-5, "f32 scalar mass relative drift {rel_err32:.3e}");

    // Paired failing control: non-conservative advective form u · grad(theta) drifts.
    let bad_params = FluidParams { non_conservative_scalar_control: true, ..FluidParams::default() };
    let mut bad = FluidGridF64::new(dims, bad_params, mask).unwrap();
    bad.add_thermal_blob(Vec3::new(0.45, 0.6, 0.35), 0.22, 5.0);
    let bad_m0 = bad.scalar_mass();
    for _ in 0..50 {
        bad.step(dt).unwrap();
    }
    let bad_rel = (bad.scalar_mass() - bad_m0).abs() / bad_m0;
    assert!(bad_rel > 1e-3, "non-conservative control should drift > 1e-3, got {bad_rel:.3e}");
}

#[test]
fn f4_world_voxel_occupancy_solid_no_penetration_and_buoyancy_rise() {
    let world_grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let dims = FluidDims::new(16, 16, 16, 0.25, Vec3::ZERO).unwrap();

    // Place a 4x4x2 voxel obstacle block in Chunk(0,0,0) at cells [6..10, 6..10, 8..10].
    let mut leaves = Vec::new();
    for k in 8..10u32 {
        for j in 6..10u32 {
            for i in 6..10u32 {
                leaves.push(Leaf { key: morton::encode([i, j, k]), level: 0, count: 1, material: 0 });
            }
        }
    }
    leaves.sort_by_key(|l| l.key);
    let chunk = ChunkCells { key: ChunkKey::new(0, 0, 0), leaves, palette: vec![0] };
    let mask = SolidMask::from_world_chunks(dims, &world_grid, [&chunk]).unwrap();
    assert_eq!(mask.solid_count(), 32, "4x4x2 solid obstacle cells");

    let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask.clone()).unwrap();
    // Hot blob below the obstacle at z = 1.0 m.
    grid.add_thermal_blob(Vec3::new(2.0, 2.0, 1.0), 0.7, 3.0);
    let z0 = grid.mean_theta_z();

    let dt = 0.05;
    for _ in 0..30 {
        grid.step(dt).unwrap();
        assert_eq!(
            grid.max_solid_face_velocity(),
            0.0,
            "normal velocity across solid faces must stay exact 0.0"
        );
    }
    let z1 = grid.mean_theta_z();
    assert!(z1 > z0 + 1e-2, "hot buoyant plume must rise: z0={z0:.4}, z1={z1:.4}");

    // Control A: flipping beta sign sinks the plume instead of rising.
    let neg_beta = FluidParams { beta: -FluidParams::default().beta, ..FluidParams::default() };
    let mut sink = FluidGridF64::new(dims, neg_beta, mask).unwrap();
    sink.add_thermal_blob(Vec3::new(2.0, 2.0, 1.0), 0.7, 3.0);
    let sz0 = sink.mean_theta_z();
    for _ in 0..30 {
        sink.step(dt).unwrap();
    }
    assert!(sink.mean_theta_z() < sz0, "negative beta control must sink");

    // Control B: omitting obstacle mask permits flow through the obstacle faces.
    let empty_mask = SolidMask::sealed_box(dims);
    let mut no_obs = FluidGridF64::new(dims, FluidParams::default(), empty_mask).unwrap();
    no_obs.add_thermal_blob(Vec3::new(2.0, 2.0, 1.0), 0.7, 3.0);
    for _ in 0..30 {
        no_obs.step(dt).unwrap();
    }
    let obs_face_vel = no_obs.w[dims.w_idx(7, 7, 8)].abs();
    assert!(obs_face_vel > 1e-3, "omitting obstacle mask must allow flow through z=8 face");

    // Verify level > 0 merged leaf and negative ChunkKey mapping in from_world_chunks.
    let neg_dims = FluidDims::new(8, 8, 8, 0.25, Vec3::new(-1.0, -1.0, -1.0)).unwrap();
    // Chunk (-1, -1, -1) spans [-8.0, 0.0]^3; leaf at local cell [28, 28, 28] with level 2
    // (4x4x4 = 64 cells) spans [-1.0, 0.0]^3, covering the entire neg_dims [0..4]^3 half? No,
    // [28..32] * 0.25 - 8.0 = [-1.0, 0.0]^3, which covers cells [0..4, 0..4, 0..4] in neg_dims.
    let merged_leaf = Leaf { key: morton::encode([28, 28, 28]), level: 2, count: 1, material: 0 };
    let neg_chunk =
        ChunkCells { key: ChunkKey::new(-1, -1, -1), leaves: vec![merged_leaf], palette: vec![0] };
    let neg_mask = SolidMask::from_world_chunks(neg_dims, &world_grid, [&neg_chunk]).unwrap();
    assert_eq!(neg_mask.solid_count(), 64, "merged level-2 leaf in negative ChunkKey");
    for k in 0..4 {
        for j in 0..4 {
            for i in 0..4 {
                assert_eq!(neg_mask.solid[neg_dims.cell_idx(i, j, k)], 1);
            }
        }
    }
    assert_eq!(neg_mask.solid[neg_dims.cell_idx(4, 4, 4)], 0);
}

#[test]
fn f5_directional_cfl_check_and_validation_refuse_invalid_inputs() {
    let dims = test_dims(8);
    let mask = SolidMask::sealed_box(dims);
    let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).unwrap();

    // Set u = 1.0 m/s inside, h = 0.1 m -> u/h = 10/s.
    // dt = 0.04 s -> courant = 0.4 < 0.5 (ok); dt = 0.06 s -> courant = 0.6 >= 0.5 (err).
    grid.u[dims.u_idx(4, 4, 4)] = 1.0;
    assert!(grid.check_cfl(0.04).is_ok());
    let err = grid.step(0.06).expect_err("excessive Courant must be refused");
    assert!(matches!(err, FluidError::CflExceeded { .. }), "got {err:?}");
    let rec = grid.recommended_dt(0.4, 0.1);
    assert!(grid.check_cfl(rec).is_ok());

    // Dimension and parameter refusals.
    assert!(FluidDims::new(0, 4, 4, 0.1, Vec3::ZERO).is_err());
    assert!(FluidDims::new(4, 4, 4, 0.0, Vec3::ZERO).is_err());
    assert!(FluidDims::new(1000, 1000, 1000, 0.1, Vec3::ZERO).is_err());
    let bad_helm = FluidParams { helmholtz_lambda: 0.1, ..FluidParams::default() };
    assert!(bad_helm.validate().is_err());
    let bad_nu = FluidParams { nu: -1.0, ..FluidParams::default() };
    assert!(bad_nu.validate().is_err());
}

#[test]
fn f5_nan_propagates_through_reductions_and_check_cfl() {
    let dims = test_dims(8);
    let mask = SolidMask::sealed_box(dims);
    let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).unwrap();

    grid.u[dims.u_idx(4, 4, 4)] = f64::NAN;
    assert!(grid.max_speed().is_nan(), "max_speed must propagate NaN");
    assert!(grid.max_directional_courant(0.01).is_nan(), "courant must propagate NaN");
    assert!(grid.recommended_dt(0.4, 0.1).is_nan(), "recommended_dt must propagate NaN");
    assert!(grid.compute_divergence().is_nan(), "compute_divergence must propagate NaN");
    let err = grid.check_cfl(0.01).expect_err("NaN velocity must fail check_cfl");
    assert!(matches!(err, FluidError::CflExceeded { .. }), "got {err:?}");

    let mut solid_nan = FluidGridF64::new(dims, FluidParams::default(), SolidMask::sealed_box(dims)).unwrap();
    solid_nan.u[dims.u_idx(0, 4, 4)] = f64::NAN;
    assert!(solid_nan.max_solid_face_velocity().is_nan(), "max_solid_face_velocity must propagate NaN");

    let mut theta_nan = FluidGridF64::new(dims, FluidParams::default(), SolidMask::sealed_box(dims)).unwrap();
    theta_nan.theta[dims.cell_idx(4, 4, 4)] = f64::NAN;
    assert!(theta_nan.mean_theta_z().is_nan(), "mean_theta_z must propagate NaN");
}

fn rel_err(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs()
}

#[test]
fn hc1_isothermal_dirichlet_conduction_limit_diffusion_stability_and_ssp_rk_invariants() {
    // 1. Pure conduction limit (beta_scale = 0.0 at nominal Ra = 1e4).
    let mut cfg = HeatedCavityConfig::square(1e4, 16);
    cfg.beta_scale = 0.0;
    cfg.init_conduction_profile = false;
    cfg.steady_tol = 1e-12;
    cfg.min_time = 0.5;
    cfg.max_time = 3.0;
    let (grid, metrics) = run_heated_cavity(&cfg).unwrap();
    assert_eq!(grid.max_speed(), 0.0, "pure conduction must remain quiescent");
    for k in 0..grid.dims.nz {
        for i in 0..grid.dims.nx {
            let x_norm = (i as f64 + 0.5) / grid.dims.nx as f64;
            let expected = 0.5 - x_norm;
            let got = grid.theta[grid.dims.cell_idx(i, 0, k)];
            assert!(
                (got - expected).abs() < 1e-10,
                "conduction profile err at ({i},{k}): {got} vs {expected}"
            );
        }
    }
    assert!((metrics.nu_hot - 1.0).abs() < 1e-10, "pure conduction Nu_hot={}", metrics.nu_hot);
    assert!((metrics.nu_cold - 1.0).abs() < 1e-10, "pure conduction Nu_cold={}", metrics.nu_cold);
    // Paired failing control: zero buoyancy fails convection target (Nu > 2.0).
    assert!(metrics.nu_mean < 1.01, "zero-buoyancy control must fail convection target");

    // 2. Explicit diffusion stability limit check in check_diffusion_stability / step / recommended_dt.
    let (diff_num, diff_limit) = grid.diffusion_number(0.0005);
    assert!(diff_num < diff_limit, "diff_num={diff_num} must be < diff_limit={diff_limit}");
    assert!((diff_limit - 0.25).abs() < 1e-12, "2D slab diffusive limit must be 0.25, got {diff_limit}");
    let dt_exact = diff_limit * grid.dims.h * grid.dims.h / grid.params.kappa;
    assert!(
        matches!(grid.check_diffusion_stability(dt_exact), Err(FluidError::DiffusionLimitExceeded { .. })),
        "exact boundary diffusion == limit must be rejected"
    );
    assert!(matches!(grid.check_diffusion_stability(0.0), Err(FluidError::InvalidParams(_))));
    assert!(matches!(grid.check_diffusion_stability(-1e-4), Err(FluidError::InvalidParams(_))));
    assert!(matches!(grid.check_diffusion_stability(f64::NAN), Err(FluidError::InvalidParams(_))));
    let rec = grid.recommended_dt(0.4, 1.0);
    assert!(grid.check_cfl(rec).is_ok());
    assert!(grid.check_diffusion_stability(rec).is_ok());
    assert!(grid.recommended_dt(0.0, 1.0).is_nan());
    assert!(grid.recommended_dt(0.4, -1.0).is_nan());

    // Pr > 1 (nu > kappa): nu governs the explicit diffusive limit.
    let mut pr2_cfg = HeatedCavityConfig::square(1e3, 8);
    pr2_cfg.pr = 2.0;
    let pr2_grid = build_heated_cavity_grid(&pr2_cfg).unwrap();
    let dt_pr2_bad = 0.25 * pr2_grid.dims.h * pr2_grid.dims.h / pr2_grid.params.nu;
    assert!(matches!(
        pr2_grid.check_diffusion_stability(dt_pr2_bad),
        Err(FluidError::DiffusionLimitExceeded { .. })
    ));
    let dt_pr2_ok = 0.20 * pr2_grid.dims.h * pr2_grid.dims.h / pr2_grid.params.nu;
    assert!(pr2_grid.check_diffusion_stability(dt_pr2_ok).is_ok());

    let mut probe = build_heated_cavity_grid(&HeatedCavityConfig::square(1e3, 8)).unwrap();
    let bad_dt = 0.3 * probe.dims.h * probe.dims.h / probe.params.kappa;
    let err = probe.step(bad_dt).expect_err("excessive diffusive dt must be refused");
    assert!(matches!(err, FluidError::DiffusionLimitExceeded { .. }), "got {err:?}");

    // NaN propagation in measure_heated_cavity mid-plane maxima and diffusion_number.
    probe.u[probe.dims.u_idx(probe.dims.nx / 2, 0, 1)] = f64::NAN;
    probe.w[probe.dims.w_idx(1, 0, probe.dims.nz / 2)] = f64::NAN;
    let nan_m = measure_heated_cavity(&probe, &HeatedCavityConfig::square(1e3, 8), 0.0, 0, 0.0);
    assert!(nan_m.u_max.is_nan() && nan_m.w_max.is_nan());

    // 3. SSP-RK2 and SSP-RK3 preserve F1 hydrostatic rest, F2 divergence, F3 scalar conservation,
    // F4 solid zero velocity, and 3D diffusive limit = 0.5 / 3.
    let dims3d = test_dims(8);
    let mask3d = SolidMask::sealed_box(dims3d);
    let diff3d_params = FluidParams { nu: 1.0, kappa: 0.5, ..FluidParams::default() };
    let diff3d_grid = FluidGridF64::new(dims3d, diff3d_params, mask3d.clone()).unwrap();
    let (_, limit3d) = diff3d_grid.diffusion_number(0.001);
    assert!((limit3d - 0.5 / 3.0).abs() < 1e-12, "3D diffusive limit must be 1/6, got {limit3d}");
    let dt3d_bad = limit3d * dims3d.h * dims3d.h / diff3d_params.nu;
    assert!(matches!(
        diff3d_grid.check_diffusion_stability(dt3d_bad),
        Err(FluidError::DiffusionLimitExceeded { .. })
    ));
    let dt3d_ok = 0.15 * dims3d.h * dims3d.h / diff3d_params.nu;
    assert!(diff3d_grid.check_diffusion_stability(dt3d_ok).is_ok());

    for integrator in [TimeIntegrator::SspRk2, TimeIntegrator::SspRk3] {
        let bad_helm =
            FluidParams { helmholtz_lambda: -0.5, time_integrator: integrator, ..FluidParams::default() };
        assert!(matches!(bad_helm.validate(), Err(FluidError::InvalidParams(_))));

        let params64 = FluidParams { time_integrator: integrator, ..FluidParams::default() };
        let mut rest64 = FluidGridF64::new(dims3d, params64, mask3d.clone()).unwrap();
        for _ in 0..10 {
            let rep = rest64.step(0.02).unwrap();
            assert_eq!(rep.max_div_after, 0.0);
        }
        assert_eq!(rest64.max_speed(), 0.0);

        let mut blob64 = FluidGridF64::new(dims3d, params64, mask3d.clone()).unwrap();
        blob64.add_thermal_blob(Vec3::new(0.4, 0.4, 0.3), 0.18, 3.0);
        let m0 = blob64.scalar_mass();
        let mut last_rep64 = StepReport {
            courant: 0.0,
            max_div_before: 0.0,
            max_div_after: 0.0,
            pressure: PressureStats::default(),
        };
        for _ in 0..20 {
            last_rep64 = blob64.step(0.02).unwrap();
        }
        assert!(
            last_rep64.max_div_after < 1e-10,
            "{integrator:?} f64 max_div_after={}",
            last_rep64.max_div_after
        );
        assert_eq!(blob64.max_solid_face_velocity(), 0.0);
        let drift = (blob64.scalar_mass() - m0).abs() / m0;
        assert!(drift < 1e-12, "{integrator:?} f64 scalar drift {drift:.3e}");

        let params32 = FluidParams {
            time_integrator: integrator,
            pressure_solver: PressureSolver::Multigrid {
                v_cycles: 10,
                pre_smooth: 2,
                post_smooth: 2,
                coarsest_smooth: 24,
                omega: 1.0,
            },
            ..FluidParams::default()
        };
        let mut rest32 = FluidGridF32::new(dims3d, params32, mask3d.clone()).unwrap();
        for _ in 0..10 {
            let rep = rest32.step(0.02).unwrap();
            assert_eq!(rep.max_div_after, 0.0);
        }
        assert_eq!(rest32.max_speed(), 0.0);

        let mut blob32 = FluidGridF32::new(dims3d, params32, mask3d.clone()).unwrap();
        blob32.add_thermal_blob(Vec3::new(0.4, 0.4, 0.3), 0.18, 3.0);
        let m0_32 = blob32.scalar_mass();
        let mut last_rep32 = StepReport {
            courant: 0.0,
            max_div_before: 0.0,
            max_div_after: 0.0,
            pressure: PressureStats::default(),
        };
        for _ in 0..20 {
            last_rep32 = blob32.step(0.02).unwrap();
        }
        assert!(
            last_rep32.max_div_after <= 1e-5,
            "{integrator:?} f32 max_div_after={}",
            last_rep32.max_div_after
        );
        assert_eq!(blob32.max_solid_face_velocity(), 0.0);
        let drift32 = (blob32.scalar_mass() - m0_32).abs() / m0_32;
        assert!(drift32 < 1e-5, "{integrator:?} f32 scalar drift {drift32:.3e}");
    }
}

#[test]
fn slow_hc2_heated_cavity_ra1e3_within_one_percent_and_controls() {
    let cfg = HeatedCavityConfig::square(1e3, 32);
    let (grid, m) = run_heated_cavity(&cfg).unwrap();
    let r = de_vahl_davis_ref(1e3).unwrap();

    let e_nu = rel_err(m.nu_mean, r.nu);
    let e_u = rel_err(m.u_max, r.u_max);
    let e_w = rel_err(m.w_max, r.w_max);
    eprintln!(
        "HC2 Ra=1e3 32^2: Nu_mean={:.5} (err={:.3}%), u_max={:.4} (err={:.3}%), w_max={:.4} (err={:.3}%), \
         eb={:.2e}, asym={:.2e}, div={:.2e}, steps={}, t={:.3}",
        m.nu_mean,
        100.0 * e_nu,
        m.u_max,
        100.0 * e_u,
        m.w_max,
        100.0 * e_w,
        m.energy_balance_rel,
        m.antisymmetry_error,
        m.max_div,
        m.steps,
        m.final_time
    );

    assert!(e_nu < 0.01, "Ra=1e3 Nu_mean={} vs {} (err={:.4})", m.nu_mean, r.nu, e_nu);
    assert!(e_u < 0.01, "Ra=1e3 u_max={} vs {} (err={:.4})", m.u_max, r.u_max, e_u);
    assert!(e_w < 0.01, "Ra=1e3 w_max={} vs {} (err={:.4})", m.w_max, r.w_max, e_w);
    assert!(m.energy_balance_rel < 0.01, "energy balance rel {}", m.energy_balance_rel);
    assert!(m.antisymmetry_error < 1e-6, "antisymmetry error {}", m.antisymmetry_error);
    assert!(m.max_div < 1e-10, "max_div {}", m.max_div);

    // Nominal circulation: warm fluid rises near hot -x wall (x < L/2, w > 0) and sinks near cold +x wall.
    let k_mid = grid.dims.nz / 2;
    let w_left = grid.w[grid.dims.w_idx(4, 0, k_mid)];
    assert!(w_left > 1.0, "expected upward flow near hot -x wall, got {w_left}");

    // Control A: flipped beta (-beta) reverses circulation.
    let mut rev_cfg = HeatedCavityConfig::square(1e3, 24);
    rev_cfg.beta_scale = -1.0;
    rev_cfg.max_time = 0.2;
    let (rev_grid, _) = run_heated_cavity(&rev_cfg).unwrap();
    let w_left_rev = rev_grid.w[rev_grid.dims.w_idx(4, 0, rev_grid.dims.nz / 2)];
    assert!(w_left_rev < -1.0, "flipped beta control must reverse circulation, got {w_left_rev}");

    // Control B: wrong Ra (1e4) checked against Ra=1e3 reference fails 1% accuracy.
    let mut wrong_ra = HeatedCavityConfig::square(1e4, 24);
    wrong_ra.max_time = 0.5;
    let (_, wrong_m) = run_heated_cavity(&wrong_ra).unwrap();
    assert!(rel_err(wrong_m.nu_mean, r.nu) > 0.5, "wrong Ra control must fail 1% bound");
}

#[test]
fn slow_hc3_heated_cavity_ra1e4_within_one_percent_and_controls() {
    let cfg = HeatedCavityConfig::square(1e4, 48);
    let (_grid, m) = run_heated_cavity(&cfg).unwrap();
    let hort = hortmann_ref(1e4).unwrap();
    let dvd = de_vahl_davis_ref(1e4).unwrap();

    let e_nu = rel_err(m.nu_mean, hort.nu);
    let e_u = rel_err(m.u_max, hort.u_max);
    let e_w = rel_err(m.w_max, hort.w_max);
    eprintln!(
        "HC3 Ra=1e4 48^2: Nu_mean={:.5} (vs Hortmann {:.3}%, vs dVD {:.3}%), \
         u_max={:.4} (err={:.3}%), w_max={:.4} (err={:.3}%), eb={:.2e}, asym={:.2e}, div={:.2e}, steps={}, t={:.3}",
        m.nu_mean,
        100.0 * e_nu,
        100.0 * rel_err(m.nu_mean, dvd.nu),
        m.u_max,
        100.0 * e_u,
        m.w_max,
        100.0 * e_w,
        m.energy_balance_rel,
        m.antisymmetry_error,
        m.max_div,
        m.steps,
        m.final_time
    );

    assert!(e_nu < 0.01, "Ra=1e4 Nu_mean={} vs Hortmann {} (err={:.4})", m.nu_mean, hort.nu, e_nu);
    assert!(e_u < 0.01, "Ra=1e4 u_max={} vs Hortmann {} (err={:.4})", m.u_max, hort.u_max, e_u);
    assert!(e_w < 0.01, "Ra=1e4 w_max={} vs Hortmann {} (err={:.4})", m.w_max, hort.w_max, e_w);
    assert!(rel_err(m.nu_mean, dvd.nu) < 0.01);
    assert!(rel_err(m.u_max, dvd.u_max) < 0.01);
    assert!(rel_err(m.w_max, dvd.w_max) < 0.01);
    assert!(m.energy_balance_rel < 0.01, "energy balance rel {}", m.energy_balance_rel);
    assert!(m.antisymmetry_error < 1e-5, "antisymmetry error {}", m.antisymmetry_error);
    assert!(m.max_div < 1e-10, "max_div {}", m.max_div);

    // Control A: coarse 16x1x16 grid fails 1% accuracy at Ra = 1e4.
    let (_, coarse_m) = run_heated_cavity(&HeatedCavityConfig::square(1e4, 16)).unwrap();
    assert!(
        rel_err(coarse_m.nu_mean, hort.nu) > 0.01,
        "coarse 16^2 control must fail 1% bound, got Nu={}",
        coarse_m.nu_mean
    );

    // Control B: zero buoyancy (beta = 0) fails convection target.
    let mut cond_cfg = HeatedCavityConfig::square(1e4, 16);
    cond_cfg.beta_scale = 0.0;
    let (_, cond_m) = run_heated_cavity(&cond_cfg).unwrap();
    assert!((cond_m.nu_mean - 1.0).abs() < 1e-8 && cond_m.nu_mean < 2.0);
}

#[test]
fn hc5_temporal_convergence_ssp_rk2_and_rk3() {
    let make_grid = |integrator| {
        let mut cfg = HeatedCavityConfig::square(1e4, 16);
        cfg.time_integrator = integrator;
        cfg.init_conduction_profile = true;
        let mut grid = build_heated_cavity_grid(&cfg).unwrap();
        // Smooth perturbation to spin up nontrivial velocity/thermal transient immediately.
        for k in 0..grid.dims.nz {
            let z = (k as f64 + 0.5) / grid.dims.nz as f64;
            for i in 0..grid.dims.nx {
                let x = (i as f64 + 0.5) / grid.dims.nx as f64;
                grid.theta[grid.dims.cell_idx(i, 0, k)] +=
                    0.15 * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * z).sin();
            }
        }
        grid
    };

    // Fine-step RK3 reference over T = 0.004.
    let total_t = 0.004;
    let mut ref_grid = make_grid(TimeIntegrator::SspRk3);
    let ref_steps = 256usize;
    let ref_dt = total_t / ref_steps as f64;
    for _ in 0..ref_steps {
        ref_grid.step(ref_dt).unwrap();
    }

    let l2_err = |integrator, n_steps: usize| {
        let mut g = make_grid(integrator);
        let dt = total_t / n_steps as f64;
        for _ in 0..n_steps {
            g.step(dt).unwrap();
        }
        let mut s = 0.0;
        for (&a, &b) in g.theta.iter().zip(ref_grid.theta.iter()) {
            let d = a - b;
            s += d * d;
        }
        (s / g.theta.len() as f64).sqrt()
    };

    let e_fe_8 = l2_err(TimeIntegrator::ForwardEuler, 8);
    let e_fe_16 = l2_err(TimeIntegrator::ForwardEuler, 16);
    let e_rk2_8 = l2_err(TimeIntegrator::SspRk2, 8);
    let e_rk2_16 = l2_err(TimeIntegrator::SspRk2, 16);
    let e_rk3_8 = l2_err(TimeIntegrator::SspRk3, 8);
    let e_rk3_16 = l2_err(TimeIntegrator::SspRk3, 16);

    let ord_rk2 = (e_rk2_8 / e_rk2_16).ln() / std::f64::consts::LN_2;
    let ord_rk3 = (e_rk3_8 / e_rk3_16).ln() / std::f64::consts::LN_2;
    eprintln!(
        "HC5 temporal: FE={e_fe_16:.3e} (ratio {:.2}), RK2={e_rk2_16:.3e} (p={ord_rk2:.2}), RK3={e_rk3_16:.3e} (p={ord_rk3:.2})",
        e_fe_8 / e_fe_16
    );
    assert!(e_rk2_16 < 0.1 * e_fe_16, "RK2 must be much more accurate than FE");
    assert!(e_rk3_16 < e_rk2_16, "RK3 must improve on RK2");
    assert!(ord_rk2 > 1.8, "expected >= 2nd-order RK2 temporal convergence, got {ord_rk2:.2}");
    assert!(ord_rk3 > 2.6, "expected >= 3rd-order RK3 temporal convergence, got {ord_rk3:.2}");
}

#[test]
fn slow_hc4_heated_cavity_ra1e5_within_one_percent_and_control() {
    let cfg = HeatedCavityConfig::square(1e5, 80);
    let (_grid, m) = run_heated_cavity(&cfg).unwrap();
    let hort = hortmann_ref(1e5).unwrap();
    let dvd = de_vahl_davis_ref(1e5).unwrap();

    let e_nu = rel_err(m.nu_mean, hort.nu);
    let e_u = rel_err(m.u_max, hort.u_max);
    let e_w = rel_err(m.w_max, hort.w_max);
    eprintln!(
        "HC4 Ra=1e5 80^2: Nu_mean={:.5} (vs Hortmann {:.3}%, vs dVD {:.3}%), \
         u_max={:.4} (err={:.3}%), w_max={:.4} (err={:.3}%), eb={:.2e}, asym={:.2e}, div={:.2e}, steps={}, t={:.3}",
        m.nu_mean,
        100.0 * e_nu,
        100.0 * rel_err(m.nu_mean, dvd.nu),
        m.u_max,
        100.0 * e_u,
        m.w_max,
        100.0 * e_w,
        m.energy_balance_rel,
        m.antisymmetry_error,
        m.max_div,
        m.steps,
        m.final_time
    );

    assert!(e_nu < 0.01, "Ra=1e5 Nu_mean={} vs Hortmann {} (err={:.4})", m.nu_mean, hort.nu, e_nu);
    assert!(e_u < 0.01, "Ra=1e5 u_max={} vs Hortmann {} (err={:.4})", m.u_max, hort.u_max, e_u);
    assert!(e_w < 0.01, "Ra=1e5 w_max={} vs Hortmann {} (err={:.4})", m.w_max, hort.w_max, e_w);
    assert!(rel_err(m.nu_mean, dvd.nu) < 0.01);
    assert!(rel_err(m.u_max, dvd.u_max) < 0.01);
    assert!(rel_err(m.w_max, dvd.w_max) < 0.01);
    assert!(m.energy_balance_rel < 0.01);
    assert!(m.antisymmetry_error < 1e-4);
    assert!(m.max_div < 1e-9);

    // Paired failing control: coarse 32x1x32 grid fails 1% accuracy at Ra = 1e5.
    let (_, coarse_m) = run_heated_cavity(&HeatedCavityConfig::square(1e5, 32)).unwrap();
    assert!(
        rel_err(coarse_m.nu_mean, hort.nu) > 0.04,
        "coarse 32^2 control must fail 1% bound (> 4%), got Nu={}",
        coarse_m.nu_mean
    );
}

#[test]
fn slow_hc5_heated_cavity_ra1e3_spatial_order() {
    let dvd = de_vahl_davis_ref(1e3).unwrap();
    let (_, m16) = run_heated_cavity(&HeatedCavityConfig::square(1e3, 16)).unwrap();
    let (_, m32) = run_heated_cavity(&HeatedCavityConfig::square(1e3, 32)).unwrap();
    let (_, m64) = run_heated_cavity(&HeatedCavityConfig::square(1e3, 64)).unwrap();

    let (p_1e3, nu_extrap_1e3) = richardson_extrapolate(m16.nu_mean, m32.nu_mean, m64.nu_mean)
        .expect("monotonic convergence on Ra=1e3 16/32/64");
    eprintln!(
        "HC5 Ra=1e3 spatial: Nu16={:.5}, Nu32={:.5}, Nu64={:.5}, p={p_1e3:.3}, extrap={nu_extrap_1e3:.5} (vs dVD {:.3}%)",
        m16.nu_mean,
        m32.nu_mean,
        m64.nu_mean,
        100.0 * rel_err(nu_extrap_1e3, dvd.nu),
    );
    assert!(p_1e3 >= 1.8, "Ra=1e3 observed spatial order must be >= 1.8, got {p_1e3:.3}");
    assert!(rel_err(m64.nu_mean, dvd.nu) < 0.01);
}

#[test]
fn slow_hc5_upwind_first_order_fails_accuracy_and_order() {
    let hort = hortmann_ref(1e5).unwrap();
    let mut upw_errs = Vec::with_capacity(3);
    let mut upw_nus = Vec::with_capacity(3);
    for n in [16usize, 32, 64] {
        let mut upw_cfg = HeatedCavityConfig::square(1e5, n);
        upw_cfg.advect_scheme = AdvectionScheme::UpwindFirstOrder;
        let (_, upw_m) = run_heated_cavity(&upw_cfg).unwrap();
        upw_nus.push(upw_m.nu_mean);
        upw_errs.push((1.0 / n as f64, rel_err(upw_m.nu_mean, hort.nu)));
    }
    let upw_order = cav_validate::fitted_order(&upw_errs).unwrap_or(0.0);
    eprintln!(
        "HC5 UpwindFirstOrder control Ra=1e5: Nu16={:.5} ({:.3}%), Nu32={:.5} ({:.3}%), Nu64={:.5} ({:.3}%), order={upw_order:.3}",
        upw_nus[0],
        100.0 * upw_errs[0].1,
        upw_nus[1],
        100.0 * upw_errs[1].1,
        upw_nus[2],
        100.0 * upw_errs[2].1,
    );
    assert!(
        upw_errs[2].1 > 0.01,
        "UpwindFirstOrder 64^2 Ra=1e5 control must fail <= 1% bound, got {:.3}%",
        100.0 * upw_errs[2].1
    );
    assert!(upw_errs[2].1 > 0.01 || upw_order < 1.8, "UpwindFirstOrder must fail <= 1% accuracy or p >= 1.8");
}

cav_validate::case! {
    test: validation_slow_heated_cavity_ra1e3,
    name: "fluid.heated_cavity_ra1e3",
    subsystem: "fluid",
    slice: "S8",
    reference: Paper,
    against: "de Vahl Davis (1983) Table V at Ra = 1e3, Pr = 0.71 (32 x 1 x 32 slab)",
    unit: Relative,
    tolerance: 0.01,
    measure: {
        let (_, m) = run_heated_cavity(&HeatedCavityConfig::square(1e3, 32)).unwrap();
        let r = de_vahl_davis_ref(1e3).unwrap();
        let worst = rel_err(m.nu_mean, r.nu)
            .max(rel_err(m.u_max, r.u_max))
            .max(rel_err(m.w_max, r.w_max));
        cav_validate::Measured::Error(worst)
    },
}

cav_validate::case! {
    test: validation_slow_heated_cavity_ra1e4,
    name: "fluid.heated_cavity_ra1e4",
    subsystem: "fluid",
    slice: "S8",
    reference: Paper,
    against: "Hortmann, Peric & Scheuerer (1990) Table IV at Ra = 1e4, Pr = 0.71 (48 x 1 x 48 slab)",
    unit: Relative,
    tolerance: 0.01,
    measure: {
        let (_, m) = run_heated_cavity(&HeatedCavityConfig::square(1e4, 48)).unwrap();
        let r = hortmann_ref(1e4).unwrap();
        let worst = rel_err(m.nu_mean, r.nu)
            .max(rel_err(m.u_max, r.u_max))
            .max(rel_err(m.w_max, r.w_max));
        cav_validate::Measured::Error(worst)
    },
}

cav_validate::case! {
    test: validation_slow_heated_cavity_convergence,
    name: "fluid.heated_cavity_convergence_ra1e4",
    subsystem: "fluid",
    slice: "S8",
    reference: Paper,
    against: "Hortmann et al. (1990) Table IV Ra = 1e4 Nu = 2.24475 across 16/32/64 grids",
    unit: Relative,
    tolerance: 0.01,
    order: (2.0, 0.35),
    measure: {
        let hort = hortmann_ref(1e4).unwrap();
        let (_, m16) = run_heated_cavity(&HeatedCavityConfig::square(1e4, 16)).unwrap();
        let (_, m32) = run_heated_cavity(&HeatedCavityConfig::square(1e4, 32)).unwrap();
        let (_, m64) = run_heated_cavity(&HeatedCavityConfig::square(1e4, 64)).unwrap();

        let (p, nu_extrap) = richardson_extrapolate(m16.nu_mean, m32.nu_mean, m64.nu_mean)
            .expect("monotonic Richardson convergence on 16/32/64");
        eprintln!(
            "HC5 Ra=1e4 convergence: Nu16={:.5} ({:.3}%), Nu32={:.5} ({:.3}%), Nu64={:.5} ({:.3}%), \
             p={p:.3}, extrap={nu_extrap:.5} ({:.4}% vs Hortmann)",
            m16.nu_mean,
            100.0 * rel_err(m16.nu_mean, hort.nu),
            m32.nu_mean,
            100.0 * rel_err(m32.nu_mean, hort.nu),
            m64.nu_mean,
            100.0 * rel_err(m64.nu_mean, hort.nu),
            100.0 * rel_err(nu_extrap, hort.nu),
        );
        assert!(p >= 1.8, "expected observed order >= 1.8, got {p:.3}");
        assert!(
            rel_err(nu_extrap, hort.nu) < 0.003,
            "Richardson extrapolation {nu_extrap:.5} must lie within 0.3% of Hortmann {}",
            hort.nu
        );

        // Paired failing control: first-order upwind advection at Ra = 1e4 degrades accuracy vs
        // Central and fails <= 1% at 32^2 (full 16/32/64 UpwindFirstOrder control runs in
        // `slow_hc5_upwind_first_order_fails_accuracy_and_order`).
        let mut upw_cfg = HeatedCavityConfig::square(1e4, 32);
        upw_cfg.advect_scheme = AdvectionScheme::UpwindFirstOrder;
        let (_, upw32) = run_heated_cavity(&upw_cfg).unwrap();
        assert!(
            rel_err(upw32.nu_mean, hort.nu) > 0.01
                && rel_err(upw32.nu_mean, hort.nu) > rel_err(m32.nu_mean, hort.nu),
            "UpwindFirstOrder 32^2 control must fail <= 1% and degrade accuracy: upw={}, central={}",
            upw32.nu_mean,
            m32.nu_mean
        );

        cav_validate::Measured::Convergence(vec![
            (1.0 / 16.0, rel_err(m16.nu_mean, hort.nu)),
            (1.0 / 32.0, rel_err(m32.nu_mean, hort.nu)),
            (1.0 / 64.0, rel_err(m64.nu_mean, hort.nu)),
        ])
    },
}

#[test]
fn sb1_conservative_volume_and_com_stamping() {
    let dims = test_dims(16);
    let h3 = dims.h * dims.h * dims.h;

    let box_body = StampedBody {
        shape: BodyShape::Box { half_extents: Vec3::new(0.23, 0.31, 0.17) },
        centre: Vec3::new(0.73, 0.81, 0.77),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };
    let cyl_body = StampedBody {
        shape: BodyShape::Cylinder { radius: 0.27, half_height: 0.29 },
        centre: Vec3::new(0.79, 0.74, 0.82),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };
    let sphere_body = StampedBody {
        shape: BodyShape::Sphere { radius: 0.33 },
        centre: Vec3::new(0.76, 0.83, 0.74),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };

    // Bounds & analytic volume checks.
    for (name, body, tol) in
        [("box", box_body, 1e-13), ("cylinder", cyl_body, 1e-12), ("sphere", sphere_body, 5e-3)]
    {
        let st = stamp_bodies(dims, &[body], StampControl::None).unwrap();
        for (&fs, &vf) in st.solid_frac.iter().zip(st.mask.vol_frac.iter()) {
            assert!((0.0..=1.0).contains(&fs) && (0.0..=1.0).contains(&vf));
            assert!((fs + vf - 1.0).abs() < 1e-14);
        }
        for &a in st.mask.ax.iter().chain(st.mask.ay.iter()).chain(st.mask.az.iter()) {
            assert!((0.0..=1.0).contains(&a));
        }

        let v_analytic = body.shape.analytic_volume();
        let v_stamped = st.total_solid_volume();
        let err = rel_err(v_stamped, v_analytic);
        let com_err_h = (st.solid_centre_of_mass() - body.centre).length() / dims.h;
        eprintln!(
            "SB1 {name}: V_analytic={v_analytic:.8}, V_stamped={v_stamped:.8}, rel_err={err:.3e}, com_err/h={com_err_h:.3e}"
        );
        assert!(err < tol, "{name} volume error {err:.3e} >= {tol:.3e}");
        assert!(com_err_h < 0.05, "{name} CoM error {com_err_h:.3e} h >= 0.05 h");
    }

    // Rigid sub-cell translation across cell boundaries preserves sum(delta f_s) == 0.
    let offsets = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.031, 0.017, 0.023),
        Vec3::new(0.073, 0.061, 0.089),
        Vec3::new(0.117, 0.143, 0.105),
    ];
    for (name, base_body, shift_tol) in
        [("box", box_body, 1e-13), ("cylinder", cyl_body, 1e-12), ("sphere", sphere_body, 1e-6)]
    {
        let ref_st = stamp_bodies(dims, &[base_body], StampControl::None).unwrap();
        let ref_sum: f64 = ref_st.solid_frac.iter().sum();
        let v_analytic = base_body.shape.analytic_volume();
        let mut worst_shift = 0.0_f64;
        for &off in &offsets[1..] {
            let mut moved = base_body;
            moved.centre = base_body.centre + off;
            let st = stamp_bodies(dims, &[moved], StampControl::None).unwrap();
            let sum_fs: f64 = st.solid_frac.iter().sum();
            let delta_rel = (sum_fs - ref_sum).abs() * h3 / v_analytic;
            worst_shift = worst_shift.max(delta_rel);
        }
        eprintln!("SB1 {name} translation max |sum delta f_s|*h^3/V = {worst_shift:.3e}");
        assert!(worst_shift < shift_tol, "{name} translation drift {worst_shift:.3e} >= {shift_tol:.3e}");
    }

    // Spatial convergence >= O(h^2) for sphere CoM (and high-order volume accuracy).
    let mut com_errs = Vec::new();
    for n in [8usize, 16, 32] {
        let d = FluidDims::new(n, n, n, 1.6 / n as f64, Vec3::ZERO).unwrap();
        let sp = StampedBody {
            shape: BodyShape::Sphere { radius: 0.33 },
            centre: Vec3::new(0.76, 0.83, 0.74),
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            density_kg_m3: 1000.0,
        };
        let st = stamp_bodies(d, &[sp], StampControl::None).unwrap();
        let v_err = rel_err(st.total_solid_volume(), sp.shape.analytic_volume());
        let com_err = (st.solid_centre_of_mass() - sp.centre).length();
        com_errs.push((v_err, com_err));
        assert!(v_err < 5e-3, "sphere volume error at n={n}: {v_err:.3e}");
    }
    let com_order = (com_errs[0].1 / com_errs[2].1).log2() / 2.0;
    eprintln!("SB1 sphere CoM convergence across n=8,16,32: {com_errs:?}, order={com_order:.3}");
    assert!(com_order >= 1.8, "sphere CoM convergence order {com_order:.3} < 1.8");

    // Paired failing control: BinaryStaircaseControl fails sphere volume & translation conservation (> 2%).
    let bin_ref = stamp_bodies(dims, &[sphere_body], StampControl::BinaryStaircaseControl).unwrap();
    let bin_ref_sum: f64 = bin_ref.solid_frac.iter().sum();
    let mut bin_max_v_err = rel_err(bin_ref.total_solid_volume(), sphere_body.shape.analytic_volume());
    let mut bin_max_jump = 0.0_f64;
    for k in 0..10 {
        let mut shifted = sphere_body;
        shifted.centre = sphere_body.centre + Vec3::new(0.015 * k as f64, 0.011 * k as f64, 0.0);
        let st = stamp_bodies(dims, &[shifted], StampControl::BinaryStaircaseControl).unwrap();
        let s: f64 = st.solid_frac.iter().sum();
        bin_max_v_err =
            bin_max_v_err.max(rel_err(st.total_solid_volume(), sphere_body.shape.analytic_volume()));
        bin_max_jump = bin_max_jump.max((s - bin_ref_sum).abs() * h3 / sphere_body.shape.analytic_volume());
    }
    eprintln!(
        "SB1 BinaryStaircaseControl: max_vol_err={bin_max_v_err:.3e}, max_trans_jump={bin_max_jump:.3e}"
    );
    assert!(
        bin_max_v_err > 0.02 && bin_max_jump > 0.02,
        "BinaryStaircaseControl must fail > 2%: max_vol_err={bin_max_v_err:.3e}, jump={bin_max_jump:.3e}"
    );
}

#[test]
fn sb2_moving_body_flux_divergence_compatibility() {
    let dims = test_dims(16);
    let dt = 0.02;
    let params64 = FluidParams { nu: 0.0, kappa: 0.0, ..FluidParams::default() };
    let params32 = FluidParams {
        nu: 0.0,
        kappa: 0.0,
        pressure_solver: PressureSolver::Multigrid {
            v_cycles: 16,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
            omega: 1.0,
        },
        ..FluidParams::default()
    };

    let shapes = [
        ("sphere", BodyShape::Sphere { radius: 0.28 }),
        ("box", BodyShape::Box { half_extents: Vec3::new(0.24, 0.22, 0.26) }),
        ("cylinder", BodyShape::Cylinder { radius: 0.25, half_height: 0.27 }),
    ];

    for (name, shape) in shapes {
        let body = StampedBody {
            shape,
            centre: Vec3::new(0.77, 0.81, 0.79),
            velocity: Vec3::new(0.45, -0.2, 0.15),
            angular_velocity: Vec3::new(1.1, -0.7, 1.5),
            density_kg_m3: 800.0,
        };
        let mut g64 = FluidGridF64::new(dims, params64, SolidMask::sealed_box(dims)).unwrap();
        let rep64 = g64.step_with_moving_bodies(&[body], dt, StampControl::None).unwrap();
        eprintln!(
            "SB2 {name} f64 MGPCG: div_before={:.3e}, div_after={:.3e}, rhs_sum={:.3e}, iters={}",
            rep64.step.max_div_before,
            rep64.step.max_div_after,
            rep64.rhs_sum,
            rep64.step.pressure.iterations
        );
        assert!(rep64.step.max_div_after < 1e-10, "{name} f64 div_after={:.3e}", rep64.step.max_div_after);
        assert!(rep64.rhs_sum.abs() < 1e-13, "{name} f64 rhs_sum={:.3e}", rep64.rhs_sum);

        let mut g32 = FluidGridF32::new(dims, params32, SolidMask::sealed_box(dims)).unwrap();
        let rep32 = g32.step_with_moving_bodies(&[body], dt, StampControl::None).unwrap();
        eprintln!(
            "SB2 {name} f32 Multigrid: div_before={:.3e}, div_after={:.3e}",
            rep32.step.max_div_before, rep32.step.max_div_after
        );
        assert!(rep32.step.max_div_after <= 1e-5, "{name} f32 div_after={:.3e}", rep32.step.max_div_after);
    }

    // Paired failing control A: ZeroBodyFluxControl omits div((1 - a) u_body) and leaves |div| > 1e-1.
    let sphere = StampedBody {
        shape: BodyShape::Sphere { radius: 0.28 },
        centre: Vec3::new(0.77, 0.81, 0.79),
        velocity: Vec3::new(0.6, 0.0, 0.0),
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 800.0,
    };
    let mut g_zero_flux = FluidGridF64::new(dims, params64, SolidMask::sealed_box(dims)).unwrap();
    let rep_zf =
        g_zero_flux.step_with_moving_bodies(&[sphere], dt, StampControl::ZeroBodyFluxControl).unwrap();
    eprintln!("SB2 ZeroBodyFluxControl max_div_after={:.3e}", rep_zf.step.max_div_after);
    assert!(
        rep_zf.step.max_div_after > 1e-1,
        "ZeroBodyFluxControl must fail incompressibility (> 0.1), got {:.3e}",
        rep_zf.step.max_div_after
    );

    // Paired failing control B: NonZeroNetFluxControl violates sealed-box compatibility (|sum rhs| > 1e-2)
    // and is rejected cleanly with InvalidParams.
    let bad_st = stamp_bodies(dims, &[sphere], StampControl::NonZeroNetFluxControl).unwrap();
    let mut g_bad = FluidGridF64::new(dims, params64, SolidMask::sealed_box(dims)).unwrap();
    let bad_rhs_sum = g_bad.moving_body_rhs_sum(&bad_st, dt).unwrap();
    eprintln!("SB2 NonZeroNetFluxControl |sum rhs|={:.3e}", bad_rhs_sum.abs());
    assert!(bad_rhs_sum.abs() > 1e-2, "NonZeroNetFluxControl must violate |sum rhs| > 1e-2");
    let err = g_bad.step_with_stamped(&bad_st, dt).expect_err("must reject non-zero net flux");
    assert!(matches!(err, FluidError::InvalidParams(_)), "expected InvalidParams, got {err:?}");
}

#[test]
fn sb3_displaced_air_mass_conservation_dipole_flow_and_anomaly() {
    let dims = test_dims(16);
    let dt = 0.01;
    let params64 = FluidParams { nu: 0.0, kappa: 0.0, ..FluidParams::default() };
    let params32 = FluidParams {
        nu: 0.0,
        kappa: 0.0,
        pressure_solver: PressureSolver::Multigrid {
            v_cycles: 16,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
            omega: 1.0,
        },
        ..FluidParams::default()
    };

    for (name, shape, mass_tol) in [
        ("box", BodyShape::Box { half_extents: Vec3::new(0.22, 0.22, 0.22) }, 1e-12),
        ("sphere", BodyShape::Sphere { radius: 0.26 }, 1e-6),
    ] {
        let mut body = StampedBody {
            shape,
            centre: Vec3::new(0.55, 0.80, 0.80),
            velocity: Vec3::new(1.0, 0.0, 0.0),
            angular_velocity: Vec3::ZERO,
            density_kg_m3: 2500.0,
        };
        let mut g64 = FluidGridF64::new(dims, params64, SolidMask::sealed_box(dims)).unwrap();
        let st0 = stamp_bodies(dims, &[body], StampControl::None).unwrap();
        let m0 = g64.total_mass_kg(&st0);

        // Verify isothermal displaced_air_density_anomaly integral at rest.
        let anom0 = g64.displaced_air_density_anomaly(&st0);
        let h3 = dims.h * dims.h * dims.h;
        let anom_mass0: f64 = anom0.iter().sum::<f64>() * h3;
        let expected_disp = st0.displaced_air_mass_kg(params64.rho0);
        assert!(
            (anom_mass0 - expected_disp).abs() < 1e-13,
            "isothermal displaced air mass mismatch: got {anom_mass0:.6e}, expected {expected_disp:.6e}"
        );

        let mut worst_mass_err = 0.0_f64;
        let mut worst_div = 0.0_f64;
        let mut worst_slice_flux = 0.0_f64;

        for step_idx in 0..25 {
            let st = stamp_bodies(dims, &[body], StampControl::None).unwrap();
            let rep = g64.step_with_stamped(&st, dt).unwrap();
            worst_mass_err = worst_mass_err.max(rel_err(rep.total_mass_kg, m0));
            worst_div = worst_div.max(rep.step.max_div_after);

            for i in 0..=dims.nx {
                worst_slice_flux = worst_slice_flux.max(g64.cross_section_volume_flux_x(&st, i).abs());
            }
            for j in 0..=dims.ny {
                worst_slice_flux = worst_slice_flux.max(g64.cross_section_volume_flux_y(&st, j).abs());
            }
            for k in 0..=dims.nz {
                worst_slice_flux = worst_slice_flux.max(g64.cross_section_volume_flux_z(&st, k).abs());
            }

            if step_idx == 15 {
                // Verify physical dipole return flow at mid-trajectory:
                // Ahead of the body (+x), fluid flows forward (+x).
                let i_ahead = ((body.centre.x + 0.35) / dims.h).round() as usize;
                let u_ahead = g64.u[dims.u_idx(i_ahead, 8, 8)];
                // Laterally around the body (same x as centre, y shifted outside radius), return flow points backward (-x).
                let i_mid = (body.centre.x / dims.h).round() as usize;
                let u_side = g64.u[dims.u_idx(i_mid, 12, 8)];
                eprintln!("SB3 {name} step 15 dipole: u_ahead={u_ahead:.4e} (>0), u_side={u_side:.4e} (<0)");
                assert!(u_ahead > 1e-3, "{name} expected forward flow ahead of body, got {u_ahead}");
                assert!(u_side < -1e-3, "{name} expected backward return flow beside body, got {u_side}");
            }

            body.centre = body.centre + body.velocity * dt;
        }

        eprintln!(
            "SB3 {name} f64 25 steps (0.25m = 2.5h): max_mass_rel_err={worst_mass_err:.3e}, max_div={worst_div:.3e}, max_slice_flux={worst_slice_flux:.3e}"
        );
        assert!(worst_mass_err < mass_tol, "{name} mass error {worst_mass_err:.3e} >= {mass_tol:.3e}");
        assert!(worst_div < 1e-10, "{name} div {worst_div:.3e} >= 1e-10");
        assert!(worst_slice_flux < 1e-13, "{name} slice flux {worst_slice_flux:.3e} >= 1e-13");

        // f32 parity across 10 translation steps.
        let mut body32 = StampedBody {
            shape,
            centre: Vec3::new(0.55, 0.80, 0.80),
            velocity: Vec3::new(1.0, 0.0, 0.0),
            angular_velocity: Vec3::ZERO,
            density_kg_m3: 2500.0,
        };
        let mut g32 = FluidGridF32::new(dims, params32, SolidMask::sealed_box(dims)).unwrap();
        let st32_0 = stamp_bodies(dims, &[body32], StampControl::None).unwrap();
        let m32_0 = g32.total_mass_kg(&st32_0);
        let mut worst_m32 = 0.0_f64;
        let mut worst_d32 = 0.0_f64;
        let mut worst_f32 = 0.0_f64;
        for _ in 0..10 {
            let st = stamp_bodies(dims, &[body32], StampControl::None).unwrap();
            let rep = g32.step_with_stamped(&st, dt).unwrap();
            worst_m32 = worst_m32.max(rel_err(rep.total_mass_kg, m32_0));
            worst_d32 = worst_d32.max(rep.step.max_div_after);
            for i in 0..=dims.nx {
                worst_f32 = worst_f32.max(g32.cross_section_volume_flux_x(&st, i).abs());
            }
            body32.centre = body32.centre + body32.velocity * dt;
        }
        eprintln!(
            "SB3 {name} f32 10 steps: max_mass_rel_err={worst_m32:.3e}, max_div={worst_d32:.3e}, max_slice_flux={worst_f32:.3e}"
        );
        assert!(worst_m32 < 1e-5 && worst_d32 <= 1e-5 && worst_f32 <= 1e-5);
    }

    // Paired failing control: ZeroBodyFluxControl produces no ahead-of-body dipole flow, fails divergence,
    // and breaks zero cross-section net flux.
    let sphere = StampedBody {
        shape: BodyShape::Sphere { radius: 0.26 },
        centre: Vec3::new(0.65, 0.80, 0.80),
        velocity: Vec3::new(1.0, 0.0, 0.0),
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 2500.0,
    };
    let st_bad = stamp_bodies(dims, &[sphere], StampControl::ZeroBodyFluxControl).unwrap();
    let mut g_bad = FluidGridF64::new(dims, params64, SolidMask::sealed_box(dims)).unwrap();
    let rep_bad = g_bad.step_with_stamped(&st_bad, dt).unwrap();
    assert!(rep_bad.step.max_div_after > 1e-1);
    assert_eq!(g_bad.u[dims.u_idx(10, 8, 8)], 0.0);
    let bad_slice_flux = g_bad.cross_section_volume_flux_x(&st_bad, 6).abs();
    assert!(
        bad_slice_flux > 1e-3,
        "ZeroBodyFluxControl must leave non-zero slice flux, got {bad_slice_flux}"
    );
}

#[test]
fn sb4_stationary_limit_and_rotating_sphere_zero_radial_div() {
    let dims = test_dims(12);
    let dt = 0.025;
    let params = FluidParams::default();

    // 1. Grid-aligned stationary box reduces bit-for-bit to static SolidMask::from_solid_cells path.
    let mut solid = vec![0u8; dims.cell_count()];
    for k in 4..8 {
        for j in 4..8 {
            for i in 4..8 {
                solid[dims.cell_idx(i, j, k)] = 1;
            }
        }
    }
    let static_mask = SolidMask::from_solid_cells(dims, &solid).unwrap();
    let stationary_box = StampedBody {
        shape: BodyShape::Box { half_extents: Vec3::new(0.2, 0.2, 0.2) },
        centre: Vec3::new(0.6, 0.6, 0.6),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };
    let st_box = stamp_bodies(dims, &[stationary_box], StampControl::None).unwrap();
    assert_eq!(st_box.mask.solid, static_mask.solid);
    assert_eq!(st_box.mask.ax, static_mask.ax);
    assert_eq!(st_box.mask.ay, static_mask.ay);
    assert_eq!(st_box.mask.az, static_mask.az);

    let mut g_static = FluidGridF64::new(dims, params, static_mask).unwrap();
    let mut g_stamped = FluidGridF64::new(dims, params, SolidMask::sealed_box(dims)).unwrap();
    g_static.add_thermal_blob(Vec3::new(0.6, 0.6, 0.2), 0.18, 3.0);
    g_stamped.add_thermal_blob(Vec3::new(0.6, 0.6, 0.2), 0.18, 3.0);

    for _ in 0..5 {
        g_static.step(dt).unwrap();
        g_stamped.step_with_stamped(&st_box, dt).unwrap();
    }
    let max_diff = g_static
        .u
        .iter()
        .zip(g_stamped.u.iter())
        .chain(g_static.v.iter().zip(g_stamped.v.iter()))
        .chain(g_static.w.iter().zip(g_stamped.w.iter()))
        .chain(g_static.theta.iter().zip(g_stamped.theta.iter()))
        .chain(g_static.p.iter().zip(g_stamped.p.iter()))
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, nan_max);
    eprintln!("SB4 stationary box vs static SolidMask max_diff={max_diff:.3e}");
    assert_eq!(max_diff, 0.0, "stationary box must match static SolidMask bit-for-bit");

    // 2. Rotating sphere (omega != 0, v = 0) has u_b · n == 0 and induces zero spurious radial divergence.
    let dims16 = test_dims(16);
    let rot_sphere = StampedBody {
        shape: BodyShape::Sphere { radius: 0.31 },
        centre: Vec3::new(0.78, 0.83, 0.76),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::new(1.2, -2.5, 4.0),
        density_kg_m3: 1000.0,
    };
    // Verify surface u_b · n == 0 analytically across sample directions.
    for dir in [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(1.0, 2.0, -3.0).normalised(),
        Vec3::new(-2.0, 1.0, 1.5).normalised(),
    ] {
        let p_surf = rot_sphere.centre + dir * 0.31;
        let ub = rot_sphere.velocity_at(p_surf);
        assert!(ub.dot(dir).abs() < 1e-15);
    }

    let st_rot = stamp_bodies(dims16, &[rot_sphere], StampControl::None).unwrap();
    let inviscid = FluidParams { nu: 0.0, kappa: 0.0, ..FluidParams::default() };
    let mut g_rot = FluidGridF64::new(dims16, inviscid, st_rot.mask.clone()).unwrap();
    let div_body = g_rot.compute_total_divergence(&st_rot);
    let rep_rot = g_rot.step_with_stamped(&st_rot, dt).unwrap();
    let max_u_rot = g_rot.max_speed();
    eprintln!(
        "SB4 rotating sphere: div_body={div_body:.3e}, rhs_sum={:.3e}, post_max_speed={max_u_rot:.3e}",
        rep_rot.rhs_sum
    );
    assert!(div_body < 1e-13, "rotating sphere div((1-a) u_body) = {div_body:.3e}");
    assert!(rep_rot.rhs_sum.abs() < 1e-13, "rotating sphere rhs_sum = {:.3e}", rep_rot.rhs_sum);
    assert!(max_u_rot < 1e-13, "rotating sphere spurious velocity = {max_u_rot:.3e}");

    // Paired failing control: NonZeroNetFluxControl on rotating sphere violates compatibility.
    let bad_rot = stamp_bodies(dims16, &[rot_sphere], StampControl::NonZeroNetFluxControl).unwrap();
    let mut g_bad_rot = FluidGridF64::new(dims16, inviscid, SolidMask::sealed_box(dims16)).unwrap();
    let bad_sum = g_bad_rot.moving_body_rhs_sum(&bad_rot, dt).unwrap();
    assert!(bad_sum.abs() > 1e-2);
    assert!(matches!(g_bad_rot.step_with_stamped(&bad_rot, dt), Err(FluidError::InvalidParams(_))));

    // 3. Stationary sphere matches static SolidMask::from(st.mask) bit-for-bit, and
    // stamp_bodies_with_base preserves static obstacles alongside moving bodies.
    let stat_sphere = StampedBody {
        shape: BodyShape::Sphere { radius: 0.27 },
        centre: Vec3::new(0.75, 0.78, 0.81),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };
    let st_sp = stamp_bodies(dims16, &[stat_sphere], StampControl::None).unwrap();
    let mut gs_a = FluidGridF64::new(dims16, params, st_sp.mask.clone()).unwrap();
    let mut gs_b = FluidGridF64::new(dims16, params, SolidMask::sealed_box(dims16)).unwrap();
    gs_a.add_thermal_blob(Vec3::new(0.75, 0.78, 0.35), 0.2, 2.0);
    gs_b.add_thermal_blob(Vec3::new(0.75, 0.78, 0.35), 0.2, 2.0);
    for _ in 0..3 {
        gs_a.step(dt).unwrap();
        gs_b.step_with_stamped(&st_sp, dt).unwrap();
    }
    let sp_diff = gs_a
        .u
        .iter()
        .zip(gs_b.u.iter())
        .chain(gs_a.v.iter().zip(gs_b.v.iter()))
        .chain(gs_a.w.iter().zip(gs_b.w.iter()))
        .chain(gs_a.p.iter().zip(gs_b.p.iter()))
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, nan_max);
    assert_eq!(sp_diff, 0.0, "stationary sphere must match static SolidMask bit-for-bit");

    // Base static wall + moving sphere: static wall faces remain closed with zero u_body.
    let mut base_solid = vec![0u8; dims16.cell_count()];
    for k in 2..4 {
        for j in 6..10 {
            for i in 2..4 {
                base_solid[dims16.cell_idx(i, j, k)] = 1;
            }
        }
    }
    let base_mask = SolidMask::from_solid_cells(dims16, &base_solid).unwrap();
    let moving = StampedBody {
        shape: BodyShape::Sphere { radius: 0.25 },
        centre: Vec3::new(1.0, 0.8, 0.8),
        velocity: Vec3::new(0.5, 0.0, 0.0),
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };
    let st_base = stamp_bodies_with_base(dims16, Some(&base_mask), &[moving], StampControl::None).unwrap();
    let mut g_base = FluidGridF64::new(dims16, inviscid, base_mask).unwrap();
    let rep_base = g_base.step_with_stamped(&st_base, dt).unwrap();
    assert!(rep_base.step.max_div_after < 1e-10);
    assert_eq!(g_base.max_solid_face_velocity(), 0.0);

    // Invalid body parameter refusals.
    let bad_radius = StampedBody { shape: BodyShape::Sphere { radius: 0.0 }, ..moving };
    assert!(matches!(
        stamp_bodies(dims16, &[bad_radius], StampControl::None),
        Err(FluidError::InvalidParams(_))
    ));
    let bad_density = StampedBody { density_kg_m3: -1.0, ..moving };
    assert!(matches!(
        stamp_bodies(dims16, &[bad_density], StampControl::None),
        Err(FluidError::InvalidParams(_))
    ));
}

#[test]
fn sb5_cut_cell_scalar_stability_grazing_f32_and_ssp_rk() {
    let dims = test_dims(12);
    let dt = 0.015;

    // 1. Uniform theta = 1.0 remains exact around a moving sphere (no spurious cut-cell spikes).
    let params_scalar = FluidParams { nu: 0.0, kappa: 2.1e-5, gravity: 0.0, ..FluidParams::default() };
    let mut g_uni = FluidGridF64::new(dims, params_scalar, SolidMask::sealed_box(dims)).unwrap();
    g_uni.theta.fill(1.0);
    let mut moving_sphere = StampedBody {
        shape: BodyShape::Sphere { radius: 0.23 },
        centre: Vec3::new(0.48, 0.60, 0.60),
        velocity: Vec3::new(0.6, 0.0, 0.0),
        angular_velocity: Vec3::new(0.0, 0.5, 0.0),
        density_kg_m3: 1000.0,
    };
    let mut worst_theta_err = 0.0_f64;
    for _ in 0..8 {
        let rep = g_uni.step_with_moving_bodies(&[moving_sphere], dt, StampControl::None).unwrap();
        assert!(rep.step.max_div_after < 1e-10);
        for (c, &s) in g_uni.mask.solid.iter().enumerate() {
            if s == 0 {
                worst_theta_err = worst_theta_err.max((g_uni.theta[c] - 1.0).abs());
            }
        }
        moving_sphere.centre = moving_sphere.centre + moving_sphere.velocity * dt;
    }
    eprintln!("SB5 uniform theta=1.0 around moving sphere max_err={worst_theta_err:.3e}");
    assert!(worst_theta_err < 1e-11, "uniform theta spiked around moving body: {worst_theta_err:.3e}");

    // 2. Grazing box (vol_frac ~ 1e-6) with kappa > 0 stays strictly bounded and conserves scalar mass.
    let grazing_box = StampedBody {
        // Cell i=4 spans [0.4, 0.5]; box spans [0.4 + 1e-6 * 0.1, 0.8] -> vol_frac[4, j, k] == 1e-6.
        shape: BodyShape::Box { half_extents: Vec3::new(0.2 - 0.5e-7, 0.2, 0.2) },
        centre: Vec3::new(0.6 + 0.5e-7, 0.6, 0.6),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };
    let st_grazing = stamp_bodies(dims, &[grazing_box], StampControl::None).unwrap();
    let grazing_vf = st_grazing.mask.vol_frac[dims.cell_idx(4, 6, 6)];
    assert!(
        (grazing_vf - 1e-6).abs() < 1e-10 && st_grazing.mask.solid[dims.cell_idx(4, 6, 6)] == 0,
        "expected active grazing cell vol_frac ~ 1e-6, got {grazing_vf}"
    );
    let mut g_grazing = FluidGridF64::new(dims, params_scalar, SolidMask::sealed_box(dims)).unwrap();
    g_grazing.add_thermal_blob(Vec3::new(0.35, 0.6, 0.6), 0.22, 1.0);
    let m0 = g_grazing.scalar_mass();
    g_grazing.apply_moving_bodies(&st_grazing).unwrap();
    let m_after_mask = g_grazing.scalar_mass();
    assert!(m_after_mask > 0.0);
    for _ in 0..20 {
        g_grazing.step_with_stamped(&st_grazing, dt).unwrap();
    }
    let min_t = g_grazing.theta.iter().copied().fold(f64::INFINITY, f64::min);
    let max_t = g_grazing.theta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let m_final = g_grazing.scalar_mass();
    let mass_drift = rel_err(m_final, m_after_mask);
    eprintln!(
        "SB5 grazing box (vf={grazing_vf:.2e}, kappa>0) 20 steps: theta in [{min_t:.6}, {max_t:.6}], mass_drift={mass_drift:.3e} (initial={m0:.4e})"
    );
    assert!(
        min_t >= -1e-6 && max_t <= 1.001 && mass_drift < 1e-12,
        "grazing cut cell blew up or lost mass: [{min_t}, {max_t}], drift={mass_drift}"
    );

    // High-diffusivity grazing stress check (dt * kappa / h^2 = 0.075 -> without redistribution
    // a vol_frac = 1e-6 cell would amplify by 7.5e4 per step and overflow f64 in 20 steps).
    let high_kappa = FluidParams { nu: 0.0, kappa: 0.05, gravity: 0.0, ..FluidParams::default() };
    let mut g_hk = FluidGridF64::new(dims, high_kappa, SolidMask::sealed_box(dims)).unwrap();
    g_hk.add_thermal_blob(Vec3::new(0.35, 0.6, 0.6), 0.22, 1.0);
    g_hk.apply_moving_bodies(&st_grazing).unwrap();
    let m_hk0 = g_hk.scalar_mass();
    for _ in 0..20 {
        g_hk.step_with_stamped(&st_grazing, dt).unwrap();
    }
    let min_hk = g_hk.theta.iter().copied().fold(f64::INFINITY, f64::min);
    let max_hk = g_hk.theta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let drift_hk = rel_err(g_hk.scalar_mass(), m_hk0);
    eprintln!(
        "SB5 grazing box high-kappa (kappa=0.05) 20 steps: theta in [{min_hk:.6}, {max_hk:.6}], mass_drift={drift_hk:.3e}"
    );
    assert!(
        min_hk.is_finite() && max_hk.is_finite() && min_hk >= -1e-3 && max_hk <= 1.05 && drift_hk < 1e-12,
        "high-kappa grazing cell unstable: [{min_hk}, {max_hk}], drift={drift_hk}"
    );

    // 3. FluidGridF32 convergence on grazing cut cell + sliver (< SOLID_EPS = 1e-8 snapped solid).
    let params32 = FluidParams {
        nu: 0.0,
        kappa: 0.0,
        pressure_solver: PressureSolver::Multigrid {
            v_cycles: 16,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
            omega: 1.0,
        },
        ..FluidParams::default()
    };
    let sliver_box = StampedBody {
        // Cell i=4 has vol_frac = 5e-10 < SOLID_EPS (1e-8) -> snapped solid; cell j=3 has grazing face.
        shape: BodyShape::Box { half_extents: Vec3::new(0.2 - 0.5e-11, 0.2 - 0.5e-7, 0.2) },
        centre: Vec3::new(0.6 + 0.5e-11, 0.6 + 0.5e-7, 0.6),
        velocity: Vec3::new(0.4, 0.0, 0.0),
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };
    let st_sliver = stamp_bodies(dims, &[sliver_box], StampControl::None).unwrap();
    assert_eq!(st_sliver.mask.solid[dims.cell_idx(4, 6, 6)], 1);
    let mut g32_grazing = FluidGridF32::new(dims, params32, SolidMask::sealed_box(dims)).unwrap();
    let rep32 = g32_grazing.step_with_stamped(&st_sliver, dt).unwrap();
    eprintln!("SB5 f32 grazing/sliver Multigrid div_after={:.3e}", rep32.step.max_div_after);
    assert!(rep32.step.max_div_after <= 1e-5);

    // 4. Multi-body closed face preserves area-weighted velocity, and fractional base_mask preserves
    // solid_frac + vol_frac == 1.0.
    let left_box = StampedBody {
        // Covers y in [0.5, 0.55] on face i=6 (x=0.6) -> 50% of face (6, 5, 6).
        shape: BodyShape::Box { half_extents: Vec3::new(0.1, 0.025, 0.05) },
        centre: Vec3::new(0.6, 0.525, 0.65),
        velocity: Vec3::new(2.0, 0.0, 0.0),
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };
    let right_box = StampedBody {
        // Covers y in [0.55, 0.6] on face i=6 (x=0.6) -> remaining 50% of face (6, 5, 6).
        shape: BodyShape::Box { half_extents: Vec3::new(0.1, 0.025, 0.05) },
        centre: Vec3::new(0.6, 0.575, 0.65),
        velocity: Vec3::new(-1.0, 0.0, 0.0),
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 1000.0,
    };
    let st_multi = stamp_bodies(dims, &[left_box, right_box], StampControl::None).unwrap();
    let u_joint = st_multi.u_body_x[dims.u_idx(6, 5, 6)];
    assert!(
        (u_joint - 0.5).abs() < 1e-12,
        "multi-body joint closed face must preserve area-weighted average 0.5, got {u_joint}"
    );
    let st_on_frac =
        stamp_bodies_with_base(dims, Some(&st_grazing.mask), &[moving_sphere], StampControl::None).unwrap();
    for (&fs, &vf) in st_on_frac.solid_frac.iter().zip(st_on_frac.mask.vol_frac.iter()) {
        assert!((fs + vf - 1.0).abs() < 1e-14);
    }

    // 5. SspRk2 / SspRk3 with step_with_moving_bodies_with_base, and validation guards.
    for integrator in [TimeIntegrator::SspRk2, TimeIntegrator::SspRk3] {
        let rk_params =
            FluidParams { time_integrator: integrator, nu: 0.0, kappa: 0.0, ..FluidParams::default() };
        let mut g_rk = FluidGridF64::new(dims, rk_params, SolidMask::sealed_box(dims)).unwrap();
        g_rk.theta.fill(1.0);
        let rep_rk =
            g_rk.step_with_moving_bodies_with_base(None, &[moving_sphere], dt, StampControl::None).unwrap();
        assert!(rep_rk.step.max_div_after < 1e-10);
        for (c, &s) in g_rk.mask.solid.iter().enumerate() {
            if s == 0 {
                assert!((g_rk.theta[c] - 1.0).abs() < 1e-11);
            }
        }
        // step_with_stamped refuses RK integrators on moving bodies.
        let st_mv = stamp_bodies(dims, &[moving_sphere], StampControl::None).unwrap();
        assert!(matches!(g_rk.step_with_stamped(&st_mv, dt), Err(FluidError::InvalidParams(_))));
    }

    // project_moving_bodies rejects mismatched mask; BodyShape::validate rejects overflow radius.
    let mut g_mismatch = FluidGridF64::new(dims, params_scalar, SolidMask::sealed_box(dims)).unwrap();
    assert!(matches!(g_mismatch.project_moving_bodies(&st_grazing, dt), Err(FluidError::MaskMismatch(_))));
    let huge_sphere = StampedBody { shape: BodyShape::Sphere { radius: 1e200 }, ..moving_sphere };
    assert!(matches!(huge_sphere.validate(), Err(FluidError::InvalidParams(_))));
}

#[test]
fn mac_grid_trilinear_medium_sampling_reproduces_linear_fields_and_respects_solids() {
    let dims = FluidDims::new(6, 5, 8, 1.0, Vec3::new(-1.0, 2.0, 0.0)).unwrap();
    let mut solid = vec![0u8; dims.cell_count()];
    // Mark bottom layer k = 0 as solid ground.
    for j in 0..dims.ny {
        for i in 0..dims.nx {
            solid[dims.cell_idx(i, j, 0)] = 1;
        }
    }
    let mask = SolidMask::from_solid_cells(dims, &solid).unwrap();
    let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).unwrap();

    // Linear theta(x, y, z) = 1.5 + 0.2*x - 0.1*y + 0.4*z in fluid cells; solid cells stay 0.0.
    for k in 1..dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                let c = dims.cell_centre(i, j, k);
                grid.theta[dims.cell_idx(i, j, k)] = 1.5 + 0.2 * c.x - 0.1 * c.y + 0.4 * c.z;
            }
        }
    }

    // Linear staggered velocity u = (2.0 + 0.5*z, -0.3*x + 0.25*y, 0.1*z).
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..=dims.nx {
                let x = dims.origin.x + (i as f64) * dims.h;
                let z = dims.origin.z + (k as f64 + 0.5) * dims.h;
                grid.u[dims.u_idx(i, j, k)] = 2.0 + 0.5 * z;
                let _ = x;
            }
        }
    }
    for k in 0..dims.nz {
        for j in 0..=dims.ny {
            for i in 0..dims.nx {
                let x = dims.origin.x + (i as f64 + 0.5) * dims.h;
                let y = dims.origin.y + (j as f64) * dims.h;
                grid.v[dims.v_idx(i, j, k)] = -0.3 * x + 0.25 * y;
            }
        }
    }
    for k in 0..=dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                let z = dims.origin.z + (k as f64) * dims.h;
                grid.w[dims.w_idx(i, j, k)] = 0.1 * z;
            }
        }
    }

    // Sample interior fluid point (all 8 corners fluid).
    let p_fluid = Vec3::new(1.37, 4.19, 3.63);
    let (temp_c, vel) = grid.sample_medium_trilinear(p_fluid, 20.0);
    let expected_theta = 1.5 + 0.2 * p_fluid.x - 0.1 * p_fluid.y + 0.4 * p_fluid.z;
    assert!((temp_c - (20.0 + expected_theta)).abs() < 1e-12);
    assert!((vel.x - (2.0 + 0.5 * p_fluid.z)).abs() < 1e-12);
    assert!((vel.y - (-0.3 * p_fluid.x + 0.25 * p_fluid.y)).abs() < 1e-12);
    assert!((vel.z - (0.1 * p_fluid.z)).abs() < 1e-12);

    // Near solid layer k=0 (z = 1.0, between k=0 solid and k=1 fluid at z=1.5), fluid-only
    // weighting avoids dragging theta toward 0.0.
    let p_near_wall = Vec3::new(1.5, 4.0, 1.0);
    let theta_near = grid.sample_theta_trilinear(p_near_wall);
    let expected_k1 = 1.5 + 0.2 * p_near_wall.x - 0.1 * p_near_wall.y + 0.4 * 1.5;
    assert!((theta_near - expected_k1).abs() < 1e-12);

    // All-solid bracket returns 0.0, non-finite returns zero cleanly.
    assert_eq!(grid.sample_theta_trilinear(Vec3::new(1.5, 4.0, 0.2)), 0.0);
    assert_eq!(grid.sample_velocity_trilinear(Vec3::new(f64::NAN, 0.0, 0.0)), Vec3::ZERO);

    // 2D slab (ny = 1) does not panic or produce NaN.
    let slab_dims = FluidDims::new(4, 1, 4, 0.5, Vec3::ZERO).unwrap();
    let mut slab =
        FluidGridF64::new(slab_dims, FluidParams::default(), SolidMask::sealed_box(slab_dims)).unwrap();
    slab.theta.fill(3.0);
    assert!((slab.sample_theta_trilinear(Vec3::new(1.0, 0.25, 1.0)) - 3.0).abs() < 1e-12);
}

fn oracle_dims(n: usize) -> FluidDims {
    // 1.6 m cube spanning [-0.8, 0.8] x [-0.8, 0.8] x [0.2, 1.8].
    FluidDims::new(n, n, n, 1.6 / n as f64, Vec3::new(-0.8, -0.8, 0.2)).expect("valid oracle dims")
}

fn mb_sphere_body(radius: f64, centre: Vec3, velocity: Vec3, density_kg_m3: f64) -> StampedBody {
    StampedBody {
        shape: BodyShape::Sphere { radius },
        centre,
        velocity,
        angular_velocity: Vec3::ZERO,
        density_kg_m3,
    }
}

#[test]
fn mb1_neutrally_buoyant_ball_cancellation_and_controls() {
    use crate::forward::{Instrument, Mass, Reader};
    use crate::time::Time;

    let rho0 = FluidParams::default().rho0;
    let beta = FluidParams::default().beta;
    let radius = 0.30;
    let centre = Vec3::new(0.03, -0.02, 1.01);
    let field_pt = Vec3::new(1.10, 0.0, 1.01);
    let tower = Vec3::new(1.10, 0.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);

    let body = mb_sphere_body(radius, centre, Vec3::ZERO, rho0);
    let bare_sample = sphere_sample(body.mass_kg(), radius, field_pt - centre);
    let bare_source = Mass {
        mass: body.mass_kg(),
        radius,
        position: |_| centre,
        exists: (Time::MIN, Time::MAX),
        breaks: Vec::new(),
    };
    let bare_phase = reader.phase(tower, &bare_source, readout);
    assert!(bare_sample.accel_m_s2.length() > 0.0 && bare_phase.abs() > 0.0);

    let mut cancel_ratios = Vec::new();
    for n in [8usize, 16, 32] {
        let dims = oracle_dims(n);
        // Exercise the full MacGrid -> stamp_bodies -> displaced_air_density_anomaly -> FluidGravityGrid path.
        let grid = FluidGridF64::new(dims, FluidParams::default(), SolidMask::sealed_box(dims)).unwrap();
        let stamped = stamp_bodies(dims, &[body], StampControl::None).unwrap();
        let fluid_grid =
            FluidGravityGrid::from_mac_grid(&grid, &stamped, MovingBallOracleControl::None).unwrap();
        let fluid_s = fluid_grid.sample(field_pt);
        let (v_read, g_read) = read_fluid_gravity_potential_and_accel(&fluid_grid, field_pt);
        let t_read = read_fluid_gravity_gradient(&fluid_grid, field_pt);
        assert_eq!(v_read, fluid_s.potential_j_kg);
        assert_eq!(g_read, fluid_s.accel_m_s2);
        assert_eq!(t_read, fluid_s.gradient_diag_s2);

        let total_s = bare_sample + fluid_s;
        let fluid_phase = reader.phase(tower, &fluid_grid, readout);
        let src = MovingBallGridSource::new(dims, body, rho0, beta, 0.0, None, MovingBallOracleControl::None)
            .unwrap();
        let total_phase = read_moving_ball_interferometer_phase(&instrument, tower, &src, readout);
        assert!((total_phase - (bare_phase + fluid_phase)).abs() <= 1e-14 * bare_phase.abs());

        let g_ratio = total_s.accel_m_s2.length() / bare_sample.accel_m_s2.length();
        let tzz_ratio = (total_s.gradient_zz()).abs() / bare_sample.gradient_zz().abs();
        let phi_ratio = total_phase.abs() / bare_phase.abs();
        let worst = g_ratio.max(tzz_ratio).max(phi_ratio);
        eprintln!("MB1 n={n}: g_ratio={g_ratio:.3e}, tzz_ratio={tzz_ratio:.3e}, phi_ratio={phi_ratio:.3e}");
        if n >= 16 {
            assert!(
                worst < 1e-3,
                "neutrally buoyant ball n={n} must cancel to < 1e-3 of bare signal, got {worst:.3e}"
            );
        }
        cancel_ratios.push((1.6 / n as f64, g_ratio, tzz_ratio, phi_ratio));

        // Full-grid body + displaced-air cancellation is exact to ~1e-9 (sphere volume rounding).
        let combined_grid =
            FluidGravityGrid::from_mac_grid_with_body(&grid, &stamped, MovingBallOracleControl::None)
                .unwrap();
        assert_eq!(combined_grid.control(), MovingBallOracleControl::None);
        let combined_ratio = combined_grid.acceleration(field_pt).length() / bare_sample.accel_m_s2.length();
        assert!(combined_ratio < 1e-8, "full-grid neutral ball residual {combined_ratio:.3e}");
    }

    let order_g = (cancel_ratios[0].1 / cancel_ratios[2].1).log2() / 2.0;
    let order_tzz = (cancel_ratios[0].2 / cancel_ratios[2].2).log2() / 2.0;
    let order_phi = (cancel_ratios[0].3 / cancel_ratios[2].3).log2() / 2.0;
    eprintln!(
        "MB1 8/16/32 cancellation orders: order_g={order_g:.3}, order_tzz={order_tzz:.3}, order_phi={order_phi:.3}"
    );
    assert!(
        order_g >= 1.8 && order_tzz >= 1.8 && order_phi >= 1.8,
        "expected >= O(h^2), got g={order_g:.3}, tzz={order_tzz:.3}, phi={order_phi:.3}"
    );

    // Paired failing controls on 16^3: OmitDisplacedAirControl (100% signal) and WrongSignAnomalyControl (~200%).
    let dims16 = oracle_dims(16);
    let grid16 = FluidGridF64::new(dims16, FluidParams::default(), SolidMask::sealed_box(dims16)).unwrap();
    let stamped16 = stamp_bodies(dims16, &[body], StampControl::None).unwrap();
    for (ctrl, min_ratio) in [
        (MovingBallOracleControl::OmitDisplacedAirControl, 0.99),
        (MovingBallOracleControl::WrongSignAnomalyControl, 1.99),
    ] {
        let src = MovingBallGridSource::new(dims16, body, rho0, beta, 0.0, None, ctrl).unwrap();
        let s = src.sample(field_pt, readout).unwrap();
        let phi = read_moving_ball_interferometer_phase(&instrument, tower, &src, readout);
        let g_rat = s.accel_m_s2.length() / bare_sample.accel_m_s2.length();
        let tzz_rat = s.gradient_zz().abs() / bare_sample.gradient_zz().abs();
        let phi_rat = phi.abs() / bare_phase.abs();
        eprintln!("MB1 control {ctrl:?}: g_rat={g_rat:.4}, tzz_rat={tzz_rat:.4}, phi_rat={phi_rat:.4}");
        assert!(
            g_rat > min_ratio && tzz_rat > min_ratio && phi_rat > min_ratio,
            "control {ctrl:?} must fail cancellation: g_rat={g_rat}, tzz_rat={tzz_rat}, phi_rat={phi_rat}"
        );

        let full_ctrl = FluidGravityGrid::from_mac_grid_with_body(&grid16, &stamped16, ctrl).unwrap();
        assert_eq!(full_ctrl.control(), ctrl);
        let full_g_rat = full_ctrl.acceleration(field_pt).length() / bare_sample.accel_m_s2.length();
        assert!(full_g_rat > min_ratio, "from_mac_grid_with_body control {ctrl:?} g_rat={full_g_rat}");
    }
}

#[test]
fn mb2_archimedes_density_regimes_and_controls() {
    use crate::forward::{Instrument, Mass, Reader};
    use crate::time::Time;

    let rho0 = FluidParams::default().rho0;
    let beta = FluidParams::default().beta;
    let radius = 0.30;
    let centre = Vec3::new(-0.04, 0.03, 1.00);
    let field_pt = Vec3::new(0.0, 0.0, 2.25);
    let tower = Vec3::new(1.05, 0.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);

    let regimes = [("helium", 0.164_f64), ("light_3rho0", 3.0 * rho0), ("water", 1000.0), ("steel", 7850.0)];

    for (label, rho_body) in regimes {
        let oracle = ArchimedesSphereOracle::new(radius, rho_body, rho0, centre, Vec3::ZERO, 0.0).unwrap();
        let ora_s = oracle.sample(field_pt, readout);
        let ora_phi = reader.phase(tower, &oracle, readout);
        let body = mb_sphere_body(radius, centre, Vec3::ZERO, rho_body);

        // Verify Archimedes factor on helium (negative anomaly -> sign flips vs bare mass!).
        if rho_body < rho0 {
            let bare_s = oracle.bare_sample(field_pt, readout);
            assert!(
                ora_s.accel_m_s2.z * bare_s.accel_m_s2.z < 0.0
                    && ora_s.gradient_zz() * bare_s.gradient_zz() < 0.0,
                "helium must invert gravitational sign relative to bare mass"
            );
            let bare_src = Mass {
                mass: oracle.bare_mass_kg(),
                radius,
                position: |_| centre,
                exists: (Time::MIN, Time::MAX),
                breaks: Vec::new(),
            };
            assert!(ora_phi * reader.phase(tower, &bare_src, readout) < 0.0);
        }

        let mut errs = Vec::new();
        for n in [8usize, 16, 32] {
            let dims = oracle_dims(n);
            let src =
                MovingBallGridSource::new(dims, body, rho0, beta, 0.0, None, MovingBallOracleControl::None)
                    .unwrap();
            let s = src.sample(field_pt, readout).unwrap();
            let phi = read_moving_ball_interferometer_phase(&instrument, tower, &src, readout);

            let e_gz = rel_err(s.accel_m_s2.z, ora_s.accel_m_s2.z);
            let e_tzz = rel_err(s.gradient_zz(), ora_s.gradient_zz());
            let e_phi = rel_err(phi, ora_phi);
            if n >= 16 {
                assert!(
                    e_gz < 0.01 && e_tzz < 0.01 && e_phi < 0.01,
                    "{label} n={n} exceeded 1%: e_gz={e_gz:.3e}, e_tzz={e_tzz:.3e}, e_phi={e_phi:.3e}"
                );
            }
            errs.push((1.6 / n as f64, e_gz, e_tzz, e_phi));
        }

        let p_gz = (errs[0].1 / errs[2].1).log2() / 2.0;
        let p_tzz = (errs[0].2 / errs[2].2).log2() / 2.0;
        let p_phi = (errs[0].3 / errs[2].3).log2() / 2.0;
        eprintln!(
            "MB2 {label}: 16^3=(gz:{:.3e}, tzz:{:.3e}, phi:{:.3e}), 32^3=(gz:{:.3e}, tzz:{:.3e}, phi:{:.3e}), p=({p_gz:.2}, {p_tzz:.2}, {p_phi:.2})",
            errs[1].1, errs[1].2, errs[1].3, errs[2].1, errs[2].2, errs[2].3
        );
        assert!(p_gz >= 1.8 && p_tzz >= 1.8 && p_phi >= 1.8, "{label} spatial order < 1.8");
    }

    // Paired failing controls on helium and 3*rho0 (16^3):
    let dims16 = oracle_dims(16);
    for rho_body in [0.164_f64, 3.0 * rho0] {
        let oracle = ArchimedesSphereOracle::new(radius, rho_body, rho0, centre, Vec3::ZERO, 0.0).unwrap();
        let ora_s = oracle.sample(field_pt, readout);
        let ora_phi = reader.phase(tower, &oracle, readout);
        let body = mb_sphere_body(radius, centre, Vec3::ZERO, rho_body);

        for ctrl in [
            MovingBallOracleControl::OmitDisplacedAirControl,
            MovingBallOracleControl::WrongSignAnomalyControl,
        ] {
            let src = MovingBallGridSource::new(dims16, body, rho0, beta, 0.0, None, ctrl).unwrap();
            let s = src.sample(field_pt, readout).unwrap();
            let phi = read_moving_ball_interferometer_phase(&instrument, tower, &src, readout);
            let e_gz = rel_err(s.accel_m_s2.z, ora_s.accel_m_s2.z);
            let e_tzz = rel_err(s.gradient_zz(), ora_s.gradient_zz());
            let e_phi = rel_err(phi, ora_phi);
            eprintln!(
                "MB2 control {ctrl:?} rho={rho_body:.3}: e_gz={e_gz:.3e}, e_tzz={e_tzz:.3e}, e_phi={e_phi:.3e}"
            );
            assert!(e_gz > 0.10 && e_tzz > 0.10 && e_phi > 0.10, "control {ctrl:?} must fail > 10%");
            if rho_body < rho0 {
                assert!(
                    s.accel_m_s2.z * ora_s.accel_m_s2.z < 0.0
                        && s.gradient_zz() * ora_s.gradient_zz() < 0.0
                        && phi * ora_phi < 0.0
                );
            }
        }
    }
}

#[test]
fn mb3_smooth_subcell_translation_and_dynamic_moving_ball_read() {
    use crate::forward::{Instrument, Reader};
    use crate::time::Time;

    let rho0 = FluidParams::default().rho0;
    let beta = FluidParams::default().beta;
    let radius = 0.28;
    let rho_body = 3.0 * rho0;
    let start = Vec3::new(-0.25, 0.02, 1.01);
    let vel = Vec3::new(0.35, 0.0, 0.0);
    let field_pt = Vec3::new(1.05, 0.0, 1.01);
    let tower = Vec3::new(1.05, 0.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);

    // 1. Sub-cell translation across cell boundaries: measure residual jump per tiny dx = 0.002 m.
    let dims16 = oracle_dims(16);
    let body_static_base = mb_sphere_body(radius, Vec3::ZERO, Vec3::ZERO, rho_body);
    let mut prev_res_g: Option<f64> = None;
    let mut prev_res_t: Option<f64> = None;
    let mut prev_bin_g: Option<f64> = None;
    let mut prev_bin_t: Option<f64> = None;
    let mut max_smooth_jump = 0.0_f64;
    let mut max_stair_jump = 0.0_f64;

    for step in 0..=40 {
        let x = -0.04 + 0.002 * f64::from(step);
        let c = Vec3::new(x, 0.02, 1.01);
        let ora = ArchimedesSphereOracle::new(radius, rho_body, rho0, c, Vec3::ZERO, 0.0)
            .unwrap()
            .sample(field_pt, Time::from(0.0));
        let body = StampedBody { centre: c, ..body_static_base };
        let src_smooth =
            MovingBallGridSource::new(dims16, body, rho0, beta, 0.0, None, MovingBallOracleControl::None)
                .unwrap();
        let src_bin = MovingBallGridSource::new(
            dims16,
            body,
            rho0,
            beta,
            0.0,
            None,
            MovingBallOracleControl::BinaryStaircaseControl,
        )
        .unwrap();
        let s_sm = src_smooth.sample(field_pt, Time::from(0.0)).unwrap();
        let s_bn = src_bin.sample(field_pt, Time::from(0.0)).unwrap();

        let res_g = (s_sm.accel_m_s2 - ora.accel_m_s2).length() / ora.accel_m_s2.length();
        let res_t = (s_sm.gradient_zz() - ora.gradient_zz()) / ora.gradient_zz().abs();
        let bin_g = (s_bn.accel_m_s2 - ora.accel_m_s2).length() / ora.accel_m_s2.length();
        let bin_t = (s_bn.gradient_zz() - ora.gradient_zz()) / ora.gradient_zz().abs();

        if let (Some(pg), Some(pt), Some(bg), Some(bt)) = (prev_res_g, prev_res_t, prev_bin_g, prev_bin_t) {
            max_smooth_jump = max_smooth_jump.max((res_g - pg).abs()).max((res_t - pt).abs());
            max_stair_jump = max_stair_jump.max((bin_g - bg).abs()).max((bin_t - bt).abs());
        }
        prev_res_g = Some(res_g);
        prev_res_t = Some(res_t);
        prev_bin_g = Some(bin_g);
        prev_bin_t = Some(bin_t);
    }
    eprintln!(
        "MB3 sub-cell translation (dx=0.002 m on 16^3): smooth max_jump={max_smooth_jump:.3e}, binary staircase max_jump={max_stair_jump:.3e}"
    );
    assert!(max_smooth_jump < 5e-3, "smooth translation jump too large: {max_smooth_jump:.3e}");
    assert!(
        max_stair_jump > 0.02,
        "BinaryStaircaseControl must exhibit > 2% cell-crossing jump, got {max_stair_jump:.3e}"
    );

    // 2. Dynamic moving-ball interferometer phase over full 2T = 1.46 s flight across 5+ cells.
    let readout = Time::from(1.46);
    let dyn_oracle = ArchimedesSphereOracle::new(radius, rho_body, rho0, start, vel, 0.0).unwrap();
    let ora_phi = reader.phase(tower, &dyn_oracle, readout);
    let body_mv = mb_sphere_body(radius, start, vel, rho_body);

    let mut dyn_errs = Vec::new();
    for n in [8usize, 16, 32] {
        let dims = oracle_dims(n);
        let src =
            MovingBallGridSource::new(dims, body_mv, rho0, beta, 0.0, None, MovingBallOracleControl::None)
                .unwrap();
        let phi = read_moving_ball_interferometer_phase(&instrument, tower, &src, readout);
        let err = rel_err(phi, ora_phi);
        if n >= 16 {
            assert!(err < 0.01, "dynamic moving-ball phase n={n} err={err:.3e} >= 0.01");
        }
        dyn_errs.push((1.6 / n as f64, err));
    }
    let dyn_order = (dyn_errs[0].1 / dyn_errs[2].1).log2() / 2.0;
    eprintln!(
        "MB3 dynamic Reader::phase 8/16/32 errs=({:.3e}, {:.3e}, {:.3e}), order={dyn_order:.3}",
        dyn_errs[0].1, dyn_errs[1].1, dyn_errs[2].1
    );
    assert!(dyn_order >= 1.8, "dynamic moving-ball phase order {dyn_order:.3} < 1.8");

    // BinaryStaircaseControl also causes > 2% interferometer phase discontinuities when the sphere
    // crosses cell boundaries across consecutive shots (e.g. helium or 3*rho_0 around a cell-centre plane).
    let mut max_bin_phi_jump = 0.0_f64;
    let mut max_smooth_phi_jump = 0.0_f64;
    let mut prev_bin_phi_err: Option<f64> = None;
    let mut prev_sm_phi_err: Option<f64> = None;
    for k in 0..=20 {
        let x = -0.02 + 0.002 * f64::from(k);
        let c = Vec3::new(x, 0.02, 1.01);
        let body_k = mb_sphere_body(radius, c, Vec3::ZERO, 0.164);
        let ora_k = ArchimedesSphereOracle::new(radius, 0.164, rho0, c, Vec3::ZERO, 0.0).unwrap();
        let o_phi = reader.phase(tower, &ora_k, readout);
        let src_sm =
            MovingBallGridSource::new(dims16, body_k, rho0, beta, 0.0, None, MovingBallOracleControl::None)
                .unwrap();
        let src_bin = MovingBallGridSource::new(
            dims16,
            body_k,
            rho0,
            beta,
            0.0,
            None,
            MovingBallOracleControl::BinaryStaircaseControl,
        )
        .unwrap();
        let sm_err = (read_moving_ball_interferometer_phase(&instrument, tower, &src_sm, readout) - o_phi)
            / o_phi.abs();
        let b_err = (read_moving_ball_interferometer_phase(&instrument, tower, &src_bin, readout) - o_phi)
            / o_phi.abs();
        if let (Some(ps), Some(pb)) = (prev_sm_phi_err, prev_bin_phi_err) {
            max_smooth_phi_jump = max_smooth_phi_jump.max((sm_err - ps).abs());
            max_bin_phi_jump = max_bin_phi_jump.max((b_err - pb).abs());
        }
        prev_sm_phi_err = Some(sm_err);
        prev_bin_phi_err = Some(b_err);
    }
    eprintln!(
        "MB3 shot-to-shot sub-cell phase: smooth max_jump={max_smooth_phi_jump:.3e}, BinaryStaircaseControl max_jump={max_bin_phi_jump:.3e}"
    );
    assert!(max_smooth_phi_jump < 5e-3, "smooth phase jump {max_smooth_phi_jump:.3e} >= 5e-3");
    assert!(max_bin_phi_jump > 0.02, "binary phase jump {max_bin_phi_jump:.3e} <= 2%");
}

#[test]
fn mb4_thermal_buoyant_wake_coupling_and_cuboid_verification() {
    use crate::constants::BIG_G;
    use crate::forward::{Instrument, Reader};
    use crate::time::Time;
    use crate::voxel::kernel::{cube_difference_paired, cube_potential};

    struct DirectCuboidSource<'a> {
        dims: FluidDims,
        rho: &'a [f64],
    }
    impl crate::forward::Source for DirectCuboidSource<'_> {
        fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _: Time) -> [f64; 2] {
            let gap = lower - upper;
            let h = self.dims.h;
            let h3 = h * h * h;
            let mut sum = [0.0; 2];
            for k in 0..self.dims.nz {
                for j in 0..self.dims.ny {
                    for i in 0..self.dims.nx {
                        let m = self.rho[self.dims.cell_idx(i, j, k)] * h3;
                        if m == 0.0 {
                            continue;
                        }
                        let at = self.dims.cell_centre(i, j, k) - tower;
                        let [d0, d1] = cube_difference_paired(
                            m,
                            h,
                            [-at.x, -at.y],
                            [heights[0] + lower - at.z, heights[1] + lower - at.z],
                            [heights[0] + upper - at.z, heights[1] + upper - at.z],
                            gap,
                        );
                        sum[0] += d0;
                        sum[1] += d1;
                    }
                }
            }
            sum
        }
    }

    let dims = oracle_dims(16);
    let mut params = FluidParams { nu: 1.5e-5, kappa: 2.1e-5, ..FluidParams::default() };
    params.time_integrator = TimeIntegrator::SspRk2;

    let probe_above = Vec3::new(0.0, 0.0, 2.20);
    let tower = Vec3::new(1.05, 0.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let h = dims.h;
    let h3 = h * h * h;

    let verify_snapshot = |label: &str, grid: &FluidGridF64, stamped: &StampedField| {
        let anom = grid.displaced_air_density_anomaly(stamped);
        let mut max_decomp_err = 0.0_f64;
        let mut thermal_anom = vec![0.0_f64; dims.cell_count()];
        let mut iso_anom = vec![0.0_f64; dims.cell_count()];
        for c in 0..dims.cell_count() {
            let vf = stamped.mask.vol_frac[c];
            let fs = stamped.solid_frac[c];
            let th = grid.theta[c];
            let iso = vf * grid.params.rho0 - grid.params.rho0;
            let therm = -vf * grid.params.rho0 * grid.params.beta * th;
            if th > 0.0 && vf > 0.0 {
                assert!(therm < 0.0, "{label}: warm fluid must produce negative thermal density anomaly");
            }
            iso_anom[c] = iso;
            thermal_anom[c] = therm;
            let iso_from_fs = -fs * grid.params.rho0;
            max_decomp_err = max_decomp_err.max((anom[c] - (iso_from_fs + therm)).abs());
        }
        assert!(max_decomp_err < 1e-13, "{label}: anomaly decomposition mismatch {max_decomp_err:.3e}");

        let fg_total = FluidGravityGrid::from_mac_grid(grid, stamped, MovingBallOracleControl::None).unwrap();
        let fg_therm =
            FluidGravityGrid::from_density_anomaly(dims, &thermal_anom, MovingBallOracleControl::None)
                .unwrap();

        // Direct cell-by-cell cuboid gravity integration against FluidGravityGrid (V, g, T_zz, Delta_Phi).
        let mut direct_v_over_g = 0.0_f64;
        let mut direct_g_over_g = Vec3::ZERO;
        let mut direct_tzz_over_g = 0.0_f64;
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let c = dims.cell_idx(i, j, k);
                    let m = anom[c] * h3;
                    if m == 0.0 {
                        continue;
                    }
                    let ctr = dims.cell_centre(i, j, k);
                    direct_v_over_g += cube_potential(m, h, probe_above - ctr);
                    let (_, g_cell, t_cell) = cube_field_over_g(m, h, probe_above - ctr);
                    direct_g_over_g = direct_g_over_g + g_cell;
                    direct_tzz_over_g += t_cell.z;
                }
            }
        }
        let s_total = fg_total.sample(probe_above);
        assert!(rel_err(s_total.potential_j_kg, BIG_G * direct_v_over_g) < 1e-12);
        assert!(
            (s_total.accel_m_s2 - direct_g_over_g * BIG_G).length() / s_total.accel_m_s2.length() < 1e-12
        );
        assert!(rel_err(s_total.gradient_zz(), BIG_G * direct_tzz_over_g) < 1e-12);

        let direct_src = DirectCuboidSource { dims, rho: &anom };
        let phi_fg = reader.phase(tower, &fg_total, readout);
        let phi_direct = reader.phase(tower, &direct_src, readout);
        assert!(rel_err(phi_fg, phi_direct) < 1e-12);

        // Warm parcel is lighter (delta_rho < 0): V > 0, g_z > 0, T_zz < 0 above parcel, Delta_Phi < 0.
        let s_therm = fg_therm.sample(probe_above);
        let phi_therm = reader.phase(tower, &fg_therm, readout);
        eprintln!(
            "MB4 {label} thermal wake above parcel: V={:.3e} (>0), gz={:.3e} (>0), Tzz={:.3e} (<0), phi_therm={phi_therm:.3e} (<0)",
            s_therm.potential_j_kg,
            s_therm.accel_m_s2.z,
            s_therm.gradient_zz()
        );
        assert!(
            s_therm.potential_j_kg > 0.0
                && s_therm.accel_m_s2.z > 0.0
                && s_therm.gradient_zz() < 0.0
                && phi_therm < 0.0
        );

        // Control: WrongSignAnomalyControl flips the thermal shift sign across V, g_z, T_zz, and Delta_Phi.
        let fg_wrong = FluidGravityGrid::from_density_anomaly(
            dims,
            &thermal_anom,
            MovingBallOracleControl::WrongSignAnomalyControl,
        )
        .unwrap();
        let s_wrong = fg_wrong.sample(probe_above);
        let phi_wrong = reader.phase(tower, &fg_wrong, readout);
        assert!((s_wrong.potential_j_kg + s_therm.potential_j_kg).abs() < 1e-28);
        assert!((s_wrong.accel_m_s2.z + s_therm.accel_m_s2.z).abs() < 1e-28);
        assert!((s_wrong.gradient_zz() + s_therm.gradient_zz()).abs() < 1e-28);
        assert!((phi_wrong + phi_therm).abs() < 1e-18);

        // Controls: theta == 0 and beta == 0 through MacGrid::displaced_air_density_anomaly produce exact 0.0 thermal shift.
        let fg_iso_ref =
            FluidGravityGrid::from_density_anomaly(dims, &iso_anom, MovingBallOracleControl::None).unwrap();
        let s_iso_ref = fg_iso_ref.sample(probe_above);
        let phi_iso_ref = reader.phase(tower, &fg_iso_ref, readout);

        let mut grid_zero_theta = FluidGridF64::new(dims, grid.params, stamped.mask.clone()).unwrap();
        grid_zero_theta.theta.fill(0.0);
        let fg_zero_theta =
            FluidGravityGrid::from_mac_grid(&grid_zero_theta, stamped, MovingBallOracleControl::None)
                .unwrap();
        let s_zt = fg_zero_theta.sample(probe_above);
        let phi_zt = reader.phase(tower, &fg_zero_theta, readout);
        assert_eq!(s_zt.potential_j_kg - s_iso_ref.potential_j_kg, 0.0);
        assert_eq!(s_zt.accel_m_s2 - s_iso_ref.accel_m_s2, Vec3::ZERO);
        assert_eq!(s_zt.gradient_zz() - s_iso_ref.gradient_zz(), 0.0);
        assert_eq!(phi_zt - phi_iso_ref, 0.0);

        let zero_beta_params = FluidParams { beta: 0.0, ..grid.params };
        let mut grid_zero_beta = FluidGridF64::new(dims, zero_beta_params, stamped.mask.clone()).unwrap();
        grid_zero_beta.theta.copy_from_slice(&grid.theta);
        let fg_zero_beta =
            FluidGravityGrid::from_mac_grid(&grid_zero_beta, stamped, MovingBallOracleControl::None).unwrap();
        let s_zb = fg_zero_beta.sample(probe_above);
        let phi_zb = reader.phase(tower, &fg_zero_beta, readout);
        assert_eq!(s_zb.potential_j_kg - s_iso_ref.potential_j_kg, 0.0);
        assert_eq!(s_zb.accel_m_s2 - s_iso_ref.accel_m_s2, Vec3::ZERO);
        assert_eq!(s_zb.gradient_zz() - s_iso_ref.gradient_zz(), 0.0);
        assert_eq!(phi_zb - phi_iso_ref, 0.0);

        let fg_body_ref = FluidGravityGrid::from_mac_grid_with_body(
            &grid_zero_theta,
            stamped,
            MovingBallOracleControl::None,
        )
        .unwrap();
        let fg_body_zb = FluidGravityGrid::from_mac_grid_with_body(
            &grid_zero_beta,
            stamped,
            MovingBallOracleControl::None,
        )
        .unwrap();
        assert_eq!(fg_body_zb.potential(probe_above) - fg_body_ref.potential(probe_above), 0.0);
        assert_eq!(fg_body_zb.acceleration(probe_above) - fg_body_ref.acceleration(probe_above), Vec3::ZERO);
        assert_eq!(fg_body_zb.gradient_zz(probe_above) - fg_body_ref.gradient_zz(probe_above), 0.0);
        assert_eq!(
            reader.phase(tower, &fg_body_zb, readout) - reader.phase(tower, &fg_body_ref, readout),
            0.0
        );
    };

    let body = mb_sphere_body(0.24, Vec3::new(-0.15, 0.0, 0.85), Vec3::new(0.4, 0.0, 0.0), 1000.0);
    let mut grid = FluidGridF64::new(dims, params, SolidMask::sealed_box(dims)).unwrap();
    grid.add_thermal_blob(Vec3::new(0.0, 0.0, 1.05), 0.30, 10.0);

    // 1. Verify initially (t = 0) before stepping.
    let stamped0 = stamp_bodies(dims, &[body], StampControl::None).unwrap();
    grid.apply_moving_bodies(&stamped0).unwrap();
    verify_snapshot("initial(t=0)", &grid, &stamped0);

    // 2. Step coupled moving body + thermal wake forward cleanly and verify evolved state.
    let dt = 0.025;
    let mut cur_body = body;
    for _ in 0..8 {
        grid.step_with_moving_bodies(&[cur_body], dt, StampControl::None).unwrap();
        cur_body.centre = cur_body.centre + cur_body.velocity * dt;
    }
    let stamped = stamp_bodies(dims, &[cur_body], StampControl::None).unwrap();
    grid.apply_moving_bodies(&stamped).unwrap();
    verify_snapshot("evolved(8 steps)", &grid, &stamped);
}

#[test]
fn mb5_cuboid_kernel_self_consistency_and_poisson_trace() {
    use crate::constants::BIG_G;

    let side = 0.25;
    let rho = 1200.0;
    let mass = rho * side * side * side;

    // Test inside, near prism (< 3*side), intermediate split (3..6*side), and far multipole regimes.
    let points = [
        Vec3::new(0.03, -0.02, 0.04), // inside prism
        Vec3::new(0.48, 0.11, 0.15),  // near prism (< 3*side = 0.75), away from T_ii nodal cones
        Vec3::new(0.85, 0.25, -0.30), // intermediate 8-way split (~0.94 m)
        Vec3::new(2.10, -0.80, 3.20), // far multipole series
    ];

    for (idx, p) in points.into_iter().enumerate() {
        let scale_len = p.length().max(side);
        let eps_g = 5e-4 * scale_len;
        let eps_t = 8e-3 * scale_len;
        let (v, g, t_diag) = cube_field_over_g(mass, side, p);
        let v_ref = cube_potential(mass, side, p);
        assert!(rel_err(v, v_ref) < 1e-13, "point {idx} V mismatch: {v} vs {v_ref}");

        // 4th-order central finite differences of cube_potential for g, and 6th-order central
        // finite differences of cube_potential (plus 4th-order FD of g) for T_ii.
        let axes = [Vec3::X, Vec3::Y, Vec3::Z];
        for (ax_idx, axis) in axes.into_iter().enumerate() {
            let gp2 = cube_potential(mass, side, p + axis * (2.0 * eps_g));
            let gp1 = cube_potential(mass, side, p + axis * eps_g);
            let gm1 = cube_potential(mass, side, p - axis * eps_g);
            let gm2 = cube_potential(mass, side, p - axis * (2.0 * eps_g));
            let g_fd = -(-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * eps_g);

            let tp3 = cube_potential(mass, side, p + axis * (3.0 * eps_t));
            let tp2 = cube_potential(mass, side, p + axis * (2.0 * eps_t));
            let tp1 = cube_potential(mass, side, p + axis * eps_t);
            let tm1 = cube_potential(mass, side, p - axis * eps_t);
            let tm2 = cube_potential(mass, side, p - axis * (2.0 * eps_t));
            let tm3 = cube_potential(mass, side, p - axis * (3.0 * eps_t));
            let d2v = ((tp3 + tm3) / 90.0 - 3.0 * (tp2 + tm2) / 20.0 + 1.5 * (tp1 + tm1)
                - 49.0 * v_ref / 18.0)
                / (eps_t * eps_t);
            let t_fd = -d2v;

            let (_, gv_p2, _) = cube_field_over_g(mass, side, p + axis * (2.0 * eps_g));
            let (_, gv_p1, _) = cube_field_over_g(mass, side, p + axis * eps_g);
            let (_, gv_m1, _) = cube_field_over_g(mass, side, p - axis * eps_g);
            let (_, gv_m2, _) = cube_field_over_g(mass, side, p - axis * (2.0 * eps_g));
            let g_comp = |vec: Vec3| match ax_idx {
                0 => vec.x,
                1 => vec.y,
                _ => vec.z,
            };
            let t_from_g =
                (-g_comp(gv_p2) + 8.0 * g_comp(gv_p1) - 8.0 * g_comp(gv_m1) + g_comp(gv_m2)) / (12.0 * eps_g);

            let g_val = g_comp(g);
            let t_val = g_comp(t_diag);
            assert!(
                (g_val - g_fd).abs() / g.length() < 1e-10,
                "point {idx} axis {ax_idx} g err={:.3e}",
                (g_val - g_fd).abs() / g.length()
            );
            assert!(
                (t_val - t_fd).abs() / t_diag.length() < 1e-10,
                "point {idx} axis {ax_idx} T_ii (6th-order FD of V) err={:.3e}",
                (t_val - t_fd).abs() / t_diag.length()
            );
            assert!(
                (t_val - t_from_g).abs() / t_diag.length() < 1e-10,
                "point {idx} axis {ax_idx} T_ii (FD of g) err={:.3e}",
                (t_val - t_from_g).abs() / t_diag.length()
            );
        }

        let trace = (t_diag.x + t_diag.y + t_diag.z) * BIG_G;
        if idx == 0 {
            let expected = -4.0 * std::f64::consts::PI * BIG_G * rho;
            assert!(rel_err(trace, expected) < 1e-13, "Poisson inside trace {trace} vs {expected}");
        } else {
            let scale = (t_diag.z * BIG_G).abs();
            assert!(trace.abs() / scale < 1e-13, "Laplace outside trace {trace} / {scale}");
        }
    }

    // Paired failing controls for MB5: wrong sign on T_zz breaks Poisson trace & FD consistency,
    // and monopole-only approximation near a cube (omitting multipole/prism terms) fails < 1e-2.
    let p_near = Vec3::new(0.31, -0.19, 0.42);
    let (_, _, t_near) = cube_field_over_g(mass, side, p_near);
    let r_near = p_near.length();
    let tzz_mono = mass * (3.0 * p_near.z * p_near.z - r_near * r_near) / r_near.powi(5);
    assert!(rel_err(tzz_mono, t_near.z) > 1e-2, "monopole-only control near cube must fail");
    let p_in = points[0];
    let (_, _, t_in) = cube_field_over_g(mass, side, p_in);
    let wrong_trace = (t_in.x + t_in.y - t_in.z) * BIG_G;
    let expected_trace = -4.0 * std::f64::consts::PI * BIG_G * rho;
    assert!(rel_err(wrong_trace, expected_trace) > 0.1, "wrong-sign T_zz control must fail Poisson trace");

    // Input validation guards.
    let dims = oracle_dims(8);
    assert!(matches!(
        FluidGravityGrid::from_density_anomaly(dims, &[0.0; 4], MovingBallOracleControl::None),
        Err(FluidError::MaskMismatch(_))
    ));
    assert!(matches!(
        ArchimedesSphereOracle::new(0.0, 1.0, 1.0, Vec3::ZERO, Vec3::ZERO, 0.0),
        Err(FluidError::InvalidParams(_))
    ));
    let box_body = StampedBody {
        shape: BodyShape::Box { half_extents: Vec3::new(0.1, 0.1, 0.1) },
        centre: Vec3::ZERO,
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 100.0,
    };
    assert!(matches!(
        MovingBallGridSource::new(dims, box_body, 1.2, 3e-3, 0.0, None, MovingBallOracleControl::None),
        Err(FluidError::InvalidParams(_))
    ));
}

#[test]
fn slow_mb_grid_refinement_64() {
    use crate::forward::{Instrument, Mass, Reader};
    use crate::time::Time;

    let rho0 = FluidParams::default().rho0;
    let beta = FluidParams::default().beta;
    let radius = 0.30;
    let centre = Vec3::new(-0.35, -0.02, 1.01);
    let vel = Vec3::new(0.35, 0.0, 0.0);
    let field_pt = Vec3::new(1.10, 0.0, 1.01);
    let tower = Vec3::new(1.10, 0.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(1.46);

    // 1. MB1 neutral buoyancy 16/32/64 refinement.
    let neutral = mb_sphere_body(radius, centre, Vec3::ZERO, rho0);
    let bare_s = sphere_sample(neutral.mass_kg(), radius, field_pt - centre);
    let bare_src = Mass {
        mass: neutral.mass_kg(),
        radius,
        position: |_| centre,
        exists: (Time::MIN, Time::MAX),
        breaks: Vec::new(),
    };
    let bare_phi = reader.phase(tower, &bare_src, readout);

    let mut mb1_errs = Vec::new();
    for n in [16usize, 32, 64] {
        let dims = oracle_dims(n);
        let src =
            MovingBallGridSource::new(dims, neutral, rho0, beta, 0.0, None, MovingBallOracleControl::None)
                .unwrap();
        let s = src.sample(field_pt, readout).unwrap();
        let phi = read_moving_ball_interferometer_phase(&instrument, tower, &src, readout);
        let err = (s.accel_m_s2.length() / bare_s.accel_m_s2.length())
            .max(s.gradient_zz().abs() / bare_s.gradient_zz().abs())
            .max(phi.abs() / bare_phi.abs());
        mb1_errs.push((1.6 / n as f64, err));
    }
    let p_mb1 = (mb1_errs[0].1 / mb1_errs[2].1).log2() / 2.0;
    eprintln!("slow MB1 16/32/64 residuals={mb1_errs:?}, p={p_mb1:.3}");
    assert!(p_mb1 >= 1.8 && mb1_errs[2].1 < 1e-4);

    // 2. MB2/MB3 dynamic moving helium and 3*rho0 16/32/64 refinement.
    for rho_body in [0.164_f64, 3.0 * rho0] {
        let ora = ArchimedesSphereOracle::new(radius, rho_body, rho0, centre, vel, 0.0).unwrap();
        let ora_phi = reader.phase(tower, &ora, readout);
        let body = mb_sphere_body(radius, centre, vel, rho_body);
        let mut errs = Vec::new();
        for n in [16usize, 32, 64] {
            let dims = oracle_dims(n);
            let src =
                MovingBallGridSource::new(dims, body, rho0, beta, 0.0, None, MovingBallOracleControl::None)
                    .unwrap();
            let phi = read_moving_ball_interferometer_phase(&instrument, tower, &src, readout);
            errs.push((1.6 / n as f64, rel_err(phi, ora_phi)));
        }
        let p = (errs[0].1 / errs[2].1).log2() / 2.0;
        eprintln!("slow MB2/MB3 rho={rho_body:.3} 16/32/64 phase errs={errs:?}, p={p:.3}");
        assert!(p >= 1.8 && errs[2].1 < 1e-3);
    }
}

cav_validate::case! {
    test: validation_moving_ball_archimedes,
    name: "fluid.moving_ball_archimedes",
    subsystem: "fluid",
    slice: "S8",
    reference: ClosedForm,
    against: "Analytic Archimedes displaced-air sphere oracle m_eff = (rho_body - rho_0) * V_sphere in g_z, T_zz, and AION-10 interferometer phase on 32^3 grid (helium, 3*rho_0, and neutral buoyancy)",
    unit: Relative,
    tolerance: 0.01,
    measure: {
        use crate::forward::{Instrument, Mass, Reader};
        use crate::time::Time;

        let rho0 = FluidParams::default().rho0;
        let beta = FluidParams::default().beta;
        let dims = oracle_dims(32);
        let radius = 0.30;
        let centre = Vec3::new(-0.35, -0.02, 1.01);
        let vel = Vec3::new(0.35, 0.0, 0.0);
        let field_pt = Vec3::new(0.0, 0.0, 2.25);
        let tower = Vec3::new(1.05, 0.0, 0.0);
        let instrument = Instrument::aion10();
        let reader = Reader::new(instrument);
        let readout = Time::from(1.46);

        let mut worst = 0.0_f64;
        for rho_body in [0.164_f64, 3.0 * rho0, 1000.0] {
            let ora = ArchimedesSphereOracle::new(radius, rho_body, rho0, centre, vel, 0.0).unwrap();
            let ora_s = ora.sample(field_pt, readout);
            let ora_phi = reader.phase(tower, &ora, readout);
            let body = mb_sphere_body(radius, centre, vel, rho_body);
            let src = MovingBallGridSource::new(
                dims,
                body,
                rho0,
                beta,
                0.0,
                None,
                MovingBallOracleControl::None,
            )
            .unwrap();
            let s = src.sample(field_pt, readout).unwrap();
            let phi = read_moving_ball_interferometer_phase(&instrument, tower, &src, readout);
            worst = worst
                .max(rel_err(s.accel_m_s2.z, ora_s.accel_m_s2.z))
                .max(rel_err(s.gradient_zz(), ora_s.gradient_zz()))
                .max(rel_err(phi, ora_phi));
        }

        // Neutral buoyancy cancellation relative to bare body signal.
        let neutral = mb_sphere_body(radius, centre, Vec3::ZERO, rho0);
        let bare_src = Mass {
            mass: neutral.mass_kg(),
            radius,
            position: |_| centre,
            exists: (Time::MIN, Time::MAX),
            breaks: Vec::new(),
        };
        let bare_phi = reader.phase(tower, &bare_src, readout);
        let src_n = MovingBallGridSource::new(
            dims,
            neutral,
            rho0,
            beta,
            0.0,
            None,
            MovingBallOracleControl::None,
        )
        .unwrap();
        let cancel_phi = read_moving_ball_interferometer_phase(&instrument, tower, &src_n, readout);
        worst = worst.max(cancel_phi.abs() / bare_phi.abs());

        // Paired failing controls must fail.
        let helium = mb_sphere_body(radius, centre, vel, 0.164);
        let ora_he = ArchimedesSphereOracle::new(radius, 0.164, rho0, centre, vel, 0.0).unwrap();
        let ora_he_phi = reader.phase(tower, &ora_he, readout);
        for ctrl in [
            MovingBallOracleControl::OmitDisplacedAirControl,
            MovingBallOracleControl::WrongSignAnomalyControl,
        ] {
            let bad = MovingBallGridSource::new(dims, helium, rho0, beta, 0.0, None, ctrl).unwrap();
            let bad_phi = read_moving_ball_interferometer_phase(&instrument, tower, &bad, readout);
            assert!(rel_err(bad_phi, ora_he_phi) > 0.5, "control {ctrl:?} must fail");
        }

        cav_validate::Measured::Error(worst)
    },
}

cav_validate::case! {
    test: validation_slow_moving_ball_convergence,
    name: "fluid.moving_ball_convergence",
    subsystem: "fluid",
    slice: "S8",
    reference: ClosedForm,
    against: "Spatial convergence (p >= 1.8) of moving-ball Archimedes interferometer phase against closed-form m_eff = (rho_body - rho_0) * V_sphere across 16^3, 32^3, 64^3",
    unit: Relative,
    tolerance: 0.001,
    measure: {
        use crate::forward::{Instrument, Reader};
        use crate::time::Time;

        let rho0 = FluidParams::default().rho0;
        let beta = FluidParams::default().beta;
        let radius = 0.30;
        let rho_body = 3.0 * rho0;
        let centre = Vec3::new(-0.35, 0.02, 1.00);
        let vel = Vec3::new(0.35, 0.0, 0.0);
        let tower = Vec3::new(1.05, 0.0, 0.0);
        let instrument = Instrument::aion10();
        let reader = Reader::new(instrument);
        let readout = Time::from(1.46);

        let ora = ArchimedesSphereOracle::new(radius, rho_body, rho0, centre, vel, 0.0).unwrap();
        let ora_phi = reader.phase(tower, &ora, readout);
        let body = mb_sphere_body(radius, centre, vel, rho_body);

        let mut pts = Vec::new();
        for n in [16usize, 32, 64] {
            let dims = oracle_dims(n);
            let src = MovingBallGridSource::new(
                dims,
                body,
                rho0,
                beta,
                0.0,
                None,
                MovingBallOracleControl::None,
            )
            .unwrap();
            let phi = read_moving_ball_interferometer_phase(&instrument, tower, &src, readout);
            pts.push((1.6 / n as f64, rel_err(phi, ora_phi)));
        }
        let p = cav_validate::fitted_order(&pts).expect("fitted convergence order");
        eprintln!("validation_slow_moving_ball_convergence 16/32/64 pts={pts:?}, p={p:.3}");
        assert!(p >= 1.8, "expected spatial convergence order >= 1.8, got {p:.3}");
        cav_validate::Measured::Error(pts[2].1)
    },
}

#[test]
fn rc1_tower_response_map_cuboid_far_field_symmetry_and_controls() {
    use crate::forward::{Channel, Instrument, Mass, Reader};
    use crate::time::Time;

    let dims = FluidDims::new(6, 6, 8, 0.25, Vec3::new(-0.75, -0.75, -0.25)).unwrap();
    let tower = Vec3::new(0.0, 0.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(1.46);

    for channel in Channel::ALL {
        let spec = FluidResponseSpec::new(0, tower, instrument, channel).unwrap();
        let map = FluidResponseMap::build(dims, spec, FluidResponseControl::None).unwrap();

        // Cell-for-cell exact match against direct single-cell FluidGravityGrid + Reader (< 1e-13).
        let h3 = dims.h * dims.h * dims.h;
        let mut worst_cell_rel = 0.0_f64;
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let idx = dims.cell_idx(i, j, k);
                    let w_mass = map.cell_mass_weight(i, j, k);
                    assert!(
                        w_mass.is_finite(),
                        "response weight must be finite everywhere (even on atom path)"
                    );
                    let w_dens = map.cell_density_weight(i, j, k);
                    assert!((w_dens - w_mass * h3).abs() <= 1e-15 * w_mass.abs().max(1.0));

                    // Sample representative cells (including near/on the tower axis and corners).
                    if (i == 2 && j == 2) || (i == 0 && j == 0 && k == 0) || (i == 5 && j == 3 && k == 7) {
                        let mut one_cell = vec![0.0_f64; dims.cell_count()];
                        one_cell[idx] = 1.0 / h3; // 1 kg cell mass
                        let fg = FluidGravityGrid::from_density_anomaly(
                            dims,
                            &one_cell,
                            MovingBallOracleControl::None,
                        )
                        .unwrap();
                        let direct = reader.read(tower, &fg, readout).channel(channel, instrument.sign);
                        worst_cell_rel = worst_cell_rel.max(rel_err(w_mass, direct));
                    }
                }
            }
        }
        assert!(worst_cell_rel < 1e-13, "{channel:?}: worst cell rel err {worst_cell_rel:.3e}");
        eprintln!("RC1 {channel:?}: worst_cell_rel={worst_cell_rel:.3e}");

        // Exact x/y mirror symmetry around centred tower at (0, 0, 0).
        let max_w = map.mass_weights_rad_kg.iter().map(|w| w.abs()).fold(0.0_f64, f64::max);
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx / 2 {
                    let w0 = map.cell_mass_weight(i, j, k);
                    let wx = map.cell_mass_weight(dims.nx - 1 - i, j, k);
                    let wy = map.cell_mass_weight(i, dims.ny - 1 - j, k);
                    assert!((w0 - wx).abs() <= 1e-14 * max_w && (w0 - wy).abs() <= 1e-14 * max_w);
                }
            }
        }
    }

    // Far-field probe-grid agreement (< 1% for r >= 8h), O(h^4/r^4) hexadecapole decay, and 1/r^3 gradiometer falloff.
    let side = 0.5_f64;
    let mut prev_pt_err = f64::INFINITY;
    for r in [4.0_f64, 8.0, 16.0] {
        let p_dims =
            FluidDims::new(1, 1, 1, side, Vec3::new(r - 0.5 * side, -0.5 * side, -0.5 * side)).unwrap();
        let spec = FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).unwrap();
        let map = FluidResponseMap::build(p_dims, spec, FluidResponseControl::None).unwrap();
        let w_cube = map.mass_weights_rad_kg[0];
        let pt_src = Mass::point(1.0, move |_| Vec3::new(r, 0.0, 0.0));
        let w_point = reader.phase(tower, &pt_src, readout);
        let pt_err = rel_err(w_cube, w_point);
        assert!(pt_err < 1e-2, "r={r}: cube vs point rel err {pt_err:.3e}");
        assert!(pt_err < prev_pt_err, "r={r}: cuboid-vs-point discrepancy ({pt_err:.3e}) must shrink");
        prev_pt_err = pt_err;
    }
    let mut far_w = Vec::new();
    for r in [64.0_f64, 128.0] {
        let p_dims =
            FluidDims::new(1, 1, 1, side, Vec3::new(r - 0.5 * side, -0.5 * side, -0.5 * side)).unwrap();
        let spec = FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).unwrap();
        let map = FluidResponseMap::build(p_dims, spec, FluidResponseControl::None).unwrap();
        far_w.push(map.mass_weights_rad_kg[0].abs());
    }
    // For r = 64 -> 128 m (r >> Δr = 5 m), |W| decays as r^-3 (~8x reduction per 2x distance).
    let ratio = far_w[0] / far_w[1];
    assert!((ratio - 8.0).abs() < 0.3, "expected ~1/r^3 gradiometer falloff (8x), got {ratio:.3}");
    eprintln!("RC1 far-field r=64->128 ratio={ratio:.4}");

    // Thermal sensitivity weights W_theta = -rho0 * beta * V * W_mass.
    let rho0 = 1.204;
    let beta = 3.4e-3;
    let p_dims = FluidDims::new(2, 2, 2, 0.4, Vec3::new(-0.4, -0.4, 0.0)).unwrap();
    let spec = FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).unwrap();
    let map = FluidResponseMap::build(p_dims, spec, FluidResponseControl::None).unwrap();
    let w_th = map.thermal_weights_rad_k(rho0, beta);
    for (idx, (&wt, &wr)) in w_th.iter().zip(map.density_weights_rad_per_kg_m3.iter()).enumerate() {
        assert!((wt - (-rho0 * beta * wr)).abs() <= 1e-15, "thermal weight mismatch at {idx}");
    }

    // Paired failing controls: PointSingularControl (arm collision produces NaN/Inf or >100% error) &
    // OmitGeometryWeightControl (uniform 1.0 fails far-field probe and 1/r^3 falloff).
    let arm_rise = instrument.arms()[0].rise(instrument.half_sequence);
    let arm_dims = FluidDims::new(1, 1, 1, 0.2, Vec3::new(-0.1, -0.1, arm_rise - 0.1)).unwrap();
    let arm_spec = FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).unwrap();
    let safe_arm = FluidResponseMap::build(arm_dims, arm_spec, FluidResponseControl::None).unwrap();
    assert!(safe_arm.mass_weights_rad_kg[0].is_finite());
    let singular =
        FluidResponseMap::build(arm_dims, arm_spec, FluidResponseControl::PointSingularControl).unwrap();
    assert!(
        !singular.mass_weights_rad_kg[0].is_finite()
            || rel_err(singular.mass_weights_rad_kg[0], safe_arm.mass_weights_rad_kg[0]) > 1.0,
        "PointSingularControl must fail on arm cell, got {}",
        singular.mass_weights_rad_kg[0]
    );
    let omit_dims =
        FluidDims::new(1, 1, 1, side, Vec3::new(8.0 - 0.5 * side, -0.5 * side, -0.5 * side)).unwrap();
    let omit = FluidResponseMap::build(omit_dims, arm_spec, FluidResponseControl::OmitGeometryWeightControl)
        .unwrap();
    let pt_8 = reader.phase(tower, &Mass::point(1.0, |_| Vec3::new(8.0, 0.0, 0.0)), readout);
    assert!(rel_err(omit.mass_weights_rad_kg[0], pt_8) > 0.5);
}

#[test]
fn rc2_signed_contribution_conservation_linearity_and_null_checks() {
    use crate::forward::{Channel, Instrument, Reader};
    use crate::time::Time;

    let dims = FluidDims::new(8, 8, 8, 0.25, Vec3::new(-1.0, -1.0, 0.0)).unwrap();
    let tower = Vec3::new(0.95, 0.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(1.46);

    // Build a coupled moving-ball + buoyant thermal plume grid.
    let mask = SolidMask::sealed_box(dims);
    let mut grid = FluidGridF64::new(dims, FluidParams::default(), mask).unwrap();
    grid.add_thermal_blob(Vec3::new(-0.2, 0.1, 1.0), 0.45, 8.0);
    grid.add_thermal_blob(Vec3::new(0.3, -0.2, 1.5), 0.35, -3.5);
    let ball = StampedBody {
        shape: BodyShape::Sphere { radius: 0.28 },
        centre: Vec3::new(-0.15, 0.05, 0.9),
        velocity: Vec3::new(0.2, 0.0, 0.0),
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 2.5 * grid.params.rho0,
    };
    let stamped = stamp_bodies(dims, &[ball], StampControl::None).unwrap();
    grid.step_with_moving_bodies(&[ball], 0.01, StampControl::None).unwrap();

    let fg = FluidGravityGrid::from_mac_grid(&grid, &stamped, MovingBallOracleControl::None).unwrap();

    for channel in Channel::ALL {
        let spec = FluidResponseSpec::new(0, tower, instrument, channel).unwrap();
        let resp = FluidResponseMap::build(dims, spec, FluidResponseControl::None).unwrap();

        let contrib_mac = resp.contribute_mac_grid(&grid, Some(&stamped)).unwrap();
        let contrib_fg = resp.contribute_gravity_grid(&fg).unwrap();
        let direct = reader.read(tower, &fg, readout).channel(channel, instrument.sign);

        assert!(
            rel_err(contrib_mac.total_phase_rad, direct) < 1e-12,
            "{channel:?}: MAC contrib {:.15e} vs direct {:.15e}",
            contrib_mac.total_phase_rad,
            direct
        );
        assert!(
            rel_err(contrib_fg.total_phase_rad, direct) < 1e-12,
            "{channel:?}: GravityGrid contrib {:.15e} vs direct {:.15e}",
            contrib_fg.total_phase_rad,
            direct
        );
        let dot_dens = resp.dot_density_anomaly(&grid.displaced_air_density_anomaly(&stamped)).unwrap();
        assert!(rel_err(dot_dens, direct) < 1e-12);
        eprintln!(
            "RC2 {channel:?}: mac_rel={:.3e}, fg_rel={:.3e}, dot_rel={:.3e}",
            rel_err(contrib_mac.total_phase_rad, direct),
            rel_err(contrib_fg.total_phase_rad, direct),
            rel_err(dot_dens, direct)
        );
    }

    // Superposition / linearity check (< 1e-14).
    let spec = FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).unwrap();
    let resp = FluidResponseMap::build(dims, spec, FluidResponseControl::None).unwrap();
    let n = dims.cell_count();
    let rho_a: Vec<f64> = (0..n).map(|i| 0.01 * ((i as f64 * 0.37).sin())).collect();
    let rho_b: Vec<f64> = (0..n).map(|i| 0.02 * ((i as f64 * 0.71).cos())).collect();
    let (alpha, beta) = (1.75_f64, -0.65_f64);
    let rho_ab: Vec<f64> = rho_a.iter().zip(rho_b.iter()).map(|(&a, &b)| alpha * a + beta * b).collect();

    let ca = resp.contribute_density_anomaly(&rho_a).unwrap();
    let cb = resp.contribute_density_anomaly(&rho_b).unwrap();
    let cab = resp.contribute_density_anomaly(&rho_ab).unwrap();
    let combined = FluidContributionMap::linear_combine(&ca, alpha, &cb, beta).unwrap();
    assert!(rel_err(cab.total_phase_rad, combined.total_phase_rad) < 1e-14);
    for (x, y) in cab.cell_phase_rad.iter().zip(combined.cell_phase_rad.iter()) {
        assert!((x - y).abs() <= 1e-14 * cab.total_phase_rad.abs().max(1e-30));
    }

    // Hydrostatic rest (theta == 0, no body) produces exact 0.0 everywhere.
    let quiet = FluidGridF64::new(dims, FluidParams::default(), SolidMask::sealed_box(dims)).unwrap();
    let quiet_map = resp.contribute_mac_grid(&quiet, None).unwrap();
    assert_eq!(quiet_map.total_phase_rad, 0.0);
    assert!(quiet_map.cell_phase_rad.iter().all(|&c| c == 0.0));

    // Antisymmetric mirror-pair density anomaly about the centred tower plane x = 0 cancels to < 1e-13.
    let sym_tower = Vec3::new(0.0, 0.0, 0.0);
    let sym_spec = FluidResponseSpec::new(0, sym_tower, instrument, Channel::Gradiometer).unwrap();
    let sym_resp = FluidResponseMap::build(dims, sym_spec, FluidResponseControl::None).unwrap();
    let mut anti_rho = vec![0.0_f64; n];
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx / 2 {
                let val = 0.05 * ((i + j + 1) as f64) / (k + 1) as f64;
                anti_rho[dims.cell_idx(i, j, k)] = val;
                anti_rho[dims.cell_idx(dims.nx - 1 - i, j, k)] = -val;
            }
        }
    }
    let anti_contrib = sym_resp.contribute_density_anomaly(&anti_rho).unwrap();
    let anti_summary = anti_contrib.summary(5);
    assert!(anti_summary.abs_sum_rad > 1e-5);
    assert!(
        anti_summary.total_phase_rad.abs() / anti_summary.abs_sum_rad < 1e-13,
        "antisymmetric dipole must cancel, net={:.3e}, abs={:.3e}",
        anti_summary.total_phase_rad,
        anti_summary.abs_sum_rad
    );
    eprintln!(
        "RC2 antisymmetric dipole cancel={:.3e}, superposition_rel={:.3e}",
        anti_summary.total_phase_rad.abs() / anti_summary.abs_sum_rad,
        rel_err(cab.total_phase_rad, combined.total_phase_rad)
    );

    // linear_combine rejects mismatched response specs cleanly.
    let other_spec = FluidResponseSpec::new(1, tower, instrument, Channel::Lower).unwrap();
    let other_contrib = FluidResponseMap::build(dims, other_spec, FluidResponseControl::None)
        .unwrap()
        .contribute_density_anomaly(&rho_b)
        .unwrap();
    assert!(matches!(
        FluidContributionMap::linear_combine(&ca, 1.0, &other_contrib, 1.0),
        Err(FluidError::MaskMismatch(_))
    ));

    // Paired failing controls on the thermal + body grid.
    let direct_g = reader.phase(tower, &fg, readout);
    for bad_ctrl in [
        FluidResponseControl::WrongSignControl,
        FluidResponseControl::AbsoluteContributionControl,
        FluidResponseControl::OmitGeometryWeightControl,
    ] {
        let bad_resp = FluidResponseMap::build(dims, spec, bad_ctrl).unwrap();
        let bad_c = bad_resp.contribute_gravity_grid(&fg).unwrap();
        assert!(
            rel_err(bad_c.total_phase_rad, direct_g) > 0.5,
            "control {bad_ctrl:?} must fail conservation, got {:.3e} vs {direct_g:.3e}",
            bad_c.total_phase_rad
        );
    }
    // AbsoluteContributionControl also breaks antisymmetric cancellation.
    let abs_sym = FluidResponseMap::build(dims, sym_spec, FluidResponseControl::AbsoluteContributionControl)
        .unwrap()
        .contribute_density_anomaly(&anti_rho)
        .unwrap();
    assert!(abs_sym.total_phase_rad / anti_summary.abs_sum_rad > 0.99);
}

#[test]
fn rc3_temporal_response_tensor_and_spatial_summaries() {
    use crate::forward::{Channel, Instrument, Reader};
    use crate::time::Time;

    let dims = FluidDims::new(6, 6, 6, 0.3, Vec3::new(-0.9, -0.9, 0.0)).unwrap();
    let tower = Vec3::new(0.95, 0.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let spec = FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).unwrap();

    // Build a 10-frame time-varying plume series (t = 0.0..=2.25 s, dt = 0.25 s).
    let t_start = Time::from(0.0);
    let frame_dt = 0.25_f64;
    let num_frames = 10usize;
    let mut frames = Vec::with_capacity(num_frames);
    for f_idx in 0..num_frames {
        let t = f_idx as f64 * frame_dt;
        let plume_z = 0.4 + 0.55 * t;
        let mut frame = vec![0.0_f64; dims.cell_count()];
        for k in 0..dims.nz {
            for j in 0..dims.ny {
                for i in 0..dims.nx {
                    let c = dims.cell_centre(i, j, k);
                    let r2 = c.x * c.x + c.y * c.y + (c.z - plume_z) * (c.z - plume_z);
                    let sign = if c.x < 0.0 { 1.0 } else { -0.5 };
                    frame[dims.cell_idx(i, j, k)] = sign * 0.02 * (-r2 / 0.25).exp();
                }
            }
        }
        frames.push(frame);
    }
    let series = FluidFrameSeries::new(dims, t_start, frame_dt, frames).unwrap();

    // Shot at readout = 1.90 s (non-aligned flight [0.44, 1.90] spanning multiple frames).
    let readout = Time::from(1.90);
    let t_map = TemporalResponseMap::build(
        dims,
        spec,
        t_start,
        frame_dt,
        readout,
        num_frames,
        FluidResponseControl::None,
    )
    .unwrap();
    let inst_map = FluidResponseMap::build(dims, spec, FluidResponseControl::None).unwrap();
    let inst_with_breaks =
        FluidResponseMap::build_with_breaks(dims, spec, &t_map.flight_breaks_s(), FluidResponseControl::None)
            .unwrap();

    // 1. Temporal partition of unity: sum_j W[j][i] == W_inst[i] (< 1e-13) on matching quadrature nodes.
    let summed_w = t_map.sum_over_frames();
    let max_w = inst_with_breaks.mass_weights_rad_kg.iter().map(|w| w.abs()).fold(0.0_f64, f64::max);
    let max_pou_err = summed_w
        .iter()
        .zip(inst_with_breaks.mass_weights_rad_kg.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
        / max_w;
    assert!(max_pou_err < 1e-13, "temporal partition of unity err {max_pou_err:.3e}");

    // 2. Temporal conservation against direct Reader::phase(tower, &series, readout) (< 1e-12).
    let t_contrib = t_map.evaluate_series(&series).unwrap();
    let direct = reader.phase(tower, &series, readout);
    let cell_sum: f64 = t_contrib.per_cell_phase_rad.iter().sum();
    let frame_sum: f64 = t_contrib.per_frame_phase_rad.iter().map(|x| x.2).sum();
    assert!(rel_err(t_contrib.total_phase_rad, direct) < 1e-12);
    assert!(rel_err(cell_sum, direct) < 1e-12);
    assert!(rel_err(frame_sum, direct) < 1e-12);
    eprintln!(
        "RC3 temporal: pou={max_pou_err:.3e}, total_rel={:.3e}, cell_sum_rel={:.3e}, frame_sum_rel={:.3e}",
        rel_err(t_contrib.total_phase_rad, direct),
        rel_err(cell_sum, direct),
        rel_err(frame_sum, direct)
    );

    // 3. Spatial & temporal contribution summaries and disjoint box partition.
    let contrib_map = inst_map.contribute_density_anomaly(&series.frames_delta_rho[4]).unwrap();
    let summary = contrib_map.summary(10);
    assert!(rel_err(summary.positive_sum_rad + summary.negative_sum_rad, summary.total_phase_rad) < 1e-14);
    assert!(
        summary.top_cells.len() == 10
            && summary.top_cells_abs_fraction > 0.0
            && summary.top_cells_abs_fraction <= 1.0
    );
    for pair in summary.top_cells.windows(2) {
        assert!(pair[0].abs_phase_rad >= pair[1].abs_phase_rad);
    }
    let left_box = contrib_map.box_sum(0..dims.nx / 2, 0..dims.ny, 0..dims.nz).unwrap();
    let right_box = contrib_map.box_sum(dims.nx / 2..dims.nx, 0..dims.ny, 0..dims.nz).unwrap();
    assert!(rel_err(left_box + right_box, contrib_map.total_phase_rad) < 1e-14);
    let mut left_mask = vec![false; dims.cell_count()];
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx / 2 {
                left_mask[dims.cell_idx(i, j, k)] = true;
            }
        }
    }
    assert!(rel_err(contrib_map.region_sum(&left_mask).unwrap(), left_box) < 1e-14);

    // 4. Paired failing controls: frozen frame at t_launch errs > 5%; WrongSignControl errs 200%.
    let frozen_phi = inst_map.dot_density_anomaly(&series.frames_delta_rho[t_map.first_frame]).unwrap();
    assert!(
        rel_err(frozen_phi, direct) > 0.05,
        "frozen frame control must differ >5%, got {:.3e} vs {direct:.3e}",
        rel_err(frozen_phi, direct)
    );
    let bad_t = TemporalResponseMap::build(
        dims,
        spec,
        t_start,
        frame_dt,
        readout,
        num_frames,
        FluidResponseControl::WrongSignControl,
    )
    .unwrap()
    .evaluate_series(&series)
    .unwrap();
    assert!(rel_err(bad_t.total_phase_rad, direct) > 1.9);

    // 5. Timing mismatches (t_start or frame_dt) and NaN cell protection in summaries.
    let shifted_start =
        FluidFrameSeries::new(dims, t_start.add_exact(0.05), frame_dt, series.frames_delta_rho.clone())
            .unwrap();
    assert!(matches!(t_map.evaluate_series(&shifted_start), Err(FluidError::MaskMismatch(_))));
    let shifted_dt =
        FluidFrameSeries::new(dims, t_start, frame_dt * 1.25, series.frames_delta_rho.clone()).unwrap();
    assert!(matches!(t_map.evaluate_series(&shifted_dt), Err(FluidError::MaskMismatch(_))));

    let mut nan_contrib = contrib_map.clone();
    nan_contrib.cell_phase_rad[0] = f64::NAN;
    let nan_summary = nan_contrib.summary(5);
    assert!(nan_summary.top_cells.iter().all(|c| c.phase_rad.is_finite()));
    assert!(nan_summary.top_cells_abs_fraction.is_finite());
}

cav_validate::case! {
    test: validation_response_and_contribution_conservation,
    name: "fluid.response_and_contribution_conservation",
    subsystem: "fluid",
    slice: "S8",
    reference: ClosedForm,
    against: "Exact conservation sum_i c_i == Phi_fluid (< 1e-12 relative) and temporal W[j][i] partition/dot-product identity against direct Reader::phase",
    unit: Relative,
    tolerance: 1e-12,
    measure: {
        use crate::forward::{Channel, Instrument, Reader};
        use crate::time::Time;

        let dims = FluidDims::new(6, 6, 6, 0.3, Vec3::new(-0.9, -0.9, 0.0)).unwrap();
        let tower = Vec3::new(0.95, 0.0, 0.0);
        let instrument = Instrument::aion10();
        let reader = Reader::new(instrument);
        let readout = Time::from(1.46);

        let mut grid = FluidGridF64::new(dims, FluidParams::default(), SolidMask::sealed_box(dims)).unwrap();
        grid.add_thermal_blob(Vec3::new(-0.15, 0.05, 0.75), 0.45, 5.0);
        let ball = StampedBody {
            shape: BodyShape::Sphere { radius: 0.25 },
            centre: Vec3::new(0.0, 0.1, 0.9),
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            density_kg_m3: 2.0 * grid.params.rho0,
        };
        let stamped = stamp_bodies(dims, &[ball], StampControl::None).unwrap();
        let fg = FluidGravityGrid::from_mac_grid(&grid, &stamped, MovingBallOracleControl::None).unwrap();
        let direct = reader.phase(tower, &fg, readout);

        let spec = FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).unwrap();
        let resp = FluidResponseMap::build(dims, spec, FluidResponseControl::None).unwrap();
        let contrib = resp.contribute_mac_grid(&grid, Some(&stamped)).unwrap();

        let err = rel_err(contrib.total_phase_rad, direct);
        // Paired failing controls must fail.
        for ctrl in [FluidResponseControl::WrongSignControl, FluidResponseControl::OmitGeometryWeightControl] {
            let bad = FluidResponseMap::build(dims, spec, ctrl).unwrap();
            let bad_c = bad.contribute_mac_grid(&grid, Some(&stamped)).unwrap();
            assert!(rel_err(bad_c.total_phase_rad, direct) > 0.5, "control {ctrl:?} must fail");
        }
        cav_validate::Measured::Error(err)
    },
}

#[test]
fn mac_grid_strain_rate_and_pressure_sampling_hold() {
    let dims = FluidDims::new(10, 10, 10, 0.5, Vec3::new(-2.0, -2.0, 0.0)).unwrap();
    let mut grid = FluidGridF64::new(dims, FluidParams::default(), SolidMask::sealed_box(dims)).unwrap();

    // 1. Quiescent flow gives exact 0.0 strain rate and 0.0 pressure everywhere.
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                assert_eq!(grid.cell_strain_rate_mag(i, j, k), 0.0);
            }
        }
    }
    assert_eq!(grid.sample_pressure_trilinear(Vec3::new(0.2, 0.3, 2.1)), 0.0);

    // 2. Linear pressure field p(x,y,z) = 2.5*x - 1.2*y + 0.8*z + 3.0 is recovered to < 1e-12.
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                let c = dims.cell_centre(i, j, k);
                grid.p[dims.cell_idx(i, j, k)] = 2.5 * c.x - 1.2 * c.y + 0.8 * c.z + 3.0;
            }
        }
    }
    let pt = Vec3::new(0.37, -0.41, 2.13);
    let p_expected = 2.5 * pt.x - 1.2 * pt.y + 0.8 * pt.z + 3.0;
    assert!((grid.sample_pressure_trilinear(pt) - p_expected).abs() < 1e-12);
    assert!(grid.is_fluid_at(pt));
    assert!(!grid.is_fluid_at(Vec3::new(99.0, 0.0, 0.0))); // outside domain
    let mut solid_flags = vec![0u8; dims.cell_count()];
    solid_flags[dims.cell_idx(0, 0, 0)] = 1;
    let solid_grid = FluidGridF64::new(
        dims,
        FluidParams::default(),
        SolidMask::from_solid_cells(dims, &solid_flags).unwrap(),
    )
    .unwrap();
    assert!(!solid_grid.is_fluid_at(Vec3::new(-1.9, -1.9, 0.1))); // solid cell (0, 0, 0)

    // 3. Solid-body rotation u = -omega * y, v = omega * x has vorticity = 2*omega and ZERO strain!
    let omega = 1.8;
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            let yc = dims.origin.y + (j as f64 + 0.5) * dims.h;
            for i in 0..=dims.nx {
                grid.u[dims.u_idx(i, j, k)] = -omega * yc;
            }
        }
        for j in 0..=dims.ny {
            for i in 0..dims.nx {
                let xc = dims.origin.x + (i as f64 + 0.5) * dims.h;
                grid.v[dims.v_idx(i, j, k)] = omega * xc;
            }
        }
    }
    assert!(grid.cell_strain_rate_mag(5, 5, 5) < 1e-12);
    assert!((grid.cell_vorticity_mag(5, 5, 5) - 2.0 * omega).abs() < 1e-12);

    // 4. Pure simple shear u_x(z) = gamma * z has strain rate |S| == |gamma|.
    let gamma = 3.4;
    grid.u.fill(0.0);
    grid.v.fill(0.0);
    grid.w.fill(0.0);
    for k in 0..dims.nz {
        let zc = dims.origin.z + (k as f64 + 0.5) * dims.h;
        for j in 0..dims.ny {
            for i in 0..=dims.nx {
                grid.u[dims.u_idx(i, j, k)] = gamma * zc;
            }
        }
    }
    assert!((grid.cell_strain_rate_mag(5, 5, 5) - gamma).abs() < 1e-12);
}
