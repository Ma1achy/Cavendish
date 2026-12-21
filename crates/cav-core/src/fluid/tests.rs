use super::*;
use crate::voxel::Leaf;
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
