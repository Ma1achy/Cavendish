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
