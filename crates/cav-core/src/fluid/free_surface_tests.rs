use std::f64::consts::PI;

use super::free_surface::{
    ClsvofGrid, FreeSurfaceControl, FreeSurfaceParams, plic_alpha_from_volume, plic_subbox_volume,
    plic_volume_unit,
};
use super::{FluidDims, SolidMask};
use crate::Vec3;

/// Builds a discretely divergence-free 3D curl velocity field on a sealed MAC grid from a smooth
/// vector potential `psi = (psi_x, 0, psi_z)` vanishing on all six domain boundary planes.
fn set_divergence_free_3d_vortex(grid: &mut ClsvofGrid, amp_xy: f64, amp_yz: f64) {
    let (nx, ny, nz) = (grid.dims.nx, grid.dims.ny, grid.dims.nz);
    let h = grid.dims.h;
    let lx = nx as f64 * h;
    let ly = ny as f64 * h;
    let lz = nz as f64 * h;

    let psi_z = |x: f64, y: f64, z: f64| -> f64 {
        let sx = (PI * x / lx).sin();
        let sy = (PI * y / ly).sin();
        let sz = (PI * z / lz).sin();
        amp_xy * sx * sx * sy * sy * sz
    };
    let psi_x = |x: f64, y: f64, z: f64| -> f64 {
        let sx = (PI * x / lx).sin();
        let sy = (PI * y / ly).sin();
        let sz = (PI * z / lz).sin();
        amp_yz * sx * sy * sy * sz * sz
    };

    let inv_h = 1.0 / h;
    // Compute u, v, w from discrete edge potentials on grid edges so discrete div == 0 identically.
    for k in 0..nz {
        let zc = (k as f64 + 0.5) * h;
        for j in 0..ny {
            let y0 = (j as f64) * h;
            let y1 = y0 + h;
            for i in 0..=nx {
                let xn = (i as f64) * h;
                let idx = grid.dims.u_idx(i, j, k);
                grid.u[idx] = if i == 0 || i == nx || grid.mask.ax[idx] <= 0.0 {
                    0.0
                } else {
                    (psi_z(xn, y1, zc) - psi_z(xn, y0, zc)) * inv_h
                };
            }
        }
    }
    for k in 0..nz {
        let z0 = (k as f64) * h;
        let z1 = z0 + h;
        let zc = 0.5 * (z0 + z1);
        for j in 0..=ny {
            let yn = (j as f64) * h;
            for i in 0..nx {
                let x0 = (i as f64) * h;
                let x1 = x0 + h;
                let xc = 0.5 * (x0 + x1);
                let idx = grid.dims.v_idx(i, j, k);
                grid.v[idx] = if j == 0 || j == ny || grid.mask.ay[idx] <= 0.0 {
                    0.0
                } else {
                    (psi_x(xc, yn, z1) - psi_x(xc, yn, z0)) * inv_h
                        - (psi_z(x1, yn, zc) - psi_z(x0, yn, zc)) * inv_h
                };
            }
        }
    }
    for k in 0..=nz {
        let zn = (k as f64) * h;
        for j in 0..ny {
            let y0 = (j as f64) * h;
            let y1 = y0 + h;
            for i in 0..nx {
                let xc = (i as f64 + 0.5) * h;
                let idx = grid.dims.w_idx(i, j, k);
                grid.w[idx] = if k == 0 || k == nz || grid.mask.az[idx] <= 0.0 {
                    0.0
                } else {
                    -(psi_x(xc, y1, zn) - psi_x(xc, y0, zn)) * inv_h
                };
            }
        }
    }
}

fn run_fs1_plic_and_advection() -> (f64, f64, f64, f64, f64) {
    // 1. Scardovelli-Zaleski round-trip across all 8 sign octants, axis-aligned, 2D, and tiny-m1 corner normals.
    let base_normals = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(1.0, 0.0, 2.0),
        Vec3::new(0.0, 3.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(2.0, 3.0, 4.0),
        Vec3::new(0.2, 0.3, 0.5),
        Vec3::new(0.3, 0.34, 0.36),
        Vec3::new(1e-7, 1e-3, 1.0),
        Vec3::new(1e-9, 0.4, 0.6),
        Vec3::new(1e-14, 0.4, 0.6),
    ];
    let fills = [
        0.0,
        1e-12,
        1e-6,
        1e-3,
        0.02,
        0.1,
        0.25,
        0.37,
        0.499,
        0.5,
        0.501,
        0.63,
        0.75,
        0.9,
        0.999,
        1.0 - 1e-6,
        1.0,
    ];
    let mut max_roundtrip_err = 0.0_f64;
    let mut max_subbox_err = 0.0_f64;
    for base in base_normals {
        for &sx in &[-1.0_f64, 1.0] {
            for &sy in &[-1.0_f64, 1.0] {
                for &sz in &[-1.0_f64, 1.0] {
                    let n = Vec3::new(sx * base.x, sy * base.y, sz * base.z);
                    if n.length() <= 1e-15 {
                        continue;
                    }
                    let nu = n.normalised();
                    for &f in &fills {
                        let alpha = plic_alpha_from_volume(nu, f);
                        let v = plic_volume_unit(nu, alpha);
                        max_roundtrip_err = max_roundtrip_err.max((v - f).abs());

                        let split = 0.31;
                        let v_left = plic_subbox_volume(nu, alpha, [0.0, 0.0, 0.0], [split, 1.0, 1.0]);
                        let v_right = plic_subbox_volume(nu, alpha, [split, 0.0, 0.0], [1.0, 1.0, 1.0]);
                        max_subbox_err = max_subbox_err.max(((v_left + v_right) - f).abs());
                    }
                }
            }
        }
    }
    // Explicit tiny-m1 cancellation stress test: m1 = 1e-14, m2 = 0.4, m3 = 0.6 at f = 0.5 * (v2 + v_mid).
    {
        let m1 = 1e-14_f64;
        let m2 = 0.4_f64;
        let m3 = 0.6_f64 - m1;
        let n_tiny = Vec3::new(m1, m2, m3).normalised();
        let v2 = (3.0 * m2 * m2 - 3.0 * m1 * m2 + m1 * m1) / (6.0 * m2 * m3);
        let v_mid = (2.0 * (m1 + m2) - (m1 + m2)) / (2.0 * m3);
        let f_mid = 0.5 * (v2 + v_mid);
        let alpha_tiny = plic_alpha_from_volume(n_tiny, f_mid);
        let v_tiny = plic_volume_unit(n_tiny, alpha_tiny);
        let err_tiny = (v_tiny - f_mid).abs();
        max_roundtrip_err = max_roundtrip_err.max(err_tiny);
        assert!(err_tiny <= 1e-13, "tiny-m1 PLIC round-trip err {err_tiny:.3e} > 1e-13");
    }
    assert!(max_roundtrip_err <= 1e-13, "PLIC round-trip err {max_roundtrip_err:.3e} > 1e-13");
    assert!(max_subbox_err <= 1e-13, "PLIC subbox err {max_subbox_err:.3e} > 1e-13");

    // 1b. Exact tilted-plane normal preservation on analytic planar cell fill fractions.
    {
        let p_dims = FluidDims::new(10, 10, 10, 0.1, Vec3::ZERO).unwrap();
        let p_mask = SolidMask::sealed_box(p_dims);
        let mut p_grid = ClsvofGrid::new(p_dims, p_mask, FreeSurfaceParams::default()).unwrap();
        let n_true = Vec3::new(0.32, 0.44, 0.84).normalised();
        let x0 = Vec3::new(0.5, 0.5, 0.5);
        let mut p_fill = vec![0.0_f64; p_dims.cell_count()];
        let s1 = n_true.x.abs() + n_true.y.abs() + n_true.z.abs();
        let neg_sum = if n_true.x < 0.0 { n_true.x } else { 0.0 }
            + if n_true.y < 0.0 { n_true.y } else { 0.0 }
            + if n_true.z < 0.0 { n_true.z } else { 0.0 };
        for k in 0..p_dims.nz {
            for j in 0..p_dims.ny {
                for i in 0..p_dims.nx {
                    let c = p_dims.cell_idx(i, j, k);
                    let cell_lo = Vec3::new(i as f64 * p_dims.h, j as f64 * p_dims.h, k as f64 * p_dims.h);
                    let s_unit = n_true.dot(x0 - cell_lo) / p_dims.h;
                    let alpha = (s_unit - neg_sum) / s1;
                    p_fill[c] = plic_volume_unit(n_true, alpha);
                }
            }
        }
        p_grid.set_fill(&p_fill).unwrap();
        let mut max_normal_err = 0.0_f64;
        let mut mixed_checked = 0usize;
        for k in 2..(p_dims.nz - 2) {
            for j in 2..(p_dims.ny - 2) {
                for i in 2..(p_dims.nx - 2) {
                    let c = p_dims.cell_idx(i, j, k);
                    if let Some(plane) = p_grid.plic_planes()[c]
                        && p_grid.fill[c] > 0.05
                        && p_grid.fill[c] < 0.95
                    {
                        max_normal_err = max_normal_err.max((plane.normal - n_true).length());
                        mixed_checked += 1;
                    }
                }
            }
        }
        assert!(mixed_checked > 0);
        assert!(max_normal_err <= 1e-11, "tilted plane normal err {max_normal_err:.3e} > 1e-11");
    }

    // 2. 3D divergence-free rigid translation + 3D vortex shear/rotation (40 steps).
    let dims = FluidDims::new(16, 16, 16, 0.05, Vec3::ZERO).unwrap();
    let mask = SolidMask::sealed_box(dims);
    let mut grid = ClsvofGrid::new(dims, mask.clone(), FreeSurfaceParams::default()).unwrap();
    let drop_c = Vec3::new(0.35, 0.35, 0.42);
    let drop_r = 0.16;
    grid.set_fill_from_sdf(|p| (p - drop_c).length() - drop_r, 8).unwrap();
    let fill_initial = grid.fill.clone();

    // Verify rigid interior translation for 10 steps first (dx = 10 * 0.25 * 0.04 = 0.10 m = 2*h).
    let centroid = |g: &ClsvofGrid| -> Vec3 {
        let mut sum_f = 0.0_f64;
        let mut sum_x = Vec3::ZERO;
        for k in 0..g.dims.nz {
            for j in 0..g.dims.ny {
                for i in 0..g.dims.nx {
                    let f = g.fill[g.dims.cell_idx(i, j, k)];
                    sum_f += f;
                    sum_x = sum_x + g.dims.cell_centre(i, j, k) * f;
                }
            }
        }
        sum_x * (1.0 / sum_f)
    };
    let com_before = centroid(&grid);
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 1..dims.nx {
                let idx = dims.u_idx(i, j, k);
                grid.u[idx] = 0.25;
            }
        }
    }
    let dt = 0.04;
    for _ in 0..10 {
        grid.advect_vof_with_velocity(dt).unwrap();
    }
    assert!(grid.ledger.relative_mass_error() <= 1e-13);
    assert!(grid.ledger.relative_remainder() <= 1e-14);
    let com_after = centroid(&grid);
    let com_err = (com_after - (com_before + Vec3::new(0.10, 0.0, 0.0))).length();
    assert!(com_err <= 0.02 * dims.h, "rigid translation centroid error {com_err:.3e} > 0.02h");
    let mut shifted_l1 = 0.0_f64;
    let total_f0: f64 = fill_initial.iter().sum();
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 2..dims.nx {
                let f_now = grid.fill[dims.cell_idx(i, j, k)];
                let f_ref = fill_initial[dims.cell_idx(i - 2, j, k)];
                shifted_l1 += (f_now - f_ref).abs();
            }
        }
    }
    let shifted_l1_rel = shifted_l1 / total_f0;
    assert!(shifted_l1_rel <= 0.05, "rigid translation shifted L1 {shifted_l1_rel:.3e} > 0.05");

    // Now run 40-step 3D divergence-free shear/rotation (20 forward, 20 reversed).
    grid.set_fill(&fill_initial).unwrap();
    set_divergence_free_3d_vortex(&mut grid, 0.14, 0.12);
    let mut max_div_vortex = 0.0_f64;
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                let du = (grid.u[dims.u_idx(i + 1, j, k)] - grid.u[dims.u_idx(i, j, k)]) / dims.h;
                let dv = (grid.v[dims.v_idx(i, j + 1, k)] - grid.v[dims.v_idx(i, j, k)]) / dims.h;
                let dw = (grid.w[dims.w_idx(i, j, k + 1)] - grid.w[dims.w_idx(i, j, k)]) / dims.h;
                max_div_vortex = max_div_vortex.max((du + dv + dw).abs());
            }
        }
    }
    assert!(max_div_vortex <= 1e-13, "vortex field div {max_div_vortex:.3e} not zero");

    let dt_vortex = 0.015;
    for step in 0..40 {
        if step == 20 {
            for x in &mut grid.u {
                *x = -*x;
            }
            for x in &mut grid.v {
                *x = -*x;
            }
            for x in &mut grid.w {
                *x = -*x;
            }
        }
        grid.advect_vof_with_velocity(dt_vortex).unwrap();
        for &f in &grid.fill {
            assert!((0.0..=1.0).contains(&f), "unbounded fill {f}");
        }
    }
    let rel_mass = grid.ledger.relative_mass_error();
    let rel_rem = grid.ledger.relative_remainder();
    assert!(rel_mass <= 1e-13, "FS1 rel_mass={rel_mass:.3e}");
    assert!(rel_rem <= 1e-14, "FS1 rel_rem={rel_rem:.3e}");

    // Sharpness check: reversed drop matches initial drop cleanly without smearing across domain.
    let l1_shape: f64 = grid.fill.iter().zip(fill_initial.iter()).map(|(&a, &b)| (a - b).abs()).sum::<f64>()
        / fill_initial.iter().sum::<f64>();
    assert!(l1_shape < 0.25, "FS1 interface smeared excessively: L1={l1_shape:.3e}");

    // 3. Paired failing control: PureLevelSetControl.
    let mut ls_ctrl = ClsvofGrid::new(
        dims,
        mask.clone(),
        FreeSurfaceParams { control: FreeSurfaceControl::PureLevelSetControl, ..Default::default() },
    )
    .unwrap();
    ls_ctrl.set_fill(&fill_initial).unwrap();
    set_divergence_free_3d_vortex(&mut ls_ctrl, 0.14, 0.12);
    for step in 0..40 {
        if step == 20 {
            for x in &mut ls_ctrl.u {
                *x = -*x;
            }
            for x in &mut ls_ctrl.v {
                *x = -*x;
            }
            for x in &mut ls_ctrl.w {
                *x = -*x;
            }
        }
        ls_ctrl.advect_vof_with_velocity(dt_vortex).unwrap();
    }
    let ls_mass_err = ls_ctrl.ledger.relative_mass_error();
    assert!(ls_mass_err > 1e-2, "PureLevelSetControl expected mass loss > 1e-2, got {ls_mass_err:.3e}");

    // 4. Paired failing control: ClipVofControl.
    let mut clip_ctrl = ClsvofGrid::new(
        dims,
        mask,
        FreeSurfaceParams { control: FreeSurfaceControl::ClipVofControl, ..Default::default() },
    )
    .unwrap();
    clip_ctrl.set_fill(&fill_initial).unwrap();
    set_divergence_free_3d_vortex(&mut clip_ctrl, 0.14, 0.12);
    for step in 0..40 {
        if step == 20 {
            for x in &mut clip_ctrl.u {
                *x = -*x;
            }
            for x in &mut clip_ctrl.v {
                *x = -*x;
            }
            for x in &mut clip_ctrl.w {
                *x = -*x;
            }
        }
        clip_ctrl.advect_vof_with_velocity(dt_vortex).unwrap();
    }
    let clip_rem_err = clip_ctrl.ledger.relative_remainder();
    assert!(clip_rem_err > 1e-3, "ClipVofControl expected remainder > 1e-3, got {clip_rem_err:.3e}");

    (max_roundtrip_err, rel_mass, rel_rem, ls_mass_err, clip_rem_err)
}

#[test]
fn fs1_plic_geometry_roundtrip_and_conservative_weymouth_yue_advection() {
    let (rt, rel_mass, rel_rem, ls_err, clip_err) = run_fs1_plic_and_advection();
    eprintln!(
        "FS1: plic_rt={rt:.3e}, rel_mass={rel_mass:.3e}, rel_rem={rel_rem:.3e}, pure_ls_err={ls_err:.3e}, clip_rem={clip_err:.3e}"
    );
}

fn run_fs2_still_water() -> (f64, f64, f64, f64, f64) {
    let dims = FluidDims::new(8, 4, 8, 0.1, Vec3::ZERO).unwrap();
    let mask = SolidMask::sealed_box(dims);
    let dt = 0.01;
    let mut worst_u = 0.0_f64;
    let mut worst_div = 0.0_f64;
    let mut worst_mass = 0.0_f64;
    let mut worst_phi_drift = 0.0_f64;

    for z_surf in [3.0 * dims.h, 3.37 * dims.h, 3.73 * dims.h] {
        let mut grid = ClsvofGrid::new(
            dims,
            mask.clone(),
            FreeSurfaceParams { rho_water: 1000.0, gravity: 9.81, ..Default::default() },
        )
        .unwrap();
        grid.set_flat_surface(z_surf).unwrap();
        let phi0 = grid.phi_ls.clone();

        for _ in 0..30 {
            let rep = grid.step(dt).unwrap();
            worst_u = worst_u.max(rep.max_speed);
            worst_div = worst_div.max(rep.max_div_liquid);
            worst_mass =
                worst_mass.max(rep.ledger.relative_mass_error()).max(rep.ledger.relative_remainder());
        }
        let phi_drift: f64 =
            grid.phi_ls.iter().zip(phi0.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0, f64::max);
        worst_phi_drift = worst_phi_drift.max(phi_drift);
    }

    // Also verify tilted-gravity flat hydrostatic equilibrium (non-grid-aligned flat surface)
    // stays at machine rest in production, while FullPressureControl generates genuine spurious
    // liquid-face currents without any control-only A-A bypasses.
    let tilt_point = Vec3::new(0.4, 0.2, 0.42);
    let tilt_normal = Vec3::new(0.25, 0.0, (1.0_f64 - 0.25 * 0.25).sqrt());
    {
        let mut tilt_grid = ClsvofGrid::new(
            dims,
            mask.clone(),
            FreeSurfaceParams { rho_water: 1000.0, gravity: 9.81, ..Default::default() },
        )
        .unwrap();
        tilt_grid.set_hydrostatic_plane(tilt_point, tilt_normal).unwrap();
        let phi0 = tilt_grid.phi_ls.clone();
        for _ in 0..30 {
            let rep = tilt_grid.step(dt).unwrap();
            worst_u = worst_u.max(rep.max_speed);
            worst_div = worst_div.max(rep.max_div_liquid);
            worst_mass =
                worst_mass.max(rep.ledger.relative_mass_error()).max(rep.ledger.relative_remainder());
        }
        let phi_drift: f64 =
            tilt_grid.phi_ls.iter().zip(phi0.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0, f64::max);
        worst_phi_drift = worst_phi_drift.max(phi_drift);
    }

    assert!(worst_u <= 1e-12, "FS2 still water max_speed={worst_u:.3e} > 1e-12");
    assert!(worst_div <= 1e-12, "FS2 max_div={worst_div:.3e} > 1e-12");
    assert!(worst_mass <= 1e-13, "FS2 mass_err={worst_mass:.3e} > 1e-13");
    assert!(worst_phi_drift <= 1e-12, "FS2 phi_drift={worst_phi_drift:.3e} > 1e-12");

    // Paired failing control: FullPressureControl omits hydrostatic subtraction & sub-cell theta.
    let mut bad = ClsvofGrid::new(
        dims,
        mask,
        FreeSurfaceParams {
            rho_water: 1000.0,
            gravity: 9.81,
            control: FreeSurfaceControl::FullPressureControl,
            ..Default::default()
        },
    )
    .unwrap();
    bad.set_hydrostatic_plane(tilt_point, tilt_normal).unwrap();
    let mut bad_max_liq_u = 0.0_f64;
    for _ in 0..10 {
        let _ = bad.step(dt).unwrap();
        bad_max_liq_u = bad_max_liq_u.max(bad.max_liquid_speed());
    }
    assert!(
        bad_max_liq_u > 1e-4,
        "FullPressureControl expected liquid ||u||_inf > 1e-4, got {bad_max_liq_u:.3e}"
    );

    (worst_u, worst_div, worst_mass, worst_phi_drift, bad_max_liq_u)
}

#[test]
fn fs2_still_water_hydrostatic_rest_aligned_and_fractional() {
    let (u, div, mass, phi_drift, bad_u) = run_fs2_still_water();
    eprintln!(
        "FS2: max_u={u:.3e}, max_div={div:.3e}, mass_err={mass:.3e}, phi_drift={phi_drift:.3e}, full_p_ctrl_u={bad_u:.3e}"
    );
}

fn run_fs3_level_set_accuracy() -> (f64, f64, f64, f64) {
    let h = 0.05;
    let dims = FluidDims::new(20, 20, 20, h, Vec3::ZERO).unwrap();
    let mask = SolidMask::sealed_box(dims);
    let mut grid = ClsvofGrid::new(dims, mask, FreeSurfaceParams::default()).unwrap();

    // 1. Tilted plane: n . (x - x0) = 0.
    let plane_n = Vec3::new(0.32, 0.44, 0.84).normalised();
    let plane_x0 = Vec3::new(0.5, 0.5, 0.5);
    grid.set_fill_from_sdf(|p| plane_n.dot(p - plane_x0), 12).unwrap();

    let crossings_plane = grid.smooth_interface_crossings();
    assert!(!crossings_plane.is_empty());
    let mut plane_pos_err = 0.0_f64;
    for pt in &crossings_plane {
        // Ignore outermost boundary-adjacent crossings where stencil hits walls.
        if pt.x > 2.0 * h
            && pt.x < 18.0 * h
            && pt.y > 2.0 * h
            && pt.y < 18.0 * h
            && pt.z > 2.0 * h
            && pt.z < 18.0 * h
        {
            plane_pos_err = plane_pos_err.max(plane_n.dot(*pt - plane_x0).abs());
        }
    }
    let plane_pos_err_h = plane_pos_err / h;

    let mut plane_grad_err = 0.0_f64;
    for k in 2..(dims.nz - 2) {
        for j in 2..(dims.ny - 2) {
            for i in 2..(dims.nx - 2) {
                let c = dims.cell_idx(i, j, k);
                if grid.phi_ls[c].abs() <= 2.5 * h {
                    let gn = grid.level_set_grad_norm(i, j, k);
                    plane_grad_err = plane_grad_err.max((gn - 1.0).abs());
                }
            }
        }
    }
    assert!(plane_pos_err_h <= 0.05, "FS3 plane interface err {plane_pos_err_h:.4}h > 0.05h");
    assert!(plane_grad_err <= 0.1, "FS3 plane |grad phi| - 1 = {plane_grad_err:.4} > 0.1");

    // 2. Sphere of radius R = 6.0 * h.
    let sphere_c = Vec3::new(0.5, 0.5, 0.5);
    let sphere_r = 6.0 * h;
    grid.set_fill_from_sdf(|p| (p - sphere_c).length() - sphere_r, 10).unwrap();

    let crossings_sphere = grid.smooth_interface_crossings();
    assert!(!crossings_sphere.is_empty());
    let mut sphere_pos_err = 0.0_f64;
    for pt in &crossings_sphere {
        let r_err = ((*pt - sphere_c).length() - sphere_r).abs();
        sphere_pos_err = sphere_pos_err.max(r_err);
    }
    let sphere_pos_err_h = sphere_pos_err / h;

    let mut sphere_grad_err = 0.0_f64;
    for k in 2..(dims.nz - 2) {
        for j in 2..(dims.ny - 2) {
            for i in 2..(dims.nx - 2) {
                let c = dims.cell_idx(i, j, k);
                if grid.phi_ls[c].abs() <= 2.5 * h {
                    let gn = grid.level_set_grad_norm(i, j, k);
                    sphere_grad_err = sphere_grad_err.max((gn - 1.0).abs());
                }
            }
        }
    }
    assert!(sphere_pos_err_h <= 0.05, "FS3 sphere interface err {sphere_pos_err_h:.4}h > 0.05h");
    assert!(sphere_grad_err <= 0.1, "FS3 sphere |grad phi| - 1 = {sphere_grad_err:.4} > 0.1");

    // Smooth-vs-voxel PLIC volume and interface-position parity check.
    let analytic_mass = (4.0 / 3.0) * PI * sphere_r.powi(3) * grid.params.rho_water;
    let rel_vol = (grid.liquid_mass_kg() - analytic_mass).abs() / analytic_mass;
    assert!(rel_vol < 1e-2, "FS3 sphere mass parity {rel_vol:.3e} >= 1e-2");

    // Non-circular Smooth-vs-PLIC geometric parity: measure Euclidean distance from every
    // interior zero-level-set crossing point to the nearest reconstructed clipped PLIC polygon.
    let mut max_smooth_plic_dist = 0.0_f64;
    for pt in &crossings_sphere {
        if pt.x > 2.0 * h
            && pt.x < 18.0 * h
            && pt.y > 2.0 * h
            && pt.y < 18.0 * h
            && pt.z > 2.0 * h
            && pt.z < 18.0 * h
        {
            max_smooth_plic_dist = max_smooth_plic_dist.max(grid.nearest_plic_distance(*pt));
        }
    }
    let smooth_plic_err_h = max_smooth_plic_dist / h;
    assert!(
        smooth_plic_err_h <= 0.05,
        "FS3 smooth crossing-to-PLIC polygon dist {smooth_plic_err_h:.4}h > 0.05h"
    );

    (plane_pos_err_h, plane_grad_err, sphere_pos_err_h, sphere_grad_err)
}

#[test]
fn fs3_derived_level_set_eikonal_and_smooth_vs_voxel_parity() {
    let (pp, pg, sp, sg) = run_fs3_level_set_accuracy();
    eprintln!("FS3: plane_pos={pp:.4}h, plane_grad={pg:.4}, sphere_pos={sp:.4}h, sphere_grad={sg:.4}");
}

fn run_fs4_dam_break() -> (f64, f64, f64, f64, f64, f64, f64) {
    let h = 0.05;
    let dims = FluidDims::new(24, 2, 16, h, Vec3::ZERO).unwrap();
    let mask = SolidMask::sealed_box(dims);
    let col_a = 6.0 * h;
    let col_h0 = 10.0 * h;
    let params = FreeSurfaceParams {
        rho_water: 1000.0,
        nu: 1e-6,
        gravity: 9.81,
        z_ref: col_h0,
        no_slip: false,
        ..Default::default()
    };
    let mut grid = ClsvofGrid::new(dims, mask.clone(), params).unwrap();
    grid.set_fill_from_sdf(|p| (p.x - col_a).max(p.z - col_h0), 4).unwrap();

    let front0 = grid.water_front_x(0.5);
    let (_, pe0) = grid.kinetic_and_potential_energy();
    let dt = 0.004;
    let mut prev_front = front0;
    let mut max_div = 0.0_f64;
    let mut ke_final = 0.0_f64;
    let mut pe_final = pe0;

    for _ in 0..48 {
        let rep = grid.step(dt).unwrap();
        max_div = max_div.max(rep.max_div_liquid);
        ke_final = rep.kinetic_energy_j;
        pe_final = rep.potential_energy_j;
        let front = grid.water_front_x(0.5);
        assert!(front + 1e-12 >= prev_front, "dam break front receded: {front} < {prev_front}");
        prev_front = front;
    }

    let front_adv = prev_front - front0;
    assert!(front_adv > 3.0 * h, "dam break front barely moved: {front_adv:.4} <= {:.4}", 3.0 * h);
    assert!(ke_final > 0.0, "dam break kinetic energy must be > 0");
    assert!(pe_final < pe0, "dam break PE must decrease: {pe_final} >= {pe0}");
    assert!(
        ke_final <= pe0 - pe_final,
        "dam break energy bound violated: KE={ke_final:.3e} > dPE={:.3e}",
        pe0 - pe_final
    );

    let rel_mass = grid.ledger.relative_mass_error();
    let rel_rem = grid.ledger.relative_remainder();
    assert!(rel_rem <= 1e-13, "FS4 rel_rem={rel_rem:.3e}");
    assert!(rel_mass <= 1e-13, "FS4 rel_mass={rel_mass:.3e}");
    assert!(max_div <= 1e-11, "FS4 max_div={max_div:.3e}");

    // Paired failing control 1: PureLevelSetControl.
    let mut ls_bad = ClsvofGrid::new(
        dims,
        mask.clone(),
        FreeSurfaceParams { control: FreeSurfaceControl::PureLevelSetControl, ..params },
    )
    .unwrap();
    ls_bad.set_fill_from_sdf(|p| (p.x - col_a).max(p.z - col_h0), 4).unwrap();
    for _ in 0..48 {
        let _ = ls_bad.step(dt).unwrap();
    }
    let ls_mass_err = ls_bad.ledger.relative_mass_error();
    assert!(ls_mass_err > 1e-2, "PureLevelSetControl dam-break mass err={ls_mass_err:.3e} <= 1e-2");

    // Paired failing control 2: ClipVofControl.
    let mut clip_bad = ClsvofGrid::new(
        dims,
        mask,
        FreeSurfaceParams { control: FreeSurfaceControl::ClipVofControl, ..params },
    )
    .unwrap();
    clip_bad.set_fill_from_sdf(|p| (p.x - col_a).max(p.z - col_h0), 4).unwrap();
    for _ in 0..48 {
        let _ = clip_bad.step(dt).unwrap();
    }
    let clip_rem_err = clip_bad.ledger.relative_remainder();
    assert!(clip_rem_err > 1e-3, "ClipVofControl dam-break remainder={clip_rem_err:.3e} <= 1e-3");

    (front_adv / h, ke_final, pe0 - pe_final, rel_mass, rel_rem, max_div, ls_mass_err.min(clip_rem_err))
}

#[test]
fn fs4_dynamic_dam_break_physics_and_mass_conservation() {
    let (adv_h, ke, dpe, rel_mass, rel_rem, max_div, ctrl_min) = run_fs4_dam_break();
    eprintln!(
        "FS4: front_adv={adv_h:.2}h, KE={ke:.3e}J, dPE={dpe:.3e}J, rel_mass={rel_mass:.3e}, rel_rem={rel_rem:.3e}, max_div={max_div:.3e}, min_ctrl_err={ctrl_min:.3e}"
    );
}

cav_validate::case! {
    test: validation_free_surface_clsvof_water,
    name: "fluid.free_surface_clsvof_water",
    subsystem: "fluid",
    slice: "S10",
    reference: ClosedForm,
    against: "CLSVOF free-surface water: Scardovelli-Zaleski PLIC round-trip (<= 1e-13), Weymouth-Yue MassLedger conservation (<= 1e-13), aligned/fractional still-water rest (<= 1e-12), Eikonal phi_ls accuracy (<= 0.05 h), and dynamic dam-break physics + paired controls",
    unit: Relative,
    tolerance: 1e-11,
    measure: {
        let (fs1_rt, fs1_mass, fs1_rem, _, _) = run_fs1_plic_and_advection();
        let (fs2_u, fs2_div, fs2_mass, fs2_phi, _) = run_fs2_still_water();
        let _ = run_fs3_level_set_accuracy();
        let (_, _, _, fs4_mass, fs4_rem, fs4_div, _) = run_fs4_dam_break();
        let worst = fs1_rt
            .max(fs1_mass)
            .max(fs1_rem)
            .max(fs2_u)
            .max(fs2_div)
            .max(fs2_mass)
            .max(fs2_phi)
            .max(fs4_mass)
            .max(fs4_rem)
            .max(fs4_div);
        cav_validate::Measured::Error(worst)
    },
}
