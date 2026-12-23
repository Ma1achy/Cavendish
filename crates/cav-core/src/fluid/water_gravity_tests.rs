//! Verification suite for `TASK-S10-02`: full-density water gravity read, `WaterEos`,
//! sub-cell PLIC liquid centroid dipole, exact submerged-body displaced-volume cancellation,
//! Archimedes density sweep & closed-tank surface rise, standing-wave sloshing, and
//! `WaterResponseWeights` parity (`WG1`–`WG6`).

use std::f64::consts::PI;

use super::free_surface::{
    ClsvofGrid, FreeSurfaceParams, plic_liquid_centroid_offset, plic_liquid_volume_and_centroid_offset,
    plic_volume_unit,
};
use super::gravity::ArchimedesSphereOracle;
use super::response::FluidResponseSpec;
use super::stamp::{BodyShape, StampControl, StampedBody, stamp_bodies};
use super::water_gravity::{
    MovingBallInWaterSource, WaterEos, WaterGravityControl, WaterGravityParams, WaterGravitySource,
    WaterResponseWeights, fill_submerged_body_water_anomaly_into, fill_water_cell_masses_into,
};
use super::{DomainWallSlip, FluidDims, SolidMask};
use crate::Vec3;
use crate::constants::LOCAL_GRAVITY;
use crate::forward::{Channel, Instrument, Reader, Source};
use crate::time::Time;
use crate::voxel::kernel::prism_potential;

fn rel_err(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs().max(1e-30)
}

/// Exact uniform finite rectangular prism `[min, max]` gravitational `Source` using Nagy's
/// closed-form `prism_potential`.
#[derive(Clone, Copy, Debug)]
struct FiniteWaterSlabSource {
    min: Vec3,
    max: Vec3,
    density: f64,
}

impl Source for FiniteWaterSlabSource {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _: Time) -> [f64; 2] {
        let gap = lower - upper;
        if gap == 0.0 || self.density == 0.0 {
            return [0.0; 2];
        }
        heights.map(|h_ifo| {
            let p_lo = tower + Vec3::new(0.0, 0.0, h_ifo + lower);
            let p_hi = tower + Vec3::new(0.0, 0.0, h_ifo + upper);
            let v_lo = prism_potential(self.density, self.min - p_lo, self.max - p_lo);
            let v_hi = prism_potential(self.density, self.min - p_hi, self.max - p_hi);
            v_hi - v_lo
        })
    }
}

fn sphere_body(radius: f64, centre: Vec3, velocity: Vec3, density_kg_m3: f64) -> StampedBody {
    StampedBody {
        shape: BodyShape::Sphere { radius },
        centre,
        velocity,
        angular_velocity: Vec3::ZERO,
        density_kg_m3,
    }
}

fn custom_water_eos(temp_c: f64) -> f64 {
    1000.0 - 0.15 * (temp_c - 4.0)
}

fn run_wg1_mass_vol_frac_and_eos() -> (f64, f64, f64, f64) {
    // 1. Cut-cell SolidMask + fractional fill in ClsvofGrid.
    let dims = FluidDims::new(8, 8, 8, 0.1, Vec3::ZERO).unwrap();
    let box_body = StampedBody {
        shape: BodyShape::Box { half_extents: Vec3::new(0.16, 0.16, 0.16) },
        centre: Vec3::new(0.40, 0.40, 0.25),
        velocity: Vec3::ZERO,
        angular_velocity: Vec3::ZERO,
        density_kg_m3: 2500.0,
    };
    let stamped = stamp_bodies(dims, &[box_body], StampControl::None).unwrap();
    let rho_w = 998.2071_f64;
    let params = FreeSurfaceParams { rho_water: rho_w, ..FreeSurfaceParams::default() };
    let mut grid = ClsvofGrid::new(dims, stamped.mask.clone(), params).unwrap();
    grid.set_flat_surface(0.437).unwrap();

    let h3 = dims.h * dims.h * dims.h;
    let expected_mass: f64 =
        grid.fill.iter().zip(stamped.mask.vol_frac.iter()).map(|(&f, &vf)| rho_w * f * vf * h3).sum();
    let cut_mass_err = rel_err(grid.liquid_mass_kg(), expected_mass);
    assert!(cut_mass_err <= 1e-12, "cut-cell mass err {cut_mass_err:.3e} > 1e-12");

    let cell_masses = grid.cell_masses_kg();
    let mut max_cell_err = 0.0_f64;
    for c in 0..dims.cell_count() {
        let exp_c = rho_w * grid.fill[c] * stamped.mask.vol_frac[c] * h3;
        max_cell_err = max_cell_err.max((cell_masses[c] - exp_c).abs() / expected_mass);
    }
    assert!(max_cell_err <= 1e-12, "cell_masses_kg max err {max_cell_err:.3e} > 1e-12");

    // 2. Two-phase mass (water + air rho_g = 1.204 kg/m^3) via fill_water_cell_masses_into.
    let rho_gas = 1.204_f64;
    let wg_params = WaterGravityParams {
        eos: WaterEos::Constant(rho_w),
        rho_gas_kg_m3: rho_gas,
        background_fill: None,
        control: WaterGravityControl::None,
    };
    let mut out_m = vec![0.0_f64; dims.cell_count()];
    let mut out_off = vec![Vec3::ZERO; dims.cell_count()];
    let two_phase_mass =
        fill_water_cell_masses_into(&grid, None, &wg_params, &mut out_m, &mut out_off).unwrap();
    let expected_two_phase: f64 = (0..dims.cell_count())
        .map(|c| {
            let f = grid.fill[c];
            (rho_w * f + rho_gas * (1.0 - f)) * stamped.mask.vol_frac[c] * h3
        })
        .sum();
    let two_phase_err = rel_err(two_phase_mass, expected_two_phase);
    assert!(two_phase_err <= 1e-13, "two-phase mass err {two_phase_err:.3e} > 1e-13");

    // Failing control 1: IgnoreSolidVolFracControl deviates > 1% on cut-cell mass.
    let ctrl_vf = WaterGravityParams {
        eos: WaterEos::Constant(rho_w),
        rho_gas_kg_m3: 0.0,
        background_fill: None,
        control: WaterGravityControl::IgnoreSolidVolFracControl,
    };
    let bad_vf_mass = fill_water_cell_masses_into(&grid, None, &ctrl_vf, &mut out_m, &mut out_off).unwrap();
    let bad_vf_err = rel_err(bad_vf_mass, expected_mass);
    assert!(bad_vf_err > 0.01, "IgnoreSolidVolFracControl err {bad_vf_err:.3e} <= 1%");

    // Failing control 2: IgnoreFillFractionControl on a shallow fractional layer deviates > 10%.
    let mut shallow = ClsvofGrid::new(dims, SolidMask::sealed_box(dims), params).unwrap();
    shallow.set_flat_surface(0.035).unwrap(); // f = 0.35 in layer k = 0 -> snapped to 0.0!
    let shallow_true = shallow.liquid_mass_kg();
    let ctrl_fill = WaterGravityParams {
        eos: WaterEos::Constant(rho_w),
        rho_gas_kg_m3: 0.0,
        background_fill: None,
        control: WaterGravityControl::IgnoreFillFractionControl,
    };
    let bad_fill_mass =
        fill_water_cell_masses_into(&shallow, None, &ctrl_fill, &mut out_m, &mut out_off).unwrap();
    let bad_fill_err = rel_err(bad_fill_mass, shallow_true);
    assert!(bad_fill_err > 0.10, "IgnoreFillFractionControl err {bad_fill_err:.3e} <= 10%");

    // 3. WaterEos checks: Tanaka2001 peak & 20 °C, Linear, Custom.
    let tanaka = WaterEos::Tanaka2001;
    tanaka.validate().unwrap();
    let mut peak_t = 0.0_f64;
    let mut peak_rho = 0.0_f64;
    for step in 0..=1000 {
        let t = 0.0 + 0.01 * f64::from(step);
        let r = tanaka.density_kg_m3(t);
        if r > peak_rho {
            peak_rho = r;
            peak_t = t;
        }
    }
    assert!((peak_t - 3.983).abs() <= 0.01, "Tanaka2001 peak_t={peak_t}");
    assert!((peak_rho - 999.974_95).abs() <= 1e-4, "Tanaka2001 peak_rho={peak_rho}");
    let rho_20 = tanaka.density_kg_m3(20.0);
    assert!((rho_20 - 998.2071).abs() <= 1e-3, "Tanaka2001 at 20 C: {rho_20}");

    let lin = WaterEos::Linear { rho_ref_kg_m3: 998.2, t_ref_c: 20.0, beta_per_k: 2.07e-4 };
    lin.validate().unwrap();
    assert!((lin.density_kg_m3(25.0) - 998.2 * (1.0 - 5.0 * 2.07e-4)).abs() <= 1e-12);
    let cust = WaterEos::Custom(custom_water_eos);
    cust.validate().unwrap();
    assert!((cust.density_kg_m3(14.0) - 998.5).abs() <= 1e-12);

    (cut_mass_err, two_phase_err, bad_vf_err, bad_fill_err)
}

#[test]
fn wg1_full_density_mass_vol_frac_and_water_eos() {
    let (cut_err, two_phase_err, bad_vf, bad_fill) = run_wg1_mass_vol_frac_and_eos();
    eprintln!(
        "WG1: cut_mass_err={cut_err:.3e}, two_phase_err={two_phase_err:.3e}, IgnoreSolidVolFrac={bad_vf:.3e}, IgnoreFill={bad_fill:.3e}"
    );
}

fn run_wg2_neutral_buoyancy_cancellation() -> (f64, f64, f64, f64) {
    let rho_w = 1000.0_f64;
    let radius = 0.25_f64;
    let centre = Vec3::new(0.03, -0.02, 0.50);
    let field_pt = Vec3::new(1.10, 0.0, 0.50);
    let tower = Vec3::new(1.10, 0.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let body = sphere_body(radius, centre, Vec3::ZERO, rho_w);

    // Path 1: exact submerged-body grid cancellation on 16^3.
    let dims16 = FluidDims::new(16, 16, 16, 1.0 / 16.0, Vec3::new(-0.5, -0.5, 0.0)).unwrap();
    let stamped16 = stamp_bodies(dims16, &[body], StampControl::None).unwrap();
    let full_fill = vec![1.0_f64; dims16.cell_count()];
    let h3_16 = dims16.h * dims16.h * dims16.h;

    let bare_masses: Vec<f64> = stamped16.solid_frac.iter().map(|&ps| rho_w * ps * h3_16).collect();
    let zero_off = vec![Vec3::ZERO; dims16.cell_count()];
    let bare_grid = WaterGravitySource::from_cell_masses_and_offsets(
        dims16,
        &bare_masses,
        &zero_off,
        WaterGravityControl::None,
    )
    .unwrap();
    let bare_sample = bare_grid.sample(field_pt);
    let bare_phase = reader.phase(tower, &bare_grid, readout);

    let coupled = WaterGravitySource::from_submerged_body_grid(
        dims16,
        &stamped16.solid_frac,
        &full_fill,
        Some(&full_fill),
        rho_w,
        rho_w,
        WaterGravityControl::None,
    )
    .unwrap();
    let coupled_sample = coupled.sample(field_pt);
    let coupled_phase = reader.phase(tower, &coupled, readout);

    let p1_mass_err = coupled.total_mass_kg.abs() / bare_grid.total_mass_kg;
    let p1_g_err = coupled_sample.accel_m_s2.length() / bare_sample.accel_m_s2.length();
    let p1_tzz_err = coupled_sample.gradient_zz().abs() / bare_sample.gradient_zz().abs();
    let p1_phi_err = coupled_phase.abs() / bare_phase.abs();
    let p1_worst = p1_mass_err.max(p1_g_err).max(p1_tzz_err).max(p1_phi_err);
    assert!(p1_worst <= 1e-12, "WG2 Path 1 cancellation error {p1_worst:.3e} > 1e-12");

    // Path 1 failing controls.
    for (ctrl, min_ratio) in [
        (WaterGravityControl::OmitDisplacedWaterControl, 0.99),
        (WaterGravityControl::BodyDensityPlus10PctControl, 0.08),
    ] {
        let bad = WaterGravitySource::from_submerged_body_grid(
            dims16,
            &stamped16.solid_frac,
            &full_fill,
            Some(&full_fill),
            rho_w,
            rho_w,
            ctrl,
        )
        .unwrap();
        let bad_phi = reader.phase(tower, &bad, readout);
        let ratio = bad_phi.abs() / bare_phase.abs();
        assert!(ratio > min_ratio, "WG2 Path 1 control {ctrl:?} ratio={ratio:.4} <= {min_ratio}");
    }

    // Path 2: MovingBallInWaterSource across 8^3, 12^3, 16^3.
    let oracle_bare = ArchimedesSphereOracle::new(radius, rho_w, 0.0, centre, Vec3::ZERO, 0.0).unwrap();
    let ora_bare_s = oracle_bare.bare_sample(field_pt, readout);
    let ora_bare_phi = reader.phase(tower, &oracle_bare, readout);
    let mut path2_errs = Vec::new();
    for n in [8usize, 12, 16] {
        let dims = FluidDims::new(n, n, n, 1.0 / n as f64, Vec3::new(-0.5, -0.5, 0.0)).unwrap();
        let src = MovingBallInWaterSource::new(dims, body, rho_w, 0.0, WaterGravityControl::None).unwrap();
        let s = src.sample(field_pt, readout).unwrap();
        let phi = reader.phase(tower, &src, readout);
        let e_g = s.accel_m_s2.length() / ora_bare_s.accel_m_s2.length();
        let e_tzz = s.gradient_zz().abs() / ora_bare_s.gradient_zz().abs();
        let e_phi = phi.abs() / ora_bare_phi.abs();
        let worst = e_g.max(e_tzz).max(e_phi);
        if n == 16 {
            assert!(worst < 1e-3, "WG2 Path 2 16^3 residual {worst:.3e} >= 1e-3");
        }
        path2_errs.push((n, e_g, e_tzz, e_phi, worst));
    }
    let order_g = (path2_errs[0].1 / path2_errs[2].1).log2();
    let order_tzz = (path2_errs[0].2 / path2_errs[2].2).log2();
    let order_phi = (path2_errs[0].3 / path2_errs[2].3).log2();
    let min_order = order_g.min(order_tzz).min(order_phi);
    assert!(min_order >= 1.8, "WG2 Path 2 spatial convergence order {min_order:.2} < 1.8");

    // Path 2 failing controls on 16^3.
    let mut min_ctrl_ratio = f64::INFINITY;
    for (ctrl, min_ratio) in [
        (WaterGravityControl::OmitDisplacedWaterControl, 0.99),
        (WaterGravityControl::BodyDensityPlus10PctControl, 0.08),
    ] {
        let bad = MovingBallInWaterSource::new(dims16, body, rho_w, 0.0, ctrl).unwrap();
        let bad_phi = reader.phase(tower, &bad, readout);
        let ratio = bad_phi.abs() / ora_bare_phi.abs();
        assert!(ratio > min_ratio, "WG2 Path 2 control {ctrl:?} ratio={ratio:.4} <= {min_ratio}");
        min_ctrl_ratio = min_ctrl_ratio.min(ratio);
    }

    (p1_worst, path2_errs[2].4, min_order, min_ctrl_ratio)
}

#[test]
fn wg2_neutrally_buoyant_submerged_body_exact_cancellation() {
    let (p1_worst, p2_16, p2_order, ctrl_min) = run_wg2_neutral_buoyancy_cancellation();
    eprintln!(
        "WG2: path1_worst={p1_worst:.3e}, path2_16={p2_16:.3e}, path2_order={p2_order:.2}, min_ctrl_ratio={ctrl_min:.4}"
    );
}

fn run_wg3_archimedes_and_surface_rise() -> (f64, f64, f64, f64) {
    let rho_w = 1000.0_f64;
    let radius = 0.20_f64;
    let centre = Vec3::new(0.50, 0.50, 0.30);
    let body_base = sphere_body(radius, centre, Vec3::ZERO, rho_w);

    // Part A: Archimedes submerged density sweep on 12^3.
    let dims12 = FluidDims::new(12, 12, 12, 1.0 / 12.0, Vec3::ZERO).unwrap();
    let stamped12 = stamp_bodies(dims12, &[body_base], StampControl::None).unwrap();
    let h3_12 = dims12.h * dims12.h * dims12.h;
    let v_cut12: f64 = stamped12.solid_frac.iter().sum::<f64>() * h3_12;
    let ones12 = vec![1.0_f64; dims12.cell_count()];
    let mut buf12 = vec![0.0_f64; dims12.cell_count()];
    let mut max_sweep_err = 0.0_f64;

    for rho_b in [500.0_f64, 1000.0, 2500.0, 7850.0] {
        let tot = fill_submerged_body_water_anomaly_into(
            dims12,
            &stamped12.solid_frac,
            &ones12,
            Some(&ones12),
            rho_b,
            rho_w,
            WaterGravityControl::None,
            &mut buf12,
        )
        .unwrap();
        let expected = (rho_b - rho_w) * v_cut12;
        let err = if expected == 0.0 { tot.abs() / (rho_w * v_cut12) } else { rel_err(tot, expected) };
        assert!(err <= 1e-12, "WG3 density sweep rho_b={rho_b} err {err:.3e} > 1e-12");
        max_sweep_err = max_sweep_err.max(err);

        // OmitDisplacedWaterControl must fail for rho_b != 0.
        let bad = fill_submerged_body_water_anomaly_into(
            dims12,
            &stamped12.solid_frac,
            &ones12,
            Some(&ones12),
            rho_b,
            rho_w,
            WaterGravityControl::OmitDisplacedWaterControl,
            &mut buf12,
        )
        .unwrap();
        let ctrl_err = if expected == 0.0 { bad.abs() / (rho_w * v_cut12) } else { rel_err(bad, expected) };
        assert!(ctrl_err > 0.10, "WG3 OmitDisplacedWaterControl rho_b={rho_b} err={ctrl_err:.3e} <= 10%");
    }

    // Part B: Closed-tank surface rise conserving water mass & matching three-term oracle.
    let dims = FluidDims::new(10, 10, 12, 0.1, Vec3::ZERO).unwrap();
    let h = dims.h;
    let h3 = h * h * h;
    let a_tank = (dims.nx as f64 * h) * (dims.ny as f64 * h);
    let z0 = 0.65_f64;
    let stamped = stamp_bodies(dims, &[body_base], StampControl::None).unwrap();
    let v_sub_cut: f64 = stamped.solid_frac.iter().sum::<f64>() * h3;
    let v_sub_analytic = body_base.shape.analytic_volume();

    let mut bg_fill = vec![0.0_f64; dims.cell_count()];
    for k in 0..dims.nz {
        let z_lo = k as f64 * h;
        let frac = ((z0 - z_lo) / h).clamp(0.0, 1.0);
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                bg_fill[dims.cell_idx(i, j, k)] = frac;
            }
        }
    }
    let delta_z = v_sub_cut / a_tank;
    let dz_err = rel_err(delta_z, v_sub_analytic / a_tank);
    assert!(dz_err <= 0.01, "WG3 surface rise Delta z err {dz_err:.3e} > 1%");

    let z1 = z0 + delta_z;
    let mut fill = vec![0.0_f64; dims.cell_count()];
    for k in 0..dims.nz {
        let z_lo = k as f64 * h;
        let frac = ((z1 - z_lo) / h).clamp(0.0, 1.0);
        for j in 0..dims.ny {
            for i in 0..dims.nx {
                fill[dims.cell_idx(i, j, k)] = frac;
            }
        }
    }

    let water_mass_before: f64 = bg_fill.iter().sum::<f64>() * rho_w * h3;
    let water_mass_after: f64 =
        fill.iter().zip(stamped.mask.vol_frac.iter()).map(|(&f, &vf)| f * vf).sum::<f64>() * rho_w * h3;
    let mass_cons_err = rel_err(water_mass_after, water_mass_before);
    assert!(mass_cons_err <= 1e-12, "WG3 water mass conservation err {mass_cons_err:.3e} > 1e-12");

    // Three-term oracle via Reader::phase.
    let tower = Vec3::new(1.35, 0.50, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let zero_off = vec![Vec3::ZERO; dims.cell_count()];

    let mut worst_three_term_err = 0.0_f64;
    for rho_b in [1000.0_f64, 2500.0] {
        let coupled = WaterGravitySource::from_submerged_body_grid(
            dims,
            &stamped.solid_frac,
            &fill,
            Some(&bg_fill),
            rho_b,
            rho_w,
            WaterGravityControl::None,
        )
        .unwrap();
        let phi_coupled = reader.phase(tower, &coupled, readout);

        // Explicit 3 grid terms: bare body + displaced body water + surface rise.
        let m_bare: Vec<f64> = stamped.solid_frac.iter().map(|&ps| rho_b * ps * h3).collect();
        let m_disp: Vec<f64> = stamped.solid_frac.iter().map(|&ps| -rho_w * ps * h3).collect();
        let m_rise: Vec<f64> = stamped
            .mask
            .vol_frac
            .iter()
            .zip(fill.iter().zip(bg_fill.iter()))
            .map(|(&vf, (&f, &fb))| rho_w * vf * (f - fb) * h3)
            .collect();
        let s_bare = WaterGravitySource::from_cell_masses_and_offsets(
            dims,
            &m_bare,
            &zero_off,
            WaterGravityControl::None,
        )
        .unwrap();
        let s_disp = WaterGravitySource::from_cell_masses_and_offsets(
            dims,
            &m_disp,
            &zero_off,
            WaterGravityControl::None,
        )
        .unwrap();
        let s_rise = WaterGravitySource::from_cell_masses_and_offsets(
            dims,
            &m_rise,
            &zero_off,
            WaterGravityControl::None,
        )
        .unwrap();
        let phi_3term = reader.phase(tower, &s_bare, readout)
            + reader.phase(tower, &s_disp, readout)
            + reader.phase(tower, &s_rise, readout);
        let grid_3term_err = rel_err(phi_coupled, phi_3term);
        assert!(grid_3term_err <= 1e-12, "WG3 3-term parity err {grid_3term_err:.3e} > 1e-12");

        // Analytic oracle: ArchimedesSphereOracle + analytic FiniteWaterSlabSource rise layer,
        // compared against PLIC-centroid free-surface delta + submerged body anomaly.
        let mut fs_before = ClsvofGrid::new(
            dims,
            SolidMask::sealed_box(dims),
            FreeSurfaceParams { rho_water: rho_w, ..FreeSurfaceParams::default() },
        )
        .unwrap();
        fs_before.set_flat_surface(z0).unwrap();
        let mut fs_after = ClsvofGrid::new(
            dims,
            stamped.mask.clone(),
            FreeSurfaceParams { rho_water: rho_w, ..FreeSurfaceParams::default() },
        )
        .unwrap();
        fs_after.set_flat_surface(z1).unwrap();
        let wg_fs_params = WaterGravityParams {
            eos: WaterEos::Constant(rho_w),
            rho_gas_kg_m3: 0.0,
            background_fill: None,
            control: WaterGravityControl::None,
        };
        let src_after = WaterGravitySource::from_clsvof(&fs_after, None, &wg_fs_params).unwrap();
        let src_before = WaterGravitySource::from_clsvof(&fs_before, None, &wg_fs_params).unwrap();
        let body_bare: Vec<f64> = stamped.solid_frac.iter().map(|&ps| rho_b * ps * h3).collect();
        let src_body_bare = WaterGravitySource::from_cell_masses_and_offsets(
            dims,
            &body_bare,
            &zero_off,
            WaterGravityControl::None,
        )
        .unwrap();
        let phi_plic_3term = reader.phase(tower, &src_body_bare, readout)
            + (reader.phase(tower, &src_after, readout) - reader.phase(tower, &src_before, readout));

        let ora_sphere = ArchimedesSphereOracle::new(radius, rho_b, rho_w, centre, Vec3::ZERO, 0.0).unwrap();
        let ora_rise = FiniteWaterSlabSource {
            min: Vec3::new(0.0, 0.0, z0),
            max: Vec3::new(1.0, 1.0, z1),
            density: rho_w,
        };
        let phi_analytic =
            reader.phase(tower, &ora_sphere, readout) + reader.phase(tower, &ora_rise, readout);
        let analytic_err = rel_err(phi_plic_3term, phi_analytic);
        assert!(analytic_err < 1e-3, "WG3 analytic 3-term err {analytic_err:.3e} >= 1e-3");
        worst_three_term_err = worst_three_term_err.max(grid_3term_err);

        // Failing controls: OmitDisplacedWaterControl & BoussinesqOnlyControl.
        for ctrl in
            [WaterGravityControl::OmitDisplacedWaterControl, WaterGravityControl::BoussinesqOnlyControl]
        {
            let bad = WaterGravitySource::from_submerged_body_grid(
                dims,
                &stamped.solid_frac,
                &fill,
                Some(&bg_fill),
                rho_b,
                rho_w,
                ctrl,
            )
            .unwrap();
            let bad_phi = reader.phase(tower, &bad, readout);
            let bad_err = rel_err(bad_phi, phi_coupled);
            assert!(bad_err > 0.10, "WG3 control {ctrl:?} rho_b={rho_b} err={bad_err:.3e} <= 10%");
        }
    }

    (max_sweep_err, mass_cons_err, dz_err, worst_three_term_err)
}

#[test]
fn wg3_archimedes_density_sweep_and_closed_tank_surface_rise() {
    let (sweep_err, mass_err, dz_err, term_err) = run_wg3_archimedes_and_surface_rise();
    eprintln!(
        "WG3: sweep_err={sweep_err:.3e}, mass_cons={mass_err:.3e}, dz_err={dz_err:.3e}, three_term_err={term_err:.3e}"
    );
}

fn run_wg4_plic_centroid_and_slab_level() -> (f64, f64, f64, f64, f64) {
    // 1. Exactness of plic_liquid_centroid_offset across all 8 octants.
    let base_normals = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(1.0, 0.0, 2.0),
        Vec3::new(0.0, 2.0, 3.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(0.32, 0.44, 0.84),
        Vec3::new(1e-6, 0.3, 0.7),
    ];
    let alphas = [0.02, 0.15, 0.37, 0.5, 0.63, 0.85, 0.98];
    let mut max_vol_err = 0.0_f64;

    for base in base_normals {
        for &sx in &[-1.0_f64, 1.0] {
            for &sy in &[-1.0_f64, 1.0] {
                for &sz in &[-1.0_f64, 1.0] {
                    let n = Vec3::new(sx * base.x, sy * base.y, sz * base.z).normalised();
                    assert_eq!(plic_liquid_centroid_offset(n, 0.0), Vec3::ZERO);
                    assert_eq!(plic_liquid_centroid_offset(n, -0.1), Vec3::ZERO);
                    assert_eq!(plic_liquid_centroid_offset(n, 1.0), Vec3::ZERO);
                    assert_eq!(plic_liquid_centroid_offset(n, 1.1), Vec3::ZERO);

                    let mut prev_proj = -1.0_f64;
                    for &alpha in alphas.iter().rev() {
                        let (vol, off) = plic_liquid_volume_and_centroid_offset(n, alpha);
                        let expected_vol = plic_volume_unit(n, alpha);
                        max_vol_err = max_vol_err.max((vol - expected_vol).abs());
                        assert!(
                            off.x.abs() <= 0.5 + 1e-14
                                && off.y.abs() <= 0.5 + 1e-14
                                && off.z.abs() <= 0.5 + 1e-14
                        );
                        // As alpha shrinks 1 -> 0, centroid moves in -n direction.
                        let proj = off.dot(-n);
                        assert!(proj > prev_proj, "centroid must move toward -n as alpha shrinks");
                        prev_proj = proj;
                    }
                }
            }
        }
    }
    assert!(max_vol_err <= 1e-13, "WG4 polyhedron volume err {max_vol_err:.3e} > 1e-13");
    let axis_off = plic_liquid_centroid_offset(Vec3::Z, 0.3);
    assert!((axis_off - Vec3::new(0.0, 0.0, -0.35)).length() <= 1e-14);

    // 2. Rising/falling tank level across 3 cell layers (h = 0.1 m, 20 sub-cell levels).
    let dims = FluidDims::new(8, 8, 6, 0.1, Vec3::ZERO).unwrap();
    let mask = SolidMask::sealed_box(dims);
    let rho_w = 1000.0_f64;
    let fs_params = FreeSurfaceParams { rho_water: rho_w, ..FreeSurfaceParams::default() };
    let tower = Vec3::new(1.45, 0.40, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let wg_params = WaterGravityParams {
        eos: WaterEos::Constant(rho_w),
        rho_gas_kg_m3: 0.0,
        background_fill: None,
        control: WaterGravityControl::None,
    };
    let mono_params =
        WaterGravityParams { control: WaterGravityControl::MonopoleOnlyControl, ..wg_params.clone() };

    let mut grid = ClsvofGrid::new(dims, mask.clone(), fs_params).unwrap();
    let mut z_levels = Vec::with_capacity(20);
    let mut phi_plic = Vec::with_capacity(20);
    let mut phi_mono = Vec::with_capacity(20);
    let mut phi_slab = Vec::with_capacity(20);
    let mut max_slab_rel_err = 0.0_f64;

    for s in 0..20 {
        let z_surf = 0.15 + (0.30 / 19.0) * f64::from(s);
        grid.set_flat_surface(z_surf).unwrap();
        let src_plic = WaterGravitySource::from_clsvof(&grid, None, &wg_params).unwrap();
        let src_mono = WaterGravitySource::from_clsvof(&grid, None, &mono_params).unwrap();
        let slab =
            FiniteWaterSlabSource { min: Vec3::ZERO, max: Vec3::new(0.8, 0.8, z_surf), density: rho_w };
        let p_plic = reader.phase(tower, &src_plic, readout);
        let p_mono = reader.phase(tower, &src_mono, readout);
        let p_slab = reader.phase(tower, &slab, readout);
        let err = rel_err(p_plic, p_slab);
        max_slab_rel_err = max_slab_rel_err.max(err);
        assert!(err <= 2e-3, "WG4 z_surf={z_surf:.4} slab rel err {err:.3e} > 2e-3");
        z_levels.push(z_surf);
        phi_plic.push(p_plic);
        phi_mono.push(p_mono);
        phi_slab.push(p_slab);
    }

    // Check smooth dPhi / dz_surf (max jump < 1% vs analytic slab slope) & MonopoleOnlyControl failure (>= 1%).
    let mut max_plic_jump = 0.0_f64;
    let mut max_mono_jump = 0.0_f64;
    for idx in 1..(z_levels.len() - 1) {
        let dz0 = z_levels[idx] - z_levels[idx - 1];
        let dz1 = z_levels[idx + 1] - z_levels[idx];
        let d_slab_0 = (phi_slab[idx] - phi_slab[idx - 1]) / dz0;
        let d_slab_1 = (phi_slab[idx + 1] - phi_slab[idx]) / dz1;
        let d_plic_0 = (phi_plic[idx] - phi_plic[idx - 1]) / dz0;
        let d_plic_1 = (phi_plic[idx + 1] - phi_plic[idx]) / dz1;
        let d_mono_0 = (phi_mono[idx] - phi_mono[idx - 1]) / dz0;
        let d_mono_1 = (phi_mono[idx + 1] - phi_mono[idx]) / dz1;
        let ref_slope = 0.5 * (d_slab_0.abs() + d_slab_1.abs());
        // Subtract smooth slab curvature change so only discretisation jump is measured.
        let smooth_d2 = d_slab_1 - d_slab_0;
        max_plic_jump = max_plic_jump.max(((d_plic_1 - d_plic_0) - smooth_d2).abs() / ref_slope);
        max_mono_jump = max_mono_jump.max(((d_mono_1 - d_mono_0) - smooth_d2).abs() / ref_slope);
    }
    assert!(max_plic_jump < 0.01, "WG4 dPhi/dz_surf jump {max_plic_jump:.3e} >= 1%");
    assert!(max_mono_jump >= 0.01, "WG4 MonopoleOnlyControl jump {max_mono_jump:.3e} < 1%");

    // Failing controls: BoussinesqOnlyControl & IgnoreFillFractionControl.
    grid.set_flat_surface(0.337).unwrap();
    let slab_ref = reader.phase(
        tower,
        &FiniteWaterSlabSource { min: Vec3::ZERO, max: Vec3::new(0.8, 0.8, 0.337), density: rho_w },
        readout,
    );
    for ctrl in [WaterGravityControl::BoussinesqOnlyControl, WaterGravityControl::IgnoreFillFractionControl] {
        let bad_params = WaterGravityParams { control: ctrl, ..wg_params.clone() };
        let bad_src = WaterGravitySource::from_clsvof(&grid, None, &bad_params).unwrap();
        let bad_err = rel_err(reader.phase(tower, &bad_src, readout), slab_ref);
        assert!(bad_err > 0.10, "WG4 control {ctrl:?} slab err={bad_err:.3e} <= 10%");
    }

    // 3. Spatial convergence across h = 0.2, 0.1, 0.05 at z_surf = 0.337 m.
    let mut conv_errs = Vec::new();
    for (nx, ny, nz, h) in [(4, 4, 3, 0.2), (8, 8, 6, 0.1), (16, 16, 12, 0.05)] {
        let d = FluidDims::new(nx, ny, nz, h, Vec3::ZERO).unwrap();
        let mut g = ClsvofGrid::new(d, SolidMask::sealed_box(d), fs_params).unwrap();
        g.set_flat_surface(0.337).unwrap();
        let src = WaterGravitySource::from_clsvof(&g, None, &wg_params).unwrap();
        let p = reader.phase(tower, &src, readout);
        conv_errs.push(rel_err(p, slab_ref));
    }
    let order = (conv_errs[0] / conv_errs[2]).log2() / 2.0;
    assert!(order >= 1.8, "WG4 convergence order {order:.2} < 1.8");

    (max_vol_err, max_slab_rel_err, max_plic_jump, order, max_mono_jump)
}

#[test]
fn wg4_plic_centroid_exactness_and_smooth_tank_level() {
    let (vol_err, slab_err, plic_jump, order, mono_jump) = run_wg4_plic_centroid_and_slab_level();
    eprintln!(
        "WG4: vol_err={vol_err:.3e}, max_slab_err={slab_err:.3e}, max_plic_jump={plic_jump:.3e}, order={order:.2}, mono_jump={mono_jump:.3e}"
    );
}

fn fill_standing_wave_profile(grid: &mut ClsvofGrid, h_depth: f64, amp: f64, k_wave: f64) {
    let (nx, ny, nz) = (grid.dims.nx, grid.dims.ny, grid.dims.nz);
    let h = grid.dims.h;
    let mut fill = vec![0.0_f64; grid.dims.cell_count()];
    for i in 0..nx {
        let x0 = i as f64 * h;
        // 8-point Gauss-midpoint exact column integral of H + A cos(k x) across cell width [x0, x0 + h].
        let mut z_surf_avg = 0.0_f64;
        for q in 0..8 {
            let xq = x0 + (f64::from(q) + 0.5) / 8.0 * h;
            z_surf_avg += h_depth + amp * (k_wave * xq).cos();
        }
        z_surf_avg /= 8.0;
        for k in 0..nz {
            let z_lo = k as f64 * h;
            let frac = ((z_surf_avg - z_lo) / h).clamp(0.0, 1.0);
            for j in 0..ny {
                fill[grid.dims.cell_idx(i, j, k)] = frac;
            }
        }
    }
    grid.params.z_ref = h_depth;
    grid.params.ref_point = Some(Vec3::new(0.0, 0.0, h_depth));
    grid.set_fill(&fill).unwrap();
}

fn measure_sloshing_tower_signal(
    h_depth: f64,
    amp: f64,
    tower_offset: Vec3,
    control: WaterGravityControl,
) -> (f64, f64, f64, f64, f64) {
    // 24 x 1 x 16 tank (L_x = 1.2 m, L_y = 0.1 m, h = 0.05 m), free-slip slab walls.
    let dims = FluidDims::new(24, 1, 16, 0.05, Vec3::ZERO).unwrap();
    let l_x = dims.nx as f64 * dims.h;
    let l_y = dims.ny as f64 * dims.h;
    let k_wave = PI / l_x;
    let rho_w = 1000.0_f64;
    let g = LOCAL_GRAVITY;
    let omega_theory = (g * k_wave * (k_wave * h_depth).tanh()).sqrt();
    let period_theory = 2.0 * PI / omega_theory;

    let mask = SolidMask::sealed_box(dims);
    let fs_params = FreeSurfaceParams {
        rho_water: rho_w,
        nu: 0.0,
        gravity: g,
        z_ref: h_depth,
        no_slip: false,
        wall_slip: DomainWallSlip::slab_y_free_slip(),
        ..FreeSurfaceParams::default()
    };
    let mut grid = ClsvofGrid::new(dims, mask.clone(), fs_params).unwrap();
    fill_standing_wave_profile(&mut grid, h_depth, amp, k_wave);
    let initial_mass = grid.liquid_mass_kg();

    // Flat equilibrium grid for perturbation subtraction (Phi_dyn(t) = Phi(t) - Phi_flat).
    let mut flat_grid = ClsvofGrid::new(dims, mask, fs_params).unwrap();
    flat_grid.set_flat_surface(h_depth).unwrap();

    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let wg_params = WaterGravityParams {
        eos: WaterEos::Constant(rho_w),
        rho_gas_kg_m3: 0.0,
        background_fill: None,
        control,
    };

    let flat_src = WaterGravitySource::from_clsvof(&flat_grid, None, &wg_params).unwrap();
    let phi_flat = reader.phase(tower_offset, &flat_src, readout);

    // Also compute linear-wave surface-sheet integral at t = 0:
    // delta_m(i) = rho_w * integral_cell (A cos(k x)) dx * L_y placed at (x_c, y_c, H).
    let _spec = FluidResponseSpec::new(0, tower_offset, instrument, Channel::Gradiometer).unwrap();
    let nodes = super::response::collect_flight_nodes(&instrument, &[]);
    let mut linear_peak_phi = 0.0_f64;
    for i in 0..dims.nx {
        let x0 = i as f64 * dims.h;
        let mut cos_avg = 0.0_f64;
        for q in 0..8 {
            let xq = x0 + (f64::from(q) + 0.5) / 8.0 * dims.h;
            cos_avg += (k_wave * xq).cos();
        }
        cos_avg /= 8.0;
        let dm = rho_w * amp * cos_avg * dims.h * l_y;
        let centre_sheet = Vec3::new(x0 + 0.5 * dims.h, 0.5 * l_y, h_depth);
        let w = super::response::eval_cell_response(
            centre_sheet,
            dims.h,
            tower_offset,
            &instrument,
            Channel::Gradiometer,
            &nodes,
            false,
        );
        linear_peak_phi += dm * w;
    }

    // Integrate dynamic ClsvofGrid sloshing over ~0.65 * period_theory (reaches first zero crossing & negative peak).
    let n_steps = 110usize;
    let dt = 0.65 * period_theory / (n_steps as f64);
    let mut times = Vec::with_capacity(n_steps + 1);
    let mut signals = Vec::with_capacity(n_steps + 1);
    let mut max_mass_err = 0.0_f64;

    let src0 = WaterGravitySource::from_clsvof(&grid, None, &wg_params).unwrap();
    times.push(0.0_f64);
    signals.push(reader.phase(tower_offset, &src0, readout) - phi_flat);

    for step_idx in 1..=n_steps {
        grid.step(dt).unwrap();
        max_mass_err = max_mass_err.max(rel_err(grid.liquid_mass_kg(), initial_mass));
        let src = WaterGravitySource::from_clsvof(&grid, None, &wg_params).unwrap();
        times.push(step_idx as f64 * dt);
        signals.push(reader.phase(tower_offset, &src, readout) - phi_flat);
    }

    // Detect first zero-crossing (t = pi / (2 * omega)) and half-period trough (t = pi / omega).
    let mut t_zero = None;
    for w in 1..signals.len() {
        if signals[w - 1] * signals[w] <= 0.0 && signals[w - 1].abs() + signals[w].abs() > 0.0 {
            let frac = signals[w - 1].abs() / (signals[w - 1].abs() + signals[w].abs());
            t_zero = Some(times[w - 1] + frac * (times[w] - times[w - 1]));
            break;
        }
    }
    let omega_meas = t_zero.map_or(0.0, |tz| 0.5 * PI / tz);
    let peak_meas = signals.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);

    (max_mass_err, omega_meas, omega_theory, peak_meas, linear_peak_phi.abs())
}

fn run_wg5_standing_wave_sloshing() -> (f64, f64, f64, f64, f64) {
    let h_depth = 0.42_f64;
    let amp = 0.025_f64;
    let l_x = 24.0 * 0.05; // 1.2 m

    // 1. Centred tower odd-symmetry check (exact spatial reflection x -> L_x - x).
    let dims = FluidDims::new(24, 1, 16, 0.05, Vec3::ZERO).unwrap();
    let k_wave = PI / l_x;
    let rho_w = 1000.0_f64;
    let mask = SolidMask::sealed_box(dims);
    let fs_params = FreeSurfaceParams {
        rho_water: rho_w,
        nu: 0.0,
        gravity: LOCAL_GRAVITY,
        z_ref: h_depth,
        no_slip: false,
        wall_slip: DomainWallSlip::slab_y_free_slip(),
        ..FreeSurfaceParams::default()
    };
    let mut g_pos = ClsvofGrid::new(dims, mask.clone(), fs_params).unwrap();
    let mut g_neg = ClsvofGrid::new(dims, mask.clone(), fs_params).unwrap();
    fill_standing_wave_profile(&mut g_pos, h_depth, amp, k_wave);
    fill_standing_wave_profile(&mut g_neg, h_depth, -amp, k_wave);

    let mut g_flat = ClsvofGrid::new(dims, mask, fs_params).unwrap();
    g_flat.set_flat_surface(h_depth).unwrap();

    let wg_bg_params = WaterGravityParams {
        eos: WaterEos::Constant(rho_w),
        rho_gas_kg_m3: 0.0,
        background_fill: Some(g_flat.fill.clone()),
        control: WaterGravityControl::None,
    };
    let tower_center = Vec3::new(0.5 * l_x, 0.05, 0.0);
    let tower_offset = Vec3::new(-0.35, 0.05, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let phi_pos_c = reader.phase(
        tower_center,
        &WaterGravitySource::from_clsvof(&g_pos, None, &wg_bg_params).unwrap(),
        readout,
    );
    let phi_neg_c = reader.phase(
        tower_center,
        &WaterGravitySource::from_clsvof(&g_neg, None, &wg_bg_params).unwrap(),
        readout,
    );
    let phi_pos_off = reader.phase(
        tower_offset,
        &WaterGravitySource::from_clsvof(&g_pos, None, &wg_bg_params).unwrap(),
        readout,
    );
    // At centred tower x = L_x / 2, eta -> -eta mirrors x -> L_x - x, so delta_Phi(+A) == delta_Phi(-A),
    // and the odd component (delta_Phi(+A) - delta_Phi(-A)) / (2 * |delta_Phi_offset|) == 0 to <= 1e-12.
    let odd_sym_err = (phi_pos_c - phi_neg_c).abs() / phi_pos_off.abs();
    assert!(odd_sym_err <= 1e-12, "WG5 centred tower odd-symmetry err {odd_sym_err:.3e} > 1e-12");

    // 2. Offset tower dynamic CLSVOF sloshing vs dispersion relation & linear-wave integral.
    let (mass_err, omega_meas, omega_theory, peak_meas, peak_linear) =
        measure_sloshing_tower_signal(h_depth, amp, tower_offset, WaterGravityControl::None);
    assert!(mass_err <= 1e-12, "WG5 sloshing mass conservation err {mass_err:.3e} > 1e-12");
    let freq_err = rel_err(omega_meas, omega_theory);
    let amp_err = rel_err(peak_meas, peak_linear);
    assert!(
        freq_err <= 0.01,
        "WG5 frequency err {freq_err:.4} > 1% (meas={omega_meas:.4}, th={omega_theory:.4})"
    );
    assert!(
        amp_err <= 0.03,
        "WG5 peak amplitude err {amp_err:.4} > 3% (meas={peak_meas:.4e}, lin={peak_linear:.4e})"
    );

    // 3. Failing controls: BoussinesqOnlyControl, IgnoreFillFractionControl, and depth-halved H/2.
    let (_, _, _, peak_bouss, _) =
        measure_sloshing_tower_signal(h_depth, amp, tower_offset, WaterGravityControl::BoussinesqOnlyControl);
    let bouss_err = rel_err(peak_bouss, peak_linear);
    assert!(bouss_err > 0.90, "WG5 BoussinesqOnlyControl err={bouss_err:.4} <= 90%");

    let (_, _, _, peak_stair, _) = measure_sloshing_tower_signal(
        h_depth,
        amp,
        tower_offset,
        WaterGravityControl::IgnoreFillFractionControl,
    );
    let stair_err = rel_err(peak_stair, peak_linear);
    assert!(stair_err > 0.10, "WG5 IgnoreFillFractionControl err={stair_err:.4} <= 10%");

    let (_, omega_half, _, _, _) =
        measure_sloshing_tower_signal(0.5 * h_depth, amp, tower_offset, WaterGravityControl::None);
    let depth_shift = rel_err(omega_half, omega_theory);
    assert!(depth_shift > 0.05, "WG5 depth-halved frequency shift {depth_shift:.4} <= 5%");

    (mass_err, odd_sym_err, freq_err, amp_err, depth_shift)
}

#[test]
fn wg5_standing_wave_sloshing_through_tower_phase() {
    let (mass_err, odd_err, freq_err, amp_err, depth_shift) = run_wg5_standing_wave_sloshing();
    eprintln!(
        "WG5: mass_err={mass_err:.3e}, odd_sym_err={odd_err:.3e}, freq_err={freq_err:.4}, amp_err={amp_err:.4}, depth_halved_shift={depth_shift:.4}"
    );
}

fn run_wg6_response_weights_parity() -> (f64, f64, f64) {
    let dims = FluidDims::new(6, 6, 6, 0.1, Vec3::ZERO).unwrap();
    let tower = Vec3::new(0.95, 0.30, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let spec = FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).unwrap();
    let weights = WaterResponseWeights::new(dims, spec).unwrap();

    // 1. Exact <= 1e-12 parity on cell-aligned CLSVOF grid (delta_x_l == 0).
    let rho_w = 998.2_f64;
    let mut aligned = ClsvofGrid::new(
        dims,
        SolidMask::sealed_box(dims),
        FreeSurfaceParams { rho_water: rho_w, ..FreeSurfaceParams::default() },
    )
    .unwrap();
    aligned.set_flat_surface(0.40).unwrap();
    let wg_params = WaterGravityParams {
        eos: WaterEos::Constant(rho_w),
        rho_gas_kg_m3: 0.0,
        background_fill: None,
        control: WaterGravityControl::None,
    };
    let src_aligned = WaterGravitySource::from_clsvof(&aligned, None, &wg_params).unwrap();
    let phase_direct = reader.phase(tower, &src_aligned, readout);
    let phase_dot = weights
        .dot_clsvof(&aligned, WaterEos::Constant(rho_w), None, 0.0, WaterGravityControl::None)
        .unwrap();
    let contrib_aligned = weights
        .contribute_clsvof(&aligned, WaterEos::Constant(rho_w), None, 0.0, WaterGravityControl::None)
        .unwrap();
    let sum_ci: f64 = contrib_aligned.cell_phase_rad.iter().sum();
    let aligned_err = rel_err(phase_dot, phase_direct)
        .max(rel_err(contrib_aligned.total_phase_rad, phase_direct))
        .max(rel_err(sum_ci, phase_direct));
    assert!(aligned_err <= 1e-12, "WG6 aligned parity err {aligned_err:.3e} > 1e-12");

    // 2. Pre-allocated buffer zero-alloc path parity.
    let mut buf_m = vec![0.0_f64; dims.cell_count()];
    let mut buf_off = vec![Vec3::ZERO; dims.cell_count()];

    // 3. Fractional-fill mixed-cell CLSVOF parity (PLICS + dipole vs shifted-cube Reader::phase).
    let mut frac_grid = ClsvofGrid::new(
        dims,
        SolidMask::sealed_box(dims),
        FreeSurfaceParams { rho_water: rho_w, ..FreeSurfaceParams::default() },
    )
    .unwrap();
    frac_grid.set_flat_surface(0.337).unwrap();
    let src_frac = WaterGravitySource::from_clsvof(&frac_grid, None, &wg_params).unwrap();
    let frac_direct = reader.phase(tower, &src_frac, readout);
    let frac_dot = weights
        .dot_clsvof(&frac_grid, WaterEos::Constant(rho_w), None, 0.0, WaterGravityControl::None)
        .unwrap();
    let frac_contrib = weights
        .contribute_clsvof(&frac_grid, WaterEos::Constant(rho_w), None, 0.0, WaterGravityControl::None)
        .unwrap();
    let frac_sum_ci: f64 = frac_contrib.cell_phase_rad.iter().sum();

    let _ = fill_water_cell_masses_into(&frac_grid, None, &wg_params, &mut buf_m, &mut buf_off).unwrap();
    let buf_dot =
        weights.dot_cell_masses_with_centroids(&buf_m, &buf_off, WaterGravityControl::None).unwrap();

    let contrib_dot_err = rel_err(frac_contrib.total_phase_rad, frac_dot)
        .max(rel_err(frac_sum_ci, frac_dot))
        .max(rel_err(buf_dot, frac_dot));
    assert!(contrib_dot_err <= 1e-12, "WG6 sum c_i == dot_clsvof err {contrib_dot_err:.3e} > 1e-12");

    let frac_dipole_vs_source_err = rel_err(frac_dot, frac_direct);
    let frac_mono_dot = weights
        .dot_clsvof(
            &frac_grid,
            WaterEos::Constant(rho_w),
            None,
            0.0,
            WaterGravityControl::MonopoleOnlyControl,
        )
        .unwrap();
    let frac_mono_err = rel_err(frac_mono_dot, frac_direct);
    assert!(
        frac_dipole_vs_source_err < 1e-3 && frac_dipole_vs_source_err * 10.0 < frac_mono_err,
        "WG6 fractional dipole err={frac_dipole_vs_source_err:.3e}, mono={frac_mono_err:.3e}"
    );

    (aligned_err, contrib_dot_err, frac_dipole_vs_source_err)
}

#[test]
fn wg6_water_response_weights_parity_and_controls() {
    let (aligned_err, contrib_err, frac_err) = run_wg6_response_weights_parity();
    eprintln!(
        "WG6: aligned_err={aligned_err:.3e}, sum_ci_err={contrib_err:.3e}, frac_dipole_vs_source={frac_err:.3e}"
    );
}

cav_validate::case! {
    test: validation_water_full_density_gravity,
    name: "fluid.water_full_density_gravity",
    subsystem: "fluid",
    slice: "S10",
    reference: ClosedForm,
    against: "Full-density water gravity read & displaced volume: cut-cell vol_frac mass & Tanaka2001 EOS (<= 1e-12), neutral-buoyancy cancellation (<= 1e-12 Path 1, < 1e-3 Path 2), Archimedes sweep & closed-tank surface rise (<= 1e-12), PLIC centroid smooth tank level (<= 2e-3), standing-wave sloshing frequency (<= 1%) & amplitude (<= 3%), and WaterResponseWeights exact parity (<= 1e-12)",
    unit: Relative,
    tolerance: 1e-11,
    measure: {
        let (wg1_cut, wg1_two, _, _) = run_wg1_mass_vol_frac_and_eos();
        let (wg2_p1, _, _, _) = run_wg2_neutral_buoyancy_cancellation();
        let (wg3_sweep, wg3_mass, _, wg3_3term) = run_wg3_archimedes_and_surface_rise();
        let (wg4_vol, _, _, _, _) = run_wg4_plic_centroid_and_slab_level();
        let (wg5_mass, wg5_odd, _, _, _) = run_wg5_standing_wave_sloshing();
        let (wg6_aligned, wg6_contrib, _) = run_wg6_response_weights_parity();
        let worst = wg1_cut
            .max(wg1_two)
            .max(wg2_p1)
            .max(wg3_sweep)
            .max(wg3_mass)
            .max(wg3_3term)
            .max(wg4_vol)
            .max(wg5_mass)
            .max(wg5_odd)
            .max(wg6_aligned)
            .max(wg6_contrib);
        cav_validate::Measured::Error(worst)
    },
}
