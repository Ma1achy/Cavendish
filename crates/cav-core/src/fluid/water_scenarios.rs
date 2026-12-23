//! Macroscopic free-surface and coupled water scenarios (`TASK-S10-04`):
//! tanks (slosh and open-patch fill), quantitative Martin & Moyce (1952) dam break,
//! coupled floating and passing boats, steady and transient open-channel rivers, and
//! continuity-thinning ballistic waterfall stand-in.

use std::f64::consts::PI;
use std::sync::OnceLock;
use std::time::Instant;

use super::coupling::{CoupledFreeSurfaceSolver, CoupledRigidBody, CouplingControl, CouplingParams};
use super::free_surface::{ClsvofGrid, DomainFlowBcs, FaceFlowBc, FreeSurfaceParams, MassLedger};
use super::response::FluidResponseSpec;
use super::stamp::{BodyShape, GL8_NODES, GL8_WEIGHTS, GL16_NODES, GL16_WEIGHTS};
use super::water_gravity::{WaterEos, WaterGravityControl, WaterResponseWeights};
use super::{DomainWallSlip, FluidDims, FluidError, SolidMask};
use crate::Vec3;
use crate::constants::LOCAL_GRAVITY;
use crate::forward::{Channel, Instrument, Reader, Reading, Source};
use crate::time::Time;
use crate::voxel::kernel::prism_potential;

/// Martin & Moyce (1952, Part IV, Table 2, `a = 1 1/8 in`, `n^2 = 2`) experimental dam-break
/// surge-front pairs `(Z, T)` where `Z = x_front / a` and `T = n * t * sqrt(g / a)` with
/// `n = sqrt(2)` (`docs/research/fluids.md` §11).
pub const MARTIN_MOYCE_N2_TABLE2: &[(f64, f64)] = &[(1.44, 1.19), (1.89, 1.58), (2.33, 1.91), (3.22, 2.58)];

/// Paired failing control-arm selector for water scenarios (`TASK-S10-04`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WaterScenarioControl {
    /// Production physical configuration.
    #[default]
    None,
    /// `WS4` river control: perturbs upstream inflow velocity and stage by `+1%`
    /// (`u_in = 1.01 * U_0`, `z_in = 1.01 * z_0`, `u_out = U_0`).
    InflowPlus1PctControl,
    /// `WS5` waterfall control: disables continuity thinning (`d(z) = d_0`).
    ConstantThicknessSheetControl,
    /// `WS3` boat control: omits the displaced water anomaly (`-rho_w * V_sub`) when passing a tower.
    OmitDisplacedWaterControl,
    /// `WS3` boat control: perturbs hull density by `+10%` during coupled floating equilibrium.
    DensityPlus10PctControl,
    /// `WS1`/`WS5` gravity-read control: omits full-density `rho_w * f` water mass terms.
    BoussinesqOnlyControl,
    /// `WS1` tank-slosh control: halves the mean water depth `H -> 0.5 * H`.
    DepthHalvedControl,
}

/// Mass conservation ledger extended for open-boundary inflow/outflow domains (`TASK-S10-04`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpenBoundaryMassLedger {
    /// Underlying closed-formula [`MassLedger`] snapshot (`initial_kg`, `current_kg`,
    /// `redistributed_kg`, `divergence_account_kg`, `remainder_kg`).
    pub base: MassLedger,
    /// Cumulative liquid mass that entered across open outer boundaries, kg.
    pub inflow_kg: f64,
    /// Cumulative liquid mass that exited across open outer boundaries, kg.
    pub outflow_kg: f64,
    /// Cumulative net open-boundary mass influx `inflow_kg - outflow_kg`, kg.
    pub net_boundary_kg: f64,
    /// Unaccounted mass discrepancy `current_kg - initial_kg - net_boundary_kg - divergence_account_kg`, kg.
    pub remainder_kg: f64,
}

impl OpenBoundaryMassLedger {
    /// Initialises an [`OpenBoundaryMassLedger`] from an initial [`MassLedger`].
    #[must_use]
    pub const fn new(base: MassLedger) -> Self {
        Self { base, inflow_kg: 0.0, outflow_kg: 0.0, net_boundary_kg: 0.0, remainder_kg: base.remainder_kg }
    }

    /// Accumulates one completed [`ClsvofGrid`] step's open-boundary inflow/outflow fluxes and
    /// updates `remainder_kg`.
    pub fn record_step(&mut self, grid: &ClsvofGrid) {
        let rho_w = grid.params.rho_water;
        self.base = grid.ledger;
        self.inflow_kg += grid.last_boundary_inflow_m3() * rho_w;
        self.outflow_kg += grid.last_boundary_outflow_m3() * rho_w;
        self.net_boundary_kg = self.inflow_kg - self.outflow_kg;
        self.remainder_kg = self.base.current_kg
            - self.base.initial_kg
            - self.net_boundary_kg
            - self.base.divergence_account_kg;
    }

    /// Relative unaccounted mass discrepancy `|remainder_kg| / max(|initial_kg|, |inflow_kg|, |outflow_kg|, 1e-30)`.
    #[must_use]
    pub fn relative_remainder(&self) -> f64 {
        let scale =
            self.base.initial_kg.abs().max(self.inflow_kg.abs()).max(self.outflow_kg.abs()).max(1e-30);
        self.remainder_kg.abs() / scale
    }
}

/// Exact uniform finite rectangular prism `[min, max]` gravitational [`Source`] via `prism_potential`.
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

#[inline]
fn rel_err(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs().max(1e-30)
}

fn fill_standing_wave_profile(grid: &mut ClsvofGrid, h_depth: f64, amp: f64, k_wave: f64) {
    let (nx, ny, nz) = (grid.dims.nx, grid.dims.ny, grid.dims.nz);
    let h = grid.dims.h;
    let mut fill = vec![0.0_f64; grid.dims.cell_count()];
    for i in 0..nx {
        let x0 = grid.dims.origin.x + (i as f64) * h;
        let mut z_surf_avg = 0.0_f64;
        for q in 0..8 {
            let xq = x0 + (f64::from(q) + 0.5) / 8.0 * h;
            z_surf_avg += h_depth + amp * (k_wave * (xq - grid.dims.origin.x)).cos();
        }
        z_surf_avg /= 8.0;
        for k in 0..nz {
            let z_lo = grid.dims.origin.z + (k as f64) * h;
            let frac = ((z_surf_avg - z_lo) / h).clamp(0.0, 1.0);
            for j in 0..ny {
                fill[grid.dims.cell_idx(i, j, k)] = frac;
            }
        }
    }
    grid.params.z_ref = grid.dims.origin.z + h_depth;
    grid.params.ref_point = Some(Vec3::new(0.0, 0.0, grid.params.z_ref));
    grid.set_fill(&fill).expect("standing-wave fill matches grid dims");
}

/// Metrics returned by [`run_tank_slosh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankSloshReport {
    /// Measured fundamental slosh angular frequency `omega`, rad/s.
    pub omega_meas_rad_s: f64,
    /// Analytical linear dispersion angular frequency `sqrt(g k tanh(k H))` at nominal depth, rad/s.
    pub omega_theory_rad_s: f64,
    /// Relative frequency error `|omega_meas - omega_theory| / omega_theory`.
    pub freq_rel_err: f64,
    /// Centred-tower reflection odd-symmetry error.
    pub odd_symmetry_err: f64,
    /// Worst `MassLedger` relative remainder across the slosh run.
    pub ledger_rel_remainder: f64,
    /// Worst relative total water mass error across the slosh run.
    pub max_mass_rel_err: f64,
}

/// Runs the standing-wave tank slosh scenario (`WS1a`) under `control`.
#[must_use]
pub fn run_tank_slosh(control: WaterScenarioControl) -> TankSloshReport {
    let h = 0.05_f64;
    let dims = FluidDims::new(24, 1, 16, h, Vec3::ZERO).expect("valid slosh dims");
    let l_x = (dims.nx as f64) * h;
    let l_y = (dims.ny as f64) * h;
    let k_wave = PI / l_x;
    let h_nom = 0.42_f64;
    let h_depth = if control == WaterScenarioControl::DepthHalvedControl { 0.5 * h_nom } else { h_nom };
    let amp = 0.025_f64;
    let rho_w = 1000.0_f64;
    let g = LOCAL_GRAVITY;

    let omega_theory_rad_s = (g * k_wave * (k_wave * h_nom).tanh()).sqrt();
    let period_nom = 2.0 * PI / omega_theory_rad_s;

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

    let instrument = Instrument::aion10();
    let tower_centre = Vec3::new(0.5 * l_x, 0.5 * l_y, 0.0);
    let tower_offset = Vec3::new(-0.35, 0.5 * l_y, 0.0);
    let weights_centre = WaterResponseWeights::new(
        dims,
        FluidResponseSpec::new(0, tower_centre, instrument, Channel::Gradiometer).expect("valid centre spec"),
    )
    .expect("valid centre weights");
    let weights_offset = WaterResponseWeights::new(
        dims,
        FluidResponseSpec::new(1, tower_offset, instrument, Channel::Gradiometer).expect("valid offset spec"),
    )
    .expect("valid offset weights");

    // 1. Centred-tower odd symmetry check (eta -> -eta mirrors x -> L_x - x).
    let mut g_pos = ClsvofGrid::new(dims, mask.clone(), fs_params).expect("valid grid");
    let mut g_neg = ClsvofGrid::new(dims, mask.clone(), fs_params).expect("valid grid");
    let mut g_flat = ClsvofGrid::new(dims, mask.clone(), fs_params).expect("valid grid");
    fill_standing_wave_profile(&mut g_pos, h_depth, amp, k_wave);
    fill_standing_wave_profile(&mut g_neg, h_depth, -amp, k_wave);
    g_flat.set_flat_surface(h_depth).expect("valid flat surface");

    let eos = WaterEos::Constant(rho_w);
    let wg_ctrl = if control == WaterScenarioControl::BoussinesqOnlyControl {
        WaterGravityControl::BoussinesqOnlyControl
    } else {
        WaterGravityControl::None
    };

    let phi_flat_c = weights_centre.dot_clsvof(&g_flat, eos, None, 0.0, wg_ctrl).expect("dot_clsvof");
    let phi_pos_c =
        weights_centre.dot_clsvof(&g_pos, eos, None, 0.0, wg_ctrl).expect("dot_clsvof") - phi_flat_c;
    let phi_neg_c =
        weights_centre.dot_clsvof(&g_neg, eos, None, 0.0, wg_ctrl).expect("dot_clsvof") - phi_flat_c;
    let phi_flat_off = weights_offset.dot_clsvof(&g_flat, eos, None, 0.0, wg_ctrl).expect("dot_clsvof");
    let phi_pos_off =
        weights_offset.dot_clsvof(&g_pos, eos, None, 0.0, wg_ctrl).expect("dot_clsvof") - phi_flat_off;
    let odd_symmetry_err = (phi_pos_c - phi_neg_c).abs() / phi_pos_off.abs().max(1e-30);

    // 2. Dynamic slosh integration over ~0.65 nominal periods (0.90 when depth-halved so zero-crossing occurs).
    let span_periods = if control == WaterScenarioControl::DepthHalvedControl { 0.95 } else { 0.65 };
    let n_steps = 110usize;
    let dt = span_periods * period_nom / (n_steps as f64);

    let mut times = Vec::with_capacity(n_steps + 1);
    let mut signals = Vec::with_capacity(n_steps + 1);
    times.push(0.0_f64);
    signals.push(phi_pos_off);

    let mut ledger_rel_remainder = 0.0_f64;
    let mut max_mass_rel_err = 0.0_f64;

    for step_idx in 1..=n_steps {
        let rep = g_pos.step(dt).expect("slosh step");
        ledger_rel_remainder = ledger_rel_remainder.max(rep.ledger.relative_remainder());
        max_mass_rel_err = max_mass_rel_err.max(rep.ledger.relative_mass_error());
        let phi =
            weights_offset.dot_clsvof(&g_pos, eos, None, 0.0, wg_ctrl).expect("dot_clsvof") - phi_flat_off;
        times.push((step_idx as f64) * dt);
        signals.push(phi);
    }

    let mut t_zero = None;
    for w in 1..signals.len() {
        if signals[w - 1] * signals[w] <= 0.0 && signals[w - 1].abs() + signals[w].abs() > 0.0 {
            let frac = signals[w - 1].abs() / (signals[w - 1].abs() + signals[w].abs());
            t_zero = Some(times[w - 1] + frac * (times[w] - times[w - 1]));
            break;
        }
    }
    let omega_meas_rad_s = t_zero.map_or(0.0, |tz| 0.5 * PI / tz);
    let freq_rel_err = rel_err(omega_meas_rad_s, omega_theory_rad_s);

    TankSloshReport {
        omega_meas_rad_s,
        omega_theory_rad_s,
        freq_rel_err,
        odd_symmetry_err,
        ledger_rel_remainder,
        max_mass_rel_err,
    }
}

/// Metrics returned by [`run_tank_fill`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankFillReport {
    /// Number of time steps executed.
    pub steps: usize,
    /// Total simulated duration, seconds.
    pub sim_time_s: f64,
    /// Measured mean stage rise `Delta z`, metres.
    pub delta_z_meas_m: f64,
    /// Analytical stage rise `Q_in * t / A_tank`, metres.
    pub delta_z_expected_m: f64,
    /// Relative stage-rise error `|delta_z_meas - delta_z_expected| / delta_z_expected`.
    pub delta_z_rel_err: f64,
    /// Open-boundary mass ledger after filling.
    pub ledger: OpenBoundaryMassLedger,
    /// Interferometer phase read from `WaterResponseWeights::dot_clsvof`, radians.
    pub phase_clsvof_rad: f64,
    /// Exact analytical uniform slab `Source` phase, radians.
    pub phase_slab_rad: f64,
    /// Relative phase discrepancy between CLSVOF grid and analytic slab.
    pub phase_rel_err: f64,
}

/// Runs the open-patch tank filling scenario (`WS1b`) under `control`.
#[must_use]
pub fn run_tank_fill(control: WaterScenarioControl) -> TankFillReport {
    let h = 0.1_f64;
    let dims = FluidDims::new(12, 1, 10, h, Vec3::ZERO).expect("valid tank-fill dims");
    let l_x = (dims.nx as f64) * h;
    let l_y = (dims.ny as f64) * h;
    let a_tank = l_x * l_y;
    let z_0 = 0.30_f64;
    let h_in = 0.30_f64;
    let u_in = 0.06_f64;
    let q_in = (h_in * l_y) * u_in;
    let rho_w = 1000.0_f64;

    let flow_bcs = DomainFlowBcs {
        x_min: FaceFlowBc::Inflow { velocity_m_s: u_in, surface_z_m: h_in },
        ..DomainFlowBcs::sealed()
    };
    let params = FreeSurfaceParams {
        rho_water: rho_w,
        nu: 0.0,
        gravity: LOCAL_GRAVITY,
        z_ref: z_0,
        no_slip: false,
        wall_slip: DomainWallSlip::slab_y_free_slip(),
        flow_bcs,
        ..FreeSurfaceParams::default()
    };
    let mut grid = ClsvofGrid::new(dims, SolidMask::sealed_box(dims), params).expect("valid grid");
    grid.set_flat_surface(z_0).expect("valid initial surface");

    let mut ledger = OpenBoundaryMassLedger::new(grid.ledger);
    let steps = 60usize;
    let dt = 0.05_f64;
    let sim_time_s = (steps as f64) * dt;

    for _ in 0..steps {
        let _ = grid.step(dt).expect("tank fill step");
        ledger.record_step(&grid);
    }

    let z_final_meas = grid.liquid_mass_kg() / (rho_w * a_tank);
    let delta_z_meas_m = z_final_meas - z_0;
    let delta_z_expected_m = q_in * sim_time_s / a_tank;
    let delta_z_rel_err = rel_err(delta_z_meas_m, delta_z_expected_m);

    let tower = Vec3::new(0.5 * l_x, -2.0, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let spec = FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).expect("valid spec");
    let weights = WaterResponseWeights::new(dims, spec).expect("valid weights");

    let wg_ctrl = if control == WaterScenarioControl::BoussinesqOnlyControl {
        WaterGravityControl::BoussinesqOnlyControl
    } else {
        WaterGravityControl::None
    };
    let phase_clsvof_rad =
        weights.dot_clsvof(&grid, WaterEos::Constant(rho_w), None, 0.0, wg_ctrl).expect("dot_clsvof");
    let slab = FiniteWaterSlabSource {
        min: Vec3::ZERO,
        max: Vec3::new(l_x, l_y, z_0 + delta_z_expected_m),
        density: rho_w,
    };
    let phase_slab_rad = reader.phase(tower, &slab, readout);
    let phase_rel_err = rel_err(phase_clsvof_rad, phase_slab_rad);

    TankFillReport {
        steps,
        sim_time_s,
        delta_z_meas_m,
        delta_z_expected_m,
        delta_z_rel_err,
        ledger,
        phase_clsvof_rad,
        phase_slab_rad,
        phase_rel_err,
    }
}

/// Metrics returned by [`run_dam_break_martin_moyce`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DamBreakReport {
    /// Maximum error `|Z_sim - Z_ref| / max(0.05 * Z_ref, h / a)` across [`MARTIN_MOYCE_N2_TABLE2`]
    /// (`<= 1.0` means every point is within `max(5%, 1*h)`).
    pub max_table_normalised_err: f64,
    /// Worst relative error `|Z_sim - Z_ref| / Z_ref` across [`MARTIN_MOYCE_N2_TABLE2`].
    pub max_table_rel_err: f64,
    /// Peak smoothed dimensionless front speed `dZ / dT`.
    pub peak_dz_dt: f64,
    /// Worst `MassLedger` relative error across the run.
    pub max_mass_rel_err: f64,
    /// Worst `MassLedger` relative remainder across the run.
    pub max_ledger_rel_remainder: f64,
    /// Time shift applied in dimensionless `T` to align `Z = 1.44` with `T = 1.19`.
    pub time_origin_shift_t: f64,
}

struct DamBreakTrajectory {
    t_raw: Vec<f64>,
    z_vals: Vec<f64>,
    t_at_144: Option<f64>,
    max_mass_rel_err: f64,
    max_ledger_rel_remainder: f64,
    cell_z: f64,
}

fn simulate_dam_break_trajectory(gravity_scale: f64) -> DamBreakTrajectory {
    let h = 0.05_f64;
    let dims = FluidDims::new(32, 1, 16, h, Vec3::ZERO).expect("valid dam-break dims");
    let a = 6.0 * h;
    let h0 = 2.0 * a; // n^2 = 2 => n = sqrt(2)
    let g_nom = LOCAL_GRAVITY;
    let t_scale_nom = (2.0 * g_nom / a).sqrt();

    let params = FreeSurfaceParams {
        rho_water: 1000.0,
        nu: 0.0,
        gravity: g_nom * gravity_scale,
        z_ref: h0,
        no_slip: false,
        wall_slip: DomainWallSlip::slab_y_free_slip(),
        tvd_momentum: true,
        ..FreeSurfaceParams::default()
    };
    let mut grid = ClsvofGrid::new(dims, SolidMask::sealed_box(dims), params).expect("valid grid");
    grid.set_fill_from_sdf(|p| (p.x - a).max(p.z - h0), 8).expect("valid dam-break column");

    let dt = 0.0015_f64;
    let steps = 285usize;
    let mut t_raw = Vec::with_capacity(steps + 1);
    let mut z_vals = Vec::with_capacity(steps + 1);
    t_raw.push(0.0_f64);
    z_vals.push(grid.water_front_x(0.01) / a);

    let mut max_mass_rel_err = 0.0_f64;
    let mut max_ledger_rel_remainder = 0.0_f64;

    for s in 1..=steps {
        let rep = grid.step(dt).expect("dam-break step");
        max_mass_rel_err = max_mass_rel_err.max(rep.ledger.relative_mass_error());
        max_ledger_rel_remainder = max_ledger_rel_remainder.max(rep.ledger.relative_remainder());
        t_raw.push((s as f64) * dt * t_scale_nom);
        z_vals.push(grid.water_front_x(0.01) / a);
    }

    let mut t_at_144 = None;
    for idx in 1..z_vals.len() {
        if z_vals[idx - 1] <= 1.44 && z_vals[idx] >= 1.44 {
            let dz = (z_vals[idx] - z_vals[idx - 1]).max(1e-12);
            let frac = ((1.44 - z_vals[idx - 1]) / dz).clamp(0.0, 1.0);
            t_at_144 = Some(t_raw[idx - 1] + frac * (t_raw[idx] - t_raw[idx - 1]));
            break;
        }
    }

    DamBreakTrajectory { t_raw, z_vals, t_at_144, max_mass_rel_err, max_ledger_rel_remainder, cell_z: h / a }
}

fn nominal_dam_break_origin_shift() -> f64 {
    static NOMINAL_SHIFT: OnceLock<f64> = OnceLock::new();
    *NOMINAL_SHIFT.get_or_init(|| {
        let nom = simulate_dam_break_trajectory(1.0);
        let t_144 = nom.t_at_144.expect("nominal 1.0*g dam-break front Z must cross 1.44");
        1.19 - t_144
    })
}

/// Runs the quantitative Martin & Moyce (1952) Table 2 (`n^2 = 2`) dam break (`WS2`).
///
/// Nominal production call is `run_dam_break_martin_moyce(1.0, true)`. Controls test
/// `gravity_scale = 0.8` (`0.8 * g`) and `shift_time_origin = false` (unshifted `t = 0` origin).
///
/// # Panics
/// Panics if the `1.0 * g` dam-break surge front `Z` fails to cross `1.44` when origin shifting
/// is requested.
#[must_use]
pub fn run_dam_break_martin_moyce(gravity_scale: f64, shift_time_origin: bool) -> DamBreakReport {
    let traj = simulate_dam_break_trajectory(gravity_scale);

    let time_origin_shift_t = if shift_time_origin {
        if (gravity_scale - 1.0).abs() < 1e-12 {
            let t_144 = traj.t_at_144.expect("1.0*g dam-break surge front Z must cross 1.44");
            1.19 - t_144
        } else {
            // Measured from the nominal 1.0*g trajectory so gravity-scaled runs compare at equal physical times.
            nominal_dam_break_origin_shift()
        }
    } else {
        0.0
    };

    let t_shifted: Vec<f64> = traj.t_raw.iter().map(|&tr| tr + time_origin_shift_t).collect();

    let interp_z_at = |target_t: f64| -> f64 {
        if target_t <= t_shifted[0] {
            return traj.z_vals[0];
        }
        for idx in 1..t_shifted.len() {
            if t_shifted[idx] >= target_t {
                let dt_seg = (t_shifted[idx] - t_shifted[idx - 1]).max(1e-12);
                let frac = (target_t - t_shifted[idx - 1]) / dt_seg;
                return traj.z_vals[idx - 1] + frac * (traj.z_vals[idx] - traj.z_vals[idx - 1]);
            }
        }
        *traj.z_vals.last().unwrap_or(&1.0)
    };

    let mut max_table_normalised_err = 0.0_f64;
    let mut max_table_rel_err = 0.0_f64;
    for &(z_ref, t_ref) in MARTIN_MOYCE_N2_TABLE2 {
        let z_sim = interp_z_at(t_ref);
        let abs_e = (z_sim - z_ref).abs();
        let tol = (0.05 * z_ref).max(traj.cell_z);
        max_table_normalised_err = max_table_normalised_err.max(abs_e / tol);
        max_table_rel_err = max_table_rel_err.max(abs_e / z_ref);
    }

    // Windowed derivative dZ / dT across ~24-step (~0.29 T) span to suppress cell-crossing stairsteps.
    let win = 24usize;
    let mut peak_dz_dt = 0.0_f64;
    for idx in win..traj.z_vals.len() {
        let dt_w = t_shifted[idx] - t_shifted[idx - win];
        if dt_w > 1e-12 {
            peak_dz_dt = peak_dz_dt.max((traj.z_vals[idx] - traj.z_vals[idx - win]) / dt_w);
        }
    }

    DamBreakReport {
        max_table_normalised_err,
        max_table_rel_err,
        peak_dz_dt,
        max_mass_rel_err: traj.max_mass_rel_err,
        max_ledger_rel_remainder: traj.max_ledger_rel_remainder,
        time_origin_shift_t,
    }
}

/// Metrics returned by [`run_boat_floating_and_passing`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoatScenarioReport {
    /// Measured floating equilibrium draught, metres.
    pub draught_m: f64,
    /// Analytical Archimedes draught `0.5 * H`, metres.
    pub expected_draught_m: f64,
    /// Relative draught error `|draught - 0.5 H| / (0.5 H)`.
    pub draught_rel_err: f64,
    /// Maximum coupled divergence across floating and passing runs, `1/s`.
    pub max_coupled_div: f64,
    /// Maximum water mass relative error across floating and passing runs.
    pub water_mass_rel_err: f64,
    /// Peak bare-boat monopole phase at the passing tower, radians.
    pub peak_bare_phase_rad: f64,
    /// Peak net coupled boat+water phase at the passing tower, radians.
    pub peak_net_phase_rad: f64,
    /// Ratio `peak_net_phase_rad / peak_bare_phase_rad` (`< 0.5` under Archimedes dipole cancellation).
    pub dipole_to_bare_ratio: f64,
}

/// Runs the coupled floating & horizontally passing boat scenario (`WS3`) under `control`.
#[must_use]
pub fn run_boat_floating_and_passing(control: WaterScenarioControl) -> BoatScenarioReport {
    let h = 0.1_f64;
    let rho_w = 1000.0_f64;
    let z_surf0 = 5.37 * h;
    let box_h = 4.0 * h;
    let expected_draught_m = 0.5 * box_h;
    let half_extents = Vec3::new(1.5 * h, 1.5 * h, 0.5 * box_h);

    // 1. Floating equilibrium draught check (14 x 8 x 10 tank).
    let float_dims = FluidDims::new(14, 8, 10, h, Vec3::ZERO).expect("valid float dims");
    let mut float_fluid = ClsvofGrid::new(
        float_dims,
        SolidMask::sealed_box(float_dims),
        FreeSurfaceParams {
            rho_water: rho_w,
            nu: 1e-5,
            gravity: LOCAL_GRAVITY,
            z_ref: z_surf0,
            pressure_tol: 1e-13,
            pressure_max_iters: 200,
            ..FreeSurfaceParams::default()
        },
    )
    .expect("valid float fluid");
    float_fluid.set_flat_surface(z_surf0).expect("valid surface");

    let mut hull_float = CoupledRigidBody::new(
        BodyShape::Box { half_extents },
        Vec3::new(7.0 * h, 4.0 * h, z_surf0 - expected_draught_m + 0.5 * box_h),
        0.5 * rho_w,
    );
    hull_float.linear_damping = 4.5;
    hull_float.angular_damping = 4.5;

    let coupling_ctrl = if control == WaterScenarioControl::DensityPlus10PctControl {
        CouplingControl::DensityPlus10PctControl
    } else {
        CouplingControl::None
    };
    let mut float_solver = CoupledFreeSurfaceSolver::new(
        float_fluid,
        None,
        vec![hull_float],
        CouplingParams { control: coupling_ctrl, ..CouplingParams::default() },
    )
    .expect("valid float solver");

    let mut max_coupled_div = 0.0_f64;
    let mut water_mass_rel_err = 0.0_f64;
    for _ in 0..25 {
        let rep = float_solver.step(0.01).expect("float step");
        max_coupled_div = max_coupled_div.max(rep.max_coupled_div);
        water_mass_rel_err = water_mass_rel_err.max(rep.fluid_report.ledger.relative_mass_error());
    }
    let mut z_surf_far = 0.0_f64;
    for k in 0..float_dims.nz {
        z_surf_far += float_solver.fluid.fill[float_dims.cell_idx(0, 0, k)] * h;
    }
    let draught_m = z_surf_far - (float_solver.bodies[0].position.z - 0.5 * box_h);
    let draught_rel_err = rel_err(draught_m, expected_draught_m);

    // 2. Passing boat horizontally past an AION-10 tower (16 x 6 x 8 channel).
    let pass_dims = FluidDims::new(16, 6, 8, h, Vec3::ZERO).expect("valid pass dims");
    let z_surf_pass = 4.37 * h;
    let fs_pass_params = FreeSurfaceParams {
        rho_water: rho_w,
        nu: 1e-5,
        gravity: LOCAL_GRAVITY,
        z_ref: z_surf_pass,
        pressure_tol: 1e-13,
        pressure_max_iters: 200,
        ..FreeSurfaceParams::default()
    };
    let mut pass_fluid =
        ClsvofGrid::new(pass_dims, SolidMask::sealed_box(pass_dims), fs_pass_params).expect("valid fluid");
    pass_fluid.set_flat_surface(z_surf_pass).expect("valid surface");

    let mut calm_fluid =
        ClsvofGrid::new(pass_dims, SolidMask::sealed_box(pass_dims), fs_pass_params).expect("valid calm");
    calm_fluid.set_flat_surface(z_surf_pass).expect("valid calm surface");

    let mut hull_pass = CoupledRigidBody::new(
        BodyShape::Box { half_extents },
        Vec3::new(4.0 * h, 3.0 * h, z_surf_pass - expected_draught_m + 0.5 * box_h),
        0.5 * rho_w,
    );
    hull_pass.velocity = Vec3::new(1.0, 0.0, 0.0);

    let mut pass_solver =
        CoupledFreeSurfaceSolver::new(pass_fluid, None, vec![hull_pass], CouplingParams::default())
            .expect("valid pass solver");

    let tower = Vec3::new(0.80, -0.50, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let weights = WaterResponseWeights::new(
        pass_dims,
        FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).expect("valid spec"),
    )
    .expect("valid weights");

    let phi_calm = weights
        .dot_clsvof(&calm_fluid, WaterEos::Constant(rho_w), None, 0.0, WaterGravityControl::None)
        .expect("dot_clsvof");

    let eval_step = |solver: &CoupledFreeSurfaceSolver| -> (f64, f64) {
        let pos = solver.bodies[0].position;
        let bare = FiniteWaterSlabSource {
            min: pos - half_extents,
            max: pos + half_extents,
            density: solver.bodies[0].density_kg_m3,
        };
        let phi_bare = reader.phase(tower, &bare, readout);
        let phi_net = if control == WaterScenarioControl::OmitDisplacedWaterControl {
            phi_bare
        } else {
            let phi_water = weights
                .dot_clsvof(&solver.fluid, WaterEos::Constant(rho_w), None, 0.0, WaterGravityControl::None)
                .expect("dot_clsvof");
            (phi_water - phi_calm) + phi_bare
        };
        (phi_bare.abs(), phi_net.abs())
    };

    let (b0, n0) = eval_step(&pass_solver);
    let mut peak_bare_phase_rad = b0;
    let mut peak_net_phase_rad = n0;

    for s in 0..45 {
        let rep = pass_solver.step(0.01).expect("pass step");
        max_coupled_div = max_coupled_div.max(rep.max_coupled_div);
        water_mass_rel_err = water_mass_rel_err.max(rep.fluid_report.ledger.relative_mass_error());
        if s % 5 == 4 {
            let (pb, pn) = eval_step(&pass_solver);
            peak_bare_phase_rad = peak_bare_phase_rad.max(pb);
            peak_net_phase_rad = peak_net_phase_rad.max(pn);
        }
    }

    let dipole_to_bare_ratio = peak_net_phase_rad / peak_bare_phase_rad.max(1e-30);

    BoatScenarioReport {
        draught_m,
        expected_draught_m,
        draught_rel_err,
        max_coupled_div,
        water_mass_rel_err,
        peak_bare_phase_rad,
        peak_net_phase_rad,
        dipole_to_bare_ratio,
    }
}

/// Metrics returned by [`run_steady_river`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SteadyRiverReport {
    /// Number of time steps executed.
    pub steps: usize,
    /// Total simulated duration, seconds.
    pub sim_time_s: f64,
    /// Maximum directional Courant number across the run.
    pub max_cfl: f64,
    /// Sample standard deviation of interferometer tower phase `std(Delta_Phi)`, radians.
    pub phase_std_rad: f64,
    /// Maximum discrete liquid divergence `max |div u|`, `1/s`.
    pub max_div_liquid: f64,
    /// Open-boundary mass ledger after the run.
    pub ledger: OpenBoundaryMassLedger,
    /// Relative stage rise `|z_final - z_0| / z_0`.
    pub stage_rise_frac: f64,
    /// Wall-clock runtime of the simulation loop, seconds.
    pub elapsed_s: f64,
}

/// Runs the `steady_river_silent` open-channel scenario (`WS4a`, full `3600 s` hour in production).
#[must_use]
pub fn run_steady_river(control: WaterScenarioControl) -> SteadyRiverReport {
    let u0 = 0.25_f64;
    let z0 = 1.50_f64;
    let (u_in, z_in, steps, dt) = if control == WaterScenarioControl::InflowPlus1PctControl {
        (1.01 * u0, 1.01 * z0, 800usize, 0.05_f64)
    } else {
        (u0, z0, 7200usize, 0.5_f64)
    };
    run_steady_river_with_bcs(
        u_in,
        u0,
        FaceFlowBc::OutflowMatchedVelocity { velocity_m_s: u0 },
        z0,
        z_in,
        steps,
        dt,
    )
}

/// Runs a uniform steady river using [`FaceFlowBc::OutflowPressure`] (`p_kin_prime = 0.0`) at the
/// downstream outlet for `steps` steps (`dt = 0.5 s`).
#[must_use]
pub fn run_steady_river_pressure_outlet(steps: usize) -> SteadyRiverReport {
    let u0 = 0.25_f64;
    let z0 = 1.50_f64;
    run_steady_river_with_bcs(u0, u0, FaceFlowBc::OutflowPressure { p_kin_prime: 0.0 }, z0, z0, steps, 0.5)
}

/// Runs a uniform steady river at arbitrary (possibly non-grid-aligned) stage `surface_z_m` using
/// [`FaceFlowBc::OutflowMatchedVelocity`] for `steps` steps (`dt = 0.5 s`).
#[must_use]
pub fn run_steady_river_at_stage(surface_z_m: f64, steps: usize) -> SteadyRiverReport {
    let u0 = 0.25_f64;
    run_steady_river_with_bcs(
        u0,
        u0,
        FaceFlowBc::OutflowMatchedVelocity { velocity_m_s: u0 },
        surface_z_m,
        surface_z_m,
        steps,
        0.5,
    )
}

/// Runs a uniform steady river at arbitrary (possibly non-grid-aligned) stage `surface_z_m` using
/// [`FaceFlowBc::OutflowPressure`] (`p_kin_prime = 0.0`) for `steps` steps (`dt = 0.5 s`).
#[must_use]
pub fn run_steady_river_pressure_outlet_at_stage(surface_z_m: f64, steps: usize) -> SteadyRiverReport {
    let u0 = 0.25_f64;
    run_steady_river_with_bcs(
        u0,
        u0,
        FaceFlowBc::OutflowPressure { p_kin_prime: 0.0 },
        surface_z_m,
        surface_z_m,
        steps,
        0.5,
    )
}

/// Metrics returned by [`run_pressure_driven_channel`] for non-zero [`FaceFlowBc::OutflowPressure`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PressureChannelReport {
    /// Mean `x`-face velocity across the channel at the final step, m/s.
    pub final_u_m_s: f64,
    /// Analytical uniform velocity `-(p_max - p_min) / L_x * t_total`, m/s.
    pub expected_u_m_s: f64,
    /// Relative velocity error `|final_u_m_s - expected_u_m_s| / max(|expected_u_m_s|, 1e-30)`.
    pub velocity_rel_err: f64,
    /// Maximum velocity spread `max |u - final_u_m_s|` across all `x`-faces, m/s.
    pub max_face_spread_m_s: f64,
    /// Maximum discrete liquid divergence across all steps, `1/s`.
    pub max_div_liquid: f64,
}

/// Runs a full closed-top duct driven by non-zero [`FaceFlowBc::OutflowPressure`] Dirichlet
/// values `p_min` at `x_min` and `p_max` at `x_max` for `steps` steps of size `dt`.
#[must_use]
pub fn run_pressure_driven_channel(p_min: f64, p_max: f64, steps: usize, dt: f64) -> PressureChannelReport {
    let h = 0.5_f64;
    let dims = FluidDims::new(8, 1, 2, h, Vec3::ZERO).expect("valid pressure-channel dims");
    let l_x = (dims.nx as f64) * h;
    let z_top = (dims.nz as f64) * h;
    let flow_bcs = DomainFlowBcs {
        x_min: FaceFlowBc::OutflowPressure { p_kin_prime: p_min },
        x_max: FaceFlowBc::OutflowPressure { p_kin_prime: p_max },
        ..DomainFlowBcs::sealed()
    };
    let params = FreeSurfaceParams {
        rho_water: 1000.0,
        nu: 0.0,
        gravity: LOCAL_GRAVITY,
        z_ref: z_top,
        no_slip: false,
        wall_slip: DomainWallSlip::slab_y_free_slip(),
        flow_bcs,
        ..FreeSurfaceParams::default()
    };
    let mut grid = ClsvofGrid::new(dims, SolidMask::sealed_box(dims), params).expect("valid grid");
    grid.set_flat_surface(z_top).expect("valid full duct");

    let mut max_div_liquid = 0.0_f64;
    for _ in 0..steps {
        let rep = grid.step(dt).expect("pressure-channel step");
        max_div_liquid = max_div_liquid.max(rep.max_div_liquid);
    }

    let u_sum: f64 = grid.u.iter().sum();
    let final_u_m_s = u_sum / (grid.u.len() as f64);
    let max_face_spread_m_s = grid.u.iter().map(|&u| (u - final_u_m_s).abs()).fold(0.0_f64, f64::max);
    let expected_u_m_s = -((p_max - p_min) / l_x) * (steps as f64) * dt;
    let velocity_rel_err = rel_err(final_u_m_s, expected_u_m_s);

    PressureChannelReport {
        final_u_m_s,
        expected_u_m_s,
        velocity_rel_err,
        max_face_spread_m_s,
        max_div_liquid,
    }
}

fn run_steady_river_with_bcs(
    u_in: f64,
    u_init: f64,
    x_max_bc: FaceFlowBc,
    z_0: f64,
    z_in: f64,
    steps: usize,
    dt: f64,
) -> SteadyRiverReport {
    let t_start = Instant::now();
    let h = 0.5_f64;
    let dims = FluidDims::new(8, 1, 6, h, Vec3::ZERO).expect("valid river dims");
    let l_x = (dims.nx as f64) * h;
    let l_y = (dims.ny as f64) * h;
    let a_chan = l_x * l_y;
    let rho_w = 1000.0_f64;

    let flow_bcs = DomainFlowBcs {
        x_min: FaceFlowBc::Inflow { velocity_m_s: u_in, surface_z_m: z_in },
        x_max: x_max_bc,
        ..DomainFlowBcs::sealed()
    };
    let params = FreeSurfaceParams {
        rho_water: rho_w,
        nu: 0.0,
        gravity: LOCAL_GRAVITY,
        z_ref: z_0,
        no_slip: false,
        wall_slip: DomainWallSlip::slab_y_free_slip(),
        flow_bcs,
        ..FreeSurfaceParams::default()
    };

    let mut grid = ClsvofGrid::new(dims, SolidMask::sealed_box(dims), params).expect("valid grid");
    grid.set_flat_surface(z_0).expect("valid surface");
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            for i in 0..=dims.nx {
                let is_wet = if i == 0 {
                    grid.fill[dims.cell_idx(0, j, k)] > 0.0
                } else if i == dims.nx {
                    grid.fill[dims.cell_idx(dims.nx - 1, j, k)] > 0.0
                } else {
                    grid.fill[dims.cell_idx(i - 1, j, k)] > 0.0 || grid.fill[dims.cell_idx(i, j, k)] > 0.0
                };
                if is_wet {
                    grid.u[dims.u_idx(i, j, k)] = u_init;
                }
            }
        }
    }

    let tower = Vec3::new(0.5 * l_x, -2.0, 0.0);
    let weights = WaterResponseWeights::new(
        dims,
        FluidResponseSpec::new(0, tower, Instrument::aion10(), Channel::Gradiometer).expect("valid spec"),
    )
    .expect("valid weights");

    let mut ledger = OpenBoundaryMassLedger::new(grid.ledger);
    let phi_0 = weights
        .dot_clsvof(&grid, WaterEos::Constant(rho_w), None, 0.0, WaterGravityControl::None)
        .expect("dot_clsvof");
    // Shifted Welford online variance avoids catastrophic cancellation on near-constant series.
    let mut welford_mean = 0.0_f64;
    let mut welford_m2 = 0.0_f64;
    let mut sample_count = 1usize;

    let mut max_cfl = 0.0_f64;
    let mut max_div_liquid = 0.0_f64;
    for _ in 0..steps {
        let rep = grid.step(dt).expect("steady river step");
        max_cfl = max_cfl.max(rep.courant);
        max_div_liquid = max_div_liquid.max(rep.max_div_liquid);
        ledger.record_step(&grid);
        let p = weights
            .dot_clsvof(&grid, WaterEos::Constant(rho_w), None, 0.0, WaterGravityControl::None)
            .expect("dot_clsvof");
        sample_count += 1;
        let x = p - phi_0;
        let delta = x - welford_mean;
        welford_mean += delta / (sample_count as f64);
        welford_m2 += delta * (x - welford_mean);
    }

    let phase_std_rad = (welford_m2 / (sample_count as f64)).max(0.0).sqrt();
    let z_final = grid.liquid_mass_kg() / (rho_w * a_chan);
    let stage_rise_frac = (z_final - z_0).abs() / z_0;

    SteadyRiverReport {
        steps,
        sim_time_s: (steps as f64) * dt,
        max_cfl,
        phase_std_rad,
        max_div_liquid,
        ledger,
        stage_rise_frac,
        elapsed_s: t_start.elapsed().as_secs_f64(),
    }
}

/// Metrics returned by [`run_river_level_change`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RiverLevelChangeReport {
    /// Number of time steps executed.
    pub steps: usize,
    /// Whether the measured river stage increased monotonically across every step.
    pub is_stage_monotonic: bool,
    /// Initial river stage, metres.
    pub initial_stage_m: f64,
    /// Final river stage, metres.
    pub final_stage_m: f64,
    /// Open-boundary mass ledger after the transient rise.
    pub ledger: OpenBoundaryMassLedger,
    /// Maximum relative tower-phase discrepancy against the rising slab oracle across the run.
    pub max_phase_rel_err: f64,
}

/// Runs the transient river level-change scenario (`WS4b`) under `control`.
#[must_use]
pub fn run_river_level_change(control: WaterScenarioControl) -> RiverLevelChangeReport {
    let h = 0.25_f64;
    let dims = FluidDims::new(10, 1, 8, h, Vec3::ZERO).expect("valid river-rise dims");
    let l_x = (dims.nx as f64) * h;
    let l_y = (dims.ny as f64) * h;
    let a_chan = l_x * l_y;
    let rho_w = 1000.0_f64;
    let z_0 = 0.75_f64;
    let u_in = 0.40_f64;
    let u_out = 0.20_f64;

    let flow_bcs = DomainFlowBcs {
        x_min: FaceFlowBc::Inflow { velocity_m_s: u_in, surface_z_m: z_0 },
        x_max: FaceFlowBc::OutflowMatchedVelocity { velocity_m_s: u_out },
        ..DomainFlowBcs::sealed()
    };
    let params = FreeSurfaceParams {
        rho_water: rho_w,
        nu: 0.0,
        gravity: LOCAL_GRAVITY,
        z_ref: z_0,
        no_slip: false,
        wall_slip: DomainWallSlip::slab_y_free_slip(),
        flow_bcs,
        ..FreeSurfaceParams::default()
    };

    let mut grid = ClsvofGrid::new(dims, SolidMask::sealed_box(dims), params).expect("valid grid");
    grid.set_flat_surface(z_0).expect("valid surface");
    for k in 0..3 {
        for j in 0..dims.ny {
            for i in 0..=dims.nx {
                grid.u[dims.u_idx(i, j, k)] = u_out;
            }
        }
    }

    let tower = Vec3::new(0.5 * l_x, -2.5, 0.0);
    let instrument = Instrument::aion10();
    let reader = Reader::new(instrument);
    let readout = Time::from(2.0);
    let weights = WaterResponseWeights::new(
        dims,
        FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).expect("valid spec"),
    )
    .expect("valid weights");

    let wg_ctrl = if control == WaterScenarioControl::BoussinesqOnlyControl {
        WaterGravityControl::BoussinesqOnlyControl
    } else {
        WaterGravityControl::None
    };

    let mut ledger = OpenBoundaryMassLedger::new(grid.ledger);
    let steps = 50usize;
    let dt = 0.05_f64;
    let mut prev_stage = grid.liquid_mass_kg() / (rho_w * a_chan);
    let initial_stage_m = prev_stage;
    let mut is_stage_monotonic = true;
    let mut max_phase_rel_err = 0.0_f64;

    for _ in 0..steps {
        let _ = grid.step(dt).expect("river level step");
        ledger.record_step(&grid);
        let stage = grid.liquid_mass_kg() / (rho_w * a_chan);
        if stage <= prev_stage {
            is_stage_monotonic = false;
        }
        prev_stage = stage;

        let phi_grid =
            weights.dot_clsvof(&grid, WaterEos::Constant(rho_w), None, 0.0, wg_ctrl).expect("dot_clsvof");
        let slab = FiniteWaterSlabSource { min: Vec3::ZERO, max: Vec3::new(l_x, l_y, stage), density: rho_w };
        let phi_slab = reader.phase(tower, &slab, readout);
        max_phase_rel_err = max_phase_rel_err.max(rel_err(phi_grid, phi_slab));
    }

    RiverLevelChangeReport {
        steps,
        is_stage_monotonic,
        initial_stage_m,
        final_stage_m: prev_stage,
        ledger,
        max_phase_rel_err,
    }
}

/// Continuity-thinning ballistic waterfall sheet stand-in (`TASK-S10-04`).
///
/// Models a steady free-falling water sheet of width `W` (along `y`), initial thickness `d_0`
/// (along `x`), and downward crest speed `v_0` falling height `H` under gravity `g`:
/// `Q = W * d_0 * v_0`, `v(z) = sqrt(v_0^2 + 2 g (z_top - z))`, `d(z) = d_0 * v_0 / v(z)`,
/// `M_sheet = (rho_w * Q / g) * (sqrt(v_0^2 + 2 g H) - v_0)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterfallStandIn {
    /// Top crest centre `(x_c, y_c, z_top)` in world metres.
    pub crest_centre: Vec3,
    /// Sheet lateral width `W` along `y`, metres (`> 0`).
    pub width_m: f64,
    /// Initial sheet thickness `d_0` along `x` at `z = z_top`, metres (`> 0`).
    pub initial_thickness_m: f64,
    /// Initial downward velocity `v_0` at `z = z_top`, m/s (`> 0`).
    pub initial_speed_m_s: f64,
    /// Vertical fall height `H`, metres (`> 0`).
    pub fall_height_m: f64,
    /// Liquid density `rho_w`, `kg/m^3` (`> 0`).
    pub rho_water_kg_m3: f64,
    /// Gravitational acceleration magnitude `g`, `m/s^2` (`> 0`).
    pub gravity_m_s2: f64,
}

impl WaterfallStandIn {
    /// Validates waterfall sheet geometry and physical parameters.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if any parameter is non-finite or non-positive.
    pub fn validate(&self) -> Result<(), FluidError> {
        if !self.crest_centre.x.is_finite()
            || !self.crest_centre.y.is_finite()
            || !self.crest_centre.z.is_finite()
        {
            return Err(FluidError::InvalidParams("crest_centre must be finite".into()));
        }
        for (name, v) in [
            ("width_m", self.width_m),
            ("initial_thickness_m", self.initial_thickness_m),
            ("initial_speed_m_s", self.initial_speed_m_s),
            ("fall_height_m", self.fall_height_m),
            ("rho_water_kg_m3", self.rho_water_kg_m3),
            ("gravity_m_s2", self.gravity_m_s2),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(FluidError::InvalidParams(format!("{name} must be finite and > 0, got {v}")));
            }
        }
        Ok(())
    }

    /// Volumetric discharge `Q = W * d_0 * v_0`, `m^3/s`.
    #[must_use]
    #[inline]
    pub fn discharge_m3_s(&self) -> f64 {
        self.width_m * self.initial_thickness_m * self.initial_speed_m_s
    }

    /// Ballistic speed `v(z) = sqrt(v_0^2 + 2 g (z_top - z))`, `m/s`.
    #[must_use]
    #[inline]
    pub fn speed_at_z(&self, z_m: f64) -> f64 {
        let drop_m = (self.crest_centre.z - z_m).max(0.0);
        (self.initial_speed_m_s * self.initial_speed_m_s + 2.0 * self.gravity_m_s2 * drop_m).sqrt()
    }

    /// Sheet thickness `d(z)` at elevation `z_m` (`d_0 * v_0 / v(z)` in production, or constant
    /// `d_0` under [`WaterScenarioControl::ConstantThicknessSheetControl`]).
    #[must_use]
    #[inline]
    pub fn thickness_at_z(&self, z_m: f64, control: WaterScenarioControl) -> f64 {
        if control == WaterScenarioControl::ConstantThicknessSheetControl {
            self.initial_thickness_m
        } else {
            self.initial_thickness_m * self.initial_speed_m_s / self.speed_at_z(z_m)
        }
    }

    /// Analytical mass flow rate `rho_w * W * d(z) * v(z)` at elevation `z_m`, `kg/s`.
    #[must_use]
    #[inline]
    pub fn mass_flux_at_z_kg_s(&self, z_m: f64, control: WaterScenarioControl) -> f64 {
        self.rho_water_kg_m3 * self.width_m * self.thickness_at_z(z_m, control) * self.speed_at_z(z_m)
    }

    /// Exact closed-form total water mass of the falling sheet, kg.
    #[must_use]
    pub fn analytic_mass_kg(&self, control: WaterScenarioControl) -> f64 {
        if control == WaterScenarioControl::ConstantThicknessSheetControl {
            self.rho_water_kg_m3 * self.width_m * self.initial_thickness_m * self.fall_height_m
        } else {
            let v_bot = self.speed_at_z(self.crest_centre.z - self.fall_height_m);
            (self.rho_water_kg_m3 * self.discharge_m3_s() / self.gravity_m_s2)
                * (v_bot - self.initial_speed_m_s)
        }
    }

    /// Evaluates the 1D composite Gauss–Legendre (`GL16`) line integral of the waterfall sheet's
    /// interferometer phase (`rad`) at `tower`.
    #[must_use]
    pub fn analytic_phase_rad(
        &self,
        tower: Vec3,
        instrument: Instrument,
        channel: Channel,
        segments: usize,
        control: WaterScenarioControl,
    ) -> f64 {
        if control == WaterScenarioControl::BoussinesqOnlyControl {
            return 0.0;
        }
        let n_seg = segments.max(1);
        let z_bot = self.crest_centre.z - self.fall_height_m;
        let dz = self.fall_height_m / (n_seg as f64);
        let heights = [0.0_f64, instrument.ifo_separation];
        let mut nodes = Vec::new();
        Reader::new(instrument).visit(0, &[], &mut |n| {
            nodes.push((n.weight, n.lower, n.upper));
        });

        let mut lower_sum = 0.0_f64;
        let mut upper_sum = 0.0_f64;

        for seg in 0..n_seg {
            let za = z_bot + (seg as f64) * dz;
            let zb = za + dz;
            let mid = 0.5 * (za + zb);
            let half = 0.5 * dz;
            for (&xi, &wi) in GL16_NODES.iter().zip(GL16_WEIGHTS.iter()) {
                let zq = mid + half * xi;
                let linear_mass_kg_m = self.rho_water_kg_m3 * self.width_m * self.thickness_at_z(zq, control);
                let dm = linear_mass_kg_m * half * wi;
                let at =
                    Vec3::new(self.crest_centre.x - tower.x, self.crest_centre.y - tower.y, zq - tower.z);
                let across = at.x * at.x + at.y * at.y;
                for &(w_node, n_lo, n_hi) in &nodes {
                    for (slot, &h_ifo) in heights.iter().enumerate() {
                        let below = h_ifo + n_lo - at.z;
                        let above = h_ifo + n_hi - at.z;
                        let rb = (across + below * below).sqrt();
                        let ra = (across + above * above).sqrt();
                        let diff = -(1.0 / ra - 1.0 / rb);
                        if slot == 0 {
                            lower_sum += dm * w_node * diff;
                        } else {
                            upper_sum += dm * w_node * diff;
                        }
                    }
                }
            }
        }

        let scale = instrument.phase_scale();
        Reading { lower: scale * lower_sum, upper: scale * upper_sum }.channel(channel, instrument.sign)
    }

    /// Populates `grid.fill` with the exact cell-averaged volume fractions of the falling sheet
    /// (`[0, 1]`), updates `phi_ls`, and resets [`MassLedger`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidParams`] if sheet parameters are invalid.
    pub fn populate_clsvof_grid(
        &self,
        grid: &mut ClsvofGrid,
        control: WaterScenarioControl,
    ) -> Result<(), FluidError> {
        self.validate()?;
        let (nx, ny, nz) = (grid.dims.nx, grid.dims.ny, grid.dims.nz);
        let h = grid.dims.h;
        let y_min_s = self.crest_centre.y - 0.5 * self.width_m;
        let y_max_s = self.crest_centre.y + 0.5 * self.width_m;
        let z_bot = self.crest_centre.z - self.fall_height_m;
        let z_top = self.crest_centre.z;

        let mut fill = vec![0.0_f64; grid.dims.cell_count()];
        for k in 0..nz {
            let z_lo = grid.dims.origin.z + (k as f64) * h;
            let z_hi = z_lo + h;
            let za = z_lo.max(z_bot);
            let zb = z_hi.min(z_top);
            if zb <= za {
                continue;
            }
            let fz = (zb - za) / h;
            let z_mid = 0.5 * (za + zb);
            let z_half = 0.5 * (zb - za);
            for j in 0..ny {
                let y_lo = grid.dims.origin.y + (j as f64) * h;
                let y_hi = y_lo + h;
                let fy = ((y_hi.min(y_max_s) - y_lo.max(y_min_s)) / h).clamp(0.0, 1.0);
                if fy <= 0.0 {
                    continue;
                }
                for i in 0..nx {
                    let x_lo = grid.dims.origin.x + (i as f64) * h;
                    let x_hi = x_lo + h;
                    let mut fx_avg = 0.0_f64;
                    for (&xi, &wi) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
                        let zq = z_mid + z_half * xi;
                        let half_d = 0.5 * self.thickness_at_z(zq, control);
                        let xa = self.crest_centre.x - half_d;
                        let xb = self.crest_centre.x + half_d;
                        let fx = ((x_hi.min(xb) - x_lo.max(xa)) / h).clamp(0.0, 1.0);
                        fx_avg += 0.5 * wi * fx;
                    }
                    fill[grid.dims.cell_idx(i, j, k)] = (fx_avg * fy * fz).clamp(0.0, 1.0);
                }
            }
        }
        grid.params.rho_water = self.rho_water_kg_m3;
        grid.params.gravity = self.gravity_m_s2;
        grid.set_fill(&fill)
    }
}

/// Metrics returned by [`run_waterfall_stand_in`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterfallReport {
    /// Analytical integral of sheet mass `sum GL16`, kg.
    pub analytic_mass_kg: f64,
    /// Exact closed-form nominal sheet mass `M_sheet`, kg.
    pub expected_mass_kg: f64,
    /// Relative discrepancy between numerical integral and nominal closed-form `M_sheet`.
    pub analytic_mass_rel_err: f64,
    /// Relative discrepancy between `ClsvofGrid::liquid_mass_kg` and nominal `M_sheet`.
    pub grid_mass_rel_err: f64,
    /// Open-boundary flux balance discrepancy `|flux(z_top) - flux(z_bot)| / flux(z_top)`.
    pub flux_balance_rel_err: f64,
    /// Worst linearity error across the `Q`-sweep (`analytic`).
    pub q_sweep_analytic_lin_err: f64,
    /// Worst linearity error across the `Q`-sweep (`grid`).
    pub q_sweep_grid_lin_err: f64,
    /// Worst error across the `H`-sweep (`analytic` 1D GL16 vs doubled-segment reference).
    pub h_sweep_analytic_rel_err: f64,
    /// Worst error across the `H`-sweep (`WaterResponseWeights::dot_clsvof` vs 1D GL16 integral).
    pub h_sweep_grid_rel_err: f64,
    /// Relative phase discrepancy vs nominal production 1D GL16 integral (for control checks).
    pub phase_vs_nominal_rel_err: f64,
}

/// Runs the continuity-thinning ballistic waterfall stand-in scenario (`WS5`) under `control`.
#[must_use]
pub fn run_waterfall_stand_in(control: WaterScenarioControl) -> WaterfallReport {
    let rho_w = 1000.0_f64;
    let crest = Vec3::new(0.50, 0.50, 1.50);
    let base_sheet = WaterfallStandIn {
        crest_centre: crest,
        width_m: 0.30,
        initial_thickness_m: 0.15,
        initial_speed_m_s: 1.0,
        fall_height_m: 1.20,
        rho_water_kg_m3: rho_w,
        gravity_m_s2: LOCAL_GRAVITY,
    };

    // Nominal closed-form reference M_sheet.
    let expected_mass_kg = base_sheet.analytic_mass_kg(WaterScenarioControl::None);

    // 1D composite Gauss-Legendre mass integral under `control` vs nominal `M_sheet`.
    let z_bot = crest.z - base_sheet.fall_height_m;
    let n_mass_seg = 16usize;
    let seg_dz = base_sheet.fall_height_m / (n_mass_seg as f64);
    let mut analytic_mass_kg = 0.0_f64;
    for seg in 0..n_mass_seg {
        let za = z_bot + (seg as f64) * seg_dz;
        let z_mid = za + 0.5 * seg_dz;
        let z_half = 0.5 * seg_dz;
        for (&xi, &wi) in GL16_NODES.iter().zip(GL16_WEIGHTS.iter()) {
            let zq = z_mid + z_half * xi;
            analytic_mass_kg +=
                rho_w * base_sheet.width_m * base_sheet.thickness_at_z(zq, control) * z_half * wi;
        }
    }
    let analytic_mass_rel_err = rel_err(analytic_mass_kg, expected_mass_kg);

    // Open flux balance: top crest vs bottom exit.
    let flux_top = base_sheet.mass_flux_at_z_kg_s(crest.z, control);
    let flux_bot = base_sheet.mass_flux_at_z_kg_s(z_bot, control);
    let flux_balance_rel_err = rel_err(flux_bot, flux_top);

    // Grid discretisation + WaterResponseWeights readout.
    let h = 0.05_f64;
    let dims = FluidDims::new(16, 12, 26, h, Vec3::new(0.10, 0.20, 0.25)).expect("valid waterfall dims");
    let mut grid = ClsvofGrid::new(
        dims,
        SolidMask::sealed_box(dims),
        FreeSurfaceParams { rho_water: rho_w, ..FreeSurfaceParams::default() },
    )
    .expect("valid grid");
    base_sheet.populate_clsvof_grid(&mut grid, control).expect("populate sheet");
    let grid_mass_rel_err = rel_err(grid.liquid_mass_kg(), expected_mass_kg);

    let tower = Vec3::new(2.50, 0.50, 0.0);
    let instrument = Instrument::aion10();
    let weights = WaterResponseWeights::new(
        dims,
        FluidResponseSpec::new(0, tower, instrument, Channel::Gradiometer).expect("valid spec"),
    )
    .expect("valid weights");

    let wg_ctrl = if control == WaterScenarioControl::BoussinesqOnlyControl {
        WaterGravityControl::BoussinesqOnlyControl
    } else {
        WaterGravityControl::None
    };

    let nom_phase =
        base_sheet.analytic_phase_rad(tower, instrument, Channel::Gradiometer, 4, WaterScenarioControl::None);
    let grid_phase =
        weights.dot_clsvof(&grid, WaterEos::Constant(rho_w), None, 0.0, wg_ctrl).expect("dot_clsvof");
    let phase_vs_nominal_rel_err = rel_err(grid_phase, nom_phase);

    // Q-sweep by varying sheet width W in {0.15, 0.30, 0.45} m (aligned to 0.05 m grid cells).
    let ref_q = base_sheet.discharge_m3_s();
    let ref_analytic_p_over_q =
        base_sheet.analytic_phase_rad(tower, instrument, Channel::Gradiometer, 4, control) / ref_q;
    let ref_grid_p_over_q = grid_phase / ref_q;

    let mut q_sweep_analytic_lin_err = 0.0_f64;
    let mut q_sweep_grid_lin_err = 0.0_f64;
    for &w_m in &[0.15_f64, 0.30_f64, 0.45_f64] {
        let mut s = base_sheet;
        s.width_m = w_m;
        let q = s.discharge_m3_s();
        let pa = s.analytic_phase_rad(tower, instrument, Channel::Gradiometer, 4, control);
        q_sweep_analytic_lin_err = q_sweep_analytic_lin_err.max(rel_err(pa / q, ref_analytic_p_over_q));
        s.populate_clsvof_grid(&mut grid, control).expect("populate q sweep");
        let pg =
            weights.dot_clsvof(&grid, WaterEos::Constant(rho_w), None, 0.0, wg_ctrl).expect("dot_clsvof");
        q_sweep_grid_lin_err = q_sweep_grid_lin_err.max(rel_err(pg / q, ref_grid_p_over_q));
    }

    // H-sweep in {0.40, 0.80, 1.20} m against 1D GL16 line integral.
    let mut h_sweep_analytic_rel_err = 0.0_f64;
    let mut h_sweep_grid_rel_err = 0.0_f64;
    for &fall_h in &[0.40_f64, 0.80_f64, 1.20_f64] {
        let mut s = base_sheet;
        s.fall_height_m = fall_h;
        let pa_4 = s.analytic_phase_rad(tower, instrument, Channel::Gradiometer, 4, control);
        let pa_8 = s.analytic_phase_rad(tower, instrument, Channel::Gradiometer, 8, control);
        h_sweep_analytic_rel_err = h_sweep_analytic_rel_err.max(rel_err(pa_4, pa_8));
        s.populate_clsvof_grid(&mut grid, control).expect("populate h sweep");
        let pg =
            weights.dot_clsvof(&grid, WaterEos::Constant(rho_w), None, 0.0, wg_ctrl).expect("dot_clsvof");
        h_sweep_grid_rel_err = h_sweep_grid_rel_err.max(rel_err(pg, pa_8));
    }

    WaterfallReport {
        analytic_mass_kg,
        expected_mass_kg,
        analytic_mass_rel_err,
        grid_mass_rel_err,
        flux_balance_rel_err,
        q_sweep_analytic_lin_err,
        q_sweep_grid_lin_err,
        h_sweep_analytic_rel_err,
        h_sweep_grid_rel_err,
        phase_vs_nominal_rel_err,
    }
}
