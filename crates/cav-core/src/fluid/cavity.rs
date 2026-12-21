//! Differentially heated square cavity benchmark (`TASK-S8-04`, `docs/research/fluids.md` §§10–12).
//!
//! Configures a 2D vertical-plane slab `(nx, 1, nz)` in [`FluidGridF64`] with:
//! - Isothermal hot (`-x`) and cold (`+x`) Dirichlet walls, adiabatic top/bottom/front/back
//!   walls (`d(theta)/dn = 0`),
//! - No-slip velocity on `-x/+x/-z/+z` and free-slip on the slab `-y/+y` faces,
//! - Second-order conservative central advection (`AdvectionScheme::Central`), explicit diffusion,
//!   Boussinesq buoyancy, and `SspRk2` (Heun) or `SspRk3` time integration.
//!
//! Validates Nusselt number `Nu_mean` and mid-plane velocity maxima `u_max`, `w_max` against:
//! - de Vahl Davis (1983), Table V, *Int. J. Numer. Meth. Fluids* 3(3), 249–264.
//! - Hortmann, Perić & Scheuerer (1990), Table IV, *Int. J. Numer. Meth. Fluids* 11(2), 189–207.

use super::{
    AdvectionScheme, DomainThermalBoundaries, DomainWallSlip, FluidDims, FluidError, FluidGridF64,
    FluidParams, PressureSolver, SolidMask, TimeIntegrator, nan_max,
};
use crate::Vec3;

/// Published benchmark reference values for the 2D differentially heated square cavity at `Pr = 0.71`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavityReference {
    /// Rayleigh number `Ra = g * beta * delta_theta * L^3 / (nu * kappa)`.
    pub ra: f64,
    /// Prandtl number `Pr = nu / kappa`.
    pub pr: f64,
    /// Reference mean Nusselt number `Nu`.
    pub nu: f64,
    /// Reference maximum horizontal velocity on the vertical mid-plane `x = L/2` (units of `kappa / L`).
    pub u_max: f64,
    /// Reference maximum vertical velocity on the horizontal mid-plane `z = L/2` (units of `kappa / L`).
    pub w_max: f64,
    /// Primary literature source citation.
    pub source: &'static str,
}

/// de Vahl Davis (1983), Table V (p. 256): benchmark solutions at `Pr = 0.71` for `Ra = 10^3..10^6`
/// (author's accuracy estimates in Table VII, p. 261: 0.1%, 0.2%, 0.3%, and 1% respectively).
pub const DE_VAHL_DAVIS_1983: [CavityReference; 4] = [
    CavityReference {
        ra: 1e3,
        pr: 0.71,
        nu: 1.118,
        u_max: 3.649,
        w_max: 3.697,
        source: "de Vahl Davis (1983), Table V, p. 256",
    },
    CavityReference {
        ra: 1e4,
        pr: 0.71,
        nu: 2.243,
        u_max: 16.178,
        w_max: 19.617,
        source: "de Vahl Davis (1983), Table V, p. 256",
    },
    CavityReference {
        ra: 1e5,
        pr: 0.71,
        nu: 4.519,
        u_max: 34.73,
        w_max: 68.59,
        source: "de Vahl Davis (1983), Table V, p. 256",
    },
    CavityReference {
        ra: 1e6,
        pr: 0.71,
        nu: 8.800,
        u_max: 64.63,
        w_max: 219.36,
        source: "de Vahl Davis (1983), Table V, p. 256",
    },
];

/// Hortmann, Perić & Scheuerer (1990), Table IV (p. 202): grid-independent multigrid finite-volume
/// solutions up to `640 x 640` at `Pr = 0.71` for `Ra = 10^4..10^6` (accuracy stated as 0.01%).
pub const HORTMANN_1990: [CavityReference; 3] = [
    CavityReference {
        ra: 1e4,
        pr: 0.71,
        nu: 2.24475,
        u_max: 16.1802,
        w_max: 19.6295,
        source: "Hortmann, Perić & Scheuerer (1990), Table IV, p. 202",
    },
    CavityReference {
        ra: 1e5,
        pr: 0.71,
        nu: 4.52164,
        u_max: 34.7399,
        w_max: 68.6396,
        source: "Hortmann, Perić & Scheuerer (1990), Table IV, p. 202",
    },
    CavityReference {
        ra: 1e6,
        pr: 0.71,
        nu: 8.82513,
        u_max: 64.8367,
        w_max: 220.461,
        source: "Hortmann, Perić & Scheuerer (1990), Table IV, p. 202",
    },
];

/// Looks up the de Vahl Davis (1983) Table V reference entry matching `ra` (within 0.1% relative).
#[must_use]
pub fn de_vahl_davis_ref(ra: f64) -> Option<CavityReference> {
    DE_VAHL_DAVIS_1983.into_iter().find(|r| (r.ra - ra).abs() <= 1e-3 * r.ra)
}

/// Looks up the Hortmann et al. (1990) Table IV reference entry matching `ra` (within 0.1% relative).
#[must_use]
pub fn hortmann_ref(ra: f64) -> Option<CavityReference> {
    HORTMANN_1990.into_iter().find(|r| (r.ra - ra).abs() <= 1e-3 * r.ra)
}

/// Configuration for a differentially heated square cavity run on a 2D `(nx, 1, nz)` slab.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatedCavityConfig {
    /// Target Rayleigh number `Ra`.
    pub ra: f64,
    /// Prandtl number `Pr = nu / kappa` (standard air value: `0.71`).
    pub pr: f64,
    /// Number of cells along `x` (hot to cold axis).
    pub nx: usize,
    /// Number of cells along `z` (vertical axis).
    pub nz: usize,
    /// Cavity side length `L`, metres (default `1.0`).
    pub length: f64,
    /// Hot `-x` wall temperature anomaly `theta_hot`, K (default `+0.5`).
    pub theta_hot: f64,
    /// Cold `+x` wall temperature anomaly `theta_cold`, K (default `-0.5`).
    pub theta_cold: f64,
    /// Directional advective Courant target per step (`< 0.5`).
    pub cfl_target: f64,
    /// Steady-state stopping threshold on dimensionless `max |d(theta)/dt| * L^2 / (kappa * delta_theta)`.
    pub steady_tol: f64,
    /// Minimum dimensionless diffusion time `t * kappa / L^2` before early steady-state exit.
    pub min_time: f64,
    /// Maximum dimensionless diffusion time `t * kappa / L^2`.
    pub max_time: f64,
    /// Safety cap on total time steps.
    pub max_steps: usize,
    /// Time integrator (`SspRk2` default; `SspRk3` and `ForwardEuler` also supported).
    pub time_integrator: TimeIntegrator,
    /// Scalar and momentum advection scheme (`Central` default, matching `cavity.py`).
    pub advect_scheme: AdvectionScheme,
    /// MGPCG L-infinity residual tolerance on `A p - rhs`.
    pub pressure_tol: f64,
    /// Seed the initial temperature field with the pure-conduction linear profile (`true` default).
    pub init_conduction_profile: bool,
    /// Buoyancy expansion scale factor (`1.0` nominal, `0.0` pure conduction control, `-1.0` reversed
    /// buoyancy control).
    pub beta_scale: f64,
}

impl HeatedCavityConfig {
    /// Standard square cavity configuration (`nx = nz = n`, `Pr = 0.71`, `L = 1.0`,
    /// `theta_hot = +0.5`, `theta_cold = -0.5`, `SspRk2`, `Central`).
    #[must_use]
    pub fn square(ra: f64, n: usize) -> Self {
        Self {
            ra,
            pr: 0.71,
            nx: n,
            nz: n,
            length: 1.0,
            theta_hot: 0.5,
            theta_cold: -0.5,
            cfl_target: 0.4,
            steady_tol: 1e-5,
            min_time: 0.05,
            max_time: 3.0,
            max_steps: 200_000,
            time_integrator: TimeIntegrator::SspRk2,
            advect_scheme: AdvectionScheme::Central,
            pressure_tol: 1e-11,
            init_conduction_profile: true,
            beta_scale: 1.0,
        }
    }
}

/// Measured steady-state diagnostics for a differentially heated cavity simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatedCavityMetrics {
    /// Wall-averaged Nusselt number on the hot `-x` wall (second-order one-sided derivative).
    pub nu_hot: f64,
    /// Wall-averaged Nusselt number on the cold `+x` wall (second-order one-sided derivative).
    pub nu_cold: f64,
    /// Mean Nusselt number `0.5 * (nu_hot + nu_cold)`.
    pub nu_mean: f64,
    /// Dimensionless total heat flux across the vertical mid-plane `x = L/2` (for even `nx`).
    pub nu_midplane: f64,
    /// Relative hot-vs-cold thermal energy balance error `|nu_hot - nu_cold| / |nu_mean|`.
    pub energy_balance_rel: f64,
    /// Dimensionless maximum horizontal speed `max |u(x=L/2, z)| * L / kappa`.
    pub u_max: f64,
    /// Dimensionless vertical coordinate `z / L` where `u_max` occurs.
    pub z_at_u_max: f64,
    /// Dimensionless maximum vertical speed `max |w(x, z=L/2)| * L / kappa`.
    pub w_max: f64,
    /// Dimensionless horizontal coordinate `x / L` where `w_max` occurs.
    pub x_at_w_max: f64,
    /// Dimensionless final steady-state residual `max |d(theta)/dt| * L^2 / (kappa * delta_theta)`.
    pub steady_residual: f64,
    /// Maximum antisymmetry deviation `max |theta(i, 0, k) + theta(nx-1-i, 0, nz-1-k) - (theta_hot + theta_cold)| / delta_theta`.
    pub antisymmetry_error: f64,
    /// Maximum discrete velocity divergence `max |div u|`.
    pub max_div: f64,
    /// Total time steps executed.
    pub steps: usize,
    /// Final dimensionless diffusion time `t * kappa / L^2`.
    pub final_time: f64,
}

/// Constructs a `(nx, 1, nz)` [`FluidGridF64`] configured for [`HeatedCavityConfig`].
///
/// # Errors
/// Returns [`FluidError`] if `config` dimensions, `nx != nz`, Rayleigh/Prandtl numbers, or
/// temperature differences are invalid.
pub fn build_heated_cavity_grid(config: &HeatedCavityConfig) -> Result<FluidGridF64, FluidError> {
    if config.nx < 2 || config.nz < 2 || config.nx != config.nz {
        return Err(FluidError::InvalidDims(format!(
            "square heated cavity requires nx == nz >= 2, got {} x {}",
            config.nx, config.nz
        )));
    }
    if !config.length.is_finite() || config.length <= 0.0 {
        return Err(FluidError::InvalidDims(format!(
            "cavity length must be positive and finite, got {}",
            config.length
        )));
    }
    if !config.ra.is_finite()
        || config.ra < 0.0
        || !config.pr.is_finite()
        || config.pr <= 0.0
        || !config.beta_scale.is_finite()
    {
        return Err(FluidError::InvalidParams("invalid Rayleigh, Prandtl, or beta_scale".into()));
    }
    let delta_theta = config.theta_hot - config.theta_cold;
    if !delta_theta.is_finite() || delta_theta <= 0.0 {
        return Err(FluidError::InvalidParams(format!(
            "theta_hot - theta_cold must be positive and finite, got {delta_theta}"
        )));
    }

    let h = config.length / config.nx as f64;
    let dims = FluidDims::new(config.nx, 1, config.nz, h, Vec3::ZERO)?;
    let mask = SolidMask::sealed_box(dims);

    // Non-dimensional scaling with thermal diffusivity kappa = 1.0 (or scaled by length^2):
    // Ra = g * beta * delta_theta * L^3 / (nu * kappa), Pr = nu / kappa.
    let kappa = 1.0;
    let nu = config.pr * kappa;
    let gravity = 1.0;
    let beta = config.beta_scale * config.ra * nu * kappa
        / (gravity * delta_theta * config.length * config.length * config.length);

    let params = FluidParams {
        nu,
        kappa,
        gravity,
        beta,
        rho0: 1.0,
        helmholtz_lambda: 0.0,
        advect_scheme: config.advect_scheme,
        pressure_solver: PressureSolver::Mgpcg {
            max_iters: 64,
            tol: config.pressure_tol,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
        },
        no_slip: true,
        thermal_bc: DomainThermalBoundaries::differentially_heated_x(config.theta_hot, config.theta_cold),
        wall_slip: DomainWallSlip::slab_y_free_slip(),
        time_integrator: config.time_integrator,
        non_conservative_scalar_control: false,
    };

    let mut grid = FluidGridF64::new(dims, params, mask)?;
    if config.init_conduction_profile {
        for k in 0..dims.nz {
            for i in 0..dims.nx {
                let x_norm = (i as f64 + 0.5) / dims.nx as f64;
                grid.theta[dims.cell_idx(i, 0, k)] = config.theta_hot - delta_theta * x_norm;
            }
        }
    }
    Ok(grid)
}

/// Computes [`HeatedCavityMetrics`] on an existing 2D vertical-plane cavity slab
/// (`grid.dims.ny == 1`, sampling mid-plane velocities and antisymmetry on `j = 0`).
#[must_use]
pub fn measure_heated_cavity(
    grid: &FluidGridF64,
    config: &HeatedCavityConfig,
    steady_residual: f64,
    steps: usize,
    final_time: f64,
) -> HeatedCavityMetrics {
    let dims = grid.dims;
    let h = dims.h;
    let length = config.length;
    let delta_theta = config.theta_hot - config.theta_cold;
    let kappa = grid.params.kappa;
    let scale_grad = length / delta_theta;
    let scale_vel = length / kappa;

    let mut hot_sum = 0.0;
    let mut cold_sum = 0.0;
    let mut count = 0usize;
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            let t0 = grid.theta[dims.cell_idx(0, j, k)];
            let t1 = grid.theta[dims.cell_idx(1, j, k)];
            let tn1 = grid.theta[dims.cell_idx(dims.nx - 1, j, k)];
            let tn2 = grid.theta[dims.cell_idx(dims.nx - 2, j, k)];
            hot_sum += (8.0 * config.theta_hot - 9.0 * t0 + t1) / (3.0 * h);
            cold_sum += (-8.0 * config.theta_cold + 9.0 * tn1 - tn2) / (3.0 * h);
            count += 1;
        }
    }
    let nu_hot = (hot_sum / count as f64) * scale_grad;
    let nu_cold = (cold_sum / count as f64) * scale_grad;
    let nu_mean = 0.5 * (nu_hot + nu_cold);
    let energy_balance_rel = (nu_hot - nu_cold).abs() / nu_mean.abs().max(1e-30);

    // Mid-plane heat flux at x = L/2 (for even nx, face i = nx / 2; for odd nx, average of middle two).
    let mut mid_sum = 0.0;
    let i_mid = dims.nx / 2;
    for k in 0..dims.nz {
        for j in 0..dims.ny {
            if dims.nx.is_multiple_of(2) {
                let u_face = grid.u[dims.u_idx(i_mid, j, k)];
                let t_l = grid.theta[dims.cell_idx(i_mid - 1, j, k)];
                let t_r = grid.theta[dims.cell_idx(i_mid, j, k)];
                let q = u_face * 0.5 * (t_l + t_r) - kappa * (t_r - t_l) / h;
                mid_sum += q;
            } else {
                let u_c = 0.5 * (grid.u[dims.u_idx(i_mid, j, k)] + grid.u[dims.u_idx(i_mid + 1, j, k)]);
                let t_c = grid.theta[dims.cell_idx(i_mid, j, k)];
                let dtdx = (grid.theta[dims.cell_idx(i_mid + 1, j, k)]
                    - grid.theta[dims.cell_idx(i_mid - 1, j, k)])
                    / (2.0 * h);
                mid_sum += u_c * t_c - kappa * dtdx;
            }
        }
    }
    let nu_midplane = (mid_sum / count as f64) * length / (kappa * delta_theta);

    // Horizontal velocity max on vertical mid-plane x = L/2.
    let mut u_max = 0.0_f64;
    let mut z_at_u_max = 0.0_f64;
    for k in 0..dims.nz {
        let u_val = if dims.nx.is_multiple_of(2) {
            grid.u[dims.u_idx(i_mid, 0, k)]
        } else {
            0.5 * (grid.u[dims.u_idx(i_mid, 0, k)] + grid.u[dims.u_idx(i_mid + 1, 0, k)])
        };
        let mag = u_val.abs() * scale_vel;
        if mag.is_nan() {
            u_max = f64::NAN;
            z_at_u_max = f64::NAN;
        } else if mag > u_max {
            u_max = mag;
            z_at_u_max = (k as f64 + 0.5) / dims.nz as f64;
        }
    }

    // Vertical velocity max on horizontal mid-plane z = L/2.
    let k_mid = dims.nz / 2;
    let mut w_max = 0.0_f64;
    let mut x_at_w_max = 0.0_f64;
    for i in 0..dims.nx {
        let w_val = if dims.nz.is_multiple_of(2) {
            grid.w[dims.w_idx(i, 0, k_mid)]
        } else {
            0.5 * (grid.w[dims.w_idx(i, 0, k_mid)] + grid.w[dims.w_idx(i, 0, k_mid + 1)])
        };
        let mag = w_val.abs() * scale_vel;
        if mag.is_nan() {
            w_max = f64::NAN;
            x_at_w_max = f64::NAN;
        } else if mag > w_max {
            w_max = mag;
            x_at_w_max = (i as f64 + 0.5) / dims.nx as f64;
        }
    }

    // Centro-antisymmetry error of temperature field around (L/2, L/2).
    let t_sum_ref = config.theta_hot + config.theta_cold;
    let mut antisym = 0.0_f64;
    for k in 0..dims.nz {
        for i in 0..dims.nx {
            let ta = grid.theta[dims.cell_idx(i, 0, k)];
            let tb = grid.theta[dims.cell_idx(dims.nx - 1 - i, 0, dims.nz - 1 - k)];
            antisym = nan_max(antisym, (ta + tb - t_sum_ref).abs() / delta_theta);
        }
    }

    let mut max_div = 0.0_f64;
    for &d in &grid.div {
        max_div = nan_max(max_div, d.abs());
    }

    HeatedCavityMetrics {
        nu_hot,
        nu_cold,
        nu_mean,
        nu_midplane,
        energy_balance_rel,
        u_max,
        z_at_u_max,
        w_max,
        x_at_w_max,
        steady_residual,
        antisymmetry_error: antisym,
        max_div,
        steps,
        final_time,
    }
}

/// Runs a differentially heated square cavity simulation to steady state or `config.max_time`.
///
/// # Errors
/// Returns [`FluidError`] if grid construction or any time step fails validation/projection.
pub fn run_heated_cavity(
    config: &HeatedCavityConfig,
) -> Result<(FluidGridF64, HeatedCavityMetrics), FluidError> {
    let mut grid = build_heated_cavity_grid(config)?;
    let delta_theta = config.theta_hot - config.theta_cold;
    let time_scale = grid.params.kappa / (config.length * config.length);
    let max_phys_time = config.max_time / time_scale;

    let mut sim_time = 0.0_f64;
    let mut steps = 0usize;
    let mut resid = 1.0_f64;
    let mut prev_theta = vec![0.0_f64; grid.theta.len()];
    let check_interval = 100usize;

    while sim_time < max_phys_time && steps < config.max_steps {
        let mut dt = grid.recommended_dt(config.cfl_target, max_phys_time - sim_time);
        if dt <= 0.0 || !dt.is_finite() {
            break;
        }
        if sim_time + dt > max_phys_time {
            dt = max_phys_time - sim_time;
        }
        let check_this_step = (steps + 1).is_multiple_of(check_interval);
        if check_this_step {
            prev_theta.copy_from_slice(&grid.theta);
        }

        grid.step(dt)?;
        steps += 1;
        sim_time += dt;

        if check_this_step {
            let mut max_dt_theta = 0.0_f64;
            for (&t_new, &t_old) in grid.theta.iter().zip(prev_theta.iter()) {
                max_dt_theta = nan_max(max_dt_theta, (t_new - t_old).abs() / dt);
            }
            resid = max_dt_theta / (time_scale * delta_theta);
            let dimless_t = sim_time * time_scale;
            if resid < config.steady_tol && dimless_t >= config.min_time {
                break;
            }
        }
    }

    let dimless_t = sim_time * time_scale;
    let metrics = measure_heated_cavity(&grid, config, resid, steps, dimless_t);
    Ok((grid, metrics))
}

/// Three-grid Richardson extrapolation with observed convergence order `p` for constant refinement
/// ratio `2` (`N, 2N, 4N`).
///
/// Returns `Some((observed_order, extrapolated_value))` when the differences are strictly monotonic
/// and non-degenerate, or `None` otherwise.
#[must_use]
pub fn richardson_extrapolate(nu_coarse: f64, nu_mid: f64, nu_fine: f64) -> Option<(f64, f64)> {
    let d1 = nu_coarse - nu_mid;
    let d2 = nu_mid - nu_fine;
    if !d1.is_finite() || !d2.is_finite() || d2.abs() <= 1e-14 {
        return None;
    }
    let ratio = d1 / d2;
    if !ratio.is_finite() || ratio <= 1.0 {
        return None;
    }
    let p = ratio.ln() / std::f64::consts::LN_2;
    let extrap = nu_fine - d2 / (2.0_f64.powf(p) - 1.0);
    Some((p, extrap))
}
