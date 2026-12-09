//! High-precision `f64` validation references and controls for [`super`] (`TASK-S21-28`, `T-ATM1`):
//!
//! 1. [`transmittance_reference_4096`]: `4 096`-step `f64` midpoint integral along a spherical
//!    chord, paired with [`transmittance_flat_slab`] (`1 / sin h` air-mass control).
//! 2. [`BrunetonOrders`]: order-by-order spherical radiative transfer (Bruneton & Neyret 2008
//!    iteration, `5` to `40` scattering orders) on a split-hemisphere Gauss–Legendre zenith grid
//!    with full `(r, μ_s, μ, φ)` spherical coupling and Lambertian ground reflection at every
//!    order, paired with [`lut_sky_irradiance`].
//! 3. [`white_furnace_radiance`]: outgoing sky radiance seen inside an isotropic unit-radiance
//!    enclosure (`L_space = 1`) under the LUT `Ψ_ms = J_1 / (1 − f_ms)` closure, testing energy
//!    conservation (`albedo = 1`, zero absorption returns `1.0` within `1 %`).

use super::{Atmosphere, MultiScatteringLut, TransmittanceLut, altitude_along_ray_f64, ray_top_distance_f64};

/// `4 096`-step `f64` spherical midpoint transmittance integral from `(height_m, mu)` to the top
/// of the atmosphere (`[0.0; 3]` when blocked by the planet surface `ground_radius_m`).
#[must_use]
pub fn transmittance_reference_4096(atm: &Atmosphere, height_m: f64, mu: f64) -> [f64; 3] {
    transmittance_steps_f64(atm, height_m, mu, 4096)
}

/// `n_steps` `f64` spherical midpoint transmittance integral (`[0.0; 3]` if ground-blocked).
#[must_use]
pub fn transmittance_steps_f64(atm: &Atmosphere, height_m: f64, mu: f64, n_steps: usize) -> [f64; 3] {
    let h_atm = atm.thickness_m();
    let hc = height_m.clamp(0.0, h_atm);
    let rho = (hc * (2.0 * atm.ground_radius_m + hc)).max(0.0).sqrt();
    let mu_horiz = -rho / (atm.ground_radius_m + hc);
    if mu < mu_horiz - 1.0e-12 {
        return [0.0; 3];
    }
    let length = ray_top_distance_f64(atm.ground_radius_m, atm.top_radius_m, hc, mu.max(mu_horiz));
    let dt = length / n_steps.max(1) as f64;
    let mut tau = [0.0_f64; 3];
    for s in 0..n_steps.max(1) {
        let t = (s as f64 + 0.5) * dt;
        let h = altitude_along_ray_f64(atm.ground_radius_m, hc, mu, t);
        let ext = atm.extinction_at_m(h);
        tau[0] += ext[0] * dt;
        tau[1] += ext[1] * dt;
        tau[2] += ext[2] * dt;
    }
    tau.map(|v| (-v).exp())
}

/// Paired failing control for `T-ATM1` (`M5`): plane-parallel flat-slab transmittance
/// `exp(−τ_zenith / sin(max(elevation_deg, 0.05°)))` at `1 m` observer height (`~80 %` off in
/// green at `2°` solar elevation).
#[must_use]
pub fn transmittance_flat_slab(atm: &Atmosphere, elevation_deg: f64) -> [f64; 3] {
    let h0 = 1.0;
    let length_zen = ray_top_distance_f64(atm.ground_radius_m, atm.top_radius_m, h0, 1.0);
    let n = 1024_usize;
    let dt = length_zen / n as f64;
    let mut tau_zen = [0.0_f64; 3];
    for s in 0..n {
        let h = h0 + (s as f64 + 0.5) * dt;
        let ext = atm.extinction_at_m(h);
        for c in 0..3 {
            tau_zen[c] += ext[c] * dt;
        }
    }
    let sin_h = elevation_deg.max(0.05).to_radians().sin();
    tau_zen.map(|t| (-t / sin_h).exp())
}

#[inline]
fn phase_rayleigh_f64(cos_theta: f64) -> f64 {
    3.0 * (1.0 + cos_theta * cos_theta) / (16.0 * std::f64::consts::PI)
}

#[inline]
fn phase_cornette_shanks_f64(cos_theta: f64, g: f64) -> f64 {
    let g2 = g * g;
    let base = (1.0 + g2 - 2.0 * g * cos_theta).max(1.0e-12);
    3.0 / (8.0 * std::f64::consts::PI) * ((1.0 - g2) * (1.0 + cos_theta * cos_theta))
        / ((2.0 + g2) * base * base.sqrt())
}

#[inline]
fn ray_ground_distance_f64(ground_r: f64, h0: f64, mu: f64) -> Option<f64> {
    if mu >= 0.0 {
        return None;
    }
    let hc = h0.max(0.0);
    let r = ground_r + hc;
    let rmu = r * mu;
    let dg = hc * (2.0 * ground_r + hc);
    let disc = rmu * rmu - dg;
    if disc < 0.0 { None } else { Some(dg / (-rmu + disc.sqrt()).max(1.0e-12)) }
}

/// 12-point Gauss–Legendre nodes and weights on `[-1, 1]` (exact to degree 23), used on each half
/// `[-1, 0)` and `(0, 1]` so the horizon discontinuity at `μ = 0` is never straddled.
const GL12_NODES: [f64; 12] = [
    -0.981_560_634_246_719_2,
    -0.904_117_256_370_474_9,
    -0.769_902_674_194_304_7,
    -0.587_317_954_286_617_5,
    -0.367_831_498_998_180_2,
    -0.125_233_408_511_468_9,
    0.125_233_408_511_468_9,
    0.367_831_498_998_180_2,
    0.587_317_954_286_617_5,
    0.769_902_674_194_304_7,
    0.904_117_256_370_474_9,
    0.981_560_634_246_719_2,
];

const GL12_WEIGHTS: [f64; 12] = [
    0.047_175_336_386_511_83,
    0.106_939_325_995_318_43,
    0.160_078_328_543_346_22,
    0.203_167_426_723_065_92,
    0.233_492_536_538_354_8,
    0.249_147_045_813_402_8,
    0.249_147_045_813_402_8,
    0.233_492_536_538_354_8,
    0.203_167_426_723_065_92,
    0.160_078_328_543_346_22,
    0.106_939_325_995_318_43,
    0.047_175_336_386_511_83,
];

/// Order-by-order spherical radiative-transfer reference (Bruneton & Neyret 2008 iteration, up to
/// `n_orders` scattering orders, e.g. `40`), storing the ground horizontal sky irradiance
/// `E_k(μ_s)` (`L / E_sun` integrated against `cos θ dΩ`, dimensionless) per scattering order
/// `k = 1..=n_orders` across solar zenith cosines `μ_s ∈ [-0.2, 1.0]`.
#[derive(Clone, Debug)]
pub struct BrunetonOrders {
    mu_s_grid: Vec<f64>,
    /// `orders_irradiance[order - 1][ims]` = horizontal sky irradiance `(R, G, B)` at ground.
    orders_irradiance: Vec<Vec<[f64; 3]>>,
}

impl BrunetonOrders {
    /// Solves spherical radiative transfer order by order from order `1` up to `n_orders` (`>= 1`).
    #[must_use]
    pub fn solve(atm: &Atmosphere, n_orders: usize) -> Self {
        const N_R: usize = 18;
        const N_MUS: usize = 19;
        const N_MU: usize = 24; // 12 downward + 12 upward Gauss-Legendre
        const N_PH: usize = 10;
        const N_S: usize = 20;
        const N_DIR: usize = N_MU * N_PH;

        let n_orders = n_orders.max(1);
        let h_atm = atm.thickness_m();
        let h_grid: Vec<f64> = (0..N_R)
            .map(|ir| {
                let u = ir as f64 / (N_R - 1) as f64;
                (h_atm * u * u).max(0.5)
            })
            .collect();
        let mu_s_grid: Vec<f64> = (0..N_MUS).map(|i| -0.2 + 1.2 * (i as f64 / (N_MUS - 1) as f64)).collect();

        let mut mu_q = [0.0_f64; N_MU];
        let mut w_mu = [0.0_f64; N_MU];
        for i in 0..12 {
            mu_q[i] = 0.5 * (GL12_NODES[i] - 1.0);
            w_mu[i] = 0.5 * GL12_WEIGHTS[i];
            mu_q[12 + i] = 0.5 * (GL12_NODES[i] + 1.0);
            w_mu[12 + i] = 0.5 * GL12_WEIGHTS[i];
        }
        let ph_q: [f64; N_PH] =
            std::array::from_fn(|j| (j as f64 + 0.5) / N_PH as f64 * std::f64::consts::PI);
        let w_ph = std::f64::consts::TAU / N_PH as f64;

        let mut omega = [[0.0_f64; 3]; N_DIR];
        let mut d_omega = [0.0_f64; N_DIR];
        for imu in 0..N_MU {
            let st = (1.0 - mu_q[imu] * mu_q[imu]).max(0.0).sqrt();
            for (iph, &ph) in ph_q.iter().enumerate() {
                let d = imu * N_PH + iph;
                omega[d] = [st * ph.sin(), st * ph.cos(), mu_q[imu]];
                d_omega[d] = w_mu[imu] * w_ph;
            }
        }

        // Symmetrised phase matrices `PR_mat[out * N_DIR + in]` and `PM_mat[out * N_DIR + in]`,
        // pre-multiplied by `d_omega[in]`.
        let mut pr_mat = vec![0.0_f64; N_DIR * N_DIR];
        let mut pm_mat = vec![0.0_f64; N_DIR * N_DIR];
        for (o, &a) in omega.iter().enumerate() {
            for (i, &b) in omega.iter().enumerate() {
                let cos1 = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                let cos2 = -a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                pr_mat[o * N_DIR + i] =
                    0.5 * (phase_rayleigh_f64(cos1) + phase_rayleigh_f64(cos2)) * d_omega[i];
                pm_mat[o * N_DIR + i] = 0.5
                    * (phase_cornette_shanks_f64(cos1, atm.mie_anisotropy_g)
                        + phase_cornette_shanks_f64(cos2, atm.mie_anisotropy_g))
                    * d_omega[i];
            }
        }

        // Precompute ray geometry and step transmittances for `(ir, imu)`.
        struct RaySample {
            t: f64,
            h: f64,
            ir0: usize,
            fr: f64,
            imu0: usize,
            imu1: usize,
            fmu: f64,
            weight_t: [f64; 3],
        }
        struct RayGeom {
            length: f64,
            hit_ground: bool,
            t_ground: [f64; 3],
            samples: [RaySample; N_S],
        }

        let search_mu = |m: f64| -> (usize, usize, f64) {
            if m <= mu_q[0] {
                return (0, 0, 0.0);
            }
            if m >= mu_q[N_MU - 1] {
                return (N_MU - 1, N_MU - 1, 0.0);
            }
            let mut hi = 1_usize;
            while hi < N_MU - 1 && mu_q[hi] < m {
                hi += 1;
            }
            let lo = hi - 1;
            let f = ((m - mu_q[lo]) / (mu_q[hi] - mu_q[lo]).max(1.0e-12)).clamp(0.0, 1.0);
            (lo, hi, f)
        };

        let mut rays: Vec<RayGeom> = Vec::with_capacity(N_R * N_MU);
        for &h0 in &h_grid {
            let r0 = atm.ground_radius_m + h0;
            for &mu in &mu_q {
                let (length, hit_ground) =
                    if let Some(tg) = ray_ground_distance_f64(atm.ground_radius_m, h0, mu) {
                        (tg, true)
                    } else {
                        (ray_top_distance_f64(atm.ground_radius_m, atm.top_radius_m, h0, mu), false)
                    };
                let mut t_prefix = [1.0_f64; 3];
                let samples: [RaySample; N_S] = std::array::from_fn(|s| {
                    let u0 = s as f64 / N_S as f64;
                    let u1 = (s + 1) as f64 / N_S as f64;
                    let t0 = length * u0 * u0;
                    let t1 = length * u1 * u1;
                    let dt = t1 - t0;
                    let t = 0.5 * (t0 + t1);
                    let h = altitude_along_ray_f64(atm.ground_radius_m, h0, mu, t);
                    let rt = atm.ground_radius_m + h;
                    let ur = (h / h_atm).clamp(0.0, 1.0).sqrt() * (N_R - 1) as f64;
                    let ir0 = (ur.floor() as usize).min(N_R - 2);
                    let fr = (ur - ir0 as f64).clamp(0.0, 1.0);
                    let mu_t = ((r0 * mu + t) / rt).clamp(-1.0, 1.0);
                    let (imu0, imu1, fmu) = search_mu(mu_t);

                    let ext = atm.extinction_at_m(h);
                    let mut weight_t = [0.0_f64; 3];
                    for c in 0..3 {
                        let tr = (-ext[c] * dt).exp();
                        let sint = if ext[c] > 1.0e-12 { (1.0 - tr) / ext[c] } else { dt };
                        weight_t[c] = t_prefix[c] * sint;
                        t_prefix[c] *= tr;
                    }
                    RaySample { t, h, ir0, fr, imu0, imu1, fmu, weight_t }
                });
                rays.push(RayGeom { length, hit_ground, t_ground: t_prefix, samples });
            }
        }

        // Order-1 source function `s_cur[((ir * N_MUS + ims) * N_DIR + d)]`.
        let idx_s = |ir: usize, ims: usize, d: usize| (ir * N_MUS + ims) * N_DIR + d;
        let mut s_cur = vec![[0.0_f64; 3]; N_R * N_MUS * N_DIR];
        let mut e_gnd_cur = vec![[0.0_f64; 3]; N_MUS];

        for (ims, &mus) in mu_s_grid.iter().enumerate() {
            let sun = [0.0, (1.0 - mus * mus).max(0.0).sqrt(), mus];
            if mus > 0.0 {
                let ts0 = transmittance_steps_f64(atm, 0.5, mus, 128);
                e_gnd_cur[ims] = ts0.map(|t| t * mus);
            }
            for (ir, &h0) in h_grid.iter().enumerate() {
                let ts = transmittance_steps_f64(atm, h0, mus, 96);
                let (sr, sm) = atm.scattering_at_m(h0);
                for (d, &om) in omega.iter().enumerate() {
                    let cos_g = om[1] * sun[1] + om[2] * sun[2];
                    let pr = phase_rayleigh_f64(cos_g);
                    let pm = phase_cornette_shanks_f64(cos_g, atm.mie_anisotropy_g);
                    s_cur[idx_s(ir, ims, d)] = std::array::from_fn(|c| (sr[c] * pr + sm[c] * pm) * ts[c]);
                }
            }
        }

        let mut orders_irradiance = Vec::with_capacity(n_orders);
        let mut l_arr = vec![[0.0_f64; 3]; N_R * N_MUS * N_DIR];

        let interp_mus = |mus_t: f64| -> (usize, f64) {
            let u = ((mus_t + 0.2) / 1.2).clamp(0.0, 1.0) * (N_MUS - 1) as f64;
            let i0 = (u.floor() as usize).min(N_MUS - 2);
            (i0, (u - i0 as f64).clamp(0.0, 1.0))
        };

        for order in 1..=n_orders {
            for (ir, &h0) in h_grid.iter().enumerate() {
                let r0 = atm.ground_radius_m + h0;
                for imu in 0..N_MU {
                    let ray = &rays[ir * N_MU + imu];
                    let mu = mu_q[imu];
                    for (ims, &mus) in mu_s_grid.iter().enumerate() {
                        let sin_s = (1.0 - mus * mus).max(0.0).sqrt();
                        for iph in 0..N_PH {
                            let d = imu * N_PH + iph;
                            let oy = omega[d][1];
                            let mut acc = [0.0_f64; 3];

                            for smp in &ray.samples {
                                let rt = atm.ground_radius_m + smp.h;
                                let mus_t = (smp.t * oy * sin_s + (r0 + smp.t * mu) * mus) / rt;
                                let (ims0, fms) = interp_mus(mus_t);

                                let d0 = smp.imu0 * N_PH + iph;
                                let d1 = smp.imu1 * N_PH + iph;
                                let lerp3 = |a: [f64; 3], b: [f64; 3], f: f64| -> [f64; 3] {
                                    [
                                        a[0] + (b[0] - a[0]) * f,
                                        a[1] + (b[1] - a[1]) * f,
                                        a[2] + (b[2] - a[2]) * f,
                                    ]
                                };
                                let c00 = lerp3(
                                    s_cur[idx_s(smp.ir0, ims0, d0)],
                                    s_cur[idx_s(smp.ir0, ims0, d1)],
                                    smp.fmu,
                                );
                                let c01 = lerp3(
                                    s_cur[idx_s(smp.ir0, ims0 + 1, d0)],
                                    s_cur[idx_s(smp.ir0, ims0 + 1, d1)],
                                    smp.fmu,
                                );
                                let c10 = lerp3(
                                    s_cur[idx_s(smp.ir0 + 1, ims0, d0)],
                                    s_cur[idx_s(smp.ir0 + 1, ims0, d1)],
                                    smp.fmu,
                                );
                                let c11 = lerp3(
                                    s_cur[idx_s(smp.ir0 + 1, ims0 + 1, d0)],
                                    s_cur[idx_s(smp.ir0 + 1, ims0 + 1, d1)],
                                    smp.fmu,
                                );
                                let c0 = lerp3(c00, c01, fms);
                                let c1 = lerp3(c10, c11, fms);
                                let s_val = lerp3(c0, c1, smp.fr);
                                for c in 0..3 {
                                    acc[c] += s_val[c] * smp.weight_t[c];
                                }
                            }

                            if ray.hit_ground {
                                let mus_g = (ray.length * oy * sin_s + (r0 + ray.length * mu) * mus)
                                    / atm.ground_radius_m;
                                let (imsg, fmsg) = interp_mus(mus_g);
                                for c in 0..3 {
                                    let eg =
                                        e_gnd_cur[imsg][c] * (1.0 - fmsg) + e_gnd_cur[imsg + 1][c] * fmsg;
                                    acc[c] +=
                                        ray.t_ground[c] * (atm.ground_albedo[c] / std::f64::consts::PI) * eg;
                                }
                            }
                            l_arr[idx_s(ir, ims, d)] = acc;
                        }
                    }
                }
            }

            // Ground horizontal sky irradiance for this order: upward directions `imu in 12..24` at
            // `ir = 0` never hit the ground, so `l_arr[0, ims, d]` is pure atmospheric sky radiance
            // of `order`.
            let mut e_sky_order = vec![[0.0_f64; 3]; N_MUS];
            for (ims, slot) in e_sky_order.iter_mut().enumerate() {
                let mut sum = [0.0_f64; 3];
                for (imu, &cos_w) in mu_q.iter().enumerate().skip(12) {
                    for iph in 0..N_PH {
                        let d = imu * N_PH + iph;
                        let rad = l_arr[idx_s(0, ims, d)];
                        let w = cos_w * d_omega[d];
                        for c in 0..3 {
                            sum[c] += rad[c] * w;
                        }
                    }
                }
                *slot = sum;
            }
            orders_irradiance.push(e_sky_order.clone());

            if order < n_orders {
                let mut s_next = vec![[0.0_f64; 3]; N_R * N_MUS * N_DIR];
                for (ir, &h0) in h_grid.iter().enumerate() {
                    let (sr, sm) = atm.scattering_at_m(h0);
                    for ims in 0..N_MUS {
                        let base = (ir * N_MUS + ims) * N_DIR;
                        for out_d in 0..N_DIR {
                            let row = out_d * N_DIR;
                            let mut int_r = [0.0_f64; 3];
                            let mut int_m = [0.0_f64; 3];
                            for in_d in 0..N_DIR {
                                let wr = pr_mat[row + in_d];
                                let wm = pm_mat[row + in_d];
                                let lv = l_arr[base + in_d];
                                for c in 0..3 {
                                    int_r[c] += wr * lv[c];
                                    int_m[c] += wm * lv[c];
                                }
                            }
                            s_next[base + out_d] =
                                std::array::from_fn(|c| sr[c] * int_r[c] + sm[c] * int_m[c]);
                        }
                    }
                }
                s_cur = s_next;
                e_gnd_cur = e_sky_order;
            }
        }

        Self { mu_s_grid, orders_irradiance }
    }

    /// Number of scattering orders solved.
    #[must_use]
    pub fn orders(&self) -> usize {
        self.orders_irradiance.len()
    }

    /// Per-order horizontal sky irradiance `E_1, E_2, …, E_N` at `sun_elevation_deg` (linearly
    /// interpolated on `mu_s = sin(elevation)`).
    #[must_use]
    pub fn sky_irradiance_orders(&self, sun_elevation_deg: f64) -> Vec<[f64; 3]> {
        let mus = sun_elevation_deg.to_radians().sin();
        let n = self.mu_s_grid.len();
        let u = ((mus - self.mu_s_grid[0]) / (self.mu_s_grid[n - 1] - self.mu_s_grid[0])).clamp(0.0, 1.0)
            * (n - 1) as f64;
        let i0 = (u.floor() as usize).min(n - 2);
        let f = (u - i0 as f64).clamp(0.0, 1.0);
        self.orders_irradiance
            .iter()
            .map(|ord| std::array::from_fn(|c| ord[i0][c] * (1.0 - f) + ord[i0 + 1][c] * f))
            .collect()
    }
}

/// Integrates the CPU `f32` LUT atmosphere's single-scattering and multiple-scattering upward sky
/// radiance over the upper hemisphere at `observer_height_m` and `sun_elevation_deg`, returning
/// `(single_irradiance, multi_irradiance, direct_normal_transmittance)`.
#[must_use]
pub fn lut_sky_irradiance(
    atm: &Atmosphere,
    transmittance: &TransmittanceLut,
    multi_scatter: &MultiScatteringLut,
    observer_height_m: f32,
    sun_elevation_deg: f64,
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    const N_MU: usize = 36;
    const N_PH: usize = 32;
    const N_STEP: usize = 32;

    let elev = sun_elevation_deg.to_radians() as f32;
    let sun = [0.0_f32, elev.cos(), elev.sin()];
    let ground_r = atm.ground_radius_m as f32;
    let top_r = atm.top_radius_m as f32;
    let h0 = observer_height_m.max(0.5);
    let r0 = ground_r + h0;

    let mut e_single = [0.0_f64; 3];
    let mut e_multi = [0.0_f64; 3];

    for imu in 0..N_MU {
        let u = (imu as f64 + 0.5) / N_MU as f64;
        let mu = u * u;
        let w_mu = 2.0 * u / N_MU as f64;
        let st = (1.0 - mu * mu).max(0.0).sqrt();
        for iph in 0..N_PH {
            let ph = (iph as f64 + 0.5) / N_PH as f64 * std::f64::consts::PI;
            let w_ph = std::f64::consts::TAU / N_PH as f64; // symmetric +-phi
            let dir = [(st * ph.sin()) as f32, (st * ph.cos()) as f32, mu as f32];
            let length = super::ray_top_distance_f32(ground_r, top_r, h0, dir[2]);
            let cos_g = dir[0] * sun[0] + dir[1] * sun[1] + dir[2] * sun[2];
            let pr = super::phase_rayleigh_f32(cos_g);
            let pm = super::phase_cornette_shanks_f32(cos_g, atm.mie_anisotropy_g as f32);

            let mut t_prefix = [1.0_f32; 3];
            let mut l_s = [0.0_f32; 3];
            let mut l_m = [0.0_f32; 3];

            for s in 0..N_STEP {
                let u0 = s as f32 / N_STEP as f32;
                let u1 = (s + 1) as f32 / N_STEP as f32;
                let t0 = length * u0 * u0;
                let t1 = length * u1 * u1;
                let dt = t1 - t0;
                let t = 0.5 * (t0 + t1);
                let h = super::altitude_along_ray_f32(ground_r, h0, dir[2], t);
                let rt = ground_r + h;
                let mu_s_t = ((t * dir[0] * sun[0] + t * dir[1] * sun[1] + (r0 + t * dir[2]) * sun[2]) / rt)
                    .clamp(-1.0, 1.0);
                let ts = transmittance.sample(atm, h, mu_s_t);
                let psi = multi_scatter.sample(atm, h, mu_s_t);
                let (sr64, sm64) = atm.scattering_at_m(f64::from(h));
                let ext64 = atm.extinction_at_m(f64::from(h));
                for c in 0..3 {
                    let ext = ext64[c] as f32;
                    let sr = sr64[c] as f32;
                    let sm = sm64[c] as f32;
                    let tr = (-ext * dt).exp();
                    let sint = if ext > 1.0e-12 { (1.0 - tr) / ext } else { dt };
                    l_s[c] += t_prefix[c] * (sr * pr + sm * pm) * ts[c] * sint;
                    l_m[c] += t_prefix[c] * (sr + sm) * psi[c] * sint;
                    t_prefix[c] *= tr;
                }
            }

            let weight = mu * w_mu * w_ph;
            for c in 0..3 {
                e_single[c] += f64::from(l_s[c]) * weight;
                e_multi[c] += f64::from(l_m[c]) * weight;
            }
        }
    }

    let direct = transmittance_reference_4096(atm, f64::from(h0), sun_elevation_deg.to_radians().sin());
    (e_single, e_multi, direct)
}

/// Evaluates the white-furnace outgoing radiance seen by a ground observer looking up at
/// `view_elevation_deg` when unit isotropic radiance `L_space = 1.0` illuminates the top of the
/// atmosphere from all directions, solved with the same `32`-altitude `J_all = J_1 / (1 − f_ms)`
/// closure as [`MultiScatteringLut`].
///
/// For a lossless medium (`mie_absorption = 0`, `ozone_absorption = 0`, `ground_albedo = 1`,
/// `include_ground_in_fms = true`), conservation requires `[1.0, 1.0, 1.0]` within `1 %`.
#[must_use]
pub fn white_furnace_radiance(atm: &Atmosphere, view_elevation_deg: f64) -> [f64; 3] {
    const N_ALT: usize = 32;
    const N_STEP: usize = 32;
    let h_atm = atm.thickness_m();
    let s_up = atm.ground_up_scatter_prob().map(f64::from);

    // Direct space irradiance on the ground divided by pi: `int_0^1 T_gnd(mu) * 2 mu dmu`.
    let mut e_gnd0_over_pi = [0.0_f64; 3];
    for i in 0..32_usize {
        let mu = (i as f64 + 0.5) / 32.0;
        let w = 2.0 * mu / 32.0;
        let t_space = transmittance_steps_f64(atm, 1.0, mu, N_STEP);
        for c in 0..3 {
            e_gnd0_over_pi[c] += t_space[c] * w;
        }
    }

    let alt_grid: [f64; N_ALT] = std::array::from_fn(|j| {
        let x = j as f64 / (N_ALT - 1) as f64;
        h_atm * x * x
    });
    let mut j_all = [[0.0_f64; 3]; N_ALT];

    for (j, &h0) in alt_grid.iter().enumerate() {
        let h_safe = h0.max(0.5);
        let mut j1_sum = [0.0_f64; 3];
        let mut lf_sum = [0.0_f64; 3];
        for a in 0..8_usize {
            let dz = 1.0 - 2.0 * ((a as f64 + 0.5) / 8.0);
            for _b in 0..8_usize {
                let (length, hit_gnd) =
                    if let Some(tg) = ray_ground_distance_f64(atm.ground_radius_m, h_safe, dz) {
                        (tg, true)
                    } else {
                        (ray_top_distance_f64(atm.ground_radius_m, atm.top_radius_m, h_safe, dz), false)
                    };
                let dt = length / N_STEP as f64;
                let mut t_prefix = [1.0_f64; 3];
                let mut lf = [0.0_f64; 3];
                for s in 0..N_STEP {
                    let t = (s as f64 + 0.5) * dt;
                    let h = altitude_along_ray_f64(atm.ground_radius_m, h_safe, dz, t);
                    let ext = atm.extinction_at_m(h);
                    let (sr, sm) = atm.scattering_at_m(h);
                    for c in 0..3 {
                        let tr = (-ext[c] * dt).exp();
                        let sint = if ext[c] > 1.0e-12 { (1.0 - tr) / ext[c] } else { dt };
                        lf[c] += t_prefix[c] * (sr[c] + sm[c]) * sint;
                        t_prefix[c] *= tr;
                    }
                }
                for c in 0..3 {
                    let l0_in = if hit_gnd {
                        t_prefix[c] * atm.ground_albedo[c] * e_gnd0_over_pi[c]
                    } else {
                        t_prefix[c]
                    };
                    if hit_gnd {
                        lf[c] += t_prefix[c] * atm.ground_albedo[c] * s_up[c];
                    }
                    j1_sum[c] += l0_in;
                    lf_sum[c] += lf[c];
                }
            }
        }
        for c in 0..3 {
            let j1 = j1_sum[c] / 64.0;
            let fms = (lf_sum[c] / 64.0).min(0.999_999);
            j_all[j][c] = j1 / (1.0 - fms);
        }
    }

    let mu_view = view_elevation_deg.to_radians().sin();
    let length = ray_top_distance_f64(atm.ground_radius_m, atm.top_radius_m, 1.0, mu_view);
    let n_view = 64_usize;
    let dt = length / n_view as f64;
    let mut t_prefix = [1.0_f64; 3];
    let mut inscatter = [0.0_f64; 3];
    for s in 0..n_view {
        let t = (s as f64 + 0.5) * dt;
        let h = altitude_along_ray_f64(atm.ground_radius_m, 1.0, mu_view, t);
        let xh = (h / h_atm).clamp(0.0, 1.0).sqrt() * (N_ALT - 1) as f64;
        let k0 = (xh.floor() as usize).min(N_ALT - 2);
        let fh = (xh - k0 as f64).clamp(0.0, 1.0);
        let ext = atm.extinction_at_m(h);
        let (sr, sm) = atm.scattering_at_m(h);
        for c in 0..3 {
            let j_val = j_all[k0][c] * (1.0 - fh) + j_all[k0 + 1][c] * fh;
            let tr = (-ext[c] * dt).exp();
            let sint = if ext[c] > 1.0e-12 { (1.0 - tr) / ext[c] } else { dt };
            inscatter[c] += t_prefix[c] * (sr[c] + sm[c]) * j_val * sint;
            t_prefix[c] *= tr;
        }
    }
    std::array::from_fn(|c| t_prefix[c] + inscatter[c])
}
