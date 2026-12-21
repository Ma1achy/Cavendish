//! Pressure Poisson–Helmholtz solvers for [`super::MacGrid`] (`MGPCG`, `PCG`, `Multigrid`, `RB-SOR`).
//!
//! Solves `-(div(a grad p) + lambda * p) = rhs` with homogeneous Neumann boundary conditions on
//! closed faces (`a = 0`) and `lambda <= 0`.

use super::{FluidDims, FluidError, FluidScalar, PressureSolver, SolidMask};

/// Convergence diagnostics from one pressure solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PressureStats {
    /// Iterations or V-cycles executed.
    pub iterations: usize,
    /// Final L-infinity residual `max |A p - rhs|` on fluid cells.
    pub residual_inf: f64,
}

/// One level of the geometric multigrid hierarchy.
#[derive(Clone, Debug)]
pub struct MultigridLevel<T: FluidScalar> {
    /// Grid dimensions at this level.
    pub nx: usize,
    /// Grid y dimension at this level.
    pub ny: usize,
    /// Grid z dimension at this level.
    pub nz: usize,
    /// Stride along x/y/z from the previous finer level (`1` or `2`).
    pub stride: [usize; 3],
    /// Cell pitch `h_l` at this level, metres.
    pub h: f64,
    /// Fluid cell mask (`1` = fluid, `0` = solid).
    pub fluid: Vec<u8>,
    /// Open-face weights on x-faces `(nx + 1) * ny * nz`.
    pub ax: Vec<T>,
    /// Open-face weights on y-faces `nx * (ny + 1) * nz`.
    pub ay: Vec<T>,
    /// Open-face weights on z-faces `nx * ny * (nz + 1)`.
    pub az: Vec<T>,
    // Pre-allocated scratch arrays for this level.
    x: Vec<T>,
    b: Vec<T>,
}

impl<T: FluidScalar> MultigridLevel<T> {
    #[inline]
    const fn cidx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }

    #[inline]
    const fn uidx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * (self.nx + 1) + i
    }

    #[inline]
    const fn vidx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * (self.ny + 1) + j) * self.nx + i
    }

    #[inline]
    const fn widx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }

    /// Packs `(ax, ay, az, is_fluid)` into `(nx + 1) * (ny + 1) * (nz + 1)` RGBA `f32` tuples for
    /// GPU upload (`fluid.wgsl`).
    #[must_use]
    pub fn packed_faces_rgba(&self) -> Vec<[f32; 4]> {
        let fx = self.nx + 1;
        let fy = self.ny + 1;
        let fz = self.nz + 1;
        let mut out = vec![[0.0_f32; 4]; fx * fy * fz];
        for k in 0..fz {
            for j in 0..fy {
                for i in 0..fx {
                    let ax = if j < self.ny && k < self.nz {
                        self.ax[self.uidx(i, j, k)].to_f64() as f32
                    } else {
                        0.0
                    };
                    let ay = if i < self.nx && k < self.nz {
                        self.ay[self.vidx(i, j, k)].to_f64() as f32
                    } else {
                        0.0
                    };
                    let az = if i < self.nx && j < self.ny {
                        self.az[self.widx(i, j, k)].to_f64() as f32
                    } else {
                        0.0
                    };
                    let fl =
                        if i < self.nx && j < self.ny && k < self.nz && self.fluid[self.cidx(i, j, k)] != 0 {
                            1.0
                        } else {
                            0.0
                        };
                    out[(k * fy + j) * fx + i] = [ax, ay, az, fl];
                }
            }
        }
        out
    }

    fn apply_operator(&self, x: &[T], out: &mut [T], helmholtz_lambda: f64) {
        let h_l = self.h;
        let helm = T::from_f64(-helmholtz_lambda * h_l * h_l);
        for k in 0..self.nz {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    let c = self.cidx(i, j, k);
                    if self.fluid[c] == 0 {
                        out[c] = T::ZERO;
                        continue;
                    }
                    let ax_l = self.ax[self.uidx(i, j, k)];
                    let ax_r = self.ax[self.uidx(i + 1, j, k)];
                    let ay_l = self.ay[self.vidx(i, j, k)];
                    let ay_r = self.ay[self.vidx(i, j + 1, k)];
                    let az_l = self.az[self.widx(i, j, k)];
                    let az_r = self.az[self.widx(i, j, k + 1)];

                    let xc = x[c];
                    let diag = ax_l.add(ax_r).add(ay_l).add(ay_r).add(az_l).add(az_r).add(helm);
                    let mut sum_nb = T::ZERO;
                    if i > 0 && ax_l > T::ZERO {
                        sum_nb = sum_nb.add(ax_l.mul(x[self.cidx(i - 1, j, k)]));
                    }
                    if i + 1 < self.nx && ax_r > T::ZERO {
                        sum_nb = sum_nb.add(ax_r.mul(x[self.cidx(i + 1, j, k)]));
                    }
                    if j > 0 && ay_l > T::ZERO {
                        sum_nb = sum_nb.add(ay_l.mul(x[self.cidx(i, j - 1, k)]));
                    }
                    if j + 1 < self.ny && ay_r > T::ZERO {
                        sum_nb = sum_nb.add(ay_r.mul(x[self.cidx(i, j + 1, k)]));
                    }
                    if k > 0 && az_l > T::ZERO {
                        sum_nb = sum_nb.add(az_l.mul(x[self.cidx(i, j, k - 1)]));
                    }
                    if k + 1 < self.nz && az_r > T::ZERO {
                        sum_nb = sum_nb.add(az_r.mul(x[self.cidx(i, j, k + 1)]));
                    }
                    out[c] = diag.mul(xc).sub(sum_nb);
                }
            }
        }
    }

    fn rb_sweep_own(&mut self, color: usize, omega: T, helmholtz_lambda: f64) {
        let h_l = self.h;
        let helm = T::from_f64(-helmholtz_lambda * h_l * h_l);
        for k in 0..self.nz {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    if ((i + j + k) & 1) != color {
                        continue;
                    }
                    let c = (k * self.ny + j) * self.nx + i;
                    if self.fluid[c] == 0 {
                        self.x[c] = T::ZERO;
                        continue;
                    }
                    let ax_l = self.ax[(k * self.ny + j) * (self.nx + 1) + i];
                    let ax_r = self.ax[(k * self.ny + j) * (self.nx + 1) + (i + 1)];
                    let ay_l = self.ay[(k * (self.ny + 1) + j) * self.nx + i];
                    let ay_r = self.ay[(k * (self.ny + 1) + (j + 1)) * self.nx + i];
                    let az_l = self.az[(k * self.ny + j) * self.nx + i];
                    let az_r = self.az[((k + 1) * self.ny + j) * self.nx + i];

                    let diag = ax_l.add(ax_r).add(ay_l).add(ay_r).add(az_l).add(az_r).add(helm);
                    if diag <= T::EPS_DIAG {
                        continue;
                    }
                    let mut sum_nb = T::ZERO;
                    if i > 0 && ax_l > T::ZERO {
                        sum_nb = sum_nb.add(ax_l.mul(self.x[(k * self.ny + j) * self.nx + (i - 1)]));
                    }
                    if i + 1 < self.nx && ax_r > T::ZERO {
                        sum_nb = sum_nb.add(ax_r.mul(self.x[(k * self.ny + j) * self.nx + (i + 1)]));
                    }
                    if j > 0 && ay_l > T::ZERO {
                        sum_nb = sum_nb.add(ay_l.mul(self.x[(k * self.ny + (j - 1)) * self.nx + i]));
                    }
                    if j + 1 < self.ny && ay_r > T::ZERO {
                        sum_nb = sum_nb.add(ay_r.mul(self.x[(k * self.ny + (j + 1)) * self.nx + i]));
                    }
                    if k > 0 && az_l > T::ZERO {
                        sum_nb = sum_nb.add(az_l.mul(self.x[((k - 1) * self.ny + j) * self.nx + i]));
                    }
                    if k + 1 < self.nz && az_r > T::ZERO {
                        sum_nb = sum_nb.add(az_r.mul(self.x[((k + 1) * self.ny + j) * self.nx + i]));
                    }
                    let gs = self.b[c].add(sum_nb).div(diag);
                    let xc = self.x[c];
                    self.x[c] = xc.add(omega.mul(gs.sub(xc)));
                }
            }
        }
    }

    fn rb_sweep(&self, x: &mut [T], b: &[T], color: usize, omega: T, helmholtz_lambda: f64) {
        let h_l = self.h;
        let helm = T::from_f64(-helmholtz_lambda * h_l * h_l);
        for k in 0..self.nz {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    if ((i + j + k) & 1) != color {
                        continue;
                    }
                    let c = self.cidx(i, j, k);
                    if self.fluid[c] == 0 {
                        x[c] = T::ZERO;
                        continue;
                    }
                    let ax_l = self.ax[self.uidx(i, j, k)];
                    let ax_r = self.ax[self.uidx(i + 1, j, k)];
                    let ay_l = self.ay[self.vidx(i, j, k)];
                    let ay_r = self.ay[self.vidx(i, j + 1, k)];
                    let az_l = self.az[self.widx(i, j, k)];
                    let az_r = self.az[self.widx(i, j, k + 1)];

                    let diag = ax_l.add(ax_r).add(ay_l).add(ay_r).add(az_l).add(az_r).add(helm);
                    if diag <= T::EPS_DIAG {
                        continue;
                    }
                    let mut sum_nb = T::ZERO;
                    if i > 0 && ax_l > T::ZERO {
                        sum_nb = sum_nb.add(ax_l.mul(x[self.cidx(i - 1, j, k)]));
                    }
                    if i + 1 < self.nx && ax_r > T::ZERO {
                        sum_nb = sum_nb.add(ax_r.mul(x[self.cidx(i + 1, j, k)]));
                    }
                    if j > 0 && ay_l > T::ZERO {
                        sum_nb = sum_nb.add(ay_l.mul(x[self.cidx(i, j - 1, k)]));
                    }
                    if j + 1 < self.ny && ay_r > T::ZERO {
                        sum_nb = sum_nb.add(ay_r.mul(x[self.cidx(i, j + 1, k)]));
                    }
                    if k > 0 && az_l > T::ZERO {
                        sum_nb = sum_nb.add(az_l.mul(x[self.cidx(i, j, k - 1)]));
                    }
                    if k + 1 < self.nz && az_r > T::ZERO {
                        sum_nb = sum_nb.add(az_r.mul(x[self.cidx(i, j, k + 1)]));
                    }
                    let gs = b[c].add(sum_nb).div(diag);
                    let xc = x[c];
                    x[c] = xc.add(omega.mul(gs.sub(xc)));
                }
            }
        }
    }

    fn residual_inf(&self, x: &[T], b: &[T], helmholtz_lambda: f64) -> f64 {
        let h_l = self.h;
        let helm = T::from_f64(-helmholtz_lambda * h_l * h_l);
        let mut max_r = 0.0_f64;
        for k in 0..self.nz {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    let c = self.cidx(i, j, k);
                    if self.fluid[c] == 0 {
                        continue;
                    }
                    let ax_l = self.ax[self.uidx(i, j, k)];
                    let ax_r = self.ax[self.uidx(i + 1, j, k)];
                    let ay_l = self.ay[self.vidx(i, j, k)];
                    let ay_r = self.ay[self.vidx(i, j + 1, k)];
                    let az_l = self.az[self.widx(i, j, k)];
                    let az_r = self.az[self.widx(i, j, k + 1)];

                    let diag = ax_l.add(ax_r).add(ay_l).add(ay_r).add(az_l).add(az_r).add(helm);
                    let mut sum_nb = T::ZERO;
                    if i > 0 && ax_l > T::ZERO {
                        sum_nb = sum_nb.add(ax_l.mul(x[self.cidx(i - 1, j, k)]));
                    }
                    if i + 1 < self.nx && ax_r > T::ZERO {
                        sum_nb = sum_nb.add(ax_r.mul(x[self.cidx(i + 1, j, k)]));
                    }
                    if j > 0 && ay_l > T::ZERO {
                        sum_nb = sum_nb.add(ay_l.mul(x[self.cidx(i, j - 1, k)]));
                    }
                    if j + 1 < self.ny && ay_r > T::ZERO {
                        sum_nb = sum_nb.add(ay_r.mul(x[self.cidx(i, j + 1, k)]));
                    }
                    if k > 0 && az_l > T::ZERO {
                        sum_nb = sum_nb.add(az_l.mul(x[self.cidx(i, j, k - 1)]));
                    }
                    if k + 1 < self.nz && az_r > T::ZERO {
                        sum_nb = sum_nb.add(az_r.mul(x[self.cidx(i, j, k + 1)]));
                    }
                    let ax_val = diag.mul(x[c]).sub(sum_nb);
                    let r = b[c].sub(ax_val).to_f64().abs();
                    max_r = max_r.max(r);
                }
            }
        }
        max_r
    }
}

/// Geometric multigrid hierarchy + Krylov scratch buffers for [`super::MacGrid`].
#[derive(Clone, Debug)]
pub struct MultigridHierarchy<T: FluidScalar> {
    pub levels: Vec<MultigridLevel<T>>,
    // PCG scratch buffers at finest level.
    r: Vec<T>,
    z: Vec<T>,
    d: Vec<T>,
    q: Vec<T>,
    fluid_count: usize,
}

impl<T: FluidScalar> MultigridHierarchy<T> {
    pub fn build(dims: FluidDims, mask: &SolidMask) -> Self {
        let fine_cells = dims.cell_count();
        let fluid: Vec<u8> = mask.solid.iter().map(|&s| u8::from(s == 0)).collect();
        let fluid_count = fluid.iter().filter(|&&f| f != 0).count();
        let level0 = MultigridLevel {
            nx: dims.nx,
            ny: dims.ny,
            nz: dims.nz,
            stride: [1, 1, 1],
            h: dims.h,
            fluid,
            ax: mask.ax.iter().map(|&v| T::from_f64(v)).collect(),
            ay: mask.ay.iter().map(|&v| T::from_f64(v)).collect(),
            az: mask.az.iter().map(|&v| T::from_f64(v)).collect(),
            x: vec![T::ZERO; fine_cells],
            b: vec![T::ZERO; fine_cells],
        };

        let mut levels = vec![level0];
        loop {
            let cur = levels.last().expect("at least one level");
            let can_coarsen = [cur.nx, cur.ny, cur.nz]
                .into_iter()
                .filter(|&n| n > 1)
                .all(|n| n >= 4 && n.is_multiple_of(2));
            let any_active = cur.nx > 1 || cur.ny > 1 || cur.nz > 1;
            if !can_coarsen || !any_active {
                break;
            }
            let sx = if cur.nx > 1 { 2 } else { 1 };
            let sy = if cur.ny > 1 { 2 } else { 1 };
            let sz = if cur.nz > 1 { 2 } else { 1 };
            let nx_c = cur.nx / sx;
            let ny_c = cur.ny / sy;
            let nz_c = cur.nz / sz;
            let cells_c = nx_c * ny_c * nz_c;

            let mut fluid_c = vec![0u8; cells_c];
            for kc in 0..nz_c {
                for jc in 0..ny_c {
                    for ic in 0..nx_c {
                        let mut any = false;
                        for dz in 0..sz {
                            for dy in 0..sy {
                                for dx in 0..sx {
                                    if cur.fluid[cur.cidx(ic * sx + dx, jc * sy + dy, kc * sz + dz)] != 0 {
                                        any = true;
                                    }
                                }
                            }
                        }
                        fluid_c[(kc * ny_c + jc) * nx_c + ic] = u8::from(any);
                    }
                }
            }

            let mut ax_c = vec![T::ZERO; (nx_c + 1) * ny_c * nz_c];
            let area_x = T::from_f64(1.0 / (sy * sz) as f64);
            for kc in 0..nz_c {
                for jc in 0..ny_c {
                    for ic in 0..=nx_c {
                        let mut sum = T::ZERO;
                        for dz in 0..sz {
                            for dy in 0..sy {
                                sum = sum.add(cur.ax[cur.uidx(ic * sx, jc * sy + dy, kc * sz + dz)]);
                            }
                        }
                        ax_c[(kc * ny_c + jc) * (nx_c + 1) + ic] = sum.mul(area_x);
                    }
                }
            }

            let mut ay_c = vec![T::ZERO; nx_c * (ny_c + 1) * nz_c];
            let area_y = T::from_f64(1.0 / (sx * sz) as f64);
            for kc in 0..nz_c {
                for jc in 0..=ny_c {
                    for ic in 0..nx_c {
                        let mut sum = T::ZERO;
                        for dz in 0..sz {
                            for dx in 0..sx {
                                sum = sum.add(cur.ay[cur.vidx(ic * sx + dx, jc * sy, kc * sz + dz)]);
                            }
                        }
                        ay_c[(kc * (ny_c + 1) + jc) * nx_c + ic] = sum.mul(area_y);
                    }
                }
            }

            let mut az_c = vec![T::ZERO; nx_c * ny_c * (nz_c + 1)];
            let area_z = T::from_f64(1.0 / (sx * sy) as f64);
            for kc in 0..=nz_c {
                for jc in 0..ny_c {
                    for ic in 0..nx_c {
                        let mut sum = T::ZERO;
                        for dy in 0..sy {
                            for dx in 0..sx {
                                sum = sum.add(cur.az[cur.widx(ic * sx + dx, jc * sy + dy, kc * sz)]);
                            }
                        }
                        az_c[(kc * ny_c + jc) * nx_c + ic] = sum.mul(area_z);
                    }
                }
            }

            levels.push(MultigridLevel {
                nx: nx_c,
                ny: ny_c,
                nz: nz_c,
                stride: [sx, sy, sz],
                h: cur.h * 2.0,
                fluid: fluid_c,
                ax: ax_c,
                ay: ay_c,
                az: az_c,
                x: vec![T::ZERO; cells_c],
                b: vec![T::ZERO; cells_c],
            });
        }

        Self {
            levels,
            r: vec![T::ZERO; fine_cells],
            z: vec![T::ZERO; fine_cells],
            d: vec![T::ZERO; fine_cells],
            q: vec![T::ZERO; fine_cells],
            fluid_count,
        }
    }

    fn v_cycle_level(
        &mut self,
        level_idx: usize,
        pre_smooth: usize,
        post_smooth: usize,
        coarsest_smooth: usize,
        omega: T,
        helmholtz_lambda: f64,
    ) {
        let last_idx = self.levels.len() - 1;
        if level_idx == last_idx {
            let lvl = &mut self.levels[level_idx];
            for _ in 0..coarsest_smooth {
                lvl.rb_sweep_own(0, omega, helmholtz_lambda);
                lvl.rb_sweep_own(1, omega, helmholtz_lambda);
            }
            return;
        }

        // Pre-smooth (Red -> Black).
        {
            let lvl = &mut self.levels[level_idx];
            for _ in 0..pre_smooth {
                lvl.rb_sweep_own(0, omega, helmholtz_lambda);
                lvl.rb_sweep_own(1, omega, helmholtz_lambda);
            }
        }

        // Compute fine residual and restrict to coarse level.
        {
            let (left, right) = self.levels.split_at_mut(level_idx + 1);
            let fine = &left[level_idx];
            let coarse = &mut right[0];
            let [sx, sy, sz] = coarse.stride;
            let scale = T::from_f64(4.0 / (sx * sy * sz) as f64);
            let helm = T::from_f64(-helmholtz_lambda * fine.h * fine.h);

            for kc in 0..coarse.nz {
                for jc in 0..coarse.ny {
                    for ic in 0..coarse.nx {
                        let cidx = coarse.cidx(ic, jc, kc);
                        coarse.x[cidx] = T::ZERO;
                        if coarse.fluid[cidx] == 0 {
                            coarse.b[cidx] = T::ZERO;
                            continue;
                        }
                        let mut sum_r = T::ZERO;
                        for dz in 0..sz {
                            for dy in 0..sy {
                                for dx in 0..sx {
                                    let fi = ic * sx + dx;
                                    let fj = jc * sy + dy;
                                    let fk = kc * sz + dz;
                                    let fc = fine.cidx(fi, fj, fk);
                                    if fine.fluid[fc] == 0 {
                                        continue;
                                    }
                                    let ax_l = fine.ax[fine.uidx(fi, fj, fk)];
                                    let ax_r = fine.ax[fine.uidx(fi + 1, fj, fk)];
                                    let ay_l = fine.ay[fine.vidx(fi, fj, fk)];
                                    let ay_r = fine.ay[fine.vidx(fi, fj + 1, fk)];
                                    let az_l = fine.az[fine.widx(fi, fj, fk)];
                                    let az_r = fine.az[fine.widx(fi, fj, fk + 1)];

                                    let diag =
                                        ax_l.add(ax_r).add(ay_l).add(ay_r).add(az_l).add(az_r).add(helm);
                                    let mut sum_nb = T::ZERO;
                                    if fi > 0 && ax_l > T::ZERO {
                                        sum_nb = sum_nb.add(ax_l.mul(fine.x[fine.cidx(fi - 1, fj, fk)]));
                                    }
                                    if fi + 1 < fine.nx && ax_r > T::ZERO {
                                        sum_nb = sum_nb.add(ax_r.mul(fine.x[fine.cidx(fi + 1, fj, fk)]));
                                    }
                                    if fj > 0 && ay_l > T::ZERO {
                                        sum_nb = sum_nb.add(ay_l.mul(fine.x[fine.cidx(fi, fj - 1, fk)]));
                                    }
                                    if fj + 1 < fine.ny && ay_r > T::ZERO {
                                        sum_nb = sum_nb.add(ay_r.mul(fine.x[fine.cidx(fi, fj + 1, fk)]));
                                    }
                                    if fk > 0 && az_l > T::ZERO {
                                        sum_nb = sum_nb.add(az_l.mul(fine.x[fine.cidx(fi, fj, fk - 1)]));
                                    }
                                    if fk + 1 < fine.nz && az_r > T::ZERO {
                                        sum_nb = sum_nb.add(az_r.mul(fine.x[fine.cidx(fi, fj, fk + 1)]));
                                    }
                                    let res = fine.b[fc].sub(diag.mul(fine.x[fc]).sub(sum_nb));
                                    sum_r = sum_r.add(res);
                                }
                            }
                        }
                        coarse.b[cidx] = sum_r.mul(scale);
                    }
                }
            }
        }

        // Recurse.
        self.v_cycle_level(level_idx + 1, pre_smooth, post_smooth, coarsest_smooth, omega, helmholtz_lambda);

        // Prolongate piecewise-constant coarse correction onto fluid cells.
        {
            let (left, right) = self.levels.split_at_mut(level_idx + 1);
            let fine = &mut left[level_idx];
            let coarse = &right[0];
            let [sx, sy, sz] = coarse.stride;
            for kc in 0..coarse.nz {
                for jc in 0..coarse.ny {
                    for ic in 0..coarse.nx {
                        let e = coarse.x[coarse.cidx(ic, jc, kc)];
                        for dz in 0..sz {
                            for dy in 0..sy {
                                for dx in 0..sx {
                                    let fc = fine.cidx(ic * sx + dx, jc * sy + dy, kc * sz + dz);
                                    if fine.fluid[fc] != 0 {
                                        fine.x[fc] = fine.x[fc].add(e);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Post-smooth in reverse colour order (Black -> Red) to preserve symmetry for PCG.
        let lvl = &mut self.levels[level_idx];
        for _ in 0..post_smooth {
            lvl.rb_sweep_own(1, omega, helmholtz_lambda);
            lvl.rb_sweep_own(0, omega, helmholtz_lambda);
        }
    }
}

pub fn solve_pressure<T: FluidScalar>(
    mg: &mut MultigridHierarchy<T>,
    p: &mut [T],
    rhs: &[T],
    helmholtz_lambda: f64,
    solver: PressureSolver,
) -> Result<PressureStats, FluidError> {
    if mg.fluid_count == 0 {
        return Ok(PressureStats::default());
    }
    match solver {
        PressureSolver::RbSor { iterations, omega } => {
            if !omega.is_finite() || omega <= 0.0 || omega >= 2.0 {
                return Err(FluidError::InvalidParams(format!(
                    "RB-SOR omega must be in (0, 2), got {omega}"
                )));
            }
            let omega_t = T::from_f64(omega);
            let lvl = &mut mg.levels[0];
            for _ in 0..iterations {
                lvl.rb_sweep(p, rhs, 0, omega_t, helmholtz_lambda);
                lvl.rb_sweep(p, rhs, 1, omega_t, helmholtz_lambda);
            }
            let res = lvl.residual_inf(p, rhs, helmholtz_lambda);
            Ok(PressureStats { iterations, residual_inf: res })
        }
        PressureSolver::Multigrid { v_cycles, pre_smooth, post_smooth, coarsest_smooth, omega } => {
            if !omega.is_finite() || omega <= 0.0 || omega >= 2.0 {
                return Err(FluidError::InvalidParams(format!(
                    "Multigrid omega must be in (0, 2), got {omega}"
                )));
            }
            let omega_t = T::from_f64(omega);
            mg.levels[0].x.copy_from_slice(p);
            mg.levels[0].b.copy_from_slice(rhs);
            for _ in 0..v_cycles {
                mg.v_cycle_level(0, pre_smooth, post_smooth, coarsest_smooth, omega_t, helmholtz_lambda);
            }
            p.copy_from_slice(&mg.levels[0].x);
            let res = mg.levels[0].residual_inf(p, rhs, helmholtz_lambda);
            Ok(PressureStats { iterations: v_cycles, residual_inf: res })
        }
        PressureSolver::Pcg { max_iters, tol } => {
            solve_cg(mg, p, rhs, helmholtz_lambda, max_iters, tol, None)
        }
        PressureSolver::Mgpcg { max_iters, tol, pre_smooth, post_smooth, coarsest_smooth } => solve_cg(
            mg,
            p,
            rhs,
            helmholtz_lambda,
            max_iters,
            tol,
            Some((pre_smooth, post_smooth, coarsest_smooth)),
        ),
    }
}

fn solve_cg<T: FluidScalar>(
    mg: &mut MultigridHierarchy<T>,
    p: &mut [T],
    rhs: &[T],
    helmholtz_lambda: f64,
    max_iters: usize,
    tol: f64,
    mg_precond: Option<(usize, usize, usize)>,
) -> Result<PressureStats, FluidError> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(FluidError::InvalidParams(format!("PCG tolerance must be >= 0, got {tol}")));
    }

    let n = p.len();
    let zero_mean = helmholtz_lambda == 0.0;

    // r = rhs - A p (with compatibility mean removed when lambda == 0).
    mg.r.copy_from_slice(rhs);
    if zero_mean {
        subtract_fluid_mean(&mg.levels[0].fluid, mg.fluid_count, &mut mg.r);
    }
    mg.levels[0].apply_operator(p, &mut mg.q, helmholtz_lambda);
    for i in 0..n {
        mg.r[i] = mg.r[i].sub(mg.q[i]);
    }
    if zero_mean {
        subtract_fluid_mean(&mg.levels[0].fluid, mg.fluid_count, &mut mg.r);
    }

    let mut res_inf = max_abs_fluid(&mg.r, &mg.levels[0].fluid);
    if res_inf <= tol {
        return Ok(PressureStats { iterations: 0, residual_inf: res_inf });
    }

    apply_preconditioner(mg, helmholtz_lambda, zero_mean, mg_precond);
    mg.d.copy_from_slice(&mg.z);

    let mut rz = dot_fluid(&mg.r, &mg.z, &mg.levels[0].fluid);
    let mut iters = 0;

    for iter in 1..=max_iters {
        if rz.abs() <= 1e-30 {
            break;
        }
        mg.levels[0].apply_operator(&mg.d, &mut mg.q, helmholtz_lambda);
        let dq = dot_fluid(&mg.d, &mg.q, &mg.levels[0].fluid);
        if dq <= 1e-30 {
            break;
        }
        let alpha = T::from_f64(rz / dq);
        for i in 0..n {
            if mg.levels[0].fluid[i] != 0 {
                p[i] = p[i].add(alpha.mul(mg.d[i]));
                mg.r[i] = mg.r[i].sub(alpha.mul(mg.q[i]));
            }
        }
        if zero_mean {
            subtract_fluid_mean(&mg.levels[0].fluid, mg.fluid_count, &mut mg.r);
        }
        iters = iter;
        res_inf = max_abs_fluid(&mg.r, &mg.levels[0].fluid);
        if res_inf <= tol {
            break;
        }
        apply_preconditioner(mg, helmholtz_lambda, zero_mean, mg_precond);
        let rz_next = dot_fluid(&mg.r, &mg.z, &mg.levels[0].fluid);
        if rz_next.abs() <= 1e-30 {
            break;
        }
        let beta = T::from_f64(rz_next / rz);
        for i in 0..n {
            if mg.levels[0].fluid[i] != 0 {
                mg.d[i] = mg.z[i].add(beta.mul(mg.d[i]));
            }
        }
        rz = rz_next;
    }

    if zero_mean {
        subtract_fluid_mean(&mg.levels[0].fluid, mg.fluid_count, p);
    }
    let final_res = mg.levels[0].residual_inf(p, rhs, helmholtz_lambda);
    Ok(PressureStats { iterations: iters, residual_inf: final_res })
}

fn subtract_fluid_mean<T: FluidScalar>(fluid: &[u8], fluid_count: usize, buf: &mut [T]) {
    if fluid_count == 0 {
        return;
    }
    let mut sum = 0.0_f64;
    for (&val, &fl) in buf.iter().zip(fluid.iter()) {
        if fl != 0 {
            sum += val.to_f64();
        }
    }
    let mean = T::from_f64(sum / fluid_count as f64);
    for (val, &fl) in buf.iter_mut().zip(fluid.iter()) {
        if fl != 0 {
            *val = val.sub(mean);
        } else {
            *val = T::ZERO;
        }
    }
}

fn apply_preconditioner<T: FluidScalar>(
    mg: &mut MultigridHierarchy<T>,
    helmholtz_lambda: f64,
    zero_mean: bool,
    mg_precond: Option<(usize, usize, usize)>,
) {
    match mg_precond {
        Some((pre, post, coarsest)) => {
            mg.levels[0].x.fill(T::ZERO);
            mg.levels[0].b.copy_from_slice(&mg.r);
            mg.v_cycle_level(0, pre, post, coarsest, T::ONE, helmholtz_lambda);
            mg.z.copy_from_slice(&mg.levels[0].x);
            if zero_mean {
                subtract_fluid_mean(&mg.levels[0].fluid, mg.fluid_count, &mut mg.z);
            }
        }
        None => {
            // Diagonal (Jacobi) preconditioner.
            let lvl = &mg.levels[0];
            let helm = T::from_f64(-helmholtz_lambda * lvl.h * lvl.h);
            for k in 0..lvl.nz {
                for j in 0..lvl.ny {
                    for i in 0..lvl.nx {
                        let c = lvl.cidx(i, j, k);
                        if lvl.fluid[c] == 0 {
                            mg.z[c] = T::ZERO;
                            continue;
                        }
                        let diag = lvl.ax[lvl.uidx(i, j, k)]
                            .add(lvl.ax[lvl.uidx(i + 1, j, k)])
                            .add(lvl.ay[lvl.vidx(i, j, k)])
                            .add(lvl.ay[lvl.vidx(i, j + 1, k)])
                            .add(lvl.az[lvl.widx(i, j, k)])
                            .add(lvl.az[lvl.widx(i, j, k + 1)])
                            .add(helm);
                        mg.z[c] = if diag > T::EPS_DIAG { mg.r[c].div(diag) } else { T::ZERO };
                    }
                }
            }
            if zero_mean {
                subtract_fluid_mean(&mg.levels[0].fluid, mg.fluid_count, &mut mg.z);
            }
        }
    }
}

fn dot_fluid<T: FluidScalar>(a: &[T], b: &[T], fluid: &[u8]) -> f64 {
    let mut sum = 0.0_f64;
    for ((&va, &vb), &fl) in a.iter().zip(b.iter()).zip(fluid.iter()) {
        if fl != 0 {
            sum += va.to_f64() * vb.to_f64();
        }
    }
    sum
}

fn max_abs_fluid<T: FluidScalar>(a: &[T], fluid: &[u8]) -> f64 {
    let mut m = 0.0_f64;
    for (&v, &fl) in a.iter().zip(fluid.iter()) {
        if fl != 0 {
            m = m.max(v.to_f64().abs());
        }
    }
    m
}
