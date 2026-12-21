//! Atmospheric `(T, u)` medium clipmap from the `S8` air solver ([`cav_core::fluid::MacGrid`])
//! and curved geometric-acoustics RK4 ray tracer with wind convection (`TASK-S31-13`,
//! `docs/research/audio.md` §§5.1, 6.2 `SA-13`).
//!
//! Conventions and rules:
//! - SI units throughout: world positions in metres (`x` east, `y` north, `z` up), temperatures in
//!   degrees Celsius (`°C`), speeds in `m/s`, spatial gradients in `1/s`, travel times in seconds;
//! - **Sound speed**: `c(T_c) = 331.3 * sqrt(1 + T_c / 273.15)` (`SA-1`, `SA-13`);
//! - **Exact Hamiltonian / Pierce eikonal ODE** in travel time `t`:
//!   `dx/dt = c(x) n_hat + u(x)`, `dp/dt = -|p| grad(c) - (grad u)^T p`, with `n_hat = p / |p|`
//!   and conserved Hamiltonian `H(x, p) = c(x) |p| + u(x) · p = 1`;
//! - **Portable bit-exact arithmetic**: uses only `+`, `-`, `*`, `/` and `sqrt` of `f64` together
//!   with [`cav_core::trig::sin_cos_turns`] (`0` `mul_add`, `0` platform `libm`, `0` `unsafe`).

use std::sync::Arc;

use cav_core::fluid::{FluidScalar, MacGrid};
use cav_core::maths::{Pose, Vec3};
use cav_core::trig::sin_cos_turns;

use crate::air::{
    DEFAULT_AIR_TEMPERATURE_C, MAX_AIR_TEMPERATURE_C, MIN_AIR_TEMPERATURE_C, sound_speed_from_temperature_c,
};
use crate::occlusion::{AcousticWorld, OcclusionStats};
use crate::{AudioError, portable_floor_i64};

/// Maximum cells permitted per axis in a [`MediumClipmap`] (`64`, matching `64^3`;
/// `docs/research/audio.md` §5.1).
pub const MAX_CLIPMAP_AXIS_CELLS: usize = 64;

/// Maximum total cells permitted in a [`MediumClipmap`] (`64^3 = 262 144`, `2 MB` in `f16`
/// `(T, u, v, w)`).
pub const MAX_CLIPMAP_CELLS: usize = 262_144;

/// Default [`MediumClipmap`] cell pitch, metres (`2.0 m`).
pub const DEFAULT_CLIPMAP_CELL_SIZE_M: f64 = 2.0;

/// Default gradient threshold above which curved ray tracing engages, `1/s` (`1.0e-4 s^-1`).
pub const DEFAULT_CURVED_GRADIENT_THRESHOLD_S: f64 = 1.0e-4;

/// Default minimum source–listener distance for curved ray tracing in [`crate::DirectModel`],
/// metres (`100.0 m`; `docs/research/audio.md` §5.1).
pub const DEFAULT_MIN_CURVED_DISTANCE_M: f64 = 100.0;

/// Default RK4 spatial integration step, metres (`0.25 m`, `docs/research/audio.md` §5.1).
pub const DEFAULT_CURVED_STEP_M: f64 = 0.25;

/// Hard cap on RK4 steps per curved ray (`65 536`).
pub const MAX_CURVED_RAY_STEPS: usize = 65_536;

/// Kelvin offset of `0 °C`, kelvins (`273.15 K`).
const ZERO_C_K: f64 = 273.15;

/// Sound speed at `0 °C`, `m/s` (`331.3 m/s`).
const C0_AT_ZERO_C_M_S: f64 = 331.3;

/// Evaluates `c(T_c) = 331.3 * sqrt(1 + T_c / 273.15)` and its derivative `dc/dT` (`m/(s·K)`)
/// using only `+ - * / sqrt`.
#[inline]
#[must_use]
pub fn sound_speed_and_derivative_from_temperature_c(temperature_c: f64) -> (f64, f64) {
    let t_clamped = if temperature_c.is_finite() {
        temperature_c.clamp(MIN_AIR_TEMPERATURE_C, MAX_AIR_TEMPERATURE_C)
    } else {
        DEFAULT_AIR_TEMPERATURE_C
    };
    let c = C0_AT_ZERO_C_M_S * (1.0 + t_clamped / ZERO_C_K).sqrt();
    let dc_dt = (C0_AT_ZERO_C_M_S * C0_AT_ZERO_C_M_S) / (2.0 * ZERO_C_K * c);
    (c, dc_dt)
}

/// Local atmospheric acoustic medium sample and spatial derivatives at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediumSample {
    /// Local air temperature, degrees Celsius (`°C`).
    pub temperature_c: f64,
    /// Local speed of sound `c(x)`, `m/s`.
    pub sound_speed_m_s: f64,
    /// Local wind velocity vector `u(x)`, `m/s`.
    pub wind_m_s: Vec3,
    /// Spatial gradient of sound speed `grad(c) = [dc/dx, dc/dy, dc/dz]`, `1/s`.
    pub grad_sound_speed: Vec3,
    /// Velocity spatial Jacobian `grad_wind[j][i] = d(u_j) / d(x_i)`, `1/s`.
    pub grad_wind: [[f64; 3]; 3],
}

impl MediumSample {
    /// Evaluates `((grad u)^T p)_i = sum_j (d u_j / d x_i) * p_j`.
    #[inline]
    #[must_use]
    pub fn grad_wind_transpose_mul(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.grad_wind[0][0] * p.x + self.grad_wind[1][0] * p.y + self.grad_wind[2][0] * p.z,
            self.grad_wind[0][1] * p.x + self.grad_wind[1][1] * p.y + self.grad_wind[2][1] * p.z,
            self.grad_wind[0][2] * p.x + self.grad_wind[1][2] * p.y + self.grad_wind[2][2] * p.z,
        )
    }

    /// Maximum gradient magnitude across `grad(c)` and `grad(u)`, `1/s`.
    #[must_use]
    pub fn max_gradient_s(&self) -> f64 {
        let mut m = self.grad_sound_speed.x.abs();
        m = m.max(self.grad_sound_speed.y.abs());
        m = m.max(self.grad_sound_speed.z.abs());
        for row in &self.grad_wind {
            for &val in row {
                m = m.max(val.abs());
            }
        }
        m
    }
}

/// Configuration for building a world-snapped, listener-centred [`MediumClipmap`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediumClipmapConfig {
    /// Grid dimensions `[nx, ny, nz]` (each in `1..=MAX_CLIPMAP_AXIS_CELLS`, product `<=
    /// MAX_CLIPMAP_CELLS`).
    pub dims: [usize; 3],
    /// Isotropic cell spacing, metres (`0.1 ..= 64.0 m`, default `2.0 m`).
    pub cell_size_m: f64,
    /// Reference ambient temperature `T_0` in `°C` added to `MacGrid::theta`, default `20.0 °C`.
    pub ambient_temperature_c: f64,
}

impl Default for MediumClipmapConfig {
    fn default() -> Self {
        Self {
            dims: [MAX_CLIPMAP_AXIS_CELLS; 3],
            cell_size_m: DEFAULT_CLIPMAP_CELL_SIZE_M,
            ambient_temperature_c: DEFAULT_AIR_TEMPERATURE_C,
        }
    }
}

impl MediumClipmapConfig {
    /// Validates grid dimensions, cell spacing, and ambient temperature.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any axis is zero or exceeds
    /// [`MAX_CLIPMAP_AXIS_CELLS`], total cells exceed [`MAX_CLIPMAP_CELLS`], `cell_size_m` is out
    /// of `[0.1, 64.0]`, or `ambient_temperature_c` is out of `[MIN_AIR_TEMPERATURE_C,
    /// MAX_AIR_TEMPERATURE_C]`.
    pub fn validate(&self) -> Result<usize, AudioError> {
        let mut total = 1usize;
        for &n in &self.dims {
            if n == 0 || n > MAX_CLIPMAP_AXIS_CELLS {
                return Err(AudioError::InvalidAirMedium { field: "clipmap_dim", value: n as f64 });
            }
            total = total.saturating_mul(n);
        }
        if total > MAX_CLIPMAP_CELLS {
            return Err(AudioError::InvalidAirMedium { field: "clipmap_cells", value: total as f64 });
        }
        if !(self.cell_size_m.is_finite() && (0.1..=64.0).contains(&self.cell_size_m)) {
            return Err(AudioError::InvalidAirMedium { field: "cell_size_m", value: self.cell_size_m });
        }
        let _ = sound_speed_from_temperature_c(self.ambient_temperature_c)?;
        Ok(total)
    }
}

/// Compact IEEE-754 binary16 (`f16`) packed representation of a [`MediumClipmap`], storing
/// `[T_c, u, v, w]` as four `u16` half-floats per cell (`2 MB` at `64^3`;
/// `docs/research/audio.md` §5.1).
#[derive(Clone, Debug, PartialEq)]
pub struct PackedMediumClipmapF16 {
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Isotropic cell spacing, metres.
    pub cell_size_m: f64,
    /// World-snapped minimum corner of cell `(0, 0, 0)`, metres.
    pub origin: Vec3,
    /// Packed `[T_c, u, v, w]` half-float bit patterns (`u16`), length `nx * ny * nz`.
    pub cells: Vec<[u16; 4]>,
}

impl PackedMediumClipmapF16 {
    /// Exact payload size in bytes (`cells.len() * 8`, equals `2 097 152` bytes for `64^3`).
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.cells.len() * 8
    }
}

/// World-snapped, listener-centred `(T, u)` medium clipmap resampled from `MacGrid` or an analytic
/// flow function (`docs/research/audio.md` §5.1).
#[derive(Clone, Debug, PartialEq)]
pub struct MediumClipmap {
    dims: [usize; 3],
    cell_size_m: f64,
    origin: Vec3,
    ambient_temperature_c: f64,
    temperature_c: Vec<f64>,
    wind_m_s: Vec<Vec3>,
    max_wind_speed_m_s: f64,
    max_temp_deviation_c: f64,
    max_gradient_s: f64,
}

impl MediumClipmap {
    /// Computes the world-snapped minimum corner `origin` that centres `dims` on `listener_pos`.
    #[must_use]
    pub fn snapped_origin(listener_pos: Vec3, dims: [usize; 3], cell_size_m: f64) -> Vec3 {
        let snap = |coord: f64, n: usize| -> f64 {
            let safe = if coord.is_finite() { coord } else { 0.0 };
            let cell = portable_floor_i64(safe / cell_size_m);
            let origin_cell = cell - ((n / 2) as i64);
            (origin_cell as f64) * cell_size_m
        };
        Vec3::new(snap(listener_pos.x, dims[0]), snap(listener_pos.y, dims[1]), snap(listener_pos.z, dims[2]))
    }

    /// Constructs a uniform quiescent clipmap (`T = config.ambient_temperature_c`, `u = 0`).
    ///
    /// # Errors
    /// Propagates [`AudioError`] from [`MediumClipmapConfig::validate`].
    pub fn uniform(listener_pos: Vec3, config: MediumClipmapConfig) -> Result<Self, AudioError> {
        let total = config.validate()?;
        let origin = Self::snapped_origin(listener_pos, config.dims, config.cell_size_m);
        Ok(Self {
            dims: config.dims,
            cell_size_m: config.cell_size_m,
            origin,
            ambient_temperature_c: config.ambient_temperature_c,
            temperature_c: vec![config.ambient_temperature_c; total],
            wind_m_s: vec![Vec3::ZERO; total],
            max_wind_speed_m_s: 0.0,
            max_temp_deviation_c: 0.0,
            max_gradient_s: 0.0,
        })
    }

    /// Builds a world-snapped, listener-centred clipmap by evaluating `sampler(cell_centre_m) ->
    /// (temperature_c, wind_m_s)` at each cell centre.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if `config` is invalid or any sampled field value
    /// is non-finite or outside `[MIN_AIR_TEMPERATURE_C, MAX_AIR_TEMPERATURE_C]`.
    pub fn from_fn(
        listener_pos: Vec3,
        config: MediumClipmapConfig,
        sampler: impl Fn(Vec3) -> (f64, Vec3),
    ) -> Result<Self, AudioError> {
        let total = config.validate()?;
        let origin = Self::snapped_origin(listener_pos, config.dims, config.cell_size_m);
        let [nx, ny, nz] = config.dims;
        let h = config.cell_size_m;
        let mut temperature_c = Vec::with_capacity(total);
        let mut wind_m_s = Vec::with_capacity(total);
        let mut max_wind_sq = 0.0_f64;
        let mut max_temp_dev = 0.0_f64;

        for k in 0..nz {
            let z = origin.z + ((k as f64) + 0.5) * h;
            for j in 0..ny {
                let y = origin.y + ((j as f64) + 0.5) * h;
                for i in 0..nx {
                    let x = origin.x + ((i as f64) + 0.5) * h;
                    let (t_c, vel) = sampler(Vec3::new(x, y, z));
                    let _ = sound_speed_from_temperature_c(t_c)?;
                    if !vel.x.is_finite() || !vel.y.is_finite() || !vel.z.is_finite() {
                        return Err(AudioError::InvalidAirMedium { field: "wind_m_s", value: vel.length() });
                    }
                    max_wind_sq = max_wind_sq.max(vel.dot(vel));
                    max_temp_dev = max_temp_dev.max((t_c - config.ambient_temperature_c).abs());
                    temperature_c.push(t_c);
                    wind_m_s.push(vel);
                }
            }
        }

        let max_gradient_s = compute_clipmap_max_gradient([nx, ny, nz], h, &temperature_c, &wind_m_s);
        Ok(Self {
            dims: config.dims,
            cell_size_m: h,
            origin,
            ambient_temperature_c: config.ambient_temperature_c,
            temperature_c,
            wind_m_s,
            max_wind_speed_m_s: max_wind_sq.sqrt(),
            max_temp_deviation_c: max_temp_dev,
            max_gradient_s,
        })
    }

    /// Resamples `(theta, u, v, w)` directly from an `S8` air-solver [`MacGrid`] into a
    /// world-snapped, listener-centred [`MediumClipmap`].
    ///
    /// # Errors
    /// Propagates [`AudioError`] if `config` is invalid or `grid` contains non-finite values or
    /// temperatures outside `[MIN_AIR_TEMPERATURE_C, MAX_AIR_TEMPERATURE_C]`.
    pub fn from_mac_grid<T: FluidScalar>(
        grid: &MacGrid<T>,
        listener_pos: Vec3,
        config: MediumClipmapConfig,
    ) -> Result<Self, AudioError> {
        Self::from_fn(listener_pos, config, |pos| {
            grid.sample_medium_trilinear(pos, config.ambient_temperature_c)
        })
    }

    /// Packs this clipmap into compact IEEE-754 `f16` (`[T_c, u, v, w]`) cells (`2 MB` at `64^3`).
    #[must_use]
    pub fn to_f16_packed(&self) -> PackedMediumClipmapF16 {
        let cells = self
            .temperature_c
            .iter()
            .zip(self.wind_m_s.iter())
            .map(|(&t, &u)| {
                [
                    f32_to_f16_bits(t as f32),
                    f32_to_f16_bits(u.x as f32),
                    f32_to_f16_bits(u.y as f32),
                    f32_to_f16_bits(u.z as f32),
                ]
            })
            .collect();
        PackedMediumClipmapF16 { dims: self.dims, cell_size_m: self.cell_size_m, origin: self.origin, cells }
    }

    /// Unpacks a [`PackedMediumClipmapF16`] back into an interpolatable [`MediumClipmap`].
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if dimensions or decoded values are invalid.
    pub fn from_f16_packed(
        packed: &PackedMediumClipmapF16,
        ambient_temperature_c: f64,
    ) -> Result<Self, AudioError> {
        let cfg =
            MediumClipmapConfig { dims: packed.dims, cell_size_m: packed.cell_size_m, ambient_temperature_c };
        let total = cfg.validate()?;
        if !packed.origin.x.is_finite() || !packed.origin.y.is_finite() || !packed.origin.z.is_finite() {
            return Err(AudioError::InvalidAirMedium { field: "packed_origin", value: f64::NAN });
        }
        if packed.cells.len() != total {
            return Err(AudioError::InvalidAirMedium {
                field: "packed_cells",
                value: packed.cells.len() as f64,
            });
        }
        let mut temperature_c = Vec::with_capacity(total);
        let mut wind_m_s = Vec::with_capacity(total);
        let mut max_wind_sq = 0.0_f64;
        let mut max_temp_dev = 0.0_f64;
        for c in &packed.cells {
            let t = f64::from(f16_bits_to_f32(c[0]));
            let _ = sound_speed_from_temperature_c(t)?;
            let vel = Vec3::new(
                f64::from(f16_bits_to_f32(c[1])),
                f64::from(f16_bits_to_f32(c[2])),
                f64::from(f16_bits_to_f32(c[3])),
            );
            if !vel.x.is_finite() || !vel.y.is_finite() || !vel.z.is_finite() {
                return Err(AudioError::InvalidAirMedium { field: "wind_m_s", value: f64::NAN });
            }
            max_wind_sq = max_wind_sq.max(vel.dot(vel));
            max_temp_dev = max_temp_dev.max((t - ambient_temperature_c).abs());
            temperature_c.push(t);
            wind_m_s.push(vel);
        }
        let max_gradient_s =
            compute_clipmap_max_gradient(packed.dims, packed.cell_size_m, &temperature_c, &wind_m_s);
        Ok(Self {
            dims: packed.dims,
            cell_size_m: packed.cell_size_m,
            origin: packed.origin,
            ambient_temperature_c,
            temperature_c,
            wind_m_s,
            max_wind_speed_m_s: max_wind_sq.sqrt(),
            max_temp_deviation_c: max_temp_dev,
            max_gradient_s,
        })
    }

    /// Grid dimensions `[nx, ny, nz]`.
    #[must_use]
    pub const fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Cell spacing, metres.
    #[must_use]
    pub const fn cell_size_m(&self) -> f64 {
        self.cell_size_m
    }

    /// World-snapped minimum corner of cell `(0, 0, 0)`, metres.
    #[must_use]
    pub const fn origin(&self) -> Vec3 {
        self.origin
    }

    /// Reference ambient temperature, `°C`.
    #[must_use]
    pub const fn ambient_temperature_c(&self) -> f64 {
        self.ambient_temperature_c
    }

    /// Maximum wind speed across all clipmap cells, `m/s`.
    #[must_use]
    pub const fn max_wind_speed_m_s(&self) -> f64 {
        self.max_wind_speed_m_s
    }

    /// Maximum `|T - ambient_temperature_c|` across all clipmap cells, `°C`.
    #[must_use]
    pub const fn max_temp_deviation_c(&self) -> f64 {
        self.max_temp_deviation_c
    }

    /// Maximum spatial gradient magnitude across `grad(c)` and `grad(u)`, `1/s`.
    #[must_use]
    pub const fn max_gradient_s(&self) -> f64 {
        self.max_gradient_s
    }

    /// Returns `true` when every cell has `T == reference_temp_c` and `u == 0`.
    #[must_use]
    pub fn is_uniform_quiescent(&self, reference_temp_c: f64) -> bool {
        self.max_wind_speed_m_s == 0.0
            && self.max_gradient_s == 0.0
            && self.max_temp_deviation_c == 0.0
            && self.ambient_temperature_c == reference_temp_c
    }

    /// World-space centre of cell `(i, j, k)`.
    #[must_use]
    pub fn cell_centre(&self, i: usize, j: usize, k: usize) -> Vec3 {
        Vec3::new(
            self.origin.x + ((i as f64) + 0.5) * self.cell_size_m,
            self.origin.y + ((j as f64) + 0.5) * self.cell_size_m,
            self.origin.z + ((k as f64) + 0.5) * self.cell_size_m,
        )
    }

    #[inline]
    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.dims[1] + j) * self.dims[0] + i
    }

    /// Trilinearly interpolates `(T, u)` and analytic trilinear spatial gradients `(grad c, grad u)`
    /// at world position `pos`, clamping outside the clipmap domain.
    #[must_use]
    pub fn sample(&self, pos: Vec3) -> MediumSample {
        if !pos.x.is_finite() || !pos.y.is_finite() || !pos.z.is_finite() {
            let (c, _) = sound_speed_and_derivative_from_temperature_c(self.ambient_temperature_c);
            return MediumSample {
                temperature_c: self.ambient_temperature_c,
                sound_speed_m_s: c,
                wind_m_s: Vec3::ZERO,
                grad_sound_speed: Vec3::ZERO,
                grad_wind: [[0.0; 3]; 3],
            };
        }
        let inv_h = 1.0 / self.cell_size_m;
        let gx = (pos.x - self.origin.x) * inv_h - 0.5;
        let gy = (pos.y - self.origin.y) * inv_h - 0.5;
        let gz = (pos.z - self.origin.z) * inv_h - 0.5;

        let (i0, i1, fx, clamp_x) = clip_bracket(gx, self.dims[0]);
        let (j0, j1, fy, clamp_y) = clip_bracket(gy, self.dims[1]);
        let (k0, k1, fz, clamp_z) = clip_bracket(gz, self.dims[2]);

        let inv_dx = if i1 == i0 || clamp_x { 0.0 } else { inv_h };
        let inv_dy = if j1 == j0 || clamp_y { 0.0 } else { inv_h };
        let inv_dz = if k1 == k0 || clamp_z { 0.0 } else { inv_h };

        let c000 = self.idx(i0, j0, k0);
        let c100 = self.idx(i1, j0, k0);
        let c010 = self.idx(i0, j1, k0);
        let c110 = self.idx(i1, j1, k0);
        let c001 = self.idx(i0, j0, k1);
        let c101 = self.idx(i1, j0, k1);
        let c011 = self.idx(i0, j1, k1);
        let c111 = self.idx(i1, j1, k1);

        let (t_c, grad_t) = trilinear_val_and_grad(
            [
                self.temperature_c[c000],
                self.temperature_c[c100],
                self.temperature_c[c010],
                self.temperature_c[c110],
                self.temperature_c[c001],
                self.temperature_c[c101],
                self.temperature_c[c011],
                self.temperature_c[c111],
            ],
            fx,
            fy,
            fz,
            inv_dx,
            inv_dy,
            inv_dz,
        );
        let (c, dc_dt) = sound_speed_and_derivative_from_temperature_c(t_c);
        let grad_c = Vec3::new(grad_t[0] * dc_dt, grad_t[1] * dc_dt, grad_t[2] * dc_dt);

        let (ux, gux) = trilinear_val_and_grad(
            [
                self.wind_m_s[c000].x,
                self.wind_m_s[c100].x,
                self.wind_m_s[c010].x,
                self.wind_m_s[c110].x,
                self.wind_m_s[c001].x,
                self.wind_m_s[c101].x,
                self.wind_m_s[c011].x,
                self.wind_m_s[c111].x,
            ],
            fx,
            fy,
            fz,
            inv_dx,
            inv_dy,
            inv_dz,
        );
        let (uy, guy) = trilinear_val_and_grad(
            [
                self.wind_m_s[c000].y,
                self.wind_m_s[c100].y,
                self.wind_m_s[c010].y,
                self.wind_m_s[c110].y,
                self.wind_m_s[c001].y,
                self.wind_m_s[c101].y,
                self.wind_m_s[c011].y,
                self.wind_m_s[c111].y,
            ],
            fx,
            fy,
            fz,
            inv_dx,
            inv_dy,
            inv_dz,
        );
        let (uz, guz) = trilinear_val_and_grad(
            [
                self.wind_m_s[c000].z,
                self.wind_m_s[c100].z,
                self.wind_m_s[c010].z,
                self.wind_m_s[c110].z,
                self.wind_m_s[c001].z,
                self.wind_m_s[c101].z,
                self.wind_m_s[c011].z,
                self.wind_m_s[c111].z,
            ],
            fx,
            fy,
            fz,
            inv_dx,
            inv_dy,
            inv_dz,
        );

        MediumSample {
            temperature_c: t_c,
            sound_speed_m_s: c,
            wind_m_s: Vec3::new(ux, uy, uz),
            grad_sound_speed: grad_c,
            grad_wind: [gux, guy, guz],
        }
    }
}

/// Analytic gradient profiles for exact `SA-13` verification and closed-form comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnalyticMediumProfile {
    /// Uniform quiescent or uniformly translating medium (`grad(c) = 0`, `grad(u) = 0`).
    Uniform {
        /// Constant air temperature, `°C`.
        temperature_c: f64,
        /// Constant background wind velocity, `m/s`.
        wind_m_s: Vec3,
    },
    /// Exact linear sound-speed profile `c(x) = base_c_m_s + grad_c_s · (x - ref_pos)`, zero wind
    /// (`SA-13` circular-arc verification).
    LinearSoundSpeed {
        /// Sound speed at `ref_pos`, `m/s`.
        base_c_m_s: f64,
        /// Constant spatial sound-speed gradient `grad(c)`, `1/s`.
        grad_c_s: Vec3,
        /// Reference position, metres.
        ref_pos: Vec3,
    },
    /// Linear temperature `T(x) = base_temp_c + grad_temp · (x - ref_pos)` with exact `c(T)` and
    /// linear wind profile `u(x) = base_wind + wind_jacobian * (x - ref_pos)`.
    LinearTemperatureAndWind {
        /// Temperature at `ref_pos`, `°C`.
        base_temp_c: f64,
        /// Spatial temperature gradient `grad(T)`, `K/m`.
        grad_temp_c_per_m: Vec3,
        /// Wind velocity at `ref_pos`, `m/s`.
        base_wind_m_s: Vec3,
        /// Velocity Jacobian `wind_jacobian[j][i] = d(u_j) / d(x_i)`, `1/s`.
        wind_jacobian: [[f64; 3]; 3],
        /// Reference position, metres.
        ref_pos: Vec3,
    },
}

impl AnalyticMediumProfile {
    /// Evaluates the exact analytical medium state and spatial derivatives at `pos`.
    #[must_use]
    pub fn sample(&self, pos: Vec3) -> MediumSample {
        match *self {
            Self::Uniform { temperature_c, wind_m_s } => {
                let (c, _) = sound_speed_and_derivative_from_temperature_c(temperature_c);
                MediumSample {
                    temperature_c,
                    sound_speed_m_s: c,
                    wind_m_s,
                    grad_sound_speed: Vec3::ZERO,
                    grad_wind: [[0.0; 3]; 3],
                }
            }
            Self::LinearSoundSpeed { base_c_m_s, grad_c_s, ref_pos } => {
                let d = pos - ref_pos;
                let raw_c = base_c_m_s + grad_c_s.dot(d);
                let c = raw_c.clamp(1.0, 1.0e5);
                let grad = if (1.0..=1.0e5).contains(&raw_c) { grad_c_s } else { Vec3::ZERO };
                // Inverse of c = 331.3 * sqrt(1 + T/273.15).
                let ratio = c / C0_AT_ZERO_C_M_S;
                let t_c = ZERO_C_K * (ratio * ratio - 1.0);
                MediumSample {
                    temperature_c: t_c,
                    sound_speed_m_s: c,
                    wind_m_s: Vec3::ZERO,
                    grad_sound_speed: grad,
                    grad_wind: [[0.0; 3]; 3],
                }
            }
            Self::LinearTemperatureAndWind {
                base_temp_c,
                grad_temp_c_per_m,
                base_wind_m_s,
                wind_jacobian,
                ref_pos,
            } => {
                let d = pos - ref_pos;
                let raw_t = base_temp_c + grad_temp_c_per_m.dot(d);
                let t_c = raw_t.clamp(MIN_AIR_TEMPERATURE_C, MAX_AIR_TEMPERATURE_C);
                let (c, dc_dt) = sound_speed_and_derivative_from_temperature_c(t_c);
                let grad_c = if (MIN_AIR_TEMPERATURE_C..=MAX_AIR_TEMPERATURE_C).contains(&raw_t) {
                    Vec3::new(
                        grad_temp_c_per_m.x * dc_dt,
                        grad_temp_c_per_m.y * dc_dt,
                        grad_temp_c_per_m.z * dc_dt,
                    )
                } else {
                    Vec3::ZERO
                };
                let wind = Vec3::new(
                    base_wind_m_s.x
                        + wind_jacobian[0][0] * d.x
                        + wind_jacobian[0][1] * d.y
                        + wind_jacobian[0][2] * d.z,
                    base_wind_m_s.y
                        + wind_jacobian[1][0] * d.x
                        + wind_jacobian[1][1] * d.y
                        + wind_jacobian[1][2] * d.z,
                    base_wind_m_s.z
                        + wind_jacobian[2][0] * d.x
                        + wind_jacobian[2][1] * d.y
                        + wind_jacobian[2][2] * d.z,
                );
                MediumSample {
                    temperature_c: t_c,
                    sound_speed_m_s: c,
                    wind_m_s: wind,
                    grad_sound_speed: grad_c,
                    grad_wind: wind_jacobian,
                }
            }
        }
    }

    /// Maximum gradient magnitude, `1/s`.
    #[must_use]
    pub fn max_gradient_s(&self) -> f64 {
        match *self {
            Self::Uniform { .. } => 0.0,
            Self::LinearSoundSpeed { grad_c_s, .. } => {
                grad_c_s.x.abs().max(grad_c_s.y.abs()).max(grad_c_s.z.abs())
            }
            Self::LinearTemperatureAndWind { base_temp_c, grad_temp_c_per_m, wind_jacobian, .. } => {
                let (_, dc_dt) = sound_speed_and_derivative_from_temperature_c(base_temp_c);
                let mut m = (grad_temp_c_per_m.x.abs() * dc_dt)
                    .max(grad_temp_c_per_m.y.abs() * dc_dt)
                    .max(grad_temp_c_per_m.z.abs() * dc_dt);
                for row in &wind_jacobian {
                    for &v in row {
                        m = m.max(v.abs());
                    }
                }
                m
            }
        }
    }

    /// Returns `true` when this profile is uniform at `reference_temp_c` with zero wind.
    #[must_use]
    pub fn is_uniform_quiescent(&self, reference_temp_c: f64) -> bool {
        match *self {
            Self::Uniform { temperature_c, wind_m_s } => {
                temperature_c == reference_temp_c && wind_m_s == Vec3::ZERO
            }
            Self::LinearSoundSpeed { base_c_m_s, grad_c_s, .. } => {
                let (ref_c, _) = sound_speed_and_derivative_from_temperature_c(reference_temp_c);
                grad_c_s == Vec3::ZERO && base_c_m_s == ref_c
            }
            Self::LinearTemperatureAndWind {
                base_temp_c,
                grad_temp_c_per_m,
                base_wind_m_s,
                wind_jacobian,
                ..
            } => {
                base_temp_c == reference_temp_c
                    && grad_temp_c_per_m == Vec3::ZERO
                    && base_wind_m_s == Vec3::ZERO
                    && wind_jacobian == [[0.0; 3]; 3]
            }
        }
    }
}

/// Heterogeneous acoustic medium source (`(T, u)` clipmap or analytic verification profile).
#[derive(Clone, Debug, PartialEq)]
pub enum AcousticMediumField {
    /// Resampled listener-centred `(T, u)` voxel clipmap.
    Clipmap(Arc<MediumClipmap>),
    /// Analytic `(T, u)` / `c(x)` gradient profile.
    Analytic(AnalyticMediumProfile),
}

impl AcousticMediumField {
    /// Samples temperature, sound speed, wind velocity, and spatial gradients at `pos`.
    #[must_use]
    pub fn sample(&self, pos: Vec3) -> MediumSample {
        match self {
            Self::Clipmap(c) => c.sample(pos),
            Self::Analytic(a) => a.sample(pos),
        }
    }

    /// Maximum spatial gradient magnitude across this medium, `1/s`.
    #[must_use]
    pub fn max_gradient_s(&self) -> f64 {
        match self {
            Self::Clipmap(c) => c.max_gradient_s(),
            Self::Analytic(a) => a.max_gradient_s(),
        }
    }

    /// Returns `true` when the field is uniform at `reference_temp_c` with zero wind.
    #[must_use]
    pub fn is_uniform_quiescent(&self, reference_temp_c: f64) -> bool {
        match self {
            Self::Clipmap(c) => c.is_uniform_quiescent(reference_temp_c),
            Self::Analytic(a) => a.is_uniform_quiescent(reference_temp_c),
        }
    }
}

/// Control-arm selector for `SA-13` curved geometric-acoustics verification and falsification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CurvedRayControl {
    /// Production Pierce / Hamiltonian eikonal equations:
    /// `dx/dt = c n_hat + u`, `dp/dt = -|p| grad(c) - (grad u)^T p`.
    #[default]
    Nominal,
    /// Failing control 1 (`SA-13`): unrefracted straight ray (`dp/dt = 0`, `u = 0`), missing by
    /// `~69 m` after `300 m` at `g = 0.5 s^-1`.
    StraightRayControl,
    /// Failing control 2 (`SA-13`): reversed Snell bending sign (`dp/dt = +|p| grad(c) + (grad u)^T p`).
    FlippedSnellSignControl,
    /// Failing control 3 (`SA-13`): injects a tiny non-zero residue (`1e-6`) when medium coupling is
    /// supposedly switched off.
    NonZeroOffResidueControl,
}

/// Configuration for [`crate::DirectModel`] atmospheric medium coupling (`SA-13`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediumCouplingConfig {
    /// Master toggle (`false` default: strictly bit-identical to uncoupled straight-ray tracing).
    pub enabled: bool,
    /// Minimum source–listener chord distance before curved RK4 tracing engages, metres
    /// (`100.0 m` default per `docs/research/audio.md` §5.1; set `0.0 m` to test shorter paths).
    pub min_distance_m: f64,
    /// Minimum medium gradient magnitude `|grad|` (`1/s`) required to invoke curved tracing, `1/s`.
    pub gradient_threshold_s: f64,
    /// RK4 spatial step size, metres (`0.25 m` default).
    pub step_m: f64,
    /// Optional ground plane height `z <= ground_z_m` for terrain shadow-zone detection.
    pub ground_z_m: Option<f64>,
    /// Control-arm selector (`Nominal` in production).
    pub control: CurvedRayControl,
}

impl Default for MediumCouplingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_distance_m: DEFAULT_MIN_CURVED_DISTANCE_M,
            gradient_threshold_s: DEFAULT_CURVED_GRADIENT_THRESHOLD_S,
            step_m: DEFAULT_CURVED_STEP_M,
            ground_z_m: None,
            control: CurvedRayControl::Nominal,
        }
    }
}

impl MediumCouplingConfig {
    /// Validates step size, distance threshold, and gradient threshold.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any scalar is negative or non-finite.
    pub fn validate(&self) -> Result<(), AudioError> {
        if !(self.min_distance_m.is_finite() && self.min_distance_m >= 0.0) {
            return Err(AudioError::InvalidAirMedium {
                field: "medium_min_distance_m",
                value: self.min_distance_m,
            });
        }
        if !(self.gradient_threshold_s.is_finite() && self.gradient_threshold_s >= 0.0) {
            return Err(AudioError::InvalidAirMedium {
                field: "medium_gradient_threshold_s",
                value: self.gradient_threshold_s,
            });
        }
        if !(self.step_m.is_finite() && (0.01..=10.0).contains(&self.step_m)) {
            return Err(AudioError::InvalidAirMedium { field: "medium_step_m", value: self.step_m });
        }
        if let Some(gz) = self.ground_z_m
            && !gz.is_finite()
        {
            return Err(AudioError::InvalidAirMedium { field: "medium_ground_z_m", value: gz });
        }
        Ok(())
    }

    /// Converts to [`CurvedRayConfig`] with `max_distance_m`.
    #[must_use]
    pub const fn ray_config(&self, max_distance_m: f64) -> CurvedRayConfig {
        CurvedRayConfig {
            step_m: self.step_m,
            max_distance_m,
            max_steps: MAX_CURVED_RAY_STEPS,
            ground_z_m: self.ground_z_m,
            control: self.control,
        }
    }
}

/// Configuration for standalone curved RK4 ray integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvedRayConfig {
    /// Nominal spatial step size `h`, metres (`0.25 m` default).
    pub step_m: f64,
    /// Maximum integrated arc length before termination, metres (`2 000.0 m` default).
    pub max_distance_m: f64,
    /// Maximum RK4 steps (`<= MAX_CURVED_RAY_STEPS`).
    pub max_steps: usize,
    /// Optional flat ground plane `z <= ground_z_m` terminating downward rays.
    pub ground_z_m: Option<f64>,
    /// Control-arm selector (`Nominal` in production).
    pub control: CurvedRayControl,
}

impl Default for CurvedRayConfig {
    fn default() -> Self {
        Self {
            step_m: DEFAULT_CURVED_STEP_M,
            max_distance_m: 2_000.0,
            max_steps: 16_384,
            ground_z_m: None,
            control: CurvedRayControl::Nominal,
        }
    }
}

impl CurvedRayConfig {
    /// Validates step size, distance cap, and step cap.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any bound is violated.
    pub fn validate(&self) -> Result<(), AudioError> {
        if !(self.step_m.is_finite() && (0.005..=10.0).contains(&self.step_m)) {
            return Err(AudioError::InvalidAirMedium { field: "step_m", value: self.step_m });
        }
        if !(self.max_distance_m.is_finite() && self.max_distance_m > 0.0) {
            return Err(AudioError::InvalidAirMedium { field: "max_distance_m", value: self.max_distance_m });
        }
        if self.max_steps == 0 || self.max_steps > MAX_CURVED_RAY_STEPS {
            return Err(AudioError::InvalidAirMedium { field: "max_steps", value: self.max_steps as f64 });
        }
        Ok(())
    }
}

/// Instantaneous Hamiltonian state along a curved acoustic ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvedRayState {
    /// World position `x(t)`, metres.
    pub pos: Vec3,
    /// Eikonal slowness vector `p(t) = grad(tau)`, `s/m`.
    pub slowness: Vec3,
    /// Accumulated acoustic travel time `t`, seconds.
    pub time_s: f64,
    /// Integrated spatial path length, metres.
    pub path_length_m: f64,
    /// Unit wave-normal vector `n_hat = p / |p|`.
    pub unit_normal: Vec3,
    /// Eikonal Hamiltonian value `H(x, p) = c(x) |p| + u(x) · p` (invariantly `1.0`).
    pub hamiltonian: f64,
}

/// Reason a curved ray trace terminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvedRayStopReason {
    /// Reached target x-plane or receiver plane.
    TargetPlaneReached,
    /// Reached configured `max_distance_m`.
    MaxDistanceReached,
    /// Intersected configured `ground_z_m` plane.
    GroundHit,
    /// Intersected static or dynamic voxel matter in [`AcousticWorld`].
    VoxelHit,
    /// Reached `max_steps` or non-finite state.
    MaxStepsReached,
}

/// Result of tracing one curved geometric-acoustics RK4 ray.
#[derive(Clone, Debug, PartialEq)]
pub struct CurvedRayTrace {
    /// Final state `(x, p, t, s, n_hat, H)`.
    pub final_state: CurvedRayState,
    /// Initial launch wave-normal unit vector.
    pub launch_normal: Vec3,
    /// Termination reason.
    pub stop_reason: CurvedRayStopReason,
    /// Number of RK4 steps executed.
    pub steps: usize,
    /// Maximum `|H(x, p) - 1.0|` observed across all steps.
    pub max_hamiltonian_drift: f64,
    /// Minimum `z` coordinate observed along the trace, metres.
    pub min_z_m: f64,
    /// Maximum `z` coordinate observed along the trace, metres.
    pub max_z_m: f64,
}

/// Converged curved two-point acoustic eigenray from source to listener.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvedEigenray {
    /// Integrated travel time `tau` along the curved trajectory, seconds.
    pub travel_time_s: f64,
    /// Integrated curved path length, metres.
    pub path_length_m: f64,
    /// Launch wave-normal unit vector at the source.
    pub launch_dir: Vec3,
    /// Arrival wave-normal unit vector at the listener (pointing along propagation).
    pub arrival_dir: Vec3,
    /// Unit vector from listener back toward the apparent acoustic arrival direction (`-arrival_dir`).
    pub direction_to_source: Vec3,
    /// Terminal miss distance at the listener plane, metres.
    pub miss_m: f64,
    /// Shooting iterations used to converge.
    pub iterations: usize,
    /// Total RK4 steps on the final converged ray.
    pub rk4_steps: usize,
}

/// Outcome of two-point curved acoustic eigenray shooting (`solve_curved_eigenray_outcome`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EigenrayOutcome {
    /// Converged to an unobstructed curved eigenray within tolerance.
    Converged(CurvedEigenray),
    /// No unobstructed refracted ray can reach the listener (refractive shadow zone or missed
    /// convergence).
    Shadowed,
    /// A curved ray reached the listener plane but intersected solid voxels or ground terrain.
    Blocked,
    /// Degenerate endpoints (`source == listener`) or step/distance budget exhausted without a hit;
    /// callers should fall back to straight-line direct geometry rather than silencing the source.
    OutOfRange,
}

#[inline]
fn eikonal_rhs(medium: &AcousticMediumField, pos: Vec3, p: Vec3, control: CurvedRayControl) -> (Vec3, Vec3) {
    let sample = medium.sample(pos);
    let p_mag = p.length();
    if p_mag <= 1.0e-18 || !p_mag.is_finite() {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    let n_hat = p * (1.0 / p_mag);
    match control {
        CurvedRayControl::Nominal | CurvedRayControl::NonZeroOffResidueControl => {
            let dx_dt = n_hat * sample.sound_speed_m_s + sample.wind_m_s;
            let grad_u_t_p = sample.grad_wind_transpose_mul(p);
            let dp_dt = -(sample.grad_sound_speed * p_mag + grad_u_t_p);
            (dx_dt, dp_dt)
        }
        CurvedRayControl::StraightRayControl => (n_hat * sample.sound_speed_m_s, Vec3::ZERO),
        CurvedRayControl::FlippedSnellSignControl => {
            let dx_dt = n_hat * sample.sound_speed_m_s + sample.wind_m_s;
            let grad_u_t_p = sample.grad_wind_transpose_mul(p);
            let dp_dt = sample.grad_sound_speed * p_mag + grad_u_t_p;
            (dx_dt, dp_dt)
        }
    }
}

#[inline]
fn rk4_advance(
    medium: &AcousticMediumField,
    pos: Vec3,
    p: Vec3,
    dt: f64,
    control: CurvedRayControl,
) -> (Vec3, Vec3) {
    let half_dt = 0.5 * dt;
    let (kx1, kp1) = eikonal_rhs(medium, pos, p, control);
    let (kx2, kp2) = eikonal_rhs(medium, pos + kx1 * half_dt, p + kp1 * half_dt, control);
    let (kx3, kp3) = eikonal_rhs(medium, pos + kx2 * half_dt, p + kp2 * half_dt, control);
    let (kx4, kp4) = eikonal_rhs(medium, pos + kx3 * dt, p + kp3 * dt, control);
    let sixth = dt / 6.0;
    let next_pos = pos + (kx1 + kx2 * 2.0 + kx3 * 2.0 + kx4) * sixth;
    let next_p = p + (kp1 + kp2 * 2.0 + kp3 * 2.0 + kp4) * sixth;
    (next_pos, next_p)
}

#[inline]
fn make_state(
    medium: &AcousticMediumField,
    pos: Vec3,
    p: Vec3,
    time_s: f64,
    path_length_m: f64,
) -> CurvedRayState {
    let s = medium.sample(pos);
    let p_mag = p.length();
    let unit_normal = if p_mag > 1.0e-18 { p * (1.0 / p_mag) } else { Vec3::ZERO };
    let hamiltonian = s.sound_speed_m_s * p_mag + s.wind_m_s.dot(p);
    CurvedRayState { pos, slowness: p, time_s, path_length_m, unit_normal, hamiltonian }
}

fn init_slowness(medium: &AcousticMediumField, start_pos: Vec3, launch_dir: Vec3) -> Vec3 {
    let n0 = launch_dir.normalised();
    let s0 = medium.sample(start_pos);
    let ray_speed = (s0.sound_speed_m_s + s0.wind_m_s.dot(n0)).max(1.0);
    n0 * (1.0 / ray_speed)
}

/// Traces a curved acoustic ray with RK4 from `start_pos` along `launch_dir` up to
/// `config.max_distance_m` (or ground hit).
///
/// # Errors
/// Returns [`AudioError::InvalidAirMedium`] if `config` fails validation or `launch_dir` is zero.
pub fn trace_curved_ray(
    medium: &AcousticMediumField,
    start_pos: Vec3,
    launch_dir: Vec3,
    config: &CurvedRayConfig,
) -> Result<CurvedRayTrace, AudioError> {
    config.validate()?;
    let n0 = launch_dir.normalised();
    if n0 == Vec3::ZERO {
        return Err(AudioError::InvalidAirMedium { field: "launch_dir", value: 0.0 });
    }
    let p0 = init_slowness(medium, start_pos, n0);
    let mut pos = start_pos;
    let mut p = p0;
    let mut time_s = 0.0;
    let mut path_len = 0.0;
    let mut min_z = pos.z;
    let mut max_z = pos.z;
    let mut max_drift = 0.0_f64;
    let mut stop_reason = CurvedRayStopReason::MaxStepsReached;
    let mut steps = 0usize;

    for step in 0..config.max_steps {
        let s_here = medium.sample(pos);
        let c_here = s_here.sound_speed_m_s.max(1.0);
        let rem_dist = config.max_distance_m - path_len;
        if rem_dist <= 1.0e-12 {
            stop_reason = CurvedRayStopReason::MaxDistanceReached;
            break;
        }
        let ds_nom = config.step_m.min(rem_dist);
        let dt = ds_nom / c_here;
        let (next_pos, next_p) = rk4_advance(medium, pos, p, dt, config.control);
        let seg = next_pos - pos;
        let seg_len = seg.length();
        let next_p_mag = next_p.length();
        if !seg_len.is_finite() || !next_p_mag.is_finite() || next_p_mag <= 1.0e-18 {
            stop_reason = CurvedRayStopReason::MaxStepsReached;
            break;
        }

        if let Some(gz) = config.ground_z_m
            && pos.z >= gz
            && next_pos.z < gz
        {
            let frac = ((pos.z - gz) / (pos.z - next_pos.z)).clamp(0.0, 1.0);
            let dt_hit = dt * frac;
            let (hit_pos, hit_p) = rk4_advance(medium, pos, p, dt_hit, config.control);
            path_len += (hit_pos - pos).length();
            time_s += dt_hit;
            pos = hit_pos;
            p = hit_p;
            min_z = min_z.min(pos.z);
            max_z = max_z.max(pos.z);
            steps = step + 1;
            stop_reason = CurvedRayStopReason::GroundHit;
            break;
        }

        pos = next_pos;
        p = next_p;
        time_s += dt;
        path_len += seg_len;
        min_z = min_z.min(pos.z);
        max_z = max_z.max(pos.z);
        steps = step + 1;
        let st = make_state(medium, pos, p, time_s, path_len);
        max_drift = max_drift.max((st.hamiltonian - 1.0).abs());
    }

    let final_state = make_state(medium, pos, p, time_s, path_len);
    Ok(CurvedRayTrace {
        final_state,
        launch_normal: n0,
        stop_reason,
        steps,
        max_hamiltonian_drift: max_drift,
        min_z_m: min_z,
        max_z_m: max_z,
    })
}

/// Traces a curved RK4 ray until it crosses the plane `pos · plane_normal = target_coord`, using a
/// safeguarded Newton-refined fractional final RK4 step so the terminal point lies on the plane
/// to `< 1e-13 m`.
///
/// # Errors
/// Returns [`AudioError::InvalidAirMedium`] if `config` fails validation or directions are zero.
pub fn trace_curved_ray_to_plane(
    medium: &AcousticMediumField,
    start_pos: Vec3,
    launch_dir: Vec3,
    plane_point: Vec3,
    plane_normal: Vec3,
    config: &CurvedRayConfig,
) -> Result<CurvedRayTrace, AudioError> {
    config.validate()?;
    let n0 = launch_dir.normalised();
    let p_norm = plane_normal.normalised();
    if n0 == Vec3::ZERO || p_norm == Vec3::ZERO {
        return Err(AudioError::InvalidAirMedium { field: "launch_dir", value: 0.0 });
    }
    let p0 = init_slowness(medium, start_pos, n0);
    let mut pos = start_pos;
    let mut p = p0;
    let mut time_s = 0.0;
    let mut path_len = 0.0;
    let mut min_z = pos.z;
    let mut max_z = pos.z;
    let mut max_drift = 0.0_f64;
    let mut stop_reason = CurvedRayStopReason::MaxStepsReached;
    let mut steps = 0usize;

    let signed_dist = |pt: Vec3| -> f64 { (pt - plane_point).dot(p_norm) };

    for step in 0..config.max_steps {
        if path_len >= config.max_distance_m {
            stop_reason = CurvedRayStopReason::MaxDistanceReached;
            break;
        }
        let s_here = medium.sample(pos);
        let c_here = s_here.sound_speed_m_s.max(1.0);
        let dt = config.step_m / c_here;
        let d_cur = signed_dist(pos);
        let (next_pos, next_p) = rk4_advance(medium, pos, p, dt, config.control);
        let d_next = signed_dist(next_pos);
        let seg_len = (next_pos - pos).length();
        let next_p_mag = next_p.length();
        if !seg_len.is_finite() || !next_p_mag.is_finite() || next_p_mag <= 1.0e-18 {
            stop_reason = CurvedRayStopReason::MaxStepsReached;
            break;
        }

        let ground_frac = if let Some(gz) = config.ground_z_m
            && pos.z >= gz
            && next_pos.z < gz
        {
            Some(((pos.z - gz) / (pos.z - next_pos.z)).clamp(0.0, 1.0))
        } else {
            None
        };
        let plane_crossing = d_cur <= 0.0 && d_next >= 0.0;
        let plane_frac = if plane_crossing && (d_next - d_cur).abs() > 1.0e-18 {
            (-d_cur / (d_next - d_cur)).clamp(0.0, 1.0)
        } else {
            0.5
        };

        if let Some(frac_g) = ground_frac
            && (!plane_crossing || frac_g <= plane_frac)
        {
            let dt_hit = dt * frac_g;
            let (hit_pos, hit_p) = rk4_advance(medium, pos, p, dt_hit, config.control);
            path_len += (hit_pos - pos).length();
            time_s += dt_hit;
            pos = hit_pos;
            p = hit_p;
            min_z = min_z.min(pos.z);
            max_z = max_z.max(pos.z);
            steps = step + 1;
            stop_reason = CurvedRayStopReason::GroundHit;
            break;
        }

        if plane_crossing {
            let mut dt_lo = 0.0;
            let mut dt_hi = dt;
            let mut dt_mid = dt * plane_frac;
            for _ in 0..52 {
                let (trial_pos, _) = rk4_advance(medium, pos, p, dt_mid, config.control);
                let d_mid = signed_dist(trial_pos);
                if d_mid.abs() <= 1.0e-14 {
                    break;
                }
                if d_mid < 0.0 {
                    dt_lo = dt_mid;
                } else {
                    dt_hi = dt_mid;
                }
                dt_mid = 0.5 * (dt_lo + dt_hi);
            }
            let (end_pos, end_p) = rk4_advance(medium, pos, p, dt_mid, config.control);
            path_len += (end_pos - pos).length();
            time_s += dt_mid;
            pos = end_pos;
            p = end_p;
            min_z = min_z.min(pos.z);
            max_z = max_z.max(pos.z);
            steps = step + 1;
            let st = make_state(medium, pos, p, time_s, path_len);
            max_drift = max_drift.max((st.hamiltonian - 1.0).abs());
            stop_reason = CurvedRayStopReason::TargetPlaneReached;
            break;
        }

        pos = next_pos;
        p = next_p;
        time_s += dt;
        path_len += seg_len;
        min_z = min_z.min(pos.z);
        max_z = max_z.max(pos.z);
        steps = step + 1;
        let st = make_state(medium, pos, p, time_s, path_len);
        max_drift = max_drift.max((st.hamiltonian - 1.0).abs());
    }

    let final_state = make_state(medium, pos, p, time_s, path_len);
    Ok(CurvedRayTrace {
        final_state,
        launch_normal: n0,
        stop_reason,
        steps,
        max_hamiltonian_drift: max_drift,
        min_z_m: min_z,
        max_z_m: max_z,
    })
}

/// Closed-form circular-arc height `z(target_x)` and radius `R = c(start.z) / (|g| cos theta_0)`
/// for a ray launched in the `(x, z)` plane from `start` with direction `(cos_theta0, 0,
/// sin_theta0)` in a linear sound-speed profile `c(z) = c0 + g * z` (`u = 0`).
///
/// Returns `None` if `g == 0`, `cos_theta0 <= 0`, or `target_x` lies past the ray's horizontal
/// turning point.
#[must_use]
pub fn closed_form_linear_arc(
    c0_m_s: f64,
    grad_z_s: f64,
    start: Vec3,
    launch_dir_xz: Vec3,
    target_x: f64,
) -> Option<(f64, f64)> {
    let dir = launch_dir_xz.normalised();
    let cos_t0 = dir.x;
    let sin_t0 = dir.z;
    if grad_z_s == 0.0 || cos_t0 <= 1.0e-12 {
        return None;
    }
    let c_start = c0_m_s + grad_z_s * start.z;
    if c_start <= 0.0 {
        return None;
    }
    let radius = c_start / (grad_z_s.abs() * cos_t0);
    // Centre of curvature (x_c, z_c): z_c = -c0 / g always, x_c = start.x + sign(g) * R * sin(theta0).
    let sign_g = if grad_z_s > 0.0 { 1.0 } else { -1.0 };
    let x_c = start.x + sign_g * radius * sin_t0;
    let z_c = -c0_m_s / grad_z_s;
    let dx = target_x - x_c;
    let under = radius * radius - dx * dx;
    if under < 0.0 {
        return None;
    }
    let z_exact = z_c + sign_g * under.sqrt();
    Some((z_exact, radius))
}

/// Theoretical flat-ground refractive shadow-zone distance
/// `d_shadow = sqrt(2 R) * (sqrt(h_s) + sqrt(h_r))` (`docs/research/audio.md` §5.1, `SA-13`).
#[inline]
#[must_use]
pub fn theoretical_shadow_zone_distance_m(radius_m: f64, h_s_m: f64, h_r_m: f64) -> f64 {
    if radius_m <= 0.0 || h_s_m < 0.0 || h_r_m < 0.0 {
        return 0.0;
    }
    (2.0 * radius_m).sqrt() * (h_s_m.sqrt() + h_r_m.sqrt())
}

/// Traces the upward-refracting grazing shadow-zone distance over a flat ground plane at
/// `ground_z_m` for a source at `source_pos` (`z = ground_z_m + h_s`) and receiver height
/// `receiver_z_m` (`ground_z_m + h_r`) along horizontal direction `horiz_dir`.
///
/// Uses a 52-step bisection in launch elevation angle `[-0.125, 0.0]` turns (`[-45°, 0°]`) to find
/// the steepest downward ray that clears `ground_z_m`, then locates where its ascending branch
/// crosses `receiver_z_m`. Returns `Ok(None)` when horizontal rays bend downward (e.g. downwind or
/// flipped-Snell control).
///
/// # Errors
/// Propagates [`AudioError`] from [`CurvedRayConfig::validate`].
pub fn trace_shadow_zone_distance_m(
    medium: &AcousticMediumField,
    source_pos: Vec3,
    horiz_dir: Vec3,
    receiver_z_m: f64,
    ground_z_m: f64,
    config: &CurvedRayConfig,
) -> Result<Option<f64>, AudioError> {
    config.validate()?;
    if !source_pos.z.is_finite() || !receiver_z_m.is_finite() || !ground_z_m.is_finite() {
        return Ok(None);
    }
    let h_dir = Vec3::new(horiz_dir.x, horiz_dir.y, 0.0).normalised();
    if h_dir == Vec3::ZERO || source_pos.z <= ground_z_m || receiver_z_m <= ground_z_m {
        return Ok(None);
    }

    let launch_at = |turns: f64| -> Vec3 {
        let (sin_t, cos_t) = sin_cos_turns(turns);
        Vec3::new(h_dir.x * cos_t, h_dir.y * cos_t, sin_t)
    };

    let mut ground_cfg = *config;
    ground_cfg.ground_z_m = Some(ground_z_m);

    // Check that a horizontal ray curves upward (not downward into the ground).
    let horiz_trace = trace_curved_ray(medium, source_pos, launch_at(0.0), &ground_cfg)?;
    if horiz_trace.stop_reason == CurvedRayStopReason::GroundHit
        || horiz_trace.final_state.pos.z <= source_pos.z
    {
        return Ok(None);
    }

    // Bisect elevation angle in turns: `lo` hits the ground, `hi` clears it.
    let mut lo = -0.125_f64;
    let mut hi = 0.0_f64;
    for _ in 0..52 {
        let mid = 0.5 * (lo + hi);
        let tr = trace_curved_ray(medium, source_pos, launch_at(mid), &ground_cfg)?;
        if tr.stop_reason == CurvedRayStopReason::GroundHit {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // Step along the steepest clearing ray (`hi`) and find where its ascending branch crosses `receiver_z_m`.
    let n0 = launch_at(hi).normalised();
    let mut pos = source_pos;
    let mut p = init_slowness(medium, source_pos, n0);
    let mut path_len = 0.0;
    let mut passed_trough = false;
    let mut prev_z = pos.z;

    for _ in 0..config.max_steps {
        if path_len >= config.max_distance_m {
            break;
        }
        let c_here = medium.sample(pos).sound_speed_m_s.max(1.0);
        let dt = config.step_m / c_here;
        let (next_pos, next_p) = rk4_advance(medium, pos, p, dt, config.control);
        let seg_len = (next_pos - pos).length();
        if !seg_len.is_finite() {
            break;
        }
        if next_pos.z > prev_z {
            passed_trough = true;
        }
        if passed_trough && prev_z <= receiver_z_m && next_pos.z >= receiver_z_m {
            let frac = if (next_pos.z - prev_z).abs() > 1.0e-18 {
                ((receiver_z_m - prev_z) / (next_pos.z - prev_z)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let (cross_pos, _) = rk4_advance(medium, pos, p, dt * frac, config.control);
            let horiz_delta = Vec3::new(cross_pos.x - source_pos.x, cross_pos.y - source_pos.y, 0.0);
            return Ok(Some(horiz_delta.length()));
        }
        prev_z = next_pos.z;
        pos = next_pos;
        p = next_p;
        path_len += seg_len;
    }

    Ok(None)
}

/// Solves the two-point curved acoustic eigenray from `source_pos` to `listener_pos`, checking
/// optional `world` voxel occupancy along each RK4 segment and returning a classified
/// [`EigenrayOutcome`].
///
/// # Errors
/// Propagates [`AudioError`] if `config` is invalid.
pub fn solve_curved_eigenray_outcome(
    medium: &AcousticMediumField,
    world: Option<&AcousticWorld>,
    source_pos: Vec3,
    listener_pos: Vec3,
    body_pose: &dyn Fn(u64) -> Pose,
    config: &CurvedRayConfig,
    stats: &mut OcclusionStats,
) -> Result<EigenrayOutcome, AudioError> {
    config.validate()?;
    let chord = listener_pos - source_pos;
    let chord_len = chord.length();
    if !chord_len.is_finite() || chord_len <= 1.0e-6 {
        return Ok(EigenrayOutcome::OutOfRange);
    }
    let chord_dir = chord * (1.0 / chord_len);
    let (b1, b2) = perp_basis(chord_dir);

    let mut shot_cfg = *config;
    shot_cfg.max_distance_m = shot_cfg.max_distance_m.min(chord_len * 2.5 + 20.0);

    let shoot_miss = |dir: Vec3| -> Result<(CurvedRayTrace, f64, f64), AudioError> {
        let tr = trace_curved_ray_to_plane(medium, source_pos, dir, listener_pos, chord_dir, &shot_cfg)?;
        let miss = tr.final_state.pos - listener_pos;
        Ok((tr, miss.dot(b1), miss.dot(b2)))
    };

    let mut dir = chord_dir;
    let eps = 1.0e-4;
    let mut best_trace = None;
    let mut best_miss = f64::INFINITY;
    let mut used_iters = 0usize;
    let mut saw_ground_hit = false;
    let mut saw_range_exhaustion = false;

    for iter in 0..8 {
        used_iters = iter + 1;
        let (tr, m1, m2) = shoot_miss(dir)?;
        if tr.stop_reason != CurvedRayStopReason::TargetPlaneReached {
            match tr.stop_reason {
                CurvedRayStopReason::GroundHit | CurvedRayStopReason::VoxelHit => saw_ground_hit = true,
                CurvedRayStopReason::MaxDistanceReached | CurvedRayStopReason::MaxStepsReached => {
                    saw_range_exhaustion = true;
                }
                CurvedRayStopReason::TargetPlaneReached => {}
            }
            break;
        }
        let miss_len = (m1 * m1 + m2 * m2).sqrt();
        if miss_len.is_finite() && miss_len < best_miss {
            best_miss = miss_len;
            best_trace = Some(tr);
        }
        if miss_len.is_finite() && miss_len <= 1.0e-4 {
            break;
        }

        let (e1, e2) = perp_basis(dir);
        let d1 = (dir + e1 * eps).normalised();
        let d2 = (dir + e2 * eps).normalised();
        let (tr1, m1_a, m2_a) = shoot_miss(d1)?;
        let (tr2, m1_b, m2_b) = shoot_miss(d2)?;
        if tr1.stop_reason != CurvedRayStopReason::TargetPlaneReached
            || tr2.stop_reason != CurvedRayStopReason::TargetPlaneReached
        {
            if tr1.stop_reason == CurvedRayStopReason::GroundHit
                || tr2.stop_reason == CurvedRayStopReason::GroundHit
            {
                saw_ground_hit = true;
            }
            break;
        }

        let j11 = (m1_a - m1) / eps;
        let j21 = (m2_a - m2) / eps;
        let j12 = (m1_b - m1) / eps;
        let j22 = (m2_b - m2) / eps;
        let det = j11 * j22 - j12 * j21;
        if !det.is_finite() || det.abs() <= 1.0e-18 {
            break;
        }
        let da1 = -(j22 * m1 - j12 * m2) / det;
        let da2 = -(-j21 * m1 + j11 * m2) / det;
        if !da1.is_finite() || !da2.is_finite() {
            break;
        }
        let max_step = 0.25;
        let step_norm = (da1 * da1 + da2 * da2).sqrt();
        let scale = if step_norm > max_step { max_step / step_norm } else { 1.0 };
        dir = (dir + e1 * (da1 * scale) + e2 * (da2 * scale)).normalised();
    }

    let Some(final_trace) = best_trace else {
        return Ok(if saw_ground_hit || !saw_range_exhaustion {
            EigenrayOutcome::Shadowed
        } else {
            EigenrayOutcome::OutOfRange
        });
    };
    if final_trace.stop_reason != CurvedRayStopReason::TargetPlaneReached
        || !best_miss.is_finite()
        || best_miss > 0.05
    {
        return Ok(EigenrayOutcome::Shadowed);
    }

    // Verify voxel/world clearance along the converged curved trajectory when an AcousticWorld exists.
    if let Some(w) = world
        && !curved_path_is_clear(
            medium,
            w,
            source_pos,
            final_trace.launch_normal,
            listener_pos,
            chord_dir,
            body_pose,
            &shot_cfg,
            stats,
        )
    {
        return Ok(EigenrayOutcome::Blocked);
    }

    let arrival_dir = final_trace.final_state.unit_normal;
    Ok(EigenrayOutcome::Converged(CurvedEigenray {
        travel_time_s: final_trace.final_state.time_s,
        path_length_m: final_trace.final_state.path_length_m,
        launch_dir: final_trace.launch_normal,
        arrival_dir,
        direction_to_source: -arrival_dir,
        miss_m: best_miss,
        iterations: used_iters,
        rk4_steps: final_trace.steps,
    }))
}

/// Solves the two-point curved acoustic eigenray from `source_pos` to `listener_pos`, checking
/// optional `world` voxel occupancy along each RK4 segment.
///
/// Returns `Ok(None)` if no unobstructed curved ray reaches `listener_pos` within tolerance.
///
/// # Errors
/// Propagates [`AudioError`] if `config` is invalid.
pub fn solve_curved_eigenray(
    medium: &AcousticMediumField,
    world: Option<&AcousticWorld>,
    source_pos: Vec3,
    listener_pos: Vec3,
    body_pose: &dyn Fn(u64) -> Pose,
    config: &CurvedRayConfig,
    stats: &mut OcclusionStats,
) -> Result<Option<CurvedEigenray>, AudioError> {
    match solve_curved_eigenray_outcome(medium, world, source_pos, listener_pos, body_pose, config, stats)? {
        EigenrayOutcome::Converged(eigen) => Ok(Some(eigen)),
        EigenrayOutcome::Shadowed | EigenrayOutcome::Blocked | EigenrayOutcome::OutOfRange => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn curved_path_is_clear(
    medium: &AcousticMediumField,
    world: &AcousticWorld,
    source_pos: Vec3,
    launch_dir: Vec3,
    listener_pos: Vec3,
    chord_dir: Vec3,
    body_pose: &dyn Fn(u64) -> Pose,
    config: &CurvedRayConfig,
    stats: &mut OcclusionStats,
) -> bool {
    let mut pos = source_pos;
    let mut p = init_slowness(medium, source_pos, launch_dir);
    let mut path_len = 0.0;
    let stride = if config.step_m <= 0.25 {
        8
    } else if config.step_m <= 0.5 {
        4
    } else {
        2
    };
    let mut accum_start = pos;

    for step in 0..config.max_steps {
        if path_len >= config.max_distance_m {
            break;
        }
        let c_here = medium.sample(pos).sound_speed_m_s.max(1.0);
        let dt = config.step_m / c_here;
        let prev_pos = pos;
        let (next_pos, next_p) = rk4_advance(medium, pos, p, dt, config.control);
        let seg_len = (next_pos - prev_pos).length();
        if !seg_len.is_finite() {
            return false;
        }
        if let Some(gz) = config.ground_z_m
            && prev_pos.z >= gz
            && next_pos.z < gz
        {
            return false;
        }
        let d_cur = (prev_pos - listener_pos).dot(chord_dir);
        let d_next = (next_pos - listener_pos).dot(chord_dir);

        if d_cur <= 0.0 && d_next >= 0.0 {
            return world.is_segment_clear(accum_start, listener_pos, body_pose, stats);
        }
        pos = next_pos;
        p = next_p;
        path_len += seg_len;
        if (step + 1) % stride == 0 {
            if !world.is_segment_clear(accum_start, pos, body_pose, stats) {
                return false;
            }
            accum_start = pos;
        }
    }
    world.is_segment_clear(accum_start, listener_pos, body_pose, stats)
}

#[inline]
fn perp_basis(dir: Vec3) -> (Vec3, Vec3) {
    let ref_axis = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let e1 = dir.cross(ref_axis).normalised();
    let e2 = dir.cross(e1).normalised();
    (e1, e2)
}

#[inline]
fn clip_bracket(coord: f64, len: usize) -> (usize, usize, f64, bool) {
    if len <= 1 || !coord.is_finite() {
        return (0, 0, 0.0, true);
    }
    let max_idx = (len - 1) as f64;
    let clamped_outside = coord < 0.0 || coord > max_idx;
    let clamped = coord.clamp(0.0, max_idx);
    let i0 = (clamped.floor() as usize).min(len - 1);
    let i1 = (i0 + 1).min(len - 1);
    let f = if i1 == i0 { 0.0 } else { (clamped - i0 as f64).clamp(0.0, 1.0) };
    (i0, i1, f, clamped_outside)
}

#[inline]
fn trilinear_val_and_grad(
    c: [f64; 8],
    fx: f64,
    fy: f64,
    fz: f64,
    inv_dx: f64,
    inv_dy: f64,
    inv_dz: f64,
) -> (f64, [f64; 3]) {
    let ox = 1.0 - fx;
    let oy = 1.0 - fy;
    let oz = 1.0 - fz;

    let c00 = c[0] * ox + c[1] * fx;
    let c10 = c[2] * ox + c[3] * fx;
    let c01 = c[4] * ox + c[5] * fx;
    let c11 = c[6] * ox + c[7] * fx;
    let c0 = c00 * oy + c10 * fy;
    let c1 = c01 * oy + c11 * fy;
    let val = c0 * oz + c1 * fz;

    let dx = ((c[1] - c[0]) * oy * oz
        + (c[3] - c[2]) * fy * oz
        + (c[5] - c[4]) * oy * fz
        + (c[7] - c[6]) * fy * fz)
        * inv_dx;
    let dy = ((c[2] - c[0]) * ox * oz
        + (c[3] - c[1]) * fx * oz
        + (c[6] - c[4]) * ox * fz
        + (c[7] - c[5]) * fx * fz)
        * inv_dy;
    let dz = ((c[4] - c[0]) * ox * oy
        + (c[5] - c[1]) * fx * oy
        + (c[6] - c[2]) * ox * fy
        + (c[7] - c[3]) * fx * fy)
        * inv_dz;

    (val, [dx, dy, dz])
}

fn compute_clipmap_max_gradient(dims: [usize; 3], h: f64, temp_c: &[f64], wind: &[Vec3]) -> f64 {
    let [nx, ny, nz] = dims;
    let inv_h = 1.0 / h;
    let idx = |i: usize, j: usize, k: usize| -> usize { (k * ny + j) * nx + i };
    let mut max_g = 0.0_f64;

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let c0 = idx(i, j, k);
                let (cs0, dc_dt) = sound_speed_and_derivative_from_temperature_c(temp_c[c0]);
                let _ = cs0;
                let u0 = wind[c0];

                if i + 1 < nx {
                    let c1 = idx(i + 1, j, k);
                    let dt_dx = ((temp_c[c1] - temp_c[c0]) * inv_h) * dc_dt;
                    let du = wind[c1] - u0;
                    max_g = max_g
                        .max(dt_dx.abs())
                        .max((du.x * inv_h).abs())
                        .max((du.y * inv_h).abs())
                        .max((du.z * inv_h).abs());
                }
                if j + 1 < ny {
                    let c1 = idx(i, j + 1, k);
                    let dt_dy = ((temp_c[c1] - temp_c[c0]) * inv_h) * dc_dt;
                    let du = wind[c1] - u0;
                    max_g = max_g
                        .max(dt_dy.abs())
                        .max((du.x * inv_h).abs())
                        .max((du.y * inv_h).abs())
                        .max((du.z * inv_h).abs());
                }
                if k + 1 < nz {
                    let c1 = idx(i, j, k + 1);
                    let dt_dz = ((temp_c[c1] - temp_c[c0]) * inv_h) * dc_dt;
                    let du = wind[c1] - u0;
                    max_g = max_g
                        .max(dt_dz.abs())
                        .max((du.x * inv_h).abs())
                        .max((du.y * inv_h).abs())
                        .max((du.z * inv_h).abs());
                }
            }
        }
    }
    max_g
}

/// Converts an IEEE-754 `f32` to round-to-nearest-even binary16 (`u16`) bits with zero `unsafe`.
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        let nan_mant = (mant >> 13).max(1) as u16;
        return sign | 0x7c00 | nan_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let sub_mant = (0x0080_0000 | mant) >> (shift + 13);
        let rem_mask = (1u32 << (shift + 13)) - 1;
        let rem = (0x0080_0000 | mant) & rem_mask;
        let half = 1u32 << (shift + 12);
        let round_up = rem > half || (rem == half && (sub_mant & 1) != 0);
        return sign | ((sub_mant + u32::from(round_up)) as u16);
    }

    let half_exp = ((unbiased + 15) as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0);
    let combined = (half_exp | half_mant) + u16::from(round_up);
    sign | combined
}

/// Converts IEEE-754 binary16 (`u16`) bits back to `f32` with zero `unsafe`.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant == 0 { 0 } else { (mant << 13) | 1 };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }
    let f_exp = (u32::from(exp) + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}
