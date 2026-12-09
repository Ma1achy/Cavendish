//! Analytic boundary-layer wind field and the [`WindField`] trait (`TASK-S6-33`,
//! `docs/research/sway.md` §5).
//!
//! A [`WindField`] maps a world position `x` (metres; `x` east, `y` north, `z` up) and a scene
//! instant `t` ([`Time`]) to a 3-D wind velocity in `m/s` in the world's frame, with **no mutable
//! state**. [`AnalyticWind`] implements it now for `TASK-S6-30` (`Gait::Sway`), `TASK-S7-16`
//! (dynamic tree joints) and `TASK-S7-22` (cloth); S14's coupled air solver (`TASK-S14-14`)
//! implements the same trait later.
//!
//! ## Model, frame and units
//! - **World and wind frames.** Positions are in metres and velocities in metres per second in
//!   the world's right-handed frame (`x` east, `y` north, `z` up). Given a horizontal unit mean
//!   wind direction `d̂ = (d_x, d_y, 0)`, the wind-aligned orthonormal triad is `(d̂, e_v, ẑ)` with
//!   cross-wind axis `e_v = ẑ × d̂ = (−d_y, d_x, 0)` and vertical axis `ẑ = (0, 0, 1)`.
//! - **Mean vertical shear `U(z)`.** Either the neutral Monin–Obukhov logarithmic profile
//!   ([`MeanProfile::LogLaw`], `U(z) = (u_* / κ) ln((z − d_0) / z_0)` above `z_0`, `0` at and
//!   below `z_0`) or the engineering power law ([`MeanProfile::PowerLaw`],
//!   `U(z) = U_ref ((z − d_0) / (z_ref − d_0))^α` above `d_0`, `0` at and below `d_0`), with
//!   `z = x.z − ground_z_m`.
//! - **Kaimal gust spectra.** Fluctuating components `(u', v', w')` along `(d̂, e_v, ẑ)` are
//!   synthesised from `M` log-spaced frequency bins `[b_m, b_{m+1}]` across
//!   `[min_frequency_hz, max_frequency_hz]` using Kaimal et al. (1972, *Q. J. R. Meteorol. Soc.*
//!   98:563–589, Eq. 19–21; Simiu & Yeo 2019 §2.4.2) at the reference height `z_ref`:
//!   - longitudinal: `n S_u(n) / u_*² = 105 f / (1 + 33 f)^{5/3}`,
//!   - lateral: `n S_v(n) / u_*² = 17 f / (1 + 9.5 f)^{5/3}`,
//!   - vertical: `n S_w(n) / u_*² = 2 f / (1 + 5.3 f^{5/3})`.
//!
//!   Here `f = n (z_ref − d_0) / U_adv` is the dimensionless Monin–Obukhov reduced frequency and
//!   `U_adv = U(ground_z_m + z_ref)` is the reference advection speed.
//! - **Keyed seekable sinusoids.** Each bin `m` draws its stratified cyclic frequency
//!   `n_m ∈ [b_m, b_{m+1})`, initial phase `φ_m ∈ [0, 1)` turns and Gaussian cross-wind wavenumber
//!   factor from [`crate::cadence::keyed`] on [`STREAM_WIND`], while its variance
//!   `½ A_m² = ∫_{b_m}^{b_{m+1}} S(n) dn` is integrated by 3-point Gauss–Legendre quadrature so
//!   every single seed preserves the continuous Kaimal band energy and ensemble realisations have
//!   no comb aliasing.
//! - **Frozen turbulence and spatial coherence.** Each sinusoid carries Taylor's streamwise
//!   advection delay `Δt = (d̂ · x) / U_adv` applied on [`Time`] before [`turns`]`(n_m, t_adv)`,
//!   plus a cross-wind phase `-κ_{v,m} (e_v · x)`, so downstream trees see the upstream gust
//!   delayed by `Δx / U_adv` while trees separated across the wind decorrelate smoothly over
//!   eddy-wavelength scales.
//! - **Cross-platform bit-identity.** Every logarithm, exponential, normal quantile and
//!   trigonometric evaluation goes through [`crate::portable`] and [`crate::trig`], using only
//!   IEEE-754 `+ − × ÷ √` and no `mul_add`: native and `wasm32` builds produce identical bits at
//!   any scrub order and any [`Time`] span.

use std::fmt;

use crate::Vec3;
use crate::cadence::{STREAM_WIND, keyed, unit};
use crate::portable::{exp as portable_exp, gaussian, ln as portable_ln};
use crate::time::{Time, turns};
use crate::trig::cos_turns;

/// Von Kármán's dimensionless constant `κ = 0.40` (Kaimal et al. 1972; Simiu & Yeo 2019).
pub const VON_KARMAN: f64 = 0.40;

/// Default meteorological reference height `z_ref` above ground, metres (`10 m`).
pub const DEFAULT_REFERENCE_HEIGHT_M: f64 = 10.0;

/// Default aerodynamic roughness length `z_0`, metres (`0.10 m`, open parkland / scattered trees).
pub const DEFAULT_ROUGHNESS_LENGTH_M: f64 = 0.10;

/// Default number of log-spaced gust harmonics per active velocity component (`128`).
pub const DEFAULT_MODE_COUNT: usize = 128;

/// Maximum number of gust harmonics per velocity component (`docs/slices/S2.md` §3.1 work cap).
pub const MAX_WIND_MODES: usize = 4_096;

/// Default lower frequency bound of the synthesised Kaimal gust band, hertz (`0.002 Hz`).
pub const DEFAULT_MIN_FREQUENCY_HZ: f64 = 0.002;

/// Default upper frequency bound of the synthesised Kaimal gust band, hertz (`4.0 Hz`).
pub const DEFAULT_MAX_FREQUENCY_HZ: f64 = 4.0;

/// Default dimensionless cross-wind wavenumber spread `σ_v` (`2.8`).
///
/// Gaussian cross-wind wavenumbers `κ_{v,m} ~ N(0, (σ_v n_m / U_adv)²)` yield a smooth `C^∞`
/// Gaussian lateral coherence envelope `exp[−(√2 π σ_v n Δy / U_adv)²]`, calibrated here so its
/// `1/e` decay scale matches Davenport's empirical exponential coherence `exp(−c_y n |Δy| / U_adv)`
/// at `c_y = √2 π σ_v ≈ 12.4` (Simiu & Yeo 2019 §2.4.4: coherent within one crown at `0.5 m`,
/// ~3 m correlation length at `0.4 Hz`, decorrelated across `50 m` town streets).
pub const DEFAULT_LATERAL_SPREAD: f64 = 2.8;

/// Upper bound on friction velocity `u_*`, metres per second.
pub const MAX_FRICTION_VELOCITY_M_PER_S: f64 = 100.0;

/// Upper bound on reference mean wind speed `U_ref`, metres per second.
pub const MAX_REFERENCE_SPEED_M_PER_S: f64 = 200.0;

/// Minimum Taylor frozen-turbulence advection speed `U_adv` when `u_* > 0`, metres per second
/// (`1 mm/s`), keeping wavenumbers `n_m / U_adv` and advection lags finite.
pub const MIN_ADVECTION_SPEED_M_PER_S: f64 = 1.0e-3;

/// Upper bound on derived Taylor frozen-turbulence advection speed `U_adv`, metres per second.
pub const MAX_ADVECTION_SPEED_M_PER_S: f64 = 1.0e4;

/// Lower bound on aerodynamic roughness length `z_0`, metres (`1 µm`).
pub const MIN_ROUGHNESS_LENGTH_M: f64 = 1.0e-6;

/// Upper bound on aerodynamic roughness length `z_0`, metres (`1 km`).
pub const MAX_ROUGHNESS_LENGTH_M: f64 = 1.0e3;

/// Maximum magnitude of `ground_z_m`, metres (`100 000 km`).
pub const MAX_GROUND_Z_M: f64 = 1.0e8;

/// Upper bound on `reference_height_m` and `displacement_m`, metres (`1 000 km`).
pub const MAX_REFERENCE_HEIGHT_M: f64 = 1.0e6;

/// Minimum height `reference_height_m − displacement_m` for [`MeanProfile::PowerLaw`], metres.
pub const MIN_EFFECTIVE_REFERENCE_HEIGHT_M: f64 = 1.0e-3;

/// Ceiling applied to `h = z − ground_z_m − d_0` when evaluating vertical shear profiles, metres
/// (`10 000 km`), keeping `h / z_0` finite for any extreme `f64` query altitude.
const MAX_EVAL_HEIGHT_M: f64 = 1.0e7;

/// Lower bound on synthesised gust frequency, hertz (`1 µHz`), keeping `max_hz / min_hz` well
/// inside [`portable_ln`] and [`portable_exp`]'s normal domain.
pub const MIN_GUST_FREQUENCY_HZ: f64 = 1.0e-6;

/// Upper bound on synthesised gust frequency, hertz.
pub const MAX_GUST_FREQUENCY_HZ: f64 = 1_000.0;

/// Substream slot for stratified frequency draws inside each log-bin.
const SLOT_FREQUENCY: u64 = 0;
/// Substream slot for initial harmonic phases `φ_m ∈ [0, 1)` turns.
const SLOT_PHASE: u64 = 1;
/// Substream slot for Gaussian cross-wind wavenumber draws.
const SLOT_LATERAL_K: u64 = 2;

/// `√(3/5)` for 3-point Gauss–Legendre quadrature on `[−1, 1]`.
const GL3_OFFSET: f64 = 0.774_596_669_241_483_4;

/// Reason a [`WindSpec`] was refused as non-finite, unphysical or past a cap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindError(pub String);

impl fmt::Display for WindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for WindError {}

/// A stateless 3-D wind velocity field in the world's frame (`x` east, `y` north, `z` up;
/// positions in metres, velocities in metres per second) evaluated at any scene [`Time`].
///
/// Implemented by [`AnalyticWind`] and [`CalmWind`] now, and by S14's air solver (`TASK-S14-14`)
/// later.
pub trait WindField: Send + Sync {
    /// Wind velocity `(u_x, u_y, u_z)` in `m/s` in the world's frame (`x` east, `y` north, `z` up)
    /// at world position `x` (metres) and scene instant `t`.
    fn velocity(&self, x: Vec3, t: Time) -> Vec3;
}

impl<T: WindField + ?Sized> WindField for &T {
    fn velocity(&self, x: Vec3, t: Time) -> Vec3 {
        (**self).velocity(x, t)
    }
}

/// Still air everywhere (`velocity(x, t) == Vec3::ZERO` at every position and instant).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CalmWind;

impl WindField for CalmWind {
    fn velocity(&self, _x: Vec3, _t: Time) -> Vec3 {
        Vec3::ZERO
    }
}

/// Vertical mean wind shear law `U(z)` above `ground_z_m` (`docs/research/sway.md` §5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeanProfile {
    /// Neutral atmospheric surface-layer logarithmic profile:
    /// `U(z) = (u_* / κ) ln((h − d_0) / z_0)` for `h − d_0 > z_0`, and `0` for `h − d_0 ≤ z_0`,
    /// where `h = x.z − ground_z_m` and `κ` is [`VON_KARMAN`] (`0.40`).
    LogLaw {
        /// Aerodynamic roughness length `z_0`, metres (`> 0`).
        roughness_length_m: f64,
        /// Canopy zero-plane displacement height `d_0`, metres (`≥ 0`).
        displacement_m: f64,
    },
    /// Engineering power-law profile:
    /// `U(z) = U_ref ((h − d_0) / (z_ref − d_0))^α` for `h > d_0`, and `0` for `h ≤ d_0`,
    /// where `h = x.z − ground_z_m`.
    PowerLaw {
        /// Mean wind speed `U_ref` at `ground_z_m + reference_height_m`, metres per second (`≥ 0`).
        reference_speed_m_per_s: f64,
        /// Dimensionless Hellmann shear exponent `α` (`≥ 0`, e.g. `0.14` open ground, `0.28` trees).
        exponent: f64,
        /// Canopy zero-plane displacement height `d_0`, metres (`≥ 0`).
        displacement_m: f64,
    },
}

impl Default for MeanProfile {
    fn default() -> Self {
        Self::LogLaw { roughness_length_m: DEFAULT_ROUGHNESS_LENGTH_M, displacement_m: 0.0 }
    }
}

/// Parameters of an [`AnalyticWind`] field, in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindSpec {
    /// Key for [`crate::cadence::keyed`] draws on [`STREAM_WIND`]: deterministically selects all
    /// harmonic frequencies, initial phases and cross-wind wavenumbers.
    pub seed: u64,
    /// Horizontal direction `[d_x, d_y]` (`x` east, `y` north) toward which the mean wind blows
    /// (normalised internally; must have non-zero horizontal length).
    pub direction: [f64; 2],
    /// World `z` elevation of the ground plane, metres (`0.0` by default).
    pub ground_z_m: f64,
    /// Reference height `z_ref` above `ground_z_m` at which the Kaimal reduced frequency
    /// `f = n (z_ref − d_0) / U(z_ref)` and Taylor advection speed `U_adv = U(z_ref)` are defined,
    /// metres (`> d_0`, and `> d_0 + z_0` for [`MeanProfile::LogLaw`]).
    pub reference_height_m: f64,
    /// Friction velocity `u_*` in metres per second (`0 ≤ u_* ≤ 100`). Scales the logarithmic mean
    /// profile and sets the gust spectral density `S(n) ∝ u_*²`; `0.0` disables gusts.
    pub u_star_m_per_s: f64,
    /// Vertical mean wind profile `U(z)`.
    pub profile: MeanProfile,
    /// Number of log-spaced gust sinusoids per active component (`1..=MAX_WIND_MODES`).
    pub mode_count: usize,
    /// Lower edge of the synthesised gust frequency band, hertz (`> 0`).
    pub min_frequency_hz: f64,
    /// Upper edge of the synthesised gust frequency band, hertz (`> min_frequency_hz`).
    pub max_frequency_hz: f64,
    /// Dimensionless amplitude multiplier on the lateral cross-wind Kaimal gust component `v'`
    /// (`1.0` for full Kaimal 1972 lateral turbulence, `0.0` to disable `v'`).
    pub lateral_scale: f64,
    /// Dimensionless amplitude multiplier on the vertical Kaimal gust component `w'`
    /// (`1.0` for full Kaimal 1972 vertical turbulence, `0.0` to disable `w'`).
    pub vertical_scale: f64,
    /// Dimensionless cross-wind wavenumber spread `σ_v` (`≥ 0`): mode `m` gets cross-wind
    /// wavenumber `κ_{v,m} = σ_v (n_m / U_adv) z_m` (`z_m ~ N(0, 1)`), decorrelating trees across
    /// the wind while preserving exact Taylor advection downwind (`0.0` gives plane-wave fronts).
    pub lateral_spread: f64,
}

impl Default for WindSpec {
    fn default() -> Self {
        Self {
            seed: 2026,
            direction: [1.0, 0.0],
            ground_z_m: 0.0,
            reference_height_m: DEFAULT_REFERENCE_HEIGHT_M,
            u_star_m_per_s: 0.50,
            profile: MeanProfile::default(),
            mode_count: DEFAULT_MODE_COUNT,
            min_frequency_hz: DEFAULT_MIN_FREQUENCY_HZ,
            max_frequency_hz: DEFAULT_MAX_FREQUENCY_HZ,
            lateral_scale: 1.0,
            vertical_scale: 1.0,
            lateral_spread: DEFAULT_LATERAL_SPREAD,
        }
    }
}

impl WindSpec {
    /// A neutral logarithmic surface-layer specification whose `u_*` is derived so the mean speed
    /// at `reference_height_m` above `ground_z_m` equals `reference_speed_m_per_s` (`m/s`), with
    /// roughness length `roughness_length_m` (`m`) and zero canopy displacement.
    ///
    /// # Errors
    /// Returns [`WindError`] if any input is non-finite, `direction` has horizontal length
    /// `< 1e-12`, `roughness_length_m` lies outside
    /// `[MIN_ROUGHNESS_LENGTH_M, MAX_ROUGHNESS_LENGTH_M]`, `reference_height_m` lies outside
    /// `(roughness_length_m, MAX_REFERENCE_HEIGHT_M]`, `reference_speed_m_per_s` lies outside
    /// `[0, MAX_REFERENCE_SPEED_M_PER_S]` (or in `(0, MIN_ADVECTION_SPEED_M_PER_S)`), or the
    /// derived `u_*` exceeds [`MAX_FRICTION_VELOCITY_M_PER_S`] in [`Self::validate`].
    pub fn neutral_log_from_reference_speed(
        seed: u64,
        direction: [f64; 2],
        reference_speed_m_per_s: f64,
        reference_height_m: f64,
        roughness_length_m: f64,
    ) -> Result<Self, WindError> {
        if !(reference_speed_m_per_s.is_finite()
            && (0.0..=MAX_REFERENCE_SPEED_M_PER_S).contains(&reference_speed_m_per_s))
        {
            return Err(WindError(format!(
                "reference_speed_m_per_s ({reference_speed_m_per_s}) must be finite and in 0..={MAX_REFERENCE_SPEED_M_PER_S} m/s"
            )));
        }
        if !(roughness_length_m.is_finite()
            && (MIN_ROUGHNESS_LENGTH_M..=MAX_ROUGHNESS_LENGTH_M).contains(&roughness_length_m))
        {
            return Err(WindError(format!(
                "roughness_length_m ({roughness_length_m}) must be finite and in {MIN_ROUGHNESS_LENGTH_M}..={MAX_ROUGHNESS_LENGTH_M} m"
            )));
        }
        if !(reference_height_m.is_finite()
            && reference_height_m > roughness_length_m
            && reference_height_m <= MAX_REFERENCE_HEIGHT_M)
        {
            return Err(WindError(format!(
                "reference_height_m ({reference_height_m}) must be in ({roughness_length_m}, {MAX_REFERENCE_HEIGHT_M}] m"
            )));
        }
        let denom = portable_ln(reference_height_m / roughness_length_m);
        if !(denom.is_finite() && denom > 0.0) {
            return Err(WindError(format!(
                "reference_height_m ({reference_height_m}) must be separated above roughness_length_m ({roughness_length_m})"
            )));
        }
        let u_star = VON_KARMAN * reference_speed_m_per_s / denom;
        let spec = Self {
            seed,
            direction,
            reference_height_m,
            u_star_m_per_s: u_star,
            profile: MeanProfile::LogLaw { roughness_length_m, displacement_m: 0.0 },
            ..Self::default()
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates every parameter and range before allocating modes.
    ///
    /// # Errors
    /// Returns [`WindError`] naming the first invalid parameter.
    pub fn validate(&self) -> Result<(), WindError> {
        if !self.direction[0].is_finite() || !self.direction[1].is_finite() {
            return Err(WindError(format!("direction ({:?}) components must be finite", self.direction)));
        }
        let dir_len = (self.direction[0] * self.direction[0] + self.direction[1] * self.direction[1]).sqrt();
        if !(dir_len.is_finite() && dir_len >= 1.0e-12) {
            return Err(WindError(format!(
                "direction ({:?}) must have horizontal length >= 1e-12",
                self.direction
            )));
        }
        if !(self.ground_z_m.is_finite() && self.ground_z_m.abs() <= MAX_GROUND_Z_M) {
            return Err(WindError(format!(
                "ground_z_m ({}) must be finite and within ±{MAX_GROUND_Z_M} m",
                self.ground_z_m
            )));
        }
        if !(self.reference_height_m.is_finite()
            && self.reference_height_m > 0.0
            && self.reference_height_m <= MAX_REFERENCE_HEIGHT_M)
        {
            return Err(WindError(format!(
                "reference_height_m ({}) must be finite and in (0, {MAX_REFERENCE_HEIGHT_M}] m",
                self.reference_height_m
            )));
        }
        if !(self.u_star_m_per_s.is_finite()
            && (0.0..=MAX_FRICTION_VELOCITY_M_PER_S).contains(&self.u_star_m_per_s))
        {
            return Err(WindError(format!(
                "u_star_m_per_s ({}) must be finite and in 0..={MAX_FRICTION_VELOCITY_M_PER_S} m/s",
                self.u_star_m_per_s
            )));
        }
        match self.profile {
            MeanProfile::LogLaw { roughness_length_m, displacement_m } => {
                if !(roughness_length_m.is_finite()
                    && (MIN_ROUGHNESS_LENGTH_M..=MAX_ROUGHNESS_LENGTH_M).contains(&roughness_length_m))
                {
                    return Err(WindError(format!(
                        "roughness_length_m ({roughness_length_m}) must be finite and in {MIN_ROUGHNESS_LENGTH_M}..={MAX_ROUGHNESS_LENGTH_M} m"
                    )));
                }
                if !(displacement_m.is_finite() && (0.0..=MAX_REFERENCE_HEIGHT_M).contains(&displacement_m)) {
                    return Err(WindError(format!(
                        "displacement_m ({displacement_m}) must be finite and in 0..={MAX_REFERENCE_HEIGHT_M} m"
                    )));
                }
                let h_ref = self.reference_height_m - displacement_m;
                if h_ref <= roughness_length_m {
                    return Err(WindError(format!(
                        "reference_height_m ({}) minus displacement_m ({displacement_m}) must exceed roughness_length_m ({roughness_length_m})",
                        self.reference_height_m
                    )));
                }
                if self.u_star_m_per_s > 0.0 {
                    let u_adv = (self.u_star_m_per_s / VON_KARMAN) * portable_ln(h_ref / roughness_length_m);
                    if !(u_adv.is_finite()
                        && (MIN_ADVECTION_SPEED_M_PER_S..=MAX_ADVECTION_SPEED_M_PER_S).contains(&u_adv))
                    {
                        return Err(WindError(format!(
                            "LogLaw advection speed at reference_height_m ({u_adv} m/s) must be in {MIN_ADVECTION_SPEED_M_PER_S}..={MAX_ADVECTION_SPEED_M_PER_S} m/s when u_star_m_per_s > 0"
                        )));
                    }
                }
            }
            MeanProfile::PowerLaw { reference_speed_m_per_s, exponent, displacement_m } => {
                if !(reference_speed_m_per_s.is_finite()
                    && (0.0..=MAX_REFERENCE_SPEED_M_PER_S).contains(&reference_speed_m_per_s))
                {
                    return Err(WindError(format!(
                        "reference_speed_m_per_s ({reference_speed_m_per_s}) must be finite and in 0..={MAX_REFERENCE_SPEED_M_PER_S} m/s"
                    )));
                }
                if !(exponent.is_finite() && (0.0..=2.0).contains(&exponent)) {
                    return Err(WindError(format!("exponent ({exponent}) must be finite and in 0..=2")));
                }
                if !(displacement_m.is_finite() && (0.0..=MAX_REFERENCE_HEIGHT_M).contains(&displacement_m)) {
                    return Err(WindError(format!(
                        "displacement_m ({displacement_m}) must be finite and in 0..={MAX_REFERENCE_HEIGHT_M} m"
                    )));
                }
                if self.reference_height_m - displacement_m < MIN_EFFECTIVE_REFERENCE_HEIGHT_M {
                    return Err(WindError(format!(
                        "reference_height_m ({}) minus displacement_m ({displacement_m}) must be >= {MIN_EFFECTIVE_REFERENCE_HEIGHT_M} m",
                        self.reference_height_m
                    )));
                }
                if self.u_star_m_per_s > 0.0 && reference_speed_m_per_s < MIN_ADVECTION_SPEED_M_PER_S {
                    return Err(WindError(format!(
                        "PowerLaw reference_speed_m_per_s ({reference_speed_m_per_s}) must be >= {MIN_ADVECTION_SPEED_M_PER_S} m/s when u_star_m_per_s > 0"
                    )));
                }
            }
        }
        if self.mode_count == 0 || self.mode_count > MAX_WIND_MODES {
            return Err(WindError(format!(
                "mode_count ({}) must be in 1..={MAX_WIND_MODES}",
                self.mode_count
            )));
        }
        if !(self.min_frequency_hz.is_finite()
            && (MIN_GUST_FREQUENCY_HZ..MAX_GUST_FREQUENCY_HZ).contains(&self.min_frequency_hz))
        {
            return Err(WindError(format!(
                "min_frequency_hz ({}) must be finite and in [{MIN_GUST_FREQUENCY_HZ}, {MAX_GUST_FREQUENCY_HZ}) Hz",
                self.min_frequency_hz
            )));
        }
        if !(self.max_frequency_hz.is_finite()
            && self.max_frequency_hz > self.min_frequency_hz
            && self.max_frequency_hz <= MAX_GUST_FREQUENCY_HZ)
        {
            return Err(WindError(format!(
                "max_frequency_hz ({}) must be finite, > min_frequency_hz ({}), and <= {MAX_GUST_FREQUENCY_HZ} Hz",
                self.max_frequency_hz, self.min_frequency_hz
            )));
        }
        if !(self.lateral_scale.is_finite() && (0.0..=10.0).contains(&self.lateral_scale)) {
            return Err(WindError(format!(
                "lateral_scale ({}) must be finite and in 0..=10",
                self.lateral_scale
            )));
        }
        if !(self.vertical_scale.is_finite() && (0.0..=10.0).contains(&self.vertical_scale)) {
            return Err(WindError(format!(
                "vertical_scale ({}) must be finite and in 0..=10",
                self.vertical_scale
            )));
        }
        if !(self.lateral_spread.is_finite() && (0.0..=100.0).contains(&self.lateral_spread)) {
            return Err(WindError(format!(
                "lateral_spread ({}) must be finite and in 0..=100",
                self.lateral_spread
            )));
        }
        Ok(())
    }
}

/// One harmonic of a seekable gust component (`amplitude_m_per_s · cos(2π θ(x, t))`).
///
/// Exposed via [`AnalyticWind::u_harmonics`], [`AnalyticWind::v_harmonics`] and
/// [`AnalyticWind::w_harmonics`] so modal sway drivers (`TASK-S6-30`, `Gait::Sway`) can form
/// steady-state joint responses in closed form without time-stepping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GustHarmonic {
    /// Keyed cyclic frequency `n_m` in hertz (`b_m ≤ n_m < b_{m+1}`).
    pub frequency_hz: f64,
    /// Width `Δn_m = b_{m+1} − b_m` of the log-spaced frequency bin, hertz (`> 0`).
    pub bin_width_hz: f64,
    /// Peak sinusoid amplitude `A_m = √(2 ∫_{b_m}^{b_{m+1}} S(n) dn)`, metres per second (`≥ 0`).
    pub amplitude_m_per_s: f64,
    /// Keyed initial phase `φ_m` in `[0, 1)` turns at `x = 0, t = 0`.
    pub phase_turns: f64,
    /// Streamwise Taylor frozen-turbulence wavenumber `κ_{u,m} = n_m / U_adv`, cycles per metre.
    pub streamwise_wavenumber_per_m: f64,
    /// Cross-wind wavenumber `κ_{v,m}` along `e_v = ẑ × d̂`, cycles per metre.
    pub lateral_wavenumber_per_m: f64,
}

/// Stateless, seekable analytic atmospheric boundary-layer wind field (`TASK-S6-33`,
/// `docs/research/sway.md` §5).
///
/// Precomputes the wind-aligned basis and harmonic tables once at construction; [`WindField::velocity`]
/// performs no allocations and holds no mutable state, so arbitrary scrub order, parallel threads
/// and native/`wasm32` builds return identical `f64` bits.
///
/// Not for obstacle wakes, terrain channelling, thermal stratification or two-way momentum
/// coupling back onto the air: this field models horizontally homogeneous neutral surface-layer
/// turbulence under Taylor's frozen-turbulence hypothesis (`TASK-S14-14`'s air solver implements
/// [`WindField`] for coupled wakes and drag sinks).
#[derive(Clone, Debug, PartialEq)]
pub struct AnalyticWind {
    spec: WindSpec,
    /// Horizontal unit mean wind direction `d̂ = (d_x, d_y, 0)`.
    dir: Vec3,
    /// Horizontal unit cross-wind direction `e_v = ẑ × d̂ = (−d_y, d_x, 0)`.
    cross: Vec3,
    /// Zero-plane displacement height `d_0` above `ground_z_m`, metres.
    displacement_m: f64,
    /// Height above `ground_z_m + d_0` over which the gust envelope ramps linearly from `0` to `1`, metres.
    gust_ramp_m: f64,
    /// Reference height above displacement plane `z_eff = z_ref − d_0`, metres.
    effective_ref_height_m: f64,
    /// Mean wind and Taylor frozen-turbulence advection speed `U_adv = U(ground_z_m + z_ref)`, `m/s`.
    advection_speed_m_per_s: f64,
    /// Longitudinal (`u'`, along `d̂`) gust harmonics.
    u_modes: Vec<GustHarmonic>,
    /// Lateral (`v'`, along `e_v`) gust harmonics.
    v_modes: Vec<GustHarmonic>,
    /// Vertical (`w'`, along `ẑ`) gust harmonics.
    w_modes: Vec<GustHarmonic>,
}

/// `base^exponent` for `base > 0` via the cross-platform [`portable_ln`] and [`portable_exp`].
fn portable_pow(base: f64, exponent: f64) -> f64 {
    if !(base > 0.0 && base.is_finite()) {
        return 0.0;
    }
    if base == 1.0 || exponent == 0.0 {
        return 1.0;
    }
    if base < f64::MIN_POSITIVE {
        return if exponent > 0.0 { 0.0 } else { f64::INFINITY };
    }
    let arg = exponent * portable_ln(base);
    if arg < -700.0 {
        0.0
    } else if arg > 700.0 {
        f64::INFINITY
    } else {
        portable_exp(arg)
    }
}

/// Kaimal's dimensionless longitudinal surface-layer spectrum:
/// `n S_u(n) / u_*² = 105 f / (1 + 33 f)^{5/3}` for dimensionless frequency `f = n z / U(z) ≥ 0`
/// (Kaimal et al. 1972, Eq. 19; Simiu & Yeo 2019 §2.4.2).
///
/// Integrates over `f ∈ (0, ∞)` (`dn / n = df / f`) to `105 / 22 ≈ 4.7727` (`σ_u ≈ 2.185 u_*`).
#[must_use]
pub fn kaimal_u_reduced(f: f64) -> f64 {
    if !(f > 0.0 && f.is_finite()) {
        return 0.0;
    }
    105.0 * f / portable_pow(1.0 + 33.0 * f, 5.0 / 3.0)
}

/// Exact closed-form integral `∫_{f_lo}^{f_hi} [105 / (1 + 33 f)^{5/3}] df` of the longitudinal
/// Kaimal reduced spectrum (`= ∫_{n_lo}^{n_hi} S_u(n) dn / u_*²`), dimensionless:
/// `(105 / 22) [(1 + 33 f_lo)^{−2/3} − (1 + 33 f_hi)^{−2/3}]`.
#[must_use]
pub fn kaimal_u_variance_fraction(f_lo: f64, f_hi: f64) -> f64 {
    if !(f_lo.is_finite() && f_hi.is_finite() && f_hi > f_lo && f_hi > 0.0) {
        return 0.0;
    }
    let lo = f_lo.max(0.0);
    (105.0 / 22.0)
        * (portable_pow(1.0 + 33.0 * lo, -2.0 / 3.0) - portable_pow(1.0 + 33.0 * f_hi, -2.0 / 3.0)).max(0.0)
}

/// Kaimal's dimensionless lateral cross-wind surface-layer spectrum:
/// `n S_v(n) / u_*² = 17 f / (1 + 9.5 f)^{5/3}` for `f ≥ 0` (Kaimal et al. 1972, Eq. 20).
///
/// Integrates over `f ∈ (0, ∞)` to `51 / 19 ≈ 2.6842` (`σ_v ≈ 1.638 u_*`).
#[must_use]
pub fn kaimal_v_reduced(f: f64) -> f64 {
    if !(f > 0.0 && f.is_finite()) {
        return 0.0;
    }
    17.0 * f / portable_pow(1.0 + 9.5 * f, 5.0 / 3.0)
}

/// Kaimal's dimensionless vertical surface-layer spectrum:
/// `n S_w(n) / u_*² = 2 f / (1 + 5.3 f^{5/3})` for `f ≥ 0` (Kaimal et al. 1972, Eq. 21).
#[must_use]
pub fn kaimal_w_reduced(f: f64) -> f64 {
    if !(f > 0.0 && f.is_finite()) {
        return 0.0;
    }
    2.0 * f / (1.0 + 5.3 * portable_pow(f, 5.0 / 3.0))
}

const fn substream(axis: u64, slot: u64) -> u64 {
    (axis << 8) | slot
}

impl AnalyticWind {
    /// Builds a validated, stateless [`AnalyticWind`] field from `spec`.
    ///
    /// # Errors
    /// Returns [`WindError`] if `spec` fails [`WindSpec::validate`].
    pub fn new(spec: WindSpec) -> Result<Self, WindError> {
        spec.validate()?;
        let len = (spec.direction[0] * spec.direction[0] + spec.direction[1] * spec.direction[1]).sqrt();
        let (dx, dy) = (spec.direction[0] / len, spec.direction[1] / len);
        let dir = Vec3::new(dx, dy, 0.0);
        let cross = Vec3::new(-dy, dx, 0.0);

        let (displacement_m, gust_ramp_m, effective_ref_height_m, advection_speed_m_per_s) =
            match spec.profile {
                MeanProfile::LogLaw { roughness_length_m, displacement_m } => {
                    let h_ref = spec.reference_height_m - displacement_m;
                    let u_adv = if spec.u_star_m_per_s == 0.0 {
                        0.0
                    } else {
                        (spec.u_star_m_per_s / VON_KARMAN) * portable_ln(h_ref / roughness_length_m)
                    };
                    (displacement_m, roughness_length_m, h_ref, u_adv)
                }
                MeanProfile::PowerLaw { reference_speed_m_per_s, displacement_m, .. } => {
                    let h_ref = spec.reference_height_m - displacement_m;
                    let ramp = 0.05_f64.min(0.5 * h_ref);
                    (displacement_m, ramp, h_ref, reference_speed_m_per_s)
                }
            };

        let mut wind = Self {
            spec,
            dir,
            cross,
            displacement_m,
            gust_ramp_m,
            effective_ref_height_m,
            advection_speed_m_per_s,
            u_modes: Vec::new(),
            v_modes: Vec::new(),
            w_modes: Vec::new(),
        };

        if spec.u_star_m_per_s > 0.0 && advection_speed_m_per_s > 0.0 {
            let edges = log_bin_edges(spec.min_frequency_hz, spec.max_frequency_hz, spec.mode_count);
            wind.u_modes = wind.build_component(&edges, 0, 1.0, |w, n| w.target_psd_u(n));
            if spec.lateral_scale > 0.0 {
                wind.v_modes = wind.build_component(&edges, 1, spec.lateral_scale, |w, n| w.target_psd_v(n));
            }
            if spec.vertical_scale > 0.0 {
                wind.w_modes = wind.build_component(&edges, 2, spec.vertical_scale, |w, n| w.target_psd_w(n));
            }
        }

        Ok(wind)
    }

    /// A validated still-air [`AnalyticWind`] (`u_* = 0`, `U(z) = 0`, zero gust modes;
    /// `velocity(x, t) == Vec3::ZERO` everywhere).
    #[must_use]
    pub fn calm() -> Self {
        Self::new(WindSpec { u_star_m_per_s: 0.0, ..WindSpec::default() })
            .expect("calm default WindSpec is always valid")
    }

    /// The validated [`WindSpec`] this field was built from.
    #[must_use]
    pub const fn spec(&self) -> &WindSpec {
        &self.spec
    }

    /// Unit horizontal mean wind vector `d̂ = (d_x, d_y, 0)` in the world's frame, dimensionless.
    #[must_use]
    pub const fn direction(&self) -> Vec3 {
        self.dir
    }

    /// Unit horizontal cross-wind vector `e_v = ẑ × d̂ = (−d_y, d_x, 0)` in the world's frame,
    /// dimensionless.
    #[must_use]
    pub const fn crosswind_direction(&self) -> Vec3 {
        self.cross
    }

    /// Taylor frozen-turbulence advection speed `U_adv = U(ground_z_m + reference_height_m)`,
    /// metres per second (`0` in calm air).
    #[must_use]
    pub const fn advection_speed_m_per_s(&self) -> f64 {
        self.advection_speed_m_per_s
    }

    /// Monin–Obukhov dimensionless reduced frequency `f = n (z_ref − d_0) / U_adv` at cyclic
    /// frequency `frequency_hz` (`0` when `frequency_hz <= 0` or `U_adv == 0`).
    #[must_use]
    pub fn reduced_frequency(&self, frequency_hz: f64) -> f64 {
        if !(frequency_hz > 0.0 && frequency_hz.is_finite() && self.advection_speed_m_per_s > 0.0) {
            return 0.0;
        }
        frequency_hz * self.effective_ref_height_m / self.advection_speed_m_per_s
    }

    /// Continuous target longitudinal one-sided Kaimal power spectral density `S_u(n)` in
    /// `(m/s)² / Hz` at `frequency_hz` (`n > 0`).
    #[must_use]
    pub fn target_psd_u(&self, frequency_hz: f64) -> f64 {
        if !(frequency_hz > 0.0 && frequency_hz.is_finite()) || self.spec.u_star_m_per_s == 0.0 {
            return 0.0;
        }
        let u2 = self.spec.u_star_m_per_s * self.spec.u_star_m_per_s;
        (u2 / frequency_hz) * kaimal_u_reduced(self.reduced_frequency(frequency_hz))
    }

    /// Continuous target lateral one-sided Kaimal power spectral density `S_v(n)` in `(m/s)² / Hz`
    /// at `frequency_hz` (`n > 0`), before `lateral_scale²` is applied (`target_psd_v` is the raw
    /// Kaimal `S_v`).
    #[must_use]
    pub fn target_psd_v(&self, frequency_hz: f64) -> f64 {
        if !(frequency_hz > 0.0 && frequency_hz.is_finite()) || self.spec.u_star_m_per_s == 0.0 {
            return 0.0;
        }
        let u2 = self.spec.u_star_m_per_s * self.spec.u_star_m_per_s;
        (u2 / frequency_hz) * kaimal_v_reduced(self.reduced_frequency(frequency_hz))
    }

    /// Continuous target vertical one-sided Kaimal power spectral density `S_w(n)` in `(m/s)² / Hz`
    /// at `frequency_hz` (`n > 0`), before `vertical_scale²` is applied.
    #[must_use]
    pub fn target_psd_w(&self, frequency_hz: f64) -> f64 {
        if !(frequency_hz > 0.0 && frequency_hz.is_finite()) || self.spec.u_star_m_per_s == 0.0 {
            return 0.0;
        }
        let u2 = self.spec.u_star_m_per_s * self.spec.u_star_m_per_s;
        (u2 / frequency_hz) * kaimal_w_reduced(self.reduced_frequency(frequency_hz))
    }

    /// Steady mean horizontal wind speed `U(z)` in `m/s` at world elevation `world_z_m` (metres).
    #[must_use]
    pub fn mean_speed_at_z(&self, world_z_m: f64) -> f64 {
        let h = world_z_m - self.spec.ground_z_m - self.displacement_m;
        if !(h > 0.0 && h.is_finite()) {
            return 0.0;
        }
        let h = h.min(MAX_EVAL_HEIGHT_M);
        match self.spec.profile {
            MeanProfile::LogLaw { roughness_length_m, .. } => {
                if h <= roughness_length_m || self.spec.u_star_m_per_s == 0.0 {
                    0.0
                } else {
                    (self.spec.u_star_m_per_s / VON_KARMAN) * portable_ln(h / roughness_length_m)
                }
            }
            MeanProfile::PowerLaw { reference_speed_m_per_s, exponent, .. } => {
                if reference_speed_m_per_s == 0.0 {
                    0.0
                } else if exponent == 0.0 {
                    reference_speed_m_per_s
                } else {
                    reference_speed_m_per_s * portable_pow(h / self.effective_ref_height_m, exponent)
                }
            }
        }
    }

    /// Steady mean wind velocity vector `U(x.z) d̂` in `m/s` in the world's frame at `x` (metres).
    #[must_use]
    pub fn mean_velocity(&self, x: Vec3) -> Vec3 {
        let speed = self.mean_speed_at_z(x.z);
        if speed == 0.0 { Vec3::ZERO } else { self.dir * speed }
    }

    /// Near-ground gust boundary-layer envelope `g(z) ∈ [0, 1]` at world elevation `world_z_m`:
    /// `0` at and below `ground_z_m + d_0` (no wind underground), ramping linearly to `1` across
    /// the roughness layer `gust_ramp_m`, and identically `1` throughout the boundary layer above.
    #[must_use]
    pub fn gust_envelope_at_z(&self, world_z_m: f64) -> f64 {
        let h = world_z_m - self.spec.ground_z_m - self.displacement_m;
        if !(h > 0.0 && h.is_finite()) {
            0.0
        } else if h >= self.gust_ramp_m {
            1.0
        } else {
            h / self.gust_ramp_m
        }
    }

    /// Longitudinal (`u'`, along `d̂`) gust harmonics.
    #[must_use]
    pub fn u_harmonics(&self) -> &[GustHarmonic] {
        &self.u_modes
    }

    /// Lateral (`v'`, along `e_v = ẑ × d̂`) gust harmonics.
    #[must_use]
    pub fn v_harmonics(&self) -> &[GustHarmonic] {
        &self.v_modes
    }

    /// Vertical (`w'`, along `ẑ`) gust harmonics.
    #[must_use]
    pub fn w_harmonics(&self) -> &[GustHarmonic] {
        &self.w_modes
    }

    /// Phase of `harmonic` at world position `x` (metres) and scene instant `t`, reduced modulo one
    /// turn into `[−½, ½]` turns with no catastrophic cancellation across [`Time`] spans or large
    /// streamwise coordinates.
    #[must_use]
    pub fn harmonic_phase_turns(&self, harmonic: &GustHarmonic, x: Vec3, t: Time) -> f64 {
        let x_u = self.dir.dot(x);
        let x_v = self.cross.dot(x);
        let tau_adv =
            if self.advection_speed_m_per_s > 0.0 { x_u / self.advection_speed_m_per_s } else { 0.0 };
        let t_adv = if tau_adv == 0.0 || !tau_adv.is_finite() { t } else { t.add_exact(-tau_adv) };
        let t_adv = if t_adv.is_finite() { t_adv } else { t };
        let lat_turns = if harmonic.lateral_wavenumber_per_m == 0.0 {
            0.0
        } else {
            let lat = harmonic.lateral_wavenumber_per_m * x_v;
            if lat.is_finite() { lat - lat.round() } else { 0.0 }
        };
        let raw = (turns(harmonic.frequency_hz, t_adv) - lat_turns) + harmonic.phase_turns;
        raw - raw.round()
    }

    /// Wind-aligned fluctuating gust components `[u', v', w']` in `m/s` along `(d̂, e_v, ẑ)` at
    /// world position `x` (metres) and scene instant `t`.
    #[must_use]
    pub fn gust_components(&self, x: Vec3, t: Time) -> [f64; 3] {
        if self.u_modes.is_empty() && self.v_modes.is_empty() && self.w_modes.is_empty() {
            return [0.0; 3];
        }
        let env = self.gust_envelope_at_z(x.z);
        if env == 0.0 {
            return [0.0; 3];
        }
        let x_u = self.dir.dot(x);
        let x_v = self.cross.dot(x);
        let tau_adv = x_u / self.advection_speed_m_per_s;
        let t_adv = if tau_adv == 0.0 || !tau_adv.is_finite() { t } else { t.add_exact(-tau_adv) };
        let t_adv = if t_adv.is_finite() { t_adv } else { t };
        let sum_modes = |modes: &[GustHarmonic]| -> f64 {
            let mut sum = 0.0;
            for mode in modes {
                let lat_turns = if mode.lateral_wavenumber_per_m == 0.0 {
                    0.0
                } else {
                    let lat = mode.lateral_wavenumber_per_m * x_v;
                    if lat.is_finite() { lat - lat.round() } else { 0.0 }
                };
                let phase = (turns(mode.frequency_hz, t_adv) - lat_turns) + mode.phase_turns;
                sum += mode.amplitude_m_per_s * cos_turns(phase);
            }
            env * sum
        };
        [sum_modes(&self.u_modes), sum_modes(&self.v_modes), sum_modes(&self.w_modes)]
    }

    /// World-frame zero-mean fluctuating gust velocity `u' d̂ + v' e_v + w' ẑ` in `m/s` at `x`
    /// (metres) and scene instant `t`.
    #[must_use]
    pub fn gust_velocity(&self, x: Vec3, t: Time) -> Vec3 {
        let [gu, gv, gw] = self.gust_components(x, t);
        if gu == 0.0 && gv == 0.0 && gw == 0.0 {
            Vec3::ZERO
        } else {
            self.dir * gu + self.cross * gv + Vec3::new(0.0, 0.0, gw)
        }
    }

    fn build_component(
        &self,
        edges: &[f64],
        axis: u64,
        scale: f64,
        psd: impl Fn(&Self, f64) -> f64,
    ) -> Vec<GustHarmonic> {
        let count = edges.len() - 1;
        let mut out = Vec::with_capacity(count);
        for m in 0..count {
            let (b_lo, b_hi) = (edges[m], edges[m + 1]);
            let bin_width_hz = b_hi - b_lo;
            let mid = 0.5 * (b_lo + b_hi);
            let half = 0.5 * bin_width_hz;
            let off = half * GL3_OFFSET;
            let bin_variance = half
                * ((5.0 / 9.0) * psd(self, mid - off)
                    + (8.0 / 9.0) * psd(self, mid)
                    + (5.0 / 9.0) * psd(self, mid + off));
            let amplitude_m_per_s = scale * (2.0 * bin_variance.max(0.0)).sqrt();

            let u_freq = unit(self.spec.seed, STREAM_WIND, substream(axis, SLOT_FREQUENCY), m as u64);
            let frequency_hz = b_lo + u_freq * bin_width_hz;
            let phase_turns = unit(self.spec.seed, STREAM_WIND, substream(axis, SLOT_PHASE), m as u64);
            let streamwise_wavenumber_per_m = frequency_hz / self.advection_speed_m_per_s;
            let lateral_wavenumber_per_m = if self.spec.lateral_spread == 0.0 {
                0.0
            } else {
                let z =
                    gaussian(keyed(self.spec.seed, STREAM_WIND, substream(axis, SLOT_LATERAL_K), m as u64));
                self.spec.lateral_spread * streamwise_wavenumber_per_m * z
            };
            out.push(GustHarmonic {
                frequency_hz,
                bin_width_hz,
                amplitude_m_per_s,
                phase_turns,
                streamwise_wavenumber_per_m,
                lateral_wavenumber_per_m,
            });
        }
        out
    }
}

impl WindField for AnalyticWind {
    fn velocity(&self, x: Vec3, t: Time) -> Vec3 {
        if self.u_modes.is_empty() && self.v_modes.is_empty() && self.w_modes.is_empty() {
            return self.mean_velocity(x);
        }
        self.mean_velocity(x) + self.gust_velocity(x, t)
    }
}

/// `count + 1` log-spaced frequency bin edges spanning `[min_hz, max_hz]`, portable across targets.
fn log_bin_edges(min_hz: f64, max_hz: f64, count: usize) -> Vec<f64> {
    let log_ratio = portable_ln(max_hz / min_hz);
    let mut edges = Vec::with_capacity(count + 1);
    edges.push(min_hz);
    for k in 1..count {
        edges.push(min_hz * portable_exp((k as f64 / count as f64) * log_ratio));
    }
    edges.push(max_hz);
    edges
}

#[cfg(test)]
mod tests;
