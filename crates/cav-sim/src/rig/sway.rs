//! Closed-form modal wind-sway driver (`Gait::Sway`, `TASK-S6-30`; `docs/research/sway.md` §2.1–2.2).
//!
//! Models an articulated tree or cantilever rig (`RigSpec`) as rigid pieces joined by beam-theory
//! rotational springs (`k_i = E_i I_i / ℓ_i`, with the root joint `k_0 = 2 E_0 I_0 / ℓ_0` because the
//! clamp plane sits half a segment below the first joint's centre) and stiffness-proportional modal
//! damping `ζ_r = ζ (ω_r / ω_1)`. Driven in closed form by the stateless Kaimal gust harmonics of
//! [`cav_core::wind::AnalyticWind`] (`TASK-S6-33`), every joint rotation at any scene [`Time`] is a
//! pure function evaluation through [`cav_core::trig::sin_cos_turns`]: no time-stepping solver, no
//! mutable state, and **no platform transcendentals or `mul_add`** (native and `wasm32` builds
//! produce identical `f64` bits).

use std::collections::VecDeque;
use std::f64::consts::{PI, SQRT_2, TAU};
use std::sync::{Arc, Mutex, OnceLock};

use cav_core::forward::Reader;
use cav_core::portable::{exp as portable_exp, ln as portable_ln};
use cav_core::sway::{
    HarmonicSwaySample, MergeResidualPiece, TowerMergeKernel, centre_of_mass_harmonic, finite_vec3, norm2,
    radial_vertical_complex_displacement, radial_vertical_displacement, rigid_lean_harmonics,
};
use cav_core::time::Time;
use cav_core::trig::sin_cos_turns;
use cav_core::wind::{
    AnalyticWind, DEFAULT_LATERAL_SPREAD, DEFAULT_MAX_FREQUENCY_HZ, DEFAULT_MIN_FREQUENCY_HZ,
    DEFAULT_MODE_COUNT, DEFAULT_REFERENCE_HEIGHT_M, DEFAULT_ROUGHNESS_LENGTH_M, GustHarmonic,
    MAX_ADVECTION_SPEED_M_PER_S, MAX_FRICTION_VELOCITY_M_PER_S, MAX_GROUND_Z_M, MAX_GUST_FREQUENCY_HZ,
    MAX_REFERENCE_HEIGHT_M, MAX_REFERENCE_SPEED_M_PER_S, MAX_ROUGHNESS_LENGTH_M, MAX_WIND_MODES,
    MIN_ADVECTION_SPEED_M_PER_S, MIN_EFFECTIVE_REFERENCE_HEIGHT_M, MIN_GUST_FREQUENCY_HZ,
    MIN_ROUGHNESS_LENGTH_M, MeanProfile, VON_KARMAN, WindSpec,
};
use cav_core::{Pose, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{BoneSpec, MAX_BONES};

/// Standard sea-level dry air density `ρ_air`, kilograms per cubic metre (`1.225 kg/m³`).
pub const DEFAULT_AIR_DENSITY_KG_PER_M3: f64 = 1.225;

/// Lower bound on air density `ρ_air`, kilograms per cubic metre.
pub const MIN_AIR_DENSITY_KG_PER_M3: f64 = 1.0e-6;

/// Upper bound on air density `ρ_air`, kilograms per cubic metre.
pub const MAX_AIR_DENSITY_KG_PER_M3: f64 = 100.0;

/// Lower bound on Young's modulus `E` along the grain, pascals (`1 Pa`).
pub const MIN_YOUNGS_MODULUS_PA: f64 = 1.0;

/// Upper bound on Young's modulus `E` along the grain, pascals (`10 TPa`).
pub const MAX_YOUNGS_MODULUS_PA: f64 = 1.0e13;

/// Lower bound on cross-section radius `r`, metres (`0.1 mm`).
pub const MIN_SECTION_RADIUS_M: f64 = 1.0e-4;

/// Upper bound on cross-section radius `r`, metres.
pub const MAX_SECTION_RADIUS_M: f64 = 50.0;

/// Lower bound on a piece's beam length `ℓ`, metres (`0.1 mm`).
pub const MIN_SEGMENT_LENGTH_M: f64 = 1.0e-4;

/// Upper bound on a piece's beam length `ℓ`, metres.
pub const MAX_SEGMENT_LENGTH_M: f64 = 200.0;

/// Lower bound on first-mode damping ratio `ζ`, dimensionless.
pub const MIN_DAMPING_RATIO: f64 = 1.0e-6;

/// Upper bound on first-mode damping ratio `ζ`, dimensionless.
pub const MAX_DAMPING_RATIO: f64 = 1.0;

/// Upper bound on aerodynamic drag coefficient `C_d`, dimensionless.
pub const MAX_DRAG_COEFFICIENT: f64 = 20.0;

/// Upper bound on explicit effective drag area `C_d A_ref`, square metres.
pub const MAX_DRAG_AREA_M2: f64 = 1.0e5;

/// Lower bound on explicit piece rotational inertia about its centre, `kg·m²`.
pub const MIN_JOINT_INERTIA_KG_M2: f64 = 1.0e-12;

/// Upper bound on explicit piece rotational inertia about its centre, `kg·m²`.
pub const MAX_JOINT_INERTIA_KG_M2: f64 = 1.0e12;

/// Lower bound on dynamic piece mass `bone.mass` under [`super::Gait::Sway`], kilograms (`1 mg`).
pub const MIN_SWAY_BONE_MASS_KG: f64 = 1.0e-6;

/// Upper bound on dynamic piece mass `bone.mass` under [`super::Gait::Sway`], kilograms.
pub const MAX_SWAY_BONE_MASS_KG: f64 = 1.0e12;

/// Default root-joint boundary stiffness factor (`2.0`, so `k_0 = 2 E I / ℓ`: the clamp plane sits
/// half a segment from the first piece's centre, giving `O(1/N²)` frequency convergence;
/// `docs/research/sway.md` §2.1 B1).
pub const DEFAULT_BASE_STIFFNESS_FACTOR: f64 = 2.0;

/// Lower bound on `base_stiffness_factor`, dimensionless.
pub const MIN_BASE_STIFFNESS_FACTOR: f64 = 1.0e-3;

/// Upper bound on `base_stiffness_factor`, dimensionless.
pub const MAX_BASE_STIFFNESS_FACTOR: f64 = 10.0;

/// Default number of lowest structural bending modes retained per horizontal plane (`8`).
pub const DEFAULT_SWAY_MODES: usize = 8;

/// Maximum number of structural bending modes retained per horizontal plane ([`MAX_BONES`]).
pub const MAX_SWAY_MODES: usize = MAX_BONES;

/// Upper bound on dimensionless sway response multiplier `scale`.
pub const MAX_SWAY_SCALE: f64 = 100.0;

/// Lower bound on Vogel crown-reconfiguration exponent `β` (`F ∝ U^{2 + β}`, `sway.md` §5).
pub const MIN_VOGEL_EXPONENT: f64 = -2.0;

/// Upper bound on Vogel crown-reconfiguration exponent `β`.
pub const MAX_VOGEL_EXPONENT: f64 = 0.5;

/// Maximum magnitude of each coordinate of `anchor`, metres (`100 000 km`).
pub const MAX_ANCHOR_COORD_M: f64 = MAX_GROUND_Z_M;

/// Maximum cyclic Jacobi sweeps for an `N × N` (`N ≤ 64`) symmetric eigenvalue solve.
const MAX_JACOBI_SWEEPS: usize = 48;

const fn default_wind_seed() -> u64 {
    2026
}

const fn default_wind_direction() -> [f64; 2] {
    [1.0, 0.0]
}

const fn default_ref_height() -> f64 {
    DEFAULT_REFERENCE_HEIGHT_M
}

const fn default_roughness_length() -> f64 {
    DEFAULT_ROUGHNESS_LENGTH_M
}

const fn default_gust_harmonics() -> usize {
    DEFAULT_MODE_COUNT
}

const fn default_min_freq() -> f64 {
    DEFAULT_MIN_FREQUENCY_HZ
}

const fn default_max_freq() -> f64 {
    DEFAULT_MAX_FREQUENCY_HZ
}

const fn default_lateral_spread() -> f64 {
    DEFAULT_LATERAL_SPREAD
}

const fn default_air_density() -> f64 {
    DEFAULT_AIR_DENSITY_KG_PER_M3
}

const fn default_base_factor() -> f64 {
    DEFAULT_BASE_STIFFNESS_FACTOR
}

const fn default_sway_modes() -> usize {
    DEFAULT_SWAY_MODES
}

const fn one_f64() -> f64 {
    1.0
}

const fn yes() -> bool {
    true
}

/// Vertical mean wind shear law `U(z)` above `ground_z` for [`SwayWindSpec`] (`sway.md` §5).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum SwayWindProfile {
    /// Neutral Monin–Obukhov logarithmic profile `U(z) = (u_* / κ) ln((h − d_0) / z_0)` above `z_0`.
    LogLaw {
        /// Aerodynamic roughness length `z_0`, metres (`1e-6` to `1e3`).
        #[serde(default = "default_roughness_length")]
        #[schemars(range(min = 1.0e-6, max = 1.0e3))]
        #[schemars(extend("x-unit" = "m"))]
        roughness_length: f64,
        /// Canopy zero-plane displacement height `d_0`, metres (`0` to `1e6`).
        #[serde(default)]
        #[schemars(range(min = 0.0, max = 1.0e6))]
        #[schemars(extend("x-unit" = "m"))]
        displacement: f64,
    },
    /// Engineering power-law shear profile `U(z) = U_ref ((h − d_0) / (z_ref − d_0))^α` above `d_0`.
    PowerLaw {
        /// Mean wind speed `U_ref` at `ground_z + reference_height`, metres per second (`0` to `200`).
        #[schemars(range(min = 0.0, max = 200.0))]
        #[schemars(extend("x-unit" = "m/s"))]
        reference_speed: f64,
        /// Dimensionless Hellmann shear exponent `α` (`0` to `2`).
        #[schemars(range(min = 0.0, max = 2.0))]
        #[schemars(extend("x-unit" = "1"))]
        exponent: f64,
        /// Canopy zero-plane displacement height `d_0`, metres (`0` to `1e6`).
        #[serde(default)]
        #[schemars(range(min = 0.0, max = 1.0e6))]
        #[schemars(extend("x-unit" = "m"))]
        displacement: f64,
    },
}

impl Default for SwayWindProfile {
    fn default() -> Self {
        Self::LogLaw { roughness_length: DEFAULT_ROUGHNESS_LENGTH_M, displacement: 0.0 }
    }
}

/// Scene-serialisable parameters of the [`AnalyticWind`] field driving [`SwaySpec`] (`TASK-S6-33`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SwayWindSpec {
    /// Deterministic key for [`cav_core::cadence::keyed`] gust draws on `STREAM_WIND`.
    #[serde(default = "default_wind_seed")]
    pub seed: u64,
    /// Horizontal direction `[d_x, d_y]` (`x` east, `y` north) toward which the mean wind blows
    /// (normalised internally; must have non-zero length).
    #[serde(default = "default_wind_direction")]
    #[schemars(extend("x-unit" = "1"))]
    pub direction: [f64; 2],
    /// Elevation `z` of the ground plane in the rig's rest frame, metres.
    #[serde(default)]
    #[schemars(range(min = -1.0e8, max = 1.0e8))]
    #[schemars(extend("x-unit" = "m"))]
    pub ground_z: f64,
    /// Meteorological reference height `z_ref` above `ground_z`, metres (`> 0`, at most `1e6`).
    #[serde(default = "default_ref_height")]
    #[schemars(range(max = 1.0e6), extend("exclusiveMinimum" = 0.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub reference_height: f64,
    /// Friction velocity `u_*`, metres per second (`0` to `100`; `0` disables gusts).
    #[schemars(range(min = 0.0, max = 100.0))]
    #[schemars(extend("x-unit" = "m/s"))]
    pub u_star: f64,
    /// Vertical mean wind shear profile `U(z)`.
    #[serde(default)]
    pub profile: SwayWindProfile,
    /// Number of log-spaced Kaimal gust sinusoids per active component (`1` to `4096`).
    #[serde(default = "default_gust_harmonics")]
    #[schemars(range(min = 1, max = 4096))]
    pub gust_harmonics: usize,
    /// Lower edge of the synthesised gust frequency band, hertz (`1e-6` to `< max_frequency`).
    #[serde(default = "default_min_freq")]
    #[schemars(range(min = 1.0e-6, max = 1000.0))]
    #[schemars(extend("x-unit" = "Hz"))]
    pub min_frequency: f64,
    /// Upper edge of the synthesised gust frequency band, hertz (`> min_frequency`, at most `1000`).
    #[serde(default = "default_max_freq")]
    #[schemars(range(max = 1000.0), extend("exclusiveMinimum" = 1.0e-6))]
    #[schemars(extend("x-unit" = "Hz"))]
    pub max_frequency: f64,
    /// Dimensionless amplitude multiplier on lateral cross-wind Kaimal gusts `v'` (`0` to `10`).
    #[serde(default = "one_f64")]
    #[schemars(range(min = 0.0, max = 10.0))]
    #[schemars(extend("x-unit" = "1"))]
    pub lateral_scale: f64,
    /// Dimensionless cross-wind wavenumber spread `σ_v` (`0` to `100`).
    #[serde(default = "default_lateral_spread")]
    #[schemars(range(min = 0.0, max = 100.0))]
    #[schemars(extend("x-unit" = "1"))]
    pub lateral_spread: f64,
}

impl Default for SwayWindSpec {
    fn default() -> Self {
        Self {
            seed: 2026,
            direction: [1.0, 0.0],
            ground_z: 0.0,
            reference_height: DEFAULT_REFERENCE_HEIGHT_M,
            u_star: 0.50,
            profile: SwayWindProfile::default(),
            gust_harmonics: DEFAULT_MODE_COUNT,
            min_frequency: DEFAULT_MIN_FREQUENCY_HZ,
            max_frequency: DEFAULT_MAX_FREQUENCY_HZ,
            lateral_scale: 1.0,
            lateral_spread: DEFAULT_LATERAL_SPREAD,
        }
    }
}

impl SwayWindSpec {
    /// Converts this scene wind specification into [`cav_core::wind::WindSpec`].
    #[must_use]
    pub const fn to_core_spec(&self) -> WindSpec {
        let profile = match self.profile {
            SwayWindProfile::LogLaw { roughness_length, displacement } => {
                MeanProfile::LogLaw { roughness_length_m: roughness_length, displacement_m: displacement }
            }
            SwayWindProfile::PowerLaw { reference_speed, exponent, displacement } => MeanProfile::PowerLaw {
                reference_speed_m_per_s: reference_speed,
                exponent,
                displacement_m: displacement,
            },
        };
        WindSpec {
            seed: self.seed,
            direction: self.direction,
            ground_z_m: self.ground_z,
            reference_height_m: self.reference_height,
            u_star_m_per_s: self.u_star,
            profile,
            mode_count: self.gust_harmonics,
            min_frequency_hz: self.min_frequency,
            max_frequency_hz: self.max_frequency,
            lateral_scale: self.lateral_scale,
            vertical_scale: 0.0,
            lateral_spread: self.lateral_spread,
        }
    }

    /// Validates every field of `self`, naming the exact schema path under `at` on failure.
    ///
    /// # Errors
    /// Returns the first invalid parameter's path and reason.
    pub fn validate(&self, at: &str) -> Result<(), String> {
        if !self.direction[0].is_finite() || !self.direction[1].is_finite() {
            return Err(format!("{at}.direction: {:?} must be finite", self.direction));
        }
        let dir_len = (self.direction[0] * self.direction[0] + self.direction[1] * self.direction[1]).sqrt();
        if !(dir_len.is_finite() && dir_len >= 1.0e-12) {
            return Err(format!("{at}.direction: {:?} must have horizontal length >= 1e-12", self.direction));
        }
        if !(self.ground_z.is_finite() && self.ground_z.abs() <= MAX_GROUND_Z_M) {
            return Err(format!(
                "{at}.ground_z: {} m must be finite and within ±{MAX_GROUND_Z_M}",
                self.ground_z
            ));
        }
        if !(self.reference_height.is_finite()
            && self.reference_height > 0.0
            && self.reference_height <= MAX_REFERENCE_HEIGHT_M)
        {
            return Err(format!(
                "{at}.reference_height: {} m must be above 0 and at most {MAX_REFERENCE_HEIGHT_M}",
                self.reference_height
            ));
        }
        if !(self.u_star.is_finite() && (0.0..=MAX_FRICTION_VELOCITY_M_PER_S).contains(&self.u_star)) {
            return Err(format!(
                "{at}.u_star: {} m/s must be from 0 to {MAX_FRICTION_VELOCITY_M_PER_S}",
                self.u_star
            ));
        }
        match self.profile {
            SwayWindProfile::LogLaw { roughness_length, displacement } => {
                let p_at = format!("{at}.profile.LogLaw");
                if !(roughness_length.is_finite()
                    && (MIN_ROUGHNESS_LENGTH_M..=MAX_ROUGHNESS_LENGTH_M).contains(&roughness_length))
                {
                    return Err(format!(
                        "{p_at}.roughness_length: {roughness_length} m must be in {MIN_ROUGHNESS_LENGTH_M}..={MAX_ROUGHNESS_LENGTH_M}"
                    ));
                }
                if !(displacement.is_finite() && (0.0..=MAX_REFERENCE_HEIGHT_M).contains(&displacement)) {
                    return Err(format!(
                        "{p_at}.displacement: {displacement} m must be from 0 to {MAX_REFERENCE_HEIGHT_M}"
                    ));
                }
                let h_ref = self.reference_height - displacement;
                if h_ref <= roughness_length {
                    return Err(format!(
                        "{at}.reference_height: {} m minus `{p_at}.displacement` ({displacement} m) must exceed `{p_at}.roughness_length` ({roughness_length} m)",
                        self.reference_height
                    ));
                }
                if self.u_star > 0.0 {
                    let u_adv = (self.u_star / VON_KARMAN) * portable_ln(h_ref / roughness_length);
                    if !(u_adv.is_finite()
                        && (MIN_ADVECTION_SPEED_M_PER_S..=MAX_ADVECTION_SPEED_M_PER_S).contains(&u_adv))
                    {
                        return Err(format!(
                            "{at}.u_star: derived advection speed {u_adv} m/s must be in {MIN_ADVECTION_SPEED_M_PER_S}..={MAX_ADVECTION_SPEED_M_PER_S}"
                        ));
                    }
                }
            }
            SwayWindProfile::PowerLaw { reference_speed, exponent, displacement } => {
                let p_at = format!("{at}.profile.PowerLaw");
                if !(reference_speed.is_finite()
                    && (0.0..=MAX_REFERENCE_SPEED_M_PER_S).contains(&reference_speed))
                {
                    return Err(format!(
                        "{p_at}.reference_speed: {reference_speed} m/s must be from 0 to {MAX_REFERENCE_SPEED_M_PER_S}"
                    ));
                }
                if !(exponent.is_finite() && (0.0..=2.0).contains(&exponent)) {
                    return Err(format!("{p_at}.exponent: {exponent} must be from 0 to 2"));
                }
                if !(displacement.is_finite() && (0.0..=MAX_REFERENCE_HEIGHT_M).contains(&displacement)) {
                    return Err(format!(
                        "{p_at}.displacement: {displacement} m must be from 0 to {MAX_REFERENCE_HEIGHT_M}"
                    ));
                }
                if self.reference_height - displacement < MIN_EFFECTIVE_REFERENCE_HEIGHT_M {
                    return Err(format!(
                        "{at}.reference_height: {} m minus `{p_at}.displacement` ({displacement} m) must be >= {MIN_EFFECTIVE_REFERENCE_HEIGHT_M} m",
                        self.reference_height
                    ));
                }
                if self.u_star > 0.0 && reference_speed < MIN_ADVECTION_SPEED_M_PER_S {
                    return Err(format!(
                        "{p_at}.reference_speed: {reference_speed} m/s must be >= {MIN_ADVECTION_SPEED_M_PER_S} m/s when `{at}.u_star` > 0"
                    ));
                }
            }
        }
        if !(1..=MAX_WIND_MODES).contains(&self.gust_harmonics) {
            return Err(format!(
                "{at}.gust_harmonics: {} must be from 1 to {MAX_WIND_MODES}",
                self.gust_harmonics
            ));
        }
        if !(self.min_frequency.is_finite()
            && (MIN_GUST_FREQUENCY_HZ..MAX_GUST_FREQUENCY_HZ).contains(&self.min_frequency))
        {
            return Err(format!(
                "{at}.min_frequency: {} Hz must be in [{MIN_GUST_FREQUENCY_HZ}, {MAX_GUST_FREQUENCY_HZ})",
                self.min_frequency
            ));
        }
        if !(self.max_frequency.is_finite()
            && self.max_frequency > self.min_frequency
            && self.max_frequency <= MAX_GUST_FREQUENCY_HZ)
        {
            return Err(format!(
                "{at}.max_frequency: {} Hz must exceed `{at}.min_frequency` ({} Hz) and be at most {MAX_GUST_FREQUENCY_HZ} Hz",
                self.max_frequency, self.min_frequency
            ));
        }
        if !(self.lateral_scale.is_finite() && (0.0..=10.0).contains(&self.lateral_scale)) {
            return Err(format!("{at}.lateral_scale: {} must be from 0 to 10", self.lateral_scale));
        }
        if !(self.lateral_spread.is_finite() && (0.0..=100.0).contains(&self.lateral_spread)) {
            return Err(format!("{at}.lateral_spread: {} must be from 0 to 100", self.lateral_spread));
        }
        self.to_core_spec().validate().map_err(|e| format!("{at}: {e}"))
    }
}

/// Optional per-bone beam and aerodynamic overrides inside [`SwaySpec`] (for tapered stems,
/// thinner branches and folded-in crown foliage drag in `TASK-S6-31`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SwayJointSpec {
    /// Name of the bone in [`super::RigSpec::bones`] this override applies to (unique in `joints`).
    #[schemars(length(min = 1, max = 200))]
    pub bone: String,
    /// Structural segment length `ℓ_i`, metres (`1e-4` to `200`; defaults to `2 · |centre − head|`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0e-4, max = 200.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub length: Option<f64>,
    /// Structural circular cross-section radius `r_i` at the joint, metres (`1e-4` to `50`;
    /// `I_i = π r_i⁴ / 4` and default projected drag area `2 r_i ℓ_i`; defaults to
    /// [`SwaySpec::section_radius`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0e-4, max = 50.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub radius: Option<f64>,
    /// Young's modulus `E_i` along the grain, pascals (`1` to `1e13`; defaults to
    /// [`SwaySpec::youngs_modulus`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0, max = 1.0e13))]
    #[schemars(extend("x-unit" = "Pa"))]
    pub youngs_modulus: Option<f64>,
    /// Effective aerodynamic drag area `(C_d A_ref)_i`, square metres (overrides
    /// `drag_coefficient · 2 r_i ℓ_i`, e.g. for foliage clusters carried by a branch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0e5))]
    #[schemars(extend("x-unit" = "m^2"))]
    pub drag_area: Option<f64>,
    /// Optional aerodynamic centre of pressure `[x, y, z]` in the rig's rest frame, metres
    /// (`±1e6`; `TASK-S6-31`, for branch tips carrying folded-in crown foliage whose wind drag
    /// acts outward and upward of the combined wood-plus-foliage mass centroid; defaults to
    /// [`BoneSpec::centre`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "m"))]
    pub drag_centre: Option<[f64; 3]>,
    /// Rotational inertia `I_i` of the piece about its centre around horizontal bending axes,
    /// `kg·m²` (`1e-12` to `1e12`; defaults to uniform-rod inertia `m_i ℓ_i² / 12`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0e-12, max = 1.0e12))]
    #[schemars(extend("x-unit" = "kg*m^2"))]
    pub inertia: Option<f64>,
    /// Per-bone first-mode structural sway critical-damping ratio `ζ_i` (`1e-6` to `1.0`,
    /// `c_i = 2 ζ_i k_i / ω_1`, `TASK-S6-31`; defaults to [`SwaySpec::damping_ratio`]).
    ///
    /// **Approximation note:** When `ζ_i` varies across joints, `C` is no longer proportional to
    /// `K` (non-classical damping); `CompiledSway` uses the diagonal modal damping projection
    /// `ζ_r = (Σ_j ζ_j k_j φ_{r,j}²) / (ω_1 ω_r)` (`φ_rᵀ C φ_r = 2 ζ_r ω_r`), neglecting
    /// off-diagonal modal velocity coupling `φ_rᵀ C φ_s` (`r ≠ s`). Exact when all `ζ_i` are equal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0e-6, max = 1.0))]
    #[schemars(extend("x-unit" = "1"))]
    pub damping_ratio: Option<f64>,
}

/// Parameters of [`super::Gait::Sway`]: closed-form steady-state modal beam response of an
/// articulated rig driven by [`AnalyticWind`] (`TASK-S6-30`; `docs/research/sway.md` §2.2).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SwaySpec {
    /// Analytic atmospheric boundary-layer wind field driving the rig.
    pub wind: SwayWindSpec,
    /// Default Young's modulus `E` along the grain, pascals (`1` to `1e13`; e.g. `11e9` oak).
    #[schemars(range(min = 1.0, max = 1.0e13))]
    #[schemars(extend("x-unit" = "Pa"))]
    pub youngs_modulus: f64,
    /// Default circular section radius `r` at joints, metres (`1e-4` to `50`; `I = π r⁴ / 4`).
    #[schemars(range(min = 1.0e-4, max = 50.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub section_radius: f64,
    /// First-mode structural/aerodynamic damping ratio `ζ`, dimensionless (`1e-6` to `1`, e.g.
    /// `0.05`); higher modes carry stiffness-proportional damping `ζ_r = ζ (ω_r / ω_1)`.
    #[schemars(range(min = 1.0e-6, max = 1.0))]
    #[schemars(extend("x-unit" = "1"))]
    pub damping_ratio: f64,
    /// Default bluff-body drag coefficient `C_d`, dimensionless (`0` to `20`, default `1.0`).
    #[serde(default = "one_f64")]
    #[schemars(range(min = 0.0, max = 20.0))]
    #[schemars(extend("x-unit" = "1"))]
    pub drag_coefficient: f64,
    /// Air density `ρ_air`, kilograms per cubic metre (`1e-6` to `100`, default `1.225`).
    #[serde(default = "default_air_density")]
    #[schemars(range(min = 1.0e-6, max = 100.0))]
    #[schemars(extend("x-unit" = "kg/m^3"))]
    pub air_density: f64,
    /// Multiplier on the root joint's bending spring `k_0 = factor · E_0 I_0 / ℓ_0` (`1e-3` to
    /// `10`, `2.0` by default: the clamp plane sits half a cell below the first piece's centre;
    /// `1.0` gives uniform springs).
    #[serde(default = "default_base_factor")]
    #[schemars(range(min = 1.0e-3, max = 10.0))]
    #[schemars(extend("x-unit" = "1"))]
    pub base_stiffness_factor: f64,
    /// Maximum number of lowest structural bending modes summed per horizontal plane (`1` to `64`).
    #[serde(default = "default_sway_modes")]
    #[schemars(range(min = 1, max = 64))]
    pub max_modes: usize,
    /// Dimensionless overall response scale (`≥ 0`, default `1.0`; `0.0` holds the exact rest tree).
    #[serde(default = "one_f64")]
    #[schemars(range(min = 0.0, max = 100.0))]
    #[schemars(extend("x-unit" = "1"))]
    pub scale: f64,
    /// Vogel crown-reconfiguration exponent `β` in `(U(z) / U_adv)^β` (`-2` to `0.5`, default `0`).
    #[serde(default)]
    #[schemars(range(min = -2.0, max = 0.5))]
    #[schemars(extend("x-unit" = "1"))]
    pub vogel_exponent: f64,
    /// Whether to include the steady mean-wind static lean `q_mean` alongside the zero-mean gusts.
    #[serde(default = "yes")]
    pub include_mean_lean: bool,
    /// World reference position `[x, y, z]` of the rig's origin, metres, for Taylor
    /// frozen-turbulence advection delay between trees and height above `wind.ground_z`.
    #[serde(default)]
    #[schemars(extend("x-unit" = "m"))]
    pub anchor: [f64; 3],
    /// Optional per-bone structural and aerodynamic overrides, keyed by bone name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 64))]
    pub joints: Vec<SwayJointSpec>,
    /// Optional population tolerance override for sway promotion (`TASK-S6-35`), radians (`0` to
    /// `1`; absent defaults to [`cav_core::sway::DEFAULT_POPULATION_TOLERANCE_RAD`], `1 µrad`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "rad"))]
    pub tolerance: Option<f64>,
}

impl SwaySpec {
    /// Validates every parameter of `self` against `bones`, naming the exact field path under `at`.
    ///
    /// # Errors
    /// Returns the first invalid parameter's path and reason.
    pub fn validate(&self, at: &str, bones: &[BoneSpec]) -> Result<(), String> {
        self.wind.validate(&format!("{at}.wind"))?;
        if !(self.youngs_modulus.is_finite()
            && (MIN_YOUNGS_MODULUS_PA..=MAX_YOUNGS_MODULUS_PA).contains(&self.youngs_modulus))
        {
            return Err(format!(
                "{at}.youngs_modulus: {} Pa must be in {MIN_YOUNGS_MODULUS_PA}..={MAX_YOUNGS_MODULUS_PA}",
                self.youngs_modulus
            ));
        }
        if !(self.section_radius.is_finite()
            && (MIN_SECTION_RADIUS_M..=MAX_SECTION_RADIUS_M).contains(&self.section_radius))
        {
            return Err(format!(
                "{at}.section_radius: {} m must be in {MIN_SECTION_RADIUS_M}..={MAX_SECTION_RADIUS_M}",
                self.section_radius
            ));
        }
        if !(self.damping_ratio.is_finite()
            && (MIN_DAMPING_RATIO..=MAX_DAMPING_RATIO).contains(&self.damping_ratio))
        {
            return Err(format!(
                "{at}.damping_ratio: {} must be in {MIN_DAMPING_RATIO}..={MAX_DAMPING_RATIO}",
                self.damping_ratio
            ));
        }
        if !(self.drag_coefficient.is_finite()
            && (0.0..=MAX_DRAG_COEFFICIENT).contains(&self.drag_coefficient))
        {
            return Err(format!(
                "{at}.drag_coefficient: {} must be from 0 to {MAX_DRAG_COEFFICIENT}",
                self.drag_coefficient
            ));
        }
        if !(self.air_density.is_finite()
            && (MIN_AIR_DENSITY_KG_PER_M3..=MAX_AIR_DENSITY_KG_PER_M3).contains(&self.air_density))
        {
            return Err(format!(
                "{at}.air_density: {} kg/m³ must be in {MIN_AIR_DENSITY_KG_PER_M3}..={MAX_AIR_DENSITY_KG_PER_M3}",
                self.air_density
            ));
        }
        if !(self.base_stiffness_factor.is_finite()
            && (MIN_BASE_STIFFNESS_FACTOR..=MAX_BASE_STIFFNESS_FACTOR).contains(&self.base_stiffness_factor))
        {
            return Err(format!(
                "{at}.base_stiffness_factor: {} must be in {MIN_BASE_STIFFNESS_FACTOR}..={MAX_BASE_STIFFNESS_FACTOR}",
                self.base_stiffness_factor
            ));
        }
        if !(1..=MAX_SWAY_MODES).contains(&self.max_modes) {
            return Err(format!("{at}.max_modes: {} must be from 1 to {MAX_SWAY_MODES}", self.max_modes));
        }
        if !(self.scale.is_finite() && (0.0..=MAX_SWAY_SCALE).contains(&self.scale)) {
            return Err(format!("{at}.scale: {} must be from 0 to {MAX_SWAY_SCALE}", self.scale));
        }
        if !(self.vogel_exponent.is_finite()
            && (MIN_VOGEL_EXPONENT..=MAX_VOGEL_EXPONENT).contains(&self.vogel_exponent))
        {
            return Err(format!(
                "{at}.vogel_exponent: {} must be in {MIN_VOGEL_EXPONENT}..={MAX_VOGEL_EXPONENT}",
                self.vogel_exponent
            ));
        }
        if !self.anchor.iter().all(|c| c.is_finite() && c.abs() <= MAX_ANCHOR_COORD_M) {
            return Err(format!(
                "{at}.anchor: {:?} m must be finite and within ±{MAX_ANCHOR_COORD_M}",
                self.anchor
            ));
        }
        if let Some(tol) = self.tolerance
            && !(tol.is_finite() && (0.0..=1.0).contains(&tol))
        {
            return Err(format!("{at}.tolerance: {tol} rad must be from 0 to 1"));
        }
        if self.joints.len() > MAX_BONES {
            return Err(format!("{at}.joints: {} entries exceeds {MAX_BONES}", self.joints.len()));
        }
        for (k, j) in self.joints.iter().enumerate() {
            let here = format!("{at}.joints[{k}]");
            if !bones.iter().any(|b| b.name == j.bone) {
                return Err(format!("{here}.bone: no bone is named `{}`", j.bone));
            }
            if self.joints[..k].iter().any(|prev| prev.bone == j.bone) {
                return Err(format!("{here}.bone: `{}` is listed twice", j.bone));
            }
            if let Some(len) = j.length
                && !(len.is_finite() && (MIN_SEGMENT_LENGTH_M..=MAX_SEGMENT_LENGTH_M).contains(&len))
            {
                return Err(format!(
                    "{here}.length: {len} m must be in {MIN_SEGMENT_LENGTH_M}..={MAX_SEGMENT_LENGTH_M}"
                ));
            }
            if let Some(r) = j.radius
                && !(r.is_finite() && (MIN_SECTION_RADIUS_M..=MAX_SECTION_RADIUS_M).contains(&r))
            {
                return Err(format!(
                    "{here}.radius: {r} m must be in {MIN_SECTION_RADIUS_M}..={MAX_SECTION_RADIUS_M}"
                ));
            }
            if let Some(e) = j.youngs_modulus
                && !(e.is_finite() && (MIN_YOUNGS_MODULUS_PA..=MAX_YOUNGS_MODULUS_PA).contains(&e))
            {
                return Err(format!(
                    "{here}.youngs_modulus: {e} Pa must be in {MIN_YOUNGS_MODULUS_PA}..={MAX_YOUNGS_MODULUS_PA}"
                ));
            }
            if let Some(da) = j.drag_area
                && !(da.is_finite() && (0.0..=MAX_DRAG_AREA_M2).contains(&da))
            {
                return Err(format!("{here}.drag_area: {da} m² must be from 0 to {MAX_DRAG_AREA_M2}"));
            }
            if let Some(dc) = j.drag_centre
                && !dc.iter().all(|c| c.is_finite() && c.abs() <= MAX_ANCHOR_COORD_M)
            {
                return Err(format!(
                    "{here}.drag_centre: {dc:?} m must be finite and within ±{MAX_ANCHOR_COORD_M}"
                ));
            }
            if let Some(iner) = j.inertia
                && !(iner.is_finite() && (MIN_JOINT_INERTIA_KG_M2..=MAX_JOINT_INERTIA_KG_M2).contains(&iner))
            {
                return Err(format!(
                    "{here}.inertia: {iner} kg·m² must be in {MIN_JOINT_INERTIA_KG_M2}..={MAX_JOINT_INERTIA_KG_M2}"
                ));
            }
            if let Some(zeta) = j.damping_ratio
                && !(zeta.is_finite() && (MIN_DAMPING_RATIO..=MAX_DAMPING_RATIO).contains(&zeta))
            {
                return Err(format!(
                    "{here}.damping_ratio: {zeta} must be in {MIN_DAMPING_RATIO}..={MAX_DAMPING_RATIO}"
                ));
            }
        }
        for (i, bone) in bones.iter().enumerate() {
            if !(bone.mass.is_finite()
                && (MIN_SWAY_BONE_MASS_KG..=MAX_SWAY_BONE_MASS_KG).contains(&bone.mass))
            {
                return Err(format!(
                    "{at}: bone `{}` (bones[{i}].mass = {} kg) must carry a dynamic mass in {MIN_SWAY_BONE_MASS_KG}..={MAX_SWAY_BONE_MASS_KG} kg for modal sway",
                    bone.name, bone.mass
                ));
            }
            let ov = self.joints.iter().find(|j| j.bone == bone.name);
            let derived_len = 2.0 * (Vec3::from_array(bone.centre) - Vec3::from_array(bone.head)).length();
            let len = ov.and_then(|j| j.length).unwrap_or(derived_len);
            if !(len.is_finite() && (MIN_SEGMENT_LENGTH_M..=MAX_SEGMENT_LENGTH_M).contains(&len)) {
                return Err(format!(
                    "{at}: bone `{}` has zero or out-of-range beam length ({len} m); separate `centre` from `head` or set `joints` `.length` in {MIN_SEGMENT_LENGTH_M}..={MAX_SEGMENT_LENGTH_M} m",
                    bone.name
                ));
            }
        }
        Ok(())
    }
}

/// One natural bending mode of a lumped-joint cantilever chain or articulated tree (`K φ = ω² M φ`).
#[derive(Clone, Debug, PartialEq)]
pub struct BendingMode {
    /// Cyclic natural frequency `f_r = ω_r / (2π)`, hertz (`> 0`).
    pub frequency_hz: f64,
    /// Angular natural frequency `ω_r`, radians per second (`> 0`).
    pub omega_rad_per_s: f64,
    /// `M`-orthonormal relative joint-angle eigenvector `φ_r` (`φ_rᵀ M_rel φ_s = δ_{rs}`), in
    /// `rad / (kg^{1/2} · m)`, indexed in bone order `0..N` with canonical positive net deflection.
    pub joint_angles: Vec<f64>,
}

/// Parameters of a uniform lumped-joint cantilever chain for [`chain_modes_with`]
/// (`docs/research/sway.md` §2.1 B1–B3, `articulated.py` `chain_modes`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainBeamSpec {
    /// Number of rigid segments `N` (`1..=MAX_BONES`).
    pub pieces: usize,
    /// Total cantilever length `L`, metres (`> 0`, segment length `ℓ = L / N`).
    pub length_m: f64,
    /// Flexural rigidity `E I`, `N·m²` (`> 0`).
    pub ei_n_m2: f64,
    /// Linear mass density `ρ A`, `kg/m` (`> 0`).
    pub rho_a_kg_per_m: f64,
    /// Lumped crown mass `M_tip` at the free tip `z = L`, kilograms (`≥ 0`, `0` by default).
    pub tip_mass_kg: f64,
    /// Multiplier on the base joint spring `k_0 = factor · E I / ℓ` (`2.0` by default; `1.0` for the
    /// uniform-spring control).
    pub base_stiffness_factor: f64,
    /// Optional gravitational acceleration `g` (`m/s²`, `> 0`) adding the geometric `P-Δ` softening
    /// term `−m g Δz` to the stiffness matrix (`None` for linear gravity-free Euler–Bernoulli modes).
    pub gravity_m_per_s2: Option<f64>,
}

/// Natural bending modes (sorted ascending by frequency) of a uniform `pieces`-link cantilever of
/// length `length_m` (m), flexural rigidity `ei_n_m2` (`N·m²`) and linear density `rho_a_kg_per_m`
/// (`kg/m`), with base joint stiffness `2 E I / ℓ` and interior joints `E I / ℓ` (`ℓ = L / N`;
/// `docs/research/sway.md` §2.1 B1, `articulated.py` `chain_modes`).
///
/// Uses only IEEE-754 `+ − × ÷ √` (no platform transcendentals, no `mul_add`).
///
/// # Errors
/// Returns an explanation string if `pieces` is outside `1..=MAX_BONES` or any physical parameter
/// is non-finite or non-positive.
pub fn chain_modes(
    pieces: usize,
    length_m: f64,
    ei_n_m2: f64,
    rho_a_kg_per_m: f64,
) -> Result<Vec<BendingMode>, String> {
    chain_modes_with(&ChainBeamSpec {
        pieces,
        length_m,
        ei_n_m2,
        rho_a_kg_per_m,
        tip_mass_kg: 0.0,
        base_stiffness_factor: DEFAULT_BASE_STIFFNESS_FACTOR,
        gravity_m_per_s2: None,
    })
}

/// Natural bending modes of a uniform cantilever chain with optional tip crown mass, custom base
/// spring factor and optional gravitational `P-Δ` softening (`docs/research/sway.md` §2.1 B1–B3).
///
/// # Errors
/// Returns an explanation string if any input is out of range or if gravitational `P-Δ` load
/// buckles the column (`K` no longer positive definite).
pub fn chain_modes_with(spec: &ChainBeamSpec) -> Result<Vec<BendingMode>, String> {
    let n = spec.pieces;
    if !(1..=MAX_BONES).contains(&n) {
        return Err(format!("pieces ({n}) must be in 1..={MAX_BONES}"));
    }
    if !(spec.length_m.is_finite() && spec.length_m > 0.0) {
        return Err(format!("length_m ({}) must be finite and > 0", spec.length_m));
    }
    if !(spec.ei_n_m2.is_finite() && spec.ei_n_m2 > 0.0) {
        return Err(format!("ei_n_m2 ({}) must be finite and > 0", spec.ei_n_m2));
    }
    if !(spec.rho_a_kg_per_m.is_finite() && spec.rho_a_kg_per_m > 0.0) {
        return Err(format!("rho_a_kg_per_m ({}) must be finite and > 0", spec.rho_a_kg_per_m));
    }
    if !(spec.tip_mass_kg.is_finite() && spec.tip_mass_kg >= 0.0) {
        return Err(format!("tip_mass_kg ({}) must be finite and >= 0", spec.tip_mass_kg));
    }
    if !(spec.base_stiffness_factor.is_finite() && spec.base_stiffness_factor > 0.0) {
        return Err(format!("base_stiffness_factor ({}) must be finite and > 0", spec.base_stiffness_factor));
    }
    if let Some(g) = spec.gravity_m_per_s2
        && !(g.is_finite() && g >= 0.0)
    {
        return Err(format!("gravity_m_per_s2 ({g}) must be finite and >= 0"));
    }

    let ell = spec.length_m / (n as f64);
    let m_seg = spec.rho_a_kg_per_m * ell;
    let i_seg = m_seg * ell * ell / 12.0;
    if !(ell.is_finite() && ell > 0.0 && m_seg.is_finite() && m_seg > 0.0 && i_seg.is_finite() && i_seg > 0.0)
    {
        return Err("beam segment length, mass or inertia overflowed or underflowed finite f64 range".into());
    }

    // Build M_rel in relative joint coordinates q (`θ_i = Σ_{j ≤ i} q_j`).
    // Centre of segment i is at z_i = (i + 0.5) ℓ; joint j is at z_j = j ℓ, so lever arm is (i - j + 0.5) ℓ.
    let mut m_rel = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let arm_j = ((i - j) as f64 + 0.5) * ell;
            for l in 0..=i {
                let arm_l = ((i - l) as f64 + 0.5) * ell;
                m_rel[j * n + l] += m_seg * arm_j * arm_l + i_seg;
            }
        }
    }
    if spec.tip_mass_kg > 0.0 {
        for j in 0..n {
            let arm_j = ((n - j) as f64) * ell;
            for l in 0..n {
                let arm_l = ((n - l) as f64) * ell;
                m_rel[j * n + l] += spec.tip_mass_kg * arm_j * arm_l;
            }
        }
    }

    let mut k_diag = vec![0.0; n];
    for (j, slot) in k_diag.iter_mut().enumerate() {
        let factor = if j == 0 { spec.base_stiffness_factor } else { 1.0 };
        *slot = factor * spec.ei_n_m2 / ell;
    }

    match spec.gravity_m_per_s2.filter(|&g| g > 0.0) {
        None => solve_diagonal_k_modes(&m_rel, &k_diag, n),
        Some(g) => {
            // In absolute link angles θ, grav_abs = -diag(g_0, ..., g_{n-1}) with
            // g_k = g * (m_seg * ((n - 1 - k) + 0.5) * ell + tip_mass * ell).
            // Since θ_k = Σ_{j ≤ k} q_j, (C^T grav_abs C)_{j, l} = -Σ_{k ≥ max(j, l)} g_k.
            let mut k_rel = vec![0.0; n * n];
            for j in 0..n {
                k_rel[j * n + j] = k_diag[j];
            }
            let mut g_abs = vec![0.0; n];
            for (k, gk) in g_abs.iter_mut().enumerate() {
                let above = (n - 1 - k) as f64 + 0.5;
                *gk = g * (m_seg * above * ell + spec.tip_mass_kg * ell);
            }
            for j in 0..n {
                for l in 0..n {
                    let start = j.max(l);
                    let mut drop = 0.0;
                    for &gk in &g_abs[start..n] {
                        drop += gk;
                    }
                    k_rel[j * n + l] -= drop;
                }
            }
            solve_general_spd_k_modes(&m_rel, &k_rel, n)
        }
    }
}

/// Solves `diag(k_diag) φ = ω² m_rel φ` via the symmetric positive-definite flexibility-weighted
/// mass matrix `F_{j, l} = m_rel[j, l] / √(k_j k_l)` (`F ψ_r = μ_r ψ_r`, `ω_r = 1 / √μ_r`), keeping
/// the lowest frequencies as the dominant eigenvalues of `F` at full 53-bit precision.
fn solve_diagonal_k_modes(m_rel: &[f64], k_diag: &[f64], n: usize) -> Result<Vec<BendingMode>, String> {
    let mut inv_sqrt_k = vec![0.0; n];
    for j in 0..n {
        if !(k_diag[j].is_finite() && k_diag[j] > 0.0) {
            return Err(format!("joint {j} stiffness ({}) must be finite and > 0", k_diag[j]));
        }
        inv_sqrt_k[j] = 1.0 / k_diag[j].sqrt();
    }
    let mut f_mat = vec![0.0; n * n];
    for j in 0..n {
        for l in j..n {
            let val = 0.5 * (m_rel[j * n + l] + m_rel[l * n + j]) * inv_sqrt_k[j] * inv_sqrt_k[l];
            f_mat[j * n + l] = val;
            f_mat[l * n + j] = val;
        }
    }
    let (mu, psi_col) = jacobi_symmetric_transposed(&f_mat, n);
    let mut order: Vec<usize> = (0..n).filter(|&r| mu[r].is_finite() && mu[r] > 0.0).collect();
    // Largest μ = 1/ω² corresponds to lowest natural frequency ω.
    order.sort_by(|&a, &b| mu[b].total_cmp(&mu[a]));
    if order.len() != n {
        return Err("mass matrix is not positive definite".into());
    }
    let mut modes = Vec::with_capacity(n);
    for r in order {
        let omega = 1.0 / mu[r].sqrt();
        let freq = omega / TAU;
        if !(omega.is_finite() && omega > 0.0 && freq.is_finite() && freq > 0.0) {
            return Err("modal natural frequency overflowed or underflowed finite f64 range".into());
        }
        let col = &psi_col[r * n..(r + 1) * n];
        let mut phi = vec![0.0; n];
        for j in 0..n {
            phi[j] = omega * inv_sqrt_k[j] * col[j];
        }
        if !phi.iter().all(|v| v.is_finite()) {
            return Err("modal eigenvector overflowed finite f64 range".into());
        }
        canonicalise_sign(&mut phi);
        modes.push(BendingMode { frequency_hz: freq, omega_rad_per_s: omega, joint_angles: phi });
    }
    Ok(modes)
}

/// Solves `k_rel φ = ω² m_rel φ` for general symmetric positive-definite `k_rel` via Cholesky
/// `k_rel = L Lᵀ` and `F = L⁻¹ m_rel L⁻ᵀ` using only `+ − × ÷ √`.
fn solve_general_spd_k_modes(m_rel: &[f64], k_rel: &[f64], n: usize) -> Result<Vec<BendingMode>, String> {
    let mut chol = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = k_rel[i * n + j];
            for p in 0..j {
                sum -= chol[i * n + p] * chol[j * n + p];
            }
            if i == j {
                if !(sum.is_finite() && sum > 0.0) {
                    return Err(
                        "beam buckles under gravity: stiffness matrix is not positive definite".into()
                    );
                }
                chol[i * n + i] = sum.sqrt();
            } else {
                chol[i * n + j] = sum / chol[j * n + j];
            }
        }
    }
    // Y = L⁻¹ M_rel (forward substitution column by column).
    let mut y_mat = vec![0.0; n * n];
    for col in 0..n {
        for i in 0..n {
            let mut sum = 0.5 * (m_rel[i * n + col] + m_rel[col * n + i]);
            for p in 0..i {
                sum -= chol[i * n + p] * y_mat[p * n + col];
            }
            y_mat[i * n + col] = sum / chol[i * n + i];
        }
    }
    // F = Y L⁻ᵀ => Fᵀ = L⁻¹ Yᵀ (since F is symmetric, solve L F_col = (Yᵀ)_col = Y_{col, :}).
    let mut f_mat = vec![0.0; n * n];
    for col in 0..n {
        for i in 0..n {
            let mut sum = y_mat[col * n + i];
            for p in 0..i {
                sum -= chol[i * n + p] * f_mat[p * n + col];
            }
            f_mat[i * n + col] = sum / chol[i * n + i];
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let sym = 0.5 * (f_mat[i * n + j] + f_mat[j * n + i]);
            f_mat[i * n + j] = sym;
            f_mat[j * n + i] = sym;
        }
    }
    let (mu, psi_col) = jacobi_symmetric_transposed(&f_mat, n);
    let mut order: Vec<usize> = (0..n).filter(|&r| mu[r].is_finite() && mu[r] > 0.0).collect();
    order.sort_by(|&a, &b| mu[b].total_cmp(&mu[a]));
    if order.len() != n {
        return Err("mass matrix is not positive definite".into());
    }
    let mut modes = Vec::with_capacity(n);
    for r in order {
        let omega = 1.0 / mu[r].sqrt();
        let freq = omega / TAU;
        if !(omega.is_finite() && omega > 0.0 && freq.is_finite() && freq > 0.0) {
            return Err("modal natural frequency overflowed or underflowed finite f64 range".into());
        }
        // φ = ω L⁻ᵀ ψ_r (back substitution: Lᵀ x = ω ψ_r).
        let col = &psi_col[r * n..(r + 1) * n];
        let mut phi = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = omega * col[i];
            for p in (i + 1)..n {
                sum -= chol[p * n + i] * phi[p];
            }
            phi[i] = sum / chol[i * n + i];
        }
        if !phi.iter().all(|v| v.is_finite()) {
            return Err("modal eigenvector overflowed finite f64 range".into());
        }
        canonicalise_sign(&mut phi);
        modes.push(BendingMode { frequency_hz: freq, omega_rad_per_s: omega, joint_angles: phi });
    }
    Ok(modes)
}

/// Deterministic sign convention on an eigenvector `phi`: positive total angle sum when non-zero,
/// otherwise positive at the first entry achieving maximum magnitude.
fn canonicalise_sign(phi: &mut [f64]) {
    let mut sum = 0.0;
    let mut max_abs = 0.0;
    let mut max_idx = 0usize;
    for (i, &val) in phi.iter().enumerate() {
        sum += val;
        let a = val.abs();
        if a > max_abs {
            max_abs = a;
            max_idx = i;
        }
    }
    let flip = if sum.abs() > 1.0e-12 * max_abs { sum < 0.0 } else { phi[max_idx] < 0.0 };
    if flip {
        for val in phi {
            *val = -*val;
        }
    }
}

/// Cyclic threshold symmetric Jacobi eigensolver with Rutishauser's cancellation-free updates
/// (Golub & Van Loan, *Matrix Computations* 4th ed. §8.5.2), using only `+ − × ÷ √` so native and
/// `wasm32` targets produce identical bits. Returns `(eigenvalues, eigenvectors_col_major)` where
/// slice `&v_col[r * n..(r + 1) * n]` is the `r`-th unit eigenvector (100% bit-identical to
/// row-major storage with cache-friendly contiguous column updates).
fn jacobi_symmetric_transposed(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut v_col = vec![0.0; n * n];
    for i in 0..n {
        v_col[i * n + i] = 1.0;
    }
    if n == 1 {
        return (vec![matrix[0]], v_col);
    }

    // Scale `matrix` by `max_abs` before accumulating the Frobenius norm so `frob2` lies strictly
    // in `[1, n²]` across the entire normal and subnormal `f64` exponent range (never overflowing
    // to `+∞`, which would trigger sweep-0 early exit, and never underflowing to `0`).
    let mut max_abs = 0.0_f64;
    for &x in matrix {
        if !x.is_finite() {
            return (vec![f64::NAN; n], v_col);
        }
        let ax = x.abs();
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return (vec![0.0; n], v_col);
    }
    let mut a: Vec<f64> = matrix.iter().map(|&x| x / max_abs).collect();

    let mut frob2 = 0.0;
    for &x in &a {
        frob2 += x * x;
    }
    let frob = frob2.sqrt();

    for sweep in 0..MAX_JACOBI_SWEEPS {
        let mut off2 = 0.0;
        for p in 0..n {
            let row_p = &a[p * n..(p + 1) * n];
            for &apq in &row_p[(p + 1)..n] {
                off2 += apq * apq;
            }
        }
        let off = (2.0 * off2).sqrt();
        if off <= 1.0e-15 * frob {
            break;
        }
        let thresh = if sweep < 3 { 0.2 * off / ((n * n) as f64) } else { 0.0 };

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq == 0.0 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                if sweep >= 3 && 100.0 * abs_apq <= f64::EPSILON * app.abs().min(aqq.abs()) {
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;
                    continue;
                }
                if abs_apq <= thresh {
                    continue;
                }

                let diff = aqq - app;
                let t = if abs_apq * 1.0e18 <= diff.abs() {
                    apq / diff
                } else {
                    let tau = diff / (2.0 * apq);
                    if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    }
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let rho = s / (1.0 + c);

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                // Split `0..n` around `p` and `q` (no `r != p && r != q` branch) and read
                // symmetric rows `p` and `q` sequentially while updating both triangles.
                let row_p_off = p * n;
                let row_q_off = q * n;
                for r in 0..p {
                    let arp = a[row_p_off + r];
                    let arq = a[row_q_off + r];
                    let new_rp = arp - s * (arq + rho * arp);
                    let new_rq = arq + s * (arp - rho * arq);
                    a[row_p_off + r] = new_rp;
                    a[r * n + p] = new_rp;
                    a[row_q_off + r] = new_rq;
                    a[r * n + q] = new_rq;
                }
                for r in (p + 1)..q {
                    let arp = a[row_p_off + r];
                    let arq = a[row_q_off + r];
                    let new_rp = arp - s * (arq + rho * arp);
                    let new_rq = arq + s * (arp - rho * arq);
                    a[row_p_off + r] = new_rp;
                    a[r * n + p] = new_rp;
                    a[row_q_off + r] = new_rq;
                    a[r * n + q] = new_rq;
                }
                for r in (q + 1)..n {
                    let arp = a[row_p_off + r];
                    let arq = a[row_q_off + r];
                    let new_rp = arp - s * (arq + rho * arp);
                    let new_rq = arq + s * (arp - rho * arq);
                    a[row_p_off + r] = new_rp;
                    a[r * n + p] = new_rp;
                    a[row_q_off + r] = new_rq;
                    a[r * n + q] = new_rq;
                }

                let (v_lo, v_hi) = v_col.split_at_mut(q * n);
                let vp = &mut v_lo[p * n..(p + 1) * n];
                let vq = &mut v_hi[..n];
                for r in 0..n {
                    let vrp = vp[r];
                    let vrq = vq[r];
                    vp[r] = vrp - s * (vrq + rho * vrp);
                    vq[r] = vrq + s * (vrp - rho * vrq);
                }
            }
        }
    }

    let diag = (0..n).map(|i| a[i * n + i] * max_abs).collect();
    (diag, v_col)
}

/// `base^exponent` for `base > 0` via cross-platform [`portable_ln`] and [`portable_exp`].
fn portable_pow(base: f64, exponent: f64) -> f64 {
    if !exponent.is_finite() {
        return f64::NAN;
    }
    if base == 1.0 || exponent == 0.0 {
        return 1.0;
    }
    if !(base > 0.0 && base.is_finite()) {
        return 0.0;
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

/// Precompiled, stateless steady-state modal wind-sway evaluator for a [`super::RigSpec`].
///
/// Built once by [`super::RigSpec::compiled`] (and inside [`super::Rigged::new`]) so evaluating any
/// bone's turn at any [`Time`] performs zero allocations and zero matrix solves.
#[derive(Clone, Debug)]
pub(crate) struct CompiledSway {
    wind: AnalyticWind,
    anchor: Vec3,
    /// Along-wind bending axis `e_v = ẑ × d̂ = (−d_y, d_x, 0)`.
    axis_u: Vec3,
    /// Cross-wind bending axis `d̂ = (d_x, d_y, 0)`.
    axis_v: Vec3,
    /// Number of bones `N`.
    bone_count: usize,
    /// Along-wind natural modes (sorted ascending by frequency), kept for inspection.
    along_wind_modes: Vec<BendingMode>,
    /// Cross-wind natural modes (sorted ascending by frequency).
    cross_wind_modes: Vec<BendingMode>,
    /// Steady mean-wind static lean per bone `j` around `axis_u`, in turns (`N`).
    u_mean_turns: Vec<f64>,
    /// In-phase cosine response `[j * M_u + m]` around `axis_u`, in turns (`N × M_u`).
    u_cos_turns: Vec<f64>,
    /// Quadrature sine response `[j * M_u + m]` around `axis_u`, in turns (`N × M_u`).
    u_sin_turns: Vec<f64>,
    /// In-phase cosine response `[j * M_v + m]` around `axis_v`, in turns (`N × M_v`).
    v_cos_turns: Vec<f64>,
    /// Quadrature sine response `[j * M_v + m]` around `axis_v`, in turns (`N × M_v`).
    v_sin_turns: Vec<f64>,
    /// Whether any non-zero mean lean or gust harmonic response exists on any bone.
    has_any_deflection: bool,
    /// Highest active gust driving frequency in hertz (`0.0` when steady or calm).
    highest_frequency_hz: f64,
}

struct ResolvedBone {
    head: Vec3,
    centre: Vec3,
    drag_centre: Vec3,
    mass: f64,
    inertia: f64,
    drag_area: f64,
}

const MAX_CACHED_SWAYS: usize = 128;

#[derive(Clone, PartialEq, Eq)]
struct CachedBoneKey {
    name: String,
    head: [u64; 3],
    centre: [u64; 3],
    mass: u64,
}

#[derive(Clone)]
struct CachedSwayKey {
    hash: u64,
    parents: Vec<Option<usize>>,
    bones: Vec<CachedBoneKey>,
    sway: SwaySpec,
}

impl CachedSwayKey {
    fn from_inputs(bones: &[BoneSpec], parents: &[Option<usize>], sway: &SwaySpec) -> Self {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mix = |h: &mut u64, w: u64| {
            for b in w.to_le_bytes() {
                *h = (*h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        let mix_bytes = |h: &mut u64, bytes: &[u8]| {
            mix(h, bytes.len() as u64);
            for &b in bytes {
                *h = (*h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        for &p in parents {
            mix(&mut h, p.map_or(u64::MAX, |idx| idx as u64));
        }
        let mut bone_keys = Vec::with_capacity(bones.len());
        for b in bones {
            let head = b.head.map(f64::to_bits);
            let centre = b.centre.map(f64::to_bits);
            let mass = b.mass.to_bits();
            mix_bytes(&mut h, b.name.as_bytes());
            for w in head.into_iter().chain(centre).chain([mass]) {
                mix(&mut h, w);
            }
            bone_keys.push(CachedBoneKey { name: b.name.clone(), head, centre, mass });
        }
        mix(&mut h, sway.wind.seed);
        mix(&mut h, sway.wind.direction[0].to_bits());
        mix(&mut h, sway.wind.direction[1].to_bits());
        mix(&mut h, sway.wind.ground_z.to_bits());
        mix(&mut h, sway.wind.reference_height.to_bits());
        mix(&mut h, sway.wind.u_star.to_bits());
        match sway.wind.profile {
            SwayWindProfile::LogLaw { roughness_length, displacement } => {
                mix(&mut h, 1);
                mix(&mut h, roughness_length.to_bits());
                mix(&mut h, displacement.to_bits());
            }
            SwayWindProfile::PowerLaw { reference_speed, exponent, displacement } => {
                mix(&mut h, 2);
                mix(&mut h, reference_speed.to_bits());
                mix(&mut h, exponent.to_bits());
                mix(&mut h, displacement.to_bits());
            }
        }
        mix(&mut h, sway.wind.gust_harmonics as u64);
        mix(&mut h, sway.wind.min_frequency.to_bits());
        mix(&mut h, sway.wind.max_frequency.to_bits());
        mix(&mut h, sway.wind.lateral_scale.to_bits());
        mix(&mut h, sway.wind.lateral_spread.to_bits());
        mix(&mut h, sway.youngs_modulus.to_bits());
        mix(&mut h, sway.section_radius.to_bits());
        mix(&mut h, sway.damping_ratio.to_bits());
        mix(&mut h, sway.drag_coefficient.to_bits());
        mix(&mut h, sway.air_density.to_bits());
        mix(&mut h, sway.base_stiffness_factor.to_bits());
        mix(&mut h, sway.max_modes as u64);
        mix(&mut h, sway.scale.to_bits());
        mix(&mut h, sway.vogel_exponent.to_bits());
        mix(&mut h, u64::from(sway.include_mean_lean));
        for v in sway.anchor {
            mix(&mut h, v.to_bits());
        }
        mix(&mut h, sway.joints.len() as u64);
        for j in &sway.joints {
            mix_bytes(&mut h, j.bone.as_bytes());
            for opt in [j.length, j.radius, j.youngs_modulus, j.drag_area, j.inertia, j.damping_ratio] {
                mix(&mut h, opt.map_or(u64::MAX, f64::to_bits));
            }
            if let Some(dc) = j.drag_centre {
                mix(&mut h, 1);
                for v in dc {
                    mix(&mut h, v.to_bits());
                }
            } else {
                mix(&mut h, 0);
            }
        }
        mix(&mut h, sway.tolerance.map_or(u64::MAX, f64::to_bits));
        Self { hash: h, parents: parents.to_vec(), bones: bone_keys, sway: sway.clone() }
    }

    fn matches(&self, other: &Self) -> bool {
        self.hash == other.hash
            && self.parents == other.parents
            && self.bones == other.bones
            && self.sway == other.sway
    }
}

type SwayCacheEntry = (CachedSwayKey, Arc<CompiledSway>);

fn compiled_sway_cache() -> &'static Mutex<VecDeque<SwayCacheEntry>> {
    static CACHE: OnceLock<Mutex<VecDeque<SwayCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_CACHED_SWAYS)))
}

impl CompiledSway {
    pub(crate) fn build(
        bones: &[BoneSpec],
        parents: &[Option<usize>],
        sway: &SwaySpec,
    ) -> Result<Arc<Self>, String> {
        sway.validate("rig.gait.Sway", bones)?;
        Self::build_validated(bones, parents, sway, "rig.gait.Sway")
    }

    pub(crate) fn build_validated(
        bones: &[BoneSpec],
        parents: &[Option<usize>],
        sway: &SwaySpec,
        at: &str,
    ) -> Result<Arc<Self>, String> {
        let key = CachedSwayKey::from_inputs(bones, parents, sway);
        {
            let mut guard = compiled_sway_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(pos) = guard.iter().position(|(k, _)| k.matches(&key)) {
                let (k, val) = guard.remove(pos).expect("valid index");
                let out = Arc::clone(&val);
                guard.push_back((k, val));
                return Ok(out);
            }
        }
        let built = Arc::new(Self::build_uncached(bones, parents, sway, at)?);
        let mut guard = compiled_sway_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.iter().any(|(k, _)| k.matches(&key)) {
            if guard.len() >= MAX_CACHED_SWAYS {
                guard.pop_front();
            }
            guard.push_back((key, Arc::clone(&built)));
        }
        Ok(built)
    }

    fn build_uncached(
        bones: &[BoneSpec],
        parents: &[Option<usize>],
        sway: &SwaySpec,
        at: &str,
    ) -> Result<Self, String> {
        let wind = AnalyticWind::new(sway.wind.to_core_spec()).map_err(|e| format!("{at}.wind: {e}"))?;
        let n = bones.len();
        let dir = wind.direction();
        let cross = wind.crosswind_direction();
        let axis_u = cross;
        let axis_v = dir;
        let anchor = Vec3::from_array(sway.anchor);

        // Compact per-bone ancestor lists in ascending bone order (`j <= i`, bit-identical sum order).
        let mut ancestors: Vec<Vec<usize>> = Vec::with_capacity(n);
        for (i, &parent) in parents.iter().enumerate().take(n) {
            let mut list = match parent {
                Some(p) => {
                    let mut v = ancestors[p].clone();
                    v.push(i);
                    v
                }
                None => vec![i],
            };
            list.sort_unstable();
            ancestors.push(list);
        }

        let mut resolved = Vec::with_capacity(n);
        let mut k_diag = Vec::with_capacity(n);
        let mut joint_zetas = Vec::with_capacity(n);
        let mut any_joint_damping = false;
        for (i, bone) in bones.iter().enumerate() {
            let ov = sway.joints.iter().find(|j| j.bone == bone.name);
            let head = Vec3::from_array(bone.head);
            let centre = Vec3::from_array(bone.centre);
            let len = ov.and_then(|j| j.length).unwrap_or_else(|| 2.0 * (centre - head).length());
            let r = ov.and_then(|j| j.radius).unwrap_or(sway.section_radius);
            let e = ov.and_then(|j| j.youngs_modulus).unwrap_or(sway.youngs_modulus);
            let r2 = r * r;
            let area_moment = 0.25 * PI * r2 * r2;
            let factor = if parents[i].is_none() { sway.base_stiffness_factor } else { 1.0 };
            let stiffness = factor * e * area_moment / len;
            let mass = bone.mass;
            let inertia = ov.and_then(|j| j.inertia).unwrap_or(mass * len * len / 12.0);
            let drag_area = ov.and_then(|j| j.drag_area).unwrap_or(sway.drag_coefficient * 2.0 * r * len);
            let drag_centre = ov.and_then(|j| j.drag_centre).map_or(centre, Vec3::from_array);
            if let Some(z_ov) = ov.and_then(|j| j.damping_ratio) {
                any_joint_damping = true;
                joint_zetas.push(z_ov);
            } else {
                joint_zetas.push(sway.damping_ratio);
            }
            k_diag.push(stiffness);
            resolved.push(ResolvedBone { head, centre, drag_centre, mass, inertia, drag_area });
        }
        let per_joint_damping = any_joint_damping.then_some((k_diag.as_slice(), joint_zetas.as_slice()));

        let along_all =
            solve_plane_modes(&resolved, &ancestors, &k_diag, axis_u).map_err(|e| format!("{at}: {e}"))?;
        let cross_all =
            solve_plane_modes(&resolved, &ancestors, &k_diag, axis_v).map_err(|e| format!("{at}: {e}"))?;
        for mode in along_all.iter().chain(cross_all.iter()) {
            let w2 = mode.omega_rad_per_s * mode.omega_rad_per_s;
            if !(w2.is_finite() && w2 > 0.0) {
                return Err(format!("{at}: modal stiffness ω² ({w2}) is outside finite positive f64 range"));
            }
        }
        let keep_u = sway.max_modes.min(along_all.len());
        let keep_v = sway.max_modes.min(cross_all.len());
        let along_wind_modes = along_all[..keep_u].to_vec();
        let cross_wind_modes = cross_all[..keep_v].to_vec();

        let mut u_mean_turns = vec![0.0; n];
        if sway.scale == 0.0 {
            return Ok(Self {
                wind,
                anchor,
                axis_u,
                axis_v,
                bone_count: n,
                along_wind_modes,
                cross_wind_modes,
                u_mean_turns,
                u_cos_turns: Vec::new(),
                u_sin_turns: Vec::new(),
                v_cos_turns: Vec::new(),
                v_sin_turns: Vec::new(),
                has_any_deflection: false,
                highest_frequency_hz: 0.0,
            });
        }

        // Per-bone steady wind speed U(z_i), gust envelope g(z_i) and aerodynamic drag constant D_i.
        let u_adv = wind.advection_speed_m_per_s();
        let mut u_speed = vec![0.0; n];
        let mut env = vec![0.0; n];
        let mut drag_const = vec![0.0; n];
        let mut any_drag = false;
        for (i, b) in resolved.iter().enumerate() {
            let z_world = anchor.z + b.drag_centre.z;
            let ui = wind.mean_speed_at_z(z_world);
            let gi = wind.gust_envelope_at_z(z_world);
            let reconfig = if sway.vogel_exponent == 0.0 || u_adv <= 0.0 || ui <= 0.0 {
                1.0
            } else {
                portable_pow((ui / u_adv).max(0.1), sway.vogel_exponent)
            };
            let di = 0.5 * sway.air_density * b.drag_area * reconfig;
            u_speed[i] = ui;
            env[i] = gi;
            drag_const[i] = di;
            if di > 0.0 && ui > 0.0 {
                any_drag = true;
            }
        }

        if !any_drag {
            return Ok(Self {
                wind,
                anchor,
                axis_u,
                axis_v,
                bone_count: n,
                along_wind_modes,
                cross_wind_modes,
                u_mean_turns,
                u_cos_turns: Vec::new(),
                u_sin_turns: Vec::new(),
                v_cos_turns: Vec::new(),
                v_sin_turns: Vec::new(),
                has_any_deflection: false,
                highest_frequency_hz: 0.0,
            });
        }

        let mut has_any_deflection = false;
        if sway.include_mean_lean {
            let mut tau_mean = vec![0.0; n];
            for i in 0..n {
                let f_mean = sway.scale * drag_const[i] * u_speed[i] * u_speed[i];
                if f_mean == 0.0 {
                    continue;
                }
                for &j in &ancestors[i] {
                    let lever = axis_u.cross(resolved[i].drag_centre - resolved[j].head);
                    tau_mean[j] += f_mean * dir.dot(lever);
                }
            }
            for mode in &along_wind_modes {
                let mut proj = 0.0;
                for j in 0..n {
                    proj += mode.joint_angles[j] * tau_mean[j];
                }
                let q_r = proj / (mode.omega_rad_per_s * mode.omega_rad_per_s);
                for j in 0..n {
                    u_mean_turns[j] += (q_r * mode.joint_angles[j]) / TAU;
                }
            }
            if u_mean_turns.iter().any(|&v| v != 0.0) {
                has_any_deflection = true;
            }
        }

        let (u_cos_turns, u_sin_turns, max_fu) = project_harmonics(
            &resolved,
            &ancestors,
            &along_wind_modes,
            wind.u_harmonics(),
            axis_u,
            dir,
            dir,
            cross,
            &u_speed,
            &env,
            &drag_const,
            2.0 * sway.scale,
            sway.damping_ratio,
            per_joint_damping,
        );
        let (v_cos_turns, v_sin_turns, max_fv) = project_harmonics(
            &resolved,
            &ancestors,
            &cross_wind_modes,
            wind.v_harmonics(),
            axis_v,
            cross,
            dir,
            cross,
            &u_speed,
            &env,
            &drag_const,
            sway.scale,
            sway.damping_ratio,
            per_joint_damping,
        );

        let highest_frequency_hz = max_fu.max(max_fv);
        if !highest_frequency_hz.is_finite()
            || !u_mean_turns.iter().all(|v| v.is_finite())
            || !u_cos_turns.iter().all(|v| v.is_finite())
            || !u_sin_turns.iter().all(|v| v.is_finite())
            || !v_cos_turns.iter().all(|v| v.is_finite())
            || !v_sin_turns.iter().all(|v| v.is_finite())
        {
            return Err(format!("{at}: modal sway response overflowed finite f64 range"));
        }
        if highest_frequency_hz > 0.0 {
            has_any_deflection = true;
        }

        Ok(Self {
            wind,
            anchor,
            axis_u,
            axis_v,
            bone_count: n,
            along_wind_modes,
            cross_wind_modes,
            u_mean_turns,
            u_cos_turns,
            u_sin_turns,
            v_cos_turns,
            v_sin_turns,
            has_any_deflection,
            highest_frequency_hz,
        })
    }

    pub(crate) const fn is_moving(&self) -> bool {
        self.has_any_deflection
    }

    pub(crate) const fn highest_frequency_hz(&self) -> f64 {
        self.highest_frequency_hz
    }

    pub(crate) fn along_wind_modes(&self) -> &[BendingMode] {
        &self.along_wind_modes
    }

    pub(crate) fn cross_wind_modes(&self) -> &[BendingMode] {
        &self.cross_wind_modes
    }

    /// Evaluates bone `j`'s local relative joint rotation at `t`, with zero heap allocations.
    pub(crate) fn local_turn(&self, j: usize, t: Time) -> Quat {
        if !self.has_any_deflection {
            return Quat::IDENTITY;
        }
        let u_modes = self.wind.u_harmonics();
        let u_len = if self.u_cos_turns.is_empty() { 0 } else { u_modes.len() };
        let mut angle_u = self.u_mean_turns[j];
        for (m, harm) in u_modes.iter().take(u_len).enumerate() {
            let phase = self.wind.harmonic_phase_turns(harm, self.anchor, t);
            let (s, c) = sin_cos_turns(phase);
            let idx = j * u_len + m;
            angle_u += self.u_cos_turns[idx] * c + self.u_sin_turns[idx] * s;
        }

        let v_modes = self.wind.v_harmonics();
        let v_len = if self.v_cos_turns.is_empty() { 0 } else { v_modes.len() };
        let mut angle_v = 0.0;
        for (m, harm) in v_modes.iter().take(v_len).enumerate() {
            let phase = self.wind.harmonic_phase_turns(harm, self.anchor, t);
            let (s, c) = sin_cos_turns(phase);
            let idx = j * v_len + m;
            angle_v += self.v_cos_turns[idx] * c + self.v_sin_turns[idx] * s;
        }

        turn_from_planes(self.axis_u, angle_u, self.axis_v, angle_v)
    }

    /// Evaluates all `N` bones' local relative joint rotations at `t`, computing each gust
    /// harmonic's `(sin, cos)` once while preserving bit-for-bit agreement with [`Self::local_turn`].
    pub(crate) fn local_turns(&self, t: Time) -> Vec<Quat> {
        let n = self.bone_count;
        if !self.has_any_deflection {
            return vec![Quat::IDENTITY; n];
        }
        let u_modes = self.wind.u_harmonics();
        let u_len = if self.u_cos_turns.is_empty() { 0 } else { u_modes.len() };
        let u_sc: Vec<(f64, f64)> = u_modes
            .iter()
            .take(u_len)
            .map(|harm| sin_cos_turns(self.wind.harmonic_phase_turns(harm, self.anchor, t)))
            .collect();

        let v_modes = self.wind.v_harmonics();
        let v_len = if self.v_cos_turns.is_empty() { 0 } else { v_modes.len() };
        let v_sc: Vec<(f64, f64)> = v_modes
            .iter()
            .take(v_len)
            .map(|harm| sin_cos_turns(self.wind.harmonic_phase_turns(harm, self.anchor, t)))
            .collect();

        let mut out = Vec::with_capacity(n);
        for j in 0..n {
            let mut angle_u = self.u_mean_turns[j];
            for (m, &(s, c)) in u_sc.iter().enumerate() {
                let idx = j * u_len + m;
                angle_u += self.u_cos_turns[idx] * c + self.u_sin_turns[idx] * s;
            }
            let mut angle_v = 0.0;
            for (m, &(s, c)) in v_sc.iter().enumerate() {
                let idx = j * v_len + m;
                angle_v += self.v_cos_turns[idx] * c + self.v_sin_turns[idx] * s;
            }
            out.push(turn_from_planes(self.axis_u, angle_u, self.axis_v, angle_v));
        }
        out
    }

    /// Evaluates per-bone `(world_rest_position, mass_kg, u_rz_m)` projection samples against a
    /// vertical tower at `tower` (`TASK-S6-35`, `docs/research/sway.md` §1) so
    /// [`cav_core::sway::bound_projected`] yields the rigorous first-order unread sway bound `B(d)`.
    ///
    /// Includes both the steady mean-lean static displacement from rest and every gust harmonic's
    /// complex amplitude projected onto the tower's active `(e_r, e_z)` meridian plane (crosswind
    /// motion scores exact `0.0`).
    ///
    /// **Point-bone & linearisation assumption:** treats each bone `i`'s total mass `bone_masses[i]`
    /// as concentrated at its rest centre `bones[i].centre` and linearises joint swing angles
    /// `(θ_u, θ_v)` at the rest pose (`Gait::Still`) rather than integrating voxel extents or
    /// second-order finite rotations. Voxel-extent and finite-angle deviations remain well within
    /// the empirically verified `[1.34, 3.22]` bracketing margin of `sway.md` §1.
    ///
    /// # Panics
    /// When `bones.len() != self.bone_count` or `bone_masses.len() != self.bone_count`.
    pub(crate) fn projected_samples(
        &self,
        bones: &[BoneSpec],
        parents: &[Option<usize>],
        bone_masses: &[f64],
        body_pose: Pose,
        tower: Vec3,
    ) -> Vec<(Vec3, f64, f64)> {
        assert_eq!(bones.len(), self.bone_count, "bone slice length must match compiled bone_count");
        assert_eq!(bone_masses.len(), self.bone_count, "bone_masses length must match compiled bone_count");
        if !self.has_any_deflection {
            return Vec::new();
        }
        let n = self.bone_count;
        let u_len = if self.u_cos_turns.is_empty() { 0 } else { self.wind.u_harmonics().len() };
        let v_len = if self.v_cos_turns.is_empty() { 0 } else { self.wind.v_harmonics().len() };

        // Exact mean-lean static pose per bone (comparing against rest pose `Gait::Still`).
        let mut mean_poses: Vec<Pose> = Vec::with_capacity(n);
        for (i, bone) in bones.iter().take(n).enumerate() {
            let head = Vec3::from_array(bone.head);
            let angle_u = self.u_mean_turns[i];
            let swing =
                if angle_u == 0.0 { Quat::IDENTITY } else { Quat::from_axis_turns(self.axis_u, angle_u) };
            let parent_pose = parents[i].map(|p| mean_poses[p]);
            mean_poses.push(super::compose(parent_pose, swing, head));
        }

        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let m = bone_masses[i];
            if m == 0.0 {
                continue;
            }
            let c_i = Vec3::from_array(bones[i].centre);
            let pos_world = body_pose.apply(c_i);
            let mean_disp_body = mean_poses[i].apply(c_i) - c_i;
            let mean_disp_world = body_pose.rotation.rotate(mean_disp_body);
            let mut disp_rz = radial_vertical_displacement(tower, pos_world, mean_disp_world);

            // Ancestor indices for bone `i` (including `i` itself).
            let mut anc = [0usize; MAX_BONES];
            let mut anc_len = 0usize;
            let mut cur = Some(i);
            while let Some(j) = cur {
                anc[anc_len] = j;
                anc_len += 1;
                cur = parents[j];
            }

            // Along-wind and cross-wind gust harmonics summed coherently over ancestors `j` per harmonic.
            let sum_plane = |len: usize, axis: Vec3, cos_t: &[f64], sin_t: &[f64]| -> f64 {
                let mut sum = 0.0;
                for hm in 0..len {
                    let mut re_body = Vec3::ZERO;
                    let mut im_body = Vec3::ZERO;
                    for &j in &anc[..anc_len] {
                        let idx = j * len + hm;
                        let theta_re = TAU * cos_t[idx];
                        let theta_im = TAU * sin_t[idx];
                        if theta_re == 0.0 && theta_im == 0.0 {
                            continue;
                        }
                        let lever = axis.cross(c_i - Vec3::from_array(bones[j].head));
                        re_body = re_body + lever * theta_re;
                        im_body = im_body + lever * theta_im;
                    }
                    let re_world = body_pose.rotation.rotate(re_body);
                    let im_world = body_pose.rotation.rotate(im_body);
                    sum += radial_vertical_complex_displacement(tower, pos_world, re_world, im_world);
                }
                sum
            };
            disp_rz += sum_plane(u_len, self.axis_u, &self.u_cos_turns, &self.u_sin_turns);
            disp_rz += sum_plane(v_len, self.axis_v, &self.v_cos_turns, &self.v_sin_turns);

            if disp_rz > 0.0 {
                samples.push((pos_world, m, disp_rz));
            }
        }
        samples
    }

    /// Evaluates `(ledger_rigid_lean, ledger_point_mass, max_com_shift_m)` for `self` at `tower`
    /// using exact second-moment bounds over the steady mean lean and all gust harmonics (`TASK-S6-36`).
    ///
    /// Accounts for both piece-centre displacement residuals and finite-bone rotational tensor
    /// residuals (`√2 ‖S_i‖_F |δθ_i|`).
    ///
    /// # Panics
    /// When `bones.len()`, `bone_masses.len()`, `bone_local_coms.len()`, or
    /// `bone_tensor_norms.len()` differs from `self.bone_count`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn far_merge_ledgers(
        &self,
        bones: &[BoneSpec],
        parents: &[Option<usize>],
        bone_masses: &[f64],
        bone_local_coms: &[Vec3],
        bone_tensor_norms: &[f64],
        body_pose: Pose,
        tower: Vec3,
        reader: &Reader,
    ) -> (f64, f64, f64) {
        assert_eq!(bones.len(), self.bone_count);
        assert_eq!(bone_masses.len(), self.bone_count);
        assert_eq!(bone_local_coms.len(), self.bone_count);
        assert_eq!(bone_tensor_norms.len(), self.bone_count);
        if !self.has_any_deflection {
            return (0.0, 0.0, 0.0);
        }
        let r = body_pose.rotation;
        let pose_finite = finite_vec3(body_pose.position)
            && r.x.is_finite()
            && r.y.is_finite()
            && r.z.is_finite()
            && r.w.is_finite();
        if !pose_finite || !finite_vec3(tower) || self.bone_count == 0 {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let n = self.bone_count;
        let mut total_mass = 0.0;
        let mut cm_body_acc = Vec3::ZERO;
        let mut c_body = Vec::with_capacity(n);
        let mut pos_world = Vec::with_capacity(n);
        for i in 0..n {
            let m = bone_masses[i];
            let bone_centre = Vec3::from_array(bones[i].centre);
            let bone_head = Vec3::from_array(bones[i].head);
            if !m.is_finite()
                || !finite_vec3(bone_local_coms[i])
                || !bone_tensor_norms[i].is_finite()
                || !finite_vec3(bone_centre)
                || !finite_vec3(bone_head)
            {
                return (f64::NAN, f64::NAN, f64::NAN);
            }
            let ci = bone_centre + bone_local_coms[i];
            c_body.push(ci);
            pos_world.push(body_pose.apply(ci));
            total_mass += m;
            cm_body_acc = cm_body_acc + ci * m;
        }
        if !(total_mass.is_finite() && total_mass > 0.0) {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let rest_cm_world = body_pose.apply(cm_body_acc * (1.0 / total_mass));
        let pivot_world = body_pose.apply(Vec3::from_array(bones[0].head));
        let r0 = rest_cm_world - pivot_world;
        let r0_len2 = r0.dot(r0);

        let kernel = TowerMergeKernel::new(reader, tower, rest_cm_world, &pos_world);

        // Precompute ancestor lists per bone.
        let mut ancs = Vec::with_capacity(n);
        for i in 0..n {
            let mut list = Vec::new();
            let mut cur = Some(i);
            while let Some(j) = cur {
                list.push(j);
                cur = parents[j];
            }
            ancs.push(list);
        }

        let mut led_l1 = 0.0;
        let mut led_l2 = 0.0;
        let mut max_cm_shift = 0.0;

        let mut eval_component = |samples: &[HarmonicSwaySample], theta_re: &[Vec3], theta_im: &[Vec3]| {
            let (_, _, cm_re, cm_im) = centre_of_mass_harmonic(samples);
            let cm_shift = norm2(cm_re.length(), cm_im.length());
            max_cm_shift += cm_shift;
            let lean = rigid_lean_harmonics(samples, pivot_world);
            let (lean_th_re, lean_th_im) = if r0_len2 > 0.0 {
                (r0.cross(cm_re) * (1.0 / r0_len2), r0.cross(cm_im) * (1.0 / r0_len2))
            } else {
                (Vec3::ZERO, Vec3::ZERO)
            };

            let mut l1_pieces = Vec::with_capacity(n);
            let mut l2_pieces = Vec::with_capacity(n);
            for i in 0..n {
                let full_i = &samples[i];
                let lean_i = &lean[i];
                let d_th_re = theta_re[i] - lean_th_re;
                let d_th_im = theta_im[i] - lean_th_im;
                let d_th_mag = norm2(d_th_re.length(), d_th_im.length());
                let th_mag = norm2(theta_re[i].length(), theta_im[i].length());
                let s_norm = bone_tensor_norms[i];
                l1_pieces.push(MergeResidualPiece {
                    position: full_i.position,
                    mass_kg: full_i.mass_kg,
                    diff_re: full_i.re - lean_i.re,
                    diff_im: full_i.im - lean_i.im,
                    rem_re: full_i.re - lean_i.re,
                    rem_im: full_i.im - lean_i.im,
                    tensor_residual_kg_m2: SQRT_2 * s_norm * d_th_mag,
                });
                l2_pieces.push(MergeResidualPiece {
                    position: full_i.position,
                    mass_kg: full_i.mass_kg,
                    diff_re: full_i.re - cm_re,
                    diff_im: full_i.im - cm_im,
                    rem_re: full_i.re,
                    rem_im: full_i.im,
                    tensor_residual_kg_m2: SQRT_2 * s_norm * th_mag,
                });
            }
            led_l1 += kernel.evaluate(&l1_pieces);
            led_l2 += kernel.evaluate(&l2_pieces);
        };

        // 1. Steady mean lean (`u_mean_turns`).
        if self.u_mean_turns.iter().any(|&v| v != 0.0) {
            let mut mean_poses: Vec<Pose> = Vec::with_capacity(n);
            for (i, bone) in bones.iter().take(n).enumerate() {
                let head = Vec3::from_array(bone.head);
                let angle_u = self.u_mean_turns[i];
                let swing =
                    if angle_u == 0.0 { Quat::IDENTITY } else { Quat::from_axis_turns(self.axis_u, angle_u) };
                mean_poses.push(super::compose(parents[i].map(|p| mean_poses[p]), swing, head));
            }
            let axis_u_world = body_pose.rotation.rotate(self.axis_u);
            let mut samples_mean = Vec::with_capacity(n);
            let mut th_re = Vec::with_capacity(n);
            let th_im = vec![Vec3::ZERO; n];
            for i in 0..n {
                let disp_world = body_pose.rotation.rotate(mean_poses[i].apply(c_body[i]) - c_body[i]);
                samples_mean.push(HarmonicSwaySample {
                    position: pos_world[i],
                    mass_kg: bone_masses[i],
                    re: disp_world,
                    im: Vec3::ZERO,
                });
                let total_u: f64 = ancs[i].iter().map(|&j| self.u_mean_turns[j] * TAU).sum();
                th_re.push(axis_u_world * total_u);
            }
            eval_component(&samples_mean, &th_re, &th_im);
        }

        // 2. Along-wind and cross-wind gust harmonics.
        let mut eval_plane = |len: usize, axis: Vec3, cos_t: &[f64], sin_t: &[f64]| {
            let axis_world = body_pose.rotation.rotate(axis);
            for hm in 0..len {
                let mut samples = Vec::with_capacity(n);
                let mut th_re = Vec::with_capacity(n);
                let mut th_im = Vec::with_capacity(n);
                let mut active = false;
                for i in 0..n {
                    let mut re_body = Vec3::ZERO;
                    let mut im_body = Vec3::ZERO;
                    let mut sum_th_re = 0.0;
                    let mut sum_th_im = 0.0;
                    for &j in &ancs[i] {
                        let idx = j * len + hm;
                        let theta_re = TAU * cos_t[idx];
                        let theta_im = TAU * sin_t[idx];
                        if theta_re == 0.0 && theta_im == 0.0 {
                            continue;
                        }
                        active = true;
                        let lever = axis.cross(c_body[i] - Vec3::from_array(bones[j].head));
                        re_body = re_body + lever * theta_re;
                        im_body = im_body + lever * theta_im;
                        sum_th_re += theta_re;
                        sum_th_im += theta_im;
                    }
                    samples.push(HarmonicSwaySample {
                        position: pos_world[i],
                        mass_kg: bone_masses[i],
                        re: body_pose.rotation.rotate(re_body),
                        im: body_pose.rotation.rotate(im_body),
                    });
                    th_re.push(axis_world * sum_th_re);
                    th_im.push(axis_world * sum_th_im);
                }
                if active {
                    eval_component(&samples, &th_re, &th_im);
                }
            }
        };

        let u_len = if self.u_cos_turns.is_empty() { 0 } else { self.wind.u_harmonics().len() };
        let v_len = if self.v_cos_turns.is_empty() { 0 } else { self.wind.v_harmonics().len() };
        eval_plane(u_len, self.axis_u, &self.u_cos_turns, &self.u_sin_turns);
        eval_plane(v_len, self.axis_v, &self.v_cos_turns, &self.v_sin_turns);

        (led_l1, led_l2, max_cm_shift)
    }
}

fn turn_from_planes(axis_u: Vec3, angle_u_turns: f64, axis_v: Vec3, angle_v_turns: f64) -> Quat {
    if angle_u_turns == 0.0 && angle_v_turns == 0.0 {
        return Quat::IDENTITY;
    }
    let qu = if angle_u_turns == 0.0 { Quat::IDENTITY } else { Quat::from_axis_turns(axis_u, angle_u_turns) };
    let qv = if angle_v_turns == 0.0 { Quat::IDENTITY } else { Quat::from_axis_turns(axis_v, angle_v_turns) };
    if qu.is_identity() {
        qv
    } else if qv.is_identity() {
        qu
    } else {
        qu.mul(qv)
    }
}

fn solve_plane_modes(
    bones: &[ResolvedBone],
    ancestors: &[Vec<usize>],
    k_diag: &[f64],
    axis: Vec3,
) -> Result<Vec<BendingMode>, String> {
    let n = bones.len();
    let mut m_rel = vec![0.0; n * n];
    let mut levers = [Vec3::ZERO; MAX_BONES];
    for (i, anc) in ancestors.iter().enumerate() {
        let len = anc.len();
        for (a_idx, &j) in anc.iter().enumerate() {
            levers[a_idx] = axis.cross(bones[i].centre - bones[j].head);
        }
        let mass_i = bones[i].mass;
        let inertia_i = bones[i].inertia;
        for a_idx in 0..len {
            let j = anc[a_idx];
            let lev_j = levers[a_idx];
            let row = j * n;
            for b_idx in 0..len {
                let l = anc[b_idx];
                m_rel[row + l] += mass_i * lev_j.dot(levers[b_idx]) + inertia_i;
            }
        }
    }
    solve_diagonal_k_modes(&m_rel, k_diag, n)
}

#[allow(clippy::too_many_arguments)]
fn project_harmonics(
    bones: &[ResolvedBone],
    ancestors: &[Vec<usize>],
    modes: &[BendingMode],
    harmonics: &[GustHarmonic],
    bend_axis: Vec3,
    force_dir: Vec3,
    wind_dir: Vec3,
    cross_dir: Vec3,
    u_speed: &[f64],
    env: &[f64],
    drag_const: &[f64],
    force_scale: f64,
    zeta_1: f64,
    per_joint_damping: Option<(&[f64], &[f64])>,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n = bones.len();
    let m_count = harmonics.len();
    if m_count == 0 || modes.is_empty() || force_scale == 0.0 {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let omega_1 = modes[0].omega_rad_per_s;
    let modal_zetas: Vec<f64> = modes
        .iter()
        .map(|mode| {
            let wr = mode.omega_rad_per_s;
            if let Some((k_diag, zetas)) = per_joint_damping {
                // Diagonal modal projection of non-classical `c_j = 2 ζ_j k_j / ω_1`
                // (`φ_rᵀ C φ_r = 2 ζ_r ω_r`, omitting off-diagonal `r ≠ s` coupling).
                let mut weighted = 0.0;
                for j in 0..n {
                    let phi_j = mode.joint_angles[j];
                    weighted += zetas[j] * k_diag[j] * phi_j * phi_j;
                }
                weighted / (omega_1 * wr)
            } else {
                zeta_1 * (wr / omega_1)
            }
        })
        .collect();
    let mut cos_table = vec![0.0; n * m_count];
    let mut sin_table = vec![0.0; n * m_count];
    let mut max_freq = 0.0_f64;
    let mut any_non_zero = false;

    // Precompute virtual-work lever projections `force_dir · (bend_axis × (c_aero,i − h_j))`
    // only along each bone's active ancestor chain (`ancestors[i]`).
    let mut lever_proj = vec![0.0; n * n];
    let mut dx_u = vec![0.0; n];
    let mut dx_v = vec![0.0; n];
    let mut f_base = vec![0.0; n];
    for i in 0..n {
        dx_u[i] = wind_dir.dot(bones[i].drag_centre);
        dx_v[i] = cross_dir.dot(bones[i].drag_centre);
        f_base[i] = force_scale * drag_const[i] * u_speed[i] * env[i];
        let row = i * n;
        for &j in &ancestors[i] {
            lever_proj[row + j] = force_dir.dot(bend_axis.cross(bones[i].drag_centre - bones[j].head));
        }
    }

    let mut tau_cos = vec![0.0; n];
    let mut tau_sin = vec![0.0; n];
    for (m, harm) in harmonics.iter().enumerate() {
        if harm.amplitude_m_per_s == 0.0 {
            continue;
        }
        tau_cos.fill(0.0);
        tau_sin.fill(0.0);
        let mut m_active = false;
        for i in 0..n {
            let fi = f_base[i] * harm.amplitude_m_per_s;
            if fi == 0.0 {
                continue;
            }
            let delta_turns =
                harm.streamwise_wavenumber_per_m * dx_u[i] + harm.lateral_wavenumber_per_m * dx_v[i];
            let (sin_d, cos_d) = if delta_turns == 0.0 { (0.0, 1.0) } else { sin_cos_turns(delta_turns) };
            let f_cos = fi * cos_d;
            let f_sin = fi * sin_d;
            let row = i * n;
            for &j in &ancestors[i] {
                let lp = lever_proj[row + j];
                if lp != 0.0 {
                    tau_cos[j] += f_cos * lp;
                    tau_sin[j] += f_sin * lp;
                    m_active = true;
                }
            }
        }
        if !m_active {
            continue;
        }
        let omega = TAU * harm.frequency_hz;
        for (r, mode) in modes.iter().enumerate() {
            let mut p_cos = 0.0;
            let mut p_sin = 0.0;
            for j in 0..n {
                p_cos += mode.joint_angles[j] * tau_cos[j];
                p_sin += mode.joint_angles[j] * tau_sin[j];
            }
            let wr = mode.omega_rad_per_s;
            let zeta_r = modal_zetas[r];
            let dr = wr * wr - omega * omega;
            let di = 2.0 * zeta_r * wr * omega;
            let denom = dr * dr + di * di;
            if denom == 0.0 {
                continue;
            }
            let h_re = dr / denom;
            let h_im = di / denom;
            let q_cos = (h_re * p_cos - h_im * p_sin) / TAU;
            let q_sin = (h_im * p_cos + h_re * p_sin) / TAU;
            for (j, &phi_j) in mode.joint_angles.iter().enumerate().take(n) {
                let idx = j * m_count + m;
                let c_term = q_cos * phi_j;
                let s_term = q_sin * phi_j;
                cos_table[idx] += c_term;
                sin_table[idx] += s_term;
                if c_term != 0.0 || s_term != 0.0 {
                    any_non_zero = true;
                }
            }
        }
        max_freq = max_freq.max(harm.frequency_hz);
    }

    if !any_non_zero { (Vec::new(), Vec::new(), 0.0) } else { (cos_table, sin_table, max_freq) }
}
