//! Single-leaf acoustic material physics: areal mass, plate bending stiffness, coincidence
//! (critical) frequency, limp-leaf mass-law transmission loss, Sharp's coincidence-damped
//! transmission-loss model, flanking caps, and the half-space impedance diagnostic
//! (`TASK-S31-01`, `docs/research/audio.md` §2.2, `SA-3`).
//!
//! Units and conventions:
//! - Mass density `rho` in `kg/m³`, plate thickness `h` in `m`, areal mass `m'' = rho * h` in
//!   `kg/m²`;
//! - Young's modulus `E` in pascals (`Pa`), Poisson's ratio `nu` dimensionless (`-1 < nu < 0.5`),
//!   plate bending stiffness per unit width `B = E h³ / (12 (1 - nu²))` in `N·m`;
//! - Frequencies `f` and coincidence frequency `f_c` in hertz (`Hz`), sound speed `c_0` in `m/s`,
//!   characteristic impedance `Z_0 = rho_0 * c_0` in `Pa·s/m` (rayls);
//! - Transmission loss `TL` and flanking ceiling `max_tl` in decibels (`dB`, power ratio
//!   `10 * lg(1 / tau)`); surface absorption `alpha`, scattering `s` and internal damping loss
//!   factor `eta` are dimensionless.
//! - **Portable bit-exact arithmetic**: every function uses only `+`, `-`, `*`, `/` and `sqrt` of
//!   `f64` together with [`crate::portable::ln`] and [`crate::portable::exp`] (no `mul_add`, no
//!   platform `libm`), producing identical bits on native targets and `wasm32-unknown-unknown`.

use std::f64::consts::{LN_2, LN_10, LOG10_E, PI, SQRT_2};
use std::fmt;

use crate::Vec3;
use crate::forward::Source;
use crate::portable;
use crate::time::{Time, turns};
use crate::trig::{cos_turns, sin_cos_turns};
use crate::voxel::kernel::cube_difference;
use crate::voxel::summary::Summary;

/// Number of audible octave bands (`63 Hz … 8 000 Hz`, `docs/research/audio.md` §§2.2, 4.1).
pub const EAR_BANDS: usize = 8;

/// Nominal centre frequencies of the 8 audible octave bands, hertz (`63 Hz … 8 000 Hz`).
pub const EAR_BAND_CENTRES_HZ: [f64; EAR_BANDS] =
    [63.0, 125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0];

/// Standard dry-air mass density at `20 °C` and `101.325 kPa`, `kg/m³`
/// (`docs/research/audio/audio_materials.py`).
pub const AIR_DENSITY_KG_M3: f64 = 1.204;

/// Standard dry-air speed of sound at `20 °C`, `m/s` (`docs/research/audio/audio_materials.py`).
pub const SOUND_SPEED_M_S: f64 = 343.2;

/// Characteristic acoustic impedance of standard dry air `Z_0 = rho_0 * c_0`, `Pa·s/m` (rayls).
pub const AIR_IMPEDANCE_RAYL: f64 = AIR_DENSITY_KG_M3 * SOUND_SPEED_M_S;

/// Default flanking transmission-loss ceiling per wall, decibels (`60.0 dB`;
/// `docs/research/audio.md` §2.2, `SA-3`).
pub const DEFAULT_MAX_TL_DB: f64 = 60.0;

/// Minimum permitted per-material `max_tl` override, decibels (`1.0e-6 dB`).
pub const MIN_MAX_TL_DB: f64 = 1.0e-6;

/// Upper validation ceiling for a per-material `max_tl` override, decibels (`200.0 dB`).
pub const MAX_TL_LIMIT_DB: f64 = 200.0;

/// Minimum permitted internal structural damping loss factor `eta` (`1.0e-9`, `Q <= 10^9`),
/// keeping `2 * eta / pi` well inside normal `f64` range.
pub const MIN_LOSS_FACTOR: f64 = 1.0e-9;

/// Maximum permitted internal structural damping loss factor `eta` (`1.0`).
pub const MAX_LOSS_FACTOR: f64 = 1.0;

/// Default internal structural damping loss factor `eta` (`0.01`, typical masonry/timber damping)
/// used when a custom scene material supplies `young` and `poisson` without `loss_factor`.
pub const DEFAULT_LOSS_FACTOR: f64 = 0.01;

/// Default diffuse surface scattering coefficient (`0.05`, smooth wall) when omitted on a custom
/// scene material.
pub const DEFAULT_SCATTERING: f64 = 0.05;

/// Default per-band surface absorption (`0.02`, hard smooth surface) when omitted on a custom
/// scene material.
pub const DEFAULT_ABSORPTION: [f64; EAR_BANDS] = [0.02; EAR_BANDS];

/// Minimum solid slab mass density accepted by [`ElasticSlab`], `kg/m³` (`1.0e-3 kg/m³`).
pub const MIN_SLAB_DENSITY_KG_M3: f64 = 1.0e-3;

/// Maximum solid slab mass density accepted by [`ElasticSlab`], `kg/m³` (`1.0e6 kg/m³`).
pub const MAX_SLAB_DENSITY_KG_M3: f64 = 1.0e6;

/// Minimum Young's modulus accepted by [`ElasticSlab`], pascals (`1.0 Pa`).
pub const MIN_YOUNG_PA: f64 = 1.0;

/// Maximum Young's modulus accepted by [`ElasticSlab`], pascals (`1.0e14 Pa`).
pub const MAX_YOUNG_PA: f64 = 1.0e14;

/// Minimum Poisson's ratio `nu` accepted by [`ElasticSlab`] (`-1.0 + 1e-9`), keeping `1 + nu > 0`
/// and `1 - nu² > 0` strictly inside normal `f64` range.
pub const MIN_SLAB_POISSON: f64 = -1.0 + 1.0e-9;

/// Maximum Poisson's ratio `nu` accepted by [`ElasticSlab`] (`0.5 - 0.5e-9`), keeping
/// `1 - 2 nu > 0` and `1 - nu² > 0` strictly inside normal `f64` range.
pub const MAX_SLAB_POISSON: f64 = 0.5 - 0.5e-9;

/// Minimum slab thickness `h` accepted by [`ElasticSlab`], metres (`1.0e-6 m` = `1 µm`).
pub const MIN_THICKNESS_M: f64 = 1.0e-6;

/// Maximum slab thickness `h` accepted by [`ElasticSlab`], metres (`1.0e3 m` = `1 km`).
pub const MAX_THICKNESS_M: f64 = 1.0e3;

/// Minimum areal mass `m''` accepted by [`limp_mass_law_tl_db_in`], `kg/m²` (`1.0e-9 kg/m²`).
pub const MIN_AREAL_MASS_KG_M2: f64 = 1.0e-9;

/// Maximum areal mass `m''` accepted by [`limp_mass_law_tl_db_in`], `kg/m²` (`1.0e12 kg/m²`).
pub const MAX_AREAL_MASS_KG_M2: f64 = 1.0e12;

/// Minimum acoustic frequency `f` accepted by slab transmission queries, hertz (`1.0e-6 Hz`).
pub const MIN_FREQUENCY_HZ: f64 = 1.0e-6;

/// Maximum acoustic frequency `f` accepted by slab transmission queries, hertz (`1.0e9 Hz`).
pub const MAX_FREQUENCY_HZ: f64 = 1.0e9;

/// Minimum fluid-medium density accepted by `*_in` queries, `kg/m³` (`1.0e-6 kg/m³`).
pub const MIN_AIR_DENSITY_KG_M3: f64 = 1.0e-6;

/// Maximum fluid-medium density accepted by `*_in` queries, `kg/m³` (`1.0e5 kg/m³`).
pub const MAX_AIR_DENSITY_KG_M3: f64 = 1.0e5;

/// Minimum fluid-medium sound speed accepted by `*_in` queries, `m/s` (`1.0 m/s`).
pub const MIN_SOUND_SPEED_M_S: f64 = 1.0;

/// Maximum fluid-medium sound speed accepted by `*_in` queries, `m/s` (`1.0e5 m/s`).
pub const MAX_SOUND_SPEED_M_S: f64 = 1.0e5;

/// Exact `2^54` factor used to scale IEEE-754 subnormals into normal range before `portable::ln`.
const TWO_POW_54: f64 = 18_014_398_509_481_984.0;

/// `54 * ln(2)`, subtracted after scaling a subnormal by `2^54`.
const FIFTY_FOUR_LN_2: f64 = 54.0 * LN_2;

/// Named errors returned when validating acoustic surface data or computing elastic-slab
/// transmission loss and coincidence frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AcousticMaterialError {
    /// Material has no Young's modulus (`young: None`, e.g. a fluid, granular soil or melt), so
    /// plate bending stiffness and coincidence frequency are undefined.
    MissingYoungModulus,
    /// Material has no isotropic Poisson's ratio (`poisson: None`), so isotropic plate bending
    /// stiffness and coincidence frequency are undefined.
    MissingPoissonRatio,
    /// Mass density `rho` (or areal mass `m''`) was non-finite or outside its physical domain.
    InvalidDensity {
        /// Rejected density (`kg/m³`) or areal mass (`kg/m²`).
        density_kg_m3: f64,
    },
    /// Young's modulus `E` was non-finite or outside `[MIN_YOUNG_PA, MAX_YOUNG_PA]`.
    InvalidYoungModulus {
        /// Rejected Young's modulus, `Pa`.
        young_pa: f64,
    },
    /// Poisson's ratio `nu` was non-finite or outside its stability domain.
    InvalidPoissonRatio {
        /// Rejected Poisson's ratio, dimensionless.
        poisson: f64,
    },
    /// Slab thickness `h` was non-finite or outside `[MIN_THICKNESS_M, MAX_THICKNESS_M]`.
    InvalidThickness {
        /// Rejected thickness, `m`.
        thickness_m: f64,
    },
    /// Acoustic frequency `f` was non-finite or outside `[MIN_FREQUENCY_HZ, MAX_FREQUENCY_HZ]`.
    InvalidFrequency {
        /// Rejected frequency, `Hz`.
        frequency_hz: f64,
    },
    /// Medium density `rho_0` or sound speed `c_0` was non-finite or outside its physical bounds.
    InvalidMedium {
        /// Medium density, `kg/m³`.
        air_density_kg_m3: f64,
        /// Medium sound speed, `m/s`.
        sound_speed_m_s: f64,
    },
    /// Internal damping loss factor `eta` was non-finite or outside
    /// `[MIN_LOSS_FACTOR, MAX_LOSS_FACTOR]`.
    InvalidLossFactor {
        /// Rejected loss factor, dimensionless.
        loss_factor: f64,
    },
    /// Flanking ceiling `max_tl` was non-finite or outside `[MIN_MAX_TL_DB, MAX_TL_LIMIT_DB]`.
    InvalidMaxTl {
        /// Rejected ceiling, `dB`.
        max_tl_db: f64,
    },
    /// One band's surface absorption `alpha` was non-finite or outside `[0.0, 1.0]`.
    InvalidAbsorption {
        /// Octave band index `0 .. EAR_BANDS`.
        band: usize,
        /// Rejected absorption coefficient, dimensionless.
        value: f64,
    },
    /// Surface scattering coefficient `s` was non-finite or outside `[0.0, 1.0]`.
    InvalidScattering {
        /// Rejected scattering coefficient, dimensionless.
        scattering: f64,
    },
}

impl fmt::Display for AcousticMaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingYoungModulus => {
                write!(
                    f,
                    "material has no Young's modulus E (`young`), required for plate bending and coincidence"
                )
            }
            Self::MissingPoissonRatio => {
                write!(
                    f,
                    "material has no Poisson's ratio nu (`poisson`), required for plate bending and coincidence"
                )
            }
            Self::InvalidDensity { density_kg_m3 } => write!(
                f,
                "slab density must be finite and in [{MIN_SLAB_DENSITY_KG_M3:e}, {MAX_SLAB_DENSITY_KG_M3:e}] kg/m^3, got {density_kg_m3}"
            ),
            Self::InvalidYoungModulus { young_pa } => write!(
                f,
                "Young's modulus E must be finite and in [{MIN_YOUNG_PA:e}, {MAX_YOUNG_PA:e}] Pa, got {young_pa}"
            ),
            Self::InvalidPoissonRatio { poisson } => {
                write!(f, "Poisson's ratio nu must be finite and strictly inside (-1, 0.5), got {poisson}")
            }
            Self::InvalidThickness { thickness_m } => write!(
                f,
                "slab thickness must be finite and in [{MIN_THICKNESS_M:e}, {MAX_THICKNESS_M:e}] m, got {thickness_m}"
            ),
            Self::InvalidFrequency { frequency_hz } => write!(
                f,
                "frequency must be finite and in [{MIN_FREQUENCY_HZ:e}, {MAX_FREQUENCY_HZ:e}] Hz, got {frequency_hz}"
            ),
            Self::InvalidMedium { air_density_kg_m3, sound_speed_m_s } => write!(
                f,
                "air density ({air_density_kg_m3} kg/m^3) and sound speed ({sound_speed_m_s} m/s) are out of physical range"
            ),
            Self::InvalidLossFactor { loss_factor } => write!(
                f,
                "loss_factor eta must be finite and in [{MIN_LOSS_FACTOR:e}, {MAX_LOSS_FACTOR}], got {loss_factor}"
            ),
            Self::InvalidMaxTl { max_tl_db } => write!(
                f,
                "max_tl must be finite and in [{MIN_MAX_TL_DB:e}, {MAX_TL_LIMIT_DB}] dB, got {max_tl_db}"
            ),
            Self::InvalidAbsorption { band, value } => {
                write!(f, "absorption[{band}] must be finite and in [0, 1], got {value}")
            }
            Self::InvalidScattering { scattering } => {
                write!(f, "scattering must be finite and in [0, 1], got {scattering}")
            }
        }
    }
}

impl std::error::Error for AcousticMaterialError {}

/// Total IEEE-754 natural logarithm built on [`crate::portable::ln`]: returns `NaN` for `NaN` or
/// negative values, `-inf` for `±0.0`, `+inf` for `+inf`, rescales positive subnormals via `2^54`,
/// and delegates positive normal finite values directly to [`crate::portable::ln`].
#[inline]
fn total_portable_ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        f64::NAN
    } else if x == 0.0 {
        f64::NEG_INFINITY
    } else if !x.is_finite() {
        f64::INFINITY
    } else if x < f64::MIN_POSITIVE {
        portable::ln(x * TWO_POW_54) - FIFTY_FOUR_LN_2
    } else {
        portable::ln(x)
    }
}

/// Total IEEE-754 portable base-10 logarithm `log10(x)` (`< 2 ulp` across positive normal and
/// subnormal `f64`, `-inf` at `±0.0`, `+inf` at `+inf`, `NaN` for negative or `NaN`; identical bits
/// across native and WebAssembly targets).
#[inline]
#[must_use]
pub fn portable_log10(x: f64) -> f64 {
    total_portable_ln(x) * LOG10_E
}

/// Converts an attenuation `loss_db` (`dB`, non-negative attenuates) to a linear amplitude factor
/// `10^(-loss_db / 20)` via [`crate::portable::exp`]. Exact `1.0` at `0.0 dB`, preserves `NaN`, and
/// maps `+inf -> 0.0` / `-inf -> +inf`.
#[inline]
#[must_use]
pub fn db_to_amplitude_gain(loss_db: f64) -> f64 {
    if loss_db.is_nan() {
        return f64::NAN;
    }
    if loss_db == 0.0 {
        return 1.0;
    }
    if !loss_db.is_finite() {
        return if loss_db > 0.0 { 0.0 } else { f64::INFINITY };
    }
    let exponent = -0.05 * loss_db * LN_10;
    if exponent <= -700.0 {
        0.0
    } else if exponent >= 700.0 {
        portable::exp(700.0)
    } else {
        portable::exp(exponent)
    }
}

/// Converts an attenuation `loss_db` (`dB`, non-negative attenuates) to a linear energy/intensity
/// transmission coefficient `tau = 10^(-loss_db / 10)` via [`crate::portable::exp`]. Exact `1.0` at
/// `0.0 dB`, preserves `NaN`, and maps `+inf -> 0.0` / `-inf -> +inf`.
#[inline]
#[must_use]
pub fn db_to_power_gain(loss_db: f64) -> f64 {
    if loss_db.is_nan() {
        return f64::NAN;
    }
    if loss_db == 0.0 {
        return 1.0;
    }
    if !loss_db.is_finite() {
        return if loss_db > 0.0 { 0.0 } else { f64::INFINITY };
    }
    let exponent = -0.1 * loss_db * LN_10;
    if exponent <= -700.0 {
        0.0
    } else if exponent >= 700.0 {
        portable::exp(700.0)
    } else {
        portable::exp(exponent)
    }
}

#[inline]
fn validate_medium(air_density_kg_m3: f64, sound_speed_m_s: f64) -> Result<f64, AcousticMaterialError> {
    if !(air_density_kg_m3.is_finite()
        && (MIN_AIR_DENSITY_KG_M3..=MAX_AIR_DENSITY_KG_M3).contains(&air_density_kg_m3)
        && sound_speed_m_s.is_finite()
        && (MIN_SOUND_SPEED_M_S..=MAX_SOUND_SPEED_M_S).contains(&sound_speed_m_s))
    {
        return Err(AcousticMaterialError::InvalidMedium { air_density_kg_m3, sound_speed_m_s });
    }
    Ok(air_density_kg_m3 * sound_speed_m_s)
}

#[inline]
fn validate_frequency(frequency_hz: f64) -> Result<(), AcousticMaterialError> {
    if !(frequency_hz.is_finite() && (MIN_FREQUENCY_HZ..=MAX_FREQUENCY_HZ).contains(&frequency_hz)) {
        return Err(AcousticMaterialError::InvalidFrequency { frequency_hz });
    }
    Ok(())
}

/// Normal-incidence limp-leaf mass-law transmission loss in a medium `(air_density_kg_m3,
/// sound_speed_m_s)` (`Z_0 = rho_0 * c_0` in `Pa·s/m`), in decibels (`dB`):
///
/// `TL_0(f) = 10 * lg[1 + (pi * f * m'' / Z_0)^2]`
///
/// (`docs/research/audio.md` §2.2, `docs/research/audio/audio_materials.py` `tl_mass`).
///
/// # Errors
/// Returns [`AcousticMaterialError::InvalidDensity`] if `areal_mass_kg_m2` lies outside
/// `[MIN_AREAL_MASS_KG_M2, MAX_AREAL_MASS_KG_M2]`, [`AcousticMaterialError::InvalidFrequency`] if
/// `frequency_hz` lies outside `[MIN_FREQUENCY_HZ, MAX_FREQUENCY_HZ]`, or
/// [`AcousticMaterialError::InvalidMedium`] if the medium constants are out of range.
pub fn limp_mass_law_tl_db_in(
    areal_mass_kg_m2: f64,
    frequency_hz: f64,
    air_density_kg_m3: f64,
    sound_speed_m_s: f64,
) -> Result<f64, AcousticMaterialError> {
    if !(areal_mass_kg_m2.is_finite()
        && (MIN_AREAL_MASS_KG_M2..=MAX_AREAL_MASS_KG_M2).contains(&areal_mass_kg_m2))
    {
        return Err(AcousticMaterialError::InvalidDensity { density_kg_m3: areal_mass_kg_m2 });
    }
    validate_frequency(frequency_hz)?;
    let z0 = validate_medium(air_density_kg_m3, sound_speed_m_s)?;
    Ok(limp_mass_law_unchecked(areal_mass_kg_m2, frequency_hz, z0))
}

/// Normal-incidence limp-leaf mass-law transmission loss in standard `20 °C` air
/// ([`AIR_DENSITY_KG_M3`], [`SOUND_SPEED_M_S`]), in decibels (`dB`).
///
/// # Errors
/// As [`limp_mass_law_tl_db_in`].
pub fn limp_mass_law_tl_db(areal_mass_kg_m2: f64, frequency_hz: f64) -> Result<f64, AcousticMaterialError> {
    limp_mass_law_tl_db_in(areal_mass_kg_m2, frequency_hz, AIR_DENSITY_KG_M3, SOUND_SPEED_M_S)
}

#[inline]
fn limp_mass_law_unchecked(areal_mass_kg_m2: f64, frequency_hz: f64, z0: f64) -> f64 {
    let ratio = (PI * frequency_hz * areal_mass_kg_m2) / z0;
    if ratio >= 1.0e150 { 20.0 * portable_log10(ratio) } else { 10.0 * portable_log10(1.0 + ratio * ratio) }
}

/// Validated isotropic single-leaf elastic plate for coincidence and transmission-loss evaluation
/// (`docs/research/audio.md` §2.2, `SA-3`).
///
/// Not for double-leaf cavity walls (mass–air–mass resonances), thick porous-absorber propagation,
/// low-frequency room modes below the Schroeder frequency (`TASK-S31-17`), or deriving surface
/// `absorption` (which depends on surface porosity and roughness rather than `E`, `nu` and `rho`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElasticSlab {
    density_kg_m3: f64,
    young_pa: f64,
    poisson: f64,
    thickness_m: f64,
    loss_factor: f64,
    max_tl_db: Option<f64>,
}

impl ElasticSlab {
    /// Validates and constructs an [`ElasticSlab`].
    ///
    /// Pass `max_tl_db = Some(DEFAULT_MAX_TL_DB)` for the production flanking-capped model
    /// (`60 dB` default), or `None` to inspect the uncapped single-leaf curve (and run the `SA-3`
    /// uncapped control arm).
    ///
    /// # Errors
    /// Refuses with a named [`AcousticMaterialError`] when `young_pa` or `poisson` is `None`
    /// (never guessing missing elastic constants) or when any parameter lies outside its finite
    /// physical domain (`density_kg_m3` in `[1e-3, 1e6]`, `young_pa` in `[1, 1e14]`, `poisson` in
    /// `[MIN_SLAB_POISSON, MAX_SLAB_POISSON]`, `thickness_m` in `[1e-6, 1e3]`, `loss_factor` in
    /// `[1e-9, 1]`, `max_tl_db` in `[1e-6, 200]`).
    pub fn try_new(
        density_kg_m3: f64,
        young_pa: Option<f64>,
        poisson: Option<f64>,
        thickness_m: f64,
        loss_factor: f64,
        max_tl_db: Option<f64>,
    ) -> Result<Self, AcousticMaterialError> {
        if !(density_kg_m3.is_finite()
            && (MIN_SLAB_DENSITY_KG_M3..=MAX_SLAB_DENSITY_KG_M3).contains(&density_kg_m3))
        {
            return Err(AcousticMaterialError::InvalidDensity { density_kg_m3 });
        }
        let Some(e) = young_pa else {
            return Err(AcousticMaterialError::MissingYoungModulus);
        };
        if !(e.is_finite() && (MIN_YOUNG_PA..=MAX_YOUNG_PA).contains(&e)) {
            return Err(AcousticMaterialError::InvalidYoungModulus { young_pa: e });
        }
        let Some(nu) = poisson else {
            return Err(AcousticMaterialError::MissingPoissonRatio);
        };
        if !(nu.is_finite() && (MIN_SLAB_POISSON..=MAX_SLAB_POISSON).contains(&nu)) {
            return Err(AcousticMaterialError::InvalidPoissonRatio { poisson: nu });
        }
        if !(thickness_m.is_finite() && (MIN_THICKNESS_M..=MAX_THICKNESS_M).contains(&thickness_m)) {
            return Err(AcousticMaterialError::InvalidThickness { thickness_m });
        }
        if !(loss_factor.is_finite() && (MIN_LOSS_FACTOR..=MAX_LOSS_FACTOR).contains(&loss_factor)) {
            return Err(AcousticMaterialError::InvalidLossFactor { loss_factor });
        }
        if let Some(cap) = max_tl_db
            && !(cap.is_finite() && (MIN_MAX_TL_DB..=MAX_TL_LIMIT_DB).contains(&cap))
        {
            return Err(AcousticMaterialError::InvalidMaxTl { max_tl_db: cap });
        }
        Ok(Self { density_kg_m3, young_pa: e, poisson: nu, thickness_m, loss_factor, max_tl_db })
    }

    /// Returns a copy of this slab with `max_tl_db` cleared (`None` removes the flanking cap).
    #[must_use]
    pub const fn without_max_tl(self) -> Self {
        Self { max_tl_db: None, ..self }
    }

    /// Mass density `rho`, `kg/m³`.
    #[must_use]
    pub const fn density_kg_m3(&self) -> f64 {
        self.density_kg_m3
    }

    /// Young's modulus `E`, `Pa`.
    #[must_use]
    pub const fn young_pa(&self) -> f64 {
        self.young_pa
    }

    /// Poisson's ratio `nu`, dimensionless.
    #[must_use]
    pub const fn poisson(&self) -> f64 {
        self.poisson
    }

    /// Slab thickness `h`, `m`.
    #[must_use]
    pub const fn thickness_m(&self) -> f64 {
        self.thickness_m
    }

    /// Internal structural damping loss factor `eta`, dimensionless.
    #[must_use]
    pub const fn loss_factor(&self) -> f64 {
        self.loss_factor
    }

    /// Flanking transmission-loss ceiling, `dB`, or `None` if uncapped.
    #[must_use]
    pub const fn max_tl_db(&self) -> Option<f64> {
        self.max_tl_db
    }

    /// Surface mass density (areal mass) `m'' = rho * h`, `kg/m²`.
    #[must_use]
    pub fn areal_mass_kg_m2(&self) -> f64 {
        self.density_kg_m3 * self.thickness_m
    }

    /// Isotropic plate bending stiffness per unit width `B = E h³ / (12 (1 - nu²))`, `N·m`.
    #[must_use]
    pub fn bending_stiffness_nm(&self) -> f64 {
        let h3 = self.thickness_m * self.thickness_m * self.thickness_m;
        (self.young_pa * h3) / (12.0 * (1.0 - self.poisson * self.poisson))
    }

    /// Critical (coincidence) frequency `f_c = (c_0² / (2 * pi)) * sqrt(m'' / B)` in a medium of
    /// sound speed `sound_speed_m_s` (`m/s`), in hertz (`Hz`).
    ///
    /// # Errors
    /// Returns [`AcousticMaterialError::InvalidMedium`] if `sound_speed_m_s` lies outside
    /// `[MIN_SOUND_SPEED_M_S, MAX_SOUND_SPEED_M_S]`.
    pub fn coincidence_frequency_in_hz(&self, sound_speed_m_s: f64) -> Result<f64, AcousticMaterialError> {
        let _ = validate_medium(AIR_DENSITY_KG_M3, sound_speed_m_s)?;
        Ok(self.coincidence_unchecked(sound_speed_m_s))
    }

    /// Critical (coincidence) frequency `f_c = (c_0² / (2 * pi)) * sqrt(m'' / B)` in standard
    /// `20 °C` air ([`SOUND_SPEED_M_S`] = `343.2 m/s`), hertz (`Hz`).
    #[must_use]
    pub fn coincidence_frequency_hz(&self) -> f64 {
        self.coincidence_unchecked(SOUND_SPEED_M_S)
    }

    #[inline]
    fn coincidence_unchecked(&self, sound_speed_m_s: f64) -> f64 {
        let m = self.areal_mass_kg_m2();
        let b = self.bending_stiffness_nm();
        ((sound_speed_m_s * sound_speed_m_s) / (2.0 * PI)) * (m / b).sqrt()
    }

    /// Bulk 3-D longitudinal wave speed
    /// `c_L = sqrt(E (1 - nu) / (rho (1 + nu) (1 - 2 nu)))`, `m/s`
    /// (`docs/research/audio/audio_materials.py` `cL`).
    #[must_use]
    pub fn longitudinal_wave_speed_m_s(&self) -> f64 {
        let num = self.young_pa * (1.0 - self.poisson);
        let den = self.density_kg_m3 * (1.0 + self.poisson) * (1.0 - 2.0 * self.poisson);
        (num / den).sqrt()
    }

    /// Characteristic bulk longitudinal impedance `Z = rho * c_L`, `Pa·s/m` (rayls).
    #[must_use]
    pub fn longitudinal_impedance_rayl(&self) -> f64 {
        self.density_kg_m3 * self.longitudinal_wave_speed_m_s()
    }

    /// Normal-incidence half-space impedance power transmission / absorption fraction
    /// `4 Z_0 Z / (Z_0 + Z)^2` against standard air (`docs/research/audio/audio_materials.py` C3),
    /// evaluated via the smaller impedance ratio `r <= 1` so `(1 + r)^2` never overflows.
    ///
    /// Diagnostic control only: ignores finite plate thickness (missing `28 dB` on `200 mm`
    /// concrete at `500 Hz`) and ignores surface porosity/roughness (`54–330×` below measured room
    /// absorption).
    #[must_use]
    pub fn half_space_normal_transmission(&self) -> f64 {
        let z = self.longitudinal_impedance_rayl();
        let r = if z >= AIR_IMPEDANCE_RAYL { AIR_IMPEDANCE_RAYL / z } else { z / AIR_IMPEDANCE_RAYL };
        let one_plus_r = 1.0 + r;
        (4.0 * r) / (one_plus_r * one_plus_r)
    }

    /// Half-space impedance-mismatch loss `-10 * lg[4 Z_0 Z / (Z_0 + Z)^2]`, `dB`
    /// (`docs/research/audio/audio_materials.py` C1 failing control arm).
    #[must_use]
    pub fn half_space_impedance_tl_db(&self) -> f64 {
        -10.0 * portable_log10(self.half_space_normal_transmission())
    }

    /// Uncapped single-leaf transmission loss `TL(f)` (`dB`) in a medium `(air_density_kg_m3,
    /// sound_speed_m_s)`:
    ///
    /// 1. **Mass-controlled region (`f <= f_c / 2`):** exact limp-leaf mass law
    ///    `TL_0(f) = 10 * lg[1 + (pi * f * m'' / Z_0)^2]`;
    /// 2. **Coincidence & bending-stiffness region (`f >= f_c`, Sharp 1978):**
    ///    `TL_B(f) = min(TL_0(f), max(0, TL_0(f) + 10 * lg(2 * eta * f / (pi * f_c))))`, dipping
    ///    at `f_c` by `10 * lg(2 * eta / pi)` and rising at `9 dB/octave` (`30 * lg(f / f_c)`) as
    ///    set by `loss_factor` `eta`;
    /// 3. **Sharp transition octave (`f_c / 2 < f < f_c`):** log-frequency linear interpolation
    ///    between `(f_c / 2, TL_0(f_c / 2))` and `(f_c, TL_B(f_c))`.
    ///
    /// # Errors
    /// Returns [`AcousticMaterialError::InvalidFrequency`] if `frequency_hz` lies outside
    /// `[MIN_FREQUENCY_HZ, MAX_FREQUENCY_HZ]`, or [`AcousticMaterialError::InvalidMedium`] if the
    /// medium constants are out of range.
    pub fn uncapped_transmission_loss_in_db(
        &self,
        frequency_hz: f64,
        air_density_kg_m3: f64,
        sound_speed_m_s: f64,
    ) -> Result<f64, AcousticMaterialError> {
        validate_frequency(frequency_hz)?;
        let z0 = validate_medium(air_density_kg_m3, sound_speed_m_s)?;
        Ok(self.uncapped_tl_unchecked(frequency_hz, z0, sound_speed_m_s))
    }

    /// Uncapped single-leaf transmission loss `TL(f)` (`dB`) in standard `20 °C` air.
    ///
    /// # Errors
    /// Returns [`AcousticMaterialError::InvalidFrequency`] if `frequency_hz` lies outside
    /// `[MIN_FREQUENCY_HZ, MAX_FREQUENCY_HZ]`.
    pub fn uncapped_transmission_loss_db(&self, frequency_hz: f64) -> Result<f64, AcousticMaterialError> {
        self.uncapped_transmission_loss_in_db(frequency_hz, AIR_DENSITY_KG_M3, SOUND_SPEED_M_S)
    }

    #[inline]
    fn uncapped_tl_unchecked(&self, frequency_hz: f64, z0: f64, sound_speed_m_s: f64) -> f64 {
        let m = self.areal_mass_kg_m2();
        let fc = self.coincidence_unchecked(sound_speed_m_s);
        let half_fc = 0.5 * fc;
        if frequency_hz <= half_fc {
            limp_mass_law_unchecked(m, frequency_hz, z0)
        } else if frequency_hz >= fc {
            let tl0 = limp_mass_law_unchecked(m, frequency_hz, z0);
            let dip = 10.0 * portable_log10((2.0 * self.loss_factor * frequency_hz) / (PI * fc));
            let raw = tl0 + dip;
            let clamped_zero = if raw > 0.0 { raw } else { 0.0 };
            if clamped_zero < tl0 { clamped_zero } else { tl0 }
        } else {
            let tl1 = limp_mass_law_unchecked(m, half_fc, z0);
            let tl0_fc = limp_mass_law_unchecked(m, fc, z0);
            let dip_fc = 10.0 * portable_log10((2.0 * self.loss_factor) / PI);
            let raw_fc = tl0_fc + dip_fc;
            let pos_fc = if raw_fc > 0.0 { raw_fc } else { 0.0 };
            let tl2 = if pos_fc < tl0_fc { pos_fc } else { tl0_fc };
            let u = total_portable_ln(frequency_hz / half_fc) / LN_2;
            (1.0 - u) * tl1 + u * tl2
        }
    }

    /// Flanking-capped single-leaf transmission loss `min(uncapped_TL(f), max_tl)` (`dB`) in
    /// standard `20 °C` air (`docs/research/audio.md` §2.2).
    ///
    /// # Errors
    /// Returns [`AcousticMaterialError::InvalidFrequency`] if `frequency_hz` lies outside
    /// `[MIN_FREQUENCY_HZ, MAX_FREQUENCY_HZ]`.
    pub fn transmission_loss_db(&self, frequency_hz: f64) -> Result<f64, AcousticMaterialError> {
        let uncapped = self.uncapped_transmission_loss_db(frequency_hz)?;
        Ok(match self.max_tl_db {
            Some(cap) if uncapped > cap => cap,
            _ => uncapped,
        })
    }

    /// Flanking-capped transmission loss (`dB`) across all 8 [`EAR_BAND_CENTRES_HZ`]
    /// (`63 Hz … 8 kHz`) in standard `20 °C` air.
    #[must_use]
    pub fn band_transmission_loss_db(&self) -> [f64; EAR_BANDS] {
        let mut out = [0.0; EAR_BANDS];
        for (slot, &f) in out.iter_mut().zip(EAR_BAND_CENTRES_HZ.iter()) {
            let uncapped = self.uncapped_tl_unchecked(f, AIR_IMPEDANCE_RAYL, SOUND_SPEED_M_S);
            *slot = match self.max_tl_db {
                Some(cap) if uncapped > cap => cap,
                _ => uncapped,
            };
        }
        out
    }

    /// Uncapped transmission loss (`dB`) across all 8 [`EAR_BAND_CENTRES_HZ`] (`63 Hz … 8 kHz`) in
    /// standard `20 °C` air (`SA-3` uncapped control helper).
    #[must_use]
    pub fn uncapped_band_transmission_loss_db(&self) -> [f64; EAR_BANDS] {
        let mut out = [0.0; EAR_BANDS];
        for (slot, &f) in out.iter_mut().zip(EAR_BAND_CENTRES_HZ.iter()) {
            *slot = self.uncapped_tl_unchecked(f, AIR_IMPEDANCE_RAYL, SOUND_SPEED_M_S);
        }
        out
    }

    /// Linear per-band amplitude transmission gains `10^(-TL_b / 20)` across [`EAR_BAND_CENTRES_HZ`]
    /// for direct feeding into `cav_audio::SourceParams::band_gains`.
    #[must_use]
    pub fn band_transmission_amplitude_gains(&self) -> [f64; EAR_BANDS] {
        self.band_transmission_loss_db().map(db_to_amplitude_gain)
    }
}

/// Ratio of specific heats `gamma = c_p / c_v` for dry diatomic air (`1.4`).
pub const GAMMA_DRY_AIR: f64 = 1.4;

/// Standard dry-air atmospheric pressure `p_0`, pascals (`101 325.0 Pa`).
pub const STANDARD_PRESSURE_PA: f64 = 101_325.0;

/// Standard reference air temperature `T_0`, kelvins (`293.15 K` = `20.0 °C`).
pub const STANDARD_TEMPERATURE_K: f64 = 293.15;

/// SI 2019 exact universal gas constant `R`, `J / (mol · K)`.
pub const UNIVERSAL_GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_618_153_24;

/// Effective molar mass `M` of dry air (`kg / mol`) consistent with
/// `p_0 = rho_0 * (R / M) * T_0` at standard conditions (`101 325 Pa`, `1.204 kg/m³`, `293.15 K`).
pub const DRY_AIR_MOLAR_MASS_KG_MOL: f64 =
    (UNIVERSAL_GAS_CONSTANT_J_MOL_K * STANDARD_TEMPERATURE_K * AIR_DENSITY_KG_M3) / STANDARD_PRESSURE_PA;

/// Number of physical infrasound octave bands (`0.125 Hz … 32 Hz`, `docs/research/audio.md` §4.1).
pub const INFRA_BANDS: usize = 9;

/// Nominal centre frequencies of the 9 physical infrasound octave bands, hertz.
pub const INFRA_BAND_CENTRES_HZ: [f64; INFRA_BANDS] = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];

/// Upper cutoff frequency of the physical infrasound band (`50.0 Hz`, `docs/research/audio.md` §4.3).
pub const PHYSICAL_COUPLING_CUTOFF_HZ: f64 = 50.0;

/// Near-field distance clamp for acoustic coupling point-source evaluation, metres (`0.25 m`).
pub const MIN_COUPLING_DISTANCE_M: f64 = 0.25;

/// Hard upper bound on leaf cells in one [`AcousticMassOctree`] sidecar (`docs/slices/S2.md` §3.1).
pub const MAX_SIDECAR_LEAVES: usize = 262_144;

/// Four-pi constant `4 * pi`.
const FOUR_PI: f64 = 4.0 * PI;

/// Two-pi constant `2 * pi`.
const TWO_PI: f64 = 2.0 * PI;

/// 6-point Gauss–Legendre nodes and weights on `[-1, 1]` for cancellation-free potential
/// differences across small arm separations.
const GL6: [(f64, f64); 6] = [
    (-0.932_469_514_203_152, 0.171_324_492_379_170_36),
    (-0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (-0.238_619_186_083_196_9, 0.467_913_934_572_691_04),
    (0.238_619_186_083_196_9, 0.467_913_934_572_691_04),
    (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (0.932_469_514_203_152, 0.171_324_492_379_170_36),
];

/// Sound-speed thermodynamic relation (`SA-15b`, `docs/research/audio.md` §4.3a).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SoundSpeedLaw {
    /// Physical adiabatic sound speed `c = sqrt(gamma * R * T / M) = sqrt(gamma * p_0 / rho_0)`.
    #[default]
    Adiabatic,
    /// Paired failing control (`SA-15` control 1): Newton's isothermal sound speed
    /// `c_iso = sqrt(p_0 / rho_0) = c_ad / sqrt(gamma)`, yielding `delta_rho` off by `gamma = 1.4`
    /// (`+40 %`).
    IsothermalControl,
}

/// Acoustic pressure normalisation convention (`SA-15b`, `docs/research/audio.md` §4.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PressureNorm {
    /// Physical RMS pressure `p_rms = sqrt(rho_0 * c * W / (4 * pi * r^2))`.
    #[default]
    Rms,
    /// Paired failing control (`SA-15` control 2): treats peak pressure `sqrt(2) * p_rms` as RMS,
    /// yielding `2x` acoustic intensity and sphere-integrated power `2 * W`.
    PeakAsRmsControl,
}

/// Gradient evaluation mode for monopole diagnostics (`SA-15c` control 3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GradientLaw {
    /// Exact shell-theorem gradient including the local density term:
    /// `T_rr = 2 * G * M(<d) / d^3 - 4 * pi * G * delta_rho(d)`, `T_tt = -G * M(<d) / d^3`.
    #[default]
    ShellWithLocalDensity,
    /// Paired failing control (`SA-15` control 3): omits the receiver's local density term
    /// `-4 * pi * G * delta_rho(d)` from `T_rr`, returning `2 * G * M(<d) / d^3` alone.
    OmitLocalDensityControl,
}

/// Tensor component classification for `SA-15c` gradient reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradientComponent {
    /// Radial along the source-to-receiver axis (`T_rr = 2 * G * M / d^3 - 4 * pi * G * rho(d)`).
    RadialTrr,
    /// Transverse perpendicular to the source-to-receiver axis (`T_tt = -G * M / d^3`).
    TransverseTtt,
}

/// Adiabatic sound speed `c = sqrt(gamma * R * T / M)` in `m/s` for an ideal gas.
///
/// # Errors
/// Returns [`AcousticMaterialError::InvalidMedium`] if any input is non-finite or non-positive.
pub fn adiabatic_sound_speed_from_gas(
    gamma: f64,
    gas_constant_j_mol_k: f64,
    temperature_k: f64,
    molar_mass_kg_mol: f64,
) -> Result<f64, AcousticMaterialError> {
    if !(gamma.is_finite()
        && gamma > 0.0
        && gas_constant_j_mol_k.is_finite()
        && gas_constant_j_mol_k > 0.0
        && temperature_k.is_finite()
        && temperature_k > 0.0
        && molar_mass_kg_mol.is_finite()
        && molar_mass_kg_mol > 0.0)
    {
        return Err(AcousticMaterialError::InvalidMedium {
            air_density_kg_m3: molar_mass_kg_mol,
            sound_speed_m_s: temperature_k,
        });
    }
    Ok(((gamma * gas_constant_j_mol_k * temperature_k) / molar_mass_kg_mol).sqrt())
}

/// Adiabatic sound speed `c = sqrt(gamma * p_0 / rho_0)` in `m/s`.
///
/// # Errors
/// Returns [`AcousticMaterialError::InvalidMedium`] if `gamma`, `pressure_pa`, or `density_kg_m3`
/// is non-finite or non-positive.
pub fn adiabatic_sound_speed_from_state(
    gamma: f64,
    pressure_pa: f64,
    density_kg_m3: f64,
) -> Result<f64, AcousticMaterialError> {
    if !(gamma.is_finite()
        && gamma > 0.0
        && pressure_pa.is_finite()
        && pressure_pa > 0.0
        && density_kg_m3.is_finite()
        && density_kg_m3 > 0.0)
    {
        return Err(AcousticMaterialError::InvalidMedium {
            air_density_kg_m3: density_kg_m3,
            sound_speed_m_s: pressure_pa,
        });
    }
    Ok(((gamma * pressure_pa) / density_kg_m3).sqrt())
}

/// Newton's isothermal sound speed `c_iso = sqrt(p_0 / rho_0)` in `m/s` (`SA-15` failing control 1).
///
/// # Errors
/// Returns [`AcousticMaterialError::InvalidMedium`] if `pressure_pa` or `density_kg_m3` is
/// non-finite or non-positive.
pub fn isothermal_sound_speed_from_state(
    pressure_pa: f64,
    density_kg_m3: f64,
) -> Result<f64, AcousticMaterialError> {
    adiabatic_sound_speed_from_state(1.0, pressure_pa, density_kg_m3)
}

/// Ideal-gas isentropic density `rho(p_0 + delta_p) = rho_0 * ((p_0 + delta_p) / p_0)^(1 / gamma)`,
/// `kg/m³`, evaluated with portable bit-exact [`crate::portable::ln`] and [`crate::portable::exp`].
#[must_use]
pub fn isentropic_density_kg_m3(rho0_kg_m3: f64, p0_pa: f64, gamma: f64, delta_p_pa: f64) -> f64 {
    if !(rho0_kg_m3.is_finite()
        && rho0_kg_m3 > 0.0
        && p0_pa.is_finite()
        && p0_pa > 0.0
        && gamma.is_finite()
        && gamma > 0.0
        && delta_p_pa.is_finite())
    {
        return f64::NAN;
    }
    let ratio = (p0_pa + delta_p_pa) / p0_pa;
    if !(ratio > 0.0 && ratio.is_finite()) {
        return f64::NAN;
    }
    let exponent = total_portable_ln(ratio) / gamma;
    if !exponent.is_finite() {
        return f64::NAN;
    }
    if exponent <= -700.0 {
        0.0
    } else if exponent >= 700.0 {
        f64::INFINITY
    } else {
        rho0_kg_m3 * portable::exp(exponent)
    }
}

/// Signed acoustic density perturbation `delta_rho = p / c^2`, `kg/m³`.
#[inline]
#[must_use]
pub fn acoustic_density_perturbation(pressure_pa: f64, sound_speed_m_s: f64) -> f64 {
    pressure_pa / (sound_speed_m_s * sound_speed_m_s)
}

/// Homogeneous atmospheric thermodynamic state for acoustic physical coupling
/// (`docs/research/audio.md` §§4.3, 4.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticMediumState {
    /// Specific-heat ratio `gamma = c_p / c_v` (`1.4` for dry air).
    pub gamma: f64,
    /// Ambient atmospheric pressure `p_0`, pascals (`101 325.0 Pa`).
    pub pressure_pa: f64,
    /// Ambient air density `rho_0`, `kg/m³` (`1.204 kg/m³`).
    pub density_kg_m3: f64,
    /// Ambient absolute temperature `T_0`, kelvins (`293.15 K`).
    pub temperature_k: f64,
    /// Thermodynamic sound speed `c`, `m/s` (`sqrt(gamma * p_0 / rho_0) = 343.2496 m/s` at 20 °C).
    pub sound_speed_m_s: f64,
    /// Sound-speed law selector (production [`SoundSpeedLaw::Adiabatic`] or control).
    pub law: SoundSpeedLaw,
}

impl Default for AcousticMediumState {
    fn default() -> Self {
        Self::standard_20c()
    }
}

impl AcousticMediumState {
    /// Standard dry air at `20 °C` (`293.15 K`), `101 325 Pa`, `1.204 kg/m³`, `gamma = 1.4`
    /// (`c_ad = sqrt(gamma * R * T / M) = sqrt(gamma * p_0 / rho_0) ≈ 343.25 m/s`).
    #[must_use]
    pub fn standard_20c() -> Self {
        let c = ((GAMMA_DRY_AIR * STANDARD_PRESSURE_PA) / AIR_DENSITY_KG_M3).sqrt();
        Self {
            gamma: GAMMA_DRY_AIR,
            pressure_pa: STANDARD_PRESSURE_PA,
            density_kg_m3: AIR_DENSITY_KG_M3,
            temperature_k: STANDARD_TEMPERATURE_K,
            sound_speed_m_s: c,
            law: SoundSpeedLaw::Adiabatic,
        }
    }

    /// Constructs a medium from gas parameters `(gamma, gas_constant, temperature_k, molar_mass_kg_mol)`
    /// and ambient pressure `pressure_pa`.
    ///
    /// # Errors
    /// Returns [`AcousticMaterialError::InvalidMedium`] if any input is non-finite or non-positive.
    pub fn from_gas(
        gamma: f64,
        gas_constant_j_mol_k: f64,
        temperature_k: f64,
        molar_mass_kg_mol: f64,
        pressure_pa: f64,
    ) -> Result<Self, AcousticMaterialError> {
        let c =
            adiabatic_sound_speed_from_gas(gamma, gas_constant_j_mol_k, temperature_k, molar_mass_kg_mol)?;
        if !(pressure_pa.is_finite() && pressure_pa > 0.0) {
            return Err(AcousticMaterialError::InvalidMedium {
                air_density_kg_m3: 0.0,
                sound_speed_m_s: pressure_pa,
            });
        }
        let density_kg_m3 = (pressure_pa * molar_mass_kg_mol) / (gas_constant_j_mol_k * temperature_k);
        Ok(Self {
            gamma,
            pressure_pa,
            density_kg_m3,
            temperature_k,
            sound_speed_m_s: c,
            law: SoundSpeedLaw::Adiabatic,
        })
    }

    /// Returns a copy using `law` (`SoundSpeedLaw::IsothermalControl` sets `c = sqrt(p_0 / rho_0)`).
    #[must_use]
    pub fn with_sound_speed_law(mut self, law: SoundSpeedLaw) -> Self {
        self.law = law;
        self.sound_speed_m_s = match law {
            SoundSpeedLaw::Adiabatic => ((self.gamma * self.pressure_pa) / self.density_kg_m3).sqrt(),
            SoundSpeedLaw::IsothermalControl => (self.pressure_pa / self.density_kg_m3).sqrt(),
        };
        self
    }

    /// Signed acoustic density perturbation `delta_rho = p / c^2`, `kg/m³`.
    #[inline]
    #[must_use]
    pub fn delta_rho(&self, pressure_pa: f64) -> f64 {
        acoustic_density_perturbation(pressure_pa, self.sound_speed_m_s)
    }

    /// Acoustic characteristic impedance `Z_0 = rho_0 * c`, `Pa·s/m` (rayls).
    #[inline]
    #[must_use]
    pub fn impedance_rayl(&self) -> f64 {
        self.density_kg_m3 * self.sound_speed_m_s
    }
}

/// Gravity-gradient tensor readout of a monopole's `delta_rho` field at distance `d` and instant `t`
/// (`SA-15c`, `docs/research/audio.md` §4.3a).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonopoleGradient {
    /// Enclosed shell mass `M(<d, t) = (4 * pi / c^2) * integral_0^d p(r, t) r^2 dr`, kg (signed).
    pub shell_mass_kg: f64,
    /// Local signed density perturbation at receiver `delta_rho(d, t) = p(d, t) / c^2`, `kg/m³`.
    pub delta_rho_kg_m3: f64,
    /// Local receiver density gradient term `-4 * pi * G * delta_rho(d, t)`, `s^-2`.
    pub local_density_term_s2: f64,
    /// Radial component `T_rr = 2 * G * M(<d, t) / d^3 - 4 * pi * G * delta_rho(d, t)`, `s^-2`.
    pub t_rr_s2: f64,
    /// Transverse component `T_tt = -G * M(<d, t) / d^3`, `s^-2`.
    pub t_tt_s2: f64,
    /// Paired failing control (`SA-15` control 3): `2 * G * M(<d, t) / d^3` omitting `-4 * pi * G * delta_rho`.
    pub t_rr_without_local_density_s2: f64,
}

impl MonopoleGradient {
    /// Returns the selected tensor component (`RadialTrr` or `TransverseTtt`) under `law`, `s^-2`.
    #[must_use]
    pub const fn component_s2(&self, component: GradientComponent, law: GradientLaw) -> f64 {
        match (component, law) {
            (GradientComponent::RadialTrr, GradientLaw::ShellWithLocalDensity) => self.t_rr_s2,
            (GradientComponent::RadialTrr, GradientLaw::OmitLocalDensityControl) => {
                self.t_rr_without_local_density_s2
            }
            (GradientComponent::TransverseTtt, _) => self.t_tt_s2,
        }
    }

    /// Poisson trace residual `(T_rr + 2 * T_tt) + 4 * pi * G * delta_rho` (`s^-2`, `0` in exact arithmetic).
    #[must_use]
    pub fn trace_residual_s2(&self, big_g: f64) -> f64 {
        (self.t_rr_s2 + 2.0 * self.t_tt_s2) + FOUR_PI * big_g * self.delta_rho_kg_m3
    }
}

/// Outgoing spherical acoustic wave from one physical source power `W` (`watts`) at frequency `f`
/// (`Hz`), driving both pressure/intensity checks (`SA-15b`) and the exact shell-theorem Newtonian
/// noise field (`SA-15c`, `docs/research/audio.md` §§4.3, 4.4, 5.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonopoleWave {
    /// World-frame source position `(x east, y north, z up)`, metres.
    pub position: Vec3,
    /// Radiated acoustic power `W` in this band, watts (`>= 0`).
    pub power_watts: f64,
    /// Acoustic frequency `f`, hertz (`> 0`).
    pub frequency_hz: f64,
    /// Initial phase at `t = 0`, whole turns (`1` turn = `2 * pi` rad).
    pub phase_turns: f64,
    /// Whether the source rests on a rigid ground plane (`+6 dB` pressure doubling).
    pub ground_plane: bool,
    /// Thermodynamic medium (`gamma`, `p_0`, `rho_0`, `c`).
    pub medium: AcousticMediumState,
    /// Pressure normalisation (`PressureNorm::Rms` in production).
    pub pressure_norm: PressureNorm,
    /// Near-field distance clamp for pressure evaluation, metres (`>= 0.25 m`).
    pub min_distance_m: f64,
}

impl MonopoleWave {
    /// Constructs a free-field or ground-plane [`MonopoleWave`] in standard `20 °C` dry air.
    #[must_use]
    pub fn new(position: Vec3, power_watts: f64, frequency_hz: f64) -> Self {
        Self {
            position,
            power_watts,
            frequency_hz,
            phase_turns: 0.0,
            ground_plane: false,
            medium: AcousticMediumState::standard_20c(),
            pressure_norm: PressureNorm::Rms,
            min_distance_m: MIN_COUPLING_DISTANCE_M,
        }
    }

    /// Returns a copy configured with `medium`, `pressure_norm`, `ground_plane`, and `phase_turns`.
    #[must_use]
    pub const fn with_options(
        mut self,
        medium: AcousticMediumState,
        pressure_norm: PressureNorm,
        ground_plane: bool,
        phase_turns: f64,
    ) -> Self {
        self.medium = medium;
        self.pressure_norm = pressure_norm;
        self.ground_plane = ground_plane;
        self.phase_turns = phase_turns;
        self
    }

    /// Omnidirectional RMS acoustic pressure at `distance_m` metres (`clamped >= min_distance_m`), pascals.
    #[must_use]
    pub fn rms_pressure_pa(&self, distance_m: f64) -> f64 {
        if !(self.power_watts > 0.0 && self.power_watts.is_finite()) {
            return 0.0;
        }
        let r = if distance_m > self.min_distance_m { distance_m } else { self.min_distance_m };
        let z0 = self.medium.impedance_rayl();
        let p_free = ((z0 * self.power_watts) / (FOUR_PI * r * r)).sqrt();
        let p_law = if self.ground_plane { 2.0 * p_free } else { p_free };
        match self.pressure_norm {
            PressureNorm::Rms => p_law,
            PressureNorm::PeakAsRmsControl => SQRT_2 * p_law,
        }
    }

    /// Acoustic intensity `I = p_rms^2 / (rho_0 * c)` in `W/m²` at `distance_m` metres.
    #[must_use]
    pub fn intensity_w_m2(&self, distance_m: f64) -> f64 {
        let p = self.rms_pressure_pa(distance_m);
        (p * p) / self.medium.impedance_rayl()
    }

    /// Peak spherical wave amplitude coefficient `A` (`Pa·m`), where `p(r, t) = (A / r) cos(wt - kr + phi)`.
    #[must_use]
    pub fn peak_amplitude_pa_m(&self) -> f64 {
        if !(self.power_watts > 0.0 && self.power_watts.is_finite()) {
            return 0.0;
        }
        let z0 = self.medium.impedance_rayl();
        let a_free = ((z0 * self.power_watts) / TWO_PI).sqrt();
        let a_law = if self.ground_plane { 2.0 * a_free } else { a_free };
        match self.pressure_norm {
            PressureNorm::Rms => a_law,
            PressureNorm::PeakAsRmsControl => SQRT_2 * a_law,
        }
    }

    /// Angular wavenumber `k = 2 * pi * f / c`, `rad/m`.
    #[inline]
    #[must_use]
    pub fn wavenumber_rad_m(&self) -> f64 {
        (TWO_PI * self.frequency_hz) / self.medium.sound_speed_m_s
    }

    /// Instantaneous acoustic pressure `p(d, t) = (A / r) cos(2*pi*(f*t + phi_0 - r*f/c))`, pascals.
    #[must_use]
    pub fn pressure_pa_at_distance(&self, distance_m: f64, time: Time) -> f64 {
        let a = self.peak_amplitude_pa_m();
        if a == 0.0 {
            return 0.0;
        }
        let r = if distance_m > self.min_distance_m { distance_m } else { self.min_distance_m };
        let phase = turns(self.frequency_hz, time) + self.phase_turns
            - (r * self.frequency_hz) / self.medium.sound_speed_m_s;
        (a / r) * cos_turns(phase)
    }

    /// Signed instantaneous acoustic density perturbation `delta_rho(d, t) = p(d, t) / c^2`, `kg/m³`.
    #[must_use]
    pub fn delta_rho_at_distance(&self, distance_m: f64, time: Time) -> f64 {
        self.medium.delta_rho(self.pressure_pa_at_distance(distance_m, time))
    }

    /// Signed instantaneous acoustic density perturbation at world-space `point`, `kg/m³`.
    #[must_use]
    pub fn delta_rho_at(&self, point: Vec3, time: Time) -> f64 {
        let d = (point - self.position).length();
        self.delta_rho_at_distance(d, time)
    }

    /// Exact shell-theorem mass `M(<d, t) = (4 * pi / c^2) * integral_0^d p(r, t) r^2 dr`, kg (signed).
    ///
    /// Uses a 5-term Taylor series for `|k * d| < 0.1` so there is zero cancellation down to `d = 0`.
    #[must_use]
    pub fn shell_mass_kg(&self, distance_m: f64, time: Time) -> f64 {
        let a = self.peak_amplitude_pa_m();
        if a == 0.0 || !(distance_m > 0.0 && distance_m.is_finite()) || !self.frequency_hz.is_finite() {
            return 0.0;
        }
        let c = self.medium.sound_speed_m_s;
        let f0 = (FOUR_PI * a) / (c * c);
        let theta_turns = turns(self.frequency_hz, time) + self.phase_turns;
        let (sin_th, cos_th) = sin_cos_turns(theta_turns);
        let k = self.wavenumber_rad_m();
        let x = k * distance_m;
        let (ic, is) = if x.abs() < 0.1 {
            let d2 = distance_m * distance_m;
            let x2 = x * x;
            let x4 = x2 * x2;
            let x6 = x4 * x2;
            let x8 = x4 * x4;
            let ic = d2 * (0.5 - x2 / 8.0 + x4 / 144.0 - x6 / 5_760.0 + x8 / 403_200.0);
            let is = d2 * x * (1.0 / 3.0 - x2 / 30.0 + x4 / 840.0 - x6 / 45_360.0 + x8 / 3_991_680.0);
            (ic, is)
        } else {
            let kr_turns = (distance_m * self.frequency_hz) / c;
            let (sin_kr, cos_kr) = sin_cos_turns(kr_turns);
            let (sin_half, _) = sin_cos_turns(0.5 * kr_turns);
            let k2 = k * k;
            let ic = (distance_m * sin_kr) / k - (2.0 * sin_half * sin_half) / k2;
            let is = -(distance_m * cos_kr) / k + sin_kr / k2;
            (ic, is)
        };
        f0 * (cos_th * ic + sin_th * is)
    }

    /// Radial gravitational acceleration `g_r(d, t) = -G * M(<d, t) / d^2` (`m/s²`, inward negative
    /// toward source when `M > 0`).
    #[must_use]
    pub fn radial_acceleration_m_s2(&self, big_g: f64, distance_m: f64, time: Time) -> f64 {
        if distance_m <= 0.0 {
            return 0.0;
        }
        let m = self.shell_mass_kg(distance_m, time);
        -(big_g * m) / (distance_m * distance_m)
    }

    /// Exact shell-theorem gravity gradient tensor components at distance `d` and instant `t`
    /// (`SA-15c`), including the receiver's local density term `-4 * pi * G * delta_rho(d, t)`.
    #[must_use]
    pub fn gradient_at(&self, big_g: f64, distance_m: f64, time: Time) -> MonopoleGradient {
        if distance_m <= 0.0 {
            return MonopoleGradient {
                shell_mass_kg: 0.0,
                delta_rho_kg_m3: 0.0,
                local_density_term_s2: 0.0,
                t_rr_s2: 0.0,
                t_tt_s2: 0.0,
                t_rr_without_local_density_s2: 0.0,
            };
        }
        let m = self.shell_mass_kg(distance_m, time);
        let d3 = distance_m * distance_m * distance_m;
        let rho = self.delta_rho_at_distance(distance_m, time);
        let t_rr_no_local = (2.0 * big_g * m) / d3;
        let local_term = -FOUR_PI * big_g * rho;
        let t_rr = t_rr_no_local + local_term;
        let t_tt = -(big_g * m) / d3;
        MonopoleGradient {
            shell_mass_kg: m,
            delta_rho_kg_m3: rho,
            local_density_term_s2: local_term,
            t_rr_s2: t_rr,
            t_tt_s2: t_tt,
            t_rr_without_local_density_s2: t_rr_no_local,
        }
    }

    /// Radial potential basis `(jc, js)` at `distance_m > 0`.
    ///
    /// When `omit_const_in_trig` is `true` and `|k * d| >= 0.1`, `js` omits the spatially constant
    /// `+1 / k` offset (`-sin(kr)/(k^2 r)` instead of `1/k - sin(kr)/(k^2 r)`) so potential
    /// differences `V(r_upper) - V(r_lower)` suffer zero cancellation at high `k * r`.
    fn potential_jc_js(&self, distance_m: f64, omit_const_in_trig: bool) -> (f64, f64) {
        let c = self.medium.sound_speed_m_s;
        let k = self.wavenumber_rad_m();
        let x = k * distance_m;
        if x.abs() < 0.1 {
            let x2 = x * x;
            let x4 = x2 * x2;
            let x6 = x4 * x2;
            let x8 = x4 * x4;
            let jc = distance_m * (0.5 - x2 / 24.0 + x4 / 720.0 - x6 / 40_320.0 + x8 / 3_628_800.0);
            let js =
                distance_m * x * (1.0 / 6.0 - x2 / 120.0 + x4 / 5_040.0 - x6 / 362_880.0 + x8 / 39_916_800.0);
            (jc, js)
        } else {
            let kr_turns = (distance_m * self.frequency_hz) / c;
            let (sin_kr, _) = sin_cos_turns(kr_turns);
            let (sin_half, _) = sin_cos_turns(0.5 * kr_turns);
            let k2 = k * k;
            let jc = (2.0 * sin_half * sin_half) / (k2 * distance_m);
            let js_osc = -sin_kr / (k2 * distance_m);
            let js = if omit_const_in_trig { js_osc } else { 1.0 / k + js_osc };
            (jc, js)
        }
    }

    /// Closed-form radial shell-theorem gravitational potential over `G` (`V(d, t) / G`, `kg/m`),
    /// normalised to `V(0, t) = 0` so `d/dd (V / G) = +M(<d, t) / d^2` everywhere.
    #[must_use]
    pub fn potential_over_g(&self, distance_m: f64, time: Time) -> f64 {
        let a = self.peak_amplitude_pa_m();
        if a == 0.0 || !(distance_m > 0.0 && distance_m.is_finite()) || !self.frequency_hz.is_finite() {
            return 0.0;
        }
        let c = self.medium.sound_speed_m_s;
        let f0 = (FOUR_PI * a) / (c * c);
        let theta_turns = turns(self.frequency_hz, time) + self.phase_turns;
        let (sin_th, cos_th) = sin_cos_turns(theta_turns);
        let (jc, js) = self.potential_jc_js(distance_m, false);
        f0 * (cos_th * jc + sin_th * js)
    }

    /// `(V(r_upper, t) - V(r_lower, t)) / G`, `kg/m`, evaluated without catastrophic cancellation
    /// via 6-point Gauss–Legendre integration of `M(<r, t) / r^2` when `|r_upper - r_lower| << r_mid`
    /// and without the constant `1 / k` offset when both endpoints lie in the trigonometric branch.
    #[must_use]
    pub fn potential_difference_over_g(&self, r_lower: f64, r_upper: f64, time: Time) -> f64 {
        let a = self.peak_amplitude_pa_m();
        if a == 0.0 || !r_lower.is_finite() || !r_upper.is_finite() || !self.frequency_hz.is_finite() {
            return 0.0;
        }
        let dr = r_upper - r_lower;
        if dr == 0.0 {
            return 0.0;
        }
        let r_mid = 0.5 * (r_lower + r_upper);
        let k = self.wavenumber_rad_m();
        let abs_dr = if dr < 0.0 { -dr } else { dr };
        if r_lower > 0.0 && r_upper > 0.0 && abs_dr < 0.05 * r_mid && (k * abs_dr).abs() < 0.2 {
            let half = 0.5 * dr;
            let mut sum = 0.0;
            for &(xi, wi) in &GL6 {
                let r = r_mid + half * xi;
                let m = self.shell_mass_kg(r, time);
                sum += wi * (m / (r * r));
            }
            half * sum
        } else {
            let both_trig =
                r_lower > 0.0 && r_upper > 0.0 && (k * r_lower).abs() >= 0.1 && (k * r_upper).abs() >= 0.1;
            let c = self.medium.sound_speed_m_s;
            let f0 = (FOUR_PI * a) / (c * c);
            let theta_turns = turns(self.frequency_hz, time) + self.phase_turns;
            let (sin_th, cos_th) = sin_cos_turns(theta_turns);
            let (jc_u, js_u) =
                if r_upper > 0.0 { self.potential_jc_js(r_upper, both_trig) } else { (0.0, 0.0) };
            let (jc_l, js_l) =
                if r_lower > 0.0 { self.potential_jc_js(r_lower, both_trig) } else { (0.0, 0.0) };
            f0 * (cos_th * (jc_u - jc_l) + sin_th * (js_u - js_l))
        }
    }
}

/// Kinematic closed-form [`Source`] for one or more infrasound [`MonopoleWave`]s whose world
/// position may follow a scene body's exact trajectory (`position(time)`).
pub struct AcousticWaveSource<P: Fn(Time) -> Vec3 + Sync> {
    /// World-frame position of the acoustic source at scene time `t`, metres.
    pub position: P,
    /// Monopole wave parameters (its `position` field is superseded by `(self.position)(time)`).
    pub wave: MonopoleWave,
    /// Active `(from, until)` interval on the scene's clock.
    pub exists: (Time, Time),
    /// Non-smooth times strictly inside `(from, to)`, if any.
    pub breaks: Vec<Time>,
}

impl<P: Fn(Time) -> Vec3 + Sync> Source for AcousticWaveSource<P> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        if !(time >= self.exists.0 && time < self.exists.1) || self.wave.power_watts <= 0.0 {
            return [0.0; 2];
        }
        let offset = (self.position)(time) - tower;
        let across2 = offset.x * offset.x + offset.y * offset.y;
        heights.map(|height| {
            let below = height + lower - offset.z;
            let above = height + upper - offset.z;
            let r_lower = (across2 + below * below).sqrt();
            let r_upper = (across2 + above * above).sqrt();
            self.wave.potential_difference_over_g(r_lower, r_upper, time)
        })
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        let ends = [self.exists.0, self.exists.1];
        out.extend(self.breaks.iter().chain(&ends).copied().filter(|t| *t > from && *t < to));
    }
}

/// Kinematic closed-form [`Source`] summing one or more [`MonopoleWave`] bands sharing a single
/// emitter's world trajectory `position(time)`.
pub struct AcousticWaveBank<P: Fn(Time) -> Vec3 + Sync> {
    /// World-frame position of the acoustic emitter at scene time `t`, metres.
    pub position: P,
    /// Active monopole wave components across infrasound bands.
    pub waves: Vec<MonopoleWave>,
    /// Active `(from, until)` interval on the scene's clock.
    pub exists: (Time, Time),
    /// Non-smooth times strictly inside `(from, to)`, if any.
    pub breaks: Vec<Time>,
}

impl<P: Fn(Time) -> Vec3 + Sync> Source for AcousticWaveBank<P> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        if !(time >= self.exists.0 && time < self.exists.1) || self.waves.is_empty() {
            return [0.0; 2];
        }
        let offset = (self.position)(time) - tower;
        let across2 = offset.x * offset.x + offset.y * offset.y;
        heights.map(|height| {
            let below = height + lower - offset.z;
            let above = height + upper - offset.z;
            let r_lower = (across2 + below * below).sqrt();
            let r_upper = (across2 + above * above).sqrt();
            let mut total = 0.0;
            for wave in &self.waves {
                if wave.power_watts > 0.0 {
                    total += wave.potential_difference_over_g(r_lower, r_upper, time);
                }
            }
            total
        })
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        let ends = [self.exists.0, self.exists.1];
        out.extend(self.breaks.iter().chain(&ends).copied().filter(|t| *t > from && *t < to));
    }
}

/// Signed acoustic density cell (`mass = delta_rho * side^3`) in an [`AcousticMassOctree`] sidecar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticDensityCell {
    /// Cell centre, metres in the world frame.
    pub centre: Vec3,
    /// Cell side length, metres (`> 0`).
    pub side: f64,
    /// Signed mass perturbation `delta_rho * side^3`, kilograms.
    pub mass_kg: f64,
}

#[derive(Clone, Debug)]
struct OctreeNode {
    summary: Summary,
    children: [usize; 8],
    child_count: usize,
    leaf_start: usize,
    leaf_end: usize,
}

/// Hierarchical signed-density mass-tree sidecar (`delta_rho = p / c^2`) built from
/// [`Summary`] octree moments and [`cube_difference`] near-field cells (`docs/research/audio.md`
/// §5.4, `TASK-S31-15`).
///
/// Internal nodes store additive signed moments (`Summary::mass`, `first`, …, `fifth`) alongside
/// `|m|`-based [`Summary::absolute`] error bounds, so [`Self::eval_with_ledger`] evaluates far
/// nodes via multipole expansions and near cells via exact cube prisms (`cube_difference`, which
/// satisfies Poisson's `4 * pi * G * delta_rho` inside occupied cells) with an exact error ledger.
#[derive(Clone, Debug)]
pub struct AcousticMassOctree {
    nodes: Vec<OctreeNode>,
    leaves: Vec<AcousticDensityCell>,
    node_tolerance_kg_m: f64,
}

impl AcousticMassOctree {
    /// Builds a signed `delta_rho = p / c^2` mass-tree sidecar over a spherical domain of radius
    /// `ball_radius_m` centred on `wave.position` at instant `time`, refining adaptively around
    /// `focus_point` (e.g. a tower) down to `fine_side_m` while using `coarse_side_m` elsewhere.
    ///
    /// Returns `None` if `coarse_side_m` / `fine_side_m` / `ball_radius_m` are invalid or leaf
    /// count would exceed [`MAX_SIDECAR_LEAVES`].
    #[must_use]
    pub fn from_monopole_ball(
        wave: &MonopoleWave,
        time: Time,
        ball_radius_m: f64,
        coarse_side_m: f64,
        fine_side_m: f64,
        focus_point: Vec3,
        focus_radius_m: f64,
    ) -> Option<Self> {
        let finite_vec = |v: Vec3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
        let target_root = 2.0 * ball_radius_m;
        if !(ball_radius_m.is_finite()
            && ball_radius_m > 0.0
            && target_root.is_finite()
            && coarse_side_m.is_finite()
            && coarse_side_m > 0.0
            && fine_side_m.is_finite()
            && fine_side_m > 0.0
            && fine_side_m <= coarse_side_m
            && focus_radius_m.is_finite()
            && focus_radius_m >= 0.0
            && finite_vec(wave.position)
            && finite_vec(focus_point)
            && wave.power_watts.is_finite()
            && wave.power_watts >= 0.0
            && wave.frequency_hz.is_finite()
            && wave.frequency_hz > 0.0
            && wave.medium.sound_speed_m_s.is_finite()
            && wave.medium.sound_speed_m_s > 0.0
            && wave.medium.density_kg_m3.is_finite()
            && wave.medium.density_kg_m3 > 0.0)
        {
            return None;
        }
        let mut root_side = coarse_side_m;
        let mut levels = 0u32;
        while root_side < target_root {
            root_side *= 2.0;
            levels += 1;
            if !root_side.is_finite() || levels > 64 {
                return None;
            }
        }
        let mut leaves = Vec::new();
        let origin = wave.position;
        let r_ball_sq = ball_radius_m * ball_radius_m;

        #[allow(clippy::too_many_arguments)]
        fn collect_leaves(
            centre: Vec3,
            side: f64,
            depth: u32,
            origin: Vec3,
            r_ball: f64,
            r_ball_sq: f64,
            coarse_side: f64,
            fine_side: f64,
            focus: Vec3,
            focus_r: f64,
            wave: &MonopoleWave,
            time: Time,
            leaves: &mut Vec<AcousticDensityCell>,
        ) -> bool {
            if depth > 64 || !side.is_finite() {
                return false;
            }
            let half = 0.5 * side;
            let d_origin = centre - origin;
            let dist_o = (d_origin.x * d_origin.x + d_origin.y * d_origin.y + d_origin.z * d_origin.z).sqrt();
            let diag = half * 1.732_050_807_568_877_2;
            if dist_o - diag > r_ball {
                return true;
            }
            let d_focus = centre - focus;
            let dist_f = (d_focus.x * d_focus.x + d_focus.y * d_focus.y + d_focus.z * d_focus.z).sqrt();
            let near_focus = dist_f - diag <= focus_r;
            let near_boundary = dist_o + diag >= r_ball && dist_o - diag <= r_ball;
            let target_side = if near_focus {
                fine_side
            } else if near_boundary {
                (0.5 * coarse_side).max(fine_side)
            } else {
                coarse_side
            };
            if side > target_side * 1.25 {
                let q = 0.25 * side;
                let half_child = 0.5 * side;
                for oct in 0..8usize {
                    let cx = centre.x + if oct & 1 == 0 { -q } else { q };
                    let cy = centre.y + if oct & 2 == 0 { -q } else { q };
                    let cz = centre.z + if oct & 4 == 0 { -q } else { q };
                    if !collect_leaves(
                        Vec3::new(cx, cy, cz),
                        half_child,
                        depth + 1,
                        origin,
                        r_ball,
                        r_ball_sq,
                        coarse_side,
                        fine_side,
                        focus,
                        focus_r,
                        wave,
                        time,
                        leaves,
                    ) {
                        return false;
                    }
                }
                return true;
            }
            if leaves.len() >= MAX_SIDECAR_LEAVES {
                return false;
            }
            // Fractional volume inside the source-centred sphere prevents stair-step quadrupoles.
            let frac = if dist_o + diag <= r_ball {
                1.0
            } else if dist_o - diag >= r_ball {
                0.0
            } else {
                let mut inside = 0u32;
                let step = side / 4.0;
                let start = -1.5 * step;
                for ix in 0..4 {
                    for iy in 0..4 {
                        for iz in 0..4 {
                            let p = Vec3::new(
                                centre.x + start + (ix as f64) * step,
                                centre.y + start + (iy as f64) * step,
                                centre.z + start + (iz as f64) * step,
                            );
                            let dp = p - origin;
                            if dp.x * dp.x + dp.y * dp.y + dp.z * dp.z <= r_ball_sq {
                                inside += 1;
                            }
                        }
                    }
                }
                f64::from(inside) / 64.0
            };
            if frac > 0.0 {
                let rho = wave.delta_rho_at(centre, time) * frac;
                let vol = side * side * side;
                leaves.push(AcousticDensityCell { centre, side, mass_kg: rho * vol });
            }
            true
        }

        if !collect_leaves(
            origin,
            root_side,
            0,
            origin,
            ball_radius_m,
            r_ball_sq,
            coarse_side_m,
            fine_side_m,
            focus_point,
            focus_radius_m,
            wave,
            time,
            &mut leaves,
        ) {
            return None;
        }
        Self::from_cells(origin, root_side, leaves)
    }

    /// Builds an [`AcousticMassOctree`] over arbitrary signed [`AcousticDensityCell`]s.
    #[must_use]
    pub fn from_cells(centre: Vec3, root_side: f64, leaves: Vec<AcousticDensityCell>) -> Option<Self> {
        if leaves.len() > MAX_SIDECAR_LEAVES || !(root_side > 0.0 && root_side.is_finite()) {
            return None;
        }
        let mut nodes = Vec::new();
        let mut ordered_leaves = Vec::with_capacity(leaves.len());
        let indices: Vec<usize> = (0..leaves.len()).collect();

        fn build_node(
            node_centre: Vec3,
            side: f64,
            indices: &[usize],
            src_leaves: &[AcousticDensityCell],
            nodes: &mut Vec<OctreeNode>,
            ordered_leaves: &mut Vec<AcousticDensityCell>,
        ) -> usize {
            let my_idx = nodes.len();
            nodes.push(OctreeNode {
                summary: Summary::empty(node_centre),
                children: [0; 8],
                child_count: 0,
                leaf_start: ordered_leaves.len(),
                leaf_end: ordered_leaves.len(),
            });
            if indices.len() <= 16 || side <= 1.0e-6 {
                let start = ordered_leaves.len();
                let mut sum = Summary::empty(node_centre);
                for &idx in indices {
                    let cell = src_leaves[idx];
                    ordered_leaves.push(cell);
                    sum.add_cube(cell.centre, cell.mass_kg, cell.side);
                }
                nodes[my_idx].summary = sum;
                nodes[my_idx].leaf_start = start;
                nodes[my_idx].leaf_end = ordered_leaves.len();
                return my_idx;
            }
            let mut buckets: [Vec<usize>; 8] = Default::default();
            for &idx in indices {
                let c = src_leaves[idx].centre;
                let oct = usize::from(c.x >= node_centre.x)
                    | (usize::from(c.y >= node_centre.y) << 1)
                    | (usize::from(c.z >= node_centre.z) << 2);
                buckets[oct].push(idx);
            }
            let non_empty = buckets.iter().filter(|b| !b.is_empty()).count();
            if non_empty <= 1 {
                let start = ordered_leaves.len();
                let mut sum = Summary::empty(node_centre);
                for &idx in indices {
                    let cell = src_leaves[idx];
                    ordered_leaves.push(cell);
                    sum.add_cube(cell.centre, cell.mass_kg, cell.side);
                }
                nodes[my_idx].summary = sum;
                nodes[my_idx].leaf_start = start;
                nodes[my_idx].leaf_end = ordered_leaves.len();
                return my_idx;
            }
            let q = 0.25 * side;
            let child_side = 0.5 * side;
            let mut child_ids = [0usize; 8];
            let mut child_summaries = [Summary::empty(node_centre); 8];
            let mut count = 0usize;
            for (oct, bucket) in buckets.iter().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                let child_centre = Vec3::new(
                    node_centre.x + if oct & 1 == 0 { -q } else { q },
                    node_centre.y + if oct & 2 == 0 { -q } else { q },
                    node_centre.z + if oct & 4 == 0 { -q } else { q },
                );
                let cid = build_node(child_centre, child_side, bucket, src_leaves, nodes, ordered_leaves);
                child_ids[count] = cid;
                child_summaries[count] = nodes[cid].summary;
                count += 1;
            }
            let summary = Summary::sum(node_centre, &child_summaries[..count]);
            nodes[my_idx].summary = summary;
            nodes[my_idx].children = child_ids;
            nodes[my_idx].child_count = count;
            my_idx
        }

        build_node(centre, root_side, &indices, &leaves, &mut nodes, &mut ordered_leaves);
        Some(Self { nodes, leaves: ordered_leaves, node_tolerance_kg_m: 1.0e-12 })
    }

    /// Sets the per-node multipole acceptance threshold (`kg/m`).
    #[must_use]
    pub const fn with_node_tolerance(mut self, node_tolerance_kg_m: f64) -> Self {
        self.node_tolerance_kg_m = node_tolerance_kg_m;
        self
    }

    /// Root summary (total signed mass and `|m|`-based `absolute` moments).
    #[must_use]
    pub fn root_summary(&self) -> Option<&Summary> {
        self.nodes.first().map(|n| &n.summary)
    }

    /// Total number of leaf cells stored in this sidecar.
    #[must_use]
    pub const fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    /// Total number of octree nodes in this sidecar.
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Evaluates `(V(upper) - V(lower)) / G` (`kg/m`) and its rigorous `Summary::bound` error ledger
    /// (`kg/m`) for one interferometer arm pair along the vertical line at `tower + z * (height + ...)`.
    #[must_use]
    pub fn eval_arm_with_ledger(&self, tower: Vec3, height: f64, lower: f64, upper: f64) -> (f64, f64) {
        if self.nodes.is_empty() || lower == upper {
            return (0.0, 0.0);
        }
        let z_lo = tower.z + height + if lower < upper { lower } else { upper };
        let z_hi = tower.z + height + if lower > upper { lower } else { upper };
        let gap = lower - upper;
        let sep = if upper > lower { upper - lower } else { lower - upper };

        #[allow(clippy::too_many_arguments)]
        fn visit(
            nodes: &[OctreeNode],
            leaves: &[AcousticDensityCell],
            idx: usize,
            tower: Vec3,
            height: f64,
            lower: f64,
            upper: f64,
            gap: f64,
            z_lo: f64,
            z_hi: f64,
            sep: f64,
            node_tol: f64,
        ) -> (f64, f64) {
            let node = &nodes[idx];
            let s = &node.summary;
            if s.is_empty() {
                return (0.0, 0.0);
            }
            let dx = tower.x - s.centre.x;
            let dy = tower.y - s.centre.y;
            let dz = if s.centre.z < z_lo {
                z_lo - s.centre.z
            } else if s.centre.z > z_hi {
                s.centre.z - z_hi
            } else {
                0.0
            };
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist > 0.0 && s.reach < 0.5 * dist {
                let bound = s.bound(dist, sep);
                if bound <= node_tol {
                    let below = height + lower - (s.centre.z - tower.z);
                    let above = height + upper - (s.centre.z - tower.z);
                    let val = s.difference([dx, dy], below, above, gap);
                    return (val, bound);
                }
            }
            if node.child_count > 0 {
                let mut sum_val = 0.0;
                let mut sum_err = 0.0;
                for &child in node.children.iter().take(node.child_count) {
                    let (v, e) = visit(
                        nodes, leaves, child, tower, height, lower, upper, gap, z_lo, z_hi, sep, node_tol,
                    );
                    sum_val += v;
                    sum_err += e;
                }
                (sum_val, sum_err)
            } else {
                let mut sum_val = 0.0;
                for leaf in &leaves[node.leaf_start..node.leaf_end] {
                    let ldx = tower.x - leaf.centre.x;
                    let ldy = tower.y - leaf.centre.y;
                    let below = height + lower - (leaf.centre.z - tower.z);
                    let above = height + upper - (leaf.centre.z - tower.z);
                    sum_val += cube_difference(leaf.mass_kg, leaf.side, [ldx, ldy], below, above, gap);
                }
                (sum_val, 0.0)
            }
        }

        visit(
            &self.nodes,
            &self.leaves,
            0,
            tower,
            height,
            lower,
            upper,
            gap,
            z_lo,
            z_hi,
            sep,
            self.node_tolerance_kg_m,
        )
    }

    /// Evaluates the error ledger (`kg/m`) summed across both interferometers.
    #[must_use]
    pub fn ledger_kg_m(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64) -> [f64; 2] {
        [
            self.eval_arm_with_ledger(tower, heights[0], lower, upper).1,
            self.eval_arm_with_ledger(tower, heights[1], lower, upper).1,
        ]
    }
}

impl Source for AcousticMassOctree {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _time: Time) -> [f64; 2] {
        [
            self.eval_arm_with_ledger(tower, heights[0], lower, upper).0,
            self.eval_arm_with_ledger(tower, heights[1], lower, upper).0,
        ]
    }
}

/// Flight-integrated multipole truncation error ledger [`Source`] for an [`AcousticMassOctree`].
pub struct AcousticMassOctreeLedger<'a>(pub &'a AcousticMassOctree);

impl Source for AcousticMassOctreeLedger<'_> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _time: Time) -> [f64; 2] {
        self.0.ledger_kg_m(tower, heights, lower, upper)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coincidence_and_mass_law_match_audit_and_controls_fail() {
        // Reference slabs from docs/research/audio/audio_materials.py (C1, C2).
        let concrete_200 =
            ElasticSlab::try_new(2_400.0, Some(30.0e9), Some(0.20), 0.20, 0.015, Some(DEFAULT_MAX_TL_DB))
                .unwrap();
        let glass_6 =
            ElasticSlab::try_new(2_500.0, Some(70.0e9), Some(0.22), 0.006, 0.002, Some(DEFAULT_MAX_TL_DB))
                .unwrap();
        let steel_3 =
            ElasticSlab::try_new(7_850.0, Some(200.0e9), Some(0.29), 0.003, 2.0e-4, Some(DEFAULT_MAX_TL_DB))
                .unwrap();

        // Coincidence frequencies (audio_materials.out.txt: concrete 90 Hz, glass 1995 Hz, steel 4104 Hz).
        let fc_concrete = concrete_200.coincidence_frequency_hz();
        let fc_glass = glass_6.coincidence_frequency_hz();
        let fc_steel = steel_3.coincidence_frequency_hz();
        assert!((fc_concrete - 89.981).abs() < 0.05, "concrete f_c = {fc_concrete}");
        assert!((fc_glass - 1_995.0).abs() < 1.0, "glass f_c = {fc_glass}");
        assert!((fc_steel - 4_104.3).abs() < 1.0, "steel f_c = {fc_steel}");

        // Below f_c / 2: slab loss equals limp-leaf mass law to 0.0 dB.
        for &f in &[63.0, 125.0, 250.0, 500.0] {
            assert!(f < 0.5 * fc_glass);
            let tl_slab = glass_6.transmission_loss_db(f).unwrap();
            let tl_mass = limp_mass_law_tl_db(glass_6.areal_mass_kg_m2(), f).unwrap();
            assert!((tl_slab - tl_mass).abs() < 1.0e-12);
        }

        // Control C1: half-space impedance alone on 200 mm concrete at 500 Hz is 37.3 dB vs 65.2 dB (~27.9 dB off).
        let tl_half = concrete_200.half_space_impedance_tl_db();
        let tl_mass_500 = limp_mass_law_tl_db(concrete_200.areal_mass_kg_m2(), 500.0).unwrap();
        assert!((tl_half - 37.3).abs() < 0.15, "tl_half = {tl_half}");
        assert!((tl_mass_500 - 65.2).abs() < 0.15, "tl_mass_500 = {tl_mass_500}");
        assert!((tl_mass_500 - tl_half).abs() > 27.0, "control must miss by ~28 dB");

        // Missing E or nu refuses with a named error.
        assert_eq!(
            ElasticSlab::try_new(1_920.0, None, Some(0.15), 0.11, 0.01, Some(60.0)),
            Err(AcousticMaterialError::MissingYoungModulus)
        );
        assert_eq!(
            ElasticSlab::try_new(750.0, Some(11.0e9), None, 0.025, 0.01, Some(60.0)),
            Err(AcousticMaterialError::MissingPoissonRatio)
        );

        // Total IEEE-754 portable_log10 and db_to_* guards (PR #449 review I1):
        assert!(portable_log10(f64::NAN).is_nan());
        assert!(portable_log10(-1.0).is_nan());
        assert_eq!(portable_log10(0.0), f64::NEG_INFINITY);
        assert_eq!(portable_log10(-0.0), f64::NEG_INFINITY);
        assert_eq!(portable_log10(f64::INFINITY), f64::INFINITY);
        for &sub in &[1.0e-310_f64, 1.0e-320, f64::from_bits(1)] {
            let got = portable_log10(sub);
            let exact = sub.log10();
            assert!((got - exact).abs() < 1.0e-12, "subnormal {sub:e}: {got} vs {exact}");
        }
        // Paired failing control: raw unguarded `portable::ln` on subnormals/NaN fabricates bogus values.
        assert!(!portable::ln(f64::NAN).is_nan(), "control: raw portable::ln erases NaN without guard");
        assert!(
            (portable::ln(1.0e-320) * LOG10_E - 1.0e-320_f64.log10()).abs() > 10.0,
            "control: raw portable::ln without 2^54 normalisation is > 10 dB wrong on subnormals"
        );
        assert!(db_to_amplitude_gain(f64::NAN).is_nan());
        assert!(db_to_power_gain(f64::NAN).is_nan());
        assert_eq!(db_to_amplitude_gain(f64::INFINITY), 0.0);
        assert_eq!(db_to_power_gain(f64::INFINITY), 0.0);
        assert_eq!(db_to_amplitude_gain(f64::NEG_INFINITY), f64::INFINITY);

        // Extreme underflow/overflow inputs are refused before construction, and every accepted
        // boundary corner yields strictly finite positive normal m'', B, f_c, Z and TL.
        assert!(matches!(
            ElasticSlab::try_new(1.0e-200, Some(30.0e9), Some(0.2), 1.0e-200, 0.01, Some(60.0)),
            Err(AcousticMaterialError::InvalidDensity { .. })
        ));
        assert!(matches!(
            ElasticSlab::try_new(2_400.0, Some(30.0e9), Some(0.2), 1.0e-110, 0.01, Some(60.0)),
            Err(AcousticMaterialError::InvalidThickness { .. })
        ));
        assert!(matches!(
            ElasticSlab::try_new(2_400.0, Some(30.0e9), Some(0.2), 1.0e110, 0.01, Some(60.0)),
            Err(AcousticMaterialError::InvalidThickness { .. })
        ));
        assert!(matches!(
            ElasticSlab::try_new(2_400.0, Some(30.0e9), Some(0.2), 0.2, 1.0e-308, Some(60.0)),
            Err(AcousticMaterialError::InvalidLossFactor { .. })
        ));
        assert!(matches!(
            ElasticSlab::try_new(2_400.0, Some(30.0e9), Some(0.5), 0.2, 0.01, Some(60.0)),
            Err(AcousticMaterialError::InvalidPoissonRatio { .. })
        ));
        assert!(matches!(
            ElasticSlab::try_new(2_400.0, Some(30.0e9), Some(-1.0), 0.2, 0.01, Some(60.0)),
            Err(AcousticMaterialError::InvalidPoissonRatio { .. })
        ));
        assert!(matches!(
            limp_mass_law_tl_db(1.0e200, 1.0e200),
            Err(AcousticMaterialError::InvalidDensity { .. })
        ));
        assert!(matches!(
            limp_mass_law_tl_db(480.0, 1.0e200),
            Err(AcousticMaterialError::InvalidFrequency { .. })
        ));

        for &rho in &[MIN_SLAB_DENSITY_KG_M3, MAX_SLAB_DENSITY_KG_M3] {
            for &e in &[MIN_YOUNG_PA, MAX_YOUNG_PA] {
                for &nu in &[MIN_SLAB_POISSON, MAX_SLAB_POISSON] {
                    for &h in &[MIN_THICKNESS_M, MAX_THICKNESS_M] {
                        for &eta in &[MIN_LOSS_FACTOR, MAX_LOSS_FACTOR] {
                            let slab = ElasticSlab::try_new(rho, Some(e), Some(nu), h, eta, None).unwrap();
                            let m = slab.areal_mass_kg_m2();
                            let b = slab.bending_stiffness_nm();
                            let fc = slab.coincidence_frequency_hz();
                            let half_tl = slab.half_space_impedance_tl_db();
                            assert!(m.is_normal() && m > 0.0);
                            assert!(b.is_normal() && b > 0.0);
                            assert!(fc.is_normal() && fc > 0.0);
                            assert!(half_tl.is_finite() && half_tl >= 0.0);
                            for &f in &[MIN_FREQUENCY_HZ, 500.0, MAX_FREQUENCY_HZ] {
                                let tl = slab.uncapped_transmission_loss_db(f).unwrap();
                                assert!(tl.is_finite() && tl >= 0.0);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sa15b_adiabatic_sound_speed_density_perturbation_and_sphere_intensity_hold() {
        let medium = AcousticMediumState::standard_20c();
        let c_gas = adiabatic_sound_speed_from_gas(
            GAMMA_DRY_AIR,
            UNIVERSAL_GAS_CONSTANT_J_MOL_K,
            STANDARD_TEMPERATURE_K,
            DRY_AIR_MOLAR_MASS_KG_MOL,
        )
        .unwrap();
        let c_state =
            adiabatic_sound_speed_from_state(GAMMA_DRY_AIR, STANDARD_PRESSURE_PA, AIR_DENSITY_KG_M3).unwrap();
        assert!((c_gas - c_state).abs() / c_state < 1.0e-14);
        assert!((medium.sound_speed_m_s - 343.248_841_865_249_4).abs() < 1.0e-9);

        // Isentrope finite-difference derivative d rho / d p vs 1 / c_ad^2 (SA-15b <= 1e-8).
        let h = 1.0e-2_f64;
        let drho_dp_fd =
            (isentropic_density_kg_m3(AIR_DENSITY_KG_M3, STANDARD_PRESSURE_PA, GAMMA_DRY_AIR, h)
                - isentropic_density_kg_m3(AIR_DENSITY_KG_M3, STANDARD_PRESSURE_PA, GAMMA_DRY_AIR, -h))
                / (2.0 * h);
        let drho_1pa = medium.delta_rho(1.0);
        let rel_diff = ((drho_1pa - drho_dp_fd) / drho_dp_fd).abs();
        assert!(rel_diff <= 1.0e-8, "adiabatic delta_rho rel_diff = {rel_diff:e}");

        // Control 1: isothermal c = sqrt(p0 / rho0) is gamma = 1.4x (+40%) off.
        let iso_medium = medium.with_sound_speed_law(SoundSpeedLaw::IsothermalControl);
        let iso_ratio = iso_medium.delta_rho(1.0) / drho_dp_fd;
        assert!((iso_ratio - GAMMA_DRY_AIR).abs() < 1.0e-7, "isothermal ratio = {iso_ratio}");
        assert!(((iso_medium.delta_rho(1.0) - drho_dp_fd) / drho_dp_fd).abs() > 0.39);

        // Sphere integral of intensity = W to 1e-6 (SA-15b), and PeakAsRmsControl gives 2 * W.
        let power_w = 0.1_f64;
        let wave = MonopoleWave::new(Vec3::ZERO, power_w, 1.0);
        let wave_peak = wave.with_options(medium, PressureNorm::PeakAsRmsControl, false, 0.0);
        for &r in &[1.0_f64, 7.0, 100.0] {
            let integral = FOUR_PI * r * r * wave.intensity_w_m2(r);
            assert!(((integral - power_w) / power_w).abs() <= 1.0e-6);
            let integral_peak = FOUR_PI * r * r * wave_peak.intensity_w_m2(r);
            assert!(((integral_peak / power_w) - 2.0).abs() < 1.0e-12);
        }
    }

    #[test]
    fn sa15c_monopole_shell_theorem_potential_gradient_and_octree_sidecar_hold() {
        let gl = crate::forward::gauss_legendre(6);
        for (&(xi, wi), &(gx, gw)) in GL6.iter().zip(&gl) {
            assert!((xi - gx).abs() < 1.0e-14 && (wi - gw).abs() < 1.0e-14);
        }

        let big_g = crate::constants::BIG_G;
        let medium = AcousticMediumState::standard_20c();
        let mut max_ctrl_err = 0.0_f64;
        for &(freq, d, tp_turns) in &[
            (1_000.0, 3.0, 0.3 / TWO_PI),
            (50.0, 3.0, 1.7 / TWO_PI),
            (1.0, 100.0, 0.3 / TWO_PI),
            (1.0, 100.0, 1.7 / TWO_PI),
            (0.1, 100.0, 0.3 / TWO_PI),
            (0.1, 100.0, 1.7 / TWO_PI),
        ] {
            let prms = 1.0_f64;
            let w = (FOUR_PI * d * d * prms * prms) / medium.impedance_rayl();
            let wave = MonopoleWave::new(Vec3::ZERO, w, freq);
            let time = Time::from_seconds(tp_turns / freq);

            // Verify potential_over_g derivative equals +M(<d)/d^2 and g_r = -G M(<d)/d^2.
            let h = 1.0e-5 * d;
            let dv_dr = (wave.potential_over_g(d + h, time) - wave.potential_over_g(d - h, time)) / (2.0 * h);
            let m_over_d2 = wave.shell_mass_kg(d, time) / (d * d);
            assert!(
                ((dv_dr - m_over_d2) / m_over_d2.abs().max(1.0e-30)).abs() < 1.0e-6,
                "dV/dr mismatch at f={freq}, d={d}"
            );

            // Verify central FD of g_r(d) equals analytic T_rr = 2GM/d^3 - 4 pi G rho(d).
            let fd_trr = (wave.radial_acceleration_m_s2(big_g, d + h, time)
                - wave.radial_acceleration_m_s2(big_g, d - h, time))
                / (2.0 * h);
            let grad = wave.gradient_at(big_g, d, time);
            let amp = (2.0
                * big_g
                * (wave.peak_amplitude_pa_m() * FOUR_PI / (medium.sound_speed_m_s * medium.sound_speed_m_s)
                    * d
                    * d)
                / (d * d * d))
                .abs()
                .max(
                    FOUR_PI
                        * big_g
                        * (wave.peak_amplitude_pa_m()
                            / (d * medium.sound_speed_m_s * medium.sound_speed_m_s)),
                )
                .max(grad.t_rr_s2.abs())
                .max(grad.t_tt_s2.abs());
            assert!((fd_trr - grad.t_rr_s2).abs() / amp <= 5.0e-6);
            assert!(grad.trace_residual_s2(big_g).abs() / amp <= 1.0e-12);

            // Control 3: 2GM/d^3 alone misses T_rr substantially (> 1% of envelope and up to ~16.3x of T_rr).
            let ctrl_err = (fd_trr - grad.t_rr_without_local_density_s2).abs() / amp;
            assert!(ctrl_err > 0.01, "control error too small at f={freq}, d={d}: {ctrl_err}");
            max_ctrl_err = max_ctrl_err.max(ctrl_err);
        }
        assert!(max_ctrl_err > 0.45, "peak control 3 error across sweep must exceed 45%: {max_ctrl_err}");

        // Verify signed delta_rho AcousticMassOctree sidecar matches exact MonopoleWave within ledger.
        let d = 12.0_f64;
        let w = (FOUR_PI * d * d * 1.0) / medium.impedance_rayl();
        let wave = MonopoleWave::new(Vec3::ZERO, w, 10.0);
        let t = Time::from_seconds(0.02);
        let instrument = crate::forward::Instrument::aion10();
        let reader = crate::forward::Reader::new(instrument);

        // Radial alignment: tower at +z above source.
        let tower_rad = Vec3::new(0.0, 0.0, d - 2.5);
        let oct_exact =
            AcousticMassOctree::from_monopole_ball(&wave, t, 24.0, 2.0, 0.5, Vec3::new(0.0, 0.0, d), 6.5)
                .expect("octree builds")
                .with_node_tolerance(0.0);
        let oct_rad = oct_exact.clone().with_node_tolerance(1.0e-10);
        assert!(oct_rad.root_summary().unwrap().absolute[0] > 0.0);

        let frozen_wave = AcousticWaveSource {
            position: |_| Vec3::ZERO,
            wave,
            exists: (Time::MIN, Time::MAX),
            breaks: Vec::new(),
        };
        let exact_integrand =
            frozen_wave.difference(tower_rad, [0.0, instrument.ifo_separation], 0.0, 1.0, t);
        let oct_leaf_integrand =
            oct_exact.difference(tower_rad, [0.0, instrument.ifo_separation], 0.0, 1.0, t);
        let oct_integrand = oct_rad.difference(tower_rad, [0.0, instrument.ifo_separation], 0.0, 1.0, t);
        let oct_diff = (oct_integrand[0] - oct_integrand[1]) - (exact_integrand[0] - exact_integrand[1]);
        let mul_diff =
            (oct_integrand[0] - oct_integrand[1]) - (oct_leaf_integrand[0] - oct_leaf_integrand[1]);
        let exact_amp = (exact_integrand[0] - exact_integrand[1]).abs();
        let ledger_rad = AcousticMassOctreeLedger(&oct_rad).difference(
            tower_rad,
            [0.0, instrument.ifo_separation],
            0.0,
            1.0,
            t,
        );
        assert!(oct_diff.abs() < 0.02 * exact_amp, "radial octree vs shell: {oct_diff:e} vs {exact_amp:e}");
        assert!(ledger_rad[0] >= 0.0 && ledger_rad[1] >= 0.0);
        assert!(
            mul_diff.abs() <= ledger_rad[0] + ledger_rad[1] + 1.0e-15,
            "multipole diff {mul_diff:e} exceeds ledger {:.3e}",
            ledger_rad[0] + ledger_rad[1]
        );
        let _ = reader;
    }

    #[test]
    fn sa15_monopole_edge_cases_and_precision() {
        let wave = MonopoleWave::new(Vec3::ZERO, 2.0, 50.0);
        let t = Time::from_seconds(0.013);

        // 1. Non-finite / huge radii cleanly return None instead of looping or overflowing stack.
        assert!(
            AcousticMassOctree::from_monopole_ball(&wave, t, f64::INFINITY, 2.0, 0.5, Vec3::ZERO, 1.0)
                .is_none()
        );
        assert!(
            AcousticMassOctree::from_monopole_ball(&wave, t, f64::NAN, 2.0, 0.5, Vec3::ZERO, 1.0).is_none()
        );
        assert!(
            AcousticMassOctree::from_monopole_ball(&wave, t, 1.0e300, 2.0, 0.5, Vec3::ZERO, 1.0).is_none()
        );
        assert!(
            AcousticMassOctree::from_monopole_ball(&wave, t, 10.0, f64::INFINITY, 0.5, Vec3::ZERO, 1.0)
                .is_none()
        );
        assert!(
            AcousticMassOctree::from_monopole_ball(
                &wave,
                t,
                10.0,
                2.0,
                0.5,
                Vec3::new(f64::NAN, 0.0, 0.0),
                1.0
            )
            .is_none()
        );

        // 2. Potential difference at 50 Hz, 10 km across delta_r = 1.0 m (trig branch, k*dr > 0.2):
        //    dropping constant 1/k avoids ~4-digit cancellation against M(<r)/r^2 quadrature.
        let r_l = 10_000.0;
        let r_u = 10_001.0;
        let diff_trig = wave.potential_difference_over_g(r_l, r_u, t);
        let mut gl_ref = 0.0;
        let n_sub = 32usize;
        let sub = (r_u - r_l) / (n_sub as f64);
        for s in 0..n_sub {
            let a = r_l + (s as f64) * sub;
            let b = a + sub;
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            for &(xi, wi) in &GL6 {
                let r = mid + half * xi;
                gl_ref += half * wi * (wave.shell_mass_kg(r, t) / (r * r));
            }
        }
        let rel_10km = (diff_trig - gl_ref).abs() / diff_trig.abs().max(gl_ref.abs());
        assert!(rel_10km < 1.0e-12, "50 Hz 10 km potential_difference rel={rel_10km:e}");

        // 3. Negative frequencies and |x| = 0.1 Taylor/trig crossover stay smooth to < 1e-13.
        let neg_wave = MonopoleWave::new(Vec3::ZERO, 2.0, -25.0);
        let k_neg = neg_wave.wavenumber_rad_m();
        let d_cross_neg = 0.1 / k_neg.abs();
        let m_below = neg_wave.shell_mass_kg(d_cross_neg * (1.0 - 1.0e-9), t);
        let m_above = neg_wave.shell_mass_kg(d_cross_neg * (1.0 + 1.0e-9), t);
        assert!((m_above - m_below).abs() / m_above.abs() < 1.0e-7);
        let mut neg_gl = 0.0;
        let na = 5.0;
        let nb = 5.5;
        let nmid = 0.5 * (na + nb);
        let nhalf = 0.5 * (nb - na);
        for &(xi, wi) in &GL6 {
            let r = nmid + nhalf * xi;
            neg_gl += nhalf * wi * (neg_wave.shell_mass_kg(r, t) / (r * r));
        }
        let neg_diff = neg_wave.potential_difference_over_g(na, nb, t);
        assert!((neg_diff - neg_gl).abs() / neg_gl.abs() < 1.0e-12);

        // 4. Extreme / non-finite isentropic_density_kg_m3 pressure handling.
        assert!(
            isentropic_density_kg_m3(
                AIR_DENSITY_KG_M3,
                STANDARD_PRESSURE_PA,
                GAMMA_DRY_AIR,
                -2.0 * STANDARD_PRESSURE_PA
            )
            .is_nan()
        );
        assert!(
            isentropic_density_kg_m3(AIR_DENSITY_KG_M3, STANDARD_PRESSURE_PA, GAMMA_DRY_AIR, f64::NAN)
                .is_nan()
        );
        assert_eq!(isentropic_density_kg_m3(AIR_DENSITY_KG_M3, 1.0, 0.04, -0.999_999_999_999_999), 0.0);
        assert_eq!(isentropic_density_kg_m3(AIR_DENSITY_KG_M3, 1.0, 0.5, 1.0e300), f64::INFINITY);
    }
}
