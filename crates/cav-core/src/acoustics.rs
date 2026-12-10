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

use std::f64::consts::{LN_2, LN_10, LOG10_E, PI};
use std::fmt;

use crate::portable;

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
}
