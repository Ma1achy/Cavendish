//! Validated DSP-side acoustic material properties and per-band reflection/transmission gains
//! (`TASK-S31-01`, `docs/research/audio.md` §2.2, `SA-3`).
//!
//! Built on [`cav_core::acoustics`] so every calculation uses only `+ - * / sqrt` and
//! [`cav_core::portable`] (`0` platform `libm` calls, identical bits across native and Wasm).

pub use cav_core::acoustics::{
    AIR_IMPEDANCE_RAYL, AcousticMaterialError, DEFAULT_ABSORPTION, DEFAULT_LOSS_FACTOR, DEFAULT_MAX_TL_DB,
    DEFAULT_SCATTERING, ElasticSlab, MAX_LOSS_FACTOR, MAX_SLAB_DENSITY_KG_M3, MAX_THICKNESS_M,
    MAX_TL_LIMIT_DB, MAX_YOUNG_PA, MIN_LOSS_FACTOR, MIN_MAX_TL_DB, MIN_SLAB_DENSITY_KG_M3, MIN_THICKNESS_M,
    MIN_YOUNG_PA, db_to_amplitude_gain, db_to_power_gain, limp_mass_law_tl_db, limp_mass_law_tl_db_in,
    portable_log10,
};

use crate::EAR_BANDS;

/// Validated plain-data acoustic material descriptor ready for R2 occlusion/muffling and R3/R4
/// probe and reflection tracing (`docs/research/audio.md` §§2.2, 2.4, 2.5).
///
/// Not for double-leaf cavity partitions, porous bulk propagation, or low-frequency modal room
/// solves below the Schroeder frequency (`TASK-S31-17`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticMaterial {
    density_kg_m3: f64,
    young_pa: Option<f64>,
    poisson: Option<f64>,
    absorption: [f64; EAR_BANDS],
    scattering: f64,
    loss_factor: f64,
    max_tl_db: f64,
}

impl AcousticMaterial {
    /// Validates and constructs an [`AcousticMaterial`].
    ///
    /// Materials without `young_pa` or `poisson` (such as water, dry soil, lava or anisotropic oak
    /// without an isotropic `poisson`), as well as incompressible custom materials at the closed
    /// `[-1.0, 0.5]` Poisson boundary (`poisson == 0.5` or `-1.0`), are valid surface
    /// reflectors/absorbers (`absorption`, `scattering`), and refuse elastic-slab transmission-loss
    /// queries in [`Self::slab`] with [`AcousticMaterialError::MissingYoungModulus`],
    /// [`AcousticMaterialError::MissingPoissonRatio`], or
    /// [`AcousticMaterialError::InvalidPoissonRatio`].
    ///
    /// # Errors
    /// Returns a named [`AcousticMaterialError`] if any parameter is non-finite or outside its
    /// physical domain.
    pub fn try_new(
        density_kg_m3: f64,
        young_pa: Option<f64>,
        poisson: Option<f64>,
        absorption: [f64; EAR_BANDS],
        scattering: f64,
        loss_factor: f64,
        max_tl_db: f64,
    ) -> Result<Self, AcousticMaterialError> {
        if !(density_kg_m3.is_finite() && (0.0..=MAX_SLAB_DENSITY_KG_M3).contains(&density_kg_m3)) {
            return Err(AcousticMaterialError::InvalidDensity { density_kg_m3 });
        }
        if let Some(e) = young_pa
            && !(e.is_finite() && (MIN_YOUNG_PA..=MAX_YOUNG_PA).contains(&e))
        {
            return Err(AcousticMaterialError::InvalidYoungModulus { young_pa: e });
        }
        if let Some(nu) = poisson
            && !(nu.is_finite() && (-1.0..=0.5).contains(&nu))
        {
            return Err(AcousticMaterialError::InvalidPoissonRatio { poisson: nu });
        }
        for (band, &value) in absorption.iter().enumerate() {
            if !(value.is_finite() && (0.0..=1.0).contains(&value)) {
                return Err(AcousticMaterialError::InvalidAbsorption { band, value });
            }
        }
        if !(scattering.is_finite() && (0.0..=1.0).contains(&scattering)) {
            return Err(AcousticMaterialError::InvalidScattering { scattering });
        }
        if !(loss_factor.is_finite() && (MIN_LOSS_FACTOR..=MAX_LOSS_FACTOR).contains(&loss_factor)) {
            return Err(AcousticMaterialError::InvalidLossFactor { loss_factor });
        }
        if !(max_tl_db.is_finite() && (MIN_MAX_TL_DB..=MAX_TL_LIMIT_DB).contains(&max_tl_db)) {
            return Err(AcousticMaterialError::InvalidMaxTl { max_tl_db });
        }
        Ok(Self { density_kg_m3, young_pa, poisson, absorption, scattering, loss_factor, max_tl_db })
    }

    /// Mass density `rho`, `kg/m³`.
    #[must_use]
    pub const fn density_kg_m3(&self) -> f64 {
        self.density_kg_m3
    }

    /// Optional Young's modulus `E`, `Pa`.
    #[must_use]
    pub const fn young_pa(&self) -> Option<f64> {
        self.young_pa
    }

    /// Optional Poisson's ratio `nu`, dimensionless.
    #[must_use]
    pub const fn poisson(&self) -> Option<f64> {
        self.poisson
    }

    /// Per-band energy absorption coefficients `alpha` (`63 Hz … 8 kHz`), each in `[0, 1]`.
    #[must_use]
    pub const fn absorption(&self) -> &[f64; EAR_BANDS] {
        &self.absorption
    }

    /// Diffuse surface scattering coefficient `s` in `[0, 1]`.
    #[must_use]
    pub const fn scattering(&self) -> f64 {
        self.scattering
    }

    /// Internal structural damping loss factor `eta` in `[MIN_LOSS_FACTOR, 1]`.
    #[must_use]
    pub const fn loss_factor(&self) -> f64 {
        self.loss_factor
    }

    /// Flanking transmission-loss ceiling `max_tl`, `dB`.
    #[must_use]
    pub const fn max_tl_db(&self) -> f64 {
        self.max_tl_db
    }

    /// Per-band reflected energy fraction `1 - alpha_b` (`63 Hz … 8 kHz`) for R3 probe rays.
    #[must_use]
    pub fn band_reflection_energy(&self) -> [f64; EAR_BANDS] {
        self.absorption.map(|a| 1.0 - a)
    }

    /// Per-band reflected pressure amplitude `(1 - alpha_b)^(1/2)` (`63 Hz … 8 kHz`) for R3/R4
    /// discrete reflection taps (`docs/research/audio.md` §2.4).
    #[must_use]
    pub fn band_reflection_amplitude(&self) -> [f64; EAR_BANDS] {
        self.absorption.map(|a| (1.0 - a).sqrt())
    }

    /// Builds a flanking-capped [`ElasticSlab`] of `thickness_m` metres (`max_tl = Some(max_tl_db)`).
    ///
    /// # Errors
    /// Refuses when `young_pa` or `poisson` is `None`, `poisson` sits on the `-1.0` or `0.5`
    /// boundary, `density_kg_m3 < MIN_SLAB_DENSITY_KG_M3`, or `thickness_m` is outside
    /// `[MIN_THICKNESS_M, MAX_THICKNESS_M]`.
    pub fn slab(&self, thickness_m: f64) -> Result<ElasticSlab, AcousticMaterialError> {
        ElasticSlab::try_new(
            self.density_kg_m3,
            self.young_pa,
            self.poisson,
            thickness_m,
            self.loss_factor,
            Some(self.max_tl_db),
        )
    }

    /// Builds an uncapped [`ElasticSlab`] of `thickness_m` metres (`max_tl = None`).
    ///
    /// # Errors
    /// As [`Self::slab`].
    pub fn uncapped_slab(&self, thickness_m: f64) -> Result<ElasticSlab, AcousticMaterialError> {
        ElasticSlab::try_new(
            self.density_kg_m3,
            self.young_pa,
            self.poisson,
            thickness_m,
            self.loss_factor,
            None,
        )
    }

    /// Coincidence (critical) frequency `f_c` in standard `20 °C` air for `thickness_m`, `Hz`.
    ///
    /// # Errors
    /// As [`Self::slab`].
    pub fn coincidence_frequency_hz(&self, thickness_m: f64) -> Result<f64, AcousticMaterialError> {
        Ok(self.slab(thickness_m)?.coincidence_frequency_hz())
    }

    /// Flanking-capped transmission loss `TL(f)` (`dB`) at `frequency_hz` through `thickness_m`.
    ///
    /// # Errors
    /// As [`Self::slab`], or [`AcousticMaterialError::InvalidFrequency`] if `frequency_hz` is out
    /// of range.
    pub fn transmission_loss_db(
        &self,
        thickness_m: f64,
        frequency_hz: f64,
    ) -> Result<f64, AcousticMaterialError> {
        self.slab(thickness_m)?.transmission_loss_db(frequency_hz)
    }

    /// Flanking-capped transmission loss (`dB`) across all 8 audible octave bands (`63 Hz … 8 kHz`)
    /// through `thickness_m`.
    ///
    /// # Errors
    /// As [`Self::slab`].
    pub fn band_transmission_loss_db(
        &self,
        thickness_m: f64,
    ) -> Result<[f64; EAR_BANDS], AcousticMaterialError> {
        Ok(self.slab(thickness_m)?.band_transmission_loss_db())
    }

    /// Linear per-band amplitude transmission gains `10^(-TL_b / 20)` across all 8 audible octave
    /// bands (`63 Hz … 8 kHz`) through `thickness_m`, ready for [`crate::SourceParams::band_gains`].
    ///
    /// # Errors
    /// As [`Self::slab`].
    pub fn band_transmission_gains(
        &self,
        thickness_m: f64,
    ) -> Result<[f64; EAR_BANDS], AcousticMaterialError> {
        Ok(self.slab(thickness_m)?.band_transmission_amplitude_gains())
    }
}
