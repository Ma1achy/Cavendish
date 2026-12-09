//! The spherical atmosphere medium as scene data (`TASK-S21-28`, `docs/research/atmosphere.md`
//! §1.2–1.3, §4.2, §10): [`AtmosphereSpec`], its RON/JSON representation and JSON Schema,
//! Koschmieder visibility-to-Mie conversion, and validation into [`cav_core::atmosphere::Atmosphere`].
//!
//! Units are SI (`m`, `1/m`, dimensionless ratios in `[0, 1]`); the three spectral channels are
//! `(680, 550, 440)` nm (`R, G, B`). Defaults are Hillaire 2020 Table 1 (`visibility_m ≈ 178.19 km`,
//! `ground_albedo = [0.3, 0.3, 0.3]`); [`AtmosphereSpec::clear_50km`] gives the `50 km` temperate
//! clear-air preset recommended by `docs/research/atmosphere.md` §1.3.

use cav_core::atmosphere::{
    Atmosphere, CLEAR_50KM_VISIBILITY_M, DEFAULT_GROUND_ALBEDO, GROUND_RADIUS_M,
    HILLAIRE_MIE_SINGLE_SCATTER_ALBEDO, HILLAIRE_VISIBILITY_M, MIE_ANISOTROPY_G, MIE_SCALE_HEIGHT_M,
    OZONE_ABSORPTION_PER_M, OZONE_CENTRE_HEIGHT_M, OZONE_HALF_WIDTH_M, RAYLEIGH_SCALE_HEIGHT_M,
    RAYLEIGH_SCATTERING_PER_M, TOP_RADIUS_M, mie_from_visibility_m,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::SpecError;

/// Smallest allowed meteorological visibility, metres (`10 m` dense fog).
pub const MIN_VISIBILITY_M: f64 = 10.0;
/// Largest allowed meteorological visibility, metres (`10 000 km`, above the `~288.5 km` pure
/// molecular Rayleigh ceiling where Mie aerosol extinction clamps to zero).
pub const MAX_VISIBILITY_M: f64 = 1.0e7;

/// Spherical planetary atmosphere medium as authored data (`Hillaire 2020` Table 1 defaults).
///
/// Mie aerosol scattering and absorption at sea level are derived from `visibility_m` (Koschmieder
/// visibility at `550 nm`: `σ_M,e = max(0, 3.912 / visibility_m − σ_R,550)`) and
/// `mie_single_scatter_albedo` (`σ_M,s / σ_M,e`), so clear air, haze and mist are one medium with
/// different meteorological visibilities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct AtmosphereSpec {
    /// Planet surface radius `R_g`, metres (`1e3` to `1e9`).
    #[schemars(range(min = 1.0e3, max = 1.0e9), extend("x-unit" = "m"))]
    pub ground_radius_m: f64,
    /// Top-of-atmosphere radius `R_t`, metres (`> ground_radius_m`, thickness at most `1e7 m`).
    #[schemars(range(min = 1.001e3, max = 1.01e9), extend("x-unit" = "m"))]
    pub top_radius_m: f64,
    /// Sea-level Rayleigh scattering coefficients `(R, G, B)` at `(680, 550, 440)` nm, `1/m`.
    #[schemars(extend("x-unit" = "1/m"))]
    pub rayleigh_scattering_per_m: [f64; 3],
    /// Exponential scale height of Rayleigh molecular density, metres (`> 0`, at most `1e7`).
    #[schemars(range(max = 1.0e7), extend("exclusiveMinimum" = 0.0, "x-unit" = "m"))]
    pub rayleigh_scale_height_m: f64,
    /// Sea-level Koschmieder meteorological visibility at `550 nm`, metres (`10` to `1e7`).
    #[schemars(range(min = 10.0, max = 1.0e7), extend("x-unit" = "m"))]
    pub visibility_m: f64,
    /// Mie aerosol single-scattering albedo `σ_M,s / (σ_M,s + σ_M,a)` in `[0, 1]` (default
    /// `0.47594`, matching Hillaire 2020 Table 1's `3.996e-6` scattering and `4.40e-6` absorption).
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub mie_single_scatter_albedo: f64,
    /// Exponential scale height of Mie aerosols, metres (`> 0`, at most `1e7`).
    #[schemars(range(max = 1.0e7), extend("exclusiveMinimum" = 0.0, "x-unit" = "m"))]
    pub mie_scale_height_m: f64,
    /// Cornette–Shanks Mie phase asymmetry parameter `g` in `(-1, 1)` (default `0.8`).
    #[schemars(extend("x-unit" = "1"))]
    pub mie_anisotropy_g: f64,
    /// Peak ozone absorption coefficients `(R, G, B)` at `ozone_centre_height_m`, `1/m`.
    #[schemars(extend("x-unit" = "1/m"))]
    pub ozone_absorption_per_m: [f64; 3],
    /// Altitude of peak ozone tent density, metres (`0` to `1e7`).
    #[schemars(range(min = 0.0, max = 1.0e7), extend("x-unit" = "m"))]
    pub ozone_centre_height_m: f64,
    /// Half-width of the triangular ozone tent profile, metres (`> 0`, at most `1e7`).
    #[schemars(range(max = 1.0e7), extend("exclusiveMinimum" = 0.0, "x-unit" = "m"))]
    pub ozone_half_width_m: f64,
    /// Lambertian ground albedo `(R, G, B)`, each in `[0, 1]`.
    #[schemars(extend("x-unit" = "1"))]
    pub ground_albedo: [f64; 3],
}

impl Default for AtmosphereSpec {
    fn default() -> Self {
        Self::hillaire_default()
    }
}

impl AtmosphereSpec {
    /// Hillaire 2020 Table 1 default medium (`visibility_m ≈ 178.19 km`, `ground_albedo = 0.3`).
    #[must_use]
    pub const fn hillaire_default() -> Self {
        Self {
            ground_radius_m: GROUND_RADIUS_M,
            top_radius_m: TOP_RADIUS_M,
            rayleigh_scattering_per_m: RAYLEIGH_SCATTERING_PER_M,
            rayleigh_scale_height_m: RAYLEIGH_SCALE_HEIGHT_M,
            visibility_m: HILLAIRE_VISIBILITY_M,
            mie_single_scatter_albedo: HILLAIRE_MIE_SINGLE_SCATTER_ALBEDO,
            mie_scale_height_m: MIE_SCALE_HEIGHT_M,
            mie_anisotropy_g: MIE_ANISOTROPY_G,
            ozone_absorption_per_m: OZONE_ABSORPTION_PER_M,
            ozone_centre_height_m: OZONE_CENTRE_HEIGHT_M,
            ozone_half_width_m: OZONE_HALF_WIDTH_M,
            ground_albedo: DEFAULT_GROUND_ALBEDO,
        }
    }

    /// Temperate clear-air preset (`visibility_m = 50 000 m`, `docs/research/atmosphere.md` §1.3).
    #[must_use]
    pub const fn clear_50km() -> Self {
        Self { visibility_m: CLEAR_50KM_VISIBILITY_M, ..Self::hillaire_default() }
    }

    /// Validates every field under path prefix `at` (e.g. `"sky.atmosphere"`).
    ///
    /// # Errors
    /// Returns [`SpecError`] naming the offending field path when any value is non-finite or out of
    /// physical bounds.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        let _ = self.to_atmosphere(at)?;
        Ok(())
    }

    /// Validates `self` under path prefix `at` and converts it into a [`cav_core::atmosphere::Atmosphere`].
    ///
    /// # Errors
    /// Returns [`SpecError`] naming the offending field path when any value is non-finite or out of
    /// physical bounds.
    pub fn to_atmosphere(&self, at: &str) -> Result<Atmosphere, SpecError> {
        if !(self.visibility_m.is_finite()
            && (MIN_VISIBILITY_M..=MAX_VISIBILITY_M).contains(&self.visibility_m))
        {
            return Err(SpecError(format!(
                "{at}.visibility_m: {} must be finite and in [{MIN_VISIBILITY_M}, {MAX_VISIBILITY_M:e}] m",
                self.visibility_m
            )));
        }
        if !(self.mie_single_scatter_albedo.is_finite()
            && (0.0..=1.0).contains(&self.mie_single_scatter_albedo))
        {
            return Err(SpecError(format!(
                "{at}.mie_single_scatter_albedo: {} must be finite and in [0, 1]",
                self.mie_single_scatter_albedo
            )));
        }
        for (c, v) in self.rayleigh_scattering_per_m.into_iter().enumerate() {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return Err(SpecError(format!(
                    "{at}.rayleigh_scattering_per_m[{c}]: {v} must be finite and in [0, 1] 1/m"
                )));
            }
        }
        let (mie_s, mie_a) = mie_from_visibility_m(
            self.visibility_m,
            self.rayleigh_scattering_per_m[1],
            self.mie_single_scatter_albedo,
        );
        let atm = Atmosphere {
            ground_radius_m: self.ground_radius_m,
            top_radius_m: self.top_radius_m,
            rayleigh_scattering_per_m: self.rayleigh_scattering_per_m,
            rayleigh_scale_height_m: self.rayleigh_scale_height_m,
            mie_scattering_per_m: [mie_s; 3],
            mie_absorption_per_m: [mie_a; 3],
            mie_scale_height_m: self.mie_scale_height_m,
            mie_anisotropy_g: self.mie_anisotropy_g,
            ozone_absorption_per_m: self.ozone_absorption_per_m,
            ozone_centre_height_m: self.ozone_centre_height_m,
            ozone_half_width_m: self.ozone_half_width_m,
            ground_albedo: self.ground_albedo,
            include_ground_in_fms: true,
        };
        atm.validate().map_err(|e| SpecError(format!("{at}.{}", e.0)))?;
        Ok(atm)
    }
}

#[cfg(test)]
mod tests {
    use cav_core::atmosphere::{HILLAIRE_MIE_ABSORPTION_PER_M, HILLAIRE_MIE_SCATTERING_PER_M};

    use super::*;

    #[test]
    fn atmosphere_spec_defaults_and_ron_json_schema_round_trip() {
        let def = AtmosphereSpec::default();
        let atm = def.to_atmosphere("sky.atmosphere").expect("default validates");
        for c in 0..3 {
            assert!((atm.mie_scattering_per_m[c] - HILLAIRE_MIE_SCATTERING_PER_M).abs() < 1.0e-15);
            assert!((atm.mie_absorption_per_m[c] - HILLAIRE_MIE_ABSORPTION_PER_M).abs() < 1.0e-15);
        }

        // Full RON round-trip.
        let ron_text = ron::to_string(&def).expect("serialize RON");
        let from_ron: AtmosphereSpec = ron::from_str(&ron_text).expect("deserialize RON");
        assert_eq!(from_ron, def);

        // Minimal RON override (`#[serde(default)]`) resolves to `clear_50km()`.
        let minimal: AtmosphereSpec = ron::from_str("(visibility_m: 50000.0)").expect("minimal RON");
        assert_eq!(minimal, AtmosphereSpec::clear_50km());
        let atm_50 = minimal.to_atmosphere("sky.atmosphere").expect("50 km validates");
        assert!((atm_50.sea_level_visibility_m() - 50_000.0).abs() < 1.0e-6);

        // JSON round-trip and JSON Schema unit annotations.
        let json_text = serde_json::to_string(&minimal).expect("serialize JSON");
        let from_json: AtmosphereSpec = serde_json::from_str(&json_text).expect("deserialize JSON");
        assert_eq!(from_json, minimal);

        let schema =
            serde_json::to_string(&schemars::schema_for!(AtmosphereSpec)).expect("generate JSON schema");
        assert!(schema.contains("\"visibility_m\"") && schema.contains("\"x-unit\""));

        // Control: unknown field in RON or JSON is refused by `deny_unknown_fields`.
        assert!(ron::from_str::<AtmosphereSpec>("(turbidity: 3.0)").is_err());
        assert!(serde_json::from_str::<AtmosphereSpec>("{\"turbidity\": 3.0}").is_err());
    }

    #[test]
    fn atmosphere_spec_refuses_invalid_bounds_by_path() {
        let check_err = |mutated: AtmosphereSpec, expected_field: &str| {
            let err = mutated.validate("sky.atmosphere").expect_err("must refuse invalid spec");
            assert!(err.0.contains(expected_field), "expected `{expected_field}` in error `{}`", err.0);
        };

        let def = AtmosphereSpec::default();
        check_err(AtmosphereSpec { visibility_m: 2.0, ..def.clone() }, "sky.atmosphere.visibility_m");
        check_err(AtmosphereSpec { visibility_m: f64::NAN, ..def.clone() }, "sky.atmosphere.visibility_m");
        check_err(
            AtmosphereSpec { mie_single_scatter_albedo: 1.05, ..def.clone() },
            "sky.atmosphere.mie_single_scatter_albedo",
        );
        check_err(
            AtmosphereSpec { top_radius_m: def.ground_radius_m - 10.0, ..def.clone() },
            "sky.atmosphere.top_radius_m",
        );
        check_err(
            AtmosphereSpec { mie_anisotropy_g: -1.0, ..def.clone() },
            "sky.atmosphere.mie_anisotropy_g",
        );
        check_err(
            AtmosphereSpec { ground_albedo: [0.3, -0.1, 0.3], ..def.clone() },
            "sky.atmosphere.ground_albedo[1]",
        );
        check_err(AtmosphereSpec { mie_scale_height_m: 0.0, ..def }, "sky.atmosphere.mie_scale_height_m");
    }
}
