//! Night-sky background emission terms as validated scene data (`TASK-S21-31`,
//! `docs/research/atmosphere.md` §5.4): [`NightSkySpec`], its RON/JSON representation and JSON
//! Schema with `x-unit` metadata, and validation into [`cav_core::sky::NightSky`].
//!
//! Each of Jensen (*Realistic modelling of the night sky*, 2001 §6)'s four background terms is
//! stored as a separate non-negative data field (`airglow_w_m2_sr`, `zodiacal_w_m2_sr`,
//! `integrated_starlight_w_m2_sr`, `galactic_light_w_m2_sr`, in `W/(m²·sr)`) alongside
//! `airglow_layer_height_m` (`m`) so airglow or individual components can be turned down
//! independently.

use cav_core::sky::{
    JENSEN_AIRGLOW_LAYER_HEIGHT_M, JENSEN_AIRGLOW_W_M2_SR, JENSEN_GALACTIC_LIGHT_W_M2_SR,
    JENSEN_INTEGRATED_STARLIGHT_W_M2_SR, JENSEN_ZODIACAL_W_M2_SR, NightSky,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::SpecError;

/// Upper sanity cap on authored night-sky spectral radiance per component, `W / (m² · sr)`.
pub const MAX_NIGHT_SKY_COMPONENT_W_M2_SR: f64 = 1.0;

/// Night-sky emission components as authored scene data (`Jensen 2001` §6 defaults).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct NightSkySpec {
    /// Mesospheric O I / Na D airglow zenith radiance at `airglow_layer_height_m`, `W / (m² · sr)`
    /// (Jensen 2001 §6: `5.1 × 10⁻⁸`).
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "W/(m^2*sr)"))]
    pub airglow_w_m2_sr: f64,
    /// Zodiacal dust-scattered sunlight radiance, `W / (m² · sr)` (Jensen 2001 §6: `1.2 × 10⁻⁷`).
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "W/(m^2*sr)"))]
    pub zodiacal_w_m2_sr: f64,
    /// Unresolved faint-star background radiance, `W / (m² · sr)` (Jensen 2001 §6: `3.0 × 10⁻⁸`).
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "W/(m^2*sr)"))]
    pub integrated_starlight_w_m2_sr: f64,
    /// Diffuse galactic and cosmic background radiance, `W / (m² · sr)` (Jensen 2001 §6:
    /// `1.0 × 10⁻⁸`).
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "W/(m^2*sr)"))]
    pub galactic_light_w_m2_sr: f64,
    /// Altitude of the thin airglow emission shell above ground, metres (`90 000 m`).
    #[schemars(range(max = 1.0e7), extend("exclusiveMinimum" = 0.0, "x-unit" = "m"))]
    pub airglow_layer_height_m: f64,
}

impl Default for NightSkySpec {
    fn default() -> Self {
        Self::jensen_2001()
    }
}

impl NightSkySpec {
    /// Default Jensen (2001) §6 moonless night-sky emission budget.
    #[must_use]
    pub const fn jensen_2001() -> Self {
        Self {
            airglow_w_m2_sr: JENSEN_AIRGLOW_W_M2_SR,
            zodiacal_w_m2_sr: JENSEN_ZODIACAL_W_M2_SR,
            integrated_starlight_w_m2_sr: JENSEN_INTEGRATED_STARLIGHT_W_M2_SR,
            galactic_light_w_m2_sr: JENSEN_GALACTIC_LIGHT_W_M2_SR,
            airglow_layer_height_m: JENSEN_AIRGLOW_LAYER_HEIGHT_M,
        }
    }

    /// Zero night-sky emission preset (all four emission terms disabled).
    #[must_use]
    pub const fn off() -> Self {
        Self {
            airglow_w_m2_sr: 0.0,
            zodiacal_w_m2_sr: 0.0,
            integrated_starlight_w_m2_sr: 0.0,
            galactic_light_w_m2_sr: 0.0,
            airglow_layer_height_m: JENSEN_AIRGLOW_LAYER_HEIGHT_M,
        }
    }

    /// Validates every field under path prefix `at` (e.g. `"sky.night_sky"`).
    ///
    /// # Errors
    /// Returns [`SpecError`] naming the offending field path when any value is non-finite or out of
    /// physical bounds.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        let _ = self.to_night_sky(at)?;
        Ok(())
    }

    /// Validates `self` under path prefix `at` and converts it into a [`cav_core::sky::NightSky`].
    ///
    /// # Errors
    /// Returns [`SpecError`] naming the offending field path when any value is non-finite or out of
    /// physical bounds.
    pub fn to_night_sky(&self, at: &str) -> Result<NightSky, SpecError> {
        for (field, value) in [
            ("airglow_w_m2_sr", self.airglow_w_m2_sr),
            ("zodiacal_w_m2_sr", self.zodiacal_w_m2_sr),
            ("integrated_starlight_w_m2_sr", self.integrated_starlight_w_m2_sr),
            ("galactic_light_w_m2_sr", self.galactic_light_w_m2_sr),
        ] {
            if !(value.is_finite() && (0.0..=MAX_NIGHT_SKY_COMPONENT_W_M2_SR).contains(&value)) {
                return Err(SpecError(format!(
                    "{at}.{field}: {value} must be finite and in [0, {MAX_NIGHT_SKY_COMPONENT_W_M2_SR}] W/(m^2*sr)"
                )));
            }
        }
        if !(self.airglow_layer_height_m.is_finite()
            && self.airglow_layer_height_m > 0.0
            && self.airglow_layer_height_m <= 1.0e7)
        {
            return Err(SpecError(format!(
                "{at}.airglow_layer_height_m: {} must be finite and in (0, 1e7] m",
                self.airglow_layer_height_m
            )));
        }
        Ok(NightSky {
            airglow_w_m2_sr: self.airglow_w_m2_sr,
            zodiacal_w_m2_sr: self.zodiacal_w_m2_sr,
            integrated_starlight_w_m2_sr: self.integrated_starlight_w_m2_sr,
            galactic_light_w_m2_sr: self.galactic_light_w_m2_sr,
            airglow_layer_height_m: self.airglow_layer_height_m,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn night_sky_spec_defaults_ron_json_schema_and_validation() {
        let def = NightSkySpec::default();
        assert_eq!(def.to_night_sky("sky.night_sky").expect("default validates"), NightSky::JENSEN_2001);

        // Minimal partial RON allows turning down airglow alone while retaining the other three terms.
        let minimal: NightSkySpec =
            ron::from_str("(airglow_w_m2_sr: 0.0)").expect("minimal partial RON overrides airglow");
        assert_eq!(minimal.airglow_w_m2_sr, 0.0);
        assert_eq!(minimal.zodiacal_w_m2_sr, JENSEN_ZODIACAL_W_M2_SR);
        assert_eq!(minimal.integrated_starlight_w_m2_sr, JENSEN_INTEGRATED_STARLIGHT_W_M2_SR);
        assert_eq!(minimal.galactic_light_w_m2_sr, JENSEN_GALACTIC_LIGHT_W_M2_SR);

        // Full RON + JSON round-trips.
        let ron_text = ron::to_string(&def).expect("serialize RON");
        assert_eq!(ron::from_str::<NightSkySpec>(&ron_text).expect("deserialize RON"), def);
        let json_text = serde_json::to_string(&minimal).expect("serialize JSON");
        assert_eq!(serde_json::from_str::<NightSkySpec>(&json_text).expect("deserialize JSON"), minimal);

        // JSON Schema contains all four emission field names and `x-unit`.
        let schema = serde_json::to_string(&schemars::schema_for!(NightSkySpec)).expect("schema");
        for key in [
            "airglow_w_m2_sr",
            "zodiacal_w_m2_sr",
            "integrated_starlight_w_m2_sr",
            "galactic_light_w_m2_sr",
            "airglow_layer_height_m",
            "x-unit",
        ] {
            assert!(schema.contains(key), "schema missing `{key}`");
        }

        // Control: unknown field rejected by `deny_unknown_fields`.
        assert!(ron::from_str::<NightSkySpec>("(light_pollution: 1.0)").is_err());
        assert!(serde_json::from_str::<NightSkySpec>("{\"light_pollution\": 1.0}").is_err());

        // Path-named invalid bounds refused.
        for (mutated, expected_path) in [
            (NightSkySpec { airglow_w_m2_sr: -1.0e-9, ..def }, "sky.night_sky.airglow_w_m2_sr"),
            (NightSkySpec { zodiacal_w_m2_sr: f64::NAN, ..def }, "sky.night_sky.zodiacal_w_m2_sr"),
            (
                NightSkySpec { integrated_starlight_w_m2_sr: 2.0, ..def },
                "sky.night_sky.integrated_starlight_w_m2_sr",
            ),
            (
                NightSkySpec { galactic_light_w_m2_sr: f64::INFINITY, ..def },
                "sky.night_sky.galactic_light_w_m2_sr",
            ),
            (NightSkySpec { airglow_layer_height_m: 0.0, ..def }, "sky.night_sky.airglow_layer_height_m"),
        ] {
            let err = mutated.validate("sky.night_sky").expect_err("must reject invalid field");
            assert!(err.0.contains(expected_path), "expected `{expected_path}` in `{}`", err.0);
        }
    }
}
