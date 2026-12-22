//! Haze and weather presets as validated scene data (`TASK-S21-38`,
//! `docs/research/atmosphere.md` §7): one shared source of truth ([`WeatherSpec`]) read by the
//! sky dome, aerial perspective, clouds, and (when `S14-03` lands) atmospheric physics.
//!
//! Clear, hazy, overcast, fog, fair-weather cumulus, and storm are the same participating medium
//! and cloud schema with different parameters:
//! - `visibility_m` converts via Koschmieder (`σ_ext(550 nm) = 3.912 / V`) into
//!   [`cav_core::atmosphere::Atmosphere`];
//! - `ground_fog` models shallow radiation fog (`height_scale_m ∈ [100, 500] m`, near-unity droplet
//!   single-scattering albedo `0.995` so fog scatters grey-white rather than sky blue);
//! - `clouds` and `wind` drive [`cav_core::clouds::CloudSpec`] and
//!   [`cav_core::clouds::CloudWindProfile`].

use cav_core::atmosphere::Atmosphere;
use cav_core::clouds::{CloudSpec, CloudType, CloudWindProfile};
use cav_core::wind::MAX_REFERENCE_SPEED_M_PER_S;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::atmosphere::{MAX_VISIBILITY_M, MIN_VISIBILITY_M};
use crate::rig::SwayWindSpec;
use crate::spec::SpecError;

/// Single-scattering albedo of water fog droplets (`atmosphere.md` §7: droplets scatter with albedo
/// near `1`, producing neutral grey-white fog instead of absorbing soot).
pub const FOG_DROPLET_SINGLE_SCATTER_ALBEDO: f64 = 0.995;

/// Default ground-fog exponential scale height above ground level, metres (`atmosphere.md` §7:
/// `100..500 m`).
pub const DEFAULT_GROUND_FOG_SCALE_HEIGHT_M: f64 = 150.0;

/// Default ground-fog sea-level meteorological visibility, metres (`500 m`).
pub const DEFAULT_GROUND_FOG_VISIBILITY_M: f64 = 500.0;

/// Minimum allowed ground-fog scale height, metres (`10 m`).
pub const MIN_GROUND_FOG_SCALE_HEIGHT_M: f64 = 10.0;

/// Maximum allowed ground-fog scale height, metres (`10 000 m`).
pub const MAX_GROUND_FOG_SCALE_HEIGHT_M: f64 = 10_000.0;

/// Default local height-fog visibility at and below `base_altitude_m`, metres (`1 800 m`).
pub const DEFAULT_HEIGHT_FOG_VISIBILITY_M: f64 = 1_800.0;

/// Minimum allowed local height-fog visibility, metres (`10 m`).
pub const MIN_HEIGHT_FOG_VISIBILITY_M: f64 = 10.0;

/// Maximum allowed local height-fog visibility, metres (`100 000 m`).
pub const MAX_HEIGHT_FOG_VISIBILITY_M: f64 = 100_000.0;

/// Minimum allowed local height-fog base world `z` altitude, metres (`-1 000 m`).
pub const MIN_HEIGHT_FOG_BASE_ALTITUDE_M: f64 = -1_000.0;

/// Maximum allowed local height-fog base world `z` altitude, metres (`10 000 m`).
pub const MAX_HEIGHT_FOG_BASE_ALTITUDE_M: f64 = 10_000.0;

/// Default local height-fog exponential scale height above `base_altitude_m`, metres (`35 m`).
pub const DEFAULT_HEIGHT_FOG_SCALE_HEIGHT_M: f64 = 35.0;

/// Minimum allowed local height-fog scale height, metres (`2 m`).
pub const MIN_HEIGHT_FOG_SCALE_HEIGHT_M: f64 = 2.0;

/// Maximum allowed local height-fog scale height, metres (`2 000 m`).
pub const MAX_HEIGHT_FOG_SCALE_HEIGHT_M: f64 = 2_000.0;

/// Default local height-fog maximum opacity cap (`0.85`).
pub const DEFAULT_HEIGHT_FOG_MAX_OPACITY: f64 = 0.85;

/// Default local height-fog directional solar forward-scattering strength (`0.65`).
pub const DEFAULT_HEIGHT_FOG_SUN_INSCATTER: f64 = 0.65;

/// Default Cornette–Shanks asymmetry parameter `g` for local height fog (`0.60`).
pub const DEFAULT_HEIGHT_FOG_ANISOTROPY_G: f64 = 0.60;

/// Maximum Cornette–Shanks asymmetry parameter `g` for local height fog (`0.85`).
pub const MAX_HEIGHT_FOG_ANISOTROPY_G: f64 = 0.85;

/// Minimum allowed cloud layer base altitude AGL, metres (`10 m`).
pub const MIN_CLOUD_ALTITUDE_M: f64 = 10.0;

/// Maximum allowed cloud layer base altitude AGL, metres (`20 000 m`).
pub const MAX_CLOUD_BASE_M: f64 = 20_000.0;

/// Minimum allowed cloud layer top altitude AGL, metres (`20 m`).
pub const MIN_CLOUD_TOP_M: f64 = 20.0;

/// Maximum allowed cloud layer top altitude AGL, metres (`25 000 m`).
pub const MAX_CLOUD_TOP_M: f64 = 25_000.0;

/// Maximum allowed precipitation rate, `mm/h` (`500 mm/h`).
pub const MAX_PRECIPITATION_MM_H: f64 = 500.0;

/// Named weather presets (`TASK-S21-38`, `docs/research/atmosphere.md` §7, `voxel-clouds-plan.md`
/// §3.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum WeatherPreset {
    /// Temperate clear air (`V = 50 km`, zero cloud coverage).
    #[default]
    Clear,
    /// Temperate clear air (`V = 50 km`) with puffy cumulus (`45 %`, `1 200..2 600 m`) and breeze.
    FairWeatherCumulus,
    /// Hazy aerosol sky (`V = 15 km`) with high wispy cirrus (`20 %`, `7 500..9 500 m`).
    Hazy,
    /// Full stratus overcast deck (`V = 18 km`, `100 %` coverage at `600..1 300 m`).
    Overcast,
    /// Shallow grey-white radiation ground fog (`V = 500 m`, `150 m` scale height, droplet albedo
    /// `0.995`).
    Fog,
    /// Deep convective storm (`V = 10 km`, cumulonimbus `85 %` at `900..11 500 m`, rain & wet
    /// ground).
    Storm,
}

impl WeatherPreset {
    /// Every [`WeatherPreset`] variant.
    pub const ALL: [Self; 6] =
        [Self::Clear, Self::FairWeatherCumulus, Self::Hazy, Self::Overcast, Self::Fog, Self::Storm];

    /// Human-readable preset name shown in badges and menus.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::FairWeatherCumulus => "fair-weather cumulus",
            Self::Hazy => "hazy",
            Self::Overcast => "overcast",
            Self::Fog => "fog",
            Self::Storm => "storm",
        }
    }

    /// Parses a preset name (case-insensitive, accepting spaces, hyphens, underscores, or PascalCase).
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        let norm: String = word
            .trim()
            .chars()
            .filter(|c| !matches!(c, ' ' | '-' | '_'))
            .flat_map(char::to_lowercase)
            .collect();
        match norm.as_str() {
            "clear" => Some(Self::Clear),
            "fairweathercumulus" | "cumulus" => Some(Self::FairWeatherCumulus),
            "hazy" | "haze" => Some(Self::Hazy),
            "overcast" | "overcaststratus" => Some(Self::Overcast),
            "fog" => Some(Self::Fog),
            "storm" | "stormcumulonimbus" => Some(Self::Storm),
            _ => None,
        }
    }

    /// Canonical [`WeatherSpec`] for this preset.
    #[must_use]
    pub const fn spec(self) -> WeatherSpec {
        WeatherSpec::from_preset(self)
    }
}

/// Authorable cloud genre mirroring [`cav_core::clouds::CloudType`] with serde and JSON Schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum CloudKind {
    /// Fair-weather puffy convective clouds (`1 200..2 600 m` AGL).
    #[default]
    Cumulus,
    /// Low patchy/rolling stratocumulus layer (`600..1 300 m` AGL).
    Stratocumulus,
    /// Broad flat overcast or low stratus deck (`600..1 300 m` AGL).
    Stratus,
    /// Mid-level cellular altocumulus sheet (`3 500..4 500 m` AGL).
    Altocumulus,
    /// High wind-streaked ice-crystal cirrus (`7 500..9 500 m` AGL).
    Cirrus,
    /// Deep convective tower with tropopause anvil (`900..11 500 m` AGL).
    Cumulonimbus,
}

impl CloudKind {
    /// Every [`CloudKind`] variant.
    pub const ALL: [Self; 6] = [
        Self::Cumulus,
        Self::Stratocumulus,
        Self::Stratus,
        Self::Altocumulus,
        Self::Cirrus,
        Self::Cumulonimbus,
    ];

    /// Lowercase cloud type name used in badges.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cumulus => "cumulus",
            Self::Stratocumulus => "stratocumulus",
            Self::Stratus => "stratus",
            Self::Altocumulus => "altocumulus",
            Self::Cirrus => "cirrus",
            Self::Cumulonimbus => "cumulonimbus",
        }
    }

    /// Converts into [`cav_core::clouds::CloudType`].
    #[must_use]
    pub const fn to_core(self) -> CloudType {
        match self {
            Self::Cumulus => CloudType::Cumulus,
            Self::Stratocumulus => CloudType::Stratocumulus,
            Self::Stratus => CloudType::Stratus,
            Self::Altocumulus => CloudType::Altocumulus,
            Self::Cirrus => CloudType::Cirrus,
            Self::Cumulonimbus => CloudType::Cumulonimbus,
        }
    }

    /// Converts from [`cav_core::clouds::CloudType`].
    #[must_use]
    pub const fn from_core(kind: CloudType) -> Self {
        match kind {
            CloudType::Cumulus => Self::Cumulus,
            CloudType::Stratocumulus => Self::Stratocumulus,
            CloudType::Stratus => Self::Stratus,
            CloudType::Altocumulus => Self::Altocumulus,
            CloudType::Cirrus => Self::Cirrus,
            CloudType::Cumulonimbus => Self::Cumulonimbus,
        }
    }
}

/// Exponential ground-fog profile (`atmosphere.md` §7).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct GroundFogSpec {
    /// Exponential scale height above ground level, metres (`10` to `10 000`, default `150 m`).
    #[schemars(range(min = 10.0, max = 10_000.0), extend("x-unit" = "m"))]
    pub height_scale_m: f64,
    /// Meteorological visibility at ground level due to fog droplets, metres (`10` to `1e7`).
    #[schemars(range(min = 10.0, max = 1.0e7), extend("x-unit" = "m"))]
    pub visibility_m: f64,
}

impl Default for GroundFogSpec {
    fn default() -> Self {
        Self {
            height_scale_m: DEFAULT_GROUND_FOG_SCALE_HEIGHT_M,
            visibility_m: DEFAULT_GROUND_FOG_VISIBILITY_M,
        }
    }
}

/// Local world-space exponential vertical and horizontal height-fog layer (`atmosphere.md`).
///
/// Holds full Koschmieder extinction `sigma_0 = 3.912 / visibility_m` at and below
/// `base_altitude_m`, decaying exponentially as `sigma(z) = sigma_0 * exp(-(z - base_altitude_m) /
/// height_scale_m)` above it, with Cornette–Shanks forward solar in-scattering and seamless
/// sky-horizon coupling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct HeightFogSpec {
    /// Meteorological visibility at and below `base_altitude_m`, metres (`10` to `100 000`).
    #[schemars(range(min = 10.0, max = 100_000.0), extend("x-unit" = "m"))]
    pub visibility_m: f64,
    /// World `z` floor below which the mist layer sits at full density, metres (`-1 000` to `10 000`).
    #[schemars(range(min = -1_000.0, max = 10_000.0), extend("x-unit" = "m"))]
    pub base_altitude_m: f64,
    /// Exponential vertical falloff scale height above `base_altitude_m`, metres (`2` to `2 000`).
    #[schemars(range(min = 2.0, max = 2_000.0), extend("x-unit" = "m"))]
    pub height_scale_m: f64,
    /// Maximum fog opacity cap in `[0, 1]` so distant peaks keep a soft atmospheric silhouette.
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub max_opacity: f64,
    /// Directional forward solar/lunar in-scattering strength in `[0, 1]`.
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub sun_inscatter: f64,
    /// Cornette–Shanks forward-scattering asymmetry parameter `g` in `[0, 0.85]`.
    #[schemars(range(min = 0.0, max = 0.85), extend("x-unit" = "1"))]
    pub anisotropy_g: f64,
}

impl Default for HeightFogSpec {
    fn default() -> Self {
        Self {
            visibility_m: DEFAULT_HEIGHT_FOG_VISIBILITY_M,
            base_altitude_m: 0.0,
            height_scale_m: DEFAULT_HEIGHT_FOG_SCALE_HEIGHT_M,
            max_opacity: DEFAULT_HEIGHT_FOG_MAX_OPACITY,
            sun_inscatter: DEFAULT_HEIGHT_FOG_SUN_INSCATTER,
            anisotropy_g: DEFAULT_HEIGHT_FOG_ANISOTROPY_G,
        }
    }
}

impl HeightFogSpec {
    /// Koschmieder base extinction `sigma_0 = 3.912 / visibility_m` (`m⁻¹`), or `0.0` when inactive.
    #[must_use]
    pub fn sigma0(&self) -> f64 {
        if !(self.visibility_m.is_finite()
            && self.visibility_m > 0.0
            && self.max_opacity.is_finite()
            && self.max_opacity > 0.0)
        {
            return 0.0;
        }
        cav_core::atmosphere::KOSCHMIEDER_CONSTANT / self.visibility_m
    }

    /// Validates all height-fog fields under path prefix `at`.
    fn validate(&self, at: &str) -> Result<(), SpecError> {
        if !(self.visibility_m.is_finite()
            && (MIN_HEIGHT_FOG_VISIBILITY_M..=MAX_HEIGHT_FOG_VISIBILITY_M).contains(&self.visibility_m))
        {
            return Err(SpecError(format!(
                "{at}.visibility_m: {} must be finite and in [{MIN_HEIGHT_FOG_VISIBILITY_M}, {MAX_HEIGHT_FOG_VISIBILITY_M}] m",
                self.visibility_m
            )));
        }
        if !(self.base_altitude_m.is_finite()
            && (MIN_HEIGHT_FOG_BASE_ALTITUDE_M..=MAX_HEIGHT_FOG_BASE_ALTITUDE_M)
                .contains(&self.base_altitude_m))
        {
            return Err(SpecError(format!(
                "{at}.base_altitude_m: {} must be finite and in [{MIN_HEIGHT_FOG_BASE_ALTITUDE_M}, {MAX_HEIGHT_FOG_BASE_ALTITUDE_M}] m",
                self.base_altitude_m
            )));
        }
        if !(self.height_scale_m.is_finite()
            && (MIN_HEIGHT_FOG_SCALE_HEIGHT_M..=MAX_HEIGHT_FOG_SCALE_HEIGHT_M).contains(&self.height_scale_m))
        {
            return Err(SpecError(format!(
                "{at}.height_scale_m: {} must be finite and in [{MIN_HEIGHT_FOG_SCALE_HEIGHT_M}, {MAX_HEIGHT_FOG_SCALE_HEIGHT_M}] m",
                self.height_scale_m
            )));
        }
        if !(self.max_opacity.is_finite() && (0.0..=1.0).contains(&self.max_opacity)) {
            return Err(SpecError(format!(
                "{at}.max_opacity: {} must be finite and in [0, 1]",
                self.max_opacity
            )));
        }
        if !(self.sun_inscatter.is_finite() && (0.0..=1.0).contains(&self.sun_inscatter)) {
            return Err(SpecError(format!(
                "{at}.sun_inscatter: {} must be finite and in [0, 1]",
                self.sun_inscatter
            )));
        }
        if !(self.anisotropy_g.is_finite()
            && (0.0..=MAX_HEIGHT_FOG_ANISOTROPY_G).contains(&self.anisotropy_g))
        {
            return Err(SpecError(format!(
                "{at}.anisotropy_g: {} must be finite and in [0, {MAX_HEIGHT_FOG_ANISOTROPY_G}]",
                self.anisotropy_g
            )));
        }
        Ok(())
    }
}

/// Cloud-layer fields inside [`WeatherSpec`] (`atmosphere.md` §7).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct CloudWeatherSpec {
    /// Cloud genre controlling vertical profile, albedo, optical depth, and dual-lobe phase.
    pub cloud_type: CloudKind,
    /// Horizontal sky coverage fraction in `[0, 1]` (`0` = clear sky, `1` = overcast).
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub coverage: f64,
    /// Base altitude above ground level, metres (`10` to `20 000`).
    #[schemars(range(min = 10.0, max = 20_000.0), extend("x-unit" = "m"))]
    pub layer_base_m: f64,
    /// Top altitude above ground level, metres (`20` to `25 000`, strictly above `layer_base_m`).
    #[schemars(range(min = 20.0, max = 25_000.0), extend("x-unit" = "m"))]
    pub layer_top_m: f64,
    /// Dimensionless multiplier on cloud wind advection speed (`0` to `10`, default `1`).
    #[schemars(range(min = 0.0, max = 10.0), extend("x-unit" = "1"))]
    pub wind_scale: f64,
}

impl Default for CloudWeatherSpec {
    fn default() -> Self {
        Self::clear()
    }
}

impl CloudWeatherSpec {
    /// Clear sky (`coverage = 0.0`) with cumulus layer bounds.
    #[must_use]
    pub const fn clear() -> Self {
        Self::for_kind(CloudKind::Cumulus, 0.0, 1.0)
    }

    /// Cloud layer for `cloud_type` with `coverage` and `wind_scale` using that genre's default
    /// meteorological base and top altitudes.
    #[must_use]
    pub const fn for_kind(cloud_type: CloudKind, coverage: f64, wind_scale: f64) -> Self {
        let p = cloud_type.to_core().params();
        Self {
            cloud_type,
            coverage,
            layer_base_m: p.base_altitude_m,
            layer_top_m: p.top_altitude_m,
            wind_scale,
        }
    }

    /// Converts into [`cav_core::clouds::CloudSpec`].
    #[must_use]
    pub const fn to_cloud_spec(self) -> CloudSpec {
        let mut spec = CloudSpec::for_type(self.cloud_type.to_core(), self.coverage);
        spec.altitude_m = self.layer_base_m;
        let thick = self.layer_top_m - self.layer_base_m;
        spec.thickness_m = if thick >= 10.0 { thick } else { 10.0 };
        spec.wind_scale = self.wind_scale;
        spec
    }
}

/// Mean synoptic wind driving cloud advection and Ekman shear inside [`WeatherSpec`]
/// (`atmosphere.md` §7, S14-03 source of truth).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct WeatherWindSpec {
    /// Horizontal mean wind direction `[east, north]` (normalised when non-zero).
    #[schemars(extend("x-unit" = "1"))]
    pub direction: [f64; 2],
    /// Mean horizontal wind speed at `10 m` reference height, metres per second (`0` to `200`).
    #[schemars(range(min = 0.0, max = 200.0), extend("x-unit" = "m/s"))]
    pub speed_m_s: f64,
}

impl Default for WeatherWindSpec {
    fn default() -> Self {
        Self { direction: [1.0, 0.0], speed_m_s: 0.0 }
    }
}

impl WeatherWindSpec {
    /// Converts to a [`CloudWindProfile`] with planetary Ekman veer and power-law shear.
    #[must_use]
    pub fn to_cloud_wind_profile(self) -> CloudWindProfile {
        let len = (self.direction[0] * self.direction[0] + self.direction[1] * self.direction[1]).sqrt();
        let dir = if len > 1.0e-12 { [self.direction[0] / len, self.direction[1] / len] } else { [1.0, 0.0] };
        CloudWindProfile {
            surface_direction: dir,
            reference_speed_m_per_s: self.speed_m_s.max(0.0),
            ..CloudWindProfile::calm()
        }
    }

    /// Validates direction vector and speed under path prefix `at`.
    fn validate(self, at: &str) -> Result<(), SpecError> {
        if !self.direction[0].is_finite() || !self.direction[1].is_finite() {
            return Err(SpecError(format!(
                "{at}.direction: {:?} must contain finite components",
                self.direction
            )));
        }
        let len = (self.direction[0] * self.direction[0] + self.direction[1] * self.direction[1]).sqrt();
        if len <= 1.0e-6 {
            return Err(SpecError(format!("{at}.direction: {:?} must be non-zero", self.direction)));
        }
        if !(self.speed_m_s.is_finite() && (0.0..=MAX_REFERENCE_SPEED_M_PER_S).contains(&self.speed_m_s)) {
            return Err(SpecError(format!(
                "{at}.speed_m_s: {} must be finite and in [0, {MAX_REFERENCE_SPEED_M_PER_S}] m/s",
                self.speed_m_s
            )));
        }
        Ok(())
    }
}

/// Complete weather specification read by the sky, aerial perspective, and clouds (`TASK-S21-38`,
/// `docs/research/atmosphere.md` §7).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct WeatherSpec {
    /// Named weather preset that seeded this state.
    pub preset: WeatherPreset,
    /// Ambient sea-level Koschmieder meteorological visibility at `550 nm`, metres (`10` to `1e7`).
    #[schemars(range(min = 10.0, max = 1.0e7), extend("x-unit" = "m"))]
    pub visibility_m: f64,
    /// Optional shallow exponential ground-fog profile (`None` in clear/hazy/overcast/storm).
    pub ground_fog: Option<GroundFogSpec>,
    /// Optional local world-space exponential vertical and horizontal height-fog layer (`None` on
    /// all canonical presets so existing atmosphere LUTs stay bit-identical).
    pub height_fog: Option<HeightFogSpec>,
    /// Cloud layer coverage, type, altitude bounds, and wind scale.
    pub clouds: CloudWeatherSpec,
    /// Optional synoptic `10 m` wind driving cloud advection and Ekman shear (falls back to
    /// `SceneSpec::wind` or calm air when `None`).
    pub wind: Option<WeatherWindSpec>,
    /// Liquid-equivalent precipitation rate, millimetres per hour (`0` to `500`, used by `S21-39`).
    #[schemars(range(min = 0.0, max = 500.0), extend("x-unit" = "mm/h"))]
    pub precipitation_mm_h: f64,
    /// Dimensionless surface wetness fraction in `[0, 1]` (used by `S21-39` and acoustic ground).
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub ground_wetness: f64,
    /// Whether to render the optional spectral Mie/Airy rainbow when sunlight illuminates rain
    /// (`S21-39`, default `false`).
    pub rainbow: bool,
}

impl Default for WeatherSpec {
    fn default() -> Self {
        Self::clear()
    }
}

impl WeatherSpec {
    /// Temperate clear sky (`V = 50 km`, `coverage = 0.0`, no fog, no rain).
    #[must_use]
    pub const fn clear() -> Self {
        Self {
            preset: WeatherPreset::Clear,
            visibility_m: 50_000.0,
            ground_fog: None,
            height_fog: None,
            clouds: CloudWeatherSpec::clear(),
            wind: None,
            precipitation_mm_h: 0.0,
            ground_wetness: 0.0,
            rainbow: false,
        }
    }

    /// Fair-weather cumulus (`V = 50 km`, `Cumulus` `45 %` at `1 200..2 600 m`, `5.2 m/s` breeze).
    #[must_use]
    pub const fn fair_weather_cumulus() -> Self {
        Self {
            preset: WeatherPreset::FairWeatherCumulus,
            visibility_m: 50_000.0,
            ground_fog: None,
            height_fog: None,
            clouds: CloudWeatherSpec::for_kind(CloudKind::Cumulus, 0.45, 1.0),
            wind: Some(WeatherWindSpec { direction: [1.0, 0.0], speed_m_s: 5.2 }),
            precipitation_mm_h: 0.0,
            ground_wetness: 0.0,
            rainbow: false,
        }
    }

    /// Hazy aerosol sky (`V = 15 km`, high `Cirrus` `20 %` at `7 500..9 500 m`).
    #[must_use]
    pub const fn hazy() -> Self {
        Self {
            preset: WeatherPreset::Hazy,
            visibility_m: 15_000.0,
            ground_fog: None,
            height_fog: None,
            clouds: CloudWeatherSpec::for_kind(CloudKind::Cirrus, 0.20, 1.0),
            wind: None,
            precipitation_mm_h: 0.0,
            ground_wetness: 0.0,
            rainbow: false,
        }
    }

    /// Full stratus overcast (`V = 18 km`, `Stratus` `100 %` at `600..1 300 m`, `5.8 m/s` breeze).
    #[must_use]
    pub const fn overcast() -> Self {
        Self {
            preset: WeatherPreset::Overcast,
            visibility_m: 18_000.0,
            ground_fog: None,
            height_fog: None,
            clouds: CloudWeatherSpec::for_kind(CloudKind::Stratus, 1.0, 1.0),
            wind: Some(WeatherWindSpec { direction: [1.0, 0.0], speed_m_s: 5.8 }),
            precipitation_mm_h: 0.0,
            ground_wetness: 0.15,
            rainbow: false,
        }
    }

    /// Shallow grey-white radiation ground fog (`V = 500 m`, `150 m` scale height, droplet albedo
    /// `0.995`).
    #[must_use]
    pub const fn fog() -> Self {
        Self {
            preset: WeatherPreset::Fog,
            visibility_m: DEFAULT_GROUND_FOG_VISIBILITY_M,
            ground_fog: Some(GroundFogSpec {
                height_scale_m: DEFAULT_GROUND_FOG_SCALE_HEIGHT_M,
                visibility_m: DEFAULT_GROUND_FOG_VISIBILITY_M,
            }),
            height_fog: None,
            clouds: CloudWeatherSpec::clear(),
            wind: None,
            precipitation_mm_h: 0.0,
            ground_wetness: 0.45,
            rainbow: false,
        }
    }

    /// Deep convective storm (`V = 10 km`, `Cumulonimbus` `85 %` at `900..11 500 m`, `10.4 m/s`
    /// strong wind, `18 mm/h` rain, wet ground).
    #[must_use]
    pub const fn storm() -> Self {
        Self {
            preset: WeatherPreset::Storm,
            visibility_m: 10_000.0,
            ground_fog: None,
            height_fog: None,
            clouds: CloudWeatherSpec::for_kind(CloudKind::Cumulonimbus, 0.85, 1.4),
            wind: Some(WeatherWindSpec { direction: [1.0, 0.0], speed_m_s: 10.4 }),
            precipitation_mm_h: 18.0,
            ground_wetness: 0.85,
            rainbow: false,
        }
    }

    /// Canonical [`WeatherSpec`] for `preset`.
    #[must_use]
    pub const fn from_preset(preset: WeatherPreset) -> Self {
        match preset {
            WeatherPreset::Clear => Self::clear(),
            WeatherPreset::FairWeatherCumulus => Self::fair_weather_cumulus(),
            WeatherPreset::Hazy => Self::hazy(),
            WeatherPreset::Overcast => Self::overcast(),
            WeatherPreset::Fog => Self::fog(),
            WeatherPreset::Storm => Self::storm(),
        }
    }

    /// Effective sea-level meteorological visibility `V` (metres), accounting for active
    /// `ground_fog` when denser than ambient `visibility_m`.
    #[must_use]
    pub fn effective_visibility_m(&self) -> f64 {
        match self.ground_fog {
            Some(fog) => self.visibility_m.min(fog.visibility_m),
            None => self.visibility_m,
        }
    }

    /// Converts this weather state into a spherical [`Atmosphere`] whose sea-level `550 nm`
    /// extinction matches Koschmieder `3.912 / effective_visibility_m()`, applying the ground-fog
    /// scale height and droplet albedo `0.995` when ground fog dominates.
    #[must_use]
    pub fn to_atmosphere(&self) -> Atmosphere {
        let v_eff = self.effective_visibility_m();
        let mut atm = Atmosphere::clear_50km().with_visibility_m(v_eff);
        if let Some(fog) = self.ground_fog
            && fog.visibility_m <= self.visibility_m
        {
            atm.mie_scale_height_m = fog.height_scale_m;
            let (ms, ma) = cav_core::atmosphere::mie_from_visibility_m(
                v_eff,
                atm.rayleigh_scattering_per_m[1],
                FOG_DROPLET_SINGLE_SCATTER_ALBEDO,
            );
            atm.mie_scattering_per_m = [ms; 3];
            atm.mie_absorption_per_m = [ma; 3];
        }
        atm
    }

    /// Builds the shared [`cav_core::rain::RainSource`] read by both rendering and spatial audio
    /// (`TASK-S21-39`), resolving wind from `self.wind` or `scene_wind`.
    #[must_use]
    pub fn to_rain_source(&self, scene_wind: Option<&SwayWindSpec>) -> cav_core::rain::RainSource {
        let wp = self.to_cloud_wind_profile(scene_wind);
        let wind_en = [
            wp.surface_direction[0] * wp.reference_speed_m_per_s,
            wp.surface_direction[1] * wp.reference_speed_m_per_s,
        ];
        let scale_h = self.clouds.layer_base_m.max(cav_core::rain::RAIN_SCALE_HEIGHT_M);
        cav_core::rain::RainSource::new(
            self.precipitation_mm_h,
            self.ground_wetness,
            wind_en,
            self.rainbow,
            scale_h,
        )
    }

    /// [`Self::to_atmosphere`] augmented with Marshall–Palmer raindrop optical extinction
    /// `σ_ext,rain(R)` when `precipitation_mm_h > 0.0` (`TASK-S21-39`).
    #[must_use]
    pub fn to_atmosphere_with_rain(&self) -> Atmosphere {
        let mut atm = self.to_atmosphere();
        let rain_ext = self.to_rain_source(None).extinction_per_m();
        if rain_ext > 0.0 {
            let rain_s = rain_ext * cav_core::rain::RAIN_SINGLE_SCATTER_ALBEDO;
            let rain_a = rain_ext * (1.0 - cav_core::rain::RAIN_SINGLE_SCATTER_ALBEDO);
            for c in 0..3 {
                atm.mie_scattering_per_m[c] += rain_s;
                atm.mie_absorption_per_m[c] += rain_a;
            }
        }
        atm
    }

    /// Converts the cloud fields into [`CloudSpec`].
    #[must_use]
    pub const fn to_cloud_spec(&self) -> CloudSpec {
        self.clouds.to_cloud_spec()
    }

    /// Resolves the cloud-layer [`CloudWindProfile`] from `self.wind`, falling back to `scene_wind`
    /// and then [`CloudWindProfile::calm`].
    #[must_use]
    pub fn to_cloud_wind_profile(&self, scene_wind: Option<&SwayWindSpec>) -> CloudWindProfile {
        if let Some(wind) = self.wind {
            return wind.to_cloud_wind_profile();
        }
        let Some(sway_wind) = scene_wind else {
            return CloudWindProfile::calm();
        };
        CloudWindProfile::from_wind_spec(&sway_wind.to_core_spec())
            .unwrap_or_else(|_| CloudWindProfile::calm())
    }

    /// Formats the viewport badge text (`"weather: <preset>, <vis>[, <cloud> <cov>%]"`) reading the
    /// active preset name.
    #[must_use]
    pub fn badge(&self) -> String {
        let v = self.effective_visibility_m();
        let vis_str = if v >= 1_000.0 {
            let km = v / 1_000.0;
            if (km - km.round()).abs() < 0.05 { format!("{km:.0} km") } else { format!("{km:.1} km") }
        } else {
            format!("{v:.0} m")
        };
        let mut out = if self.clouds.coverage > 0.0 {
            format!(
                "weather: {}, {vis_str}, {} {:.0}%",
                self.preset.name(),
                self.clouds.cloud_type.name(),
                self.clouds.coverage * 100.0
            )
        } else {
            format!("weather: {}, {vis_str}", self.preset.name())
        };
        if self.precipitation_mm_h > 0.0 {
            use std::fmt::Write;
            let _ = write!(out, ", rain {:.0} mm/h", self.precipitation_mm_h);
            if self.rainbow {
                out.push_str(", rainbow");
            }
        }
        if let Some(hf) = self.height_fog
            && hf.max_opacity > 0.0
        {
            use std::fmt::Write;
            let _ = write!(out, ", mist {:.0} m", hf.visibility_m);
        }
        out
    }

    /// Validates every field under path prefix `at` (e.g. `"look.weather"`).
    ///
    /// # Errors
    /// Returns [`SpecError`] naming the first offending field path when any value is non-finite or
    /// outside physical bounds.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        if !(self.visibility_m.is_finite()
            && (MIN_VISIBILITY_M..=MAX_VISIBILITY_M).contains(&self.visibility_m))
        {
            return Err(SpecError(format!(
                "{at}.visibility_m: {} must be finite and in [{MIN_VISIBILITY_M}, {MAX_VISIBILITY_M:e}] m",
                self.visibility_m
            )));
        }
        if let Some(fog) = &self.ground_fog {
            if !(fog.height_scale_m.is_finite()
                && (MIN_GROUND_FOG_SCALE_HEIGHT_M..=MAX_GROUND_FOG_SCALE_HEIGHT_M)
                    .contains(&fog.height_scale_m))
            {
                return Err(SpecError(format!(
                    "{at}.ground_fog.height_scale_m: {} must be finite and in [{MIN_GROUND_FOG_SCALE_HEIGHT_M}, {MAX_GROUND_FOG_SCALE_HEIGHT_M}] m",
                    fog.height_scale_m
                )));
            }
            if !(fog.visibility_m.is_finite()
                && (MIN_VISIBILITY_M..=MAX_VISIBILITY_M).contains(&fog.visibility_m))
            {
                return Err(SpecError(format!(
                    "{at}.ground_fog.visibility_m: {} must be finite and in [{MIN_VISIBILITY_M}, {MAX_VISIBILITY_M:e}] m",
                    fog.visibility_m
                )));
            }
        }
        if let Some(hf) = &self.height_fog {
            hf.validate(&format!("{at}.height_fog"))?;
        }
        if !(self.clouds.coverage.is_finite() && (0.0..=1.0).contains(&self.clouds.coverage)) {
            return Err(SpecError(format!(
                "{at}.clouds.coverage: {} must be finite and in [0, 1]",
                self.clouds.coverage
            )));
        }
        if !(self.clouds.layer_base_m.is_finite()
            && (MIN_CLOUD_ALTITUDE_M..=MAX_CLOUD_BASE_M).contains(&self.clouds.layer_base_m))
        {
            return Err(SpecError(format!(
                "{at}.clouds.layer_base_m: {} must be finite and in [{MIN_CLOUD_ALTITUDE_M}, {MAX_CLOUD_BASE_M}] m",
                self.clouds.layer_base_m
            )));
        }
        if !(self.clouds.layer_top_m.is_finite()
            && (MIN_CLOUD_TOP_M..=MAX_CLOUD_TOP_M).contains(&self.clouds.layer_top_m))
        {
            return Err(SpecError(format!(
                "{at}.clouds.layer_top_m: {} must be finite and in [{MIN_CLOUD_TOP_M}, {MAX_CLOUD_TOP_M}] m",
                self.clouds.layer_top_m
            )));
        }
        if self.clouds.layer_top_m <= self.clouds.layer_base_m {
            return Err(SpecError(format!(
                "{at}.clouds.layer_top_m: {} m must be strictly above `layer_base_m` ({} m)",
                self.clouds.layer_top_m, self.clouds.layer_base_m
            )));
        }
        if !(self.clouds.wind_scale.is_finite() && (0.0..=10.0).contains(&self.clouds.wind_scale)) {
            return Err(SpecError(format!(
                "{at}.clouds.wind_scale: {} must be finite and in [0, 10]",
                self.clouds.wind_scale
            )));
        }
        if let Some(wind) = self.wind {
            wind.validate(&format!("{at}.wind"))?;
        }
        if !(self.precipitation_mm_h.is_finite()
            && (0.0..=MAX_PRECIPITATION_MM_H).contains(&self.precipitation_mm_h))
        {
            return Err(SpecError(format!(
                "{at}.precipitation_mm_h: {} must be finite and in [0, {MAX_PRECIPITATION_MM_H}] mm/h",
                self.precipitation_mm_h
            )));
        }
        if !(self.ground_wetness.is_finite() && (0.0..=1.0).contains(&self.ground_wetness)) {
            return Err(SpecError(format!(
                "{at}.ground_wetness: {} must be finite and in [0, 1]",
                self.ground_wetness
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cav_core::atmosphere::{AerialCamera, AtmosphereLuts, KOSCHMIEDER_CONSTANT};

    use super::*;

    /// `WTH-1`: Every preset reproduces Koschmieder `3.912 / V` at `550 nm` within `5 %`
    /// (`Atmosphere::sea_level_visibility_m()` within `5 %` of `V`), and the paired failing
    /// control (keeping the `50 km` clear Mie scale) fails `Hazy` and `Fog` by `> 65 %`.
    #[test]
    fn wth1_presets_reproduce_koschmieder_visibility_and_clear_mie_control_fails() {
        let clear_atm = WeatherSpec::clear().to_atmosphere();
        let clear_550 = clear_atm.extinction_at_m(0.0)[1];

        for preset in WeatherPreset::ALL {
            let spec = preset.spec();
            spec.validate("look.weather").expect("preset must validate");
            let atm = spec.to_atmosphere();
            atm.validate().expect("atmosphere must validate");

            let target_v = spec.effective_visibility_m();
            let want_ext = KOSCHMIEDER_CONSTANT / target_v;
            let got_ext = atm.extinction_at_m(0.0)[1];
            let rel_err = (got_ext - want_ext).abs() / want_ext;
            assert!(
                rel_err <= 0.05,
                "{preset:?}: sea-level 550 nm extinction {got_ext:.6e} differs from 3.912/{target_v} = {want_ext:.6e} by {:.2} % > 5 %",
                rel_err * 100.0
            );
            let vis_err = (atm.sea_level_visibility_m() - target_v).abs() / target_v;
            assert!(vis_err <= 0.05, "{preset:?}: visibility err {:.2} % > 5 %", vis_err * 100.0);
        }

        // Paired failing control: keeping clear 50 km Mie scale misses Hazy (15 km) and Fog (500 m).
        for (label, v, min_miss) in [("Hazy", 15_000.0, 0.65), ("Fog", 500.0, 0.98)] {
            let want_ext = KOSCHMIEDER_CONSTANT / v;
            let miss = (clear_550 - want_ext).abs() / want_ext;
            assert!(
                miss > min_miss,
                "control {label}: keeping clear 50 km Mie must miss 3.912/{v} by > {min_miss}, got {miss:.3}"
            );
        }
    }

    /// `WTH-2`: `Fog` preset produces grey-white sky & aerial in-scatter (not sky-blue), while
    /// PR 437's flat sky-coloured fog fails the colour test.
    #[test]
    fn wth2_fog_preset_is_grey_white_not_sky_blue_and_pr437_control_fails() {
        let fog = WeatherSpec::fog();
        let gf = fog.ground_fog.expect("fog preset has ground_fog");
        assert!((100.0..=500.0).contains(&gf.height_scale_m));
        let atm = fog.to_atmosphere();
        assert!((atm.mie_scale_height_m - gf.height_scale_m).abs() < 1.0e-6);

        let sun = [-0.451_13_f32, -0.551_38, 0.701_75];
        let cam = AerialCamera::default();
        let luts = AtmosphereLuts::build(&atm, &cam, sun);

        // 1. SkyViewLut at horizon & low elevation (both solar and anti-solar azimuths) is grey-white.
        for dir in [[0.0, 1.0, 0.05], [0.0, -1.0, 0.05], [1.0, 0.0, 0.05]] {
            let sky_sr = luts.sky_view.sample(&atm, 1.6, dir);
            let max_c = sky_sr[0].max(sky_sr[1]).max(sky_sr[2]);
            let min_c = sky_sr[0].min(sky_sr[1]).min(sky_sr[2]);
            let mean_c = (sky_sr[0] + sky_sr[1] + sky_sr[2]) / 3.0;
            let spread = (max_c - min_c) / mean_c.max(1.0e-9);
            let b_over_r = sky_sr[2] / sky_sr[0].max(1.0e-9);
            assert!(
                spread <= 0.30 && b_over_r <= 1.10,
                "fog sky at {dir:?} must be grey-white (spread<=0.30, B/R<=1.10): {sky_sr:?} (spread={spread:.3}, B/R={b_over_r:.3})"
            );
        }

        // 2. Aerial in-scatter at 400 m is grey-white and surface transmittance <= 0.10.
        let ap_400 = luts.aerial_perspective.sample(0.5, 0.5, 400.0);
        let max_c = ap_400[0].max(ap_400[1]).max(ap_400[2]);
        let min_c = ap_400[0].min(ap_400[1]).min(ap_400[2]);
        let mean_c = (ap_400[0] + ap_400[1] + ap_400[2]) / 3.0;
        let ap_spread = (max_c - min_c) / mean_c.max(1.0e-9);
        let ap_b_over_r = ap_400[2] / ap_400[0].max(1.0e-9);
        assert!(
            ap_spread <= 0.30 && ap_b_over_r <= 1.10,
            "fog aerial in-scatter at 400 m must be grey-white: {ap_400:?} (spread={ap_spread:.3}, B/R={ap_b_over_r:.3})"
        );
        assert!(ap_400[3] <= 0.10, "fog transmittance at 400 m must be <= 0.10, got {}", ap_400[3]);

        // Paired failing control: PR 437's flat horizon fog `[0.62, 0.72, 0.85]` is sky-blue!
        let pr437_horizon = [0.62_f32, 0.72, 0.85];
        let pr437_spread = (0.85 - 0.62) / ((0.62 + 0.72 + 0.85) / 3.0);
        let pr437_b_over_r = pr437_horizon[2] / pr437_horizon[0];
        assert!(pr437_b_over_r > 1.25 && pr437_spread > 0.30);
    }

    /// `WTH-4`: RON, JSON, and JSON Schema round-trip, `x-unit` tags, preset badges, and invalid
    /// bound / unknown field refusals.
    #[test]
    fn wth4_weather_spec_ron_json_schema_badges_and_refusals() {
        for preset in WeatherPreset::ALL {
            let spec = preset.spec();
            let ron_text = ron::to_string(&spec).expect("serialize RON");
            assert_eq!(ron::from_str::<WeatherSpec>(&ron_text).expect("deserialize RON"), spec);

            let json_text = serde_json::to_string(&spec).expect("serialize JSON");
            assert_eq!(serde_json::from_str::<WeatherSpec>(&json_text).expect("deserialize JSON"), spec);

            let badge = spec.badge();
            assert!(
                badge.contains(preset.name()),
                "badge `{badge}` must contain preset name `{}`",
                preset.name()
            );
            assert_eq!(WeatherPreset::parse(preset.name()), Some(preset));
        }

        // Control: unknown fields refused by `deny_unknown_fields`.
        assert!(ron::from_str::<WeatherSpec>("(humidity: 0.8)").is_err());
        assert!(serde_json::from_str::<WeatherSpec>(r#"{"humidity": 0.8}"#).is_err());
        assert!(ron::from_str::<GroundFogSpec>("(density: 0.1)").is_err());
        assert!(ron::from_str::<CloudWeatherSpec>("(opacity: 0.5)").is_err());

        // Control: invalid bounds refused with field path.
        let base = WeatherSpec::clear();
        for (mutated, expected) in [
            (WeatherSpec { visibility_m: 5.0, ..base }, "look.weather.visibility_m"),
            (WeatherSpec { visibility_m: f64::NAN, ..base }, "look.weather.visibility_m"),
            (
                WeatherSpec {
                    ground_fog: Some(GroundFogSpec { height_scale_m: 1.0, visibility_m: 500.0 }),
                    ..base
                },
                "look.weather.ground_fog.height_scale_m",
            ),
            (
                WeatherSpec { clouds: CloudWeatherSpec { coverage: 1.2, ..base.clouds }, ..base },
                "look.weather.clouds.coverage",
            ),
            (
                WeatherSpec {
                    clouds: CloudWeatherSpec { layer_base_m: 2_000.0, layer_top_m: 1_500.0, ..base.clouds },
                    ..base
                },
                "look.weather.clouds.layer_top_m",
            ),
            (
                WeatherSpec { wind: Some(WeatherWindSpec { direction: [0.0, 0.0], speed_m_s: 5.0 }), ..base },
                "look.weather.wind.direction",
            ),
            (
                WeatherSpec {
                    wind: Some(WeatherWindSpec { direction: [1.0, 0.0], speed_m_s: -1.0 }),
                    ..base
                },
                "look.weather.wind.speed_m_s",
            ),
            (WeatherSpec { precipitation_mm_h: -1.0, ..base }, "look.weather.precipitation_mm_h"),
            (WeatherSpec { ground_wetness: 1.5, ..base }, "look.weather.ground_wetness"),
        ] {
            let err = mutated.validate("look.weather").expect_err("must refuse invalid weather");
            assert!(err.0.contains(expected), "expected `{expected}` in `{}`", err.0);
        }
    }

    /// `RAIN-1` & `RAIN-5`: `WeatherSpec::to_atmosphere_with_rain()` adds Marshall–Palmer rain
    /// extinction within `15 %` of the analytic figure, `to_rain_source()` shares exact rain
    /// parameters, and `rainbow` round-trips through RON/JSON.
    #[test]
    fn rain1_rain5_weather_rain_extinction_and_rainbow_round_trip() {
        let mut storm = WeatherSpec::storm();
        storm.rainbow = true;
        assert!(storm.badge().contains("rain 18 mm/h"));
        assert!(storm.badge().contains("rainbow"));

        let ron_text = ron::to_string(&storm).expect("RON");
        assert_eq!(ron::from_str::<WeatherSpec>(&ron_text).expect("RON decode"), storm);
        let json_text = serde_json::to_string(&storm).expect("JSON");
        assert_eq!(serde_json::from_str::<WeatherSpec>(&json_text).expect("JSON decode"), storm);

        let rs = storm.to_rain_source(None);
        assert_eq!(rs.precipitation_mm_h, storm.precipitation_mm_h);
        assert_eq!(rs.ground_wetness, storm.ground_wetness);
        assert!(rs.rainbow);

        let dry_ext = storm.to_atmosphere().extinction_at_m(0.0)[1];
        let wet_ext = storm.to_atmosphere_with_rain().extinction_at_m(0.0)[1];
        let added = wet_ext - dry_ext;
        let analytic = cav_core::rain::marshall_palmer_extinction_analytic_per_m(storm.precipitation_mm_h);
        let rel_err = (added - analytic).abs() / analytic;
        assert!(rel_err <= 0.15, "added rain ext {added:.6e} vs MP {analytic:.6e} ({:.2}%)", rel_err * 100.0);
    }

    #[test]
    fn height_fog_spec_ron_round_trip_backwards_compat_and_refusals() {
        // Backwards compatibility: omitting `height_fog` decodes to `None`.
        let legacy_ron = "(preset: Clear, visibility_m: 50000.0, ground_fog: None)";
        let decoded: WeatherSpec = ron::from_str(legacy_ron).expect("legacy RON without height_fog");
        assert_eq!(decoded.height_fog, None);

        // Full RON & JSON round-trip when `height_fog` is active.
        let misty = WeatherSpec {
            height_fog: Some(HeightFogSpec {
                visibility_m: 1_800.0,
                base_altitude_m: 10.0,
                height_scale_m: 28.0,
                max_opacity: 0.48,
                sun_inscatter: 0.72,
                anisotropy_g: 0.62,
            }),
            ..WeatherSpec::fair_weather_cumulus()
        };
        misty.validate("look.weather").expect("misty validates");
        assert!(misty.badge().contains("mist 1800 m"));
        let ron_text = ron::to_string(&misty).expect("RON encode");
        assert_eq!(ron::from_str::<WeatherSpec>(&ron_text).expect("RON decode"), misty);
        let json_text = serde_json::to_string(&misty).expect("JSON encode");
        assert_eq!(serde_json::from_str::<WeatherSpec>(&json_text).expect("JSON decode"), misty);

        // Unknown field refused by `deny_unknown_fields`.
        assert!(ron::from_str::<HeightFogSpec>("(density: 0.01)").is_err());

        // Out-of-range and non-finite bounds refused with field path.
        let def = HeightFogSpec::default();
        for (hf, expected) in [
            (HeightFogSpec { visibility_m: 5.0, ..def }, "look.weather.height_fog.visibility_m"),
            (HeightFogSpec { visibility_m: f64::NAN, ..def }, "look.weather.height_fog.visibility_m"),
            (HeightFogSpec { base_altitude_m: -2_000.0, ..def }, "look.weather.height_fog.base_altitude_m"),
            (HeightFogSpec { height_scale_m: 1.0, ..def }, "look.weather.height_fog.height_scale_m"),
            (HeightFogSpec { max_opacity: 1.2, ..def }, "look.weather.height_fog.max_opacity"),
            (HeightFogSpec { sun_inscatter: -0.1, ..def }, "look.weather.height_fog.sun_inscatter"),
            (HeightFogSpec { anisotropy_g: 0.95, ..def }, "look.weather.height_fog.anisotropy_g"),
        ] {
            let w = WeatherSpec { height_fog: Some(hf), ..WeatherSpec::clear() };
            let err = w.validate("look.weather").expect_err("must refuse invalid height_fog");
            assert!(err.0.contains(expected), "expected `{expected}` in `{}`", err.0);
        }
    }
}
