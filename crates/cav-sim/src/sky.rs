//! Sky, clock, site, weather, cloud-rung, sun-glare, and white-balance data on [`crate::look::LookSpec`]
//! (`TASK-S21-41`, `docs/research/atmosphere.md` §10).
//!
//! [`SkySpec`] is the single authorable sky record stored optionally on a beauty look (`look.sky_spec`).
//! Its UTC date, UTC time, and geographic observer site drive [`cav_core::sky::SkyClock`] so the
//! renderer's Sun, Moon, stars, Milky Way, daylight, and photometric pre-exposure stay coupled to
//! real astronomical geometry, while `weather`, `cloud_rung`, `sun_glare`, and `white_balance`
//! select the atmosphere, fog, precipitation, cloud tier, solar disc bloom, and illuminant reference.
//!
//! As with every beauty layer on [`crate::look::LookSpec`], a data look refuses any `sky_spec`
//! (`LookError::SkyOnDataLook`).

use cav_core::sky::{JulianDate, Site, SkyClock, SkyState};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::look::{DEFAULT_SUN_GLARE, MAX_BLOOM_STRENGTH, SolarSpec, WhiteBalanceSpec};
use crate::weather::{WeatherPreset, WeatherSpec};

/// Default calendar year (`2026`, vernal equinox benchmark year).
pub const DEFAULT_SKY_YEAR: i32 = 2026;
/// Default calendar month (`3`, March).
pub const DEFAULT_SKY_MONTH: u8 = 3;
/// Default calendar day (`21`, equinox day).
pub const DEFAULT_SKY_DAY: u8 = 21;
/// Minimum allowed Gregorian year in [`SkyDateSpec`].
pub const MIN_SKY_YEAR: i32 = -4000;
/// Maximum allowed Gregorian year in [`SkyDateSpec`].
pub const MAX_SKY_YEAR: i32 = 4000;

const fn default_sky_year() -> i32 {
    DEFAULT_SKY_YEAR
}
const fn default_sky_month() -> u8 {
    DEFAULT_SKY_MONTH
}
const fn default_sky_day() -> u8 {
    DEFAULT_SKY_DAY
}
const fn default_sun_glare() -> f32 {
    DEFAULT_SUN_GLARE
}
const fn is_false(v: &bool) -> bool {
    !*v
}

/// Returns the number of days in `month` (`1..=12`) of proleptic Gregorian `year`.
#[must_use]
pub const fn days_in_month(year: i32, month: u8) -> u8 {
    let leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Named time-of-day presets for [`SkySpec`] (`docs/research/atmosphere.md` §10).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum TimeOfDayPreset {
    /// Early sunrise (`06:18 UTC` on `2026-03-21` at Beecroft, low eastern sun near `+1.5°`).
    Dawn,
    /// Clear morning (`09:15 UTC`, sun around `+27°` altitude).
    Morning,
    /// Solar noon (`12:12 UTC`, peak equinox elevation around `+38°` at Oxford).
    #[default]
    Midday,
    /// Golden-hour sunset (`18:00 UTC`, low western sun around `+2.5°`).
    Sunset,
    /// Civil/nautical dusk twilight (`18:45 UTC`, sun around `-5°` below horizon).
    Dusk,
    /// Astronomical midnight (`00:00 UTC`, sun well below `-18°`, Moon and stars visible).
    Midnight,
    /// Custom UTC date/time edited directly by the user.
    Custom,
}

impl TimeOfDayPreset {
    /// The six named time-of-day presets used in UI buttons and 6-time sweeps.
    pub const ALL: [Self; 6] =
        [Self::Dawn, Self::Morning, Self::Midday, Self::Sunset, Self::Dusk, Self::Midnight];

    /// Short display title used on UI buttons and console feedback.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Dawn => "Dawn",
            Self::Morning => "Morning",
            Self::Midday => "Midday",
            Self::Sunset => "Sunset",
            Self::Dusk => "Dusk",
            Self::Midnight => "Midnight",
            Self::Custom => "Custom",
        }
    }

    /// Lowercase canonical identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dawn => "dawn",
            Self::Morning => "morning",
            Self::Midday => "midday",
            Self::Sunset => "sunset",
            Self::Dusk => "dusk",
            Self::Midnight => "midnight",
            Self::Custom => "custom",
        }
    }

    /// Parses a time-of-day preset name (accepting common aliases such as `sunrise` and `night`).
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        let norm: String = word
            .trim()
            .chars()
            .filter(|c| !matches!(c, ' ' | '-' | '_'))
            .flat_map(char::to_lowercase)
            .collect();
        match norm.as_str() {
            "dawn" | "sunrise" => Some(Self::Dawn),
            "morning" => Some(Self::Morning),
            "midday" | "noon" => Some(Self::Midday),
            "sunset" => Some(Self::Sunset),
            "dusk" | "twilight" => Some(Self::Dusk),
            "midnight" | "night" => Some(Self::Midnight),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }

    /// Canonical UTC time-of-day `(hour, minute, second)` for this preset.
    #[must_use]
    pub const fn utc_time(self) -> SkyTimeSpec {
        match self {
            Self::Dawn => SkyTimeSpec { hour: 6, minute: 18, second: 0.0 },
            Self::Morning => SkyTimeSpec { hour: 9, minute: 15, second: 0.0 },
            Self::Midday | Self::Custom => SkyTimeSpec { hour: 12, minute: 12, second: 0.0 },
            Self::Sunset => SkyTimeSpec { hour: 18, minute: 0, second: 0.0 },
            Self::Dusk => SkyTimeSpec { hour: 18, minute: 45, second: 0.0 },
            Self::Midnight => SkyTimeSpec { hour: 0, minute: 0, second: 0.0 },
        }
    }
}

/// UTC calendar date in the proleptic Gregorian calendar (`docs/research/atmosphere.md` §3.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SkyDateSpec {
    /// Proleptic Gregorian year (`-4000..=4000`, default `2026`).
    #[serde(default = "default_sky_year")]
    #[schemars(range(min = -4000, max = 4000), extend("x-unit" = "year"))]
    pub year: i32,
    /// Calendar month (`1..=12`, default `3`).
    #[serde(default = "default_sky_month")]
    #[schemars(range(min = 1, max = 12), extend("x-unit" = "month"))]
    pub month: u8,
    /// Day of month (`1..=31`, valid for `year`/`month`, default `21`).
    #[serde(default = "default_sky_day")]
    #[schemars(range(min = 1, max = 31), extend("x-unit" = "day"))]
    pub day: u8,
}

impl Default for SkyDateSpec {
    fn default() -> Self {
        Self::EQUINOX_2026
    }
}

impl SkyDateSpec {
    /// Vernal equinox benchmark date (`2026-03-21`).
    pub const EQUINOX_2026: Self = Self { year: 2026, month: 3, day: 21 };

    /// Validates date fields under path prefix `at`.
    fn validate(&self, at: &str) -> Result<(), String> {
        if !(MIN_SKY_YEAR..=MAX_SKY_YEAR).contains(&self.year) {
            return Err(format!("{at}.year: {} must be in {MIN_SKY_YEAR}..={MAX_SKY_YEAR}", self.year));
        }
        if !(1..=12).contains(&self.month) {
            return Err(format!("{at}.month: {} must be in 1..=12", self.month));
        }
        let max_day = days_in_month(self.year, self.month);
        if !(1..=max_day).contains(&self.day) {
            return Err(format!(
                "{at}.day: {} must be in 1..={max_day} for {:04}-{:02}",
                self.day, self.year, self.month
            ));
        }
        Ok(())
    }
}

/// UTC wall-clock time of day (`hour`, `minute`, `second`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SkyTimeSpec {
    /// Hour in UTC (`0..=23`).
    #[schemars(range(min = 0, max = 23), extend("x-unit" = "h"))]
    pub hour: u8,
    /// Minute within the hour (`0..=59`).
    #[schemars(range(min = 0, max = 59), extend("x-unit" = "min"))]
    pub minute: u8,
    /// Second within the minute (`0.0..60.0`).
    #[schemars(range(min = 0.0, max = 59.999999), extend("x-unit" = "s"))]
    pub second: f64,
}

impl Default for SkyTimeSpec {
    fn default() -> Self {
        TimeOfDayPreset::Midday.utc_time()
    }
}

impl SkyTimeSpec {
    /// Validates UTC time fields under path prefix `at`.
    fn validate(&self, at: &str) -> Result<(), String> {
        if self.hour > 23 {
            return Err(format!("{at}.hour: {} must be in 0..=23", self.hour));
        }
        if self.minute > 59 {
            return Err(format!("{at}.minute: {} must be in 0..=59", self.minute));
        }
        if !self.second.is_finite() || !(0.0..60.0).contains(&self.second) {
            return Err(format!("{at}.second: {} must be finite and in 0..60 s", self.second));
        }
        Ok(())
    }
}

/// Geographic observer site driving [`SkyClock`] (`docs/research/atmosphere.md` §3.1).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SiteSpec {
    /// Geodetic latitude in degrees north (`-90..=+90`).
    #[schemars(range(min = -90.0, max = 90.0), extend("x-unit" = "deg"))]
    pub latitude_deg: f64,
    /// Geodetic longitude in degrees east (`-180..=+180`).
    #[schemars(range(min = -180.0, max = 180.0), extend("x-unit" = "deg"))]
    pub longitude_deg: f64,
    /// Elevation above the reference ellipsoid in metres (`-500..=100 000`).
    #[schemars(range(min = -500.0, max = 100_000.0), extend("x-unit" = "m"))]
    pub elevation_m: f64,
}

impl Default for SiteSpec {
    fn default() -> Self {
        Self::BEECROFT
    }
}

impl SiteSpec {
    /// Default Oxford Beecroft site (`51.76° N, -1.26° E, 60 m`).
    pub const BEECROFT: Self = Self {
        latitude_deg: Site::BEECROFT.latitude_deg,
        longitude_deg: Site::BEECROFT.longitude_deg,
        elevation_m: Site::BEECROFT.height_m,
    };

    /// Converts into [`cav_core::sky::Site`].
    #[must_use]
    pub const fn to_core(self) -> Site {
        Site {
            latitude_deg: self.latitude_deg,
            longitude_deg: self.longitude_deg,
            height_m: self.elevation_m,
        }
    }

    fn validate(&self, at: &str) -> Result<(), String> {
        if !self.latitude_deg.is_finite() || !(-90.0..=90.0).contains(&self.latitude_deg) {
            return Err(format!(
                "{at}.latitude_deg: {} must be finite and in -90..=90 deg",
                self.latitude_deg
            ));
        }
        if !self.longitude_deg.is_finite() || !(-180.0..=180.0).contains(&self.longitude_deg) {
            return Err(format!(
                "{at}.longitude_deg: {} must be finite and in -180..=180 deg",
                self.longitude_deg
            ));
        }
        if !self.elevation_m.is_finite() || !(-500.0..=100_000.0).contains(&self.elevation_m) {
            return Err(format!(
                "{at}.elevation_m: {} must be finite and in -500..=100000 m",
                self.elevation_m
            ));
        }
        Ok(())
    }
}

/// Cloud rendering tier selected from the sky specification (`docs/research/atmosphere.md` §§6, 10).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum CloudRungSpec {
    /// Clouds disabled.
    Off,
    /// Rung C1: quantized 2-D cloud shell on the sky dome with ground shadows.
    C1,
    /// Rung C2: half-resolution volumetric 3-D cloud march.
    #[default]
    C2,
    /// Rung C2 cached onto a 2-D equatorial/horizon sky dome (`CloudDome`).
    Dome,
}

impl CloudRungSpec {
    /// All cloud rung variants in panel order.
    pub const ALL: [Self; 4] = [Self::Off, Self::C1, Self::C2, Self::Dome];

    /// Display label used in buttons and badges.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::C1 => "C1",
            Self::C2 => "C2",
            Self::Dome => "Dome",
        }
    }

    /// Lowercase name accepted by console commands.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::C1 => "c1",
            Self::C2 => "c2",
            Self::Dome => "dome",
        }
    }

    /// Parses a cloud rung name (case-insensitive).
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "c1" | "shell" => Some(Self::C1),
            "c2" | "volumetric" => Some(Self::C2),
            "dome" | "clouddome" => Some(Self::Dome),
            _ => None,
        }
    }
}

/// Complete sky, weather, clock, cloud-rung, sun-glare, and white-balance record on [`crate::look::LookSpec`]
/// (`TASK-S21-41`, `docs/research/atmosphere.md` §10).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SkySpec {
    /// Selected time-of-day preset (or `Custom` when UTC date/time are edited manually).
    pub tod: TimeOfDayPreset,
    /// UTC calendar date (`year`, `month`, `day`).
    pub date: SkyDateSpec,
    /// UTC wall-clock time (`hour`, `minute`, `second`).
    pub time: SkyTimeSpec,
    /// Geographic observer site (`latitude_deg`, `longitude_deg`, `elevation_m`).
    pub site: SiteSpec,
    /// Atmospheric medium, ground fog, cloud layer, wind, and precipitation state.
    pub weather: WeatherSpec,
    /// Cloud rendering tier (`Off`, `C1`, `C2`, or `Dome`).
    pub cloud_rung: CloudRungSpec,
    /// Separate linear bloom mix factor for the Sun disc (`0.0..=0.25`; default `0.003`).
    #[serde(default = "default_sun_glare")]
    #[schemars(range(min = 0.0, max = 0.25), extend("x-unit" = "1"))]
    pub sun_glare: f32,
    /// White-balance illuminant reference (`None` or `SunZenith`).
    pub white_balance: WhiteBalanceSpec,
    /// When `true`, an existing scene-level `look.solar` is preserved (used when `sky_spec` is
    /// seeded solely for weather, cloud rung, glare, or white-balance edits). Explicit clock,
    /// time-of-day, or site edits clear this flag so `SkyClock` drives solar/lunar angles.
    #[serde(default, skip_serializing_if = "is_false")]
    pub preserve_solar: bool,
}

impl Default for SkySpec {
    fn default() -> Self {
        Self::from_presets(TimeOfDayPreset::Midday, WeatherPreset::Clear)
    }
}

impl SkySpec {
    /// Builds a canonical sky configuration from a time-of-day preset and weather preset.
    #[must_use]
    pub const fn from_presets(tod: TimeOfDayPreset, weather_preset: WeatherPreset) -> Self {
        Self {
            tod,
            date: SkyDateSpec::EQUINOX_2026,
            time: tod.utc_time(),
            site: SiteSpec::BEECROFT,
            weather: WeatherSpec::from_preset(weather_preset),
            cloud_rung: CloudRungSpec::C2,
            sun_glare: DEFAULT_SUN_GLARE,
            white_balance: WhiteBalanceSpec::None,
            preserve_solar: false,
        }
    }

    /// Seeds a [`SkySpec`] from `look`, preserving scene-level `weather`, `clouds`, and
    /// `solar` (`preserve_solar = look.solar.is_some()`) when `look.sky_spec` is not yet set.
    #[must_use]
    pub const fn seed_from_look(look: &crate::look::LookSpec) -> Self {
        if let Some(s) = look.sky_spec {
            return s;
        }
        let mut base = Self::from_presets(TimeOfDayPreset::Midday, WeatherPreset::Clear);
        if let Some(w) = look.weather {
            base.weather = w;
        }
        if !look.clouds {
            base.cloud_rung = CloudRungSpec::Off;
        }
        base.preserve_solar = look.solar.is_some();
        base
    }

    /// Returns a copy with `tod` updated and `time` synchronised to that preset's UTC time (when not
    /// `TimeOfDayPreset::Custom`), clearing [`Self::preserve_solar`] so the astronomical clock
    /// drives solar/lunar positions.
    #[must_use]
    pub const fn with_tod(mut self, tod: TimeOfDayPreset) -> Self {
        self.tod = tod;
        if !matches!(tod, TimeOfDayPreset::Custom) {
            self.time = tod.utc_time();
        }
        self.preserve_solar = false;
        self
    }

    /// Returns a copy with `weather` replaced by `preset.spec()`.
    #[must_use]
    pub const fn with_weather_preset(mut self, preset: WeatherPreset) -> Self {
        self.weather = preset.spec();
        self
    }

    /// Returns the UTC instant as a two-part [`JulianDate`].
    #[must_use]
    pub fn julian_date(&self) -> JulianDate {
        JulianDate::from_utc(
            self.date.year,
            u32::from(self.date.month),
            u32::from(self.date.day),
            u32::from(self.time.hour),
            u32::from(self.time.minute),
            self.time.second,
        )
    }

    /// Returns the pure [`SkyClock`] for this spec's site and UTC instant.
    #[must_use]
    pub fn clock(&self) -> SkyClock {
        SkyClock::new(self.site.to_core(), self.julian_date())
    }

    /// Computes solar and lunar positions and lunar phase from [`Self::clock`].
    #[must_use]
    pub fn sky_state(&self) -> SkyState {
        self.clock().state()
    }

    /// Converts the clock's astronomical state into [`SolarSpec`] for lighting, twilight, and Moon
    /// rendering.
    #[must_use]
    pub fn to_solar_spec(&self) -> SolarSpec {
        let state = self.sky_state();
        let half_phase = (180.0 - state.moon.elongation_rad.to_degrees()).clamp(0.0, 180.0);
        let moon_phase_deg = if state.moon.waxing { half_phase } else { 360.0 - half_phase };
        SolarSpec {
            sun_altitude_deg: state.sun.altitude_deg.clamp(-90.0, 90.0) as f32,
            sun_azimuth_deg: state.sun.azimuth_deg.rem_euclid(360.0) as f32,
            moon_enabled: state.moon.illuminated_fraction > 1.0e-4,
            moon_altitude_deg: state.moon.position.altitude_deg.clamp(-90.0, 90.0) as f32,
            moon_azimuth_deg: state.moon.position.azimuth_deg.rem_euclid(360.0) as f32,
            moon_phase_deg: (moon_phase_deg.rem_euclid(360.0)) as f32,
        }
    }

    /// Validates all fields of `self` under path prefix `at` (e.g. `"look.sky_spec"`).
    ///
    /// # Errors
    /// Returns a human-readable error naming the offending field when any range or invariant fails.
    pub fn validate(&self, at: &str) -> Result<(), String> {
        self.date.validate(&format!("{at}.date"))?;
        self.time.validate(&format!("{at}.time"))?;
        self.site.validate(&format!("{at}.site"))?;
        self.weather.validate(&format!("{at}.weather")).map_err(|e| e.0)?;
        if !self.sun_glare.is_finite() || !(0.0..=MAX_BLOOM_STRENGTH).contains(&self.sun_glare) {
            return Err(format!(
                "{at}.sun_glare: {} must be finite and in 0..={MAX_BLOOM_STRENGTH}",
                self.sun_glare
            ));
        }
        Ok(())
    }

    /// Short human-readable summary used in look badges and inspector notes.
    #[must_use]
    pub fn badge(&self) -> String {
        format!(
            "{} ({:04}-{:02}-{:02} {:02}:{:02}Z), {}, clouds {}",
            self.tod.name(),
            self.date.year,
            self.date.month,
            self.date.day,
            self.time.hour,
            self.time.minute,
            self.weather.preset.name(),
            self.cloud_rung.label(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SceneSpec;
    use crate::look::{LookControl, LookError, LookSpec};

    #[test]
    fn six_tod_presets_span_sunrise_day_twilight_and_night() {
        let state = |tod: TimeOfDayPreset| SkySpec::from_presets(tod, WeatherPreset::Clear).sky_state();
        let dawn = state(TimeOfDayPreset::Dawn);
        let morning = state(TimeOfDayPreset::Morning);
        let midday = state(TimeOfDayPreset::Midday);
        let sunset = state(TimeOfDayPreset::Sunset);
        let dusk = state(TimeOfDayPreset::Dusk);
        let midnight = state(TimeOfDayPreset::Midnight);

        assert!((dawn.sun.altitude_deg - 1.5).abs() < 3.0, "dawn sun alt: {}", dawn.sun.altitude_deg);
        assert!(
            morning.sun.altitude_deg > 20.0 && morning.sun.altitude_deg < midday.sun.altitude_deg,
            "morning {} < midday {}",
            morning.sun.altitude_deg,
            midday.sun.altitude_deg
        );
        assert!(midday.sun.altitude_deg > 35.0, "midday sun alt: {}", midday.sun.altitude_deg);
        assert!((sunset.sun.altitude_deg - 2.0).abs() < 3.0, "sunset sun alt: {}", sunset.sun.altitude_deg);
        assert!(
            dusk.sun.altitude_deg < -1.0 && dusk.sun.altitude_deg > -12.0,
            "dusk sun alt: {}",
            dusk.sun.altitude_deg
        );
        assert!(midnight.sun.altitude_deg < -18.0, "midnight sun alt: {}", midnight.sun.altitude_deg);
    }

    #[test]
    fn sky_spec_round_trips_through_ron_json_schema_and_path_edits() {
        for tod in TimeOfDayPreset::ALL {
            for weather in WeatherPreset::ALL {
                for rung in CloudRungSpec::ALL {
                    let sky = SkySpec {
                        cloud_rung: rung,
                        sun_glare: 0.01,
                        white_balance: WhiteBalanceSpec::SunZenith,
                        ..SkySpec::from_presets(tod, weather)
                    };
                    let look = LookSpec { sky_spec: Some(sky), ..LookSpec::beauty() };
                    look.validate().expect("valid beauty look with sky_spec");

                    let ron_text = ron::to_string(&look).expect("serialise look RON");
                    assert_eq!(ron::from_str::<LookSpec>(&ron_text).expect("parse look RON"), look);
                    let json_text = serde_json::to_string(&look).expect("serialise look JSON");
                    assert_eq!(serde_json::from_str::<LookSpec>(&json_text).expect("parse look JSON"), look);
                }
            }
        }

        // Every numeric/vector field in SceneSpec schema (including SkySpec & sub-structs) carries x-unit.
        let root = SceneSpec::schema();
        assert_eq!(crate::paths::fields_without_a_unit(&root), Vec::<String>::new());
        assert_eq!(root["$defs"]["SkySpec"]["properties"]["sun_glare"]["x-unit"], "1");
        assert_eq!(root["$defs"]["SkyDateSpec"]["properties"]["year"]["x-unit"], "year");
        assert_eq!(root["$defs"]["SkyDateSpec"]["properties"]["month"]["x-unit"], "month");
        assert_eq!(root["$defs"]["SkyDateSpec"]["properties"]["day"]["x-unit"], "day");
        assert_eq!(root["$defs"]["SkyTimeSpec"]["properties"]["hour"]["x-unit"], "h");
        assert_eq!(root["$defs"]["SkyTimeSpec"]["properties"]["minute"]["x-unit"], "min");
        assert_eq!(root["$defs"]["SkyTimeSpec"]["properties"]["second"]["x-unit"], "s");
        assert_eq!(root["$defs"]["SiteSpec"]["properties"]["latitude_deg"]["x-unit"], "deg");
        assert_eq!(root["$defs"]["SiteSpec"]["properties"]["longitude_deg"]["x-unit"], "deg");
        assert_eq!(root["$defs"]["SiteSpec"]["properties"]["elevation_m"]["x-unit"], "m");

        // Every SkySpec leaf round-trips cleanly via SceneSpec::edited.
        let mut scene = SceneSpec::room();
        scene.look = LookSpec { sky_spec: Some(SkySpec::default()), ..LookSpec::beauty() };
        assert_eq!(scene.validate(), Ok(()));
        for (path, val) in [
            ("look.sky_spec.tod", serde_json::json!("Sunset")),
            ("look.sky_spec.date.year", serde_json::json!(2025)),
            ("look.sky_spec.date.month", serde_json::json!(6)),
            ("look.sky_spec.date.day", serde_json::json!(22)),
            ("look.sky_spec.time.hour", serde_json::json!(19)),
            ("look.sky_spec.time.minute", serde_json::json!(30)),
            ("look.sky_spec.time.second", serde_json::json!(15.5)),
            ("look.sky_spec.site.latitude_deg", serde_json::json!(45.0)),
            ("look.sky_spec.site.longitude_deg", serde_json::json!(10.5)),
            ("look.sky_spec.site.elevation_m", serde_json::json!(1200.0)),
            ("look.sky_spec.weather.visibility_m", serde_json::json!(8000.0)),
            ("look.sky_spec.cloud_rung", serde_json::json!("Dome")),
            ("look.sky_spec.sun_glare", serde_json::json!(0.02)),
            ("look.sky_spec.white_balance", serde_json::json!("SunZenith")),
        ] {
            let (edited, prev) = scene.edited(path, &val).unwrap_or_else(|e| panic!("{path}: {e}"));
            assert_ne!(edited, scene, "{path} must mutate scene");
            let (restored, _) = edited.edited(path, &prev).unwrap();
            assert_eq!(restored, scene, "{path} must round-trip");
        }
    }

    #[test]
    fn sky_spec_data_look_refusal_and_range_errors() {
        let bad = LookSpec { sky_spec: Some(SkySpec::default()), ..LookSpec::data() };
        assert_eq!(bad.validate(), Err(LookError::SkyOnDataLook));
        assert!(bad.validate_at("look").unwrap_err().contains("look.sky_spec"));

        let mut bad_scene = SceneSpec::room();
        bad_scene.look = bad;
        assert!(bad_scene.validate().unwrap_err().0.contains("look.sky_spec"));

        // Both top-level `look.sky_spec` and sub-paths `look.sky_spec.*` on a `Data` look refuse
        // with `LookError::SkyOnDataLook`.
        let sky_err = LookError::SkyOnDataLook.to_string();
        for (path, val) in [
            ("look.sky_spec", serde_json::json!(SkySpec::default())),
            ("look.sky_spec.sun_glare", serde_json::json!(0.02)),
            ("look.sky_spec.tod", serde_json::json!("Sunset")),
        ] {
            let err = SceneSpec::room().edited(path, &val).expect_err("data look refuses sky_spec edit");
            assert!(
                err.contains("look.sky_spec") && err.contains(&sky_err),
                "unexpected error for `{path}`: {err}"
            );
        }

        // Paired failing control: `AcceptSkyOnDataLook` accepts it without error.
        assert_eq!(bad.validate_with_control(LookControl::AcceptSkyOnDataLook), Ok(()));

        // Unknown fields are rejected by `deny_unknown_fields`.
        assert!(ron::from_str::<SkySpec>("(unknown_field: 1)").is_err());
        assert!(serde_json::from_str::<SkySpec>(r#"{"unknown_field": 1}"#).is_err());

        // Range checks reject invalid dates, times, sites, and sun_glare.
        assert!(matches!(
            LookSpec {
                sky_spec: Some(SkySpec {
                    date: SkyDateSpec { year: 2026, month: 2, day: 29 },
                    ..SkySpec::default()
                }),
                ..LookSpec::beauty()
            }
            .validate(),
            Err(LookError::InvalidSky(_))
        ));
        assert!(matches!(
            LookSpec {
                sky_spec: Some(SkySpec {
                    time: SkyTimeSpec { hour: 24, minute: 0, second: 0.0 },
                    ..SkySpec::default()
                }),
                ..LookSpec::beauty()
            }
            .validate(),
            Err(LookError::InvalidSky(_))
        ));
        assert!(matches!(
            LookSpec {
                sky_spec: Some(SkySpec {
                    site: SiteSpec { latitude_deg: 95.0, ..SiteSpec::BEECROFT },
                    ..SkySpec::default()
                }),
                ..LookSpec::beauty()
            }
            .validate(),
            Err(LookError::InvalidSky(_))
        ));
        assert!(matches!(
            LookSpec {
                sky_spec: Some(SkySpec { sun_glare: 0.5, ..SkySpec::default() }),
                ..LookSpec::beauty()
            }
            .validate(),
            Err(LookError::InvalidSky(_))
        ));
    }

    #[test]
    fn all_library_and_dev_scenes_remain_compatible() {
        for entry in crate::LIBRARY {
            let scene = SceneSpec::from_ron(entry.ron)
                .unwrap_or_else(|e| panic!("library scene `{}` failed parse: {e}", entry.name));
            scene
                .validate()
                .unwrap_or_else(|e| panic!("library scene `{}` failed validate: {e}", entry.name));
        }
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let dev_dir = manifest_dir.join("../../scenes/dev");
        if dev_dir.exists() {
            for item in std::fs::read_dir(&dev_dir).expect("read scenes/dev") {
                let path = item.expect("dir entry").path();
                if path.extension().and_then(|s| s.to_str()) == Some("ron") {
                    let ron_text = std::fs::read_to_string(&path).expect("read dev ron");
                    let scene = SceneSpec::from_ron(&ron_text)
                        .unwrap_or_else(|e| panic!("dev scene `{}` failed parse: {e}", path.display()));
                    scene
                        .validate()
                        .unwrap_or_else(|e| panic!("dev scene `{}` failed validate: {e}", path.display()));
                }
            }
        }
    }

    cav_validate::case! {
        test: validation_sky_spec_six_times_and_four_weathers,
        name: "sky.sky_spec_photometry_continuity",
        subsystem: "sky",
        slice: "S21",
        reference: Exact,
        against: "all 24 combinations of 6 time-of-day presets × 4 weathers at equinox give finite SkyClock positions spanning > 60 deg solar elevation",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let mut non_finite = 0usize;
            let mut min_alt = f64::INFINITY;
            let mut max_alt = f64::NEG_INFINITY;
            for tod in TimeOfDayPreset::ALL {
                for weather in [
                    WeatherPreset::Clear,
                    WeatherPreset::FairWeatherCumulus,
                    WeatherPreset::Hazy,
                    WeatherPreset::Overcast,
                ] {
                    let spec = SkySpec::from_presets(tod, weather);
                    let alt = spec.sky_state().sun.altitude_deg;
                    min_alt = min_alt.min(alt);
                    max_alt = max_alt.max(alt);
                    let solar = spec.to_solar_spec();
                    if !solar.sun_altitude_deg.is_finite() || !solar.moon_altitude_deg.is_finite() {
                        non_finite += 1;
                    }
                }
            }
            if max_alt - min_alt <= 60.0 {
                non_finite += 1;
            }
            cav_validate::Measured::Error(non_finite as f64)
        },
    }
}
