//! The look of a pane: how the world is lit and finished on its way to the screen, as data
//! (TASK-S21-06; `docs/research/voxel-lighting.md` §8, `docs/research/emissive-light.md` §2.2).
//!
//! There are two looks. The **data look** is the identity on colour maps: the picture is the
//! colour a field, a material or a legend says, lit only by the key light the world has always
//! had, bit for bit as before this module. The **beauty look** adds layers that multiply or add to
//! that colour (light from glowing materials today; ambient occlusion, sun, sky, tone curve, fog,
//! voxel colour and shadows as their tasks land), and so shifts colours: a pane drawn in it that
//! shows a colour map says so in a badge ([`LookSpec::badge`]).
//!
//! A [`LookSpec`] is one record, a field a layer, each field's default the data look's value (so
//! files written before a field existed read as the data look and a data look writes nothing).
//! **To add a layer** (a recipe the tasks after this one follow): add the field here with its data
//! value as the default and `skip_serializing_if` its default; add its row to
//! [`LookSpec::layers`] saying whether it shifts colours; set it in [`LookSpec::beauty`]; read it
//! where the renderer resolves a look (`cav-render`'s `look` module). The test
//! `every_field_of_the_record_is_a_layer` fails until the row exists, so a layer cannot slip past
//! the badge.
//!
//! The look belongs to a pane's [`crate::view::ViewSpec`], so it is saved with the scene's saved
//! views and with a figure's layout, and the session's journal records the console line that sets
//! it (`lighting beauty`).

use std::fmt;

use cav_core::photometry::EXPOSURE_EV_RANGE;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Default bloom linear mix factor (`docs/research/bloom-and-post.md` §3.3, §4.1).
pub const DEFAULT_BLOOM_STRENGTH: f32 = 0.03;
/// Default separate bloom mix factor for the Sun disc (`0.003`, one tenth of
/// [`DEFAULT_BLOOM_STRENGTH`], `docs/research/atmosphere.md` §§5.1, 8.2).
pub const DEFAULT_SUN_GLARE: f32 = 0.003;
/// Maximum bloom linear mix factor allowed in [`BloomSpec`].
pub const MAX_BLOOM_STRENGTH: f32 = 0.25;
/// Minimum bloom pyramid level count (`docs/research/bloom-and-post.md` §4.1).
pub const MIN_BLOOM_LEVELS: u8 = 4;
/// Maximum bloom pyramid level count (`docs/research/bloom-and-post.md` §4.1).
pub const MAX_BLOOM_LEVELS: u8 = 7;
/// Default bloom pyramid level count (`standard` tier).
pub const DEFAULT_BLOOM_LEVELS: u8 = 6;
/// Default power-law core radius as a fraction of the pane height (`3 / 1080`).
pub const DEFAULT_POWER_LAW_R0_FRAC: f32 = 3.0 / 1080.0;
/// Default power-law truncation cutoff as a fraction of the pane height (`64 / 1080`).
pub const DEFAULT_POWER_LAW_CUTOFF_FRAC: f32 = 64.0 / 1080.0;
/// Smallest valid PSF core / sigma radius fraction of the pane height.
pub const MIN_PSF_FRAC: f32 = 1.0e-5;
/// Largest valid PSF core / sigma radius fraction of the pane height.
pub const MAX_PSF_FRAC: f32 = 0.5;
/// Smallest valid power-law cutoff radius fraction of the pane height.
pub const MIN_PSF_CUTOFF_FRAC: f32 = 1.0e-4;
/// Largest valid power-law cutoff radius fraction of the pane height.
pub const MAX_PSF_CUTOFF_FRAC: f32 = 1.0;

const fn default_power_law_cutoff_frac() -> f32 {
    DEFAULT_POWER_LAW_CUTOFF_FRAC
}

const fn default_sun_glare() -> f32 {
    DEFAULT_SUN_GLARE
}

/// Post-processing quality tier (`docs/research/bloom-and-post.md` §4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum PostQuality {
    /// Post-processing disabled: uses the display route (`Rgba8UnormSrgb` 4x -> hardware resolve).
    #[default]
    Off,
    /// Low quality tier (dual Kawase, 4 levels; `TASK-S21-22`).
    Low,
    /// Standard quality tier (13-tap Jimenez downsample, 3x3 tent upsample, 6 levels).
    Standard,
    /// High quality tier (prefiltered 13-tap chain, 7 levels; `TASK-S21-22`).
    High,
}

impl PostQuality {
    /// All quality tiers in ascending order (`Off`, `Low`, `Standard`, `High`).
    pub const ALL: [Self; 4] = [Self::Off, Self::Low, Self::Standard, Self::High];

    /// Lowercase tier name used in badges and logs.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Standard => "standard",
            Self::High => "high",
        }
    }

    /// Monotonic rank (`0` = `Off`, `1` = `Low`, `2` = `Standard`, `3` = `High`).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Standard => 2,
            Self::High => 3,
        }
    }

    /// Canonical pyramid level count for this quality tier (`0`, `4`, `6`, `7`).
    #[must_use]
    pub const fn tier_levels(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Low => 4,
            Self::Standard => 6,
            Self::High => 7,
        }
    }

    /// Steps one tier down the quality ladder (`High -> Standard -> Low -> Off`).
    #[must_use]
    pub const fn step_down(self) -> Self {
        match self {
            Self::Off | Self::Low => Self::Off,
            Self::Standard => Self::Low,
            Self::High => Self::Standard,
        }
    }

    /// Returns the lower-ranked of `self` and `other`.
    #[must_use]
    pub const fn min_tier(self, other: Self) -> Self {
        if self.rank() <= other.rank() { self } else { other }
    }
}

/// Radial point spread function specification for bloom (`docs/research/bloom-and-post.md` §§2.4, 4.1).
///
/// Radii are dimensionless fractions of the pane height so that the same look gives the same
/// relative glow at 720p, 1080p, and 1440p.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum BloomPsfSpec {
    /// Heavy-tailed optical glare (`1 - 1 / sqrt(1 + (r / r0)^2)`), truncated at `cutoff_frac`.
    PowerLaw {
        /// Core radius `r0` as a fraction of the pane height (`3 / 1080` default).
        #[schemars(range(min = 1.0e-5, max = 0.5), extend("x-unit" = "pane height"))]
        r0_frac: f32,
        /// Outer truncation cutoff radius as a fraction of the pane height (`64 / 1080` default).
        #[serde(default = "default_power_law_cutoff_frac")]
        #[schemars(range(min = 1.0e-4, max = 1.0), extend("x-unit" = "pane height"))]
        cutoff_frac: f32,
    },
    /// Isotropic 2-D Gaussian PSF (`E(< r) = 1 - exp(-r^2 / (2 sigma^2))`).
    Gaussian {
        /// Standard deviation `sigma` as a fraction of the pane height (`> 0`).
        #[schemars(range(min = 1.0e-5, max = 0.5), extend("x-unit" = "pane height"))]
        sigma_frac: f32,
    },
    /// Explicit non-negative per-level weights `weights[0..len]` (`len` in `4..=7`, positive sum).
    Levels {
        /// Per-level pyramid weights (first `len` entries active, normalised to sum to `1`).
        #[schemars(extend("x-unit" = "1"))]
        weights: [f32; 7],
        /// Number of active pyramid weights (`4..=7`, matching `bloom.levels`).
        #[schemars(range(min = 4, max = 7), extend("x-unit" = "1"))]
        len: u8,
    },
}

impl Default for BloomPsfSpec {
    fn default() -> Self {
        Self::DEFAULT_POWER_LAW
    }
}

impl BloomPsfSpec {
    /// Beauty default PSF (`PowerLaw` with `r0 = 3 / 1080` and `cutoff = 64 / 1080` of pane height).
    pub const DEFAULT_POWER_LAW: Self =
        Self::PowerLaw { r0_frac: DEFAULT_POWER_LAW_R0_FRAC, cutoff_frac: DEFAULT_POWER_LAW_CUTOFF_FRAC };
}

/// Energy-conserving linear bloom settings (`docs/research/bloom-and-post.md` §§2, 3.3, 4.1).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct BloomSpec {
    /// Linear mix factor `k` (`mix(scene, bloom, k)`), from `0.0` (off) to `0.25`; default `0.03`.
    #[schemars(range(min = 0.0, max = 0.25), extend("x-unit" = "1"))]
    pub strength: f32,
    /// Separate linear bloom mix factor for the Sun disc (`0.0..=0.25`; default `0.003`, one tenth
    /// of `strength`, `docs/research/atmosphere.md` §§5.1, 8.2).
    #[serde(default = "default_sun_glare")]
    #[schemars(range(min = 0.0, max = 0.25), extend("x-unit" = "1"))]
    pub sun_glare: f32,
    /// Radial point spread function, with radii as fractions of the pane height.
    pub psf: BloomPsfSpec,
    /// Number of `Rgba16Float` pyramid levels (`4..=7`, default `6`).
    #[schemars(range(min = 4, max = 7), extend("x-unit" = "1"))]
    pub levels: u8,
}

impl Default for BloomSpec {
    fn default() -> Self {
        Self::beauty()
    }
}

impl BloomSpec {
    /// Default beauty bloom settings (`strength = 0.03`, `sun_glare = 0.003`, `PowerLaw` `r0 = 3/1080`, `levels = 6`).
    #[must_use]
    pub const fn beauty() -> Self {
        Self {
            strength: DEFAULT_BLOOM_STRENGTH,
            sun_glare: DEFAULT_SUN_GLARE,
            psf: BloomPsfSpec::DEFAULT_POWER_LAW,
            levels: DEFAULT_BLOOM_LEVELS,
        }
    }
}

/// White-balance illuminant reference as data (`docs/research/atmosphere.md` §2.4, `TASK-S21-40`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum WhiteBalanceSpec {
    /// No white balance applied (identity multiplier `[1.0, 1.0, 1.0]`).
    #[default]
    None,
    /// Divides out the clear-sky solar-zenith noon illuminant so solar noon renders neutral
    /// while preserving sunset warmth and twilight coolness.
    SunZenith,
}

impl WhiteBalanceSpec {
    /// Lowercase name used in badges and logs.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SunZenith => "sun_zenith",
        }
    }
}

/// Scotopic Purkinje / rod-vision tone option (`docs/research/atmosphere.md` §5.5, `TASK-S21-40`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum ScotopicSpec {
    /// Disabled: photopic colour is returned unchanged (identity, and required on data looks).
    #[default]
    Off,
    /// Below `3.0 cd/m²` scene luminance, shifts colour toward luminance-preserving bluish rod
    /// vision (`cav_core::photometry::NightTone::BlueShift`).
    BlueShift,
}

impl ScotopicSpec {
    /// Lowercase name used in badges and logs.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::BlueShift => "blue_shift",
        }
    }
}

/// Five-rung emissive lighting quality ladder (`TASK-S21-14`, `docs/research/emissive-light.md` §6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum EmissiveQuality {
    /// Emissive glow and emitter light disabled (`0 B` emissive light VRAM; bit-identical to pre-S21-07).
    #[default]
    Off,
    /// Emitting surfaces show linear `L_e` glow with `0 B` light-volume VRAM and zero neighbour light.
    GlowOnly,
    /// Incremental two-queue CPU RGB flood-fill volume uploaded to GPU (cheap web/phone rung).
    FloodFill,
    /// Full GPU shadowed 3-level clipmap light volume (default for [`LookSpec::beauty`]).
    LightVolume,
    /// Full light volume plus per-pixel shadowed top-K emitters with temporal accumulation.
    TopK,
}

impl EmissiveQuality {
    /// All five rungs in ascending quality order.
    pub const ALL: [Self; 5] = [Self::Off, Self::GlowOnly, Self::FloodFill, Self::LightVolume, Self::TopK];

    /// Lowercase rung name used in badges and logs.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::GlowOnly => "glow_only",
            Self::FloodFill => "flood_fill",
            Self::LightVolume => "light_volume",
            Self::TopK => "top_k",
        }
    }

    /// Numeric rung rank (`0` = `Off`, `1` = `GlowOnly`, `2` = `FloodFill`, `3` = `LightVolume`, `4` = `TopK`).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::GlowOnly => 1,
            Self::FloodFill => 2,
            Self::LightVolume => 3,
            Self::TopK => 4,
        }
    }

    /// Whether emissive surfaces emit self-glow (`GlowOnly` and above).
    #[must_use]
    pub const fn has_glow(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Whether surfaces receive neighbour light from an emissive volume (`FloodFill` and above).
    #[must_use]
    pub const fn has_light_volume(self) -> bool {
        matches!(self, Self::FloodFill | Self::LightVolume | Self::TopK)
    }

    /// Whether the GPU 3-level shadowed clipmap `LightVolume` is active (`LightVolume` or `TopK`).
    #[must_use]
    pub const fn uses_gpu_clipmap(self) -> bool {
        matches!(self, Self::LightVolume | Self::TopK)
    }

    /// Steps one rung down the quality ladder (`TopK -> LightVolume -> FloodFill -> GlowOnly -> Off`).
    #[must_use]
    pub const fn step_down(self) -> Self {
        match self {
            Self::Off | Self::GlowOnly => Self::Off,
            Self::FloodFill => Self::GlowOnly,
            Self::LightVolume => Self::FloodFill,
            Self::TopK => Self::LightVolume,
        }
    }

    /// Returns the lower-ranked of `self` and `other`.
    #[must_use]
    pub const fn min_rung(self, other: Self) -> Self {
        if self.rank() <= other.rank() { self } else { other }
    }
}

/// Automatic exposure metering mode from the 256-bin `log2` luminance histogram
/// (`docs/research/bloom-and-post.md` §1.4, `TASK-S21-24`, `TASK-S21-40`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum AutoExposureSpec {
    /// Manual/pre-exposure only: uses `post.exposure_ev` directly without pixel histogram metering.
    #[default]
    Off,
    /// Instantaneous pure-function target from the current frame's `[50%, 95%]` percentile
    /// luminance window (deterministic for screenshots and tests; zero temporal history).
    Instant,
    /// Interactive EV-space low-pass filter on a fixed `1/60 s` virtual step toward the frame target.
    Adaptive,
}

impl AutoExposureSpec {
    /// Lowercase name used in badges and logs.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Instant => "instant",
            Self::Adaptive => "adaptive",
        }
    }
}

/// Post-processing settings carried by a beauty [`LookSpec`] (`TASK-S21-21`,
/// `docs/research/bloom-and-post.md` §4.1).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct PostSpec {
    /// Manual/trim exposure in stops (`cav_core::photometry::EXPOSURE_EV_RANGE`, `-24..=+24`).
    /// Pre-exposure is derived from the sky state and never stored in the look.
    #[schemars(range(min = -24.0, max = 24.0), extend("x-unit" = "stops"))]
    pub exposure_ev: f32,
    /// Energy-conserving linear bloom pyramid (`strength 0..=0.25`, `psf`, `levels 4..=7`).
    pub bloom: BloomSpec,
    /// Quality tier (`Off`, `Low`, `Standard`, `High`).
    pub quality: PostQuality,
    /// White-balance illuminant reference (`None` or `SunZenith`, `atmosphere.md` §2.4).
    #[serde(default)]
    pub white_balance: WhiteBalanceSpec,
    /// Scotopic Purkinje / rod-vision tone option (`Off` or `BlueShift`, `atmosphere.md` §5.5).
    #[serde(default)]
    pub scotopic: ScotopicSpec,
    /// Automatic exposure histogram metering mode (`Off`, `Instant`, or `Adaptive`).
    #[serde(default)]
    pub auto_exposure: AutoExposureSpec,
}

impl Default for PostSpec {
    fn default() -> Self {
        Self::beauty()
    }
}

fn format_strength(strength: f32) -> String {
    let s = format!("{strength:.3}");
    s.strip_suffix('0').unwrap_or(&s).to_owned()
}

impl PostSpec {
    /// Default beauty post settings (`exposure_ev = 0.0`, `bloom = 0.03`, `quality = Standard`).
    #[must_use]
    pub const fn beauty() -> Self {
        Self {
            exposure_ev: 0.0,
            bloom: BloomSpec::beauty(),
            quality: PostQuality::Standard,
            white_balance: WhiteBalanceSpec::None,
            scotopic: ScotopicSpec::Off,
            auto_exposure: AutoExposureSpec::Off,
        }
    }

    /// Whether any post effect is active (`quality != Off` and at least one post feature enabled).
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.quality != PostQuality::Off
            && (self.bloom.strength > 0.0
                || self.exposure_ev != 0.0
                || self.white_balance != WhiteBalanceSpec::None
                || self.scotopic != ScotopicSpec::Off
                || self.auto_exposure != AutoExposureSpec::Off)
    }

    /// Whether this post configuration shifts colours relative to the display route.
    #[must_use]
    pub fn shifts_colours(&self) -> bool {
        self.is_active()
    }

    /// Formats the `post: ...` badge listing active effects (`"post: bloom 0.03, exposure +0.0 EV, quality standard"`),
    /// or `None` when no effect is active.
    #[must_use]
    pub fn badge(&self) -> Option<String> {
        self.badge_with_caps(&[])
    }

    /// Formats the `post: ...` badge listing active effects and any reached runtime caps.
    #[must_use]
    pub fn badge_with_caps(&self, caps: &[&str]) -> Option<String> {
        if !self.is_active() {
            return None;
        }
        let mut parts = Vec::with_capacity(6);
        if self.bloom.strength > 0.0 {
            parts.push(format!("bloom {}", format_strength(self.bloom.strength)));
        }
        let ev = if self.exposure_ev == 0.0 { 0.0 } else { self.exposure_ev };
        if self.bloom.strength > 0.0 || ev != 0.0 {
            parts.push(format!("exposure {ev:+.1} EV"));
        }
        if self.white_balance != WhiteBalanceSpec::None {
            parts.push(format!("wb {}", self.white_balance.name()));
        }
        if self.scotopic != ScotopicSpec::Off {
            parts.push(format!("scotopic {}", self.scotopic.name()));
        }
        if self.auto_exposure != AutoExposureSpec::Off {
            parts.push(format!("auto-exposure {}", self.auto_exposure.name()));
        }
        parts.push(format!("quality {}", self.quality.name()));
        if caps.is_empty() {
            Some(format!("post: {}", parts.join(", ")))
        } else {
            Some(format!("post: {}; {}", parts.join(", "), caps.join("; ")))
        }
    }

    /// Validates all fields of `self` under path prefix `at` (e.g. `"look.post"`).
    ///
    /// # Errors
    /// Returns [`LookError`] naming the offending field when any value is non-finite or out of range.
    pub fn validate(&self) -> Result<(), LookError> {
        self.validate_with_prefix("post").map_err(|(_, err)| err)
    }

    fn validate_with_prefix(&self, at: &str) -> Result<(), (String, LookError)> {
        if !self.exposure_ev.is_finite() || !EXPOSURE_EV_RANGE.contains(&self.exposure_ev) {
            return Err((
                format!(
                    "{at}.exposure_ev: {} stops must be finite and in {}..={}",
                    self.exposure_ev,
                    EXPOSURE_EV_RANGE.start(),
                    EXPOSURE_EV_RANGE.end()
                ),
                LookError::InvalidExposureEv { ev: self.exposure_ev },
            ));
        }
        if !self.bloom.strength.is_finite() || !(0.0..=MAX_BLOOM_STRENGTH).contains(&self.bloom.strength) {
            return Err((
                format!(
                    "{at}.bloom.strength: {} must be finite and in 0..={MAX_BLOOM_STRENGTH}",
                    self.bloom.strength
                ),
                LookError::InvalidBloomStrength { strength: self.bloom.strength },
            ));
        }
        if !self.bloom.sun_glare.is_finite() || !(0.0..=MAX_BLOOM_STRENGTH).contains(&self.bloom.sun_glare) {
            return Err((
                format!(
                    "{at}.bloom.sun_glare: {} must be finite and in 0..={MAX_BLOOM_STRENGTH}",
                    self.bloom.sun_glare
                ),
                LookError::InvalidBloomStrength { strength: self.bloom.sun_glare },
            ));
        }
        if !(MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&self.bloom.levels) {
            return Err((
                format!(
                    "{at}.bloom.levels: {} must be in {MIN_BLOOM_LEVELS}..={MAX_BLOOM_LEVELS}",
                    self.bloom.levels
                ),
                LookError::InvalidBloomLevels { levels: self.bloom.levels },
            ));
        }
        match self.bloom.psf {
            BloomPsfSpec::PowerLaw { r0_frac, cutoff_frac } => {
                if !r0_frac.is_finite() || !(MIN_PSF_FRAC..=MAX_PSF_FRAC).contains(&r0_frac) {
                    let msg = format!(
                        "{at}.bloom.psf.PowerLaw.r0_frac: {r0_frac} must be finite and in {MIN_PSF_FRAC}..={MAX_PSF_FRAC}"
                    );
                    return Err((msg.clone(), LookError::InvalidBloomPsf(msg)));
                }
                if !cutoff_frac.is_finite()
                    || !(MIN_PSF_CUTOFF_FRAC..=MAX_PSF_CUTOFF_FRAC).contains(&cutoff_frac)
                {
                    let msg = format!(
                        "{at}.bloom.psf.PowerLaw.cutoff_frac: {cutoff_frac} must be finite and in {MIN_PSF_CUTOFF_FRAC}..={MAX_PSF_CUTOFF_FRAC}"
                    );
                    return Err((msg.clone(), LookError::InvalidBloomPsf(msg)));
                }
                if cutoff_frac <= r0_frac {
                    let msg = format!(
                        "{at}.bloom.psf.PowerLaw.cutoff_frac: {cutoff_frac} must be greater than `r0_frac` ({r0_frac})"
                    );
                    return Err((msg.clone(), LookError::InvalidBloomPsf(msg)));
                }
            }
            BloomPsfSpec::Gaussian { sigma_frac } => {
                if !sigma_frac.is_finite() || !(MIN_PSF_FRAC..=MAX_PSF_FRAC).contains(&sigma_frac) {
                    let msg = format!(
                        "{at}.bloom.psf.Gaussian.sigma_frac: {sigma_frac} must be finite and in {MIN_PSF_FRAC}..={MAX_PSF_FRAC}"
                    );
                    return Err((msg.clone(), LookError::InvalidBloomPsf(msg)));
                }
            }
            BloomPsfSpec::Levels { weights, len } => {
                if !(MIN_BLOOM_LEVELS..=MAX_BLOOM_LEVELS).contains(&len) {
                    let msg = format!(
                        "{at}.bloom.psf.Levels.len: {len} must be in {MIN_BLOOM_LEVELS}..={MAX_BLOOM_LEVELS}"
                    );
                    return Err((msg.clone(), LookError::InvalidBloomPsf(msg)));
                }
                if len != self.bloom.levels {
                    let msg = format!(
                        "{at}.bloom.psf.Levels.len: {len} must match `levels` ({})",
                        self.bloom.levels
                    );
                    return Err((msg.clone(), LookError::InvalidBloomPsf(msg)));
                }
                if let Some((i, w)) = weights.iter().enumerate().find(|(_, w)| !w.is_finite() || **w < 0.0) {
                    let msg =
                        format!("{at}.bloom.psf.Levels.weights[{i}]: {w} must be finite and non-negative");
                    return Err((msg.clone(), LookError::InvalidBloomPsf(msg)));
                }
                let sum: f64 = weights[..usize::from(len)].iter().map(|&w| f64::from(w)).sum();
                if !sum.is_finite() || sum <= 0.0 {
                    let msg =
                        format!("{at}.bloom.psf.Levels.weights: active weights must have a positive sum");
                    return Err((msg.clone(), LookError::InvalidBloomPsf(msg)));
                }
            }
        }
        Ok(())
    }
}

/// Named time-of-day solar & lunar configuration (`solar` layer on [`LookSpec`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SolarSpec {
    /// Solar altitude above the geometric horizon, degrees (`-90..=+90`).
    #[schemars(range(min = -90.0, max = 90.0), extend("x-unit" = "deg"))]
    pub sun_altitude_deg: f32,
    /// Solar azimuth clockwise from north (`+y`), degrees (`0..=360`).
    #[schemars(range(min = 0.0, max = 360.0), extend("x-unit" = "deg"))]
    pub sun_azimuth_deg: f32,
    /// Whether the lunar disc and moonlight contribution are enabled (`true` / `false`).
    pub moon_enabled: bool,
    /// Lunar altitude above the geometric horizon, degrees (`-90..=+90`).
    #[schemars(range(min = -90.0, max = 90.0), extend("x-unit" = "deg"))]
    pub moon_altitude_deg: f32,
    /// Lunar azimuth clockwise from north (`+y`), degrees (`0..=360`).
    #[schemars(range(min = 0.0, max = 360.0), extend("x-unit" = "deg"))]
    pub moon_azimuth_deg: f32,
    /// Lunar phase angle in degrees (`0` = full Moon, `180` = new Moon; `0..=360`).
    #[schemars(range(min = 0.0, max = 360.0), extend("x-unit" = "deg"))]
    pub moon_phase_deg: f32,
}

impl Default for SolarSpec {
    fn default() -> Self {
        Self::midday()
    }
}

impl SolarSpec {
    /// Golden early-morning sunrise (`sun +7° alt, 105° az`, moon `-5° alt`).
    #[must_use]
    pub const fn sunrise() -> Self {
        Self {
            sun_altitude_deg: 7.0,
            sun_azimuth_deg: 105.0,
            moon_enabled: true,
            moon_altitude_deg: -5.0,
            moon_azimuth_deg: 285.0,
            moon_phase_deg: 35.0,
        }
    }

    /// Clear high midday (`sun +48° alt, 135° az`, moon off).
    #[must_use]
    pub const fn midday() -> Self {
        Self {
            sun_altitude_deg: 48.0,
            sun_azimuth_deg: 135.0,
            moon_enabled: false,
            moon_altitude_deg: -30.0,
            moon_azimuth_deg: 30.0,
            moon_phase_deg: 0.0,
        }
    }

    /// Warm low-angle sunset (`sun +3.5° alt, 258° az`, rising gibbous moon `+12° alt, 78° az`).
    #[must_use]
    pub const fn sunset() -> Self {
        Self {
            sun_altitude_deg: 3.5,
            sun_azimuth_deg: 258.0,
            moon_enabled: true,
            moon_altitude_deg: 12.0,
            moon_azimuth_deg: 78.0,
            moon_phase_deg: 35.0,
        }
    }

    /// Civil/nautical dusk (`sun -4.5° alt, 268° az`, moon `+24° alt, 20° az`).
    #[must_use]
    pub const fn dusk() -> Self {
        Self {
            sun_altitude_deg: -4.5,
            sun_azimuth_deg: 268.0,
            moon_enabled: true,
            moon_altitude_deg: 24.0,
            moon_azimuth_deg: 20.0,
            moon_phase_deg: 35.0,
        }
    }

    /// Moonlit night (`sun -24° alt, 295° az`, moon `+28° alt, 20° az, 35° phase`).
    #[must_use]
    pub const fn night() -> Self {
        Self {
            sun_altitude_deg: -24.0,
            sun_azimuth_deg: 295.0,
            moon_enabled: true,
            moon_altitude_deg: 28.0,
            moon_azimuth_deg: 20.0,
            moon_phase_deg: 35.0,
        }
    }

    /// Parses one of the five named time-of-day presets (`sunrise`, `midday`, `sunset`, `dusk`,
    /// `night`).
    #[must_use]
    pub fn from_tod(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "sunrise" => Some(Self::sunrise()),
            "midday" => Some(Self::midday()),
            "sunset" => Some(Self::sunset()),
            "dusk" => Some(Self::dusk()),
            "night" => Some(Self::night()),
            _ => None,
        }
    }

    /// Validates all fields of `self`.
    ///
    /// # Errors
    /// Returns [`LookError::InvalidSolar`] naming the first out-of-range or non-finite field.
    pub fn validate(&self) -> Result<(), LookError> {
        self.validate_with_prefix("solar").map_err(LookError::InvalidSolar)
    }

    fn validate_with_prefix(&self, at: &str) -> Result<(), String> {
        for (name, val, lo, hi, unit) in [
            ("sun_altitude_deg", self.sun_altitude_deg, -90.0_f32, 90.0_f32, "deg"),
            ("sun_azimuth_deg", self.sun_azimuth_deg, 0.0_f32, 360.0_f32, "deg"),
            ("moon_altitude_deg", self.moon_altitude_deg, -90.0_f32, 90.0_f32, "deg"),
            ("moon_azimuth_deg", self.moon_azimuth_deg, 0.0_f32, 360.0_f32, "deg"),
            ("moon_phase_deg", self.moon_phase_deg, 0.0_f32, 360.0_f32, "deg"),
        ] {
            if !val.is_finite() || !(lo..=hi).contains(&val) {
                return Err(format!("{at}.{name}: {val} {unit} must be finite and in {lo}..={hi}"));
            }
        }
        Ok(())
    }
}

/// Named errors returned when validating a [`LookSpec`].
#[derive(Clone, Debug, PartialEq)]
pub enum LookError {
    /// Refused because the data look must never carry any `post` configuration.
    PostOnDataLook,
    /// `post.exposure_ev` is non-finite or outside `-24.0..=24.0` stops.
    InvalidExposureEv {
        /// The offending exposure value in stops.
        ev: f32,
    },
    /// `post.bloom.strength` is non-finite or outside `0.0..=0.25`.
    InvalidBloomStrength {
        /// The offending strength value.
        strength: f32,
    },
    /// `post.bloom.levels` is outside `4..=7`.
    InvalidBloomLevels {
        /// The offending level count.
        levels: u8,
    },
    /// `post.bloom.psf` has invalid parameters or mismatches `post.bloom.levels`.
    InvalidBloomPsf(String),
    /// Refused because the data look must never carry any `weather` configuration.
    WeatherOnDataLook,
    /// `weather` failed range or invariant validation.
    InvalidWeather(String),
    /// Refused because the data look must never carry any `solar` configuration.
    SolarOnDataLook,
    /// `solar` failed range or invariant validation.
    InvalidSolar(String),
    /// Refused because the data look must never carry an explicit `emissive_quality` override.
    EmissiveQualityOnDataLook,
    /// Refused because the data look must never carry any `sky_spec` configuration.
    SkyOnDataLook,
    /// `sky_spec` failed range or invariant validation.
    InvalidSky(String),
}

impl fmt::Display for LookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PostOnDataLook => {
                write!(
                    f,
                    "data look refuses any `post` configuration; enable a beauty layer or set `post: None`"
                )
            }
            Self::InvalidExposureEv { ev } => {
                write!(
                    f,
                    "post.exposure_ev: {ev} stops must be finite and in {}..={}",
                    EXPOSURE_EV_RANGE.start(),
                    EXPOSURE_EV_RANGE.end()
                )
            }
            Self::InvalidBloomStrength { strength } => {
                write!(f, "post.bloom.strength: {strength} must be finite and in 0..={MAX_BLOOM_STRENGTH}")
            }
            Self::InvalidBloomLevels { levels } => {
                write!(f, "post.bloom.levels: {levels} must be in {MIN_BLOOM_LEVELS}..={MAX_BLOOM_LEVELS}")
            }
            Self::InvalidBloomPsf(msg) => write!(f, "{msg}"),
            Self::WeatherOnDataLook => {
                write!(
                    f,
                    "data look refuses any `weather` configuration; enable a beauty layer or set `weather: None`"
                )
            }
            Self::InvalidWeather(msg) => write!(f, "{msg}"),
            Self::SolarOnDataLook => {
                write!(
                    f,
                    "data look refuses any `solar` configuration; enable a beauty layer or set `solar: None`"
                )
            }
            Self::InvalidSolar(msg) => write!(f, "{msg}"),
            Self::EmissiveQualityOnDataLook => {
                write!(
                    f,
                    "data look refuses an explicit `emissive_quality` override; set a non-Off rung or `emissive_quality: None`"
                )
            }
            Self::SkyOnDataLook => {
                write!(
                    f,
                    "data look refuses any `sky_spec` configuration; enable a beauty layer or set `sky_spec: None`"
                )
            }
            Self::InvalidSky(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for LookError {}

/// Test-only control switch for `T-LOOK1b` (the build without data-look refusal).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LookControl {
    /// Production validation: refuses any `post`, `weather`, `solar`, or `sky_spec` field on the data look.
    #[default]
    None,
    /// Paired failing control (`T-LOOK1b`): accepts `post` on a data look without error.
    AcceptPostOnDataLook,
    /// Paired failing control (`WTH-5`): accepts `weather` on a data look without error.
    AcceptWeatherOnDataLook,
    /// Paired failing control: accepts `solar` on a data look without error.
    AcceptSolarOnDataLook,
    /// Paired failing control: accepts an explicit `emissive_quality` on a data look without error.
    AcceptEmissiveQualityOnDataLook,
    /// Paired failing control (`SKY-2`): accepts `sky_spec` on a data look without error.
    AcceptSkyOnDataLook,
}

/// One layer of a look: its name as the badge and the console say it, whether it is on, and
/// whether, when on, it changes the colour a colour map would show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    /// The field's name in [`LookSpec`] and in its file.
    pub name: &'static str,
    /// Whether the look has the layer on.
    pub on: bool,
    /// Whether the layer, on, shifts colours (adds light to them or multiplies them). A layer
    /// that only reshapes where a colour is drawn would say `false`.
    pub shifts_colours: bool,
}

/// How a pane's world is lit and finished: the data look (the default) or the beauty look, or a
/// mixture a person made by hand in a file.
///
/// Every field is a layer whose default is its value in the data look, so [`LookSpec::default`] is
/// [`LookSpec::data`] and a file written before a layer existed has it off.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LookSpec {
    /// The light the world's glowing materials cast on the surfaces round them (the light volume,
    /// S21-09 and S21-10): the albedo times the irradiance over π, added to the shaded colour.
    /// Off in the data look, so an emissive material shows its ordinary colour and the bytes are
    /// what they were without it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub emitter_light: bool,
    /// Ambient occlusion baked into the world's meshes (TASK-S21-01): each face corner darkens
    /// the ambient light by how many of the three cells touching it on the open side are solid
    /// (`docs/research/voxel-lighting.md` §3.1). Off in the data look, which keeps the world's
    /// flat key light and meshes exactly as before; on, the world is meshed with it (more quads
    /// beside features) and a surface's colour is multiplied, never its field value.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ambient_occlusion: bool,
    /// Sun and sky light in linear light, a neutral tone curve and distance fog to the sky colour
    /// (TASK-S21-02; `docs/research/voxel-lighting.md` §4, §6): the key light `0.38 + 0.62 n·l`
    /// becomes a sun plus a hemisphere of ambient, the sum goes through the Khronos PBR Neutral
    /// curve, and what is far fades to the sky's horizon colour (the pane's background). Off in
    /// the data look, so a colour map keeps the colour its legend says and the bytes are those of
    /// a draw without it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub daylight: bool,
    /// Voxel colour (TASK-S21-05): each cell's colour jittered in lightness by a hash of its place
    /// and blended by height and face, by the rules in its material's `colour_rule`
    /// ([`crate::materials::ColourRuleSpec`]), computed at draw time. A material without a rule is
    /// untouched. Off in the data look, so a colour map is exact.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub voxel_colour: bool,
    /// Sky dome on uncovered background pixels (`depth == 0.0` in Reversed-Z, where nothing in the
    /// scene or world drew; TASK-S21-04, `docs/research/voxel-lighting.md` §6,
    /// `docs/research/atmosphere.md` §4, §8.5, §10): Hillaire 2020's `SkyViewLut` scattering dome
    /// (or the analytic Rayleigh-plus-solar gradient) in photometric unit whites, passed through
    /// the Khronos PBR Neutral curve when `daylight` is on. Off in the data look, keeping the flat
    /// background clear byte for byte; does not shift any surface or colour-map legend colour.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sky: bool,
    /// Physically based aerial perspective on drawn world surfaces (`TASK-S21-29`,
    /// `docs/research/atmosphere.md` §§1, 4.5): replaces the flat-horizon exponential distance fog
    /// with Hillaire 2020's `32 × 32 × 32` exponentially spaced froxel volume (`1 m` to `32 km`) and
    /// per-channel spherical transmittance (`colour = colour × T + π L_inscatter` in linear light
    /// before the Khronos PBR Neutral curve), keeping `Daylight::fog_density` (`0.0` by default) as
    /// an artist multiplier of the Mie aerosol scale. Off in the data look, so surfaces keep their
    /// unattenuated data-look colours byte for byte.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub aerial_perspective: bool,
    /// Direct sun cast shadows (`TASK-S21-03`; `docs/research/voxel-lighting.md` §5.2): one ray
    /// per sunlit shaded world fragment through a camera-centred 3-level coarse occupancy volume
    /// (`ShadowWindows` / `BlockGrid`), masking the direct sun term where solid matter lies
    /// toward the sun. Off in the data look, allocating zero shadow-volume bytes and keeping
    /// colour maps bit-for-bit identical.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sun_shadows: bool,
    /// Cloud layer (`TASK-S21-34`..`S21-38`, `docs/research/atmosphere.md` §6): quantized 2-D
    /// voxel-cell cloud shell on the sky dome (C1) and projected ground shadow along the sun
    /// direction. Off in the data look, allocating zero cloud GPU bytes and keeping colour maps
    /// bit-for-bit identical.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub clouds: bool,
    /// Volumetric haze around lamps from the light volume (`TASK-S21-23`;
    /// `docs/research/bloom-and-post.md` §5): a half-resolution ray march through the S21-10
    /// clipmap integrating `σ_s E(x) / 4π` with the nearest emitters' cores added analytically
    /// (`atan`) and the volume's shadows giving shafts. Off in the data look, allocating zero
    /// GPU bytes and keeping colour maps bit-for-bit identical.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub haze: bool,
    /// HDR post-processing: manual/trim exposure (`exposure_ev`), energy-conserving linear bloom,
    /// and quality tier (`TASK-S21-21`, `docs/research/bloom-and-post.md` §4.1). Always absent
    /// (`None`) in the data look and refused with [`LookError::PostOnDataLook`] if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post: Option<PostSpec>,
    /// Visual-only vertex-shader wind sway and leaf flutter (`TASK-S6-34`, `docs/research/sway.md`
    /// §§3–4): smooth modal bend plus sub-voxel flutter faded out below `1 px`, while light volume,
    /// AO and sun shadows stay on rest geometry. Always `false` in the data look.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub visual_sway: bool,
    /// Weather preset and medium/cloud/wind parameters (`TASK-S21-38`,
    /// `docs/research/atmosphere.md` §7): visibility, ground fog, cloud coverage/type/heights,
    /// wind, precipitation, and wetness. Always absent (`None`) in the data look and refused with
    /// [`LookError::WeatherOnDataLook`] if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weather: Option<crate::weather::WeatherSpec>,
    /// Time-of-day solar & lunar angles (`SolarSpec`): physically couples `Daylight`, `Sky`,
    /// `MoonDisc`, `RigGpu`, and `Clouds`. Always absent (`None`) in the data look and refused with
    /// [`LookError::SolarOnDataLook`] if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solar: Option<SolarSpec>,
    /// Five-rung emissive lighting quality ladder (`TASK-S21-14`, `docs/research/emissive-light.md`
    /// §6): `Off`, `GlowOnly`, `FloodFill`, `LightVolume`, or `TopK`. When `None` (the default),
    /// follows `emitter_light` (`false` -> `Off`, `true` -> `LightVolume`) for backwards
    /// compatibility so `LookSpec::data()` serialises to `{}` and existing `.ron` scenes work unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_quality: Option<EmissiveQuality>,
    /// Sky, clock, site, weather, cloud-rung, sun-glare, and white-balance record (`SkySpec`,
    /// `TASK-S21-41`, `docs/research/atmosphere.md` §10). Always absent (`None`) in the data look
    /// and refused with [`LookError::SkyOnDataLook`] if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_spec: Option<crate::sky::SkySpec>,
}

impl LookSpec {
    /// The data look: every layer off. A colour map reaches the screen as the colour it names,
    /// under the key light the world has always had; the same bytes as before looks existed.
    #[must_use]
    pub const fn data() -> Self {
        Self {
            emitter_light: false,
            ambient_occlusion: false,
            daylight: false,
            voxel_colour: false,
            sky: false,
            aerial_perspective: false,
            sun_shadows: false,
            clouds: false,
            haze: false,
            post: None,
            visual_sway: false,
            weather: None,
            solar: None,
            emissive_quality: None,
            sky_spec: None,
        }
    }

    /// The beauty look: every layer there is on. Its fields grow with the tasks of S21.
    #[must_use]
    pub const fn beauty() -> Self {
        Self {
            emitter_light: true,
            ambient_occlusion: true,
            daylight: true,
            voxel_colour: true,
            sky: true,
            aerial_perspective: true,
            sun_shadows: true,
            clouds: true,
            haze: true,
            post: Some(PostSpec::beauty()),
            visual_sway: true,
            weather: Some(crate::weather::WeatherSpec::clear()),
            solar: None,
            emissive_quality: Some(EmissiveQuality::LightVolume),
            sky_spec: None,
        }
    }

    /// Effective emissive quality rung, resolving `None` from `emitter_light`
    /// (`false` -> [`EmissiveQuality::Off`], `true` -> [`EmissiveQuality::LightVolume`]).
    #[must_use]
    pub const fn effective_emissive_quality(&self) -> EmissiveQuality {
        match self.emissive_quality {
            Some(q) => q,
            None => {
                if self.emitter_light {
                    EmissiveQuality::LightVolume
                } else {
                    EmissiveQuality::Off
                }
            }
        }
    }

    /// Whether every non-post, non-weather, non-solar, non-`sky_spec` layer is off (the data look's
    /// layers, regardless of `post`, `weather`, `solar`, or `sky_spec`).
    #[must_use]
    pub const fn is_data_layers(&self) -> bool {
        self.effective_emissive_quality().rank() == 0
            && !self.ambient_occlusion
            && !self.daylight
            && !self.voxel_colour
            && !self.sky
            && !self.aerial_perspective
            && !self.sun_shadows
            && !self.clouds
            && !self.haze
            && !self.visual_sway
    }

    /// Every layer of the record, in the order the badge lists them. One row per field.
    #[must_use]
    pub fn layers(&self) -> [Layer; 15] {
        let eq = self.effective_emissive_quality();
        let eq_on = eq != EmissiveQuality::Off;
        let post_active = !self.is_data_layers() && self.post.is_some_and(|p| p.is_active());
        let weather_active = !self.is_data_layers() && self.weather.is_some();
        let solar_active = !self.is_data_layers() && self.solar.is_some();
        let sky_spec_active = !self.is_data_layers() && self.sky_spec.is_some();
        [
            Layer { name: "emitter_light", on: eq.has_light_volume(), shifts_colours: true },
            Layer { name: "ambient_occlusion", on: self.ambient_occlusion, shifts_colours: true },
            Layer { name: "daylight", on: self.daylight, shifts_colours: true },
            Layer { name: "voxel_colour", on: self.voxel_colour, shifts_colours: true },
            Layer { name: "sky", on: self.sky, shifts_colours: false },
            Layer { name: "aerial_perspective", on: self.aerial_perspective, shifts_colours: true },
            Layer { name: "sun_shadows", on: self.sun_shadows, shifts_colours: true },
            Layer { name: "clouds", on: self.clouds, shifts_colours: true },
            Layer { name: "haze", on: self.haze, shifts_colours: true },
            Layer { name: "post", on: post_active, shifts_colours: post_active },
            Layer { name: "visual_sway", on: self.visual_sway, shifts_colours: false },
            Layer { name: "weather", on: weather_active, shifts_colours: weather_active },
            Layer { name: "solar", on: solar_active, shifts_colours: solar_active },
            Layer { name: "emissive_quality", on: eq_on, shifts_colours: eq_on },
            Layer { name: "sky_spec", on: sky_spec_active, shifts_colours: sky_spec_active },
        ]
    }

    /// Whether it is the data look (the default, which a file does not write).
    #[must_use]
    pub fn is_data(&self) -> bool {
        *self == Self::data()
    }

    /// Whether any layer that is on shifts colours.
    #[must_use]
    pub fn shifts_colours(&self) -> bool {
        self.layers().iter().any(|l| l.on && l.shifts_colours)
    }

    /// Validates `self`, refusing any `post`, `weather`, `solar`, or `sky_spec` on a data look with
    /// [`LookError::PostOnDataLook`], [`LookError::WeatherOnDataLook`],
    /// [`LookError::SolarOnDataLook`], or [`LookError::SkyOnDataLook`], and validating all fields
    /// and ranges.
    ///
    /// # Errors
    /// Returns [`LookError`] naming the first violated invariant.
    pub fn validate(&self) -> Result<(), LookError> {
        self.validate_with_control(LookControl::None)
    }

    /// Validates `self` under test `control` ([`LookControl::AcceptPostOnDataLook`],
    /// [`LookControl::AcceptWeatherOnDataLook`], [`LookControl::AcceptSolarOnDataLook`], and
    /// [`LookControl::AcceptSkyOnDataLook`] are the paired failing controls without data-look
    /// refusal).
    ///
    /// # Errors
    /// Returns [`LookError`] naming the first violated invariant.
    pub fn validate_with_control(&self, control: LookControl) -> Result<(), LookError> {
        if let Some(post) = &self.post {
            if self.is_data_layers() && control != LookControl::AcceptPostOnDataLook {
                return Err(LookError::PostOnDataLook);
            }
            post.validate()?;
        }
        if let Some(weather) = &self.weather {
            if self.is_data_layers() && control != LookControl::AcceptWeatherOnDataLook {
                return Err(LookError::WeatherOnDataLook);
            }
            weather.validate("weather").map_err(|e| LookError::InvalidWeather(e.0))?;
        }
        if let Some(solar) = &self.solar {
            if self.is_data_layers() && control != LookControl::AcceptSolarOnDataLook {
                return Err(LookError::SolarOnDataLook);
            }
            solar.validate()?;
        }
        if self.emissive_quality.is_some()
            && self.is_data_layers()
            && control != LookControl::AcceptEmissiveQualityOnDataLook
        {
            return Err(LookError::EmissiveQualityOnDataLook);
        }
        if let Some(sky_spec) = &self.sky_spec {
            if self.is_data_layers() && control != LookControl::AcceptSkyOnDataLook {
                return Err(LookError::SkyOnDataLook);
            }
            sky_spec.validate("sky_spec").map_err(LookError::InvalidSky)?;
        }
        Ok(())
    }

    /// Validates `self` under path prefix `at` (e.g. `"look"` in [`crate::SceneSpec::validate`]).
    ///
    /// # Errors
    /// Returns a human-readable error naming the offending field path.
    pub fn validate_at(&self, at: &str) -> Result<(), String> {
        if let Some(post) = &self.post {
            if self.is_data_layers() {
                return Err(format!("{at}.post: {}", LookError::PostOnDataLook));
            }
            post.validate_with_prefix(&format!("{at}.post")).map_err(|(msg, _)| msg)?;
        }
        if let Some(weather) = &self.weather {
            if self.is_data_layers() {
                return Err(format!("{at}.weather: {}", LookError::WeatherOnDataLook));
            }
            weather.validate(&format!("{at}.weather")).map_err(|e| e.0)?;
        }
        if let Some(solar) = &self.solar {
            if self.is_data_layers() {
                return Err(format!("{at}.solar: {}", LookError::SolarOnDataLook));
            }
            solar.validate_with_prefix(&format!("{at}.solar"))?;
        }
        if self.emissive_quality.is_some() && self.is_data_layers() {
            return Err(format!("{at}.emissive_quality: {}", LookError::EmissiveQualityOnDataLook));
        }
        if let Some(sky_spec) = &self.sky_spec {
            if self.is_data_layers() {
                return Err(format!("{at}.sky_spec: {}", LookError::SkyOnDataLook));
            }
            sky_spec.validate(&format!("{at}.sky_spec"))?;
        }
        Ok(())
    }

    /// The word the console and the menus use for it: `data`, `beauty`, or `custom` for a mixture.
    #[must_use]
    pub fn name(&self) -> &'static str {
        if *self == Self::data() {
            "data"
        } else if *self == Self::beauty() {
            "beauty"
        } else {
            "custom"
        }
    }

    /// The look a word names (`data` or `beauty`), if there is one.
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "data" => Some(Self::data()),
            "beauty" => Some(Self::beauty()),
            _ => None,
        }
    }

    /// The note a pane's header shows when this look is drawn over a colour map: `Some` only when
    /// `colour_map_shown` (a legend or a field colouring is on the pane) and a layer that is on
    /// shifts colours. The colours the pane shows then are not the legend's.
    #[must_use]
    pub fn badge(&self, colour_map_shown: bool) -> Option<String> {
        if !colour_map_shown || !self.shifts_colours() {
            return None;
        }
        let names: Vec<String> = self
            .layers()
            .iter()
            .filter(|l| l.on && l.shifts_colours)
            .map(|l| match (l.name, self.weather) {
                ("weather", Some(w)) => format!("weather ({})", w.preset.name()),
                ("emissive_quality", _) => {
                    format!("emissive_quality ({})", self.effective_emissive_quality().name())
                }
                _ => l.name.to_owned(),
            })
            .collect();
        Some(format!(
            "lit: colours shifted by the {} look ({}); the legend is the data look's. `lighting data` restores them",
            self.name(),
            names.join(", ")
        ))
    }

    /// Formats the `weather: <preset>, ...` badge when weather is configured on a non-data look,
    /// else `None`.
    #[must_use]
    pub fn weather_badge(&self) -> Option<String> {
        if self.is_data_layers() {
            return None;
        }
        self.weather.map(|w| w.badge())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_data_look_and_writes_nothing() {
        assert_eq!(LookSpec::default(), LookSpec::data());
        assert!(LookSpec::default().is_data());
        assert_eq!(serde_json::to_string(&LookSpec::data()).unwrap(), "{}");
        // Control: the beauty look is not it, and writes its layers.
        assert!(!LookSpec::beauty().is_data());
        let beauty_json = serde_json::to_string(&LookSpec::beauty()).unwrap();
        assert!(
            beauty_json.starts_with(
                r#"{"emitter_light":true,"ambient_occlusion":true,"daylight":true,"voxel_colour":true,"sky":true,"aerial_perspective":true,"sun_shadows":true,"clouds":true,"haze":true,"post":"#
            ),
            "{beauty_json}"
        );
        // Each layer writes only itself.
        let only = LookSpec { daylight: true, ..LookSpec::data() };
        assert_eq!(serde_json::to_string(&only).unwrap(), r#"{"daylight":true}"#);
        let sky_only = LookSpec { sky: true, ..LookSpec::data() };
        assert_eq!(serde_json::to_string(&sky_only).unwrap(), r#"{"sky":true}"#);
        let aerial_only = LookSpec { aerial_perspective: true, ..LookSpec::data() };
        assert_eq!(serde_json::to_string(&aerial_only).unwrap(), r#"{"aerial_perspective":true}"#);
        let shadow_only = LookSpec { sun_shadows: true, ..LookSpec::data() };
        assert_eq!(serde_json::to_string(&shadow_only).unwrap(), r#"{"sun_shadows":true}"#);
        let clouds_only = LookSpec { clouds: true, ..LookSpec::data() };
        assert_eq!(serde_json::to_string(&clouds_only).unwrap(), r#"{"clouds":true}"#);
        let haze_only = LookSpec { haze: true, ..LookSpec::data() };
        assert_eq!(serde_json::to_string(&haze_only).unwrap(), r#"{"haze":true}"#);
    }

    #[test]
    fn both_looks_round_trip_and_an_old_file_reads_as_data() {
        for look in [
            LookSpec::data(),
            LookSpec::beauty(),
            LookSpec { sky: true, ..LookSpec::data() },
            LookSpec { aerial_perspective: true, ..LookSpec::data() },
            LookSpec { sun_shadows: true, ..LookSpec::data() },
            LookSpec { clouds: true, ..LookSpec::data() },
            LookSpec { haze: true, ..LookSpec::data() },
            LookSpec {
                daylight: true,
                post: Some(PostSpec {
                    exposure_ev: -1.5,
                    bloom: BloomSpec {
                        strength: 0.12,
                        sun_glare: 0.015,
                        psf: BloomPsfSpec::Gaussian { sigma_frac: 6.0 / 1080.0 },
                        levels: 5,
                    },
                    quality: PostQuality::High,
                    ..PostSpec::beauty()
                }),
                ..LookSpec::data()
            },
            LookSpec {
                daylight: true,
                post: Some(PostSpec {
                    exposure_ev: 2.25,
                    bloom: BloomSpec {
                        strength: 0.05,
                        psf: BloomPsfSpec::Levels { weights: [0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0], len: 4 },
                        levels: 4,
                        ..BloomSpec::beauty()
                    },
                    quality: PostQuality::Low,
                    ..PostSpec::beauty()
                }),
                ..LookSpec::data()
            },
        ] {
            look.validate().expect("valid look");
            let text = serde_json::to_string(&look).unwrap();
            assert_eq!(serde_json::from_str::<LookSpec>(&text).unwrap(), look);
            let ron_text = ron::to_string(&look).unwrap();
            assert_eq!(ron::from_str::<LookSpec>(&ron_text).unwrap(), look);
        }
        assert_eq!(serde_json::from_str::<LookSpec>("{}").unwrap(), LookSpec::data());
        assert_eq!(ron::from_str::<LookSpec>("()").unwrap(), LookSpec::data());
        // A typo in a file is refused, not read as the data look (`deny_unknown_fields`).
        assert!(serde_json::from_str::<LookSpec>(r#"{"emiter_light":true}"#).is_err());
        assert!(ron::from_str::<LookSpec>("(emiter_light: true)").is_err());
    }

    /// `T-LOOK1a`: `PostSpec` round-trips through RON, JSON, and `SceneSpec` path edits with
    /// units on every numeric field, and `deny_unknown_fields` / validation refuse unknown fields
    /// and out-of-range values with named errors.
    #[test]
    fn t_look1a_post_spec_ron_schema_units_and_validation() {
        // 1. RON round-trip including minimal `PowerLaw { r0_frac }` default cutoff.
        let minimal_ron = "(daylight: true, post: Some((exposure_ev: 1.25, bloom: (strength: 0.08, psf: PowerLaw(r0_frac: 0.004), levels: 5), quality: Standard)))";
        let parsed: LookSpec = ron::from_str(minimal_ron).expect("parse minimal RON");
        parsed.validate().expect("valid minimal RON look");
        assert_eq!(ron::from_str::<LookSpec>(&ron::to_string(&parsed).unwrap()).unwrap(), parsed);

        // 2. JSON schema exposes `PostSpec`, `BloomSpec`, `BloomPsfSpec`, `PostQuality` with `x-unit`
        //    on every numeric/vector field (`fields_without_a_unit` empty across `SceneSpec`).
        let root = crate::SceneSpec::schema();
        assert_eq!(crate::paths::fields_without_a_unit(&root), Vec::<String>::new());
        assert_eq!(root["$defs"]["PostSpec"]["properties"]["exposure_ev"]["x-unit"], "stops");
        assert_eq!(root["$defs"]["PostSpec"]["properties"]["exposure_ev"]["minimum"], -24.0);
        assert_eq!(root["$defs"]["PostSpec"]["properties"]["exposure_ev"]["maximum"], 24.0);
        assert_eq!(root["$defs"]["BloomSpec"]["properties"]["strength"]["x-unit"], "1");
        assert_eq!(root["$defs"]["BloomSpec"]["properties"]["strength"]["minimum"], 0.0);
        assert_eq!(root["$defs"]["BloomSpec"]["properties"]["strength"]["maximum"], 0.25);

        // 3. `SceneSpec` path edits round-trip every `post` field on a beauty scene.
        let mut scene = crate::SceneSpec::room();
        scene.look = LookSpec::beauty();
        assert_eq!(scene.validate(), Ok(()));
        for (path, val) in [
            ("look.post.exposure_ev", serde_json::json!(1.5)),
            ("look.post.bloom.strength", serde_json::json!(0.1)),
            ("look.post.bloom.sun_glare", serde_json::json!(0.012)),
            ("look.post.bloom.levels", serde_json::json!(5)),
            ("look.post.quality", serde_json::json!("High")),
            ("look.post.white_balance", serde_json::json!("SunZenith")),
            ("look.post.scotopic", serde_json::json!("BlueShift")),
            ("look.post.auto_exposure", serde_json::json!("Instant")),
        ] {
            let (edited, prev) = scene.edited(path, &val).unwrap_or_else(|e| panic!("{path}: {e}"));
            assert_ne!(edited, scene, "{path} must mutate scene");
            let (restored, _) = edited.edited(path, &prev).unwrap();
            assert_eq!(restored, scene, "{path} must round-trip back");
        }

        // 4. Paired failing controls: unknown fields (`deny_unknown_fields`) and out-of-range
        //    values are refused with named errors.
        assert!(ron::from_str::<PostSpec>("(unknown: 1)").is_err());
        assert!(serde_json::from_str::<PostSpec>(r#"{"unknown": 1}"#).is_err());
        assert!(ron::from_str::<BloomSpec>("(threshold: 1.0)").is_err());
        assert!(serde_json::from_str::<BloomSpec>(r#"{"threshold": 1.0}"#).is_err());
        assert!(ron::from_str::<BloomPsfSpec>("Gaussian(sigma_px: 6.0)").is_err());

        let beauty = LookSpec::beauty();
        let with_post = |post: PostSpec| LookSpec { post: Some(post), ..beauty };
        for ev in [f32::NAN, f32::INFINITY, -24.01, 24.01] {
            assert!(matches!(
                with_post(PostSpec { exposure_ev: ev, ..PostSpec::beauty() }).validate(),
                Err(LookError::InvalidExposureEv { .. })
            ));
        }
        for strength in [f32::NAN, -0.01, 0.251, 1.0] {
            assert!(matches!(
                with_post(PostSpec {
                    bloom: BloomSpec { strength, ..BloomSpec::beauty() },
                    ..PostSpec::beauty()
                })
                .validate(),
                Err(LookError::InvalidBloomStrength { .. })
            ));
        }
        for levels in [0, 3, 8] {
            assert_eq!(
                with_post(PostSpec {
                    bloom: BloomSpec { levels, ..BloomSpec::beauty() },
                    ..PostSpec::beauty()
                })
                .validate(),
                Err(LookError::InvalidBloomLevels { levels })
            );
        }
        for psf in [
            BloomPsfSpec::PowerLaw { r0_frac: 0.0, cutoff_frac: 0.1 },
            BloomPsfSpec::PowerLaw { r0_frac: 0.05, cutoff_frac: 0.05 },
            BloomPsfSpec::Gaussian { sigma_frac: -0.01 },
            BloomPsfSpec::Levels { weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], len: 5 },
            BloomPsfSpec::Levels { weights: [0.0; 7], len: 6 },
            BloomPsfSpec::Levels { weights: [1.0, -0.1, 0.2, 0.2, 0.2, 0.2, 0.0], len: 6 },
        ] {
            assert!(matches!(
                with_post(PostSpec { bloom: BloomSpec { psf, ..BloomSpec::beauty() }, ..PostSpec::beauty() })
                    .validate(),
                Err(LookError::InvalidBloomPsf(_))
            ));
        }
    }

    /// `T-LOOK1b` (CPU half): data look with any `post` field is refused with `LookError::PostOnDataLook`;
    /// control (`LookControl::AcceptPostOnDataLook`) accepts it.
    #[test]
    fn t_look1b_data_look_with_any_post_is_refused_and_control_accepts() {
        for post in [
            PostSpec::beauty(),
            PostSpec {
                exposure_ev: 0.0,
                bloom: BloomSpec { strength: 0.0, ..BloomSpec::beauty() },
                quality: PostQuality::Off,
                ..PostSpec::beauty()
            },
            PostSpec { exposure_ev: 1.0, ..PostSpec::beauty() },
            PostSpec {
                white_balance: WhiteBalanceSpec::SunZenith,
                scotopic: ScotopicSpec::BlueShift,
                auto_exposure: AutoExposureSpec::Instant,
                ..PostSpec::beauty()
            },
        ] {
            let bad = LookSpec { post: Some(post), ..LookSpec::data() };
            assert_eq!(bad.validate(), Err(LookError::PostOnDataLook));
            assert!(bad.validate_at("look").unwrap_err().contains("look.post"));

            let mut scene = crate::SceneSpec::room();
            scene.look = bad;
            assert!(scene.validate().unwrap_err().0.contains("look.post"));

            // Paired failing control: a build without the data refusal accepts `post` on a data look.
            assert_eq!(bad.validate_with_control(LookControl::AcceptPostOnDataLook), Ok(()));
        }
    }

    /// `T-LOOK1d`: golden badge text for `PostSpec::beauty()`, exposure-only, caps reached, and
    /// `LookSpec::badge`.
    #[test]
    fn t_look1d_golden_badge_text_and_controls() {
        assert_eq!(
            PostSpec::beauty().badge().as_deref(),
            Some("post: bloom 0.03, exposure +0.0 EV, quality standard")
        );
        assert_eq!(
            PostSpec { exposure_ev: -0.0, ..PostSpec::beauty() }.badge().as_deref(),
            Some("post: bloom 0.03, exposure +0.0 EV, quality standard")
        );
        assert_eq!(
            PostSpec {
                exposure_ev: 1.5,
                bloom: BloomSpec { strength: 0.0, ..BloomSpec::beauty() },
                quality: PostQuality::Standard,
                ..PostSpec::beauty()
            }
            .badge()
            .as_deref(),
            Some("post: exposure +1.5 EV, quality standard")
        );
        assert_eq!(
            PostSpec::beauty().badge_with_caps(&["capped (frame time)"]).as_deref(),
            Some("post: bloom 0.03, exposure +0.0 EV, quality standard; capped (frame time)")
        );
        // Controls: Off quality or zero strength + zero EV emit no `post:` badge.
        assert_eq!(PostSpec { quality: PostQuality::Off, ..PostSpec::beauty() }.badge(), None);
        assert_eq!(
            PostSpec {
                exposure_ev: 0.0,
                bloom: BloomSpec { strength: 0.0, ..BloomSpec::beauty() },
                quality: PostQuality::Standard,
                ..PostSpec::beauty()
            }
            .badge(),
            None
        );
    }

    /// Every field of the record is a row of `layers`: a layer added without its row would be
    /// lit without the badge. Control: the check below fails for a record with an extra field
    /// (shown by the same comparison on a made-up list).
    #[test]
    fn every_field_of_the_record_is_a_layer() {
        let schema = schemars::schema_for!(LookSpec);
        let value = serde_json::to_value(&schema).unwrap();
        let mut fields: Vec<String> = value["properties"].as_object().unwrap().keys().cloned().collect();
        let mut rows: Vec<String> = LookSpec::beauty().layers().iter().map(|l| l.name.to_owned()).collect();
        fields.sort();
        rows.sort();
        assert_eq!(fields, rows);
        // Control arm: a record with a field the table does not know differs.
        let mut with_extra = fields.clone();
        with_extra.push("sun".to_owned());
        with_extra.sort();
        assert_ne!(with_extra, rows);
    }

    #[test]
    fn the_badge_needs_a_colour_map_and_a_layer_that_shifts_it() {
        // The data look never shows it, with or without a colour map.
        assert_eq!(LookSpec::data().badge(true), None);
        assert_eq!(LookSpec::data().badge(false), None);
        // The beauty look shows it over a colour map, and not over none, listing only layers that
        // shift surface colours (so `sky`, which only paints `depth == 0.0` background pixels, is
        // omitted from the colour-shift list).
        let beauty_badge = LookSpec::beauty().badge(true).expect("beauty shifts surface colours");
        assert!(beauty_badge.starts_with("lit: colours shifted"));
        assert!(!beauty_badge.contains("sky"), "{beauty_badge}");
        assert!(beauty_badge.contains("aerial_perspective"), "{beauty_badge}");
        assert!(beauty_badge.contains("sun_shadows"), "{beauty_badge}");
        assert!(beauty_badge.contains("clouds"), "{beauty_badge}");
        assert!(beauty_badge.contains("haze"), "{beauty_badge}");
        assert!(beauty_badge.contains("post"), "{beauty_badge}");
        assert_eq!(LookSpec::beauty().badge(false), None);
        // Sky alone paints background pixels where nothing drew, so it never shifts a colour map.
        let sky_only = LookSpec { sky: true, ..LookSpec::data() };
        assert!(!sky_only.is_data() && !sky_only.shifts_colours());
        assert_eq!(sky_only.badge(true), None);
        // Control: daylight, sun_shadows, clouds and haze shift surface colours and turn the badge on.
        let daylight_only = LookSpec { daylight: true, ..LookSpec::data() };
        assert!(daylight_only.shifts_colours() && daylight_only.badge(true).is_some());
        let shadows_only = LookSpec { sun_shadows: true, ..LookSpec::data() };
        assert!(shadows_only.shifts_colours() && shadows_only.badge(true).is_some());
        let clouds_only = LookSpec { clouds: true, ..LookSpec::data() };
        assert!(clouds_only.shifts_colours() && clouds_only.badge(true).is_some());
        let haze_only = LookSpec { haze: true, ..LookSpec::data() };
        assert!(haze_only.shifts_colours() && haze_only.badge(true).is_some());
    }

    #[test]
    fn names_parse_back() {
        assert_eq!(LookSpec::parse(LookSpec::data().name()), Some(LookSpec::data()));
        assert_eq!(LookSpec::parse(LookSpec::beauty().name()), Some(LookSpec::beauty()));
        assert_eq!(LookSpec::parse("glossy"), None);
    }

    /// `WTH-4` & `WTH-5`: `WeatherSpec` inside `LookSpec` round-trips through RON, JSON, `JsonSchema`
    /// (`x-unit` on every numeric field), and `SceneSpec` path edits; `LookSpec::badge(true)` and
    /// `weather_badge()` report the active preset; data look refuses any `weather` field with
    /// `LookError::WeatherOnDataLook` (and `LookControl::AcceptWeatherOnDataLook` fails the check).
    #[test]
    fn wth4_wth5_look_weather_schema_round_trip_badge_and_data_refusal() {
        use crate::weather::{WeatherPreset, WeatherSpec};

        // 1. Every WeatherPreset round-trips inside LookSpec (RON + JSON) and reports its preset
        //    in both `badge(true)` and `weather_badge()`.
        for preset in WeatherPreset::ALL {
            let spec = preset.spec();
            let look = LookSpec { weather: Some(spec), ..LookSpec::beauty() };
            look.validate().expect("valid beauty look with weather");

            let ron_text = ron::to_string(&look).expect("serialize look RON");
            assert_eq!(ron::from_str::<LookSpec>(&ron_text).expect("deserialize look RON"), look);
            let json_text = serde_json::to_string(&look).expect("serialize look JSON");
            assert_eq!(serde_json::from_str::<LookSpec>(&json_text).expect("deserialize look JSON"), look);

            let lit_badge = look.badge(true).expect("beauty look emits lit badge");
            assert!(
                lit_badge.contains(&format!("weather ({})", preset.name())),
                "lit badge `{lit_badge}` must contain `weather ({})`",
                preset.name()
            );
            let w_badge = look.weather_badge().expect("beauty look emits weather badge");
            assert!(w_badge.contains(preset.name()), "weather badge `{w_badge}` missing preset");
        }

        // 2. JSON Schema carries `x-unit` on every weather numeric field and `SceneSpec` path
        //    edits round-trip cleanly.
        let root = crate::SceneSpec::schema();
        assert_eq!(crate::paths::fields_without_a_unit(&root), Vec::<String>::new());
        assert_eq!(root["$defs"]["WeatherSpec"]["properties"]["visibility_m"]["x-unit"], "m");
        assert_eq!(root["$defs"]["WeatherSpec"]["properties"]["precipitation_mm_h"]["x-unit"], "mm/h");
        assert_eq!(root["$defs"]["WeatherSpec"]["properties"]["ground_wetness"]["x-unit"], "1");
        assert_eq!(root["$defs"]["GroundFogSpec"]["properties"]["height_scale_m"]["x-unit"], "m");

        let mut scene = crate::SceneSpec::room();
        scene.look = LookSpec { weather: Some(WeatherSpec::fog()), ..LookSpec::beauty() };
        assert_eq!(scene.validate(), Ok(()));
        for (path, val) in [
            ("look.weather.visibility_m", serde_json::json!(800.0)),
            ("look.weather.ground_fog.height_scale_m", serde_json::json!(220.0)),
            ("look.weather.clouds.coverage", serde_json::json!(0.6)),
            ("look.weather.clouds.cloud_type", serde_json::json!("Stratus")),
            ("look.weather.precipitation_mm_h", serde_json::json!(4.5)),
            ("look.weather.ground_wetness", serde_json::json!(0.7)),
            ("look.weather.rainbow", serde_json::json!(true)),
        ] {
            let (edited, prev) = scene.edited(path, &val).unwrap_or_else(|e| panic!("{path}: {e}"));
            assert_ne!(edited, scene, "{path} must mutate scene");
            let (restored, _) = edited.edited(path, &prev).unwrap();
            assert_eq!(restored, scene, "{path} must round-trip");
        }

        // 3. `WTH-5`: Data look refuses any `weather` field with `LookError::WeatherOnDataLook`.
        assert_eq!(LookSpec::data().weather_badge(), None);
        for preset in WeatherPreset::ALL {
            let bad = LookSpec { weather: Some(preset.spec()), ..LookSpec::data() };
            assert_eq!(bad.validate(), Err(LookError::WeatherOnDataLook));
            assert!(bad.validate_at("look").unwrap_err().contains("look.weather"));

            let mut bad_scene = crate::SceneSpec::room();
            bad_scene.look = bad;
            assert!(bad_scene.validate().unwrap_err().0.contains("look.weather"));

            // Paired failing control: `AcceptWeatherOnDataLook` accepts it without error.
            assert_eq!(bad.validate_with_control(LookControl::AcceptWeatherOnDataLook), Ok(()));
        }
    }

    #[test]
    fn solar_spec_presets_units_round_trip_and_data_look_refusal() {
        for (name, alt, az, moon, moon_alt, moon_az, phase) in [
            ("sunrise", 7.0, 105.0, true, -5.0, 285.0, 35.0),
            ("midday", 48.0, 135.0, false, -30.0, 30.0, 0.0),
            ("sunset", 3.5, 258.0, true, 12.0, 78.0, 35.0),
            ("dusk", -4.5, 268.0, true, 24.0, 20.0, 35.0),
            ("night", -24.0, 295.0, true, 28.0, 20.0, 35.0),
        ] {
            let s = SolarSpec::from_tod(name).expect("valid tod preset");
            assert_eq!(s.sun_altitude_deg, alt);
            assert_eq!(s.sun_azimuth_deg, az);
            assert_eq!(s.moon_enabled, moon);
            assert_eq!(s.moon_altitude_deg, moon_alt);
            assert_eq!(s.moon_azimuth_deg, moon_az);
            assert_eq!(s.moon_phase_deg, phase);
            s.validate().expect("preset validates");

            let look = LookSpec { solar: Some(s), ..LookSpec::beauty() };
            look.validate().expect("valid beauty look with solar");
            let ron_text = ron::to_string(&look).expect("serialize solar RON");
            assert_eq!(ron::from_str::<LookSpec>(&ron_text).unwrap(), look);
            let json_text = serde_json::to_string(&look).expect("serialize solar JSON");
            assert_eq!(serde_json::from_str::<LookSpec>(&json_text).unwrap(), look);
        }

        assert!(SolarSpec::from_tod("unknown-tod").is_none());

        // Every numeric field on SolarSpec carries x-unit.
        let root = crate::SceneSpec::schema();
        assert_eq!(crate::paths::fields_without_a_unit(&root), Vec::<String>::new());
        for field in
            ["sun_altitude_deg", "sun_azimuth_deg", "moon_altitude_deg", "moon_azimuth_deg", "moon_phase_deg"]
        {
            assert_eq!(root["$defs"]["SolarSpec"]["properties"][field]["x-unit"], "deg");
        }

        // Data look refuses `solar` unless AcceptSolarOnDataLook control is active.
        let bad = LookSpec { solar: Some(SolarSpec::night()), ..LookSpec::data() };
        assert_eq!(bad.validate(), Err(LookError::SolarOnDataLook));
        assert!(bad.validate_at("look").unwrap_err().contains("look.solar"));
        assert_eq!(bad.validate_with_control(LookControl::AcceptSolarOnDataLook), Ok(()));

        // Out-of-range altitudes/angles fail validation.
        assert!(SolarSpec { sun_altitude_deg: 95.0, ..SolarSpec::midday() }.validate().is_err());
        assert!(SolarSpec { moon_phase_deg: 400.0, ..SolarSpec::night() }.validate().is_err());
        assert!(SolarSpec { moon_phase_deg: -10.0, ..SolarSpec::night() }.validate().is_err());
        assert!(SolarSpec { sun_azimuth_deg: f32::NAN, ..SolarSpec::midday() }.validate().is_err());
    }

    #[test]
    fn emissive_quality_ladder_ron_schema_backwards_compat_and_data_refusal() {
        // 1. Data look keeps `{}` serialisation and resolves to `Off`.
        assert_eq!(LookSpec::data().emissive_quality, None);
        assert_eq!(LookSpec::data().effective_emissive_quality(), EmissiveQuality::Off);
        assert_eq!(serde_json::to_string(&LookSpec::data()).unwrap(), "{}");

        // 2. Backwards compat: legacy RON with `emitter_light: true` and no `emissive_quality`
        //    parses cleanly and defaults to `LightVolume`.
        let legacy: LookSpec = ron::from_str("(emitter_light: true)").unwrap();
        legacy.validate().expect("legacy emitter_light RON valid");
        assert_eq!(legacy.emissive_quality, None);
        assert_eq!(legacy.effective_emissive_quality(), EmissiveQuality::LightVolume);
        assert_eq!(serde_json::to_string(&legacy).unwrap(), r#"{"emitter_light":true}"#);

        // 3. All 5 rungs round-trip cleanly in RON, JSON, `SceneSpec::edited`, `layers()`, and `badge()`.
        assert_eq!(LookSpec::beauty().effective_emissive_quality(), EmissiveQuality::LightVolume);
        let mut scene = crate::SceneSpec::room();
        scene.look = LookSpec::beauty();
        for rung in EmissiveQuality::ALL {
            let look = LookSpec { emissive_quality: Some(rung), ..LookSpec::beauty() };
            look.validate().expect("beauty look with rung validates");
            assert_eq!(look.effective_emissive_quality(), rung);
            assert_eq!(ron::from_str::<LookSpec>(&ron::to_string(&look).unwrap()).unwrap(), look);
            assert_eq!(
                serde_json::from_str::<LookSpec>(&serde_json::to_string(&look).unwrap()).unwrap(),
                look
            );
            let badge = look.badge(true).expect("beauty look shifts colours");
            if rung == EmissiveQuality::Off {
                assert!(!badge.contains("emissive_quality"), "badge `{badge}` must omit rung off");
            } else {
                assert!(
                    badge.contains(&format!("emissive_quality ({})", rung.name())),
                    "badge `{badge}` missing rung {}",
                    rung.name()
                );
            }

            let (edited, _) = scene.edited("look.emissive_quality", &serde_json::json!(rung)).unwrap();
            assert_eq!(edited.look.effective_emissive_quality(), rung);
        }

        // 4. Setting an explicit `Some(TopK)` on `LookSpec::data()` enables just that rung cleanly,
        //    whereas `Some(Off)` on an otherwise-data look is refused with
        //    `LookError::EmissiveQualityOnDataLook` so Data look always serialises to `{}` unless
        //    `AcceptEmissiveQualityOnDataLook` is active.
        let just_topk = LookSpec { emissive_quality: Some(EmissiveQuality::TopK), ..LookSpec::data() };
        assert_eq!(just_topk.validate(), Ok(()));
        assert!(!just_topk.is_data_layers());

        let bad = LookSpec { emissive_quality: Some(EmissiveQuality::Off), ..LookSpec::data() };
        assert_eq!(bad.validate(), Err(LookError::EmissiveQualityOnDataLook));
        assert!(bad.validate_at("look").unwrap_err().contains("look.emissive_quality"));
        assert_eq!(bad.validate_with_control(LookControl::AcceptEmissiveQualityOnDataLook), Ok(()));
    }
}
