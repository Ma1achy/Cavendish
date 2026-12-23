//! The beauty look's `Rgba16Float` HDR route, plain-average `1x Rgba16Float` bloom resolve, and
//! per-sample tone-curve final pass (`TASK-S21-17`, `docs/research/bloom-and-post.md` §§1, 6).
//!
//! ## Two routes
//! - **Display route (default):** when no post effect is active (`!post.is_active()`), or when a
//!   pane uses the data look (`LookSpec::data()`) or any non-`Shaded` draw style, [`crate::Renderer`]
//!   draws directly into the `Rgba8UnormSrgb` multisampled target and hardware-resolves into the
//!   pane's `1x Rgba8UnormSrgb` texture. Zero `Rgba16Float` textures are allocated and rendered
//!   bytes equal pre-`TASK-S21-17` bit for bit.
//! - **HDR route:** when a `DrawStyle::Shaded` beauty pane has an active post effect (or the forced
//!   HDR route for `T-HDR1` / `T-HDR2`), the `"scene"` pass draws linear pre-exposed radiance into
//!   a `samples`× `Rgba16Float` attachment (`alpha = 0.0` tagging pre-tone world and sky samples so
//!   the shared [`TONE_WGSL`] curve runs once per sample in the final pass, never twice), resolves a
//!   plain linear average into a `1x Rgba16Float` texture for the bloom pyramid (`TASK-S21-19`), and
//!   runs the fullscreen final pass (`hdr.wgsl`) applying exposure (`expo_final`) and
//!   `neutral_tone` **per MSAA sample**, averaging in linear light and encoding into the pane's
//!   `Rgba8UnormSrgb` target.
//!
//! ## Format-feature gating and data-pane refusal
//! - [`hdr_format_supported`] checks `Rgba16Float` `RENDER_ATTACHMENT | TEXTURE_BINDING`,
//!   `FILTERABLE | BLENDABLE`, `sample_count_supported(samples)`, and `MULTISAMPLE_RESOLVE` (when
//!   `samples > 1`). If an adapter lacks support, [`crate::Renderer`] falls back cleanly to the
//!   display route and emits [`unavailable_badge`] (`"post: unavailable (no rgba16float 4x)"`),
//!   never panicking.
//! - [`validate_hdr_pane`] refuses data-look panes ([`HdrRouteError::DataLookRefused`]) and
//!   non-`Shaded` styles ([`HdrRouteError::UnshadedStyleRefused`]) with named errors whenever a
//!   caller hands a data pane directly to the HDR final pass.

use std::fmt;
use std::sync::{Arc, Mutex, Weak};

use bytemuck::{Pod, Zeroable};
use cav_core::photometry::chain::{
    dither_offset_lsb, f16_from_bits, f16_round, srgb_encode, to_code, to_code_dithered,
};
use cav_core::photometry::{
    AutoExposureControl, DitherControl, EXPOSURE_EV_RANGE, ExposureError, NightTone, PRE_EXPOSURE_MAX_EV,
    Photometry, PreExposure, cap_rgb, luminance, night_tone, scale_for_ev, validate_ev,
};
use cav_gpu::{Gpu, wgpu};
use cav_sim::DrawStyle;
use cav_sim::look::{
    AutoExposureSpec, DEFAULT_SUN_GLARE, LookSpec, PostQuality, PostSpec, ScotopicSpec, WhiteBalanceSpec,
};

use crate::auto_exposure::{AutoExposureGpu, AutoExposureOutput};

use crate::bloom::{
    BloomControl, BloomError, BloomFilter, BloomPipelines, BloomPsf, BloomPyramid, DEFAULT_BLOOM_LEVELS,
    DEFAULT_REFERENCE_HEIGHT_PX, next_bloom_source_id, pyramid_with_prefilter_byte_size, resolve_psf_weights,
};
use crate::daylight;
use crate::exposure::ExposureUniform;
use crate::renderer::COLOUR_FORMAT;
use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Linear half-float colour format (`8` bytes/sample) used for the multisampled HDR scene target
/// and the `1x` plain-average bloom-resolve target (`docs/research/bloom-and-post.md` §1.1).
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Standalone WGSL source of the shared Khronos PBR Neutral tone curve (`tone.wgsl`).
pub const TONE_WGSL: &str = include_str!("tone.wgsl");

/// Complete WGSL module source for the HDR bloom-resolve and per-sample final pass
/// (`tone.wgsl` + `exposure.wgsl` + `hdr.wgsl`).
#[must_use]
pub const fn shader_source() -> &'static str {
    concat!(include_str!("tone.wgsl"), "\n", include_str!("exposure.wgsl"), "\n", include_str!("hdr.wgsl"))
}

/// Warning badge text emitted when an adapter lacks `Rgba16Float` multisampled/renderable support
/// at `samples` samples per pixel (`"post: unavailable (no rgba16float 4x)"` at 4x MSAA,
/// `docs/research/bloom-and-post.md` §4.1).
#[must_use]
pub fn unavailable_badge(samples: u32) -> String {
    format!("post: unavailable (no rgba16float {samples}x)")
}

/// Returns `true` when `features` for [`HDR_FORMAT`] (`Rgba16Float`) support rendering, sampling,
/// blending, `samples`× multisampling, and multisample resolve (`docs/research/bloom-and-post.md`
/// §1.1).
#[must_use]
pub fn hdr_format_supported(features: wgpu::TextureFormatFeatures, samples: u32) -> bool {
    use wgpu::{TextureFormatFeatureFlags as F, TextureUsages as U};
    let required_usages = U::RENDER_ATTACHMENT | U::TEXTURE_BINDING;
    let resolve_ok = samples <= 1 || features.flags.contains(F::MULTISAMPLE_RESOLVE);
    features.allowed_usages.contains(required_usages)
        && features.flags.contains(F::FILTERABLE | F::BLENDABLE)
        && features.flags.sample_count_supported(samples)
        && resolve_ok
}

/// Queries `adapter.get_texture_format_features(HDR_FORMAT)` and checks [`hdr_format_supported`]
/// for `samples` samples per pixel.
#[must_use]
pub fn adapter_supports_hdr(adapter: &wgpu::Adapter, samples: u32) -> bool {
    hdr_format_supported(adapter.get_texture_format_features(HDR_FORMAT), samples)
}

/// Named errors returned when a pane or configuration is refused by the HDR route / final pass.
#[derive(Clone, Debug, PartialEq)]
pub enum HdrRouteError {
    /// Refused because the pane is in the data look (`LookSpec::data()`), which must remain an
    /// unshifted identity on colour maps and legends.
    DataLookRefused,
    /// Refused because the pane's draw style (`Flat`, `Wireframe`, `XRay`, `Paper`) is not
    /// `DrawStyle::Shaded`.
    UnshadedStyleRefused(DrawStyle),
    /// Refused because `bloom_strength` is NaN, infinite, or outside `[0.0, 1.0]`.
    InvalidBloomStrength,
    /// Refused because `exposure_ev` (or its uniform scale) is NaN, infinite, or outside
    /// [`EXPOSURE_EV_RANGE`] (`-24.0..=24.0` stops, `TASK-S21-18`).
    InvalidExposure(ExposureError),
    /// Refused because `bloom_levels` or `bloom_psf` failed validation (`TASK-S21-19`).
    Bloom(BloomError),
    /// Refused because the target's sample count does not match the renderer's.
    SampleCountMismatch {
        /// Sample count of the [`crate::PaneTarget`].
        target: u32,
        /// Sample count of the [`crate::Renderer`].
        renderer: u32,
    },
    /// Refused when the caller explicitly demanded the HDR route without fallback on an adapter
    /// lacking `Rgba16Float` capabilities at `samples` samples per pixel.
    AdapterUnsupported {
        /// Requested MSAA sample count.
        samples: u32,
    },
    /// Underlying GPU or buffer-limit error during drawing or read-back.
    Gpu(String),
}

impl fmt::Display for HdrRouteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DataLookRefused => {
                write!(f, "HDR post route refused: data-look panes never run post effects or the final pass")
            }
            Self::UnshadedStyleRefused(style) => {
                write!(f, "HDR post route refused: draw style {style:?} is not Shaded")
            }
            Self::InvalidBloomStrength => {
                write!(f, "HDR post route refused: bloom_strength must be finite and in 0.0..=1.0")
            }
            Self::InvalidExposure(err) => {
                write!(f, "HDR post route refused: {err}")
            }
            Self::Bloom(err) => write!(f, "HDR post route refused: {err}"),
            Self::SampleCountMismatch { target, renderer } => {
                write!(f, "a target of {target} samples a pixel given to a renderer of {renderer}")
            }
            Self::AdapterUnsupported { samples } => write!(f, "{}", unavailable_badge(*samples)),
            Self::Gpu(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for HdrRouteError {}

/// Test-only fault and control modes for `T-HDR1`, `T-HDR2`, `HDR-3`, and `T-EXP1` paired failing
/// controls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HdrControl {
    /// Physical per-sample `Rgba16Float` HDR route (production behaviour).
    #[default]
    None,
    /// `T-HDR2` failing control: averages all MSAA HDR samples in linear light *before* exposure
    /// and `neutral_tone` (`tone(mean(s_i))`), producing a `+89`-code halo error on a `10.0` over
    /// `0.2` `1-of-4` MSAA emitter edge.
    AverageBeforeTone,
    /// `T-HDR1` failing control: quantises each HDR sample to `Rg11b10Ufloat` (`6, 6, 5` mantissa
    /// bits) before `neutral_tone`, shifting `~36.1 %` of colours by at least `1` sRGB code.
    QuantiseRg11b10,
    /// `T-HDR1` failing control: applies `neutral_tone` twice, shifting mid-tones by a second
    /// `-0.04` dielectric offset.
    DoubleTone,
    /// `T-EXP1` bit-for-bit identity reference: skips `expo_final` completely on the forced HDR
    /// route so `EV = 0` (`HdrPost::FORCED_IDENTITY`) can be checked against no multiply bit for bit.
    SkipExposureMultiply,
    /// `T-EXP1` failing control: applies `expo_final` *after* `neutral_tone` instead of before,
    /// failing the linear doubling test and clipping highlights.
    ExposureAfterCurve,
    /// `HDR-3` failing control: simulates an adapter that lacks `Rgba16Float` multisampled support
    /// so [`crate::Renderer`] exercises the graceful display-route fallback and warning badge.
    ForceUnavailable,
    /// `HDR-3` failing control: bypasses the data-look refusal gate in [`validate_hdr_pane`].
    BypassDataRefusal,
    /// `T-EXP1` failing control: bypasses the [`EXPOSURE_EV_RANGE`] check in
    /// [`validate_exposure_ev`] and [`validate_hdr_pane`], accepting `1e30` without error.
    BypassExposureRange,
    /// `T-BLM6` failing control: allocates an unshared `1x Rgba16Float` resolve texture and
    /// `BloomPyramid` per pane instead of sharing one scratch chain across equal-sized panes,
    /// exceeding the `200 MiB` 4×1080p delta cap (`~232 MiB > 200 MiB`).
    ChainPerPane,
}

impl HdrControl {
    const fn shader_code(self) -> f32 {
        match self {
            Self::None
            | Self::ForceUnavailable
            | Self::BypassDataRefusal
            | Self::BypassExposureRange
            | Self::ChainPerPane => 0.0,
            Self::AverageBeforeTone => 1.0,
            Self::QuantiseRg11b10 => 2.0,
            Self::DoubleTone => 3.0,
            Self::SkipExposureMultiply => 4.0,
            Self::ExposureAfterCurve => 5.0,
        }
    }
}

/// Validated exposure-as-data setting for the HDR final pass (`TASK-S21-18`, `T-EXP1`).
///
/// Stores `exposure_ev` in stops within [`EXPOSURE_EV_RANGE`] (`-24.0..=24.0`), paired with the
/// sky-derived [`PreExposure`], [`Photometry`], and [`NightTone`]. `EV = 0.0` is the identity
/// (`scale = 1.0`, preserving `emissive-light.md` glow figures) and `EV = +1.0` doubles linear
/// light before `neutral_tone`. `TASK-S21-21` embeds `exposure_ev` inside `LookSpec::post`
/// (`PostSpec`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostExposure {
    /// Final-pass manual/trim exposure in stops, validated to [`EXPOSURE_EV_RANGE`] (`-24..=+24`).
    pub exposure_ev: f32,
    /// Sky-state pre-exposure (`PreExposure::IDENTITY` for day / un-pre-exposed scenes).
    pub pre_exposure: PreExposure,
    /// Photometric unit scale (`Photometry::DEFAULT` = `1e5 lx`).
    pub photometry: Photometry,
    /// Optional scotopic Purkinje blue-shift (`NightTone::Off` by default).
    pub night_tone: NightTone,
}

impl Default for PostExposure {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl PostExposure {
    /// Zero-EV identity: `exposure_ev = 0.0`, `PreExposure::IDENTITY`, `Photometry::DEFAULT`,
    /// `NightTone::Off`.
    pub const IDENTITY: Self = Self {
        exposure_ev: 0.0,
        pre_exposure: PreExposure::IDENTITY,
        photometry: Photometry::DEFAULT,
        night_tone: NightTone::Off,
    };

    /// Validates `exposure_ev` (stops in [`EXPOSURE_EV_RANGE`]) with [`PreExposure::IDENTITY`],
    /// [`Photometry::DEFAULT`], and [`NightTone::Off`].
    ///
    /// # Errors
    /// [`HdrRouteError::InvalidExposure`] when `exposure_ev` is NaN, infinite, or outside
    /// `-24.0..=24.0` stops.
    pub fn from_ev(exposure_ev: f32) -> Result<Self, HdrRouteError> {
        Self::new(exposure_ev, PreExposure::IDENTITY, Photometry::DEFAULT, NightTone::Off)
    }

    /// Validates and constructs a [`PostExposure`].
    ///
    /// # Errors
    /// [`HdrRouteError::InvalidExposure`] when `exposure_ev` is outside [`EXPOSURE_EV_RANGE`] or
    /// non-finite, `pre_exposure.ev` is non-finite or outside `0..=PRE_EXPOSURE_MAX_EV`, or
    /// `photometry` illuminances are not positive and finite.
    pub fn new(
        exposure_ev: f32,
        pre_exposure: PreExposure,
        photometry: Photometry,
        night_tone: NightTone,
    ) -> Result<Self, HdrRouteError> {
        let exposure_ev = validate_ev(exposure_ev).map_err(HdrRouteError::InvalidExposure)?;
        let candidate = Self { exposure_ev, pre_exposure, photometry, night_tone };
        candidate.validate()?;
        Ok(candidate)
    }

    /// Validates all fields of `self`, returning the validated `exposure_ev` in stops.
    ///
    /// # Errors
    /// [`HdrRouteError::InvalidExposure`] if any field is out of range or non-finite.
    pub fn validate(&self) -> Result<f32, HdrRouteError> {
        let ev = validate_ev(self.exposure_ev).map_err(HdrRouteError::InvalidExposure)?;
        if !self.pre_exposure.ev.is_finite()
            || self.pre_exposure.ev < 0.0
            || self.pre_exposure.ev > PRE_EXPOSURE_MAX_EV
        {
            return Err(HdrRouteError::InvalidExposure(ExposureError::NotFinite));
        }
        Photometry::new(self.photometry.unit_white_lux, self.photometry.sun_normal_lux)
            .map_err(HdrRouteError::InvalidExposure)?;
        Ok(ev)
    }

    /// Linear multiplier `2^exposure_ev` (`1.0` bit for bit when `exposure_ev == 0.0`).
    #[must_use]
    pub fn scale(&self) -> f32 {
        scale_for_ev(self.exposure_ev)
    }

    /// Validates `self` and lowers it into the 16-byte [`ExposureUniform`] read by `hdr.wgsl`.
    ///
    /// # Errors
    /// [`HdrRouteError::InvalidExposure`] when any field fails validation.
    pub fn to_uniform(&self) -> Result<ExposureUniform, HdrRouteError> {
        let ev = self.validate()?;
        ExposureUniform::new(self.pre_exposure, ev, self.photometry, self.night_tone)
            .map_err(HdrRouteError::InvalidExposure)
    }
}

/// Validates an exposure value in stops against [`EXPOSURE_EV_RANGE`], unless `control` is
/// [`HdrControl::BypassExposureRange`] (`T-EXP1` failing control).
///
/// # Errors
/// [`HdrRouteError::InvalidExposure`] when `ev` is NaN, infinite, or outside `-24.0..=24.0`.
pub fn validate_exposure_ev(ev: f32, control: HdrControl) -> Result<f32, HdrRouteError> {
    if control == HdrControl::BypassExposureRange {
        Ok(ev)
    } else {
        validate_ev(ev).map_err(HdrRouteError::InvalidExposure)
    }
}

/// Validates an already-built [`ExposureUniform`] against [`EXPOSURE_EV_RANGE`] and positivity /
/// finiteness invariants so direct struct literals cannot smuggle NaN or `1e30` into the HDR pass.
///
/// # Errors
/// [`ExposureError`] when `expo.ev`, `expo.pre`, `expo.cd_per_stored`, or `expo.night` is invalid.
pub fn validate_exposure_uniform(expo: &ExposureUniform) -> Result<(), ExposureError> {
    if !expo.ev.is_finite() || expo.ev <= 0.0 {
        return Err(ExposureError::NotFinite);
    }
    let min_scale = scale_for_ev(*EXPOSURE_EV_RANGE.start());
    let max_scale = scale_for_ev(*EXPOSURE_EV_RANGE.end());
    if expo.ev < min_scale {
        return Err(ExposureError::TooLow { ev: expo.ev.log2(), min: *EXPOSURE_EV_RANGE.start() });
    }
    if expo.ev > max_scale {
        return Err(ExposureError::TooHigh { ev: expo.ev.log2(), max: *EXPOSURE_EV_RANGE.end() });
    }
    if !expo.pre.is_finite() || expo.pre <= 0.0 {
        return Err(ExposureError::NotPositive("pre_exposure", f64::from(expo.pre)));
    }
    if !expo.cd_per_stored.is_finite() || expo.cd_per_stored <= 0.0 {
        return Err(ExposureError::NotPositive("cd_per_stored", f64::from(expo.cd_per_stored)));
    }
    if !expo.night.is_finite() {
        return Err(ExposureError::NotFinite);
    }
    Ok(())
}

/// Per-draw post-processing configuration for the HDR route (`TASK-S21-17`, extended by
/// `TASK-S21-18..22`).
///
/// Defaults to [`Self::OFF`] (`!is_active()`), where every pane skips the HDR route and draws
/// directly into `Rgba8UnormSrgb` byte-for-byte identically to pre-`TASK-S21-17`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrPost {
    /// Forces the `Rgba16Float` HDR route even when `bloom_strength == 0.0` and
    /// `exposure == ExposureUniform::IDENTITY` (`T-HDR1` and `T-HDR2`).
    pub forced: bool,
    /// Photometric exposure uniform (`ExposureUniform::IDENTITY` = `EV 0`, `pre 1`, no night tone).
    pub exposure: ExposureUniform,
    /// Energy-conserving linear bloom mix factor `k ∈ [0, 1]` (`mix(scene, bloom, k)`, `0.0` off).
    pub bloom_strength: f32,
    /// Separate linear bloom mix factor for the Sun disc (`0.003` default, a tenth of
    /// `0.03` lamp bloom, `docs/research/atmosphere.md` §§5.1, 8.2).
    pub sun_glare: f32,
    /// Radial point spread function for the bloom pyramid (`TASK-S21-19`,
    /// [`BloomPsf::DEFAULT_POWER_LAW`] default).
    pub bloom_psf: BloomPsf,
    /// Number of `Rgba16Float` bloom pyramid levels (`4..=7`, default [`DEFAULT_BLOOM_LEVELS`] = `6`).
    pub bloom_levels: u8,
    /// Bloom filter family (`DualKawase` for `Low`, `Cod13` for `Standard` / `High`, `TASK-S21-22`).
    pub bloom_filter: BloomFilter,
    /// Whether the full-resolution separable binomial-5 prefilter runs before downsampling (`High`
    /// quality tier, `TASK-S21-22`).
    pub bloom_prefilter: bool,
    /// Test-only bloom fault control ([`BloomControl::None`] in production).
    pub bloom_control: BloomControl,
    /// Forces `neutral_tone` across every sample even when `sample.a >= 0.5`.
    pub force_tone_all: bool,
    /// Luminance-preserving diagonal white-balance gain (`[1.0, 1.0, 1.0]` for `None`).
    pub white_balance: [f32; 3],
    /// Automatic exposure histogram metering mode (`Off`, `Instant`, or `Adaptive`).
    pub auto_exposure: AutoExposureSpec,
    /// Test-only auto-exposure histogram control (`Percentile50To95` in production).
    pub auto_exposure_control: AutoExposureControl,
    /// Test-only 8-bit sRGB dither control (`FixedSpatial` in production).
    pub dither_control: DitherControl,
    /// Frame counter passed only to `DitherControl::Temporal`.
    pub frame_index: u32,
    /// Test control switch (`HdrControl::None` in production).
    pub control: HdrControl,
}

impl Default for HdrPost {
    fn default() -> Self {
        Self::OFF
    }
}

impl HdrPost {
    /// Post effects off: every pane uses the display route with zero `Rgba16Float` targets.
    pub const OFF: Self = Self {
        forced: false,
        exposure: ExposureUniform::IDENTITY,
        bloom_strength: 0.0,
        sun_glare: DEFAULT_SUN_GLARE,
        bloom_psf: BloomPsf::DEFAULT_POWER_LAW,
        bloom_levels: DEFAULT_BLOOM_LEVELS,
        bloom_filter: BloomFilter::Cod13,
        bloom_prefilter: false,
        bloom_control: BloomControl::None,
        force_tone_all: false,
        white_balance: [1.0, 1.0, 1.0],
        auto_exposure: AutoExposureSpec::Off,
        auto_exposure_control: AutoExposureControl::Percentile50To95,
        dither_control: DitherControl::FixedSpatial,
        frame_index: 0,
        control: HdrControl::None,
    };

    /// Forced HDR route with `bloom_strength = 0.0` and `EV = 0.0` (`ExposureUniform::IDENTITY`),
    /// used by `T-HDR1`, `T-HDR2`, and `T-BLM4` parity tests against the display route.
    pub const FORCED_IDENTITY: Self = Self {
        forced: true,
        exposure: ExposureUniform::IDENTITY,
        bloom_strength: 0.0,
        sun_glare: DEFAULT_SUN_GLARE,
        bloom_psf: BloomPsf::DEFAULT_POWER_LAW,
        bloom_levels: DEFAULT_BLOOM_LEVELS,
        bloom_filter: BloomFilter::Cod13,
        bloom_prefilter: false,
        bloom_control: BloomControl::None,
        force_tone_all: false,
        white_balance: [1.0, 1.0, 1.0],
        auto_exposure: AutoExposureSpec::Off,
        auto_exposure_control: AutoExposureControl::Percentile50To95,
        dither_control: DitherControl::FixedSpatial,
        frame_index: 0,
        control: HdrControl::None,
    };

    /// Whether any post effect (or explicit forced HDR route / control) asks a shaded beauty pane
    /// to take the `Rgba16Float` HDR route.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.forced
            || self.bloom_strength != 0.0
            || self.exposure != ExposureUniform::IDENTITY
            || self.white_balance != [1.0, 1.0, 1.0]
            || self.auto_exposure != AutoExposureSpec::Off
            || self.control != HdrControl::None
            || self.bloom_control != BloomControl::None
            || self.dither_control != DitherControl::FixedSpatial
            || self.auto_exposure_control != AutoExposureControl::Percentile50To95
    }

    /// Returns a copy of `self` with `exposure_ev` (stops in [`EXPOSURE_EV_RANGE`]) validated and
    /// lowered into [`ExposureUniform`], keeping `PreExposure::IDENTITY` and `NightTone::Off`.
    ///
    /// # Errors
    /// [`HdrRouteError::InvalidExposure`] when `exposure_ev` is NaN, infinite, or outside
    /// `-24.0..=24.0` stops.
    pub fn with_exposure_ev(self, exposure_ev: f32) -> Result<Self, HdrRouteError> {
        self.with_post_exposure(PostExposure::from_ev(exposure_ev)?)
    }

    /// Returns a copy of `self` with `exposure` validated and lowered into [`ExposureUniform`].
    ///
    /// # Errors
    /// [`HdrRouteError::InvalidExposure`] when `exposure` fails validation.
    pub fn with_post_exposure(self, exposure: PostExposure) -> Result<Self, HdrRouteError> {
        let uniform = exposure.to_uniform()?;
        Ok(Self { exposure: uniform, ..self })
    }

    /// Effective final-pass exposure value in stops (`log2(exposure.ev)`).
    #[must_use]
    pub fn exposure_ev(&self) -> f32 {
        self.exposure.ev.log2()
    }

    /// Lowers a validated scene-data [`cav_sim::look::PostSpec`] into [`HdrPost`] (`TASK-S21-21`).
    ///
    /// Returns [`Self::OFF`] when `spec.quality == PostQuality::Off`.
    ///
    /// # Errors
    /// - [`HdrRouteError::InvalidExposure`] when `spec.exposure_ev` is out of range or non-finite.
    /// - [`HdrRouteError::InvalidBloomStrength`] when `spec.bloom.strength` is outside `0.0..=0.25`.
    /// - [`HdrRouteError::Bloom`] when `spec.bloom.levels` or `spec.bloom.psf` is invalid.
    pub fn from_spec(spec: cav_sim::look::PostSpec) -> Result<Self, HdrRouteError> {
        use cav_sim::look::{BloomPsfSpec, LookError, PostQuality};
        if let Err(err) = spec.validate() {
            return Err(match err {
                LookError::PostOnDataLook => HdrRouteError::DataLookRefused,
                LookError::InvalidExposureEv { ev } => {
                    HdrRouteError::InvalidExposure(validate_ev(ev).unwrap_err())
                }
                LookError::InvalidBloomStrength { .. } => HdrRouteError::InvalidBloomStrength,
                LookError::InvalidBloomLevels { levels } => {
                    HdrRouteError::Bloom(BloomError::InvalidLevels(usize::from(levels)))
                }
                LookError::InvalidBloomPsf(_) => match spec.bloom.psf {
                    BloomPsfSpec::Levels { len, .. } if !(4..=7).contains(&len) => {
                        HdrRouteError::Bloom(BloomError::InvalidLevels(usize::from(len)))
                    }
                    BloomPsfSpec::Levels { .. } => HdrRouteError::Bloom(BloomError::InvalidExplicitWeights),
                    _ => HdrRouteError::Bloom(BloomError::InvalidPsfRadius),
                },
                LookError::WeatherOnDataLook => HdrRouteError::DataLookRefused,
                LookError::InvalidWeather(msg) => HdrRouteError::Gpu(msg),
                LookError::SolarOnDataLook => HdrRouteError::DataLookRefused,
                LookError::InvalidSolar(msg) => HdrRouteError::Gpu(msg),
                LookError::EmissiveQualityOnDataLook => HdrRouteError::DataLookRefused,
                LookError::SkyOnDataLook => HdrRouteError::DataLookRefused,
                LookError::InvalidSky(msg) => HdrRouteError::Gpu(msg),
            });
        }
        if spec.quality == PostQuality::Off {
            return Ok(Self::OFF);
        }
        let night = match spec.scotopic {
            ScotopicSpec::Off => NightTone::Off,
            ScotopicSpec::BlueShift => NightTone::BlueShift,
        };
        let exposure =
            PostExposure::new(spec.exposure_ev, PreExposure::IDENTITY, Photometry::DEFAULT, night)?
                .to_uniform()?;
        let white_balance = match spec.white_balance {
            WhiteBalanceSpec::None => [1.0, 1.0, 1.0],
            WhiteBalanceSpec::SunZenith => {
                daylight::Daylight::sun_zenith_white_balance(&cav_core::atmosphere::Atmosphere::clear_50km())
            }
        };
        let (bloom_filter, bloom_prefilter, target_levels) = match spec.quality {
            PostQuality::Off => unreachable!(),
            PostQuality::Low => (BloomFilter::DualKawase, false, 4u8),
            PostQuality::Standard => (BloomFilter::Cod13, false, spec.bloom.levels.min(6)),
            PostQuality::High => (BloomFilter::Cod13, true, spec.bloom.levels.max(7)),
        };
        let (bloom_levels, bloom_psf) = match spec.bloom.psf {
            BloomPsfSpec::Levels { weights, len } => {
                if usize::from(target_levels) < usize::from(len) {
                    let sliced = &weights[..usize::from(target_levels)];
                    let psf = BloomPsf::explicit(sliced)
                        .or_else(|_| BloomPsf::uniform(usize::from(target_levels)))
                        .map_err(HdrRouteError::Bloom)?;
                    (target_levels, psf)
                } else {
                    (len, BloomPsf::from_spec(spec.bloom.psf).map_err(HdrRouteError::Bloom)?)
                }
            }
            _ => (target_levels, BloomPsf::from_spec(spec.bloom.psf).map_err(HdrRouteError::Bloom)?),
        };
        Ok(Self {
            forced: false,
            exposure,
            bloom_strength: spec.bloom.strength,
            sun_glare: spec.bloom.sun_glare,
            bloom_psf,
            bloom_levels,
            bloom_filter,
            bloom_prefilter,
            bloom_control: BloomControl::None,
            force_tone_all: false,
            white_balance,
            auto_exposure: spec.auto_exposure,
            auto_exposure_control: AutoExposureControl::Percentile50To95,
            dither_control: DitherControl::FixedSpatial,
            frame_index: 0,
            control: HdrControl::None,
        })
    }
}

/// Default per-frame GPU time budget for post-processing quality caps (`60 fps` budget, `16.0 ms`,
/// `TASK-S21-22`).
pub const DEFAULT_FRAME_TIME_CAP_MS: f64 = 16.0;

/// Default per-pane HDR colour + shared-chain memory cap (`256 MiB`, allowing `1080p` and `1440p`
/// while stepping down `4K` and oversized panes, `TASK-S21-22`).
pub const DEFAULT_PANE_MEMORY_CAP_BYTES: u64 = 256 << 20;

/// Maximum pixel count (`width * height`) allowed at [`PostQuality::High`] before stepping down
/// (`1440p` = `3 686 400 px`, `TASK-S21-22`).
pub const DEFAULT_MAX_HIGH_PIXELS: u64 = 3_700_000;

/// Maximum pixel count (`width * height`) allowed at [`PostQuality::Standard`] before stepping down
/// (`4K` `3840 × 2160 = 8 294 400 px` steps down, `TASK-S21-22`).
pub const DEFAULT_MAX_STANDARD_PIXELS: u64 = 6_000_000;

/// Reason a post-processing quality tier was stepped down by [`PostCaps`] (`TASK-S21-22`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapReason {
    /// Pane pixel count exceeded [`PostCaps::max_high_pixels`] or [`PostCaps::max_standard_pixels`].
    PaneSize,
    /// Estimated per-pane HDR colour + post-chain memory exceeded [`PostCaps::pane_memory_cap_bytes`].
    PaneMemory,
    /// Measured GPU frame time exceeded [`PostCaps::frame_time_cap_ms`].
    FrameTime,
}

impl CapReason {
    /// Short badge label formatted after `"post: capped (...)"` (merged into the `post:` header
    /// warning by `cav_app::header::warnings`).
    #[must_use]
    pub const fn badge_phrase(self) -> &'static str {
        match self {
            Self::PaneSize => "capped (pane size)",
            Self::PaneMemory => "capped (pane memory)",
            Self::FrameTime => "capped (frame time)",
        }
    }
}

/// Runtime caps and platform defaults for the bloom quality ladder (`TASK-S21-22`,
/// `docs/research/bloom-and-post.md` §§4.1, 4.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostCaps {
    /// Optional per-frame GPU time ceiling in milliseconds (`None` disables the time cap).
    pub frame_time_cap_ms: Option<f64>,
    /// Optional per-pane HDR colour-target + post-chain memory ceiling in bytes (`None` disables).
    pub pane_memory_cap_bytes: Option<u64>,
    /// Maximum pane pixels (`width * height`) permitted for [`PostQuality::High`].
    pub max_high_pixels: u64,
    /// Maximum pane pixels (`width * height`) permitted for [`PostQuality::Standard`].
    pub max_standard_pixels: u64,
    /// When `true` (web browser or phone viewport), the uncustomised beauty default
    /// ([`PostSpec::beauty`]) defaults to [`PostQuality::Off`].
    pub default_off: bool,
}

impl Default for PostCaps {
    fn default() -> Self {
        Self::desktop()
    }
}

impl PostCaps {
    /// Desktop default caps (`16.0 ms` frame time cap, `256 MiB` per-pane memory cap, `1440p`
    /// max `High`, `default_off = false`).
    #[must_use]
    pub const fn desktop() -> Self {
        Self {
            frame_time_cap_ms: Some(DEFAULT_FRAME_TIME_CAP_MS),
            pane_memory_cap_bytes: Some(DEFAULT_PANE_MEMORY_CAP_BYTES),
            max_high_pixels: DEFAULT_MAX_HIGH_PIXELS,
            max_standard_pixels: DEFAULT_MAX_STANDARD_PIXELS,
            default_off: false,
        }
    }

    /// Web browser default caps (`default_off = true`, `192 MiB` per-pane memory cap, `1080p` max
    /// `High`, `1440p` max `Standard`).
    #[must_use]
    pub const fn web() -> Self {
        Self {
            frame_time_cap_ms: Some(DEFAULT_FRAME_TIME_CAP_MS),
            pane_memory_cap_bytes: Some(192 << 20),
            max_high_pixels: 2_200_000,
            max_standard_pixels: DEFAULT_MAX_HIGH_PIXELS,
            default_off: true,
        }
    }

    /// Phone / compact touch viewport caps (`default_off = true`, `128 MiB` per-pane memory cap,
    /// stepping `1170 × 2532` panes down).
    #[must_use]
    pub const fn phone() -> Self {
        Self {
            frame_time_cap_ms: Some(DEFAULT_FRAME_TIME_CAP_MS),
            pane_memory_cap_bytes: Some(128 << 20),
            max_high_pixels: 1_500_000,
            max_standard_pixels: 2_500_000,
            default_off: true,
        }
    }

    /// Disables all caps and platform `Off` defaults (used for `PostCaps` failing controls).
    #[must_use]
    pub const fn uncapped() -> Self {
        Self {
            frame_time_cap_ms: None,
            pane_memory_cap_bytes: None,
            max_high_pixels: u64::MAX,
            max_standard_pixels: u64::MAX,
            default_off: false,
        }
    }
}

/// Estimates the `Rgba16Float` + `Rgba8UnormSrgb` colour-target and post-chain VRAM footprint in
/// bytes of one pane of `size = [width, height]` at `quality` and `levels` (`0` for `Off`).
#[must_use]
pub fn estimated_pane_hdr_bytes(size: [u32; 2], quality: PostQuality, levels: u8) -> u64 {
    if quality == PostQuality::Off {
        return 0;
    }
    let px = u64::from(size[0].max(1)) * u64::from(size[1].max(1));
    // 4x Rgba16Float (32 B/px) + 1x Rgba16Float resolve (8 B/px) + 1x Rgba8UnormSrgb (4 B/px) = 44 B/px.
    let colour_bytes = 44 * px;
    let tier_levels = match quality {
        PostQuality::Off => 0,
        PostQuality::Low => 4,
        PostQuality::Standard => usize::from(levels.clamp(4, 6)),
        PostQuality::High => usize::from(levels.clamp(7, 7)),
    };
    colour_bytes + pyramid_with_prefilter_byte_size(size, tier_levels, quality == PostQuality::High)
}

/// Outcome of applying [`PostCaps`] and any active frame-time step-down to a pane's [`PostSpec`].
#[derive(Clone, Debug, PartialEq)]
pub struct CappedPost {
    /// Effective [`PostSpec`] after platform defaults, pane-size, memory, and frame-time caps.
    pub effective: PostSpec,
    /// Active cap reasons in order of application.
    pub reasons: Vec<CapReason>,
    /// Formatted `"post: capped (...)"` badge note when any cap stepped the tier down, else `None`.
    pub note: Option<String>,
}

/// Applies [`PostCaps`] and an optional `time_cap_tier` ceiling to `spec` for a pane of `size`
/// pixels (`TASK-S21-22`).
#[must_use]
pub fn resolve_capped_post(
    spec: PostSpec,
    size: [u32; 2],
    caps: &PostCaps,
    time_cap_tier: Option<PostQuality>,
) -> CappedPost {
    let mut quality = spec.quality;
    let mut reasons = Vec::new();
    if caps.default_off && spec == PostSpec::beauty() {
        quality = PostQuality::Off;
    }
    if quality != PostQuality::Off {
        let px = u64::from(size[0].max(1)) * u64::from(size[1].max(1));
        if px > caps.max_standard_pixels && quality.rank() > PostQuality::Low.rank() {
            quality = PostQuality::Low;
            reasons.push(CapReason::PaneSize);
        } else if px > caps.max_high_pixels && quality.rank() > PostQuality::Standard.rank() {
            quality = PostQuality::Standard;
            reasons.push(CapReason::PaneSize);
        }
        if let Some(mem_cap) = caps.pane_memory_cap_bytes {
            let mut stepped = false;
            while quality != PostQuality::Off
                && estimated_pane_hdr_bytes(size, quality, spec.bloom.levels) > mem_cap
            {
                quality = quality.step_down();
                stepped = true;
            }
            if stepped {
                reasons.push(CapReason::PaneMemory);
            }
        }
        if let Some(cap_tier) = time_cap_tier
            && quality.rank() > cap_tier.rank()
        {
            quality = cap_tier;
            reasons.push(CapReason::FrameTime);
        }
    }
    let effective = PostSpec { quality, ..spec };
    let note = (!reasons.is_empty()).then(|| {
        let phrases: Vec<&str> = reasons.iter().map(|r| r.badge_phrase()).collect();
        format!("post: {}", phrases.join("; "))
    });
    CappedPost { effective, reasons, note }
}

/// Stateful per-frame GPU time cap tracker for [`crate::Renderer`] (`TASK-S21-22`), ignoring
/// stale in-flight [`crate::gpu_time::GpuFrameTimes`] submitted before the previous step-down.
#[derive(Clone, Debug, Default)]
pub(crate) struct PostCapState {
    requested_quality: Option<PostQuality>,
    time_cap_tier: Option<PostQuality>,
    last_decision_frame: u64,
    last_seen_frame: Option<u64>,
}

impl PostCapState {
    pub(crate) fn reset(&mut self) {
        self.requested_quality = None;
        self.time_cap_tier = None;
        self.last_decision_frame = 0;
        self.last_seen_frame = None;
    }

    /// Updates `time_cap_tier` from `latest_times` (non-blocking) if a newer post-decision GPU
    /// frame exceeded `caps.frame_time_cap_ms`.
    pub(crate) fn update(
        &mut self,
        requested: PostQuality,
        caps: &PostCaps,
        latest_times: Option<&crate::gpu_time::GpuFrameTimes>,
        submitted_count: u64,
    ) -> Option<PostQuality> {
        if self.requested_quality != Some(requested) {
            self.requested_quality = Some(requested);
            self.time_cap_tier = None;
            self.last_decision_frame = submitted_count;
        }
        let Some(cap_ms) = caps.frame_time_cap_ms else {
            self.time_cap_tier = None;
            return None;
        };
        if let Some(times) = latest_times
            && self.last_seen_frame != Some(times.frame)
        {
            self.last_seen_frame = Some(times.frame);
            if times.frame >= self.last_decision_frame && times.frame_ms > cap_ms {
                let current = self.time_cap_tier.map_or(requested, |t| t.min_tier(requested));
                let next = current.step_down();
                if next != current || self.time_cap_tier.is_none() {
                    self.time_cap_tier = Some(next);
                    self.last_decision_frame = submitted_count;
                }
            }
        }
        self.time_cap_tier
    }
}

/// Validates whether a pane of `(style, look)` is permitted to execute the HDR route and final pass
/// under `post`.
///
/// # Errors
/// - [`HdrRouteError::InvalidBloomStrength`] if `post.bloom_strength` is non-finite or outside
///   `[0.0, 1.0]`.
/// - [`HdrRouteError::InvalidExposure`] if `post.exposure` is non-finite or outside
///   [`EXPOSURE_EV_RANGE`] (unless `post.control == HdrControl::BypassExposureRange`).
/// - [`HdrRouteError::Bloom`] if `post.bloom_levels` or `post.bloom_psf` is invalid.
/// - [`HdrRouteError::DataLookRefused`] if `look.is_data_layers()` (unless
///   `post.control == HdrControl::BypassDataRefusal`).
/// - [`HdrRouteError::UnshadedStyleRefused`] if `style != DrawStyle::Shaded` (unless
///   `post.control == HdrControl::BypassDataRefusal`).
pub fn validate_hdr_pane(style: DrawStyle, look: LookSpec, post: &HdrPost) -> Result<(), HdrRouteError> {
    if !post.bloom_strength.is_finite() || !(0.0..=1.0).contains(&post.bloom_strength) {
        return Err(HdrRouteError::InvalidBloomStrength);
    }
    if !post.sun_glare.is_finite() || !(0.0..=1.0).contains(&post.sun_glare) {
        return Err(HdrRouteError::InvalidBloomStrength);
    }
    if post.white_balance.iter().any(|&c| !c.is_finite() || c <= 0.0) {
        return Err(HdrRouteError::InvalidExposure(ExposureError::NotPositive(
            "white_balance",
            f64::from(post.white_balance[0]),
        )));
    }
    if post.control != HdrControl::BypassExposureRange {
        validate_exposure_uniform(&post.exposure).map_err(HdrRouteError::InvalidExposure)?;
    }
    resolve_psf_weights(post.bloom_psf, DEFAULT_REFERENCE_HEIGHT_PX, usize::from(post.bloom_levels))
        .map_err(HdrRouteError::Bloom)?;
    if post.control != HdrControl::BypassDataRefusal {
        if look.is_data_layers() {
            return Err(HdrRouteError::DataLookRefused);
        }
        if style != DrawStyle::Shaded {
            return Err(HdrRouteError::UnshadedStyleRefused(style));
        }
    }
    Ok(())
}

/// 64-byte uniform block uploaded to `@group(0) @binding(3)` of `hdr.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct HdrFinalUniform {
    /// Photometric exposure uniform (`16` bytes).
    pub expo: ExposureUniform,
    /// `[bloom_strength, force_tone_all, control_code, bloom_clamp_edge]`.
    pub params: [f32; 4],
    /// `[wb_r, wb_g, wb_b, use_auto_exposure (0.0 or 1.0)]`.
    pub wb: [f32; 4],
    /// `[dither_mode (0=fixed, 1=temporal, 2=off), frame_index, 0.0, 0.0]`.
    pub dither: [f32; 4],
}

impl HdrFinalUniform {
    /// Lowers `post` into the GPU uniform layout read by `hdr.wgsl`.
    #[must_use]
    pub const fn of(post: &HdrPost) -> Self {
        let bloom_mode = if matches!(post.bloom_control, BloomControl::ClampToEdge) {
            1.0
        } else if matches!(post.bloom_filter, BloomFilter::DualKawase) {
            2.0
        } else {
            0.0
        };
        let dither_mode = match post.dither_control {
            DitherControl::FixedSpatial => 0.0,
            DitherControl::Temporal => 1.0,
            DitherControl::Off => 2.0,
        };
        let auto_on = match post.auto_exposure {
            AutoExposureSpec::Off => 0.0,
            AutoExposureSpec::Instant | AutoExposureSpec::Adaptive => 1.0,
        };
        Self {
            expo: post.exposure,
            params: [
                post.bloom_strength,
                if post.force_tone_all { 1.0 } else { 0.0 },
                post.control.shader_code(),
                bloom_mode,
            ],
            wb: [post.white_balance[0], post.white_balance[1], post.white_balance[2], auto_on],
            dither: [dither_mode, post.frame_index as f32, 0.0, 0.0],
        }
    }
}

// ---------------------------------------------------------------------------
// CPU `f32` reference twins (`T-HDR1`, `T-HDR2`)
// ---------------------------------------------------------------------------

/// Quantises a non-negative `f32` to an unsigned small float with a 5-bit exponent (bias `15`),
/// `mbits` mantissa bits (`6` for R/G11, `5` for B10), subnormals, and saturation (`hdr_formats.py`
/// `q_float`).
#[must_use]
pub fn quantise_ufloat(v: f32, mbits: u32, round_nearest: bool) -> f32 {
    let x = v.max(0.0);
    let e = x.max(2.0_f32.powi(-30)).log2().floor().max(-14.0);
    let step = 2.0_f32.powf(e - (mbits as f32));
    let q = if round_nearest { (x / step).round() } else { (x / step).floor() };
    let vmax = (2.0 - 2.0_f32.powi(-(mbits as i32))) * 32_768.0;
    (q * step).min(vmax)
}

/// Quantises a linear RGB triple to `Rg11b10Ufloat` (`6, 6, 5` mantissa bits).
#[must_use]
pub fn quantise_rg11b10(rgb: [f32; 3], round_nearest: bool) -> [f32; 3] {
    [
        quantise_ufloat(rgb[0], 6, round_nearest),
        quantise_ufloat(rgb[1], 6, round_nearest),
        quantise_ufloat(rgb[2], 5, round_nearest),
    ]
}

/// CPU `f32` twin of the display route on an MSAA pixel whose covered samples have linear pre-tone
/// radiances `samples`: runs [`daylight::tone`] on each sample, averages the tone-mapped linear RGB
/// across samples (as hardware `Rgba8UnormSrgb` MSAA resolve does), and encodes to 8-bit sRGB.
#[must_use]
pub fn display_route_msaa(samples: &[[f32; 3]]) -> [u8; 3] {
    assert!(!samples.is_empty(), "at least 1 MSAA sample");
    let inv = 1.0 / (samples.len() as f32);
    let mut sum = [0.0_f32; 3];
    for &s in samples {
        let t = daylight::tone(s.map(|v| v.max(0.0))).map(|v| v.clamp(0.0, 1.0));
        for c in 0..3 {
            sum[c] += t[c];
        }
    }
    sum.map(|v| to_code(srgb_encode(v * inv)))
}

/// CPU `f32` twin of `fs_resolve_hdr_msaa`: stores each sample in IEEE binary16 (`Rgba16Float`),
/// computes the plain arithmetic mean in `f32`, caps at `FRAMEBUFFER_CAP`, and stores in binary16
/// (`1x Rgba16Float`).
#[must_use]
pub fn resolve_bloom_plain_average(samples: &[[f32; 3]]) -> [f32; 3] {
    assert!(!samples.is_empty(), "at least 1 MSAA sample");
    let inv = 1.0 / (samples.len() as f32);
    let mut sum = [0.0_f32; 3];
    for &s in samples {
        let stored = cap_rgb(s.map(|v| v.max(0.0))).map(f16_round);
        for c in 0..3 {
            sum[c] += stored[c];
        }
    }
    cap_rgb(sum.map(|v| v * inv)).map(f16_round)
}

/// CPU `f32` twin of the `Rgba16Float` HDR route + `fs_hdr_final_msaa` on pre-tone linear MSAA
/// `samples` and resolved `bloom` under `post` at pixel `(0, 0)` without dither (use
/// [`final_pass_msaa_at`] when evaluating spatial/temporal dither across `(px, py)` coordinates).
#[must_use]
pub fn final_pass_msaa(samples: &[[f32; 3]], bloom: [f32; 3], post: &HdrPost) -> [u8; 3] {
    let no_dither = HdrPost { dither_control: DitherControl::Off, ..*post };
    final_pass_msaa_at(samples, bloom, &no_dither, 0, 0)
}

/// CPU `f32` twin of `fs_hdr_final_msaa` at explicit integer screen pixel `(px, py)`.
#[must_use]
pub fn final_pass_msaa_at(
    samples: &[[f32; 3]],
    bloom: [f32; 3],
    post: &HdrPost,
    px: u32,
    py: u32,
) -> [u8; 3] {
    assert!(!samples.is_empty(), "at least 1 MSAA sample");
    let stored: Vec<[f32; 3]> =
        samples.iter().map(|&s| cap_rgb(s.map(|v| v.max(0.0))).map(f16_round)).collect();
    let bloom_stored = bloom.map(|v| v.max(0.0));
    let k = post.bloom_strength.clamp(0.0, 1.0);
    let night = if post.exposure.night >= 0.5 { NightTone::BlueShift } else { NightTone::Off };
    let wb = post.white_balance;

    let shade_one = |mut scene_rgb: [f32; 3]| -> [f32; 3] {
        if post.control == HdrControl::QuantiseRg11b10 {
            scene_rgb = quantise_rg11b10(scene_rgb, true);
        }
        let mixed: [f32; 3] = std::array::from_fn(|c| scene_rgb[c] + (bloom_stored[c] - scene_rgb[c]) * k);
        if post.control == HdrControl::ExposureAfterCurve {
            let toned = daylight::tone(mixed).map(|v| v.max(0.0));
            let cd = luminance(toned) * post.exposure.cd_per_stored;
            let after = night_tone(night, toned.map(|v| v * post.exposure.ev), cd);
            return std::array::from_fn(|c| (after[c].max(0.0) * wb[c]).clamp(0.0, 1.0));
        }
        let exp_rgb = if post.control == HdrControl::SkipExposureMultiply {
            std::array::from_fn(|c| (mixed[c] * wb[c]).max(0.0))
        } else {
            let cd = luminance(mixed) * post.exposure.cd_per_stored;
            let exposed = night_tone(night, mixed.map(|v| v * post.exposure.ev), cd);
            std::array::from_fn(|c| (exposed[c].max(0.0) * wb[c]).max(0.0))
        };
        let mut toned = daylight::tone(exp_rgb);
        if post.control == HdrControl::DoubleTone {
            toned = daylight::tone(toned.map(|v| v.max(0.0)));
        }
        toned.map(|v| v.clamp(0.0, 1.0))
    };

    let encode = |lin: [f32; 3]| -> [u8; 3] {
        if post.dither_control == DitherControl::Off {
            lin.map(|v| to_code(srgb_encode(v)))
        } else {
            let _ = dither_offset_lsb(px, py, post.frame_index, post.dither_control);
            to_code_dithered(lin, px, py, post.frame_index, post.dither_control)
        }
    };

    if post.control == HdrControl::AverageBeforeTone {
        let inv = 1.0 / (stored.len() as f32);
        let mut mean = [0.0_f32; 3];
        for s in &stored {
            for c in 0..3 {
                mean[c] += s[c] * inv;
            }
        }
        return encode(shade_one(mean));
    }

    let inv = 1.0 / (stored.len() as f32);
    let mut sum = [0.0_f32; 3];
    for &s in &stored {
        let t = shade_one(s);
        for c in 0..3 {
            sum[c] += t[c];
        }
    }
    encode(sum.map(|v| v * inv))
}

// ---------------------------------------------------------------------------
// GPU pipelines and per-pane `Rgba16Float` targets
// ---------------------------------------------------------------------------

/// Compiled GPU pipelines, bind-group layouts, and persistent uniform/dummy resources for the HDR
/// bloom-resolve and per-sample final pass.
#[derive(Debug)]
pub struct HdrPipelines {
    samples: u32,
    resolve_layout: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::RenderPipeline,
    final_layout: wgpu::BindGroupLayout,
    final_pipeline: wgpu::RenderPipeline,
    bloom_sampler: wgpu::Sampler,
    bloom: BloomPipelines,
    uniform: TrackedBuffer,
    last_uniform: Mutex<Option<HdrFinalUniform>>,
    auto_exposure_out: TrackedBuffer,
    _zero_bloom: TrackedTexture,
    zero_bloom_view: wgpu::TextureView,
}

impl HdrPipelines {
    /// Compiles `tone.wgsl + exposure.wgsl + hdr.wgsl` and creates the `1x Rgba16Float` resolve and
    /// `1x Rgba8UnormSrgb` per-sample final-pass pipelines for `samples` samples per pixel.
    #[must_use]
    pub fn new(gpu: &Gpu, samples: u32) -> Self {
        let device = &gpu.device;
        let multisampled = samples > 1;
        let scene_binding = u32::from(!multisampled);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hdr"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });

        let scene_tex_entry = wgpu::BindGroupLayoutEntry {
            binding: scene_binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        };

        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hdr resolve"),
            entries: &[scene_tex_entry],
        });
        let resolve_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hdr resolve"),
            bind_group_layouts: &[Some(&resolve_layout)],
            immediate_size: 0,
        });
        let resolve_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hdr resolve"),
            layout: Some(&resolve_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_hdr"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if multisampled { "fs_resolve_hdr_msaa" } else { "fs_resolve_hdr_single" }),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let final_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hdr final"),
            entries: &[
                scene_tex_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<HdrFinalUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<AutoExposureOutput>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let final_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hdr final"),
            bind_group_layouts: &[Some(&final_layout)],
            immediate_size: 0,
        });
        let final_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hdr final"),
            layout: Some(&final_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_hdr"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if multisampled { "fs_hdr_final_msaa" } else { "fs_hdr_final_single" }),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOUR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        cav_prof::count!(work, "gpu.buffers_created", 2);
        let uniform = tracked::buffer(
            gpu,
            K::Globals,
            "hdr final uniform",
            size_of::<HdrFinalUniform>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let auto_exposure_out = tracked::buffer_init(
            gpu,
            K::Other,
            "hdr auto exposure out",
            bytemuck::bytes_of(&AutoExposureOutput::default()),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let zero_bloom = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("hdr zero bloom"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let zero_bloom_view = zero_bloom.create_view(&wgpu::TextureViewDescriptor::default());

        let bloom_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hdr bloom linear clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let bloom = BloomPipelines::new(gpu);

        Self {
            samples,
            resolve_layout,
            resolve_pipeline,
            final_layout,
            final_pipeline,
            bloom_sampler,
            bloom,
            uniform,
            last_uniform: Mutex::new(None),
            auto_exposure_out,
            _zero_bloom: zero_bloom,
            zero_bloom_view,
        }
    }

    /// Accessor to the compiled bloom pyramid pipelines (`TASK-S21-19`).
    #[must_use]
    pub const fn bloom(&self) -> &BloomPipelines {
        &self.bloom
    }

    pub(crate) const fn auto_exposure_out(&self) -> &TrackedBuffer {
        &self.auto_exposure_out
    }

    /// Uploads `HdrFinalUniform::of(post)` and encodes `"hdr resolve"` (`1x Rgba16Float` plain
    /// linear average), optional auto-exposure histogram & reduction (`cs_luminance_histogram`,
    /// `cs_luminance_reduce`), optional `< 6 px` emitter splat passes (`cs_emitter_splat`,
    /// `"emitter bloom splat"`, `"emitter scene readd"`), optional Sun/Moon disc splat passes
    /// (`cs_sky_disc_splat`, `"sky disc bloom splat"`, `"sky disc scene readd"`), optional bloom
    /// pyramid passes when `post.bloom_strength > 0.0`, and `"hdr final"`.
    ///
    /// Returns `(passes_encoded, draw_calls_encoded, compute_dispatches, indirect_draws, bytes_uploaded)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        gpu: &Gpu,
        encoder: &mut wgpu::CommandEncoder,
        targets: &HdrPaneTargets,
        pane_size: [u32; 2],
        resolve_scratch: &mut HdrResolveScratch,
        pyramid: &mut BloomPyramid,
        auto_exposure: &mut Option<AutoExposureGpu>,
        workgroups_override: Option<u32>,
        colour_view: &wgpu::TextureView,
        bg_cache: Option<&crate::renderer::PaneBindGroupCache>,
        post: &HdrPost,
        mut splat: Option<crate::emitter_splat::HdrSplatContext<'_>>,
        mut sky_splat: Option<crate::sky::HdrSkyDiscSplatContext<'_>>,
        mut sky_stars: Option<crate::sky::HdrSkyStarsContext<'_>>,
        timing: &mut crate::gpu_time::FrameTiming<'_>,
    ) -> (u64, u64, u64, u64, u64) {
        let u = HdrFinalUniform::of(post);
        let uniform_bytes = {
            let mut last = self.last_uniform.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if *last == Some(u) {
                0
            } else {
                tracked::write_buffer(gpu, &self.uniform, 0, bytemuck::bytes_of(&u));
                *last = Some(u);
                size_of::<HdrFinalUniform>() as u64
            }
        };

        if post.bloom_strength <= 0.0 && post.auto_exposure == AutoExposureSpec::Off && sky_stars.is_none() {
            if post.control != HdrControl::ChainPerPane {
                *targets.per_pane_chain.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
            *targets.last_resolved.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            let mut final_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr final"),
                timestamp_writes: timing.render_writes("gpu.hdr_final"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: colour_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            final_pass.set_pipeline(&self.final_pipeline);
            final_pass.set_bind_group(0, &targets.final_zero_bind_group, &[]);
            final_pass.draw(0..3, 0..1);
            return (1, 1, 0, 0, uniform_bytes);
        }

        let mut encode_chain =
            |resolved_view: &wgpu::TextureView,
             source_id: u64,
             active_pyramid: &mut BloomPyramid,
             auto_expo_opt: &mut Option<AutoExposureGpu>,
             splat_opt: &mut Option<crate::emitter_splat::HdrSplatContext<'_>>,
             sky_splat_opt: &mut Option<crate::sky::HdrSkyDiscSplatContext<'_>>,
             sky_stars_opt: &mut Option<crate::sky::HdrSkyStarsContext<'_>>,
             timing: &mut crate::gpu_time::FrameTiming<'_>| {
                {
                    let mut resolve_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("hdr resolve"),
                        timestamp_writes: timing.render_writes("gpu.hdr_resolve"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: resolved_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    resolve_pass.set_pipeline(&self.resolve_pipeline);
                    resolve_pass.set_bind_group(0, &targets.resolve_bind_group, &[]);
                    resolve_pass.draw(0..3, 0..1);
                }

                let (ae_passes, ae_dispatches, ae_bytes) = if post.auto_exposure != AutoExposureSpec::Off {
                    let ae = auto_expo_opt.get_or_insert_with(|| AutoExposureGpu::new(gpu));
                    let manual_ev = post.exposure.ev.log2();
                    ae.encode(
                        gpu,
                        encoder,
                        source_id,
                        resolved_view,
                        &self.auto_exposure_out,
                        pane_size,
                        post.auto_exposure,
                        manual_ev,
                        post.auto_exposure_control,
                        workgroups_override,
                        timing,
                    )
                } else {
                    (0, 0, 0)
                };

                let (splat_passes, splat_draws, splat_dispatches, splat_indirect, splat_bytes) =
                    if post.bloom_strength > 0.0
                        && let Some(ctx) = splat_opt.as_mut()
                    {
                        let input = crate::emitter_splat::EmitterSplatInput {
                            emitter_quads: ctx.emitter_quads,
                            uniform: ctx.uniform,
                            glow_palette: ctx.buffers.glow_palette,
                            colour_palette: ctx.buffers.colour_palette,
                            slots: ctx.buffers.slots,
                            draws: ctx.buffers.draws,
                            culled: ctx.buffers.culled,
                            world_stamp: Some(ctx.buffers.stamp),
                            resolved_depth_view: ctx.resolved_depth_view,
                            resolve_scratch_view: resolved_view,
                            hdr_scene_view: &targets.scene_view,
                            hdr_depth_view: ctx.hdr_depth_view,
                        };
                        ctx.pipelines.encode(gpu, encoder, ctx.state, &input, bg_cache, timing)
                    } else {
                        (0, 0, 0, 0, 0)
                    };

                let (sky_passes, sky_draws, sky_dispatches, sky_indirect, sky_bytes) = if post.bloom_strength
                    > 0.0
                    && let Some(ctx) = sky_splat_opt.as_mut()
                {
                    ctx.pipelines.encode(
                        gpu,
                        encoder,
                        ctx.state,
                        ctx.sky_bind_group,
                        ctx.milky_way_bind_group,
                        ctx.resolved_depth_view,
                        resolved_view,
                        &targets.scene_view,
                        ctx.hdr_depth_view,
                        bg_cache,
                        timing,
                    )
                } else {
                    (0, 0, 0, 0, 0)
                };

                let (star_passes, star_draws, star_dispatches, star_indirect, star_bytes) =
                    if let Some(ctx) = sky_stars_opt.as_mut() {
                        ctx.pipelines.encode(
                            gpu,
                            encoder,
                            ctx.state,
                            ctx.sky_bind_group,
                            ctx.resolved_depth_view,
                            resolved_view,
                            &targets.scene_view,
                            ctx.hdr_depth_view,
                            bg_cache,
                            ctx.stars,
                            ctx.photometry,
                            ctx.bloom_active && post.bloom_strength > 0.0,
                            timing,
                        )
                    } else {
                        (0, 0, 0, 0, 0)
                    };

                let (bloom_passes, bloom_draws, bloom_bytes, use_bloom_view) = if post.bloom_strength > 0.0 {
                    let weights = resolve_psf_weights(
                        post.bloom_psf,
                        pane_size[1].max(1),
                        usize::from(post.bloom_levels),
                    )
                    .expect("validated before draw");
                    let (bp, bd, bb) = self.bloom.encode_filtered(
                        gpu,
                        encoder,
                        active_pyramid,
                        source_id,
                        resolved_view,
                        pane_size,
                        &weights,
                        post.bloom_filter,
                        post.bloom_prefilter,
                        post.bloom_control,
                        None,
                        timing,
                    );
                    targets.ensure_final_bloom_bind_group(gpu, self, active_pyramid);
                    (bp, bd, bb, true)
                } else {
                    (0, 0, 0, false)
                };

                {
                    let bloom_bg_guard = use_bloom_view.then(|| {
                        targets
                            .final_bloom_bind_group
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                    });
                    let final_bg = match bloom_bg_guard.as_ref() {
                        Some(guard) => &guard.as_ref().expect("created above").1,
                        None => &targets.final_zero_bind_group,
                    };
                    let mut final_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("hdr final"),
                        timestamp_writes: timing.render_writes("gpu.hdr_final"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: colour_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    final_pass.set_pipeline(&self.final_pipeline);
                    final_pass.set_bind_group(0, final_bg, &[]);
                    final_pass.draw(0..3, 0..1);
                }
                (
                    2 + ae_passes + splat_passes + sky_passes + star_passes + bloom_passes,
                    2 + splat_draws + sky_draws + star_draws + bloom_draws,
                    ae_dispatches + splat_dispatches + sky_dispatches + star_dispatches,
                    splat_indirect + sky_indirect + star_indirect,
                    uniform_bytes + ae_bytes + splat_bytes + sky_bytes + star_bytes + bloom_bytes,
                )
            };

        if post.control == HdrControl::ChainPerPane {
            let mut per_pane_guard =
                targets.per_pane_chain.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let chain = per_pane_guard.get_or_insert_with(|| Box::new(PerPaneChain::new(gpu, pane_size)));
            if chain.size != pane_size {
                **chain = PerPaneChain::new(gpu, pane_size);
            }
            *targets.last_resolved.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(Arc::downgrade(&chain.resolved_tex));
            let chain_mut = &mut **chain;
            return encode_chain(
                &chain_mut.resolved_view,
                chain_mut.source_id,
                &mut chain_mut.pyramid,
                auto_exposure,
                &mut splat,
                &mut sky_splat,
                &mut sky_stars,
                timing,
            );
        }

        // Release any leftover per-pane chain if this pane previously ran the `ChainPerPane` control.
        *targets.per_pane_chain.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let (resolved_arc, resolved_view, resolve_source_id) = resolve_scratch.ensure(gpu, pane_size);
        *targets.last_resolved.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some(Arc::downgrade(resolved_arc));
        encode_chain(
            resolved_view,
            resolve_source_id,
            pyramid,
            auto_exposure,
            &mut splat,
            &mut sky_splat,
            &mut sky_stars,
            timing,
        )
    }
}

/// Shared `1x Rgba16Float` plain-average bloom-resolve scratch texture owned by [`HdrGpuState`]
/// and reused sequentially across equal-sized HDR panes (`TASK-S21-22`, saving `8 B/px` = `15.82 MiB`
/// per additional 1080p pane).
#[derive(Debug, Default)]
pub(crate) struct HdrResolveScratch {
    size: [u32; 2],
    source_id: u64,
    tex: Option<Arc<TrackedTexture>>,
    view: Option<wgpu::TextureView>,
}

impl HdrResolveScratch {
    pub(crate) const fn new() -> Self {
        Self { size: [0, 0], source_id: 0, tex: None, view: None }
    }

    pub(crate) fn clear(&mut self) {
        self.view = None;
        self.tex = None;
        self.size = [0, 0];
        self.source_id = 0;
    }

    pub(crate) fn ensure(
        &mut self,
        gpu: &Gpu,
        size: [u32; 2],
    ) -> (&Arc<TrackedTexture>, &wgpu::TextureView, u64) {
        let size = [size[0].max(1), size[1].max(1)];
        if self.size != size || self.tex.is_none() {
            self.clear();
            let extent = wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 };
            let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC;
            let tex = Arc::new(tracked::texture(
                gpu,
                K::Targets,
                &wgpu::TextureDescriptor {
                    label: Some("hdr resolve scratch"),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: HDR_FORMAT,
                    usage,
                    view_formats: &[],
                },
            ));
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.size = size;
            self.source_id = next_bloom_source_id();
            self.tex = Some(tex);
            self.view = Some(view);
        }
        (
            self.tex.as_ref().expect("allocated above"),
            self.view.as_ref().expect("allocated above"),
            self.source_id,
        )
    }
}

/// Unshared per-pane `1x Rgba16Float` resolve + `BloomPyramid` allocated ONLY under
/// [`HdrControl::ChainPerPane`] (`T-BLM6b` paired failing control).
#[derive(Debug)]
pub(crate) struct PerPaneChain {
    pub(crate) size: [u32; 2],
    pub(crate) source_id: u64,
    pub(crate) resolved_tex: Arc<TrackedTexture>,
    pub(crate) resolved_view: wgpu::TextureView,
    pub(crate) pyramid: BloomPyramid,
}

impl PerPaneChain {
    fn new(gpu: &Gpu, size: [u32; 2]) -> Self {
        let size = [size[0].max(1), size[1].max(1)];
        let extent = wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let resolved_tex = Arc::new(tracked::texture(
            gpu,
            K::Targets,
            &wgpu::TextureDescriptor {
                label: Some("pane, unshared hdr resolved"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage,
                view_formats: &[],
            },
        ));
        let resolved_view = resolved_tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            size,
            source_id: next_bloom_source_id(),
            resolved_tex,
            resolved_view,
            pyramid: BloomPyramid::new(),
        }
    }
}

/// Per-pane `Rgba16Float` scene target (`samples`× multisampled linear HDR scene target) and
/// cached bind groups, allocated lazily only on beauty panes with an active post route. The `1x`
/// resolve scratch and bloom pyramid are shared across equal-sized panes in `HdrGpuState`.
#[derive(Debug)]
pub(crate) struct HdrPaneTargets {
    pub(crate) pipelines_id: usize,
    pub(crate) samples: u32,
    pub(crate) _scene_tex: TrackedTexture,
    pub(crate) scene_view: wgpu::TextureView,
    pub(crate) resolve_pipeline: wgpu::RenderPipeline,
    pub(crate) resolve_bind_group: wgpu::BindGroup,
    pub(crate) final_zero_bind_group: wgpu::BindGroup,
    pub(crate) final_bloom_bind_group: Mutex<Option<(u64, wgpu::BindGroup)>>,
    pub(crate) last_resolved: Mutex<Option<Weak<TrackedTexture>>>,
    pub(crate) per_pane_chain: Mutex<Option<Box<PerPaneChain>>>,
}

impl HdrPaneTargets {
    pub(crate) fn new(gpu: &Gpu, size: [u32; 2], samples: u32, pipelines: &HdrPipelines) -> Self {
        debug_assert_eq!(samples, pipelines.samples);
        let extent =
            wgpu::Extent3d { width: size[0].max(1), height: size[1].max(1), depth_or_array_layers: 1 };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let scene_tex = tracked::texture(
            gpu,
            K::Targets,
            &wgpu::TextureDescriptor {
                label: Some("pane, hdr scene"),
                size: extent,
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage,
                view_formats: &[],
            },
        );
        let view_desc = wgpu::TextureViewDescriptor::default();
        let scene_view = scene_tex.create_view(&view_desc);
        let scene_binding = u32::from(samples <= 1);
        let resolve_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hdr resolve"),
            layout: &pipelines.resolve_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: scene_binding,
                resource: wgpu::BindingResource::TextureView(&scene_view),
            }],
        });
        let final_zero_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hdr final zero bloom"),
            layout: &pipelines.final_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: scene_binding,
                    resource: wgpu::BindingResource::TextureView(&scene_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&pipelines.zero_bloom_view),
                },
                wgpu::BindGroupEntry { binding: 3, resource: pipelines.uniform.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pipelines.auto_exposure_out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&pipelines.bloom_sampler),
                },
            ],
        });
        Self {
            pipelines_id: std::ptr::from_ref(pipelines).addr(),
            samples,
            _scene_tex: scene_tex,
            scene_view,
            resolve_pipeline: pipelines.resolve_pipeline.clone(),
            resolve_bind_group,
            final_zero_bind_group,
            final_bloom_bind_group: Mutex::new(None),
            last_resolved: Mutex::new(None),
            per_pane_chain: Mutex::new(None),
        }
    }

    fn ensure_final_bloom_bind_group(&self, gpu: &Gpu, pipelines: &HdrPipelines, pyramid: &BloomPyramid) {
        let gen_id = pyramid.generation();
        let mut guard = self.final_bloom_bind_group.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.as_ref().is_some_and(|(id, _)| *id == gen_id) {
            return;
        }
        let top_view = pyramid.top_view().expect("bloom pyramid populated");
        let scene_binding = u32::from(self.samples <= 1);
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hdr final bloom"),
            layout: &pipelines.final_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: scene_binding,
                    resource: wgpu::BindingResource::TextureView(&self.scene_view),
                },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(top_view) },
                wgpu::BindGroupEntry { binding: 3, resource: pipelines.uniform.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pipelines.auto_exposure_out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&pipelines.bloom_sampler),
                },
            ],
        });
        *guard = Some((gen_id, bg));
    }
}

/// Reads back a single-sample `Rgba16Float` texture into `width × height` linear RGB `[f32; 3]`
/// triples (rows top to bottom), using a temporary tracked `GpuMemoryKind::Readback` staging buffer
/// so `GpuLedger` returns to `0` `Readback` live bytes before returning.
///
/// # Errors
/// When `texture` is not `1`-sample `Rgba16Float`, or when GPU read-back fails.
pub fn read_rgba16float_rgb(gpu: &Gpu, texture: &wgpu::Texture) -> Result<Vec<[f32; 3]>, String> {
    if texture.format() != HDR_FORMAT || texture.sample_count() != 1 {
        return Err(format!(
            "expected a 1-sample Rgba16Float texture, got {:?} at {} samples",
            texture.format(),
            texture.sample_count()
        ));
    }
    let (w, h) = (texture.width(), texture.height());
    let row_bytes = w * 8;
    let padded_row = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = tracked::buffer(
        gpu,
        K::Readback,
        "hdr rgba16float readback",
        u64::from(padded_row) * u64::from(h),
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hdr rgba16float readback") });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: staging.raw(),
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    let raw = gpu.read_buffer(staging.raw())?;
    drop(staging);

    let mut out = Vec::with_capacity((w as usize) * (h as usize));
    for y in 0..h {
        let start = (y * padded_row) as usize;
        let row = &raw[start..start + (row_bytes as usize)];
        for texel in row.as_chunks::<8>().0 {
            out.push([
                f16_from_bits(u16::from_le_bytes([texel[0], texel[1]])),
                f16_from_bits(u16::from_le_bytes([texel[2], texel[3]])),
                f16_from_bits(u16::from_le_bytes([texel[4], texel[5]])),
            ]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_gpu::memory::texture_byte_size;

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Uniform float in `[0.0, 1.0)`.
        fn unit(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
        }

        fn u8_byte(&mut self) -> u8 {
            (self.next_u64() & 0xff) as u8
        }
    }

    fn srgb_decode_u8(b: u8) -> f32 {
        let c = f32::from(b) / 255.0;
        if c <= 0.040_45 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }

    fn validate_wgsl(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    /// `HDR-0`: `tone.wgsl` is the single shared WGSL tone-curve implementation across
    /// `world_render`, `sky`, and `hdr`; `hdr::shader_source()` validates in `naga`; and
    /// `HdrPost::OFF` is inactive by default.
    #[test]
    fn hdr0_shared_tone_wgsl_and_hdr_shader_validate_in_naga() {
        assert_eq!(size_of::<HdrFinalUniform>(), 64);
        assert_eq!(HdrPost::default(), HdrPost::OFF);
        assert!(!HdrPost::OFF.is_active());
        assert!(HdrPost::FORCED_IDENTITY.is_active());

        assert!(TONE_WGSL.contains("fn neutral_tone("));
        assert!(!include_str!("daylight.wgsl").contains("fn daylight_tone("));
        assert!(!include_str!("sky.wgsl").contains("fn sky_tone("));
        assert!(!include_str!("hdr.wgsl").contains("6.25 *"));

        let full = shader_source();
        assert_eq!(validate_wgsl(full), Ok(()));

        // Paired controls: omitting `tone.wgsl` or `exposure.wgsl` fails `naga` validation.
        let without_tone = format!("{}\n{}", include_str!("exposure.wgsl"), include_str!("hdr.wgsl"));
        assert!(validate_wgsl(&without_tone).is_err(), "hdr.wgsl requires tone.wgsl");
        let without_expo = format!("{}\n{}", include_str!("tone.wgsl"), include_str!("hdr.wgsl"));
        assert!(validate_wgsl(&without_expo).is_err(), "hdr.wgsl requires exposure.wgsl");
    }

    /// `T-HDR1`: across 400 000 deterministic linear colours (`hdr_formats.py` §Q), `rgba16float`
    /// (`f16_round`) stays within `<= 1` sRGB code (`0` colours differ by `>= 2` codes, `~1.98 %`
    /// differ by `1` code), whereas `Rg11b10Ufloat` shifts `~36.1 %` (`> 30 %`) with `>= 2`-code
    /// errors and linear `Rgba8Unorm` shifts `~88.6 %` (`max >= 150`).
    #[test]
    fn t_hdr1_rgba16float_round_trip_stays_within_one_code_and_rg11b10_control_fails() {
        const N: usize = 400_000;
        let mut rng = SplitMix64(0x5211_7001_CAFE_BEEF);
        let ln_lo = 0.02_f32.ln();
        let ln_mid = 1.5_f32.ln();
        let ln_hi = 8.0_f32.ln();

        let mut f16_one_plus = 0usize;
        let mut f16_two_plus = 0usize;
        let mut f16_max = 0u8;

        let mut rg11_near_one_plus = 0usize;
        let mut rg11_near_two_plus = 0usize;
        let mut rg11_near_max = 0u8;

        let mut rg11_trunc_one_plus = 0usize;
        let mut rg11_trunc_max = 0u8;

        let mut unorm8_one_plus = 0usize;
        let mut unorm8_max = 0u8;

        let encode_rgb = |lin: [f32; 3]| daylight::tone(lin).map(|v| to_code(srgb_encode(v)));
        let max_diff = |a: [u8; 3], b: [u8; 3]| (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap_or(0);

        for _ in 0..N {
            let alb =
                [srgb_decode_u8(rng.u8_byte()), srgb_decode_u8(rng.u8_byte()), srgb_decode_u8(rng.u8_byte())];
            let mult = if rng.unit() < 0.2 {
                (rng.unit() * ln_hi).exp()
            } else {
                (ln_lo + rng.unit() * (ln_mid - ln_lo)).exp()
            };
            let c = alb.map(|a| a * mult);
            let ref_code = encode_rgb(c);

            let d_f16 = max_diff(encode_rgb(c.map(f16_round)), ref_code);
            f16_one_plus += usize::from(d_f16 >= 1);
            f16_two_plus += usize::from(d_f16 >= 2);
            f16_max = f16_max.max(d_f16);

            let d_rg11 = max_diff(encode_rgb(quantise_rg11b10(c, true)), ref_code);
            rg11_near_one_plus += usize::from(d_rg11 >= 1);
            rg11_near_two_plus += usize::from(d_rg11 >= 2);
            rg11_near_max = rg11_near_max.max(d_rg11);

            let d_rg11_t = max_diff(encode_rgb(quantise_rg11b10(c, false)), ref_code);
            rg11_trunc_one_plus += usize::from(d_rg11_t >= 1);
            rg11_trunc_max = rg11_trunc_max.max(d_rg11_t);

            let c_u8 = c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() / 255.0);
            let d_u8 = max_diff(encode_rgb(c_u8), ref_code);
            unorm8_one_plus += usize::from(d_u8 >= 1);
            unorm8_max = unorm8_max.max(d_u8);
        }

        let f16_pct = 100.0 * (f16_one_plus as f64) / (N as f64);
        let rg11_pct = 100.0 * (rg11_near_one_plus as f64) / (N as f64);
        let rg11_t_pct = 100.0 * (rg11_trunc_one_plus as f64) / (N as f64);
        let u8_pct = 100.0 * (unorm8_one_plus as f64) / (N as f64);
        println!(
            "T-HDR1 (400k colours): f16 >=1={f16_pct:.2}% (>=2={f16_two_plus}, max={f16_max}); \
             rg11_near >=1={rg11_pct:.2}% (>=2={rg11_near_two_plus}, max={rg11_near_max}); \
             rg11_trunc >=1={rg11_t_pct:.2}% (max={rg11_trunc_max}); \
             u8_linear >=1={u8_pct:.2}% (max={unorm8_max})"
        );

        assert_eq!(f16_two_plus, 0, "rgba16float must have 0 colours differing by >= 2 codes");
        assert!(f16_max <= 1, "rgba16float max diff must be <= 1, got {f16_max}");
        assert!(
            (1.5..=2.5).contains(&f16_pct),
            "expected ~1.98 % 1-code shifts for rgba16float, measured {f16_pct:.2} %"
        );

        // Paired failing controls:
        assert!(
            rg11_pct > 30.0 && rg11_near_two_plus > 0 && rg11_near_max >= 2,
            "rg11b10ufloat (nearest) control must shift > 30 % and produce >= 2-code errors: \
             {rg11_pct:.2} %, >=2={rg11_near_two_plus}, max={rg11_near_max}"
        );
        assert!(
            rg11_t_pct > 50.0 && rg11_trunc_max >= 4,
            "rg11b10ufloat (truncate) control: {rg11_t_pct:.2} %, max={rg11_trunc_max}"
        );
        assert!(
            u8_pct > 85.0 && unorm8_max >= 150,
            "rgba8unorm linear control: {u8_pct:.2} %, max={unorm8_max}"
        );

        // Double-tone control shifts mid-tones by a second -0.04 offset (>= 6 codes):
        let mid = [[0.35_f32, 0.45, 0.55]];
        let single_code = final_pass_msaa(&mid, [0.0; 3], &HdrPost::FORCED_IDENTITY);
        let double_post = HdrPost { control: HdrControl::DoubleTone, ..HdrPost::FORCED_IDENTITY };
        let double_code = final_pass_msaa(&mid, [0.0; 3], &double_post);
        assert!(max_diff(single_code, double_code) >= 6, "{single_code:?} vs {double_code:?}");
    }

    /// `T-HDR2`: on a 4x MSAA emitter edge (`radiance 10.0` over `0.2` background, `1..3` of `4`
    /// samples covered), per-sample `neutral_tone` matches the display route (`163`, `200`, `229`)
    /// within `<= 2` codes (`0` codes diff measured) while `1x Rgba16Float` bloom resolve preserves
    /// the exact plain linear average (`2.65`, `5.10`, `7.55`); averaging HDR samples before the
    /// tone curve is `+89` codes off (`252` vs `163`), and Karis resolve is `+25..+44` codes off.
    #[test]
    fn t_hdr2_per_sample_tone_preserves_emitter_msaa_edge_and_average_first_is_89_codes_off() {
        let bg = [0.2_f32; 3];
        let avg_control = HdrPost { control: HdrControl::AverageBeforeTone, ..HdrPost::FORCED_IDENTITY };

        for e in [1.0_f32, 10.0, 100.0, 1000.0] {
            for k in 1..=3usize {
                let samples: [[f32; 3]; 4] = std::array::from_fn(|i| if i < k { [e; 3] } else { bg });
                let display = display_route_msaa(&samples);
                let hdr = final_pass_msaa(&samples, [0.0; 3], &HdrPost::FORCED_IDENTITY);
                let diff = (0..3).map(|c| display[c].abs_diff(hdr[c])).max().unwrap();
                assert!(
                    diff <= 2,
                    "E={e}, k={k}: HDR {hdr:?} must be within <= 2 codes of display {display:?} (diff={diff})"
                );

                let bloom_resolved = resolve_bloom_plain_average(&samples);
                let exact_mean = ((k as f32) * e + ((4 - k) as f32) * 0.2) * 0.25;
                let rel_err = (bloom_resolved[1] - exact_mean).abs() / exact_mean;
                assert!(
                    rel_err <= 1.0e-3,
                    "E={e}, k={k}: bloom resolve {} != plain linear mean {exact_mean} (rel={rel_err})",
                    bloom_resolved[1]
                );

                if (e - 10.0).abs() < 1.0e-6 && k == 1 {
                    assert_eq!(display[1], 163);
                    assert_eq!(hdr[1], 163);
                    assert!((bloom_resolved[1] - 2.65).abs() <= 2.0e-3);

                    // Control 1: averaging HDR samples before `neutral_tone` is 89 sRGB codes off.
                    let wrong_avg = final_pass_msaa(&samples, [0.0; 3], &avg_control);
                    assert_eq!(wrong_avg[1], 252);
                    assert_eq!(wrong_avg[1] - display[1], 89);

                    // Control 2: Karis-weighted resolve (1 / (1 + luma)) before `neutral_tone` is
                    // 25 sRGB codes off at k = 1 and loses bright energy.
                    let mut w_sum = 0.0_f32;
                    let mut karis = [0.0_f32; 3];
                    for s in &samples {
                        let w = 1.0 / (1.0 + luminance(*s));
                        w_sum += w;
                        for c in 0..3 {
                            karis[c] += s[c] * w;
                        }
                    }
                    let karis_code =
                        daylight::tone(karis.map(|v| v / w_sum)).map(|v| to_code(srgb_encode(v)));
                    assert_eq!(karis_code[1], 188);
                    assert_eq!(karis_code[1] - display[1], 25);
                }
            }
        }
    }

    /// `HDR-3`: data-look and unshaded panes are refused by `validate_hdr_pane` with named errors,
    /// `hdr_format_supported` gates every required `Rgba16Float` capability and formats the
    /// `"post: unavailable (no rgba16float 4x)"` badge, and colour-target memory swaps from
    /// `20 B/px` (Display) to `44 B/px` (`4x` HDR).
    #[test]
    fn hdr3_data_pane_refusal_format_feature_gate_and_target_memory_swap_math() {
        assert_eq!(
            validate_hdr_pane(DrawStyle::Shaded, LookSpec::data(), &HdrPost::FORCED_IDENTITY),
            Err(HdrRouteError::DataLookRefused)
        );
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            assert_eq!(
                validate_hdr_pane(style, LookSpec::beauty(), &HdrPost::FORCED_IDENTITY),
                Err(HdrRouteError::UnshadedStyleRefused(style))
            );
        }
        for bad_k in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
            let bad = HdrPost { bloom_strength: bad_k, ..HdrPost::FORCED_IDENTITY };
            assert_eq!(
                validate_hdr_pane(DrawStyle::Shaded, LookSpec::beauty(), &bad),
                Err(HdrRouteError::InvalidBloomStrength)
            );
        }
        assert_eq!(
            validate_hdr_pane(DrawStyle::Shaded, LookSpec::beauty(), &HdrPost::FORCED_IDENTITY),
            Ok(())
        );
        let custom = LookSpec { daylight: true, ..LookSpec::data() };
        assert_eq!(validate_hdr_pane(DrawStyle::Shaded, custom, &HdrPost::FORCED_IDENTITY), Ok(()));

        // Paired failing control: bypassing the data refusal accepts `LookSpec::data()`, and
        // running a 0.5 linear data colour through `daylight::tone` shifts it by 7 sRGB codes.
        let bypassed = HdrPost { control: HdrControl::BypassDataRefusal, ..HdrPost::FORCED_IDENTITY };
        assert_eq!(validate_hdr_pane(DrawStyle::Shaded, LookSpec::data(), &bypassed), Ok(()));
        let data_code = to_code(srgb_encode(0.5));
        let shifted_code = to_code(srgb_encode(daylight::tone([0.5; 3])[0]));
        assert!(data_code.abs_diff(shifted_code) >= 6, "{data_code} vs {shifted_code}");

        // Format-feature gate & unavailable badge:
        use wgpu::{TextureFormatFeatureFlags as F, TextureFormatFeatures, TextureUsages as U};
        let full = TextureFormatFeatures {
            allowed_usages: U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC | U::COPY_DST,
            flags: F::FILTERABLE | F::BLENDABLE | F::MULTISAMPLE_X4 | F::MULTISAMPLE_RESOLVE,
        };
        assert!(hdr_format_supported(full, 4));
        assert!(hdr_format_supported(full, 1));
        assert_eq!(unavailable_badge(4), "post: unavailable (no rgba16float 4x)");

        // Controls: stripping any required flag or usage flips `hdr_format_supported` to `false`.
        let no_msaa4 = TextureFormatFeatures { flags: full.flags - F::MULTISAMPLE_X4, ..full };
        assert!(!hdr_format_supported(no_msaa4, 4));
        assert!(hdr_format_supported(no_msaa4, 1));
        let no_resolve = TextureFormatFeatures { flags: full.flags - F::MULTISAMPLE_RESOLVE, ..full };
        assert!(!hdr_format_supported(no_resolve, 4));
        let no_blend = TextureFormatFeatures { flags: full.flags - F::BLENDABLE, ..full };
        assert!(!hdr_format_supported(no_blend, 4));
        let no_filter = TextureFormatFeatures { flags: full.flags - F::FILTERABLE, ..full };
        assert!(!hdr_format_supported(no_filter, 4));
        let no_render =
            TextureFormatFeatures { allowed_usages: full.allowed_usages - U::RENDER_ATTACHMENT, ..full };
        assert!(!hdr_format_supported(no_render, 4));
        let no_sample =
            TextureFormatFeatures { allowed_usages: full.allowed_usages - U::TEXTURE_BINDING, ..full };
        assert!(!hdr_format_supported(no_sample, 4));

        // 1080p colour-target VRAM footprint (`bloom-and-post.md` §4.2 & `TASK-S21-22`):
        let desc = |format, sample_count| wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 1920, height: 1080, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: U::RENDER_ATTACHMENT,
            view_formats: &[],
        };
        let px = 1920_u64 * 1080;
        let display_colour =
            texture_byte_size(&desc(COLOUR_FORMAT, 4)) + texture_byte_size(&desc(COLOUR_FORMAT, 1));
        let hdr_colour = texture_byte_size(&desc(HDR_FORMAT, 4))
            + texture_byte_size(&desc(HDR_FORMAT, 1))
            + texture_byte_size(&desc(COLOUR_FORMAT, 1));
        assert_eq!(display_colour, 20 * px);
        assert_eq!(hdr_colour, 44 * px);
        let four_panes_delta_mib = ((4 * (hdr_colour - display_colour)) as f64) / ((1u64 << 20) as f64);
        assert!(
            (four_panes_delta_mib - 189.84).abs() < 0.1,
            "4 panes without chain = +189.84 MiB (+5.27 MiB shared chain = +195.1 MiB <= 200 MiB): \
             got {four_panes_delta_mib:.2} MiB"
        );
    }

    /// `T-EXP1a`: `EV = 0` is the bit-for-bit identity on the forced HDR route (`SkipExposureMultiply`
    /// comparison) and preserves `emissive-light.md` glow figures.
    #[test]
    fn t_exp1a_ev_zero_identity_matches_without_multiply_bit_for_bit_and_keeps_glow() {
        assert_eq!(PostExposure::default(), PostExposure::IDENTITY);
        assert_eq!(PostExposure::IDENTITY.exposure_ev, 0.0);
        assert_eq!(PostExposure::IDENTITY.scale().to_bits(), 1.0_f32.to_bits());
        assert_eq!(PostExposure::IDENTITY.to_uniform(), Ok(ExposureUniform::IDENTITY));

        let off_ev0 = HdrPost::OFF.with_exposure_ev(0.0).unwrap();
        assert_eq!(off_ev0, HdrPost::OFF);
        assert!(!off_ev0.is_active());

        let forced_ev0 = HdrPost::FORCED_IDENTITY.with_exposure_ev(0.0).unwrap();
        assert_eq!(forced_ev0, HdrPost::FORCED_IDENTITY);
        assert_eq!(forced_ev0.exposure_ev(), 0.0);
        assert!(forced_ev0.is_active());

        let skip_mult = HdrPost { control: HdrControl::SkipExposureMultiply, ..HdrPost::FORCED_IDENTITY };
        let values = [
            0.0_f32,
            -0.0,
            1.0e-20,
            6.103_515_6e-5,
            0.02,
            0.2,
            0.3, // emissive-light.md §2.1 screen
            0.5,
            1.0,  // emissive-light.md §2.1 unit white / screen
            20.0, // emissive-light.md §2.1 lava
            40.0, // emissive-light.md §2.1 lamp
            200.0,
            60_000.0,
        ];
        for v in values {
            let exp_bits = cav_core::photometry::exposed(
                [v; 3],
                PostExposure::IDENTITY.scale(),
                PreExposure::IDENTITY,
                Photometry::DEFAULT,
                NightTone::Off,
            )
            .map(f32::to_bits);
            assert_eq!(exp_bits, [v.to_bits(); 3], "exposed(EV=0) must keep exact f32 bits for {v}");

            let with_ev0 = final_pass_msaa(&[[v; 3]], [0.0; 3], &forced_ev0);
            let without_mult = final_pass_msaa(&[[v; 3]], [0.0; 3], &skip_mult);
            assert_eq!(with_ev0, without_mult, "EV=0 must match no-multiply bit for bit at {v}");
        }

        // Mixed 4x MSAA glow edge (`40.0` over `0.2`, 1 of 4 samples): EV=0 == no-multiply bit for bit.
        let glow_edge = [[40.0; 3], [0.2; 3], [0.2; 3], [0.2; 3]];
        assert_eq!(
            final_pass_msaa(&glow_edge, [0.0; 3], &forced_ev0),
            final_pass_msaa(&glow_edge, [0.0; 3], &skip_mult)
        );

        // Paired control: non-zero exposure (`EV = +1.0`) shifts mid-tones away from no-multiply.
        let ev_plus_one = HdrPost::FORCED_IDENTITY.with_exposure_ev(1.0).unwrap();
        let shifted = final_pass_msaa(&[[0.2; 3]], [0.0; 3], &ev_plus_one);
        let unshifted = final_pass_msaa(&[[0.2; 3]], [0.0; 3], &skip_mult);
        assert!(shifted[0].abs_diff(unshifted[0]) >= 50, "EV=+1 {shifted:?} vs no-mult {unshifted:?}");
    }

    /// `T-EXP1b`: `EV = +1` doubles linear light before `neutral_tone` to `f16` rounding; applying
    /// exposure *after* `neutral_tone` (`HdrControl::ExposureAfterCurve`) fails the doubling test.
    #[test]
    fn t_exp1b_ev_plus_one_doubles_linear_to_f16_before_curve_and_after_curve_fails() {
        let ev_plus_one = HdrPost::FORCED_IDENTITY.with_exposure_ev(1.0).unwrap();
        assert_eq!(ev_plus_one.exposure.ev, 2.0_f32);
        assert!((ev_plus_one.exposure_ev() - 1.0).abs() < 1e-6);

        let radiances = [0.01_f32, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 10.0, 40.0, 200.0];
        for l in radiances {
            let exposed_ev1 = cav_core::photometry::exposed(
                [f16_round(l); 3],
                ev_plus_one.exposure.ev,
                PreExposure::IDENTITY,
                Photometry::DEFAULT,
                NightTone::Off,
            );
            let rel_err = (exposed_ev1[1] - 2.0 * l).abs() / (2.0 * l);
            assert!(
                rel_err <= 1.0e-3,
                "L={l}: exposed_ev1={} vs 2*L={} (rel={rel_err})",
                exposed_ev1[1],
                2.0 * l
            );

            let at_ev1 = final_pass_msaa(&[[l; 3]], [0.0; 3], &ev_plus_one);
            let doubled_f16 =
                final_pass_msaa(&[[2.0 * f16_round(l); 3]], [0.0; 3], &HdrPost::FORCED_IDENTITY);
            let doubled_exact = final_pass_msaa(&[[2.0 * l; 3]], [0.0; 3], &HdrPost::FORCED_IDENTITY);
            assert_eq!(at_ev1, doubled_f16, "L={l}: EV=+1 must equal 2*f16_round(L) at EV=0");
            let code_diff = (0..3).map(|c| at_ev1[c].abs_diff(doubled_exact[c])).max().unwrap();
            assert!(code_diff <= 1, "L={l}: EV=+1 {at_ev1:?} vs 2*L at EV=0 {doubled_exact:?}");
        }

        // Straight-segment inversion test: for L in [0.10, 0.35], 2*L is in [0.20, 0.70] where
        // `neutral_tone(x) = x - 0.04`, so inverting sRGB + 0.04 recovers 2*L within <= 3e-3.
        for l in [0.10_f32, 0.15, 0.20, 0.25, 0.35] {
            let code = final_pass_msaa(&[[l; 3]], [0.0; 3], &ev_plus_one);
            let recovered_linear = srgb_decode_u8(code[1]) + 0.04;
            let err = (recovered_linear - 2.0 * l).abs();
            assert!(
                err <= 3.0e-3,
                "L={l}: recovered pre-curve {recovered_linear} vs 2*L={} (err={err})",
                2.0 * l
            );
        }

        // Paired failing control (`HdrControl::ExposureAfterCurve`):
        let after_curve = HdrPost { control: HdrControl::ExposureAfterCurve, ..ev_plus_one };
        // At L = 0.20, before-curve = 162 (`0.36` linear -> `0.40` pre-curve), after-curve = 153 (`0.32` -> `0.36`!).
        let good_020 = final_pass_msaa(&[[0.20; 3]], [0.0; 3], &ev_plus_one);
        let bad_020 = final_pass_msaa(&[[0.20; 3]], [0.0; 3], &after_curve);
        assert_eq!(good_020[1], 162);
        assert_eq!(bad_020[1], 153);
        assert_eq!(good_020[1] - bad_020[1], 9);
        let bad_recovered = srgb_decode_u8(bad_020[1]) + 0.04;
        assert!((bad_recovered - 0.40).abs() > 0.035, "after-curve must fail doubling: {bad_recovered}");

        // At L = 0.50, before-curve = 240, after-curve = 246 (6 codes off).
        let good_050 = final_pass_msaa(&[[0.50; 3]], [0.0; 3], &ev_plus_one);
        let bad_050 = final_pass_msaa(&[[0.50; 3]], [0.0; 3], &after_curve);
        assert_eq!(good_050[1], 240);
        assert_eq!(bad_050[1], 246);
        assert_eq!(bad_050[1] - good_050[1], 6);

        // At L = 1.00, before-curve = 250, after-curve clips to 255.
        let good_100 = final_pass_msaa(&[[1.00; 3]], [0.0; 3], &ev_plus_one);
        let bad_100 = final_pass_msaa(&[[1.00; 3]], [0.0; 3], &after_curve);
        assert_eq!(good_100[1], 250);
        assert_eq!(bad_100[1], 255);
    }

    /// `T-EXP1c`: `exposure_ev` in `EXPOSURE_EV_RANGE` (`-24..=+24` stops) is validated with named
    /// errors (`HdrRouteError::InvalidExposure`), data/unshaded panes remain refused, and
    /// `HdrControl::BypassExposureRange` accepts `1e30` and `NaN` as the paired failing control.
    #[test]
    fn t_exp1c_exposure_ev_range_validation_named_errors_and_control() {
        assert_eq!((*EXPOSURE_EV_RANGE.start(), *EXPOSURE_EV_RANGE.end()), (-24.0, 24.0));
        for ev in [-24.0_f32, -18.6, -1.0, -0.0, 0.0, 1.0, 18.6, 24.0] {
            let pe = PostExposure::from_ev(ev).expect("in-range EV accepted");
            assert_eq!(pe.scale(), scale_for_ev(ev));
            let post = HdrPost::OFF.with_post_exposure(pe).expect("lowered to HdrPost");
            assert_eq!(validate_hdr_pane(DrawStyle::Shaded, LookSpec::beauty(), &post), Ok(()));
        }
        assert_eq!(PostExposure::from_ev(-0.0).unwrap().scale().to_bits(), 1.0_f32.to_bits());

        // Out-of-range and non-finite values refused with named errors:
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                PostExposure::from_ev(bad),
                Err(HdrRouteError::InvalidExposure(ExposureError::NotFinite))
            );
            assert_eq!(
                HdrPost::OFF.with_exposure_ev(bad),
                Err(HdrRouteError::InvalidExposure(ExposureError::NotFinite))
            );
            assert_eq!(
                validate_exposure_ev(bad, HdrControl::None),
                Err(HdrRouteError::InvalidExposure(ExposureError::NotFinite))
            );
        }
        for bad_hi in [24.01_f32, 1.0e30] {
            assert_eq!(
                PostExposure::from_ev(bad_hi),
                Err(HdrRouteError::InvalidExposure(ExposureError::TooHigh { ev: bad_hi, max: 24.0 }))
            );
            assert_eq!(
                HdrPost::OFF.with_exposure_ev(bad_hi),
                Err(HdrRouteError::InvalidExposure(ExposureError::TooHigh { ev: bad_hi, max: 24.0 }))
            );
        }
        for bad_lo in [-24.01_f32, -1.0e30] {
            assert_eq!(
                PostExposure::from_ev(bad_lo),
                Err(HdrRouteError::InvalidExposure(ExposureError::TooLow { ev: bad_lo, min: -24.0 }))
            );
        }

        // Direct `ExposureUniform` smuggling is also caught by `validate_hdr_pane`:
        for (bad_scale, expected) in [
            (f32::NAN, ExposureError::NotFinite),
            (f32::INFINITY, ExposureError::NotFinite),
            (0.0, ExposureError::NotFinite),
            (-1.0, ExposureError::NotFinite),
            (2.0_f32.powi(25), ExposureError::TooHigh { ev: 25.0, max: 24.0 }),
            (2.0_f32.powi(-25), ExposureError::TooLow { ev: -25.0, min: -24.0 }),
        ] {
            let smuggled = HdrPost {
                forced: true,
                exposure: ExposureUniform { ev: bad_scale, ..ExposureUniform::IDENTITY },
                ..HdrPost::OFF
            };
            assert_eq!(
                validate_hdr_pane(DrawStyle::Shaded, LookSpec::beauty(), &smuggled),
                Err(HdrRouteError::InvalidExposure(expected))
            );
        }

        // Data look and non-Shaded styles are still refused even with valid exposure:
        let valid_ev2 = HdrPost::OFF.with_exposure_ev(2.0).unwrap();
        assert_eq!(
            validate_hdr_pane(DrawStyle::Shaded, LookSpec::data(), &valid_ev2),
            Err(HdrRouteError::DataLookRefused)
        );
        assert_eq!(
            validate_hdr_pane(DrawStyle::Flat, LookSpec::beauty(), &valid_ev2),
            Err(HdrRouteError::UnshadedStyleRefused(DrawStyle::Flat))
        );

        // Paired failing control (`HdrControl::BypassExposureRange`): accepts 1e30 and NaN.
        assert_eq!(validate_exposure_ev(1.0e30, HdrControl::BypassExposureRange), Ok(1.0e30));
        assert!(validate_exposure_ev(f32::NAN, HdrControl::BypassExposureRange).unwrap().is_nan());
        let bypassed = HdrPost {
            forced: true,
            exposure: ExposureUniform { ev: 2.0_f32.powi(30), ..ExposureUniform::IDENTITY },
            control: HdrControl::BypassExposureRange,
            ..HdrPost::OFF
        };
        assert_eq!(validate_hdr_pane(DrawStyle::Shaded, LookSpec::beauty(), &bypassed), Ok(()));
    }

    /// `T-LOOK1`: `HdrPost::from_spec` lowers `PostSpec` cleanly, `validate_hdr_pane` refuses an
    /// unvalidated data-layers look carrying `post`, and the same `LookSpec` PSF at `720p` and
    /// `1440p` keeps `R50` and `R90` equal in pane-height units within `<= 15 %` while a fixed pixel
    /// radius differs by `~2x`.
    #[test]
    fn t_look1_hdr_post_from_spec_and_scale_invariance_720p_1440p() {
        use crate::bloom::{
            bloom_pyramid_f32, encircled_energy_radius, image_encircled_energy_profile,
            target_encircled_energy,
        };
        use cav_sim::look::{BloomPsfSpec, PostQuality, PostSpec};

        let beauty_hdr = HdrPost::from_spec(PostSpec::beauty()).expect("valid beauty post");
        assert!(beauty_hdr.is_active());
        assert_eq!(beauty_hdr.bloom_strength, 0.03);
        assert_eq!(beauty_hdr.bloom_levels, 6);
        assert_eq!(beauty_hdr.exposure_ev(), 0.0);

        let off_hdr = HdrPost::from_spec(PostSpec { quality: PostQuality::Off, ..PostSpec::beauty() })
            .expect("off post");
        assert_eq!(off_hdr, HdrPost::OFF);
        assert!(!off_hdr.is_active());

        // Unvalidated data-layers look carrying `post` is still refused with `DataLookRefused`.
        let unvalidated_data = LookSpec { post: Some(PostSpec::beauty()), ..LookSpec::data() };
        assert_eq!(
            validate_hdr_pane(DrawStyle::Shaded, unvalidated_data, &beauty_hdr),
            Err(HdrRouteError::DataLookRefused)
        );

        // `T-LOOK1c` CPU reference: same `LookSpec` at 720p and 1440p gives bloom radii equal in
        // pane-height units within `<= 15 %`, while raw pixel radii scale by `~2.0x`.
        let side = 512u32;
        let centre = [256u32, 256u32];
        let mut impulse = vec![[0.0_f32; 3]; (side * side) as usize];
        impulse[(centre[1] * side + centre[0]) as usize] = [64.0, 64.0, 64.0];

        for psf_spec in [BloomPsfSpec::DEFAULT_POWER_LAW, BloomPsfSpec::Gaussian { sigma_frac: 6.0 / 1080.0 }]
        {
            let psf = BloomPsf::from_spec(psf_spec).unwrap();
            let w720 = resolve_psf_weights(psf, 720, 6).unwrap();
            let w1440 = resolve_psf_weights(psf, 1440, 6).unwrap();

            let b720 = bloom_pyramid_f32(&impulse, [side, side], &w720, BloomControl::None);
            let b1440 = bloom_pyramid_f32(&impulse, [side, side], &w1440, BloomControl::None);

            let t720 = target_encircled_energy(psf, 720).unwrap();
            let t1440 = target_encircled_energy(psf, 1440).unwrap();
            let p720 = image_encircled_energy_profile(&b720, [side, side], centre, t720.len());
            let p1440 = image_encircled_energy_profile(&b1440, [side, side], centre, t1440.len());

            for (label, frac) in [("R50", 0.5), ("R90", 0.9)] {
                let r_720_px = encircled_energy_radius(&p720, frac);
                let r_1440_px = encircled_energy_radius(&p1440, frac);
                let h720 = r_720_px / 720.0;
                let h1440 = r_1440_px / 1440.0;
                let rel_between = (h1440 - h720).abs() / (0.5 * (h1440 + h720));
                let target_720 = encircled_energy_radius(&t720, frac);
                let target_1440 = encircled_energy_radius(&t1440, frac);
                println!(
                    "T-LOOK1c {psf_spec:?} {label}: 720p={r_720_px:.2}/{target_720:.2} px (h={h720:.6}), \
                     1440p={r_1440_px:.2}/{target_1440:.2} px (h={h1440:.6}), rel_between={rel_between:.3}"
                );
                assert!(
                    rel_between <= 0.15,
                    "T-LOOK1c {psf_spec:?} {label}: 720p={h720:.6} vs 1440p={h1440:.6} (rel={rel_between:.3})"
                );
                assert!(
                    (r_720_px - target_720).abs() / target_720 <= 0.15,
                    "T-LOOK1c {psf_spec:?} {label} 720p: got {r_720_px:.2} vs target {target_720:.2}"
                );
                assert!(
                    (r_1440_px - target_1440).abs() / target_1440 <= 0.15,
                    "T-LOOK1c {psf_spec:?} {label} 1440p: got {r_1440_px:.2} vs target {target_1440:.2}"
                );

                // Paired failing control (pixel ratio ~2.0x between 720p and 1440p).
                let px_ratio = r_1440_px / r_720_px;
                assert!(
                    (1.75..=2.25).contains(&px_ratio),
                    "T-LOOK1c pixel control {psf_spec:?} {label}: expected ~2x pixel ratio, got {px_ratio:.3}"
                );
            }
        }

        // Paired failing control: a fixed pixel radius (6.0 px at both 720p and 1440p) differs by
        // ~2x in pane-height units (> 60 %, failing <= 15 %).
        let fixed_720 = BloomPsf::from_spec(BloomPsfSpec::Gaussian { sigma_frac: 6.0 / 720.0 }).unwrap();
        let fixed_1440 = BloomPsf::from_spec(BloomPsfSpec::Gaussian { sigma_frac: 6.0 / 1440.0 }).unwrap();
        let b_fixed_720 = bloom_pyramid_f32(
            &impulse,
            [side, side],
            &resolve_psf_weights(fixed_720, 720, 6).unwrap(),
            BloomControl::None,
        );
        let b_fixed_1440 = bloom_pyramid_f32(
            &impulse,
            [side, side],
            &resolve_psf_weights(fixed_1440, 1440, 6).unwrap(),
            BloomControl::None,
        );
        let r90_fixed_720_h = encircled_energy_radius(
            &image_encircled_energy_profile(&b_fixed_720, [side, side], centre, 96),
            0.9,
        ) / 720.0;
        let r90_fixed_1440_h = encircled_energy_radius(
            &image_encircled_energy_profile(&b_fixed_1440, [side, side], centre, 96),
            0.9,
        ) / 1440.0;
        let fixed_ratio = r90_fixed_720_h / r90_fixed_1440_h;
        assert!(
            (1.75..=2.25).contains(&fixed_ratio),
            "T-LOOK1c fixed-pixel control must differ by ~2x in pane-height units, got {fixed_ratio:.3}"
        );
    }

    #[test]
    fn t_blm6_ladder_lowering_memory_estimate_and_post_caps() {
        use cav_sim::look::{BloomPsfSpec, BloomSpec, PostQuality, PostSpec};

        // 1. Quality ladder lowering (`Off`, `Low`, `Standard`, `High`):
        let spec_for = |quality: PostQuality| PostSpec {
            quality,
            bloom: BloomSpec { levels: 6, ..PostSpec::beauty().bloom },
            ..PostSpec::beauty()
        };
        let low = HdrPost::from_spec(spec_for(PostQuality::Low)).unwrap();
        assert_eq!(low.bloom_filter, BloomFilter::DualKawase);
        assert!(!low.bloom_prefilter);
        assert_eq!(low.bloom_levels, 4);

        let std_post = HdrPost::from_spec(spec_for(PostQuality::Standard)).unwrap();
        assert_eq!(std_post.bloom_filter, BloomFilter::Cod13);
        assert!(!std_post.bloom_prefilter);
        assert_eq!(std_post.bloom_levels, 6);

        let high = HdrPost::from_spec(spec_for(PostQuality::High)).unwrap();
        assert_eq!(high.bloom_filter, BloomFilter::Cod13);
        assert!(high.bloom_prefilter);
        assert_eq!(high.bloom_levels, 7);

        let explicit6 = PostSpec {
            quality: PostQuality::Low,
            bloom: BloomSpec {
                psf: BloomPsfSpec::Levels { weights: [0.4, 0.3, 0.15, 0.1, 0.03, 0.02, 0.0], len: 6 },
                ..PostSpec::beauty().bloom
            },
            ..PostSpec::beauty()
        };
        let low_sliced = HdrPost::from_spec(explicit6).unwrap();
        assert_eq!(low_sliced.bloom_levels, 4);

        // 2. Web & phone `default_off`: uncustomised `PostSpec::beauty()` becomes `Off` while
        //    an explicitly requested bloom keeps its requested tier (subject to pane-size/memory caps):
        let res_web_default = resolve_capped_post(PostSpec::beauty(), [1280, 720], &PostCaps::web(), None);
        assert_eq!(res_web_default.effective.quality, PostQuality::Off);
        assert!(res_web_default.reasons.is_empty());
        assert_eq!(res_web_default.note, None);

        let custom_high = PostSpec { quality: PostQuality::High, ..PostSpec::beauty() };
        let res_phone_size = resolve_capped_post(custom_high, [1920, 1080], &PostCaps::phone(), None);
        assert_eq!(res_phone_size.effective.quality, PostQuality::Standard);
        assert!(res_phone_size.reasons.contains(&CapReason::PaneSize));
        assert!(res_phone_size.note.as_deref().unwrap().contains("capped (pane size)"));

        // 3. Per-pane memory cap steps `High` down to `Standard` with badge, while `uncapped()` keeps `High`:
        let est_1080p_high = estimated_pane_hdr_bytes([1920, 1080], PostQuality::High, 7);
        let est_1080p_std = estimated_pane_hdr_bytes([1920, 1080], PostQuality::Standard, 6);
        assert!(est_1080p_high > 110 << 20);
        assert!(est_1080p_std <= 110 << 20);
        let mem_caps = PostCaps { pane_memory_cap_bytes: Some(110 << 20), ..PostCaps::desktop() };
        let res_mem = resolve_capped_post(custom_high, [1920, 1080], &mem_caps, None);
        assert_eq!(res_mem.effective.quality, PostQuality::Standard);
        assert_eq!(res_mem.reasons, vec![CapReason::PaneMemory]);
        assert_eq!(res_mem.note.as_deref(), Some("post: capped (pane memory)"));

        let res_uncapped = resolve_capped_post(custom_high, [1920, 1080], &PostCaps::uncapped(), None);
        assert_eq!(res_uncapped.effective.quality, PostQuality::High);
        assert!(res_uncapped.reasons.is_empty());

        // 4. `PostCapState` ignores stale pre-decision GPU timestamps and steps down cleanly:
        let mut cap_state = PostCapState::default();
        let time_caps = PostCaps { frame_time_cap_ms: Some(10.0), ..PostCaps::desktop() };
        assert_eq!(cap_state.update(PostQuality::High, &time_caps, None, 1), None);
        // Stale frame `0` from before `requested_quality` decision at frame `1` is ignored:
        let frame_times = |frame: u64, frame_ms: f64| crate::gpu_time::GpuFrameTimes {
            frame,
            scopes: Vec::new(),
            frame_ms,
            frame_source: crate::gpu_time::FrameSource::Passes,
            alignment: None,
            vertex_invocations: None,
            fragment_invocations: None,
        };
        let stale = frame_times(0, 40.0);
        assert_eq!(cap_state.update(PostQuality::High, &time_caps, Some(&stale), 2), None);
        // Post-decision frame `2` exceeding `10.0 ms` steps `High -> Standard`:
        let slow = frame_times(2, 15.0);
        assert_eq!(
            cap_state.update(PostQuality::High, &time_caps, Some(&slow), 3),
            Some(PostQuality::Standard)
        );
    }

    #[test]
    fn s21_40_final_pass_white_balance_scotopic_and_dither() {
        use cav_core::atmosphere::Atmosphere;
        use cav_core::photometry::{DitherControl, NightTone, Photometry, PreExposure};
        use cav_sim::look::{AutoExposureSpec, PostSpec, ScotopicSpec, WhiteBalanceSpec};

        let spec = PostSpec {
            white_balance: WhiteBalanceSpec::SunZenith,
            scotopic: ScotopicSpec::BlueShift,
            auto_exposure: AutoExposureSpec::Instant,
            ..PostSpec::beauty()
        };
        let hdr = HdrPost::from_spec(spec).expect("valid S21-40 post spec");
        assert!(hdr.is_active());
        assert_eq!(hdr.auto_exposure, AutoExposureSpec::Instant);
        assert_eq!(hdr.exposure.night, 1.0);
        assert_ne!(hdr.white_balance, [1.0, 1.0, 1.0]);

        let clear_wb = crate::daylight::Daylight::sun_zenith_white_balance(&Atmosphere::clear_50km());
        assert_eq!(hdr.white_balance, clear_wb);

        // Scotopic BlueShift leaves bright day grey unchanged and shifts dark night grey toward blue.
        let mut dark_off = HdrPost { dither_control: DitherControl::Off, ..HdrPost::FORCED_IDENTITY };
        let dark_pre = PreExposure { ev: 18.6 };
        dark_off.exposure = ExposureUniform::new(dark_pre, 0.0, Photometry::DEFAULT, NightTone::Off).unwrap();
        let mut dark_blue = dark_off;
        dark_blue.exposure =
            ExposureUniform::new(dark_pre, 0.0, Photometry::DEFAULT, NightTone::BlueShift).unwrap();
        let out_off = final_pass_msaa_at(&[[0.5, 0.5, 0.5]], [0.0; 3], &dark_off, 0, 0);
        let out_blue = final_pass_msaa_at(&[[0.5, 0.5, 0.5]], [0.0; 3], &dark_blue, 0, 0);
        assert!(out_blue[2] > out_blue[0], "scotopic night must blue-shift grey: {out_blue:?}");
        assert_eq!(out_off[0], out_off[2]);

        let mut day_blue = dark_off;
        day_blue.exposure =
            ExposureUniform::new(PreExposure::IDENTITY, 0.0, Photometry::DEFAULT, NightTone::BlueShift)
                .unwrap();
        let day_out = final_pass_msaa_at(&[[0.5, 0.5, 0.5]], [0.0; 3], &day_blue, 0, 0);
        assert_eq!(day_out[0], day_out[2], "daytime scotopic must not blue-shift: {day_out:?}");

        // Fixed spatial vs temporal dither in final_pass_msaa_at:
        let post_fixed0 = HdrPost::FORCED_IDENTITY;
        let post_fixed1 = HdrPost { frame_index: 1, ..HdrPost::FORCED_IDENTITY };
        let post_temp0 =
            HdrPost { dither_control: DitherControl::Temporal, frame_index: 0, ..HdrPost::FORCED_IDENTITY };
        let post_temp1 =
            HdrPost { dither_control: DitherControl::Temporal, frame_index: 1, ..HdrPost::FORCED_IDENTITY };
        let mut same_fixed = true;
        let mut diff_temp = false;
        for px in 0..64u32 {
            let s = [[0.25, 0.25, 0.25]];
            let f0 = final_pass_msaa_at(&s, [0.0; 3], &post_fixed0, px, 3);
            let f1 = final_pass_msaa_at(&s, [0.0; 3], &post_fixed1, px, 3);
            let t0 = final_pass_msaa_at(&s, [0.0; 3], &post_temp0, px, 3);
            let t1 = final_pass_msaa_at(&s, [0.0; 3], &post_temp1, px, 3);
            if f0 != f1 {
                same_fixed = false;
            }
            if t0 != t1 {
                diff_temp = true;
            }
        }
        assert!(same_fixed, "fixed spatial dither must ignore frame_index");
        assert!(diff_temp, "temporal dither control must change pixels between frames 0 and 1");
    }
}
