//! Materials: what matter is made of, as data (S19, `docs/slices/S19.md` §2).
//!
//! A [`MaterialSpec`] is a label, a density and a colour, with the elastic and thermal properties
//! where the material has them. The **library** is `scenes/materials.ron`, compiled in; a scene's
//! own `materials` list is looked in first ([`find`]), so a scene can add a material or change a
//! library one for itself. The world volume (S4) indexes its own list of the same kind; a voxel
//! body names its material, and its parts' materials, by label ([`crate::shape::ShapeSpec`]).
//!
//! A material may carry a density field ([`DensityFieldSpec`], TASK-S6-07): its density then
//! varies with position in the body's frame, and each voxel weighs its exact integral.
//!
//! Only the density (and its field) is read by the forward model today; the elastic properties and
//! the friction and restitution (S7) are for rigid dynamics, the thermal ones for heat (S13), and
//! the acoustic ones (`absorption`, `scattering`, `loss_factor`, `max_tl`, plus mass-law / Sharp
//! transmission loss and coincidence frequency from `density`, `young` and `poisson`, S31) for
//! spatial sound (`docs/research/audio.md` §2.2).
//! Units: kg/m³, Pa, 1, W/(m K), J/(kg K), 1/K, dB.

use std::sync::OnceLock;

pub use cav_core::acoustics::{
    AcousticMaterialError, DEFAULT_ABSORPTION, DEFAULT_LOSS_FACTOR, DEFAULT_MAX_TL_DB, DEFAULT_SCATTERING,
    EAR_BAND_CENTRES_HZ, EAR_BANDS, ElasticSlab, MAX_LOSS_FACTOR, MAX_THICKNESS_M, MAX_TL_LIMIT_DB,
    MIN_LOSS_FACTOR, MIN_MAX_TL_DB, MIN_THICKNESS_M, limp_mass_law_tl_db,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::{SpecError, limits};

/// The library's file, as compiled in.
pub const MATERIALS_RON: &str = include_str!("../../../scenes/materials.ron");
/// Where that file is, relative to the repository's root.
pub const MATERIALS_PATH: &str = "scenes/materials.ron";
/// The most materials a scene may define of its own.
pub const MAX_SCENE_MATERIALS: usize = 255;

/// One material.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MaterialSpec {
    /// Its name, as a body names it and legends and the paper drawing show it. At most 200
    /// characters.
    pub label: String,
    /// Kilograms per cubic metre, 0 to 1e5 (0 for matter that is drawn but weighs nothing).
    #[schemars(range(min = 0.0, max = 1.0e5))]
    #[schemars(extend("x-unit" = "kg/m^3"))]
    pub density: f64,
    /// Its colour in the picture, sRGB, as `#rrggbb`.
    pub colour: String,
    /// Young's modulus, pascals, where it has one (above 0, at most 1e13).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "Pa"), title = "Young's modulus")]
    pub young: Option<f64>,
    /// Poisson's ratio, from -1 to 0.5, where it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "1"), title = "Poisson's ratio")]
    pub poisson: Option<f64>,
    /// Thermal conductivity, watts per metre kelvin (above 0, at most 1e4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "W/(m K)"))]
    pub conductivity: Option<f64>,
    /// Specific heat capacity, joules per kilogram kelvin (above 0, at most 1e5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "J/(kg K)"), title = "Specific heat")]
    pub heat_capacity: Option<f64>,
    /// Linear thermal expansion, per kelvin (from -1e-3 to 1e-3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "1/K"), title = "Thermal expansion")]
    pub expansion: Option<f64>,
    /// Where the numbers come from. At most 200 characters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// A density that varies with position (TASK-S6-07): what is added to `density`, kg/m³, at a
    /// point of the frame of the body the material is in (metres from the body's centre). A
    /// material without one is read exactly as before. Bodies only: a world's materials refuse it
    /// (not read yet).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<DensityFieldSpec>,
    /// Friction of its surface against another's, dimensionless, 0 to 5 (S7): a pair's friction
    /// is `√(μ_a μ_b)` of the two leaves' materials at the contact. Absent for
    /// [`crate::dynamics::DEFAULT_FRICTION`] (0.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 5.0), extend("x-unit" = "1"))]
    pub friction: Option<f64>,
    /// How much of its approach speed it gives back, dimensionless, 0 (dead) to 1 (elastic) (S7):
    /// a pair's restitution is the larger of the two. Absent for
    /// [`crate::dynamics::DEFAULT_RESTITUTION`] (0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub restitution: Option<f64>,
    /// Light the material emits (TASK-S21-07): absent for matter that does not shine. Only the
    /// beauty look reads it; the data look never does (`docs/research/emissive-light.md` §2.2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glow: Option<GlowSpec>,
    /// How its colour varies over the cells it fills, in the beauty look (TASK-S21-05): absent for
    /// a flat colour. The data look never reads it (`docs/research/voxel-lighting.md` §7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colour_rule: Option<ColourRuleSpec>,
    /// Random-incidence acoustic energy absorption coefficient per audible octave band
    /// (`63, 125, 250, 500, 1 000, 2 000, 4 000, 8 000 Hz`, [`EAR_BAND_CENTRES_HZ`]),
    /// dimensionless, each from `0` to `1` (`TASK-S31-01`, `docs/research/audio.md` §2.2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "1"))]
    pub absorption: Option<[f64; EAR_BANDS]>,
    /// Surface acoustic scattering coefficient (fraction of reflected energy scattered
    /// non-specularly), dimensionless, `0` (specular) to `1` (Lambertian) (`TASK-S31-01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub scattering: Option<f64>,
    /// Internal structural damping loss factor `η`, dimensionless, from [`MIN_LOSS_FACTOR`]
    /// (`1e-9`) to `1` (`TASK-S31-01`: sets Sharp's coincidence dip/rise above `f_c` and modal
    /// impact decay).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0e-9, max = 1.0), extend("x-unit" = "1"), title = "Loss factor η")]
    pub loss_factor: Option<f64>,
    /// Per-material flanking transmission-loss ceiling, decibels (`dB`), from [`MIN_MAX_TL_DB`]
    /// (`1e-6 dB`) to [`MAX_TL_LIMIT_DB`] (`200 dB`); absent for [`DEFAULT_MAX_TL_DB`] (`60 dB`,
    /// `docs/research/audio.md` §2.2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        range(min = 1.0e-6, max = 200.0),
        extend("x-unit" = "dB"),
        title = "Max transmission loss"
    )]
    pub max_tl: Option<f64>,
    /// Whole-structure first-mode sway or rod critical-damping ratio `ζ` (`c_i = 2 ζ k_i / ω_1`),
    /// dimensionless, from [`crate::rig::sway::MIN_DAMPING_RATIO`] (`1e-6`) to
    /// [`crate::rig::sway::MAX_DAMPING_RATIO`] (`1.0`, `TASK-S6-31`; `docs/research/sway.md` §2.1).
    /// Distinct from [`Self::loss_factor`] (`η`, intrinsic internal material bending loss for S31
    /// acoustics): on living trees `damping` includes aerodynamic leaf/crown drag and root-plate or
    /// bark friction, so it is typically several times `η / 2`. Absent for matter that states no
    /// whole-structure sway ratio (falls back to `0.5 * loss_factor` where `loss_factor` is
    /// present: [`Self::sway_damping_ratio`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0e-6, max = 1.0), extend("x-unit" = "1"), title = "Damping ratio ζ")]
    pub damping: Option<f64>,
    /// Visual-only vertex-shader wind sway and flutter rule (`TASK-S6-34`, `docs/research/sway.md`
    /// §§3–4): absent for rigid matter. Read only when [`crate::look::LookSpec::visual_sway`] is
    /// enabled; the data look, light volume, AO, sun shadows and gravity forward read never use it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sway: Option<SwayRuleSpec>,
}

/// Visual-only wind displacement mode for a material (`TASK-S6-34`, `docs/research/sway.md` §§3–4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum SwayKind {
    /// Rigid matter: zero visual wind displacement.
    #[default]
    None,
    /// Leaves, needles, and twigs: smooth modal bend plus sub-voxel leaf flutter faded out below
    /// `1 px` (`fade_distance_m`) before any LOD swap.
    Foliage,
    /// Ground-pinned grass and tall flora: quadratic bend (`w²`) leaning downwind with travelling
    /// meadow gust ripples and arc-length vertical dip.
    Grass,
    /// Edge-pinned flags, banners, and sails: travelling wave along the span, downwind billow, and
    /// trailing-edge flutter.
    ClothSail,
    /// Dual-pinned ropes and cables: `sin(π w)` span sway plus Aeolian cross-wind flutter.
    RopeCable,
    /// Top-pinned hanging fronds and vines: `w²` cantilever pendulum sway and tip flutter.
    RopeHanging,
}

impl SwayKind {
    /// Compact 3-bit integer tag packed into `QuadArena` `word.y` bits `16..18` and `sway_rules`.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Foliage => 1,
            Self::Grass => 2,
            Self::ClothSail => 3,
            Self::RopeCable => 4,
            Self::RopeHanging => 5,
        }
    }

    /// Recovers a [`SwayKind`] from its compact 3-bit integer tag (`None` for invalid tags `6..=7`).
    #[must_use]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::None),
            1 => Some(Self::Foliage),
            2 => Some(Self::Grass),
            3 => Some(Self::ClothSail),
            4 => Some(Self::RopeCable),
            5 => Some(Self::RopeHanging),
            _ => None,
        }
    }
}

/// Maximum peak visual modal bend amplitude allowed in [`SwayRuleSpec`], metres (`5.0 m`).
pub const MAX_VISUAL_SWAY_AMPLITUDE_M: f64 = 5.0;
/// Maximum primary sway frequency allowed in [`SwayRuleSpec`], hertz (`20.0 Hz`).
pub const MAX_VISUAL_SWAY_FREQUENCY_HZ: f64 = 20.0;
/// Maximum dimensionless stiffness / billow multiplier allowed in [`SwayRuleSpec`].
pub const MAX_VISUAL_SWAY_STIFFNESS: f64 = 10.0;
/// Maximum spatial wavenumber allowed in [`SwayRuleSpec`], radians per metre (`50.0 rad/m`).
pub const MAX_VISUAL_SWAY_WAVENUMBER: f64 = 50.0;
/// Maximum sub-voxel detail flutter amplitude allowed in [`SwayRuleSpec`], metres (`1.0 m`).
pub const MAX_VISUAL_FLUTTER_AMPLITUDE_M: f64 = 1.0;
/// Maximum detail flutter frequency allowed in [`SwayRuleSpec`], hertz (`30.0 Hz`).
pub const MAX_VISUAL_FLUTTER_FREQUENCY_HZ: f64 = 30.0;
/// Maximum `1 px` flutter fade distance allowed in [`SwayRuleSpec`], metres (`10 000 m`).
pub const MAX_VISUAL_FADE_DISTANCE_M: f64 = 10_000.0;
/// Minimum modal height scale allowed in [`SwayRuleSpec`], metres (`0.1 m`).
pub const MIN_VISUAL_HEIGHT_SCALE_M: f64 = 0.1;
/// Maximum modal height scale allowed in [`SwayRuleSpec`], metres (`200.0 m`).
pub const MAX_VISUAL_HEIGHT_SCALE_M: f64 = 200.0;

const fn default_sway_height_scale() -> f64 {
    12.0
}

/// Per-material visual-only wind sway and leaf-flutter parameters (`TASK-S6-34`, `docs/research/sway.md`
/// §§3–4). All physical properties, gravity reads, light volumes, AO and shadows ignore this rule.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SwayRuleSpec {
    /// Behaviour class (`Foliage`, `Grass`, `ClothSail`, `RopeCable`, `RopeHanging`, or `None`).
    pub kind: SwayKind,
    /// Peak primary bend/sway amplitude at unit weight (`1.0`), metres (`0` to `5`).
    #[schemars(range(min = 0.0, max = 5.0), extend("x-unit" = "m"))]
    pub amplitude_m: f64,
    /// Primary sway oscillation frequency, hertz (`0` to `20`).
    #[schemars(range(min = 0.0, max = 20.0), extend("x-unit" = "Hz"))]
    pub frequency_hz: f64,
    /// Dimensionless billow / harmonic coupling factor (`0` to `10`).
    #[schemars(range(min = 0.0, max = 10.0), extend("x-unit" = "1"))]
    pub stiffness: f64,
    /// Spatial gust or span wave number, radians per metre (`0` to `50`).
    #[schemars(range(min = 0.0, max = 50.0), extend("x-unit" = "rad/m"))]
    pub wavenumber_rad_per_m: f64,
    /// High-frequency sub-voxel leaf/edge flutter amplitude, metres (`0` to `1`; `0.03` for oak
    /// foliage). Faded smoothly to `0` by [`Self::fade_distance_m`] under the `1 px` rule.
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "m"))]
    pub flutter_amplitude_m: f64,
    /// High-frequency detail flutter multiplier, hertz (`0` to `30`).
    #[schemars(range(min = 0.0, max = 30.0), extend("x-unit" = "Hz"))]
    pub flutter_frequency_hz: f64,
    /// Distance beyond which sub-voxel flutter is `0` under the `1 px` rule, metres (`0` to `10 000`;
    /// `72.0 m` for `0.03 m` leaf flutter).
    #[schemars(range(min = 0.0, max = 10_000.0), extend("x-unit" = "m"))]
    pub fade_distance_m: f64,
    /// Reference canopy or blade height scale `H` for smooth modal profile `(1.5 ξ² − 0.5 ξ³)`,
    /// metres (`0.1` to `200`; `12.0 m` for trees).
    #[serde(default = "default_sway_height_scale")]
    #[schemars(range(min = 0.1, max = 200.0), extend("x-unit" = "m"))]
    pub height_scale_m: f64,
}

impl Default for SwayRuleSpec {
    fn default() -> Self {
        Self {
            kind: SwayKind::None,
            amplitude_m: 0.0,
            frequency_hz: 0.0,
            stiffness: 0.0,
            wavenumber_rad_per_m: 0.0,
            flutter_amplitude_m: 0.0,
            flutter_frequency_hz: 0.0,
            fade_distance_m: 72.0,
            height_scale_m: 12.0,
        }
    }
}

impl SwayRuleSpec {
    /// Default broadleaf foliage rule (`0.08 m` canopy gust swell, `0.03 m` leaf flutter faded by
    /// `72.0 m` under the `1 px` rule, `12.0 m` canopy height scale).
    #[must_use]
    pub const fn oak_foliage() -> Self {
        Self {
            kind: SwayKind::Foliage,
            amplitude_m: 0.08,
            frequency_hz: 0.4,
            stiffness: 1.0,
            wavenumber_rad_per_m: 0.05,
            flutter_amplitude_m: 0.03,
            flutter_frequency_hz: 1.8,
            fade_distance_m: 72.0,
            height_scale_m: 12.0,
        }
    }

    /// Checks every numeric field of `self` under `at` (`materials[0].sway`).
    ///
    /// # Errors
    /// Names the first non-finite or out-of-range field.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        crate::spec::within(
            &format!("{at}.amplitude_m"),
            self.amplitude_m,
            (0.0, MAX_VISUAL_SWAY_AMPLITUDE_M),
        )?;
        crate::spec::within(
            &format!("{at}.frequency_hz"),
            self.frequency_hz,
            (0.0, MAX_VISUAL_SWAY_FREQUENCY_HZ),
        )?;
        crate::spec::within(&format!("{at}.stiffness"), self.stiffness, (0.0, MAX_VISUAL_SWAY_STIFFNESS))?;
        crate::spec::within(
            &format!("{at}.wavenumber_rad_per_m"),
            self.wavenumber_rad_per_m,
            (0.0, MAX_VISUAL_SWAY_WAVENUMBER),
        )?;
        crate::spec::within(
            &format!("{at}.flutter_amplitude_m"),
            self.flutter_amplitude_m,
            (0.0, MAX_VISUAL_FLUTTER_AMPLITUDE_M),
        )?;
        crate::spec::within(
            &format!("{at}.flutter_frequency_hz"),
            self.flutter_frequency_hz,
            (0.0, MAX_VISUAL_FLUTTER_FREQUENCY_HZ),
        )?;
        crate::spec::within(
            &format!("{at}.fade_distance_m"),
            self.fade_distance_m,
            (0.0, MAX_VISUAL_FADE_DISTANCE_M),
        )?;
        crate::spec::within(
            &format!("{at}.height_scale_m"),
            self.height_scale_m,
            (MIN_VISUAL_HEIGHT_SCALE_M, MAX_VISUAL_HEIGHT_SCALE_M),
        )?;
        Ok(())
    }
}

/// How a material's colour varies over the cells it fills, **computed at draw time** from the
/// cell's integer place (never stored; the 10^11-cell world pays no memory for it) and read by the
/// beauty look only (TASK-S21-05; `docs/research/voxel-lighting.md` §7 items 3 and 4).
///
/// Neither part reaches the physics (the gravity read uses the density alone).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ColourRuleSpec {
    /// Lightness jitter, 0 to 1: a cell's colour is scaled, in linear light, by
    /// `1 + jitter × (h − ½)` where `h` in `[0, 1)` is a hash of the cell's integer place and
    /// level (so ±`jitter`/2, the hue unchanged). Coarser levels get less of it
    /// (`1 / (1 + level)`), so distant ground does not sparkle.
    #[serde(default, skip_serializing_if = "is_zero")]
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub jitter: f64,
    /// A blend towards another material's colour by height and by face, or none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend: Option<BlendSpec>,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

/// A blend from a material's colour towards another's, evaluated at the cell (so the steps are
/// voxel-sized and the gradient broad): `t = smoothstep(height) × faces`, the colour
/// `mix(own, other, t)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlendSpec {
    /// The label of the material blended towards: one of the same list (a scene's `materials`, or
    /// a world's), never the material itself.
    pub to: String,
    /// Metres above the world's origin plane (z, up) where the blend starts and where it is whole,
    /// `[from, to]` with `from < to`, read at the cell's centre; absent for a blend at any height.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "m"))]
    pub height: Option<[f64; 2]>,
    /// Which faces take the blend (the slope of a voxel surface is its face's: a top face is flat,
    /// a side or an underside steep).
    #[serde(default, skip_serializing_if = "BlendFaces::is_all")]
    pub faces: BlendFaces,
}

/// Which faces of a cell a [`BlendSpec`] colours.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum BlendFaces {
    /// Every face.
    #[default]
    All,
    /// Only the faces that do not face up: walls and undersides (rock on steep ground).
    Steep,
    /// Only the faces that face up (snow on the tops).
    Flat,
}

impl BlendFaces {
    fn is_all(&self) -> bool {
        *self == Self::All
    }
}

/// The most a blend's height edge may be, metres: heights are f32 on the GPU, exact to a
/// millimetre within this.
pub const MAX_BLEND_HEIGHT: f64 = 1.0e7;

/// The most a colour rule's `jitter` may be (it is a fraction of lightness; the colour then
/// reaches 1 + jitter/2 of its own, which may exceed 1 and is clamped by the framebuffer).
pub const MAX_JITTER: f64 = 1.0;

impl ColourRuleSpec {
    /// Checks the jitter and the blend's heights, under `at` (`materials[2].colour_rule`). The
    /// blend's target is checked by [`validate`], which sees the list.
    ///
    /// # Errors
    /// A jitter not in `[0, 1]`; a height range not finite or not rising.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        crate::spec::within(&format!("{at}.jitter"), self.jitter, (0.0, MAX_JITTER))?;
        if let Some(b) = &self.blend {
            // Checked as the GPU receives it (f32): a range that is finite and rising in f64 can
            // round to infinity or to two equal edges, and `smoothstep` of that is NaN.
            if let Some([lo, hi]) = b.height
                && !(lo.abs() <= MAX_BLEND_HEIGHT
                    && hi.abs() <= MAX_BLEND_HEIGHT
                    && (lo as f32) < (hi as f32))
            {
                return Err(SpecError(format!(
                    "{at}.blend.height: [{lo}, {hi}] must be within +-{MAX_BLEND_HEIGHT:e} m and rise (from < to) \
                     by more than an f32 can tell apart"
                )));
            }
            if b.to.trim().is_empty() {
                return Err(SpecError(format!("{at}.blend.to: must name a material")));
            }
            if b.height.is_none() && b.faces == BlendFaces::All {
                return Err(SpecError(format!(
                    "{at}.blend: needs a height range or a face set (else it is a constant mix; \
                     change the colour instead)"
                )));
            }
        }
        Ok(())
    }
}

/// Light a material emits: a hue and a brightness, kept apart, so an author brightens without
/// shifting colour (`docs/research/emissive-light.md` §2.1).
///
/// The linear-RGB radiance leaving a face along its normal is `radiance × hue`, where `hue` is
/// `colour` in linear light scaled to a luminance of 1 ([`GlowSpec::linear_rgb`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GlowSpec {
    /// The hue, sRGB `#rrggbb`; only its chromaticity is used (its brightness is `radiance`).
    /// Must not be black.
    pub colour: String,
    /// Radiance along a face's normal, linear, relative to the look's reference white (1 is a
    /// perfect white diffuse surface lit by the sun at normal incidence): above 0, at most 1e4.
    #[schemars(extend("x-unit" = "1"))]
    pub radiance: f64,
    /// Whether opaque matter shines from its exposed faces, or each cell in all directions.
    #[serde(default)]
    pub mode: GlowMode,
}

/// How a glowing material emits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum GlowMode {
    /// Opaque matter: its exposed faces emit (a lamp, a screen, lava).
    #[default]
    Surface,
    /// A flame or plasma: each cell emits in all directions.
    Volume,
}

/// The most a glow's `radiance` may be (relative to the reference white).
pub const MAX_GLOW_RADIANCE: f64 = 1.0e4;

/// sRGB byte to linear light.
fn srgb_to_linear(v: u8) -> f64 {
    let v = f64::from(v) / 255.0;
    if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

impl GlowSpec {
    /// Checks the radiance and the hue, under `at` (`materials[2].glow`).
    ///
    /// # Errors
    /// A radiance that is not finite, not above 0 or above [`MAX_GLOW_RADIANCE`]; a colour that is
    /// not `#rrggbb` or is black (no hue to scale).
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        let r = self.radiance;
        if !(r.is_finite() && r > 0.0 && r <= MAX_GLOW_RADIANCE) {
            return Err(SpecError(format!(
                "{at}.radiance: {r} must be finite, above 0 and at most {MAX_GLOW_RADIANCE:e}"
            )));
        }
        match crate::world::parse_colour(&self.colour) {
            None => Err(SpecError(format!("{at}.colour: `{}` is not a colour `#rrggbb`", self.colour))),
            Some([0, 0, 0]) => {
                Err(SpecError(format!("{at}.colour: `{}` is black, which has no hue to scale", self.colour)))
            }
            Some(_) => Ok(()),
        }
    }

    /// The radiance along a face's normal as linear RGB, relative to the reference white:
    /// `radiance × hue`, the hue having a luminance (Rec. 709) of 1. Zero where the spec is not
    /// valid (validation refuses those first).
    #[must_use]
    pub fn linear_rgb(&self) -> [f32; 3] {
        let Some(rgb) = crate::world::parse_colour(&self.colour) else { return [0.0; 3] };
        let lin = rgb.map(srgb_to_linear);
        let luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
        if !(luminance > 0.0 && self.radiance.is_finite()) {
            return [0.0; 3];
        }
        let k = self.radiance / luminance;
        lin.map(|c| (c * k) as f32)
    }
}

/// A density field as a scene writes it ([`cav_core::density::DensityField`], which says how each
/// is integrated): added to the material's density, kg/m³, at a point of the body's frame
/// (metres). Every kind is read exactly through each voxel's moments (a polynomial on each piece
/// between known planes); the noises and the hash are integer-hashed, so a body weighs the same
/// bits on every platform.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum DensityFieldSpec {
    /// `Σ coefficient · x^a y^b z^c`, each term of total degree at most 3.
    Polynomial {
        /// The terms.
        terms: Vec<PolynomialTerm>,
    },
    /// Lattice noise: `amplitude × noise(x / wavelength)`.
    Noise {
        /// Which noise.
        kind: NoiseKindSpec,
        /// The lattice's spacing, metres (at least 1e-9).
        #[schemars(extend("x-unit" = "m"))]
        wavelength: f64,
        /// kg/m³.
        #[schemars(extend("x-unit" = "kg/m^3"))]
        amplitude: f64,
        /// Keys the lattice's values.
        #[serde(default)]
        #[schemars(extend("x-unit" = "1"))]
        seed: u64,
    },
    /// A value from `−amplitude` to `amplitude` for each cube of side `cell` of a lattice through
    /// the body's centre, from an integer hash.
    Hash {
        /// The cube's side, metres (at least 1e-9).
        #[schemars(extend("x-unit" = "m"))]
        cell: f64,
        /// kg/m³.
        #[schemars(extend("x-unit" = "kg/m^3"))]
        amplitude: f64,
        /// Keys the values.
        #[serde(default)]
        #[schemars(extend("x-unit" = "1"))]
        seed: u64,
    },
    /// Constant pieces along an axis: `values[0]` below `breaks[0]`, and so on, the last above the
    /// last break (one more value than breaks; breaks rising, metres; values kg/m³).
    Piecewise {
        /// Along which axis.
        axis: crate::shape::Axis,
        /// Metres, strictly rising.
        #[schemars(extend("x-unit" = "m"))]
        breaks: Vec<f64>,
        /// kg/m³.
        #[schemars(extend("x-unit" = "kg/m^3"))]
        values: Vec<f64>,
    },
    /// A sampled 3-D texture, blended trilinearly, 0 outside its samples: `values` x fastest,
    /// at `origin + pitch (i, j, k)`.
    Sampled {
        /// The first sample's place, metres.
        #[schemars(extend("x-unit" = "m"))]
        origin: [f64; 3],
        /// Metres between samples (at least 1e-9).
        #[schemars(extend("x-unit" = "m"))]
        pitch: f64,
        /// Samples along x, y and z, at least 2 each; at most 2^24 in all.
        #[schemars(extend("x-unit" = "1"))]
        dims: [u32; 3],
        /// kg/m³.
        #[schemars(extend("x-unit" = "kg/m^3"))]
        values: Vec<f64>,
    },
    /// The terms added.
    Sum(Vec<DensityFieldSpec>),
    /// The terms multiplied.
    Product(Vec<DensityFieldSpec>),
}

/// One term of a [`DensityFieldSpec::Polynomial`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PolynomialTerm {
    /// The powers of x, y and z; their sum at most 3.
    #[schemars(extend("x-unit" = "1"))]
    pub powers: [u8; 3],
    /// kg/m^(3 + the powers' sum).
    #[schemars(extend("x-unit" = "kg/m^(3+n)"))]
    pub coefficient: f64,
}

/// Which lattice noise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum NoiseKindSpec {
    /// Perlin's improved noise.
    Perlin,
    /// Value noise.
    Value,
}

impl DensityFieldSpec {
    /// The core's field.
    #[must_use]
    pub fn core(&self) -> cav_core::density::DensityField {
        use cav_core::density::{DensityField as F, NoiseKind};
        match self {
            Self::Polynomial { terms } => {
                F::Polynomial(terms.iter().map(|t| (t.powers, t.coefficient)).collect())
            }
            Self::Noise { kind, wavelength, amplitude, seed } => F::Noise {
                kind: match kind {
                    NoiseKindSpec::Perlin => NoiseKind::Perlin,
                    NoiseKindSpec::Value => NoiseKind::Value,
                },
                wavelength: *wavelength,
                amplitude: *amplitude,
                seed: *seed,
            },
            Self::Hash { cell, amplitude, seed } => {
                F::Hash { cell: *cell, amplitude: *amplitude, seed: *seed }
            }
            Self::Piecewise { axis, breaks, values } => F::Piecewise {
                axis: match axis {
                    crate::shape::Axis::X => 0,
                    crate::shape::Axis::Y => 1,
                    crate::shape::Axis::Z => 2,
                },
                breaks: breaks.clone(),
                values: values.clone(),
            },
            Self::Sampled { origin, pitch, dims, values } => F::Sampled {
                origin: cav_core::Vec3::from_array(*origin),
                pitch: *pitch,
                dims: *dims,
                values: values.clone(),
            },
            Self::Sum(terms) => F::Sum(terms.iter().map(Self::core).collect()),
            Self::Product(terms) => F::Product(terms.iter().map(Self::core).collect()),
        }
    }

    /// A linear field, `gradient · x` (kg/m⁴, the body's frame): a convenience for scenes and tests.
    #[must_use]
    pub fn linear(gradient: [f64; 3]) -> Self {
        let terms = (0..3)
            .filter(|a| gradient[*a] != 0.0)
            .map(|a| {
                let mut powers = [0u8; 3];
                powers[a] = 1;
                PolynomialTerm { powers, coefficient: gradient[a] }
            })
            .collect();
        Self::Polynomial { terms }
    }
}

impl MaterialSpec {
    /// A material of a label, a density (kg/m³) and a colour (`#rrggbb`), its other properties
    /// unknown.
    #[must_use]
    pub fn plain(label: &str, density: f64, colour: &str) -> Self {
        Self {
            friction: None,
            restitution: None,
            label: label.into(),
            density,
            colour: colour.into(),
            young: None,
            poisson: None,
            conductivity: None,
            heat_capacity: None,
            expansion: None,
            source: None,
            field: None,
            glow: None,
            colour_rule: None,
            absorption: None,
            scattering: None,
            loss_factor: None,
            max_tl: None,
            damping: None,
            sway: None,
        }
    }

    /// Checks every number and the colour, under `at` (`materials[2]`, `world.materials[0]`).
    ///
    /// # Errors
    /// The first field out of its range, by its path.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        if self.label.trim().is_empty() {
            return Err(SpecError(format!("{at}.label: must not be empty")));
        }
        crate::spec::short(&format!("{at}.label"), &self.label, limits::LABEL)?;
        crate::spec::within(&format!("{at}.density"), self.density, (0.0, limits::DENSITY))?;
        if crate::world::parse_colour(&self.colour).is_none() {
            return Err(SpecError(format!("{at}.colour: `{}` is not a colour `#rrggbb`", self.colour)));
        }
        let open = |name: &str, value: Option<f64>, most: f64| match value {
            Some(v) if !(v.is_finite() && v > 0.0 && v <= most) => {
                Err(SpecError(format!("{at}.{name}: {v} must be above 0 and at most {most:e}")))
            }
            _ => Ok(()),
        };
        open("young", self.young, 1.0e13)?;
        open("conductivity", self.conductivity, 1.0e4)?;
        open("heat_capacity", self.heat_capacity, 1.0e5)?;
        if let Some(nu) = self.poisson {
            crate::spec::within(&format!("{at}.poisson"), nu, (-1.0, 0.5))?;
        }
        if let Some(alpha) = self.expansion {
            crate::spec::within(&format!("{at}.expansion"), alpha, (-1.0e-3, 1.0e-3))?;
        }
        if let Some(source) = &self.source {
            crate::spec::short(&format!("{at}.source"), source, limits::LABEL)?;
        }
        crate::dynamics::spec::validate_surface(at, self.friction, self.restitution)?;
        if let Some(field) = &self.field {
            field.core().validate(&format!("{at}.field")).map_err(|e| SpecError(e.0))?;
        }
        if let Some(glow) = &self.glow {
            glow.validate(&format!("{at}.glow"))?;
        }
        if let Some(rule) = &self.colour_rule {
            rule.validate(&format!("{at}.colour_rule"))?;
        }
        if let Some(bands) = &self.absorption {
            for (band, &alpha) in bands.iter().enumerate() {
                crate::spec::within(&format!("{at}.absorption[{band}]"), alpha, (0.0, 1.0))?;
            }
        }
        if let Some(s) = self.scattering {
            crate::spec::within(&format!("{at}.scattering"), s, (0.0, 1.0))?;
        }
        if let Some(eta) = self.loss_factor {
            crate::spec::within(&format!("{at}.loss_factor"), eta, (MIN_LOSS_FACTOR, MAX_LOSS_FACTOR))?;
        }
        if let Some(cap) = self.max_tl {
            crate::spec::within(&format!("{at}.max_tl"), cap, (MIN_MAX_TL_DB, MAX_TL_LIMIT_DB))?;
        }
        if let Some(zeta) = self.damping {
            crate::spec::within(
                &format!("{at}.damping"),
                zeta,
                (crate::rig::sway::MIN_DAMPING_RATIO, crate::rig::sway::MAX_DAMPING_RATIO),
            )?;
        }
        if let Some(sway) = &self.sway {
            sway.validate(&format!("{at}.sway"))?;
        }
        Ok(())
    }

    /// Its colour as sRGB bytes (mid grey if the text is not a colour, which validation refuses).
    #[must_use]
    pub fn rgb(&self) -> [u8; 3] {
        crate::world::parse_colour(&self.colour).unwrap_or([128; 3])
    }

    /// Per-band surface absorption (`63 Hz … 8 kHz`), falling back to [`DEFAULT_ABSORPTION`] when
    /// `self.absorption` is `None`.
    #[must_use]
    pub fn effective_absorption(&self) -> [f64; EAR_BANDS] {
        self.absorption.unwrap_or(DEFAULT_ABSORPTION)
    }

    /// Diffuse surface scattering coefficient in `[0, 1]`, falling back to [`DEFAULT_SCATTERING`]
    /// when `self.scattering` is `None`.
    #[must_use]
    pub fn effective_scattering(&self) -> f64 {
        self.scattering.unwrap_or(DEFAULT_SCATTERING)
    }

    /// Internal structural damping loss factor `η` in `(0, 1]`, falling back to
    /// [`DEFAULT_LOSS_FACTOR`] when `self.loss_factor` is `None`.
    #[must_use]
    pub fn effective_loss_factor(&self) -> f64 {
        self.loss_factor.unwrap_or(DEFAULT_LOSS_FACTOR)
    }

    /// Flanking transmission-loss ceiling (`dB`), falling back to [`DEFAULT_MAX_TL_DB`] (`60 dB`)
    /// when `self.max_tl` is `None`.
    #[must_use]
    pub fn effective_max_tl_db(&self) -> f64 {
        self.max_tl.unwrap_or(DEFAULT_MAX_TL_DB)
    }

    /// Structural sway / rod critical-damping ratio `ζ` in `[MIN_DAMPING_RATIO, MAX_DAMPING_RATIO]`
    /// (`TASK-S6-31`, `docs/research/sway.md` §2.1): returns `self.damping` when explicitly given,
    /// otherwise `0.5 * loss_factor` (small-damping hysteretic conversion `ζ = η / 2`) when
    /// `self.loss_factor` is set, or `None` when neither is present.
    #[must_use]
    pub fn sway_damping_ratio(&self) -> Option<f64> {
        self.damping.or_else(|| {
            self.loss_factor.map(|eta| {
                (0.5 * eta).clamp(crate::rig::sway::MIN_DAMPING_RATIO, crate::rig::sway::MAX_DAMPING_RATIO)
            })
        })
    }

    /// Builds a validated flanking-capped [`ElasticSlab`] of `thickness_m` metres from this
    /// material's `density`, `young`, `poisson`, `loss_factor` and `max_tl`.
    ///
    /// # Errors
    /// Refuses with [`AcousticMaterialError::MissingYoungModulus`] when `self.young` is `None` or
    /// [`AcousticMaterialError::MissingPoissonRatio`] when `self.poisson` is `None` (never guessing
    /// missing elastic constants), or with [`AcousticMaterialError::InvalidDensity`],
    /// [`AcousticMaterialError::InvalidYoungModulus`],
    /// [`AcousticMaterialError::InvalidPoissonRatio`] (e.g. `poisson` on the `-1.0` or `0.5`
    /// boundary), [`AcousticMaterialError::InvalidThickness`],
    /// [`AcousticMaterialError::InvalidLossFactor`] or [`AcousticMaterialError::InvalidMaxTl`] when
    /// any parameter lies outside its physical plate domain.
    pub fn elastic_slab(&self, thickness_m: f64) -> Result<ElasticSlab, AcousticMaterialError> {
        ElasticSlab::try_new(
            self.density,
            self.young,
            self.poisson,
            thickness_m,
            self.effective_loss_factor(),
            Some(self.effective_max_tl_db()),
        )
    }

    /// Builds a validated uncapped [`ElasticSlab`] (`max_tl = None`) of `thickness_m` metres.
    ///
    /// # Errors
    /// As [`Self::elastic_slab`].
    pub fn uncapped_elastic_slab(&self, thickness_m: f64) -> Result<ElasticSlab, AcousticMaterialError> {
        ElasticSlab::try_new(
            self.density,
            self.young,
            self.poisson,
            thickness_m,
            self.effective_loss_factor(),
            None,
        )
    }

    /// Isotropic plate bending stiffness per unit width `B = E h³ / (12 (1 - ν²))` (`N·m`) for a
    /// slab of `thickness_m` metres.
    ///
    /// # Errors
    /// As [`Self::elastic_slab`].
    pub fn bending_stiffness_nm(&self, thickness_m: f64) -> Result<f64, AcousticMaterialError> {
        Ok(self.elastic_slab(thickness_m)?.bending_stiffness_nm())
    }

    /// Critical (coincidence) frequency `f_c = (c_0² / (2 π)) √(m'' / B)` (`Hz`) in standard
    /// `20 °C` air (`c_0 = 343.2 m/s`) for a slab of `thickness_m` metres.
    ///
    /// # Errors
    /// As [`Self::elastic_slab`].
    pub fn coincidence_frequency_hz(&self, thickness_m: f64) -> Result<f64, AcousticMaterialError> {
        Ok(self.elastic_slab(thickness_m)?.coincidence_frequency_hz())
    }

    /// Normal-incidence limp-leaf mass-law transmission loss `10 lg[1 + (π f m'' / Z_0)²]` (`dB`)
    /// at `frequency_hz` through a slab of `thickness_m` metres (`m'' = density * thickness_m`).
    ///
    /// # Errors
    /// Returns [`AcousticMaterialError::InvalidDensity`],
    /// [`AcousticMaterialError::InvalidThickness`] or [`AcousticMaterialError::InvalidFrequency`]
    /// when `density`, `thickness_m` or `frequency_hz` lies outside its physical domain.
    pub fn limp_mass_law_tl_db(
        &self,
        thickness_m: f64,
        frequency_hz: f64,
    ) -> Result<f64, AcousticMaterialError> {
        if !(self.density.is_finite()
            && (cav_core::acoustics::MIN_SLAB_DENSITY_KG_M3..=cav_core::acoustics::MAX_SLAB_DENSITY_KG_M3)
                .contains(&self.density))
        {
            return Err(AcousticMaterialError::InvalidDensity { density_kg_m3: self.density });
        }
        if !(thickness_m.is_finite() && (MIN_THICKNESS_M..=MAX_THICKNESS_M).contains(&thickness_m)) {
            return Err(AcousticMaterialError::InvalidThickness { thickness_m });
        }
        limp_mass_law_tl_db(self.density * thickness_m, frequency_hz)
    }

    /// Flanking-capped single-leaf transmission loss (`dB`) at `frequency_hz` through a slab of
    /// `thickness_m` metres (mass law below `f_c / 2`, Sharp's `loss_factor`-damped model above,
    /// capped at [`Self::effective_max_tl_db`]; `docs/research/audio.md` §2.2, `SA-3`).
    ///
    /// # Errors
    /// As [`Self::elastic_slab`], or [`AcousticMaterialError::InvalidFrequency`] when
    /// `frequency_hz <= 0` or non-finite.
    pub fn transmission_loss_db(
        &self,
        thickness_m: f64,
        frequency_hz: f64,
    ) -> Result<f64, AcousticMaterialError> {
        self.elastic_slab(thickness_m)?.transmission_loss_db(frequency_hz)
    }

    /// Uncapped single-leaf transmission loss (`dB`) at `frequency_hz` through a slab of
    /// `thickness_m` metres (`max_tl` cap omitted).
    ///
    /// # Errors
    /// As [`Self::transmission_loss_db`].
    pub fn uncapped_transmission_loss_db(
        &self,
        thickness_m: f64,
        frequency_hz: f64,
    ) -> Result<f64, AcousticMaterialError> {
        self.uncapped_elastic_slab(thickness_m)?.uncapped_transmission_loss_db(frequency_hz)
    }

    /// Flanking-capped single-leaf transmission loss (`dB`) across all 8 audible octave bands
    /// ([`EAR_BAND_CENTRES_HZ`], `63 Hz … 8 kHz`) for a slab of `thickness_m` metres.
    ///
    /// # Errors
    /// As [`Self::elastic_slab`].
    pub fn band_transmission_loss_db(
        &self,
        thickness_m: f64,
    ) -> Result<[f64; EAR_BANDS], AcousticMaterialError> {
        Ok(self.elastic_slab(thickness_m)?.band_transmission_loss_db())
    }
}

/// The glow palette of a list of materials (by index): for each, `[r, g, b, kind]`, the linear RGB
/// radiance along a face's normal ([`GlowSpec::linear_rgb`]) and `kind` 0 for matter that does
/// not shine, 1 for [`GlowMode::Surface`], 2 for [`GlowMode::Volume`].
///
/// **Empty when no material glows**, so a scene that does not use glow carries and uploads
/// nothing; the colour palette is separate and never reads this (the data look's identity).
#[must_use]
pub fn glow_palette(materials: &[MaterialSpec]) -> Vec<[f32; 4]> {
    if materials.iter().all(|m| m.glow.is_none()) {
        return Vec::new();
    }
    materials
        .iter()
        .map(|m| match &m.glow {
            None => [0.0; 4],
            Some(g) => {
                let [r, gr, b] = g.linear_rgb();
                [r, gr, b, if g.mode == GlowMode::Surface { 1.0 } else { 2.0 }]
            }
        })
        .collect()
}

/// The colour rules of a list of materials (by index) as the GPU's table holds them: two rows a
/// material, `[jitter, to, from, to_height]` then `[flags, 0, 0, 0]`, where `to` is the target's
/// index plus one (0 for none, so a row of zeros is a material with no rule), `[from, to_height]` the
/// height range in metres (the shader reads it only
/// when `flags & 1`) and `flags` is bit 0 for a height range, bits 1 and 2 for the faces (0 all,
/// 1 steep, 2 flat; `(flags >> 1) & 3`). A target the list does not hold reads as none.
///
/// **Empty when no material has a rule**, so a scene that does not use them carries and uploads
/// nothing; the colour palette is separate and never reads this (the data look's identity).
#[must_use]
pub fn colour_rules(materials: &[MaterialSpec]) -> Vec<[f32; 4]> {
    if materials.iter().all(|m| m.colour_rule.is_none()) {
        return Vec::new();
    }
    let mut rows = Vec::with_capacity(materials.len() * 2);
    for m in materials {
        let Some(rule) = &m.colour_rule else {
            rows.push([0.0; 4]);
            rows.push([0.0; 4]);
            continue;
        };
        let blend = rule.blend.as_ref();
        let to = blend.and_then(|b| materials.iter().position(|o| o.label == b.to));
        let (h0, h1) = blend.and_then(|b| b.height).map_or((0.0, 0.0), |[a, b]| (a as f32, b as f32));
        let faces = match blend.map_or(BlendFaces::All, |b| b.faces) {
            BlendFaces::All => 0.0,
            BlendFaces::Steep => 1.0,
            BlendFaces::Flat => 2.0,
        };
        let has_height = blend.is_some_and(|b| b.height.is_some());
        rows.push([rule.jitter as f32, to.map_or(0.0, |i| (i + 1) as f32), h0, h1]);
        rows.push([f32::from(u8::from(has_height)) + 2.0 * faces, 0.0, 0.0, 0.0]);
    }
    rows
}

/// Visual-only sway rules of a list of materials (by index) as the GPU's uniform table holds
/// them (`TASK-S6-34`): two rows per material, `[kind_tag, amplitude_m, frequency_hz,
/// height_or_stiffness]` then `[wavenumber_rad_per_m, flutter_amplitude_m, flutter_frequency_hz,
/// fade_distance_m]`.
///
/// **Empty when no material carries a sway rule**, so scenes without swaying materials carry and
/// upload nothing.
#[must_use]
pub fn sway_rules(materials: &[MaterialSpec]) -> Vec<[f32; 4]> {
    if materials.iter().all(|m| m.sway.is_none()) {
        return Vec::new();
    }
    let mut rows = Vec::with_capacity(materials.len() * 2);
    for m in materials {
        let Some(sway) = &m.sway else {
            rows.push([0.0; 4]);
            rows.push([0.0; 4]);
            continue;
        };
        let scale_or_stiff = match sway.kind {
            SwayKind::Foliage | SwayKind::Grass => sway.height_scale_m as f32,
            _ => sway.stiffness as f32,
        };
        rows.push([
            f32::from(sway.kind.as_u8()),
            sway.amplitude_m as f32,
            sway.frequency_hz as f32,
            scale_or_stiff,
        ]);
        rows.push([
            sway.wavenumber_rad_per_m as f32,
            sway.flutter_amplitude_m as f32,
            sway.flutter_frequency_hz as f32,
            sway.fade_distance_m as f32,
        ]);
    }
    rows
}

/// The library, in the file's order.
///
/// # Panics
/// When the built-in file does not read: `the_library_is_valid` fails first.
pub fn library() -> &'static [MaterialSpec] {
    static LIBRARY: OnceLock<Vec<MaterialSpec>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| ron::from_str(MATERIALS_RON).expect("scenes/materials.ron reads (a test holds it)"))
}

/// The material called `label`: the scene's own (`scene`, a scene's `materials`) if it has one of
/// that label, else the library's.
#[must_use]
pub fn find<'a>(scene: &'a [MaterialSpec], label: &str) -> Option<&'a MaterialSpec> {
    scene.iter().find(|m| m.label == label).or_else(|| library().iter().find(|m| m.label == label))
}

/// Every material a scene can name: its own, then the library's it does not shadow.
#[must_use]
pub fn every(scene: &[MaterialSpec]) -> Vec<&MaterialSpec> {
    let mut out: Vec<&MaterialSpec> = scene.iter().collect();
    out.extend(library().iter().filter(|m| !scene.iter().any(|s| s.label == m.label)));
    out
}

/// Checks a scene's own materials: each valid, the labels unique, at most
/// [`MAX_SCENE_MATERIALS`].
///
/// # Errors
/// The first that fails, by its path under `materials`.
pub fn validate(scene: &[MaterialSpec]) -> Result<(), SpecError> {
    if scene.len() > MAX_SCENE_MATERIALS {
        return Err(SpecError(format!(
            "materials: {} materials is more than {MAX_SCENE_MATERIALS}",
            scene.len()
        )));
    }
    for (n, m) in scene.iter().enumerate() {
        m.validate(&format!("materials[{n}]"))?;
        if scene[..n].iter().any(|o| o.label == m.label) {
            return Err(SpecError(format!("materials[{n}].label: `{}` is used twice", m.label)));
        }
    }
    check_blend_targets(scene, "materials")
}

/// Checks that every colour rule's blend names another material of `list`, under `at`
/// (`materials`, `world.materials`).
///
/// # Errors
/// The first blend whose target is the material itself or not in the list, by its path.
pub fn check_blend_targets(list: &[MaterialSpec], at: &str) -> Result<(), SpecError> {
    for (n, m) in list.iter().enumerate() {
        let target = m.colour_rule.as_ref().and_then(|r| r.blend.as_ref()).map(|b| &b.to);
        if let Some(to) = target
            && (*to == m.label || !list.iter().any(|o| o.label == *to))
        {
            return Err(SpecError(format!(
                "{at}[{n}].colour_rule.blend.to: `{to}` must be another material of the list"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_library_is_valid() {
        // S19 M1: every entry reads and is valid, the labels unique, each with a source. Control:
        // the file with a label written twice is refused, naming the second.
        let all = library();
        assert!(all.len() >= 12, "{} materials", all.len());
        assert_eq!(validate(all), Ok(()));
        assert!(
            all.iter().all(|m| {
                m.density > 0.0
                    && m.source.is_some()
                    && m.absorption.is_some()
                    && m.scattering.is_some()
                    && m.loss_factor.is_some()
            }),
            "each weighs, carries acoustic surface data and says whence"
        );
        let brick = find(&[], "brick").expect("library holds brick");
        assert!(brick.young.is_some() && brick.poisson.is_some(), "brick E and nu filled for S31");
        assert_eq!(find(&[], "lead").map(|m| m.density), Some(11340.0));
        let mut doubled = all.to_vec();
        doubled.push(all[0].clone());
        let why = validate(&doubled).unwrap_err().0;
        assert!(why.starts_with(&format!("materials[{}].label", all.len())), "{why}");
    }

    /// An sRGB colour in CIE L*a*b* (D65).
    fn lab([r, g, b]: [u8; 3]) -> [f64; 3] {
        let lin = |v: u8| {
            let v = f64::from(v) / 255.0;
            if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        let (r, g, b) = (lin(r), lin(g), lin(b));
        let x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.950_47;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.088_83;
        let d: f64 = 6.0 / 29.0;
        let f = |t: f64| if t > d.powi(3) { t.cbrt() } else { t / (3.0 * d * d) + 4.0 / 29.0 };
        [116.0 * f(y) - 16.0, 500.0 * (f(x) - f(y)), 200.0 * (f(y) - f(z))]
    }

    /// How far apart two colours look: the CIE 1976 ΔE*ab.
    fn apart(a: [u8; 3], b: [u8; 3]) -> f64 {
        let (a, b) = (lab(a), lab(b));
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    #[test]
    fn every_two_materials_look_apart() {
        // S19's review, UX and minor 20: steel, tungsten and lead were three greys a few units of
        // ΔE apart. Every two library materials are now at least 15 apart (2.3 is the least a
        // person sees; 15 is plain at a glance). Control: the colours steel and tungsten had are
        // under it.
        let all = library();
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                let d = apart(a.rgb(), b.rgb());
                assert!(d >= 15.0, "{} and {} are {d:.1} apart", a.label, b.label);
            }
        }
        assert!(
            apart([0x8a, 0x8f, 0x96], [0x7d, 0x83, 0x8a]) < 15.0,
            "the control: the old steel and tungsten"
        );
    }

    #[test]
    fn a_scene_s_material_comes_before_the_library_s() {
        // A scene that says lead is lighter (a hollow brick of it) has its own way; the library's
        // lead is untouched, and a label neither has is none. Control: without the scene's, the
        // library's.
        let own = [MaterialSpec { label: "lead".into(), density: 5000.0, ..library()[1].clone() }];
        assert_eq!(find(&own, "lead").map(|m| m.density), Some(5000.0));
        assert_eq!(find(&[], "lead").map(|m| m.density), Some(11340.0));
        assert!(find(&own, "unobtainium").is_none());
        let every = every(&own);
        assert_eq!(every.iter().filter(|m| m.label == "lead").count(), 1);
        assert_eq!(every.len(), library().len());
        let bad = MaterialSpec { colour: "red".into(), ..own[0].clone() };
        assert!(bad.validate("materials[0]").unwrap_err().0.starts_with("materials[0].colour"));
        let soft = MaterialSpec { poisson: Some(0.7), ..own[0].clone() };
        assert!(soft.validate("m").unwrap_err().0.starts_with("m.poisson"));
    }

    /// A material `lamp` with the given glow.
    fn lamp(radiance: f64, colour: &str) -> MaterialSpec {
        MaterialSpec {
            glow: Some(GlowSpec { colour: colour.into(), radiance, mode: GlowMode::Surface }),
            ..MaterialSpec::plain("lamp", 100.0, "#cccccc")
        }
    }

    #[test]
    fn a_glow_out_of_range_is_refused_by_name() {
        // TASK-S21-07. Criteria (written first): radiance NaN, infinite, 0, negative, 1e30 and
        // 1e4 + 1 are each refused with an error naming `materials[0].glow.radiance`; a black
        // hue and a text that is not `#rrggbb` are refused naming `.colour`; 1e-6, 1 and exactly
        // 1e4 are accepted. Control (the property "the check is what refuses"): the same bad
        // values *parse* from RON, so only validate stands between them and the renderer.
        for bad in [f64::NAN, f64::INFINITY, 0.0, -1.0, 1.0e30, 1.0e4 + 1.0] {
            let why = lamp(bad, "#ffb060").validate("materials[0]").unwrap_err().0;
            assert!(why.starts_with("materials[0].glow.radiance"), "{bad}: {why}");
        }
        for (hue, word) in
            [("#000000", "black"), ("ffb060", "colour"), ("#ffb06", "colour"), ("#gggggg", "colour")]
        {
            let why = lamp(5.0, hue).validate("materials[0]").unwrap_err().0;
            assert!(why.starts_with("materials[0].glow.colour") && why.contains(word), "{hue}: {why}");
        }
        for good in [1.0e-6, 1.0, 1.0e4] {
            assert_eq!(lamp(good, "#ffb060").validate("m"), Ok(()), "{good}");
        }
        // The control: a build without the check would accept every one of these, because the
        // data reads (the RON carries them through).
        for text in ["1e30", "-3.0", "0.0"] {
            let src = format!(
                "(label: \"x\", density: 1.0, colour: \"#808080\", glow: Some((colour: \"#ffb060\", radiance: {text})))"
            );
            let read: MaterialSpec = ron::from_str(&src).expect("the data reads; only validate refuses");
            assert!(read.validate("m").is_err(), "{text}");
        }
        assert_eq!(
            validate(&[lamp(f64::NAN, "#ffb060")]).unwrap_err().0.split(':').next(),
            Some("materials[0].glow.radiance")
        );
    }

    #[test]
    fn hue_and_brightness_are_separate() {
        // Criteria: the linear RGB is radiance × a hue of luminance 1, so doubling the radiance
        // doubles every channel and changes no ratio; two hues of one radiance have equal
        // luminance (0.2126 R + 0.7152 G + 0.0722 B = radiance); white at 40 is 40 each way.
        // Control: the sRGB bytes of the two hues are not equal-luminance, so a glow that used the
        // colour as it stands would differ (checked).
        let luminance =
            |c: [f32; 3]| 0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2]);
        let a = lamp(10.0, "#ffb060").glow.unwrap().linear_rgb();
        let b = lamp(20.0, "#ffb060").glow.unwrap().linear_rgb();
        for k in 0..3 {
            assert!((f64::from(b[k]) - 2.0 * f64::from(a[k])).abs() <= 1e-4 * f64::from(b[k]));
        }
        let c = lamp(10.0, "#3060ff").glow.unwrap().linear_rgb();
        assert!((luminance(a) - 10.0).abs() < 1e-4 && (luminance(c) - 10.0).abs() < 1e-4);
        let w = lamp(40.0, "#ffffff").glow.unwrap().linear_rgb();
        assert!(w.iter().all(|v| (v - 40.0).abs() < 1e-3), "{w:?}");
        let raw = |hex: &str| {
            let [r, g, b] = crate::world::parse_colour(hex).unwrap().map(srgb_to_linear);
            0.2126 * r + 0.7152 * g + 0.0722 * b
        };
        assert!((raw("#ffb060") - raw("#3060ff")).abs() > 0.1, "control: the raw hues differ in brightness");
    }

    #[test]
    fn the_glow_palette_is_empty_without_glow_and_leaves_the_colours_alone() {
        // A scene with no glowing material carries no glow palette (nothing to upload); with one
        // it has a row a material, 0 kind for the others, and the colours are the same bytes
        // either way. Control: a surface and a volume material have different kinds.
        let plain = vec![MaterialSpec::plain("a", 1.0, "#808080"), MaterialSpec::plain("b", 1.0, "#404040")];
        assert!(glow_palette(&plain).is_empty());
        let mut lit = plain.clone();
        lit[1].glow = Some(GlowSpec { colour: "#ffffff".into(), radiance: 3.0, mode: GlowMode::Volume });
        let rows = glow_palette(&lit);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], [0.0; 4]);
        assert_eq!(rows[1][3], 2.0);
        lit[1].glow.as_mut().unwrap().mode = GlowMode::Surface;
        assert_eq!(glow_palette(&lit)[1][3], 1.0);
        assert_eq!(
            plain.iter().map(MaterialSpec::rgb).collect::<Vec<_>>(),
            lit.iter().map(MaterialSpec::rgb).collect::<Vec<_>>()
        );
    }
}
