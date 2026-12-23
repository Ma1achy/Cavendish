//! Physically based aerial perspective on drawn world surfaces (`TASK-S21-29`,
//! `docs/research/atmosphere.md` §§1, 4.5, 8.5, 10; Hillaire 2020 §5.4): the Rust `f32` CPU twin
//! and `@group(2)` GPU bind-group layout of `aerial.wgsl`.
//!
//! ## Model and units
//! - **Input and output units.** Linear RGB radiance in the beauty look's photometric unit whites
//!   (`1.0 = E_sun / π`, `docs/research/emissive-light.md` §2, `docs/research/atmosphere.md` §2.1).
//!   Applied *after* surface direct + ambient + emitter lighting and *before* [`crate::daylight::tone`]:
//!   `colour_out = colour_in × T_rgb + π · L_inscatter`.
//! - **Exponentially spaced froxel slices (`1 m` to `32 km`).** In-scattered radiance `L / E_sun`
//!   (`sr⁻¹`) is fetched via explicit `textureLoad` `f32` trilinear interpolation from
//!   [`cav_core::atmosphere::AerialPerspectiveLut`] (`32 × 32 × 32` `rgba32float`, core WebGPU
//!   without `float32-filterable`), smoothly fading to `0` between `1 m` and `0 m`.
//! - **Per-channel warm extinction (`T_rgb`).** Transmittance along the camera-to-surface segment
//!   `[0, d]` is integrated per channel `(680, 550, 440)` nm with a 4-step midpoint spherical shell
//!   quadrature (`h (2 R_g + h)` cancellation-free altitude offset), preserving Rayleigh blue-more-
//!   than-red extinction (`2.8 %, 3.1 %, 3.8 %` at `400 m` in `50 km` clear air; `0.6 %, 0.9 %,
//!   1.6 %` in Hillaire's `178.2 km` default) while matching `AerialPerspectiveLut`'s mean alpha
//!   transmittance `(T_r + T_g + T_b) / 3`.
//! - **Artist `fog_density` multiplier.** `Daylight::fog_density` (`0.0` by default) scales the
//!   atmosphere's Mie aerosol coefficients via [`Atmosphere::with_fog_density`] (`sqrt(1 + (ρ / σ_M,e)²)`),
//!   so `fog_density = 0.0015 m⁻¹` (`V ≈ 2.5–2.6 km`) reproduces PR 437's `45 %` extinction at
//!   `400 m` within `<= 2` percentage points with directional solar in-scattering instead of a flat
//!   pastel wash.

use bytemuck::{Pod, Zeroable};
use cav_core::atmosphere::{
    AERIAL_MIN_DISTANCE_M, AerialPerspectiveLut, Atmosphere, DEFAULT_AERIAL_MAX_DISTANCE_M,
};
use cav_gpu::{Gpu, wgpu};

use crate::tracked::{self, GpuMemoryKind as K, TrackedBuffer, TrackedTexture};

/// Midpoint spherical-shell integration steps for per-channel camera-to-surface transmittance
/// (CPU reference & `atmosphere.wgsl::cs_aerial_transmittance`).
pub const AERIAL_TRANS_STEPS: u32 = 4;

/// Width (`log_d` axis) of the precomputed `128 × 64` `Rgba32Float` `aerial_transmittance` LUT.
pub const AERIAL_TRANS_WIDTH: u32 = 128;
/// Height (split-horizon `dir_z` axis) of the precomputed `128 × 64` `aerial_transmittance` LUT.
pub const AERIAL_TRANS_HEIGHT: u32 = 64;
/// Horizon concentration factor for the split-horizon `dir_z` mapping in `aerial_transmittance`.
pub const AERIAL_TRANS_K: f32 = 1.0;
/// Minimum distance (metres) of the logarithmic axis of `aerial_transmittance_lut`.
pub const AERIAL_TRANS_MIN_D: f32 = 2.0;
/// Minimum upper distance bound (metres) of `aerial_transmittance_lut`, covering both world
/// (`32 km`) and cloud (`45 km`) rays.
pub const AERIAL_TRANS_MAX_D_FLOOR: f32 = 45_000.0;

/// Effective sky-dome integration distance (metres) for the analytical height-fog layer so
/// distant peaks and the horizon sky dome match continuously without infinite-slab divergence
/// at high observer altitudes.
pub const SKY_HEIGHT_FOG_DISTANCE_M: f32 = 50_000.0;

/// Linear-space vertical and horizontal height-fog layer lowered from
/// [`cav_sim::weather::HeightFogSpec`], [`crate::daylight::Daylight`], and `eye_world_z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightFogParams {
    /// Base Koschmieder extinction `3.912 / visibility_m` below `base_altitude_m`, `m⁻¹` (`<= 0` = off).
    pub sigma0: f32,
    /// World `z` floor below which density is uniform `sigma0`, metres.
    pub base_altitude_m: f32,
    /// Inverse exponential vertical falloff scale height `1 / height_scale_m`, `m⁻¹`.
    pub inv_scale_height: f32,
    /// Maximum fog opacity cap in `[0, 1]`.
    pub max_opacity: f32,
    /// Camera eye world `z` altitude, metres.
    pub eye_world_z: f32,
    /// Directional forward solar/lunar in-scattering strength in `[0, 1]`.
    pub sun_inscatter: f32,
    /// Cornette–Shanks phase asymmetry `g` in `[0, 0.85]`.
    pub anisotropy_g: f32,
    /// Linear-space ambient sky/horizon fog in-scattering radiance (unit whites).
    pub ambient_rgb: [f32; 3],
    /// Linear-space directional sun/moon radiance illuminating forward scatter (unit whites).
    pub sun_rgb: [f32; 3],
    /// Unit vector toward the directional light (sun by day, moon at night).
    pub sun_dir: [f32; 3],
    /// Orthographic vertical ray offset `[is_ortho (0|1), right_z * half_w, up_z * half_h]`
    /// for sky-dome height-fog parity with orthographic world/cloud rays.
    pub ortho_z_scales: [f32; 3],
}

impl Default for HeightFogParams {
    fn default() -> Self {
        Self::OFF
    }
}

impl HeightFogParams {
    /// Disabled height fog (`sigma0 = 0.0`, zero shader overhead).
    pub const OFF: Self = Self {
        sigma0: 0.0,
        base_altitude_m: 0.0,
        inv_scale_height: 0.0,
        max_opacity: 0.0,
        eye_world_z: 0.0,
        sun_inscatter: 0.0,
        anisotropy_g: 0.0,
        ambient_rgb: [0.0; 3],
        sun_rgb: [0.0; 3],
        sun_dir: [0.0, 0.0, 1.0],
        ortho_z_scales: [0.0; 3],
    };

    /// Lowers a validated [`cav_sim::weather::HeightFogSpec`], optional [`crate::daylight::Daylight`],
    /// and world camera altitude `eye_world_z` into GPU/CPU `f32` height-fog parameters.
    ///
    /// Returns [`Self::OFF`] when `daylight` is `None` (`!look.daylight`) so height fog never
    /// injects a bright unlit wash on non-daylight panes.
    #[must_use]
    pub fn from_spec(
        spec: &cav_sim::weather::HeightFogSpec,
        daylight: Option<&crate::daylight::Daylight>,
        eye_world_z: f32,
    ) -> Self {
        let sigma0 = spec.sigma0() as f32;
        let Some(dl) = daylight else {
            return Self::OFF;
        };
        if !(sigma0.is_finite() && sigma0 > 0.0) {
            return Self::OFF;
        }
        let sd = dl.sun_direction;
        let sd_len = (sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2]).sqrt();
        let sun_dir =
            if sd_len > 1.0e-6 { [sd[0] / sd_len, sd[1] / sd_len, sd[2] / sd_len] } else { [0.0, 0.0, 1.0] };
        let t_elev = ((sun_dir[2] + 0.08) / 0.10).clamp(0.0, 1.0);
        let sun_elev_fade = t_elev * t_elev * (3.0 - 2.0 * t_elev);
        let ambient_rgb =
            [0, 1, 2].map(|c| (0.65 * dl.horizon[c] + 0.35 * dl.sky[c] + 0.18 * dl.sun_colour[c]).max(0.0));
        let sun_rgb = dl.sun_colour.map(|v| (v * sun_elev_fade).max(0.0));
        Self {
            sigma0,
            base_altitude_m: spec.base_altitude_m as f32,
            inv_scale_height: (1.0 / spec.height_scale_m.max(0.1)) as f32,
            max_opacity: (spec.max_opacity as f32).clamp(0.0, 1.0),
            eye_world_z,
            sun_inscatter: (spec.sun_inscatter as f32).clamp(0.0, 1.0),
            anisotropy_g: (spec.anisotropy_g as f32).clamp(0.0, 0.85),
            ambient_rgb,
            sun_rgb,
            sun_dir,
            ortho_z_scales: [0.0; 3],
        }
    }

    /// Resolves active [`HeightFogParams`] for a shaded pane's look (`aerial_perspective && daylight && lit`)
    /// and weather specification, returning `None` when any gate is off.
    #[must_use]
    pub fn for_look(
        weather: Option<&cav_sim::weather::WeatherSpec>,
        aerial_perspective: bool,
        daylight_on: bool,
        lit: bool,
        daylight: &crate::daylight::Daylight,
        eye_world_z: f32,
    ) -> Option<Self> {
        if !(aerial_perspective && daylight_on && lit) {
            return None;
        }
        let spec = weather.and_then(|w| w.height_fog)?;
        let params = Self::from_spec(&spec, Some(daylight), eye_world_z);
        params.is_on().then_some(params)
    }

    /// Attaches orthographic screen-plane vertical ray offsets (`right.z * half_w`, `up.z * half_h`)
    /// so sky-dome height fog matches orthographic foreground rays.
    #[must_use]
    pub fn with_ortho(mut self, is_ortho: bool, right_z_half_w: f32, up_z_half_h: f32) -> Self {
        self.ortho_z_scales = if is_ortho { [1.0, right_z_half_w, up_z_half_h] } else { [0.0, 0.0, 0.0] };
        self
    }

    /// Returns `true` when both `sigma0 > 0` and `max_opacity > 0`.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.sigma0 > 0.0 && self.max_opacity > 0.0
    }

    /// Analytical optical depth along `[0, distance_m]` starting at world `z0` along unit `dir_z`.
    #[must_use]
    pub fn optical_depth(&self, z0: f32, dir_z: f32, distance_m: f32) -> f32 {
        if !self.is_on() {
            return 0.0;
        }
        height_fog_optical_depth(
            self.sigma0,
            self.base_altitude_m,
            self.inv_scale_height,
            z0,
            dir_z,
            distance_m,
        )
    }

    /// Height-fog transmittance `max(1 - max_opacity, exp(-tau))` in `[0, 1]`.
    #[must_use]
    pub fn transmittance(&self, z0: f32, dir_z: f32, distance_m: f32) -> f32 {
        if !self.is_on() {
            return 1.0;
        }
        let tau = self.optical_depth(z0, dir_z, distance_m);
        (-tau).exp().max(1.0 - self.max_opacity.clamp(0.0, 1.0))
    }

    /// Linear-space fog in-scattering radiance along unit view ray `dir`.
    #[must_use]
    pub fn inscatter_colour(&self, dir: [f32; 3]) -> [f32; 3] {
        let cos_theta =
            (dir[0] * self.sun_dir[0] + dir[1] * self.sun_dir[1] + dir[2] * self.sun_dir[2]).clamp(-1.0, 1.0);
        let phase = cav_core::atmosphere::phase_cornette_shanks_f32(cos_theta, self.anisotropy_g);
        let sun_w = self.sun_inscatter * 0.5 * std::f32::consts::PI * phase;
        [
            self.ambient_rgb[0] + self.sun_rgb[0] * sun_w,
            self.ambient_rgb[1] + self.sun_rgb[1] * sun_w,
            self.ambient_rgb[2] + self.sun_rgb[2] * sun_w,
        ]
    }

    /// Composites height fog onto `colour` over segment `[0, distance_m]` from world altitude `z0`.
    #[must_use]
    pub fn apply(&self, colour: [f32; 3], dir: [f32; 3], z0: f32, distance_m: f32) -> [f32; 3] {
        if !self.is_on() {
            return colour;
        }
        let t_fog = self.transmittance(z0, dir[2], distance_m);
        let fog_col = self.inscatter_colour(dir);
        let alpha = 1.0 - t_fog;
        std::array::from_fn(|c| colour[c] * t_fog + fog_col[c] * alpha)
    }

    /// Composites sky-dome height fog at [`SKY_HEIGHT_FOG_DISTANCE_M`] from `self.eye_world_z`.
    #[must_use]
    pub fn apply_sky(&self, dir: [f32; 3], colour: [f32; 3]) -> [f32; 3] {
        self.apply(colour, dir, self.eye_world_z, SKY_HEIGHT_FOG_DISTANCE_M)
    }
}

/// Exact analytical optical depth over an above-base sub-segment `[h_a, h_b] >= 0` of length
/// `seg_len`, overflow-free for steep downward rays and Taylor-expanded for horizontal rays.
#[must_use]
pub fn height_fog_above_tau(sigma0: f32, inv_h: f32, h_a: f32, h_b: f32, seg_len: f32) -> f32 {
    if seg_len <= 0.0 || sigma0 <= 0.0 {
        return 0.0;
    }
    let h_lo = h_a.min(h_b).max(0.0);
    let delta = (h_b - h_a).abs() * inv_h;
    let phi = if delta < 1.0e-2 {
        1.0 - delta * (0.5 - delta * ((1.0 / 6.0) - delta * (1.0 / 24.0)))
    } else {
        (1.0 - (-delta).exp()) / delta
    };
    sigma0 * seg_len * (-h_lo * inv_h).exp() * phi
}

/// Exact piecewise-analytical optical depth of an exponential height-fog layer along `[0, distance_m]`
/// starting at world altitude `z0` along unit `dir_z`.
#[must_use]
pub fn height_fog_optical_depth(
    sigma0: f32,
    base_altitude_m: f32,
    inv_h: f32,
    z0: f32,
    dir_z: f32,
    distance_m: f32,
) -> f32 {
    let d = distance_m.max(0.0);
    if d <= 0.0 || sigma0 <= 0.0 {
        return 0.0;
    }
    let h_a = z0 - base_altitude_m;
    let h_b = h_a + d * dir_z;
    if h_a <= 0.0 && h_b <= 0.0 {
        return sigma0 * d;
    }
    if h_a >= 0.0 && h_b >= 0.0 {
        return height_fog_above_tau(sigma0, inv_h, h_a, h_b, d);
    }
    let abs_a = h_a.abs();
    let abs_b = h_b.abs();
    let denom = abs_a + abs_b;
    let frac = if denom > 1.0e-6 { (abs_a / denom).clamp(0.0, 1.0) } else { 0.5 };
    let l1 = frac * d;
    let l2 = d - l1;
    if h_a < 0.0 {
        sigma0 * l1 + height_fog_above_tau(sigma0, inv_h, 0.0, h_b.max(0.0), l2)
    } else {
        height_fog_above_tau(sigma0, inv_h, h_a.max(0.0), 0.0, l1) + sigma0 * l2
    }
}

/// WGSL source appended to [`crate::world::render_source`].
#[must_use]
pub fn fetch_source() -> &'static str {
    include_str!("aerial.wgsl")
}

/// 176-byte uniform block bound at `@group(2) @binding(0)` of `aerial.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct AerialUniform {
    /// `[1 / width, 1 / height, on (1.0 or 0.0), lut_radiance_scale (π * exposure_scale)]`.
    pub viewport: [f32; 4],
    /// `[min_distance_m, 1 / log2(max_distance_m / min_distance_m), observer_height_m, ground_radius_m]`.
    pub depth: [f32; 4],
    /// `[rayleigh_s.r, rayleigh_s.g, rayleigh_s.b, 1 / H_R]`, `m⁻¹`.
    pub rayleigh: [f32; 4],
    /// `[mie_ext.r, mie_ext.g, mie_ext.b, 1 / H_M]`, `m⁻¹`.
    pub mie_ext: [f32; 4],
    /// `[ozone_a.r, ozone_a.g, ozone_a.b, ozone_centre_m]`, `m⁻¹` and `m`.
    pub ozone: [f32; 4],
    /// `[1 / ozone_half_width_m, fault, 1 / trans_min_d, 1 / log2(trans_max_d / trans_min_d)]`.
    pub extra: [f32; 4],
    /// `[sigma0 (m⁻¹), base_altitude_m (m), inv_scale_height (m⁻¹), max_opacity (0..1)]`.
    pub height_fog0: [f32; 4],
    /// `[eye_world_z (m), sun_inscatter (0..1), anisotropy_g (0..0.85), 0.0]`.
    pub height_fog1: [f32; 4],
    /// `[amb.r, amb.g, amb.b, 0.0]` linear ambient fog in-scatter radiance (unit whites).
    pub height_fog_ambient: [f32; 4],
    /// `[sun.r, sun.g, sun.b, 0.0]` linear directional sun/moon radiance (unit whites).
    pub height_fog_sun: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, 0.0]` unit direction toward directional light.
    pub height_fog_sun_dir: [f32; 4],
}

const _: () = assert!(size_of::<AerialUniform>() == 11 * 16);

impl AerialUniform {
    /// All-zero uniform (`on = 0.0`) bound when `aerial_perspective` is off (every data-look pane
    /// and non-shaded draw style).
    #[must_use]
    pub const fn off() -> Self {
        Self {
            viewport: [0.0; 4],
            depth: [0.0; 4],
            rayleigh: [0.0; 4],
            mie_ext: [0.0; 4],
            ozone: [0.0; 4],
            extra: [0.0; 4],
            height_fog0: [0.0; 4],
            height_fog1: [0.0; 4],
            height_fog_ambient: [0.0; 4],
            height_fog_sun: [0.0; 4],
            height_fog_sun_dir: [0.0; 4],
        }
    }

    /// Lowers `(atm, size, observer_height_m, max_distance_m, lut_radiance_scale, fault)` into the
    /// exact `f32` uniform layout read by `aerial.wgsl`.
    #[must_use]
    pub fn on(
        atm: &Atmosphere,
        size: [u32; 2],
        observer_height_m: f32,
        max_distance_m: f32,
        lut_radiance_scale: f32,
        fault: u32,
    ) -> Self {
        let inv_w = 1.0 / (size[0].max(1) as f32);
        let inv_h = 1.0 / (size[1].max(1) as f32);
        let max_d = max_distance_m.max(1.0);
        let min_d = AERIAL_MIN_DISTANCE_M.min(max_d * 0.5);
        let inv_log2 = 1.0 / (max_d / min_d).log2().max(1.0e-6);
        let trans_max_d = max_d.max(AERIAL_TRANS_MAX_D_FLOOR);
        let trans_inv_log2 = 1.0 / (trans_max_d / AERIAL_TRANS_MIN_D).log2().max(1.0e-6);
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);
        Self {
            viewport: [inv_w, inv_h, 1.0, lut_radiance_scale.max(0.0)],
            depth: [min_d, inv_log2, h0, atm.ground_radius_m as f32],
            rayleigh: [
                atm.rayleigh_scattering_per_m[0] as f32,
                atm.rayleigh_scattering_per_m[1] as f32,
                atm.rayleigh_scattering_per_m[2] as f32,
                (1.0 / atm.rayleigh_scale_height_m) as f32,
            ],
            mie_ext: [
                (atm.mie_scattering_per_m[0] + atm.mie_absorption_per_m[0]) as f32,
                (atm.mie_scattering_per_m[1] + atm.mie_absorption_per_m[1]) as f32,
                (atm.mie_scattering_per_m[2] + atm.mie_absorption_per_m[2]) as f32,
                (1.0 / atm.mie_scale_height_m) as f32,
            ],
            ozone: [
                atm.ozone_absorption_per_m[0] as f32,
                atm.ozone_absorption_per_m[1] as f32,
                atm.ozone_absorption_per_m[2] as f32,
                atm.ozone_centre_height_m as f32,
            ],
            extra: [
                (1.0 / atm.ozone_half_width_m) as f32,
                fault as f32,
                1.0 / AERIAL_TRANS_MIN_D,
                trans_inv_log2,
            ],
            height_fog0: [0.0; 4],
            height_fog1: [0.0; 4],
            height_fog_ambient: [0.0; 4],
            height_fog_sun: [0.0; 4],
            height_fog_sun_dir: [0.0; 4],
        }
    }

    /// Attaches an optional local [`HeightFogParams`] layer (`None` or inactive preserves exact zeroes).
    #[must_use]
    pub fn with_height_fog(mut self, fog: Option<HeightFogParams>) -> Self {
        let Some(f) = fog.filter(HeightFogParams::is_on) else {
            self.height_fog0 = [0.0; 4];
            self.height_fog1 = [0.0; 4];
            self.height_fog_ambient = [0.0; 4];
            self.height_fog_sun = [0.0; 4];
            self.height_fog_sun_dir = [0.0; 4];
            return self;
        };
        self.height_fog0 = [f.sigma0, f.base_altitude_m, f.inv_scale_height, f.max_opacity];
        self.height_fog1 = [f.eye_world_z, f.sun_inscatter, f.anisotropy_g, 0.0];
        self.height_fog_ambient = [f.ambient_rgb[0], f.ambient_rgb[1], f.ambient_rgb[2], 0.0];
        self.height_fog_sun = [f.sun_rgb[0], f.sun_rgb[1], f.sun_rgb[2], 0.0];
        self.height_fog_sun_dir = [f.sun_dir[0], f.sun_dir[1], f.sun_dir[2], 0.0];
        self
    }

    /// Extracts [`HeightFogParams`] from this uniform block (`HeightFogParams::OFF` when inactive).
    #[must_use]
    pub fn height_fog(&self) -> HeightFogParams {
        HeightFogParams {
            sigma0: self.height_fog0[0],
            base_altitude_m: self.height_fog0[1],
            inv_scale_height: self.height_fog0[2],
            max_opacity: self.height_fog0[3],
            eye_world_z: self.height_fog1[0],
            sun_inscatter: self.height_fog1[1],
            anisotropy_g: self.height_fog1[2],
            ambient_rgb: [self.height_fog_ambient[0], self.height_fog_ambient[1], self.height_fog_ambient[2]],
            sun_rgb: [self.height_fog_sun[0], self.height_fog_sun[1], self.height_fog_sun[2]],
            sun_dir: [self.height_fog_sun_dir[0], self.height_fog_sun_dir[1], self.height_fog_sun_dir[2]],
            ortho_z_scales: [0.0; 3],
        }
    }
}

/// Exact `f32` CPU twin of `aerial.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aerial {
    /// Lowered `f32` parameters shared with the shader uniform.
    pub uniform: AerialUniform,
}

impl Aerial {
    /// Builds an active CPU aerial-perspective evaluator matching [`AerialUniform::on`].
    #[must_use]
    pub fn new(atm: &Atmosphere, size: [u32; 2], observer_height_m: f32, lut_radiance_scale: f32) -> Self {
        Self {
            uniform: AerialUniform::on(
                atm,
                size,
                observer_height_m,
                DEFAULT_AERIAL_MAX_DISTANCE_M,
                lut_radiance_scale,
                0,
            ),
        }
    }

    /// Attaches an optional local [`HeightFogParams`] layer.
    #[must_use]
    pub fn with_height_fog(mut self, fog: Option<HeightFogParams>) -> Self {
        self.uniform = self.uniform.with_height_fog(fog);
        self
    }

    /// Per-channel spherical Beer–Lambert transmittance `[T_r, T_g, T_b]` along zenith cosine
    /// `dir_z` over `distance_m` metres (exact `f32` twin of `aerial_transmittance` in
    /// `aerial.wgsl`).
    #[must_use]
    pub fn transmittance(&self, dir_z: f32, distance_m: f32) -> [f32; 3] {
        let d = distance_m.max(0.0);
        if d <= 0.0 {
            return [1.0; 3];
        }
        let dt = d / AERIAL_TRANS_STEPS as f32;
        let ground_r = self.uniform.depth[3];
        let h0 = self.uniform.depth[2].max(0.0);
        let r = ground_r + h0;
        let dg0 = h0 * (2.0 * ground_r + h0);
        let mut tau = [0.0_f32; 3];
        for s in 0..AERIAL_TRANS_STEPS {
            let t = (s as f32 + 0.5) * dt;
            let dg = (dg0 + t * (2.0 * r * dir_z + t)).max(0.0);
            let h = dg / ((ground_r * ground_r + dg).sqrt() + ground_r);
            let dr = (-h * self.uniform.rayleigh[3]).exp();
            let dm = (-h * self.uniform.mie_ext[3]).exp();
            let doz = (1.0 - (h - self.uniform.ozone[3]).abs() * self.uniform.extra[0]).max(0.0);
            for c in 0..3 {
                let ext = self.uniform.rayleigh[c] * dr
                    + self.uniform.mie_ext[c] * dm
                    + self.uniform.ozone[c] * doz;
                tau[c] += ext * dt;
            }
        }
        tau.map(|v| (-v).exp())
    }

    /// Trilinear in-scattered radiance `[L_r, L_g, L_b]` in photometric unit whites at normalised
    /// viewport coordinates `(u, v) ∈ [0, 1]²` and `distance_m` metres (exact `f32` twin of
    /// `aerial_inscatter` in `aerial.wgsl`).
    #[must_use]
    pub fn inscatter(&self, lut: &AerialPerspectiveLut, u: f32, v: f32, distance_m: f32) -> [f32; 3] {
        let d = distance_m.max(0.0);
        if d <= 0.0 {
            return [0.0; 3];
        }
        let raw = lut.sample(u, v, d);
        let scale = self.uniform.viewport[3];
        [raw[0].max(0.0) * scale, raw[1].max(0.0) * scale, raw[2].max(0.0) * scale]
    }

    /// Applies `colour * T_rgb + L_inscatter` in linear unit-white space for a surface fragment at
    /// target-relative `pos` (`metres`), camera target-relative `eye` (`metres`), unit camera
    /// `forward`, `orthographic` projection flag, and pixel centre `(px + 0.5, py + 0.5)` (exact
    /// `f32` twin of `aerial_apply` in `aerial.wgsl`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn apply(
        &self,
        lut: &AerialPerspectiveLut,
        colour: [f32; 3],
        pos: [f32; 3],
        eye: [f32; 3],
        forward: [f32; 3],
        orthographic: bool,
        px: u32,
        py: u32,
    ) -> [f32; 3] {
        if self.uniform.viewport[2] < 0.5 {
            return colour;
        }
        let from_eye = [pos[0] - eye[0], pos[1] - eye[1], pos[2] - eye[2]];
        let raw_dist = if orthographic {
            from_eye[0] * forward[0] + from_eye[1] * forward[1] + from_eye[2] * forward[2]
        } else {
            (from_eye[0] * from_eye[0] + from_eye[1] * from_eye[1] + from_eye[2] * from_eye[2]).sqrt()
        };
        let distance = raw_dist.max(0.0);
        let mut dir = forward;
        if !orthographic && raw_dist > 1.0e-6 {
            dir = [from_eye[0] / raw_dist, from_eye[1] / raw_dist, from_eye[2] / raw_dist];
        }
        let dir_z = dir[2].clamp(-1.0, 1.0);
        let mut u = (px as f32 + 0.5) * self.uniform.viewport[0];
        if self.uniform.extra[1] >= 0.5 {
            u = 1.0 - u;
        }
        let v = (py as f32 + 0.5) * self.uniform.viewport[1];
        let t_rgb = self.transmittance(dir_z, distance);
        let l_in = self.inscatter(lut, u, v, distance);
        let out = std::array::from_fn(|c| colour[c] * t_rgb[c] + l_in[c]);
        let hf = self.uniform.height_fog();
        if !hf.is_on() {
            return out;
        }
        let z0 =
            if orthographic { hf.eye_world_z + (from_eye[2] - distance * dir_z) } else { hf.eye_world_z };
        hf.apply(out, dir, z0, distance)
    }
}

/// CPU `f32` twin of the `128 × 64` `Rgba32Float` `aerial_transmittance` LUT
/// (`atmosphere.wgsl::cs_aerial_transmittance` + `aerial.wgsl::aerial_transmittance`).
#[derive(Clone, Debug, PartialEq)]
pub struct AerialTransmittanceLut {
    /// `128 × 64` `[T_r, T_g, T_b]` texels in row-major `(y * 128 + x)` order.
    pub texels: Vec<[f32; 3]>,
    /// `1.0 / log2(trans_max_d / AERIAL_TRANS_MIN_D)`.
    pub inv_log2_span: f32,
}

impl AerialTransmittanceLut {
    /// Builds the `128 × 64` effective extinction (`tau_rgb / d`, `m⁻¹`) LUT identically to
    /// `cs_aerial_transmittance`.
    #[must_use]
    pub fn build(atm: &Atmosphere, observer_height_m: f32, max_distance_m: f32) -> Self {
        let ap = Aerial::new(atm, [1, 1], observer_height_m, 1.0);
        let max_d = max_distance_m.max(1.0).max(AERIAL_TRANS_MAX_D_FLOOR);
        let log2_span = (max_d / AERIAL_TRANS_MIN_D).log2().max(1.0e-6);
        let half_h = AERIAL_TRANS_HEIGHT / 2;
        let half_max = (half_h - 1) as f32;
        let mut texels = Vec::with_capacity((AERIAL_TRANS_WIDTH * AERIAL_TRANS_HEIGHT) as usize);
        for y in 0..AERIAL_TRANS_HEIGHT {
            let dir_z = if y < half_h {
                let s = 1.0 - (y as f32) / half_max;
                -(s * AERIAL_TRANS_K) / (1.0 + AERIAL_TRANS_K - s)
            } else {
                let s = ((y - half_h) as f32) / half_max;
                (s * AERIAL_TRANS_K) / (1.0 + AERIAL_TRANS_K - s)
            };
            for x in 0..AERIAL_TRANS_WIDTH {
                let u = (x as f32) / ((AERIAL_TRANS_WIDTH - 1) as f32);
                let d = AERIAL_TRANS_MIN_D * (u * log2_span).exp2();
                let t = ap.transmittance(dir_z, d);
                texels.push(t.map(|v| -v.max(1.0e-38).ln() / d));
            }
        }
        Self { texels, inv_log2_span: 1.0 / log2_span }
    }

    /// Evaluates the 4-tap bilinear lookup + `exp(-ext_eff * d)` matching `aerial.wgsl::aerial_transmittance`.
    #[must_use]
    pub fn sample(&self, dir_z: f32, distance_m: f32) -> [f32; 3] {
        let d = distance_m.max(0.0);
        if d <= 0.0 {
            return [1.0; 3];
        }
        let ad = dir_z.abs().min(1.0);
        let s = (ad * (1.0 + AERIAL_TRANS_K)) / (ad + AERIAL_TRANS_K);
        let half_h = AERIAL_TRANS_HEIGHT / 2;
        let half_max = (half_h - 1) as f32;
        let (py, j_base) = if dir_z < 0.0 { ((1.0 - s) * half_max, 0u32) } else { (s * half_max, half_h) };
        let j_off = (py.floor() as u32).min(half_h - 2);
        let j0 = j_base + j_off;
        let fy = (py - (j_off as f32)).clamp(0.0, 1.0);

        let at = |x: u32, y: u32| self.texels[(y * AERIAL_TRANS_WIDTH + x) as usize];
        let d_ratio = d / AERIAL_TRANS_MIN_D;
        let ext_eff: [f32; 3] = if d_ratio <= 1.0 {
            let c0 = at(0, j0);
            let c1 = at(0, j0 + 1);
            std::array::from_fn(|ch| c0[ch] * (1.0 - fy) + c1[ch] * fy)
        } else {
            let max_ix = (AERIAL_TRANS_WIDTH - 1) as f32;
            let px = (d_ratio.log2() * self.inv_log2_span * max_ix).clamp(0.0, max_ix);
            let i0 = (px.floor() as u32).min(AERIAL_TRANS_WIDTH - 2);
            let fx = (px - (i0 as f32)).clamp(0.0, 1.0);

            let c00 = at(i0, j0);
            let c10 = at(i0 + 1, j0);
            let c01 = at(i0, j0 + 1);
            let c11 = at(i0 + 1, j0 + 1);
            std::array::from_fn(|ch| {
                let top = c00[ch] * (1.0 - fx) + c10[ch] * fx;
                let bot = c01[ch] * (1.0 - fx) + c11[ch] * fx;
                top * (1.0 - fy) + bot * fy
            })
        };
        ext_eff.map(|e| (-e * d).exp())
    }
}

/// Bind-group layout of `@group(2)` on [`crate::world::WorldPipelines`]: [`AerialUniform`] at
/// `@binding(0)`, the `32 × 32 × 32` `rgba32float` `AerialPerspectiveLut` (`Float { filterable:
/// false }`) at `@binding(1)`, and the `128 × 64` `rgba32float` `aerial_transmittance_lut`
/// (`Float { filterable: false }`) at `@binding(2)`.
#[must_use]
pub fn fetch_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("aerial perspective"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<AerialUniform>() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

/// Creates a `@group(2)` aerial-perspective bind group over `uniform`, `aerial_lut_view`, and
/// `aerial_transmittance_view`.
#[must_use]
pub fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &TrackedBuffer,
    aerial_lut_view: &wgpu::TextureView,
    aerial_transmittance_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("aerial perspective"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(aerial_lut_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(aerial_transmittance_view),
            },
        ],
    })
}

/// Off bind group (`on = 0`) and its RAII ledgered dummy buffer/textures for data-look and
/// `aerial_perspective == false` draws (plus `WorldGpu::aerial_near_only`'s seam control).
#[derive(Debug)]
pub struct AerialDummy {
    /// `@group(2)` bind group whose `AerialUniform.viewport.z` (`on`) is `0.0`.
    pub bind_group: wgpu::BindGroup,
    _uniform: TrackedBuffer,
    _texture: TrackedTexture,
    _transmittance_texture: TrackedTexture,
}

impl AerialDummy {
    /// Allocates the tiny `176 B` zeroed uniform, `1 × 1 × 1` `rgba32float` placeholder froxel
    /// texture, and `1 × 1` white `(1, 1, 1, 1)` `rgba32float` transmittance fallback texture
    /// once per [`crate::world::WorldPipelines`], keeping every byte tracked in `GpuLedger`.
    #[must_use]
    pub fn new(gpu: &Gpu, layout: &wgpu::BindGroupLayout) -> Self {
        cav_prof::count!(work, "gpu.buffers_created", 1);
        let uniform = tracked::buffer_init(
            gpu,
            K::Globals,
            "aerial perspective off",
            bytemuck::bytes_of(&AerialUniform::off()),
            wgpu::BufferUsages::UNIFORM,
        );
        let texture = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("aerial perspective dummy"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let transmittance_texture = tracked::texture(
            gpu,
            K::Other,
            &wgpu::TextureDescriptor {
                label: Some("aerial transmittance dummy"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        );
        let zero_tau: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: transmittance_texture.raw(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::bytes_of(&zero_tau),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let view = texture.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let trans_view = transmittance_texture.raw().create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = make_bind_group(&gpu.device, layout, &uniform, &view, &trans_view);
        Self {
            bind_group,
            _uniform: uniform,
            _texture: texture,
            _transmittance_texture: transmittance_texture,
        }
    }
}

/// Validates that `wgsl` keeps `AERIAL_SIDE`, `AERIAL_TRANS_W`, and `AERIAL_TRANS_H`
/// synchronised with Rust.
#[cfg(test)]
fn wgsl_constants_agree(wgsl: &str) -> bool {
    use cav_core::atmosphere::AERIAL_SIDE;
    [
        ("AERIAL_LUT_SIDE", AERIAL_SIDE),
        ("AERIAL_TRANS_W", AERIAL_TRANS_WIDTH),
        ("AERIAL_TRANS_H", AERIAL_TRANS_HEIGHT),
    ]
    .iter()
    .all(|(name, want)| {
        wgsl.lines()
            .find(|l| l.starts_with(&format!("const {name}:")))
            .and_then(|l| l.split('=').nth(1))
            .and_then(|v| v.trim().trim_end_matches(';').trim_end_matches('u').parse::<u32>().ok())
            .is_some_and(|got| got == *want)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_core::atmosphere::{AerialCamera, AtmosphereLuts};

    use crate::daylight::{self, Daylight};
    use crate::sky::{DEFAULT_OBSERVER_HEIGHT_M, UNIT_WHITE_PER_SR};

    fn sun_dir(elev_deg: f32, az_deg: f32) -> [f32; 3] {
        let e = elev_deg.to_radians();
        let a = az_deg.to_radians();
        [e.cos() * a.sin(), e.cos() * a.cos(), e.sin()]
    }

    fn validate_wgsl(source: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
    }

    #[test]
    fn aerial_shader_validates_in_world_module_and_holds_constants() {
        assert_eq!(size_of::<AerialUniform>(), 11 * 16);
        let wgsl = fetch_source();
        assert!(wgsl_constants_agree(wgsl));

        let full = crate::world::render_source();
        assert_eq!(validate_wgsl(&full), Ok(()));
        assert_eq!(validate_wgsl(&crate::rig::render_source()), Ok(()));
        assert_eq!(validate_wgsl(crate::emitter_splat::shader_source()), Ok(()));
        assert_eq!(validate_wgsl(crate::clouds::march_shader_source()), Ok(()));
        assert_eq!(validate_wgsl(crate::clouds::reproject_shader_source()), Ok(()));
        assert_eq!(validate_wgsl(crate::clouds::dome_composite_shader_source()), Ok(()));

        // Controls: removing `aerial.wgsl` leaves `aerial_apply` / `aerial_is_on` unresolved;
        // drifting `AERIAL_LUT_SIDE` trips the constant check.
        let without = full.replace(wgsl, "");
        assert!(validate_wgsl(&without).is_err());
        let drifted = wgsl.replace("const AERIAL_LUT_SIDE: u32 = 32u;", "const AERIAL_LUT_SIDE: u32 = 16u;");
        assert_ne!(drifted, wgsl);
        assert!(!wgsl_constants_agree(&drifted));
    }

    /// AP-1: clear-air (`V = 50 km`, `2.8..3.8 %` inside `[2 %, 4 %]`; Hillaire `178.2 km`,
    /// `0.6..1.7 %`) and `2.6 km` / `fog_density = 0.0015` (`45.1 % ± 2 %`) extinction at `400 m`,
    /// smooth `d -> 0` identity and `C^0` continuity across `d = 1 m`, and froxel `mean_t` parity.
    #[test]
    fn ap1_extinction_at_400m_and_continuous_exponential_froxel_fade() {
        let size = [320, 180];
        let h0 = DEFAULT_OBSERVER_HEIGHT_M;
        let sun = Daylight::BEAUTY.sun_direction;

        // (a) Exact identity at d = 0 and C^0 continuity across slice 0 (`d = 1.0 m`).
        let clear50 = Atmosphere::clear_50km();
        let cam = AerialCamera::from_look(
            h0,
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            35.0_f32.to_radians(),
            16.0 / 9.0,
            DEFAULT_AERIAL_MAX_DISTANCE_M,
        );
        let luts50 = AtmosphereLuts::build(&clear50, &cam, sun);
        let ap50 = Aerial::new(&clear50, size, h0, UNIT_WHITE_PER_SR);

        assert_eq!(ap50.transmittance(0.0, 0.0), [1.0, 1.0, 1.0]);
        assert_eq!(ap50.inscatter(&luts50.aerial_perspective, 0.5, 0.5, 0.0), [0.0, 0.0, 0.0]);
        assert_eq!(
            ap50.apply(
                &luts50.aerial_perspective,
                [0.42, 0.31, 0.19],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                false,
                160,
                90,
            ),
            [0.42, 0.31, 0.19]
        );
        let below_1m = ap50.inscatter(&luts50.aerial_perspective, 0.5, 0.5, 1.0 - 1.0e-3);
        let above_1m = ap50.inscatter(&luts50.aerial_perspective, 0.5, 0.5, 1.0 + 1.0e-3);
        for c in 0..3 {
            assert!(
                (above_1m[c] - below_1m[c]).abs() < 1.0e-4,
                "discontinuity across 1 m slice 0 ch {c}: {below_1m:?} vs {above_1m:?}"
            );
        }

        // (b) Default clear air (`V = 50 km`, `fog_density = 0.0`) at 400 m takes 2..4 % of surface
        // colour (`2.77 %, 3.08 %, 3.83 %`, warm extinction B > G > R); Hillaire default (`178.2 km`)
        // takes `0.57 %, 0.87 %, 1.65 %` (`0.5..1.8 %`).
        assert_eq!(clear50.mie_scale_for_fog_density(0.0), 1.0);
        let t50_400 = ap50.transmittance(0.0, 400.0);
        let ext50_400 = t50_400.map(|t| 1.0 - t);
        for (c, &e) in ext50_400.iter().enumerate() {
            assert!(
                (0.02..=0.04).contains(&e),
                "AP-1 clear 50 km ch {c} extinction at 400 m = {:.2} % outside [2 %, 4 %]",
                e * 100.0
            );
        }
        assert!(
            ext50_400[2] > ext50_400[1] && ext50_400[1] > ext50_400[0],
            "warm Rayleigh extinction requires B > G > R, got {ext50_400:?}"
        );

        let hillaire = Atmosphere::hillaire_default();
        let ap_hil = Aerial::new(&hillaire, size, h0, UNIT_WHITE_PER_SR);
        let ext_hil_400 = ap_hil.transmittance(0.0, 400.0).map(|t| 1.0 - t);
        for (c, &e) in ext_hil_400.iter().enumerate() {
            assert!(
                (0.005..=0.018).contains(&e),
                "AP-1 Hillaire 178 km ch {c} extinction at 400 m = {:.2} % outside [0.5 %, 1.8 %]",
                e * 100.0
            );
        }

        // (c) `V = 2.6 km` and artist `fog_density = 0.0015 m^-1` (`Mie x23.21`) both reproduce
        // PR 437's `45.1 %` within `<= 2` percentage points (`[43.1 %, 47.1 %]`).
        let vis_2_6km = Atmosphere::clear_50km().with_visibility_m(2_600.0);
        let ap_2_6km = Aerial::new(&vis_2_6km, size, h0, UNIT_WHITE_PER_SR);
        let ext_vis_400 = ap_2_6km.transmittance(0.0, 400.0).map(|t| 1.0 - t);

        let fog_mult = clear50.mie_scale_for_fog_density(0.0015);
        assert!(fog_mult > 20.0, "fog_density=0.0015 must scale 50 km Mie by ~23.2x, got {fog_mult}");
        let foggy = clear50.with_fog_density(0.0015);
        let ap_foggy = Aerial::new(&foggy, size, h0, UNIT_WHITE_PER_SR);
        let ext_fog_400 = ap_foggy.transmittance(0.0, 400.0).map(|t| 1.0 - t);

        for (label, ext) in [("V = 2.6 km", ext_vis_400), ("fog_density = 0.0015", ext_fog_400)] {
            for (c, &e) in ext.iter().enumerate() {
                assert!(
                    (e - 0.4512).abs() <= 0.02,
                    "AP-1 {label} ch {c} at 400 m = {:.2} %, more than 2 points from 45.12 %",
                    e * 100.0
                );
            }
        }

        // (d) Mean of per-channel `T_rgb` agrees with `AerialPerspectiveLut`'s stored alpha `mean_t`
        // within `<= 1.5e-3` across all 32 exponential slice knots `1 m .. 32 km` along an exact
        // froxel-centre ray `(15.5 / 32, 15.5 / 32)` (avoiding cross-horizon bilinear mixing and
        // inter-slice `log(d)` chord sag).
        let u_tex = 15.5 / 32.0;
        let v_tex = 15.5 / 32.0;
        let dir_z_tex = cam.ray_direction(u_tex, v_tex)[2];
        let mut worst_mean_t_diff = 0.0_f32;
        for iz in 0..32 {
            let d = AerialPerspectiveLut::slice_distance_m(iz, DEFAULT_AERIAL_MAX_DISTANCE_M);
            let t_rgb = ap50.transmittance(dir_z_tex, d);
            let mean_t = (t_rgb[0] + t_rgb[1] + t_rgb[2]) / 3.0;
            let lut_t = luts50.aerial_perspective.sample(u_tex, v_tex, d)[3];
            let diff = (mean_t - lut_t).abs();
            worst_mean_t_diff = worst_mean_t_diff.max(diff);
            assert!(
                diff <= 1.5e-3,
                "slice {iz} (d={d} m): mean(T_rgb)={mean_t} vs froxel alpha={lut_t} (diff={diff:.3e})"
            );
        }
        eprintln!(
            "AP-1 @ 400 m: clear_50km=({:.2}%, {:.2}%, {:.2}%), Hillaire=({:.2}%, {:.2}%, {:.2}%), \
             V=2.6km=({:.2}%, {:.2}%, {:.2}%), fog_0.0015=({:.2}%, {:.2}%, {:.2}%), worst_mean_t_diff={worst_mean_t_diff:.3e}",
            ext50_400[0] * 100.0,
            ext50_400[1] * 100.0,
            ext50_400[2] * 100.0,
            ext_hil_400[0] * 100.0,
            ext_hil_400[1] * 100.0,
            ext_hil_400[2] * 100.0,
            ext_vis_400[0] * 100.0,
            ext_vis_400[1] * 100.0,
            ext_vis_400[2] * 100.0,
            ext_fog_400[0] * 100.0,
            ext_fog_400[1] * 100.0,
            ext_fog_400[2] * 100.0,
        );

        // Paired failing controls for AP-1:
        // Control (i): PR 437's flat blend (`fog_density = 0.0015`) takes 45.12 % in every channel,
        // failing the 2..4 % clear-air gate by > 40 percentage points and showing zero warm shift.
        let pr437 = Daylight { fog_density: 0.0015, ..Daylight::BEAUTY };
        let pr437_frac = pr437.fog(400.0);
        assert!(pr437_frac > 0.44, "PR 437 control must exceed 40 % at 400 m, got {pr437_frac}");
        // Control (ii): `fog_density = 0.0` (clear air) fails the 43..47 % mist gate (`3.08 % < 43 %`).
        assert!(ext50_400[1] < 0.05);
    }

    /// AP-2: directional solar in-scattering (`L_toward > L_perp > L_away` at equal distance and
    /// elevation, `L_toward / L_away > 1.5` in `50 km` clear air and `> 2.0` in `2.6 km` mist),
    /// whereas PR 437's flat blend and zero-scattering controls have zero azimuthal difference.
    #[test]
    fn ap2_inscatter_is_brighter_toward_the_sun_than_away_and_flat_fog_is_isotropic() {
        let size = [320, 180];
        let h0 = DEFAULT_OBSERVER_HEIGHT_M;
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

        // Test both `Daylight::BEAUTY`-elevation daytime sun (`45 deg` sun, `+30 deg` equal view
        // pitch across all azimuths, where direct sunlight penetrates `2.6 km` mist with `T_sun ~ 0.08`
        // and `L_toward / L_away` exceeds `1.5x` in `50 km` clear air and `2.0x` in `2.6 km` mist)
        // and near-horizontal view (`25 deg` sun, `+3 deg` pitch, where `toward > oblique > away`
        // holds in every channel in both media).
        for (sun_elev_deg, pitch_deg, clear_min_ratio, mist_min_ratio) in
            [(45.0_f32, 30.0_f32, 1.5_f32, 2.0_f32), (25.0_f32, 3.0_f32, 1.5_f32, 1.35_f32)]
        {
            let sun = sun_dir(sun_elev_deg, 0.0);
            for (label, atm, min_ratio, mie_dominated) in [
                ("clear 50 km", Atmosphere::clear_50km(), clear_min_ratio, false),
                ("mist 2.6 km", Atmosphere::clear_50km().with_fog_density(0.0015), mist_min_ratio, true),
            ] {
                let ap = Aerial::new(&atm, size, h0, UNIT_WHITE_PER_SR);
                let pitch = pitch_deg.to_radians();
                let make_lut = |az_deg: f32| {
                    let az = az_deg.to_radians();
                    let fwd = [pitch.cos() * az.sin(), pitch.cos() * az.cos(), pitch.sin()];
                    let cam = AerialCamera::from_look(
                        h0,
                        fwd,
                        [0.0, 0.0, 1.0],
                        35.0_f32.to_radians(),
                        16.0 / 9.0,
                        DEFAULT_AERIAL_MAX_DISTANCE_M,
                    );
                    AtmosphereLuts::build(&atm, &cam, sun)
                };
                let lut_toward = make_lut(0.0);
                let lut_oblique = make_lut(45.0);
                let lut_perp = make_lut(90.0);
                let lut_away = make_lut(180.0);

                for d in [400.0_f32, 2_000.0] {
                    let in_toward = ap.inscatter(&lut_toward.aerial_perspective, 0.5, 0.5, d);
                    let in_oblique = ap.inscatter(&lut_oblique.aerial_perspective, 0.5, 0.5, d);
                    let in_perp = ap.inscatter(&lut_perp.aerial_perspective, 0.5, 0.5, d);
                    let in_away = ap.inscatter(&lut_away.aerial_perspective, 0.5, 0.5, d);

                    for c in 0..3 {
                        assert!(
                            in_toward[c] > in_oblique[c]
                                && in_oblique[c] > in_away[c]
                                && in_toward[c] > in_perp[c],
                            "sun={sun_elev_deg} pitch={pitch_deg} {label} @ {d} m ch {c}: expected toward {in_toward:?} > oblique {in_oblique:?} > away {in_away:?} (perp={in_perp:?})"
                        );
                        if mie_dominated {
                            assert!(
                                in_perp[c] > in_away[c],
                                "sun={sun_elev_deg} pitch={pitch_deg} {label} @ {d} m ch {c}: Mie-dominated mist must decrease monotonically 0->90->180, got perp {in_perp:?} <= away {in_away:?}"
                            );
                        }
                    }
                    if !mie_dominated && pitch_deg < 10.0 {
                        // Near the horizon (`theta_away ~ 152 deg` vs `theta_perp ~ 90 deg`),
                        // Rayleigh `(1 + cos^2 theta)` backscatter at 180 deg (`1.78`) exceeds the
                        // 90 deg dark-band minimum (`1.0`).
                        assert!(
                            in_away[2] > in_perp[2],
                            "clear-air Rayleigh backscatter at 180 deg must exceed 90 deg dark-band minimum in blue: away={in_away:?}, perp={in_perp:?}"
                        );
                    }
                    let ratio = luma(in_toward) / luma(in_away).max(1.0e-9);
                    if (d - 400.0).abs() < 1.0 {
                        eprintln!(
                            "AP-2 (sun={sun_elev_deg} deg, pitch={pitch_deg} deg, {label} @ 400 m): toward={in_toward:?}, oblique45={in_oblique:?}, perp90={in_perp:?}, away180={in_away:?}, toward/away={ratio:.2}x"
                        );
                    }
                    assert!(
                        ratio > min_ratio,
                        "sun={sun_elev_deg} pitch={pitch_deg} {label} @ {d} m: solar/anti-solar luma ratio {ratio:.2} <= {min_ratio}"
                    );
                }
            }
        }
        let sun = sun_dir(25.0, 0.0);

        // Control (i): PR 437's flat horizon fog gives identical output looking toward vs away from
        // the sun on a black (`[0, 0, 0]`) distant target (`ratio == 1.0`).
        let pr437 = Daylight { fog_density: 0.0015, ..Daylight::BEAUTY };
        let flat_toward = pr437.finish(true, [0.0; 3], 400.0);
        let flat_away = pr437.finish(true, [0.0; 3], 400.0);
        assert_eq!(flat_toward, flat_away);

        // Control (ii): Zeroing Rayleigh and Mie scattering collapses `inscatter` to `[0, 0, 0]`.
        let mut vacuum = Atmosphere::clear_50km();
        vacuum.rayleigh_scattering_per_m = [0.0; 3];
        vacuum.mie_scattering_per_m = [0.0; 3];
        let vac_cam = AerialCamera::default();
        let vac_luts = AtmosphereLuts::build(&vacuum, &vac_cam, sun);
        let vac_ap = Aerial::new(&vacuum, size, h0, UNIT_WHITE_PER_SR);
        assert_eq!(vac_ap.inscatter(&vac_luts.aerial_perspective, 0.5, 0.5, 400.0), [0.0, 0.0, 0.0]);
    }

    /// Guard check for `gpu_daylight.rs`'s `gpu_the_beauty_look_is_the_cpu_twin` (`DISTANCE = 6.0 m`,
    /// `ALBEDO = [200, 100, 50]`): at 6 m in default `50 km` clear air, every face stays within
    /// `<= 1` sRGB code of `Daylight::BEAUTY.shade`, and the two unlit ambient faces (`East` and
    /// `North`) encode to the exact same `u8` sRGB triplet `[92, 40, 2]`.
    #[test]
    fn beauty_cube_at_6m_preserves_daylight_twin_and_ambient_face_symmetry() {
        let decode = |b: u8| {
            let v = f32::from(b) / 255.0;
            if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        let encode = |lin: f32| {
            let v = lin.clamp(0.0, 1.0);
            let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
            (s * 255.0).round() as u8
        };
        let albedo = [200_u8, 100, 50].map(decode);
        let atm = Atmosphere::clear_50km();
        let sun = Daylight::BEAUTY.sun_direction;
        let size = [320, 180];
        let ap = Aerial::new(&atm, size, DEFAULT_OBSERVER_HEIGHT_M, UNIT_WHITE_PER_SR);

        let faces: [([f32; 3], [f32; 3]); 5] = [
            ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]), // Top: normal +z, view -z
            ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]), // East: normal +x, view -x
            ([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), // West: normal -x, view +x
            ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]), // North: normal +y, view -y
            ([0.0, -1.0, 0.0], [0.0, 1.0, 0.0]), // South: normal -y, view +y
        ];
        let mut encoded = Vec::new();
        for (normal, fwd) in faces {
            let up = if fwd[2].abs() > 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
            let cam = AerialCamera::from_look(
                DEFAULT_OBSERVER_HEIGHT_M,
                fwd,
                up,
                35.0_f32.to_radians(),
                320.0 / 180.0,
                DEFAULT_AERIAL_MAX_DISTANCE_M,
            );
            let luts = AtmosphereLuts::build(&atm, &cam, sun);
            let l = Daylight::BEAUTY.light(normal);
            let lit = std::array::from_fn(|c| albedo[c] * l[c]);
            let eye = [-6.0 * fwd[0], -6.0 * fwd[1], -6.0 * fwd[2]];
            let with_ap = ap.apply(&luts.aerial_perspective, lit, [0.0; 3], eye, fwd, false, 160, 90);
            let got = daylight::tone(with_ap).map(encode);
            let legacy = Daylight::BEAUTY.shade(albedo, normal, 6.0).map(encode);
            for c in 0..3 {
                assert!(got[c].abs_diff(legacy[c]) <= 1, "6 m face {normal:?}: {got:?} vs {legacy:?}");
            }
            encoded.push(got);
        }
        assert_eq!(encoded[1], encoded[3], "East and North ambient faces at 6 m must encode identically");
    }

    #[test]
    fn height_fog_analytical_integral_matches_quadrature_and_stays_finite() {
        let spec = cav_sim::weather::HeightFogSpec {
            visibility_m: 1_200.0,
            base_altitude_m: 15.0,
            height_scale_m: 32.0,
            max_opacity: 0.85,
            sun_inscatter: 0.65,
            anisotropy_g: 0.60,
        };
        let hf = HeightFogParams::from_spec(&spec, Some(&Daylight::BEAUTY), 20.0);
        assert!(hf.is_on());

        // Compare against high-resolution midpoint numerical quadrature in f64 across upward,
        // downward, horizontal (dir_z = 0, ±1e-7), and base-crossing rays.
        let cases: &[(f32, f32, f32, &str)] = &[
            (20.0, 0.25, 400.0, "upward above base"),
            (80.0, -0.35, 160.0, "downward above base"),
            (5.0, -0.20, 300.0, "downward below base"),
            (15.0, 0.0, 800.0, "horizontal on base"),
            (30.0, 1.0e-7, 1_500.0, "near-horizontal +1e-7"),
            (30.0, -1.0e-7, 1_500.0, "near-horizontal -1e-7"),
            (5.0, 0.15, 250.0, "crossing upward across base"),
            (45.0, -0.40, 200.0, "crossing downward across base"),
            (10_000.0, -1.0, 10_000.0, "steep downward from 10 km"),
        ];
        let sigma0 = f64::from(hf.sigma0);
        let base_z = f64::from(hf.base_altitude_m);
        let h_scale = 1.0 / f64::from(hf.inv_scale_height);
        for &(z0, dir_z, dist, label) in cases {
            let got = hf.optical_depth(z0, dir_z, dist);
            let trans = hf.transmittance(z0, dir_z, dist);
            assert!(got.is_finite() && got >= 0.0, "{label}: non-finite optical depth {got}");
            assert!(trans.is_finite() && (0.0..=1.0).contains(&trans), "{label}: bad trans {trans}");

            const N: usize = 16_384;
            let dt = f64::from(dist) / (N as f64);
            let mut quad = 0.0_f64;
            for i in 0..N {
                let t = (i as f64 + 0.5) * dt;
                let z = f64::from(z0) + t * f64::from(dir_z);
                let above = (z - base_z).max(0.0);
                quad += sigma0 * (-above / h_scale).exp() * dt;
            }
            let rel_err = (f64::from(got) - quad).abs() / quad.max(1.0e-9);
            assert!(
                rel_err < 1.0e-4 || (f64::from(got) - quad).abs() < 1.0e-6,
                "{label}: analytical {got} vs quadrature {quad} (rel_err={rel_err:.3e})"
            );
        }

        // High-altitude steep downward ray with tiny scale height must never overflow exp(+large).
        let thin_hf = HeightFogParams::from_spec(
            &cav_sim::weather::HeightFogSpec { height_scale_m: 2.0, ..spec },
            Some(&Daylight::BEAUTY),
            10_000.0,
        );
        let tau_steep = thin_hf.optical_depth(10_000.0, -1.0, 10_000.0);
        let want_steep = thin_hf.sigma0 * (spec.base_altitude_m as f32 + 2.0);
        assert!(tau_steep.is_finite());
        assert!((tau_steep - want_steep).abs() / want_steep < 1.0e-4);
    }

    #[test]
    fn height_fog_zero_density_is_bit_identical_and_sky_horizon_continuous() {
        let size = [320, 180];
        let h0 = DEFAULT_OBSERVER_HEIGHT_M;
        let atm = Atmosphere::clear_50km();
        let sun = Daylight::BEAUTY.sun_direction;
        let cam = AerialCamera::from_look(
            h0,
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            35.0_f32.to_radians(),
            16.0 / 9.0,
            DEFAULT_AERIAL_MAX_DISTANCE_M,
        );
        let luts = AtmosphereLuts::build(&atm, &cam, sun);
        let base_ap = Aerial::new(&atm, size, h0, UNIT_WHITE_PER_SR);
        let off_ap = base_ap.with_height_fog(Some(HeightFogParams::OFF));
        let zero_op_ap = base_ap.with_height_fog(Some(HeightFogParams::from_spec(
            &cav_sim::weather::HeightFogSpec { max_opacity: 0.0, ..Default::default() },
            Some(&Daylight::BEAUTY),
            18.0,
        )));
        for ap in [off_ap, zero_op_ap] {
            let a = base_ap.apply(
                &luts.aerial_perspective,
                [0.42, 0.31, 0.19],
                [50.0, 320.0, 12.0],
                [0.0, 0.0, 18.0],
                [0.0, 1.0, 0.0],
                false,
                160,
                90,
            );
            let b = ap.apply(
                &luts.aerial_perspective,
                [0.42, 0.31, 0.19],
                [50.0, 320.0, 12.0],
                [0.0, 0.0, 18.0],
                [0.0, 1.0, 0.0],
                false,
                160,
                90,
            );
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }

        // Sky-horizon continuity: finite d = 50_000 m matches d -> inf analytical integral for
        // shallow positive elevation angles.
        let spec = cav_sim::weather::HeightFogSpec {
            visibility_m: 1_800.0,
            base_altitude_m: 10.0,
            height_scale_m: 28.0,
            max_opacity: 0.65,
            sun_inscatter: 0.7,
            anisotropy_g: 0.6,
        };
        let hf = HeightFogParams::from_spec(&spec, Some(&Daylight::BEAUTY), 10.0);
        for elev_deg in [1.0_f32, 2.0, 5.0] {
            let dir_z = elev_deg.to_radians().sin();
            let dir = [0.0, (1.0 - dir_z * dir_z).sqrt(), dir_z];
            let sky_col = hf.apply_sky(dir, [0.3, 0.4, 0.5]);
            let far_col = hf.apply([0.3, 0.4, 0.5], dir, 10.0, 50_000.0);
            assert_eq!(sky_col.map(f32::to_bits), far_col.map(f32::to_bits));

            // Analytical d -> inf tau = sigma0 * (H / dir_z) when z0 == base_altitude_m.
            let tau_inf = hf.sigma0 / (hf.inv_scale_height * dir_z);
            let t_inf = (-tau_inf).exp().max(1.0 - hf.max_opacity);
            let t_50k = hf.transmittance(10.0, dir_z, 50_000.0);
            assert!((t_inf - t_50k).abs() < 1.0e-5, "elev {elev_deg} deg: t_inf={t_inf} vs t_50k={t_50k}");
        }
    }

    #[test]
    fn height_fog_disabled_when_daylight_or_aerial_perspective_off() {
        let weather = cav_sim::weather::WeatherSpec {
            height_fog: Some(cav_sim::weather::HeightFogSpec::default()),
            ..cav_sim::weather::WeatherSpec::clear()
        };
        assert!(!HeightFogParams::from_spec(&weather.height_fog.unwrap(), None, 10.0).is_on());
        assert_eq!(
            HeightFogParams::for_look(Some(&weather), false, true, true, &Daylight::BEAUTY, 10.0),
            None
        );
        assert_eq!(
            HeightFogParams::for_look(Some(&weather), true, false, true, &Daylight::BEAUTY, 10.0),
            None
        );
        assert_eq!(
            HeightFogParams::for_look(Some(&weather), true, true, false, &Daylight::BEAUTY, 10.0),
            None
        );
        assert!(
            HeightFogParams::for_look(Some(&weather), true, true, true, &Daylight::BEAUTY, 10.0).is_some()
        );
    }

    #[test]
    fn aerial_transmittance_lut_matches_spherical_march_within_1e4() {
        let size = [320, 180];
        for (label, atm, bound) in [
            ("clear_50km", Atmosphere::clear_50km(), 1.0e-4_f32),
            ("hillaire_default", Atmosphere::hillaire_default(), 1.0e-4_f32),
            ("mist_0.0015", Atmosphere::clear_50km().with_fog_density(0.0015), 5.0e-4_f32),
        ] {
            for h0 in [1.75_f32, 120.0, 2500.0] {
                let ap = Aerial::new(&atm, size, h0, UNIT_WHITE_PER_SR);
                let lut = AerialTransmittanceLut::build(&atm, h0, DEFAULT_AERIAL_MAX_DISTANCE_M);
                assert_eq!(lut.texels.len(), (AERIAL_TRANS_WIDTH * AERIAL_TRANS_HEIGHT) as usize);

                let mut worst = 0.0_f32;
                for &dir_z in &[-0.95_f32, -0.25, -0.02, -1e-4, 0.0, 1e-4, 0.02, 0.25, 0.95] {
                    for &d in &[0.0_f32, 0.5, 10.0, 32.0, 100.0, 400.0, 1600.0] {
                        let ref_t = ap.transmittance(dir_z, d);
                        let lut_t = lut.sample(dir_z, d);
                        for ch in 0..3 {
                            let err = (lut_t[ch] - ref_t[ch]).abs();
                            worst = worst.max(err);
                            assert!(
                                err < bound,
                                "{label} h0={h0} dir_z={dir_z} d={d} ch={ch}: lut={:?} ref={:?} err={err:.3e}",
                                lut_t,
                                ref_t
                            );
                        }
                    }
                }
                assert!(worst < bound, "{label} h0={h0} worst error {worst} >= {bound}");
            }
        }

        // Heavy-fog short-distance regression check (gpu_ap5: fog_density = 0.15, d = 2..64 m):
        let heavy_atm = Atmosphere::clear_50km().with_fog_density(0.15);
        for h0 in [1.75_f32, 18.0] {
            let ap_heavy = Aerial::new(&heavy_atm, size, h0, UNIT_WHITE_PER_SR);
            let lut_heavy = AerialTransmittanceLut::build(&heavy_atm, h0, DEFAULT_AERIAL_MAX_DISTANCE_M);
            for &dir_z in &[-0.95_f32, -0.25, 0.0, 0.25, 0.95] {
                for &d in &[2.0_f32, 8.0, 16.0, 64.0] {
                    let ref_t = ap_heavy.transmittance(dir_z, d);
                    let lut_t = lut_heavy.sample(dir_z, d);
                    for ch in 0..3 {
                        let err = (lut_t[ch] - ref_t[ch]).abs();
                        assert!(
                            err <= 1.0e-4,
                            "fog_density=0.15 h0={h0} dir_z={dir_z} d={d} ch={ch}: lut={lut_t:?} ref={ref_t:?} err={err:.3e}"
                        );
                    }
                }
            }
        }

        // AP-1 400 m horizon check via the precomputed 128x64 LUT.
        let lut50 = AerialTransmittanceLut::build(
            &Atmosphere::clear_50km(),
            DEFAULT_OBSERVER_HEIGHT_M,
            DEFAULT_AERIAL_MAX_DISTANCE_M,
        );
        let t50 = lut50.sample(0.0, 400.0);
        for (c, &e) in t50.map(|t| 1.0 - t).iter().enumerate() {
            assert!((0.02..=0.04).contains(&e), "AP-1 LUT clear 50km ch {c} at 400m = {e}");
        }

        // Verify aerial_transmittance in aerial.wgsl + clouds_dome_composite.wgsl has <= 1 exp, 0 sqrt, 0 loops.
        let aerial_wgsl = fetch_source();
        let fn_start = aerial_wgsl.find("fn aerial_transmittance(").expect("aerial_transmittance");
        let fn_end = aerial_wgsl[fn_start..].find("fn aerial_bilerp_slice(").expect("next fn");
        let fn_body = &aerial_wgsl[fn_start..fn_start + fn_end];
        assert!(
            fn_body.matches("exp(").count() <= 1 && !fn_body.contains("sqrt(") && !fn_body.contains("for ("),
            "aerial_transmittance must have <= 1 exp, 0 sqrt, 0 loops"
        );
        let dome_wgsl = include_str!("clouds_dome_composite.wgsl");
        assert!(!dome_wgsl.contains("dc_fast_aerial_transmittance"));
        assert!(!dome_wgsl.contains("exp(") && !dome_wgsl.contains("log("));

        // Verify inverseSqrt rewrite `(inv_b * inv_b * inv_b)` matches `1 / (base * sqrt(base))`.
        for g in [0.0_f32, 0.35, 0.76, 0.85] {
            for mu in [-1.0_f32, -0.5, 0.0, 0.7, 1.0] {
                let base = (1.0 + g * g - 2.0 * g * mu).max(1.0e-5);
                let ref_inv_pow = 1.0 / (base * base.sqrt());
                let inv_b = 1.0 / base.sqrt();
                let fast_inv_pow = inv_b * inv_b * inv_b;
                assert!((fast_inv_pow - ref_inv_pow).abs() <= 1.0e-4 * ref_inv_pow.max(1.0));
            }
        }
    }
}
