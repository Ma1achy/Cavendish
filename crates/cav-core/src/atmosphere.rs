//! Physically based spherical lookup-table atmosphere (TASK-S21-28,
//! `docs/research/atmosphere.md` §1.2–1.4, §4, §9, §10): the participating medium of
//! Hillaire (2020) and Bruneton & Neyret (2008), its Koschmieder visibility conversion,
//! the four `f32` lookup tables (CPU twin of `cav-render`'s WGSL compute passes), and
//! the `f64` order-by-order and white-furnace validation references ([`reference`]).
//!
//! ## Model and units
//! - **Frame and lengths.** Metres in SI. At a local observer on the sphere of radius
//!   `ground_radius_m`, `x` is east, `y` is north and `z` is up (`docs/ARCHITECTURE.md`).
//!   Altitudes `h = r − ground_radius_m` lie in `[0, top_radius_m − ground_radius_m]`.
//! - **Spectral channels.** The three RGB channels evaluate monochromatic radiative transfer at
//!   **`(680, 550, 440)` nm** (Hillaire 2020 Table 1).
//! - **Radiometric unit of the LUTs.** Transmittance is dimensionless in `[0, 1]`. The
//!   multiple-scattering table `Ψ_ms`, the sky-view table and the aerial-perspective in-scatter
//!   channels hold radiance **per unit extraterrestrial solar irradiance**, `L(λ) / E_sun(λ)` in
//!   `sr⁻¹`. Multiplying by `π` converts to the beauty look's *unit-whites* (`1.0 = E_sun / π`,
//!   `docs/research/emissive-light.md` §2); multiplying by [`ASTM_SOLAR_IRRADIANCE_MW_PER_M2_NM`]
//!   converts to spectral radiance in `mW / (m² sr nm)` for comparison against Hosek–Wilkie (2012)
//!   and Bruneton (2017) Table 3.
//! - **Cancellation-free `f32` shell geometry.** Naive `r² − R_g²` and `√(R_g² + …) − R_g` lose
//!   14 mantissa bits in `f32` near the ground (`R_g = 6.36×10⁶ m`). Both the CPU `f32` twin and
//!   the WGSL shaders evaluate rationalised altitude-offset forms (`h (2 R_g + h)`), keeping full
//!   `f32` precision from millimetre altitudes to `100 km`.

pub mod reference;

use std::fmt;

/// Default planet surface radius, metres (Hillaire 2020 Table 1: `6 360 km`).
pub const GROUND_RADIUS_M: f64 = 6_360_000.0;
/// Default top-of-atmosphere radius, metres (Hillaire 2020 Table 1: `6 460 km`, `100 km` thick).
pub const TOP_RADIUS_M: f64 = 6_460_000.0;

/// Sea-level Rayleigh scattering coefficients `(R, G, B)` at `(680, 550, 440)` nm, `m⁻¹`
/// (Hillaire 2020 Table 1; Rayleigh absorbs nothing).
pub const RAYLEIGH_SCATTERING_PER_M: [f64; 3] = [5.802e-6, 13.558e-6, 33.1e-6];
/// Exponential scale height of Rayleigh molecular density, metres (`8 km`).
pub const RAYLEIGH_SCALE_HEIGHT_M: f64 = 8_000.0;

/// Sea-level Mie aerosol scattering coefficient in Hillaire 2020 Table 1, `m⁻¹` (grey across RGB).
pub const HILLAIRE_MIE_SCATTERING_PER_M: f64 = 3.996e-6;
/// Sea-level Mie aerosol absorption coefficient in Hillaire 2020 Table 1, `m⁻¹` (grey across RGB).
pub const HILLAIRE_MIE_ABSORPTION_PER_M: f64 = 4.40e-6;
/// Sea-level Mie single-scattering albedo `σ_s / (σ_s + σ_a)` of Hillaire 2020 Table 1.
pub const HILLAIRE_MIE_SINGLE_SCATTER_ALBEDO: f64 =
    HILLAIRE_MIE_SCATTERING_PER_M / (HILLAIRE_MIE_SCATTERING_PER_M + HILLAIRE_MIE_ABSORPTION_PER_M);
/// Exponential scale height of Mie aerosols, metres (`1.2 km`).
pub const MIE_SCALE_HEIGHT_M: f64 = 1_200.0;
/// Default Cornette–Shanks asymmetry parameter `g` for Mie forward scattering (Hillaire 2020).
pub const MIE_ANISOTROPY_G: f64 = 0.8;

/// Peak ozone absorption coefficients `(R, G, B)` at `(680, 550, 440)` nm and `25 km` altitude,
/// `m⁻¹` (Hillaire 2020 Table 1; ozone scatters nothing).
pub const OZONE_ABSORPTION_PER_M: [f64; 3] = [0.650e-6, 1.881e-6, 0.085e-6];
/// Altitude of peak ozone tent density, metres (`25 km`).
pub const OZONE_CENTRE_HEIGHT_M: f64 = 25_000.0;
/// Half-width of the ozone tent profile `max(0, 1 − |h − centre| / half_width)`, metres (`15 km`).
pub const OZONE_HALF_WIDTH_M: f64 = 15_000.0;

/// Default Lambertian ground albedo `(R, G, B)` (`docs/research/atmosphere.md` §1.4, Hillaire 2020).
pub const DEFAULT_GROUND_ALBEDO: [f64; 3] = [0.3, 0.3, 0.3];

/// Koschmieder's logarithmic contrast constant `−ln(0.02) ≈ 3.912` for meteorological visibility
/// `V = 3.912 / σ_ext(550 nm)` (`docs/research/atmosphere.md` §1.2–1.3).
pub const KOSCHMIEDER_CONSTANT: f64 = 3.912;

/// Sea-level meteorological visibility of Hillaire 2020 Table 1 (`≈ 178.19 km`), metres.
pub const HILLAIRE_VISIBILITY_M: f64 = KOSCHMIEDER_CONSTANT
    / (RAYLEIGH_SCATTERING_PER_M[1] + HILLAIRE_MIE_SCATTERING_PER_M + HILLAIRE_MIE_ABSORPTION_PER_M);

/// Recommended temperate clear-air visibility (`50 km`, Mie scale `×7.70`), metres
/// (`docs/research/atmosphere.md` §1.3).
pub const CLEAR_50KM_VISIBILITY_M: f64 = 50_000.0;

/// Extraterrestrial solar spectral irradiance `(R, G, B)` at `(680, 550, 440)` nm in
/// `mW / (m² nm)` (ASTM E-490 / Wehrli 1985), converting `L / E_sun` (`sr⁻¹`) into physical
/// spectral radiance `mW / (m² sr nm)` for daytime sky validation (`Bruneton 2017` Table 3).
pub const ASTM_SOLAR_IRRADIANCE_MW_PER_M2_NM: [f64; 3] = [1492.0, 1877.0, 2022.0];

/// Width of the transmittance LUT (`x_mu` axis), texels.
pub const TRANSMITTANCE_WIDTH: u32 = 256;
/// Height of the transmittance LUT (`x_r` altitude axis), texels.
pub const TRANSMITTANCE_HEIGHT: u32 = 64;
/// Midpoint integration steps per ray in the transmittance LUT.
pub const TRANSMITTANCE_STEPS: u32 = 256;

/// Width and height of the multiple-scattering LUT (`32 × 32`: `x_s` by `x_h`), texels.
pub const MULTI_SCATTER_SIDE: u32 = 32;
/// Directions integrated over the sphere per texel of the multiple-scattering LUT (`8 × 8`).
pub const MULTI_SCATTER_DIRS: u32 = 64;
/// Ray-march steps per direction in the multiple-scattering LUT (Hillaire 2020 §5.3).
pub const MULTI_SCATTER_STEPS: u32 = 20;
/// Multiple-scattering LUT minimum solar zenith cosine `μ_s` (`-0.45`, `≈ -26.74°` solar
/// elevation, extending past the `-20.5°` top-of-atmosphere geometric terminator so `Ψ_ms` reaches
/// exact `0` naturally by `-25°` without an artificial `-11.5°..-18°` ramp).
pub const MULTI_SCATTER_MU_S_MIN: f32 = -0.45;
/// Span of the multiple-scattering LUT solar zenith cosine axis `μ_s ∈ [-0.45, 1.0]`.
pub const MULTI_SCATTER_MU_S_SPAN: f32 = 1.45;
/// Half-width of the Sun's angular disc in radians (`SUN_ANGULAR_RADIUS_RAD`, `≈ 0.266°`),
/// giving the smooth twilight penumbra at the Earth's shadow terminator inside the scattering LUTs.
pub const SUN_PENUMBRA_HALF_WIDTH_RAD: f32 = 0.004_650_47;

/// Width of the sky-view LUT (azimuth `0..2π`), texels.
pub const SKY_VIEW_WIDTH: u32 = 200;
/// Height of the sky-view LUT (non-linear horizon-centred latitude), texels.
pub const SKY_VIEW_HEIGHT: u32 = 100;
/// Ray-march steps per pixel in the sky-view LUT.
pub const SKY_VIEW_STEPS: u32 = 32;

/// Width, height and depth of the aerial-perspective 3-D froxel LUT (`32 × 32 × 32`), texels.
pub const AERIAL_SIDE: u32 = 32;
/// Integration sub-steps marched across each depth slice of the aerial-perspective LUT.
pub const AERIAL_SUBSTEPS_PER_SLICE: u32 = 2;
/// Near depth of the first aerial-perspective froxel slice (`z = 0`), metres
/// (`docs/research/atmosphere.md` §4.5: exponentially spaced slices from `1 m` to the far plane;
/// distances in `[0, 1 m]` interpolate smoothly from `[0, 0, 0, 1]` at the camera).
pub const AERIAL_MIN_DISTANCE_M: f32 = 1.0;
/// Default far depth of the 32nd aerial-perspective slice, metres (Hillaire 2020 §5.4: `32 km`).
pub const DEFAULT_AERIAL_MAX_DISTANCE_M: f32 = 32_000.0;

/// Reason an [`Atmosphere`] or [`AerialCamera`] was refused as unphysical or non-finite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtmosphereError(pub String);

impl fmt::Display for AtmosphereError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AtmosphereError {}

/// Optical parameters of a spherical planetary atmosphere (Rayleigh molecules, Mie aerosols and an
/// ozone tent layer over a Lambertian ground), in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atmosphere {
    /// Planet surface radius `R_g`, metres (`> 0`).
    pub ground_radius_m: f64,
    /// Top-of-atmosphere radius `R_t`, metres (`> ground_radius_m`).
    pub top_radius_m: f64,
    /// Sea-level Rayleigh scattering coefficients `(R, G, B)` at `(680, 550, 440)` nm, `m⁻¹`.
    pub rayleigh_scattering_per_m: [f64; 3],
    /// Exponential scale height of Rayleigh molecules, metres (`> 0`).
    pub rayleigh_scale_height_m: f64,
    /// Sea-level Mie scattering coefficients `(R, G, B)`, `m⁻¹`.
    pub mie_scattering_per_m: [f64; 3],
    /// Sea-level Mie absorption coefficients `(R, G, B)`, `m⁻¹`.
    pub mie_absorption_per_m: [f64; 3],
    /// Exponential scale height of Mie aerosols, metres (`> 0`).
    pub mie_scale_height_m: f64,
    /// Cornette–Shanks Mie phase asymmetry parameter `g` in `(-1, 1)`.
    pub mie_anisotropy_g: f64,
    /// Peak ozone absorption coefficients `(R, G, B)` at `ozone_centre_height_m`, `m⁻¹`.
    pub ozone_absorption_per_m: [f64; 3],
    /// Altitude of peak ozone density, metres (`>= 0`).
    pub ozone_centre_height_m: f64,
    /// Half-width of the triangular ozone density tent, metres (`> 0`).
    pub ozone_half_width_m: f64,
    /// Lambertian ground albedo `(R, G, B)`, each in `[0, 1]`.
    pub ground_albedo: [f64; 3],
    /// Whether `f_ms` includes the `air -> ground -> air` upward re-scatter term `α · s_up_ground`
    /// required for exact white-furnace conservation (`true` by default; `false` reproduces
    /// Hillaire 2020 Eq. 8's dark-ground `f_ms` as a test control).
    pub include_ground_in_fms: bool,
}

impl Default for Atmosphere {
    fn default() -> Self {
        Self::hillaire_default()
    }
}

impl Atmosphere {
    /// Hillaire 2020 Table 1 clear-air medium (`V ≈ 178.19 km`, ground albedo `0.3`).
    #[must_use]
    pub const fn hillaire_default() -> Self {
        Self {
            ground_radius_m: GROUND_RADIUS_M,
            top_radius_m: TOP_RADIUS_M,
            rayleigh_scattering_per_m: RAYLEIGH_SCATTERING_PER_M,
            rayleigh_scale_height_m: RAYLEIGH_SCALE_HEIGHT_M,
            mie_scattering_per_m: [HILLAIRE_MIE_SCATTERING_PER_M; 3],
            mie_absorption_per_m: [HILLAIRE_MIE_ABSORPTION_PER_M; 3],
            mie_scale_height_m: MIE_SCALE_HEIGHT_M,
            mie_anisotropy_g: MIE_ANISOTROPY_G,
            ozone_absorption_per_m: OZONE_ABSORPTION_PER_M,
            ozone_centre_height_m: OZONE_CENTRE_HEIGHT_M,
            ozone_half_width_m: OZONE_HALF_WIDTH_M,
            ground_albedo: DEFAULT_GROUND_ALBEDO,
            include_ground_in_fms: true,
        }
    }

    /// Temperate clear-air medium with `50 km` meteorological visibility (`docs/research/atmosphere.md` §1.3).
    #[must_use]
    pub fn clear_50km() -> Self {
        Self::hillaire_default().with_visibility_m(CLEAR_50KM_VISIBILITY_M)
    }

    /// Returns a copy whose grey Mie scattering and absorption are derived from a meteorological
    /// visibility `visibility_m` (metres) at `550 nm` via Koschmieder's relation
    /// `σ_M,e = max(0, 3.912 / V − σ_R,550)` while preserving `mie_single_scatter_albedo`
    /// (defaulting to [`HILLAIRE_MIE_SINGLE_SCATTER_ALBEDO`] when current Mie extinction is zero).
    #[must_use]
    pub fn with_visibility_m(mut self, visibility_m: f64) -> Self {
        let cur_s = self.mie_scattering_per_m[1];
        let cur_e = cur_s + self.mie_absorption_per_m[1];
        let ssa = if cur_e > 0.0 { cur_s / cur_e } else { HILLAIRE_MIE_SINGLE_SCATTER_ALBEDO };
        let (mie_s, mie_a) = mie_from_visibility_m(visibility_m, self.rayleigh_scattering_per_m[1], ssa);
        self.mie_scattering_per_m = [mie_s; 3];
        self.mie_absorption_per_m = [mie_a; 3];
        self
    }

    /// Artist Mie-scale multiplier `sqrt(1 + (fog_density_per_m / σ_M,e)²)` corresponding to an
    /// artist aerosol extinction `fog_density_per_m` (`m⁻¹`, `Daylight::fog_density` in
    /// `TASK-S21-29`, `docs/research/atmosphere.md` §4.5): quadrature combination keeps `0.0` at
    /// `1.0×` (clear air), grows smoothly for every `fog_density_per_m > 0`, and avoids
    /// double-counting the `50 km` background Mie aerosol when reproducing Koschmieder mist
    /// (`fog_density = 0.0015 m⁻¹` -> `V ≈ 2.6 km`, `45 %` extinction at `400 m`). Returns `1.0`
    /// when `fog_density_per_m` is zero, negative or non-finite.
    #[must_use]
    pub fn mie_scale_for_fog_density(&self, fog_density_per_m: f64) -> f64 {
        if !(fog_density_per_m.is_finite() && fog_density_per_m > 0.0) {
            return 1.0;
        }
        let base_e = self.mie_scattering_per_m[1] + self.mie_absorption_per_m[1];
        if base_e > 0.0 { 1.0_f64.hypot(fog_density_per_m / base_e) } else { 1.0 }
    }

    /// Returns a copy whose Mie aerosol scale is multiplied by [`Self::mie_scale_for_fog_density`]
    /// (`1.0` when `fog_density_per_m <= 0.0`, preserving `mie_single_scatter_albedo`, or
    /// introducing [`HILLAIRE_MIE_SINGLE_SCATTER_ALBEDO`] aerosols when base Mie extinction is `0`).
    #[must_use]
    pub fn with_fog_density(mut self, fog_density_per_m: f64) -> Self {
        if !(fog_density_per_m.is_finite() && fog_density_per_m > 0.0) {
            return self;
        }
        let base_e = self.mie_scattering_per_m[1] + self.mie_absorption_per_m[1];
        if base_e > 0.0 {
            let mult = 1.0_f64.hypot(fog_density_per_m / base_e);
            self.mie_scattering_per_m = self.mie_scattering_per_m.map(|v| v * mult);
            self.mie_absorption_per_m = self.mie_absorption_per_m.map(|v| v * mult);
        } else {
            let ssa = HILLAIRE_MIE_SINGLE_SCATTER_ALBEDO;
            self.mie_scattering_per_m = [fog_density_per_m * ssa; 3];
            self.mie_absorption_per_m = [fog_density_per_m * (1.0 - ssa); 3];
        }
        self
    }

    /// Thickness of the atmosphere `top_radius_m − ground_radius_m`, metres.
    #[must_use]
    pub fn thickness_m(&self) -> f64 {
        self.top_radius_m - self.ground_radius_m
    }

    /// Sea-level Koschmieder meteorological visibility `3.912 / σ_ext,550(h = 0)`, metres
    /// (`f64::INFINITY` when every `550 nm` extinction term at `h = 0` is zero).
    #[must_use]
    pub fn sea_level_visibility_m(&self) -> f64 {
        let ext550 = self.extinction_at_m(0.0)[1];
        if ext550 > 0.0 { KOSCHMIEDER_CONSTANT / ext550 } else { f64::INFINITY }
    }

    /// Linke turbidity factor `1 + τ_Mie,ext(550 nm) / τ_Rayleigh(550 nm)` from the vertical
    /// exponential scale-height optical depths (`1.0` when Rayleigh or Mie is zero).
    #[must_use]
    pub fn linke_turbidity_550(&self) -> f64 {
        let tau_r = self.rayleigh_scattering_per_m[1] * self.rayleigh_scale_height_m;
        let tau_m = (self.mie_scattering_per_m[1] + self.mie_absorption_per_m[1]) * self.mie_scale_height_m;
        if tau_r > 0.0 { 1.0 + tau_m / tau_r } else { 1.0 }
    }

    /// Dimensionless density profiles `(d_rayleigh, d_mie, d_ozone)` at altitude `height_m` above
    /// the ground.
    #[must_use]
    pub fn densities_at_m(&self, height_m: f64) -> (f64, f64, f64) {
        let h = height_m.max(0.0);
        let dr = (-h / self.rayleigh_scale_height_m).exp();
        let dm = (-h / self.mie_scale_height_m).exp();
        let dozone = (1.0 - ((h - self.ozone_centre_height_m).abs() / self.ozone_half_width_m)).max(0.0);
        (dr, dm, dozone)
    }

    /// Total extinction coefficient `σ_ext(h)` `(R, G, B)` in `m⁻¹` at altitude `height_m`.
    #[must_use]
    pub fn extinction_at_m(&self, height_m: f64) -> [f64; 3] {
        let (dr, dm, doz) = self.densities_at_m(height_m);
        std::array::from_fn(|c| {
            dr * self.rayleigh_scattering_per_m[c]
                + dm * (self.mie_scattering_per_m[c] + self.mie_absorption_per_m[c])
                + doz * self.ozone_absorption_per_m[c]
        })
    }

    /// Rayleigh and Mie scattering coefficients `(σ_s,R(h), σ_s,M(h))` in `m⁻¹` at `height_m`.
    #[must_use]
    pub fn scattering_at_m(&self, height_m: f64) -> ([f64; 3], [f64; 3]) {
        let (dr, dm, _) = self.densities_at_m(height_m);
        (
            std::array::from_fn(|c| dr * self.rayleigh_scattering_per_m[c]),
            std::array::from_fn(|c| dm * self.mie_scattering_per_m[c]),
        )
    }

    /// Cosine-weighted upward-hemisphere scattering probability `s_up` at the planet's surface:
    /// the probability per channel that a photon leaving the Lambertian ground scatters in the
    /// atmosphere rather than escaping to space (`[0; 3]` when `include_ground_in_fms` is `false`).
    #[must_use]
    pub fn ground_up_scatter_prob(&self) -> [f32; 3] {
        if !self.include_ground_in_fms {
            return [0.0; 3];
        }
        const N_MU: usize = 32;
        const N_STEP: usize = 32;
        let mut sum = [0.0_f64; 3];
        for i in 0..N_MU {
            let mu = (i as f64 + 0.5) / N_MU as f64;
            let weight = 2.0 * mu / N_MU as f64; // int_0^1 2 mu dmu = 1
            let length = ray_top_distance_f64(self.ground_radius_m, self.top_radius_m, 1.0, mu);
            let mut t_prefix = [1.0_f64; 3];
            let mut ray_scatter = [0.0_f64; 3];
            for k in 0..N_STEP {
                let u0 = k as f64 / N_STEP as f64;
                let u1 = (k + 1) as f64 / N_STEP as f64;
                let t0 = length * u0 * u0;
                let t1 = length * u1 * u1;
                let dt = t1 - t0;
                let t = 0.5 * (t0 + t1);
                let h = altitude_along_ray_f64(self.ground_radius_m, 1.0, mu, t);
                let ext = self.extinction_at_m(h);
                let (sr, sm) = self.scattering_at_m(h);
                for c in 0..3 {
                    let tr = (-ext[c] * dt).exp();
                    let sint = if ext[c] > 1.0e-12 { (1.0 - tr) / ext[c] } else { dt };
                    ray_scatter[c] += t_prefix[c] * (sr[c] + sm[c]) * sint;
                    t_prefix[c] *= tr;
                }
            }
            for c in 0..3 {
                sum[c] += weight * ray_scatter[c];
            }
        }
        sum.map(|v| v.clamp(0.0, 1.0) as f32)
    }

    /// Checks physical and numerical validity of every medium parameter.
    ///
    /// # Errors
    /// Returns [`AtmosphereError`] naming the offending field when any number is non-finite,
    /// radii or scale heights are non-positive, `top_radius_m <= ground_radius_m`, any scattering
    /// or absorption coefficient is negative, `|mie_anisotropy_g| >= 1`, or any `ground_albedo`
    /// channel lies outside `[0, 1]`.
    pub fn validate(&self) -> Result<(), AtmosphereError> {
        if !(self.ground_radius_m.is_finite()
            && self.ground_radius_m >= 1.0e3
            && self.ground_radius_m <= 1.0e9)
        {
            return Err(AtmosphereError(format!(
                "ground_radius_m ({}) must be finite and in [1e3, 1e9] m",
                self.ground_radius_m
            )));
        }
        if !(self.top_radius_m.is_finite()
            && self.top_radius_m > self.ground_radius_m
            && self.top_radius_m - self.ground_radius_m <= 1.0e7)
        {
            return Err(AtmosphereError(format!(
                "top_radius_m ({}) must exceed ground_radius_m ({}) by at most 1e7 m",
                self.top_radius_m, self.ground_radius_m
            )));
        }
        for (name, h) in [
            ("rayleigh_scale_height_m", self.rayleigh_scale_height_m),
            ("mie_scale_height_m", self.mie_scale_height_m),
            ("ozone_half_width_m", self.ozone_half_width_m),
        ] {
            if !(h.is_finite() && h > 0.0 && h <= 1.0e7) {
                return Err(AtmosphereError(format!("{name} ({h}) must be finite and in (0, 1e7] m")));
            }
        }
        if !(self.ozone_centre_height_m.is_finite()
            && self.ozone_centre_height_m >= 0.0
            && self.ozone_centre_height_m <= 1.0e7)
        {
            return Err(AtmosphereError(format!(
                "ozone_centre_height_m ({}) must be finite and in [0, 1e7] m",
                self.ozone_centre_height_m
            )));
        }
        if !(self.mie_anisotropy_g.is_finite() && self.mie_anisotropy_g.abs() < 1.0) {
            return Err(AtmosphereError(format!(
                "mie_anisotropy_g ({}) must be finite and in (-1, 1)",
                self.mie_anisotropy_g
            )));
        }
        for (name, arr) in [
            ("rayleigh_scattering_per_m", self.rayleigh_scattering_per_m),
            ("mie_scattering_per_m", self.mie_scattering_per_m),
            ("mie_absorption_per_m", self.mie_absorption_per_m),
            ("ozone_absorption_per_m", self.ozone_absorption_per_m),
        ] {
            for (c, v) in arr.into_iter().enumerate() {
                if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                    return Err(AtmosphereError(format!(
                        "{name}[{c}] ({v}) must be finite and in [0, 1] m^-1"
                    )));
                }
            }
        }
        for (c, a) in self.ground_albedo.into_iter().enumerate() {
            if !(a.is_finite() && (0.0..=1.0).contains(&a)) {
                return Err(AtmosphereError(format!(
                    "ground_albedo[{c}] ({a}) must be finite and in [0, 1]"
                )));
            }
        }
        Ok(())
    }
}

/// Converts a meteorological visibility `visibility_m` (metres) at `550 nm` into sea-level Mie
/// `(scattering_per_m, absorption_per_m)` given the `550 nm` Rayleigh coefficient and Mie
/// single-scattering albedo `ssa` in `[0, 1]`.
///
/// When `visibility_m` exceeds the pure-Rayleigh visibility limit `3.912 / rayleigh_550_per_m`
/// (`≈ 288.5 km` for Earth), Mie extinction clamps cleanly to `0.0`.
#[must_use]
pub fn mie_from_visibility_m(
    visibility_m: f64,
    rayleigh_550_per_m: f64,
    single_scatter_albedo: f64,
) -> (f64, f64) {
    let mie_ext = (KOSCHMIEDER_CONSTANT / visibility_m - rayleigh_550_per_m).max(0.0);
    let ssa = single_scatter_albedo.clamp(0.0, 1.0);
    (mie_ext * ssa, mie_ext * (1.0 - ssa))
}

/// Camera frustum description for the `32 × 32 × 32` aerial-perspective froxel volume.
///
/// Directions are in the local world frame (`x` east, `y` north, `z` up). At normalised screen
/// coordinates `(u, v) ∈ [0, 1]²` (`u` left-to-right, `v` top-to-bottom), the unnormalised ray is
/// `forward + (2 u − 1) right_scaled + (1 − 2 v) up_scaled`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerialCamera {
    /// Camera altitude above the planet surface `R_g`, metres (`>= 0`).
    pub observer_height_m: f32,
    /// Unit forward direction of the camera's centre ray.
    pub forward: [f32; 3],
    /// Camera right axis scaled by `tan(fov_x / 2)`.
    pub right_scaled: [f32; 3],
    /// Camera up axis scaled by `tan(fov_y / 2)`.
    pub up_scaled: [f32; 3],
    /// Distance of the 32nd froxel depth slice, metres (`> 0`, default `32 000 m`).
    pub max_distance_m: f32,
}

impl Default for AerialCamera {
    fn default() -> Self {
        Self::from_look(
            1.6,
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            35.0_f32.to_radians(),
            16.0 / 9.0,
            DEFAULT_AERIAL_MAX_DISTANCE_M,
        )
    }
}

impl AerialCamera {
    /// Builds an aerial-perspective frustum from an observer height, look direction, world-up
    /// vector, full vertical field of view (radians), `width / height` aspect ratio and far depth.
    #[must_use]
    pub fn from_look(
        observer_height_m: f32,
        forward: [f32; 3],
        world_up: [f32; 3],
        fov_y_rad: f32,
        aspect: f32,
        max_distance_m: f32,
    ) -> Self {
        let fwd = normalise3_f32(forward);
        let mut right = cross3_f32(fwd, world_up);
        if dot3_f32(right, right) < 1.0e-8 {
            right = cross3_f32(fwd, [1.0, 0.0, 0.0]);
        }
        let right = normalise3_f32(right);
        let up = normalise3_f32(cross3_f32(right, fwd));
        let tan_y = (0.5 * fov_y_rad).tan();
        let tan_x = tan_y * aspect;
        Self {
            observer_height_m: observer_height_m.max(0.0),
            forward: fwd,
            right_scaled: scale3_f32(right, tan_x),
            up_scaled: scale3_f32(up, tan_y),
            max_distance_m: max_distance_m.max(1.0),
        }
    }

    /// Unit ray direction through normalised viewport coordinates `(u, v) ∈ [0, 1]²`.
    #[must_use]
    pub fn ray_direction(&self, u: f32, v: f32) -> [f32; 3] {
        let sx = 2.0 * u - 1.0;
        let sy = 1.0 - 2.0 * v;
        normalise3_f32([
            self.forward[0] + sx * self.right_scaled[0] + sy * self.up_scaled[0],
            self.forward[1] + sx * self.right_scaled[1] + sy * self.up_scaled[1],
            self.forward[2] + sx * self.right_scaled[2] + sy * self.up_scaled[2],
        ])
    }
}

// ===============================================================================================
// Shared f32 / f64 geometry and phase helpers (exact line-for-line twin of `atmosphere.wgsl`)
// ===============================================================================================

/// `f32` medium parameters lowered once so the CPU twin and GPU uniform buffer read identical `f32`
/// numbers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MediumF32 {
    pub(crate) ground_r: f32,
    pub(crate) top_r: f32,
    pub(crate) h_atm: f32,
    pub(crate) h_max: f32,
    pub(crate) rayleigh_s: [f32; 3],
    pub(crate) inv_h_rayleigh: f32,
    pub(crate) mie_s: [f32; 3],
    pub(crate) mie_ext: [f32; 3],
    pub(crate) inv_h_mie: f32,
    pub(crate) mie_g: f32,
    pub(crate) ozone_a: [f32; 3],
    pub(crate) ozone_centre: f32,
    pub(crate) inv_ozone_half_width: f32,
    pub(crate) ground_albedo: [f32; 3],
    pub(crate) s_up_ground: [f32; 3],
}

impl MediumF32 {
    pub(crate) fn of(atm: &Atmosphere) -> Self {
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h_max = ((atm.top_radius_m - atm.ground_radius_m) * (atm.top_radius_m + atm.ground_radius_m))
            .max(0.0)
            .sqrt() as f32;
        Self {
            ground_r: atm.ground_radius_m as f32,
            top_r: atm.top_radius_m as f32,
            h_atm,
            h_max,
            rayleigh_s: atm.rayleigh_scattering_per_m.map(|v| v as f32),
            inv_h_rayleigh: (1.0 / atm.rayleigh_scale_height_m) as f32,
            mie_s: atm.mie_scattering_per_m.map(|v| v as f32),
            mie_ext: std::array::from_fn(|c| {
                (atm.mie_scattering_per_m[c] + atm.mie_absorption_per_m[c]) as f32
            }),
            inv_h_mie: (1.0 / atm.mie_scale_height_m) as f32,
            mie_g: atm.mie_anisotropy_g as f32,
            ozone_a: atm.ozone_absorption_per_m.map(|v| v as f32),
            ozone_centre: atm.ozone_centre_height_m as f32,
            inv_ozone_half_width: (1.0 / atm.ozone_half_width_m) as f32,
            ground_albedo: atm.ground_albedo.map(|v| v as f32),
            s_up_ground: atm.ground_up_scatter_prob(),
        }
    }

    #[inline]
    pub(crate) fn sample_medium(&self, height_m: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let h = height_m.max(0.0);
        let dr = (-h * self.inv_h_rayleigh).exp();
        let dm = (-h * self.inv_h_mie).exp();
        let doz = (1.0 - (h - self.ozone_centre).abs() * self.inv_ozone_half_width).max(0.0);
        let sr = scale3_f32(self.rayleigh_s, dr);
        let sm = scale3_f32(self.mie_s, dm);
        let ext = [
            sr[0] + dm * self.mie_ext[0] + doz * self.ozone_a[0],
            sr[1] + dm * self.mie_ext[1] + doz * self.ozone_a[1],
            sr[2] + dm * self.mie_ext[2] + doz * self.ozone_a[2],
        ];
        (sr, sm, ext)
    }

    /// Marches one of the 64 sphere directions `dir` from altitude `h0` over `MULTI_SCATTER_STEPS`
    /// (`f32`), returning `(l0_sun, lf_rescatter, t_end, hit_ground)`.
    ///
    /// Shared between [`MultiScatteringLut::build`] (`sun_ctx = Some((transmittance, sun))`) and
    /// [`reference::white_furnace_radiance`] (`sun_ctx = None`) so the white-furnace conservation
    /// gate (`A4`) directly exercises the production `f_ms` (`lf_rescatter`, including
    /// `air -> ground -> air` `s_up_ground`) code path.
    pub(crate) fn march_multiscatter_ray(
        &self,
        h0: f32,
        dir: [f32; 3],
        sun_ctx: Option<(&TransmittanceLut, [f32; 3])>,
    ) -> ([f32; 3], [f32; 3], [f32; 3], bool) {
        let r0 = self.ground_r + h0;
        let dz = dir[2];
        let (length, hit_ground) = if let Some(tg) = ray_ground_distance_f32(self.ground_r, h0, dz) {
            (tg, true)
        } else {
            (ray_top_distance_f32(self.ground_r, self.top_r, h0, dz), false)
        };
        let (pr, pm) = if let Some((_, sun)) = sun_ctx {
            let cos_theta = dot3_f32(dir, sun);
            (phase_rayleigh_f32(cos_theta), phase_cornette_shanks_f32(cos_theta, self.mie_g))
        } else {
            (0.0, 0.0)
        };

        let mut t_prefix = [1.0_f32; 3];
        let mut l0 = [0.0_f32; 3];
        let mut lf = [0.0_f32; 3];

        for s in 0..MULTI_SCATTER_STEPS {
            let u0 = s as f32 / MULTI_SCATTER_STEPS as f32;
            let u1 = (s + 1) as f32 / MULTI_SCATTER_STEPS as f32;
            let t0 = length * u0 * u0;
            let t1 = length * u1 * u1;
            let dt = t1 - t0;
            let t = 0.5 * (t0 + t1);
            let h = altitude_along_ray_f32(self.ground_r, h0, dz, t);
            let t_sun = if let Some((transmittance, sun)) = sun_ctx {
                let rt = self.ground_r + h;
                let px = t * dir[0];
                let py = t * dir[1];
                let pz = r0 + t * dz;
                let mu_s_t = ((px * sun[0] + py * sun[1] + pz * sun[2]) / rt).clamp(-1.0, 1.0);
                transmittance.sample_sun_penumbra_with(self, h, mu_s_t)
            } else {
                [0.0; 3]
            };
            let (sr, sm, ext) = self.sample_medium(h);
            for c in 0..3 {
                let tr = (-ext[c] * dt).exp();
                let sint = if ext[c] > 1.0e-12 { (1.0 - tr) / ext[c] } else { dt };
                if sun_ctx.is_some() {
                    let s1 = (sr[c] * pr + sm[c] * pm) * t_sun[c];
                    l0[c] += t_prefix[c] * s1 * sint;
                }
                lf[c] += t_prefix[c] * (sr[c] + sm[c]) * sint;
                t_prefix[c] *= tr;
            }
        }

        if hit_ground {
            if let Some((transmittance, sun)) = sun_ctx {
                let gx = length * dir[0];
                let gy = length * dir[1];
                let gz = r0 + length * dz;
                let inv_rg = 1.0 / (gx * gx + gy * gy + gz * gz).sqrt().max(1.0);
                let mu_s_g = ((gx * sun[0] + gy * sun[1] + gz * sun[2]) * inv_rg).clamp(-1.0, 1.0);
                if mu_s_g > 0.0 {
                    let t_sun_g = transmittance.sample_with(self, 0.0, mu_s_g);
                    let brdf = mu_s_g / std::f32::consts::PI;
                    for c in 0..3 {
                        l0[c] += t_prefix[c] * t_sun_g[c] * self.ground_albedo[c] * brdf;
                    }
                }
            }
            for c in 0..3 {
                lf[c] += t_prefix[c] * self.ground_albedo[c] * self.s_up_ground[c];
            }
        }

        (l0, lf, t_prefix, hit_ground)
    }
}

#[inline]
fn dot3_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn scale3_f32(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn normalise3_f32(v: [f32; 3]) -> [f32; 3] {
    let len = dot3_f32(v, v).sqrt();
    if len > 1.0e-12 { scale3_f32(v, 1.0 / len) } else { [0.0, 0.0, 1.0] }
}

/// Cancellation-free distance from altitude `h0` along zenith cosine `mu` to the outer sphere
/// `top_r` (`f32`).
#[inline]
#[must_use]
pub fn ray_top_distance_f32(ground_r: f32, top_r: f32, h0: f32, mu: f32) -> f32 {
    let h_atm = top_r - ground_r;
    let hc = h0.clamp(0.0, h_atm);
    let r = ground_r + hc;
    let delta_t = ((h_atm - hc) * (top_r + r)).max(0.0);
    let rmu = r * mu;
    let s = (rmu * rmu + delta_t).sqrt();
    if mu >= 0.0 { delta_t / (s + rmu).max(1.0e-6) } else { -rmu + s }
}

/// Cancellation-free distance from altitude `h0` along zenith cosine `mu` to the planet surface
/// `ground_r`, or `None` when the ray misses the ground (`f32`).
#[inline]
#[must_use]
pub fn ray_ground_distance_f32(ground_r: f32, h0: f32, mu: f32) -> Option<f32> {
    if mu >= 0.0 {
        return None;
    }
    let hc = h0.max(0.0);
    let r = ground_r + hc;
    let rmu = r * mu;
    let dg = hc * (2.0 * ground_r + hc);
    let disc = rmu * rmu - dg;
    if disc < 0.0 { None } else { Some(dg / (-rmu + disc.sqrt()).max(1.0e-6)) }
}

/// Cancellation-free altitude `|p + t d| − ground_r` along a ray from `(0, 0, ground_r + h0)` at
/// zenith cosine `mu` (`f32`).
#[inline]
#[must_use]
pub fn altitude_along_ray_f32(ground_r: f32, h0: f32, mu: f32, t: f32) -> f32 {
    let hc = h0.max(0.0);
    let r = ground_r + hc;
    let dg = (hc * (2.0 * ground_r + hc) + t * (2.0 * r * mu + t)).max(0.0);
    dg / ((ground_r * ground_r + dg).sqrt() + ground_r)
}

/// Geometric horizon zenith cosine `−√(r² − R_g²) / r` at altitude `h0` (`f32`).
#[inline]
#[must_use]
pub fn horizon_cos_f32(ground_r: f32, h0: f32) -> f32 {
    let hc = h0.max(0.0);
    let rho = (hc * (2.0 * ground_r + hc)).max(0.0).sqrt();
    -rho / (ground_r + hc)
}

/// Rayleigh scattering phase function `3 (1 + cos²θ) / (16 π)` (`sr⁻¹`).
#[inline]
#[must_use]
pub fn phase_rayleigh_f32(cos_theta: f32) -> f32 {
    3.0 * (1.0 + cos_theta * cos_theta) / (16.0 * std::f32::consts::PI)
}

/// Cornette–Shanks Mie phase function (`sr⁻¹`), evaluated with `*` and `sqrt` (no `powf`, avoiding
/// driver `exp2`/`log2` drift).
#[inline]
#[must_use]
pub fn phase_cornette_shanks_f32(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let base = (1.0 + g2 - 2.0 * g * cos_theta).max(1.0e-6);
    3.0 / (8.0 * std::f32::consts::PI) * ((1.0 - g2) * (1.0 + cos_theta * cos_theta))
        / ((2.0 + g2) * base * base.sqrt())
}

pub(crate) fn ray_top_distance_f64(ground_r: f64, top_r: f64, h0: f64, mu: f64) -> f64 {
    let h_atm = top_r - ground_r;
    let hc = h0.clamp(0.0, h_atm);
    let r = ground_r + hc;
    let delta_t = ((h_atm - hc) * (top_r + r)).max(0.0);
    let rmu = r * mu;
    let s = (rmu * rmu + delta_t).sqrt();
    if mu >= 0.0 { delta_t / (s + rmu).max(1.0e-12) } else { -rmu + s }
}

pub(crate) fn altitude_along_ray_f64(ground_r: f64, h0: f64, mu: f64, t: f64) -> f64 {
    let hc = h0.max(0.0);
    let r = ground_r + hc;
    let dg = (hc * (2.0 * ground_r + hc) + t * (2.0 * r * mu + t)).max(0.0);
    dg / ((ground_r * ground_r + dg).sqrt() + ground_r)
}

fn sample_2d_rgb(texels: &[[f32; 4]], width: u32, height: u32, x_unit: f32, y_unit: f32) -> [f32; 3] {
    let px = x_unit.clamp(0.0, 1.0) * (width - 1) as f32;
    let py = y_unit.clamp(0.0, 1.0) * (height - 1) as f32;
    let i0 = (px.floor() as u32).min(width - 2);
    let j0 = (py.floor() as u32).min(height - 2);
    let fx = (px - i0 as f32).clamp(0.0, 1.0);
    let fy = (py - j0 as f32).clamp(0.0, 1.0);
    let at = |i: u32, j: u32| texels[(j * width + i) as usize];
    let c00 = at(i0, j0);
    let c10 = at(i0 + 1, j0);
    let c01 = at(i0, j0 + 1);
    let c11 = at(i0 + 1, j0 + 1);
    std::array::from_fn(|k| {
        let top = c00[k] * (1.0 - fx) + c10[k] * fx;
        let bot = c01[k] * (1.0 - fx) + c11[k] * fx;
        top * (1.0 - fy) + bot * fy
    })
}

// ===============================================================================================
// 1. Transmittance LUT (256 x 64, Bruneton 2008 §4 parameterisation)
// ===============================================================================================

/// The `256 × 64` transmittance lookup table (`[r, g, b, 1.0]` per texel, row-major `y * 256 + x`).
#[derive(Clone, Debug, PartialEq)]
pub struct TransmittanceLut {
    /// `256 × 64 = 16 384` RGBA `f32` texels.
    pub texels: Vec<[f32; 4]>,
}

impl TransmittanceLut {
    /// Builds the `256 × 64` transmittance table on the CPU in `f32` (twin of `cs_transmittance`).
    #[must_use]
    pub fn build(atm: &Atmosphere) -> Self {
        let m = MediumF32::of(atm);
        let mut texels = vec![[0.0_f32; 4]; (TRANSMITTANCE_WIDTH * TRANSMITTANCE_HEIGHT) as usize];
        for j in 0..TRANSMITTANCE_HEIGHT {
            let x_r = j as f32 / (TRANSMITTANCE_HEIGHT - 1) as f32;
            let rho = x_r * m.h_max;
            let rho2 = rho * rho;
            let h0 = rho2 / ((m.ground_r * m.ground_r + rho2).sqrt() + m.ground_r);
            let r = m.ground_r + h0;
            let mu_horiz = -rho / r;
            let d_min = (m.h_atm - h0).max(0.0);
            let d_max = rho + m.h_max;
            for i in 0..TRANSMITTANCE_WIDTH {
                let x_mu = i as f32 / (TRANSMITTANCE_WIDTH - 1) as f32;
                let delta_d = x_mu * (d_max - d_min);
                let d = d_min + delta_d;
                let mu = if d <= 1.0e-6 {
                    1.0
                } else {
                    ((2.0 * r * d_min - delta_d * (d + d_min)) / (2.0 * r * d)).clamp(mu_horiz, 1.0)
                };
                let length = ray_top_distance_f32(m.ground_r, m.top_r, h0, mu);
                let mut tau = [0.0_f32; 3];
                for s in 0..TRANSMITTANCE_STEPS {
                    let u0 = s as f32 / TRANSMITTANCE_STEPS as f32;
                    let u1 = (s + 1) as f32 / TRANSMITTANCE_STEPS as f32;
                    let t0 = length * u0 * u0;
                    let t1 = length * u1 * u1;
                    let dt = t1 - t0;
                    let t = 0.5 * (t0 + t1);
                    let h = altitude_along_ray_f32(m.ground_r, h0, mu, t);
                    let (_, _, ext) = m.sample_medium(h);
                    tau[0] += ext[0] * dt;
                    tau[1] += ext[1] * dt;
                    tau[2] += ext[2] * dt;
                }
                texels[(j * TRANSMITTANCE_WIDTH + i) as usize] =
                    [(-tau[0]).exp(), (-tau[1]).exp(), (-tau[2]).exp(), 1.0];
            }
        }
        Self { texels }
    }

    /// `(h0, mu)` mapped from texel indices `(i, j)` under Bruneton 2008 §4's parameterisation.
    #[must_use]
    pub fn texel_rmu(atm: &Atmosphere, i: u32, j: u32) -> (f64, f64) {
        let m = MediumF32::of(atm);
        let x_r = j as f32 / (TRANSMITTANCE_HEIGHT - 1) as f32;
        let rho = x_r * m.h_max;
        let rho2 = rho * rho;
        let h0 = rho2 / ((m.ground_r * m.ground_r + rho2).sqrt() + m.ground_r);
        let r = m.ground_r + h0;
        let mu_horiz = -rho / r;
        let d_min = (m.h_atm - h0).max(0.0);
        let d_max = rho + m.h_max;
        let x_mu = i as f32 / (TRANSMITTANCE_WIDTH - 1) as f32;
        let delta_d = x_mu * (d_max - d_min);
        let d = d_min + delta_d;
        let mu = if d <= 1.0e-6 {
            1.0
        } else {
            ((2.0 * r * d_min - delta_d * (d + d_min)) / (2.0 * r * d)).clamp(mu_horiz, 1.0)
        };
        let h0_f64 = f64::from(h0);
        let mu_horiz_f64 =
            -(h0_f64 * (2.0 * atm.ground_radius_m + h0_f64)).max(0.0).sqrt() / (atm.ground_radius_m + h0_f64);
        (h0_f64, f64::from(mu).max(mu_horiz_f64))
    }

    /// Bilinear lookup of transmittance to space from `(height_m, mu)`, returning `[0.0; 3]` when
    /// the ray intersects the planet (`mu < horizon_cos(height_m)`).
    #[must_use]
    pub fn sample(&self, atm: &Atmosphere, height_m: f32, mu: f32) -> [f32; 3] {
        let m = MediumF32::of(atm);
        self.sample_with(&m, height_m, mu)
    }

    /// Transmittance to the finite solar disc across the Earth's geometric shadow horizon,
    /// matching [`Self::sample`] identically above `mu_horiz + SUN_PENUMBRA_HALF_WIDTH_RAD` while
    /// tapering smoothly across the `0.53°` solar disc diameter instead of stepping sharply at a
    /// point-sun terminator (`TASK-S21-31`).
    #[must_use]
    pub fn sample_sun_penumbra(&self, atm: &Atmosphere, height_m: f32, mu_s: f32) -> [f32; 3] {
        let m = MediumF32::of(atm);
        self.sample_sun_penumbra_with(&m, height_m, mu_s)
    }

    pub(crate) fn sample_with(&self, m: &MediumF32, height_m: f32, mu: f32) -> [f32; 3] {
        let hc = height_m.clamp(0.0, m.h_atm);
        let rho = (hc * (2.0 * m.ground_r + hc)).max(0.0).sqrt();
        let mu_horiz = -rho / (m.ground_r + hc);
        if mu < mu_horiz {
            return [0.0; 3];
        }
        let x_r = (rho / m.h_max.max(1.0e-6)).clamp(0.0, 1.0);
        let d = ray_top_distance_f32(m.ground_r, m.top_r, hc, mu);
        let d_min = (m.h_atm - hc).max(0.0);
        let d_max = rho + m.h_max;
        let x_mu = ((d - d_min) / (d_max - d_min).max(1.0e-6)).clamp(0.0, 1.0);
        sample_2d_rgb(&self.texels, TRANSMITTANCE_WIDTH, TRANSMITTANCE_HEIGHT, x_mu, x_r)
    }

    pub(crate) fn sample_sun_penumbra_with(&self, m: &MediumF32, height_m: f32, mu_s: f32) -> [f32; 3] {
        let hc = height_m.clamp(0.0, m.h_atm);
        let rho = (hc * (2.0 * m.ground_r + hc)).max(0.0).sqrt();
        let mu_horiz = -rho / (m.ground_r + hc);
        let u = ((mu_s - (mu_horiz - SUN_PENUMBRA_HALF_WIDTH_RAD)) / (2.0 * SUN_PENUMBRA_HALF_WIDTH_RAD))
            .clamp(0.0, 1.0);
        if u <= 0.0 {
            return [0.0; 3];
        }
        let penumbra = u * u * (3.0 - 2.0 * u);
        let base = self.sample_with(m, hc, mu_s.max(mu_horiz));
        [base[0] * penumbra, base[1] * penumbra, base[2] * penumbra]
    }
}

/// Horizon-resolving `8`-point polar quadrature node `dz` and normalised weight (`Σ w_a = 1.0`)
/// for [`MultiScatteringLut`] and [`reference::white_furnace_radiance`], concentrating samples near
/// the horizon (`dz = 0`) so ground-level twilight sky scatter stays smooth below `-11°`.
#[inline]
pub(crate) fn multiscatter_polar_node_weight(a: u32) -> (f32, f32) {
    let mut sum_w = 0.0_f32;
    for k in 0..8_u32 {
        let vk = 1.0 - 2.0 * ((k as f32 + 0.5) / 8.0);
        sum_w += 0.15 + 2.55 * vk * vk;
    }
    let v = 1.0 - 2.0 * ((a as f32 + 0.5) / 8.0);
    let v2 = v * v;
    let dz = v * (0.15 + 0.85 * v2);
    let w = (0.15 + 2.55 * v2) / sum_w;
    (dz, w)
}

// ===============================================================================================
// 2. Multiple-Scattering LUT (32 x 32, Hillaire 2020 §5.3 + ground re-scatter in f_ms)
// ===============================================================================================

/// The `32 × 32` isotropic multiple-scattering transfer LUT `Ψ_ms(h, μ_s)` (`sr⁻¹` per unit solar
/// irradiance in RGB, `1.0` in alpha).
#[derive(Clone, Debug, PartialEq)]
pub struct MultiScatteringLut {
    /// `32 × 32 = 1 024` RGBA `f32` texels.
    pub texels: Vec<[f32; 4]>,
}

impl MultiScatteringLut {
    /// Builds the `32 × 32` multiple-scattering table on the CPU in `f32` (twin of `cs_multiscatter`).
    #[must_use]
    pub fn build(atm: &Atmosphere, transmittance: &TransmittanceLut) -> Self {
        let m = MediumF32::of(atm);
        let mut texels = vec![[0.0_f32; 4]; (MULTI_SCATTER_SIDE * MULTI_SCATTER_SIDE) as usize];
        for j in 0..MULTI_SCATTER_SIDE {
            let x_h = j as f32 / (MULTI_SCATTER_SIDE - 1) as f32;
            let h0 = (m.h_atm * x_h * x_h).max(0.5);
            for i in 0..MULTI_SCATTER_SIDE {
                let x_s = i as f32 / (MULTI_SCATTER_SIDE - 1) as f32;
                let mu_s = MULTI_SCATTER_MU_S_MIN + MULTI_SCATTER_MU_S_SPAN * x_s;
                let sun = [0.0_f32, (1.0 - mu_s * mu_s).max(0.0).sqrt(), mu_s];
                let mut l2 = [0.0_f32; 3];
                let mut fms_sum = [0.0_f32; 3];

                for a in 0..8_u32 {
                    let (dz, w_a) = multiscatter_polar_node_weight(a);
                    let w = w_a * 0.125;
                    let sin_th = (1.0 - dz * dz).max(0.0).sqrt();
                    for b in 0..8_u32 {
                        let phi = std::f32::consts::TAU * ((b as f32 + 0.5) / 8.0);
                        let dir = [sin_th * phi.cos(), sin_th * phi.sin(), dz];
                        let (l0, lf, _, _) = m.march_multiscatter_ray(h0, dir, Some((transmittance, sun)));
                        for c in 0..3 {
                            l2[c] += l0[c] * w;
                            fms_sum[c] += lf[c] * w;
                        }
                    }
                }

                let psi: [f32; 3] = std::array::from_fn(|c| {
                    let fms = fms_sum[c].min(0.999_99);
                    l2[c] / (1.0 - fms)
                });
                texels[(j * MULTI_SCATTER_SIDE + i) as usize] = [psi[0], psi[1], psi[2], 1.0];
            }
        }
        Self { texels }
    }

    /// Bilinear lookup of `Ψ_ms(height_m, sun_zenith_cos)`.
    #[must_use]
    pub fn sample(&self, atm: &Atmosphere, height_m: f32, sun_zenith_cos: f32) -> [f32; 3] {
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        self.sample_raw(h_atm, height_m, sun_zenith_cos)
    }

    fn sample_raw(&self, h_atm: f32, height_m: f32, sun_zenith_cos: f32) -> [f32; 3] {
        let x_s = ((sun_zenith_cos - MULTI_SCATTER_MU_S_MIN) / MULTI_SCATTER_MU_S_SPAN).clamp(0.0, 1.0);
        let x_h = (height_m.max(0.0) / h_atm.max(1.0e-6)).clamp(0.0, 1.0).sqrt();
        let px = x_s * (MULTI_SCATTER_SIDE - 1) as f32;
        let py = x_h * (MULTI_SCATTER_SIDE - 1) as f32;
        let i0 = (px.floor() as u32).min(MULTI_SCATTER_SIDE - 2);
        let j0 = (py.floor() as u32).min(MULTI_SCATTER_SIDE - 2);
        let fx = (px - i0 as f32).clamp(0.0, 1.0);
        let fy = (py - j0 as f32).clamp(0.0, 1.0);
        let at = |i: u32, j: u32| self.texels[(j * MULTI_SCATTER_SIDE + i) as usize];
        let c00 = at(i0, j0);
        let c10 = at(i0 + 1, j0);
        let c01 = at(i0, j0 + 1);
        let c11 = at(i0 + 1, j0 + 1);
        std::array::from_fn(|k| {
            let v0 = c00[k] * (1.0 - fy) + c01[k] * fy;
            let v1 = c10[k] * (1.0 - fy) + c11[k] * fy;
            if v0 > 1.0e-20 && v1 > 1.0e-20 {
                let log_ratio = (v1 / v0).ln().clamp(-35.0, 35.0);
                v0 * (fx * log_ratio).exp()
            } else {
                v0 * (1.0 - fx) + v1 * fx
            }
        })
    }

    /// Integrates direct solar, direct lunar, and cosine-weighted upper-hemisphere diffuse sky
    /// illuminance (with `NightSky` emission) on a coarse `12 × 16 × 16` grid in un-pre-exposed
    /// unit whites and total horizontal lux (`O(1)` fast path for real-time `PreExposure` &
    /// `Daylight::from_solar_photometric`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn sky_hemispherical_illuminance(
        &self,
        transmittance: &TransmittanceLut,
        atm: &Atmosphere,
        observer_height_m: f32,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
        night_sky: &crate::sky::NightSky,
        photometry: crate::photometry::Photometry,
    ) -> SkyHemisphericalIlluminance {
        use crate::photometry::LUMA;

        const N_MU: usize = 12;
        const N_AZ: usize = 16;
        const STEPS: usize = 16;

        let luma_rgb = |c: [f32; 3]| -> f64 {
            f64::from(c[0]) * f64::from(LUMA[0])
                + f64::from(c[1]) * f64::from(LUMA[1])
                + f64::from(c[2]) * f64::from(LUMA[2])
        };

        let m = MediumF32::of(atm);
        let h0 = observer_height_m.clamp(0.5, m.h_atm - 0.5);
        let r0 = m.ground_r + h0;
        let sun = normalise3_f32(sun_direction);
        let moon = normalise3_f32(moon_direction);
        let has_moon = moon[2] > -0.15
            && moon_irradiance_over_sun[0].max(moon_irradiance_over_sun[1]).max(moon_irradiance_over_sun[2])
                > 0.0;
        let sun_uw_scale = (photometry.sun_normal_lux / photometry.unit_white_lux) as f32;

        let mut direct_sun_uw = [0.0_f32; 3];
        let mut e_direct_lux = 0.0_f64;
        if sun[2] > -0.02 {
            let t_sun = transmittance.sample_sun_penumbra_with(&m, h0, sun[2]);
            direct_sun_uw = t_sun.map(|v| v * sun_uw_scale);
            if sun[2] > 0.0 {
                e_direct_lux += photometry.sun_normal_lux * f64::from(sun[2]) * luma_rgb(t_sun);
            }
        }

        let mut direct_moon_uw = [0.0_f32; 3];
        if has_moon && moon[2] > -0.02 {
            let t_moon = transmittance.sample_sun_penumbra_with(&m, h0, moon[2]);
            direct_moon_uw = [
                t_moon[0] * moon_irradiance_over_sun[0] * sun_uw_scale,
                t_moon[1] * moon_irradiance_over_sun[1] * sun_uw_scale,
                t_moon[2] * moon_irradiance_over_sun[2] * sun_uw_scale,
            ];
            if moon[2] > 0.0 {
                let moon_rel = [
                    t_moon[0] * moon_irradiance_over_sun[0],
                    t_moon[1] * moon_irradiance_over_sun[1],
                    t_moon[2] * moon_irradiance_over_sun[2],
                ];
                e_direct_lux += photometry.sun_normal_lux * f64::from(moon[2]) * luma_rgb(moon_rel);
            }
        }

        let mut diffuse_acc = [0.0_f64; 3];
        for imu in 0..N_MU {
            let mu = (imu as f32 + 0.5) / N_MU as f32;
            let cos_w = 2.0 * f64::from(mu) / (N_MU as f64);
            let st = (1.0 - mu * mu).max(0.0).sqrt();
            let t_dir = transmittance.sample_with(&m, h0, mu);
            let night_rgb = night_sky.sample_atmo_exit(m.ground_r, h0, mu, t_dir, photometry);
            let length = ray_top_distance_f32(m.ground_r, m.top_r, h0, mu);

            let mut az_sum = [0.0_f64; 3];
            for iaz in 0..N_AZ {
                let az = std::f32::consts::TAU * ((iaz as f32 + 0.5) / N_AZ as f32);
                let dir = [st * az.sin(), st * az.cos(), mu];
                let cos_theta = dot3_f32(dir, sun);
                let pr = phase_rayleigh_f32(cos_theta);
                let pm = phase_cornette_shanks_f32(cos_theta, m.mie_g);
                let (pr_m, pm_m) = if has_moon {
                    let cm = dot3_f32(dir, moon);
                    (phase_rayleigh_f32(cm), phase_cornette_shanks_f32(cm, m.mie_g))
                } else {
                    (0.0, 0.0)
                };

                let mut t_prefix = [1.0_f32; 3];
                let mut radiance = [0.0_f32; 3];
                for s in 0..STEPS {
                    let u0 = s as f32 / STEPS as f32;
                    let u1 = (s + 1) as f32 / STEPS as f32;
                    let t0 = length * u0 * u0;
                    let t1 = length * u1 * u1;
                    let dt = t1 - t0;
                    let t = 0.5 * (t0 + t1);

                    let h = altitude_along_ray_f32(m.ground_r, h0, dir[2], t);
                    let rt = m.ground_r + h;
                    let px = t * dir[0];
                    let py = t * dir[1];
                    let pz = r0 + t * dir[2];
                    let mu_s_t = ((px * sun[0] + py * sun[1] + pz * sun[2]) / rt).clamp(-1.0, 1.0);

                    let t_sun = transmittance.sample_sun_penumbra_with(&m, h, mu_s_t);
                    let psi = self.sample_raw(m.h_atm, h, mu_s_t);
                    let (sr, sm, ext) = m.sample_medium(h);

                    let (t_moon, psi_moon) = if has_moon {
                        let mu_m_t = ((px * moon[0] + py * moon[1] + pz * moon[2]) / rt).clamp(-1.0, 1.0);
                        (
                            transmittance.sample_sun_penumbra_with(&m, h, mu_m_t),
                            self.sample_raw(m.h_atm, h, mu_m_t),
                        )
                    } else {
                        ([0.0; 3], [0.0; 3])
                    };

                    for c in 0..3 {
                        let tr = (-ext[c] * dt).exp();
                        let sint = if ext[c] > 1.0e-12 { (1.0 - tr) / ext[c] } else { dt };
                        let mut source = (sr[c] * pr + sm[c] * pm) * t_sun[c] + (sr[c] + sm[c]) * psi[c];
                        if has_moon {
                            let moon_src =
                                (sr[c] * pr_m + sm[c] * pm_m) * t_moon[c] + (sr[c] + sm[c]) * psi_moon[c];
                            source += moon_irradiance_over_sun[c] * moon_src;
                        }
                        radiance[c] += t_prefix[c] * source * sint;
                        t_prefix[c] *= tr;
                    }
                }
                for c in 0..3 {
                    az_sum[c] += f64::from(radiance[c] * std::f32::consts::PI);
                }
            }

            for c in 0..3 {
                diffuse_acc[c] +=
                    cos_w * (f64::from(sun_uw_scale) * (az_sum[c] / N_AZ as f64) + f64::from(night_rgb[c]));
            }
        }

        let diffuse_uw = [diffuse_acc[0] as f32, diffuse_acc[1] as f32, diffuse_acc[2] as f32];
        let horizontal_lux = e_direct_lux + photometry.unit_white_lux * luma_rgb(diffuse_uw);
        SkyHemisphericalIlluminance { diffuse_uw, direct_sun_uw, direct_moon_uw, horizontal_lux }
    }
}

/// Photometric hemispherical illuminance components at an observer, in physical lux and
/// un-pre-exposed beauty-look unit whites (`1.0 = E_sun / π`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkyHemisphericalIlluminance {
    /// Cosine-weighted upper-hemisphere diffuse sky + night-sky emission irradiance `[R, G, B]`
    /// in un-pre-exposed unit whites.
    pub diffuse_uw: [f32; 3],
    /// Direct transmitted solar irradiance along normal incidence `[R, G, B]` (unit whites).
    pub direct_sun_uw: [f32; 3],
    /// Direct transmitted lunar irradiance along normal incidence `[R, G, B]` (unit whites).
    pub direct_moon_uw: [f32; 3],
    /// Total horizontal photopic illuminance (lux).
    pub horizontal_lux: f64,
}

// ===============================================================================================
// 3. Sky-View LUT (200 x 100, Hillaire 2020 §5.3 non-linear horizon latitude)
// ===============================================================================================

/// The `200 × 100` sky-view lookup table (`[r, g, b, 1.0]` in-scattered sky radiance `L / E_sun`
/// in `sr⁻¹`, sun disc omitted).
#[derive(Clone, Debug, PartialEq)]
pub struct SkyViewLut {
    /// `200 × 100 = 20 000` RGBA `f32` texels.
    pub texels: Vec<[f32; 4]>,
}

impl SkyViewLut {
    /// Builds the `200 × 100` sky-view LUT on the CPU in `f32` (twin of `cs_sky_view`) for an
    /// observer at `observer_height_m` and a unit `sun_direction` in `(east, north, up)`.
    #[must_use]
    pub fn build(
        atm: &Atmosphere,
        transmittance: &TransmittanceLut,
        multi_scatter: &MultiScatteringLut,
        observer_height_m: f32,
        sun_direction: [f32; 3],
    ) -> Self {
        Self::build_with_lights(
            atm,
            transmittance,
            multi_scatter,
            observer_height_m,
            sun_direction,
            [0.0, 0.0, -1.0],
            [0.0; 3],
        )
    }

    /// [`Self::build`] with an optional second directional light (the Moon, `atmosphere.md` §5.2),
    /// adding `moon_irradiance_over_sun` times the atmosphere's response along `moon_direction`.
    #[must_use]
    pub fn build_with_lights(
        atm: &Atmosphere,
        transmittance: &TransmittanceLut,
        multi_scatter: &MultiScatteringLut,
        observer_height_m: f32,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
    ) -> Self {
        let m = MediumF32::of(atm);
        let sun = normalise3_f32(sun_direction);
        let moon = normalise3_f32(moon_direction);
        let has_moon =
            moon_irradiance_over_sun[0].max(moon_irradiance_over_sun[1]).max(moon_irradiance_over_sun[2])
                > 0.0;
        let h0 = observer_height_m.clamp(0.5, m.h_atm - 0.5);
        let r0 = m.ground_r + h0;
        let sin_horiz = horizon_cos_f32(m.ground_r, h0).clamp(-1.0, 0.0);
        let lat_horiz = sin_horiz.asin();
        let half_pi = std::f32::consts::FRAC_PI_2;

        let half_h = SKY_VIEW_HEIGHT / 2;
        let dg0 = h0 * (2.0 * m.ground_r + h0);
        let mut texels = vec![[0.0_f32; 4]; (SKY_VIEW_WIDTH * SKY_VIEW_HEIGHT) as usize];
        for j in 0..SKY_VIEW_HEIGHT {
            // Hillaire 2020 §5.3 split half-table mapping: rows `0..=49` cover `[nadir, horizon)`
            // (`ray_ground_distance` branch) and rows `50..=99` cover `[horizon, zenith]`
            // (`ray_top_distance` branch), so bilinear lookups never cross the `49 <-> 50` horizon
            // chord discontinuity.
            let below_horizon = j < half_h;
            let lat = if below_horizon {
                let s = 1.0 - (j as f32 / (half_h - 1) as f32);
                lat_horiz - s * s * (half_pi + lat_horiz)
            } else {
                let s = (j - half_h) as f32 / (half_h - 1) as f32;
                lat_horiz + s * s * (half_pi - lat_horiz)
            };
            let (sin_lat, cos_lat) = (lat.sin(), lat.cos());

            for i in 0..SKY_VIEW_WIDTH {
                let u = i as f32 / (SKY_VIEW_WIDTH - 1) as f32;
                let az = std::f32::consts::TAU * u;
                // Azimuth clockwise from north in (east, north, up): (sin az, cos az).
                let dir = [cos_lat * az.sin(), cos_lat * az.cos(), sin_lat];
                let length = if below_horizon {
                    let rmu = r0 * dir[2];
                    let disc = (rmu * rmu - dg0).max(0.0);
                    dg0 / (-rmu + disc.sqrt()).max(1.0e-6)
                } else {
                    ray_top_distance_f32(m.ground_r, m.top_r, h0, dir[2])
                };

                let cos_theta = dot3_f32(dir, sun);
                let pr = phase_rayleigh_f32(cos_theta);
                let pm = phase_cornette_shanks_f32(cos_theta, m.mie_g);
                let (pr_m, pm_m) = if has_moon {
                    let cm = dot3_f32(dir, moon);
                    (phase_rayleigh_f32(cm), phase_cornette_shanks_f32(cm, m.mie_g))
                } else {
                    (0.0, 0.0)
                };

                let mut t_prefix = [1.0_f32; 3];
                let mut radiance = [0.0_f32; 3];

                for s in 0..SKY_VIEW_STEPS {
                    let u0 = s as f32 / SKY_VIEW_STEPS as f32;
                    let u1 = (s + 1) as f32 / SKY_VIEW_STEPS as f32;
                    let t0 = length * u0 * u0;
                    let t1 = length * u1 * u1;
                    let dt = t1 - t0;
                    let t = 0.5 * (t0 + t1);

                    let h = altitude_along_ray_f32(m.ground_r, h0, dir[2], t);
                    let rt = m.ground_r + h;
                    let px = t * dir[0];
                    let py = t * dir[1];
                    let pz = r0 + t * dir[2];
                    let mu_s_t = ((px * sun[0] + py * sun[1] + pz * sun[2]) / rt).clamp(-1.0, 1.0);

                    let t_sun = transmittance.sample_sun_penumbra_with(&m, h, mu_s_t);
                    let psi = multi_scatter.sample_raw(m.h_atm, h, mu_s_t);
                    let (sr, sm, ext) = m.sample_medium(h);

                    let (t_moon, psi_moon) = if has_moon {
                        let mu_m_t = ((px * moon[0] + py * moon[1] + pz * moon[2]) / rt).clamp(-1.0, 1.0);
                        (
                            transmittance.sample_sun_penumbra_with(&m, h, mu_m_t),
                            multi_scatter.sample_raw(m.h_atm, h, mu_m_t),
                        )
                    } else {
                        ([0.0; 3], [0.0; 3])
                    };

                    for c in 0..3 {
                        let tr = (-ext[c] * dt).exp();
                        let sint = if ext[c] > 1.0e-12 { (1.0 - tr) / ext[c] } else { dt };
                        let mut source = (sr[c] * pr + sm[c] * pm) * t_sun[c] + (sr[c] + sm[c]) * psi[c];
                        if has_moon {
                            let moon_src =
                                (sr[c] * pr_m + sm[c] * pm_m) * t_moon[c] + (sr[c] + sm[c]) * psi_moon[c];
                            source += moon_irradiance_over_sun[c] * moon_src;
                        }
                        radiance[c] += t_prefix[c] * source * sint;
                        t_prefix[c] *= tr;
                    }
                }

                texels[(j * SKY_VIEW_WIDTH + i) as usize] = [radiance[0], radiance[1], radiance[2], 1.0];
            }
        }
        Self { texels }
    }

    /// Bilinear lookup of sky radiance `L / E_sun` (`sr⁻¹`) along world `direction` (`east, north, up`).
    #[must_use]
    pub fn sample(&self, atm: &Atmosphere, observer_height_m: f32, direction: [f32; 3]) -> [f32; 3] {
        let ground_r = atm.ground_radius_m as f32;
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);
        let d = normalise3_f32(direction);
        let lat = d[2].clamp(-1.0, 1.0).asin();
        let lat_horiz = horizon_cos_f32(ground_r, h0).clamp(-1.0, 0.0).asin();
        let half_pi = std::f32::consts::FRAC_PI_2;
        let half_h = SKY_VIEW_HEIGHT / 2;
        let (py, j0) = if lat < lat_horiz {
            let denom = (half_pi + lat_horiz).max(1.0e-6);
            let s = ((lat_horiz - lat) / denom).clamp(0.0, 1.0).sqrt();
            let py = (1.0 - s) * (half_h - 1) as f32;
            (py, (py.floor() as u32).min(half_h - 2))
        } else {
            let denom = (half_pi - lat_horiz).max(1.0e-6);
            let s = ((lat - lat_horiz) / denom).clamp(0.0, 1.0).sqrt();
            let py = half_h as f32 + s * (half_h - 1) as f32;
            (py, (py.floor() as u32).clamp(half_h, SKY_VIEW_HEIGHT - 2))
        };
        let fy = (py - j0 as f32).clamp(0.0, 1.0);
        let mut az = d[0].atan2(d[1]);
        if az < 0.0 {
            az += std::f32::consts::TAU;
        }
        let u = (az / std::f32::consts::TAU).clamp(0.0, 1.0);
        let px = u * (SKY_VIEW_WIDTH - 1) as f32;
        let i0 = (px.floor() as u32).min(SKY_VIEW_WIDTH - 2);
        let fx = (px - i0 as f32).clamp(0.0, 1.0);
        let at = |i: u32, j: u32| self.texels[(j * SKY_VIEW_WIDTH + i) as usize];
        let c00 = at(i0, j0);
        let c10 = at(i0 + 1, j0);
        let c01 = at(i0, j0 + 1);
        let c11 = at(i0 + 1, j0 + 1);
        std::array::from_fn(|k| {
            let top = c00[k] * (1.0 - fx) + c10[k] * fx;
            let bot = c01[k] * (1.0 - fx) + c11[k] * fx;
            top * (1.0 - fy) + bot * fy
        })
    }

    /// Total horizontal photopic illuminance (lux) at `observer_height_m` combining direct beams
    /// (`TransmittanceLut` with solar-disc penumbra), the upper-hemisphere diffuse sky dome
    /// (`self`, scaled by `sun_normal_lux`), and the transmitted [`crate::sky::NightSky`] emission
    /// dome (`TASK-S21-31`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn horizontal_illuminance_lux(
        &self,
        transmittance: &TransmittanceLut,
        atm: &Atmosphere,
        observer_height_m: f32,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
        night_sky: &crate::sky::NightSky,
        photometry: crate::photometry::Photometry,
    ) -> f64 {
        use crate::photometry::LUMA;

        const N_MU: usize = 32;
        const N_AZ: usize = 48;

        let luma_rgb = |c: [f32; 3]| -> f64 {
            f64::from(c[0]) * f64::from(LUMA[0])
                + f64::from(c[1]) * f64::from(LUMA[1])
                + f64::from(c[2]) * f64::from(LUMA[2])
        };

        let sun = normalise3_f32(sun_direction);
        let moon = normalise3_f32(moon_direction);
        let ground_r = atm.ground_radius_m as f32;
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);

        // 1. Direct horizontal illuminance from Sun + optional Moon.
        let mut e_direct = 0.0_f64;
        if sun[2] > 0.0 {
            let t_sun = transmittance.sample_sun_penumbra(atm, h0, sun[2]);
            e_direct += photometry.sun_normal_lux * f64::from(sun[2]) * luma_rgb(t_sun);
        }
        if moon[2] > 0.0
            && moon_irradiance_over_sun[0].max(moon_irradiance_over_sun[1]).max(moon_irradiance_over_sun[2])
                > 0.0
        {
            let t_moon = transmittance.sample_sun_penumbra(atm, h0, moon[2]);
            let moon_rgb = [
                t_moon[0] * moon_irradiance_over_sun[0],
                t_moon[1] * moon_irradiance_over_sun[1],
                t_moon[2] * moon_irradiance_over_sun[2],
            ];
            e_direct += photometry.sun_normal_lux * f64::from(moon[2]) * luma_rgb(moon_rgb);
        }

        // 2. Cosine-weighted upper-hemisphere diffuse sky + night-sky emission integral.
        let mut sky_luma_mean = 0.0_f64;
        let mut night_luma_mean = 0.0_f64;
        for imu in 0..N_MU {
            let mu = (imu as f32 + 0.5) / N_MU as f32;
            let cos_w = 2.0 * f64::from(mu) / N_MU as f64;
            let st = (1.0 - mu * mu).max(0.0).sqrt();
            let t_dir = transmittance.sample(atm, h0, mu);
            let night_rgb = night_sky.sample_atmo_exit(ground_r, h0, mu, t_dir, photometry);
            night_luma_mean += cos_w * luma_rgb(night_rgb);

            let mut az_sum = 0.0_f64;
            for iaz in 0..N_AZ {
                let az = std::f32::consts::TAU * ((iaz as f32 + 0.5) / N_AZ as f32);
                let dir = [st * az.sin(), st * az.cos(), mu];
                let rad_sr = self.sample(atm, h0, dir);
                let rad_uw = [
                    rad_sr[0] * std::f32::consts::PI,
                    rad_sr[1] * std::f32::consts::PI,
                    rad_sr[2] * std::f32::consts::PI,
                ];
                az_sum += luma_rgb(rad_uw);
            }
            sky_luma_mean += cos_w * (az_sum / N_AZ as f64);
        }

        e_direct + photometry.sun_normal_lux * sky_luma_mean + photometry.unit_white_lux * night_luma_mean
    }

    /// Cosine-weighted upper-hemisphere diffuse sky irradiance `[R, G, B]` in photometric unit
    /// whites (`1.0 = E_sun / π`, including sky scattering plus transmitted [`crate::sky::NightSky`]
    /// emission) at `observer_height_m`.
    #[must_use]
    pub fn sky_diffuse_irradiance_unit_whites(
        &self,
        transmittance: &TransmittanceLut,
        atm: &Atmosphere,
        observer_height_m: f32,
        night_sky: &crate::sky::NightSky,
        photometry: crate::photometry::Photometry,
    ) -> [f32; 3] {
        const N_MU: usize = 32;
        const N_AZ: usize = 48;
        let h_atm = (atm.top_radius_m - atm.ground_radius_m) as f32;
        let h0 = observer_height_m.clamp(0.5, h_atm - 0.5);
        let ground_r = atm.ground_radius_m as f32;
        let scale_sun = photometry.sun_normal_lux / photometry.unit_white_lux;

        let mut acc = [0.0_f64; 3];
        for imu in 0..N_MU {
            let mu = (imu as f32 + 0.5) / N_MU as f32;
            let cos_w = 2.0 * f64::from(mu) / (N_MU as f64);
            let st = (1.0 - mu * mu).max(0.0).sqrt();
            let t_dir = transmittance.sample(atm, h0, mu);
            let night_rgb = night_sky.sample_atmo_exit(ground_r, h0, mu, t_dir, photometry);
            let mut az_sum = [0.0_f64; 3];
            for iaz in 0..N_AZ {
                let az = std::f32::consts::TAU * ((iaz as f32 + 0.5) / N_AZ as f32);
                let dir = [st * az.sin(), st * az.cos(), mu];
                let rad_sr = self.sample(atm, h0, dir);
                for c in 0..3 {
                    az_sum[c] += f64::from(rad_sr[c] * std::f32::consts::PI);
                }
            }
            for c in 0..3 {
                acc[c] += cos_w * (scale_sun * (az_sum[c] / (N_AZ as f64)) + f64::from(night_rgb[c]));
            }
        }
        [acc[0] as f32, acc[1] as f32, acc[2] as f32]
    }
}

// ===============================================================================================
// 4. Aerial-Perspective 3-D LUT (32 x 32 x 32, Hillaire 2020 §5.4)
// ===============================================================================================

/// The `32 × 32 × 32` aerial-perspective froxel volume (`RGB` = in-scattered radiance `L / E_sun`
/// in `sr⁻¹`, `A` = mean RGB transmittance `(T_r + T_g + T_b) / 3`).
///
/// Indexed `[((z * 32) + y) * 32 + x]`, with slice `z ∈ 0..32` ending at exponentially spaced
/// distance `min_d · (max_distance_m / min_d)^(z / 31)` from `1 m` to `max_distance_m`
/// (`TASK-S21-29`, `docs/research/atmosphere.md` §4.5).
#[derive(Clone, Debug, PartialEq)]
pub struct AerialPerspectiveLut {
    /// `32 × 32 × 32 = 32 768` RGBA `f32` froxels.
    pub texels: Vec<[f32; 4]>,
    /// Distance of the final slice `z = 31`, metres.
    pub max_distance_m: f32,
}

impl AerialPerspectiveLut {
    /// End distance (metres) of exponential froxel slice `iz ∈ 0..AERIAL_SIDE` for far range
    /// `max_distance_m`.
    #[inline]
    #[must_use]
    pub fn slice_distance_m(iz: u32, max_distance_m: f32) -> f32 {
        let max_d = max_distance_m.max(1.0);
        let min_d = AERIAL_MIN_DISTANCE_M.min(max_d * 0.5);
        let log_ratio = (max_d / min_d).ln();
        let s_frac = iz.min(AERIAL_SIDE - 1) as f32 / (AERIAL_SIDE - 1) as f32;
        min_d * (log_ratio * s_frac).exp()
    }

    /// Builds the `32 × 32 × 32` aerial-perspective volume on the CPU in `f32` (twin of `cs_aerial`),
    /// marching one prefix ray per `(x, y)` column across all 32 exponentially spaced depth slices.
    #[must_use]
    pub fn build(
        atm: &Atmosphere,
        transmittance: &TransmittanceLut,
        multi_scatter: &MultiScatteringLut,
        camera: &AerialCamera,
        sun_direction: [f32; 3],
    ) -> Self {
        Self::build_with_lights(
            atm,
            transmittance,
            multi_scatter,
            camera,
            sun_direction,
            [0.0, 0.0, -1.0],
            [0.0; 3],
        )
    }

    /// [`Self::build`] with an optional second directional light (the Moon, `atmosphere.md` §5.2).
    #[must_use]
    pub fn build_with_lights(
        atm: &Atmosphere,
        transmittance: &TransmittanceLut,
        multi_scatter: &MultiScatteringLut,
        camera: &AerialCamera,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
    ) -> Self {
        let m = MediumF32::of(atm);
        let sun = normalise3_f32(sun_direction);
        let moon = normalise3_f32(moon_direction);
        let has_moon =
            moon_irradiance_over_sun[0].max(moon_irradiance_over_sun[1]).max(moon_irradiance_over_sun[2])
                > 0.0;
        let h0 = camera.observer_height_m.clamp(0.5, m.h_atm - 0.5);
        let r0 = m.ground_r + h0;
        let max_d = camera.max_distance_m.max(1.0);
        let min_d = AERIAL_MIN_DISTANCE_M.min(max_d * 0.5);
        let log_ratio = (max_d / min_d).ln();
        let side = AERIAL_SIDE;
        let mut texels = vec![[0.0_f32; 4]; (side * side * side) as usize];

        for iy in 0..side {
            let v = (iy as f32 + 0.5) / side as f32;
            for ix in 0..side {
                let u = (ix as f32 + 0.5) / side as f32;
                let dir = camera.ray_direction(u, v);
                // Surface aerial perspective is evaluated only at drawn geometry of known camera
                // distance `d`: cap only at the top of the atmosphere (never at the nominal smooth
                // `R_g` sphere, which would truncate downward isometric rays on `Patch` worlds or
                // valleys at a few metres while `altitude_along_ray_f32` already clamps `h >= 0`).
                let ray_cap = ray_top_distance_f32(m.ground_r, m.top_r, h0, dir[2]);

                let cos_theta = dot3_f32(dir, sun);
                let pr = phase_rayleigh_f32(cos_theta);
                let pm = phase_cornette_shanks_f32(cos_theta, m.mie_g);
                let (pr_m, pm_m) = if has_moon {
                    let cm = dot3_f32(dir, moon);
                    (phase_rayleigh_f32(cm), phase_cornette_shanks_f32(cm, m.mie_g))
                } else {
                    (0.0, 0.0)
                };

                let mut t_prefix = [1.0_f32; 3];
                let mut inscatter = [0.0_f32; 3];
                let mut prev_d = 0.0_f32;

                for iz in 0..side {
                    let s_frac = iz as f32 / (side - 1) as f32;
                    let slice_end = (min_d * (log_ratio * s_frac).exp()).min(ray_cap);
                    if slice_end > prev_d {
                        let seg = slice_end - prev_d;
                        let dt = seg / AERIAL_SUBSTEPS_PER_SLICE as f32;
                        for sub in 0..AERIAL_SUBSTEPS_PER_SLICE {
                            let t = prev_d + (sub as f32 + 0.5) * dt;
                            let h = altitude_along_ray_f32(m.ground_r, h0, dir[2], t);
                            let rt = m.ground_r + h;
                            let px = t * dir[0];
                            let py = t * dir[1];
                            let pz = r0 + t * dir[2];
                            let mu_s_t = ((px * sun[0] + py * sun[1] + pz * sun[2]) / rt).clamp(-1.0, 1.0);
                            let t_sun = transmittance.sample_sun_penumbra_with(&m, h, mu_s_t);
                            let psi = multi_scatter.sample_raw(m.h_atm, h, mu_s_t);
                            let (sr, sm, ext) = m.sample_medium(h);

                            let (t_moon, psi_moon) = if has_moon {
                                let mu_m_t =
                                    ((px * moon[0] + py * moon[1] + pz * moon[2]) / rt).clamp(-1.0, 1.0);
                                (
                                    transmittance.sample_sun_penumbra_with(&m, h, mu_m_t),
                                    multi_scatter.sample_raw(m.h_atm, h, mu_m_t),
                                )
                            } else {
                                ([0.0; 3], [0.0; 3])
                            };

                            for c in 0..3 {
                                let tr = (-ext[c] * dt).exp();
                                let sint = if ext[c] > 1.0e-12 { (1.0 - tr) / ext[c] } else { dt };
                                let mut source =
                                    (sr[c] * pr + sm[c] * pm) * t_sun[c] + (sr[c] + sm[c]) * psi[c];
                                if has_moon {
                                    let moon_src = (sr[c] * pr_m + sm[c] * pm_m) * t_moon[c]
                                        + (sr[c] + sm[c]) * psi_moon[c];
                                    source += moon_irradiance_over_sun[c] * moon_src;
                                }
                                inscatter[c] += t_prefix[c] * source * sint;
                                t_prefix[c] *= tr;
                            }
                        }
                        prev_d = slice_end;
                    }
                    let mean_t = (t_prefix[0] + t_prefix[1] + t_prefix[2]) / 3.0;
                    let idx = ((iz * side + iy) * side + ix) as usize;
                    texels[idx] = [inscatter[0], inscatter[1], inscatter[2], mean_t];
                }
            }
        }
        Self { texels, max_distance_m: max_d }
    }

    /// Trilinear lookup at viewport `(u, v) ∈ [0, 1]²` and world `distance_m` (`>= 0`), fading
    /// cleanly to `[0, 0, 0, 1]` between `distance_m = 0` and the first slice `z = 0` (`1 m`).
    #[must_use]
    pub fn sample(&self, u: f32, v: f32, distance_m: f32) -> [f32; 4] {
        let side = AERIAL_SIDE;
        let px = (u.clamp(0.0, 1.0) * side as f32 - 0.5).clamp(0.0, (side - 1) as f32);
        let py = (v.clamp(0.0, 1.0) * side as f32 - 0.5).clamp(0.0, (side - 1) as f32);
        let max_d = self.max_distance_m.max(1.0);
        let min_d = AERIAL_MIN_DISTANCE_M.min(max_d * 0.5);
        let d = distance_m.max(0.0);

        let i0 = (px.floor() as u32).min(side - 2);
        let j0 = (py.floor() as u32).min(side - 2);
        let fx = (px - i0 as f32).clamp(0.0, 1.0);
        let fy = (py - j0 as f32).clamp(0.0, 1.0);

        let bilerp_slice = |iz: u32| -> [f32; 4] {
            let at = |ix: u32, iy: u32| self.texels[((iz * side + iy) * side + ix) as usize];
            let c00 = at(i0, j0);
            let c10 = at(i0 + 1, j0);
            let c01 = at(i0, j0 + 1);
            let c11 = at(i0 + 1, j0 + 1);
            std::array::from_fn(|k| {
                let top = c00[k] * (1.0 - fx) + c10[k] * fx;
                let bot = c01[k] * (1.0 - fx) + c11[k] * fx;
                top * (1.0 - fy) + bot * fy
            })
        };

        if d <= min_d {
            let s0 = bilerp_slice(0);
            let fz = (d / min_d.max(1.0e-6)).clamp(0.0, 1.0);
            [s0[0] * fz, s0[1] * fz, s0[2] * fz, 1.0 + (s0[3] - 1.0) * fz]
        } else {
            let inv_log = 1.0 / (max_d / min_d).ln().max(1.0e-6);
            let pz = ((d / min_d).ln() * inv_log * (side - 1) as f32).clamp(0.0, (side - 1) as f32);
            let k0 = (pz.floor() as u32).min(side - 2);
            let fz = (pz - k0 as f32).clamp(0.0, 1.0);
            let a = bilerp_slice(k0);
            let b = bilerp_slice(k0 + 1);
            std::array::from_fn(|c| a[c] * (1.0 - fz) + b[c] * fz)
        }
    }
}

/// All four CPU `f32` atmosphere lookup tables built together from one [`Atmosphere`], camera and
/// sun direction.
#[derive(Clone, Debug, PartialEq)]
pub struct AtmosphereLuts {
    /// `256 × 64` transmittance to the top of the atmosphere.
    pub transmittance: TransmittanceLut,
    /// `32 × 32` isotropic multiple-scattering transfer function `Ψ_ms`.
    pub multi_scatter: MultiScatteringLut,
    /// `200 × 100` horizon-concentrated sky-view dome.
    pub sky_view: SkyViewLut,
    /// `32 × 32 × 32` camera-aligned aerial-perspective froxel volume.
    pub aerial_perspective: AerialPerspectiveLut,
}

impl AtmosphereLuts {
    /// Builds all four `f32` lookup tables in dependency order: transmittance, multiple scattering,
    /// sky-view and aerial perspective.
    #[must_use]
    pub fn build(atm: &Atmosphere, camera: &AerialCamera, sun_direction: [f32; 3]) -> Self {
        Self::build_with_lights(atm, camera, sun_direction, [0.0, 0.0, -1.0], [0.0; 3])
    }

    /// [`Self::build`] with an optional second directional light (the Moon, `atmosphere.md` §5.2).
    #[must_use]
    pub fn build_with_lights(
        atm: &Atmosphere,
        camera: &AerialCamera,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
    ) -> Self {
        let transmittance = TransmittanceLut::build(atm);
        let multi_scatter = MultiScatteringLut::build(atm, &transmittance);
        let sky_view = SkyViewLut::build_with_lights(
            atm,
            &transmittance,
            &multi_scatter,
            camera.observer_height_m,
            sun_direction,
            moon_direction,
            moon_irradiance_over_sun,
        );
        let aerial_perspective = AerialPerspectiveLut::build_with_lights(
            atm,
            &transmittance,
            &multi_scatter,
            camera,
            sun_direction,
            moon_direction,
            moon_irradiance_over_sun,
        );
        Self { transmittance, multi_scatter, sky_view, aerial_perspective }
    }

    /// Total horizontal photopic illuminance (lux) at `observer_height_m`: direct solar and lunar
    /// beams through [`TransmittanceLut`] (with solar-disc penumbra), the upper-hemisphere diffuse
    /// integral of [`SkyViewLut`] (`sun_normal_lux`), and the transmitted [`crate::sky::NightSky`]
    /// emission dome (`unit_white_lux`, `TASK-S21-31`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn horizontal_illuminance_lux(
        &self,
        atm: &Atmosphere,
        observer_height_m: f32,
        sun_direction: [f32; 3],
        moon_direction: [f32; 3],
        moon_irradiance_over_sun: [f32; 3],
        night_sky: &crate::sky::NightSky,
        photometry: crate::photometry::Photometry,
    ) -> f64 {
        self.sky_view.horizontal_illuminance_lux(
            &self.transmittance,
            atm,
            observer_height_m,
            sun_direction,
            moon_direction,
            moon_irradiance_over_sun,
            night_sky,
            photometry,
        )
    }
}

#[cfg(test)]
mod tests;
