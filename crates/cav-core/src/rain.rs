//! Marshall–Palmer drop-size distribution, rain optical extinction, raindrop kinematics,
//! spectral Mie/Airy rainbow phase LUT, and the shared physical [`RainSource`] descriptor
//! (`TASK-S21-39`, `docs/research/atmosphere.md` §7, §11.3).
//!
//! ## Single source of truth
//! [`RainSource`] is shared across rendering (`cav-render`), scene weather (`cav-sim`), and
//! spatial audio (`cav-audio`), so visual rain extinction, screen-space streak kinematics, ground
//! wetness, and rain sound synthesis always read the same rainfall rate `R` (`mm/h`), drop-size
//! distribution `N(D)`, and surface wetness.
//!
//! ## Arithmetic and units
//! - All lengths in metres (`m`), speeds in `m/s`, rainfall rate in `mm/h`, extinction in `m⁻¹`.
//! - Portable `f64` transcendental helpers ([`crate::portable::ln`], [`crate::portable::exp`])
//!   ensure bit-identical values across native targets and `wasm32-unknown-unknown`.

use std::f64::consts::PI;

use crate::portable;

/// Marshall–Palmer (1948) intercept parameter `N_0 = 8 × 10³ m⁻³ mm⁻¹ = 8 × 10⁶ m⁻⁴` in SI.
pub const MARSHALL_PALMER_N0_M4: f64 = 8.0e6;

/// Marshall–Palmer (1948) slope coefficient `4.1 mm⁻¹ = 4 100 m⁻¹` in `Λ = 4 100 R^(−0.21) m⁻¹`.
pub const MARSHALL_PALMER_LAMBDA_COEFF_M1: f64 = 4_100.0;

/// Marshall–Palmer (1948) rainfall-rate exponent `−0.21` in `Λ(R)`.
pub const MARSHALL_PALMER_LAMBDA_EXP: f64 = -0.21;

/// Minimum physical raindrop diameter, metres (`0.1 mm`; smaller drops are cloud/drizzle).
pub const MIN_RAINDROP_DIAMETER_M: f64 = 1.0e-4;

/// Maximum stable raindrop diameter before aerodynamic breakup, metres (`6.0 mm`).
pub const MAX_RAINDROP_DIAMETER_M: f64 = 6.0e-3;

/// Geometric-optics extinction efficiency `Q_ext = 2.0` for raindrops (`π D / λ >> 1`,
/// extinction paradox: diffraction + geometric cross section).
pub const RAINDROP_Q_EXT: f64 = 2.0;

/// Single-scattering albedo of liquid water raindrops at visible wavelengths (`0.999`).
pub const RAIN_SINGLE_SCATTER_ALBEDO: f64 = 0.999;

/// Effective Mie forward-scattering asymmetry `g` for raindrops (`0.85`).
pub const RAIN_MIE_ANISOTROPY_G: f64 = 0.85;

/// Default exponential scale height of the precipitating rain column below storm clouds, metres
/// (`1 500 m`).
pub const RAIN_SCALE_HEIGHT_M: f64 = 1_500.0;

/// Liquid water mass density, `kg/m³` (`1 000 kg/m³`).
pub const WATER_DENSITY_KG_M3: f64 = 1_000.0;

/// Number of quadrature bins across `[MIN_RAINDROP_DIAMETER_M, MAX_RAINDROP_DIAMETER_M]`.
const DSD_QUADRATURE_BINS: usize = 256;

/// Number of angular knots in [`RainbowPhaseLut`] (`128` entries covering `36°..=56°` antisolar
/// angle).
pub const RAINBOW_LUT_LEN: usize = 128;

/// Minimum antisolar angle covered by [`RainbowPhaseLut`], degrees (`36.0°`).
pub const RAINBOW_MIN_ANGLE_DEG: f32 = 36.0;

/// Maximum antisolar angle covered by [`RainbowPhaseLut`], degrees (`56.0°`).
pub const RAINBOW_MAX_ANGLE_DEG: f32 = 56.0;

/// Apparent angular radius of the Sun used to convolve the Airy rainbow spectrum, radians
/// (`0.266°`).
const SOLAR_HALF_ANGLE_RAD: f64 = 0.004_65;

/// Test-only failing controls for Marshall–Palmer rain extinction (`RAIN-1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RainExtinctionControl {
    /// Physical geometric-optics extinction (`Q_ext = 2.0`, Marshall–Palmer `N(D)`).
    #[default]
    None,
    /// Paired failing control: omits the extinction paradox factor of 2 (`Q_ext = 1.0`),
    /// under-predicting Marshall–Palmer extinction by `50 % > 15 %`.
    OmitExtinctionParadox,
    /// Paired failing control: ignores rainfall rate and returns `0.0 m⁻¹` rain extinction.
    FixedClearAerosol,
}

/// Portable `x^p` for positive finite `x` via [`portable::ln`] and [`portable::exp`].
#[inline]
fn portable_pow(x: f64, p: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    portable::exp(p * portable::ln(x))
}

/// Marshall–Palmer (1948) slope parameter `Λ(R) = 4 100 R^(−0.21)` in `m⁻¹` for rainfall rate
/// `rate_mm_h` (`mm/h`). Returns `f64::INFINITY` when `rate_mm_h <= 0.0` or non-finite.
#[must_use]
pub fn marshall_palmer_lambda_per_m(rate_mm_h: f64) -> f64 {
    if !(rate_mm_h.is_finite() && rate_mm_h > 0.0) {
        return f64::INFINITY;
    }
    MARSHALL_PALMER_LAMBDA_COEFF_M1 * portable_pow(rate_mm_h, MARSHALL_PALMER_LAMBDA_EXP)
}

/// Marshall–Palmer (1948) drop-size number density `N(D) = N_0 exp(−Λ D)` (`m⁻⁴`) at drop
/// diameter `diameter_m` (`m`) and rainfall rate `rate_mm_h` (`mm/h`).
#[must_use]
pub fn marshall_palmer_nd(diameter_m: f64, rate_mm_h: f64) -> f64 {
    if !(diameter_m.is_finite() && diameter_m >= 0.0 && rate_mm_h.is_finite() && rate_mm_h > 0.0) {
        return 0.0;
    }
    let lambda = marshall_palmer_lambda_per_m(rate_mm_h);
    let arg = -lambda * diameter_m;
    if arg <= -700.0 { 0.0 } else { MARSHALL_PALMER_N0_M4 * portable::exp(arg) }
}

/// Closed-form infinite-domain Marshall–Palmer optical extinction `π N_0 / Λ³` (`m⁻¹`, using
/// `Q_ext = 2.0`), equal to `≈ 3.6466 × 10⁻⁴ R^(0.63) m⁻¹`.
#[must_use]
pub fn marshall_palmer_extinction_analytic_per_m(rate_mm_h: f64) -> f64 {
    if !(rate_mm_h.is_finite() && rate_mm_h > 0.0) {
        return 0.0;
    }
    let lambda = marshall_palmer_lambda_per_m(rate_mm_h);
    (PI * MARSHALL_PALMER_N0_M4) / (lambda * lambda * lambda)
}

/// Numerical quadrature of optical extinction `σ_ext,rain(R)` (`m⁻¹`) over physical raindrop
/// diameters `D ∈ [0.1 mm, 6.0 mm]` from the Marshall–Palmer drop-size distribution `N(D)`.
#[must_use]
pub fn marshall_palmer_extinction_per_m(rate_mm_h: f64) -> f64 {
    marshall_palmer_extinction_with_control(rate_mm_h, RainExtinctionControl::None)
}

/// [`marshall_palmer_extinction_per_m`] under test `control` (`OmitExtinctionParadox` uses
/// `Q_ext = 1.0`, `FixedClearAerosol` returns `0.0`).
#[must_use]
pub fn marshall_palmer_extinction_with_control(rate_mm_h: f64, control: RainExtinctionControl) -> f64 {
    if !(rate_mm_h.is_finite() && rate_mm_h > 0.0) || control == RainExtinctionControl::FixedClearAerosol {
        return 0.0;
    }
    let q_ext = match control {
        RainExtinctionControl::None => RAINDROP_Q_EXT,
        RainExtinctionControl::OmitExtinctionParadox => 1.0,
        RainExtinctionControl::FixedClearAerosol => 0.0,
    };
    let d_min = MIN_RAINDROP_DIAMETER_M;
    let d_max = MAX_RAINDROP_DIAMETER_M;
    let step = (d_max - d_min) / (DSD_QUADRATURE_BINS as f64);
    let mut sum = 0.0;
    for i in 0..DSD_QUADRATURE_BINS {
        let d = d_min + (i as f64 + 0.5) * step;
        let area = 0.25 * PI * d * d;
        sum += q_ext * area * marshall_palmer_nd(d, rate_mm_h) * step;
    }
    sum
}

/// Median volume diameter `D_0 = 3.67 / Λ(R)` (metres) of a Marshall–Palmer raindrop spectrum.
#[must_use]
pub fn median_volume_diameter_m(rate_mm_h: f64) -> f64 {
    if !(rate_mm_h.is_finite() && rate_mm_h > 0.0) {
        return 0.0;
    }
    let d0 = 3.67 / marshall_palmer_lambda_per_m(rate_mm_h);
    d0.clamp(MIN_RAINDROP_DIAMETER_M, MAX_RAINDROP_DIAMETER_M)
}

/// Terminal fall speed `v_t(D)` (`m/s`) of a raindrop of diameter `diameter_m` (`m`) in standard
/// sea-level air (Atlas, Srivastava & Sekhon 1973: `9.65 − 10.3 exp(−600 D)`).
#[must_use]
pub fn raindrop_terminal_speed_m_s(diameter_m: f64) -> f64 {
    if !(diameter_m.is_finite() && diameter_m > 0.0) {
        return 0.0;
    }
    let arg = (-600.0 * diameter_m).clamp(-700.0, 0.0);
    (9.65 - 10.3 * portable::exp(arg)).clamp(0.5, 9.5)
}

/// Liquid water content `M(R)` (`kg/m³`) integrated from the Marshall–Palmer distribution over
/// `[MIN_RAINDROP_DIAMETER_M, MAX_RAINDROP_DIAMETER_M]`.
#[must_use]
pub fn marshall_palmer_liquid_water_kg_m3(rate_mm_h: f64) -> f64 {
    if !(rate_mm_h.is_finite() && rate_mm_h > 0.0) {
        return 0.0;
    }
    let d_min = MIN_RAINDROP_DIAMETER_M;
    let d_max = MAX_RAINDROP_DIAMETER_M;
    let step = (d_max - d_min) / (DSD_QUADRATURE_BINS as f64);
    let mut sum = 0.0;
    for i in 0..DSD_QUADRATURE_BINS {
        let d = d_min + (i as f64 + 0.5) * step;
        let vol = (PI / 6.0) * d * d * d;
        sum += WATER_DENSITY_KG_M3 * vol * marshall_palmer_nd(d, rate_mm_h) * step;
    }
    sum
}

/// Kinetic energy impact flux `P_kin = ∫ (1/2) ρ_w (π/6) D³ v_t(D)³ N(D) dD` (`W/m²`) and drop
/// impact rate `N_imp = ∫ v_t(D) N(D) dD` (`m⁻² s⁻¹`) from the Marshall–Palmer drop-size
/// distribution, shared between visual rainfall and acoustic rain synthesis.
#[must_use]
pub fn marshall_palmer_impact_flux(rate_mm_h: f64) -> (f64, f64) {
    if !(rate_mm_h.is_finite() && rate_mm_h > 0.0) {
        return (0.0, 0.0);
    }
    let d_min = MIN_RAINDROP_DIAMETER_M;
    let d_max = MAX_RAINDROP_DIAMETER_M;
    let step = (d_max - d_min) / (DSD_QUADRATURE_BINS as f64);
    let mut kin_w_m2 = 0.0;
    let mut count_m2_s = 0.0;
    for i in 0..DSD_QUADRATURE_BINS {
        let d = d_min + (i as f64 + 0.5) * step;
        let nd = marshall_palmer_nd(d, rate_mm_h);
        let vt = raindrop_terminal_speed_m_s(d);
        let mass = WATER_DENSITY_KG_M3 * (PI / 6.0) * d * d * d;
        kin_w_m2 += 0.5 * mass * vt * vt * vt * nd * step;
        count_m2_s += vt * nd * step;
    }
    (kin_w_m2, count_m2_s)
}

/// Single shared physical rain source read by `cav-sim`, `cav-render`, and `cav-audio`
/// (`TASK-S21-39`, `docs/research/atmosphere.md` §7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RainSource {
    /// Liquid-equivalent precipitation rate `R`, `mm/h` (`0.0` = dry air).
    pub precipitation_mm_h: f64,
    /// Dimensionless ground wetness fraction in `[0, 1]`.
    pub ground_wetness: f64,
    /// Horizontal mean wind vector `[east, north]` at `10 m` reference height, `m/s`.
    pub wind_east_north_m_s: [f64; 2],
    /// Whether the optional spectral Mie/Airy rainbow is enabled when sunlight illuminates rain.
    pub rainbow: bool,
    /// Effective exponential scale height of the rain column below cloud base, `m`.
    pub rain_scale_height_m: f64,
}

impl Default for RainSource {
    fn default() -> Self {
        Self::DRY
    }
}

impl RainSource {
    /// Dry, calm air (`precipitation_mm_h = 0.0`, `ground_wetness = 0.0`).
    pub const DRY: Self = Self {
        precipitation_mm_h: 0.0,
        ground_wetness: 0.0,
        wind_east_north_m_s: [0.0, 0.0],
        rainbow: false,
        rain_scale_height_m: RAIN_SCALE_HEIGHT_M,
    };

    /// Constructs a [`RainSource`] clamping parameters to physical domains.
    #[must_use]
    pub fn new(
        precipitation_mm_h: f64,
        ground_wetness: f64,
        wind_east_north_m_s: [f64; 2],
        rainbow: bool,
        rain_scale_height_m: f64,
    ) -> Self {
        Self {
            precipitation_mm_h: if precipitation_mm_h.is_finite() {
                precipitation_mm_h.max(0.0)
            } else {
                0.0
            },
            ground_wetness: if ground_wetness.is_finite() { ground_wetness.clamp(0.0, 1.0) } else { 0.0 },
            wind_east_north_m_s: [
                if wind_east_north_m_s[0].is_finite() { wind_east_north_m_s[0] } else { 0.0 },
                if wind_east_north_m_s[1].is_finite() { wind_east_north_m_s[1] } else { 0.0 },
            ],
            rainbow,
            rain_scale_height_m: if rain_scale_height_m.is_finite() && rain_scale_height_m > 1.0 {
                rain_scale_height_m
            } else {
                RAIN_SCALE_HEIGHT_M
            },
        }
    }

    /// Whether precipitation is active (`precipitation_mm_h > 0.0`).
    #[must_use]
    pub fn is_raining(&self) -> bool {
        self.precipitation_mm_h > 0.0
    }

    /// Optical extinction coefficient `σ_ext,rain` (`m⁻¹`) from the Marshall–Palmer drop-size
    /// distribution (`0.0` when `precipitation_mm_h <= 0.0`).
    #[must_use]
    pub fn extinction_per_m(&self) -> f64 {
        marshall_palmer_extinction_per_m(self.precipitation_mm_h)
    }

    /// Median volume raindrop diameter `D_0` (`m`) (`0.0` when dry).
    #[must_use]
    pub fn median_diameter_m(&self) -> f64 {
        median_volume_diameter_m(self.precipitation_mm_h)
    }

    /// Representative terminal fall speed `v_t(D_0)` (`m/s`) (`0.0` when dry).
    #[must_use]
    pub fn fall_speed_m_s(&self) -> f64 {
        if self.precipitation_mm_h <= 0.0 {
            0.0
        } else {
            raindrop_terminal_speed_m_s(self.median_diameter_m())
        }
    }

    /// 3-D velocity vector `[vx, vy, vz]` (`m/s`, `(east, north, up)`) of falling raindrops under
    /// `wind_east_north_m_s` and terminal fall speed (`0.0` when dry).
    #[must_use]
    pub fn drop_velocity_m_s(&self) -> [f64; 3] {
        if self.precipitation_mm_h <= 0.0 {
            return [0.0; 3];
        }
        [self.wind_east_north_m_s[0], self.wind_east_north_m_s[1], -self.fall_speed_m_s()]
    }

    /// Kinetic energy flux (`W/m²`) and drop impact count rate (`m⁻² s⁻¹`) from the
    /// Marshall–Palmer drop-size distribution.
    #[must_use]
    pub fn impact_flux(&self) -> (f64, f64) {
        marshall_palmer_impact_flux(self.precipitation_mm_h)
    }

    /// 8-octave audible acoustic power density (`W/m²` across `63 Hz … 8 kHz`) radiated by rain
    /// impact and splash on a surface of wetness `ground_wetness`, derived from the shared
    /// Marshall–Palmer impact flux (`[0.0; 8]` when `precipitation_mm_h <= 0.0`).
    #[must_use]
    pub fn acoustic_ear_flux_w_m2(&self) -> [f64; 8] {
        let (kin_w_m2, _) = self.impact_flux();
        if kin_w_m2 <= 0.0 {
            return [0.0; 8];
        }
        // Mechano-acoustic conversion efficiency for rain impact on rigid/wet surfaces (~1e-4),
        // distributed across 63 Hz..8 kHz with a high-frequency splash tilt when ground is wet.
        const MECH_TO_ACOUSTIC: f64 = 1.0e-4;
        const DRY_WEIGHTS: [f64; 8] = [0.02, 0.04, 0.08, 0.14, 0.22, 0.24, 0.16, 0.10];
        const WET_WEIGHTS: [f64; 8] = [0.01, 0.02, 0.05, 0.10, 0.18, 0.24, 0.22, 0.18];
        let total = kin_w_m2 * MECH_TO_ACOUSTIC;
        let wet_boost = 1.0 + 0.6 * self.ground_wetness;
        std::array::from_fn(|b| {
            let w = DRY_WEIGHTS[b] + (WET_WEIGHTS[b] - DRY_WEIGHTS[b]) * self.ground_wetness;
            total * wet_boost * w
        })
    }
}

// ===============================================================================================
// Spectral Airy / Mie Rainbow Phase LUT (`Sadeghi et al. 2012`, `atmosphere.md` §7, §11.3)
// ===============================================================================================

/// Liquid water refractive index `n(λ)` at `20 °C` over `380..720 nm` (Cauchy fit to Daimon &
/// Masumura 2007).
#[must_use]
pub fn water_refractive_index(wavelength_nm: f64) -> f64 {
    let um = (wavelength_nm * 1.0e-3).max(0.2);
    let u2 = um * um;
    1.3242 + 0.003_04 / u2 + 0.000_018 / (u2 * u2)
}

/// Evaluates Airy function `Ai(t)` accurately across `t ∈ (-∞, +∞)`.
#[must_use]
fn airy_ai(t: f64) -> f64 {
    const C1: f64 = 0.355_028_053_887_817_2; // Ai(0) = 1 / (3^(2/3) Gamma(2/3))
    const C2: f64 = 0.258_819_403_792_806_8; // -Ai'(0) = 1 / (3^(1/3) Gamma(1/3))

    if t.abs() <= 4.5 {
        // Convergent power series of y'' = t y: f(t) = sum a_k t^(3k), g(t) = sum b_k t^(3k+1).
        let t3 = t * t * t;
        let mut f_sum = 1.0;
        let mut f_term = 1.0;
        let mut g_sum = t;
        let mut g_term = t;
        for k in 1..20 {
            let kf = k as f64;
            f_term *= t3 / ((3.0 * kf - 1.0) * (3.0 * kf));
            g_term *= t3 / ((3.0 * kf) * (3.0 * kf + 1.0));
            f_sum += f_term;
            g_sum += g_term;
        }
        return C1 * f_sum - C2 * g_sum;
    }
    if t > 4.5 {
        let s = t.sqrt();
        let zeta = (2.0 / 3.0) * t * s;
        if zeta > 600.0 {
            return 0.0;
        }
        let c1 = 5.0 / (72.0 * zeta);
        let c2 = (5.0 * 11.0 * 7.0) / (2.0 * 72.0 * 72.0 * zeta * zeta);
        return (portable::exp(-zeta) / (2.0 * PI.sqrt() * s.sqrt())) * (1.0 - c1 + c2);
    }
    // Negative argument t = -x (x > 4.5): oscillatory lit/supernumerary side.
    let x = -t;
    let s = x.sqrt();
    let zeta = (2.0 / 3.0) * x * s;
    let phase = zeta + 0.25 * PI;
    let p_cos = 1.0 - 385.0 / (10_368.0 * zeta * zeta);
    let q_sin = 5.0 / (72.0 * zeta);
    let env = 1.0 / (PI.sqrt() * s.sqrt());
    env * (phase.sin() * p_cos - phase.cos() * q_sin)
}

/// Fresnel unpolarised intensity factor for order `p` (`2` = primary with 1 internal reflection,
/// `3` = secondary with 2 internal reflections) at Descartes incidence angle `i_c`.
fn rainbow_fresnel_weight(n: f64, i_c: f64, r_c: f64, p: u32) -> f64 {
    let cos_i = i_c.cos();
    let cos_r = r_c.cos();
    let rs = (cos_i - n * cos_r) / (cos_i + n * cos_r);
    let rp = (n * cos_i - cos_r) / (n * cos_i + cos_r);
    let refl_s = rs * rs;
    let refl_p = rp * rp;
    let t_s = 1.0 - refl_s;
    let t_p = 1.0 - refl_p;
    let k = (p - 1) as i32;
    0.5 * (t_s * t_s * refl_s.powi(k) + t_p * t_p * refl_p.powi(k))
}

/// Evaluates unnormalised Airy rainbow phase radiance at antisolar angle `theta_rad`, drop
/// diameter `diameter_m`, and wavelength `wavelength_nm` for primary (`p = 2`) and secondary
/// (`p = 3`) bows.
fn airy_bow_intensity(theta_rad: f64, diameter_m: f64, wavelength_nm: f64) -> f64 {
    let n = water_refractive_index(wavelength_nm);
    let lambda_m = wavelength_nm * 1.0e-9;
    let x = PI * diameter_m / lambda_m;

    // 1. Primary bow (p = 2): minimum deviation from antisolar axis at theta_c1 = 4 r_c - 2 i_c.
    let cos_i1 = ((n * n - 1.0) / 3.0).clamp(0.0, 1.0).sqrt();
    let i1 = cos_i1.acos();
    let r1 = (i1.sin() / n).clamp(-1.0, 1.0).asin();
    let theta_c1 = 4.0 * r1 - 2.0 * i1;
    let d2_theta1 = 1.5 * i1.tan(); // |theta''(i_c1)|
    let k_airy1 = (x * cos_i1 * (2.0 / d2_theta1).sqrt()).cbrt();
    let k_airy1 = k_airy1 * k_airy1; // (x cos i_c sqrt(2/|theta''|))^(2/3)
    // Bright side is inside primary bow (theta < theta_c1 -> z > 0 -> Ai(-z)).
    let z1 = k_airy1 * (theta_c1 - theta_rad);
    let ai1 = airy_ai(-z1);
    let w1 = rainbow_fresnel_weight(n, i1, r1, 2);
    // Taper Alexander's bright interior smoothly below theta_c1 - 3 deg so the LUT holds the bow
    // band cleanly without adding a flat haze pedestal across the whole hemisphere.
    let inner_fade = if theta_rad < theta_c1 {
        let d_in = (theta_c1 - theta_rad) / 0.06;
        1.0 / (1.0 + d_in * d_in)
    } else {
        1.0
    };
    // Airy caustic irradiance geometric prefactor: sin(i_c) cos(i_c)^(1/3) / (sin(theta_c) |theta''|^(2/3)).
    let geom1 = (i1.sin() * cos_i1.cbrt()) / (theta_c1.sin().max(1.0e-6) * (d2_theta1 * d2_theta1).cbrt());
    let i_primary = w1 * geom1 * x.cbrt() * ai1 * ai1 * inner_fade;

    // 2. Secondary bow (p = 3): minimum deviation from antisolar axis at theta_c2 = pi - (6 r_c - 2 i_c).
    let cos_i2 = ((n * n - 1.0) / 8.0).clamp(0.0, 1.0).sqrt();
    let i2 = cos_i2.acos();
    let r2 = (i2.sin() / n).clamp(-1.0, 1.0).asin();
    let theta_c2 = PI - (6.0 * r2 - 2.0 * i2);
    let d2_theta2 = (16.0 / 9.0) * i2.tan();
    let k_airy2 = (x * cos_i2 * (2.0 / d2_theta2).sqrt()).cbrt();
    let k_airy2 = k_airy2 * k_airy2;
    // Bright side of secondary bow is outside (theta > theta_c2 -> z > 0 -> Ai(-z)).
    let z2 = k_airy2 * (theta_rad - theta_c2);
    let ai2 = airy_ai(-z2);
    let w2 = rainbow_fresnel_weight(n, i2, r2, 3);
    let outer_fade = if theta_rad > theta_c2 {
        let d_out = (theta_rad - theta_c2) / 0.06;
        1.0 / (1.0 + d_out * d_out)
    } else {
        1.0
    };
    let geom2 = (i2.sin() * cos_i2.cbrt()) / (theta_c2.sin().max(1.0e-6) * (d2_theta2 * d2_theta2).cbrt());
    let i_secondary = w2 * geom2 * x.cbrt() * ai2 * ai2 * outer_fade;

    i_primary + i_secondary
}

/// Piecewise-Gaussian CIE 1931 2-degree colour-matching approximation (Wyman, Sloan & Shirley 2013
/// analytic fit) converting wavelength `lambda_nm` in `380..720 nm` to CIE `(X, Y, Z)`.
fn cie_1931_xyz(lambda_nm: f64) -> [f64; 3] {
    let g = |x: f64, mu: f64, s1: f64, s2: f64| -> f64 {
        let t = (x - mu) * if x < mu { s1 } else { s2 };
        let arg = -0.5 * t * t;
        if arg < -700.0 { 0.0 } else { portable::exp(arg) }
    };
    let x = 1.056 * g(lambda_nm, 599.8, 0.0264, 0.0323) + 0.362 * g(lambda_nm, 442.0, 0.0624, 0.0374)
        - 0.065 * g(lambda_nm, 501.1, 0.0490, 0.0382);
    let y = 0.821 * g(lambda_nm, 568.8, 0.0213, 0.0247) + 0.286 * g(lambda_nm, 530.9, 0.0613, 0.0322);
    let z = 1.217 * g(lambda_nm, 437.0, 0.0845, 0.0278) + 0.681 * g(lambda_nm, 459.0, 0.0385, 0.0725);
    [x.max(0.0), y.max(0.0), z.max(0.0)]
}

/// Converts CIE 1931 XYZ to linear sRGB (IEC 61966-2-1 D65 matrix, clamped to gamut `[0, ∞)`).
fn xyz_to_linear_srgb(xyz: [f64; 3]) -> [f64; 3] {
    let r = 3.240_454_2 * xyz[0] - 1.537_138_5 * xyz[1] - 0.498_531_4 * xyz[2];
    let g = -0.969_266_0 * xyz[0] + 1.876_010_8 * xyz[1] + 0.041_556_0 * xyz[2];
    let b = 0.055_643_4 * xyz[0] - 0.204_025_9 * xyz[1] + 1.057_225_2 * xyz[2];
    [r.max(0.0), g.max(0.0), b.max(0.0)]
}

/// Precomputed 128-knot `[R, G, B, 0.0]` Mie/Airy rainbow phase spectrum lookup table across
/// antisolar angles `36°..=56°` (`RAINBOW_MIN_ANGLE_DEG..=RAINBOW_MAX_ANGLE_DEG`), integrated over
/// Marshall–Palmer drop sizes `N(D)`, solar angular disc convolution (`±0.266°`), and CIE 1931
/// spectral colour matching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RainbowPhaseLut {
    /// Linear-sRGB rainbow phase spectrum `[r, g, b, 0.0]` normalised so primary bow peak
    /// luminance ≈ `1.0`.
    pub knots: [[f32; 4]; RAINBOW_LUT_LEN],
}

impl RainbowPhaseLut {
    /// Builds the spectral Airy/Mie rainbow phase table for rainfall rate `rate_mm_h` (`mm/h`,
    /// clamping `<= 0.0` to a reference `10.0 mm/h` drop-size distribution).
    #[must_use]
    pub fn build(rate_mm_h: f64) -> Self {
        let eff_rate = if rate_mm_h > 0.0 { rate_mm_h } else { 10.0 };
        // Representative Marshall-Palmer area-weighted drop sizes across [0.3 mm, 4.0 mm].
        const N_DIAM: usize = 8;
        let mut diam_m = [0.0_f64; N_DIAM];
        let mut diam_w = [0.0_f64; N_DIAM];
        let mut w_sum = 0.0;
        for (i, (dm, dw)) in diam_m.iter_mut().zip(diam_w.iter_mut()).enumerate() {
            let d = 0.0003 + (i as f64 + 0.5) * (0.0037 / N_DIAM as f64);
            let w = d * d * marshall_palmer_nd(d, eff_rate);
            *dm = d;
            *dw = w;
            w_sum += w;
        }
        if w_sum > 0.0 {
            for dw in &mut diam_w {
                *dw /= w_sum;
            }
        }

        // Solar disc 5-point Gauss-like convolution across [-SOLAR_HALF_ANGLE_RAD, +SOLAR_HALF_ANGLE_RAD].
        const SUN_OFF: [f64; 5] = [-0.85, -0.45, 0.0, 0.45, 0.85];
        const SUN_WT: [f64; 5] = [0.12, 0.23, 0.30, 0.23, 0.12];

        // 33 wavelengths 380..=700 nm (10 nm step), D65-like solar white balance.
        const N_LAM: usize = 33;
        let mut raw = [[0.0_f64; 3]; RAINBOW_LUT_LEN];
        let mut peak = 0.0_f64;

        for (idx, dst) in raw.iter_mut().enumerate() {
            let u = idx as f64 / (RAINBOW_LUT_LEN - 1) as f64;
            let deg = f64::from(RAINBOW_MIN_ANGLE_DEG)
                + u * f64::from(RAINBOW_MAX_ANGLE_DEG - RAINBOW_MIN_ANGLE_DEG);
            let theta0 = deg.to_radians();

            let mut xyz = [0.0_f64; 3];
            for l in 0..N_LAM {
                let lam = 380.0 + (l as f64) * 10.0;
                let cmf = cie_1931_xyz(lam);
                let mut bow_l = 0.0;
                for (di, &d) in diam_m.iter().enumerate() {
                    let mut sun_avg = 0.0;
                    for (&so, &sw) in SUN_OFF.iter().zip(SUN_WT.iter()) {
                        sun_avg += sw * airy_bow_intensity(theta0 + so * SOLAR_HALF_ANGLE_RAD, d, lam);
                    }
                    bow_l += diam_w[di] * sun_avg;
                }
                xyz[0] += cmf[0] * bow_l;
                xyz[1] += cmf[1] * bow_l;
                xyz[2] += cmf[2] * bow_l;
            }
            let rgb = xyz_to_linear_srgb(xyz);
            *dst = rgb;
            peak = peak.max(rgb[0]).max(rgb[1]).max(rgb[2]);
        }

        let inv_peak = if peak > 1.0e-12 { 1.0 / peak } else { 1.0 };
        let mut knots = [[0.0_f32; 4]; RAINBOW_LUT_LEN];
        for (dst, src) in knots.iter_mut().zip(raw.iter()) {
            *dst = [(src[0] * inv_peak) as f32, (src[1] * inv_peak) as f32, (src[2] * inv_peak) as f32, 0.0];
        }
        Self { knots }
    }

    /// Samples the rainbow phase spectrum `(R, G, B)` at antisolar angle `antisolar_deg` (degrees,
    /// `0°` = directly opposite the Sun; returns `[0.0; 3]` outside `[36°, 56°]`).
    #[must_use]
    pub fn sample_deg(&self, antisolar_deg: f32) -> [f32; 3] {
        if antisolar_deg <= RAINBOW_MIN_ANGLE_DEG || antisolar_deg >= RAINBOW_MAX_ANGLE_DEG {
            return [0.0; 3];
        }
        let u = ((antisolar_deg - RAINBOW_MIN_ANGLE_DEG) / (RAINBOW_MAX_ANGLE_DEG - RAINBOW_MIN_ANGLE_DEG))
            .clamp(0.0, 1.0);
        let pos = u * ((RAINBOW_LUT_LEN - 1) as f32);
        let i0 = (pos.floor() as usize).min(RAINBOW_LUT_LEN - 2);
        let frac = (pos - i0 as f32).clamp(0.0, 1.0);
        let a = self.knots[i0];
        let b = self.knots[i0 + 1];
        [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac, a[2] + (b[2] - a[2]) * frac]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `RAIN-1`: Marshall–Palmer drop-size quadrature agrees within `15 %` (actually `< 2 %`) of
    /// the closed-form Marshall–Palmer extinction `π N_0 / Λ³` across `1..100 mm/h`, while paired
    /// failing controls (`OmitExtinctionParadox` and `FixedClearAerosol`) fail by `>= 50 %`.
    #[test]
    fn rain1_marshall_palmer_extinction_within_15_pct_and_controls_fail() {
        for &rate in &[1.0_f64, 5.0, 18.0, 50.0, 100.0] {
            let quad = marshall_palmer_extinction_per_m(rate);
            let analytic = marshall_palmer_extinction_analytic_per_m(rate);
            let rel_err = (quad - analytic).abs() / analytic;
            assert!(
                rel_err <= 0.15,
                "R={rate} mm/h: quad {quad:.6e} vs analytic {analytic:.6e} rel_err={:.2}% > 15%",
                rel_err * 100.0
            );
            // Physical sanity: also within 2 % of analytic for D in [0.1, 6.0] mm.
            assert!(rel_err <= 0.02, "R={rate} mm/h: rel_err={:.2}%", rel_err * 100.0);

            // Control 1: omitting extinction paradox (Q_ext = 1.0) misses by ~50 % > 15 %.
            let omit_paradox =
                marshall_palmer_extinction_with_control(rate, RainExtinctionControl::OmitExtinctionParadox);
            let miss_paradox = (omit_paradox - analytic).abs() / analytic;
            assert!(miss_paradox > 0.45, "OmitExtinctionParadox must miss by > 45 %, got {miss_paradox:.3}");

            // Control 2: fixed clear aerosol ignores rain rate (100 % miss on rain component).
            let fixed_clear =
                marshall_palmer_extinction_with_control(rate, RainExtinctionControl::FixedClearAerosol);
            let miss_clear = (fixed_clear - analytic).abs() / analytic;
            assert!(miss_clear > 0.80, "FixedClearAerosol must miss by > 80 %, got {miss_clear:.3}");
        }

        // Dry air gives exact 0 extinction and 0 fall speed.
        let dry = RainSource::DRY;
        assert_eq!(dry.extinction_per_m(), 0.0);
        assert_eq!(dry.fall_speed_m_s(), 0.0);
        assert_eq!(dry.acoustic_ear_flux_w_m2(), [0.0; 8]);
    }

    /// `RAIN-4`: Spectral Mie/Airy rainbow phase LUT peaks near `~42°` antisolar angle with
    /// physical red-outer / blue-inner dispersion (`θ_R > θ_G > θ_B`) and reversed secondary bow.
    #[test]
    fn rain4_rainbow_phase_spectrum_peaks_near_42_deg_with_dispersion_and_control_fails() {
        let lut = RainbowPhaseLut::build(12.0);
        let mut best_ang = [0.0_f32; 3];
        let mut best_val = [0.0_f32; 3];
        // Scan primary bow range [38°, 46°] in 0.1° steps.
        for step in 0..=80 {
            let deg = 38.0 + (step as f32) * 0.1;
            let rgb = lut.sample_deg(deg);
            for c in 0..3 {
                if rgb[c] > best_val[c] {
                    best_val[c] = rgb[c];
                    best_ang[c] = deg;
                }
            }
        }
        assert!(
            (41.5..=42.8).contains(&best_ang[0]),
            "primary red peak must be near 42°: got {:.2}°",
            best_ang[0]
        );
        assert!(
            (40.3..=41.6).contains(&best_ang[2]),
            "primary blue peak must be inside red (~41°): got {:.2}°",
            best_ang[2]
        );
        assert!(
            best_ang[0] > best_ang[1] && best_ang[1] > best_ang[2],
            "primary bow dispersion must order R > G > B: {best_ang:?}"
        );

        // Secondary bow in [50°, 55°] is dimmer than primary and reverses colour order (B > R).
        let mut sec_ang = [0.0_f32; 3];
        let mut sec_val = [0.0_f32; 3];
        for step in 0..=50 {
            let deg = 50.0 + (step as f32) * 0.1;
            let rgb = lut.sample_deg(deg);
            for c in 0..3 {
                if rgb[c] > sec_val[c] {
                    sec_val[c] = rgb[c];
                    sec_ang[c] = deg;
                }
            }
        }
        assert!(sec_val[0] > 0.01 && sec_val[0] < 0.35 * best_val[0], "secondary bow dimmer: {sec_val:?}");
        assert!(sec_ang[2] > sec_ang[0], "secondary bow reverses dispersion B > R: {sec_ang:?}");

        // Paired failing control: outside rainbow angles (e.g. forward 0° toward sun) is exact 0.0.
        assert_eq!(lut.sample_deg(0.0), [0.0; 3]);
        assert_eq!(lut.sample_deg(20.0), [0.0; 3]);
        assert_eq!(lut.sample_deg(80.0), [0.0; 3]);
    }
}
