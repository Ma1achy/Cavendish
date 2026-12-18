//! Bright-star catalogue (Yale BSC5, public domain), magnitude-to-irradiance photometry,
//! `B-V` colour-temperature chromaticity, and J2000-to-local astrometry (`TASK-S21-32`,
//! `docs/research/atmosphere.md` §5.3).
//!
//! ## Provenance and licence
//! Embedded binary [`bsc5_stars.bin`] contains the `5 080` stars with visual magnitude `V <= 6.00`
//! from the **Yale Bright Star Catalogue, 5th Revised Ed.** (Hoffleit & Warren 1991, NASA ADC /
//! CDS `V/50`, US Government / Yale Observatory public-domain astronomical catalogue).
//!
//! ## Photometry and colour
//! - Irradiance (`atmosphere.md` §5.3): `E' = 10^(0.4 * (-m_v - 19.0 + 0.4)) W/m²` (discounting
//!   `0.4 mag` for simulated atmospheric extinction so `TransmittanceLut` provides the sightline
//!   extinction).
//! - Luminous conversion: `E_lux = E' * SOLAR_LUMINOUS_EFFICACY_LM_W` (`93.7 lm/W`), giving
//!   integrated solid-angle flux `Φ = π * (E_lux / unit_white_lux)` in `(unit-whites) · sr`.
//! - Colour: Ballesteros (2012) `B-V -> T_eff` integrated against Planck `B(λ, T_eff)` and CIE
//!   1931 2° CMFs (`380..=780 nm`) into linear Rec. 709 / sRGB, normalised to unit photopic
//!   luminance (`LUMA · rgb = 1.0`).

use std::sync::OnceLock;

use crate::maths::Vec3;
use crate::photometry::{LUMA, Photometry};
use crate::sky::disc::SOLAR_LUMINOUS_EFFICACY_LM_W;
use crate::sky::{JulianDate, SkyClock, SkyPosition, equatorial_to_local, gmst_turns};
use crate::trig::sin_cos_turns;

/// Naked-eye visual magnitude cut-off of the embedded BSC5 catalogue (`atmosphere.md` §5.3).
pub const BRIGHT_STAR_MAGNITUDE_LIMIT: f32 = 6.0;

/// Harvard Revised (HR) catalogue number of Sirius (`α CMa`, `V = -1.46`, brightest star).
pub const HR_SIRIUS: u16 = 2491;

/// Ten named reference stars verified against IAU/astropy-grade `(alt, az)` (`TASK-S21-32`).
pub const NAMED_STARS: [(u16, &str); 10] = [
    (2491, "Sirius"),
    (7001, "Vega"),
    (424, "Polaris"),
    (2061, "Betelgeuse"),
    (1713, "Rigel"),
    (5340, "Arcturus"),
    (1708, "Capella"),
    (7557, "Altair"),
    (1457, "Aldebaran"),
    (5056, "Spica"),
];

const ARCSEC_TO_TURNS: f64 = 1.0 / (3600.0 * 360.0);
const DEG_TO_TURNS: f64 = 1.0 / 360.0;
const RECORD_BYTES: usize = 28;
const BSC5_BYTES: &[u8] = include_bytes!("bsc5_stars.bin");

/// One star record from the public-domain Yale Bright Star Catalogue (5th Revised Ed., `V <= 6.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarCatalogueEntry {
    /// Harvard Revised (HR / BS) number (`1..=9110`).
    pub hr: u16,
    /// `true` when `B-V` was measured directly in BSC5; `false` when inferred from MK spectral type.
    pub observed_bv: bool,
    /// J2000.0 ICRS right ascension in degrees `[0, 360)`.
    pub ra_deg: f32,
    /// J2000.0 ICRS declination in degrees `[-90, 90]`.
    pub dec_deg: f32,
    /// Proper motion in right ascension (`cos(Dec) * dRA/dt`), arcseconds per Julian year.
    pub pm_ra_arcsec_yr: f32,
    /// Proper motion in declination (`dDec/dt`), arcseconds per Julian year.
    pub pm_dec_arcsec_yr: f32,
    /// Apparent visual magnitude `V` (Johnson UBV).
    pub v_mag: f32,
    /// `B - V` colour index (Johnson UBV).
    pub b_v: f32,
}

/// Returns the static slice of `5 080` bright naked-eye stars (`V <= 6.00`, sorted brightest first)
/// from the public-domain Yale Bright Star Catalogue (BSC5).
#[must_use]
pub fn bright_star_catalogue() -> &'static [StarCatalogueEntry] {
    static CACHE: OnceLock<Vec<StarCatalogueEntry>> = OnceLock::new();
    CACHE.get_or_init(|| {
        BSC5_BYTES
            .as_chunks::<RECORD_BYTES>()
            .0
            .iter()
            .map(|c| {
                let hr = u16::from_le_bytes([c[0], c[1]]);
                let flags = u16::from_le_bytes([c[2], c[3]]);
                let ra_deg = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                let dec_deg = f32::from_le_bytes([c[8], c[9], c[10], c[11]]);
                let pm_ra_arcsec_yr = f32::from_le_bytes([c[12], c[13], c[14], c[15]]);
                let pm_dec_arcsec_yr = f32::from_le_bytes([c[16], c[17], c[18], c[19]]);
                let v_mag = f32::from_le_bytes([c[20], c[21], c[22], c[23]]);
                let b_v = f32::from_le_bytes([c[24], c[25], c[26], c[27]]);
                StarCatalogueEntry {
                    hr,
                    observed_bv: flags == 0,
                    ra_deg,
                    dec_deg,
                    pm_ra_arcsec_yr,
                    pm_dec_arcsec_yr,
                    v_mag,
                    b_v,
                }
            })
            .collect()
    })
}

/// Looks up a bright-star entry by Harvard Revised (`HR`) number.
#[must_use]
pub fn find_star_by_hr(hr: u16) -> Option<&'static StarCatalogueEntry> {
    bright_star_catalogue().iter().find(|s| s.hr == hr)
}

/// Top-of-atmosphere irradiance `E' = 10^(0.4 * (-m_v - 19.0 + 0.4))` in `W / m²`
/// (`atmosphere.md` §5.3, discounted `0.4 mag` for simulated atmospheric extinction).
#[must_use]
pub fn star_irradiance_w_m2(v_mag: f64) -> f64 {
    10.0_f64.powf(0.4 * (-v_mag - 19.0 + 0.4))
}

/// Ground-level Jensen Eq. 6 irradiance `E = 10^(0.4 * (-m_v - 19.0))` in `W / m²` without the
/// `0.4 mag` atmospheric discount (paired failing control for `ST-1`).
#[must_use]
pub fn star_irradiance_no_discount_w_m2(v_mag: f64) -> f64 {
    10.0_f64.powf(0.4 * (-v_mag - 19.0))
}

/// Top-of-atmosphere integrated solid-angle flux `Φ = π * (E' * 93.7 / unit_white_lux)` in
/// `(unit-whites) · sr`.
#[must_use]
pub fn star_flux_uw_sr(v_mag: f64, photometry: Photometry) -> f64 {
    let lux = star_irradiance_w_m2(v_mag) * SOLAR_LUMINOUS_EFFICACY_LM_W;
    std::f64::consts::PI * (lux / photometry.unit_white_lux)
}

/// Effective blackbody temperature in kelvin from Johnson `B - V` colour index via Ballesteros
/// (2012): `T = 4600 * (1 / (0.92 (B-V) + 1.7) + 1 / (0.92 (B-V) + 0.62))`.
#[must_use]
pub fn bv_to_temperature_k(b_v: f64) -> f64 {
    let clamped = b_v.clamp(-0.4, 2.5);
    let t = 0.92 * clamped;
    (4600.0 * (1.0 / (t + 1.7) + 1.0 / (t + 0.62))).clamp(2000.0, 40_000.0)
}

/// Analytic CIE 1931 2° colour matching functions `x̄, ȳ, z̄` at wavelength `lambda_nm`
/// (Wyman, Sloan & Shirley 2013, JCGT "Simple Analytic Approximations to the CIE XYZ Color
/// Matching Functions").
fn cie_xyz_cmf(lambda_nm: f64) -> [f64; 3] {
    let gauss = |x: f64, mu: f64, s1: f64, s2: f64| -> f64 {
        let t = (x - mu) * if x < mu { s1 } else { s2 };
        (-0.5 * t * t).exp()
    };
    let x = 1.056 * gauss(lambda_nm, 599.8, 0.0264, 0.0323) + 0.362 * gauss(lambda_nm, 442.0, 0.0624, 0.0374)
        - 0.065 * gauss(lambda_nm, 501.1, 0.0490, 0.0382);
    let y = 0.821 * gauss(lambda_nm, 568.8, 0.0213, 0.0247) + 0.286 * gauss(lambda_nm, 530.9, 0.0613, 0.0322);
    let z = 1.217 * gauss(lambda_nm, 437.0, 0.0845, 0.0278) + 0.681 * gauss(lambda_nm, 459.0, 0.0385, 0.0725);
    [x, y, z]
}

/// Converts effective temperature `temp_k` (kelvin) to normalised linear Rec. 709 / sRGB chromaticity
/// (`LUMA · rgb == 1.0`) by integrating a Planck spectrum across `380..=780 nm`.
#[must_use]
pub fn temperature_k_to_linear_srgb(temp_k: f64) -> [f32; 3] {
    // Second radiation constant c2 = h * c / k_B = 0.01438777 m·K = 1.438777e7 nm·K.
    const C2_NM_K: f64 = 1.438_777e7;
    let t = temp_k.clamp(1500.0, 50_000.0);
    let mut xyz = [0.0_f64; 3];
    // Normalise exponent around 550 nm to prevent overflow/underflow.
    let exp_ref = C2_NM_K / (550.0 * t);
    for step in 0..=80 {
        let lam = 380.0 + f64::from(step) * 5.0;
        let x = C2_NM_K / (lam * t);
        let lam5 = (550.0 / lam).powi(5);
        let planck = lam5 * (exp_ref - x).exp() / (1.0 - (-x).exp()).max(1.0e-12);
        let cmf = cie_xyz_cmf(lam);
        let w = if step == 0 || step == 80 { 0.5 } else { 1.0 };
        xyz[0] += w * planck * cmf[0];
        xyz[1] += w * planck * cmf[1];
        xyz[2] += w * planck * cmf[2];
    }
    // IEC 61966-2-1 D65 XYZ -> linear sRGB matrix.
    let r = (3.240_454_2 * xyz[0] - 1.537_138_5 * xyz[1] - 0.498_531_4 * xyz[2]).max(0.0);
    let g = (-0.969_266_0 * xyz[0] + 1.876_010_8 * xyz[1] + 0.041_556_0 * xyz[2]).max(0.0);
    let b = (0.055_643_4 * xyz[0] - 0.204_025_9 * xyz[1] + 1.057_225_2 * xyz[2]).max(0.0);
    let luma = r * f64::from(LUMA[0]) + g * f64::from(LUMA[1]) + b * f64::from(LUMA[2]);
    if luma <= 1.0e-20 {
        return [1.0, 1.0, 1.0];
    }
    [(r / luma) as f32, (g / luma) as f32, (b / luma) as f32]
}

/// Top-of-atmosphere `(R, G, B)` flux in `(unit-whites) · sr` from `v_mag` and `b_v`.
#[must_use]
pub fn star_toa_flux_rgb_uw_sr(v_mag: f64, b_v: f64, photometry: Photometry) -> [f32; 3] {
    let total = star_flux_uw_sr(v_mag, photometry) as f32;
    let chroma = temperature_k_to_linear_srgb(bv_to_temperature_k(b_v));
    [chroma[0] * total, chroma[1] * total, chroma[2] * total]
}

/// Unit direction in the J2000.0 ICRS equatorial frame (`+X` vernal equinox, `+Z` celestial
/// north pole) from `(ra_deg, dec_deg)`.
#[must_use]
pub fn icrs_unit_vector(ra_deg: f64, dec_deg: f64) -> Vec3 {
    let (sr, cr) = sin_cos_turns(ra_deg * DEG_TO_TURNS);
    let (sd, cd) = sin_cos_turns(dec_deg * DEG_TO_TURNS);
    Vec3::new(cd * cr, cd * sr, sd)
}

/// ICRS unit direction of `entry` propagated from J2000.0 to `when` using BSC5 proper motion.
#[must_use]
pub fn star_icrs_at_epoch(entry: &StarCatalogueEntry, when: JulianDate) -> Vec3 {
    let years = when.days_since_j2000() / 365.25;
    let dec0_deg = f64::from(entry.dec_deg);
    let (_, cos_dec0) = sin_cos_turns(dec0_deg * DEG_TO_TURNS);
    let cos_d = cos_dec0.abs().max(1.0e-6);
    let dec_deg = dec0_deg + f64::from(entry.pm_dec_arcsec_yr) * years / 3600.0;
    let ra_deg = f64::from(entry.ra_deg) + (f64::from(entry.pm_ra_arcsec_yr) / cos_d) * years / 3600.0;
    icrs_unit_vector(ra_deg, dec_deg)
}

/// Precesses a J2000.0 equatorial unit vector to the mean equator and equinox of date (`D` days
/// since J2000.0) using Lieske (1979) / IAU 1976 equatorial angles `(ζ_A, z_A, θ_A)`.
#[must_use]
pub fn j2000_to_mean_of_date(eq_j2000: Vec3, days_since_j2000: f64) -> Vec3 {
    let t = days_since_j2000 / 36_525.0;
    let zeta = (2306.2181 + (0.30188 + 0.017998 * t) * t) * t * ARCSEC_TO_TURNS;
    let z = (2306.2181 + (1.09468 + 0.018203 * t) * t) * t * ARCSEC_TO_TURNS;
    let theta = (2004.3109 - (0.42665 + 0.041833 * t) * t) * t * ARCSEC_TO_TURNS;
    let (s_zeta, c_zeta) = sin_cos_turns(zeta);
    let (s_z, c_z) = sin_cos_turns(z);
    let (s_th, c_th) = sin_cos_turns(theta);

    // R_z(+zeta)
    let x1 = eq_j2000.x * c_zeta - eq_j2000.y * s_zeta;
    let a = eq_j2000.x * s_zeta + eq_j2000.y * c_zeta;
    // R_y(-theta) in equatorial (Meeus Ch. 21: B = cos(th) x1 - sin(th) z0, C = sin(th) x1 + cos(th) z0)
    let b = c_th * x1 - s_th * eq_j2000.z;
    let c = s_th * x1 + c_th * eq_j2000.z;
    // R_z(+z)
    Vec3::new(b * c_z - a * s_z, b * s_z + a * c_z, c)
}

/// Evaluates the local horizontal [`SkyPosition`] (ENU `(east, north, up)`, `(alt_deg, az_deg)`)
/// of a catalogue star at `clock` (including proper motion and J2000-to-date precession).
#[must_use]
pub fn star_local_position(entry: &StarCatalogueEntry, clock: SkyClock) -> SkyPosition {
    let d = clock.when.days_since_j2000();
    let eq_j2000 = star_icrs_at_epoch(entry, clock.when);
    let eq_date = j2000_to_mean_of_date(eq_j2000, d);
    let local = equatorial_to_local(eq_date, gmst_turns(d), clock.site);
    SkyPosition::from_vector(local)
}

/// Evaluates the local horizontal [`SkyPosition`] WITHOUT J2000-to-date precession (paired failing
/// control for `ST-3`).
#[must_use]
pub fn star_local_position_no_precession(entry: &StarCatalogueEntry, clock: SkyClock) -> SkyPosition {
    let d = clock.when.days_since_j2000();
    let eq_j2000 = icrs_unit_vector(f64::from(entry.ra_deg), f64::from(entry.dec_deg));
    let local = equatorial_to_local(eq_j2000, gmst_turns(d), clock.site);
    SkyPosition::from_vector(local)
}

/// Orthogonal `3 × 3` row-major rotation matrix mapping J2000.0 ICRS unit vectors into the local
/// ENU frame `(east, north, up)` at `clock`.
#[must_use]
pub fn star_icrs_to_local_matrix(clock: SkyClock) -> [[f32; 3]; 3] {
    let d = clock.when.days_since_j2000();
    let gmst = gmst_turns(d);
    let basis = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)];
    let cols = basis.map(|e| equatorial_to_local(j2000_to_mean_of_date(e, d), gmst, clock.site));
    [
        [cols[0].x as f32, cols[1].x as f32, cols[2].x as f32],
        [cols[0].y as f32, cols[1].y as f32, cols[2].y as f32],
        [cols[0].z as f32, cols[1].z as f32, cols[2].z as f32],
    ]
}
