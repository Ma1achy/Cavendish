//! Milky Way diffuse background equirectangular `Rgba16Float` map (`TASK-S21-33`,
//! `docs/research/atmosphere.md` §5.3).
//!
//! ## Provenance and licence
//! Generated deterministically from an original, CC0 analytic/procedural galactic-coordinate
//! `(l, b)` model (galactic bulge, thin/thick stellar disk, spiral/star-cloud longitudinal
//! structure, Great Rift interstellar dust extinction with selective reddening, Large and Small
//! Magellanic Clouds, and high-latitude faint-star/extragalactic floor). Discrete bright naked-eye
//! catalogue stars (`V <= 6.0` in [`super::stars::bright_star_catalogue`]) are explicitly excluded
//! so zero stars are double-counted when the catalogue is splatted on top.
//!
//! ## Photometry and scaling
//! Sphere-weighted mean photopic radiance is calibrated to Jensen (2001) §6's combined
//! integrated starlight plus diffuse galactic light budget
//! (`3.0 × 10⁻⁸ + 1.0 × 10⁻⁸ = 4.0 × 10⁻⁸ W/(m² · sr)`), converted at
//! [`BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W`] (`234.0 lm/W`) into un-pre-exposed beauty-look unit
//! whites. To avoid IEEE binary16 underflow below [`crate::photometry::F16_SMALLEST_SUBNORMAL`]
//! (`~5.96 × 10⁻⁸`) while keeping headroom for bright-star controls, texels store radiance divided
//! by [`MilkyWayMap::texel_unit_uw`] (targeting a mean texel value of `5.0 × 10⁻⁵` in `Rgba16Float`).

use crate::maths::Vec3;
use crate::photometry::chain::{f16_from_bits, f16_to_bits};
use crate::photometry::{F16_MAX, LUMA, Photometry};
use crate::sky::night::{BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W, JENSEN_MILKY_WAY_W_M2_SR};
use crate::sky::stars::{
    BRIGHT_STAR_MAGNITUDE_LIMIT, bright_star_catalogue, icrs_unit_vector, star_icrs_to_local_matrix,
    star_toa_flux_rgb_uw_sr,
};
use crate::sky::{SkyClock, SkyPosition};
use crate::trig::{sin_cos_turns, sin_turns};

#[cfg(not(target_arch = "wasm32"))]
#[path = "milky_way_native.rs"]
mod platform;
#[cfg(target_arch = "wasm32")]
#[path = "milky_way_web.rs"]
mod platform;

/// Desktop equirectangular Milky Way width in texels (`atmosphere.md` §5.3).
pub const MILKY_WAY_DESKTOP_WIDTH: u32 = 4096;
/// Desktop equirectangular Milky Way height in texels (`atmosphere.md` §5.3).
pub const MILKY_WAY_DESKTOP_HEIGHT: u32 = 2048;
/// Web / `wasm32` equirectangular Milky Way width in texels (`16×` smaller memory footprint).
pub const MILKY_WAY_WEB_WIDTH: u32 = 1024;
/// Web / `wasm32` equirectangular Milky Way height in texels (`16×` smaller memory footprint).
pub const MILKY_WAY_WEB_HEIGHT: u32 = 512;

/// IAU 1958 / J2000.0 ICRS right ascension of the North Galactic Pole, degrees.
pub const MILKY_WAY_NGP_RA_DEG: f64 = 192.859_48;
/// IAU 1958 / J2000.0 ICRS declination of the North Galactic Pole, degrees.
pub const MILKY_WAY_NGP_DEC_DEG: f64 = 27.128_25;
/// Galactic longitude of the J2000.0 North Celestial Pole (`l_NCP`), degrees.
pub const MILKY_WAY_NCP_LON_DEG: f64 = 122.931_92;
/// J2000.0 ICRS right ascension of the Galactic Centre (`l = 0°, b = 0°`), degrees.
pub const MILKY_WAY_GC_RA_DEG: f64 = 266.405;
/// J2000.0 ICRS declination of the Galactic Centre (`l = 0°, b = 0°`), degrees.
pub const MILKY_WAY_GC_DEC_DEG: f64 = -28.936;

/// Target sphere-weighted mean value stored in `Rgba16Float` texels before multiplying by
/// [`MilkyWayMap::texel_unit_uw`], preventing `f16` underflow while preserving headroom below
/// [`F16_MAX`].
const TARGET_TEXEL_MEAN_F16: f64 = 5.0e-5;
const DEG_TO_TURNS: f64 = 1.0 / 360.0;
const RAD_TO_TURNS: f64 = 1.0 / std::f64::consts::TAU;

/// Resolution rung of the generated `Rgba16Float` equirectangular Milky Way map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MilkyWayRung {
    /// Full desktop resolution (`4096 × 2048` `Rgba16Float`, `67 108 864 B` = `64.0 MiB`).
    Desktop,
    /// Web / browser resolution (`1024 × 512` `Rgba16Float`, `4 194 304 B` = `4.0 MiB`).
    Web,
    /// Explicit `[width, height]` equirectangular dimensions (each clamped `>= 4`).
    Custom(u32, u32),
}

impl Default for MilkyWayRung {
    fn default() -> Self {
        Self::platform_default()
    }
}

impl MilkyWayRung {
    /// Default rung for the active compilation target (`Web` on `wasm32`, `Desktop` on native).
    #[must_use]
    pub const fn platform_default() -> Self {
        platform::default_rung()
    }

    /// Equirectangular `[width, height]` texel dimensions.
    #[must_use]
    pub const fn dimensions(self) -> [u32; 2] {
        match self {
            Self::Desktop => [MILKY_WAY_DESKTOP_WIDTH, MILKY_WAY_DESKTOP_HEIGHT],
            Self::Web => [MILKY_WAY_WEB_WIDTH, MILKY_WAY_WEB_HEIGHT],
            Self::Custom(w, h) => [if w < 4 { 4 } else { w }, if h < 4 { 4 } else { h }],
        }
    }

    /// Exact uncompressed `Rgba16Float` (`8` bytes/texel) GPU texture footprint in bytes.
    #[must_use]
    pub const fn byte_size(self) -> u64 {
        let [w, h] = self.dimensions();
        (w as u64) * (h as u64) * 8
    }
}

/// Test-only failing controls for Milky Way scaling, star-removal, and orientation (`TASK-S21-33`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MilkyWayControl {
    /// Physical Milky Way map: scaled to Jensen's `4.0 × 10⁻⁸ W/(m² · sr)` mean, catalogue stars
    /// excluded, and oriented by the IAU 1958 J2000 ICRS-to-galactic matrix.
    #[default]
    None,
    /// Paired failing control (`MW-2`): omits the Jensen mean calibration factor, leaving raw
    /// procedural luminance unscaled (`> 100×` off from `4.0 × 10⁻⁸ W/(m² · sr)`).
    Unscaled,
    /// Paired failing control (`MW-3`): deposits `V <= 6.0` BSC5 catalogue stars directly onto the
    /// equirectangular map without removing them from the star splat pass, doubling flux at bright stars.
    WithCatalogueStars,
    /// Paired failing control (`MW-4`): omits the ICRS-to-galactic rotation (`local_to_galactic`
    /// replaced with identity / unrotated local frame), misplacing the Galactic Centre by `> 10°`.
    Unrotated,
}

/// Precomputed `Rgba16Float` equirectangular Milky Way texture payload and calibration telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct MilkyWayMap {
    /// Map width in texels (`4096` desktop, `1024` web).
    pub width: u32,
    /// Map height in texels (`2048` desktop, `512` web).
    pub height: u32,
    /// Packed `Rgba16Float` texels (`4 × u16` IEEE binary16 per texel, row-major top-to-bottom).
    pub texels_rgba16f: Vec<[u16; 4]>,
    /// Multiplier converting decoded `Rgba16Float` RGB values into un-pre-exposed unit whites.
    pub texel_unit_uw: f32,
    /// Uncalibrated raw procedural sphere-weighted photopic mean before Jensen scaling.
    pub raw_mean_luminance: f64,
    /// Calibration multiplier applied (`target_jensen_uw / raw_mean_luminance`, or `1.0` when `Unscaled`).
    pub scale_factor_applied: f64,
    /// Post-`f16`-quantisation sphere-weighted photopic mean in un-pre-exposed unit whites.
    pub mean_uw: f64,
    /// Post-`f16`-quantisation sphere-weighted mean radiance in `W / (m² · sr)` (`234 lm/W`).
    pub mean_w_m2_sr: f64,
}

impl MilkyWayMap {
    /// Generates the deterministic equirectangular `Rgba16Float` Milky Way map for `(rung, photometry, control)`.
    #[must_use]
    pub fn generate(rung: MilkyWayRung, photometry: Photometry, control: MilkyWayControl) -> Self {
        let [width, height] = rung.dimensions();
        let w_usize = width as usize;
        let h_usize = height as usize;
        let total_px = w_usize * h_usize;

        let target_cd_m2 = JENSEN_MILKY_WAY_W_M2_SR * BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W;
        let target_uw = photometry.from_cd_m2(target_cd_m2);

        // Precompute per-column longitude terms and per-row latitude + strip solid angle terms.
        let mut col_data = Vec::with_capacity(w_usize);
        let inv_w = 1.0 / f64::from(width);
        for ix in 0..w_usize {
            let u = (ix as f64 + 0.5) * inv_w;
            let l_turns = u - 0.5;
            let (sl, cl) = sin_cos_turns(l_turns);
            let l_rad = l_turns * std::f64::consts::TAU;
            let lon_env = 0.28 + 0.72 * (0.5 + 0.5 * cl).powf(1.35);
            let dl_cyg = (l_rad - 1.38).rem_euclid(std::f64::consts::TAU);
            let dl_cyg = if dl_cyg > std::f64::consts::PI { dl_cyg - std::f64::consts::TAU } else { dl_cyg };
            let cyg_l = (-(dl_cyg * dl_cyg) / 0.08).exp();
            let scu_l = (-((l_rad - 0.45).powi(2)) / 0.04).exp();
            let car_l = (-((l_rad + 1.28).powi(2)) / 0.07).exp();
            let centre_clear = 1.0 - (-(l_rad / 0.09).powi(2)).exp();
            let rift_lon = 0.25 + 0.75 * (0.5 + 0.5 * (l_rad - 0.35).cos()).powf(1.2);
            let rift_sin2l = 0.015 * (2.0 * l_rad).sin();
            col_data.push((
                l_rad as f32,
                cl as f32,
                sl as f32,
                lon_env as f32,
                cyg_l as f32,
                scu_l as f32,
                car_l as f32,
                centre_clear as f32,
                rift_lon as f32,
                rift_sin2l as f32,
            ));
        }

        let mut row_data = Vec::with_capacity(h_usize);
        let mut row_sr = Vec::with_capacity(h_usize);
        let inv_h = 1.0 / f64::from(height);
        let d_lon = std::f64::consts::TAU * inv_w;
        for iy in 0..h_usize {
            let v_hi = (iy as f64) * inv_h;
            let v_lo = ((iy + 1) as f64) * inv_h;
            let v_mid = (iy as f64 + 0.5) * inv_h;
            let b_turns = (0.5 - v_mid) * 0.5;
            let (sb, cb) = sin_cos_turns(b_turns);
            let sin_b_hi = sin_turns((0.5 - v_hi) * 0.5);
            let sin_b_lo = sin_turns((0.5 - v_lo) * 0.5);
            let strip = (sin_b_hi - sin_b_lo).max(1.0e-12);
            let b_rad = b_turns * std::f64::consts::TAU;
            let abs_b = b_rad.abs();
            let thin_b = (-abs_b / 0.085).exp();
            let thick_b = (-abs_b / 0.28).exp();
            let cyg_b = (-((b_rad - 0.02).powi(2)) / 0.008).exp();
            let scu_b = (-((b_rad + 0.03).powi(2)) / 0.006).exp();
            let car_b = (-((b_rad + 0.01).powi(2)) / 0.007).exp();
            let wispy_b = 0.35 * (-abs_b / 0.14).exp();
            let floor = 0.045 + 0.025 / (abs_b.max(0.15) + 0.35);
            row_sr.push(d_lon * strip);
            row_data.push((
                b_rad as f32,
                cb as f32,
                sb as f32,
                thin_b as f32,
                thick_b as f32,
                cyg_b as f32,
                scu_b as f32,
                car_b as f32,
                wispy_b as f32,
                floor as f32,
            ));
        }

        let lmc_dir = galactic_unit_vector(280.465, -32.888).to_f32();
        let smc_dir = galactic_unit_vector(302.808, -44.328).to_f32();

        let mut raw_rgb = vec![[0.0_f32; 3]; total_px];
        let mut weighted_luma_sum = 0.0_f64;
        let mut omega_sum = 0.0_f64;

        for iy in 0..h_usize {
            let (b_rad, cb, sb, thin_b, thick_b, cyg_b, scu_b, car_b, wispy_b, floor) = row_data[iy];
            let texel_omega = row_sr[iy];
            let row_offset = iy * w_usize;
            let mut row_luma_sum = 0.0_f64;
            for ix in 0..w_usize {
                let (l_rad, cl, sl, lon_env, cyg_l, scu_l, car_l, centre_clear, rift_lon, rift_sin2l) =
                    col_data[ix];
                let gx = cb * cl;
                let gy = cb * sl;
                let gz = sb;
                let rgb = eval_galactic_model_fast(
                    [gx, gy, gz],
                    l_rad,
                    b_rad,
                    lon_env,
                    thin_b,
                    thick_b,
                    0.55 * cyg_l * cyg_b + 0.65 * scu_l * scu_b + 0.50 * car_l * car_b,
                    centre_clear,
                    rift_lon,
                    rift_sin2l,
                    wispy_b,
                    floor,
                    lmc_dir,
                    smc_dir,
                );
                raw_rgb[row_offset + ix] = rgb;
                row_luma_sum += f64::from(rgb[0] * LUMA[0] + rgb[1] * LUMA[1] + rgb[2] * LUMA[2]);
            }
            weighted_luma_sum += row_luma_sum * texel_omega;
            omega_sum += f64::from(width) * texel_omega;
        }

        let raw_mean_luminance = (weighted_luma_sum / omega_sum).max(1.0e-30);
        let (scale_factor_applied, texel_unit_uw) = if control == MilkyWayControl::Unscaled {
            // Unscaled control: store raw uncalibrated model values directly at texel_unit_uw = 1.0.
            (1.0, 1.0_f32)
        } else {
            let cal = target_uw / raw_mean_luminance;
            let unit_uw = (target_uw / TARGET_TEXEL_MEAN_F16).max(1.0e-30);
            (cal, unit_uw as f32)
        };

        let store_scale = if control == MilkyWayControl::Unscaled {
            1.0_f64
        } else {
            scale_factor_applied / f64::from(texel_unit_uw)
        };

        // Work in texel-encoded units (`uw / texel_unit_uw`) so `WithCatalogueStars` can deposit
        // star fluxes cleanly before IEEE binary16 packing.
        for px in &mut raw_rgb {
            px[0] = (f64::from(px[0]) * store_scale) as f32;
            px[1] = (f64::from(px[1]) * store_scale) as f32;
            px[2] = (f64::from(px[2]) * store_scale) as f32;
        }

        if control == MilkyWayControl::WithCatalogueStars {
            let m_gal = icrs_to_galactic_matrix();
            let inv_unit = 1.0 / f64::from(texel_unit_uw);
            for entry in bright_star_catalogue() {
                if entry.v_mag > BRIGHT_STAR_MAGNITUDE_LIMIT {
                    continue;
                }
                let eq = icrs_unit_vector(f64::from(entry.ra_deg), f64::from(entry.dec_deg));
                let gal = mat3_mul_vec3(&m_gal, eq);
                let [u, v] = galactic_direction_to_uv(gal);
                let fx_tot = u * f64::from(width) - 0.5;
                let fy_tot = v * f64::from(height) - 0.5;
                let ix0_raw = fx_tot.floor() as i64;
                let iy0_raw = fy_tot.floor() as i64;
                let tx = (fx_tot - ix0_raw as f64).clamp(0.0, 1.0);
                let ty = (fy_tot - iy0_raw as f64).clamp(0.0, 1.0);
                let ix0 = ix0_raw.rem_euclid(i64::from(width)) as usize;
                let ix1 = (ix0 + 1) % w_usize;
                let iy0 = iy0_raw.clamp(0, i64::from(height) - 1) as usize;
                let iy1 = (iy0_raw + 1).clamp(0, i64::from(height) - 1) as usize;
                let flux_uw_sr =
                    star_toa_flux_rgb_uw_sr(f64::from(entry.v_mag), f64::from(entry.b_v), photometry);

                let corners = [
                    (ix0, iy0, (1.0 - tx) * (1.0 - ty)),
                    (ix1, iy0, tx * (1.0 - ty)),
                    (ix0, iy1, (1.0 - tx) * ty),
                    (ix1, iy1, tx * ty),
                ];
                for (cx, cy, wt) in corners {
                    let omega = row_sr[cy].max(1.0e-12);
                    let idx = cy * w_usize + cx;
                    for c in 0..3 {
                        let add = f64::from(flux_uw_sr[c]) * wt * inv_unit / omega;
                        raw_rgb[idx][c] += add as f32;
                    }
                }
            }
        }

        let one_f16 = f16_to_bits(1.0);
        let mut texels_rgba16f = Vec::with_capacity(total_px);
        let mut post_f16_uw_sum = 0.0_f64;
        for (iy, &texel_omega) in row_sr.iter().enumerate() {
            let row_offset = iy * w_usize;
            for ix in 0..w_usize {
                let c = raw_rgb[row_offset + ix];
                let bits = [
                    f16_to_bits(c[0].clamp(0.0, F16_MAX)),
                    f16_to_bits(c[1].clamp(0.0, F16_MAX)),
                    f16_to_bits(c[2].clamp(0.0, F16_MAX)),
                    one_f16,
                ];
                let r = f64::from(f16_from_bits(bits[0])) * f64::from(texel_unit_uw);
                let g = f64::from(f16_from_bits(bits[1])) * f64::from(texel_unit_uw);
                let b = f64::from(f16_from_bits(bits[2])) * f64::from(texel_unit_uw);
                let lum = r * f64::from(LUMA[0]) + g * f64::from(LUMA[1]) + b * f64::from(LUMA[2]);
                post_f16_uw_sum += lum * texel_omega;
                texels_rgba16f.push(bits);
            }
        }

        let mean_uw = post_f16_uw_sum / omega_sum;
        let mean_cd_m2 = photometry.to_cd_m2(mean_uw);
        let mean_w_m2_sr = mean_cd_m2 / BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W;

        Self {
            width,
            height,
            texels_rgba16f,
            texel_unit_uw,
            raw_mean_luminance,
            scale_factor_applied,
            mean_uw,
            mean_w_m2_sr,
        }
    }

    /// Exact byte size of [`Self::texels_rgba16f`] (`width * height * 8` bytes).
    #[must_use]
    pub const fn byte_size(&self) -> u64 {
        (self.width as u64) * (self.height as u64) * 8
    }

    /// Raw packed little-endian byte slice for `wgpu::Queue::write_texture` (`Rgba16Float`).
    #[must_use]
    pub fn as_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.texels_rgba16f.len() * 8);
        for &[r, g, b, a] in &self.texels_rgba16f {
            out.extend_from_slice(&r.to_le_bytes());
            out.extend_from_slice(&g.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
            out.extend_from_slice(&a.to_le_bytes());
        }
        out
    }

    /// Exact `f32` CPU bilinear sample in un-pre-exposed unit whites along a unit galactic direction
    /// `gal_dir`, matching `sample_milky_way_raw` in `sky_milky_way.wgsl`.
    #[must_use]
    pub fn sample_galactic_uw(&self, gal_dir: [f32; 3]) -> [f32; 3] {
        let len2 = gal_dir[0] * gal_dir[0] + gal_dir[1] * gal_dir[1] + gal_dir[2] * gal_dir[2];
        let g = if len2 > 1.0e-24 {
            let inv = 1.0 / len2.sqrt();
            [gal_dir[0] * inv, gal_dir[1] * inv, gal_dir[2] * inv]
        } else {
            [1.0, 0.0, 0.0]
        };
        let l_rad = if g[0] * g[0] + g[1] * g[1] > 1.0e-20 { g[1].atan2(g[0]) } else { 0.0 };
        let u = (0.5 + l_rad / std::f32::consts::TAU).rem_euclid(1.0);
        let v = (0.5 - g[2].clamp(-1.0, 1.0).asin() / std::f32::consts::PI).clamp(0.0, 1.0);

        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let px = u * (w_i as f32) - 0.5;
        let py = v * (h_i as f32) - 0.5;
        let ix0_raw = px.floor() as i32;
        let iy0_raw = py.floor() as i32;
        let fx = (px - ix0_raw as f32).clamp(0.0, 1.0);
        let fy = (py - iy0_raw as f32).clamp(0.0, 1.0);
        let ix0 = ix0_raw.rem_euclid(w_i) as usize;
        let ix1 = (ix0 + 1) % (self.width as usize);
        let iy0 = iy0_raw.clamp(0, h_i - 1) as usize;
        let iy1 = (iy0_raw + 1).clamp(0, h_i - 1) as usize;
        let w_u = self.width as usize;

        let load = |x: usize, y: usize| -> [f32; 3] {
            let t = self.texels_rgba16f[y * w_u + x];
            [f16_from_bits(t[0]), f16_from_bits(t[1]), f16_from_bits(t[2])]
        };
        let c00 = load(ix0, iy0);
        let c10 = load(ix1, iy0);
        let c01 = load(ix0, iy1);
        let c11 = load(ix1, iy1);
        std::array::from_fn(|c| {
            let top = c00[c] * (1.0 - fx) + c10[c] * fx;
            let bot = c01[c] * (1.0 - fx) + c11[c] * fx;
            (top * (1.0 - fy) + bot * fy).max(0.0) * self.texel_unit_uw
        })
    }
}

/// Orthogonal `3 × 3` row-major rotation matrix mapping J2000.0 ICRS unit vectors into IAU 1958
/// galactic Cartesian coordinates (`+X` Galactic Centre `l=0°, b=0°`, `+Y` `l=90°, b=0°`, `+Z` NGP).
#[must_use]
pub fn icrs_to_galactic_matrix() -> [[f64; 3]; 3] {
    let g_z = icrs_unit_vector(MILKY_WAY_NGP_RA_DEG, MILKY_WAY_NGP_DEC_DEG).normalised();
    let e_ncp = (Vec3::Z - g_z * g_z.z).normalised();
    let e_perp = g_z.cross(e_ncp).normalised();
    let (s_l, c_l) = sin_cos_turns(MILKY_WAY_NCP_LON_DEG * DEG_TO_TURNS);
    let g_x = (e_ncp * c_l - e_perp * s_l).normalised();
    let g_y = (e_ncp * s_l + e_perp * c_l).normalised();
    [g_x.to_array(), g_y.to_array(), g_z.to_array()]
}

/// Transforms a J2000.0 ICRS vector into IAU 1958 galactic Cartesian coordinates.
#[must_use]
pub fn icrs_to_galactic(v: Vec3) -> Vec3 {
    let m = icrs_to_galactic_matrix();
    mat3_mul_vec3(&m, v)
}

/// Transforms an IAU 1958 galactic Cartesian vector back to J2000.0 ICRS.
#[must_use]
pub fn galactic_to_icrs(g: Vec3) -> Vec3 {
    let m = icrs_to_galactic_matrix();
    Vec3::new(
        m[0][0] * g.x + m[1][0] * g.y + m[2][0] * g.z,
        m[0][1] * g.x + m[1][1] * g.y + m[2][1] * g.z,
        m[0][2] * g.x + m[1][2] * g.y + m[2][2] * g.z,
    )
}

/// Orthogonal `3 × 3` row-major rotation matrix mapping local ENU `(east, north, up)` sky
/// directions into IAU 1958 galactic coordinates at `clock` (consistent with
/// [`star_icrs_to_local_matrix`]).
#[must_use]
pub fn local_to_galactic_matrix(clock: SkyClock) -> [[f32; 3]; 3] {
    let m_gal = icrs_to_galactic_matrix();
    let m_loc = star_icrs_to_local_matrix(clock);
    // local = M_loc * icrs => icrs = M_loc^T * local => gal = (M_gal * M_loc^T) * local.
    let mut out = [[0.0_f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let sum = m_gal[i][0] * f64::from(m_loc[j][0])
                + m_gal[i][1] * f64::from(m_loc[j][1])
                + m_gal[i][2] * f64::from(m_loc[j][2]);
            out[i][j] = sum as f32;
        }
    }
    out
}

/// Local horizontal [`SkyPosition`] of the J2000.0 Galactic Centre (`RA = 266.405°`,
/// `Dec = -28.936°`) at `clock` (using the exact same `star_icrs_to_local_matrix` transform as
/// catalogue stars).
#[must_use]
pub fn galactic_centre_local_position(clock: SkyClock) -> SkyPosition {
    let eq_gc = icrs_unit_vector(MILKY_WAY_GC_RA_DEG, MILKY_WAY_GC_DEC_DEG);
    let m = star_icrs_to_local_matrix(clock);
    let local = Vec3::new(
        f64::from(m[0][0]) * eq_gc.x + f64::from(m[0][1]) * eq_gc.y + f64::from(m[0][2]) * eq_gc.z,
        f64::from(m[1][0]) * eq_gc.x + f64::from(m[1][1]) * eq_gc.y + f64::from(m[1][2]) * eq_gc.z,
        f64::from(m[2][0]) * eq_gc.x + f64::from(m[2][1]) * eq_gc.y + f64::from(m[2][2]) * eq_gc.z,
    );
    SkyPosition::from_vector(local)
}

/// Maps a galactic unit vector `(cos b cos l, cos b sin l, sin b)` to equirectangular UV `[u, v]`
/// in `[0, 1]^2` (`u = 0.5` at `l = 0°`, `v = 0.0` at `b = +90°` NGP).
#[must_use]
pub fn galactic_direction_to_uv(g: Vec3) -> [f64; 2] {
    let g = g.normalised();
    let l_rad = if g.x * g.x + g.y * g.y > 1.0e-20 { g.y.atan2(g.x) } else { 0.0 };
    let u = (0.5 + l_rad * RAD_TO_TURNS).rem_euclid(1.0);
    let v = (0.5 - g.z.clamp(-1.0, 1.0).asin() / std::f64::consts::PI).clamp(0.0, 1.0);
    [u, v]
}

/// Maps equirectangular UV `[u, v]` in `[0, 1]^2` to a unit galactic direction vector.
#[must_use]
pub fn equirect_uv_to_galactic_direction(u: f64, v: f64) -> Vec3 {
    let l_turns = u - 0.5;
    let b_turns = (0.5 - v) * 0.5;
    let (sl, cl) = sin_cos_turns(l_turns);
    let (sb, cb) = sin_cos_turns(b_turns);
    Vec3::new(cb * cl, cb * sl, sb)
}

fn galactic_unit_vector(l_deg: f64, b_deg: f64) -> Vec3 {
    let (sl, cl) = sin_cos_turns(l_deg * DEG_TO_TURNS);
    let (sb, cb) = sin_cos_turns(b_deg * DEG_TO_TURNS);
    Vec3::new(cb * cl, cb * sl, sb)
}

fn mat3_mul_vec3(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

#[inline]
fn hash_lattice3_f32(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x9e37_79b1)
        ^ (iy as u32).wrapping_mul(0x85eb_ca77)
        ^ (iz as u32).wrapping_mul(0xc2b2_ae3d)
        ^ seed.wrapping_mul(0x27d4_eb2f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    (h >> 8) as f32 * (1.0 / 16_777_215.0)
}

#[inline]
fn value_noise3_f32(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let xf = x.floor();
    let yf = y.floor();
    let zf = z.floor();
    let ix = xf as i32;
    let iy = yf as i32;
    let iz = zf as i32;
    let fx = x - xf;
    let fy = y - yf;
    let fz = z - zf;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let c000 = hash_lattice3_f32(ix, iy, iz, seed);
    let c100 = hash_lattice3_f32(ix + 1, iy, iz, seed);
    let c010 = hash_lattice3_f32(ix, iy + 1, iz, seed);
    let c110 = hash_lattice3_f32(ix + 1, iy + 1, iz, seed);
    let c001 = hash_lattice3_f32(ix, iy, iz + 1, seed);
    let c101 = hash_lattice3_f32(ix + 1, iy, iz + 1, seed);
    let c011 = hash_lattice3_f32(ix, iy + 1, iz + 1, seed);
    let c111 = hash_lattice3_f32(ix + 1, iy + 1, iz + 1, seed);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    y0 + (y1 - y0) * uz
}

#[inline]
fn fbm3_3oct(g: [f32; 3], freq: f32, seed: u32) -> f32 {
    let n0 = value_noise3_f32(g[0] * freq + 13.7, g[1] * freq + 29.3, g[2] * freq + 47.1, seed);
    let f1 = freq * 2.13;
    let n1 = value_noise3_f32(g[0] * f1 + 13.7, g[1] * f1 + 29.3, g[2] * f1 + 47.1, seed + 97);
    let f2 = f1 * 2.17;
    let n2 = value_noise3_f32(g[0] * f2 + 13.7, g[1] * f2 + 29.3, g[2] * f2 + 47.1, seed + 194);
    (0.571_428_6 * n0) + (0.285_714_3 * n1) + (0.142_857_15 * n2)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_galactic_model_fast(
    g: [f32; 3],
    l_rad: f32,
    b_rad: f32,
    lon_env: f32,
    thin_b: f32,
    thick_b: f32,
    star_clouds: f32,
    centre_clear: f32,
    rift_lon: f32,
    rift_sin2l: f32,
    wispy_b: f32,
    floor: f32,
    lmc_dir: [f32; 3],
    smc_dir: [f32; 3],
) -> [f32; 3] {
    let n_cloud = fbm3_3oct(g, 4.1, 101);
    let n_rift = value_noise3_f32(g[0] * 6.3 + 7.1, g[1] * 6.3 + 19.4, g[2] * 6.3 + 31.2, 211) * 0.65
        + value_noise3_f32(g[0] * 14.9 + 5.3, g[1] * 14.9 + 11.7, g[2] * 14.9 + 23.8, 307) * 0.35;

    let bulge = if l_rad.abs() < 1.2 && b_rad.abs() < 0.7 {
        let dl = l_rad * (1.0 / 0.28);
        let db = b_rad * (1.0 / 0.14);
        let r2_bulge = dl * dl + db * db;
        let r_bulge = r2_bulge.sqrt();
        let core_smooth = 1.0 - (-r2_bulge * 8.0).exp();
        2.8 * (-1.15 * r_bulge).exp() * (0.88 + 0.24 * (0.5 + (n_cloud - 0.5) * core_smooth))
    } else {
        0.0
    };

    let n_disk = 0.5 + (n_cloud - 0.5) * centre_clear;
    let disk_bright = (1.15 * lon_env * thin_b + star_clouds) * (0.65 + 0.70 * n_disk)
        + 0.28 * lon_env * thick_b * (0.82 + 0.36 * n_rift);

    let rift_lat = (b_rad - rift_sin2l) * (1.0 / 0.042);
    let rift_band = if rift_lat.abs() < 4.0 { (-rift_lat * rift_lat).exp() } else { 0.0 };
    let tau = (1.60 * rift_band * rift_lon * (0.45 + 0.85 * n_rift) + wispy_b * n_rift) * centre_clear;
    let ext_g = (-0.95 * tau).exp();
    let ext_r = ext_g.powf(0.757_894_75); // exp(-0.72 * tau) = exp(-0.95 * tau)^(0.72/0.95)
    let ext_b = ext_g.powf(1.284_210_6); // exp(-1.22 * tau)

    let lmc_dot = g[0] * lmc_dir[0] + g[1] * lmc_dir[1] + g[2] * lmc_dir[2];
    let smc_dot = g[0] * smc_dir[0] + g[1] * smc_dir[1] + g[2] * smc_dir[2];
    let mut magellanic = 0.0_f32;
    if lmc_dot > 0.96 {
        magellanic += 0.55 * (-(1.0 - lmc_dot) / 0.0022).exp() * (0.75 + 0.50 * n_rift);
    }
    if smc_dot > 0.98 {
        magellanic += 0.35 * (-(1.0 - smc_dot) / 0.0009).exp() * (0.75 + 0.50 * n_rift);
    }

    let r_star = bulge * 1.12 + (disk_bright + magellanic) * 0.92;
    let g_star = bulge * 0.98 + (disk_bright + magellanic) * 0.98;
    let b_star = bulge * 0.80 + (disk_bright + magellanic) * 1.14;
    [
        (r_star * ext_r + floor * 0.98).max(0.0),
        (g_star * ext_g + floor * 1.00).max(0.0),
        (b_star * ext_b + floor * 1.03).max(0.0),
    ]
}
