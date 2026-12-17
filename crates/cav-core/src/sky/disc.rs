//! Sun and Moon disc photometry, solar limb darkening, lunar Hapke–Lommel–Seeliger BRDF,
//! ROLO scaling, Jensen earthshine, and analytic circle–pixel coverage (`TASK-S21-30`,
//! `docs/research/atmosphere.md` §§2.2, 5.1, 5.2, 8.2).

use crate::photometry::Photometry;
use crate::sky::MoonState;

/// Number of knots in [`LimbDarkeningTable`] (`μ = i / 64` across `[0, 1]`).
pub const LIMB_TABLE_LEN: usize = 65;

/// Neckel & Labs (1994) 5th-order solar limb-darkening polynomial coefficients `a₀..a₅` for
/// `(680, 550, 440)` nm (`I(μ)/I(1) = Σ aₖ μᵏ`, as tabulated in Hillaire 2016 Appendix B).
/// Nonzero edge values `a₀ = [0.34685, 0.26073, 0.15248]` avoid the unphysical zero-edge artifact
/// of the Neckel (1996) `u = 1` law.
pub const NECKEL_LABS_P5_COEFFS: [[f64; 6]; 3] = [
    [0.346_85, 1.375_39, -2.044_25, 2.704_93, -1.942_90, 0.559_99],
    [0.260_73, 1.274_28, -1.303_52, 1.470_85, -0.966_18, 0.263_84],
    [0.152_48, 1.385_17, -1.496_15, 1.998_86, -1.481_55, 0.441_19],
];

/// Kieffer & Stone (2005) ROLO disk-equivalent reflectance of the Full Moon at `550 nm`
/// (`A_550 ≈ 0.12`, narrowing the `atmosphere.md` §2.2 two-route gap against corrected Hillaire
/// `0.26 lx / Ω_M` to well under `10 %`).
pub const ROLO_FULL_MOON_ALBEDO_550: f64 = 0.12;

/// Mean apparent angular radius of the Moon at 60.268 Earth radii, radians (`~0.00452` rad).
pub const MOON_MEAN_ANGULAR_RADIUS_RAD: f64 =
    crate::sky::MOON_RADIUS_M / (60.268 * crate::sky::EARTH_RADIUS_M);

/// Extraterrestrial solar total irradiance at 1 AU, `W / m²` (`atmosphere.md` §2.2).
pub const EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2: f64 = 1_361.0;

/// Luminous efficacy of solar radiation, `lm / W` (`atmosphere.md` §2.2).
pub const SOLAR_LUMINOUS_EFFICACY_LM_W: f64 = 93.7;

/// Jensen (2001) §4.2 average lunar albedo constant `C = 0.072`.
pub const JENSEN_LUNAR_ALBEDO_AVG: f64 = 0.072;

/// Jensen (2001) §4.2 Hapke opposition-surge compaction parameter `g = 0.6`.
pub const HAPKE_G: f64 = 0.6;

/// Jensen (2001) §4.2 Hapke forward-scattering coefficient `t = 0.1`.
pub const HAPKE_T: f64 = 0.1;

/// Jensen (2001) Eq. 1 maximum earthshine scalar irradiance on the Moon, `W / m²` (`0.19`).
pub const JENSEN_EARTHSHINE_MAX_W_M2: f64 = 0.19;

/// Lunar spectral reflectance ramp from `70 %` at `340 nm` to `135 %` at `740 nm`
/// (`atmosphere.md` §5.2, Jensen 2001 §4.2), evaluated at `(680, 550, 440) nm` and normalised to
/// `1.0` at `550 nm` so `G` matches [`ROLO_FULL_MOON_ALBEDO_550`].
pub const LUNAR_SPECTRAL_RAMP: [f32; 3] = [
    ((0.70 + 0.65 * (680.0 - 340.0) / 400.0) / (0.70 + 0.65 * (550.0 - 340.0) / 400.0)) as f32,
    1.0,
    ((0.70 + 0.65 * (440.0 - 340.0) / 400.0) / (0.70 + 0.65 * (550.0 - 340.0) / 400.0)) as f32,
];

/// Three-channel solar limb-darkening table `f(μ)` for `μ = √(1 − r²)` on `[0, 1]`, normalised per
/// channel so the disc mean `2 ∫₀¹ f(μ) μ dμ` equals `1.0` (`atmosphere.md` §5.1).
///
/// Multiplying the uniform-disc radiance `π / Ω` by [`Self::sample`] preserves the disc's total
/// integrated flux `(π / Ω) × Ω = π` in every channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimbDarkeningTable {
    /// Tabulated `(R, G, B)` multipliers at `μ_i = i / (LIMB_TABLE_LEN - 1)` for `i ∈ 0..65`.
    pub entries: [[f32; 3]; LIMB_TABLE_LEN],
}

impl Default for LimbDarkeningTable {
    fn default() -> Self {
        Self::neckel_labs_p5()
    }
}

impl LimbDarkeningTable {
    /// Flat `1.0` table (limb darkening disabled; `centre / mean == 1.0`, paired failing control).
    pub const UNIFORM: Self = Self { entries: [[1.0; 3]; LIMB_TABLE_LEN] };

    /// Neckel & Labs (1994) P5 limb-darkening polynomial at `(680, 550, 440) nm`, tabulated at
    /// `65` knots in `μ ∈ [0, 1]` and normalised per channel to exact unit disc mean.
    #[must_use]
    pub fn neckel_labs_p5() -> Self {
        let mut raw = [[0.0_f64; 3]; LIMB_TABLE_LEN];
        for (i, row) in raw.iter_mut().enumerate() {
            let mu = i as f64 / (LIMB_TABLE_LEN - 1) as f64;
            for (c, coeffs) in NECKEL_LABS_P5_COEFFS.iter().enumerate() {
                let mut val = 0.0_f64;
                let mut pow = 1.0_f64;
                for &ak in coeffs {
                    val += ak * pow;
                    pow *= mu;
                }
                row[c] = val.max(0.0);
            }
        }
        let means = disc_mean_f64(&raw);
        let mut entries = [[1.0_f32; 3]; LIMB_TABLE_LEN];
        for (i, row) in raw.iter().enumerate() {
            for c in 0..3 {
                entries[i][c] = (row[c] / means[c]) as f32;
            }
        }
        Self { entries }
    }

    /// Piecewise-linear lookup at `μ = √(1 − r²)` clamped to `[0, 1]`.
    #[must_use]
    pub fn sample(&self, mu: f32) -> [f32; 3] {
        let m = mu.clamp(0.0, 1.0);
        let pos = m * (LIMB_TABLE_LEN - 1) as f32;
        let i0 = (pos.floor() as usize).min(LIMB_TABLE_LEN - 2);
        let frac = (pos - i0 as f32).clamp(0.0, 1.0);
        let a = self.entries[i0];
        let b = self.entries[i0 + 1];
        [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac, a[2] + (b[2] - a[2]) * frac]
    }

    /// Disc-centre (`μ = 1`) radiance divided by disc-mean radiance for each channel `(R, G, B)`.
    #[must_use]
    pub const fn centre_to_mean(&self) -> [f32; 3] {
        self.entries[LIMB_TABLE_LEN - 1]
    }

    /// Disc-edge (`μ = 0`) radiance divided by disc-mean radiance for each channel `(R, G, B)`.
    #[must_use]
    pub const fn edge_to_mean(&self) -> [f32; 3] {
        self.entries[0]
    }

    /// Exact disc-mean integral `2 ∫₀¹ f(μ) μ dμ` of the piecewise-linear table (`[1, 1, 1]` when
    /// normalised).
    #[must_use]
    pub fn disc_mean(&self) -> [f64; 3] {
        let as_f64: [[f64; 3]; LIMB_TABLE_LEN] = std::array::from_fn(|i| self.entries[i].map(f64::from));
        disc_mean_f64(&as_f64)
    }

    /// Radial flux potential `H(u) = (0.5 / u) ∫₀^u f(√(1 − τ)) dτ` tabulated at `65` knots
    /// `u = r² = i / 64` across `[0, 1]`, enabling exact 2-D Green's-theorem integration of the
    /// limb-darkened Sun disc over any pixel quadrilateral (`H(1) = 0.5`, `H(0) = 0.5 · f(1)`).
    #[must_use]
    pub fn radial_flux_table(&self) -> [[f32; 3]; LIMB_TABLE_LEN] {
        const GL_X: [f64; 4] = [-0.861_136_31, -0.339_981_04, 0.339_981_04, 0.861_136_31];
        const GL_W: [f64; 4] = [0.347_854_85, 0.652_145_15, 0.652_145_15, 0.347_854_85];

        let mut out = [[0.0_f32; 3]; LIMB_TABLE_LEN];
        out[0] = self.centre_to_mean().map(|c| 0.5 * c);
        let mut cum = [0.0_f64; 3];
        for (i, slot) in out.iter_mut().enumerate().skip(1) {
            let u0 = (i - 1) as f64 / (LIMB_TABLE_LEN - 1) as f64;
            let u1 = i as f64 / (LIMB_TABLE_LEN - 1) as f64;
            let mu0 = (1.0 - u0).max(0.0).sqrt();
            let mu1 = (1.0 - u1).max(0.0).sqrt();
            let half = 0.5 * (mu0 - mu1);
            let mid = 0.5 * (mu0 + mu1);
            for (&x, &w) in GL_X.iter().zip(GL_W.iter()) {
                let m = mid + half * x;
                let s = self.sample(m as f32);
                let wt = half * w * m;
                for c in 0..3 {
                    cum[c] += f64::from(s[c]) * wt;
                }
            }
            *slot = std::array::from_fn(|c| (cum[c] / u1) as f32);
        }
        out
    }
}

fn disc_mean_f64(table: &[[f64; 3]; LIMB_TABLE_LEN]) -> [f64; 3] {
    let h = 1.0 / (LIMB_TABLE_LEN - 1) as f64;
    let mut sum = [0.0_f64; 3];
    for i in 0..(LIMB_TABLE_LEN - 1) {
        let mu0 = i as f64 * h;
        let mu1 = (i + 1) as f64 * h;
        let w0 = h * (2.0 * mu0 + mu1) / 3.0;
        let w1 = h * (mu0 + 2.0 * mu1) / 3.0;
        for c in 0..3 {
            sum[c] += table[i][c] * w0 + table[i + 1][c] * w1;
        }
    }
    sum
}

/// Exact centre-to-mean ratio `1 + a / 2` of Neckel (1996)'s `u = 1` law `factor = μ^a`
/// (`1.2515` at Hillaire 2016's `a_G = 0.503`), documented as the `1.25` note placeholder.
#[must_use]
pub const fn neckel_1996_u1_centre_to_mean(a: f64) -> f64 {
    1.0 + 0.5 * a
}

/// Solid angle `2π (1 − cos r)` of a circular disc of angular radius `angular_radius_rad`
/// (radians), in steradians.
#[must_use]
pub fn disc_solid_angle_rad(angular_radius_rad: f64) -> f64 {
    2.0 * std::f64::consts::PI * (1.0 - angular_radius_rad.cos())
}

/// Unattenuated uniform-disc solar radiance (`π / Ω` at default photometry), unit whites.
#[must_use]
pub fn sun_uniform_radiance(photometry: Photometry, angular_radius_rad: f64) -> f64 {
    photometry.disc_radiance(disc_solid_angle_rad(angular_radius_rad))
}

/// Unattenuated solar disc-centre `(R, G, B)` radiance (`uniform × limb.centre_to_mean()`),
/// unit whites.
#[must_use]
pub fn sun_centre_radiance(
    photometry: Photometry,
    angular_radius_rad: f64,
    limb: &LimbDarkeningTable,
) -> [f32; 3] {
    let base = sun_uniform_radiance(photometry, angular_radius_rad) as f32;
    limb.centre_to_mean().map(|k| base * k)
}

/// Jensen (2001) §4.2 / Hapke (1963) retrodirective opposition-surge factor `B(φ, g)` for lunar
/// phase angle `phase_rad ∈ [0, π]` (`0` = full Moon, `π` = new Moon) and compaction parameter `g`.
///
/// Equals `2.0` at exact opposition (`φ = 0`) and `1.0` for `φ >= π / 2`.
#[must_use]
pub fn hapke_opposition_b(phase_rad: f64, g: f64) -> f64 {
    let phi = phase_rad.abs().min(std::f64::consts::PI);
    if phi >= std::f64::consts::FRAC_PI_2 {
        return 1.0;
    }
    if phi <= 1.0e-5 {
        return 2.0;
    }
    let tan_p = phi.tan();
    let e = (-g / tan_p).exp();
    (2.0 - (tan_p / (2.0 * g)) * (1.0 - e) * (3.0 - e)).clamp(1.0, 2.0)
}

/// Hapke (1966) / Jensen (2001) §4.2 particle scattering function `S(φ)` for lunar phase angle
/// `phase_rad ∈ [0, π]` and forward-scattering parameter `t` (`0.1` default).
///
/// `S(φ) = [sin φ + (π − φ) cos φ + t (1 − cos φ)²] / π`, equal to `1.0` at full Moon (`φ = 0`).
#[must_use]
pub fn hapke_scattering_s(phase_rad: f64, t: f64) -> f64 {
    let phi = phase_rad.abs().min(std::f64::consts::PI);
    let (s, c) = phi.sin_cos();
    let one_m_c = 1.0 - c;
    (s + (std::f64::consts::PI - phi) * c + t * one_m_c * one_m_c) / std::f64::consts::PI
}

/// Analytical Lommel–Seeliger sphere phase integral
/// `Φ_LS(φ) = 1 − sin(φ/2) tan(φ/2) ln(cot(φ/4))` for `φ ∈ [0, π]` (`1.0` at `φ = 0`, `0.0` at
/// `φ = π`).
#[must_use]
pub fn lommel_seeliger_phase_integral(phase_rad: f64) -> f64 {
    let phi = phase_rad.abs().min(std::f64::consts::PI);
    if phi <= 1.0e-5 {
        return 1.0;
    }
    if phi >= std::f64::consts::PI - 1.0e-5 {
        return 0.0;
    }
    let half = 0.5 * phi;
    let quarter = 0.25 * phi;
    let cot_q = quarter.cos() / quarter.sin();
    (1.0 - half.sin() * half.tan() * cot_q.ln()).clamp(0.0, 1.0)
}

/// Jensen (2001) Eq. 1 earthshine irradiance on the Moon (`W / m²`) at lunar phase angle
/// `phase_rad ∈ [0, π]` (`0` at full Moon, `π` at new Moon / full Earth):
/// `E_em = 0.19 · 0.5 [1 − sin((π − φ)/2) tan((π − φ)/2) ln(cot((π − φ)/4))]`.
#[must_use]
pub fn jensen_earthshine_w_m2(phase_rad: f64) -> f64 {
    let earth_phase = (std::f64::consts::PI - phase_rad.abs()).clamp(0.0, std::f64::consts::PI);
    JENSEN_EARTHSHINE_MAX_W_M2 * 0.5 * lommel_seeliger_phase_integral(earth_phase)
}

/// Unattenuated (top-of-atmosphere) Full-Moon disc radiance `(R, G, B)` in unit whites anchored to
/// [`ROLO_FULL_MOON_ALBEDO_550`] (`0.12`, giving `0.1530` in green at default photometry and
/// `0.1261` after `50 km` zenith transmittance).
#[must_use]
pub fn full_moon_toa_radiance(photometry: Photometry) -> [f32; 3] {
    let extra_sun_lux = EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2 * SOLAR_LUMINOUS_EFFICACY_LM_W;
    let g_toa = (ROLO_FULL_MOON_ALBEDO_550 * (extra_sun_lux / photometry.unit_white_lux)) as f32;
    LUNAR_SPECTRAL_RAMP.map(|s| g_toa * s)
}

/// Unattenuated (top-of-atmosphere) lunar surface radiance `(R, G, B)` in unit whites at local
/// surface cosines `cos_i = N · sun_dir` and `cos_r = N · (−moon_dir)` and lunar phase angle
/// `phase_rad ∈ [0, π]` (`0` = full, `π` = new), combining Jensen (2001) §4.2
/// Hapke–Lommel–Seeliger sunlight reflection and Eq. 1 earthshine.
#[must_use]
pub fn moon_surface_radiance(
    photometry: Photometry,
    phase_rad: f64,
    cos_i: f64,
    cos_r: f64,
    include_earthshine: bool,
) -> [f32; 3] {
    let full = full_moon_toa_radiance(photometry);
    let b = hapke_opposition_b(phase_rad, HAPKE_G);
    let s = hapke_scattering_s(phase_rad, HAPKE_T);
    let sun_term = if cos_i > 0.0 && cos_r > 0.0 { b * s * (cos_i / (cos_i + cos_r)) } else { 0.0 };
    let earth_term = if include_earthshine {
        jensen_earthshine_w_m2(phase_rad) / EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2
    } else {
        0.0
    };
    let factor = (sun_term + earth_term) as f32;
    full.map(|c| c * factor)
}

/// Dimensionless Moon-to-Sun extraterrestrial spectral irradiance ratio `[E_moon / E_sun; 3]` for
/// driving the Moon as a second directional light in [`crate::atmosphere::AtmosphereLuts`]
/// (`atmosphere.md` §5.2).
#[must_use]
pub fn moon_atmosphere_irradiance_over_sun(moon: &MoonState, include_earthshine: bool) -> [f32; 3] {
    let omega_m = disc_solid_angle_rad(moon.angular_radius_rad);
    let phase = (std::f64::consts::PI - moon.elongation_rad).clamp(0.0, std::f64::consts::PI);
    let b = hapke_opposition_b(phase, HAPKE_G);
    let s = hapke_scattering_s(phase, HAPKE_T);
    let phi_ls = lommel_seeliger_phase_integral(phase);
    let sun_phase_factor = 0.5 * b * s * phi_ls;
    let earth_factor = if include_earthshine {
        jensen_earthshine_w_m2(phase) / EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2
    } else {
        0.0
    };
    let ratio_550 = (ROLO_FULL_MOON_ALBEDO_550
        * (omega_m / std::f64::consts::PI)
        * (sun_phase_factor + earth_factor)) as f32;
    LUNAR_SPECTRAL_RAMP.map(|k| ratio_550 * k)
}

/// Signed `[area, ∫x dA, ∫y dA]` contribution of one directed edge `a -> b` against the **unit**
/// circle `x² + y² = 1` via Green's theorem.
#[inline]
fn unit_circle_edge_moments(a: [f32; 2], b: [f32; 2]) -> [f32; 3] {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let qa = dx * dx + dy * dy;
    if qa <= 1.0e-20 {
        return [0.0; 3];
    }
    let tri_or_arc = |p: [f32; 2], q: [f32; 2], inside: bool| -> [f32; 3] {
        let cross = p[0] * q[1] - p[1] * q[0];
        if inside {
            let da = 0.5 * cross;
            [da, (p[0] + q[0]) * cross / 6.0, (p[1] + q[1]) * cross / 6.0]
        } else {
            let dot = p[0] * q[0] + p[1] * q[1];
            let da = 0.5 * cross.atan2(dot);
            let pl = (p[0] * p[0] + p[1] * p[1]).max(1.0e-20).sqrt();
            let ql = (q[0] * q[0] + q[1] * q[1]).max(1.0e-20).sqrt();
            let px_hat = p[0] / pl;
            let py_hat = p[1] / pl;
            let qx_hat = q[0] / ql;
            let qy_hat = q[1] / ql;
            [da, (qy_hat - py_hat) / 3.0, (px_hat - qx_hat) / 3.0]
        }
    };
    let inv_qa = 1.0 / qa;
    let t_mid = -(a[0] * dx + a[1] * dy) * inv_qa;
    let mx = a[0] + t_mid * dx;
    let my = a[1] + t_mid * dy;
    let h2 = 1.0 - (mx * mx + my * my);
    if h2 <= 0.0 {
        return tri_or_arc(a, b, false);
    }
    let t_half = (h2 * inv_qa).sqrt();
    let t_lo = t_mid - t_half;
    let t_hi = t_mid + t_half;
    if t_hi <= 0.0 || t_lo >= 1.0 {
        return tri_or_arc(a, b, false);
    }
    if t_lo <= 0.0 && t_hi >= 1.0 {
        return tri_or_arc(a, b, true);
    }
    let u0 = t_lo.max(0.0);
    let u1 = t_hi.min(1.0);
    let p0 = [a[0] + u0 * dx, a[1] + u0 * dy];
    let p1 = [a[0] + u1 * dx, a[1] + u1 * dy];
    let mut m = [0.0_f32; 3];
    if u0 > 0.0 {
        let seg = tri_or_arc(a, p0, false);
        for c in 0..3 {
            m[c] += seg[c];
        }
    }
    if u1 > u0 {
        let seg = tri_or_arc(p0, p1, true);
        for c in 0..3 {
            m[c] += seg[c];
        }
    }
    if u1 < 1.0 {
        let seg = tri_or_arc(p1, b, false);
        for c in 0..3 {
            m[c] += seg[c];
        }
    }
    m
}

/// Exact analytic coverage fraction in `[0, 1]` and normalised 2-D overlap centroid `[x, y]` (in
/// units of `radius`, `|[x, y]| <= 1`) of `corners ∩ disc(0, radius)`.
#[must_use]
pub fn circle_quad_coverage_and_centroid(corners: [[f32; 2]; 4], radius: f32) -> (f32, [f32; 2]) {
    if !(radius.is_finite() && radius > 0.0) {
        return (0.0, [0.0, 0.0]);
    }
    let inv_r = 1.0 / radius;
    let v = corners.map(|p| [p[0] * inv_r, p[1] * inv_r]);
    let mut quad_area = 0.0_f32;
    let mut moments = [0.0_f32; 3];
    for k in 0..4 {
        let a = v[k];
        let b = v[(k + 1) & 3];
        quad_area += 0.5 * (a[0] * b[1] - a[1] * b[0]);
        let em = unit_circle_edge_moments(a, b);
        for c in 0..3 {
            moments[c] += em[c];
        }
    }
    if quad_area.abs() <= 1.0e-20 {
        return (0.0, [0.0, 0.0]);
    }
    let cov = (moments[0] / quad_area).clamp(0.0, 1.0);
    if moments[0].abs() <= 1.0e-20 || cov <= 0.0 {
        return (cov, [0.0, 0.0]);
    }
    let cx = (moments[1] / moments[0]).clamp(-1.0, 1.0);
    let cy = (moments[2] / moments[0]).clamp(-1.0, 1.0);
    (cov, [cx, cy])
}

/// Exact analytic fraction in `[0, 1]` of the convex quadrilateral `corners` covered by a circular
/// disc of `radius > 0` centred at the origin `(0, 0)` (exact `f32` twin of
/// `circle_quad_coverage` in `sky.wgsl`).
///
/// Normalises coordinates by `1 / radius` so even sub-pixel discs (`1e-5` rad) retain full `f32`
/// mantissa precision.
#[must_use]
pub fn circle_quad_coverage(corners: [[f32; 2]; 4], radius: f32) -> f32 {
    circle_quad_coverage_and_centroid(corners, radius).0
}

fn sample_radial_h(table: &[[f32; 3]; LIMB_TABLE_LEN], r2: f32) -> [f32; 3] {
    let u = r2.clamp(0.0, 1.0);
    let pos = u * (LIMB_TABLE_LEN - 1) as f32;
    let i0 = (pos.floor() as usize).min(LIMB_TABLE_LEN - 2);
    let frac = (pos - i0 as f32).clamp(0.0, 1.0);
    let a = table[i0];
    let b = table[i0 + 1];
    [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac, a[2] + (b[2] - a[2]) * frac]
}

fn limb_edge_flux_rgb(a: [f32; 2], b: [f32; 2], radial_flux: &[[f32; 3]; LIMB_TABLE_LEN]) -> [f32; 3] {
    const NODES: [f32; 3] = [0.112_701_67, 0.5, 0.887_298_33];
    const WEIGHTS: [f32; 3] = [5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0];

    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let qa = dx * dx + dy * dy;
    if qa <= 1.0e-20 {
        return [0.0; 3];
    }
    let seg_in = |p: [f32; 2], q: [f32; 2]| -> [f32; 3] {
        let cr = p[0] * q[1] - p[1] * q[0];
        if cr.abs() <= 1.0e-20 {
            return [0.0; 3];
        }
        let mut acc = [0.0_f32; 3];
        for (&s, &w) in NODES.iter().zip(WEIGHTS.iter()) {
            let rx = p[0] + (q[0] - p[0]) * s;
            let ry = p[1] + (q[1] - p[1]) * s;
            let h = sample_radial_h(radial_flux, rx * rx + ry * ry);
            for c in 0..3 {
                acc[c] += w * h[c];
            }
        }
        [cr * acc[0], cr * acc[1], cr * acc[2]]
    };
    let seg_out = |p: [f32; 2], q: [f32; 2]| -> [f32; 3] {
        let cr = p[0] * q[1] - p[1] * q[0];
        let v = 0.5 * cr.atan2(p[0] * q[0] + p[1] * q[1]);
        [v, v, v]
    };

    let inv_qa = 1.0 / qa;
    let t_mid = -(a[0] * dx + a[1] * dy) * inv_qa;
    let mx = a[0] + t_mid * dx;
    let my = a[1] + t_mid * dy;
    let h2 = 1.0 - (mx * mx + my * my);
    if h2 <= 0.0 {
        return seg_out(a, b);
    }
    let t_half = (h2 * inv_qa).sqrt();
    let t_lo = t_mid - t_half;
    let t_hi = t_mid + t_half;
    if t_hi <= 0.0 || t_lo >= 1.0 {
        return seg_out(a, b);
    }
    if t_lo <= 0.0 && t_hi >= 1.0 {
        return seg_in(a, b);
    }
    let u0 = t_lo.max(0.0);
    let u1 = t_hi.min(1.0);
    let p0 = [a[0] + u0 * dx, a[1] + u0 * dy];
    let p1 = [a[0] + u1 * dx, a[1] + u1 * dy];
    let mut tot = [0.0_f32; 3];
    if u0 > 0.0 {
        let s = seg_out(a, p0);
        for c in 0..3 {
            tot[c] += s[c];
        }
    }
    if u1 > u0 {
        let s = seg_in(p0, p1);
        for c in 0..3 {
            tot[c] += s[c];
        }
    }
    if u1 < 1.0 {
        let s = seg_out(p1, b);
        for c in 0..3 {
            tot[c] += s[c];
        }
    }
    tot
}

/// Exact 2-D Green's-theorem integral `[R, G, B]` of `limb(μ) / area(corners)` over
/// `corners ∩ disc(0, radius)` using a tabulated radial potential `radial_flux`
/// ([`LimbDarkeningTable::radial_flux_table`]), conserving total disc flux to floating-point
/// precision at all angular diameters.
#[must_use]
pub fn circle_quad_limb_coverage(
    corners: [[f32; 2]; 4],
    radius: f32,
    radial_flux: &[[f32; 3]; LIMB_TABLE_LEN],
) -> [f32; 3] {
    if !(radius.is_finite() && radius > 0.0) {
        return [0.0; 3];
    }
    let inv_r = 1.0 / radius;
    let v = corners.map(|p| [p[0] * inv_r, p[1] * inv_r]);
    let mut quad_area = 0.0_f32;
    let mut flux = [0.0_f32; 3];
    for k in 0..4 {
        let a = v[k];
        let b = v[(k + 1) & 3];
        quad_area += 0.5 * (a[0] * b[1] - a[1] * b[0]);
        let ef = limb_edge_flux_rgb(a, b, radial_flux);
        for c in 0..3 {
            flux[c] += ef[c];
        }
    }
    if quad_area.abs() <= 1.0e-20 {
        return [0.0; 3];
    }
    flux.map(|val| (val / quad_area).max(0.0))
}
