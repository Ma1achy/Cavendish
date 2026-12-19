//! Woodworth interaural time difference (ITD), portable `arcsin`, listener camera frame basis,
//! and the 3-band complementary head-shadow shelving filter calibrated against the MIT KEMAR
//! compact horizontal ILD dataset (`TASK-S31-03`, `docs/research/audio.md` §2.6).
//!
//! Coordinate frame and sign conventions:
//! - World coordinates are right-handed metres `(x east, y north, z up)`;
//! - Listener local frame at identity [`cav_core::maths::Pose`] (`Quat::IDENTITY`):
//!   - `+X` = listener's **right ear** (`right` axis),
//!   - `+Y` = listener's **forward** gaze (`forward` axis, azimuth `0°`),
//!   - `+Z` = listener's **up** (`up` axis, elevation `+90°`), matching `cav_sim`'s
//!     `ViewSpec::basis` (`right × forward = up`);
//! - Lateral coordinate `u = (direction_to_source · right).clamp(-1.0, 1.0)`:
//!   - `u > 0` means the source is on the listener's **right** (azimuth `0° .. 180°` in the right
//!     hemisphere): the right ear is the near ear (arrives **earlier** and **louder**), and
//!     [`woodworth_itd_seconds`] is **positive** (`tau_left - tau_right > 0`, matching
//!     `docs/research/audio/audio_hrtf.py` lines 77 & 120);
//!   - `u < 0` means the source is on the listener's **left**: the left ear arrives earlier and
//!     louder, and [`woodworth_itd_seconds`] is **negative**;
//!   - `u == 0` (straight ahead, straight behind, or directly overhead/underneath on the median
//!     plane): `ITD = 0.0 s` and `ILD = 0.0 dB` identically across all frequencies.

use std::f64::consts::FRAC_PI_2;

use cav_core::acoustics::{db_to_amplitude_gain, portable_log10};
use cav_core::maths::{Pose, Quat, Vec3};

use crate::{
    AmbisonicOrder, HrtfInterpolation, OnePole, OnePoleBands, QualityRung, SAMPLE_RATE, SAMPLE_RATE_HZ,
};

/// Effective spherical head radius `a` fitted to the MIT KEMAR compact horizontal HRIRs
/// (`10.24 cm` = `0.1024 m`, `27.5 µs` RMS residual across `0° … 180°`;
/// `docs/research/audio.md` §2.6, `docs/research/audio/audio_hrtf.out.txt` E1).
pub const WOODWORTH_HEAD_RADIUS_M: f64 = 0.1024;

/// Low-frequency diffraction crossover of [`HeadShadowShelf`], hertz (`200.0 Hz`): wavelengths
/// much larger than the `20.5 cm` head diameter diffract around the head with `0 dB` ILD.
pub const HEAD_SHADOW_LOW_CUTOFF_HZ: f64 = 200.0;

/// High-frequency head/pinna shadow shelf corner of [`HeadShadowShelf`], hertz (`2 800.0 Hz`),
/// transitioning from the `~6 dB` mid-band baffle/Arago plateau (`500 Hz … 2 kHz`) to the deep
/// `10 … 19 dB` shadow at `4 … 8 kHz` (`docs/research/audio.md` §2.6).
pub const HEAD_SHADOW_HIGH_CUTOFF_HZ: f64 = 2_800.0;

/// Equal-power centre amplitude `1 / sqrt(2)` (`-3.0103 dB` per channel, so `left^2 + right^2 = 1`
/// for a dead-ahead source at `u = 0`).
pub const CENTRE_EAR_GAIN: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Horizontal azimuths (degrees, `0°` = front, `90°` = right, `180°` = rear) of the MIT KEMAR
/// compact elevation-0 reference ITD points (`docs/research/audio/audio_hrtf.out.txt` E1).
pub const KEMAR_ITD_AZIMUTHS_DEG: [f64; 7] = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0];

/// Measured horizontal KEMAR compact ITDs in microseconds at [`KEMAR_ITD_AZIMUTHS_DEG`]
/// (`docs/research/audio/audio_hrtf.out.txt` E1 & E3).
pub const KEMAR_ITD_US: [f64; 7] = [0.0, 293.4, 610.8, 702.9, 602.0, 259.0, 0.0];

/// Horizontal azimuths (degrees) of the MIT KEMAR compact elevation-0 ILD table
/// (`docs/research/audio/audio_hrtf.out.txt` E2).
pub const KEMAR_ILD_AZIMUTHS_DEG: [f64; 5] = [0.0, 30.0, 60.0, 90.0, 120.0];

/// Octave-band centre frequencies (hertz) of the MIT KEMAR compact elevation-0 ILD table
/// (`docs/research/audio/audio_hrtf.out.txt` E2).
pub const KEMAR_ILD_FREQS_HZ: [f64; 5] = [500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0];

/// Measured horizontal KEMAR compact ILDs (`dB`, near-ear minus far-ear) indexed by
/// `[freq_idx][azimuth_idx]` over [`KEMAR_ILD_FREQS_HZ`] × [`KEMAR_ILD_AZIMUTHS_DEG`]
/// (`docs/research/audio/audio_hrtf.out.txt` E2).
pub const KEMAR_ILD_DB: [[f64; 5]; 5] = [
    [0.0, 3.7, 5.2, 5.4, 5.8],     // 500 Hz
    [0.0, 6.6, 7.7, 5.9, 9.6],     // 1 000 Hz
    [0.0, 7.2, 13.8, 7.8, 13.2],   // 2 000 Hz
    [0.0, 9.8, 12.6, 9.9, 9.4],    // 4 000 Hz
    [0.0, 13.0, 21.8, 19.4, 18.3], // 8 000 Hz
];

/// Binaural Woodworth interaural delay plus 3-band head-shadow or stereo speaker output mode
/// (`docs/research/audio.md` §2.6, §9.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AudioOutputMode {
    /// Binaural headphone playback: Woodworth ITD + head-shadow shelf at `R1`/`R2` and per-path
    /// HRIR convolution + diffuse ambisonics at `R3`/`R4` (`48 000 Hz`).
    #[default]
    Headphones,
    /// Stereo speaker playback: constant-power panning (`SpatialMode::EqualPower`, zero ITD) with
    /// distance attenuation, occlusion, echoes, and orthonormal stereo reverb without HRTF.
    Speakers,
}

impl AudioOutputMode {
    /// All supported output modes in UI display order.
    pub const ALL: [Self; 2] = [Self::Headphones, Self::Speakers];

    /// Canonical lowercase CLI/console name (`"headphones"` or `"speakers"`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Headphones => "headphones",
            Self::Speakers => "speakers",
        }
    }

    /// Parses `"headphones"` or `"speakers"` (case-insensitive).
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        let trimmed = word.trim();
        if trimmed.eq_ignore_ascii_case("headphones") || trimmed.eq_ignore_ascii_case("headphone") {
            Some(Self::Headphones)
        } else if trimmed.eq_ignore_ascii_case("speakers") || trimmed.eq_ignore_ascii_case("speaker") {
            Some(Self::Speakers)
        } else {
            None
        }
    }

    /// Selects the [`SpatialMode`] appropriate for `(self, rung, sample_rate_hz)`.
    #[must_use]
    pub const fn spatial_mode_for(self, rung: QualityRung, sample_rate_hz: u32) -> SpatialMode {
        match self {
            Self::Speakers => SpatialMode::EqualPower,
            Self::Headphones => match rung {
                QualityRung::R0 | QualityRung::R1 | QualityRung::R2 => SpatialMode::WoodworthHeadShadow,
                QualityRung::R3 => {
                    if sample_rate_hz == SAMPLE_RATE_HZ {
                        SpatialMode::Hrtf(HrtfInterpolation::Nearest)
                    } else {
                        SpatialMode::WoodworthHeadShadow
                    }
                }
                QualityRung::R4 => {
                    if sample_rate_hz == SAMPLE_RATE_HZ {
                        SpatialMode::Hrtf(HrtfInterpolation::TimeAligned)
                    } else {
                        SpatialMode::WoodworthHeadShadow
                    }
                }
            },
        }
    }

    /// Selects the diffuse [`AmbisonicOrder`] for `(self, rung)` (`None` for speakers so FDN
    /// reverb stays orthonormal stereo without binaural HRIR decoding).
    #[must_use]
    pub const fn diffuse_order_for(self, rung: QualityRung) -> Option<AmbisonicOrder> {
        match self {
            Self::Speakers => None,
            Self::Headphones => rung.recommended_diffuse_order(),
        }
    }
}

/// Spatialisation mode for `R1`–`R4` direct sound (`docs/research/audio.md` §2.6, §9.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpatialMode {
    /// Binaural Woodworth interaural delay plus the 3-band head-shadow shelving filter
    /// (default headphones mode for `R1`).
    #[default]
    WoodworthHeadShadow,
    /// Frequency-flat constant-power stereo panning with zero ITD (stereo speakers mode, and the
    /// `SA-5` / `R1-KEMAR` panning control arm).
    EqualPower,
    /// Woodworth interaural delay with unity `0 dB` ILD across all frequencies (control arm
    /// isolating ITD from the head-shadow shelf).
    WoodworthNoShelf,
    /// Direct time-domain `48 000 Hz` HRIR FIR convolution (`Nearest` or Kistler & Wightman
    /// `TimeAligned` minimum-phase + excess-ITD interpolation; `TASK-S31-04`, `SA-5`).
    Hrtf(HrtfInterpolation),
    /// Direct point-source path encoded and decoded through a low-order spherical-harmonic
    /// ambisonic intermediate (`SA-5b` paired control arm: `Order1` fails `<= 30 µs` with
    /// `> 100 µs` ITD RMS error, while `Order3` achieves `<= 15 µs`).
    AmbisonicDirect(AmbisonicOrder),
}

/// Portable bit-exact principal inverse sine `arcsin(x)` in radians (`[-pi / 2, +pi / 2]`) for
/// `x in [-1.0, 1.0]`, computed using **only** `+`, `-`, `*`, `/` and `sqrt` (`< 1 ulp` across
/// `[-1.0, 1.0]`, identical bits on native and WebAssembly targets).
///
/// Values slightly outside `[-1.0, 1.0]` from vector dot-product rounding are clamped to
/// `[-1.0, 1.0]`; `NaN` propagates as `NaN`.
#[must_use]
pub fn portable_asin(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let clamped = x.clamp(-1.0, 1.0);
    let a = clamped.abs();
    // Exact half-angle reductions keep the polynomial argument |w| <= sin(pi / 24) ≈ 0.1305.
    let (reduced, complement) = if a > 0.5 { ((0.5 * (1.0 - a)).sqrt(), true) } else { (a, false) };
    let u = half_sine(reduced);
    let w = half_sine(u);
    let w2 = w * w;
    // Exact rational Taylor coefficients of arcsin(w) / w through w^16:
    // 1 + (1/6) w^2 + (3/40) w^4 + (5/112) w^6 + (35/1152) w^8 + (63/2816) w^10
    //   + (231/13312) w^12 + (143/10240) w^14 + (6435/557056) w^16.
    let mut poly = 6_435.0 / 557_056.0;
    for &(num, den) in &[
        (143.0, 10_240.0),
        (231.0, 13_312.0),
        (63.0, 2_816.0),
        (35.0, 1_152.0),
        (5.0, 112.0),
        (3.0, 40.0),
        (1.0, 6.0),
    ] {
        poly = poly * w2 + (num / den);
    }
    poly = poly * w2 + 1.0;
    let alpha = 4.0 * w * poly;
    let mag = if complement { FRAC_PI_2 - 2.0 * alpha } else { alpha };
    if clamped < 0.0 { -mag } else { mag }
}

/// Exact half-angle sine `sin(alpha / 2) = sin(alpha) / sqrt(2 * (1 + sqrt(1 - sin^2(alpha))))`
/// without cancellation near `0`, using only `+ - * / sqrt`.
#[inline]
fn half_sine(s: f64) -> f64 {
    let one_minus = (1.0 - s * s).max(0.0);
    s / (2.0 * (1.0 + one_minus.sqrt())).sqrt()
}

/// Extracts the listener's world-frame orthonormal basis `(right, forward, up)` from `pose`
/// (`right = +X` toward the right ear, `forward = +Y` gaze, `up = +Z` crown).
#[must_use]
pub fn listener_basis(pose: Pose) -> (Vec3, Vec3, Vec3) {
    (pose.rotation.rotate(Vec3::X), pose.rotation.rotate(Vec3::Y), pose.rotation.rotate(Vec3::Z))
}

/// Builds a listener [`Pose`] at world position `eye` (metres) from camera vectors `to_eye` (unit
/// vector from camera target toward `eye`, so gaze is `forward = -to_eye`), `right` (to the right
/// of the view) and `up` (up the view), matching `cav_sim::ViewSpec::basis` using only
/// `+ - * / sqrt` (Shepperd's quaternion extraction).
#[must_use]
pub fn listener_pose_from_camera_basis(
    eye: [f64; 3],
    to_eye: [f64; 3],
    right: [f64; 3],
    up: [f64; 3],
) -> Pose {
    let r = Vec3::new(right[0], right[1], right[2]).normalised();
    let f = Vec3::new(-to_eye[0], -to_eye[1], -to_eye[2]).normalised();
    let u = Vec3::new(up[0], up[1], up[2]).normalised();
    if r == Vec3::ZERO || f == Vec3::ZERO || u == Vec3::ZERO {
        return Pose::at(Vec3::new(eye[0], eye[1], eye[2]));
    }
    // Columns of rotation matrix R are [r | f | u]:
    // R00=r.x, R01=f.x, R02=u.x
    // R10=r.y, R11=f.y, R12=u.y
    // R20=r.z, R21=f.z, R22=u.z
    let trace = r.x + f.y + u.z;
    let quat = if trace > 0.0 {
        let s = 2.0 * (1.0 + trace).sqrt();
        Quat { w: 0.25 * s, x: (f.z - u.y) / s, y: (u.x - r.z) / s, z: (r.y - f.x) / s }
    } else if r.x >= f.y && r.x >= u.z {
        let s = 2.0 * (1.0 + r.x - f.y - u.z).max(0.0).sqrt();
        Quat { w: (f.z - u.y) / s, x: 0.25 * s, y: (f.x + r.y) / s, z: (u.x + r.z) / s }
    } else if f.y >= u.z {
        let s = 2.0 * (1.0 + f.y - r.x - u.z).max(0.0).sqrt();
        Quat { w: (u.x - r.z) / s, x: (f.x + r.y) / s, y: 0.25 * s, z: (u.y + f.z) / s }
    } else {
        let s = 2.0 * (1.0 + u.z - r.x - f.y).max(0.0).sqrt();
        Quat { w: (r.y - f.x) / s, x: (u.x + r.z) / s, y: (u.y + f.z) / s, z: 0.25 * s }
    };
    let n = (quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z).sqrt();
    let rotation = if n > 0.0 {
        Quat { w: quat.w / n, x: quat.x / n, y: quat.y / n, z: quat.z / n }
    } else {
        Quat::IDENTITY
    };
    Pose { position: Vec3::new(eye[0], eye[1], eye[2]), rotation }
}

/// Signed lateral coordinate `u = (dir · right).clamp(-1.0, 1.0)` in `[-1.0, 1.0]` (`+1` = due
/// right of listener, `0` = median plane, `-1` = due left) for a world-space vector
/// `listener_to_source`. Returns `0.0` when `listener_to_source` has zero length.
#[must_use]
pub fn lateral_coordinate(listener_pose: Pose, listener_to_source: Vec3) -> f64 {
    let dir = listener_to_source.normalised();
    if dir == Vec3::ZERO {
        return 0.0;
    }
    let (right, _, _) = listener_basis(listener_pose);
    dir.dot(right).clamp(-1.0, 1.0)
}

/// Woodworth spherical-head interaural time difference `ITD = sign(u) * (a / c) * (theta + |u|)`
/// (`theta = arcsin(|u|) in [0, pi / 2]`) in **seconds** (`docs/research/audio.md` §2.6,
/// `docs/research/audio/audio_hrtf.py` E1).
///
/// Positive when `lateral_u > 0` (source on the listener's right: left ear arrives later than
/// right ear by `ITD`). Returns `0.0` if `sound_speed_m_s <= 0.0` or `head_radius_m <= 0.0`.
#[must_use]
pub fn woodworth_itd_seconds(lateral_u: f64, head_radius_m: f64, sound_speed_m_s: f64) -> f64 {
    if !(lateral_u.is_finite() && head_radius_m > 0.0 && sound_speed_m_s > 0.0) {
        return 0.0;
    }
    let u = lateral_u.clamp(-1.0, 1.0);
    let abs_u = u.abs();
    let theta = portable_asin(abs_u);
    let mag = (head_radius_m / sound_speed_m_s) * (theta + abs_u);
    if u >= 0.0 { mag } else { -mag }
}

/// Per-ear 3-band linear amplitude targets `(left_gains, right_gains)` (`[dc, mid, high]` for
/// [`HeadShadowShelf`]) as a `C^1`-smooth function of `lateral_u in [-1.0, 1.0]`.
///
/// - At `lateral_u == 0.0` (median plane: `0°` or `180°`), both ears receive
///   `[CENTRE_EAR_GAIN; 3]` (`1 / sqrt(2)`), giving `0`-ulp flat frequency response and `0.0 dB`
///   ILD;
/// - Below [`HEAD_SHADOW_LOW_CUTOFF_HZ`] (`200 Hz`), both ears hold [`CENTRE_EAR_GAIN`] (`0.0 dB`
///   DC ILD, conserving bass power);
/// - Across `500 Hz … 2 kHz`, the near/far ratio produces the `~6 dB` spherical baffle/Arago
///   plateau at `90°`;
/// - Above [`HEAD_SHADOW_HIGH_CUTOFF_HZ`] (`2 800 Hz`), the far ear rolls off into the `10 … 19 dB`
///   head shadow (`4 … 8 kHz`).
#[must_use]
pub fn head_shadow_ear_gains(lateral_u: f64) -> ([f64; 3], [f64; 3]) {
    if !lateral_u.is_finite() || lateral_u == 0.0 {
        let flat = [CENTRE_EAR_GAIN; 3];
        return (flat, flat);
    }
    let u = lateral_u.clamp(-1.0, 1.0);
    // C^1-smooth signed warp sigma in [-1, 1]: sigma(0) = 0, sigma(±0.5) = ±2/3, sigma(±1) = ±1.
    let sigma = (2.0 * u) / (1.0 + u.abs());
    let right = ear_shelf_for_sigma(sigma);
    let left = ear_shelf_for_sigma(-sigma);
    (left, right)
}

#[inline]
fn ear_shelf_for_sigma(sigma: f64) -> [f64; 3] {
    let s2 = sigma * sigma;
    // Mid-band dB relative to CENTRE_EAR_GAIN: +2.4 dB at sigma = +1 (near), -4.2 dB at -1 (far).
    let mid_db = -0.9 * s2 + 3.3 * sigma;
    let g_mid = CENTRE_EAR_GAIN * db_to_amplitude_gain(-mid_db);
    // High-band linear multiplier relative to CENTRE_EAR_GAIN: 1.54 (+3.75 dB) at sigma = +1,
    // 1.00 exact at sigma = 0, and 0.00 (deep far-ear pinna/head shadow) at sigma = -1.
    let hf_factor = (1.0 + 0.77 * sigma - 0.23 * s2).max(0.0);
    let g_hf = CENTRE_EAR_GAIN * hf_factor;
    [CENTRE_EAR_GAIN, g_mid, g_hf]
}

/// Exact discrete-time ILD (`dB`, near-ear minus far-ear: positive when right ear is louder) of
/// [`HeadShadowShelf`] at `frequency_hz` and `lateral_u` for `sample_rate_hz`, evaluated directly
/// from [`OnePole::cutoff_to_coeff`] and [`cav_core::trig::sin_cos_turns`].
#[must_use]
pub fn head_shadow_ild_db(frequency_hz: f64, lateral_u: f64, sample_rate_hz: f64) -> f64 {
    let (left_g, right_g) = head_shadow_ear_gains(lateral_u);
    let a_low = OnePole::cutoff_to_coeff(HEAD_SHADOW_LOW_CUTOFF_HZ, sample_rate_hz);
    let a_high = OnePole::cutoff_to_coeff(HEAD_SHADOW_HIGH_CUTOFF_HZ, sample_rate_hz);
    let (re_l, im_l) = shelf_3band_response(frequency_hz, sample_rate_hz, a_low, a_high, &left_g);
    let (re_r, im_r) = shelf_3band_response(frequency_hz, sample_rate_hz, a_low, a_high, &right_g);
    let mag_sq_l = re_l * re_l + im_l * im_l;
    let mag_sq_r = re_r * re_r + im_r * im_r;
    10.0 * portable_log10(mag_sq_r / mag_sq_l)
}

/// Effective low-frequency (`<= 1 500 Hz`) interaural phase/cross-correlation delay (`seconds`,
/// positive when the left ear lags the right ear) introduced by [`HeadShadowShelf`]'s causal
/// minimum-phase IIR crossovers at `lateral_u` and `sample_rate_hz`.
///
/// Subtracting this minimum-phase delay from [`woodworth_itd_seconds`] yields the pure excess
/// propagation delay so that the composite binaural output (excess delay + minimum-phase head
/// shadow) reproduces [`woodworth_itd_seconds`] across all azimuths (`0.0 s` exact at `u == 0`).
#[must_use]
pub fn head_shadow_itd_bias_seconds(lateral_u: f64, sample_rate_hz: f64) -> f64 {
    if !lateral_u.is_finite() || lateral_u == 0.0 || !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return 0.0;
    }
    const N_QUAD: usize = 24;
    const F_MAX_HZ: f64 = 1_875.0;
    const F_FLAT_HZ: f64 = 1_125.0;
    const F_ROLL_HZ: f64 = 750.0;

    let (left_g, right_g) = head_shadow_ear_gains(lateral_u);
    let a_low = OnePole::cutoff_to_coeff(HEAD_SHADOW_LOW_CUTOFF_HZ, sample_rate_hz);
    let a_high = OnePole::cutoff_to_coeff(HEAD_SHADOW_HIGH_CUTOFF_HZ, sample_rate_hz);

    let mut freqs_hz = [0.0; N_QUAD];
    let mut z_re = [0.0; N_QUAD];
    let mut z_im = [0.0; N_QUAD];
    let mut num0 = 0.0;
    let mut den0 = 0.0;

    for k in 0..N_QUAD {
        let fk = ((k as f64) + 0.5) * (F_MAX_HZ / (N_QUAD as f64));
        freqs_hz[k] = fk;
        let wf = if fk <= F_FLAT_HZ {
            1.0
        } else {
            let turns = 0.5 * (fk - F_FLAT_HZ) / F_ROLL_HZ;
            0.5 * (1.0 + cav_core::trig::cos_turns(turns))
        };
        let w2 = wf * wf;
        let (re_l, im_l) = shelf_3band_response(fk, sample_rate_hz, a_low, a_high, &left_g);
        let (re_r, im_r) = shelf_3band_response(fk, sample_rate_hz, a_low, a_high, &right_g);
        // Z(f) = w^2 * H_L(f) * conj(H_R(f)).
        let zr = w2 * (re_l * re_r + im_l * im_r);
        let zi = w2 * (im_l * re_r - re_l * im_r);
        z_re[k] = zr;
        z_im[k] = zi;
        let wk = std::f64::consts::TAU * fk;
        num0 += wk * zi;
        den0 += wk * wk * zr;
    }

    if den0.abs() <= 1.0e-30 {
        return 0.0;
    }
    let mut tau = -num0 / den0;
    for _ in 0..3 {
        let mut rp = 0.0;
        let mut rpp = 0.0;
        for k in 0..N_QUAD {
            let fk = freqs_hz[k];
            let wk = std::f64::consts::TAU * fk;
            let (s, c) = cav_core::trig::sin_cos_turns(fk * tau);
            rp -= wk * (z_re[k] * s + z_im[k] * c);
            rpp -= wk * wk * (z_re[k] * c - z_im[k] * s);
        }
        if rpp.abs() <= 1.0e-30 {
            break;
        }
        tau -= rp / rpp;
    }
    tau
}

#[inline]
fn shelf_3band_response(
    frequency_hz: f64,
    sample_rate_hz: f64,
    a_low: f64,
    a_high: f64,
    gains: &[f64; 3],
) -> (f64, f64) {
    let (sin_w, cos_w) = cav_core::trig::sin_cos_turns(frequency_hz / sample_rate_hz);
    let (l1_re, l1_im) = one_pole_freq_response(a_low, cos_w, sin_w);
    let (l2_re, l2_im) = one_pole_freq_response(a_high, cos_w, sin_w);
    // H(e^{jw}) = g2 + (g1 - g2) * L2 + (g0 - g1) * L1.
    let d01 = gains[0] - gains[1];
    let d12 = gains[1] - gains[2];
    let re = gains[2] + d12 * l2_re + d01 * l1_re;
    let im = d12 * l2_im + d01 * l1_im;
    (re, im)
}

#[inline]
fn one_pole_freq_response(a: f64, cos_w: f64, sin_w: f64) -> (f64, f64) {
    // L(e^{jw}) = a / ((1 - (1 - a) cos w) + j (1 - a) sin w).
    let oma = 1.0 - a;
    let den_re = 1.0 - oma * cos_w;
    let den_im = oma * sin_w;
    let den_sq = den_re * den_re + den_im * den_im;
    ((a * den_re) / den_sq, (-a * den_im) / den_sq)
}

/// Stateful stereo 3-band complementary head-shadow shelving filter pair (`left` and `right` ears).
#[derive(Clone, Debug, PartialEq)]
pub struct HeadShadowShelf {
    left: OnePoleBands<3>,
    right: OnePoleBands<3>,
}

impl HeadShadowShelf {
    /// Constructs a silent stereo head-shadow shelf at `sample_rate_hz`.
    #[must_use]
    pub fn new(sample_rate_hz: f64) -> Self {
        let crossovers = [HEAD_SHADOW_LOW_CUTOFF_HZ, HEAD_SHADOW_HIGH_CUTOFF_HZ];
        Self {
            left: OnePoleBands::new(&crossovers, sample_rate_hz),
            right: OnePoleBands::new(&crossovers, sample_rate_hz),
        }
    }

    /// Resets both ears' filter states to silence (`0.0`).
    pub fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
    }

    /// Filters `(left_in, right_in)` with smoothed per-ear `[dc, mid, high]` linear gains
    /// `(left_gains, right_gains)`, returning `(left_out, right_out)`.
    #[inline]
    pub fn process(
        &mut self,
        left_in: f64,
        right_in: f64,
        left_gains: &[f64; 3],
        right_gains: &[f64; 3],
    ) -> (f64, f64) {
        (self.left.process(left_in, left_gains), self.right.process(right_in, right_gains))
    }
}

impl Default for HeadShadowShelf {
    fn default() -> Self {
        Self::new(SAMPLE_RATE)
    }
}
