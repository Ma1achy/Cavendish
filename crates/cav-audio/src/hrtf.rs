//! Head-related transfer function (HRTF) compact binary loader (`.cavhrtf`, `CAVH` v1), licence
//! provenance enforcement (`SADIE II` Apache-2.0 default, `MIT Media Lab KEMAR` fallback; `CIPIC`,
//! `HUTUBS` and `SteamAudio` refused), portable minimum-phase + excess-ITD decomposition, nearest
//! and time-aligned HRIR interpolation, and direct time-domain FIR convolution (`TASK-S31-04`,
//! `docs/research/audio.md` §§2.6, 2.8, 6.1, 6.2 `SA-5`, `SA-6`, `SA-7`, §8).
//!
//! Coordinate frame and sign conventions:
//! - Listener local frame (`x` toward **right ear**, `y` toward **forward gaze**, `z` **up**,
//!   metres / dimensionless unit direction vectors, matching [`crate::panning::listener_basis`]):
//!   - `azimuth_deg in [0.0, 360.0)` increases **clockwise from top** (`0°` = `+Y` front,
//!     `+90°` = `+X` right ear, `180°` = `-Y` rear, `270°` = `-X` left ear), matching
//!     `docs/research/audio/audio_hrtf.py`;
//!   - `elevation_deg in [-90.0, +90.0]` (`0°` = horizontal plane, `+90°` = `+Z` overhead);
//!   - Interaural time difference (`ITD = tau_left - tau_right`, seconds or samples at
//!     [`crate::SAMPLE_RATE_HZ`]) is **positive** when the source lies in the right hemisphere
//!     (`u_x > 0`, right ear arrives earlier and louder).
//! - **Bit-exact arithmetic rule**: every load-time transform and sample-rate FIR operation in
//!   this module uses only `+`, `-`, `*`, `/` and `sqrt` of `f64`, integers, [`cav_core::trig`]
//!   and [`cav_core::portable`], with zero `mul_add` and zero platform `libm` calls.

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use cav_core::maths::{Pose, Vec3};
use cav_core::portable::{exp as portable_exp, ln as portable_ln};
use cav_core::trig::{cos_turns, sin_cos_turns};

use crate::{
    AudioError, BLOCK_LEN, SAMPLE_RATE, SAMPLE_RATE_HZ, bessel_i0, min_ramp_samples_for_rate,
    panning::listener_basis, portable_rint_i64, portable_sinc,
};

/// Embedded `48 000 Hz` compact 708-direction (`compact710` deduplicated) SADIE II `D2` (KEMAR
/// dummy head) `.cavhrtf` dataset (`296 062` bytes, `Apache-2.0`; provenance and Apache-2.0 §4(b)
/// modification notice in `crates/cav-audio/assets/hrtf/SOURCE.md`).
pub const DEFAULT_HRTF_BYTES: &[u8] = include_bytes!("../assets/hrtf/sadie2_d2_48k.cavhrtf");

/// Full verbatim Apache License, Version 2.0 text accompanying [`DEFAULT_HRTF_BYTES`] (`SADIE II`,
/// Zenodo `10886409` v2-1 / concept `10886408` / `12092466`), built into the binaries so
/// `cav licences` prints it whole.
pub const DEFAULT_HRTF_LICENCE_TEXT: &str = include_str!("../assets/hrtf/LICENSE.txt");

/// Canonical citation, copyright, and Apache-2.0 §4(b) modification notice for
/// [`DEFAULT_HRTF_BYTES`].
pub const DEFAULT_HRTF_CITATION: &str = "SADIE II Database (D2 KEMAR dummy head, 48 000 Hz; \
Copyright 2018, University of York, Licensed under the Apache License, Version 2.0; cite \
C. Armstrong, L. Thresh, D. Murphy and G. Kearney, Applied Sciences 8(11), 2029, 2018, \
doi:10.3390/app8112029, Zenodo record 10886409 v2-1 / concept 10886408 / 12092466; modified by \
Cavendish: compact710 subset of 708 distinct directions from 8 802, half-Hann windowed 256 -> 200 \
taps, symmetric right-hemisphere mirror + median/pole ear average, i16 quantised; no upstream \
NOTICE file)";

/// Magic header bytes of Cavendish's compact `.cavhrtf` binary format (`b"CAVH"`).
pub const CAVHRTF_MAGIC: [u8; 4] = *b"CAVH";

/// Format version of Cavendish's compact `.cavhrtf` binary format (`1`).
pub const CAVHRTF_VERSION: u16 = 1;

/// Fixed `.cavhrtf` header byte count before variable-length UTF-8 metadata (`32` bytes).
pub const CAVHRTF_HEADER_BYTES: usize = 32;

/// Maximum `.cavhrtf` byte slice accepted by [`HrtfSet::from_cavhrtf_bytes`] before allocation
/// (`8 MiB`; `docs/slices/S2.md` §3.1).
pub const MAX_HRTF_FILE_BYTES: usize = 8 * 1_024 * 1_024;

/// Maximum full-sphere direction count accepted in an [`HrtfSet`] (`4 096`; `docs/slices/S2.md`
/// §3.1).
pub const MAX_HRTF_DIRECTIONS: usize = 4_096;

/// Minimum FIR tap count per ear accepted in an [`HrtfSet`] (`16` samples).
pub const MIN_HRIR_TAPS: usize = 16;

/// Maximum FIR tap count per ear accepted in an [`HrtfSet`] (`256` samples = `5.33 ms` at
/// `48 kHz`; `docs/slices/S2.md` §3.1).
pub const MAX_HRIR_TAPS: usize = 256;

/// Maximum UTF-8 metadata byte length accepted in a `.cavhrtf` header (`4 096` bytes).
pub const MAX_HRTF_META_BYTES: usize = 4_096;

/// Maximum linear amplitude magnitude accepted for any `.cavhrtf` `tap_scale` or decoded FIR tap
/// (`1 000.0`; physical HRIR tap peaks lie around `~0.1..2.0`, so values above `1 000.0` prevent
/// crafted files from overflowing cepstral / FIR arithmetic into `Inf` or `NaN`).
pub const MAX_HRIR_ABS_TAP: f64 = 1_000.0;

/// Header flag indicating right-hemisphere symmetric storage (`0° < az < 180°` mirrored to
/// `360° - az` with left and right ears swapped).
pub const FLAG_SYMMETRIC_MIRROR: u16 = 0x0001;

/// Half of `pi^2`, the initial second derivative of the raised-cosine ramp `0.5 - 0.5 cos(pi u)`.
const HALF_PI_SQ: f64 = 0.5 * PI * PI;

/// Verified open HRTF dataset licence tags permitted in Cavendish (`docs/research/audio.md` §8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HrtfLicence {
    /// **SADIE II Database** (`Copyright 2018, University of York`, Apache License, Version 2.0;
    /// Zenodo `10886409`, cite Armstrong et al. 2018): Cavendish's default HRTF dataset.
    Sadie2Apache2,
    /// **MIT Media Lab KEMAR** (`Copyright 1994 by the MIT Media Lab`, *"provided without any
    /// usage restrictions"*; cite Gardner & Martin 1995, JASA 97(6) 3907): verified fallback.
    MitKemarCitation,
    /// Cavendish's own internal synthetic / analytic spherical-head test HRIRs (no external data).
    SyntheticAnalytic,
}

impl HrtfLicence {
    /// Wire tag byte stored at offset `6` of a `.cavhrtf` header.
    #[must_use]
    pub const fn wire_code(self) -> u8 {
        match self {
            Self::Sadie2Apache2 => 1,
            Self::MitKemarCitation => 2,
            Self::SyntheticAnalytic => 3,
        }
    }

    /// Human-readable licence summary string.
    #[must_use]
    pub const fn summary(self) -> &'static str {
        match self {
            Self::Sadie2Apache2 => "SADIE II (Apache-2.0, University of York; cite Armstrong et al. 2018)",
            Self::MitKemarCitation => {
                "MIT Media Lab KEMAR (no usage restrictions; cite Gardner & Martin 1995)"
            }
            Self::SyntheticAnalytic => "Cavendish synthetic spherical-head HRIR (internal)",
        }
    }

    /// Validates a `.cavhrtf` wire licence byte, flagging and refusing `CIPIC` (`0x80`), `HUTUBS`
    /// (`0x81`), `SteamAudio` (`0x82`), and `Unverified` (`0xFF` or any unknown tag).
    ///
    /// # Errors
    /// Returns [`AudioError::FlaggedHrtfLicence`] for any non-open or unverified tag.
    pub fn from_wire_code(code: u8) -> Result<Self, AudioError> {
        match code {
            1 => Ok(Self::Sadie2Apache2),
            2 => Ok(Self::MitKemarCitation),
            3 => Ok(Self::SyntheticAnalytic),
            0x80 => Err(AudioError::FlaggedHrtfLicence { tag: "CIPIC".to_owned() }),
            0x81 => Err(AudioError::FlaggedHrtfLicence { tag: "HUTUBS".to_owned() }),
            0x82 => Err(AudioError::FlaggedHrtfLicence { tag: "SteamAudio".to_owned() }),
            other => Err(AudioError::FlaggedHrtfLicence { tag: format!("Unverified(0x{other:02x})") }),
        }
    }
}

/// Binary sample encoding inside a `.cavhrtf` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HrtfStorage {
    /// Signed 16-bit integer taps scaled by `tap_scale: f64` (`2` bytes/tap).
    QuantisedI16,
    /// IEEE-754 little-endian `f32` taps (`4` bytes/tap).
    Float32,
}

impl HrtfStorage {
    /// Wire byte at offset `7` of a `.cavhrtf` header.
    #[must_use]
    pub const fn wire_code(self) -> u8 {
        match self {
            Self::QuantisedI16 => 1,
            Self::Float32 => 2,
        }
    }

    fn from_wire_code(code: u8) -> Result<Self, AudioError> {
        match code {
            1 => Ok(Self::QuantisedI16),
            2 => Ok(Self::Float32),
            _ => Err(AudioError::InvalidHrtfDataset { reason: "unknown .cavhrtf tap storage tag" }),
        }
    }
}

/// Directional HRIR lookup rule between measured directions (`docs/research/audio.md` §2.6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HrtfInterpolation {
    /// Nearest measured direction on the unit sphere (`<= 2.5°` on a `5°` horizontal grid; used
    /// for static reflections and raw-tap verification).
    Nearest,
    /// Kistler & Wightman (1992) time-aligned minimum-phase interpolation: separates pure
    /// interaural onset delay from minimum-phase FIR taps before blending up to `4` spherical
    /// neighbours, avoiding wide-angle high-frequency comb cancellation (`E4`, default for moving
    /// direct sources).
    #[default]
    TimeAligned,
}

/// Stereo HRIR tap pair (`left` and `right` ears, equal tap length `16 ..= 256` at `48 000 Hz`).
#[derive(Clone, Debug, PartialEq)]
pub struct HrirPair {
    /// Left-ear FIR impulse response taps (dimensionless linear pressure transfer).
    pub left: Vec<f64>,
    /// Right-ear FIR impulse response taps (same length as `left`).
    pub right: Vec<f64>,
}

impl HrirPair {
    /// Tap count per ear.
    #[must_use]
    pub fn tap_count(&self) -> usize {
        self.left.len()
    }
}

/// One measured direction entry inside an [`HrtfSet`].
#[derive(Clone, Debug, PartialEq)]
pub struct HrtfDirectionEntry {
    /// Clockwise-right azimuth in degrees (`[0.0, 360.0)`, `0°` front, `90°` right ear).
    pub azimuth_deg: f64,
    /// Elevation in degrees (`[-90.0, 90.0]`, `+90°` up).
    pub elevation_deg: f64,
    /// Unit direction vector `(x_right, y_forward, z_up)` in the listener's local frame.
    pub unit_dir: Vec3,
    /// Unmodified decoded left-ear FIR taps (`tap_count` elements).
    pub raw_left: Vec<f64>,
    /// Unmodified decoded right-ear FIR taps (`tap_count` elements).
    pub raw_right: Vec<f64>,
    /// Pre-padded minimum-phase left-ear FIR taps (`tap_count` elements).
    pub min_phase_left: Vec<f64>,
    /// Pre-padded minimum-phase right-ear FIR taps (`tap_count` elements).
    pub min_phase_right: Vec<f64>,
    /// Low-frequency (`<= 1.5 kHz`, `16x` upsampled cross-correlation) interaural delay
    /// `tau_left - tau_right` of `(raw_left, raw_right)`, in samples at `48 000 Hz`.
    pub itd_samples: f64,
    /// Pure excess interaural delay (`itd_samples - min_phase_itd_samples`), in samples at
    /// `48 000 Hz`, applied by the voice's fractional [`crate::DelayLine`] in
    /// [`HrtfInterpolation::TimeAligned`] mode.
    pub excess_itd_samples: f64,
}

/// Validated `48 000 Hz` full-sphere HRTF dataset with precomputed minimum-phase + excess-ITD
/// decompositions for click-free time-aligned interpolation.
#[derive(Clone, Debug, PartialEq)]
pub struct HrtfSet {
    licence: HrtfLicence,
    title: String,
    sample_rate_hz: u32,
    tap_count: usize,
    lateral_itd_scale_samples: f64,
    entries: Vec<HrtfDirectionEntry>,
}

/// Returns the shared process-wide built-in `48 000 Hz` SADIE II `D2` (`Apache-2.0`) [`HrtfSet`],
/// decoded and pre-decomposed once on first access.
#[must_use]
pub fn default_hrtf_set() -> Arc<HrtfSet> {
    static DEFAULT_SET: OnceLock<Arc<HrtfSet>> = OnceLock::new();
    Arc::clone(DEFAULT_SET.get_or_init(|| {
        Arc::new(
            HrtfSet::from_cavhrtf_bytes(DEFAULT_HRTF_BYTES)
                .expect("built-in SADIE II D2 48 kHz .cavhrtf asset is valid"),
        )
    }))
}

/// Converts a world-space unit vector `world_dir_to_source` into the listener's local frame
/// `(x_right, y_forward, z_up)` given `listener_pose`, using `+ - *` only.
#[must_use]
pub fn listener_local_direction(listener_pose: Pose, world_dir_to_source: Vec3) -> Vec3 {
    let dir = world_dir_to_source.normalised();
    if dir == Vec3::ZERO {
        return Vec3::Y;
    }
    let (right, forward, up) = listener_basis(listener_pose);
    Vec3::new(dir.dot(right), dir.dot(forward), dir.dot(up)).normalised()
}

/// Unit direction vector `(x_right, y_forward, z_up)` in the listener's local frame for
/// clockwise-right `azimuth_deg` and `elevation_deg`, via [`cav_core::trig::sin_cos_turns`].
#[must_use]
pub fn spherical_direction(azimuth_deg: f64, elevation_deg: f64) -> Vec3 {
    let (sin_az, cos_az) = sin_cos_turns(azimuth_deg / 360.0);
    let (sin_el, cos_el) = sin_cos_turns(elevation_deg / 360.0);
    Vec3::new(cos_el * sin_az, cos_el * cos_az, sin_el)
}

impl HrtfSet {
    /// Parses, validates, expands (when `FLAG_SYMMETRIC_MIRROR` is set), and pre-decomposes a
    /// `.cavhrtf` (`CAVH` v1) byte buffer at [`SAMPLE_RATE_HZ`] (`48 000 Hz`).
    ///
    /// # Errors
    /// - [`AudioError::FlaggedHrtfLicence`] if the header carries a flagged (`CIPIC`, `HUTUBS`,
    ///   `SteamAudio`) or unverified licence tag;
    /// - [`AudioError::InvalidHrtfDataset`] if `bytes` is truncated, oversized, has wrong magic or
    ///   version, `sample_rate_hz != 48 000`, out-of-range direction/tap counts, non-finite values,
    ///   or all-zero taps.
    pub fn from_cavhrtf_bytes(bytes: &[u8]) -> Result<Self, AudioError> {
        if bytes.len() > MAX_HRTF_FILE_BYTES {
            return Err(AudioError::InvalidHrtfDataset {
                reason: ".cavhrtf exceeds MAX_HRTF_FILE_BYTES (8 MiB)",
            });
        }
        if bytes.len() < CAVHRTF_HEADER_BYTES {
            return Err(AudioError::InvalidHrtfDataset { reason: "truncated .cavhrtf header (< 32 bytes)" });
        }
        if bytes[0..4] != CAVHRTF_MAGIC {
            return Err(AudioError::InvalidHrtfDataset { reason: ".cavhrtf magic is not `CAVH`" });
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != CAVHRTF_VERSION {
            return Err(AudioError::InvalidHrtfDataset { reason: "unsupported .cavhrtf format version" });
        }
        let licence = HrtfLicence::from_wire_code(bytes[6])?;
        let storage = HrtfStorage::from_wire_code(bytes[7])?;
        let flags = u16::from_le_bytes([bytes[8], bytes[9]]);
        let sample_rate_hz = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]);
        if sample_rate_hz != SAMPLE_RATE_HZ {
            return Err(AudioError::InvalidHrtfDataset {
                reason: ".cavhrtf sample_rate_hz must be 48 000 Hz",
            });
        }
        let stored_dirs = usize::from(u16::from_le_bytes([bytes[14], bytes[15]]));
        let tap_count = usize::from(u16::from_le_bytes([bytes[16], bytes[17]]));
        let meta_len = u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) as usize;
        let tap_scale = f64::from_le_bytes([
            bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29],
        ]);

        if stored_dirs == 0 || stored_dirs > MAX_HRTF_DIRECTIONS {
            return Err(AudioError::InvalidHrtfDataset {
                reason: ".cavhrtf direction_count outside 1..=4096",
            });
        }
        if !(MIN_HRIR_TAPS..=MAX_HRIR_TAPS).contains(&tap_count) {
            return Err(AudioError::InvalidHrtfDataset { reason: ".cavhrtf tap_count outside 16..=256" });
        }
        if meta_len > MAX_HRTF_META_BYTES {
            return Err(AudioError::InvalidHrtfDataset { reason: ".cavhrtf metadata exceeds 4096 bytes" });
        }
        if !(tap_scale.is_finite() && tap_scale > 0.0 && tap_scale <= MAX_HRIR_ABS_TAP) {
            return Err(AudioError::InvalidHrtfDataset {
                reason: ".cavhrtf tap_scale must be finite and in (0, 1000]",
            });
        }

        let symmetric = (flags & FLAG_SYMMETRIC_MIRROR) != 0;
        let elem_bytes = match storage {
            HrtfStorage::QuantisedI16 => 2usize,
            HrtfStorage::Float32 => 4usize,
        };
        let dirs_bytes = stored_dirs.saturating_mul(8);
        let taps_bytes = stored_dirs.saturating_mul(2).saturating_mul(tap_count).saturating_mul(elem_bytes);
        let expected_len = CAVHRTF_HEADER_BYTES
            .saturating_add(meta_len)
            .saturating_add(dirs_bytes)
            .saturating_add(taps_bytes);
        if bytes.len() != expected_len {
            return Err(AudioError::InvalidHrtfDataset {
                reason: ".cavhrtf byte length does not match header dimensions",
            });
        }

        let meta_end = CAVHRTF_HEADER_BYTES + meta_len;
        let title = std::str::from_utf8(&bytes[CAVHRTF_HEADER_BYTES..meta_end])
            .map_err(|_| AudioError::InvalidHrtfDataset { reason: ".cavhrtf metadata is not valid UTF-8" })?
            .to_owned();

        let dirs_start = meta_end;
        let taps_start = dirs_start + dirs_bytes;
        let pre_pad = (tap_count / 6).clamp(8, 24);
        let lp_spec_512 = precompute_lowpass_512(1_500.0, SAMPLE_RATE);

        let mut entries = Vec::with_capacity(if symmetric { stored_dirs * 2 } else { stored_dirs });
        let mut max_abs_tap = 0.0f64;

        for i in 0..stored_dirs {
            let d_off = dirs_start + i * 8;
            let raw_az = f64::from(f32::from_le_bytes([
                bytes[d_off],
                bytes[d_off + 1],
                bytes[d_off + 2],
                bytes[d_off + 3],
            ]));
            let raw_el = f64::from(f32::from_le_bytes([
                bytes[d_off + 4],
                bytes[d_off + 5],
                bytes[d_off + 6],
                bytes[d_off + 7],
            ]));
            if !(raw_az.is_finite() && raw_el.is_finite() && (-90.0..=90.0).contains(&raw_el)) {
                return Err(AudioError::InvalidHrtfDataset {
                    reason: ".cavhrtf direction angle is non-finite or elevation outside [-90, 90]",
                });
            }
            let mut az = raw_az % 360.0;
            if az < 0.0 {
                az += 360.0;
            }
            if (az - 360.0).abs() < 1.0e-7 {
                az = 0.0;
            }
            if symmetric && az > 180.0 + 1.0e-5 && az < 360.0 - 1.0e-5 && raw_el.abs() < 89.999 {
                return Err(AudioError::InvalidHrtfDataset {
                    reason: "symmetric .cavhrtf must not store left-hemisphere directions (180 < az < 360)",
                });
            }

            let mut raw_left = Vec::with_capacity(tap_count);
            let mut raw_right = Vec::with_capacity(tap_count);
            let pair_off = taps_start + i * 2 * tap_count * elem_bytes;
            for ear in 0..2usize {
                let ear_off = pair_off + ear * tap_count * elem_bytes;
                let dst = if ear == 0 { &mut raw_left } else { &mut raw_right };
                for t in 0..tap_count {
                    let off = ear_off + t * elem_bytes;
                    let val = match storage {
                        HrtfStorage::QuantisedI16 => {
                            let q = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
                            f64::from(q) * tap_scale
                        }
                        HrtfStorage::Float32 => f64::from(f32::from_le_bytes([
                            bytes[off],
                            bytes[off + 1],
                            bytes[off + 2],
                            bytes[off + 3],
                        ])),
                    };
                    if !(val.is_finite() && val.abs() <= MAX_HRIR_ABS_TAP) {
                        return Err(AudioError::InvalidHrtfDataset {
                            reason: ".cavhrtf contains a non-finite or out-of-range FIR tap (|tap| > 1000)",
                        });
                    }
                    max_abs_tap = max_abs_tap.max(val.abs());
                    dst.push(val);
                }
            }

            let min_phase_left = minimum_phase_padded(&raw_left, pre_pad);
            let min_phase_right = minimum_phase_padded(&raw_right, pre_pad);
            let itd_samples = estimate_hrir_itd_samples_fast(&raw_left, &raw_right, &lp_spec_512);
            let mp_itd = estimate_hrir_itd_samples_fast(&min_phase_left, &min_phase_right, &lp_spec_512);
            let excess_itd_samples = itd_samples - mp_itd;
            let mp_cap = MAX_HRIR_ABS_TAP * (tap_count as f64);
            let decomp_finite = itd_samples.is_finite()
                && excess_itd_samples.is_finite()
                && min_phase_left
                    .iter()
                    .chain(min_phase_right.iter())
                    .all(|&v| v.is_finite() && v.abs() <= mp_cap);
            if !decomp_finite {
                return Err(AudioError::InvalidHrtfDataset {
                    reason: ".cavhrtf minimum-phase or ITD decomposition produced non-finite taps",
                });
            }
            let unit_dir = spherical_direction(az, raw_el);

            let can_mirror = symmetric && az > 1.0e-5 && az < 180.0 - 1.0e-5 && raw_el.abs() < 89.999;
            if can_mirror && entries.len() + 2 > MAX_HRTF_DIRECTIONS {
                return Err(AudioError::InvalidHrtfDataset {
                    reason: "expanded symmetric .cavhrtf exceeds MAX_HRTF_DIRECTIONS (4096)",
                });
            }

            if can_mirror {
                let mirror_az = 360.0 - az;
                let mirror_entry = HrtfDirectionEntry {
                    azimuth_deg: mirror_az,
                    elevation_deg: raw_el,
                    unit_dir: spherical_direction(mirror_az, raw_el),
                    raw_left: raw_right.clone(),
                    raw_right: raw_left.clone(),
                    min_phase_left: min_phase_right.clone(),
                    min_phase_right: min_phase_left.clone(),
                    itd_samples: -itd_samples,
                    excess_itd_samples: -excess_itd_samples,
                };
                entries.push(HrtfDirectionEntry {
                    azimuth_deg: az,
                    elevation_deg: raw_el,
                    unit_dir,
                    raw_left,
                    raw_right,
                    min_phase_left,
                    min_phase_right,
                    itd_samples,
                    excess_itd_samples,
                });
                entries.push(mirror_entry);
            } else {
                entries.push(HrtfDirectionEntry {
                    azimuth_deg: az,
                    elevation_deg: raw_el,
                    unit_dir,
                    raw_left,
                    raw_right,
                    min_phase_left,
                    min_phase_right,
                    itd_samples,
                    excess_itd_samples,
                });
            }
        }

        if max_abs_tap <= 0.0 {
            return Err(AudioError::InvalidHrtfDataset {
                reason: ".cavhrtf impulse responses are identically zero",
            });
        }

        // Canonical deterministic ordering by (elevation_deg, azimuth_deg).
        entries.sort_by(|a, b| {
            a.elevation_deg.total_cmp(&b.elevation_deg).then_with(|| a.azimuth_deg.total_cmp(&b.azimuth_deg))
        });

        for i in 0..entries.len() {
            let ui = entries[i].unit_dir;
            for other in &entries[(i + 1)..] {
                if ui.dot(other.unit_dir) >= 1.0 - 1.0e-9 {
                    return Err(AudioError::InvalidHrtfDataset {
                        reason: ".cavhrtf contains duplicate direction entries",
                    });
                }
            }
        }

        // Extract the dataset's low-frequency lateral ITD dipole scale `ITD(az = +90°, el = 0°)`
        // (Kuhn 1977 JASA 62(1): `ITD_LF(dir) = (3 a_eff / c) cos(el) sin(az) = scale * dir.x`).
        let right_pole = Vec3::X;
        let mut best_idx = 0usize;
        let mut best_dot = f64::NEG_INFINITY;
        for (idx, e) in entries.iter().enumerate() {
            let d = e.unit_dir.dot(right_pole);
            if d > best_dot {
                best_dot = d;
                best_idx = idx;
            }
        }
        let ref_u = entries[best_idx].unit_dir.x;
        let lateral_itd_scale_samples =
            if ref_u.abs() > 0.1 { entries[best_idx].itd_samples / ref_u } else { 0.0 };

        Ok(Self { licence, title, sample_rate_hz, tap_count, lateral_itd_scale_samples, entries })
    }

    /// Validated open licence provenance of this dataset.
    #[must_use]
    pub const fn licence(&self) -> HrtfLicence {
        self.licence
    }

    /// Dataset title and citation string decoded from the `.cavhrtf` header.
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Dataset sample rate in hertz (`48 000 Hz`).
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// FIR tap count per ear (`16 ..= 256`).
    #[must_use]
    pub const fn tap_count(&self) -> usize {
        self.tap_count
    }

    /// Full-sphere direction count (after symmetric expansion).
    #[must_use]
    pub fn direction_count(&self) -> usize {
        self.entries.len()
    }

    /// Read-only slice of all [`HrtfDirectionEntry`] records in canonical `(elevation, azimuth)`
    /// order.
    #[must_use]
    pub fn entries(&self) -> &[HrtfDirectionEntry] {
        &self.entries
    }

    /// Index of the nearest measured direction to listener-frame vector `dir_listener`
    /// (`+X` right ear, `+Y` forward gaze, `+Z` up).
    #[must_use]
    pub fn nearest_index(&self, dir_listener: Vec3) -> usize {
        let u = dir_listener.normalised();
        let query = if u == Vec3::ZERO { Vec3::Y } else { u };
        let mut best_idx = 0usize;
        let mut best_dot = f64::NEG_INFINITY;
        for (idx, entry) in self.entries.iter().enumerate() {
            let d = entry.unit_dir.dot(query);
            if d > best_dot {
                best_dot = d;
                best_idx = idx;
            }
        }
        best_idx
    }

    /// Index of the nearest horizontal (`elevation == 0°`) direction to `azimuth_right_deg`.
    #[must_use]
    pub fn nearest_horizontal_index(&self, azimuth_right_deg: f64) -> usize {
        self.nearest_index(spherical_direction(azimuth_right_deg, 0.0))
    }

    /// Up to `4` spherical neighbour indices and globally `C^0`-continuous normalised weights
    /// `(idx, w)` around listener-frame direction `dir_listener` using a compactly supported
    /// 5th-neighbour cutoff `(d_4^2 - d_i^2)^2 / d_i^2` (`+ - * /` only): each weight vanishes with
    /// zero value and zero radial slope at the 4th/5th-neighbour boundary `d_3 == d_4` (preventing
    /// step discontinuities as neighbours enter or leave the active 4-point stencil during `360°/s`
    /// motion, with a `C^0` slope corner across Voronoi hypersurfaces where the 5th and 6th
    /// candidates swap `d_4`; downstream [`HrirConvolver`] smooths tick updates with a per-sample
    /// `C^2`-continuous `>= 30 ms` ramp).
    #[must_use]
    pub fn interpolation_weights(&self, dir_listener: Vec3) -> ([(usize, f64); 4], usize) {
        let u = dir_listener.normalised();
        let query = if u == Vec3::ZERO { Vec3::Y } else { u };
        let mut top = [(0usize, f64::NEG_INFINITY); 5];
        let mut count = 0usize;

        for (idx, entry) in self.entries.iter().enumerate() {
            let dot = entry.unit_dir.dot(query).clamp(-1.0, 1.0);
            if count < 5 {
                top[count] = (idx, dot);
                count += 1;
                let mut k = count - 1;
                while k > 0 && top[k].1 > top[k - 1].1 {
                    top.swap(k, k - 1);
                    k -= 1;
                }
            } else if dot > top[4].1 {
                top[4] = (idx, dot);
                let mut k = 4usize;
                while k > 0 && top[k].1 > top[k - 1].1 {
                    top.swap(k, k - 1);
                    k -= 1;
                }
            }
        }

        if count == 0 {
            return ([(0, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)], 1);
        }
        // Squared chord distance `d^2 = 2 * (1 - dot)` on the unit sphere (`+ - *` only).
        let d0_sq = 2.0 * (1.0 - top[0].1);
        if d0_sq <= 1.0e-14 || count == 1 {
            return ([(top[0].0, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)], 1);
        }

        let mut out = [(0usize, 0.0); 4];
        let mut kept = 0usize;
        let mut w_sum = 0.0;

        if count == 5 {
            let d_cut_sq = 2.0 * (1.0 - top[4].1);
            for &(idx, dot) in top.iter().take(4) {
                let d_sq = (2.0 * (1.0 - dot)).max(1.0e-14);
                let diff = d_cut_sq - d_sq;
                if diff > 0.0 {
                    let w = (diff * diff) / d_sq;
                    out[kept] = (idx, w);
                    w_sum += w;
                    kept += 1;
                }
            }
            if kept == 0 || w_sum <= 1.0e-30 {
                // Exact multi-way symmetry pole (e.g. `-Z` surrounded by equidistant ring).
                for (slot, &(idx, _)) in out.iter_mut().zip(top.iter().take(4)) {
                    *slot = (idx, 0.25);
                }
                return (out, 4);
            }
        } else {
            let take_n = count.min(4);
            for &(idx, dot) in top.iter().take(take_n) {
                let d_sq = (2.0 * (1.0 - dot)).max(1.0e-14);
                let w = 1.0 / d_sq;
                out[kept] = (idx, w);
                w_sum += w;
                kept += 1;
            }
        }

        let inv_sum = 1.0 / w_sum;
        for item in out.iter_mut().take(kept) {
            item.1 *= inv_sum;
        }
        (out, kept)
    }

    /// Dataset's Kuhn (1977) low-frequency lateral ITD dipole scale (`ITD` at `+X` right-ear pole,
    /// in samples at `48 000 Hz`).
    #[must_use]
    pub const fn lateral_itd_scale_samples(&self) -> f64 {
        self.lateral_itd_scale_samples
    }

    /// Kuhn (1977) dipole-guided spherical ITD interpolation (`tau_left - tau_right`, samples at
    /// `48 000 Hz`) at `dir_listener`: evaluates the dataset's low-frequency spherical diffraction
    /// dipole `ITD_90 * dir_listener.x` plus the blended measured dataset residuals, preserving
    /// concave `sin(theta) cos(el)` head curvature across wide angular brackets while reproducing
    /// every measured grid point to `0` ulp.
    #[must_use]
    pub fn interpolated_itd_samples(&self, dir_listener: Vec3) -> f64 {
        let u = dir_listener.normalised();
        let query = if u == Vec3::ZERO { Vec3::Y } else { u };
        let (weights, count) = self.interpolation_weights(query);
        if count == 1 && (weights[0].1 - 1.0).abs() <= 1.0e-14 {
            return self.entries[weights[0].0].itd_samples;
        }
        let scale = self.lateral_itd_scale_samples;
        let prior_query = scale * query.x;
        let mut residual = 0.0;
        for &(idx, w) in weights.iter().take(count) {
            let e = &self.entries[idx];
            residual += w * (e.itd_samples - scale * e.unit_dir.x);
        }
        prior_query + residual
    }

    /// Smoothly interpolated pure excess interaural delay (`tau_left - tau_right`, samples at
    /// `48 000 Hz`) for `dir_listener` in [`HrtfInterpolation::TimeAligned`] mode.
    #[must_use]
    pub fn interpolated_excess_itd_samples(&self, dir_listener: Vec3) -> f64 {
        let u = dir_listener.normalised();
        let query = if u == Vec3::ZERO { Vec3::Y } else { u };
        let (weights, count) = self.interpolation_weights(query);
        if count == 1 && (weights[0].1 - 1.0).abs() <= 1.0e-14 {
            return self.entries[weights[0].0].excess_itd_samples;
        }
        let scale = self.lateral_itd_scale_samples;
        let prior_query = scale * query.x;
        let mut excess_residual = 0.0;
        for &(idx, w) in weights.iter().take(count) {
            let e = &self.entries[idx];
            let mp_itd = e.itd_samples - e.excess_itd_samples;
            let resid = e.itd_samples - scale * e.unit_dir.x;
            excess_residual += w * (resid - mp_itd);
        }
        prior_query + excess_residual
    }

    /// Writes the target FIR taps `(left_out, right_out)` (`self.tap_count` elements each) for
    /// `dir_listener` under `mode`:
    /// - [`HrtfInterpolation::Nearest`]: unmodified raw measured taps of the closest grid point
    ///   (carrying full embedded ITD);
    /// - [`HrtfInterpolation::TimeAligned`]: blended minimum-phase taps across up to `4` spherical
    ///   neighbours (designed to pair with [`Self::interpolated_excess_itd_samples`] on the voice's
    ///   fractional delay lines).
    pub fn lookup_voice_taps(
        &self,
        dir_listener: Vec3,
        mode: HrtfInterpolation,
        left_out: &mut [f64],
        right_out: &mut [f64],
    ) {
        let n = self.tap_count.min(left_out.len()).min(right_out.len());
        match mode {
            HrtfInterpolation::Nearest => {
                let idx = self.nearest_index(dir_listener);
                left_out[..n].copy_from_slice(&self.entries[idx].raw_left[..n]);
                right_out[..n].copy_from_slice(&self.entries[idx].raw_right[..n]);
            }
            HrtfInterpolation::TimeAligned => {
                let (weights, count) = self.interpolation_weights(dir_listener);
                left_out[..n].fill(0.0);
                right_out[..n].fill(0.0);
                for &(idx, w) in weights.iter().take(count) {
                    let e = &self.entries[idx];
                    for t in 0..n {
                        left_out[t] += w * e.min_phase_left[t];
                        right_out[t] += w * e.min_phase_right[t];
                    }
                }
            }
        }
    }

    /// Standalone self-contained [`HrirPair`] lookup at `dir_listener`:
    /// - [`HrtfInterpolation::Nearest`] returns the unmodified raw measured taps;
    /// - [`HrtfInterpolation::TimeAligned`] blends the neighbours' minimum-phase taps and reinserts
    ///   the blended excess ITD directly into the returned taps via Kaiser-windowed sinc shift.
    #[must_use]
    pub fn lookup(&self, dir_listener: Vec3, mode: HrtfInterpolation) -> HrirPair {
        let n = self.tap_count;
        match mode {
            HrtfInterpolation::Nearest => {
                let idx = self.nearest_index(dir_listener);
                HrirPair {
                    left: self.entries[idx].raw_left.clone(),
                    right: self.entries[idx].raw_right.clone(),
                }
            }
            HrtfInterpolation::TimeAligned => {
                let (weights, count) = self.interpolation_weights(dir_listener);
                if count == 1 && (weights[0].1 - 1.0).abs() < 1.0e-12 {
                    let e = &self.entries[weights[0].0];
                    let ex = e.excess_itd_samples;
                    return HrirPair {
                        left: if ex > 0.0 {
                            fractional_shift_kaiser(&e.min_phase_left, ex)
                        } else {
                            e.min_phase_left.clone()
                        },
                        right: if ex < 0.0 {
                            fractional_shift_kaiser(&e.min_phase_right, -ex)
                        } else {
                            e.min_phase_right.clone()
                        },
                    };
                }
                let mut lm = vec![0.0; n];
                let mut rm = vec![0.0; n];
                for &(idx, w) in weights.iter().take(count) {
                    let e = &self.entries[idx];
                    for t in 0..n {
                        lm[t] += w * e.min_phase_left[t];
                        rm[t] += w * e.min_phase_right[t];
                    }
                }
                let target_itd = self.interpolated_itd_samples(dir_listener);
                let lp_512 = precompute_lowpass_512(1_500.0, SAMPLE_RATE);
                let mp_itd = estimate_hrir_itd_samples_inner(&lm, &rm, &lp_512, true);
                let excess = target_itd - mp_itd;
                HrirPair {
                    left: if excess > 0.0 { fractional_shift_kaiser(&lm, excess) } else { lm },
                    right: if excess < 0.0 { fractional_shift_kaiser(&rm, -excess) } else { rm },
                }
            }
        }
    }

    /// Explicit 2-direction Kistler & Wightman time-aligned blend between entry `idx_a` (weight
    /// `1 - weight_b`) and `idx_b` (weight `weight_b`), reinserting the Woodworth-guided spherical
    /// excess ITD at `(wa * dir_a + wb * dir_b).normalised()` into the returned [`HrirPair`]
    /// (`docs/research/audio.md` §2.6 `E4`).
    #[must_use]
    pub fn blend_directions_time_aligned(&self, idx_a: usize, idx_b: usize, weight_b: f64) -> HrirPair {
        let wb = weight_b.clamp(0.0, 1.0);
        let wa = 1.0 - wb;
        let ea = &self.entries[idx_a];
        let eb = &self.entries[idx_b];
        let n = self.tap_count;
        let mut lm = vec![0.0; n];
        let mut rm = vec![0.0; n];
        for t in 0..n {
            lm[t] = wa * ea.min_phase_left[t] + wb * eb.min_phase_left[t];
            rm[t] = wa * ea.min_phase_right[t] + wb * eb.min_phase_right[t];
        }
        let mid_dir = (ea.unit_dir * wa + eb.unit_dir * wb).normalised();
        let u_mid = if mid_dir == Vec3::ZERO { wa * ea.unit_dir.x + wb * eb.unit_dir.x } else { mid_dir.x };
        let scale = self.lateral_itd_scale_samples;
        let target_itd = scale * u_mid
            + wa * (ea.itd_samples - scale * ea.unit_dir.x)
            + wb * (eb.itd_samples - scale * eb.unit_dir.x);
        let lp_512 = precompute_lowpass_512(1_500.0, SAMPLE_RATE);
        let mp_itd = estimate_hrir_itd_samples_inner(&lm, &rm, &lp_512, true);
        let excess = target_itd - mp_itd;
        HrirPair {
            left: if excess > 0.0 { fractional_shift_kaiser(&lm, excess) } else { lm },
            right: if excess < 0.0 { fractional_shift_kaiser(&rm, -excess) } else { rm },
        }
    }

    /// Naive unaligned sample-wise blend `(1 - weight_b) * raw[idx_a] + weight_b * raw[idx_b]`:
    /// paired failing control arm for `INTERP-E4` demonstrating wide-angle high-frequency comb
    /// cancellation and ITD collapse (`docs/research/audio/audio_hrtf.py` `E4`).
    #[must_use]
    pub fn blend_directions_sample_wise(&self, idx_a: usize, idx_b: usize, weight_b: f64) -> HrirPair {
        let wb = weight_b.clamp(0.0, 1.0);
        let wa = 1.0 - wb;
        let ea = &self.entries[idx_a];
        let eb = &self.entries[idx_b];
        let n = self.tap_count;
        let mut left = vec![0.0; n];
        let mut right = vec![0.0; n];
        for t in 0..n {
            left[t] = wa * ea.raw_left[t] + wb * eb.raw_left[t];
            right[t] = wa * ea.raw_right[t] + wb * eb.raw_right[t];
        }
        HrirPair { left, right }
    }
}

/// Encodes `(directions_deg, ir_pairs, licence_wire_code, storage, symmetric, title)` into a
/// `.cavhrtf` (`CAVH` v1) byte vector, matching `scripts/hrtf_convert.py`'s binary layout bit for
/// bit.
///
/// # Errors
/// Returns [`AudioError::InvalidHrtfDataset`] if dimensions or tap values violate format bounds.
pub fn encode_cavhrtf_bytes(
    directions_deg: &[(f32, f32)],
    ir_pairs: &[HrirPair],
    licence_wire_code: u8,
    storage: HrtfStorage,
    symmetric: bool,
    sample_rate_hz: u32,
    title: &str,
) -> Result<Vec<u8>, AudioError> {
    let m_cnt = directions_deg.len();
    if m_cnt == 0 || m_cnt > MAX_HRTF_DIRECTIONS || ir_pairs.len() != m_cnt {
        return Err(AudioError::InvalidHrtfDataset {
            reason: "encode_cavhrtf_bytes: invalid direction count",
        });
    }
    let tap_count = ir_pairs[0].tap_count();
    if !(MIN_HRIR_TAPS..=MAX_HRIR_TAPS).contains(&tap_count) {
        return Err(AudioError::InvalidHrtfDataset {
            reason: "encode_cavhrtf_bytes: tap count outside 16..=256",
        });
    }
    let mut peak = 0.0f64;
    for pair in ir_pairs {
        if pair.left.len() != tap_count || pair.right.len() != tap_count {
            return Err(AudioError::InvalidHrtfDataset {
                reason: "encode_cavhrtf_bytes: ragged HRIR tap lengths",
            });
        }
        for &v in pair.left.iter().chain(pair.right.iter()) {
            if !(v.is_finite() && v.abs() <= MAX_HRIR_ABS_TAP) {
                return Err(AudioError::InvalidHrtfDataset {
                    reason: "encode_cavhrtf_bytes: non-finite or out-of-range HRIR tap (|tap| > 1000)",
                });
            }
            peak = peak.max(v.abs());
        }
    }
    if peak <= 0.0 {
        return Err(AudioError::InvalidHrtfDataset { reason: "encode_cavhrtf_bytes: all-zero HRIR taps" });
    }

    let mut expanded_dirs = Vec::with_capacity(if symmetric { m_cnt * 2 } else { m_cnt });
    for &(raw_az, raw_el) in directions_deg {
        let az_f = f64::from(raw_az);
        let el_f = f64::from(raw_el);
        if !(az_f.is_finite() && el_f.is_finite() && (-90.0..=90.0).contains(&el_f)) {
            return Err(AudioError::InvalidHrtfDataset {
                reason: "encode_cavhrtf_bytes: invalid direction angle",
            });
        }
        let mut az = az_f % 360.0;
        if az < 0.0 {
            az += 360.0;
        }
        if (az - 360.0).abs() < 1.0e-7 {
            az = 0.0;
        }
        if symmetric && az > 180.0 + 1.0e-5 && az < 360.0 - 1.0e-5 && el_f.abs() < 89.999 {
            return Err(AudioError::InvalidHrtfDataset {
                reason: "encode_cavhrtf_bytes: symmetric set cannot store left-hemisphere directions",
            });
        }
        expanded_dirs.push(spherical_direction(az, el_f));
        if symmetric && az > 1.0e-5 && az < 180.0 - 1.0e-5 && el_f.abs() < 89.999 {
            expanded_dirs.push(spherical_direction(360.0 - az, el_f));
        }
    }
    if expanded_dirs.len() > MAX_HRTF_DIRECTIONS {
        return Err(AudioError::InvalidHrtfDataset {
            reason: "encode_cavhrtf_bytes: expanded symmetric direction count exceeds 4096",
        });
    }
    for i in 0..expanded_dirs.len() {
        let ui = expanded_dirs[i];
        for other in &expanded_dirs[(i + 1)..] {
            if ui.dot(*other) >= 1.0 - 1.0e-9 {
                return Err(AudioError::InvalidHrtfDataset {
                    reason: "encode_cavhrtf_bytes: duplicate direction entries",
                });
            }
        }
    }

    let meta_bytes = title.as_bytes();
    let meta_len = meta_bytes.len().min(MAX_HRTF_META_BYTES);
    let flags = if symmetric { FLAG_SYMMETRIC_MIRROR } else { 0u16 };
    let tap_scale = match storage {
        HrtfStorage::QuantisedI16 => peak / 32_767.0,
        HrtfStorage::Float32 => 1.0,
    };
    let elem_bytes = match storage {
        HrtfStorage::QuantisedI16 => 2usize,
        HrtfStorage::Float32 => 4usize,
    };

    let mut out =
        Vec::with_capacity(CAVHRTF_HEADER_BYTES + meta_len + m_cnt * 8 + m_cnt * 2 * tap_count * elem_bytes);
    out.extend_from_slice(&CAVHRTF_MAGIC);
    out.extend_from_slice(&CAVHRTF_VERSION.to_le_bytes());
    out.push(licence_wire_code);
    out.push(storage.wire_code());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&(m_cnt as u16).to_le_bytes());
    out.extend_from_slice(&(tap_count as u16).to_le_bytes());
    out.extend_from_slice(&(meta_len as u32).to_le_bytes());
    out.extend_from_slice(&tap_scale.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&meta_bytes[..meta_len]);

    for &(az, el) in directions_deg {
        out.extend_from_slice(&az.to_le_bytes());
        out.extend_from_slice(&el.to_le_bytes());
    }
    for pair in ir_pairs {
        for ear_taps in [&pair.left, &pair.right] {
            for &v in ear_taps {
                match storage {
                    HrtfStorage::QuantisedI16 => {
                        let q = portable_rint_i64(v / tap_scale).clamp(-32_767, 32_767) as i16;
                        out.extend_from_slice(&q.to_le_bytes());
                    }
                    HrtfStorage::Float32 => {
                        out.extend_from_slice(&(v as f32).to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Stateful stereo direct time-domain FIR convolver with `C^2`-continuous `>= 30 ms` vector-ramp
/// tap crossfading aligned to [`BLOCK_LEN`] (`128`-sample) boundaries (`SA-5`, `SA-6`, `SA-7`).
///
/// Zero FFT block boundaries: steady-state output is the exact time-domain dot product
/// `sum_{k=0}^{T-1} h[k] * x[n - k]` (`+` and `*` only), invariant across every host callback size
/// `1 ..= 1 500` and thread count.
#[derive(Clone, Debug)]
pub struct HrirConvolver {
    hist_left: [f64; MAX_HRIR_TAPS],
    hist_right: [f64; MAX_HRIR_TAPS],
    write_pos: usize,
    tap_len: usize,
    start_left: [f64; MAX_HRIR_TAPS],
    start_right: [f64; MAX_HRIR_TAPS],
    target_left: [f64; MAX_HRIR_TAPS],
    target_right: [f64; MAX_HRIR_TAPS],
    vel_left: [f64; MAX_HRIR_TAPS],
    vel_right: [f64; MAX_HRIR_TAPS],
    curv_left: [f64; MAX_HRIR_TAPS],
    curv_right: [f64; MAX_HRIR_TAPS],
    retargeted: bool,
    ramp_duration: usize,
    ramp_pos: usize,
}

impl HrirConvolver {
    /// Creates a silent stereo FIR convolver for `tap_len` taps (`16 ..= MAX_HRIR_TAPS`) with
    /// crossfade duration `ramp_samples` (`>= 30 ms` at `sample_rate_hz`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if `sample_rate_hz == 0`, `ramp_samples < 30 ms`, or `tap_len` lies
    /// outside `MIN_HRIR_TAPS ..= MAX_HRIR_TAPS`.
    pub fn try_new(tap_len: usize, ramp_samples: usize, sample_rate_hz: u32) -> Result<Self, AudioError> {
        if sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz });
        }
        let min_samples = min_ramp_samples_for_rate(sample_rate_hz);
        if ramp_samples < min_samples {
            return Err(AudioError::RampTooShort { requested_samples: ramp_samples, min_samples });
        }
        if !(MIN_HRIR_TAPS..=MAX_HRIR_TAPS).contains(&tap_len) {
            return Err(AudioError::InvalidHrtfDataset { reason: "HrirConvolver tap_len outside 16..=256" });
        }
        let mut unit_l = [0.0; MAX_HRIR_TAPS];
        let mut unit_r = [0.0; MAX_HRIR_TAPS];
        unit_l[0] = 1.0;
        unit_r[0] = 1.0;
        Ok(Self {
            hist_left: [0.0; MAX_HRIR_TAPS],
            hist_right: [0.0; MAX_HRIR_TAPS],
            write_pos: 0,
            tap_len,
            start_left: unit_l,
            start_right: unit_r,
            target_left: unit_l,
            target_right: unit_r,
            vel_left: [0.0; MAX_HRIR_TAPS],
            vel_right: [0.0; MAX_HRIR_TAPS],
            curv_left: [0.0; MAX_HRIR_TAPS],
            curv_right: [0.0; MAX_HRIR_TAPS],
            retargeted: false,
            ramp_duration: ramp_samples,
            ramp_pos: ramp_samples,
        })
    }

    /// Test-only constructor allowing `ramp_samples = 0` (instantaneous `0 ms` HRIR step) for the
    /// `SA-6` failing control arm.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn unclamped(tap_len: usize, ramp_samples: usize) -> Self {
        let mut conv = Self::try_new(
            tap_len.clamp(MIN_HRIR_TAPS, MAX_HRIR_TAPS),
            crate::DEFAULT_RAMP_SAMPLES,
            SAMPLE_RATE_HZ,
        )
        .expect("valid default convolver");
        conv.ramp_duration = ramp_samples;
        conv.ramp_pos = ramp_samples;
        conv
    }

    /// Clears input history buffers to silence (`0.0`).
    pub fn reset_history(&mut self) {
        self.hist_left.fill(0.0);
        self.hist_right.fill(0.0);
        self.write_pos = 0;
    }

    /// Immediately snaps both ears' active FIR taps to `(left_taps, right_taps)` with zero
    /// transition (used on `ControlTick(0)` initialisation).
    pub fn snap_taps(&mut self, left_taps: &[f64], right_taps: &[f64]) {
        let n = self.tap_len.min(left_taps.len()).min(right_taps.len());
        self.start_left[..n].copy_from_slice(&left_taps[..n]);
        self.start_right[..n].copy_from_slice(&right_taps[..n]);
        self.target_left[..n].copy_from_slice(&left_taps[..n]);
        self.target_right[..n].copy_from_slice(&right_taps[..n]);
        self.vel_left[..n].fill(0.0);
        self.vel_right[..n].fill(0.0);
        self.curv_left[..n].fill(0.0);
        self.curv_right[..n].fill(0.0);
        self.retargeted = false;
        self.ramp_pos = self.ramp_duration;
    }

    /// Retargets both ears' FIR taps to `(left_taps, right_taps)` with `C^2`-continuous quintic
    /// boundary matching when retargeted mid-crossfade (`SA-6`).
    pub fn set_target_taps(&mut self, left_taps: &[f64], right_taps: &[f64]) {
        let n = self.tap_len.min(left_taps.len()).min(right_taps.len());
        if self.ramp_duration == 0 {
            self.snap_taps(left_taps, right_taps);
            return;
        }
        let unchanged =
            left_taps[..n].iter().zip(self.target_left[..n].iter()).all(|(&a, &b)| (a - b).abs() <= 1.0e-15)
                && right_taps[..n]
                    .iter()
                    .zip(self.target_right[..n].iter())
                    .all(|(&a, &b)| (a - b).abs() <= 1.0e-15);
        if unchanged {
            return;
        }

        if self.ramp_pos >= self.ramp_duration {
            self.start_left[..n].copy_from_slice(&self.target_left[..n]);
            self.start_right[..n].copy_from_slice(&self.target_right[..n]);
            self.target_left[..n].copy_from_slice(&left_taps[..n]);
            self.target_right[..n].copy_from_slice(&right_taps[..n]);
            self.vel_left[..n].fill(0.0);
            self.vel_right[..n].fill(0.0);
            self.curv_left[..n].fill(0.0);
            self.curv_right[..n].fill(0.0);
            self.retargeted = false;
            self.ramp_pos = 0;
            return;
        }

        // Mid-crossfade retarget: match instantaneous tap value, slope and curvature (`C^2`).
        let u = (self.ramp_pos as f64) / (self.ramp_duration as f64);
        let (s, ds_du, d2s_du2, qv, dqv_du, d2qv_du2, qc, dqc_du, d2qc_du2) = self.basis_and_derivatives(u);
        for k in 0..n {
            let dl_old = self.target_left[k] - self.start_left[k];
            let dr_old = self.target_right[k] - self.start_right[k];
            let cur_l = self.start_left[k] + dl_old * s + qv * self.vel_left[k] + qc * self.curv_left[k];
            let cur_r = self.start_right[k] + dr_old * s + qv * self.vel_right[k] + qc * self.curv_right[k];
            // Scaled derivatives wrt u = pos / L (same L, so L factors cancel cleanly!).
            let vl = dl_old * ds_du + dqv_du * self.vel_left[k] + dqc_du * self.curv_left[k];
            let vr = dr_old * ds_du + dqv_du * self.vel_right[k] + dqc_du * self.curv_right[k];
            let al = dl_old * d2s_du2 + d2qv_du2 * self.vel_left[k] + d2qc_du2 * self.curv_left[k];
            let ar = dr_old * d2s_du2 + d2qv_du2 * self.vel_right[k] + d2qc_du2 * self.curv_right[k];

            let new_tl = left_taps[k];
            let new_tr = right_taps[k];
            let dl_new = new_tl - cur_l;
            let dr_new = new_tr - cur_r;

            self.start_left[k] = cur_l;
            self.start_right[k] = cur_r;
            self.target_left[k] = new_tl;
            self.target_right[k] = new_tr;
            self.vel_left[k] = vl;
            self.vel_right[k] = vr;
            self.curv_left[k] = 3.0 * vl + 0.5 * (al - HALF_PI_SQ * dl_new);
            self.curv_right[k] = 3.0 * vr + 0.5 * (ar - HALF_PI_SQ * dr_new);
        }
        self.retargeted = true;
        self.ramp_pos = 0;
    }

    /// Convolves one sample `(left_in, right_in)`, evaluating the exact per-sample
    /// `C^2`-continuous FIR tap vector (`1` `cos_turns` call per sample during active transitions,
    /// `0` when settled) and returning `(left_out, right_out)`.
    #[inline]
    pub fn process_sample(&mut self, left_in: f64, right_in: f64) -> (f64, f64) {
        let mask = MAX_HRIR_TAPS - 1;
        let wp = self.write_pos & mask;
        self.hist_left[wp] = left_in;
        self.hist_right[wp] = right_in;
        self.write_pos = wp.wrapping_add(1) & mask;

        let n = self.tap_len;
        let mut sum_l = 0.0;
        let mut sum_r = 0.0;
        if self.ramp_duration == 0 || self.ramp_pos >= self.ramp_duration {
            for k in 0..n {
                let idx = wp.wrapping_sub(k) & mask;
                sum_l += self.target_left[k] * self.hist_left[idx];
                sum_r += self.target_right[k] * self.hist_right[idx];
            }
        } else {
            self.ramp_pos += 1;
            if self.ramp_pos >= self.ramp_duration {
                self.retargeted = false;
                for k in 0..n {
                    let idx = wp.wrapping_sub(k) & mask;
                    sum_l += self.target_left[k] * self.hist_left[idx];
                    sum_r += self.target_right[k] * self.hist_right[idx];
                }
            } else {
                let u = (self.ramp_pos as f64) / (self.ramp_duration as f64);
                let (s, qv, qc) = self.eval_basis(u);
                if !self.retargeted {
                    for k in 0..n {
                        let idx = wp.wrapping_sub(k) & mask;
                        let hl = self.start_left[k] + (self.target_left[k] - self.start_left[k]) * s;
                        let hr = self.start_right[k] + (self.target_right[k] - self.start_right[k]) * s;
                        sum_l += hl * self.hist_left[idx];
                        sum_r += hr * self.hist_right[idx];
                    }
                } else {
                    for k in 0..n {
                        let idx = wp.wrapping_sub(k) & mask;
                        let hl = self.start_left[k]
                            + (self.target_left[k] - self.start_left[k]) * s
                            + qv * self.vel_left[k]
                            + qc * self.curv_left[k];
                        let hr = self.start_right[k]
                            + (self.target_right[k] - self.start_right[k]) * s
                            + qv * self.vel_right[k]
                            + qc * self.curv_right[k];
                        sum_l += hl * self.hist_left[idx];
                        sum_r += hr * self.hist_right[idx];
                    }
                }
            }
        }
        (sum_l, sum_r)
    }

    /// Convolves a full `128`-sample block `(left_in, right_in)` into `(left_out, right_out)`.
    pub fn process_block(
        &mut self,
        left_in: &[f64; BLOCK_LEN],
        right_in: &[f64; BLOCK_LEN],
        left_out: &mut [f64; BLOCK_LEN],
        right_out: &mut [f64; BLOCK_LEN],
    ) {
        for q in 0..BLOCK_LEN {
            let (l, r) = self.process_sample(left_in[q], right_in[q]);
            left_out[q] = l;
            right_out[q] = r;
        }
    }

    #[inline]
    fn eval_basis(&self, u: f64) -> (f64, f64, f64) {
        let s = 0.5 - 0.5 * cos_turns(0.5 * u);
        if !self.retargeted {
            return (s, 0.0, 0.0);
        }
        let omu = 1.0 - u;
        let omu3 = omu * omu * omu;
        let qv = omu3 * u;
        let qc = qv * u;
        (s, qv, qc)
    }

    #[inline]
    fn basis_and_derivatives(&self, u: f64) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64) {
        let (sin_pi_u, cos_pi_u) = sin_cos_turns(0.5 * u);
        let s = 0.5 - 0.5 * cos_pi_u;
        let ds = 0.5 * PI * sin_pi_u;
        let d2s = HALF_PI_SQ * cos_pi_u;
        if !self.retargeted {
            return (s, ds, d2s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let omu = 1.0 - u;
        let omu2 = omu * omu;
        let omu3 = omu2 * omu;
        let qv = omu3 * u;
        let dqv = omu2 * (1.0 - 4.0 * u);
        let d2qv = 2.0 * omu * (6.0 * u - 3.0);
        let qc = qv * u;
        let dqc = omu2 * u * (2.0 - 5.0 * u);
        let d2qc = 2.0 * omu * (10.0 * u * u - 8.0 * u + 1.0);
        (s, ds, d2s, qv, dqv, d2qv, qc, dqc, d2qc)
    }
}

/// Portable complex scalar (`re + i im`) using `+ - *` and [`cav_core::trig::sin_cos_turns`] only.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PortableComplex {
    pub(crate) re: f64,
    pub(crate) im: f64,
}

impl PortableComplex {
    #[inline]
    pub(crate) const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(crate) fn times(self, other: Self) -> Self {
        Self { re: self.re * other.re - self.im * other.im, im: self.re * other.im + self.im * other.re }
    }

    #[inline]
    pub(crate) const fn conjugate(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[inline]
    pub(crate) fn norm_squared(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// In-place power-of-two radix-2 DFT (`inverse = false`: `sum x_n e^{-2 pi i k n / N}`;
/// `inverse = true`: `1 / N * sum X_k e^{+2 pi i k n / N}`) using [`cav_core::trig::sin_cos_turns`]
/// and `+ - * /` only (zero platform `libm`, identical bits on native and WebAssembly).
pub(crate) fn portable_radix2_fft(buf: &mut [PortableComplex], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let inv_len = 1.0 / (len as f64);
        for k in 0..half {
            let turns = sign * (k as f64) * inv_len;
            let (im, re) = sin_cos_turns(turns);
            let w = PortableComplex::new(re, im);
            let mut start = 0usize;
            while start < n {
                let a = buf[start + k];
                let b = buf[start + k + half].times(w);
                buf[start + k] = PortableComplex::new(a.re + b.re, a.im + b.im);
                buf[start + k + half] = PortableComplex::new(a.re - b.re, a.im - b.im);
                start += len;
            }
        }
        len <<= 1;
    }

    if inverse {
        let scale = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.re *= scale;
            c.im *= scale;
        }
    }
}

/// Precomputes the `512`-point DFT of the `255`-tap Hamming-windowed sinc `fc_hz` low-pass filter
/// matching `docs/research/audio/audio_hrtf.py` `lowpass`.
fn precompute_lowpass_512(fc_hz: f64, fs_hz: f64) -> [PortableComplex; 512] {
    const TAPS: usize = 255;
    let half = 0.5 * ((TAPS - 1) as f64);
    let two_fc_fs = 2.0 * fc_hz / fs_hz;
    let mut h = [0.0; TAPS];
    let mut h_sum = 0.0;
    for (i, slot) in h.iter_mut().enumerate() {
        let t = (i as f64) - half;
        let hamming = 0.54 - 0.46 * cos_turns((i as f64) / ((TAPS - 1) as f64));
        let val = portable_sinc(two_fc_fs * t) * hamming * two_fc_fs;
        *slot = val;
        h_sum += val;
    }
    let inv_sum = 1.0 / h_sum;
    let mut spec = [PortableComplex::default(); 512];
    for i in 0..TAPS {
        spec[i] = PortableComplex::new(h[i] * inv_sum, 0.0);
    }
    portable_radix2_fft(&mut spec, false);
    spec
}

/// Estimates the `1.5 kHz` low-passed `16x`-upsampled cross-correlation interaural delay
/// (`tau_left - tau_right`, in **samples** at `fs_hz`) of an HRIR pair `(left, right)` (`<= 256`
/// taps) via linear-convolution `512`-pt spectrum zero-padded to `8 192` (`16x` upsampling).
fn estimate_hrir_itd_samples_fast(left: &[f64], right: &[f64], lp_spec_512: &[PortableComplex; 512]) -> f64 {
    estimate_hrir_itd_samples_inner(left, right, lp_spec_512, false)
}

fn estimate_hrir_itd_samples_inner(
    left: &[f64],
    right: &[f64],
    lp_spec_512: &[PortableComplex; 512],
    subbin_parabolic: bool,
) -> f64 {
    let n = left.len().min(right.len()).min(MAX_HRIR_TAPS);
    let mut fl = [PortableComplex::default(); 512];
    let mut fr = [PortableComplex::default(); 512];
    for i in 0..n {
        fl[i] = PortableComplex::new(left[i], 0.0);
        fr[i] = PortableComplex::new(right[i], 0.0);
    }
    portable_radix2_fft(&mut fl, false);
    portable_radix2_fft(&mut fr, false);
    for k in 0..512 {
        fl[k] = fl[k].times(lp_spec_512[k]);
        fr[k] = fr[k].times(lp_spec_512[k]);
    }
    // Truncate linear-convolved `"same"` length `n` (offset `127` samples for the 255-tap filter)
    // to match time-domain `np.convolve(..., mode="same")` + `16x` rfft upsampling exactly.
    portable_radix2_fft(&mut fl, true);
    portable_radix2_fft(&mut fr, true);

    let center_off = 127usize;
    let n_pad = n.next_power_of_two().max(32); // 128, 256
    let up = 16usize;
    let m_up = 2 * n_pad * up; // 4096 or 8192

    let mut sl = vec![PortableComplex::default(); n_pad];
    let mut sr = vec![PortableComplex::default(); n_pad];
    for i in 0..n {
        sl[i] = PortableComplex::new(fl[center_off + i].re, 0.0);
        sr[i] = PortableComplex::new(fr[center_off + i].re, 0.0);
    }
    portable_radix2_fft(&mut sl, false);
    portable_radix2_fft(&mut sr, false);

    // Upsample both spectra by `16x` into `n_up = n_pad * 16`, then cross-correlate in `m_up = 2 * n_up`.
    let n_up = n_pad * up;
    let mut ul = vec![PortableComplex::default(); n_up];
    let mut ur = vec![PortableComplex::default(); n_up];
    ul[0] = sl[0];
    ur[0] = sr[0];
    for k in 1..(n_pad / 2) {
        ul[k] = sl[k];
        ul[n_up - k] = sl[n_pad - k];
        ur[k] = sr[k];
        ur[n_up - k] = sr[n_pad - k];
    }
    ul[n_pad / 2] = PortableComplex::new(0.5 * sl[n_pad / 2].re, 0.5 * sl[n_pad / 2].im);
    ul[n_up - n_pad / 2] = ul[n_pad / 2].conjugate();
    ur[n_pad / 2] = PortableComplex::new(0.5 * sr[n_pad / 2].re, 0.5 * sr[n_pad / 2].im);
    ur[n_up - n_pad / 2] = ur[n_pad / 2].conjugate();
    portable_radix2_fft(&mut ul, true);
    portable_radix2_fft(&mut ur, true);

    let valid_up = n * up;
    let mut cl = vec![PortableComplex::default(); m_up];
    let mut cr = vec![PortableComplex::default(); m_up];
    for i in 0..valid_up {
        cl[i] = PortableComplex::new(ul[i].re, 0.0);
        cr[i] = PortableComplex::new(ur[i].re, 0.0);
    }
    portable_radix2_fft(&mut cl, false);
    portable_radix2_fft(&mut cr, false);
    for k in 0..m_up {
        cl[k] = cl[k].times(cr[k].conjugate());
    }
    portable_radix2_fft(&mut cl, true);

    let search = (valid_up.min(1_600)) as isize;
    let mut best_lag = 0isize;
    let mut best_val = f64::NEG_INFINITY;
    for lag in -search..=search {
        let idx = if lag < 0 { ((m_up as isize) + lag) as usize } else { lag as usize };
        let val = cl[idx].re;
        if val > best_val {
            best_val = val;
            best_lag = lag;
        }
    }
    if best_val <= 1.0e-24 {
        return 0.0;
    }
    let delta = if subbin_parabolic && best_lag.abs() < search {
        let lag_m = best_lag - 1;
        let lag_p = best_lag + 1;
        let idx_m = if lag_m < 0 { ((m_up as isize) + lag_m) as usize } else { lag_m as usize };
        let idx_p = if lag_p < 0 { ((m_up as isize) + lag_p) as usize } else { lag_p as usize };
        let ym = cl[idx_m].re;
        let yp = cl[idx_p].re;
        let denom = ym - 2.0 * best_val + yp;
        if denom < -1.0e-30 { (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5) } else { 0.0 }
    } else {
        0.0
    };
    ((best_lag as f64) + delta) / (up as f64)
}

/// Public diagnostic helper: estimates the `1.5 kHz` low-passed `16x`-upsampled cross-correlation
/// ITD (`microseconds`, `tau_left - tau_right`) of any [`HrirPair`] at `sample_rate_hz` using
/// portable bit-exact arithmetic.
#[must_use]
pub fn estimate_hrir_pair_itd_us(pair: &HrirPair, sample_rate_hz: f64) -> f64 {
    let lp_512 = precompute_lowpass_512(1_500.0, sample_rate_hz);
    let lag_samples = estimate_hrir_itd_samples_fast(&pair.left, &pair.right, &lp_512);
    (lag_samples / sample_rate_hz) * 1.0e6
}

/// Public diagnostic helper: octave-band ILD (`dB`, right ear minus left ear across
/// `[centre_hz / sqrt(2), centre_hz * sqrt(2))`) of an [`HrirPair`] at `sample_rate_hz` via a
/// `1 024`-point portable radix-2 DFT.
#[must_use]
pub fn estimate_hrir_pair_ild_db(pair: &HrirPair, centre_hz: f64, sample_rate_hz: f64) -> f64 {
    const N_FFT: usize = 1_024;
    let mut fl = [PortableComplex::default(); N_FFT];
    let mut fr = [PortableComplex::default(); N_FFT];
    for (i, &v) in pair.left.iter().take(N_FFT).enumerate() {
        fl[i] = PortableComplex::new(v, 0.0);
    }
    for (i, &v) in pair.right.iter().take(N_FFT).enumerate() {
        fr[i] = PortableComplex::new(v, 0.0);
    }
    portable_radix2_fft(&mut fl, false);
    portable_radix2_fft(&mut fr, false);

    let root2 = std::f64::consts::SQRT_2;
    let f_lo = centre_hz / root2;
    let f_hi = centre_hz * root2;
    let mut pow_l = 1.0e-30;
    let mut pow_r = 1.0e-30;
    for k in 0..=(N_FFT / 2) {
        let freq = (k as f64) * sample_rate_hz / (N_FFT as f64);
        if freq >= f_lo && freq < f_hi {
            pow_l += fl[k].norm_squared();
            pow_r += fr[k].norm_squared();
        }
    }
    10.0 * cav_core::acoustics::portable_log10(pow_r / pow_l)
}

/// Minimum-phase reconstruction of `ear_ir` via a `1 024`-point real cepstrum using
/// [`portable_radix2_fft`], [`cav_core::portable::ln`] and [`cav_core::portable::exp`], placed
/// after a `pre_pad`-sample causal zero guard so positive and negative excess-ITD shifts never
/// wrap across `t = 0`.
fn minimum_phase_padded(ear_ir: &[f64], pre_pad: usize) -> Vec<f64> {
    const N_FFT: usize = 1_024;
    let mut spec = [PortableComplex::default(); N_FFT];
    for (i, &v) in ear_ir.iter().take(N_FFT).enumerate() {
        spec[i] = PortableComplex::new(v, 0.0);
    }
    portable_radix2_fft(&mut spec, false);

    let mut cep = [PortableComplex::default(); N_FFT];
    for k in 0..N_FFT {
        let mag_sq = spec[k].norm_squared().clamp(1.0e-24, 1.0e24);
        cep[k] = PortableComplex::new(0.5 * portable_ln(mag_sq), 0.0);
    }
    portable_radix2_fft(&mut cep, true);

    // Causal cepstral window: 1 at n = 0 and n = N/2, 2 on 1..N/2, 0 on N/2+1..N.
    for (k, slot) in cep.iter_mut().enumerate() {
        let w = if k == 0 || k == N_FFT / 2 {
            1.0
        } else if k < N_FFT / 2 {
            2.0
        } else {
            0.0
        };
        *slot = PortableComplex::new(slot.re * w, 0.0);
    }
    portable_radix2_fft(&mut cep, false);

    for slot in &mut cep {
        let mag = portable_exp(slot.re);
        // slot.im is in radians -> turns = slot.im / (2 * pi).
        let (sin_p, cos_p) = sin_cos_turns(slot.im / (2.0 * PI));
        *slot = PortableComplex::new(mag * cos_p, mag * sin_p);
    }
    portable_radix2_fft(&mut cep, true);

    let out_len = ear_ir.len();
    let mut out = vec![0.0; out_len];
    let pad = pre_pad.min(out_len);
    let keep = out_len - pad;
    for i in 0..keep {
        out[pad + i] = cep[i].re;
    }
    out
}

/// Shifts `ear_ir` by `shift_samples` (positive delays arrival later) using a 49-tap (`±24`)
/// Kaiser-windowed sinc (`beta = 8.0`, `+ - * / sqrt` and [`cav_core::trig`] only).
fn fractional_shift_kaiser(ear_ir: &[f64], shift_samples: f64) -> Vec<f64> {
    const HALF: isize = 24;
    const BETA: f64 = 8.0;
    let n = ear_ir.len();
    let inv_i0 = 1.0 / bessel_i0(BETA);
    let mut out = vec![0.0; n];
    for (i, dst) in out.iter_mut().enumerate() {
        let center = (i as f64) - shift_samples;
        let c_int = crate::portable_floor_i64(center) as isize;
        let mut acc = 0.0;
        for off in -HALF..=HALF {
            let src_idx = c_int + off;
            if src_idx < 0 || (src_idx as usize) >= n {
                continue;
            }
            let diff = center - (src_idx as f64);
            let ratio = diff / (HALF as f64);
            let inside = 1.0 - ratio * ratio;
            if inside <= 0.0 {
                continue;
            }
            let win = bessel_i0(BETA * inside.sqrt()) * inv_i0;
            acc += ear_ir[src_idx as usize] * portable_sinc(diff) * win;
        }
        *dst = acc;
    }
    out
}
