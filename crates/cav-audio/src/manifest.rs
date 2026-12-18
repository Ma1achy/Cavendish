//! CC0 recorded-sample manifest and deterministic sample registry
//! (`TASK-S31-10`, `docs/research/audio.md` §8).
//!
//! Cavendish's core audio sources are procedural and parametric so the repository ships **zero**
//! recorded audio files. Recorded samples are supported strictly as an opt-in hook
//! ([`Generator::Sample`]) backed by a [`SampleManifest`] that validates **CC0-1.0** licence
//! provenance per file, non-empty `source` attribution, safe relative paths, 64-character lowercase
//! SHA-256 digests, and [`crate::MAX_SAMPLE_TABLE_LEN`] bounds before any buffer is registered.
//!
//! Non-open or commercial-restricted packs (*Sonniss GDC*, *Royalty-Free*, `CC-BY`, `CC-BY-SA`,
//! `Proprietary`, `AllRightsReserved`, or unknown licence tags) are explicitly flagged and
//! refused.

use std::collections::BTreeMap;
use std::fmt;

use crate::{
    AudioError, Directivity, EAR_BANDS, GainLaw, Generator, INFRA_BANDS, MAX_SAMPLE_TABLE_LEN, SoundSource,
    SourceAttachment, SourceId, fnv1a_64,
};

/// Maximum entries permitted in one [`SampleManifest`] (`docs/slices/S2.md` §3.1 bound).
pub const MAX_SAMPLE_MANIFEST_ENTRIES: usize = 1_024;

/// Maximum UTF-8 byte length of a sample `id`.
pub const MAX_SAMPLE_ID_LEN: usize = 128;

/// Maximum UTF-8 byte length of a sample relative `path`.
pub const MAX_SAMPLE_PATH_LEN: usize = 256;

/// Maximum UTF-8 byte length of a sample `source` attribution string.
pub const MAX_SAMPLE_SOURCE_LEN: usize = 256;

/// Canonical CC0 licence tag stored in validated [`SampleManifestEntry`] records.
pub const CC0_CANONICAL_LICENCE: &str = "CC0-1.0";

/// Validated open licence permitted for recorded audio samples (`CC0-1.0` only;
/// `docs/research/audio.md` §8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SampleLicence {
    /// Creative Commons Zero 1.0 Universal (`CC0` / `CC0-1.0`).
    Cc0,
}

impl SampleLicence {
    /// Canonical SPDX licence identifier (`"CC0-1.0"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cc0 => CC0_CANONICAL_LICENCE,
        }
    }

    /// Validates a per-file licence tag, accepting only `CC0` / `CC0-1.0` and refusing
    /// *Sonniss GDC*, *Royalty-Free*, `CC-BY*`, `Proprietary`, `AllRightsReserved`, or empty/unknown
    /// tags with [`SampleManifestError::RefusedLicence`].
    ///
    /// # Errors
    /// Returns [`SampleManifestError::RefusedLicence`] whenever `raw` is not CC0.
    pub fn parse(raw: &str) -> Result<Self, SampleManifestError> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        if matches!(lower.as_str(), "cc0" | "cc0-1.0" | "cc0 1.0" | "cc0-1.0 universal") {
            return Ok(Self::Cc0);
        }
        Err(SampleManifestError::RefusedLicence { licence: trimmed.to_owned() })
    }
}

/// Errors returned when validating a [`SampleManifest`], [`SampleManifestEntry`], or
/// [`SampleRegistry`] operation.
#[derive(Clone, Debug, PartialEq)]
pub enum SampleManifestError {
    /// Entry count exceeded [`MAX_SAMPLE_MANIFEST_ENTRIES`].
    TooManyEntries {
        /// Supplied entry count.
        count: usize,
        /// Hard cap.
        max: usize,
    },
    /// Invalid or empty sample identifier.
    InvalidId {
        /// Rejected identifier.
        id: String,
    },
    /// Duplicate sample identifier in a manifest.
    DuplicateId {
        /// Duplicate identifier.
        id: String,
    },
    /// Empty, absolute, or path-traversing file path.
    InvalidPath {
        /// Owning sample identifier.
        id: String,
        /// Rejected path.
        path: String,
    },
    /// Missing or oversized provenance `source` string.
    InvalidSource {
        /// Owning sample identifier.
        id: String,
    },
    /// Non-CC0, flagged, or unknown per-file licence.
    RefusedLicence {
        /// Rejected licence tag.
        licence: String,
    },
    /// Malformed SHA-256 hex digest (must be 64 lowercase hexadecimal characters).
    InvalidSha256 {
        /// Owning sample identifier.
        id: String,
        /// Rejected digest string.
        sha256: String,
    },
    /// Invalid sample rate, channel count, or frame count (`> MAX_SAMPLE_TABLE_LEN`).
    InvalidAudioFormat {
        /// Owning sample identifier.
        id: String,
        /// Diagnostic reason.
        reason: &'static str,
    },
    /// Invalid nominal octave-band power value.
    InvalidBandPower {
        /// Owning sample identifier.
        id: String,
        /// Band index.
        band: usize,
    },
    /// Requested sample `id` is not registered in the manifest or buffer store.
    MissingSample {
        /// Missing identifier.
        id: String,
    },
    /// Underlying [`AudioError`] when constructing a [`SoundSource`].
    Audio(AudioError),
}

impl fmt::Display for SampleManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyEntries { count, max } => {
                write!(f, "sample manifest has {count} entries, exceeding cap {max}")
            }
            Self::InvalidId { id } => write!(f, "invalid sample id `{id}`"),
            Self::DuplicateId { id } => write!(f, "duplicate sample id `{id}` in manifest"),
            Self::InvalidPath { id, path } => {
                write!(f, "sample `{id}` has disallowed or invalid path `{path}`")
            }
            Self::InvalidSource { id } => {
                write!(f, "sample `{id}` must provide a non-empty provenance `source` string")
            }
            Self::RefusedLicence { licence } => write!(
                f,
                "sample licence `{licence}` is refused; only CC0 (`CC0-1.0`) samples are permitted \
                 (Sonniss, royalty-free, CC-BY, proprietary and unverified packs are excluded)"
            ),
            Self::InvalidSha256 { id, sha256 } => {
                write!(f, "sample `{id}` sha256 `{sha256}` must be 64 lowercase hex characters")
            }
            Self::InvalidAudioFormat { id, reason } => write!(f, "sample `{id}`: {reason}"),
            Self::InvalidBandPower { id, band } => {
                write!(f, "sample `{id}` band {band} power must be finite and non-negative")
            }
            Self::MissingSample { id } => write!(f, "sample `{id}` is not present in manifest/registry"),
            Self::Audio(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for SampleManifestError {}

impl From<AudioError> for SampleManifestError {
    fn from(value: AudioError) -> Self {
        Self::Audio(value)
    }
}

/// Validated metadata record for one CC0 sample file (`docs/research/audio.md` §8).
#[derive(Clone, Debug, PartialEq)]
pub struct SampleManifestEntry {
    /// Unique sample identifier (`1..=128` ASCII `[A-Za-z0-9_./-]`).
    pub id: String,
    /// Relative path under the sample root (no `..` segments or leading `/`).
    pub path: String,
    /// Upstream author / archive provenance attribution (non-empty).
    pub source: String,
    /// Verified per-file open licence (`CC0-1.0` only).
    pub licence: SampleLicence,
    /// Lowercase 64-character SHA-256 hex digest of the source audio file.
    pub sha256: String,
    /// Audio file sample rate, hertz (`> 0`).
    pub sample_rate_hz: u32,
    /// Channel count (`1` mono, `2` stereo).
    pub channels: u16,
    /// Frame count (`1..=MAX_SAMPLE_TABLE_LEN`).
    pub frame_count: usize,
    /// Nominal 8-octave-band (`63 Hz … 8 kHz`) radiated power spectrum, watts.
    pub nominal_ear_power_w: [f64; EAR_BANDS],
}

impl SampleManifestEntry {
    /// Validates all fields of this entry before inserting into a [`SampleManifest`].
    ///
    /// # Errors
    /// Returns [`SampleManifestError`] naming the first violated invariant.
    pub fn validate(&self) -> Result<(), SampleManifestError> {
        let id_ok = !self.id.is_empty()
            && self.id.len() <= MAX_SAMPLE_ID_LEN
            && self.id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/'))
            && !self.id.contains("..");
        if !id_ok {
            return Err(SampleManifestError::InvalidId { id: self.id.clone() });
        }
        let path_ok = !self.path.is_empty()
            && self.path.len() <= MAX_SAMPLE_PATH_LEN
            && !self.path.starts_with('/')
            && !self.path.starts_with('\\')
            && !self.path.contains(':')
            && !self.path.split(['/', '\\']).any(|seg| seg.is_empty() || seg == "." || seg == "..");
        if !path_ok {
            return Err(SampleManifestError::InvalidPath { id: self.id.clone(), path: self.path.clone() });
        }
        if self.source.trim().is_empty() || self.source.len() > MAX_SAMPLE_SOURCE_LEN {
            return Err(SampleManifestError::InvalidSource { id: self.id.clone() });
        }
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(SampleManifestError::InvalidSha256 {
                id: self.id.clone(),
                sha256: self.sha256.clone(),
            });
        }
        if self.sample_rate_hz == 0 {
            return Err(SampleManifestError::InvalidAudioFormat {
                id: self.id.clone(),
                reason: "sample_rate_hz must be > 0",
            });
        }
        if !matches!(self.channels, 1 | 2) {
            return Err(SampleManifestError::InvalidAudioFormat {
                id: self.id.clone(),
                reason: "channels must be 1 (mono) or 2 (stereo)",
            });
        }
        if self.frame_count == 0 || self.frame_count > MAX_SAMPLE_TABLE_LEN {
            return Err(SampleManifestError::InvalidAudioFormat {
                id: self.id.clone(),
                reason: "frame_count must be in 1..=MAX_SAMPLE_TABLE_LEN",
            });
        }
        for (band, &w) in self.nominal_ear_power_w.iter().enumerate() {
            if !(w.is_finite() && w >= 0.0) {
                return Err(SampleManifestError::InvalidBandPower { id: self.id.clone(), band });
            }
        }
        Ok(())
    }
}

/// Deterministic, canonically sorted (`BTreeMap`) manifest of CC0 sample files.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SampleManifest {
    entries: BTreeMap<String, SampleManifestEntry>,
}

impl SampleManifest {
    /// Empty manifest (default when the repository ships zero recordings).
    #[must_use]
    pub const fn empty() -> Self {
        Self { entries: BTreeMap::new() }
    }

    /// Validates and builds a canonically ordered [`SampleManifest`] from `entries`, refusing
    /// duplicates, non-CC0 licences, invalid paths, and oversized tables.
    ///
    /// # Errors
    /// Returns [`SampleManifestError`] on any invalid or duplicate entry.
    pub fn try_new(entries: Vec<SampleManifestEntry>) -> Result<Self, SampleManifestError> {
        if entries.len() > MAX_SAMPLE_MANIFEST_ENTRIES {
            return Err(SampleManifestError::TooManyEntries {
                count: entries.len(),
                max: MAX_SAMPLE_MANIFEST_ENTRIES,
            });
        }
        let mut map = BTreeMap::new();
        for entry in entries {
            entry.validate()?;
            if map.contains_key(&entry.id) {
                return Err(SampleManifestError::DuplicateId { id: entry.id });
            }
            map.insert(entry.id.clone(), entry);
        }
        Ok(Self { entries: map })
    }

    /// Number of registered CC0 sample entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the manifest contains zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a manifest entry by `id`.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&SampleManifestEntry> {
        self.entries.get(id)
    }

    /// Sorted iterator over `(id, entry)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &SampleManifestEntry)> {
        self.entries.iter()
    }

    /// Deterministic 64-bit FNV-1a digest over all sorted entries (independent of original input
    /// insertion order).
    #[must_use]
    pub fn deterministic_digest(&self) -> u64 {
        let mut bytes = Vec::with_capacity(self.entries.len() * 128);
        bytes.extend_from_slice(b"CAV-SAMPLE-MANIFEST-V1\0");
        bytes.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        for entry in self.entries.values() {
            push_len_str(&mut bytes, &entry.id);
            push_len_str(&mut bytes, &entry.path);
            push_len_str(&mut bytes, &entry.source);
            push_len_str(&mut bytes, entry.licence.as_str());
            push_len_str(&mut bytes, &entry.sha256);
            bytes.extend_from_slice(&entry.sample_rate_hz.to_le_bytes());
            bytes.extend_from_slice(&entry.channels.to_le_bytes());
            bytes.extend_from_slice(&(entry.frame_count as u64).to_le_bytes());
            for &w in &entry.nominal_ear_power_w {
                bytes.extend_from_slice(&w.to_bits().to_le_bytes());
            }
        }
        fnv1a_64(&bytes)
    }
}

fn push_len_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Deterministic in-memory registry binding a validated [`SampleManifest`] to decoded mono waveforms
/// for [`Generator::Sample`] playback.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SampleRegistry {
    manifest: SampleManifest,
    buffers: BTreeMap<String, Vec<f64>>,
}

impl SampleRegistry {
    /// Creates an empty registry backed by `manifest`.
    #[must_use]
    pub fn new(manifest: SampleManifest) -> Self {
        Self { manifest, buffers: BTreeMap::new() }
    }

    /// Borrowed validated [`SampleManifest`].
    #[must_use]
    pub const fn manifest(&self) -> &SampleManifest {
        &self.manifest
    }

    /// Registers a decoded mono waveform for manifest entry `id`, verifying that `id` exists in the
    /// manifest, `samples.len() == entry.frame_count`, and every sample is finite.
    ///
    /// # Errors
    /// Returns [`SampleManifestError`] if `id` is missing, frame count mismatches, or samples
    /// contain `NaN`/`Inf`.
    pub fn register_mono_buffer(&mut self, id: &str, samples: Vec<f64>) -> Result<(), SampleManifestError> {
        let Some(entry) = self.manifest.get(id) else {
            return Err(SampleManifestError::MissingSample { id: id.to_owned() });
        };
        if samples.len() != entry.frame_count {
            return Err(SampleManifestError::InvalidAudioFormat {
                id: id.to_owned(),
                reason: "registered mono buffer length does not match manifest frame_count",
            });
        }
        if !samples.iter().all(|s| s.is_finite()) {
            return Err(SampleManifestError::InvalidAudioFormat {
                id: id.to_owned(),
                reason: "sample buffer contains non-finite values",
            });
        }
        self.buffers.insert(id.to_owned(), samples);
        Ok(())
    }

    /// Deterministic 64-bit FNV-1a digest across both the sorted manifest and all registered buffers.
    #[must_use]
    pub fn deterministic_digest(&self) -> u64 {
        let mut bytes = Vec::with_capacity(256);
        bytes.extend_from_slice(&self.manifest.deterministic_digest().to_le_bytes());
        bytes.extend_from_slice(&(self.buffers.len() as u64).to_le_bytes());
        for (id, buf) in &self.buffers {
            push_len_str(&mut bytes, id);
            bytes.extend_from_slice(&(buf.len() as u64).to_le_bytes());
            for &s in buf {
                bytes.extend_from_slice(&s.to_bits().to_le_bytes());
            }
        }
        fnv1a_64(&bytes)
    }

    /// Builds a [`SoundSource`] for registered sample `id` using [`Generator::Sample`].
    ///
    /// Uses `power_override_w` when provided, otherwise the manifest entry's
    /// `nominal_ear_power_w`.
    ///
    /// # Errors
    /// Returns [`SampleManifestError::MissingSample`] if either the manifest entry or its decoded
    /// buffer is absent, or [`SampleManifestError::Audio`] if power/table validation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn build_sound_source(
        &self,
        id: &str,
        source_id: SourceId,
        attachment: SourceAttachment,
        power_override_w: Option<[f64; EAR_BANDS]>,
        directivity: Directivity,
        gain_law: GainLaw,
        start_sample: i64,
        looping: bool,
    ) -> Result<SoundSource, SampleManifestError> {
        let Some(entry) = self.manifest.get(id) else {
            return Err(SampleManifestError::MissingSample { id: id.to_owned() });
        };
        let Some(samples) = self.buffers.get(id) else {
            return Err(SampleManifestError::MissingSample { id: id.to_owned() });
        };
        let ear_power = power_override_w.unwrap_or(entry.nominal_ear_power_w);
        let src = SoundSource::try_new(
            source_id,
            attachment,
            ear_power,
            [0.0; INFRA_BANDS],
            directivity,
            gain_law,
            Generator::Sample { samples: samples.clone(), start_sample, looping },
        )?;
        Ok(src)
    }
}
