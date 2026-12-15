//! World-snapped acoustic source tree: integer fixed-point octree summaries, rigorous
//! second-order cut with `10°` angular gate, and fixed-point integer audibility culling
//! (`TASK-S31-08`, `docs/research/audio.md` §§6.2 `SA-12`, 7, 9.3, 10; following the pattern of
//! `S21-08` `crates/cav-core/src/voxel/emitter.rs` and `crates/cav-sim/src/world/emitters.rs`).
//!
//! Conventions and determinism rules:
//! - SI units throughout: world positions in metres `(x east, y north, z up)`, acoustic power in
//!   watts (`W`), received intensity in `W/m^2`, sound pressure level in `dB SPL` (re `20 µPa`),
//!   frequencies in hertz (`Hz`), sound speed in `m/s`;
//! - **Integer fixed-point summaries**: each octave band (`EAR_BANDS = 8`, `63 Hz … 8 kHz`) holds
//!   fixed-point power (`POWER_ONE = 2^40` units/W in `u128`), integer first moments `Σ Φ_b x`
//!   (`i128` in sub-voxel `pos_units` about the node corner, `CELL_POS_UNITS = 4 096` per finest
//!   cell), integer second moments `Σ Φ_b |x|^2` ([`U256`]), and per-band integer [`Bounds`]. All
//!   sums and shifts are exact checked integer arithmetic, yielding bit-identical trees in any
//!   source order and on any thread count (`SA-12`);
//! - **World-snapped cut with no history**: the octree lives on a fixed world [`WorldGrid`], and
//!   the cut is a pure function of `(tree, listener_pos, config, air)` with no listener-path
//!   history or hysteresis ratchet. Each band is cut independently via the `10°` angular subtense
//!   gate (`e / d <= sin(5°)`) and the rigorous second-order error bound
//!   `3 A_2 (d + e)^2 <= eps_geom * Phi * (d - e)^4` (plus exact air-absorption variation bound),
//!   using each band's power-weighted centroid and exact integer-derived spread;
//! - **Portable bit-exact arithmetic**: uses only `+`, `-`, `*`, `/`, `sqrt`,
//!   [`cav_core::portable::exp`], [`cav_core::acoustics::portable_log10`], and
//!   [`cav_core::trig::sin_cos_turns`] (`0` `mul_add`, `0` platform `libm`, `0` `HashMap`, `0`
//!   `unsafe`).

use std::collections::BTreeMap;
use std::f64::consts::{LN_10, PI};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use cav_core::acoustics::{EAR_BAND_CENTRES_HZ, EAR_BANDS, portable_log10};
use cav_core::maths::Vec3;
use cav_core::portable::exp;
use cav_core::trig::sin_cos_turns;
use cav_core::voxel::emitter::{Bounds, MAX_OFFSET, U256};
use cav_core::voxel::world::{CHUNK_SIDE, ChunkKey, WorldGrid};

use crate::air::AirMedium;
use crate::{
    AIR_DENSITY_KG_M3, GainLaw, MIN_DISTANCE_M, SoundSource, SourceId, portable_floor_i64, portable_rint_i64,
};

/// `log2` of [`POWER_ONE`] (`40` bits = `2^40` units per watt).
pub const POWER_UNIT_BITS: u32 = 40;

/// Fixed-point units of acoustic power in one watt (`2^40` ≈ `1.10e12` units/W).
pub const POWER_ONE: u64 = 1 << POWER_UNIT_BITS;

/// `log2` of [`CELL_POS_UNITS`] (`12` bits = `4 096` sub-voxel units per finest cell).
pub const CELL_POS_BITS: u32 = 12;

/// Sub-voxel integer position units per finest voxel cell along each axis (`4 096`).
pub const CELL_POS_UNITS: i64 = 1 << CELL_POS_BITS;

/// Sub-voxel integer position units along one chunk side (`32 * 4 096 = 131 072`).
pub const CHUNK_POS_UNITS: i64 = (CHUNK_SIDE as i64) * CELL_POS_UNITS;

/// Maximum per-band acoustic power accepted for one source in [`SourceTree`], watts (`1.0e6 W` =
/// `180 dB SWL`), leaving ample headroom in `u64` (`POWER_ONE * 1e6 ≈ 2^60`) and `u128`.
pub const MAX_BAND_POWER_WATTS: f64 = 1.0e6;

/// Maximum coordinate magnitude of a [`ChunkKey`] in [`SourceTree`] (`2^20 = 1 048 576` chunks),
/// keeping every node offset well within [`MAX_OFFSET`] (`2^42`).
pub const MAX_SOURCE_TREE_KEY: i64 = 1 << 20;

/// Hard upper bound on sources admitted into one [`SourceTree`] (`docs/slices/S2.md` §3.1 `A33`).
pub const MAX_SOURCE_TREE_SOURCES: usize = 65_536;

/// Hard upper bound on non-empty chunks in one [`SourceTree`] (`docs/slices/S2.md` §3.1 `A33`).
pub const MAX_SOURCE_TREE_CHUNKS: usize = 131_072;

/// Hard upper bound on total nodes across all levels of one [`SourceTree`] (`docs/slices/S2.md`
/// §3.1 `A33`).
pub const MAX_SOURCE_TREE_NODES: usize = 180_000;

/// Maximum octree level permitted for [`SourceTree::build`] (`20`, `2^20` chunks a side).
pub const MAX_SOURCE_TREE_LEVEL: u8 = 20;

/// Default relative intensity error tolerance `epsilon` for [`SourceCutConfig`] (`0.05` = `5 %`,
/// `<= 0.223 dB`).
pub const DEFAULT_CUT_EPSILON: f64 = 0.05;

/// Default maximum angular diameter subtended by a merged node in [`SourceCutConfig`], degrees
/// (`10.0°`; `docs/research/audio.md` §7).
pub const DEFAULT_CUT_MAX_ANGULAR_DEG: f64 = 10.0;

/// Default per-band cut item cap (`256`, matching `S21-09` `LightParams::max_nodes`).
pub const DEFAULT_CUT_MAX_NODES: usize = 256;

/// Hard upper bound on per-band cut item cap (`docs/slices/S2.md` §3.1 `A33`).
pub const MAX_CUT_NODES: usize = 1_024;

/// Default integer right-shift for the masking floor in [`AudibilityConfig`] (`20` bits ->
/// `2^-20 ≈ -60.21 dB` below the total received sum).
pub const DEFAULT_MASKING_SHIFT_BITS: u32 = 20;

/// Maximum integer right-shift accepted by [`AudibilityConfig`] (`40` bits ≈ `-120.4 dB`).
pub const MAX_MASKING_SHIFT_BITS: u32 = 40;

/// Fixed-point units of received intensity in `1.0 W/m^2` (`2^64`).
const INTENSITY_FIXED_SCALE: f64 = 18_446_744_073_709_551_616.0;

/// Reference mean-square acoustic pressure `(20 µPa)^2 = 4.0e-10 Pa^2` (`0 dB SPL`).
const P_REF_SQ_PA2: f64 = 4.0e-10;

/// Four-pi spherical surface factor `4 * pi`.
const FOUR_PI: f64 = 4.0 * PI;

/// Default per-octave-band absolute threshold of hearing (`63 Hz … 8 kHz`) in `dB SPL`
/// (approximating ISO 226 quiet thresholds).
pub const DEFAULT_ABS_THRESHOLD_DB_SPL: [f64; EAR_BANDS] = [37.5, 22.1, 11.4, 4.4, 2.4, 0.0, -3.0, 12.0];

/// Errors returned when constructing or querying a [`SourceSummary`], [`SourceTree`],
/// [`SourceCutConfig`], or [`AudibilityConfig`].
#[derive(Clone, Debug, PartialEq)]
pub enum SourceTreeError {
    /// A fixed-point power sum (`u128`) would overflow.
    FluxOverflow,
    /// A first-moment sum (`i128`) would overflow.
    FirstMomentOverflow,
    /// A second-moment sum (`U256`) would overflow.
    SecondMomentOverflow,
    /// A sub-voxel coordinate or shift is negative or beyond [`MAX_OFFSET`].
    OffsetOutOfRange,
    /// An acoustic band power in watts was non-finite, negative, or above [`MAX_BAND_POWER_WATTS`].
    BadPower {
        /// Octave band index (`0..8`).
        band: usize,
        /// Rejected power, watts.
        watts: f64,
    },
    /// A world position was non-finite or mapped outside [`MAX_SOURCE_TREE_KEY`].
    PositionOutOfRange {
        /// World coordinates, metres.
        pos: [f64; 3],
    },
    /// The supplied [`WorldGrid`] had a non-positive or non-finite pitch or non-finite origin.
    InvalidGrid,
    /// Input source count exceeded [`MAX_SOURCE_TREE_SOURCES`].
    TooManySources {
        /// Supplied source count.
        count: usize,
        /// Hard cap ([`MAX_SOURCE_TREE_SOURCES`]).
        max: usize,
    },
    /// Active chunk count exceeded [`MAX_SOURCE_TREE_CHUNKS`].
    TooManyChunks {
        /// Active chunk count.
        count: usize,
        /// Hard cap ([`MAX_SOURCE_TREE_CHUNKS`]).
        max: usize,
    },
    /// Total octree node count exceeded [`MAX_SOURCE_TREE_NODES`].
    TooManyNodes {
        /// Node count.
        count: usize,
        /// Hard cap ([`MAX_SOURCE_TREE_NODES`]).
        max: usize,
    },
    /// Requested top octree level exceeded [`MAX_SOURCE_TREE_LEVEL`].
    LevelOutOfRange {
        /// Requested level.
        level: u8,
        /// Hard cap ([`MAX_SOURCE_TREE_LEVEL`]).
        max: u8,
    },
    /// A [`SourceCutConfig`] or [`AudibilityConfig`] field was outside its valid domain.
    InvalidCutConfig {
        /// Field name.
        field: &'static str,
        /// Rejected numeric value.
        value: f64,
    },
}

impl fmt::Display for SourceTreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FluxOverflow => {
                f.write_str("SourceFluxOverflow: fixed-point acoustic power sum exceeded u128")
            }
            Self::FirstMomentOverflow => {
                f.write_str("SourceFirstMomentOverflow: first moment of power exceeded i128")
            }
            Self::SecondMomentOverflow => {
                f.write_str("SourceSecondMomentOverflow: second moment of power exceeded 256 bits")
            }
            Self::OffsetOutOfRange => {
                f.write_str("SourceOffsetOutOfRange: sub-voxel coordinate or shift exceeded bounds")
            }
            Self::BadPower { band, watts } => write!(
                f,
                "band {band} acoustic power {watts} W must be finite and in 0 ..= {MAX_BAND_POWER_WATTS}"
            ),
            Self::PositionOutOfRange { pos } => {
                write!(f, "source position {pos:?} m is outside SourceTree world bounds")
            }
            Self::InvalidGrid => f.write_str("SourceTree WorldGrid must have finite origin and pitch > 0"),
            Self::TooManySources { count, max } => {
                write!(f, "source tree input count {count} exceeds cap of {max}")
            }
            Self::TooManyChunks { count, max } => {
                write!(f, "source tree chunk count {count} exceeds cap of {max}")
            }
            Self::TooManyNodes { count, max } => {
                write!(f, "source tree node count {count} exceeds cap of {max}")
            }
            Self::LevelOutOfRange { level, max } => {
                write!(f, "source tree top level {level} exceeds cap of {max}")
            }
            Self::InvalidCutConfig { field, value } => {
                write!(f, "source cut/audibility parameter `{field}` is invalid: {value}")
            }
        }
    }
}

impl std::error::Error for SourceTreeError {}

/// A node key on the world-snapped acoustic source octree (`level 0` = one `32^3`-cell chunk).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SourceNodeKey {
    /// `0` for a chunk; level `l` spans `2^l` chunks (`32 * 2^l` finest cells) a side.
    pub level: u8,
    /// Integer coordinates at this level from the world grid origin.
    pub key: ChunkKey,
}

impl SourceNodeKey {
    /// The chunk `key` as a level-0 node.
    #[must_use]
    pub const fn chunk(key: ChunkKey) -> Self {
        Self { level: 0, key }
    }

    /// The parent node one level coarser holding `self`.
    #[must_use]
    pub const fn parent(self) -> Self {
        Self { level: self.level + 1, key: self.key.parent() }
    }

    /// Which octant of its parent `self` occupies (`bit 0` +x, `bit 1` +y, `bit 2` +z).
    #[must_use]
    pub fn octant(self) -> u8 {
        let bit = |v: i64| v.rem_euclid(2) as u8;
        bit(self.key.x) | (bit(self.key.y) << 1) | (bit(self.key.z) << 2)
    }

    /// Child node in `octant` (`0..8`) for a node with `level >= 1`.
    #[must_use]
    pub fn child(self, octant: u8) -> Self {
        let bit = |b: u8| i64::from((octant >> b) & 1);
        let k = self.key;
        Self {
            level: self.level.saturating_sub(1),
            key: ChunkKey::new(2 * k.x + bit(0), 2 * k.y + bit(1), 2 * k.z + bit(2)),
        }
    }
}

/// One physical acoustic source placed in the world for insertion into [`SourceTree`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceEntry {
    /// Stable source identifier.
    pub id: SourceId,
    /// World-frame position `(x east, y north, z up)`, metres.
    pub position: Vec3,
    /// Effective isotropic-equivalent acoustic power per audible octave band (`63 Hz … 8 kHz`),
    /// watts (`4 * W` when [`GainLaw::GroundPlane`] doubles acoustic pressure).
    pub band_power_watts: [f64; EAR_BANDS],
}

impl SourceEntry {
    /// Constructs a [`SourceEntry`] from explicit position and per-band powers in watts.
    #[must_use]
    pub const fn new(id: SourceId, position: Vec3, band_power_watts: [f64; EAR_BANDS]) -> Self {
        Self { id, position, band_power_watts }
    }

    /// Builds a [`SourceEntry`] from a [`SoundSource`] at `position`, folding
    /// [`GainLaw::GroundPlane`] (`+6 dB` pressure = `4x` free-field equivalent intensity) into
    /// `band_power_watts`.
    #[must_use]
    pub fn from_sound_source(src: &SoundSource, position: Vec3) -> Self {
        let factor = match src.gain_law() {
            GainLaw::FreeField => 1.0,
            GainLaw::GroundPlane => 4.0,
        };
        let ear = src.ear_power_watts();
        let band_power_watts = std::array::from_fn(|b| ear[b] * factor);
        Self { id: src.id(), position, band_power_watts }
    }
}

/// A quantised leaf source stored inside a level-0 chunk of [`SourceTree`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceLeaf {
    /// Source identifier.
    pub id: SourceId,
    /// Absolute integer sub-voxel coordinates from `grid.origin`, in `1 / CELL_POS_UNITS` cells.
    pub abs_pos_units: [i64; 3],
    /// Fixed-point acoustic power per octave band (`POWER_ONE` units/W).
    pub band_flux: [u64; EAR_BANDS],
}

/// Checks that every coordinate of `at` is within `0 ..= MAX_OFFSET`.
fn nonneg_pos(at: [i64; 3]) -> Result<[i64; 3], SourceTreeError> {
    if at.iter().all(|&v| (0..=MAX_OFFSET).contains(&v)) {
        Ok(at)
    } else {
        Err(SourceTreeError::OffsetOutOfRange)
    }
}

/// Converts a per-band power array in watts to fixed-point `u64` units (`POWER_ONE` = `2^40`
/// units/W), refusing non-finite, negative, or oversized values.
///
/// # Errors
/// Returns [`SourceTreeError::BadPower`] when any band is out of `0.0 ..= MAX_BAND_POWER_WATTS`.
pub fn power_to_fixed_flux(band_power_watts: [f64; EAR_BANDS]) -> Result<[u64; EAR_BANDS], SourceTreeError> {
    let mut out = [0u64; EAR_BANDS];
    for (band, (&watts, dst)) in band_power_watts.iter().zip(out.iter_mut()).enumerate() {
        if !watts.is_finite() || !(0.0..=MAX_BAND_POWER_WATTS).contains(&watts) {
            return Err(SourceTreeError::BadPower { band, watts });
        }
        let units = (watts * (POWER_ONE as f64)).round();
        *dst = units.clamp(0.0, u64::MAX as f64) as u64;
    }
    Ok(out)
}

/// Fixed-point octree summary of all acoustic sources inside one node, measured about the node's
/// corner in integer `pos_units`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceSummary {
    /// Fixed-point total acoustic power per audible octave band (`POWER_ONE` units/W).
    pub flux: [u128; EAR_BANDS],
    /// Integer first moment `Σ Φ_b x` per octave band (`pos_units * power_units`).
    pub first: [[i128; 3]; EAR_BANDS],
    /// Integer second moment `Σ Φ_b |x|^2` per octave band (`pos_units^2 * power_units`).
    pub second: [U256; EAR_BANDS],
    /// Bounding box of all active source positions about the node's corner, `pos_units`.
    pub bounds: Option<Bounds>,
    /// Per-band bounding box of active source positions (`bounds` restricted to sources with
    /// `flux[b] > 0`).
    pub band_bounds: [Option<Bounds>; EAR_BANDS],
    /// Number of active leaf sources aggregated into this node.
    pub source_count: u32,
}

impl SourceSummary {
    /// Size of one summary struct in bytes.
    pub const BYTES: usize = size_of::<Self>();

    /// Empty summary holding zero acoustic power.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            flux: [0; EAR_BANDS],
            first: [[0; 3]; EAR_BANDS],
            second: [U256::ZERO; EAR_BANDS],
            bounds: None,
            band_bounds: [None; EAR_BANDS],
            source_count: 0,
        }
    }

    /// Whether this summary holds no acoustic power in any band.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bounds.is_none()
    }

    /// Summary of a single point source at `at` `pos_units` about the node's corner with fixed-point
    /// `band_flux`. A source with zero flux in all bands returns [`Self::empty`].
    ///
    /// # Errors
    /// Returns [`SourceTreeError::OffsetOutOfRange`] if any coordinate is negative or beyond
    /// [`MAX_OFFSET`].
    pub fn of_source(at: [i64; 3], band_flux: [u64; EAR_BANDS]) -> Result<Self, SourceTreeError> {
        let at = nonneg_pos(at)?;
        if band_flux == [0; EAR_BANDS] {
            return Ok(Self::empty());
        }
        let mut out = Self::empty();
        let norm2: u128 = at.iter().map(|&v| (v as u128) * (v as u128)).sum();
        for b in 0..EAR_BANDS {
            let phi = u128::from(band_flux[b]);
            if phi == 0 {
                continue;
            }
            out.flux[b] = phi;
            for a in 0..3 {
                out.first[b][a] = (phi as i128) * i128::from(at[a]);
            }
            out.second[b] = U256::widening_mul(phi, norm2);
            out.band_bounds[b] = Some(Bounds { lo: at, hi: at });
        }
        out.bounds = Some(Bounds { lo: at, hi: at });
        out.source_count = 1;
        Ok(out)
    }

    /// Exact checked sum `self + other` about the same corner. Associative and commutative.
    ///
    /// # Errors
    /// Returns [`SourceTreeError::FluxOverflow`], [`SourceTreeError::FirstMomentOverflow`], or
    /// [`SourceTreeError::SecondMomentOverflow`] if any field exceeds its integer range.
    pub fn checked_add(&self, other: &Self) -> Result<Self, SourceTreeError> {
        let mut out = *self;
        for b in 0..EAR_BANDS {
            out.flux[b] = self.flux[b].checked_add(other.flux[b]).ok_or(SourceTreeError::FluxOverflow)?;
            for a in 0..3 {
                out.first[b][a] = self.first[b][a]
                    .checked_add(other.first[b][a])
                    .ok_or(SourceTreeError::FirstMomentOverflow)?;
            }
            out.second[b] =
                self.second[b].checked_add(other.second[b]).ok_or(SourceTreeError::SecondMomentOverflow)?;
            out.band_bounds[b] = match (self.band_bounds[b], other.band_bounds[b]) {
                (Some(x), Some(y)) => Some(Bounds {
                    lo: [0, 1, 2].map(|a| x.lo[a].min(y.lo[a])),
                    hi: [0, 1, 2].map(|a| x.hi[a].max(y.hi[a])),
                }),
                (x, None) => x,
                (None, y) => y,
            };
        }
        out.bounds = match (self.bounds, other.bounds) {
            (Some(x), Some(y)) => Some(Bounds {
                lo: [0, 1, 2].map(|a| x.lo[a].min(y.lo[a])),
                hi: [0, 1, 2].map(|a| x.hi[a].max(y.hi[a])),
            }),
            (x, None) => x,
            (None, y) => y,
        };
        out.source_count = self.source_count.saturating_add(other.source_count);
        Ok(out)
    }

    /// Shifts this summary to a parent corner `t` `pos_units` before the current corner, adding `t`
    /// to every source position via exact integer moment identities:
    /// `Σ Φ (x + t) = Σ Φ x + t Σ Φ` and `Σ Φ |x + t|^2 = Σ Φ |x|^2 + 2 t · Σ Φ x + |t|^2 Σ Φ`.
    ///
    /// # Errors
    /// Returns [`SourceTreeError::OffsetOutOfRange`] if `t` is negative or beyond [`MAX_OFFSET`], or
    /// moment overflow errors as [`Self::checked_add`].
    pub fn shifted(&self, t: [i64; 3]) -> Result<Self, SourceTreeError> {
        let t = nonneg_pos(t)?;
        let mut out = *self;
        let t2: u128 = t.iter().map(|&v| (v as u128) * (v as u128)).sum();
        for b in 0..EAR_BANDS {
            let phi = self.flux[b];
            if phi == 0 {
                continue;
            }
            let mut cross = U256::ZERO;
            for a in 0..3 {
                let m = self.first[b][a];
                let shift = phi
                    .checked_mul(u128::from(t[a].unsigned_abs()))
                    .and_then(|p| i128::try_from(p).ok())
                    .ok_or(SourceTreeError::FirstMomentOverflow)?;
                out.first[b][a] = m.checked_add(shift).ok_or(SourceTreeError::FirstMomentOverflow)?;
                let m_u = u128::try_from(m).map_err(|_| SourceTreeError::OffsetOutOfRange)?;
                cross = cross
                    .checked_add(U256::widening_mul(m_u, 2 * u128::from(t[a].unsigned_abs())))
                    .ok_or(SourceTreeError::SecondMomentOverflow)?;
            }
            out.second[b] = self.second[b]
                .checked_add(cross)
                .and_then(|s| s.checked_add(U256::widening_mul(phi, t2)))
                .ok_or(SourceTreeError::SecondMomentOverflow)?;
        }
        out.bounds = self
            .bounds
            .map(|b| Bounds { lo: [0, 1, 2].map(|a| b.lo[a] + t[a]), hi: [0, 1, 2].map(|a| b.hi[a] + t[a]) });
        for b in out.band_bounds.iter_mut().flatten() {
            *b = Bounds { lo: [0, 1, 2].map(|a| b.lo[a] + t[a]), hi: [0, 1, 2].map(|a| b.hi[a] + t[a]) };
        }
        Ok(out)
    }

    /// Power-weighted centroid of octave band `band`, in `pos_units` about the node's corner;
    /// `None` when `flux[band] == 0`.
    ///
    /// # Panics
    /// Panics if `band >= EAR_BANDS`.
    #[must_use]
    pub fn centroid(&self, band: usize) -> Option<[f64; 3]> {
        let phi = self.flux[band];
        if phi == 0 {
            return None;
        }
        let phi_f = phi as f64;
        Some(self.first[band].map(|m| (m as f64) / phi_f))
    }

    /// Exact integer-anchored second moment `A_2 = Σ Φ_b |x - centroid|^2` of octave band `band`,
    /// in `pos_units^2 * power_units`, computed about the integer nearest the centroid so compact
    /// nodes far from their corner suffer zero catastrophic cancellation.
    ///
    /// # Panics
    /// Panics if `band >= EAR_BANDS`.
    #[must_use]
    pub fn spread(&self, band: usize) -> f64 {
        let phi = self.flux[band];
        if phi == 0 {
            return 0.0;
        }
        let Ok(phi_i) = i128::try_from(phi) else {
            return f64::NAN;
        };
        let near: [i128; 3] = self.first[band].map(|m| (m + phi_i / 2) / phi_i);
        let mut plus = self.second[band];
        let mut minus = U256::ZERO;
        let mut rem = 0.0f64;
        for a in 0..3 {
            let n = near[a].unsigned_abs();
            let m = self.first[band][a].unsigned_abs();
            plus = match plus.checked_add(U256::widening_mul(phi, n * n)) {
                Some(p) => p,
                None => return f64::NAN,
            };
            minus = match minus.checked_add(U256::widening_mul(m, 2 * n)) {
                Some(p) => p,
                None => return f64::NAN,
            };
            let Some(d) = near[a].checked_mul(phi_i).and_then(|v| self.first[band][a].checked_sub(v)) else {
                return f64::NAN;
            };
            rem += (d as f64) * (d as f64);
        }
        let Some(i_exact) = plus.checked_sub(minus) else {
            return f64::NAN;
        };
        (i_exact.to_f64() - rem / (phi as f64)).max(0.0)
    }

    /// Upper bound on the distance in `pos_units` from `point` (about the node's corner) to any
    /// source in `band`. Returns `0.0` if the band has no sources.
    ///
    /// # Panics
    /// Panics if `band >= EAR_BANDS`.
    #[must_use]
    pub fn reach_about(&self, band: usize, point: [f64; 3]) -> f64 {
        let Some(b) = self.band_bounds[band] else {
            return 0.0;
        };
        let mut sum = 0.0;
        for a in 0..3 {
            let far = (point[a] - (b.lo[a] as f64)).abs().max(((b.hi[a] as f64) - point[a]).abs());
            sum += far * far;
        }
        sum.sqrt()
    }
}

/// Maps a world-space position `pos` onto `grid`'s sub-voxel integer lattice `abs_pos_units`.
fn world_to_pos_units(grid: &WorldGrid, pos: Vec3) -> Result<[i64; 3], SourceTreeError> {
    if !grid.pitch.is_finite()
        || grid.pitch <= 0.0
        || !grid.origin.x.is_finite()
        || !grid.origin.y.is_finite()
        || !grid.origin.z.is_finite()
    {
        return Err(SourceTreeError::InvalidGrid);
    }
    let arr = pos.to_array();
    let orig = grid.origin.to_array();
    if arr.iter().any(|x| !x.is_finite()) {
        return Err(SourceTreeError::PositionOutOfRange { pos: arr });
    }
    let max_coord_units = (MAX_SOURCE_TREE_KEY as f64) * (CHUNK_POS_UNITS as f64);
    let scale = (CELL_POS_UNITS as f64) / grid.pitch;
    let mut out = [0i64; 3];
    for a in 0..3 {
        let scaled = (arr[a] - orig[a]) * scale;
        if !scaled.is_finite() || scaled.abs() > max_coord_units {
            return Err(SourceTreeError::PositionOutOfRange { pos: arr });
        }
        out[a] = portable_rint_i64(scaled);
    }
    Ok(out)
}

/// Chunk key holding sub-voxel coordinate `abs_pos_units`.
#[must_use]
pub const fn chunk_of_pos_units(abs_pos_units: [i64; 3]) -> ChunkKey {
    ChunkKey::new(
        abs_pos_units[0].div_euclid(CHUNK_POS_UNITS),
        abs_pos_units[1].div_euclid(CHUNK_POS_UNITS),
        abs_pos_units[2].div_euclid(CHUNK_POS_UNITS),
    )
}

/// Corner of node `(level, key)` in `pos_units` from `grid.origin`.
#[must_use]
pub const fn corner_pos_units(level: u8, key: ChunkKey) -> [i64; 3] {
    let side = CHUNK_POS_UNITS << level;
    [key.x * side, key.y * side, key.z * side]
}

/// World-snapped octree of acoustic sources (`TASK-S31-08`, `SA-12`).
///
/// Level `0` holds sparse chunk summaries (`32^3` finest cells each) and sorted [`SourceLeaf`]s;
/// coarser levels `1 ..= top` aggregate children bottom-up with exact integer shifts and sums.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceTree {
    grid: WorldGrid,
    levels: Vec<BTreeMap<ChunkKey, SourceSummary>>,
    leaves: BTreeMap<ChunkKey, Vec<SourceLeaf>>,
}

impl SourceTree {
    /// Builds a [`SourceTree`] over `sources` on `grid` up to level `top`, on `threads` worker
    /// threads (`>= 1`). The resulting bytes do not depend on input slice order or thread count.
    ///
    /// # Errors
    /// Returns [`SourceTreeError`] if `sources` or active chunks/nodes exceed `S2.md` §3.1 `A33`
    /// caps, if `top > MAX_SOURCE_TREE_LEVEL`, if `grid` is invalid, or if any source's position or
    /// power is out of domain.
    pub fn build(
        sources: &[SourceEntry],
        grid: WorldGrid,
        top: u8,
        threads: usize,
    ) -> Result<Self, SourceTreeError> {
        if !grid.pitch.is_finite()
            || grid.pitch <= 0.0
            || !grid.origin.x.is_finite()
            || !grid.origin.y.is_finite()
            || !grid.origin.z.is_finite()
        {
            return Err(SourceTreeError::InvalidGrid);
        }
        if top > MAX_SOURCE_TREE_LEVEL {
            return Err(SourceTreeError::LevelOutOfRange { level: top, max: MAX_SOURCE_TREE_LEVEL });
        }
        if sources.len() > MAX_SOURCE_TREE_SOURCES {
            return Err(SourceTreeError::TooManySources {
                count: sources.len(),
                max: MAX_SOURCE_TREE_SOURCES,
            });
        }

        let mut grouped: BTreeMap<ChunkKey, Vec<SourceLeaf>> = BTreeMap::new();
        for src in sources {
            let abs_pos_units = world_to_pos_units(&grid, src.position)?;
            let band_flux = power_to_fixed_flux(src.band_power_watts)?;
            if band_flux == [0; EAR_BANDS] {
                continue;
            }
            let key = chunk_of_pos_units(abs_pos_units);
            grouped.entry(key).or_default().push(SourceLeaf { id: src.id, abs_pos_units, band_flux });
        }

        if grouped.len() > MAX_SOURCE_TREE_CHUNKS {
            return Err(SourceTreeError::TooManyChunks { count: grouped.len(), max: MAX_SOURCE_TREE_CHUNKS });
        }

        let mut chunk_keys: Vec<ChunkKey> = grouped.keys().copied().collect();
        chunk_keys.sort_unstable();
        for list in grouped.values_mut() {
            list.sort_unstable_by_key(|l| (l.abs_pos_units, l.id));
        }

        let chunk_slices: Vec<(ChunkKey, &[SourceLeaf])> =
            chunk_keys.iter().map(|&k| (k, grouped[&k].as_slice())).collect();
        let level0_vec = summarise_chunks_parallel(&chunk_slices, threads)?;

        let mut level0 = BTreeMap::new();
        for (k, summary) in level0_vec {
            if !summary.is_empty() {
                level0.insert(k, summary);
            }
        }

        let mut tree = Self { grid, levels: vec![level0], leaves: grouped };
        tree.rebuild_ancestors(top)?;
        Ok(tree)
    }

    /// Incrementally updates `self` for `edited_chunks` and `replacement_sources` (all active
    /// sources currently lying inside `edited_chunks` or any chunk touched by `replacement_sources`),
    /// recomputing only dirty chunks and their ancestors. Produces the exact same bytes as a fresh
    /// [`Self::build`] on the edited world.
    ///
    /// # Errors
    /// As [`Self::build`].
    pub fn update(
        &self,
        edited_chunks: &[ChunkKey],
        replacement_sources: &[SourceEntry],
        threads: usize,
    ) -> Result<Self, SourceTreeError> {
        if replacement_sources.len() > MAX_SOURCE_TREE_SOURCES {
            return Err(SourceTreeError::TooManySources {
                count: replacement_sources.len(),
                max: MAX_SOURCE_TREE_SOURCES,
            });
        }
        let top = u8::try_from(self.levels.len().saturating_sub(1)).unwrap_or(MAX_SOURCE_TREE_LEVEL);
        let mut dirty: BTreeMap<ChunkKey, Vec<SourceLeaf>> = BTreeMap::new();
        for &k in edited_chunks {
            dirty.entry(k).or_default();
        }
        for src in replacement_sources {
            let abs_pos_units = world_to_pos_units(&self.grid, src.position)?;
            let band_flux = power_to_fixed_flux(src.band_power_watts)?;
            if band_flux == [0; EAR_BANDS] {
                continue;
            }
            let key = chunk_of_pos_units(abs_pos_units);
            dirty.entry(key).or_default().push(SourceLeaf { id: src.id, abs_pos_units, band_flux });
        }

        let mut next = self.clone();
        for (key, mut list) in dirty {
            if list.is_empty() {
                next.leaves.remove(&key);
                next.levels[0].remove(&key);
            } else {
                list.sort_unstable_by_key(|l| (l.abs_pos_units, l.id));
                next.leaves.insert(key, list);
            }
        }
        if next.leaves.len() > MAX_SOURCE_TREE_CHUNKS {
            return Err(SourceTreeError::TooManyChunks {
                count: next.leaves.len(),
                max: MAX_SOURCE_TREE_CHUNKS,
            });
        }

        let mut dirty_keys: Vec<ChunkKey> = edited_chunks.to_vec();
        for src in replacement_sources {
            let abs_pos_units = world_to_pos_units(&self.grid, src.position)?;
            dirty_keys.push(chunk_of_pos_units(abs_pos_units));
        }
        dirty_keys.sort_unstable();
        dirty_keys.dedup();

        let dirty_slices: Vec<(ChunkKey, &[SourceLeaf])> =
            dirty_keys.iter().filter_map(|&k| next.leaves.get(&k).map(|v| (k, v.as_slice()))).collect();
        let rebuilt = summarise_chunks_parallel(&dirty_slices, threads)?;
        for (k, summary) in rebuilt {
            if summary.is_empty() {
                next.levels[0].remove(&k);
            } else {
                next.levels[0].insert(k, summary);
            }
        }
        next.rebuild_ancestors(top)?;
        Ok(next)
    }

    fn rebuild_ancestors(&mut self, top: u8) -> Result<(), SourceTreeError> {
        self.levels.truncate(1);
        let mut total_nodes = self.levels[0].len();
        for level in 1..=top {
            let mut parents: Vec<ChunkKey> =
                self.levels[usize::from(level) - 1].keys().map(|k| k.parent()).collect();
            parents.sort_unstable();
            parents.dedup();
            let mut map = BTreeMap::new();
            for parent in parents {
                let node = SourceNodeKey { level, key: parent };
                if let Some(sum) = self.sum_children(node)? {
                    total_nodes += 1;
                    if total_nodes > MAX_SOURCE_TREE_NODES {
                        return Err(SourceTreeError::TooManyNodes {
                            count: total_nodes,
                            max: MAX_SOURCE_TREE_NODES,
                        });
                    }
                    map.insert(parent, sum);
                }
            }
            self.levels.push(map);
        }
        Ok(())
    }

    fn sum_children(&self, node: SourceNodeKey) -> Result<Option<SourceSummary>, SourceTreeError> {
        let below = &self.levels[usize::from(node.level) - 1];
        let mut sum: Option<SourceSummary> = None;
        for octant in 0..8u8 {
            let child = node.child(octant);
            let Some(part) = below.get(&child.key) else {
                continue;
            };
            let shift_step = CHUNK_POS_UNITS << (node.level - 1);
            let t = [0, 1, 2].map(|a| i64::from((octant >> a) & 1) * shift_step);
            let moved = part.shifted(t)?;
            sum = Some(match sum {
                Some(acc) => acc.checked_add(&moved)?,
                None => moved,
            });
        }
        Ok(sum)
    }

    /// World grid defining the octree lattice.
    #[must_use]
    pub const fn grid(&self) -> WorldGrid {
        self.grid
    }

    /// Number of levels in the tree (`top + 1`).
    #[must_use]
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Total non-empty nodes across all levels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.iter().map(BTreeMap::len).sum()
    }

    /// Whether the tree holds no sources.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Summary of `node` about its corner, if non-empty.
    #[must_use]
    pub fn get(&self, node: SourceNodeKey) -> Option<&SourceSummary> {
        self.levels.get(usize::from(node.level))?.get(&node.key)
    }

    /// Iterator over all non-empty nodes at `level` in deterministic `ChunkKey` order.
    pub fn level(&self, level: usize) -> impl Iterator<Item = (SourceNodeKey, &SourceSummary)> {
        let l = u8::try_from(level).unwrap_or(u8::MAX);
        self.levels
            .get(level)
            .into_iter()
            .flat_map(move |m| m.iter().map(move |(&key, s)| (SourceNodeKey { level: l, key }, s)))
    }

    /// Leaf sources in chunk `key` in canonical order.
    #[must_use]
    pub fn leaves_in(&self, key: ChunkKey) -> &[SourceLeaf] {
        self.leaves.get(&key).map_or(&[], Vec::as_slice)
    }

    /// Total number of leaf sources in the tree.
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        self.leaves.values().map(Vec::len).sum()
    }

    /// Total fixed-point power across all nodes at `level` per octave band (`u128`), which equals
    /// the integer leaf sum at every level (`SA-12`).
    ///
    /// # Errors
    /// Returns [`SourceTreeError::FluxOverflow`] if summing overflows `u128`.
    pub fn level_flux(&self, level: usize) -> Result<[u128; EAR_BANDS], SourceTreeError> {
        let mut total = [0u128; EAR_BANDS];
        for (_, s) in self.level(level) {
            for b in 0..EAR_BANDS {
                total[b] = total[b].checked_add(s.flux[b]).ok_or(SourceTreeError::FluxOverflow)?;
            }
        }
        Ok(total)
    }

    /// Total fixed-point power across all leaf sources in the tree (`u128`).
    ///
    /// # Errors
    /// Returns [`SourceTreeError::FluxOverflow`] if summing overflows `u128`.
    pub fn leaf_flux_sum(&self) -> Result<[u128; EAR_BANDS], SourceTreeError> {
        let mut total = [0u128; EAR_BANDS];
        for list in self.leaves.values() {
            for leaf in list {
                for b in 0..EAR_BANDS {
                    total[b] = total[b]
                        .checked_add(u128::from(leaf.band_flux[b]))
                        .ok_or(SourceTreeError::FluxOverflow)?;
                }
            }
        }
        Ok(total)
    }

    /// World-space corner of `node`, metres.
    #[must_use]
    pub fn corner_m(&self, node: SourceNodeKey) -> Vec3 {
        let c = corner_pos_units(node.level, node.key);
        let step = self.grid.pitch / (CELL_POS_UNITS as f64);
        Vec3::new(
            self.grid.origin.x + (c[0] as f64) * step,
            self.grid.origin.y + (c[1] as f64) * step,
            self.grid.origin.z + (c[2] as f64) * step,
        )
    }

    /// Side length of `node`, metres.
    #[must_use]
    pub fn node_side_m(&self, level: u8) -> f64 {
        ((CHUNK_SIDE as i64) << level) as f64 * self.grid.pitch
    }

    /// Geometric box centre of `node` in world metres (used by the geometric-centre control arm).
    #[must_use]
    pub fn geometric_centre_m(&self, node: SourceNodeKey) -> Vec3 {
        let corner = self.corner_m(node);
        let half = 0.5 * self.node_side_m(node.level);
        corner + Vec3::new(half, half, half)
    }

    /// World-space position of `leaf`, metres.
    #[must_use]
    pub fn leaf_position_m(&self, leaf: &SourceLeaf) -> Vec3 {
        let step = self.grid.pitch / (CELL_POS_UNITS as f64);
        Vec3::new(
            self.grid.origin.x + (leaf.abs_pos_units[0] as f64) * step,
            self.grid.origin.y + (leaf.abs_pos_units[1] as f64) * step,
            self.grid.origin.z + (leaf.abs_pos_units[2] as f64) * step,
        )
    }

    /// Approximate memory footprint in bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.len() * (SourceSummary::BYTES + size_of::<ChunkKey>())
            + self.leaf_count() * size_of::<SourceLeaf>()
            + size_of::<Self>()
    }

    /// Evaluates the unshadowed received intensity (`W/m^2`) of a single `node` in `band` at
    /// `listener_pos`, placed either at its power-weighted centroid (`geometric_centre = false`) or
    /// at the node box's geometric centre (`geometric_centre = true`, for the `O(s/d)` control).
    #[must_use]
    pub fn evaluate_node_band(
        &self,
        node: SourceNodeKey,
        band: usize,
        listener_pos: Vec3,
        air: Option<&AirMedium>,
        geometric_centre: bool,
        min_distance_m: f64,
    ) -> Option<f64> {
        let summary = self.get(node)?;
        let phi = summary.flux[band];
        if phi == 0 {
            return None;
        }
        let pos = if geometric_centre {
            self.geometric_centre_m(node)
        } else {
            let cen = summary.centroid(band)?;
            let c_units = corner_pos_units(node.level, node.key);
            let step = self.grid.pitch / (CELL_POS_UNITS as f64);
            Vec3::new(
                self.grid.origin.x + ((c_units[0] as f64) + cen[0]) * step,
                self.grid.origin.y + ((c_units[1] as f64) + cen[1]) * step,
                self.grid.origin.z + ((c_units[2] as f64) + cen[2]) * step,
            )
        };
        let power_w = (phi as f64) / (POWER_ONE as f64);
        let d = (listener_pos - pos).length();
        Some(unshadowed_intensity(power_w, d, band, air, min_distance_m))
    }

    /// Evaluates the exact unshadowed all-leaf sum (`W/m^2` and `dB SPL` per band) at
    /// `listener_pos` in deterministic leaf order (`SA-12` reference oracle).
    #[must_use]
    pub fn evaluate_all_leaves(
        &self,
        listener_pos: Vec3,
        air: Option<&AirMedium>,
        min_distance_m: f64,
        sound_speed_m_s: f64,
        snap_listener_to_cell: bool,
    ) -> [BandCutResult; EAR_BANDS] {
        let p = self.effective_listener_pos(listener_pos, snap_listener_to_cell);
        let mut sums = [0.0f64; EAR_BANDS];
        let mut counts = [0usize; EAR_BANDS];
        for list in self.leaves.values() {
            for leaf in list {
                let pos = self.leaf_position_m(leaf);
                let d = (p - pos).length();
                for b in 0..EAR_BANDS {
                    if leaf.band_flux[b] == 0 {
                        continue;
                    }
                    let power_w = (leaf.band_flux[b] as f64) / (POWER_ONE as f64);
                    sums[b] += unshadowed_intensity(power_w, d, b, air, min_distance_m);
                    counts[b] += 1;
                }
            }
        }
        std::array::from_fn(|b| BandCutResult {
            total_intensity: sums[b],
            total_level_db_spl: intensity_to_db_spl(sums[b], sound_speed_m_s),
            effective_epsilon: 0.0,
            over_cap: false,
            nodes_used: 0,
            leaves_used: counts[b],
            items: Vec::new(),
        })
    }

    /// Evaluates the world-snapped, history-free octree cut at `listener_pos` (`SA-12`).
    ///
    /// # Errors
    /// Returns [`SourceTreeError::InvalidCutConfig`] if `config.validate()` fails.
    pub fn evaluate_cut(
        &self,
        listener_pos: Vec3,
        config: &SourceCutConfig,
        air: Option<&AirMedium>,
        sound_speed_m_s: f64,
    ) -> Result<SourceCutResult, SourceTreeError> {
        config.validate()?;
        let p = self.effective_listener_pos(listener_pos, config.snap_listener_to_cell);
        let top = self.levels.len().saturating_sub(1);
        let sin_half_angle = sin_half_deg(config.max_angular_deg);

        let mut bands: [BandCutResult; EAR_BANDS] = std::array::from_fn(|_| BandCutResult::empty());
        for (band, slot) in bands.iter_mut().enumerate() {
            let mut roots: Vec<SourceNodeKey> =
                self.level(top).filter(|(_, s)| s.flux[band] > 0).map(|(n, _)| n).collect();
            roots.sort_unstable();

            let mut eps = config.epsilon;
            let mut over_cap = false;
            for _ in 0..64 {
                let mut probe = CutEvalCtx {
                    p,
                    band,
                    epsilon: eps,
                    sin_half_angle,
                    min_distance_m: config.min_distance_m,
                    rule: config.rule,
                    air,
                    count_only: true,
                    total_intensity: 0.0,
                    nodes_used: 0,
                    leaves_used: 0,
                    items: Vec::new(),
                };
                for &root in &roots {
                    self.eval_node(root, &mut probe);
                }
                if probe.nodes_used + probe.leaves_used <= config.max_nodes {
                    over_cap = false;
                    break;
                }
                over_cap = true;
                eps *= 2.0;
            }

            let mut ctx = CutEvalCtx {
                p,
                band,
                epsilon: eps,
                sin_half_angle,
                min_distance_m: config.min_distance_m,
                rule: config.rule,
                air,
                count_only: false,
                total_intensity: 0.0,
                nodes_used: 0,
                leaves_used: 0,
                items: Vec::new(),
            };
            for &root in &roots {
                self.eval_node(root, &mut ctx);
            }
            *slot = BandCutResult {
                total_intensity: ctx.total_intensity,
                total_level_db_spl: intensity_to_db_spl(ctx.total_intensity, sound_speed_m_s),
                effective_epsilon: eps,
                over_cap,
                nodes_used: ctx.nodes_used,
                leaves_used: ctx.leaves_used,
                items: ctx.items,
            };
        }

        Ok(SourceCutResult { listener_pos: p, bands })
    }

    fn effective_listener_pos(&self, listener_pos: Vec3, snap: bool) -> Vec3 {
        if !snap {
            return listener_pos;
        }
        let pitch = self.grid.pitch;
        let orig = self.grid.origin.to_array();
        let arr = listener_pos.to_array();
        let snapped = [0, 1, 2].map(|a| {
            let cell = portable_floor_i64((arr[a] - orig[a]) / pitch);
            orig[a] + (cell as f64 + 0.5) * pitch
        });
        Vec3::new(snapped[0], snapped[1], snapped[2])
    }

    fn eval_node(&self, node: SourceNodeKey, ctx: &mut CutEvalCtx<'_>) {
        let Some(summary) = self.get(node) else {
            return;
        };
        let phi = summary.flux[ctx.band];
        if phi == 0 {
            return;
        }
        if summary.source_count <= 1 && node.level == 0 {
            self.eval_chunk_leaves(node.key, ctx);
            return;
        }

        let step = self.grid.pitch / (CELL_POS_UNITS as f64);
        let c_units = corner_pos_units(node.level, node.key);
        let Some(cen_units) = summary.centroid(ctx.band) else {
            return;
        };
        let centroid_m = Vec3::new(
            self.grid.origin.x + ((c_units[0] as f64) + cen_units[0]) * step,
            self.grid.origin.y + ((c_units[1] as f64) + cen_units[1]) * step,
            self.grid.origin.z + ((c_units[2] as f64) + cen_units[2]) * step,
        );
        let eval_pos = match ctx.rule {
            SourceCutRule::GeometricCentreControl => self.geometric_centre_m(node),
            SourceCutRule::RigorousGate | SourceCutRule::FitControl => centroid_m,
        };
        let d = (ctx.p - eval_pos).length();
        let d_cen = (ctx.p - centroid_m).length();
        let reach_m = summary.reach_about(ctx.band, cen_units) * step;
        let spread_m2_units = summary.spread(ctx.band) * step * step;
        let side_m = self.node_side_m(node.level);

        let usable = if summary.source_count <= 1 {
            true
        } else {
            match ctx.rule {
                SourceCutRule::RigorousGate => rigorous_audio_gate_passes(
                    spread_m2_units,
                    phi as f64,
                    d_cen,
                    reach_m,
                    ctx.epsilon,
                    ctx.sin_half_angle,
                    ctx.min_distance_m,
                    ctx.band,
                    ctx.air,
                ),
                SourceCutRule::FitControl => {
                    d > reach_m
                        && d - reach_m >= ctx.min_distance_m
                        && fit_audio_gate_passes(side_m, d, ctx.epsilon)
                }
                SourceCutRule::GeometricCentreControl => {
                    d_cen > reach_m
                        && d_cen - reach_m >= ctx.min_distance_m
                        && reach_m <= d_cen * ctx.sin_half_angle
                        && rigorous_audio_gate_passes(
                            spread_m2_units,
                            phi as f64,
                            d_cen,
                            reach_m,
                            ctx.epsilon,
                            ctx.sin_half_angle,
                            ctx.min_distance_m,
                            ctx.band,
                            ctx.air,
                        )
                }
            }
        };

        if usable {
            ctx.nodes_used += 1;
            if ctx.count_only {
                return;
            }
            let power_w = (phi as f64) / (POWER_ONE as f64);
            let intensity = unshadowed_intensity(power_w, d, ctx.band, ctx.air, ctx.min_distance_m);
            ctx.total_intensity += intensity;
            ctx.items.push(SourceCutItem {
                node: Some(node),
                leaf_id: None,
                position: eval_pos,
                distance_m: d,
                power_watts: power_w,
                received_intensity: intensity,
                source_count: summary.source_count,
            });
            return;
        }

        if node.level > 0 {
            for octant in 0..8u8 {
                self.eval_node(node.child(octant), ctx);
            }
        } else {
            self.eval_chunk_leaves(node.key, ctx);
        }
    }

    fn eval_chunk_leaves(&self, chunk: ChunkKey, ctx: &mut CutEvalCtx<'_>) {
        for leaf in self.leaves_in(chunk) {
            let flux = leaf.band_flux[ctx.band];
            if flux == 0 {
                continue;
            }
            ctx.leaves_used += 1;
            if ctx.count_only {
                continue;
            }
            let pos = self.leaf_position_m(leaf);
            let d = (ctx.p - pos).length();
            let power_w = (flux as f64) / (POWER_ONE as f64);
            let intensity = unshadowed_intensity(power_w, d, ctx.band, ctx.air, ctx.min_distance_m);
            ctx.total_intensity += intensity;
            ctx.items.push(SourceCutItem {
                node: None,
                leaf_id: Some(leaf.id),
                position: pos,
                distance_m: d,
                power_watts: power_w,
                received_intensity: intensity,
                source_count: 1,
            });
        }
    }
}

struct CutEvalCtx<'a> {
    p: Vec3,
    band: usize,
    epsilon: f64,
    sin_half_angle: f64,
    min_distance_m: f64,
    rule: SourceCutRule,
    air: Option<&'a AirMedium>,
    count_only: bool,
    total_intensity: f64,
    nodes_used: usize,
    leaves_used: usize,
    items: Vec<SourceCutItem>,
}

/// Evaluates `chunk_slices` in parallel across `threads` worker threads, returning results in the
/// input slice order (identical bits on any thread count).
fn summarise_chunks_parallel(
    chunk_slices: &[(ChunkKey, &[SourceLeaf])],
    threads: usize,
) -> Result<Vec<(ChunkKey, SourceSummary)>, SourceTreeError> {
    if chunk_slices.is_empty() {
        return Ok(Vec::new());
    }
    let summarise_one = |key: ChunkKey, leaves: &[SourceLeaf]| -> Result<SourceSummary, SourceTreeError> {
        let corner = corner_pos_units(0, key);
        let mut sum = SourceSummary::empty();
        for leaf in leaves {
            let rel = [0, 1, 2].map(|a| leaf.abs_pos_units[a] - corner[a]);
            let part = SourceSummary::of_source(rel, leaf.band_flux)?;
            sum = sum.checked_add(&part)?;
        }
        Ok(sum)
    };

    let workers = threads.clamp(1, chunk_slices.len());
    if workers == 1 {
        let mut out = Vec::with_capacity(chunk_slices.len());
        for &(key, leaves) in chunk_slices {
            out.push((key, summarise_one(key, leaves)?));
        }
        return Ok(out);
    }

    type ChunkSummaryJob = (usize, ChunkKey, Result<SourceSummary, SourceTreeError>);
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<ChunkSummaryJob>> = Mutex::new(Vec::with_capacity(chunk_slices.len()));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= chunk_slices.len() {
                        break;
                    }
                    let (key, leaves) = chunk_slices[idx];
                    mine.push((idx, key, summarise_one(key, leaves)));
                }
                results.lock().unwrap_or_else(PoisonError::into_inner).extend(mine);
            });
        }
    });
    let mut collected = results.into_inner().unwrap_or_else(PoisonError::into_inner);
    collected.sort_unstable_by_key(|(idx, _, _)| *idx);
    let mut out = Vec::with_capacity(collected.len());
    for (_, key, res) in collected {
        out.push((key, res?));
    }
    Ok(out)
}

/// Gate rule selecting how a node of [`SourceTree`] may stand for its children.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SourceCutRule {
    /// Production rigorous second-order error gate + `10°` angular subtense gate + air-absorption
    /// variation bound (`SA-12`).
    #[default]
    RigorousGate,
    /// Control arm: typical-error fit `0.1 (s/d)^2 <= epsilon` (fails the two-corner case).
    FitControl,
    /// Control arm: places merged node power at its box geometric centre instead of the
    /// power-weighted centroid (`O(s/d)` error instead of `O((s/d)^2)`).
    GeometricCentreControl,
}

/// Configuration for [`SourceTree::evaluate_cut`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceCutConfig {
    /// Maximum allowed relative unshadowed intensity error (`0.05` default = `5 %`).
    pub epsilon: f64,
    /// Maximum angular diameter subtended by a merged node, degrees (`10.0°` default).
    pub max_angular_deg: f64,
    /// Maximum cut items (nodes + leaves) per band before `epsilon` is raised (`256` default,
    /// `<= MAX_CUT_NODES`).
    pub max_nodes: usize,
    /// Near-field clamp distance, metres (`MIN_DISTANCE_M = 0.25 m` default).
    pub min_distance_m: f64,
    /// Cut gate / centroid selection rule (`RigorousGate` default).
    pub rule: SourceCutRule,
    /// Whether to snap listener position to the world grid cell centre (world-snapped, no history).
    pub snap_listener_to_cell: bool,
}

impl Default for SourceCutConfig {
    fn default() -> Self {
        Self {
            epsilon: DEFAULT_CUT_EPSILON,
            max_angular_deg: DEFAULT_CUT_MAX_ANGULAR_DEG,
            max_nodes: DEFAULT_CUT_MAX_NODES,
            min_distance_m: MIN_DISTANCE_M,
            rule: SourceCutRule::RigorousGate,
            snap_listener_to_cell: false,
        }
    }
}

impl SourceCutConfig {
    /// Validates parameters against `docs/slices/S2.md` §3.1 (`A33`) caps before allocation.
    ///
    /// # Errors
    /// Returns [`SourceTreeError::InvalidCutConfig`] when any parameter is outside its domain.
    pub fn validate(&self) -> Result<(), SourceTreeError> {
        if !(self.epsilon.is_finite() && self.epsilon > 0.0 && self.epsilon <= 10.0) {
            return Err(SourceTreeError::InvalidCutConfig { field: "epsilon", value: self.epsilon });
        }
        if !(self.max_angular_deg.is_finite() && self.max_angular_deg > 0.0 && self.max_angular_deg <= 180.0)
        {
            return Err(SourceTreeError::InvalidCutConfig {
                field: "max_angular_deg",
                value: self.max_angular_deg,
            });
        }
        if self.max_nodes == 0 || self.max_nodes > MAX_CUT_NODES {
            return Err(SourceTreeError::InvalidCutConfig {
                field: "max_nodes",
                value: self.max_nodes as f64,
            });
        }
        if !(self.min_distance_m.is_finite() && self.min_distance_m > 0.0 && self.min_distance_m <= 100.0) {
            return Err(SourceTreeError::InvalidCutConfig {
                field: "min_distance_m",
                value: self.min_distance_m,
            });
        }
        Ok(())
    }
}

/// One node or leaf source emitted by [`SourceTree::evaluate_cut`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceCutItem {
    /// Octree node if merged, `None` if an individual leaf.
    pub node: Option<SourceNodeKey>,
    /// Source identifier if an individual leaf, `None` if a merged node.
    pub leaf_id: Option<SourceId>,
    /// Evaluation position (power-weighted centroid or leaf position) in world metres.
    pub position: Vec3,
    /// Distance from listener to `position`, metres.
    pub distance_m: f64,
    /// Effective isotropic-equivalent power in this band, watts.
    pub power_watts: f64,
    /// Unshadowed received acoustic intensity at the listener in this band, `W/m^2`.
    pub received_intensity: f64,
    /// Number of underlying leaf sources aggregated into this item.
    pub source_count: u32,
}

/// Per-band cut evaluation summary returned inside [`SourceCutResult`].
#[derive(Clone, Debug, PartialEq)]
pub struct BandCutResult {
    /// Total unshadowed acoustic intensity across all cut items in this band, `W/m^2`.
    pub total_intensity: f64,
    /// Unshadowed sound pressure level, `dB SPL` (re `20 µPa`; `-infinity` when silent).
    pub total_level_db_spl: f64,
    /// Tolerance `epsilon` actually used for this band (raised if `max_nodes` was exceeded).
    pub effective_epsilon: f64,
    /// Whether `roots.len() > max_nodes` kept the cut above `max_nodes`.
    pub over_cap: bool,
    /// Merged internal/chunk nodes used in the cut.
    pub nodes_used: usize,
    /// Unmerged leaf sources evaluated directly in the cut.
    pub leaves_used: usize,
    /// Cut items in deterministic tree order.
    pub items: Vec<SourceCutItem>,
}

impl BandCutResult {
    fn empty() -> Self {
        Self {
            total_intensity: 0.0,
            total_level_db_spl: f64::NEG_INFINITY,
            effective_epsilon: 0.0,
            over_cap: false,
            nodes_used: 0,
            leaves_used: 0,
            items: Vec::new(),
        }
    }
}

/// Complete 8-band cut result returned by [`SourceTree::evaluate_cut`].
#[derive(Clone, Debug, PartialEq)]
pub struct SourceCutResult {
    /// Effective listener position at which the cut was evaluated, metres.
    pub listener_pos: Vec3,
    /// Per-octave-band (`63 Hz … 8 kHz`) cut results.
    pub bands: [BandCutResult; EAR_BANDS],
}

/// Fixed-point integer audibility culling configuration (`docs/research/audio.md` §7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudibilityConfig {
    /// Whether to cull items below `abs_threshold_db_spl[b]` in every band (`true` default).
    pub enable_abs_threshold: bool,
    /// Whether to cull items below the integer masking floor `sum >> masking_shift_bits` in every
    /// band (`true` default).
    pub enable_masking_floor: bool,
    /// Per-octave-band absolute hearing thresholds, `dB SPL` (`63 Hz … 8 kHz`).
    pub abs_threshold_db_spl: [f64; EAR_BANDS],
    /// Integer right-shift applied to `total_received_fixed[b]` to form the masking floor (`20`
    /// default ≈ `-60.21 dB` below the loudest sum).
    pub masking_shift_bits: u32,
}

impl Default for AudibilityConfig {
    fn default() -> Self {
        Self {
            enable_abs_threshold: true,
            enable_masking_floor: true,
            abs_threshold_db_spl: DEFAULT_ABS_THRESHOLD_DB_SPL,
            masking_shift_bits: DEFAULT_MASKING_SHIFT_BITS,
        }
    }
}

impl AudibilityConfig {
    /// Validates threshold finiteness and `masking_shift_bits <= MAX_MASKING_SHIFT_BITS`.
    ///
    /// # Errors
    /// Returns [`SourceTreeError::InvalidCutConfig`] if any parameter is out of domain.
    pub fn validate(&self) -> Result<(), SourceTreeError> {
        if self.masking_shift_bits > MAX_MASKING_SHIFT_BITS {
            return Err(SourceTreeError::InvalidCutConfig {
                field: "masking_shift_bits",
                value: f64::from(self.masking_shift_bits),
            });
        }
        for &db in &self.abs_threshold_db_spl {
            if !db.is_finite() || !(-60.0..=160.0).contains(&db) {
                return Err(SourceTreeError::InvalidCutConfig { field: "abs_threshold_db_spl", value: db });
            }
        }
        Ok(())
    }
}

/// Per-item input for [`cull_audibility`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudibilityItemInput {
    /// Effective isotropic-equivalent power in each octave band, watts.
    pub band_power_watts: [f64; EAR_BANDS],
    /// Distance from listener to source/node, metres.
    pub distance_m: f64,
    /// Lower bound on occlusion/transmission loss per band (`>= 0.0 dB`; `0.0` if unoccluded).
    pub tl_lower_bound_db: [f64; EAR_BANDS],
}

/// Deterministic order-independent output of [`cull_audibility`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudibilityReport {
    /// `true` when the corresponding input item survives culling in at least one octave band.
    pub kept: Vec<bool>,
    /// Associative `u128` fixed-point sum of received intensities across all items per band.
    pub total_received_fixed: [u128; EAR_BANDS],
    /// Integer masking floor `total_received_fixed[b] >> masking_shift_bits` per band.
    pub masking_floor_fixed: [u128; EAR_BANDS],
    /// Fixed-point absolute hearing threshold per band.
    pub abs_threshold_fixed: [u128; EAR_BANDS],
    /// Total items culled (`kept.iter().filter(|&&k| !k).count()`).
    pub culled_count: usize,
}

/// Evaluates fixed-point integer audibility culling across `items` (`docs/research/audio.md` §7).
///
/// The masking floor is computed solely from the associative `u128` integer sum of per-band
/// received intensities, so culling decisions do not depend on input order or thread count.
///
/// # Errors
/// Returns [`SourceTreeError::InvalidCutConfig`] if `config` is invalid.
pub fn cull_audibility(
    items: &[AudibilityItemInput],
    air: &AirMedium,
    enable_air_absorption: bool,
    config: &AudibilityConfig,
) -> Result<AudibilityReport, SourceTreeError> {
    config.validate()?;
    let c = air.sound_speed_m_s();
    let rho_c = AIR_DENSITY_KG_M3 * c;

    let mut abs_threshold_fixed = [0u128; EAR_BANDS];
    for b in 0..EAR_BANDS {
        let p_sq = P_REF_SQ_PA2 * exp(0.1 * LN_10 * config.abs_threshold_db_spl[b]);
        let i_thresh = p_sq / rho_c;
        abs_threshold_fixed[b] = intensity_to_fixed_u128(i_thresh);
    }

    let mut per_item_fixed: Vec<[u128; EAR_BANDS]> = Vec::with_capacity(items.len());
    let mut total_received_fixed = [0u128; EAR_BANDS];

    for item in items {
        let r = if item.distance_m.is_finite() && item.distance_m > MIN_DISTANCE_M {
            item.distance_m
        } else {
            MIN_DISTANCE_M
        };
        let inv_4pi_r2 = 1.0 / (FOUR_PI * r * r);
        let mut row = [0u128; EAR_BANDS];
        for b in 0..EAR_BANDS {
            let p_w = item.band_power_watts[b];
            if !p_w.is_finite() || p_w <= 0.0 {
                continue;
            }
            let air_db = if enable_air_absorption {
                air.alpha_db_per_m(EAR_BAND_CENTRES_HZ[b]).unwrap_or(0.0) * r
            } else {
                0.0
            };
            let tl_db = if item.tl_lower_bound_db[b].is_finite() && item.tl_lower_bound_db[b] > 0.0 {
                item.tl_lower_bound_db[b]
            } else {
                0.0
            };
            let loss_exp = -0.1 * LN_10 * (air_db + tl_db);
            let atten = if loss_exp <= -700.0 { 0.0 } else { exp(loss_exp) };
            let intensity = p_w * inv_4pi_r2 * atten;
            let fixed = intensity_to_fixed_u128(intensity);
            row[b] = fixed;
            total_received_fixed[b] = total_received_fixed[b].saturating_add(fixed);
        }
        per_item_fixed.push(row);
    }

    let masking_floor_fixed = if config.enable_masking_floor {
        std::array::from_fn(|b| total_received_fixed[b] >> config.masking_shift_bits)
    } else {
        [0u128; EAR_BANDS]
    };

    let mut kept = Vec::with_capacity(items.len());
    let mut culled_count = 0usize;
    for row in &per_item_fixed {
        let mut audible = false;
        for b in 0..EAR_BANDS {
            let val = row[b];
            if val == 0 {
                continue;
            }
            let passes_abs = !config.enable_abs_threshold || val >= abs_threshold_fixed[b];
            let passes_mask = !config.enable_masking_floor || val >= masking_floor_fixed[b];
            if passes_abs && passes_mask {
                audible = true;
                break;
            }
        }
        if !audible {
            culled_count += 1;
        }
        kept.push(audible);
    }

    Ok(AudibilityReport {
        kept,
        total_received_fixed,
        masking_floor_fixed,
        abs_threshold_fixed,
        culled_count,
    })
}

/// Rigorous second-order acoustic cut gate (`3 A_2 / (d - e)^4 <= eps_geom * Phi / (d + e)^2`),
/// combined with the `10°` angular subtense gate (`e <= d * sin(theta / 2)`) and exact
/// air-absorption variation bound across `[d - e, d + e]`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn rigorous_audio_gate_passes(
    spread_m2_units: f64,
    flux_units: f64,
    distance_m: f64,
    reach_m: f64,
    epsilon: f64,
    sin_half_angle: f64,
    min_distance_m: f64,
    band: usize,
    air: Option<&AirMedium>,
) -> bool {
    if !distance_m.is_finite()
        || !reach_m.is_finite()
        || !spread_m2_units.is_finite()
        || !flux_units.is_finite()
        || flux_units <= 0.0
        || distance_m <= reach_m
    {
        return false;
    }
    let gap = distance_m - reach_m;
    if gap < min_distance_m || reach_m > distance_m * sin_half_angle {
        return false;
    }
    let eps_geom = match air {
        Some(medium) if reach_m > 0.0 => {
            let alpha_power_np_per_m =
                (medium.alpha_db_per_m(EAR_BAND_CENTRES_HZ[band]).unwrap_or(0.0) * LN_10) * 0.1;
            let exponent = alpha_power_np_per_m * reach_m;
            if exponent > 10.0 {
                return false;
            }
            let air_rel = exp(exponent) - 1.0;
            let g = epsilon / (1.0 + air_rel) - air_rel;
            if g <= 0.0 {
                return false;
            }
            g
        }
        _ => epsilon,
    };
    let sum_dist = distance_m + reach_m;
    let gap2 = gap * gap;
    3.0 * spread_m2_units * sum_dist * sum_dist <= eps_geom * flux_units * gap2 * gap2
}

/// Typical-error fit control rule (`0.1 (s/d)^2 <= epsilon`, `docs/research/emissive-light.md`
/// §4.2, §8 T8): fails when equal sources sit at opposite corners of a node.
#[must_use]
pub fn fit_audio_gate_passes(side_m: f64, distance_m: f64, epsilon: f64) -> bool {
    distance_m > 0.0 && 0.1 * (side_m / distance_m) * (side_m / distance_m) <= epsilon
}

/// Unshadowed intensity (`W/m^2`) at `distance_m` from a monopole source of `power_watts` in
/// `band`, using only `+ - * /` and [`cav_core::portable::exp`].
#[must_use]
pub fn unshadowed_intensity(
    power_watts: f64,
    distance_m: f64,
    band: usize,
    air: Option<&AirMedium>,
    min_distance_m: f64,
) -> f64 {
    if !power_watts.is_finite() || power_watts <= 0.0 {
        return 0.0;
    }
    let r = if distance_m.is_finite() && distance_m > min_distance_m { distance_m } else { min_distance_m };
    let base = power_watts / (FOUR_PI * r * r);
    let Some(medium) = air else {
        return base;
    };
    let db = medium.alpha_db_per_m(EAR_BAND_CENTRES_HZ[band]).unwrap_or(0.0) * r;
    let exponent = -0.1 * LN_10 * db;
    if exponent <= -700.0 { 0.0 } else { base * exp(exponent) }
}

/// Converts acoustic intensity (`W/m^2`) to `dB SPL` (re `20 µPa`) using `portable_log10`.
#[must_use]
pub fn intensity_to_db_spl(intensity: f64, sound_speed_m_s: f64) -> f64 {
    if !intensity.is_finite() || intensity <= 0.0 || !sound_speed_m_s.is_finite() || sound_speed_m_s <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let ratio = (AIR_DENSITY_KG_M3 * sound_speed_m_s * intensity) / P_REF_SQ_PA2;
    if ratio <= 0.0 { f64::NEG_INFINITY } else { 10.0 * portable_log10(ratio) }
}

fn intensity_to_fixed_u128(intensity: f64) -> u128 {
    if !intensity.is_finite() || intensity <= 0.0 {
        return 0;
    }
    let scaled = intensity * INTENSITY_FIXED_SCALE;
    if scaled >= 1.0e38 { u128::MAX } else { (scaled + 0.5) as u128 }
}

fn sin_half_deg(deg: f64) -> f64 {
    let half_turns = (deg * 0.5) / 360.0;
    let (s, _) = sin_cos_turns(half_turns);
    s.abs()
}

/// Failing-control summary (`SA-12a`): merges sources in `f32` power and averages centroids in
/// floating point `(w_a c_a + w_b c_b) / (w_a + w_b)` in slice order (order-dependent!).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloatAveragedSummaryControl {
    /// `f32` summed power per band.
    pub power: [f32; EAR_BANDS],
    /// `f32` weighted-average centroid per band, world metres.
    pub centroid: [[f32; 3]; EAR_BANDS],
}

impl FloatAveragedSummaryControl {
    /// Accumulates `entries` in the given slice order using non-associative `f32` sums and centroid
    /// averaging (`SA-12a` order-dependence control arm).
    #[must_use]
    pub fn from_entries(entries: &[SourceEntry]) -> Self {
        let mut out = Self::default();
        for e in entries {
            let p = e.position.to_array();
            for b in 0..EAR_BANDS {
                let w_new = e.band_power_watts[b] as f32;
                if w_new <= 0.0 {
                    continue;
                }
                let w_old = out.power[b];
                let w_sum = w_old + w_new;
                if w_sum > 0.0 {
                    for a in 0..3 {
                        out.centroid[b][a] = (out.centroid[b][a] * w_old + (p[a] as f32) * w_new) / w_sum;
                    }
                }
                out.power[b] = w_sum;
            }
        }
        out
    }
}
