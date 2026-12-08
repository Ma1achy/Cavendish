//! What a node of the world's octree knows of the light its matter emits: the emitter summary
//! (`docs/research/emissive-light.md` §4.1, TASK-S21-08), the mass summary's twin.
//!
//! A [`EmitterSummary`] describes a set of **emitting faces** (a face of a glowing solid cell with
//! no solid cell in front of it, [`face_centre`]) and of **volume emitters** (a cell that glows in
//! all directions), about a fixed integer corner:
//!
//! - **seven RGB fluxes**: one for each of the six face normals and an isotropic channel
//!   ([`Lobe`]), each channel an unsigned `u128` in fixed point ([`FLUX_ONE`] units are the flux of
//!   one finest-cell face of radiance 1, `π · 1 · pitch²` with the `π` and the pitch left to the
//!   caller; a face of radiance `L` has `L · 2^16` units);
//! - **the integer first and second moments of the flux** of each colour channel about the corner:
//!   `Σ Φ x` (three `i128`) and `Σ Φ |x|²` (a [`U256`]), the positions `x` in **half-voxels**
//!   (a face's centre sits at an integer of the half-voxel grid, a cell's at an odd one on every
//!   axis: [`face_centre`], [`cell_centre`]);
//! - **the reach**: the box of half-voxel positions of the faces ([`Bounds`]), so that every face
//!   lies within [`EmitterSummary::reach_about`] of any point the caller names.
//!
//! **Why integers.** Every field is a sum, and integer addition is associative and commutative: the
//! summary of two sets is the field-by-field sum of their summaries, **bit for bit, in any order
//! and on any number of threads**, and the same bytes on every target. Nothing here rounds. A
//! parent's moments are taken about the parent's corner, so a child's are *shifted* by an integer
//! offset `t` ([`EmitterSummary::shifted`]): `Σ Φ (x + t) = Σ Φ x + t Σ Φ` and
//! `Σ Φ |x + t|² = Σ Φ |x|² + 2 t · Σ Φ x + |t|² Σ Φ`, exactly. The floating-point numbers
//! (a centroid, the second moment about it, a reach) are made once, at the point of use, from the
//! integers ([`EmitterSummary::centroid`], [`EmitterSummary::spread`]).
//!
//! **Why checked.** Every addition and multiplication is checked: a total that would leave the
//! range of its integer type is refused with a named [`EmitterError`], never wrapped. The ranges,
//! worked from the largest radiance a channel may have ([`MAX_CHANNEL_RADIANCE`], `1.5·10⁵`, which
//! covers `radiance ≤ 10⁴` on a pure blue hue), are: a face at most `2^33.2` units; a world of
//! `2^40` faces (the world has about `10⁹`) at most `2^73.2` units of flux, so `u128` has 54 bits
//! to spare; a node at most `2^42` half-voxels across ([`MAX_OFFSET`]), so `Σ Φ x` is at most
//! `2^115.2` (`i128` has 127), `Σ Φ |x|²` at most `2^158.8` and the numerator of the spread at
//! most `2^233` (a [`U256`] has 256). A world within the caps never meets a refusal; a corrupt
//! file or a hand-made summary can, and says so.
//!
//! **What it does not hold.** One position moment per colour channel, not per lobe: the lobes of a
//! colour share a centroid. A bound on the error of a node used as a single source uses this
//! centroid and the spread about it (`docs/research/emissive-light.md` §4.2, TASK-S21-09).
//!
//! Frames and units: positions are integer half-voxels in the caller's cell grid (twice the cell
//! coordinates), x east, y north, z up; fluxes are fixed-point units (above); lengths in a
//! returned `f64` are half-voxels, spreads half-voxels² × units.

use std::fmt;

/// Fixed-point units of flux in one finest-cell face of radiance 1 (`2^16`).
pub const FLUX_ONE: u64 = 1 << FLUX_UNIT_BITS;
/// `log2` of [`FLUX_ONE`].
pub const FLUX_UNIT_BITS: u32 = 16;
/// The largest linear radiance one colour channel of a face may have, relative to the look's
/// reference white. A glow's `radiance` is at most `10⁴` and a hue of luminance 1 has a blue
/// channel at most `1/0.0722 = 13.85` times it, so `1.4·10⁵` suffices; `1.5·10⁵` is the cap.
pub const MAX_CHANNEL_RADIANCE: f64 = 150_000.0;
/// The largest half-voxel offset (a position about a corner, or a shift between corners) the
/// summary accepts: `2^42`, a node a trillion cells across.
pub const MAX_OFFSET: i64 = 1 << 42;
/// The number of flux channels: six face normals and the isotropic one.
pub const LOBES: usize = 7;

/// A flux channel: the direction a face's normal points, or the isotropic channel of a
/// volume emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Lobe {
    /// A face whose normal is +x.
    PosX,
    /// A face whose normal is −x.
    NegX,
    /// +y.
    PosY,
    /// −y.
    NegY,
    /// +z.
    PosZ,
    /// −z.
    NegZ,
    /// A volume emitter, which glows equally in every direction.
    Isotropic,
}

impl Lobe {
    /// All seven, in index order.
    pub const ALL: [Self; LOBES] =
        [Self::PosX, Self::NegX, Self::PosY, Self::NegY, Self::PosZ, Self::NegZ, Self::Isotropic];

    /// The six face lobes, in index order.
    pub const FACES: [Self; 6] = [Self::PosX, Self::NegX, Self::PosY, Self::NegY, Self::PosZ, Self::NegZ];

    /// Its place in a flux array: 0 to 5 for the faces (`2 · axis + (1 if negative)`), 6 for
    /// the isotropic channel.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The face lobe on `axis` (0 x, 1 y, 2 z), pointing the positive way or not.
    ///
    /// # Panics
    /// When `axis` is not 0, 1 or 2.
    #[must_use]
    pub fn face(axis: usize, positive: bool) -> Self {
        assert!(axis < 3, "axis {axis} is not 0, 1 or 2");
        Self::FACES[2 * axis + usize::from(!positive)]
    }

    /// Its outward normal as integers (zero for the isotropic channel).
    #[must_use]
    pub const fn normal(self) -> [i64; 3] {
        match self {
            Self::PosX => [1, 0, 0],
            Self::NegX => [-1, 0, 0],
            Self::PosY => [0, 1, 0],
            Self::NegY => [0, -1, 0],
            Self::PosZ => [0, 0, 1],
            Self::NegZ => [0, 0, -1],
            Self::Isotropic => [0, 0, 0],
        }
    }
}

/// The centre of `lobe`'s face of the cell `cell` (finest-cell coordinates), in half-voxels: the
/// cell's own centre is `2·cell + 1` on each axis and a face is one half-voxel from it. The
/// isotropic lobe has the cell's centre ([`cell_centre`]).
#[must_use]
pub fn face_centre(cell: [i64; 3], lobe: Lobe) -> [i64; 3] {
    let n = lobe.normal();
    [0, 1, 2].map(|a| 2 * cell[a] + 1 + n[a])
}

/// The centre of the cell `cell`, in half-voxels (`2·cell + 1`).
#[must_use]
pub fn cell_centre(cell: [i64; 3]) -> [i64; 3] {
    face_centre(cell, Lobe::Isotropic)
}

/// Why a summary was refused. Each variant names the quantity that would have left its range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmitterError {
    /// A flux total (`u128`) would pass its range: `EmitterFluxOverflow`.
    FluxOverflow,
    /// A first moment `Σ Φ x` (`i128`) would pass its range: `EmitterFirstMomentOverflow`.
    FirstMomentOverflow,
    /// A second moment `Σ Φ |x|²` (256-bit) would pass its range: `EmitterSecondMomentOverflow`.
    SecondMomentOverflow,
    /// A position or a shift is negative or beyond [`MAX_OFFSET`] half-voxels:
    /// `EmitterOffsetOutOfRange`.
    OffsetOutOfRange,
    /// A radiance is not finite, is negative or is above [`MAX_CHANNEL_RADIANCE`]:
    /// `EmitterBadRadiance`.
    BadRadiance,
}

impl fmt::Display for EmitterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FluxOverflow => f.write_str(
                "EmitterFluxOverflow: a flux total is beyond the range of a u128 (2^128 units, \
                 about 5e33 face-radiances); the world holds more light than the summary can count",
            ),
            Self::FirstMomentOverflow => f.write_str(
                "EmitterFirstMomentOverflow: a first moment of flux is beyond the range of an i128",
            ),
            Self::SecondMomentOverflow => f.write_str(
                "EmitterSecondMomentOverflow: a second moment of flux is beyond the range of 256 bits",
            ),
            Self::OffsetOutOfRange => f.write_str(
                "EmitterOffsetOutOfRange: a position or shift is negative or beyond 2^42 half-voxels",
            ),
            Self::BadRadiance => {
                f.write_str("EmitterBadRadiance: a radiance is not finite, is negative or is above 150000")
            }
        }
    }
}

impl std::error::Error for EmitterError {}

/// An unsigned 256-bit integer: the second moment of flux. Only what the summary needs: checked
/// add and subtract, the exact product of two `u128`, order, and a conversion to `f64`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct U256 {
    /// The high 128 bits.
    pub hi: u128,
    /// The low 128 bits.
    pub lo: u128,
}

impl PartialOrd for U256 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for U256 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.hi.cmp(&other.hi).then(self.lo.cmp(&other.lo))
    }
}

impl U256 {
    /// Zero.
    pub const ZERO: Self = Self { hi: 0, lo: 0 };
    /// `2^256 − 1`.
    pub const MAX: Self = Self { hi: u128::MAX, lo: u128::MAX };

    /// `value`.
    #[must_use]
    pub const fn from_u128(value: u128) -> Self {
        Self { hi: 0, lo: value }
    }

    /// The exact product `a · b`.
    #[must_use]
    pub const fn widening_mul(a: u128, b: u128) -> Self {
        const MASK: u128 = u64::MAX as u128;
        let (a0, a1) = (a & MASK, a >> 64);
        let (b0, b1) = (b & MASK, b >> 64);
        // Each partial product is below 2^128; their sum is assembled with carries.
        let p00 = a0 * b0;
        let p01 = a0 * b1;
        let p10 = a1 * b0;
        let p11 = a1 * b1;
        let mid = (p00 >> 64) + (p01 & MASK) + (p10 & MASK);
        let lo = (p00 & MASK) | (mid << 64);
        let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
        Self { hi, lo }
    }

    /// `self + other`, or `None` past `2^256 − 1`.
    #[must_use]
    pub const fn checked_add(self, other: Self) -> Option<Self> {
        let (lo, carry) = self.lo.overflowing_add(other.lo);
        let Some(hi) = self.hi.checked_add(other.hi) else { return None };
        let Some(hi) = hi.checked_add(carry as u128) else { return None };
        Some(Self { hi, lo })
    }

    /// `self − other`, or `None` below zero.
    #[must_use]
    pub const fn checked_sub(self, other: Self) -> Option<Self> {
        let (lo, borrow) = self.lo.overflowing_sub(other.lo);
        let Some(hi) = self.hi.checked_sub(other.hi) else { return None };
        let Some(hi) = hi.checked_sub(borrow as u128) else { return None };
        Some(Self { hi, lo })
    }

    /// The nearest `f64` to within two roundings (it is for reading, never for summing).
    #[must_use]
    pub fn to_f64(self) -> f64 {
        const TWO_128: f64 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0;
        self.hi as f64 * TWO_128 + self.lo as f64
    }
}

/// The box of half-voxel positions of the faces a summary holds, about its corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    /// The least position on each axis.
    pub lo: [i64; 3],
    /// The greatest position on each axis.
    pub hi: [i64; 3],
}

impl Bounds {
    fn union(self, other: Self) -> Self {
        Self {
            lo: [0, 1, 2].map(|a| self.lo[a].min(other.lo[a])),
            hi: [0, 1, 2].map(|a| self.hi[a].max(other.hi[a])),
        }
    }
}

/// The emission of one finest cell's material, in fixed point: the flux of one of its faces for
/// each colour channel (`Surface`), or of the whole cell (`Volume`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Emission {
    /// Whether a face glows (`Surface`) or the whole cell does (`Volume`).
    pub volume: bool,
    /// Fixed-point flux of one face, per colour channel, linear RGB ([`FLUX_ONE`] units are a
    /// face of radiance 1). For a volume emitter, the flux of each of six faces it is worth: its
    /// isotropic flux is six times this, so that a cell that glows from within is exactly as
    /// powerful as one whose six faces all show.
    pub face_flux: [u64; 3],
}

impl Emission {
    /// The emission of linear-RGB radiance `rgb` (relative to the reference white; each channel
    /// finite, `0 ..= MAX_CHANNEL_RADIANCE`). Each channel is rounded to the nearest unit (ties
    /// away from zero): one multiplication by a power of two, which is exact, and a rounding.
    ///
    /// # Errors
    /// [`EmitterError::BadRadiance`] when a channel is NaN, infinite, negative or too large.
    pub fn from_linear_rgb(rgb: [f64; 3], volume: bool) -> Result<Self, EmitterError> {
        let mut face_flux = [0u64; 3];
        for (out, &l) in face_flux.iter_mut().zip(&rgb) {
            if !l.is_finite() || !(0.0..=MAX_CHANNEL_RADIANCE).contains(&l) {
                return Err(EmitterError::BadRadiance);
            }
            *out = (l * FLUX_ONE as f64).round() as u64;
        }
        Ok(Self { volume, face_flux })
    }

    /// Whether it emits nothing.
    #[must_use]
    pub const fn is_dark(&self) -> bool {
        self.face_flux[0] == 0 && self.face_flux[1] == 0 && self.face_flux[2] == 0
    }
}

/// `at` when every coordinate is within `0 ..= MAX_OFFSET` half-voxels, else a refusal.
fn nonneg(at: [i64; 3]) -> Result<[i64; 3], EmitterError> {
    if at.iter().all(|&v| (0..=MAX_OFFSET).contains(&v)) {
        Ok(at)
    } else {
        Err(EmitterError::OffsetOutOfRange)
    }
}

/// A node's emitters: the fluxes, the moments of flux and the box of positions, about the node's
/// corner. See the module's documentation. `Default` and [`Self::empty`] hold nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmitterSummary {
    /// `flux[lobe][colour]`: fixed-point flux of each channel ([`Lobe::index`]; colours R, G, B).
    pub flux: [[u128; 3]; LOBES],
    /// `first[colour][axis] = Σ Φ x`, half-voxel units of flux, summed over every lobe.
    pub first: [[i128; 3]; 3],
    /// `lobe_first[lobe][colour][axis] = Σ Φ x` over the faces of one lobe (TASK-S21-09): the sum of
    /// these over the lobes is `first`. With them each lobe's light is placed at its own centroid
    /// and the cut is bounded by the spread about those ([`Self::lobe_spread`]), which holds when
    /// the lobes of a node sit in different places (a lamp that shows only its +x face beside one
    /// that shows only −x).
    pub lobe_first: [[[i128; 3]; 3]; LOBES],
    /// `second[colour] = Σ Φ |x|²`, half-voxel² units of flux, summed over every lobe.
    pub second: [U256; 3],
    /// The box of positions of everything it holds; `None` when it holds nothing.
    pub bounds: Option<Bounds>,
    /// The same box for the faces that carry flux in each colour channel (TASK-S21-09): the light
    /// of one colour is cut by that colour's own reach, so that a lamp of another colour in the
    /// same node cannot change it (colours add linearly, in the cut as in the sum).
    pub channel_bounds: [Option<Bounds>; 3],
}

impl EmitterSummary {
    /// Nothing.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            flux: [[0; 3]; LOBES],
            first: [[0; 3]; 3],
            lobe_first: [[[0; 3]; 3]; LOBES],
            second: [U256::ZERO; 3],
            bounds: None,
            channel_bounds: [None; 3],
        }
    }

    /// Whether it holds no matter at all (a face of zero flux does not count as light, so a dark
    /// summary has no `bounds` either).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bounds.is_none()
    }

    /// One emitting face (or, for [`Lobe::Isotropic`], one volume cell) at `at` half-voxels about
    /// the corner, of flux `flux` per colour channel (units). A face of zero flux in every colour
    /// is nothing.
    ///
    /// # Errors
    /// [`EmitterError::OffsetOutOfRange`] when `at` is negative or beyond [`MAX_OFFSET`].
    pub fn of_face(lobe: Lobe, at: [i64; 3], flux: [u64; 3]) -> Result<Self, EmitterError> {
        let at = nonneg(at)?;
        if flux == [0; 3] {
            return Ok(Self::empty());
        }
        let mut out = Self::empty();
        let norm2: u128 = at.iter().map(|&v| (v as u128) * (v as u128)).sum();
        for c in 0..3 {
            let phi = u128::from(flux[c]);
            out.flux[lobe.index()][c] = phi;
            for a in 0..3 {
                // phi < 2^64 and at <= 2^42: the product is below 2^106 and fits.
                out.first[c][a] = (phi as i128) * i128::from(at[a]);
                out.lobe_first[lobe.index()][c][a] = out.first[c][a];
            }
            out.second[c] = U256::widening_mul(phi, norm2);
        }
        out.bounds = Some(Bounds { lo: at, hi: at });
        for c in 0..3 {
            if flux[c] > 0 {
                out.channel_bounds[c] = Some(Bounds { lo: at, hi: at });
            }
        }
        Ok(out)
    }

    /// The total flux of colour `c` over all seven lobes.
    ///
    /// # Errors
    /// [`EmitterError::FluxOverflow`] when the lobes together pass `u128`.
    ///
    /// # Panics
    /// When `c` is not 0, 1 or 2.
    pub fn channel_flux(&self, c: usize) -> Result<u128, EmitterError> {
        self.flux
            .iter()
            .try_fold(0u128, |sum, lobe| sum.checked_add(lobe[c]))
            .ok_or(EmitterError::FluxOverflow)
    }

    /// `self + other`: both about the same corner. Exact, associative and commutative.
    ///
    /// # Errors
    /// The first range that would be passed: [`EmitterError::FluxOverflow`],
    /// [`EmitterError::FirstMomentOverflow`] or [`EmitterError::SecondMomentOverflow`].
    pub fn checked_add(&self, other: &Self) -> Result<Self, EmitterError> {
        let mut out = *self;
        for l in 0..LOBES {
            for c in 0..3 {
                out.flux[l][c] =
                    self.flux[l][c].checked_add(other.flux[l][c]).ok_or(EmitterError::FluxOverflow)?;
            }
        }
        for l in 0..LOBES {
            for c in 0..3 {
                for a in 0..3 {
                    out.lobe_first[l][c][a] = self.lobe_first[l][c][a]
                        .checked_add(other.lobe_first[l][c][a])
                        .ok_or(EmitterError::FirstMomentOverflow)?;
                }
            }
        }
        for c in 0..3 {
            out.channel_flux(c)?;
            for a in 0..3 {
                out.first[c][a] = self.first[c][a]
                    .checked_add(other.first[c][a])
                    .ok_or(EmitterError::FirstMomentOverflow)?;
            }
            out.second[c] =
                self.second[c].checked_add(other.second[c]).ok_or(EmitterError::SecondMomentOverflow)?;
        }
        out.bounds = match (self.bounds, other.bounds) {
            (Some(a), Some(b)) => Some(a.union(b)),
            (a, None) => a,
            (None, b) => b,
        };
        for c in 0..3 {
            out.channel_bounds[c] = match (self.channel_bounds[c], other.channel_bounds[c]) {
                (Some(a), Some(b)) => Some(a.union(b)),
                (a, None) => a,
                (None, b) => b,
            };
        }
        Ok(out)
    }

    /// The sum of `parts`, added in the order given (the same bits in any order).
    ///
    /// # Errors
    /// As [`Self::checked_add`].
    pub fn sum<'a>(parts: impl IntoIterator<Item = &'a Self>) -> Result<Self, EmitterError> {
        parts.into_iter().try_fold(Self::empty(), |acc, p| acc.checked_add(p))
    }

    /// This summary about a corner `t` half-voxels **before** the one it is about (so that every
    /// position grows by `t`): how a child's summary becomes part of its parent's. Exact:
    /// `Σ Φ (x + t) = Σ Φ x + t Σ Φ` and `Σ Φ |x + t|² = Σ Φ |x|² + 2 t · Σ Φ x + |t|² Σ Φ`.
    ///
    /// # Errors
    /// [`EmitterError::OffsetOutOfRange`] for a negative `t` or one beyond [`MAX_OFFSET`], and the
    /// overflow of the moments as [`Self::checked_add`].
    pub fn shifted(&self, t: [i64; 3]) -> Result<Self, EmitterError> {
        let t = nonneg(t)?;
        let mut out = *self;
        let t2: u128 = t.iter().map(|&v| (v as u128) * (v as u128)).sum();
        for l in 0..LOBES {
            for c in 0..3 {
                for a in 0..3 {
                    let shift = self.flux[l][c]
                        .checked_mul(u128::from(t[a].unsigned_abs()))
                        .and_then(|p| i128::try_from(p).ok())
                        .ok_or(EmitterError::FirstMomentOverflow)?;
                    out.lobe_first[l][c][a] = self.lobe_first[l][c][a]
                        .checked_add(shift)
                        .ok_or(EmitterError::FirstMomentOverflow)?;
                }
            }
        }
        for c in 0..3 {
            let phi = self.channel_flux(c)?;
            let mut cross = U256::ZERO;
            for a in 0..3 {
                let m = self.first[c][a];
                let shift = phi
                    .checked_mul(u128::from(t[a].unsigned_abs()))
                    .and_then(|p| i128::try_from(p).ok())
                    .ok_or(EmitterError::FirstMomentOverflow)?;
                out.first[c][a] = m.checked_add(shift).ok_or(EmitterError::FirstMomentOverflow)?;
                // 2 t_a M1_a: both factors are nonnegative, so the product is unsigned.
                let m = u128::try_from(m).map_err(|_| EmitterError::OffsetOutOfRange)?;
                cross = cross
                    .checked_add(U256::widening_mul(m, 2 * u128::from(t[a].unsigned_abs())))
                    .ok_or(EmitterError::SecondMomentOverflow)?;
            }
            out.second[c] = self.second[c]
                .checked_add(cross)
                .and_then(|s| s.checked_add(U256::widening_mul(phi, t2)))
                .ok_or(EmitterError::SecondMomentOverflow)?;
        }
        out.bounds = self
            .bounds
            .map(|b| Bounds { lo: [0, 1, 2].map(|a| b.lo[a] + t[a]), hi: [0, 1, 2].map(|a| b.hi[a] + t[a]) });
        for b in out.channel_bounds.iter_mut().flatten() {
            *b = Bounds { lo: [0, 1, 2].map(|a| b.lo[a] + t[a]), hi: [0, 1, 2].map(|a| b.hi[a] + t[a]) };
        }
        Ok(out)
    }

    /// The flux-weighted centroid of colour `c`, half-voxels about the corner; `None` when that
    /// colour has no flux. One division per axis of two integers converted to `f64`.
    ///
    /// # Panics
    /// When `c` is not 0, 1 or 2.
    #[must_use]
    pub fn centroid(&self, c: usize) -> Option<[f64; 3]> {
        let phi = self.channel_flux(c).ok().filter(|&p| p > 0)? as f64;
        Some(self.first[c].map(|m| m as f64 / phi))
    }

    /// `Σ Φ |x − centroid|²` of colour `c`, half-voxel² units: the spread the node's error is
    /// bounded by (`A₂` of the research note). Made exactly in integers about the integer nearest
    /// the centroid on each axis, then corrected by the small remainder, so it does not lose the
    /// spread of a compact node far from its corner to rounding; 0 when the colour has no flux.
    ///
    /// # Panics
    /// When `c` is not 0, 1 or 2.
    #[must_use]
    pub fn spread(&self, c: usize) -> f64 {
        let Some(phi) = self.channel_flux(c).ok().filter(|&p| p > 0) else { return 0.0 };
        let Ok(phi_i) = i128::try_from(phi) else { return f64::NAN };
        // The integer nearest the centroid, per axis: round(M / Φ), M ≥ 0.
        let near: [i128; 3] = self.first[c].map(|m| (m + phi_i / 2) / phi_i);
        // I = Σ Φ |x − n|² = S2 − 2 n · M + |n|² Φ, exactly (all three terms fit 256 bits).
        let mut plus = self.second[c];
        let mut minus = U256::ZERO;
        let mut rem = 0.0f64; // Σ (M_a − n_a Φ)², over Φ, in f64: |M_a − n_a Φ| ≤ Φ/2
        for a in 0..3 {
            let n = near[a].unsigned_abs();
            let m = self.first[c][a].unsigned_abs();
            plus = match plus.checked_add(U256::widening_mul(phi, n * n)) {
                Some(p) => p,
                None => return f64::NAN,
            };
            minus = match minus.checked_add(U256::widening_mul(m, 2 * n)) {
                Some(p) => p,
                None => return f64::NAN,
            };
            let Some(d) = near[a].checked_mul(phi_i).and_then(|v| self.first[c][a].checked_sub(v)) else {
                return f64::NAN;
            };
            rem += (d as f64) * (d as f64);
        }
        let Some(i) = plus.checked_sub(minus) else { return f64::NAN };
        (i.to_f64() - rem / phi as f64).max(0.0)
    }

    /// The centroid of the faces of one lobe in colour `c`, half-voxels about the corner; `None`
    /// when that lobe has no flux in that colour.
    ///
    /// # Panics
    /// When `lobe` is not below [`LOBES`] or `c` is not 0, 1 or 2.
    #[must_use]
    pub fn lobe_centroid(&self, lobe: usize, c: usize) -> Option<[f64; 3]> {
        let phi = self.flux[lobe][c];
        (phi > 0).then(|| self.lobe_first[lobe][c].map(|m| m as f64 / phi as f64))
    }

    /// `Σ_l Σ_i Φ_i |x_i − c_l|²` of colour `c`, half-voxel² units: the spread of each lobe about
    /// its own centroid, summed over the lobes. It is [`Self::spread`] less `Σ_l Φ_l |c_l − c|²`
    /// (the parallel-axis theorem), so it is never more than `spread` and is the `A₂` the cut is
    /// bounded by when each lobe is placed at its own centroid. Both terms are made about the
    /// integer nearest the centroid, so a compact node far from its corner does not lose it to
    /// rounding. NaN when a moment passes its range.
    ///
    /// # Panics
    /// When `c` is not 0, 1 or 2.
    #[must_use]
    pub fn lobe_spread(&self, c: usize) -> f64 {
        let whole = self.spread(c);
        let Some(phi) = self.channel_flux(c).ok().filter(|&p| p > 0) else { return 0.0 };
        let Ok(phi_i) = i128::try_from(phi) else { return f64::NAN };
        let near: [i128; 3] = self.first[c].map(|m| (m + phi_i / 2) / phi_i);
        // Σ_l Φ_l |c_l − n|² = Σ_l |M_l − Φ_l n|² / Φ_l, in f64 (the differences are exact).
        let mut between = 0.0f64;
        for l in 0..LOBES {
            let phi_l = self.flux[l][c];
            if phi_l == 0 {
                continue;
            }
            for a in 0..3 {
                let d = i128::try_from(phi_l)
                    .ok()
                    .and_then(|p| near[a].checked_mul(p))
                    .and_then(|v| self.lobe_first[l][c][a].checked_sub(v));
                let Some(d) = d else { return f64::NAN };
                between += (d as f64) * (d as f64) / phi_l as f64;
            }
        }
        // About n the whole is spread + Φ |c − n|²: remove that and the between-lobe part.
        let mut offset = 0.0f64;
        for a in 0..3 {
            let d = self.first[c][a] as f64 / phi as f64 - near[a] as f64;
            offset += d * d;
        }
        // whole = (within) + Σ Φ_l |c_l − c|²; about the centroid c the between part is
        // Σ Φ_l |c_l − n|² − Φ |c − n|².
        (whole - (between - phi as f64 * offset)).max(0.0)
    }

    /// An upper bound on the distance, half-voxels, from `point` (about the same corner) to the
    /// farthest part of anything held: the far corner of [`Bounds`] widened by one half-voxel,
    /// which is a face's own half-width. 0 for an empty summary.
    #[must_use]
    pub fn reach_about(&self, point: [f64; 3]) -> f64 {
        Self::reach_of(self.bounds, point)
    }

    /// [`Self::reach_about`] for the faces that carry flux in colour `c` only: the reach the cut
    /// of that colour's light uses.
    ///
    /// # Panics
    /// When `c` is not 0, 1 or 2.
    #[must_use]
    pub fn reach_about_channel(&self, c: usize, point: [f64; 3]) -> f64 {
        Self::reach_of(self.channel_bounds[c], point)
    }

    fn reach_of(bounds: Option<Bounds>, point: [f64; 3]) -> f64 {
        let Some(b) = bounds else { return 0.0 };
        let mut sum = 0.0;
        for a in 0..3 {
            let far =
                (point[a] - (b.lo[a] as f64 - 1.0)).abs().max(((b.hi[a] as f64 + 1.0) - point[a]).abs());
            sum += far * far;
        }
        sum.sqrt()
    }

    /// The bytes it takes.
    pub const BYTES: usize = size_of::<Self>();
}

/// The mean radiance, per colour channel (linear RGB, relative to the reference white), of the face
/// a drawn coarse cell shows, from the flux its matter has in that face's lobe: the flux in
/// units over the face's area in finest faces (`4^k` for a cell `2^k` finest cells across), over
/// [`FLUX_ONE`]. It is the area-weighted mean radiance `Σ L_i A_i / A`, so a lamp one voxel across
/// drawn as the next level's larger, dimmer face has the same flux (`L A` is conserved) and the
/// same average pixel colour. The division is by a power of two: exact up to the one rounding of
/// the integer's conversion to `f64`.
///
/// `k` is the level of the drawn cell above the finest cell (0 for a finest cell).
#[must_use]
pub fn coarse_face_radiance(face_flux: [u128; 3], k: u32) -> [f64; 3] {
    let scale = pow2_neg(FLUX_UNIT_BITS + 2 * k);
    face_flux.map(|f| f as f64 * scale)
}

/// The mean radiance of a coarse cell that glows from within ([`Lobe::Isotropic`]): the isotropic
/// flux over the six faces each finest cell of it is worth, its `8^k` finest cells and
/// [`FLUX_ONE`], so that a cell of radiance `L` that is entirely a volume emitter shows `L` at
/// every level.
#[must_use]
pub fn coarse_volume_radiance(iso_flux: [u128; 3], k: u32) -> [f64; 3] {
    let scale = pow2_neg(FLUX_UNIT_BITS + 3 * k) / 6.0;
    iso_flux.map(|f| f as f64 * scale)
}

/// `2^-n` exactly, for `n` up to 1000.
fn pow2_neg(n: u32) -> f64 {
    f64::from_bits(((1023 - u64::from(n)) & 0x7ff) << 52)
}

#[cfg(test)]
mod tests;
