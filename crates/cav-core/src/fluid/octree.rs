//! 2:1 graded Morton octree grid with conservative level transfers (`TASK-S9-01`).
//!
//! Implements the adaptive octree substrate for S9 (`docs/research/fluids.md` §§1, 5, 12;
//! `reference/design/voxel.md` §9.2):
//! - Morton-ordered leaves (`cav_core::voxel::morton`, `level = 0` finest to `level = max_level`
//!   root) with exact domain-volume partitioning and configurable 2:1 cascade balance
//!   (`BalanceRule::{Face, FaceAndEdge, Corner}`).
//! - Deterministic O(1) open-addressed `(key, level) -> leaf_index` spatial lookup table
//!   (`OctreeIndexTable`) with zero randomized hash state (`wasm32`-portable).
//! - Conservative volume-weighted restriction (fine -> coarse) and conservative minmod-limited
//!   linear prolongation (coarse -> fine) preserving cell averages, affine fields `a + b*x + c*y + d*z`,
//!   and strict monotonicity bounds on step discontinuities.
//! - Staggered face topology (`OctreeFaces`, `TJunctionFace`) matching coarse and 4 fine sub-face
//!   fluxes across T-junctions so discrete divergence telescopes identically to boundary fluxes.
//! - 1-to-1 uniform `FluidDims` / `MacGrid` equivalence and `f32`/`u32` packed GPU export hooks for
//!   `S9-02`.

use std::collections::VecDeque;

use super::{FluidDims, FluidError, FluidScalar, MacGrid};
use crate::Vec3;
use crate::voxel::morton::{BITS, block, child, decode, encode};

/// Maximum supported octree depth (`10` bits per axis in 30-bit Morton keys, up to `1024^3`).
pub const MAX_OCTREE_LEVEL: u8 = BITS as u8;

/// Maximum leaf count permitted in a single [`OctreeGrid`] (`16M` leaves, matching
/// [`super::MAX_FLUID_CELLS`]) to guard against out-of-memory configurations.
pub const MAX_OCTREE_LEAVES: usize = super::MAX_FLUID_CELLS;

/// Adjacency rule enforced by the 2:1 cascade balancer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BalanceRule {
    /// Face-sharing neighbours (6 directions) differ by at most 1 level (`|l_a - l_b| <= 1`).
    #[default]
    Face,
    /// Face- and edge-sharing neighbours (18 directions) differ by at most 1 level.
    FaceAndEdge,
    /// Face-, edge-, and vertex-sharing neighbours (26 directions, Popinet 2003) differ by at most
    /// 1 level.
    Corner,
}

impl BalanceRule {
    /// Returns all unit integer offsets `(dx, dy, dz)` checked by this rule.
    #[must_use]
    pub fn offsets(self) -> Vec<[i32; 3]> {
        let max_norm1 = match self {
            Self::Face => 1,
            Self::FaceAndEdge => 2,
            Self::Corner => 3,
        };
        let mut out = Vec::with_capacity(26);
        for dz in -1_i32..=1 {
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    let norm1 = dx.abs() + dy.abs() + dz.abs();
                    if norm1 >= 1 && norm1 <= max_norm1 {
                        out.push([dx, dy, dz]);
                    }
                }
            }
        }
        out
    }
}

/// Paired failing control-arm selector for octree balance, transfers, and fluxes (`TASK-S9-01`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OctreeControl {
    /// Production 2:1 balanced octree, conservative minmod-linear transfers, and matched T-junction fluxes.
    #[default]
    None,
    /// `OC1` failing control: skips the 2:1 cascade balance pass, allowing `|l_a - l_b| >= 2`.
    SkipBalanceControl,
    /// `OC3` failing control: uses piecewise-constant injection during prolongation (fails linear-field exactness).
    PiecewiseConstantProlongControl,
    /// `OC2`/`OC4` failing control: uses unmatched coarse face flux (`F_coarse = F_fine[0]`) and
    /// non-conservative unweighted injection on coarsening, breaking flux matching and divergence telescoping.
    NonConservativeFluxControl,
    /// `OC3` failing control: uses unclamped linear slopes during prolongation, creating overshoot on steps.
    UnclampedSlopeControl,
}

/// Axis identifier for octree staggered faces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaceAxis {
    /// Face normal along `+x`.
    X = 0,
    /// Face normal along `+y`.
    Y = 1,
    /// Face normal along `+z`.
    Z = 2,
}

impl FaceAxis {
    /// All three Cartesian axes in canonical order `[X, Y, Z]`.
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    /// Axis index (`0` = X, `1` = Y, `2` = Z).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The two transverse axes `(u_axis, v_axis)` in cyclic right-handed order.
    #[must_use]
    pub const fn transverse_axes(self) -> [usize; 2] {
        match self {
            Self::X => [1, 2],
            Self::Y => [2, 0],
            Self::Z => [0, 1],
        }
    }
}

/// Cubic fluid octree domain and finest virtual resolution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctreeDims {
    /// World-space minimum corner `[x0, y0, z0]` of the domain cube, metres.
    pub origin: Vec3,
    /// Side length `L` of the cubic domain, metres (`> 0.0`).
    pub domain_size: f64,
    /// Coarsest root level `L_max in 1..=10` (`2^max_level` finest cells per axis).
    pub max_level: u8,
}

impl OctreeDims {
    /// Constructs and validates cubic octree domain dimensions.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if `origin` is non-finite, `domain_size <= 0` or
    /// non-finite, or `max_level` is outside `1..=MAX_OCTREE_LEVEL`.
    pub fn new(origin: Vec3, domain_size: f64, max_level: u8) -> Result<Self, FluidError> {
        if !origin.x.is_finite() || !origin.y.is_finite() || !origin.z.is_finite() {
            return Err(FluidError::InvalidDims("octree origin must be finite".into()));
        }
        if !domain_size.is_finite() || domain_size <= 0.0 {
            return Err(FluidError::InvalidDims(format!(
                "octree domain_size must be positive and finite, got {domain_size}"
            )));
        }
        if max_level == 0 || max_level > MAX_OCTREE_LEVEL {
            return Err(FluidError::InvalidDims(format!(
                "octree max_level must be in 1..={MAX_OCTREE_LEVEL}, got {max_level}"
            )));
        }
        Ok(Self { origin, domain_size, max_level })
    }

    /// Converts a cubic power-of-two uniform [`FluidDims`] into matching [`OctreeDims`].
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if `dims` is not cubic with `nx = 2^L` in `2..=1024`.
    pub fn from_uniform_fluid_dims(dims: FluidDims) -> Result<Self, FluidError> {
        if dims.nx != dims.ny || dims.ny != dims.nz || !dims.nx.is_power_of_two() || dims.nx < 2 {
            return Err(FluidError::InvalidDims(format!(
                "FluidDims ({}, {}, {}) must be cubic with power-of-two side >= 2",
                dims.nx, dims.ny, dims.nz
            )));
        }
        let max_level = dims.nx.trailing_zeros() as u8;
        Self::new(dims.origin, dims.nx as f64 * dims.h, max_level)
    }

    /// Returns the matching uniform [`FluidDims`] at the finest octree level (`level == 0`).
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if the finest resolution exceeds [`super::MAX_FLUID_CELLS`].
    pub fn to_uniform_fluid_dims(&self) -> Result<FluidDims, FluidError> {
        let n = self.finest_side() as usize;
        FluidDims::new(n, n, n, self.finest_pitch(), self.origin)
    }

    /// Virtual finest cells per axis `2^max_level`.
    #[must_use]
    pub const fn finest_side(&self) -> u32 {
        1u32 << self.max_level
    }

    /// Finest cell side length `h_min = L / 2^max_level`, metres.
    #[must_use]
    pub fn finest_pitch(&self) -> f64 {
        self.domain_size / f64::from(self.finest_side())
    }

    /// Cell side length `h_l = 2^level * h_min` at `level`, metres.
    #[must_use]
    pub fn level_pitch(&self, level: u8) -> f64 {
        self.finest_pitch() * f64::from(1u32 << level)
    }

    /// Cell volume `h_l^3` at `level`, cubic metres.
    #[must_use]
    pub fn level_volume(&self, level: u8) -> f64 {
        let h = self.level_pitch(level);
        h * h * h
    }

    /// Total cubic domain volume `L^3`, cubic metres.
    #[must_use]
    pub fn domain_volume(&self) -> f64 {
        self.domain_size * self.domain_size * self.domain_size
    }

    /// World-space centre of an aligned leaf with Morton `key` and `level`.
    #[must_use]
    pub fn cell_centre(&self, key: u32, level: u8) -> Vec3 {
        let [ix, iy, iz] = decode(key);
        let half_span = 0.5 * f64::from(1u32 << level);
        let h_min = self.finest_pitch();
        Vec3::new(
            self.origin.x + (f64::from(ix) + half_span) * h_min,
            self.origin.y + (f64::from(iy) + half_span) * h_min,
            self.origin.z + (f64::from(iz) + half_span) * h_min,
        )
    }
}

/// One leaf cell in the Morton-sorted octree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OctreeLeaf {
    /// Morton key of the leaf's minimum corner on the `2^max_level` finest grid (`low 3*level` bits zero).
    pub key: u32,
    /// Level in `0..=max_level` (`0` = finest cell, `max_level` = root).
    pub level: u8,
}

impl OctreeLeaf {
    /// Decoded `[ix, iy, iz]` minimum-corner coordinates on the finest grid.
    #[must_use]
    pub const fn coords(self) -> [u32; 3] {
        decode(self.key)
    }

    /// Side length in finest-grid cells (`2^level`).
    #[must_use]
    pub const fn side_finest(self) -> u32 {
        1u32 << self.level
    }

    /// World-space cell side length `h`, metres.
    #[must_use]
    pub fn pitch(self, dims: &OctreeDims) -> f64 {
        dims.level_pitch(self.level)
    }

    /// World-space cell volume `h^3`, cubic metres.
    #[must_use]
    pub fn volume(self, dims: &OctreeDims) -> f64 {
        dims.level_volume(self.level)
    }

    /// World-space cell centre, metres.
    #[must_use]
    pub fn centre(self, dims: &OctreeDims) -> Vec3 {
        dims.cell_centre(self.key, self.level)
    }
}

/// World-space axis-aligned refinement request down to `target_level`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefinementRegion {
    /// Minimum corner in world coordinates, metres.
    pub min: Vec3,
    /// Maximum corner in world coordinates, metres.
    pub max: Vec3,
    /// Desired minimum leaf level (`0` = finest; cells intersecting the box refine until `level <= target_level`).
    pub target_level: u8,
}

impl RefinementRegion {
    /// Constructs a spherical/cubic bounding refinement box around `centre` with half-extent `radius`.
    #[must_use]
    pub fn box_around(centre: Vec3, radius: f64, target_level: u8) -> Self {
        let r = radius.abs();
        Self {
            min: Vec3::new(centre.x - r, centre.y - r, centre.z - r),
            max: Vec3::new(centre.x + r, centre.y + r, centre.z + r),
            target_level,
        }
    }

    fn intersects_leaf(&self, leaf: OctreeLeaf, dims: &OctreeDims) -> bool {
        let [ix, iy, iz] = leaf.coords();
        let h_min = dims.finest_pitch();
        let span = f64::from(leaf.side_finest()) * h_min;
        let lo_x = dims.origin.x + f64::from(ix) * h_min;
        let lo_y = dims.origin.y + f64::from(iy) * h_min;
        let lo_z = dims.origin.z + f64::from(iz) * h_min;
        let hi_x = lo_x + span;
        let hi_y = lo_y + span;
        let hi_z = lo_z + span;
        hi_x > self.min.x
            && lo_x < self.max.x
            && hi_y > self.min.y
            && lo_y < self.max.y
            && hi_z > self.min.z
            && lo_z < self.max.z
    }
}

/// Deterministic open-addressed hash table mapping `(key, level)` to leaf ordinal in O(1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OctreeIndexTable {
    keys: Vec<u64>,
    vals: Vec<u32>,
    len: usize,
    tombstones: usize,
}

const EMPTY_SLOT: u64 = u64::MAX;
const TOMBSTONE_SLOT: u64 = u64::MAX - 1;

impl OctreeIndexTable {
    #[inline]
    const fn pack(key: u32, level: u8) -> u64 {
        ((key as u64) << 8) | (level as u64)
    }

    #[inline]
    const fn hash(packed: u64) -> usize {
        // Deterministic SplitMix64 mixing step (no RandomState, wasm32-identical).
        let mut z = packed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as usize
    }

    /// Creates an empty index table sized for `expected_len` entries.
    #[must_use]
    pub fn with_capacity(expected_len: usize) -> Self {
        let cap = (expected_len.saturating_mul(2).max(16)).next_power_of_two();
        Self { keys: vec![EMPTY_SLOT; cap], vals: vec![0; cap], len: 0, tombstones: 0 }
    }

    /// Builds an O(1) lookup table from a slice of leaves.
    #[must_use]
    pub fn from_leaves(leaves: &[OctreeLeaf]) -> Self {
        let mut table = Self::with_capacity(leaves.len());
        for (idx, leaf) in leaves.iter().enumerate() {
            table.insert(leaf.key, leaf.level, idx as u32);
        }
        table
    }

    /// Number of active entries.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn maybe_rehash(&mut self) {
        let cap = self.keys.len();
        if (self.len + self.tombstones + 1) * 10 < cap * 6 {
            return;
        }
        let new_cap = if self.len * 4 >= cap { cap * 2 } else { cap }.max(16);
        let old_keys = std::mem::replace(&mut self.keys, vec![EMPTY_SLOT; new_cap]);
        let old_vals = std::mem::replace(&mut self.vals, vec![0; new_cap]);
        self.len = 0;
        self.tombstones = 0;
        let mask = new_cap - 1;
        for (k, v) in old_keys.into_iter().zip(old_vals) {
            if k < TOMBSTONE_SLOT {
                let mut slot = Self::hash(k) & mask;
                while self.keys[slot] != EMPTY_SLOT {
                    slot = (slot + 1) & mask;
                }
                self.keys[slot] = k;
                self.vals[slot] = v;
                self.len += 1;
            }
        }
    }

    /// Inserts or updates `(key, level) -> leaf_idx`.
    pub fn insert(&mut self, key: u32, level: u8, leaf_idx: u32) {
        self.maybe_rehash();
        let packed = Self::pack(key, level);
        let mask = self.keys.len() - 1;
        let mut slot = Self::hash(packed) & mask;
        let mut first_tombstone = None;
        loop {
            let k = self.keys[slot];
            if k == EMPTY_SLOT {
                let target = first_tombstone.unwrap_or(slot);
                if first_tombstone.is_some() {
                    self.tombstones -= 1;
                }
                self.keys[target] = packed;
                self.vals[target] = leaf_idx;
                self.len += 1;
                return;
            }
            if k == packed {
                self.vals[slot] = leaf_idx;
                return;
            }
            if k == TOMBSTONE_SLOT && first_tombstone.is_none() {
                first_tombstone = Some(slot);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Removes `(key, level)` if present, returning its previous index.
    pub fn remove(&mut self, key: u32, level: u8) -> Option<u32> {
        let packed = Self::pack(key, level);
        let mask = self.keys.len() - 1;
        let mut slot = Self::hash(packed) & mask;
        loop {
            let k = self.keys[slot];
            if k == EMPTY_SLOT {
                return None;
            }
            if k == packed {
                let prev = self.vals[slot];
                self.keys[slot] = TOMBSTONE_SLOT;
                self.len -= 1;
                self.tombstones += 1;
                return Some(prev);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// O(1) lookup for an exact `(key, level)` leaf.
    #[must_use]
    #[inline]
    pub fn get(&self, key: u32, level: u8) -> Option<usize> {
        let packed = Self::pack(key, level);
        let mask = self.keys.len() - 1;
        let mut slot = Self::hash(packed) & mask;
        loop {
            let k = self.keys[slot];
            if k == EMPTY_SLOT {
                return None;
            }
            if k == packed {
                return Some(self.vals[slot] as usize);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Finds the leaf containing finest-grid cell `coords` by probing levels `min_level..=max_level`.
    #[must_use]
    pub fn find_containing_from(&self, coords: [u32; 3], min_level: u8, max_level: u8) -> Option<usize> {
        let fkey = encode(coords);
        for level in min_level..=max_level {
            if let Some(idx) = self.get(block(fkey, level), level) {
                return Some(idx);
            }
        }
        None
    }

    /// Exports deterministic `[packed_lo, packed_hi, leaf_idx, occupied]` entries for GPU lookup tables.
    ///
    /// Automatically compacts out any tombstones into a fresh zero-tombstone table so GPU linear
    /// probing never terminates prematurely at a deleted slot.
    #[must_use]
    pub fn packed_slots_u32(&self) -> Vec<[u32; 4]> {
        let map_slots = |keys: &[u64], vals: &[u32]| -> Vec<[u32; 4]> {
            keys.iter()
                .zip(vals.iter())
                .map(|(&k, &v)| {
                    let occupied = k < TOMBSTONE_SLOT;
                    let key = if occupied { k } else { EMPTY_SLOT };
                    [key as u32, (key >> 32) as u32, v, u32::from(occupied)]
                })
                .collect()
        };
        if self.tombstones == 0 {
            return map_slots(&self.keys, &self.vals);
        }
        let mut compacted = Self::with_capacity(self.len);
        for (&k, &v) in self.keys.iter().zip(self.vals.iter()) {
            if k < TOMBSTONE_SLOT {
                compacted.insert((k >> 8) as u32, (k & 0xFF) as u8, v);
            }
        }
        map_slots(&compacted.keys, &compacted.vals)
    }
}

/// Relationship across one face of a leaf cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceNeighbour {
    /// Outer domain boundary wall.
    Boundary,
    /// Single same-level neighbour leaf index.
    Same(usize),
    /// Single coarser (`level + 1`) neighbour leaf index.
    Coarse(usize),
    /// Four finer (`level - 1`) sub-neighbour leaf indices in `(u, v)` transverse quadrant order.
    Fine([usize; 4]),
}

/// Which side of a T-junction holds the coarse cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoarseSide {
    /// Coarse cell is on the `-axis` (`left`) side; 4 fine cells are on `+axis` (`right`).
    Left,
    /// Coarse cell is on the `+axis` (`right`) side; 4 fine cells are on `-axis` (`left`).
    Right,
}

/// Classification of a single staggered octree face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceKind {
    /// Domain minimum wall (`-axis`, `left_leaf == None`).
    BoundaryMin,
    /// Domain maximum wall (`+axis`, `right_leaf == None`).
    BoundaryMax,
    /// Equal-level interface between two same-size leaves.
    Equal,
    /// One of the 4 fine sub-faces forming a coarse-fine T-junction interface.
    FineSubFace {
        /// Whether the coarse leaf is on the `-axis` (`Left`) or `+axis` (`Right`) side.
        coarse_side: CoarseSide,
        /// Sub-quadrant index `0..4` (`(u_bit | (v_bit << 1))`) on the coarse face.
        sub_index: u8,
    },
}

/// One staggered active face in the octree topology.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctreeFace {
    /// Normal axis (`X`, `Y`, or `Z`).
    pub axis: FaceAxis,
    /// Finer adjacent cell level (for equal/boundary faces, the cell's level; for T-junctions, `coarse - 1`).
    pub level: u8,
    /// Face area `h_level^2`, square metres.
    pub area: f64,
    /// World-space face centroid, metres.
    pub centre: Vec3,
    /// Adjacent leaf on the `-axis` side (`None` for `BoundaryMin`).
    pub left_leaf: Option<usize>,
    /// Adjacent leaf on the `+axis` side (`None` for `BoundaryMax`).
    pub right_leaf: Option<usize>,
    /// Face classification.
    pub kind: FaceKind,
    /// Index into [`OctreeFaces::t_junctions`] when `kind` is [`FaceKind::FineSubFace`].
    pub t_junction_group: Option<usize>,
}

/// One coarse-fine T-junction interface grouping 1 coarse face and its 4 fine sub-faces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TJunctionFace {
    /// Normal axis (`X`, `Y`, or `Z`).
    pub axis: FaceAxis,
    /// Index of the coarse leaf (`level == fine_level + 1`).
    pub coarse_leaf: usize,
    /// Whether the coarse leaf lies on the `-axis` (`Left`) or `+axis` (`Right`) side.
    pub coarse_side: CoarseSide,
    /// Level of the coarse leaf.
    pub coarse_level: u8,
    /// Coarse face area `h_coarse^2 = 4 * h_fine^2`, square metres.
    pub coarse_area: f64,
    /// Indices into [`OctreeFaces::faces`] for the 4 fine sub-faces in `(u, v)` quadrant order.
    pub fine_faces: [usize; 4],
}

/// Complete staggered face & T-junction topology extracted from a balanced [`OctreeGrid`].
#[derive(Clone, Debug, PartialEq)]
pub struct OctreeFaces {
    /// All active faces (`BoundaryMin`, `BoundaryMax`, `Equal`, and `FineSubFace`).
    pub faces: Vec<OctreeFace>,
    /// All coarse-fine T-junction interfaces (each referencing 4 entries in `faces`).
    pub t_junctions: Vec<TJunctionFace>,
}

impl OctreeFaces {
    /// Returns the coarse face flux `F_coarse * A_coarse` for T-junction `tj_idx` computed from the
    /// 4 sub-face normal values `face_values`.
    ///
    /// Under [`OctreeControl::NonConservativeFluxControl`], intentionally returns `face_values[f0] *
    /// coarse_area` instead of the conservative area sum `sum_{k=0..3} face_values[fk] * fine_area`.
    #[must_use]
    pub fn t_junction_coarse_flux(&self, tj_idx: usize, face_values: &[f64], control: OctreeControl) -> f64 {
        let tj = &self.t_junctions[tj_idx];
        if control == OctreeControl::NonConservativeFluxControl {
            return face_values[tj.fine_faces[0]] * tj.coarse_area;
        }
        tj.fine_faces.iter().map(|&f_idx| face_values[f_idx] * self.faces[f_idx].area).sum()
    }

    /// Returns the area-weighted coarse face value `F_coarse = (sum F_fine * A_fine) / A_coarse`
    /// for T-junction `tj_idx`.
    #[must_use]
    pub fn t_junction_coarse_value(&self, tj_idx: usize, face_values: &[f64], control: OctreeControl) -> f64 {
        let tj = &self.t_junctions[tj_idx];
        self.t_junction_coarse_flux(tj_idx, face_values, control) / tj.coarse_area
    }

    /// Prolongates a coarse face value `coarse_value` (with optional transverse face slope
    /// `[g_u, g_v]` in `units / metre`) onto the 4 fine sub-faces of T-junction `tj_idx`, preserving
    /// `sum(F_fine * A_fine) == coarse_value * A_coarse`.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `face_values.len() != self.faces.len()`.
    pub fn prolong_t_junction_flux(
        &self,
        tj_idx: usize,
        coarse_value: f64,
        transverse_grad: [f64; 2],
        dims: &OctreeDims,
        face_values: &mut [f64],
        control: OctreeControl,
    ) -> Result<(), FluidError> {
        if face_values.len() != self.faces.len() {
            return Err(FluidError::MaskMismatch(format!(
                "face_values length {} != face count {}",
                face_values.len(),
                self.faces.len()
            )));
        }
        let tj = &self.t_junctions[tj_idx];
        let h_coarse = dims.level_pitch(tj.coarse_level);
        let q_off = 0.25 * h_coarse;
        for (sub_idx, &f_idx) in tj.fine_faces.iter().enumerate() {
            if control == OctreeControl::NonConservativeFluxControl {
                // Deliberately biased sub-face value breaking sum(F_fine * A_fine) == F_coarse * A_coarse.
                face_values[f_idx] = coarse_value + 0.25 * (sub_idx as f64 + 1.0);
                continue;
            }
            let du = if (sub_idx & 1) == 0 { -q_off } else { q_off };
            let dv = if (sub_idx & 2) == 0 { -q_off } else { q_off };
            face_values[f_idx] = coarse_value + transverse_grad[0] * du + transverse_grad[1] * dv;
        }
        Ok(())
    }
}

/// Output of [`OctreeGrid::coarsen_where`].
#[derive(Clone, Debug)]
pub struct CoarsenResult {
    /// Resulting 2:1 balanced octree after eligible sibling merges.
    pub grid: OctreeGrid,
    /// Conservatively restricted leaf scalar field.
    pub field: Vec<f64>,
    /// Conservatively restricted volume-fraction mask, if provided on input.
    pub vol_frac: Option<Vec<f64>>,
}

/// GPU-friendly packed octree snapshot (`f32`/`u32`, zero `unsafe`, `S9-02` export hook).
#[derive(Clone, Debug, PartialEq)]
pub struct OctreePackedGpu {
    /// Per-leaf `[morton_key, level, packed_xyz_10bit, 0]`.
    pub leaf_keys: Vec<[u32; 4]>,
    /// Per-leaf world-space `[cx_f32, cy_f32, cz_f32, h_f32]`.
    pub leaf_bounds_f32: Vec<[f32; 4]>,
    /// Deterministic O(1) open-addressed table `[key_lo, key_hi, leaf_idx, occupied_flag]`.
    pub lookup_table_u32: Vec<[u32; 4]>,
}

/// 2:1 balanced Morton octree fluid grid.
#[derive(Clone, Debug)]
pub struct OctreeGrid {
    /// Domain placement and depth `max_level`.
    pub dims: OctreeDims,
    /// Active 2:1 adjacency rule.
    pub rule: BalanceRule,
    /// Control-arm selector (`None` in production).
    pub control: OctreeControl,
    /// Morton-sorted disjoint leaves partitioning `dims`.
    leaves: Vec<OctreeLeaf>,
    /// Deterministic O(1) `(key, level) -> leaf_idx` lookup table.
    table: OctreeIndexTable,
}

impl OctreeGrid {
    /// Constructs a single-root octree (`1` leaf at `level = dims.max_level`).
    #[must_use]
    pub fn new_root(dims: OctreeDims, rule: BalanceRule, control: OctreeControl) -> Self {
        let leaves = vec![OctreeLeaf { key: 0, level: dims.max_level }];
        let table = OctreeIndexTable::from_leaves(&leaves);
        Self { dims, rule, control, leaves, table }
    }

    /// Wraps pre-sorted, 2:1 balanced octree leaves into an [`OctreeGrid`].
    #[must_use]
    pub(crate) fn from_balanced_leaves(
        dims: OctreeDims,
        rule: BalanceRule,
        control: OctreeControl,
        leaves: Vec<OctreeLeaf>,
    ) -> Self {
        debug_assert!(
            leaves.windows(2).all(|w| w[0].key < w[1].key),
            "OctreeGrid::from_balanced_leaves requires strictly Morton-sorted leaves"
        );
        let table = OctreeIndexTable::from_leaves(&leaves);
        let grid = Self { dims, rule, control, leaves, table };
        debug_assert!(
            control == OctreeControl::SkipBalanceControl || grid.check_balanced().is_ok(),
            "OctreeGrid::from_balanced_leaves requires 2:1 balanced leaves"
        );
        grid
    }

    /// Constructs a uniform octree where every leaf sits at `level in 0..=dims.max_level`.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if `level > dims.max_level` or leaf count exceeds
    /// [`super::MAX_FLUID_CELLS`].
    pub fn new_uniform(
        dims: OctreeDims,
        level: u8,
        rule: BalanceRule,
        control: OctreeControl,
    ) -> Result<Self, FluidError> {
        if level > dims.max_level {
            return Err(FluidError::InvalidDims(format!(
                "uniform level {level} exceeds max_level {}",
                dims.max_level
            )));
        }
        let side_blocks = 1usize << (dims.max_level - level);
        let count = side_blocks * side_blocks * side_blocks;
        if count > MAX_OCTREE_LEAVES {
            return Err(FluidError::InvalidDims(format!(
                "uniform octree leaf count {count} exceeds MAX_OCTREE_LEAVES ({MAX_OCTREE_LEAVES})"
            )));
        }
        let stride = 1u32 << level;
        let mut leaves = Vec::with_capacity(count);
        for bz in 0..side_blocks as u32 {
            for by in 0..side_blocks as u32 {
                for bx in 0..side_blocks as u32 {
                    leaves.push(OctreeLeaf { key: encode([bx * stride, by * stride, bz * stride]), level });
                }
            }
        }
        leaves.sort_unstable_by_key(|l| l.key);
        let table = OctreeIndexTable::from_leaves(&leaves);
        Ok(Self { dims, rule, control, leaves, table })
    }

    /// Builds a 2:1 balanced octree from a list of world-space refinement regions.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if any region's `target_level > dims.max_level` or if the
    /// balanced leaf count would exceed [`MAX_OCTREE_LEAVES`].
    pub fn from_regions(
        dims: OctreeDims,
        regions: &[RefinementRegion],
        rule: BalanceRule,
        control: OctreeControl,
    ) -> Result<Self, FluidError> {
        let h_min = dims.finest_pitch();
        let dom_hi = Vec3::new(
            dims.origin.x + dims.domain_size,
            dims.origin.y + dims.domain_size,
            dims.origin.z + dims.domain_size,
        );
        for r in regions {
            if r.target_level > dims.max_level {
                return Err(FluidError::InvalidDims(format!(
                    "region target_level {} exceeds max_level {}",
                    r.target_level, dims.max_level
                )));
            }
            let h_t = h_min * f64::from(1u32 << r.target_level);
            let lo_x = r.min.x.max(dims.origin.x);
            let lo_y = r.min.y.max(dims.origin.y);
            let lo_z = r.min.z.max(dims.origin.z);
            let hi_x = r.max.x.min(dom_hi.x);
            let hi_y = r.max.y.min(dom_hi.y);
            let hi_z = r.max.z.min(dom_hi.z);
            if hi_x > lo_x && hi_y > lo_y && hi_z > lo_z {
                let nx = ((hi_x - lo_x) / h_t).floor().max(1.0) as u128;
                let ny = ((hi_y - lo_y) / h_t).floor().max(1.0) as u128;
                let nz = ((hi_z - lo_z) / h_t).floor().max(1.0) as u128;
                if nx.saturating_mul(ny).saturating_mul(nz) > MAX_OCTREE_LEAVES as u128 {
                    return Err(FluidError::InvalidDims(format!(
                        "region refinement cell count exceeds MAX_OCTREE_LEAVES ({MAX_OCTREE_LEAVES})"
                    )));
                }
            }
        }
        let mut grid = Self::new_root(dims, rule, control);
        grid.refine_where(|leaf, d| {
            regions.iter().any(|r| leaf.level > r.target_level && r.intersects_leaf(leaf, d))
        })?;
        Ok(grid)
    }

    /// Morton-sorted leaves partitioning the domain.
    #[must_use]
    pub fn leaves(&self) -> &[OctreeLeaf] {
        &self.leaves
    }

    /// Number of active leaves.
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    /// Underlying O(1) `(key, level) -> leaf_idx` table.
    #[must_use]
    pub fn index_table(&self) -> &OctreeIndexTable {
        &self.table
    }

    /// Sum of all leaf cell volumes `sum_i h_i^3`, cubic metres.
    #[must_use]
    pub fn total_volume(&self) -> f64 {
        self.leaves.iter().map(|l| l.volume(&self.dims)).sum()
    }

    /// O(1) lookup of the leaf containing finest-grid coordinates `coords`, if in bounds.
    #[must_use]
    pub fn find_leaf_at_finest(&self, coords: [u32; 3]) -> Option<usize> {
        let side = self.dims.finest_side();
        if coords[0] >= side || coords[1] >= side || coords[2] >= side {
            return None;
        }
        self.table.find_containing_from(coords, 0, self.dims.max_level)
    }

    /// O(1) lookup of the leaf containing world point `pos`, if inside `[origin, origin + L)`.
    #[must_use]
    pub fn find_leaf_at_point(&self, pos: Vec3) -> Option<usize> {
        let inv_h = 1.0 / self.dims.finest_pitch();
        let fx = (pos.x - self.dims.origin.x) * inv_h;
        let fy = (pos.y - self.dims.origin.y) * inv_h;
        let fz = (pos.z - self.dims.origin.z) * inv_h;
        let side = self.dims.finest_side() as f64;
        if !fx.is_finite()
            || !fy.is_finite()
            || !fz.is_finite()
            || fx < 0.0
            || fy < 0.0
            || fz < 0.0
            || fx >= side
            || fy >= side
            || fz >= side
        {
            return None;
        }
        self.find_leaf_at_finest([fx as u32, fy as u32, fz as u32])
    }

    /// Returns the O(1) face neighbour configuration of `leaf_idx` across `(axis, sign_pos)`.
    #[must_use]
    pub fn face_neighbour(&self, leaf_idx: usize, axis: FaceAxis, positive: bool) -> FaceNeighbour {
        let leaf = self.leaves[leaf_idx];
        let c = leaf.coords();
        let span = leaf.side_finest();
        let side = self.dims.finest_side();
        let ax = axis.index();

        let nb_coord_along = if positive {
            let p = c[ax] + span;
            if p >= side {
                return FaceNeighbour::Boundary;
            }
            p
        } else {
            if c[ax] == 0 {
                return FaceNeighbour::Boundary;
            }
            c[ax] - 1
        };

        let mut base = c;
        base[ax] = nb_coord_along;
        let base_key = encode(base);

        if let Some(nb) = self.table.get(block(base_key, leaf.level), leaf.level) {
            return FaceNeighbour::Same(nb);
        }
        if leaf.level < self.dims.max_level
            && let Some(nb) = self.table.get(block(base_key, leaf.level + 1), leaf.level + 1)
        {
            return FaceNeighbour::Coarse(nb);
        }
        if leaf.level > 0 {
            let fine_level = leaf.level - 1;
            let half = 1u32 << fine_level;
            let fine_along = if positive { c[ax] + span } else { c[ax] - half };
            let [u_ax, v_ax] = axis.transverse_axes();
            let mut sub = [0usize; 4];
            let mut all_found = true;
            for (q, dst) in sub.iter_mut().enumerate() {
                let mut sc = c;
                sc[ax] = fine_along;
                sc[u_ax] = c[u_ax] + if (q & 1) != 0 { half } else { 0 };
                sc[v_ax] = c[v_ax] + if (q & 2) != 0 { half } else { 0 };
                if let Some(idx) = self.table.get(encode(sc), fine_level) {
                    *dst = idx;
                } else {
                    all_found = false;
                    break;
                }
            }
            if all_found {
                return FaceNeighbour::Fine(sub);
            }
        }
        // Fallback when SkipBalanceControl leaves |l_a - l_b| >= 2.
        let idx = self
            .table
            .find_containing_from(base, 0, self.dims.max_level)
            .expect("in-bounds coordinate must belong to a leaf");
        if self.leaves[idx].level > leaf.level {
            FaceNeighbour::Coarse(idx)
        } else {
            FaceNeighbour::Same(idx)
        }
    }

    /// Checks whether every adjacent leaf pair under `self.rule` satisfies `|l_a - l_b| <= 1`.
    /// Returns `Ok(())` or `Err((leaf_a, leaf_b))` for the first violating pair.
    pub fn check_balanced(&self) -> Result<(), (usize, usize)> {
        let offsets = self.rule.offsets();
        let side = self.dims.finest_side();
        for (idx, &leaf) in self.leaves.iter().enumerate() {
            let c = leaf.coords();
            let span = leaf.side_finest() as i32;
            for off in &offsets {
                let mut qc = [0u32; 3];
                let mut in_bounds = true;
                for a in 0..3 {
                    let v = match off[a] {
                        -1 => c[a] as i32 - 1,
                        0 => c[a] as i32,
                        1 => c[a] as i32 + span,
                        _ => unreachable!(),
                    };
                    if v < 0 || v >= side as i32 {
                        in_bounds = false;
                        break;
                    }
                    qc[a] = v as u32;
                }
                if !in_bounds {
                    continue;
                }
                let nb_idx = self.table.find_containing_from(qc, 0, self.dims.max_level).unwrap();
                let nb_level = self.leaves[nb_idx].level;
                if nb_level > leaf.level + 1 {
                    return Err((idx, nb_idx));
                }
            }
        }
        Ok(())
    }

    /// Refines every leaf satisfying `pred(&leaf, &dims)` recursively and cascade-balances the
    /// result according to `self.rule` (unless `self.control == OctreeControl::SkipBalanceControl`).
    ///
    /// Leaves `self` unchanged if an error is returned.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if refinement or cascade balancing would exceed
    /// [`MAX_OCTREE_LEAVES`].
    pub fn refine_where<F>(&mut self, pred: F) -> Result<(), FluidError>
    where
        F: Fn(OctreeLeaf, &OctreeDims) -> bool,
    {
        let mut queue: VecDeque<OctreeLeaf> = self.leaves.iter().copied().collect();
        let mut refined = Vec::with_capacity(self.leaves.len());
        let mut active_leaves = self.leaves.len();
        while let Some(leaf) = queue.pop_front() {
            if leaf.level > 0 && pred(leaf, &self.dims) {
                if active_leaves.checked_add(7).is_none_or(|n| n > MAX_OCTREE_LEAVES) {
                    return Err(FluidError::InvalidDims(format!(
                        "octree refinement exceeds MAX_OCTREE_LEAVES ({MAX_OCTREE_LEAVES})"
                    )));
                }
                active_leaves += 7;
                for o in 0..8u32 {
                    queue
                        .push_back(OctreeLeaf { key: child(leaf.key, leaf.level, o), level: leaf.level - 1 });
                }
            } else {
                refined.push(leaf);
            }
        }
        refined.sort_unstable_by_key(|l| l.key);
        let mut next = Self {
            dims: self.dims,
            rule: self.rule,
            control: self.control,
            table: OctreeIndexTable::from_leaves(&refined),
            leaves: refined,
        };
        if self.control != OctreeControl::SkipBalanceControl {
            next.cascade_balance()?;
        }
        *self = next;
        Ok(())
    }

    /// Single finest-to-coarsest 2:1 cascade balance sweep over all levels `0..max_level - 1`.
    fn cascade_balance(&mut self) -> Result<(), FluidError> {
        if self.dims.max_level < 2 {
            return Ok(());
        }
        let offsets = self.rule.offsets();
        let side = self.dims.finest_side();
        let max_l = self.dims.max_level as usize;

        // Track active leaves by slot id (`Option<OctreeLeaf>`) so splits mutate in O(1) without
        // re-indexing the O(1) lookup table until the single final sort.
        let mut pool: Vec<Option<OctreeLeaf>> = self.leaves.iter().copied().map(Some).collect();
        let mut active_leaves = pool.len();
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); max_l + 1];
        for (idx, leaf) in self.leaves.iter().enumerate() {
            buckets[leaf.level as usize].push(idx);
        }
        let mut dyn_table = OctreeIndexTable::with_capacity(pool.len() * 2);
        for (idx, leaf) in self.leaves.iter().enumerate() {
            dyn_table.insert(leaf.key, leaf.level, idx as u32);
        }

        for l in 0..max_l.saturating_sub(1) {
            let mut cursor = 0usize;
            while cursor < buckets[l].len() {
                let slot = buckets[l][cursor];
                cursor += 1;
                let Some(leaf) = pool[slot] else {
                    continue;
                };
                if leaf.level as usize != l {
                    continue;
                }
                let c = leaf.coords();
                let span = leaf.side_finest() as i32;
                for off in &offsets {
                    let mut qc = [0u32; 3];
                    let mut in_bounds = true;
                    for a in 0..3 {
                        let v = match off[a] {
                            -1 => c[a] as i32 - 1,
                            0 => c[a] as i32,
                            1 => c[a] as i32 + span,
                            _ => unreachable!(),
                        };
                        if v < 0 || v >= side as i32 {
                            in_bounds = false;
                            break;
                        }
                        qc[a] = v as u32;
                    }
                    if !in_bounds {
                        continue;
                    }
                    let qkey = encode(qc);
                    // Only neighbours coarser than `l + 1` need splitting.
                    let mut found = None;
                    for probe_l in (l + 2) as u8..=self.dims.max_level {
                        if let Some(nb_slot) = dyn_table.get(block(qkey, probe_l), probe_l) {
                            found = Some((nb_slot, probe_l));
                            break;
                        }
                    }
                    let Some((mut cur_slot, mut cur_level)) = found else {
                        continue;
                    };
                    // Split `cur_slot` along the path containing `qc` down to `l + 1`.
                    while cur_level as usize > l + 1 {
                        if active_leaves.checked_add(7).is_none_or(|n| n > MAX_OCTREE_LEAVES) {
                            return Err(FluidError::InvalidDims(format!(
                                "octree 2:1 balance cascade exceeds MAX_OCTREE_LEAVES ({MAX_OCTREE_LEAVES})"
                            )));
                        }
                        active_leaves += 7;
                        let cur_leaf = pool[cur_slot].take().expect("active coarse slot");
                        dyn_table.remove(cur_leaf.key, cur_leaf.level);
                        let child_level = cur_leaf.level - 1;
                        let target_key = block(qkey, child_level);
                        let mut next_slot = usize::MAX;
                        for o in 0..8u32 {
                            let ckey = child(cur_leaf.key, cur_leaf.level, o);
                            let c_leaf = OctreeLeaf { key: ckey, level: child_level };
                            let new_slot = pool.len();
                            pool.push(Some(c_leaf));
                            dyn_table.insert(ckey, child_level, new_slot as u32);
                            buckets[child_level as usize].push(new_slot);
                            if ckey == target_key {
                                next_slot = new_slot;
                            }
                        }
                        cur_slot = next_slot;
                        cur_level = child_level;
                    }
                }
            }
        }

        let mut balanced: Vec<OctreeLeaf> = pool.into_iter().flatten().collect();
        balanced.sort_unstable_by_key(|l| l.key);
        self.leaves = balanced;
        self.table = OctreeIndexTable::from_leaves(&self.leaves);
        Ok(())
    }

    /// Computes total scalar integral `sum_i V_i * field[i]` (and optionally weighted by `vol_frac`).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if slice lengths do not match `leaf_count()`, or
    /// [`FluidError::InvalidParams`] if any `vol_frac` entry is negative or non-finite.
    pub fn integrate_scalar(&self, field: &[f64], vol_frac: Option<&[f64]>) -> Result<f64, FluidError> {
        if field.len() != self.leaves.len() {
            return Err(FluidError::MaskMismatch(format!(
                "field length {} != leaf count {}",
                field.len(),
                self.leaves.len()
            )));
        }
        if let Some(vf) = vol_frac {
            validate_vol_frac(vf, self.leaves.len())?;
        }
        let mut sum = 0.0_f64;
        for (i, &leaf) in self.leaves.iter().enumerate() {
            let w = vol_frac.map_or(1.0, |vf| vf[i]);
            sum += w * leaf.volume(&self.dims) * field[i];
        }
        Ok(sum)
    }

    /// Conservatively prolongates `field` onto a refined tree obtained by splitting every leaf where
    /// `pred(&leaf, &dims)` holds, returning the new balanced [`OctreeGrid`] and prolonged field.
    ///
    /// Performs level-by-level conservative prolongation (`coarse -> fine`) so every intermediate
    /// split sees an exact 2:1 balanced neighbourhood, preserving exact cell averages, affine fields
    /// `a + b*x + c*y + d*z`, and monotonicity bounds.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `field.len() != self.leaf_count()`, or
    /// [`FluidError::InvalidDims`] if the refined/balanced tree exceeds [`MAX_OCTREE_LEAVES`].
    pub fn refine_with_field<F>(&self, field: &[f64], pred: F) -> Result<(Self, Vec<f64>), FluidError>
    where
        F: Fn(OctreeLeaf, &OctreeDims) -> bool,
    {
        if field.len() != self.leaves.len() {
            return Err(FluidError::MaskMismatch(format!(
                "field length {} != leaf count {}",
                field.len(),
                self.leaves.len()
            )));
        }
        let mut cur_grid = self.clone();
        let mut cur_field = field.to_vec();

        // Build target refined topology first so we know every leaf that must be split (including
        // cascade-balance splits!) and enforce MAX_OCTREE_LEAVES up front.
        let mut target_grid = self.clone();
        target_grid.refine_where(&pred)?;

        loop {
            // Find leaves in `cur_grid` that do not exist as leaves in `target_grid` (they were
            // split in `target_grid`).
            let mut split_mask = vec![false; cur_grid.leaf_count()];
            let mut any_split = false;
            for (i, &leaf) in cur_grid.leaves.iter().enumerate() {
                if leaf.level > 0 && target_grid.table.get(leaf.key, leaf.level).is_none() {
                    split_mask[i] = true;
                    any_split = true;
                }
            }
            if !any_split {
                break;
            }
            // Split the coarsest marked leaves first (or one level at a time from coarsest down)
            // so intermediate grids remain 2:1 balanced!
            let max_split_level = cur_grid
                .leaves
                .iter()
                .enumerate()
                .filter(|&(i, _)| split_mask[i])
                .map(|(_, l)| l.level)
                .max()
                .unwrap();

            let mut step_mask = vec![false; cur_grid.leaf_count()];
            for (i, &leaf) in cur_grid.leaves.iter().enumerate() {
                if split_mask[i] && leaf.level == max_split_level {
                    step_mask[i] = true;
                }
            }
            let (next_grid, next_field) = cur_grid.prolong_selected(&cur_field, &step_mask)?;
            cur_grid = next_grid;
            cur_field = next_field;
        }

        Ok((cur_grid, cur_field))
    }

    /// Splits every leaf with `split_mask[i] == true` into 8 children (`level - 1`), prolongating
    /// `field` conservatively according to `self.control`.
    ///
    /// Note: this performs a single-level split pass without cascade balancing; callers requiring
    /// automatic multi-level 2:1 balance should use [`Self::refine_with_field`] or ensure
    /// `split_mask` preserves 2:1 grading (e.g. splitting coarsest marked leaves first).
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `field.len()` or `split_mask.len()` differs from
    /// `self.leaf_count()`, or [`FluidError::InvalidDims`] if the resulting leaf count exceeds
    /// [`MAX_OCTREE_LEAVES`].
    pub fn prolong_selected(
        &self,
        field: &[f64],
        split_mask: &[bool],
    ) -> Result<(Self, Vec<f64>), FluidError> {
        self.prolong_selected_with_limit_and_solid(field, split_mask, MAX_OCTREE_LEAVES, None)
    }

    pub(super) fn prolong_selected_with_solid(
        &self,
        field: &[f64],
        split_mask: &[bool],
        solid: Option<&[u8]>,
    ) -> Result<(Self, Vec<f64>), FluidError> {
        self.prolong_selected_with_limit_and_solid(field, split_mask, MAX_OCTREE_LEAVES, solid)
    }

    #[cfg(test)]
    fn prolong_selected_with_limit(
        &self,
        field: &[f64],
        split_mask: &[bool],
        max_leaves: usize,
    ) -> Result<(Self, Vec<f64>), FluidError> {
        self.prolong_selected_with_limit_and_solid(field, split_mask, max_leaves, None)
    }

    fn prolong_selected_with_limit_and_solid(
        &self,
        field: &[f64],
        split_mask: &[bool],
        max_leaves: usize,
        solid: Option<&[u8]>,
    ) -> Result<(Self, Vec<f64>), FluidError> {
        if field.len() != self.leaves.len() || split_mask.len() != self.leaves.len() {
            return Err(FluidError::MaskMismatch(format!(
                "field/mask lengths ({}, {}) != leaf count {}",
                field.len(),
                split_mask.len(),
                self.leaves.len()
            )));
        }
        if let Some(s) = solid
            && s.len() != self.leaves.len()
        {
            return Err(FluidError::MaskMismatch(format!(
                "solid length {} != leaf count {}",
                s.len(),
                self.leaves.len()
            )));
        }
        let split_count =
            self.leaves.iter().enumerate().filter(|&(i, l)| split_mask[i] && l.level > 0).count();
        let next_len = self
            .leaves
            .len()
            .checked_add(split_count.saturating_mul(7))
            .ok_or_else(|| FluidError::InvalidDims("octree leaf count overflow".into()))?;
        if next_len > max_leaves {
            return Err(FluidError::InvalidDims(format!(
                "prolonged octree leaf count {next_len} exceeds limit ({max_leaves})"
            )));
        }
        let mut pairs: Vec<(OctreeLeaf, f64)> = Vec::with_capacity(next_len);
        for (i, &leaf) in self.leaves.iter().enumerate() {
            if split_mask[i] && leaf.level > 0 {
                let grad = self.reconstruct_gradient_with_solid(i, field, solid);
                let h = leaf.pitch(&self.dims);
                let q = 0.25 * h;
                let phi_p = field[i];
                for o in 0..8u32 {
                    let dx = if (o & 1) == 0 { -q } else { q };
                    let dy = if (o & 2) == 0 { -q } else { q };
                    let dz = if (o & 4) == 0 { -q } else { q };
                    let c_val = phi_p + grad.x * dx + grad.y * dy + grad.z * dz;
                    pairs.push((
                        OctreeLeaf { key: child(leaf.key, leaf.level, o), level: leaf.level - 1 },
                        c_val,
                    ));
                }
            } else {
                pairs.push((leaf, field[i]));
            }
        }
        pairs.sort_unstable_by_key(|p| p.0.key);
        let leaves: Vec<OctreeLeaf> = pairs.iter().map(|p| p.0).collect();
        let next_field: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        let table = OctreeIndexTable::from_leaves(&leaves);
        Ok((Self { dims: self.dims, rule: self.rule, control: self.control, leaves, table }, next_field))
    }

    /// Conservatively coarsens eligible 8-child sibling groups where all 8 siblings satisfy
    /// `should_coarsen(&leaf, &dims)` and merging into `level + 1` preserves `self.rule` 2:1 balance.
    ///
    /// Performs one bottom-up pass from `level = 0` to `max_level - 1`. Volume-weighted restriction
    /// uses `vol_frac` if provided (falling back to uniform child volumes `h^3`). Under
    /// [`OctreeControl::NonConservativeFluxControl`], intentionally uses unweighted biased sampling of
    /// child `0`, breaking integral conservation.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `field` or `vol_frac` length mismatches `leaf_count()`,
    /// or [`FluidError::InvalidParams`] if any `vol_frac` entry is negative or non-finite.
    pub fn coarsen_where<F>(
        &self,
        field: &[f64],
        vol_frac: Option<&[f64]>,
        should_coarsen: F,
    ) -> Result<CoarsenResult, FluidError>
    where
        F: Fn(OctreeLeaf, &OctreeDims) -> bool,
    {
        if field.len() != self.leaves.len() {
            return Err(FluidError::MaskMismatch(format!(
                "field length {} != leaf count {}",
                field.len(),
                self.leaves.len()
            )));
        }
        if let Some(vf) = vol_frac {
            validate_vol_frac(vf, self.leaves.len())?;
        }

        let mut cur_grid = self.clone();
        let mut cur_field = field.to_vec();
        let mut cur_vf = vol_frac.map(<[f64]>::to_vec);

        for l in 0..self.dims.max_level {
            let mut merged_mask = vec![false; cur_grid.leaf_count()];
            let mut next_pairs: Vec<(OctreeLeaf, f64, f64)> = Vec::with_capacity(cur_grid.leaf_count());
            let mut i = 0usize;
            while i < cur_grid.leaves.len() {
                let first = cur_grid.leaves[i];
                if first.level == l && i + 7 < cur_grid.leaves.len() && block(first.key, l + 1) == first.key {
                    let parent_key = first.key;
                    let mut is_full_sibling_group = true;
                    for o in 0..8u32 {
                        let sib = cur_grid.leaves[i + o as usize];
                        if sib.level != l || sib.key != child(parent_key, l + 1, o) {
                            is_full_sibling_group = false;
                            break;
                        }
                    }
                    if is_full_sibling_group
                        && (0..8).all(|o| should_coarsen(cur_grid.leaves[i + o], &cur_grid.dims))
                        && cur_grid.parent_merge_preserves_balance(parent_key, l + 1)
                    {
                        let (p_val, p_vf) = restrict_siblings(
                            &cur_field[i..i + 8],
                            cur_vf.as_deref().map(|vf| &vf[i..i + 8]),
                            cur_grid.control,
                        );
                        next_pairs.push((OctreeLeaf { key: parent_key, level: l + 1 }, p_val, p_vf));
                        for m in &mut merged_mask[i..i + 8] {
                            *m = true;
                        }
                        i += 8;
                        continue;
                    }
                }
                let vf_i = cur_vf.as_deref().map_or(1.0, |vf| vf[i]);
                next_pairs.push((first, cur_field[i], vf_i));
                i += 1;
            }
            if merged_mask.iter().any(|&m| m) {
                next_pairs.sort_unstable_by_key(|p| p.0.key);
                let leaves: Vec<OctreeLeaf> = next_pairs.iter().map(|p| p.0).collect();
                cur_field = next_pairs.iter().map(|p| p.1).collect();
                if cur_vf.is_some() {
                    cur_vf = Some(next_pairs.iter().map(|p| p.2).collect());
                }
                cur_grid = Self {
                    dims: cur_grid.dims,
                    rule: cur_grid.rule,
                    control: cur_grid.control,
                    table: OctreeIndexTable::from_leaves(&leaves),
                    leaves,
                };
            }
        }

        Ok(CoarsenResult { grid: cur_grid, field: cur_field, vol_frac: cur_vf })
    }

    /// Checks whether merging the 8 siblings into `(parent_key, parent_level)` preserves `self.rule`.
    ///
    /// Assumes `self` is already 2:1 balanced prior to the merge (so any neighbour finer than
    /// `parent_level - 1` sits at level `parent_level - 2` and is hit by stride `2^(parent_level - 2)`).
    fn parent_merge_preserves_balance(&self, parent_key: u32, parent_level: u8) -> bool {
        if self.control == OctreeControl::SkipBalanceControl || parent_level < 2 {
            return true;
        }
        // Any neighbour of the proposed parent at level < parent_level - 1 would violate |l_a - l_b| <= 1.
        let fine_limit = parent_level - 2;
        let pc = decode(parent_key);
        let p_span = 1u32 << parent_level;
        let side = self.dims.finest_side();
        let offsets = self.rule.offsets();

        // Check every boundary sub-block around the parent face/edge/corner by probing at stride
        // `2^(parent_level - 2)` (the finest cell size allowed adjacent to `level - 1` siblings).
        let probe_step = 1u32 << fine_limit;
        let sub_count = (p_span / probe_step) as i32;
        for off in &offsets {
            // Iterate over all sub-positions on the parent boundary in `off` direction.
            let rx = if off[0] == 0 { 0..sub_count } else { 0..1 };
            let ry = if off[1] == 0 { 0..sub_count } else { 0..1 };
            let rz = if off[2] == 0 { 0..sub_count } else { 0..1 };
            for sz in rz.clone() {
                for sy in ry.clone() {
                    for sx in rx.clone() {
                        let s = [sx, sy, sz];
                        let mut qc = [0u32; 3];
                        let mut in_bounds = true;
                        for a in 0..3 {
                            let v = match off[a] {
                                -1 => pc[a] as i32 - 1,
                                0 => pc[a] as i32 + s[a] * probe_step as i32,
                                1 => pc[a] as i32 + p_span as i32,
                                _ => unreachable!(),
                            };
                            if v < 0 || v >= side as i32 {
                                in_bounds = false;
                                break;
                            }
                            qc[a] = v as u32;
                        }
                        if !in_bounds {
                            continue;
                        }
                        if let Some(nb_idx) = self.table.find_containing_from(qc, 0, fine_limit)
                            && self.leaves[nb_idx].level <= fine_limit
                        {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Reconstructs a conservative cell gradient `(gx, gy, gz)` in leaf `leaf_idx` for prolongation,
    /// optionally ignoring solid cells (`solid[i] != 0`).
    pub(super) fn reconstruct_gradient_with_solid(
        &self,
        leaf_idx: usize,
        field: &[f64],
        solid: Option<&[u8]>,
    ) -> Vec3 {
        let is_solid = |idx: usize| solid.is_some_and(|s| s[idx] != 0);
        if self.control == OctreeControl::PiecewiseConstantProlongControl || is_solid(leaf_idx) {
            return Vec3::ZERO;
        }
        let leaf = self.leaves[leaf_idx];
        let p = leaf.centre(&self.dims);
        let h = leaf.pitch(&self.dims);
        let phi_p = field[leaf_idx];

        // Gather all 6 face neighbours and 26-neighbourhood min/max.
        let mut face_nbs = [FaceNeighbour::Boundary; 6];
        let mut samples: Vec<(Vec3, f64)> = Vec::with_capacity(26);

        for (ax_idx, &axis) in FaceAxis::ALL.iter().enumerate() {
            for (dir_idx, &positive) in [false, true].iter().enumerate() {
                let nb = self.face_neighbour(leaf_idx, axis, positive);
                let slot = ax_idx * 2 + dir_idx;
                match nb {
                    FaceNeighbour::Boundary => {
                        face_nbs[slot] = FaceNeighbour::Boundary;
                    }
                    FaceNeighbour::Same(nb_idx) | FaceNeighbour::Coarse(nb_idx) => {
                        if is_solid(nb_idx) {
                            face_nbs[slot] = FaceNeighbour::Boundary;
                        } else {
                            face_nbs[slot] = nb;
                            let d = self.leaves[nb_idx].centre(&self.dims) - p;
                            samples.push((d, field[nb_idx] - phi_p));
                        }
                    }
                    FaceNeighbour::Fine(sub) => {
                        let mut avg_phi = 0.0;
                        let mut avg_c = Vec3::ZERO;
                        let mut cnt = 0usize;
                        for &s_idx in &sub {
                            if !is_solid(s_idx) {
                                avg_phi += field[s_idx];
                                avg_c = avg_c + self.leaves[s_idx].centre(&self.dims);
                                cnt += 1;
                            }
                        }
                        if cnt == 0 {
                            face_nbs[slot] = FaceNeighbour::Boundary;
                        } else {
                            face_nbs[slot] = nb;
                            let inv = 1.0 / (cnt as f64);
                            samples.push((avg_c * inv - p, avg_phi * inv - phi_p));
                        }
                    }
                }
            }
        }

        // Collect 26-neighbourhood bounds & samples (used for exact rank fallback, affine check,
        // and universal Barth-Jespersen monotonicity clamping).
        let (nb_min, nb_max, extra_samples) =
            self.collect_26_neighbourhood_with_solid(leaf_idx, field, solid);
        if samples.len() < 3 {
            samples.extend(extra_samples.iter().map(|&(d, v)| (d, v - phi_p)));
        }

        let g_lin = solve_linear_gradient(&samples);
        if self.control == OctreeControl::UnclampedSlopeControl {
            return g_lin;
        }

        // Check whether the neighbourhood (all 26 neighbours AND 2-step boundary extensions or >= 3
        // distinct planes along each boundary axis) is genuinely affine to machine precision. Only
        // genuinely affine stencils keep `g_lin` unclamped on boundary cells (so exact affine
        // fields hold to < 1e-13 everywhere while non-affine / boundary / graded step discontinuities
        // strictly obey [nb_min, nb_max]).
        let scale = nb_max.abs().max(nb_min.abs()).max(1.0);
        let plane_tol = 0.1 * self.dims.finest_pitch();
        let has_three_planes = |ax_idx: usize| -> bool {
            let mut coords = Vec::with_capacity(extra_samples.len() + 1);
            coords.push(0.0_f64);
            for &(d, _) in &extra_samples {
                let v = [d.x, d.y, d.z][ax_idx];
                if coords.iter().all(|&c| (c - v).abs() > plane_tol) {
                    coords.push(v);
                    if coords.len() >= 3 {
                        return true;
                    }
                }
            }
            false
        };
        let mut s2_matches_affine = true;
        for (ax_idx, &axis) in FaceAxis::ALL.iter().enumerate() {
            let neg_nb = face_nbs[ax_idx * 2];
            let pos_nb = face_nbs[ax_idx * 2 + 1];
            let g_ax = [g_lin.x, g_lin.y, g_lin.z][ax_idx];
            match (neg_nb, pos_nb) {
                (FaceNeighbour::Boundary, FaceNeighbour::Boundary) => {
                    s2_matches_affine = false;
                }
                (FaceNeighbour::Boundary, nb) => {
                    if let Some(s2) = self.second_axial_slope(axis, true, nb, field, g_lin, solid) {
                        if (s2 - g_ax).abs() > 1e-11 * scale {
                            s2_matches_affine = false;
                        }
                    } else if !has_three_planes(ax_idx) {
                        s2_matches_affine = false;
                    }
                }
                (nb, FaceNeighbour::Boundary) => {
                    if let Some(s2) = self.second_axial_slope(axis, false, nb, field, g_lin, solid) {
                        if (s2 - g_ax).abs() > 1e-11 * scale {
                            s2_matches_affine = false;
                        }
                    } else if !has_three_planes(ax_idx) {
                        s2_matches_affine = false;
                    }
                }
                _ => {}
            }
        }
        let is_affine = s2_matches_affine
            && !extra_samples.is_empty()
            && extra_samples.iter().all(|&(d, val)| {
                (val - (phi_p + g_lin.x * d.x + g_lin.y * d.y + g_lin.z * d.z)).abs() <= 1e-11 * scale
            });
        if is_affine {
            return g_lin;
        }

        // Non-affine / discontinuous field: component-wise minmod limiting followed by universal
        // 26-neighbourhood Barth-Jespersen monotonicity clamping across ALL cells (interior + boundary).
        let mut g_lim = [0.0_f64; 3];
        for (ax_idx, &axis) in FaceAxis::ALL.iter().enumerate() {
            let neg_nb = face_nbs[ax_idx * 2];
            let pos_nb = face_nbs[ax_idx * 2 + 1];

            let s_neg = self.axial_slope_from_face(p, h, phi_p, axis, false, neg_nb, field, g_lin, solid);
            let s_pos = self.axial_slope_from_face(p, h, phi_p, axis, true, pos_nb, field, g_lin, solid);

            g_lim[ax_idx] = match (s_neg, s_pos) {
                (Some(sn), Some(sp)) => minmod2(sn, sp),
                (Some(sn), None) => self
                    .second_axial_slope(axis, false, neg_nb, field, g_lin, solid)
                    .map_or(0.0, |s2| minmod2(sn, s2)),
                (None, Some(sp)) => self
                    .second_axial_slope(axis, true, pos_nb, field, g_lin, solid)
                    .map_or(0.0, |s2| minmod2(sp, s2)),
                (None, None) => 0.0,
            };
        }

        let g = Vec3::new(g_lim[0], g_lim[1], g_lim[2]);
        let q = 0.25 * h;
        let mut alpha = 1.0_f64;
        for o in 0..8u32 {
            let dx = if (o & 1) == 0 { -q } else { q };
            let dy = if (o & 2) == 0 { -q } else { q };
            let dz = if (o & 4) == 0 { -q } else { q };
            let df = g.x * dx + g.y * dy + g.z * dz;
            if df > 0.0 && phi_p + df > nb_max {
                let cap = ((nb_max - phi_p) / df).max(0.0);
                alpha = alpha.min(cap);
            } else if df < 0.0 && phi_p + df < nb_min {
                let cap = ((nb_min - phi_p) / df).max(0.0);
                alpha = alpha.min(cap);
            }
        }
        g * alpha
    }

    #[allow(clippy::too_many_arguments)]
    fn axial_slope_from_face(
        &self,
        p: Vec3,
        h: f64,
        phi_p: f64,
        axis: FaceAxis,
        positive: bool,
        nb: FaceNeighbour,
        field: &[f64],
        g_lin: Vec3,
        solid: Option<&[u8]>,
    ) -> Option<f64> {
        let ax = axis.index();
        let [u_ax, v_ax] = axis.transverse_axes();
        let g_arr = [g_lin.x, g_lin.y, g_lin.z];
        let p_arr = [p.x, p.y, p.z];
        let is_solid = |idx: usize| solid.is_some_and(|s| s[idx] != 0);

        match nb {
            FaceNeighbour::Boundary => None,
            FaceNeighbour::Same(nb_idx) => {
                if is_solid(nb_idx) {
                    return None;
                }
                let dist = h;
                let s =
                    if positive { (field[nb_idx] - phi_p) / dist } else { (phi_p - field[nb_idx]) / dist };
                Some(s)
            }
            FaceNeighbour::Fine(sub) => {
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for &s_idx in &sub {
                    if !is_solid(s_idx) {
                        sum += field[s_idx];
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    return None;
                }
                let avg = sum / (cnt as f64);
                let dist = 0.75 * h;
                let s = if positive { (avg - phi_p) / dist } else { (phi_p - avg) / dist };
                Some(s)
            }
            FaceNeighbour::Coarse(nb_idx) => {
                if is_solid(nb_idx) {
                    return None;
                }
                let c = self.leaves[nb_idx].centre(&self.dims);
                let c_arr = [c.x, c.y, c.z];
                let du = c_arr[u_ax] - p_arr[u_ax];
                let dv = c_arr[v_ax] - p_arr[v_ax];
                let phi_proj = field[nb_idx] - g_arr[u_ax] * du - g_arr[v_ax] * dv;
                let dist = (c_arr[ax] - p_arr[ax]).abs();
                let s = if positive { (phi_proj - phi_p) / dist } else { (phi_p - phi_proj) / dist };
                Some(s)
            }
        }
    }

    fn second_axial_slope(
        &self,
        axis: FaceAxis,
        positive: bool,
        first_nb: FaceNeighbour,
        field: &[f64],
        g_lin: Vec3,
        solid: Option<&[u8]>,
    ) -> Option<f64> {
        let is_solid = |idx: usize| solid.is_some_and(|s| s[idx] != 0);
        match first_nb {
            FaceNeighbour::Boundary => None,
            FaceNeighbour::Same(nb_idx) | FaceNeighbour::Coarse(nb_idx) => {
                if is_solid(nb_idx) {
                    return None;
                }
                let nb_leaf = self.leaves[nb_idx];
                let nb_p = nb_leaf.centre(&self.dims);
                let nb_h = nb_leaf.pitch(&self.dims);
                let next_nb = self.face_neighbour(nb_idx, axis, positive);
                self.axial_slope_from_face(
                    nb_p,
                    nb_h,
                    field[nb_idx],
                    axis,
                    positive,
                    next_nb,
                    field,
                    g_lin,
                    solid,
                )
            }
            FaceNeighbour::Fine(sub) => {
                // Aggregate slopes across all non-solid fine sub-cells via minmod so affine fields
                // match while T-junction steps never extrapolate from a single sub-cell.
                let mut combined: Option<f64> = None;
                for &s_idx in &sub {
                    if is_solid(s_idx) {
                        continue;
                    }
                    let s_leaf = self.leaves[s_idx];
                    let s_p = s_leaf.centre(&self.dims);
                    let s_h = s_leaf.pitch(&self.dims);
                    let next_nb = self.face_neighbour(s_idx, axis, positive);
                    let s_val = self.axial_slope_from_face(
                        s_p,
                        s_h,
                        field[s_idx],
                        axis,
                        positive,
                        next_nb,
                        field,
                        g_lin,
                        solid,
                    )?;
                    combined = Some(match combined {
                        None => s_val,
                        Some(prev) => minmod2(prev, s_val),
                    });
                }
                combined
            }
        }
    }

    fn collect_26_neighbourhood_with_solid(
        &self,
        leaf_idx: usize,
        field: &[f64],
        solid: Option<&[u8]>,
    ) -> (f64, f64, Vec<(Vec3, f64)>) {
        let leaf = self.leaves[leaf_idx];
        let p = leaf.centre(&self.dims);
        let c = leaf.coords();
        let span = leaf.side_finest() as i32;
        let side = self.dims.finest_side() as i32;
        let step = if leaf.level > 0 { 1i32 << (leaf.level - 1) } else { 1 };
        let is_solid = |idx: usize| solid.is_some_and(|s| s[idx] != 0);

        let mut min_v = field[leaf_idx];
        let mut max_v = field[leaf_idx];
        let mut extra = Vec::new();
        let mut seen = Vec::with_capacity(32);
        seen.push(leaf_idx);

        for dz in -1_i32..=1 {
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let off = [dx, dy, dz];
                    let rx = if dx == 0 && leaf.level > 0 { 0..2 } else { 0..1 };
                    let ry = if dy == 0 && leaf.level > 0 { 0..2 } else { 0..1 };
                    let rz = if dz == 0 && leaf.level > 0 { 0..2 } else { 0..1 };
                    for sz in rz.clone() {
                        for sy in ry.clone() {
                            for sx in rx.clone() {
                                let s = [sx, sy, sz];
                                let mut qc = [0u32; 3];
                                let mut in_bounds = true;
                                for a in 0..3 {
                                    let v = match off[a] {
                                        -1 => c[a] as i32 - 1,
                                        0 => c[a] as i32 + s[a] * step,
                                        1 => c[a] as i32 + span,
                                        _ => unreachable!(),
                                    };
                                    if v < 0 || v >= side {
                                        in_bounds = false;
                                        break;
                                    }
                                    qc[a] = v as u32;
                                }
                                if !in_bounds {
                                    continue;
                                }
                                if let Some(nb_idx) =
                                    self.table.find_containing_from(qc, 0, self.dims.max_level)
                                    && !seen.contains(&nb_idx)
                                    && !is_solid(nb_idx)
                                {
                                    seen.push(nb_idx);
                                    let val = field[nb_idx];
                                    min_v = min_v.min(val);
                                    max_v = max_v.max(val);
                                    extra.push((self.leaves[nb_idx].centre(&self.dims) - p, val));
                                }
                            }
                        }
                    }
                }
            }
        }
        (min_v, max_v, extra)
    }

    /// Extracts the complete staggered face & T-junction topology from this octree.
    #[must_use]
    pub fn build_faces(&self) -> OctreeFaces {
        let mut faces = Vec::new();
        let mut t_junctions = Vec::new();

        for (idx, &leaf) in self.leaves.iter().enumerate() {
            let c = leaf.centre(&self.dims);
            let h = leaf.pitch(&self.dims);
            let area = h * h;

            for axis in FaceAxis::ALL {
                let ax = axis.index();
                let mut offset_vec = Vec3::ZERO;
                let half = 0.5 * h;

                // Check -axis domain boundary once per boundary leaf.
                if let FaceNeighbour::Boundary = self.face_neighbour(idx, axis, false) {
                    set_axis(&mut offset_vec, ax, -half);
                    faces.push(OctreeFace {
                        axis,
                        level: leaf.level,
                        area,
                        centre: c + offset_vec,
                        left_leaf: None,
                        right_leaf: Some(idx),
                        kind: FaceKind::BoundaryMin,
                        t_junction_group: None,
                    });
                }

                // Check +axis neighbour (handles BoundaryMax, Equal, and all T-junctions without duplicates).
                offset_vec = Vec3::ZERO;
                set_axis(&mut offset_vec, ax, half);
                match self.face_neighbour(idx, axis, true) {
                    FaceNeighbour::Boundary => {
                        faces.push(OctreeFace {
                            axis,
                            level: leaf.level,
                            area,
                            centre: c + offset_vec,
                            left_leaf: Some(idx),
                            right_leaf: None,
                            kind: FaceKind::BoundaryMax,
                            t_junction_group: None,
                        });
                    }
                    FaceNeighbour::Same(nb_idx) => {
                        faces.push(OctreeFace {
                            axis,
                            level: leaf.level,
                            area,
                            centre: c + offset_vec,
                            left_leaf: Some(idx),
                            right_leaf: Some(nb_idx),
                            kind: FaceKind::Equal,
                            t_junction_group: None,
                        });
                    }
                    FaceNeighbour::Fine(sub) => {
                        // Leaf `idx` is the coarse cell on the Left; `sub` are 4 fine cells on Right.
                        let tj_idx = t_junctions.len();
                        let fine_level = leaf.level - 1;
                        let fine_h = self.dims.level_pitch(fine_level);
                        let fine_area = fine_h * fine_h;
                        let q_off = 0.25 * h;
                        let [u_ax, v_ax] = axis.transverse_axes();
                        let mut fine_faces = [0usize; 4];
                        for (q, &r_idx) in sub.iter().enumerate() {
                            let mut sub_off = Vec3::ZERO;
                            set_axis(&mut sub_off, ax, half);
                            set_axis(&mut sub_off, u_ax, if (q & 1) == 0 { -q_off } else { q_off });
                            set_axis(&mut sub_off, v_ax, if (q & 2) == 0 { -q_off } else { q_off });
                            let f_idx = faces.len();
                            faces.push(OctreeFace {
                                axis,
                                level: fine_level,
                                area: fine_area,
                                centre: c + sub_off,
                                left_leaf: Some(idx),
                                right_leaf: Some(r_idx),
                                kind: FaceKind::FineSubFace {
                                    coarse_side: CoarseSide::Left,
                                    sub_index: q as u8,
                                },
                                t_junction_group: Some(tj_idx),
                            });
                            fine_faces[q] = f_idx;
                        }
                        t_junctions.push(TJunctionFace {
                            axis,
                            coarse_leaf: idx,
                            coarse_side: CoarseSide::Left,
                            coarse_level: leaf.level,
                            coarse_area: area,
                            fine_faces,
                        });
                    }
                    FaceNeighbour::Coarse(coarse_idx) => {
                        // Only emit the T-junction once, when visiting sub_index == 0, OR let the coarse
                        // cell's `-axis` emit it cleanly here? Better: emit on `sub_index == 0` of the
                        // coarse cell's `-axis` face! Wait: checking if `leaf` is quadrant `(0, 0)`
                        // relative to `coarse_idx` guarantees visiting the 4 sub-cells once!
                        let coarse_leaf = self.leaves[coarse_idx];
                        let [u_ax, v_ax] = axis.transverse_axes();
                        let lc = leaf.coords();
                        let cc = coarse_leaf.coords();
                        let half_coarse = 1u32 << leaf.level;
                        if lc[u_ax] == cc[u_ax] && lc[v_ax] == cc[v_ax] {
                            // `coarse_idx` is on the Right (`+axis`); fetch its `-axis` 4 fine cells.
                            let FaceNeighbour::Fine(sub) = self.face_neighbour(coarse_idx, axis, false)
                            else {
                                continue;
                            };
                            let tj_idx = t_junctions.len();
                            let coarse_c = coarse_leaf.centre(&self.dims);
                            let coarse_h = coarse_leaf.pitch(&self.dims);
                            let coarse_area = coarse_h * coarse_h;
                            let q_off = 0.25 * coarse_h;
                            let mut fine_faces = [0usize; 4];
                            for (q, &l_idx) in sub.iter().enumerate() {
                                let mut sub_off = Vec3::ZERO;
                                set_axis(&mut sub_off, ax, -0.5 * coarse_h);
                                set_axis(&mut sub_off, u_ax, if (q & 1) == 0 { -q_off } else { q_off });
                                set_axis(&mut sub_off, v_ax, if (q & 2) == 0 { -q_off } else { q_off });
                                let f_idx = faces.len();
                                faces.push(OctreeFace {
                                    axis,
                                    level: leaf.level,
                                    area,
                                    centre: coarse_c + sub_off,
                                    left_leaf: Some(l_idx),
                                    right_leaf: Some(coarse_idx),
                                    kind: FaceKind::FineSubFace {
                                        coarse_side: CoarseSide::Right,
                                        sub_index: q as u8,
                                    },
                                    t_junction_group: Some(tj_idx),
                                });
                                fine_faces[q] = f_idx;
                            }
                            let _ = half_coarse;
                            t_junctions.push(TJunctionFace {
                                axis,
                                coarse_leaf: coarse_idx,
                                coarse_side: CoarseSide::Right,
                                coarse_level: coarse_leaf.level,
                                coarse_area,
                                fine_faces,
                            });
                        }
                    }
                }
            }
        }

        OctreeFaces { faces, t_junctions }
    }

    /// Evaluates discrete divergence `(1/V_i) * sum_{faces of i} outward_flux` across every leaf.
    ///
    /// Under [`OctreeControl::None`], coarse T-junction faces sum the 4 fine sub-face fluxes
    /// `sum_{k=0..3} u_k * A_fine`, matching the fine-side fluxes identically so divergence over any
    /// subregion telescopes to boundary fluxes. Under [`OctreeControl::NonConservativeFluxControl`],
    /// the coarse side reads `u_0 * A_coarse`, breaking telescoping.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if `face_velocities.len() != topology.faces.len()`.
    pub fn compute_divergence(
        &self,
        topology: &OctreeFaces,
        face_velocities: &[f64],
    ) -> Result<Vec<f64>, FluidError> {
        if face_velocities.len() != topology.faces.len() {
            return Err(FluidError::MaskMismatch(format!(
                "face_velocities length {} != face count {}",
                face_velocities.len(),
                topology.faces.len()
            )));
        }
        let mut net_flux = vec![0.0_f64; self.leaves.len()];
        for (f_idx, face) in topology.faces.iter().enumerate() {
            let flux = face_velocities[f_idx] * face.area;
            match face.kind {
                FaceKind::BoundaryMin => {
                    if let Some(r) = face.right_leaf {
                        net_flux[r] -= flux;
                    }
                }
                FaceKind::BoundaryMax => {
                    if let Some(l) = face.left_leaf {
                        net_flux[l] += flux;
                    }
                }
                FaceKind::Equal => {
                    if let Some(l) = face.left_leaf {
                        net_flux[l] += flux;
                    }
                    if let Some(r) = face.right_leaf {
                        net_flux[r] -= flux;
                    }
                }
                FaceKind::FineSubFace { coarse_side, .. } => {
                    // Fine side always gets its exact sub-face flux; coarse side is accumulated
                    // per-T-junction below so NonConservativeFluxControl can diverge cleanly.
                    match coarse_side {
                        CoarseSide::Left => {
                            if let Some(r) = face.right_leaf {
                                net_flux[r] -= flux;
                            }
                        }
                        CoarseSide::Right => {
                            if let Some(l) = face.left_leaf {
                                net_flux[l] += flux;
                            }
                        }
                    }
                }
            }
        }
        for (tj_idx, tj) in topology.t_junctions.iter().enumerate() {
            if tj.coarse_leaf >= self.leaves.len() {
                return Err(FluidError::MaskMismatch(format!(
                    "T-junction coarse_leaf {} >= leaf count {}",
                    tj.coarse_leaf,
                    self.leaves.len()
                )));
            }
            let c_flux = topology.t_junction_coarse_flux(tj_idx, face_velocities, self.control);
            match tj.coarse_side {
                CoarseSide::Left => net_flux[tj.coarse_leaf] += c_flux,
                CoarseSide::Right => net_flux[tj.coarse_leaf] -= c_flux,
            }
        }
        for (i, &leaf) in self.leaves.iter().enumerate() {
            net_flux[i] /= leaf.volume(&self.dims);
        }
        Ok(net_flux)
    }

    /// Computes the exact net outward boundary flux across the boundary of a leaf subset `mask`.
    ///
    /// # Errors
    /// Returns [`FluidError::MaskMismatch`] if slice lengths mismatch `leaves` or `faces`.
    pub fn subset_boundary_flux(
        &self,
        topology: &OctreeFaces,
        face_velocities: &[f64],
        subset_mask: &[bool],
    ) -> Result<f64, FluidError> {
        if subset_mask.len() != self.leaves.len() || face_velocities.len() != topology.faces.len() {
            return Err(FluidError::MaskMismatch("subset_mask or face_velocities length mismatch".into()));
        }
        let mut total = 0.0_f64;
        for (f_idx, face) in topology.faces.iter().enumerate() {
            let l_in = face.left_leaf.is_some_and(|l| subset_mask[l]);
            let r_in = face.right_leaf.is_some_and(|r| subset_mask[r]);
            if l_in != r_in {
                let flux = face_velocities[f_idx] * face.area;
                if l_in {
                    total += flux;
                } else {
                    total -= flux;
                }
            }
        }
        Ok(total)
    }

    /// Maps a leaf scalar field on a fully refined octree (`all leaves at level == 0`) to a uniform
    /// [`FluidDims`] buffer in `(k * ny + j) * nx + i` order.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if the octree is not fully refined (`level == 0` everywhere),
    /// or [`FluidError::MaskMismatch`] if `field.len() != self.leaf_count()`.
    pub fn to_uniform_cell_field(&self, field: &[f64]) -> Result<(FluidDims, Vec<f64>), FluidError> {
        if field.len() != self.leaves.len() {
            return Err(FluidError::MaskMismatch(format!(
                "field length {} != leaf count {}",
                field.len(),
                self.leaves.len()
            )));
        }
        let fluid_dims = self.dims.to_uniform_fluid_dims()?;
        if self.leaves.len() != fluid_dims.cell_count() || self.leaves.iter().any(|l| l.level != 0) {
            return Err(FluidError::InvalidDims(
                "octree must be fully refined (all leaves at level 0) for 1-to-1 uniform conversion".into(),
            ));
        }
        let mut out = vec![0.0_f64; fluid_dims.cell_count()];
        for (idx, &leaf) in self.leaves.iter().enumerate() {
            let [i, j, k] = leaf.coords();
            out[fluid_dims.cell_idx(i as usize, j as usize, k as usize)] = field[idx];
        }
        Ok((fluid_dims, out))
    }

    /// Copies a uniform [`MacGrid`]'s `theta` field into a fully refined octree (`level == 0`).
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidDims`] if `grid.dims` is not a cubic power-of-two matching
    /// `OctreeDims`.
    pub fn from_uniform_mac_theta<T: FluidScalar>(
        grid: &MacGrid<T>,
        rule: BalanceRule,
        control: OctreeControl,
    ) -> Result<(Self, Vec<f64>), FluidError> {
        let oct_dims = OctreeDims::from_uniform_fluid_dims(grid.dims)?;
        let tree = Self::new_uniform(oct_dims, 0, rule, control)?;
        let mut field = Vec::with_capacity(tree.leaf_count());
        for &leaf in &tree.leaves {
            let [i, j, k] = leaf.coords();
            field.push(grid.theta[grid.dims.cell_idx(i as usize, j as usize, k as usize)].to_f64());
        }
        Ok((tree, field))
    }

    /// Exports GPU-ready `u32`/`f32` packed arrays (`S9-02` WebGPU hook, zero `unsafe`).
    #[must_use]
    pub fn export_packed_gpu(&self) -> OctreePackedGpu {
        let mut leaf_keys = Vec::with_capacity(self.leaves.len());
        let mut leaf_bounds_f32 = Vec::with_capacity(self.leaves.len());
        for &leaf in &self.leaves {
            let [ix, iy, iz] = leaf.coords();
            let packed_xyz = (ix & 0x3FF) | ((iy & 0x3FF) << 10) | ((iz & 0x3FF) << 20);
            leaf_keys.push([leaf.key, u32::from(leaf.level), packed_xyz, 0]);
            let c = leaf.centre(&self.dims);
            let h = leaf.pitch(&self.dims);
            leaf_bounds_f32.push([c.x as f32, c.y as f32, c.z as f32, h as f32]);
        }
        OctreePackedGpu { leaf_keys, leaf_bounds_f32, lookup_table_u32: self.table.packed_slots_u32() }
    }

    /// Converts an `f64` leaf field to `f32` for GPU upload.
    #[must_use]
    pub fn field_to_f32(field: &[f64]) -> Vec<f32> {
        field.iter().map(|&v| v as f32).collect()
    }

    /// Converts an `f32` GPU readback field to `f64`.
    #[must_use]
    pub fn field_from_f32(field: &[f32]) -> Vec<f64> {
        field.iter().map(|&v| f64::from(v)).collect()
    }
}

#[inline]
fn set_axis(v: &mut Vec3, ax: usize, val: f64) {
    match ax {
        0 => v.x = val,
        1 => v.y = val,
        2 => v.z = val,
        _ => unreachable!(),
    }
}

#[inline]
fn minmod2(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else if a > 0.0 {
        a.min(b)
    } else {
        a.max(b)
    }
}

fn validate_vol_frac(vf: &[f64], expected_len: usize) -> Result<(), FluidError> {
    if vf.len() != expected_len {
        return Err(FluidError::MaskMismatch(format!(
            "vol_frac length {} != leaf count {expected_len}",
            vf.len()
        )));
    }
    for (idx, &w) in vf.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(FluidError::InvalidParams(format!(
                "vol_frac[{idx}] must be finite and >= 0.0, got {w}"
            )));
        }
    }
    Ok(())
}

fn restrict_siblings(child_vals: &[f64], child_vf: Option<&[f64]>, control: OctreeControl) -> (f64, f64) {
    if control == OctreeControl::NonConservativeFluxControl {
        // Deliberately biased non-conservative injection of child 0 only.
        let vf0 = child_vf.map_or(1.0, |vf| vf[0]);
        return (child_vals[0], vf0);
    }
    match child_vf {
        None => (0.125 * child_vals.iter().sum::<f64>(), 1.0),
        Some(vf) => {
            let mut w_sum = 0.0;
            let mut w_phi = 0.0;
            for (&val, &w) in child_vals.iter().zip(vf.iter()) {
                w_sum += w;
                w_phi += w * val;
            }
            if w_sum > 0.0 { (w_phi / w_sum, 0.125 * w_sum) } else { (0.0, 0.0) }
        }
    }
}

/// Solves 3x3 weighted normal equations `(sum w d d^T) g = sum w d df` via partial pivoting.
pub(super) fn solve_linear_gradient(samples: &[(Vec3, f64)]) -> Vec3 {
    let mut a = [[0.0_f64; 3]; 3];
    let mut b = [0.0_f64; 3];
    for &(d, df) in samples {
        let norm2 = d.x * d.x + d.y * d.y + d.z * d.z;
        if norm2 <= 1e-30 {
            continue;
        }
        let w = 1.0 / norm2;
        let dv = [d.x, d.y, d.z];
        for r in 0..3 {
            b[r] += w * dv[r] * df;
            for c in 0..3 {
                a[r][c] += w * dv[r] * dv[c];
            }
        }
    }
    let g = solve_3x3(a, b);
    Vec3::new(g[0], g[1], g[2])
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    let scale = a[0][0].abs().max(a[1][1].abs()).max(a[2][2].abs()).max(1e-30);
    for col in 0..3 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > best {
                best = row[col].abs();
                pivot = r;
            }
        }
        if best <= 1e-14 * scale {
            // Degenerate axis (e.g. 1 cell wide): zero out this equation.
            a[col] = [0.0; 3];
            a[col][col] = 1.0;
            b[col] = 0.0;
            continue;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let inv = 1.0 / a[col][col];
        for r in (col + 1)..3 {
            let factor = a[r][col] * inv;
            if factor == 0.0 {
                continue;
            }
            for c in col..3 {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut rhs = b[i];
        for j in (i + 1)..3 {
            rhs -= a[i][j] * x[j];
        }
        x[i] = if a[i][i].abs() > 1e-14 * scale { rhs / a[i][i] } else { 0.0 };
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::{FluidGridF64, FluidParams, SolidMask};

    fn rel_err(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs().max(1.0)
    }

    fn gpu_probe_packed_table(slots: &[[u32; 4]], key: u32, level: u8) -> Option<usize> {
        let packed = OctreeIndexTable::pack(key, level);
        let target_lo = packed as u32;
        let target_hi = (packed >> 32) as u32;
        let mask = slots.len() - 1;
        let mut slot = OctreeIndexTable::hash(packed) & mask;
        loop {
            let entry = slots[slot];
            if entry[3] == 0 {
                return None;
            }
            if entry[0] == target_lo && entry[1] == target_hi {
                return Some(entry[2] as usize);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn assert_per_parent_averages(
        parent_grid: &OctreeGrid,
        parent_field: &[f64],
        child_grid: &OctreeGrid,
        child_field: &[f64],
        split_mask: &[bool],
    ) {
        for (p_idx, &leaf) in parent_grid.leaves().iter().enumerate() {
            if !split_mask[p_idx] || leaf.level == 0 {
                continue;
            }
            let mut mean = 0.0_f64;
            for o in 0..8u32 {
                let c_key = child(leaf.key, leaf.level, o);
                let c_idx =
                    child_grid.index_table().get(c_key, leaf.level - 1).expect("split child must exist");
                mean += 0.125 * child_field[c_idx];
            }
            let err = rel_err(mean, parent_field[p_idx]);
            assert!(err < 1e-13, "parent {p_idx} child average err {err:.3e} >= 1e-13");
        }
    }

    fn graded_test_regions(dims: &OctreeDims) -> Vec<RefinementRegion> {
        vec![
            RefinementRegion::box_around(
                dims.origin
                    + Vec3::new(0.22 * dims.domain_size, 0.31 * dims.domain_size, 0.41 * dims.domain_size),
                0.08 * dims.domain_size,
                0,
            ),
            RefinementRegion::box_around(
                dims.origin
                    + Vec3::new(0.77 * dims.domain_size, 0.72 * dims.domain_size, 0.69 * dims.domain_size),
                0.15 * dims.domain_size,
                1,
            ),
        ]
    }

    #[test]
    fn oc1_balance_cascade_volume_partition_and_o1_lookup() {
        let dims = OctreeDims::new(Vec3::new(-2.0, -1.0, 0.0), 8.0, 5).unwrap();
        let regions = graded_test_regions(&dims);

        for rule in [BalanceRule::Face, BalanceRule::FaceAndEdge, BalanceRule::Corner] {
            let tree = OctreeGrid::from_regions(dims, &regions, rule, OctreeControl::None).unwrap();
            assert!(tree.check_balanced().is_ok(), "rule {rule:?} must satisfy 2:1 balance");
            assert_eq!(tree.index_table().len(), tree.leaf_count());

            let vol_err = rel_err(tree.total_volume(), dims.domain_volume());
            assert!(vol_err < 1e-13, "volume partition error {vol_err:.3e} >= 1e-13");
            eprintln!("OC1 ({rule:?}): leaves={}, vol_err={vol_err:.3e}", tree.leaf_count());

            // Verify O(1) lookup matches exhaustive brute-force leaf search at every cell centre
            // and all 26 offset probe points.
            let side = dims.finest_side();
            for (idx, &leaf) in tree.leaves().iter().enumerate() {
                let c = leaf.coords();
                assert_eq!(tree.find_leaf_at_finest(c), Some(idx));
                let world_idx = tree.find_leaf_at_point(leaf.centre(&dims));
                assert_eq!(world_idx, Some(idx));

                let span = leaf.side_finest() as i32;
                for off in BalanceRule::Corner.offsets() {
                    let mut qc = [0u32; 3];
                    let mut ok = true;
                    for a in 0..3 {
                        let v = match off[a] {
                            -1 => c[a] as i32 - 1,
                            0 => c[a] as i32,
                            1 => c[a] as i32 + span,
                            _ => unreachable!(),
                        };
                        if v < 0 || v >= side as i32 {
                            ok = false;
                            break;
                        }
                        qc[a] = v as u32;
                    }
                    if !ok {
                        continue;
                    }
                    let fast = tree.find_leaf_at_finest(qc).unwrap();
                    let brute = tree
                        .leaves()
                        .iter()
                        .position(|l| {
                            let lc = l.coords();
                            let ls = l.side_finest();
                            qc[0] >= lc[0]
                                && qc[0] < lc[0] + ls
                                && qc[1] >= lc[1]
                                && qc[1] < lc[1] + ls
                                && qc[2] >= lc[2]
                                && qc[2] < lc[2] + ls
                        })
                        .unwrap();
                    assert_eq!(fast, brute, "O(1) lookup mismatch vs brute force");
                }
            }

            // Asking to coarsen every leaf with `level >= 1` (while keeping `level == 0` cells
            // pinned) must refuse merges of `level 1` siblings bordering `level 0` leaves.
            let field = vec![1.5_f64; tree.leaf_count()];
            let coarsened = tree.coarsen_where(&field, None, |l, _| l.level >= 1).unwrap().grid;
            assert!(coarsened.check_balanced().is_ok(), "coarsen_where must preserve 2:1 balance");
            assert!(
                coarsened.leaves().iter().any(|l| l.level == 1),
                "coarsen_where must refuse level 1 -> 2 merges adjacent to level 0"
            );
        }

        // Paired failing control: SkipBalanceControl leaves |l_a - l_b| >= 2.
        let unbalanced =
            OctreeGrid::from_regions(dims, &regions, BalanceRule::Face, OctreeControl::SkipBalanceControl)
                .unwrap();
        assert!(unbalanced.check_balanced().is_err(), "SkipBalanceControl must fail 2:1 balance check");

        // Tombstone compaction in OctreeIndexTable::packed_slots_u32 keeps GPU linear probing valid.
        let mut tomb_table = OctreeIndexTable::with_capacity(32);
        for k in 0..24u32 {
            tomb_table.insert(encode([k, 0, 0]), 0, k);
        }
        for k in 0..18u32 {
            assert_eq!(tomb_table.remove(encode([k, 0, 0]), 0), Some(k));
        }
        let packed_slots = tomb_table.packed_slots_u32();
        for k in 18..24u32 {
            assert_eq!(
                gpu_probe_packed_table(&packed_slots, encode([k, 0, 0]), 0),
                Some(k as usize),
                "compacted GPU table must resolve surviving key {k}"
            );
        }

        // OOM guard (M2): hostile max_level=10 full-domain target_level=0 must reject cleanly.
        let hostile_dims = OctreeDims::new(Vec3::ZERO, 16.0, MAX_OCTREE_LEVEL).unwrap();
        let hostile_region =
            [RefinementRegion { min: Vec3::ZERO, max: Vec3::new(16.0, 16.0, 16.0), target_level: 0 }];
        assert!(matches!(
            OctreeGrid::from_regions(hostile_dims, &hostile_region, BalanceRule::Face, OctreeControl::None),
            Err(FluidError::InvalidDims(_))
        ));
        assert!(matches!(
            OctreeGrid::new_uniform(hostile_dims, 0, BalanceRule::Face, OctreeControl::None),
            Err(FluidError::InvalidDims(_))
        ));
        let mut root_hostile = OctreeGrid::new_root(hostile_dims, BalanceRule::Face, OctreeControl::None);
        assert!(matches!(root_hostile.refine_where(|_, _| true), Err(FluidError::InvalidDims(_))));
        assert_eq!(root_hostile.leaf_count(), 1, "failed refine_where must leave tree unchanged");
        // prolong_selected rejects counts above the leaf cap before allocating.
        let small_dims = OctreeDims::new(Vec3::ZERO, 4.0, 3).unwrap();
        let small_u = OctreeGrid::new_uniform(small_dims, 1, BalanceRule::Face, OctreeControl::None).unwrap();
        assert!(matches!(
            small_u.prolong_selected_with_limit(
                &vec![1.0; small_u.leaf_count()],
                &vec![true; small_u.leaf_count()],
                100
            ),
            Err(FluidError::InvalidDims(_))
        ));
    }

    #[test]
    fn oc2_conservative_restriction_and_regrid_mass_conservation() {
        let dims = OctreeDims::new(Vec3::new(0.0, 0.0, 0.0), 4.0, 4).unwrap();
        let base = OctreeGrid::new_uniform(dims, 1, BalanceRule::Corner, OctreeControl::None).unwrap();
        let regions = graded_test_regions(&dims);

        // Smooth + discontinuous + negative-anomaly field and fractional vol_frac mask.
        let init_field: Vec<f64> = base
            .leaves()
            .iter()
            .map(|l| {
                let c = l.centre(&dims);
                let step = if c.x < 1.8 { 3.5 } else { -1.2 };
                step + 0.4 * c.x - 0.25 * c.y + 0.7 * c.z + 0.3 * (c.x * c.y).sin()
            })
            .collect();
        let init_vf: Vec<f64> = base
            .leaves()
            .iter()
            .map(|l| {
                let c = l.centre(&dims);
                if (c - Vec3::new(2.0, 2.0, 2.0)).length() < 0.9 { 0.35 } else { 1.0 }
            })
            .collect();

        let init_mass = base.integrate_scalar(&init_field, None).unwrap();
        let init_vf_mass = base.integrate_scalar(&init_field, Some(&init_vf)).unwrap();

        // Multi-level refinement followed by repeated coarsening.
        let (refined, ref_field) = base
            .refine_with_field(&init_field, |l, d| {
                regions.iter().any(|r| l.level > r.target_level && r.intersects_leaf(l, d))
            })
            .unwrap();
        assert!(refined.check_balanced().is_ok());
        let ref_mass = refined.integrate_scalar(&ref_field, None).unwrap();
        assert!(
            rel_err(ref_mass, init_mass) < 1e-13,
            "refined mass err {:.3e}",
            rel_err(ref_mass, init_mass)
        );

        let CoarsenResult { grid: coarsened, field: coarse_field, .. } =
            refined.coarsen_where(&ref_field, None, |l, _| l.level < 3).unwrap();
        let coarse_mass = coarsened.integrate_scalar(&coarse_field, None).unwrap();
        assert!(
            rel_err(coarse_mass, init_mass) < 1e-13,
            "coarsened mass err {:.3e}",
            rel_err(coarse_mass, init_mass)
        );

        // Weighted vol_frac restriction preserves sum(vol_frac * V * field).
        let CoarsenResult { grid: vf_coarse_tree, field: vf_coarse_field, vol_frac: vf_coarse_mask } =
            base.coarsen_where(&init_field, Some(&init_vf), |_, _| true).unwrap();
        let vf_mass = vf_coarse_tree.integrate_scalar(&vf_coarse_field, vf_coarse_mask.as_deref()).unwrap();
        assert!(
            rel_err(vf_mass, init_vf_mass) < 1e-13,
            "vol_frac weighted restriction err {:.3e}",
            rel_err(vf_mass, init_vf_mass)
        );

        // Negative or non-finite vol_frac must be rejected cleanly.
        let mut bad_vf = init_vf.clone();
        bad_vf[0] = -0.1;
        assert!(matches!(
            base.integrate_scalar(&init_field, Some(&bad_vf)),
            Err(FluidError::InvalidParams(_))
        ));
        assert!(matches!(
            base.coarsen_where(&init_field, Some(&bad_vf), |_, _| true),
            Err(FluidError::InvalidParams(_))
        ));
        bad_vf[0] = f64::NAN;
        assert!(matches!(
            base.integrate_scalar(&init_field, Some(&bad_vf)),
            Err(FluidError::InvalidParams(_))
        ));

        // Paired failing control: NonConservativeFluxControl breaks integral conservation.
        let bad_base =
            OctreeGrid::new_uniform(dims, 1, BalanceRule::Face, OctreeControl::NonConservativeFluxControl)
                .unwrap();
        let CoarsenResult { grid: bad_coarse, field: bad_field, .. } =
            bad_base.coarsen_where(&init_field, None, |_, _| true).unwrap();
        let bad_mass = bad_coarse.integrate_scalar(&bad_field, None).unwrap();
        assert!(
            rel_err(bad_mass, init_mass) > 1e-2,
            "NonConservativeFluxControl must fail mass conservation, got err {:.3e}",
            rel_err(bad_mass, init_mass)
        );
        eprintln!(
            "OC2: refined_err={:.3e}, coarsened_err={:.3e}, vf_err={:.3e}, bad_ctrl_err={:.3e}",
            rel_err(ref_mass, init_mass),
            rel_err(coarse_mass, init_mass),
            rel_err(vf_mass, init_vf_mass),
            rel_err(bad_mass, init_mass)
        );
    }

    #[test]
    fn oc3_prolongation_averages_affine_exactness_and_monotonicity() {
        let dims = OctreeDims::new(Vec3::new(-1.0, 0.5, 2.0), 4.0, 4).unwrap();
        let pre_regions = vec![RefinementRegion::box_around(dims.origin + Vec3::new(0.9, 1.1, 1.4), 0.35, 1)];

        // Test on BOTH a graded tree (with coarse-fine T-junctions & boundaries) and a uniform tree.
        let graded =
            OctreeGrid::from_regions(dims, &pre_regions, BalanceRule::Face, OctreeControl::None).unwrap();
        let affine = |p: Vec3| 2.5 - 1.3 * p.x + 0.85 * p.y + 1.9 * p.z;
        let affine_field: Vec<f64> = graded.leaves().iter().map(|l| affine(l.centre(&dims))).collect();

        // Split a mix of interior, T-junction-adjacent, and domain-boundary leaves.
        let split_mask: Vec<bool> = graded
            .leaves()
            .iter()
            .enumerate()
            .map(|(idx, l)| l.level > 0 && (idx % 2 == 0 || l.coords()[0] == 0))
            .collect();
        let (prolonged, p_field) = graded.prolong_selected(&affine_field, &split_mask).unwrap();

        let mut max_affine_err = 0.0_f64;
        for (idx, &leaf) in prolonged.leaves().iter().enumerate() {
            let exact = affine(leaf.centre(&dims));
            max_affine_err = max_affine_err.max(rel_err(p_field[idx], exact));
        }
        assert!(max_affine_err < 1e-13, "affine reproduction error {max_affine_err:.3e} >= 1e-13");

        // Cell-average preservation on domain integral AND per-parent mean(8 children) == parent.
        let base_avg = graded.integrate_scalar(&affine_field, None).unwrap();
        let new_avg = prolonged.integrate_scalar(&p_field, None).unwrap();
        assert!(rel_err(new_avg, base_avg) < 1e-13, "integral err {:.3e}", rel_err(new_avg, base_avg));
        assert_per_parent_averages(&graded, &affine_field, &prolonged, &p_field, &split_mask);

        // Monotonicity on step discontinuities (axis-aligned, diagonal, spherical) across:
        // (1) uniform coarse tree, (2) [0, 8)^3 graded tree with boundary + T-junctions, and
        // (3) max_level = 1 and max_level = 2 restricted-step 2x2x2 grids.
        let step_cases: Vec<Box<dyn Fn(Vec3) -> f64>> =
            vec![
                Box::new(|p| if p.x < dims.origin.x + 2.0 { 5.0 } else { -2.0 }),
                Box::new(|p| if p.x + p.y + p.z < 5.2 { 1.0 } else { 0.0 }),
                Box::new(|p| {
                    if (p - (dims.origin + Vec3::new(2.0, 2.0, 2.0))).length() < 1.1 { 10.0 } else { 1.0 }
                }),
            ];
        let uniform_coarse =
            OctreeGrid::new_uniform(dims, 1, BalanceRule::Face, OctreeControl::None).unwrap();
        for step_fn in &step_cases {
            let step_vals: Vec<f64> =
                uniform_coarse.leaves().iter().map(|l| step_fn(l.centre(&dims))).collect();
            let lo = step_vals.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = step_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let all_split = vec![true; uniform_coarse.leaf_count()];
            let (finer, finer_vals) = uniform_coarse.prolong_selected(&step_vals, &all_split).unwrap();
            let f_lo = finer_vals.iter().copied().fold(f64::INFINITY, f64::min);
            let f_hi = finer_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(
                f_lo >= lo - 1e-13 && f_hi <= hi + 1e-13,
                "monotonicity violated: [{f_lo}, {f_hi}] outside [{lo}, {hi}]"
            );
            assert_per_parent_averages(&uniform_coarse, &step_vals, &finer, &finer_vals, &all_split);
            let m0 = uniform_coarse.integrate_scalar(&step_vals, None).unwrap();
            let m1 = finer.integrate_scalar(&finer_vals, None).unwrap();
            assert!(rel_err(m1, m0) < 1e-13);
        }

        // Graded [0, 8)^3 boundary + T-junction step monotonicity (including boundary-cell jumps).
        let graded_dims = OctreeDims::new(Vec3::ZERO, 8.0, 4).unwrap();
        let graded_step_tree = OctreeGrid::from_regions(
            graded_dims,
            &[
                RefinementRegion::box_around(Vec3::new(1.5, 1.5, 1.5), 1.0, 1),
                RefinementRegion::box_around(Vec3::new(6.2, 6.1, 6.0), 1.2, 1),
            ],
            BalanceRule::Face,
            OctreeControl::None,
        )
        .unwrap();
        let graded_steps: Vec<Box<dyn Fn(Vec3) -> f64>> = vec![
            Box::new(|p| if p.x < 1.5 { 1.0 } else { 0.0 }),
            Box::new(|p| if p.x < 4.0 { 1.0 } else { 0.0 }),
            Box::new(|p| if p.x + p.y + p.z < 6.5 { 1.0 } else { 0.0 }),
            Box::new(|p| if (p - Vec3::new(2.0, 2.0, 2.0)).length() < 2.2 { 1.0 } else { 0.0 }),
        ];
        for g_step in &graded_steps {
            let vals: Vec<f64> =
                graded_step_tree.leaves().iter().map(|l| g_step(l.centre(&graded_dims))).collect();
            let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mask: Vec<bool> = graded_step_tree.leaves().iter().map(|l| l.level > 0).collect();
            let (finer, f_vals) = graded_step_tree.prolong_selected(&vals, &mask).unwrap();
            let f_lo = f_vals.iter().copied().fold(f64::INFINITY, f64::min);
            let f_hi = f_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(
                f_lo >= lo - 1e-13 && f_hi <= hi + 1e-13,
                "graded boundary/T-junction monotonicity violated: [{f_lo}, {f_hi}] outside [{lo}, {hi}]"
            );
            assert_per_parent_averages(&graded_step_tree, &vals, &finer, &f_vals, &mask);
        }

        // max_level = 1 root split & max_level = 2 (2x2x2) restricted-step monotonicity.
        let m1_dims = OctreeDims::new(Vec3::ZERO, 2.0, 1).unwrap();
        let m1_root = OctreeGrid::new_root(m1_dims, BalanceRule::Face, OctreeControl::None);
        let (m1_fine, m1_vals) = m1_root.prolong_selected(&[3.25], &[true]).unwrap();
        assert_eq!(m1_fine.leaf_count(), 8);
        assert!(m1_vals.iter().all(|&v| (v - 3.25).abs() < 1e-13));

        let m2_dims = OctreeDims::new(Vec3::ZERO, 4.0, 2).unwrap();
        let m2_fine = OctreeGrid::new_uniform(m2_dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
        let m2_step: Vec<f64> =
            m2_fine.leaves().iter().map(|l| if l.centre(&m2_dims).x < 1.5 { 1.0 } else { 0.0 }).collect();
        let m2_coarse = m2_fine.coarsen_where(&m2_step, None, |_, _| true).unwrap();
        let (m2_reprolonged, m2_re_vals) = m2_coarse
            .grid
            .prolong_selected(&m2_coarse.field, &vec![true; m2_coarse.grid.leaf_count()])
            .unwrap();
        let c_lo = m2_coarse.field.iter().copied().fold(f64::INFINITY, f64::min);
        let c_hi = m2_coarse.field.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let r_lo = m2_re_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let r_hi = m2_re_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            r_lo >= c_lo - 1e-13 && r_hi <= c_hi + 1e-13,
            "2x2x2 restricted-step monotonicity violated: [{r_lo}, {r_hi}] outside [{c_lo}, {c_hi}]"
        );
        assert_per_parent_averages(
            &m2_coarse.grid,
            &m2_coarse.field,
            &m2_reprolonged,
            &m2_re_vals,
            &vec![true; m2_coarse.grid.leaf_count()],
        );

        // Paired failing control 1: PiecewiseConstantProlongControl fails affine-field exactness.
        let pwc = OctreeGrid::from_regions(
            dims,
            &pre_regions,
            BalanceRule::Face,
            OctreeControl::PiecewiseConstantProlongControl,
        )
        .unwrap();
        let pwc_field: Vec<f64> = pwc.leaves().iter().map(|l| affine(l.centre(&dims))).collect();
        let (_, pwc_prolonged) = pwc.prolong_selected(&pwc_field, &split_mask).unwrap();
        let mut pwc_max_err = 0.0_f64;
        for (idx, &leaf) in prolonged.leaves().iter().enumerate() {
            pwc_max_err = pwc_max_err.max(rel_err(pwc_prolonged[idx], affine(leaf.centre(&dims))));
        }
        assert!(pwc_max_err > 1e-2, "PiecewiseConstantProlongControl must fail affine test: {pwc_max_err}");

        // Paired failing control 2: UnclampedSlopeControl overshoots step discontinuity > 5%.
        let unclamped =
            OctreeGrid::new_uniform(dims, 1, BalanceRule::Face, OctreeControl::UnclampedSlopeControl)
                .unwrap();
        let step_vals: Vec<f64> = unclamped.leaves().iter().map(|l| step_cases[0](l.centre(&dims))).collect();
        let all_split = vec![true; unclamped.leaf_count()];
        let (_, unclamped_vals) = unclamped.prolong_selected(&step_vals, &all_split).unwrap();
        let u_lo = unclamped_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let u_hi = unclamped_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            u_hi > 5.0 + 0.05 * 7.0 || u_lo < -2.0 - 0.05 * 7.0,
            "UnclampedSlopeControl must overshoot step by >5%, got [{u_lo}, {u_hi}]"
        );
        eprintln!(
            "OC3: affine_err={max_affine_err:.3e}, avg_err={:.3e}, pwc_err={pwc_max_err:.3e}, unclamped_range=[{u_lo:.3}, {u_hi:.3}]",
            rel_err(new_avg, base_avg)
        );
    }

    #[test]
    fn oc4_staggered_t_junction_flux_matching_and_divergence_telescoping() {
        let dims = OctreeDims::new(Vec3::new(0.0, 0.0, 0.0), 8.0, 4).unwrap();
        let regions = graded_test_regions(&dims);
        let tree = OctreeGrid::from_regions(dims, &regions, BalanceRule::Face, OctreeControl::None).unwrap();
        let topo = tree.build_faces();
        assert!(!topo.t_junctions.is_empty(), "graded grid must have T-junctions");

        // Smooth non-trivial velocity field (nonzero on interior, zero normal velocity on sealed walls).
        let vel_fn = |p: Vec3, ax: FaceAxis| -> f64 {
            let x = p.x / dims.domain_size;
            let y = p.y / dims.domain_size;
            let z = p.z / dims.domain_size;
            match ax {
                FaceAxis::X => (x * std::f64::consts::PI).sin() * (0.4 + 2.4 * y - 1.8 * z),
                FaceAxis::Y => (y * std::f64::consts::PI).sin() * (0.2 - 2.1 * x + 1.9 * z),
                FaceAxis::Z => (z * std::f64::consts::PI).sin() * (0.9 + 1.7 * x - 2.2 * y),
            }
        };
        let mut face_vel: Vec<f64> = topo
            .faces
            .iter()
            .map(|f| match f.kind {
                FaceKind::BoundaryMin | FaceKind::BoundaryMax => 0.0,
                _ => vel_fn(f.centre, f.axis),
            })
            .collect();

        // Check coarse-fine flux matching across every T-junction.
        for (tj_idx, tj) in topo.t_junctions.iter().enumerate() {
            let c_flux = topo.t_junction_coarse_flux(tj_idx, &face_vel, OctreeControl::None);
            let f_sum: f64 = tj.fine_faces.iter().map(|&fi| face_vel[fi] * topo.faces[fi].area).sum();
            assert!(rel_err(f_sum, c_flux) < 1e-13, "T-junction flux mismatch");
        }

        // Prolongating a coarse face flux + transverse slope preserves sum(F_fine * A_fine) == F_coarse * A_coarse.
        let mut prolonged_vel = face_vel.clone();
        for (tj_idx, tj) in topo.t_junctions.iter().enumerate() {
            let c_val = 1.75 + 0.1 * (tj_idx as f64 % 5.0);
            topo.prolong_t_junction_flux(
                tj_idx,
                c_val,
                [0.4, -0.3],
                &dims,
                &mut prolonged_vel,
                OctreeControl::None,
            )
            .unwrap();
            let c_flux = c_val * tj.coarse_area;
            let f_sum: f64 = tj.fine_faces.iter().map(|&fi| prolonged_vel[fi] * topo.faces[fi].area).sum();
            assert!(rel_err(f_sum, c_flux) < 1e-13, "prolonged T-junction flux mismatch");
        }

        // Sealed-box total divergence telescoping: sum_i V_i * div_i == 0.
        let div = tree.compute_divergence(&topo, &face_vel).unwrap();
        let sum_v_div: f64 = tree.leaves().iter().enumerate().map(|(i, l)| l.volume(&dims) * div[i]).sum();
        assert!(sum_v_div.abs() < 1e-13, "sealed box sum(V*div) = {sum_v_div:.3e}");

        // Arbitrary subregion S (half-space + coarse+fine cells) with non-zero boundary velocities too.
        for (fi, f) in topo.faces.iter().enumerate() {
            if matches!(f.kind, FaceKind::BoundaryMin | FaceKind::BoundaryMax) {
                face_vel[fi] = 0.25 + 0.1 * f.centre.x - 0.05 * f.centre.y;
            }
        }
        let div_open = tree.compute_divergence(&topo, &face_vel).unwrap();
        let subset_mask: Vec<bool> = tree
            .leaves()
            .iter()
            .map(|l| {
                let c = l.centre(&dims);
                c.x < 4.5 && c.y < 5.5
            })
            .collect();
        let sum_sub: f64 = tree
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(i, _)| subset_mask[i])
            .map(|(i, l)| l.volume(&dims) * div_open[i])
            .sum();
        let bnd_flux = tree.subset_boundary_flux(&topo, &face_vel, &subset_mask).unwrap();
        assert!(
            rel_err(sum_sub, bnd_flux) < 1e-13,
            "subregion telescoping failed: sum_sub={sum_sub:.15e}, bnd_flux={bnd_flux:.15e}"
        );

        // Paired failing control: NonConservativeFluxControl breaks T-junction matching & telescoping.
        let mut worst_bad_tj_err = 0.0_f64;
        for (tj_idx, tj) in topo.t_junctions.iter().enumerate() {
            let bad_c_flux =
                topo.t_junction_coarse_flux(tj_idx, &face_vel, OctreeControl::NonConservativeFluxControl);
            let f_sum: f64 = tj.fine_faces.iter().map(|&fi| face_vel[fi] * topo.faces[fi].area).sum();
            worst_bad_tj_err = worst_bad_tj_err.max(rel_err(bad_c_flux, f_sum));
        }
        assert!(
            worst_bad_tj_err > 1e-2,
            "NonConservativeFluxControl must break T-junction flux matching, got {worst_bad_tj_err:.3e}"
        );

        let bad_tree = OctreeGrid::from_regions(
            dims,
            &regions,
            BalanceRule::Face,
            OctreeControl::NonConservativeFluxControl,
        )
        .unwrap();
        let bad_div = bad_tree.compute_divergence(&topo, &face_vel).unwrap();
        let bad_sub: f64 = bad_tree
            .leaves()
            .iter()
            .enumerate()
            .filter(|&(i, _)| subset_mask[i])
            .map(|(i, l)| l.volume(&dims) * bad_div[i])
            .sum();
        assert!(
            rel_err(bad_sub, bnd_flux) > 1e-2,
            "NonConservativeFluxControl must break divergence telescoping, err={:.3e}",
            rel_err(bad_sub, bnd_flux)
        );
        eprintln!(
            "OC4: t_junctions={}, sealed_sum_v_div={sum_v_div:.3e}, sub_err={:.3e}, bad_tj_err={worst_bad_tj_err:.3e}, bad_sub_err={:.3e}",
            topo.t_junctions.len(),
            rel_err(sum_sub, bnd_flux),
            rel_err(bad_sub, bnd_flux)
        );
    }

    #[test]
    fn oc5_uniform_mac_equivalence_and_packed_device_export() {
        let fluid_dims = FluidDims::new(8, 8, 8, 0.25, Vec3::new(-1.0, -1.0, 0.0)).unwrap();
        let mut mac =
            FluidGridF64::new(fluid_dims, FluidParams::default(), SolidMask::sealed_box(fluid_dims)).unwrap();
        mac.add_thermal_blob(Vec3::new(0.0, 0.0, 1.0), 0.65, 3.5);

        let (tree, theta_oct) =
            OctreeGrid::from_uniform_mac_theta(&mac, BalanceRule::Face, OctreeControl::None).unwrap();
        assert_eq!(tree.leaf_count(), fluid_dims.cell_count());
        assert!(rel_err(tree.integrate_scalar(&theta_oct, None).unwrap(), mac.scalar_mass()) < 1e-14);

        let (round_dims, round_theta) = tree.to_uniform_cell_field(&theta_oct).unwrap();
        assert_eq!(round_dims, fluid_dims);
        let max_diff =
            round_theta.iter().zip(mac.theta.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-14, "uniform MacGrid round-trip diff {max_diff:.3e}");
        eprintln!(
            "OC5: uniform_leaves={}, scalar_mass_err={:.3e}, max_diff={max_diff:.3e}",
            tree.leaf_count(),
            rel_err(tree.integrate_scalar(&theta_oct, None).unwrap(), mac.scalar_mass())
        );

        // Packed GPU export checks: finite f32 bounds, aligned Morton keys, GPU table parity,
        // and f32 round-trip.
        let packed = tree.export_packed_gpu();
        assert_eq!(packed.leaf_keys.len(), tree.leaf_count());
        assert_eq!(packed.leaf_bounds_f32.len(), tree.leaf_count());
        assert!(packed.leaf_bounds_f32.iter().all(|b| b.iter().all(|x| x.is_finite())));
        for (idx, (k, &leaf)) in packed.leaf_keys.iter().zip(tree.leaves().iter()).enumerate() {
            assert_eq!(k[0], leaf.key);
            assert_eq!(k[1], u32::from(leaf.level));
            assert_eq!(k[0], block(k[0], k[1] as u8), "Morton key must be aligned to level");
            assert_eq!(
                gpu_probe_packed_table(&packed.lookup_table_u32, leaf.key, leaf.level),
                Some(idx),
                "GPU packed lookup table mismatch at leaf {idx}"
            );
        }
        let f32_vals = OctreeGrid::field_to_f32(&theta_oct);
        assert_eq!(OctreeGrid::field_from_f32(&f32_vals).len(), theta_oct.len());

        // Control: coarsening one region breaks 1-to-1 uniform conversion.
        let coarsened = tree.coarsen_where(&theta_oct, None, |l, d| l.centre(d).x < 0.0).unwrap().grid;
        assert_ne!(coarsened.leaf_count(), fluid_dims.cell_count());
        assert!(coarsened.to_uniform_cell_field(&vec![0.0; coarsened.leaf_count()]).is_err());
    }

    cav_validate::case! {
        test: validation_octree_balance_transfers_and_flux_conservation,
        name: "fluid.octree_balance_transfers_and_flux_conservation",
        subsystem: "fluid",
        slice: "S9",
        reference: ClosedForm,
        against: "2:1 balanced octree volume partition, conservative minmod-linear prolongation/restriction, and T-junction flux telescoping (< 1e-13)",
        unit: Relative,
        tolerance: 1e-13,
        measure: {
            let dims = OctreeDims::new(Vec3::new(0.0, 0.0, 0.0), 8.0, 4).unwrap();
            let regions = graded_test_regions(&dims);
            let tree = OctreeGrid::from_regions(dims, &regions, BalanceRule::Corner, OctreeControl::None).unwrap();
            assert!(tree.check_balanced().is_ok());

            let vol_err = rel_err(tree.total_volume(), dims.domain_volume());

            let affine = |p: Vec3| 1.2 + 0.6 * p.x - 0.4 * p.y + 0.9 * p.z;
            let field: Vec<f64> = tree.leaves().iter().map(|l| affine(l.centre(&dims))).collect();
            let mass0 = tree.integrate_scalar(&field, None).unwrap();

            let split_mask: Vec<bool> = tree.leaves().iter().map(|l| l.level > 0).collect();
            let (finer, finer_field) = tree.prolong_selected(&field, &split_mask).unwrap();
            let mass1 = finer.integrate_scalar(&finer_field, None).unwrap();
            let mass_err = rel_err(mass1, mass0);

            let affine_err = finer
                .leaves()
                .iter()
                .enumerate()
                .map(|(i, l)| rel_err(finer_field[i], affine(l.centre(&dims))))
                .fold(0.0_f64, f64::max);

            let topo = tree.build_faces();
            let face_vel: Vec<f64> = topo
                .faces
                .iter()
                .map(|f| 0.5 + 1.5 * f.centre.x - 1.2 * f.centre.y + 0.9 * f.centre.z)
                .collect();
            let div = tree.compute_divergence(&topo, &face_vel).unwrap();
            let all_mask = vec![true; tree.leaf_count()];
            let sum_v_div: f64 = tree.leaves().iter().enumerate().map(|(i, l)| l.volume(&dims) * div[i]).sum();
            let bnd_flux = tree.subset_boundary_flux(&topo, &face_vel, &all_mask).unwrap();
            let div_err = rel_err(sum_v_div, bnd_flux);

            // Paired failing controls must fail.
            let bad_unbal =
                OctreeGrid::from_regions(dims, &regions, BalanceRule::Corner, OctreeControl::SkipBalanceControl)
                    .unwrap();
            assert!(bad_unbal.check_balanced().is_err());
            let bad_flux = OctreeGrid::from_regions(
                dims,
                &regions,
                BalanceRule::Corner,
                OctreeControl::NonConservativeFluxControl,
            )
            .unwrap();
            let bad_div = bad_flux.compute_divergence(&topo, &face_vel).unwrap();
            let bad_sum: f64 =
                bad_flux.leaves().iter().enumerate().map(|(i, l)| l.volume(&dims) * bad_div[i]).sum();
            assert!(rel_err(bad_sum, bnd_flux) > 1e-2);
            eprintln!(
                "validation_octree: vol_err={vol_err:.3e}, mass_err={mass_err:.3e}, affine_err={affine_err:.3e}, div_err={div_err:.3e}"
            );

            cav_validate::Measured::Error(vol_err.max(mass_err).max(affine_err).max(div_err))
        },
    }
}
