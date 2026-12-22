//! Procedural multi-species, multi-size voxel trees and spatial-hash forests (`Layer::Forest`).
//!
//! Each tree is evaluated purely from `(species, size, tree_seed)` in its local ground frame
//! `(lx, ly, lz)` with zero heap allocations per point query, zero `HashMap`s, zero `unsafe`,
//! and zero platform transcendentals (only IEEE-754 `+ − × ÷ √ floor ceil abs min max clamp`,
//! [`crate::trig::sin_cos_turns`], [`crate::cadence::keyed`], and [`crate::density::hash3`]).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::Vec3;
use crate::cadence::{STREAM_FOREST, keyed, unit};
use crate::density::{fade, hash3};
use crate::recipe::{CompiledExpr, Expr};
use crate::trig::sin_cos_turns;
use crate::voxel::Aabb;
use crate::voxel::shape::Cover;

/// Maximum forest density, trees per hectare (`1e-3 ..= 2500`, spacing >= `2.0 m`).
pub const MAX_FOREST_DENSITY_PER_HA: f64 = 2500.0;

/// Maximum number of species entries in one [`super::Layer::Forest`].
pub const MAX_FOREST_SPECIES: usize = 32;

/// Depth in metres that a trunk extends below the local ground point `z_ground` so trees on
/// slopes stay anchored into the terrain without floating.
const ROOT_EMBED_M: f64 = 0.35;

/// Minimum trunk/leader radius (metres) for saplings so axis-aligned single-sample voxelisation at
/// `0.35 m` pitch stays continuous (`0.35 * √2 / 2 ≈ 0.248 m < 0.27 m`) without bloating saplings.
const SAPLING_TRUNK_MIN_RADIUS_M: f64 = 0.27;

/// Minimum trunk/leader radius (metres) for mature/old-growth trees so axis-aligned single-sample
/// voxelisation stays continuous up to `0.50 m` pitch (`0.50 * √2 / 2 ≈ 0.354 m < 0.36 m`).
const MATURE_TRUNK_MIN_RADIUS_M: f64 = 0.36;

#[inline]
const fn trunk_min_radius(size: TreeSize) -> f64 {
    match size {
        TreeSize::Sapling => SAPLING_TRUNK_MIN_RADIUS_M,
        TreeSize::Medium | TreeSize::OldGrowth => MATURE_TRUNK_MIN_RADIUS_M,
    }
}

/// Golden angle in turns (`137.507764° / 360°`), used for phyllotactic branch placement.
const GOLDEN_ANGLE_TURNS: f64 = 0.381_966_011_250_105_15;

/// Salt mixed into canopy clump hashing.
const CANOPY_HASH_SALT: u64 = 0x666f_7265_7374_6361;

/// Seven tree species covering temperate broadleaf, boreal conifer, and Mediterranean biomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TreeSpecies {
    /// English oak (*Quercus robur*): wide crooked scaffold limbs and a broad multi-lobed dome.
    Oak,
    /// Norway spruce (*Picea abies*): straight central leader with drooping whorls and conical spire.
    NorwaySpruce,
    /// Mediterranean cypress (*Cupressus sempervirens*): narrow flame-shaped columnar conifer.
    MediterraneanCypress,
    /// Olive (*Olea europaea*): short gnarled trunk and airy spreading silvery-green canopy.
    Olive,
    /// Weeping willow (*Salix babylonica*): arching boughs with long vertical pendulous curtains.
    WeepingWillow,
    /// Silver birch (*Betula pendula*): slender white bole with ascending limbs and airy oval crown.
    Birch,
    /// Scots pine (*Pinus sylvestris*): tall self-pruned trunk and flat-topped umbrella upper crown.
    ScotsPine,
}

/// Every [`TreeSpecies`], in canonical tag order.
pub const ALL_TREE_SPECIES: [TreeSpecies; 7] = [
    TreeSpecies::Oak,
    TreeSpecies::NorwaySpruce,
    TreeSpecies::MediterraneanCypress,
    TreeSpecies::Olive,
    TreeSpecies::WeepingWillow,
    TreeSpecies::Birch,
    TreeSpecies::ScotsPine,
];

impl TreeSpecies {
    /// Canonical one-byte tag in a recipe's binary form.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Oak => 0,
            Self::NorwaySpruce => 1,
            Self::MediterraneanCypress => 2,
            Self::Olive => 3,
            Self::WeepingWillow => 4,
            Self::Birch => 5,
            Self::ScotsPine => 6,
        }
    }

    /// Species for binary tag `tag`, or `None`.
    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        Some(match tag {
            0 => Self::Oak,
            1 => Self::NorwaySpruce,
            2 => Self::MediterraneanCypress,
            3 => Self::Olive,
            4 => Self::WeepingWillow,
            5 => Self::Birch,
            6 => Self::ScotsPine,
            _ => return None,
        })
    }

    /// Human-readable species name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Oak => "oak",
            Self::NorwaySpruce => "norway_spruce",
            Self::MediterraneanCypress => "mediterranean_cypress",
            Self::Olive => "olive",
            Self::WeepingWillow => "weeping_willow",
            Self::Birch => "birch",
            Self::ScotsPine => "scots_pine",
        }
    }
}

/// Tree maturity / size class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TreeSize {
    /// Young juvenile tree (5–6.5 m tall except dwarf olive saplings).
    Sapling,
    /// Mature adult specimen.
    Medium,
    /// Large veteran / old-growth specimen with broad trunk and wide crown.
    OldGrowth,
}

/// Every [`TreeSize`], in canonical tag order.
pub const ALL_TREE_SIZES: [TreeSize; 3] = [TreeSize::Sapling, TreeSize::Medium, TreeSize::OldGrowth];

impl TreeSize {
    /// Canonical one-byte tag in a recipe's binary form.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Sapling => 0,
            Self::Medium => 1,
            Self::OldGrowth => 2,
        }
    }

    /// Size class for binary tag `tag`, or `None`.
    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        Some(match tag {
            0 => Self::Sapling,
            1 => Self::Medium,
            2 => Self::OldGrowth,
            _ => return None,
        })
    }

    /// Index into `[Sapling, Medium, OldGrowth]`.
    #[must_use]
    pub const fn index(self) -> usize {
        self.tag() as usize
    }

    /// Human-readable size name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sapling => "sapling",
            Self::Medium => "medium",
            Self::OldGrowth => "old_growth",
        }
    }
}

/// One species entry in a [`super::Layer::Forest`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForestSpecies {
    /// Tree species to place.
    pub species: TreeSpecies,
    /// Optional fixed size class; when `None`, sampled from the forest's `size_weights`.
    pub size: Option<TreeSize>,
    /// Relative probability weight (`>= 0`, sum across entries must be positive).
    pub weight: f64,
}

#[derive(Clone, Copy, Debug)]
enum CrownShape {
    BroadDome,
    Conical,
    ColumnarFlame,
    GnarledSpreading,
    WeepingCurtain,
    OvalOpen,
    Umbrella,
}

#[derive(Clone, Copy, Debug)]
struct SpeciesAllometry {
    height_m: f64,
    trunk_base_r: f64,
    trunk_top_r: f64,
    leader_frac: f64,
    crown_base_frac: f64,
    crown_radius_m: f64,
    trunk_meander_frac: f64,
    branch_count: usize,
    branch_incl_turns: f64,
    branch_droop: f64,
    fork_order2: bool,
    crown_shape: CrownShape,
}

const fn allometry(species: TreeSpecies, size: TreeSize) -> SpeciesAllometry {
    match (species, size) {
        // Oak: flared root-buttressed bole, stout crooked boughs + forks, distinct sub-crowns.
        (TreeSpecies::Oak, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 6.0,
            trunk_base_r: 0.12,
            trunk_top_r: 0.04,
            leader_frac: 0.78,
            crown_base_frac: 0.36,
            crown_radius_m: 1.9,
            trunk_meander_frac: 0.045,
            branch_count: 5,
            branch_incl_turns: 0.18,
            branch_droop: 0.06,
            fork_order2: true,
            crown_shape: CrownShape::BroadDome,
        },
        (TreeSpecies::Oak, TreeSize::Medium) => SpeciesAllometry {
            height_m: 18.0,
            trunk_base_r: 0.34,
            trunk_top_r: 0.10,
            leader_frac: 0.72,
            crown_base_frac: 0.34,
            crown_radius_m: 6.0,
            trunk_meander_frac: 0.06,
            branch_count: 6,
            branch_incl_turns: 0.20,
            branch_droop: 0.10,
            fork_order2: true,
            crown_shape: CrownShape::BroadDome,
        },
        (TreeSpecies::Oak, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 25.0,
            trunk_base_r: 0.66,
            trunk_top_r: 0.14,
            leader_frac: 0.68,
            crown_base_frac: 0.32,
            crown_radius_m: 8.8,
            trunk_meander_frac: 0.07,
            branch_count: 6,
            branch_incl_turns: 0.22,
            branch_droop: 0.14,
            fork_order2: true,
            crown_shape: CrownShape::BroadDome,
        },
        // NorwaySpruce: sweeping drooping tiered whorls flowing continuously into conical spire apex.
        (TreeSpecies::NorwaySpruce, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 6.0,
            trunk_base_r: 0.10,
            trunk_top_r: 0.03,
            leader_frac: 0.90,
            crown_base_frac: 0.20,
            crown_radius_m: 1.4,
            trunk_meander_frac: 0.0,
            branch_count: 15,
            branch_incl_turns: 0.21,
            branch_droop: 0.14,
            fork_order2: false,
            crown_shape: CrownShape::Conical,
        },
        (TreeSpecies::NorwaySpruce, TreeSize::Medium) => SpeciesAllometry {
            height_m: 22.0,
            trunk_base_r: 0.26,
            trunk_top_r: 0.10,
            leader_frac: 0.91,
            crown_base_frac: 0.22,
            crown_radius_m: 3.5,
            trunk_meander_frac: 0.0,
            branch_count: 24,
            branch_incl_turns: 0.22,
            branch_droop: 0.22,
            fork_order2: false,
            crown_shape: CrownShape::Conical,
        },
        (TreeSpecies::NorwaySpruce, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 34.0,
            trunk_base_r: 0.44,
            trunk_top_r: 0.11,
            leader_frac: 0.91,
            crown_base_frac: 0.24,
            crown_radius_m: 4.8,
            trunk_meander_frac: 0.0,
            branch_count: 32,
            branch_incl_turns: 0.22,
            branch_droop: 0.26,
            fork_order2: false,
            crown_shape: CrownShape::Conical,
        },
        // MediterraneanCypress: tall slender tapering flame with ruffled vertical foliage tufts.
        (TreeSpecies::MediterraneanCypress, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 5.0,
            trunk_base_r: 0.08,
            trunk_top_r: 0.03,
            leader_frac: 0.85,
            crown_base_frac: 0.12,
            crown_radius_m: 0.58,
            trunk_meander_frac: 0.01,
            branch_count: 6,
            branch_incl_turns: 0.04,
            branch_droop: -0.05,
            fork_order2: false,
            crown_shape: CrownShape::ColumnarFlame,
        },
        (TreeSpecies::MediterraneanCypress, TreeSize::Medium) => SpeciesAllometry {
            height_m: 16.0,
            trunk_base_r: 0.19,
            trunk_top_r: 0.10,
            leader_frac: 0.88,
            crown_base_frac: 0.14,
            crown_radius_m: 1.20,
            trunk_meander_frac: 0.012,
            branch_count: 10,
            branch_incl_turns: 0.04,
            branch_droop: -0.08,
            fork_order2: false,
            crown_shape: CrownShape::ColumnarFlame,
        },
        (TreeSpecies::MediterraneanCypress, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 24.0,
            trunk_base_r: 0.35,
            trunk_top_r: 0.11,
            leader_frac: 0.88,
            crown_base_frac: 0.15,
            crown_radius_m: 1.70,
            trunk_meander_frac: 0.015,
            branch_count: 12,
            branch_incl_turns: 0.04,
            branch_droop: -0.10,
            fork_order2: false,
            crown_shape: CrownShape::ColumnarFlame,
        },
        // Olive: short gnarled twisted trunk splitting low into airy crooked limbs + soft leaf pads.
        (TreeSpecies::Olive, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 3.4,
            trunk_base_r: 0.11,
            trunk_top_r: 0.04,
            leader_frac: 0.62,
            crown_base_frac: 0.32,
            crown_radius_m: 1.25,
            trunk_meander_frac: 0.08,
            branch_count: 5,
            branch_incl_turns: 0.17,
            branch_droop: 0.04,
            fork_order2: true,
            crown_shape: CrownShape::GnarledSpreading,
        },
        (TreeSpecies::Olive, TreeSize::Medium) => SpeciesAllometry {
            height_m: 6.5,
            trunk_base_r: 0.27,
            trunk_top_r: 0.10,
            leader_frac: 0.60,
            crown_base_frac: 0.28,
            crown_radius_m: 3.2,
            trunk_meander_frac: 0.10,
            branch_count: 5,
            branch_incl_turns: 0.19,
            branch_droop: 0.06,
            fork_order2: true,
            crown_shape: CrownShape::GnarledSpreading,
        },
        (TreeSpecies::Olive, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 9.5,
            trunk_base_r: 0.54,
            trunk_top_r: 0.12,
            leader_frac: 0.56,
            crown_base_frac: 0.25,
            crown_radius_m: 4.6,
            trunk_meander_frac: 0.11,
            branch_count: 6,
            branch_incl_turns: 0.21,
            branch_droop: 0.08,
            fork_order2: true,
            crown_shape: CrownShape::GnarledSpreading,
        },
        // WeepingWillow: thick short trunk, arching boughs, long vertical weeping curtains.
        (TreeSpecies::WeepingWillow, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 5.0,
            trunk_base_r: 0.11,
            trunk_top_r: 0.04,
            leader_frac: 0.72,
            crown_base_frac: 0.34,
            crown_radius_m: 1.7,
            trunk_meander_frac: 0.04,
            branch_count: 6,
            branch_incl_turns: 0.15,
            branch_droop: 0.45,
            fork_order2: true,
            crown_shape: CrownShape::WeepingCurtain,
        },
        (TreeSpecies::WeepingWillow, TreeSize::Medium) => SpeciesAllometry {
            height_m: 13.0,
            trunk_base_r: 0.28,
            trunk_top_r: 0.10,
            leader_frac: 0.70,
            crown_base_frac: 0.28,
            crown_radius_m: 5.0,
            trunk_meander_frac: 0.05,
            branch_count: 8,
            branch_incl_turns: 0.16,
            branch_droop: 0.55,
            fork_order2: true,
            crown_shape: CrownShape::WeepingCurtain,
        },
        (TreeSpecies::WeepingWillow, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 17.0,
            trunk_base_r: 0.46,
            trunk_top_r: 0.11,
            leader_frac: 0.68,
            crown_base_frac: 0.25,
            crown_radius_m: 6.8,
            trunk_meander_frac: 0.06,
            branch_count: 10,
            branch_incl_turns: 0.17,
            branch_droop: 0.65,
            fork_order2: true,
            crown_shape: CrownShape::WeepingCurtain,
        },
        // Birch: slender clean stem, acute ascending branches, airy oval crown.
        (TreeSpecies::Birch, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 6.0,
            trunk_base_r: 0.07,
            trunk_top_r: 0.025,
            leader_frac: 0.88,
            crown_base_frac: 0.42,
            crown_radius_m: 1.1,
            trunk_meander_frac: 0.025,
            branch_count: 6,
            branch_incl_turns: 0.10,
            branch_droop: 0.10,
            fork_order2: true,
            crown_shape: CrownShape::OvalOpen,
        },
        (TreeSpecies::Birch, TreeSize::Medium) => SpeciesAllometry {
            height_m: 16.0,
            trunk_base_r: 0.17,
            trunk_top_r: 0.10,
            leader_frac: 0.86,
            crown_base_frac: 0.45,
            crown_radius_m: 3.0,
            trunk_meander_frac: 0.03,
            branch_count: 8,
            branch_incl_turns: 0.10,
            branch_droop: 0.15,
            fork_order2: true,
            crown_shape: CrownShape::OvalOpen,
        },
        (TreeSpecies::Birch, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 22.0,
            trunk_base_r: 0.29,
            trunk_top_r: 0.11,
            leader_frac: 0.85,
            crown_base_frac: 0.48,
            crown_radius_m: 4.2,
            trunk_meander_frac: 0.035,
            branch_count: 10,
            branch_incl_turns: 0.11,
            branch_droop: 0.18,
            fork_order2: true,
            crown_shape: CrownShape::OvalOpen,
        },
        // ScotsPine: tall slightly sinuous trunk bare lower 55-65%, twisting upper umbrella limbs.
        (TreeSpecies::ScotsPine, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 5.5,
            trunk_base_r: 0.09,
            trunk_top_r: 0.03,
            leader_frac: 0.90,
            crown_base_frac: 0.54,
            crown_radius_m: 1.4,
            trunk_meander_frac: 0.035,
            branch_count: 5,
            branch_incl_turns: 0.16,
            branch_droop: 0.02,
            fork_order2: false,
            crown_shape: CrownShape::Umbrella,
        },
        (TreeSpecies::ScotsPine, TreeSize::Medium) => SpeciesAllometry {
            height_m: 20.0,
            trunk_base_r: 0.23,
            trunk_top_r: 0.10,
            leader_frac: 0.88,
            crown_base_frac: 0.58,
            crown_radius_m: 3.8,
            trunk_meander_frac: 0.045,
            branch_count: 6,
            branch_incl_turns: 0.18,
            branch_droop: 0.03,
            fork_order2: true,
            crown_shape: CrownShape::Umbrella,
        },
        (TreeSpecies::ScotsPine, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 28.0,
            trunk_base_r: 0.38,
            trunk_top_r: 0.11,
            leader_frac: 0.86,
            crown_base_frac: 0.62,
            crown_radius_m: 5.2,
            trunk_meander_frac: 0.055,
            branch_count: 7,
            branch_incl_turns: 0.19,
            branch_droop: 0.04,
            fork_order2: true,
            crown_shape: CrownShape::Umbrella,
        },
    }
}

/// Tone depth classification for multi-tone canopy foliage (`Shade`, `Mid`, `Tip`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FoliageTone {
    Shade,
    Mid,
    Tip,
}

static NEXT_FOREST_ID: AtomicU64 = AtomicU64::new(1);

/// Precomputed forest evaluator stored inside [`super::LayerSolid`] (for bounds/cover/contains).
#[derive(Clone, Debug)]
pub(crate) struct ForestEvaluator {
    forest_id: u64,
    lo: [f64; 2],
    hi: [f64; 2],
    surface: Expr,
    surface_compiled: Arc<CompiledExpr>,
    density_per_ha: f64,
    min_elevation: f64,
    max_elevation: f64,
    max_slope: f64,
    size_weights: [f64; 3],
    species: Vec<ForestSpecies>,
    surface_seed: u64,
    seed: u64,
    foliage_shade_material: Option<u8>,
    foliage_tip_material: Option<u8>,
    cell_m: f64,
    max_r: f64,
    max_h: f64,
    z_base_lo: f64,
    z_base_hi: f64,
    has_valid_z: bool,
    cache: Arc<OnceLock<Option<TreeCache>>>,
}

impl PartialEq for ForestEvaluator {
    fn eq(&self, other: &Self) -> bool {
        self.lo == other.lo
            && self.hi == other.hi
            && self.surface == other.surface
            && self.density_per_ha == other.density_per_ha
            && self.min_elevation == other.min_elevation
            && self.max_elevation == other.max_elevation
            && self.max_slope == other.max_slope
            && self.size_weights == other.size_weights
            && self.species == other.species
            && self.surface_seed == other.surface_seed
            && self.seed == other.seed
            && self.foliage_shade_material == other.foliage_shade_material
            && self.foliage_tip_material == other.foliage_tip_material
    }
}

/// Maximum number of forest grid cells cached in memory by [`TreeCache`].
const MAX_CACHED_FOREST_CELLS: i128 = 65_536;

#[derive(Clone, Copy, Debug)]
struct WoodCapsule {
    a: [f64; 3],
    r_a: f64,
    b: [f64; 3],
    r_b: f64,
    min: [f64; 3],
    max: [f64; 3],
}

impl WoodCapsule {
    fn new(a: [f64; 3], r_a: f64, b: [f64; 3], r_b: f64) -> Self {
        let pad = r_a.max(r_b) + 1.0e-9;
        Self {
            a,
            r_a,
            b,
            r_b,
            min: [a[0].min(b[0]) - pad, a[1].min(b[1]) - pad, a[2].min(b[2]) - pad],
            max: [a[0].max(b[0]) + pad, a[1].max(b[1]) + pad, a[2].max(b[2]) + pad],
        }
    }

    #[inline]
    fn contains(&self, p: [f64; 3]) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
            && p[2] >= self.min[2]
            && p[2] <= self.max[2]
            && in_tapered_capsule(p, self.a, self.r_a, self.b, self.r_b)
    }
}

#[derive(Clone, Copy, Debug)]
struct CachedBough {
    c: [f64; 3],
    r: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
struct CachedBranchBoughs {
    min: [f64; 3],
    max: [f64; 3],
    start: usize,
    len: usize,
}

#[derive(Clone, Debug)]
struct CachedTree {
    tx: f64,
    ty: f64,
    z_ground: f64,
    height: f64,
    h_cb: f64,
    crown_pad_z: f64,
    max_r: f64,
    noise_seed: u64,
    wavelength: f64,
    amp: f64,
    wood_min: [f64; 3],
    wood_max: [f64; 3],
    foliage_min: [f64; 3],
    foliage_max: [f64; 3],
    buttress_count: usize,
    buttresses: [WoodCapsule; 4],
    stem: [WoodCapsule; 5],
    branch_wood: Vec<WoodCapsule>,
    apex_count: usize,
    apex_boughs: [CachedBough; 2],
    branch_boughs: Vec<CachedBranchBoughs>,
    boughs: Vec<CachedBough>,
}

#[derive(Clone, Debug)]
struct TreeCache {
    trees: Vec<CachedTree>,
    origin_x: f64,
    origin_y: f64,
    inv_tile: f64,
    nx: usize,
    ny: usize,
    tiles: Vec<Vec<usize>>,
    tile_z: Vec<(f64, f64)>,
}

fn union_box(min: &mut [f64; 3], max: &mut [f64; 3], lo: [f64; 3], hi: [f64; 3]) {
    for axis in 0..3 {
        min[axis] = min[axis].min(lo[axis]);
        max[axis] = max[axis].max(hi[axis]);
    }
}

impl CachedTree {
    fn from_instance(inst: &TreeInstance) -> Self {
        let mut wood_min = [f64::INFINITY; 3];
        let mut wood_max = [f64::NEG_INFINITY; 3];
        let mut foliage_min = [f64::INFINITY; 3];
        let mut foliage_max = [f64::NEG_INFINITY; 3];

        let h = inst.height;

        // 0. Root buttresses.
        let (buttress_count, buttresses) = inst.buttress_capsules();
        for cap in &buttresses[..buttress_count] {
            union_box(&mut wood_min, &mut wood_max, cap.min, cap.max);
        }

        // 1. Stem segments.
        let dummy = WoodCapsule::new([0.0; 3], 0.0, [0.0; 3], 0.0);
        let mut stem = [dummy; 5];
        let mut prev = inst.stem_point(0.0);
        for (s, slot) in stem.iter_mut().enumerate() {
            let cur = inst.stem_point((s + 1) as f64 / 5.0);
            let cap = WoodCapsule::new(prev.0, prev.1, cur.0, cur.1);
            union_box(&mut wood_min, &mut wood_max, cap.min, cap.max);
            *slot = cap;
            prev = cur;
        }

        // 2. Foliage config + leader apex boughs.
        let noise_seed = inst.tree_seed ^ CANOPY_HASH_SALT;
        let is_flame = matches!(inst.allom.crown_shape, CrownShape::ColumnarFlame);
        let wavelength = if is_flame {
            (0.65 + 0.10 * inst.height_scale).clamp(0.5, 1.5)
        } else {
            (0.90 + 0.15 * inst.height_scale).clamp(0.5, 2.0)
        };
        let amp = if is_flame { 0.26 } else { 0.18 };
        let h_cb = h * inst.allom.crown_base_frac;
        let (apex_count, apex_boughs) = inst.apex_boughs();
        let pad_scale = 1.0 + amp + 1.0e-9;
        for bough in &apex_boughs[..apex_count] {
            union_box(
                &mut foliage_min,
                &mut foliage_max,
                [
                    bough.c[0] - bough.r[0] * pad_scale,
                    bough.c[1] - bough.r[1] * pad_scale,
                    bough.c[2] - bough.r[2] * pad_scale,
                ],
                [
                    bough.c[0] + bough.r[0] * pad_scale,
                    bough.c[1] + bough.r[1] * pad_scale,
                    bough.c[2] + bough.r[2] * pad_scale,
                ],
            );
        }

        // 3. Branches: wood capsules & boughs.
        let mut branch_wood = Vec::with_capacity(inst.allom.branch_count * 4);
        let mut branch_boughs = Vec::with_capacity(inst.allom.branch_count);
        let mut boughs = Vec::with_capacity(inst.allom.branch_count * 5);

        for k in 0..inst.allom.branch_count {
            let bf = inst.branch_frame(k);
            let (br_collar, br_r0, br_r1, br_r2) = branch_wood_radii(bf.stem_r, inst.size);
            let collar_p = lerp3(bf.base_p, bf.mid_p, 0.25);

            for cap in [
                WoodCapsule::new(bf.base_p, br_collar, collar_p, br_r0),
                WoodCapsule::new(collar_p, br_r0, bf.mid_p, br_r1),
                WoodCapsule::new(bf.mid_p, br_r1, bf.tip_p, br_r2),
            ] {
                union_box(&mut wood_min, &mut wood_max, cap.min, cap.max);
                branch_wood.push(cap);
            }
            if let Some(fork_tip) = bf.fork_tip {
                let cap =
                    WoodCapsule::new(bf.mid_p, (br_r1 * 0.88).max(0.18), fork_tip, (br_r2 * 0.90).max(0.18));
                union_box(&mut wood_min, &mut wood_max, cap.min, cap.max);
                branch_wood.push(cap);
            }

            let r = inst.bough_radii(bf.len, bf.u);
            let pad_xy = r[0].max(r[1]) * (1.0 + amp) + 0.05;
            let pad_z = r[2] * (1.0 + amp) + 0.05;
            let (c0, c1, c2) = inst.branch_bough_centers(&bf);

            let curtain_drop = if matches!(inst.allom.crown_shape, CrownShape::WeepingCurtain) {
                (0.45 * h).max(pad_z)
            } else {
                0.0
            };
            let min_b = [
                c0[0].min(c1[0]).min(c2[0]).min(bf.fork_tip.map_or(c2[0], |f| f[0])) - pad_xy,
                c0[1].min(c1[1]).min(c2[1]).min(bf.fork_tip.map_or(c2[1], |f| f[1])) - pad_xy,
                c0[2].min(c1[2]).min(c2[2]).min(bf.fork_tip.map_or(c2[2], |f| f[2])) - pad_z - curtain_drop,
            ];
            let max_b = [
                c0[0].max(c1[0]).max(c2[0]).max(bf.fork_tip.map_or(c2[0], |f| f[0])) + pad_xy,
                c0[1].max(c1[1]).max(c2[1]).max(bf.fork_tip.map_or(c2[1], |f| f[1])) + pad_xy,
                c0[2].max(c1[2]).max(c2[2]).max(bf.fork_tip.map_or(c2[2], |f| f[2])) + pad_z,
            ];
            union_box(&mut foliage_min, &mut foliage_max, min_b, max_b);

            let start = boughs.len();
            boughs.push(CachedBough { c: c0, r: [r[0] * 0.88, r[1] * 0.88, r[2] * 0.88] });
            boughs.push(CachedBough { c: c1, r });
            if matches!(inst.allom.crown_shape, CrownShape::Conical) {
                boughs.push(CachedBough { c: lerp3(bf.mid_p, bf.tip_p, 0.5), r });
            }
            boughs.push(CachedBough { c: c2, r });
            if let Some(fork_tip) = bf.fork_tip {
                boughs.push(CachedBough { c: fork_tip, r: [r[0] * 0.90, r[1] * 0.90, r[2] * 0.90] });
            }
            if matches!(inst.allom.crown_shape, CrownShape::WeepingCurtain) {
                let crz = (r[2] * 1.15).max(0.65);
                let cr = [(r[0] * 0.60).max(0.46), (r[1] * 0.60).max(0.46), crz];
                let z_bot = (0.22 * h + crz * 1.26).max(0.35 + crz * 1.26);
                for anchor in [bf.tip_p, bf.fork_tip.unwrap_or(bf.tip_p)] {
                    if anchor[2] > z_bot {
                        let span = anchor[2] - z_bot;
                        let step = (crz * 1.10).max(0.55);
                        let count = ((span / step).ceil() as usize).clamp(1, 5);
                        for s in 1..=count {
                            let cz = (anchor[2] - s as f64 * (span / count as f64)).max(z_bot);
                            boughs.push(CachedBough { c: [anchor[0], anchor[1], cz], r: cr });
                        }
                    }
                    if bf.fork_tip.is_none() {
                        break;
                    }
                }
            }
            branch_boughs.push(CachedBranchBoughs {
                min: min_b,
                max: max_b,
                start,
                len: boughs.len() - start,
            });
        }

        wood_min[2] = wood_min[2].max(-ROOT_EMBED_M);
        wood_max[2] = wood_max[2].min(h + 0.5);
        foliage_min[2] = foliage_min[2].max(0.0);
        foliage_max[2] = foliage_max[2].min(h + inst.crown_pad_z);

        Self {
            tx: inst.tx,
            ty: inst.ty,
            z_ground: inst.z_ground,
            height: inst.height,
            h_cb,
            crown_pad_z: inst.crown_pad_z,
            max_r: inst.max_r,
            noise_seed,
            wavelength,
            amp,
            wood_min,
            wood_max,
            foliage_min,
            foliage_max,
            buttress_count,
            buttresses,
            stem,
            branch_wood,
            apex_count,
            apex_boughs,
            branch_boughs,
            boughs,
        }
    }

    #[inline]
    fn contains_wood(&self, lx: f64, ly: f64, lz: f64) -> bool {
        if lz < -ROOT_EMBED_M
            || lz > self.height + 0.5
            || lx < self.wood_min[0]
            || lx > self.wood_max[0]
            || ly < self.wood_min[1]
            || ly > self.wood_max[1]
            || lz < self.wood_min[2]
            || lz > self.wood_max[2]
        {
            return false;
        }
        let p = [lx, ly, lz];
        if (-ROOT_EMBED_M..=1.35).contains(&lz) {
            for b in &self.buttresses[..self.buttress_count] {
                if b.contains(p) {
                    return true;
                }
            }
        }
        for s in &self.stem {
            if s.contains(p) {
                return true;
            }
        }
        if lz < 0.0 || lz > self.height + 0.5 {
            return false;
        }
        for c in &self.branch_wood {
            if c.contains(p) {
                return true;
            }
        }
        false
    }

    #[inline]
    fn contains_foliage_hit(&self, lx: f64, ly: f64, lz: f64) -> bool {
        if lz < 0.0
            || lz > self.height + self.crown_pad_z
            || lx * lx + ly * ly > self.max_r * self.max_r
            || lx < self.foliage_min[0]
            || lx > self.foliage_max[0]
            || ly < self.foliage_min[1]
            || ly > self.foliage_max[1]
            || lz < self.foliage_min[2]
            || lz > self.foliage_max[2]
        {
            return false;
        }
        let p = [lx, ly, lz];
        for b in &self.apex_boughs[..self.apex_count] {
            if in_noisy_bough_hit(p, b.c, b.r, self.wavelength, self.amp, self.noise_seed) {
                return true;
            }
        }
        for br in &self.branch_boughs {
            if lx < br.min[0]
                || lx > br.max[0]
                || ly < br.min[1]
                || ly > br.max[1]
                || lz < br.min[2]
                || lz > br.max[2]
            {
                continue;
            }
            for b in &self.boughs[br.start..br.start + br.len] {
                if in_noisy_bough_hit(p, b.c, b.r, self.wavelength, self.amp, self.noise_seed) {
                    return true;
                }
            }
        }
        false
    }

    fn foliage_tone(&self, lx: f64, ly: f64, lz: f64) -> Option<FoliageTone> {
        if lz < 0.0
            || lz > self.height + self.crown_pad_z
            || lx * lx + ly * ly > self.max_r * self.max_r
            || lx < self.foliage_min[0]
            || lx > self.foliage_max[0]
            || ly < self.foliage_min[1]
            || ly > self.foliage_max[1]
            || lz < self.foliage_min[2]
            || lz > self.foliage_max[2]
        {
            return None;
        }
        let p = [lx, ly, lz];
        let crown_frac_z = ((lz - self.h_cb) / (self.height - self.h_cb).max(0.2)).clamp(0.0, 1.0);
        let mut tone: Option<FoliageTone> = None;
        for b in &self.apex_boughs[..self.apex_count] {
            tone = merge_tone(
                tone,
                in_noisy_bough_toned_if_above(
                    p,
                    b.c,
                    b.r,
                    self.wavelength,
                    self.amp,
                    self.noise_seed,
                    crown_frac_z,
                    tone,
                ),
            );
            if tone == Some(FoliageTone::Tip) {
                return tone;
            }
        }
        for br in &self.branch_boughs {
            if lx < br.min[0]
                || lx > br.max[0]
                || ly < br.min[1]
                || ly > br.max[1]
                || lz < br.min[2]
                || lz > br.max[2]
            {
                continue;
            }
            for b in &self.boughs[br.start..br.start + br.len] {
                tone = merge_tone(
                    tone,
                    in_noisy_bough_toned_if_above(
                        p,
                        b.c,
                        b.r,
                        self.wavelength,
                        self.amp,
                        self.noise_seed,
                        crown_frac_z,
                        tone,
                    ),
                );
                if tone == Some(FoliageTone::Tip) {
                    return tone;
                }
            }
        }
        tone
    }
}

impl TreeCache {
    fn build(eval: &ForestEvaluator) -> Option<Self> {
        if !eval.has_valid_z || eval.max_h == 0.0 {
            return None;
        }
        let g = eval.cell_m;
        let dom_i0 = (eval.lo[0] / g).floor() as i64 - 1;
        let dom_i1 = (eval.hi[0] / g).floor() as i64 + 1;
        let dom_j0 = (eval.lo[1] / g).floor() as i64 - 1;
        let dom_j1 = (eval.hi[1] / g).floor() as i64 + 1;
        let cells_x = (dom_i1 - dom_i0 + 1) as i128;
        let cells_y = (dom_j1 - dom_j0 + 1) as i128;
        if cells_x <= 0 || cells_y <= 0 || cells_x * cells_y > MAX_CACHED_FOREST_CELLS {
            return None;
        }

        let mut trees = Vec::new();
        let mut world_min_x = f64::INFINITY;
        let mut world_min_y = f64::INFINITY;
        let mut world_max_x = f64::NEG_INFINITY;
        let mut world_max_y = f64::NEG_INFINITY;

        for j in dom_j0..=dom_j1 {
            for i in dom_i0..=dom_i1 {
                let Some(mut inst) = eval.candidate_head(i, j) else { continue };
                if !eval.place_on_surface(&mut inst) {
                    continue;
                }
                let cached = CachedTree::from_instance(&inst);
                let min_x = cached.tx + cached.wood_min[0].min(cached.foliage_min[0]).min(-cached.max_r);
                let min_y = cached.ty + cached.wood_min[1].min(cached.foliage_min[1]).min(-cached.max_r);
                let max_x = cached.tx + cached.wood_max[0].max(cached.foliage_max[0]).max(cached.max_r);
                let max_y = cached.ty + cached.wood_max[1].max(cached.foliage_max[1]).max(cached.max_r);
                world_min_x = world_min_x.min(min_x);
                world_min_y = world_min_y.min(min_y);
                world_max_x = world_max_x.max(max_x);
                world_max_y = world_max_y.max(max_y);
                trees.push(cached);
            }
        }

        if trees.is_empty() {
            return Some(Self {
                trees,
                origin_x: 0.0,
                origin_y: 0.0,
                inv_tile: 1.0,
                nx: 0,
                ny: 0,
                tiles: Vec::new(),
                tile_z: Vec::new(),
            });
        }

        let span = (world_max_x - world_min_x).max(world_max_y - world_min_y);
        let tile_m = (span / 128.0).max(8.0);
        let inv_tile = 1.0 / tile_m;
        let nx = (((world_max_x - world_min_x) * inv_tile).floor() as usize + 1).max(1);
        let ny = (((world_max_y - world_min_y) * inv_tile).floor() as usize + 1).max(1);
        let mut tiles = vec![Vec::new(); nx * ny];
        let mut tile_z = vec![(f64::INFINITY, f64::NEG_INFINITY); nx * ny];

        for (idx, t) in trees.iter().enumerate() {
            let min_x = t.tx + t.wood_min[0].min(t.foliage_min[0]);
            let min_y = t.ty + t.wood_min[1].min(t.foliage_min[1]);
            let max_x = t.tx + t.wood_max[0].max(t.foliage_max[0]);
            let max_y = t.ty + t.wood_max[1].max(t.foliage_max[1]);
            let min_z = t.z_ground + t.wood_min[2].min(t.foliage_min[2]);
            let max_z = t.z_ground + t.wood_max[2].max(t.foliage_max[2]);
            let tx0 =
                (((min_x - world_min_x) * inv_tile).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let tx1 =
                (((max_x - world_min_x) * inv_tile).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let ty0 =
                (((min_y - world_min_y) * inv_tile).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let ty1 =
                (((max_y - world_min_y) * inv_tile).floor() as isize).clamp(0, ny as isize - 1) as usize;
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let slot = ty * nx + tx;
                    tiles[slot].push(idx);
                    tile_z[slot].0 = tile_z[slot].0.min(min_z);
                    tile_z[slot].1 = tile_z[slot].1.max(max_z);
                }
            }
        }

        Some(Self { trees, origin_x: world_min_x, origin_y: world_min_y, inv_tile, nx, ny, tiles, tile_z })
    }

    #[inline]
    fn tile_at(&self, x: f64, y: f64, z: f64) -> Option<&[usize]> {
        if self.trees.is_empty() {
            return None;
        }
        let tx = ((x - self.origin_x) * self.inv_tile).floor() as isize;
        let ty = ((y - self.origin_y) * self.inv_tile).floor() as isize;
        if tx < 0 || ty < 0 || tx >= self.nx as isize || ty >= self.ny as isize {
            return None;
        }
        let slot = ty as usize * self.nx + tx as usize;
        let (z_lo, z_hi) = self.tile_z[slot];
        if z < z_lo || z > z_hi {
            return None;
        }
        Some(&self.tiles[slot])
    }
}

#[derive(Clone, Copy)]
struct TreeInstance {
    tx: f64,
    ty: f64,
    z_ground: f64,
    size: TreeSize,
    allom: SpeciesAllometry,
    height_scale: f64,
    yaw_turns: f64,
    tree_seed: u64,
    max_r: f64,
    crown_pad_z: f64,
    height: f64,
}

const fn max_bough_pad(allom: SpeciesAllometry, height_scale: f64) -> f64 {
    let r_c = allom.crown_radius_m * height_scale;
    let raw = 0.36 * r_c + 0.50 * height_scale;
    let clamped = if raw < 0.58 {
        0.58
    } else if raw > 2.35 {
        2.35
    } else {
        raw
    };
    clamped * 1.60 * 1.26 + 0.25
}

impl ForestEvaluator {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        lo: [f64; 2],
        hi: [f64; 2],
        surface: Expr,
        density_per_ha: f64,
        min_elevation: f64,
        max_elevation: f64,
        max_slope: f64,
        size_weights: [f64; 3],
        species: Vec<ForestSpecies>,
        surface_seed: u64,
        seed: u64,
        foliage_shade_material: Option<u8>,
        foliage_tip_material: Option<u8>,
    ) -> Self {
        let summary = surface.summary();
        let s_bounds = (summary.lo - 2.0 * summary.rounding, summary.hi + 2.0 * summary.rounding);
        let surface_compiled = Arc::new(surface.compile());
        Self::with_compiled_surface(
            lo,
            hi,
            surface,
            s_bounds,
            surface_compiled,
            density_per_ha,
            min_elevation,
            max_elevation,
            max_slope,
            size_weights,
            species,
            surface_seed,
            seed,
            foliage_shade_material,
            foliage_tip_material,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_compiled_surface(
        lo: [f64; 2],
        hi: [f64; 2],
        surface: Expr,
        surface_bounds: (f64, f64),
        surface_compiled: Arc<CompiledExpr>,
        density_per_ha: f64,
        min_elevation: f64,
        max_elevation: f64,
        max_slope: f64,
        size_weights: [f64; 3],
        species: Vec<ForestSpecies>,
        surface_seed: u64,
        seed: u64,
        foliage_shade_material: Option<u8>,
        foliage_tip_material: Option<u8>,
    ) -> Self {
        let cell_m = (10_000.0 / density_per_ha.max(1.0e-3)).sqrt();
        let (s_lo, s_hi) = surface_bounds;
        let z_base_lo = s_lo.max(min_elevation);
        let z_base_hi = s_hi.min(max_elevation);
        let has_valid_z = z_base_lo <= z_base_hi;

        let mut max_r = 0.0_f64;
        let mut max_h = 0.0_f64;
        for entry in &species {
            if entry.weight <= 0.0 {
                continue;
            }
            for sz in ALL_TREE_SIZES {
                let allowed = match entry.size {
                    Some(fixed) => fixed == sz,
                    None => size_weights[sz.index()] > 0.0,
                };
                if !allowed {
                    continue;
                }
                let a = allometry(entry.species, sz);
                let h = a.height_m * 1.15;
                let meander = a.trunk_meander_frac * h;
                let pad = max_bough_pad(a, 1.15);
                let r = a.crown_radius_m * 1.15 + meander + pad;
                max_r = max_r.max(r);
                max_h = max_h.max(h + pad);
            }
        }
        Self {
            forest_id: NEXT_FOREST_ID.fetch_add(1, Ordering::Relaxed),
            lo,
            hi,
            surface,
            surface_compiled,
            density_per_ha,
            min_elevation,
            max_elevation,
            max_slope,
            size_weights,
            species,
            surface_seed,
            seed,
            foliage_shade_material,
            foliage_tip_material,
            cell_m,
            max_r,
            max_h,
            z_base_lo,
            z_base_hi,
            has_valid_z,
            cache: Arc::new(OnceLock::new()),
        }
    }

    #[inline]
    pub(crate) fn forest_id(&self) -> u64 {
        self.forest_id
    }

    #[inline]
    fn cached(&self) -> Option<&TreeCache> {
        self.cache.get_or_init(|| TreeCache::build(self)).as_ref()
    }

    pub(crate) fn bounds(&self) -> Aabb {
        if !self.has_valid_z || self.max_h == 0.0 {
            return Aabb::new(
                Vec3::new(self.lo[0], self.lo[1], self.min_elevation),
                Vec3::new(self.lo[0], self.lo[1], self.min_elevation),
            );
        }
        Aabb::new(
            Vec3::new(self.lo[0] - self.max_r, self.lo[1] - self.max_r, self.z_base_lo - ROOT_EMBED_M),
            Vec3::new(self.hi[0] + self.max_r, self.hi[1] + self.max_r, self.z_base_hi + self.max_h),
        )
    }

    fn cell_range(&self, min_c: f64, max_c: f64, dom_lo: f64, dom_hi: f64) -> (i64, i64) {
        let g = self.cell_m;
        let dom_i0 = (dom_lo / g).floor() as i64 - 1;
        let dom_i1 = (dom_hi / g).floor() as i64 + 1;
        let i0 = (((min_c - self.max_r) / g).floor() as i64 - 1).max(dom_i0);
        let i1 = (((max_c + self.max_r) / g).floor() as i64 + 1).min(dom_i1);
        (i0, i1)
    }

    /// Cheap geometry-only check for cell `(i, j)` BEFORE calling `surface.eval`.
    fn candidate_head(&self, i: i64, j: i64) -> Option<TreeInstance> {
        let g = self.cell_m;
        let (ci, cj) = (i as u64, j as u64);
        let ux = unit(self.seed, STREAM_FOREST, ci, cj);
        let uy = unit(self.seed, STREAM_FOREST + 1, ci, cj);
        let tx = (i as f64 + 0.16 + 0.68 * ux) * g;
        let ty = (j as f64 + 0.16 + 0.68 * uy) * g;
        if tx < self.lo[0] || tx > self.hi[0] || ty < self.lo[1] || ty > self.hi[1] {
            return None;
        }
        let u_sp = unit(self.seed, STREAM_FOREST + 2, ci, cj);
        let chosen_entry = pick_species(&self.species, u_sp)?;
        let sz = match chosen_entry.size {
            Some(fixed) => fixed,
            None => {
                let u_sz = unit(self.seed, STREAM_FOREST + 3, ci, cj);
                pick_size(&self.size_weights, u_sz)?
            }
        };
        let allom = allometry(chosen_entry.species, sz);
        let u_var = unit(self.seed, STREAM_FOREST + 4, ci, cj);
        let height_scale = 0.85 + 0.30 * u_var;
        let yaw_turns = unit(self.seed, STREAM_FOREST + 5, ci, cj);
        let tree_seed = keyed(self.seed, STREAM_FOREST + 6, ci, cj);
        let height = allom.height_m * height_scale;
        let meander = allom.trunk_meander_frac * height;
        let pad = max_bough_pad(allom, height_scale);
        let max_r = allom.crown_radius_m * height_scale + meander + pad;
        Some(TreeInstance {
            tx,
            ty,
            z_ground: 0.0,
            size: sz,
            allom,
            height_scale,
            yaw_turns,
            tree_seed,
            max_r,
            crown_pad_z: pad,
            height,
        })
    }

    /// Evaluates ground elevation and slope for a candidate that passed horizontal proximity.
    fn place_on_surface(&self, cand: &mut TreeInstance) -> bool {
        let z = self.surface_compiled.eval(cand.tx, cand.ty, self.surface_seed);
        if z < self.min_elevation || z > self.max_elevation {
            return false;
        }
        let h = 0.5;
        let dz_dx = self.surface_compiled.eval(cand.tx + h, cand.ty, self.surface_seed)
            - self.surface_compiled.eval(cand.tx - h, cand.ty, self.surface_seed);
        let dz_dy = self.surface_compiled.eval(cand.tx, cand.ty + h, self.surface_seed)
            - self.surface_compiled.eval(cand.tx, cand.ty - h, self.surface_seed);
        let slope = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt();
        if slope > self.max_slope {
            return false;
        }
        cand.z_ground = z;
        true
    }

    pub(crate) fn contains_wood(&self, p: Vec3) -> bool {
        if !self.has_valid_z || p.z < self.z_base_lo - ROOT_EMBED_M || p.z > self.z_base_hi + self.max_h {
            return false;
        }
        if let Some(cache) = self.cached() {
            let Some(tile) = cache.tile_at(p.x, p.y, p.z) else {
                return false;
            };
            for &idx in tile {
                let t = &cache.trees[idx];
                let (dx, dy) = (p.x - t.tx, p.y - t.ty);
                if dx * dx + dy * dy > t.max_r * t.max_r {
                    continue;
                }
                let lz = p.z - t.z_ground;
                if lz < t.wood_min[2] || lz > t.wood_max[2] {
                    continue;
                }
                if t.contains_wood(dx, dy, lz) {
                    return true;
                }
            }
            return false;
        }
        let (i0, i1) = self.cell_range(p.x, p.x, self.lo[0], self.hi[0]);
        let (j0, j1) = self.cell_range(p.y, p.y, self.lo[1], self.hi[1]);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let Some(mut tree) = self.candidate_head(i, j) else { continue };
                let (dx, dy) = (p.x - tree.tx, p.y - tree.ty);
                if dx * dx + dy * dy > tree.max_r * tree.max_r {
                    continue;
                }
                if !self.place_on_surface(&mut tree) {
                    continue;
                }
                let lz = p.z - tree.z_ground;
                if lz >= -ROOT_EMBED_M && lz <= tree.height + 0.5 && tree.contains_wood(dx, dy, lz) {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn foliage_tone_at(&self, p: Vec3) -> Option<FoliageTone> {
        if !self.has_valid_z || p.z < self.z_base_lo - ROOT_EMBED_M || p.z > self.z_base_hi + self.max_h {
            return None;
        }
        thread_local! {
            static TONE_CACHE: Cell<(u64, [u64; 3], Option<FoliageTone>)> =
                const { Cell::new((0, [0; 3], None)) };
        }
        let bits = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
        if let Some(hit) = TONE_CACHE.with(|c| {
            let (id, kbits, val) = c.get();
            (id == self.forest_id && kbits == bits).then_some(val)
        }) {
            return hit;
        }
        let res = self.foliage_tone_at_uncached(p);
        TONE_CACHE.with(|c| c.set((self.forest_id, bits, res)));
        res
    }

    fn foliage_tone_at_uncached(&self, p: Vec3) -> Option<FoliageTone> {
        if let Some(cache) = self.cached() {
            let tile = cache.tile_at(p.x, p.y, p.z)?;
            let mut best: Option<FoliageTone> = None;
            for &idx in tile {
                let t = &cache.trees[idx];
                let (dx, dy) = (p.x - t.tx, p.y - t.ty);
                if dx * dx + dy * dy > t.max_r * t.max_r {
                    continue;
                }
                let lz = p.z - t.z_ground;
                if lz < t.foliage_min[2] || lz > t.foliage_max[2] {
                    continue;
                }
                if let Some(tone) = t.foliage_tone(dx, dy, lz) {
                    best = merge_tone(best, Some(tone));
                    if best == Some(FoliageTone::Tip) {
                        return best;
                    }
                }
            }
            return best;
        }
        let (i0, i1) = self.cell_range(p.x, p.x, self.lo[0], self.hi[0]);
        let (j0, j1) = self.cell_range(p.y, p.y, self.lo[1], self.hi[1]);
        let mut best: Option<FoliageTone> = None;
        for j in j0..=j1 {
            for i in i0..=i1 {
                let Some(mut tree) = self.candidate_head(i, j) else { continue };
                let (dx, dy) = (p.x - tree.tx, p.y - tree.ty);
                if dx * dx + dy * dy > tree.max_r * tree.max_r {
                    continue;
                }
                if !self.place_on_surface(&mut tree) {
                    continue;
                }
                let lz = p.z - tree.z_ground;
                if lz >= 0.0
                    && lz <= tree.height + tree.crown_pad_z
                    && let Some(tone) = tree.foliage_tone(dx, dy, lz)
                {
                    best = Some(match (best, tone) {
                        (_, FoliageTone::Tip) | (Some(FoliageTone::Tip), _) => FoliageTone::Tip,
                        (_, FoliageTone::Mid) | (Some(FoliageTone::Mid), _) => FoliageTone::Mid,
                        _ => FoliageTone::Shade,
                    });
                    if best == Some(FoliageTone::Tip) {
                        return best;
                    }
                }
            }
        }
        best
    }

    pub(crate) fn contains_foliage(&self, p: Vec3) -> bool {
        if !self.has_valid_z || p.z < self.z_base_lo - ROOT_EMBED_M || p.z > self.z_base_hi + self.max_h {
            return false;
        }
        if let Some(cache) = self.cached() {
            let Some(tile) = cache.tile_at(p.x, p.y, p.z) else {
                return false;
            };
            for &idx in tile {
                let t = &cache.trees[idx];
                let (dx, dy) = (p.x - t.tx, p.y - t.ty);
                if dx * dx + dy * dy > t.max_r * t.max_r {
                    continue;
                }
                let lz = p.z - t.z_ground;
                if lz < t.foliage_min[2] || lz > t.foliage_max[2] {
                    continue;
                }
                if t.contains_foliage_hit(dx, dy, lz) {
                    return true;
                }
            }
            return false;
        }
        let (i0, i1) = self.cell_range(p.x, p.x, self.lo[0], self.hi[0]);
        let (j0, j1) = self.cell_range(p.y, p.y, self.lo[1], self.hi[1]);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let Some(mut tree) = self.candidate_head(i, j) else { continue };
                let (dx, dy) = (p.x - tree.tx, p.y - tree.ty);
                if dx * dx + dy * dy > tree.max_r * tree.max_r {
                    continue;
                }
                if !self.place_on_surface(&mut tree) {
                    continue;
                }
                let lz = p.z - tree.z_ground;
                if lz >= 0.0 && lz <= tree.height + tree.crown_pad_z && tree.contains_foliage_hit(dx, dy, lz)
                {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn contains_foliage_for_slot(&self, p: Vec3, slot: FoliageTone) -> bool {
        if self.foliage_shade_material.is_none() && self.foliage_tip_material.is_none() {
            return slot == FoliageTone::Mid && self.contains_foliage(p);
        }
        let Some(tone) = self.foliage_tone_at(p) else {
            return false;
        };
        let mapped = match tone {
            FoliageTone::Shade if self.foliage_shade_material.is_some() => FoliageTone::Shade,
            FoliageTone::Tip if self.foliage_tip_material.is_some() => FoliageTone::Tip,
            _ => FoliageTone::Mid,
        };
        mapped == slot
    }

    pub(crate) fn contains_any(&self, p: Vec3) -> bool {
        self.contains_wood(p) || self.contains_foliage(p)
    }

    #[allow(dead_code)]
    pub(crate) fn cover(&self, b: &Aabb) -> Cover {
        self.cover_part(b, None)
    }

    pub(crate) fn cover_wood(&self, b: &Aabb) -> Cover {
        self.cover_part(b, Some(true))
    }

    pub(crate) fn cover_foliage(&self, b: &Aabb) -> Cover {
        thread_local! {
            static FOLIAGE_COVER_CACHE: Cell<(u64, [u64; 6], Cover)> =
                const { Cell::new((0, [0; 6], Cover::Outside)) };
        }
        let bits = [
            b.lo.x.to_bits(),
            b.lo.y.to_bits(),
            b.lo.z.to_bits(),
            b.hi.x.to_bits(),
            b.hi.y.to_bits(),
            b.hi.z.to_bits(),
        ];
        if let Some(hit) = FOLIAGE_COVER_CACHE.with(|c| {
            let (id, kbits, val) = c.get();
            (id == self.forest_id && kbits == bits).then_some(val)
        }) {
            return hit;
        }
        let res = self.cover_part(b, Some(false));
        FOLIAGE_COVER_CACHE.with(|c| c.set((self.forest_id, bits, res)));
        res
    }

    fn cover_part(&self, b: &Aabb, wood_only: Option<bool>) -> Cover {
        if !self.has_valid_z || !b.overlaps(&self.bounds()) {
            return Cover::Outside;
        }
        if let Some(cache) = self.cached() {
            if cache.trees.is_empty() {
                return Cover::Outside;
            }
            if b.hi.x < cache.origin_x
                || b.hi.y < cache.origin_y
                || b.lo.x > cache.origin_x + cache.nx as f64 / cache.inv_tile
                || b.lo.y > cache.origin_y + cache.ny as f64 / cache.inv_tile
            {
                return Cover::Outside;
            }
            let tx0 = (((b.lo.x - cache.origin_x) * cache.inv_tile).floor() as isize)
                .clamp(0, cache.nx as isize - 1) as usize;
            let tx1 = (((b.hi.x - cache.origin_x) * cache.inv_tile).floor() as isize)
                .clamp(0, cache.nx as isize - 1) as usize;
            let ty0 = (((b.lo.y - cache.origin_y) * cache.inv_tile).floor() as isize)
                .clamp(0, cache.ny as isize - 1) as usize;
            let ty1 = (((b.hi.y - cache.origin_y) * cache.inv_tile).floor() as isize)
                .clamp(0, cache.ny as isize - 1) as usize;
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let slot = ty * cache.nx + tx;
                    let (tz_lo, tz_hi) = cache.tile_z[slot];
                    if b.hi.z < tz_lo || b.lo.z > tz_hi {
                        continue;
                    }
                    for &idx in &cache.tiles[slot] {
                        let t = &cache.trees[idx];
                        let (pmin, pmax) = match wood_only {
                            Some(true) => (t.wood_min, t.wood_max),
                            Some(false) => (t.foliage_min, t.foliage_max),
                            None => (
                                [
                                    t.wood_min[0].min(t.foliage_min[0]),
                                    t.wood_min[1].min(t.foliage_min[1]),
                                    t.wood_min[2].min(t.foliage_min[2]),
                                ],
                                [
                                    t.wood_max[0].max(t.foliage_max[0]),
                                    t.wood_max[1].max(t.foliage_max[1]),
                                    t.wood_max[2].max(t.foliage_max[2]),
                                ],
                            ),
                        };
                        let min_x = t.tx + pmin[0];
                        let min_y = t.ty + pmin[1];
                        let min_z = t.z_ground + pmin[2];
                        let max_x = t.tx + pmax[0];
                        let max_y = t.ty + pmax[1];
                        let max_z = t.z_ground + pmax[2];
                        if !(min_x <= max_x
                            && min_y <= max_y
                            && min_z <= max_z
                            && b.hi.x >= min_x
                            && b.lo.x <= max_x
                            && b.hi.y >= min_y
                            && b.lo.y <= max_y
                            && b.hi.z >= min_z
                            && b.lo.z <= max_z)
                        {
                            continue;
                        }
                        let lmin = [b.lo.x - t.tx, b.lo.y - t.ty, b.lo.z - t.z_ground];
                        let lmax = [b.hi.x - t.tx, b.hi.y - t.ty, b.hi.z - t.z_ground];
                        if wood_only != Some(false) {
                            let wmin = [lmin[0] - 1.0e-11, lmin[1] - 1.0e-11, lmin[2] - 1.0e-11];
                            let wmax = [lmax[0] + 1.0e-11, lmax[1] + 1.0e-11, lmax[2] + 1.0e-11];
                            if lmax[2] >= -ROOT_EMBED_M && lmin[2] <= 1.35 {
                                for cap in &t.buttresses[..t.buttress_count] {
                                    if box_overlaps(wmin, wmax, cap.min, cap.max) {
                                        return Cover::Mixed;
                                    }
                                }
                            }
                            for cap in &t.stem {
                                if box_overlaps(wmin, wmax, cap.min, cap.max) {
                                    return Cover::Mixed;
                                }
                            }
                            if lmax[2] >= 0.0 && lmin[2] <= t.height + 0.5 {
                                for cap in &t.branch_wood {
                                    if box_overlaps(wmin, wmax, cap.min, cap.max) {
                                        return Cover::Mixed;
                                    }
                                }
                            }
                        }
                        if wood_only != Some(true) {
                            let cx = if lmin[0] > 0.0 {
                                lmin[0]
                            } else if lmax[0] < 0.0 {
                                -lmax[0]
                            } else {
                                0.0
                            };
                            let cy = if lmin[1] > 0.0 {
                                lmin[1]
                            } else if lmax[1] < 0.0 {
                                -lmax[1]
                            } else {
                                0.0
                            };
                            if cx * cx + cy * cy <= t.max_r * t.max_r + 1.0e-9 {
                                let max_lim2 = (1.0 + t.amp) * (1.0 + t.amp) + 1.0e-6;
                                for bough in &t.apex_boughs[..t.apex_count] {
                                    if bough_overlaps_box(lmin, lmax, bough.c, bough.r, max_lim2) {
                                        return Cover::Mixed;
                                    }
                                }
                                for br in &t.branch_boughs {
                                    if box_overlaps(lmin, lmax, br.min, br.max) {
                                        for bough in &t.boughs[br.start..br.start + br.len] {
                                            if bough_overlaps_box(lmin, lmax, bough.c, bough.r, max_lim2) {
                                                return Cover::Mixed;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return Cover::Outside;
        }
        if b.hi.x - b.lo.x > 64.0 || b.hi.y - b.lo.y > 64.0 {
            return Cover::Mixed;
        }
        let (i0, i1) = self.cell_range(b.lo.x, b.hi.x, self.lo[0], self.hi[0]);
        let (j0, j1) = self.cell_range(b.lo.y, b.hi.y, self.lo[1], self.hi[1]);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let Some(mut tree) = self.candidate_head(i, j) else { continue };
                if b.hi.x < tree.tx - tree.max_r
                    || b.lo.x > tree.tx + tree.max_r
                    || b.hi.y < tree.ty - tree.max_r
                    || b.lo.y > tree.ty + tree.max_r
                {
                    continue;
                }
                if !self.place_on_surface(&mut tree) {
                    continue;
                }
                if b.hi.z >= tree.z_ground - ROOT_EMBED_M
                    && b.lo.z <= tree.z_ground + tree.height + tree.crown_pad_z
                {
                    return Cover::Mixed;
                }
            }
        }
        Cover::Outside
    }

    /// Trunk collision boxes for trees overlapping the horizontal/vertical box `[min, max]`.
    pub(crate) fn trunk_boxes_in(&self, min: [f64; 3], max: [f64; 3]) -> Vec<([f64; 3], [f64; 3])> {
        let mut out = Vec::new();
        if !self.has_valid_z {
            return out;
        }
        let (i0, i1) = self.cell_range(min[0], max[0], self.lo[0], self.hi[0]);
        let (j0, j1) = self.cell_range(min[1], max[1], self.lo[1], self.hi[1]);
        // Bound cell iterations against absurd queries.
        if (i1 - i0) > 64 || (j1 - j0) > 64 {
            return out;
        }
        for j in j0..=j1 {
            for i in i0..=i1 {
                let Some(mut tree) = self.candidate_head(i, j) else { continue };
                let r = tree.stem_base_radius() + tree.allom.trunk_meander_frac * tree.height + 0.1;
                if max[0] < tree.tx - r
                    || min[0] > tree.tx + r
                    || max[1] < tree.ty - r
                    || min[1] > tree.ty + r
                {
                    continue;
                }
                if !self.place_on_surface(&mut tree) {
                    continue;
                }
                let z0 = tree.z_ground - ROOT_EMBED_M;
                let z1 = tree.z_ground + tree.height * tree.allom.leader_frac;
                if max[2] >= z0 && min[2] <= z1 {
                    out.push(([tree.tx - r, tree.ty - r, z0], [tree.tx + r, tree.ty + r, z1]));
                }
            }
        }
        out
    }
}

#[inline]
fn box_overlaps(a_min: [f64; 3], a_max: [f64; 3], b_min: [f64; 3], b_max: [f64; 3]) -> bool {
    a_max[0] >= b_min[0]
        && a_min[0] <= b_max[0]
        && a_max[1] >= b_min[1]
        && a_min[1] <= b_max[1]
        && a_max[2] >= b_min[2]
        && a_min[2] <= b_max[2]
}

#[inline]
fn bough_overlaps_box(lmin: [f64; 3], lmax: [f64; 3], c: [f64; 3], r: [f64; 3], max_lim2: f64) -> bool {
    let dx = if lmin[0] > c[0] {
        (lmin[0] - c[0]) / r[0]
    } else if lmax[0] < c[0] {
        (c[0] - lmax[0]) / r[0]
    } else {
        0.0
    };
    let dx2 = dx * dx;
    if dx2 > max_lim2 {
        return false;
    }
    let dy = if lmin[1] > c[1] {
        (lmin[1] - c[1]) / r[1]
    } else if lmax[1] < c[1] {
        (c[1] - lmax[1]) / r[1]
    } else {
        0.0
    };
    let dxy2 = dx2 + dy * dy;
    if dxy2 > max_lim2 {
        return false;
    }
    let dz = if lmin[2] > c[2] {
        (lmin[2] - c[2]) / r[2]
    } else if lmax[2] < c[2] {
        (c[2] - lmax[2]) / r[2]
    } else {
        0.0
    };
    dxy2 + dz * dz <= max_lim2
}

fn pick_species(species: &[ForestSpecies], u: f64) -> Option<ForestSpecies> {
    let total: f64 = species.iter().map(|s| s.weight).sum();
    if total <= 0.0 || total.is_nan() {
        return None;
    }
    let mut target = u * total;
    let mut last_pos = None;
    for &entry in species {
        if entry.weight > 0.0 {
            last_pos = Some(entry);
            if target < entry.weight {
                return Some(entry);
            }
            target -= entry.weight;
        }
    }
    last_pos
}

fn pick_size(weights: &[f64; 3], u: f64) -> Option<TreeSize> {
    let total = weights[0] + weights[1] + weights[2];
    if total <= 0.0 || total.is_nan() {
        return None;
    }
    let mut target = u * total;
    let mut last_pos = None;
    for sz in ALL_TREE_SIZES {
        let w = weights[sz.index()];
        if w > 0.0 {
            last_pos = Some(sz);
            if target < w {
                return Some(sz);
            }
            target -= w;
        }
    }
    last_pos
}

/// Squared distance from point `p` to tapered capsule `(a, r_a) -> (b, r_b)` vs `r(t)^2`.
fn in_tapered_capsule(p: [f64; 3], a: [f64; 3], r_a: f64, b: [f64; 3], r_b: f64) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let t = if len2 > 1.0e-12 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let q = [ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2]];
    let r = r_a + t * (r_b - r_a);
    q[0] * q[0] + q[1] * q[1] + q[2] * q[2] <= r * r
}

fn lattice_i64(x: f64) -> i64 {
    let f = x.floor();
    if f.abs() < 4_503_599_627_370_496.0 {
        f as i64
    } else if f > 0.0 {
        i64::MAX
    } else {
        i64::MIN
    }
}

fn lattice_val_3d(i: i64, j: i64, k: i64, seed: u64) -> f64 {
    (hash3(i, j, k, seed) >> 11) as f64 * (2.0 / 9_007_199_254_740_992.0) - 1.0
}

/// Smooth continuous 3-D lattice value noise in `[−1, 1)` (quintic fade, zero transcendentals).
fn value_noise_3d(u: f64, v: f64, w: f64, seed: u64) -> f64 {
    let (i, j, k) = (lattice_i64(u), lattice_i64(v), lattice_i64(w));
    let (fu, fv, fw) = (fade(u - u.floor()), fade(v - v.floor()), fade(w - w.floor()));
    let (i1, j1, k1) = (i.wrapping_add(1), j.wrapping_add(1), k.wrapping_add(1));
    let c000 = lattice_val_3d(i, j, k, seed);
    let c100 = lattice_val_3d(i1, j, k, seed);
    let c010 = lattice_val_3d(i, j1, k, seed);
    let c110 = lattice_val_3d(i1, j1, k, seed);
    let c001 = lattice_val_3d(i, j, k1, seed);
    let c101 = lattice_val_3d(i1, j, k1, seed);
    let c011 = lattice_val_3d(i, j1, k1, seed);
    let c111 = lattice_val_3d(i1, j1, k1, seed);
    let x00 = c000 * (1.0 - fu) + c100 * fu;
    let x10 = c010 * (1.0 - fu) + c110 * fu;
    let x01 = c001 * (1.0 - fu) + c101 * fu;
    let x11 = c011 * (1.0 - fu) + c111 * fu;
    let y0 = x00 * (1.0 - fv) + x10 * fv;
    let y1 = x01 * (1.0 - fv) + x11 * fv;
    y0 * (1.0 - fw) + y1 * fw
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[inline]
fn in_noisy_bough_hit(p: [f64; 3], c: [f64; 3], r: [f64; 3], wavelength: f64, amp: f64, seed: u64) -> bool {
    let dx = (p[0] - c[0]) / r[0];
    let dy = (p[1] - c[1]) / r[1];
    let dz = (p[2] - c[2]) / r[2];
    let d2 = dx * dx + dy * dy + dz * dz;
    let max_lim = 1.0 + amp;
    if d2 > max_lim * max_lim {
        return false;
    }
    let min_lim = 1.0 - amp;
    if d2 <= min_lim * min_lim {
        return true;
    }
    let d = d2.sqrt();
    let inv_d = 1.0 / d;
    let sx = c[0] + (p[0] - c[0]) * inv_d;
    let sy = c[1] + (p[1] - c[1]) * inv_d;
    let sz = c[2] + (p[2] - c[2]) * inv_d;
    let inv_lam = 1.0 / wavelength;
    let n = value_noise_3d(sx * inv_lam, sy * inv_lam, sz * inv_lam, seed);
    d <= 1.0 + amp * n
}

/// Ellipsoid bough centred at `c` with semi-axes `r`, modulated along its boundary by smooth 3-D
/// lattice value noise (`0.5..2.0 m` wavelength). Evaluating the noise on the radial boundary
/// projection keeps every bough strictly star-convex around `c`, preventing detached leaf dust.
/// Returns `Some(FoliageTone)` only when the resulting tone can strictly improve `cur_tone`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn in_noisy_bough_toned_if_above(
    p: [f64; 3],
    c: [f64; 3],
    r: [f64; 3],
    wavelength: f64,
    amp: f64,
    seed: u64,
    crown_frac_z: f64,
    cur_tone: Option<FoliageTone>,
) -> Option<FoliageTone> {
    let dz = (p[2] - c[2]) / r[2];
    if cur_tone.is_some() && (dz < -0.22 || (crown_frac_z < 0.35 && dz < 0.05)) {
        return None;
    }
    if cur_tone == Some(FoliageTone::Mid) && dz <= 0.10 && (crown_frac_z <= 0.78 || dz <= -0.02) {
        return None;
    }
    let dx = (p[0] - c[0]) / r[0];
    let dy = (p[1] - c[1]) / r[1];
    let d2 = dx * dx + dy * dy + dz * dz;
    let max_lim = 1.0 + amp;
    if d2 > max_lim * max_lim {
        return None;
    }
    let min_lim = 1.0 - amp;
    let d = d2.sqrt();
    let limit = if d2 <= min_lim * min_lim {
        1.0
    } else {
        let inv_d = 1.0 / d;
        let sx = c[0] + (p[0] - c[0]) * inv_d;
        let sy = c[1] + (p[1] - c[1]) * inv_d;
        let sz = c[2] + (p[2] - c[2]) * inv_d;
        let inv_lam = 1.0 / wavelength;
        let n = value_noise_3d(sx * inv_lam, sy * inv_lam, sz * inv_lam, seed);
        let lim = 1.0 + amp * n;
        if d > lim {
            return None;
        }
        lim
    };
    let d_rel = d / limit;
    let tone = if d_rel < 0.55 || dz < -0.22 || (crown_frac_z < 0.35 && dz < 0.05) {
        FoliageTone::Shade
    } else if (d_rel > 0.72 && dz > 0.10) || (crown_frac_z > 0.78 && dz > -0.02) {
        FoliageTone::Tip
    } else {
        FoliageTone::Mid
    };
    Some(tone)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn in_noisy_bough_toned(
    p: [f64; 3],
    c: [f64; 3],
    r: [f64; 3],
    wavelength: f64,
    amp: f64,
    seed: u64,
    crown_frac_z: f64,
) -> Option<FoliageTone> {
    in_noisy_bough_toned_if_above(p, c, r, wavelength, amp, seed, crown_frac_z, None)
}

fn merge_tone(cur: Option<FoliageTone>, next: Option<FoliageTone>) -> Option<FoliageTone> {
    match (cur, next) {
        (None, x) | (x, None) => x,
        (_, Some(FoliageTone::Tip)) | (Some(FoliageTone::Tip), _) => Some(FoliageTone::Tip),
        (_, Some(FoliageTone::Mid)) | (Some(FoliageTone::Mid), _) => Some(FoliageTone::Mid),
        _ => Some(FoliageTone::Shade),
    }
}

struct BranchFrame {
    u: f64,
    base_p: [f64; 3],
    mid_p: [f64; 3],
    tip_p: [f64; 3],
    fork_tip: Option<[f64; 3]>,
    stem_r: f64,
    len: f64,
}

fn branch_wood_radii(stem_r: f64, size: TreeSize) -> (f64, f64, f64, f64) {
    let (collar_min, r0_min, r1_min, r2_min) = match size {
        TreeSize::Sapling => (0.24, 0.25, 0.21, 0.18),
        TreeSize::Medium | TreeSize::OldGrowth => (0.32, 0.28, 0.25, 0.18),
    };
    let br_r0 = (stem_r * 0.62).max(r0_min);
    let br_r1 = (br_r0 * 0.82).max(r1_min);
    let br_r2 = (br_r0 * 0.62).max(r2_min);
    let br_collar = (br_r0 * 1.22).max(collar_min);
    (br_collar, br_r0, br_r1, br_r2)
}

impl TreeInstance {
    #[inline]
    fn stem_base_radius(&self) -> f64 {
        (self.allom.trunk_base_r * self.height_scale).max(trunk_min_radius(self.size))
    }

    fn buttress_capsules(&self) -> (usize, [WoodCapsule; 4]) {
        let h = self.height;
        let leader = h * self.allom.leader_frac;
        let buttress_count = 3 + (self.tree_seed % 2) as usize;
        let z_top = (0.75 + 0.45 * (h / 18.0).clamp(0.0, 1.0)).clamp(0.45, 1.20);
        let stem_frac = ((z_top + ROOT_EMBED_M) / (leader + ROOT_EMBED_M)).clamp(0.0, 1.0);
        let (top_p, stem_r) = self.stem_point(stem_frac);
        let (base_c, base_r) = self.stem_point(0.0);
        let (r_top_min, r_foot_min) = match self.size {
            TreeSize::Sapling => (0.22, 0.20),
            TreeSize::Medium | TreeSize::OldGrowth => (0.30, 0.26),
        };
        let r_top = (stem_r * 0.68).max(r_top_min);
        let r_foot = (base_r * 0.56).max(r_foot_min);
        let dummy = WoodCapsule::new([0.0; 3], 0.0, [0.0; 3], 0.0);
        let mut buttresses = [dummy; 4];
        for (b, slot) in buttresses.iter_mut().enumerate().take(buttress_count) {
            let j = (unit(self.tree_seed, STREAM_FOREST + 8, b as u64, 0) - 0.5) * 0.10;
            let az = self.yaw_turns + b as f64 / buttress_count as f64 + j;
            let (sin_az, cos_az) = sin_cos_turns(az);
            let reach = base_r * (2.05 + 0.45 * unit(self.tree_seed, STREAM_FOREST + 9, b as u64, 0));
            let foot = [base_c[0] + cos_az * reach, base_c[1] + sin_az * reach, -ROOT_EMBED_M];
            *slot = WoodCapsule::new(top_p, r_top, foot, r_foot);
        }
        (buttress_count, buttresses)
    }

    fn apex_boughs(&self) -> (usize, [CachedBough; 2]) {
        let h = self.height;
        let r_c = self.allom.crown_radius_m * self.height_scale;
        let (top_p, _) = self.stem_point(1.0);
        let apex_r = match self.allom.crown_shape {
            CrownShape::Conical => {
                let r = (0.30 * r_c + 0.45 * self.height_scale).clamp(0.48, 1.45);
                [r, r, r * 1.45]
            }
            CrownShape::ColumnarFlame => {
                let r = (0.52 * r_c + 0.40 * self.height_scale).clamp(0.50, 1.15);
                [r * 0.85, r * 0.85, r * 1.60]
            }
            CrownShape::Umbrella => {
                let r = (0.48 * r_c + 0.45 * self.height_scale).clamp(0.55, 2.15);
                [r * 1.25, r * 1.25, (r * 0.54).max(0.48)]
            }
            _ => {
                let r = (0.38 * r_c + 0.50 * self.height_scale).clamp(0.50, 2.25);
                [r, r, r * 0.90]
            }
        };
        let dummy_bough = CachedBough { c: [0.0; 3], r: [1.0; 3] };
        let mut apex_boughs = [dummy_bough; 2];
        apex_boughs[0] = CachedBough { c: top_p, r: apex_r };
        let mut apex_count = 1;
        if matches!(self.allom.crown_shape, CrownShape::Conical | CrownShape::ColumnarFlame) {
            let upper_p = [top_p[0], top_p[1], (top_p[2] + 0.58 * apex_r[2]).min(h)];
            let upper_r =
                [(apex_r[0] * 0.64).max(0.46), (apex_r[1] * 0.64).max(0.46), (apex_r[2] * 0.82).max(0.56)];
            apex_boughs[1] = CachedBough { c: upper_p, r: upper_r };
            apex_count = 2;
        }
        (apex_count, apex_boughs)
    }

    fn branch_bough_centers(&self, bf: &BranchFrame) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let (t0, t1) = match self.allom.crown_shape {
            // Oak / Olive / ScotsPine expose dark lower branch crooks underneath the outer sub-crowns.
            CrownShape::BroadDome | CrownShape::GnarledSpreading | CrownShape::Umbrella => (0.60, 0.80),
            _ => (0.45, 0.72),
        };
        let c0 = if matches!(self.allom.crown_shape, CrownShape::Conical) {
            lerp3(bf.base_p, bf.mid_p, 0.45)
        } else {
            lerp3(bf.base_p, bf.tip_p, t0)
        };
        let c1 = if matches!(self.allom.crown_shape, CrownShape::Conical) {
            bf.mid_p
        } else {
            lerp3(bf.base_p, bf.tip_p, t1)
        };
        (c0, c1, bf.tip_p)
    }

    fn stem_point(&self, frac: f64) -> ([f64; 3], f64) {
        let h = self.height;
        let leader = h * self.allom.leader_frac;
        let z = -ROOT_EMBED_M + frac * (leader + ROOT_EMBED_M);
        let amp = self.allom.trunk_meander_frac * h;
        let (sx, sy) = if amp > 0.0 {
            let phase = self.yaw_turns + 0.65 * frac;
            let (s, c) = sin_cos_turns(phase);
            let env = frac * (1.0 - 0.3 * frac);
            (amp * env * c, amp * env * s)
        } else {
            (0.0, 0.0)
        };
        let min_r = trunk_min_radius(self.size);
        let r0 = self.stem_base_radius();
        let r1 = (self.allom.trunk_top_r * self.height_scale).max(min_r);
        let flare = if frac < 0.15
            && matches!(
                self.allom.crown_shape,
                CrownShape::BroadDome | CrownShape::GnarledSpreading | CrownShape::WeepingCurtain
            ) {
            1.0 + 0.35 * (1.0 - frac / 0.15)
        } else {
            1.0
        };
        let r = (r0 + frac * (r1 - r0)) * flare;
        ([sx, sy, z], r)
    }

    fn branch_frame(&self, k: usize) -> BranchFrame {
        let h = self.height;
        let h_cb = h * self.allom.crown_base_frac;
        let leader = h * self.allom.leader_frac;
        let n = self.allom.branch_count;
        let r_c = self.allom.crown_radius_m * self.height_scale;
        let (sin_i, cos_i) = sin_cos_turns(self.allom.branch_incl_turns);

        let (u, az, jitter) = if matches!(self.allom.crown_shape, CrownShape::Conical) {
            // Dense tiered spruce whorls (3-4 branches per tier) flowing continuously into the spire.
            let per_whorl = if n >= 28 { 4 } else { 3 };
            let tier = k / per_whorl;
            let slot = k % per_whorl;
            let num_tiers = n.div_ceil(per_whorl).max(1);
            let u_tier =
                if num_tiers <= 1 { 0.5 } else { 0.04 + 0.94 * (tier as f64) / ((num_tiers - 1) as f64) };
            let jit = (unit(self.tree_seed, STREAM_FOREST + 7, k as u64, 0) - 0.5) * 0.05;
            let az_w = self.yaw_turns
                + (slot as f64 + 0.5 * (tier % 2) as f64) / per_whorl as f64
                + tier as f64 * 0.13
                + jit;
            (u_tier.clamp(0.04, 0.98), az_w, jit)
        } else {
            let u_lin = (k as f64 + 0.5) / n as f64;
            let spread = if matches!(self.allom.crown_shape, CrownShape::Umbrella) { 0.15 } else { 0.09 };
            let jit = (unit(self.tree_seed, STREAM_FOREST + 7, k as u64, 0) - 0.5) * spread;
            let az_g = self.yaw_turns + k as f64 * GOLDEN_ANGLE_TURNS + jit;
            (u_lin, az_g, jit)
        };

        let top_attach_z =
            if matches!(self.allom.crown_shape, CrownShape::Conical) { leader * 0.98 } else { leader * 0.94 };
        let attach_z = h_cb + u * (top_attach_z - h_cb);
        let stem_frac = ((attach_z + ROOT_EMBED_M) / (leader + ROOT_EMBED_M)).clamp(0.0, 1.0);
        let (base_p, stem_r) = self.stem_point(stem_frac);
        let (sin_az, cos_az) = sin_cos_turns(az);

        let reach = match self.allom.crown_shape {
            CrownShape::Conical => r_c * (1.05 - 0.85 * u),
            CrownShape::ColumnarFlame => r_c * (0.45 + 0.55 * 4.0 * u * (1.0 - u)),
            CrownShape::Umbrella => r_c * (0.65 + 0.40 * u),
            _ => r_c * (0.88 - 0.22 * u * u),
        };
        let len = reach * 0.84;

        // Crooked lateral kink at midpoint for Oak, Olive, and ScotsPine; sweeping dip-then-upturn for Spruce.
        let (mid_p, tip_p) = match self.allom.crown_shape {
            CrownShape::Conical => {
                let sweep_mid = cos_i - self.allom.branch_droop * 1.15;
                let sweep_tip = cos_i - self.allom.branch_droop * 0.35;
                (
                    [
                        base_p[0] + cos_az * sin_i * len * 0.52,
                        base_p[1] + sin_az * sin_i * len * 0.52,
                        base_p[2] + sweep_mid * len * 0.52,
                    ],
                    [
                        base_p[0] + cos_az * sin_i * len,
                        base_p[1] + sin_az * sin_i * len,
                        base_p[2] + sweep_tip * len,
                    ],
                )
            }
            CrownShape::BroadDome | CrownShape::GnarledSpreading | CrownShape::Umbrella => {
                let crook = (unit(self.tree_seed, STREAM_FOREST + 10, k as u64, 0) - 0.5) * 0.14;
                let (s_m, c_m) = sin_cos_turns(az + crook);
                (
                    [
                        base_p[0] + c_m * sin_i * len * 0.52,
                        base_p[1] + s_m * sin_i * len * 0.52,
                        base_p[2] + (cos_i + 0.08 * jitter) * len * 0.52,
                    ],
                    [
                        base_p[0] + cos_az * sin_i * len,
                        base_p[1] + sin_az * sin_i * len,
                        base_p[2] + (cos_i - self.allom.branch_droop) * len,
                    ],
                )
            }
            _ => (
                [
                    base_p[0] + cos_az * sin_i * len * 0.52,
                    base_p[1] + sin_az * sin_i * len * 0.52,
                    base_p[2] + cos_i * len * 0.52,
                ],
                [
                    base_p[0] + cos_az * sin_i * len,
                    base_p[1] + sin_az * sin_i * len,
                    base_p[2] + (cos_i - self.allom.branch_droop) * len,
                ],
            ),
        };

        let fork_tip = if self.allom.fork_order2 {
            let side_az = az + if k.is_multiple_of(2) { 0.12 } else { -0.12 };
            let (s_sa, c_sa) = sin_cos_turns(side_az);
            Some([
                mid_p[0] + c_sa * len * 0.48,
                mid_p[1] + s_sa * len * 0.48,
                mid_p[2] + (cos_i * 0.65 - self.allom.branch_droop * 0.45) * len * 0.48,
            ])
        } else {
            None
        };
        BranchFrame { u, base_p, mid_p, tip_p, fork_tip, stem_r, len }
    }

    fn bough_radii(&self, len: f64, u: f64) -> [f64; 3] {
        match self.allom.crown_shape {
            CrownShape::Conical => {
                // Lush tiered conifer whorl shelves overlapping continuously up into the spire.
                let r = (0.36 * len + 0.46 * self.height_scale * (1.0 - 0.25 * u)).clamp(0.48, 1.95);
                [r * 1.18, r * 1.18, (r * 0.64).max(0.46)]
            }
            CrownShape::Umbrella => {
                // Distinct flat-topped upper umbrella pads with voxel-safe vertical thickness.
                let r = (0.36 * len + 0.45 * self.height_scale).clamp(0.50, 2.05);
                [r * 1.32, r * 1.32, (r * 0.50).max(0.46)]
            }
            CrownShape::ColumnarFlame => {
                let r = (0.48 * len + 0.42 * self.height_scale).clamp(0.50, 1.20);
                [r * 0.82, r * 0.82, r * 1.50]
            }
            CrownShape::GnarledSpreading => {
                let r = (0.34 * len + 0.46 * self.height_scale).clamp(0.48, 2.15);
                [r * 1.18, r * 1.18, (r * 0.70).max(0.46)]
            }
            CrownShape::OvalOpen => {
                let r = (0.34 * len + 0.46 * self.height_scale).clamp(0.48, 2.05);
                [r * 0.95, r * 0.95, r * 1.15]
            }
            CrownShape::BroadDome | CrownShape::WeepingCurtain => {
                let r = (0.36 * len + 0.48 * self.height_scale).clamp(0.48, 2.35);
                [r * 1.12, r * 1.12, (r * 0.85).max(0.46)]
            }
        }
    }

    fn contains_wood(&self, lx: f64, ly: f64, lz: f64) -> bool {
        let p = [lx, ly, lz];
        let h = self.height;

        // 0. Flared root buttresses (`z = -ROOT_EMBED_M .. 1.2 m`) so trunks grip terrain naturally.
        if (-ROOT_EMBED_M..=1.35).contains(&lz) {
            let (buttress_count, buttresses) = self.buttress_capsules();
            for cap in &buttresses[..buttress_count] {
                if cap.contains(p) {
                    return true;
                }
            }
        }

        // 1. Order-0 central stem (5 segments from -ROOT_EMBED_M up to leader_frac * H).
        const STEM_SEGS: usize = 5;
        let mut prev = self.stem_point(0.0);
        for s in 1..=STEM_SEGS {
            let cur = self.stem_point(s as f64 / STEM_SEGS as f64);
            let r_max = prev.1.max(cur.1);
            let z_lo = prev.0[2].min(cur.0[2]) - r_max;
            let z_hi = prev.0[2].max(cur.0[2]) + r_max;
            if lz >= z_lo && lz <= z_hi && in_tapered_capsule(p, prev.0, prev.1, cur.0, cur.1) {
                return true;
            }
            prev = cur;
        }

        // 2. Order-1 primary branches with collar flares at `base_p` (and optional order-2 forks).
        if lz < 0.0 || lz > h + 0.5 {
            return false;
        }
        for k in 0..self.allom.branch_count {
            let bf = self.branch_frame(k);
            let (br_collar, br_r0, br_r1, br_r2) = branch_wood_radii(bf.stem_r, self.size);
            let collar_p = lerp3(bf.base_p, bf.mid_p, 0.25);

            if in_tapered_capsule(p, bf.base_p, br_collar, collar_p, br_r0)
                || in_tapered_capsule(p, collar_p, br_r0, bf.mid_p, br_r1)
                || in_tapered_capsule(p, bf.mid_p, br_r1, bf.tip_p, br_r2)
            {
                return true;
            }
            if let Some(fork_tip) = bf.fork_tip
                && in_tapered_capsule(
                    p,
                    bf.mid_p,
                    (br_r1 * 0.88).max(0.18),
                    fork_tip,
                    (br_r2 * 0.90).max(0.18),
                )
            {
                return true;
            }
        }
        false
    }

    fn foliage_tone(&self, lx: f64, ly: f64, lz: f64) -> Option<FoliageTone> {
        let h = self.height;
        if lz < 0.0 || lz > h + self.crown_pad_z {
            return None;
        }
        let r2 = lx * lx + ly * ly;
        if r2 > self.max_r * self.max_r {
            return None;
        }
        let p = [lx, ly, lz];
        let noise_seed = self.tree_seed ^ CANOPY_HASH_SALT;
        let is_flame = matches!(self.allom.crown_shape, CrownShape::ColumnarFlame);
        let wavelength = if is_flame {
            (0.65 + 0.10 * self.height_scale).clamp(0.5, 1.5)
        } else {
            (0.90 + 0.15 * self.height_scale).clamp(0.5, 2.0)
        };
        let amp = if is_flame { 0.26 } else { 0.18 };
        let h_cb = h * self.allom.crown_base_frac;
        let crown_frac_z = ((lz - h_cb) / (h - h_cb).max(0.2)).clamp(0.0, 1.0);

        let mut tone: Option<FoliageTone> = None;

        // Leader apex cluster anchored directly on top of the central stem.
        let (apex_count, apex_boughs) = self.apex_boughs();
        for bough in &apex_boughs[..apex_count] {
            tone = merge_tone(
                tone,
                in_noisy_bough_toned(p, bough.c, bough.r, wavelength, amp, noise_seed, crown_frac_z),
            );
        }

        // Branch-anchored bough ellipsoids (`t0..tip_p`, `fork_tip`, and weeping curtains).
        for k in 0..self.allom.branch_count {
            let bf = self.branch_frame(k);
            let r = self.bough_radii(bf.len, bf.u);
            let pad_xy = r[0].max(r[1]) * (1.0 + amp) + 0.05;
            let pad_z = r[2] * (1.0 + amp) + 0.05;
            let (c0, c1, c2) = self.branch_bough_centers(&bf);

            let min_x = c0[0].min(c1[0]).min(c2[0]).min(bf.fork_tip.map_or(c2[0], |f| f[0])) - pad_xy;
            let max_x = c0[0].max(c1[0]).max(c2[0]).max(bf.fork_tip.map_or(c2[0], |f| f[0])) + pad_xy;
            let min_y = c0[1].min(c1[1]).min(c2[1]).min(bf.fork_tip.map_or(c2[1], |f| f[1])) - pad_xy;
            let max_y = c0[1].max(c1[1]).max(c2[1]).max(bf.fork_tip.map_or(c2[1], |f| f[1])) + pad_xy;
            let curtain_drop = if matches!(self.allom.crown_shape, CrownShape::WeepingCurtain) {
                (0.45 * h).max(pad_z)
            } else {
                0.0
            };
            let min_z =
                c0[2].min(c1[2]).min(c2[2]).min(bf.fork_tip.map_or(c2[2], |f| f[2])) - pad_z - curtain_drop;
            let max_z = c0[2].max(c1[2]).max(c2[2]).max(bf.fork_tip.map_or(c2[2], |f| f[2])) + pad_z;

            if lx < min_x || lx > max_x || ly < min_y || ly > max_y || lz < min_z || lz > max_z {
                continue;
            }

            tone = merge_tone(
                tone,
                in_noisy_bough_toned(
                    p,
                    c0,
                    [r[0] * 0.88, r[1] * 0.88, r[2] * 0.88],
                    wavelength,
                    amp,
                    noise_seed,
                    crown_frac_z,
                ),
            );
            tone =
                merge_tone(tone, in_noisy_bough_toned(p, c1, r, wavelength, amp, noise_seed, crown_frac_z));
            if matches!(self.allom.crown_shape, CrownShape::Conical) {
                let c_mid_tip = lerp3(bf.mid_p, bf.tip_p, 0.5);
                tone = merge_tone(
                    tone,
                    in_noisy_bough_toned(p, c_mid_tip, r, wavelength, amp, noise_seed, crown_frac_z),
                );
            }
            tone =
                merge_tone(tone, in_noisy_bough_toned(p, c2, r, wavelength, amp, noise_seed, crown_frac_z));
            if let Some(fork_tip) = bf.fork_tip {
                let fr = [r[0] * 0.90, r[1] * 0.90, r[2] * 0.90];
                tone = merge_tone(
                    tone,
                    in_noisy_bough_toned(p, fork_tip, fr, wavelength, amp, noise_seed, crown_frac_z),
                );
            }
            if matches!(self.allom.crown_shape, CrownShape::WeepingCurtain) {
                let crz = (r[2] * 1.15).max(0.65);
                let cr = [(r[0] * 0.60).max(0.46), (r[1] * 0.60).max(0.46), crz];
                let z_bot = (0.22 * h + crz * 1.26).max(0.35 + crz * 1.26);
                for anchor in [bf.tip_p, bf.fork_tip.unwrap_or(bf.tip_p)] {
                    if anchor[2] > z_bot {
                        let span = anchor[2] - z_bot;
                        let step = (crz * 1.10).max(0.55);
                        let count = ((span / step).ceil() as usize).clamp(1, 5);
                        for s in 1..=count {
                            let cz = (anchor[2] - s as f64 * (span / count as f64)).max(z_bot);
                            tone = merge_tone(
                                tone,
                                in_noisy_bough_toned(
                                    p,
                                    [anchor[0], anchor[1], cz],
                                    cr,
                                    wavelength,
                                    amp,
                                    noise_seed,
                                    crown_frac_z,
                                ),
                            );
                        }
                    }
                    if bf.fork_tip.is_none() {
                        break;
                    }
                }
            }
            if tone == Some(FoliageTone::Tip) {
                return tone;
            }
        }
        tone
    }

    fn contains_foliage_hit(&self, lx: f64, ly: f64, lz: f64) -> bool {
        let h = self.height;
        if lz < 0.0 || lz > h + self.crown_pad_z {
            return false;
        }
        if lx * lx + ly * ly > self.max_r * self.max_r {
            return false;
        }
        let p = [lx, ly, lz];
        let noise_seed = self.tree_seed ^ CANOPY_HASH_SALT;
        let is_flame = matches!(self.allom.crown_shape, CrownShape::ColumnarFlame);
        let wavelength = if is_flame {
            (0.65 + 0.10 * self.height_scale).clamp(0.5, 1.5)
        } else {
            (0.90 + 0.15 * self.height_scale).clamp(0.5, 2.0)
        };
        let amp = if is_flame { 0.26 } else { 0.18 };
        let (apex_count, apex_boughs) = self.apex_boughs();
        for bough in &apex_boughs[..apex_count] {
            if in_noisy_bough_hit(p, bough.c, bough.r, wavelength, amp, noise_seed) {
                return true;
            }
        }

        for k in 0..self.allom.branch_count {
            let bf = self.branch_frame(k);
            let r = self.bough_radii(bf.len, bf.u);
            let pad_xy = r[0].max(r[1]) * (1.0 + amp) + 0.05;
            let pad_z = r[2] * (1.0 + amp) + 0.05;
            let (c0, c1, c2) = self.branch_bough_centers(&bf);

            let min_x = c0[0].min(c1[0]).min(c2[0]).min(bf.fork_tip.map_or(c2[0], |f| f[0])) - pad_xy;
            let max_x = c0[0].max(c1[0]).max(c2[0]).max(bf.fork_tip.map_or(c2[0], |f| f[0])) + pad_xy;
            let min_y = c0[1].min(c1[1]).min(c2[1]).min(bf.fork_tip.map_or(c2[1], |f| f[1])) - pad_xy;
            let max_y = c0[1].max(c1[1]).max(c2[1]).max(bf.fork_tip.map_or(c2[1], |f| f[1])) + pad_xy;
            let curtain_drop = if matches!(self.allom.crown_shape, CrownShape::WeepingCurtain) {
                (0.45 * h).max(pad_z)
            } else {
                0.0
            };
            let min_z =
                c0[2].min(c1[2]).min(c2[2]).min(bf.fork_tip.map_or(c2[2], |f| f[2])) - pad_z - curtain_drop;
            let max_z = c0[2].max(c1[2]).max(c2[2]).max(bf.fork_tip.map_or(c2[2], |f| f[2])) + pad_z;

            if lx < min_x || lx > max_x || ly < min_y || ly > max_y || lz < min_z || lz > max_z {
                continue;
            }
            if in_noisy_bough_hit(p, c0, [r[0] * 0.88, r[1] * 0.88, r[2] * 0.88], wavelength, amp, noise_seed)
                || in_noisy_bough_hit(p, c1, r, wavelength, amp, noise_seed)
                || (matches!(self.allom.crown_shape, CrownShape::Conical)
                    && in_noisy_bough_hit(p, lerp3(bf.mid_p, bf.tip_p, 0.5), r, wavelength, amp, noise_seed))
                || in_noisy_bough_hit(p, c2, r, wavelength, amp, noise_seed)
                || bf.fork_tip.is_some_and(|ft| {
                    in_noisy_bough_hit(
                        p,
                        ft,
                        [r[0] * 0.90, r[1] * 0.90, r[2] * 0.90],
                        wavelength,
                        amp,
                        noise_seed,
                    )
                })
            {
                return true;
            }
            if matches!(self.allom.crown_shape, CrownShape::WeepingCurtain) {
                let crz = (r[2] * 1.15).max(0.65);
                let cr = [(r[0] * 0.60).max(0.46), (r[1] * 0.60).max(0.46), crz];
                let z_bot = (0.22 * h + crz * 1.26).max(0.35 + crz * 1.26);
                for anchor in [bf.tip_p, bf.fork_tip.unwrap_or(bf.tip_p)] {
                    if anchor[2] > z_bot {
                        let span = anchor[2] - z_bot;
                        let step = (crz * 1.10).max(0.55);
                        let count = ((span / step).ceil() as usize).clamp(1, 5);
                        for s in 1..=count {
                            let cz = (anchor[2] - s as f64 * (span / count as f64)).max(z_bot);
                            if in_noisy_bough_hit(
                                p,
                                [anchor[0], anchor[1], cz],
                                cr,
                                wavelength,
                                amp,
                                noise_seed,
                            ) {
                                return true;
                            }
                        }
                    }
                    if bf.fork_tip.is_none() {
                        break;
                    }
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    #[test]
    fn forest_all_species_single_sample_26_connected_to_trunk_at_35cm_and_50cm() {
        for species in ALL_TREE_SPECIES {
            for size in ALL_TREE_SIZES {
                let cells: &[f64] = match size {
                    TreeSize::Sapling => &[0.35],
                    TreeSize::Medium | TreeSize::OldGrowth => &[0.35, 0.50],
                };
                for &cell in cells {
                    let eval = ForestEvaluator::new(
                        [-1.8, -1.8],
                        [-0.2, -0.2],
                        Expr::Const(0.0),
                        2500.0,
                        -5.0,
                        5.0,
                        1.0,
                        [0.0, 1.0, 0.0],
                        vec![ForestSpecies { species, size: Some(size), weight: 1.0 }],
                        4242,
                        keyed(4242, STREAM_FOREST, 7, 0),
                        Some(3),
                        Some(4),
                    );
                    let b = eval.bounds();
                    let nx = ((b.hi.x - b.lo.x) / cell).ceil() as usize + 2;
                    let ny = ((b.hi.y - b.lo.y) / cell).ceil() as usize + 2;
                    let nz = ((b.hi.z - b.lo.z) / cell).ceil() as usize + 2;
                    let idx = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;
                    let mut kind = vec![0u8; nx * ny * nz];
                    let mut visited = vec![false; nx * ny * nz];
                    let mut queue = VecDeque::new();
                    let mut wood_count = 0usize;
                    let mut foliage_count = 0usize;

                    for iz in 0..nz {
                        let z = b.lo.z + (iz as f64 + 0.5) * cell;
                        for iy in 0..ny {
                            let y = b.lo.y + (iy as f64 + 0.5) * cell;
                            for ix in 0..nx {
                                let x = b.lo.x + (ix as f64 + 0.5) * cell;
                                let p = Vec3::new(x, y, z);
                                let id = idx(ix, iy, iz);
                                if eval.contains_wood(p) {
                                    kind[id] = 1;
                                    wood_count += 1;
                                    // Seed BFS from root/ground trunk voxels only (`z <= 0.6 m`).
                                    if z <= 0.6 {
                                        visited[id] = true;
                                        queue.push_back((ix, iy, iz));
                                    }
                                } else if eval.contains_foliage(p) {
                                    kind[id] = 2;
                                    foliage_count += 1;
                                }
                            }
                        }
                    }

                    assert!(
                        wood_count > 5 && foliage_count > 10 && !queue.is_empty(),
                        "{species:?}/{size:?} at cell={cell}: wood={wood_count}, foliage={foliage_count}, roots={}",
                        queue.len()
                    );

                    let mut reached_wood = queue.len();
                    let mut reached_foliage = 0usize;
                    while let Some((ix, iy, iz)) = queue.pop_front() {
                        for dz in -1isize..=1 {
                            let nz_i = iz as isize + dz;
                            if nz_i < 0 || nz_i >= nz as isize {
                                continue;
                            }
                            for dy in -1isize..=1 {
                                let ny_i = iy as isize + dy;
                                if ny_i < 0 || ny_i >= ny as isize {
                                    continue;
                                }
                                for dx in -1isize..=1 {
                                    let nx_i = ix as isize + dx;
                                    if nx_i < 0 || nx_i >= nx as isize {
                                        continue;
                                    }
                                    let nid = idx(nx_i as usize, ny_i as usize, nz_i as usize);
                                    if !visited[nid] && kind[nid] != 0 {
                                        visited[nid] = true;
                                        if kind[nid] == 1 {
                                            reached_wood += 1;
                                        } else {
                                            reached_foliage += 1;
                                        }
                                        queue.push_back((nx_i as usize, ny_i as usize, nz_i as usize));
                                    }
                                }
                            }
                        }
                    }

                    assert_eq!(
                        reached_wood,
                        wood_count,
                        "{species:?}/{size:?} at cell={cell}: {} disconnected wood voxels out of {wood_count}",
                        wood_count - reached_wood
                    );
                    assert_eq!(
                        reached_foliage,
                        foliage_count,
                        "{species:?}/{size:?} at cell={cell}: {} floating foliage voxels out of {foliage_count}",
                        foliage_count - reached_foliage
                    );
                }
            }
        }
    }
}
