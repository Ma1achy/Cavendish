//! Procedural multi-species, multi-size voxel trees and spatial-hash forests (`Layer::Forest`).
//!
//! Each tree is evaluated purely from `(species, size, tree_seed)` in its local ground frame
//! `(lx, ly, lz)` with zero heap allocations per point query, zero `HashMap`s, zero `unsafe`,
//! and zero platform transcendentals (only IEEE-754 `+ − × ÷ √ floor ceil abs min max clamp`,
//! [`crate::trig::sin_cos_turns`], [`crate::cadence::keyed`], and [`crate::density::hash3`]).

use crate::Vec3;
use crate::cadence::{STREAM_FOREST, keyed, unit};
use crate::density::hash3;
use crate::recipe::Expr;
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
    clump_spacing: f64,
    fill_percent: f64,
}

const fn allometry(species: TreeSpecies, size: TreeSize) -> SpeciesAllometry {
    match (species, size) {
        // Oak: thick flared bole, crooked spreading scaffolds, broad multi-lobed dome.
        (TreeSpecies::Oak, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 6.0,
            trunk_base_r: 0.11,
            trunk_top_r: 0.04,
            leader_frac: 0.80,
            crown_base_frac: 0.40,
            crown_radius_m: 1.8,
            trunk_meander_frac: 0.03,
            branch_count: 6,
            branch_incl_turns: 0.17,
            branch_droop: 0.05,
            fork_order2: true,
            crown_shape: CrownShape::BroadDome,
            clump_spacing: 0.55,
            fill_percent: 58.0,
        },
        (TreeSpecies::Oak, TreeSize::Medium) => SpeciesAllometry {
            height_m: 18.0,
            trunk_base_r: 0.30,
            trunk_top_r: 0.09,
            leader_frac: 0.75,
            crown_base_frac: 0.32,
            crown_radius_m: 5.8,
            trunk_meander_frac: 0.04,
            branch_count: 8,
            branch_incl_turns: 0.19,
            branch_droop: 0.10,
            fork_order2: true,
            crown_shape: CrownShape::BroadDome,
            clump_spacing: 0.65,
            fill_percent: 56.0,
        },
        (TreeSpecies::Oak, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 25.0,
            trunk_base_r: 0.62,
            trunk_top_r: 0.14,
            leader_frac: 0.70,
            crown_base_frac: 0.28,
            crown_radius_m: 8.8,
            trunk_meander_frac: 0.05,
            branch_count: 10,
            branch_incl_turns: 0.21,
            branch_droop: 0.15,
            fork_order2: true,
            crown_shape: CrownShape::BroadDome,
            clump_spacing: 0.70,
            fill_percent: 54.0,
        },
        // NorwaySpruce: straight leader, tiered drooping whorls, dense conical spire.
        (TreeSpecies::NorwaySpruce, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 6.0,
            trunk_base_r: 0.09,
            trunk_top_r: 0.03,
            leader_frac: 0.94,
            crown_base_frac: 0.20,
            crown_radius_m: 1.3,
            trunk_meander_frac: 0.0,
            branch_count: 8,
            branch_incl_turns: 0.20,
            branch_droop: 0.12,
            fork_order2: false,
            crown_shape: CrownShape::Conical,
            clump_spacing: 0.50,
            fill_percent: 66.0,
        },
        (TreeSpecies::NorwaySpruce, TreeSize::Medium) => SpeciesAllometry {
            height_m: 22.0,
            trunk_base_r: 0.24,
            trunk_top_r: 0.05,
            leader_frac: 0.95,
            crown_base_frac: 0.24,
            crown_radius_m: 3.3,
            trunk_meander_frac: 0.0,
            branch_count: 12,
            branch_incl_turns: 0.21,
            branch_droop: 0.20,
            fork_order2: false,
            crown_shape: CrownShape::Conical,
            clump_spacing: 0.60,
            fill_percent: 64.0,
        },
        (TreeSpecies::NorwaySpruce, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 34.0,
            trunk_base_r: 0.42,
            trunk_top_r: 0.07,
            leader_frac: 0.95,
            crown_base_frac: 0.28,
            crown_radius_m: 4.6,
            trunk_meander_frac: 0.0,
            branch_count: 14,
            branch_incl_turns: 0.22,
            branch_droop: 0.25,
            fork_order2: false,
            crown_shape: CrownShape::Conical,
            clump_spacing: 0.65,
            fill_percent: 62.0,
        },
        // MediterraneanCypress: narrow fastigiate flame/column, tightly ascending limbs.
        (TreeSpecies::MediterraneanCypress, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 5.0,
            trunk_base_r: 0.08,
            trunk_top_r: 0.03,
            leader_frac: 0.94,
            crown_base_frac: 0.12,
            crown_radius_m: 0.55,
            trunk_meander_frac: 0.0,
            branch_count: 6,
            branch_incl_turns: 0.04,
            branch_droop: -0.05,
            fork_order2: false,
            crown_shape: CrownShape::ColumnarFlame,
            clump_spacing: 0.45,
            fill_percent: 72.0,
        },
        (TreeSpecies::MediterraneanCypress, TreeSize::Medium) => SpeciesAllometry {
            height_m: 16.0,
            trunk_base_r: 0.18,
            trunk_top_r: 0.04,
            leader_frac: 0.95,
            crown_base_frac: 0.14,
            crown_radius_m: 1.15,
            trunk_meander_frac: 0.0,
            branch_count: 10,
            branch_incl_turns: 0.04,
            branch_droop: -0.08,
            fork_order2: false,
            crown_shape: CrownShape::ColumnarFlame,
            clump_spacing: 0.50,
            fill_percent: 70.0,
        },
        (TreeSpecies::MediterraneanCypress, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 24.0,
            trunk_base_r: 0.34,
            trunk_top_r: 0.06,
            leader_frac: 0.95,
            crown_base_frac: 0.16,
            crown_radius_m: 1.65,
            trunk_meander_frac: 0.0,
            branch_count: 12,
            branch_incl_turns: 0.04,
            branch_droop: -0.10,
            fork_order2: false,
            crown_shape: CrownShape::ColumnarFlame,
            clump_spacing: 0.55,
            fill_percent: 68.0,
        },
        // Olive: short gnarled twisted bole, wide airy Mediterranean dome.
        (TreeSpecies::Olive, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 3.4,
            trunk_base_r: 0.10,
            trunk_top_r: 0.04,
            leader_frac: 0.65,
            crown_base_frac: 0.35,
            crown_radius_m: 1.2,
            trunk_meander_frac: 0.06,
            branch_count: 5,
            branch_incl_turns: 0.16,
            branch_droop: 0.04,
            fork_order2: true,
            crown_shape: CrownShape::GnarledSpreading,
            clump_spacing: 0.50,
            fill_percent: 50.0,
        },
        (TreeSpecies::Olive, TreeSize::Medium) => SpeciesAllometry {
            height_m: 6.5,
            trunk_base_r: 0.25,
            trunk_top_r: 0.08,
            leader_frac: 0.62,
            crown_base_frac: 0.30,
            crown_radius_m: 3.1,
            trunk_meander_frac: 0.08,
            branch_count: 6,
            branch_incl_turns: 0.18,
            branch_droop: 0.06,
            fork_order2: true,
            crown_shape: CrownShape::GnarledSpreading,
            clump_spacing: 0.55,
            fill_percent: 48.0,
        },
        (TreeSpecies::Olive, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 9.5,
            trunk_base_r: 0.52,
            trunk_top_r: 0.12,
            leader_frac: 0.58,
            crown_base_frac: 0.26,
            crown_radius_m: 4.5,
            trunk_meander_frac: 0.09,
            branch_count: 8,
            branch_incl_turns: 0.20,
            branch_droop: 0.08,
            fork_order2: true,
            crown_shape: CrownShape::GnarledSpreading,
            clump_spacing: 0.60,
            fill_percent: 46.0,
        },
        // WeepingWillow: thick short trunk, arching boughs, long vertical weeping curtains.
        (TreeSpecies::WeepingWillow, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 5.0,
            trunk_base_r: 0.10,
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
            clump_spacing: 0.55,
            fill_percent: 54.0,
        },
        (TreeSpecies::WeepingWillow, TreeSize::Medium) => SpeciesAllometry {
            height_m: 13.0,
            trunk_base_r: 0.26,
            trunk_top_r: 0.08,
            leader_frac: 0.70,
            crown_base_frac: 0.28,
            crown_radius_m: 5.0,
            trunk_meander_frac: 0.05,
            branch_count: 8,
            branch_incl_turns: 0.16,
            branch_droop: 0.55,
            fork_order2: true,
            crown_shape: CrownShape::WeepingCurtain,
            clump_spacing: 0.60,
            fill_percent: 52.0,
        },
        (TreeSpecies::WeepingWillow, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 17.0,
            trunk_base_r: 0.44,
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
            clump_spacing: 0.65,
            fill_percent: 50.0,
        },
        // Birch: slender clean stem, acute ascending branches, airy oval crown.
        (TreeSpecies::Birch, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 6.0,
            trunk_base_r: 0.07,
            trunk_top_r: 0.025,
            leader_frac: 0.88,
            crown_base_frac: 0.42,
            crown_radius_m: 1.1,
            trunk_meander_frac: 0.02,
            branch_count: 6,
            branch_incl_turns: 0.10,
            branch_droop: 0.10,
            fork_order2: true,
            crown_shape: CrownShape::OvalOpen,
            clump_spacing: 0.55,
            fill_percent: 42.0,
        },
        (TreeSpecies::Birch, TreeSize::Medium) => SpeciesAllometry {
            height_m: 16.0,
            trunk_base_r: 0.16,
            trunk_top_r: 0.04,
            leader_frac: 0.86,
            crown_base_frac: 0.45,
            crown_radius_m: 3.0,
            trunk_meander_frac: 0.025,
            branch_count: 8,
            branch_incl_turns: 0.10,
            branch_droop: 0.15,
            fork_order2: true,
            crown_shape: CrownShape::OvalOpen,
            clump_spacing: 0.60,
            fill_percent: 40.0,
        },
        (TreeSpecies::Birch, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 22.0,
            trunk_base_r: 0.28,
            trunk_top_r: 0.06,
            leader_frac: 0.85,
            crown_base_frac: 0.48,
            crown_radius_m: 4.2,
            trunk_meander_frac: 0.03,
            branch_count: 10,
            branch_incl_turns: 0.11,
            branch_droop: 0.18,
            fork_order2: true,
            crown_shape: CrownShape::OvalOpen,
            clump_spacing: 0.65,
            fill_percent: 38.0,
        },
        // ScotsPine: tall clear lower bole, umbrella upper crown.
        (TreeSpecies::ScotsPine, TreeSize::Sapling) => SpeciesAllometry {
            height_m: 5.5,
            trunk_base_r: 0.09,
            trunk_top_r: 0.03,
            leader_frac: 0.90,
            crown_base_frac: 0.42,
            crown_radius_m: 1.4,
            trunk_meander_frac: 0.015,
            branch_count: 6,
            branch_incl_turns: 0.14,
            branch_droop: 0.02,
            fork_order2: false,
            crown_shape: CrownShape::Umbrella,
            clump_spacing: 0.55,
            fill_percent: 54.0,
        },
        (TreeSpecies::ScotsPine, TreeSize::Medium) => SpeciesAllometry {
            height_m: 20.0,
            trunk_base_r: 0.21,
            trunk_top_r: 0.06,
            leader_frac: 0.88,
            crown_base_frac: 0.58,
            crown_radius_m: 3.6,
            trunk_meander_frac: 0.02,
            branch_count: 8,
            branch_incl_turns: 0.16,
            branch_droop: 0.04,
            fork_order2: true,
            crown_shape: CrownShape::Umbrella,
            clump_spacing: 0.65,
            fill_percent: 52.0,
        },
        (TreeSpecies::ScotsPine, TreeSize::OldGrowth) => SpeciesAllometry {
            height_m: 28.0,
            trunk_base_r: 0.36,
            trunk_top_r: 0.09,
            leader_frac: 0.86,
            crown_base_frac: 0.62,
            crown_radius_m: 5.0,
            trunk_meander_frac: 0.025,
            branch_count: 10,
            branch_incl_turns: 0.18,
            branch_droop: 0.05,
            fork_order2: true,
            crown_shape: CrownShape::Umbrella,
            clump_spacing: 0.70,
            fill_percent: 50.0,
        },
    }
}

/// Precomputed forest evaluator stored inside [`super::LayerSolid`] (for bounds/cover/contains).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ForestEvaluator {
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
    cell_m: f64,
    max_r: f64,
    max_h: f64,
    z_base_lo: f64,
    z_base_hi: f64,
    has_valid_z: bool,
}

#[derive(Clone, Copy)]
struct TreeInstance {
    tx: f64,
    ty: f64,
    z_ground: f64,
    allom: SpeciesAllometry,
    height_scale: f64,
    yaw_turns: f64,
    tree_seed: u64,
    max_r: f64,
    height: f64,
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
    ) -> Self {
        let cell_m = (10_000.0 / density_per_ha.max(1.0e-3)).sqrt();
        let summary = surface.summary();
        let s_lo = summary.lo - 2.0 * summary.rounding;
        let s_hi = summary.hi + 2.0 * summary.rounding;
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
                let clump_r = 0.50 * a.clump_spacing;
                let r = a.crown_radius_m * 1.15 + meander + clump_r + 0.25;
                max_r = max_r.max(r);
                max_h = max_h.max(h + clump_r + 0.25);
            }
        }
        Self {
            lo,
            hi,
            surface,
            density_per_ha,
            min_elevation,
            max_elevation,
            max_slope,
            size_weights,
            species,
            surface_seed,
            seed,
            cell_m,
            max_r,
            max_h,
            z_base_lo,
            z_base_hi,
            has_valid_z,
        }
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
        let clump_r = 0.50 * allom.clump_spacing;
        let max_r = allom.crown_radius_m * height_scale + meander + clump_r + 0.25;
        Some(TreeInstance { tx, ty, z_ground: 0.0, allom, height_scale, yaw_turns, tree_seed, max_r, height })
    }

    /// Evaluates ground elevation and slope for a candidate that passed horizontal proximity.
    fn place_on_surface(&self, cand: &mut TreeInstance) -> bool {
        let z = self.surface.eval(cand.tx, cand.ty, self.surface_seed);
        if z < self.min_elevation || z > self.max_elevation {
            return false;
        }
        let h = 0.5;
        let dz_dx = self.surface.eval(cand.tx + h, cand.ty, self.surface_seed)
            - self.surface.eval(cand.tx - h, cand.ty, self.surface_seed);
        let dz_dy = self.surface.eval(cand.tx, cand.ty + h, self.surface_seed)
            - self.surface.eval(cand.tx, cand.ty - h, self.surface_seed);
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

    pub(crate) fn contains_foliage(&self, p: Vec3) -> bool {
        if !self.has_valid_z || p.z < self.z_base_lo - ROOT_EMBED_M || p.z > self.z_base_hi + self.max_h {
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
                if lz >= 0.0 && lz <= tree.height + 0.5 && tree.contains_foliage(dx, dy, lz) {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn contains_any(&self, p: Vec3) -> bool {
        self.contains_wood(p) || self.contains_foliage(p)
    }

    pub(crate) fn cover(&self, b: &Aabb) -> Cover {
        if !self.has_valid_z || !b.overlaps(&self.bounds()) {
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
                let clump_r = 0.50 * tree.allom.clump_spacing;
                if b.hi.z >= tree.z_ground - ROOT_EMBED_M && b.lo.z <= tree.z_ground + tree.height + clump_r {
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
                let r = tree.allom.trunk_base_r * tree.height_scale
                    + tree.allom.trunk_meander_frac * tree.height
                    + 0.1;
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

impl TreeInstance {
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
        let r0 = self.allom.trunk_base_r * self.height_scale;
        let r1 = self.allom.trunk_top_r * self.height_scale;
        let flare = if frac < 0.15
            && matches!(
                self.allom.crown_shape,
                CrownShape::BroadDome | CrownShape::GnarledSpreading | CrownShape::WeepingCurtain
            ) {
            1.0 + 0.30 * (1.0 - frac / 0.15)
        } else {
            1.0
        };
        let r = (r0 + frac * (r1 - r0)) * flare;
        ([sx, sy, z], r)
    }

    fn contains_wood(&self, lx: f64, ly: f64, lz: f64) -> bool {
        let p = [lx, ly, lz];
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

        // 2. Order-1 primary branches (and optional order-2 forks).
        let h = self.height;
        let h_cb = h * self.allom.crown_base_frac;
        let leader = h * self.allom.leader_frac;
        if lz < 0.0 || lz > h + 0.5 {
            return false;
        }
        let n = self.allom.branch_count;
        let r_c = self.allom.crown_radius_m * self.height_scale;
        let (sin_i, cos_i) = sin_cos_turns(self.allom.branch_incl_turns);
        for k in 0..n {
            let u = (k as f64 + 0.5) / n as f64;
            let attach_z = h_cb + u * (leader * 0.94 - h_cb);
            let stem_frac = ((attach_z + ROOT_EMBED_M) / (leader + ROOT_EMBED_M)).clamp(0.0, 1.0);
            let (base_p, stem_r) = self.stem_point(stem_frac);
            let jitter = (unit(self.tree_seed, STREAM_FOREST + 7, k as u64, 0) - 0.5) * 0.08;
            let az = self.yaw_turns + k as f64 * GOLDEN_ANGLE_TURNS + jitter;
            let (sin_az, cos_az) = sin_cos_turns(az);

            // Species crown radial scale at this attachment height.
            let reach = match self.allom.crown_shape {
                CrownShape::Conical => r_c * (1.0 - 0.85 * u),
                CrownShape::ColumnarFlame => r_c * (0.45 + 0.55 * 4.0 * u * (1.0 - u)),
                CrownShape::Umbrella => r_c * (0.60 + 0.40 * u),
                _ => r_c * (0.85 - 0.25 * u * u),
            };
            let len = reach * 0.82;
            let mid_p = [
                base_p[0] + cos_az * sin_i * len * 0.52,
                base_p[1] + sin_az * sin_i * len * 0.52,
                base_p[2] + cos_i * len * 0.52,
            ];
            let tip_p = [
                base_p[0] + cos_az * sin_i * len,
                base_p[1] + sin_az * sin_i * len,
                base_p[2] + (cos_i - self.allom.branch_droop) * len,
            ];
            let br_r0 = (stem_r * 0.48).max(0.045);
            let br_r1 = (br_r0 * 0.55).max(0.03);
            let br_r2 = (br_r0 * 0.28).max(0.02);

            if in_tapered_capsule(p, base_p, br_r0, mid_p, br_r1)
                || in_tapered_capsule(p, mid_p, br_r1, tip_p, br_r2)
            {
                return true;
            }
            if self.allom.fork_order2 {
                let side_az = az + if k % 2 == 0 { 0.11 } else { -0.11 };
                let (s_sa, c_sa) = sin_cos_turns(side_az);
                let fork_tip = [
                    mid_p[0] + c_sa * len * 0.45,
                    mid_p[1] + s_sa * len * 0.45,
                    mid_p[2] + (cos_i * 0.6 - self.allom.branch_droop * 0.5) * len * 0.45,
                ];
                if in_tapered_capsule(p, mid_p, br_r1 * 0.8, fork_tip, br_r2 * 0.85) {
                    return true;
                }
            }
        }
        false
    }

    fn contains_foliage(&self, lx: f64, ly: f64, lz: f64) -> bool {
        let h = self.height;
        let h_cb = h * self.allom.crown_base_frac;
        let r_c = self.allom.crown_radius_m * self.height_scale;
        let clump = self.allom.clump_spacing;
        let crown_lo = match self.allom.crown_shape {
            CrownShape::WeepingCurtain => (0.10 * h).min(h_cb),
            _ => (h_cb - clump).max(0.4),
        };
        if lz < crown_lo || lz > h + 0.5 * clump {
            return false;
        }
        // Account for subtle trunk meander in crown centre.
        let frac = (lz / h).clamp(0.0, 1.0);
        let (stem_c, _) = self.stem_point(frac * self.allom.leader_frac);
        let dx = lx - stem_c[0];
        let dy = ly - stem_c[1];
        let r2 = dx * dx + dy * dy;
        let max_r_pad = r_c + 0.5 * clump;
        if r2 > max_r_pad * max_r_pad {
            return false;
        }

        // Snap to local clump lattice cell `(ci, cj, ck)` so clump radius <= 0.5 * clump is self-contained.
        let ci = (lx / clump).floor();
        let cj = (ly / clump).floor();
        let ck = (lz / clump).floor();
        let (cx, cy, cz) = ((ci + 0.5) * clump, (cj + 0.5) * clump, (ck + 0.5) * clump);
        let c_frac = (cz / h).clamp(0.0, 1.0);
        let (c_stem, _) = self.stem_point(c_frac * self.allom.leader_frac);
        let (cdx, cdy) = (cx - c_stem[0], cy - c_stem[1]);
        let cr = (cdx * cdx + cdy * cdy).sqrt();

        // Normalized radial/vertical crown coordinate `s in [0, 1]` inside the species envelope.
        let (inside_crown, s, is_curtain) = match self.allom.crown_shape {
            CrownShape::Conical => {
                if cz < h_cb || cz > h {
                    (false, 2.0, false)
                } else {
                    let u = (cz - h_cb) / (h - h_cb).max(0.1);
                    let r_env = (r_c * (1.0 - 0.88 * u)).max(0.25);
                    let s = cr / r_env;
                    (s <= 1.0, s, false)
                }
            }
            CrownShape::ColumnarFlame => {
                if cz < h_cb || cz > h {
                    (false, 2.0, false)
                } else {
                    let u = (cz - h_cb) / (h - h_cb).max(0.1);
                    let profile = (0.25 + 0.75 * 4.0 * u * (1.0 - u)).max(0.05).sqrt();
                    let r_env = (r_c * profile).max(0.22);
                    let s = cr / r_env;
                    (s <= 1.0, s, false)
                }
            }
            CrownShape::Umbrella => {
                if cz < h_cb || cz > h {
                    (false, 2.0, false)
                } else {
                    let u = (cz - h_cb) / (h - h_cb).max(0.1);
                    let r_env = r_c * (0.50 + 0.50 * (1.0 - (2.0 * u - 1.0) * (2.0 * u - 1.0)));
                    let v = (2.0 * u - 1.0).abs();
                    let s = (cr / r_env.max(0.3)).max(v * 0.92);
                    (s <= 1.0, s, false)
                }
            }
            CrownShape::BroadDome | CrownShape::GnarledSpreading | CrownShape::OvalOpen => {
                let z_mid = 0.5 * (h_cb + h);
                let z_half = (0.5 * (h - h_cb)).max(0.5);
                let ez = (cz - z_mid) / z_half;
                // Subtle azimuthal lobe modulation for organic billowing silhouette.
                let inv_r = if cr > 1.0e-6 { 1.0 / cr } else { 0.0 };
                let (ux, uy) = (cdx * inv_r, cdy * inv_r);
                let lobe = 1.0 + 0.14 * (ux * ux - uy * uy);
                let er = cr / (r_c * lobe).max(0.3);
                let s = (er * er + ez * ez).sqrt();
                (s <= 1.0, s, false)
            }
            CrownShape::WeepingCurtain => {
                let z_mid = 0.5 * (h_cb + h);
                let z_half = (0.5 * (h - h_cb)).max(0.5);
                let ez = (cz - z_mid) / z_half;
                let er = cr / r_c.max(0.3);
                let dome_s = (er * er + ez * ez).sqrt();
                if dome_s <= 1.0 {
                    (true, dome_s, false)
                } else if cz >= 0.12 * h && cz <= z_mid && (0.42..=1.0).contains(&er) {
                    // Outer pendulous curtain skirt hanging down from the dome.
                    let cur_s = 0.45 + 0.55 * ((er - 0.42) / 0.58);
                    (true, cur_s, true)
                } else {
                    (false, 2.0, false)
                }
            }
        };
        if !inside_crown {
            return false;
        }

        // Graded LAD occupancy: denser leafy outer shell (0.45..0.88), sparser deep core (<0.35)
        // and feathered outer boundary (>0.88).
        let grade = if s < 0.35 {
            0.72
        } else if s <= 0.88 {
            1.12
        } else {
            0.68
        };
        let threshold = (self.allom.fill_percent * grade).clamp(10.0, 92.0) as u64;
        let h_val = if is_curtain {
            // Vertical curtain strands correlate across z cells.
            hash3(ci as i64, cj as i64, (ck as i64).div_euclid(4), self.tree_seed ^ CANOPY_HASH_SALT) % 100
        } else {
            hash3(ci as i64, cj as i64, ck as i64, self.tree_seed ^ CANOPY_HASH_SALT) % 100
        };
        if h_val >= threshold {
            return false;
        }

        // Graded clump radius: slightly larger in mid-shell, finer at outer tips (<= 0.50 * clump).
        let clump_r = clump
            * if s > 0.82 {
                0.38
            } else if s < 0.35 {
                0.44
            } else {
                0.50
            };
        let (qx, qy, qz) = (lx - cx, ly - cy, lz - cz);
        qx * qx + qy * qy + qz * qz <= clump_r * clump_r
    }
}
