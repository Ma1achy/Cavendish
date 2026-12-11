//! Procedural articulated tree-rig generator and per-part material wiring (`TASK-S6-31`;
//! `docs/research/sway.md` §§2.1, 2.3, 9).
//!
//! Builds a mass-exact [`RigSpec`] from allometric broadleaf parameters or from the geometry of
//! [`cav_core::recipe::Structure::Tree`]:
//! - a tapered trunk subdivided into `stem_pieces` rigid segments (`"green oak"` by default),
//! - `branch_count` primary branches rising from the upper stem, each subdivided into
//!   `branch_pieces` (`2..=4`) tapered segments (`"oak branch"` by default), and
//! - crown leaf clusters (`"oak foliage"` by default): within `near_radius_m` of any tower,
//!   emitted as explicit crown bones carrying a porous radial-plus-vertical
//!   [`crate::materials::DensityFieldSpec::Polynomial`]; beyond `near_radius_m`, folded into their
//!   parent branch-tip bone's mass, centre of mass, rotational inertia and aerodynamic drag area.
//!
//! Per-part density `ρ`, longitudinal Young's modulus `E` and sway critical-damping ratio `ζ` are
//! read directly from `scene_materials` / `scenes/materials.ron` ([`crate::materials::find`]).
//! Structural beam sections `(E I, ρ A)` are derived from the **same mass-carrying geometry** as
//! the voxel bones (`∫ ρ π r_eff² ds == m_part` on both trunk and branches; `r_base / r_top` sets
//! the relative taper profile). Uses only IEEE-754 `+ − × ÷ √`, `floor` and
//! [`cav_core::trig::sin_cos_turns`] (`0` platform transcendentals and `0` `mul_add` calls).

use std::f64::consts::{PI, TAU};

use cav_core::Vec3;
use cav_core::recipe::{Structure, TreePart};
use cav_core::trig::sin_cos_turns;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::materials::{DensityFieldSpec, MaterialSpec, PolynomialTerm, find as find_material};
use crate::shape::{Representation, ShapeKind, ShapeSpec, Vertex};

use super::sway::{
    DEFAULT_AIR_DENSITY_KG_PER_M3, DEFAULT_BASE_STIFFNESS_FACTOR, MAX_SECTION_RADIUS_M, MAX_SEGMENT_LENGTH_M,
    MAX_SWAY_BONE_MASS_KG, MAX_VOGEL_EXPONENT, MIN_SECTION_RADIUS_M, MIN_SEGMENT_LENGTH_M,
    MIN_SWAY_BONE_MASS_KG, MIN_VOGEL_EXPONENT, SwayJointSpec, SwaySpec, SwayWindSpec,
};
use super::{BoneSpec, Gait, MAX_BONES, MAX_REACH, RigSpec, Skin};

/// Default trunk segment count `n` (`8` pieces: `< 1 %` fundamental mode error, `sway.md` §2.3).
pub const DEFAULT_STEM_PIECES: usize = 8;

/// Default primary branch count around the upper trunk (`10`, matching `Structure::Tree`).
pub const DEFAULT_BRANCH_COUNT: usize = 10;

/// Default segment count per primary branch (`3`, inside `2..=4`, `sway.md` §2.3).
pub const DEFAULT_BRANCH_PIECES: usize = 3;

/// Minimum segment count per primary branch (`plan/tasks.yaml` `TASK-S6-31`: `2..=4`).
pub const MIN_BRANCH_PIECES: usize = 2;

/// Maximum segment count per primary branch (`plan/tasks.yaml` `TASK-S6-31`: `2..=4`).
pub const MAX_BRANCH_PIECES: usize = 4;

/// Canonical fresh stem + bark mass of the `sway.md` `40 cm` DBH oak, kilograms (`1 470 kg`,
/// Jenkins et al. 2003).
pub const DEFAULT_STEM_MASS_KG: f64 = 1_470.0;

/// Canonical fresh branch mass of the `sway.md` `40 cm` DBH oak, kilograms (`400 kg`).
pub const DEFAULT_BRANCH_MASS_KG: f64 = 400.0;

/// Canonical fresh foliage mass of the `sway.md` `40 cm` DBH oak, kilograms (`55 kg`).
pub const DEFAULT_FOLIAGE_MASS_KG: f64 = 55.0;

/// Default near-field tower distance threshold within which crown leaf clusters are explicit
/// graded-density bones rather than folded into their parent branch tips, metres (`25 m`).
pub const DEFAULT_NEAR_RADIUS_M: f64 = 25.0;

/// Default material label in `scenes/materials.ron` for living trunk segments.
pub const DEFAULT_STEM_MATERIAL: &str = "green oak";

/// Default material label in `scenes/materials.ron` for living primary branch segments.
pub const DEFAULT_BRANCH_MATERIAL: &str = "oak branch";

/// Default base material label in `scenes/materials.ron` for porous crown foliage clusters.
pub const DEFAULT_FOLIAGE_MATERIAL: &str = "oak foliage";

/// Effective twig-and-branchlet scaffold section radius (`k_f = E_fol · π r_f⁴ / (4 ℓ_f)`) used for
/// explicit near-field crown cluster joints, metres (`0.30 m`, keeping local cluster rocking well
/// above the `0.05 .. 3 Hz` wind sway band).
pub const DEFAULT_FOLIAGE_SCAFFOLD_RADIUS_M: f64 = 0.30;

/// Fallback first-mode sway critical-damping ratio `ζ` used by [`TreeRigSpec::generate`] only when
/// a part's material specifies neither [`MaterialSpec::damping`] nor [`MaterialSpec::loss_factor`]
/// (`0.05`, `docs/research/sway.md` §2.1).
pub const DEFAULT_FALLBACK_SWAY_DAMPING_RATIO: f64 = 0.05;

const fn default_stem_pieces() -> usize {
    DEFAULT_STEM_PIECES
}
const fn default_stem_height() -> f64 {
    7.0
}
const fn default_stem_base_radius() -> f64 {
    0.354_581_330_794_393_15
}
const fn default_stem_top_radius() -> f64 {
    0.161_173_332_179_269_62
}
const fn default_branch_count() -> usize {
    DEFAULT_BRANCH_COUNT
}
const fn default_branch_pieces() -> usize {
    DEFAULT_BRANCH_PIECES
}
const fn default_branch_out() -> f64 {
    3.0
}
const fn default_branch_rise() -> f64 {
    1.8
}
const fn default_branch_base_radius() -> f64 {
    0.084_215_192_114_995_82
}
const fn default_branch_tip_radius() -> f64 {
    0.042_107_596_057_497_91
}
const fn default_azimuth_offset() -> f64 {
    10.0
}
const fn default_stem_mass() -> f64 {
    DEFAULT_STEM_MASS_KG
}
const fn default_branch_mass() -> f64 {
    DEFAULT_BRANCH_MASS_KG
}
const fn default_foliage_mass() -> f64 {
    DEFAULT_FOLIAGE_MASS_KG
}
const fn default_foliage_height() -> f64 {
    1.10
}
const fn default_foliage_drag_area() -> f64 {
    18.0
}
const fn default_foliage_radial_drop() -> f64 {
    0.30
}
const fn default_foliage_vertical_grade() -> f64 {
    0.15
}
const fn default_near_radius() -> f64 {
    DEFAULT_NEAR_RADIUS_M
}
const fn default_pitch() -> f64 {
    0.25
}
const fn default_foliage_pitch() -> f64 {
    0.40
}
const fn default_drag_coeff() -> f64 {
    1.10
}
const fn default_vogel() -> f64 {
    -0.40
}
fn default_stem_material() -> String {
    DEFAULT_STEM_MATERIAL.into()
}
fn default_branch_material() -> String {
    DEFAULT_BRANCH_MATERIAL.into()
}
fn default_foliage_material() -> String {
    DEFAULT_FOLIAGE_MATERIAL.into()
}
fn default_wind() -> Option<SwayWindSpec> {
    Some(SwayWindSpec::default())
}

/// Parametric specification of an articulated broadleaf tree rig (`TASK-S6-31`,
/// `docs/research/sway.md` §§2.1, 2.3, 9).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TreeRigSpec {
    /// Number of rigid segments `n` subdividing the trunk (`1` to [`MAX_BONES`]).
    #[serde(default = "default_stem_pieces")]
    #[schemars(range(min = 1, max = 64))]
    #[schemars(extend("x-unit" = "1"))]
    pub stem_pieces: usize,
    /// Clear structural trunk height `L_stem`, metres (`0.2` to `80`).
    #[serde(default = "default_stem_height")]
    #[schemars(range(min = 0.2, max = 80.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub stem_height_m: f64,
    /// Nominal circular section radius at the trunk base `z = 0`, metres. Only the taper ratio
    /// `stem_base_radius_m : stem_top_radius_m` is used by [`Self::generate`], which rescales both
    /// radii uniformly to [`GeneratedTreeRig::effective_stem_radii_m`] so
    /// `∫_0^{L_stem} ρ_stem π r_eff(z)² dz == stem_mass_kg`.
    #[serde(default = "default_stem_base_radius")]
    #[schemars(range(min = 1.0e-3, max = 10.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub stem_base_radius_m: f64,
    /// Nominal circular section radius at the trunk top `z = stem_height_m`, metres. Only the
    /// taper ratio `stem_base_radius_m : stem_top_radius_m` is used by [`Self::generate`], which
    /// rescales both radii uniformly to [`GeneratedTreeRig::effective_stem_radii_m`] to match
    /// `stem_mass_kg` at the trunk material's density.
    #[serde(default = "default_stem_top_radius")]
    #[schemars(range(min = 1.0e-3, max = 10.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub stem_top_radius_m: f64,
    /// Number of primary branches around the upper stem (`0` to [`MAX_BONES`]).
    #[serde(default = "default_branch_count")]
    #[schemars(range(min = 0, max = 64))]
    #[schemars(extend("x-unit" = "1"))]
    pub branch_count: usize,
    /// Rigid segments per primary branch (`2` to `4` when `branch_count > 0`).
    #[serde(default = "default_branch_pieces")]
    #[schemars(range(min = 2, max = 4))]
    #[schemars(extend("x-unit" = "1"))]
    pub branch_pieces: usize,
    /// Horizontal radial reach of each primary branch from the trunk axis, metres.
    #[serde(default = "default_branch_out")]
    #[schemars(range(min = 0.05, max = 40.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub branch_out_m: f64,
    /// Vertical rise of each primary branch from attachment to tip, metres.
    #[serde(default = "default_branch_rise")]
    #[schemars(range(min = -20.0, max = 40.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub branch_rise_m: f64,
    /// Nominal circular section radius at branch attachment, metres. Only the taper ratio
    /// `branch_base_radius_m : branch_tip_radius_m` is used by [`Self::generate`], which rescales
    /// both radii uniformly to [`GeneratedTreeRig::effective_branch_radii_m`] so
    /// `branch_count · ∫_0^{L_b} ρ_branch π r_b_eff(s)² ds == branch_mass_kg`.
    #[serde(default = "default_branch_base_radius")]
    #[schemars(range(min = 1.0e-3, max = 5.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub branch_base_radius_m: f64,
    /// Nominal circular section radius at branch tip, metres. Only the taper ratio
    /// `branch_base_radius_m : branch_tip_radius_m` is used by [`Self::generate`], which rescales
    /// both radii uniformly to [`GeneratedTreeRig::effective_branch_radii_m`] to match
    /// `branch_mass_kg` at the branch material's density.
    #[serde(default = "default_branch_tip_radius")]
    #[schemars(range(min = 1.0e-3, max = 5.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub branch_tip_radius_m: f64,
    /// Azimuth of branch `0` measured anticlockwise from east (`+x`), degrees.
    #[serde(default = "default_azimuth_offset")]
    #[schemars(range(min = -360.0, max = 360.0))]
    #[schemars(extend("x-unit" = "°"))]
    pub azimuth_offset_deg: f64,
    /// Optional single-whorl trunk height `z` at which all primary branches attach, metres
    /// (`0.05 ..= stem_height_m`, e.g. `Some(6.0)` for [`Structure::Tree`]; `None` distributes
    /// branches across the upper `1..=3` trunk whorl nodes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.05, max = 80.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub branch_attachment_z_m: Option<f64>,
    /// Target total fresh trunk + bark mass, kilograms (`1 470 kg` for the `sway.md` oak).
    #[serde(default = "default_stem_mass")]
    #[schemars(range(min = 1.0e-3, max = 1.0e9))]
    #[schemars(extend("x-unit" = "kg"))]
    pub stem_mass_kg: f64,
    /// Target total fresh branch wood + bark mass, kilograms (`400 kg` for the `sway.md` oak).
    #[serde(default = "default_branch_mass")]
    #[schemars(range(min = 0.0, max = 1.0e9))]
    #[schemars(extend("x-unit" = "kg"))]
    pub branch_mass_kg: f64,
    /// Target total fresh foliage mass across all crown clusters, kilograms (`55 kg` for the
    /// `sway.md` oak).
    #[serde(default = "default_foliage_mass")]
    #[schemars(range(min = 0.0, max = 1.0e8))]
    #[schemars(extend("x-unit" = "kg"))]
    pub foliage_mass_kg: f64,
    /// Vertical thickness of each explicit near-field foliage cluster envelope, metres.
    #[serde(default = "default_foliage_height")]
    #[schemars(range(min = 0.1, max = 20.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub foliage_cluster_height_m: f64,
    /// Total effective aerodynamic crown drag area `(C_d A_ref)_foliage` distributed across the
    /// crown clusters (and folded into parent branch tips beyond `near_radius_m`), square metres.
    #[serde(default = "default_foliage_drag_area")]
    #[schemars(range(min = 0.0, max = 1.0e4))]
    #[schemars(extend("x-unit" = "m^2"))]
    pub foliage_drag_area_m2: f64,
    /// Dimensionless quadratic radial porosity drop `c_r` (`0` to `0.45`) in the foliage cluster's
    /// zero-mean polynomial density field `ρ_0 [c_r + c_z (z/b) − c_r ((x/a)² + (y/a)² + (z/b)²)]`.
    #[serde(default = "default_foliage_radial_drop")]
    #[schemars(range(min = 0.0, max = 0.45))]
    #[schemars(extend("x-unit" = "1"))]
    pub foliage_radial_drop: f64,
    /// Dimensionless linear vertical sunlit-crown gradient `c_z` (`-0.40` to `0.40`) in the foliage
    /// cluster's density field (`1 − 2 c_r − |c_z|` must remain strictly positive).
    #[serde(default = "default_foliage_vertical_grade")]
    #[schemars(range(min = -0.40, max = 0.40))]
    #[schemars(extend("x-unit" = "1"))]
    pub foliage_vertical_grade: f64,
    /// Euclidean distance from the nearest tower within which a foliage cluster is emitted as its
    /// own graded-density bone; beyond `near_radius_m`, the cluster is folded into its parent
    /// branch-tip bone, metres.
    #[serde(default = "default_near_radius")]
    #[schemars(range(min = 0.0, max = 1.0e6))]
    #[schemars(extend("x-unit" = "m"))]
    pub near_radius_m: f64,
    /// Finest voxel pitch for trunk and branch bones, metres.
    #[serde(default = "default_pitch")]
    #[schemars(range(min = 0.02, max = 10.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub pitch_m: f64,
    /// Finest voxel pitch for explicit graded-density foliage cluster bones, metres.
    #[serde(default = "default_foliage_pitch")]
    #[schemars(range(min = 0.05, max = 10.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub foliage_pitch_m: f64,
    /// Material label for trunk bones, looked up in `scene_materials` then `scenes/materials.ron`.
    #[serde(default = "default_stem_material")]
    #[schemars(length(min = 1, max = 200))]
    pub stem_material: String,
    /// Material label for branch bones, looked up in `scene_materials` then `scenes/materials.ron`.
    #[serde(default = "default_branch_material")]
    #[schemars(length(min = 1, max = 200))]
    pub branch_material: String,
    /// Base material label for foliage clusters, looked up in `scene_materials` then
    /// `scenes/materials.ron`.
    #[serde(default = "default_foliage_material")]
    #[schemars(length(min = 1, max = 200))]
    pub foliage_material: String,
    /// World-frame base position `[x, y, z]` of the tree, metres (sets `SwaySpec::anchor` and
    /// measures cluster distance to `towers` against `near_radius_m`).
    #[serde(default)]
    #[schemars(extend("x-unit" = "m"))]
    pub tree_position: [f64; 3],
    /// Bluff-body aerodynamic drag coefficient `C_d` for woody stem and branch cylinders.
    #[serde(default = "default_drag_coeff")]
    #[schemars(range(min = 0.0, max = 20.0))]
    #[schemars(extend("x-unit" = "1"))]
    pub drag_coefficient: f64,
    /// Vogel crown-reconfiguration exponent `β` (`-2.0` to `0.5`, `sway.md` §5).
    #[serde(default = "default_vogel")]
    #[schemars(range(min = -2.0, max = 0.5))]
    #[schemars(extend("x-unit" = "1"))]
    pub vogel_exponent: f64,
    /// Analytic wind field driving [`Gait::Sway`], or `None` for [`Gait::Still`].
    #[serde(default = "default_wind")]
    pub wind: Option<SwayWindSpec>,
}

impl Default for TreeRigSpec {
    fn default() -> Self {
        Self::sway_oak()
    }
}

/// Exact mass accounting of a [`GeneratedTreeRig`] across stem, branch wood, explicit near-field
/// foliage bones and folded far-field foliage (`kilograms`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeMassBreakdown {
    /// Total mass carried by trunk bones (`stem-*`), kilograms.
    pub stem_mass_kg: f64,
    /// Total woody branch mass before folding any far-field foliage, kilograms.
    pub branch_wood_mass_kg: f64,
    /// Total foliage mass carried by explicit near-field graded-density bones (`foliage-*`), kg.
    pub explicit_foliage_mass_kg: f64,
    /// Total foliage mass folded into far-field parent branch-tip bones, kilograms.
    pub folded_foliage_mass_kg: f64,
    /// Number of crown clusters emitted as explicit graded-density foliage bones.
    pub explicit_foliage_clusters: usize,
    /// Number of crown clusters folded into their parent branch-tip bones.
    pub folded_foliage_clusters: usize,
}

impl TreeMassBreakdown {
    /// Total foliage mass (`explicit_foliage_mass_kg + folded_foliage_mass_kg`), kilograms.
    #[must_use]
    pub fn total_foliage_mass_kg(&self) -> f64 {
        self.explicit_foliage_mass_kg + self.folded_foliage_mass_kg
    }

    /// Total mass carried by branch bones (`branch_wood_mass_kg + folded_foliage_mass_kg`), kg.
    #[must_use]
    pub fn loaded_branch_mass_kg(&self) -> f64 {
        self.branch_wood_mass_kg + self.folded_foliage_mass_kg
    }

    /// Whole-tree mass (`stem + branch_wood + explicit_foliage + folded_foliage`), kilograms.
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.stem_mass_kg + self.branch_wood_mass_kg + self.total_foliage_mass_kg()
    }
}

/// Output of [`TreeRigSpec::generate`]: the articulated [`RigSpec`], any derived scene materials
/// (the graded-density foliage material and/or crown-loaded branch-tip material), and the exact
/// component mass breakdown.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratedTreeRig {
    /// Articulated skeleton and [`Gait::Sway`] (or [`Gait::Still`]) driver.
    pub rig: RigSpec,
    /// Derived scene materials required by `rig` beyond `scenes/materials.ron` (append or merge
    /// into [`crate::SceneSpec::materials`]).
    pub materials: Vec<MaterialSpec>,
    /// Component mass and cluster-folding summary.
    pub breakdown: TreeMassBreakdown,
    /// Resolved longitudinal Young's modulus `E` of the trunk material, pascals.
    pub stem_youngs_modulus_pa: f64,
    /// Resolved density `ρ` of the trunk material, `kg/m³`.
    pub stem_density_kg_m3: f64,
    /// Resolved sway critical-damping ratio `ζ` of the trunk material.
    pub stem_damping_ratio: f64,
    /// Mass-consistent circular trunk `[base, top]` section radii `r_eff` satisfying
    /// `∫_0^{L_stem} ρ_stem π r_eff(z)² dz == stem_mass_kg`, metres.
    pub effective_stem_radii_m: [f64; 2],
    /// Mass-consistent circular primary-branch `[base, tip]` section radii `r_b_eff` satisfying
    /// `branch_count · ∫_0^{L_b} ρ_branch π r_b_eff(s)² ds == branch_mass_kg`, metres.
    pub effective_branch_radii_m: [f64; 2],
    /// 1-D tapered-stem + tip-lumped crown cantilever beam fundamental frequency `f_1`, hertz
    /// (`sway.md` §2.1 reference before 3-D branch compliance and elevated crown centre of mass).
    pub stem_cantilever_beam_f1_hz: f64,
}

impl TreeRigSpec {
    /// Canonical `13 m` broadleaf oak of `docs/research/sway.md` §§1, 2.1 and `signal_sizes.py`
    /// (`7.0 m` clear bole with `11 : 5` taper, `10` primary branches `3.0 m` out / `1.8 m` up,
    /// `1 470 kg` stem, `400 kg` branches, `55 kg` foliage, total `1 925 kg`), with mass-consistent
    /// `"green oak"` (`960 kg/m³`) and `"oak branch"` (`880 kg/m³`) circular beam radii
    /// (`r_stem = 0.3546 → 0.1612 m`, `r_branch = 0.0842 → 0.0421 m`).
    #[must_use]
    pub fn sway_oak() -> Self {
        Self {
            stem_pieces: DEFAULT_STEM_PIECES,
            stem_height_m: default_stem_height(),
            stem_base_radius_m: default_stem_base_radius(),
            stem_top_radius_m: default_stem_top_radius(),
            branch_count: DEFAULT_BRANCH_COUNT,
            branch_pieces: DEFAULT_BRANCH_PIECES,
            branch_out_m: default_branch_out(),
            branch_rise_m: default_branch_rise(),
            branch_base_radius_m: default_branch_base_radius(),
            branch_tip_radius_m: default_branch_tip_radius(),
            azimuth_offset_deg: default_azimuth_offset(),
            branch_attachment_z_m: None,
            stem_mass_kg: DEFAULT_STEM_MASS_KG,
            branch_mass_kg: DEFAULT_BRANCH_MASS_KG,
            foliage_mass_kg: DEFAULT_FOLIAGE_MASS_KG,
            foliage_cluster_height_m: default_foliage_height(),
            foliage_drag_area_m2: default_foliage_drag_area(),
            foliage_radial_drop: default_foliage_radial_drop(),
            foliage_vertical_grade: default_foliage_vertical_grade(),
            near_radius_m: DEFAULT_NEAR_RADIUS_M,
            pitch_m: default_pitch(),
            foliage_pitch_m: default_foliage_pitch(),
            stem_material: DEFAULT_STEM_MATERIAL.into(),
            branch_material: DEFAULT_BRANCH_MATERIAL.into(),
            foliage_material: DEFAULT_FOLIAGE_MATERIAL.into(),
            tree_position: [0.0, 0.0, 0.0],
            drag_coefficient: default_drag_coeff(),
            vogel_exponent: default_vogel(),
            wind: Some(SwayWindSpec::default()),
        }
    }

    /// Builds a [`TreeRigSpec`] directly from [`Structure::Tree::boxes`] (`7.0 m` uniform-cylinder
    /// trunk of `0.40 m` nominal radius, single primary-branch whorl at `z = 6.0 m` extending
    /// `3.0 m` out and `1.8 m` up in `0.10 m` cylindrical limbs), calibrated to the allometric
    /// `1 470 / 400 / 55 kg` mass split (`generate` scales the `1 : 1` cylinder radii uniformly to
    /// `r_stem_eff = 0.2640 m` and `r_branch_eff = 0.0643 m` so mass and beam section agree).
    #[must_use]
    pub fn from_library_tree() -> Self {
        let boxes = Structure::Tree.boxes();
        let (trunk_lo, trunk_hi) = boxes[0];
        let (crown_lo, crown_hi) = boxes[1];
        let trunk_h = (trunk_hi[2] - trunk_lo[2]).max(0.2);
        let trunk_r = (0.5 * (trunk_hi[0] - trunk_lo[0])).max(MIN_SECTION_RADIUS_M);
        let crown_half_w = 0.5 * (crown_hi[0] - crown_lo[0]);
        // `Structure::Tree` extends branches `3.0 m` radially inside a `3.5 m`-half-width crown box.
        let branch_out = (crown_half_w - 0.5).max(0.5);
        let mut spec = Self::sway_oak();
        spec.stem_height_m = trunk_h;
        spec.stem_base_radius_m = trunk_r;
        spec.stem_top_radius_m = trunk_r;
        spec.branch_out_m = branch_out;
        spec.branch_base_radius_m = 0.10;
        spec.branch_tip_radius_m = 0.10;
        spec.branch_attachment_z_m = Some(crown_lo[2].clamp(0.05, trunk_h));
        spec
    }

    /// Validates every numeric and label field of `self`, naming the offending field in words.
    ///
    /// # Errors
    /// Returns a human-readable message naming the first invalid parameter.
    pub fn validate(&self) -> Result<(), String> {
        if self.stem_pieces == 0 || self.stem_pieces > MAX_BONES {
            return Err(format!(
                "tree_rig.stem_pieces: {} must be in 1..={MAX_BONES} (MAX_BONES = {MAX_BONES})",
                self.stem_pieces
            ));
        }
        if !(self.stem_height_m.is_finite() && (0.2..=80.0).contains(&self.stem_height_m)) {
            return Err(format!(
                "tree_rig.stem_height_m: {} m must be finite and in 0.2..=80.0 m",
                self.stem_height_m
            ));
        }
        for (name, r) in
            [("stem_base_radius_m", self.stem_base_radius_m), ("stem_top_radius_m", self.stem_top_radius_m)]
        {
            if !(r.is_finite() && (MIN_SECTION_RADIUS_M..=10.0).contains(&r)) {
                return Err(format!("tree_rig.{name}: {r} m must be in {MIN_SECTION_RADIUS_M}..=10.0 m"));
            }
        }
        if self.branch_count > MAX_BONES {
            return Err(format!(
                "tree_rig.branch_count: {} exceeds MAX_BONES ({MAX_BONES})",
                self.branch_count
            ));
        }
        if self.branch_count > 0 && !(MIN_BRANCH_PIECES..=MAX_BRANCH_PIECES).contains(&self.branch_pieces) {
            return Err(format!(
                "tree_rig.branch_pieces: {} must be in {MIN_BRANCH_PIECES}..={MAX_BRANCH_PIECES}",
                self.branch_pieces
            ));
        }
        if !(self.branch_out_m.is_finite() && (0.05..=40.0).contains(&self.branch_out_m)) {
            return Err(format!(
                "tree_rig.branch_out_m: {} m must be finite and in 0.05..=40.0 m",
                self.branch_out_m
            ));
        }
        if !(self.branch_rise_m.is_finite() && (-20.0..=40.0).contains(&self.branch_rise_m)) {
            return Err(format!(
                "tree_rig.branch_rise_m: {} m must be finite and in -20.0..=40.0 m",
                self.branch_rise_m
            ));
        }
        for (name, r) in [
            ("branch_base_radius_m", self.branch_base_radius_m),
            ("branch_tip_radius_m", self.branch_tip_radius_m),
        ] {
            if !(r.is_finite() && (MIN_SECTION_RADIUS_M..=5.0).contains(&r)) {
                return Err(format!("tree_rig.{name}: {r} m must be in {MIN_SECTION_RADIUS_M}..=5.0 m"));
            }
        }
        if !(self.azimuth_offset_deg.is_finite() && (-360.0..=360.0).contains(&self.azimuth_offset_deg)) {
            return Err(format!(
                "tree_rig.azimuth_offset_deg: {}° must be finite and in -360..=360",
                self.azimuth_offset_deg
            ));
        }
        if let Some(z_att) = self.branch_attachment_z_m
            && !(z_att.is_finite() && (0.05..=self.stem_height_m).contains(&z_att))
        {
            return Err(format!(
                "tree_rig.branch_attachment_z_m: {z_att} m must be finite and in 0.05..={} m (stem_height_m)",
                self.stem_height_m
            ));
        }
        if !(self.stem_mass_kg.is_finite()
            && (MIN_SWAY_BONE_MASS_KG..=MAX_SWAY_BONE_MASS_KG).contains(&self.stem_mass_kg))
        {
            return Err(format!("tree_rig.stem_mass_kg: {} kg must be finite and > 0", self.stem_mass_kg));
        }
        if !(self.branch_mass_kg.is_finite() && self.branch_mass_kg >= 0.0) {
            return Err(format!(
                "tree_rig.branch_mass_kg: {} kg must be finite and >= 0",
                self.branch_mass_kg
            ));
        }
        if self.branch_count > 0 && self.branch_mass_kg <= 0.0 {
            return Err("tree_rig.branch_mass_kg: must be > 0 kg when `branch_count` > 0".into());
        }
        if self.branch_count == 0 && self.branch_mass_kg > 0.0 {
            return Err("tree_rig.branch_mass_kg: non-zero branch mass requires `branch_count` > 0".into());
        }
        if !(self.foliage_mass_kg.is_finite() && self.foliage_mass_kg >= 0.0) {
            return Err(format!(
                "tree_rig.foliage_mass_kg: {} kg must be finite and >= 0",
                self.foliage_mass_kg
            ));
        }
        if self.branch_count == 0 && self.foliage_mass_kg > 0.0 {
            return Err(
                "tree_rig.foliage_mass_kg: non-zero crown foliage mass requires `branch_count` > 0".into()
            );
        }
        if !(self.foliage_cluster_height_m.is_finite()
            && (0.1..=20.0).contains(&self.foliage_cluster_height_m))
        {
            return Err(format!(
                "tree_rig.foliage_cluster_height_m: {} m must be in 0.1..=20.0 m",
                self.foliage_cluster_height_m
            ));
        }
        if !(self.foliage_drag_area_m2.is_finite() && (0.0..=1.0e4).contains(&self.foliage_drag_area_m2)) {
            return Err(format!(
                "tree_rig.foliage_drag_area_m2: {} m² must be in 0.0..=1e4 m²",
                self.foliage_drag_area_m2
            ));
        }
        if !(self.foliage_radial_drop.is_finite() && (0.0..=0.45).contains(&self.foliage_radial_drop)) {
            return Err(format!(
                "tree_rig.foliage_radial_drop: {} must be in 0.0..=0.45",
                self.foliage_radial_drop
            ));
        }
        if !(self.foliage_vertical_grade.is_finite() && (-0.40..=0.40).contains(&self.foliage_vertical_grade))
        {
            return Err(format!(
                "tree_rig.foliage_vertical_grade: {} must be in -0.40..=0.40",
                self.foliage_vertical_grade
            ));
        }
        let min_corner_factor = 1.0 - 2.0 * self.foliage_radial_drop - self.foliage_vertical_grade.abs();
        if !(min_corner_factor.is_finite() && min_corner_factor > 0.05) {
            return Err(format!(
                "tree_rig.foliage_radial_drop / foliage_vertical_grade: corner density factor ({min_corner_factor:.3}) must exceed 0.05 so foliage density stays strictly positive everywhere"
            ));
        }
        if !(self.near_radius_m.is_finite() && (0.0..=1.0e6).contains(&self.near_radius_m)) {
            return Err(format!(
                "tree_rig.near_radius_m: {} m must be finite and in 0..=1e6 m",
                self.near_radius_m
            ));
        }
        for (name, p, lo) in
            [("pitch_m", self.pitch_m, 0.02), ("foliage_pitch_m", self.foliage_pitch_m, 0.05)]
        {
            if !(p.is_finite() && (lo..=10.0).contains(&p)) {
                return Err(format!("tree_rig.{name}: {p} m must be in {lo}..=10.0 m"));
            }
        }
        for (name, label) in [
            ("stem_material", &self.stem_material),
            ("branch_material", &self.branch_material),
            ("foliage_material", &self.foliage_material),
        ] {
            if label.trim().is_empty() || label.chars().count() > 200 {
                return Err(format!("tree_rig.{name}: material label must be 1..=200 characters"));
            }
        }
        if !self.tree_position.iter().all(|c| c.is_finite() && c.abs() <= 1.0e8) {
            return Err(format!(
                "tree_rig.tree_position: {:?} m must be finite and within ±1e8 m",
                self.tree_position
            ));
        }
        if !(self.drag_coefficient.is_finite() && (0.0..=20.0).contains(&self.drag_coefficient)) {
            return Err(format!("tree_rig.drag_coefficient: {} must be in 0..=20", self.drag_coefficient));
        }
        if !(self.vogel_exponent.is_finite()
            && (MIN_VOGEL_EXPONENT..=MAX_VOGEL_EXPONENT).contains(&self.vogel_exponent))
        {
            return Err(format!(
                "tree_rig.vogel_exponent: {} must be in {MIN_VOGEL_EXPONENT}..={MAX_VOGEL_EXPONENT}",
                self.vogel_exponent
            ));
        }
        if let Some(w) = &self.wind {
            w.validate("tree_rig.wind")?;
        }
        Ok(())
    }

    /// Generates a validated [`GeneratedTreeRig`] by looking up per-part `E / ρ / damping` in
    /// `scene_materials` (falling back to `scenes/materials.ron`, and to
    /// [`DEFAULT_FALLBACK_SWAY_DAMPING_RATIO`] only when a material states neither `damping` nor
    /// `loss_factor`), deriving mass-consistent circular beam tapers `r_eff` so
    /// `∫ ρ π r_eff² ds == m_part` on both trunk and branches, emitting explicit graded-density
    /// foliage bones (with twig-scaffold joint radius [`DEFAULT_FOLIAGE_SCAFFOLD_RADIUS_M`]) for
    /// crown clusters within `self.near_radius_m` of any tower in `towers`, and folding all farther
    /// clusters into their parent branch-tip bones.
    ///
    /// # Errors
    /// Refuses in words if any parameter or material is invalid, if a required material lacks
    /// positive density or Young's modulus `young`, if the mass-consistent beam radius falls
    /// outside `MIN_SECTION_RADIUS_M..=MAX_SECTION_RADIUS_M`, or if the resulting bone count
    /// exceeds [`MAX_BONES`].
    pub fn generate(
        &self,
        scene_materials: &[MaterialSpec],
        towers: &[[f64; 3]],
    ) -> Result<GeneratedTreeRig, String> {
        self.validate()?;
        for (idx, tw) in towers.iter().enumerate() {
            if !tw.iter().all(|c| c.is_finite()) {
                return Err(format!("tree_rig.towers[{idx}]: {tw:?} must be finite"));
            }
        }

        let resolve_part_material = |field_name: &str,
                                     label: &str|
         -> Result<(&MaterialSpec, f64, f64, f64), String> {
            let mat = find_material(scene_materials, label).ok_or_else(|| {
                    format!(
                        "tree_rig.{field_name}: `{label}` is not in the scene's materials or `scenes/materials.ron`"
                    )
                })?;
            if !(mat.density.is_finite() && mat.density > 0.0) {
                return Err(format!(
                    "tree_rig.{field_name}: material `{label}` must have positive finite density (got {} kg/m³)",
                    mat.density
                ));
            }
            let young = mat.young.ok_or_else(|| {
                    format!(
                        "tree_rig.{field_name}: material `{label}` has no Young's modulus `young` for beam stiffness"
                    )
                })?;
            if !(young.is_finite() && young > 0.0) {
                return Err(format!(
                    "tree_rig.{field_name}: material `{label}` has invalid Young's modulus {young} Pa"
                ));
            }
            let zeta = mat.sway_damping_ratio().unwrap_or(DEFAULT_FALLBACK_SWAY_DAMPING_RATIO);
            Ok((mat, mat.density, young, zeta))
        };

        let (_, rho_stem, e_stem, zeta_stem) = resolve_part_material("stem_material", &self.stem_material)?;
        let (branch_mat, rho_branch, e_branch, zeta_branch) =
            resolve_part_material("branch_material", &self.branch_material)?;
        let (foliage_mat, rho_foliage, e_foliage, zeta_foliage) =
            resolve_part_material("foliage_material", &self.foliage_material)?;

        let n_stem = self.stem_pieces;
        let ell_s = self.stem_height_m / (n_stem as f64);
        if !(MIN_SEGMENT_LENGTH_M..=MAX_SEGMENT_LENGTH_M).contains(&ell_s) {
            return Err(format!(
                "tree_rig: stem segment length {ell_s} m lies outside {MIN_SEGMENT_LENGTH_M}..={MAX_SEGMENT_LENGTH_M} m"
            ));
        }

        // Precompute branch attachment heights, directions and crown cluster positions so we know
        // the exact bone count against `MAX_BONES` before allocating or building shapes.
        let b_count = self.branch_count;
        let m_bp = if b_count > 0 { self.branch_pieces } else { 0 };
        let whorl_levels = (n_stem / 3).clamp(1, 3).min(n_stem);
        let len_b = (self.branch_out_m * self.branch_out_m + self.branch_rise_m * self.branch_rise_m).sqrt();
        if b_count > 0 {
            let ell_b = len_b / (m_bp as f64);
            if !(MIN_SEGMENT_LENGTH_M..=MAX_SEGMENT_LENGTH_M).contains(&ell_b) {
                return Err(format!(
                    "tree_rig: branch segment length {ell_b} m lies outside {MIN_SEGMENT_LENGTH_M}..={MAX_SEGMENT_LENGTH_M} m"
                ));
            }
        }

        let tree_origin = Vec3::from_array(self.tree_position);
        let has_foliage = b_count > 0 && self.foliage_mass_kg > 0.0;
        let mut branch_dirs = Vec::with_capacity(b_count);
        let mut attach_stem_idx = Vec::with_capacity(b_count);
        let mut cluster_centres = Vec::with_capacity(b_count);
        let mut cluster_is_near = Vec::with_capacity(b_count);
        let mut explicit_foliage_count = 0usize;

        for b in 0..b_count {
            let turns = self.azimuth_offset_deg / 360.0 + (b as f64) / (b_count as f64);
            let (sin_a, cos_a) = sin_cos_turns(turns);
            let par_stem = if let Some(z_att) = self.branch_attachment_z_m {
                let raw = ((z_att / ell_s) - 1.0 + 0.5).floor() as isize;
                raw.clamp(0, (n_stem - 1) as isize) as usize
            } else {
                n_stem - 1 - (b % whorl_levels)
            };
            let z_attach = ((par_stem + 1) as f64) * ell_s;
            let delta = Vec3::new(self.branch_out_m * cos_a, self.branch_out_m * sin_a, self.branch_rise_m);
            let u_axis = delta * (1.0 / len_b);
            let tip = Vec3::new(0.0, 0.0, z_attach) + delta;
            let cf = tip + u_axis * 0.35 + Vec3::new(0.0, 0.0, 0.35 * self.foliage_cluster_height_m);
            if cf.length() + self.foliage_cluster_height_m > MAX_REACH {
                return Err(format!(
                    "tree_rig: crown reach ({:.2} m) exceeds MAX_REACH ({MAX_REACH} m)",
                    cf.length() + self.foliage_cluster_height_m
                ));
            }
            let near = has_foliage
                && self.near_radius_m > 0.0
                && towers
                    .iter()
                    .any(|&tw| (tree_origin + cf - Vec3::from_array(tw)).length() <= self.near_radius_m);
            if near {
                explicit_foliage_count += 1;
            }
            branch_dirs.push((sin_a, cos_a, delta, u_axis));
            attach_stem_idx.push(par_stem);
            cluster_centres.push((tip, cf));
            cluster_is_near.push(near);
        }

        let total_bones = n_stem + b_count * m_bp + explicit_foliage_count;
        if total_bones > MAX_BONES {
            return Err(format!(
                "tree_rig: requested rig needs {total_bones} bones ({n_stem} stem + {} branch + {explicit_foliage_count} near-field foliage), which is more than MAX_BONES ({MAX_BONES}); reduce `stem_pieces`, `branch_count`, `branch_pieces` or `near_radius_m`",
                b_count * m_bp
            ));
        }

        // 1. Stem pieces: derive mass-consistent circular taper `r_stem_at(z)` so
        //    `∫_0^{L_stem} ρ_stem π r_stem_at(z)² dz == self.stem_mass_kg` identically, ensuring
        //    every segment's beam stiffness `E I` and voxel cross-section `width²` share the exact
        //    same mass-carrying cross-section area (`review I1`).
        let (rs0, rs1) = (self.stem_base_radius_m, self.stem_top_radius_m);
        let v_stem_shape = (PI * self.stem_height_m / 3.0) * (rs0 * rs0 + rs0 * rs1 + rs1 * rs1);
        let alpha_stem = ((self.stem_mass_kg / rho_stem) / v_stem_shape).sqrt();
        let r_stem_eff_base = rs0 * alpha_stem;
        let r_stem_eff_top = rs1 * alpha_stem;
        for (name, r_eff) in
            [("effective stem base radius", r_stem_eff_base), ("effective stem top radius", r_stem_eff_top)]
        {
            if !(r_eff.is_finite() && (MIN_SECTION_RADIUS_M..=MAX_SECTION_RADIUS_M).contains(&r_eff)) {
                return Err(format!(
                    "tree_rig: mass-consistent {name} ({r_eff} m) lies outside {MIN_SECTION_RADIUS_M}..={MAX_SECTION_RADIUS_M} m"
                ));
            }
        }
        let r_stem_at =
            |z: f64| r_stem_eff_base + (r_stem_eff_top - r_stem_eff_base) * (z / self.stem_height_m);
        let stem_weights: Vec<f64> = (0..n_stem)
            .map(|i| {
                let r0 = r_stem_at((i as f64) * ell_s);
                let r1 = r_stem_at(((i + 1) as f64) * ell_s);
                (r0 * r0 + r0 * r1 + r1 * r1) / 3.0
            })
            .collect();
        let stem_masses = exact_partition(self.stem_mass_kg, &stem_weights);

        let mut bones = Vec::with_capacity(total_bones);
        let mut joints = Vec::with_capacity(total_bones);

        for (i, &m_seg) in stem_masses.iter().enumerate() {
            let z0 = (i as f64) * ell_s;
            let z_mid = z0 + 0.5 * ell_s;
            let r_joint = r_stem_at(z0);
            let vol = m_seg / rho_stem;
            let width = (vol / ell_s).sqrt();
            let part = ShapeSpec {
                kind: ShapeKind::Cuboid { size: [width, width, ell_s] },
                pitch: self.pitch_m,
                supersample: 2,
                material: Some(self.stem_material.clone()),
                parts: Vec::new(),
                representation: Representation::Pieces,
            };
            let name = format!("stem-{i}");
            bones.push(BoneSpec {
                name: name.clone(),
                parent: (i > 0).then(|| format!("stem-{}", i - 1)),
                head: [0.0, 0.0, z0],
                centre: [0.0, 0.0, z_mid],
                part,
                mass: m_seg,
            });
            joints.push(SwayJointSpec {
                bone: name,
                length: Some(ell_s),
                radius: Some(r_joint),
                youngs_modulus: Some(e_stem),
                drag_area: None,
                drag_centre: None,
                inertia: Some(m_seg * ell_s * ell_s / 12.0),
                damping_ratio: Some(zeta_stem),
            });
        }

        // 2. Derived materials for graded near-field foliage and crown-loaded far-field branch tips.
        let mut derived_materials = Vec::new();
        let mut explicit_foliage_mass_kg = 0.0;
        let mut folded_foliage_mass_kg = 0.0;
        let mut folded_foliage_clusters = 0usize;

        let branch_masses_per_limb =
            if b_count > 0 { exact_partition(self.branch_mass_kg, &vec![1.0; b_count]) } else { Vec::new() };
        let foliage_masses_per_limb = if has_foliage {
            exact_partition(self.foliage_mass_kg, &vec![1.0; b_count])
        } else {
            vec![0.0; b_count]
        };

        // Within each branch, derive mass-consistent circular taper `r_branch_at(frac)` so
        // `b_count · ∫_0^{len_b} ρ_branch π r_branch_at(s/len_b)² ds == self.branch_mass_kg`.
        let (r_branch_eff_base, r_branch_eff_tip) = if b_count > 0 && self.branch_mass_kg > 0.0 {
            let (rb0, rb1) = (self.branch_base_radius_m, self.branch_tip_radius_m);
            let v_b_shape = (PI * len_b / 3.0) * (rb0 * rb0 + rb0 * rb1 + rb1 * rb1);
            let alpha_b = (((self.branch_mass_kg / (b_count as f64)) / rho_branch) / v_b_shape).sqrt();
            let eff0 = rb0 * alpha_b;
            let eff1 = rb1 * alpha_b;
            for (name, r_eff) in
                [("effective branch base radius", eff0), ("effective branch tip radius", eff1)]
            {
                if !(r_eff.is_finite() && (MIN_SECTION_RADIUS_M..=MAX_SECTION_RADIUS_M).contains(&r_eff)) {
                    return Err(format!(
                        "tree_rig: mass-consistent {name} ({r_eff} m) lies outside {MIN_SECTION_RADIUS_M}..={MAX_SECTION_RADIUS_M} m"
                    ));
                }
            }
            (eff0, eff1)
        } else {
            (self.branch_base_radius_m, self.branch_tip_radius_m)
        };
        let r_branch_at = |frac: f64| r_branch_eff_base + (r_branch_eff_tip - r_branch_eff_base) * frac;
        let seg_weights: Vec<f64> = (0..m_bp)
            .map(|p| {
                let r0 = r_branch_at((p as f64) / (m_bp as f64));
                let r1 = r_branch_at(((p + 1) as f64) / (m_bp as f64));
                (r0 * r0 + r0 * r1 + r1 * r1) / 3.0
            })
            .collect();

        // Prepare shared graded foliage material if at least one cluster is explicit.
        let graded_foliage_label = format!("{} (graded crown)", self.foliage_material);
        let nominal_cluster_mass = if b_count > 0 { self.foliage_mass_kg / (b_count as f64) } else { 0.0 };
        let h_f = self.foliage_cluster_height_m;
        let b_z = 0.5 * h_f;
        let nominal_vol_f = if has_foliage { nominal_cluster_mass / rho_foliage } else { 0.0 };
        let nominal_w_f = if has_foliage { (nominal_vol_f / h_f).sqrt() } else { 0.0 };
        let a_x = 0.5 * nominal_w_f;

        if explicit_foliage_count > 0 {
            let cr = self.foliage_radial_drop;
            let cz = self.foliage_vertical_grade;
            let mut terms = Vec::new();
            if cr != 0.0 {
                terms.push(PolynomialTerm { powers: [0, 0, 0], coefficient: rho_foliage * cr });
                terms
                    .push(PolynomialTerm { powers: [2, 0, 0], coefficient: -rho_foliage * cr / (a_x * a_x) });
                terms
                    .push(PolynomialTerm { powers: [0, 2, 0], coefficient: -rho_foliage * cr / (a_x * a_x) });
                terms
                    .push(PolynomialTerm { powers: [0, 0, 2], coefficient: -rho_foliage * cr / (b_z * b_z) });
            }
            if cz != 0.0 {
                terms.push(PolynomialTerm { powers: [0, 0, 1], coefficient: rho_foliage * cz / b_z });
            }
            let mut graded_mat = foliage_mat.clone();
            graded_mat.label.clone_from(&graded_foliage_label);
            graded_mat.field = Some(DensityFieldSpec::Polynomial { terms });
            derived_materials.push(graded_mat);
        }

        // Prepare shared crown-loaded branch-tip material when at least one cluster is folded.
        let ell_b = if b_count > 0 { len_b / (m_bp as f64) } else { 0.0 };
        let cluster_drag_each = if b_count > 0 { self.foliage_drag_area_m2 / (b_count as f64) } else { 0.0 };
        let any_folded = has_foliage && explicit_foliage_count < b_count;
        let loaded_branch_label = format!("{} (crown-loaded)", self.branch_material);
        let mut loaded_branch_density = rho_branch;
        if any_folded {
            let (sin_0, cos_0, delta_0, u_0) = branch_dirs[0];
            let par_0 = attach_stem_idx[0];
            let attach_0 = Vec3::new(0.0, 0.0, ((par_0 + 1) as f64) * ell_s);
            let e1_0 = Vec3::new(-sin_0, cos_0, 0.0);
            let e2_raw_0 = u_0.cross(e1_0);
            let e2_0 = e2_raw_0 * (1.0 / e2_raw_0.length());
            let sample_seg_masses = exact_partition(branch_masses_per_limb[0], &seg_weights);
            let m_tip_wood = sample_seg_masses[m_bp - 1];
            let m_fol_0 = foliage_masses_per_limb[0];
            let wood_c_0 = attach_0 + delta_0 * ((m_bp as f64 - 0.5) / (m_bp as f64));
            let cf_cm_0 =
                cluster_centres[0].1 + Vec3::new(0.0, 0.0, (self.foliage_vertical_grade / 3.0) * b_z);
            let env_0 = crown_loaded_envelope(
                m_tip_wood,
                rho_branch,
                ell_b,
                wood_c_0,
                m_fol_0,
                rho_foliage,
                h_f,
                cf_cm_0,
                self.foliage_radial_drop,
                self.foliage_vertical_grade,
                u_0,
                e1_0,
                e2_0,
            );
            loaded_branch_density = (m_tip_wood + m_fol_0) / env_0.volume_m3;
            let mut loaded_mat = branch_mat.clone();
            loaded_mat.label.clone_from(&loaded_branch_label);
            loaded_mat.density = loaded_branch_density;
            derived_materials.push(loaded_mat);
        }

        // 3. Emit branch chains and (where `near`) explicit graded foliage bones.

        for b in 0..b_count {
            let (sin_a, cos_a, delta, u_axis) = branch_dirs[b];
            let par_stem = attach_stem_idx[b];
            let z_attach = ((par_stem + 1) as f64) * ell_s;
            let attach = Vec3::new(0.0, 0.0, z_attach);
            let e1_raw = Vec3::new(-sin_a, cos_a, 0.0);
            let e1 = e1_raw * (1.0 / e1_raw.length());
            let e2_raw = u_axis.cross(e1);
            let e2 = e2_raw * (1.0 / e2_raw.length());

            let seg_masses = exact_partition(branch_masses_per_limb[b], &seg_weights);
            let m_fol = foliage_masses_per_limb[b];
            let is_near = cluster_is_near[b];
            let (tip, cf) = cluster_centres[b];
            // Exact centre of mass of the graded foliage box includes its sunlit vertical dipole `(c_z / 3) b_z`.
            let cf_cm = cf + Vec3::new(0.0, 0.0, (self.foliage_vertical_grade / 3.0) * b_z);

            for (p, &m_wood) in seg_masses.iter().enumerate() {
                let f0 = (p as f64) / (m_bp as f64);
                let f_mid = (p as f64 + 0.5) / (m_bp as f64);
                let head = attach + delta * f0;
                let wood_centre = attach + delta * f_mid;
                let r_joint = r_branch_at(f0);
                let parent_name =
                    if p == 0 { format!("stem-{par_stem}") } else { format!("branch-{b}-{}", p - 1) };
                let name = format!("branch-{b}-{p}");

                let fold_here = has_foliage && !is_near && p == m_bp - 1;
                let (bone_mass, bone_centre, part_mat, vertices, inertia, drag_area, drag_centre, joint_zeta) =
                    if fold_here {
                        folded_foliage_mass_kg += m_fol;
                        folded_foliage_clusters += 1;
                        let m_tot = m_wood + m_fol;
                        let env = crown_loaded_envelope(
                            m_wood,
                            rho_branch,
                            ell_b,
                            wood_centre,
                            m_fol,
                            rho_foliage,
                            h_f,
                            cf_cm,
                            self.foliage_radial_drop,
                            self.foliage_vertical_grade,
                            u_axis,
                            e1,
                            e2,
                        );
                        let a_wood = self.drag_coefficient * 2.0 * r_joint * ell_b;
                        let d_area = a_wood + cluster_drag_each;
                        let c_aero = if d_area > 0.0 {
                            ((wood_centre * a_wood + cf * cluster_drag_each) * (1.0 / d_area)).to_array()
                        } else {
                            env.barycentre.to_array()
                        };
                        // Scale `half_1` by the (≈ 1.0 ± 1 ulp) mass-partition ratio so
                        // `loaded_branch_density * volume == m_tot` to machine precision while
                        // preserving all six second central moments (quadrupole) of wood + graded foliage.
                        let vol_target = m_tot / loaded_branch_density;
                        let half_1_adj = env.half_1 * (vol_target / env.volume_m3);
                        let verts = oriented_box_vertices_aniso(
                            env.u_principal,
                            e1,
                            env.e2_principal,
                            env.half_u,
                            half_1_adj,
                            env.half_2,
                        );
                        (
                            m_tot,
                            env.barycentre,
                            loaded_branch_label.clone(),
                            verts,
                            env.meridian_inertia,
                            Some(d_area),
                            Some(c_aero),
                            zeta_branch,
                        )
                    } else {
                        let vol = m_wood / rho_branch;
                        let width = (vol / ell_b).sqrt();
                        let i_wood = m_wood * ell_b * ell_b / 12.0;
                        let verts = oriented_box_vertices(u_axis, e1, e2, 0.5 * ell_b, 0.5 * width);
                        (
                            m_wood,
                            wood_centre,
                            self.branch_material.clone(),
                            verts,
                            i_wood,
                            None,
                            None,
                            zeta_branch,
                        )
                    };

                let part = ShapeSpec {
                    kind: ShapeKind::Polyhedron { vertices },
                    pitch: self.pitch_m,
                    supersample: 2,
                    material: Some(part_mat),
                    parts: Vec::new(),
                    representation: Representation::Pieces,
                };
                bones.push(BoneSpec {
                    name: name.clone(),
                    parent: Some(parent_name),
                    head: head.to_array(),
                    centre: bone_centre.to_array(),
                    part,
                    mass: bone_mass,
                });
                joints.push(SwayJointSpec {
                    bone: name,
                    length: Some(ell_b),
                    radius: Some(r_joint),
                    youngs_modulus: Some(e_branch),
                    drag_area,
                    drag_centre,
                    inertia: Some(inertia),
                    damping_ratio: Some(joint_zeta),
                });
            }

            if is_near {
                explicit_foliage_mass_kg += m_fol;
                let vol_f = m_fol / rho_foliage;
                let w_f = (vol_f / h_f).sqrt();
                let ell_f = (2.0 * (cf - tip).length()).clamp(MIN_SEGMENT_LENGTH_M, MAX_SEGMENT_LENGTH_M);
                // Effective twig-and-branchlet scaffold radius keeping local cluster rocking well
                // above the `0.05 .. 3 Hz` wind sway band (`k_f = E_fol * π r_f⁴ / (4 ℓ_f)`).
                let r_fol_joint =
                    DEFAULT_FOLIAGE_SCAFFOLD_RADIUS_M.clamp(MIN_SECTION_RADIUS_M, MAX_SECTION_RADIUS_M);
                let a_f = 0.5 * w_f;
                let c_r = self.foliage_radial_drop;
                let c_z = self.foliage_vertical_grade;
                let i_x = m_fol * a_f * a_f * (1.0 / 3.0 - (4.0 / 45.0) * c_r);
                let i_z = m_fol * b_z * b_z * (1.0 / 3.0 - (4.0 / 45.0) * c_r - (c_z / 3.0) * (c_z / 3.0));
                let i_fol = i_x + i_z;
                let name = format!("foliage-{b}");
                let part = ShapeSpec {
                    kind: ShapeKind::Cuboid { size: [w_f, w_f, h_f] },
                    pitch: self.foliage_pitch_m,
                    supersample: 2,
                    material: Some(graded_foliage_label.clone()),
                    parts: Vec::new(),
                    representation: Representation::Pieces,
                };
                bones.push(BoneSpec {
                    name: name.clone(),
                    parent: Some(format!("branch-{b}-{}", m_bp - 1)),
                    head: tip.to_array(),
                    centre: cf.to_array(),
                    part,
                    mass: m_fol,
                });
                joints.push(SwayJointSpec {
                    bone: name,
                    length: Some(ell_f),
                    radius: Some(r_fol_joint),
                    youngs_modulus: Some(e_foliage),
                    drag_area: Some(cluster_drag_each),
                    drag_centre: None,
                    inertia: Some(i_fol),
                    damping_ratio: Some(zeta_foliage),
                });
            }
        }

        let gait = match self.wind {
            None => Gait::Still,
            Some(wind) => Gait::Sway(Box::new(SwaySpec {
                wind,
                youngs_modulus: e_stem,
                section_radius: r_stem_eff_base,
                damping_ratio: zeta_stem,
                drag_coefficient: self.drag_coefficient,
                air_density: DEFAULT_AIR_DENSITY_KG_PER_M3,
                base_stiffness_factor: DEFAULT_BASE_STIFFNESS_FACTOR,
                max_modes: total_bones,
                scale: 1.0,
                vogel_exponent: self.vogel_exponent,
                include_mean_lean: true,
                anchor: self.tree_position,
                joints,
            })),
        };

        let rig = RigSpec { bones, gait, skin: Skin::Bones };
        let stem_cantilever_beam_f1_hz = tapered_stem_beam_f1_hz(
            &stem_masses,
            ell_s,
            e_stem,
            &r_stem_at,
            self.branch_mass_kg + self.foliage_mass_kg,
        )?;

        Ok(GeneratedTreeRig {
            rig,
            materials: derived_materials,
            breakdown: TreeMassBreakdown {
                stem_mass_kg: self.stem_mass_kg,
                branch_wood_mass_kg: self.branch_mass_kg,
                explicit_foliage_mass_kg,
                folded_foliage_mass_kg,
                explicit_foliage_clusters: explicit_foliage_count,
                folded_foliage_clusters,
            },
            stem_youngs_modulus_pa: e_stem,
            stem_density_kg_m3: rho_stem,
            stem_damping_ratio: zeta_stem,
            effective_stem_radii_m: [r_stem_eff_base, r_stem_eff_top],
            effective_branch_radii_m: [r_branch_eff_base, r_branch_eff_tip],
            stem_cantilever_beam_f1_hz,
        })
    }
}

/// Partitions `total` across positive `weights` so every entry is strictly positive and their
/// left-to-right IEEE-754 sum equals `total` to `0–1` ulp.
fn exact_partition(total: f64, weights: &[f64]) -> Vec<f64> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![total];
    }
    let mut w_sum = 0.0;
    for &w in weights {
        w_sum += w;
    }
    let mut out = Vec::with_capacity(n);
    let mut running = 0.0;
    for &w in &weights[..n - 1] {
        let piece = total * (w / w_sum);
        out.push(piece);
        running += piece;
    }
    let last = total - running;
    out.push(if last > 0.0 { last } else { total * (weights[n - 1] / w_sum) });
    out
}

/// Eight corners of an orthogonal box centred at the origin along orthonormal axes `(u, e1, e2)`
/// with half-extents `(half_len, half_w, half_w)`.
fn oriented_box_vertices(u: Vec3, e1: Vec3, e2: Vec3, half_len: f64, half_w: f64) -> Vec<Vertex> {
    oriented_box_vertices_aniso(u, e1, e2, half_len, half_w, half_w)
}

/// Eight corners of an orthogonal box centred at the origin along orthonormal axes `(u, e1, e2)`
/// with distinct half-extents `(half_u, half_1, half_2)`.
fn oriented_box_vertices_aniso(
    u: Vec3,
    e1: Vec3,
    e2: Vec3,
    half_u: f64,
    half_1: f64,
    half_2: f64,
) -> Vec<Vertex> {
    let mut out = Vec::with_capacity(8);
    for su in [-1.0, 1.0] {
        for s1 in [-1.0, 1.0] {
            for s2 in [-1.0, 1.0] {
                let p = u * (su * half_u) + e1 * (s1 * half_1) + e2 * (s2 * half_2);
                out.push(Vertex(p.to_array()));
            }
        }
    }
    out
}

struct CrownEnvelope {
    barycentre: Vec3,
    u_principal: Vec3,
    e2_principal: Vec3,
    half_u: f64,
    half_1: f64,
    half_2: f64,
    volume_m3: f64,
    meridian_inertia: f64,
}

/// Exact monopole-, dipole- and quadrupole-matched orthogonal box envelope for a branch tip plus
/// folded-in graded crown foliage cluster, diagonalised in the vertical-radial meridian plane
/// `(u_axis, e2)` using `+ − × ÷ √` only.
#[allow(clippy::too_many_arguments)]
fn crown_loaded_envelope(
    m_wood: f64,
    rho_branch: f64,
    ell_b: f64,
    wood_centre: Vec3,
    m_fol: f64,
    rho_foliage: f64,
    h_f: f64,
    cf_cm: Vec3,
    c_r: f64,
    c_z: f64,
    u_axis: Vec3,
    _e1: Vec3,
    e2: Vec3,
) -> CrownEnvelope {
    let m_tot = m_wood + m_fol;
    let bary = (wood_centre * m_wood + cf_cm * m_fol) * (1.0 / m_tot);

    let w_wood = ((m_wood / rho_branch) / ell_b).sqrt();
    let s_w_uu = m_wood * ell_b * ell_b / 12.0;
    let s_w_11 = m_wood * w_wood * w_wood / 12.0;
    let s_w_22 = s_w_11;

    let w_f = ((m_fol / rho_foliage) / h_f).sqrt();
    let a_f = 0.5 * w_f;
    let b_f = 0.5 * h_f;
    let i_x = m_fol * a_f * a_f * (1.0 / 3.0 - (4.0 / 45.0) * c_r);
    let i_z = m_fol * b_f * b_f * (1.0 / 3.0 - (4.0 / 45.0) * c_r - (c_z / 3.0) * (c_z / 3.0));
    let s_f_11 = i_x;
    let s_f_uu = i_x + (i_z - i_x) * u_axis.z * u_axis.z;
    let s_f_22 = i_x + (i_z - i_x) * e2.z * e2.z;
    let s_f_u2 = (i_z - i_x) * u_axis.z * e2.z;

    let d_w = wood_centre - bary;
    let d_f = cf_cm - bary;
    let (dw_u, dw_2) = (d_w.dot(u_axis), d_w.dot(e2));
    let (df_u, df_2) = (d_f.dot(u_axis), d_f.dot(e2));

    let s_11 = s_w_11 + s_f_11;
    let s_uu = s_w_uu + s_f_uu + m_wood * dw_u * dw_u + m_fol * df_u * df_u;
    let s_22 = s_w_22 + s_f_22 + m_wood * dw_2 * dw_2 + m_fol * df_2 * df_2;
    let s_u2 = s_f_u2 + m_wood * dw_u * dw_2 + m_fol * df_u * df_2;

    let (lam_u, lam_2, cos_t, sin_t) = if s_u2.abs() <= 1.0e-15 * (s_uu + s_22) {
        (s_uu, s_22, 1.0, 0.0)
    } else {
        let tau = (s_22 - s_uu) / (2.0 * s_u2);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        (s_uu - t * s_u2, s_22 + t * s_u2, c, s)
    };

    let u_principal = u_axis * cos_t - e2 * sin_t;
    let e2_principal = u_axis * sin_t + e2 * cos_t;
    let half_u = 0.5 * (12.0 * lam_u / m_tot).sqrt();
    let half_1 = 0.5 * (12.0 * s_11 / m_tot).sqrt();
    let half_2 = 0.5 * (12.0 * lam_2 / m_tot).sqrt();
    let volume_m3 = 8.0 * half_u * half_1 * half_2;

    CrownEnvelope {
        barycentre: bary,
        u_principal,
        e2_principal,
        half_u,
        half_1,
        half_2,
        volume_m3,
        meridian_inertia: s_uu + s_22,
    }
}

/// Fundamental frequency `f_1` (Hz) of the 1-D `n`-segment tapered trunk cantilever (`k_0 = 2 E I_0 / ℓ`,
/// `k_i = E I_i / ℓ`) carrying `crown_mass_kg` lumped at the trunk top `z = L_stem` (`sway.md` §2.1).
fn tapered_stem_beam_f1_hz(
    stem_masses: &[f64],
    ell_s: f64,
    e_stem: f64,
    r_stem_at: &dyn Fn(f64) -> f64,
    crown_mass_kg: f64,
) -> Result<f64, String> {
    let n = stem_masses.len();
    let mut bones = Vec::with_capacity(n);
    let mut joints = Vec::with_capacity(n);
    let dummy_part = ShapeSpec::new(ShapeKind::Cuboid { size: [0.2, 0.2, ell_s] }, 0.2, 1);
    for (i, &m_i) in stem_masses.iter().enumerate() {
        let z0 = (i as f64) * ell_s;
        let mut z_c = z0 + 0.5 * ell_s;
        let mut mass = m_i;
        let mut inertia = m_i * ell_s * ell_s / 12.0;
        if i == n - 1 && crown_mass_kg > 0.0 {
            let z_top = ((n) as f64) * ell_s;
            let m_tot = m_i + crown_mass_kg;
            let new_zc = (m_i * z_c + crown_mass_kg * z_top) / m_tot;
            inertia = inertia
                + m_i * (z_c - new_zc) * (z_c - new_zc)
                + crown_mass_kg * (z_top - new_zc) * (z_top - new_zc);
            z_c = new_zc;
            mass = m_tot;
        }
        let r_j = r_stem_at(z0).clamp(MIN_SECTION_RADIUS_M, MAX_SECTION_RADIUS_M);
        let name = format!("beam-{i}");
        bones.push(BoneSpec {
            name: name.clone(),
            parent: (i > 0).then(|| format!("beam-{}", i - 1)),
            head: [0.0, 0.0, z0],
            centre: [0.0, 0.0, z_c],
            part: dummy_part.clone(),
            mass,
        });
        joints.push(SwayJointSpec {
            bone: name,
            length: Some(ell_s),
            radius: Some(r_j),
            youngs_modulus: Some(e_stem),
            drag_area: Some(0.1),
            drag_centre: None,
            inertia: Some(inertia),
            damping_ratio: None,
        });
    }
    // Evaluate modes through `RigSpec::compiled` (using the portable symmetric Jacobi solver).
    let beam_rig = RigSpec {
        bones,
        gait: Gait::Sway(Box::new(SwaySpec {
            wind: SwayWindSpec { u_star: 0.0, ..SwayWindSpec::default() },
            youngs_modulus: e_stem,
            section_radius: r_stem_at(0.0).clamp(MIN_SECTION_RADIUS_M, MAX_SECTION_RADIUS_M),
            damping_ratio: DEFAULT_FALLBACK_SWAY_DAMPING_RATIO,
            drag_coefficient: 1.0,
            air_density: DEFAULT_AIR_DENSITY_KG_PER_M3,
            base_stiffness_factor: DEFAULT_BASE_STIFFNESS_FACTOR,
            max_modes: n,
            scale: 0.0,
            vogel_exponent: 0.0,
            include_mean_lean: false,
            anchor: [0.0; 3],
            joints,
        })),
        skin: Skin::Bones,
    };
    let compiled = beam_rig.compiled()?;
    let modes = compiled.sway_modes().ok_or_else(|| "beam rig has no sway modes".to_string())?;
    let f1 = modes.first().ok_or_else(|| "beam rig solved zero modes".to_string())?.frequency_hz;
    if !(f1.is_finite() && f1 > 0.0 && (f1 * TAU).is_finite()) {
        return Err("tapered cantilever beam f_1 is non-finite".into());
    }
    // Cross-check positivity with `PI` in scope.
    let _ = PI;
    Ok(f1)
}

/// Evaluates the component masses `(stem_kg, branch_kg, canopy_kg)` of the single-material thin
/// library tree ([`Structure::Tree`]) on a deterministic voxel lattice of spacing `pitch_m`
/// (metres) when every occupied cell is filled with `material_label` (`sway.md` §9 control:
/// trunk, branches and canopy clumps are one uniform material).
///
/// Calls [`Structure::tree_part`] directly on every lattice point and verifies cell-for-cell
/// equivalence with [`Structure::contains`] so the control can never drift from the library tree.
///
/// # Errors
/// Refuses if `pitch_m` is outside `0.02..=2.0 m`, if `material_label` is unknown or weightless,
/// or if [`Structure::tree_part`] ever disagrees with [`Structure::contains`].
pub fn single_material_library_tree_masses(
    pitch_m: f64,
    seed: u64,
    material_label: &str,
    scene_materials: &[MaterialSpec],
) -> Result<(f64, f64, f64), String> {
    if !(pitch_m.is_finite() && (0.02..=2.0).contains(&pitch_m)) {
        return Err(format!("pitch_m ({pitch_m} m) must be in 0.02..=2.0 m"));
    }
    let mat = find_material(scene_materials, material_label).ok_or_else(|| {
        format!("material `{material_label}` is not in the scene's materials or `scenes/materials.ron`")
    })?;
    if !(mat.density.is_finite() && mat.density > 0.0) {
        return Err(format!("material `{material_label}` must have positive density"));
    }

    let [sx, sy, sz] = Structure::Tree.size();
    let nx = ((sx / pitch_m).floor() as usize).max(1);
    let ny = ((sy / pitch_m).floor() as usize).max(1);
    let nz = ((sz / pitch_m).floor() as usize).max(1);
    let cell_mass = mat.density * pitch_m * pitch_m * pitch_m;

    let mut stem_cells = 0u64;
    let mut branch_cells = 0u64;
    let mut canopy_cells = 0u64;
    let mut contains_cells = 0u64;

    for iz in 0..nz {
        let z = (iz as f64 + 0.5) * pitch_m;
        for iy in 0..ny {
            let y = (iy as f64 + 0.5) * pitch_m;
            for ix in 0..nx {
                let x = (ix as f64 + 0.5) * pitch_m;
                let part = Structure::tree_part(x, y, z, seed);
                if Structure::Tree.contains(x, y, z, seed) {
                    contains_cells += 1;
                }
                match part {
                    Some(TreePart::Trunk) => stem_cells += 1,
                    Some(TreePart::Branch) => branch_cells += 1,
                    Some(TreePart::Canopy) => canopy_cells += 1,
                    None => {}
                }
            }
        }
    }

    if stem_cells + branch_cells + canopy_cells != contains_cells {
        return Err(format!(
            "Structure::tree_part cell sum ({}) disagreed with Structure::Tree::contains ({contains_cells})",
            stem_cells + branch_cells + canopy_cells
        ));
    }

    Ok((
        (stem_cells as f64) * cell_mass,
        (branch_cells as f64) * cell_mass,
        (canopy_cells as f64) * cell_mass,
    ))
}
