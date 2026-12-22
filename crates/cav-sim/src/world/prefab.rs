//! Asset-first modular prefab specifications, registry loader, and world compiler.
//!
//! Prefabs live in `scenes/prefabs/*.ron` (or inline in [`super::WorldSpec::prefabs`]) in a
//! local frame with origin `(0, 0, 0)` at the ground plinth centre, facing `+Y` North, `+X` East,
//! `+Z` Up, metres. Instances are placed via [`WorldInstanceSpec`] with optional terrain
//! height snapping (`ground_offset_m`), yaw rotation, uniform scale, and per-instance `palette`
//! material overrides.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use cav_core::prefab::{
    CompiledPrefab, CompiledPrefabPart, MAX_PREFAB_PARTS, PrefabInstanceSolid, PrefabSpatialIndex, SwayKind,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::materials::MaterialSpec;
use crate::spec::{SpecError, limits};

/// Maximum number of prefab instances allowed in one [`super::WorldSpec`].
pub const MAX_INSTANCES: usize = 4_096;

/// Embedded smoke-test cottage prefab (`scenes/prefabs/test_cottage.ron`).
pub const TEST_COTTAGE_RON: &str = include_str!("../../../../scenes/prefabs/test_cottage.ron");

/// Built-in prefabs `(name, repo_relative_path, ron_text)` bundled from `scenes/prefabs/`.
pub const BUILTIN_PREFABS: &[(&str, &str, &str)] = &[
    ("test_cottage", "scenes/prefabs/test_cottage.ron", TEST_COTTAGE_RON),
    // Alpine Houses
    (
        "alpine_chalet_gable",
        "scenes/prefabs/alpine_chalet_gable.ron",
        include_str!("../../../../scenes/prefabs/alpine_chalet_gable.ron"),
    ),
    (
        "alpine_tavern_inn",
        "scenes/prefabs/alpine_tavern_inn.ron",
        include_str!("../../../../scenes/prefabs/alpine_tavern_inn.ron"),
    ),
    (
        "alpine_farmhouse",
        "scenes/prefabs/alpine_farmhouse.ron",
        include_str!("../../../../scenes/prefabs/alpine_farmhouse.ron"),
    ),
    // Alpine Castle Kit
    (
        "alpine_castle_keep",
        "scenes/prefabs/alpine_castle_keep.ron",
        include_str!("../../../../scenes/prefabs/alpine_castle_keep.ron"),
    ),
    (
        "alpine_castle_gatehouse",
        "scenes/prefabs/alpine_castle_gatehouse.ron",
        include_str!("../../../../scenes/prefabs/alpine_castle_gatehouse.ron"),
    ),
    (
        "alpine_castle_turret",
        "scenes/prefabs/alpine_castle_turret.ron",
        include_str!("../../../../scenes/prefabs/alpine_castle_turret.ron"),
    ),
    (
        "alpine_castle_wall",
        "scenes/prefabs/alpine_castle_wall.ron",
        include_str!("../../../../scenes/prefabs/alpine_castle_wall.ron"),
    ),
    // Alpine Landmarks & Bridge
    (
        "alpine_windmill",
        "scenes/prefabs/alpine_windmill.ron",
        include_str!("../../../../scenes/prefabs/alpine_windmill.ron"),
    ),
    (
        "arched_stone_bridge",
        "scenes/prefabs/arched_stone_bridge.ron",
        include_str!("../../../../scenes/prefabs/arched_stone_bridge.ron"),
    ),
    (
        "market_stall_a",
        "scenes/prefabs/market_stall_a.ron",
        include_str!("../../../../scenes/prefabs/market_stall_a.ron"),
    ),
    // Aegean Cycladic Buildings
    (
        "aegean_house_stepped",
        "scenes/prefabs/aegean_house_stepped.ron",
        include_str!("../../../../scenes/prefabs/aegean_house_stepped.ron"),
    ),
    (
        "aegean_villa_terrace",
        "scenes/prefabs/aegean_villa_terrace.ron",
        include_str!("../../../../scenes/prefabs/aegean_villa_terrace.ron"),
    ),
    (
        "aegean_taverna_pergola",
        "scenes/prefabs/aegean_taverna_pergola.ron",
        include_str!("../../../../scenes/prefabs/aegean_taverna_pergola.ron"),
    ),
    (
        "aegean_blue_dome_chapel",
        "scenes/prefabs/aegean_blue_dome_chapel.ron",
        include_str!("../../../../scenes/prefabs/aegean_blue_dome_chapel.ron"),
    ),
    // Aegean Boats & Harbour
    (
        "aegean_caique_large",
        "scenes/prefabs/aegean_caique_large.ron",
        include_str!("../../../../scenes/prefabs/aegean_caique_large.ron"),
    ),
    (
        "aegean_sailboat_small",
        "scenes/prefabs/aegean_sailboat_small.ron",
        include_str!("../../../../scenes/prefabs/aegean_sailboat_small.ron"),
    ),
    (
        "aegean_skiff",
        "scenes/prefabs/aegean_skiff.ron",
        include_str!("../../../../scenes/prefabs/aegean_skiff.ron"),
    ),
    (
        "aegean_lighthouse",
        "scenes/prefabs/aegean_lighthouse.ron",
        include_str!("../../../../scenes/prefabs/aegean_lighthouse.ron"),
    ),
    (
        "harbour_quay_bollard",
        "scenes/prefabs/harbour_quay_bollard.ron",
        include_str!("../../../../scenes/prefabs/harbour_quay_bollard.ron"),
    ),
    // Street Lanterns, Festoons & Props
    (
        "street_post_lantern",
        "scenes/prefabs/street_post_lantern.ron",
        include_str!("../../../../scenes/prefabs/street_post_lantern.ron"),
    ),
    (
        "festoon_lantern_line",
        "scenes/prefabs/festoon_lantern_line.ron",
        include_str!("../../../../scenes/prefabs/festoon_lantern_line.ron"),
    ),
    (
        "harbour_pier_lamp",
        "scenes/prefabs/harbour_pier_lamp.ron",
        include_str!("../../../../scenes/prefabs/harbour_pier_lamp.ron"),
    ),
    (
        "timber_cart_barrels",
        "scenes/prefabs/timber_cart_barrels.ron",
        include_str!("../../../../scenes/prefabs/timber_cart_barrels.ron"),
    ),
    // Lived-In Swaying Detail Prefabs
    (
        "clothesline_laundry",
        "scenes/prefabs/clothesline_laundry.ron",
        include_str!("../../../../scenes/prefabs/clothesline_laundry.ron"),
    ),
    (
        "castle_banner_pole",
        "scenes/prefabs/castle_banner_pole.ron",
        include_str!("../../../../scenes/prefabs/castle_banner_pole.ron"),
    ),
    (
        "overhead_lantern_string",
        "scenes/prefabs/overhead_lantern_string.ron",
        include_str!("../../../../scenes/prefabs/overhead_lantern_string.ron"),
    ),
    (
        "wildflower_meadow_patch",
        "scenes/prefabs/wildflower_meadow_patch.ron",
        include_str!("../../../../scenes/prefabs/wildflower_meadow_patch.ron"),
    ),
    // v2.3 Grand Medieval Citadel, Church, Crafts & Farmlands
    (
        "medieval_citadel_donjon",
        "scenes/prefabs/medieval_citadel_donjon.ron",
        include_str!("../../../../scenes/prefabs/medieval_citadel_donjon.ron"),
    ),
    (
        "medieval_drawbridge_barbican",
        "scenes/prefabs/medieval_drawbridge_barbican.ron",
        include_str!("../../../../scenes/prefabs/medieval_drawbridge_barbican.ron"),
    ),
    (
        "medieval_bastion_tower",
        "scenes/prefabs/medieval_bastion_tower.ron",
        include_str!("../../../../scenes/prefabs/medieval_bastion_tower.ron"),
    ),
    (
        "medieval_stone_church",
        "scenes/prefabs/medieval_stone_church.ron",
        include_str!("../../../../scenes/prefabs/medieval_stone_church.ron"),
    ),
    (
        "medieval_blacksmith",
        "scenes/prefabs/medieval_blacksmith.ron",
        include_str!("../../../../scenes/prefabs/medieval_blacksmith.ron"),
    ),
    (
        "medieval_pub_inn",
        "scenes/prefabs/medieval_pub_inn.ron",
        include_str!("../../../../scenes/prefabs/medieval_pub_inn.ron"),
    ),
    (
        "medieval_shop_row",
        "scenes/prefabs/medieval_shop_row.ron",
        include_str!("../../../../scenes/prefabs/medieval_shop_row.ron"),
    ),
    (
        "medieval_wagon",
        "scenes/prefabs/medieval_wagon.ron",
        include_str!("../../../../scenes/prefabs/medieval_wagon.ron"),
    ),
    (
        "medieval_barn_farmland",
        "scenes/prefabs/medieval_barn_farmland.ron",
        include_str!("../../../../scenes/prefabs/medieval_barn_farmland.ron"),
    ),
    // v2.3 Grand Greek Cycladic Town & Schooner
    (
        "aegean_clifftop_monastery",
        "scenes/prefabs/aegean_clifftop_monastery.ron",
        include_str!("../../../../scenes/prefabs/aegean_clifftop_monastery.ron"),
    ),
    (
        "aegean_venetian_fort",
        "scenes/prefabs/aegean_venetian_fort.ron",
        include_str!("../../../../scenes/prefabs/aegean_venetian_fort.ron"),
    ),
    (
        "aegean_alley_archway",
        "scenes/prefabs/aegean_alley_archway.ron",
        include_str!("../../../../scenes/prefabs/aegean_alley_archway.ron"),
    ),
    (
        "aegean_waterfront_taverna",
        "scenes/prefabs/aegean_waterfront_taverna.ron",
        include_str!("../../../../scenes/prefabs/aegean_waterfront_taverna.ron"),
    ),
    (
        "aegean_grand_schooner",
        "scenes/prefabs/aegean_grand_schooner.ron",
        include_str!("../../../../scenes/prefabs/aegean_grand_schooner.ron"),
    ),
];

const fn default_instance_scale() -> f64 {
    1.0
}

/// Sway metadata attached to a [`PrefabPart`] for wind-sway packing in PR B2.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum PrefabSwaySpec {
    /// Cloth sail pinned at `pin` with full billow at `span_m` distance.
    ClothSail {
        /// Anchor pin point in prefab-local coordinates, metres.
        #[schemars(extend("x-unit" = "m"))]
        pin: [f64; 3],
        /// Distance from `pin` at which sway weight reaches `1.0`, metres (`> 0`).
        #[schemars(range(min = 1.0e-3, max = 1.0e4))]
        #[schemars(extend("x-unit" = "m"))]
        span_m: f64,
    },
    /// Catenary rope or cable anchored at both `p0` and `p1`.
    RopeCable {
        /// First anchor point in prefab-local coordinates, metres.
        #[schemars(extend("x-unit" = "m"))]
        p0: [f64; 3],
        /// Second anchor point in prefab-local coordinates, metres.
        #[schemars(extend("x-unit" = "m"))]
        p1: [f64; 3],
    },
    /// Hanging rope or pendant anchored at `top_z` hanging down `length_m`.
    RopeHanging {
        /// Top anchor elevation in prefab-local coordinates, metres.
        #[schemars(extend("x-unit" = "m"))]
        top_z: f64,
        /// Hanging length below `top_z`, metres (`> 0`).
        #[schemars(range(min = 1.0e-3, max = 1.0e4))]
        #[schemars(extend("x-unit" = "m"))]
        length_m: f64,
        /// When `true`, clamps the lower bob segment to uniform rigid sway.
        #[serde(default)]
        rigid_bob: bool,
    },
    /// Cantilever grass / reed blade rooted at `base_z` of height `height_m`.
    Grass {
        /// Root elevation in prefab-local coordinates, metres.
        #[schemars(extend("x-unit" = "m"))]
        base_z: f64,
        /// Blade height above `base_z`, metres (`> 0`).
        #[schemars(range(min = 1.0e-3, max = 1.0e3))]
        #[schemars(extend("x-unit" = "m"))]
        height_m: f64,
    },
}

impl From<&PrefabSwaySpec> for SwayKind {
    fn from(spec: &PrefabSwaySpec) -> Self {
        match *spec {
            PrefabSwaySpec::ClothSail { pin, span_m } => Self::ClothSail { pin, span_m },
            PrefabSwaySpec::RopeCable { p0, p1 } => Self::RopeCable { p0, p1 },
            PrefabSwaySpec::RopeHanging { top_z, length_m, rigid_bob } => {
                Self::RopeHanging { top_z, length_m, rigid_bob }
            }
            PrefabSwaySpec::Grass { base_z, height_m } => Self::Grass { base_z, height_m },
        }
    }
}

/// One geometric part inside a [`PrefabSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum PrefabPart {
    /// Axis-aligned box `[min, max]`, metres.
    Cuboid {
        /// South-west-bottom corner, `[x, y, z]` metres.
        #[schemars(extend("x-unit" = "m"))]
        min: [f64; 3],
        /// North-east-top corner, `[x, y, z]` metres.
        #[schemars(extend("x-unit" = "m"))]
        max: [f64; 3],
        /// Material slot or world material label.
        material: String,
        /// When `true`, carves out solid parts evaluated before this part.
        #[serde(default, skip_serializing_if = "is_false")]
        cutout: bool,
        /// Optional dynamic wind-sway metadata.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sway: Option<PrefabSwaySpec>,
    },
    /// Oriented box at `centre` with full `size` and Euler XYZ `rot_deg`.
    RotatedBox {
        /// Box centre in prefab-local coordinates, metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// Box full extents `[sx, sy, sz]`, metres (`> 0`).
        #[schemars(extend("x-unit" = "m"))]
        size: [f64; 3],
        /// Euler XYZ rotation angles, degrees.
        #[schemars(extend("x-unit" = "deg"))]
        rot_deg: [f64; 3],
        /// Material slot or world material label.
        material: String,
        /// When `true`, carves out solid parts evaluated before this part.
        #[serde(default, skip_serializing_if = "is_false")]
        cutout: bool,
        /// Optional dynamic wind-sway metadata.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sway: Option<PrefabSwaySpec>,
    },
    /// Flat-capped tapered cylinder (frustum) from `p0` (radius `r0`) to `p1` (radius `r1`).
    Cylinder {
        /// Start cap centre, metres.
        #[schemars(extend("x-unit" = "m"))]
        p0: [f64; 3],
        /// End cap centre, metres.
        #[schemars(extend("x-unit" = "m"))]
        p1: [f64; 3],
        /// Radius at `p0`, metres (`>= 0`).
        #[schemars(range(min = 0.0, max = 1.0e4))]
        #[schemars(extend("x-unit" = "m"))]
        r0: f64,
        /// Radius at `p1`, metres (`>= 0`).
        #[schemars(range(min = 0.0, max = 1.0e4))]
        #[schemars(extend("x-unit" = "m"))]
        r1: f64,
        /// Material slot or world material label.
        material: String,
        /// When `true`, carves out solid parts evaluated before this part.
        #[serde(default, skip_serializing_if = "is_false")]
        cutout: bool,
        /// Optional dynamic wind-sway metadata.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sway: Option<PrefabSwaySpec>,
    },
    /// Axis-aligned ellipsoid at `centre` with semi-axes `radii`.
    Ellipsoid {
        /// Ellipsoid centre in prefab-local coordinates, metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// Semi-axes `[rx, ry, rz]`, metres (`> 0`).
        #[schemars(extend("x-unit" = "m"))]
        radii: [f64; 3],
        /// Material slot or world material label.
        material: String,
        /// When `true`, carves out solid parts evaluated before this part.
        #[serde(default, skip_serializing_if = "is_false")]
        cutout: bool,
        /// Optional dynamic wind-sway metadata.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sway: Option<PrefabSwaySpec>,
    },
    /// Analytic lofted chine/sheer boat hull facing `+Y` bow with hollow cockpit, keel & gunwales.
    BoatHull {
        /// Overall hull length along `Y`, metres (`> 0`).
        #[schemars(range(min = 0.1, max = 1.0e3))]
        #[schemars(extend("x-unit" = "m"))]
        length_m: f64,
        /// Maximum hull beam along `X`, metres (`> 0`).
        #[schemars(range(min = 0.1, max = 1.0e3))]
        #[schemars(extend("x-unit" = "m"))]
        beam_m: f64,
        /// Midships hull depth above keel, metres (`> 0`).
        #[schemars(range(min = 0.05, max = 1.0e2))]
        #[schemars(extend("x-unit" = "m"))]
        depth_m: f64,
        /// Sheerline rise toward bow and stern, metres (`>= 0`).
        #[schemars(range(min = 0.0, max = 1.0e2))]
        #[schemars(extend("x-unit" = "m"))]
        sheer_m: f64,
        /// Keel depth below chine bottom, metres (`>= 0`).
        #[schemars(range(min = 0.0, max = 1.0e2))]
        #[schemars(extend("x-unit" = "m"))]
        keel_m: f64,
        /// Material slot or world material label for the hull planking.
        hull_material: String,
        /// Material slot or world material label for gunwales and trim.
        trim_material: String,
        /// Material slot or world material label for decks and cockpit floorboards.
        deck_material: String,
        /// When `true`, carves out solid parts evaluated before this part.
        #[serde(default, skip_serializing_if = "is_false")]
        cutout: bool,
        /// Optional dynamic wind-sway metadata.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sway: Option<PrefabSwaySpec>,
    },
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// A reusable modular 3-D asset in its local ground-plinth frame (`+Y` North, `+Z` Up).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrefabSpec {
    /// Human-readable description of the prefab.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// Optional default material slot mapping (`slot -> world_material_label`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub palette: BTreeMap<String, String>,
    /// Ordered list of geometric parts (and `cutout` volumes).
    pub parts: Vec<PrefabPart>,
}

/// One placed instance of a [`PrefabSpec`] in [`super::WorldSpec::instances`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorldInstanceSpec {
    /// Unique or descriptive label for this placement (at most 200 characters).
    pub label: String,
    /// Name of the prefab in `world.prefabs` or `scenes/prefabs/<prefab>.ron`.
    pub prefab: String,
    /// Placement origin `[x, y, z]` metres (`z` is overridden when `ground_offset_m` is `Some`).
    #[schemars(extend("x-unit" = "m"))]
    pub position: [f64; 3],
    /// When `Some(offset)`, places the prefab origin at `terrain_height(x, y) + offset`, metres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "m"))]
    pub ground_offset_m: Option<f64>,
    /// Counter-clockwise yaw rotation around `+Z` from `+Y` North, degrees.
    #[serde(default)]
    #[schemars(extend("x-unit" = "deg"))]
    pub yaw_deg: f64,
    /// Uniform placement scale factor (`0.01` to `100.0`; default `1.0`).
    #[serde(default = "default_instance_scale")]
    #[schemars(range(min = 0.01, max = 100.0))]
    #[schemars(extend("x-unit" = "1"))]
    pub scale: f64,
    /// Per-instance material slot overrides (`slot -> world_material_label`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub palette: BTreeMap<String, String>,
}

impl PrefabSpec {
    /// Parses a [`PrefabSpec`] from RON text and validates all geometry fields.
    ///
    /// # Errors
    /// When RON parsing or [`Self::validate`] fails.
    pub fn from_ron(text: &str) -> Result<Self, SpecError> {
        let spec: Self = ron::from_str(text).map_err(|e| SpecError(format!("prefab (RON): {e}")))?;
        spec.validate("prefab")?;
        Ok(spec)
    }

    /// Serializes this prefab as formatted RON.
    #[must_use]
    pub fn to_ron(&self) -> String {
        let pretty = ron::ser::PrettyConfig::new().struct_names(false);
        ron::ser::to_string_pretty(self, pretty).expect("a prefab spec always serialises")
    }

    /// Validates all part counts, dimensions, and sway specs, prefixing error paths with `at`.
    ///
    /// # Errors
    /// When the prefab has 0 or > `MAX_PREFAB_PARTS` parts or any dimension is invalid.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        if self.parts.is_empty() || self.parts.len() > MAX_PREFAB_PARTS {
            return Err(SpecError(format!(
                "{at}.parts: {} parts; must be 1..={MAX_PREFAB_PARTS}",
                self.parts.len()
            )));
        }
        for (i, part) in self.parts.iter().enumerate() {
            let p_at = format!("{at}.parts[{i}]");
            validate_part(&p_at, part)?;
        }
        Ok(())
    }
}

fn validate_sway(at: &str, sway: &PrefabSwaySpec) -> Result<(), SpecError> {
    match sway {
        PrefabSwaySpec::ClothSail { pin, span_m } => {
            crate::spec::finite(&format!("{at}.ClothSail.pin"), pin)?;
            crate::spec::positive(&format!("{at}.ClothSail.span_m"), *span_m, 1.0e4)?;
        }
        PrefabSwaySpec::RopeCable { p0, p1 } => {
            crate::spec::finite(&format!("{at}.RopeCable.p0"), p0)?;
            crate::spec::finite(&format!("{at}.RopeCable.p1"), p1)?;
            let d2 = (p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2);
            if d2 <= 1.0e-12 {
                return Err(SpecError(format!("{at}.RopeCable: p0 and p1 must differ")));
            }
        }
        PrefabSwaySpec::RopeHanging { top_z, length_m, .. } => {
            crate::spec::finite(&format!("{at}.RopeHanging.top_z"), &[*top_z])?;
            crate::spec::positive(&format!("{at}.RopeHanging.length_m"), *length_m, 1.0e4)?;
        }
        PrefabSwaySpec::Grass { base_z, height_m } => {
            crate::spec::finite(&format!("{at}.Grass.base_z"), &[*base_z])?;
            crate::spec::positive(&format!("{at}.Grass.height_m"), *height_m, 1.0e3)?;
        }
    }
    Ok(())
}

fn validate_part(at: &str, part: &PrefabPart) -> Result<(), SpecError> {
    match part {
        PrefabPart::Cuboid { min, max, material, cutout, sway } => {
            crate::spec::finite(&format!("{at}.Cuboid.min"), min)?;
            crate::spec::finite(&format!("{at}.Cuboid.max"), max)?;
            if !(0..3).all(|a| min[a] < max[a]) {
                return Err(SpecError(format!("{at}.Cuboid: min {min:?} must be below max {max:?}")));
            }
            if !cutout && material.is_empty() {
                return Err(SpecError(format!("{at}.Cuboid.material: must not be empty")));
            }
            if let Some(s) = sway {
                validate_sway(&format!("{at}.Cuboid.sway"), s)?;
            }
        }
        PrefabPart::RotatedBox { centre, size, rot_deg, material, cutout, sway } => {
            crate::spec::finite(&format!("{at}.RotatedBox.centre"), centre)?;
            crate::spec::finite(&format!("{at}.RotatedBox.rot_deg"), rot_deg)?;
            for (axis, s) in size.iter().enumerate() {
                crate::spec::positive(&format!("{at}.RotatedBox.size[{axis}]"), *s, 1.0e4)?;
            }
            if !cutout && material.is_empty() {
                return Err(SpecError(format!("{at}.RotatedBox.material: must not be empty")));
            }
            if let Some(s) = sway {
                validate_sway(&format!("{at}.RotatedBox.sway"), s)?;
            }
        }
        PrefabPart::Cylinder { p0, p1, r0, r1, material, cutout, sway } => {
            crate::spec::finite(&format!("{at}.Cylinder.p0"), p0)?;
            crate::spec::finite(&format!("{at}.Cylinder.p1"), p1)?;
            crate::spec::within(&format!("{at}.Cylinder.r0"), *r0, (0.0, 1.0e4))?;
            crate::spec::within(&format!("{at}.Cylinder.r1"), *r1, (0.0, 1.0e4))?;
            if *r0 == 0.0 && *r1 == 0.0 {
                return Err(SpecError(format!("{at}.Cylinder: r0 and r1 cannot both be 0")));
            }
            if !cutout && material.is_empty() {
                return Err(SpecError(format!("{at}.Cylinder.material: must not be empty")));
            }
            if let Some(s) = sway {
                validate_sway(&format!("{at}.Cylinder.sway"), s)?;
            }
        }
        PrefabPart::Ellipsoid { centre, radii, material, cutout, sway } => {
            crate::spec::finite(&format!("{at}.Ellipsoid.centre"), centre)?;
            for (axis, r) in radii.iter().enumerate() {
                crate::spec::positive(&format!("{at}.Ellipsoid.radii[{axis}]"), *r, 1.0e4)?;
            }
            if !cutout && material.is_empty() {
                return Err(SpecError(format!("{at}.Ellipsoid.material: must not be empty")));
            }
            if let Some(s) = sway {
                validate_sway(&format!("{at}.Ellipsoid.sway"), s)?;
            }
        }
        PrefabPart::BoatHull {
            length_m,
            beam_m,
            depth_m,
            sheer_m,
            keel_m,
            hull_material,
            trim_material,
            deck_material,
            cutout,
            sway,
        } => {
            crate::spec::within(&format!("{at}.BoatHull.length_m"), *length_m, (0.1, 1.0e3))?;
            crate::spec::within(&format!("{at}.BoatHull.beam_m"), *beam_m, (0.1, 1.0e3))?;
            crate::spec::within(&format!("{at}.BoatHull.depth_m"), *depth_m, (0.05, 1.0e2))?;
            crate::spec::within(&format!("{at}.BoatHull.sheer_m"), *sheer_m, (0.0, 1.0e2))?;
            crate::spec::within(&format!("{at}.BoatHull.keel_m"), *keel_m, (0.0, 1.0e2))?;
            if !cutout {
                for (field, val) in [
                    ("hull_material", hull_material),
                    ("trim_material", trim_material),
                    ("deck_material", deck_material),
                ] {
                    if val.is_empty() {
                        return Err(SpecError(format!("{at}.BoatHull.{field}: must not be empty")));
                    }
                }
            }
            if let Some(s) = sway {
                validate_sway(&format!("{at}.BoatHull.sway"), s)?;
            }
        }
    }
    Ok(())
}

/// Built-in prefab names bundled directly into the binary from `scenes/prefabs/`.
/// Names of all prefabs embedded in the binary (available on native and `wasm32`).
#[must_use]
pub fn builtin_prefab_names() -> Vec<&'static str> {
    BUILTIN_PREFABS.iter().map(|&(name, _, _)| name).collect()
}

fn builtin_prefab_ron(name: &str) -> Option<&'static str> {
    BUILTIN_PREFABS.iter().find(|&&(n, _, _)| n == name).map(|&(_, _, ron)| ron)
}

fn is_safe_prefab_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.contains('\0')
}

/// Loads a prefab by `name` from `scene_prefabs`, then the embedded `scenes/prefabs/` registry,
/// and finally from `scenes/prefabs/<name>.ron` on disk (where filesystem I/O is supported).
///
/// # Errors
/// When the prefab cannot be found or fails RON parsing / validation.
pub fn load_prefab(
    name: &str,
    scene_prefabs: &BTreeMap<String, PrefabSpec>,
) -> Result<PrefabSpec, SpecError> {
    if let Some(inline) = scene_prefabs.get(name) {
        inline.validate(&format!("world.prefabs.{name}"))?;
        return Ok(inline.clone());
    }
    if let Some(ron_text) = builtin_prefab_ron(name) {
        return PrefabSpec::from_ron(ron_text);
    }
    if is_safe_prefab_name(name) {
        let rel = format!("scenes/prefabs/{name}.ron");
        let fallback = format!("{}/../../scenes/prefabs/{name}.ron", env!("CARGO_MANIFEST_DIR"));
        for path in [rel.as_str(), fallback.as_str()] {
            if let Ok(text) = std::fs::read_to_string(path) {
                return PrefabSpec::from_ron(&text);
            }
        }
    }
    Err(SpecError(format!("unknown prefab `{name}`")))
}

fn resolve_material(
    slot: &str,
    cutout: bool,
    instance_palette: &BTreeMap<String, String>,
    prefab_palette: &BTreeMap<String, String>,
    materials: &[MaterialSpec],
    make_at: &dyn Fn() -> String,
    part_idx: usize,
) -> Result<u8, SpecError> {
    if cutout {
        return Ok(0);
    }
    let resolved =
        instance_palette.get(slot).or_else(|| prefab_palette.get(slot)).map_or(slot, String::as_str);
    let idx = materials.iter().position(|m| m.label == resolved).ok_or_else(|| {
        SpecError(format!(
            "{}.parts[{part_idx}]: unknown material `{resolved}` (from slot `{slot}`)",
            make_at()
        ))
    })?;
    Ok(idx as u8)
}

fn compile_prefab_lazy(
    spec: &PrefabSpec,
    instance_palette: &BTreeMap<String, String>,
    materials: &[MaterialSpec],
    make_at: &dyn Fn() -> String,
) -> Result<CompiledPrefab, SpecError> {
    let mut parts = Vec::with_capacity(spec.parts.len());
    for (i, part) in spec.parts.iter().enumerate() {
        let res_mat = |slot: &str, cutout: bool| {
            resolve_material(slot, cutout, instance_palette, &spec.palette, materials, make_at, i)
        };
        let compiled = match part {
            PrefabPart::Cuboid { min, max, material, cutout, sway } => CompiledPrefabPart::cuboid(
                *min,
                *max,
                res_mat(material, *cutout)?,
                *cutout,
                sway.as_ref().map(SwayKind::from),
            ),
            PrefabPart::RotatedBox { centre, size, rot_deg, material, cutout, sway } => {
                CompiledPrefabPart::rotated_box(
                    *centre,
                    *size,
                    *rot_deg,
                    res_mat(material, *cutout)?,
                    *cutout,
                    sway.as_ref().map(SwayKind::from),
                )
            }
            PrefabPart::Cylinder { p0, p1, r0, r1, material, cutout, sway } => CompiledPrefabPart::cylinder(
                *p0,
                *p1,
                *r0,
                *r1,
                res_mat(material, *cutout)?,
                *cutout,
                sway.as_ref().map(SwayKind::from),
            ),
            PrefabPart::Ellipsoid { centre, radii, material, cutout, sway } => CompiledPrefabPart::ellipsoid(
                *centre,
                *radii,
                res_mat(material, *cutout)?,
                *cutout,
                sway.as_ref().map(SwayKind::from),
            ),
            PrefabPart::BoatHull {
                length_m,
                beam_m,
                depth_m,
                sheer_m,
                keel_m,
                hull_material,
                trim_material,
                deck_material,
                cutout,
                sway,
            } => CompiledPrefabPart::boat_hull(
                *length_m,
                *beam_m,
                *depth_m,
                *sheer_m,
                *keel_m,
                res_mat(hull_material, *cutout)?,
                res_mat(trim_material, *cutout)?,
                res_mat(deck_material, *cutout)?,
                *cutout,
                sway.as_ref().map(SwayKind::from),
            ),
        };
        parts.push(compiled);
    }
    Ok(CompiledPrefab::new(parts))
}

fn validate_prefab_materials(
    spec: &PrefabSpec,
    instance_palette: &BTreeMap<String, String>,
    materials: &[MaterialSpec],
    make_at: &dyn Fn() -> String,
) -> Result<(), SpecError> {
    for (i, part) in spec.parts.iter().enumerate() {
        let res_mat = |slot: &str, cutout: bool| {
            resolve_material(slot, cutout, instance_palette, &spec.palette, materials, make_at, i).map(|_| ())
        };
        match part {
            PrefabPart::Cuboid { material, cutout, .. }
            | PrefabPart::RotatedBox { material, cutout, .. }
            | PrefabPart::Cylinder { material, cutout, .. }
            | PrefabPart::Ellipsoid { material, cutout, .. } => res_mat(material, *cutout)?,
            PrefabPart::BoatHull { hull_material, trim_material, deck_material, cutout, .. } => {
                res_mat(hull_material, *cutout)?;
                res_mat(trim_material, *cutout)?;
                res_mat(deck_material, *cutout)?;
            }
        }
    }
    Ok(())
}

/// Compiles a [`PrefabSpec`] with per-instance `palette` overrides against `materials`.
///
/// # Errors
/// When any non-cutout material slot does not resolve to a material in `materials`.
pub fn compile_prefab(
    spec: &PrefabSpec,
    instance_palette: &BTreeMap<String, String>,
    materials: &[MaterialSpec],
    at: &str,
) -> Result<CompiledPrefab, SpecError> {
    compile_prefab_lazy(spec, instance_palette, materials, &|| at.to_string())
}

/// Validates all `prefabs` and `instances` of a [`super::WorldSpec`].
///
/// # Errors
/// Naming the first invalid prefab, instance, scale, or unresolved material.
pub fn validate_world_prefabs(
    prefabs: &BTreeMap<String, PrefabSpec>,
    instances: &[WorldInstanceSpec],
    materials: &[MaterialSpec],
) -> Result<(), SpecError> {
    for (name, spec) in prefabs {
        if !is_safe_prefab_name(name) {
            return Err(SpecError(format!("world.prefabs: invalid prefab name `{name}`")));
        }
        spec.validate(&format!("world.prefabs.{name}"))?;
    }
    if instances.len() > MAX_INSTANCES {
        return Err(SpecError(format!(
            "world.instances: {} instances exceeds {MAX_INSTANCES}",
            instances.len()
        )));
    }
    let mut spec_cache: HashMap<&str, PrefabSpec> = HashMap::new();
    let mut compiled_cache: HashSet<(&str, &BTreeMap<String, String>)> = HashSet::new();
    for (n, inst) in instances.iter().enumerate() {
        if inst.label.chars().count() > limits::LABEL {
            return crate::spec::short(&format!("world.instances[{n}].label"), &inst.label, limits::LABEL);
        }
        if inst.position.iter().any(|v| !(v.is_finite() && v.abs() <= limits::POSITION)) {
            return crate::spec::finite(&format!("world.instances[{n}].position"), &inst.position);
        }
        if let Some(off) = inst.ground_offset_m
            && !(off.is_finite() && off.abs() <= limits::POSITION)
        {
            return crate::spec::finite(&format!("world.instances[{n}].ground_offset_m"), &[off]);
        }
        if !(inst.yaw_deg.is_finite() && inst.yaw_deg.abs() <= limits::POSITION) {
            return crate::spec::finite(&format!("world.instances[{n}].yaw_deg"), &[inst.yaw_deg]);
        }
        if !(inst.scale.is_finite() && (0.01..=100.0).contains(&inst.scale)) {
            return crate::spec::within(&format!("world.instances[{n}].scale"), inst.scale, (0.01, 100.0));
        }
        let prefab_name = inst.prefab.as_str();
        if !spec_cache.contains_key(prefab_name) {
            let loaded = load_prefab(prefab_name, prefabs)
                .map_err(|e| SpecError(format!("world.instances[{n}].prefab: {}", e.0)))?;
            spec_cache.insert(prefab_name, loaded);
        }
        if compiled_cache.insert((prefab_name, &inst.palette)) {
            let prefab_spec = &spec_cache[prefab_name];
            validate_prefab_materials(prefab_spec, &inst.palette, materials, &|| {
                format!("world.instances[{n}]")
            })?;
        }
    }
    Ok(())
}

/// Compiles all `instances` into a spatially indexed [`PrefabSpatialIndex`], sampling ground
/// height via `sample_ground(x, y)` whenever `ground_offset_m` is `Some`.
#[must_use]
pub fn build_world_prefab_index(
    prefabs: &BTreeMap<String, PrefabSpec>,
    instances: &[WorldInstanceSpec],
    materials: &[MaterialSpec],
    sample_ground: impl Fn(f64, f64) -> Option<f64>,
) -> Option<Arc<PrefabSpatialIndex>> {
    if instances.is_empty() {
        return None;
    }
    type CompiledPrefabKey<'a> = (&'a str, &'a BTreeMap<String, String>);
    let mut spec_cache: HashMap<&str, Option<PrefabSpec>> = HashMap::new();
    let mut compiled_cache: HashMap<CompiledPrefabKey<'_>, Option<Arc<CompiledPrefab>>> = HashMap::new();
    let mut compiled = Vec::with_capacity(instances.len());
    for (n, inst) in instances.iter().enumerate() {
        let prefab_name = inst.prefab.as_str();
        let spec_opt =
            spec_cache.entry(prefab_name).or_insert_with(|| load_prefab(prefab_name, prefabs).ok());
        let Some(spec) = spec_opt.as_ref() else { continue };
        let cp_opt = compiled_cache.entry((prefab_name, &inst.palette)).or_insert_with(|| {
            compile_prefab_lazy(spec, &inst.palette, materials, &|| format!("world.instances[{n}]"))
                .ok()
                .map(Arc::new)
        });
        let Some(cp) = cp_opt.as_ref() else { continue };
        let z = match inst.ground_offset_m {
            Some(off) => sample_ground(inst.position[0], inst.position[1]).unwrap_or(inst.position[2]) + off,
            None => inst.position[2],
        };
        let pos = [inst.position[0], inst.position[1], z];
        compiled.push(Arc::new(PrefabInstanceSolid::new(Arc::clone(cp), pos, inst.yaw_deg, inst.scale)));
    }
    if compiled.is_empty() { None } else { Some(Arc::new(PrefabSpatialIndex::new(compiled))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_library_prefabs_resolve_from_embedded_builtins_without_filesystem() {
        for &(name, _, _) in BUILTIN_PREFABS {
            let ron = builtin_prefab_ron(name).unwrap_or_else(|| panic!("missing builtin prefab `{name}`"));
            PrefabSpec::from_ron(ron).unwrap_or_else(|e| panic!("invalid builtin prefab `{name}`: {e}"));
        }
        for scene in crate::LIBRARY {
            let spec = crate::SceneSpec::from_ron(scene.ron).unwrap();
            if let Some(world) = &spec.world {
                for inst in &world.instances {
                    if !world.prefabs.contains_key(&inst.prefab) {
                        assert!(
                            builtin_prefab_ron(&inst.prefab).is_some(),
                            "library scene `{}` references prefab `{}` which is not embedded in BUILTIN_PREFABS (breaks wasm32)",
                            scene.name,
                            inst.prefab
                        );
                    }
                }
            }
        }
    }
}
