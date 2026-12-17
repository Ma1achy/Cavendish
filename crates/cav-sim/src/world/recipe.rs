//! A world recipe as a file (S25, TASK-S24-05; `docs/extending/a-world-recipe.md`): the data form
//! of [`cav_core::recipe::Recipe`], with a schema, checked before it is made into a generator.
//!
//! A recipe is a seed and an ordered list of layers (a box, or a height field whose surface is an
//! expression of noise and hills); `cav_core::recipe` says what each is, and how every chunk made
//! from it is the same bits on every platform. This module is only the file's form: serde and a
//! JSON schema over the core's plain types, and the conversion. Bounds are the core's
//! (`MAX_RECIPE_LAYERS`, `MAX_EXPRESSION_DEPTH`, `MAX_EXPRESSION_NODES`), checked by
//! [`RecipeSpec::generator`]; nesting past 128 levels is refused by the JSON reader before it
//! reaches them.
//!
//! Frames and units: the world's frame, metres.

use cav_core::recipe::{
    Expr, ForestSpecies as CoreForestSpecies, Generator, Layer, Recipe, Structure, TreeSize as CoreTreeSize,
    TreeSpecies as CoreTreeSpecies,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::SpecError;

/// One `(x, y)` knot of [`ExprSpec::Spline`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SplineKnot(
    #[schemars(extend("x-unit" = "1"))] pub f64,
    #[schemars(extend("x-unit" = "m"))] pub f64,
);

/// Seven tree species for procedural [`LayerSpec::Forest`] worlds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum TreeSpecies {
    /// English oak: wide crooked scaffold limbs and a broad multi-lobed dome.
    Oak,
    /// Norway spruce: straight central leader with drooping whorls and conical spire.
    NorwaySpruce,
    /// Mediterranean cypress: narrow flame-shaped columnar conifer.
    MediterraneanCypress,
    /// Olive: short gnarled trunk and airy spreading silvery-green canopy.
    Olive,
    /// Weeping willow: arching boughs with long vertical pendulous curtains.
    WeepingWillow,
    /// Silver birch: slender white bole with ascending limbs and airy oval crown.
    Birch,
    /// Scots pine: tall self-pruned trunk and flat-topped umbrella upper crown.
    ScotsPine,
}

impl From<TreeSpecies> for CoreTreeSpecies {
    fn from(s: TreeSpecies) -> Self {
        match s {
            TreeSpecies::Oak => Self::Oak,
            TreeSpecies::NorwaySpruce => Self::NorwaySpruce,
            TreeSpecies::MediterraneanCypress => Self::MediterraneanCypress,
            TreeSpecies::Olive => Self::Olive,
            TreeSpecies::WeepingWillow => Self::WeepingWillow,
            TreeSpecies::Birch => Self::Birch,
            TreeSpecies::ScotsPine => Self::ScotsPine,
        }
    }
}

impl From<CoreTreeSpecies> for TreeSpecies {
    fn from(s: CoreTreeSpecies) -> Self {
        match s {
            CoreTreeSpecies::Oak => Self::Oak,
            CoreTreeSpecies::NorwaySpruce => Self::NorwaySpruce,
            CoreTreeSpecies::MediterraneanCypress => Self::MediterraneanCypress,
            CoreTreeSpecies::Olive => Self::Olive,
            CoreTreeSpecies::WeepingWillow => Self::WeepingWillow,
            CoreTreeSpecies::Birch => Self::Birch,
            CoreTreeSpecies::ScotsPine => Self::ScotsPine,
        }
    }
}

/// Tree maturity / size class for procedural [`LayerSpec::Forest`] worlds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum TreeSize {
    /// Young juvenile tree.
    Sapling,
    /// Mature adult specimen.
    Medium,
    /// Large veteran / old-growth specimen.
    OldGrowth,
}

impl From<TreeSize> for CoreTreeSize {
    fn from(s: TreeSize) -> Self {
        match s {
            TreeSize::Sapling => Self::Sapling,
            TreeSize::Medium => Self::Medium,
            TreeSize::OldGrowth => Self::OldGrowth,
        }
    }
}

impl From<CoreTreeSize> for TreeSize {
    fn from(s: CoreTreeSize) -> Self {
        match s {
            CoreTreeSize::Sapling => Self::Sapling,
            CoreTreeSize::Medium => Self::Medium,
            CoreTreeSize::OldGrowth => Self::OldGrowth,
        }
    }
}

/// One species entry in a [`LayerSpec::Forest`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ForestSpeciesSpec {
    /// Tree species to place.
    pub species: TreeSpecies,
    /// Optional fixed size class; when omitted (`None`), sampled from `size_weights`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<TreeSize>,
    /// Relative probability weight (`0` to `1e6`, sum across species must be positive).
    #[schemars(range(min = 0.0, max = 1.0e6))]
    #[schemars(extend("x-unit" = "1"))]
    pub weight: f64,
}

const fn default_size_weights() -> [f64; 3] {
    [0.25, 0.55, 0.20]
}

const fn default_forest_surface() -> ExprSpec {
    ExprSpec::Const(0.0)
}

/// A height as a function of horizontal position, as data; see [`Expr`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum ExprSpec {
    /// A constant, metres (or a dimensionless factor), within ±1e8.
    Const(#[schemars(extend("x-unit" = "m"))] f64),
    /// Value noise on a lattice of spacing `2^spacing_log2` metres, in `[−amplitude, amplitude]`.
    Value {
        /// Base-2 logarithm of the lattice spacing, metres, −16 to 40.
        spacing_log2: i32,
        /// The largest magnitude, metres (`0` to `1e8`).
        #[schemars(extend("x-unit" = "m"))]
        amplitude: f64,
        /// Keys the lattice values with the recipe's seed; 0 is the seed itself.
        #[serde(default)]
        salt: u32,
    },
    /// Three octaves of crossed sines, in `[−1, 1]`: the rolling hills.
    Sines {
        /// The longest wavelength, metres, `1e-6` to `1e12`.
        #[schemars(extend("x-unit" = "m"))]
        wavelength: f64,
        /// Keys the phases with the recipe's seed; 0 is the seed itself.
        #[serde(default)]
        salt: u32,
    },
    /// The sum of two expressions.
    Add(Box<ExprSpec>, Box<ExprSpec>),
    /// The product of two expressions.
    Mul(Box<ExprSpec>, Box<ExprSpec>),
    /// The smaller of two expressions.
    Min(Box<ExprSpec>, Box<ExprSpec>),
    /// The larger of two expressions.
    Max(Box<ExprSpec>, Box<ExprSpec>),
    /// The magnitude of an expression.
    Abs(Box<ExprSpec>),
    /// Clamps `x` to `[lo, hi]`.
    Clamp {
        /// Lower bound, metres (or dimensionless factor).
        #[schemars(extend("x-unit" = "m"))]
        lo: f64,
        /// Upper bound, metres (or dimensionless factor).
        #[schemars(extend("x-unit" = "m"))]
        hi: f64,
        /// Input expression.
        x: Box<ExprSpec>,
    },
    /// Hermite smoothstep of `x` across `edge0..edge1`, in `[0, 1]` (`edge0 > edge1` inverts).
    Smoothstep {
        /// Edge where output reaches 0.
        #[schemars(extend("x-unit" = "1"))]
        edge0: f64,
        /// Edge where output reaches 1.
        #[schemars(extend("x-unit" = "1"))]
        edge1: f64,
        /// Input expression.
        x: Box<ExprSpec>,
    },
    /// Convex blend `(1 − u)·a + u·b` with `u = clamp(t, 0, 1)`.
    Mix {
        /// Value at `t <= 0`.
        a: Box<ExprSpec>,
        /// Value at `t >= 1`.
        b: Box<ExprSpec>,
        /// Blend factor (clamped to `[0, 1]`).
        t: Box<ExprSpec>,
    },
    /// Clamped normalised elliptical distance `min(1, sqrt(((x−cx)/rx)² + ((y−cy)/ry)²))`, in `[0, 1]`.
    Radial {
        /// Centre easting, metres.
        #[schemars(extend("x-unit" = "m"))]
        cx: f64,
        /// Centre northing, metres.
        #[schemars(extend("x-unit" = "m"))]
        cy: f64,
        /// Semi-axis along easting, metres (`>= 1e-3`).
        #[schemars(range(min = 1.0e-3, max = 1.0e8))]
        #[schemars(extend("x-unit" = "m"))]
        rx: f64,
        /// Semi-axis along northing, metres (`>= 1e-3`).
        #[schemars(range(min = 1.0e-3, max = 1.0e8))]
        #[schemars(extend("x-unit" = "m"))]
        ry: f64,
    },
    /// Portable 2-D Gaussian bell `exp(−0.5·(((x−cx)/sx)² + ((y−cy)/sy)²))`, in `[0, 1]`.
    Gaussian {
        /// Centre easting, metres.
        #[schemars(extend("x-unit" = "m"))]
        cx: f64,
        /// Centre northing, metres.
        #[schemars(extend("x-unit" = "m"))]
        cy: f64,
        /// Standard deviation along easting, metres (`>= 1e-3`).
        #[schemars(range(min = 1.0e-3, max = 1.0e8))]
        #[schemars(extend("x-unit" = "m"))]
        sx: f64,
        /// Standard deviation along northing, metres (`>= 1e-3`).
        #[schemars(range(min = 1.0e-3, max = 1.0e8))]
        #[schemars(extend("x-unit" = "m"))]
        sy: f64,
    },
    /// Clamped linear projection from `(x0, y0)` (`0`) to `(x1, y1)` (`1`), in `[0, 1]`.
    Ramp {
        /// Start easting (`0`), metres.
        #[schemars(extend("x-unit" = "m"))]
        x0: f64,
        /// Start northing (`0`), metres.
        #[schemars(extend("x-unit" = "m"))]
        y0: f64,
        /// End easting (`1`), metres.
        #[schemars(extend("x-unit" = "m"))]
        x1: f64,
        /// End northing (`1`), metres.
        #[schemars(extend("x-unit" = "m"))]
        y1: f64,
    },
    /// Multi-octave fractional Brownian motion over 2-D value noise (lacunarity 2x).
    Fbm {
        /// Base-2 logarithm of the coarsest lattice spacing, metres, −16 to 40.
        spacing_log2: i32,
        /// Number of octaves (`1` to `8`).
        #[schemars(range(min = 1, max = 8))]
        octaves: u8,
        /// Amplitude persistence per octave (`0.1` to `0.9`).
        #[schemars(range(min = 0.1, max = 0.9))]
        #[schemars(extend("x-unit" = "1"))]
        gain: f64,
        /// Base octave amplitude, metres (`0` to `1e8`).
        #[schemars(range(min = 0.0, max = 1.0e8))]
        #[schemars(extend("x-unit" = "m"))]
        amplitude: f64,
        /// Keys the octave lattices with the recipe's seed; 0 is the seed itself.
        #[serde(default)]
        salt: u32,
    },
    /// Multi-octave ridged noise over 2-D value noise (`r = 1 − min(1, 2·|v|)`, squared and weighted).
    Ridged {
        /// Base-2 logarithm of the coarsest lattice spacing, metres, −16 to 40.
        spacing_log2: i32,
        /// Number of octaves (`1` to `8`).
        #[schemars(range(min = 1, max = 8))]
        octaves: u8,
        /// Amplitude persistence per octave (`0.1` to `0.9`).
        #[schemars(range(min = 0.1, max = 0.9))]
        #[schemars(extend("x-unit" = "1"))]
        gain: f64,
        /// Base octave amplitude, metres (`0` to `1e8`).
        #[schemars(range(min = 0.0, max = 1.0e8))]
        #[schemars(extend("x-unit" = "m"))]
        amplitude: f64,
        /// Keys the octave lattices with the recipe's seed; 0 is the seed itself.
        #[serde(default)]
        salt: u32,
    },
    /// Domain-warped expression using 2 independent deterministic FBM offsets `(dx, dy)`.
    Warp {
        /// Base-2 logarithm of the warp's coarsest lattice spacing, metres, −16 to 40.
        spacing_log2: i32,
        /// Number of FBM warp octaves (`1` to `8`).
        #[schemars(range(min = 1, max = 8))]
        octaves: u8,
        /// Maximum warp displacement along each horizontal axis, metres (`0` to `1e8`).
        #[schemars(range(min = 0.0, max = 1.0e8))]
        #[schemars(extend("x-unit" = "m"))]
        displacement_m: f64,
        /// Keys the warp's two FBM fields with the recipe's seed.
        #[serde(default)]
        salt: u32,
        /// Inner expression evaluated at `(x + dx, y + dy)`.
        inner: Box<ExprSpec>,
    },
    /// Piecewise-linear spline remapping `x` across `2..=32` strictly increasing `(in_x, out_y)` knots.
    Spline {
        /// Input expression.
        x: Box<ExprSpec>,
        /// Strictly increasing `(x, y)` knots (`2` to `32`), clamped outside endpoints.
        points: Vec<SplineKnot>,
    },
}

/// One layer of a recipe; see [`Layer`]. Earlier layers take precedence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum LayerSpec {
    /// A box with its faces along the axes.
    Slab {
        /// The world material, 0 to 254.
        material: u8,
        /// The south-west-bottom corner, metres.
        #[schemars(extend("x-unit" = "m"))]
        lo: [f64; 3],
        /// The north-east-top corner, metres.
        #[schemars(extend("x-unit" = "m"))]
        hi: [f64; 3],
    },
    /// Matter over a rectangle from `bottom` up to the surface `height(x, y)`.
    HeightField {
        /// The world material, 0 to 254.
        material: u8,
        /// The rectangle's south-west corner, `[x, y]`, metres.
        #[schemars(extend("x-unit" = "m"))]
        lo: [f64; 2],
        /// Its north-east corner, `[x, y]`, metres.
        #[schemars(extend("x-unit" = "m"))]
        hi: [f64; 2],
        /// The underside, metres, up; below the lowest the surface can be.
        #[schemars(extend("x-unit" = "m"))]
        bottom: f64,
        /// The surface's height, metres, up.
        height: ExprSpec,
    },
    /// A thin or overhanging structure: a bridge, a tree, an arch, an overhang, a wall, a pole or
    /// a wire (`TASK-S25-62`), with its south-west-bottom corner at `at`.
    Structure {
        /// The world material, 0 to 254.
        material: u8,
        /// Which structure.
        kind: StructureSpec,
        /// The corner of its bounding box, `[x, y, z]` metres.
        #[schemars(extend("x-unit" = "m"))]
        at: [f64; 3],
    },
    /// A deterministic multi-species, multi-size procedural forest placed on `surface` within
    /// elevation and slope bounds.
    Forest {
        /// World material for trunks and branches, 0 to 254.
        bark_material: u8,
        /// World material for foliage canopy (mid-tone), 0 to 254.
        foliage_material: u8,
        /// Optional world material for shaded core/underside foliage, 0 to 254.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        foliage_shade_material: Option<u8>,
        /// Optional world material for sunlit outer/upper tip foliage, 0 to 254.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        foliage_tip_material: Option<u8>,
        /// The rectangle's south-west corner, `[x, y]`, metres.
        #[schemars(extend("x-unit" = "m"))]
        lo: [f64; 2],
        /// Its north-east corner, `[x, y]`, metres.
        #[schemars(extend("x-unit" = "m"))]
        hi: [f64; 2],
        /// Ground elevation expression `z(x, y)`, metres; trees stand on this surface.
        /// May be omitted when `surface_layer` names an earlier `HeightField` layer.
        #[serde(default = "default_forest_surface")]
        surface: ExprSpec,
        /// Optional index of an earlier `HeightField` layer whose `height` expression is reused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        surface_layer: Option<usize>,
        /// Target tree density, trees per hectare (`1e-3` to `2500`).
        #[schemars(range(min = 1.0e-3, max = 2500.0))]
        #[schemars(extend("x-unit" = "1/ha"))]
        density_per_ha: f64,
        /// Minimum ground elevation for tree placement, metres.
        #[schemars(extend("x-unit" = "m"))]
        min_elevation: f64,
        /// Maximum ground elevation for tree placement, metres.
        #[schemars(extend("x-unit" = "m"))]
        max_elevation: f64,
        /// Maximum terrain slope `|∇z|` (rise over run) for tree placement.
        #[schemars(range(min = 0.0, max = 1.0e6))]
        #[schemars(extend("x-unit" = "1"))]
        max_slope: f64,
        /// Relative weights for `[Sapling, Medium, OldGrowth]` when a species leaves `size` unset.
        #[serde(default = "default_size_weights")]
        #[schemars(extend("x-unit" = "1"))]
        size_weights: [f64; 3],
        /// Species mix and relative weights (1 to 32 entries).
        species: Vec<ForestSpeciesSpec>,
        /// Keys placement and tree variation with the recipe's seed; 0 uses the seed itself.
        #[serde(default)]
        salt: u32,
    },
}

/// The kinds of structure as data; see [`Structure`] for each shape and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum StructureSpec {
    /// A 20 × 8 × 1 m deck on two piers, 3 m clearance, a railing.
    Bridge,
    /// A trunk, ten branches and a canopy of clumps.
    Tree,
    /// A half ring 0.8 m thick over a 6 m span, 2 m deep.
    Arch,
    /// A cliff and a slab 3 m out over a 4.5 m cave.
    Overhang,
    /// A wall 10 m × 0.3 m × 3 m.
    Wall,
    /// A pole 0.1 m square, 6 m tall.
    Pole,
    /// A wire 5 m × 0.1 m × 0.1 m.
    Wire,
}

impl From<StructureSpec> for Structure {
    fn from(spec: StructureSpec) -> Self {
        match spec {
            StructureSpec::Bridge => Self::Bridge,
            StructureSpec::Tree => Self::Tree,
            StructureSpec::Arch => Self::Arch,
            StructureSpec::Overhang => Self::Overhang,
            StructureSpec::Wall => Self::Wall,
            StructureSpec::Pole => Self::Pole,
            StructureSpec::Wire => Self::Wire,
        }
    }
}

impl From<Structure> for StructureSpec {
    fn from(kind: Structure) -> Self {
        match kind {
            Structure::Bridge => Self::Bridge,
            Structure::Tree => Self::Tree,
            Structure::Arch => Self::Arch,
            Structure::Overhang => Self::Overhang,
            Structure::Wall => Self::Wall,
            Structure::Pole => Self::Pole,
            Structure::Wire => Self::Wire,
        }
    }
}

/// A world's recipe as a file: a seed and layers, 0 to 64.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecipeSpec {
    /// The format's version; this is 1 (`cav_core::recipe::RECIPE_VERSION`).
    pub version: u32,
    /// Keys every noise and phase of the recipe.
    pub seed: u64,
    /// The layers, in order of precedence.
    pub layers: Vec<LayerSpec>,
}

impl From<&ExprSpec> for Expr {
    fn from(spec: &ExprSpec) -> Self {
        let b = |e: &ExprSpec| Box::new(Self::from(e));
        match spec {
            ExprSpec::Const(v) => Self::Const(*v),
            ExprSpec::Value { spacing_log2, amplitude, salt } => {
                Self::Value { spacing_log2: *spacing_log2, amplitude: *amplitude, salt: *salt }
            }
            ExprSpec::Sines { wavelength, salt } => Self::Sines { wavelength: *wavelength, salt: *salt },
            ExprSpec::Add(x, y) => Self::Add(b(x), b(y)),
            ExprSpec::Mul(x, y) => Self::Mul(b(x), b(y)),
            ExprSpec::Min(x, y) => Self::Min(b(x), b(y)),
            ExprSpec::Max(x, y) => Self::Max(b(x), b(y)),
            ExprSpec::Abs(x) => Self::Abs(b(x)),
            ExprSpec::Clamp { lo, hi, x } => Self::Clamp { lo: *lo, hi: *hi, x: b(x) },
            ExprSpec::Smoothstep { edge0, edge1, x } => {
                Self::Smoothstep { edge0: *edge0, edge1: *edge1, x: b(x) }
            }
            ExprSpec::Mix { a, b: b_expr, t } => Self::Mix { a: b(a), b: b(b_expr), t: b(t) },
            ExprSpec::Radial { cx, cy, rx, ry } => Self::Radial { cx: *cx, cy: *cy, rx: *rx, ry: *ry },
            ExprSpec::Gaussian { cx, cy, sx, sy } => Self::Gaussian { cx: *cx, cy: *cy, sx: *sx, sy: *sy },
            ExprSpec::Ramp { x0, y0, x1, y1 } => Self::Ramp { x0: *x0, y0: *y0, x1: *x1, y1: *y1 },
            ExprSpec::Fbm { spacing_log2, octaves, gain, amplitude, salt } => Self::Fbm {
                spacing_log2: *spacing_log2,
                octaves: *octaves,
                gain: *gain,
                amplitude: *amplitude,
                salt: *salt,
            },
            ExprSpec::Ridged { spacing_log2, octaves, gain, amplitude, salt } => Self::Ridged {
                spacing_log2: *spacing_log2,
                octaves: *octaves,
                gain: *gain,
                amplitude: *amplitude,
                salt: *salt,
            },
            ExprSpec::Warp { spacing_log2, octaves, displacement_m, salt, inner } => Self::Warp {
                spacing_log2: *spacing_log2,
                octaves: *octaves,
                displacement_m: *displacement_m,
                salt: *salt,
                inner: b(inner),
            },
            ExprSpec::Spline { x, points } => {
                Self::Spline { x: b(x), points: points.iter().map(|k| (k.0, k.1)).collect() }
            }
        }
    }
}

impl LayerSpec {
    /// The world material index this layer names (for [`LayerSpec::Forest`], the bark material).
    #[must_use]
    pub const fn material(&self) -> u8 {
        match self {
            Self::Slab { material, .. }
            | Self::HeightField { material, .. }
            | Self::Structure { material, .. } => *material,
            Self::Forest { bark_material, .. } => *bark_material,
        }
    }
}

impl From<&LayerSpec> for Layer {
    fn from(spec: &LayerSpec) -> Self {
        match spec {
            LayerSpec::Slab { material, lo, hi } => Self::Slab { material: *material, lo: *lo, hi: *hi },
            LayerSpec::Structure { material, kind, at } => {
                Self::Structure { material: *material, kind: (*kind).into(), at: *at }
            }
            LayerSpec::HeightField { material, lo, hi, bottom, height } => Self::HeightField {
                material: *material,
                lo: *lo,
                hi: *hi,
                bottom: *bottom,
                height: height.into(),
            },
            LayerSpec::Forest {
                bark_material,
                foliage_material,
                foliage_shade_material,
                foliage_tip_material,
                lo,
                hi,
                surface,
                surface_layer: _,
                density_per_ha,
                min_elevation,
                max_elevation,
                max_slope,
                size_weights,
                species,
                salt,
            } => Self::Forest {
                bark_material: *bark_material,
                foliage_material: *foliage_material,
                foliage_shade_material: *foliage_shade_material,
                foliage_tip_material: *foliage_tip_material,
                lo: *lo,
                hi: *hi,
                surface: surface.into(),
                density_per_ha: *density_per_ha,
                min_elevation: *min_elevation,
                max_elevation: *max_elevation,
                max_slope: *max_slope,
                size_weights: *size_weights,
                species: species
                    .iter()
                    .map(|s| CoreForestSpecies {
                        species: s.species.into(),
                        size: s.size.map(CoreTreeSize::from),
                        weight: s.weight,
                    })
                    .collect(),
                salt: *salt,
            },
        }
    }
}

impl From<&Expr> for ExprSpec {
    fn from(expr: &Expr) -> Self {
        let b = |e: &Expr| Box::new(Self::from(e));
        match expr {
            Expr::Const(v) => Self::Const(*v),
            Expr::Value { spacing_log2, amplitude, salt } => {
                Self::Value { spacing_log2: *spacing_log2, amplitude: *amplitude, salt: *salt }
            }
            Expr::Sines { wavelength, salt } => Self::Sines { wavelength: *wavelength, salt: *salt },
            Expr::Add(x, y) => Self::Add(b(x), b(y)),
            Expr::Mul(x, y) => Self::Mul(b(x), b(y)),
            Expr::Min(x, y) => Self::Min(b(x), b(y)),
            Expr::Max(x, y) => Self::Max(b(x), b(y)),
            Expr::Abs(x) => Self::Abs(b(x)),
            Expr::Clamp { lo, hi, x } => Self::Clamp { lo: *lo, hi: *hi, x: b(x) },
            Expr::Smoothstep { edge0, edge1, x } => {
                Self::Smoothstep { edge0: *edge0, edge1: *edge1, x: b(x) }
            }
            Expr::Mix { a, b: b_expr, t } => Self::Mix { a: b(a), b: b(b_expr), t: b(t) },
            Expr::Radial { cx, cy, rx, ry } => Self::Radial { cx: *cx, cy: *cy, rx: *rx, ry: *ry },
            Expr::Gaussian { cx, cy, sx, sy } => Self::Gaussian { cx: *cx, cy: *cy, sx: *sx, sy: *sy },
            Expr::Ramp { x0, y0, x1, y1 } => Self::Ramp { x0: *x0, y0: *y0, x1: *x1, y1: *y1 },
            Expr::Fbm { spacing_log2, octaves, gain, amplitude, salt } => Self::Fbm {
                spacing_log2: *spacing_log2,
                octaves: *octaves,
                gain: *gain,
                amplitude: *amplitude,
                salt: *salt,
            },
            Expr::Ridged { spacing_log2, octaves, gain, amplitude, salt } => Self::Ridged {
                spacing_log2: *spacing_log2,
                octaves: *octaves,
                gain: *gain,
                amplitude: *amplitude,
                salt: *salt,
            },
            Expr::Warp { spacing_log2, octaves, displacement_m, salt, inner } => Self::Warp {
                spacing_log2: *spacing_log2,
                octaves: *octaves,
                displacement_m: *displacement_m,
                salt: *salt,
                inner: b(inner),
            },
            Expr::Spline { x, points } => {
                Self::Spline { x: b(x), points: points.iter().map(|&(kx, ky)| SplineKnot(kx, ky)).collect() }
            }
        }
    }
}

impl From<&Layer> for LayerSpec {
    fn from(layer: &Layer) -> Self {
        match layer {
            Layer::Slab { material, lo, hi } => Self::Slab { material: *material, lo: *lo, hi: *hi },
            Layer::Structure { material, kind, at } => {
                Self::Structure { material: *material, kind: (*kind).into(), at: *at }
            }
            Layer::HeightField { material, lo, hi, bottom, height } => Self::HeightField {
                material: *material,
                lo: *lo,
                hi: *hi,
                bottom: *bottom,
                height: height.into(),
            },
            Layer::Forest {
                bark_material,
                foliage_material,
                foliage_shade_material,
                foliage_tip_material,
                lo,
                hi,
                surface,
                density_per_ha,
                min_elevation,
                max_elevation,
                max_slope,
                size_weights,
                species,
                salt,
            } => Self::Forest {
                bark_material: *bark_material,
                foliage_material: *foliage_material,
                foliage_shade_material: *foliage_shade_material,
                foliage_tip_material: *foliage_tip_material,
                lo: *lo,
                hi: *hi,
                surface: surface.into(),
                surface_layer: None,
                density_per_ha: *density_per_ha,
                min_elevation: *min_elevation,
                max_elevation: *max_elevation,
                max_slope: *max_slope,
                size_weights: *size_weights,
                species: species
                    .iter()
                    .map(|s| ForestSpeciesSpec {
                        species: s.species.into(),
                        size: s.size.map(TreeSize::from),
                        weight: s.weight,
                    })
                    .collect(),
                salt: *salt,
            },
        }
    }
}

impl From<&Recipe> for RecipeSpec {
    fn from(recipe: &Recipe) -> Self {
        Self {
            version: cav_core::recipe::RECIPE_VERSION,
            seed: recipe.seed,
            layers: recipe.layers.iter().map(LayerSpec::from).collect(),
        }
    }
}

impl RecipeSpec {
    /// The recipe, as the core's plain type (not yet checked).
    /// Any `Forest::surface_layer` pointing to an earlier `HeightField` resolves its `height`.
    #[must_use]
    pub fn recipe(&self) -> Recipe {
        let mut layers = Vec::with_capacity(self.layers.len());
        for (n, spec) in self.layers.iter().enumerate() {
            let mut layer = Layer::from(spec);
            if let LayerSpec::Forest { surface_layer: Some(idx), .. } = spec
                && *idx < n
                && let Some(LayerSpec::HeightField { height, .. }) = self.layers.get(*idx)
                && let Layer::Forest { surface, .. } = &mut layer
            {
                *surface = Expr::from(height);
            }
            layers.push(layer);
        }
        Recipe { seed: self.seed, layers }
    }

    /// Reads a recipe from JSON.
    ///
    /// # Errors
    /// When the text is not a recipe, or nests past the reader's limit.
    pub fn from_json(text: &str) -> Result<Self, SpecError> {
        serde_json::from_str(text).map_err(|e| SpecError(format!("recipe: {e}")))
    }

    /// The recipe as JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Checks the version and every bound and number ([`Recipe::validate`]).
    ///
    /// # Errors
    /// Naming the first thing wrong, by its path.
    pub fn validate(&self) -> Result<(), SpecError> {
        if self.version != cav_core::recipe::RECIPE_VERSION {
            return Err(SpecError(format!(
                "recipe.version: {} is not the one this build makes chunks of, {}",
                self.version,
                cav_core::recipe::RECIPE_VERSION
            )));
        }
        for (n, layer) in self.layers.iter().enumerate() {
            if let LayerSpec::Forest { surface_layer: Some(idx), .. } = layer {
                if *idx >= n {
                    return Err(SpecError(format!(
                        "recipe.layers[{n}].surface_layer: {idx} must name an earlier HeightField layer (< {n})"
                    )));
                }
                if !matches!(self.layers.get(*idx), Some(LayerSpec::HeightField { .. })) {
                    return Err(SpecError(format!(
                        "recipe.layers[{n}].surface_layer: layer {idx} is not a HeightField"
                    )));
                }
            }
        }
        self.recipe().validate().map_err(|e| SpecError(e.0))
    }

    /// Validates this recipe inside a [`super::WorldSpec`] that defines `materials` world
    /// materials, prefixing paths with `world.` and checking every layer's material index against
    /// `0 .. materials`.
    ///
    /// # Errors
    /// When [`Self::validate`] fails or any layer names a material at or above `materials`.
    pub fn validate_in_world(&self, materials: usize) -> Result<(), SpecError> {
        self.validate().map_err(|e| SpecError(format!("world.{}", e.0)))?;
        for (n, layer) in self.layers.iter().enumerate() {
            match layer {
                LayerSpec::Forest {
                    bark_material,
                    foliage_material,
                    foliage_shade_material,
                    foliage_tip_material,
                    ..
                } => {
                    let b = usize::from(*bark_material);
                    if b >= materials {
                        return Err(SpecError(format!(
                            "world.recipe.layers[{n}].bark_material: {b} is not one of the world's {materials} materials"
                        )));
                    }
                    let f = usize::from(*foliage_material);
                    if f >= materials {
                        return Err(SpecError(format!(
                            "world.recipe.layers[{n}].foliage_material: {f} is not one of the world's {materials} materials"
                        )));
                    }
                    if let Some(m) = foliage_shade_material
                        && usize::from(*m) >= materials
                    {
                        return Err(SpecError(format!(
                            "world.recipe.layers[{n}].foliage_shade_material: {m} is not one of the world's {materials} materials"
                        )));
                    }
                    if let Some(m) = foliage_tip_material
                        && usize::from(*m) >= materials
                    {
                        return Err(SpecError(format!(
                            "world.recipe.layers[{n}].foliage_tip_material: {m} is not one of the world's {materials} materials"
                        )));
                    }
                }
                _ => {
                    let m = usize::from(layer.material());
                    if m >= materials {
                        return Err(SpecError(format!(
                            "world.recipe.layers[{n}].material: {m} is not one of the world's {materials} materials"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// A generator for the recipe, once it is valid.
    ///
    /// # Errors
    /// As [`Self::validate`].
    pub fn generator(&self) -> Result<Generator, SpecError> {
        self.validate()?;
        Generator::new(&self.recipe()).map_err(|e| SpecError(e.0))
    }
}
