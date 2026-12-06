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

use cav_core::recipe::{Expr, Generator, Layer, Recipe, Structure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::SpecError;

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
        }
    }
}

impl LayerSpec {
    /// The world material index this layer names.
    #[must_use]
    pub const fn material(&self) -> u8 {
        match self {
            Self::Slab { material, .. } | Self::HeightField { material, .. } | Self::Structure { material, .. } => {
                *material
            }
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
    #[must_use]
    pub fn recipe(&self) -> Recipe {
        Recipe { seed: self.seed, layers: self.layers.iter().map(Layer::from).collect() }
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
            let m = usize::from(layer.material());
            if m >= materials {
                return Err(SpecError(format!(
                    "world.recipe.layers[{n}].material: {m} is not one of the world's {materials} materials"
                )));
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
