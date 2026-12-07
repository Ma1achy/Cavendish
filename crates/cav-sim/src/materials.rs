//! Materials: what matter is made of, as data (S19, `docs/slices/S19.md` §2).
//!
//! A [`MaterialSpec`] is a label, a density and a colour, with the elastic and thermal properties
//! where the material has them. The **library** is `scenes/materials.ron`, compiled in; a scene's
//! own `materials` list is looked in first ([`find`]), so a scene can add a material or change a
//! library one for itself. The world volume (S4) indexes its own list of the same kind; a voxel
//! body names its material, and its parts' materials, by label ([`crate::shape::ShapeSpec`]).
//!
//! A material may carry a density field ([`DensityFieldSpec`], TASK-S6-07): its density then
//! varies with position in the body's frame, and each voxel weighs its exact integral.
//!
//! Only the density (and its field) is read by the forward model today; the elastic properties and
//! the friction and restitution (S7) are for rigid dynamics and the thermal ones for heat (S13).
//! Units: kg/m³, Pa, 1, W/(m K), J/(kg K), 1/K.

use std::sync::OnceLock;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::{SpecError, limits};

/// The library's file, as compiled in.
pub const MATERIALS_RON: &str = include_str!("../../../scenes/materials.ron");
/// Where that file is, relative to the repository's root.
pub const MATERIALS_PATH: &str = "scenes/materials.ron";
/// The most materials a scene may define of its own.
pub const MAX_SCENE_MATERIALS: usize = 255;

/// One material.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MaterialSpec {
    /// Its name, as a body names it and legends and the paper drawing show it. At most 200
    /// characters.
    pub label: String,
    /// Kilograms per cubic metre, 0 to 1e5 (0 for matter that is drawn but weighs nothing).
    #[schemars(range(min = 0.0, max = 1.0e5))]
    #[schemars(extend("x-unit" = "kg/m^3"))]
    pub density: f64,
    /// Its colour in the picture, sRGB, as `#rrggbb`.
    pub colour: String,
    /// Young's modulus, pascals, where it has one (above 0, at most 1e13).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "Pa"), title = "Young's modulus")]
    pub young: Option<f64>,
    /// Poisson's ratio, from -1 to 0.5, where it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "1"), title = "Poisson's ratio")]
    pub poisson: Option<f64>,
    /// Thermal conductivity, watts per metre kelvin (above 0, at most 1e4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "W/(m K)"))]
    pub conductivity: Option<f64>,
    /// Specific heat capacity, joules per kilogram kelvin (above 0, at most 1e5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "J/(kg K)"), title = "Specific heat")]
    pub heat_capacity: Option<f64>,
    /// Linear thermal expansion, per kelvin (from -1e-3 to 1e-3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "1/K"), title = "Thermal expansion")]
    pub expansion: Option<f64>,
    /// Where the numbers come from. At most 200 characters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// A density that varies with position (TASK-S6-07): what is added to `density`, kg/m³, at a
    /// point of the frame of the body the material is in (metres from the body's centre). A
    /// material without one is read exactly as before. Bodies only: a world's materials refuse it
    /// (not read yet).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<DensityFieldSpec>,
    /// Friction of its surface against another's, dimensionless, 0 to 5 (S7): a pair's friction
    /// is `√(μ_a μ_b)` of the two leaves' materials at the contact. Absent for
    /// [`crate::dynamics::DEFAULT_FRICTION`] (0.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 5.0), extend("x-unit" = "1"))]
    pub friction: Option<f64>,
    /// How much of its approach speed it gives back, dimensionless, 0 (dead) to 1 (elastic) (S7):
    /// a pair's restitution is the larger of the two. Absent for
    /// [`crate::dynamics::DEFAULT_RESTITUTION`] (0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub restitution: Option<f64>,
}

/// A density field as a scene writes it ([`cav_core::density::DensityField`], which says how each
/// is integrated): added to the material's density, kg/m³, at a point of the body's frame
/// (metres). Every kind is read exactly through each voxel's moments (a polynomial on each piece
/// between known planes); the noises and the hash are integer-hashed, so a body weighs the same
/// bits on every platform.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum DensityFieldSpec {
    /// `Σ coefficient · x^a y^b z^c`, each term of total degree at most 3.
    Polynomial {
        /// The terms.
        terms: Vec<PolynomialTerm>,
    },
    /// Lattice noise: `amplitude × noise(x / wavelength)`.
    Noise {
        /// Which noise.
        kind: NoiseKindSpec,
        /// The lattice's spacing, metres (at least 1e-9).
        #[schemars(extend("x-unit" = "m"))]
        wavelength: f64,
        /// kg/m³.
        #[schemars(extend("x-unit" = "kg/m^3"))]
        amplitude: f64,
        /// Keys the lattice's values.
        #[serde(default)]
        #[schemars(extend("x-unit" = "1"))]
        seed: u64,
    },
    /// A value from `−amplitude` to `amplitude` for each cube of side `cell` of a lattice through
    /// the body's centre, from an integer hash.
    Hash {
        /// The cube's side, metres (at least 1e-9).
        #[schemars(extend("x-unit" = "m"))]
        cell: f64,
        /// kg/m³.
        #[schemars(extend("x-unit" = "kg/m^3"))]
        amplitude: f64,
        /// Keys the values.
        #[serde(default)]
        #[schemars(extend("x-unit" = "1"))]
        seed: u64,
    },
    /// Constant pieces along an axis: `values[0]` below `breaks[0]`, and so on, the last above the
    /// last break (one more value than breaks; breaks rising, metres; values kg/m³).
    Piecewise {
        /// Along which axis.
        axis: crate::shape::Axis,
        /// Metres, strictly rising.
        #[schemars(extend("x-unit" = "m"))]
        breaks: Vec<f64>,
        /// kg/m³.
        #[schemars(extend("x-unit" = "kg/m^3"))]
        values: Vec<f64>,
    },
    /// A sampled 3-D texture, blended trilinearly, 0 outside its samples: `values` x fastest,
    /// at `origin + pitch (i, j, k)`.
    Sampled {
        /// The first sample's place, metres.
        #[schemars(extend("x-unit" = "m"))]
        origin: [f64; 3],
        /// Metres between samples (at least 1e-9).
        #[schemars(extend("x-unit" = "m"))]
        pitch: f64,
        /// Samples along x, y and z, at least 2 each; at most 2^24 in all.
        #[schemars(extend("x-unit" = "1"))]
        dims: [u32; 3],
        /// kg/m³.
        #[schemars(extend("x-unit" = "kg/m^3"))]
        values: Vec<f64>,
    },
    /// The terms added.
    Sum(Vec<DensityFieldSpec>),
    /// The terms multiplied.
    Product(Vec<DensityFieldSpec>),
}

/// One term of a [`DensityFieldSpec::Polynomial`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PolynomialTerm {
    /// The powers of x, y and z; their sum at most 3.
    #[schemars(extend("x-unit" = "1"))]
    pub powers: [u8; 3],
    /// kg/m^(3 + the powers' sum).
    #[schemars(extend("x-unit" = "kg/m^(3+n)"))]
    pub coefficient: f64,
}

/// Which lattice noise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum NoiseKindSpec {
    /// Perlin's improved noise.
    Perlin,
    /// Value noise.
    Value,
}

impl DensityFieldSpec {
    /// The core's field.
    #[must_use]
    pub fn core(&self) -> cav_core::density::DensityField {
        use cav_core::density::{DensityField as F, NoiseKind};
        match self {
            Self::Polynomial { terms } => {
                F::Polynomial(terms.iter().map(|t| (t.powers, t.coefficient)).collect())
            }
            Self::Noise { kind, wavelength, amplitude, seed } => F::Noise {
                kind: match kind {
                    NoiseKindSpec::Perlin => NoiseKind::Perlin,
                    NoiseKindSpec::Value => NoiseKind::Value,
                },
                wavelength: *wavelength,
                amplitude: *amplitude,
                seed: *seed,
            },
            Self::Hash { cell, amplitude, seed } => {
                F::Hash { cell: *cell, amplitude: *amplitude, seed: *seed }
            }
            Self::Piecewise { axis, breaks, values } => F::Piecewise {
                axis: match axis {
                    crate::shape::Axis::X => 0,
                    crate::shape::Axis::Y => 1,
                    crate::shape::Axis::Z => 2,
                },
                breaks: breaks.clone(),
                values: values.clone(),
            },
            Self::Sampled { origin, pitch, dims, values } => F::Sampled {
                origin: cav_core::Vec3::from_array(*origin),
                pitch: *pitch,
                dims: *dims,
                values: values.clone(),
            },
            Self::Sum(terms) => F::Sum(terms.iter().map(Self::core).collect()),
            Self::Product(terms) => F::Product(terms.iter().map(Self::core).collect()),
        }
    }

    /// A linear field, `gradient · x` (kg/m⁴, the body's frame): a convenience for scenes and tests.
    #[must_use]
    pub fn linear(gradient: [f64; 3]) -> Self {
        let terms = (0..3)
            .filter(|a| gradient[*a] != 0.0)
            .map(|a| {
                let mut powers = [0u8; 3];
                powers[a] = 1;
                PolynomialTerm { powers, coefficient: gradient[a] }
            })
            .collect();
        Self::Polynomial { terms }
    }
}

impl MaterialSpec {
    /// A material of a label, a density (kg/m³) and a colour (`#rrggbb`), its other properties
    /// unknown.
    #[must_use]
    pub fn plain(label: &str, density: f64, colour: &str) -> Self {
        Self {
            friction: None,
            restitution: None,
            label: label.into(),
            density,
            colour: colour.into(),
            young: None,
            poisson: None,
            conductivity: None,
            heat_capacity: None,
            expansion: None,
            source: None,
            field: None,
        }
    }

    /// Checks every number and the colour, under `at` (`materials[2]`, `world.materials[0]`).
    ///
    /// # Errors
    /// The first field out of its range, by its path.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        if self.label.trim().is_empty() {
            return Err(SpecError(format!("{at}.label: must not be empty")));
        }
        crate::spec::short(&format!("{at}.label"), &self.label, limits::LABEL)?;
        crate::spec::within(&format!("{at}.density"), self.density, (0.0, limits::DENSITY))?;
        if crate::world::parse_colour(&self.colour).is_none() {
            return Err(SpecError(format!("{at}.colour: `{}` is not a colour `#rrggbb`", self.colour)));
        }
        let open = |name: &str, value: Option<f64>, most: f64| match value {
            Some(v) if !(v.is_finite() && v > 0.0 && v <= most) => {
                Err(SpecError(format!("{at}.{name}: {v} must be above 0 and at most {most:e}")))
            }
            _ => Ok(()),
        };
        open("young", self.young, 1.0e13)?;
        open("conductivity", self.conductivity, 1.0e4)?;
        open("heat_capacity", self.heat_capacity, 1.0e5)?;
        if let Some(nu) = self.poisson {
            crate::spec::within(&format!("{at}.poisson"), nu, (-1.0, 0.5))?;
        }
        if let Some(alpha) = self.expansion {
            crate::spec::within(&format!("{at}.expansion"), alpha, (-1.0e-3, 1.0e-3))?;
        }
        if let Some(source) = &self.source {
            crate::spec::short(&format!("{at}.source"), source, limits::LABEL)?;
        }
        crate::dynamics::spec::validate_surface(at, self.friction, self.restitution)?;
        if let Some(field) = &self.field {
            field.core().validate(&format!("{at}.field")).map_err(|e| SpecError(e.0))?;
        }
        Ok(())
    }

    /// Its colour as sRGB bytes (mid grey if the text is not a colour, which validation refuses).
    #[must_use]
    pub fn rgb(&self) -> [u8; 3] {
        crate::world::parse_colour(&self.colour).unwrap_or([128; 3])
    }
}

/// The library, in the file's order.
///
/// # Panics
/// When the built-in file does not read: `the_library_is_valid` fails first.
pub fn library() -> &'static [MaterialSpec] {
    static LIBRARY: OnceLock<Vec<MaterialSpec>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| ron::from_str(MATERIALS_RON).expect("scenes/materials.ron reads (a test holds it)"))
}

/// The material called `label`: the scene's own (`scene`, a scene's `materials`) if it has one of
/// that label, else the library's.
#[must_use]
pub fn find<'a>(scene: &'a [MaterialSpec], label: &str) -> Option<&'a MaterialSpec> {
    scene.iter().find(|m| m.label == label).or_else(|| library().iter().find(|m| m.label == label))
}

/// Every material a scene can name: its own, then the library's it does not shadow.
#[must_use]
pub fn every(scene: &[MaterialSpec]) -> Vec<&MaterialSpec> {
    let mut out: Vec<&MaterialSpec> = scene.iter().collect();
    out.extend(library().iter().filter(|m| !scene.iter().any(|s| s.label == m.label)));
    out
}

/// Checks a scene's own materials: each valid, the labels unique, at most
/// [`MAX_SCENE_MATERIALS`].
///
/// # Errors
/// The first that fails, by its path under `materials`.
pub fn validate(scene: &[MaterialSpec]) -> Result<(), SpecError> {
    if scene.len() > MAX_SCENE_MATERIALS {
        return Err(SpecError(format!(
            "materials: {} materials is more than {MAX_SCENE_MATERIALS}",
            scene.len()
        )));
    }
    for (n, m) in scene.iter().enumerate() {
        m.validate(&format!("materials[{n}]"))?;
        if scene[..n].iter().any(|o| o.label == m.label) {
            return Err(SpecError(format!("materials[{n}].label: `{}` is used twice", m.label)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_library_is_valid() {
        // S19 M1: every entry reads and is valid, the labels unique, each with a source. Control:
        // the file with a label written twice is refused, naming the second.
        let all = library();
        assert!(all.len() >= 12, "{} materials", all.len());
        assert_eq!(validate(all), Ok(()));
        assert!(all.iter().all(|m| m.density > 0.0 && m.source.is_some()), "each weighs and says whence");
        assert_eq!(find(&[], "lead").map(|m| m.density), Some(11340.0));
        let mut doubled = all.to_vec();
        doubled.push(all[0].clone());
        let why = validate(&doubled).unwrap_err().0;
        assert!(why.starts_with(&format!("materials[{}].label", all.len())), "{why}");
    }

    /// An sRGB colour in CIE L*a*b* (D65).
    fn lab([r, g, b]: [u8; 3]) -> [f64; 3] {
        let lin = |v: u8| {
            let v = f64::from(v) / 255.0;
            if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        let (r, g, b) = (lin(r), lin(g), lin(b));
        let x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.950_47;
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.088_83;
        let d: f64 = 6.0 / 29.0;
        let f = |t: f64| if t > d.powi(3) { t.cbrt() } else { t / (3.0 * d * d) + 4.0 / 29.0 };
        [116.0 * f(y) - 16.0, 500.0 * (f(x) - f(y)), 200.0 * (f(y) - f(z))]
    }

    /// How far apart two colours look: the CIE 1976 ΔE*ab.
    fn apart(a: [u8; 3], b: [u8; 3]) -> f64 {
        let (a, b) = (lab(a), lab(b));
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    #[test]
    fn every_two_materials_look_apart() {
        // S19's review, UX and minor 20: steel, tungsten and lead were three greys a few units of
        // ΔE apart. Every two library materials are now at least 15 apart (2.3 is the least a
        // person sees; 15 is plain at a glance). Control: the colours steel and tungsten had are
        // under it.
        let all = library();
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                let d = apart(a.rgb(), b.rgb());
                assert!(d >= 15.0, "{} and {} are {d:.1} apart", a.label, b.label);
            }
        }
        assert!(
            apart([0x8a, 0x8f, 0x96], [0x7d, 0x83, 0x8a]) < 15.0,
            "the control: the old steel and tungsten"
        );
    }

    #[test]
    fn a_scene_s_material_comes_before_the_library_s() {
        // A scene that says lead is lighter (a hollow brick of it) has its own way; the library's
        // lead is untouched, and a label neither has is none. Control: without the scene's, the
        // library's.
        let own = [MaterialSpec { label: "lead".into(), density: 5000.0, ..library()[1].clone() }];
        assert_eq!(find(&own, "lead").map(|m| m.density), Some(5000.0));
        assert_eq!(find(&[], "lead").map(|m| m.density), Some(11340.0));
        assert!(find(&own, "unobtainium").is_none());
        let every = every(&own);
        assert_eq!(every.iter().filter(|m| m.label == "lead").count(), 1);
        assert_eq!(every.len(), library().len());
        let bad = MaterialSpec { colour: "red".into(), ..own[0].clone() };
        assert!(bad.validate("materials[0]").unwrap_err().0.starts_with("materials[0].colour"));
        let soft = MaterialSpec { poisson: Some(0.7), ..own[0].clone() };
        assert!(soft.validate("m").unwrap_err().0.starts_with("m.poisson"));
    }
}
