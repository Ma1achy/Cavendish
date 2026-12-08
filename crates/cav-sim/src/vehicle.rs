//! Vehicles as sums of parts: the spec, the mass-property checker and the 11-class table
//! (TASK-S6-22; the research is `docs/research/vehicles.md`, whose §2 and §7 this follows).
//!
//! ## What this is for
//! A vehicle in a scene is not a point mass or one box: it is a layout of parts (shell, doors,
//! engine, tyres, seats, fuel, people), each with its own mass and place, so that the **mass
//! is the spec's to the bit**, the centre of mass sits where the published axle split and
//! centre height say, and the inertia matches the published or regressed pitch, yaw and roll. This
//! module is the *data and its checker*: [`VehicleSpec`] (a class, its outer dimensions, its
//! parts, its published targets), [`mass_properties`] (mass, centre and inertia of the parts,
//! exact: each part's own tensor plus the parallel-axis rule, no sampling), the layouts of the 11
//! classes ([`classes`]) with the fit that places the cars' shells ([`fit`]), the NHTSA rows the
//! targets come from ([`nhtsa`]) and the measured vehicles held out of every fit ([`fixtures`]).
//! The wheels' spin and steer are [`rig`] (TASK-S6-24) and the body's pitch and roll under the path's acceleration [`attitude`] (TASK-S6-26); the part library as profiles and the kinematics are TASK-S6-23 and 25 onwards;
//! the voxel body of a part is [`Part::voxel_shape`], which the tests read back.
//!
//! ## Frame and units
//! Metres, kilograms, seconds, radians. The vehicle frame: **x forward, y left, z up**, the
//! origin on the road under the **front axle's centre line**, on the vehicle's mid-line; the rear
//! axle is at `x = -wheelbase`. Inertia tensors are about the centre of mass, axes as the
//! vehicle's: `Ixx` is **roll** (about the long axis), `Iyy` **pitch**, `Izz` **yaw**, kg m².
//! The **front axle fraction** is the share of the weight on the front axle, `1 + x_cg / L`.
//!
//! ## What it may depend on
//! `cav-core` only (its voxel shapes, in [`Part::voxel_shape`]). No files, no clock, no threads:
//! every function here is pure and the table is built, not read.

pub mod attitude;
pub mod classes;
pub mod far;
pub mod fit;
pub mod fixtures;
pub mod library;
pub mod loading;
pub mod nhtsa;
pub mod rig;
pub mod slosh;

#[cfg(test)]
mod effects;
#[cfg(test)]
mod library_tests;
#[cfg(test)]
mod tests;

use cav_core::Vec3;
use cav_core::voxel::shape::{Cuboid, Cylinder};

/// Which of the 11 classes of the table a spec is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VehicleClass {
    /// A five-door hatchback: the VW Golf VIII 1.5 TSI.
    Hatchback,
    /// A saloon: the Toyota Camry XV70 2.5.
    Saloon,
    /// A small SUV: the Toyota RAV4 2.0 front-wheel drive.
    Suv,
    /// A battery-electric hatchback: the VW ID.3 Pro 62 kWh.
    ElectricHatchback,
    /// A supermini, laid out on the dimensions of the NCAC 2010 Toyota Yaris, the car the
    /// held-out measured numbers of [`fixtures::YARIS`] belong to.
    Supermini,
    /// A panel van: the Ford Transit L2H2, 3.5 t.
    Van,
    /// A 12 m battery-electric bus: the Volvo 7900 Electric.
    Bus,
    /// A rigid lorry, 18 t, 4×2: the DAF LF 280.
    RigidLorry,
    /// A tractor and a 13.6 m tri-axle semi-trailer, 44 t.
    ArticulatedLorry,
    /// A motorbike with its rider: the Yamaha MT-07.
    Motorbike,
    /// A bicycle with its rider (Meijaard's benchmark layout, a de Leva rider).
    Bicycle,
}

impl VehicleClass {
    /// All eleven, in the table's order.
    pub const ALL: [Self; 11] = [
        Self::Hatchback,
        Self::Saloon,
        Self::Suv,
        Self::ElectricHatchback,
        Self::Supermini,
        Self::Van,
        Self::Bus,
        Self::RigidLorry,
        Self::ArticulatedLorry,
        Self::Motorbike,
        Self::Bicycle,
    ];

    /// Whether the class is a car (a fitted shell and published inertia targets).
    #[must_use]
    pub fn is_car(self) -> bool {
        matches!(self, Self::Hatchback | Self::Saloon | Self::Suv | Self::ElectricHatchback | Self::Supermini)
    }
}

/// Whether a part rides on the springs (it rolls and pitches with the body) or follows the road.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// Rolls and pitches with the body.
    Sprung,
    /// Wheels, axles and what hangs from them: follows the road.
    Unsprung,
}

/// A part's solid: uniform density throughout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PartShape {
    /// A cuboid with its faces along the vehicle's axes: its centre and full sizes, metres.
    Cuboid {
        /// Centre, metres, vehicle frame.
        centre: [f64; 3],
        /// Full sizes along x, y and z, metres.
        size: [f64; 3],
    },
    /// A solid wheel (tyre and rim as one disc) with its axle along y: centre, radius, width.
    Wheel {
        /// Centre, metres, vehicle frame.
        centre: [f64; 3],
        /// Radius, metres.
        radius: f64,
        /// Width along the axle, metres.
        width: f64,
    },
}

/// One part of a vehicle: a name, a solid, a mass and whether it is sprung.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// What it is, for the picture and the tests ("engine", "front seats").
    pub name: String,
    /// Its solid.
    pub shape: PartShape,
    /// Its mass, kilograms.
    pub mass: f64,
    /// Sprung or not.
    pub group: Group,
}

impl Part {
    /// A cuboid part.
    #[must_use]
    pub fn cuboid(name: &str, mass: f64, centre: [f64; 3], size: [f64; 3], group: Group) -> Self {
        Self { name: name.to_string(), shape: PartShape::Cuboid { centre, size }, mass, group }
    }

    /// A wheel part (unsprung).
    #[must_use]
    pub fn wheel(name: &str, mass: f64, centre: [f64; 3], radius: f64, width: f64) -> Self {
        Self {
            name: name.to_string(),
            shape: PartShape::Wheel { centre, radius, width },
            mass,
            group: Group::Unsprung,
        }
    }

    /// Its centre, metres, vehicle frame.
    #[must_use]
    pub fn centre(&self) -> [f64; 3] {
        match self.shape {
            PartShape::Cuboid { centre, .. } | PartShape::Wheel { centre, .. } => centre,
        }
    }

    /// The same part with its centre moved by `by` metres.
    #[must_use]
    pub fn moved(&self, by: [f64; 3]) -> Self {
        let mut out = self.clone();
        match &mut out.shape {
            PartShape::Cuboid { centre, .. } | PartShape::Wheel { centre, .. } => {
                for a in 0..3 {
                    centre[a] += by[a];
                }
            }
        }
        out
    }

    /// The diagonal of its inertia tensor about its own centre, kg m², axes as the vehicle's:
    /// a cuboid `m (b² + c²) / 12`; a wheel `m (3r² + w²) / 12` across the axle and `m r² / 2`
    /// about it.
    #[must_use]
    pub fn own_inertia(&self) -> [f64; 3] {
        match self.shape {
            PartShape::Cuboid { size: [lx, ly, lz], .. } => {
                let k = self.mass / 12.0;
                [k * (ly * ly + lz * lz), k * (lx * lx + lz * lz), k * (lx * lx + ly * ly)]
            }
            PartShape::Wheel { radius: r, width: w, .. } => {
                let side = self.mass * (3.0 * r * r + w * w) / 12.0;
                [side, 0.5 * self.mass * r * r, side]
            }
        }
    }

    /// The box holding the solid: `(lo, hi)`, metres.
    #[must_use]
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        match self.shape {
            PartShape::Cuboid { centre, size } => (
                [centre[0] - size[0] / 2.0, centre[1] - size[1] / 2.0, centre[2] - size[2] / 2.0],
                [centre[0] + size[0] / 2.0, centre[1] + size[1] / 2.0, centre[2] + size[2] / 2.0],
            ),
            PartShape::Wheel { centre, radius, width } => (
                [centre[0] - radius, centre[1] - width / 2.0, centre[2] - radius],
                [centre[0] + radius, centre[1] + width / 2.0, centre[2] + radius],
            ),
        }
    }

    /// The part as a voxelisable solid of `cav_core`, in the vehicle frame: a [`Cuboid`] or a
    /// [`Cylinder`] with its axis along y.
    #[must_use]
    pub fn voxel_shape(&self) -> Box<dyn cav_core::voxel::Shape> {
        match self.shape {
            PartShape::Cuboid { centre, size } => Box::new(Cuboid {
                centre: Vec3::new(centre[0], centre[1], centre[2]),
                half: Vec3::new(size[0] / 2.0, size[1] / 2.0, size[2] / 2.0),
            }),
            PartShape::Wheel { centre, radius, width } => Box::new(Cylinder {
                centre: Vec3::new(centre[0], centre[1], centre[2]),
                radius,
                half_length: width / 2.0,
                axis: 1,
            }),
        }
    }
}

/// The published numbers a class's layout is held to (a car's; the rest have none: see
/// [`VehicleSpec::targets`]). Each is the NHTSA class mean or regression of [`nhtsa`] unless the
/// class's table row says otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Targets {
    /// Front axle fraction (share of the weight on the front axle), 0 to 1.
    pub front_fraction: f64,
    /// Height of the centre of mass above the road, metres.
    pub cg_height: f64,
    /// Pitch inertia `Iyy`, kg m².
    pub pitch: f64,
    /// Yaw inertia `Izz`, kg m².
    pub yaw: f64,
    /// Roll inertia `Ixx`, kg m².
    pub roll: f64,
}

/// A vehicle: its class, outer dimensions, parts and targets.
#[derive(Clone, Debug, PartialEq)]
pub struct VehicleSpec {
    /// Which class.
    pub class: VehicleClass,
    /// The model it stands for ("hatchback (VW Golf VIII 1.5 TSI)").
    pub name: &'static str,
    /// The published mass, kilograms, at the loading the layout stands for (a car: kerb mass with a
    /// 75 kg driver, fluids and 90 % fuel; the lorries laden). The parts sum to it to 1e-12
    /// relative: the test of [`mass_properties`].
    pub mass: f64,
    /// Wheelbase, metres: front axle to rear axle (the articulated lorry's: the tractor's).
    pub wheelbase: f64,
    /// Track, metres: between the centres of the wheels of an axle.
    pub track: f64,
    /// Overall length, metres.
    pub length: f64,
    /// Overall width, metres.
    pub width: f64,
    /// Overall height, metres.
    pub height: f64,
    /// Where the dimensions and the loading come from, and what is assumed.
    pub basis: &'static str,
    /// The parts, in the vehicle frame.
    pub parts: Vec<Part>,
    /// The published targets of a car, `None` for a class with none.
    pub targets: Option<Targets>,
}

/// Mass, centre of mass and inertia of a set of parts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProperties {
    /// Kilograms.
    pub mass: f64,
    /// Centre of mass, metres, vehicle frame.
    pub centre: [f64; 3],
    /// Inertia tensor about the centre of mass, kg m², axes as the vehicle's (symmetric).
    pub inertia: [[f64; 3]; 3],
}

impl MassProperties {
    /// Roll inertia `Ixx`, kg m².
    #[must_use]
    pub fn roll(&self) -> f64 {
        self.inertia[0][0]
    }

    /// Pitch inertia `Iyy`, kg m².
    #[must_use]
    pub fn pitch(&self) -> f64 {
        self.inertia[1][1]
    }

    /// Yaw inertia `Izz`, kg m².
    #[must_use]
    pub fn yaw(&self) -> f64 {
        self.inertia[2][2]
    }

    /// Centre height above the road, metres.
    #[must_use]
    pub fn height(&self) -> f64 {
        self.centre[2]
    }

    /// Front axle fraction of a vehicle of `wheelbase` metres (front axle at `x = 0`).
    #[must_use]
    pub fn front_fraction(&self, wheelbase: f64) -> f64 {
        1.0 + self.centre[0] / wheelbase
    }
}

/// A layout the checker refuses, in words.
#[derive(Clone, Debug, PartialEq)]
pub struct LayoutError(pub String);

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LayoutError {}

/// [`mass_properties`] that refuses a corrupt layout: no parts, a part whose mass, centre or size
/// is not a finite number, a mass that is not positive, or a size that is not positive.
///
/// # Errors
/// A [`LayoutError`] naming the part and the number.
pub fn try_mass_properties(parts: &[Part]) -> Result<MassProperties, LayoutError> {
    if parts.is_empty() {
        return Err(LayoutError("a vehicle with no parts has no mass properties".to_string()));
    }
    for p in parts {
        let (lo, hi) = p.bounds();
        let finite = (0..3).all(|a| lo[a].is_finite() && hi[a].is_finite());
        if !(p.mass.is_finite() && p.mass > 0.0) {
            return Err(LayoutError(format!(
                "part `{}`: mass {} kg must be a positive number",
                p.name, p.mass
            )));
        }
        if !finite || (0..3).any(|a| hi[a] <= lo[a]) {
            return Err(LayoutError(format!(
                "part `{}`: its centre and size must be finite and its size positive",
                p.name
            )));
        }
    }
    Ok(mass_properties(parts))
}

/// The exact mass, centre and inertia of `parts`: each part's own tensor
/// ([`Part::own_inertia`]) moved to the common centre by the parallel-axis rule. No sampling:
/// it is the oracle the voxelised body is held to. **Panics** on a layout [`try_mass_properties`]
/// would refuse (no parts, a mass of zero, a number that is not finite): the table's own layouts
/// are checked by a test, and a scene's go through the refusing form.
#[must_use]
pub fn mass_properties(parts: &[Part]) -> MassProperties {
    let mass: f64 = parts.iter().map(|p| p.mass).sum();
    assert!(
        mass.is_finite() && mass > 0.0,
        "mass_properties: the parts' mass is {mass} kg (use try_mass_properties to refuse a corrupt layout)"
    );
    let mut centre = [0.0; 3];
    for p in parts {
        let c = p.centre();
        for a in 0..3 {
            centre[a] += p.mass * c[a];
        }
    }
    for c in &mut centre {
        *c /= mass;
    }
    let mut inertia = [[0.0; 3]; 3];
    for p in parts {
        let own = p.own_inertia();
        let c = p.centre();
        let d = [c[0] - centre[0], c[1] - centre[1], c[2] - centre[2]];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        for a in 0..3 {
            inertia[a][a] += own[a];
            for b in 0..3 {
                let delta = if a == b { r2 } else { 0.0 };
                inertia[a][b] += p.mass * (delta - d[a] * d[b]);
            }
        }
    }
    MassProperties { mass, centre, inertia }
}

impl VehicleSpec {
    /// The mass properties of the parts ([`mass_properties`]).
    #[must_use]
    pub fn properties(&self) -> MassProperties {
        mass_properties(&self.parts)
    }

    /// How far the parts' bounding box reaches beyond (positive) or falls short of the spec's
    /// overall `[length, width, height]`, as a fraction of each: `extent / spec - 1`. Heights
    /// are from the road. **The cars' fitted shells overshoot** (see [`fit`]): this is how much.
    #[must_use]
    pub fn outline_excess(&self) -> [f64; 3] {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &self.parts {
            let (l, h) = p.bounds();
            for a in 0..3 {
                lo[a] = lo[a].min(l[a]);
                hi[a] = hi[a].max(h[a]);
            }
        }
        let z_lo = 0.0_f64.min(lo[2]);
        [
            (hi[0] - lo[0]) / self.length - 1.0,
            (hi[1] - lo[1]) / self.width - 1.0,
            (hi[2] - z_lo) / self.height - 1.0,
        ]
    }

    /// The same spec with `parts` in place of its own (for the tests' broken layouts).
    #[must_use]
    pub fn with_parts(&self, parts: Vec<Part>) -> Self {
        Self { parts, ..self.clone() }
    }
}
