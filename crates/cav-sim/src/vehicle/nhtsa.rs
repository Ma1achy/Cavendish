//! The NHTSA measured-inertia rows the cars' targets come from, and what is derived from them
//! (`docs/research/vehicles.md` §2.1; the same rows as `docs/research/vehicles/nhtsa_rows.csv`).
//!
//! Source: Heydinger, Bixel, Garrott, Pyne, Howe and Guenther, *Measured Vehicle Inertial
//! Parameters: NHTSA's Data Through November 1998*, SAE 1999-01-1336 (a third-party copy of the
//! listing was read; cite SAE, do not redistribute). Units: metres, kilograms, kg m². The 16
//! **base** rows (as tested) are all that is used: the four loaded-to-GVWR rows are in the CSV only.

/// How the note groups a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowClass {
    /// A compact car (six rows).
    Compact,
    /// A sedan (three rows, two of them old).
    Sedan,
    /// An SUV (seven rows).
    Suv,
}

/// A measured vehicle.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    /// Model year and name.
    pub name: &'static str,
    /// The note's grouping.
    pub class: RowClass,
    /// An old IPMD version (v1) whose inertias are worse than the database's 1 to 3 %.
    pub old: bool,
    /// Test mass with driver, kg.
    pub mass: f64,
    /// Wheelbase, m.
    pub wheelbase: f64,
    /// Track, m.
    pub track: f64,
    /// Roof height, m.
    pub roof: f64,
    /// Front axle to centre of mass, m.
    pub a: f64,
    /// Centre of mass height, m.
    pub h: f64,
    /// Pitch inertia `Iyy`, kg m².
    pub pitch: f64,
    /// Roll inertia `Ixx`, kg m².
    pub roll: f64,
    /// Yaw inertia `Izz`, kg m².
    pub yaw: f64,
}

/// Which target groups of rows a car class takes its class means from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// The six compact cars.
    Compact,
    /// Compact cars and sedans without the two old-IPMD rows.
    Car,
    /// The seven SUVs.
    Suv,
}

/// The 16 base rows.
pub const BASE: [Row; 16] = [
    Row {
        name: "98 Chevrolet Metro",
        class: RowClass::Compact,
        old: false,
        mass: 880.0,
        wheelbase: 2.365,
        track: 1.373,
        roof: 1.40,
        a: 0.965,
        h: 0.534,
        pitch: 987.0,
        roll: 274.0,
        yaw: 1102.0,
    },
    Row {
        name: "98 Toyota Tercel",
        class: RowClass::Compact,
        old: false,
        mass: 1054.0,
        wheelbase: 2.375,
        track: 1.394,
        roof: 1.33,
        a: 0.953,
        h: 0.502,
        pitch: 1326.0,
        roll: 343.0,
        yaw: 1473.0,
    },
    Row {
        name: "98 Honda Civic 2-door",
        class: RowClass::Compact,
        old: false,
        mass: 1144.0,
        wheelbase: 2.621,
        track: 1.470,
        roof: 1.38,
        a: 1.038,
        h: 0.513,
        pitch: 1617.0,
        roll: 365.0,
        yaw: 1785.0,
    },
    Row {
        name: "98 Mazda Protege 4-door",
        class: RowClass::Compact,
        old: false,
        mass: 1151.0,
        wheelbase: 2.601,
        track: 1.457,
        roof: 1.40,
        a: 1.005,
        h: 0.522,
        pitch: 1558.0,
        roll: 426.0,
        yaw: 1737.0,
    },
    Row {
        name: "98 Nissan Sentra",
        class: RowClass::Compact,
        old: false,
        mass: 1204.0,
        wheelbase: 2.532,
        track: 1.457,
        roof: 1.38,
        a: 0.959,
        h: 0.520,
        pitch: 1682.0,
        roll: 401.0,
        yaw: 1848.0,
    },
    Row {
        name: "98 Dodge Neon",
        class: RowClass::Compact,
        old: false,
        mass: 1244.0,
        wheelbase: 2.642,
        track: 1.457,
        roof: 1.38,
        a: 0.954,
        h: 0.507,
        pitch: 1748.0,
        roll: 441.0,
        yaw: 1945.0,
    },
    Row {
        name: "87 Toyota Camry",
        class: RowClass::Sedan,
        old: true,
        mass: 1320.0,
        wheelbase: 2.597,
        track: 1.464,
        roof: 1.35,
        a: 1.016,
        h: 0.549,
        pitch: 2494.0,
        roll: 462.0,
        yaw: 2404.0,
    },
    Row {
        name: "86 BMW 325i",
        class: RowClass::Sedan,
        old: true,
        mass: 1252.0,
        wheelbase: 2.570,
        track: 1.398,
        roof: 1.37,
        a: 1.201,
        h: 0.533,
        pitch: 2011.0,
        roll: 381.0,
        yaw: 2027.0,
    },
    Row {
        name: "88 Ford Taurus",
        class: RowClass::Sedan,
        old: false,
        mass: 1490.0,
        wheelbase: 2.692,
        track: 1.546,
        roof: 1.40,
        a: 0.955,
        h: 0.532,
        pitch: 2556.0,
        roll: 554.0,
        yaw: 2725.0,
    },
    Row {
        name: "98 Chevrolet Tracker",
        class: RowClass::Suv,
        old: false,
        mass: 1193.0,
        wheelbase: 2.200,
        track: 1.392,
        roof: 1.66,
        a: 1.005,
        h: 0.616,
        pitch: 1300.0,
        roll: 397.0,
        yaw: 1416.0,
    },
    Row {
        name: "98 Honda CR-V",
        class: RowClass::Suv,
        old: false,
        mass: 1545.0,
        wheelbase: 2.616,
        track: 1.531,
        roof: 1.65,
        a: 1.180,
        h: 0.644,
        pitch: 2471.0,
        roll: 579.0,
        yaw: 2682.0,
    },
    Row {
        name: "98 Jeep Grand Cherokee",
        class: RowClass::Suv,
        old: false,
        mass: 1805.0,
        wheelbase: 2.691,
        track: 1.493,
        roof: 1.64,
        a: 1.193,
        h: 0.695,
        pitch: 2894.0,
        roll: 695.0,
        yaw: 3101.0,
    },
    Row {
        name: "98 Isuzu Rodeo",
        class: RowClass::Suv,
        old: false,
        mass: 1850.0,
        wheelbase: 2.697,
        track: 1.516,
        roof: 1.68,
        a: 1.247,
        h: 0.633,
        pitch: 2942.0,
        roll: 685.0,
        yaw: 3105.0,
    },
    Row {
        name: "98 Toyota 4Runner",
        class: RowClass::Suv,
        old: false,
        mass: 1906.0,
        wheelbase: 2.670,
        track: 1.504,
        roof: 1.73,
        a: 1.226,
        h: 0.707,
        pitch: 3093.0,
        roll: 737.0,
        yaw: 3246.0,
    },
    Row {
        name: "98 Nissan Pathfinder",
        class: RowClass::Suv,
        old: false,
        mass: 1967.0,
        wheelbase: 2.703,
        track: 1.500,
        roof: 1.76,
        a: 1.222,
        h: 0.684,
        pitch: 3072.0,
        roll: 726.0,
        yaw: 3281.0,
    },
    Row {
        name: "98 Ford Explorer",
        class: RowClass::Suv,
        old: false,
        mass: 2018.0,
        wheelbase: 2.827,
        track: 1.484,
        roof: 1.73,
        a: 1.295,
        h: 0.697,
        pitch: 3561.0,
        roll: 740.0,
        yaw: 3682.0,
    },
];

/// The class means of a group of rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassTargets {
    /// Mean front axle fraction `1 - a / L`.
    pub front_fraction: f64,
    /// Mean centre height over roof height.
    pub h_over_roof: f64,
    /// Number of rows.
    pub n: usize,
}

fn mean(rows: &[&Row], f: impl Fn(&Row) -> f64) -> f64 {
    rows.iter().map(|r| f(r)).sum::<f64>() / rows.len() as f64
}

/// The class means of `group`.
#[must_use]
pub fn class_targets(group: Group) -> ClassTargets {
    let rows: Vec<&Row> = BASE
        .iter()
        .filter(|r| match group {
            Group::Compact => r.class == RowClass::Compact,
            Group::Car => matches!(r.class, RowClass::Compact | RowClass::Sedan) && !r.old,
            Group::Suv => r.class == RowClass::Suv,
        })
        .collect();
    ClassTargets {
        front_fraction: mean(&rows, |r| 1.0 - r.a / r.wheelbase),
        h_over_roof: mean(&rows, |r| r.h / r.roof),
        n: rows.len(),
    }
}

/// Which inertia a regression is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Pitch `Iyy = c M L²`.
    Pitch,
    /// Yaw `Izz = c M L²`.
    Yaw,
    /// Roll `Ixx = c M T²`.
    Roll,
}

/// The through-origin coefficient `c` of `I = c M s²` over the 16 base rows (`s` the wheelbase for
/// pitch and yaw, the track for roll): `c = Σ x y / Σ x²` with `x = M s²`, `y = I`. The note's
/// values are 0.2237, 0.2370 and 0.1643.
#[must_use]
pub fn coefficient(axis: Axis) -> f64 {
    let (mut xy, mut xx) = (0.0, 0.0);
    for r in &BASE {
        let (x, y) = match axis {
            Axis::Pitch => (r.mass * r.wheelbase * r.wheelbase, r.pitch),
            Axis::Yaw => (r.mass * r.wheelbase * r.wheelbase, r.yaw),
            Axis::Roll => (r.mass * r.track * r.track, r.roll),
        };
        xy += x * y;
        xx += x * x;
    }
    xy / xx
}

/// The regressed inertia of a car of `mass` kg, `wheelbase` m and `track` m, kg m²: the target
/// the layouts are held to (V1's "regressed target").
#[must_use]
pub fn regressed(axis: Axis, mass: f64, wheelbase: f64, track: f64) -> f64 {
    let s = if axis == Axis::Roll { track } else { wheelbase };
    coefficient(axis) * mass * s * s
}
