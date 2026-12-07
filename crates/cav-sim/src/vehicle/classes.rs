//! The 11 classes' layouts: the cars' parts from Argonne's component shares with a fitted shell,
//! the other classes laid out by hand from published masses (`docs/research/vehicles.md` §2.3 to
//! 2.6, ported from `docs/research/vehicles/classes.py`).
//!
//! Every number marked *assumed* has no source read; the note's §8 lists them. Where a number is
//! *read* the source is named in the comment. Frame and units: [`super`].

use super::fit::{self, Knobs};
use super::nhtsa::{self, Axis};
use super::{Group, Part, Targets, VehicleClass, VehicleSpec};

/// Petrol density, kg per litre (0.72 to 0.77; from memory, not verified).
pub const PETROL_KG_PER_L: f64 = 0.74;

/// Argonne GREET 2020 (Kelly and Winjobi), mid-size car, share of the 3,054 lb of dry components
/// (read), in the order of [`Shares`]. The remainder (interior trim, instrument panel, electrics,
/// HVAC, bumpers) is [`Shares::rest`].
const SHARE_BIW: f64 = 0.224;
const SHARE_ENGINE: f64 = 0.083;
const SHARE_TRANS: f64 = 0.063;
const SHARE_WHEELS: f64 = 0.074;
const SHARE_SUSP_F: f64 = 0.053;
const SHARE_SUSP_R: f64 = 0.048;
const SHARE_BRAKES: f64 = 0.039;
const SHARE_DRIVESHAFT: f64 = 0.025;
const SHARE_STEERING: f64 = 0.016;
const SHARE_FUEL_SYS: f64 = 0.012;
const SHARE_EXHAUST: f64 = 0.021;
const SHARE_SEATS_F: f64 = 0.030;
const SHARE_SEATS_R: f64 = 0.017;
const SHARE_GLASS: f64 = 0.016;
const SHARE_DOORS: f64 = 0.081;
const SHARE_REST: f64 = 1.0
    - (SHARE_BIW
        + SHARE_ENGINE
        + SHARE_TRANS
        + SHARE_WHEELS
        + SHARE_SUSP_F
        + SHARE_SUSP_R
        + SHARE_BRAKES
        + SHARE_DRIVESHAFT
        + SHARE_STEERING
        + SHARE_FUEL_SYS
        + SHARE_EXHAUST
        + SHARE_SEATS_F
        + SHARE_SEATS_R
        + SHARE_GLASS
        + SHARE_DOORS);

/// Driver mass, kg: the EU kerb convention (Regulation 1230/2012, 75 kg).
pub const DRIVER_KG: f64 = 75.0;

/// What a car's layout is built from: published dimensions and the targets of its class.
#[derive(Clone, Copy, Debug)]
pub struct CarDims {
    /// The model.
    pub name: &'static str,
    /// Kerb mass, kg, with a 75 kg driver, fluids and 90 % fuel.
    pub kerb: f64,
    /// Wheelbase, m.
    pub wheelbase: f64,
    /// Track, m.
    pub track: f64,
    /// Overall length, m.
    pub length: f64,
    /// Overall width, m.
    pub width: f64,
    /// Overall height, m.
    pub height: f64,
    /// Front overhang, m (estimated where not published).
    pub front_overhang: f64,
    /// Rolling radius of a tyre, m.
    pub tyre_radius: f64,
    /// Fuel tank, litres (0 for the electric car).
    pub tank_l: f64,
    /// Battery pack, kg (0 for a petrol car): under the floor between the axles.
    pub battery_kg: f64,
    /// Electric motor, kg.
    pub motor_kg: f64,
    /// Which NHTSA group's front fraction and `h/roof` the layout is fitted to.
    pub group: nhtsa::Group,
    /// An assumed `(front fraction, centre height m)` in place of the group's (the electric car).
    pub assumed: Option<(f64, f64)>,
    /// Where the dimensions come from.
    pub basis: &'static str,
}

/// The VW Golf VIII 1.5 TSI.
pub const HATCHBACK: CarDims = CarDims {
    name: "hatchback (VW Golf VIII 1.5 TSI)",
    kerb: 1240.0,
    wheelbase: 2.636,
    track: 1.549,
    length: 4.284,
    width: 1.789,
    height: 1.456,
    front_overhang: 0.84,
    tyre_radius: 0.316,
    tank_l: 50.0,
    battery_kg: 0.0,
    motor_kg: 0.0,
    group: nhtsa::Group::Compact,
    assumed: None,
    basis: "auto-data.net (secondary): kerb 1240 kg, 2.636 m, 4.284 x 1.789 x 1.456 m, tank 50 L; track, overhang and tyre radius assumed",
};

/// The Toyota Camry XV70 2.5.
pub const SALOON: CarDims = CarDims {
    name: "saloon (Toyota Camry XV70 2.5)",
    kerb: 1517.0,
    wheelbase: 2.825,
    track: 1.585,
    length: 4.880,
    width: 1.840,
    height: 1.445,
    front_overhang: 0.95,
    tyre_radius: 0.33,
    tank_l: 60.0,
    battery_kg: 0.0,
    motor_kg: 0.0,
    group: nhtsa::Group::Car,
    assumed: None,
    basis: "auto-data.net (secondary): kerb 1501 to 1533 kg (mid), 2.825 m, 4.88 x 1.84 x 1.445 m, tank 60 L; track, overhang assumed",
};

/// The Toyota RAV4 2.0 front-wheel drive.
pub const SUV: CarDims = CarDims {
    name: "SUV (Toyota RAV4 2.0 FWD)",
    kerb: 1585.0,
    wheelbase: 2.690,
    track: 1.600,
    length: 4.600,
    width: 1.855,
    height: 1.690,
    front_overhang: 0.90,
    tyre_radius: 0.35,
    tank_l: 55.0,
    battery_kg: 0.0,
    motor_kg: 0.0,
    group: nhtsa::Group::Suv,
    assumed: None,
    basis: "auto-data.net (secondary): kerb 1565 to 1610 kg (mid), 2.690 m, 4.60 x 1.855 x 1.69 m, tank 55 L; track, overhang assumed",
};

/// The VW ID.3 Pro 62 kWh: **no measured target exists**, so its front fraction (0.48) and centre
/// height (0.52 m) are *assumed*.
pub const ELECTRIC_HATCHBACK: CarDims = CarDims {
    name: "battery-electric hatchback (VW ID.3 Pro 62 kWh)",
    kerb: 1737.0,
    wheelbase: 2.770,
    track: 1.542,
    length: 4.261,
    width: 1.809,
    height: 1.568,
    front_overhang: 0.84,
    tyre_radius: 0.33,
    tank_l: 0.0,
    battery_kg: 400.0,
    motor_kg: 90.0,
    group: nhtsa::Group::Car,
    assumed: Some((0.48, 0.52)),
    basis: "auto-data.net (secondary) kerb 1737 kg (ev-database.org reads 1815); pack 400 kg and motor 90 kg assumed (Model 3 480 kg and Bolt 435 kg teardowns, secondary); front fraction and height assumed",
};

/// The NCAC 2010 Toyota Yaris's dimensions (from memory of the model: *assumed*, not read), laid
/// out against the **compact-class** targets: none of the Yaris's measured numbers
/// ([`super::fixtures::YARIS`]) is a target, they are held out.
pub const SUPERMINI: CarDims = CarDims {
    name: "supermini (Toyota Yaris 2010, NCAC dimensions)",
    kerb: 1078.0,
    wheelbase: 2.54,
    track: 1.47,
    length: 3.89,
    width: 1.695,
    height: 1.50,
    front_overhang: 0.80,
    tyre_radius: 0.29,
    tank_l: 42.0,
    battery_kg: 0.0,
    motor_kg: 0.0,
    group: nhtsa::Group::Compact,
    assumed: None,
    basis: "NCAC 2010 Yaris test mass 1078 kg (read); outer dimensions from memory (assumed); tank 42 L assumed",
};

impl CarDims {
    /// The targets this car's layout is fitted to: the group's front fraction and `h/roof`, the
    /// pitch of the 16-row regression (`c M L²`), and the regressed yaw and roll for the checks.
    #[must_use]
    pub fn targets(&self) -> Targets {
        let class = nhtsa::class_targets(self.group);
        let (front_fraction, cg_height) =
            self.assumed.unwrap_or((class.front_fraction, class.h_over_roof * self.height));
        Targets {
            front_fraction,
            cg_height,
            pitch: nhtsa::regressed(Axis::Pitch, self.kerb, self.wheelbase, self.track),
            yaw: nhtsa::regressed(Axis::Yaw, self.kerb, self.wheelbase, self.track),
            roll: nhtsa::regressed(Axis::Roll, self.kerb, self.wheelbase, self.track),
        }
    }
}

fn sprung(name: &str, mass: f64, centre: [f64; 3], size: [f64; 3]) -> Part {
    Part::cuboid(name, mass, centre, size, Group::Sprung)
}

fn unsprung(name: &str, mass: f64, centre: [f64; 3], size: [f64; 3]) -> Part {
    Part::cuboid(name, mass, centre, size, Group::Unsprung)
}

/// A seated adult laid out from de Leva (1996) male segment fractions (secondary): head, trunk,
/// thighs, shanks, feet and arms. `hip` is the hip joint (x, y, z), metres. The trunk stands
/// 0.50 m, the thighs run 0.43 m forward and the shanks drop 0.43 m (assumed).
#[must_use]
pub fn occupant(mass: f64, hip: [f64; 3], name: &str) -> Vec<Part> {
    let [x, y, z] = hip;
    let arm = 2.0 * (0.0271 + 0.0162 + 0.0061);
    vec![
        sprung(&format!("{name} head"), mass * 0.0694, [x, y, z + 0.50 + 0.12], [0.18, 0.15, 0.23]),
        sprung(&format!("{name} trunk"), mass * 0.4346, [x, y, z + 0.25], [0.25, 0.40, 0.50]),
        sprung(&format!("{name} thighs"), mass * 2.0 * 0.1416, [x + 0.22, y, z], [0.43, 0.36, 0.15]),
        sprung(&format!("{name} shanks"), mass * 2.0 * 0.0433, [x + 0.43, y, z - 0.22], [0.12, 0.30, 0.43]),
        sprung(&format!("{name} feet"), mass * 2.0 * 0.0137, [x + 0.55, y, z - 0.40], [0.26, 0.30, 0.10]),
        sprung(&format!("{name} arms"), mass * arm, [x + 0.30, y, z + 0.30], [0.45, 0.50, 0.15]),
    ]
}

/// Lay a car's parts out. The knobs ([`Knobs`]) are the fit: the shell shifted `dx` metres along
/// the car, its heights scaled by `zs`, its length by `ls`, and the share `sill` of the lower
/// body carried in two low sills at the edges of the width (the fourth, roll, knob). Every part's
/// mass is fixed by the Argonne share times the car's dry mass, so the **total is the kerb mass to
/// rounding** whatever the knobs.
#[must_use]
pub fn car_parts(d: &CarDims, k: &Knobs) -> Vec<Part> {
    let bev = d.battery_kg > 0.0;
    let fuel_kg = if bev { 0.0 } else { 0.9 * d.tank_l * PETROL_KG_PER_L };
    let fluids = if bev { 12.0 } else { 22.0 };
    let mut dry = d.kerb - DRIVER_KG - fuel_kg - fluids - d.battery_kg - d.motor_kg;
    if bev {
        // No engine, gearbox, exhaust or tank: the others carry their mass.
        dry /= 1.0 - SHARE_ENGINE - SHARE_TRANS - SHARE_EXHAUST - SHARE_FUEL_SYS;
    }
    let sh = |s: f64| s * dry;
    let (wb, tr, w, h, l) = (d.wheelbase, d.track, d.width, d.height, d.length);
    let x_mid = -wb / 2.0 + (d.front_overhang - (l - wb - d.front_overhang)) / 2.0;
    let (lo, hi) = (-wb - (l - wb - d.front_overhang), d.front_overhang);
    let xb = |a: f64| x_mid + k.dx + (a - x_mid) * k.ls;
    let zc = |z: f64| z * k.zs;
    let (gc, belt) = (0.15, 0.62 * h);
    let rest = sh(SHARE_REST);
    let biw = sh(SHARE_BIW);
    let wm = sh(SHARE_WHEELS) / 4.0;
    let mut p = Vec::new();
    for (i, (x, y)) in
        [(0.0, tr / 2.0), (0.0, -tr / 2.0), (-wb, tr / 2.0), (-wb, -tr / 2.0)].into_iter().enumerate()
    {
        p.push(Part::wheel(&format!("wheel {i}"), wm, [x, y, d.tyre_radius], d.tyre_radius, 0.20));
    }
    // The lower body: the floor carries it all unless `sill` moves a share to two edge sills.
    let lower = 0.60 * biw + 0.5 * rest;
    let floor_c = [xb((lo + hi) / 2.0), 0.0, zc((gc + belt) / 2.0)];
    let floor_len = (hi - lo) * k.ls;
    p.push(sprung(
        "floor and lower body",
        lower * (1.0 - k.sill),
        floor_c,
        [floor_len, w * 0.96, zc(belt - gc)],
    ));
    if k.sill > 0.0 {
        for side in [1.0, -1.0] {
            p.push(sprung(
                if side > 0.0 { "sill left" } else { "sill right" },
                lower * k.sill / 2.0,
                [floor_c[0], side * (w / 2.0 - 0.08), zc(0.20)],
                [floor_len, 0.16, zc(0.25)],
            ));
        }
    }
    p.extend([
        sprung(
            "roof and pillars",
            0.40 * biw,
            [xb(x_mid - 0.1), 0.0, zc((belt + h) / 2.0)],
            [0.55 * l * k.ls, w * 0.85, zc(h - belt)],
        ),
        sprung(
            "glass",
            sh(SHARE_GLASS),
            [xb(x_mid - 0.1), 0.0, zc((belt + h) / 2.0)],
            [0.5 * l * k.ls, w * 0.9, zc(h - belt) * 0.95],
        ),
        sprung(
            "doors left",
            sh(SHARE_DOORS) / 2.0,
            [xb(-wb * 0.45), w / 2.0 - 0.08, zc(0.62 * (belt + gc))],
            [0.6 * wb * k.ls, 0.12, zc(belt - gc) * 0.9],
        ),
        sprung(
            "doors right",
            sh(SHARE_DOORS) / 2.0,
            [xb(-wb * 0.45), -w / 2.0 + 0.08, zc(0.62 * (belt + gc))],
            [0.6 * wb * k.ls, 0.12, zc(belt - gc) * 0.9],
        ),
        sprung(
            "bumpers, dash, trim",
            0.5 * rest,
            [xb(hi - 0.45), 0.0, zc(0.55)],
            [0.9 * k.ls, w * 0.9, zc(0.5)],
        ),
        sprung("front seats", sh(SHARE_SEATS_F), [-0.42 * wb, 0.0, 0.55], [0.55, 1.35, 0.35]),
        sprung("rear seat", sh(SHARE_SEATS_R), [-0.42 * wb - 0.85, 0.0, 0.55], [0.5, 1.35, 0.35]),
        unsprung(
            "front suspension, brakes, steering",
            sh(SHARE_SUSP_F) + 0.5 * sh(SHARE_BRAKES) + sh(SHARE_STEERING),
            [0.0, 0.0, 0.30],
            [0.5, tr * 0.9, 0.25],
        ),
        unsprung(
            "rear suspension, brakes",
            sh(SHARE_SUSP_R) + 0.5 * sh(SHARE_BRAKES),
            [-wb, 0.0, 0.30],
            [0.5, tr * 0.9, 0.25],
        ),
        sprung("driveshafts", sh(SHARE_DRIVESHAFT), [-wb / 2.0, 0.0, 0.28], [wb * 0.8, 0.3, 0.20]),
        sprung("fluids", fluids, [-0.1, 0.0, 0.45], [0.7, 0.5, 0.5]),
    ]);
    if bev {
        p.push(sprung("battery pack", d.battery_kg, [-wb / 2.0, 0.0, 0.30], [wb - 0.5, tr - 0.35, 0.14]));
        p.push(sprung("motor and inverter", d.motor_kg, [-wb, 0.0, 0.38], [0.5, 0.5, 0.4]));
    } else {
        p.extend([
            sprung("engine", sh(SHARE_ENGINE), [-0.12, 0.0, 0.55], [0.65, 0.70, 0.60]),
            sprung("gearbox", sh(SHARE_TRANS), [-0.12, 0.45, 0.45], [0.40, 0.35, 0.40]),
            sprung("exhaust", sh(SHARE_EXHAUST), [-wb * 0.65, 0.0, 0.22], [wb, 0.2, 0.15]),
            sprung("fuel tank (empty)", sh(SHARE_FUEL_SYS), [-wb + 0.55, 0.0, 0.30], [0.7, 0.75, 0.22]),
            sprung("fuel", fuel_kg, [-wb + 0.55, 0.0, 0.30], [0.7, 0.75, 0.22]),
        ]);
    }
    p.extend(occupant(DRIVER_KG, [-0.42 * wb, -0.35, 0.45], "driver"));
    p
}

/// A fitted car's spec.
fn car_spec(class: VehicleClass, d: &CarDims) -> VehicleSpec {
    let knobs = fit::baked(class).expect("a car class has fitted knobs");
    VehicleSpec {
        class,
        name: d.name,
        mass: d.kerb,
        wheelbase: d.wheelbase,
        track: d.track,
        length: d.length,
        width: d.width,
        height: d.height,
        basis: d.basis,
        parts: car_parts(d, &knobs),
        targets: Some(d.targets()),
    }
}

/// The dimensions of a car class, `None` for the others.
#[must_use]
pub fn car_dims(class: VehicleClass) -> Option<&'static CarDims> {
    match class {
        VehicleClass::Hatchback => Some(&HATCHBACK),
        VehicleClass::Saloon => Some(&SALOON),
        VehicleClass::Suv => Some(&SUV),
        VehicleClass::ElectricHatchback => Some(&ELECTRIC_HATCHBACK),
        VehicleClass::Supermini => Some(&SUPERMINI),
        _ => None,
    }
}

/// `n` axles' wheels: `xs` the axle positions, `track` between wheel centres, `mass` each, rolling
/// radius `r`, width `width`; `dual` puts a pair of tyres 0.15 m either side of each wheel centre.
fn wheels(prefix: &str, xs: &[f64], track: f64, mass: f64, r: f64, width: f64, dual: bool) -> Vec<Part> {
    let mut out = Vec::new();
    for (i, &x) in xs.iter().enumerate() {
        for side in [1.0, -1.0] {
            let ys: Vec<f64> = if dual {
                vec![side * (track / 2.0 + 0.15), side * (track / 2.0 - 0.15)]
            } else {
                vec![side * track / 2.0]
            };
            for (j, y) in ys.into_iter().enumerate() {
                let s = if side > 0.0 { 'L' } else { 'R' };
                out.push(Part::wheel(&format!("{prefix} wheel {i}{s}{j}"), mass, [x, y, r], r, width));
            }
        }
    }
    out
}

/// The Ford Transit L2H2 (3.5 t GVW), empty: kerb 2,118 kg minimum (Vanaways sheet, secondary);
/// load box 3.083 × 1.784 × 1.886 m, wheelbase 3.30 m (Vans Direct, read); engine 170 kg, gearbox
/// 60 kg and tank 70 L assumed. The layout comes to 2,203 kg with the driver.
#[must_use]
pub fn van_parts() -> Vec<Part> {
    let wb = 3.30;
    let mut p = vec![
        sprung("cab and front body", 430.0, [0.1, 0.0, 1.2], [2.0, 1.95, 1.7]),
        sprung("load box shell", 440.0, [-wb / 2.0 - 0.45, 0.0, 1.45], [3.1, 1.95, 1.9]),
        sprung("floor and chassis rails", 280.0, [-wb / 2.0 - 0.2, 0.0, 0.55], [4.6, 1.5, 0.2]),
        sprung("engine", 170.0, [0.4, 0.0, 0.7], [0.7, 0.7, 0.7]),
        sprung("gearbox", 60.0, [-0.15, 0.0, 0.55], [0.6, 0.4, 0.4]),
        unsprung("axles, suspension, brakes", 280.0, [0.0, 0.0, 0.4], [0.6, 1.7, 0.4]),
        unsprung("rear axle", 140.0, [-wb, 0.0, 0.4], [0.6, 1.7, 0.4]),
        sprung("fuel (full)", 52.0, [-1.9, 0.0, 0.35], [0.8, 0.5, 0.25]),
        sprung("fluids, battery, exhaust, seats", 180.0, [-0.9, 0.0, 0.8], [1.6, 1.4, 0.5]),
    ];
    p.extend(occupant(75.0, [-0.5, -0.35, 0.6], "driver"));
    p.extend(wheels("van", &[0.0, -wb], 1.7, 24.0, 0.34, 0.225, false));
    p
}

/// The Volvo 7900 Electric, 12 m, unladen: 12.11 × 2.55 × 3.30 m, wheelbase 6.00 m, unladen
/// 13,167 kg (198 kWh), GVW 19,500 kg (data sheet, secondary). Packs 609 kg each (read), two here,
/// on the roof and in the rear bay (positions assumed). The layout comes to 13,243 kg.
#[must_use]
pub fn bus_parts() -> Vec<Part> {
    let wb = 6.0;
    let mut p = vec![
        sprung("body shell and floor", 4300.0, [-wb / 2.0 - 0.2, 0.0, 1.55], [12.0, 2.5, 3.0]),
        unsprung("chassis, axles and suspension (front)", 1300.0, [0.0, 0.0, 0.45], [0.8, 2.2, 0.5]),
        unsprung("rear portal axle, motor, brakes", 2000.0, [-wb, 0.0, 0.5], [1.0, 2.2, 0.6]),
        sprung("battery packs (roof)", 609.0, [-wb / 2.0 - 0.5, 0.0, 3.1], [4.0, 1.9, 0.35]),
        sprung("battery packs (rear bay)", 609.0, [-wb - 1.3, 0.0, 1.0], [1.6, 2.0, 1.2]),
        sprung("seats, doors, glass, fit-out", 2900.0, [-wb / 2.0 - 0.2, 0.0, 1.6], [11.0, 2.3, 1.4]),
        sprung("other (HVAC, electrics, fluids)", 1300.0, [-wb / 2.0, 0.0, 2.0], [6.0, 2.0, 0.8]),
        sprung("driver", 75.0, [0.8, -0.35, 1.2], [0.5, 0.45, 1.0]),
    ];
    p.extend(wheels("bus", &[0.0, -wb], 2.1, 37.5, 0.52, 0.30, false));
    p
}

/// The DAF LF 280 18 t 4×2 with a box body, laden to GVM: chassis-cab unladen 5,577 kg (front
/// 3,551, rear 2,026), wheelbase 6.25 m, rear overhang 2.88 m, tank 430 L (DAF Australia sheet,
/// read); box body 2,500 kg and engine 550 kg assumed; payload 10,650 kg. 17,952.24 kg in all.
#[must_use]
pub fn rigid_lorry_parts() -> Vec<Part> {
    let (wb, oh, body_len) = (6.25, 2.88, 7.4);
    let mut p = vec![
        sprung("cab", 800.0, [0.7, 0.0, 1.9], [2.2, 2.3, 1.9]),
        sprung("engine 6.7 L", 550.0, [0.1, 0.0, 0.9], [1.1, 0.8, 0.9]),
        sprung("gearbox", 250.0, [-0.9, 0.0, 0.8], [0.9, 0.5, 0.6]),
        sprung(
            "frame rails and crossmembers",
            950.0,
            [-wb / 2.0 - 0.4, 0.0, 0.9],
            [wb + oh + 1.0, 0.9, 0.27],
        ),
        unsprung("front axle and suspension", 560.0, [0.0, 0.0, 0.5], [0.5, 2.0, 0.4]),
        unsprung("rear axle and diff", 700.0, [-wb, 0.0, 0.5], [0.6, 2.0, 0.4]),
        sprung(
            "fuel tank, 20 % full (saddle)",
            0.2 * 430.0 * 0.84 + 55.0,
            [-2.5, 1.0, 0.85],
            [1.6, 0.5, 0.6],
        ),
        sprung("box body", 2500.0, [-wb / 2.0 - 1.0, 0.0, 1.1 + 1.25], [body_len, 2.45, 2.5]),
        sprung("misc (ancillaries, battery, exhaust)", 250.0, [-1.5, 0.0, 0.8], [1.5, 1.0, 0.5]),
        sprung("driver", 75.0, [0.7, -0.4, 1.9], [0.5, 0.45, 1.0]),
    ];
    p.extend(wheels("lorry", &[0.0], 2.05, 90.0, 0.50, 0.30, false));
    p.extend(wheels("lorry", &[-wb], 1.85, 90.0, 0.50, 0.30, true));
    p.push(sprung("payload", 10_650.0, [-wb / 2.0 - 1.0, 0.0, 1.1 + 0.9], [7.2, 2.3, 1.8]));
    p
}

/// A 6×2 tractor (7,500 kg, assumed) with a 13.6 m tri-axle curtainsider (tare 7,000 kg, derived
/// from secondary listings), 44 t gross. Tractor wheelbase 3.8 m, cab over the front axle (front
/// overhang 1.2 m, assumed), fifth wheel 0.3 m ahead of the drive axle (assumed); kingpin to the
/// middle trailer axle 9.5 m (assumed: the Directive 96/53/EC limit is 12 m to the trailer's
/// REAR, read). Payload centre at 2.05 m (UMTRI-99-19: 80 in nominal, read). **This layout is not
/// a legal one**: it does not meet the Directive's swept ring (note §4.1), so no test may
/// assume it does. 43,975 kg in all.
#[must_use]
pub fn articulated_lorry_parts() -> Vec<Part> {
    let wb = 3.8;
    let kp = -wb + 0.3;
    let mut p = vec![
        sprung("cab", 1100.0, [0.05, 0.0, 2.0], [2.3, 2.45, 2.0]),
        sprung("engine 12.8 L and gearbox", 1500.0, [0.1, 0.0, 0.9], [1.9, 0.9, 1.0]),
        sprung("frame, tanks, fifth wheel, misc", 2000.0, [-wb / 2.0, 0.0, 0.95], [wb + 1.0, 1.0, 0.8]),
        unsprung("front axle", 700.0, [0.0, 0.0, 0.5], [0.5, 2.0, 0.4]),
        unsprung("drive axle, diff", 900.0, [-wb, 0.0, 0.5], [0.6, 2.0, 0.4]),
        unsprung("tag axle", 400.0, [-wb - 1.3, 0.0, 0.5], [0.5, 2.0, 0.4]),
        sprung("driver", 75.0, [0.6, -0.4, 1.9], [0.5, 0.45, 1.0]),
    ];
    p.extend(wheels("tractor", &[0.0], 2.05, 90.0, 0.50, 0.3, false));
    p.extend(wheels("tractor", &[-wb], 1.85, 90.0, 0.50, 0.3, true));
    p.extend(wheels("tractor tag", &[-wb - 1.3], 2.0, 90.0, 0.50, 0.3, false));
    let trailer_front = kp - 0.9;
    let tlen = 13.6;
    let tcentre = trailer_front - tlen / 2.0;
    let axle_xs = [kp - 9.5 + 1.31, kp - 9.5, kp - 9.5 - 1.31];
    p.extend([
        sprung("trailer floor and chassis", 3000.0, [tcentre, 0.0, 1.15], [tlen, 2.4, 0.25]),
        sprung("trailer curtains and roof", 2400.0, [tcentre, 0.0, 2.9], [tlen, 2.5, 2.6]),
        unsprung("trailer axles", 1600.0, [kp - 9.5, 0.0, 0.5], [4.0, 2.0, 0.4]),
        sprung("payload", 28_500.0, [tcentre, 0.0, 1.28 + 0.77], [13.3, 2.3, 1.55]),
    ]);
    p.extend(wheels("trailer", &axle_xs, 1.85, 90.0, 0.50, 0.3, true));
    p
}

/// The Yamaha MT-07 with a 75 kg rider: wet 183 kg, wheelbase 1.395 m, seat 0.805 m, tank 14 L
/// (EU 2025 factsheet, read); wheel masses 11.9 and 14.7 kg (Suzuki GSX-R1000, Sharp et al. 2004,
/// read); engine 62 kg and frame 38 kg assumed. 257.96 kg in all.
#[must_use]
pub fn motorbike_parts() -> Vec<Part> {
    let wb = 1.395;
    let mut p = vec![
        Part::wheel("front wheel", 11.9, [0.0, 0.0, 0.30], 0.30, 0.12),
        Part::wheel("rear wheel", 14.7, [-wb, 0.0, 0.31], 0.31, 0.18),
        sprung("engine and gearbox", 62.0, [-0.62, 0.0, 0.42], [0.5, 0.4, 0.45]),
        sprung("frame, swingarm, forks, bars", 38.0, [-0.7, 0.0, 0.58], [1.2, 0.3, 0.55]),
        sprung("fuel (full, 14 L)", 14.0 * PETROL_KG_PER_L, [-0.62, 0.0, 0.78], [0.4, 0.25, 0.20]),
        sprung("tank shell, seat, bodywork, exhaust, lights", 46.0, [-0.8, 0.0, 0.62], [1.4, 0.35, 0.45]),
    ];
    p.extend(occupant(75.0, [-0.80, 0.0, 0.88], "rider"));
    p
}

/// Meijaard et al. (2007) benchmark bicycle (read): wheelbase 1.02 m, wheel radii 0.3 and 0.35 m,
/// wheel masses 2 and 3 kg, fork and bars 4 kg; here the rider (72 kg) is laid out from de Leva
/// fractions on a 9 kg frame. 90 kg in all.
#[must_use]
pub fn bicycle_parts() -> Vec<Part> {
    let wb = 1.02;
    let mut p = vec![
        Part::wheel("front wheel", 3.0, [0.0, 0.0, 0.35], 0.35, 0.03),
        Part::wheel("rear wheel", 2.0, [-wb, 0.0, 0.30], 0.30, 0.03),
        sprung("fork and handlebar", 4.0, [-0.12, 0.0, 0.70], [0.2, 0.55, 0.5]),
        sprung("frame, saddle, chain, mudguards", 9.0, [-0.55, 0.0, 0.55], [0.9, 0.06, 0.45]),
    ];
    p.extend(occupant(72.0, [-0.75, 0.0, 0.95], "rider"));
    p
}

fn hand_spec(
    class: VehicleClass,
    name: &'static str,
    mass: f64,
    dims: [f64; 5],
    basis: &'static str,
    parts: Vec<Part>,
) -> VehicleSpec {
    let [wheelbase, track, length, width, height] = dims;
    VehicleSpec { class, name, mass, wheelbase, track, length, width, height, basis, parts, targets: None }
}

/// The spec of one class.
#[must_use]
pub fn spec(class: VehicleClass) -> VehicleSpec {
    match class {
        VehicleClass::Hatchback => car_spec(class, &HATCHBACK),
        VehicleClass::Saloon => car_spec(class, &SALOON),
        VehicleClass::Suv => car_spec(class, &SUV),
        VehicleClass::ElectricHatchback => car_spec(class, &ELECTRIC_HATCHBACK),
        VehicleClass::Supermini => car_spec(class, &SUPERMINI),
        VehicleClass::Van => hand_spec(
            class,
            "van (Ford Transit L2H2, empty)",
            2203.0,
            [3.30, 1.70, 5.53, 2.06, 2.50],
            "wheelbase 3.30 m and load box read (retailer); length, width and height from memory (assumed); masses assumed",
            van_parts(),
        ),
        VehicleClass::Bus => hand_spec(
            class,
            "bus (Volvo 7900 Electric 12 m, unladen)",
            13_243.0,
            [6.0, 2.1, 12.11, 2.55, 3.30],
            "Volvo data sheet (secondary): 12.11 x 2.55 x 3.30 m, wheelbase 6.00 m; part masses assumed to sum near 13,167 kg",
            bus_parts(),
        ),
        VehicleClass::RigidLorry => hand_spec(
            class,
            "rigid lorry (DAF LF 280 18 t 4x2, laden)",
            17_952.24,
            [6.25, 2.05, 10.33, 2.55, 3.8],
            "DAF Australia sheet (read): wheelbase 6.25 m, rear overhang 2.88 m, GVM 18,000 kg; front overhang, width and height assumed",
            rigid_lorry_parts(),
        ),
        VehicleClass::ArticulatedLorry => hand_spec(
            class,
            "articulated lorry (6x2 tractor, 13.6 m tri-axle trailer, 44 t)",
            43_975.0,
            [3.8, 2.05, 16.5, 2.55, 4.0],
            "Directive 96/53/EC limits (read): 16.50 x 2.55 x 4.00 m, 44 t; tractor and trailer masses and axle spacings assumed; NOT Directive-legal in its swept ring",
            articulated_lorry_parts(),
        ),
        VehicleClass::Motorbike => hand_spec(
            class,
            "motorbike (Yamaha MT-07 with 75 kg rider)",
            257.96,
            [1.395, 0.0, 2.005, 0.75, 1.65],
            "Yamaha EU 2025 factsheet (read): wet 183 kg, wheelbase 1.395 m; length is wheelbase plus the two wheel radii (TASK-S6-23: was 2.08 from memory); width (bars) and height (with the rider) assumed",
            motorbike_parts(),
        ),
        VehicleClass::Bicycle => hand_spec(
            class,
            "bicycle (benchmark layout with 72 kg rider)",
            90.0,
            [1.02, 0.0, 1.67, 0.60, 1.75],
            "Meijaard et al. 2007 Table 1 (read): wheelbase 1.02 m; length is wheelbase plus the two wheel radii (TASK-S6-23: was 1.75 assumed); width (bars) and height (with the rider) assumed",
            bicycle_parts(),
        ),
    }
}

/// The 11 classes' specs, in [`VehicleClass::ALL`]'s order.
#[must_use]
pub fn table() -> Vec<VehicleSpec> {
    VehicleClass::ALL.iter().map(|&c| spec(c)).collect()
}
