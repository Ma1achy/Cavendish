//! The part library: each of the 11 classes drawn from **profiles** (TASK-S6-23; the research is
//! `docs/research/vehicles.md` §3.2).
//!
//! [`super::classes`] lays a class out as boxes and discs for the exact checker. This module
//! redraws the same parts, with the same masses, as the scene's own solids: an
//! [`ShapeKind::Extrude`] of a side outline (a closed Catmull–Rom curve for a car's lower body, a
//! trapezoid for its greenhouse, a rounded rectangle for a block) or an [`ShapeKind::Revolve`] (a
//! tyre-and-rim half-section for a wheel, a rectangle for an axle or a shaft). **No mesh is
//! imported**: every outline is drawn from the published outer dimensions listed in [`credits`],
//! which are facts; no CAD, mesh or drawing of anyone is copied.
//!
//! ## What a model is
//! A [`VehicleModel`] is a list of distinct solids ([`VehicleModel::shapes`]) and a list of
//! [`LibraryPart`]s that *instance* them: the four wheels of a car are one shape placed four times,
//! the two doors one shape twice. Each part is its own body (its own voxel tree, when a scene
//! voxelises it, [`VehicleModel::shape_spec`]) with its own mass, placed by its centre.
//!
//! ## The outline is held, not fitted
//! The spec's layout of S6-22 is an inertia surrogate and overshoots the published outline (its
//! fitted shells reach 4 to 36 % past the length). The library keeps every part's mass and name
//! and puts each inside the outline: a part that sticks out is **shifted** in, one larger than the
//! outline is **trimmed**, and the part reaching furthest on each side is **stretched** to touch
//! the outline when it falls short (by at most [`MAX_STRETCH`] of the dimension). Wheels are never
//! moved (except the articulated lorry's trailer's, which go with the trailer, [`TRAILER_SHIFT`]):
//! they sit where the spec says, tangent to the road. Every such change is written down in
//! [`VehicleModel::adjustments`]. The mass is therefore the spec's (to 1e-15 relative: the two-wheelers' handlebar is taken off a part's mass and added back, which rounds); the centre and the
//! inertia are the library's own ([`VehicleModel::moments`]) and are compared with the spec's in
//! the tests, not assumed equal.
//!
//! ## Frame and units
//! As [`super`]: metres, kilograms, **x forward, y left, z up**, the origin on the road under the
//! front axle. A part's `at` is the centre of its bounding box (a wheel's, its axle).
//!
//! ## What it may depend on
//! `cav-core` (voxel solids) and the scene's shape types. No files, no clock, no threads.

use cav_core::Vec3;
use cav_core::voxel::{Grid, Moments, Shape, voxelise};

use super::classes::{self, car_dims};
use super::{Group, LayoutError, Part, PartShape, VehicleClass, VehicleSpec};
use crate::profile::{OutlineSpec, Point2, ProfileSpec};
use crate::shape::{Axis, ShapeKind, ShapeSpec};

/// The most a part is stretched to reach the outline, as a fraction of that dimension. A larger
/// gap means the layout and the outline disagree, and the model is refused in words instead.
pub const MAX_STRETCH: f64 = 0.12;

/// How far the articulated lorry's trailer (its parts, wheels and payload) is moved forward from
/// the S6-22 spec's layout, metres, so that the whole is the Directive's 16.5 m long and the trailer's
/// rear is 12 m behind the kingpin. G1 does not catch its absence (the outline's trim would hide it),
/// so `the_trailer_is_moved_to_the_directives_length_not_trimmed_to_it` does.
pub const TRAILER_SHIFT: f64 = 2.5;

/// The fraction of a wheel's radius at which the tyre's inner wall meets the rim.
const TYRE_WALL: f64 = 0.68;

/// One published or assumed number a class's drawing rests on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Credit {
    /// What it is ("overall length, width, height").
    pub what: &'static str,
    /// Where it comes from: a data sheet, a paper, a regulation.
    pub source: &'static str,
    /// `read` (the primary page was read), `secondary` (a summary or a retailer's sheet) or
    /// `assumed` (no source read: the number is this task's choice).
    pub status: &'static str,
}

const fn credit(what: &'static str, source: &'static str, status: &'static str) -> Credit {
    Credit { what, source, status }
}

/// Where each class's dimensions come from, in the order of the note's §2 and §3.1. Dimensions
/// are facts and are credited, not copied from a drawing; a number with no source says `assumed`.
#[must_use]
pub fn credits(class: VehicleClass) -> Vec<Credit> {
    match class {
        VehicleClass::Hatchback => vec![
            credit(
                "length, width, height 4.284 x 1.789 x 1.456 m, wheelbase 2.636 m, kerb 1240 kg",
                "VW Golf VIII 1.5 TSI, auto-data.net",
                "secondary",
            ),
            credit(
                "track 1.549 m, front overhang 0.84 m, tyre radius 0.316 m",
                "this task (typical of the class)",
                "assumed",
            ),
            credit(
                "component shares (body-in-white, doors, glass, seats, engine, wheels)",
                "Kelly and Winjobi 2020, Argonne GREET",
                "read",
            ),
        ],
        VehicleClass::Saloon => vec![
            credit(
                "4.88 x 1.84 x 1.445 m, wheelbase 2.825 m, kerb 1501 to 1533 kg",
                "Toyota Camry XV70 2.5, auto-data.net",
                "secondary",
            ),
            credit("track 1.585 m, front overhang 0.95 m, tyre radius 0.33 m", "this task", "assumed"),
            credit("component shares", "Kelly and Winjobi 2020, Argonne GREET", "read"),
        ],
        VehicleClass::Suv => vec![
            credit(
                "4.60 x 1.855 x 1.69 m, wheelbase 2.690 m, kerb 1565 to 1610 kg",
                "Toyota RAV4 2021 2.0 FWD, auto-data.net",
                "secondary",
            ),
            credit("track 1.60 m, front overhang 0.90 m, tyre radius 0.35 m", "this task", "assumed"),
            credit("component shares (SUV column)", "Kelly and Winjobi 2020, Argonne GREET", "read"),
        ],
        VehicleClass::ElectricHatchback => vec![
            credit(
                "4.261 x 1.809 x 1.568 m, wheelbase 2.770 m, kerb 1737 kg",
                "VW ID.3 Pro 62 kWh, auto-data.net (ev-database.org reads 1815 kg)",
                "secondary",
            ),
            credit(
                "pack 400 kg under the floor, motor 90 kg on the rear axle",
                "Tesla Model 3 and Chevrolet Bolt teardowns (Arcus, CleanTechnica 2018)",
                "secondary",
            ),
            credit("track, front overhang, tyre radius", "this task", "assumed"),
        ],
        VehicleClass::Supermini => vec![
            credit("test mass 1078 kg", "NCAC 2010 Toyota Yaris test (the held-out fixture)", "read"),
            credit(
                "outer dimensions 3.89 x 1.695 x 1.50 m, wheelbase 2.54 m",
                "from memory of the model",
                "assumed",
            ),
        ],
        VehicleClass::Van => vec![
            credit(
                "wheelbase 3.30 m, load box 3.083 x 1.784 x 1.886 m, GVW 3500 kg, kerb 2118 kg",
                "Ford Transit L2H2, a retailer's sheet (Vans Direct, Vanaways)",
                "secondary",
            ),
            credit(
                "overall length 5.53 m, width 2.06 m, height 2.50 m, front overhang 0.9 m",
                "from memory of the model",
                "assumed",
            ),
        ],
        VehicleClass::Bus => vec![
            credit(
                "12.11 x 2.55 x 3.30 m, wheelbase 6.00 m, unladen 13,167 kg, packs 609 kg each",
                "Volvo 7900 Electric data sheet",
                "secondary",
            ),
            credit("front overhang 2.8 m, track 2.1 m, tyre radius 0.52 m", "this task", "assumed"),
        ],
        VehicleClass::RigidLorry => vec![
            credit(
                "wheelbase 6.25 m, rear overhang 2.88 m, GVM 18,000 kg, chassis-cab 5577 kg, tank 430 L, 295/80 R22.5",
                "DAF LF 280 18 t 4x2, DAF Australia sheet",
                "read",
            ),
            credit("width 2.55 m", "Directive 96/53/EC", "read"),
            credit(
                "front overhang 1.2 m (length minus wheelbase minus rear overhang), height 3.8 m, box body",
                "this task",
                "assumed",
            ),
        ],
        VehicleClass::ArticulatedLorry => vec![
            credit(
                "length 16.50 m, width 2.55 m, height 4.00 m, kingpin to trailer rear 12 m, 44 t",
                "Directive 96/53/EC",
                "read",
            ),
            credit("13.6 m tri-axle curtainsider, tare about 7000 kg", "dealer listings", "secondary"),
            credit("payload centre 2.03 m high", "UMTRI-83-10/1 and UMTRI-99-19", "read"),
            credit(
                "tractor mass, wheelbase 3.8 m, front overhang 1.0 m, fifth wheel 0.3 m ahead of the drive axle, trailer axle spacing 1.31 m",
                "this task",
                "assumed",
            ),
        ],
        VehicleClass::Motorbike => vec![
            credit(
                "wet mass 183 kg, wheelbase 1.395 m, seat 0.805 m, tank 14 L",
                "Yamaha MT-07, EU 2025 factsheet",
                "read",
            ),
            credit(
                "wheel masses 11.9 and 14.7 kg",
                "Sharp, Evangelou and Limebeer 2004, Suzuki GSX-R1000",
                "read",
            ),
            credit(
                "overall width 0.75 m (bars), height 1.65 m with the rider, wheel radii 0.30 and 0.31 m; length is wheelbase plus the two radii",
                "this task",
                "assumed",
            ),
        ],
        VehicleClass::Bicycle => vec![
            credit(
                "wheelbase 1.02 m, wheel radii 0.30 and 0.35 m, wheel masses 2 and 3 kg, fork and bars 4 kg",
                "Meijaard et al. 2007, Table 1",
                "read",
            ),
            credit(
                "rider segments (de Leva 1996 male fractions)",
                "de Leva 1996, via Duarte's notebook",
                "secondary",
            ),
            credit(
                "bars 0.60 m wide, height 1.75 m with the rider; length is wheelbase plus the two radii",
                "this task",
                "assumed",
            ),
        ],
    }
}

/// The box a vehicle must fit in, metres, vehicle frame: the spec's length, width and height,
/// the front at `front_overhang` ahead of the front axle, the road at `z = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outline {
    /// Lower corner `[x, y, z]`.
    pub lo: [f64; 3],
    /// Upper corner `[x, y, z]`.
    pub hi: [f64; 3],
}

/// How far ahead of the front axle each class's outline reaches, metres: the cars' from their
/// dimensions, the rest this task's choice (credited in [`credits`]).
#[must_use]
pub fn front_overhang(class: VehicleClass) -> f64 {
    if let Some(d) = car_dims(class) {
        return d.front_overhang;
    }
    match class {
        VehicleClass::Van => 0.9,
        VehicleClass::Bus => 2.8,
        VehicleClass::RigidLorry => 1.2,
        VehicleClass::ArticulatedLorry => 1.0,
        VehicleClass::Motorbike => 0.30,
        VehicleClass::Bicycle => 0.35,
        _ => unreachable!("every car class has dimensions"),
    }
}

impl Outline {
    /// The outline of `spec`.
    #[must_use]
    pub fn of(spec: &VehicleSpec) -> Self {
        let fo = front_overhang(spec.class);
        Self { lo: [fo - spec.length, -spec.width / 2.0, 0.0], hi: [fo, spec.width / 2.0, spec.height] }
    }
}

/// One part of a model: an instance of one of the model's shapes.
#[derive(Clone, Debug, PartialEq)]
pub struct LibraryPart {
    /// What it is ("engine", "wheel 2").
    pub name: String,
    /// Which of [`VehicleModel::shapes`] it is.
    pub shape: usize,
    /// The centre of its bounding box, metres, vehicle frame.
    pub at: [f64; 3],
    /// The size the solid was drawn to have, metres (x, y, z): worked out from the numbers that
    /// made it (a cylinder is smaller than the box it is inscribed in), so a test that reads the
    /// solid's own bounds against it is evidence the profile is right.
    pub size: [f64; 3],
    /// Its mass, kilograms: the spec's part's (to 1e-15 relative).
    pub mass: f64,
    /// Sprung or not.
    pub group: Group,
    /// Whether it is a wheel (pinned to the road).
    pub wheel: bool,
}

/// A class drawn from profiles.
#[derive(Clone, Debug, PartialEq)]
pub struct VehicleModel {
    /// The class.
    pub class: VehicleClass,
    /// The spec it was drawn from (its outer dimensions are the outline).
    pub spec: VehicleSpec,
    /// The box it fits.
    pub outline: Outline,
    /// The distinct solids, each centred on its own origin.
    pub shapes: Vec<ShapeKind>,
    /// The parts, each an instance of a shape.
    pub parts: Vec<LibraryPart>,
    /// What was shifted, trimmed or stretched to hold the outline, in words.
    pub adjustments: Vec<String>,
}

/// The solid of a tyre and its rim as one body: a half-section turned about the axle (axis y).
/// The tyre is the wide band between `0.68 r` and `r`, the rim a thinner web inside it.
#[must_use]
pub fn wheel_shape(radius: f64, width: f64) -> ShapeKind {
    let (ri, wr) = (TYRE_WALL * radius, 0.35 * width);
    let (h, hr) = (0.5 * width, wr);
    let pts = [[0.0, -hr], [ri, -hr], [ri, -h], [radius, -h], [radius, h], [ri, h], [ri, hr], [0.0, hr]];
    ShapeKind::Revolve { profile: ProfileSpec::polygon(&pts), axis: Axis::Y, angle: 1.0 }
}

/// A solid cylinder of `radius` and `length` along `axis`.
#[must_use]
pub fn cylinder_shape(axis: Axis, radius: f64, length: f64) -> ShapeKind {
    let l = 0.5 * length;
    let pts = [[0.0, -l], [radius, -l], [radius, l], [0.0, l]];
    ShapeKind::Revolve { profile: ProfileSpec::polygon(&pts), axis, angle: 1.0 }
}

/// A block of `size` (x, y, z) with its vertical edges rounded by `corner`.
fn block_shape(size: [f64; 3], corner: f64) -> ShapeKind {
    let c = corner.min(0.49 * size[0].min(size[1]));
    ShapeKind::Extrude {
        profile: ProfileSpec {
            outline: OutlineSpec::RoundedRect {
                centre: Point2([0.0, 0.0]),
                size: [size[0], size[1]],
                corner: c,
            },
            holes: Vec::new(),
        },
        height: size[2],
        axis: Axis::Z,
    }
}

/// An extrusion along y of a side outline given as `(z, x)` points (the profile's two axes for
/// `Axis::Y`), about the box's centre, of width `size[1]`.
fn side_shape(points_zx: &[[f64; 2]], curved: bool, size: [f64; 3]) -> ShapeKind {
    let pts: Vec<Point2> = points_zx.iter().map(|p| Point2(*p)).collect();
    let outline = if curved {
        OutlineSpec::CatmullRom { points: pts, per_span: 12 }
    } else {
        OutlineSpec::Polygon { points: pts }
    };
    ShapeKind::Extrude { profile: ProfileSpec { outline, holes: Vec::new() }, height: size[1], axis: Axis::Y }
}

/// A car's lower body seen from the side: a closed Catmull–Rom curve through ten points (a low
/// nose, bonnet rising to the scuttle, a level belt line, a tail, a flat floor), scaled so its
/// bounding box is exactly `size` (a Catmull–Rom curve overshoots its points; the curve is
/// affine-invariant, so rescaling the points rescales the curve).
fn lower_body_shape(size: [f64; 3]) -> Result<ShapeKind, String> {
    // (u along the length from the tail, v up), both 0 to 1.
    let uv = [
        [0.00, 0.30],
        [0.03, 0.62],
        [0.12, 0.80],
        [0.32, 0.90],
        [0.56, 1.00],
        [0.80, 1.00],
        [0.96, 0.88],
        [1.00, 0.50],
        [0.90, 0.10],
        [0.50, 0.00],
        [0.10, 0.06],
    ];
    let raw: Vec<[f64; 2]> = uv.iter().map(|p| [(p[1] - 0.5) * size[2], (p[0] - 0.5) * size[0]]).collect();
    let probe = side_shape(&raw, true, size);
    let ShapeKind::Extrude { profile, .. } = &probe else { unreachable!("side_shape extrudes") };
    let (lo, hi) = profile.build("lower body")?.bounds();
    let scale = [size[2] / (hi[0] - lo[0]), size[0] / (hi[1] - lo[1])];
    let mid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
    let fitted: Vec<[f64; 2]> =
        raw.iter().map(|p| [(p[0] - mid[0]) * scale[0], (p[1] - mid[1]) * scale[1]]).collect();
    Ok(side_shape(&fitted, true, size))
}

/// A car's greenhouse (cabin and glass) seen from the side: a trapezoid with a raked windscreen
/// and a shorter rear window, on the belt line.
fn greenhouse_shape(size: [f64; 3]) -> ShapeKind {
    let (z, x) = (0.5 * size[2], 0.5 * size[0]);
    side_shape(&[[-z, -x], [-z, x], [z, 0.25 * size[0]], [z, -0.40 * size[0]]], false, size)
}

/// Which solid a part is, from its name and the box it is given (the names are those of
/// [`classes`]), and the **size of that solid** (a cylinder is inscribed in its box, so its size
/// is smaller than the box on one transverse axis).
fn shape_for(name: &str, size: [f64; 3], car: bool) -> Result<(ShapeKind, [f64; 3]), String> {
    let has = |s: &str| name.contains(s);
    let round = 0.25 * size[0].min(size[1]);
    let about_y = |size: [f64; 3]| {
        let r = 0.5 * size[0].min(size[2]);
        (cylinder_shape(Axis::Y, r, size[1]), [2.0 * r, size[1], 2.0 * r])
    };
    if car && has("floor and lower body") {
        return Ok((lower_body_shape(size)?, size));
    }
    if car && (has("roof and pillars") || name == "glass") {
        return Ok((greenhouse_shape(size), size));
    }
    if name == "handlebar" || (has("axle") && size[0] <= size[1]) || (has("suspension") && car) {
        return Ok(about_y(size));
    }
    if (has("driveshaft") || has("exhaust")) && size[0] > size[1] {
        let r = 0.5 * size[1].min(size[2]);
        return Ok((cylinder_shape(Axis::X, r, size[0]), [size[0], 2.0 * r, 2.0 * r]));
    }
    Ok((block_shape(size, round), size))
}

/// [`shape_for`] for the tests (a renamed part is a block).
#[cfg(test)]
pub(crate) fn shape_of_name_for_test(name: &str, size: [f64; 3], car: bool) -> ShapeKind {
    shape_for(name, size, car).expect("a block").0
}

/// Moves `[lo, hi]` into `[olo, ohi]`: shifted when it fits, trimmed to it when it is longer.
/// Returns what was done, if anything.
fn shift_into(lo: &mut f64, hi: &mut f64, olo: f64, ohi: f64) -> Option<&'static str> {
    const EPS: f64 = 1e-9;
    if *hi - *lo > ohi - olo + EPS {
        (*lo, *hi) = (olo, ohi);
        Some("trimmed")
    } else if *lo < olo - EPS {
        *hi += olo - *lo;
        *lo = olo;
        Some("shifted")
    } else if *hi > ohi + EPS {
        *lo -= *hi - ohi;
        *hi = ohi;
        Some("shifted")
    } else {
        None
    }
}

/// A box part's `(lo, hi)` bounds.
type Bounds = ([f64; 3], [f64; 3]);

fn is_wheel(p: &Part) -> bool {
    matches!(p.shape, PartShape::Wheel { .. })
}

/// The parts of `spec` as the library draws them: the articulated lorry's trailer brought inside
/// the Directive's length, the two-wheelers' handlebars made a part of their own.
#[must_use]
pub fn layout_parts(spec: &VehicleSpec) -> Vec<Part> {
    layout_parts_shifted(spec, TRAILER_SHIFT)
}

/// [`layout_parts`] with the trailer moved `trailer_shift` metres (the tests' control).
#[must_use]
pub fn layout_parts_shifted(spec: &VehicleSpec, trailer_shift: f64) -> Vec<Part> {
    let mut parts = spec.parts.clone();
    match spec.class {
        VehicleClass::ArticulatedLorry => {
            // The spec's trailer starts 0.9 m behind the kingpin (19.2 m in all); the library's
            // starts 1.6 m ahead of it, as a 13.6 m semi-trailer does, so kingpin to rear is 12 m.
            for p in &mut parts {
                if p.name.starts_with("trailer") || p.name == "payload" {
                    *p = p.moved([trailer_shift, 0.0, 0.0]);
                }
            }
        }
        VehicleClass::Motorbike | VehicleClass::Bicycle => {
            // The bars take a little of the frame's (or the fork's) mass and span the width.
            let (from, bar_kg, x, z) = if spec.class == VehicleClass::Motorbike {
                ("frame, swingarm, forks, bars", 1.5, -0.10, 1.00)
            } else {
                ("fork and handlebar", 0.5, -0.12, 1.00)
            };
            if let Some(f) = parts.iter_mut().find(|p| p.name == from) {
                f.mass -= bar_kg;
            }
            parts.push(Part::cuboid(
                "handlebar",
                bar_kg,
                [x, 0.0, z],
                [0.05, spec.width, 0.05],
                Group::Sprung,
            ));
        }
        _ => {}
    }
    parts
}

/// Draws `class` from profiles inside its outline.
///
/// # Errors
/// A [`LayoutError`] when a wheel is not inside the outline and tangent to the road, or a part
/// would have to be stretched by more than [`MAX_STRETCH`] of a dimension to reach it.
pub fn try_model(class: VehicleClass) -> Result<VehicleModel, LayoutError> {
    draw(&classes::spec(class))
}

/// [`try_model`] for any spec (the tests' broken ones).
///
/// # Errors
/// As [`try_model`].
pub fn draw(spec: &VehicleSpec) -> Result<VehicleModel, LayoutError> {
    draw_with(spec, TRAILER_SHIFT)
}

/// [`draw`] with the trailer moved `trailer_shift` metres (the tests' control).
///
/// # Errors
/// As [`draw`].
pub fn draw_with(spec: &VehicleSpec, trailer_shift: f64) -> Result<VehicleModel, LayoutError> {
    let class = spec.class;
    super::try_mass_properties(&spec.parts)?;
    for (name, v) in [
        ("length", spec.length),
        ("width", spec.width),
        ("height", spec.height),
        ("wheelbase", spec.wheelbase),
    ] {
        if !(v.is_finite() && v > 0.0) {
            return Err(LayoutError(format!("the spec's {name} is {v} m: it must be a positive number")));
        }
    }
    if !(spec.track.is_finite() && spec.track >= 0.0) {
        return Err(LayoutError(format!(
            "the spec's track is {} m: it must be a number, 0 or more",
            spec.track
        )));
    }
    if spec.parts.iter().all(is_wheel) {
        return Err(LayoutError("a vehicle of wheels alone has no body to draw".to_string()));
    }
    let outline = Outline::of(spec);
    let layout = layout_parts_shifted(spec, trailer_shift);
    let mut adjustments = Vec::new();
    let mut boxes: Vec<Bounds> = Vec::new();
    for p in &layout {
        let (mut lo, mut hi) = p.bounds();
        if is_wheel(p) {
            for a in 0..3 {
                if lo[a] < outline.lo[a] - 1e-9 || hi[a] > outline.hi[a] + 1e-9 {
                    return Err(LayoutError(format!(
                        "wheel `{}` reaches {:.3} to {:.3} m on axis {a}, outside the outline {:.3} to {:.3} m",
                        p.name, lo[a], hi[a], outline.lo[a], outline.hi[a]
                    )));
                }
            }
            if lo[2].abs() > 1e-9 {
                return Err(LayoutError(format!(
                    "wheel `{}` is not tangent to the road: its lowest point is {} m",
                    p.name, lo[2]
                )));
            }
        } else {
            for (a, axis) in ["x", "y", "z"].into_iter().enumerate() {
                if let Some(what) = shift_into(&mut lo[a], &mut hi[a], outline.lo[a], outline.hi[a]) {
                    adjustments.push(format!("{}: {what} into the outline along {axis}", p.name));
                }
            }
        }
        boxes.push((lo, hi));
    }
    // Stretch the part reaching furthest on each side of each axis to the outline.
    for a in 0..3 {
        for upper in [false, true] {
            let target = if upper { outline.hi[a] } else { outline.lo[a] };
            let reach = |b: &Bounds| if upper { b.1[a] } else { b.0[a] };
            let beyond = |v: f64| if upper { v } else { -v };
            let best = boxes.iter().map(reach).fold(f64::NEG_INFINITY, |m, v| m.max(beyond(v)));
            if (beyond(target) - best).abs() <= 1e-9 || (a == 2 && !upper) {
                continue;
            }
            let pick = (0..layout.len())
                .filter(|&i| !is_wheel(&layout[i]))
                .max_by(|&i, &j| beyond(reach(&boxes[i])).total_cmp(&beyond(reach(&boxes[j]))))
                .ok_or_else(|| {
                    LayoutError("a vehicle with nothing but wheels has no body to draw".to_string())
                })?;
            let gap = beyond(target) - beyond(reach(&boxes[pick]));
            let span = outline.hi[a] - outline.lo[a];
            if gap > MAX_STRETCH * span {
                return Err(LayoutError(format!(
                    "{class:?}: nothing reaches the {} of the outline on axis {a}: the nearest part `{}` is {gap:.3} m short \
                     (limit {:.3} m)",
                    if upper { "upper side" } else { "lower side" },
                    layout[pick].name,
                    MAX_STRETCH * span
                )));
            }
            if gap > 1e-9 {
                adjustments.push(format!(
                    "{}: stretched {gap:.3} m to the outline along axis {a}",
                    layout[pick].name
                ));
                if upper {
                    boxes[pick].1[a] = target;
                } else {
                    boxes[pick].0[a] = target;
                }
            }
        }
    }
    let mut shapes: Vec<ShapeKind> = Vec::new();
    let mut parts = Vec::new();
    for (p, (lo, hi)) in layout.iter().zip(&boxes) {
        let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let at = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
        let (kind, solid_size) = match p.shape {
            PartShape::Wheel { radius, width, .. } => {
                (wheel_shape(radius, width), [2.0 * radius, width, 2.0 * radius])
            }
            PartShape::Cuboid { .. } => shape_for(&p.name, size, class.is_car())
                .map_err(|e| LayoutError(format!("part `{}`: {e}", p.name)))?,
        };
        let shape = shapes.iter().position(|s| *s == kind).unwrap_or_else(|| {
            shapes.push(kind);
            shapes.len() - 1
        });
        parts.push(LibraryPart {
            name: p.name.clone(),
            shape,
            at,
            size: solid_size,
            mass: p.mass,
            group: p.group,
            wheel: is_wheel(p),
        });
    }
    Ok(VehicleModel { class, spec: spec.clone(), outline, shapes, parts, adjustments })
}

/// [`try_model`] for the table's own classes, which a test holds to the outline.
///
/// # Panics
/// When a class of the table cannot be drawn (a test fails first).
#[must_use]
pub fn model(class: VehicleClass) -> VehicleModel {
    try_model(class).unwrap_or_else(|e| panic!("the library cannot draw {class:?}: {e}"))
}

/// All 11 classes, in the table's order.
#[must_use]
pub fn all() -> Vec<VehicleModel> {
    VehicleClass::ALL.iter().map(|&c| model(c)).collect()
}

/// Axis-aligned bounds of one solid, metres, about its own origin.
fn solid_bounds(kind: &ShapeKind) -> Result<([f64; 3], [f64; 3]), String> {
    let b = kind.solid()?.bounds();
    Ok(([b.lo.x, b.lo.y, b.lo.z], [b.hi.x, b.hi.y, b.hi.z]))
}

impl VehicleModel {
    /// Total mass of the parts, kilograms.
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.parts.iter().map(|p| p.mass).sum()
    }

    /// The part's solid bounds in the vehicle frame, from the solid itself (not from the numbers
    /// it was drawn with).
    ///
    /// # Errors
    /// When the shape cannot be made.
    pub fn part_bounds(&self, part: &LibraryPart) -> Result<Bounds, String> {
        let (lo, hi) = solid_bounds(&self.shapes[part.shape])?;
        Ok((std::array::from_fn(|a| lo[a] + part.at[a]), std::array::from_fn(|a| hi[a] + part.at[a])))
    }

    /// The box holding every part's solid, from the solids themselves.
    ///
    /// # Errors
    /// When a shape cannot be made.
    pub fn bounds(&self) -> Result<Bounds, String> {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &self.parts {
            let (l, h) = self.part_bounds(p)?;
            for a in 0..3 {
                lo[a] = lo[a].min(l[a]);
                hi[a] = hi[a].max(h[a]);
            }
        }
        Ok((lo, hi))
    }

    /// How many parts instance each shape.
    #[must_use]
    pub fn instance_counts(&self) -> Vec<usize> {
        let mut n = vec![0; self.shapes.len()];
        for p in &self.parts {
            n[p.shape] += 1;
        }
        n
    }

    /// The part as a scene shape at voxel `pitch` metres (its own tree when the scene voxelises
    /// it), checked.
    ///
    /// # Errors
    /// The first field that fails, by its path.
    pub fn shape_spec(&self, part: &LibraryPart, pitch: f64) -> Result<ShapeSpec, String> {
        let spec = ShapeSpec {
            kind: self.shapes[part.shape].clone(),
            pitch,
            supersample: 2,
            material: None,
            parts: Vec::new(),
            representation: crate::shape::Representation::Sampled,
        };
        spec.kind.validate(&format!("vehicle.{}", part.name))?;
        Ok(spec)
    }

    /// The model's root moments (**not** wasm-bit-identical: the wheels and shafts are `Revolve`
    /// solids, whose voxelising uses the platform's sin and cos) from one voxel tree per part at `pitch` metres, in the vehicle
    /// frame: each solid voxelised about its own origin and moved to its place, then combined.
    ///
    /// # Errors
    /// When a shape cannot be made or voxelised.
    pub fn moments(&self, pitch: f64, supersample: u8) -> Result<Moments, String> {
        let mut all = Vec::with_capacity(self.parts.len());
        let mut cache: Vec<Option<Box<dyn Shape>>> = (0..self.shapes.len()).map(|_| None).collect();
        for p in &self.parts {
            if cache[p.shape].is_none() {
                cache[p.shape] = Some(self.shapes[p.shape].solid()?);
            }
            let shape = cache[p.shape].as_ref().expect("just made");
            let grid = Grid::around(shape.bounds(), pitch, supersample).map_err(|e| e.to_string())?;
            let mut m = voxelise(shape.as_ref(), &grid, p.mass, 0).map_err(|e| e.to_string())?.body();
            m.centre = m.centre + Vec3::new(p.at[0], p.at[1], p.at[2]);
            all.push(m);
        }
        Ok(Moments::combine(&all))
    }
}
