//! TASK-S6-22's tests: the mass-property checker, V1 (the classes against their specs and the
//! held-out Yaris, with control arms) and V2 (the voxelised body's root moments).
//!
//! Pass criteria, written before the numbers were measured (`docs/research/vehicles.md` §7):
//! * mass: the parts sum to the spec's to 1e-12 relative;
//! * cars: front fraction within 1 % (absolute), centre height within 2 cm, pitch and yaw within
//!   4 % and roll within 10 % of the published or regressed target;
//! * the held-out Yaris against its **measured** values: centre within 2 cm, mass 3 %, pitch and
//!   yaw 5 %, roll 12 %;
//! * V2: the body's root moments from the voxelised parts against the exact ones, at 5 cm on the
//!   hatchback: mass to 1e-12 relative, centre within 1 % of the vehicle's length, pitch, yaw and
//!   roll within 1 %.
//!
//! A control arm is a broken layout that the same check must refuse; its *margin* is its error
//! over the tolerance, and each test asserts the margin it was measured to have (never less).

use super::classes::*;
use super::fit::*;
use super::fixtures::{self, SILVERADO_COLUMNS};
use super::nhtsa::{self, Axis};
use super::*;
use cav_core::voxel::{Grid, Moments, voxelise};

const CARS: [VehicleClass; 5] = [
    VehicleClass::Hatchback,
    VehicleClass::Saloon,
    VehicleClass::Suv,
    VehicleClass::ElectricHatchback,
    VehicleClass::Supermini,
];

/// V1's tolerances for a car against its targets.
struct Tol {
    front: f64,
    height: f64,
    pitch: f64,
    yaw: f64,
    roll: f64,
}
const CAR_TOL: Tol = Tol { front: 0.01, height: 0.02, pitch: 0.04, yaw: 0.04, roll: 0.10 };
const YARIS_TOL: Tol = Tol { front: 0.0, height: 0.02, pitch: 0.05, yaw: 0.05, roll: 0.12 };

/// Each quantity's miss over its tolerance for `parts` against `t`: above 1 is a failure.
fn margins(spec: &VehicleSpec, parts: &[Part], tol: &Tol) -> [(&'static str, f64); 5] {
    let t = spec.targets.expect("a car has targets");
    let p = mass_properties(parts);
    [
        ("front fraction", (p.front_fraction(spec.wheelbase) - t.front_fraction).abs() / tol.front),
        ("centre height", (p.height() - t.cg_height).abs() / tol.height),
        ("pitch", (p.pitch() / t.pitch - 1.0).abs() / tol.pitch),
        ("yaw", (p.yaw() / t.yaw - 1.0).abs() / tol.yaw),
        ("roll", (p.roll() / t.roll - 1.0).abs() / tol.roll),
    ]
}

fn fires(m: &[(&'static str, f64); 5], name: &str) -> f64 {
    m.iter().find(|(n, _)| *n == name).map(|(_, v)| *v).unwrap()
}

fn by_name(parts: &[Part], names: &[&str], dx: f64) -> Vec<Part> {
    parts
        .iter()
        .map(|p| if names.contains(&p.name.as_str()) { p.moved([dx, 0.0, 0.0]) } else { p.clone() })
        .collect()
}

/// A uniform cuboid of the car's outer size and the layout's mass, centred on the body's mid-point
/// and on half the height: the "one box" control.
fn uniform_box(spec: &VehicleSpec) -> Vec<Part> {
    let d = car_dims(spec.class).unwrap();
    let centre = [d.front_overhang - d.length / 2.0, 0.0, d.height / 2.0];
    vec![Part::cuboid("box", spec.mass, centre, [d.length, d.width, d.height], Group::Sprung)]
}

// ---- the checker --------------------------------------------------------------------------

#[test]
fn mass_properties_of_split_boxes_are_the_whole_boxs() {
    // A 2 x 1 x 1 m box of 12 kg cut in two halves at x = 0, each half displaced from the centre.
    let half = |x: f64| Part::cuboid("half", 6.0, [x, 0.0, 0.0], [1.0, 1.0, 1.0], Group::Sprung);
    let split = mass_properties(&[half(-0.5), half(0.5)]);
    let whole = mass_properties(&[Part::cuboid("whole", 12.0, [0.0; 3], [2.0, 1.0, 1.0], Group::Sprung)]);
    for a in 0..3 {
        assert!(
            (split.inertia[a][a] - whole.inertia[a][a]).abs() < 1e-12,
            "axis {a}: {} against {}",
            split.inertia[a][a],
            whole.inertia[a][a]
        );
    }
    // Closed form: m (b² + c²) / 12 about x, m (a² + c²) / 12 about y and z.
    assert!((whole.roll() - 12.0 * 2.0 / 12.0).abs() < 1e-12);
    assert!((whole.pitch() - 12.0 * 5.0 / 12.0).abs() < 1e-12);
    // Control: the sum of own tensors alone (no parallel-axis rule) is what a broken checker gives.
    let own: f64 = [half(-0.5), half(0.5)].iter().map(|p| p.own_inertia()[1]).sum();
    assert!(
        (own / whole.pitch() - 1.0).abs() > 0.5,
        "the control must miss by more than half: {own} against {}",
        whole.pitch()
    );
}

#[test]
fn a_wheels_tensor_is_the_integral_over_the_disc() {
    // Midpoint quadrature over r, angle and width of a uniform solid wheel, 4 kg, r 0.3, w 0.2.
    let w = Part::wheel("w", 4.0, [0.0; 3], 0.3, 0.2);
    let (nr, na, ny) = (400, 360, 64);
    let (mut ixx, mut iyy, mut izz, mut mass) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..nr {
        let r = 0.3 * (f64::from(i) + 0.5) / f64::from(nr);
        let dm = r; // area element r dr dθ, uniform density
        for j in 0..na {
            let a = (f64::from(j) + 0.5) / f64::from(na) * std::f64::consts::TAU;
            for k in 0..ny {
                let y = (f64::from(k) + 0.5) / f64::from(ny) * 0.2 - 0.1;
                let (x, z) = (r * a.cos(), r * a.sin());
                mass += dm;
                ixx += dm * (y * y + z * z);
                iyy += dm * (x * x + z * z);
                izz += dm * (x * x + y * y);
            }
        }
    }
    let k = 4.0 / mass;
    let own = w.own_inertia();
    for (got, want, what) in [(own[0], ixx * k, "Ixx"), (own[1], iyy * k, "Iyy"), (own[2], izz * k, "Izz")] {
        assert!((got / want - 1.0).abs() < 1e-4, "{what}: {got} against quadrature {want}");
    }
    // Control: treating the wheel as a cuboid of its bounding box misses its spin inertia by a quarter.
    let boxed = Part::cuboid("b", 4.0, [0.0; 3], [0.6, 0.2, 0.6], Group::Unsprung).own_inertia()[1];
    assert!((boxed / own[1] - 1.0).abs() > 0.25);
}

#[test]
fn nhtsa_regressions_and_class_means_are_the_notes() {
    for (axis, want) in [(Axis::Pitch, 0.2237), (Axis::Yaw, 0.2370), (Axis::Roll, 0.1643)] {
        let c = nhtsa::coefficient(axis);
        assert!((c - want).abs() < 5e-5, "{axis:?}: {c} against the note's {want}");
    }
    for (g, front, h, n) in [
        (nhtsa::Group::Compact, 0.611, 0.375, 6),
        (nhtsa::Group::Car, 0.616, 0.375, 7),
        (nhtsa::Group::Suv, 0.545, 0.395, 7),
    ] {
        let t = nhtsa::class_targets(g);
        assert_eq!(t.n, n);
        assert!((t.front_fraction - front).abs() < 6e-4, "{g:?} front {}", t.front_fraction);
        assert!((t.h_over_roof - h).abs() < 6e-4, "{g:?} h/roof {}", t.h_over_roof);
    }
}

// ---- V1 -----------------------------------------------------------------------------------

#[test]
fn the_table_has_eleven_classes_whose_parts_sum_to_their_mass() {
    let table = classes::table();
    assert_eq!(table.len(), 11);
    for s in &table {
        let sum: f64 = s.parts.iter().map(|p| p.mass).sum();
        assert!((sum / s.mass - 1.0).abs() <= 1e-12, "{}: parts sum to {sum}, spec {}", s.name, s.mass);
        assert!(
            s.parts.len() >= 10 && s.parts.iter().all(|p| p.mass > 0.0 && p.mass.is_finite()),
            "{}",
            s.name
        );
        assert_eq!(s.targets.is_some(), s.class.is_car());
    }
    // Control: one part dropped breaks the mass by far more than 1e-12 (the lightest part, a
    // bicycle's fork, is 4 kg of 90).
    for s in &table {
        let lightest = s.parts.iter().map(|p| p.mass).fold(f64::INFINITY, f64::min);
        let broken: f64 = s.parts.iter().map(|p| p.mass).sum::<f64>() - lightest;
        assert!((broken / s.mass - 1.0).abs() > 1e-6, "{}: one part dropped is {broken}", s.name);
    }
}

#[test]
fn vehicle_classes_match_their_specs() {
    for class in CARS {
        let spec = classes::spec(class);
        for (what, m) in margins(&spec, &spec.parts, &CAR_TOL) {
            assert!(m <= 1.0, "{}: {what} misses by x{m:.2} of its tolerance", spec.name);
        }
    }
}

/// The held-out Yaris: the layout is fitted to the compact-class targets and every measured
/// number below is held out.
fn yaris_misses() -> [(&'static str, f64, f64); 6] {
    let spec = classes::spec(VehicleClass::Supermini);
    let m = fixtures::YARIS;
    let p = spec.properties();
    let x_measured = -(1.0 - m.front_fraction.unwrap()) * spec.wheelbase;
    let tol = YARIS_TOL;
    [
        ("mass", (spec.mass / m.mass - 1.0).abs(), 0.03),
        ("centre height", (p.height() - m.cg_height).abs(), tol.height),
        ("centre position (x)", (p.centre[0] - x_measured).abs(), 0.02),
        ("pitch", (p.pitch() / m.pitch - 1.0).abs(), tol.pitch),
        ("yaw", (p.yaw() / m.yaw - 1.0).abs(), tol.yaw),
        ("roll", (p.roll() / m.roll - 1.0).abs(), tol.roll),
    ]
}

#[test]
fn the_held_out_yaris_passes_all_but_its_centre_position() {
    // V1 IS NOT FULLY MET: the centre's position is a KNOWN MISS (an owner call, PROGRESS.md): the layout is fitted to the compact-class mean front
    // fraction (0.611), the Yaris measured 0.597, and 0.014 of a 2.54 m wheelbase is 3.6 cm against
    // a 2 cm tolerance. The miss is the target's, not the layout's (the next test pins that); the
    // tolerance is not moved. Everything else must pass.
    for (what, miss, tol) in yaris_misses() {
        println!("Yaris {what}: miss {miss:.4} against {tol}");
        if what == "centre position (x)" {
            continue;
        }
        assert!(miss <= tol, "Yaris {what}: miss {miss:.4} against tolerance {tol}");
    }
}

#[test]
fn the_yaris_centre_position_miss_is_the_class_targets_and_not_the_layouts() {
    let spec = classes::spec(VehicleClass::Supermini);
    let class_mean = nhtsa::class_targets(nhtsa::Group::Compact).front_fraction;
    // The layout's front fraction is the class mean it was fitted to ...
    assert!((spec.properties().front_fraction(spec.wheelbase) - class_mean).abs() < 1e-5);
    // ... so the miss against the measured car is exactly (class mean − measured) × wheelbase.
    let want = (class_mean - fixtures::YARIS.front_fraction.unwrap()) * spec.wheelbase;
    let (_, miss, tol) = yaris_misses().into_iter().find(|(n, _, _)| *n == "centre position (x)").unwrap();
    assert!((miss - want).abs() < 1e-4, "miss {miss} against the target-implied {want}");
    assert!(
        miss > tol,
        "it now passes: promote it into the held-out test above (miss {miss}, tolerance {tol})"
    );
    // And the six compact rows scatter by more than the tolerance: the 2 cm cannot be met by a
    // class-mean target (the standard deviation of their front fractions, in metres of wheelbase).
    let rows: Vec<f64> = nhtsa::BASE
        .iter()
        .filter(|r| r.class == nhtsa::RowClass::Compact)
        .map(|r| 1.0 - r.a / r.wheelbase)
        .collect();
    let mean = rows.iter().sum::<f64>() / rows.len() as f64;
    let sd = (rows.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (rows.len() as f64 - 1.0)).sqrt();
    assert!(
        sd * spec.wheelbase > tol,
        "the class scatter {:.3} m is under the tolerance: a class mean could meet it",
        sd * spec.wheelbase
    );
}

#[test]
fn the_silverado_numbers_are_consistent_but_not_yet_a_layout_target() {
    let s = fixtures::SILVERADO;
    let c = SILVERADO_COLUMNS;
    // Unverified (a search summary), so nothing may be held to it beyond its own consistency; the
    // Yaris was read on its page.
    assert!(!s.verified && fixtures::YARIS.verified);
    // The two columns agree to 3 % on every number (they are the truck and its model).
    for (a, b) in [c.pitch, c.yaw, c.roll, c.cg_height] {
        assert!((a / b - 1.0).abs() < 0.03, "columns {a} and {b}");
    }
    // A rigid body's inertia obeys the triangle inequalities (each is the sum of two spreads).
    let triangle =
        |pitch: f64, yaw: f64, roll: f64| roll + pitch >= yaw && roll + yaw >= pitch && pitch + yaw >= roll;
    assert!(triangle(s.pitch, s.yaw, s.roll));
    // Control: a yaw inertia above pitch plus roll is no body's, and the check refuses it.
    assert!(!triangle(s.pitch, s.pitch + s.roll + 1.0, s.roll));
    // Radii of gyration against the pickup's wheelbase would need the wheelbase, not read: pinned
    // here so the fixture is not mistaken for a target.
    assert!(s.front_fraction.is_none(), "a front fraction now exists: lay the Silverado out and hold it");
}

#[test]
fn control_the_engine_moved_forward_breaks_the_front_fraction() {
    // Moved 0.5 m, the engine changes the front fraction by 1.34 to 1.44 % in the petrol cars:
    // margin ×1.3 to ×1.4 of the 1 % tolerance (it fires, narrowly); engine and gearbox together
    // 2.4 to 2.5 %; the electric car's motor alone does NOT fire (0.94 %), its pack does (4.2 %).
    for class in CARS {
        let spec = classes::spec(class);
        let ev = spec.parts.iter().any(|p| p.name == "battery pack");
        let (alone, together): (&[&str], &[&str]) = if ev {
            (&["motor and inverter"], &["battery pack"])
        } else {
            (&["engine"], &["engine", "gearbox"])
        };
        let m_alone = margins(&spec, &by_name(&spec.parts, alone, 0.5), &CAR_TOL);
        let m_both = margins(&spec, &by_name(&spec.parts, together, 0.5), &CAR_TOL);
        let (a, b) = (fires(&m_alone, "front fraction"), fires(&m_both, "front fraction"));
        println!("{}: {:?} 0.5 m: x{a:.2};  {:?}: x{b:.2}", spec.name, alone, together);
        if ev {
            assert!(a < 1.0, "the motor alone is expected NOT to fire (x{a:.2}): the check's blind spot");
            assert!(b > 4.0, "the pack moved 0.5 m must fire at ×4: x{b:.2}");
        } else {
            assert!(a > 1.25, "{}: the engine moved 0.5 m must fire, x{a:.2}", spec.name);
            assert!(b > 2.3, "{}: engine and gearbox must fire at ×2.3: x{b:.2}", spec.name);
        }
    }
}

#[test]
fn control_one_uniform_box_misses_the_height_and_the_roll() {
    // A uniform box of the same size and mass misses the centre height by 17 to 26 cm (×9 to ×13 of
    // 2 cm) in every class; roll by 10.5 % (saloon, ×1.05, barely) to 25 %; pitch by 10 to 24 % for
    // the hatchback, saloon and SUV, but only +0.1 % (electric) and +0.4 % (Yaris): the box control
    // names the height and the roll, never the pitch.
    for class in CARS {
        let spec = classes::spec(class);
        let m = margins(&spec, &uniform_box(&spec), &CAR_TOL);
        let (h, r, p) = (fires(&m, "centre height"), fires(&m, "roll"), fires(&m, "pitch"));
        println!("{}: box height x{h:.1}, roll x{r:.2}, pitch x{p:.2}", spec.name);
        assert!(h > 8.0, "{}: height margin x{h:.1}", spec.name);
        assert!(r > 1.0, "{}: roll margin x{r:.2}", spec.name);
        if matches!(class, VehicleClass::ElectricHatchback | VehicleClass::Supermini) {
            assert!(p < 1.0, "{}: the box is expected to pass the pitch, x{p:.2}", spec.name);
        }
    }
    // Held-out Yaris: the box's roll is +18.6 % against the measured 388 (tolerance 12 %: ×1.55).
    let spec = classes::spec(VehicleClass::Supermini);
    let box_roll = mass_properties(&uniform_box(&spec)).roll();
    assert!((box_roll / fixtures::YARIS.roll - 1.0).abs() / YARIS_TOL.roll > 1.4);
}

// ---- the fit ------------------------------------------------------------------------------

#[test]
fn refit_reproduces_the_baked_knobs() {
    for class in CARS {
        let d = car_dims(class).unwrap();
        let (fresh, baked) = (fit_car(d), baked(class).expect("a car"));
        assert!(
            (fresh.sill - baked.sill).abs() < 1e-9,
            "{class:?}: sill {} against {}",
            fresh.sill,
            baked.sill
        );
        for (a, b, what) in
            [(fresh.dx, baked.dx, "dx"), (fresh.zs, baked.zs, "zs"), (fresh.ls, baked.ls, "ls")]
        {
            assert!((a - b).abs() < 2e-6, "{class:?} {what}: refit {a}, baked {b}");
        }
        // The exact three: front fraction, height and pitch land on their targets.
        let (_, residual) = fit_shell(d, fresh.sill);
        assert!(residual < 1e-9, "{class:?}: residual {residual}");
        // The sill is the argmin: either neighbour on the grid scores no better.
        let score = |sill: f64| {
            let (k, _) = fit_shell(d, sill);
            let (yaw, roll) = yaw_roll_misses(d, &k);
            (yaw.abs() / YAW_TOLERANCE).max(roll.abs() / ROLL_TOLERANCE)
        };
        let here = score(fresh.sill);
        for other in [fresh.sill - 0.05, fresh.sill + 0.05] {
            if (0.0..=0.6).contains(&other) {
                assert!(
                    score(other) >= here - 1e-9,
                    "{class:?}: sill {other} scores {} against {here}",
                    score(other)
                );
            }
        }
    }
}

#[test]
fn without_the_sill_knob_the_roll_fails_as_the_note_measured() {
    // The note's three-knob fit: roll misses by 18.3 % (hatchback), 19.4 % (saloon), 15.4 % (EV)
    // against the 10 % tolerance. The fourth knob is what brings them in.
    for (class, miss) in [
        (VehicleClass::Hatchback, 0.183),
        (VehicleClass::Saloon, 0.194),
        (VehicleClass::ElectricHatchback, 0.154),
    ] {
        let d = car_dims(class).unwrap();
        let (k, _) = fit_shell(d, 0.0);
        let (_, roll) = yaw_roll_misses(d, &k);
        assert!((roll.abs() - miss).abs() < 0.005, "{class:?}: roll miss {roll} against the note's {miss}");
        assert!(roll.abs() > ROLL_TOLERANCE, "{class:?}: the control must fail the 10 % tolerance");
    }
}

// ---- V2 -----------------------------------------------------------------------------------

/// The body's root moments from one voxel tree per part at `pitch` metres: each part voxelised,
/// then combined.
fn voxel_body(parts: &[Part], pitch: f64, supersample: u8) -> Moments {
    let moments: Vec<Moments> = parts
        .iter()
        .map(|p| {
            let shape = p.voxel_shape();
            let grid = Grid::around(shape.bounds(), pitch, supersample).expect("grid");
            voxelise(shape.as_ref(), &grid, p.mass, 0).expect("voxelise").body()
        })
        .collect();
    Moments::combine(&moments)
}

/// Roll, pitch and yaw inertia from second central moments `Σ m (x_a − c_a)(x_b − c_b)`.
fn inertia_of(m: &Moments) -> [f64; 3] {
    let s = m.second;
    [s[1] + s[2], s[0] + s[2], s[0] + s[1]]
}

#[test]
fn voxelised_vehicle_has_the_layouts_moments() {
    let spec = classes::spec(VehicleClass::Hatchback);
    let exact = spec.properties();
    let body = voxel_body(&spec.parts, 0.05, 2);
    let want = [exact.roll(), exact.pitch(), exact.yaw()];
    let got = inertia_of(&body);
    let mass_miss = (body.mass / exact.mass - 1.0).abs();
    let centre_miss = (0..3)
        .map(|a| ([body.centre.x, body.centre.y, body.centre.z][a] - exact.centre[a]).abs())
        .fold(0.0, f64::max);
    let inertia_miss: Vec<f64> = (0..3).map(|a| (got[a] / want[a] - 1.0).abs()).collect();
    println!(
        "V2 hatchback at 5 cm: mass {mass_miss:.1e}, centre {centre_miss:.4} m, inertia {inertia_miss:?}"
    );
    assert!(mass_miss <= 1e-12, "mass {mass_miss}");
    assert!(centre_miss <= 0.01 * spec.length, "centre {centre_miss} m");
    for (a, miss) in inertia_miss.iter().enumerate() {
        assert!(*miss <= 0.01, "inertia {a}: {miss}");
    }
}

#[test]
fn control_a_dropped_part_and_a_coarse_pitch_break_v2() {
    let spec = classes::spec(VehicleClass::Hatchback);
    let exact = spec.properties();
    // One part dropped (the engine, 6.7 % of the mass): the mass breaks 1e-12 by ×10¹⁰ and more.
    let fewer: Vec<Part> = spec.parts.iter().filter(|p| p.name != "engine").cloned().collect();
    let body = voxel_body(&fewer, 0.05, 2);
    assert!((body.mass / exact.mass - 1.0).abs() > 1e-2);
    // The same voxel body against the exact moments of a different layout (the note's three-knob
    // fit, without the sill): V2 must see the roll differ, which it does by the sill's 18 %.
    let d = car_dims(VehicleClass::Hatchback).unwrap();
    let (three, _) = fit_shell(d, 0.0);
    let other = mass_properties(&car_parts(d, &three));
    let full = voxel_body(&spec.parts, 0.05, 2);
    let miss = (inertia_of(&full)[0] / other.roll() - 1.0).abs();
    assert!(miss > 0.10, "V2 would not tell the two layouts apart: roll differs by {miss}");
}

#[test]
fn baked_knobs_exist_for_cars_only() {
    for class in VehicleClass::ALL {
        assert_eq!(baked(class).is_some(), class.is_car(), "{class:?}");
    }
}

#[test]
fn a_corrupt_layout_is_refused_in_words() {
    let good = || Part::cuboid("a", 10.0, [0.0; 3], [1.0, 1.0, 1.0], Group::Sprung);
    assert!(try_mass_properties(&[good()]).is_ok());
    let bad: [(&str, Vec<Part>); 7] = [
        ("no parts", vec![]),
        ("zero mass", vec![Part::cuboid("zero", 0.0, [0.0; 3], [1.0; 3], Group::Sprung)]),
        ("negative mass", vec![good(), Part::cuboid("neg", -3.0, [1.0, 0.0, 0.0], [1.0; 3], Group::Sprung)]),
        ("NaN mass", vec![Part::cuboid("nan", f64::NAN, [0.0; 3], [1.0; 3], Group::Sprung)]),
        (
            "infinite centre",
            vec![Part::cuboid("far", 1.0, [f64::INFINITY, 0.0, 0.0], [1.0; 3], Group::Sprung)],
        ),
        ("zero size", vec![Part::cuboid("flat", 1.0, [0.0; 3], [1.0, 0.0, 1.0], Group::Sprung)]),
        ("zero radius", vec![Part::wheel("w", 1.0, [0.0; 3], 0.0, 0.2)]),
    ];
    for (what, parts) in bad {
        let err = try_mass_properties(&parts).expect_err(what);
        assert!(!err.0.is_empty(), "{what}");
    }
    // The refusal names the part.
    let err = try_mass_properties(&[Part::cuboid("engine", f64::NAN, [0.0; 3], [1.0; 3], Group::Sprung)])
        .unwrap_err();
    assert!(err.0.contains("engine"), "{err}");
}

#[test]
#[should_panic(expected = "mass_properties")]
fn mass_properties_of_nothing_panics_with_a_message() {
    let _ = mass_properties(&[]);
}

/// The measured overshoot of each class's parts beyond its spec's outline, as `extent / spec - 1`
/// (length, width, height). **These bounds were set after measuring** (the cars' by rounding the
/// measured worst case up: length +36 %, height +24 %, to +40 % and +27 %; the others by the
/// largest of their own, +16 % length and −33 % width, with a margin), on the reviewer's finding
/// that the fitted shells leave the outline; they record the surrogate, they do not excuse it.
#[test]
fn fitted_shells_overshoot_the_outline_by_the_measured_amount() {
    for s in classes::table() {
        let e = s.outline_excess();
        if s.class.is_car() {
            assert!(e[0] <= 0.40 && e[2] <= 0.27 && e[1].abs() <= 0.03, "{}: excess {e:?}", s.name);
            // The shell must reach the outline, not sit well inside it.
            assert!(e[0] >= 0.0 && e[2] >= 0.0, "{}: excess {e:?}", s.name);
        } else {
            assert!(
                e[0].abs() <= 0.20 && e[2].abs() <= 0.10 && e[1].abs() <= 0.40,
                "{}: excess {e:?}",
                s.name
            );
        }
    }
    // Control: the checker sees a part pushed 1 m past the front of the van (a 5.5 m vehicle).
    let van = classes::spec(VehicleClass::Van);
    let mut parts = van.parts.clone();
    parts.push(Part::cuboid("stray", 1.0, [3.0, 0.0, 1.0], [0.2, 0.2, 0.2], Group::Sprung));
    let broken = van.with_parts(parts);
    assert!(broken.outline_excess()[0] > van.outline_excess()[0] + 0.15);
}
