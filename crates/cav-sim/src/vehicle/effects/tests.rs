//! TASK-S6-28: E1 of `docs/research/vehicles.md` §7, the vehicle-effects ledger, as a test of the
//! engine.
//!
//! **What is compared.** The note's §5 table is the engine's own read of the note's layouts
//! (`docs/research/vehicles/engine_sizes.out.txt`, which this file **parses**, so there is no
//! transcription to get wrong). Here the same four families of effect are read again, by
//! [`cav_core::forward::Reader`], on the layouts of the spec table ([`crate::vehicle::classes`], the
//! checker's layouts, not the part library's: see the module's header), each part sampled as the note
//! samples it (Gauss points):
//!
//! 1. **Shape against a point mass** (§5 row 1): the layout's reading less the reading of its whole
//!    mass as one point at its centre of mass, the worse of broadside and end-on;
//! 2. **The centre shifted** (row 3): the point mass moved 5 cm and 20 cm along the worst axis;
//! 3. **Roll** (row 6): the sprung parts turned by the note's angle about the note's pivot height,
//!    held, the worse of the two signs (and the pitch row, and the pivot-height sensitivity);
//! 4. **A passenger** (row 8): 75 kg more on the rear seat, and an adult of 68 kg against 75 kg.
//!
//! **Pass criteria, written before E1 was first run** (they are E1's, in the note's §7): at every
//! tabulated range D the test's value is within **10 % of the note's at D = 1 to 10 m and 25 % at
//! D = 20 to 100 m** wherever the note's value is at least 1 µrad, and the **class** of the value
//! (MATTERS at 250 µrad or more, AUDIT from 1 µrad, LOOK below) is the note's at every tabulated D.
//! The bands are the note's measured sampling spread (64 against 8 points per box moves the shape
//! effect by up to 4 % at D ≤ 5 m and 11 % at 20 m, §10 of the output), set before the run; the first
//! draft's "factor 2" had no evidence and is dropped.
//!
//! **Controls** (each is the same comparison on a value the property would give if it were broken, and
//! each must miss): a vehicle as a point mass reads **zero** on every shape row (a 100 % miss, ten
//! times the 10 % band); a shift of 5 cm read as if it were 20 cm, and no shift at all; no roll, the
//! pivot moved by 10 cm (the note's own pivot sensitivity is 18 % to 23 %), and the wheels turned with
//! the body; no passenger, a passenger of twice the mass, and the passenger in the front seat.
//!
//! Every read here is a deterministic double-precision sum on the CPU (no GPU, no threads, no clock):
//! the same bits on any machine that has the same `sin` and `cos`.

use super::*;
use crate::vehicle::attitude::{self, Attitude, Suspension};
use crate::vehicle::loading::{LoadingModel, Occupant};
use crate::vehicle::{Group, Part, VehicleClass, VehicleSpec, classes, mass_properties};
use std::collections::BTreeMap;

const NOISE: f64 = 250e-6;
const AUDIT: f64 = 1e-6;

/// What the effect's size is called: the note's classes, by the written criterion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Look,
    Audit,
    Matters,
}

fn class_of(v: f64) -> Class {
    let v = v.abs();
    if v >= NOISE {
        Class::Matters
    } else if v >= AUDIT {
        Class::Audit
    } else {
        Class::Look
    }
}

/// The band at range `d`: 10 % to 10 m, 25 % beyond.
fn band(d: f64) -> f64 {
    if d <= 10.0 { 0.10 } else { 0.25 }
}

// ---- the note's table, parsed -----------------------------------------------------------------

const NOTE: &str = include_str!("../../../../../docs/research/vehicles/engine_sizes.out.txt");

/// The note's rows of the sections `1`, `3`, `6` and `8`, by section number then by label.
fn note() -> BTreeMap<(u32, String), [f64; 9]> {
    let mut out = BTreeMap::new();
    let mut section = 0;
    for line in NOTE.lines() {
        if let Some(rest) = line.strip_prefix("== ") {
            section = rest.split('.').next().and_then(|n| n.parse().ok()).unwrap_or(0);
            continue;
        }
        // Rows start at the margin; the indented lines are fractions, pivot sensitivities, notes.
        if line.is_empty() || line.starts_with(' ') || line.starts_with("D (m)") {
            continue;
        }
        let body = line.split(" [").next().unwrap_or(line);
        let tokens: Vec<&str> = body.split_whitespace().collect();
        if tokens.len() < 10 {
            continue;
        }
        let tail = &tokens[tokens.len() - 9..];
        let Some(values) = tail.iter().map(|t| t.parse::<f64>().ok()).collect::<Option<Vec<_>>>() else {
            continue;
        };
        let label = tokens[..tokens.len() - 9].join(" ");
        out.insert((section, label), <[f64; 9]>::try_from(values).unwrap());
    }
    out
}

/// One row of the note, by section and the start of its label (the note truncates long names).
fn note_row(section: u32, label: &str) -> [f64; 9] {
    let all = note();
    let hits: Vec<_> = all.iter().filter(|((s, l), _)| *s == section && l.starts_with(label)).collect();
    assert_eq!(hits.len(), 1, "section {section}: `{label}` matches {} rows of the note", hits.len());
    *hits[0].1
}

// ---- what a row is and how it is held -----------------------------------------------------------

/// One miss of a row: where, what the note says and what was read.
#[derive(Debug)]
struct Miss {
    row: String,
    d: f64,
    note: f64,
    got: f64,
    why: &'static str,
}

/// Holds `got` (one value per range of `ranges`) to `note` (one per [`RANGES`]) by the criterion:
/// the band where the note's value reaches 1 µrad, the class everywhere.
fn hold(row: &str, note: &[f64; 9], ranges: &[f64], got: &[f64]) -> Vec<Miss> {
    let mut misses = Vec::new();
    for (&d, &g) in ranges.iter().zip(got) {
        let i = RANGES.iter().position(|&r| r == d).expect("a tabulated range");
        let n = note[i];
        if n.abs() >= AUDIT && (g.abs() - n.abs()).abs() > band(d) * n.abs() {
            misses.push(Miss { row: row.into(), d, note: n, got: g, why: "outside the band" });
        }
        if class_of(g) != class_of(n) {
            misses.push(Miss { row: row.into(), d, note: n, got: g, why: "another class" });
        }
    }
    misses
}

fn show(misses: &[Miss]) -> String {
    misses
        .iter()
        .map(|m| {
            let rel = if m.note != 0.0 { m.got.abs() / m.note.abs() - 1.0 } else { f64::NAN };
            format!(
                "{} at D = {} m: note {:.3e}, read {:.3e} ({:+.1} %): {}",
                m.row,
                m.d,
                m.note,
                m.got,
                rel * 100.0,
                m.why
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn reader() -> Reader {
    Reader::new(Instrument::aion10())
}

fn spec(class: VehicleClass) -> VehicleSpec {
    classes::spec(class)
}

/// The class's name in the note's table (its labels start with these).
fn key(class: VehicleClass) -> &'static str {
    match class {
        VehicleClass::Hatchback => "hatchback (VW Golf VIII 1.5 TSI)",
        VehicleClass::Saloon => "saloon (Toyota Camry XV70 2.5)",
        VehicleClass::Suv => "SUV (Toyota RAV4 2.0 FWD)",
        VehicleClass::ElectricHatchback => "battery-electric hatchback (VW ID.3 Pro 62 kWh)",
        VehicleClass::Van => "van (empty)",
        VehicleClass::Bus => "bus (empty)",
        VehicleClass::RigidLorry => "rigid lorry (laden 18 t)",
        VehicleClass::ArticulatedLorry => "artic lorry (44 t)",
        VehicleClass::Motorbike => "motorbike + rider",
        VehicleClass::Bicycle => "bicycle + rider",
        VehicleClass::Supermini => unreachable!("the note has no supermini"),
    }
}

/// The classes of the note (the supermini is the held-out fixture of the checker, not a note row).
const CLASSES: [VehicleClass; 10] = [
    VehicleClass::Hatchback,
    VehicleClass::Saloon,
    VehicleClass::Suv,
    VehicleClass::ElectricHatchback,
    VehicleClass::Van,
    VehicleClass::Bus,
    VehicleClass::RigidLorry,
    VehicleClass::ArticulatedLorry,
    VehicleClass::Motorbike,
    VehicleClass::Bicycle,
];

// ---- the four families ----------------------------------------------------------------------------

/// What a run reads, and the controls' ways of breaking it. [`Config::REAL`] is the ledger.
#[derive(Clone, Copy, Debug)]
struct Config {
    /// Control: the whole mass as one point at the centre of mass in place of the layout.
    as_point: bool,
    /// The centre shifts are read as this many times what they are (1; the control reads 4 or 0).
    shift_scale: f64,
    /// The roll and pitch angles are read as this many times the note's (1; the control reads 0).
    angle_scale: f64,
    /// Metres added to the pivot height (0; the control moves it by 10 cm).
    pivot_dz: f64,
    /// Control: turn about the other horizontal axis.
    swap_axis: bool,
    /// The passenger's mass as a multiple of the note's (1; the control reads 0 and 2).
    passenger_scale: f64,
}

impl Config {
    const REAL: Self = Self {
        as_point: false,
        shift_scale: 1.0,
        angle_scale: 1.0,
        pivot_dz: 0.0,
        swap_axis: false,
        passenger_scale: 1.0,
    };
}

/// One row of the ledger: its name, the note's values and the test's.
struct Row {
    name: String,
    note: [f64; 9],
    got: [f64; 9],
}

fn each_range(mut f: impl FnMut(f64) -> f64) -> [f64; 9] {
    let mut out = [0.0; 9];
    for (o, &d) in out.iter_mut().zip(&RANGES) {
        *o = f(d);
    }
    out
}

/// The bus the note's roll row carries: sixty passengers of 68 kg in one block (the note's `bus(60)`).
fn bus_with_passengers() -> Vec<Part> {
    let mut parts = spec(VehicleClass::Bus).parts;
    parts.push(Part::cuboid("60 passengers", 60.0 * 68.0, [-3.2, 0.0, 1.7], [10.0, 2.2, 1.0], Group::Sprung));
    parts
}

/// Row 1: the layout against its whole mass as one point, the worse of broadside and end-on.
fn shape(cfg: &Config, parts: &[Part]) -> [f64; 9] {
    let reader = reader();
    let props = mass_properties(parts);
    let points = if cfg.as_point { vec![(props.centre, props.mass)] } else { sample_all(parts) };
    each_range(|d| {
        let point = point_reading(&reader, parts, d, [0.0; 3]);
        [0.0, std::f64::consts::FRAC_PI_2]
            .into_iter()
            .map(|h| (read_with(&reader, &Cloud(place(&points, props.centre, d, h, 0.0))) - point).abs())
            .fold(0.0, f64::max)
    })
}

/// Row 3: the point mass moved `size` metres along the worst axis, against where it was.
fn shifted(cfg: &Config, parts: &[Part], size: f64) -> [f64; 9] {
    let reader = reader();
    each_range(|d| {
        let base = point_reading(&reader, parts, d, [0.0; 3]);
        (0..3)
            .map(|axis| {
                let mut by = [0.0; 3];
                by[axis] = size * cfg.shift_scale;
                (point_reading(&reader, parts, d, by) - base).abs()
            })
            .fold(0.0, f64::max)
    })
}

/// Row 6: the sprung parts turned by `angle` about the horizontal axis through `(x of the centre, 0,
/// pivot_z)`, held, the worse of the two signs, against the level layout.
fn rolled(cfg: &Config, parts: &[Part], axis: Tilt, angle: f64, pivot_z: f64) -> [f64; 9] {
    let reader = reader();
    let props = mass_properties(parts);
    let axis = match (axis, cfg.swap_axis) {
        (a, false) => a,
        (Tilt::Roll, true) => Tilt::Pitch,
        (Tilt::Pitch, true) => Tilt::Roll,
    };
    each_range(|d| {
        let level = layout_reading(&reader, parts, d, 0.0);
        [1.0, -1.0]
            .into_iter()
            .map(|sign| {
                let pivot = [props.centre[0], 0.0, pivot_z + cfg.pivot_dz];
                let turned = tilted_points(parts, axis, sign * angle * cfg.angle_scale, pivot);
                (read_with(&reader, &Cloud(place(&turned, props.centre, d, 0.0, 0.0))) - level).abs()
            })
            .fold(0.0, f64::max)
    })
}

/// Row 8: the hatchback with a `kilograms`-heavier person on the rear seat, against the hatchback as
/// loaded nominally. **Each layout is put on its own centre of mass**, which is how the note's `cloud`
/// puts them (the note's passenger rows include the recentring; [`passenger_fixed`] is the
/// physical frame).
fn passenger(cfg: &Config, kilograms: f64) -> [f64; 9] {
    let reader = reader();
    let (base, with) = loaded(kilograms * cfg.passenger_scale);
    each_range(|d| (layout_reading(&reader, &with, d, 0.0) - layout_reading(&reader, &base, d, 0.0)).abs())
}

/// The same effect with both layouts put at the **base's** centre of mass (the car does not move
/// because somebody sat in it).
fn passenger_fixed(kilograms: f64) -> [f64; 9] {
    let reader = reader();
    let (base, with) = loaded(kilograms);
    let centre = mass_properties(&base).centre;
    each_range(|d| {
        let r = |parts: &[Part]| read_with(&reader, &Cloud(place(&sample_all(parts), centre, d, 0.0, 0.0)));
        (r(&with) - r(&base)).abs()
    })
}

/// The hatchback as the loading model builds its nominal loading, and the same with `kilograms` more
/// on rear seat 3 (de Leva's segments at the seat's hip).
fn loaded(kilograms: f64) -> (Vec<Part>, Vec<Part>) {
    let spec = spec(VehicleClass::Hatchback);
    let model = LoadingModel::of_spec(&spec).expect("the hatchback loads");
    let nominal = model.nominal().clone();
    let base = model.build(&spec, &nominal).expect("the nominal loading builds").parts;
    if kilograms == 0.0 {
        return (base.clone(), base); // nobody: the control's "no passenger"
    }
    let mut more = nominal;
    more.occupants.push(Occupant { seat: 3, mass: kilograms, luggage: 0.0 });
    let with = model.build(&spec, &more).expect("a rear passenger builds").parts;
    (base, with)
}

/// The note's rows of section 6 by their labels: `(label, class, axis, degrees, pivot height)`.
const ROLLS: [(&str, VehicleClass, Tilt, f64, f64); 6] = [
    ("hatchback, roll 1.5 deg (0.4 g), pivot 0.10 m", VehicleClass::Hatchback, Tilt::Roll, 1.5, 0.10),
    ("hatchback, pitch 1.0 deg (0.5 g braking), pivot 0 m", VehicleClass::Hatchback, Tilt::Pitch, 1.0, 0.0),
    ("SUV, roll 3 deg, pivot 0.15 m", VehicleClass::Suv, Tilt::Roll, 3.0, 0.15),
    ("rigid lorry (laden), roll 4 deg, pivot 0.5 m", VehicleClass::RigidLorry, Tilt::Roll, 4.0, 0.5),
    ("artic lorry, roll 3 deg, pivot 0.6 m", VehicleClass::ArticulatedLorry, Tilt::Roll, 3.0, 0.6),
    ("motorbike + rider, lean 30 deg, pivot 0 m", VehicleClass::Motorbike, Tilt::Roll, 30.0, 0.0),
];

/// Every row of the ledger under `cfg`.
fn ledger(cfg: &Config) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut add = |name: String, note: [f64; 9], got: [f64; 9]| rows.push(Row { name, note, got });
    for class in CLASSES {
        add(format!("shape: {}", key(class)), note_row(1, key(class)), shape(cfg, &spec(class).parts));
    }
    add(
        "shape: bus (60 passengers)".into(),
        note_row(1, "bus (60 passengers)"),
        shape(cfg, &bus_with_passengers()),
    );
    for (class, label) in [
        (VehicleClass::Hatchback, "hatchback (VW Golf VIII 1.5 TS"),
        (VehicleClass::RigidLorry, "rigid lorry (laden 18 t)"),
    ] {
        for (size, cm) in [(0.05, 5), (0.20, 20)] {
            add(
                format!("centre {cm} cm: {label}"),
                note_row(3, &format!("{label} shifted {cm} cm")),
                shifted(cfg, &spec(class).parts, size),
            );
        }
    }
    for (label, class, axis, degrees, pivot) in ROLLS {
        add(
            format!("tilt: {label}"),
            note_row(6, label),
            rolled(cfg, &spec(class).parts, axis, degrees.to_radians(), pivot),
        );
    }
    add(
        "tilt: bus (60 pass.), roll 2 deg, pivot 0.4 m".into(),
        note_row(6, "bus (60 pass.), roll 2 deg, pivot 0.4 m"),
        rolled(cfg, &bus_with_passengers(), Tilt::Roll, 2.0_f64.to_radians(), 0.4),
    );
    add("passenger: one more 75 kg".into(), note_row(8, "one more 75 kg passenger"), passenger(cfg, 75.0));
    add(
        "passenger: adult 68 against 75 kg".into(),
        note_row(8, "adult mass 68 vs 75 kg"),
        passenger(cfg, 7.0),
    );
    rows
}

/// All the misses of a ledger, row by row.
fn misses(rows: &[Row]) -> Vec<Miss> {
    rows.iter().flat_map(|r| hold(&r.name, &r.note, &RANGES, &r.got)).collect()
}

fn print_table(rows: &[Row]) {
    println!(
        "{:<62} {:>9} {:>9}   worst departure from the note, where the note is at least 1 µrad",
        "row", "at D=1", "at D=100"
    );
    for r in rows {
        let worst = r
            .note
            .iter()
            .zip(&r.got)
            .filter(|(n, _)| n.abs() >= AUDIT)
            .map(|(n, g)| (g.abs() / n.abs() - 1.0) * 100.0)
            .fold(0.0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
        println!("{:<62} {:>9.2e} {:>9.2e}   {:+.1} %", r.name, r.got[0], r.got[8], worst);
    }
    println!(
        "{} rows, {} cells ({} at 1 µrad or more in the note: held to a band; all held to a class)",
        rows.len(),
        rows.len() * 9,
        audited_cells(rows)
    );
}

/// The cells of a ledger the note holds at 1 µrad or more: the ones a band can be asked of.
fn audited_cells(rows: &[Row]) -> usize {
    rows.iter().flat_map(|r| r.note.iter()).filter(|n| n.abs() >= AUDIT).count()
}

/// The cells at 1 µrad or more that a control misses by the band (not by the class).
fn band_misses(rows: &[Row]) -> usize {
    misses(rows).iter().filter(|m| m.why == "outside the band").count()
}

/// The rows of a ledger whose name starts with `prefix`.
fn only<'a>(rows: &'a [Row], prefix: &str) -> Vec<&'a Row> {
    rows.iter().filter(|r| r.name.starts_with(prefix)).collect()
}

fn owned(rows: Vec<Row>, prefix: &str) -> Vec<Row> {
    rows.into_iter().filter(|r| r.name.starts_with(prefix)).collect()
}

/// **E1.** The note's §5 effects, read by the engine on the spec table's layouts, within the bands and
/// in the classes of the note at every tabulated range. Prints the table of departures (the
/// report's), which `-- --nocapture` shows.
#[test]
fn vehicle_effects_hold() {
    let rows = ledger(&Config::REAL);
    print_table(&rows);
    assert_eq!(rows.len(), 11 + 4 + 7 + 2, "every family of the ledger is read");
    assert!(audited_cells(&rows) > 100, "the ledger holds more than a hundred cells at 1 µrad or more");
    let m = misses(&rows);
    assert!(m.is_empty(), "{} cells outside E1's criterion:\n{}", m.len(), show(&m));
}

/// Control for the shape rows: a vehicle as a point mass reads zero on every one of them, a 100 %
/// miss at every range the note has at 1 µrad or more (ten times the 10 % band).
#[test]
fn a_point_mass_reads_zero_on_every_shape_row() {
    let control = owned(ledger(&Config { as_point: true, ..Config::REAL }), "shape:");
    assert_eq!(control.len(), 11);
    for r in &control {
        assert!(
            r.got.iter().all(|g| g.abs() < 1e-12),
            "{}: a point mass reads {:?} against itself",
            r.name,
            r.got
        );
    }
    let cells = audited_cells(&control);
    assert_eq!(band_misses(&control), cells, "every audited cell of every shape row misses its band");
    // the same rows, really read, miss none of them
    let real = owned(ledger(&Config::REAL), "shape:");
    assert_eq!(band_misses(&real), 0);
    assert_eq!(audited_cells(&real), cells);
}

/// Control for the centre rows: a 5 cm shift read as 20 cm (a factor of four), and no shift at all.
#[test]
fn a_centre_read_wrong_misses_on_every_shift_row() {
    for (scale, what) in [(4.0, "four times the shift"), (0.0, "no shift")] {
        let control = owned(ledger(&Config { shift_scale: scale, ..Config::REAL }), "centre");
        assert_eq!(control.len(), 4);
        assert_eq!(band_misses(&control), audited_cells(&control), "{what}: every audited cell misses");
    }
    // a 5 cm shift is not a 20 cm one on the note's own rows either: the rows differ by about 4
    let rows = owned(ledger(&Config::REAL), "centre");
    let (five, twenty) =
        (&only(&rows, "centre 5 cm: hatchback")[0].got, &only(&rows, "centre 20 cm: hatchback")[0].got);
    for (a, b) in five.iter().zip(twenty) {
        assert!((b / a - 4.0).abs() < 0.2, "the shift is linear to 5 %: {a} and {b}");
    }
}

/// Control for the tilt rows: no turn (every cell misses), the other axis (every row misses
/// somewhere) and the pivot moved by 10 cm, which the note itself puts at 18 % to 23 % on the
/// hatchback's roll at D = 5 m (it misses by more than the 10 % band there, both ways).
#[test]
fn the_tilt_rows_miss_with_no_angle_the_other_axis_and_a_pivot_10_cm_off() {
    let none = owned(ledger(&Config { angle_scale: 0.0, ..Config::REAL }), "tilt:");
    assert_eq!(none.len(), 7);
    assert_eq!(band_misses(&none), audited_cells(&none));
    let swapped = owned(ledger(&Config { swap_axis: true, ..Config::REAL }), "tilt:");
    for r in &swapped {
        assert!(
            !hold(&r.name, &r.note, &RANGES, &r.got).is_empty(),
            "{}: the other axis reads as the note's",
            r.name
        );
    }
    for dz in [0.10, -0.10] {
        let moved = owned(ledger(&Config { pivot_dz: dz, ..Config::REAL }), "tilt: hatchback, roll");
        let row = &moved[0];
        let at5 = hold(&row.name, &row.note, &[5.0], &[row.got[3]]);
        assert!(
            at5.iter().any(|m| m.why == "outside the band"),
            "a pivot {dz:+} m off passes at D = 5 m: {:?}",
            row.got
        );
    }
}

/// Control for the passenger rows: nobody on the seat (every audited cell misses) and twice the mass.
#[test]
fn the_passenger_rows_miss_with_nobody_and_with_twice_the_mass() {
    for (scale, what) in [(0.0, "nobody"), (2.0, "twice the mass")] {
        let control = owned(ledger(&Config { passenger_scale: scale, ..Config::REAL }), "passenger:");
        assert_eq!(control.len(), 2);
        assert_eq!(band_misses(&control), audited_cells(&control), "{what}: every audited cell misses");
    }
}

/// The note's own passenger (a 75 kg box of 0.4 × 0.4 × 0.6 m at (−0.42 L − 0.85, 0.35, 0.8) in the
/// vehicle frame) on this layout reads as the note's row within E1's bands: the engine and the layout
/// agree with the note's. The production rear seat (de Leva's segments at seat 3, centre of mass
/// (−1.81, 0.00, 0.60) m) differs from it by 0.15 m in x, 0.35 m across and 0.20 m in height, and
/// that is the whole of its departure at D = 20 m ([`vehicle_effects_hold`]'s −18.6 %, inside 25 %).
#[test]
fn the_notes_own_passenger_on_this_layout_reads_as_the_note() {
    let reader = reader();
    let (base, _) = loaded(75.0);
    let mut boxed = base.clone();
    boxed.push(Part::cuboid(
        "extra",
        75.0,
        [-0.42 * 2.636 - 0.85, 0.35, 0.8],
        [0.4, 0.4, 0.6],
        Group::Sprung,
    ));
    let got = each_range(|d| {
        (layout_reading(&reader, &boxed, d, 0.0) - layout_reading(&reader, &base, d, 0.0)).abs()
    });
    let note = note_row(8, "one more 75 kg passenger");
    let m = hold("passenger: the note's box", &note, &RANGES, &got);
    assert!(m.is_empty(), "{}", show(&m));
    // control: the production seat is *not* the note's box, and the test can tell (at D = 20 m the
    // two differ by more than the 10 % band, the note's box agreeing with the note to 1 %)
    let seat = passenger(&Config::REAL, 75.0);
    assert!(
        (seat[5] / got[5] - 1.0).abs() > 0.10,
        "the seats differ at D = 20 m: {} and {}",
        seat[5],
        got[5]
    );
    assert!(
        (got[5] / note[5] - 1.0).abs() < 0.01,
        "the note's box reproduces the note at D = 20 m: {}",
        got[5] / note[5]
    );
}

/// The note puts each layout on its own centre of mass; a car does not move because somebody sat in
/// it. The two frames read the same passenger to within the 10 % band at every range (measured:
/// 0.1 %), so the note's convention does not decide E1.
#[test]
fn the_passengers_frame_does_not_decide_the_row() {
    let note_frame = passenger(&Config::REAL, 75.0);
    let fixed = passenger_fixed(75.0);
    for (&d, (a, b)) in RANGES.iter().zip(note_frame.iter().zip(&fixed)) {
        assert!((a / b - 1.0).abs() < band(d), "D = {d} m: {a} against {b}");
    }
}

/// The note's table is read as the rows it prints: three first values and a last, by hand.
#[test]
fn the_notes_table_parses_to_its_printed_rows() {
    let hatch = note_row(1, key(VehicleClass::Hatchback));
    assert_eq!((hatch[0], hatch[8]), (4.70e-2, 1.31e-6));
    let roll = note_row(6, "hatchback, roll 1.5 deg (0.4 g), pivot 0.10 m");
    assert_eq!((roll[0], roll[3], roll[8]), (6.83e-4, 1.85e-3, 5.48e-7));
    let long = note_row(6, "hatchback, pitch 1.0 deg (0.5 g braking), pivot 0 m");
    assert_eq!((long[0], long[8]), (2.31e-4, 1.60e-8), "a label wider than its column parses");
    let shift = note_row(3, "rigid lorry (laden 18 t) shifted 20 cm");
    assert_eq!(shift[3], 7.95e-1);
    let pax = note_row(8, "adult mass 68 vs 75 kg");
    assert_eq!(pax[5], 7.83e-5);
}

/// The comparison itself can fail: a value 11 % off at 5 m misses, 9 % does not; 24 % off at 20 m
/// passes, 26 % misses; a value that crosses 250 µrad or 1 µrad changes class even inside the band's
/// reach of a note at 1 µrad's neighbourhood, and a note under 1 µrad is held to its class alone.
#[test]
fn the_comparison_can_fail_and_the_classes_are_the_written_ones() {
    let at = |d: f64, scale: f64, n: f64| {
        let mut row = [0.0; 9];
        row[RANGES.iter().position(|&r| r == d).unwrap()] = n;
        hold("x", &row, &[d], &[n * scale])
    };
    assert!(at(5.0, 1.09, 1e-2).is_empty());
    assert!(!at(5.0, 1.11, 1e-2).is_empty());
    assert!(at(20.0, 1.24, 1e-3).is_empty());
    assert!(!at(20.0, 1.26, 1e-3).is_empty());
    assert!(!at(20.0, 0.74, 1e-3).is_empty());
    // classes: the boundaries at 250 µrad and 1 µrad, and the sign does not matter
    assert_eq!(
        [class_of(249.9e-6), class_of(250e-6), class_of(-1e-3)],
        [Class::Audit, Class::Matters, Class::Matters]
    );
    assert_eq!([class_of(0.99e-6), class_of(1e-6), class_of(0.0)], [Class::Look, Class::Audit, Class::Look]);
    // a class flip beyond the band's own miss: 260 µrad read as 240 µrad is 8 % (inside the band) but
    // another class
    let flip = at(5.0, 240.0 / 260.0, 260e-6);
    assert_eq!(flip.len(), 1);
    assert_eq!(flip[0].why, "another class");
    // under 1 µrad only the class is held: 0.5 µrad read as 0.9 µrad passes, as 1.1 µrad does not
    assert!(at(100.0, 1.8, 0.5e-6).is_empty());
    assert!(!at(100.0, 2.2, 0.5e-6).is_empty());
}

/// Sampling: the Gauss points carry each layout's mass, centre of mass and inertia tensor (a box by the
/// two-point rule, a wheel by its rings) to rounding, so a difference from the note is the layout's or
/// the engine's, not the sampling's. Control: one point per part carries the mass and the centre but
/// misses the inertia by more than 1e-3 on every car.
#[test]
fn the_sampling_carries_the_layouts_mass_centre_and_inertia() {
    for class in VehicleClass::ALL {
        let parts = spec(class).parts;
        let exact = mass_properties(&parts);
        let points = sample_all(&parts);
        let (m, c, i) = moments(&points);
        assert!((m / exact.mass - 1.0).abs() < 1e-12, "{class:?}: mass {m} against {}", exact.mass);
        for a in 0..3 {
            assert!(
                (c[a] - exact.centre[a]).abs() < 1e-9,
                "{class:?}: centre {c:?} against {:?}",
                exact.centre
            );
            assert!(
                (i[a] / exact.inertia[a][a] - 1.0).abs() < 1e-9,
                "{class:?}: I{a}{a} {} against {}",
                i[a],
                exact.inertia[a][a]
            );
        }
    }
    let parts = spec(VehicleClass::Hatchback).parts;
    let exact = mass_properties(&parts);
    let points: Points = parts.iter().map(|p| (p.centre(), p.mass)).collect();
    let (m, c, i) = moments(&points);
    assert!((m / exact.mass - 1.0).abs() < 1e-12 && (c[2] - exact.centre[2]).abs() < 1e-9);
    assert!(
        (0..3).any(|a| (i[a] / exact.inertia[a][a] - 1.0).abs() > 1e-3),
        "one point a part still carries the inertia: {i:?}"
    );
}

/// Mass, centre and the inertia diagonal about the centre of a cloud.
fn moments(points: &Points) -> (f64, [f64; 3], [f64; 3]) {
    let m: f64 = points.iter().map(|p| p.1).sum();
    let mut c = [0.0; 3];
    for (p, w) in points {
        for a in 0..3 {
            c[a] += w * p[a] / m;
        }
    }
    let mut i = [0.0; 3];
    for (p, w) in points {
        let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        i[0] += w * (d[1] * d[1] + d[2] * d[2]);
        i[1] += w * (d[0] * d[0] + d[2] * d[2]);
        i[2] += w * (d[0] * d[0] + d[1] * d[1]);
    }
    (m, c, i)
}

/// TASK-S6-26's attitude module, which the roll rows are about, in the engine: the hatchback at 0.4 g
/// of lateral acceleration rolls by `Suspension::of_class`'s 3.75 °/g, 1.5° (the note's own angle),
/// turned by `Attitude::tilt_matrix` on the sprung parts about the note's pivot height (0.10 m; the module's
/// own axis is 0.12 m, see the next test), and its effect is the note's row within E1's bands. Control: the module's angle
/// doubled misses (the effect is the worse of both signs, as the note's).
#[test]
fn the_attitude_modules_roll_reads_as_the_notes() {
    let reader = reader();
    let parts = spec(VehicleClass::Hatchback).parts;
    let own = Suspension::of_class(VehicleClass::Hatchback);
    // the note's pivot height (0.10 m) in place of the module's assumed 0.12 m, so that the angle and
    // the turn are what is held; the pivot's own effect is `the_modules_pivot_height_is_within_the_notes_own_25_percent`
    let susp = Suspension { axis_height: 0.10, ..own };
    let props = mass_properties(&parts);
    let read = |roll_scale: f64| {
        let a =
            Attitude::steady(&susp, 0.0, 0.4 * attitude::STANDARD_GRAVITY, 0.0).expect("a usable suspension");
        assert!(
            (a.roll.to_degrees() - 1.5).abs() < 1e-12,
            "0.4 g rolls the hatchback by 1.5°: {}",
            a.roll.to_degrees()
        );
        let pivot = [props.centre[0], 0.0, susp.axis_height];
        // the effect is the worse of rolling to the left and to the right (the note's rows)
        let turned = |sign: f64| -> Points {
            let r = Attitude { roll: sign * a.roll * roll_scale, ..a }.tilt_matrix();
            parts
                .iter()
                .flat_map(|part| {
                    sample(part).into_iter().map(|(p, m)| {
                        if !susp.tilts(part) {
                            return (p, m);
                        }
                        let d = [p[0] - pivot[0], p[1] - pivot[1], p[2] - pivot[2]];
                        let q =
                            [0, 1, 2].map(|i| pivot[i] + r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2]);
                        (q, m)
                    })
                })
                .collect()
        };
        each_range(|d| {
            let level = layout_reading(&reader, &parts, d, 0.0);
            [1.0, -1.0]
                .into_iter()
                .map(|sign| {
                    (read_with(&reader, &Cloud(place(&turned(sign), props.centre, d, 0.0, 0.0))) - level)
                        .abs()
                })
                .fold(0.0, f64::max)
        })
    };
    let note = note_row(6, "hatchback, roll 1.5 deg (0.4 g), pivot 0.10 m");
    let m = hold("attitude module: hatchback at 0.4 g", &note, &RANGES, &read(1.0));
    assert!(m.is_empty(), "{}", show(&m));
    assert!(!hold("doubled", &note, &RANGES, &read(2.0)).is_empty(), "twice the roll reads as the note's");
}

/// The module's roll axis (0.12 m, assumed) against the note's pivot (0.10 m, assumed): the note
/// writes that moving the pivot by 0.1 m changes the hatchback's roll effect by +18 % and −23 % at
/// D = 5 m and that "its size is good to about ±25 %". Held here, with the module's own pivot: every
/// range within 25 % of the note's row (the criterion is the note's sentence, written before this was
/// read). The measured departure is printed (−18.5 % at 1 m): it is the pivot's, not the engine's.
#[test]
fn the_modules_pivot_height_is_within_the_notes_own_25_percent() {
    let parts = spec(VehicleClass::Hatchback).parts;
    let axis = Suspension::of_class(VehicleClass::Hatchback).axis_height;
    assert!((axis - 0.12).abs() < 1e-12);
    let row = |pivot: f64| rolled(&Config::REAL, &parts, Tilt::Roll, 1.5_f64.to_radians(), pivot);
    let (own, note) = (row(axis), note_row(6, "hatchback, roll 1.5 deg (0.4 g), pivot 0.10 m"));
    let departures: Vec<f64> = own.iter().zip(&note).map(|(g, n)| g / n - 1.0).collect();
    println!("the module's pivot against the note's, by range: {departures:.3?}");
    for (&d, (g, n)) in RANGES.iter().zip(own.iter().zip(&note)) {
        if n.abs() >= AUDIT {
            assert!((g / n - 1.0).abs() < 0.25, "D = {d} m: {g} against {n}");
        }
        assert_eq!(class_of(*g), class_of(*n), "D = {d} m");
    }
    // control: the same pivot 0.1 m further up (0.22 m) is outside 25 % at D = 1 m
    let high = row(axis + 0.10);
    assert!(
        (high[0] / note[0] - 1.0).abs() > 0.25,
        "a pivot at 0.22 m reads {} against {}",
        high[0],
        note[0]
    );
}
