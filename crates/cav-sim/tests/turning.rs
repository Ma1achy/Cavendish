//! TASK-S6-09: a body that is turned (`docs/slices/S6.md` §3 P1, P4, P5, P6, P7). Every test has a
//! control arm that fails when the property is broken; each criterion is written in its doc
//! comment before anything was measured.

use cav_core::forward::Source;
use cav_core::voxel::kernel::{TreeBody, cube_difference_along, upper_point_in_body};
use cav_core::voxel::tree::{Leaf, VoxTree};
use cav_core::voxel::{Grid, morton};
use cav_core::{Quat, Vec3};
#[allow(unused_imports)]
use cav_sim::paths;
use cav_sim::read::{self, Signal};
use cav_sim::{BodySpec, Motion, Orientation, SceneSpec, ShapeKind, ShapeSpec, TowerSpec, dev};

/// One AION-10 tower at the origin firing every 2 s, a timeline of `duration` seconds, and `bodies`.
fn scene_with(duration: f64, bodies: Vec<BodySpec>) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.array.instrument.cycle = 2.0;
    scene.duration = duration;
    scene.bodies = bodies;
    assert_eq!(scene.validate(), Ok(()));
    scene
}

fn turned(mut body: BodySpec, orientation: Orientation) -> BodySpec {
    body.orientation = Some(orientation);
    body
}

fn spin(frequency: f64, pivot: [f64; 3]) -> Orientation {
    Orientation::Spin { axis: [0.0, 0.0, 1.0], frequency, phase: 0.0, pivot }
}

/// Tower 1's gradiometer, one value per shot taken, with the times (seconds).
fn gradiometer(scene: &SceneSpec) -> (Vec<f64>, Vec<f64>) {
    let signal = read::signal(scene).unwrap();
    assert!(signal.settled, "{:?}", signal.warnings);
    let times: Vec<f64> = signal.times(0).iter().map(|t| t.seconds()).collect();
    let values = signal.gradiometer[signal.starts[0]..signal.starts[1]].to_vec();
    (times, values)
}

/// The amplitude of the line at `frequency` hertz in `values` at `times`: `2|Σ v e^{-iωt}|/N`, with
/// the mean taken out. Exact for a whole number of periods of every line looked at, on regular times.
fn line(times: &[f64], values: &[f64], frequency: f64) -> f64 {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let w = std::f64::consts::TAU * frequency;
    let (mut c, mut s) = (0.0, 0.0);
    for (t, v) in times.iter().zip(values) {
        c += (v - mean) * (w * t).cos();
        s += (v - mean) * (w * t).sin();
    }
    2.0 * c.hypot(s) / values.len() as f64
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

// ---------------------------------------------------------------------------------------------
// P1: no orientation, no change.

/// Every channel and the ledger of two signals, bit for bit.
fn same_bits(a: &Signal, b: &Signal) -> bool {
    bits(&a.lower) == bits(&b.lower)
        && bits(&a.upper) == bits(&b.upper)
        && bits(&a.gradiometer) == bits(&b.gradiometer)
        && bits(&a.estimates) == bits(&b.estimates)
        && a.estimate.to_bits() == b.estimate.to_bits()
        && a.settled == b.settled
        && a.truncated == b.truncated
        && a.world == b.world
        && a.valid == b.valid
}

/// Library scenes with no world that still take seconds to read in a debug build: `scaffold` (about
/// ten): checked in the slow test with the worlds.
const SLOW: [&str; 1] = ["scaffold"];

/// A library scene cut to 3 s (a few shots), with `orientation` on every body.
fn library_scene(name: &str, orientation: Option<Orientation>) -> SceneSpec {
    let mut scene = cav_sim::load(name).unwrap();
    scene.duration = scene.duration.min(3.0);
    for body in &mut scene.bodies {
        body.orientation.clone_from(&orientation);
    }
    scene
}

/// Criterion, written first: every library scene without a world, with
/// `Fixed { angle: 0 }` added to every body, reads every channel, estimate and ledger with the same
/// bits as without; the scene's text has no `orientation` when there is none; control: a `Fixed` of
/// 1e-9 rad about x changes some channel of a scene with a voxel body. (Scenes with a world are in
/// `slow_turning_nothing_changes_nothing_in_a_world`, with `scaffold`, which takes ten seconds.)
#[test]
fn turning_nothing_changes_nothing() {
    let nothing = Orientation::Fixed { axis: [1.0, 0.0, 0.0], angle: 0.0 };
    let mut checked = 0;
    for entry in cav_sim::LIBRARY {
        let plain = library_scene(entry.name, None);
        if plain.world.is_some() || SLOW.contains(&entry.name) {
            continue;
        }
        assert!(
            !plain.to_ron().contains("orientation"),
            "{}: an absent orientation is not written",
            entry.name
        );
        let before = read::signal(&plain).unwrap();
        let after = read::signal(&library_scene(entry.name, Some(nothing.clone()))).unwrap();
        assert!(same_bits(&before, &after), "{}: a turn of nothing changed the read", entry.name);
        checked += 1;
    }
    assert!(checked >= 25, "{checked} scenes");
    // Control: a billionth of a radian is not nothing, for a body made of voxels.
    let tiny = Orientation::Fixed { axis: [1.0, 0.0, 0.0], angle: 1e-9_f64.to_degrees() };
    let (cube, cube_turned) = (library_scene("unit-cube", None), library_scene("unit-cube", Some(tiny)));
    assert!(
        !same_bits(&read::signal(&cube).unwrap(), &read::signal(&cube_turned).unwrap()),
        "a turn of 1e-9 rad must change a voxel body's read"
    );
}

#[test]
fn slow_turning_nothing_changes_nothing_in_a_world() {
    let nothing = Orientation::Fixed { axis: [0.0, 1.0, 0.0], angle: 0.0 };
    let mut checked = 0;
    for entry in cav_sim::LIBRARY {
        let plain = library_scene(entry.name, None);
        if plain.world.is_none() && !SLOW.contains(&entry.name) {
            continue;
        }
        let mut short = plain.clone();
        short.duration = 2.0;
        let mut with = library_scene(entry.name, Some(nothing.clone()));
        with.duration = 2.0;
        assert!(
            same_bits(&read::signal(&short).unwrap(), &read::signal(&with).unwrap()),
            "{}: a turn of nothing changed the read",
            entry.name
        );
        checked += 1;
    }
    assert!(checked >= 1);
}

// ---------------------------------------------------------------------------------------------
// P7: a turned body is its arm points turned.

/// A body-frame L of voxels: three cells along x and three along y sharing a corner, on a grid
/// centred on the body's origin (so a quarter turn about z maps the lattice to itself).
fn l_tree(cells: &[[u32; 3]]) -> VoxTree {
    let pitch = 0.1;
    let grid = Grid {
        origin: Vec3::new(-2.0, -2.0, -2.0) * pitch,
        pitch,
        depth: 2,
        cells: [4, 4, 4],
        supersample: 1,
    };
    let leaves =
        cells.iter().map(|c| Leaf { key: morton::encode(*c), level: 0, count: 1, material: 0 }).collect();
    VoxTree::build(grid, leaves, 50.0).unwrap()
}

const L: [[u32; 3]; 5] = [[0, 0, 1], [1, 0, 1], [2, 0, 1], [0, 1, 1], [0, 2, 1]];

/// Each leaf's kernel in the body's frame, summed in the tree's order: the test's own reference.
fn reference(
    tree: &VoxTree,
    turn: Quat,
    position: Vec3,
    tower: Vec3,
    heights: [f64; 2],
    lower: f64,
    upper: f64,
) -> [f64; 2] {
    let offset = position - tower;
    let direction = turn.rotate_inverse(Vec3::Z);
    heights.map(|height| {
        let top = upper_point_in_body(turn, offset, height, upper);
        let mut sum = 0.0;
        for leaf in &tree.leaves {
            let (centre, mass, side) =
                (tree.block_centre(leaf.key, leaf.level), tree.leaf_mass(leaf), tree.side(leaf.level));
            sum += cube_difference_along(mass, side, top - centre, direction, lower - upper);
        }
        sum
    })
}

/// Criterion, written first: for an L-shaped body under a `Fixed`, a `Spin` about an offset axis
/// and a `Precession`, at 40 times and both interferometers, `TreeBody`'s read is the test's
/// reference (the arm points and line taken into the body's frame, each leaf by
/// `cube_difference_along`) bit for bit; the turned read differs from the unturned by far more than
/// rounding; and, as the physical check the bit-for-bit one cannot be (it would pass with `R` and `Rᵀ`
/// swapped), a `Fixed` quarter turn about z reads as the same L built turned on the lattice, within
/// 1e-11 of the read. Control: the pose applied twice differs from the turn applied once.
#[test]
fn a_turned_body_reads_as_its_arm_points_turned() {
    let tree = l_tree(&L);
    let position = Vec3::new(1.4, 0.5, 2.3);
    let turns = [
        Orientation::Fixed { axis: [0.6, 0.0, 0.8], angle: 37.0 },
        spin(0.13, [0.0, 0.0, 0.0]),
        Orientation::Precession {
            axis: [0.0, 0.6, 0.8],
            tilt: 25.0,
            precession_frequency: 0.11,
            nutation: 5.0,
            nutation_frequency: 0.3,
            spin_frequency: 0.2,
        },
    ];
    let (lower, upper, heights) = (0.0, 0.5, [0.0, 10.0]);
    for orientation in turns {
        let o = orientation.clone();
        let body = TreeBody::new(&tree, move |_| position).turned(move |t| o.rotation(t));
        let (mut differs, mut twice_differs) = (0.0f64, 0.0f64);
        for k in 0..40 {
            let t = 0.37 * f64::from(k) + 0.11;
            let turn = orientation.rotation(t);
            let got =
                body.difference(Vec3::ZERO, heights, lower, upper, cav_core::time::Time::from_seconds(t));
            let want = reference(&tree, turn, position, Vec3::ZERO, heights, lower, upper);
            assert_eq!(bits(&got), bits(&want), "{} at t = {t}", orientation.kind());
            let plain = TreeBody::new(&tree, move |_| position).difference(
                Vec3::ZERO,
                heights,
                lower,
                upper,
                cav_core::time::Time::from_seconds(t),
            );
            differs = differs.max((got[0] - plain[0]).abs() / plain[0].abs());
            // Control: the pose applied twice.
            let twice = reference(&tree, turn.mul(turn), position, Vec3::ZERO, heights, lower, upper);
            twice_differs = twice_differs.max((twice[0] - want[0]).abs() / want[0].abs());
        }
        assert!(differs > 1e-6, "{}: turning the body must change its read: {differs:e}", orientation.kind());
        assert!(
            twice_differs > 1e-6,
            "{}: the control, a pose applied twice, must differ: {twice_differs:e}",
            orientation.kind()
        );
    }
    // The physical check: a quarter turn about z of the L is the L built on the turned lattice
    // (cell (i, j) of the 4 × 4 lattice centred on the origin goes to (3 − j, i)).
    let quarter = Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 90.0 };
    let turned_cells: Vec<[u32; 3]> = L.iter().map(|c| [3 - c[1], c[0], c[2]]).collect();
    let on_lattice = TreeBody::new(&l_tree(&turned_cells), move |_| position);
    let o = quarter.clone();
    let by_turning = TreeBody::new(&tree, move |_| position).turned(move |t| o.rotation(t));
    let (a, b) = (
        on_lattice.difference(Vec3::ZERO, heights, lower, upper, cav_core::time::Time::from_seconds(1.0)),
        by_turning.difference(Vec3::ZERO, heights, lower, upper, cav_core::time::Time::from_seconds(1.0)),
    );
    for k in 0..2 {
        assert!((a[k] - b[k]).abs() <= 1e-11 * a[k].abs(), "{a:?} against {b:?}");
    }
    // Control: R and Rᵀ swapped (a quarter turn the other way) is the lattice turned the other way.
    let other = Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: -90.0 };
    let wrong_way = TreeBody::new(&tree, move |_| position).turned(move |t| other.rotation(t));
    let c = wrong_way.difference(Vec3::ZERO, heights, lower, upper, cav_core::time::Time::from_seconds(1.0));
    assert!((a[0] - c[0]).abs() > 1e-6 * a[0].abs(), "the other way round must differ: {a:?} {c:?}");
}

// ---------------------------------------------------------------------------------------------
// P4, P5, P6: what a turning body sounds like.

/// The first `n` shots (a whole number of periods of the lines looked at): `(times, values)`.
fn first(series: (Vec<f64>, Vec<f64>), n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(series.0.len() >= n, "{} shots, wanted {n}", series.0.len());
    (series.0[..n].to_vec(), series.1[..n].to_vec())
}

/// A 1.0 × 0.1 × 0.1 m bar of voxels (pitch 0.05 m, 2 samples a side), of `material`.
fn bar(material: Option<&str>) -> ShapeSpec {
    ShapeSpec {
        material: material.map(str::to_owned),
        ..ShapeSpec::new(ShapeKind::Cuboid { size: [1.0, 0.1, 0.1] }, 0.05, 2)
    }
}

/// A scene of one bar, 2 m from tower 1 at the height of its atoms, spinning at `f` about the
/// vertical through its centre, over 210 s (100 shots at the 2 s cycle are used).
fn spinning_bar(f: f64, heavier_end: bool) -> (Vec<f64>, Vec<f64>) {
    use cav_sim::shape::{PartKind, PartMode, PartSpec};
    let mut shape = bar(Some("steel"));
    let mut scene = scene_with(210.0, Vec::new());
    if heavier_end {
        // The last 0.1 m of the bar a hundredth denser than the rest: one end 1 % heavier.
        let steel = cav_sim::materials::find(&[], "steel").unwrap().density;
        scene.materials.push(cav_sim::MaterialSpec::plain("heavier steel", 1.01 * steel, "#8090a0"));
        shape.parts.push(PartSpec {
            mode: PartMode::Paint,
            material: Some("heavier steel".into()),
            at: [0.45, 0.0, 0.0],
            kind: PartKind::Solid { shape: ShapeKind::Cuboid { size: [0.1, 0.1, 0.1] } },
        });
    }
    let body = turned(
        BodySpec::shaped("bar", 1.0, shape, Motion::Static { position: [2.0, 0.0, 2.5] }),
        spin(f, [0.0; 3]),
    );
    scene.bodies = vec![body];
    assert_eq!(scene.validate(), Ok(()));
    first(gradiometer(&scene), 100)
}

/// P4. Criterion, written first: a steel bar 1.0 × 0.1 × 0.1 m spinning at f = 0.05 Hz about the
/// vertical through its centre, 2 m from tower 1: the lines at f and 3f are each at most 1e-9 of
/// the line at 2f (which is there: the bar is a dumbbell), and 4f is there too; control: one end
/// 1 % heavier puts a line at f at least 1e-3 of the line at 2f.
fn dumbbell_odd_lines() -> f64 {
    let f = 0.05;
    let (times, values) = spinning_bar(f, false);
    let lines: Vec<f64> = (1..=4).map(|k| line(&times, &values, f64::from(k) * f)).collect();
    eprintln!("P4 the bar's lines at f, 2f, 3f, 4f (rad): {lines:?}");
    assert!(lines[1] > 1e-9, "the 2f line is heard: {:e} rad", lines[1]);
    assert!(lines[3] > 0.0, "and so is 4f");
    let (times, values) = spinning_bar(f, true);
    let heavier: Vec<f64> = (1..=2).map(|k| line(&times, &values, f64::from(k) * f)).collect();
    eprintln!("P4 control, one end 1 % heavier: lines at f, 2f (rad): {heavier:?}");
    assert!(heavier[0] >= 1e-3 * heavier[1], "the control must show a line at f: {heavier:?}");
    lines[0].max(lines[2]) / lines[1]
}

cav_validate::case! {
    test: validation_a_spinning_dumbbell_reads_at_2f,
    name: "pose.spinning_dumbbell_reads_at_2f",
    subsystem: "pose",
    slice: "S6",
    reference: ClosedForm,
    against: "a steel bar 1.0 × 0.1 × 0.1 m of voxels spinning at 0.05 Hz about the vertical through its centre, 2 m from tower 1 (100 shots, whole periods): the larger of the lines at f and 3f over the line at 2f (a dumbbell has only even harmonics)",
    unit: Relative,
    tolerance: 1e-9,
    measure: cav_validate::Measured::Error(dumbbell_odd_lines()),
}

/// One body alone at tower 1, 100 shots of it, as `(times, values)`.
fn alone(body: BodySpec) -> (Vec<f64>, Vec<f64>) {
    first(gradiometer(&scene_with(210.0, vec![body])), 100)
}

/// A body of 100 kg (a point, or a 0.2 m voxel cube) beside tower 1, on `motion`.
fn rotor_body(point: bool, motion: Motion, orientation: Option<Orientation>) -> BodySpec {
    let mut body = if point {
        BodySpec::moving("rotor", 100.0, motion)
    } else {
        BodySpec::shaped(
            "rotor",
            100.0,
            ShapeSpec::new(ShapeKind::Cuboid { size: [0.2; 3] }, 0.05, 2),
            motion,
        )
    };
    body.orientation = orientation;
    body
}

/// P5. Criterion, written first: (a) a point mass on `Spin { pivot }` reads as the same mass on
/// `Circular` with the same frequency and radius, within 1e-13 of the larger of the two at every
/// shot; (b) a voxel cube 0.2 m on the arm (0.5 m from the pivot): a line at f, its 4f lattice line
/// recorded; (c) control: the same cube with the pivot at 0 has no line at f above 1e-12 of its
/// static signal.
fn rotor_agreement() -> f64 {
    let (f, r, at) = (0.05, 0.5, [2.0, 0.0, 2.5]);
    let spun = alone(rotor_body(true, Motion::Static { position: at }, Some(spin(f, [r, 0.0, 0.0]))));
    // centre − R(t)·pivot = at − r (cos θ, sin θ, 0): a circle with u = −r x̂ and v = −r ŷ.
    let orbit =
        Motion::Circular { centre: at, u: [-r, 0.0, 0.0], v: [0.0, -r, 0.0], frequency: f, phase: 0.0 };
    let circled = alone(rotor_body(true, orbit, None));
    let worst =
        spun.1.iter().zip(&circled.1).map(|(a, b)| (a - b).abs() / a.abs().max(b.abs())).fold(0.0, f64::max);
    // Control: the pivot on the other side is another orbit.
    let other = alone(rotor_body(true, Motion::Static { position: at }, Some(spin(f, [-r, 0.0, 0.0]))));
    let miss =
        spun.1.iter().zip(&other.1).map(|(a, b)| (a - b).abs() / a.abs().max(b.abs())).fold(0.0, f64::max);
    assert!(miss > 1e-3, "an orbit on the other side must differ: {miss:e}");

    // (b) the cube on the arm: a line at f; (c) at the centre none.
    let cube = alone(rotor_body(false, Motion::Static { position: at }, Some(spin(f, [r, 0.0, 0.0]))));
    let (at_f, at_4f) = (line(&cube.0, &cube.1, f), line(&cube.0, &cube.1, 4.0 * f));
    let still = alone(rotor_body(false, Motion::Static { position: at }, None));
    let centred = alone(rotor_body(false, Motion::Static { position: at }, Some(spin(f, [0.0; 3]))));
    let centred_f = line(&centred.0, &centred.1, f);
    let static_signal = still.1.iter().sum::<f64>() / still.1.len() as f64;
    eprintln!(
        "P5 the offset cube: line at f {at_f:.3e} rad, its 4f lattice line {at_4f:.3e} rad (the orbit sets f, the lattice 4f); \
         point on Spin against Circular {worst:.2e}; centred cube's line at f {centred_f:.2e} against its static signal {static_signal:.3e}"
    );
    assert!(at_f > 1e-6, "the orbiting cube has a line at f: {at_f:e}");
    assert!(
        centred_f <= 1e-12 * static_signal.abs(),
        "a cube turning about its centre has no line at f: {centred_f:e}"
    );
    worst
}

cav_validate::case! {
    test: validation_an_offset_rotor_reads_at_f,
    name: "pose.offset_rotor_reads_at_f",
    subsystem: "pose",
    slice: "S6",
    reference: ClosedForm,
    against: "a point mass of 100 kg on Spin with a pivot 0.5 m from its centre, against the same mass on Circular with the same frequency and radius, every one of 100 shots beside tower 1; the voxel cube on the arm has a line at f and the centred cube none",
    unit: Relative,
    tolerance: 1e-13,
    measure: cav_validate::Measured::Error(rotor_agreement()),
}

/// A voxel cylinder (radius 0.3 m, 0.6 m long, axis z, pitch 0.05 m: twelve cells across, so the
/// lattice is symmetric about the axis) of steel, spinning about its axis at `f`; with `extra`, a
/// 0.05 m cell added on one side that is empty on the other, the control.
fn spinning_cylinder(f: f64, extra: bool) -> (Vec<f64>, Vec<f64>) {
    use cav_sim::shape::{PartKind, PartMode, PartSpec};
    let mut shape = ShapeSpec {
        material: Some("steel".into()),
        ..ShapeSpec::new(ShapeKind::Cylinder { radius: 0.3, length: 0.6, axis: cav_sim::Axis::Z }, 0.05, 2)
    };
    if extra {
        shape.parts.push(PartSpec {
            mode: PartMode::Add,
            material: Some("steel".into()),
            at: [0.325, 0.0, 0.0],
            kind: PartKind::Solid { shape: ShapeKind::Cuboid { size: [0.05; 3] } },
        });
    }
    alone(turned(
        BodySpec::shaped("cylinder", 1.0, shape, Motion::Static { position: [1.6, 0.0, 2.5] }),
        spin(f, [0.0; 3]),
    ))
}

/// P6. Criterion, written first: a voxel cylinder spinning about its axis at f = 0.025 Hz: every
/// line from f to 9f other than 4f and 8f is at most 1e-9 of the largest line; 4f is there (the
/// lattice's); control: the same cylinder with a cell added on one side has a line at f above that
/// bar. Recorded, not gated: a cylinder re-voxelised in the world each shot is the same cylinder
/// every shot (the shape is round), so it has no line at all, and the lattice lines are what the
/// body-fixed voxels add (the shapes study, `docs/research/exact-skin-and-partial-fill.md` §3.1).
fn lattice_only_lines() -> f64 {
    let f = 0.025;
    let (times, values) = spinning_cylinder(f, false);
    let lines: Vec<f64> = (1..=9).map(|k| line(&times, &values, f64::from(k) * f)).collect();
    let largest = lines.iter().fold(0.0f64, |m, v| m.max(*v));
    eprintln!("P6 the cylinder's lines at f … 9f (rad): {lines:?}");
    assert!(
        lines[3] > 0.0 && lines[3] == largest || lines[7] == largest,
        "the largest is a lattice line: {lines:?}"
    );
    let off_lattice =
        lines.iter().enumerate().filter(|(k, _)| (k + 1) % 4 != 0).map(|(_, v)| *v).fold(0.0f64, f64::max);
    let (times, values) = spinning_cylinder(f, true);
    let broken = line(&times, &values, f);
    eprintln!("P6 control, a cell added on one side: the line at f is {broken:e} rad");
    assert!(broken > 1e-9 * largest, "the control must add a line at f: {broken:e} against {largest:e}");
    off_lattice / largest
}

cav_validate::case! {
    test: validation_a_spinning_cylinder_shows_only_lattice_lines,
    name: "pose.spinning_cylinder_shows_only_lattice_lines",
    subsystem: "pose",
    slice: "S6",
    reference: ClosedForm,
    against: "a steel voxel cylinder (radius 0.3 m, 0.6 m long, twelve cells across) spinning about its axis at 0.025 Hz beside tower 1: the largest line among f … 9f other than 4f and 8f over the largest line (the lattice's, at 4f)",
    unit: Relative,
    tolerance: 1e-9,
    measure: cav_validate::Measured::Error(lattice_only_lines()),
}

// ---------------------------------------------------------------------------------------------
// The leaf view of a turned body (the Phase colouring and the Probe tool).

/// Criterion, written first: for a box turned 33° about an axis, the leaves' shares of tower 1's
/// phase at a shot (`leaf_phases_of`) sum to the body's own read of the shot within 1e-6 of it
/// (each leaf is read to the tolerance of the read, 1e-10 rad, so the sum is good to about that
/// many times the leaves' number: 1e-6 of a signal of 1e-2 rad is 1e-8, a hundred times that for
/// 80 leaves); control: the same leaves read as if the body were not turned
/// (`leaf_phases`) sum to a value at least a part in a thousand away (a thousand times the
/// match; it measured 9e-3, the turn of a 0.8 m box being a small matter at 1.5 m).
#[test]
fn the_leaf_shares_of_a_turned_body_sum_to_its_read() {
    let shape = ShapeSpec::new(ShapeKind::Cuboid { size: [0.8, 0.3, 0.2] }, 0.1, 2);
    let orientation = Orientation::Fixed { axis: [0.0, 0.6, 0.8], angle: 33.0 };
    let body = turned(
        BodySpec::shaped("box", 40.0, shape.clone(), Motion::Static { position: [1.5, 0.3, 2.4] }),
        orientation,
    );
    let scene = scene_with(10.0, vec![body.clone()]);
    let signal = read::signal(&scene).unwrap();
    let k = 2;
    let (time, whole) = (signal.readout(0, k), signal.gradiometer[signal.starts[0] + k]);
    let tree = shape.tree(40.0, &[]).unwrap();
    let at = Vec3::new(1.5, 0.3, 2.4);
    let sum = |phases: Vec<f64>| phases.iter().sum::<f64>();
    let turned_sum = sum(cav_sim::voxel_view::leaf_phases_of(&scene, 0, &tree, at, 0, time).unwrap());
    assert!((turned_sum - whole).abs() <= 1e-6 * whole.abs(), "{turned_sum} against {whole}");
    let unturned_sum = sum(cav_sim::voxel_view::leaf_phases(&scene, &tree, at, 0, time).unwrap());
    assert!(
        (unturned_sum - whole).abs() >= 1e-3 * whole.abs(),
        "the control: {unturned_sum} against {whole}"
    );

    // I2 (TASK-S6-10 review): the same box with `orientation: None`, placed `In` a turned frame
    // body, turns its leaves in `leaf_phases_of` and `leaf_phase_of` through `Poses::of`.
    let table = turned(
        BodySpec::moving("table", 1.0, Motion::Static { position: [0.0; 3] }),
        Orientation::Fixed { axis: [0.0, 0.6, 0.8], angle: 33.0 },
    );
    let rider = BodySpec::shaped(
        "box",
        40.0,
        shape,
        Motion::In { frame: "table".into(), motion: Box::new(Motion::Static { position: [1.5, 0.3, 2.4] }) },
    );
    let framed = scene_with(10.0, vec![table, rider]);
    let shots = read::shots(&framed).unwrap();
    let rider_c = read::contribution(&framed, read::SourceId::Body(1), &shots, &|| false).unwrap();
    let rider_whole = rider_c.gradiometer[shots.starts[0] + k];
    let rider_at = framed.poses().position(1, time);
    let phases = cav_sim::voxel_view::leaf_phases_of(&framed, 1, &tree, rider_at, 0, time).unwrap();
    let framed_sum = sum(phases.clone());
    assert!((framed_sum - rider_whole).abs() <= 1e-6 * rider_whole.abs(), "{framed_sum} vs {rider_whole}");
    let one =
        cav_sim::voxel_view::leaf_phase_of(&framed, 1, &tree, &tree.leaves[0], rider_at, 0, time).unwrap();
    assert_eq!(one.to_bits(), phases[0].to_bits());
    // Control: ignoring the frame's turn (`leaf_phases`, what `b.orientation` gave when `None`) misses.
    let unframed_sum = sum(cav_sim::voxel_view::leaf_phases(&framed, &tree, rider_at, 0, time).unwrap());
    assert!(
        (unframed_sum - rider_whole).abs() >= 1e-3 * rider_whole.abs(),
        "control: {unframed_sum} vs {rider_whole}"
    );
}

/// An analytic body read exactly and turned (TASK-S5-07 met TASK-S6-09 at the merge: the near
/// read of a turned body goes through `Analytic::difference_along`). Criterion, written first: an
/// `Exact` ellipsoid with radii (0.6, 0.3, 0.2) m turned a quarter turn about z, 2 m from tower 1,
/// reads as the unturned ellipsoid with radii (0.3, 0.6, 0.2) to 1e-12 of the largest reading at
/// every shot; control: the same ellipsoid unturned is at least 1e-6 away.
#[test]
fn a_turned_analytic_body_reads_as_its_turned_twin() {
    use cav_sim::shape::Representation;
    let ellipsoid = |radii: [f64; 3], orientation: Option<Orientation>| {
        let shape = ShapeSpec {
            representation: Representation::Exact,
            ..ShapeSpec::new(ShapeKind::Ellipsoid { radii }, 0.05, 2)
        };
        let mut body =
            BodySpec::shaped("ellipsoid", 100.0, shape, Motion::Static { position: [2.0, 0.5, 2.5] });
        body.orientation = orientation;
        gradiometer(&scene_with(20.0, vec![body])).1
    };
    let quarter = Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 90.0 };
    let turned = ellipsoid([0.6, 0.3, 0.2], Some(quarter));
    let twin = ellipsoid([0.3, 0.6, 0.2], None);
    let unturned = ellipsoid([0.6, 0.3, 0.2], None);
    let largest = twin.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let off = |a: &[f64]| a.iter().zip(&twin).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / largest;
    assert!(off(&turned) <= 1e-12, "the turned ellipsoid is {:e} from its twin", off(&turned));
    assert!(off(&unturned) >= 1e-6, "the control: unturned is only {:e} away", off(&unturned));
}
