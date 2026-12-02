//! TASK-S6-09: a body that is turned (`docs/slices/S6.md` §3 P1, P4, P5, P6, P7). Every test has a
//! control arm that fails when the property is broken; each criterion is written in its doc
//! comment before anything was measured.

use cav_core::forward::Source;
use cav_core::voxel::kernel::{TreeBody, cube_difference_along, upper_point_in_body};
use cav_core::voxel::tree::{Leaf, VoxTree};
use cav_core::voxel::{Grid, morton};
use cav_core::{Quat, Vec3};
use cav_sim::read::{self, Signal};
use cav_sim::{BodySpec, Motion, Orientation, SceneSpec, ShapeKind, ShapeSpec, TowerSpec, dev};
#[allow(unused_imports)]
use cav_sim::paths;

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
    let times = signal.times(0).to_vec();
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
        assert!(!plain.to_ron().contains("orientation"), "{}: an absent orientation is not written", entry.name);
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
    let grid = Grid { origin: Vec3::new(-2.0, -2.0, -2.0) * pitch, pitch, depth: 2, cells: [4, 4, 4], supersample: 1 };
    let leaves = cells
        .iter()
        .map(|c| Leaf { key: morton::encode(*c), level: 0, count: 1, material: 0 })
        .collect();
    VoxTree::build(grid, leaves, 50.0).unwrap()
}

const L: [[u32; 3]; 5] = [[0, 0, 1], [1, 0, 1], [2, 0, 1], [0, 1, 1], [0, 2, 1]];

/// Each leaf's kernel in the body's frame, summed in the tree's order: the test's own reference.
fn reference(tree: &VoxTree, turn: Quat, position: Vec3, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64) -> [f64; 2] {
    let offset = position - tower;
    let direction = turn.rotate_inverse(Vec3::Z);
    heights.map(|height| {
        let top = upper_point_in_body(turn, offset, height, upper);
        let mut sum = 0.0;
        for leaf in &tree.leaves {
            let (centre, mass, side) = (tree.block_centre(leaf.key, leaf.level), tree.leaf_mass(leaf), tree.side(leaf.level));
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
            let got = body.difference(Vec3::ZERO, heights, lower, upper, t);
            let want = reference(&tree, turn, position, Vec3::ZERO, heights, lower, upper);
            assert_eq!(bits(&got), bits(&want), "{} at t = {t}", orientation.kind());
            let plain = TreeBody::new(&tree, move |_| position).difference(Vec3::ZERO, heights, lower, upper, t);
            differs = differs.max((got[0] - plain[0]).abs() / plain[0].abs());
            // Control: the pose applied twice.
            let twice = reference(&tree, turn.mul(turn), position, Vec3::ZERO, heights, lower, upper);
            twice_differs = twice_differs.max((twice[0] - want[0]).abs() / want[0].abs());
        }
        assert!(differs > 1e-6, "{}: turning the body must change its read: {differs:e}", orientation.kind());
        assert!(twice_differs > 1e-6, "{}: the control, a pose applied twice, must differ: {twice_differs:e}", orientation.kind());
    }
    // The physical check: a quarter turn about z of the L is the L built on the turned lattice
    // (cell (i, j) of the 4 × 4 lattice centred on the origin goes to (3 − j, i)).
    let quarter = Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 90.0 };
    let turned_cells: Vec<[u32; 3]> = L.iter().map(|c| [3 - c[1], c[0], c[2]]).collect();
    let on_lattice = TreeBody::new(&l_tree(&turned_cells), move |_| position);
    let o = quarter.clone();
    let by_turning = TreeBody::new(&tree, move |_| position).turned(move |t| o.rotation(t));
    let (a, b) = (on_lattice.difference(Vec3::ZERO, heights, lower, upper, 1.0), by_turning.difference(Vec3::ZERO, heights, lower, upper, 1.0));
    for k in 0..2 {
        assert!((a[k] - b[k]).abs() <= 1e-11 * a[k].abs(), "{a:?} against {b:?}");
    }
    // Control: R and Rᵀ swapped (a quarter turn the other way) is the lattice turned the other way.
    let other = Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: -90.0 };
    let wrong_way = TreeBody::new(&tree, move |_| position).turned(move |t| other.rotation(t));
    let c = wrong_way.difference(Vec3::ZERO, heights, lower, upper, 1.0);
    assert!((a[0] - c[0]).abs() > 1e-6 * a[0].abs(), "the other way round must differ: {a:?} {c:?}");
}
