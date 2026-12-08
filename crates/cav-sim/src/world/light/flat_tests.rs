//! The flat light held to its criteria (TASK-S21-10, the CPU half of T13 of
//! `docs/research/emissive-light.md` §8). Written before the first run:
//!
//! - **The layout is the scene.** Every colour's roots hold every face of the colour; a group's
//!   faces are the sum of its children's, a group of at most four faces holds its faces itself.
//!   *Control:* a record whose child count is cut by one fails the count.
//! - **The twin is the reference.** On a random scene (80 lamps, an eighth of them Volume cells,
//!   in 192³ cells) at 3 000 cell centres of the three volume levels (cells of 2, 4 and 8 voxels),
//!   every face of every colour of [`FlatLight::ambient_cube`] (the shader's arithmetic, `f32`) is
//!   within **2⁻¹⁰ relative** of the unshadowed [`LightScene::ambient_cube`] (`f64`), plus 1e-4 of
//!   the largest value of the run (an `rgba16float` has an 11-bit significand): T13's bound. The
//!   cut agrees too: the groups it uses are the reference's at no fewer than **99.9 %** of the
//!   points (a gate decided at the last bit of an `f32` may differ). *Control:* a wrong cosine on
//!   the +x face (the normal turned 30°) exceeds the bound at some point.
//! - **The cap.** With the cap at six nodes the twin's `ε` is the reference's (doubled the same
//!   number of times) and the values agree to the same bound. *Control:* the cap off differs in the
//!   groups it uses.

use super::flat::{FlatLight, NODE_VECS};
use super::tests::{PITCH, Rng, build, params, random_lamps};
use super::*;

/// The unshadowed parameters.
fn bare() -> LightParams {
    LightParams { shadows: false, ..params() }
}

/// `levels`' cells: `(side in voxels, the cell, its centre in half-voxels)`.
fn cell_points(rng: &mut Rng, n: usize, span: i64) -> Vec<(i64, [i32; 3])> {
    (0..n)
        .map(|k| {
            let side = 2i64 << (k % 3);
            let cell = [0, 1, 2].map(|_| rng.between(0, span / side + 1));
            (side, cell.map(|i| ((2 * i + 1) * side) as i32))
        })
        .collect()
}

fn metres(ph: [i32; 3]) -> [f64; 3] {
    ph.map(|v| f64::from(v) * 0.5 * PITCH)
}

/// The words of `flat` that count faces of colour `c`, summed over its roots.
fn root_faces(flat: &FlatLight, c: usize) -> u64 {
    let [first, count] = flat.roots[c];
    (first..first + count).map(|g| u64::from(flat.nodes[g as usize * NODE_VECS + 8][1])).sum()
}

#[test]
fn the_layout_is_the_scene() {
    let b = build(random_lamps(21, 80, 192));
    let scene = b.scene(bare());
    let flat = scene.flatten();
    let mut sums = [0u64; 3];
    for (c, sum) in sums.iter_mut().enumerate() {
        // The faces of colour c, counted from the leaves of the scene.
        for &chunk in scene.chunks.keys() {
            *sum += (0..7).map(|l| scene.leaves_of(chunk, c, l).len() as u64).sum::<u64>();
        }
        assert_eq!(root_faces(&flat, c), *sum, "the roots hold every face of colour {c}");
        assert!(*sum > 100);
    }
    // A group's total is its children's, and a small group holds its faces.
    for g in 0..flat.nodes.len() / NODE_VECS {
        let w = |word: usize| flat.nodes[g * NODE_VECS + word / 4][word % 4];
        let (total, first_child, kids) = (w(33), w(39), w(43));
        if total == 0 {
            continue;
        }
        if total <= 4 {
            assert_eq!(w(35), total, "a leaf group holds its faces");
            assert_eq!(kids, 0);
        } else {
            let below: u32 =
                (first_child..first_child + kids).map(|k| flat.nodes[k as usize * NODE_VECS + 8][1]).sum();
            assert_eq!(below, total, "node {g}: its children's faces are its own");
        }
    }
    // Control: with a child dropped the identity fails somewhere.
    let mut cut = flat.clone();
    let victim = (0..cut.nodes.len() / NODE_VECS).find(|&g| cut.nodes[g * NODE_VECS + 10][3] > 1).unwrap();
    cut.nodes[victim * NODE_VECS + 10][3] -= 1;
    let (first_child, kids) = (cut.nodes[victim * NODE_VECS + 9][3], cut.nodes[victim * NODE_VECS + 10][3]);
    let below: u32 =
        (first_child..first_child + kids).map(|k| cut.nodes[k as usize * NODE_VECS + 8][1]).sum();
    assert_ne!(below, cut.nodes[victim * NODE_VECS + 8][1], "control: a lost child is seen");
}

/// The worst `|flat − ref| − 2⁻¹⁰ |ref|` over the points, as a fraction of the run's peak, and the
/// share of points whose groups used are the reference's.
fn compare(flat: &FlatLight, scene: &LightScene<'_>, points: &[(i64, [i32; 3])]) -> (f64, f64, f64) {
    let mut peak = 0.0f64;
    let mut pairs = Vec::new();
    let mut same = 0usize;
    for &(_, ph) in points {
        let want = scene.ambient_cube(metres(ph));
        let got = flat.ambient_cube(ph);
        for f in 0..6 {
            for c in 0..3 {
                peak = peak.max(want.faces[f][c]);
                pairs.push((want.faces[f][c], f64::from(got.faces[f][c])));
            }
        }
        // Stats.nodes sums the colours, as the twin's does.
        same += usize::from(want.stats.nodes == got.nodes);
    }
    // The largest relative error where the value is at least a thousandth of the peak (recorded).
    let rel = pairs
        .iter()
        .filter(|&&(want, _)| want > 1e-3 * peak)
        .map(|&(want, got)| (got - want).abs() / want)
        .fold(0.0, f64::max);
    let worst = pairs
        .iter()
        .map(|&(want, got)| ((got - want).abs() - want.abs() / 1024.0) / peak)
        .fold(f64::MIN, f64::max);
    (worst, same as f64 / points.len() as f64, rel)
}

#[test]
fn the_twin_is_within_two_to_the_minus_ten_of_the_reference() {
    let b = build(random_lamps(22, 80, 192));
    let scene = b.scene(bare());
    let flat = scene.flatten();
    let points = cell_points(&mut Rng(5), 3000, 192);
    let (worst, same, rel) = compare(&flat, &scene, &points);
    eprintln!(
        "flat: worst excess {worst:.3e} of the peak, largest relative error {rel:.3e}, the cut agrees at {same:.4} of the points"
    );
    assert!(worst <= 1e-4, "the twin leaves the bound by {worst:.3e} of the peak");
    assert!(same >= 0.999, "the cut agrees at only {same}");
    // Control: a wrong cosine on one face breaks the bound.
    let mut faulty = flat.clone();
    faulty.fault = 1;
    let (bad, _, _) = compare(&faulty, &scene, &points);
    assert!(bad > 1e-4, "control: the wrong cosine must break the bound, excess {bad:.3e}");
}

#[test]
fn the_cap_raises_epsilon_in_the_twin_as_in_the_reference() {
    let b = build(random_lamps(23, 80, 192));
    let small = LightParams { max_nodes: 6, ..bare() };
    let scene = b.scene(small);
    let flat = scene.flatten();
    let points = cell_points(&mut Rng(6), 300, 192);
    let (worst, _, _) = compare(&flat, &scene, &points);
    assert!(worst <= 1e-4, "capped: excess {worst:.3e}");
    let raised = points.iter().filter(|&&(_, ph)| flat.ambient_cube(ph).epsilon > 0.05 * 1.5).count();
    assert!(raised > 50, "the cap must raise epsilon at many points, did at {raised}");
    for &(_, ph) in points.iter().take(60) {
        let (want, got) =
            (scene.ambient_cube(metres(ph)).stats.epsilon, f64::from(flat.ambient_cube(ph).epsilon));
        assert!((want - got).abs() <= 1e-6 * want, "epsilon {got} against {want}");
    }
    // Control: the uncapped scene uses more nodes at those points.
    let free = b.scene(bare()).flatten();
    let used = |f: &FlatLight| points.iter().map(|&(_, ph)| u64::from(f.ambient_cube(ph).nodes)).sum::<u64>();
    assert!(used(&free) > used(&flat), "control: the cap off uses more nodes");
}
