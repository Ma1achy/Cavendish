//! The lattice moments' exits M1 (`docs/slices/S7.md` §3): exact, and free of order and of thread
//! count. The criteria were written before anything was measured:
//!
//! - **M1a.** For 40 `Sampled` trees (the 25 shapes of the voxel tests at a coarse pitch, ten of
//!   them again finer and with three samples a side, a shape at 1/96, an L of two cuboids and a
//!   body of three materials), `N` and the first, second and third moment numerators of every
//!   material equal an enumeration over every finest cell (each cell added on its own, by its own
//!   formula, not through the leaf's), as integers, with no tolerance.
//! - **M1b.** The same bits for 1,000 random leaf orders (fewer for the big trees, see
//!   [`orders_for`]) and for partial sums merged from 1, 2 and 8 threads, in either merge order.
//! - **M1c.** `build_with_unit` of a random half of a tree's leaves has the parent's `unit` bit for
//!   bit, and its lattice mass is `N_subset × unit` bit for bit.
//! - **Controls.** (1) `f64` partial sums merged per thread count differ in the last bits between
//!   1 and 8 threads for at least one of the 40 trees; (2) `build` of the same subset with its own
//!   mass shared out gives a `unit` that differs from the parent's in at least one tree; (3) a
//!   tree with one leaf's count changed by one no longer equals the enumeration of the original.
//! - **Jacobi.** For 200 seeded symmetric tensors: orthonormal right-handed axes, ascending
//!   moments, `QΛQᵀ` within 1e-14 of the tensor's scale, the same bits twice; an exactly diagonal
//!   tensor comes back as the identity frame; control: a transposed frame misses by more than 1e-3
//!   on a tensor with off-diagonal terms.

use super::lattice::{LatticeMoments, LatticeSums, MassProperties, MassSource, Principal};
use super::layers::{Layer, Mode, Whole, voxelise_layers};
use super::shape::{Cuboid, Shape, Shell, Sphere};
use super::tests::shapes;
use super::tree::{Leaf, VoxTree};
use super::{Budget, Grid, MAX_LEAVES, voxelise};
use crate::Vec3;

/// SplitMix64: a small deterministic generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

/// The 40 trees, from the 25 shapes at a coarse pitch up to a shape at 1/96 of a metre.
fn trees() -> Vec<(String, VoxTree)> {
    let mut out = Vec::new();
    // The 25 shapes M1a was written for: TASK-S6-06 later added its profile solids (extruded, lathe,
    // swept) to the shared list, which are left out here so the criterion stays as written.
    let all: Vec<_> = shapes(Vec3::ZERO)
        .into_iter()
        .filter(|(n, _)| !["extruded", "lathe", "swept"].iter().any(|p| n.starts_with(p)))
        .collect();
    assert_eq!(all.len(), 25);
    for (name, shape) in &all {
        let grid = Grid::around(shape.bounds(), 1.05 / 20.0, 2).unwrap();
        out.push((format!("{name} 20"), voxelise(shape.as_ref(), &grid, 37.5, 0).unwrap()));
    }
    for (name, shape) in all.iter().take(10) {
        let grid = Grid::around(shape.bounds(), 1.05 / 48.0, 3).unwrap();
        out.push((format!("{name} 48 k3"), voxelise(shape.as_ref(), &grid, 11.0, 0).unwrap()));
    }
    for (name, shape) in
        all.iter().filter(|(n, _)| ["sphere", "icosahedron mesh", "cylinder 2"].contains(&n.as_str()))
    {
        let grid = Grid::around(shape.bounds(), 1.05 / 96.0, 2).unwrap();
        out.push((format!("{name} 96"), voxelise(shape.as_ref(), &grid, 3.0, 0).unwrap()));
    }
    out.push(("L".into(), layered(&[([0, 0, 0], [37, 21, 13], 0), ([0, 21, 0], [13, 23, 13], 0)])));
    out.push((
        "three materials".into(),
        layered(&[
            ([0, 0, 0], [37, 21, 13], 0),
            ([37, 0, 0], [19, 21, 13], 1),
            ([0, 21, 0], [29, 17, 13], 2),
        ]),
    ));
    assert_eq!(out.len(), 40);
    out
}

/// A body of cell-aligned cuboids on a grid of 1/64 m, added in order: `(first cell, cells across,
/// material)`. Every edge is on a cell face, so no cell is shared by two materials. The densities
/// are 800, 2700 and 7800 kg/m³.
fn layered(boxes: &[([i32; 3], [i32; 3], u8)]) -> VoxTree {
    let metres = |c: [i32; 3]| Vec3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2])) * (1.0 / 64.0);
    let solids: Vec<Cuboid> = boxes
        .iter()
        .map(|&(lo, size, _)| Cuboid { centre: metres(lo) + metres(size) * 0.5, half: metres(size) * 0.5 })
        .collect();
    let wholes: Vec<Whole> = solids.iter().map(|s| Whole(s as &dyn Shape)).collect();
    let layers: Vec<Layer> =
        wholes.iter().zip(boxes).map(|(w, b)| Layer { region: w, material: b.2, mode: Mode::Add }).collect();
    let mut bounds = solids[0].bounds();
    for s in &solids[1..] {
        bounds = bounds.union(&s.bounds());
    }
    let grid = Grid::around(bounds, 1.0 / 64.0, 2).unwrap();
    voxelise_layers(&layers, &grid, &[800.0, 2700.0, 7800.0], Budget::DEFAULT).unwrap()
}

/// The sums by enumeration: every finest cell of every leaf added on its own, as a cube of one
/// cell (side 1), per material. Shares nothing with [`LatticeSums::add_leaf`] but the definition.
fn enumerated(tree: &VoxTree) -> Vec<(u8, LatticeSums)> {
    let mut out: Vec<(u8, LatticeSums)> = Vec::new();
    for leaf in &tree.leaves {
        let at = out.iter().position(|(m, _)| *m == leaf.material).unwrap_or_else(|| {
            out.push((leaf.material, LatticeSums::ZERO));
            out.len() - 1
        });
        let [x0, y0, z0] = tree.leaf_corner(leaf);
        let side = 1u32 << leaf.level;
        let s = &mut out[at].1;
        let n = i128::from(leaf.count);
        for x in x0..x0 + side {
            for y in y0..y0 + side {
                for z in z0..z0 + side {
                    let c = [2 * i128::from(x) + 1, 2 * i128::from(y) + 1, 2 * i128::from(z) + 1];
                    s.n += n;
                    for a in 0..3 {
                        s.first[a] += n * c[a];
                    }
                    // A cell of side one cell is two half cells: its variance there is 4/12 = 1/3,
                    // so three times the second moment is 3 n c c + n for a = b.
                    for (i, (a, b)) in
                        [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)].into_iter().enumerate()
                    {
                        s.second3[i] += 3 * n * c[a] * c[b] + if a == b { n } else { 0 };
                    }
                    for (i, (a, b, d)) in [
                        (0, 0, 0),
                        (1, 1, 1),
                        (2, 2, 2),
                        (0, 0, 1),
                        (0, 0, 2),
                        (0, 1, 1),
                        (1, 1, 2),
                        (0, 2, 2),
                        (1, 2, 2),
                        (0, 1, 2),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let same = |p: usize, q: usize| i128::from(p == q);
                        s.third3[i] += 3 * n * c[a] * c[b] * c[d]
                            + n * (same(a, b) * c[d] + same(a, d) * c[b] + same(b, d) * c[a]);
                    }
                }
            }
        }
    }
    out.sort_by_key(|(m, _)| *m);
    out
}

/// How many random leaf orders to try for a tree of `leaves` leaves: 1,000 for the small ones,
/// fewer as the cost (orders × leaves) passes two million leaf additions.
fn orders_for(leaves: usize) -> usize {
    (2_000_000 / leaves.max(1)).clamp(3, 1000)
}

/// The sums of `leaves` split into `threads` runs added on their own threads, merged in run order
/// or in the reverse.
fn threaded(leaves: &[Leaf], threads: usize, reverse: bool) -> LatticeSums {
    let run = leaves.len().div_ceil(threads).max(1);
    let mut parts: Vec<LatticeSums> = std::thread::scope(|scope| {
        let handles: Vec<_> = leaves.chunks(run).map(|c| scope.spawn(|| LatticeSums::of_leaves(c))).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    if reverse {
        parts.reverse();
    }
    parts.into_iter().fold(LatticeSums::ZERO, |sum, p| sum + p)
}

/// An `f64` stand-in for a sum a careless engine would make: each leaf's mass times its centre,
/// added in `threads` runs and merged.
fn float_sum(tree: &VoxTree, threads: usize) -> f64 {
    let weight = |leaf: &Leaf| {
        let [x, y, z] = tree.leaf_corner(leaf);
        leaf.samples() as f64
            * 0.1_f64.sqrt()
            * (f64::from(x) + 0.37 * f64::from(y) + 0.11 * f64::from(z) + 0.5)
    };
    let run = tree.leaves.len().div_ceil(threads).max(1);
    tree.leaves.chunks(run).map(|c| c.iter().map(weight).sum::<f64>()).sum()
}

/// M1a, M1b and M1c for one tree. Returns whether `build` of the subset with its own mass changed
/// the unit, and whether the `f64` sums differ between 1 and 8 threads.
fn check_tree(name: &str, tree: &VoxTree, rng: &mut Rng) -> (bool, bool) {
    let lattice = LatticeMoments::of(tree).unwrap();
    // M1a: the enumeration, exactly.
    let want = enumerated(tree);
    assert_eq!(lattice.materials.len(), want.len(), "{name}");
    for (got, (material, sums)) in lattice.materials.iter().zip(&want) {
        assert_eq!((got.material, got.sums), (*material, *sums), "{name}: material {material}");
    }
    let total = lattice.total();
    assert_eq!(total.n, i128::from(tree.samples), "{name}: N is the tree's samples");
    // M1b: any order, any threads.
    let mut leaves = tree.leaves.clone();
    for _ in 0..orders_for(leaves.len()) {
        rng.shuffle(&mut leaves);
        assert_eq!(LatticeSums::of_leaves(&leaves), total, "{name}: a leaf order changed the sums");
    }
    for threads in [1, 2, 8] {
        for reverse in [false, true] {
            assert_eq!(
                threaded(&leaves, threads, reverse),
                total,
                "{name}: {threads} threads, reversed {reverse}"
            );
        }
    }
    // M1c: a subset keeps the parent's unit and weighs N × unit.
    let mut unit_changed = false;
    if tree.units.is_empty() {
        let keep: Vec<bool> = tree.leaves.iter().map(|_| rng.next() & 1 == 0).collect();
        let subset: Vec<Leaf> = tree.leaves.iter().zip(&keep).filter(|p| *p.1).map(|p| *p.0).collect();
        if !subset.is_empty() {
            let part = VoxTree::build_with_unit(tree.grid, subset.clone(), tree.unit).unwrap();
            assert_eq!(part.unit.to_bits(), tree.unit.to_bits(), "{name}");
            let sums = LatticeMoments::of(&part).unwrap();
            let n = sums.samples();
            assert_eq!(n, i128::from(part.samples), "{name}");
            let mass = sums.mass_properties().mass;
            assert_eq!(
                mass.to_bits(),
                (n as f64 * tree.unit).to_bits(),
                "{name}: the subset weighs N × unit"
            );
            assert!((part.body().mass - mass).abs() <= 1e-13 * mass, "{name}: the f64 moments agree");
            // The parent's pieces add up: the subset and the rest have the parent's sums.
            let rest: Vec<Leaf> = tree.leaves.iter().zip(&keep).filter(|p| !*p.1).map(|p| *p.0).collect();
            assert_eq!(LatticeSums::of_leaves(&subset) + LatticeSums::of_leaves(&rest), total, "{name}");
            // Control: sharing the subset's own mass out again gives another unit, in the last bits.
            let again = VoxTree::build(tree.grid, subset, mass).unwrap();
            unit_changed = again.unit.to_bits() != tree.unit.to_bits();
        }
    }
    // Control: the oracle sees a leaf's count change.
    let mut broken = tree.clone();
    let l = &mut broken.leaves[0];
    l.count = if l.count == 1 { 2 } else { l.count - 1 };
    assert_ne!(
        LatticeMoments::of(&broken).unwrap().materials.iter().map(|m| m.sums).collect::<Vec<_>>(),
        want.iter().map(|(_, s)| *s).collect::<Vec<_>>(),
        "{name}"
    );
    let f_differs = float_sum(tree, 1).to_bits() != float_sum(tree, 8).to_bits();
    (unit_changed, f_differs)
}

#[test]
fn lattice_moments_are_exact_and_order_free() {
    let mut rng = Rng(11);
    let (mut unit_changed, mut f_differs) = (0, 0);
    let trees = trees();
    let sizes: Vec<usize> = trees.iter().map(|(_, t)| t.leaves.len()).collect();
    assert!(sizes.iter().all(|&n| n >= 100), "10² leaves at least: {sizes:?}");
    assert!(sizes.iter().any(|&n| n > 30_000), "one big tree at least: {sizes:?}");
    for (name, tree) in &trees {
        let (u, f) = check_tree(name, tree, &mut rng);
        unit_changed += usize::from(u);
        f_differs += usize::from(f);
    }
    // Controls: the property is not trivial.
    assert!(f_differs >= 1, "f64 sums merged by thread count never differed: the control is not live");
    assert!(unit_changed >= 1, "M_c/Σ samples never changed a unit: the control is not live");
}

#[test]
fn slow_lattice_moments_of_a_million_leaves() {
    // A shell 1.5 cells thick at 1/500 m: about as many leaves as cells, so the enumeration over
    // every finest cell is affordable.
    let shell = Shell { centre: Vec3::ZERO, outer: 0.5, inner: 0.497 };
    let grid = Grid::around(shell.bounds(), 1.0 / 500.0, 1).unwrap();
    let tree = voxelise(&shell, &grid, 9.0, 0).unwrap();
    assert!(tree.leaves.len() > 800_000 && tree.leaves.len() < MAX_LEAVES, "{}", tree.leaves.len());
    check_tree("shell 500", &tree, &mut Rng(5));
    // Recorded, not asserted (§5 of the brief): the build time of the sums per million leaves.
    for threads in [1, 8] {
        let start = std::time::Instant::now();
        let sums = threaded(&tree.leaves, threads, false);
        let per_million = start.elapsed().as_secs_f64() * 1e6 / tree.leaves.len() as f64;
        println!("lattice sums, {threads} thread(s): {per_million:.3} s per million leaves (N = {})", sums.n);
    }
}

#[test]
fn the_sums_need_trees_of_counts() {
    // A tree with shared cells is refused in words, and its mass properties come from the f64 path.
    let tree = layered(&[([0, 0, 0], [16, 16, 16], 0)]);
    assert!(LatticeMoments::of(&tree).is_ok());
    let mut shared = tree.clone();
    shared.mixed.push(super::tree::MixedCell { key: shared.leaves[0].key, mass: 1.0 });
    let refused = LatticeMoments::of(&shared).unwrap_err();
    assert!(refused.0.contains("cut cells or shared cells"), "{refused}");
    assert_eq!(MassProperties::of_tree(&tree).source, MassSource::Lattice);
    assert_eq!(MassProperties::of_tree(&shared).source, MassSource::Moments);
}

#[test]
fn build_with_unit_refuses_what_is_not_a_unit() {
    let grid = Grid::around(Cuboid { centre: Vec3::ZERO, half: Vec3::new(0.5, 0.5, 0.5) }.bounds(), 0.25, 1)
        .unwrap();
    let leaf = Leaf { key: 0, level: 0, count: 1, material: 0 };
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(VoxTree::build_with_unit(grid, vec![leaf], bad).is_err(), "{bad}");
    }
    let tree = VoxTree::build_with_unit(grid, vec![leaf], 0.5).unwrap();
    assert_eq!((tree.unit, tree.samples), (0.5, 1));
    // `build` is `build_with_unit` with the mass over the samples.
    let leaves = vec![leaf, Leaf { key: 8, level: 0, count: 1, material: 0 }];
    let a = VoxTree::build(grid, leaves.clone(), 3.0).unwrap();
    let b = VoxTree::build_with_unit(grid, leaves, 3.0 / 2.0).unwrap();
    assert_eq!(a, b);
}

/// A symmetric tensor `[xx, yy, zz, xy, xz, yz]` with a random frame and spread of moments.
fn random_tensor(rng: &mut Rng) -> [f64; 6] {
    let m = [0.1 + rng.unit(), 0.1 + 3.0 * rng.unit(), 0.1 + 10.0 * rng.unit()];
    let axis = Vec3::new(rng.unit() - 0.5, rng.unit() - 0.5, rng.unit() - 0.5);
    let q = crate::Quat::from_axis_angle(axis, 6.0 * rng.unit()).to_matrix();
    let entry = |a: usize, b: usize| (0..3).map(|k| q[a][k] * m[k] * q[b][k]).sum::<f64>();
    [entry(0, 0), entry(1, 1), entry(2, 2), entry(0, 1), entry(0, 2), entry(1, 2)]
}

#[test]
fn the_principal_frame_is_a_right_handed_ascending_eigenbasis() {
    let mut rng = Rng(3);
    for _ in 0..200 {
        let t = random_tensor(&mut rng);
        let p = Principal::of(t);
        assert_eq!(p, Principal::of(t), "the same bits twice");
        assert!(p.moments[0] <= p.moments[1] && p.moments[1] <= p.moments[2], "{:?}", p.moments);
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot(p.axes[i], p.axes[j]) - want).abs() <= 1e-14);
            }
        }
        let (x, y, z) = (p.axes[0], p.axes[1], p.axes[2]);
        let cross = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        assert!(dot(cross, z) > 1.0 - 1e-14, "right-handed");
        let back = p.tensor();
        let scale = t[0].max(t[1]).max(t[2]);
        for i in 0..6 {
            assert!((back[i] - t[i]).abs() <= 1e-14 * scale, "{i}: {} vs {}", back[i], t[i]);
        }
        // The quaternion is the matrix.
        let q = p.rotation().to_matrix();
        let m = p.matrix();
        for i in 0..3 {
            for j in 0..3 {
                assert!((q[i][j] - m[i][j]).abs() <= 1e-14);
            }
        }
        // Control: the transposed frame is another tensor.
        let tr = Principal {
            axes: [[m[0][0], m[0][1], m[0][2]], [m[1][0], m[1][1], m[1][2]], [m[2][0], m[2][1], m[2][2]]],
            ..p
        };
        let off = tr.tensor();
        let miss = (0..6).map(|i| (off[i] - t[i]).abs()).fold(0.0, f64::max);
        assert!(miss > 1e-3 * scale || (t[3].abs() + t[4].abs() + t[5].abs()) < 1e-3, "{miss}");
    }
    // An exactly diagonal tensor keeps the identity frame, whatever its ties.
    for t in [[2.0, 2.0, 2.0, 0.0, 0.0, 0.0], [3.0, 1.0, 2.0, 0.0, 0.0, 0.0]] {
        let p = Principal::of(t);
        let mut sorted = [t[0], t[1], t[2]];
        sorted.sort_by(f64::total_cmp);
        assert_eq!(p.moments, sorted);
    }
    assert_eq!(
        Principal::of([2.0, 2.0, 2.0, 0.0, 0.0, 0.0]).axes,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    );
}

/// Exact sums about another point, against a brute-force sum over every cell with the point
/// subtracted first: first, second and third moments.
#[test]
fn the_sums_about_a_point_are_the_sums_of_the_shifted_cells() {
    let sphere = Sphere { centre: Vec3::ZERO, radius: 0.5 };
    let grid = Grid::around(sphere.bounds(), 1.0 / 12.0, 2).unwrap();
    let tree = voxelise(&sphere, &grid, 5.0, 0).unwrap();
    let sums = LatticeSums::of_leaves(&tree.leaves);
    let origin = [7i128, -3, 12];
    let mut want = LatticeSums::ZERO;
    for leaf in &tree.leaves {
        let [x0, y0, z0] = tree.leaf_corner(leaf);
        let side = 1u32 << leaf.level;
        let n = i128::from(leaf.count);
        for x in x0..x0 + side {
            for y in y0..y0 + side {
                for z in z0..z0 + side {
                    let c = [0, 1, 2].map(|a| 2 * i128::from([x, y, z][a]) + 1 - origin[a]);
                    want.n += n;
                    for a in 0..3 {
                        want.first[a] += n * c[a];
                    }
                    for (i, (a, b)) in
                        [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)].into_iter().enumerate()
                    {
                        want.second3[i] += 3 * n * c[a] * c[b] + if a == b { n } else { 0 };
                    }
                    for (i, (a, b, d)) in super::tree::THIRD.iter().copied().enumerate() {
                        let same = |p: usize, q: usize| i128::from(p == q);
                        want.third3[i] += 3 * n * c[a] * c[b] * c[d]
                            + n * (same(a, b) * c[d] + same(a, d) * c[b] + same(b, d) * c[a]);
                    }
                }
            }
        }
    }
    assert_eq!(sums.about(origin), want);
    // Controls: another point, or none, is another set of sums; moving there and back is the identity.
    assert_ne!(sums.about([7, -3, 13]), want);
    assert_ne!(sums, want);
    assert_eq!(sums.about(origin).about([-7, 3, -12]), sums);
}

#[test]
fn build_with_unit_refuses_a_mass_that_overflows() {
    let grid = Grid::around(Cuboid { centre: Vec3::ZERO, half: Vec3::new(0.5, 0.5, 0.5) }.bounds(), 0.25, 1)
        .unwrap();
    let leaves = vec![
        Leaf { key: 0, level: 0, count: 1, material: 0 },
        Leaf { key: 8, level: 0, count: 1, material: 0 },
    ];
    let refused = VoxTree::build_with_unit(grid, leaves.clone(), 1e308).unwrap_err();
    assert!(refused.0.contains("not a finite mass"), "{refused}");
    // Control: a unit that does not overflow is taken.
    assert!(VoxTree::build_with_unit(grid, leaves, 1e300).is_ok());
}
