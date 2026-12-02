//! The profile solids against what is known of them (TASK-S6-06): the profile's moments against a
//! brute-force grid, its refusals in words, and each solid's closed forms against its own voxels.
//! The leaf-for-leaf comparisons with `Cuboid` and `Cylinder` are in `cav-sim`'s
//! `profiles_are_their_solids`, which runs them through a scene.

use super::super::shape::{Cover, Cuboid, Cylinder, Shape};
use super::super::{Aabb, Grid, voxelise};
use super::*;
use crate::Vec3;

/// An L: a 0.6 m square with the upper right quarter (0.3 m square) missing, about its middle.
fn ell() -> Outline {
    Outline::Polygon(vec![[-0.3, -0.3], [0.3, -0.3], [0.3, 0.0], [0.0, 0.0], [0.0, 0.3], [-0.3, 0.3]])
}

/// The integral of `x^i y^j` over the profile by midpoint cells of `n × n` over its box.
fn by_grid(p: &Profile, i: i32, j: i32, n: usize) -> f64 {
    let (lo, hi) = p.bounds();
    let (dx, dy) = ((hi[0] - lo[0]) / n as f64, (hi[1] - lo[1]) / n as f64);
    let mut sum = 0.0;
    for a in 0..n {
        for b in 0..n {
            let (x, y) = (lo[0] + (a as f64 + 0.5) * dx, lo[1] + (b as f64 + 0.5) * dy);
            if p.contains([x, y]) {
                sum += x.powi(i) * y.powi(j) * dx * dy;
            }
        }
    }
    sum
}

#[test]
fn a_profile_s_moments_are_its_area_integrals() {
    let profiles = [
        Profile::new(ell(), vec![]).unwrap(),
        Profile::new(Outline::circle([0.1, -0.05], 0.25), vec![]).unwrap(),
        Profile::new(Outline::rectangle([0.0, 0.1], [0.4, 0.2], 0.1), vec![]).unwrap(),
        Profile::new(
            Outline::rectangle([0.0, 0.0], [0.5, 0.4], 0.05),
            vec![
                Outline::circle([0.1, 0.0], 0.15),
                Outline::Polygon(vec![[-0.4, -0.2], [-0.2, -0.2], [-0.3, 0.1]]),
            ],
        )
        .unwrap(),
    ];
    for (k, p) in profiles.iter().enumerate() {
        let m = p.moments();
        for (i, j) in [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)] {
            let want = by_grid(p, i, j, 1600);
            // The grid's own error is about the boundary cells: one cell wide, 1e-3 of the box.
            let scale = by_grid(p, 0, 0, 1600) * 0.6f64.powi(i + j);
            assert!(
                (m[i as usize][j as usize] - want).abs() < 4e-3 * scale,
                "profile {k} m{i}{j}: {} against {want}",
                m[i as usize][j as usize]
            );
        }
        // Control: a table with the holes forgotten differs, where the profile has holes.
        if k == 3 {
            let no_holes = Profile::new(Outline::rectangle([0.0, 0.0], [0.5, 0.4], 0.05), vec![]).unwrap();
            assert!((no_holes.area() - p.area()).abs() > 0.05, "the holes take area");
        }
    }
    // Closed forms: a circle, and the L.
    let c = Profile::new(Outline::circle([0.0, 0.0], 0.25), vec![]).unwrap();
    let pi = std::f64::consts::PI;
    assert!((c.moments()[0][0] - pi * 0.0625).abs() < 1e-15);
    assert!((c.moments()[2][0] - pi * 0.25f64.powi(4) / 4.0).abs() < 1e-15);
    let l = Profile::new(ell(), vec![]).unwrap();
    assert!((l.area() - 0.27).abs() < 1e-15);
}

#[test]
fn a_bad_profile_is_refused_in_words() {
    let refused = |outer: Outline, holes: Vec<Outline>| Profile::new(outer, holes).unwrap_err().0;
    let square = || Outline::Polygon(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    // Open: a line is not an area.
    let m = refused(Outline::Polygon(vec![[0.0, 0.0], [1.0, 0.0]]), vec![]);
    assert!(m.contains("open") && m.contains("at least 3"), "{m}");
    // The last corner repeating the first.
    let m = refused(Outline::Polygon(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]), vec![]);
    assert!(m.contains("repeats the first"), "{m}");
    // Zero area.
    let m = refused(Outline::Polygon(vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), vec![]);
    assert!(m.contains("zero area"), "{m}");
    // A bow tie crosses itself, and says which edges.
    let m = refused(Outline::Polygon(vec![[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]), vec![]);
    assert!(m.contains("crosses itself") && m.contains("edges 0 and 2"), "{m}");
    // A spike folding back along an edge.
    let m = refused(Outline::Polygon(vec![[0.0, 0.0], [1.0, 0.0], [0.5, 0.0], [0.5, 1.0]]), vec![]);
    assert!(m.contains("fold") || m.contains("crosses"), "{m}");
    // A radius that is not positive, a corner larger than half a side.
    assert!(refused(Outline::circle([0.0, 0.0], 0.0), vec![]).contains("above 0"));
    assert!(
        refused(Outline::rectangle([0.0, 0.0], [0.2, 0.2], 0.3), vec![]).contains("more than half a side")
    );
    // Holes: outside, touching, overlapping each other, nested.
    let m = refused(square(), vec![Outline::circle([3.0, 3.0], 0.1)]);
    assert!(m.contains("hole 1") && m.contains("outside"), "{m}");
    let m = refused(square(), vec![Outline::circle([0.1, 0.5], 0.1)]);
    assert!(m.contains("touches"), "{m}");
    let m = refused(square(), vec![Outline::circle([0.4, 0.5], 0.1), Outline::circle([0.55, 0.5], 0.1)]);
    assert!(m.contains("hole 2") && m.contains("hole 1"), "{m}");
    let m = refused(square(), vec![Outline::circle([0.5, 0.5], 0.3), Outline::circle([0.5, 0.5], 0.1)]);
    assert!(m.contains("inside"), "{m}");
    // The control: the same square with one good hole is accepted.
    assert!(Profile::new(square(), vec![Outline::circle([0.5, 0.5], 0.2)]).is_ok());
}

#[test]
fn a_catmull_rom_curve_passes_through_its_points_and_closes() {
    let pts = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let poly = catmull_rom(&pts, 16, true);
    assert_eq!(poly.len(), 64);
    for (i, p) in pts.iter().enumerate() {
        assert_eq!(poly[16 * i], *p);
    }
    let profile = Profile::new(Outline::Polygon(poly), vec![]).unwrap();
    // A smooth blob through the square's corners: it bulges past the square, by a third here.
    assert!(profile.area() > 1.0 && profile.area() < 1.5, "{}", profile.area());
    let open = catmull_rom(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]], 8, false);
    assert_eq!(open.len(), 17);
    assert_eq!(open[16], [2.0, 1.0, 0.0]);
}

/// The leaves of `shape` on a grid of `pitch` about `bounds` widened by two cells.
fn leaves(shape: &dyn Shape, pitch: f64, k: u8) -> (super::super::VoxTree, Grid) {
    let b = shape.bounds();
    let pad = Vec3::new(2.0 * pitch, 2.0 * pitch, 2.0 * pitch);
    let grid = Grid::around(Aabb::new(b.lo - pad, b.hi + pad), pitch, k).unwrap();
    (voxelise(shape, &grid, 1.0, 0).unwrap(), grid)
}

#[test]
fn an_extruded_square_is_the_cuboid_leaf_for_leaf() {
    let square = Profile::new(Outline::rectangle([0.0, 0.0], [0.3, 0.3], 0.0), vec![]).unwrap();
    let extruded = Extruded { profile: square, axis: 2, half_height: 0.4 };
    let cuboid = Cuboid { centre: Vec3::ZERO, half: Vec3::new(0.3, 0.3, 0.4) };
    for pitch in [0.05, 0.0333, 0.021] {
        let (a, grid_a) = leaves(&extruded, pitch, 4);
        let (b, grid_b) = leaves(&cuboid, pitch, 4);
        assert_eq!(grid_a, grid_b);
        assert_eq!(a.leaves, b.leaves, "pitch {pitch}");
    }
    // Control: a rectangle 1 mm wider has other leaves.
    let wider = Profile::new(Outline::rectangle([0.0, 0.0], [0.301, 0.3], 0.0), vec![]).unwrap();
    let wide = Extruded { profile: wider, axis: 2, half_height: 0.4 };
    let (a, _) = leaves(&wide, 0.05, 4);
    let (b, _) = leaves(&cuboid, 0.05, 4);
    assert_ne!(a.leaves, b.leaves);
}

#[test]
fn a_lathe_of_a_rectangle_is_the_cylinder_but_for_the_surface_cells_listed() {
    let rect = Profile::new(Outline::Polygon(vec![[0.0, -0.5], [0.3, -0.5], [0.3, 0.5], [0.0, 0.5]]), vec![])
        .unwrap();
    for axis in 0..3 {
        let lathe = Lathe::new(rect.clone(), axis, 1.0).unwrap();
        let cylinder = Cylinder { centre: Vec3::ZERO, radius: 0.3, half_length: 0.5, axis };
        for pitch in [0.05, 0.0333, 0.021] {
            let (a, ga) = leaves(&lathe, pitch, 4);
            let (b, gb) = leaves(&cylinder, pitch, 4);
            assert_eq!(ga, gb);
            // The two inside tests agree except where ρ² and (√ρ²)² round differently: the same
            // leaves apart from a cell whose sample lies exactly on the cylinder's wall. List them.
            let differing: Vec<_> = a.leaves.iter().filter(|l| !b.leaves.contains(l)).collect();
            assert!(differing.len() <= 4, "axis {axis}, pitch {pitch}: {differing:?}");
            assert!(a.leaves.len().abs_diff(b.leaves.len()) <= 4);
        }
    }
}

#[test]
fn a_lathe_s_closed_forms_are_pappus_s_and_the_voxels_agree() {
    // A circle of radius a = 0.2 about (0.5, 0.1): the torus, V = 2π² R a², about any axis.
    let a = 0.2;
    let profile = Profile::new(Outline::circle([0.5, 0.1], a), vec![]).unwrap();
    let want = 2.0 * std::f64::consts::PI.powi(2) * 0.5 * a * a;
    for axis in 0..3 {
        let lathe = Lathe::new(profile.clone(), axis, 1.0).unwrap();
        assert!((lathe.volume() - want).abs() < 1e-14, "closed form: {} against {want}", lathe.volume());
        let mut c = [0.0; 3];
        c[axis] = 0.1;
        assert!((lathe.centroid() - Vec3::from_array(c)).length() < 1e-14);
        let (tree, grid) = leaves(&lathe, a / 16.0, 2);
        let volume = tree.samples as f64 / f64::from(grid.samples_per_cell()) * (a / 16.0).powi(3);
        assert!((volume / want - 1.0).abs() < 5e-3, "axis {axis}: {volume} against {want}");
    }
    // Control: Pappus with the centroid's distance from the other axis (0.1, not 0.5) is 5× lighter.
    let wrong = 2.0 * std::f64::consts::PI.powi(2) * 0.1 * a * a;
    assert!((Lathe::new(profile, 2, 1.0).unwrap().volume() / wrong - 1.0).abs() > 1.0);
}

#[test]
fn a_lathe_wedge_weighs_its_share_and_its_cover_is_conservative() {
    let rect = Profile::new(Outline::Polygon(vec![[0.1, -0.3], [0.4, -0.3], [0.4, 0.3], [0.1, 0.3]]), vec![])
        .unwrap();
    let full = Lathe::new(rect.clone(), 2, 1.0).unwrap().volume();
    for turns in [0.125, 0.25, 0.5, 0.75, 0.9] {
        let wedge = Lathe::new(rect.clone(), 2, turns).unwrap();
        assert!((wedge.volume() / full - turns).abs() < 1e-15, "turns {turns}");
        // The centroid of the wedge matches its voxels' centre of mass.
        let (tree, _) = leaves(&wedge, 0.02, 2);
        let body = tree.body();
        let c = wedge.centroid();
        assert!((body.centre - c).length() < 2e-3, "turns {turns}: {:?} against {c:?}", body.centre);
        // Conservativeness on a lattice of boxes.
        let b = wedge.bounds();
        let n = 9;
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let at = |t: usize, lo: f64, hi: f64| lo + (hi - lo) * t as f64 / n as f64;
                    let lo = Vec3::new(
                        at(i, b.lo.x - 0.1, b.hi.x),
                        at(j, b.lo.y - 0.1, b.hi.y),
                        at(k, b.lo.z - 0.1, b.hi.z),
                    );
                    let boxed = Aabb::new(lo, lo + Vec3::new(0.09, 0.07, 0.11));
                    let cover = wedge.cover(&boxed);
                    let mut any = false;
                    let mut all = true;
                    for s in 0..6 {
                        for t in 0..6 {
                            for u in 0..6 {
                                let d = boxed.hi - boxed.lo;
                                let p = boxed.lo
                                    + Vec3::new(
                                        d.x * s as f64 / 5.0,
                                        d.y * t as f64 / 5.0,
                                        d.z * u as f64 / 5.0,
                                    );
                                if wedge.contains(p) {
                                    any = true;
                                } else {
                                    all = false;
                                }
                            }
                        }
                    }
                    assert!(cover != Cover::Inside || all, "turns {turns}: Inside but a point is out");
                    assert!(cover != Cover::Outside || !any, "turns {turns}: Outside but a point is in");
                }
            }
        }
    }
    assert!(Lathe::new(rect, 2, 0.0).is_err());
    let across = Profile::new(Outline::circle([0.0, 0.0], 0.2), vec![]).unwrap();
    let m = Lathe::new(across, 2, 1.0).unwrap_err().0;
    assert!(m.contains("wrong side of the axis"), "{m}");
}

#[test]
fn a_swept_circle_on_a_straight_path_is_the_cylinder_leaf_for_leaf() {
    let circle = Profile::new(Outline::circle([0.0, 0.0], 0.3), vec![]).unwrap();
    for (axis, to) in
        [(2, Vec3::new(0.0, 0.0, 0.5)), (0, Vec3::new(0.5, 0.0, 0.0)), (1, Vec3::new(0.0, 0.5, 0.0))]
    {
        let swept = Swept::new(circle.clone(), &[to * -1.0, to]).unwrap();
        let cylinder = Cylinder { centre: Vec3::ZERO, radius: 0.3, half_length: 0.5, axis };
        for pitch in [0.05, 0.0333, 0.021] {
            let (a, ga) = leaves(&swept, pitch, 4);
            let (b, gb) = leaves(&cylinder, pitch, 4);
            assert_eq!(ga, gb);
            assert_eq!(a.leaves, b.leaves, "axis {axis}, pitch {pitch}");
        }
        // Closed forms.
        assert!((swept.volume() - cylinder.volume()).abs() < 1e-14);
        let (s, c) = (swept.second_moments(), cylinder.second_moments());
        for i in 0..6 {
            assert!((s[i] - c[i]).abs() < 1e-14, "{s:?} against {c:?}");
        }
    }
}

#[test]
fn the_two_sides_of_a_mitre_agree() {
    // A path with a bend: a point on the mitre plane has the same profile coordinates from both
    // segments.
    let bent = [Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.7, 0.2, 0.7)];
    let p = Profile::new(Outline::rectangle([0.05, 0.02], [0.1, 0.06], 0.0), vec![]).unwrap();
    let s = Swept::new(p, &bent).unwrap();
    let (f0, f1) = (s.frames()[0], s.frames()[1]);
    let mitre = ((bent[1] - bent[0]).normalised() + (bent[2] - bent[1]).normalised()).normalised();
    // Two in-plane directions of the mitre plane.
    let a = mitre.cross(Vec3::new(0.3, 0.9, 0.1)).normalised();
    let b = mitre.cross(a);
    for (x, y) in [(0.1, 0.0), (0.0, 0.1), (0.05, -0.07)] {
        let q = bent[1] + a * x + b * y;
        let d0 = q - bent[1];
        let (c0, c1) = ([d0.dot(f0.0), d0.dot(f0.1)], [d0.dot(f1.0), d0.dot(f1.1)]);
        // The same coordinates, since the frames are one transported into the other.
        assert!((c0[0] - c1[0]).abs() < 1e-14 && (c0[1] - c1[1]).abs() < 1e-14, "{c0:?} {c1:?}");
    }
}

#[test]
fn a_swept_solid_s_closed_forms_are_its_voxels() {
    // An offset rectangle (so the bend's linear term matters) swept round two bends.
    let path = [
        Vec3::new(-0.8, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.5, 0.0, 0.4),
        Vec3::new(0.5, 0.6, 0.9),
    ];
    let p = Profile::new(Outline::rectangle([0.05, 0.03], [0.07, 0.05], 0.0), vec![]).unwrap();
    let s = Swept::new(p.clone(), &path).unwrap();
    let (tree, grid) = leaves(&s, 0.012, 3);
    let k3 = f64::from(grid.samples_per_cell());
    let volume = tree.samples as f64 / k3 * 0.012f64.powi(3);
    assert!((volume / s.volume() - 1.0).abs() < 4e-3, "{volume} against {}", s.volume());
    let centre = tree.body().centre;
    assert!((centre - s.centroid()).length() < 1e-3, "{centre:?} against {:?}", s.centroid());
    // The centred profile has volume A × length; the offset one does not: the linear term is real.
    let length: f64 = path.windows(2).map(|w| (w[1] - w[0]).length()).sum();
    let centred =
        Swept::new(Profile::new(Outline::rectangle([0.0, 0.0], [0.07, 0.05], 0.0), vec![]).unwrap(), &path)
            .unwrap();
    assert!((centred.volume() - 0.07 * 0.05 * 4.0 * length).abs() < 1e-14);
    assert!((s.volume() - 0.07 * 0.05 * 4.0 * length).abs() > 1e-6, "offset profile differs from centred");
    // Second moments against the voxels' inertia.
    let want = s.second_moments();
    let got = tree.body().inertia();
    // Inertia tensor from second moments: Ixx = ∫(y²+z²) with mass 1 over volume: compare traces.
    let trace_want = 2.0 * (want[0] + want[1] + want[2]) / s.volume();
    let trace_got = got[0] + got[1] + got[2];
    assert!((trace_got / trace_want - 1.0).abs() < 1e-2, "{trace_got} against {trace_want}");
}

#[test]
fn a_swept_path_that_folds_or_overlaps_is_refused_in_words() {
    let circle = |r| Profile::new(Outline::circle([0.0, 0.0], r), vec![]).unwrap();
    let sharp = Swept::new(circle(0.1), &[Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.1, 0.0)])
        .unwrap_err()
        .0;
    assert!(sharp.contains("right angle") && sharp.contains("point 1"), "{sharp}");
    let folds = Swept::new(
        circle(0.5),
        &[Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 0.3, 0.0), Vec3::new(0.0, 0.3, 0.0)],
    )
    .unwrap_err()
    .0;
    assert!(folds.contains("folds on itself"), "{folds}");
    let coincident = Swept::new(circle(0.1), &[Vec3::ZERO, Vec3::ZERO]).unwrap_err().0;
    assert!(coincident.contains("same point"), "{coincident}");
    let one = Swept::new(circle(0.1), &[Vec3::ZERO]).unwrap_err().0;
    assert!(one.contains("at least 2"), "{one}");
    // A loop whose last segment comes back within 2√2 reach of the first: refused as an overlap
    // (not a fold), naming both segments; the same loop ending farther off is accepted.
    let loop_to = |y: f64| {
        [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, y, 0.0),
        ]
    };
    let m = Swept::new(circle(0.05), &loop_to(0.12)).unwrap_err().0;
    assert!(m.contains("overlaps itself") && !m.contains("folds") && m.contains("segments 0 and 3"), "{m}");
    assert!(Swept::new(circle(0.05), &loop_to(0.5)).is_ok(), "0.5 m clear of a 0.05 m tube");
    // The second review's path (N1): three bends of 90°, 53° and 90° inside a window under π × reach
    // (the along-path gap between segments 0 and 3 is 0.31 m, π × 0.1 = 0.314 m), each segment just
    // over its fold limit. The last segment's axis crosses the first at (−0.31, 0, 0). A rule that skipped
    // pairs on along-path length alone accepted it, and `volume()` then double-counted 10 % of the set
    // `contains` defines. Refused now; and the volume and the sampled union agree for what is accepted.
    let crossing = [
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.155, 0.0),
        Vec3::new(-0.124, 0.248, 0.0),
        Vec3::new(-0.724, -0.548, 0.0),
    ];
    let m = Swept::new(circle(0.1), &crossing).unwrap_err().0;
    assert!(m.contains("overlaps itself"), "{m}");
    // The same path with the last bend opened out (so its turning is under a right angle, and nothing
    // crosses) is accepted, and its closed-form volume is the union's.
    let open = [
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.4, 0.0),
        Vec3::new(0.3, 0.7, 0.0),
    ];
    let ok = Swept::new(circle(0.1), &open).expect("a gentler bend is accepted");
    let b = ok.bounds();
    let h = 0.01;
    let mut inside = 0u64;
    let n = |lo: f64, hi: f64| ((hi - lo) / h).ceil() as i64;
    for i in 0..n(b.lo.x, b.hi.x) {
        for j in 0..n(b.lo.y, b.hi.y) {
            for k in 0..n(b.lo.z, b.hi.z) {
                let p = Vec3::new(
                    b.lo.x + (i as f64 + 0.5) * h,
                    b.lo.y + (j as f64 + 0.5) * h,
                    b.lo.z + (k as f64 + 0.5) * h,
                );
                inside += u64::from(ok.contains(p));
            }
        }
    }
    let union = inside as f64 * h * h * h;
    assert!((union / ok.volume() - 1.0).abs() < 2e-2, "union {union} against volume {}", ok.volume());
    // The reviewer's earlier path: the last tube passes 0.09 m from the mitre's outer point (1.1, −0.1, 0), a
    // distance a plain 2 × reach test (0.2 m) would have missed; refused here.
    let m = Swept::new(
        circle(0.1),
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(1.164, -0.164, 1.0),
            Vec3::new(1.164, -0.164, -1.0),
        ],
    )
    .unwrap_err()
    .0;
    assert!(m.contains("overlaps itself"), "{m}");
}

#[test]
fn a_catmull_rom_quarter_bend_is_accepted_at_the_default_chords_and_its_forms_are_its_voxels() {
    // A quarter circle of radius 1 m through four points, flattened at the scene's default 16 chords
    // a span, swept with a 0.05 m circle: neighbouring chords are 0.03 m apart, far under 2 reach,
    // and it is one smooth bend, not an overlap.
    let arc: Vec<[f64; 3]> = (0..4)
        .map(|k| {
            let t = std::f64::consts::FRAC_PI_2 * f64::from(k) / 3.0;
            [t.sin(), 1.0 - t.cos(), 0.0]
        })
        .collect();
    let path: Vec<Vec3> = catmull_rom(&arc, 16, false).into_iter().map(Vec3::from_array).collect();
    let circle = Profile::new(Outline::circle([0.0, 0.0], 0.05), vec![]).unwrap();
    let swept = Swept::new(circle.clone(), &path).expect("a smooth bend is accepted");
    // A straight Catmull–Rom tube of radius 0.1 m at 16 chords is accepted too (it was refused).
    let line: Vec<Vec3> = catmull_rom(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], 16, false)
        .into_iter()
        .map(Vec3::from_array)
        .collect();
    assert!(Swept::new(Profile::new(Outline::circle([0.0, 0.0], 0.1), vec![]).unwrap(), &line).is_ok());
    // Its volume is the circle's area times the flattened path's length (a centred profile), and
    // its voxels weigh it.
    let length: f64 = path.windows(2).map(|w| (w[1] - w[0]).length()).sum();
    assert!((swept.volume() / (circle.area() * length) - 1.0).abs() < 1e-12);
    let (tree, grid) = leaves(&swept, 0.01, 3);
    let volume = tree.samples as f64 / f64::from(grid.samples_per_cell()) * 0.01f64.powi(3);
    assert!((volume / swept.volume() - 1.0).abs() < 5e-3, "{volume} against {}", swept.volume());
    assert!((tree.body().centre - swept.centroid()).length() < 1e-3);
    // Control: the chords of a bend this tight for its tube (radius 0.1 m, a 0.05 m tube is 0.5 of it
    // while 0.4 m is not) are refused by the fold check, in words.
    let tight: Vec<Vec3> =
        catmull_rom(&arc.iter().map(|p| p.map(|c| 0.3 * c)).collect::<Vec<_>>(), 16, false)
            .into_iter()
            .map(Vec3::from_array)
            .collect();
    let big = Profile::new(Outline::circle([0.0, 0.0], 0.4), vec![]).unwrap();
    let m = Swept::new(big, &tight).unwrap_err().0;
    assert!(m.contains("folds on itself"), "{m}");
}

#[test]
fn a_profile_s_moments_have_their_closed_forms_at_rounding() {
    // A rectangle [x0, x1] × [y0, y1]: ∫xⁱyʲ = (x1^{i+1} − x0^{i+1})(y1^{j+1} − y0^{j+1}) / ((i+1)(j+1)).
    let (x0, x1, y0, y1) = (0.1, 0.7, -0.2, 0.4);
    let rect = Profile::new(Outline::Polygon(vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), vec![]).unwrap();
    for (i, j) in
        [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3), (4, 0), (2, 2)]
    {
        let want = (x1.powi(i + 1) - x0.powi(i + 1)) * (y1.powi(j + 1) - y0.powi(j + 1))
            / (f64::from(i + 1) * f64::from(j + 1));
        let got = rect.moments()[i as usize][j as usize];
        assert!((got - want).abs() < 1e-15 * (1.0 + want.abs()), "m{i}{j}: {got} against {want}");
    }
    // A rounded rectangle about the origin, half sides (0.5, 0.3), corner 0.1: area 4ab − (4 − π) r²
    // with a, b the half sides, and m20 = a³b·4/3 less the corners' share, by the pieces' own sum:
    // inner rectangle, four strips and four quarter discs.
    let (a, b, r) = (0.5f64, 0.3f64, 0.1f64);
    let rounded = Profile::new(Outline::rectangle([0.0, 0.0], [a, b], r), vec![]).unwrap();
    let pi = std::f64::consts::PI;
    let area = 4.0 * a * b - (4.0 - pi) * r * r;
    assert!((rounded.area() - area).abs() < 1e-15, "{} against {area}", rounded.area());
    let (ia, ib) = (a - r, b - r);
    let m20 = 4.0 * ia.powi(3) * ib / 3.0
        + 2.0 * 2.0 * ib * ((ia + r).powi(3) - ia.powi(3)) / 3.0
        + 2.0 * r * 2.0 * ia.powi(3) / 3.0
        + 4.0 * (ia * ia * pi * r * r / 4.0 + 2.0 * ia * r.powi(3) / 3.0 + pi * r.powi(4) / 16.0);
    assert!((rounded.moments()[2][0] - m20).abs() < 1e-15, "{} against {m20}", rounded.moments()[2][0]);
    // Control: the sharp rectangle of the same half sides has the area the corners would add.
    let sharp = Profile::new(Outline::rectangle([0.0, 0.0], [a, b], 0.0), vec![]).unwrap();
    assert!((sharp.area() - rounded.area() - (4.0 - pi) * r * r).abs() < 1e-15);
}
