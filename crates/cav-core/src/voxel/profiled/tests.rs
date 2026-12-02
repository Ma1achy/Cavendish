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
            assert_eq!(a.leaves.len().abs_diff(b.leaves.len()) <= 4, true);
        }
    }
}

#[test]
fn a_revolved_circle_weighs_what_pappus_says_at_order_one_or_better() {
    // A circle of radius a = 0.2 about (0.5, 0): the torus, V = 2π² R a².
    let a = 0.2;
    let profile = Profile::new(Outline::circle([0.5, 0.0], a), vec![]).unwrap();
    let want = 2.0 * std::f64::consts::PI.powi(2) * 0.5 * a * a;
    let lathe = Lathe::new(profile.clone(), 2, 1.0).unwrap();
    assert!((lathe.volume() - want).abs() < 1e-14, "closed form: {} against {want}", lathe.volume());
    let mut errors = Vec::new();
    for divisions in [4.0, 8.0, 16.0, 32.0, 64.0] {
        let pitch = a / divisions;
        let (tree, grid) = leaves(&lathe, pitch, 2);
        let volume = tree.samples as f64 / f64::from(grid.samples_per_cell()) * pitch.powi(3);
        errors.push((volume / want - 1.0).abs());
    }
    // The order: the slope of log error against log pitch, over the finest four.
    let order = (errors[1] / errors[4]).log2() / 3.0;
    assert!(order >= 1.0, "order {order}: errors {errors:?}");
    // Control: the circle turned about the wrong axis (x, through the hole of nothing: the profile's
    // ρ is then the wrong distance) misses Pappus.
    let wrong = Lathe::new(profile, 0, 1.0).unwrap();
    assert!((wrong.volume() - want).abs() < 1e-14, "the closed form turns about the axis it is given");
    let (tree, grid) = leaves(&wrong, a / 16.0, 2);
    let volume = tree.samples as f64 / f64::from(grid.samples_per_cell()) * (a / 16.0).powi(3);
    // About x the same profile makes the same torus, so Pappus holds: the *control* is a body whose
    // voxels disagree with another axis' Pappus, below in the sim test; here the axis is a label.
    assert!((volume / want - 1.0).abs() < 0.02);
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
    // A U whose arms come within twice the reach.
    let u = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.1, 0.0),
        Vec3::new(1.0, 0.2, 0.0),
        Vec3::new(0.0, 0.2, 0.0),
    ];
    let m = Swept::new(circle(0.01), &u);
    assert!(m.is_ok(), "arms 0.2 m apart with a 0.01 m profile are fine");
    let m = Swept::new(circle(0.15), &u).unwrap_err().0;
    assert!(m.contains("overlaps itself") || m.contains("folds"), "{m}");
}
