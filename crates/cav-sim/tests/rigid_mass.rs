//! A rigid body's mass properties from a tree's integer lattice sums (TASK-S7-08; the S7 brief's
//! M2 and M3, `docs/slices/S7.md` §3). Criteria, written before measuring:
//!
//! - **M2a.** A cell-aligned cuboid of 12 kg, 1 × 0.5 × 0.25 m at 1/16 m: mass within 1 ulp of
//!   12 kg, the centre within 1e-15 of a metre of the origin, each inertia component within 1e-15
//!   relative of `m (b² + c²)/12`.
//! - **M2b.** A sphere and a cylinder of radius ½ m at pitches `r/4` to `r/32`: the inertia's
//!   relative error falls with the pitch at a fitted order of at least 1 (log-log least squares);
//!   the order is recorded in `docs/slices/S7.md` §7.
//! - **M2c.** An L of two cell-aligned cuboids with an offset in all three axes: its inertia about
//!   its centre of mass equals the closed form (each cuboid's own inertia plus the parallel-axis
//!   term) within 1e-14 relative; the principal frame is right-handed with ascending moments,
//!   `QΛQᵀ` equals the tensor within 1e-14, and a second run gives the same bits. Control: the
//!   closed form without the parallel-axis term (inertia about the shape's centre instead of the
//!   centre of mass) misses the lattice tensor by 1e-3 relative or more.
//! - **M3a.** 41 trees (13 kinds of solid at three pitches and supersamplings, an L and a body of
//!   three materials of 1000, 2700 and 7800 kg/m³, which takes the several-weights path): the
//!   lattice mass, centre and inertia equal `VoxTree::body()`'s `f64` moments within 1e-13
//!   relative (the centre against the tree's size).
//! - **M3b.** A tree with cut cells takes `body()`'s `f64` moments and says so
//!   (`MassSource::Moments`), bit for bit. Control: weighing every material at material 0's unit misses the three-material body's mass by
//!   1e-3 relative or more; weighing solid cells only (`count·2 ≥ k³`, a
//!   full cell each) changes a boundary-heavy body's mass by 1e-3 relative or more.

use cav_core::Vec3;
use cav_core::voxel::lattice::{LatticeMoments, MassProperties, MassSource};
use cav_core::voxel::layers::{Layer, Mode, Whole, voxelise_layers};
use cav_core::voxel::shape::{Cuboid, Shape};
use cav_core::voxel::{Budget, Grid, VoxTree};
use cav_sim::{Axis, Representation, ShapeKind, ShapeSpec};

fn tree_of(kind: ShapeKind, pitch: f64, supersample: u8, mass: f64) -> VoxTree {
    ShapeSpec::new(kind, pitch, supersample).tree(mass, &[]).unwrap()
}

/// Cell-aligned cuboids on a 1/16 m grid, added in order: `(first cell, cells across)`.
fn cuboids(boxes: &[([i32; 3], [i32; 3], u8)]) -> VoxTree {
    let metres = |c: [i32; 3]| Vec3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2])) * (1.0 / 16.0);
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
    let grid = Grid::around(bounds, 1.0 / 16.0, 1).unwrap();
    voxelise_layers(&layers, &grid, &[1000.0, 2700.0, 7800.0], Budget::DEFAULT).unwrap()
}

fn relative(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs()
}

#[test]
fn rigid_mass_properties_are_the_closed_forms() {
    // M2a: the cuboid.
    let tree = tree_of(ShapeKind::Cuboid { size: [1.0, 0.5, 0.25] }, 1.0 / 16.0, 1, 12.0);
    let props = MassProperties::of_tree(&tree);
    assert_eq!(props.source, MassSource::Lattice);
    let ulp = f64::EPSILON * 12.0;
    assert!(
        (props.mass - 12.0).abs() <= ulp,
        "mass {} off by {}",
        props.mass,
        (props.mass - 12.0).abs() / ulp
    );
    let off = props.centre.length();
    assert!(off <= 1e-15, "centre off by {off} m");
    let (a, b, c) = (1.0f64, 0.5f64, 0.25f64);
    let closed =
        [12.0 * (b * b + c * c) / 12.0, 12.0 * (a * a + c * c) / 12.0, 12.0 * (a * a + b * b) / 12.0];
    for i in 0..3 {
        let miss = relative(props.inertia[i], closed[i]);
        assert!(miss <= 1e-15, "I[{i}] = {} against {}: {miss}", props.inertia[i], closed[i]);
    }
    println!(
        "M2a: mass {:.1} ulp, centre {off:e} m, inertia {:?}",
        (props.mass - 12.0).abs() / ulp,
        (0..3).map(|i| relative(props.inertia[i], closed[i])).collect::<Vec<_>>()
    );
    assert!(props.inertia[3..].iter().all(|&p| p == 0.0), "{:?}", props.inertia);
    // A cuboid's principal axes are the coordinate axes, the smallest moment first.
    assert_eq!(props.principal.moments, [props.inertia[0], props.inertia[1], props.inertia[2]]);

    // M2b: the order of convergence on a sphere and a cylinder.
    let r = 0.5;
    for (name, kind, closed) in [
        ("sphere", ShapeKind::Sphere { radius: r }, 0.4 * 7.0 * r * r),
        ("cylinder", ShapeKind::Cylinder { radius: r, length: 1.0, axis: Axis::Z }, 0.5 * 7.0 * r * r),
    ] {
        let mut points = Vec::new();
        for divisions in [4.0, 8.0, 16.0, 32.0] {
            let pitch = r / divisions;
            let props = MassProperties::of_tree(&tree_of(kind.clone(), pitch, 4, 7.0));
            // The cylinder's axial moment is its z one; the sphere's are all alike.
            let miss = relative(props.inertia[2], closed);
            points.push((pitch.ln(), miss.ln()));
        }
        let order = fitted_slope(&points);
        println!(
            "M2b {name}: errors {:?}, order {order:.3}",
            points.iter().map(|p| p.1.exp()).collect::<Vec<_>>()
        );
        assert!(order >= 1.0, "{name}: order {order}");
    }

    // M2c: an L with an offset in every axis.
    let boxes = [([0, 0, 0], [16, 8, 4], 0), ([2, 6, 4], [5, 9, 10], 0)];
    let l = cuboids(&boxes);
    let props = MassProperties::of_tree(&l);
    let unit = l.unit;
    let parts: Vec<(f64, Vec3, Vec3)> = boxes
        .iter()
        .map(|&(lo, size, _)| {
            let cells = f64::from(size[0] * size[1] * size[2]);
            let m = cells * unit; // k = 1: a sample a cell
            let h = 1.0 / 16.0;
            let s = Vec3::new(f64::from(size[0]), f64::from(size[1]), f64::from(size[2])) * h;
            let centre = Vec3::new(f64::from(lo[0]), f64::from(lo[1]), f64::from(lo[2])) * h + s * 0.5;
            (m, centre, s)
        })
        .collect();
    let total: f64 = parts.iter().map(|p| p.0).sum();
    let centre = parts.iter().fold(Vec3::ZERO, |sum, p| sum + p.1 * p.0) * (1.0 / total);
    // The first cell of the union is the first box's, so its corner is the origin of the tree's grid.
    let shift = props.centre - (centre + (l.grid.origin - Vec3::ZERO));
    assert!(shift.length() <= 1e-14, "the centre of mass is off by {shift:?}");
    let tensor = |parallel: bool| {
        let mut out = [0.0; 6];
        for (m, c, s) in &parts {
            let d = if parallel { *c - centre } else { Vec3::ZERO };
            let d = [d.x, d.y, d.z];
            let own = [
                m * (s.y * s.y + s.z * s.z) / 12.0,
                m * (s.x * s.x + s.z * s.z) / 12.0,
                m * (s.x * s.x + s.y * s.y) / 12.0,
            ];
            let dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            for a in 0..3 {
                out[a] += own[a] + m * (dd - d[a] * d[a]);
            }
            out[3] -= m * d[0] * d[1];
            out[4] -= m * d[0] * d[2];
            out[5] -= m * d[1] * d[2];
        }
        out
    };
    let scale = props.inertia[0].max(props.inertia[1]).max(props.inertia[2]);
    let miss = |a: [f64; 6], b: [f64; 6]| (0..6).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max) / scale;
    let closed = tensor(true);
    assert!(miss(props.inertia, closed) <= 1e-14, "tensor misses by {}", miss(props.inertia, closed));
    // Control: the tensor about the shape's own centres, with no parallel-axis term, is not it.
    let skipped = miss(props.inertia, tensor(false));
    assert!(skipped >= 1e-3, "the control only misses by {skipped}");
    println!(
        "M2c: tensor {:e}, control {skipped:e}, QLQt {:e}",
        miss(props.inertia, closed),
        miss(props.principal.tensor(), props.inertia)
    );
    let p = props.principal;
    assert!(p.moments[0] <= p.moments[1] && p.moments[1] <= p.moments[2]);
    let (x, y, z) = (p.axes[0], p.axes[1], p.axes[2]);
    let cross = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    assert!(cross.iter().zip(z).all(|(a, b)| (a - b).abs() <= 1e-14), "right-handed");
    assert!(miss(p.tensor(), props.inertia) <= 1e-14, "QΛQᵀ misses by {}", miss(p.tensor(), props.inertia));
    assert_eq!(MassProperties::of_tree(&cuboids(&boxes)), props, "the same bits on a second run");
}

/// The least-squares slope of `y` on `x`.
fn fitted_slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let (sx, sy) = points.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0, s.1 + p.1));
    let (sxx, sxy) = points.iter().fold((0.0, 0.0), |s, p| (s.0 + p.0 * p.0, s.1 + p.0 * p.1));
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

/// The 40 trees and a body of three materials: 13 kinds of solid at three pitches and supersamplings, and an L.
fn forty() -> Vec<(String, VoxTree)> {
    let kinds = [
        ("sphere", ShapeKind::Sphere { radius: 0.5 }),
        ("shell", ShapeKind::Shell { outer: 0.5, inner: 0.3 }),
        ("cuboid", ShapeKind::Cuboid { size: [1.0, 0.6, 0.4] }),
        ("ellipsoid", ShapeKind::Ellipsoid { radii: [0.5, 0.35, 0.25] }),
        ("cylinder x", ShapeKind::Cylinder { radius: 0.3, length: 1.0, axis: Axis::X }),
        ("cylinder y", ShapeKind::Cylinder { radius: 0.3, length: 1.0, axis: Axis::Y }),
        ("cylinder z", ShapeKind::Cylinder { radius: 0.3, length: 1.0, axis: Axis::Z }),
        ("cone x", ShapeKind::Cone { radius: 0.3, height: 1.0, axis: Axis::X }),
        ("cone y", ShapeKind::Cone { radius: 0.3, height: 1.0, axis: Axis::Y }),
        ("cone z", ShapeKind::Cone { radius: 0.3, height: 1.0, axis: Axis::Z }),
        ("torus x", ShapeKind::Torus { major: 0.35, minor: 0.15, axis: Axis::X }),
        ("torus y", ShapeKind::Torus { major: 0.35, minor: 0.15, axis: Axis::Y }),
        ("torus z", ShapeKind::Torus { major: 0.35, minor: 0.15, axis: Axis::Z }),
    ];
    let mut out = Vec::new();
    for (name, kind) in kinds {
        for (pitch, k) in [(1.0_f64 / 16.0, 3), (1.0 / 32.0, 4), (1.0 / 48.0, 2)] {
            out.push((
                format!("{name} at 1/{}", (1.0 / pitch).round()),
                tree_of(kind.clone(), pitch, k, 23.0),
            ));
        }
    }
    out.push(("L".into(), cuboids(&[([0, 0, 0], [16, 8, 4], 0), ([2, 6, 4], [5, 9, 10], 0)])));
    // The reviewer's point: a body of three materials too, so the several-weights path is held.
    out.push((
        "three materials".into(),
        cuboids(&[([0, 0, 0], [16, 8, 4], 0), ([16, 0, 0], [7, 8, 4], 1), ([0, 8, 0], [9, 5, 4], 2)]),
    ));
    assert_eq!(out.len(), 41);
    out
}

#[test]
fn a_body_weighs_what_it_is_read_as() {
    let mut worst = 0f64;
    for (name, tree) in forty() {
        let lattice = MassProperties::of_tree(&tree);
        assert_eq!(lattice.source, MassSource::Lattice, "{name}");
        if name == "three materials" {
            // Control: the body weighed at material 0's unit alone is another body, by far.
            let sums = LatticeMoments::of(&tree).unwrap();
            assert_eq!(sums.materials.len(), 3);
            let flat = sums.samples() as f64 * sums.materials[0].unit;
            assert!(relative(flat, lattice.mass) >= 1e-3, "the control is not live");
        }
        let read = tree.body();
        let size = tree.grid.pitch * f64::from(1u32 << tree.grid.depth);
        let mass = relative(lattice.mass, read.mass);
        let centre = (lattice.centre - read.centre).length() / size;
        let inertia = read.inertia();
        let top = inertia[0].max(inertia[1]).max(inertia[2]);
        let tensor = (0..6).map(|i| (lattice.inertia[i] - inertia[i]).abs()).fold(0.0, f64::max) / top;
        let miss = mass.max(centre).max(tensor);
        worst = worst.max(miss);
        assert!(miss <= 1e-13, "{name}: mass {mass:e}, centre {centre:e}, inertia {tensor:e}");
        // The lattice sums are of the same tree: N × unit is the mass to the bit when the body is uniform.
        let sums = LatticeMoments::of(&tree).unwrap();
        assert_eq!(lattice.mass.to_bits(), (sums.samples() as f64 * tree.unit).to_bits(), "{name}");
    }
    println!("M3a: worst relative difference over 41 trees {worst:e}");

    // M3b: a cut tree takes the f64 moments.
    let mut cut = ShapeSpec::new(ShapeKind::Cuboid { size: [1.0, 0.6, 0.4] }, 0.07, 2);
    cut.representation = Representation::Fill;
    let cut = cut.tree(5.0, &[]).unwrap();
    assert!(!cut.cuts.is_empty());
    let props = MassProperties::of_tree(&cut);
    assert_eq!(props.source, MassSource::Moments);
    let body = cut.body();
    assert_eq!((props.mass.to_bits(), props.centre), (body.mass.to_bits(), body.centre));
    assert_eq!(props.inertia, body.inertia());
    assert!(LatticeMoments::of(&cut).is_err());

    // Control: weighing solid cells only (count·2 ≥ k³, a full cell each) changes the mass of a
    // boundary-heavy body.
    let sphere = tree_of(ShapeKind::Sphere { radius: 0.5 }, 0.125, 3, 10.0);
    let full = sphere.grid.samples_per_cell();
    let solid: f64 = sphere
        .leaves
        .iter()
        .filter(|l| u32::from(l.count) * 2 >= full)
        .map(|l| f64::from(full) * f64::from(l.cells()) * sphere.unit)
        .sum();
    let changed = relative(solid, MassProperties::of_tree(&sphere).mass);
    assert!(changed >= 1e-3, "solid-only weighing changed the mass by only {changed}");
}
