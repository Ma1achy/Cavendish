//! The analytic bodies through the scene and the read (TASK-S5-07; `docs/slices/S29.md` rows B2
//! and B3; the kernels and their 50-digit oracles are in `cav_core::analytic`).
//!
//! Here each body is placed in a scene, validated, round-tripped, weighed and read by a tower; the
//! near read is held to an independent answer (the shell theorem for a sphere), the far read to its
//! own bound, and the bodies with a volume to their voxel versions, which converge as the pitch
//! falls.

use cav_core::Vec3;
use cav_core::forward::Source;
use cav_sim::exact::{ExactBody, ExactBound};
use cav_sim::read::{SourceId, contribution, shots};
use cav_sim::shape::Vertex;
use cav_sim::{Axis, BodySpec, Motion, Representation, SceneSpec, ShapeKind, ShapeSpec, TowerSpec, dev};

/// One AION-10 tower at the origin, a short timeline, and `bodies`.
fn scene_with(bodies: Vec<BodySpec>) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.duration = 6.0;
    scene.bodies = bodies;
    assert_eq!(scene.validate(), Ok(()));
    scene
}

fn exact(kind: ShapeKind, pitch: f64) -> ShapeSpec {
    let mut shape = ShapeSpec::new(kind, pitch, 1);
    shape.representation = Representation::Exact;
    shape
}

/// One body's first-shot phases at the tower, `[lower, upper, gradiometer]`.
fn read(scene: &SceneSpec, n: usize) -> [f64; 3] {
    let part = contribution(scene, SourceId::Body(n), &shots(scene).unwrap(), &|| false).unwrap();
    assert!(part.settled, "{:?}", part.warnings);
    [part.lower[0], part.upper[0], part.gradiometer[0]]
}

fn worst_relative(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs() / y.abs()).fold(0.0, f64::max)
}

/// Every analytic kind, at a size of about a metre, with the mass it carries.
fn kinds() -> Vec<(&'static str, ShapeKind)> {
    let v = |x: f64, y: f64, z: f64| Vertex([x, y, z]);
    vec![
        ("sphere", ShapeKind::Sphere { radius: 0.4 }),
        ("ellipsoid", ShapeKind::Ellipsoid { radii: [0.5, 0.35, 0.25] }),
        ("cylinder", ShapeKind::Cylinder { radius: 0.3, length: 0.9, axis: Axis::X }),
        ("cone", ShapeKind::Cone { radius: 0.4, height: 0.9, axis: Axis::Z }),
        ("torus", ShapeKind::Torus { major: 0.5, minor: 0.2, axis: Axis::Y }),
        ("ring", ShapeKind::Ring { radius: 0.5, axis: Axis::Z }),
        ("rod", ShapeKind::Rod { from: v(-0.4, 0.1, 0.0), to: v(0.5, -0.2, 0.3) }),
        (
            "sheet",
            ShapeKind::Sheet {
                corners: vec![v(-0.5, -0.4, 0.0), v(0.5, -0.4, 0.0), v(0.5, 0.4, 0.0), v(-0.5, 0.4, 0.0)],
            },
        ),
        ("disc", ShapeKind::Disc { outer: 0.5, inner: 0.2, axis: Axis::Z }),
    ]
}

#[test]
fn every_analytic_body_can_be_placed_and_read() {
    let at = [26.0, 9.0, 11.0];
    for (name, kind) in kinds() {
        // A point mass at the body's centroid (some bodies' origin is not it).
        let c = kind.analytic().unwrap().moments(1.0).centre;
        let centroid = [at[0] + c.x, at[1] + c.y, at[2] + c.z];
        let point = scene_with(vec![BodySpec::point("point", 100.0, centroid)]);
        let point_read = read(&point, 0);
        let shape = exact(kind.clone(), 0.05);
        let scene = scene_with(vec![BodySpec::shaped(name, 100.0, shape, Motion::Static { position: at })]);
        // It weighs its mass, and the scene round-trips both ways.
        assert_eq!(scene.bodies[0].mass_in(&scene).unwrap(), 100.0, "{name}");
        assert_eq!(SceneSpec::from_ron(&scene.to_ron()).unwrap(), scene, "{name}");
        assert_eq!(SceneSpec::from_json(&scene.to_json()).unwrap(), scene, "{name}");
        // Read at 30 m it is a point mass of its mass to its quadrupole: (size/R)² ≈ 1e-3.
        let got = read(&scene, 0);
        let off = worst_relative(&got, &point_read);
        assert!(off < 5e-3, "{name}: {off:e} from a point mass");
        // And it is deterministic: the same bits twice.
        assert_eq!(read(&scene, 0), got, "{name}");
        // Control: a body half the mass reads half.
        let mut light = scene.clone();
        light.bodies[0].mass = 50.0;
        let half = read(&light, 0);
        assert!((half[2] / got[2] - 0.5).abs() < 1e-12, "{name}: {}", half[2] / got[2]);
    }
}

/// The worst relative difference over the three channels between an `Exact` ellipsoid with the
/// given radii and the point mass the shell theorem makes of a sphere.
fn sphere_against_point(radii: [f64; 3]) -> f64 {
    let at = [1.7, 0.43, 2.31];
    let ball = exact(ShapeKind::Ellipsoid { radii }, 0.1);
    let scene = scene_with(vec![
        BodySpec::shaped("ball", 250.0, ball, Motion::Static { position: at }),
        BodySpec::point("point", 250.0, at),
    ]);
    worst_relative(&read(&scene, 0), &read(&scene, 1))
}

cav_validate::case! {
    test: validation_analytic_bodies_are_their_closed_forms,
    name: "analytic.sphere_is_its_shell_theorem",
    subsystem: "voxel",
    slice: "S5",
    reference: ClosedForm,
    against: "an Exact ellipsoid of three equal radii (0.35 m, 250 kg) read by Kellogg's integral in Carlson's R_F and R_D, against the point mass the shell theorem makes of it, 2.8 m from the tower; one AION-10 shot, each channel relative. The other bodies' closed forms and 1-D integrals are held to 50-digit references in cav-core (analytic::tests)",
    unit: Relative,
    tolerance: 1e-12,
    measure: {
        // Control: a body 1% longer on one axis has a quadrupole, which is seen.
        let off = sphere_against_point([0.35, 0.35, 0.3535]);
        assert!(off > 1e-9, "a 1% squash is not seen: {off:e}");
        cav_validate::Measured::Error(sphere_against_point([0.35; 3]))
    },
}

// ---- B3: far by moments ---------------------------------------------------------------------------------

/// The body read near (no arm separation: the closed form everywhere) and far (the hand-over's
/// own switch), at `distance` metres, and the bound on what the far read leaves out; per
/// interferometer, kg/m.
fn near_far_bound(kind: &ShapeKind, distance: f64) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let solid = || kind.analytic().unwrap();
    let density = 1000.0_f64.min(100.0 / solid().measure());
    // In the direction the rounding law is stated for (0.48, 0.6, 0.64), as the research note's §4.7.
    let place = move |_t: cav_core::time::Time| Vec3::new(0.48 * distance, 0.6 * distance, 0.64 * distance);
    let near = ExactBody::analytic(solid(), density, 0.0, place);
    let far = ExactBody::analytic(solid(), density, 1.0, place);
    let tower = Vec3::ZERO;
    let heights = [0.0, 1.0];
    let (lower, upper) = (0.0, 1.0);
    (
        near.difference(tower, heights, lower, upper, cav_core::time::Time::ZERO),
        far.difference(tower, heights, lower, upper, cav_core::time::Time::ZERO),
        ExactBound(&far).difference(tower, heights, lower, upper, cav_core::time::Time::ZERO),
    )
}

#[test]
fn analytic_bodies_far_are_their_moments() {
    for (name, kind) in kinds() {
        // 3 km: past the hand-over of every class (flat: 1500 reaches; the sheet and the revolved
        // solids: their rounding law reaches 1e-9 well before).
        let (near, far, bound) = near_far_bound(&kind, 3000.0);
        let body = kind.analytic().unwrap();
        let (c, p) = body.rounding().law();
        for i in 0..2 {
            let scale = near[i].abs();
            // The far read is the moments' (it differs from the near one, which has rounded).
            let mut law = c * f64::EPSILON * 3000.0;
            for _ in 0..p {
                law *= 3000.0 / body.size().max(1e-9);
            }
            let allowed = bound[i] + law.min(1.0) * scale + 1e-14 * scale;
            assert!(
                (near[i] - far[i]).abs() <= allowed,
                "{name} {i}: diff {:e} allowed {allowed:e}: near {} far {} bound {} law {}",
                (near[i] - far[i]).abs(),
                near[i],
                far[i],
                bound[i],
                law * scale
            );
        }
        // Control: with no moments (an empty far read) the difference would be the whole.
        assert!(near[0].abs() > 0.0 && (near[0] - 0.0).abs() > 10.0 * (near[0] - far[0]).abs(), "{name}");
    }
}

#[test]
fn the_moments_make_the_mass() {
    for (name, kind) in kinds() {
        let body = kind.analytic().unwrap();
        let density = 100.0 / body.measure();
        let m = body.moments(density);
        assert!((m.mass - 100.0).abs() < 1e-12 * 100.0, "{name}: {}", m.mass);
        // The reach holds every moment's own scale: the second moment is within mass × reach².
        let reach = body.reach();
        assert!(m.second[0..3].iter().all(|s| s.abs() <= 100.0 * reach * reach * (1.0 + 1e-12)), "{name}");
    }
}

/// The relative difference of a voxel body's gradiometer reading from the exact one's, by pitch.
fn voxels_against_exact(kind: &ShapeKind, pitches: &[f64]) -> Vec<f64> {
    let at = [2.2, 0.7, 1.4];
    let truth = {
        let scene = scene_with(vec![BodySpec::shaped(
            "body",
            100.0,
            exact(kind.clone(), 0.1),
            Motion::Static { position: at },
        )]);
        read(&scene, 0)[2]
    };
    pitches
        .iter()
        .map(|&pitch| {
            let shape = ShapeSpec::new(kind.clone(), pitch, 2);
            let scene =
                scene_with(vec![BodySpec::shaped("body", 100.0, shape, Motion::Static { position: at })]);
            (read(&scene, 0)[2] - truth).abs() / truth.abs()
        })
        .collect()
}

#[test]
fn the_voxel_versions_converge_to_the_analytic_bodies() {
    let pitches = [0.2, 0.1, 0.05, 0.025];
    for (name, kind) in [
        ("cylinder", ShapeKind::Cylinder { radius: 0.4, length: 0.8, axis: Axis::Z }),
        ("cone", ShapeKind::Cone { radius: 0.45, height: 0.9, axis: Axis::Z }),
        ("torus", ShapeKind::Torus { major: 0.5, minor: 0.2, axis: Axis::Z }),
        ("ellipsoid", ShapeKind::Ellipsoid { radii: [0.5, 0.35, 0.25] }),
    ] {
        let errors = voxels_against_exact(&kind, &pitches);
        eprintln!("{name}: voxels against exact, by pitch 0.2 … 0.025: {errors:?}");
        // Converging: the finest is better than the coarsest by a factor, and the order between
        // the two ends (log₂ of the ratio over 3 halvings) is recorded in S29 §7.
        let order = (errors[0] / errors[3]).log2() / 3.0;
        eprintln!("{name}: order {order:.2}");
        assert!(errors[3] < errors[0] / 3.0, "{name}: {errors:?}");
        assert!(errors[3] < 3e-2, "{name}: {errors:?}");
    }
    // Control: a voxel body in the wrong place does not converge to the exact one.
    let kind = ShapeKind::Cylinder { radius: 0.4, length: 0.8, axis: Axis::Z };
    let shifted = kind.clone();
    let wrong = {
        let at = [2.2, 0.7, 1.4];
        let truth = read(
            &scene_with(vec![BodySpec::shaped(
                "body",
                100.0,
                exact(shifted, 0.1),
                Motion::Static { position: [2.3, 0.7, 1.4] },
            )]),
            0,
        )[2];
        let shape = ShapeSpec::new(kind, 0.025, 2);
        let got = read(
            &scene_with(vec![BodySpec::shaped("body", 100.0, shape, Motion::Static { position: at })]),
            0,
        )[2];
        (got - truth).abs() / truth.abs()
    };
    assert!(wrong > 0.02, "{wrong:e}");
}

#[test]
fn a_thin_body_has_no_volume_and_says_so() {
    for (_, kind) in kinds().into_iter().filter(|(_, k)| k.is_thin()) {
        // Sampled is refused in words; with a material too.
        let sampled = ShapeSpec::new(kind.clone(), 0.05, 1);
        let why = sampled.validate("shape").unwrap_err();
        assert!(why.contains("no volume") && why.contains("Exact"), "{why}");
        let mut with_material = exact(kind.clone(), 0.05);
        with_material.material = Some("steel".into());
        assert!(with_material.validate("shape").unwrap_err().contains("no volume"));
        // Exact is valid, and its voxel drawing has leaves.
        let shape = exact(kind.clone(), 0.05);
        assert_eq!(shape.validate("shape"), Ok(()));
        assert!(!shape.tree(1.0, &[]).unwrap().leaves.is_empty(), "{}", kind.name());
    }
    // A torus whose tube is as wide as its hole, a rod of no length, and a bent sheet are refused.
    let bad = |kind: ShapeKind| exact(kind, 0.05).validate("shape").unwrap_err();
    assert!(bad(ShapeKind::Torus { major: 0.3, minor: 0.3, axis: Axis::Z }).contains("minor"));
    assert!(bad(ShapeKind::Rod { from: Vertex([1.0; 3]), to: Vertex([1.0; 3]) }).contains("same point"));
    let bent = ShapeKind::Sheet {
        corners: vec![
            Vertex([0.0, 0.0, 0.0]),
            Vertex([1.0, 0.0, 0.0]),
            Vertex([1.0, 1.0, 0.0]),
            Vertex([0.0, 1.0, 0.3]),
        ],
    };
    assert!(bad(bent).contains("plane"));
}
