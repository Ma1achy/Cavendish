//! Density as a function of position in a scene (TASK-S6-07, `docs/slices/S6.md` §3 rows D2, D3,
//! D10): a material's field, the floor's gradient, refusals, and a material without a field read
//! as before.

use cav_sim::materials::DensityFieldSpec;
use cav_sim::read::{SourceId, contribution, shots};
use cav_sim::{
    BodySpec, FloorKind, FloorSpec, MaterialSpec, Motion, Representation, SceneSpec, ShapeKind, ShapeSpec,
    TowerSpec, dev,
};

/// One AION-10 tower at the origin, a short timeline, `materials` and `bodies`.
fn scene_with(materials: Vec<MaterialSpec>, bodies: Vec<BodySpec>) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.duration = 3.0;
    scene.materials = materials;
    scene.bodies = bodies;
    assert_eq!(scene.validate(), Ok(()));
    scene
}

fn material(field: Option<DensityFieldSpec>) -> MaterialSpec {
    let mut m = MaterialSpec::plain("rock", 2500.0, "#806040");
    m.field = field;
    m
}

/// A body of `material` "rock": `kind` at `pitch`, `representation`, at `at`.
fn body(kind: ShapeKind, pitch: f64, representation: Representation, at: [f64; 3]) -> BodySpec {
    let mut shape = ShapeSpec::new(kind, pitch, 2);
    shape.material = Some("rock".into());
    shape.representation = representation;
    BodySpec::shaped("rock body", 1.0, shape, Motion::Static { position: at })
}

/// The first shot's three channels of body 0.
fn read(scene: &SceneSpec) -> [f64; 3] {
    let shots = shots(scene).unwrap();
    let c = contribution(scene, SourceId::Body(0), &shots, &|| false).unwrap();
    assert!(c.settled, "{:?}", c.warnings);
    [c.lower[0], c.upper[0], c.gradiometer[0]]
}

#[test]
fn a_material_without_a_field_reads_as_before() {
    // The exit: a material with no field is read bit for bit as before (its tree has no graded
    // leaves, and so takes the uniform path), and its file has no `field`. The read is pinned to
    // the three channels the same scene gave at the merge-base of this task (7dad963, before any
    // of its code), read there to the last bit: -13.77342490356126, 11.406214141124751 and
    // -25.179639044686013 rad (to 1e-9 here, against the platform's own sin and cos). Control: a
    // zero field grades every leaf, so its tree differs, though its mass agrees to rounding.
    let kind = ShapeKind::Sphere { radius: 0.4 };
    let plain = scene_with(
        vec![material(None)],
        vec![body(kind.clone(), 0.05, Representation::Sampled, [1.5, 0.5, 3.0])],
    );
    let shape = plain.bodies[0].shape.as_ref().unwrap();
    let tree = shape.tree(1.0, &plain.materials).unwrap();
    assert!(tree.graded.is_empty());
    assert!(!serde_json::to_string(&plain.materials[0]).unwrap().contains("field"));
    let zero = material(Some(DensityFieldSpec::Polynomial { terms: Vec::new() }));
    let graded = shape.tree(1.0, std::slice::from_ref(&zero)).unwrap();
    assert_eq!(graded.graded.len(), graded.leaves.len());
    assert!((graded.body().mass - tree.body().mass).abs() <= 1e-14 * tree.body().mass);
    assert_ne!(graded, tree);
    // And the zero field reads as the uniform body to rounding.
    let with_zero = scene_with(vec![zero], plain.bodies.clone());
    let (a, b) = (read(&plain), read(&with_zero));
    let before = [-13.773_424_903_561_26, 11.406_214_141_124_751, -25.179_639_044_686_013];
    for k in 0..3 {
        assert!((a[k] - before[k]).abs() <= 1e-9 * before[k].abs(), "{a:?} against {before:?}");
    }
    for k in 0..3 {
        assert!((a[k] - b[k]).abs() <= 1e-12 * a[0].abs().max(a[1].abs()), "{a:?} {b:?}");
    }
}

#[test]
fn negative_cells_are_refused() {
    // D10: a field that drives a cell's density below 0 is refused, naming the body and the cell.
    // Control: a gentler field reads.
    let steep = material(Some(DensityFieldSpec::linear([0.0, 0.0, -20_000.0])));
    let scene = scene_with(
        vec![steep],
        vec![body(
            ShapeKind::Cuboid { size: [0.4, 0.4, 0.4] },
            0.1,
            Representation::Sampled,
            [1.0, 0.0, 2.0],
        )],
    );
    let shots = shots(&scene).unwrap();
    let c = contribution(&scene, SourceId::Body(0), &shots, &|| false).unwrap();
    assert!(!c.settled);
    let why = c.warnings.iter().map(|w| w.text.clone()).collect::<Vec<_>>().join("; ");
    assert!(
        why.contains("`rock body` is not read") && why.contains("the cell at") && why.contains("below 0"),
        "{why}"
    );
    let gentle = material(Some(DensityFieldSpec::linear([0.0, 0.0, -2_000.0])));
    let scene = scene_with(vec![gentle], scene.bodies.clone());
    read(&scene);
}

#[test]
fn slow_an_exact_body_with_a_linear_field_reads_as_its_pieces() {
    // A mesh or polyhedron read Exact with a linear field (TASK-S6-16's closed form near, its
    // graded moments far) against the same body read as graded voxel Pieces: within the Pieces
    // read's own accuracy at 1/16 of the size (3e-6 relative, S5's C2 measured that order).
    // Control: the Exact body read without its gradient misses by more.
    let field = DensityFieldSpec::linear([0.0, 300.0, 500.0]);
    let kind = ShapeKind::Platonic { solid: cav_sim::PlatonicSolid::Icosahedron, edge: 0.6 };
    let exact = scene_with(
        vec![material(Some(field))],
        vec![body(kind.clone(), 0.04, Representation::Exact, [1.2, 0.4, 2.5])],
    );
    let pieces = scene_with(
        exact.materials.clone(),
        vec![body(kind.clone(), 0.04, Representation::Pieces, [1.2, 0.4, 2.5])],
    );
    let uniform =
        scene_with(vec![material(None)], vec![body(kind, 0.04, Representation::Exact, [1.2, 0.4, 2.5])]);
    let (e, p, u) = (read(&exact), read(&pieces), read(&uniform));
    let scale = e[0].abs().max(e[1].abs());
    let worst = (0..3).map(|k| (e[k] - p[k]).abs()).fold(0.0, f64::max) / scale;
    let control = (0..3).map(|k| (u[k] - p[k]).abs()).fold(0.0, f64::max) / scale;
    assert!(worst <= 3e-6, "{worst:e}");
    assert!(control >= 10.0 * worst, "{control:e} against {worst:e}");
}

/// A floor slab 4 m thick at 2400 kg/m³ at its top, `gradient` kg/m⁴, under the array.
fn floor_scene(density: f64, gradient: Option<f64>) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.duration = 3.0;
    scene.floor = Some(FloorSpec {
        friction: None,
        restitution: None,
        height: -0.5,
        kind: FloorKind::Slab { thickness: 4.0 },
        density,
        gradient,
    });
    assert_eq!(scene.validate(), Ok(()));
    scene
}

fn floor(scene: &SceneSpec) -> [f64; 3] {
    let shots = shots(scene).unwrap();
    let c = contribution(scene, SourceId::Floor, &shots, &|| false).unwrap();
    [c.lower[0], c.upper[0], c.gradiometer[0]]
}

/// The graded slab as a voxel body `width` metres square, 2 m thick, its top 1 m below the tower's
/// base, at 2400 kg/m³ at its top growing 300 kg/m⁴ with depth (the field `−300 z` about its
/// centre, the material's density its mean), pitch 0.5 m.
fn voxel_slab(width: f64, top_density: f64) -> SceneSpec {
    let (thickness, gradient) = (2.0, 300.0);
    let mut m = MaterialSpec::plain("rock", top_density + 0.5 * gradient * thickness, "#806040");
    m.field = Some(DensityFieldSpec::linear([0.0, 0.0, -gradient]));
    let mut shape = ShapeSpec::new(ShapeKind::Cuboid { size: [width, width, thickness] }, 0.5, 1);
    shape.material = Some("rock".into());
    let b =
        BodySpec::shaped("slab", 1.0, shape, Motion::Static { position: [0.0, 0.0, -1.0 - 0.5 * thickness] });
    scene_with(vec![m], vec![b])
}

/// D3: (a) the floor's gradient checked in place; (b) the voxel graded slab's relative error at the
/// lower interferometer against the infinite graded slab, by width, as `(1/width, error)`.
fn graded_slab() -> Vec<(f64, f64)> {
    // D3 (a): the floor with a gradient reads, at each interferometer, as the uniform slab of the
    // same column mass (σ = ρt + γt²/2) within 1e-15 relative, and the gradiometer 0. Control: σ
    // taken as the top's density times the thickness misses.
    let (rho, gamma, t) = (2400.0, 150.0, 4.0);
    let graded = floor(&floor_scene(rho, Some(gamma)));
    let column = floor(&floor_scene(rho + 0.5 * gamma * t, None));
    for k in 0..2 {
        assert!((graded[k] - column[k]).abs() <= 1e-15 * column[k].abs(), "{graded:?} {column:?}");
    }
    assert_eq!(graded[2], 0.0);
    let top = floor(&floor_scene(rho, None));
    assert!((top[0] - graded[0]).abs() >= 1e-3 * graded[0].abs());

    // (b) A voxel graded slab under the tower, 10 to 400 m across, converges to the infinite
    // graded slab (its column mass); the edge term falls at a power recorded here. The brief's
    // "order ≥ 1" is read as order 1 within 0.1 (the case's order): an edge term `h/L` has order
    // 1 exactly as L grows, approached from below (measured 0.999 from 200 to 400 m, 0.993 from
    // 50; TASK-S6-07.md §4).
    // Control: against the column at the top's density (σ = ρ_top t) the slab does not converge:
    // at 400 m it still misses by more than five times its error against the right column, and
    // its error from 50 to 400 m falls by less than half.
    let infinite = |density: f64| {
        let mut s = floor_scene(density, None);
        s.floor.as_mut().unwrap().kind = FloorKind::Slab { thickness: 2.0 };
        s.floor.as_mut().unwrap().height = -1.0;
        floor(&s)
    };
    let want = infinite(2400.0 + 0.5 * 300.0 * 2.0);
    let top_only = infinite(2400.0);
    let (mut errors, mut wrong) = (Vec::new(), Vec::new());
    let widths = [10.0, 25.0, 50.0, 100.0, 200.0, 400.0];
    for width in widths {
        let got = read(&voxel_slab(width, 2400.0));
        errors.push((got[0] - want[0]).abs() / want[0].abs());
        wrong.push((got[0] - top_only[0]).abs() / top_only[0].abs());
    }
    eprintln!("graded slab against its column: {errors:?}; against the top's: {wrong:?}");
    assert!(errors.windows(2).all(|w| w[1] < w[0]), "{errors:?}");
    assert!(wrong[5] >= 5.0 * errors[5] && wrong[5] >= 0.5 * wrong[2], "{wrong:?}");
    widths.iter().zip(errors).map(|(w, e)| (1.0 / w, e)).collect()
}

cav_validate::case! {
    test: validation_slow_a_graded_slab_is_its_column,
    name: "density.graded_slab_is_its_column",
    subsystem: "density",
    slice: "S6",
    reference: ClosedForm,
    against: "a voxel slab 2 m thick, 10 to 400 m square, 1 m under a tower, 2400 kg/m3 at its top growing 300 kg/m4 with depth, against the infinite slab of its column mass: the lower interferometer's phase, relative, by 1/width (after the floor's gradient is checked as that slab to 1e-15)",
    unit: Relative,
    tolerance: 2.5e-2,
    order: (1.0, 0.1),
    measure: cav_validate::Measured::Convergence(graded_slab()),
}

// ------------------------------------------------------------------------------------------------
// I1 (the review): a density with curvature is graded on the finest cells and says what it leaves out.

/// The reviewer's quadratic `4000x² − 3000z²` kg/m⁴-ish, as a material's field.
fn quadratic() -> DensityFieldSpec {
    use cav_sim::materials::PolynomialTerm;
    DensityFieldSpec::Polynomial {
        terms: vec![
            PolynomialTerm { powers: [2, 0, 0], coefficient: 4000.0 },
            PolynomialTerm { powers: [0, 0, 2], coefficient: -3000.0 },
        ],
    }
}

/// A 0.5 m cube at pitch 1/16 m of `rock` over 2500 kg/m³ with `field`, at `at`.
fn cube_scene(field: DensityFieldSpec, pitch: f64, at: [f64; 3]) -> SceneSpec {
    let kind = ShapeKind::Cuboid { size: [0.5, 0.5, 0.5] };
    scene_with(vec![material(Some(field))], vec![body(kind, pitch, Representation::Sampled, at)])
}

#[test]
fn a_field_with_curvature_is_graded_on_the_finest_cells() {
    // A linear field keeps its merged leaf (its leaf *is* its best linear density: D8); a field
    // with curvature is graded cell by cell, since a merged leaf loses what the curvature does
    // across it near an arm (I1: 2.2e-2 rad at 0.45 m). Control: the linear field's tree is one leaf
    // and not curved; the quadratic's is 512 and curved.
    let curved = cube_scene(quadratic(), 1.0 / 16.0, [0.45, 0.0, 1.2]);
    let linear = cube_scene(DensityFieldSpec::linear([300.0, 0.0, 400.0]), 1.0 / 16.0, [0.45, 0.0, 1.2]);
    let tree = |s: &SceneSpec| s.bodies[0].shape.as_ref().unwrap().tree(1.0, &s.materials).unwrap();
    let (c, l) = (tree(&curved), tree(&linear));
    assert_eq!((c.leaves.len(), c.graded_curved), (512, true));
    assert!(c.leaves.iter().all(|leaf| leaf.level == 0));
    assert_eq!((l.leaves.len(), l.graded_curved), (1, false));
    // The cost of that is refused in words before it is made: a byte budget the finest cells would
    // pass, which the merged linear tree fits.
    let shape = curved.bodies[0].shape.as_ref().unwrap();
    let why = shape.tree_within(1.0, &curved.materials, 20_000).unwrap_err();
    assert!(why.contains("curvature") && why.contains("coarser pitch"), "{why}");
    let shape = linear.bodies[0].shape.as_ref().unwrap();
    assert!(shape.tree_within(1.0, &linear.materials, 20_000).is_ok());
}

/// The estimate of a read of the reviewer's curved cube at their near tower (0.45, 0, 1.2), against
/// its read's distance from the same body at twice the resolution (its error to that order): the
/// estimate must cover it and be above 1e-9 (the curvature's bound is in it); a linear field's stays
/// under 1e-9, the quadrature's own (the control: where nothing is left out, nothing is added).
fn curved_estimate_covers(pitch: f64) {
    let at = [0.45, 0.0, 1.2];
    let get = |s: &SceneSpec| {
        let shots = shots(s).unwrap();
        let c = contribution(s, SourceId::Body(0), &shots, &|| false).unwrap();
        ([c.lower[0], c.upper[0]], c.estimate)
    };
    let (coarse, estimate) = get(&cube_scene(quadratic(), pitch, at));
    let (fine, _) = get(&cube_scene(quadratic(), 0.5 * pitch, at));
    let error = (coarse[0] - fine[0]).abs().max((coarse[1] - fine[1]).abs());
    eprintln!("curved cube at {at:?}, pitch {pitch}: read error {error:.2e}, estimate {estimate:.2e}");
    assert!(estimate >= error, "{estimate:e} < {error:e}");
    assert!(estimate > 1e-9, "the curvature's bound is in the estimate: {estimate:e}");
    let (_, linear) = get(&cube_scene(DensityFieldSpec::linear([300.0, 0.0, 400.0]), pitch, at));
    assert!(linear <= 1e-9, "a linear field leaves nothing out: {linear:e}");
}

#[test]
fn a_curved_field_reports_what_it_leaves_out() {
    // Quick: pitch 1/8 against 1/16 (64 and 512 leaves).
    curved_estimate_covers(1.0 / 8.0);
}

#[test]
fn slow_a_curved_field_reports_what_it_leaves_out_at_the_reviewers_pitch() {
    // Slow: pitch 1/16 against 1/32 (512 and 4,096 leaves), the review's.
    curved_estimate_covers(1.0 / 16.0);
}

// ------------------------------------------------------------------------------------------------
// I3 (the review): the refusals, each with its control.

/// Why `body 0` of `scene` is not read, the warnings' words; empty when it is read.
fn why_not(scene: &SceneSpec) -> String {
    let shots = shots(scene).unwrap();
    let c = contribution(scene, SourceId::Body(0), &shots, &|| false).unwrap();
    if c.settled {
        String::new()
    } else {
        c.warnings.iter().map(|w| w.text.clone()).collect::<Vec<_>>().join("; ")
    }
}

#[test]
fn a_turned_graded_body_is_refused_in_words() {
    // TASK-S6-09's turned read has no graded leaves: refused, never read as uniform. Control: the
    // same body unturned is read; a turned body without a field is read.
    let linear = DensityFieldSpec::linear([0.0, 0.0, 300.0]);
    let mut scene = cube_scene(linear.clone(), 0.125, [1.0, 0.0, 2.0]);
    assert_eq!(why_not(&scene), "");
    scene.bodies[0].orientation = Some(cav_sim::Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 30.0 });
    let why = why_not(&scene);
    assert!(
        why.contains(
            "a turned body whose material has a density field is not audited on a standalone body yet"
        ),
        "{why}"
    );
    let mut plain = cube_scene(linear.clone(), 0.125, [1.0, 0.0, 2.0]);
    plain.materials[0].field = None;
    plain.bodies[0].orientation = scene.bodies[0].orientation.clone();
    assert_eq!(why_not(&plain), "");

    // I2 (TASK-S6-10 review): a graded voxel body with `orientation: None` whose motion is `In` a
    // turned frame body is refused in words by `read::signal`, `leaf_phases_of` and `probe`, never
    // sent to `TreeBody::difference_turned`'s assertion panic.
    let mut framed = cube_scene(linear, 0.125, [0.0; 3]);
    let mut block = framed.bodies.pop().unwrap();
    block.orientation = None;
    block.motion = cav_sim::Motion::In {
        frame: "table".into(),
        motion: Box::new(cav_sim::Motion::Static { position: [1.0, 0.0, 2.0] }),
    };
    let mut table =
        cav_sim::BodySpec::moving("table", 1.0, cav_sim::Motion::Static { position: [4.0, 0.0, 0.0] });
    table.orientation = Some(cav_sim::Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 45.0 });
    framed.bodies = vec![table, block];
    assert_eq!(framed.validate(), Ok(()));
    let shots = shots(&framed).unwrap();
    let c = contribution(&framed, SourceId::Body(1), &shots, &|| false).unwrap();
    assert!(!c.settled);
    assert!(
        c.warnings.iter().any(|w| w.text.contains("a turned body whose material has a density field")),
        "{:?}",
        c.warnings
    );
    let signal = cav_sim::read::signal(&framed).unwrap();
    assert!(!signal.settled);
    let tree =
        framed.bodies[1].shape.as_ref().unwrap().tree(framed.bodies[1].mass, &framed.materials).unwrap();
    let at = framed.poses().position(1, 0.0);
    let leaf_err = cav_sim::voxel_view::leaf_phases_of(&framed, 1, &tree, at, 0, 0.0).unwrap_err();
    assert!(leaf_err.contains("a turned body whose material has a density field"), "{leaf_err}");
    let one_err =
        cav_sim::voxel_view::leaf_phase_of(&framed, 1, &tree, &tree.leaves[0], at, 0, 0.0).unwrap_err();
    assert!(one_err.contains("a turned body whose material has a density field"), "{one_err}");
    let probed = cav_sim::probe::probe(&framed, &[None, Some(std::sync::Arc::new(tree))], 0.0, at.to_array());
    assert!(
        probed.towers[0]
            .why
            .as_deref()
            .is_some_and(|w| w.contains("a turned body whose material has a density field")),
        "{probed:?}"
    );
    // Control: leaving the frame body unturned reads the graded rider cleanly.
    framed.bodies[0].orientation = None;
    let c_unturned = contribution(&framed, SourceId::Body(1), &shots, &|| false).unwrap();
    assert!(c_unturned.settled, "{:?}", c_unturned.warnings);
}

#[test]
fn a_world_material_cannot_carry_a_field() {
    // `world.materials[n].field` is refused by the scene's validation, naming the path. Control:
    // the same world without one validates.
    let mut scene = dev::world_box();
    assert_eq!(scene.validate(), Ok(()));
    scene.world.as_mut().unwrap().materials[0].field = Some(DensityFieldSpec::linear([0.0, 0.0, 100.0]));
    let why = scene.validate().unwrap_err().to_string();
    assert!(
        why.contains("world.materials[0].field") && why.contains("cannot carry a density field"),
        "{why}"
    );
}

#[test]
fn a_part_s_material_or_a_body_with_parts_cannot_carry_a_field() {
    // A part's material with a field, and a body with parts whose own material has one, are refused
    // in words. Control: the same parts with plain materials are voxelised.
    use cav_sim::shape::{PartKind, PartMode, PartSpec};
    let part = |material: Option<&str>| PartSpec {
        mode: PartMode::Add,
        material: material.map(str::to_owned),
        at: [0.3, 0.0, 0.0],
        kind: PartKind::Solid { shape: ShapeKind::Sphere { radius: 0.15 } },
    };
    let field = || Some(DensityFieldSpec::linear([0.0, 0.0, 100.0]));
    let mut other = MaterialSpec::plain("other", 4000.0, "#404040");
    let mut shape = ShapeSpec::new(ShapeKind::Cuboid { size: [0.4, 0.4, 0.4] }, 0.1, 1);
    shape.material = Some("rock".into());
    shape.parts = vec![part(Some("other"))];
    // (a) the part's material carries the field.
    other.field = field();
    let with_field = [material(None), other.clone()];
    let why = shape.tree(1.0, &with_field).unwrap_err();
    assert!(why.contains("a part's material cannot carry one yet") && why.contains("other"), "{why}");
    other.field = None;
    assert!(shape.tree(1.0, &[material(None), other.clone()]).is_ok(), "control: plain materials");
    // (b) the body's own material carries it, and it has parts.
    let why = shape.tree(1.0, &[material(field()), other.clone()]).unwrap_err();
    assert!(why.contains("a body with parts cannot carry one yet"), "{why}");
    shape.parts.clear();
    assert!(shape.tree(1.0, &[material(field())]).is_ok(), "control: no parts");
}

#[test]
fn an_exact_body_takes_only_a_linear_field() {
    // An `Exact` body with a polynomial of degree 2 is refused in words (its read is TASK-S6-16's
    // closed form, which is linear); degree 1 is read. Control: the linear one reads.
    let kind = ShapeKind::Platonic { solid: cav_sim::PlatonicSolid::Icosahedron, edge: 0.6 };
    let scene = |field| {
        scene_with(
            vec![material(Some(field))],
            vec![body(kind.clone(), 0.04, Representation::Exact, [1.2, 0.4, 2.5])],
        )
    };
    let why = why_not(&scene(quadratic()));
    assert!(why.contains("must be a polynomial of degree at most 1"), "{why}");
    assert_eq!(why_not(&scene(DensityFieldSpec::linear([0.0, 300.0, 500.0]))), "");
}

#[test]
fn a_curved_solid_s_cut_cells_cannot_be_graded() {
    // A sphere read by its cut cells (`Second`; `Pieces` is refused for it by the scene's own
    // validation) has curved pieces: a density field is refused in words, with what to do instead.
    // Control: a polyhedron (an icosahedron) read `Pieces` is graded, and the sphere read `Sampled`
    // is graded.
    let sphere = ShapeKind::Sphere { radius: 0.4 };
    let field = || Some(DensityFieldSpec::linear([0.0, 0.0, 200.0]));
    let tree = |kind: &ShapeKind, representation| {
        let s = scene_with(
            vec![material(field())],
            vec![body(kind.clone(), 0.1, representation, [1.0, 0.0, 2.0])],
        );
        s.bodies[0].shape.as_ref().unwrap().tree(1.0, &s.materials)
    };
    let why = tree(&sphere, Representation::Second).unwrap_err();
    assert!(why.contains("cut cells are not polyhedra") && why.contains("Sampled"), "{why}");
    assert!(tree(&sphere, Representation::Sampled).is_ok());
    let ico = ShapeKind::Platonic { solid: cav_sim::PlatonicSolid::Icosahedron, edge: 0.6 };
    assert!(tree(&ico, Representation::Pieces).is_ok());
}

// ------------------------------------------------------------------------------------------------
// I3 (the review): the Probe inside a graded floor slab, and a turned `Exact` body with a field.

/// The vertical field of a slab 4 m thick under `top` (height) at height `z` inside it, m/s²
/// upwards, by composite Simpson over the column's density `ρ₀ + γ·depth` (no closed form in it:
/// the reference is the matter above and below, summed): `−2πG (below − above)`.
fn slab_field_by_quadrature(rho: f64, gamma: f64, top: f64, thickness: f64, z: f64) -> f64 {
    let column = |from: f64, to: f64| {
        let n = 2000;
        let h = (to - from) / n as f64;
        let rho_at = |d: f64| rho + gamma * d;
        let mut sum = rho_at(from) + rho_at(to);
        for k in 1..n {
            sum += rho_at(from + h * k as f64) * if k % 2 == 1 { 4.0 } else { 2.0 };
        }
        sum * h / 3.0
    };
    let depth = top - z.clamp(top - thickness, top);
    -2.0 * std::f64::consts::PI * cav_core::constants::BIG_G * (column(depth, thickness) - column(0.0, depth))
}

#[test]
fn the_probe_inside_a_graded_slab_is_its_column() {
    // The Probe's field of a graded slab floor (density `ρ₀ + γ·depth`) at heights from its top
    // to its bottom, and clamped outside it, against the matter above and below summed by
    // quadrature: ≤ 1e-12 relative. Control: the slab at its top's density (no gradient) misses
    // at depth by ≥ 1e-3, so the test sees the gradient.
    let (rho, gamma) = (2400.0, 150.0);
    let graded = floor_scene(rho, Some(gamma));
    let plain = floor_scene(rho, None);
    let mut worst = 0f64;
    let mut control = 0f64;
    for z in [-0.2, -0.5, -1.2, -2.5, -3.9, -4.5, -6.0] {
        let want = slab_field_by_quadrature(rho, gamma, -0.5, 4.0, z);
        let got = cav_sim::probe::probe(&graded, &[], 0.0, [0.0, 0.0, z]).floor.expect("a slab")[2];
        worst = worst.max((got - want).abs() / want.abs());
        let flat = cav_sim::probe::probe(&plain, &[], 0.0, [0.0, 0.0, z]).floor.expect("a slab")[2];
        if (-4.0..=-1.0).contains(&z) {
            control = control.max((flat - want).abs() / want.abs());
        }
    }
    assert!(worst <= 1e-12, "{worst:e}");
    assert!(control >= 1e-3, "{control:e}");
}

#[test]
fn a_turned_exact_body_with_a_linear_field_is_the_unturned_one_rotated() {
    // TASK-S6-09's turned `Exact` read with TASK-S6-16's closed form: a body turned about the
    // vertical by θ at P, read by a tower at the origin, equals the same body unturned at P turned
    // about the origin by −θ (the whole scene rotated), at the three channels, to 1e-10 of the
    // phase (the two take different paths: the closed form along the arm line in the body's frame,
    // and the vertical code). Controls: the unturned body at P itself reads differently (the
    // turn matters); and without its gradient the turned body reads differently (the field does).
    let kind = ShapeKind::Platonic { solid: cav_sim::PlatonicSolid::Icosahedron, edge: 0.6 };
    let (theta, p) = (35.0_f64, [1.2, 0.4, 2.5]);
    let (s, c) = (theta.to_radians().sin(), theta.to_radians().cos());
    // The scene turned by −θ about the vertical through the origin: P ↦ R(−θ) P.
    let moved = [c * p[0] + s * p[1], -s * p[0] + c * p[1], p[2]];
    let field = || Some(DensityFieldSpec::linear([200.0, 300.0, 500.0]));
    let turned_scene = |at: [f64; 3], angle: f64, field| {
        let mut scene =
            scene_with(vec![material(field)], vec![body(kind.clone(), 0.04, Representation::Exact, at)]);
        if angle != 0.0 {
            scene.bodies[0].orientation = Some(cav_sim::Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle });
        }
        scene
    };
    let turned = read(&turned_scene(p, theta, field()));
    let rotated = read(&turned_scene(moved, 0.0, field()));
    let scale = turned[0].abs().max(turned[1].abs());
    let worst = (0..3).map(|k| (turned[k] - rotated[k]).abs()).fold(0.0, f64::max) / scale;
    eprintln!("turned against rotated: {worst:.2e}");
    assert!(worst <= 1e-10, "{worst:e}: {turned:?} {rotated:?}");
    let unturned = read(&turned_scene(p, 0.0, field()));
    let no_field = read(&turned_scene(p, theta, None));
    let miss = |a: &[f64; 3]| (0..3).map(|k| (a[k] - turned[k]).abs()).fold(0.0, f64::max) / scale;
    assert!(miss(&unturned) >= 1e-4, "the turn matters: {:e}", miss(&unturned));
    assert!(miss(&no_field) >= 1e-4, "the field matters: {:e}", miss(&no_field));
}

#[test]
fn the_probe_adds_a_graded_leaf_s_dipole_beyond_three_sides() {
    // M8 (the review): the Probe took every leaf for a uniform cube of its mass. A 0.5 m cube of
    // density `2500 + 2000 z` is one leaf (merged), and 3.5 m from it the field is its mass's plus
    // its dipole's: against the linear closed form (Holstein, TASK-S6-16) of the whole cube, the
    // probe is within 3e-4 relative (the octupole is left out) where the mean-density cube alone is
    // 5e-3 off. Control: that mean-density body (no field) misses by ≥ 2e-3.
    let rho = 2500.0;
    let scene = |field: Option<DensityFieldSpec>| {
        let mut m = MaterialSpec::plain("rock", rho, "#806040");
        m.field = field;
        let shape = {
            let mut s = ShapeSpec::new(ShapeKind::Cuboid { size: [0.5, 0.5, 0.5] }, 1.0 / 16.0, 1);
            s.material = Some("rock".into());
            s
        };
        scene_with(
            vec![m],
            vec![BodySpec::shaped("cube", 1.0, shape, Motion::Static { position: [0.0, 0.0, 0.0] })],
        )
    };
    let graded = scene(Some(DensityFieldSpec::linear([0.0, 0.0, 2000.0])));
    let plain = scene(None);
    let point = [3.0, 1.0, 1.5];
    let want = {
        let cube = cav_core::polyhedral::Faceted::from_cuboid(&cav_core::voxel::shape::Cuboid {
            centre: cav_core::Vec3::ZERO,
            half: cav_core::Vec3::new(0.25, 0.25, 0.25),
        })
        .unwrap();
        let p = cav_core::Vec3::from_array(point);
        cube.field_linear(rho, cav_core::Vec3::new(0.0, 0.0, 2000.0), p).attraction
            * cav_core::constants::BIG_G
    };
    let got = |s: &SceneSpec| cav_sim::probe::probe(s, &[], 0.0, point).g;
    let miss = |g: [f64; 3]| (cav_core::Vec3::from_array(g) - want).length() / want.length();
    let tree = graded.bodies[0].shape.as_ref().unwrap().tree(1.0, &graded.materials).unwrap();
    assert_eq!(tree.leaves.len(), 1, "one merged graded leaf");
    let (with, without) = (miss(got(&graded)), miss(got(&plain)));
    eprintln!("probe: graded {with:.2e}, mean-density {without:.2e}");
    assert!(with <= 3e-4, "{with:e}");
    assert!(without >= 2e-3, "{without:e}");
}

/// An icosahedron of edge 0.6 m, `quadratic()` over 2500 kg/m³, read `Pieces` at `pitch`: its tree,
/// at (0.45, 0, 0.9) from the tower.
fn pieces_tree(pitch: f64) -> (cav_core::voxel::VoxTree, Vec<cav_core::voxel::cut::PieceSolid>) {
    let kind = ShapeKind::Platonic { solid: cav_sim::PlatonicSolid::Icosahedron, edge: 0.6 };
    let s = scene_with(
        vec![material(Some(quadratic()))],
        vec![body(kind, pitch, Representation::Pieces, [0.0; 3])],
    );
    let shape = s.bodies[0].shape.as_ref().unwrap();
    let tree = shape.tree(1.0, &s.materials).unwrap();
    let solids =
        cav_core::voxel::cut::piece_solids(shape.kind.solid_drawn(pitch).unwrap().as_ref(), &tree).unwrap();
    (tree, solids)
}

#[test]
fn a_graded_pieces_body_s_cut_cells_are_in_the_ledger() {
    // M-a (the second review): the cut-cell part of `GradedLedger` (a graded `Pieces` cell read near
    // by its best linear density leaves its residual out, bounded by the piece's residual mass over
    // the distance from its cell). A graded icosahedron (edge 0.6 m, the quadratic) read `Pieces`
    // at 0.3 m and at 0.15 m, one shot at a coarse rule, the tower 0.45 m to the side and 0.9 m
    // below its centre: (1) the two trees' difference is within the two bounds added; (2) control:
    // with the cut cells' residual bounds set to 0 the coarse bound is below that difference (and
    // 100× lower than the whole), so it is the cut-cell part that covers it.
    use cav_core::Vec3;
    use cav_core::forward::{Instrument, Quadrature, Reader};
    use cav_core::voxel::kernel::TreeBody;
    let coarse =
        Instrument { quadrature: Quadrature::Gauss { order: 6, panel: 0.4 }, ..Instrument::aion10() };
    let reader = Reader::new(coarse);
    let tower = Vec3::new(-1.1, 0.0, -1.0);
    let body = |pitch: f64, cut_residual: bool| {
        let (mut tree, solids) = pieces_tree(pitch);
        if !cut_residual {
            for cut in tree.cuts.clone() {
                let n = tree.leaves.binary_search_by_key(&cut.key, |l| l.key).unwrap();
                tree.graded_residual[n] = 0.0;
            }
        }
        (TreeBody::with_pieces(&tree, solids, |_| Vec3::ZERO), tree.cuts.len())
    };
    let read = |b: &TreeBody<_>| {
        let r = reader.read(tower, b, 10.0);
        [r.lower, r.upper, r.lower - r.upper]
    };
    let bound = |b: &TreeBody<_>| {
        let r = reader.read(tower, &b.graded_ledger().unwrap(), 10.0);
        r.lower.abs() + r.upper.abs()
    };
    let ((c, cuts), (f, _), (c0, _)) = (body(0.3, true), body(0.15, true), body(0.3, false));
    assert!(cuts > 10, "{cuts} cut cells");
    let error = (0..3).map(|k| (read(&c)[k] - read(&f)[k]).abs()).fold(0.0, f64::max);
    let (bc, bf, bc0) = (bound(&c), bound(&f), bound(&c0));
    eprintln!(
        "cut cells: error {error:.2e}, bounds {bc:.2e} + {bf:.2e}; without the cut cells' term {bc0:.2e}"
    );
    assert!(error <= bc + bf, "(1)");
    assert!(bc0 * 100.0 <= bc, "(2) the cut cells are most of the bound: {bc0:e} of {bc:e}");
}

#[test]
fn slow_a_curved_field_near_a_tower_says_why_it_did_not_settle() {
    // M-b (the second review): a curved field on a body 0.6 m from a tower (an icosahedron of edge
    // 0.6 m at 0.2 m, read `Sampled`, at (0.6, 0, 1.2)) comes back not settled, with an estimate
    // dominated by the bound. Why: each graded leaf's residual enters the read within two
    // half-diagonals of an arm point, a step of order 1e-6 rad that the flight's rules cannot settle
    // to 1e-10, and the estimate has the bound on what the read leaves out added to it. The warning
    // now says so. Control: the same body with a linear field settles, and its warning (none) has
    // not those words.
    let kind = ShapeKind::Platonic { solid: cav_sim::PlatonicSolid::Icosahedron, edge: 0.6 };
    let words = |field: DensityFieldSpec| {
        let s = scene_with(
            vec![material(Some(field))],
            vec![body(kind.clone(), 0.2, Representation::Sampled, [0.6, 0.0, 1.2])],
        );
        let shots = shots(&s).unwrap();
        let c = contribution(&s, SourceId::Body(0), &shots, &|| false).unwrap();
        (c.settled, c.warnings.iter().map(|w| w.text.clone()).collect::<Vec<_>>().join("; "))
    };
    let (settled, why) = words(quadratic());
    assert!(
        !settled && why.contains("did not settle") && why.contains("its density field has curvature"),
        "{why}"
    );
    let (settled, why) = words(DensityFieldSpec::linear([0.0, 300.0, 500.0]));
    assert!(settled && !why.contains("curvature"), "{why}");
}
