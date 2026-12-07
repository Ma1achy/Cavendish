//! TASK-S7-09 (`docs/slices/S7.md` §2 "The spec", rows U1 to U3, X1, X4, X9): the spec of rigid
//! dynamics: `BodySpec.contact`, `SceneSpec.dynamics` with its tiers, the friction and
//! restitution of materials and the floor, and the key of the dynamics stage. No solver is here
//! (TASK-S7-01); this is what a scene may say, what is refused in words, and when the stage's
//! key moves. Every test has a control arm that fails when the property is broken.
//!
//! **Criteria, written before anything was measured.**
//! - *Old files keep their bytes.* Every library scene saved as RON and as JSON holds none of the
//!   new fields' names, loads and saves to the same bytes, and has no dynamics key (the stage does
//!   not run). Control: the same scene with `contact` on a body writes the field, round-trips, and
//!   has a key.
//! - *Refusals are in words.* Each wrong value below is refused with the quoted words in its
//!   message, naming the path; the same scene with the value right is accepted (the control).
//! - *The pair rules.* `pair_friction(a, b)` is `√(ab)` within 1 ulp and an unset side is 0.5;
//!   `pair_restitution` is the larger, an unset side 0. Control: the arithmetic mean differs from
//!   `√(ab)` by at least 0.05 for (0.8, 0.2).
//! - *Tiers are exact.* Each tier's frame and substep are powers of two (the mantissa of the
//!   `f64` is 1), `Standard`'s `h` is exactly 2⁻¹⁰ and `Reference`'s 2⁻¹², and `at + n·h` is
//!   exact in `f64` for `n` up to 2²⁴; 3, 24 and 128 substeps are refused. Control: a frame split
//!   in three does not multiply back to the frame.
//! - *The key moves when it should and not otherwise.* Changing: a contact body's mass, motion,
//!   `contact`, material friction (of a material that body is made of), the floor's friction, the
//!   dynamics' tier (to another run), gravity, the world; each changes the key. Not changing: a
//!   body's label, folder and channel, a tower's place, the scene's name, duration, a body without
//!   `contact`, a material no contact body is made of, writing the default dynamics out in full,
//!   a `Custom` tier that is `Preview`'s numbers. Control: a key that hashed the whole scene would
//!   move on the second list (the test builds it and shows it).

use cav_core::time::Time;
use cav_sim::dynamics::{
    DEFAULT_FRICTION, DEFAULT_RESTITUTION, MAX_SUBSTEPS, key_of, pair_friction, pair_restitution,
};
use cav_sim::{BodySpec, Collider, ContactSpec, DynamicsSpec, SceneSpec, SleepSpec, Tier};

/// The text of every new field's name, as a file would hold it.
const NEW_FIELDS: [&str; 7] =
    ["contact", "dynamics", "friction", "restitution", "collider", "exact_ratio", "sleep"];

/// A scene with a thrown box on a floor: the smallest scene that runs the dynamics.
fn dropping() -> SceneSpec {
    let mut spec = cav_sim::load("room").unwrap();
    assert!(!spec.array.towers.is_empty(), "the scene has towers, so that moving one is an edit");
    let (_, value) = cav_sim::dynamics::spawn_with_contact(
        &spec,
        "box",
        [0.0, 0.0, 3.0],
        [0.0; 3],
        [0.0; 3],
        Time::from_seconds(0.0),
        false,
    )
    .unwrap();
    spec.bodies.push(serde_json::from_value(value).unwrap());
    spec.floor = Some(cav_sim::spec::FloorSpec {
        height: -1.0,
        kind: cav_sim::spec::FloorKind::HalfSpace,
        density: 2400.0,
        gradient: None,
        friction: Some(0.6),
        restitution: Some(0.1),
    });
    spec.validate().unwrap();
    spec
}

/// An edit made to a valid scene.
type Edit = Box<dyn Fn(&mut SceneSpec)>;

fn refused(spec: &SceneSpec) -> String {
    spec.validate().expect_err("the scene should be refused").0
}

#[test]
fn old_files_keep_their_bytes_and_run_nothing() {
    for scene in cav_sim::LIBRARY {
        let spec = cav_sim::load(scene.name).unwrap();
        let (ron, json) = (spec.to_ron(), spec.to_json());
        for field in NEW_FIELDS {
            assert!(!ron.contains(&format!("{field}:")), "{}: `{field}` in its RON", scene.name);
            assert!(!json.contains(&format!("\"{field}\"")), "{}: `{field}` in its JSON", scene.name);
        }
        let again = SceneSpec::from_ron(&ron).unwrap();
        assert_eq!((again.to_ron(), again.to_json()), (ron, json), "{} does not round-trip", scene.name);
        assert_eq!(key_of(&spec), None, "{}: the stage would run", scene.name);
    }
    // Control: with `contact` the field is written, round-trips, and the stage has a key.
    let spec = dropping();
    let ron = spec.to_ron();
    assert!(ron.contains("contact:") && ron.contains("friction:") && ron.contains("restitution:"), "{ron}");
    assert_eq!(SceneSpec::from_ron(&ron).unwrap(), spec);
    assert!(key_of(&spec).is_some());
}

#[test]
fn what_is_wrong_is_refused_in_words() {
    let base = dropping();
    let live_index = base.bodies.len() - 1;
    // (what is done to the valid scene, the words the refusal must hold)
    let cases: Vec<(&str, Edit, &str)> = vec![
        (
            "analytic on a cylinder",
            Box::new(move |s| {
                let (_, v) = cav_sim::starters::make(s, "cylinder", [0.0; 3]).unwrap();
                let mut body: BodySpec = serde_json::from_value(v).unwrap();
                body.contact =
                    Some(ContactSpec { collider: Collider::Analytic, ..ContactSpec::default() }.into());
                s.bodies.push(body);
            }),
            "`Analytic` is for a sphere or a cuboid",
        ),
        (
            "restitution above 1",
            Box::new(move |s| {
                s.bodies[live_index].contact.as_mut().unwrap().edit(|c| c.restitution = Some(1.5))
            }),
            "contact.restitution",
        ),
        (
            "friction above 5",
            Box::new(move |s| {
                s.bodies[live_index].contact.as_mut().unwrap().edit(|c| c.friction = Some(5.5))
            }),
            "contact.friction",
        ),
        (
            "a negative floor friction",
            Box::new(|s| s.floor.as_mut().unwrap().friction = Some(-0.1)),
            "floor.friction",
        ),
        (
            "a floor restitution above 1",
            Box::new(|s| s.floor.as_mut().unwrap().restitution = Some(2.0)),
            "floor.restitution",
        ),
        (
            "a material friction above 5",
            Box::new(|s| {
                let mut m = cav_sim::materials::library()[0].clone();
                m.label = "slick".into();
                m.friction = Some(9.0);
                s.materials.push(m);
            }),
            "materials[0].friction",
        ),
        (
            "three substeps",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec {
                    tier: Tier::Custom { frame_log2: 8, substeps: 3 },
                    ..DynamicsSpec::default()
                });
            }),
            "not a power of two",
        ),
        (
            "a frame of 2^-20 s",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec {
                    tier: Tier::Custom { frame_log2: 20, substeps: 4 },
                    ..DynamicsSpec::default()
                });
            }),
            "frame_log2",
        ),
        (
            "an exact ratio below 1",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec { exact_ratio: Some(0.5), ..DynamicsSpec::default() })
            }),
            "dynamics.exact_ratio",
        ),
        (
            "a sleep speed of zero",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec {
                    sleep: Some(SleepSpec { speed: 0.0, ..SleepSpec::default() }),
                    ..DynamicsSpec::default()
                });
            }),
            "dynamics.sleep.speed",
        ),
        (
            "a gravity that is not a number",
            Box::new(|s| {
                s.dynamics =
                    Some(DynamicsSpec { gravity: Some([0.0, f64::NAN, 0.0]), ..DynamicsSpec::default() })
            }),
            "dynamics.gravity",
        ),
        (
            "a body that vanishes before it appears",
            Box::new(move |s| s.bodies[live_index].vanishes = Some(-1.0)),
            "not later than `appears`",
        ),
        (
            "a live body that vanishes before it is thrown",
            Box::new(move |s| {
                s.bodies[live_index].appears = None;
                s.bodies[live_index].vanishes = Some(-1.0);
            }),
            "must exist for some time",
        ),
        (
            "a live body that weighs nothing",
            Box::new(move |s| {
                let mut dust = cav_sim::materials::library()[0].clone();
                dust.label = "dust".into();
                dust.density = 0.0;
                s.materials.push(dust);
                s.bodies[live_index].shape.as_mut().unwrap().material = Some("dust".into());
            }),
            "weigh 0 kg",
        ),
    ];
    for (what, edit, words) in &cases {
        let mut spec = base.clone();
        edit(&mut spec);
        let why = refused(&spec);
        assert!(why.contains(words), "{what}: `{words}` not in `{why}`");
    }
    // Control: each right value is accepted: the base itself, a cuboid and a sphere analytically,
    // the edges of every range, and a `Custom` tier of powers of two.
    assert!(base.validate().is_ok());
    let mut edge = base;
    edge.bodies[live_index].contact = Some(
        ContactSpec { collider: Collider::Analytic, friction: Some(5.0), restitution: Some(1.0) }.into(),
    );
    edge.dynamics = Some(DynamicsSpec {
        tier: Tier::Custom { frame_log2: 12, substeps: MAX_SUBSTEPS },
        exact_ratio: Some(1.0),
        ..DynamicsSpec::default()
    });
    assert_eq!(edge.validate(), Ok(()));
    for substeps in [3, 24, 0, 128] {
        let tier = Tier::Custom { frame_log2: 8, substeps };
        assert!(tier.validate("t").is_err(), "{substeps} substeps are not a power of two from 1 to 64");
    }
}

#[test]
fn a_pair_rubs_by_the_geometric_mean_and_bounces_by_the_larger() {
    let close = |a: f64, b: f64| (a - b).abs() <= f64::EPSILON * a.abs().max(b.abs());
    assert!(close(pair_friction(Some(0.8), Some(0.2)), 0.4));
    assert!(close(pair_friction(Some(0.5), Some(0.5)), 0.5));
    assert_eq!(pair_friction(None, None), DEFAULT_FRICTION);
    assert!(close(pair_friction(Some(0.8), None), (0.8_f64 * DEFAULT_FRICTION).sqrt()));
    assert_eq!(pair_friction(Some(0.0), Some(5.0)), 0.0, "a perfectly slippery face makes the pair slippery");
    assert_eq!(pair_restitution(Some(0.3), Some(0.8)), 0.8);
    assert_eq!(pair_restitution(Some(0.3), None), 0.3);
    assert_eq!(pair_restitution(None, None), DEFAULT_RESTITUTION);
    // Control: the arithmetic mean is another number, so the rule is tested, not just exercised.
    assert!((0.5_f64 * (0.8 + 0.2) - pair_friction(Some(0.8), Some(0.2))).abs() >= 0.05);
}

#[test]
fn tiers_are_exact_powers_of_two() {
    let tiers =
        [Tier::Preview, Tier::Standard, Tier::Reference, Tier::Custom { frame_log2: 6, substeps: 32 }];
    for tier in tiers {
        let mantissa_is_one = |x: f64| x.to_bits() & ((1_u64 << 52) - 1) == 0;
        let (frame, h) = (tier.frame(), tier.substep());
        assert!(mantissa_is_one(frame) && mantissa_is_one(h), "{}: {frame} {h}", tier.name());
        assert_eq!(h * f64::from(tier.substeps()), frame, "{}", tier.name());
        // `at + n·h` is exact: the sum of a dyadic start and `n` substeps has no rounding.
        let at = 1_048_576.0 + 7.0 * frame;
        for n in [1_u32, 3, 1000, 1 << 20, 1 << 24] {
            let stepped = at + f64::from(n) * h;
            assert_eq!(stepped - at, f64::from(n) * h, "{} n={n}", tier.name());
        }
        assert_eq!(tier.validate("t"), Ok(()));
    }
    assert_eq!(Tier::Standard.substep(), 2.0_f64.powi(-10));
    assert_eq!(Tier::Reference.substep(), 2.0_f64.powi(-12));
    assert_eq!(Tier::Preview.substep(), 2.0_f64.powi(-8));
    assert_eq!((Tier::default(), DynamicsSpec::default().tier), (Tier::Standard, Tier::Standard));
    // Control: a frame split in three has no short mantissa, and `at + n·h` rounds for some `n`.
    let third = Tier::Standard.frame() / 3.0;
    let at = 1_048_576.0;
    assert!(third.to_bits() & ((1_u64 << 52) - 1) != 0);
    assert!((1..=1000).any(|n| (at + f64::from(n) * third) - at != f64::from(n) * third));
}

/// Every edit that must move the key, and every edit that must not.
#[test]
fn the_key_moves_when_the_run_could_and_not_otherwise() {
    let mut base = dropping();
    // A second body, without `contact`, and a material only it is made of.
    let mut plain = base.bodies[0].clone();
    plain.label = "bystander".into();
    plain.contact = None;
    let mut made = cav_sim::materials::library()[1].clone();
    made.label = "bystander material".into();
    base.materials.push(made);
    base.bodies.push(plain);
    base.validate().unwrap();
    let key = key_of(&base).unwrap();
    let live = 0;
    let moves: Vec<(&str, Edit)> = vec![
        ("mass", Box::new(move |s| s.bodies[live].mass += 1.0)),
        (
            "motion",
            Box::new(move |s| {
                if let cav_sim::Motion::Live(l) = &mut s.bodies[live].motion {
                    l.state.velocity[0] = 1.0;
                }
            }),
        ),
        (
            "contact friction",
            Box::new(move |s| s.bodies[live].contact.as_mut().unwrap().edit(|c| c.friction = Some(0.9))),
        ),
        (
            "contact collider",
            Box::new(move |s| {
                s.bodies[live].contact.as_mut().unwrap().edit(|c| c.collider = Collider::Analytic)
            }),
        ),
        ("a world added", Box::new(|s| s.world = cav_sim::dev::world_box().world)),
        ("floor friction", Box::new(|s| s.floor.as_mut().unwrap().friction = Some(0.2))),
        ("floor restitution", Box::new(|s| s.floor.as_mut().unwrap().restitution = Some(0.9))),
        ("floor height", Box::new(|s| s.floor.as_mut().unwrap().height = -2.0)),
        (
            "tier",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec { tier: Tier::Reference, ..DynamicsSpec::default() })
            }),
        ),
        (
            "gravity",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec { gravity: Some([1.0, 0.0, -9.7]), ..DynamicsSpec::default() })
            }),
        ),
        ("site gravity", Box::new(|s| s.array.instrument.gravity = 3.7)),
        (
            "sleep",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec {
                    sleep: Some(SleepSpec { time: 0.25, ..SleepSpec::default() }),
                    ..DynamicsSpec::default()
                });
            }),
        ),
        (
            "exact ratio",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec { exact_ratio: Some(10.0), ..DynamicsSpec::default() })
            }),
        ),
        (
            "the material a contact body is made of",
            Box::new(move |s| {
                let shape = s.bodies[live].shape.as_mut().unwrap();
                let name = shape.material.clone().unwrap_or_else(|| "steel".into());
                shape.material = Some(name.clone());
                let mut m = cav_sim::materials::find(&s.materials, &name).unwrap().clone();
                m.friction = Some(0.123);
                s.materials.retain(|x| x.label != name);
                s.materials.push(m);
            }),
        ),
    ];
    for (what, edit) in &moves {
        let mut spec = base.clone();
        edit(&mut spec);
        assert_ne!(key_of(&spec), Some(key), "`{what}` must move the key");
    }
    let still: Vec<(&str, Edit)> = vec![
        ("a body's label", Box::new(move |s| s.bodies[live].label = "renamed".into())),
        ("the scene's name", Box::new(|s| s.name = "another".into())),
        ("the scene's duration", Box::new(|s| s.duration += 5.0)),
        (
            "a tower's place",
            Box::new(|s| {
                if let Some(t) = s.array.towers.first_mut() {
                    t.position[0] += 1.0;
                }
            }),
        ),
        ("a body without contact", Box::new(|s| s.bodies[1].mass += 3.0)),
        (
            "a material no contact body is made of",
            Box::new(|s| {
                s.materials.iter_mut().find(|m| m.label == "bystander material").unwrap().friction =
                    Some(0.77);
            }),
        ),
        (
            "the default dynamics written out",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec {
                    tier: Tier::Standard,
                    gravity: Some([0.0, 0.0, -s.array.instrument.gravity]),
                    sleep: Some(SleepSpec::default()),
                    exact_ratio: Some(cav_sim::dynamics::DEFAULT_EXACT_RATIO),
                });
            }),
        ),
        (
            "a Custom tier of Standard's numbers",
            Box::new(|s| {
                s.dynamics = Some(DynamicsSpec {
                    tier: Tier::Custom { frame_log2: 8, substeps: 4 },
                    ..DynamicsSpec::default()
                });
            }),
        ),
        ("the floor's density", Box::new(|s| s.floor.as_mut().unwrap().density = 3000.0)),
    ];
    // The control key: the hash of the whole scene's JSON moves for every edit in `still`.
    let whole = |s: &SceneSpec| s.to_json();
    for (what, edit) in &still {
        let mut spec = base.clone();
        edit(&mut spec);
        assert_eq!(key_of(&spec), Some(key), "`{what}` must leave the key as it was");
        assert_ne!(whole(&spec), whole(&base), "control: the whole-scene text moves for `{what}`");
    }
    // And a scene that loses its last `contact` has no key.
    let mut none = base;
    none.bodies[live].contact = None;
    assert_eq!(key_of(&none), None);
}

#[test]
fn a_body_says_what_part_it_plays() {
    use cav_sim::ContactRole;
    let spec = dropping();
    assert_eq!(spec.contact_bodies(), vec![(spec.bodies.len() - 1, ContactRole::Dynamic)]);
    let mut platform = spec.bodies[0].clone();
    platform.label = "platform".into();
    platform.motion =
        cav_sim::Motion::Linear { centre: [0.0; 3], amplitude: [1.0, 0.0, 0.0], frequency: 0.2, phase: 0.0 };
    assert_eq!(platform.contact_role(), ContactRole::Kinematic);
    platform.motion = cav_sim::Motion::Static { position: [0.0; 3] };
    assert_eq!(platform.contact_role(), ContactRole::Static);
    // `Analytic` is for a sphere or a cuboid, one part: a sphere starter, a `radius` sphere, a box.
    let solid = |name: &str| -> BodySpec {
        let (_, v) = cav_sim::starters::make(&spec, name, [0.0; 3]).unwrap();
        serde_json::from_value(v).unwrap()
    };
    assert!(solid("analytic-sphere").is_analytic_solid() && solid("box").is_analytic_solid());
    assert!(solid("sphere").is_analytic_solid());
    assert!(!solid("cylinder").is_analytic_solid() && !solid("point-mass").is_analytic_solid());
}

/// Windows verification of PR 385: a body's `contact` must cost a body that has none nothing the
/// undo history can see (it holds a scene whole, a thousand bodies at a time).
/// Criterion, written before measuring: `Option<ContactRef>` is four bytes (it sits in the
/// padding `BodySpec` already had: `slow_the_undo_history_is_bounded_by_bytes` in `cav-memtest` is
/// the whole-scene guard, 490 kB over with the value inline and 77 kB over boxed); equal values
/// share one handle; a handle compares, serialises and reads back as its value; a value changed
/// through `edit` is another handle and leaves the first alone. Control arms: the value inline is
/// 32 bytes or more, boxed 8, and two different values are different handles. Mutant: `contact`
/// as `Option<ContactSpec>` fails the size assertion (and the memtest).
#[test]
fn a_body_without_contact_costs_nothing_per_body() {
    use cav_sim::ContactRef;
    assert_eq!(std::mem::size_of::<Option<ContactRef>>(), 4);
    assert!(std::mem::size_of::<Option<ContactSpec>>() >= 32, "the inline value, the control");
    assert_eq!(std::mem::size_of::<Option<Box<ContactSpec>>>(), 8, "the boxed value, the control");
    let spec = ContactSpec { collider: Collider::Analytic, friction: Some(0.25), restitution: None };
    let (a, b) = (ContactRef::new(spec).unwrap(), ContactRef::new(spec).unwrap());
    assert_eq!(a, b);
    assert_eq!(a.get(), spec);
    let json = serde_json::to_string(&a).unwrap();
    assert_eq!(json, serde_json::to_string(&spec).unwrap(), "written as the value");
    assert_eq!(serde_json::from_str::<ContactRef>(&json).unwrap(), a);
    assert!(serde_json::from_str::<ContactRef>(r#"{"friction":1,"stiction":2}"#).is_err(), "unknown field");
    let mut c = a;
    c.edit(|v| v.friction = Some(0.75));
    assert_ne!(c, a, "control: another value is another handle");
    assert_eq!((a.get().friction, c.get().friction), (Some(0.25), Some(0.75)));
}
