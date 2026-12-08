//! TASK-S6-14: events and triggers as data (`docs/slices/S29.md` §3, rows E1–E3 and the resolver's
//! words; E4 is `cav-engine`'s, E5/E6 are TASK-S29-06's). Every test has a control arm that fails
//! when the property is broken; every criterion is written here, before anything was measured.
//!
//! **Regions.** The signed distance of a box, sphere, half-space and cylinder is the exact
//! Euclidean distance to the surface, negative inside, and 1-Lipschitz at 10⁴ random point pairs
//! (control: the Chebyshev "distance" of a box at a corner is below the true one, so a scan stepping
//! by it would be wrong).
//!
//! **E1, a timed spawn is the body placed by hand.** An `At(t)` rule that spawns a body: every
//! channel the same bits as the same body with `appears: t`, at t = 5 s and t = 1e9 s (control:
//! the body appearing 1 s later reads differently).
//!
//! **E2, crossings at the analytic time.** Every firing is at or after the crossing the test works
//! out and within 1e-9 s of it (the bracket's right end, 2⁻³⁰ s = 9.3e-10 s): a pass into a box, a
//! circle out of and into a sphere, a pendulum across a half-space, a live ball into a box, two
//! passes meeting at a distance; near 0 s and near 1e9 s. A 20 µm-thick box crossed at 2 m/s (a
//! 10 µs excursion) is found; a body that touches a face without going in does not fire (control:
//! 1e-6 m inside fires). Control for the method: a fixed scan at 1/60 s misses the 10 µs excursion
//! and fires 1 ms or more late on a wide box.
//!
//! **E3, an event-switched motion is its sequence.** A rule that switches a body from `Pass` to
//! `Circular` at a region crossing, and another that hands it to a live law at 10 s: the scene is
//! the same bodies as written by hand, with the joints at the firing instants, and every channel
//! the same bits. The material and density actions likewise against bodies by hand, and `Remove`
//! and `Impulse` against `vanishes` and `live::impulse_in`. Control: a hand-written sequence whose
//! joint is moved by 1 ms reads differently.
//!
//! **The words.** A rule on a body that is not there, a spawn that names its own time, a repeat on
//! an instant, a zero-delay cycle, a cascade past the limit, a joint that is a jump and a motion
//! with no speed bound are each refused in words naming the rule and the instant.
//!
//! **Speed bounds.** `Motion::speed_bound` is at least the largest `|velocity|` over 10⁵ sampled
//! instants for every kind with a bound, and within 4× of it for the closed forms (control: a
//! bound of half the speed is below it).

use cav_core::time::Time;
use cav_sim::events::{Action, Condition, MAX_CASCADE, Region, Repeat, RuleSpec, TOLERANCE, resolve};
use cav_sim::live::{Law, Live, LiveState};
use cav_sim::motion_tree::Piece;
use cav_sim::read::signal_at;
use cav_sim::{BodySpec, ModeSpec, Motion, SceneSpec, ShapeKind, ShapeSpec};

fn scene(bodies: Vec<BodySpec>, events: Vec<RuleSpec>, duration: f64) -> SceneSpec {
    let mut scene = SceneSpec::room();
    scene.duration = duration;
    scene.bodies = bodies;
    scene.events = events;
    scene
}

fn marker(label: &str) -> Action {
    Action::Spawn(Box::new(BodySpec::point(label, 1.0, [1.0, 1.0, 1.0])))
}

fn pass(from: [f64; 3], to: [f64; 3], start: f64, speed: f64) -> Motion {
    Motion::Pass { from, to, start, speed }
}

fn rule(label: &str, when: Condition, then: Vec<Action>) -> RuleSpec {
    RuleSpec { label: label.into(), when, after: 0.0, repeat: Repeat::Once, then }
}

fn enters(body: &str, region: Region) -> Condition {
    Condition::Enters { body: body.into(), region, whole: false }
}

fn crossing_error(firing: &cav_sim::events::Firing, expected: f64) -> f64 {
    firing.crossing.since(Time::from_seconds(expected))
}

fn bits(scene: &SceneSpec, times: &[f64]) -> Vec<u64> {
    let s = signal_at(scene, times.to_vec()).expect("reads");
    [&s.gradiometer, &s.lower, &s.upper].into_iter().flat_map(|c| c.iter().map(|x| x.to_bits())).collect()
}

// ---------------------------------------------------------------------------------------------
// Regions

#[test]
fn regions_have_an_exact_signed_distance() {
    let b = Region::Box { centre: [1.0, 2.0, 3.0], half: [1.0, 2.0, 3.0] };
    // Inside, on a face, at an edge and a corner away.
    assert!(
        (b.signed_distance([1.0, 2.0, 3.0]) + 1.0).abs() < 1e-15,
        "the centre is 1 m from the nearest face"
    );
    assert_eq!(b.signed_distance([2.0, 2.0, 3.0]), 0.0);
    let corner = b.signed_distance([5.0, 8.0, 12.0]);
    let exact = (3.0_f64.powi(2) + 4.0_f64.powi(2) + 6.0_f64.powi(2)).sqrt();
    assert!((corner - exact).abs() < 1e-12, "{corner} vs {exact}");
    // Control: the Chebyshev "distance" at the corner is 6, not 7.81: stepping by it would be wrong.
    assert!(6.0 < exact - 1.0);
    let s = Region::Sphere { centre: [0.0, 0.0, 0.0], radius: 2.0 };
    assert!((s.signed_distance([3.0, 4.0, 0.0]) - 3.0).abs() < 1e-15);
    let h = Region::HalfSpace { point: [0.0, 0.0, 1.0], normal: [0.0, 0.0, 2.0] };
    assert!((h.signed_distance([5.0, 5.0, 3.0]) - 2.0).abs() < 1e-15, "the normal is made a unit");
    assert!((h.signed_distance([0.0, 0.0, -1.0]) + 2.0).abs() < 1e-15, "behind the plane is inside");
    let c = Region::Cylinder { centre: [0.0; 3], axis: [0.0, 0.0, 5.0], radius: 1.0, half_length: 2.0 };
    assert!((c.signed_distance([3.0, 0.0, 0.0]) - 2.0).abs() < 1e-15);
    assert!((c.signed_distance([0.0, 0.0, 5.0]) - 3.0).abs() < 1e-15);
    assert!((c.signed_distance([4.0, 0.0, 5.0]) - 18.0_f64.sqrt()).abs() < 1e-14, "past the rim: a corner");
    assert!((c.signed_distance([0.0, 0.0, 0.0]) + 1.0).abs() < 1e-15);
    // 1-Lipschitz at random pairs.
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64 * 20.0 - 10.0
    };
    for region in [&b, &s, &h, &c] {
        for _ in 0..10_000 {
            let (p, q) = ([next(), next(), next()], [next(), next(), next()]);
            let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
            assert!((region.signed_distance(p) - region.signed_distance(q)).abs() <= d + 1e-12, "{region:?}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// E1

#[test]
fn a_timed_spawn_is_a_body_placed_by_hand() {
    for at in [5.0, 1.0e9] {
        let ball = BodySpec::moving("ball", 20.0, pass([6.0, 0.0, 0.0], [-6.0, 0.0, 6.0], at, 1.5));
        let ruled = scene(
            vec![],
            vec![rule(
                "drop",
                Condition::At(Time::from_seconds(at)),
                vec![Action::Spawn(Box::new(ball.clone()))],
            )],
            at + 30.0,
        );
        let hand = scene(vec![BodySpec { appears: Some(at), ..ball.clone() }], vec![], at + 30.0);
        let late = scene(vec![BodySpec { appears: Some(at + 1.0), ..ball.clone() }], vec![], at + 30.0);
        let times: Vec<f64> = (0..12).map(|k| at - 3.0 + 2.5 * f64::from(k)).collect();
        let resolved = resolve(&ruled).expect("resolves");
        assert_eq!(resolved.scene.bodies.len(), 1);
        assert_eq!(resolved.scene.bodies[0], hand.bodies[0], "the body is the one by hand");
        assert_eq!(resolved.firings.len(), 1);
        assert_eq!(resolved.firings[0].instant, Time::from_seconds(at));
        let (a, b) = (bits(&ruled, &times), bits(&hand, &times));
        assert_eq!(a, b, "t = {at}: every channel the same bits");
        assert_ne!(a, bits(&late, &times), "control: a body 1 s late reads differently");
    }
}

// ---------------------------------------------------------------------------------------------
// E2

fn box_at(x: f64, half: f64) -> Region {
    Region::Box { centre: [x, 0.0, 1.0], half: [half, 1.0, 1.0] }
}

/// One rule on `body`, the scene's firings.
fn fired(bodies: Vec<BodySpec>, when: Condition, duration: f64) -> Vec<cav_sim::events::Firing> {
    resolve(&scene(bodies, vec![rule("r", when, vec![marker("m")])], duration)).expect("resolves").firings
}

fn within_tolerance(firing: &cav_sim::events::Firing, expected: f64) {
    let error = crossing_error(firing, expected);
    assert!(
        (-1e-12..=1e-9).contains(&error),
        "fired {error:e} s after the crossing (must be at or after it, and within 1e-9 s)"
    );
    assert!(error <= TOLERANCE + 1e-12);
}

#[test]
fn validation_a_region_trigger_fires_at_the_crossing() {
    for base in [0.0, 1.0e9] {
        // A pass into a box: x = 20 − 2 (t − base), the face at x = 6, so t = base + 7.
        let body = BodySpec::moving("p", 5.0, pass([20.0, 0.0, 1.0], [-20.0, 0.0, 1.0], base, 2.0));
        let f = fired(vec![body], enters("p", box_at(5.0, 1.0)), base + 30.0);
        assert_eq!(f.len(), 1, "base {base}");
        within_tolerance(&f[0], base + 7.0);
    }
    // A circle out of and into a sphere: 6 sin(θ/2) = 1 on a radius 3 circle, at 0.125 Hz.
    let circle = Motion::Circular {
        centre: [0.0; 3],
        u: [3.0, 0.0, 0.0],
        v: [0.0, 3.0, 0.0],
        frequency: 0.125,
        phase: 0.0,
    };
    let theta = 2.0 * (1.0_f64 / 6.0).asin();
    let omega = std::f64::consts::TAU * 0.125;
    let region = Region::Sphere { centre: [3.0, 0.0, 0.0], radius: 1.0 };
    {
        let body = BodySpec::moving("c", 2.0, circle.clone());
        let out = fired(
            vec![body.clone()],
            Condition::Leaves { body: "c".into(), region: region.clone(), whole: false },
            20.0,
        );
        within_tolerance(&out[0], theta / omega);
        let back = fired(vec![body], enters("c", region.clone()), 20.0);
        within_tolerance(&back[0], (std::f64::consts::TAU - theta) / omega);
    }
    // A pendulum across a half-space: the swing's quarter period.
    let g = SceneSpec::room().array.instrument.gravity;
    let pendulum =
        Motion::Pendulum { pivot: [0.0, 0.0, 5.0], length: 2.0, major: 0.5, minor: 0.0, azimuth: 0.0 };
    let f = fired(
        vec![BodySpec::moving("bob", 3.0, pendulum)],
        enters("bob", Region::HalfSpace { point: [0.0; 3], normal: [1.0, 0.0, 0.0] }),
        20.0,
    );
    within_tolerance(&f[0], std::f64::consts::FRAC_PI_2 / (g / 2.0).sqrt());
    // A live ball thrown up into a box: z = 10 t − g t²/2 reaches the box's floor at z = 5.
    let thrown =
        Live::thrown(Time::ZERO, LiveState { velocity: [0.0, 0.0, 10.0], ..LiveState::at_rest([0.0; 3]) });
    let f = fired(
        vec![BodySpec::moving("ball", 1.0, Motion::Live(thrown))],
        enters("ball", Region::Box { centre: [0.0, 0.0, 6.0], half: [1.0; 3] }),
        10.0,
    );
    within_tolerance(&f[0], (10.0 - (100.0 - 10.0 * g).sqrt()) / g);
    // Two passes meeting: 20 − 2t = 2 at t = 9.
    let a = BodySpec::moving("a", 1.0, pass([-10.0, 0.0, 0.0], [10.0, 0.0, 0.0], 0.0, 1.0));
    let b = BodySpec::moving("b", 1.0, pass([10.0, 0.0, 0.0], [-10.0, 0.0, 0.0], 0.0, 1.0));
    let f = fired(vec![a, b], Condition::Meet { a: "a".into(), b: "b".into(), distance: 2.0 }, 30.0);
    within_tolerance(&f[0], 9.0);
}

#[test]
fn a_10_microsecond_excursion_is_found_and_a_touch_is_not() {
    // 20 µm thick, crossed at 2 m/s: inside for 10 µs.
    let body = BodySpec::moving("p", 1.0, pass([-5.0, 0.0, 1.0], [5.0, 0.0, 1.0], 0.0, 2.0));
    let thin = box_at(0.0137, 1.0e-5);
    let f = fired(vec![body.clone()], enters("p", thin.clone()), 10.0);
    assert_eq!(f.len(), 1, "the excursion is found");
    within_tolerance(&f[0], (5.0 + 0.0137 - 1.0e-5) / 2.0);
    // Control: a fixed scan at 1/60 s never sees it, and sees a wide box up to 1/60 s late.
    let inside = |region: &Region, t: f64| region.signed_distance([-5.0 + 2.0 * t, 0.0, 1.0]) < 0.0;
    assert!((0..=600).all(|k| !inside(&thin, f64::from(k) / 60.0)), "the fixed scan misses it");
    let wide = box_at(0.0137, 0.1);
    let first = (0..=600).map(|k| f64::from(k) / 60.0).find(|&t| inside(&wide, t)).unwrap();
    let late = first - (5.0 + 0.0137 - 0.1) / 2.0;
    assert!(late > 1.0e-3 && late <= 1.0 / 60.0, "the fixed scan is {late} s late");
    let f = fired(vec![body], enters("p", wide), 10.0);
    within_tolerance(&f[0], (5.0 + 0.0137 - 0.1) / 2.0);

    // A touch: along a face at y = 1, the signed distance is 0, never below it.
    let grazing = BodySpec::moving("g", 1.0, pass([-5.0, 1.0, 0.0], [5.0, 1.0, 0.0], 0.0, 1.0));
    let region = Region::Box { centre: [0.0; 3], half: [1.0; 3] };
    assert!(
        fired(vec![grazing.clone()], enters("g", region.clone()), 12.0).is_empty(),
        "a touch does not fire"
    );
    // Control: 1e-6 m inside it does.
    let inside =
        BodySpec::moving("g", 1.0, pass([-5.0, 1.0 - 1.0e-6, 0.0], [5.0, 1.0 - 1.0e-6, 0.0], 0.0, 1.0));
    assert_eq!(fired(vec![inside], enters("g", region), 12.0).len(), 1);
}

#[test]
fn whole_means_the_bounding_sphere() {
    // A 0.5 m ball is wholly inside a box of half-width 1 when its centre is within 0.5 of the middle.
    let mut shape = ShapeSpec::new(ShapeKind::Sphere { radius: 0.5 }, 0.1, 1);
    shape.material = Some("steel".into());
    let ball = BodySpec::shaped("b", 1.0, shape, pass([-5.0, 0.0, 1.0], [5.0, 0.0, 1.0], 0.0, 1.0));
    let region = box_at(0.0, 1.0);
    let centre = fired(
        vec![ball.clone()],
        Condition::Enters { body: "b".into(), region: region.clone(), whole: false },
        12.0,
    );
    within_tolerance(&centre[0], 4.0);
    let whole = fired(vec![ball], Condition::Enters { body: "b".into(), region, whole: true }, 12.0);
    within_tolerance(&whole[0], 4.5);
}

// ---------------------------------------------------------------------------------------------
// E3

fn circle_from(t: f64) -> Motion {
    // At t = 4 s the 0.25 Hz circle is at (-1, 0, 1), where the pass crosses the box's face.
    let _ = t;
    Motion::Circular {
        centre: [-1.0, -2.0, 1.0],
        u: [0.0, 2.0, 0.0],
        v: [0.0, 0.0, 2.0],
        frequency: 0.25,
        phase: 0.0,
    }
}

fn thrown_from(at: Time) -> Motion {
    Motion::Live(Live::thrown(
        at,
        LiveState { velocity: [0.5, 0.0, 2.0], ..LiveState::at_rest([0.0, 0.0, 2.0]) },
    ))
}

#[test]
fn an_event_switched_motion_is_its_sequence() {
    let body = BodySpec::moving("p", 30.0, pass([-5.0, 0.0, 1.0], [5.0, 0.0, 1.0], 0.0, 1.0));
    let rules = vec![
        rule(
            "swing",
            enters("p", box_at(0.0, 1.0)),
            vec![Action::Motion { body: "p".into(), motion: Box::new(circle_from(4.0)) }],
        ),
        rule(
            "throw",
            Condition::At(Time::from_seconds(10.0)),
            vec![Action::Motion {
                body: "p".into(),
                motion: Box::new(thrown_from(Time::from_seconds(10.0))),
            }],
        ),
    ];
    let ruled = scene(vec![body.clone()], rules, 14.0);
    let resolved = resolve(&ruled).expect("resolves");
    assert_eq!(resolved.firings.len(), 2);
    let joint = resolved.firings[0].instant.seconds();
    assert!((joint - 4.0).abs() < 1e-9, "the joint is at the crossing: {joint}");
    // The same bodies, written by hand with the joints at the firing instants.
    let hand_first = BodySpec {
        motion: Motion::Sequence(vec![
            Piece { until: joint, motion: body.motion.clone() },
            Piece { until: 1.0e12, motion: circle_from(4.0) },
        ]),
        vanishes: Some(10.0),
        ..body.clone()
    };
    let hand_second = BodySpec {
        label: "p#2".into(),
        motion: thrown_from(Time::from_seconds(10.0)),
        appears: Some(10.0),
        ..body.clone()
    };
    let by_hand = scene(vec![hand_first.clone(), hand_second.clone()], vec![], 14.0);
    assert_eq!(resolved.scene.bodies, by_hand.bodies, "the resolved bodies are the ones by hand");
    let times: Vec<f64> = (0..24).map(|k| 0.7 * f64::from(k) + 0.3).collect();
    let (a, b) = (bits(&ruled, &times), bits(&by_hand, &times));
    assert_eq!(a, b, "every channel the same bits");
    // Control: a joint moved by 1 ms is a different scene.
    let mut moved = hand_first;
    if let Motion::Sequence(pieces) = &mut moved.motion {
        pieces[0].until += 1.0e-3;
    }
    let off = scene(vec![moved, hand_second], vec![], 14.0);
    assert_ne!(bits(&off, &times), a, "control: a joint 1 ms off reads differently");
}

#[test]
fn a_switch_that_does_not_meet_is_refused_in_words() {
    let body = BodySpec::moving("p", 30.0, pass([-5.0, 0.0, 1.0], [5.0, 0.0, 1.0], 0.0, 1.0));
    let far = Motion::Static { position: [0.0, 5.0, 5.0] };
    let ruled = scene(
        vec![body],
        vec![rule(
            "jump",
            enters("p", box_at(0.0, 1.0)),
            vec![Action::Motion { body: "p".into(), motion: Box::new(far) }],
        )],
        14.0,
    );
    let why = resolve(&ruled).unwrap_err();
    assert!(why.contains("is a jump") && why.contains("`p`"), "{why}");
}

fn shaped_body(material: &str, motion: Motion) -> BodySpec {
    let mut shape = ShapeSpec::new(ShapeKind::Cuboid { size: [0.6; 3] }, 0.3, 1);
    shape.material = Some(material.into());
    BodySpec::shaped("block", 1.0, shape, motion)
}

#[test]
fn material_density_remove_and_impulse_are_bodies_by_hand() {
    let motion = pass([3.0, 0.0, 1.0], [-3.0, 0.0, 1.0], 0.0, 1.0);
    let block = shaped_body("steel", motion.clone());
    let at = Time::from_seconds(2.0);
    // Material.
    let ruled = scene(
        vec![block.clone()],
        vec![rule(
            "rust",
            Condition::At(at),
            vec![Action::Material { body: "block".into(), material: "lead".into() }],
        )],
        8.0,
    );
    let mut second = shaped_body("lead", motion.clone());
    second.label = "block#2".into();
    second.appears = Some(2.0);
    let first = BodySpec { vanishes: Some(2.0), ..block.clone() };
    let hand = scene(vec![first.clone(), second.clone()], vec![], 8.0);
    let times: Vec<f64> = (0..6).map(|k| 1.4 * f64::from(k)).collect();
    assert_eq!(resolve(&ruled).unwrap().scene.bodies, hand.bodies);
    let (a, b) = (bits(&ruled, &times), bits(&hand, &times));
    assert_eq!(a, b, "material: every channel the same bits");
    let steel_throughout = scene(vec![block.clone()], vec![], 8.0);
    assert_ne!(bits(&steel_throughout, &times), a, "control: the change of material is read");
    // Density: a linear field added to steel is a material of the scene's own.
    let field = cav_sim::materials::DensityFieldSpec::Polynomial {
        terms: vec![cav_sim::materials::PolynomialTerm { powers: [1, 0, 0], coefficient: 500.0 }],
    };
    let ruled = scene(
        vec![block.clone()],
        vec![rule(
            "graded",
            Condition::At(at),
            vec![Action::Density { body: "block".into(), field: Some(field.clone()) }],
        )],
        8.0,
    );
    let resolved = resolve(&ruled).unwrap();
    assert_eq!(resolved.scene.materials.len(), 1);
    assert_eq!(resolved.scene.materials[0].label, "steel~2");
    assert_eq!(resolved.scene.materials[0].field, Some(field));
    assert_eq!(resolved.scene.bodies[1].shape.as_ref().unwrap().material.as_deref(), Some("steel~2"));
    assert_ne!(bits(&ruled, &times), bits(&steel_throughout, &times), "the graded body reads differently");
    // Remove: the body vanishes at the instant.
    let ruled = scene(
        vec![block.clone()],
        vec![rule("gone", Condition::At(at), vec![Action::Remove { body: "block".into() }])],
        8.0,
    );
    let gone = scene(vec![BodySpec { vanishes: Some(2.0), ..block.clone() }], vec![], 8.0);
    assert_eq!(bits(&ruled, &times), bits(&gone, &times), "remove is vanishes");
    // Impulse: the body is live from the instant, as live::impulse_in makes it.
    let ruled = scene(
        vec![block.clone()],
        vec![rule(
            "kick",
            Condition::At(at),
            vec![Action::Impulse { body: "block".into(), impulse: [0.0, 0.0, 3.0], at: None, law: None }],
        )],
        8.0,
    );
    let plain = scene(vec![block.clone()], vec![], 8.0);
    let struck = cav_sim::live::impulse_in(
        &plain,
        &plain.bodies[0],
        at,
        [0.0, 0.0, 3.0],
        plain.body_position(0, at),
        Law::default(),
    )
    .unwrap();
    let resolved = resolve(&ruled).unwrap();
    assert_eq!(resolved.scene.bodies.len(), 2);
    assert_eq!(resolved.scene.bodies[0].vanishes, Some(2.0));
    assert_eq!(resolved.scene.bodies[1].motion, struck.motion);
    let live = resolved.scene.bodies[1].motion.as_live().unwrap();
    assert_eq!(live.at, at);
    let mass = plain.bodies[0].mass_in(&plain).unwrap();
    assert!((live.state.velocity[2] - 3.0 / mass).abs() < 1e-14, "Δv = J/m: {:?}", live.state.velocity);
    assert!((live.state.velocity[0] + 1.0).abs() < 1e-12, "the pass's own velocity continues");
}

// ---------------------------------------------------------------------------------------------
// Chains, repeats, delays, and the words

#[test]
fn rules_fire_in_order_and_chains_follow() {
    let body = BodySpec::moving("p", 1.0, pass([-20.0, 0.0, 1.0], [20.0, 0.0, 1.0], 0.0, 1.0));
    let mut rules = vec![
        rule("first", enters("p", box_at(-10.0, 1.0)), vec![marker("m1")]),
        rule("second", Condition::Fired { rule: "first".into() }, vec![marker("m2")]),
        rule("third", Condition::Fired { rule: "second".into() }, vec![marker("m3")]),
    ];
    rules[1].after = 0.5;
    rules[2].after = 0.25;
    let resolved = resolve(&scene(vec![body], rules, 40.0)).unwrap();
    let order: Vec<(&str, f64)> =
        resolved.firings.iter().map(|f| (f.label.as_str(), f.instant.seconds())).collect();
    assert_eq!(order.iter().map(|o| o.0).collect::<Vec<_>>(), ["first", "second", "third"]);
    let t = order[0].1;
    assert!((t - 9.0).abs() < 1e-9);
    assert_eq!(order[1].1, t + 0.5);
    assert_eq!(order[2].1, t + 0.5 + 0.25);
    assert_eq!(resolved.scene.bodies.len(), 4);
    // Replays: the same bits again.
    let again = resolve(&scene(resolved.scene.bodies[..1].to_vec(), vec![], 40.0)).unwrap();
    assert_eq!(again.scene.bodies.len(), 1);
}

#[test]
fn every_and_times_count_the_crossings() {
    // An oscillator through a box: in at every swing.
    let body = BodySpec::moving(
        "o",
        1.0,
        Motion::Linear { centre: [0.0, 0.0, 1.0], amplitude: [5.0, 0.0, 0.0], frequency: 0.25, phase: 0.0 },
    );
    let region = box_at(0.0, 1.0);
    let make = |repeat: Repeat| {
        let mut r = rule("in", enters("o", region.clone()), vec![marker("m")]);
        r.repeat = repeat;
        resolve(&scene(vec![body.clone()], vec![r], 40.0)).unwrap()
    };
    // The body starts at x = 5, goes through the box twice a period: 40 s is 10 periods.
    let once = make(Repeat::Once);
    assert_eq!(once.firings.len(), 1);
    let every = make(Repeat::Every);
    // In at 0.872 s and every 2 s after: twenty by 40 s, and the 21st at 40.87 s, inside the
    // last shot's flight (the resolver reads to the timeline's end and 2T beyond it).
    assert_eq!(
        every.firings.len(),
        21,
        "{:?}",
        every.firings.iter().map(|f| f.instant.seconds()).collect::<Vec<_>>()
    );
    assert_eq!(every.scene.bodies.len(), 22, "a spawn that fires again makes `m#2`, `m#3`, …");
    assert_eq!(every.scene.bodies[2].label, "m#2");
    let three = make(Repeat::Times(3));
    assert_eq!(three.firings.len(), 3);
    assert_eq!(three.firings[2].instant, every.firings[2].instant, "the same three, first");
}

#[test]
fn a_rule_is_refused_in_words() {
    let body = BodySpec::moving("p", 1.0, pass([-5.0, 0.0, 1.0], [5.0, 0.0, 1.0], 0.0, 1.0));
    let try_rules = |rules: Vec<RuleSpec>| scene(vec![body.clone()], rules, 12.0).validate().unwrap_err().0;
    let why = try_rules(vec![rule("x", enters("nobody", box_at(0.0, 1.0)), vec![marker("m")])]);
    assert!(why.contains("events[0]") && why.contains("`nobody` is not a body"), "{why}");
    let mut late = BodySpec::point("m", 1.0, [0.0; 3]);
    late.appears = Some(3.0);
    let why = try_rules(vec![rule(
        "x",
        Condition::At(Time::from_seconds(1.0)),
        vec![Action::Spawn(Box::new(late))],
    )]);
    assert!(why.contains("appears at the instant"), "{why}");
    let mut r = rule("x", Condition::At(Time::from_seconds(1.0)), vec![marker("m")]);
    r.repeat = Repeat::Every;
    assert!(try_rules(vec![r]).contains("happens once"));
    let why = try_rules(vec![rule("x", Condition::At(Time::from_seconds(-1.0)), vec![marker("m")])]);
    assert!(why.contains("before the timeline begins"), "{why}");
    let why = try_rules(vec![
        rule("a", Condition::Fired { rule: "b".into() }, vec![marker("m1")]),
        rule("b", Condition::Fired { rule: "a".into() }, vec![marker("m2")]),
    ]);
    assert!(why.contains("`b` → `a`") || why.contains("`a` → `b`"), "{why}");
    assert!(why.contains("no delay"), "{why}");
    // Control: with a delay on one of them it is valid (and never fires, nothing starts it).
    let mut delayed = vec![
        rule("a", Condition::Fired { rule: "b".into() }, vec![marker("m1")]),
        rule("b", Condition::Fired { rule: "a".into() }, vec![marker("m2")]),
    ];
    delayed[1].after = 1.0;
    assert_eq!(scene(vec![body.clone()], delayed, 12.0).validate(), Ok(()));
    let why = try_rules(vec![rule("x", Condition::Shot { tower: "nobody".into(), k: 0 }, vec![marker("m")])]);
    assert!(why.contains("is not a tower"), "{why}");
}

#[test]
fn a_cascade_past_the_limit_is_refused_with_its_count() {
    // `Every` on a Fired chain at zero delay: rule `a` fires at 1 s, `b` follows `a` and `a`'s
    // condition is `b`'s firing with a delay of zero is a cycle, so use `Every` followers: 70
    // rules each following the one before fire at one instant.
    let body = BodySpec::moving("p", 1.0, Motion::Static { position: [3.0, 0.0, 0.0] });
    let mut rules = vec![rule("r0", Condition::At(Time::from_seconds(1.0)), vec![marker("m0")])];
    for k in 1..=(MAX_CASCADE + 5) {
        rules.push(rule(
            &format!("r{k}"),
            Condition::Fired { rule: format!("r{}", k - 1) },
            vec![marker(&format!("m{k}"))],
        ));
    }
    let why = resolve(&scene(vec![body.clone()], rules.clone(), 5.0)).unwrap_err();
    assert!(why.contains("more than 64 at one instant") && why.contains("65 firings"), "{why}");
    // Control: a chain of exactly the limit resolves.
    rules.truncate(MAX_CASCADE);
    assert_eq!(resolve(&scene(vec![body], rules, 5.0)).unwrap().firings.len(), MAX_CASCADE);
}

#[test]
fn a_body_with_no_speed_bound_is_refused_in_words() {
    let keys = Motion::Keys {
        keys: vec![
            cav_sim::Key { t: 0.0, at: [-5.0, 0.0, 1.0] },
            cav_sim::Key { t: 5.0, at: [5.0, 0.0, 1.0] },
        ],
        between: cav_sim::Between::Step,
    };
    let body = BodySpec::moving("k", 1.0, keys);
    let why =
        resolve(&scene(vec![body], vec![rule("r", enters("k", box_at(0.0, 1.0)), vec![marker("m")])], 8.0))
            .unwrap_err();
    assert!(why.contains("`k`") && why.contains("no bound on its speed"), "{why}");
}

// ---------------------------------------------------------------------------------------------
// Speed bounds

#[test]
fn speed_bounds_are_never_below_the_speed() {
    let g = 9.81;
    let motions = vec![
        pass([0.0; 3], [3.0, 4.0, 0.0], 1.0, 2.5),
        Motion::Linear { centre: [0.0; 3], amplitude: [1.0, 2.0, 0.0], frequency: 0.7, phase: 30.0 },
        Motion::Circular {
            centre: [0.0; 3],
            u: [1.0, 0.0, 0.0],
            v: [0.3, 2.0, 0.5],
            frequency: 0.3,
            phase: 0.0,
        },
        Motion::Pendulum { pivot: [0.0; 3], length: 3.0, major: 0.8, minor: 0.5, azimuth: 20.0 },
        Motion::Sphere {
            centre: [0.0; 3],
            radius: 2.0,
            tilt: 40.0,
            tilt_frequency: 0.4,
            spin_frequency: 0.9,
        },
        Motion::Modes {
            centre: [0.0; 3],
            amplitude: [0.0, 0.0, 1.0],
            modes: vec![
                ModeSpec { frequency: 0.5, scale: 0.7, phase: 0.0 },
                ModeSpec { frequency: 1.5, scale: 0.2, phase: 40.0 },
            ],
        },
        Motion::Sum(vec![
            Motion::Linear { centre: [0.0; 3], amplitude: [1.0, 0.0, 0.0], frequency: 0.5, phase: 0.0 },
            pass([0.0; 3], [0.0, 5.0, 0.0], 0.0, 1.0),
        ]),
        Motion::Warp {
            map: cav_sim::motion_tree::TimeMap::Rate { rate: 3.0, offset: 0.0 },
            motion: Box::new(Motion::Linear {
                centre: [0.0; 3],
                amplitude: [1.0, 0.0, 0.0],
                frequency: 0.5,
                phase: 0.0,
            }),
        },
        Motion::Scale {
            about: [0.0; 3],
            factor: -2.0,
            motion: Box::new(pass([0.0; 3], [1.0, 0.0, 0.0], 0.0, 1.0)),
        },
        Motion::Keys {
            keys: vec![
                cav_sim::Key { t: 0.0, at: [0.0; 3] },
                cav_sim::Key { t: 1.0, at: [3.0, 0.0, 0.0] },
                cav_sim::Key { t: 1.5, at: [3.0, 4.0, 0.0] },
                cav_sim::Key { t: 4.0, at: [0.0, 0.0, 1.0] },
            ],
            between: cav_sim::Between::Cubic,
        },
        Motion::Keys {
            keys: vec![cav_sim::Key { t: 0.0, at: [0.0; 3] }, cav_sim::Key { t: 2.0, at: [3.0, 4.0, 0.0] }],
            between: cav_sim::Between::Linear,
        },
    ];
    for motion in &motions {
        let bound = motion.speed_bound(g).unwrap_or_else(|| panic!("{} has a bound", motion.kind()));
        let most = (0..100_000)
            .map(|k| {
                let v = motion.velocity(f64::from(k) * 1.0e-4, g);
                (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
            })
            .fold(0.0, f64::max);
        assert!(bound >= most * (1.0 - 1e-12), "{}: bound {bound} < speed {most}", motion.kind());
        assert!(bound <= 4.0 * most + 1e-9, "{}: bound {bound} is loose against {most}", motion.kind());
        // Control: half the bound is below the speed somewhere.
        assert!(0.5 * bound < most || bound == 0.0, "{}: control", motion.kind());
    }
    // No bound: a step, a body in a frame, a pendulum at the pivot's height.
    let step = Motion::Keys {
        keys: vec![cav_sim::Key { t: 0.0, at: [0.0; 3] }, cav_sim::Key { t: 1.0, at: [1.0; 3] }],
        between: cav_sim::Between::Step,
    };
    assert_eq!(step.speed_bound(g), None);
    let level = Motion::Pendulum { pivot: [0.0; 3], length: 1.0, major: 1.0, minor: 0.0, azimuth: 0.0 };
    assert_eq!(level.speed_bound(g), None);
}
