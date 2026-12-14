# Adding a kind of motion, or a field of a body

**Example to read:** `Motion::Linear` in `crates/cav-sim/src/motion.rs`, and the field `radius`
of `BodySpec` in `crates/cav-sim/src/spec.rs`.

A body is data (`BodySpec`: a label, a mass, a radius, a `Motion`, an optional `Orientation`, when it exists). A motion is a
closed form in time: the forward model asks where the body is at any instant of a flight, so a
motion must be a function of `t` alone, cheap, and smooth between the times it says it is not.

## A path of several legs

A multi-leg path of one body is a `Motion::Path`, `Motion::Waypoints` or `Motion::Sequence` (see
*A motion tree* below). A second way, used before motion trees landed by `crates/cav-sim/tests/carlton.rs`
(`walk`) to build the five trajectories of Carlton and McCabe's Fig. 3 and check them against Eq. 13
(`oracle/tests/carlton.rs`), is a chain of bodies, one `Motion::Pass` a leg, each with `appears` at
the leg's start and `vanishes` at its end (the first with no `appears` and the last with no `vanishes`
for a mass that waits before and after). The forward model cuts its quadrature at every `appears` and
`vanishes` as well as at a motion tree's kinks, so either join is exact.

## A new kind of motion

1. **The variant.** In `crates/cav-sim/src/motion.rs`, add a variant to `enum Motion` with its
   fields. Every field gets a doc comment (it becomes the editor's hover text and the schema's
   description), a unit (`#[schemars(extend("x-unit" = "m"))]`: `m`, `s`, `Hz`, `°`, `1` for a pure
   number), and a range where it has one (`#[schemars(range(min = 0.0, max = 1.0e3))]`, and
   `extend("exclusiveMinimum" = 0.0)` when zero itself is not allowed). Only plain fields: RON
   reads nothing else reliably.
2. **Where it is.** In `Motion::position(t, gravity)`, the closed form: metres, in the world's
   frame, at `t` on the scene's clock. `t` is a `cav_core::time::Time` (a whole number of
   2²⁰ s spans and a small offset: a scene may run for decades), never seconds as one `f64`.
   **A periodic law takes its phase from `turns(frequency, t)`** (`cav_core::time`), the fraction
   of `frequency · t` in turns with the whole turns removed exactly, adds a phase in degrees divided
   by 360 once, and places the body with `cos_turns`, `sin_cos_turns` (`cav_core::trig`). Never
   `TAU * frequency * t.seconds()`: at 30 years that loses seven digits of phase, and the oracle
   `validation_a_reading_n_periods_on_is_the_reading_now` (`crates/cav-sim/tests/time_without_limit.rs`)
   fails it. A repeat of a period in seconds is `t.rem(period)`. Add the new law to `measure_dyadic` in
   that file, so that the reading `N` periods on, `N` up to 10¹⁰, is checked to be the reading now. A `Time` is made from
   seconds by `Time::from_seconds` (the same bits below one span, 1,048,576 s), and a callable that
   takes `impl Into<Time>` takes seconds as an `f64` too.
3. **Where it is not smooth.** In `Motion::breaks()`, the times at which the path has a kink (a
   pass starts and stops). The quadrature cuts its panels there; a kink that is not listed costs
   accuracy silently. Every kind is named in that match, so the compiler asks. It is a list of
   instants: a motion with a kink in every period (a bounce) is built as a `Repeat` of a
   `Sequence` instead (the repeat lists a kink in every copy: `Motion::breaks_within(from, to)`
   and `Poses::breaks(n, from, to)` answer for a span of time).
4. **What a drag moves.** In `Motion::anchor()`, the point a drag in a pane moves and the path of
   the field that holds it (a `String`: a tree's is nested).
5. **Its frequency**, if it is periodic, in `Motion::frequency()`: the periodogram draws a comb
   at its harmonics.
6. **How its path is drawn** (`crates/cav-render/src/path.rs`): state its **period** in
   `Motion::period()` (the time after which `position` repeats exactly, or `None` if it never
   does, or not as one number) and its **quickest part** in `Motion::fastest()` (hertz: no part
   of the path goes round or to and fro more often). A motion with a period is drawn over one
   of them, its whole closed curve; any other over the body's lifetime in the timeline; each is
   cut at its `breaks()` and then by its curvature, starting from four pieces to each of the
   quickest periods. A period that is too long draws the curve more than once (harmless); one
   that is too short, or a `fastest` that is too low, draws a path that is wrong or coarse
   without saying so, at high frequencies first. Both matches name every kind, so the compiler
   asks. A path is at most `PATH_PIECES` pieces (a scene's, `SCENE_PATH_PIECES`); one that meets
   its cap before its bound is named by `decimation()` in `crates/cav-render/src/scene.rs` and
   shown by the viewport's warning dot.
7. **Its name** in `Motion::kind()` (the outliner's word) and in `Motion::KINDS`; **what it
   starts as** in `Motion::starter()` (what the editor's drop-down gives when this kind is
   chosen: valid as it stands).
8. **What is refused** in `Motion::validate()`: each check names the field
   (`{at}.YourKind.field: …`) so that a refusal says where. The name it prints comes from the
   private `variant` beside it, which the compiler will ask you to extend.

Nothing else needs touching: paths, `ls`, the schema, the editors, the console's `set`, MCP's
`scene_set`, saving and loading all follow from the type.

## A motion tree: a new primitive, a new combinator, or a motion in a frame

Since TASK-S6-10 a motion is a **tree** (`docs/slices/S6.md` §2; `crates/cav-sim/src/motion_tree.rs`,
`curve.rs`). The seven closed forms above are leaves and keep their bytes. The other kinds:

| Kind | What it is | Where it is not smooth |
|---|---|---|
| `Path` (points, curve, corners, speed, ramp, start) | a walk along a polyline (corners rounded by arcs of `corners` metres), a Catmull–Rom curve or cubic Bézier pieces, parametrised by arc length, with a speed and a ramp up and down | its start, the end of each ramp, its end, and where its pieces meet (a line and an arc, two cubics) |
| `Waypoints` (stops, speed, corners, start) | a walk through stops, standing at each for its `dwell` | as `Path`, and the start and end of every dwell |
| `Keys` (keys, between) | keyframes: `Step`, `Linear` or `Cubic` between them | every key (`Cubic` too: its acceleration jumps at each) |
| `Sum`, `Sequence`, `Repeat`, `Warp`, `Reverse`, `Mirror`, `Scale` | combinators on the motions inside them | derived: see below |
| `In` (frame, motion) | the motion in another body's frame (a person walking on a train) | the frame body's kinks too |

**Time.** A tree is evaluated at a `cav_core::time::Time`, never seconds as one `f64`
(`Node::eval(t: Time, …)`, `breaks_into` over `Time`s). Where a combinator makes a time it keeps the
digits: a `Repeat` takes `Time::rem(period)` (the phase of the copy, exact from the instant); a `Warp`
by a rate scales the span's part in integers (`Time::from_periods`), splits `rate · offset` with
Dekker's `two_product` and adds the remainder and `low` with `add_exact`, and inverts by exact `i128`
division (`divide_time`); an easing takes its window's seconds from `since_exact`; a `Reverse` reflects
by `(-t).add_exact(2.0 * about)`; and the copies of a repeat's kinks are `Time::from_periods(k, period)`
with `try_copy_of` in exact `i128` integers (falling back to `Time` stepping when `period <= 2e-9` s or
`t / period` exceeds `i64` copy indices). Plain seconds (`f64`) are only ever *short
lengths*: a distance along a path, an easing's fraction, a time since a key. A new combinator keeps
to that, and is added to `measure_dyadic` in `crates/cav-sim/tests/time_without_limit.rs` (a repeat
of keys, of a path, of an eased warp of a path — with and without kink cuts — warps by dyadic rates
`0.5`, `1.5` and `3.0`, and a reverse are there: the reading `N` periods on, `N` up to 10¹⁰, is the
reading now, bit for bit, and the clock held as `f64` seconds is the control that misses) and, if its
labels should hold in the page, to `periodic_laws()` in `crates/cav-engine/tests/web_equivalence.rs`.

**Compiled once.** A path's arc-length tables are built when a tree is compiled (`Node::compile`),
not at every position. A scene's bodies are compiled by `Poses` (`SceneSpec::poses()`), which
resolves `In` frames, refuses a frame that is no body and a circle of frames, and checks the joints.
**Ask `Poses`, not `motion.position`, wherever a scene is at hand**: `poses.position(n, t)`,
`pose`, `breaks(n, from, to)`, `period(n)`, `frequency(n)`, `fastest(n)`; `SceneSpec::body_position`
for a single ask. `Motion::position` on a tree compiles on every call (fine for a test; `Motion::placed`
compiles once for a loop) and puts an `In` frame at the origin, at rest.

**Adding a combinator** (the pattern, in `motion_tree.rs` unless said): a variant of `Motion` in
`motion.rs` (docs, units, ranges); an arm in `Node::compile_at`, `Node::eval`, `Node::velocity`,
`breaks_into`, `cycle`, `fastest` and `check_joints` (the compiler asks, as every `match` names every
node), and in `Motion::anchor`, `anchor_for`, `shifted`, `kind`, `variant`, `starter`, `validate`,
`nodes`, `depth`, `collect_frames` and `contains_live`. The rules for each:

- **`eval`**: a child sees the same `t` unless the combinator maps time; a combinator that does
  not change a position's bits where it should not (a warp by the identity, a sum with a static
  body) must not reach for `mul_add` or reorder the arithmetic (M1 compares bit for bit).
- **`breaks_into(lo, hi)`**: the kinks inside the window, mapped through the combinator's clock
  (a repeat puts one in every copy; a warp inverts its map; a reverse reflects them; a frame adds
  its body's). A combinator that drops its child's is caught by M2's read test.
- **`cycle`**: `Still`, `Every(period)` or `Never`; a sum repeats when its parts' periods fit
  (up to 64 of the longer in a whole number of the shorter, to 1e-9); anything that changes the
  motion over time without a clock of its own (a sequence, an easing) is `Never`.
- **`fastest`**: an upper estimate in hertz; scaled by what the combinator does to time.
- **`check_joints`**: a join (a sequence's pieces, a repeat's seam) that is a jump is refused in
  words naming the path, the time and the gap in metres (`JOINT_TOLERANCE`, 1e-9 m).

**Limits** (`docs/slices/S6.md` §3.1): the tree is at most `MAX_MOTION_DEPTH` 16 deep and
`MAX_MOTION_NODES` 256 nodes; a path, a walk, a key list or a sequence at most `MAX_PATH_POINTS`
4096; a body at most `MAX_BREAKS` 100 000 kinks in the read's window. `Motion::validate` refuses the
first three saying the number; the kinks are counted by `Poses::check` (called by `SceneSpec::validate`,
not by `Motion::validate`, which has no timeline): a repeat whose copies would give more lists
`MAX_BREAKS` + 2 of them and no more (it saturates), so the count is always over the bound and refused,
saying so, however short its period or fast the warp over it.

**`In` frames.** The frame body's pose is composed with the local motion's (its position plus its
turn applied to the local position; its turn composed with the body's own orientation). `In`
belongs at the root of a motion or under `Sequence` (which does not map the clock) and `In`: a body's
turn is the frame's turn only through those. A frame is the frame body's pose at each instant of the
**scene's** clock, so an `In` under a `Warp`, `Repeat` or `Reverse` (which would read the frame at the
mapped clock), or under a `Sum`, `Mirror` or `Scale`, is refused in words, saying to put the combinator
inside the `In`. Frames nest (a person in a train in a ship), never in a circle; finding one is a
three-colour walk and what is derived through a frame is kept, so a chain of 1000 is checked in
milliseconds. `Poses::of(scene, n)` is one body's poses and its frames'; `Poses::new` is the scene's
(each is built once for a loop, not once a body). A tree's refusals end with the body's label, since a path's index moves.

**Tests that hold a tree**: `tests/motion_trees.rs` in `cav-sim` (M1 to M5: composed against
closed forms bit for bit, every kink listed and cut at in a read, jumps and frames refused in
words, paths at their speed against a reference made in the test, a walk on a moving train);
`a_period_is_when_the_motion_repeats`; `cav-render`'s
`path::tests::every_kind_of_motion_is_drawn_within_the_bound_or_flagged`;
`paths::tests::a_nested_motion_gets_and_sets_and_a_tree_past_its_caps_is_refused`; and the app's
`every_schema_field_has_a_widget` (a body with a nested tree on screen has an editor for every
field). A new kind is added to `everything()` in `paths.rs`, to the widget test's scene, and to
those lists.

## A live motion: a law, a force, a way to throw

A live body (`Motion::Live`, `crates/cav-sim/src/live.rs`) is not a closed form in `t`: it is
thrown at an instant and moved by a law. **Example to read:** `live::Law` and the tests in
`crates/cav-sim/tests/live_motion.rs`.

- **A new term in the law** (a drag kind, a force of another shape): add it to `Law`
  (`live.rs`) with its doc, unit, range and a check naming its field in `Live::validate`, then
  add its acceleration in `integrate::Group::accelerations` (`+ − × ÷ √` only, in a fixed
  order, **never `mul_add`**: `the_integrators_never_fuse_a_multiply_add` fails a call, and the
  bits would differ between machines). A law that is only a function of time is a new
  `TimeFunction` (`TimeFunction::at`, written with the phase from `cav_core::time::turns`).
- **The gravity-alone case stays a closed form** (`live::flight`): a law that adds a term makes
  the body stepped, and its ledger line is no longer zero. The ledger is the step doubling
  difference and the interpolation gap of the track (`track.rs`), through the point-mass bound
  (`live::LiveBound`): a new term needs a test like `the_live_ledger_bounds_the_error` (a closed
  form in the test, the true error at every shot against the line, the line within 100× of it)
  and a control arm that fails when the line is dropped.
- **A torque or a rotation law** goes through `integrate::Rotor`, the fourth-order Yoshida
  composition of the Strang–Cayley step: a torque is a half kick at a stage time, evaluated at that
  stage's own time and attitude (a kick at the wrong time makes the whole step second order, which
  `a_time_varying_torque_keeps_the_fourth_order` catches). **A keyframed torque is the exception**: the composition evaluates the torque before the step and after it, across the kinks the track steps to, so `Rotor` advances it by the plain Strang step, second order (`a_kinked_torque_is_never_worse_than_second_order`). Hold a change to it against
  `oracle/tests/free_top.rs` (van Zon and Schofield's exact top, `cargo xtask oracle`); the plain
  Strang step (`step_second_order`) is its control. Fixtures are made by
  `scripts/free_top_fixture.py`, never regenerated to pass.
- **A pose of a live body** is asked of `Poses` (it holds the scene's `Tracks`), not of
  `motion.position`: that integrates the body alone from its spawn for one kilogram. A spring to
  another body is joined only in `Poses`. A `Live` motion sits on the body itself, never inside a
  motion-tree combinator (though another body may ride `In` a live body's frame).
- **Throwing one:** `live::spawn` builds the one spec every surface sends (console `spawn`,
  `cav spawn`, MCP `command`, the panel's Place tool: an `Insert`); a new way to throw must call
  it, so that `spawn_from_every_surface` (`crates/cav/tests/spawn.rs`) keeps holding. An impulse on
  a body that is not live is `live::impulse`.

## A body that collides: `contact`

A body collides only if it has `contact` (`BodySpec.contact`, `crates/cav-sim/src/dynamics/spec.rs`,
S7); without it, it passes through everything, as every body did before. **Example to read:**
`crates/cav-sim/tests/dynamics_spec.rs`, and `spawn … contact` in `console.rs`.

- **What the part is** comes from the motion, not the field: a `Live` body is *dynamic* (pushed by
  what it touches), any other motion *kinematic* (infinite mass, its pose and
  `Motion::velocity` prescribed: a platform, a car), `Static` a *static collider*
  (`BodySpec::contact_role`). So a pre-baked body becomes a collider by gaining `contact`, and a
  thrown one a dynamic body by being given it (`spawn box at 0 0 3 contact`, or
  `set bodies[N].contact {}`).
- **`collider`**: `Voxel` (the default) collides by its voxels, any shape; `Analytic` by the exact
  solid, for a sphere (a `radius`, or a `Sphere` shape) or a cuboid of one part only, and it is
  refused in words for anything else (`BodySpec::is_analytic_solid`). A new analytic solid
  (a cylinder, say) goes in `is_analytic_solid`, in the solver's analytic colliders and in
  `what_is_wrong_is_refused_in_words`.
- **`friction` and `restitution`** on the body override every face's material's; left out they are the
  materials' (see [a material](a-material.md)).
- **A new field of `contact` or `dynamics`** is written with `serde(default, skip_serializing_if = …)`
  so that no existing scene changes its bytes (`old_files_keep_their_bytes_and_run_nothing`), carries
  its `x-unit` and range, is checked in `ContactSpec::validate` / `DynamicsSpec::validate` with a
  message naming its path, and goes in **the stage's key** (`dynamics/key.rs`) if it can change what
  the dynamics make: `the_key_moves_when_the_run_could_and_not_otherwise` lists each way. It needs an
  editor: the inspector's Contact card draws `bodies[N].contact` and the scene's Dynamics card
  `dynamics`, from the schema, so a field of either appears by itself; `every_schema_field_has_a_widget`
  (`cav-app`) walks it.
- **A rule that needs the scene** (a body that weighs nothing cannot be pushed; a body must exist for
  some time) is in `SceneSpec::validate_dynamics`, not in the field's own check.
- **Throwing one with contact:** `dynamics::spawn_with_contact` is `live::spawn` with the field set:
  the one spec every surface sends. `push` (`dynamics::push`) is `live::impulse_in` as a single
  `Set` of the body, one undo.
- **Nothing runs unless asked:** the engine's dynamics stage has a key and runs only when it
  changes; a scene with no `contact` never runs it (`Engine::dynamics().runs()` stays 0:
  `nothing_runs_unless_asked_and_the_key_decides_when_it_runs_again`).

## A new kind of orientation

A body's orientation (`BodySpec.orientation`, `crates/cav-sim/src/orientation.rs`) is a closed form
in `t` like a motion, and a recipe like it. **Example to read:** `Orientation::Spin`.

1. **The variant** of `enum Orientation`, with a doc comment, a unit on every field
   (`x-unit`: `°` for an angle in the file, `Hz`, `m`, `1` for an axis) and a range. An axis is a
   world-frame unit vector; the file writes angles in degrees and the quaternion is formed once, in
   `rotation`.
2. **The turn** in `Orientation::rotation(t)`: body frame to world frame, a `Quat`. It must be
   *exactly* `Quat::IDENTITY` when it turns nothing (the read takes that as no turn, and a scene with
   a turn of nothing then reads the same bits as one with none: `turning_nothing_changes_nothing`).
3. **Where it turns about**, if not the centre, in `Orientation::pivot()` (a body-frame point; the
   motion then says where the pivot is, and the centre is `anchor − R·pivot`, `pose_at`).
4. **Its rate**, in `frequency()` (hertz; for the periodogram's comb), whether it is the same at
   every time in `is_constant()` (a read of a still body may be kept only then), its name in `kind()`
   and `KINDS`, what it starts as in `starter()` (valid as it stands), what is refused in
   `validate()` (each check names `{at}.Kind.field`; an axis that is not a unit vector is refused,
   so an axis is set whole, `set bodies[0].orientation.Spin.axis [0,1,0]`, never one component).
5. **Its path.** A turn about a pivot moves the centre: `cav-render/src/path.rs` (`orbit_rate`)
   draws that. A turn about the centre moves no path; the drawing carries the body's axes.

Nothing else needs touching: the read (`TreeBody::turned`, `ExactBody::turned`), the bundle, the
views, the paths, `ls`, the schema, the editors, `set`, MCP's `scene_set`, saving and loading all
follow from the type. Tests that then hold it: `orientation::tests` (the closed forms, by hand),
`paths::tests::the_walked_scene_has_every_kind_of_orientation` (add a body of the new kind to
`everything()`), `cav-sim/tests/turning.rs` (what a turned body reads, with control arms), and for a
turn that is a rigid body's own motion, a conservation check like
`a_free_top_conserves_its_angular_momentum`.

**Where the plumbing is, once, for a new kind of body.** A body that is read by something other than
`TreeBody` or `ExactBody` must take its turn as they do (`turned(f)`: `Rᵀ(p − x)` for the arm
points, `Rᵀẑ` for the line, the `_along` kernels) or say in its documentation that it ignores
turning (a point and a sphere do, except through a pivot).

## A walker: a rig, a bone, a swing

A body with a `rig` (`BodySpec.rig`, `crates/cav-sim/src/rig.rs`; TASK-S6-02) is a skeleton: bones in
parent-before-child order, each with a joint (`head`), the centre of its part at rest (`centre`), the
part (a `ShapeSpec`, voxelised once into a tree in the bone's own frame) and a mass. The body's `motion`
and `orientation` carry the whole figure; the `gait` turns the bones. It has no `shape`, and weighs its
parts (`mass` is not read: `BodySpec::mass_in`, `RigSpec::mass`). **Example to read:** the `walker`
starter in `scenes/starters.ron`.

1. **A new swing or a new gait.** `Gait::Walk` is closed-form sinusoids; a swing is
   `amplitude · sin(2π · harmonic · step_frequency/2 · t + phase)` about an axis through the bone's
   head, in `RigSpec::local_turns`. `Gait::Sway` (`crates/cav-sim/src/rig/sway.rs`, `SwaySpec`,
   `SwayWindSpec`, `SwayJointSpec`, `chain_modes()`, `chain_modes_with()`; held by
   `crates/cav-sim/tests/sway.rs`) is closed-form modal beam sway driven by `AnalyticWind`: it solves
   the lumped-joint beam eigenproblem (`DEFAULT_BASE_STIFFNESS_FACTOR` = 2 at the root joint, capped by
   `MAX_SWAY_MODES`; per-bone `SwayJointSpec::drag_centre` separates aerodynamic centre of pressure from
   mass centroid on crown-loaded branch tips, and heterogeneous per-bone `SwayJointSpec::damping_ratio`
   uses the diagonal stiffness-energy modal projection `ζ_r = (Σ ζ_j k_j φ_{r,j}²) / (ω_1 ω_r)`,
   neglecting off-diagonal non-classical modal coupling) with `+ − × ÷ √` only and evaluates each
   joint's steady-state harmonic response through `sin_cos_turns()`. The cycle is `turns(f, t)` and the
   portable trig, as every periodic
   law is. A bone with no swing (or `Gait::Sway` at `scale = 0` or in calm wind) is exactly
   `Quat::IDENTITY`, so a figure at rest does no arithmetic: a `Still` or zero-amplitude `Sway` rig is
   its parts as separate bodies, bit for bit (`swy3_zero_amplitude_and_calm_wind_read_bit_identically_to_rest_tree`).
   A new kind of gait is a variant of `Gait` with a branch in `RigSpec::local_turn` and `CompiledRig`,
   its refusals in `RigSpec::validate`, whether it departs from rest in `RigSpec::is_moving`, and its
   highest frequency in `RigSpec::frequency`.
2. **Forward kinematics** is `RigSpec::transforms(t)` (every bone), `bone_pose(i, t)` (one bone from its
   ancestors, the same bits) and `RigSpec::compiled()` (`CompiledRig::transforms`,
   `CompiledRig::bone_pose`, precompiling parent links and any `Gait::Sway` modal tables once for loops
   and `Rigged::new`): a bone's pose maps a rest-frame point `x` to `c + R x` in the body's frame,
   turned about its head, the head carried by the parent. Do not compose by hand elsewhere.
3. **The read.** `rig::Rigged` is one `Source`: each bone's tree is a `TreeBody` at the bone's pose
   composed with the body's, and the differences are summed in bone order. `read::rigged_body` builds it
   and counts its leaves against the body's share of `MAX_KERNEL_WORK`; bones whose material carries a
   density field (such as near-field crown clusters generated by `TreeRigSpec::generate` in
   `crates/cav-sim/src/rig/tree.rs`, held by `crates/cav-sim/tests/tree_rig.rs`) are evaluated along the
   posed arm line via `GradedCube::difference_along` with their curvature residual bounded by
   `Rigged::graded_ledger`. A pose never touches a leaf: the trees are made once at rest, so the mass is
   the same bits in every pose.
4. **The drawing** is one box per bone at its pose (`cav-render/src/scene.rs`), moving with the gait; the
   voxels of a walker are not yet in the voxel view (the S6-08 cage and the S6-20 camera body will want
   them: `RigSpec::trees` is the place to start).
5. **The starter** must stay valid, 70 kg and six bones: `starters::tests::every_starter_is_valid_and_unique`
   and `cav-sim/tests/walker.rs` (kinematics by hand with a control, mass in every pose, rest is rigid,
   the peak against the signal guide) hold it.

What it does not do yet, said so that nobody looks for it: the feet are not planted (the speed is the
path's; `Gait::speed` is `stride · step_frequency` for a path to match), a clip of an imported rig
(`Gait::Clip`) is refused in words until TASK-S6-17, and a skinned cage that blends between bones
is TASK-S6-08's.

## A new field of a body

1. Add it to `BodySpec` in `crates/cav-sim/src/spec.rs` with its doc, unit and range, and
   `#[serde(default)]` (with a default that changes nothing) so that scene files written before it
   still load.
2. Check it in `SceneSpec::validate` and add its limit to `spec::limits`.
3. Use it where it matters: `mass()` in `crates/cav-sim/src/read.rs` builds what the forward model
   sees of a body. Where a body is *put*, ask `Poses` (`SceneSpec::poses()`, or `Poses::of(scene, n)`
   / `SceneSpec::body_position` for one body), never `motion.position` or `BodySpec::pose` alone:
   `Poses` composes `In` frames as well as the motion's place and the orientation's turn.
4. If the dev scene files now differ from their builders' text, rewrite them once:
   `CAV_REWRITE_SCENES=1 cargo nextest run -p cav-sim -E "test(the_s1_scene_files_are_their_builders)"`,
   and read the diff before committing it (it should be additions of the new field only).

## Tests that then hold it

- `motion::tests::motions_follow_their_formulas`: add the new kind, with points worked by hand.
- `motion::tests::every_kind_has_a_starter_that_is_valid` and
  `every_motion_names_the_point_a_drag_moves`: fail until steps 4 and 7 are done.
- `motion::tests::a_period_is_when_the_motion_repeats`: add the new kind where it repeats and
  where it does not; and `cav-render`'s
  `path::tests::every_kind_of_motion_is_drawn_within_the_bound_or_flagged`: add it, quick, and
  its drawn path is measured against its true one.
- `motion::tests::motions_that_describe_no_path_are_refused_with_the_field`: add a refusal.
- `paths::tests::every_leaf_has_a_unit_or_is_dimensionless_and_a_stage`: fails if a number has no
  unit.
- `paths::tests::every_path_gets_and_sets` and the app's `every_schema_field_has_a_widget` walk a
  scene with every kind in it (`everything()` in `paths.rs`): add a body of the new kind there.
  `the_walked_scene_has_every_kind_of_motion` fails until you do.
- `paths::tests::ls_lists_children_with_kind_unit_range_and_doc` lists the kinds a body's motion
  can be: add yours to the list it expects.

Followed end to end on 24 Nov 2026 with a made-up kind (`Bounce`, a body rising and falling as
`|cos|`; the steps were seven then, before the path's): the steps compiled once `validate` and
`variant` had their arms, and `quick` failed in one place the recipe had not named (the `ls`
test above). Two things the first form of
this recipe did not say, and now does: `breaks` had a catch-all arm, so nothing asked about the
bounce's kinks; and nothing failed for the new kind being absent from the scene the path tests
walk.

## Things that go wrong

- A motion that depends on anything but `t` (a random number, the previous position) cannot be
  read at an arbitrary instant and breaks replay.
- Forgetting `breaks()`: the read still settles, with more halvings, or says it did not.
- A field without `x-unit`: `quick` fails in `cav-sim`, naming the path.

For the solver side of a body that collides (a new analytic shape, a new row of the soft step, how a
body is stepped), see [a contact body](a-contact-body.md).
