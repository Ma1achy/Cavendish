# Adding a kind of motion, or a field of a body

**Example to read:** `Motion::Linear` in `crates/cav-sim/src/motion.rs`, and the field `radius`
of `BodySpec` in `crates/cav-sim/src/spec.rs`.

A body is data (`BodySpec`: a label, a mass, a radius, a `Motion`, an optional `Orientation`, when it exists). A motion is a
closed form in time: the forward model asks where the body is at any instant of a flight, so a
motion must be a function of `t` alone, cheap, and smooth between the times it says it is not.

## A path of several legs, today

`Motion::Pass` is one straight leg. A walker, a lift that waits, or a car with a turn is a chain of
bodies, one `Pass` a leg, each with `appears` at the leg's start and `vanishes` at its end (the
first with no `appears` and the last with no `vanishes` for a mass that waits before and after).
The forward model cuts its quadrature at every `appears` and `vanishes`, so the join is exact.
`crates/cav-sim/tests/carlton.rs` (`walk`) builds the five trajectories of Carlton and McCabe's
Fig. 3 this way, and checks them against Eq. 13 (`oracle/tests/carlton.rs`). Until S6's `Path`
and `Walk` routes land, this is how a multi-leg path is made.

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
   instants: a motion with a kink in every period (a bounce) cannot be said this way, and is not
   a motion to add until `breaks` can answer for a span of time.
4. **What a drag moves.** In `Motion::anchor()`, the point a drag in a pane moves and the name of
   the field that holds it.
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
- **A pose of a live body** is asked of `Poses` (it holds the scene's `Tracks`), not of
  `motion.position`: that integrates the body alone from its spawn for one kilogram. A spring to
  another body is joined only in `Poses`.
- **Throwing one:** `live::spawn` builds the one spec every surface sends (console `spawn`,
  `cav spawn`, MCP `command`, the panel's Place tool: an `Insert`); a new way to throw must call
  it, so that `spawn_from_every_surface` (`crates/cav/tests/spawn.rs`) keeps holding. An impulse on
  a body that is not live is `live::impulse`.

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

## A new field of a body

1. Add it to `BodySpec` in `crates/cav-sim/src/spec.rs` with its doc, unit and range, and
   `#[serde(default)]` (with a default that changes nothing) so that scene files written before it
   still load.
2. Check it in `SceneSpec::validate` and add its limit to `spec::limits`.
3. Use it where it matters: `mass()` in `crates/cav-sim/src/read.rs` builds what the forward model
   sees of a body. Where a body is *put*, ask `BodySpec::pose` (or `position`), never
   `motion.position`: the pose is the motion's place and the orientation's turn.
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
