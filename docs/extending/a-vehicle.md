# Adding a vehicle class, or changing a layout

1. **A new class** needs a line in `Limits::of_class` (the match is exhaustive, so the compiler
   asks): cruise ceiling, acceleration, comfortable and emergency braking, lateral acceleration
   (at most `MAX_LATERAL`, 4 m/s², where the bicycle model stops being valid) and the steering
   lock. Say in a comment which numbers are read and which assumed, as the table does.
   `the_limits_table_is_usable_and_within_the_models_validity` checks every class.
2. **The chassis** (wheelbase, and `l_r`, the rear axle to the centre of mass) comes from the
   class's layout (`Chassis::of_class`); nothing to add. `a_chassis_has_its_centre_where_the_layout_puts_it`
   holds `l_r = L × the front axle's share`.
3. **A trailer** is an `Articulation` (tractor wheelbase, fifth wheel ahead of the rear axle,
   kingpin to the trailer axle). `TRAILER_AXLES` is held to the part layout by
   `the_trailer_axles_are_the_layouts`; change both together.
4. **Stops** (a junction, a give-way line) are `Request::stops` as (distance, dwell); S29's events
   will feed the same list.
5. Do not lift a limit to make a scene drive: a lane the class cannot take (a bend past the
   steering lock, a trailer's jackknife) is refused in words, and the fix is the lane.
A vehicle is driven along a lane (a motion tree's `Path`): `Lane::from_motion` → `Chassis::of_class`
→ `Drive::plan(&lane, &chassis, &Request::cruising(v))` → `Drive::state(t)`.
## Road kinematics (`crates/cav-sim/src/road.rs`)
- A part's solid comes from `shape_for(name, size, car)`: a name that matches gets a profile solid (a
  car's `floor and lower body` a Catmull-Rom side outline, `roof and pillars` and `glass` a trapezoid,
  `handlebar` a cylinder, axles and shafts cylinders), anything else a rounded block. A wheel is
  `wheel_shape(radius, width)`. **No mesh**: do not add one; a profile built from the published outer
  dimensions carries only facts.
- Identical solids are one shape and many parts (`VehicleModel::shapes`, `LibraryPart::shape`).
- Adding a class: its `front_overhang()` (where the outline's front is), a `credits()` entry for every
  published dimension (`read`, `secondary` or `assumed`: say which), and a line in G1's loops by being
  in `VehicleClass::ALL`. The model is refused in words if a wheel is not tangent to the road, or no part
  comes within `MAX_STRETCH` of an outline side. `draw` also refuses a corrupt spec (NaN, no parts, wheels alone) in words and
  never panics (`a_corrupt_spec_is_refused_in_words_and_never_panics`).
- Wheels are never moved, except that the articulated lorry's trailer wheels go with the trailer
  (`TRAILER_SHIFT`). A part's solid is chosen by its **name** (`shape_for`): `the_names_pick_the_intended_profiles`
  fails if a rename turns a profile into a block.
- Do not move a part in `layout_parts` to improve the inertia: the library's job is the outline; the
  checker's layout (`classes`) carries the published inertia.
`crates/cav-sim/src/vehicle/library.rs` redraws a class's parts as scene solids. **Example to read:**
`try_model(VehicleClass::Hatchback)` and its test `vehicle_outlines_are_the_published_dimensions`.
## The part library (profiles)
**Example to read:** `car_parts()` in `crates/cav-sim/src/vehicle/classes.rs` (a fitted car) and
`van_parts()` beside it (a layout by hand); the checker is `mass_properties()` in
`crates/cav-sim/src/vehicle.rs`; the research is `docs/research/vehicles.md`.

A vehicle is a `VehicleSpec`: a class, its published mass, wheelbase, track and outer size, its
parts (a cuboid or a wheel each, with a mass and sprung or not) and, for a car, its targets. The
**mass is the spec's to 1e-12 relative** because every part's mass is fixed first; where the centre
sits and how the inertia comes out is the layout's. The frame is x forward, y left, z up, the origin
on the road under the front axle.

## Adding a class

1. Add the variant to `VehicleClass` and to `VehicleClass::ALL` (the table's order, and its length
   in the type).
2. **A car** (published front axle split, centre height, inertias): add its `CarDims` (published
   dimensions, kerb mass, which NHTSA group's class means it is fitted to, the basis in words),
   a line in `car_dims()`, and call `fit_car()` on it: it returns the knobs to put in `baked()`
   in `crates/cav-sim/src/vehicle/fit.rs`. `refit_reproduces_the_baked_knobs` then holds the
   constants to the method.
   **Anything else** (no published inertia to fit): lay the parts out by hand in a `*_parts()`
   function, naming in its comment which numbers were read and which are assumed.
3. Add the class to `spec()`, with its mass at the loading it stands for (the parts must sum to it).
4. Tests: the class is in `the_table_has_eleven_classes_whose_parts_sum_to_their_mass` by being in
   the table (rename that test with the count); a car goes into `CARS` in
   `crates/cav-sim/src/vehicle/tests.rs`, where `vehicle_classes_match_their_specs` holds it to
   V1's tolerances and the two control tests show those tolerances can fail.

## Held-out numbers

A measured vehicle goes in `crates/cav-sim/src/vehicle/fixtures.rs` and is **never a fit target**:
the layout is fitted to a class mean, and the measured vehicle is compared with it afterwards
(`the_held_out_yaris_passes_all_but_its_centre_position`). If it misses, say why in the test, do not move a
tolerance (`the_yaris_centre_position_miss_is_the_class_targets_and_not_the_layouts`).

## What not to do

- Do not add a part whose mass is not in the sum: the mass is the spec's by construction.
- Do not fit the held-out vehicle, and do not re-fit a class to make V1 pass: the targets are the
  published or regressed numbers of `crates/cav-sim/src/vehicle/nhtsa.rs`.
- A class here is the *mass layout*; its wheels, road kinematics, attitude and loading are the sections below.

## The wheels and steering rig (TASK-S6-24)

`Rig::from_spec` in `crates/cav-sim/src/vehicle/rig.rs` takes every wheel part of a spec (front-axle wheels
are steered; a pair of tyres on one side of an axle share a hub; a semi-trailer's wheels, named `trailer …`,
are left to the trailer's own rig) and, given a lane as an `Alignment` (straights, arcs, clothoids) and the
arc length the rear axle has run, `Rig::at` returns each wheel's centre, steer and spin. A new class gets a rig
by having wheel parts at the right places; nothing else to add. Three rules to keep:

- **Spin is for the picture only.** `WheelState::pose_for_draw` has the steer and the spin; `WheelState::pose_for_read`
  has the steer alone, and the read must be given that one: a spun voxel wheel's lattice turns with it and reads
  1e-7 rad away at 10 cm cells (3 m), an exact cylinder 1e-16 rad away (`tests/wheels.rs`).
- A wheel's spin is its own arc length over `r_eff` (the spec's wheel radius), closed form for a fixed wheel
  (`s − y ψ`), a Gauss–Legendre integral for a front wheel; never integrate a rate step by step.
- A lane too tight for the wheels (`κ y ≥ 1`) is refused in words, not clamped.

Tests to extend: `wheels_roll_without_slip` and `ackermann_holds` in `crates/cav-sim/src/vehicle/rig/tests.rs` (add the class to
their lists), and `spin_does_not_change_the_read` in `crates/cav-sim/tests/wheels.rs`.

## Body attitude (TASK-S6-26)

`crates/cav-sim/src/vehicle/attitude.rs`. A new class needs one arm in `Suspension::of_class`: a pitch gradient
and a roll gradient (degrees per g through `per_g`, **inside the research's brackets**, and say in the comment that
it is assumed unless you have a source), and a roll-axis height below the sprung centre's. A two-wheeler takes
`RollLaw::Lean` and axis height 0. Rules to keep:

- **Signs.** Pitch is nose up positive (braking is negative); roll is the right-handed turn about +x (a car turning
  left rolls positive, a bicycle leaning into it negative). `Attitude::tilt_quat` and `tilt_matrix` agree (tested).
- **Mass first.** Tilting turns parts about the pivot `(x_s, 0, z_axis)`; the total mass must come out the same to
  the bit, which `tilted_properties` does by summing in `mass_properties`' order. Mark a wheel, axle or anything on the
  hubs `Group::Unsprung`, or it will roll with the body: the centre's shift is `(m_s/m)·h·sin φ`.
- **Grade is not tilt.** `Attitude::grade` turns the whole vehicle (`grade_quat`), wheels included.
- The live filter (second order, ζ and ω per class) is TASK-S29's; the gradients here are its DC gain, so keep them
  as the steady state when the filter lands.

Tests to extend: add the class to the lists in `steady_attitude_is_the_gradient_times_a`, `the_gradients_sit_in_the_notes_brackets`
and `tilt_conserves_mass_and_moves_the_centre_by_the_formula` (all loop over `VehicleClass::ALL`).

## Loading and spread (TASK-S6-27)

`crates/cav-sim/src/vehicle/loading.rs`. A `VehicleSpec` is one loading (a car: a 75 kg driver and 90 % fuel). `LoadingModel::of_spec(&spec)`
finds the parts a loading replaces **by name** (`driver …` or `rider …`, the class's fuel part, `payload`), keeps the rest as it is, and
holds the class's seats, tank, payload box and spreads; `model.draw(seed, member)` gives one member's `Loading` (numbers only) and
`model.build(&spec, &loading)` its layout. `model.member(&spec, seed, k)` is both. Rules to keep:

- **Every number is keyed** (`cadence::unit(seed, STREAM_VEHICLE_LOADING, member, slot)`), a slot being a kind of number and a seat or part: member `k` never depends on the
  others, and a new seat takes a new slot instead of shifting the old ones. Never add a counter or a shared stream.
- **A spread has an exact mean and deviation** (`Spread`: fixed, uniform, triangular, four-uniform bell), so L2 can state its 3 σ bar; add a kind only with its mean, variance
  and kurtosis, and `+ − × √` only (the same bits everywhere). No clipped normals.
- **A new class** needs a `match` arm in `LoadingModel::of_spec` for its seats, fuel part (name, how full the layout has it, the shell that is not fuel) and payload, with each number
  marked read or assumed. A part the loading replaces must have the name `of_spec` looks for (a rename is refused in words: `a_loading_that_cannot_be_built_is_refused_in_words`).
  The test loops over `VehicleClass::ALL`, so the new class is held to L1, the placement checks and `the_nominal_loading_gives_back_the_spec`.
- **Fuel stands on the tank floor** (depth = share × the tank's height), a **payload** stands on its load floor with the **centre height drawn** (UMTRI's 2.03 m is the
  articulated lorry's mode, 70 to 105 in the span), and occupants are `classes::occupant`'s de Leva layout at the seat's hip. The built spec's `mass` is the parts' sum and its
  `targets` are `None` (the published targets are the nominal loading's).
- Not wired to a scene (populations are TASK-S6-01): `member` is what a population's template will call.

## Tanker slosh (TASK-S6-27)

`crates/cav-sim/src/vehicle/slosh.rs`. `Slosh::cylindrical(radius, depth, liquid_mass, g)` is the note's §4.5 pendulum (`l`, `m`, `ω`); `Slosh::live` is the sloshing mass as a
`Live` body on a spring (`k = m ω²`) anchored to a point, which S29's live motion integrates; `rectangular_omega` is the rectangular tank's first mode. The rest of the liquid
(`rigid`) belongs with the tank. A tanker under way anchors the spring to its own live body (`SpringEnd::Body`): the population's wiring. Abramson's formula is for a vertical
cylinder and is **not verified against a lying tanker**; `tanker_slosh_period` checks the integrator against the formula, not the formula against a tanker.

## The vehicle-effects ledger (TASK-S6-28)

`crates/cav-sim/src/vehicle/effects.rs` (the engine's read of a layout: `sample`, `Cloud`, `place`, `layout_reading`, `point_reading`, `tilted_points`) and
`crates/cav-sim/src/vehicle/effects/tests.rs` (E1, `vehicle_effects_hold`). E1 reads the note's §5 effects (`docs/research/vehicles.md`) again with the real forward model on the **spec table's layouts**
(`classes::spec`, the checker's, **not** `library`'s, whose cars are 6 to 25 % light in inertia) and holds them to the note's printed table, which the test **parses** from
`docs/research/vehicles/engine_sizes.out.txt` (no number is copied by hand): within 10 % at D = 1 to 10 m and 25 % at 20 to 100 m wherever the note's value is 1 µrad or more, and the same class
(MATTERS, AUDIT, LOOK) at every tabulated D. Rules to keep:

- **A new class** is read by being in `CLASSES` with its label in `key()` (the note's printed name). A class the note has no row for cannot be held to it: add the row to the note's
  script first (`engine_sizes.py`, re-run, commit its output), never a number to the test.
- **A changed layout** that moves a row by more than its band fails `vehicle_effects_hold` and says which cell: that is E1 working. Do not move a band; say in the slice notes whether the layout or the note was wrong
  (the note's output is regenerated only by its script).
- **The roll rows** use the note's angles and pivot heights, not `Suspension::of_class`'s gradients; `the_attitude_modules_roll_reads_as_the_notes` ties the module's angle and turn to the note's hatchback row, and
  `the_modules_pivot_height_is_within_the_notes_own_25_percent` keeps its assumed 0.12 m axis inside the note's own ±25 % claim. The SUV's roll is the note's 3° (7.5 °/g), not the table's 5 °/g (2° at 0.4 g).
- **Every control** is `Config` set to break one property (`as_point`, `shift_scale`, `angle_scale`, `pivot_dz`, `swap_axis`, `passenger_scale`); add a row and add its control, or it can pass on nothing.
- The ledger reads about a hundred and fifty clouds of a few hundred points each: about 2 s in a debug build, so it is in the quick tier. It uses no GPU and no threads.

## The far read (TASK-S6-29)

`crates/cav-sim/src/vehicle/far.rs`. A vehicle far from a tower is read by its moments, not its parts:
`FarVehicle::of_parts(&spec.parts)` (the parts' Gauss points, `sample`; a new part shape needs an arm in `sample`
that holds its mass, centre and second and third moments, which is what the test of the summary checks against
`mass_properties` for the boxes). `plan(&reader, tower, at, turn, tolerance)` returns the lowest order (1 the mass at the
centre of mass, 2 with the second moments, 3 with the third) whose ledger is within the tolerance, with the first order
left out (`omitted`) and the ledger in radians; `None` is "read it near", never "read it anyway". Rules to keep:

- **The ledger is part of the read.** Put `plan.kept` and `plan.ledger` wherever the read goes (a population's ledger
  sums them); never read at a lower order than the plan and quote its ledger.
- **Turn the moments with the vehicle** (`placed(at, turn, kept)` takes the vehicle-to-world turn). Unturned, an
  articulated lorry end-on breaks the ledger (`the_moments_are_turned_with_the_vehicle`).
- **Use a layout whose moments you trust**: the checker's (`classes::spec`), not the part library's, whose cars are 6 to
  25 % light in inertia (TASK-S6-23).
- The octupole is the last order read; for a vehicle that needs more the answer is the near read.

Tests to extend: add the class to `CLASSES` in `crates/cav-sim/src/vehicle/far/tests.rs`; `far_vehicle_is_within_its_ledger`
and its controls then cover it (the criteria are at the top of that file).
