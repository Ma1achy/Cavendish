# Adding a vehicle class, or changing a layout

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
- The motion, attitude and loading of a vehicle are later tasks (TASK-S6-25 to -27); a class here
  is the *mass layout* and its wheels.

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
