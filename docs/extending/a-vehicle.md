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

## The part library (profiles)

`crates/cav-sim/src/vehicle/library.rs` redraws a class's parts as scene solids. **Example to read:**
`try_model(VehicleClass::Hatchback)` and its test `vehicle_outlines_are_the_published_dimensions`.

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

## What not to do

- Do not add a part whose mass is not in the sum: the mass is the spec's by construction.
- Do not fit the held-out vehicle, and do not re-fit a class to make V1 pass: the targets are the
  published or regressed numbers of `crates/cav-sim/src/vehicle/nhtsa.rs`.
- The motion, wheels, attitude and loading of a vehicle are later tasks (TASK-S6-24 to -27); a
  class here is the *mass layout* only.
