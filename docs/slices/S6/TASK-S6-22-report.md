# TASK-S6-22: vehicles done properly: the spec, the checker and the 11-class table

Built on a cloud session (Linux, CPU only). Branch `task/TASK-S6-22`. Code: `crates/cav-sim/src/vehicle.rs` and
`vehicle/{classes,fit,nhtsa,fixtures,tests}.rs`. Research: `docs/research/vehicles.md` §2, §7 (V1, V2).

## What is there

- `VehicleSpec` (class, published mass, wheelbase, track, outer size, basis in words, parts, a car's targets), `Part` (a cuboid or a
  wheel, mass, sprung or not) and `mass_properties` (exact: each part's own tensor plus the parallel-axis rule).
- The table of **11 classes** (`classes::table()`): hatchback, saloon, SUV, battery-electric hatchback, supermini (laid out on the
  Yaris's dimensions), van, bus, rigid lorry, articulated lorry, motorbike, bicycle. Cars from Argonne's shares; the rest by hand
  from the note's published masses. Every assumed number says so in its comment. *Reading of "11":* the note's `classes.py` has
  eleven layouts counting the Yaris; I made the Yaris-sized car a class in its own right and its **measured** numbers the
  held-out fixture.
- **The fourth knob.** The note said the roll needs a fourth, shell-width, knob. Widening the shell to the roll target needs
  1.16 to 1.24 times the car's width (parts outside the outline, which G1 of S6-23 will refuse) and takes the yaw to +7 %. I chose the
  **sill share** instead: a fraction of the lower body carried in two low sills at the edges of the width. For each sill share on a
  0.05 grid the three other knobs are solved exactly (front axle fraction, centre height, pitch), and the share is the one with the
  least `max(|yaw miss| / 4 %, |roll miss| / 10 %)`. **Consequence, stated plainly: for the cars, yaw and roll are now fitted, not
  held out**; what is held out is the measured Yaris (and the Silverado when it can be laid out). Fitted constants are in `fit::baked`,
  held to the method by `refit_reproduces_the_baked_knobs`.
- NHTSA's 16 base rows as Rust data (`nhtsa.rs`), reproducing the note's coefficients 0.2237 / 0.2370 / 0.1643 and class means.
- Fixtures: the Yaris (measured, full), the Silverado (see "For the owner").
- Recipe `docs/extending/a-vehicle.md`; `docs/ARCHITECTURE.md` row; `docs/extending/README.md` row.

## Results (criteria written in `vehicle/tests.rs` before measuring; none moved)

| Test | Criterion | Measured |
|---|---|---|
| mass of every class | parts sum to spec ≤ 1e-12 relative; control: lightest part dropped breaks it | all 11 pass; control ≥ 1e-6 |
| V1 `vehicle_classes_match_their_specs` (5 cars) | front ≤ 1 %, height ≤ 2 cm, pitch, yaw ≤ 4 %, roll ≤ 10 % | all pass. Yaw / roll: hatchback +3.4 / −6.9 %, saloon +3.2 / −8.0 %, SUV −2.6 / +6.5 %, EV +1.0 / −1.8 %, supermini +1.4 / −1.5 % |
| V1 held-out Yaris | mass 3 %, height 2 cm, pitch, yaw 5 %, roll 12 % (measured values) | mass 0, height 0.39 cm, pitch +3.8 %, yaw +1.5 %, roll −2.8 % (all inside). The roll passes because the fitted regression target (383) happens to sit near the Yaris's measured 388; the note's 3-knob layout missed it by −13 % |
| V1 held-out Yaris **centre position** | within 2 cm | **fails: 3.6 cm.** Pinned, not hidden (below) |
| control: engine moved 0.5 m | front fraction > 1 % | ×1.41 hatch, ×1.34 saloon, ×1.41 SUV, ×1.44 supermini (fires, narrowly); engine + gearbox ×2.3 to ×2.5; EV motor alone ×0.94 (does **not** fire: the check's blind spot), EV pack ×4.16 |
| control: one uniform box | misses the height and the roll | height ×8.9 to ×13.2 of 2 cm; roll ×1.05 (saloon, barely) to ×2.5; pitch **not** caught for EV (×0.03) and supermini (×0.10), as the note found |
| control: no sill knob | the note's roll misses return | −18.3 / −19.4 / −15.4 % (hatchback, saloon, EV), fail the 10 % |
| V2 voxelised hatchback, 5 cm, supersample 2 | mass ≤ 1e-12, centre ≤ 1 % of length, inertia ≤ 1 % | mass exact, centre < 0.0001 m, inertia errors 0.10 % roll, 0.19 % pitch, 0.26 % yaw |
| V2 controls | engine dropped breaks mass; a different layout (no sill) is told apart | mass off 6.7 %; roll differs ≥ 10 % |
| checker | split boxes = the whole box; wheel tensor against quadrature to 1e-4 | pass; parallel-axis-free control misses > 50 %; cuboid-for-wheel control > 25 % |

### The Yaris's centre position (a call for a second look)

The layout is fitted to the **compact-class** mean front fraction (0.611); the measured Yaris is 0.597; 0.014 of a 2.54 m wheelbase is
3.6 cm against V1's 2 cm. The miss is the target's, not the layout's: `the_yaris_centre_position_miss_is_the_class_targets_and_not_the_layouts`
asserts the layout's front fraction equals the class mean and the miss equals (mean − measured) × wheelbase to 0.1 mm, **and that it
still fails 2 cm** (so the day someone fixes the target, that test says to promote the check). It also asserts the six compact rows'
own front-fraction scatter (standard deviation 0.017, 4.3 cm of this wheelbase) is above the tolerance: a class mean cannot be expected to meet 2 cm. I did not move
the tolerance and did not tune the target to the Yaris (that would no longer be held out). The v1 text of the note ("that is the
builder's fourth knob, not a tolerance to move") is right for the roll and wrong for the centre: no shell knob can fix a target.
Idea for `plan/IDEAS.md`: a front fraction model that depends on wheelbase and overhang, from the 16 rows.

### For the owner

- **Silverado.** The NCAC PDFs could not be fetched here (proxy 403). Only a search summary was seen: two columns for each number
  (pitch 6155 / 6059, yaw 6453 / 6537, roll 1051 / 1049 kg m², CG height 710.1 / 730.3 mm), mass 2337 kg (full tank; the model, with the fuel
  removed, is 2270 kg), order unverified. `fixtures::SILVERADO` holds the means and the test checks only consistency (columns within 3 %,
  triangle inequalities with a control). **No front axle fraction, wheelbase or outline was read, so no layout is held to it**; the test
  asserts `front_fraction.is_none()` so adding one forces the layout. Someone with the PDF should read the vehicle column, the CG x, the wheelbase
  and the outline.
- The bus, rigid and artic layouts carry the note's assumed masses (note §8); this task does not change them.

## After the review (PR #378)

See the PR comment for each finding. Code: `try_mass_properties` and `LayoutError`; `baked` returns `Option`; `VehicleSpec::outline_excess`; `Measured::verified`; the Yaris test renamed to `the_held_out_yaris_passes_all_but_its_centre_position`; new tests `a_corrupt_layout_is_refused_in_words`, `baked_knobs_exist_for_cars_only`, `fitted_shells_overshoot_the_outline_by_the_measured_amount`. V1 is **not fully met** and for the cars is a regression guard (see S6.md §7). The motorbike's and bicycle's spec heights now include the rider (1.65 m, 1.75 m, assumed).

## Not done here

Part library as profiles (S6-23), wheels (S6-24), kinematics (S6-25), attitude (S6-26), loading (S6-27) are their own tasks. No speed claim
is made, so no profiler spans were added; the whole vehicle test group runs in 0.02 s (debug).

## Tiers run here

- `cargo test -p cav-sim --lib`: 265 passed, 2 failed, **both fail identically on origin/main** (`dev::tests::the_s1_scene_files_are_their_builders`, `spec::tests::folders_save_and_cost_nothing_unused`; Linux platform floats / files, pre-existing, not touched).
- `cargo clippy --workspace --all-targets -D warnings`: clean for every crate except `cav-app` and `cav-render`, which cannot build on this box (`winit` reports the platform unsupported, with or without the system libraries); `cargo fmt` clean; `xtask recipes` test passes.
- `cargo xtask quick`: stopped at clippy (winit, above) and pyright (4 errors in `python/tests/test_figures.py` from this box's numpy typing, a file this task does not touch). Not completed here: please run it on the PC.

## For the coordinator

No GPU, no pictures and no validation case are involved: **nothing to run on the owner PC** beyond the usual `cargo xtask quick`.
