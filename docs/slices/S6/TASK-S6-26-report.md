# TASK-S6-26: vehicles done properly: body attitude

Built on a cloud session (Linux, CPU only). Branch `task/TASK-S6-26`. Code: `crates/cav-sim/src/vehicle/attitude.rs`,
`vehicle/attitude/tests.rs`, and two additive items in `road.rs` (`Lane::grade`, `Drive::attitude`). Research:
`docs/research/vehicles.md` §4.4 and §7 (A1 to A3).

## What is there

- `Suspension::of_class`: per class a **pitch gradient**, a **roll law** and the **roll-axis height**. Four-wheelers roll in proportion to
  lateral acceleration (`RollLaw::Gradient`); the motorbike and bicycle **lean** by the balance law `tan(lean) = a_y/g` (`RollLaw::Lean`), wheels and all.
  Every number is **assumed**: the note found no primary source, so each sits inside its brackets (roll 3 to 6 °/g cars, 6 to 9 trucks and buses, the van at the
  cars' top; pitch 2 to 4 °/g) and `the_gradients_sit_in_the_notes_brackets` pins that. The hatchback's 3.75 °/g is the note's own (1.5° at 0.4 g, tested).
- `Attitude::steady(susp, a_x, a_y, grade)`: `pitch = g_p·a_x` (nose up positive, so braking dips) and `roll = g_r·a_y` (about +x, so a car turning left is
  positive). `tilt_matrix` and `tilt_quat` are one turn (roll first, then pitch); `grade` turns the whole vehicle and is kept apart (`grade_quat`).
- `Drive::attitude(t, &susp)`: the drive's own `accel` and `lateral` and `Lane::grade(s)` (the lane's slope, `atan2(t_z, √(t_x²+t_y²))`).
- `tilted_properties(parts, susp, att)`: the sprung parts (every part for a two-wheeler) turned about the pivot `(x_s, 0, z_axis)`; mass, centre and inertia
  about the new centre, each part's own tensor turned (`R I Rᵀ`). `centre_shift` is the displacement alone.

## Results (criteria written at the top of `attitude/tests.rs` before measuring)

| Test | Criterion | Measured |
|---|---|---|
| A1 `steady_attitude_is_the_gradient_times_a` | all 11 classes, S-lane (straight, left arc, straight, right arc), 3,000 samples whose 5-point stencil holds no kink and no change of curvature: attitude = gradient × acceleration **measured by differencing the drive's speed and heading**, ≤ 1e-9 rad; the drive must reach ≥ half the smaller of accel and brake, and 0.9 of the lateral limit | pitch miss ≤ 8.6e-15, roll miss ≤ 2.0e-13 rad (worst: bicycle/motorbike lean); accelerations reached 1.5 to 2.7 m/s² and 0.98 to 2.0 m/s² |
| A1 controls | a gradient 0.1 % off, a flipped sign, the pitch gradient used for roll (hatchback, rigid lorry, motorbike) each exceed 1e-9 | all fire |
| signs and frames | braking dips the nose, accelerating raises it, a left turn raises a car's left side and lowers a bicycle's, an uphill lane pitches by its own slope (1e-12), quaternion = matrix (1e-15) | pass; control: the opposite order of roll and pitch differs by > 1e-3 |
| A3 `tilt_conserves_mass_and_moves_the_centre_by_the_formula` | each class's spec at 5 attitudes (roll alone, pitch alone, both): tilted mass = level mass **to the bit**; centre displacement = `(m_s/m)(R − I)(c_s − pivot)` ≤ 1e-9 m with `m_s`, `c_s` read from the parts' groups in the test; for roll alone, sideways `(m_s/m)·h·sin φ` | worst miss 2.4e-15 m (articulated lorry); `m_s/m` 0.74 (bus) to 0.90 (rigid lorry), 1.0 for the two-wheelers; level result equals `mass_properties` (centre 1e-12, inertia 1e-12 relative) |
| A3 controls | sprung = whole mass; axis at the road; rotating centres but not own tensors | the first moves the centre by ≥ half of `roll × M_u` (blind for the rigid lorry only, see below); the second by > 0.1 mm; the third misses `R I Rᵀ` by > 1 % |
| tensor | every part tilted: inertia = `R I Rᵀ` and centre = pivot + R(c − pivot), 1e-9 | pass |

## Calls worth a second look

1. **A2 (the second-order live filter) is not built**: it needs live motion, which is TASK-S29's. The closed form here is its steady state (the gradient is the filter's DC gain);
   `Suspension` will gain `zeta` and `omega` then. Recorded, not dropped.
2. **The gradients are assumed.** No primary source was found (note §4.4, §8). The note's effect calculation used 7.5 °/g for the SUV (3° at 0.4 g), which is *outside* its own 3 to 6 bracket;
   the table takes 5 °/g. TASK-S28's E1 must say which it reads. Roll-axis heights (0.10 to 0.20 m cars, 0.30 van, 0.40 bus, 0.50 rigid, 0.60 artic) are assumed from the usual roll-centre range.
3. **The A3 "sprung = whole mass" control is blind for the rigid lorry**: its axles sit at 0.5 m, exactly on the assumed axis, so the unsprung parts have zero first moment about it
   and the centre's shift is the same either way (physics, not a fault). The test says so, asserts the control for the other nine four-wheelers and caps the blind set at three.
4. **Two non-vacuity floors of A1 were slips and were changed before any attitude number passed them**: 1 m/s² of lateral acceleration (the bus's limit is 0.981) and half the acceleration limit
   (the motorbike's 6 m/s² is not reached at 15 m/s); both are now tied to the class's own limits. No tolerance on an attitude moved.
5. **Pivot x** is the sprung centre's own x (pitch and roll act through its vertical line), assumed; the pitch centre's real x only changes the shift at second order.
6. **A lean treats the whole two-wheeler plus rider as a point at the centre** (the rider's offset from it is ignored).
7. **Limits**: no bounce; the weight's component along a slope is not added to `a_x`; the trailer's roll is not modelled.
8. **Memory**: no `SceneSpec` field, no per-body or per-tower state: a pure library module. `slow_the_undo_history_is_bounded_by_bytes` is unaffected (run: see the slice notes).
9. **Speed**: no speed claim made; nothing here is on the read's hot path (the closed form is a handful of flops per sample), so no profiler span was added.

## Coordinator on the owner's PC

No GPU test or picture belongs to this task (nothing is drawn or read yet). `cargo xtask quick` and the platform-trig tests below are the only tiers.

## Tiers run here (Linux, CPU)

- `cargo clippy -p cav-sim --all-targets -- -D warnings` and `cargo fmt`: clean. `cargo test -p cav-sim --lib`: 387 passed, 2 failed, both the **pre-existing platform-trig** failures
  listed in the S6-02 notes (`the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`); the 8 attitude tests pass.
- Memory: `cargo test -p cav-memtest --release slow_the_undo_history_is_bounded_by_bytes -- --include-ignored` passes (no `SceneSpec` field was added).
- `cargo xtask quick` **did not complete here, for reasons outside this change**: workspace clippy stops on `winit` ("the platform you're compiling for is not supported by winit", this cloud box's
  target) and pyright reports 4 numpy-stub errors in `python/tests/test_figures.py`; neither file is touched by this task. The coordinator should run `cargo xtask quick` on the PC.

## After the review of PR 412

- IMPORTANT: `centre_shift`'s pitch doc corrected (nose up moves the sprung mass back); test `a_nose_up_pitch_alone_moves_the_sprung_mass_back_and_down` pins it by a hand value, and a flipped pitch sign in `tilt_matrix` fails it.
- Minor 1: `steady`, `Drive::attitude`, `tilted_properties`, `centre_shift` return `Result` and call `Suspension::check`; test `a_suspension_that_cannot_be_used_is_refused_on_every_working_path` (good suspension accepted as the control).
- Minor 2: portable trig noted in `plan/IDEAS.md`. Minor 3: closed by the hand-value test. Minor 4: unchanged, recorded.
- Nits: long `road.rs` doc lines wrapped; `xtask quick` has not completed anywhere (stated in the slice notes).
