# TASK-S6-25: vehicles done properly: road kinematics

Built on a cloud session (Linux, CPU only). Branch `task/TASK-S6-25`. Code: `crates/cav-sim/src/road.rs`, `road/tests.rs`,
and one additive accessor set in `curve.rs` (`Route::turning`, `Route::is_exact_curve`). Research: `docs/research/vehicles.md` §4.1, §4.2, §7 (K1 to K4).

## What is there

- `Lane`: a motion tree's `Path` (`Lane::from_motion`, or from points, polyline / Catmull–Rom / Bézier) with its **signed** curvature (left positive), heading and
  smallest radius. A lane with a **sharp corner** (a turn across a joint with no arc) is refused in words.
- `Limits::of_class`: cruise ceiling, acceleration (SUMO, read), comfortable braking (assumed), emergency braking (Highway Code, UN R13, SUMO), jerk 0.6 m/s³
  (DMRB's transition limit, assumed as the drive's), lateral acceleration (car 2, bus 0.981, heavy 1.0 m/s², at most 4 where the bicycle model stops being valid)
  and the steering lock (the MAN's 39° read, the rest assumed). Each number says in its comment whether it is read or assumed.
- `Drive::plan`: a **jerk-limited** speed profile as pieces of constant jerk (every piece an exact cubic in time), slowed in every zone of the lane to
  `min(cruise, √(a_lat/κ_max))`. A forward pass (what acceleration can reach) and a backward pass (what braking can reach) fix the speed at every zone boundary; each zone
  is then accelerate, cruise, brake, with the peak found by bisection when the zone is short. Junction **stops** (distance, dwell) are zone boundaries at speed 0 with a
  dwell piece. `stopping_distance(v, b, j) = v²/2b + v b/2j` is the closed form.
- `Drive::state(t)`: the **kinematic bicycle on the rear axle** (the lane is the rear axle's path): heading, steering `δ = atan(Lκ)`, the centre of mass's side slip
  `β = atan(l_r κ)` (= `atan(l_r tan δ / L)`), yaw rate `vκ`, lateral acceleration `v²κ`, longitudinal acceleration, the centre of mass. `Chassis::of_class` takes `L` and
  `l_r = L × the front axle share` from the class's layout (S6-22).
- `Articulation`: the steady turn of tractor and semi-trailer: `R_kp = √(R₁² + a²)`, `R₂ = √(R_kp² − L₂²)`, hitch `atan(L₂/R₂) − atan(a/R₁)`, off-tracking
  `R_front − R₂`, and the **refusal** for `R_kp < L₂` (radius below `√(L₂² − a²)`, 10.81 m for the 10.81 m axle) in words. `Articulation::trailer(&State)` puts the trailer
  behind a driven tractor; `check_lane` refuses a lane tighter than the trailer can follow.

## Results (criteria written at the top of `road/tests.rs` before measuring; none moved)

| Test | Criterion | Measured |
|---|---|---|
| K1 `a_lateral_never_exceeds_its_limit` | 100 random polyline lanes (a class each in turn), `|v²κ| ≤ limit + 1e-9` at 3,000 times + kinks; the cap binds (within 1 % of the limit on ≥ 90 lanes) | holds on all 100; binds on 100 of 100 |
| K1 control | no cornering cap breaks the limit on ≥ 95 lanes | 100 of 100 |
| K1 cubic lanes | 30 random Catmull–Rom lanes at 4,000 times: within the limit; the control exceeds it on ≥ 25 | holds; control as required |
| Curvature bound of a cubic (after review) | certified by branch and bound: dense max of 4,000 samples a piece ≤ bound and ≥ 0.99 of it on 40 splines; ≤ bound on 200 hard splines (turns to 140°) and on the reviewer's near-cusp lane | dense / bound in [0.9980, 0.9993]; the near-cusp lane's bound is ≥ its 100,000-sample maximum, plan refused for steering; controls: 3-sample 3.6×, 64-sample 0.0002× of the truth on the zig |
| K1b profile | `ds/dt = v` and `dv/dt = a` to 1e-6 by finite differences; `a` within accel and braking; jerk 0 or ±j; ends at the lane's end at rest to 1e-9 | pass on 20 lanes of 4 classes; control: no jerk limit gives a step in acceleration |
| K2 `a_braking_stop_is_v2_over_2b` | stopping distance `v²/2b` (no jerk limit), `v²/2b + v b/2j` (jerk-limited), 1e-9 relative; emergency stop likewise | 116.66666666666663 against 116.66666666666667 (jerk-limited, 20 m/s, b = 3, j = 0.6); controls: a 10 % wrong b, and the no-jerk formula for a jerk-limited stop (+75 %), both far outside |
| K3 `heading_follows_the_tangent_plus_beta` | centre-of-mass velocity direction = heading + β within 1e-7 rad (4-point difference); yaw rate = `v tan δ / L` within 1e-6 | 15,278 samples over 40 lanes (polyline and spline, 4 classes): direction 1.1e-10, rate 6.6e-8; control without β: 0.27 rad; a 10 % wrong wheelbase breaks the rate by > 1e-3 |
| K4 `trailer_off_tracking_matches_the_formula` | `R₁ = 12.5 m`: hitch, `R₂`, off-tracking against an independent construction of the geometry (axle on its own circle, axis tangent) within 1e-9, for the three trailer axles | hitch 0.6902 / 0.8390 / 1.0203 rad, `R₂` 9.448 / 8.130 / 6.284 m (the note's 9.45 / 8.13 / 6.28), off-tracking 3.617 / 4.935 / 6.781 m. Controls: a sign error in the hitch, and a point trailer (L₂ = 0), both miss |
| K4 refusal | R₁ = 10 m with the 10.81 m axle is a refusal in words; `min − 1e-6` refuses, `min + 1e-6` does not | pass; the 8.19 m axle does take 10 m |
| trailer on a lane | on a 12.5 m arc the kingpin is at `R_kp`, the axle at `R₂`, the axis tangent, off-tracking from the positions equals the formula (1e-9) | pass for all three axles at three points of the arc |

## Calls worth a second look

- **The lane is the rear axle's path**, not the centre of mass's. It makes `ψ̇ = v tan δ / L` exact and the artic's `R₁` the lane's radius (the note's K4 asks for the tractor's rear-axle
  circle). The centre of mass then moves off the lane by `l_r`; the note's text writes the bicycle with the reference at the centre of mass (Kong 2015), whose steering for a given path would need an
  implicit solve. Recorded here, one line in S6.md §7.
- **The note's "a point trailer (L₂ = 0) gives zero off-tracking" is not what its own formula gives**: `R_front − R_kp = √(R₁² + L₁²) − √(R₁² + a²)` is 0.56 m on the K4 layout. The control is therefore
  that a point trailer's off-tracking and hitch differ from the real trailer's by more than 1 m and 1e-3 rad; the plan wins where they disagree.
- **The trailer is quasi-steady**: the hitch angle of the curvature now, no lag. A real trailer settles over about its own length of road. Fine for kinematics at traffic speeds, wrong for a lane that goes from straight to tight
  in a few metres (the trailer jumps); a later task can add the transient.
- **The profile is not a `Motion` node.** `Motion::Path` keeps its trapezoid `ramp`; `Drive::state` is what a population (TASK-S6-01) or the vehicle rig (S6-24) calls, and `Drive::kinks` gives the times the read's quadrature must cut at. Wiring a profile into the `Motion` enum would
  change the spec schema (and the undo snapshots) for no scene that uses it yet.
- **Junction stops are a list**, not events, since TASK-S29-06 does not exist; the list is what an event will write.
- **Cubic lanes**: the cap's curvature is a certified upper bound (see above); a lane with a true cusp is refused at construction.
- Lateral limits for heavy classes (bus 0.981, lorries 1.0 m/s²) and every comfortable-braking number are assumed.

## Speed and memory

No speed claim is made, so no profiler spans were added. Planning a lane of 7 points costs microseconds (the 20 road tests together run in 0.2 s in debug). **Memory:** nothing is added to the scene spec, so the undo history is untouched (`slow_the_undo_history_is_bounded_by_bytes` run in release: passes).

## Tiers run here

`cargo test -p cav-sim --lib`: 301 passed, 2 failed, both pre-existing on main (`dev::tests::the_s1_scene_files_are_their_builders`, `spec::tests::folders_save_and_cost_nothing_unused`; Linux). `cargo clippy -p cav-sim --all-targets -D warnings` and `cargo fmt` clean. Not run here: `cargo xtask quick` in full (apt installs were denied, so winit's system libraries are missing and cav-app/cav-render cannot build), `gpu`, `oracle`, `validate`.

## For the coordinator

No GPU, pictures or validation case are involved: **nothing to run on the owner PC** beyond the usual `cargo xtask quick`.

## After the review (PR 400)

IMPORTANT 1 (cubic curvature not an upper bound) fixed by the certified bound; IMPORTANT 2 (start speed silently replaced) fixed, with the end speed; MINOR: "same bits everywhere" softened to one platform, `CURVATURE_SAMPLES` removed (nothing left to guard; the bound is tested against dense maxima), `Drive::plan_articulated` added; NITS: Van arm merged, `CORNER` documented as a chord. Tests: `the_curvature_bound_of_a_cubic_is_certified_and_tight`, `a_lane_with_a_near_cusp_has_its_true_curvature_and_is_not_driven`, `the_curvature_bound_holds_on_hard_splines_too`, `a_start_speed_the_lane_cannot_brake_from_is_refused_not_replaced`, `a_drive_with_a_trailer_is_refused_on_a_lane_it_cannot_follow`; each fails when its fix is reverted (checked by mutation). The zig lane's bound is loose near the cusp (it stays at its depth limit): tightness is claimed for smooth lanes only.
