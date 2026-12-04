# TASK-S6-13: live motion

Branch `task/TASK-S6-13` (a draft PR to `main`), built on TASK-S6-12 (time without limit). Rows of
`docs/slices/S29.md` §3: L1, L2, L3, L5 (all but the wasm half), L6 (all but "a time before its
rule could fire"), L7 and T2; **L4 (the asymmetric free top) is TASK-S29-05**. Every criterion was
written in the head of its test file (`crates/cav-sim/tests/live_motion.rs`, `crates/cav/tests/
spawn.rs`) before anything was measured.

## What was built

| Part | Where |
|---|---|
| `Motion::Live(Live { at, state, law, step })`, `Law` (gravity, `Drag`, `Spring`, `Force`/torque as `TimeFunction`, `inertia`), validation naming the field | `cav-sim/src/live.rs`, `motion.rs` |
| Gravity alone: the closed-form flight `x₀ + v₀τ + ½gτ²` (ledger line 0); a constant spin: closed form through `time::turns` and `trig` | `live::flight`, `live::closed_rotation` |
| RK4 for a system of bodies joined by springs (one `Group`, body order, two force evaluations a step, no allocation) | `live/integrate.rs` |
| Strang splitting of the free rigid body with Cayley rotations and torque half kicks (second order; TASK-S29-05 composes it to fourth) | `integrate::Rotor` |
| `Tracks`: recorded `(x, v, a)` and `(q, q̇, q̈)` at each step's end, run on demand under a lock, the quintic Hermite between steps, the track also run at half the step | `live/track.rs` |
| The ledger's `live` line: `LiveBound` (the point-mass bound as a source), `read::live_ledger`, added to a shot's estimate | `live.rs`, `read.rs` |
| `Poses::new` makes the scene's tracks once; `read.rs` (`mass_with`, `voxel_body`) and the render path go through them | `pose.rs`, `read.rs`, `cav-render/src/path.rs` |
| `Motion::velocity` (exact, every kind), `BodySpec::velocity`, `live::impulse` | `motion.rs`, `spec.rs`, `live.rs` |
| Spawn: `live::spawn` (one spec), console `spawn`, `cav spawn`, MCP via `command`, `Shell::throw_at` for the panel | `live.rs`, `cav-engine/src/console.rs`, `cav/src/main.rs`, `cav-app/src/shell.rs` |
| `cav bench live --bodies 1,100` | `cav/src/bench.rs` |
| `docs/ARCHITECTURE.md` (a row), `docs/extending/a-body-or-a-motion.md` (a section), `docs/slices/S29.md` §7, `plan/IDEAS.md` | |

## Criteria and measurements

| Row | Criterion (before measuring) | Measured | |
|---|---|---|---|
| L1 | flight = the parabola bit for bit at 10⁴ times, line 0; RK4 forced by a zero spring within the ledger and the line ≤ 1e-9 rad at tower 1 over 60 s; symplectic Euler misses ≥ 1e-3 m at 10 s | bits equal, line 0; worst error ÷ line **0.16**; line **3.7e-14 rad**; Euler 0.19 m | met |
| L2 | a live spring is `Linear` within the ledger's metres over 10³ periods and its radians at the shots; a live `Circular` likewise; RK2 leaves the ledger | worst error ÷ line 0.39; radians within (line + the quadrature's estimate) at five towers; RK2 9.1e-2 m against a line of 3.8e-7 m | met |
| L3 | true error ≤ line at every one of 6,000 shots, steps 2⁻⁴ … 2⁻¹⁰, damped spring and quadratic-drag fall; largest line ≤ 100× largest error; the line without its interpolation part is below the error at 2⁻⁴ | all hold; the line is 1.9× the error at 2⁻⁴ (spring), 26× at 2⁻¹⁰ (the rounding floor); doubling alone below the error between nodes at 2⁻⁴ | met, after a correction (below) |
| L5 | same bits on 1, 2, 8 threads, from the scene's JSON, tracks asked in a scrambled order; the journal replayed gives the same digest, bytes and signal; `mul_add` never called | all hold; a one-bit force or velocity change shows | met, except the wasm half and `dev-events` (below) |
| L6 | console, `run_script`, `Insert`, `cav spawn`: the same body bytes, one journal entry, one undo; refusals in words | holds | met, except "a time before its rule could fire" |
| L7 | `velocity` of all seven kinds ≤ 1e-9 relative of a centred difference; `Δv = J/m` exact, `ΔL = r × J` to 1e-14; a forward difference breaks the first check | holds | met |
| T2 | an hour of one body (921,600 steps with doubling) ≤ 1 s on one thread; 100 bodies with springs ≤ 60 s | **0.64 s**, **48.5 s** (the cloud box, not the build PC) | met here |

**The one correction a measurement forced (L3).** The ledger's rounding floor was first the
statistical `16 ε √steps`; the L3 test caught it 0.05 % optimistic on a fall from 10 km (the same
fraction is added at every step, so the rounding does not average out: B1's secular drift). It is
now `ε · steps · (|x| + τ|v|)`, linear in the steps, never optimistic. The test, the oracle and its
tolerance did not move. Also: L3's control arm and the render test's first control were wrong in
premise once, and say so in their comments.

## Calls worth a second look

1. **The brief's point-mass bound is dimensionally right** as written (`m δx (1/r_l² + 1/r_u²)`:
   the potential differences the flight integrates, not accelerations): built as written.
2. **Integration error = step doubling's difference × 2**, not "the largest difference": Richardson's
   16/15 with a margin, so that the line bounds the error of the *coarse* track as recorded.
3. **A rounding floor in the line**, linear in the steps (above).
4. **Inertia is a field of the law** (`Law.inertia`, kg m², principal axes = the body's axes), not read
   from the body's tree (S3): the tree's tensor needs a principal-frame rotation (`plan/IDEAS.md`).
   A body with no inertia and no torque turns at a constant spin, in closed form.
5. **A force's time function is a constant, keyframes or a periodic law**: S25 has no expression
   language to reuse (a density field is a closed list of kinds).
6. **A track is held whole** to `MAX_TRACK_STEPS` = 2²⁰ (176 MB a body), not windowed with
   checkpoints every 2¹² steps (the brief; 2²² held): a stepped body whose run is longer is refused
   in words by `SceneSpec::validate` (a coarser step, a `vanishes`, or gravity alone, which has no
   steps). The "seek back through a checkpoint" arm is therefore trivial: a track is never dropped,
   and the test asks it in scrambled order instead. `plan/IDEAS.md` has the windowed design.
7. **A spring pulls the body that lists it** only; a pair lists it twice. Bodies a spring joins must
   spawn at the same instant and step alike (refused in words otherwise).
8. **`BodySpec::pose` of a stepped live body integrates it alone** (a spring to another body left
   out) behind one per-thread memo of pure answers (`live::solo_memo`; `cav-sim`'s `lib.rs` doc now
   says its state is three things). Scene-level consumers (the read, `Poses`) are exact; the
   renderer's per-frame pose, the camera, the inspector and `Motion::position` (one kilogram) are
   solo, so a body sprung to another live body is *drawn* as if alone. The path of a stepped body is
   drawn through one track (a test).
9. **A live body has no `orientation`** (refused in words) and is `turned` in the read whenever it is
   live (the turned code path is slower for a body that never turns; an identity rotation takes the
   vertical path inside the kernels as before).
10. **An impulse on a pre-baked body** takes its velocity and turn at the instant and zero spin (a
    `Spin` orientation's rate is not read); one on a live body that turns under an inertia is
    refused (its spin is not read back from the track).
11. **`limits::DURATION` is still 1e6** (S29's 1e12 comes with TASK-S29-03); `Live.at` is a `Time`.

## What the coordinator must run on the owner's PC

No gpu-tier test is needed for this task. Pictures: none were made (no GPU). To run:
- `cargo xtask quick` (it cannot run here: `cav-app` does not compile on Linux in this workspace
  (winit has no backend feature), and pyright's numpy stubs fail in this container). Everything
  else in it ran per crate: `clippy --workspace --all-targets --exclude cav-app -D warnings` clean;
  `cav-sim` 226 lib + every integration test, `cav-engine`, `cav`, `cav-render`, `cav-plot` pass.
  `cav-app` has one new function (`Shell::throw_at`) written without a compiler: check it builds.
- `cargo xtask validate --report --against s5-the-world-octree` (or S6's tag): two cases are new,
  `live.ballistic_is_the_parabola` (Relative, tolerance 1.0: worst error ÷ ledger) and
  `live.ledger_bounds_the_error` (same unit); the report's diff should be those two.
- `cavendish` web equivalence (`cargo xtask web`) for L5's wasm half: a live scene's digest in the
  page against native. Not run; the integrators use only `+ − × ÷ √` and the portable trig.
- `cav bench live --bodies 1,100` on the PC for T2 (here 0.64 s and 48.5 s).
- The app: a live body drawn and moved (`spawn sphere at 2 0 3 v 0 0 4` in the console, play), the
  inspector's motion drop-down gives `Live` (its editors come from the schema; `Keyframe`s and the
  law's lists are the first nested lists of this shape in a motion: look at them).

## Pre-existing in this container (the same on `origin/main` at 778d5e2)
`dev::tests::the_s1_scene_files_are_their_builders`, `spec::tests::folders_save_and_cost_nothing_unused`
and `short_scenes_keep_their_bits` (`exact-solids`) fail identically without this task; recorded, not changed.

## Not done
- L5's wasm half and `dev-events` (no events yet: TASK-S6-14).
- The panel's throw gesture (a drag that sets `velocity`): `Shell::throw_at` is the call.
- L6's "a body spawned at a time before its rule could fire": needs events.
- TASK-S29-05's Yoshida composition and the asymmetric top's oracle (L4).

## After the review (PR 356, "NEEDS FIXES"): what was done

- **Resolved laws only (findings 1 to 3).** `Live::validate` and `validate_scene` (`Live::resolved`, with the
  body's mass) refuse a step that does not resolve its law, in words naming the field, the rate and
  a step that would: springs (`√(Σk/m)·h ≤ 0.5`, twice the sum for a spring to another body), damping
  and linear drag (`c/m·h`), quadratic drag, periodic forces and torques (`2πf·h ≤ 0.5`), spin under an
  inertia, keyframes closer than a step. `signal_of` returns `Err` for a NaN gradiometer.
  Tests (`live_review.rs`): an under-resolved spring at ωh = 1.2 (control: the tracks at 1.96 are
  more than 10× over their line), a 256 Hz force at 2⁻⁴ (control: the body is 50 m out, the line
  1e-11), narrow keyframes, a stiffness of 1e9 (control: NaN, `signal_at` refuses it).
- **The four surviving mutations** (finding 4) are guarded and were re-run: interpolation × 0,
  rotation × 0, `rotate_inverse` → `rotate` in the kick, the lower arm of `LiveBound` and the lower
  channel of `live_ledger` dropped. Each now fails a named test.
- **Minor:** past-the-end poses, scene-wide track bytes, the solo memo's size, `appears` exact
  (`BodySpec::exists`), the `mul_add` check over `read.rs`. **Not done:** `Poses` per contribution
  (a shared `Poses` from the engine; correct but slow for 100 sprung bodies), and the panel test
  still calls `live::spawn`, not `Shell::throw_at`.
- **Nits:** the dead `theta`, the L1 wording, the misdescribed control of the parabola test, the
  `Live::fastest` doc.
- **`cav-app` now compiles here and clippy over the whole workspace is clean**, with the Linux
  libraries installed (`apt-get update`, then `pkg-config libx11-dev libxcursor-dev libxrandr-dev
  libxi-dev libxkbcommon-dev libwayland-dev libudev-dev libasound2-dev`) and winit's `x11`/`wayland`
  features turned on for the check only: the workspace builds winit with no backend (egui-wgpu's
  `winit` feature), which is a `compile_error!` on Linux. The local override
  (`winit = { version = "0.30", default-features = false, features = ["x11", "wayland",
  "wayland-dlopen"] }` under `cav-app`'s native dependencies) was not committed.
- `xtask/floors.txt` was not raised: the quick count cannot be measured here (the app's tests need a
  window); 15 new quick tests in `live_review.rs`, 1 in `live/tests.rs`, to raise it on the PC.

## After the second review (PR 356, head 494898a4): what was done on the build PC

- **IMPORTANT 1 (rotational resolved-rate and inertia floor).** `INERTIA_MIN` (`1e-18` kg m²) bounds
  `Law.inertia` away from zero, `Live::validate` checks `(|L₀| / I_min) · h ≤ 0.5` and single-step
  `((|L₀| + T_peak · h) / I_min) · h ≤ 0.5`, and `validate_scene` holds `(|L_max| / I_min) · h ≤ 0.5`
  with `|L_max| = |L₀| + T_peak · span`. Guarded with controls on torqued spin-up, slender free top
  and tiny inertias (`torqued_slender_and_tiny_inertia_rotors_are_refused_with_controls`).
- **IMPORTANT 2 (summed/coupled damping, driven quadratic drag, non-finite channels).** Spring
  damping (`2c` for `Body`, `c` for `Point`) and `Drag::Linear` are summed in `Live::resolved`;
  `Drag::Quadratic` bounds speed from initial velocity, spring energy/pull, applied forces and
  single-step gain; `signal_of` and `bundle::write` check `!is_finite()` across all channels and
  estimates (`summed_damping_and_driven_quadratic_drag_are_refused_before_blow_up`).
- **IMPORTANT 3 (off-grid `Keyframes` kinks).** `TransTrack` and `RotTrack` split any coarse step
  strictly containing keyframe instants (`Group::step_to`, `Rotor::step_to`) and interpolate on the
  smooth sub-segments (`Live::breaks` also lists positive keyframe instants). Guarded on the exact
  `[[0.175, 0.0], [0.575, 1.0]]` repro and nonlinear spring/rotor laws with an unsplit RK4 control
  (`off_grid_keyframe_kinks_are_sub_stepped_and_hold_the_ledger`).
- **IMPORTANT 4 (material-weighed live bodies & zero mass).** `BodySpec::pose`/`velocity`,
  `cav_render::path`, `live::impulse` and `bundle::write` resolve material mass (`mass_from` /
  `Poses`, memoised in `live::SOLO`); `validate_scene` propagates `mass_in(spec)?` and refuses
  `mass ≤ 0` (`material_weighed_live_bodies_use_their_material_mass_everywhere`).
- **MINOR 1 & NIT 1.** Coupled pure-flight partners are counted against `MAX_TRACK_STEPS` and
  `MAX_TRACK_BYTES` (`coupled_pure_flight_partners_are_held_to_step_and_memory_caps`); `live.rs`
  module doc updated to match `track.rs` and `ARCHITECTURE.md`. `cav_engine::log::MAX_MESSAGE_BYTES`
  raised from 128 to 256 KiB as `SceneSpec`'s schema crossed 128 KiB with `Motion::Live` and
  `injections`. `quick` floor raised from 1105 to 1152 (+47 tests).
