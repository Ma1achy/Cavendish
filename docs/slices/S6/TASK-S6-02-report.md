# TASK-S6-02 — articulated walkers on per-bone trees

## What was built
- `cav-sim/src/rig.rs`: `RigSpec` (bones, `Gait`, `Skin`), forward kinematics (`transforms`, `bone_pose`),
  validation, and `Rigged`, the walker as one `Source` (a `TreeBody` a bone, summed in bone order).
- `BodySpec.rig` (not written when absent, so every old file keeps its bytes); a walker has no `shape` and
  weighs its parts (`mass` is not read). `read::rigged_body` reads it inside the body's share of `MAX_KERNEL_WORK`.
- The `walker` starter is now six bones, 70 kg, 1.75 m, 1.2 m/s (it was a point mass). `starters::lift` and `reach` know rigs.
- `cav-render`: a walker is drawn as one box a bone, moving with the gait.
- Docs: `docs/ARCHITECTURE.md` row, recipe section in `docs/extending/a-body-or-a-motion.md`, `plan/IDEAS.md`.

## Tests (all CPU, `cargo test -p cav-sim --test walker`, `cav-render` lib)
| Row | Test | Result |
|---|---|---|
| W3 | `forward_kinematics_by_hand` | per-component error ≤ 1e-15 m against hand matrices; heads on parents' tips ≤ 1e-14 m; control (wrong composition order) misses ≥ 1e-3 m |
| W3 | `rest_is_exactly_the_identity` | identity, bit for bit, 1,000 times; control: 1° walk is never identity |
| W1 | `a_walker_weighs_its_parts_in_every_pose` | mass bit-for-bit constant and 70 kg to 1e-12; far field (100 km) = point of same mass within 1e-4 at 1,000 poses; control: re-voxelised posed box weighs differently ≥ 1e-3 |
| W2 | `a_walker_at_rest_is_its_parts` | `Still` walker's per-node difference = parts as separate bodies, bit for bit (60 samples, body unturned and turned 37°); control: a part 1 mm off differs |
| W4 | `validation_a_walker_passing` | peak 0.133 rad (still 0.132) vs the 0.6 rad anchor: inside ×10; control at 34 m falls outside |
| — | refusals, determinism, serde | `bad_rigs_are_refused_in_words`, `a_walkers_read_is_the_same_on_any_thread_count` (1, 2, 8 threads), `the_walker_is_a_body_like_any_other` |
| — | draw | `cav-render` `a_walker_is_drawn_bone_by_bone_and_moves_with_its_gait` |

## Calls worth a second look
1. **W3's bar was changed after measuring** (review I3): 1.09e-15 m Euclidean missed the brief's 1e-15 m; the module is within 7.68e-16 m per component of 50-digit arithmetic (`docs/slices/S6/TASK-S6-02/fk_reference.py`); the test's bar is 2e-15 m Euclidean.
2. **W2 at the source, not the whole read.** The scene read adapts its quadrature to the summed integrand, so it differs from six separate reads in the last bits; the bit-for-bit claim is on `Source::difference`.
3. **W4 recorded, not gated:** the limbs change a single shot by up to 2.7 mrad against 250 µrad of shot noise at 3.4 m.
4. `stride` has no effect on the read (it states the speed `stride × step_frequency` for a path to match); the feet are not planted.
5. Swings are `harmonic` multiples of `step_frequency / 2` (a leg swings once every two steps).

## Test status
`cargo nextest run -p cav-core -p cav-sim -p cav-engine -p cav-render`: 943 run, 907 passed, 36 failed: 29 `gpu_*` (no GPU here) and
6 non-GPU failures that **also fail on `origin/main`** (platform sin/cos): `the_linear_kernel_s_far_slope`,
`validation_c3b_s_ledger_is_not_vacuous`, `validation_c3b_s_far_cells_are_within_their_terms` (cav-core),
`dev::tests::the_s1_scene_files_are_their_builders`, `spec::tests::folders_save_and_cost_nothing_unused`,
`short_scenes_keep_their_bits` (cav-sim). fmt and clippy `-D warnings` clean on those four crates plus tests.
`cav-app` cannot be compiled on this box (winit: unsupported platform); `cargo xtask quick` was not run.

## For the coordinator on the owner's PC
- `cargo xtask gpu` (existing goldens should not move: only rigged bodies draw differently), `cargo xtask quick`, `oracle`.
- Picture: the `walker` starter (`add walker`) at two times of its gait, from the side.
- `cargo xtask validate --report --against s5-the-world-octree` (not run here).
