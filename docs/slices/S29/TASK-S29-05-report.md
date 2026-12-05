# TASK-S29-05: the asymmetric free top through live motion

Branch `task/TASK-S29-05`, built on TASK-S6-13 (live motion). Row L4 of `docs/slices/S29.md` §3.
Record entry: `docs/slices/S29.md` §7.2.

## What was built

| Part | Where |
|---|---|
| `Rotor::step` is the fourth-order Yoshida composition `S(w₁h) S(w₀h) S(w₁h)` of the Strang–Cayley step; `w₁ = 1/(2−2^{1/3})`, `w₀ = −2^{1/3} w₁` as `f64` constants (`2·w₁ + w₀ = 1` exactly); torques as half kicks at the stage times, the two that meet between stages merged into one kick of `½(w₁+w₀)h`; `+ − × ÷ √` only | `crates/cav-sim/src/live/integrate.rs` |
| `Rotor::step_second_order`: the plain Strang step, kept public as the oracle's control | same |
| The oracle `oracle.asymmetric_free_top` | `oracle/tests/free_top.rs` |
| Its fixtures: B10's exact form (`ExactRotor`, read from its file, not copied) at 81 times for three cases | `scripts/free_top_fixture.py`, `oracle/fixtures/free_top/{b2,delta_1e-4,delta_1e-6}.npy` |
| Unit tests: order of the free top (×16), order with a time-varying torque (×16; control ×4) | `crates/cav-sim/src/live/tests.rs` |
| `docs/ARCHITECTURE.md` (the live-motion row), `docs/extending/a-body-or-a-motion.md` (a torque paragraph), `plan/IDEAS.md`, `docs/slices/S29.md` §7.2 | |

## Criteria (written before measuring) and measurements

All in `oracle/tests/free_top.rs`'s header, written before the first run, except the two marked "added".

| Criterion | Measured | |
|---|---|---|
| B2's case (I = 1, 2, 3, m = 0.998), 20 s, step 2⁻⁸: attitude within 1e-9 rad of the exact form at every quarter second | **1.78e-11** | met |
| \|L\| within 1e-13, E within 1e-10 relative, every step (B2's case) | **6.2e-14**, **2.4e-12** | met |
| Error falls 16× ± 25 % per halving from 2⁻⁶ | 4.54e-9, 2.84e-10, 1.78e-11 → ×16.0, ×15.9; fitted order inside 4 ± 0.35 | met |
| Control: plain Strang–Cayley at 2⁻⁸ misses 1e-9 rad | **5.76e-6** (B9: 6.6e-6 at 1/240) | fails the bound, as it must |
| *Added*, δ = 1e-4 and 1e-6 from the separatrix: the same, |L| to 1e-12 | attitude 2.5e-11 and 6.4e-11; \|L\| 9.5e-14 and 3.1e-13; control 5.5e-6 and 8.3e-6; ratios 14.5 to 16.0 | met |
| Unit: free top ×16 ± 25 % per halving 2⁻³ → 2⁻⁶ | within 12 to 20 | met |
| Unit: periodic world torque, ×16 ± 25 %; control: Strang ×4 ± 25 % | both inside | met |

Calls worth a second look:

1. **The two separatrix cases were added after the criteria were written.** At δ = 1e-6 \|L\| drifted 3.1e-13,
   so for the two added cases \|L\| is held to 1e-12 (B2's case keeps 1e-13: rounding of 7.7e4 Cayley rotations,
   about 4e-18 each). Their order is checked only while the error is above the exact form's own floor (1e-11 rad,
   1e-10 at δ = 1e-6, where B10 measured 4.7e-11 against a converged splitting); the 2⁻⁸ → 2⁻⁹ halving of
   B2's case (1.78e-11 → 2.49e-12) is below the 1e-11 floor and is not counted (printed in the test's output).
2. **`the_rotor_holds_angular_momentum_and_energy` was changed:** its 10⁵ steps became 2·10⁴ (|L| 1e-13), and its
   energy bound 1e-6 became 1e-9. The composition makes 15 rotations a step against 5; the drift per rotation
   is the same (3.7e-13 at 10⁵ steps was measured).
3. **(Superseded by the review below.) An existing test failed and I did not touch it:**
   `live_review::torqued_slender_and_tiny_inertia_rotors_are_refused_with_controls` (line 622) asserts the
   unvalidated step 0.25 exceeds its rotation ledger by more than 1.5× (the failure message says "> 1.0");
   with the fourth-order rotor it is 1.36×. The ledger is still optimistic there (> 1), so the refusal is still
   justified, but moving 1.5 is a tolerance change; the owner decides (`> 1.0` is what the message states).
4. **The ledger's rotation part** is still step doubling's difference × 2 (second-order margin): a bound, not
   tightened (`plan/IDEAS.md`).
5. **No speed claim is made.** The rotor costs three times the rotations a step; it was not profiled with
   `cav-prof`.

## Tiers run here (CPU only)

- `cargo test --manifest-path oracle/Cargo.toml --test free_top`: passes.
- `cargo test -p cav-sim --lib live`: 12 pass. `--test live_motion`: 13 pass. `--test live_review`: 19 pass, 1
  fails (item 3 above).
- `cargo test -p cav-sim --lib -- --skip slow_`: 229 pass, 2 fail (the pre-existing pair below); `--test live_motion`, `motion_trees`, `motion_geometry`, `long_runs`, `time_without_limit`: all pass. The `slow_` tests and `cargo xtask quick` were not run here (time). `cargo clippy -p cav-sim --all-targets -- -D warnings` and the oracle's clippy are clean; `scripts/style_check.py` keeps the style.
- Pre-existing on `origin/main`, not this task's: `dev::tests::the_s1_scene_files_are_their_builders`,
  `spec::tests::folders_save_and_cost_nothing_unused`.

## For the coordinator on the owner's PC

No GPU test or picture is touched. Run `cargo xtask oracle` (the new case is `oracle.asymmetric_free_top`) and
`cargo xtask validate --report` for the report; this branch did not run them.

## After the review of PR 375 (NEEDS FIXES)

| Finding | What was done |
|---|---|
| 1 (important): `live_review` red | Torqued spin-up control kept at 1.5×, its case made 0.125 s a step (it was 1.36× at 0.25). The slender free top's "> 2× over the line" is not demonstrable any more (worst 0.63× at any step), so its criterion was **changed** to: unresolved step > 0.1 rad off (1.6 rad), resolved step < 0.1 (contrast), ledger still bounds it. Said plainly in S29 §7.2. All 20 pass. |
| 2 (important): stages straddle knots | A keyframed torque is advanced by the plain Strang step (second order, every kick inside its step); constant and periodic keep the composition. Test `a_kinked_torque_is_never_worse_than_second_order` (ratios ×3 to ×5.5, and the ledger bounds the error); mutant `smooth = true` fails it at ×2.62. A forced-composition control through my own knot emulation did not bite (ratios 3.1, 4.8, 3.8), so the mutant is the control. |
| minor: order check understated | Section 7.2 corrected (one halving checked at δ = 1e-6). |
| minor: torqued case without reference | `a_constant_world_torque_changes_the_world_momentum_by_exactly_torque_times_time`; mutant `rotate` for `rotate_inverse`: 0.16 off. |
| minor: lost control line | Comment in `the_rotor_is_fourth_order` says where the control lives. |
| nits | `step` doc fixed; `step_second_order` `#[doc(hidden)]`; `oracle/Cargo.lock` intended (the oracle depends on `cav-sim`); the long lines named are in lines I did not write too and were left. |
