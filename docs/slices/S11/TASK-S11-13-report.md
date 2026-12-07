# TASK-S11-13 — the dataset spec and its sources: report

Criteria were written in each test's doc comment before it was
run. All hold in the CPU tiers with their controls **except D7's "2 ulp of |phase|", which is missed as written**
(below) and is restated for the owner, not moved. Tests: `crates/cav-data/tests/{laws,scenes,windows,spec}.rs` and
`crates/cav/tests/dataset_window.rs`.

| Row | Test | Measured |
|---|---|---|
| D1 | `scene_k_does_not_depend_on_the_count` | scenes 0…999 byte-equal for counts 1 000 and 10⁴, reversed, on 1, 2 and 8 threads; one law changed moves that path only; a sequential generator (control) differs |
| D2 | `a_dataset_window_is_cav_run` (`cav`, since the test needs the binary) | 50 windows (20 `pass`, 15 `staggered`, 15 long), 1 500 cells (signal, channel, time offset, time span, valid) equal to `cav run --from --to` bit for bit; the restart-at-0 window (control) draws other jitter |
| D3 | `vary_reaches_every_path` | more than 250 numeric and enum paths of an enriched `everything()` scene varied and applied; an out-of-bounds draw is a ledger entry with path, value and bound; a path that does not exist is refused naming its nearest |
| D4 | `laws_draw_their_distributions` | KS p > 1e-3 at 10⁵ draws; `Choice` within 3σ; `IntUniform` reaches both ends; the off-by-one-bin uniform (control) fails |
| D5 | `long_run_windows_are_the_run_and_split_by_block` | a 30-year static-body scene, 1 000 windows equal to an independent `Shots::window` + `signal_of`; `Block` split with a one-window guard: `leaks` 0, dropped counted; split by window index (control) leaks |
| D6 | `recorded_and_marked_windows` | `mask` false on exactly the unrecorded shots; label filter returns exactly the overlapping windows and its complement the rest; a mask from `taken` alone (control) keeps them |
| D7 | `a_unit_mass_window_scales_…` | **missed as written**; see below |
| D8 | `a_failed_scene_is_a_ledger_entry` | 1 000 scenes, 37 planted failures (8 out of bounds, 8 unsatisfiable laws, 21 through-the-arm reads refused): 963 built, 37 ledger entries with stage, subject and code; a failure raised as an error (control) stops at the first |
| F3 | `targets_are_aligned_at_each_readout` | staggered and mixed-array: `tracks.position@shot` = `Poses` at each tower's own readout bit for bit; nominal-time placement (control) differs on every offset tower |
| F5 | `firings_and_marks_are_event_rows` | rows in a window have their start in `[from, to)`; mark pairs give start and end; a firing counted in both neighbours (control) is caught. Fed by the `EventLog` stand-in (see "Coverage") |
| X1, X2 | `every_bound_is_refused_one_past_its_edge` | each bound accepted at its edge, refused one past it, naming the field |

**D7 — missed as written, restated.** The criterion said the stored 1 kg signal × M equals the window read with
mass M "within 2 ulp of |phase| per shot, over 100 masses". Measured: worst 416.8 ulp of |phase| (11.2 ulp of the
larger interferometer phase). Cause: a gradiometer phase is a difference of two interferometer phases about 50× larger,
so the rounding of the read's own accumulation (about ten ulp of the larger phase) is a large number of ulp of the
difference. The worst absolute error is 1.03e-15 rad, against the read's own `PHASE_TOLERANCE` of 1e-10 rad (10⁻⁵ of it).
The test asserts the written bar *is* missed (so it cannot drift to pass quietly) and asserts the proposed restatement:
absolute error ≤ 1e-3 × `PHASE_TOLERANCE`, with a control (a mass wrong by 1e-12 relative) that exceeds it. The
question is in `plan/PROGRESS.md` for the owner; until it is answered the criterion stands as missed.

*Calls worth a second look.*
- Three REFERENCE rows added (34 fields in all): `events.start_span` and `events.end_span` (I64, Target) and
  `meta.window_span` (I64, Internal), so an event's or a window's time keeps its exact `Time` span (an `f64` second
  loses it at 30 years). `docs/datasets/fields.md` and `_fields.pyi` follow.
- `shots.ledger` is the tower's estimate repeated per taken shot: the read keeps no per-shot ledger.
- A scene is skipped (a `read` ledger entry) when the read errors, is not `settled`, or raises a tower warning the shots
  do not already carry.
- Window starts of a long run lie on a 2⁻¹⁰ s grid so a person can pass one to `cav run --from`.
- A truncated normal (rejection from keyed draws), not a clipped one: no pile-up at the bounds.
- A small `split` module is here because D5 needs it; S11-03 builds shards and manifests on it.
- The `Err` of a failed scene is a ledger `Entry` (about 130 bytes): `clippy::result_large_err` is allowed in `cav-data`
  rather than boxing a rare path.

*Coverage, said plainly.* Not merged when this was built: S29-06 (`Record`, `Mark`, `Engine::firings()`), S11-08
(noise) and S6's populations. So: the event log is `EventLog::new` by the caller, and F5's "= `Engine::firings()`" and
D6's real `Record` are tested against that stand-in and need one test each after S29-06; noise at build is not applied
(`noise.draw` is parsed and checked, and the channel is zero); populations and members are empty or -1. `dev-decades`,
`dev-events` and `room-people` do not exist yet, so D5 uses a built 30-year scene, F5 a hand-written log, and D2's
three families are `pass`, `staggered` and a long run. A `Runs` source needs a bundle of version 6 or later; its
`tracks` are NaN (a recorded run has no truth). `CAV_BLESS=1` was refused by the sandbox, so the two generated
files were edited by hand and `the_field_docs_and_stubs_are_generated` passes. `cargo test -p xtask` fails one test
(`slow_nothing_that_runs_without_a_window_links_one`) here only because `cargo tree -p cav-app --offline` cannot
download `byteorder-lite` in this container; the rest of xtask (44) passes. No speed is claimed.


## What was built
`crates/cav-data` gained `spec` (`DatasetSpec`, sources `Scenes`, `Runs`, `Long`; RON and JSON; every bound),
`law` (six laws, keyed draws), `scene` (`Dataset`, `scene_seed`, the per-scene edit through `cav_sim::paths`),
`source` (windows of scenes, recorded runs and long runs; window starts on a 2⁻¹⁰ s grid), `window` (one window's
columns, the unit-mass reduction), `events` (firings and marks as rows, `EventLog`), `split` (scene-seed, family and
block splits with a guard, and `leaks`) and `ledger` (failed scenes, counted by code). It depends on `cav-core`,
`cav-sim`, `ron`, `serde`, `serde_json` and `sha2`. `docs/datasets/pass-masses.dataset.ron` is a worked spec that
`tests/spec.rs` builds, so it cannot rot.

## For the coordinator
- CPU tiers run here: `cargo test -p cav-data` (all pass), `cargo test -p cav --test dataset_window` (2 pass) and
  `--test mcp` without gpu tests (8 pass), `cargo clippy --workspace --exclude cav-app --all-targets -- -D warnings`
  (clean), `cargo fmt`. `cargo xtask quick` was not run whole here; please run `cargo xtask quick` and `cargo xtask
  oracle` on the owner PC (`cav-app` does not build in this container).
- No gpu test and no picture is needed: no renderer, window or app code changed.
- After S29-06 merges: swap the `EventLog` stand-in for `Engine::firings()` and the real `Record` in F5 and D6.
  After S11-08: apply noise at build. After S6's `room-people`: add it to D2's families.
- Question for the owner: D7's restated bar (`plan/PROGRESS.md`, "S11-13: D7").

## Review of PR 384 and what was done
Tests in `cav-data` now: 12 unit + `laws` 3 + `portable` 2 + `scenes` 8 + `spec` 3 + `windows` 11 = 39, and `cav`'s
`dataset_window` 2. Each mutant below was applied, the named test failed, and it was reverted.

| Finding | Done | Test, and the mutant that fails it |
|---|---|---|
| I1 block shorter than the window leaks | `split.block` under the window length is refused in `check_shape` and `Dataset::new` | `a_block_shorter_than_the_window_is_refused`: dropping the check in `spec.rs` fails it; its control shows kept windows of both sides overlapping by the split alone |
| I2 `scene_seed` not pinned injective | 10⁴ seeds and 10⁴ scene hashes pairwise distinct | `scene_seeds_and_scenes_are_pairwise_distinct`: `k % 997` fails it |
| I3 platform `ln`/`exp` | `cav_data::portable::{ln, exp}` (only `+ − × ÷`), used by `LogUniform` and `Normal`; moving them to `cav-core` is a later idea | `tests/portable.rs`: within 4 ulp of the platform's over 10⁵ points, ten results pinned by bit, a result wrong by 1e-12 fails the checker. Not run on wasm or Windows here |
| M1 D7 asserts its own miss | The miss is printed, not asserted; the restated bar is asserted over 10⁻²–10⁴ kg | `a_unit_mass_window_scales_within_the_reads_own_tolerance` (control: mass wrong by 1e-12 fails) |
| M2 `overlaps` closed | Half-open like `in_window` | `a_mark_on_a_boundary_belongs_to_one_window`: the closed ends fail it |
| M3 hash ignores the drawn mass | Hash of the scene as drawn, before the 1 kg store | `the_scene_hash_sees_the_drawn_mass_under_unit_mass`: hashing after the reset fails it |
| M4 right guard (M1 mutant) | Not a bug: equivalent given a symmetric guard; said in `split.rs`. No test can tell, so none added | — |
| M5 far normal | A truncated normal more than 8 sd from its mean is refused by `Law::check` (so at `Dataset::new`) | `a_bad_law_is_refused`: removing the pre-check fails it; an interval 7 sd out is accepted (control) |
| Nit: counts | above | — |

Draws of `LogUniform` and `Normal` changed by an ulp or so with `portable`; no tolerance, fixture or criterion moved,
and the D8 counts (8, 8, 21; 963 built) held.
