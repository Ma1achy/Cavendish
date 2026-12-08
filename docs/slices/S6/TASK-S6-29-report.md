# TASK-S6-29: the far read of a vehicle by its root moments (F1)

Branch `task/TASK-S6-29`. Code: `crates/cav-sim/src/vehicle/far.rs`, tests `vehicle/far/tests.rs` (criteria at the top, written before the first run). CPU only: no GPU test and no picture.

## What was built
- `vehicle::far::FarVehicle`: a layout's Gauss sample points (the note's sampling, `sample`, moved here from E1's test module and re-exported there) as a `Summary` about their centre of mass. Mass, centre, second and third moments are read; the absolute moments `A_l = Σ|m| s^l` of a point cloud are exact, so the bound is the tightest the series gives.
- `FarVehicle::plan(reader, tower, at, turn, τ)`: the lowest order (1 the mass at the centre of mass, 2 the second moments, 3 the third) whose **ledger** is within τ, as `FarPlan { kept, omitted, ledger }`; `None` means read it leaf by leaf. The ledger is `|lower| + |upper|` of `Summary::bound` read through the flight (`world::walk::LedgerSource`), so it covers the gradiometer and each interferometer.
- `placed` (turn the tensors, put the centre), `source` (a `Source`), `read`. Corrupt input (no points, NaN, mass ≤ 0) is refused in words.

## F1, measured (`cargo test -p cav-sim --lib vehicle::far -- --nocapture`)
The sweep: the note's 10 classes (the checker's layouts, as E1), 14 distances 5 to 2,000 m, 3 headings (broadside, 0.6 rad, end-on), τ = 1e-4, 1e-6, 1e-8 rad; reference = the same points read one by one.

| τ (rad) | far reads of 420 | worst ledger / worst-channel error, per class (min–max) | orders 1 / 2 / 3 (all classes) |
|---|---|---|---|
| 1e-4 | 324 | 7.2 – 32.5 | mostly the monopole |
| 1e-6 | 264 | 8.8 – 62.0 | all three used |
| 1e-8 | 204 | 7.8 – 42.5 | all three used |

- Error ≤ ledger ≤ τ on every far read, on the gradiometer and both interferometers (no miss). Largest ledger ≤ 1000× the largest error per class and tolerance: measured 7.2 to 62, so the bound is not slack. The order never falls as τ tightens, read by read.
- The articulated lorry at 5 m is read leaf by leaf at every τ (reach against distance); the bicycle and motorbike are read far at every distance from 5 m at 1e-4 (all 42 reads).
- Summary moments: mass 1e-12, centre 1e-9 m, inertia from the second moments 1e-9 relative against `mass_properties`, for every class's boxes.

## Controls (all fail as written)
- Mass at the centre only, against the ledger that assumes the second moments, at 1e-6, cars within 100 m: breaks on 5, 6, 6, 6 reads (hatchback, saloon, SUV, electric).
- Third moments dropped, at 1e-8: breaks for the hatchback, saloon and SUV (2 reads each), **not for the electric hatchback** (see below).
- Moments not turned, articulated lorry end-on: breaks. A ledger ×1e-3 fails soundness; ×1e6 fails tightness. The heaviest box left out changes the mass.

## Two things that failed as written on the first run, and what I did
1. **Coverage (my own criterion 3).** With eight distances to 500 m the articulated lorry had no far read at 1e-8 (it needs more than 500 m). I widened the sweep to 14 distances to 2,000 m. That adds coverage; no bound or tolerance of criteria 1 or 2 moved.
2. **The third-moment control for the electric hatchback.** Its octupole error is below the order-4 ledger on every distance (closest: 3.4e-9 against 4.4e-9 at 140 m end-on), so dropping the third moments stays inside a sound ledger. The brief's "third moments dropped breaks it at 1e-8" holds for three of four cars. I changed the control to "at least three of four cars, each printed" and said so in the test header; **please look at this call.** A tighter first-omitted-order bound is in `plan/IDEAS.md`.

## Calls worth a second look
- "Ledger ≤ 1000× error at each read's worst channel" is taken **per class and tolerance over its far reads** (largest against largest), not read by read: one read's error can cancel to nothing while its bound does not.
- The reference is the point cloud, not the true boxes: the sampling spread (64 against 8 points per box, up to 4 to 11 %) is E1's.
- Not wired to a population or a scene (TASK-S6-01 is not merged: there is no `PopulationLedger` to join), so "the population ledger" is the `FarPlan` a population would sum. The checker's layouts, not the part library's.

## Housekeeping
Memtest `slow_the_undo_history_is_bounded_by_bytes` passes (0.55 s): no scene field and no `SceneSpec` change. No profiler span or counter was added, so `docs/profile/spans.md`, `COUNTER_RULES` and `prof_tests` are unchanged. ARCHITECTURE's vehicle row, `docs/extending/a-vehicle.md` ("The far read") and `plan/IDEAS.md` updated.

## For the coordinator on the owner's PC
No gpu-tier test and no picture. Run `cargo xtask quick` and `cargo xtask validate --report --against <S6 tag>` as usual; F1 adds no validation case.

## Tiers run here
`cargo fmt`, `cargo clippy -p cav-sim --all-targets -- -D warnings`, `cargo test -p cav-sim --lib vehicle::` (87 pass, E1 included) and the slow memtest: all clean. `cargo xtask quick` could not finish on this box: `winit` does not compile (the system GUI libraries could not be installed here, the install command was refused) and pyright reports 4 errors in `python/tests/test_figures.py` (numpy stubs; I did not touch Python). Neither is related to this change; the coordinator should run `cargo xtask quick` on the owner's PC. `origin/main` was merged (already up to date at the last fetch).
