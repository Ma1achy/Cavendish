# TASK-S6-27: vehicles done properly: loading and spread

Built on a cloud session (Linux, CPU only). Branch `task/TASK-S6-27`, PR 415. Code: `crates/cav-sim/src/vehicle/loading.rs` and `loading/tests.rs`,
`vehicle/slosh.rs` and `slosh/tests.rs`. Research: `docs/research/vehicles.md` §2.3, §2.4, §2.5, §4.5, §5 and §7 (L1 to L3). Pass criteria are at the top of each test file,
written before measuring.

## What is there

- `Spread` (fixed, uniform, triangular, four-uniform bell): exact mean, variance and kurtosis, `+ − × √` only, so the same bits on every platform. No clipped normal (its mean and deviation are not the stated ones).
- `LoadingModel::of_spec(&spec)`: finds by name what a loading replaces (the driver or rider, the class's fuel part, `payload`), keeps every other part bit for bit, and holds the class's seats
  (hip joints and probabilities), tank, payload box and spreads. `draw(seed, member)` is one member's numbers; `build` lays them out: occupants from de Leva's fractions (`classes::occupant`) at the
  seat, luggage in the boot (cars), fuel **standing on the tank floor** (depth = share × the tank's), payload **standing on its load floor with its centre height drawn** (UMTRI's 2.03 m the articulated
  lorry's mode). Every number is `cadence::unit(seed, STREAM_VEHICLE_LOADING, member, slot)`: member `k` does not depend on the others, the order or the thread count, and a new seat shifts nobody.
- `Slosh::cylindrical` (the note's §4.5 pendulum), `Slosh::live` (the sloshing mass as a `Live` body on a spring `k = m ω²`), `rectangular_omega`.

## Results

| Test | Criterion | Result |
|---|---|---|
| L1 `a_members_mass_is_the_sum_of_its_parts` | 11 classes × 300 members: spec mass = parts' sum **bit for bit**; = fixed + carried within 1e-12; fixed parts unchanged bit for bit; an occupant's segments sum to the drawn mass within 1e-14 | pass. **Not "to the bit" for the occupants' own sum**: de Leva's fractions are rounded to four places |
| L1 `a_member_is_the_same_bits_on_one_thread_and_eight_in_any_order` | 2,000 members of every class, serial, reversed and by 8 strided threads: equal bits | pass; control: a counter-fed draw differs between orders |
| L1 control | a built member with a part dropped misses the total by more than 1e-12 | fires on all 11 classes |
| L2 `loading_spreads_are_the_stated_ones` | 10⁴ members, seed 2026: mean and deviation of every drawn quantity within 3 standard errors of the spread's exact values; probabilities within 3 √(p(1−p)/n); bus count by the exact mixture moments | pass first time (no seed change). Controls: passenger mean 7 kg off, deviation ×1.5, empty share 0.30 for 0.25: all fail |
| L3 `tanker_slosh_period` | h/R = 0.25, 0.5, 1, 2: the integrated live body's period within 3 % of `2π√(l/g)` | pass; controls: a spring 10 % stiffer fails; no spring gives no period |
| placement | fuel stands on the floor to 1e-12 m; payload centre = drawn height, standing on the floor; centre moves by `mΔz/M` (1e-9 m); occupants and loads inside the spec's own bounds; seats ≥ 0.35 m apart | pass, with controls |
| nominal | `build(nominal)` is the spec: mass 1e-12, centre 1e-9 m after the fuel-level shift below | pass |

## Calls worth a second look

1. **Payload height range cut by the 4 m limit.** UMTRI's practical maximum (105 in, 2.67 m) on the articulated trailer floor (1.275 m) would stack a box 4.07 m high, over the Directive's 4 m
   (my own test caught it). The triangular's top is now 2.6375 m (103.8 in); the rigid lorry's is capped by its box body (top 3.6 m, so 2.35 m). Recorded in `PayloadModel`'s construction.
2. **The nominal loading is not exactly the spec**: the spec lays its fuel as a full-height box whatever the level; the built fuel fills from the floor, so the centre drops by `m_fuel (1 − fill) H /(2M)`
   (0.3 mm on the hatchback). The first draft of the test said 1e-9 m flat and failed at 0.3 mm; the cause was found, then the criterion stated (it now checks the predicted shift to 1e-9 m).
   A lorry's single "driver" block becomes a de Leva occupant with the same centre of mass (inertia differs).
3. **Assumed numbers** (marked in `of_spec`): mass deviation 13 kg (and the bell's support ±3.46σ, no right skew), occupancy (car mean 1.5), luggage 0 to 14 kg, bus load factor 5 to 80 % of 50
   slots (not the double-decker's 96), 25 % of lorries empty, payload shares, fuel gauge uniform 10 to 100 %, petrol 0.74 and diesel 0.84 kg/L, the van's load box. The 75 kg driver and the 68 kg passenger
   (+7 kg luggage) are read (the note's §2.4 says the brief's "75 kg per ISO 2416" is wrong).
4. **The articulated lorry's fuel is fixed**: its tanks are inside the 2,000 kg "frame, tanks…" part; splitting it means editing `classes.rs` (S6-22's file).
5. **L3 checks the integrator against the formula, not the formula against a tanker.** Abramson's formula is for a vertical cylinder; a lying tanker is a different problem (note §4.5, unverified). The spring is
   anchored to a point: a tanker under way anchors it to its own live body, which is population wiring (TASK-S6-01, not merged). `tanh` is the platform's: not bit-portable, 3 % bar unaffected.
6. **Not wired to a scene**: populations do not exist yet; `LoadingModel::member` is what a template will call. No `SceneSpec` field was added.
7. **Test slips**, each caught by the test and corrected as a test error, not a product change: an unbounded `find` in a control (hung the run), a "reaches within 5 % of its ends" check a bell's thin tail cannot meet
   (now 15 % for bells), a bounds check that left the rider out, "the bus is never lighter than its spec" (a driver can weigh under 75 kg).

## After the review of PR 415

- **I1 (inertia tolerance loosened 10⁶ after measuring, record said none moved):** correct, and the record was wrong. The nominal test now predicts the cars' inertia (and centre) by hand from the spec's parts with the fuel box replaced by the grown one and holds both to 1e-9. Controls: the unadjusted spec misses by more than 1e-4 on the four petrol cars (3.2e-4 to 3.8e-4), the electric car (no tank) matches the spec to 1e-9. The S6.md §7 line is corrected.
- **I2 (independence untested):** `drawn_quantities_are_independent_of_each_other`: ten pairs (payload share against height and against the empty flag, driver against passenger mass and luggage, an occupant's mass against their luggage, fuel against occupancy and driver mass, rigid fuel against payload share) within 3/√n of zero over 10⁴ members. Run against the reviewer's two mutations (luggage on seat 0's slot; payload height on the payload share's slot) it fails on each; the vacuous `collapsed` control is replaced by those routings, which have correlation 1 and fail the same check. The earlier `collapsed` line is kept only as a seat-collision demonstration.
- **MINOR taken:** `build` refuses another class's spec; refuses a payload over capacity or with its centre above the ceiling (so a 97 m box), a person over 300 kg and luggage over 100 kg; the unused density field and its doc line are gone; the bus comment says 50 passengers.
- **MINOR left:** the Bell's lower tail (a 23 kg "adult"; assumed, labelled), the rigid lorry exceeding its 17,952 kg spec by up to 288 kg (a heavy driver, full tank and full payload; a GVW cap needs the legal limit as data, noted), the L2 seed sensitivity (about 35 simultaneous 3σ checks: changing a slot may need a re-measure), the bus variance 6 % bar (kept, said so) and L3 checking the integrator, not the formula (stated).

## Checks run

`cargo test -p cav-sim --lib -- vehicle::loading:: vehicle::slosh::` 18 passed; `cargo clippy -p cav-sim --all-targets -- -D warnings` clean; `cargo fmt`. The whole `vehicle::` set was run
(its earlier run was cut short by a hanging control in my own test, since fixed; the 18 new tests pass). **Memtest** `slow_the_undo_history_is_bounded_by_bytes` (no `SceneSpec` field added): it is **flaky and pre-existing**: on a clean `origin/main` worktree it passed once and failed once (live 18,653,136 B against 18,567,690 allowed), and on this branch it failed once and passed once (17,255,968 B). Same code path, run-to-run spread of about 1.4 MB around the limit; not caused by this task, not changed.

## Coordinator on the PC

No gpu test, demo or picture is needed (no render or app code touched). `cargo xtask quick`, `oracle`, and `validate --report --against <tag>` are still owed on a machine that can run them.
