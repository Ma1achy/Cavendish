# TASK-S6-11: each tower its own schedule: report

Branch `task/TASK-S6-11`, built on `origin/main` after TASK-S6-12 (time) and TASK-S29-03 (`TowerClock`, windows).
Rows S1, S2, S3 of `docs/slices/S29.md`.

## What is built
- **`ScheduleSpec`** gains `start` (s, default 0), `end` (s, absent = the timeline's), `count` (the most shots *launched*; gaps,
  the windows and loss still leave some untaken; 0 = none) and `windows` (more daily windows in the union with `window`, 16 in
  all). None of the four is written to a scene file when it has its default, so every existing file keeps its bytes.
- **`ScheduleOverride`** (`TowerSpec::schedule`, not written when absent): every part of the array's schedule per tower
  (jitter, alternate, gaps, window, windows, loss, seed, start, end, count); a field left out is the array's, `null` is none
  (`Option<Option<T>>`, JSON `null` and RON `Some(None)` both read), `windows: []` is none. The cycle stays in
  `InstrumentOverride`. `ArraySpec::schedule_of(n)`, `schedules()`; `ScheduleOverride::applied_to`, `between`.
- **Validation per tower** under `array.towers[n].schedule.*` (ranges, windows ≤ 16, `end` after `start`, the shortest cycle
  against 2T for the tower's instrument).
- **`TowerClock`** applies `start` (added in ticks before the one rounding), `end` (the clock's stop is `min(end, duration)`)
  and `count` (the count is `min(count, shots before the stop)`); windows are a union. `start = 0` leaves every bit as it was.
- **`read::build`** keeps one clock per (cycle bits, resolved schedule); `most_launches_of`; the walk bound uses the tower's own span and count.
- **`schedule::predict_tower` / `predict_towers`**: each tower's lines at its own cycle (gaps and every window named).
- **Bundle**: the nominal clock comes from a tower only if it has the array's cycle, 2T *and* schedule. The ragged
  `(T_max, D)` files were already per tower (S29-03); this task's test exercises the masked branch S29-03 left to it.
- **Lanes**: `cav-app`'s timeline draws `Shots` tower by tower already, so each lane shows its tower's own shots without a change.
- Docs: `docs/ARCHITECTURE.md` (the read and the schedule rows), `docs/extending/a-source.md`.

## Criteria (written in `crates/cav-sim/tests/tower_schedules.rs` before measuring) and results
| Row | Test | Result |
|---|---|---|
| S1 | `a_tower_s_own_schedule_equal_to_the_array_s_changes_nothing` | plain, grid-jittered and walk-jittered array schedules each with gaps, two windows, loss, start, end, count: every field set to the array's on every tower gives the same shots, channels and every `.npy` byte. Control: tower 2's seed + 1 moves tower 2 only. **Passes.** |
| S2 | `towers_take_exactly_their_own_shots` | cycles 1.46/2/2/3/5, counts 100/1000/none/7/0, starts and an end: counts 100, 1000, 501, 7, 0 and every launch as worked by hand. Control: without its count tower 3 has 967 shots. **Passes.** |
| S2 | `every_part_of_a_schedule_is_a_tower_s_own` | each of ten fields set on tower 2 of a scene whose array has them all: only tower 2 changes; an empty override changes nothing. **Passes.** |
| S3 | `bundles_carry_each_tower_s_own_shots` | `mask`, `detector_time`, `time_span`, `time_offset` `(1000, 5)`: each column holds its shots (spans and offsets rebuild each `Time`), the padding is mask 0, span 0, NaN. Control: without its schedule tower 3 has 1,000 shots. **Passes.** |
| S3 | `a_tower_s_prediction_names_its_own_lines` | the tower with gaps and a window names them; the array's does not; it keeps fewer shots. **Passes.** |
| files | `schedules_are_files_and_refusals_in_words` | RON round trip (null ≠ left out), no override written for a plain scene, refusals name `array.towers[n].schedule.*`. **Passes.** |

`cargo test -p cav-sim --lib`: 251 passed, 2 failed — `dev::tests::the_s1_scene_files_are_their_builders` and
`spec::tests::folders_save_and_cost_nothing_unused`, both pre-existing on `origin/main` here (Linux).
`cargo fmt` and `cargo clippy --workspace --exclude cav-app --all-targets -D warnings` are clean.

## Calls worth a second look
- `window` stays `Option<WindowSpec>` and `windows` holds the rest, rather than one field taking one or a list: every scene
  file and edit path (`set array.schedule.window.length`) is unchanged.
- `count` counts shots launched, not shots taken.
- A tower's override can only go back to the array's whole (`schedule: null`), not field by field.
- `end` is capped by the timeline's end.

## For the owner's PC
- No GPU here. gpu tier: `cargo xtask gpu` (nothing of the renderer changed); `gpu_lanes_draw_each_tower_s_clock` (S3, `cav-app`) is **not written** (needs an adapter for its golden image): the lanes of a scene whose towers have different cycles, counts and starts (build one like `five_towers()` in `tower_schedules.rs`) should be looked at, each bar at its own tower's launch.
- `cargo xtask oracle`, `validate --report --against <S6's tag>` and `web` not run here. `cav-app` was not built here (see below).

## Other crates (this box, CPU)
`cav-engine` all pass; `cav-plot` lib/bounded/committed pass. `cav` and `cav-plot` fail only in gpu-tier tests (no adapter) and
`prof_tests::pr_p5_work_counters_are_thread_and_load_independent_and_match_ledger` (the profiler's counter set has `bake.shots` and
`engine.commands` where the test's other run does not: profiler work, no counter was touched here; not investigated).
`cav-app` was not built on Linux (winit); its timeline needs no change.

## Review fixes (PR 376)
| Finding | Done | Test and mutant |
|---|---|---|
| IMPORTANT 1 walk + small count on a long timeline refused or scanned whole | `TowerClock::counted` stops its walk scan at `count` | `a_walk_with_a_count_is_not_summed_past_it`; mutant: cap removed, fails (25 s scan then refusal) |
| IMPORTANT 2 engine and plots used the array's schedule | periodogram Nyquist and `even`, spectral window default end, `cav-plot` periodogram use `schedule_of`; `prediction_key` hashes towers' schedules; `Query::Cadence` stays the array's (stated) | `a_tower_s_spectrum_and_prediction_follow_its_own_schedule` (`cav-engine`); mutants: `array.schedule` back, key without schedules: both fail |
| MINOR 1 bundle guard untested | test added | `the_nominal_clock_is_the_array_s_not_a_tower_s`; mutant: guard deleted, fails |
| MINOR 2 `end` doc | reworded: a place on the clock, grid jitter may pass it | doc only |
| MINOR 3 §7 overclaim | §7 says the gpu lanes test is not written and `cav-app` unbuilt | doc |
| MINOR 4 S1 near vacuous for clocks | clocks keyed by the schedule's JSON bits; `-0.0` start is a distinct clock giving the same bits | `a_distinct_clock_of_an_equal_schedule_gives_the_same_bits` (control: 1e-3 start moves shots). The test cannot count clocks, so it holds the equality, not the key |
| MINOR 5 `between` bits vs `==` | key by bits; comment in `between` | — |
| Nits | title "Shot limit"; `SHOTS_MOST` comment | — |
