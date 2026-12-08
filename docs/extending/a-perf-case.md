# A case of the perf tier

**Example to read:** `CASES` and `judge()` in `xtask/src/perf.rs`, and `docs/perf/baseline.json`.

`cargo xtask perf` is the profiler's regression guard (`docs/research/profiler.md` §9). It is run
by whoever finishes a slice, like `validate`; it is not in `quick`. What it may fail on:

- a **work counter** (`work.*` of a script that makes it deterministic, `docs/profile/spans.md`)
  that differs from the baseline's, on any machine;
- a **leak** (the eight-cycle test `pr_m2a_eight_cycle_leak_detector_clean_planted_and_sub_threshold_controls`),
  on any machine;
- a **time** more than the baseline's `time_budget` (25 % unless the case says) over, only on the
  machine marked as the performance machine: `CAV_PERF_STRICT=1`, or a `perf-machine.ron` at the
  root holding `(host: "<this machine's name>")`. Elsewhere, the build PC included, it is a
  warning, and the run's times go to `docs/perf/history.jsonl` and `docs/perf/trend.svg` all the
  same. A run on a busy host (load or the speed canary) marks its times *unresolved* in both modes.

## Adding a case

1. Add a `Case` to `CASES` in `xtask/src/perf.rs`: an `id` (stable, it is the key in the baseline
   and the history), whether it needs a graphics adapter, and the `cav profile run` arguments.
   Use only a script whose `work.*` counters repeat (a drained flythrough, a read, a bake); a
   counter that depends on timing is `state.*` and is not judged.
2. Record its baseline on a machine that can run it: `cargo xtask perf --update --case <id>`.
   Say in the change why a baseline moved; the tool writes a digest of the counters and times, and
   `the_committed_baseline_has_not_been_edited_by_hand` fails a baseline changed any other way.
3. A counter that may legitimately wobble gets a `tolerance` (a fraction) in its case in
   `docs/perf/baseline.json`; the default is exact.
4. Show it goes red: `cargo xtask perf --plant counter` (one more of the largest counter) must
   fail on any machine, and `--plant time` (every time +50 %) must only warn unless strict.

## Tests that hold it

`xtask/src/perf/tests.rs`: `a_run_that_changed_nothing_passes_in_both_modes`,
`a_planted_counter_change_fails_in_both_modes`,
`a_planted_slowdown_is_warned_off_the_performance_machine_and_fails_on_it`,
`a_baseline_edited_by_hand_fails`, `the_history_line_is_valid_json_with_the_schema_the_host_and_the_git_hash`.
