# TASK-S25-37: `cav profile run`

`cav profile run` plays the flythrough (with and without `--drain`), read, bake and exec scripts
under the `cav-prof` facade and writes a Perfetto trace (capped at 100 MiB), `summary.json`
(`cav-profile/1`, with `docs/profile/schema-1.json`), a 40-line `summary.txt`, a hot-spot report
with a significance-ruled slow-frame differential, a host load sampler with a canary, exit codes
(0 ran, 1 error, 2 enforced budget exceeded) and a one-line verdict. Recipe:
`docs/extending/profiling.md`. Entry: `docs/slices/S25.md` §7.51.

## Pass criteria and results (written before measuring)

| Criterion | Result |
|---|---|
| PR-P8: frame span mean vs the bench's frame clock, within 1 % | +0.005 % in a synthetic spun-span loop against an independent clock (the real bench comparison is the GPU test, for the coordinator) |
| PR-P8: union of the read towers' wall vs `cav bench tower` read, within 2 % | -0.00 %; whole read (`read.world`) vs `cav bench read`: -0.02 % |
| PR-P8: summed tower work vs process CPU on one thread, within 5 % (or 20 ms: looser below a 0.4 s read) | +0.47 % to +0.81 % |
| PR-P9: summary validates against the schema; text at most 40 lines; every number in the text is in the JSON | pass, with controls (altered value, planted number) |
| PR-P10: each hot-spot rule fires on its planted case and not on its control | pass |
| PR-P11: per-thread nesting valid; cap keeps earliest spans, counts `trace.dropped` | pass, with control |
| Exit codes 0, 1, 2 at the binary | pass (`crates/cav/tests/profile.rs`) |

CPU tiers: `cargo nextest run -p cav -p cav-prof` (without `gpu_`/`slow_`) 87 passed;
`cargo test -p cav --test profile` 4 passed; `cargo clippy -p cav -p cav-prof --all-targets -- -D warnings` clean;
`cargo test -p xtask recipes` passes; `scripts/style_check.py` clean.

## Review of PR 381

Every finding was fixed with a test whose control fails on the stated mutant; the full list, and
the two statements about the 20 ms escape and the `read.world` comparison, are in
`docs/slices/S25.md` §7.51. The PR comment lists each finding and what was done.

## Calls worth a second look

See §7.51: rayon CPU outside spans (so the 5 % CPU check is one-thread), retry under starvation,
the `busy_threads` serial rule, the `bound` heuristic, the 1 % enforced-budget rule, the untested
Windows `typeperf` sampler, and the 10 ms CPU tick.

## Pre-existing failures (left alone)

- winit "platform not supported" on Linux for `cargo clippy --workspace` and so `cargo xtask quick`
  (clippy step); run per crate instead.
- pyright errors in `python/tests/test_figures.py` (`cargo xtask quick`).
- `cav-sim`: `the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`,
  `short_scenes_keep_their_bits` (Linux sin/cos).
- `gpu_pr_*` in `crates/cav/src/prof_tests.rs` need a GPU.

## For the coordinator (owner's PC, GPU)

- `cargo test -p cav --test gpu_profile`: 
  `gpu_pr_p8_the_frame_span_mean_is_the_csv_ms_mean_within_one_percent` and
  `gpu_the_drained_flythrough_s_work_counters_repeat_and_the_async_one_s_draws_are_state`.
- Pictures (optional): `cav profile run town --script flythrough --drain` and its `trace.json`
  opened in Perfetto; on Windows, check the `typeperf` load line of `summary.txt`.
- Not run here by instruction: the gpu, demo and validate tiers.
