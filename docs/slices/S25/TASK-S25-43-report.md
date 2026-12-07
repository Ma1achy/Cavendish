# TASK-S25-43: the `perf` tier (`cargo xtask perf`)

Design: `docs/research/profiler.md` §9. Notes: `docs/slices/S25.md` §7.50. Recipe: `docs/extending/a-perf-case.md`.

## What it does
- Cases: `flythrough-drain` (needs an adapter), `tower-1e-2`, `bake-world-box`, `leak-cycle` (the `PR-M2a` test).
- **Fails on any machine:** a `work.*` counter that differs from `docs/perf/baseline.json` (exact unless a tolerance is named), appears or vanishes; a case with no baseline; the leak test failing; a baseline edited by hand (digest).
- **Times** (frame p50/p99, wall): recorded to `docs/perf/history.jsonl`, drawn in `docs/perf/trend.svg`; over budget (25 %) is a warning, a failure only with `CAV_PERF_STRICT=1` or a matching `perf-machine.ron`. A busy host makes them "unresolved" in both modes.
- Not in `quick`. `--plant counter|time` shows it going red and writes nothing.

## Criteria (written before measuring) and results
| | Criterion | Result |
|---|---|---|
| PR-R1 | no change passes both modes; planted counter fails both; planted +50 % warns when not strict, fails when strict; switch unset does not fail | unit tests (control arms in each) pass; end to end on `tower-1e-2` (cloud box, with TASK-S25-37 merged in a scratch worktree): plain run ok in both modes; `--plant counter` FAILED in both; `--plant time` warned +34 % off strict, FAILED +36 % with `CAV_PERF_STRICT=1` |
| PR-R2 | a hand-edited baseline counter fails | unit test; end to end `bake.shots 55 -> 56` fails with "edited by hand" |
| PR-R3 | history line is valid JSON with schema, git, machine | unit test; truncated line and wrong schema refused |
| PR-R4 | outside `quick`; floor changes only by the new unit tests | 15 new xtask tests (floor in `xtask/floors.txt`) |

## Calls worth a second look
1. 25 % single-run time budget; the paired significance rule is `cav profile compare` (TASK-S25-40).
2. Trend is each series over its first value (xtask has no dependencies, so not `cav-plot`).
3. `docs/perf/baseline.json` holds CPU cases recorded on a cloud box: counters are deterministic and valid, **times are the cloud box's: refresh on the build PC** with `cargo xtask perf --update --cpu`. The 4 history lines are from this box too.
4. Depends on `cav profile run` (TASK-S25-37, not yet on main when this was written); the cases were exercised with that branch merged in a scratch worktree only.

## For the coordinator on the owner PC (no GPU here)
- `cargo xtask perf --update --case flythrough-drain` (records the drained-flythrough baseline: counters then repeat), then `cargo xtask perf` twice; the second must pass with no counter failure.
- `cargo xtask perf --update --cpu` to replace the cloud box's times.
- No gpu-tier tests or pictures added.

## Checks run here
`cargo test -p xtask` (61 pass), clippy clean on xtask, slow memtest `slow_the_undo_history_is_bounded_by_bytes`, `cargo xtask quick`: see the PR.
