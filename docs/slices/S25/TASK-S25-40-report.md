# TASK-S25-40: `cav profile compare`, `diff` and `calibrate`

Method: `docs/research/profiler.md` §6.4. Notes with every number: `docs/slices/S25.md` §7.53. Recipe:
`docs/extending/profiling.md` ("Comparing two builds"). Code: `crates/cav/src/profile/{compare,stats,noise,pairs,commands}.rs`.

## What it does
- `cav profile compare --a <cav> --b <cav> -- <run>`: 12 alternated pairs (A,B then B,A; up to 20, four at a
  time while the three hottest spans' MDE is above `--resolution`). One rule: a paired *t* on log ratios of each
  span's self time per frame, Benjamini–Hochberg at 5 % over at most 20 spans (each at least 1 % of the run), a
  2 % size floor, the 95 % *t*-interval, a per-span minimum detectable effect, `unresolved` where the noise is too
  large, `inconclusive` (exit 4) for fewer than 8 usable pairs or nothing flagged with a hot span unresolved;
  `work.*` counters exactly. Pairs are dropped for load or canary against the calibration. Writes
  `compare.json` (`cav-compare/1`) and each run's `summary.json`.
- `cav profile diff <a> <b>`: the same rule over runs already made (a `summary.json`, a run directory, or a
  directory of runs in pair order). `--fail-on regression|work|any`, `--json`.
- `cav profile calibrate`: A against A, stores `target/prof/noise.json` (`cav-noise/1`): each span's spread, the
  load median, the canary's mean and spread; prints what 8, 12, 16 and 20 pairs would resolve.
- `CAV_PROF_PLANT=span.name:+50%` (`cav_prof::set_plant`): a named span busy-waits for that fraction of its
  own duration, so a comparison has a real known difference. One flag test per span while off.
- Exit codes: 0 nothing to stop for (an improvement is not a failure), 2 slower or a work counter up, 4
  inconclusive, 3 only under `--fail-on any`, 1 an error.

## Criteria (written before measuring) and results
| | Criterion | Result |
|---|---|---|
| PR-S1 | false flags <= 6 % (sigma 1, 3, 6 %; 12 pairs; m = 20; 6,000 draws); power >= 90 % at +5 %, sigma 3 %; never `unchanged` at sigma 6 %; coverage 0.95 +- 0.01 | 0.0000, 0.0443, 0.0530; **0.9235**; none silent in 2,000 draws; 0.9483 |
| PR-S1 controls | first draft (7 pairs, sign-flip, BH) fails 90 %; a rule with no test flags noise; a normal interval under-covers | 0.0000 of 600; 0.369 / 0.997 of runs at sigma 3 / 6 %; 0.9232 |
| PR-S2 | planted +50 % flagged alone, exit 2; +0 % flags nothing | synthetic and **real** (town read, 8 pairs, `read.quadrature:+50%`, floor 10 %): only that span, +49.6 % [26.6, 76.7], exit 2; plant itself: +100 % takes 1.7 to 2.6 times as long, bystander unchanged |
| PR-S3 | real A/A: exit 0 or a loud skip on 4, never 2; counters exact | **exit 4, reported as skipped** on this sandbox (noise below); counters unchanged; the planted twin is not allowed to pass on 4 |
| PR-S4 | counter +1 flagged, exit 2; unchanged 0; a fall 0, and 3 under `--fail-on any` | pass, with the unstable-counter case |

## Review of PR 411
See `docs/slices/S25.md` §7.53 ("Review of PR 411"): appeared/vanished spans, the floor test, the alternation test, the minors; skip counting is not done (`plan/IDEAS.md`).

## Machine facts (this sandbox, debug build; the PC's numbers are for the coordinator)
`calibrate`, 10 pairs, town read of tower 1 at 1e-3, load median 1 %: a pair's log ratio has sigma 6.9 %
(`octree.build`, 72 % of the run) to 22.3 %; canary 12.35 +- 2.01 ms. **12 pairs resolve 28.6 %, 20 pairs 20.0 %.**
The rule says `inconclusive` here rather than a wrong `unchanged`. Taken while compiling, the same calibration said
load 26 % and 42.6 % at 12 pairs.

## Calls worth a second look
1. Fewer than 8 usable pairs shows numbers and flags no timing, even for +50 % ("never a guess"); counters still speak.
2. The plan's control "an unpaired mean-of-ratios flags noise" is implemented as the rule with no test (mean over the floor).
3. Drop thresholds: load `max(2 x median, median + 10 points)`; canary 3 deviations, never under 1 % of the mean (the plan's literal forms drop every pair on a quiet machine).
4. MDE formula as in the research (0.88 power at delta = MDE), not corrected.
5. One of my own test bounds (spread within 35 %) was wrong by chi-square scatter and was rewritten before it passed (60 % each, 20 % on the mean).
6. `compare` reads `target/prof/noise.json` when present (`--no-calibration` to ignore); `diff` only with `--noise`.
7. Tests: +21 quick and +4 slow (the two 6,000-draw PR-S1 simulations are `slow_s1_*`, 8 to 19 s in debug, to keep quick under 30 s; the two real `slow_compare_*` ones). `xtask/floors.txt` is left to the coordinator's batch measurement (quick +21, slow +4).
8. `.config/nextest.toml`: the two real `slow_compare_` tests run one at a time, up to six minutes each (about 60 s each here in debug).

## For the coordinator on the owner PC
- No gpu-tier tests or pictures were added.
- `cav profile calibrate -- town --script read --tower 1 --tolerance 1e-3` (release build) to record the PC's noise floor; then
  `cav profile compare --a <main build> --b <this build> --pairs 12 -- town --script flythrough --drain` for a real flythrough comparison.
- `cargo test -p cav --test compare` (the two `slow_compare_` tests print `SKIPPED` if the PC is too loaded).

## Checks run here
`cargo test -p cav --bin cav profile::` (50 pass; 18 new), `cargo test -p cav --test compare` (4 pass), `cargo test -p cav-prof --test plant` (2),
`cargo clippy -p cav -p cav-prof --all-targets -- -D warnings` and `cargo fmt --check` clean, the slow memtest
`slow_the_undo_history_is_bounded_by_bytes` passes (no scene field was added). Not mine and unchanged: winit does not compile
for `--workspace` on this Linux box; three `cav-sim` tests differ on Linux sin/cos.
