# TASK-S12-07 report: Carlton and McCabe's closed form and Fig. 3

Branch `task/TASK-S12-07` (mirrored on `claude/task-s12-07-carlton-eq13-ddavgf`). Full record:
`docs/slices/S12.md` §7, "TASK-S12-07".

## Read this first

- **The first commit on both branches contains `oracle/target/` by mistake** (a build directory, over
  1,000 files, about 58 MB in its biggest file); the next commit removes and ignores it. I did not
  rewrite history (the rules forbid it). **Squash-merge this PR**, or the build files enter `main`'s
  history for ever.
- **Three of the brief's criteria and two of O2's bands miss as written** (O2 cannot close in S12-03 until the
  car and rodent bands are settled) and were not moved; each is an ignored, failing test so the miss stays visible:
  1. C1 at D = 400 m, 1e-3: measured 2.44e-3. It is Eq. 13's truncation (the gap falls as D⁻²).
  2. C1's sign change at √2·h = 17.0 m: the engine's is at 9.59 m (h = 12 m), as the paper itself says.
  3. C2's slopes at 40, 60, 80 m within 0.05 of Eq. 13: missed by 0.52, 0.22, 0.12.
- **The cause is one derived number**: the atoms are on average 4.669 m above the lower launch point
  (separation-weighted mean arm height plus half of Δr, computed from the arms, not fitted). Eq. 13 with
  `h → h − 4.669` matches the engine to 1.0e-4 at D = 400 m and the slopes to 0.027. The gates are on
  that refined form, and on Eq. 13 as written at D = 1000 m (3.8e-4), with controls.
- **Of O2's bands, the car (0.3154 rad, band [0.02, 0.3]) and the rodents (rms 509 µrad, band [20, 100])
  miss.** Ignored failing tests for TASK-S12-03 / S12-05's statistic.
- **The paper's lift at rest** reads −1.03 rad; the engine, −0.60. Question added for George.
- `docs/research/s12-the-site.md` had not landed: numbers taken from the paper (arXiv:2308.10731), Fig. 3 read
  from its vector graphic at 500 dpi (method and error in S12.md §7). Nothing from the paper is committed.

## What was added

- `oracle/tests/carlton.rs`: case `oracle.carlton_eq13_far_field` (C1a to C1d, controls inside), and
  `eq_13_literally_at_400_m_and_17_m` (ignored, fails).
- `crates/cav-sim/tests/carlton.rs`: `a_cars_peak_follows_eq_13_with_distance` (C2),
  `carlton_fig3_replay` (C3), `fig3_at_the_papers_own_masses`, `the_rodents_follow_the_closed_form`; ignored
  failing: `the_literal_eq_13_slopes_at_40_60_80_m`, `the_cars_peak_is_in_o2s_band`,
  `the_rodents_statistic_is_in_o2s_band`.
- `xtask/floors.txt` (rebased on main: quick +5, oracle +2), ARCHITECTURE's oracle row,
  `docs/extending/a-body-or-a-motion.md` (a multi-leg path as a chain of `Pass` bodies), the question in
  `plan/PROGRESS.md`.

## For the coordinator

- No GPU test or picture is needed.
- `cargo xtask oracle` and `cargo xtask validate --report` should show the new case
  `oracle.carlton_eq13_far_field` (I did not run either).
- This task needs no S6: the five trajectories are `Pass` chains of today's `Motion`; when S6-12 changes
  `Motion` to use a `Time` type, `walk()` in `tests/carlton.rs` is the one place to adapt.

## Tiers run here

- `cargo test -p cav-sim --test carlton`, `cd oracle && cargo test --test carlton`: pass (ignored ones fail as designed
  with `--include-ignored`). `cargo fmt --all --check` clean; `cargo clippy -p cav-sim -p cav-core --all-targets -- -D warnings` clean;
  oracle clippy on the new test clean.
- `cargo xtask quick` **did not complete here, for reasons outside this task**: `winit` 0.30 reports "platform not
  supported" on this Linux box (workspace clippy stops at it, with the system libraries installed), and pyright
  reports 4 errors in `python/tests/test_figures.py` (`ArrayLike` partially unknown), a file this task does not touch.
  The coordinator should run `quick` and `oracle` on the owner's PC.
