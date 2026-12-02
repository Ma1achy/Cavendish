# TASK-S29-03: long runs read in windows: report

Branch `task/TASK-S29-03` (also pushed as `claude/task-s29-03-towerclock-h3cq3a`), built on `origin/main` after TASK-S6-12
(time without limit); `origin/main` merged in at the end. Rows C5, C6, T5 and X1–X3 of `docs/slices/S29.md`.

## What is built
- **`cav_sim::timing::TowerClock`** (`crates/cav-sim/src/timing.rs`, new). Lazy, `Sync`, made from a schedule, a cycle and a duration.
  - `launch(k) -> Time`: the schedule's exact value **rounded once**. Values are `i128` **ticks of 2⁻⁶⁴ s** (`ticks_of`,
    `time_of`): the grid `k · cycle` (or the two cycles in turn) is `k · m · 2ᵉ`, jitter about a grid adds its draw
    and the symmetric shift, all exactly. Below a span the plain grid is today's `k as f64 * cycle`, bit for bit.
  - **Walk jitter**: the running sum in `i128` ticks (each increment is an `f64` of at least 2⁻⁹ s, so a whole number
    of ticks); a **checkpoint every 2¹⁶ shots**, made the first time a shot past it is asked for (under a lock, the
    sum copied out so threads read in parallel). `MAX_WALK_SHOTS` = 2³¹ bounds how far a walk will be summed.
  - `count()` (a shot is the run's when its place on the clock, rounded once, is before the end: exactly today's rule),
    `range(from, to)` (the shots launched in it), `first_where`, `launches(range)` (sequential: one seek then the sum is
    carried; `launch(k)` in a loop would seek every time), `planned_at` / `taken_at` (gaps, daily window, loss: by the run's shot number).
- **`read::Shots`** holds `Vec<Time>` (and `Signal::clock` too) and the run's own numbers (`first`, `run`, `global(tower, k)`).
  `Shots::window(spec, [from, to])` is the shots launched in `[from, to)`: the same times and taken flags as the whole run's,
  under `MAX_SHOTS` and `MAX_SIGNAL_VALUES` with the counts in the refusal; `read::shots` checks the whole-run bound as before
  (its message now says to read a window) and makes one window over the whole run. Warnings (a tower's offset
  puts shots outside the timeline) are the run's, the same words for every window. `launches_at` is gone (`TowerClock`
  replaces it); `read::launches` and `readouts` return `Time`s.
- **`cav run --from <t> --to <t>`** (a time is seconds, or a number and `s`, `h`, `d`, `y`; a missing end is the run's), through
  `Engine::set_window` (a setting of the reading, in every contribution's key; not journalled, not undone). `cav bench schedule
  [--years 30]` (T5).
- **Bundle version 5**: `time_span.npy` `(T_max, D)` `i64` (0 where `mask` is false) beside `detector_time.npy`, now documented as the
  nearest seconds. **Beyond the brief:** `time_offset.npy` (NaN where masked), `t_span_flat.npy`, `t_offset_flat.npy`: the nearest seconds
  cannot rebuild a time (6e-8 s at year 29), the span and offset do (`Time::new(span, offset)`, tested bit for bit). The manifest
  gains `first_shot` per tower. `cav_core::npy::write_i64` writes `'<i8'`; `parse` still refuses it (its test kept).
- **`limits::DURATION` 1e12 s** (X1: the schema, `appears`/`vanishes` ranges follow; one test's "over the limit" value moved from 1e9 to 1e13,
  the property is the same). The transport's run-on keeps its 1e6 s as `limits::RUN_ON` (its test uses it), and a schedule's daily
  window keeps its 1e6 s as `limits::WINDOW`.
- Callers adapted: `cav-engine` (the signal reply's times stay `f64` seconds), `cav-plot` (shots to seconds at the page), `cav-app`
  (timeline and transport), the schedule predictor (`schedule::window` takes seconds).

## Criteria (written in each test's header before it was measured) and results
| Row | Test | Result |
|---|---|---|
| C5 | `a_thirty_year_schedule_is_exact` | count 473,364,000 (closed form), the last launch `(count − 1) · 2` exactly (built from whole seconds), the next shot is past the end; the schedule's fired shots are the closed form at 10⁵ shots; loss within 5σ; control: another count / numbering from 0 differ. **Passes.** One daily window (the list of two is TASK-S6-11). |
| C5 walk | `a_walk_over_many_checkpoints_is_the_exact_sum` | 2²⁴ shots (256 checkpoints), 10⁴ random shots, in scrambled order, equal the test's own exact `i128` sum bit for bit; the `f64` running sum misses by **8.6e-6 s** (bar ≥ 1e-7 s). **Passes.** First draft used 2²² shots, whose miss was **8.9e-8 s, under the written bar of 1e-7**; the walk was made longer, the bar was not changed. |
| C5 walk, 30 years | `a_thirty_year_walk_counts_and_seeks` (`#[ignore]`, release) | count 4.4 × 10⁸, the last shot before the end and the next not; 5.4 s. **Passes.** |
| C6 | `a_window_is_the_run_s_shots` | five schedules (plain, alternating, grid jitter, walk, gaps + window + loss) at 10⁶ s: eight windows each equal the run's slice to the bit (times, taken, `first`), tile the run, and `Shots::window` over everything is `read::shots` field for field; the channels (gradiometer, lower) and taken flags of three windows of a jittered, lossy `comb` are the whole run's bits; control: numbering from 0 gives other jitter (more than 20 of 200 launches). **Passes.** |
| C6 | `a_window_at_year_29_is_read` | 60 shots from 457,585,200, each within 0.5 s of its grid place, their spans above 800; the signal settles and is finite; the bundle's span/offset rebuild each readout bit for bit, `t_flat` is the nearest seconds, the manifest says version 5 and `first_shot`. **Passes.** |
| C6 | `a_window_that_holds_too_much_is_refused` | 2.5 × 10⁶ shots of a tower in a window refused with the count; the whole of 30 years says to read a window. **Passes.** |
| C6 | `cli_run_reads_a_window` (`crates/cav/tests/cli.rs`) | the 23 bundle files of `cav run --from 20 --to 60` equal the library's window byte for byte; `1d` is `86400`; backwards or unreadable times are refused in words. **Passes.** |
| unit | `timing::tests` (7) | tick/time round trip; the plain grid is the product rounded once; the count is the first shot past the end (grid kinds against a scan, a walk against a sum of every increment); `range` against a scan of every launch; `launches` equal `launch`; the global numbering of gaps, window and loss. Each has a control. |
| T5 | `cav bench schedule --years 30` (this box, release, 4 cores) | plain 5.6 µs, alternating 1.3 µs, grid jitter 3.0 µs for count and last shot (budget 1 ms); walk jitter 5.26 s for 4.40 × 10⁸ shots (budget 60 s); seek to the middle 396 µs once the checkpoints exist; an hour's window 2 µs (grid kinds), 21.6 ms (walk). To be measured on the PC. |

## C1 and the restated oracles (V1 said these move)
- **`short_scenes_keep_their_bits`** (S6-12's C1): every scene with the plain schedule is S6's bits, the bundle's bytes
  too except the four files version 5 adds (`time_span`, `time_offset`, `t_span_flat`, `t_offset_flat`, checked apart: spans 0, offsets
  equal to `detector_time`). The one short scene whose times moved is **`cadence-lab`** (a walk). It is no longer compared with
  the `c1-s6-times.txt` line; its file, offsets, flights and taken shots are held to the bit by a new fixture
  `crates/cav-sim/tests/fixtures/c1-s29-restated.txt` (**made at S6's build**, `778d5e2`, by `c1_write_the_restated`), and
  its times to within `(k + 2)` half-ulps of the generator S6 used (`cav_core::cadence::walk_times`), with a control that a
  perturbed shot is caught. `c1-s6.txt` and `c1-s6-times.txt` are untouched. Worst bounded scene is now `cadence-lab` at
  2.6e-13 of its peak (was `folded-comb`, 1.9e-13; bar 1e-12).
- **`schedules_draw_what_they_say`** pinned the walk and the grid to the reference generators bit for bit (the double
  rounding). Restated: shot `k` is the exact sum (formed in the test, in `i128` ticks) rounded once, bit for bit, and within the
  generator's rounding bound `(k + 1) · 2⁻⁵²`; control: the generator's sum is not the exact sum's bits somewhere. The plain
  and alternating assertions are unchanged. **`no_shot_is_launched_before_the_clock_starts`**: the same (each launch within an ulp
  of the generator's `b + δ`).
- Other counts: bundle file counts 19 → 23 (`bundle`, `cav-engine`, `cav-plot`, `cav` tests), the manifest's version 4 → 5.

## Not run here / for the PC
- **No GPU here.** gpu tier: `cargo xtask gpu` as a whole (nothing of the renderer changed, but `Shots` is `Time` through the
  timeline lanes and the flight diagram: `cav-app`'s `gpu_ui`, `cav-plot`'s `gpu_*` figure tests and the `cav` `gpu_*` tests
  fail here only for want of an adapter). Pictures to look at: the timeline lanes and the flight diagram of `staggered` and
  `cadence-lab`.
- `cargo xtask oracle`, `cargo xtask web` (**`web_equivalence`: the `signal.clock` label is now the nearest seconds of each `Time`**;
  the same numbers as before below a span), `cargo xtask validate --report --against <S6's tag>` (cases `timing.*` may move in
  their last bits for `cadence-lab`-like schedules: V1; none was dropped or retoleranced here).
- T5 on the PC: `cav bench schedule --years 30`, and the ignored 30-year walk test in release.
- `cargo xtask quick` as a whole does not run here: `cav-app` does not compile on Linux (`winit` is built with no windowing
  backend by the workspace). fmt, `clippy --workspace --exclude cav-app --all-targets -D warnings` and, with `winit`'s
  `x11`/`wayland` features switched on in an **uncommitted local edit**, `clippy -p cav-app`, are clean; cav-app's `transport`, `timeline`, `shell` tests pass,
  `editor` passes but its two known failures (`a_held_*`, pre-existing).
- Pre-existing failures on `origin/main` here (Linux libm, or memory measurement), not this task's: see `docs/slices/S29.md` §7.

## Calls worth a second look
1. **Ticks of 2⁻⁶⁴ s in `i128`** for every launch. A jitter draw smaller than half a tick (1.4e-20 s) is rounded away; far below the 2⁻³³ s resolution. A cycle below 2⁻¹² s (never: a shot is at least 2T ≥ 2 ms) would round its increment.
2. **A shot is the run's by its rounded place**, as it always was (`grid(k) >= duration` in `f64`), not by the exact value: `0.3 · 10 = 2.9999999999999999` is shot 10's place in exact arithmetic but 3.0 rounded, and the count stays S6's.
3. **`MAX_WALK_SHOTS` 2³¹**: a walk-jittered run longer than 2.1 × 10⁹ shots cannot be counted or windowed past it; the message says so. A parallel prefix sum (in `plan/IDEAS.md`) would lift it.
4. **`Engine::set_window` is not a command**: it is not journalled or undone, as the patience is not. A replay of a journal does not know the window. `cav run` is the one caller.
5. **Four new bundle files, not one.** `time_offset` and the two flat forms are beyond the brief.
6. **Signal reply times, plots and the app stay `f64` seconds** (a plot places a pixel; the spectral window takes seconds). `plan/IDEAS.md` has the follow-ups.
7. **`limits::DURATION` 1e12 s** lets the app load a 30-year scene: the engine refuses at once any whole-run signal over `MAX_SHOTS` and says so; the timeline of the app over such a scene has no shots to draw until its view is windowed (S22).
