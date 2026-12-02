# TASK-S6-12: time without limit: report

Branch `task/TASK-S6-12-clean` (replaces `task/TASK-S6-12` and PR 333, whose history held `oracle/target`).

## What is built
`cav_core::time` (`Time`, `turns`, `rem`, `from_periods`, `periods_before`, `add_exact`, `since_exact`),
`Quat::from_axis_turns`; `Time` through `Source`, `Reader`, `Mass`, `TreeBody`, `ExactBody`, `Motion`,
`Orientation`, `BodySpec::pose`, `Poses`, `probe`, `voxel_view`, `Engine` (playhead, `Seek`, `Reading`),
the wire, the renderer, the app, the CLI and the `oracle/` tests. Public entry points take `impl Into<Time>`.

## Time and `low`
A `Time` carries `low`, the rounding of an addition. It is set only by `Time::add_exact` (≤ 2⁻³³ s a call), which the
reader uses for `readout − 2T` and `+ τ`; every public operator returns `low = 0`, so the playhead, serde and the
wire cannot accumulate it and equal times have equal phases. Tested: `low_cannot_grow_in_a_kept_time` (2·10⁶ frames from 9·10⁵ s,
`low() == 0`; control: 2·10⁶ chained `add_exact` pile up > 1e-6 s). Without `low`, C4 measured 3.5e-12 rad (above 1e-12).

## Criteria and measurements (written first, in each test's header)
- C2 `a_time_is_exact_to_its_bound`, 10⁶ samples: ≤ 2⁻³³ s. Fixed on the way: `midpoint` now rounds once (it was 1.5 × 2⁻³³).
- C3 `turns_are_the_exact_fraction`, 10⁶ samples: worst 1.1e-16 turns (bound 2⁻⁵⁰).
- C4 `validation_a_reading_n_periods_on_is_the_reading_now` (`cav-sim/tests/time_without_limit.rs`): 0 rad (bit for bit) for
  `Linear`, `Circular`, `Modes`, `Spin`, N to 10¹⁰; control 1.5e-10 rad at N = 10⁸. 0.3 Hz against an exact reference built from
  `reader.visit`'s `τ − 2T` (independent of `Time`'s arithmetic): 3.5e-18 rad.
- Grid `a_thirty_year_grid_is_exact`: exact count and last shot at 2, 1.46, 3, 0.25 s over 30 years (TowerClock, windows, loss, walk jitter: TASK-S29-03). The control (one `f64` of seconds) misses the last 1.46 s shot by > 1e-9 s (the brief's running-sum 1e-6 is not what the product form gives).
- C1 `short_scenes_keep_their_bits` (fixture `tests/fixtures/c1-s6.txt`, made at `a61bf93` by `c1_write_the_fixture`): 9 scenes
  (room, void, infinite-floor, point, pass, switch-on, flash, time-reversal, no-towers) bit-identical in scene bytes, channels,
  times, ledger estimate and bundle `.npy` bytes; 7 with periodic motion (comb, oscillator-zoo, superposition, mirror-pair,
  staggered, cadence-lab, mixed-array) within 1e-12 of peak (worst 5.1e-14). `an_s6_journal_replays` (cav-engine; journal and digest
  from S6's build): replays to S6's digest and writes back the same bytes.
  *Review (on Windows):* the Linux-made hashes failed on Windows only because the `ron` crate's pretty printer ends lines with
  CR LF there; with the scene text hashed with LF, every bit scene matches the Linux fixture, and S6's build run on Windows gives
  the same bits for them (no `ln`/`atan2` platform difference). Added in the review, all made at `a61bf93` (on Windows): 13 more
  dev scenes (all but `scaffold`, `town`, `planet` for time, and `periodic-laws`, new), 28 in all (`plane` left when TASK-S25-06 changed its read; with that split off it is S6's bits), 18 to the bit, 10 bounded
  (worst 1.9e-13 of peak, `folded-comb`); `c1-s6-times.txt`, every scene's file and schedule (times, offsets, flights, shots taken)
  to the bit, the bounded scenes' too; the brief's control, readout times rounded to 1 ns, moves 4,645 of `cadence-lab`'s 4,650
  shots and is caught (the other scenes' times are whole nanoseconds).
  **May move, and why:** any scene with a periodic motion or an orientation (phase in turns, portable trig; ≤ a few ulps of the position).
- `timing.zero_offsets`: see S29.md §7. Worst phase difference to the tag 2.1e-15 rad (3.5e-14 of the 6.1e-2 rad peak) on Linux.

## Calls worth a second look
1. Orientations (including `Fixed`) now use the portable trig in turns.
2. Spec fields, shot lists and the plot axes are `f64` seconds below a span until TASK-S29-03; `limits::DURATION` unchanged.
3. `Seek`, `Reading`, `ReadingReply.time`, `EngineStatus.time` carry `Time`; JSON is a bare number below a span.
4. Pre-existing failures on `origin/main` (Linux libm; the review PC may differ): cav-core `the_linear_kernel_s_far_slope`,
   `validation_c3b_s_ledger_is_not_vacuous`, `validation_c3b_s_far_cells_are_within_their_terms`; cav-sim
   `the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`; cav-app `a_held_nudge_is_one_undo_and_esc_cancels_it`,
   `a_held_session_while_playing_is_one_undo`. (`validation_zero_offsets_are_the_old_schedule` is **not** one of them; it is item above.)

## To run on the PC
`cargo xtask web` (C8; if a label fails restore it to `THROUGH_LIBM` with a note), `cargo xtask gpu`, `cargo xtask oracle`,
`cargo xtask validate --report --against s5-the-world-octree` (new case `time.reading_n_periods_on`; `timing.zero_offsets` restated),
T1: `cav bench read --scene oscillator-zoo` and `--scene comb` against S6 (there is no `town-in-motion` scene; the old
`town` bench too).
