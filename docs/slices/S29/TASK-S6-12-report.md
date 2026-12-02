### TASK-S6-12: time without limit (rows C1–C4, C8; T1 and V1 left for the PC)

Code: `cav-core/src/time.rs` (+ `time/tests.rs`), `maths.rs` (`Quat::from_axis_turns`,
`from_euler_zxz_turns`), `forward.rs`, `voxel/kernel.rs`; `cav-sim` `motion.rs`, `orientation.rs`,
`pose.rs`, `exact.rs`, `read.rs`, `probe.rs`, `voxel_view.rs`, `time_serde.rs`; `cav-engine`
`engine.rs`, `command.rs`, `forward/wire.rs`; `cav-render`, `cav-app`, `cav`. Oracles:
`cav-core` time tests and `cav-sim/tests/time_without_limit.rs`. Full report:
`docs/slices/S29/TASK-S6-12-report.md`.

**Measured (criteria were written first, in each test's header).**
- C2 (`a_time_is_exact_to_its_bound`): 10⁵ random times to ±2⁴⁰ spans: worst `Time`-valued error 1.16e-10 s = 2⁻³³ (the bound, met with equality); `f64` results within 1 ulp; order exact.
  Parted from the row: it says `from_seconds(since(ZERO))`, which cannot hold to 2⁻³³ s past 2⁵³ s in one `f64`; the test checks each operation against exact rationals instead.
- C3 (`turns_are_the_exact_fraction`): 10⁵ `(f, t)`, f 1e-9–1e3 Hz, t to 1e12 s: worst 1.1e-16 turns against 2⁻⁵⁰ = 8.9e-16. Control (`(f*t).fract()` near 1e9 s): misses ≥ 1e-8.
- C4 (`validation_a_reading_n_periods_on_is_the_reading_now`): Linear, Circular, Modes (dyadic) and a turned Spin body, N = 1…10¹⁰ periods: the reading is the reading now **bit for bit** (worst 0), the closed forms 0 ulp. At 0.3 Hz against an exact-integer reference: 3.5e-18 rad. Control (the old `f64`-seconds form): 1.5e-10 rad at N = 10⁸ (all three kinds above 1e-12).
- C5 primitives (`a_thirty_year_grid_is_exact`): `Time::from_periods` / `periods_before`: a 30-year grid at 2 s, 1.46 s, 3 s, 0.25 s has the exact count (bisection on integers) and last shot within 2⁻³⁴ s. The lazy `TowerClock`, gaps, windows, loss and walk jitter are TASK-S29-03.
- C8: `THROUGH_LIBM` emptied; its control arm now checks that a last bit changed under any label fails. **Not run here (no wasm): `cargo xtask web` must confirm.**

**Calls worth a second look.**
1. First form of the change measured 3.5e-12 rad at C4 (each node time `launch + τ` is rounded to ≤ 2⁻³³ s, which depends on the offset's size), above the row's 1e-12. The tolerance was not moved: a `Time` now also carries `low`, what its sums' roundings dropped, read only by `turns`/`rem`/`since_exact`; order, equality, `since`, `seconds` ignore it so below a span every operation stays today's `f64` bit for bit.
2. Orientations (including `Fixed`) now go through the portable trig in turns: a scene's turn differs from before by ≤ 1 ulp of sin/cos. No test that passed before moved.
3. Spec fields (`duration`, `appears`, `vanishes`, `Pass.start`), shot lists and the plot/path axes remain `f64` seconds below one span; `limits::DURATION` unchanged (TASK-S29-03). `Repeat` and `FreeTop` precession of S6-10 use `Time::rem`/`turns` when they land.
4. `Seek`, `Reading`, `ReadingReply.time`, `EngineStatus.time` carry `Time` (bare number in JSON below a span); the wire's reading request gains an `i64` span (the layout is build-private); the console's `seek`/`reading` parse an `f64`.
5. Pre-existing failures on `origin/main` too (platform libm, recorded not changed): cav-core `the_linear_kernel_s_far_slope`, `validation_c3b_s_ledger_is_not_vacuous`, `validation_c3b_s_far_cells_are_within_their_terms`; cav-sim `the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`, `validation_zero_offsets_are_the_old_schedule`; cav-app `a_held_nudge_is_one_undo_and_esc_cancels_it`, `a_held_session_while_playing_is_one_undo`.

**For the PC:** `cargo xtask web` (C8), `cargo xtask gpu` (the `gpu_*` files only had `time:` fields changed to `Time`), `cargo xtask oracle` (the `oracle/` crate's tests were updated to `Time` closures and compile; not run), `cargo xtask validate --report --against s5-the-world-octree` (one new case, `time.reading_n_periods_on`; V1), and T1 (`cav bench read --scene town`, `town-in-motion`: not measured here).

