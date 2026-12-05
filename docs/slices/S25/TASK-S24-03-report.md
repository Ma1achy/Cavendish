# TASK-S24-03 report: `f64` positions with local frames

Branch `task/TASK-S24-03`. Record: `docs/slices/S25.md` §7.44 (criteria written before measuring, audit, measurements, decisions).

## Built
- `cav-core`: `WorldGrid::brick_lo_from(level, key, from)`, the one place a brick corner becomes an offset (exact on a dyadic pitch); `Terrain::frame` (hills of `p − frame`; the world's origin).
- `cav-sim`: `SceneSpec::shifted(by)`, `dev::precision_far_planet` / `FAR_PLANET` (10⁷ m), validation case `scenes.precision_far_planet`; the terrain solid made with the world's origin as its frame.
- `cav-render`: the four chunk/brick corner offsets and the seams' ring centres formed by `brick_lo_from` (no behaviour change near the origin). `cav-app`'s occupancy uses the same frame.
- Docs: ARCHITECTURE row, `docs/extending/a-world-piece.md` note.

## Tests
- `town_is_the_same_far_from_the_origin` (`cav-sim/tests/far_town.rs`): 2²⁴ m identical bits, 1e7 m within 1e-12; controls (non-dyadic pitch, hills from the world's axes) fail as they should. Passes.
- `brick_offsets_are_formed_in_f64_and_the_same_far_away` (`cav-core`): passes; control (absolute `f32`) off by 0.94 m.
- `validation_precision_far_planet`: 1.05e-9 ≤ 1e-8.
- `gpu_town_draws_the_same_far_from_the_origin` (`cav-render/tests/gpu_far.rs`): **written, compiled, not run**.

## CPU tiers run (Linux)
`cargo fmt --check` and `clippy -p cav-core -p cav-sim -p cav-engine -p cav-render --all-targets -D warnings` clean. `cargo test -p cav-core`: 313 pass, 3 fail (`the_linear_kernel_s_far_slope`, `validation_c3b_s_far_cells_are_within_their_terms`, `validation_c3b_s_ledger_is_not_vacuous`: pre-existing, fixture/platform sin, as reported by TASK-S24-04). `cargo test -p cav-sim --lib --test far_town`: 252 pass, 2 fail (`the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`: they fail identically on origin/main, pre-existing, untouched). `cav-render` lib and CPU tests pass. `cargo xtask quick` stops at pyright (4 numpy-stub errors in `python/tests/test_figures.py`, pre-existing) and `cav-app`/workspace clippy cannot build `winit` here.

## For the coordinator (owner's PC)
Run `cargo test -p cav-render --test gpu_far`, then `cargo xtask gpu` (golden pictures must be unchanged), `cargo xtask validate --report` (new case `scenes.precision_far_planet`), `cargo xtask quick`. No pictures needed.
