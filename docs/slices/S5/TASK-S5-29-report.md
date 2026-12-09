# TASK-S5-29: the paper's remaining provisional rows through Cavendish

Results and criteria: `docs/slices/S5.md` §7.23. This file is the report for the owner.

## What is now Cavendish's

| Paper row | Source now | Status |
|---|---|---|
| Sweep table and figure (ten shapes, 4 to 128 cells across, 1.5, 5, 20 m) | `oracle/tests/shapes.rs` (`the_shapes_for_the_paper`) → `scripts/shapes_tables.py` | from Cavendish; the dotted leading read is gone (Cavendish has none) |
| Cost table | the leaf counts of Cavendish's trees, with the research's per-kernel costs | from Cavendish **as a model** (`\tagMo`); the profiler cannot time a body's read |
| Crossover distances (Table 6) | `the_regimes_for_the_paper`, 9 shapes, 18 distances | from Cavendish, one lattice; (e) not run |
| Table 7's last column | `the_whole_meshes_for_the_paper` | from Cavendish |
| Decimation | Armadillo read by Cavendish (3.262e-3 rad against 3.256e-3) | the dragon and Buddha stay provisional |
| Flight-phase figure, panels (a) point-mass pass map, (b) Spot, (c) moving torus | `make.py flight`: `cav run` of the passes (`scripts/flight_run.py`); criteria `TASK-S5-29-flight-criteria.md`, results `TASK-S5-29-flight-results.md` | from Cavendish; F0 to F4 and F6 pass; Spot's peaks equal the research's to 1e-13 (the research harness is the same engine's closed form and flight rule, so this checks the wiring, not an independent method), the torus's (c)/(d) errors to 0.2 %. Panel (d), the world-fixed lines, cannot be a scene (the engine's voxels move with the body): provisional. The dotted leading read stays the research's |

Meshes: downloaded and prepared by `make.py meshes` (`scripts/shapes_meshes.py`) into
`target/paper-meshes/`, never committed. `data/shapes/meshes.json` holds each source URL, licence
(as read on the source's page), the SHA-256 of the download and of the prepared mesh; `check` passes
on this machine. Rerun on other library versions can differ in the last digits of a decimated mesh;
`check` says which.

## Still provisional, and why

- Table 7's walking columns (moving-body passes of the six meshes; the flight figure's Spot run is one of the six) and the flight figure's panel (d).
- The cut-away figure: needs a GPU render of the piece view.
- The omitted-effects table: Earth's rotation and finite pulses are not in the engine.
- The error budget, thresholds table and the bunny's budget figure: a Gradar-side inference, not Cavendish's.
- The dragon and Buddha decimation signal: the full scans (871,414 and 1,087,716 triangles) are over `Faceted::new`'s 500,000-triangle limit.

## Findings the author must read

1. **(e)** was first run as the engine's 3-cell `Pieces` against the research's every-cell-exact pieces (found by the PR review). The sweep now has both: (e), every cell exact, is at rounding (1e-13 to 1e-11 rad) as the research's; (e'), the engine's `Pieces`, falls at order 4.6 to 4.9. Where `piece_solids` refuses (bunny, dragon, Armadillo, Buddha from 32 across (accepted to 16); the CAD part at 128) both are "not run".
2. SW5 as written (a measured cost) cannot be met; the cost is a model and says so.
3. Per placement, the sphere (placement 2: (c) < (d)) and the torus (placement 1: (b) > (a)) break the ranking that holds on the RMS.
4. Prose in the paper that now disagrees with its table is listed in S5.md §7.23 (not edited).

## Every number that changed

The sweep's RMS errors at 128 across and 1.5 m, old (research) to new (Cavendish), are in the table in
S5.md §7.23. The crossover distances differ from the research's by up to one grid step (the
point-mass row by up to a factor 2.4, mostly nearer). Table 7's last column is re-read from Cavendish:
point mass 4e-3 to 9e-2 at 1.5 and 5 m, 2e-4 to 6e-4 at 20 m.

## For the coordinator (GPU and the owner's machine)

- `cargo xtask gpu` and `cargo xtask oracle` (not run here: no GPU).
- The cut-away figure: render Cavendish's piece view for the torus and bunny (`make.py meshes`, then `make.py render` with the scenes), and the flight figure's Spot and torus passes if they need a picture.
- `cargo xtask validate --report --against <tag>` (not run here: the brief forbids the validate tier). No validation case was added; the new oracle tests are `#[ignore]`d data generators whose gate (SW1 to SW3 with control arms) runs in `scripts/shapes_tables.py`.
- Rebuild `paper.pdf`: `tectonic` is not installed in this session, so `paper.pdf` is not rebuilt.

## Checks run here

- `cargo fmt`, `cargo clippy` (oracle, `--tests -D warnings`): clean.
- `cargo xtask quick`: stopped at the workspace clippy (`winit` does not compile on this platform) and pyright (4 errors, all in `python/tests/test_figures.py`, untouched by this task); the style check passes (181 files). Both failures are not this task's; to be confirmed on `origin/main` by the coordinator.
- cav `prof_tests`: 3 passed, 3 failed; two of the failures are `gpu_pr_*` tests (no GPU here), the third not read; no `crates/` file changed in this task.
- No `count!` counter or span was added; no engine struct changed (`git diff origin/main -- crates` is empty), so the memory rules are not touched by this diff.
- `cargo test -p cav-memtest --test spec_bounds slow_the_undo_history_is_bounded_by_bytes` (a plain `#[test]`, not `#[ignore]`): passes 4 of 7 runs here and fails 3 of 7 at `spec_bounds.rs:215` (the live-bytes bound, a process-wide counting allocator). The crate's code is the same as `origin/main`'s, so this is pre-existing; recorded, not fixed (the owner's call: run it under nextest, one process a test, as the file's header says).
