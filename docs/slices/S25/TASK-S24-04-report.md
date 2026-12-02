# TASK-S24-04 report: chunk addressing that wraps a cube-sphere

Branch `task/TASK-S24-04` (also pushed to `claude/cube-sphere-chunk-addressing-xjtg7e`). Record: `docs/slices/S25.md` §7.26.

## What was built
`cav-core/src/voxel/surface.rs` (pure integers, no dependency): a 64-bit `TileKey` (face 3 bits, level 5, i 28, j 28), S2's quadratic tiling made exact (boundaries `N(i)/(3·4^L)`), the tile of a point and the chunks under a tile by `i128` comparisons (a chunk is under the tile holding its centre; ties to the lowest axis), neighbours across face edges derived from the six faces' axes, exact integer tile corners (shared edges equal bit for bit, as integers and as `f64` directions), the plane as the one-face case (`Surface::Plane`, key = chunk + 2²⁷), `shell_layers` and a cache page name.

## Tests (`cargo test -p cav-core surface`, 11, all pass; controls fail as they should)
Key round trip (control: one bit short); boundaries exact and nested (control: the `f64` closed form misplaces 20,000 of 20,000 points one step below a level-28 boundary, the integers 0); partition of the cube's chunks (controls: tie rule left out; index off by one); wrap at every tile of levels 0 to 5 and the edges and corners to level 28 (controls: 6 faces × 3 flaws, 18 of 18 fail); plane; far keys to ±2⁴⁷; shell layers.

## Honest notes
- My first float control (exact boundary points) passed the float code, so it was not a control; measured, then replaced by the one-step-below form (recorded in S25 §7.28). No tolerance or oracle was weakened.
- Not wired: generation (TASK-S24-05, unmerged), store, streaming and cache are interfaces only (`chunks_under`, `neighbour`, `file_stem`); `cav-sim`, `cav-engine`, `cav-render` untouched to stay out of the S25 world-read work. TASK-S24-11 wires them.
- The plane's tile key reaches ±2²⁷ chunks (28 bits); further out only the `ChunkKey`.
- Decisions: tiles are an index over Cartesian chunks, not a second chunk type.

## For the coordinator
No gpu-tier tests and no pictures: `cav-core` only. CPU tiers: see the end of this file for what was run.

## CPU tiers run (Linux cloud box)
- `cargo test -p cav-core`: 208 pass, 3 fail. The 3 (`the_linear_kernel_s_far_slope`, `validation_c3b_s_far_cells_are_within_their_terms`, `validation_c3b_s_ledger_is_not_vacuous`, "fixture is stale", platform sin/cos) **fail identically on origin/main** (200 pass, 3 fail there): pre-existing, untouched.
- `cargo fmt --check` clean; `cargo clippy -p cav-core -p cav-sim -p cav-engine --all-targets -- -D warnings` clean.
- `cargo xtask quick` did **not** pass here, for reasons outside this change: pyright reports 4 numpy-stub errors in `python/tests/test_figures.py` (installed numpy newer than the repo expects), and `clippy --workspace` fails compiling `winit` ("platform not supported") on this box. The coordinator should run `cargo xtask quick` on the owner's PC.
- No gpu, demo or validate tier run (none here; none needed: `cav-core` only).
