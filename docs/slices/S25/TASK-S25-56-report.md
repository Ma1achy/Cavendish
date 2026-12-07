# TASK-S25-56: coarse matter that agrees with the mass

Design: `docs/research/lod-transitions.md` §5.2, §10.2, §11.3. Notes and numbers: `docs/slices/S25.md` §7.51.

## What was built

- `cav-core/src/voxel/coarse.rs` and `coarse/source.rs`: `CoarseBrick` (fraction = mean of the eight children, mass = their sum, mass-majority material with a sparse tally,
  octahedral normal, sparse quadrics, `E` = `CoarseError`), `coarse::build` (bottom-up from the finest chunks; empty / wholly-one-material blocks from `cover` without making a chunk;
  a memo; a budget of chunks past which a brick is sampled and marked `exact: false`), `CoarseBrick::to_brick` (cells at `f ≥ 0.5` for the existing march),
  an exact 3D thickness measure (`thickness_voxels`).
- `cav-sim/src/world/coarse.rs`: `World::coarse_brick` (recipe layers, edits and a base included; a base's mass through `read_leaves`' cubes) and the switch `CoarseMode`
  (`AnyCover`, the default, or `Fraction`) behind `World::brick`.
- Docs: `docs/ARCHITECTURE.md` (a row), `docs/extending/a-world-piece.md` (the far field step and the tests), `plan/IDEAS.md`, `docs/slices/S25.md` §7.51.

## Criteria (written before measuring, at the head of the two test files) and results

| Criterion | Result | Control arm (fails as it must) |
|---|---|---|
| LT-5 mass: `|Σ mass − Summary.mass| ≤ 1e-12` at every level 1–3 node | 58 octree nodes of a three-material world, also with two chunks cleared by an edit: met | any-cover's implied mass off by up to 3.03× |
| LT-5 volume ≤ 1.05× for a 10×9×5 m box | **mean over 16 placements 1.013 / 1.015 / 1.008 (levels 1/2/3): met on average. Worst placement 1.055 / 1.056 / 1.162: not met for every placement** (a binary cell draw is out by up to half a cell a face) | any-cover mean 1.086 / 1.179 / 1.371 |
| LT-3 height ≤ 0.25 cell max, ≤ 0.05 mean | town relief 0.36 m: max 0.195, mean ≤ 0.025; 10 m hill: max 0.116, mean ≤ 0.007; box top (16 placements): max 0.085, mean ≤ 0.003; levels 1–4: met | any-cover mean bias +0.5 to +1.65 cell |
| LT-12 mass through the levels | parent fraction = mean (≤ 1e-6), mass = sum (≤ 1e-12), every cell | majority field 0.149, any-cover 0.691 mass error on a thin wall |
| Normals ≤ 10° (mean ≤ 4°) | interior cells, levels 2 and 3: worst 3.6° / 4.8°, mean 1.7° / 2.1°; round trip < 1° | flipped sign > 90° |
| `E` exact at level 1, sound above, ≥ 0.8 × a wall's thickness | exact to 1e-6 m; level 2 1.00× of exact; 0.3 m wall `E` = 0.300 m | `E` = 0.1 cell (0.04 m) fails the wall check |
| Quadrics: one surface vs two sheets | flat 9.4e-6, two sheets 0.125 (threshold 0.01) | the flat cell is not above it |
| The read is unchanged by the switch | `read_leaves` equal in both modes | — |

## Calls worth a second look

1. **The default draw is still any-cover.** `CoarseMode::Fraction` is the switch for the first picture. Flipping it breaks `world_brick_and_cast_respect_air_carvings…` (a 14 m slab under a 32 m cell is fraction 0.08 and vanishes at level 6): thin matter is kept by the cut's `E` in `-58`, not yet built. The stored normal is not given to the shader (no GPU here).
2. **The 1.05 volume criterion is met on average, not at every placement** (above); `-57`'s mesh is what can meet it everywhere.
3. **Cost**: exact bricks 40–250 ms (debug build, 40 m world) against 0.1–1 ms for any-cover; off the frame; no speed claim (profiler pairs are the owner's PC). Sharing the pyramid between levels is in `plan/IDEAS.md`.
4. Normals and quadrics are one-sided on a brick's faces (no halo yet).
5. Thickness is `2d − 1` voxels: exact for odd, one voxel short for even.

## Tests

`cargo test -p cav-core --lib coarse` (12), `cargo test -p cav-sim --lib world::coarse` (5). `cargo test -p cav-sim --lib`: 280 pass; the 3 failures were
`world_brick_and_cast_respect_air_carvings…` (fixed: default any-cover) and `the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused` (scene-file bytes; not touched by this change: see the status below).

## GPU tests and pictures for the coordinator

None changes while the default is any-cover. Optional: set a world to `CoarseMode::Fraction` and capture the `town` at eye heights 2, 20, 100 m to see the first picture (no UI control wired).
