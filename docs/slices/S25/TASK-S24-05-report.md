# TASK-S24-05 report: the recipe format and deterministic chunk generation

Branch `task/TASK-S24-05` (also pushed to `claude/recipe-world-generation-h3pzjz`). Full notes: `docs/slices/S25.md` §7.31.

**Done.** `cav_core::recipe` (recipe as data, bounded, versioned, hashed; `Generator::chunk` pure in
(recipe, grid, key); integer hashes, exactly rounded operations and the portable sine only; vertices from global
integer indices); `Terrain` on the portable sine and shared `height_field_cover`; `RecipeSpec` JSON file form in
`cav-sim`; `web_equivalence` extended; docs (`docs/extending/a-world-recipe.md`, ARCHITECTURE, README).

**Passing here (CPU).** cav-core recipe tests (10), cav-sim recipe tests (5): determinism on 1, 2, 6 threads (two grids);
252 neighbour pairs / 84,348 vertices bit-equal, control mismatches 1,104 vertices in 36 pairs; lint with planted-call
control; bounds X7; town's ground 0 of 3.4e7 cells moved. Clippy clean (`--exclude cav-app`).

**Numbers.** 241 chunks/s and 4,050 ns per column on one thread (release, 4 cores); portable vs platform hills 3.9e-15.

**Pre-existing on main (not mine):** 3 cav-core and 2 cav-sim failures listed in §7.31; cav-app does not compile on
Linux (winit features).

**Coordinator, owner's PC:** `cargo xtask web` (new `recipe/*` rows of `web_equivalence`, native vs wasm, and the pinned
`reference_digest` 0xc7d7bf0c6f8c666d, which was pinned on Linux); `cargo xtask gpu`; `cargo xtask validate --report
--against <S5 tag>` (expected: no town value moves; `VOXELISER_VERSION` is now 2); `cargo xtask quick` (not run here:
cav-app cannot build on this box).

**Calls worth a second look.** Town's terrain kept as the portable-sine hills rather than rewritten as hash noise
(no value moves); scenes cannot name a recipe yet (avoids a `PieceKind` change under cav-app); `VOXELISER_VERSION` bumped.
