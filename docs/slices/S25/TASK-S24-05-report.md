# TASK-S24-05 report: the recipe format and deterministic chunk generation

Branch `task/TASK-S24-05`. Full notes: `docs/slices/S25.md` §7.34.

**Done.**
- `cav_core::recipe`: bounded, versioned, canonically hashed recipe format (`Slab`, `HeightField`, `Expr` with `Const`, `Value` hashed by `density::hash3`, symmetric `Sines` via `sin_turns`, `Add`, `Mul`, `Min`, `Max`, `Abs`); single-pass O(nodes) validation enforcing ±10⁸ m leaf and intermediate sub-expression ranges, non-negative `Value.amplitude`, `Sines.wavelength` in `10⁻⁶..=10¹²` m, forward rounding bound ≤ 10⁻³ m, and lattice/phase coordinates < 2⁴⁴ over `lo..hi`.
- `Generator::chunk(grid, key)`: evaluates every top-down `cover` box and sample point from exact global `i64` cell indices (`sample_coordinate`, refusing keys past ±`MAX_KEY`), held bit-for-bit against `Generator::raster_chunk` (`generated_chunks_equal_the_raster_oracle`) and across 252 near + 24 planet/cube-sphere-seam neighbour pairs (`neighbours_agree_on_shared_faces`), with chunk-local float controls mismatching actual `(count, material)` faces.
- `banned_calls`: 27 banned names (`mul_add` included), scanning `recipe.rs`, `voxel/world.rs` (production), `voxel/mod.rs`, `density.rs` (noise/hash slice) and `trig.rs`, handling nested block comments, raw strings, char literals (`'"'`) and function-item paths (`f64::sin`).
- `RecipeSpec` (`cav-sim`): `#[serde(deny_unknown_fields)]` on `RecipeSpec`, `LayerSpec` and `ExprSpec`; `TASK-S24-07` owns wiring `RecipeSpec` into `WorldSpec` / `World`.
- `town` terrain: `0` of `134,217,728` cells in all `8,192` chunks at `supersample: 1` move (`VOXELISER_VERSION` = 2); `reference_digest` = `0x483c7ff2c7eb498f`; `quick` floor `1105 → 1122` (+17).
