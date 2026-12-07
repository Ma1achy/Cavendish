# Adding a layer, an expression or a noise to a world recipe

**Example to read:** `cav_core::recipe` (`crates/cav-core/src/recipe.rs`): `Layer::HeightField`,
`Expr::Value` and `Expr::Sines`; the file form is `crates/cav-sim/src/world/recipe.rs` (wired into
`WorldSpec.recipe`) and saved recipe+delta files live in `crates/cav-sim/src/world/saved.rs` and
`crates/cav-engine/src/world/save.rs`; the tests that hold them are
`crates/cav-core/src/recipe/tests.rs`, `crates/cav-sim/src/world/tests/recipe.rs`,
`crates/cav-sim/src/world/tests.rs` (`a_saved_world_reloads_its_bytes`) and
`crates/cav-engine/tests/recipe_delta_saving.rs`.
The design is `docs/research/worlds.md` §1 (the recipe and saved deltas), §2 (determinism) and §4
(seams); the slice rows are K4, K6, X6 and X7 of `docs/slices/S25.md`.

A **recipe** is a seed and an ordered list of layers (a box, or a height field whose surface is an
expression); the first layer that holds a point owns it. A chunk of the world is a pure function
of `(recipe, grid, key)` (`Generator::chunk`): the same bytes on every thread count, in any order,
on every platform and in the wasm page. Everything in `cav_core::recipe` must keep that true. A
recipe is data (`RecipeSpec`, JSON, with a schema), bounded (`MAX_RECIPE_LAYERS`,
`MAX_EXPRESSION_DEPTH`, `MAX_EXPRESSION_NODES`), versioned (`RECIPE_VERSION`) and hashed
(`Recipe::hash`, keyed over every number's bits).

## The rules a generator keeps

1. **Randomness is an integer hash** (`cav_core::density::hash3`, `recipe::unit_from`,
   `recipe::keyed`), never a clock, a counter, a thread id or `rand`.
2. **Only exactly rounded operations**: `+ − × ÷ √`, `floor`, `ceil`, `abs`, `min`, `max`, integer
   arithmetic, and the portable sine of turns (`cav_core::trig::sin_turns`). **No platform
   transcendental or fused multiply-add**: `sin cos tan sin_cos asin acos atan atan2 sinh cosh tanh
   asinh acosh atanh exp exp2 exp_m1 ln ln_1p log log2 log10 powf powi hypot cbrt mul_add`
   (`BANNED_CALLS`), whose last bits differ across platforms or wasm32.
   `generators_call_no_transcendentals` scans `recipe.rs`, the production code of `voxel/world.rs`
   and `voxel/mod.rs`, the noise and hash part of `density.rs` and `trig.rs` and refuses any call or
   function-item reference. A power of two is `exp2i` (built from the exponent bits), not `powi`.
3. **Positions from global integer cell indices** (`sample_coordinate`:
   `origin + pitch × ((32·key + local) + (sub + ½)/k)` and `vertex_coordinate`:
   `origin + pitch × (32·key + i)` with an `i64` global index), never from the chunk's own corner
   (`chunk_local_sample_coordinate` and `chunk_local_coordinate` are the wrong way, kept as
   controls). Neighbours then compute shared faces and vertices alike bit for bit
   (`neighbours_agree_on_shared_faces`). A lattice of a noise has a spacing of `2^k` metres
   (`spacing_log2`), so `x · 2⁻ᵏ` is exact.
4. **A new node declares its `range`, `slope` and forward rounding bound** (interval arithmetic,
   every sub-expression within ±`MAX_EXPRESSION_MAGNITUDE`, and a bound on the gradient's length):
   the layer's `cover` says Inside, Outside or Mixed from them, so a wrong bound is a wrong chunk.
   `an_expression_keeps_its_range_and_slope` samples both, with a control that a slope of a fifth
   of the bound is broken, and `generated_chunks_equal_the_raster_oracle` holds `Generator::chunk`
   bit for bit against `Generator::raster_chunk`.

## A new kind of node (`Expr`)

1. A variant of `Expr` in `crates/cav-core/src/recipe.rs`; documented, with units and the range
   it can take.
2. Its arm in `eval`, `range`, `slope`, `summary`, `check_tree`, `check_coordinates`, `write`
   (the canonical bytes `Recipe::hash` covers: a new tag byte, every number as its bits) and
   `Expr::read` (`Recipe::from_bytes`, checking bounds before reserving). The compiler finds each
   `match`.
3. The same variant in `ExprSpec` (`crates/cav-sim/src/world/recipe.rs`), both `From<&ExprSpec> for Expr`
   and `From<&Expr> for ExprSpec` (used when decoding `"CAVW"` saved worlds).
4. A test that holds its range and slope, and a line in `reference_recipe` if it should be held
   to the bit in the page (`reference_digest` then changes: pin the new value in
   `the_expression_digest_is_pinned` and say why in the slice notes).
5. **Bump `RECIPE_VERSION`** if any existing recipe makes a different chunk (it should not when a
   variant is only added).

## A new kind of layer (`Layer`)

The same steps, plus its `Solid` arms in `LayerSolid` (`bounds`, `contains`, a conservative
`cover`) and a case in `Recipe::validate`. A layer's `bounds` must hold every cell it fills (the
voxeliser skips pieces whose bounds do not reach the chunk).

## A new structure (`Structure`), and the structure fixtures

A **structure** is a fixed full-3D shape that no height field can hold (a bridge over its gap, an
arch, an overhang over a cave, a tree, a wall, a pole, a wire): `Layer::Structure { material,
kind, at }`, `at` the south-west-bottom corner of its box, the shape in its own frame
(`crates/cav-core/src/recipe/structures.rs`). It exists so that the level-of-detail work has
scenes whose gaps and thin parts are the thing to keep (`docs/research/lod-transitions.md` §11;
`LT-11`). To add one:

1. A variant of `Structure` with its `size`, `name` and `tag`/`from_tag` (the next tag byte: the tags
   are in the recipe's canonical bytes, so never reuse one), its arm in `contains` (the same
   rules as above: comparisons, `+ − × ÷ √`, `floor` and integer hashes; the source check scans the
   file) and its `boxes` (the collision boxes the walk camera's occupancy uses:
   `crates/cav-app/src/occupancy.rs`; they must hold all the matter and keep the gaps open).
2. The same variant in `StructureSpec` (`crates/cav-sim/src/world/recipe.rs`) and its two
   conversions; add it to `ALL_STRUCTURES` and to `plaza_layers` if it belongs in the row of the
   `thin3d` scene (`dev::thin3d`, then `CAV_WRITE_SCENES=1` and read the diff of
   `scenes/dev/thin3d.ron`).
3. A fixture in `Fixture::build` (`crates/cav-sim/src/world/structures.rs`): the feature that must
   stay present (its box and its thickness) and the gap that must stay open, if it has one; a row in
   `FRACTION` of `crates/cav-sim/src/world/structures/tests.rs` (the measured numbers of the
   fraction field per level, which a change of rule has to move knowingly) and its digest in
   `slow_the_fixtures_are_their_analytic_matter`.
4. `RECIPE_VERSION` does not change (a variant is only added); an existing structure's shape
   changing does change its chunks: bump it, and say so in the slice notes.

The fixtures measure `LT-11` on the CPU: `Fixture::level(rule, s)` draws the fixture at cells of
`s` finest cells by a [`Rule`] (height field, majority, any-cover, the fraction field) and reports the
two-sided `E` (whole, and the feature's own with the ground excluded), the share of the gap's air
kept, the feature's recall and the volume ratio; `Fixture::lt11(level, stored_e)` is the verdict
(gap kept at least 95 % **and** recall at least 0.5 or the node's stored `E` at least 0.8 of the
feature's thickness). **Read a green row with care.** For the pole, the wire and the wall the shape does not survive
the coarse levels (recall 0.00 to 0.10), and a node that drops one measures its own `E` about equal to
its thickness, which is at least 0.8 t by construction: those rows test that `E` is measured
honestly, not that the shape is kept, and the real test of them arrives with the stored `E`
field (`TASK-S25-58`). A green row is also only at the audit's alignment: the sweep over lifts
(`slow_the_alignment_sweep_is_recorded_for_every_structure`) pins what fails at the others.
`Structure::boxes` is a collision bound (the tree's crown is one box), not the shape.
A new coarse rule is held to it by passing its own drawn grid to
`Fixture::e`, `air_kept` and `recall`.

## What a change to a chunk costs

A change that makes any chunk come out differently bumps `RECIPE_VERSION` (recipes) and
`VOXELISER_VERSION` (`crates/cav-core/src/voxel/world.rs`; cached chunks are keyed by it). Never
regenerate a validation fixture to pass: list what moved in the slice notes (S25 §7.34 is the
example: `town`'s terrain replaced `f64::sin` with the portable sine).

## The web tier

`cargo xtask web` holds the page to the native numbers (`web_equivalence`): the recipe's
`reference_digest`, a digest of the chunks of `reference_recipe`, and `saved_world`'s `"CAVW"`
bytes and reloaded chunk digest. Add a new node to the reference recipe when it uses arithmetic the
others do not.
