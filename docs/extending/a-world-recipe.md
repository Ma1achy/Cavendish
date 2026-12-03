# Adding a layer, an expression or a noise to a world recipe

**Example to read:** `cav_core::recipe` (`crates/cav-core/src/recipe.rs`): `Layer::HeightField`,
`Expr::Value` and `Expr::Sines`; the file form is `crates/cav-sim/src/world/recipe.rs`; the tests
that hold it are `crates/cav-core/src/recipe/tests.rs` and `crates/cav-sim/src/world/tests/recipe.rs`.
The design is `docs/research/worlds.md` §1 (the recipe), §2 (determinism) and §4 (seams); the
slice rows are K4 and X7 of `docs/slices/S25.md`.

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
2. **Only exactly rounded operations**: `+ − × ÷ √`, `floor`, `abs`, `min`, `max`, integer
   arithmetic, and the portable sine of turns (`cav_core::trig::sin_turns`). **No platform
   transcendental**: `sin cos tan asin acos atan atan2 sinh cosh tanh exp exp2 ln log log2 log10
   powf powi hypot cbrt` (`BANNED_CALLS`), whose last bits Rust documents as able to differ by
   platform and version. `generators_call_no_transcendentals` reads the sources of `recipe.rs`,
   the noise and hash part of `density.rs` and `trig.rs` and refuses any. A power of two is
   `exp2i` (built from the exponent bits), not `powi`.
3. **Positions from integer cell indices** (`vertex_coordinate`: `origin + pitch × (32·key + i)`
   with an `i64` index), never from the chunk's own corner (`chunk_local_coordinate` is the wrong
   way, kept as a control). Neighbours then compute a shared vertex alike
   (`neighbours_agree_on_shared_faces`). A lattice of a noise has a spacing of `2^k` metres
   (`spacing_log2`), so `x · 2⁻ᵏ` is exact.
4. **A new node declares its `range` and `slope`** (interval arithmetic and a bound on the
   gradient's length): the layer's `cover` says Inside, Outside or Mixed from them, so a wrong
   bound is a wrong chunk. `an_expression_keeps_its_range_and_slope` samples both, with a control
   that a slope of a fifth of the bound is broken.

## A new kind of node (`Expr`)

1. A variant of `Expr` in `crates/cav-core/src/recipe.rs`; documented, with units and the range
   it can take.
2. Its arm in `eval`, `range`, `slope`, `size`, `validate_at` and `write` (the canonical bytes
   `Recipe::hash` covers: a new tag byte, every number as its bits). The compiler finds each
   `match`.
3. The same variant in `ExprSpec` (`crates/cav-sim/src/world/recipe.rs`) and its `From` arm.
4. A test that holds its range and slope, and a line in `reference_recipe` if it should be held
   to the bit in the page (`reference_digest` then changes: pin the new value in
   `the_expression_digest_is_pinned` and say why in the slice notes).
5. **Bump `RECIPE_VERSION`** if any existing recipe makes a different chunk (it should not when a
   variant is only added).

## A new kind of layer (`Layer`)

The same steps, plus its `Solid` arms in `LayerSolid` (`bounds`, `contains`, a conservative
`cover`) and a case in `Recipe::validate`. A layer's `bounds` must hold every cell it fills (the
voxeliser skips pieces whose bounds do not reach the chunk).

## What a change to a chunk costs

A change that makes any chunk come out differently bumps `RECIPE_VERSION` (recipes) and
`VOXELISER_VERSION` (`crates/cav-core/src/voxel/world.rs`; cached chunks are keyed by it). Never
regenerate a validation fixture to pass: list what moved in the slice notes (S25 §7.31 is the
example: `town`'s terrain moved when its `f64::sin` became the portable one).

## The web tier

`cargo xtask web` holds the page to the native numbers (`web_equivalence`): the recipe's
`reference_digest` and a digest of the chunks of `reference_recipe`. Add a new node to the
reference recipe when it uses arithmetic the others do not.
