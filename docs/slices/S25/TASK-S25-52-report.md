# TASK-S25-52 report: `0`-ULP bit-identical `Summary` SIMD/unroll and old∪new AABB `Octree::update_with`

Branch `task/TASK-S25-52`. Notes: `docs/slices/S25.md` §7.41 (design: `docs/research/world-lod-and-town.md`
§§4.3, 6, exits `WL-O3` and `WL-O4`). Row `20ad`.

## What was built

| Part | Where |
|---|---|
| `const SQRT_3: f64` (`to_bits() == 3f64.sqrt().to_bits()`), 4-lane `[f64; 4]` `axis_means_split` & `axis_even_means` skipping all 90 zero-weight odd `MEAN_TERMS` (`n = 7..15`), unrolled `even_powers_from` & `add_fourth_and_fifth`, and two `[f64; 4]::map(f64::sqrt)` Cauchy–Schwarz root batches in `Summary::add_cube` (`#![forbid(unsafe_code)]`, zero external deps) | `crates/cav-core/src/voxel/summary.rs` |
| `const CHOOSE` in `Summary::carried` (eliminating 1,088 runtime `f64` divisions per node) and compile-time `FIFTH_SHIFT_TERMS` (`21 × 31`) + `neg_step_products` (`55` sorted products of `−δ`) in `Summary::shifted` | `crates/cav-core/src/voxel/summary.rs` |
| `chunk_keys_within` (exact integer level-0 chunk-span intersection with `world.extent()`, `top <= 1` cap on `<= 256`-chunk regions), `dirty: Option<&[Aabb]>` scoping in `Octree::update_with`, LCS precedence-preserving `WorldKeys::dirty_regions` in `WorldStore::octree_of` & `edited_from`, and `World::reaches_calls` counter on `World::counting` | `crates/cav-sim/src/world/octree.rs`, `store.rs`, `world.rs` |
| `WL-O3` and `WL-O4` bit-identity, `reaches`-cap, global-fallback, release microbenchmark (`add_cube_measured`), and paired control tests; `s.fourth`, `s.fifth`, and `s.kept` added to `Octree` bit-equality digests | `crates/cav-core/src/voxel/summary/tests.rs`, `crates/cav-sim/src/world/octree/{edit_tests.rs, tests.rs}` |
| Slice record, architecture rows, retired `IDEAS.md` item, and `quick` floor (`1266 → 1269`) | `docs/slices/S25.md`, `docs/ARCHITECTURE.md`, `plan/IDEAS.md`, `xtask/floors.txt` |

## Criteria (written first) and measurements on this PC

### `WL-O3` — `0`-ULP Bit-Identical `Summary` Optimisation

Release microbenchmark (`cargo test --release -p cav-core voxel::summary::tests::add_cube_measured -- --ignored --nocapture`, `1,000,000` cubes / `100,000` shifts):

| Benchmark / Check | Before / Scalar Ref | After (`TASK-S25-52`) | Speedup / Delta | Criterion | Pass |
|---|---:|---:|---:|---|---|
| `Summary::of_cubes` (`add_cube`) paired scalar ref | `315.9 ns/cube` (`531.4 ns` cold pre-task) | **`96.1 ns/cube`** | **`3.29×`** (`5.53×` vs cold) | `>= 1.8×`, `0` ULP | **yes** |
| `cube_even_powers` (`axis_even_means` + `even_powers_from`) | `264.0 ns/cube` | **`75.8 ns/cube`** | **`3.48×`** | `0` ULP | **yes** |
| `Summary::shifted` (`CHOOSE` + `FIFTH_SHIFT_TERMS`) | `5,630.5 ns/node` | **`858.9 ns/node`** | **`6.56×`** | `> 1.2×` control, `0` ULP | **yes** |
| `short_scenes_keep_their_bits` (`c1-s6.txt`, 28 scenes) | `18` bit-exact, `10` bounded | `18` bit-exact, `10` bounded | **`0` ULP** | `0`-ULP bit-identical | **yes** |
| `wl_o3_constants_and_summary_are_zero_ulp_bit_identical` | — | `0` bits differ across multi-material, signed, `side = 0`, `mass = 0`, `±0.0` | **`0` ULP** | `0`-ULP bit-identical | **yes** |

**Controls (`WL-O3`):**
- **(a1) Reassociation:** replacing `5.0 * d2 * h2 / 6.0` with `d2 * (5.0 * h2 / 6.0)` or `(5.0 / 6.0) * d2 * h2` flips `Summary::of_cubes` `absolute[4]` bits (`wl_o3_constants_and_summary_are_zero_ulp_bit_identical`) and `Octree` summary bits (`wl_o3_reassociation_and_translated_cache_controls_flip_world_bits`).
- **(a2) Translated `Summary` cache:** translating a cached `Summary` via `shifted(centre)` instead of summarising directly about `centre` flips `Summary` bits, `Octree` bits, and far-tower cut/ledger bits.
- **(b) Un-optimised scalar reference:** scalar `reference_of_cubes` and `reference_shifted` (`binomial` divisions + `1..32` mask loop) miss throughput by `3.29×` and `6.56×` in `--release`.

### `WL-O4` — Old ∪ New AABB-Scoped `Octree::update_with`

Measured `World::reaches_calls()` on `town` (full-world `chunk_keys` = **`8,368`** `reaches` calls):

| Edit on `town` | `world.reaches` calls | Reduction vs full `chunk_keys` (`8,368`) | `searched == chunk_keys` | `Octree` `0`-ULP vs `Octree::build` | Control (a): post-edit AABB alone |
|---|---:|---:|---|---|---|
| `add-2m` (inserted at index `0` ahead of `ground`) | **`2`** | `4,184×` (`<= 256`) | exact | exact | — |
| `delete-2m` | **`2`** | `4,184×` (`<= 256`) | exact | exact | stale keys & nodes (**fails**) |
| `move-2m` (`+2.4 m` across chunk boundary) | **`5`** | `1,674×` (`<= 256`) | exact | exact | stale keys & nodes (**fails**) |
| `move-far` (`85 m` diagonal move across `town`) | **`6`** | `1,395×` (`<= 256`) | exact | exact | stale keys & nodes (**fails**) |
| `shrink-2m` (`3.6 m → 2.0 m` across chunk boundary) | **`5`** | `1,674×` (`<= 256`) | exact | exact | stale keys & nodes (**fails**) |
| `grow-2m` (`0.8 m → 2.0 m`) | **`2`** | `4,184×` (`<= 256`) | exact | exact | — |
| `move-building-3` (`14 × 15 × 11 m` moved `2.3 m`) | **`222`** | `37.7×` (`<= 256`) | exact | exact | stale keys & nodes (**fails**) |
| Control (b): unscoped `dirty = None` (`chunk_keys`) | **`8,368`** | `1.0×` (`32.7× > 256`) | exact | exact | exceeds `256` by **`32.7×` (`> 20×`)** |

- `E2` (`the_octree_after_an_edit_is_a_fresh_build` on `world-box`, 64 edits, and `slow_the_octree_after_an_edit_is_a_fresh_build_on_town` on `town`, 64 edits) and global fallbacks (`pitch` doubled, all material densities scaled) pass **100 % bit-for-bit**.

## Honest notes
1. **Why `[f64; 4]::map(f64::sqrt)` instead of `std::arch` intrinsics:** `[workspace.lints.rust]` sets `unsafe_code = "forbid"` and `cav-core` allows no external dependencies. In Rust, `f64::sqrt` lowers to pure `@llvm.sqrt.f64`, which LLVM's SLP vectoriser lowers on `[f64; 4]` chunks directly to hardware IEEE-754 `< 0.5`-ULP `sqrtpd`/`vsqrtpd` (`x86_64`), `fsqrt` (`aarch64`), and `f64x2.sqrt` (`wasm32 +simd128`) with zero `unsafe` and exact `0`-ULP agreement across native and `wasm32`.
2. **LCS precedence diffing in `WorldKeys::dirty_regions`:** `dev::town()` places `ground` (`Terrain` spanning the whole `200 m × 200 m` world) last in `world.pieces` and inserts buildings at index `0`. Diffing `pieces` by longest common subsequence rather than positional index ensures inserting or deleting a piece at index `0` marks only that piece's AABB (`2` `reaches` calls) rather than shifting `ground` into the dirty set (`8,368` calls), while still catching relative precedence swaps where two pieces overlap.
3. **Wall-clock gating:** Release timing assertions live in the `#[ignore]` `add_cube_measured` benchmark (and opt-in `CAV_PERF_STRICT=1` in release) so `cargo xtask quick` stays deterministic under parallel CPU load.

## Verification commands run
- `cargo xtask quick` (`1,232` quick tests, style check, pyright, clippy, workspace checks)
- `cargo nextest run -p cav-sim --lib slow_the_octree_after_an_edit_is_a_fresh_build_on_town`
- `cargo test --release -p cav-core voxel::summary::tests::add_cube_measured -- --ignored --nocapture`
- `cargo check --target wasm32-unknown-unknown -p cav-core -p cav-sim`
