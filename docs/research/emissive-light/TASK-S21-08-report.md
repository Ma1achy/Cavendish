# TASK-S21-08: emitter summaries on the world octree: report

Branch `task/TASK-S21-08`; 7 December 2026; CPU only (no GPU was used or needed). Design:
`docs/research/emissive-light.md` §4.1 and §5; criteria: §8, T7 and T12.

## What was built

- `crates/cav-core/src/voxel/emitter.rs`: `EmitterSummary` (seven RGB fluxes as `u128`; per colour three `i128`
  first moments and one 256-bit `U256` second moment of flux about the node's corner, in half-voxels; the integer
  box of the faces as the reach), `U256`, `Emission`, `Lobe`, `EmitterError` (`FluxOverflow`,
  `FirstMomentOverflow`, `SecondMomentOverflow`, `OffsetOutOfRange`, `BadRadiance`, each named in its message),
  `shifted` (a child into its parent, exact), `centroid`, `spread` (`A₂`, exact in integers), `reach_about`,
  and the coarse-draw radiance (`coarse_face_radiance`, `coarse_volume_radiance`: flux over `2^16 · 4^k`).
- `crates/cav-sim/src/world/emitters.rs`: `EmitterTree` (the sidecar: a sparse map a level, keyed by the
  octree's `NodeKey`), `EmitterField` (what the world emits and what is solid), `WorldEmitters` (a world's
  chunks as a field, given an `Emission` by world material), `build`, `for_octree`, `from_chunks`, `update`
  (the chunks of a changed cell **and its six neighbours**, then their ancestors only), `update_chunks`,
  `level_flux`, `coarse_glow`.
- Docs: `docs/ARCHITECTURE.md` (a row and the `cav-sim` row), `docs/extending/a-material.md` (a section),
  `docs/research/emissive-light.md` §7 item 6, `plan/REBUILD.md` S21 row. 
- Nothing is in a scene spec: the tree is held beside the octree, so a scene without emitters costs nothing and
  the undo snapshots do not grow. `slow_the_undo_history_is_bounded_by_bytes` (1000 bodies, 1000 towers) passes.

## Criteria (written in the test files' headers before the first run) and results

| Criterion | Result | Control arm (fails the same test) |
|---|---|---|
| Merged equals unmerged bit for bit over 100 random orders | pass: 300 random faces, 100 shuffles, and 500 faces in 100 random groupings (`the_sum_is_the_same_bytes_in_any_order`, `any_grouping_of_partial_sums_is_the_same_bytes`); the tree over 216 chunks in 100 shuffled chunk lists | an averaging summary (normalised centroid, weighted-average merge) and an `f32` summary each differ between orders: confirmed (the same test asserts it); an `f32` sum of the chunks' first moments differs over 100 orders at tree level |
| On 1, 2 and 6 threads | pass (`the_tree_is_the_same_bytes_in_any_order_and_on_any_thread_count`) | — (the order controls above can fail) |
| Every node equals the sum of the faces in its box, by a separate brute-force enumeration | pass, all nodes of all four levels (`every_node_is_the_sum_of_the_faces_in_its_box`) | — |
| Flux conserved exactly through every level | pass: every lobe and colour summed over each level equals the leaf sum, which equals the brute-force total (`flux_is_conserved_through_every_level`); a coarse node's drawn face times its area equals its eight children's, exactly | any-cover (the brightest child's radiance) inflates a node's power by **4.00** at worst over 324 node-lobe pairs (asserted > 1.4) |
| A total past the range is refused with a named error | pass: `FluxOverflow` (a lobe at `u128::MAX` plus one unit in another lobe of the same colour), `FirstMomentOverflow` (`i128::MAX`), `SecondMomentOverflow` (`2^256 − 1`), at summary and tree level | a wrapping add accepts the same sum: `u128::MAX.wrapping_add(1) == 0`, all the light lost |
| Edits update the path and the six neighbours; equal to a fresh build | pass: 100 random edits (place, remove, recolour a lamp; place or remove a block; half pressed against lamps on chunk borders), the updated tree equals a fresh build every step; chunks re-summarised 154 in 100 edits (at most 7 each) of 216 in the world | an update that dirties only the changed cell's own chunk goes stale in **55 of 100** steps; a tree never updated differs in **97 of 100**; a lamp covered across a chunk border stays lit under the control (`covering_a_lamp_across_a_chunk_border_needs_the_neighbours`) |
| Spread is exact | pass: equals brute force to 1e-12 relative on 20 random nodes, and exactly for a node 2⁴⁰ half-voxels from its corner | the textbook `S₂ − |M₁|²/Φ` in `f64` gives **0** against 4888.9 there |
| Real world | pass: on a two-material box world (896 glowing cells) the tree's per-lobe face counts equal an independent count of exposed faces; the glowing slab sits on stone, so it has no -z face; same bytes on 1 and 2 threads (`the_trees_faces_on_a_real_world_are_the_exposed_faces_of_the_glowing_material`) | — |

Not claimed: the any-cover factor 1.4 to 1.7 of the note's toy was not reproduced as such (it depends on the
scene; 4.00 is the worst here). No speed claim is made, so no profiler measurement: the update's work is
reported as chunks re-summarised (counters `emitters.chunks_made`, `emitters.ancestors_summed`, spans
`emitters.build` and `emitters.update`).

## Calls made (worth a second look)

1. **One moment set per colour channel**, not one for the node (the note said "colour channels are summed
   independently"; a red and a blue lamp have different centroids and the gate must hold in each).
2. **Reach = the integer box of the face centres**, widened one half-voxel at use, not a float distance from the
   centroid: order-independent bit for bit. It is a bound, a little larger than the true reach.
3. Positions are half-voxels from the corner and non-negative; `shifted` refuses a negative offset.
4. **A `Volume` cell's isotropic flux is six times a face's.**
5. **Channel cap 1.5·10⁵** (`MAX_CHANNEL_RADIANCE`): a pure-blue hue at radiance 10⁴ needs 1.39·10⁵. The ranges
   of §4.1 move by under four bits and still fit `u128`/`i128`/256 bits.
6. A face is covered when the cell in front is solid (a glowing cell is solid); a partly filled cell counts as
   solid in `WorldEmitters`.
7. The tree has the octree's top level (`for_octree`), but is a separate sparse map, not fields on `OctNode`
   (360 bytes a node already; most nodes have no light). S21-07's `glow` is not on `main`, so
   `WorldEmitters` takes the per-material `Emission`s from its caller.
8. Not done here (by the brief's split): the light evaluator and the gate cut (S21-09), saving the sidecar in the
   S25 chunk format (S21-12/13 own streaming), and the GPU.

## Checks run

`cargo test -p cav-core --lib emitter` (13) and `cargo test -p cav-sim --lib world::emitters` (9) pass;
`cargo clippy -p cav-core -p cav-sim --all-targets -- -D warnings` and `cargo fmt` are clean;
`cargo nextest run -p cav-core -p cav-sim` (not `gpu_`/`slow_`): 750 of 756 pass; the six failures
(`the_linear_kernel_s_far_slope`, `validation_c3b_s_far_cells_are_within_their_terms`,
`validation_c3b_s_ledger_is_not_vacuous`, `the_s1_scene_files_are_their_builders`,
`folders_save_and_cost_nothing_unused`, `short_scenes_keep_their_bits`) **fail identically on `origin/main`
(`ea02708`)** in this Linux container (platform `sin`/`cos`, as the brief warned), pre-existing and untouched.
`cargo xtask quick` cannot complete here: clippy of the whole workspace stops at `winit` ("platform not
supported") and pyright at four numpy-typing errors in `python/tests/test_figures.py`, both with no relation
to this change. `the_recipes_name_things_that_exist` passes. The slow memtest passes.

## For the coordinator on the owner's PC

No gpu-tier test and no picture is needed for this task: it is CPU only and nothing reads the tree yet. Please
run `cargo xtask quick` and `cargo xtask oracle` as usual (the whole-workspace clippy could not run here).
