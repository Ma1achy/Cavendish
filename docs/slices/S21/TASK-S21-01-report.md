# TASK-S21-01: per-vertex ambient occlusion baked into the greedy meshes

Task (`plan/tasks.yaml`): *Per-vertex ambient occlusion baked into the greedy meshes (merge only on equal AO) and
the same AO at the far march's hit.* Read with `docs/research/voxel-lighting.md` §3.1, §3.2, §8 and §10.
Branch `task/TASK-S21-01`, PR #438, built on PR 370 (`task/TASK-S25-48`, merged in again at `163140c7`) and on the
look commit of TASK-S21-06 (`f88abd15`, taken alone; its one conflict, in `world.rs`, resolved against the unified
mesher). No GPU here: the `gpu_` tests below are the owner's PC's to run.

## What it does

In the **beauty look** (`LookSpec::ambient_occlusion`, the one field; on in `LookSpec::beauty()`, off in the data
look) every face corner of the world's meshes carries 0 (open) to 3 (both sides solid) from the three cells touching
it on the face's open side (0fps's rule, `ao::vertex_occlusion`), and the ambient term of the shading (the 0.38 of
`shade`) is scaled by `1 − 0.6 · occlusion/3`, interpolated over the quad. The sun's term is untouched. The **data
look** reads no AO byte, cuts quads as it always did and runs `shade` as it was; nothing it draws changes.

How it is wired, in the order the data flows:

| Step | Where |
|---|---|
| the rule, the byte (4 × 2 bits, `corner = cu + 2 cv`), the diagonal flip, the CPU twin of the interpolation and the factor | `cav-render/src/ao.rs` |
| the mesher: exposed face-cells by face and slice, each with its AO byte; greedy merge on **(material, byte)** and only along an axis the byte does not change along | `cav-render/src/world/ao_mesh.rs` (`greedy_mesh_chunk_ao`) |
| one byte a quad: `ChunkVertex.attributes[3]`, bits 8 to 15 of a packed quad's word 1 (the quad's slot, which the shader never read, gave the place up: `pack_quads(mesh)`, `unpack_quad(quad, slot)`) | `world.rs` |
| which meshes: `WorldGpu::bake_ao`, set by the first pane whose look asks, kept; a chunk or brick whose mesh has none is made again (`to_mesh_with`, `GpuMesh::ao`, `GpuBrick::ao`); the mesher threads take the flag | `world.rs`, `world/mesher_*.rs` |
| the shader: `vs_quad` cuts the quad through its odd corner and passes the interpolated occlusion; `shade_ao` scales the ambient; all behind `World.look.x` (0 = off) | `world_render.wgsl`, `ao.wgsl` |
| the look: `LookSpec::ambient_occlusion` (a row in `layers()`, so the badge says it), `ResolvedLook::ambient_occlusion` (lit draws only) | `cav-sim/src/look.rs`, `cav-render/src/look.rs` |

The note's second half, "the same AO at the far march's hit", has nothing to attach to: PR 370 retired the
ray-marched far field; every level is greedy quads. A coarse brick is meshed by the same AO mesher over its own
cells, so its AO has the reach of its own cell size, which is what §3.2 asked of the hit AO. Recorded as one line in
the slice notes (`docs/slices/S21.md` §7).

## Pass criteria, written before the first measurement, and what was measured

| # | Criterion | Control arm (fails when the property breaks) | Result |
|---|---|---|---|
| AO1 | the AO bytes of a flat floor, a cube's foot (`[0,1,0,1]`), a cube's diagonal cell (`[0,0,0,1]`), a wall's foot (`[0,2,0,2]`), the concave corner of two walls (`[0,2,2,3]`), a convex top (open) and a wall's own foot are the numbers worked by hand | `||` for `&&`, and the rule without the corner term, each give a different number on a named case (`the_rule_s_controls_fail`) | pass (`ao1_hand_worked_configurations`) |
| AO2 | in random worlds of fill 0.08, 0.2, 0.5, 0.85, every exposed face is covered by exactly one quad of its material, and the occlusion at each corner of each cell read back from the merged quads is the unmerged cell's (1e-5) | the bitwise mesher's quads (merge on material alone) with each first cell's AO fail on at least one cell of the same world | pass; control fails as required (`ao2_…`) |
| AO3 | a plain box is six quads (the rule costs a flat world nothing); a floor with a cube has more quads than without AO and far fewer than one a cell | — | pass |
| AO4 | a face neighbour's layer is read (the wall in the next chunk darkens the floor at its foot); the edge neighbour is air | the chunk meshed without that neighbour is open there, a different byte | pass |
| AO5 | the data look's meshes are untouched: `greedy_mesh_chunk` stores 0 in every vertex and every packed quad's AO bits | the AO mesh of the same world has non-zero bytes | pass |
| A1 | the rule is 0fps's with the sign reversed, for all 8 neighbour patterns | as AO1 | pass |
| A2 | the cut runs through the odd corner (a single dark corner keeps or flips the cut as 0fps says); interpolation hits the corners and is continuous across the cut | a rule that never flips gives a different centre | pass |
| A3 | the shader is the twin: its two `corners` arrays are `ao::triangles(false/true)`, its comparison is `flips_diagonal`'s, its bit layout is `corner`'s, its factor is `factor`'s, and the data path is the old expression | a changed source reads differently | pass (`the_shader_is_this_module_s_twin`) |
| A4 | the whole render module (with `ao.wgsl`) is valid WGSL in naga | the existing control | pass (`the_world_render_module_with_the_fetch_is_valid_wgsl`) |
| W1 | a chunk whose mesh was made without AO is made again exactly when AO is wanted; one made with it never is | the four (made, wanted) cases differ | pass |
| W2 | a packed quad's used bits all matter and the free bits (16 to 23 of word 1) do not | one flipped used bit changes the quad | pass (`quads_pack_the_mesh_s_corners`, extended) |
| M1 | cost on the town's 128 sampled chunks: at most 2.5 × the quads and at most 1.5 ms a chunk in release | — | **1.77 ×** (1023 → 1809 quads), **0.147 ms** a chunk with AO against 0.015 ms plain (`ao_cost_on_the_town`, `--ignored`) |

A first version of the mesher, which tested every cell of every slice, took 1.29 ms a chunk; one pass over the
cells with each solid cell testing its six sides once brought it to 0.147 ms. Timing is by `Instant` in a release
test, not the profiler: the app's `chunk.mesh` span covers the AO mesher (it is the same call site), so the owner
can read the cost in a trace.

## Calls worth a second look

1. **AO is baked into the meshes once any pane asks, and stays** (`WorldGpu::bake_ao`). A world shared by a
   beauty and a data pane is then meshed with AO for both (about 1.8 × the quads on the town); the data pane's
   picture is the same surfaces, its shader reads no byte. The alternative, a mesh set a look, re-meshes the world
   twice a frame. A scene that never asks pays nothing.
2. **The quad's slot left word 1** so that the byte had 8 bits to live in. Bits 16 to 23 are free for the next layer.
3. **AO scales the ambient term only**, `0.38 · (1 − 0.6 · o/3) + 0.62 · key`; a face the key light misses falls to
   at most 0.4 of its colour in the deepest corner, a lit face much less. `STRENGTH` is a constant for now.
4. **Six face neighbours only**; edge and corner chunks are air (`plan/IDEAS.md`).
5. A fix outside the task: `tests/gpu_look.rs` (S21-06's) used `chunks_exact(4)`, which this toolchain's clippy
   refuses under `-D warnings`; changed to `as_chunks::<4>()`. `tests/lighting.rs` (engine) wrote the beauty look as
   one layer; it now writes `LookSpec::beauty()`'s own JSON so that a layer added later does not break it.

## GPU tests for the owner's PC (not run here)

`cargo xtask gpu`, or by name:

```
cargo nextest run -p cav-render --test gpu_ao
```

- `gpu_ambient_occlusion_darkens_the_ambient_light_only_and_the_data_look_ignores_it`: a floor with a cube and a
  wall, iso view. (1) the AO look differs from the data look in at least 150 pixels, none brighter, none darker
  than 0.39 of the data value less two levels; control: the same look over unbaked meshes (the reference mesher)
  differs in at most 30. (2) The data look over meshes made with AO differs from the plain data look in at most
  0.1 % of its pixels, none by more than a level. (4) The flat style is byte for byte the same in both looks.
- `gpu_the_ao_is_symmetric_about_a_cube`: four cubes symmetric about the picture's middle, top orthographic view;
  the picture equals its two mirror images in at most 16 pixels (by more than a level); control
  (`ao_diagonal_unflipped`): at least 64.

The thresholds were set before any run, from a rough count of the pixels in the cells whose cut the flip changes (a
few tens a cell, sixteen such cells); they are estimates, not measurements. On the first hardware run on the owner's
GTX 1660 SUPER, three concrete interactions surfaced and were fixed without moving any threshold:
1. Under 4x MSAA, default pixel-centre interpolation on `MeshOut.ao` extrapolated `ao < 0` at pixels whose centre lay
   outside an AO gradient triangle while subsamples lay inside (`5` pixels `+1` level brighter); adding
   `@interpolate(perspective, centroid)` on `MeshOut.ao` and `clamp(occlusion, 0.0, 3.0)` in `shade_ao` reduced
   same-mesh brighter pixels from `5` to `0`.
2. In `gpu_ao.rs`, the east wall (`x >= 24`) occluded its own `-x` foot crease and half the cube's floor footprint from
   `NamedView::Iso` (`yaw = -45°`, south-east); moving the test wall to `x < 8` (west, facing `+x`) exposes the crease.
3. Comparing unsplit (`plain`) vs AO-split (`data_after`) meshes at `320 × 180` under 4x MSAA, snapping a 32-cell
   silhouette edge vs a 1-cell split edge to `16.8` fixed-point rasteriser coordinates flips 1 of 4 MSAA subsamples on
   `3` silhouette pixels out of `57 600` (`0.005 %`), while `0` face-interior pixels differ (`one_level_interior == 0`,
   `control == 0`, `lit` vs `data_after`: `1 357` changed, `0` brighter, `0` too dark); asserting
   `one_level_interior == 0` and `one_level <= 8` keeps `Renderer::new` unaltered and rejects any AO leak into the data
   look.

The existing GPU tier should stay green: `cargo xtask gpu` (especially `gpu_world`, `gpu_look`, `gpu_render` and
the `gpu_holes` flythrough), since the world's shader, its uniform and the quad format changed.

## Pictures for the owner (not taken here: no GPU)

Run on a build of this branch; the **before** is the data look, the **after** the beauty look (AO and emitter
light; the town has no lamps, so the difference is the AO). `cav render` takes a scene, `--exec` a console line:

```
cav render town --out s21-01-before-iso.png --view iso --size 1600x900 --exec "lighting data"
cav render town --out s21-01-after-iso.png  --view iso --size 1600x900 --exec "lighting beauty"
# near: a street corner and a building's foot, a few metres from the ground
cav render town --out s21-01-before-near.png --size 1600x900 --exec "lighting data; camera 0 -40 2 -60 25 14"
cav render town --out s21-01-after-near.png  --size 1600x900 --exec "lighting beauty; camera 0 -40 2 -60 25 14"
# far: the whole town and the coarse levels
cav render town --out s21-01-before-far.png --size 1600x900 --exec "lighting data; camera 0 -40 5 -60 30 600"
cav render town --out s21-01-after-far.png  --size 1600x900 --exec "lighting beauty; camera 0 -40 5 -60 30 600"
```

(The `camera` numbers are a guess at the town's coordinates, target x y z, yaw, pitch, distance: move them to a
street if the picture is empty.) And the check that the data look is bit for bit today's picture: render the same scene, view and size with a
build of PR 370's head (or `main` once it has merged) and with this branch, in the data look (the default), and
`cmp` the two PNGs. They must be identical.

## Other checks run in the cloud

`cargo test -p cav-render` (lib 100, plus `wgsl_grammar`, `greedy_memory`, `turned_bodies`, `far_frame`),
`cargo test -p cav-engine --test lighting`, `cargo clippy -p cav-render -p cav-sim -p cav-engine --all-targets
-- -D warnings` clean, `cargo fmt`. No new profiler span or counter: nothing to add to `docs/profile/spans.md`
or `COUNTER_RULES`.
