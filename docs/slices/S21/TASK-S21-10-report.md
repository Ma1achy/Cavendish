# TASK-S21-10: the light volume on the GPU

Built in a cloud session with **no GPU**: the shaders are validated as WGSL on the CPU (naga) and their f32 twin
is held to the reference; the four `gpu_light` tests and the pictures below have **not been run**.

## What was built

- `cav-sim/src/world/light/flat.rs`: `LightScene::flatten()` makes the emitter tree flat words (`FlatLight`: 64 words
  a node, children contiguous, leaf groups of at most four faces with a face list) and `FlatLight::ambient_cube`
  is the f32 twin of the shader.
- `cav-render/src/light_volume.wgsl`: the compute fill, one invocation a cell (workgroups of 4³). `light_volume.rs`:
  `Clipmap` (three levels of 64³ cells of 2, 4, 8 voxels, snapped to whole cells, toroidal storage,
  `Box3::minus` for the entering slabs, a budgeted plan coarsest first) and `LightVolume` (the host).
- `cav-render/src/light_fetch.wgsl`: the fetch, bind group 1 of the world's render pipelines
  (`WorldPipelines::light_layout`, `WorldGpu::set_light`; a dummy group with `on = 0` when there is no light).
  The world's near meshes and the far march both call it through `shade_lit`.
- Counters `light.volume_fills`, `light.volume_cells` (`docs/profile/spans.md`, `COUNTER_RULES`, scanned count 41).
  No span: the fill is GPU work, a counter is the right measure.

Memory: three levels of 64 × 64 × 384 texels at 8 bytes = 37.7 MB of texture, in the GPU ledger as `Other`.

## Criteria (written before measuring) and results

| Criterion | Result | Control (fails when the property is broken) |
|---|---|---|
| Every cell within 2⁻¹⁰ relative of the CPU reference | CPU twin: largest relative error **1.1e-6**, the cut agrees at 100 % of 3000 points. GPU: `gpu_the_volume_is_the_cpu_reference_…` (not run) | a wrong cosine on one face (+x normal turned 30° to +y) fails |
| A cell's bytes identical after scrolling out and in | CPU: same bits, each cell computed once. GPU: `gpu_scrolling_…` (not run) | unsnapped volume fails; per-frame dither fails |
| 60 frames at a fixed camera identical | CPU: nothing planned after the first drain. GPU: `gpu_sixty_frames_…` (not run) | the dither fault changes the bytes |
| Seam step ≤ 2 % | **0.89 %** (lamp 3.2 m from the path), **0.37 %** (5 m) | a hard level switch steps **43 %** and **21 %** |
| WGSL valid, world module with the fetch valid | pass (naga) | a call to a missing function is refused |
| Light off: the picture is what it was | by construction (`on = 0`, `shade_lit` returns `shade`); to be confirmed by the existing gpu tests | — |

## Calls worth a second look (deviations)

1. **Unshadowed.** S21-03's occupancy volume is not merged. The fill matches the reference with `shadows: false`
   (the cut's decisions mirrored); a solid bit buffer stands in for the occupancy. Shadows are in `plan/IDEAS.md`.
2. **Masked fetch, not a stored dilation.** The note's dilated solid fill is done at fetch time: solid texels'
   weights are left out of the trilinear mix and the rest renormalised (alpha is the solid flag). Same effect near
   a wall, nothing stored, no second pass.
3. **The seam bound has a range.** At 1.8 m from the lamp (under 5 level-0 cells) the extra step is **4.3 %**,
   over the 2 %; the stated bound holds for a lamp at least five level-0 cells from the path. A hard switch is
   10 to 20 times worse everywhere.
4. **f32 positions**, metres from the grid origin: exact to 2⁻¹⁰ within a few kilometres of it, not beyond.
5. **Decision flips.** The cut's gate is decided in f32 on the GPU and f64 in the reference; a cell at a gate's
   boundary may flip. None seen on the CPU (the twin agrees at every sampled point); the GPU test would show one as
   an error over 2⁻¹⁰ and the answer is to widen the gate by an ulp-scale margin, never the tolerance.
6. The level blend ramps from 26.25 to 30 cells (the outer eighth of `RAMP_END` = 30 cells); the outermost level fades to zero.

## Checks run

`cargo test -p cav-sim --lib world::light` (the flat and twin tests included), `cargo test -p cav-render --lib`
(73 pass, the seven light-volume tests among them), `cargo test -p cav prof` for the counter scan, `cargo fmt`,
clippy on the touched crates. The slow memtest is run last (see the PR).

## For the coordinator on the owner's PC

Run, on a GPU:

1. `cargo xtask gpu` (the tier is the `gpu_` in a test's name; `cargo nextest run -p cav-render --test gpu_light` for these alone): `gpu_the_volume_is_the_cpu_reference_within_two_to_the_minus_ten`,
   `gpu_scrolling_gives_a_cell_the_same_bytes_whichever_way_it_came`, `gpu_sixty_frames_at_a_fixed_camera_are_identical`,
   `gpu_the_fetch_is_its_rust_twin`. If the first fails, report the worst cell, its level and face.
2. The world pipelines' layout gained bind group 1, so run the existing world tiers as a regression: `gpu_world`,
   `gpu_glow`, `gpu_draw`, `gpu_far`, `gpu_memory_ledger`; with no light set they should be unchanged.
3. Pictures: a world with an emitter, lit and unlit (the light volume off and on), near and far, and one across a
   level seam. Nothing in the app switches the volume on yet (S21-11), so the picture needs a test harness that
   calls `LightVolume::update`, `fill`, `set_fetch` and `WorldGpu::set_light`.

## Review fixes (PR 417)

- IMPORTANT 1 (the pending-cell drop had no failing test): `a_partial_drain_never_computes_a_cell_that_left_its_box`
  plans once a frame with a 10-cell budget, jumps every fifth frame, and asserts that no planned cell is outside its
  level's box and that every texel holds its own cell after the final drain. Control: `Clipmap::keep_left`
  (a test control, off in the app) keeps the pending cells that left, and the same walk then plans cells outside.
  Replacing the `filter_map` in `plan` by `pending.clone()` makes the first assertion fail (checked).
- Nits fixed: the recipe's `update` signature, the "outer eighth" wording, the stale `drop_left` comment.
- Unrelated to this task: the `lod.cut` row removal in `spans.md` (the span became the counter `lod.cuts`).
- Minor findings 1 to 6 are carried as stated: the seam at under 5 cells from a path stays a named item for the
  next light task, stale cells while a fill is pending belong to S21-11, and the GPU tests prove what the twin
  cannot (the tolerance there has an absolute floor of 1e-4 of the peak, as the test headers say).
