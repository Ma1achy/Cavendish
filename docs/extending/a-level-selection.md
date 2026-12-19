# A level selection rule

**Example to read:** `lt1_b_a_hover_across_a_switch_changes_nothing` in
`crates/cav-sim/src/world/cut/tests.rs`.

Use this to change how the world picks which bricks to draw (the cut of `crates/cav-sim/src/world/cut.rs`),
to give it a new source of `E`, or to add a criterion. Design: `docs/research/lod-transitions.md` §5.1, §10.

1. **What the rule reads.** A `CutSource` answers, per node `(level, key)`, `NodeInfo`: empty or
   not, `E` in 1/256 finest cells (`to_error_units`, rounded **up**) and a cost, plus optional
   separate `CutSource::geom_error` (`CoarseError::geom_total`) and `CutSource::app_error`
   (`CoarseError::app_total`). `E` must be monotone (a parent's at least each child's):
   `CoarseError::total`, `geom_total()`, and `app_total()` all are; `WorldCut` adapts a `World`. A
   test source is a few lines (`Solid`, `Slab` in the tests).
2. **What the rule decides.** `select()` and `select_with_app()` take a `View` (`View::perspective`
   or `View::orthographic`: an eye, `s`, `κ`, `τ`), the last frame's `CutState`, an optional
   `Budget` and `CutOptions { balance, hysteresis }`, and return a `Cut` (or `AppCut`): the drawn
   nodes (a partition, ascending), the cost, the reported `tau_eff_milli` (and `tau_app_eff_milli`,
   degrading appearance `1 -> 2 px` before geometry when the budget binds), and whether the budget
   set it. Feed `Cut::state()` back next frame; a cut with no state is the rule alone.
   `LodSpec::cut_tau_px` resolves the default `1.0 px` cut threshold on legacy scenes while
   honouring `cut_error_px` or non-4.0 `error_px` overrides.
3. **Keep it integer.** The decision `(κ E s)² > (16 τ d)²` and every set are integers and
   `BTreeSet`s: no `sin`, `ln`, `atan2`, no hash order, no float in a comparison. A float in the
   deciding path fails the golden swap log on another platform (`an_f32_cut_differs_from_the_integer_one_far_from_the_origin`
   shows what a float build does). The only floats are the conversions at the edge (`View::perspective`,
   `to_error_units`).
4. **A criterion** is a function of a flight or an eye and a count, written in the head of the
   test **before** it is measured, with the control arm that must fail it (the raw rule, balance off,
   cutting the farthest nodes, an `E` from the cell size alone). Use `SwapLog` for swaps and
   `partition_defects` for holes.
5. **The golden swap log** (`crates/cav-sim/tests/golden/lod_cut_swaps.txt`) is a function of the
   rule. If a change to the rule moves it, say why in the slice notes and rewrite it once, by
   hand, from the new run: never to make a failing run pass.
6. Update `docs/ARCHITECTURE.md`'s row and the slice notes.

## Drawing a chosen brick as a smooth surface (`TASK-S25-57`)

The cut says *which* bricks; the mesher says *how* a coarse one is drawn
(`crates/cav-core/src/voxel/coarse/mesh.rs`). To change the surface:

1. **Mesh with the neighbours.** `Mesher::mesh(&Neighbourhood, colours)` reads a 36³ window of the
   brick and its 26 neighbours; an absent neighbour is air, so a brick drawn alone is open at its face.
   `World::coarse_surface` makes the neighbours; `coarse_surface_linked` adds the parent's mesh for
   each vertex's parent position, normal and colour.
2. **Use only `+ − × ÷ √`** (no `sin`, `cos`, `ln`, `atan2`) so the bits are the same on every platform.
   `the_same_brick_gives_the_same_bits_whatever_the_mesher_made_before` guards scratch reuse.
3. **A criterion** (`LT-4`, `LT-5`, `LT-11`) is written in the test's head before it is measured and
   has a control arm: cubic faces for terraces, the cells' draw for box volume, a height field or a
   deleted feature for `LT-11` (`cav-sim/src/world/structures/surface.rs` rasterises the mesh back to
   the fixtures' finest cells).
4. **Geomorph and watertight seams (`TASK-S25-59`).** `World::build_linked_surface_with`
   (`crates/cav-sim/src/world/coarse.rs`, shared by `CoarseSurfaceMemo` and `cav-engine`'s
   `SharedCoarseMemo`) links every coarse vertex across all `2³` overlapping parent bricks
   (`SurfaceMesh::link_parents_with_errors`, recording per-vertex `morph_end_cells = 1.25 * min E_cut(P) / cell_k`
   so `[0.75 b(v), b(v)]` reaches `m == 1` at both approach and coarsen swaps), builds 2D-projected
   Newell ear-clipped `2:1` boundary `coarse_stitches` (`SurfaceMesh::build_coarse_stitches`, plus
   staircase corner-bridge triangles in `SurfaceMesh::active_indices_with_pins` where finer-first
   pinning holds vertices shared with a finer neighbour at `m = 0`) and matter-clamped inward
   `L1 -> L0` `finer_skirts` (`SurfaceMesh::build_finer_skirts`), removes `< 1e-4 cell²` slivers,
   and packs `11` `u32` words (`44 B`) per vertex in `SurfaceArena` (`SurfaceMesh::pack_gpu`; `12`
   words / `48 B` on `per_chunk_draw`; `9` words in `SurfaceMesh::pack`) with exact upper-face
   `hi_pad` anchoring (`0` ULP across shared `1:1` brick faces). `Seams::Dither` (`seams dither`,
   default) enables CDLOD geomorph; `Seams::Off` (`seams off`) sets `morph_scale = 0`. On the GPU
   (`crates/cav-render/src/world.rs`, `crates/cav-render/src/world_render.wgsl`), `WorldGpu`
   buddy-allocates `surface_verts` and `surface_indices` storage buffers, computes 27-neighbour
   coarser/finer pinning bitmasks (`surface_neighbour_masks`), expands `world_cull.wgsl` coarse
   bounds by `4 · cell`, and draws smooth surfaces opaque via `vs_surface` / `vs_surface_chunk` and
   `fs_surface` using exclusively `+ - * / sqrt min max` (`morph_range_for_end_cells`,
   `morph_factor_for_end_cells`, `morph_factor_pinned`, `View::morph_scale_f32`), morphed octahedral
   normals, morphed linear colours, morphed dual-cell fractional `shade_ao`, `surface_voxel_colour`,
   `@group(1)` emitter light, and `@group(2)` aerial perspective. All world `discard` statements,
   the seams' band pass, and stencil level-selection logic are retired (`LT-8`:
   `WorldPipelines::world_noop_stencil`, `WorldPipelines::is_noop_stencil`, `0` `set_stencil_reference`
   calls).
5. Update `docs/ARCHITECTURE.md`'s row and the slice notes.

## Making the application draw the cut (`TASK-S25-63`)

`select` is a function of a source; the application has to supply a source that costs something
and keep the cut between frames. To change how it does:

1. **The source** is `LiveCut` (`cav-sim/src/world/live_cut.rs`): `cut(view, budget, options,
   state, allowance)` runs `select` over the world, building at most `allowance` coarse bricks
   not yet known. An unbuilt node is a provisional leaf (`E = 0`, counted in `LiveRun::provisional`):
   the cut is still a partition, and later builds refine it. A build that fails is memoised as an
   exact leaf and counted once.
2. **The engine** keeps a `CutState` per camera pane (`PaneCuts`, `cav-engine/src/world/cuts.rs`).
   `refresh` runs with allowance 0 (it never builds: it runs on every camera command) and
   `step` spends the builds. Change the pane (nominal rows, aspect) only in `pane_view`, so that
   the cut is a function of the camera and `LodSpec::cut_tau_px` alone.
3. **The renderer** takes the cut's handover payload as `LodFrame::handover` (`CutHandover { tree,
   wanted, needed, initial, morph_scale, tau_milli, tau_eff_milli, tau_app_eff_milli, limited,
   gpu_ready }`) alongside `LodFrame::cut` and steps its own `Handover` inside
   `WorldGpu::prepare_handover` (`TASK-S25-64`), emitting an `"LOD error ... px, budget"` note when
   budget-limited (`TASK-S25-61`).
4. **A test** has a control: the bare clipmap (`Engine::set_cut(false)`, bare `Streaming`, with
   all stand-ins retired) and `HandoverOptions` switches (`atomic: false`, `wait: false`) for the
   GPU partition and `LT-7` tests, or a planted list for a checker (`max_level_step`,
   `Coverage::defects`, `unbalanced`).
5. Update `docs/ARCHITECTURE.md`'s row and the slice notes.

## Handing the cut over to what is drawn (`TASK-S25-60`)

The cut says what *should* be drawn; `crates/cav-sim/src/world/handover.rs` holds what *is*. To use or
change it:

1. **Call `Handover::step(source, &cut.drawn, &cut.needed, &ready)` once a frame**, after `select`.
   `ready(node)` is the caller's word that the node can be drawn this frame (resident, meshed,
   uploaded). It returns the `Step`: `moves` (each atomic refine or coarsen, with its frame: the swap
   log), `waiting` (the nodes to make first: children to refine, the parent to coarsen) and `held`.
   `Handover::drawn()` is the picture and what must stay resident. The first frame draws the roots as
   they become ready.
2. **Keep the three rules.** A refine needs all non-empty children ready and 2:1 to hold with them in;
   a coarsen needs the parent ready, every non-empty child drawn (a refined child coarsens first, in an
   earlier pass of the same step) and 2:1 to hold; nothing else changes the picture. `crowded` is the
   exact local 2:1 test (a coarser neighbour by two levels, or a neighbour whose face side holds a
   non-empty node two levels finer; a cell outside every root is not a neighbour).
3. **A criterion** (`H1` partition, `H2` only atomic moves, `H3` converges, `LT-7` once) is written in
   the head of `handover/tests.rs` before it is measured, with its control arm: `HandoverOptions`
   switches (non-atomic, no balance gate, no waiting), a never-made node, the cut without a dead band,
   today's snapped boxes. The streaming is a model there (`Stream`: a node is ready 1 to 5 frames after
   it is asked for, let go when nothing draws or waits for it); `Coverage::defects` checks holes and
   overlaps in the size of the drawn set, where `partition_defects` walks every level-0 brick.
4. **Drawn and streamed (`TASK-S25-64`).** On the cut path (`Streaming::use_cut = true`),
   `PaneCuts` steps a streaming-side `Handover` (`Handover::drawn` + `GpuReady::drawn` stay
   resident at priority `-1.0`, `Step::waiting` drives `Streaming::queue`), and `WorldGpu::prepare_handover`
   steps the renderer's `Handover` with GPU readiness (resident, meshed and uploaded), seals
   same-level neighbour culling on the final partition, feeds `WorldGpu::swap_log` the handover's
   drawn list, and reports `(ready, drawn)` back through `CutHandover::gpu_ready`. All clipmap
   stand-in lists, stencil regions, and stand-in pipelines are retired; use `HandoverOptions`
   (`WorldGpu::set_handover_options`, `PaneCuts::handover_options`) and `Engine::set_cut` for test
   control arms.
5. Update `docs/ARCHITECTURE.md`'s row and the slice notes.
