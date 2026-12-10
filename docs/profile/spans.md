# Instrumentation Catalogue (`docs/profile/spans.md`)

Canonical catalogue of every CPU [`span!`], [`count!`], and [`gauge!`] instrumentation site in Cavendish (`docs/research/profiler.md` §§2.1, 5, 11; `TASK-S25-36`).

## Governance & Grain Rules

1. **Bidirectional source check (`PR-P4`):** Every `span!`, `count!`, and `gauge!` name in production workspace code (`crates/*/src/**/*.rs`, excluding `#[cfg(test)]` modules and `tests/`) appears in the tables below with matching level and script determinism rules, and conversely every entry in the tables below appears in production code.
2. **Grain rule (`PR-P7`):**
   - `L0` (frame roots) and `L1` (subsystem phases): median duration `p50 >= 20 µs`.
   - `L2` (`--detail`, per-chunk / per-leaf-block operations): median duration `p50 >= 5 µs`.
   - Sub-microsecond operations (such as inner cube-kernel evaluations and lightweight view-state updates) are recorded solely as block-grained counters, never spans.
3. **Zero perturbation (`PR-P1`):** No engine crate (`cav-core`, `cav-sim`, `cav-infer`, `cav-data`, `cav-gpu`, `cav-render`, `cav-plot`, `cav-engine`) reads profiler values back; `cav-core` has zero dependencies and returns deterministic regime counts by value to `cav-sim`.

---

## 1. Spans

<!-- BEGIN_SPANS_TABLE -->
| Name | Level | Subsystem | Args | Description |
|---|---|---|---|---|
| `frame` | `L0` | `frame` | `[frame]` | Root frame span in `Shell::ui` and `bench::flythrough` |
| `frame.poll` | `L1` | `frame` | `—` | Scripted camera update and engine streaming/forward poll in `bench::flythrough` |
| `frame.submit` | `L1` | `frame` | `—` | GPU queue completion wait in `bench::flythrough` |
| `ui.panel.chrome` | `L1` | `ui` | `—` | Top menu bar, status bar footer, and console panel layout |
| `ui.panel.timeline` | `L1` | `ui` | `—` | Timeline transport controls and tower shot lanes layout |
| `ui.panel.outliner` | `L1` | `ui` | `—` | Scene tree outliner panel layout |
| `ui.panel.inspector` | `L1` | `ui` | `—` | Inspector, tower readings, and probe tabs layout |
| `ui.panel.viewport` | `L1` | `ui` | `—` | Central viewport mosaic and floating windows on non-GPU surfaces |
| `render.prepare` | `L1` | `render` | `—` | Camera projection, scene/LOD drawables, world clipmap selection, mesh/brick uploads, and stand-ins |
| `render.scene` | `L2` | `render` | `—` | CPU body and LOD overlay drawable generation inside `render.prepare` |
| `render.encode` | `L1` | `render` | `—` | Scene buffer upload, compute/render pass recording, and queue submission |
| `render.readback` | `L1` | `render` | `—` | Offscreen RGBA8 or resolved R32Float depth texture read-back |
| `chunk.mesh` | `L2` | `mesh` | `—` | Greedy meshing of one `32³` world chunk (`ChunkCells`) |
| `octree.build` | `L1` | `octree` | `—` | Whole-world chunk search, parallel summaries, and octree assembly |
| `octree.update` | `L1` | `octree` | `—` | Incremental post-edit octree re-summarisation and ancestor update |
| `emitters.build` | `L1` | `emitters` | `—` | Emitter tree (S21 light sidecar of the octree): chunk summaries on the pool, then levels summed upward |
| `emitters.update` | `L1` | `emitters` | `—` | Emitter tree after an edit: changed chunks and their six neighbours re-summarised, ancestors summed again |
| `light.scene` | `L1` | `light` | `—` | CPU emitter light (S21-09): the leaves of every emitting chunk made from the field and counted up the tree |
| `light.cubes` | `L1` | `light` | `—` | CPU emitter light: the ambient cubes of a list of points on the pool (`LightScene::ambient_cubes`) |
| `read.world` | `L1` | `read` | `[towers]` | Whole-world forward read across all towers via `WorldStore` |
| `read.walk` | `L1` | `read` | `—` | Priority-queue Sum-MAC or rings octree cut walk for one tower |
| `read.chunk_open` | `L1` | `read` | `[chunks]` | Parallel voxelisation and inner `ChunkTree` build for opened chunks |
| `read.tower` | `L1` | `read` | `[leaves]` | Single-tower world departures read (`read_tower`) |
| `read.setup` | `L1` | `read` | `[leaves]` | Cut leaf collection, far-field local gather, ledger, and series/split budgeting |
| `read.local` | `L1` | `read` | `[far_nodes]` | Chebyshev–Lobatto local expansion gather along a tower's flight segment |
| `read.quadrature` | `L1` | `read` | `[cubes]` | Audited Clenshaw–Curtis flight quadrature over a tower's `WorldSource` |
| `read.patch` | `L1` | `read` | `[tower]` | Incremental tower read patch over edited chunks (`patch_tower`) |
| `read.base` | `L1` | `read` | `[tower]` | Closed-form planetary base and differenced gradiometer quadrature |
| `read.leaf_block` | `L2` | `read` | `[cubes]` | Leaf-block evaluation (`256..=4,096` cubes) of series and exact kernel calls |
| `chunk.voxelise` | `L2` | `world` | `—` | Voxelising and summarising a batch of up to 16 `32³` world chunks for the forward read |
| `events.resolve` | `L1` | `events` | `[rules]` | Resolving a scene's rules into a scene without them: the crossing scans, the firings and the actions (`events::resolve`) |
| `bake.signal` | `L1` | `bake` | `[shots]` | Synchronous multi-source forward signal assembly (`signal_of`) |
| `noise.put` | `L1` | `noise` | `—` | Keyed instrument noise added to every tower's shots (`Signal::put_noise`) |
| `stream.refresh` | `L1` | `stream` | `—` | Clipmap wanted-set recomputation, stand-in retention, and queue ordering |
| `world.cut` | `L2` | `world` | `—` | One camera pane's cut of the world (`cav_sim::world::cut::select` over a `LiveCut`, no coarse brick made): the nodes it draws and the streaming wants |
| `world.cut_step` | `L2` | `world` | `—` | Making the unknown nodes' error (`E`, a coarse brick each) of the cameras' cuts, a few a step within a time, and the cuts again |
| `stream.make` | `L2` | `stream` | `[level]` | Voxelising one streamed chunk (`level = 0`) or coarse brick (`level >= 1`) |
| `world.coarse_surface` | `L2` | `world` | `[level]` | Meshing one coarse brick's smooth surface (surface nets and manifold dual contouring on its fraction field; its 26 neighbours made first) |
| `store.region_read` | `L1` | `store` | `[bytes]` | Reading, verifying, and unsealing a `.cavr` region file from disc |
| `store.region_write` | `L1` | `store` | `—` | Sealing slots and atomically writing a `.cavr` region file to disc |
| `store.compress` | `L2` | `store` | `[bytes]` | Deflate compression (`miniz_oxide` level 6) of a packed chunk record |
| `engine.apply` | `L1` | `engine` | `—` | Scene load, edit, undo/redo, or export command execution |
| `console.script` | `L1` | `console` | `—` | Parsing and executing a console command script |
| `cli.doctor` | `L1` | `cli` | `—` | `cav doctor` GPU adapter inspection and render self-test |
| `cli.render` | `L1` | `cli` | `—` | `cav render` offscreen PNG rendering |
| `cli.bench` | `L1` | `cli` | `—` | `cav bench` benchmark suite entry |
| `cli.run` | `L1` | `cli` | `—` | `cav run` forward signal bake and bundle export |
| `cli.figure` | `L1` | `cli` | `—` | `cav figure` publication SVG/PDF/PNG figure export |
| `cli.replay` | `L1` | `cli` | `—` | `cav replay` deterministic session journal replay |
| `cli.exec` | `L1` | `cli` | `—` | `cav exec` headless console script execution |
| `cli.debug` | `L1` | `cli` | `—` | `cav debug` verbs: the debug table, a counter set, a view, a one-shot profile |
| `mcp.scene_schema` | `L1` | `mcp` | `—` | MCP `scene_schema` tool handler |
| `mcp.scene_load` | `L1` | `mcp` | `—` | MCP `scene_load` tool handler |
| `mcp.scene_set` | `L1` | `mcp` | `—` | MCP `scene_set` tool handler |
| `mcp.scene_ls` | `L1` | `mcp` | `—` | MCP `scene_ls` tool handler |
| `mcp.scene_get` | `L1` | `mcp` | `—` | MCP `scene_get` tool handler |
| `mcp.command` | `L1` | `mcp` | `—` | MCP `command` tool handler |
| `mcp.fields` | `L1` | `mcp` | `—` | MCP `fields` tool handler |
| `mcp.log` | `L1` | `mcp` | `—` | MCP `log` tool handler |
| `mcp.figure` | `L1` | `mcp` | `—` | MCP `figure` tool handler |
| `mcp.render_view` | `L1` | `mcp` | `—` | MCP `render_view` tool handler |
| `mcp.profile_start` | `L1` | `mcp` | `—` | MCP `profile_start` tool handler: start a recording |
| `mcp.profile_stop` | `L1` | `mcp` | `—` | MCP `profile_stop` tool handler: stop and keep a recording |
| `mcp.profile_summary` | `L1` | `mcp` | `—` | MCP `profile_summary` tool handler: the kept recording's summary |
| `mcp.profile_span` | `L1` | `mcp` | `—` | MCP `profile_span` tool handler: one span's tree from the kept recording |
| `mcp.profile_counters` | `L1` | `mcp` | `—` | MCP `profile_counters` tool handler: a counter set of the debug table |
| `mcp.profile_diff` | `L1` | `mcp` | `—` | MCP `profile_diff` tool handler: two saved summaries compared |
| `mcp.debug_view` | `L1` | `mcp` | `—` | MCP `debug_view` tool handler: list the debug table or switch a view |
<!-- END_SPANS_TABLE -->

---

## 2. Counters & Per-Script Determinism Rules

`work` counters are deterministic given scene, parameters, and script mode (exact equality across thread counts and host loads, enforced by `PR-P5`). `state` counters depend on thread scheduling, camera-vs-worker arrival timing, or warm disc caches and are compared statistically (`cav_prof::scripts::COUNTER_RULES`).

<!-- BEGIN_COUNTERS_TABLE -->
| Name | Subsystem | Unit | `read` | `bake` | `flythrough --drain` | `flythrough` | `exec` | Description |
|---|---|---|---|---|---|---|---|---|
| `read.leaves_read` | `read` | `leaves` | `work` | `work` | `work` | `work` | `work` | Cut leaf cubes read one by one across towers (equals ledger `leaves`) |
| `read.nodes_visited` | `read` | `nodes` | `work` | `work` | `work` | `work` | `work` | Accepted octree nodes, inner blocks, and opened chunks in tower cuts (equals ledger `nodes`) |
| `read.chunks_opened` | `read` | `chunks` | `work` | `work` | `work` | `work` | `work` | Chunks opened into leaf/inner cuts during tower walks (equals ledger `opened`) |
| `read.kernel_calls` | `kernel` | `calls` | `work` | `work` | `work` | `work` | `work` | Leaf-pair evaluations entering `leaves_at` across quadrature flight nodes |
| `read.kernel_series` | `kernel` | `calls` | `work` | `work` | `work` | `work` | `work` | Multipole series evaluations (`l = 0..=16`) in `leaves_at` and split sub-cubes |
| `read.kernel_split` | `kernel` | `calls` | `work` | `work` | `work` | `work` | `work` | Recursive 8-way cube halvings inside `cube_difference` |
| `read.kernel_prism` | `kernel` | `calls` | `work` | `work` | `work` | `work` | `work` | Closed-form Nagy prism difference evaluations inside `cube_difference` |
| `read.series_terms` | `kernel` | `terms` | `work` | `work` | `work` | `work` | `work` | Monopole plus Legendre `q(l, n)` terms evaluated across series calls |
| `octree.nodes_built` | `octree` | `nodes` | `work` | `work` | `work` | `work` | `work` | Octree nodes assembled during `Octree::build` or `Octree::update_with` |
| `world.chunks_made` | `world` | `chunks` | `work` | `work` | `work` | `work` | `work` | World chunks voxelised for the forward read (`World::read_leaves`) |
| `emitters.chunks_made` | `emitters` | `chunks` | `work` | `work` | `work` | `work` | `work` | Chunks whose emitter summary was made from the field (`EmitterTree::build` or `update`) |
| `emitters.ancestors_summed` | `emitters` | `nodes` | `work` | `work` | `work` | `work` | `work` | Emitter-tree nodes above the chunks summed again after an edit (`EmitterTree::update`) |
| `lod.cuts` | `lod` | `cuts` | `work` | `work` | `work` | `work` | `work` | A pane's LOD cut and world overlay boxes made (about 0.1 µs each, under a span's grain) |
| `cut.nodes` | `cut` | `nodes` | `state` | `state` | `work` | `state` | `work` | Nodes in the cameras' cuts, summed over the panes, each time they were made (`PaneCuts::refresh`) |
| `cut.builds` | `cut` | `bricks` | `state` | `state` | `work` | `state` | `work` | Coarse bricks built to learn nodes' error for the cameras' cuts (`PaneCuts::step`) |
| `light.rays` | `light` | `rays` | `work` | `work` | `work` | `work` | `work` | Shadow rays cast by the CPU emitter light through the shared ray query (`LightScene::ambient_cubes`) |
| `light.cells` | `light` | `points` | `work` | `work` | `work` | `work` | `work` | Points whose ambient cube the CPU emitter light made |
| `light.volume_fills` | `light` | `fills` | `work` | `work` | `work` | `work` | `work` | Fill dispatches the GPU light volume recorded in a frame (`LightVolume::fill`) |
| `light.volume_cells` | `light` | `cells` | `work` | `work` | `work` | `work` | `work` | Clipmap cells the GPU light volume computed (entering slabs only; a scrolled cell is not recomputed) |
| `light.gpu_rays` | `light` | `rays` | `work` | `work` | `work` | `work` | `work` | Shadow rays the GPU light volume's shader cast, as counted by the shader and read back two or three frames later (`LightVolume::update`; the ray cap's measure) |
| `light.gpu_rays_clipped` | `light` | `rays` | `work` | `work` | `work` | `work` | `work` | Of those, the rays that ended at the 63-block range and not at their target (the badge `emitter shadows reach 63 blocks`) |
| `light.shadow_blocks` | `light` | `blocks` | `work` | `work` | `work` | `work` | `work` | Occupancy blocks asked of the world for the shadow windows (the entering slabs of a level's window; `ShadowWindows::sync`) |
| `atmosphere.lut_rebuilds` | `atmosphere` | `rebuilds` | `work` | `work` | `work` | `work` | `work` | Full four-table atmosphere LUT compute rebuilds encoded on the GPU (`AtmosphereGpu::rebuild_timed`) |
| `events.evaluations` | `events` | `evaluations` | `work` | `work` | `work` | `work` | `work` | Signed-distance evaluations of rule conditions while scanning for crossings |
| `events.readings` | `events` | `readings` | `work` | `work` | `work` | `work` | `work` | Tower shots read while looking for the shot at which a `Reading` condition is first past its level (a block at a time, up to the next other firing) |
| `bake.shots` | `bake` | `shots` | `work` | `work` | `work` | `work` | `work` | Total tower shots assembled into a finished `Signal` |
| `bake.steps` | `bake` | `steps` | `work` | `work` | `work` | `work` | `work` | Source contribution steps computed for a `Signal` |
| `noise.shots` | `noise` | `shots` | `work` | `work` | `work` | `work` | `work` | Tower shots given keyed instrument noise |
| `engine.commands` | `engine` | `commands` | `work` | `work` | `work` | `work` | `work` | Commands offered to `Engine::apply` |
| `stream.made` | `stream` | `chunks` | `state` | `state` | `work` | `state` | `work` | Chunks and bricks freshly voxelised by `Streaming` |
| `handover.moves` | `stream` | `moves` | `state` | `state` | `work` | `state` | `work` | Atomic refine and coarsen moves stepped by the LOD handover (`Handover::step`) |
| `mesh.chunks_meshed` | `mesh` | `chunks` | `state` | `state` | `work` | `state` | `work` | Near-field chunk meshes produced and taken in by `WorldGpu` |
| `mesh.vertices` | `mesh` | `vertices` | `state` | `state` | `work` | `state` | `work` | Greedy-mesh vertices produced across taken-in chunk meshes |
| `gpu.passes` | `gpu` | `passes` | `state` | `state` | `work` | `state` | `work` | Compute and render passes encoded per drawn pane |
| `gpu.dispatches` | `gpu` | `dispatches` | `state` | `state` | `work` | `state` | `work` | Compute workgroup dispatches encoded (`world cull`) |
| `gpu.draw_calls` | `gpu` | `draws` | `state` | `state` | `work` | `state` | `work` | Render-pass draw and indirect-draw commands encoded |
| `gpu.indirect_draws` | `gpu` | `draws` | `state` | `state` | `work` | `state` | `work` | `draw_indexed_indirect` commands encoded (`per_chunk_draw` reference path) |
| `gpu.bytes_uploaded` | `gpu` | `bytes` | `state` | `state` | `work` | `state` | `work` | Bytes uploaded to GPU buffers (`queue.write_buffer` and initialisers) |
| `gpu.buffers_created` | `gpu` | `buffers` | `state` | `state` | `work` | `state` | `work` | `wgpu::Buffer` allocations across persistent and growable renderer stores |
| `gpu.chunks_drawn` | `gpu` | `chunks` | `state` | `state` | `work` | `state` | `work` | Near-field chunk slots submitted to the world draw list |
| `gpu.bricks_marched` | `gpu` | `bricks` | `state` | `state` | `work` | `state` | `work` | Coarse bricks (`level >= 1`) in the world draw list, drawn as greedy quads since TASK-S25-48 (the name is kept) |
| `gpu.blocking_polls` | `gpu` | `polls` | `work` | `work` | `work` | `work` | `work` | Blocking waits for the GPU (`Gpu::wait_idle`) made since the previous drawn frame; a drawn frame makes none (PR-G1) |
| `gpu.scopes_dropped` | `gpu` | `scopes` | `work` | `work` | `work` | `work` | `work` | GPU timing scopes or marks that did not fit a frame's 64 queries (counted, never silently lost; only recorded when non-zero) |
| `pool.steals` | `pool` | `steals` | `state` | `state` | `state` | `state` | `state` | Work blocks pulled by helper worker lanes in `cav_sim::pool` |
| `stream.cache_hits` | `stream` | `chunks` | `state` | `state` | `state` | `state` | `state` | Streamed chunks decoded from the `.cavr` region cache |
| `stream.cache_misses` | `stream` | `chunks` | `state` | `state` | `state` | `state` | `state` | Streamed chunks voxelised on a `.cavr` region cache miss |
| `stream.let_go` | `stream` | `chunks` | `state` | `state` | `state` | `state` | `state` | In-flight background chunks discarded after camera movement |
| `store.bytes_read` | `store` | `bytes` | `state` | `state` | `state` | `state` | `state` | Compressed manifest and `.cavr` region bytes read from disc |
| `store.bytes_written` | `store` | `bytes` | `state` | `state` | `state` | `state` | `state` | Compressed `.cavr` region bytes written to disc |
<!-- END_COUNTERS_TABLE -->

---

## 3. Gauges

<!-- BEGIN_GAUGES_TABLE -->
| Name | Subsystem | Unit | Description |
|---|---|---|---|
| `gauge.bake_front` | `bake` | `fraction` | Fraction (`0.0..=1.0`) of wanted forward signal contributions kept |
| `gauge.store_bytes` | `store` | `bytes` | Resident octree, chunk-tree, and tower-read bytes held in `WorldStore` |
| `gauge.stream_queue` | `stream` | `chunks` | Queued plus in-flight chunks and bricks in `Streaming` |
| `gauge.stream_resident_bytes` | `stream` | `bytes` | Resident chunk-cell and brick bytes held in `Streaming` |
| `gauge.handover_held` | `stream` | `nodes` | Drawn nodes held by the LOD handover while their replacements wait |
<!-- END_GAUGES_TABLE -->
