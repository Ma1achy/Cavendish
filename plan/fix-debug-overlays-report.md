# Fix: debug overlays draw nothing for the world

**Causes** (three, one per symptom):
1. `overlay.cache` (`WorldOverlay::Octree`): the octree's boxes come from the world's read, which
   arrives with the signal's first contribution. `Session::render_png` (so `cav render` and MCP
   `render_view`) only waited for the world's streaming, never for that read, so the frame had no
   boxes. The window was fine (`poll` refreshes the frames when the read lands).
2. `overlay.leaf_bounds` (`overlay.leaves`) and `overlay.octree_depth` (`overlay.tree`) are for voxel
   bodies only; `town` has none, so there was nothing to draw. The rows map correctly.
3. `overlay.bands` and `overlay.lod_cut` both tint the world by level in the renderer, so identical
   pictures are by design (lod_cut also outlines blocks of an opened chunk, none from afar).

**Fix.** `Engine::settle_overlays` waits for the read when a pane's overlay needs it; `render_png`
calls it. `lod::world_overlay` derives `WorldOverlay::Leaves` (octree level-0 nodes, the chunks) from
`leaves` and `WorldOverlay::Depth` (all nodes, levels counted from the root) from `tree` when the pane
has no world overlay of its own, so the window, `cav render` and MCP all draw them. Legend titles added.

**Calls worth a look.** "Leaf" for a world is the chunk (the octree's leaf), not a voxel leaf inside a
chunk: the read keeps no finer node list. `Leaves`/`Depth` are not in `WorldOverlay::ALL`, so there is
no console word for them; `overlay leaves`/`overlay tree` with a world picks them up. If the octree has
more than MAX_OVERLAY_NODES nodes in a level, that level is left out and a note says so.

**Tests.** CPU, run: `cargo test -p cav-engine --test debug_overlays` (box counts, levels, off = none
as control). `cargo clippy` on cav, cav-engine, cav-sim, cav-plot clean. `cargo xtask quick` not run in full.

**For the owner's PC (GPU tier):**
- `cargo test -p cav --test gpu_debug_overlays` (new: town, each of the five views differs from plain,
  off gives plain byte for byte, cache differs from leaves and from depth).
- Look at: `cav render town --out x.png --view iso --exec "debug show overlay.cache on"` (and
  `overlay.leaf_bounds`, `overlay.octree_depth`).
- Existing `gpu_lod_swaps`, `gpu_lod_switch` and `cargo xtask gpu` for regressions.
