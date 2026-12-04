# TASK-S25-32 report: bodies picked through the shared ray query

Branch `task/TASK-S25-32`. Full record: `docs/slices/S25.md` §7.34.

**Done**
- `cav-core::voxel::ray` & `ray/body`: `Occupancy::of_tree` (sub-chunk leaves filled one `u32` row
  word at a time; coarse leaves `level ≥ 5` stored as single wholly occupied blocks in
  `Occupancy::full` so a `1024³` root leaf stays under 4 KiB rather than 138 MiB),
  `Occupancy::cast_posed` (world ray taken into the body's frame by its pose), and `leaf_of`
  (guarded to `0..morton::SIDE` on all axes and `u64::from(key) < leaf.end()`).
- `cav-engine::voxels` & `engine`: body ray occupancies kept lazily on `Voxels` by `Weak<VoxTree>`
  within `OCCUPANCY_CACHE_BYTES` (64 MiB, `S25.md` §3.1 X8) and pruned when bodies leave the scene
  (replacing the unbounded process-global `BODY_OCCUPANCIES`).
- `cav-app::tools`, `shell`, `panels`, and `cav-sim::probe`:
  - `pick` and `body_hit` skip absent bodies (`body.exists()`), and `pick` skips `view.hidden`.
  - Viewport clicks and drags route through `Shell::canvas_pick` (`tools::pick` plus depth-checked
    non-voxel markers within `GRAB_RADIUS`) so turned voxel bodies are selected anywhere on their
    drawn cells and solid walls occlude bodies behind them.
  - `cav_sim::probe::probe` takes query points into a turned body's frame via `body.pose`, finding
    `Probe::cell` on turned bodies and rotating their field back to the world's frame.
- Tests, each with a control arm: body rays against brute force (3 poses × 12,000 unit and non-unit
  rays with `max_t` cut-offs, bits equal); direct world-space handedness and non-unit `max_t`
  checks; `leaf_of` at `[1024, 0, 0]` and `[1024 + 15, 15, 15]` plus `1024³` root-leaf compactness;
  occupancy cache pruning and byte cap; turned-body `probe`; pick vs slab test on three
  two-material bodies (worst |Δt| 1.6e-14 m) and after pitch edit; `town`'s 1,291 resident chunks
  (12,000 rays + 10,000 sweeps, bits equal); viewport clicks (`rig.click`) for world vs body
  occlusion, turned elongated ends outside `GRAB_RADIUS`, Probe on turned ends, `hide`, and
  `vanishes`.
- `docs/ARCHITECTURE.md` and `xtask/floors.txt` updated.
