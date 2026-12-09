# TASK-S25-64: the handover drawn

Branch `task/TASK-S25-64`. Notes: `docs/slices/S25.md` §7.56. Design: `docs/research/lod-transitions.md` §5.5, §6 `LT-7`.
Completes the engine, renderer and GPU half of `TASK-S25-60` on top of `TASK-S25-63` (PR 419) and `TASK-S25-48` (PR 370), retiring the stand-in machinery.

## What was built

| Piece | Where |
|---|---|
| `CutTree` (`LiveCut::tree`), `GpuReady` (`ready` + `drawn` feedback, `PR-M2b` `resident_bytes`), `CutHandover`, `LodFrame::handover`, `WorldFrame::empty`, `Handover::adopt` / `resident_bytes` | `crates/cav-sim/src/world/{live_cut,lod_view,clipmap,handover}.rs` |
| `PaneCut::handover` & `gpu_ready`, `Streaming::sync_cut_wants` (`Handover::drawn` and `GpuReady::drawn` kept resident at `-1.0`, `Step::waiting` driving `Streaming::queue`), `gauge.handover_held`, `handover.moves` | `crates/cav-engine/src/world/{cuts.rs,../world.rs}`, `lod.rs`, `engine.rs`, `ui/debug_counters.ron`, `crates/cav-prof/src/scripts.rs`, `docs/profile/spans.md`, `crates/cav/src/prof_tests.rs` |
| `WorldGpu::prepare_handover` (frustum-independent candidate meshing/upload, `Handover::step` with GPU `is_node_ready`, post-step neighbour face sealing, `WorldGpu::swap_log` fed `self.drawn`, `GpuReady::report`) | `crates/cav-render/src/{world,renderer}.rs` |
| Stand-in retirements (`clipmap::stand_ins`, `stand_in_groups`, `StandInGroups`, `Streaming::standing`, `without_stand_ins`, stencil regions, `region_tag`, stand-in pipelines, `whole_set`, `RETIRED_PREPARES`, `WorldGpu::without_stand_ins` & companion stand-in switches, `region_colour`/`pass_colour`/`byte_colour` WGSL) | `crates/cav-sim/src/world/clipmap.rs`, `crates/cav-engine/src/world.rs`, `crates/cav-render/src/{world.rs,world_render.wgsl}`, `crates/cav-render/tests/gpu_world.rs` |
| CPU integration suite, GPU partition suite (`gpu_drawn_partition_*`) and GPU `LT-7` swap-log suite (`gpu_lt7_*`) with failing control arms | `crates/cav/tests/{handover_cpu,gpu_holes,gpu_lod_swaps,gpu_streaming}.rs`, `.config/nextest.toml`, `xtask/floors.txt` |

## Pass criteria (written before measuring) and control arms

| Property | Pass criterion | Failing control arm |
|---|---|---|
| Engine + GPU handover (`handover_cpu.rs`, `cav-engine::world::tests`) | Every frame across climb, dive, sweep and off-frame background builds: `holes == 0`, `overlaps == 0`, `unbalanced == 0`, `unready == 0`, `evicted_while_drawn == 0` | `atomic: false` (`holes > 0`); `wait: false` (`unready > 0`); bare clipmap `use_cut: false` (`uncovered_frames > 0`) |
| GPU drawn partition (`gpu_holes.rs`, `gpu_drawn_partition_*`) | Across `town` (±50 m) and `stress-1e10` (±30 m) at `NATIVE`, `PAGE`, `OFF_FRAME` and 1,000–3,000 m/s: `partition_holes == 0`, `partition_overlaps == 0`, `unbalanced == 0`, `unready == 0`, `pixel_holes == 0`, peak heap `< 2 GB` | `gpu_drawn_partition_current_clipmap_build_control` (`pixel_holes > 0`); `gpu_drawn_partition_non_atomic_refine_control` (`partition_holes > 0`); `gpu_drawn_partition_impatient_unready_control` (`unready > 0`); `gpu_drawn_partition_off_the_frame_non_atomic_control` (`partition_holes > 0`); `gpu_drawn_partition_overlap_and_unbalanced_controls` (`overlaps > 0`, `unbalanced > 0`) |
| GPU `LT-7` (`gpu_lod_swaps.rs`, `gpu_lt7_*`) | 600-frame climb (2–1,500 m), dive (1,500–2 m) and sweep (−400 to +400 m at 25 m), straight and ±4 m wobbled, `AtPageRate` and `Finished` on `town` and `stress-1e10`: `swaps > 0`, `<= 1` appearance per node per approach, `0` re-coarsenings, `0` chatter, `0` hover swaps, `H1` every frame | `gpu_lt7_current_clipmap_build_control` (`coarsenings > 0 \|\| reentries > 0`); `gpu_lt7_hysteresis_off_control` (400-frame ±10 % hover chatters); `gpu_lt7_non_atomic_handover_control` (`holes > 0`) |
| Moving camera retention (`gpu_streaming.rs`) | `gpu_a_moving_camera_never_loses_what_it_drew` on handover: `vanished == 0`, `most_drawn > 100` | Bare clipmap without handover: `frames_with >= 3` |

## GPU tests for the coordinator (GTX 1660 SUPER)

All GPU test binaries were compiled (`cargo test --workspace --tests --no-run`) without running `gpu_` tests locally:
- `crates/cav/tests/gpu_holes.rs` (`gpu_drawn_partition_*` — 35 partition & control tests + 7 seam-band/rest-fringe tests)
- `crates/cav/tests/gpu_lod_swaps.rs` (`gpu_swap_log_counts_what_moves_and_nothing_else`, `gpu_lt7_*`, `gpu_the_town_tinted_and_untinted_at_three_eye_heights` — 11 tests)
- `crates/cav/tests/gpu_streaming.rs` (`gpu_a_moving_camera_never_loses_what_it_drew` — 1 test)
- `crates/cav-render/tests/gpu_world.rs` (`gpu_a_neighbour_arriving_buries_faces` and sibling world tests)
- `crates/cav/src/prof_tests.rs` (`gpu_pr_p1_*`, `gpu_pr_p5_*`, `gpu_pr_p6a_and_p7_*`)

## Notes and calls worth a second look

1. `Streaming::use_cut` stays opt-in on `Engine::new` (`CAV_CUT=1` or `Engine::set_cut(true)`) per PR 419's review, keeping bare `Streaming` on the non-cut clipmap path as the control arm and preserving existing non-cut seam-band tests until `TASK-S25-59` retires the band pass.
2. Candidate meshing and upload in `WorldGpu::prepare_handover` run independent of the camera frustum (`visible` culls only at draw submission / `cs_cull`), so turning the camera on the spot never changes `Handover::drawn` or `WorldGpu::swap_log`.
3. `GpuReady` carries both `ready` (nodes meshed and uploaded on the primary `WorldGpu`) and `drawn` (the primary `WorldGpu`'s active drawn partition), so `Streaming` never evicts a node the GPU still draws while replacements are being meshed.
