# TASK-S25-64: the handover drawn

Branch `task/TASK-S25-64`. Notes: `docs/slices/S25.md` §7.56. Design: `docs/research/lod-transitions.md` §5.5, §6 `LT-7`.
Completes the engine, renderer and GPU half of `TASK-S25-60` on top of `TASK-S25-63` (PR 419) and `TASK-S25-48` (PR 370), retiring the stand-in machinery.

## What was built

| Piece | Where |
|---|---|
| `CutTree` (`LiveCut::tree`), `GpuReady` & `WeakGpuReady` (`stream_id` + `ready` + `drawn` feedback, `PR-M2b` `resident_bytes`), `CutHandover`, `LodFrame::handover`, `WorldFrame::empty`, `Handover::adopt` / `resident_bytes` | `crates/cav-sim/src/world/{live_cut,lod_view,clipmap,handover}.rs` |
| `Engine::new` defaulting `use_cut = true` (unless `CAV_CUT=0`), `PaneCut::handover` & `gpu_ready` kept warm across temporary tower `LodView` switches (`E6`), `Streaming::sync_cut_wants` (`Handover::drawn` and `GpuReady::drawn` kept resident at `-1.0`, `Step::waiting` driving `Streaming::queue`), `Engine::poll` returning `cut_dirty`, `gauge.handover_held`, `handover.moves` (`49` counters, `5` gauges) | `crates/cav-engine/src/world/{cuts.rs,../world.rs}`, `lod.rs`, `engine.rs`, `ui/debug_counters.ron`, `crates/cav-prof/src/scripts.rs`, `docs/profile/spans.md`, `crates/cav/src/prof_tests.rs` |
| `WorldGpu::prepare_handover` (per-pane `Handover`s keyed by `GpuReady::stream_id` and pruned via `WeakGpuReady`, union eviction protection across all active pane streams, rollback-safe `QuadArena` allocation + `tracked::write_buffer` in `ensure_coarse_brick`, S21 look/AO/colour-rules alignment, post-step neighbour face sealing, stream-scoped `WorldGpu::swap_log` + `pane_swap_log`, `GpuReady::report`) | `crates/cav-render/src/{world,renderer}.rs` |
| Stand-in retirements (`clipmap::stand_ins`, `stand_in_groups`, `StandInGroups`, `Streaming::standing`, `without_stand_ins`, stencil regions, `region_tag`, stand-in pipelines, `whole_set`, `RETIRED_PREPARES`, `WorldGpu::without_stand_ins` & companion stand-in switches, `Renderer::set_background_colour`, `region_colour`/`pass_colour`/`byte_colour` WGSL) | `crates/cav-sim/src/world/clipmap.rs`, `crates/cav-engine/src/world.rs`, `crates/cav-render/src/{world.rs,renderer.rs,world_render.wgsl}`, `crates/cav-render/tests/gpu_world.rs` |
| CPU integration suite (`6` tests in `handover_cpu.rs`), GPU partition suite (`36` `gpu_drawn_partition_*` tests + `7` preserved seam-band/rest-fringe tests = `43` in `gpu_holes.rs`) and GPU `LT-7` swap-log suite (`11` tests in `gpu_lod_swaps.rs`), each with failing control arms | `crates/cav/tests/{handover_cpu,gpu_holes,gpu_lod_swaps,gpu_streaming}.rs`, `.config/nextest.toml`, `xtask/floors.txt` (`quick 2029`, `gpu 151`) |

## Pass criteria (written before measuring) and control arms

| Property | Pass criterion | Failing control arm |
|---|---|---|
| Engine + GPU handover, multi-pane isolation, and `E6` tower switch (`handover_cpu.rs`, `cav-engine::world::tests`) | Every frame across climb, dive, sweep and off-frame background builds: `holes == 0`, `overlaps == 0`, `unbalanced == 0`, `unready == 0`, `evicted_while_drawn == 0`; two stationary panes at 4 m and 600 m have `0` evictions and `0` swaps; `Camera -> Tower(1) -> Camera` switch has `pending == 0` and preserves `stream_id` & drawn partition | `atomic: false` (`holes > 0`); `wait: false` (`unready > 0`); bare clipmap `use_cut: false` (`uncovered_frames > 0`); single shared `Handover`/`SwapLog` across two panes (`shared_moves > 0`, `shared_log.swaps() > 0`); tower switch when no pane holds `Tower(1)` (`pending > 0`) |
| GPU drawn partition (`gpu_holes.rs`, `gpu_drawn_partition_*`) | Across `town` (±50 m) and `stress-1e10` (±30 m) at `NATIVE`, `PAGE`, `OFF_FRAME`, 1,000–3,000 m/s, and two stationary panes at 2.5 m & 500 m sharing one `WorldGpu`: `partition_holes == 0`, `partition_overlaps == 0`, `unbalanced == 0`, `unready == 0`, `pixel_holes == 0`, `0` multi-pane L0 slot evictions or false swaps, peak heap `< 2 GB` | `gpu_drawn_partition_current_clipmap_build_control` (`pixel_holes > 0`); `gpu_drawn_partition_non_atomic_refine_control` (`partition_holes > 0`); `gpu_drawn_partition_impatient_unready_control` (`unready > 0`); `gpu_drawn_partition_off_the_frame_non_atomic_control` (`partition_holes > 0`); `gpu_drawn_partition_overlap_and_unbalanced_controls` (`overlaps > 0`, `unbalanced > 0`); unscoped multi-pane `SwapLog` (`swaps > 0`) |
| GPU `LT-7` (`gpu_lod_swaps.rs`, `gpu_lt7_*`) | 600-frame climb (2–1,500 m), dive (1,500–2 m) and sweep (−400 to +400 m at 25 m), straight and ±4 m wobbled, `AtPageRate` and `Finished` on `town` and `stress-1e10`: `swaps > 0`, `<= 1` appearance per node per approach, `0` re-coarsenings, `0` chatter, `0` hover swaps, `H1` every frame | `gpu_lt7_current_clipmap_build_control` (`coarsenings > 0 \|\| reentries > 0`); `gpu_lt7_hysteresis_off_control` (400-frame ±10 % hover chatters); `gpu_lt7_non_atomic_handover_control` (`holes > 0`) |
| Moving camera retention (`gpu_streaming.rs`) | `gpu_a_moving_camera_never_loses_what_it_drew` on handover: `vanished == 0`, `most_drawn > 100` | Bare clipmap without handover: `frames_with >= 3` |

## GPU tests for the coordinator (GTX 1660 SUPER)

All GPU test binaries were compiled (`cargo test --workspace --tests --no-run`) without running `gpu_` tests locally:
- `crates/cav/tests/gpu_holes.rs` (`gpu_drawn_partition_*` — 36 partition & control tests + 7 seam-band/rest-fringe tests = 43 tests)
- `crates/cav/tests/gpu_lod_swaps.rs` (`gpu_swap_log_counts_what_moves_and_nothing_else`, `gpu_lt7_*`, `gpu_the_town_tinted_and_untinted_at_three_eye_heights` — 11 tests)
- `crates/cav/tests/gpu_streaming.rs` (`gpu_a_moving_camera_never_loses_what_it_drew` — 1 test)
- `crates/cav/tests/gpu_lod_switch.rs` (`gpu_lod_view_switches_within_a_frame` — 1 test, verifying `E6` on the default cut + handover engine)
- `crates/cav-render/tests/gpu_world.rs` (`gpu_a_neighbour_arriving_buries_faces` and sibling world tests)
- `crates/cav/src/prof_tests.rs` (`gpu_pr_p1_*`, `gpu_pr_p5_*`, `gpu_pr_p6a_and_p7_*`)

## Notes and calls worth a second look

1. `Engine::new()` now enables the cut + handover path by default (`use_cut = true` unless `CAV_CUT=0`, toggled via `Engine::set_cut`), while bare `Streaming::default()` keeps `use_cut = false` as the control arm and for the legacy seam-band tests until `TASK-S25-59` retires the band pass.
2. `WorldGpu` maintains per-pane `Handover` state keyed by `GpuReady::stream_id` and pruned via `WeakGpuReady`, protecting the union of all active panes' drawn partitions against GPU eviction and keeping `WorldGpu::swap_log` scoped to a single stream without cross-pane interleaving.
3. Candidate meshing and upload in `WorldGpu::prepare_handover` run independent of the camera frustum (`visible` culls only at draw submission / `cs_cull`), so turning the camera on the spot never changes `Handover::drawn` or `WorldGpu::swap_log`.
