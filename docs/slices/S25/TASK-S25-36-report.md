# TASK-S25-36 report — Engine instrumentation, per-script counter rules, and `spans.md` catalogue

## Summary

Built `TASK-S25-36` (`PR-P4`, `PR-P5`, `PR-P6a`, `PR-P6b`, `PR-P7`, and the GPU pixel extension of
`PR-P1`; `docs/research/profiler.md` §§2.1, 2.5, 5, 11; `docs/slices/S25.md` §§7.31, 7.41):

1. **Zero-dependency kernel regime counters (`crates/cav-core/src/voxel/kernel.rs`):**
   - `crates/cav-core/Cargo.toml` remains completely dependency-free (zero external and zero
     workspace crates).
   - Added `KernelCounts` (`series`, `split`, `prism`, `series_terms`), `series_terms_for_order`,
     and 0-ULP bit-identical `cube_difference_counted` returning `(f64, KernelCounts)` by value.
   - `cav-sim` (`world.rs` `leaves_at`) accumulates `KernelCounts` across each leaf block and emits
     one block-grained set of `cav_prof::count!` calls (`read.kernel_calls`, `read.kernel_series`,
     `read.kernel_split`, `read.kernel_prism`, `read.series_terms`) — never a span inside an inner
     kernel loop.

2. **Engine instrumentation & cross-thread parentage (`cav-sim`, `cav-engine`, `cav-render`,
   `cav-app`, `cav`):**
   - **`cav-sim`:** Registered persistent worker threads (`cav-read-{n}`) via `rayon`
     `start_handler` and added block-grained `pool.steals` (`state`) on helper lanes; instrumented
     `octree.build`, `octree.update`, `octree.nodes_built`, `read.world`, `read.walk`,
     `read.nodes_visited`, `read.chunks_opened`, `read.chunk_open`, `read.tower` (with direct `L1`
     children `read.setup` and `read.quadrature`, plus nested `read.local`), `read.patch`,
     `read.base`, `read.leaf_block` (`L2`, gated at `>= 256` cubes), batched `chunk.voxelise`
     (`L2`, up to 16 chunks per worker batch), `world.chunks_made`, `bake.signal`, `bake.shots`,
     `bake.steps`, and `gauge.store_bytes`. Extended `pr_p1_engine_sources_never_read_profiler_values`
     to forbid test-only `with_muted_callsites` and `enter_manual_span_for_test` in production
     engine sources.
   - **`cav-engine`:** Registered `cav-forward`, `cav-reading`, `cav-world-{n}`, `cav-world-save`,
     and `cav-cache-save` threads; propagated `cav_prof::Context` (`context()` / `adopt(...)`)
     across `forward::Batch`, `forward::ReadJob`, `Maker` (`maker_native` and inline scope), and
     region saver flushes; routed `Streaming`'s counters and gauges into `cav-prof` (`stream.made`,
     `stream.cache_hits`, `stream.cache_misses`, `stream.let_go`, `gauge.stream_queue`,
     `gauge.stream_resident_bytes`, `gauge.stream_standing`); instrumented `stream.refresh`,
     `stream.make` (`L2`), `lod.cut` (`L2`), `store.region_read`, `store.region_write`,
     `store.compress` (`L2`), `store.bytes_read`, `store.bytes_written`, `engine.commands`,
     `engine.apply`, and `console.script`; exposed `Engine::set_background_streaming`.
   - **`cav-render` (surgical hooks in `world.rs` for clean merge with `TASK-S25-48`):** Registered
     `cav-mesh-{n}` threads and propagated `cav_prof::Context` across background and inline meshing
     (`chunk.mesh` `L2`, `mesh.chunks_meshed`, `mesh.vertices`); wrapped `Renderer::draw` /
     `draw_complete` in direct `L1` spans `render.prepare` (containing nested `L2` `render.scene`
     when bodies or LOD boxes are present, plus `world.prepare_list` inside `gpu.checked`) and
     `render.encode` (wrapping `gpu.checked(|| self.draw_things(...))`), plus `render.readback`
     (`L1`) and deterministic `gpu.*` counters (`gpu.passes`, `gpu.dispatches`, `gpu.draw_calls`,
     `gpu.indirect_draws`, `gpu.bytes_uploaded`, `gpu.buffers_created`, `gpu.chunks_drawn`,
     `gpu.bricks_marched`).
   - **`cav-app` & `cav`:** Wired `begin_frame()`, `span!(L0, "frame")`, and `end_frame()` into
     `Shell::ui` and `bench::flythrough_with_options`; added flat `L1` panel spans
     (`ui.panel.{chrome,timeline,outliner,inspector,viewport}`); added `--drain` to
     `cav bench flythrough` (`frame.poll`, `frame.submit`); instrumented `cli.{doctor,render,bench,run,figure,replay,exec}`
     and all ten MCP tool handlers (`mcp.*`).

3. **Per-script counter rules, structural verifiers, and `docs/profile/spans.md` (`cav-prof`):**
   - Added `crates/cav-prof/src/scripts.rs` (`ScriptMode`, `CounterRule`, `COUNTER_RULES` classifying
     all 30 engine counters as `Work` or `State` across `read`, `bake`, `flythrough --drain`,
     `flythrough`, and `exec`).
   - Added `crates/cav-prof/src/check.rs` (`check_clock_and_nesting` / `check_snapshot_clock_and_nesting`
     for `PR-P6b`, `evaluate_frame_l1_attribution` and `evaluate_tower_attribution` for `PR-P6a`,
     and `check_grain_rule` for `PR-P7`), backed by `Snapshot` callsite metadata, capped trace
     records (`131,072`), and cross-thread parent/child start timestamps.
   - Authored `docs/profile/spans.md` cataloguing all **52** spans, **30** counters, and **5**
     gauges.

4. **Coordinator-requested `PR-P2e` control flake fix & `ARCHITECTURE.md` conflict clean-up:**
   - Hardened `v_p2e_ctrl` in `crates/cav-prof/src/lib.rs` (`pr_p2_overhead_bounds_and_planted_controls`):
     added a deterministic synthetic `4,400 µs` vs `5,000 µs` (~2 % noise, 12 pairs) assertion that
     `evaluate_paired_runs` returns `PairedVerdict::ConfidentlyOver` (`fails_pr_p2e() == true`),
     asserted unconditionally on the live wall-clock control that
     `!matches!(v_p2e_ctrl, PairedVerdict::Within { .. } | PairedVerdict::Invalid)`, and gated the
     live `v_p2e_ctrl.fails_pr_p2e()` assertion on `strict_wall_clock || ctrl_mde <= 0.10` (logging
     a `cav-prof quick note` when heavy parallel `quick` load inflates `mde > 0.10` into
     `Unresolved`).
   - Resolved a leftover `<<<<<<< HEAD` conflict marker in `docs/ARCHITECTURE.md` on `origin/main`
     (`05dfa5ac`) between `TASK-S25-14`'s `Streaming` / `RegionSaver` row and `TASK-S25-46`'s
     bitwise binary greedy mesher `Drawing the world` row, keeping both intact alongside the new
     `TASK-S25-36` profiling documentation.

## Verification & Pre-Written Exits

| Exit | Pre-written gate (`profiler.md` §11) | Verification (`quick` + `gpu`) | Paired failing control |
|---|---|---|---|
| `PR-P1` (extended) | Rendered `town` RGBA8 pixels bit-identical across `State::{Off, Counters, Spans, Detail}` at 1 & 8 threads; 8-crate source scan forbids test hooks | `pr_p1_engine_sources_never_read_profiler_values` (`cav-sim`) + `gpu_pr_p1_town_render_pixels_identical_across_prof_states` (`cav`) | `+0.5 m` camera pan changes rendered RGBA8 bytes; `prof-poison` flips signal/bundle/ledger hashes |
| `PR-P4` | Bidirectional match between workspace `src/` callsites, `docs/profile/spans.md`, and `COUNTER_RULES` (52 spans, 30 counters, 5 gauges) | `pr_p4_catalogue_matches_every_workspace_span_counter_and_gauge` (`cav`) | Uncatalogued span in source fails; unused span in `spans.md` fails; level or script-rule mismatch fails |
| `PR-P5` | `work.*` counters identical at `CAV_THREADS=1`, `8`, and `8` + 2 core spinners across `read` (`world-box` & `town`), `bake` (`world-box`), and drained streaming / `flythrough --drain`, matching ledger leaves & nodes | `pr_p5_work_counters_are_thread_and_load_independent_and_match_ledger` (`cav`) + `gpu_pr_p5_flythrough_drain_is_exact_and_async_draw_calls_differ` (`cav`) | `pool.steals` declared `work` fails (`0` on 1 thread vs `> 0` on 8); `stream.made` / `gpu.draw_calls` declared `work` in async scripts fails across schedules/loads |
| `PR-P6a` | Named-span attribution `>= 90 %` both for `median(sum(direct L1 under frame) / frame)` (headless UI & `town` flythrough `read` off) and `union(children) / read.tower` (`town` read); top 2 `L1` self-time `>= 15 %` | `pr_p6a_headless_shell_frame_attribution_and_omission_control` (`cav-app`), `pr_p6a_p6b_and_p7_on_town_read_with_controls` (`cav`), `gpu_pr_p6a_and_p7_town_flythrough_attribution_and_grain_rule` (`cav`) | Muting the two hottest `L1` spans (`with_muted_callsites`) drops `frame` and `read.tower` attribution strictly `< 90 %` |
| `PR-P6b` | Per-thread LIFO nesting: every child inside parent, siblings disjoint, starts non-decreasing, duration in `[0, 1 h]`, cross-thread child start `>=` parent start | `pr_p6b_clock_and_nesting_passes_valid_and_flags_out_of_order_guard_and_corruptions` (`cav-prof`) + live 8-thread `town` read & flythrough checks | Live out-of-order `ManualSpanGuard` drop, child escaping parent, overlapping siblings, clock regression, `> 1 h` duration, and pre-parent worker edge all fail |
| `PR-P7` | Grain rule: `L0`/`L1` `p50 >= 20 µs`, `L2` `p50 >= 5 µs` across `town` read and `town` flythrough (`Spans` and `Detail`) | `pr_p6a_p6b_and_p7_on_town_read_with_controls` (`cav`), `pr_p6a_headless_shell_frame_attribution_and_omission_control` (`cav-app`), `gpu_pr_p6a_and_p7_town_flythrough_attribution_and_grain_rule` (`cav`) | Planting `span!(L1, "ctrl.planted_kernel_inner_span")` inside the inner `series_difference` cube-kernel loop (`< 5 µs`) fails `check_grain_rule` |

## GPU Tests for Coordinator Verification (`wt-verify`, `GTX 1660 SUPER`)

Run in `wt-verify` on the GPU coordinator:

```powershell
cargo nextest run -p cav --bin cav -E "test(gpu_pr_p)"
```

Individual `gpu_` exit tests added in `crates/cav/src/prof_tests.rs` (`gpu` floor raised `85 -> 88`):
1. `cargo nextest run -p cav --bin cav gpu_pr_p1_town_render_pixels_identical_across_prof_states`
2. `cargo nextest run -p cav --bin cav gpu_pr_p5_flythrough_drain_is_exact_and_async_draw_calls_differ`
3. `cargo nextest run -p cav --bin cav gpu_pr_p6a_and_p7_town_flythrough_attribution_and_grain_rule`

Optional release-profile check on the GPU machine (verifies `PR-P6a` and `PR-P7` grain bounds at full `--release` speed as well):

```powershell
cargo test --release -p cav --bin cav gpu_pr_p -- --nocapture --test-threads=1
```
