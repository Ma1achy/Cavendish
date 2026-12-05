# TASK-S25-39 report: memory profiling (`cav-prof-alloc`, `MemoryLedger`, GPU ledger and the 8-cycle leak detector)

Branch `task/TASK-S25-39`. Notes: `docs/slices/S25.md` §7.44 (design: `docs/research/profiler.md`
§§3.3, 4.1–4.3, 6, 11 `PR-M1` to `PR-M4`). Row `20p`.

## What was built
- **Workspace crate `crates/cav-prof-alloc`** (`#![warn(missing_docs)]`, zero dependencies):
  - Holds **only** the `GlobalAlloc` pass-through counting allocator (`Counting`: `alloc`, `dealloc`,
    `alloc_zeroed`, and `realloc` delegating unchanged to `std::alloc::System`, with shrinking
    `realloc` recording `dealloc` before `alloc` so `shrink_to_fit()` creates no phantom peak),
    2,048 128-byte cache-line-aligned per-thread shards (`NEXT_SLOT: AtomicU64` so short-lived
    threads never wrap `NEXT_SLOT` onto `0..2046` or zero active shard scanning), `const` TLS
    `Cell<ThreadAllocCounters>` per-thread cumulative counters (`0`-based and isolated on every
    thread even past `2,048` threads on `SHARED_SHARD`), global atomic peak updates on `>= 4 KiB`
    blocks, span-end sampling (`thread_counters_and_sample_peak`), and `peak_during`.
  - `crates/cav-memtest` now carries `#![forbid(unsafe_code)]` and re-exports `cav-prof-alloc`, so
    there is one counting allocator across the workspace and `crates/cav-prof-alloc/src/lib.rs` is
    the **only** file in the workspace containing `unsafe` (enforced by
    `xtask::workspace::tests::only_cav_prof_alloc_permits_unsafe_code`).
  - Opt-in feature `prof-alloc` on `cav` and `cav-app` (**off by default and off in release builds**;
    `MUST_NOT_LINK` in `xtask/src/workspace.rs` forbids `cav-prof-alloc` in default builds of `cav`,
    `cav-app`, and `cav-prof` and verifies `--features prof-alloc` links it; verified cleanly on
    `wasm32-unknown-unknown` both with `--no-default-features` and with `--features prof-alloc`).
- **Per-span allocation attribution (`crates/cav-prof`):**
  - `SpanStats::{alloc_bytes, alloc_count}`, `FrameSummary::span_allocs` in the 512-frame ring,
    `Snapshot::allocator`, and `AllocHooks` / `prof-alloc` integration.
  - Profiler-internal metadata allocations (`CallsiteSlot`, `ThreadProf`, `adopted_edges`) are
    excluded via `FAST_PROF_INTERNAL_BYTES`/`COUNT` and `read_alloc_exit()` runs before internal
    buffer pushes so user spans record exact per-thread byte and count deltas (`crates/cav-prof/tests/span_allocs.rs`,
    with `#[cfg(feature = "prof")]` active test and `#[cfg(not(feature = "prof"))]` disabled-feature
    test keeping `PR-P3` `--no-default-features` green).
- **`MemoryLedger`, `budgets.ron`, and subsystem owners (`crates/cav-prof/src/memory.rs`, `crates/cav-prof/budgets.ron`):**
  - Pure-`std` `MemoryLedger` (preserving `PR-P3`'s zero-`--extern` bare-`rustc` compilation),
    `BudgetTable` (`CapSpec::Owner | CapSpec::Fixed(u64)`, `warn_fraction`), `check_owner_honesty`
    (`PR-M2b`), `check_gpu_ledger_vs_backend` (`PR-M3`), and `evaluate_leak_cycles` (`PR-M2a`).
  - `unaccounted = allocator_live - sum(owners)` (`MemoryLedger::unaccounted_bytes`, signed `i64`
    definition, never tested as a tautology). `"ui.textures"` resolves directly from
    `ledger.gpu_kind(GpuMemoryKind::Ui).live_bytes` in `BudgetTable::check` without entering CPU
    `owners_total_bytes()`, and multi-instance subsystems (`Engine::compare`'s two `Forward` stores,
    `Cache` + `RegionSaver`) sum per-instance `cap_bytes` alongside `resident_bytes`.
  - Plain `resident_bytes(&self) -> usize` helpers in zero-dep `cav-core` (`VoxTree`, `Chunk`,
    `ChunkCells`, `Brick`, `ray::Occupancy`) and `fn memory(&self, ledger: &mut MemoryLedger)`
    across `Octree` (`"octree"`), `WorldStore` (`"world_store"` + `"octree"`), `Streaming`
    (`"streaming"` against `Caps::bytes`), `BODY_MESH_CACHE` (`"mesh_cache.body"`), `WorldGpu`
    (`"mesh_cache.world"`), `Signal` & `Forward` (`"forward"`), `Cache` & `RegionSaver`
    (`"region_cache"`), `WorldSave` (`"world_save"`), `Voxels` (`"voxels.trees"`,
    `"voxels.occupancy"`), `History` (`"history"`), `Engine` (`"journal"` + subsystems), `Painter`,
    and `Headless`.
- **GPU memory ledger & `wgpu` 30.0.2 cross-check (`crates/cav-gpu/src/memory.rs`, `crates/cav-render/src/tracked.rs`):**
  - Closed 9-kind `GpuMemoryKind` (`WorldBricks`, `ChunkMeshes`, `Indirect`, `Globals`, `Targets`,
    `Readback`, `Staging`, `Ui`, `Other`), `Arc`-guarded RAII `TrackedBuffer` and `TrackedTexture`
    handles (`live_bytes`, `peak_bytes`, `live_count`, `bytes_uploaded`, `buffers_created`,
    `textures_created`), wired across `PaneTarget` (retaining 4x MSAA colour and
    `Depth32FloatStencil8` depth attachments), `SceneBuffers` / `GrowBuffer`, `WorldGpu`,
    `Gpu::read_rgba8` / `read_buffer`, and `cav-plot` `Painter` while preserving `TASK-S25-36`'s
    deterministic `cav_prof::count!(work, "gpu.*", ...)` callsites intact.
  - Enabled `"counters"` on workspace `wgpu = "30.0.2"` so `Gpu::backend_memory()` flushes staged
    queue writes (`queue.submit([])`) before polling device cleanup (`native.rs` / `web.rs` seam)
    and reads `device.get_internal_counters()` (`hal.buffer_memory + hal.texture_memory`) alongside
    `device.generate_allocator_report()`.

## Criteria (written first) and measurements on this PC

| Exit | Measured | Bound | Pass | Control arm |
|---|---|---|---|---|
| **PR-M1** (`Counting` overhead, release `CAV_PERF_STRICT=1`) | Re-measured after B2 (the per-thread `TLS_COUNTERS` write) on a shared Linux cloud box, same scene, 3 runs: small `4.15`–`8.52 ns`, large `31.6`–`37.3 ns`, weighted `8.3`–`12.7 ns × 2,352 allocs ÷ 1.63–2.47 ms` = **`0.91 %`, `1.72 %`, `1.21 %`**. The earlier Windows row (`0.789 %`, `7.71 ns`) predates B2 and is superseded. | `≤ 1.00 %` arithmetic & not `ConfidentlyOver` | **arithmetic: 1 of 3 runs within bound here; strict gate not shown to pass after B2** (the denominator, a 1.6–2.5 ms scene run, varies by 50 % between runs on this box). The criterion is unchanged; the number on the build PC is outstanding and the coordinator must run it. | Extra `SeqCst` atomic contention per alloc fails both arithmetic and 12-pair scene runs (`ConfidentlyOver`) (measured before B2) |
| **PR-M2a** (8-cycle neutral edit/undo & load/unload, cycles 3–8 OLS) | `live_1 = 159,316,276 B` (`151.94 MiB`); `slope(live) = +680.5 B/cyc`, `slope(unaccounted) = +207.5 B/cyc` | Gate A `≤ 398,290.7 B/cyc` (`0.25 % × live_1`) & Gate B `≤ 262,144 B/cyc` (`256 KiB/cyc`) | **yes** | Dynamic `max(3 × 0.0025 × live_1, 768 KiB)`/cyc trips **both** Gate A & Gate B; `1/3 × Gate B` (`~85 KiB/cyc`) trips **neither** |
| **PR-M2b** (independent owner honesty vs `Counting`) | `octree` **`0.00 %`** (`76,128 B`), `world_store` **`0.24 %`** (`409,256 / 410,229 B`), `streaming` **`0.35 %`** (`50,017 / 49,845 B`), `mesh_cache.body` **`0.00 %`** (`645,928 B`), `forward.signal` **`0.00 %`** (`49,000,208 B`), `world_save` **`0.55 %`** (`56,919 / 57,232 B`), `voxels` **`0.004 %`** (`1,483,412 / 1,483,476 B`) | `|reported - actual| / actual ≤ 10 %` | **yes** | Dishonest owner omitting a `20 %` `Vec` fails (`rel_error = 20.0 % > 10 %`) |
| **PR-M3** (GPU ledger vs `wgpu` 30.0.2 counters) | Unit test verified; `gpu_` hardware tests compiled (`--no-run`) in `crates/cav-render/tests/gpu_memory_ledger.rs` for `wt-verify` (`queue.submit([])` flushes `PendingWrites` before post-drop poll) | Within `10 % + 4 MiB` of `wgpu` buffer + texture memory | **compiled (GPU run by coordinator)** | Unledgered `64 MiB` `device.create_buffer(...)` exceeds `10 % + 4 MiB` slack and fails `check_gpu_ledger_vs_backend`; leaked 4 KiB buffer at cycle 8 fails `gpu_exact_passed` |
| **PR-M4** (single-source `Caps` & `budgets.ron`) | `budgets.ron` round-trips identically via `ron::from_str` and `BudgetTable::builtin()`; custom `Caps` / budgets propagate and sum across multi-instance stores via `CapSpec::Owner` | Single source of truth, accurate `Ok`/`Warn`/`Over` | **yes** | Cap set to `1 B` (via owner constructor and via `BudgetTable::with_cap_override`) reports `BudgetState::Over` |

## PR #373 review fixes (`B1`–`B4`, `M1`–`M2`) and `origin/main` merge
- **`B1`:** Gated active `span_allocs.rs` test under `#[cfg(feature = "prof")]`, added `#[cfg(not(feature = "prof"))]` test, and verified `slow_no_default_features_strips_symbols_and_keeps_text_growth_within_bound`.
- **`B2`:** Widened `NEXT_SLOT` from `AtomicU16` to `AtomicU64` and moved `thread_counters()` / `thread_full_counters()` onto `const`-initialised `TLS_COUNTERS: Cell<ThreadAllocCounters>` (zero heap allocation, zero TLS destructor), covered by `overflow_past_2048_threads_and_65536_slots_keeps_per_thread_counters_isolated` (2,112 real OS threads, per-thread deltas rather than absolutes so the runtime's own allocations on a new thread do not matter; `NEXT_SLOT` advanced to exactly `5` modulo 65,536 so a wrapping counter would give the next thread live slot 5). Mutants shown red: masking `NEXT_SLOT` with `& 0xFFFF` (slot `5` against `2047`) and reading the shared shard for `thread_full_counters` (control assertion fails). Run on Linux (this review fix) and earlier on Windows.
- **`B3`:** Stopped recording `GpuMemoryKind::Ui` VRAM into CPU `MemoryLedger::owners` in `Painter::memory`, resolved `"ui.textures"` in `BudgetTable::check` from `ledger.gpu_kind(GpuMemoryKind::Ui).live_bytes`, and summed per-instance `cap_bytes` in `MemoryLedger::record` across multi-instance owners (`Engine::compare` `Forward` stores, `Cache` + `RegionSaver`).
- **`B4`:** Added `self.queue.submit([])` before `self.device.poll(wait_indefinitely())` in `Gpu::poll_cleanup` (and after `write_buffer` in `gpu_pr_m3`) so `wgpu-core` `Queue::pending_writes` releases staged `Arc<Buffer>` references before polling HAL counters.
- **Re-review I1/I2/I3/M1:** see the PR comment; M1 is covered by the new `gpu_ui_textures_are_gpu_bytes_not_cpu_owners` (`crates/cav-plot/tests/gpu_ui_memory.rs`, compiled, not run here).
- **`M1` & `M2`:** Updated `//! ## What it may depend on` headers in `cav-gpu`, `cav-render`, `cav-plot`, and `cav-app`, fixed `thecalling` typo in `cav-prof-alloc`, and recorded `dealloc` before `alloc` on shrinking `Counting::realloc`.
- **Merged `origin/main` (`a2727a3d`):** Preserved `TASK-S25-36`'s `cav_prof` spans/counters, renumbered `TASK-S25-39` to `docs/slices/S25.md` §7.44, and raised floors to `quick 1295` (`1281 + 14`) and `gpu 90` (`88 + 2`).

## For the coordinator (`wt-verify` GPU commands)
1. New `PR-M3` & `PR-M2a` GPU memory ledger tests:
   ```powershell
   cargo nextest run -p cav-render --test gpu_memory_ledger
   ```
2. Full GPU tier (at raised floor `gpu 90`):
   ```powershell
   cargo xtask gpu
   ```
