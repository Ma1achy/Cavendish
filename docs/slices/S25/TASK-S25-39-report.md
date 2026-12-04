# TASK-S25-39 report: memory profiling (`cav-prof-alloc`, `MemoryLedger`, GPU ledger and the 8-cycle leak detector)

Branch `task/TASK-S25-39`. Notes: `docs/slices/S25.md` §7.41 (design: `docs/research/profiler.md`
§§3.3, 4.1–4.3, 6, 11 `PR-M1` to `PR-M4`). Row `20p`.

## What was built
- **Workspace crate `crates/cav-prof-alloc`** (`#![warn(missing_docs)]`, zero dependencies):
  - Holds **only** the `GlobalAlloc` pass-through counting allocator (`Counting`: `alloc`, `dealloc`,
    `alloc_zeroed`, and `realloc` delegating unchanged to `std::alloc::System`), 2,048 128-byte
    cache-line-aligned per-thread shards (`alloc_bytes`, `alloc_count`, `free_bytes`, single-writer
    relaxed loads/stores with zero bus-locked RMW on `< 4 KiB` blocks), global atomic peak updates
    on `>= 4 KiB` blocks, span-end sampling (`thread_counters_and_sample_peak`), and `peak_during`.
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
    buffer pushes so user spans record exact per-thread byte and count deltas (`crates/cav-prof/tests/span_allocs.rs`).
- **`MemoryLedger`, `budgets.ron`, and subsystem owners (`crates/cav-prof/src/memory.rs`, `crates/cav-prof/budgets.ron`):**
  - Pure-`std` `MemoryLedger` (preserving `PR-P3`'s zero-`--extern` bare-`rustc` compilation),
    `BudgetTable` (`CapSpec::Owner | CapSpec::Fixed(u64)`, `warn_fraction`), `check_owner_honesty`
    (`PR-M2b`), `check_gpu_ledger_vs_backend` (`PR-M3`), and `evaluate_leak_cycles` (`PR-M2a`).
  - `unaccounted = allocator_live - sum(owners)` (`MemoryLedger::unaccounted_bytes`, signed `i64`
    definition, never tested as a tautology).
  - Plain `resident_bytes(&self) -> usize` helpers in zero-dep `cav-core` (`VoxTree`, `Chunk`,
    `ChunkCells`, `Brick`, `ray::Occupancy`) and `fn memory(&self, ledger: &mut MemoryLedger)`
    across `Octree` (`"octree"`), `WorldStore` (`"world_store"` + `"octree"`), `Streaming`
    (`"streaming"` against `Caps::bytes`), `BODY_MESH_CACHE` (`"mesh_cache.body"`), `WorldGpu`
    (`"mesh_cache.world"`), `Signal` & `Forward` (`"forward"`), `Cache` & `RegionSaver`
    (`"region_cache"`), `WorldSave` (`"world_save"`), `Voxels` (`"voxels.trees"`,
    `"voxels.occupancy"`), `History` (`"history"`), `Engine` (`"journal"` + subsystems), `Painter`
    (`"ui.textures"`), and `Headless`.
- **GPU memory ledger & `wgpu` 30.0.2 cross-check (`crates/cav-gpu/src/memory.rs`, `crates/cav-render/src/tracked.rs`):**
  - Closed 9-kind `GpuMemoryKind` (`WorldBricks`, `ChunkMeshes`, `Indirect`, `Globals`, `Targets`,
    `Readback`, `Staging`, `Ui`, `Other`), `Arc`-guarded RAII `TrackedBuffer` and `TrackedTexture`
    handles (`live_bytes`, `peak_bytes`, `live_count`, `bytes_uploaded`, `buffers_created`,
    `textures_created`), wired across `PaneTarget` (retaining 4x MSAA colour and
    `Depth32FloatStencil8` depth attachments), `SceneBuffers` / `GrowBuffer`, `WorldGpu`,
    `Gpu::read_rgba8` / `read_buffer`, and `cav-plot` `Painter`.
  - Enabled `"counters"` on workspace `wgpu = "30.0.2"` so `Gpu::backend_memory()` polls device
    cleanup (`native.rs` / `web.rs` seam) and reads `device.get_internal_counters()`
    (`hal.buffer_memory + hal.texture_memory`) alongside `device.generate_allocator_report()`.

## Criteria (written first) and measurements on this PC

| Exit | Measured | Bound | Pass | Control arm |
|---|---|---|---|---|
| **PR-M1** (`Counting` overhead, release `CAV_PERF_STRICT=1`) | `< 4 KiB` `4.54 ns`, `>= 4 KiB` `25.69 ns`, weighted **`7.71 ns × 2,323 allocs ÷ 2.27 ms = 0.789 %`**; 12-pair scene run `[-3.44 %, +4.23 %]` (`Unresolved`, `!ConfidentlyOver`) | `≤ 1.00 %` arithmetic & not `ConfidentlyOver` | **yes** | Extra `SeqCst` atomic contention per alloc fails both arithmetic and 12-pair scene runs (`ConfidentlyOver`) |
| **PR-M2a** (8-cycle neutral edit/undo & load/unload, cycles 3–8 OLS) | `live_1 = 159,316,276 B` (`151.94 MiB`); `slope(live) = +680.5 B/cyc`, `slope(unaccounted) = +207.5 B/cyc` | Gate A `≤ 398,290.7 B/cyc` (`0.25 % × live_1`) & Gate B `≤ 262,144 B/cyc` (`256 KiB/cyc`) | **yes** | Dynamic `max(3 × 0.0025 × live_1, 768 KiB)`/cyc trips **both** Gate A & Gate B; `1/3 × Gate B` (`~85 KiB/cyc`) trips **neither** |
| **PR-M2b** (independent owner honesty vs `Counting`) | `octree` **`0.00 %`** (`76,128 B`), `world_store` **`0.24 %`** (`409,256 / 410,229 B`), `streaming` **`0.35 %`** (`50,017 / 49,845 B`), `mesh_cache.body` **`0.00 %`** (`645,928 B`), `forward.signal` **`0.00 %`** (`49,000,208 B`), `world_save` **`0.55 %`** (`56,919 / 57,232 B`), `voxels` **`0.004 %`** (`1,483,412 / 1,483,476 B`) | `|reported - actual| / actual ≤ 10 %` | **yes** | Dishonest owner omitting a `20 %` `Vec` fails (`rel_error = 20.0 % > 10 %`) |
| **PR-M3** (GPU ledger vs `wgpu` 30.0.2 counters) | Unit test verified; `gpu_` hardware tests compiled (`--no-run`) in `crates/cav-render/tests/gpu_memory_ledger.rs` for `wt-verify` | Within `10 % + 4 MiB` of `wgpu` buffer + texture memory | **compiled (GPU run by coordinator)** | Unledgered `64 MiB` `device.create_buffer(...)` exceeds `10 % + 4 MiB` slack and fails `check_gpu_ledger_vs_backend`; leaked 4 KiB buffer at cycle 8 fails `gpu_exact_passed` |
| **PR-M4** (single-source `Caps` & `budgets.ron`) | `budgets.ron` round-trips identically via `ron::from_str` and `BudgetTable::builtin()`; custom `Caps` / budgets propagate via `CapSpec::Owner` | Single source of truth, accurate `Ok`/`Warn`/`Over` | **yes** | Cap set to `1 B` (via owner constructor and via `BudgetTable::with_cap_override`) reports `BudgetState::Over` |

## Floors raised (`xtask/floors.txt`)
- `quick`: `1234 → 1246` (`+12`: `cav-prof-alloc` 3, `cav-prof` 3, `cav-gpu` 1, `cav-memtest` 4, `xtask` 1).
- `gpu`: `85 → 87` (`+2` in `crates/cav-render/tests/gpu_memory_ledger.rs`).

## For the coordinator (`wt-verify` GPU commands)
Per builder guardrails, no `gpu_` tests were executed in the builder session (`cargo test --workspace --tests --no-run` compiled all targets cleanly). Run in `wt-verify` on the `GTX 1660 SUPER`:
1. New `PR-M3` & `PR-M2a` GPU memory ledger tests:
   ```powershell
   cargo nextest run -p cav-render --test gpu_memory_ledger
   ```
2. Full GPU tier (at raised floor `gpu 87`):
   ```powershell
   cargo xtask gpu
   ```
3. Optional strict wall-clock `PR-M1` release check:
   ```powershell
   $env:CAV_PERF_STRICT = "1"
   cargo test -p cav-memtest --release --test memory_profiler_exits pr_m1 -- --nocapture
   ```
