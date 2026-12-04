# TASK-S25-35 report: `cav-prof`, the profiler's facade

Branch `task/TASK-S25-35`. Notes: `docs/slices/S25.md` §7.34 (design: `docs/research/profiler.md`
§§2, 6.2, 11 `PR-P1` to `PR-P3`). Row `20l`.

## What was built
- **Workspace crate `crates/cav-prof`** (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`; zero
  workspace dependencies, only `web-time` optional behind feature `prof`). Wired into `Cargo.toml`,
  `xtask/src/workspace.rs` (`PLAN`, `MUST_NOT_LINK`, `missing_docs`), and `docs/ARCHITECTURE.md`.
- **Macros and switches (`crates/cav-prof/src/lib.rs`).**
  - `span!` (`L0`, `L1`, `L2`, up to two `u32` arguments, scoped to the enclosing block), `count!`
    (`work` and `state` classes), `gauge!`, and `tag!`; cross-thread `context()` and `adopt(ctx)`
    wired into `cav_sim::pool::run`; `begin_frame()`, `end_frame()`, `register_thread()`, `reset()`,
    and `snapshot()`.
  - Compile-time feature `prof`: enabled by default on native crates (`cav`, `cav-sim`,
    `cav-engine`, `cav-render`, `cav-plot`, native `cav-app`), disabled by default on the web page
    (`cav-app` for `wasm32-unknown-unknown`, verified compiling both off by default and on with
    `--features prof`), and compiled out to zero symbols and dead `if false` type-check stubs under
    `--no-default-features`.
  - Run-time atomic `PROF_STATE` (`Off`, `Counters`, `Spans`, `Detail`): one `Ordering::Relaxed`
    byte load and compare per site; slow paths are `#[inline(never)]` and `SpanGuard` is a 4-byte
    `NonZeroU32` (`size_of::<Option<SpanGuard>>() == 4`) so Windows x64 returns it in `eax` with no
    `sret` stack slot.
- **Buffers, ring, and histograms (`histogram.rs`, `ring.rs`, `overhead.rs`).**
  - 32-byte `SpanRecord` in 4,096-entry (`128 KiB`) per-thread buffers and 128-slot `const`-TLS
    fast counters, drained on buffer fill, `end_frame`, `AdoptGuard` drop, and OS thread exit.
  - 1,900-bucket logarithmic histograms (`7,600 B` per callsite; 70 sub-buckets per octave across
    `1,024 ns .. 2³⁷ ns`, `0.9951 %` bucket width, `const` 120-bit fixed-point threshold lookup
    with no `f64::ln`, percentiles accurate to `≤ 0.5 %`).
  - Bounded 512-frame `FrameRing` capped at `16,384` records per frame (`dropped_spans` counted),
    reusing slot `Vec` capacity across wrap-arounds.
- **`PR-P1` and `prof-poison` in `crates/cav-sim/src/world.rs`.**
  - Wired `read.tower` (`L1`), `read.leaf_block` (`L2`, on both `<= LEAF_BLOCK` and chunked
    `> LEAF_BLOCK` branches), and `read.leaves_read` (`work` counter), plus `cav_prof::poison(x)`
    (`+1 ulp` via `next_up()` when `PROF_STATE != Off`) behind `#[cfg(feature = "prof-poison")]` on
    both leaf-block sum paths and tower ledgers.

## Criteria (written first) and measurements on this PC
Release measurements on the Windows build PC (`2,000,000` iterations, median of 7 interleaved
paired trials; reference frame `p50 = 4.40 ms` from S25 §7.1):

| Exit | Measured | Bound | Pass | Control arm |
|---|---|---|---|---|
| **PR-P1** (`world-box` `≤ LEAF_BLOCK` & terrain `> LEAF_BLOCK`, 1 & 8 threads, `Off`/`Counters`/`Spans`/`Detail`) | 0 bits differ on `signal`, `bundle` (`.npy` + `manifest.json`), and `WorldLedger` | exact bits | **yes** | `--features prof-poison` (and in-process `ProfPoison`) moves `signal+bundle+ledger` (`exit 101`); shifted piece moves all three; source scan forbids `cav_prof::snapshot` in engine crates |
| **PR-P2a** (`State::Off`, 5,000 sites/frame) | `0.65 ns/iter` (`+0.15 ns` paired marginal over `0.49 ns` bare) → `0.78 µs` = **0.018 %** | ≤ 0.10 % | **yes** | Planted 200 ns/site delay → `206.69 ns` = **23.49 %** (fails) |
| **PR-P2a** (`cav.exe` release `.text` size) | `17,569,854 B` (`--no-default-features`) vs `17,586,702 B` (default `prof`) = **+0.096 %** (`+16,848 B`) | ≤ +2.0 % | **yes** | PE `.text` parser verified on synthetic & live binaries |
| **PR-P2b** (`State::Counters`, 3,000 adds/frame) | `5.32 ns/iter` (`+4.83 ns` marginal) → `14.5 µs` = **0.330 %** | ≤ 0.50 % | **yes** | — |
| **PR-P2c** (`State::Spans`, 300 `L0`/`L1` spans/frame) | `88.15 ns/iter` (`+87.68 ns` marginal: `76.95 ns` `Instant` pair + `10.73 ns` push & drain) → `26.3 µs` = **0.598 %** | ≤ 1.00 % | **yes** | Planted 2 µs/span spin → `2,131 ns` = **14.53 %** (fails) |
| **PR-P2d** (`State::Detail`, 1,800 `L0`–`L2` spans/frame) | `+87.68 ns` × 1,800 → `157.8 µs` = **3.587 %** | ≤ 5.00 % | **yes** | — |
| **PR-P2e** (12 alternated pairs, 4.4 ms frame + 300 spans) | 95 % *t*-interval **[+0.54 %, +0.61 %]**, `MDE = 0.056 %` (`Within`) | lower ≤ 1.00 % | **yes** | Planted 2 µs/span spin → `ConfidentlyOver` (fails) |
| **PR-P3** (compiled out, `--no-default-features`) | `cav.exe` carries 0 `cav_prof` / `PROF_STATE` / span strings; probe test passes | 0 symbols | **yes** | Default `cav.exe` carries `read.tower` callsite metadata |

## Honest notes
- Windows `QueryPerformanceCounter` (`web_time::Instant::now() + elapsed()`) costs `76.95 ns` per
  pair on this PC (vs `50.0 ns` on the Linux VM in `docs/research/profiler.md` §2.5); `cav-prof`'s
  own 32-byte push, depth tracking, and 1,900-bucket log-histogram drain add `10.73 ns`, keeping
  `PR-P2c` at `0.598 % ≤ 1.00 %` without needing `unsafe` `rdtsc`. At `87.68 ns/span`, `PR-P2d`'s
  `5.0 %` of `4.40 ms` covers up to `2,509` spans per frame (`1,800` in the 5,000-site harness).
- Timings were recorded on the shared build PC using interleaved paired trials to cancel boost-clock
  drift across concurrent load.
- `quick` floor raised `1105 → 1117` (`+10` in `cav-prof`, `+2` in `cav-sim`).

## For the coordinator
- No GPU tier test, picture, or demo changed (`cav-prof` is pure CPU/wasm instrumentation).
- Reproduce unit & exit tests:
  - `cargo test -p cav-prof -p cav-core -p cav-sim -p xtask`
  - `cargo test -p cav-prof --no-default-features`
  - `cargo test -p cav-sim --lib --features prof-poison pr_p1_profiling_changes_no_bit` (expected to
    fail with `signal+bundle+ledger` mismatch: the `prof-poison` control build)
  - `cargo test -p cav-prof --release measure_pr_p2_on_pc -- --ignored --nocapture`
