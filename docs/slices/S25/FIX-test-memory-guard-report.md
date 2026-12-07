# Fix: test tiers memory-safe — report

Branch `fix/test-memory-guard`. Full account: `docs/slices/S25.md` §7.49.

**Done**
- Measured the peak resident set of each test (quick 1,195, slow 75, oracle crate 77, validate 119 as
  a subset; one process a test, `wait4` `ru_maxrss`, debug build, 4-core Linux box): median 18 MB,
  heaviest 1,787 MB (`slow_the_rings_miss_their_tolerance_at_half_the_radii`); 23 tests are over 340 MB.
- `.config/nextest.toml`: `threads-required` bands (2 to 6 slots of 512 MB) by the rule
  `ceil(1.5 x peak / 512 MB)`, stated at the head of its memory section; gpu tests 2 slots, the town
  flights 6 (estimates, unmeasured).
- `xtask/src/guard.rs`: reads free physical memory (Linux `MemAvailable` and cgroup, Windows CIM),
  budget 12 GB (`CAV_MEM_GB`), lowers `NEXTEST_TEST_THREADS` and `CARGO_BUILD_JOBS` to fit, prints
  the choice; `CAV_JOBS` still overrides. A lock in the temp directory (OS file lock) makes a second
  tier wait and say so; checked end to end with two `xtask` processes.
- 11 tests with controls (chooser, invariant sweep, lock, waiter, parsing, config vs measured peaks,
  config names exist). quick floor 1361 -> 1372 for them. No test, tolerance or timeout weakened.

**Checks run here:** `cargo fmt --check`, `cargo clippy -D warnings` for xtask and the workspace
without `cav-app`, `scripts/style_check.py`, the quick filter through nextest without `cav-app`
(1,148 run, 6 fail: `the_linear_kernel_s_far_slope`, two `validation_c3b_s_*`,
`the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`,
`short_scenes_keep_their_bits`; these are in code this branch does not touch and fail on Linux:
pre-existing, not investigated). `cargo xtask quick` itself cannot finish here: `cav-app` does not
compile on Linux (winit has no window system feature), so its clippy step fails; pre-existing.

**For the coordinator on the owner's PC**
1. `cargo xtask quick` (floor now 1372; raise if it says so), then `cargo xtask gpu`, `slow`,
   `oracle`: look for the printed "xtask: N test threads and M cargo jobs (...)" line.
2. Run `scripts/test_peak_memory.ps1 -Filter 'test(gpu_)'` (untested PowerShell) and set each gpu
   test's `threads-required` from it. The gpu tier's 106 tests are unmeasured; no gpu test, demo or
   picture was run.
3. Start two tiers at once to see the second wait.
4. Judgement calls worth a second look: budget 12 GB and reserve 3 GB; slot 512 MB, job 2 GB; the 1.5
   margin; the lock lives in the temp directory so worktrees share it.
