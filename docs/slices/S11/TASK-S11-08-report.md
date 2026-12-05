# TASK-S11-08 — each tower its own noise

Branch `task/TASK-S11-08` (also `claude/s11-08-keyed-noise-5dfv6y`). Full record: `docs/slices/S11.md` §7
(TASK-S11-08). Recipe: `docs/extending/a-noise-kind.md`. Method: `docs/research/s11-keyed-noise.md`.

## What was built
- `cav_core::portable`: portable `ln`, `exp`, AS241 normal quantile, `gaussian(word)` (integers and
  `+ − × ÷ √` only). Streams `STREAM_NOISE_WHITE/TREE/SHARED/LINE` in `cadence`.
- `cav_sim::noise`: `NoiseSpec { seed, white, colour: [Psd], shared: [Shared], drift }` (on `TowerSpec::noise`
  and the array default `ArraySpec::noise`), `Psd::{Power, Lorentzian, Line}`, `NoiseModel`, `TowerNoise`
  (`phase`, `phase_with` + `Sweep`): a pure function of `(seed, stream, tower, shot)` and the readout `Time`;
  coloured noise by the note's keyed bridge tree per OU term (a power law is a log-spaced sum, α = 2 a Wiener term),
  shared noise the same tree keyed by the group, a line with a keyed phase through `time::turns`, a drift a `TimeFunction`.
- `Signal::put_noise` (pool blocks; bits independent of threads), wired into `read::signal_of` and the engine's
  `assemble` (noise left out of every source's key, so editing it recomputes no body); `noise::strip` keeps it out of
  `cav-infer`'s model (a bug that would otherwise put noise in the Jacobian and the background; guarded).
- S29's `Noise` action: TASK-S6-14's events are not in the tree; the hook is `NoiseModel::with_tower`.

## Results (criteria written first in the tests' doc comments; every test has a control arm)
| row | test | result |
|---|---|---|
| N1 | `noise_is_keyed_by_shot` | windows, 1/2/8 threads, five routes to shot 10⁷, one tower's edit leaves the others' bits; controls fail |
| N2 | `two_runs_with_one_seed_are_identical` | all channels equal after RON/JSON; seed + 1 on one tower changes it alone |
| N3 | `validation_slow_the_measured_psd_is_the_model` | worst \|z\| 2.43 / 2.48 / 1.34 / 2.30 (white, 1/f, walk, Lorentzian), line power 1.2494e-7 vs 1.25e-7; controls \|z\| 809, 69 |
| N4 | `shared_noise_has_its_coherence` | worst \|z\| 2.26 (ρ 0.3), 2.13 (ρ 0.7); outsiders at the null; controls > 5 SE |
| N5 | `noise_is_the_same_at_year_twenty_nine` | bit-equal to the longer window; covariance within 4 SE; controls fail |
| tree | `the_trees_are_the_references_bits` etc. | bit-identical to the note's independent Rust/Python digests (OU, OU at year 29, Wiener, 10⁵ Gaussians) |

Cost (release, one thread, `slow_noise_cost_by_kind`): white 35 ns, Lorentzian 354 ns, random walk 440 ns,
1/f over 1e-6…0.3 Hz (18 terms) 6.6 µs a shot. Spans `noise.put`, counter `noise.shots` in `cav-prof`.

## Calls worth a second look
σ of white = `white/√(2·cycle)` (the brief said `/√cycle`; corrected); `Shared` gained a group `seed`; `Drift` is
`{ scale, law }`; N3's low edge is the finer of 10/T_run and 8 Welch resolution elements; the AS241 licence (owner
question, note §8) is open; leaf rule uses the array's shortest cycle.

## For the coordinator (owner PC)
- No GPU code changed. gpu tier: nothing new to run; no pictures. The S11 demo's noise panel (`noise.png`,
  `noise-psd.svg`) is a later task.
- `cargo xtask validate --report` will pick up the new case `sim.noise_psd_is_the_model` (not run here).
- Not run here: the wasm bit check (the page), `cargo xtask quick` whole (system libs for winit could not be installed). Run with nextest on cav-sim, cav-engine, cav-infer, cav-data, xtask: 577 of 580 pass; the 3 failures (`the_s1_scene_files_are_their_builders`, `folders_save_and_cost_nothing_unused`, `short_scenes_keep_their_bits`) fail identically on origin/main (Linux sin/cos), as do 3 cav-core tests (`the_linear_kernel_s_far_slope`, two `validation_c3b`) — the cav-core ones not re-checked on main. Floors raised: quick 1301, slow 83.
