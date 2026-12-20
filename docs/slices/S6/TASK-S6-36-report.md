# TASK-S6-36: Sway far merge (`docs/research/sway.md` §4.6, with `TASK-S6-29` and `TASK-S6-35`)

Branch `task/TASK-S6-36`. Brief: `plan/tasks.yaml` `TASK-S6-36`; `docs/research/sway.md` §4.6, `docs/research/sway/CRITERIA.md` (§C1–C2), `docs/research/sway/far_merge.py`, `docs/research/sway/results/far_merge.out.txt`, `docs/research/lod-transitions.md` §10.

> **Strict Pre-registration Notice:** Section 1 below was committed alone in its own commit **before** any source, scene, test, or documentation edit for `TASK-S6-36`, and MUST NEVER be altered afterwards. Any adjustments or findings discovered during measurement belong solely in Section 2+.

---

## 1. Pre-registered pass criteria (committed before any `TASK-S6-36` code edit)

`git log -- docs/slices/S6/TASK-S6-36-report.md` shows this section committed before any Rust or other file was modified on `task/TASK-S6-36`. Thresholds come directly from `plan/tasks.yaml` (`TASK-S6-36`), `docs/research/sway.md` §4.6, `docs/research/sway/CRITERIA.md` (§C1–C2), and `docs/research/lod-transitions.md` §10; none is moved after measuring.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| SFM-1 | **Hierarchical sway far-merge ladder (`FullPieces` → `RigidLean` → `MovingPointMass`) & second-moment ledger (`sway.md` §4.6, `CRITERIA.md` C1–C2, `TASK-S6-29`)** | On the `sway.md` §1/§4.6 `1 925 kg` broadleaf tree (`1 470 kg` stem, `400 kg` branches, `55 kg` foliage, `0.4 Hz` first bending mode) at top sway amplitudes `{0.60, 0.24, 0.06} m` across `d ∈ {10, 15, 20, 30, 50, 100, 200, 400, 800} m` from AION-10: **(a)** merging pieces into `RigidLean` (`L1`, one rigid piece turning about the base so its centre of mass tracks the instantaneous centre of mass `c(t)`) and `MovingPointMass` (`L2`, one point mass `M` at `c(t)`, preserving static rest moments for total-potential reads) achieves `error <= ledger` at **every** distance `10..=800 m` against both the first-order harmonic reference and full moving-source `Reader` flight read; **(b)** the second-moment ledger satisfies `1.0 <= ledger / error <= 1000.0` at **every** distance `10..=800 m` for both `L1` and `L2` | **(a) First-moment ledger control (`far_merge.py`):** `Σ m_i \|u_i - u_c\| G_i + \|u_c\| Σ m_i \|\|D_i - D_c\|\|_w` misses the `<= 1000×` tightness bound at long range (measured `~5e6×` at `800 m`); **(b) Fixed-centre merge control:** ignoring the motion of the centre of mass (`u_c = 0`) errs by the full sway signal (`100 %` relative error) and breaks the second-moment ledger |
| SFM-2 | **Single invisible transition with `lod-transitions` §10 hysteresis** | Deterministic hysteresis selection across `FullPieces ↔ RigidLean ↔ MovingPointMass` (`τ_refine = τ`, `τ_coarsen = τ * coarsen_factor` with default `0.25` providing a `~25 %` dead band in distance for `1/d⁵..1/d⁶` ledgers): **(a)** along a monotone inward or outward radial sweep (`10..=800 m`), each rung boundary transitions **at most once**; **(b)** moving or slightly oscillating an object/tower within the hysteresis dead band (`±10 %` in distance around a boundary) produces **zero** rung flicker; **(c)** repeated evaluations, shuffled tower orders, and multi-thread runs produce bit-identical ledgers and identical rungs; **(d)** whenever `RigidLean` or `MovingPointMass` is active, its merge ledger satisfies `ledger <= τ` | **(a) Zero-hysteresis (`coarsen_factor = 1.0`) control:** small distance perturbations straddling a boundary flicker repeatedly across rungs (`>= 4` transitions); **(b) Merge-inside-distance control:** forcing `RigidLean` or `MovingPointMass` closer than its second-moment ledger permits (e.g. `10..20 m` at `τ = 1e-6 rad`) breaks the `error <= τ` tolerance |
| SFM-3 | **End-to-end `cav-sim::read` far-merge evaluation, second-moment ledger & zero-sway bit-identity** | Physically-promoted `Gait::Sway` rigs in `cav_sim::read::signal` / `signal_of` / `reading`: **(a)** select a per-tower far-merge rung (`FullPieces`, `RigidLean`, or `MovingPointMass`) against the rig's tolerance, evaluating `RigidLean` (one turned `Summary`) or `MovingPointMass` (static rest `Summary` + one moving point at `c(t)`) instead of all per-bone `VoxTree`s while adding the exact second-moment merge ledger (plus any `Summary::bound`) into `Contribution::estimates[at]` / `Signal::estimates[at]`; **(b)** across near-to-far distances on a multi-bone `TreeRigSpec`, `\|ΔΦ_merged - ΔΦ_full_pieces\| <= merge_ledger <= Signal::estimates[at]` and `merge_ledger <= tolerance` at every merged tower; **(c)** `SwayRung::Visual` stays bit-identical to `Gait::Still` with unread `B(d)` in `SwayLedger`, `SwayRung::Physical` keeps `TowerSwayLedger::ledger == 0.0`, and zero-sway / unmerged paths remain 100 % bit-identical | **(a) Forced-too-close merge in `cav-sim::read`:** forcing `MovingPointMass` inside its distance (`15..20 m` at `τ = 1e-6 rad`) violates `error <= τ`; **(b) Fixed-centre merge in `cav-sim::read`:** errs by the full sway oscillation; **(c) Silent-merge control:** omitting the second-moment ledger from `estimates[at]` leaves `estimates[at] < \|ΔΦ_merged - ΔΦ_full_pieces\|` |
| SFM-4 | **Validation cases, source hygiene & workspace verification** | Fast `cav_validate::case!` validation cases cover the sway far-merge second-moment ledger (`error <= ledger` and `ledger / error <= 1000` over `10..=800 m`) and end-to-end `cav-sim::read` far-merge accuracy; zero `unsafe`, zero `banned_calls` in `cav_core::sway`, zero uncatalogued `cav_prof::span!` macros, clean `cargo fmt --all -- --check`, clean `cargo clippy --workspace --all-targets -- -D warnings`, clean `wasm32` check on `cav-app`, and all `cav-core`, `cav-sim`, `cav-engine`, `cav-app --lib`, and `xtask` nextest suites pass | Substituting the first-moment ledger or disabling the second-moment bound fails the `cav_validate::case!` assertion |

---

## 2. Measured Results

> Pre-registration commit SHA: `782f99d5` (`docs(S6): pre-register TASK-S6-36 §1`). Section 1 above was not altered after commit `782f99d5`.

### 2.1 Implementation summary

- **Core second-moment far-merge ladder & hysteresis (`crates/cav-core/src/sway.rs`):**
  - Added `DEFAULT_MERGE_HYSTERESIS_RATIO` (`0.25`), `SwayMergeRung` (`FullPieces < RigidLean < MovingPointMass`, with `is_merged()`), `select_sway_merge_rung`, and `select_sway_merge_rung_with_band` implementing `lod-transitions` §10 hysteresis (`τ_refine = tolerance`, `τ_coarsen = tolerance * coarsen_factor`, rejecting negative/non-finite ledgers).
  - Exposed `finite_vec3` and `norm2` (overflow- and `NaN`-safe), and added `MergeResidualPiece`, `TowerMergeKernel` (precomputing exact 4-point gradiometer flight gradients `D_n` and Hessians `H_n` once per tower), `centre_of_mass_harmonic`, `rigid_lean_harmonics`, `second_moment_ledger_pieces`, `second_moment_ledger_rigid_lean_harmonic`, `second_moment_ledger_point_harmonic`, and `first_moment_ledger_point_harmonic_control` (propagating `NaN` on non-finite or non-positive/zero-sum net mass). All arithmetic uses portable `+ - * / .sqrt()` operations only (`banned_calls`-clean).
- **Sim far-merge planner, source & `cav-sim::read` wiring (`crates/cav-sim/src/{sway_ledger.rs, rig/sway.rs, rig.rs, read.rs, lib.rs}`, `crates/cav-engine/src/forward/wire.rs`):**
  - Added `CompiledSway::far_merge_ledgers` and `CompiledRig::sway_far_merge_ledgers` reusing `cav_core::sway::{finite_vec3, norm2}` and summing the second-moment residual ledger (centroid shift + finite-bone rotation tensor residual `√2 ‖S_i‖_F |δθ_i|`) across the steady mean lean and all `u`/`v` gust harmonics.
  - Added `SwayTowerMergePlan`, `SwayFarMergeRig` (building `kept = 5` rest `Summary` moments + cut/graded internal order-`4..5` bounds via `summary_from_vox_tree`, with `MinDistanceLedgerSource` evaluating `RigidLean`'s invariant rotated `Summary` and cut bounds directly at `r_min = to_segment(centre) - max_cm_shift`, returning `INFINITY` if `r_min <= 0`), and `FarMergeSwaySource` (`RigidLean` via one rotated `Summary` tracking `c(t)`, `MovingPointMass` via one moving `Mass::point` at `c(t)` plus audited `read_to` static rest higher moments `l = 2..=5`, with `with_fixed_centre_control`).
  - Wired `Shaped::SwayMerged(Box<SwayRigTowers>)`, `TowerSwayRead::{Full, Merged}`, `Contribution::merge_estimates`, and `Signal::merge_estimates` into `crates/cav-sim/src/read.rs` and `crates/cav-engine/src/forward/wire.rs`: per-tower rung selection against the rig's tolerance, O(1) per-shot flight reads when merged, **additive** composition of multi-rig far-merge ledgers (`estimates[at] = non_sway_estimates[at] + sway[at] + merge_estimates[at]` with zero subtraction), `TowerSwayLedger::ledger == 0.0` preserved for `SwayRung::Physical`, and bit-identical near (`FullPieces`), `SwayRung::Visual`, and zero-sway paths.

### 2.2 SFM-1..4 pass & control measurements

- **`SFM-1` (`sfm1_second_moment_ledger_brackets_l1_and_l2_and_beats_1000x_across_10_to_800m`, `validation_sway_far_merge_second_moment_ledger`):**
  - `1 925 kg` `sway.md` tree at top amplitude `0.60 m` (`L1`: `RigidLean`, `L2`: `MovingPointMass`):

| `d` (`m`) | `full` (`rad`) | `L1 err` (`rad`) | `L1 led` (`rad`) | `L1 led/err` | `L2 err` (`rad`) | `L2 led` (`rad`) | `L2 led/err` |
|---|---|---|---|---|---|---|---|
| `10` | `4.440e-2` | `3.205e-3` | `2.590e-2` | `8.1×` | `1.313e-2` | `7.731e-2` | `5.9×` |
| `15` | `1.163e-2` | `3.906e-4` | `3.079e-3` | `7.9×` | `1.556e-3` | `9.153e-3` | `5.9×` |
| `20` | `4.107e-3` | `7.913e-5` | `6.177e-4` | `7.8×` | `3.118e-4` | `1.832e-3` | `5.9×` |
| `30` | `8.816e-4` | `7.666e-6` | `5.939e-5` | `7.7×` | `2.997e-5` | `1.758e-4` | `5.9×` |
| `50` | `1.194e-4` | `3.769e-7` | `2.909e-6` | `7.7×` | `1.467e-6` | `8.601e-6` | `5.9×` |
| `100` | `7.606e-6` | `6.024e-9` | `4.641e-8` | `7.7×` | `2.332e-8` | `1.373e-7` | `5.9×` |
| `200` | `4.777e-7` | `9.463e-11` | `7.289e-10` | `7.7×` | `3.635e-10` | `2.159e-9` | `6.0×` |
| `400` | `2.989e-8` | `1.480e-12` | `1.141e-11` | `7.7×` | `5.600e-12` | `3.387e-11` | `6.0×` |
| `800` | `1.869e-9` | `2.311e-14` | `1.783e-13` | `7.7×` | `8.479e-14` | `5.324e-13` | `6.3×` |

  - At top amplitudes `0.24 m` and `0.06 m`, all distances `10..=800 m` similarly stay within `7.7–8.1×` (`L1`) and `5.9–6.3×` (`L2`), with `error <= ledger` against both the linear harmonic reference and full moving-source `Reader` flight reads.
  - **Control (first-moment ledger at `800 m`, `0.60 m`):** ratio `2.64e4×` (`>> 1000×`), failing the tightness bound (`far_merge.out.txt` measured `5.03e6×` from noisier finite differences).
  - **Control (fixed-centre merge `u_c = 0`):** errs by `full` (`100 %` of the sway signal), exceeding `L2 led` at all far-merge distances (`d >= 20 m`: e.g. `4.107e-3 > 1.832e-3` at `20 m`, `1.869e-9 > 5.324e-13` at `800 m`).
- **`SFM-2` (`sfm2_hysteresis_transitions_once_without_flicker_and_rejects_too_close_merge`, `sfm2_sim_rig_hysteresis_single_transition_and_determinism`):**
  - Across monotone `10..800 m` outward and inward sweeps (`coarsen_factor = 0.25`), each rung boundary transitions monotonically at most once; oscillating inside `[0.35 * tol, 0.95 * tol]` or `±10 %` inside the `MovingPointMass` entry dead band produces `0` rung switches (vs `>= 6` switches for zero-hysteresis `coarsen_factor = 1.0`). Multi-thread and repeated reads are bit-identical.
  - **Control (merge inside distance at `15 m`, `0.60 m`, `tol = 1e-6 rad`):** both `L1` (`3.906e-4 rad`) and `L2` (`1.556e-3 rad`) break `tol`.
- **`SFM-3` (`sfm3_rig_far_merge_ladder_and_second_moment_ledger_across_distances`, `sfm3_multi_tower_per_tower_rungs_and_zero_sway_bit_identity`, `sfm3_multi_rig_additive_merge_ledgers_and_non_finite_rig_safety`, `far_merge_ledgers_propagates_nan_on_non_finite_inputs`, `validation_sim_sway_far_merge_end_to_end`):**
  - End-to-end 38-bone `TreeRigSpec::sway_oak` (`u_* = 2.2`, `tol = 1e-6 rad`) in `cav_sim::read::signal`:

| `d` (`m`) | Selected rung | `|ΔΦ_merged - ΔΦ_full|` (`rad`) | Second-moment ledger (`rad`) | `sig_merged.estimates[0]` (`rad`) |
|---|---|---|---|---|
| `15.0` | `FullPieces` | `0.000e0` | `0.000e0` | `2.220e-16` |
| `45.0` | `FullPieces` | `0.000e0` | `0.000e0` | `1.735e-17` |
| `58.5` | `RigidLean` | `7.891e-8` | `9.005e-7` | `9.005e-7` |
| `65.0` | `MovingPointMass` | `1.266e-8` | `5.875e-7` | `5.875e-7` |
| `85.0` | `MovingPointMass` | `2.376e-9` | `1.146e-7` | `1.146e-7` |
| `105.0` | `MovingPointMass` | `1.227e-9` | `3.321e-8` | `3.321e-8` |

  - Direct `FarMergeSwaySource` 38-bone tightness (`L1` / `L2` error vs ledger) & paired controls:
    - `20.0 m`: `L1` `1.472e-5 <= 2.549e-3` (`173.2× > 1e-6 tol`, forced-too-close control fails); `L2` `3.766e-5 <= 2.667e-3` (`70.8× > 1e-6 tol`, forced-too-close control fails); fixed-centre `6.145e-4`.
    - `50.0 m`: `L1` `1.907e-7 <= 2.557e-6` (`13.4×`); `L2` `4.643e-8 <= 3.173e-6` (`68.3×`); fixed-centre `1.993e-5` (`> ledger`); silent-merge control misses `sig_full.estimates[0] < 4.643e-8`.
    - `100.0 m`: `L1` `3.453e-9 <= 3.401e-8` (`9.8×`); `L2` `1.095e-9 <= 4.406e-8` (`40.3×`); fixed-centre `1.161e-6` (`> ledger`).
    - `200.0 m`: `L1` `4.984e-11 <= 7.379e-10` (`14.8×`); `L2` `4.937e-11 <= 9.059e-10` (`18.3×`); fixed-centre `7.320e-8` (`> ledger`).
  - Three-tower array (`near = 12 m`, `mid = -65 m`, `far = -110 m`) selects `[FullPieces, MovingPointMass, MovingPointMass]`, keeps the near tower bit-identical to `tolerance = 0`, bounds every tower in `estimates[at]`, preserves `TowerSwayLedger::ledger == 0.0`, and keeps `dev::point` (`sway == None`) untouched. Two physically-promoted far-merged oaks at the same tower sum their merge ledgers additively in `Signal::estimates[0]` (`max_quad + plan_a.ledger + plan_b.ledger`), while keeping `TowerSwayLedger::ledger == 0.0`.
- **`SFM-4` Verification & Floors:**
  - Merged `origin/main` (`998ff53f`, `quick 2330`); `+9` new quick tests (`cav-core` `+3`, `cav-sim::sway_ledger` `+1`, `cav-sim::sway_far_merge` `+5`), raising `xtask/floors.txt` to `quick 2339`.
  - Final checks run after all edits: `cargo fmt --all -- --check`, `cargo check --target wasm32-unknown-unknown -p cav-app --no-default-features`, `cargo clippy --workspace --all-targets -- -D warnings`, and nextest runs on `cav-core`, `cav-sim`, `cav-engine` (including `--test forward`), `cav-app --lib`, and `xtask` all pass cleanly.
