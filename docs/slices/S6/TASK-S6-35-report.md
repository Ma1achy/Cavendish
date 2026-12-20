# TASK-S6-35: The sway promotion rule and the ledger line (`docs/research/sway.md` §1)

Branch `task/TASK-S6-35`. Brief: `plan/tasks.yaml` `TASK-S6-35`; `docs/research/sway.md` §1, `docs/research/sway/CRITERIA.md` (§A2), `docs/research/sway/signal_sizes.py`, `docs/research/sway/results/signal_sizes.out.txt`.

> **Strict Pre-registration Notice:** Section 1 below was committed alone in its own commit **before** any source, scene, test, or documentation edit for `TASK-S6-35`, and MUST NEVER be altered afterwards. Any adjustments or findings discovered during measurement belong solely in Section 2+.

---

## 1. Pre-registered pass criteria (committed before any `TASK-S6-35` code edit)

`git log -- docs/slices/S6/TASK-S6-35-report.md` shows this section committed before any Rust or other file was modified on `task/TASK-S6-35`. Thresholds come directly from `plan/tasks.yaml` (`TASK-S6-35`), `docs/research/sway.md` §1, and `docs/research/sway/CRITERIA.md` (§A2); none is moved after measuring.

| # | Property | Pass criterion | Paired failing control (must fail the same check) |
|---|---|---|---|
| SPR-1 | **Exact first-order promotion bound `B(d) = Σ m_i \|U_{rz,i}\| G_i` on the `sway.md` tree across `5..100 m` (`sway.md` §1, `CRITERIA.md` A2)** | Using the exact flight-quadrature gradient gain `G_i(tower, s_i) = (G m_A / ħ) Σ_n w_n \|D_{n,i}\|` (with exact near-field `1/r³` denominators across all four arm points at every flight node, no `1/d⁴` approximation) and the `sway.md` / `signal_sizes.py` `1 925 kg` broadleaf tree (`1 470 kg` stem, `400 kg` branches, `55 kg` foliage, `0.1 m` tip sway at `0.4 Hz`) at `d ∈ {5, 7, 10, 20, 30, 100} m`: **(a)** `B(d)` is `>=` the true read oscillation amplitude `\|ΔΦ\|` (both first-order harmonic amplitude and full moving-source `Reader::read` flight amplitude) at every distance; **(b)** `1.0 <= B(d) / \|ΔΦ(d)\| <= 10.0` at every distance in `5..=100 m` (matching `signal_sizes.out.txt`'s `1.34` to `3.22` range); **(c)** `G(30 m, z=6 m)` and `G(100 m, z=6 m)` match `signal_sizes.out.txt` (`5.744e-6`, `4.789e-8` within `1e-3` relative) and the fitted far-field `1/d⁴` exponent is `≈ 3.98` | **(a) Far-field `1/d⁴` law inside `10 m`:** fitting `G_far(d) = C / d^α` at `30 m` and `100 m` and evaluating inside `10 m` (`3.0 m` and `1.5 m` at `z = 6.0 m`) over-predicts the exact near-field gain `G` by `>= 3.5×` at `3.0 m` (measured `×4.1`) and `>= 12×` at `1.5 m` (measured `×15.4`), and is explicitly rejected by the near-field bound validator/classifier; **(b) Under-scaled `0.5 × B` control:** halving `B` violates `B >= \|ΔΦ\|` |
| SPR-2 | **Crosswind motion of a vertical tower scores `0` (`sway.md` §1, `plan/tasks.yaml`)** | Projecting each mass element's displacement `U_i` onto the vertical tower's radial-vertical meridian plane `(e_r, e_z)` yields **exact `0.0` rad** (`to_bits() == 0.0_f64.to_bits()`) for purely azimuthal / crosswind motion (`u_r = 0, u_z = 0`, including point masses at `(d, 0, z)` moving along `±y`, an azimuthal tangent ring, and `signal_sizes.py`'s flag moving crosswind in `y` at all `d ∈ 1.5..=100 m`), while radial or vertical motion of the same amplitude yields `B > 0` | **Unprojected `\|U\|` control:** scoring `Σ m_i \|U_i\| G_i` without projecting onto `(e_r, e_z)` scores the same crosswind motion `> 0` (`>> 1e-6 rad` near the tower) instead of `0.0` |
| SPR-3 | **Deterministic pure-function promotion (`Physical` vs `Visual`) with zero flicker between rungs (`sway.md` §1)** | `classify_sway(bounds, tolerance)` promotes an object to `SwayRung::Physical` iff `B(d) > tolerance` (`1.0e-6` rad default population tolerance) at **any** tower the scene/world has (or if any bound is non-finite), and `SwayRung::Visual` otherwise; evaluating promotion across repeated calls, shuffled tower evaluation order, varying thread counts (`1, 2, 4`), varying camera positions, and varying time instants returns the exact same `SwayRung` and bit-identical per-tower `B(d)` (`0` differing bits, `0` rung flicker); on a multi-tower array where one tower sees `B > tolerance` and another sees `B <= tolerance`, the object is promoted to `SwayRung::Physical` globally | **(a) Camera/view-dependent or hysteresis-only control:** flipping promotion on camera distance or alternating history breaks pure-function invariance; **(b) Single-tower-only check:** checking only tower `0` (`B_0 <= tolerance`) when tower `1` has `B_1 > tolerance` fails to promote to `Physical` |
| SPR-4 | **Unread visual-sway ledger line in the tower's budget (`cav-core`, `cav-sim`, `cav-engine`)** | In `cav_sim::read::signal` / `signal_of` / `reading` and `cav_engine` (`SignalReply`, `ReadingReply`, `sway_text`, `sway_badge`, `bundle` `manifest.json` & `error_estimate.npy`): **(a)** a `Gait::Sway` rig classified as `SwayRung::Visual` (`B <= tolerance` at every tower) is evaluated at its rest geometry (`Gait::Still`, bit-identical `gradiometer`, `lower`, `upper` to `Gait::Still`) and records its exact unread bound `B_d` in `Signal::sway` (`SwayLedger` / `TowerSwayLedger`) AND adds `B_d` into tower `d`'s `Signal::estimates[d]` (and `error_estimate.npy`), summing across multiple visual-only swaying objects in the scene; **(b)** for any visual-only swaying tree/object, the true read shift `\|ΔΦ_physical - ΔΦ_rest\|` is bounded by `<= TowerSwayLedger::ledger <= Signal::estimates[d]` at every tower; **(c)** a `Gait::Sway` rig promoted to `SwayRung::Physical` (`B > tolerance` at any tower) is evaluated physically with full moving-bone `Gait::Sway` gravity and records `0.0` unread sway in `TowerSwayLedger::ledger` (`physical_objects >= 1`, `visual_objects == 0`); **(d)** scenes with zero swaying objects leave `Signal::sway == None`, `Signal::estimates` and all `.ron`/`.json`/`short_scenes` bytes 100 % bit-identical | **(a) Silent-drop visual control:** reading a visual-only swaying rig at rest without recording `B_d` in `SwayLedger` / `estimates[d]` leaves `estimates[d] < \|ΔΦ_physical - ΔΦ_rest\|` (unaccounted unread mass motion); **(b) Demoted-physical control:** forcing a physical (`B > tolerance`) tree onto the rest pose breaks `\|ΔΦ_physical - ΔΦ_rest\| <= tolerance` |
| SPR-5 | **Validation cases, bit-exact hygiene & tier checks (`cav-core`, `cav-sim`, `cav-engine`)** | Fast `cav_validate::case!` validation cases cover the sway promotion bound (`sway.md` tree `1.0 <= B / \|ΔΦ\| <= 10.0` across `5..100 m` and `1/d⁴` near-field rejection) and the unread sway ledger bound (`\|ΔΦ_physical - ΔΦ_rest\| <= ledger`); zero `unsafe`, zero uncatalogued `cav_prof::span!` macros, clean `cargo fmt --all -- --check`, clean `cargo clippy --workspace --all-targets -- -D warnings`, and all `cav-core`, `cav-sim`, `cav-engine` nextest suites pass | Removing or corrupting a validation bound fails the `cav_validate::case!` assertion |

---

## 2. Measured Results

> Pre-registration commit SHA: `b06d7fef` (`docs(S6): pre-register TASK-S6-35 §1`). Section 1 above was not altered after commit `b06d7fef`.

### 2.1 Implementation summary

- **Core promotion bound & classifier (`crates/cav-core/src/sway.rs`, exported via `crates/cav-core/src/lib.rs`):**
  - Added `DEFAULT_POPULATION_TOLERANCE_RAD` (`1.0e-6` rad), `NEAR_FIELD_CUTOFF_M` (`10.0` m), `SwayRung::{Visual, Physical}`, `SwaySample`, `HarmonicSwaySample`, `radial_vertical_displacement`, `radial_vertical_complex_displacement`, `bound_gain`, `bound_point`, `bound_samples`, `bound_harmonic_samples`, `bound_projected`, `first_order_harmonic`, `classify_sway`, `far_field_gain_fit`, and `eval_far_field_gain_checked`.
  - Uses exact near-field `1/r³` four-arm gradient gain across the tower flight quadrature (`Reader::visit(0, &[], ...)`), projects mass displacement strictly onto the vertical tower's `(e_r, e_z)` meridian plane (`u · e_φ == 0` gives bit-exact `0.0`), rejects `far_field` `1/d⁴` evaluation inside `10.0 m`, and uses only portable `+ - * / .sqrt()` and `cav_core::trig::sin_cos_turns` arithmetic (`banned_calls`-clean).
- **Sim promotion, rest-pose fallback & ledger (`crates/cav-sim/src/sway_ledger.rs`, `read.rs`, `bundle.rs`, `rig.rs`, `rig/sway.rs`, `rig/tree.rs`, `paths.rs`, `lib.rs`):**
  - Added `SwaySpec::tolerance: Option<f64>` (validated in `0.0..=1.0`, `skip_serializing_if = "Option::is_none"` so `Gait` size stays `40 B` and existing `.ron`/`.json` bytes stay bit-identical), `CompiledSway::projected_samples`, `CompiledRig::sway_projected_samples`, and `Rigged::from_compiled_trees`.
  - Added `TowerSwayLedger`, `SwayLedger`, `SwayPromotion`, `evaluate_sway_samples`, `promote_rig_with`, `promote_rig`, and `visual_material_sway_bound`.
  - Wired `sway: Option<SwayLedger>` into `Contribution`, `Signal`, `ReadingAt`, and `bundle::manifest_of`. In `cav_sim::read::signal`, static `Gait::Sway` rigs are promoted globally across all towers in the array (`readers.of(at)`): `SwayRung::Visual` evaluates the rest pose (`Gait::Still`) and records `B(d)` in both `Signal::sway` (`TowerSwayLedger::ledger`) and `Signal::estimates[d]`; `SwayRung::Physical` evaluates full moving `Gait::Sway` gravity with `ledger = 0.0`. Zero-sway scenes leave `Signal::sway == None` and all estimates bit-identical.
- **Engine & app wiring (`crates/cav-engine/src/{command.rs, forward/wire.rs, engine.rs, console.rs, lib.rs}`, `crates/cav-app/src/shell.rs`):**
  - Added `sway: Option<SwayLedger>` to `SignalReply` and `ReadingReply`, serialised over the forward wire protocol (`CONTRIBUTION` / `READING`), and added `sway_text` / `sway_badge` formatting helpers.

### 2.2 SPR-1..5 pass & control measurements

- **`SPR-1` (`spr1_bound_brackets_sway_md_tree_and_rejects_far_field_law_inside_10m`, `validation_sway_promotion_bound_matches_tree_range`):**
  - Measured `sway.md` tree (`1 925 kg`, `0.1 m` tip sway at `0.4 Hz`) ratios `B / |ΔΦ|`:

| Distance `d` (`m`) | First-order `amp_lin` (`rad`) | Full flight `amp_full` (`rad`) | Bound `B(d)` (`rad`) | `B / amp_lin` | `B / amp_full` |
|---|---|---|---|---|---|
| `5.0` | `4.021e-2` | `4.021e-2` | `1.249e-1` | `3.11` | `3.11` |
| `7.0` | `1.989e-2` | `1.989e-2` | `4.332e-2` | `2.18` | `2.18` |
| `10.0` | `7.400e-3` | `7.400e-3` | `1.285e-2` | `1.74` | `1.74` |
| `20.0` | `6.845e-4` | `6.845e-4` | `9.814e-4` | `1.43` | `1.43` |
| `30.0` | `1.469e-4` | `1.469e-4` | `2.026e-4` | `1.38` | `1.38` |
| `100.0` | `1.268e-6` | `1.268e-6` | `1.697e-6` | `1.34` | `1.34` |

  - Paired far-field `1/d⁴` control inside `10 m`:
    - `d = 3.0 m`: `true_G = 1.318e-2`, `far_G = 5.437e-2` (**`×4.13` over-prediction**; rejected by `eval_far_field_gain_checked`).
    - `d = 1.5 m`: `true_G = 5.557e-2`, `far_G = 8.556e-1` (**`×15.40` over-prediction**; rejected by `eval_far_field_gain_checked`).
- **`SPR-2` (`spr2_crosswind_motion_of_vertical_tower_scores_zero`):** Purely azimuthal crosswind motion scores bit-exact `0.0` (`0.0_f64.to_bits()`) across point masses, tangent rings, and the crosswind flag across `1.5..=100 m`; the unprojected `|U|` control scores `> 0`.
- **`SPR-3` (`spr3_promotion_is_pure_deterministic_and_checks_any_tower`):** Repeated calls, shuffled tower order, camera shifts, and multi-thread evaluations return bit-identical bounds (`0` differing bits) and identical `SwayRung` (zero flicker); a two-tower array promotes globally to `SwayRung::Physical` when either tower exceeds tolerance.
- **`SPR-4` (`spr4a_...`, `spr4b_...`, `validation_sway_unread_ledger_bounds_physical_shift`, `sway_ledger_is_carried_over_wire_and_reported_in_replies_and_text`):**
  - Gentle oak at `85 m` (`SPR-4a`): `true_shift = 1.150e-7 rad <= B = 1.537e-7 rad <= 1e-6 rad` (`SwayRung::Visual`, rest baseline estimate alone `1.301e-18 rad`), so the unread ledger (`1.537e-7 rad`) brackets the unread physical shift; sums cleanly across multiple visual rigs, stays `0.0` ledger when promoted to `SwayRung::Physical`, serialises into `manifest.json` / `error_estimate.npy`, and round-trips through `cav-engine` wire & text replies.
- **`SPR-5` Verification & Floors:**
  - New quick tests (`+8` total, `quick` floor `2298 -> 2306`): `cav-core` `+4`, `cav-sim` `+3`, `cav-engine` `+1`.
  - Verified with `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo xtask quick`, and `cargo nextest run -p cav-core -p cav-sim -p cav-engine -E 'not test(gpu_) and not test(slow_)'`.
