# TASK-S11-05 — `cav-infer`: likelihood toolkit, baseline (a), CRB table and `cav bench crb` (report)

Branch `task/TASK-S11-05`. Full record: `docs/slices/S11.md` §7, "TASK-S11-05".

## What was built and refined

- **`crates/cav-infer`**:
  - `linalg.rs`: dense `Matrix`, `cholesky` (`NotPositiveDefinite` below `1e-14` of peak diagonal), and one-sided Jacobi `svd` for accurate small singular values on singular Fisher matrices.
  - `sigma.rs`: `Sigma::{White, Diagonal, Dense}` (`MAX_DENSE = 4096`), `whiten`, `colour`, `whiten_matrix`, `inner`, `norm_sq`, `scaled`, `restricted`, ready for `TASK-S11-08`'s `NoiseSpec`.
  - `likelihood.rs`: `Model` over `cav_sim::read::signal_of` (`f64` CPU only), separating static scene `background` from the 1 kg target `stage` so known scene matter enters the data and never the Jacobian; `readout_times` in `cav_core::time::Time`; `Family::{StraightTrack, Oscillator}` using `cav_core::trig::sin_cos_turns`; `jacobian` (`MAX_PARAMETERS = 64`, exact mass column); `fisher` (`crb = √[F⁻¹]ᵢᵢ` via unit-norm-column SVD); `log_r_max` (Vallisneri's check).
  - `baseline.rs`: `Prior`, `Axis` (`Scale::Linear` and `Scale::Log`, power-of-two log intervals via repeated `sqrt`), `BankSpec`, `Bank::build` (`MAX_BANK_TEMPLATES = 1_000_000`, parallelised over `cav_sim::pool` with `on_threads(1)` per worker), `WhitenedBank` (mass profiled out after subtracting `Model::background`), damped bounded Levenberg–Marquardt `refine` (fixed premature convergence under heavy trust-region damping `λ > 1` inside curved mass–range valleys), per-tower `chi2_per_tower`, and `fit`.
  - `report.rs`: keyed Box–Muller `normal` (via `cav_core::cadence::unit` and `cav_core::trig::cos_turns`), `Study` with a truth-independent 5,525-template corridor bank (`13 × 17 × 5 × 5`, `y₀` log-spaced on `5.2–65.2` m), `web_time::Instant` timings, `gated`, and `markdown`.
- **`crates/cav`**: wired `cav bench crb [--draws 500] [--preset aion10|aice|both] [--y0 ...] [--threads <n>] [--coarse <n>] [--out <file.md>]` (`bench.rs`, `main.rs`, `tests/cli.rs`).
- **Tests, validation case and docs**:
  - B4 declared with `cav_validate::case!` as `validation_slow_the_baseline_attains_the_crb` (`infer.baseline_attains_crb`), grouped in `.config/nextest.toml`'s `whole-machine` test group alongside B5 and B6's whitening test; `[profile.dev.package.cav-infer] opt-level = 2` in `Cargo.toml`.
  - Removed throwaway `crates/cav-infer/examples/probe.rs`.
  - Added `docs/extending/a-baseline.md` (held by `xtask`'s `the_recipes_name_things_that_exist`), updated `docs/extending/README.md`, `docs/ARCHITECTURE.md`, `docs/slices/S11.md` §7, and `xtask/floors.txt` (`quick 1116`, `slow 80`).

## Key measurements (`cav bench crb --draws 500 --threads 8`, release)

- **Wall time (`T6` ≤ 10 min)**: `436.15 s` (`7.27 min`) across all 10 walker rows (`y₀ = 8, 15, 30, 45, 60` m on `AION-10` and `AICE`, 5,000 draws total, `5,000 / 5,000` converged, `0` on the box):
  - **Bank**: `56.05 s` (`12.9 %`, `986 templates/s` overall: `1,098/s` on `AION-10`, `897/s` on `AICE`).
  - **Fisher + `|log r|`**: `0.416 s` (`0.1 %`, `9` Fisher reads/window, `29` with `|log r|`).
  - **Matched filter + Gauss–Newton**: `379.65 s` (`87.1 %`, `72.9 reads/draw`).
- **Exits**:
  - `B1` (`fisher_mass_derivative_is_exact`), `B2` (`fisher_differences_converge`), `B3` (`one_tower_s_fisher_is_singular_along_rotation`), `X8` (`sizes_are_bounded`): pass with failing controls.
  - `B4` (`validation_slow_the_baseline_attains_the_crb`): all four `y₀ = 8, 15` m scenes on `AION-10` and `AICE` have `|log r| ≤ 1.77e-4`, `RMSE/CRB ∈ [0.905, 1.030]`, `|bias|/CRB ≤ 0.081`, coverage `0.676–0.694` (`σ/2` control `1.81–2.06`).
  - `B5` (`slow_the_bank_finds_the_global_optimum`): `0 / 300` misses at SNR 40 (`4×` coarser 80-template control: `300 / 300` misses).
  - `B6` whitening algebra (`whitening_is_the_inverse_covariance`, `slow_the_bound_with_correlated_noise`): `RMSE/CRB ∈ [0.954, 1.032]`, `|bias|/CRB ≤ 0.042`, coverage `0.720` (diagonal-`Σ` control fails); full `NoiseSpec` wiring follows `TASK-S11-08`.

## For the coordinator

- No GPU or rendering code was touched.
- `validation_slow_the_baseline_attains_the_crb` adds validation case `infer.baseline_attains_crb`; run `cargo xtask validate --report` when regenerating the slice's validation report.
