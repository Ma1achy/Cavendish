# Adding a parameter family or a non-learned baseline

**Example to read:** `crates/cav-infer/src/baseline.rs` (`Bank::build`, `WhitenedBank::best`,
`refine()`, `fit()`) and `Study` in `crates/cav-infer/src/report.rs`, beside `Model` in
`crates/cav-infer/src/likelihood.rs`.

Every learned model in Gradar is judged against two non-learned references (`plan/ML-AND-API.md` §4,
`docs/research/gradar-inference.md` §1–§3): the Cramér–Rao bound where the linear-signal
approximation holds, and a non-learned baseline on the same observables. Both live in `cav-infer`,
which reads scenes on the `f64` CPU path only (`f32` phases lose the third digit of a finite
difference).

## Adding a parameter family to the likelihood toolkit

1. **Add the variant** to `Family` in `crates/cav-infer/src/likelihood.rs` (alongside
   `Family::StraightTrack` and `Family::Oscillator`), stating the reference time, frame and units
   of every parameter. Put mass first whenever the signal is linear in mass, so the mass column of
   the Jacobian is exact (`u(θ′)`, zero finite-difference step).
2. **List its parameters** in `Model::parameters`: name, SI unit (or `°` where the scene spec uses
   degrees) and default central-difference step (`1e-4` m and `1e-4` m/s for tracks). Check the step
   by convergence on `f64` phases (`B2`, `fisher_differences_converge`) before fixing it.
3. **Map `θ` to a body** in `Model::body`: refuse non-finite or degenerate values (such as zero
   speed or non-positive frequency) with `InferError::BadParameters`, and use
   `cav_core::trig::sin_cos_turns` rather than platform `sin`/`cos` when turning angles into axes.
   `Model::unit_phase` reads 1 kg on the empty stage while `Model::phase` adds `Model::background`,
   so known scene matter enters the data and never the Jacobian.
4. **Test the family** in `crates/cav-infer/tests/likelihood.rs`:
   - mass linearity (`fisher_mass_derivative_is_exact`), with `Model::rounded_to_f32` as the
     failing control;
   - `O(h²)` finite-difference convergence (`fisher_differences_converge`);
   - any physical symmetry or null direction of `Model::fisher` (`SINGULAR_BELOW`,
     `one_tower_s_fisher_is_singular_along_rotation`);
   - `Model::log_r_max` scaling as `σ²`.

## Adding a baseline estimator

1. **Whiten through `Sigma`**, never by `1/σ` written out (`crates/cav-infer/src/sigma.rs`):
   `Sigma::whiten`, `Sigma::norm_sq` and `Sigma::colour` turn white, per-tower diagonal and general
   correlated Cholesky covariances into one code path (`whitening_is_the_inverse_covariance`).
2. **Bound every size before reserving memory** (`docs/slices/S11.md` §3.1): parameter counts
   against `MAX_PARAMETERS`, template grids against `MAX_BANK_TEMPLATES`, dense covariances against
   `MAX_DENSE`, returning `InferError::TooMany` (`sizes_are_bounded`).
3. **Keep the estimator blind to the truth.** A template bank or grid (`Study::walker_bank`) must
   be fixed by the search region and prior, never centred on `Study::truth`. Key any Monte-Carlo
   draws by `(seed, STREAM_STUDY_NOISE, index)` through `cav_infer::normal` and run independent
   draws through `parallel_map()` (which uses `cav_sim::pool` and stays bit-identical across thread
   counts: `a_study_is_the_same_on_any_thread_count`).
4. **Check efficiency where the bound is self-consistent, and report elsewhere**
   (`docs/research/gradar-inference.md` §3.1, §8):
   - gate strict CRB attainment on `gated()` (`|log r| ≤ 0.1`), checking `RMSE / √[F⁻¹]ᵢᵢ` (never
     `1/√Fᵢᵢ`), `|bias| / √[F⁻¹]ᵢᵢ` and coverage of the `ONE_SIGMA` `χ²_p` Fisher ellipsoid, with
     a `σ/2` wrong-Fisher control (`infer.baseline_attains_crb.*`, one case a scene so each stays under the validation watchdog:
     `validation_slow_the_baseline_attains_the_crb_*`, `slow_the_bound_with_correlated_noise`);
   - verify global-optimum recovery against fits started at the truth, with a coarser-spacing
     control that misses (`slow_the_bank_finds_the_global_optimum`);
   - for a weak or regularised baseline (grid inversion, rolling-σ masking, notch and excision),
     label it as such in `markdown()` and guard the physical invariant it does keep (mass
     conservation on noiseless data, transient masking rate, target preservation after denoising),
     each with a control arm that breaks the invariant.
