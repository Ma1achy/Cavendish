# TASK-S12-06 report: the Rayleigh half-space kernel

Branch `task/TASK-S12-06` (also `claude/rayleigh-half-space-kernel-vcwqln`). Record: `docs/slices/S12.md` §7.1.

## What was built
`cav_core::rayleigh` (`crates/cav-core/src/rayleigh.rs`, tests in `rayleigh/tests.rs`), with no
scene, no time and no new dependency. It has:
- `HalfSpace { density, poisson, shear_speed }` with `new` and `validate` (X5's ranges, refused in
  words naming the field, ν = 0.5 refused), `rayleigh_speed` and `compressional_speed`.
- `speed_ratio(ν)`, the root of the rationalised secular cubic by bisection, and `gamma(ν)`
  (Harms Eq. 99).
- `Wave::new(&HalfSpace, k, ξ_z)`: the traction-free displacement (Harms Eq. 39 with the corrected
  sign), the dilatation, and the potential, vertical acceleration, vertical gradient and horizontal
  acceleration below (Eq. 97) and above (Eq. 96, 100) the surface. Frame and phase convention are
  in the module's top (z up, amplitude at the phase where the surface displacement is `+ξ_z cos θ`).
- The kernel uses `+ − × ÷ √` and `exp` only; `trig::sin_cos_turns` is for the caller's phase.

## Criteria and results
Criteria were committed before the code (commit "the Rayleigh kernel's criteria", S12.md §7.1).
All nine tests of `cargo test -p cav-core rayleigh` pass; the tenth (`measure_for_the_record`) is
`#[ignore]` and prints the numbers recorded in S12.md §7.1.
Z1 traction ≤ 6.4e-15 (control 1.24, 0.845); Z2 γ, c_R/c_S, β′ = 0.853, subsurface 0.178,
anisotropy 2.207; Z3 layered-sheet sum to ≤ 2.2e-15, jump to 3.6e-16, bulk-dropped control misses
by 54 % to 342 %.

## One discrepancy, recorded and not hidden
The brief's control "B.19 with its root lost is 1.4–1.6× off" is the research's number, but it
compares the acceleration-level coefficient with the potential-level one (1.508, 1.520). At one
level the factor is 1.28 / 1.34 on the coefficients and about 3× on the potential. The test gates
the research's quantity as defined (1.4–1.6) and adds a same-level gate (≥ 1.1) and a potential
gate (> 50 %). No tolerance was moved. My own first criterion text misread the research's quantity;
the correction is marked in §7.1.

## For the coordinator (owner's PC)
- No gpu-tier test, no picture and no demo are involved in this task.
- Nothing needed from `cargo xtask validate`: the validation cases for Z1–Z3 are the cav-core
  tests above; S12-08 adds them to the report.
- Pre-existing failures on the Linux box, if any, are listed in the PR body.

## Docs touched
`docs/ARCHITECTURE.md` (one row; the cav-core line), `docs/extending/a-source.md` (a section on a
source from a closed-form field), `docs/slices/S12.md` §7.1.
