# Fix: infer.baseline_attains_crb under the validation watchdog

Branch `fix/crb-case-runtime`. Full account: `docs/slices/S11.md` §7, "Fix: `infer.baseline_attains_crb` under the validation watchdog".

- Before: one case, four scenes, **774 s** single-threaded on the cloud box (206 s / 264–300+ s on the build PC).
- After: four cases, **47, 42, 47, 50 s** (each single-threaded; 186 s together, 4.2× less).
- Same power: 500 keyed draws a scene, tolerance 0.25 (not moved), every requirement and the σ/2 control kept; estimates identical to the printed digits.
- How: a case per scene; the engine's Gauss rule at its first level (`Study::fast`, error at the truth ≤ 2.5e-12 rad, asserted ≤ 1e-8 rad in each case, with a control that fails at AICE y0 = 6 m); forward-difference Jacobians in the fit (reads/draw 73 → 33–40).
- Touches `cav-sim` (`read::with_fixed_rule`, opt-in, thread-local, default off), `cav-infer` (`Model::with_fixed_rule`, `jacobian_forward`, `phase_and_unit`, `Options::forward_jacobian`, `Study::fast`), the tests, floors (slow 81→84, quick 1307→1308), `acknowledged.txt` (old case name split, not dropped).

Checked here: fmt, clippy -D warnings (cav-infer, cav-sim), `cargo test -p cav-infer` (all pass, incl. B5, B6), cav-sim `read::` tests.
Not run: `cargo xtask quick` fails on this Linux box before any test: winit `compile_error` (workspace clippy) and pyright errors in untouched `python/tests/test_figures.py` (numpy typing) — environmental, unrelated.

For the coordinator on the owner's PC: `cargo xtask quick` (confirms floors 1308/84), `cargo xtask validate --report --against <previous tag>` (four new `infer.baseline_attains_crb.*` rows replace the old one; regenerate `docs/validation/`), and time the four cases under load. No GPU test or picture is affected.
