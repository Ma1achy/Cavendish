# TASK-PY-STYLE: Python in the owner's style

The owner asked (2 Dec 2026) that the Python API, examples and scripts follow `.claude/skills/python-style`.

**Done**
- `scripts/style_check.py`: keyword spacing, banners (92 wide, centred), aligned columns (signatures and field runs),
  private methods as `__name`, the future import, the module docstring, lines of at most 105 characters. `--fix`
  mends spacing; `--self-test` plants each violation and holds that it is caught (the control arm).
- `cargo xtask quick` runs the checker, its self-test and pyright (strict) over `python/` beside clippy
  (`xtask/src/python.rs`, `quick_steps`); floor `quick` 866 to 867 for its test.
- Refactored: `python/` (package and tests), `scripts/`, `docs/slices/S25/invariant/derive.py`, the Python snippet in
  `plan/ML-AND-API.md` (it now narrows with `.value` and `.error`, as `Result` has them). Banners, wrapping, the
  future import in `progress_banner.py` and `derive.py`; the code is the same (AST compared) and output of the
  scripts that could run here is byte-identical.
- The tests' 18 pyright errors under newer numpy and matplotlib stubs are fixed with four typed helpers.

**Signature changes:** none. The package already returned `Result` and had no single-underscore methods.

**Left as written:** `docs/research/**`, `docs/papers/**`, `brand/`, `reference/`. Scripts are not under pyright
(`script_pipeline.py` needs scipy stubs; 56 errors before and after); the checker covers them.

**Not run here:** full `cargo xtask quick` (the workspace's clippy cannot build `winit` on this Linux); run
`cargo xtask quick` on the owner's PC. `script_pipeline.py` could not be run (no scipy). No GPU tests are affected.
Commits carry the session's attribution lines, not the brief's Opus ones.
