# Report: reproducing published source-mass experiments (8 Dec 2026)

Branch `paper/experiments` (also pushed to `claude/polyhedral-gravity-experiments-w90uh4`); draft PR #432
"Paper: reproducing published source mass experiments". Note: `docs/research/paper-experiments.md`.

**Done.** Rosi et al. 2014 rebuilt as Cavendish scenes (24 cylinders, configurations C and F) and read with the
experiment's instrument; no engine change. Engine = independent script to 9.4e-14 rad. Polyhedral prisms converge as
N^-4 (criterion's 4x per doubling not met: 16x; absolute bounds met). Cylinders-only C-F = 0.53072 rad against the
0.53151 the text implies (1.5e-3; limited by the text: mass "about 516 kg", share "97.0 %", the atoms' height at
1e-3 per mm). Four of six Table-1 sensitivities do not match; the model is flat in the clouds' height 4.9 mm from the
stated reference (post-hoc). Asenbaum 2017: indicative only, -0.63 rad against 1.0 rad with assumed bricks.

**Not done / incomplete.** Supports (2.8 %), individual cylinder masses, density map, detection weighting, the apogee
reference. Fixler 2007 and Overstreet 2022 not opened; Lamporesi 2007 (RSI) and the Asenbaum supplement are the ones to
ask for (PROGRESS.md, "For the owner").

**Calls worth a second look.** (1) The wavelength is matched by an atom-mass rescaling in the scene (the scene format
has no wavelength field); a field would remove it. (2) The cloud sizes (3 mm, 3 and 6 mm/s) are assumed to be those at
the interferometer. (3) Sign convention of the phase is the engine's; the paper's is not stated.

**For the coordinator to run on the owner's PC.** No GPU-tier test or picture: nothing here touches Rust, the GPU or the
app. The CPU runs are reproducible with the commands at the end of the note (`cav run`, release build).

**Files.** `paper.tex`, `refs.bib`, `plan/tasks.yaml` and the README table are untouched; the editor merges
`sections/experiments.tex`, `sections/experiments.bib`, `sections/experiments/rosi.pdf` and `rosi-table.tex`.
`cargo xtask quick`: see the line at the end of this file.

**`cargo xtask quick` (8 Dec 2026, this cloud box):** fmt passed; the run then stopped at
`python_is_typed_and_its_tests_pass` with 4 pyright errors, all at `python/tests/test_figures.py:74`
(`ArrayLike` partially unknown): a file this branch does not touch (`git diff origin/main` is empty for `python/`,
`crates/`, `xtask/` and `scripts/`), most likely the newest pyright against this box's numpy stubs. Recorded as
pre-existing on this box; not changed. No Rust was touched, so no further tier was run.
