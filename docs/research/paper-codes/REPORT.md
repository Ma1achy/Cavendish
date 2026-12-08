# Report: `paper/codes` (CODES), 8 Dec 2026

Branch `paper/codes` (also `claude/polyhedral-gravity-codes-4jgz36`). Draft PR "Paper: more independent implementations".

**Done**
- Five new sources of numbers run on the paper's bodies and points against 40 digits: GraPly (git `dec17c5`, GPL-3.0),
  geoana 0.9.0 (MIT), Fatiando a Terra 0.5 `prism` and `polyprism` (BSD), and the Werner & Scheeres form in numpy with a 2×2
  ablation; plus a point-mass and a mascon control. ESA 3.4.1 and Harmonica 0.7.0 rerun. Licence and version of each in the note §1.
- Result: every published code is ε(R/s)³ (fitted slope 2.9–3.1), the paper's form ε(R/s)² (1.9–2.0); the ablation shows the
  logarithm does it first and the numerator only after. Near an edge Cavendish and Harmonica are exact, the others lose digits.
- Benchmark suite `docs/research/paper-codes/suite/` (7 bodies, 30–36 points, 40-digit values, `check.py` with a control arm, a worked example,
  README). Not published.
- Note `docs/research/paper-codes.md`; section text `docs/papers/polyhedral-gravity/sections/codes.tex` (+ `codes.bib`, 2 figures, 3 tables);
  criteria written first (`paper-codes/criteria.md`); one line in `plan/PROGRESS.md`.

**Criteria that failed, as reported** (note §7): C2 for GraPly (1.3e-12 vs 1e-12) and Fatiando `polyprism`; C0 for `polyprism` (1e-8, a code floor);
C5's point-mass half for symmetric bodies; C6 for every code but Cavendish and Harmonica. No tolerance was moved.

**Not touched:** `paper.tex`, `refs.bib`, `plan/tasks.yaml`, the README's table. No Rust changed (only `kernel_bench`, a separate workspace, was built), so
`cargo xtask quick` was not run; no gpu, demo or validate tier.

**Checked here:** `codes.tex` compiled in a stub document with `pdflatex` and `bibtex` against `refs.bib` + `codes.bib` (no errors, no overfull boxes
after the far table was resized); not compiled inside `paper.tex`. `suite/check.py --self-test` exits 0. `check_mascon.py` passes with its control arm.

**For the owner** (nothing was sent to anyone)
1. The suite's licence and whether it is released: the repository has no `LICENSE` file at its root.
2. GraPly's wrong value at 1e-9 m above a face of two turned bodies (note §3.3) may be worth a report to its authors; not contacted. A fuller scan first.
3. Ren et al. 2018 (*Geophysics* 83(1)) is cited by GraPly's README and not confirmed; it is not in `codes.bib`. geoana has no citable DOI.
4. Cavendish's numbers here are a Linux run and differ by up to ×1.6 from the paper's Windows run (same class); the editor should regenerate one table on one machine.

**For the coordinator:** no gpu-tier test or picture is needed. Conflicts: none expected (new files plus one inserted block in `plan/PROGRESS.md`).
