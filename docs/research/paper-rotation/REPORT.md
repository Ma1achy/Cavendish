# Report: the Earth's rotation in the read (8 Dec 2026)

Branch `paper/rotation`. Note `docs/research/paper-rotation.md`; section `docs/papers/polyhedral-gravity/sections/rotation.tex` (+ `.bib`, `rotation-table.tex`, `figures/rotation.pdf`); data and scripts `docs/research/paper-rotation/`.

- Result: the rotation changes the gradiometer read by 7.9e-3 rad (2.7 t cube, 2 m east; laser fixed to the Earth) or 1.1e-3 rad (laser fixed in inertial space). The paper's 1.0e-3 is one of three terms; the largest is the separation phase (-8.9e-3) it left out. Common to all representations, so the comparisons stand; absolute claims need it modelled.
- Verified: first-order formula = 34-digit full phase to 2e-14 rad (both sequences), textbook Coriolis phase to 7e-9.
- Failed as written: R1 (formula vs `scripts/omitted.py` at 1e-9): they differ by 2.4e-4 rad because that script's trapezoid arms are off at the velocity step; converges to this formula as the grid is refined. Nothing in the paper moves; the criterion was not moved.
- Not implemented in Rust (a `Source` trait change touching every source and the GPU path). No Rust touched, so `cargo xtask quick` not run. No GPU tests or pictures are needed from the coordinator.
- Not edited: paper.tex, refs.bib, tasks.yaml, README table. The editor merges `sections/rotation.*`.
- Open: For George (laser counter-rotated? clouds' horizontal launch velocity?). The AION and MAGIS papers' own treatment of rotation was not read (abstracts only). Inertial-frame equivalence argued, not run. Commit trailer: only the Claude-Session line is used (no model name in commits).
