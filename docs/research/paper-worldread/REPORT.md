# Report: Paper: the world read, end to end (8 Dec 2026)

Branches `claude/paper-worldread-y9fsnf` and `paper/worldread`; draft PR to main titled "Paper: the world read end to end".
The file name the head wanted for this report was not given; this is `docs/research/paper-worldread/REPORT.md`.

**What was done.** The layered world read was measured end to end on the paper's five bodies and ten shapes
against the closed form of the same mesh, through AION-10's flight read: pieces near, moments beyond, root
moments far, with and without third moments, at the budget table's tolerances. Note:
`docs/research/paper-worldread.md`; proposed paper text: `docs/papers/polyhedral-gravity/sections/worldread.tex`,
`worldread.bib`, `sections/figures/worldread-*.pdf`, `sections/tables/worldread-*.tex`; data and scripts:
`docs/research/paper-worldread/`; harness: `oracle/tests/worldread.rs` (a CPU test with control arms; the
`ignored` tests write the data). No other engine code was changed.

**Findings.** Accuracy holds: 0 of 1,776 reads above τ = 10⁻⁸ rad (and none at 10⁻⁴, 10⁻⁶, 10⁻¹⁰); 2.5–3.1×10⁻¹⁰ rad
at 1.5 m, 64 times below the table's `Second` value. Third moments: 10–80× at 1.5 m on four of five bodies, 0.4–0.67 of
the quadrupole's root distance on all eight asymmetric shapes, 1.8× the time. Cost: the layered read and the pieces
reads cost more than the whole mesh (6.7 µs a triangle) on every body here that has pieces, by two to three orders
near the surface; `Second` alone beats the mesh once triangles exceed about 0.3 times the cut cells (teapot, Spot,
bracket 1.7–2.9×, scans 13–32×). The ledger is sound but a median 1,537 times the error over 22,738 reads (five bodies
1,619, shapes 1,192; the written "≤ 1,000×" criterion fails); ten reads on the bracket at 30 m exceed it by 8×10⁻¹⁴ rad at
the closed form's rounding. The engine declines the exact pieces of the four dense scans (bunny, dragon, Armadillo,
Buddha) at 4,000,000 clipped triangles; they have `Second` and the root only. A walk over a body's own tree is not built.

**Calls for a second look.** (1) The W2 control (a wrong cell's octupole) was not built; the harness's own
controls guard the read instead. (2) W5's exception list and control were amended before any data run
(`CRITERIA.md`). (3) The 2×10⁻¹² rad rounding allowance was kept, not moved, with ten reads reported above it.
(4) The shapes' pitch is extent/32 and extent/64 with two placements and two directions, fewer than the paper's
five bodies (four, three).

**GPU tier tests and pictures the coordinator must run: none.** No GPU code, shader, demo or validation case was touched.

**Pre-existing failures** (not changed): `cargo xtask quick` stops at `cargo clippy --workspace` (`winit` has no
Linux target here) and pyright (`python/tests/test_figures.py:74`, numpy typing). The new harness is clippy-clean
(`cargo clippy --test worldread -- -D warnings` in `oracle/`), fmt-clean, and its fast test passes.

**Not done.** Nothing was submitted, uploaded or contacted. `paper.tex`, `refs.bib`, `plan/tasks.yaml` and the
README were not edited. The new section was compiled in a stand-alone wrapper only (not with the paper).
