# Plan for draft 7 of the polyhedral-gravity paper: note

Research note of the planner session, 8 December 2026 (branch `paper/plan`), for `TASK-PAPER-01` to `-14`.
The plan itself is [`docs/papers/polyhedral-gravity/PLAN-draft-7.md`](../papers/polyhedral-gravity/PLAN-draft-7.md);
this note is what it rests on. Tags: **\[measured\]** a count or timing made here by a script that is in the
repository; **\[derived\]** arithmetic on measured values or on the draft's own numbers; **\[read\]** a statement taken from a
file of this repository, named; **\[assumed\]** a call of the planner's, listed in the plan §7. No external source is
cited: the plan makes no claim about a published result, a code or a venue that this repository does not
already hold, and every number it quotes from the draft is read from `paper.tex` at draft 6.

## Summary

- Draft 6 is **28 pages** \[measured\]: text and appendices A to D on pages 1–25, references 26–28. By section
  (first page, `sizes.txt`): §1 p1, §2 p3, §3 p5, §4 p10, §5 p18, §6 p21, §7 and availability p24, appendices p24–25.
  The ten-shapes subsection is the largest by words (1164 of 13312 \[measured\], 9 %).
- The draft's own text says where its argument is thinnest \[read\]: the cost verdict is "a model" (§6.2) and the
  layered read "a projection" (§7.1); Earth's rotation is "omitted" and sets a position bias of about 0.1 mm
  (§5.3); the 40-digit comparison has two other codes (§3.3); Table 3 lists the Lean hypotheses (§3.5). Each
  extension in the owner's list closes one of these or widens the scope (plan §1).
- Adding the extensions' sections to draft 6 gives about **43 to 46 pages** \[derived: 28 plus the plan's estimate
  of 15 to 18 pages of new material\]; as two papers, **A about 16 to 19** and **B about 26 to 30** \[derived\]. The new
  sections' lengths are the planner's estimate \[assumed\]: no section exists yet.
- The engine already has what two extensions need \[read, checked in the tree at a70b46d\]: `Rod` and `Sheet`
  (`crates/cav-core/src/analytic/`, S29's analytic bodies, built), graded leaves with exact third moments of a linear
  density (`voxel/graded.rs`, `TASK-S6-07`), and the layered read (`cav-sim/src/world/walk.rs`, `local.rs`; `docs/slices/S5.md`
  §§7, W1–W8). It does not have: Earth's rotation (`TASK-S14-06`), the GPU walk (`TASK-S5-01`, milestone S23), the sway
  research's solver (branch `research/swaying-voxels`, `TASK-S6-30` to `-36`, `TASK-S7-16` to `-18`, not on `main`).

## What was read

`paper.tex` (whole, 1362 lines), `STRUCTURE-draft-6.md`, `README.md` (the table of sources) and the end of
`REVIEW-draft-4.md`; `docs/slices/S5.md` §§ on the walk, the ledger and C3; `docs/research/s29-analytic-bodies.md` (summary),
`s6-density-and-skinning.md` §1 (the exponents), the headings and summaries of `paper-benchmarks.md` and
`paper-boxes-and-precision.md`; `plan/tasks.yaml`, `plan/PROGRESS.md`, `scripts/progress_banner.py`, `xtask/src/tasks.rs`.
The sway research was read from its task list only (a diff of the branch's `plan/tasks.yaml`); the note itself was not read.
The parallel sessions' branches (`paper/codes`, `elements`, `experiments`, `lean`, `rotation`, `worldread`; `referee` had no commit) were read by `git log` and `git diff --stat` against `main` on 8 December, after the plan was drafted: they showed that the world-read session carries the third moments (its criterion W2), that the codes session already builds the 40-digit suite, and that the Lean session is proving the closed form's rounding bounds as well as its derivation; the plan was corrected for each. What each will produce is otherwise taken from the brief.

## Checks made, and the control for each

| check | result | control |
|---|---|---|
| page of each section, `sizes.py` | draft 6's `paper.pdf` has 28 pages \[measured\] | the same script on a PDF with a section removed would shift the heading pages; not run |
| words per section | total 13312 words of `.tex` with markup \[measured\]; they rank, they are not printed words | — |
| `milestone: PAPER` and `TASK-PAPER-nn` against the tools | the quick tier's task check refused `PAPER` and the grid's generator refused the id (`ValueError: task id … is not TASK-Sn-nn`), by reading the code \[read\]; both widened, a control line in `xtask/src/tasks.rs` (`PAPERS` is refused) \[measured: `cargo test -p xtask tasks` passes\] | the refused milestone `PAPERS` |
| the grid with 14 PAPER tasks | draws a PAPER row of 14, 0 done, after the slices \[measured: `progress_banner.py` on the new file\] | no merge commits were given, so none is marked done |
| `sections/plan.tex` | braces and environments balance; every `\ref` but its own `tab:plan` exists in `paper.tex` \[measured\]. **Not compiled**: there is no LaTeX on the cloud box | the editor's build is the check |

## Not verified, and why

- `cargo xtask quick` as a whole: **clippy fails on the cloud box** (`winit 0.30.13`: "the platform you're compiling for is
  not supported") with the changes stashed as well, and pyright reports 4 errors in `python/tests/test_figures.py` (numpy 2.5's
  `ArrayLike`); both are the box's, not this change's \[measured: re-run on the unmodified tree\]. The `xtask` test for the
  task file, `style_check.py` and `cargo fmt --check` pass.
- Whether a cut-cell leaf can already read with its third moment (`-02` begins by checking); whether the
  experiments' geometries are published (`-03`); what the parallel sessions will measure.
- Every venue question: no limit, format or practice was looked up, by design.

## For the next planner

The plan's risks in one line each: the general divergence theorem in Lean may not close; the experiments' geometries may
not be recoverable; the cloud box's timings are not the owner's PC's; density and the suite have no session. If the
owner decides against the split, record it in `plan/PROGRESS.md` and leave `TASK-PAPER-14` unstarted: ids are not reused or removed.
