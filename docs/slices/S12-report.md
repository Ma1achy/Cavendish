# S12 brief: report of the planning session (2 Dec 2026)

**Done.** `docs/slices/S12.md` (TASK-S12-04), in the shape of S6's brief: what the owner can newly do,
the design in one page (the site table, the five populations, the Rayleigh-wave ground, the ordering
and the masking), 33 requirements each with a named test, tier, criterion and control arm, the
demo, the budget, what moves out, the task order and the calls worth a second look.

**Also changed.** `plan/tasks.yaml` (TASK-S12-01 to -03 given fuller titles; new TASK-S12-04 to -08;
the file reads and the grid test passes), `plan/PROGRESS.md` (a status section and a "For George"
block with a stated default for every site number), the S12 row of `plan/REBUILD.md` (a pointer),
`plan/IDEAS.md` (what S12 leaves out).

**Found while writing, for the owner's second look.**
- `reference/milestones/M17`'s far-field test (exponent −3 ± 0.1 over 20–80 m) is wrong at h = 12 m:
  Eq. 13's factor has a zero at 17 m and the local slope over 20–80 m runs from +3.5 to −2.8. The
  brief's C2 replaces it.
- The published ~16 % masked fraction cannot be reproduced if a threshold crossing masks a whole
  101-shot window (about 2,450 events a day would mask nearly everything); it needs about 3 shots an
  event. The research note (TASK-S12-05) must read the paper's rule before anyone measures.
- The ~16 % and the rodents' "~50 µrad" are quoted from M17, not re-read; the brief makes the note fix
  their definitions first.
- The site's geometry is defaulted and each default is asked of George; a test keeps it that way.

**Not done.** Nothing was built or measured (no GPU, planning only). `cargo xtask quick` was not run;
only the tasks-file test (`cargo test -p xtask the_progress_grid`) was. No PR opened.
