# S7 brief: report (2 Dec 2026, cloud planning session, no GPU)

**What was written.** `docs/slices/S7.md`, in the shape of S6.md: what the owner can newly do, design
on a page, 53 requirement rows each with a named test, tier, criterion and control arm (§3), the
bounds table (§3.1), six open points with their decision rules fixed first (§3.2), demo, budget, what
moves out (§6), task order (§8), calls worth a second look (§9).

**The split (proposed, at the top of the brief).** S7 keeps rigid dynamics, voxel contact, sleeping and
tracks. New S30 "Things that break" takes destruction, the support pass and debris; its eight rows are
drafted in S7 §6. `million-bodies` leaves for `plan/IDEAS.md` (needs its own research note). If the
owner rejects the split, S7 §1's opening says how it folds back.

**Files changed.** `docs/slices/S7.md` (new); `plan/tasks.yaml` (TASK-S7-01 to -06 retitled or moved,
TASK-S7-07 to -14 and TASK-S30-01 to -04 added; valid YAML, no id reused, the progress grid draws);
`plan/REBUILD.md` §9 (S7 row narrowed, S30 row added, the order note); `plan/PROGRESS.md` (a section);
`plan/IDEAS.md` (five ideas).

**Things to know.**
- The code on `main` has none of S6's or S29's types; the brief names them as those briefs define them
  and tells the builder to reconcile (§7).
- `plan/tasks.yaml` has `TASK-S3-20` twice already (in HEAD); not touched here.
- No numbers were measured. Every criterion is a statement made before measuring, some scaled from
  [R]'s Python benchmarks and marked so.
- No code, no GPU tiers, no PR. Calls worth a second look are S7 §9; the one that touches the
  order is the split.
