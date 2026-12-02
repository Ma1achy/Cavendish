# Cavendish

A voxel world engine around an array of atom-interferometer gravity gradiometers (AION-10): anything
with mass moves in a sparse voxel world, and a forward model turns it into what each tower reads, for
Gradar's training data and for interactive exploration.

## Which documents govern
1. `plan/REBUILD.md` — the plan. It overrides everything older.
2. `plan/VALIDATION-AND-RESEARCH.md`, `plan/ML-AND-API.md` — its companions.
3. `plan/PROGRESS.md` — where the work stands; read it first after any restart.
4. `reference/` — the v1/v2 record (design docs, briefs, the spec PDF): read for physics and design
   detail, never as instructions about crates or layout. The old code is at tags `v1-final` and
   `v2-prototype`. Where they disagree with the plan, the
   plan wins; leave one line in the slice notes saying so.
The code is the source of truth for what exists. Nothing is set in stone: if the plan is wrong or
unclear, do the sensible thing and record one line on what you chose and why.

## How work runs
- `plan/KICKOFF.md`: the loop. Agents in `.claude/agents/`: `builder`, `reviewer`, `researcher`.
- One slice at a time (§9 of the plan); each ends with a working app that does something new, a demo
  and screenshots. Main always builds and runs.
- Research before physics: open method questions go to `researcher` agents first; their notes in
  `docs/research/` are cited by the slice brief.
- Spend part of every slice on making it better than asked (accuracy, speed, polish, UX); put ideas you
  do not do now in `plan/IDEAS.md`.

## Build and test (local first, no CI dependence)
- `cargo xtask quick` before every commit (under 30 s warm); `cargo xtask gpu` and `cargo xtask oracle`
  before a slice is done; `cargo xtask demo <slice>` for screenshots.
- `cargo fmt` and `cargo clippy --workspace --all-targets -- -D warnings` clean.
- Python follows `.claude/skills/python-style` (Four's style), pyright strict; `cargo xtask quick` runs
  `scripts/style_check.py` (its `--fix` mends the spacing) and pyright. Research records and `brand/` are left as written.

## Quality bar
- A test that guards a property has a control arm that fails when the property is broken.
- Never weaken an oracle, move a tolerance or regenerate a fixture to pass. Explain the mismatch first.
- A suspicious number gets a measurement, not a story. Write the pass criterion before measuring.
- Every approximation is bounded or audited against the phase tolerance (radians) and recorded.
- British English. Simplicity over cleverness. Dependencies only where they earn their place.
- Built for other people (plan §2.10): code a newcomer can follow; every public item documented, with
  units and frames stated; each crate's purpose and allowed dependencies at the top of its `lib.rs`;
  `docs/ARCHITECTURE.md` and the recipes in `docs/extending/` kept true by the slice that changes them.

## Ask the owner first only for
Money; contacting anyone outside; licences and publishing; deleting history or force-pushing; anything
outside the repo on the owner's machines; decisions that cannot be undone. Write the question into
`plan/PROGRESS.md` and carry on with work that does not depend on it. Everything else: decide, and list
the calls worth a second look at the next checkpoint.

## Physics questions for George
Site geometry, array layout, firing rules and anything about the real instrument go in
`plan/PROGRESS.md` under "For George"; use the stated defaults until answered.

## Progress grid
`plan/tasks.yaml` is the README's progress grid (drawn by `scripts/progress_banner.py`, published by
`.github/workflows/progress.yml` to the `progress` branch after each push to `main`). Each task gets a
branch `task/<TASK-id>` and a PR, merged with `gh pr merge --merge`: the merge commit marks it done; an
open PR shows it in review. Keep the file true: split or add tasks when a slice brief is written, never
reuse an id, set `status: done` only for work merged another way.

## Validation report
`cargo xtask validate --report` runs every validation case and writes `docs/validation/` (how:
`docs/validation/README.md`). Never drop a case to make the report green. A tolerance changes only
with a line in the slice notes saying why. Every slice ends by regenerating the report, checked
against the previous slice's tag (`--against <tag>`), and committing it; the reviewer checks it.
