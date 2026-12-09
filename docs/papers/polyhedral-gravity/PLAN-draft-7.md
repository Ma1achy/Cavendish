# Plan for draft 7 and the task split

Written 8 December 2026 by the planner session (branch `paper/plan`), after reading draft 6 whole,
[`STRUCTURE-draft-6.md`](STRUCTURE-draft-6.md), the two referee's reports, the README's table, the
`paper-*` research notes and the engine's state on `main` (a70b46d). Method, sources and the tag of each
number: [`docs/research/paper-plan.md`](../../research/paper-plan.md). The sizes below come from
[`docs/research/paper-plan/sizes.py`](../../research/paper-plan/sizes.py); the tasks are
`TASK-PAPER-01` to `-14` in `plan/tasks.yaml`.

**Not decided here, and not for any session to decide:** whether, where and with whom to publish, and
whether to split. Section 4 argues both ways and recommends; the question is in `plan/PROGRESS.md`
under *For the owner*. Nothing is to be submitted, uploaded or sent to anyone.

## 1. Where draft 6 stands

**Draft 6 is 28 pages** (A4, 10 pt; 24 of text and appendices A to D, then 3 of references) \[measured:
`pdfinfo`, `pdftotext` per page\]. It argues one line: *the instrument reads a flight integral, not a
launch-point gradient; the field of a uniform polyhedron is the exact reference and can be kept to
about 10⁻¹¹ at 100 body sizes; a boundary cell that stores its clipped piece's moments converges at
about fourth order; the bias on a fitted body says that is more than enough, and knowing the body is the
limit; in a cost model it is the cheapest voxel route.* Its three claims of novelty (§1.1) are the
numerator placement, the measured ladder of representations in phase units, and the Lean
formalisation.

Where the argument is weakest, by what the paper itself says (each is a line of the draft):

| gap | where draft 6 admits it | what closes it |
|---|---|---|
| The whole read is never measured end to end: cost is "a model", the layered read "a projection" | §6.2 (tag modelled); §7.1 | `-01`, `-02` |
| Earth's rotation is "omitted", yet sets a position bias of about 0.1 mm; the budget's absolute claims "hold only once the model also carries" it | §5.3 | `-06` |
| Nothing is compared with a published instrument result: every reference is another code or the paper's own closed form | — (absent) | `-03` |
| Two other codes only; the 40-digit comparison is the paper's strongest result and the thinnest sample | §3.3 | `-04`, `-11` |
| Lean: the divergence theorem for a general polyhedron, the Van Oosterom–Strackee formula and the solid angle inside are hypotheses or cited | §3.5, Table 3 | `-05` |
| Provisional rows (research scripts, not `cav`): sweep, cost, regimes, whole mesh, decimation, budget | status box; README table; `TASK-S5-29` | not in this plan: `TASK-S5-29` is the engine's, and the editor (`-13`) must list what is still provisional |
| Single precision on the GPU is one research measurement on one card | §6.4 | `-10` |
| Moving bodies are measured for a rigid torus only | §4.5 | `-09` |
| Thin bodies (the 5 cm plate) and rods are read as polyhedra; the closed forms exist in the engine | §3.3 (plate at 100 sizes) | `-07` |
| Density is constant in a cell | — | `-08` |

**Size of draft 6, by part** \[measured: first page of each section; words of `.tex` per section,
markup included, `sizes.txt`\]:

| part | pages | share of the `.tex` words |
|---|---|---|
| §1 question, related work | 1–2 (about 2) | 7 % |
| §2 what the instrument reads | 3–4 (about 2.5) | 11 % |
| §3 the exact field (closed form, stability, codes, kernel, Lean) | 5–9 (5) | 19 % |
| §4 representing a body on a grid | 10–17 (8) | 33 % (ten shapes alone 9 %) |
| §5 the error budget | 18–20 (3) | 12 % |
| §6 cost and cheaper leaves | 21–23 (3) | 9 % |
| §7 limitations, availability; Appendices A–D | 24–25 (about 2) | 9 % |
| references | 26–28 (3) | — |

## 2. Draft 7: one document, built so that it can be cut

Section numbers in §1 and in quotations of the paper are draft 6's; from here on, draft 7's.

The merge (`TASK-PAPER-13`) keeps draft 6's order and **adds**; nothing is renumbered silently, and the
editor writes `STRUCTURE-draft-7.md` as draft 6's was. Each session's section is a self-contained file
under `sections/` with its tables and figures; the proposed home of each:

| draft 7 | content | from |
|---|---|---|
| 1 The question; 1.1 Related work | the abstract and the answers in brief gain one clause per extension; related work gains the codes of `-04`, the experiments of `-03`, the elements and density literature (`-07`, `-08`) | editor, from every section |
| 2 What the instrument reads | + **2.x The Earth's rotation in the read** (read model, Coriolis arms, the separation phase of the sequence) | `-06` |
| 3 The exact field of a polyhedron | 3.1–3.2 unchanged; **3.3 against more codes** (Table 1 gains rows, Fig. 5 curves); 3.4 the kernel; 3.5 Lean (Table 3 rows change); **3.6 lines and sheets** (rod, sheet, the thin-body limit); **3.7 a density that varies**; **3.8 the benchmark suite** | `-04`, `-05`, `-07`, `-08`, `-11` |
| 4 Representing a body on a grid | 4.1–4.6 unchanged; (d) gains a **third-moment rung** in 4.1 and 4.3; **4.7 moving and articulated bodies** (extends 4.5) | `-02`, `-09` |
| 5 How good is good enough | 5.3 Table 12 rows for rotation become measured; the sentence "hold only once the model also carries" is rewritten | `-06` |
| **6 Against what was measured** (new) | the published source-mass experiments, Cavendish's number beside the quoted one | `-03` |
| 7 Cost and cheaper representations (old §6) | 7.1–7.4 kept; **7.5 the read end to end**, measured, replacing the projection of old §7.1; 7.4 single precision gains the GPU measurement | `-01`, `-02`, `-10` |
| 8 Limitations and future work (old §7) | rewritten by the editor from what is still open (section `plan.tex` proposes the text) | `plan.tex`, editor |
| Appendices, availability | + Appendix E (suite); Appendix B (Lean) grows | `-05`, `-11` |

**Constraint that keeps the split cheap.** Everything that belongs to paper A (§§3.x, the codes, Lean,
the suite) must not cite a result of §§4–8. Draft 7's §3 may therefore be lifted out whole. The editor
checks this with a grep for `\ref` from §3 into later sections and lists the exceptions in
`STRUCTURE-draft-7.md`.

## 3. The extensions

Each entry: what it adds to the argument; where it goes; what it needs from Cavendish (state on `main`
at a70b46d, checked in the tree); risk; session or wait. "Task" is `plan/tasks.yaml`; its pass
criteria were written before any measurement and each has a control arm.

### 3.1 The end-to-end world read measured — `TASK-PAPER-01`, `paper/worldread` (in progress)

*Adds.* The paper's cost verdict ("(d) is the cheapest voxel route") is a **model** of summed kernel
times, pessimistic for the voxels and with no walk; §7.1 says the layered read is a projection. Measuring
the walk (ledger, clipped pieces near each arm, moments beyond, node moments far) through `cav` turns
the headline from modelled to measured, or refutes it, and shows what the instrument's read costs per
tower, which no code in the comparison can say.
*Where.* New §7.5; the abstract's last sentence; old §7.1 rewritten.
*Needs.* **Built:** the walk, the ledger, `Pieces`, the local expansion (S5, `docs/slices/S5.md`,
`cav-sim/src/world/walk.rs`, `local.rs`), the validation cases W2–W4. **Not built:** the ten shapes' scenes
(`TASK-S5-29`), so the world read is run on the benchmark bodies and `world-box`/the town first.
*Risk.* Medium. The walk's ledger may be loose (W3 was restated after measuring); the measured error may sit
above Table 11's budget rows, in which case the paper says so. The cost needs a named machine and 12
alternated pairs (`cav profile compare`), and the cloud box's timings are not the owner's PC's: quote them
as the cloud's or leave the cost to the coordinator.
*Order.* Early; it is the longest and `-02` depends on its harness.

### 3.2 Third moments for the octupole problem — `TASK-PAPER-02`, `paper/worldread` (in progress)

*Adds.* S5.md §7.7 found that with pieces within three cells and second moments beyond, an icosahedron
is off by 1.3×10⁻⁶ relative **because the arms rise 10 m and every cell is metres away where its
octupole matters**. The surface study measured a third-moment leaf 20 to 60 times better at 0.5 m but
in research scripts. In Cavendish it either repairs the layered read or it does not.
*Where.* A new rung (d₃) in Table 4 (the orders) and Table 5; §7.3's first bullet.
*Needs.* **Built:** exact third moments of a mesh (P7), node moments to third order (`Moments::third`,
O1), graded leaves carrying a third moment of a linear density (`voxel/graded.rs`). **Unknown:** whether a
cut-cell *leaf* reads with its third moment; the task starts by checking. The brief did not name a
session for it; the world-read session's criteria (`docs/research/paper-worldread/CRITERIA.md`, W2: "third
moments buy something near, and nothing is lost") took it, checked on its branch on 8 December.
*Risk.* Low to medium: the order (5) is derived; the gain at 1.5 m may be small, and the paper then says
the second moment is enough there and the third matters only close in.

### 3.3 Published atom-interferometer source-mass experiments — `TASK-PAPER-03`, `paper/experiments` (in progress)

*Adds.* Every reference in draft 6 is mathematics or another code; nothing says the *read model* matches
a measurement. Reproducing a published source-mass phase, with its quoted uncertainty, is the one external
check of §2 and the argument that the model is not only self-consistent. It is also what a physics or
instrument reader will look for first.
*Where.* New §6; one sentence in the abstract.
*Needs.* **Built:** the flight integral, any body as a polyhedron or voxels; no engine work. **Risk of the data:** a source-mass experiment can only
be reproduced if its geometry is published; some are not, and those are listed as not reproducible.
*Risk.* High on content (the numbers may not be recoverable from the papers), low on engineering. A
disagreement is a finding and goes in the paper, not into a tolerance.
*Order.* Parallel with everything; no dependency.

### 3.4 More codes in the 40-digit comparison — `TASK-PAPER-04`, `paper/codes` (in progress)

*Adds.* Two independent codes lose digits as ε(R/s)³; that is a measured fact about two codes. More
codes make it a survey, which is what a numerics reader trusts, and tests the prediction that the class
follows how a form's largest term scales.
*Where.* §3.3, Table 1 and Fig. 5.
*Needs.* Nothing from the engine. The codes must run as tools; a GPL or proprietary code is run, not linked.
*Risk.* Low; a code that will not build is listed.
*Feeds* `-11`.

### 3.5 More of the derivation in Lean — `TASK-PAPER-05`, `paper/lean` (in progress)

*Adds.* Table 3's open rows. The most valuable is the divergence theorem for a general polyhedron (the
hypothesis on which the headline theorem rests); the cheapest, the box's two theorems composed into one
(stated in Table 3 as "not composed"); the sum of solid angles inside the body ($4\pi$).
*Where.* §3.5, Table 3, Appendix B.
*Needs.* Nothing from the engine; the toolchain is Lean 4.36.0 with Mathlib (`proofs/polyhedral-gravity`).
*Scope has grown.* The Lean session's branch (`paper/lean`, 8 December) is also proving the *rounding* of the closed form
(`Stability.lean`: the triple product's error bound, the numerator rule against it, the edge logarithm as an
inverse hyperbolic tangent), which draft 6 only measures. If it closes, §3.2 of the paper (stable evaluation) gains
a proved bound beside the measured class, and the editor lists it as a fourth claim of novelty with `-05`.
*Risk.* High for the general divergence theorem (Mathlib has it for boxes, not for polyhedra); the task
allows a row to stay a hypothesis with one line on what blocked it. Cloud boxes can build with the Mathlib
cache; a cold build is long.

### 3.6 The Earth's rotation in the read model — `TASK-PAPER-06`, `paper/rotation` (in progress)

*Adds.* §5.3 says the model without rotation biases a fitted position by about 0.1 mm and that the
budget's absolute claims hold only once rotation is in. Putting it in makes the paper's central
"knowing the body, not the voxel pitch, is the limit" claim absolute rather than relative to a
first-order model, and removes the largest open caveat the abstract carries.
*Where.* New §2.x; Table 12's rows measured; the "omitted" sentences in §2 and §5.3 rewritten.
*Needs.* The engine's own Coriolis and Sagnac terms are `TASK-S14-06` (not built; REBUILD §4 names them as
instrument terms). The paper's version may be a research-script read with the same arms; the task says
which, and the engine row stays open in the plan.
*Risk.* Medium: the separation phase of an uncompensated sequence depends on how the real sequence closes
the arms, which "is not public in that detail" (§2); the paper must state the assumption.

### 3.7 Rod and sheet elements — `TASK-PAPER-07`, `paper/elements` (in progress)

*Adds.* The 5 cm plate is the benchmark's worst case at 100 sizes (about 10⁻¹⁰ against 10⁻¹¹): a thin
body is a polyhedron whose field is a small difference of large face terms. A sheet and a rod are the
limits, in closed form with flat rounding (the rod's by Carlson's R_C, measured ≤ 4.7×10⁻¹⁶). They
say when the polyhedral form is the wrong tool and what to use.
*Where.* New §3.6.
*Needs.* **Built:** `cav-core::analytic` has `Rod` and `Sheet` (and `Disc`, `Ring`, the ellipsoid, solids of revolution),
`docs/research/s29-analytic-bodies.md` and its fixtures. Nothing to build for the paper.
*Risk.* Low.

### 3.8 Polynomial density — `TASK-PAPER-08`, **no session** (open)

*Adds.* Constant density is an assumption of every result. A cell or a polyhedron with a density
$\rho_0(1+\mathbf{g}\cdot\mathbf{x})$ is the first step to the layered ground, tanks and the like, and the
stability question is not obvious (the note records Ren et al.'s exponents κ ≈ 4.3 and 5.3, error ∝ (R/s)^κ,
for the linear-density tensor components, against 2 for the potential's form here).
*Where.* New §3.7; a row in Table 4.
*Needs.* **Built:** graded leaves (`voxel/graded.rs`, `TASK-S6-07`) with exact moments of a linear density;
`docs/research/s6-density-and-skinning.md` on the closed forms and their stability. **Not built:** the paper's
stable form of the linear-density polyhedron kernel; the task builds it.
*Risk.* Medium. It is the one extension with no session and the one most likely to be cut if the split
puts it in paper A (where it belongs: it extends the closed form).

### 3.9 Moving and articulated bodies — `TASK-PAPER-09`, **waits for the engine**

*Adds.* §4.5's moving-body result is one rigid torus. A walker or a swaying tree is the real use; the
question is whether per-bone moments in each bone's frame keep the order, and what the far merge costs.
*Where.* New §4.7.
*Needs.* **On `main`:** `TASK-S6-29` (the far read of a vehicle by root moments), the walker (`S6-02`, `S6-08`).
**Not on `main`:** the sway research (`research/swaying-voxels`, `TASK-S6-30` to `-36`, `TASK-S7-16` to `-18`)
and S29's live motion. The task stays unstarted until those merge.
*Risk.* Medium, mostly of scope: it grows the paper by a section about a second system. Candidate for
paper B only.

### 3.10 GPU float-float precision — `TASK-PAPER-10`, **waits for the owner's GPU**

*Adds.* §7.4 reports one card (GTX 1660 SUPER) from research scripts. The claim that float-float is
exact to 6×10⁻¹² at 2.7–17 ns per triangle matters to anyone putting the kernel on a GPU, and depends on
the driver (it removed the error-free transforms until a runtime 1.0 was multiplied in).
*Where.* §7.4.
*Needs.* Cavendish's `cav-gpu`, and the GPU tree walk with float-float accumulation (`TASK-S5-01`, milestone S23, not built). A GPU: the cloud boxes have
none, so the coordinator runs the gpu tier on the owner's PC; the task lists the adapters.
*Risk.* Medium; it may show the driver behaviour differs by adapter, which is a finding.

### 3.11 A benchmark suite — `TASK-PAPER-11`, started inside `paper/codes`, packaging open

*Adds.* The 40-digit comparison is only worth as much as others can repeat it with their own code. A
directory with the bodies, the 40-digit values, the criteria and a one-command runner makes the paper a
benchmark as well as a kernel. It is a contribution in itself for a numerics reader.
*Where.* New §3.8 and Appendix E.
*Needs.* `oracle/fixtures/paper/polyhedral/` and the scripts (`oracle_fixtures.py`, `mp_reference.py`);
`TASK-PAPER-04`'s harness. No engine work. **Half exists:** the codes session's branch already builds the 40-digit
suite (`paper-codes/make_suite.py` → `suite/suite.json`, `lib.py`, criteria C0–C6 written first), so what remains is the
runner, the README and the control arm for a code that is not ours; the task starts from that branch.
*Risk.* Low; the work is packaging.

### 3.12 Order

1. **Now, in parallel** (no dependencies among them): `-03` experiments, `-04` codes, `-05` Lean, `-06`
   rotation, `-07` elements, `-12` the referee on draft 6, and `-01` world read with `-02` third moments.
2. **After the codes:** `-11` the suite (needs `-04`'s harness); **`-08` density** may start at any time but needs a session.
3. **Waiting:** `-09` moving and articulated bodies (engine), `-10` GPU (owner's PC).
4. **Then** `-13` the editor, once 1 is done and whatever of 2 and 3 is ready; waiting extensions go into
   draft 8, and the editor's future-work section (§8) says so with their task ids.
5. `-14` the split, only after the owner answers.

The editor does **not** wait for `-09` and `-10`: draft 7 is whatever is ready. A section a session leaves unfinished comes
in with its status stated, as the provisional rows did.

## 4. One paper or two

**Paper A: the stable closed form.** The exact field of a uniform polyhedron kept to about 10⁻¹¹ at 100
body sizes (numerator placement, edge-length logarithm, near-edge form), measured against 40 digits and
against more codes, the machine-checked derivation, lines and sheets, a varying density, the benchmark
suite, the GPU float-float kernel and what the kernel costs. For a numerics or geodesy reader. **Length
from draft 6's parts and the new sections: about 16 to 19 pages in this class** (draft 6's §3, 5 pages;
§1 shortened, about 2; Lean and Python appendices about 1; kernel cost and single precision, about 1;
new §§3.3 to 3.8 and the GPU, about 6 to 8; references about 2) \[derived from measured pages; new sections'
lengths are the plan's guess\].

**Paper B: boundary cells and the interferometer.** The flight-integral read and the Earth's rotation;
cut-cell moments and their ladder with the third moment; measured on bodies and shapes; the error budget;
the cost and the end-to-end world read; the published experiments; moving and articulated bodies. For a
physics or instrument reader. **About 26 to 30 pages** (draft 6's §§1–2, 4–7 and Appendices C and D about
19 to 20 pages; new rotation, third moment, world read, experiments and bodies in motion about 7 to
9; references about 2.5) \[derived\]. That is as long as draft 6 itself, so B needs its own cuts: the ten
shapes (§4.4, the largest section) and the mesh-sources appendix are the first candidates to move to
supplementary material.

**One paper** with everything: draft 6's 28 pages plus about 15 to 18 pages of new material is
**about 43 to 46 pages** \[derived\]. That is not a form of paper that most venues take.

**For the split**
- One paper of 43–46 pages will be read as two, by two different readers who want different halves.
- A's contribution is complete without B: it is a reference, a benchmark and a proof. B's is complete
  given A's accuracy figures, and can cite A.
- The venue and the referee differ: numerics and geodesy readers do not want the interferometer; physics
  readers do not want a rounding analysis.
- The editor's constraint of §2 makes the split a cut, not a rewrite.

**Against**
- A alone is **thin on novelty**: claim (i) is a placement of an identity Werner and Holstein–Ketteridge
  already have; what makes it a paper is the measurement, the Lean and the suite, which need the
  extensions `-04`, `-05`, `-11` to land first. If `-05` does not close the general divergence theorem, A's
  strongest claim is the same as draft 6's.
- B alone is **a representation paper**, whose technique the paper's own §1.1 calls prior art in embedded-boundary
  methods; it needs A's accuracy numbers, so B cannot be reviewed before A is available.
- Two papers are two reviews, two sets of answers, and a self-citation that must be kept true; two sets of
  numbers have to stay equal (`-14`'s diff check).
- The table of what comes from what (README) and `make.py` serve one paper; two papers need the data
  shared, not copied.
- The owner's resources: one editor, one reader's review, one author's decision about where to go.

**Recommendation.** **Split, and build draft 7 first as one document** (the cut costs nothing then). A
first, because it needs nothing from B and the suite makes it citable; B after, citing it. The case
against is real for A's novelty, so the recommendation is conditional: if by the time `-13` finishes the
Lean general theorem and the code survey have not landed, A is a short note (about 10 pages) and
the better choice may be one paper with A as its §3. The decision is the owner's; the question is in
`plan/PROGRESS.md`.

I have not looked at any venue's length limits, formats or review practices: choosing a venue is the owner's,
and the page counts above are the plan's, not a venue's.

## 5. Rules every section follows (for the editor to check)

- A section is a file under `docs/papers/polyhedral-gravity/sections/` with its tables and figures beside it
  and its own bib file; **none touches `paper.tex`, `refs.bib` or the README's table.** Bib keys
  that already exist in `refs.bib` are cited as they are; a new key that collides with an existing one
  but means another entry is the editor's to rename.
- Every number is tagged measured, modelled or derived (`\tagM`, `\tagMo`, `\tagD`) as draft 6 does, and has a data file.
- Results from research scripts, not `cav`, are marked provisional; what Cavendish measured is not.
- British English; units and frames stated; one claim of novelty per extension, in one sentence.
- A criterion is written before the measurement; a tolerance never moves to pass; a mismatch is
  explained first (CLAUDE.md).

## 6. The editor (`TASK-PAPER-13`)

One session, after the sections arrive, edits `paper.tex`, `refs.bib` and the README's table, writes
`STRUCTURE-draft-7.md`, regenerates the tables and figures, builds with tectonic, and checks: no
undefined reference or citation; every bib entry cited; every quoted number in a data file or
generated table; the page count against §4's budget; §3 free of citations into later sections; the list
of still-provisional rows. The editor does not change a number or a claim of draft 6 without a line in
`STRUCTURE-draft-7.md`, and does not decide the split.

## 7. What this plan assumes (calls worth a second look)

1. (settled on 8 December) `-02` is with the world-read session.
2. `-08` (density) has no session, and `-11`'s packaging none; if none starts, they are cut from draft 7.
3. `-06`'s engine counterpart (`TASK-S14-06`) is not built; the paper's rotation read may be a script.
4. `-01`'s cost numbers from a cloud box are not the owner's machine's; the coordinator re-runs them there.
5. The page budgets in §4 are the plan's estimates; they are not a venue's limits.
6. `PAPER` as a milestone and `TASK-PAPER-nn` as ids needed two small tool changes (the quick tier's task check and the README grid's
   generator knew only `Sn`): recorded in `plan/PROGRESS.md`.
