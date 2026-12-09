# Referee report: "Exact gravity of polyhedral boundary cells for simulating atom-interferometer gravity gradiometers" (draft 6, 28 November 2026)

Reviewed on `claude/polyhedral-gravity-extension-besx1z` / `paper/referee` at a70b46d (main, 8 Dec 2026).
This is the report of a referee for a good journal who has not seen the earlier drafts. I had
`REVIEW-draft-4.md` open for the format and for its table of changes; points it raised and the paper
fixed are not repeated, and I did not use it to decide what to check.

**What I read and built.** `paper.tex` in full, `refs.bib`, the README, `STRUCTURE-draft-6.md`, and the
sources of the numbers I checked (`generated/`, `data/`, `scripts/`, `docs/research/paper-*.md`,
`crates/cav-core/src/polyhedral/tests.rs`, `oracle/tests/`, `proofs/polyhedral-gravity/`). I built the PDF
with tectonic 0.15.0: 28 pages, and its text is identical to the committed `paper.pdf` (`STRUCTURE-draft-6.md` says 27). I looked at page 1 as an image.

**What I ran** (all in `docs/research/paper-referee-draft-6/`, with outputs in `outputs.txt`; the criteria
are written in each script's docstring *before* the first run, and the two that failed are reported as
failed, §3 below):

- my own 40-digit evaluation, written without `skin_bench.py` or `mp_reference.py` (`check_forty.py`);
- an independent Nagy-prism check of that reference, a 2×2 factorial of the two numerical choices, and a
  60-digit stability check (`analyse_forty.py`, `check_factorial.py`);
- the orders and the 1.5 m / 10 m ratios of Table 5 from the raw errors (`check_orders.py`);
- the instrument numbers of §2 and the omitted effects of §5.3 from first principles (`check_read.py`,
  `check_leading.py`), and `scripts/omitted.py` as shipped;
- Cavendish's two paper tests (`oracle/tests/polyhedral.rs::forty_digits_for_the_paper` and
  `oracle/tests/benchmark.rs::the_benchmark_for_the_paper`) rerun on Linux in a scratch worktree
  (`compare_rerun.py`, `rerun-linux/`);
- the Lean build (`lake build`, `lean_build.log`);
- every DOI of `refs.bib` and every reference I propose below, through Crossref (`check_refs.py`,
  `find_refs.py`).

External contact was limited to Crossref queries, the Lean, Mathlib and tectonic downloads, and the Rust
crates. I could not install ESA's package or Harmonica: the session's permission check refused `pip
install`, so their numbers below are the paper's recorded ones. I contacted no one and changed nothing in
the paper.

## Summary

The paper is about three things that a reader will take for three papers:

1. **A numerical note on the Werner–Scheeres closed form** (§3). It is kept accurate in double precision
   by two choices (the solid angle's numerator written as height times twice the area, and Holstein and
   Ketteridge's edge-length logarithm). It is measured against 40 digits and two other codes, and the
   algebra is partly machine-checked in Lean.
2. **A model of what an atom-interferometer gravity gradiometer reads near a source** (§2). It is the
   flight integral of the potential along the arms of a model of AION-10, and it is compared with the
   textbook leading read.
3. **A ladder of boundary-cell representations for a voxel world**, with orders in the pitch (§4), an
   inference-based accuracy criterion (§5) and a cost model (§6).

Each part is sound in what it measures. The closed form's rounding is reproduced by me independently
(§3 below), the instrument numbers recompute, the orders of Table 5 recompute to three decimals from the
raw errors, and the Lean proofs build with only Lean's three standard axioms. The paper is also honest about its limits: a failed
pre-written criterion is reported as failed, provisional rows are marked, and omitted effects are sized.

My difficulty is not with any one number. It is with what the paper *claims to be* and what is *under* it:

- It has no external validation of its forward model, and its first headline is a comparison with an approximation
  that nobody uses at that range.
- Ten of its 25 floats, and every result of §5 on which the cost and thresholds headlines rest, come from research scripts and
  are marked provisional.
- The practical size of its one claimed numerical novelty is smaller than the abstract suggests, as my own factorial measurement shows.
- The cost claim is modelled, per evaluation point, with no tree walk, on a machine other than the one
  that measured the kernel.
- The model's omitted effects (Earth's rotation, the cloud) are several orders of magnitude larger than the
  errors the paper resolves.

**Recommendation: major revision.** I would not reject; the underlying work is careful. But I would not
publish this draft, and I think the right revision is a **split** into two papers (§7 and §8 say which
sections go where and which of the planned extensions matter for each). Whether, where and with whom to
publish is the owner's decision; this is only what a referee would say.

---

## 1. Major issues

**M1. Scope: the title promises one paper and the text holds two (`paper.tex:35–36`, abstract, §1).**

- The title and the first half of the abstract are a numerical-analysis result about polyhedral gravity.
  The second half is instrument physics (§2), an accuracy criterion for a voxel world (§§4–5) and a cost
  model (§6).
- These have different readers. A reader from geodesy or geophysics, who is the natural reader of §3 and
  of the Lean section, has no use for the arm kinematics or the Cramér–Rao tables. A reader from
  atom interferometry would not look for rounding classes in a paper titled this way.
- The paper says as much itself. The introduction has one bullet per section and the status box has four
  kinds of evidence. The abstract has about 410 words and 52 numbers (my count; draft 6's own claim is
  "shorter").
- Fix: a split (§8), or, if one paper is kept, a title that names the question ("How accurately must
  boundary cells be represented to simulate a gravity gradiometer?") and an abstract of about 150 words
  that makes three claims with one number each.

**M2. The forward model of §2 is validated against nothing outside the project, and its headline is a
comparison with an approximation nobody applies at that range (`:47–56`, `:104–106`, `:239–265`).**

- The only check of the instrument read is `cav run` against a Python port of the same model, to
  $1.8\times10^{-15}$ rad (`:220`, `:221`). That tests the code, not the model.
- The paper states the headline as "against $k_\mathrm{eff}T^2\Delta g_z$ taken between the two launch
  points, … 1.6–2.8 times smaller or larger, and of the opposite sign". I reproduce it (§3 below: a point
  mass level with the lower launch and 1.5 m away gives flight/leading = −2.79; on the 17° ray −0.60). But
  the paper itself says (`:263–265`) that the instrument does not read the launch-point gradient at that
  range. The papers it cites for the integral (Hogan et al., Carlton and McCabe; the paper says so at
  `:191–205`) already integrate along the trajectory. So the result is true, and a consequence of applying the right formula,
  not a finding. It should be motivation (one sentence in §2), not the second sentence of the abstract.
- The model's parameters are stated as the model's (good), but the near-field conclusions scale with the arm
  separation, $v_\mathrm{kick}T\propto n$ (`:213–219`), and $n=1000$ is a goal that no instrument has reached. A reader
  cannot tell whether the conclusions would hold at the $n$, $T$ and baseline of a real source-mass
  experiment.
- There are published atom-interferometer source-mass experiments with stated calculated phases: Fixler et
  al. 2007 (lead masses), Lamporesi et al. 2008, Rosi et al. 2014 (tungsten masses), Biedermann et al. 2015,
  Asenbaum et al. 2017 and Overstreet et al. 2022. (DOIs in §6; I checked each in Crossref.) A paper whose
  object is "turn every mass into a phase" should reproduce at least one *published calculated* phase, with its
  stated uncertainty, from its geometry. This would also be the first test of eq. (1) beyond its own code. It is the
  single most useful addition (§7).

**M3. Much of the evidence is provisional, and the headline numbers of §5 and §6 depend on it
(status box `:75–85`; `\provisional` on ten floats).**

- Ten of the 25 floats carry the provisional tag: Figs. 2, 10, 11 and 12 (the flight, sweep, bias and budget figures), and
  Tables 6, 7, 8, 9, 11 and 13 (sweep, regimes, walk, decimation, thresholds, cost). The README lists more (the shapes figure).
  They are research-script output ("Python with compiled f64 kernels"), not the engine
  the paper describes.
- The abstract's numbers that depend on them are: $1.7\times10^{-11}$–$2.9\times10^{-10}$ rad at 128 cells
  across (Table 6); "adequate at 22 cm or coarser, fill + centroid at 4.6–6.4 cm, a sampled fill only at 0.1–4.4 mm"
  and "4–800 σ" (Table 11, Fig. 12); and the cost verdict (Table 13). That is nearly everything in the
  abstract after the closed form.
- The tag text names internal tasks ("TASK-S5-29 regenerates this with Cavendish"; `:26`), and the text cites
  "Cavendish before S5", "S5.md §7.6" and "TASK-S5-18" as evidence. A reader cannot follow these, and
  they cannot appear in a journal paper.
- Reproduction needs "hours", downloaded meshes and pinned hashes (Appendix D). This is honest, but a journal
  will want the headline tables regenerated by the released code in a stated time on a stated machine.
- **What I did about it.** I could not rerun the shapes study (it downloads the meshes). I did rerun the two
  Cavendish-measured tests on Linux; they reproduce (§3).
- Fix: do not submit with provisional floats. Either regenerate them with the engine, or remove the numbers that rest on
  them from the abstract and say in the text that they are research-script results.

**M4. The numerical contribution is correct, but its size is overstated and its reference is less independent than it looks (§3.2, §3.3, abstract `:56–64`, claim (i) `:166–176`).**

*(a) The factorial.* The abstract and §1.1 credit the numerator $h_f\,2A_f$ with taking the far-field rounding from
$\varepsilon(R/s)^3$ to $\varepsilon(R/s)^2$. I wrote the 2×2 (numerator × edge logarithm) at 40 digits on the paper's
aligned cube (`check_factorial.py`; I had written down before running that the numerator alone would be worth ≥30×
at 100 sizes and the log alone ≤3×; **both guesses were wrong**, so the criterion failed as written):

| worst relative error of $\mathbf g$ | 10 sizes | 100 sizes | 1000 sizes |
|---|---|---|---|
| $h_f2A_f$ + log1p (the paper's) | $6.9\times10^{-14}$ | $7.3\times10^{-12}$ | $5.3\times10^{-10}$ |
| triple product + log1p | $7.6\times10^{-14}$ | $2.9\times10^{-11}$ (×4) | $6.5\times10^{-9}$ (×12) |
| $h_f2A_f$ + ratio-form log | $2.3\times10^{-13}$ | $4.8\times10^{-10}$ (×66) | $2.3\times10^{-7}$ (×430) |
| triple product + ratio-form log | $2.3\times10^{-13}$ | $4.8\times10^{-10}$ | $2.3\times10^{-7}$ |

- The paper's own Fig. 4 data, `data/cavendish/farfield.txt` (columns A triple product, B kernel, C naive log, from
  `far_field_by_distance`), show the same: at 100 sizes the triple product costs ×1.5 against the kernel and the naive log ×33; at
  1000 sizes ×15 and ×340. The numerator reaches the class-3 growth the paper describes only beyond about $10^{3}$ sizes (×195 at $10^4$).
- So the *log* form, which the paper credits to Strakhov, Holstein and Ketteridge, is worth ten times more than
  the numerator in the range up to 100 sizes. The caption of Fig. 4 ("climbs a power faster") is true of the
  limit, not of the range plotted up to a few hundred sizes (measured: ×106 per decade against ×380 from 10 to 100; ×73 against ×224 from 100 to 1000).
- In the engine's read the cube kernel takes the prism "only within three sides" and the series beyond (`:499–501`), and clipped
  pieces are used only within three cells of an arm (`:1264`), so a piece is a few of its own sizes from the field point, not 100. The far field matters for a *whole body as one polyhedron*
  (Table 8) and for the reference (Table 7 evaluates the pieces out to 1000 body sizes). For the read, the numerator rule is correct and costs nothing, but it is not what is
  keeping the engine accurate. Say so, show the 2×2 in Fig. 4 (four curves, not three), and state the range of $R/s$
  where each choice matters.

*(b) The reference.* The 40-digit evaluation uses the same formula as the f64 code. So agreement checks the *rounding*, not
the algebra. For the cube I confirm independence: my 40-digit $U$ agrees with Nagy's prism formula at 40 digits to
$1.4\times10^{-32}$ (K2), and the committed fixture agrees with my reference to $5\times10^{-33}$ (K1), and 40 against 60
digits to $10^{-31}$ (K5). For the other five bodies the independent evidence is ESA's line-integral code at about
$10^{-13}$ near the body, which is a check of the algebra at $10^{-13}$ and not at the $10^{-30}$ that the 40-digit table implies. Add one
second 40-digit evaluation by a different formula on a non-box body (a line-integral form, or a tetrahedral
decomposition), or say that the non-box references are independent only to $10^{-13}$.

*(c) The pre-written criterion.* Agreement to $10^{-12}$ out to 100 sizes was written down and failed
(`:480–483`). Reporting the failure is to the paper's credit. But $\varepsilon(R/s)^2$ at $R/s=100$ is
$10^{-12}$ with a prefactor of one, so the criterion could not have passed; the text should say that it was
set without a rounding model, not leave it as an unexplained fail.

*(d) Statistical spread.* "×116 per decade" is the aligned cube on one platform. Over the paper's six bodies
the committed data give ×60–164 (ours) and ×868–1904 (ESA) from 10 to 100 sizes, and my Linux rerun of the
paper's own test gives ×95 for the aligned cube. The class is robust; the digits are not. Quote the range.

**M5. The cost claim is a model, per evaluation point, with the alternative that matters left out (§6.2, abstract `:70–72`, Table 13).**

- "Cheapest voxel route" is true within a model that sums every interior cell individually (no octree merging, no tree walk, no GPU).
  The paper calls it pessimistic for the voxels but does not bound by how much (it says 1.0–3.2× from merging,
  `:1173`).
- Summing the whole mesh is exact to the mesh and, by the paper's own numbers, beats (d) at $10^{-8}$ rad for Suzanne,
  the sphere and the torus (`:1170–1172`). For a body of a few thousand triangles, a voxel representation is a loss. The
  intended use (a voxel world with many bodies, a tree walk) is what the paper defers (§7.1, "a projection").
  So the cost result answers a narrower question than the abstract's last sentence suggests.
- Three timing figures for the same kernel appear (48.5 ns, 55 ns, 75–107 ns per triangle) on different
  machines and code paths. The text reconciles them (`:1160–1164`) but the abstract's "measured kernel times"
  does not say which. ESA's 824–953 ns includes the full tensor, so it is not comparable with a
  potential-and-attraction kernel (`:1151–1152`).
- Fix: measure the end-to-end read (a walk over the octree on the CPU, with the ledger and pieces) for one body at one accuracy and report wall-clock per shot, or restrict the
  claim to "the cheapest leaf" and move it out of the abstract.

**M6. The inference criterion is linear, one-scene and partly extrapolated (§5.1, Table 11).**

- The bias formula is the linear (Cutler–Vallisneri) one, with the Fisher matrix of one tower, one pass, 61 shots, white noise,
  four parameters and three bodies. The paper tests its machinery on exact shifts and density (`:1018–1020`)
  but I did not find a Monte-Carlo fit at the reported thresholds. A set of 100 noisy fits with the (d) error injected at
  220 mm, against the linear prediction, would settle whether 0.1 σ means what it says.
- The headline "adequate at 22 cm or coarser" is about 4.5 cells across a 1 m body. The residual of (d) in the budget is
  a *multipole proxy* of the pieces (l = 3–5), not the representation itself (`:1016–1017`). The paper quotes
  the proxy's check as "≤ 1 % from 16 cells across". The note it cites (R8) says ≤ 5 % at 4 across and 15 % for the torus,
  which is where the headline sits. The text should give the 4-across figure.
- The thresholds scale with the data volume (the paper says so, `:1006–1007`) and are 0.1 of the CRB, so they
  tighten with the noise. At $10^{-5}$ rad Hz$^{-1/2}$ every ratio grows tenfold (`:1052`).
  The statement "knowing the body, not the voxel pitch, is the limit" is therefore about this scene only.
- The CRBs themselves (σ(M)/M = $1.3\times10^{-5}$, σ($x_0$) = 2.6 µm) assume the instrument's scale factor $k_\mathrm{eff}T^2$ is
  known to better than $10^{-5}$. That is the pulse efficiency, the actual momentum order and $T$, which are not in the
  model. Say it where the CRBs are quoted.

**M7. Omitted effects are far larger than the errors the paper resolves, and one is missing (§5.3, Table 12).**

- The paper bounds second order in the source ($2$–$4\times10^{-7}$ rad), Earth's rotation ($10^{-3}$ rad), Earth's gradient
  ($4.5\times10^{-5}$) and finite pulses (0.06–3 rad). I reproduce the Coriolis numbers (0.387 mm maximum deflection,
  0.316 mm gap) and `omitted.py`'s output exactly (§3 below).
- Rotation alone is 20 times one shot's noise ($5\times10^{-5}$ rad) and $5\times10^{4}$ times the (d) error the paper
  resolves ($2\times10^{-8}$). The abstract's "1 mm of position … biases the same fit by 4–800 σ" and the CRBs of micrometres
  are therefore claims about a model that is off by many σ before any representation enters. §5.3 says this in the last
  sentence; the abstract does not. Rotation is also usually *compensated* in a real instrument (tilted retro-mirror), so
  the residual, not the full Coriolis phase, is the quantity to model.
- **Missing: the finite size and velocity spread of the cloud.** The read is for one atom on the unperturbed arms. Averaging
  over a cloud of position spread $\sigma_x$ and transverse velocity spread $\sigma_v$ adds $\tfrac12(\sigma_x^2\partial_x^2+\sigma_v^2\partial_v^2)\Delta\Phi$.
  My estimate (`estimate_cloud.py`, derived, first-order model, 1.38 t point mass 1.5 m away, level; the horizontal
  directions only): the mean phase moves by $2.6\times10^{-5}$ rad for 1 mm and 1 mm s⁻¹ (half a shot's noise) and
  by $1.1\times10^{-3}$ rad for 1 mm and 1 cm s⁻¹ (22 shots' noise). A reader will ask for this; it is as large as the effects
  the table lists. I make no claim about any real cloud.

**M8. Section 2's near-field statements are less general than they read (`:249–265`, `:283–287`).**

- "To 10 % beyond 29 m and to 1 % beyond 94 m" are *grid points* of a 60-point logarithmic grid of ratio 1.10 (`spatial.py`),
  the first one after the last miss. My interpolated crossings are 26 m and 87 m (level with the lower launch); mid-tower 15 m and
  47 m (the paper: 15 and 48); on the 17° ray 49 m and 648 m (the paper: 44–68 m and 640 m), with 5.8 % at 100 m and 1.6 %
  at 400 m (5.5 and 1.5). The comparison is fine, but quoting a grid point as a distance overstates the first two by 8–12 %.
- The sentence "no gradient read is good to the $10^{-8}$ rad this paper resolves" (`:264–265`) has no argument behind it.
  Either show one (the arms' mean-height gradient is 22–25 % high for a 2 m walker, which is the whole argument) or
  drop it.

---

## 2. Minor issues

- **m1. `:485–486` is wrong against the paper's own table and data.** The text says Cavendish is "within $4.2\times10^{-15}$ on every other"
  body (beside the turned plate's $3.0\times10^{-14}$). Table 1 prints the aligned plate's Cavendish value as
  $1.3\times10^{-14}$, and the committed `forty-digits.json` has the cube at $4.25\times10^{-15}$. Say "within $1.3\times10^{-14}$
  on every other".
- **m2. "1–2 for a sampled fill" (abstract `:66–67`, intro `:111–112`)** is not what Table 5 shows: the orders of the sampled fill
  are 0.8 (aligned cube) and 2.1–2.5 on the four others at 1.5 m (2.8 at 10 m). It is "about 1 where faces are aligned, 2–3 elsewhere".
- **m3. `:424–428` "the 12- to 60-face bodies at $0.7$–$1.2\times10^{-11}$"** leaves out the two 5 cm plates (12 faces), which are
  $0.9$–$1.6\times10^{-10}$ at the same distance. The next sentence explains it, but the count of faces is then not
  the variable; say "the 12- to 60-face bodies other than the plates".
- **m4. Platform dependence of rounding numbers.** On Linux, Cavendish's own two tests give the same signals to $5\times10^{-13}$ and the
  same orders to 0.03, but the aligned plate at 100 sizes is $2.8\times10^{-11}$ against the committed
  $8.7\times10^{-11}$ (platform `sin`/`cos`, as the brief warned), and the aligned cube's decade growth ×95 against ×116. Quote rounding numbers
  as "of order" and say they depend on the platform's libm.
- **m5. Abstract.** Five sentences of numbers; the first result (opposite sign, 640 m) is not the paper's. See M1 and M2.
- **m6. Lean claims.** `:541–551` is accurate (I built it; §3 below). The table's final row says superposition "therefore holds at
  first order in the source", which is the linearity of the phase in $V$ with the arms fixed, an algebraic fact; it is
  not a statement about the physics. Say "as eq. (1) is linear in $V$".
- **m7. "Machine-checked" in the abstract (`:63–65`)** is followed by "with the divergence theorem for a general polyhedron as a hypothesis".
  The reader needs more: the Van Oosterom–Strackee formula, the thing the paper's numerator rule modifies, is *cited, not proven*
  (Table 3). The identity $N=h_f2A_f$ is proved; that the single `atan2` formula equals the solid angle is not. One
  clause in the abstract.
- **m8. The 5 cm plate's "R/s is to be read with the thinnest dimension" (`:493–495`)** is an assertion; the data show a
  ×10 error for a ×20 smaller field. Give the argument (the face terms are the same size, the field is smaller) or define $s$ as the thinnest dimension from the start.
- **m9. Fig. 2 holds torus voxel errors (panels c, d) in §2.** `STRUCTURE-draft-6.md` says so. It is a forward reference to §4.5 and an
  early use of "(c)" and "(d)" before they are defined. A reader at §2 meets two representations the paper has not introduced.
- **m10. "Fatiando's Harmonica (0.7.0)" (`:476`)** has no citation. Cite the software (its Zenodo record) and, for ESA's code, the version used.
- **m11. The ESA/Harmonica "lose digits" result needs its stakes stated.** $2\times10^{-9}$ rad of phase at 100 m (`:498–501`) is 4
  orders below one shot's noise. The reason it matters is the paper's own: the reference must be better than the
  errors it measures ($10^{-11}$–$10^{-8}$ rad). Say that, so a reader does not think ESA's code is unfit for anything else.
- **m12. Tables 6–9 and 11 are `\scriptsize` and `\resizebox`ed.** On the page I looked at (p. 1 only) the layout is fine; in print
  at A4 several tables will be near 5 pt. Move the long ones to supplementary material.
- **m13. Page and float count.** 28 pages, 12 figures, 13 tables. `STRUCTURE-draft-6.md` says 27.
- **m14. The Cheinet citation** is by arXiv equation numbers (`:275–276`). Acceptable, but the published numbering should be checked
  before submission (the paper's own note says it was not read).
- **m15. The data and code availability paragraph (`:1271–1280`)** points to a repository at "the commit this PDF was built from". Give the commit and an
  archive DOI (e.g. Zenodo), since five of the cited works are notes in that repository (`paperrealread`, `paperflight`,
  `paperbench`, `paperboxes`, `papersurface`) that no one outside can find by citation.

---

## 3. Claims I checked myself

Criteria were written in each script's docstring before it was run. **Result column: ✓ reproduced; ✗ failed as I wrote it down; ~ differs, reason stated.**

| claim (paper) | what I did | result |
|---|---|---|
| 40-digit reference is right (§3.3, Table 1, Fig. 5) | My own mpmath code (`check_forty.py`) on the fixture's vertices and points, all six bodies, 40 digits | ✓ agrees with the committed hi+lo reference to $\le5\times10^{-33}$ (K1) |
| ... independent of the formula | Nagy's prism at 40 digits for the aligned cube, the same points | ✓ $1.4\times10^{-32}$ (K2). The other bodies: ESA at $\sim10^{-13}$ only |
| 40 digits is enough | dps 40 against 60, aligned cube and 1280-face sphere at 1000 m | ✓ $1.3\times10^{-31}$, $9\times10^{-32}$ (K5) |
| control: a sign error is caught | one wrong edge sign in my own evaluation | ✓ changes $g$ by a factor $10^3$; fails K1 as it should |
| ours grows ε(R/s)², the triple product a power faster (§3.2) | f64 variants, aligned cube, 10→100 | ✓ ours ×106, triple + ratio log ×2081 (K3); but see M4(a): the numerator alone is ×4 |
| the numerator is what changes the class (abstract, §1.1) | 2×2 factorial (`check_factorial.py`) | ✗ the *log form* is worth ×66 at 100 sizes, the numerator ×4 (×12 at 1000); my written criterion failed |
| ours 7e-12–2e-11 at 100 sizes; plate 0.9–1.6e-10 (Table 1) | the committed Cavendish data, and my f64 (K4) | ✓ 7.1e-12–1.6e-11 (and 0.9–1.6e-10 plates); mine 5.0e-12–1.4e-11, 1.4e-10 |
| ESA ×880, Harmonica ×2800 per decade (`:491–492`) | `data/mp_reference.json` | ~ ESA ×868–1904 over six bodies (×889 aligned cube ✓); Harmonica not rerun |
| near-body $\le4\times10^{-14}$; "4.2e-15 on every other" (`:484–486`) | `forty-digits.json` | ✓ the first; ✗ the second (m1) |
| Cavendish tests reproduce (Table 1, Table 5) | reran both oracle tests on Linux (`compare_rerun.py`) | ✓ signals $4.8\times10^{-13}$, orders ≤0.03; rounding-level rows differ ×1–3 (m4) |
| orders of Table 5; 54–10 000 times smaller at 10 m (`:750–753`) | refitted from `conv.json`; ratios at $n=64$ | ✓ every order to 0.000; ratios 54–10 233; control fit on two pitches differs by up to 1.7 |
| $k_\mathrm{eff}T^2$, $v_\mathrm{kick}$, separation, apex (`:213–216`) | from $\hbar$, $m_{87}$, $\lambda$ | ✓ $4.797\times10^{9}$, 6.578 m s⁻¹, 4.802 m, 5.007 m; the arms close at $2T$ (−1.45 cm both) |
| transfer function: 1 % at 0.076 Hz … 1.2e-3 at 10 Hz; sidelobe 0.047 at 1.96 Hz; 3.7 and 4.4 Hz | recomputed | ✓ all (0.0101, 0.0970, half at 0.607 Hz; 1.24e-3; 0.0472 at 1.959; 3.67; 4.36) |
| σ = 5e-5 one-sided, 7e-5 two-sided (`:188–189`) | recomputed | ✓ 5.00e-5, 7.07e-5 |
| leading/flight crossings (`:248–252`) | independent code (`check_leading.py`) | ~ 26/87 m (paper 29/94: grid points, M8); mid-tower 15/47 ✓; ray 49 m, 648 m ✓; 5.8 %, 1.6 % ✓ |
| near-field ratios, flight against leading (`:253–258`) | point mass, 1.5 m | ✓ −2.79 level, −0.60 on the ray: same sign flip, magnitude in the paper's 1.6–2.8 band |
| flight = leading for uniform gradient | $V=-\Gamma z^2/2$ | ✓ to 0 (L1, calibrates the sign) |
| Earth's rotation: 0.39 mm, 0.32 mm gap (`:1100–1106`) | arms integrated with Coriolis, 51.8° N | ✓ 0.387 mm, 0.316 mm |
| Table 12 (omitted) | `scripts/omitted.py` | ✓ output identical to `data/omitted.txt`; first-order stand-in $+43.3251$ (paper +43.3) |
| double-layer average $-h^4\mathbf n/(12\|\mathbf n\|_1)$ (`:672–678`) | algebra by hand | ✓ ($\int\mathbf x\,dV=0$, $\int\mathbf x\mathbf x^{\mathsf T}dV=h^5\mathbf 1/12$, $a=h\|\mathbf n\|_1/2$) |
| Lean: no `sorry`, three axioms on 17 theorems (`:543–551`) | `lake exe cache get && lake build` | ✓ build succeeded, 17 `#print axioms` lines all `[propext, Classical.choice, Quot.sound]`; deprecation warnings only (log kept) |
| Lean's hypotheses are as the table says | read `Polyhedron.lean` | ✓ `DivergenceTheorem`, `GreenTheorem` are hypotheses; $\omega_f$ is *defined* as the integral; VOS cited |
| references (§6) | 58 DOIs through Crossref | ✓ 56 resolve and match (title, first author, year, volume); `hogan2008` is mEDRA (as the paper says); `muller2013` is only an accent mismatch |
| the built PDF is the committed one | tectonic 0.15.0, text diff | ✓ 28 pages, identical text |

## 4. Claims I could not check

- **The shapes study (§4.4–4.6, Tables 6–9, Figs. 9–12).** It downloads six meshes, runs for hours and its kernels are in a separate note. I read the
  generated tables and the note's criteria; I did not rerun it. These are the floats marked provisional.
- **The inference tables (Table 11, Figs. 11–12).** Needs the same study and its Jacobians. I checked the formulas
  (Cutler–Vallisneri, Cauchy–Schwarz) but not the equation number in Cutler and Vallisneri, which I could not open.
- **ESA's and Harmonica's numbers.** I used the recorded values (`mp_reference.json`, `accuracy.json`) and could not rerun the tools (§ top).
- **Timings (48.5, 55, 75–107 ns; 5–6 µs; GPU 2.7–17 ns).** They are the author's machines (a working desktop; a GTX 1660 SUPER). I did not rerun them and a referee cannot.
- **GPU float-float (§6.4).** One card, one driver; the claim that the driver removed error-free transforms is anecdotal.
  I would want at least a second vendor.
- **Hogan et al. §5.2.1, Carlton and McCabe eq. 11, Badurina et al. Table 1, Cheinet's published numbering, Okabe eq. 45,
  Holstein's equation numbers.** The paper's own notes record which were read; I did not re-read them.
- **The Python port (`conv_real.py`) against the compiled kernels at $10^{-14}$ and the Gauss-panel convergence of the flight read.** I took Cavendish's run as the reference.

## 5. Where I think the argument is strong

- The *separation* of facet error and voxel error (`:633–642`, §4.6) is the paper's best idea, and it is measured with a number
  ($4\times10^{5}$ times) a reader remembers. Keep it prominent.
- The pre-written criteria, with their failures reported (C3, the decimations, the 40-digit bar), are better practice than most of the field.
- The isotropy argument for why turned faces do better (§4.2) is clean and checks by hand.
- The omitted-effects table (Table 12) is the kind of paragraph that is usually missing. It needs one more row (M7) and a
  sentence in the abstract.

## 6. Missing references

All DOIs below are the best Crossref match for the intended work (`find_refs.out`); I checked title, first author, journal, volume and pages (the year to within one)
against the match. What each paper *contains* (for instance which source masses an experiment used) is from memory and is not checked: the author
should read each before citing it. The paper's bibliography (58 DOIs, 56 resolve and match) is otherwise in good order.

**Atom-interferometer source-mass experiments and instruments** (needed for M2):

| work | DOI |
|---|---|
| Fixler et al., *Science* 315, 74 (2007), Newtonian constant by atom interferometry | 10.1126/science.1135459 |
| Lamporesi et al., *Phys. Rev. Lett.* 100, 050801 (2008) | 10.1103/PhysRevLett.100.050801 |
| Rosi et al., *Nature* 510, 518 (2014) | 10.1038/nature13433 |
| Biedermann et al., *Phys. Rev. A* 91, 033629 (2015), Testing gravity with cold-atom interferometers | 10.1103/PhysRevA.91.033629 |
| Asenbaum et al., *Phys. Rev. Lett.* 118, 183602 (2017), phase shift from spacetime curvature | 10.1103/PhysRevLett.118.183602 |
| Overstreet et al., *Science* 375, 226 (2022), gravitational Aharonov–Bohm effect (a source-mass experiment) | 10.1126/science.abl7152 |
| Dimopoulos et al., *Phys. Rev. D* 78, 042003 (2008), General relativistic effects in atom interferometry (the second-order and relativistic terms §5.3 sizes) | 10.1103/PhysRevD.78.042003 |
| Snadden et al., *Phys. Rev. Lett.* 81, 971 (1998), and McGuirk et al., *Phys. Rev. A* 65, 033608 (2002), the gradiometer | 10.1103/PhysRevLett.81.971; 10.1103/PhysRevA.65.033608 |
| Peters, Chung and Chu, *Metrologia* 38, 25 (2001) | 10.1088/0026-1394/38/1/4 |
| Dickerson et al., *Phys. Rev. Lett.* 111, 083001 (2013), rotation compensation (for the Earth's-rotation term) | 10.1103/PhysRevLett.111.083001 |
| Abe et al. (MAGIS-100), *Quantum Sci. Technol.* 6, 044003 (2021); Canuel et al. (MIGA), *Sci. Rep.* 8, 14064 (2018); Zhan et al. (ZAIGA), *Int. J. Mod. Phys. D* 29, 1940005 (2020) | 10.1088/2058-9565/abf719; 10.1038/s41598-018-32165-z; 10.1142/S0218271819400054 |
| Junca et al., *Phys. Rev. D* 99, 104026 (2019), Earth gravity-field fluctuations with the MIGA antenna; Harms, *Living Rev. Relativ.* 18, 3 (2015) | 10.1103/PhysRevD.99.104026; 10.1007/lrr-2015-3 |
| Storey and Cohen-Tannoudji, *J. Phys. II France* 4, 1999 (1994), the path-integral route to the first-order phase the paper cites through Hogan | 10.1051/jp2:1994103 |

**Polyhedra, numerics and the other codes** (needed for M4 and the "comparison with more codes"):

| work | DOI |
|---|---|
| Pohánka, *Geophys. Prospect.* 36, 733 (1988) | 10.1111/j.1365-2478.1988.tb02190.x |
| Singh and Guptasarma, *Geophysics* 66, 521 (2001) | 10.1190/1.1444942 |
| Waldvogel, *Z. angew. Math. Phys.* 30, 388 (1979), the potential of homogeneous polyhedra | 10.1007/BF01601950 |
| Hamayun, Prutkin and Tenzer, *J. Geodesy* 83, 1163 (2009), polyhedra of linearly varying density (for the polynomial-density extension) | 10.1007/s00190-009-0334-1 |
| Shewchuk, *Discrete Comput. Geom.* 18, 305 (1997), the standard reference for the rounding of triple-product predicates | 10.1007/PL00009321 |
| Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. (SIAM, 2002), for the "a sum is computed to ε times its largest term" step | 10.1137/1.9780898718027 |
| Harmonica and ESA's package: cite the software records (versions used) | — (not in Crossref) |

I did not check the Götze and Lahmeyer, Paul or Barnett papers on polyhedra; the author should look at them if the
related-work paragraph is to claim completeness. The paper's own 58 DOIs I did check. `hogan2008` has no Crossref record (mEDRA) and `zhou2016` is DataCite; the paper's notes record this.

## 7. Which of the planned extensions matter to a referee

Ordered by what I would need to see. "Split" means which paper it belongs to if the paper is split (§8).

**Needed before I would recommend publication**

1. **Reproduction of published atom-interferometer source-mass experiments (split: B).** The model has no external
   check (M2). One published *calculated* phase (e.g. the source-mass term of Rosi et al. or Fixler et al.) reproduced
   within its stated uncertainty from the published geometry, with the cylinders as polyhedra or as exact elements, would
   do more than every internal comparison in the paper. State beforehand what "reproduced" means (the published model's uncertainty, not the measured value). I rank this first.
2. **The end-to-end world read, measured (split: B).** §7.1 says the layered read "is a projection". The cost
   headline and the "(d) at 22 cm" headline both depend on it. If the extension is not done, the abstract must
   not make the claim. This is the second item.
3. **Earth's rotation in the read model (split: B).** It is the largest omitted effect (M7), the paper concedes
   that its absolute claims depend on it, and it is cheap (the arms are already integrated). Add the *compensated* residual
   too, since a real instrument compensates. The cloud's size and velocity spread belongs with it.
4. **A benchmark suite (split: A, and cited by B).** The fixture of 40-digit values on six bodies, with the f64 code
   and the other tools' results, is the most citable artefact. Release it with a DOI, a stated tolerance per case, and a script that
   runs any code against it (my `check_forty.py` is a starting point). The control arm (a deliberate sign error) belongs in it.

**Valuable, not required**

5. **Comparison with more codes (split: A).** Two codes already show the rounding classes. The more informative
   addition is *not more tools* but a second 40-digit evaluation by a different formula (M4 b) and, for cost, ESA's
   evaluable restricted to potential and attraction. One more family (Pohánka, or Singh–Guptasarma) is enough.
6. **More of the derivation in Lean (split: A).** The most valuable pieces are: the box's face and edge theorems composed into
   one hypothesis-free theorem (the paper says it is index bookkeeping), and a proof that the Van Oosterom–Strackee `atan2` equals
   $\int_f h/r^3\,dS$, because that is the formula the numerator rule changes. The general divergence theorem
   should stay a hypothesis; Mathlib will not have it soon. Commit the axiom log (mine is `lean_build.log`).
7. **GPU float-float precision (split: A or B).** Useful if a second device and driver (a different vendor) are added; as it
   stands it is one card.
8. **Third moments for the octupole problem (split: B).** Already a result of the follow-up note (20–60× at 0.5 m).
   For the paper's question, the arms never come within 0.88 m of a surface, and (d) already sits $10^{5}$ below what the
   inference can see. The third moment matters only if the paper claims arms within a few cells of the body. One paragraph.

**Would not help this paper**

9. **Rod and sheet elements, polynomial density, moving and articulated bodies (split: separate papers).** Each is a
   new element or a new model, with its own accuracy question. Polynomial density has closed forms already in the literature
   (Hamayun et al.), so it needs a comparison, not a new derivation. Moving rigid bodies are already in §2; articulated
   bodies are engine features. Adding them would extend a paper that is already too long (M1).

## 8. Clarity and length

- **Length.** 28 pages, 12 figures, 13 tables, abstract of about 410 words and 52 numbers. For a journal this is two papers. If the paper
  is split:
  - **A, "The closed form, evaluated stably and checked against 40 digits"** (§3, the benchmark suite, the Lean section, a short
    related-work, GPU float-float if kept): about 12 pages. Natural for a numerical-methods or geodesy journal.
  - **B, "How accurately must boundary cells be represented to read a gravity gradiometer?"** (§2, §§4–6, the omitted effects, the published-experiment reproduction):
    about 18 pages. Natural for an instrument-physics or computational-physics journal. It cites A for the reference.
  - If one paper is kept, move §4.4–4.6 detail, Tables 6–9, the Lean table and the appendices to supplementary material.
- **Structure inside a section.** §3.2 has five paragraphs about rounding; a single sentence at the top of each ("Face terms: …; edge terms: …") would let a reader skim.
  §4.4 (ten shapes) mixes a sweep, a placement artefact and a pitch table in one subsection; the placement artefact deserves its own heading.
- **Draft residue.** Task IDs, "before S5", slice names and `\provisional` tags (M3), "Cavendish" as a name that is never described. Say once what
  Cavendish is (a voxel world engine around an array of gradiometers; cite the repository) and drop the rest.
- **Figures.** Captions are good and self-contained. Fig. 2 (m9) should be split or moved. Fig. 4 needs the fourth curve (M4 a).
- **Notation.** (a)–(e), (c★), (d★) and the panel letters (a)–(d) of Figs. 2 and 6 still share letters. Use words for the techniques ("fill + centroid", "cut-cell moments") in prose and keep letters for panels.
- **Tone.** The tags \tagM, \tagMo, \tagD and "Look at …" in captions are helpful; keep them.

## 9. What would make it clearly publishable

A checklist, in the order I would do it:

1. Decide the split (§7, §8). Retitle each paper for what it does.
2. Regenerate every provisional float with the engine, or remove it and the abstract's numbers that rest on it (M3). Strip internal identifiers.
3. Reproduce one published source-mass calculated phase; state the success criterion first (M2).
4. Measure the end-to-end read once (CPU, one body, one accuracy) and report wall-clock; otherwise cut the abstract's cost sentence (M5).
5. Put rotation, its compensated residual and the cloud into Table 12, and carry the result into the abstract's absolute claims (M7).
6. Show the 2×2 factorial; state where each numerical choice matters; add one independent formula at 40 digits for a non-box body (M4).
7. Add a Monte-Carlo fit at the reported thresholds, state the 4-across proxy accuracy and the scale-factor assumption (M6).
8. Fix m1, m2, m3, m10 (wrong or missing statements) and quote rounding numbers as platform-dependent (m4).
9. Commit the Lean axiom log; compose the box theorems; say in the abstract that the solid-angle formula is cited (m6, m7).
10. Archive the repository with a DOI and cite the five notes through it (m15).
11. Cut the abstract to three claims with one number each.

With items 1–6 done I would recommend acceptance in a numerical-methods journal for paper A, and, with 3–5 and 7 done, in an
instrument-physics journal for paper B. I would be glad to see either again.

---

*Files for this report:* `docs/research/paper-referee-draft-6.md` (the note: method, every number tagged measured or derived, every citation
checked) and `docs/research/paper-referee-draft-6/` (scripts, outputs, `outputs.txt`, `lean_build.log`, `rerun-linux/`).
