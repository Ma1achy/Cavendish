# Referee report on draft 6: what was checked, how, and what it found

For the polyhedral-gravity paper (`docs/papers/polyhedral-gravity/`, draft 6, 28 Nov 2026). The report
itself is [`REVIEW-draft-6.md`](../papers/polyhedral-gravity/REVIEW-draft-6.md). This note holds the
method and the measurements behind it. Scripts, data and outputs are in `paper-referee-draft-6/`
(`outputs.txt` has the output of every script that prints; each script's docstring has its pass criteria,
written before the first run). Every number below is tagged **[measured]** (a run in this session,
reproducible with the named script), **[derived]** (algebra or a recomputation from a formula) or
**[recorded]** (read from a committed file I did not regenerate).

The referee acted as a demanding, fair reader who has not seen the earlier drafts. It did not edit
`paper.tex`, `refs.bib`, `plan/tasks.yaml` or the README's table. It contacted no one: external access was
Crossref, the Lean, Mathlib and tectonic downloads, and the Rust crates.

## Summary

1. **The paper's measurements reproduce.** The 40-digit reference, the orders of Table 5, the instrument
   numbers of §2, the Coriolis numbers of §5.3 and `omitted.py` all recompute from scratch or from the raw
   data. The Lean proofs build with only Lean's three axioms. 56 of 58 DOIs resolve in Crossref and match
   (one is a different registry, one an accent mismatch).
2. **Recommendation: major revision, and a split into two papers** (the closed form and its numerics;
   the read, the representations, the budget and the cost). The owner decides where and whether to publish.
3. **The numerator rule is worth much less than the edge logarithm in the range the paper plots** (×4 against
   ×66 at 100 body sizes; §2 below). The abstract credits the numerator. My own written criterion for this
   (numerator ≥ 30×, log ≤ 3×) failed, and is recorded as failed.
4. **There is no external validation of the instrument model, ten of the 25 floats are provisional, and the
   cost claim is a model.** These are the three things that stand between the paper and a journal.
5. **Two statements in the paper are wrong against its own data** (`:485–486` and the "1–2" for the sampled
   fill), and the quoted crossing distances 29 m and 94 m are grid points; the interpolated values are 26 m
   and 87 m.
6. **One effect is missing from the omitted-effects table**: the finite size and velocity spread of the cloud,
   which my order-of-magnitude estimate puts at $2.6\times10^{-5}$ to $1.1\times10^{-3}$ rad for the
   mean phase (half to 22 shots' noise) in the paper's own scene. **[derived]**

## 1. Method

- The paper was read in full and built with tectonic 0.15.0 (28 pages, text identical to the committed PDF).
- A claim was checked when a recomputation from first principles or from the raw data was possible in this
  session (CPU, no GPU). Each check has a script with its pass criterion in the docstring, the criterion
  written before the first run, and a control arm where the property could be broken on purpose.
- Anything in the paper's own pipeline that I reran (the two Cavendish oracle tests) was run in a scratch
  git worktree so the committed data were not touched; the regenerated JSON is in `rerun-linux/`.
- ESA's package and Harmonica were not rerun: the session's permission check refused `pip install`, and I did not work around it.

## 2. Measurements

### 2.1 The 40-digit reference and the closed form [measured]

`check_forty.py`, `analyse_forty.py`, `check_factorial.py`. Vertices and field points are the committed
f64 fixture (`oracle/fixtures/paper/polyhedral/`); the code is my own (mpmath, 40 digits), not
`mp_reference.py` or `skin_bench.py`.

| id | criterion (written first) | result |
|---|---|---|
| K1 | my 40-digit $g$ equals the fixture's hi + lo reference to $10^{-25}$, all bodies and points | pass: worst $5.0\times10^{-33}$ |
| K2 | my $U$ equals Nagy's prism at 40 digits to $10^{-30}$ (aligned cube) | pass: $1.4\times10^{-32}$ |
| K3 | f64 with $h_f2A_f$ + log1p grows ≤ ×300 from 10 to 100 sizes; with triple product + ratio log ≥ ×500 | pass: ×106 and ×2081 |
| K4 | at 100 sizes the f64 error of the five bodies lies in $3\times10^{-12}$–$3\times10^{-10}$ | pass: $5.0\times10^{-12}$–$1.4\times10^{-10}$ (every third point of the sphere) |
| K5 | 40 and 60 digits agree to $10^{-30}$ at 1000 sizes (cube, 1280-face sphere) | pass: $1.3\times10^{-31}$, $9.1\times10^{-32}$ |
| control | one wrong edge sign must break K1 | pass: $g$ changes by a factor $1.2\times10^{3}$ |
| F | at 100 sizes the numerator alone is worth ≥ 30×, the edge logarithm alone ≤ 3× | **failed**: numerator ×4, log ×66 |

The factorial (aligned cube, worst of three directions at each distance):

| variant | 10 sizes | 100 sizes | 1000 sizes |
|---|---|---|---|
| $h_f2A_f$ + log1p | $6.9\times10^{-14}$ | $7.3\times10^{-12}$ | $5.3\times10^{-10}$ |
| triple + log1p | $7.6\times10^{-14}$ | $2.9\times10^{-11}$ | $6.5\times10^{-9}$ |
| $h_f2A_f$ + ratio log | $2.3\times10^{-13}$ | $4.8\times10^{-10}$ | $2.3\times10^{-7}$ |
| triple + ratio log | $2.3\times10^{-13}$ | $4.8\times10^{-10}$ | $2.3\times10^{-7}$ |

The paper's own `data/cavendish/farfield.txt` (columns A = triple product, B = kernel, C = naive log; the
Rust test `far_field_by_distance`, read in `crates/cav-core/src/polyhedral/tests.rs:328–345`) gives the same picture **[recorded]**: A/B =
1.5 at 100 sizes, 15 at 1000, 195 at $10^4$; C/B = 33, 340, 4900. The numerator's class-3 growth appears
beyond about $10^3$ sizes.

The K2 check is the only independent check of the *algebra* at 40 digits (the cube); for the other five
bodies the independent evidence is ESA's recorded values, ~$10^{-13}$ near the body.

Per-decade growth, 10 to 100 sizes (g, worst of the directions at each radius) **[recorded]**:
ours ×60–164 over the six bodies of `mp_reference.json` and ×72–132 over Cavendish's seven in `forty-digits.json`; ESA ×868–1904
(`mp_reference.json`); the aligned cube ×116 and ×889. On the Linux rerun of Cavendish's own test the
aligned cube is ×95 **[measured]**.

### 2.2 Cavendish's two paper tests on Linux [measured]

`compare_rerun.py`, `rerun-linux/` (`cargo test --release --manifest-path oracle/Cargo.toml --test polyhedral
forty_digits_for_the_paper -- --ignored`, and `--test benchmark the_benchmark_for_the_paper`; 70 s and 45 s
after compiling). Criteria: signals to $10^{-9}$, orders to 0.1, 40-digit errors within a factor 4 of the
committed ones. All pass: signals differ by $4.8\times10^{-13}$, the worst order by 0.032, the worst error ratio is 3.1
(the aligned plate at 100 sizes: $2.8\times10^{-11}$ against $8.7\times10^{-11}$). The committed data come from the
owner's PC, and the brief said the platform's `sin`/`cos` differ; rounding-level numbers are platform-dependent
by ×1–3, which the paper should say (review m4). On the rerun, the oracle test's printout gives
the decade slopes 2.23 (Cavendish) and 2.94 (ESA, least).

### 2.3 Table 5's orders and ratios [measured]

`check_orders.py` refits the log–log slope over $n=8$–64 from the raw errors in `conv.json`:
every printed order is reproduced to 0.000; the control (a fit on the last two pitches) differs by up to
1.7, so the check can tell fits apart. The 1.5 m / 10 m ratios at $n=64$ run from 54 (0/1 on the turned cube) to 10 233
(second moment on the plate), the paper's "50–10 000". The ranges of orders match the generated macros
(sampled fill 0.8–2.5 at 1.5 m, 0.9–2.8 at 10 m: the abstract's "1–2" is therefore wrong).

### 2.4 The instrument model [measured/derived]

`check_read.py`, `check_leading.py` (independent of the paper's scripts; physics only: instantaneous kicks,
uniform $g$, $^{87}$Sr, $n=1000$, $T=0.73$ s, $u_0=3.86$ m s$^{-1}$, $\Delta r=5$ m).

| quantity | paper | mine |
|---|---|---|
| $k_\mathrm{eff}T^2$ | $4.80\times10^{9}$ | $4.797\times10^{9}$ **[derived]** |
| $v_\mathrm{kick}$, separation, apex | 6.58 m s⁻¹, 4.8 m, 5.01 m | 6.578, 4.802, 5.007 **[derived]**; arms close at $2T$ (−1.45 cm) |
| 1 % / 10 % down, half | 0.076, 0.24, 0.61 Hz | 0.0101 and 0.0970 at those two, half at 0.607 Hz **[derived]** |
| first sidelobe | 0.047 at 1.96 Hz | 0.0472 at 1.959 Hz |
| sinc² below $10^{-2}$; envelope | 3.7, 4.4 Hz | 3.67, 4.36 Hz |
| σ one- and two-sided | 5, 7 ×10⁻⁵ | 5.00, 7.07 ×10⁻⁵ |
| Coriolis, maximum and gap | 0.39, 0.32 mm | 0.387, 0.316 mm |
| flight = leading for a uniform gradient | — | equal to 0 (calibrates the sign) |
| point mass level with the lower launch: 10 %, 1 % beyond | 29, 94 m | **26, 87 m** (paper's values are grid points; `spatial.py` uses `geomspace(1, 300, 60)`) |
| point mass at mid-tower | 15, 48 m | 15, 47 m |
| the 17° ray | 44–68 m, ~640 m, 5.5 % at 100 m, 1.5 % at 400 m | 49 m, 648 m, 5.8 %, 1.6 % |
| flight / leading at 1.5 m | 1.6–2.8, opposite sign | −2.79 (level), −0.60 (17° ray) |
| first-order phase of the 1.38 t stand-in | +43.3 rad | +43.3251 rad |

`scripts/omitted.py` was rerun: its output is byte-identical to `data/omitted.txt` **[measured]**.

### 2.5 An effect the paper does not list: the cloud [derived]

`estimate_cloud.py`. Same first-order model; a 1382 kg point mass 1.5 m from the lower launch point and level
with it; the mean over a cloud of rms position $\sigma_x$ and rms transverse velocity $\sigma_v$ moves the phase by
$\tfrac12(\sigma_x^2\partial_x^2+\sigma_v^2\partial_v^2)\Delta\Phi$ (second differences with step 1 cm; horizontal
directions only; vertical position and velocity not computed). Numbers: $\partial_{x}^2\Delta\Phi=+63.5$,
$\partial_y^2=-32.5$ rad m⁻²; $\partial_{v_x}^2=+43.0$, $\partial_{v_y}^2=-21.3$ rad (m/s)⁻². Results:
$2.6\times10^{-5}$ rad for (1 mm, 1 mm s⁻¹); $1.1\times10^{-3}$ rad for (1 mm, 1 cm s⁻¹); $1.1\times10^{-5}$ rad for
(0.1 mm, 1 mm s⁻¹). Control: a field with no horizontal curvature gives exactly 0. This is an estimate of a
class of effect, not of any real cloud (no real temperature or size is assumed).

### 2.6 Lean [measured]

`lean_build.log`: `elan` installed Lean 4.36.0 from the toolchain file, `lake exe cache get`
(Mathlib cache, 67 s) and `lake build` (30 s) in a scratch copy; "Build completed successfully (18266 jobs)",
seventeen `#print axioms` lines, each `[propext, Classical.choice, Quot.sound]`; deprecation and linter
warnings only. `Polyhedron.lean` states `DivergenceTheorem` and `GreenTheorem` as `Prop` hypotheses; `Face.ω`
is *defined* as the integral $\int_f h/r^3\,dS$; the Van Oosterom–Strackee formula is cited, not proven. All as the paper's Table 3 says.

### 2.7 References [measured]

`check_refs.py`: of 67 entries, 58 have a DOI; 56 resolve through Crossref and match title, first author,
year (±1) and volume; `muller2013` differs only in the accent of the author's name; `hogan2008`'s DOI (mEDRA) is
not in Crossref, as the paper's notes record. Nine entries have no DOI: the two Strakhov papers (cited second-hand
through Holstein et al., as the paper says), `zhou2016` (an arXiv DataCite DOI), `darnell2011`, and the five repository notes. No
entry is uncited and none is missing (checked against the `\cite` keys in `paper.tex`).

## 3. Citations proposed in the report, and how each was checked

`find_refs.py` (Crossref bibliographic search; `find_refs.out` has the best two matches). I checked title,
first author, journal, volume and pages (year within one) of the best match; what each paper contains is
from memory and not checked, and the report says so.

- Source-mass atom-interferometer experiments: Fixler et al. 2007 (10.1126/science.1135459), Lamporesi et al. 2008
  (10.1103/PhysRevLett.100.050801), Rosi et al. 2014 (10.1038/nature13433), Biedermann et al. 2015
  (10.1103/PhysRevA.91.033629), Asenbaum et al. 2017 (10.1103/PhysRevLett.118.183602), Overstreet et al. 2022
  (10.1126/science.abl7152).
- Instruments and effects: Dimopoulos et al. 2008 (10.1103/PhysRevD.78.042003), Snadden et al. 1998
  (10.1103/PhysRevLett.81.971), McGuirk et al. 2002 (10.1103/PhysRevA.65.033608), Peters et al. 2001
  (10.1088/0026-1394/38/1/4), Dickerson et al. 2013 (10.1103/PhysRevLett.111.083001), Abe et al. 2021
  (10.1088/2058-9565/abf719), Canuel et al. 2018 (10.1038/s41598-018-32165-z), Zhan et al. 2020
  (10.1142/S0218271819400054), Junca et al. 2019 (10.1103/PhysRevD.99.104026), Harms 2015 (10.1007/lrr-2015-3).
- Polyhedra and numerics: Pohánka 1988 (10.1111/j.1365-2478.1988.tb02190.x), Singh and Guptasarma 2001
  (10.1190/1.1444942), Waldvogel 1979 (10.1007/BF01601950), Hamayun et al. 2009 (10.1007/s00190-009-0334-1),
  Shewchuk 1997 (10.1007/PL00009321), Higham 2002 (10.1137/1.9780898718027).
- bibtex entries for the paper would be in `sections/referee-draft-6.bib` if the owner asks for a section; this note does not write it
  (the brief asked for the review only).

## 4. The planned extensions, ranked for a referee

Needed: reproduction of a published source-mass calculation; the end-to-end world read; Earth's rotation (with
the compensated residual and the cloud); a benchmark suite. Valuable: a second 40-digit formula and one more code
family; the box and Van Oosterom–Strackee theorems in Lean; a second GPU vendor. Little value for this paper:
third moments (the paper's arms never come within 0.88 m of a surface and (d) is already $10^{5}$ below the
inference), rod and sheet elements, polynomial density (cite Hamayun et al.; a comparison, not a derivation),
moving and articulated bodies. A split puts the closed form, Lean, benchmark suite, codes and float-float in
one paper and the read, representations, budget, cost and experiment reproduction in the other. Reasons in the report, §7–§8.

## 5. Calls worth a second look at the next checkpoint

1. **The split.** Whether to split, and into which two, is the owner's decision; the report only says what a referee would say.
2. **What counts as "reproduced"** for the published source-mass experiment. I suggest: the published model's calculated phase
   within its stated uncertainty, fixed before the run.
3. **Whether the abstract's cost sentence stays** before the end-to-end read exists.
4. **Provisional rows.** The report's M3 asks for them to be regenerated or cut; TASK-S5-29 is the place.

For George: whether AION-10's sequence compensates the Earth's rotation, and the cloud's size and temperature at launch (the paper's
model stands in until he says; one line in `plan/PROGRESS.md`).

## 6. Reproducing

```text
cd docs/research/paper-referee-draft-6
python3 check_forty.py && python3 analyse_forty.py     # 40 digits, Nagy, dps 60, control; ~10 s
python3 check_factorial.py                              # the 2x2
python3 check_orders.py                                 # Table 5's orders from conv.json
python3 check_read.py && python3 check_leading.py       # instrument numbers, crossings
python3 estimate_cloud.py                               # the cloud estimate
python3 check_refs.py && python3 find_refs.py           # Crossref (about 2 min and 1 min)
python3 compare_rerun.py                                # the Linux rerun against the committed data
```

The Rust reruns and the Lean build need `cargo` and `elan` (commands at the top of `rerun-linux/*.log` and
in the report); they are not scripted here because they write into the repository's data directory
unless run in a scratch worktree.
