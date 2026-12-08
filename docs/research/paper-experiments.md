# Reproducing published source-mass experiments

Research note for the polyhedral-gravity paper (the owner's extension of 8 Dec 2026, "reproduction of published
atom-interferometer source-mass experiments"). Question: do published phases of atom interferometers next to a
known source mass follow from Cavendish's forward model when the published geometry is built as scenes, and
where does the published text stop being enough to say? Scripts, scenes, data and the picture are in
[`paper-experiments/`](paper-experiments/); the proposed section is
[`../papers/polyhedral-gravity/sections/experiments.tex`](../papers/polyhedral-gravity/sections/experiments.tex)
with its bibtex entries, table and figure. The pass criteria were written and committed before anything was
computed ([`CRITERIA.md`](paper-experiments/CRITERIA.md), commit `6f62a76`). Every number below comes from one
of those scripts and its JSON; **[measured]** is a computed result, **[derived]** a closed-form or
arithmetic consequence, **[paper]** a number printed in the cited paper, **[assumed]** something no paper gave.

## Summary

- **Rosi et al. 2014 (Nature 510, 518) is the one that can be rebuilt**, and it was: 24 tungsten cylinders in
  configurations C and F, the Rb-87 gradiometer with $T = 160$ ms, the measured $\Phi_{C-F} = 0.547870(63)$ rad.
  Nothing was added to Cavendish: the experiment's instrument is the scene's instrument fields, the source masses
  are the engine's `Cylinder` bodies (read `Exact`, analytic) or `Triangles` prisms (the polyhedral kernel).
- **Cavendish's read of the scene equals an independent script to $9.4\times10^{-14}$ rad** (E1, bar $10^{-9}$),
  on C, F and C − F, on three scene variants. [measured]
- **Cylinders as polyhedra converge as $N^{-4}$** (E2): $8.4\times10^{-5}$ rad at 8 sides, $1.9\times10^{-8}$ at 64,
  $7.4\times10^{-11}$ at 256 ($16\times$ per doubling; the criterion as written said $4\times$ and **is not met**
  on that point; both absolute bounds are met). [measured] The $N^{-4}$ is explained: an equal-area regular
  $N$-gon has the circle's polar moment to $O(N^{-4})$ (the relative difference $2.3\times10^{-3}$ at $N=8$,
  $5.2\times10^{-7}$ at 64, $2.0\times10^{-9}$ at 256). [derived]
- **The absolute value is reproduced to $1.5\times10^{-3}$, which is as far as the text lets one say** (E3 met):
  cylinders only, cloud-averaged, at the paper's $G$: $\Phi_{C-F} = -0.53072$ rad against the $0.53151$ rad the paper
  implies. The sign is the engine's convention. The text fixes the target to a part in $10^{3}$ only
  (cylinder mass "about 516 kg", share "97.0 %", the atoms' height $1.0\times10^{-3}$ per mm), so this is **not** a
  test at the experiment's 150 ppm.
- **Four of the paper's six stated sensitivities (Table 1) are not reproduced** (E4 met for two): the clouds' vertical size (model 68 ppm, paper 56) and the cylinders' radial position read as
  independent errors (29, 38) agree; the horizontal position misses by 1.504 (bar 1.5), the apogee time by 2.3, the
  vertical position by 22 and the horizontal size by 15. The vertical-position miss has a diagnosis
  (§5): the model's signal is flat in the clouds' height at +4.9 mm from the stated reference, which is where the
  paper says the design puts it. This is a post-hoc diagnosis, not a result.
- **The air correction is reproduced** (E5): $-\rho_{\rm air}/\rho_W = -60$ to $-66$ ppm for 1.1–1.2 kg m⁻³ against
  the paper's $+60 \pm 6$ ppm. [derived]
- **The papers that cannot be rebuilt are listed**, and what to ask for is in §7 and in `plan/PROGRESS.md`.

## 1. The candidates, ranked by how completely they can be reproduced

"Opened" means the arXiv full text was read with `pdftotext` on 8 Dec 2026; nothing behind a paywall was.

| rank | experiment | opened | geometry in the text | timing and launch | phase and uncertainty | verdict |
|---|---|---|---|---|---|---|
| 1 | Rosi et al. 2014, Nature 510, 518 (arXiv:1412.7954, 27 pp with Methods) | yes | 24 cylinders: diameter 99.90 mm, height 150.11 mm, ≈516 kg; centres on circles of radius $2R$ and $2\sqrt3R$; platform centres 40, 261 mm (C) and −74, 377 mm (F) above the lower cloud's apogee | $T$ = 160 ms; clouds 328 mm apart, apogees ≈60, 90 cm; π pulse ≈6 ms before; Rb-87, Raman; cloud sizes | 0.547870(63) rad (C − F); 97.0 % cylinders, 2.8 % supports; Table 1 budget | **reproduced** (§3–5), supports and masses missing |
| 2 | Asenbaum et al. 2017, PRL 118, 183602 (arXiv:1610.03832; supplemental material not in the arXiv file) | yes | 7 lead bricks, 84 kg; positions only on the Fig. 3 schematic (25 cm, 7.2 cm, 32 cm) | $n=20$, $T$ = 600 ms, $L$ = 32 cm, $h$ = 8.45 m | ≈1.0 rad (Fig. 3b: 3.6 and 2.6 rad), no uncertainty printed | **indicative only** (§6) |
| 3 | Lamporesi et al. 2008, PRL 100, 050801 (arXiv:0801.1580) | yes | same masses, 100.00 × 150.20 mm, 516 kg; positions only in figures | $T$ = 160 ms, π pulse 5 ms *after* the apogees (the later papers say before) | Fig. 3 phases only (≈1.3–1.9 rad); $G$ = 6.667(11)(3) | not reproduced (no positions) |
| 4 | Sorrentino et al. 2014, PRA 89, 023607 (arXiv:1312.3741) | yes | none beyond the figure | launch speeds 4.3, 3.5 m/s; velocity $gT+gt_a$ at the first pulse, $t_a$ ≈ 5 ms; Coriolis | ΔΦ errors only | used for the timing (E6) |
| 5 | Sorrentino et al. 2010, NJP 12, 095009 (arXiv:1002.3549) | yes | 24 cylinders, 100 × 150 mm, 516 kg, two titanium platforms; positions measured to 5 µm rms | — | — | confirms the setup, no new numbers |
| 6 | Fixler et al. 2007, Science 315, 74 | **no** (not on arXiv) | — | — | — | for the owner |
| 7 | Overstreet et al. 2022, Science 375, 226 (gravitational Aharonov–Bohm) | **no**: no arXiv number was found | — | — | — | for the owner |
| — | Hamilton et al. 2015 (arXiv:1502.03888), Jaffe et al. 2017 (arXiv:1612.05171) | titles only | sphere source masses; the result is an acceleration limit, not a phase | — | — | not a polyhedral problem; skipped |

Ranking rule, stated before reading all of them: geometry sufficient to build the scene, then timing and launch,
then a published phase with an uncertainty, then access.

## 2. What was built, and what had to be added (nothing)

- **Scene.** `make_scenes.py` writes `scenes/rosi-<C|F>-<kind>.ron`, one tower (the lower cloud at the first pulse)
  and 24 bodies of 21.5 kg. Two representations of every cylinder: `Cylinder` read `Exact`, and an $N$-gonal prism
  as `Triangles` read `Exact` (a `Polyhedron` takes at most 100 vertices; a scene file at most 1 MiB, so the
  $N = 128$ and $256$ scene files are generated, not stored). An equal-area prism has circumradius
  $R\sqrt{2\pi/(N\sin(2\pi/N))}$ and the cylinder's mass and height.
- **Interferometer.** Rb-87, $T$ = 0.160 s, separation 0.328 m, launch velocity of the unkicked arm at the first
  pulse $u_0 = g(T + t_a)$ with $t_a = 6$ ms and $g = 9.80$, floor off, `LowerMinusUpper`. The lower cloud's height at
  the first pulse is $-\tfrac12 g (T + t_a)^2 = -135.0$ mm below its apogee (z = 0). The two clouds are launched at
  different times but are interrogated by the same pulses at the same phase of their flight, so they have the same
  arms, 0.328 m apart: the engine's `ifo_separation` model.
- **The wavelength.** The scene format has no wavelength field; the engine's is 698 nm. The experiment's $k_{\rm eff}
  = 2\cdot2\pi/780.241$ nm. With `kicks: 2` and an atom mass $m' = m_{\rm Rb}\cdot780.241/698$ the arms are the
  experiment's (the kick velocity $n\hbar k/m'$ is equal) and the engine's phase $(m'/\hbar)\int\Delta V\,dt$ is
  $m'/m_{\rm Rb}$ times the experiment's; `run_engine.py` divides it out. The script
  (`paper-flight-phase/flight.py`) takes the wavelength as a parameter and needs no trick; the two agree (E1).
  A wavelength field in the scene's instrument would remove the trick (an idea, not done here: it touches the
  scene schema, which other sessions are editing).
- **Inputs not in the paper [assumed]:** $g = 9.80$ m s⁻² (sensitivity +140 ppm per −0.01); $\lambda$ = 780.241 nm
  and the Rb-87 mass 86.909 180 520(15) u from Steck, *Rubidium 87 D Line Data*, rev. 2.3.4 (read 8 Dec 2026);
  clouds' rms sizes 3 mm vertical and horizontal, 3 mm/s vertical and 6 mm/s horizontal velocity (the Methods:
  "spatial deviation ~3 mm", velocity selection "~3 mm/s vertical, ~6 mm/s horizontal"; whether those are the
  sizes at the interferometer is not stated); the cylinders' density 18 273 kg m⁻³ ($= 21.5$ kg / the paper's
  volume).
- **The cloud average.** Three-point Gauss–Hermite along each of the six coordinates in turn (second-order exact),
  `rosi_model.cloud_mean`. It moves $\Phi_{C-F}$ by +91 ppm (point atoms −0.530676, cloud −0.530725 rad).

## 3. Results against the criteria

| | criterion (written before measuring) | measured | verdict |
|---|---|---|---|
| E1 | engine = script ≤ 1e-9 rad; controls ≥ 100× | 9.4e-14 rad; π pulse 1 ms: 2.6e-4 rad; every cylinder 1 mm out: 8.9e-3 rad; a finer disc rule moves the script 1.4e-15 | met |
| E2 | prism error ×4 ± 25 % per doubling; ≤ 63 µrad at N=64; ≤ 1 µrad at N=256; control: mass ×1.001 misses | ×17.0, 16.2, 16.1, 16.0, 16.0; 1.9e-8; 7.4e-11; control 5.3e-4 rad | bounds met, **slope not met** (it is $N^{-4}$) |
| E3 | cylinders-only, cloud-averaged $|\Phi_{C-F}|$ within 2e-3 of 0.531507 | 0.530725 (ratio 0.99853) | met |
| E4 | each Table-1 sensitivity within ×1.5 under one reading | see §5: 2 of 6 | **not met** for four |
| E5 | $-\rho_{\rm air}/\rho_W$ within 60 ± 6 ppm for $\rho_{\rm air}$ 1.1–1.2 | −60.2 to −65.7 ppm | met |
| E6 | report the timing | see below | reported |

**E6, the timing [measured].** $\Phi_{C-F}$ with the π pulse $t$ after the apogees: −6 ms −0.530725, −5 ms
−0.530949, 0 −0.531510, +5 ms −0.531136, +6 ms −0.530950 rad. The slope near −6 ms is +4.2×10⁻⁴ per ms of the
signal. Lamporesi's convention (+5 ms) gives a $|\Phi_{C-F}|$ larger than Rosi's (−6 ms) by $7.8\times10^{-4}$ (relative).

**What the miss in E3 implies, derived and not to be taken as a measurement.** If everything else in the text
were exact, a model low by $1.47\times10^{-3}$ would need $G = 6.6817\times10^{-11}$ against the paper's 6.67191
($+1.5\times10^{-3}$). At CODATA 2018's $G = 6.67430\times10^{-11}$ \[Tiesinga et al. 2021\] the cylinders give 0.530915 rad;
divided by the paper's 97.0 % that is 0.547335 rad against the measured 0.547870(63), $-9.8\times10^{-4}$.
Neither is a statement about $G$: the mass alone is uncertain by $\pm1\times10^{-3}$.

## 4. Why the absolute agreement carries less weight than it appears

The model's sensitivity to what the text leaves open is the same size as the agreement: $-1.2\times10^{-3}$ per mm
of the cylinders' height (+1.0e-3 per mm for the atoms', not equal and opposite: the response is nonlinear, stationary at +4.9 mm), $1.9\times10^{-3}$ per kg of the cylinders'
total mass of 516 kg ($1\times10^{-3}$ per half-kilogram, the rounding of "about 516 kg"), $4.2\times10^{-4}$ per ms of π-pulse time, $1.4\times10^{-4}$ per
0.01 m s⁻² of $g$, and $-3.0\times10^{-3}$ if the vertical cloud size is 6 mm instead of 3. So the result says: **no
inconsistency in the geometry, to a part in a thousand**, not that the model reproduces the experiment to the
experiment's precision.

## 5. The paper's own sensitivities (Table 1), and the one that points at the reference

First derivatives of the cloud-averaged $\Phi_{C-F}$ computed by `reproduce.py`; the "paper" column is the effect on
$G$ in ppm of the quoted uncertainty (the same as on the phase). [measured]

| uncertainty | model, ppm | paper, ppm | ratio | within ×1.5? |
|---|---|---|---|---|
| clouds' vertical size 0.1 mm | 67.7 | 56 | 1.21 | yes |
| cylinders' radial position 10 µm, each independent (root sum of squares over x, y of all 24) | 28.6 | 38 | 0.75 | yes |
| cylinders' radial position 10 µm, all together | 168.6 | 38 | 4.44 | no |
| clouds' horizontal position 1 mm | 55.6 | 37 | 1.504 | no, by 0.3 % |
| apogee time 30 µs | 13.8 | 6 | 2.29 | no |
| clouds' horizontal size 0.5 mm | 362.4 | 24 | 15.1 | no |
| clouds' vertical position 0.1 mm | 107.7 | 5 | 21.5 | no |

**The vertical position.** The model's $\Phi_{C-F}$ against a lift of both clouds from the stated reference, with the
sensitivity to 0.1 mm (`reference_scan.py`, a post-hoc diagnostic): 0 mm: 108 ppm; 2 mm: 63; 4 mm: 18; **5 mm: −4
(stationary at +4.9 mm)**; 6 mm: −26; 10 mm: −115. The paper says the masses put the atoms where the signal is
insensitive to their height (Methods, "to compensate the Earth's gravity gradient"), with 5 ppm per 0.1 mm. In the
model that happens 4.9 mm above where the text's offsets put the clouds. The same lift changes the apogee-time
sensitivity from 14 to 13 ppm and leaves the horizontal and vertical size ones untouched (68, 362), so one
shift reconciles one of the five, not all; this is a hint that "the apogee of the lower cloud" is defined a few
millimetres differently from ours, **not** a fit. The lift also changes the absolute phase: at the stationary point the ratio to the target is 1.0012 (it was 0.99853),
so the agreement of §3 is not improved by it.

**The horizontal size, a derived inconsistency to settle with the paper's authors, not to assert.** The potential is
harmonic, so $g_z$ is harmonic and, on the axis of an axisymmetric arrangement, $\partial_x^2 g_z + \partial_y^2 g_z =
-\partial_z^2 g_z$. A Gaussian cloud of equal vertical and horizontal sizes then has no net size correction at second
order, and the horizontal effect per unit size is the vertical effect times $\sigma_h/\sigma_z$. The model obeys it
(vertical 67.7 ppm per 0.1 mm = 677 ppm per mm; horizontal 362.4 per 0.5 mm = 725 per mm, the ratio 1.07 where the law
gives 1 for equal sizes, the rest being the horizontal velocity spread); the paper's $24/0.5 = 48$ ppm per mm against $56/0.1 = 560$ ppm per mm would need
$\sigma_h/\sigma_z \approx 0.09$. Either their "horizontal size" is not a Gaussian rms of the same cloud, or
their vertical-size entry includes something else (the detection weighting is the obvious candidate; the paper
says the detection region and the photodiode bandwidth are modelled). [derived]

## 6. Asenbaum et al. 2017: indicative only

Not a reproduction: the bricks' size and position are not in the text. `asenbaum.py` assumes standard 2×4×8 inch
lead bricks (5.08 × 10.16 × 20.32 cm, 11.34 g cm⁻³, 84.7 kg for seven, against the paper's 84 kg), side by side
(35.6 cm wide), near face 25 cm from the axis, top 3 cm below the lower arm of the upper interferometer at the apex
(read off the schematic). The interferometer is $n=20$, $T=0.6$ s, $L=0.32$ m, symmetric launch; its arm separation
at $T$ is $n\hbar kT/m = 7.1$ cm (the figure's label: 7.2 cm [paper], consistent [derived]). Result: $-0.63$ rad at the
schematic's position against the measured $+1.0$ rad (3.6 − 2.6, Fig. 3b), between −0.86 and −0.92 rad for walls
placed 20 to 6 cm lower, and crossing zero 16 cm higher. [measured, assumed geometry] The order of magnitude is
right; the sign is the engine's convention; nothing more is claimed. The experiment's point (the recoil
phase, $\Delta\phi_R = -\tfrac12 nk\Delta z\,T_{zz}T^2$ for a uniform gradient; the midpoint theorem) is a property of the
arms and not of the source, and the first-order flight integral already carries it, since its arms separate by
$n\hbar kT/m$.

## 7. For the owner: papers to ask for

(Also in `plan/PROGRESS.md` under "For the owner".) None of these was opened; I did not guess their content.

1. Lamporesi et al., *Source mass and positioning system for an accurate measurement of G*, Rev. Sci. Instrum. 78,
   075109 (2007), doi:10.1063/1.2751090: the cylinders' individual masses, the supports (2.8 % of the signal), how
   "the apogee of the lower cloud" is referred to the platforms. Would let the reproduction be closed.
2. The supplemental material of Asenbaum et al., PRL 118, 183602 (2017) (the arXiv file ends with the main text),
   and any thesis with the brick positions.
3. Fixler et al., *Atom interferometer measurement of the Newtonian constant of gravity*, Science 315, 74 (2007),
   doi:10.1126/science.1135459 (not on arXiv): the first source-mass measurement.
4. Overstreet et al., *Observation of a gravitational Aharonov–Bohm effect*, Science 375, 226 (2022): no arXiv
   number was found; a source mass and a phase to compare.
5. Rosi's PhD thesis or the Florence group's G-measurement thesis (Univ. Firenze), if they print the platform
   geometry and the apogee reference.

## 8. Citations checked

Metadata (title, volume, pages, year, DOI) of the entries in `sections/experiments.bib` was checked against Crossref
on 8 Dec 2026: Rosi 2014 (10.1038/nature13433), Lamporesi 2008 (10.1103/PhysRevLett.100.050801), Lamporesi 2007
(10.1063/1.2751090; the paper itself not opened; Crossref's spelling of one author is "Duhlach", Rosi's acknowledgements
write "Dulach"), Sorrentino 2014 (10.1103/PhysRevA.89.023607), Asenbaum 2017 (10.1103/PhysRevLett.118.183602),
Fixler 2007 (10.1126/science.1135459, not opened), Tiesinga et al. 2021 (10.1103/RevModPhys.93.025010), Storey
and Cohen-Tannoudji 1994 (10.1051/jp2:1994103). The Sorrentino 2010 NJP paper (10.1088/1367-2630/12/9/095009) was
checked and read but is not cited in the section. Steck's values were read in the PDF of revision 2.3.4. The text of
each of Rosi, Lamporesi 2008, Sorrentino 2014, Sorrentino 2010 and Asenbaum was read from its arXiv PDF; what is
quoted above is what those files say. Content I remember but did not verify is not used.
Already in `refs.bib`: `hogan2008`, `cheinet2008`, `carlton2023`.

## 9. Not done, and ideas

- The supports and moving parts (3 % of the paper's signal) are not in the model; with the 97.0 % the total is
  not a prediction.
- A wavelength field in the scene's instrument (removes the mass trick; touches the scene schema).
- Repeating E3 and E4 once the Lamporesi 2007 paper is available: the apogee reference and the masses.
- Using the stationary point as a design check in Cavendish (an editor tool that shows, for a source and an
  instrument, the clouds' height at which the signal is flat): the experiment is built around exactly that.
- No GPU tier or picture is involved; the engine runs here were `cav run` (release build, CPU).

## Reproduce

```
cargo build --release -p cav
cd docs/research/paper-experiments
python3 make_scenes.py && python3 run_engine.py     # engine.json   (0.2–1.3 s per scene, recorded in engine.json)
python3 crosscheck.py                               # E1, E2        -> crosscheck.json
python3 reproduce.py                                # E3-E6         -> reproduce.json (about 2 min)
python3 reference_scan.py                           # §5            -> reference_scan.json (about 4 min)
python3 asenbaum.py                                 # §6
python3 fig_rosi.py && python3 tables_rosi.py       # the section's figure and table
```

Python 3 with numpy and matplotlib; `paper-flight-phase/flight.py` is imported for the arms and the flight
integral (validated against `cav run` to 2e-15 rad by that note's C1). Engine revision of `engine.json`:
`a70b46d` (main at the time of the run).
