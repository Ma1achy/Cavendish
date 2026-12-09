# More independent implementations against 40 digits

For the polyhedral-gravity paper (`docs/papers/polyhedral-gravity/`, draft 6), at the owner's 8 Dec 2026
decision to extend it. The question: draft 6 compares the kernel with two codes (ESA's, Harmonica)
against 40-digit values; which other open polyhedral-gravity codes give the same comparison, what do
they show, and can the benchmark be handed to others? Scripts, data and the criteria (written before
measuring) are in [`paper-codes/`](paper-codes/); the proposed paper text is
[`docs/papers/polyhedral-gravity/sections/codes.tex`](../papers/polyhedral-gravity/sections/codes.tex)
with its figures, tables and [`codes.bib`](../papers/polyhedral-gravity/sections/codes.bib). Nothing was
submitted, uploaded or sent to anyone; `paper.tex`, `refs.bib` and the README's table are untouched.
Every number is tagged **[measured]** (a run in `paper-codes/`) or **[derived]** (by formula or by
reading source); a number with neither is a quotation, with its source.

**Short answer.**
- **Seven further sources of numbers, five of them new codes.** Added to ESA 3.4.1 and Harmonica 0.7.0:
  GraPly (Ren et al.), geoana 0.9.0's prism, Fatiando a Terra 0.5's `prism` and `polyprism`, and the
  Werner & Scheeres form in numpy; plus a point-mass and a mascon control. Every code is open-licensed
  (GPL-3.0, BSD-3-Clause or MIT). Tesseroids and a code with no licence were not run.
- **Every published code is in the cubic class; the form with both stability changes is not.** Fitted
  slope of log error against log R from 10 to 1000 m: ESA 2.9–3.0, GraPly 3.0–3.1, the three prism
  codes 3.0–3.1, Werner & Scheeres as published 2.9–3.1 [measured]; Cavendish 1.9–2.0 [measured]. At 100
  body sizes on the aligned cube: Cavendish 6.4×10⁻¹², the others 1.9×10⁻⁹ to 6.4×10⁻⁹ [measured].
- **A 2×2 ablation in numpy explains it.** The edge logarithm as 2 artanh(ℓ/(a+b)) instead of the log
  of a ratio gives a factor 15 at 100 sizes; the numerator h_f·2A_f instead of the triple product gives
  *nothing* until the logarithm is fixed; both give a factor 65 and the quadratic slope [measured]. The
  mechanism is a rounding of ε·R in each term against a sum of s³/R² [derived].
- **Near an edge, Harmonica and Cavendish are exact; ESA, GraPly, geoana and Fatiando lose digits** at
  10⁻⁶ to 10⁻¹⁰ m, ESA 2.2×10⁻⁷ at 10⁻⁸ m [measured].
- **Controls behave as predicted, with one warning.** A point mass and a 32³ mascon miss 10⁻¹² near the
  body. Beyond a few tens of sizes a positive-sum mascon of an aligned cube is at rounding and beats every
  closed form; a point mass of a symmetric body is exact at 100 m, so symmetric bodies do not test a
  kernel [measured].
- **Benchmark suite** (`paper-codes/suite/`): seven bodies, 30–36 points each, 40-digit values, a
  standard-library checker with a control arm. Not published anywhere.
- **Criteria**: C2 fails for GraPly (1.3×10⁻¹² against 10⁻¹²) and Fatiando's polygonal prism; C0 fails for
  that prism by the stated bar; C5 partly; C6 fails for every code but Cavendish and Harmonica. Details in §7.

## 1. The codes

| code | version / commit | licence | what it sums | bodies it can run | how it was run |
|---|---|---|---|---|---|
| Cavendish `Faceted` | this repository, `cav_core::polyhedral` | the repository states none (no `LICENSE` at the root, checked 8 Dec 2026): the owner's call | W&S with 2 artanh edges and h_f·2A_f, near-edge rule | all | `kernel_bench` (paper-benchmarks), Linux release build |
| ESA polyhedral-gravity-model | 3.4.1 (PyPI) | GPL-3.0 | Tsoulis (2012) line integrals; Schuhmacher et al. 2024 | all (closed, outward) | Python bindings, as a tool, `UNITLESS` |
| GraPly | git `dec17c5` (2 Jun 2024), built with g++ | GPL-3.0 (its `LICENSE`) | surface integral of 1/R over each face, by line integrals (Ren et al. 2017) | convex only (its README) | built from source, run as a tool through files |
| Harmonica / choclo | 0.7.0 / 0.5.0 | BSD-3-Clause | Nagy corner sums with a safe log and atan | axis-aligned boxes | `prism_gravity`, as in the paper's `common.py` |
| geoana | 0.9.0 (PyPI) | MIT (PyPI metadata) | Nagy's corner antiderivative (`prism_f`, `prism_fz`) | axis-aligned boxes | `gravity.Prism`, G divided out |
| Fatiando a Terra | 0.5 (git `ac692aa`, tag v0.5) | BSD (its `setup.py`: "BSD License") | `prism`: Nagy (corner terms as above, source read); `polyprism`: Plouff 1976 polygon | boxes (`prism`); a square polygon (`polyprism`, g_z only) | built from source (below) |
| W&S in numpy | `paper-codes/lib.py::ws` | as the repository | eq. (result) with two switches | all | numpy, f64 |
| point mass, mascon | `lib.py::point_mass`, `mascon` | as the repository | Σ m r/r³ | all | numpy (mascon checked against Harmonica's `point_gravity` to 1.2×10⁻¹⁵) |

**Not run, and why.**
- **The "polyhedral-gravity-model package (Schuhmacher et al.)"** is ESA's code, already in draft 6.
- **skulumani/polyhedron_gravity** (a C++ Werner & Scheeres, git `536ed0b`, 2019) has no licence file at
  its top level (listed 8 Dec 2026), so by C8 it was cloned and read but not run.
- **Tesseroids** (Uieda et al. 2016, and Harmonica's `tesseroid_gravity`) model a cell bounded by meridians,
  parallels and two spheres. A 1 m cell at the Earth's radius is not a polyhedron, so there is no 40-digit
  polyhedral reference for it; and its coordinates are latitude, longitude and radius, where the f64 spacing
  at 6.371×10⁶ m is 2⁻³⁰ = 9.3×10⁻¹⁰ m, about 10⁻⁹ of a 1 m body [derived]. It was not run.
- **Pohanka (1988), the GravMag programs (Götze & Lahmeyer 1988) and Okabe's forms.** No open
  implementation turned up in a web search and none is in the repository's literature notes (Pohanka is
  not mentioned there; Okabe 1979 was read in part, `paper-benchmarks/literature-notes.md`). Reimplementing
  them from memory would have made a result about my memory, not about their codes; the numpy W&S with
  switches covers the same algebraic family, and ESA (Tsoulis 2012) is the line-integral member.
- **SimPEG** proper discretises on a mesh; its analytic prism is the part geoana 0.9.0 provides, which was
  run. SimPEG itself was not installed.

**Building Fatiando 0.5** took four tries (recorded in `paper-codes/README.md`): its packaged C does not
compile on Python ≥ 3.11 and its sdist has no Cython sources; the git tag does. It needs NumPy < 1.24's
aliases (`numpy.float`), restored by `fatiando_run.py`; nothing else was patched. The three setup steps
(drop the seismic extensions, fix the version string, `--cython`) change no gravity code.

## 2. Method

Convention for every code (paper §3): density 1, no G, U = ∫dV/r, g = ∇U, x east, y north, z up. Each
wrapper (`lib.py`) converts: GraPly (km, kg/m³, mGal) by I_m = 1000·out/(G·10⁸·ρ) with its own G
(6.673×10⁻¹¹, `parameter.h`); Harmonica and Fatiando (mGal, z down) by dividing out G and flipping;
geoana by dividing by `scipy.constants.G`. GraPly's input is the f64 vertex divided by 1000, which rounds
each coordinate by up to 1.1×10⁻¹⁶ relative; that is below the errors measured (smallest 1.6×10⁻¹⁵) but not
nothing, and is the only place a code is fed a perturbed copy of the f64 vertices [derived].

Bodies: the oracle crate's seven (`oracle/fixtures/paper/polyhedral/`: the paper's six ESA bodies and the
aligned plate), bit for bit. Points per body (`make_suite.py`):
- 24 far (the oracle's: 3 directions × 1, 1.5, 3, 10, 30, 100, 300, 1000 m);
- 5 at 10⁻², 10⁻⁴, 10⁻⁶, 10⁻⁸, 10⁻¹⁰ m from the sharpest edge's midpoint on the outward bisector;
- 1 at 10⁻⁹ m above the centre of the largest triangle;
- 6 on and beside the surface for the two aligned boxes (Nagy's corner sum at 40 digits is the reference).

Error: |g − g_ref|/|g_ref| (vector norm) in mpmath, worst of three directions per distance. The 40-digit
values are the paper's `mp_reference.field`; the far ones equal the oracle's double-double to 5.3×10⁻³³
and the edge and face ones agree between 40 and 60 digits to 2.7×10⁻³² [measured] (criterion C1).

## 3. Results

### 3.1 Far from the body

Relative error of g, worst of three directions (`paper-codes/errors.json`; the paper Table is
`sections/codes-far.tex`). Selected rows, [measured]:

| body | R (m) | Cavendish | W&S as published | ESA | GraPly | Harmonica | geoana | Fatiando prism | mascon 32³ |
|---|---|---|---|---|---|---|---|---|---|
| aligned cube | 1.5 | 1.7e-15 | 3.3e-15 | 2.9e-14 | 2.2e-14 | 3.5e-15 | 2.8e-14 | 2.7e-14 | 3.9e-9 |
| | 10 | 6.7e-14 | 2.4e-13 | 2.6e-12 | 2.4e-12 | 2.3e-12 | 2.8e-12 | 2.8e-12 | 2.0e-12 |
| | 100 | 6.4e-12 | 4.8e-10 | 2.3e-9 | 1.9e-9 | 6.4e-9 | 6.1e-9 | 6.2e-9 | 1.3e-15 |
| | 1000 | 7.2e-10 | 2.3e-7 | 1.2e-6 | 3.6e-6 | 5.4e-6 | 5.4e-6 | 5.4e-6 | 9.1e-16 |
| aligned plate | 1.5 | 8.5e-15 | 1.8e-14 | 2.0e-13 | 3.8e-13 | 5.9e-14 | 1.6e-13 | 1.7e-13 | 2.7e-5 |
| | 100 | 2.8e-11 | 4.7e-9 | 4.3e-8 | 2.1e-8 | 4.5e-8 | 3.9e-8 | 3.1e-8 | 6.7e-9 |
| | 1000 | 6.3e-9 | 3.3e-6 | 2.4e-5 | 2.8e-5 | 4.7e-5 | 5.9e-5 | 5.0e-5 | 6.7e-11 |
| icosphere (1280) | 1.5 | 3.5e-15 | 5.4e-15 | 8.3e-14 | 2.0e-13 | — | — | — | 2.2e-4 |
| | 100 | 1.1e-11 | 6.0e-10 | 2.5e-8 | 4.1e-8 | — | — | — | 5.0e-8 |
| | 1000 | 5.3e-10 | 8.7e-7 | 3.2e-5 | 2.6e-5 | — | — | — | 5.0e-10 |
| stellated (60) | 100 | 1.0e-11 | 6.1e-10 | 5.4e-9 | — | — | — | — | 8.7e-13 |

Checks against the paper's own measurements:
- ESA's and Harmonica's columns reproduce Table A of `paper-benchmarks.md` at the digits tabulated there
  (ESA cube 2.9e-14, 2.3e-9, 1.2e-6; Harmonica 3.5e-15, 6.4e-9, 5.4e-6) [measured].
- Cavendish's column does not reproduce it digit for digit: this is a Linux run, the paper's a Windows
  run (cube 100 m: 6.4e-12 here, 9.9e-12 there; 1000 m: 7.2e-10 against 4.9e-10). The error is one
  realisation of rounding and depends on the platform's log and atan2; the factor is at most 1.6 in the
  rows compared. It is the same class and is not a disagreement [measured; cause derived, not tested].

Fitted slopes, R = 10 … 1000 m (`sections/codes-slopes.tex`) [measured]:

| code | aligned cube | aligned plate | icosphere | stellated |
|---|---|---|---|---|
| Cavendish | 2.0 | 2.0 | 2.0 | 1.9 |
| W&S as published | 3.0 | 2.9 | 3.0 | 3.1 |
| W&S, artanh edge, triple product | 2.6 | 2.7 | 2.9 | 2.8 |
| W&S, log ratio, h_f·2A_f | 3.0 | 2.9 | 3.0 | 3.1 |
| W&S, artanh edge, h_f·2A_f (numpy) | 2.0 | 1.9 | 1.9 | 1.9 |
| ESA | 2.9 | 2.9 | 3.0 | 2.9 |
| GraPly | 3.1 | 3.1 | 3.0 | — |
| Harmonica / geoana / Fatiando prism | 3.1 / 3.1 / 3.1 | 3.1 / 3.1 / 3.0 | — | — |

### 3.2 Which terms cancel, per code

The field is O(s³/R²) (volume × 1/R²). Let γ = s/R. What each code sums, and the error that gives:

- **Nagy corner forms (Harmonica, geoana, Fatiando `prism`).** The g_z antiderivative is
  −(x ln(y+r) + y ln(x+r) − z atan(xy/zr)) at each of eight corners with alternating signs (source read:
  Fatiando `_prism.pyx` lines 37–50, geoana `potential_field_prism.py`). Each term is O(R) up to a
  logarithm; the sum cancels from R to s³/R² and the roundings of the eight terms are independent, so the
  relative error is ε·R/(s³/R²) = ε(R/s)³ [derived]. Measured slope 3.0–3.1. Harmonica's safe logarithm
  (Fukushima 2020's conjugate form) does not change this; it removes the near-edge trouble.
- **Line-integral and surface-integral forms (ESA, GraPly).** Each edge term is a distance of size R
  (the in-plane distance from the point to the edge, GraPly's `mj_value`; Tsoulis's equivalent) times
  `log((s₁+R₁)/(s₀+R₀))`, the logarithm of a ratio close to 1 (GraPly source read: `Integral.cpp`
  `Line_Bj1`, `Line_R1`). The ratio is rounded to ε, so the logarithm is correct to ε absolute, not to
  ε·s/R relative; the product has error ε·R [derived] against a sum of s³/R². Same ε(R/s)³; measured slope
  2.9–3.1. This is the mechanism of Holstein & Ketteridge (1996), now seen in two more codes.
- **Werner & Scheeres as published (numpy).** L_e = ln((a+b+ℓ)/(a+b−ℓ)) is the same logarithm of a ratio;
  the solid angle's triple product r₁·(r₂×r₃) of three vectors of length R has absolute error ε·R³, a
  vertex-class term of its own [derived]. In the face term it enters multiplied by h_f ~ R, via
  ω = 2 atan2(N, den) with den ~ R³ [derived].
- **Fatiando `polyprism` (Plouff).** Same family, with arctangents of polygon edges; where it is defined
  its error is 10⁻⁹ at 1 m and grows by about ×10 per decade, a different pattern from the prisms (§3.5).
- **Cavendish.** L_e = 2 artanh(ℓ/(a+b)) with ℓ formed from the edge's own vertices is correct to ε
  relative, so the term is ε·(s) against s³/R²: ε(R/s)²; the numerator h_f·2A_f keeps the face term at the
  same size [derived]. Measured slope 1.9–2.0.

**The ablation** (numpy, f64, `lib.ws`, the two switches only): error of g at R = 100 and 1000 m
[measured]:

| edge logarithm | numerator | aligned cube 100 m | 1000 m | icosphere 100 m | 1000 m |
|---|---|---|---|---|---|
| ratio | triple product (W&S) | 4.8e-10 | 2.3e-7 | 6.0e-10 | 8.7e-7 |
| artanh | triple product | 3.1e-11 | 6.5e-9 | 1.6e-10 | 1.2e-7 |
| ratio | h_f·2A_f | 4.8e-10 | 2.3e-7 | 4.4e-10 | 8.4e-7 |
| artanh | h_f·2A_f | 7.4e-12 | 6.2e-10 | 7.8e-12 | 7.3e-10 |
| Cavendish (Rust) | | 6.4e-12 | 7.2e-10 | 1.1e-11 | 5.3e-10 |

- The numerator alone changes nothing (4.8e-10 against 4.8e-10): the logarithm's ε·R is the larger
  error, so improving the smaller one is invisible [measured; reason derived].
- The logarithm alone gives 15× on the cube at 100 sizes and 35× at 1000; both give 65× and 370×.
- The artanh + triple-product variant has fitted slopes 2.6–2.9, between the classes, as expected when
  two terms of different order add [derived].
- Cavendish's Rust kernel and the numpy variant with both changes have errors that differ by ≤ 1.2×10⁻¹⁴
  at R ≤ 1.5 m and share the class [measured].

The ablation uses no near-edge rule (the numpy form has none); that is why §3.3 shows NaN for it.

### 3.3 Near an edge and on the surface

Aligned cube, error of g (`sections/codes-near.tex`) [measured]:

| point | Cavendish | W&S numpy | ESA | GraPly | Harmonica | geoana | Fatiando prism |
|---|---|---|---|---|---|---|---|
| 10⁻² m from an edge | 1.4e-16 | 1.0e-15 | 1.6e-15 | 7.1e-16 | 2.9e-16 | 1.1e-15 | 1.2e-15 |
| 10⁻⁶ m | 1.9e-16 | 4.7e-14 | 4.7e-14 | 1.1e-11 | 1.9e-16 | 4.7e-14 | 4.7e-14 |
| 10⁻⁸ m | 2.1e-16 | 1.6e-9 | 2.2e-7 | 8.1e-10 | 3.7e-16 | 1.6e-9 | 1.6e-9 |
| 10⁻¹⁰ m | 1.9e-16 | NaN | 2.7e-9 | 2.5e-9 | 1.6e-16 | 2.6e-9 | 2.6e-9 |
| 10⁻⁹ m above a face | 1.9e-16 | 1.4e-16 | 4.4e-16 | 2.3e-15 | 1.1e-16 | 3.3e-16 | 1.4e-16 |
| on an edge | 2.4e-16 | NaN | 6.0e-16 | 8.7e-16 | 2.5e-16 | 6.9e-16 | 5.6e-16 |
| at a vertex | 1.6e-16 | NaN | 1.4e-16 | 8.7e-16 | 2.6e-16 | 1.0e-15 | 1.0e-15 |
| edge's line, outside | 7.1e-16 | 2.0e-15 | 3.0e-15 | 5.3e-15 | 1.6e-15 | 2.8e-15 | 2.4e-15 |

- The loss near an edge is the cancellation a+b−ℓ the paper's eq. (hk) removes; ESA lost 3×10⁻⁸ at
  10⁻⁹ m in the earlier benchmark, 2.2×10⁻⁷ at 10⁻⁸ m here (a different point and body) [measured].
- Harmonica is exact because of Fukushima's safe form; geoana and Fatiando (the same corner sum
  without it) are at 1.6×10⁻⁹ at 10⁻⁸ m [measured].
- All the closed-form codes except the numpy form are within 10⁻¹⁴ of Nagy's 40-digit sum on the surface
  points [measured]. The numpy form gives NaN on edges, vertices and the triangulation's diagonal (face
  centre), as `paper-benchmarks.md` Table B found.
- **GraPly at exactly 10⁻⁹ m above a face** returned a value wrong by 0.58 on the turned cube and by 10 on
  the turned plate, but 2×10⁻¹⁵ and 3×10⁻¹⁵ on the aligned bodies, and 5×10⁻¹⁵ and 3×10⁻¹⁴ on the
  icosahedron and icosphere (`errors.json`). A scan of heights 10⁻⁷ … 10⁻¹¹ m above the largest triangle
  (`graply_near_face.py`, output `graply_near_face.txt`) found: accurate to 10⁻¹⁵ down
  to 3×10⁻⁹ m, the isolated failure at 10⁻⁹ m (turned bodies only), then an error growing in proportion to
  the height from 3×10⁻¹⁰ m down (0.4·h on the turned and the aligned cube, 2.7·h on the turned plate, h in metres) [measured]. Cause not found;
  GraPly's source has absolute tolerances (`TOLERANCE = 1e-12` in `parameter.h`, tested against `s0 + R0`
  and `mj_value`), which are consistent with it but were not shown to be the cause.

| height above the largest triangle (m) | cube (turned) | plate (turned) | aligned cube |
|---|---|---|---|
| 10⁻⁷ | 1.5e-15 | 6.2e-15 | 1.1e-15 |
| 3×10⁻⁹ | 6.8e-16 | 1.5e-15 | 8.0e-16 |
| 10⁻⁹ | **0.58** | **10** | 2.3e-15 |
| 3×10⁻¹⁰ | 1.2e-10 | 8.1e-10 | 1.2e-10 |
| 10⁻¹⁰ | 4.0e-11 | 2.7e-10 | 4.0e-11 |
| 10⁻¹¹ | 4.0e-12 | 2.7e-11 | 4.0e-12 |

(ESA on the same points: ≤ 9×10⁻¹⁵.) The scan is `graply_near_face.py`, rerun after the first
scratch version and giving the same numbers. It covers three bodies at one point each and does not say
what GraPly does elsewhere; a finer scan over heights, orientations and bodies should come before anyone
cites it as a defect.

### 3.4 Controls

[measured] (`errors.json`, aligned cube unless stated):
- **Point mass at the centroid:** 4×10⁻³ at 1.5 m, 3×10⁻⁴ at 3 m, 2×10⁻⁶ at 10 m, 2×10⁻¹⁰ at 100 m, 3×10⁻¹² at
  300 m, 2×10⁻¹⁴ at 1000 m: a (s/R)⁴-class decay (no quadrupole or octupole for a cube) that misses 10⁻¹² out
  to 300 sizes. Aligned plate: 9×10⁻² at 1.5 m, 2×10⁻⁵ at 100 m.
- **Mascon**, 4, 8, 16, 32 cells per longest side, cell masses scaled to the exact volume: the aligned cube
  falls 2×10⁻⁵, 1×10⁻⁶, 6×10⁻⁸, 4×10⁻⁹ at 1.5 m (a factor of about 16 per doubling, order ≈ 4) and never reaches
  10⁻¹² there at n ≤ 32. At 100 m it is at 10⁻¹⁵ (rounding), at 1000 m 9×10⁻¹⁶. Bodies whose surface is not
  on the lattice: 4×10⁻⁵ to 6×10⁻³ at 1.5 m and 9×10⁻¹³ to 10⁻⁶ at 100 m.
- **Without the mass scaling** the mascon's error is the volume of the boundary voxels at every distance: 2×10⁻³
  to 5×10⁻² for the non-aligned bodies at 32 cells (`mascon_32`, worst over distances).
- **Symmetric bodies hide the point-mass error.** At 100 m the point mass is wrong by 2×10⁻¹⁶ for the icosphere
  and 2×10⁻¹⁵ for the regular icosahedron, 7×10⁻¹⁵ for the stellated body: their low multipoles vanish. A far-field
  benchmark on such a body tests nothing about a kernel that tends to a point mass.
- The mascon sum agrees with Harmonica's `point_gravity` on the same lattice and masses to 1.2×10⁻¹⁵, and its
  control arm (the lattice shifted by 10⁻³ of a cell) is seen at 1.9×10⁻⁴ (`check_mascon.py`) [measured].

### 3.5 Fatiando's polygonal prism

`polyprism.gz` is right only above the prism's top face: at the 0.8 m cube, the same function with the same wrapper
is exact (2.6×10⁻⁷, 1.2×10⁻⁶ mGal, matching `prism`) at two points above the top, and wrong by factors −148, −61 and −23
at points inside the slab and below the bottom (`fatiando_polyprism_domain.txt`) [measured]. Its docstrings
state no such restriction (searched for "above", "below" and "inside"). Where it is defined it is at 9×10⁻¹⁰
(R = 1 m, aligned plate) to 1.1×10⁻⁸ (R = 3 m): a floor of the order of its `dummy = 1e-10` constant "to avoid
singularities" (`_polyprism.pyx`), consistent with it but untested. It has no g_x or g_y; the suite
format accepts a code that gives g_z only (`{"gz": …}`), and the comparison is of that component.

## 4. The benchmark suite

`paper-codes/suite/`: `suite.json` (bodies, points, 40-digit values), `check.py`, `example_numpy.py`, `README.md`.
- Format and conventions are in its README. `check.py` uses only the standard library, computes the errors with
  `decimal` at 60 digits from the values as given, and reports the worst per group.
- **Control arm** (C7): `check.py --self-test` accepts the reference rounded to f64 and rejects a copy with one digit
  changed at 10⁻⁶, one with a NaN and one with a missing component [measured]; it exits 0 only if all four behave.
- `example_numpy.py` is a complete worked user: it scores 6.2×10⁻¹⁰ on the aligned cube (artanh variant) and
  fails the edge group with infinities, which the checker reports as such.
- The suite holds **no timing** and no gradient tensor. It has only three far directions, which is why the
  symmetric-body warning above is in its README.
- Not published, uploaded or announced anywhere. The licence the data should carry is the owner's decision
  (the repository has no `LICENSE` file at its root).

## 5. Citations checked (8 Dec 2026)

| entry (`codes.bib`) | checked against | status |
|---|---|---|
| ren2017 | publisher DOI landing and ADS listing (Surv. Geophys. 38(2):479–502, 10.1007/s10712-016-9395-x) via a search whose results gave title, authors, volume, pages | confirmed |
| uieda2013 | scipy proceedings page (pp. 91–98) and the Fatiando package's citation text | confirmed; the DOI is the page's `Majora-8b375195-010` |
| harmonica070 | Zenodo record 13308312 (v0.7.0, 12 Aug 2024): title as in the project's own suggested citation; author given as the project, as in that record | confirmed; the long author list is not reproduced |
| geoana090 | PyPI (version, MIT) | **no citable DOI or author list found**; entered as software with the version run |
| graply2024 | its README (commit `dec17c5`; GPL-3.0 `LICENSE`) | software entry; the README asks for Ren et al. 2017 and a Ren, Zhong, Chen, Tang & Pan Geophysics 83(1):G1–G13 (2018) paper |
| (not entered) Ren et al. 2018, *Geophysics* 83(1) | GraPly's README only | **not confirmed**: a search found no publisher record; the volume, pages and DOI 10.1190/geo2017-0219.1 are quoted from the README and left out of `codes.bib` until checked |
| already in `refs.bib`, used | tsoulis2012, schuhmacher2024, nagy1966, nagy2000, plouff1976 (Geophysics 41(4):727–741, DOI confirmed by a USGS record), werner1997, holstein1996, fukushima2020, uieda2016 | as in the paper |

I read none of these papers in full here; the claims about what each code sums are from reading the code, not the papers.
Where the text says "Nagy's corner form", it is the form in the source, not a claim about the paper's wording.

## 6. For the editor

- `codes.tex` is a subsection that can replace §3.3 or follow it. It uses the paper's macros `\tagM` and `\tagD`,
  `eq:result`, `eq:hk`, `sec:stability`, `sec:engine`, `sec:budget`, `sec:codes`, `tab:codes`; it adds the labels
  `sec:codes2`, `tab:codes2`, `tab:slopes`, `tab:near2`, `fig:codes2`, `fig:ablation` and the files
  `sections/codes-far.pdf`, `codes-ablation.pdf`, `codes-far.tex`, `codes-near.tex`, `codes-slopes.tex`.
  Paths in it are relative to the paper folder. **It was not compiled with the paper**; see the report.
- It says the Linux numbers differ from the Windows ones in Table `tab:codes`; if the editor regenerates that
  table on one machine the sentence should go.
- Safe claims: the cubic class of every other code, the 2×2 ablation, the near-edge table. Careful: the
  GraPly 10⁻⁹ m failure (§3.3) is one scan of three bodies and is worded as an observation, not a defect; Fatiando polyprism
  results are of `polyprism` as built here from the v0.5 tag.
- The paper's own claim "2×10⁻¹⁰ to 5×10⁻⁸ rad … six digits lost" for voxel sums is untouched.

## 7. Verdict on each criterion (`paper-codes/criteria.md`, written before measuring)

| | criterion | verdict |
|---|---|---|
| C0 | each code within 10⁻⁹ at a generic point 3 m out | passes for all but Fatiando `polyprism` (1.1×10⁻⁸ at R = 3 m where defined, from an error floor not a sign or scale fault: the same wrapper with `prism` is at 10⁻¹³). **Failed as written; the criterion stands, the code is recorded as having a 10⁻⁸ floor.** |
| C1 | references equal the oracle's and are converged | passes (5.3×10⁻³³, 2.7×10⁻³²) |
| C2 | each established polyhedral code within 10⁻¹² of 40 digits at R ≤ 3 | ESA 9.7×10⁻¹³ ok; Harmonica, geoana, Fatiando prism 5.7–5.8×10⁻¹³ ok; Cavendish 1.4×10⁻¹³ ok; **GraPly fails** (1.3×10⁻¹² on the aligned plate at 3 m); **Fatiando polyprism fails** (1.1×10⁻⁸) |
| C3 | slopes ≈ 2 (ours) and ≈ 3 (vertex class) within 0.7 | passes: 1.9–2.0 against 2.9–3.1 |
| C4 | the 2×2 ablation reproduces the classes and Cavendish's Rust to 10⁻¹³ near | passes (ratio variants cubic, artanh + h_f·2A_f quadratic, mixed in between, Rust within 1.2×10⁻¹⁴) |
| C5 | point mass wrong by (s/R)² or better, never at rounding level; mascon never reaches 10⁻¹² near at n ≤ 32 | the mascon half passes (4×10⁻⁹ at n = 32); **the point-mass half fails for symmetric bodies** (2×10⁻¹⁶ icosphere, 2×10⁻¹⁵ icosahedron at 100 m): reported as a finding, not as a pass |
| C6 | finite and within 10⁻⁹ near an edge and on the surface | passes for Cavendish (≤ 7.5×10⁻¹⁵ over all bodies and groups) and Harmonica (≤ 4.9×10⁻¹⁵); **fails for ESA** (1.0×10⁻⁶ worst), **GraPly** (1.4×10⁻⁸; and the face point), **geoana, Fatiando prism** (1.4×10⁻⁸) and the numpy form (infinite) |
| C7 | checker accepts reference, rejects three corrupted copies | passes |
| C8 | every code open-licensed, version recorded | passes; one repository excluded for having no licence file |

## 8. Ideas not done (`plan/IDEAS.md` is not edited here: other sessions write it)

- Time the new codes per point per triangle (paper-benchmarks Table D has ESA, Cavendish, Harmonica only).
- A rerun script for GraPly's near-plane failure, with a finer scan of heights and orientations.
- GraPly takes polynomial density up to cubic order and could referee the polynomial-density extension.
- The gradient tensor (ESA, GraPly and Fatiando all return it): the same comparison for the second derivatives.
- Other benchmark bodies with no symmetry in the far field (Spot is cited in the paper; not in the suite
  because its mesh is a downloaded one and its licence is the mesh's, CC0).

## 9. Reproduction

`paper-codes/README.md`: build commands (Cavendish's `kernel_bench`, GraPly, Fatiando), then `make_suite.py` (2 min),
`run_codes.py` (20 s), `analyse.py` (seconds; also rewrites `sections/*`), `check_mascon.py`,
`suite/check.py --self-test`. Software on the box: Python 3.13.18 (numpy 2.5.5, scipy 1.18.1, numba 0.68.1,
mpmath, matplotlib), Python 3.11 with numpy 1.26.4 for Fatiando, g++ for GraPly, `polyhedral-gravity` 3.4.1.
