# The Earth's rotation in the read of AION-10

Research note for the polyhedral-gravity paper (draft 6), 8 Dec 2026. Question: the paper sets Earth's
rotation aside in three places (the omitted-effects paragraph, the sentence before Table 4 and the last
sentence of §6.3), with a figure of 1.0×10⁻³ rad from the arms' Coriolis deflection and the remark that
the arms' gap at 2T "depends on how the real sequence closes the arms". What does the rotation do to the
phase of Cavendish's AION-10, term by term; what does the gradiometer cancel; and does the read need it?
Scripts and data: [`paper-rotation/`](paper-rotation/) (`rotation.py` the formula, `brute.py` the
30-digit check, `checks.py` the criteria; `data/rotation.json`). Criteria written and committed before
any number: [`paper-rotation/CRITERIA.md`](paper-rotation/CRITERIA.md) (two clauses reworded before
measuring, each said so there). Every number is tagged **measured** (the scripts) or **derived**
(algebra from them). Text proposed for the paper: `docs/papers/polyhedral-gravity/sections/rotation.tex`.

## Summary

- **The rotation's effect is not 1.0×10⁻³ rad. It is 7.9×10⁻³ rad for the paper's 2.7 t cube (2 m
  east, 1 m below) if the laser is fixed to the Earth, and 1.1×10⁻³ rad if the laser's axis is held
  fixed in inertial space (rotation compensation).** *Measured.* The paper's 1.0×10⁻³ is one of three
  terms of the first-order phase (here "arms elsewhere", +1.04×10⁻³: reproduced independently). The
  largest is the *separation phase* the paper left out: the source's kick to the arms' mean momentum
  times the 0.316 mm gap the Coriolis force opens at 2T, −8.9×10⁻³ rad.
- **Compensation closes the gap** (0.316 mm → 8×10⁻⁶ mm, *measured*) and the separation term with it
  (−8.9×10⁻³ → +1×10⁻⁷). What is left is the arms' path term, −1.1×10⁻³, and it depends on where the
  tilt is zeroed (−1.5×10⁻³, −1.1×10⁻³, −0.6×10⁻³ for vertical at launch, at T, at 2T; *measured*).
- **The formula is the full phase**: for one interferometer, first order in the source agrees with the
  full semi-classical phase (arms integrated with the source in, action, laser phases, separation
  phase, 34-digit arithmetic, ±ε) to 2×10⁻¹⁴ rad, in both sequences (R4). Leave the separation term
  out and it is wrong by 9.4×10⁻³; flip the laser sign and by 190.
- **The gradiometer removes little of it.** The uniform part of the source's field cancels (R2, R3); for a
  body 2 m away the separation term of the two interferometers is −9.4×10⁻³ and −0.5×10⁻³, so the
  gradiometer keeps 94 % of it. The instrument's own Coriolis phase, 2K·(Ω×v)T² = 4.3×10⁵ rad per m/s of
  transverse velocity, cancels exactly when both clouds move alike (R3) and is not a source signal.
- **Direction and latitude.** East–west bodies feel it (cos of the bearing from east); north–south
  bodies feel 3×10⁻⁷ rad or less (second order, *measured*). It scales with cos(latitude) and is zero at
  the pole.
- **Against the budget.** 7.9×10⁻³ rad is 157 times one shot's noise (5×10⁻⁵) and 3.9×10⁵ times the cut-cell
  representation error of the budget table (2.0×10⁻⁸ rad), 1.5×10³ times fill + centroid (5.1×10⁻⁶ rad).
  It is common to every representation: it changes a representation's error by its own relative size,
  1.9×10⁻⁴ of it (derived), so the paper's comparisons stand and its absolute claims (a body known to
  better than a millimetre) do not until the read carries it: the uncompensated rotation equals a 0.26 mm
  move of the cube east (derived from 2.99×10⁻² rad/mm, measured), the compensated one 0.035 mm.
- **Cavendish's read does not carry it, and should not yet.** The `Source` trait hands a source two
  heights on the tower's axis and returns a difference of potentials; the rotation needs the arms' sideways
  position and the source's *acceleration* along them (§6). That is a change to every source, the voxel
  kernels and the GPU path, not a small one. Recommended: model the rotation-compensated sequence, say so,
  keep the Earth-fixed laser as a bounded systematic of up to 1.2×10⁻² rad at these distances.

**Criteria against what was measured:**

| criterion | result | where |
|---|---|---|
| R1, formula at Ω = 0 is the paper's script to 1e-9 rad | **fail as written**: 2.4×10⁻⁴ and 1.8×10⁻⁴ rad; the paper's script converges to this formula as its grid is refined (diff 6.1×10⁻⁵ at 4× finer, ∝ the step); control passes (kicks reversed: +9.6 rad) | §4.1 |
| R2, uniform field is −K a T² | **pass** (rel 2×10⁻¹⁶; horizontal 0) | §4.1 |
| R3, Coriolis phase of a transverse velocity | **pass** (rel 7×10⁻⁹; lower − upper 0) | §4.2 |
| R4, first order is the full phase to 1e-8 | **pass** (2×10⁻¹⁴, both sequences; controls differ by 9×10⁻³ and 190) | §4.3 |
| R5, compensation closes the arms | **pass** (gap 2.7×10⁻⁵, B 1.2×10⁻⁵ of uncompensated) | §4.4 |
| R6, terms per scene and interferometer | done | §5 |
| R7, bound against the budget | done | §7 |
| R8, centrifugal gradient < 1e-7 | **pass** (3.0×10⁻⁸ rad; rotation × Earth-gradient cross term 3×10⁻⁸) | §4.5 |
| R9, Cavendish's read | decided: not implemented, requirements listed | §6 |

## 1. The model

Local frame x east, y north, z up at the tower's base; Ω = Ω(0, cos φ, sin φ), Ω = 7.2921159×10⁻⁵ s⁻¹,
φ = 51.76° N (the paper's, Oxford). In it an atom obeys, per unit mass,
r̈ = −g ẑ + Γr − 2Ω×ṙ + a_s(r), with Γ the Earth's tidal tensor (g/R)diag(−1, −1, 2) plus the centrifugal
gradient Ω²(I − ω̂ω̂) and the centrifugal field at the base inside g. Its canonical momentum is
p = m(ṙ + Ω×r). The instrument is Cavendish's: ⁸⁷Sr, K = n·2π/λ = 9.002×10⁹ m⁻¹ (n = 1000,
λ = 698 nm), pulses at 0, T, 2T with T = 0.73 s, u₀ = 3.86 m/s, Δr = 5 m, no floor (as the paper's
script; the symmetric launch changes the total by 4×10⁻⁵ of itself, *measured*). All constants are
`crates/cav-core/src/constants.rs`.

## 2. What enters the phase

One interferometer's phase is Φ_C = Φ_lower arm − Φ_upper arm + p̄·(r_u − r_l)/ħ, with Φ_arm the action
over ħ plus the laser phase +K·r at each absorbing pulse and −K·r at each emitting one, and the last term
the separation phase of the output port (Storey & Cohen-Tannoudji 1994; Antoine & Bordé 2003). At Ω = 0 it
is the paper's eq. 5. It has three parts in the rotation, which is why a single deflection figure cannot
size it.

1. **Arms elsewhere (A).** The arms are not on the vertical: Coriolis moves each by up to 0.387 mm. The
   source's potential is read there. This is the paper's 1.0×10⁻³ (here +1.04×10⁻³).
2. **The separation phase (B).** The Coriolis force opens a gap Δx = −2Ω cos φ · v_kick T² = 0.316 mm
   between the arms at 2T (derived; measured 0.3164 mm). The source changes the mean momentum of the two
   arms by p̄¹ = m v̄¹ (about 5×10⁻⁸ m/s from 2.7 t at 2 m); the separation phase changes by p̄¹·Δr/ħ,
   about 10⁻² rad. The paper's "depends on how the real sequence closes the arms" is this.
3. **The momentum mismatch (C).** The arms leave with p_l − p_u = O(mΩ·gap) ≠ 0; times the source's
   displacement of the arms. 2×10⁻⁷ rad. Negligible.

**Derivation of A, B, C** (derived). Vary the source strength ε. At each pulse the action's boundary term
−Δp·r¹ (r¹ = ∂r/∂ε) cancels the laser term K·r¹, because the kick is the momentum the laser gives; the
launch fixes r¹(0) = 0. What survives is the source's potential along the unperturbed arms (A), the end
terms, which combine to ½(p_l − p_u)·(r¹_l + r¹_u)/ħ (C), and the change of p̄·Δr in the separation
phase, p̄¹·Δr/ħ (B), the other part of it, p̄·Δr¹, being cancelled by the action's end term. `rotation.py`
evaluates it with r¹ by variation of constants along the exact (matrix-exponential) unperturbed arms.
This is what the 30-digit run tests (§4.3), not a trust in the algebra.

**The rotation of the gradient tensor, and the centrifugal terms.** In an inertial frame the source's
tensor turns by Ω·2T = 1.06×10⁻⁴ rad over the shot and the atoms are ballistic; in the frame that turns with
the Earth the source is fixed and the atoms feel Coriolis. They are one calculation (Dimopoulos et al. 2008
treat the frame change in full; Lan et al. 2012 the Coriolis force). I computed in the rotating frame
only; no inertial-frame run was made, so the equivalence is theory here, not a measurement of mine. The
centrifugal field's variation over the tower (gradient Ω²cos²φ ≈ 2×10⁻⁹ s⁻², 6×10⁻⁴ of the Earth's) changes
the read by 3.0×10⁻⁸ rad, and its cross term with the rotation by 3×10⁻⁸ (*measured*, R8).

## 3. The sequences

- **Earth-fixed laser** (vertical throughout). Gap 0.316 mm at 2T.
- **Inertially fixed laser** (the usual remedy: the beam is counter-rotated against the Earth's rotation;
  Lan et al. 2012 treat it, Glick et al. 2024 describe it for a 100 m baseline, Dickerson et al. 2013
  use it). In the rotating frame the wave vector turns at −Ω, so the pulses at 0, T, 2T are tilted by
  Ω cos φ·(t_j − t_ref) toward west (Rodrigues rotation in `Setup.kvec`). The tilt reference t_ref is a
  free choice of the instrument; the read depends on it (A only).
I did not check what the AION and MAGIS design papers (Badurina et al. 2020; Abe et al. 2021) say about
rotation compensation: I could read only their abstracts. Glick et al. 2024's abstract states that the
Coriolis force "is often compensated by counter-rotating the interferometry laser beam". Which sequence
AION-10 would fly is a question for George (below).

## 4. Checks

### 4.1 At Ω = 0 (R1, R2)
Uniform vertical acceleration 10⁻⁶ m/s²: −4797.004943 rad, equal to −K a T² to 2×10⁻¹⁶ relative;
horizontal: 0. For the paper's cubes the formula returns +42.355176 and +43.330553 rad.
**R1 fails as written.** `scripts/omitted.py` (constants set to Cavendish's) gives +42.354933 and
+43.330374: 2.4×10⁻⁴ and 1.8×10⁻⁴ rad away. The script finds the arms by the trapezoid rule through a velocity
step at T, which puts the second half's heights about v_kick·dt/2 off. On a grid 4× finer the difference falls to
6.1×10⁻⁵ and 4.5×10⁻⁵, i.e. as the step, and my integral is converged (12 to 48 panels, 10 to 12
nodes: same to 10⁻¹⁴). So the paper's 42.35 and 43.33 are right to 6×10⁻⁶ relative; nothing in the paper moves,
and the criterion was not. The control (kicks reversed) differs by +9.6 rad: the check can fail. The same code
gives the Earth gradient's 4.552×10⁻⁵ rad, the paper's table's 4.55×10⁻⁵.

### 4.2 The textbook Coriolis phase (R3)
A transverse launch velocity of 1 cm/s east, no source, 34 digits: −4330.261398 rad against
2K·(Ω×v)T² = −4330.261426 (relative 7×10⁻⁹; Peters et al. 2001; Lan et al. 2012). The lower and the upper
interferometer's phases are identical, so it cancels in the gradiometer when the two clouds have one
horizontal velocity, and it is 4.3×10⁵ rad per m/s of difference when they do not (10⁻¹¹ m/s moves it
5×10⁻⁶ rad). It is a property of the clouds, not of a body near the tower, and a per-shot constant offset
a fit absorbs unless the launch velocities vary shot to shot.

### 4.3 The first-order formula is the full phase (R4)
`brute.py` integrates the arms with the source at +ε and −ε (ε = the body's mass, so second order is
removed by the difference), the action, the laser phases and the separation phase in 34-digit arithmetic,
one interferometer, 2.7 t at (2, 0, −1) m:

| sequence | full phase | first-order formula | difference |
|---|---|---|---|
| Earth-fixed | 54.737359171355 | 54.737359171355 | −2×10⁻¹⁴ |
| inertial | 54.744525217658 | 54.744525217658 | +2×10⁻¹⁴ |

Controls: the formula without B is wrong by −9.4×10⁻³ (Earth-fixed) and 1.4×10⁻⁷ (inertial: there B and
C cancel); with the laser sign flipped the full phase is −135.26. The no-rotation phase is 54.745623.

### 4.4 Compensation (R5)
Gap 0.3164 mm → 8.4×10⁻⁶ mm (ratio 2.7×10⁻⁵, second order in Ω); B −8.9×10⁻³ → +1×10⁻⁷ (ratio 1.2×10⁻⁵).

### 4.5 Earth's gradient and centrifugal terms (R8)
See §2. Earth-gradient alone: 4.552×10⁻⁵ rad (the paper's 4.55×10⁻⁵).

## 5. The numbers (R6) — gradiometer, rad, *measured*

| body | first order | arms elsewhere | separation | total, Earth-fixed | total, inertial laser |
|---|---|---|---|---|---|
| 2.7 t cube, 2 m east, 1 m below | 42.36 | +1.0×10⁻³ | −8.9×10⁻³ | −7.9×10⁻³ | −1.1×10⁻³ |
| 2.7 t cube, 2 m north | 42.36 | 3.7×10⁻⁸ | 2.6×10⁻⁷ | −2.9×10⁻⁷ | −4.5×10⁻⁹ |
| 2.7 t cube, 2 m west | 42.36 | −1.0×10⁻³ | +8.9×10⁻³ | +7.9×10⁻³ | +1.1×10⁻³ |
| 1.4 t cube, 1.5 m east, level | 43.33 | +1.0×10⁻³ | −1.3×10⁻² | −1.2×10⁻² | −1.7×10⁻³ |
| 540 kg bunny, 1.9 m east | 9.09 | +2.0×10⁻⁴ | −1.9×10⁻³ | −1.7×10⁻³ | −2.2×10⁻⁴ |
| 2.7 t cube, 5 m east | 4.07 | +7.4×10⁻⁴ | −2.4×10⁻³ | −1.6×10⁻³ | −1.3×10⁻⁴ |

Per interferometer (2.7 t east, Earth-fixed): A = 54.746800 (lower), 12.390581 (upper), separation
−9.44×10⁻³ and −5.3×10⁻⁴. Figure `rotation.pdf`: the total against latitude, bearing and distance.
At 20 m the rotation still changes the read by 1.7×10⁻⁵ (Earth-fixed), at 30 m 3.6×10⁻⁶.
A launch with a transverse velocity of 1 mm/s moves the same read by 2.2×10⁻² rad (*measured*): the
rotation's whole effect is that of a 0.36 mm/s sideways drift of the clouds, which a real launch has
and Cavendish's model sets to zero.

## 6. Does Cavendish's read need it? (R9)
Where the read is: `Source::difference(tower, heights, lower, upper, time)` in `forward.rs` returns
(V(upper arm) − V(lower arm))/G for the two interferometers, with both arms on the tower's axis. To carry
the rotation it would need: (i) the arms' sideways offsets at each node (closed forms: polynomials in τ,
the Coriolis integrals; with a tilted laser also the kick directions); (ii) the source's *acceleration*
at those points, not only its potential (A needs a_s·δ, B needs ∫a_s dt along the arms, which is one more
accumulator over the same nodes); (iii) the same in the octree walk's far-field gate and in the GPU kernels,
where every source has its own difference formula. That is a trait change touching every source and the
WGSL path: not small, so not done (the criterion for "small" was no change to the callers). What I
recommend, for the owner to decide: keep the read as it is, state in the paper and the dataset documents
that the model is of a rotation-compensated, vertical-arm instrument with the Earth's rotation a bounded
systematic, and give Gradar the bound (§7). If the owner wants an Earth-fixed-laser mode, the first-order
formula of `rotation.py` (about a hundred lines, tested against the 34-digit phase) is the specification,
and its test is §4.3's with the same controls.

## 7. Against the budget (R7)
Per shot, noise 5×10⁻⁵ rad. Rotation, 2.7 t cube at 2 m: Earth-fixed 7.9×10⁻³ (157 times it),
inertial 1.1×10⁻³ (21 times). Representation errors of the budget table: fill + centroid 5.1×10⁻⁶ rad,
cut-cell 2.0×10⁻⁸, flight quadrature 10⁻¹⁰. The rotation changes the signal by 1.9×10⁻⁴ (Earth-fixed) or
2.5×10⁻⁵ (inertial) of itself, so any representation's error, which scales with the signal, changes by that
fraction: below 10⁻³ of itself for every representation (derived; R7's criterion was 10⁻²). **The paper's
comparisons of representations stand. Its absolute claims (Cramér–Rao bounds of micrometres; a body known
to better than a millimetre) hold only with the rotation modelled**: uncompensated it equals moving the
cube 0.26 mm (2.7 t, 2 m), 0.25 mm (1.4 t, 1.5 m), 0.26 mm (bunny), 0.42 mm (5 m); compensated 0.035,
0.035, 0.035 and 0.035 mm (measured 1 mm shifts: 2.99×10⁻², 4.88×10⁻², 6.35×10⁻³, 3.79×10⁻³ rad). 

## References (each looked up on Crossref or arXiv, 8 Dec 2026)
- Dimopoulos, Graham, Hogan, Kasevich, *General relativistic effects in atom interferometry*, Phys. Rev. D
  78, 042003 (2008), doi:10.1103/PhysRevD.78.042003 (Crossref).
- Lan, Kuan, Estey, Haslinger, Müller, Chu, *Influence of the Coriolis force in atom interferometry*, Phys.
  Rev. Lett. 108, 090402 (2012), doi:10.1103/PhysRevLett.108.090402 (Crossref lists the first four authors
  in my query; the full author list I wrote from memory and did not check).
- Badurina et al., *AION: an atom interferometer observatory and network*, JCAP 05 (2020) 011,
  arXiv:1911.11755 (arXiv page, via search; abstract only).
- Abe et al. (MAGIS-100), *Matter-wave atomic gradiometer interferometric sensor (MAGIS-100)*, Quantum Sci.
  Technol. 6, 044003 (2021), arXiv:2104.02835 (arXiv page, via search; abstract only).
- Peters, Chung, Chu, *High-precision gravity measurements using atom interferometry*, Metrologia 38, 25
  (2001), doi:10.1088/0026-1394/38/1/4 (Crossref).
- Dickerson et al., *Multiaxis inertial sensing with long-time point source atom interferometry*, Phys. Rev.
  Lett. 111, 083001 (2013), doi:10.1103/PhysRevLett.111.083001 (Crossref; first authors only checked).
- Glick, Chen, Deshpande, Wang, Kovachy, et al., *Coriolis force compensation and laser beam delivery for
  100-m baseline atom interferometry*, AVS Quantum Sci. 6, 014402 (2024), doi:10.1116/5.0180083 (Crossref,
  abstract read).
- Antoine, Bordé, *Exact phase shifts for atom interferometry*, Phys. Lett. A 306, 277 (2003),
  doi:10.1016/S0375-9601(02)01625-0 (Crossref).
- Storey, Cohen-Tannoudji, *The Feynman path integral approach to atomic interferometry. A tutorial*,
  J. Phys. II France 4, 1999 (1994), doi:10.1051/jp2:1994103 (Crossref).
- Hogan, Johnson, Kasevich, *Light-pulse atom interferometry*, arXiv:0806.3261 (2008) (arXiv page).
Not read in full: Badurina, Abe, Dickerson, Hogan (only abstracts or bibliographic records). The
statements attributed to them are limited to what the records show.

## For George (also in `plan/PROGRESS.md`)
Does AION-10 fly with the laser counter-rotated against the Earth's rotation (and about which pulse is
the tilt zeroed), and what is the clouds' horizontal launch velocity and its shot-to-shot spread? The
default of the read model stays "arms on the axis, no rotation" until answered.

## Calls worth a second look
- R1 reported as failed as written, with the cause measured, instead of changing the criterion.
- The inertial-frame equivalence is argued, not run.
- Moving bodies: not run; the same terms apply with the source's own path, and the size should be of the
  same order for slow bodies.
- The floor (arms landing before 2T at u₀ = 3.86) is not in the arms; the symmetric launch, which has none,
  changes the total by 4×10⁻⁵ of itself.
