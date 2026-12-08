# Pass criteria, written before measuring (8 Dec 2026)

Committed before any number of the note (`../paper-rotation.md`) was computed. The note reports each
criterion against what was measured and says so where one fails; none is moved afterwards.

**The question.** The paper's omitted-effects table gives Earth's rotation as 1.0e-3 rad (body east or
west) from the arms' sideways Coriolis deflection alone, and says the separation phase of the arms'
gap at 2T is not included. What does the rotation do to the phase of AION-10 (⁸⁷Sr, n = 1000, T =
0.73 s, Δr = 5 m, vertical tower at 51.76° N) when the whole first-order phase is taken, in a
sequence whose laser is fixed to the Earth and in one whose laser is held still in inertial space
(rotation compensation); which parts cancel in the gradiometer; and does Cavendish's read need it?

**The model measured.** Semi-classical phase of one interferometer, in the rotating local frame
(x east, y north, z up), first order in the source: laser phases at the three pulses, the action of
each arm, and the separation phase of the output port, with the arms' paths solved from
r'' = −g ẑ + Γ r − 2Ω×r' + a_source(r, t). Phase sign as the paper's eq. 5 (lower IFO phase minus
upper arm minus lower arm: δφ_k = (m/ħ)∫[V(upper) − V(lower)]dt at Ω = 0).

- **R1, the machinery at Ω = 0 is the paper's read.** For the paper's two stand-in scenes (2.7 t at
  2 m east and 1 m below; 1.38 t at 1.5 m east, level) the gradiometer phase of the first-order
  formula equals `scripts/omitted.py`'s first-order number (+42.35, +43.33 rad) to ≤ 1e-9 rad.
  In the first-order formula the laser terms cancel the action's end terms analytically, so the control
  is a different one (reworded before measuring): the same code with the kick's sign reversed (arms
  flying down) differs from the paper's number by ≥ 1 rad. The laser terms themselves are tested in
  R4, where they are not cancelled by hand (control there: the laser sign flipped).
- **R2, uniform field.** For a uniform acceleration a (vertical) the one-interferometer phase is
  −K·a·T² (K = nk) to a relative 1e-9 at Ω = 0. With Ω ≠ 0 the change is reported, not judged (no
  number had been computed when this clause was replaced: the first wording asked for a bound that
  needs the answer to set). Control: a (horizontal) with Ω = 0 returns 0 to 1e-12 rad.
- **R3, the textbook Coriolis phase.** With the source off and a transverse launch velocity v_x =
  1 cm/s, the phase of one interferometer is 2 K·(Ω×v)·T² (Peters et al. 2001; Lan et al. 2012) to
  a relative 1e-3, and it is the same for the lower and the upper interferometer to 1e-9 rad (it
  cancels in the gradiometer when both clouds move alike). Control: v_x = 0 returns 0 to 1e-9 rad.
- **R4, the first-order formula is the full phase.** For one scene (east, uncompensated) the full
  phase Φ(ε) found by integrating the arms with the source at strength +ε and −ε in 30-digit
  arithmetic (laser + action + separation, no expansion in the source) gives [Φ(+ε) − Φ(−ε)]/2
  equal to the first-order formula's phase to ≤ 1e-8 rad, for one interferometer. Control: the
  same comparison with the separation term left out differs by ≥ 1e-3 rad, so it can fail.
- **R5, compensation closes the arms.** With the laser held fixed in inertial space the arms'
  horizontal gap at 2T is ≤ 1e-3 of the uncompensated 0.316 mm, and the separation term (B) falls
  by at least the same factor. Control: the uncompensated sequence has the gap.
- **R6, the effects are measured, not argued.** For each of 5 scenes (the paper's two cubes, the
  bunny stand-in, and the cube north of the tower and 5 m away) and each sequence the note gives the
  arms-path term A, the separation term B, the remainder C, per interferometer and for the
  gradiometer, as numbers from the script; the common-mode (uniform-field) part that the gradiometer
  removes is the difference between the two.
- **R7, the bound against the budget.** The note states the rotation's size against (i) one shot's
  noise 5e-5 rad, (ii) the representation errors of the paper's budget table, (iii) the phase of a
  1 mm move of the body (a position-row equivalent from the same script), and says for each whether
  the paper's comparisons of representations are changed (the criterion: a representation's error
  changes by the rotation's relative size, ≤ 1e-2 of itself) and whether its absolute claims are.
- **R8, the Earth's gradient and the centrifugal field.** The centrifugal gradient Ω²(I − ω̂ω̂) and
  the centrifugal field's variation over the tower change the phase of the read by less than 1e-7 rad
  (computed, not estimated), or the note says otherwise.
- **R9, Cavendish's read.** The note decides, with the sizes in hand, whether the Rust read carries
  the terms. If it does not, it says what an implementation needs. If it does, it has a test whose
  control arm fails when the term is broken. (The criterion for "small": no change to the `Source`
  trait's callers.)

Every citation in `sections/rotation.bib` is looked up (DOI or arXiv) in the note's reference list
before it is used.
