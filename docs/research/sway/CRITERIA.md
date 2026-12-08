# Pass criteria, written before measuring (8 Dec 2026)

Committed before any number in `../sway.md` was computed; the note reports each against these and says
so where one fails. None is moved after the fact. Scripts are standard-library plus numpy, CPU only,
`python3 -I script.py > results/script.out.txt`. The instrument is `../paper-flight-phase/flight.py`
(the engine's flight integral, rule for rule: T = 0.73 s, Δr = 5 m, n = 1000, u₀ = 3.86 m/s).

Thresholds, as `../vehicles.md` §1 (so the classes mean the same in both notes). A peak oscillation of
the shot phase of **≥ 250 µrad** is MATTERS (above the generous per-shot noise; the dataset shows it);
**≥ 1 µrad** is AUDIT (S6's default population tolerance; invisible in one shot, in the ledger);
**< 1 µrad everywhere in 1 to 100 m** is LOOK (only the picture). 1e-10 rad is the read's own
`PHASE_TOLERANCE`: anything above it that the engine does not read is a bound in the ledger, not a silence.

## A. `signal_sizes.py`: what a moving tree, flag, lawn and pole read at a tower

- **A1 the first-order read is the flight read.** For harmonic motion of a point set, the complex
  amplitude `Σ mᵢ Σₙ wₙ e^{iωτₙ} ∇ₛΦₙ · Uᵢ` equals the direct `flight_phase` of the displaced, moving points
  (the source moves during the shot) to ≤ 1 % of the amplitude at amplitude/distance ≤ 1 %. **Controls:** (i) the
  source frozen at the π pulse differs by ≥ 5 % at 1 Hz; (ii) at 10× the amplitude the difference grows
  by 30 to 300× (quadratic), so the check can fail.
- **A2 the bound is a bound.** `B = Σ mᵢ |Uᵢ| G(dᵢ)`, with G the largest |∇ₛΦₙ| of a unit mass at distance d, is ≥ the
  true amplitude for every case measured and ≤ 10× it for the tree. **Control:** a far-field `1/d⁴` law fitted at
  d ≥ 30 m underestimates the amplitude of the same tree at 3 m (fails).
- **A3 classes.** Each of tree (stem, branches, crown), leaf flutter, flag (cloth), lawn, flag pole and tower block is
  classed MATTERS / AUDIT / LOOK over d = 1 to 100 m, at its stated mass and amplitude, with a sweep of both
  (×0.1 to ×10). Reported, not gated: it is the finding.
- **A4 the sum of random parts.** Leaves and blades with independent phases add in power: measured amplitude of
  N independent parts within 25 % of √N times one part's, and of N in phase within 1 % of N times one part's.
  **Control:** a coherent sum (all in phase) is ≥ 5× the incoherent one for N = 100.

## B. `articulated.py`: pieces on joints with beam-theory springs

- **B1 the cantilever.** A chain of N rigid pieces with torsional springs `k = EI/ℓ` and the damping of a stated
  ratio, linearised and gravity-free: first frequency within **1 %** of Euler–Bernoulli `(1.8751)²/(2πL²)·√(EI/ρA)`
  and second within **5 %** at the N the note recommends, found by the sweep and reported; **control:** one piece
  (N = 1) misses the first by ≥ 20 %.
- **B2 the crown.** A tip mass M changes f₁ to `(1/2π)√(3EI/(L³(M + 0.2357 m)))`; the chain matches it within 1 %.
- **B3 gravity.** Under gravity the chain's own frequency (large-motion simulation, small amplitude) equals the
  linear eigenvalue with the geometric (P-Δ) stiffness within 1 %, and a linear modal model without it differs by
  more than the effect it has (so the articulated tree gains something real).
- **B4 the solver.** A planar articulated-body algorithm (Featherstone) with joint springs and dampers treated
  implicitly (backward Euler on the joint term only): measured free-decay frequency within 1 % and damping ratio
  within 10 % of the eigenvalues at steps 1/60 s and 1/240 s for a 40-piece tree with leaf joints 10³× stiffer
  than the trunk's; energy never rises in free decay. **Control:** the same step with the spring explicit grows
  without bound at 1/60 s (fails).
- **B5 determinism.** Two runs, and a run split at any step then restarted from the saved state, give the same bits
  (`float.hex` of every coordinate). **Control:** a different summation order of the leaves' torques changes bits.
- **B6 a pendulum.** A simple pendulum (point bob, rigid massless rod) simulated by the same solver has period within
  0.1 % of the exact `4√(L/g)K(sin θ₀/2)` at 10° and at 90° (ratios 1.0019 and 1.1803 to be confirmed); energy drift
  over 10⁴ periods ≤ 1e-6 relative at the step used. **Control:** the small-angle `2π√(L/g)` misses at 90° by ≥ 15 %.
  A compound pendulum (a bar) matches `2π√(I/(m g d))` within 0.1 %.

## C. `far_merge.py`: levels of detail by merging pieces

- **C1 moments.** The tree read as one rigid piece (mass, centre, second moments about the base, turned with the
  root) equals the read of the posed pieces within the first omitted order: error ≤ ledger ≤ 1000× error (S6 N5's
  form; the vehicles' F1) at every distance, with the distance where the error falls under 1 µrad and under
  1e-10 rad reported for the stem plus crown at sway amplitudes of 5 %, 2 % and 0.5 % of its height.
  **Control:** mass and centre only (no second moments) breaks the ledger at 1e-6 rad inside 60 m.
- **C2 sway kept.** The change of the read with sway at the far distance is carried by the first moment (the centre
  of mass's motion) to within the second-moment ledger; a piece merge that does not move the centre of mass with
  the pieces (a fixed-centre merge) loses the sway signal (control; fails).

## D. `visible.py`: when a swing can be seen

- **D1 the angular size rule.** Projected amplitude in pixels is `κ·A·s/d` with the §10.1 constants of
  `../lod-transitions.md` (s = 1713 px, κ = 1.41); the distance beyond which a swing is under 1 px is reported
  for the stated amplitudes. A rule that drops or merges a swing is allowed only beyond that distance.
- **D2 no pop from sway.** A sway field that is a pure function of rest position and time, evaluated by two LOD levels of one
  tree, differs between them by at most `(1 + L)×` their rest difference, where L is the field's Lipschitz constant
  (largest |∇u|); measured on the modal tree field for L at 0.01 to 0.3. **Control:** a per-leaf random-phase flutter
  field (L ≫ 1) applied to both levels breaks the bound.

## E. `rope.py`: ropes and cloth that carry mass

- **E1 the catenary.** A hanging rope of N XPBD distance segments (stiff, converged) matches `y = a cosh(x/a)`:
  sag within 1 % at N = 32 and the tension at the lowest point within 2 % of `w a`; **control:** N = 2 is off by ≥ 10 %.
- **E2 inextensible versus stretchy.** The extension under its own weight within 5 % of Hooke's `∫ T/(EA) ds` for a
  stated stiffness; compliance in XPBD gives the same stretch at 1/60 s and 1/240 s within 5 % (the step-independence XPBD claims; **control:**
  plain PBD with an iteration count changes stiffness ×4 between the two).
- **E3 the rope's gravity.** The read of the rope as N exact rods equals the same rope read as 10⁴ point masses on the
  same curve within the points' own error, and converges to the catenary's continuous value as N grows (reported as
  the N at which the difference is under 1 µrad and 1e-10 rad at 3, 10 and 30 m).
- **E4 a swing.** A rope pendulum with a point bob swings with the period of B6 within 0.5 % at 10° and 60°.
- **E5 cloth.** A sheet of triangles read as exact polygon sheets equals the same sheet as 10⁴ point masses (as E3);
  a hanging sheet's static sag matches the sheet under its own weight for a stated tension. The flag-flutter regime
  (frequency against the published scaling) is **not measured here**: it needs the engine's cloth, and it is the
  exit of its task.

## F. `cost.rs`: what it costs here

- **F1 the budget.** One articulated tree of 200 pieces costs ≤ 100 µs a fixed step on this CPU with the planar
  algorithm (the spatial one is estimated at 4 to 8×, stated as an estimate); if not, the lead design's piece budget
  per tree is cut until it is. Measured on this container's CPU, **not** the build PC's 1660 SUPER host: reported as the order only.

## G. `rod.py`: one line element for yarn, string, rope, cable, rod and beam (added 8 Dec 2026 on the owner's direction, before any of G was measured)

One element, a chain of segments with stretch (EA), bend (EI) and twist (GJ) from the material and the section; the
material is a number set, not a feature. Planar for the measurement (bend only; twist is the same form and is tested by the task).

- **G1 the cantilever.** Tip deflection of a clamped chain under a tip load P equals `P L³/(3EI)` within 1 % at the N the
  note recommends (N = 16 and 32 reported); **control:** N = 2 misses by ≥ 5 %, and dropping bend stiffness (a rope) by ≥ 50 %.
- **G2 simply supported beam.** First frequency within 1 % of `(π/L)²√(EI/ρA)/(2π)`; **control:** doubling E moves it
  by √2 ± 1 % (so the test is live).
- **G3 the taut string.** First mode `√(T/μ)/(2L)` within 1 %, second at twice that within 1 %; **control:** the same
  chain with the tension halved moves f₁ by 1/√2 ± 1 %; with bending stiffness added the partials rise by the
  stiff-string law `f_n = n f₁ √(1 + B n²)` (reported, B = π²EI/(T L²)).
- **G4 the suspension cable.** A cable under a uniform load per horizontal length matches the parabola
  `y = w x(L−x)/(2H)`, and under its own weight the catenary; sag within 1 % for sag/span 1/10 and sag/span 1/4 (where the
  two differ by the amount reported); the horizontal tension H constant along the span within 1 %.
- **G5 materials.** The same element with steel, nylon-rope and yarn numbers gives deflections, sags and frequencies that
  differ from each other by the ratios the closed forms give (E ratio, ρ ratio) within 2 %.
- **G6 the rigid bound.** A member is treated as rigid when its static tip deflection under its own weight and the stated
  load is under δ_rigid = 1 mm or 1/500 of its length (whichever is smaller; the criterion is written here, the numbers
  are the starting values). Read as one rigid piece it equals the flexible read within the first-order bound
  `Σ m |u| G(d)` of `signal_sizes.py` at every distance; **control:** a member over the bound read rigid breaks it.
- **G7 stiffness range and the solver.** Stable and within 1 % in frequency at 1/60 s from yarn (E = 10⁹ Pa class, 200 segments)
  to steel (2×10¹¹ Pa) at 16 segments: report the stiffness ratio at which the implicit or direct solver is needed and the
  explicit relaxation fails (control).
