# Pass criteria, written before measuring (8 Dec 2026)

Committed before any phase below was computed. The note (`../paper-experiments.md`) reports each against
these and says so where one fails; none is moved afterwards.

Experiment chosen: Rosi, Sorrentino, Cacciapuoti, Prevedelli and Tino, Nature 510 (2014), arXiv:1412.7954
(24 tungsten cylinders, Rb-87 gradiometer, configurations C and F, C-minus-F phase 0.547870(63) rad).
Numbers taken from the paper are in `rosi_model.py` with their sources. Phase signs: `Phi = phi_upper -
phi_lower` with k_eff up (the engine's `LowerMinusUpper`); the sign is reported, not judged.

- **E1, the Python is Cavendish.** `cav run` (24 `Cylinder` bodies read `Exact`) and the script (the
  flight integral of `paper-flight-phase/flight.py` through the exact cylinder potential by disc
  quadrature) agree to <= 1e-9 rad on C, on F and on C - F. Control arm: moving the π pulse by 1 ms
  changes C - F by >= 100 times that tolerance, and moving every cylinder 1 mm radially by >= 100 times.
- **E2, the polyhedral route converges.** The same cylinders as equal-mass, equal-area N-gonal prisms
  (`Polyhedron`, read `Exact`, the paper's kernel): the C - F error against the exact cylinder falls by a
  factor 4 +- 25 % per doubling of N (an N^-2 law), is <= 63 µrad (the experiment's own uncertainty) at
  N = 64 and <= 1 µrad at N = 256. Control arm: a prism with N = 64 whose mass is 1e-3 too large misses
  that bound.
- **E3, the absolute value.** The cylinders-only, point-atom, nominal-geometry C - F phase at the paper's
  G, plus the Gaussian cloud average with the sizes the paper gives (second order), equals
  0.970 * 0.547870 * (1 + 137e-6) = 0.531507 rad within 2e-3 relative. Derivation of the target: the paper
  says the cylinders make 97.0 % of the measured phase (rounding: 5.2e-4), the other 3 % being supports
  and moving parts whose geometry is not in the paper; its G was raised by 137 ppm of corrections (air
  +60, density inhomogeneity +91, ellipse fit -13) that the ideal model does not contain, so the ideal
  model's phase is 137 ppm above the measured. The 2e-3 allows the 5.2e-4, "about 516 kg" (1e-3, the cylinder
  mass is not given more closely) and what the text does not state (the exact apogee offsets and the π-pulse
  time to a few ms). A miss is reported with the G it would imply, not repaired.
- **E4, the paper's own sensitivities (Table 1).** Each of these first derivatives, computed by the
  model, is within a factor 1.5 of the paper's stated effect on G, under at least one stated reading of the
  uncertainty (all cylinders together, or each independently):
  atomic clouds' vertical size 0.1 mm -> 56 ppm; vertical position 0.1 mm -> 5 ppm; cylinders' radial
  position 10 µm -> 38 ppm; horizontal cloud size 0.5 mm -> 24 ppm; horizontal cloud position 1 mm -> 37 ppm;
  apogee time 30 µs -> 6 ppm. The cloud sizes assumed (3 mm, 3 mm/s vertical; paper, Methods) are recorded;
  a miss on any one is reported, with what it implies about the reading.
- **E5, the air.** The effective density of a cylinder in air is rho_W - rho_air; the relative change of the
  C - F phase is -rho_air/rho_W (derived). For rho_air between 1.1 and 1.2 kg/m^3 it lies within the
  paper's +60 +- 6 ppm correction (it is a correction to G, equal in size and sign opposite to the phase).
- **E6, the timing the text leaves open.** Rosi et al. put the π pulse about 6 ms before the apogees;
  Lamporesi et al. 2008 (5 ms *after*) and Sorrentino et al. 2014 (t_a ~ 5 ms, velocity gT + g t_a at the
  first pulse, i.e. before) disagree in sign. The C - F phase at -6, -5, 0, +5 ms is reported and the
  derivative per ms; the headline number uses the paper under test (-6 ms).

Not criteria, only reported: where the reproduction is incomplete (supports, individual cylinder masses,
density map, detection weighting, the apogee heights to better than "about 60 and 90 cm", k_eff), and
which of the paper's numbers could not be tested at all.
