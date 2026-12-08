# Criteria for `paper-codes`, written before any measurement (8 Dec 2026)

Convention for every code: U = ∫dV/r (m²) and g = ∇U (m, pointing at the mass), density 1, no G, in
the body's frame; the error is |g − g_ref| / |g_ref|, the vector norm, against the 40-digit
reference, worst of the three directions at each distance. A code is converted to this convention
and its sign and scale are checked at one generic point before any run (criterion C0).

- **C0 (convention).** Every code agrees with the 40-digit reference to 1e-9 at a generic point 3 m
  from the cube. If not, the wrapper is wrong, not the code, and the code is not tabulated.
- **C1 (the reference).** The 40-digit values used here equal the oracle's fixtures
  (`oracle/fixtures/paper/polyhedral/`, double-double) to 1e-30 at the 24 far points, and the extra
  points' values agree between 40 and 60 digits to 1e-25.
- **C2 (near, R ≤ 3 m).** Each established polyhedral code (ESA, GraPly, Fatiando) is within 1e-12 of
  40 digits on the bodies it supports. Written as the prediction the paper's text makes (§3.3: 1e-12
  at R/s ≤ 100 for ours).
- **C3 (class).** Fitting log10(error) against log10(R) from 10 to 1000 m, the slope is about 2 for
  the paper's form (Cavendish) and about 3 for the vertex-class codes (ESA, Harmonica, GraPly if it
  is of that class, Fatiando, the textbook Werner–Scheeres form). "About" means the fitted slope is
  within 0.7 of the integer.
- **C4 (the 2×2 ablation explains the classes).** The textbook Werner–Scheeres form in numpy, with the
  two switches (edge logarithm: ratio or artanh; face numerator: triple product or h_f·2A_f),
  reproduces: ratio+triple product in the cubic class, artanh+h_f·2A_f in the quadratic class, and
  Cavendish's Rust kernel to 1e-13 near. If the mixed variants do not fall between them, the formula
  explanation is not accepted.
- **C5 (the point-mass control).** A point mass at the centroid is wrong by ~ (s/R)² or better
  relative (the cube has no quadrupole: (s/R)⁴), never at rounding level; a mascon of n³ points
  converges with n and never reaches 1e-12 at n ≤ 32 near the body. That is, the control fails the
  tolerance C2 where the closed forms pass it.
- **C6 (near an edge and on the surface).** At 1e-2…1e-10 m from an edge and at the aligned
  boxes' surface points, a code passes if finite and within 1e-9 of 40 digits (the paper's own
  edge-rule bar is 4e-12 to 1e-8 m).
- **C7 (the suite's checker has a control arm).** `check.py` accepts the reference values and a
  numpy Werner–Scheeres evaluation, and rejects (non-zero exit) a copy with one digit changed at
  1e-6 and one with a NaN.
- **C8 (licences).** Every code run is open-licensed; its licence, version and (for source builds)
  commit are recorded. A repository without a licence file is not run.

Nothing here moves a tolerance after measuring; a criterion that fails is reported as failed.
