# TASK-S5-29 (flight-phase figure): pass criteria, written before measuring

Written and committed before the first `cav run` of this half of the task. The results file
(`TASK-S5-29-flight-results.md`) reports each against these; none is moved after the fact.

Reads: **flight** is `cav run`'s phase of a moving source; **frozen** is the phase of a *static* scene
with the source where the moving one is at the shot's π pulse (launch + T), made by placing towers
(the pass's relative geometry), so the engine itself computes it; **leading** (k_eff T² Δg_z at the
launch points) has no engine counterpart and stays the research run's (drawn dotted, said in the
caption). Phase is the gradiometer ΔΦ (rad), `LowerMinusUpper`, AION-10's defaults.

- **F0, the mechanism reads time and place correctly.** One scene with towers whose `timing.offset`
  differ reproduces, shot for shot, the same scene with one tower per run, to ≤ 1e-12 rad relative to
  the peak. Control: a scene whose towers' offsets are wrong by 0.1 s differs by ≥ 1e-3 of the peak.
- **F1, the walker.** `cav run` of `docs/research/paper-flight-phase/scenes/walk.ron` (80 kg, 1.4 m/s,
  2 m off, 1 m up) equals the recorded `cav_rad` of `crosscheck.json` (the research's own `cav run`,
  revision 2767d95) at every readout to ≤ 1e-10 rad. Control: the frozen read (static scenes) differs
  from it by ≥ 1e-3 rad at some readout (research: 2.9e-2).
- **F2, panel (a), the map.** The temporal error (flight − frozen, largest over the pass over the
  largest |frozen|) on the research's 8 distances × 16 speeds × 2 heights equals `map.json`'s within a
  factor 1.2 at every cell where the research value exceeds 1e-3 (below that, rounding and sampling
  dominate), and the speeds at which the 1 % and 10 % contours cross each distance agree within a
  factor 1.2. Control: the same map from a pass whose speed is mis-set by 20 % fails the first
  statement at some cell. The pass is sampled at the research's spacing rule; sample times are the
  engine's shot grid (a shot every 2 s per tower; one tower per sample offset), so the sampling
  differs from the research's by under one spacing; if this alone breaks F2 it is reported, not tuned.
- **F3, Spot (panel b).** Spot (5 856 triangles, 1 m across, ρ = 2700, from its downloaded mesh, centre
  of mass on the track, 2 m off, 1.4 m/s) as an `Exact` body in the three poses: the flight read's
  peak equals the research's (`walkpast-spot.json`, 6.48 / 6.75 / 6.47 rad) within 1e-6 relative (the
  same closed form and flight rule). Control: the leading read (research) differs by more than 10 %.
- **F4, the torus (panel c).** The torus (R = 1 m, r = 0.4 m, ρ = 2700, 4 096 triangles) at h = 0.1 m
  read as `Centroid` (c) and `Second` (d) against `Exact`, moving at 1 m/s, positions every 0.25 m over
  ±4 m, at 1.5 m from its surface: (i) the ordering |(d)| < |(c)| at every position where (c) exceeds
  1e-9 rad; (ii) the largest (c) and (d) errors within a factor 3 of `torus-body.json`'s flight read
  (4.6e-4 and 1.3e-5 rad). Cavendish's `Centroid` is a cube at the centroid and `Second` a point with
  quadrupole only beyond three cells of an arm, whereas the research's (c) is a point mass, so a
  difference is expected; if (ii) fails it is reported with this explanation, not tuned. Control: the
  same comparison against a torus read as `Sampled` is larger than (c) at the peak.
- **F5, panel (d), the world-fixed lines.** The engine voxelises a body in its own frame, so a lattice
  that stays fixed in the world while the body moves through it cannot be a scene. Decision made now,
  before any measurement: panel (d)'s flight lines stay the research run's and are marked provisional
  in the README and the caption. (A static, frozen-source line at 16 lattice phases is possible through
  the engine; it is computed only if time remains, and is then reported next to the research's frozen
  line, not instead of the flight one.)
- **F6, the data are reproducible.** Running `make.py flight` twice gives byte-identical
  `data/cavendish/flight-*.json`.
