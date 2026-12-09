# TASK-S5-29, the flight-phase figure through Cavendish: results

The criteria are in `TASK-S5-29-flight-criteria.md` (committed before the first measurement, `33e9148`).
Everything below is `cav run` (release build of this checkout's `main`, `a70b46d`), driven by
`docs/papers/polyhedral-gravity/scripts/flight_run.py` and written to `data/cavendish/flight-*.json`;
`make.py flight` runs the four steps and `scripts/flightphase.py` draws `figures/flight-phase.pdf`.

**Method.** A pass is sampled in time by `n` towers at one place whose `timing.offset` differ by
`2/n` s (a tower shoots every 2 s): one run gives the whole curve. The source's `Pass` sets off T = 0.73 s
before the first π pulse and stops T of travel past the last, so that every shot's arms (π ± T) see it
moving (a first version stopped the pass at the last sample; Spot's curve then missed the research's by
6e-3 rad near the ends, and the fix is in `sampled_pass`). The *frozen* read is a static scene with
the source at the origin and one tower per sample placed where the source is relative to it at that
shot's π pulse, so the engine computes both reads. The *leading* read is not an engine read.

| criterion | measured | verdict |
|---|---|---|
| F0, towers' offsets sample time correctly | one tower per run against five towers in one run: 0 (bitwise); control, offsets wrong by 0.1 s: 7.0e-2 of the peak | pass |
| F1, the walker equals the recorded `cav run` of `crosscheck.json` | max \|difference\| 0 rad (bitwise equal at all 30 readouts); control, the frozen read: 2.88e-2 rad | pass (≤ 1e-10; control ≥ 1e-3) |
| F2, panel (a), the map | 95 (z = 0) and 93 (z = 5 m) cells where the research exceeds 1e-3: ratios 0.9936 to 1.0029 and 0.9935 to 1.0000; the 1 % and 10 % crossing speeds at each distance agree to 1.0027 (worst); control, the moving read's speed mis-set by 20 %: ratios 1.02 to 690 | pass (≤ 1.2; control fails it) |
| F3, Spot's peaks | 6.4780 / 6.7517 / 6.4686 rad (upright / turned / on its side) and 6.6090 (point mass), each equal to the research's to 1e-13 relative; the whole curves to 5e-12 rad; control, the leading read's peak differs by 31 to 41 % | pass (≤ 1e-6; control > 10 %) |
| F4, the torus (c) and (d), body-frame voxels | (c) largest 4.563e-4 rad, (d) 1.285e-5 rad against the research's 4.556e-4 and 1.284e-5 (ratios 1.0015, 1.0010); \|(d)\| < \|(c)\| at every position where (c) > 1e-9; signal peak 70.2741 rad (the research's, to 1e-11); the curves agree pointwise to 1.5e-3 relative; control, `Sampled`: 5.45e-3 rad > (c) | pass (within a factor 3; control larger) |
| F5, panel (d), world-fixed lines | not representable (below); stays the research's | decided before measuring |
| F6, reproducible | `check map spot torus` run twice: the four JSON files byte-identical (SHA-256 equal) | pass |

**Why F4 agrees so closely, and why it is not a coincidence of tuning.** Nothing was tuned. The torus is
symmetric about its centre, and both lattices (the research's `h·GENERIC`, Cavendish's grid on the
mesh's box) sit within 0.003 h of the symmetric placement. And the arms are 1.5 m (15 cells) from the
surface, beyond the three cells within which Cavendish's `Centroid` is a cube and `Second` a cube plus
quadrupole: beyond them both are the research's point at the centroid (with, for `Second`, the
quadrupole), so the two codes read the same cells. (A second lattice placement would show a
placement spread the research's single placement also lacks; not run.)

**What is not through Cavendish, and why.**
- Panel (d), the lines from *world-fixed* voxels. The engine voxelises a body in the body's frame, so
  a lattice that stays fixed in the world while the body moves through it cannot be written as a
  scene; the research's lines (`torus-world.json`) are drawn as they were, titled "research run" in the
  panel, and the README row stays provisional for this panel. The frozen-source version (16 lattice phases
  by shifting the mesh inside a static body) is possible and was not made: it would be a static read,
  not the flight one the panel draws.
- The dotted *leading* read in (b) and (c): Cavendish has no leading read (as for the benchmark's, S5-18).
  Drawn from `walkpast-spot.json` and `torus-body.json`, said in the panel and the caption.

**Numbers that changed (old → new), for the author.** The data are the research's to the digits above, so
no number in the text moves: Spot's peaks 6.48 / 6.75 / 6.47 rad, the 5 % lowering (0.944 to 0.951 of
frozen: Cavendish 0.9459 to 0.9510), the torus's errors 4.6e-4 and 1.3e-5 rad, the signal 70 rad. Panel (a)'s
curves differ from the old figure's by at most 0.7 % in any cell above 1e-3 (the sampling: the engine's
shot grid, not the research's free spacing), which no contour crossing shows to the eye (worst crossing
speed ratio 1.003). The figure's caption now says which parts are Cavendish's and which the research's.

**Spot's mesh** (not committed; the study's library downloads it, CC0, Keenan Crane, pinned SHA-256
`1d4082da4e940f6a4cfdf648fd77e1647ac613c618dbff933f1ba23fad254608` of the archive, `spot_triangulated.obj`): welded, 5 856 triangles, scaled to 1 m
across, centre of mass moved to the origin; mass 382.511 kg at 2 700 kg/m³. SHA-256 of the prepared
vertices (float64 little-endian, centre of mass at the origin) `119745f40cbe844d11dcc6779c34a3dbcfadbe56161f942d0d04514dc51f4561`,
triangles (int64) `2ca06b051aeaa629cbc9134342869b262480fededdd15ea39dbaa66997534741` (also in
`data/cavendish/flight-spot.json`). Recipe: `flight_run.prepared("spot")` rotates nothing for the upright pose,
90° about z and about x for the others; each scene holds the triangles inline (`Triangles`, `Exact`) with the
centre of mass at the body's origin.

**Timings** (4 cores, `nice`, other builds running): `check` 0.2 s; `map` 70 to 200 s (256 passes, two
runs each, plus the 128-pass control); `spot` 140 to 240 s (the closed form on 5 856 triangles at every
flight node of 121 moving and 121 frozen shots, four bodies); `torus` 20 to 36 s.

**Left to the parent.** README row text and the make.py hunk (`flight`, in `all` before `realread`;
`realread.copy_figures` no longer copies the research's `flight-phase.pdf` over this one); `paper.pdf`
is not rebuilt here (no tectonic in this session).

**README row, as I would have it** (replace the "flight-integral read against the leading read" row; Cavendish for (a), (b), (c), provisional for (d) only):

| Fig. "the flight-integral read against the leading read" | `flight` -> `scripts/flight_run.py` (`cav run` of point-mass passes, Spot in three poses and the moving torus read Exact, `Centroid`, `Second`) -> `data/cavendish/flight-*.json`; `scripts/flightphase.py` draws it | **Cavendish** for (a), (b), (c) (F0-F4, F6 of `docs/slices/S5/TASK-S5-29-flight-criteria.md`; results in `TASK-S5-29-flight-results.md`); the dotted leading read of (b), (c) is the research's (`docs/research/paper-flight-phase/`; the engine has no leading read); *provisional* for (d), the world-fixed lines: the engine's voxels move with the body, so a lattice fixed in the world cannot be a scene | Spot (downloaded, not committed), the torus, point masses |
