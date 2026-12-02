# TASK-S12-05 report: the research note for S12 (2 Dec 2026)

**Done.** `docs/research/s12-the-site.md`, with its scripts, outputs and criteria in `docs/research/s12-the-site/`. Research and a note
only: no Rust, no change to the engine, no GPU tier, no picture. CPU: the scripts run in about a minute each (the ground statistics in 43 s);
no `cargo` test was needed. No PDF and no copyrighted figure is committed (Fig. 3 is committed as numbers; Peterson's tables as coefficients).

**What it found, in the order of weight** (the note's §0 has the table; every line below is a measurement unless said):

1. **The published ~16 % is a night figure.** Carlton & McCabe's §IV C: 16.3 % masked for an eight-hour night, anthropogenic noise only; 45.7 %
   with the rodents. No daytime fraction is published. By day the rolling-σ rule masks **100 %** at the paper's rates. S12's M2 (daytime in
   [8, 32] %) cannot pass and should become the night fraction: **19–22 %** over 120 seeded nights, inside [8.2, 32.6] %.
2. **The paper's mask is the 101-shot window.** One crossing masks 115–131 shots, at most 50 shots beyond the member. The brief's "about 3
   shots" alternative is dropped.
3. **The brief's night rates are eight times too high**: the paper says "up to ten" foyer walkers and cars *throughout the night*; read as an
   hour the night is 71–78 % masked.
4. **Shot noise is 70.7 µrad** (δφ = 10⁻⁴ rad/√Hz, Δt = 2 s, the paper's Eq. 8), confirmed by measuring Fig. 5's threshold line (70.0 µrad
   implied); the "O(250) µrad" of the text is a loose reading of Fig. 2. The night fraction barely depends on it.
5. **Fig. 3 digitised exactly** (it is vector graphics: extremes to 0.4–2.5 %), and replayed through the engine's flight integral: the lift,
   foyer and car are reproduced (extremes within 1.4 %; the foyer and car over their whole curves to 0.6 % and 0.3 %), so the engine *is* the
   paper's Eq. 11. The stairs need a two-parameter fit (D = 1.6 m and a body 1.25 m above the step; the second parameter is beyond S12 §9's licence, owner to confirm) and a 10 m climb, not S12's (D 2.5 m, climb 15 m:
   −48 %). The figure's masses are 100, 1000, 100, 1000 kg and 0.25 kg, not S12's.
6. **The rodents** are one member's own 28–46 µrad (mean 37) at D ≈ 10 m, h = −15 m, five curves; the engine reads them 1.34× stronger than
   the figure (a depth of ≈ −18 m matches): **unresolved**. A patch centred under the tower is ruled out twice (it reads 75–111 µrad and
   would mask 99 % of a night).
7. **Z5's long-lag autocorrelation is missed at N = 4,096** (0.112 worst lag; holds in 8 of 10 seeds); N = 8,192 holds in 10 of 10. The
   spectrum, variance and Gaussianity criteria hold with room.
8. **S12's C1 would fail as written**: Eq. 13 is 2.4×10⁻³ off the flight at D = 400 m (not 10⁻³), and the flight's sign change at h = 12 m is at
   D = 9.6 m, not 17.0 m.
9. **Peterson's NLNM/NHNM** (75 stations, graphically fitted envelopes, ASL archive; Tables 3–4 transcribed from the scan and checked for
   continuity): the placeholder's 10⁻⁷ m/√Hz at 0.2 Hz is 1.8× the NLNM and 0.012× the NHNM, but it is below the NLNM at both skirts.
10. **The TDR** gives the floors (G, B1, B2), the base on B2, a 15 m deep stairwell, a freight lift to B2 and a survey above 0.5 Hz only: no
    floor heights, lift data, rates or sub-0.5 Hz spectrum.

**Criteria** (`CRITERIA.md`, committed before the measurements): met: D1, D3, R2, F1–F3, M1, M2 (night, reading A; B not consistent), M3,
G1–G3, P1. R1 (stairs) is **missed under the licensed one-parameter fit** (D alone: misfit 0.19–0.25) and met only with a second parameter, z₀ = 1.25 m, which S12 §9 does not license (owner to confirm). **Missed, recorded, not moved:** R1 as written (stairs), R3 (the brief's stairs), R4
(rodents, 1.34×), G4 (N = 4,096), the M2 control at the longest foyer (5.3 % against "below 5 %"). Flagged: D2 (lift and car readings above
1 % of their extremes; all under 5 %). Each control arm failed as it should (the shifted calibration, R1/R2 re-run on the other interferometer sign for all four curves, mass ×100,
the centred patch, the outlier rule, the one-wave kurtosis, the regular frequency grid, the altered slope, the threshold at mean + 0 σ, the
spectrum ×1.5).

**Changed outside the note.** `docs/slices/S12.md` §7: one entry (as asked). **Not changed**, on purpose: `plan/PROGRESS.md` (several
sessions edit it; the owner questions below are for the coordinator to write there), `plan/tasks.yaml` (the merge marks the task), the
S12 criteria (M2, C1, Z5, O2's bands and the §2.1 table are the owner's to change: §9 of the note lists the lines). `docs/ARCHITECTURE.md` and
`docs/extending/` are untouched: nothing in code changed and no recipe is touched by a research note.

**Questions for the owner** (for `plan/PROGRESS.md`, "For George" or the next checkpoint):
- Move M2 to the night fraction and reset the §2.1 night table to ten foyer and ten cars *a night*? (Changes two stated criteria.)
- Z5/G4: N = 8,192 (twice the ground's cost) or |ρ| ≤ 0.15 at N = 4,096?
- C1: D ≥ 1,000 m (or the effective-height form, 3×10⁻³), and the sign change from the flight itself (9.6 m at h = 12 m)?
- The rodents' depth: Fig. 3 reads 1.34× weaker than its label; ask the paper's authors (contacting them is the owner's call), or keep the
  label and record the miss?
- George: the lift's seven floor heights, the foyer's and road's lengths, and the clock hours of the paper's "night".

**For the coordinator on the owner's PC:** no gpu-tier test and no picture. To rerun the research: `cd docs/research/s12-the-site` then
`python3 -I fig3_curves.py <2308.10731.pdf>`, `replay_fig3.py`, `replay_stairs_fit.py`, `fig5_threshold.py <pdf>`, `ground_stats.py`, `peterson.py`,
`eq13_check.py` (the PDFs are fetched from arXiv, never committed; `masking*.py` import `masking` and are run without `-I`). Needs numpy, scipy,
pdfplumber, pillow, poppler's `pdfimages`.

**Calls worth a second look.** (1) The stairs fit has two free parameters (D, z₀), a shift held at 0, and grid-step uncertainties only.
(2) The night-rate reading ("up to ten … throughout the night") is the paper's words read as a total, supported by 71–78 % against 16.3 %
for the other reading, but not stated outright. (3) The O2 tightening leaves the rodents' band alone because their axis was calibrated from
labels (±11 %). (4) The lift's plateaus match static heights of 1.73 and 31.84 m (the same ≈ 1.7 m offset as the stairs), but the moving section does not share it; the dip is not affected.
