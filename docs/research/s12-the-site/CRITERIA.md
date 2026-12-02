# Pass criteria for the S12 research note, written before the measurements

Committed before `replay_fig3.py`, `fig5_threshold.py`, `masking.py`, `ground_stats.py` and `peterson.py` were run.
A missed criterion is recorded as missed in `docs/research/s12-the-site.md`; none is moved. Each has a control arm that
must fail when the property is broken. Frames and units are those of `docs/slices/S12.md`.

What was already done before this file (extraction, not measurement): the marker centres, continuous curves and trace
lines of Carlton & McCabe's Fig. 3 were read out of the PDF's vector paths (`digitise_fig3.py`), and the text of
the paper, the design report and Peterson's Tables 3 and 4 was read. No pass/fail has been looked at.

## D. The digitisation (`digitise_fig3.py` output, `check_digitisation.py`)

- **D1 Calibration is linear and the markers sit on the curve.** Tick spacings in each panel are uniform to 0.05 pt;
  at every marker time the continuous curve (interpolated) and the marker agree within 0.5 % of the panel's span.
  Control: shifting the y calibration by one tick makes D1 fail.
- **D2 The error is stated.** The reading error of an extreme of the continuous curve is the larger of (the tick
  uncertainty, 0.05 pt) and (the polyline's vertex spacing), converted to the panel's units; it is stated for each
  extreme and is under 1 % of the extreme for the stairs, foyer and car, else the extreme is flagged.
- **D3 The trajectories are piecewise-linear as read.** The lower panels' lines are straight in each leg to 0.05 m
  and the leg speeds are 2.5, 1.0, 0.5, 1.0 and 10 m/s within 2 %. If not, the reading is not "exact".

## R. The replay (`replay_fig3.py`): does the engine's phase give Fig. 3 at the figure's own geometry?

The phase is `docs/research/paper-flight-phase/flight.py` (Cavendish's flight integral, equal to the engine to 2e-15
rad: that study's criterion C1), with the figure's masses and the trajectories of D3 (point masses). Time: the figure's
axis is either the launch time or the mid-flight time of each shot; the one free parameter is a time shift of the
curve in [-1.5, +1.5] s, scanned once, and its best value is reported, not tuned per curve.

- **R1 Extremes.** For the lift, stairs, foyer and car, each extreme (min and max) of the replayed curve is within
  10 % of the digitised continuous curve (the existing tolerance for plot read-offs, `gradiometer-environment.md`
  §5.1), with the same sign, at one common time shift.
- **R2 Sign.** Foyer positive, car negative, stairs' dip negative then positive (Eq. 13's signs at D = 5 and 20 m,
  h = 12 m).
- **R3 The brief's own geometry.** Stairs at D = 2.5 m with a 15 m climb (S12 §2.1 default) is read against the same
  figure. Criterion for the claim "the default is the paper's": the extreme within 10 % of −6.06 rad. (Expected to
  fail if the figure's D is 1.5 m; the result is recorded either way.)
- **R4 Rodents.** Five 0.25 kg members at h = -15 m, D read from the figure's D traces (8.9–11.8 m), each member's
  phase within [28, 46] µrad ± 15 %. Control for R4: the same members on a patch centred under the tower (D in 0–7 m)
  must leave that band.
- **Controls for R1–R2.** The other interferometer sign (lower minus upper → upper minus lower) flips every
  extreme and so fails R2; the stairs masses ×100 fails R1.

## F. Fig. 5's threshold, and what σ the paper's shot noise is (`fig5_threshold.py`)

- **F1.** The paper's transient-threshold line (Fig. 5, upper right) is read in pixels against that panel's ticks.
  Criterion: it lies within 10 % (0.04 decade) of 1.0e-4 rad.
- **F2.** The threshold of the rule for white noise of σ is `mean + 5·std` of the rolling σ over N = 101
  (analytic: σ (1 + 5/√(2(N−1))) = 1.354 σ for large N; checked by simulation to 2 %). Criterion: the σ implied by F1,
  `threshold/1.354`, equals δφ/√Δt = 1e-4/√2 = 70.7 µrad within 10 %. Control: 250 µrad does not (threshold 338 µrad,
  3.4× the line).
- **F3.** The paper's rolling-σ floor in the same panel (the quiet part of the curve) is within 10 % of 70.7 µrad ×
  (1 ± 0.07): i.e. between 6.0e-5 and 7.7e-5 rad.

## M. The masked fraction (`masking.py`)

The rule: rolling σ (Eq. 14, centred window of N = 101, N−1 in the denominator), mask shot ℓ when σ_ℓ > threshold, with
the threshold from a reference ASN-only run (mean + 5 std of its rolling σ). Signals: the unit-mass flight phases of
the five trajectories at the figure's geometry (linear in mass), shifted to random arrival times; masses uniform in the
paper's ranges; Δt = 2 s.

- **M1 Noise alone.** A day of pure Gaussian noise at σ = 70.7 µrad, threshold from a second seed: masked fraction
  ≤ 1e-3. Control: threshold at mean + 0 std gives ≥ 0.1.
- **M2 What the paper counts.** The paper's quoted 16.3 % is an 8 h night, anthropogenic only (Fig. 6, upper panel,
  and its text). Night events per the paper's §III B text: the lift once an hour, ≤ 10 foyer walkers and ≤ 10 cars
  "throughout the night", the stairs closed. Two readings of "up to ten ... throughout the night": **A** 10 in
  the night in all; **B** 10 an hour. A reading is *consistent* if the mean over 200 seeded nights is in [11 %, 22 %]
  (16.3 % ± a third). Criterion for the claim "the rule masks the window": reading A under the window rule
  (mask every shot with σ_ℓ > threshold) is consistent, and reading B is not. Control: the "event shots only" rule
  (mask shots with |signal| > 5σ) under reading A is below 5 %, i.e. not consistent.
- **M3 σ_shot.** The same under σ = 250 µrad. Reported; no pass mark (the extent is set by the 101-shot window, so the
  night fraction should move by under a factor 1.3 between 70.7 and 250 µrad: recorded as met or missed).
- **M4 A day.** The brief's own §2.1 tables for 16 daytime hours, whole-window rule: the fraction (recorded; the
  brief's hand estimate is ≈ 1).

## G. The ground field (`ground_stats.py`)

N = 4,096 stratified-random waves in 0.02–1 Hz, the placeholder spectrum (Gaussian in log₂ f, 1e-7 m/√Hz at 0.2 Hz,
0.5 octave), a sampled field at one point, shots every 2 s for one day (43,200), the flight's response taken as
`sinc²(πfT)`, T = 0.73 s (the uniform-gradient transfer, `paper-flight-phase` §summary), ten seeds. These are S12 Z5's
criteria, run on the model before the builder writes any Rust:

- **G1 Spectrum.** The periodogram's mean in each of six log bands over 0.02–0.25 Hz (≥ 400 bins each) is 0.8–1.25 of
  the model's folded value.
- **G2 Variance.** The realised variance is within 10 % of the folded band integral of S H².
- **G3 Gaussian.** Excess kurtosis in [−0.3, 0.3], and a Kolmogorov–Smirnov p > 0.01 against N(0, σ²) in at least 9 of
  10 seeds.
- **G4 Long lags.** |ρ̂(τ)| ≤ 0.1 at every lag from 1 h to 23 h (sample autocorrelation of the day, lags on a 60 s
  grid) in every seed; and the model's own |ρ(τ)| (the sum over waves) likewise.
- **Controls.** G1: the spectrum × 1.5 is outside 0.8–1.25. G4: waves on a regular grid of spacing 1/3600 Hz give
  ρ(3600 s) ≥ 0.5. G3: one wave only (not Gaussian) gives |excess kurtosis| ≈ 1.5, failing it.

## P. Peterson's models (`peterson.py`)

- **P1 Transcription.** The coefficients of Peterson's Tables 3 and 4 (read from the scan) are continuous at every
  segment join to 0.5 dB (the published line segments meet), and the NLNM displacement ASD at 5 s is within 5 % of
  what the same tables give by hand (5.6e-8 m/√Hz). Control: one coefficient altered by 1 % in the last digit of a
  slope breaks continuity at its join by more than 0.5 dB.
- **P2 The placeholder against them.** Reported: the S12 placeholder peak (1e-7 m/√Hz at 0.2 Hz) as a multiple of the
  NLNM and the NHNM displacement ASD at 0.2 Hz. No pass mark.
