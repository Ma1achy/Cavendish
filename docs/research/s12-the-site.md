# S12 research note — the site: what the paper and the design report fix, what the brief had wrong, and the ground field's statistics

> Research note for `docs/slices/S12.md` (TASK-S12-05, section 8 step 2). Method note, not a slice brief; nothing in the engine was
> changed. Written 2 Dec 2026 on branch `task/TASK-S12-05`. Scripts, outputs and the criteria are in
> [`s12-the-site/`](s12-the-site/); [`CRITERIA.md`](s12-the-site/CRITERIA.md) was committed **before** the replay, the masking runs, the
> ground statistics and Peterson's tables were measured (commit `af6fe5d`; `git log -- docs/research/s12-the-site/CRITERIA.md`).
> Every number below that is not quoted from a source is the output of one of those scripts.
>
> **What was read.** Carlton & McCabe 2023 ([arXiv:2308.10731](https://arxiv.org/abs/2308.10731) v1), the whole paper (text and Figs. 2–6;
> "the paper" below). The AION-10 design report ([arXiv:2508.03491](https://arxiv.org/abs/2508.03491) v1; "the TDR"): §4.1, §4.2, §5, Figs. 14, 35, 36.
> Peterson 1993 ([USGS OFR 93-322](https://pubs.usgs.gov/of/1993/0322/ofr93-322.pdf)): pp. 1–13 (data and processing) and 30–35 (the models), a
> **scan without a text layer, read by eye from page images** (no OCR was available); the coefficients were checked for continuity (P1). No PDF
> and no figure is committed; Fig. 3's curves are committed as numbers.

---

## 0. One-page summary

The sources change S12 in six places that matter. The first two decide the slice's headline exit.

| # | S12 brief says | The sources say (measured here) | What to do |
|---|---|---|---|
| 1 | "published ~16 %" is a **daytime** masked fraction (M2: daytime in [8, 32] %) | **16.3 % is a night figure**: an 8 h night, anthropogenic noise only (Fig. 6 upper, §IV C); 45.7 % with the rodents added. The paper gives **no daytime fraction**. By day the rule masks everything: **100 %** at the paper's own rates (a 5 h window), and at the brief's tables | M2 becomes the **night** fraction (§3). Reading A below gives 19–22 % over 120 nights, inside [8, 33] % (×2 of 16.3 %). The daytime figure goes to M4 as a recorded number (≈ 100 %) |
| 2 | a crossing masks "about 3 shots", or else its window (the brief's hand estimate wavers) | The rule masks the **101-shot window**: one crossing masks **115–131 shots**, never more than 50 shots beyond the member's presence (`masking_extent.py`). Fig. 5's masks are as wide | Keep the window rule (S11-07's). The "3 shots" idea is dropped |
| 3 | night: foyer 10 **an hour**, cars 10 **an hour** (168 night events) | the paper: "up to ten people in the foyer and up to ten cars passing **throughout the night**", the lift once an hour, stairs closed. Read as an hour, the rule masks **71–78 %** of a night; read as ten a night, 19–22 % | the night table is **10 foyer and 10 cars per night** (≈ 1.25 an hour), a P-tag; the lift 1/h as given |
| 4 | per-shot noise 250 µrad | the paper's own noise is **δφ = 10⁻⁴ rad/√Hz at Δt = 2 s: σ = 70.7 µrad per shot** (Eq. 8's normalisation), and Fig. 5's threshold line, measured in pixels, sits at 9.4×10⁻⁵ rad = 1.349 σ for σ = 70 µrad (F1–F3). "O(250) µrad" is the text's loose reading of Fig. 2's scatter. The night fraction is insensitive to it (20.7 % at 70.7, 20.3 % at 250 µrad) | scenes default to 70.7 µrad (tag P, derived); 250 stays as a sensitivity column |
| 5 | Fig. 3's trajectories: stairs 8 m walk, D = 2.5 m, climb 15 m; lift to 15 m; masses 75 kg, 1500 kg, 75 kg, 3 t | read from the figure: lift **0 → 30 m** from t = 20 s; stairs **walk-in 20 m, D = 1.5 m (plotted) / 1.6 m (fitted), climb 10 m**, body 1.25 m above the plotted step; the figure's masses are **100, 1000, 100, 1000 kg** and 0.25 kg. With the brief's stairs the dip is −3.2 rad, **48 % short** of the paper's −6.06 | `SITE` takes the figure's geometry (§2); C3/O2 use the figure's masses so that its bands apply |
| 6 | Z5: |ρ(τ)| ≤ 0.1 at every lag 1–23 h with N = 4,096 | **missed**: worst lag 0.112 (model) over ten seeds, 0.125 (unbiased sample ACF); holds in 8 of 10 seeds. N = 8,192 holds in 10 of 10 seeds (worst 0.069; ten seeds only) | owner's call (§7): N = 8,192, or ρ ≤ 0.15. Not moved here |

Also found: **the engine's flight integral is the paper's Eq. 11** (Fig. 3's foyer and car curves reproduced to 0.6 % and 0.3 % over their whole length, the lift to 0.3 % wherever it moves, at launch time = axis time, §2.3),
and S12's **C1 as written would fail** (Eq. 13 at D = 400 m is 2.4×10⁻³ off the flight, not 10⁻³; the sign change at h = 12 m is at D = 9.6 m, not 17.0 m; §2.4).

Criteria, against what was measured: §8.

---

## 1. The paper's scene exactly (§II–IV)

**Instrument** (§II, "AION-10 (goal)"): baseline L = 10 m, interferometer separation Δr = 5 m, n = 1000 photon momenta, launch speed
v_l = 3.86 m s⁻¹, T = 0.73 s, Δt = 2 s, ⁸⁷Sr at 698 nm, phase noise δφ = 10⁻⁴ rad/√Hz. The two interferometers launch "from the bottom and middle of the baseline".

**Equations** (§III), transcribed; u, l are the *upper and lower interferometers*, 1 and 2 the two *arms*:

- (9) Δφ_ℓ = φ_ℓ^(u) − φ_ℓ^(l).
- (11) δφ_ℓ^(u,l) = (m_A/ħ) ∫_{ℓΔt}^{ℓΔt+2T} dt [ V(z₂^(u,l), t) − V(z₁^(u,l), t) ] (first order in the source; arms unperturbed).
- (12) V(z, t) = −G_N M / √( D(t)² + (z(t) − h(t))² ); D, h the horizontal and vertical distances from the atoms, z the atoms' height, all vertical distances relative to the launch point of the **lower** interferometer.
- (13) Δφ_ℓ ≃ −n k T² G_N M Δr (D² − 2h²)/(D² + h²)^{5/2}, for D, h ≫ z(t). "The sign changes at D ≲ h": the paper says that for the figure's small D and h the sign change is at D ∼ h, not √2 h.
- (14) σ_Δφℓ = √[ 1/(N−1) · Σ_{i=ℓ−(N−1)/2}^{ℓ+(N−1)/2} (Δφ_i − \overline{Δφ}_ℓ)² ], with
- (15) \overline{Δφ}_ℓ = (1/N) Σ_{i=ℓ−(N−1)/2}^{ℓ+(N−1)/2} Δφ_i; N odd. **N = 101** ("a step size of N = 101 strikes a good balance"). The window is centred. **To rerun the scripts:** numpy, scipy, pdfplumber, pillow and poppler's `pdfimages`; the PDFs are fetched from arXiv, never committed. **Not stated:** how the first and last 50 shots are handled (the scripts here use the fully populated windows only).
- Threshold: "mean-plus-five-standard-deviations of an ASN-limited experiment"; shots whose σ exceeds it are masked; then a linear detrend between masks and a Lomb–Scargle periodogram. Footnote 5: the gravity-gradient constant is left out of the plotted Δφ.

**Rates and masses** (§III B, "Simulated daytime and nighttime time series"; the only hours the paper names are 09:00–14:00; Fig. 4's day panel is five hours):

| Population | Mass | Day, as the paper states it | Night |
|---|---|---|---|
| lift | 1000–2000 kg uniform; "moves randomly between seven floors" | **20 an hour 09–10 and 12:30–14:00; 5 an hour 10–12:30** | once an hour at a random time |
| stairs | 50–100 kg | 5 people an hour (hours not given) | **closed** |
| foyer ("walking across the foyer or on floors above the tower") | not stated (100 kg in Fig. 3) | **100 an hour 09–10 and 12:30–14:00; 25 an hour 10–12:30** | **up to ten "throughout the night"** |
| cars | 1000–5000 kg | 60 an hour (hours not given) | **up to ten "throughout the night"** |
| rodents (RATs) | 0.25 kg, five of them | "~300 times per night" each (§IV C); present in both the day and the night runs of Fig. 4 | same |

So S12 §2.1's "peak 07–09 and 16–18, midday 11–14" and its day totals (80, 215.5, 1,117.5, 1,040 a day) are **defaults (D), not the paper's**: the paper's "peak" is 09–10 and 12:30–14:00 and its low period 10–12:30, the opposite way to the brief's labels. The 24-entry table is D except 09–14 (and the night lift); `SITE` should tag each entry accordingly. The paper's night is "an eight-hour window at nighttime" with no clock times (22–06 is D). The brief's rodents-only-at-night (0 by day) is D too: the paper runs them both ways.

---

## 2. Fig. 3, digitised

### 2.1 Method and error

Fig. 3 is **vector graphics** in the PDF: every marker is a filled path, every tick a line. So no pixel digitising was needed:
[`digitise_fig3.py`](s12-the-site/digitise_fig3.py) reads marker centres, [`fig3_curves.py`](s12-the-site/fig3_curves.py) reads the continuous grey curves and the
coloured trace lines of the lower panels, each with a linear map from two tick lines per axis. The x axis is calibrated on the 0 and 40 s major ticks. Checks (D1–D3 of `CRITERIA.md`):

- tick spacings uniform to 0.01 pt; markers on the curve to **0.00 %** of the panel span (a property of the vector extraction, not an independent measurement); the control (calibration shifted by 0.3 of the span) fails at 30 %: **D1 met**;
- the reading error of an extreme is the larger of 0.05 pt and the local vertex spacing, below: **D2 met for the stairs (0.4 %, 0.6 %) and the foyer (0.4 %), flagged for the lift (2.5 %, 1.5 %) and the car (1.5 %)**, where the curve has few vertices. All are under the 5 % that O2's tightening rule needs;
- the lower-panel lines are straight in each leg: speeds 2.5 (lift), 1.0 / 0.5 / 1.0 (stairs), 1.0 (foyer, as a hyperbola), 10 m/s (car) all read to within 0.1 % (values at t = 22, 24, … s): **D3 met**.
- the **RAT panel's y axis has no stroked ticks**; its calibration is from the label positions (label top + 3.15 pt, the offset the other panels show to 0.02 pt). That is good to ±1 pt = ±4.4 µrad, 11 % of 40 µrad. **The rodent numbers are not "better than 5 %".**

The 32 markers per curve are the shots at t = 0, 2, …, 62 s (Δt = 2 s): **the figure samples at the shot cadence, and the extremes of the continuous curve are larger than the marker extremes**: lift −1.3615 vs −1.1624 (−14.6 %), car −0.1049 vs −0.0939 (−10.4 %), foyer +0.2071 vs +0.2013 (−2.8 %), stairs −6.0639 vs −6.0411 (−0.4 %). A builder's peak statistic should be read on a fine launch grid (0.25 s), not only on 2 s shots.

### 2.2 The numbers (`fig3_curves.out.txt`, `fig3_curves.json`, `fig3_digitised.txt`)

Time is the launch time of each shot (§2.3 shows no shift is needed). Masses are the figure's. Geometry read from the lower panels:

| Panel | Mass | Geometry (read) | Extremes of Δφ (continuous curve) | Resting levels (markers) |
|---|---|---|---|---|
| Lift | 1000 kg | D = 10 m; at rest at h = 0 to t = 20 s, then up at 2.5 m/s to **h = 30 m at t = 32 s**, at rest | **−1.3615 rad at 21.25 s**, +0.3020 at 26.25 s | −1.0201 (t < 20 s), +0.1098 (t > 32 s) |
| Stairs | 100 kg | D(t) = 21.5 → **1.50 m** at 1.0 m/s to t = 20 s; climb h 0 → **10 m** at 0.5 m/s, D = 1.50 m, to t = 40 s; leave 1.5 → 23.5 m at 1.0 m/s to t = 62 s | **−6.0639 rad at 25.75 s**, +2.564 at 35.5 s | −0.0146 (t = 0), −0.0082 (t = 62) |
| Foyer | 100 kg | h = 12 m; D(t) = √(5² + (t − 30)²), i.e. 1 m/s along a line 5.0 m from the axis, closest at t = 30 s; the plotted path is ≥ 55 m long | **+0.2071 rad at 29.25 s**, side lobe −0.0156 at 16.25 s | −0.0046 |
| Car | 1000 kg | h = 12 m; D(t) = √(20.08² + (10(t − 30))²) (the 0.4 % over 20 m is the calibration's); 10 m/s; the plotted road is ≥ ±300 m | **−0.1049 rad at 29.25 s** | −6.5×10⁻⁵ |
| 5 × RATs | 0.25 kg each | h = −15 m (as labelled); each member's D(t) wanders only **8.9–11.9 m** (five means 9.7–11.3 m) | each member's own Δφ **28.3–45.8 µrad**; five means 39.4, 38.8, 40.4, 31.2, 35.7 µrad (mean 37.1); ripple 7–14 µrad peak to peak | — |

### 2.3 Replay through the engine's integral (R1–R4)

The phase is [`paper-flight-phase/flight.py`](paper-flight-phase.md) (Cavendish's flight integral, equal to the engine to 2×10⁻¹⁵ rad), the figure's masses and
trajectories, [`replay_fig3.py`](s12-the-site/replay_fig3.py), [`replay_stairs_fit.py`](s12-the-site/replay_stairs_fit.py), [`replay_diagnose.py`](s12-the-site/replay_diagnose.py).

- **The lift, the foyer and the car are reproduced at the figure's own geometry with launch time = axis time (shift 0).** (`replay_fig3.out.txt` prints the global scan's best shift, **+0.75 s**, and its R1 lines are at that shift. CRITERIA said one common shift, best value reported; that best is dragged by the stairs curve, whose geometry is wrong at that point, and the foyer and car are 0.6 % and 0.3 % off at shift 0 against 13.9 % and 23.3 % at +0.73 s, so shift 0 is used. The extremes quoted are shift-insensitive.) Along the whole curve the largest departure is 0.6 % of the extreme (foyer) and 0.3 % (car); for the lift it is 0.3 % wherever the lift moves. Extremes: lift −1.3652 / +0.3029 (+0.5 %, +0.3 %), foyer +0.2076 (+0.5 %), car −0.1051 (+1.4 %). Signs: foyer positive, car negative, as Eq. 13's. The flight integral in `flight.py` **is** the paper's Eq. 11 and the sign convention is the paper's. Controls: R1/R2 re-run with the other interferometer sign fail for all four (the foyer's maximum falls to +0.0157 against +0.2065; the car's sign flips), and the stairs' mass ×100 fails R1.
- **The lift's two resting levels are not reproduced** (−1.0201 vs −0.5966 for a lift at rest at the base, 1.71×; +0.1098 vs +0.1282 at 30 m). The moving section agrees to 3 digits, and the pre-motion plateau equals the replay's value at t = 20 s (−1.0235), as if the paper held the lift's first-step value. A static 1000 kg mass at D = 10 m reads the two plateaus at **h = 1.73 m and h = 31.84 m** (`replay_diagnose.out.txt`), 30.1 m apart, the lift's travel: both plateaus are what the lift would read **if it sat ≈ 1.7–1.8 m above its plotted height**, the same sign and size as the stairs' z₀. A constant offset of that size on the whole curve does not fit the moving section (it misfits by up to 0.38 rad, the reviewer's measurement), so the figure is not one constant height shift; the cause is open. It does not touch the lift's peak (the dip).
- **The stairs miss R1 as written** (one global shift, the plotted geometry): −6.66 vs −6.05 (+10.1 %) and +3.07 vs +2.56 (+19.8 %), with the wrong shape (the replay has a positive lobe at h = 0 that the figure lacks; its dip is at h ≈ 4.5 m, the figure's at 2.9 m). The shape is the replay's **shifted up by ≈ 1.45 m in the person's height**, the same width, the same +2.5 rad lobe. That reads as the person's centre of mass being above the plotted step height. **The fit S12 §9 licenses (D alone, "fitted once") does not meet R1:** with D from 1.5 to 2.5 m and a time shift scanned over ±1.5 s the relative misfit is 0.19–0.25 for every D (best D 1.8 m, 0.19), the best shift sits on the scan boundary, and the dip lands at 29.0 s against the figure's 25.5 s (`replay_diagnose.out.txt`). **R1 for the stairs is therefore missed under the licensed one-parameter fit.** Adding a **second parameter, beyond that licence and a physical hypothesis not shown independently (the owner to confirm)**, z₀, the body's height above the plotted step, with the shift held at 0, gives **D = 1.60 m, z₀ = 1.25 m** (neighbours: D 1.5 / 1.7 miss by 1.7× / 1.3× in misfit; z₀ 1.5 equals 1.25; z₀ 1.0 is 4× worse), misfit 1.3 % of the curve's squared norm, extremes **−6.061 (+0.3 %) and +2.346 (−7.2 %)**: **R1 met only with the unlicensed second parameter**. The fit is recorded, not tuned to a gate; the positive lobe is still −7.2 %. The grid steps are 0.1 m and 0.25 m, so 1.6 ± 0.1 m and 1.25 ± 0.25 m are grid statements, not error estimates (z₀ = 1.5 fits as well as 1.25). The lift's plateaus point the same way (below).
- **R3, the brief's own stairs, missed:** D = 2.5 m with a 15 m climb gives **−3.17 rad, 47.7 % short**. S12's 2.5 m is not the paper's; the figure reads 1.5 m (plotted) and 1.6 m (fitted).
- **R4, the rodents, missed:** at h = −15 m and the figure's own D(t) the engine gives 39–60 µrad (means 42.6–54.0), **1.2–1.4× the figure's** 28–46. A depth of **h ≈ −18 m** reproduces rat 0's mean (40.7 vs 39.4). Not resolved: the paper's "h = −15 m" may be measured from another reference than the lower launch point, or its rodents sit a few metres lower than labelled. The control holds: a rodent over a **centred** patch (D = 0, 3, 7 m) reads 111, 103, 75 µrad, outside the figure's band, and masks 99 % of a night (§3.4): **the paper's rodents are not over a patch centred under the tower** (D ≈ 10 m throughout the figure).

### 2.4 Eq. 13 against the flight, and what it does to C1

[`eq13_check.py`](s12-the-site/eq13_check.py): a 1000 kg point mass at rest, h = 12 m. Flight / Eq. 13 = 1.0006 (D = 800 m), **1.0024 (400 m)**, 1.0098 (200), 1.040 (100), 1.174 (50). Reading Eq. 13 at h − 2.169 m (`flight.effective_height`, the arms' mean height) gives 1.0011 at 400 m, still above 10⁻³. And the flight phase at h = 12 m changes sign at **D = 9.59 m**, not √2 h = 16.97 m, with **no sign change between 10 and 30 m**; at large h the crossing is √2 h − 6.67 m (h = 400 m: 559.0 against 565.7). The paper says as much (the sign change "at D ∼ h"). **C1 as written** ("D = 400 m within 10⁻³"; "the sign change at √2 h = 17.0 m found by sweeping 10–30 m within 0.1 m") **would fail on both counts.** Suggest to the S12-07 builder, for the owner to confirm: D ≥ 1,000 m (or h shifted by the effective height and a tolerance of 3×10⁻³), and the sign change checked against the flight's own `flight` value at h = 12 m (9.6 m) with Eq. 13's √2 h shown as the far-field limit at h ≥ 400 m only. The sign convention needs no flip: the flight and Eq. 13 agree in sign.

### 2.5 What O2's bands become (the tightening the brief allows)

O2 allows each band to become ±15 % of the digitised extreme "if [P] digitises Fig. 3 to better than 5 %", written here before the builder measures. At the **figure's masses**, peak |ΔΦ| of the continuous curve over a 0.25 s launch grid:

| Population | Figure's mass | Digitised peak | New band (±15 %) | Inside the brief's band? | At the brief's mass (linear in M, exact) |
|---|---|---|---|---|---|
| Stairs | 100 kg | 6.064 rad (0.4 %) | **[5.15, 6.97] rad** | [1, 12] ✓ | 75 kg: [3.87, 5.23] |
| Lift | 1000 kg | 1.3615 rad (2.5 %) | **[1.157, 1.566] rad** | [0.5, 3] ✓ | 1500 kg: [1.74, 2.35] |
| Foyer | 100 kg | 0.2071 rad (0.4 %) | **[0.176, 0.238] rad** | [0.05, 0.6] ✓ | 75 kg: [0.132, 0.178] |
| Car | 1000 kg | 0.1049 rad (1.5 %) | **[0.0891, 0.1206] rad** | [0.02, 0.3] ✓ | 3 t: [0.267, 0.362] |
| Rodents | 0.25 kg | per-member mean 37 µrad (calibration ±11 %) | **not tightened**: stays [20, 100] µrad | — | — |

Notes for the builder: (a) **C3 should use the figure's masses** (100, 1000, 100, 1000 kg, 0.25 kg) so that the bands apply as written; at the brief's 3 t the car's peak is 0.315 rad, **above the brief's own band top of 0.30**. (b) The rodents' statistic is *one member's own mean Δφ while present* (28–46 µrad, mean 37), not an rms over a night and not the sum of five: the "O(50) µrad ripples" of §III A are the five curves' common level, and the ripples themselves are 7–14 µrad peak to peak. The brief's default ("the rms over a night") is replaced by that. The band is not tightened because the calibration is label-based (±11 %) and the engine reads 1.34× the figure at h = −15 m (§2.3): expect the brief's geometry to read about 50 µrad against the figure's 37, inside [20, 100]. (c) The lift's peak is the dip, not either resting level.

---

## 3. The masked fraction

### 3.1 What the paper counts

§IV C and Fig. 6: "The masks have reduced the number of points in the raw time series and therefore the effective integration time by **16.3 %**" for the upper panel, which is **an eight-hour nighttime window each day for a year, anthropogenic noise only**; the lower panel (rodents added) "**45.7 %** of the points are masked". §IV D: "masking about 45 % of the time series instead of 16 % reduces the sensitivity by a factor of 1.2" (check: (0.837/0.543)^½ = 1.24). The "night running alone costs ~30 %" of the brief is a different quantity: 8 h of data in place of 24 h (3^¼ = 1.32), not a masked fraction. **No daytime masked fraction is published**; the day series of Fig. 4 and the example of Fig. 5 (a 2 h stretch with about half its shots masked by eye) are illustrations.

### 3.2 The rule's threshold, in closed form and by simulation (F1–F3, M1)

For white noise of σ and N = 101 the rolling σ has mean 0.9956 σ and standard deviation 0.0705 σ (simulated, 400,000 shots), so the threshold is **1.348 σ** (closed form σ(1 + 5/√(2(N−1))) = 1.354 σ; 0.4 % apart). The rule is therefore a **1.35 σ test on the window's standard deviation**: a window is masked once the transient adds variance of 0.82 σ² or more. [`fig5_threshold.py`](s12-the-site/fig5_threshold.py) measures Fig. 5's transient-threshold line against the panel's decade ticks (the figure is raster): **9.43×10⁻⁵ rad** (ticks uniform to 0.0025 decade), so the paper's σ is **70.0 µrad** (−1.0 % from 1×10⁻⁴/√2 = 70.7 µrad); 250 µrad would put the line 3.6× higher. The quiet floor of the plotted rolling σ is 7.5×10⁻⁵ rad (marker-thickness biased). **F1, F2, F3 met.** Noise alone (M1): masked 0.0000 % at both 70.7 and 250 µrad (≤ 0.1 %); control at mean + 0 σ masks 49.4 % (≥ 10 %). **M1 met.**

### 3.3 The night, reading A and reading B (M2, M3)

[`masking.py`](s12-the-site/masking.py): unit-mass templates of the walkers and the car from the flight integral at the figure's geometry (the stairs at the fit), the lift floor to floor (seven floors evenly spaced over 0–30 m, **D**), masses uniform in the paper's ranges, shots every 2 s, 14,400 shots a night, threshold from a second seed, 120 nights per cell:

| Night events | Foyer path / road | σ 70.7 µrad | σ 250 µrad | Outlier control (σ 70.7) |
|---|---|---|---|---|
| **A**: lift 1/h, 10 foyer + 10 cars in the night | 55 m / 600 m | **20.7 %** (sd 3.9, 13.2–32.8) | 20.3 % | 3.7 % |
| A | 20 m / 200 m | 19.1 % | 19.1 % | 1.6 % |
| A | 100 m / 600 m | 21.9 % | 21.1 % | 5.3 % |
| **B**: lift 1/h, 10 foyer + 10 cars **an hour** | 55 m / 600 m | **75.6 %** | 74.6 % | 25.6 % |
| B | 20 m / 200 m | 71.5 % | 71.4 % | 11.1 % |
| B | 100 m / 600 m | 78.3 % | 76.5 % | 35.5 % |

The paper's 16.3 % is one realisation of a stochastic night; reading A's 120 nights range from 12 to 35 % over the three geometries (13.2–32.8 % in the primary row), so 16.3 % is typical; its mean is 19–22 %, inside the band [11, 22] % that `CRITERIA.md` set for "consistent". **Reading B is not consistent** (71–78 %). The control rule, which masks only the shots that are themselves outliers (|x − window median| > 5σ), gives 1.6–5.3 % under A (the wording "below 5 %" is met at the primary geometry, 3.7 %, and missed at the longest foyer, 5.3 %; either way far from 16.3 %): **the paper's masks are windows**. **M2 (as reformulated: the night) and M3 (σ-insensitivity: 0.98) are met.** The pass mark for the measurement is the pre-written band [11, 22] % (all three geometries are inside it; 21.9 % is 0.1 under its top); the gate proposed for S12 itself in §9 is the wider [8.2, 32.6] % (×2 of 16.3). The longest paths (a foyer of 100 m, a road of 600 m) raise the fraction by about 1 point, so the path lengths, which the paper does not state, are not what decides the answer; the number of events and the 101-shot window are.

### 3.4 The day, the rodents, and one crossing (M4)

- **The paper's busy day window** (09:00–14:00, the five hours of Fig. 4, with the stated rates): the window rule masks **100.0 %** (sd 0). The brief's 16 h table at its own day totals: 99.9–100 %. S12's hand estimate "≈ 1 if a crossing masked its window" is **the actual outcome**; so a daytime M2 within [8, 32] % cannot hold, and the published number was never a daytime one.
- **One crossing** ([`masking_extent.py`](s12-the-site/masking_extent.py), one member alone, σ 70.7 µrad, threshold 95.4 µrad): foyer 75 kg masks **128 shots** (present 28), foyer 100 kg 128, car 1000 kg 115 (present 31), car 3 t 123, stairs 75 kg **131** (present 32); the farthest masked shot is 43–50 shots from the member's presence; with no member nothing is masked. S12's M3 ("no shot more than 120 shots from the member") holds with room.
- **Rodents** ([`masking_rodents.py`](s12-the-site/masking_rodents.py), indicative, no gate): added to reading A at night, a rodent present for a path and absent between (Poisson arrivals, 187.5 an hour, 96 s, five present on average) of 38 µrad each takes the fraction from 21.6 % to **52.6 %** (the paper: 16.3 → 45.7 %; the increments +31 and +29 points). Each rodent at the **centred-patch** level (100 µrad): **98.9 %**. Five rodents *always* present (their paths back to back, as 300 × 96 s = 8 h would have it): **no increase** (21.6 → 21.6 %), because only steps raise the rolling σ. **Indicative only; the path duration is not constrained.** At 30 s paths (five present on average) the fraction is 78.4 %, at 96 s 52.6 %, so the paper's 45.7 % lying near the 96 s case rests on one assumed number. There is also a tension: "~300 paths each per night" at 96 s fills the night exactly, which is the always-present case that adds nothing, against the paper's 16.3 → 45.7 %, so the paper's rodents are not back to back. A patch centred under the tower is wrong (§2.3). These runs used 40 nights per cell; the M2 runs used 120, not the 200 CRITERIA named (the result is not sensitive to it).

---

## 4. What the "~50 µrad" of the rodents is

In §III A: "the phase response of the small animal induces O(50) µrad 'ripples' in the time series … the total induced response is similar in magnitude to atom shot noise (O(250) µrad cf. Fig. 2)". Fig. 3's bottom panel shows **five curves, one per rodent**, each its own Δφ for a 0.25 kg mass at h = −15 m with D(t) of 8.9–11.9 m: levels 28–46 µrad (§2.2). So "~50 µrad" is **one rodent's own phase while present** (read generously: 28–46), not a sum (five would be 150–230 µrad), not an rms over a night, and not the ripple amplitude (7–14 µrad peak to peak). The paper's σ_shot is 70.7 µrad, so one rodent is 0.5 σ and the "similar in magnitude to atom shot noise" refers to a few of them together (§3.4: they matter through their *steps*).

---

## 5. The design report (TDR): the stairwell and the floors

All it gives (checked against its text, not a figure): the instrument is installed in the Beecroft building's stairwell, "descending from the ground floor atrium down to the underground laboratories"; floors named **G, B1, B2**; "the base of AION-10 will sit on the floor of the B2 level" (§4.1, p. 17); "the stairwell has a depth of around **15 m**" (§5.2, p. 36); "relatively new … designed to be vibrationally isolated from the outside environment" (§4.1); a **freight lift** reaches B2 (§4.2, p. 21: a module under 1.3 m can be taken to B2 in it). A vibration survey was made on the **B1 floor 14–20 June 2022 and B2 floor 7–14 May 2022** (Fig. 35–36, §5.2): **0.5–50 Hz only**, displacement RMS 33.1–40.8 nm; B1 is higher than B2. **Not in the TDR:** floor heights or slab thicknesses, the stair's position, the lift's speed or position, the foyer or road geometry, any rates, any shot noise (the paper's 10⁻⁴ rad/√Hz is the goal in the paper's ref. [35]), and any spectrum below 0.5 Hz. So S12's slabs at z = 5, 10, 15 m and their 1.2 m cut, the lift shaft at 10 m, the foyer at z = 12 m and the road at 20 m remain **D** (the paper gives D = 10 m for the lift, the foyer's 5 m and the road's 20 m as Fig. 3's panels, and h = 12 m for both foyer and car). The paper's lift goes **to h = 30 m** above the base; with the base about 15 m down (§5.2) that is about 15 m above ground, so the two sources are consistent, and S12's lift top of 15 m (the surface) is the brief's, not the figure's.

---

## 6. Peterson's noise models

[`peterson.py`](s12-the-site/peterson.py), from Tables 3 and 4 (pp. 33–34).

**Provenance.** Peterson, *Observations and modeling of seismic background noise*, USGS Open-File Report 93-322 (1993). Data: **75 stations** (Table 1: the global digital network of the Albuquerque Seismological Laboratory archive, from 1972, IRIS/IDA, IRIS/USGS, CDSN, DWWSSN, RSTN, TERRAscope, SRO/ASRO), vertical component, about 12,000 records reviewed and just under 2,000 retained, quiet spectra mostly from night-time records. PSDs from 8K-sample records, 12 overlapping segments (75 %), Hann-tapered, instrument response removed. The models are **graphically fitted straight-line segments to the lower and upper envelopes of the overlay of all spectra** (Fig. 13), "preserving the general structure … without excessive attention to the narrow peaks". The NLNM is "a hypothetical background spectrum that is unlikely to be duplicated at any single location on Earth"; the NHNM is a spectrum of *average* high background in the network (TOL, LZH, SBC, SPA, RPN, RAR are the main contributors), so noisier sites exist. Form: acceleration PSD in dB re 1 (m s⁻²)²/Hz = A + B log₁₀ P by period segment; displacement PSD = acceleration + 20 log₁₀(P²/4π²) (the tables' footer). Peterson himself says the NLNM "may need revision" at short periods and in the microseism band if mid-continent data lower it.

**Transcription check (P1 met).** The segments join to 0.013 dB (NLNM) and 0.009 dB (NHNM) (criterion 0.5 dB); the control (one slope ×1.01) breaks a join by 0.665 dB; NLNM at 5 s by hand −141.10 dB → −145.07 dB displacement → 5.58×10⁻⁸ m/√Hz, equal to the script's 5.582×10⁻⁸.

**The placeholder against them (P2, reported).** Taking the tabulated PSD as one-sided (Peterson's recipe is Bendat–Piersol, which is, but the report text read does not say so: **not verified**), the vertical displacement ASD at 0.2 Hz is **5.6×10⁻⁸ m/√Hz (NLNM) and 8.3×10⁻⁶ (NHNM)**; S12's placeholder peak 1×10⁻⁷ m/√Hz is **1.8× the NLNM and 0.012× the NHNM**. So "quiet" in §2.3 is right at the peak (between the floor of the Earth and 1 % of the average-noisy case). But the Gaussian placeholder is **below the NLNM at both skirts**: at 0.05 Hz 3×10⁻¹¹ against the NLNM's 2.2×10⁻⁸ and 1.2×10⁻⁶ (NHNM); at 1 Hz 2×10⁻¹² against 1.2×10⁻¹⁰ and 3.6×10⁻⁸. A real site cannot be lower than the NLNM, so the placeholder understates the 0.02–0.1 Hz band, which is exactly where it would matter for a long day-record (§7). When a `Table` spectrum is wanted before George has a site, the NLNM and NHNM curves above (the 11 and 21 segments, coefficients in `peterson.py`) are a sourced pair of brackets, with the caveat that they are all-wave station PSDs, not Rayleigh-only (an upper bound on the Rayleigh vertical term).

---

## 7. The ground field's statistics (G1–G4)

[`ground_stats.py`](s12-the-site/ground_stats.py): the field of S12 §2.3 as specified (N = 4,096 waves, frequencies uniform in N equal strata of 0.02–1 Hz, a_i = √(2 S(f_i) Δf), the placeholder spectrum with its 0.5 octave read as the standard deviation of the ASD in log₂ f, uniform phases), weighted by the flight's uniform-gradient transfer sinc²(πfT), T = 0.73 s, sampled at 43,200 shots; ten seeds; periodogram with a Hann window; the model is the folded integral ∫S H² df (frequencies above 0.25 Hz folded into 0–0.25). The direction and the delay across a baseline do not enter one point's series.

| Criterion | Measured (10 seeds) | |
|---|---|---|
| G1: band means within 0.8–1.25 of the model in six log bands over 0.02–0.25 Hz (905–7,421 bins each) | **0.964–1.061** | **met** |
| G2: realised variance within 10 % of the folded integral | **0.994–1.009** | **met** |
| G3: excess kurtosis in [−0.3, 0.3]; KS p > 0.01 in ≥ 9 of 10 | **−0.043 to +0.061**; 10 of 10 | **met** |
| G4: \|ρ(τ)\| ≤ 0.1 at every lag 1–23 h | model **0.112** worst (8 of 10 seeds ≤ 0.1); sample biased 0.101, sample unbiased **0.125** | **missed at N = 4,096** |
| Controls | spectrum ×1.5: band ratios 2.2–2.3 (fail G1 ✓); regular grid 1/3600 Hz (3,528 waves): ρ(3600 s) = **1.000** ✓; one wave: kurtosis −1.500 ✓ | held |

**G4.** The long-lag autocorrelation of a sum of random-frequency cosines is a random sum of size 1/√(2 N_eff) with N_eff = (Σa²)²/Σa⁴ (**730** of the 4,096: the Gaussian spectrum concentrates the power); over about 1,300 lags a minute apart the maximum is ≈ 4σ ≈ 0.10. The sweep, ten seeds, worst model |ρ| over 1–23 h: **N = 2,048: 0.154 (holds in 0 of 10); 4,096: 0.112 (8 of 10); 8,192: 0.069 (10 of 10); 16,384: 0.052 (10 of 10)**. A day at N = 16,384 is 7×10⁸ phases a tower (T2's 10 s ground share is tight at ~10 ns a `sin_cos_turns`); N = 8,192 is half that. **The criterion is missed as written and is not moved here.** Two options for the owner, each a question in `plan/PROGRESS.md`: raise the default N to 8,192 (cost ×2), or accept |ρ| ≤ 0.15 at N = 4,096. The stratified-random design itself is confirmed: the regular grid recurs exactly (ρ = 1.000) while the random one stays at the 1/√N_eff level, and G1–G3 hold with room.

**Not covered** (a quick measurement was not enough): the *sample* autocorrelation at lags near the day's length is itself noisy and biased low (the biased estimator is attenuated by (1 − τ/T)); G4 should say which estimator it uses. The test used the sinc² transfer, not the node-integrated flight; Z4 holds the two together.

---

## 8. The criteria, against what was measured (written before measuring: `CRITERIA.md`)

| ID | Result |
|---|---|
| D1 calibration, markers on the curve, control | **met** |
| D2 reading error < 1 % of each extreme | stairs, foyer met; **lift (2.5 %, 1.5 %) and car (1.5 %) flagged** (all < 5 %) |
| D3 trajectories piecewise linear at the stated speeds | **met** |
| R1 extremes within 10 %, one shift | lift, foyer, car **met**; **stairs missed** (+10.1 %, +19.8 %); met after the one allowed fit (D 1.6 m, z₀ 1.25 m): +0.3 %, −7.2 % |
| R2 signs | **met** |
| R3 the brief's stairs (D 2.5 m, climb 15 m) within 10 % of −6.06 | **missed**: −3.17 rad (−47.7 %) |
| R4 rodents in the figure's band | **missed**: 1.34× (h ≈ −18 m would match); the centred-patch control leaves the band ✓ |
| F1 threshold line within 10 % of 1×10⁻⁴ | **met** (9.43×10⁻⁵) |
| F2 implied σ = 70.7 µrad within 10 % | **met** (70.0 µrad); 250 µrad would be 3.6× off ✓ |
| F3 quiet floor 6.0–7.7×10⁻⁵ | **met** (7.5×10⁻⁵) |
| M1 noise masks ≤ 0.1 %; control ≥ 10 % | **met** (0.0000 %; 49.4 %) |
| M2 night fraction, reading A in [11, 22] %, B not; control < 5 % | A **met** (19.1–21.9 %), B **not consistent** ✓ (71–78 %); the control is 3.7 % (met) and 5.3 % at the longest foyer (missed by a hair) |
| M3 σ-insensitivity (≤ 1.3×) | **met** (0.98) |
| M4 a day, recorded | 100 % |
| G1, G2, G3 | **met** |
| **G4** | **missed at N = 4,096** (0.112 / 0.125); met at N = 8,192 |
| P1 transcription continuity ≤ 0.5 dB, control | **met** (0.013 dB; the control 0.665 dB) |
| P2 placeholder against NLNM/NHNM | reported (1.8× and 0.012×) |

---

## 9. Lines for the S12 builder (each to be confirmed by the owner where it changes a stated criterion)

1. **M2 → the night**: 8 h, stairs closed, lift 1/h, 10 foyer and 10 cars in the night; gate [8.2, 32.6] % (×2 of 16.3 %) on the mean over seeded nights; measured here 19–22 %. The daytime fraction is M4's recorded row (≈ 100 %). *This changes M2's stated criterion: the owner's word, written to `plan/PROGRESS.md`.*
2. **Night table (A2, §2.1)**: foyer and cars 10 **per night**, not an hour; the rest of the 24-entry tables are D (only 09–14 and the night lift are the paper's). The paper's low period 10–12:30 is the brief's "midday".
3. **Shot noise**: 70.7 µrad (P, derived from δφ and Δt); 250 as a sensitivity column; add 50 as the brief has.
4. **`SITE` geometry from Fig. 3**: lift 0 → 30 m at 2.5 m/s, D = 10 m; stairs walk-in 20 m at 1 m/s to D = 1.6 m (fitted; plotted 1.5), climb 10 m at 0.5 m/s with the body 1.25 m above the step (**fitted, a second parameter beyond S12 §9's licence: owner to confirm**), leave 22 m at 1 m/s (62 s in all); foyer h = 12 m, 5 m from the axis, path ≥ 55 m; car h = 12 m, 20 m from the axis, road ≥ ±300 m; rodents h = −15 m with **D ≈ 10 m, not a patch centred under the tower** (flag for George: the figure reads weaker than the label by 1.34×).
5. **C3/O2**: figure's masses; the bands of §2.5; the rodent statistic one member's mean Δφ; peaks read on a fine launch grid.
6. **C1**: D ≥ 1,000 m or the shifted-h form; the sign change at 9.6 m (h = 12 m) from the flight itself, √2 h − 6.7 m as the far-field limit.
7. **Z5/G4**: N = 8,192, or |ρ| ≤ 0.15; say which ACF estimator. A `Table` spectrum from NLNM/NHNM is a sourced alternative to the Gaussian placeholder.

---

## 10. What could not be verified, and questions

- **The paper's night length and clock hours**, the **lift's floor heights** (seven floors), the **foyer and road path lengths**, the **rodents' path duration and patch**: not stated (§3.3 shows the first three barely move the night fraction; the fourth decides the 45.7 %).
- **The paper's rodent depth**: the figure reads weaker than its label by 1.34×. Asking its authors would settle it; contacting anyone outside is the owner's decision, so it is only listed.
- **The lift's resting plateaus** in Fig. 3 match static heights of 1.73 and 31.84 m, not 0 and 30 m (§2.3); why the moving section does not share the offset is open.
- **Peterson's PSD normalisation** (one- or two-sided) is not on the pages read; the two-sided reading would divide the ASDs above by √2.
- **The 16.3 % is a single published realisation**; the paper's own night parameters ("up to ten") may mean fewer than ten; reading A with ten is the upper end.
- The oracle `carlton_fig3_replay` of `gradiometer-environment.md` §5.1 ("extremes within 10 %, read off the plot") can now be tightened to the digitised values of §2.2.
- Further questions: George's drawings (floor slabs, stair position); the real site's 0.02–1 Hz spectrum (a seismometer in B2); whether the foyer's "floors above the tower" population needs its own heights.

## Sources

- Carlton & McCabe, *From RATs to riches*, [arXiv:2308.10731](https://arxiv.org/abs/2308.10731) (read in full: §II–V, Figs. 2–6, eqs. 8–17).
- AION Collaboration, *AION-10: Technical Design Report*, [arXiv:2508.03491](https://arxiv.org/abs/2508.03491) (§4.1, §4.2, §5.2, Figs. 14, 35, 36).
- Peterson, *Observations and modeling of seismic background noise*, [USGS OFR 93-322](https://pubs.usgs.gov/of/1993/0322/ofr93-322.pdf) (1993): the Introduction, Table 1, Data Processing, Noise Models, Tables 3 and 4, Figs. 13–15.
- This repository: [`paper-flight-phase.md`](paper-flight-phase.md) and `paper-flight-phase/flight.py` (the integral), [`gradiometer-environment.md`](gradiometer-environment.md) §0–§5, [`s14-wider-world.md`](s14-wider-world.md) §2.4, [`gradar-inference.md`](gradar-inference.md) §6, `reference/milestones/M17-site-and-baseline.md`.
