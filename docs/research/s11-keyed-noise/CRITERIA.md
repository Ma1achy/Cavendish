# Criteria for the keyed-noise note, written before any number was measured

Committed before `scripts` were run (git history shows the order). A criterion that is missed is
recorded as missed in the note; none is moved. All sample sizes and seeds below are fixed here.

## C-G: generators (keys to words)

Candidates: S11's existing `cadence::keyed` (four SplitMix64/Stafford-13 rounds, one per key field),
Philox4x32-10, Threefry2x64-20, and stream splitting (one sequential SplitMix64 or xoshiro256** per
(seed, tower), seeded from an adjacent key).

- G1 known answers: Philox4x32-10 and Threefry2x64-20 reproduce the published Random123 known-answer
  vectors, else the generator is reported as "not verified" and takes no part in the comparison of
  quality.
- G2 avalanche: flipping any one bit of any one of the four key fields (256 bit positions in all)
  flips each output bit with probability 1/2 ± 5 standard errors, over 4,096 random keys per
  position (standard error √(1/4/4096) = 0.0078). Pass: every one of 256 × 64 cells inside the band
  (the false-failure probability of a good mixer is 16,384 × 5.7e-7 = 0.9 %; the seed is fixed).
- G3 structured keys: for each of five key lattices (shot 0…N−1; tower × shot; stream × shot;
  seed × shot with seed = 0…; the diagonal (s+i, shot−i)), 2²⁰ words: lag-1 Pearson correlation of the
  uniforms within ±4/√N, bit-frequency of each of 64 bits within 1/2 ± 4.5 SE, byte chi-square
  p > 1e-4, and the correlation between the lattice and its image under key-field exchange
  within ±4/√N.
- G4 control: a single-round mixer (`mix(seed ^ tower ^ shot)`, no field separation) and a linear key
  combiner (`seed + stream·C1 + tower·C2 + shot·C3`, no mixing at all) must each fail G2 or G3, and
  adjacent-seed xorshift64 streams (stream splitting by seed + 1) must fail the correlation test of
  streams against each other. If a control passes, the test is too weak and is reported so.
- G5 cost: ns per word on this machine, from a standalone `rustc -O` program, median of 5 runs of
  10⁸ words, recorded, not gated.

## C-N: Gaussians

- N1 portability: the sampler uses only + − × ÷ √, integer operations and constants; every function
  it calls is listed. `ln` and `exp` are written out the same way.
- N2 accuracy: over 2²⁰ uniform-spaced words plus the 2¹⁶ extremes at each end, the round trip
  Φ(z(p)) / p − 1 against a 60-digit Decimal Φ is ≤ 2e-15 in the lower tail (p < 0.5) and in the
  upper tail by symmetry; the portable `ln` is within 2 ulp of a 60-digit Decimal `ln` over 10⁵
  random arguments in [2⁻⁵³, 1) and the portable `exp` within 2 ulp over 10⁵ arguments in [−40, 0].
- N3 distribution: over 10⁶ keyed Gaussians, mean within 4 SE of 0, variance within 4 SE of 1, skew
  and excess kurtosis within 4 SE, the Anderson–Darling statistic of the probability-integral
  transforms below 3.857 (the 1 % point for a fully specified distribution, Stephens 1974; a correct
  generator fails it 1 % of the time, the seed is fixed); the largest |z| ≤ 8.4 (the quantile of 2⁻⁵³).
- N4 control: z drawn as the sum of 12 uniforms minus 6 (Irwin–Hall) fails the excess-kurtosis and
  tail arms; z from a table of only 4,096 quantiles fails AD.

## C-C: coloured noise by keyed bridge trees (the recommendation) and its competitors

- C1 conditional laws: for an Ornstein–Uhlenbeck (OU) process the bridge midpoint's mean and variance
  against the direct covariance computation (3 × 3 Gaussian conditioning, exact rationals through
  `fractions` is not possible with exp, so 60-digit Decimal) agree within 1e-12 relative, for d/τ over
  10⁻⁶…10.
- C2 random access: the value at any time is a pure function of the key and the time: the same
  64-bit patterns when evaluated (a) alone, (b) in an increasing sweep with ancestor caching,
  (c) in a decreasing sweep, (d) in a shuffled order, (e) from windows of 10 and of 10⁶ shots
  starting anywhere. Pass: every pattern equal.
- C3 covariance: over 20,000 seeds the sample covariance of an OU term at 12 lags from 0.1τ to 8τ,
  at 6 start phases (including across the first-level boundary, a mid-level boundary and the finest
  boundary), is within 4 SE (SE from the sample's own fourth moment) of σ²e^{−Δ/τ}, for the
  approximation error (root independence e^{−16}, leaf interpolation) stated first and checked to
  be below one third of the SE.
- C4 seam statistic: for a process built on blocks of length L (competitors) or on the root grid of
  the tree, the variance of x(t_b + δ) − x(t_b − δ) at the block boundary t_b, divided by the same
  quantity at 12 phases away from a boundary, with δ = 0.2 L/16, is within 4 SE of 1 over 20,000
  seeds. Controls: independent blocks (ratio far from 1: no covariance across the join), and
  variance-preserving cross-fade (ratio different from 1 by the analytic cos factor). If the
  Welch PSD of a competitor passes N3's rule while its seam statistic fails, the case for a seam
  statistic is made; otherwise this is stated.
- C5 spectrum: the measured Welch PSD (Hann, 50 % overlap, segments of 2¹² samples, 1 s cycle, 2²⁰
  samples, 20 log bins) of one realisation of each kind (white; 1/f over 6 decades by 2 and by 4
  terms per decade; random walk; a Lorentzian; a line on white) is within 3 SE of the closed-form
  PSD of the sampled model in every bin, where SE = PSD/√K_eff with K_eff the bin's number of
  independent estimates, K_eff measured on white noise (not taken from a formula). Reported also: the
  fraction of bins beyond 2 and 3 SE over 40 seeds (expected 4.6 % and 0.27 %), so that the
  family-wise false-failure probability of the 20-bin rule is measured.
- C6 target ripple: the model PSD of the term list against its power-law target over the band stays
  within ±0.15 dB at 4 terms per decade and within ±0.6 dB at 2 per decade (to be measured; the
  numbers are the budget, a miss is reported).
- C7 independence: two towers with distinct seeds: over 20 bins and 40 seeds the magnitude-squared
  coherence of every bin lies below the 1 − 0.001^(1/(K−1)) point of Beta(1, K − 1) (the null
  distribution), and the mean over bins is within 3 SE of 1/K. With a shared group of fraction f =
  0.3 and 0.7: the coherence magnitude |γ̂| in every bin within 3 SE of f, SE = (1 − f²)/√(2K) (Carter
  1973, large-K); the Fisher z-transform variance is measured in the script and replaces the
  formula if it differs by more than 10 %. Control: f = 0 gives the null result.
- C8 cost per shot, op-counted in Python and measured with a `rustc -O` program: the Gaussians drawn
  per shot per term for a 1.46 s cycle with jitter, over a sweep, recorded.

## C-R: report criteria

- R1 every number in the note is printed by a script in this directory; `run_all.sh` regenerates
  `results/*.txt`; the note quotes them.
- R2 where a source's equation or page could not be read, the note says so.

## Amendments (made before any script was run; pure-Python run time is the reason for each)

- A1 G3 on Philox4x32-10 and Threefry2x64-20 uses 2¹⁶ words per lattice (they carry BigCrush evidence
  of their own, Salmon et al. 2011 §2.2 and Table 2); `keyed` and the controls use 2²⁰.
- A2 C3 uses 4,000 seeds (SE from the sample's own fourth moment), not 20,000.
- A3 C5 in Python uses 2¹⁵ samples at a 1 s cycle, Welch segments of 2⁸ (Hann, 50 % overlap), 12 log
  bins from 4/(segment length) to Nyquist. The low-frequency end (below the segment's resolution) is
  checked by C3 (covariance at lags up to 8τ) and by the 2²⁰-sample Rust run in `lab.rs` (10/T_run
  to Nyquist, 20 bins), which uses the same arithmetic and is held to the Python values bit for bit
  at its first 10⁵ outputs (`07_cross_check.py`). The family-wise false-failure measurement uses
  24 seeds of the white kind (cheap) and the Rust run for the coloured kinds.
- A4 C7 coherence: 2¹⁵ samples, segments of 2⁸, 12 bins, 24 seeds per case.

## Added after the first run of 01 and 02 (NOT pre-registered; labelled so)

First-run findings that prompted these: (i) N2's round trip |Φ(z(p))/p − 1| ≤ 2e-15 is missed (2.6e-14
at p = 1.4e-16). The criterion was mis-specified: an error δz in z becomes a relative error |z|·δz in
p in the tail (dΦ/Φ = (φ(z)/Φ)·dz ≈ |z|·dz), so z accurate to AS241's own stated 1e-16 relative gives
p to about 7e-15 at z = 8.2. It is recorded as **missed as written**, not moved. (ii) The 4096-quantile
control passes AD (quantisation 1/8192 is below the sampling noise 1/√n of the AD test), and the
linear-combiner-plus-one-mix control passes G2 and G3. Both are reported as controls that the tests
cannot see. The arms below are added so that the failure of a *control* is not the only evidence.

- A5 (z-error) the relative error of z itself against a 90-digit Newton refinement of Φ, over the
  same p: reported next to the AS241 claim ("accurate to about 1 part in 10**16", statlib header). No
  pass mark is invented after the fact; it is compared with the stated claim.
- A6 (tail counts) over 10⁶ keyed Gaussians the counts of |z| > 4 and |z| > 5 (expected 63.3 and 0.57)
  within 4 Poisson SE; the table control must fail this arm.
- A7 (collision witness) the linear-plus-one-mix control collides on a constructed pair of keys
  ((s, t) and (s − C2, t + 1)); `keyed` is shown collision-free on that pair by the bijection-per-field
  argument and by a scan of 2²⁰ keys with distinct low fields for repeated words.
- A8 (GF(2) linearity) xorshift64 streams from seeds 1, 2, 3 satisfy out₃ = out₁ ⊕ out₂ at every
  position (the defect of seeding a linear generator with adjacent integers).
- A9 C1's range is d/τ ∈ [2⁻¹⁰, 32] (the leaf is at d/τ = 2⁻¹⁰ for leaf/τ = 1/512; a smaller ratio is
  never built), and N2's reference samples are 3,000 p values and 2,000 arguments of ln and exp (the
  90-digit series in `decimal` is slow).
- A10 (written before 04 was run) C7's "every bin below the 0.1 % point of Beta(1, K − 1)" is mis-specified
  for the same reason as N3's family-wise rule: over 12 log bins × 24 seeds a correct generator
  breaks it with probability 1 − 0.999^288 = 25 %. Replaced before measuring by the log-bin
  statistic z_b = (mean over the bin of |γ̂| − mean of the same statistic over 40 replicates of
  white pairs built with the same fraction) / (their standard deviation), all 12 |z_b| < 3, which is
  also the PSD test's form. The 40 replicates give the measured null mean and spread, so K_eff is
  measured, not taken from a formula (as C5 requires). The same applies to C5's 12 bins × 24 seeds:
  a correct generator breaks "every bin within 3 SE" in 12 × 0.0027 = 3.2 % of realisations (the S11
  brief's N3 has 20 bins: 5.3 %), reported as measured.
- A11 (written after the first C7 run, before the second; the first run is kept in the results and
  the note). First run: with a shared OU term (τ = 20 s) and the towers staggered by a quarter cycle, |γ̂|
  agreed with the white-pair null for f = 0 and in the bins below 0.1 Hz for f = 0.3 and 0.7, and fell
  below it above 0.1 Hz (−13 and −56 SE in the top bin). That null was the wrong comparison: a delay δ
  between two *sampled* copies of one coloured process rotates the aliased copies of the spectrum
  by e^{−2πi nδ/T}, which lowers |γ| near Nyquist by an amount the model predicts:
  γ(f) = f·|Σₙ S(f + n/T) e^{−2πi(f + n/T)δ}| / Σₙ S(f + n/T), S the continuous PSD of the shared term.
  Second criterion (C7b): for f ∈ {0.3, 0.7} and δ ∈ {0, T/4}, 24 replicates (distinct keys) each,
  per log bin z_b = (mean over replicates of the bin-mean |γ̂| − the bin-mean of γ(f_k)) / (SD over
  replicates / √24), all 48 cells |z| < 3.5 (family-wise false failure 2.2 %). The replicates' own
  spread is the SE, so nothing about K_eff is assumed. Control: the f = 0.7 data against γ(f) for
  f = 0.3 must fail.

## Outcome log (added at the end; nothing above was edited after its first commit except where labelled)

- A3 was carried out as: Python at 2¹⁵ samples for every kind (24 seeds white, 6 each coloured), and a Rust run at 2²⁰ shots
  (`lab.rs psd`, segments 2¹⁷, 20 bins from 7.8×10⁻⁶ Hz, 40 calibration seeds, 100 test seeds) with the same arithmetic as
  the Python reference, **held to it bit for bit over 10⁵ words, 10⁵ Gaussians and 24,000 tree values** (FNV-1a digests,
  `07_cross_check.py`) and by SHA-256 fixtures (`09_fixture.py`). A3 promised exactly this.
- N2 (round trip) missed as written; C6 at 4 terms per decade and margin 1 decade missed (0.211 dB against 0.15); C4's
  seam statistic did not discriminate the block competitors; the first C7 was the wrong comparison and was replaced (A11); the 20-bin
  3-SE rule's family-wise rate is 6–18 % on this evidence. These are in the note's §7, not hidden here.
- Not run: the wasm digest (no wasm toolchain in this session); a Hann-windowed model for the lowest bins; the ziggurat.
