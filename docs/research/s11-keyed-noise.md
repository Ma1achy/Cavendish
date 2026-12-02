# S11 note [N]: keyed noise with random access (TASK-S11-10)

Researcher note for TASK-S11-08, 2 Dec 2026, branch `research/s11-keyed-noise`. Governs: `docs/slices/S11.md`
(§2 "Noise", rows N1–N7, X7, T2), `docs/slices/S29.md` (§2 `Time`, `TowerClock`, portable trig). Every
number below is printed by a script in `docs/research/s11-keyed-noise/` (standard-library Python 3.13;
`lab.rs` is a dependency-free Rust program for the cross-check, the cost and the 10⁶-shot spectra;
`run_all.sh` regenerates `results/`). The pass criteria were written and committed **before** anything was
measured (`CRITERIA.md`; git history shows the order). Amendments and post-hoc additions are labelled in
that file and again here. Misses are reported as misses.

## 0. Recommendation

1. **Keys → words: keep `cadence::keyed`** (four SplitMix64 rounds, one per key field). It is already the
   repository's rule (S2 §2.4), is the cheapest candidate (1.4 ns), passes the avalanche and lattice tests, and is
   itself counter-based: a stream split by jump-ahead is the same function. Philox4x32-10 (4.7 ns) and
   Threefry2x64-20 (16.8 ns) were checked against the Random123 known answers and pass the same tests; they buy
   published BigCrush evidence, not a measurable difference here. Stateful stream splitting is rejected: no
   random access, and adjacent-integer seeding of a linear generator is a documented defect (§2).
2. **Gaussian: one keyed word → Wichura's AS241 PPND16** on 52 bits, with a portable `ln` and `exp` written in
   + − × ÷ √ and bit casts (13 ns; 1.8 ulp and 0.9 ulp). One word → one Gaussian, monotone, no rejection loop, so
   a Gaussian has a key. Box–Muller (39 ns even with libm trig) and the ziggurat (rejection, tables, a
   variable number of words per Gaussian) lose on simplicity and keying for a gain the tree does not need (§3).
3. **White noise**: `σ · z(keyed(seed, STREAM_NOISE_WHITE, tower, shot))`.
4. **Coloured noise: a keyed bridge tree per Ornstein–Uhlenbeck (OU) term**, evaluated at each shot's
   readout `Time`. A 1/f^α term is a sum of log-spaced OU terms with weights σᵢ² ∝ τᵢ^(α−1) (§4.3); a random walk
   is one Wiener tree; the shared laser term is the same tree keyed by the group instead of the tower. The
   noise is a *pure function of (key, time)*: there are no blocks, hence no joins, and a window at year 29 is
   the same bits as the same shots in a longer window. Cost is 0.2 µs per term and shot (§4.5).
5. **A finding that changes the design**: a piecewise-linear leaf grid biases the *sampled* PSD near Nyquist by
   ≈ 0.65 h/T (h leaf spacing, T cycle), 2 % for a lone Lorentzian with τ = 20 s at h = τ/256, ten standard
   errors at 10⁶ shots. The leaf spacing must therefore be set by the cycle, **h ≤ 10⁻³ T/0.65, a power of two
   (2⁻⁹ s at T = 1.46 s)**, not by τ (§4.4).
6. **Σ for the likelihood** is exactly Σᵢ σᵢ² e^(−|Δt|/τᵢ) + white, dense for a window of ≲ 10³ shots and by a
   Kalman innovations form, O(N m²), beyond; the generator and the likelihood share one term list (§4.6).
7. **Tests** (§6): bit-identity by five access routes and against a Python fixture; covariance at lags to 8τ
   across every boundary level; the PSD against the closed-form sampled model, with the standard error
   *measured*; coherence against the aliased closed form; a control arm for each.
8. **Calls and misses to look at** (§8): N2's round-trip criterion was mis-specified and is recorded as missed;
   two controls (4096-quantile table; linear combiner with one mix) are not caught by the generic tests;
   the per-bin 3-SE rule of S11's N3 fails a correct generator 6–18 % of runs on this evidence; T2 holds for white noise
   only; S11 §2's "σ per shot = white/√cycle" disagrees by √2 with [B]; the AS241 licence is unchecked.

## 1. What is asked, and what the repository already fixes

- `cadence::keyed(seed, stream, tower, shot) -> u64`: four `mix` rounds (Stafford variant 13), one per field,
  integer only, so platform-independent. `STREAM_JITTER = 1`, `STREAM_LOSS = 2` exist; noise adds streams.
  Jitter is keyed by `(seed, shot)`, loss by `(seed, tower, shot)`.
- S29: `Time { span: i64, offset: f64 }`, `SPAN = 2²⁰ s`; shot indices are global `u64` per tower; long runs are read
  in windows; every result must be the same bits on any thread count and in wasm; `sin_cos_turns` is portable;
  the kernels' `ln` and `atan2` stay libm and "a portable `ln` goes to IDEAS" (S29 §6).
- S11 §2: per tower `white` (rad/√Hz), `colour: [Psd]`, `shared`, `drift`; coloured terms "evaluated at the
  shot's readout `Time`" with "random access"; N1–N5 fix the criteria; X7 `MAX_NOISE_TERMS` 16; N3 is a Welch
  test at 10⁶ shots; T2 asks ≥ 10⁵ windows/s into Python "with noise at batch time".

Requirements this note derives from those: (a) any shot's noise is a function of its key and readout time only;
(b) the same bits on 1, 2, 8 threads and in the page (so + − × ÷ √ and integers only: no libm); (c) exact Gaussian
marginals; (d) white, 1/f^α with 0 < α < 2, a random walk, a Lorentzian, a term shared by a group; (e) towers
independent except for the shared term; (f) an error bound for every approximation; (g) a cost small against
the read (T1: ≈ 310 µs per shot all told).

## 2. Keys to words: counter-based generators against stream splitting

| candidate | random access | evidence | cost (this machine) | verdict |
|---|---|---|---|---|
| `keyed`: SplitMix `mix` per key field | yes, a function | G2 avalanche 16,384 cells, worst 3.78 SE; G3 five lattices pass; no repeats in 2²⁰ keys | 1.39 ns | **keep** |
| Philox4x32-10 (key = seed, counter = shot, tower, stream) | yes | known answers pass; G2, G3 pass; BigCrush: Salmon et al. 2011, p. 1 and Table 2 p. 8 | 4.74 ns | sound; not needed |
| Threefry2x64-20 | yes | same | 16.78 ns | sound; 12× dearer |
| stream splitting (one stateful generator per (seed, tower), seeded from a key) | only by jump-ahead | see below | – | reject |

Measured (`results/01_generators.txt`, `08_bench.txt`; 4-core Xeon 2.1 GHz, `rustc -O`, best of 5, 10⁸ calls):

- **G1 known answers.** The three Random123 vectors for each of Philox4x32-10 and Threefry2x64-20 reproduce
  (`tests/kat_vectors`, `random123` repository) – so those two are correct implementations.
- **G2/G3 pass for the candidates.** Worst avalanche cell 3.78 SE for `keyed` (criterion 5 SE; 16,384 cells,
  none beyond); all five lattices (shot, tower×shot, stream×shot, seed×shot, the diagonal (s+i, shot−i)) have
  lag-1 ∣z∣ ≤ 1.8, worst bit-frequency 2.7 SE, byte χ² ∣z∣ ≤ 1.9, and key-field exchange z = 0.36 (N = 2²⁰).
- **The controls are only partly caught, and this is reported as a weakness of the tests.** The unmixed linear
  combiner fails everything (bit frequency 16–1024 SE). The xor-of-fields single mix passes the avalanche test but
  fails every lattice involving two fields (lag-1 z −25, key-field exchange z +256). **The linear combiner followed
  by one mix passes G2 and G3** (exchange z = +3.87, under the 4 SE line) although it collides on a
  constructed pair of keys, `(seed, tower)` and `(seed − C₂, tower + 1)` (A7: `True`). Generic statistics cannot see
  that: the case for `keyed` is **structural** – each field passes through its own bijective round, so one changed
  field never collides, and a collision of two changed fields has probability 2⁻⁶⁴ per pair (2²⁰ keys: 0 repeats,
  expectation 3×10⁻⁸). The note keeps that argument and the witness test, not a statistical claim.
- **Stream splitting.** SplitMix64 and PCG-type generators *are* counter-based under another name:
  `stream[k] = mix(seed + (k+1)·γ)` (checked, 1000 values) and an LCG advances by `k` steps in `log₂ k` squarings
  (Brown 1994; 30 steps for 10⁹; checked against 1000 single steps). xoshiro/Mersenne-type generators jump only by fixed
  distances (xoshiro256**: 2¹²⁸ and 2¹⁹², from memory of its reference code) or by a GF(2) matrix power. The defect to avoid is seeding streams
  from adjacent integers: for xorshift64 the streams of seeds 1, 2, 3 satisfy `out₃ = out₁ ⊕ out₂` at 64 of 64
  positions (A8), and the correlation test over 64 outputs sees nothing (worst z 2.7), so such a defect hides
  from a statistical test and has to be excluded by construction (Matsumoto et al. 2007, cited in Salmon et al.
  2011, ref. [30]; not read). Random access with a stateful generator means "advance to shot k" per window, which is the
  control N1 forbids when done by restarting (control: windows starting at 0 and at 50 disagree for shot 100,
  `results/03_bridge.txt` C2).
- **Not verified**: Steele–Lea–Flood 2014 (SplitMix), Stafford's mixer note; the quality of `mix` is
  taken from the tests above, not from the literature. Salmon et al. is the source for Philox/Threefry only.
- **Layout of keys for noise.** `stream` carries the *kind and term* (`STREAM_NOISE_WHITE = 16`;
  `STREAM_NOISE_TREE + (term << 8)`, `STREAM_NOISE_TREE = 17`), `tower` the tower (or the group, §4.7), `shot` the
  shot (white) or `(level << 56) | zigzag(parent index)` (tree). Injective as long as level < 256 and |index| < 2⁵⁵.

## 3. Gaussians, exactly and portably

- **Method.** Take the top 52 bits `m` of the keyed word, `p = (m + ½)/2⁵²` (exact in a double, never 0 or 1),
  and return Wichura's PPND16 (AS241, *Applied Statistics* 37(3):477–484; coefficients and header "accurate to
  about 1 part in 10**16" read from statlib file 241, which is what `common.py` and `lab.rs` use): a rational function
  of `q = p − ½` for |q| ≤ 0.425 (95 % of draws), otherwise of `√(−ln min(p, 1−p))`. Needs one `ln` and one `√` in
  the tails. The largest ∣z∣ is 8.2095 (word 0 / 2⁶⁴ − 1; symmetric), the quantile of 2⁻⁵³.
- **Portable `ln` and `exp`.** `ln`: mantissa `m ∈ [√½, √2)`, `s = (m−1)/(m+1)`, atanh series to s²⁵; `exp`:
  `k ln 2` reduction with a split `ln 2` and a degree-15 Taylor sum. Both + − × ÷ and bit casts. Against 90-digit
  `decimal`: `ln` 1.81 ulp (2000 arguments in [2⁻⁵³, 1)), `exp` 0.87 ulp ([−40, 0]) (criterion ≤ 2 ulp, met).
  Against `statistics.NormalDist.inv_cdf` (libm `log`) the portable quantile differs by ≤ 6.4×10⁻¹⁶ relative.
  S29 deferred a portable `ln` to IDEAS "unless needed"; **it is needed here** (~60 lines, `cav_core::portable`).
- **Accuracy.** Criterion N2 as written, |Φ(z(p))/p − 1| ≤ 2×10⁻¹⁵, is **missed (2.6×10⁻¹⁴ at p = 1.4×10⁻¹⁶)**.
  The criterion was mis-specified: an error δz is amplified by ∣z∣ in the tail probability (dΦ/Φ ≈ ∣z∣ dz), so a
  quantile good to 10⁻¹⁶ relative gives p to ~7×10⁻¹⁵ at z = 8.2. Measured on the quantity itself (A5, not
  pre-registered): relative error of z against a Newton-refined 90-digit quantile, worst **5.4×10⁻¹⁶** over 1200
  p – about 2 ulp, against the "about 1 part in 10¹⁶" of AS241's header. The miss does not matter physically: it is a
  relative error of 10⁻¹⁴ in a tail of probability 10⁻¹⁶.
- **Distribution (10⁶ keyed Gaussians).** mean z −0.31, variance z +1.06, skew z −1.07, excess kurtosis z −0.65, AD
  0.41 (< 3.857; a simulation of A² under H₀ gives 99 % point 3.69 ± 0.15, `results/10_ad_null.txt`), max ∣z∣ 4.73;
  tails ∣z∣ > 4: 48 (expected 63.3, z −1.9), > 5: 0 (0.57). Controls: the sum of 12 uniforms fails (excess kurtosis
  z −10.4, AD 4.9). **The 4096-quantile table passes AD (0.59)** – its quantisation (1/8192) is below the AD test's
  resolution at this n – and is caught only by the tail count (A6, added after the first run: 0 events of ∣z∣ > 4
  against 63.3 expected, z −7.96). Keep a tail-count arm in the builder's test.
- **Alternatives.** *Box–Muller* needs `ln`, `√` and a portable sin/cos (S29's `sin_cos_turns`, cost unknown here);
  with libm trig as a *lower bound* it costs 39 ns per Gaussian against 13 ns; it also takes two words per pair, so
  a Gaussian's key is a pair. *Ziggurat* (Marsaglia & Tsang 2000, abstract and §2: 99 % of draws from one table
  look-up; the normal tail by Marsaglia's method with two logarithms) is the fastest family (they give 15 M/s on a 400 MHz PC, not
  comparable with the figures here and not re-measured), but consumes a variable number of words (rejection), needs
  tables whose constants must be generated and frozen, and the tail still needs `ln`. At 13 ns the Gaussian is the
  dominant cost inside a tree node (keyed word 1.4 ns); if the builder measures that noise is too dear, the ziggurat is the lever,
  with a sub-index in the key for rejection retries. Not needed now.
- **Licence.** AS241 is *Applied Statistics* algorithm 241 distributed through statlib; R and CPython use it.
  I did not establish its licence terms. CLAUDE.md lists licences as an owner question: see §8.

## 4. Coloured noise at any time

### 4.1 Candidates

| method | random access? | exact marginals? | error at a join / a window start | cost per shot |
|---|---|---|---|---|
| FFT-synthesised blocks, independent (Timmer–König) | by block | Gaussian | no covariance across the join; no power below 1/L | O(log L) amortised |
| the same with variance-preserving cross-fade | by block pair | Gaussian | covariance at lag Δ is multiplied by cos(πΔ/(2 hop)) in the fade; still no power below 1/L | same |
| fractional differencing (Kasdin) as an FIR on keyed white | yes (a function of W keyed draws) | Gaussian | truncation: no memory beyond W taps | W Gaussians |
| random-frequency spectral sum (Shinozuka–Deodatis) through `time::turns` | yes | Gaussian if amplitudes are keyed Gaussians | none, but a *line* spectrum of M lines | M sin/cos |
| **keyed bridge tree per OU term** | **yes, a function of (key, t)** | **Gaussian, exact conditional laws** | **none by construction; two bounded approximations (§4.4)** | **~10 Gaussians per term** |

What each leaves, with numbers (`results/05_competitors.txt`):

- **Independent TK blocks** (L = 256, a 1/f target): the Welch PSD from segments of 2048 relative to the ideal
  1/f is 0.029, 0.149, 0.613 in the three octaves below 1/L = 0.0039, then 1.00 above. The seam statistic
  (increment variance across a boundary over inside a block, δ = L/16) was 1.105 ± 0.042, z = +2.5: the
  *pre-registered seam statistic did not catch the joins at 4 SE*; the spectral test did, because a block method cannot make
  power below its own length. Cross-fade: seam statistic 0.991 ± 0.052 at δ = hop/16 and, in a sweep added after
  seeing that (δ up to hop/2), no ∣z∣ above 1.2; Welch LF ratios 0.053, 0.166, 0.557 as for independent blocks.
  So, **contrary to my expectation, the data here do not show a join invisible to a Welch test but visible to a seam test**; the
  cross-fade's covariance factor cos(Δθ) is 0.981 at the fade centre for lag 2δ and cannot be seen at 1500
  seeds. What they show is that *any* block method truncates the spectrum below 1/L, and a decades-long
  1/f has its power there. Rejected for this reason alone.
- **Kasdin's FIR** (`h₀ = 1`, `h_k = h_{k−1}(k − 1 + α/2)/k`, the binomial series of (1−z⁻¹)^(−α/2) – checked
  by me, Kasdin 1995 not read): |H_W|² over the ideal at α = 1 is 0.77 at f = 1/(10W), 0.71 at 1/W and still 0.90 at 10/W
  for W = 4096; the table stops at fW = 10 and is not monotone, so any extrapolation is a guess: if the tail error falls like (fW)^(−1/2) (h_k ~ k^(−1/2); assumed, not
  measured beyond fW = 10), 1 % needs fW ≈ 10³, i.e. W ≈ 7×10⁶ taps per shot for f_low = 10⁻⁴ Hz at a 1.46 s cycle. Reject.
- **Random-frequency sums**: continuous-looking in a Welch segment of L s up to f_max needs M ≥ 20 f_max L
  lines (4,000 for 0.2 Hz and 10³ s, 400,000 for 10⁵ s), each a sin/cos per shot (S29's `sin_cos_turns`; cost not
  yet measured), against ~10 Gaussians per OU term. The lines are exactly periodic: a window longer than 1/Δf resolves them.
  Reject for the fast band; viable for a few slow lines (the `Line` kind).

### 4.2 The bridge tree

For an OU process x with covariance σ² e^(−|Δ|/τ) (Rasmussen & Williams 2006, §4.2.1, pp. 85–86: the exponential
covariance is the OU process) put nodes on dyadic grids of spacing D₀/2ʲ, j = 0…J. Level 0 values are independent
N(0, σ²), keyed by their index. A node at level j is the midpoint of its parent interval, drawn from the exact
conditional law given the parent's two endpoints, which is Gaussian conditioning (R&W eq. A.6, p. 200) of a
3 × 3 covariance with a = e^(−d/τ), d the spacing of level j:

  mean = a/(1 + a²) · (x_left + x_right),  variance = σ² (1 − a²)/(1 + a²),

one keyed Gaussian per node (`gauss(keyed(seed, STREAM_NOISE_TREE + term·256, who, level·2⁵⁶ + zigzag(parent)))`).
The aᵢ come from one portable `exp` at the top, `a₀ = exp(−D₀/τ)`, and square roots down (`a_j = √a_(j−1)`,
IEEE-exact), so no libm. Evaluating at a time t descends J levels keeping the current interval's endpoints and
returns `(1−s)·left + s·right` on the leaf interval (s ∈ [0,1) exact: a power-of-two scaling). Consecutive
shots share their ancestors (an increasing sweep with an ancestor cache gives the bits of the cache-free
descent: 4.2×10⁶ values over 7 τ × 3 leaf ratios, 0 differences, `results/12_verify_sweep.txt`). The same code
with `a → 1` is the Brownian bridge (mean ½(x_a + x_b), variance q·d/2) for a Wiener term from W(0) = 0 on [−2⁴⁰, 2⁴⁰]
s, which covers `limits::DURATION` (10¹² s < 2⁴⁰ s).

Checks (`03_bridge.py`, `07_cross_check.py`): the coefficients match a 60-digit computation to 1.2×10⁻¹⁶
(mean) and 2.7×10⁻¹⁴ (variance, at d/τ = 2⁻¹⁰), over d/τ ∈ [2⁻¹⁰, 32] (criterion 10⁻¹²); the square-root chain 1.2×10⁻¹⁵;
**Python and Rust agree bit for bit** on `keyed`, `ln`, `exp`, the Gaussian and the tree values at t ≈ 12 s and t ≈ 9.15×10⁸ s
(29 years), 2000 + 2000 + 2000 + 2000 + 600 values, and FNV-1a digests over 10⁵ words, 10⁵ Gaussians and 20 000 + 2 000 + 2 000 tree values
(`results/07_cross_check.txt`). SHA-256 digests for a Rust test are in `results/09_fixture.txt`.

**Time handling.** The index of the leaf interval is an integer: with leaf spacing h = 2^m, `N = floor(t/h)` is
`(span << (20 − m)) + floor(offset/2ᵐ)` as `i128` for m ≤ 20, and `span >> (m − 20)` (corrected for a negative offset)
above; s is the remaining `offset/2ᵐ` fraction, exact; deeper levels are bit shifts of N. So the noise at `Time`
needs no `f64` seconds and has the full 2⁻³³ s resolution at any instant (the Python reference used `f64` seconds below
2⁵⁰ s and the Rust program agrees with it bit for bit; the integer route is for S29's `Time`, was not run here, and the builder's test must
check that it gives the same bits as the `f64` route wherever both are exact, and still the right bits at 10¹² s where `f64` seconds are not).

### 4.3 1/f^α, Lorentzians, the random walk, drifts

- **Sum of OU terms.** One-sided PSD of one term S(f) = 4σ²τ/(1 + (2πfτ)²) (rad²/Hz), which integrates to σ²
  (sampled closed form integrates to 13.974051 against Σσᵢ² = 13.974155 in `04_spectra.py`). With τᵢ = τ₀ rⁱ
  and **σᵢ² = c τᵢ^(α−1)** the sum, for small ln r, tends to
  (4c/ln r) · (2πf)^(−α) · ∫₀^∞ u^(α−1)/(1+u²) du, and the integral is (π/2)/sin(πα/2). Fixing the constant so that
  S(f) = A f^(−α) gives **c = A (2π)^α sin(πα/2) ln r / (2π)**, valid for 0 < α < 2 (α = 1 gives equal variances;
  Milotti 2002, §2 p. 3, has the superposition of relaxation processes; the general-α weights are derived here
  and verified by the ripple table below).
- **Band edges and ripple (C6).** Terms cover [f_low, f_high] extended by `margin` decades each side. For α = 1 and 4
  terms per decade the worst deviation from A/f over the band is 0.211 dB at a margin of 1 decade (**misses**
  the ±0.15 dB criterion), 0.066 dB at 1.5 and 0.021 at 2; at 2 terms per decade 0.150 dB at margin 1 (criterion ±0.6
  met). The *interior* ripple is negligible (0.0207 dB at 4 terms/decade, margin 1); the error is the band edge,
  and it decays as 10^(−margin·min(α, 2−α)) (measured: ×0.31 per half decade of margin at α = 1, ×0.55 at α = 0.5): at α = 0.5 or 1.5 and margin 2.5 the edge error is 0.19 dB, so
  **the margin must grow as α leaves 1** (`results/04_spectra.txt`, supplement). Terms faster than the cycle are only an aliasing
  floor: terms with τ ≤ T/8 (3 of the 18 terms at 2 per decade and margin 1.5, 1.46 s cycle) may be **merged into one white term** of the same
  sampled variance, error ≤ 2e^(−8) = 7×10⁻⁴ (derived, not run).
- **Random walk** (`exponent = 2`, no `f_low`): a Wiener tree of rate q (rad²/s), PSD 2q/(2πf)² one-sided; its sampled
  PSD is q T²/(2 sin²(πfT)) (checked, §6 C5).
- **Lorentzian**: one OU term. **Line**: a keyed phase, a deterministic sinusoid through `time::turns`; no tree.
- **Drift**: a `TimeFunction`, deterministic, not keyed.
- **Units.** [B] gives σ = 5×10⁻⁵ rad for 10⁻⁴ rad/√Hz at a 2 s cycle, i.e. **σ = ASD/√(2T)** (one-sided PSD, S₀/(2T)
  per sample). S11 §2 writes "σ per shot = white/√cycle", which is 1.41× larger. This note uses the one-sided
  convention above throughout; **the S11 line needs correcting** (§8).

### 4.4 Errors the tree leaves (all bounded, all tested)

1. **Root independence.** Roots D₀ apart are independent instead of correlated by e^(−D₀/τ). D₀ = 2ʳ with
   D₀/τ ∈ [16, 32): the error is ≤ e^(−16) = 1.1×10⁻⁷ in correlation (5.4×10⁻¹⁰ for τ = 3 s, D₀ = 64 s). It is not a seam: the root value is
   *shared* by the two intervals it bounds, so a pair straddling it has the exact joint law; C3 below tests exactly that.
2. **Leaf interpolation.** The process is the linear interpolant of the grid, so the variance deficit averaged
   over a leaf is (1 − ρ)/3 ≈ h/(3τ) (4.3×10⁻⁴ at h = τ/512, 0.027 of the standard error at 4000 seeds). **But the effect on the
   *sampled spectrum* near Nyquist is far larger than the variance suggests**, because the power removed is aliased
   power and the aliasing floor is itself small. Measured (`results/11_leaf.txt`, Lorentzian τ = 20 s, T = 1.46 s,
   bias of est/model − 1 in 0.75–1 × Nyquist): h = 0.25 s −10.9 %, 0.0625 s −2.8 %, 0.0156 s −0.72 %, 0.0039 s
   −0.22 %, 0.00098 s −0.10 %: **bias ≈ −0.65 h/T**. At full scale (`results/10_psd_fullscale.txt`, 10⁶ shots,
   h = τ/256 = 0.078 s) the top three bins have mean z −1.2, −3.2, **−10.6** (bin SE 0.2 %): bias −2.1 %, the Lorentzian fails.
   **Rule: the leaf spacing is h ≤ δ T_min/0.65, δ = 10⁻³, rounded down to a power of two (2⁻⁹ s at T = 1.46 s)
   for every term, whatever its τ.** With a leaf cap of 1.2 ms the same Lorentzian run passes with top-bin mean z −0.03 and −0.20
   (`results/10b_psd_fullscale_hmax.txt`). A sum of terms tolerates more (1/f, 2 terms per decade at h = τ/256:
   −0.1 to −0.2 % in the top bins), because the aliasing floor of a 1/f sum is dominated by its fast terms; the uniform rule is the
   safe one and the builder may measure a looser one.
3. **Nothing at a window start**: a window is a view; the first shot of a window and the shot before it are two
   evaluations of the same function.

### 4.5 Cost

Measured by `lab.rs bench` (one thread, 1.46 s cycle with ±0.1 s jitter, 2×10⁶ shots, increasing sweep with ancestor cache;
`results/08_bench.txt`): a term with τ = 1…10 s and leaf τ/256 costs 168–216 ns/shot (7.5–10.6 new Gaussians), τ = 100 s 110 ns, τ ≥ 10⁴ s ~30 ns.
**With the leaf cap every term costs like a fast one** (a shot lands in a new leaf-sized interval, about 10.5 new Gaussians).
Whole 1/f of 18 terms (2 per decade, margin 1.5 decades, band 10⁻⁶–0.3 Hz), measured by `lab.rs cost`
(`results/14_cost.txt`): **2.5 µs/shot with leaf τ/256, 5.6 µs/shot with the 2⁻⁹ s cap**; a 31-shot tower-window including
building its terms: 89 µs and **187 µs**. Merging the terms with τ ≤ T/8 into one white term (§4.3) removes 3 of those 18 terms,
about 17 % of the cost (derived from the term count, not re-run). **T2 consequence**: five towers of coloured noise at batch time cost ≈ 0.9 ms per
window, ≈ 1.1×10³ windows/s per thread, against T2's 10⁵. White noise is 31 × 5 × 13 ns ≈ 2 µs per window (5×10⁵/s).
**T2 must say "white noise at batch time"**, or coloured noise at batch time must come from a pool (§8). Against T1's ≈ 310 µs per shot all told,
5.6 µs per shot is 1.8 %.

### 4.6 Σ for the likelihood

The covariance of the generator at any shot times is exactly `Σ_ij = Σ_terms σ²e^(−|t_i−t_j|/τ) + w δ_ij` per tower and
`f` × (the same) between members of a group; for a window of N shots, dense Cholesky costs O(N³). Because each term is
a Markov process the sum is a **linear Gaussian state-space model of dimension m (number of terms)**, and the
whitened residual y'Σ⁻¹y and log det Σ come from a Kalman innovations pass, O(N m²), for *irregular* times too
(`06_sigma.py`: N = 30, 120, 300: the two agree to 8.5×10⁻¹⁶, 1.5×10⁻¹⁶, 0 relative in y'Σ⁻¹y and 1×10⁻¹⁴ in log det). Use the dense
form for N ≲ 10³ and the filter beyond; share one term-list type between `cav_sim::noise` and `cav_infer::likelihood`. Caveat: the
sampled covariance of the generator lags Σ's by about 0.65 h/T per term (§4.4), ≤ 10⁻³ relative for the leaf rule; that is the
bound to state in the Fisher section.

### 4.7 The shared laser term

A group's term is the *same function* keyed by `(group seed, term, group id in the tower field)`, evaluated at each member's readout
`Time`. Tower k's term i is `√(1−fₖ)·own_ik(t) + √fₖ·group_i(t)`, unit-variance-preserving; two members have
correlation √(f_k f_l), so **a "fraction" f = ρ gives |γ| = ρ** (and |γ|² = ρ²: S11's N4 says "coherence ρ"; I read
it as the magnitude |γ|, which is what the tests below measure). Different readout times are not a problem for the
magnitude of a continuous process (a pure delay), but **a delay between two *sampled* copies rotates the aliased copies of the
spectrum and lowers |γ| near Nyquist**: γ(f) = f·|Σₙ S(f + n/T) e^(−2πi(f+n/T)δ)| / Σₙ S(f + n/T) (derived here; at δ = T/4 and a τ = 20 s term
the top-bin prediction is 0.161 for f = 0.3 and 0.375 for f = 0.7). A coherence test must use this prediction when the towers are staggered.
Spec suggestion: the group owns its PSD terms (array level), members list `(tower, fraction)`; changing a member's
fraction then changes only that member (N1).

## 5. What TASK-S11-08 builds

- `cav_core::portable`: `ln`, `exp` (≤ 2 ulp, tested against the fixture and `decimal`), `ppnd16`; `cav_sim::noise`:
  `NoiseModel::compile(&NoiseSpec, &Array) -> NoiseModel` (expands `Psd` kinds into `(τ, σ²)` lists with the portable
  functions: the design needs `ln`, `exp` and `sin(πα/2)`, the last by `cav_core::trig::sin_cos_turns(α/4)` which main already has (TASK-S29-04, 0.59 ulp) – so the *term list itself* is
  platform-independent; my Python `design()` uses libm and is an analysis tool only), `NoiseModel::phase(tower, shot, Time) -> f64`.
- Streams `STREAM_NOISE_WHITE = 16`, `STREAM_NOISE_TREE = 17`, keys as in §2. A per-evaluator `SweepCache` (the last interval at each
  level, a `Vec<f64>` per term), bounded (≤ 64 levels × 2 values × terms), invisible in the bits.
- Defaults: `terms per decade 2`, margin 1.5 decades (α = 1; more as α leaves 1, §4.3), leaf `h = 2^⌊log₂(10⁻³ T_min/0.65)⌋`, roots
  D₀ ∈ [16τ, 32τ), Wiener on [−2⁴⁰, 2⁴⁰]. `MAX_NOISE_TERMS` should count **expanded OU terms** (64 a tower; 16 spec-level `Psd` entries).
- Batch-time noise (`AtBatch`): the seed is `keyed(noise_seed, STREAM_BATCH, epoch, window_id)` and the times are the window's own
  readout `Time`s, so every epoch sees a fresh realisation with correct within-window statistics; the noise-free signal is unchanged.
- Fixtures: `results/09_fixture.txt` gives SHA-256 digests of 10⁵ words, their Gaussian bits and three tree sequences (τ = 3 s at 10⁵ s;
  τ = 10⁵ s and a Wiener term at 9.15×10⁸ s), generated by `09_fixture.py`; `lab.rs` shows an independent Rust implementation reproduces
  those values (`07_cross_check.py`: 0 differences). The builder's Rust test compares to the fixture; the control is a build with `f64::ln`.

## 6. Tests and their control arms (criteria first; statistics measured)

| # | property | test | criterion | control (must fail) | result here |
|---|---|---|---|---|---|
| T1 | determinism by key | N1: shot noise by five routes (alone, increasing, decreasing, shuffled, windows of 10 and 10⁶ shots), 1/2/8 threads, wasm | all bits equal; fixture digest equal | noise drawn sequentially per window | pass; control differs (C2) |
| T2 | independence of towers | N1: change tower A's `NoiseSpec`; other towers' bits identical (shared parts change in their group only) | bit equality | a stream shared across towers | by construction; not run in Python |
| T3 | Gaussian marginals | N3 distribution: mean, variance, skew, kurtosis, AD, tail counts | 4 SE; AD < 3.857; counts within 4 Poisson SE | sum of 12 uniforms; 4096-level table | pass; both controls fail (table only by tail count) |
| T4 | tree is the OU process | C3: covariance at 12 lags (0.1τ…8τ) at 6 positions (root, first-level, mid-level, leaf boundary, generic, 9.15×10⁸ s), 4000 seeds | all ∣z∣ < 4, Σz² ≈ dof | roots keyed per interval (a jump): z −59…−10; τ 20 % off: z +4.7 | worst z 2.76, Σz² = 75.7/72 |
| T5 | PSD is the model | C5 at full scale, 10⁶ shots: Welch (Hann, 50 %, segments 2¹⁷), 20 log bins from 10/T_run to Nyquist, against the *sampled closed form* of the term list, SE from calibration seeds | each ∣z∣ < 3 | exponent 1.2 model, amplitude matched | see below |
| T6 | white level | white `σ` over the whole band | within 1 % | σ·1.02 | not run separately; at full scale the white bins have mean z within ±0.25 |
| T7 | shared coherence | C7b: 24 replicates, per log bin z of the bin-mean ∣γ̂∣ against the aliased prediction, SE from the replicates | all 48 cells ∣z∣ < 3.5 | f = 0.7 data vs the f = 0.3 prediction (z 243) | worst z 2.55; null f = 0 passes vs white-pair null |
| T8 | joins invisible | the covariance test T4 *across* every boundary level; no block method in the code | – | broken-root tree | pass; control fails |
| T9 | year 29 (N5) | window at 9.15×10⁸ s equals the same shots in a longer window; covariance at that time | bit equality; z as T4 | window-local shot numbering | pass (C2, C3 "far") |
| T10 | ULDM tone exactness (N7) | `time::turns` route | 1e-12 rad at 10⁹ s | f64 seconds route | S11-11's, not here |

**What the measurements say about T5 (the N3 criterion).** At A3's Python scale (3×10⁴ shots, segments of 256, 12 bins) every kind passes at seed 500 (white, Lorentzian, random walk, 1/f at 2 and 4 terms per decade; worst
∣z∣ 2.9 white) and the exponent control fails (z up to +67). The full-scale Rust run (`results/10_psd_fullscale.txt`: 10⁶
shots at 1.46 s, 20 bins, 15 segments of 2¹⁷, SE per bin from 40 calibration seeds, then 100 test seeds) has the white level correct (mean z within ±0.25), the random walk,
1/f ×2 and 1/f ×4 pass seed 5000; the Lorentzian fails there by the leaf finding (§4.4) and, with the leaf cap, every kind passes seed 5000 and the top-bin bias of the 1/f kinds falls from −1.1 to −0.4 mean z (≈ −0.1 %). **But the family-wise
false-failure rate of "every one of 20 bins within 3 SE" for a correct generator (100 seeds, leaf cap 1.2 ms,
`results/10b_psd_fullscale_hmax.txt`) was 6/100 (white; nominal 5.3 %), 16/100 (Lorentzian), 18/100 (random walk), 12/100 (1/f ×2), 9/100 (1/f ×4)**. Contributing causes I could identify: the lowest bins have 2–5 effective degrees of freedom, so
est/model is χ²-skewed and a one-sided 3 SE has about 3× the Gaussian tail probability (first-bin relative SD 0.19–0.48); the SD
used is itself estimated from 40 seeds; and the red kinds' lowest bin is biased up (random walk bin 0 mean z +1.2, 1/f +0.5), which I
attribute to Hann leakage of the window against the unwindowed model and have not verified (the check: compare against the model convolved
with the window kernel). **Recommendation, not a moved tolerance**: keep "3 SE" per bin as the stated per-bin false-alarm level but evaluate it with the gamma law
of the bin's measured degrees of freedom (equivalent to 3 SE when ν is large), fix the test seed *before* the first run, and report the
exceedance counts so a single exceeding bin on a red kind is not read as a failure of the generator. The owner decides.

## 7. Criteria against results (CRITERIA.md)

| criterion | outcome |
|---|---|
| G1 known answers | met |
| G2 avalanche, candidates | met (worst 3.78 / 3.53 / 4.09 SE; none beyond 5) |
| G3 lattices, `keyed` | met |
| G4 controls fail | unmixed linear: fails; xor-fields: fails G3; **linear + 1 mix: passes G2 and G3 (test too weak; structural witness A7)**; adjacent xorshift64 seeds: correlation not significant, A8 linearity 64/64 |
| G5 cost | recorded: 1.39 / 4.74 / 16.78 ns |
| N1 portability | met (listed) |
| N2 round trip ≤ 2e-15 | **missed as written** (2.6e-14); mis-specified; z error 5.4e-16 (A5); `ln` 1.81 ulp, `exp` 0.87 ulp met |
| N3 distribution | met (AD 0.41; ∣z∣ max 4.73) |
| N4 controls | Irwin–Hall fails; **table control passes AD** and is caught by tail counts (A6) |
| C1 conditional laws ≤ 1e-12 | met (2.7e-14) |
| C2 random access | met, five routes, three processes |
| C3 covariance | met after fixing a unit error in my own test (the first run compared e^(−lag/τ) with lag already in units of τ: z −27; found by direct check, `03_bridge.py` line 128); worst ∣z∣ 2.76 |
| C4 seam statistic | tree met (0.998 ± 0.023); competitors **not caught** at the pre-registered δ (independent z +2.5, cross-fade −0.2); the spectral test caught them |
| C5 spectrum | Python scale: all met; full scale: Lorentzian missed at leaf τ/256 (finding), met with the leaf rule; family-wise rates 6–18 % |
| C6 ripple | 2 per decade met at margin 1 (0.150 dB); **4 per decade missed at margin 1 (0.211 dB)**, met at margin 1.5 (0.066 dB); α ≠ 1 needs more margin |
| C7 coherence (first form) | null met; **f = 0.3, 0.7 failed in the top bins** against a white-pair null: the null was wrong for a staggered coloured pair (A11) |
| C7b coherence (aliased prediction) | met (worst ∣z∣ 2.55; control z 243) |
| C8 cost | measured, §4.5 |

## 8. Calls worth a second look, what I could not verify, questions

- **Owner (licence).** Is AS241 (Wichura 1988) acceptable to embed? The coefficients are in the Rust and Python here only to test. If not: Acklam-type
  rational approximations or a ziggurat with generated tables are the alternatives; none is as accurate by default.
- **S11 §2, white**: "σ per shot = white/√cycle" contradicts [B]'s 5×10⁻⁵ rad (= ASD/√(2T)) by √2. Choose the one-sided convention and fix the brief.
- **S11 N3 as a test**: see §6, the family-wise rate. N4's "coherence" means |γ| here.
- **T2** must say white noise, or batch-time coloured noise needs a pool (a bank of pre-drawn windows, reused with keyed offsets, which breaks independence between epochs' draws).
- **S29 §6**: portable `ln`/`exp` are needed by TASK-S11-08 (S29 kept `ln` out and put it in IDEAS "unless needed"); `sin_cos_turns` is on main and serves `sin(πα/2)`.
- Not verified: Kasdin 1995, Timmer & König 1995, Shinozuka & Deodatis 1991, Steele–Lea–Flood 2014, Welch 1967, Harris 1978, Gillespie 1996 (OU exact update: the
  midpoint law above was checked numerically instead), Stafford's mixer, Carter 1973 (coherence variance: replaced by measured spread). The wasm digest is **not** measured
  (no wasm toolchain run here); the identical-bits claim rests on integer arithmetic and IEEE + − × ÷ √, and on Python/Rust identity.
- Hazard: Rust must not use `mul_add` or fused contractions in `ppnd16`, the tree or the design (as S29's L5); the Python reference has none.
- Hazard: `limits::DURATION` = 10¹² s < 2⁴⁰ s; the Wiener root range must be refused beyond 2⁴⁰ s.

## 9. Further questions

1. Does a Hann-windowed model remove the lowest-bin bias on red noise (§6)? A short measurement.
2. A ziggurat (Marsaglia–Tsang) for the batch path if the Gaussian is the measured bottleneck.
3. Merging terms with τ ≤ T/8 into one white term (§4.3): about 17 % on this design; measure it.
4. A leaf correction: a second linear/cubic interpolation to reduce the h/T bias without a smaller h.
5. S12's seismic noise: correlated Σ across towers by distance; the group mechanism here is a start, not a model.

## 10. Sources

- Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC11 (2011): abstract and §1 p. 1 (BigCrush; ≥ 2⁶⁴
  streams; the birthday argument, footnote 2); §2.2.1 p. 4 (inter-stream tests); §4.3 p. 7 (Philox); Table 2 p. 8 (cycles per byte).
- Random123 `tests/kat_vectors` (known answers for Philox4x32-10 and Threefry2x64-20).
- Wichura, "The percentage points of the normal distribution", *Appl. Statist.* 37(3):477–484 (1988), algorithm AS241 (PPND16) as distributed at statlib.
- Marsaglia & Tsang, "The ziggurat method for generating random variables", *J. Stat. Softw.* 5(8) (2000), abstract and §2.
- Rasmussen & Williams, *Gaussian Processes for Machine Learning* (2006), eq. A.6 p. 200; §4.2.1 pp. 85–86.
- Milotti, "1/f noise: a pedagogical review", arXiv physics/0204033, §2 p. 3.
- Matsumoto et al., "Common defects in initialization of pseudorandom number generators", *ACM TOMACS* 17(4), 2007 (via Salmon et al. ref. [30]; not read).
- Brown, "Random number generation with arbitrary strides" (1994) (arbitrary advance of an LCG; the advance was verified numerically, the paper not read).
- Plans and records: `docs/slices/S11.md` §2–3, `S29.md` §2, `docs/research/paper-error-budget.md` (noise level, σ = 5×10⁻⁵ rad).
