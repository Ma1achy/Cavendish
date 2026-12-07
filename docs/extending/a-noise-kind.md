# Adding a kind of noise to a tower

**Example to read:** `Psd::Lorentzian` in `crates/cav-sim/src/noise.rs` (one OU term: the smallest
kind that is random and coloured), and `Psd::Line` for a kind that is not a tree. The method, its
two bounded approximations and every number below are in `docs/research/s11-keyed-noise.md`.

A tower's noise is **data** (`NoiseSpec`) and **a pure function of a key and a time**: the noise of
shot `k` of tower `d` is made from `(seed, stream, d, k)` and the shot's readout `Time`, never from
a generator that ran before it. That is the one rule a new kind must keep: any shot's noise is the
same bits in a run of 10 shots or 10⁹, in any window, on any thread count, in the page.

1. **Choose the kind's law and write its criterion first**, in the slice brief or the test's doc
   comment: its one-sided PSD in rad²/Hz (or its closed form in the time domain), what it is
   measured against, and the tolerance with its source (a standard error, an ulp count). If it is a
   sum of Ornstein–Uhlenbeck terms, `Psd::ou_terms()` is the list `(τ, σ²)`; add the design there.
2. **The variant**, in `Psd` (`crates/cav-sim/src/noise.rs`): documented fields with units and
   `schemars` ranges, and its arm in `NoiseSpec::validate` (every number finite and in range, a
   count bounded: `MAX_NOISE_TERMS` expanded terms a tower, `MAX_PSDS` parts). A scene file that
   does not use the kind must not change by a byte.
3. **Its keys.** A random kind takes a stream from `cav_core::cadence` (`STREAM_NOISE_WHITE`,
   `STREAM_NOISE_TREE`, `STREAM_NOISE_SHARED`, `STREAM_NOISE_LINE`; add the next number there and
   document it), with the term number in the stream's bits from 8 up, the tower (or the group) in
   the tower field, and the shot or the tree node in the last. Never `rand`, never a counter that
   advances: N1 fails it.
4. **Its evaluation**, in `TowerNoise::compile` (what it is made of) and `TowerNoise::phase_with`
   (the value at one shot; the order of the sum is fixed: white, coloured terms, lines, drift).
   Use only `+ − × ÷ √`, integers and `cav_core::portable` (`ln`, `exp`, `gaussian`): a platform
   `ln`, `exp`, `powf` or `sin` makes bits that differ between a laptop and the page. A tree's
   random numbers are keyed per node by `node()`; a new tree kind needs its own `Geometry`.
5. **Tests** (`crates/cav-sim/tests/noise.rs`, `noise_spectra.rs`): the kind's number in
   `every_kind`, so `noise_is_keyed_by_shot` and `two_runs_with_one_seed_are_identical` hold it;
   its sampled closed form in `model_of`, so `validation_slow_the_measured_psd_is_the_model`
   measures it; a control that fails when the law is wrong (an exponent or a time constant off).
   A kind from a published reference gets its bits from an independent program, as
   `the_trees_are_the_references_bits` does.
6. **Docs.** The row of `NoiseSpec` in `docs/ARCHITECTURE.md`, and §7 of `docs/slices/S11.md`.

Where the S29 `Noise` action plugs in: `NoiseModel::with_tower` swaps one tower's compiled
`TowerNoise`; every other tower keeps its bits, which is N1.
