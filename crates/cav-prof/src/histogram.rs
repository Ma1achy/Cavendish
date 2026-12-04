//! Fixed-size ~1 %-wide logarithmic histogram for nanosecond durations and gauges
//! (`docs/research/profiler.md` §6.2).
//!
//! Each [`Histogram`] holds [`NUM_BUCKETS`] = 1,900 `u32` counters (7,600 bytes ≈ 7.6 KB per
//! callsite). Across `[1_024 ns, 2³⁷ ns)` (≈ 1.024 µs to 137.4 s), each octave is divided into
//! [`SUB_PER_OCTAVE`] = 70 logarithmic sub-buckets of width `2^(1/70) − 1 = 0.9951 %`, so any
//! percentile in that range is accurate to half a bucket width (`≤ 0.5 %`, well inside the 1 %
//! specification). Values below 1,024 ns occupy buckets `0..9`, and values `≥ 2³⁷ ns` saturate into
//! bucket `1,899`.
//!
//! Bucket lookup uses `leading_zeros` plus a compile-time 1 KiB significand table and one exact
//! 64-bit threshold comparison — no floating-point `ln` on the drain path.

/// Total number of `u32` buckets in each [`Histogram`] (7,600 bytes).
pub const NUM_BUCKETS: usize = 1900;

/// Logarithmic sub-buckets per factor of two (`2^(1/70) − 1 = 0.9951 %` width).
pub const SUB_PER_OCTAVE: usize = 70;

/// First `floor(log2(ns))` octave subdivided into [`SUB_PER_OCTAVE`] buckets (`2¹⁰ = 1,024 ns`).
const MIN_FINE_EXP: u32 = 10;

/// Last `floor(log2(ns))` octave subdivided into [`SUB_PER_OCTAVE`] buckets (`2³⁶ .. 2³⁷ ≈ 137.4 s`).
const MAX_FINE_EXP: u32 = 36;

/// Bucket index where the fine ~1 % octaves start (`0..9` hold `< 1,024 ns`).
const FINE_OFFSET: usize = 9;

/// Bucket index holding overflow samples (`≥ 2³⁷ ns`).
const OVERFLOW_BUCKET: usize = NUM_BUCKETS - 1;

const _: () =
    assert!(FINE_OFFSET + ((MAX_FINE_EXP - MIN_FINE_EXP + 1) as usize) * SUB_PER_OCTAVE == OVERFLOW_BUCKET);

/// Computes `ln(2)` in `Q8.120` fixed-point via `2 * atanh(1/3)`.
const fn ln2_q120() -> u128 {
    let one: u128 = 1u128 << 120;
    let mut term: u128 = one / 3;
    let mut sum: u128 = term;
    let mut k: u128 = 1;
    while k < 45 {
        term /= 9;
        sum += term / (2 * k + 1);
        k += 1;
    }
    sum * 2
}

/// Computes `ceil(2^(63 + s / 70))` for `0 <= s < 70` using `Q8.120` fixed-point Taylor expansion.
const fn threshold_for_sub(s: usize) -> u64 {
    if s == 0 {
        return 1u64 << 63;
    }
    let one: u128 = 1u128 << 120;
    let x: u128 = (ln2_q120() / SUB_PER_OCTAVE as u128) * (s as u128)
        + ((ln2_q120() % SUB_PER_OCTAVE as u128) * (s as u128)) / (SUB_PER_OCTAVE as u128);
    let mut term: u128 = one;
    let mut sum: u128 = one;
    let mut k: u128 = 1;
    while k <= 36 {
        // Multiply `term * x` in Q120 by splitting into 60-bit halves so `u128` never overflows.
        let a_hi = term >> 60;
        let a_lo = term & ((1u128 << 60) - 1);
        let b_hi = x >> 60;
        let b_lo = x & ((1u128 << 60) - 1);
        let prod_q120 = (a_hi * b_hi) + ((a_hi * b_lo) >> 60) + ((a_lo * b_hi) >> 60);
        term = prod_q120 / k;
        sum += term;
        k += 1;
    }
    // `sum` is `2^(s / 70)` in Q120 (`[1.0, 2.0)`). Shift down by `120 - 63 = 57` bits with ceiling.
    let shift = 57u32;
    let mask = (1u128 << shift) - 1;
    let ceil_q63 = (sum + mask) >> shift;
    ceil_q63 as u64
}

const fn build_thresholds() -> [u64; SUB_PER_OCTAVE] {
    let mut out = [0u64; SUB_PER_OCTAVE];
    let mut s = 0;
    while s < SUB_PER_OCTAVE {
        out[s] = threshold_for_sub(s);
        s += 1;
    }
    out
}

const THRESHOLDS: [u64; SUB_PER_OCTAVE] = build_thresholds();

const fn build_approx() -> [u8; 1024] {
    let mut out = [0u8; 1024];
    let mut idx = 0usize;
    while idx < 1024 {
        let base = (1u64 << 63) | ((idx as u64) << 53);
        let mut s = 0usize;
        while s + 1 < SUB_PER_OCTAVE && THRESHOLDS[s + 1] <= base {
            s += 1;
        }
        out[idx] = s as u8;
        idx += 1;
    }
    out
}

const APPROX: [u8; 1024] = build_approx();

/// Maps a non-negative integer measurement (nanoseconds, or scaled gauge bits) to its bucket
/// `0..NUM_BUCKETS`.
#[inline(always)]
#[must_use]
pub const fn bucket_of(value: u64) -> usize {
    if value == 0 {
        return 0;
    }
    let lz = value.leading_zeros();
    let exp = 63 - lz;
    if exp < MIN_FINE_EXP {
        return match exp {
            0..=5 => (exp as usize) + 1,
            6 | 7 => 7,
            _ => 8,
        };
    }
    if exp > MAX_FINE_EXP {
        return OVERFLOW_BUCKET;
    }
    let norm = value << lz;
    let top10 = ((norm >> 53) & 0x3FF) as usize;
    let mut sub = APPROX[top10] as usize;
    if sub + 1 < SUB_PER_OCTAVE && norm >= THRESHOLDS[sub + 1] {
        sub += 1;
    }
    FINE_OFFSET + ((exp - MIN_FINE_EXP) as usize) * SUB_PER_OCTAVE + sub
}

/// Inclusive-lower, exclusive-upper `[lo, hi)` bounds represented by `bucket` (`0..NUM_BUCKETS`).
#[must_use]
pub fn bucket_bounds(bucket: usize) -> (u64, u64) {
    match bucket {
        0 => (0, 1),
        1..=6 => {
            let exp = (bucket - 1) as u32;
            (1u64 << exp, 1u64 << (exp + 1))
        }
        7 => (64, 256),
        8 => (256, 1024),
        b if b < OVERFLOW_BUCKET => {
            let rel = b - FINE_OFFSET;
            let exp = MIN_FINE_EXP + (rel / SUB_PER_OCTAVE) as u32;
            let sub = rel % SUB_PER_OCTAVE;
            let shr = 63 - exp;
            let lo = THRESHOLDS[sub].div_ceil(1u64 << shr);
            let hi = if sub + 1 < SUB_PER_OCTAVE {
                THRESHOLDS[sub + 1].div_ceil(1u64 << shr)
            } else {
                1u64 << (exp + 1)
            };
            (lo, hi.max(lo + 1))
        }
        _ => (1u64 << (MAX_FINE_EXP + 1), u64::MAX),
    }
}

/// Representative midpoint of `bucket` (geometric mean for logarithmic buckets).
#[must_use]
pub fn bucket_midpoint(bucket: usize) -> u64 {
    if bucket == 0 {
        return 0;
    }
    if bucket >= OVERFLOW_BUCKET {
        return 1u64 << (MAX_FINE_EXP + 1);
    }
    let (lo, hi) = bucket_bounds(bucket);
    ((lo as f64) * (hi as f64)).sqrt().round() as u64
}

/// A 1,900-bucket (~1 % logarithmic width) percentile histogram.
#[derive(Clone)]
pub struct Histogram {
    buckets: Box<[u32; NUM_BUCKETS]>,
    count: u64,
    total: u64,
    min: u64,
    max: u64,
}

impl std::fmt::Debug for Histogram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Histogram")
            .field("count", &self.count)
            .field("total", &self.total)
            .field("min", &self.min)
            .field("max", &self.max)
            .finish()
    }
}

impl Default for Histogram {
    fn default() -> Self {
        Self::new()
    }
}

impl Histogram {
    /// Creates an empty 1,900-bucket histogram.
    #[must_use]
    pub fn new() -> Self {
        Self { buckets: Box::new([0u32; NUM_BUCKETS]), count: 0, total: 0, min: u64::MAX, max: 0 }
    }

    /// Resets all buckets and summary counters without freeing the bucket array.
    pub fn clear(&mut self) {
        self.buckets.fill(0);
        self.count = 0;
        self.total = 0;
        self.min = u64::MAX;
        self.max = 0;
    }

    /// Records one sample `value` (e.g. duration in nanoseconds).
    #[inline(always)]
    pub fn record(&mut self, value: u64) {
        let idx = bucket_of(value);
        self.buckets[idx] = self.buckets[idx].saturating_add(1);
        self.count = self.count.saturating_add(1);
        self.total = self.total.saturating_add(value);
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
    }

    /// Merges all samples from `other` into `self`.
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        for (dst, &src) in self.buckets.iter_mut().zip(other.buckets.iter()) {
            *dst = dst.saturating_add(src);
        }
        self.count = self.count.saturating_add(other.count);
        self.total = self.total.saturating_add(other.total);
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    /// Total number of samples recorded.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Saturating sum of all recorded values.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.total
    }

    /// Minimum recorded value, or `0` if empty.
    #[must_use]
    pub const fn min(&self) -> u64 {
        if self.count == 0 { 0 } else { self.min }
    }

    /// Exact maximum recorded value, or `0` if empty.
    #[must_use]
    pub const fn max(&self) -> u64 {
        self.max
    }

    /// Raw bucket counts (`NUM_BUCKETS = 1,900` entries).
    #[must_use]
    pub fn buckets(&self) -> &[u32; NUM_BUCKETS] {
        &self.buckets
    }

    /// Quantile `q` in `[0.0, 1.0]` (e.g. `0.50` for p50, `0.90` for p90, `0.99` for p99).
    ///
    /// Returns `0` when empty, exact `min` / `max` at `q <= 0.0` / `q >= 1.0` (or when `count == 1`),
    /// and the bucket's geometric midpoint clamped to `[min, max]` otherwise (accurate within
    /// `≤ 0.5 %` across `1 µs .. 100 s`).
    #[must_use]
    pub fn percentile(&self, q: f64) -> u64 {
        if self.count == 0 {
            return 0;
        }
        if self.count == 1 || q <= 0.0 {
            return self.min;
        }
        if q >= 1.0 {
            return self.max;
        }
        let target = ((q.clamp(0.0, 1.0) * (self.count as f64)).ceil() as u64).clamp(1, self.count);
        let mut seen = 0u64;
        for (idx, &c) in self.buckets.iter().enumerate() {
            seen += u64::from(c);
            if seen >= target {
                return bucket_midpoint(idx).clamp(self.min, self.max);
            }
        }
        self.max
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thresholds_and_fast_lookup_are_exact_to_the_bit() {
        assert_eq!(size_of::<[u32; NUM_BUCKETS]>(), 7600);
        for (s, &thresh) in THRESHOLDS.iter().enumerate() {
            let exact = ((1u64 << 63) as f64) * ((s as f64) / (SUB_PER_OCTAVE as f64)).exp2();
            let diff = ((thresh as f64) - exact).abs();
            // `f64` at 2^63 has 1 ulp = 1024; `ceil` in 120-bit fixed point agrees within 2 ulps of f64.
            assert!(diff <= 2048.0, "s={s}: thresh={thresh} vs f64={exact}");
            if s > 0 {
                assert!(THRESHOLDS[s] > THRESHOLDS[s - 1]);
                let ratio = (THRESHOLDS[s] as f64) / (THRESHOLDS[s - 1] as f64);
                assert!((ratio - 1.009951).abs() < 1e-4, "s={s}: ratio={ratio}");
            }
        }
        // Verify fast APPROX + 1-step lookup equals linear scan over THRESHOLDS at every boundary.
        let slow_sub = |norm: u64| -> usize {
            let mut s = 0;
            while s + 1 < SUB_PER_OCTAVE && norm >= THRESHOLDS[s + 1] {
                s += 1;
            }
            s
        };
        for (s, &thresh) in THRESHOLDS.iter().enumerate() {
            for delta in [-2i64, -1, 0, 1, 2] {
                let norm = thresh.saturating_add_signed(delta).max(1u64 << 63);
                let top10 = ((norm >> 53) & 0x3FF) as usize;
                let mut fast = APPROX[top10] as usize;
                if fast + 1 < SUB_PER_OCTAVE && norm >= THRESHOLDS[fast + 1] {
                    fast += 1;
                }
                assert_eq!(fast, slow_sub(norm), "mismatch at s={s}, delta={delta}, norm={norm}");
            }
        }
        for idx in 0..1024u64 {
            for offset in [0u64, (1u64 << 52), (1u64 << 53) - 1] {
                let norm = (1u64 << 63) | (idx << 53) | offset;
                let mut fast = APPROX[idx as usize] as usize;
                if fast + 1 < SUB_PER_OCTAVE && norm >= THRESHOLDS[fast + 1] {
                    fast += 1;
                }
                assert_eq!(fast, slow_sub(norm), "mismatch at idx={idx}, offset={offset}");
            }
        }
    }

    #[test]
    fn percentiles_hold_within_one_percent_across_microseconds_to_hundred_seconds() {
        let mut h = Histogram::new();
        // Uniform log-spaced samples from 1 us (1_000 ns) to 100 s (100_000_000_000 ns).
        let n = 10_001usize;
        let samples: Vec<u64> = (0..n)
            .map(|i| {
                let frac = (i as f64) / ((n - 1) as f64);
                (1_000.0 * (1.0e8_f64).powf(frac)).round() as u64
            })
            .collect();
        for &v in &samples {
            h.record(v);
        }
        assert_eq!(h.count(), n as u64);
        assert_eq!(h.min(), 1_000);
        assert_eq!(h.max(), 100_000_000_000);

        for &(q, idx) in &[(0.50, 5_000usize), (0.90, 9_000), (0.99, 9_900)] {
            let got = h.percentile(q) as f64;
            let exact = samples[idx] as f64;
            let rel_err = (got - exact).abs() / exact;
            assert!(rel_err <= 0.01, "q={q}: got={got}, exact={exact}, rel_err={rel_err:.5} exceeds 1%");
        }

        // Control: a coarse power-of-two (64-bucket) histogram misses interior percentiles by > 20%.
        let coarse_mid = |v: u64| -> f64 {
            let e = 63 - v.leading_zeros();
            ((1u64 << e) as f64) * std::f64::consts::SQRT_2
        };
        let worst_coarse_err = [1_500u64, 1_900, 3_100, 10_000, 190_000]
            .into_iter()
            .map(|v| (coarse_mid(v) - (v as f64)).abs() / (v as f64))
            .fold(0.0_f64, f64::max);
        assert!(worst_coarse_err > 0.20, "control arm: power-of-2 bucket error={worst_coarse_err}");
    }
}
