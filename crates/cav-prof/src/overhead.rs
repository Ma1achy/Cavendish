//! Arithmetic and paired-run overhead bounds for `PR-P2a–e` (`docs/research/profiler.md` §§2.5, 6.4).
//!
//! All bounds are stated before measurement against the S25 §7.1 town flythrough baseline (`read`
//! off, `p50 = 4.40 ms` = `4,400,000 ns`):
//! - **PR-P2a** (`State::Off`, compiled in): `(ns_per_site_off × sites_per_frame) / p50 ≤ 0.1 %`
//!   (up to 5,000 sites/frame), and release `.text` growth `≤ +2.0 %` over a build without `prof`.
//! - **PR-P2b** (`State::Counters`): `(ns_per_counter × counters_per_frame) / p50 ≤ 0.5 %`.
//! - **PR-P2c** (`State::Spans`, L0 + L1): `(ns_per_span × spans_per_frame) / p50 ≤ 1.0 %`.
//! - **PR-P2d** (`State::Detail`, L0 + L1 + L2): `(ns_per_span × detail_spans_per_frame) / p50 ≤ 5.0 %`.
//! - **PR-P2e** (12 alternated pairs, paired *t*-interval on log ratios `d = ln(x_B / x_A)`): fails
//!   **only** if the 95 % interval's lower end exceeds the bound (`ConfidentlyOver`); an interval
//!   straddling the bound is reported `Unresolved` with its minimum detectable effect (`mde_pct`).

/// S25 §7.1 town flythrough (`read` off, default threads) median frame duration in nanoseconds
/// (`4.40 ms`).
pub const BASELINE_FLYTHROUGH_P50_NS: f64 = 4_400_000.0;

/// Maximum sites per frame budgeted for `PR-P2a` and `PR-P2d` (`docs/research/profiler.md` §2.5).
pub const MAX_SITES_PER_FRAME: u64 = 5_000;

/// Budgeted L0 + L1 spans per frame for `PR-P2c` (`docs/research/profiler.md` §2.5).
pub const BUDGET_L1_SPANS_PER_FRAME: u64 = 300;

/// `PR-P2a` bound: compiled in, run-time off share of frame `p50` (`0.1 %`).
pub const BOUND_OFF_SHARE: f64 = 0.001;

/// `PR-P2a` bound: maximum `.text` section growth with `prof` compiled in (`2.0 %`).
pub const BOUND_TEXT_GROWTH: f64 = 0.02;

/// `PR-P2b` bound: counters-only share of frame `p50` (`0.5 %`).
pub const BOUND_COUNTERS_SHARE: f64 = 0.005;

/// `PR-P2c` bound: L0 + L1 spans share of frame `p50` (`1.0 %`).
pub const BOUND_SPANS_SHARE: f64 = 0.01;

/// `PR-P2d` bound: `--detail` (L0 + L1 + L2) spans share of frame `p50` (`5.0 %`).
pub const BOUND_DETAIL_SHARE: f64 = 0.05;

/// Arithmetic overhead check for one `PR-P2` row (`cost_ns × count / frame_p50_ns ≤ bound_share`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArithmeticBound {
    /// Measured marginal nanoseconds per operation (above bare body).
    pub cost_ns: f64,
    /// Counted operations per frame.
    pub count_per_frame: u64,
    /// Reference frame `p50` in nanoseconds.
    pub frame_p50_ns: f64,
    /// Total overhead nanoseconds per frame (`cost_ns.max(0.0) * count_per_frame`).
    pub total_frame_ns: f64,
    /// Fraction of `frame_p50_ns` (`0.01` = 1.0 %).
    pub share: f64,
    /// Allowed maximum fraction (`0.01` = 1.0 %).
    pub bound_share: f64,
    /// Whether `share <= bound_share` (and inputs are finite and non-negative).
    pub pass: bool,
}

impl ArithmeticBound {
    /// Evaluates `(cost_ns.max(0.0) * count_per_frame) / frame_p50_ns` against `bound_share`.
    ///
    /// Negative marginal `cost_ns` (sub-noise jitter when `off` measures 0.05 ns below `bare`) is
    /// clamped to `0.0`, while `NaN`, `±∞`, or non-positive `frame_p50_ns` always fail.
    #[must_use]
    pub fn evaluate(cost_ns: f64, count_per_frame: u64, frame_p50_ns: f64, bound_share: f64) -> Self {
        if !cost_ns.is_finite()
            || !frame_p50_ns.is_finite()
            || frame_p50_ns <= 0.0
            || !bound_share.is_finite()
            || bound_share < 0.0
        {
            return Self {
                cost_ns,
                count_per_frame,
                frame_p50_ns,
                total_frame_ns: f64::NAN,
                share: f64::NAN,
                bound_share,
                pass: false,
            };
        }
        let clamped_ns = cost_ns.max(0.0);
        let total_frame_ns = clamped_ns * (count_per_frame as f64);
        let share = total_frame_ns / frame_p50_ns;
        Self {
            cost_ns,
            count_per_frame,
            frame_p50_ns,
            total_frame_ns,
            share,
            bound_share,
            pass: share <= bound_share,
        }
    }
}

/// Binary `.text` growth check for `PR-P2a` (`(on_bytes - off_bytes) / off_bytes <= bound_growth`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextGrowthBound {
    /// `.text` virtual size in bytes without `prof`.
    pub off_bytes: u64,
    /// `.text` virtual size in bytes with `prof` compiled in.
    pub on_bytes: u64,
    /// Signed growth fraction `(on_bytes - off_bytes) / off_bytes` (`0.02` = +2.0 %).
    pub growth: f64,
    /// Maximum allowed growth fraction (e.g. [`BOUND_TEXT_GROWTH`] = `0.02`).
    pub bound_growth: f64,
    /// Whether `off_bytes > 0`, `on_bytes > 0`, and `growth <= bound_growth`.
    pub pass: bool,
}

impl TextGrowthBound {
    /// Evaluates `(on_bytes - off_bytes) / off_bytes` against `bound_growth`.
    #[must_use]
    pub fn evaluate(off_bytes: u64, on_bytes: u64, bound_growth: f64) -> Self {
        if off_bytes == 0 || on_bytes == 0 || !bound_growth.is_finite() || bound_growth < 0.0 {
            return Self { off_bytes, on_bytes, growth: f64::NAN, bound_growth, pass: false };
        }
        let growth = ((on_bytes as f64) - (off_bytes as f64)) / (off_bytes as f64);
        Self { off_bytes, on_bytes, growth, bound_growth, pass: growth <= bound_growth }
    }
}

/// Verdict of the `PR-P2e` paired end-to-end check (`docs/research/profiler.md` §§2.5, 6.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PairedVerdict {
    /// Entire 95 % *t*-interval lies at or below `bound_share`: within the bound.
    Within {
        /// 95 % interval lower bound as fraction (`0.01` = +1 %).
        lower: f64,
        /// 95 % interval upper bound as fraction.
        upper: f64,
        /// Minimum detectable effect as fraction.
        mde: f64,
    },
    /// The 95 % *t*-interval straddles `bound_share` (`lower <= bound_share < upper`): neither a
    /// confident failure nor a proof of smallness on a noisy host.
    Unresolved {
        /// 95 % interval lower bound as fraction.
        lower: f64,
        /// 95 % interval upper bound as fraction.
        upper: f64,
        /// Minimum detectable effect as fraction.
        mde: f64,
    },
    /// The 95 % *t*-interval's lower bound exceeds `bound_share` (`lower > bound_share`):
    /// confidently over the bound (**fails** `PR-P2e`).
    ConfidentlyOver {
        /// 95 % interval lower bound as fraction.
        lower: f64,
        /// 95 % interval upper bound as fraction.
        upper: f64,
        /// Minimum detectable effect as fraction.
        mde: f64,
    },
    /// Fewer than 2 valid positive pairs were given.
    Invalid,
}

impl PairedVerdict {
    /// `PR-P2e` fails only when the interval's lower end is confidently above the bound (or invalid).
    #[must_use]
    pub const fn fails_pr_p2e(&self) -> bool {
        matches!(self, Self::ConfidentlyOver { .. } | Self::Invalid)
    }
}

/// Two-sided 95 % (`t_{0.975, df}`) and one-sided 90 % (`t_{0.90, df}`) critical values of
/// Student's *t* distribution for `df = 1..=30` (exact to 4 decimal places; normal approximation
/// with Cornish–Fisher `1/df` correction above 30).
fn t_critical_975_and_90(df: usize) -> (f64, f64) {
    const TABLE: [(f64, f64); 20] = [
        (12.7062, 3.0777), // df = 1
        (4.3027, 1.8856),  // df = 2
        (3.1824, 1.6377),  // df = 3
        (2.7764, 1.5332),  // df = 4
        (2.5706, 1.4759),  // df = 5
        (2.4469, 1.4398),  // df = 6
        (2.3646, 1.4149),  // df = 7
        (2.3060, 1.3968),  // df = 8
        (2.2622, 1.3830),  // df = 9
        (2.2281, 1.3722),  // df = 10
        (2.2010, 1.3634),  // df = 11 (n = 12 pairs!)
        (2.1788, 1.3562),  // df = 12
        (2.1604, 1.3502),  // df = 13
        (2.1448, 1.3450),  // df = 14
        (2.1314, 1.3406),  // df = 15
        (2.1199, 1.3368),  // df = 16
        (2.1098, 1.3334),  // df = 17
        (2.1009, 1.3304),  // df = 18
        (2.0930, 1.3277),  // df = 19 (n = 20 pairs!)
        (2.0860, 1.3253),  // df = 20
    ];
    if (1..=TABLE.len()).contains(&df) {
        TABLE[df - 1]
    } else {
        let inv = 1.0 / (df.max(1) as f64);
        let z975: f64 = 1.95996;
        let z90: f64 = 1.28155;
        let t975 = z975 + (z975.powi(3) + z975) * 0.25 * inv;
        let t90 = z90 + (z90.powi(3) + z90) * 0.25 * inv;
        (t975, t90)
    }
}

/// Evaluates `PR-P2e` on `pairs` of `(off_ns, on_ns)` runs via paired log ratios `d_i = ln(on_i / off_i)`
/// (`docs/research/profiler.md` §§2.5, 6.4).
#[must_use]
pub fn evaluate_paired_runs(pairs: &[(f64, f64)], bound_share: f64) -> PairedVerdict {
    if pairs.len() < 2 || !bound_share.is_finite() || bound_share < 0.0 {
        return PairedVerdict::Invalid;
    }
    let mut ds = Vec::with_capacity(pairs.len());
    for &(off, on) in pairs {
        if !(off.is_finite() && on.is_finite() && off > 0.0 && on > 0.0) {
            return PairedVerdict::Invalid;
        }
        ds.push((on / off).ln());
    }
    let n = ds.len() as f64;
    let mean = ds.iter().sum::<f64>() / n;
    let var = ds.iter().map(|&d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let sd = var.sqrt();
    let se = sd / n.sqrt();
    let (t975, t90) = t_critical_975_and_90(ds.len() - 1);

    let lower = (mean - t975 * se).exp() - 1.0;
    let upper = (mean + t975 * se).exp() - 1.0;
    // Single-comparison MDE (`m = 1` for whole-frame PR-P2e): `(t_{0.975} + t_{0.90}) * se`.
    let mde = ((t975 + t90) * se).exp() - 1.0;

    if lower > bound_share {
        PairedVerdict::ConfidentlyOver { lower, upper, mde }
    } else if upper <= bound_share {
        PairedVerdict::Within { lower, upper, mde }
    } else {
        PairedVerdict::Unresolved { lower, upper, mde }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_bounds_pass_nominal_and_fail_planted_delays() {
        // Nominal VM/PC order: 0.1 ns off * 5000 = 500 ns / 4.4 ms = 0.011% <= 0.1%
        let p2a =
            ArithmeticBound::evaluate(0.1, MAX_SITES_PER_FRAME, BASELINE_FLYTHROUGH_P50_NS, BOUND_OFF_SHARE);
        assert!(p2a.pass, "{p2a:?}");

        // Planted 200 ns site delay control: 200 ns * 5000 = 1.0 ms / 4.4 ms = 22.7% > 0.1% -> MUST FAIL
        let p2a_ctrl = ArithmeticBound::evaluate(
            200.0,
            MAX_SITES_PER_FRAME,
            BASELINE_FLYTHROUGH_P50_NS,
            BOUND_OFF_SHARE,
        );
        assert!(!p2a_ctrl.pass, "200 ns site delay must fail PR-P2a: {p2a_ctrl:?}");

        // Nominal L0+L1 spans: 62 ns * 300 = 18.6 us / 4.4 ms = 0.42% <= 1.0%
        let p2c = ArithmeticBound::evaluate(
            62.0,
            BUDGET_L1_SPANS_PER_FRAME,
            BASELINE_FLYTHROUGH_P50_NS,
            BOUND_SPANS_SHARE,
        );
        assert!(p2c.pass, "{p2c:?}");

        // Planted 2 us (2000 ns) span spin control: 2000 ns * 300 = 0.6 ms / 4.4 ms = 13.6% > 1.0% -> MUST FAIL
        let p2c_ctrl = ArithmeticBound::evaluate(
            2_000.0,
            BUDGET_L1_SPANS_PER_FRAME,
            BASELINE_FLYTHROUGH_P50_NS,
            BOUND_SPANS_SHARE,
        );
        assert!(!p2c_ctrl.pass, "2 us span spin must fail PR-P2c: {p2c_ctrl:?}");

        // Invalid NaN / negative p50 must fail.
        assert!(
            !ArithmeticBound::evaluate(f64::NAN, 100, BASELINE_FLYTHROUGH_P50_NS, BOUND_SPANS_SHARE).pass
        );
        assert!(!ArithmeticBound::evaluate(1.0, 100, 0.0, BOUND_SPANS_SHARE).pass);

        // PR-P2a `.text` growth bound (`BOUND_TEXT_GROWTH = 2.0 %`):
        // Nominal release `cav.exe` (`17,569,854 B` -> `17,586,702 B`, `+0.096 %`) passes.
        let txt_ok = TextGrowthBound::evaluate(17_569_854, 17_586_702, BOUND_TEXT_GROWTH);
        assert!(txt_ok.pass && txt_ok.growth > 0.0 && txt_ok.growth < BOUND_TEXT_GROWTH, "{txt_ok:?}");

        // Control: +2.45 % growth (`18,000,000 B` over `17,569,854 B`) exceeds +2.0 % and MUST fail.
        let txt_over = TextGrowthBound::evaluate(17_569_854, 18_000_000, BOUND_TEXT_GROWTH);
        assert!(!txt_over.pass, "growth > BOUND_TEXT_GROWTH must fail: {txt_over:?}");
        assert!(!TextGrowthBound::evaluate(0, 100, BOUND_TEXT_GROWTH).pass);
    }

    #[test]
    fn paired_verdict_distinguishes_within_unresolved_and_confidently_over() {
        // Quiet +0.3% shift across 12 pairs -> Within 1%
        let quiet: Vec<(f64, f64)> = (0..12)
            .map(|i| {
                let jitter = if i % 2 == 0 { 1.0005 } else { 0.9995 };
                (4_400_000.0, 4_400_000.0 * 1.003 * jitter)
            })
            .collect();
        let v_quiet = evaluate_paired_runs(&quiet, BOUND_SPANS_SHARE);
        assert!(matches!(v_quiet, PairedVerdict::Within { .. }) && !v_quiet.fails_pr_p2e(), "{v_quiet:?}");

        // Noisy host (+0.4% true, ±4% pair noise) -> straddles 1% -> Unresolved (does not fail PR-P2e)
        let noisy: Vec<(f64, f64)> = (0..12)
            .map(|i| {
                let swing = if i % 2 == 0 { 1.04 } else { 0.965 };
                (4_400_000.0, 4_400_000.0 * 1.004 * swing)
            })
            .collect();
        let v_noisy = evaluate_paired_runs(&noisy, BOUND_SPANS_SHARE);
        assert!(
            matches!(v_noisy, PairedVerdict::Unresolved { .. }) && !v_noisy.fails_pr_p2e(),
            "{v_noisy:?}"
        );

        // Control: planted 2 us * 300 spans = +600 us (+13.6%) on 4.4 ms -> ConfidentlyOver -> FAILS PR-P2e!
        let planted: Vec<(f64, f64)> = (0..12)
            .map(|i| {
                let swing = if i % 2 == 0 { 1.02 } else { 0.98 };
                (4_400_000.0, (4_400_000.0 + 600_000.0) * swing)
            })
            .collect();
        let v_planted = evaluate_paired_runs(&planted, BOUND_SPANS_SHARE);
        assert!(
            matches!(v_planted, PairedVerdict::ConfidentlyOver { .. }) && v_planted.fails_pr_p2e(),
            "planted 2 us spin must fail PR-P2e: {v_planted:?}"
        );
    }
}
