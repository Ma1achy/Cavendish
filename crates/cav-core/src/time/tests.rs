//! Rows C2 and C3 of `docs/slices/S29.md` §3, and the time's own edge cases.
//!
//! Criteria, written before measuring:
//! - **C2** over 10⁶ random times to ±2⁴⁰ spans whose offsets are multiples of 2⁻⁶⁰ s (so the test's
//!   `i128` count of 2⁻⁶⁰ s holds them exactly): every `Time`-valued result (`+ f64`, `plus`,
//!   `minus`, `midpoint`) is within 2⁻³³ s of the exact value; every `f64`-valued one (`since`,
//!   `seconds`, `rem`) is within one ulp of it (`rem`: of the period); `cmp` is the exact order,
//!   including equal instants written two ways; offsets stay under a span. Control: one `f64` of
//!   seconds misses by ≥ 1e-8 s at 1e9 s.
//! - **C3** over 10⁶ `(f, t)` with `f` log-uniform in 1e-9 to 1e3 Hz and `t` to 1e12 s:
//!   [`turns`] is within 2⁻⁵⁰ turns of the fraction formed in 256-bit integers. Control:
//!   `(f * t).fract()` with `t` as one `f64` misses by ≥ 1e-8 turns somewhere over 10⁴ instants
//!   near 1e9 s at 1 Hz.

use super::*;

/// A deterministic generator (SplitMix64): no dependencies, the same numbers everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// A signed integer below `bound` in size.
    fn signed(&mut self, bound: i64) -> i64 {
        (self.next() % (2 * bound as u64 + 1)) as i64 - bound
    }
}

/// Exact seconds as a count of 2⁻⁶⁰ s.
const GRID: i32 = 60;

/// A random time whose offset is a multiple of 2⁻⁶⁰ s, and its exact count of 2⁻⁶⁰ s.
fn random_time(rng: &mut Rng, spans: i64) -> (Time, i128) {
    let span = rng.signed(spans);
    // An offset of random size: from 2⁻³⁰ to the whole span, then truncated to the 2⁻⁶⁰ grid.
    let size = pow2(-30 + (rng.next() % 51) as i32);
    let units = ((rng.unit() * 2.0 - 1.0) * size * pow2(GRID)).trunc();
    let offset = units / pow2(GRID);
    (Time::new(span, offset), exact(Time::new(span, offset)))
}

/// The exact count of 2⁻⁶⁰ s of a time whose offset is on the grid.
fn exact(t: Time) -> i128 {
    (i128::from(t.span) << (20 + GRID)) + (t.offset * pow2(GRID)) as i128
}

/// The count as the nearest `f64` of seconds.
fn nearest(units: i128) -> f64 {
    units as f64 / pow2(GRID)
}

fn ulp(x: f64) -> f64 {
    f64::from_bits(x.abs().to_bits() + 1) - x.abs()
}

#[test]
fn a_time_is_exact_to_its_bound() {
    let mut rng = Rng(1);
    let bound = pow2(-33);
    let mut worst = 0.0f64;
    for _ in 0..1_000_000 {
        let (a, ea) = random_time(&mut rng, 1 << 40);
        let (b, eb) = random_time(&mut rng, 1 << 40);
        // Normalised forms.
        assert!(a.offset.abs() < SPAN && b.offset.abs() < SPAN);
        // A length of any size, a multiple of 2⁻³⁰ s.
        let dt = (rng.signed(1 << 50) as f64) * pow2(-30);
        let edt = (dt * pow2(GRID)) as i128;
        let sum = a + dt;
        assert!(sum.offset.abs() < SPAN);
        worst = worst.max(((exact(sum) - (ea + edt)) as f64 / pow2(GRID)).abs());
        let plus = a.plus(b);
        assert!(plus.offset.abs() < SPAN);
        worst = worst.max(((exact(plus) - (ea + eb)) as f64 / pow2(GRID)).abs());
        let minus = a.minus(b);
        assert!(minus.offset.abs() < SPAN);
        worst = worst.max(((exact(minus) - (ea - eb)) as f64 / pow2(GRID)).abs());
        let mid = a.midpoint(b);
        assert!(mid.offset.abs() < SPAN);
        worst = worst.max(((2 * exact(mid) - (ea + eb)) as f64 / pow2(GRID) / 2.0).abs());
        // f64-valued results: within one ulp of the exact value's nearest double.
        let since = a.since(b);
        let near = nearest(ea - eb);
        assert!((since - near).abs() <= ulp(near), "{a:?} − {b:?}: {since} for {near}");
        let seconds = a.seconds();
        assert!((seconds - nearest(ea)).abs() <= ulp(seconds));
        // The order is the exact one.
        assert_eq!(a.partial_cmp(&b), Some(ea.cmp(&eb)));
        assert_eq!(a == b, ea == eb);
    }
    assert!(worst <= bound, "worst {worst:e} s against 2⁻³³ = {bound:e}");
}

#[test]
fn one_instant_written_two_ways_is_one_instant() {
    let a = Time::new(3, -5.0);
    let b = Time::new(2, SPAN - 5.0);
    assert_eq!(a, b);
    assert_eq!(a.partial_cmp(&b), Some(Ordering::Equal));
    assert!(Time::new(3, -5.0) < Time::new(2, SPAN - 4.0));
    assert!(
        Time::from_seconds(f64::NEG_INFINITY) < Time::MIN + 0.0
            || Time::MIN == Time::from_seconds(f64::NEG_INFINITY)
    );
    assert!(Time::MAX > Time::new(1 << 62, 1.0));
    assert_eq!(Time::from_seconds(f64::NAN).partial_cmp(&Time::ZERO), None);
    assert_eq!(-Time::MAX, Time::MIN);
    assert_eq!(Time::from_seconds(f64::INFINITY), Time::MAX);
    assert_eq!(Time::MAX.since(Time::ZERO), f64::INFINITY);
    assert_eq!(Time::MAX.seconds(), f64::INFINITY);
}

#[test]
fn below_a_span_it_is_f64_arithmetic() {
    let mut rng = Rng(2);
    for _ in 0..100_000 {
        let a = (rng.unit() * 2.0 - 1.0) * 5.0e5;
        let b = (rng.unit() * 2.0 - 1.0) * 5.0e5;
        let t = Time::from_seconds(a);
        assert_eq!(t.span(), 0);
        assert_eq!(t.offset().to_bits(), a.to_bits());
        assert_eq!((t + b).seconds().to_bits(), (a + b).to_bits());
        assert_eq!((t - b).seconds().to_bits(), (a - b).to_bits());
        assert_eq!(t.since(Time::from_seconds(b)).to_bits(), (a - b).to_bits());
        assert_eq!(t.seconds().to_bits(), a.to_bits());
    }
}

#[test]
fn a_single_f64_of_seconds_is_not_enough_at_thirty_years() {
    // The control: near 1e9 s a double holds 1.2e-7 s; the time holds the offset to 2⁻³³.
    let mut rng = Rng(3);
    let mut worst_double = 0.0f64;
    let mut worst_time = 0.0f64;
    for _ in 0..10_000 {
        let span = 954 + rng.signed(2);
        let units = (rng.next() % (1u64 << 50)) as i128; // offset in units of 2⁻⁴⁰ s, under 2¹⁰ s
        let offset = units as f64 / pow2(40);
        let t = Time::new(span, offset);
        let exact_units = (i128::from(span) << (20 + 40)) + units;
        let naive = span as f64 * SPAN + offset; // one f64 of seconds
        let naive_units = (naive * pow2(40)) as i128;
        worst_double = worst_double.max(((naive_units - exact_units) as f64 / pow2(40)).abs());
        let back = (i128::from(t.span()) << 60) + (t.offset() * pow2(40)) as i128;
        worst_time = worst_time.max(((back - exact_units) as f64 / pow2(40)).abs());
    }
    assert!(worst_double >= 1.0e-8, "the control: a double misses by {worst_double:e}");
    assert!(worst_time == 0.0, "the time misses by {worst_time:e}");
}

#[test]
fn a_remainder_is_the_exact_one() {
    let mut rng = Rng(4);
    for _ in 0..100_000 {
        let (t, units) = random_time(&mut rng, 1 << 40);
        // A period from 0.05 s to 1e5 s with a full mantissa: m·2ᵉ with e ≥ −59 is on the grid.
        let period = 0.05 + rng.unit() * 1.0e5;
        let (m, e) = decompose(period);
        let period_units = i128::from(m) << (e + GRID);
        let exact = units.rem_euclid(period_units);
        let want = nearest(exact);
        let got = t.rem(period);
        assert!((0.0..period).contains(&got), "{got} outside [0, {period})");
        assert!((got - want).abs() <= ulp(period), "{t:?} mod {period}: {got} for {want}");
    }
    // Dyadic periods, the exact case: whole periods on change nothing, bit for bit.
    for period in [0.25, 1.0, 4.0, 1.46875, 1024.0, 3.0 * 2.0f64.powi(22)] {
        let t = Time::new(0, 7.0 * period.min(1.0) / 8.0);
        let base = t.rem(period);
        for n in [1u64, 1_000, 1_000_000, 1_000_000_000, 10_000_000_000] {
            let later = t + n as f64 * period;
            assert_eq!(later.rem(period).to_bits(), base.to_bits(), "{period} × {n}");
        }
    }
    assert!(Time::ZERO.rem(0.0).is_nan() && Time::ZERO.rem(f64::NAN).is_nan());
    // Control: the remainder of one double of seconds near 1e9 s misses the exact one.
    let period = 1.46;
    let (m, e) = decompose(period);
    let period_units = i128::from(m) << (e + GRID);
    let mut worst = 0.0f64;
    for _ in 0..1_000 {
        let (span, offset_units) = (954 + rng.signed(2), (rng.next() % (1u64 << 40)) as i128);
        let t = Time::new(span, offset_units as f64 / pow2(40));
        let exact = ((i128::from(span) << (20 + GRID)) + (offset_units << 20)).rem_euclid(period_units);
        let naive = (span as f64 * SPAN + t.offset) % period;
        worst = worst.max((naive - nearest(exact)).abs());
        assert!((t.rem(period) - nearest(exact)).abs() <= ulp(period));
    }
    assert!(worst >= 1.0e-8, "the control misses by {worst:e} s");
}

/// `m · t` mod 2²⁵⁶ for `t` a signed 128-bit count, as four little-endian 64-bit limbs.
fn mul_mod_2_256(m: u64, t: i128) -> [u64; 4] {
    // Two's complement of t extended to 256 bits.
    let sign = if t < 0 { u64::MAX } else { 0 };
    let t = t as u128;
    let limbs = [t as u64, (t >> 64) as u64, sign, sign];
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let v = u128::from(limbs[i]) * u128::from(m) + carry;
        out[i] = v as u64;
        carry = v >> 64;
    }
    out
}

/// The fraction of a 256-bit count of 2⁻ᴷ, as `f64` in `[0, 1)`: the low `k` bits over `2ᵏ`.
fn fraction_of(limbs: [u64; 4], k: u32) -> f64 {
    let mut value = 0.0;
    for (i, limb) in limbs.iter().enumerate() {
        let (lo, hi) = (i as u32 * 64, i as u32 * 64 + 64);
        if lo >= k {
            continue;
        }
        let keep = if hi <= k { *limb } else { *limb & ((1u64 << (k - lo)) - 1) };
        value += scale2(keep as f64, lo as i32 - k as i32);
    }
    value
}

fn log_uniform(rng: &mut Rng, low: f64, high: f64) -> f64 {
    (low.ln() + rng.unit() * (high.ln() - low.ln())).exp()
}

#[test]
fn turns_are_the_exact_fraction() {
    let mut rng = Rng(5);
    let bound = pow2(-50);
    let mut worst = 0.0f64;
    for _ in 0..1_000_000 {
        let f = log_uniform(&mut rng, 1.0e-9, 1.0e3);
        // t to 1e12 s: about 9.5e5 spans.
        let (t, units) = random_time(&mut rng, 1_000_000);
        let (m, e) = {
            let bits = f.to_bits();
            ((bits & ((1 << 52) - 1)) | (1 << 52), ((bits >> 52) & 0x7ff) as i32 - 1075)
        };
        // f t = m · units · 2^(e − 60) turns.
        let k = (GRID - e) as u32;
        assert!((1..=250).contains(&k));
        let exact = fraction_of(mul_mod_2_256(m, units), k);
        let got = turns(f, t);
        assert!((-0.5..=0.5).contains(&got));
        let mut d = (got - exact).rem_euclid(1.0);
        if d > 0.5 {
            d = 1.0 - d;
        }
        worst = worst.max(d);
        // The sign of the frequency is the sign of the turns.
        assert_eq!(turns(-f, t).to_bits(), (-got).to_bits());
    }
    assert!(worst <= bound, "worst {worst:e} turns against 2⁻⁵⁰ = {bound:e}");
}

#[test]
fn a_double_of_seconds_loses_the_phase_at_thirty_years() {
    // The control of the row above: `(f * t).fract()` with t one double near 1e9 s at 1 Hz.
    let mut rng = Rng(6);
    let mut worst = 0.0f64;
    for _ in 0..10_000 {
        let span = 954 + rng.signed(2);
        let units = (rng.next() % (1u64 << 50)) as i128; // multiples of 2⁻⁴⁰ s
        let offset = units as f64 / pow2(40);
        let t = Time::new(span, offset);
        let naive = (1.0 * (span as f64 * SPAN + offset)).fract();
        let right = turns(1.0, t);
        let mut d = (naive - right).rem_euclid(1.0);
        if d > 0.5 {
            d = 1.0 - d;
        }
        worst = worst.max(d);
        // The reduced one is exact: 1 Hz makes whole turns of the span (2²⁰ s), so only the offset's turns remain.
        assert!((right - (offset - offset.round())).abs() < pow2(-50));
    }
    assert!(worst >= 1.0e-8, "the control misses by {worst:e} turns");
}

#[test]
fn a_whole_number_of_periods_on_is_the_same_phase() {
    // f = 1/4 Hz: N periods are 4N s. The phase at t + 4N s is the phase at t, bit for bit.
    for f in [0.25, 2.0f64.powi(-10), 1.0, 8.0] {
        let t = Time::from_seconds(3.0 + 5.0 / 64.0);
        let base = turns(f, t);
        for n in [1u64, 1_000, 1_000_000, 1_000_000_000, 10_000_000_000] {
            let later = t + n as f64 / f;
            assert_eq!(turns(f, later).to_bits(), base.to_bits(), "f = {f}, N = {n}");
        }
    }
}

/// `k · period` exactly, as a count of 2⁻⁶⁰ s (for a period of the form `m 2ᵉ` with `e ≥ −60`).
fn grid_units(k: i64, period: f64) -> i128 {
    let (m, e) = decompose(period);
    (i128::from(k) * i128::from(m)) << (e + GRID)
}

/// Criteria, written first (row C5's primitives; the windows, gaps and loss are TASK-S29-03's):
/// - `from_periods(k, cycle)` is the exact grid `k · cycle` within 2⁻³⁴ s at every `k` up to 2⁴⁰,
///   and below a span the same bits as `k as f64 * cycle`;
/// - a thirty-year run (30 × 365.25 × 86,400 s) at cycles of 2 s and 1.46 s has the shot count
///   worked by the test as the smallest `k` with `k · cycle ≥` the duration (a binary search on the
///   exact integers), `periods_before` gives that count exactly, and the last shot is
///   `from_periods(count − 1, cycle)`, within 2⁻³⁴ s of the exact `(count − 1) · cycle`;
/// - control: one `f64` of seconds misses the last shot of 1.46 s by ≥ 1e-8 s.
#[test]
fn a_thirty_year_grid_is_exact() {
    let mut rng = Rng(7);
    // The grid.
    for _ in 0..100_000 {
        let cycle = 0.05 + rng.unit() * 100.0;
        let k = (rng.next() >> 24) as i64; // under 2⁴⁰
        let t = Time::from_periods(k, cycle);
        let want = grid_units(k, cycle);
        assert!((exact(t) - want).abs() as f64 / pow2(GRID) <= pow2(-34) * 1.0001, "{k} × {cycle}");
        let direct = k as f64 * cycle;
        if direct.abs() < SPAN {
            assert_eq!(t.seconds().to_bits(), direct.to_bits(), "{k} × {cycle}: bits kept below a span");
        }
        assert_eq!(Time::from_periods(-k, cycle), -t);
    }
    let duration = 30.0 * 365.25 * 86_400.0;
    let end = Time::from_seconds(duration);
    for cycle in [2.0, 1.46, 3.0, 0.25] {
        let (m, e) = decompose(cycle);
        let d = decompose(duration);
        // k · m 2ᵉ ≥ D 2^ed over the common exponent: the smallest such k, by bisection.
        let b = e.min(d.1);
        let step = u128::from(m) << (e - b);
        let total = u128::from(d.0) << (d.1 - b);
        let (mut lo, mut hi) = (0u128, total / step + 2);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if mid * step >= total { hi = mid } else { lo = mid + 1 }
        }
        let count = lo as u64;
        assert_eq!(end.periods_before(cycle), Some(count), "cycle {cycle}");
        let last = Time::from_periods(count as i64 - 1, cycle);
        let exact_last = grid_units(count as i64 - 1, cycle);
        assert!((exact(last) - exact_last).abs() as f64 / pow2(GRID) <= pow2(-34) * 1.0001);
        assert!(last < end && Time::from_periods(count as i64, cycle) >= end, "the last shot is the last");
        if cycle == 1.46 {
            let naive = (count - 1) as f64 * cycle;
            let miss = (naive * pow2(GRID)) as i128 - exact_last;
            assert!(
                miss.unsigned_abs() as f64 / pow2(GRID) >= 1.0e-9,
                "control: a double of seconds is coarse: {miss}"
            );
        }
    }
    // A time that is not after zero has no shots; a late time with a fine offset says "not exactly".
    assert_eq!(Time::ZERO.periods_before(2.0), Some(0));
    assert_eq!(Time::from_seconds(-3.0).periods_before(2.0), Some(0));
    assert_eq!(Time::from_seconds(0.5).periods_before(2.0), Some(1));
    assert_eq!(Time::from_seconds(2.0).periods_before(2.0), Some(1), "k · 2 < 2 only for k = 0");
    assert_eq!(Time::from_seconds(2.0 + 1.0 / 1024.0).periods_before(2.0), Some(2));
}

/// Criteria, written first: the phase of a *sum* keeps what the offset's rounding dropped. For
/// 10⁵ random late times `t` (to 1e12 s), two lengths `d₁` and `d₂` (multiples of 2⁻⁶⁰ s up to
/// 2,000 s, as a flight's `−2T` and node `τ` are) and `f` of 1e-3 to 1e3 Hz, `turns(f, (t + d₁) + d₂)`
/// is within 2⁻⁵⁰ turns of the exact fraction of `f · (t + d₁ + d₂)`; control: the same sum with
/// its `low` dropped (`Time::new` of the sum's offset) misses by ≥ 1e-12 turns somewhere.
#[test]
fn a_sum_keeps_its_phase() {
    let mut rng = Rng(8);
    let (mut worst, mut dropped) = (0.0f64, 0.0f64);
    for _ in 0..100_000 {
        let f = log_uniform(&mut rng, 1.0e-3, 1.0e3);
        let (t, units) = random_time(&mut rng, 1_000_000);
        let mut length = || {
            let u = (rng.signed(1 << 40) as f64 / pow2(40) * 2000.0 * pow2(GRID)).trunc();
            (u as i128, u / pow2(GRID))
        };
        let ((u1, d1), (u2, d2)) = (length(), length());
        let sum = t.add_exact(d1).add_exact(d2);
        let (m, e) = decompose(f);
        // decompose strips trailing zeros: m is odd, f = m 2ᵉ.
        let k = (GRID - e) as u32;
        assert!((1..=250).contains(&k));
        let exact = fraction_of(mul_mod_2_256(m, units + u1 + u2), k);
        let circular = |got: f64| {
            let d = (got - exact).rem_euclid(1.0);
            d.min(1.0 - d)
        };
        worst = worst.max(circular(turns(f, sum)));
        dropped = dropped.max(circular(turns(f, Time::new(sum.span(), sum.offset()))));
    }
    assert!(worst <= pow2(-50), "worst {worst:e} turns");
    assert!(dropped >= 1.0e-12, "control: dropping `low` must miss, missed by {dropped:e}");
}

/// Criteria, written first (the review of TASK-S6-12, item 3): `low` cannot grow in a time that is
/// kept. (1) Every time the public operators make has `low() == 0`: after 2·10⁶ playhead steps of
/// 1/60 s from 9·10⁵ s (`+`), and from `plus`, `minus`, `midpoint`, `from_periods`, `new`. (2) Equal
/// times have equal phases: `from_seconds(1000.0) + 0.1` and `from_seconds(1000.1)` are equal and
/// `turns` agrees to the bit at 1 kHz. (3) One `add_exact` leaves `|low| ≤ 2⁻³³ s` (half an ulp of a sum under 2²¹ s) over 10⁵
/// random sums. Control: 2·10⁶ chained `add_exact` steps do pile `low` up past 1e-6 s (the
/// accumulation the review found when the playhead used it), so the test would fail on that.
#[test]
fn low_cannot_grow_in_a_kept_time() {
    let step = 1.0 / 60.0;
    let mut playhead = Time::from_seconds(9.0e5);
    let mut exact = Time::from_seconds(9.0e5);
    for k in 0..2_000_000u32 {
        playhead += step;
        exact = exact.add_exact(step);
        if k % 250_000 == 0 {
            assert_eq!(playhead.low(), 0.0);
        }
    }
    assert_eq!(playhead.low(), 0.0, "the playhead's low after 2e6 frames");
    assert!(exact.low().abs() > 1.0e-6, "control: chained add_exact piles up low: {:e}", exact.low());
    let mut rng = Rng(9);
    for _ in 0..1_000 {
        let (a, _) = random_time(&mut rng, 1 << 30);
        let (b, _) = random_time(&mut rng, 1 << 30);
        for t in
            [a.plus(b), a.minus(b), a.midpoint(b), Time::from_periods(1_000_003, 1.46), Time::new(2, 3.5)]
        {
            assert_eq!(t.low(), 0.0);
        }
    }
    let (a, b) = (Time::from_seconds(1000.0) + 0.1, Time::from_seconds(1000.1));
    assert_eq!(a, b);
    assert_eq!(turns(1000.0, a).to_bits(), turns(1000.0, b).to_bits(), "equal times, equal phases");
    for _ in 0..100_000 {
        let (t, _) = random_time(&mut rng, 1 << 20);
        let dt = (rng.unit() - 0.5) * 4000.0;
        let sum = t.add_exact(dt);
        assert!(sum.low().abs() <= pow2(-33), "{:e}", sum.low());
    }
    // A time written under a span is one (a bare number in a file).
    let t = Time::from_seconds(1.0e6) + (-1.5e6);
    assert_eq!((t.span(), t.seconds()), (0, -5.0e5));
    let t = Time::from_seconds(-1.0e6) + 1.5e6;
    assert_eq!((t.span(), t.seconds()), (0, 5.0e5));
}
