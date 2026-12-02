//! Rows C2 and C3 of `docs/slices/S29.md` §3, and the time's own edge cases.
//!
//! Criteria, written before measuring:
//! - **C2** over 10⁵ random times to ±2⁴⁰ spans whose offsets are multiples of 2⁻⁶⁰ s (so the test's
//!   `i128` count of 2⁻⁶⁰ s holds them exactly): every `Time`-valued result (`+ f64`, `plus`,
//!   `minus`, `midpoint`) is within 2⁻³³ s of the exact value; every `f64`-valued one (`since`,
//!   `seconds`, `rem`) is within one ulp of it (`rem`: of the period); `cmp` is the exact order,
//!   including equal instants written two ways; offsets stay under a span. Control: one `f64` of
//!   seconds misses by ≥ 1e-8 s at 1e9 s.
//! - **C3** over 10⁵ `(f, t)` with `f` log-uniform in 1e-9 to 1e3 Hz and `t` to 1e12 s:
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
    (Time { span, offset }, exact(Time { span, offset }))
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
    for _ in 0..100_000 {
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
    let a = Time { span: 3, offset: -5.0 };
    let b = Time { span: 2, offset: SPAN - 5.0 };
    assert_eq!(a, b);
    assert_eq!(a.partial_cmp(&b), Some(Ordering::Equal));
    assert!(Time { span: 3, offset: -5.0 } < Time { span: 2, offset: SPAN - 4.0 });
    assert!(
        Time::from_seconds(f64::NEG_INFINITY) < Time::MIN + 0.0
            || Time::MIN == Time::from_seconds(f64::NEG_INFINITY)
    );
    assert!(Time::MAX > Time { span: 1 << 62, offset: 1.0 });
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
        let t = Time { span, offset: offset_units as f64 / pow2(40) };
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
    for _ in 0..100_000 {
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
