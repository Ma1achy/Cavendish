//! Time without limit: a point or a length on the scene's clock as a whole number of spans and a
//! small offset, and the phase of a periodic law reduced exactly (`docs/slices/S29.md` §2, rows
//! C2 to C4).
//!
//! **Why not one `f64` of seconds.** A double has 53 bits. At a million seconds that leaves
//! 1.2e-10 s; at 30 years (1e9 s) it leaves 6e-8 s, and `2π·f·t` loses its digits long before
//! that: at `f = 1 Hz` and `t = 1e9 s` the phase is known to 1e-7 turns. A scene that runs for
//! years must keep every instant, and every periodic closed form must keep its phase, to the
//! same bound as a scene of a minute.
//!
//! **The form.** [`Time`] is `span · SPAN + offset` seconds, with [`SPAN`] = 2²⁰ s (12 d 3 h
//! 16 min 16 s), `span` an `i64` and `offset` an `f64` with `|offset| < SPAN`.
//! - *Bits kept.* A seconds value with `|t| < SPAN` is `Time { span: 0, offset: t }`, and every
//!   operation on such times is today's `f64` operation, bit for bit. The longest timeline the
//!   scenes hold today (1e6 s) is under a span.
//! - *Resolution everywhere.* Inside one flight the read adds a node's `τ ≤ 2,000 s` to a launch,
//!   so an offset stays under 2²¹ and its ulp is at most 2⁻³²: **one rounding is at most 2⁻³³ s
//!   = 1.16e-10 s at any instant of any run**.
//! - *Range.* `|span| < 2⁶³`: 9.7e24 s. `i64::MIN` and `i64::MAX` spans are the two infinities
//!   ([`Time::MIN`], [`Time::MAX`]).
//! - *Not unique.* `(1, −5)` and `(0, SPAN − 5)` are the same instant, so equality and order are
//!   by the exact value ([`Time`] has no `Hash`).
//!
//! **Phases.** [`turns`]`(f, t)` is the fractional part of `f·t` in turns, within **2⁻⁵⁰ turns**
//! (5.6e-15 rad) of the exact fraction at any `t`: the span's part is formed exactly in `i128`
//! (`f = m·2ᵉ`, so `f·span·2²⁰ = m·span·2^(e+20)`, whose whole turns are dropped by a mask) and
//! rounded once; the offset's is Dekker's exact two-product. Hand the result to
//! [`crate::trig`]: the reading `N` whole periods on is then the reading now, bit for bit, for any
//! `f` whose period is a dyadic number of seconds. [`Time::rem`] does the same for a period in
//! seconds (a repeating motion).
//!
//! Everything here uses `+ − × ÷` and `%` of `f64` and integers only: the same bits on every
//! platform, in the page.

use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Neg, Sub, SubAssign};

/// The length of one span, seconds: 2²⁰ = 1,048,576.
pub const SPAN: f64 = 1_048_576.0;

/// A point or a length on the scene's clock: `span · SPAN + offset` seconds. Seconds in the
/// scene's own frame; see the module's documentation for the form and its bounds. The default is
/// [`Time::ZERO`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Time {
    /// Whole spans of [`SPAN`] seconds.
    span: i64,
    /// Seconds within the span's frame, `|offset| < SPAN` (or NaN, for a time that is not one).
    offset: f64,
    /// What an offset's roundings left out: `span · SPAN + offset + low` is the exact value. It is
    /// **zero for every time the public operators make** (`+`, `-`, `plus`, `minus`, `midpoint`,
    /// `from_periods`, `new`, `from_seconds`, the serde form), so equal times have equal phases and
    /// the playhead cannot accumulate it. Only [`Time::add_exact`] sets it, once per call (so
    /// `|low| ≤ 2⁻³³ s` for each call (half an ulp of a sum under 2²¹ s): a flight node's time, `launch + τ` with
    /// `launch = readout − 2T`, carries at most two). [`turns`], [`Time::rem`] and
    /// [`Time::since_exact`] read it; order, equality, [`Time::since`] and [`Time::seconds`] do not,
    /// so that every operation on times under a span stays today's `f64` operation, bit for bit.
    low: f64,
}

/// `2ⁿ` as an `f64`, `n` in the normal range (-1022..=1023).
fn pow2(n: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&n));
    f64::from_bits(((n + 1023) as u64) << 52)
}

/// `x · 2ⁿ` for any `n`, exact unless the result is subnormal or overflows.
fn scale2(mut x: f64, mut n: i32) -> f64 {
    while n > 1000 {
        x *= pow2(1000);
        n -= 1000;
    }
    while n < -1000 {
        x *= pow2(-1000);
        n += 1000;
    }
    x * pow2(n)
}

/// `a + b = s + e` exactly (Knuth).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `a · b = p + q` exactly (Dekker, no fused multiply-add: the same bits on every target).
fn two_product(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2²⁷ + 1
    let split = |x: f64| {
        let c = SPLIT * x;
        let hi = c - (c - x);
        (hi, x - hi)
    };
    let p = a * b;
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

/// The sum of `parts`, as if computed in twice the working precision and rounded once
/// (Ogita–Rump–Oishi's `Sum2`): within `ulp/2 + 2⁻¹⁰⁶ Σ|part|` of the exact sum.
fn sum2(parts: &[f64]) -> f64 {
    let (mut s, mut c) = (0.0, 0.0);
    for &p in parts {
        let (t, e) = two_sum(s, p);
        s = t;
        c += e;
    }
    s + c
}

/// The sign of `hi + lo` where `|lo|` is less than `ulp(hi)` whenever `hi` is not zero.
fn sign_of(hi: f64, lo: f64) -> Option<Ordering> {
    if hi == 0.0 { lo.partial_cmp(&0.0) } else { hi.partial_cmp(&0.0) }
}

/// An `i128` as at most three doubles whose sum is exactly it.
fn split_i128(mut x: i128) -> [f64; 3] {
    let mut out = [0.0; 3];
    for slot in &mut out {
        let part = x as f64;
        *slot = part;
        // `part` is within 2⁷⁴ of `x` at most, and exact in `i128` below 2¹²⁷.
        x -= part as i128;
    }
    out
}

impl Time {
    /// The start of the clock.
    pub const ZERO: Self = Self { span: 0, offset: 0.0, low: 0.0 };
    /// Later than every time: what `f64::INFINITY` is as seconds.
    pub const MAX: Self = Self { span: i64::MAX, offset: 0.0, low: 0.0 };
    /// Earlier than every time: what `f64::NEG_INFINITY` is as seconds.
    pub const MIN: Self = Self { span: i64::MIN, offset: 0.0, low: 0.0 };

    /// The time `span · SPAN + offset` seconds, normalised to `|offset| < SPAN` (exactly: whole
    /// spans are moved from the offset into the count). A span past the `i64` saturates to the
    /// infinities; an offset that is NaN stays NaN.
    #[must_use]
    pub fn new(span: i64, offset: f64) -> Self {
        if offset.is_nan() || (offset.abs() < SPAN && span.unsigned_abs() != 1) {
            return Self { span, offset, low: 0.0 };
        }
        if offset.abs() < SPAN {
            return Self::saturating(i128::from(span), offset).without_low();
        }
        if offset.is_infinite() {
            return if offset > 0.0 { Self::MAX } else { Self::MIN };
        }
        // `offset / SPAN` is exact (a power of two); the truncated count and the remainder are
        // exact too, the remainder being a multiple of `ulp(offset)` smaller than `SPAN`.
        let k = (offset / SPAN).trunc();
        let rest = offset - k * SPAN;
        Self::saturating(i128::from(span) + k as i128, rest)
    }

    /// The same time with `low` as what its offset's roundings left out.
    fn with_low(mut self, low: f64) -> Self {
        self.low += low;
        self
    }

    /// The same time with no `low`: what every public operator returns.
    const fn without_low(mut self) -> Self {
        self.low = 0.0;
        self
    }

    /// What the offset's roundings left out, seconds: zero for every time the public operators
    /// make; see the field's documentation. `|low| ≤ 2⁻³³ s` per [`Time::add_exact`].
    #[must_use]
    pub const fn low(self) -> f64 {
        self.low
    }

    /// A normalised time from a wide span count.
    fn saturating(span: i128, offset: f64) -> Self {
        match i64::try_from(span) {
            // One span and an offset of the other sign is a time under a span: written as one, so
            // that it is a bare number in a file (`Time::from_seconds(1e6) + -1.5e6`).
            Ok(1) if offset < 0.0 => {
                let (s, e) = two_sum(offset, SPAN);
                Self { span: 0, offset: s, low: e }
            }
            Ok(-1) if offset > 0.0 => {
                let (s, e) = two_sum(offset, -SPAN);
                Self { span: 0, offset: s, low: e }
            }
            Ok(span) if span != i64::MIN && span != i64::MAX => Self { span, offset, low: 0.0 },
            _ if span > 0 => Self::MAX,
            _ => Self::MIN,
        }
    }

    /// The time at `seconds`: exact, `Time { span: 0, offset: seconds }` below a span. `±∞` are
    /// [`Time::MAX`] and [`Time::MIN`]; NaN is a time that compares as nothing.
    #[must_use]
    pub fn from_seconds(seconds: f64) -> Self {
        Self::new(0, seconds)
    }

    /// Whole spans: the integer part of the clock.
    #[must_use]
    pub const fn span(self) -> i64 {
        self.span
    }

    /// The seconds beyond the whole spans; `|offset| < SPAN`.
    #[must_use]
    pub const fn offset(self) -> f64 {
        self.offset
    }

    /// Whether this is an ordinary time: neither infinite nor NaN.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.span != i64::MIN && self.span != i64::MAX && self.offset.is_finite()
    }

    /// `self` limited to `min..=max`; a time that is NaN stays NaN.
    #[must_use]
    pub fn clamp(self, min: Self, max: Self) -> Self {
        if self < min {
            min
        } else if self > max {
            max
        } else {
            self
        }
    }

    /// The nearest `f64` of seconds (one rounding): `offset` itself for a time under a span, the
    /// bits the old `f64` clock held.
    #[must_use]
    pub fn seconds(self) -> f64 {
        if self.span == 0 { self.offset } else { self.since(Self::ZERO) }
    }

    /// `self − other` seconds, rounded once (the span difference times [`SPAN`] first, then the
    /// offsets, summed as if in twice the precision). Infinite when either is, as `f64` is.
    #[must_use]
    pub fn since(self, other: Self) -> f64 {
        if self.span == other.span {
            return self.offset - other.offset;
        }
        let infinity = |t: Self| t.span == i64::MAX || t.span == i64::MIN;
        if infinity(self) || infinity(other) {
            let sign = |t: Self| match t.span {
                i64::MAX => 1.0,
                i64::MIN => -1.0,
                _ => 0.0,
            };
            return (sign(self) - sign(other)) * f64::INFINITY;
        }
        let d = i128::from(self.span) - i128::from(other.span);
        let [a, b, c] = split_i128(d);
        sum2(&[a * SPAN, b * SPAN, c * SPAN, self.offset, -other.offset])
    }

    /// [`Self::since`] with what the offsets' roundings left out (`low`) included: the exact
    /// difference of two times that were formed by sums, rounded once. For the phase of a node
    /// relative to its flight's readout.
    #[must_use]
    pub fn since_exact(self, other: Self) -> f64 {
        let low = self.low - other.low;
        if self.span == other.span {
            return sum2(&[self.offset, -other.offset, low]);
        }
        let d = i128::from(self.span) - i128::from(other.span);
        let [a, b, c] = split_i128(d);
        sum2(&[a * SPAN, b * SPAN, c * SPAN, self.offset, -other.offset, low])
    }

    /// `self + other`, both as lengths: one rounding of the offsets' sum.
    #[must_use]
    pub fn plus(self, other: Self) -> Self {
        let (offset, _rounded) = two_sum(self.offset, other.offset);
        Self::saturating_sum(self.span, other.span, offset).without_low()
    }

    /// `self − other` as a time: one rounding of the offsets' difference. (`self − other` with
    /// the operator is [`Time::since`], in seconds.)
    #[must_use]
    pub fn minus(self, other: Self) -> Self {
        self.plus(-other)
    }

    /// The sum of two span counts and an offset that may be up to two spans out.
    fn saturating_sum(a: i64, b: i64, offset: f64) -> Self {
        let span = i128::from(a) + i128::from(b);
        let k = (offset / SPAN).trunc();
        let rest = if offset.is_finite() { offset - k * SPAN } else { offset };
        let k = if offset.is_finite() { k as i128 } else { 0 };
        Self::saturating(span + k, rest)
    }

    /// `k` whole periods of `period` seconds, the grid `k · period` of a regular schedule: the
    /// exact product `k · m · 2ᵉ` formed in `i128` and rounded once, so below a span it is today's
    /// correctly rounded `k as f64 * period`, bit for bit, and past a span the offset is within
    /// 2⁻³⁴ s of the exact grid however late. Not a time for a `period` that is not finite.
    #[must_use]
    pub fn from_periods(k: i64, period: f64) -> Self {
        if !period.is_finite() {
            return Self { span: 0, offset: f64::NAN, low: 0.0 };
        }
        if k == 0 || period == 0.0 {
            return Self::ZERO;
        }
        let (negative, period) = ((k < 0) != (period < 0.0), period.abs());
        let (m, e) = decompose(period);
        let p = i128::from(k).abs() * i128::from(m); // < 2¹¹⁶
        let magnitude = if e >= 20 {
            // A whole number of spans: p · 2^(e − 20).
            let up = (e - 20) as u32;
            if up >= 127 || p.leading_zeros() <= up { Self::MAX } else { Self::saturating(p << up, 0.0) }
        } else {
            let shift = (20 - e) as u32; // p · 2ᵉ = (p / 2^shift) spans
            if shift >= 127 {
                // Under a span and a rounding of p: p · 2ᵉ with p < 2¹¹⁶ and e < −107.
                Self { span: 0, offset: scale2(p as f64, e), low: 0.0 }
            } else {
                let span = p >> shift;
                let rest = p - (span << shift);
                let offset = rest as f64;
                Self::saturating(span, scale2(offset, e)).without_low()
            }
        };
        if negative { -magnitude } else { magnitude }
    }

    /// How many shots a regular schedule of `period` seconds takes before `self`: the number of
    /// whole `k ≥ 0` with `k · period < self`, that is `⌈self / period⌉`, worked exactly in
    /// integers (so a thirty-year timeline's count is the true count). `None` when the exact
    /// numbers do not fit 128 bits (an offset finer than about 2⁻⁶⁰ s next to a late span), where
    /// the caller falls back to the rounded quotient. Zero for a time that is not after zero.
    #[must_use]
    pub fn periods_before(self, period: f64) -> Option<u64> {
        if !(period > 0.0 && period.is_finite() && self.is_finite()) {
            return None;
        }
        if self <= Self::ZERO {
            return Some(0);
        }
        // self = (span · 2²⁰ + offset), period = m 2ᵉ: put both over 2^b, b the lower exponent.
        let (m, e) = decompose(period);
        let (mo, eo) = if self.offset == 0.0 { (0, 20) } else { decompose(self.offset.abs()) };
        let b = e.min(eo).min(20);
        let up = |x: u128, from: i32| -> Option<u128> {
            x.checked_shl((from - b) as u32).filter(|y| y >> (from - b) as u32 == x)
        };
        let span = u128::from(self.span.unsigned_abs());
        let a_span = up(span, 20)?;
        let a_offset = up(u128::from(mo), eo)?;
        let total: u128 = if self.span >= 0 {
            if self.offset >= 0.0 { a_span.checked_add(a_offset)? } else { a_span.checked_sub(a_offset)? }
        } else {
            // A negative span with an offset of either sign: the total is positive only for a
            // positive offset larger than the spans, which a normalised time never has.
            return Some(0);
        };
        let step = up(u128::from(m), e)?;
        // Smallest n with n · step ≥ total.
        let n = total.div_ceil(step);
        u64::try_from(n).ok()
    }

    /// The time halfway between `self` and `other`: the span difference halved exactly, the
    /// offsets averaged (one rounding).
    #[must_use]
    pub fn midpoint(self, other: Self) -> Self {
        let sum = i128::from(self.span) + i128::from(other.span);
        let (half, odd) = (sum.div_euclid(2), sum.rem_euclid(2));
        // (a + b)/2 = half·SPAN + odd·SPAN/2 + (oa + ob)/2.
        // Twice the offset, formed once: (oa + ob + odd·SPAN) rounded to at most 2⁻³² s, then halved
        // exactly, so the whole is within 2⁻³³ s.
        let (sum, e1) = two_sum(self.offset, other.offset);
        let (twice, e2) = two_sum(sum, if odd == 1 { SPAN } else { 0.0 });
        let offset = 0.5 * (twice + (e1 + e2));
        let k = (offset / SPAN).trunc();
        Self::saturating(half + k as i128, offset - k * SPAN).without_low()
    }

    /// The remainder of `self` after whole `period`s, in `[0, period)` seconds, from the exact
    /// value (the span's part through integer residues, the offset's through `fmod`, which is
    /// exact), summed and rounded once, within `ulp(period)`. A repeating motion's phase.
    ///
    /// For a `period` over 2⁹⁰ s (3.9e19 years) the result is `self` itself, or `period + self` if
    /// that is negative. Not a number for a period that is not positive and finite.
    #[must_use]
    #[allow(
        clippy::should_implement_trait,
        reason = "the S29 brief's name; the result is seconds, not a Time"
    )]
    pub fn rem(self, period: f64) -> f64 {
        if !(period > 0.0 && period.is_finite() && self.is_finite()) {
            return f64::NAN;
        }
        let (m, e) = decompose(period);
        // The span's part: `(span · 2²⁰) mod period`, as exact doubles that sum to it.
        let mut parts: Vec<f64> = Vec::with_capacity(6);
        let span = i128::from(self.span);
        if e <= 20 {
            // period = m 2ᵉ, with m odd: (span 2²⁰) mod period = 2ᵉ · ((span · 2^(20 − e)) mod m).
            let r = if m == 1 {
                0
            } else {
                let base = span.rem_euclid(i128::from(m)) as u128;
                (base * pow2_mod(20 - e, m)) % u128::from(m)
            };
            parts.push(scale2(r as f64, e));
        } else if e - 20 <= 70 {
            // period = 2²⁰ · M with M = m 2^(e−20) < 2¹²³.
            let big = i128::from(m) << (e - 20);
            let r = span.rem_euclid(big);
            parts.extend(split_i128(r).map(|x| x * SPAN));
        } else {
            // |span 2²⁰| < 2⁸³ < period.
            if span >= 0 {
                parts.extend(split_i128(span).map(|x| x * SPAN));
            } else {
                parts.push(period);
                parts.extend(split_i128(span).map(|x| x * SPAN));
            }
        }
        parts.push(self.offset % period);
        parts.push(self.low);
        let v = sum2(&parts);
        let k = (v / period).floor();
        parts.push(-k * period);
        let r = sum2(&parts);
        // A last guard for the edge: the result belongs to [0, period).
        if r < 0.0 {
            r + period
        } else if r >= period {
            r - period
        } else {
            r
        }
    }
}

/// `period = m · 2ᵉ` with `m` odd.
fn decompose(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let (biased, fraction) = (((bits >> 52) & 0x7ff) as i32, bits & ((1 << 52) - 1));
    let (m, e) = if biased == 0 { (fraction, -1074) } else { (fraction | (1 << 52), biased - 1075) };
    let tz = m.trailing_zeros();
    (m >> tz, e + tz as i32)
}

/// `2ⁿ mod m` for `n ≥ 0` and `0 < m < 2⁵³`.
fn pow2_mod(n: i32, m: u64) -> u128 {
    let m = u128::from(m);
    let (mut result, mut base, mut n) = (1 % m, 2 % m, n as u32);
    while n > 0 {
        if n & 1 == 1 {
            result = result * base % m;
        }
        base = base * base % m;
        n >>= 1;
    }
    result
}

/// The fraction of `f · t` turns, `f` in hertz and `t` on the clock, in `[−½, ½]`: within 2⁻⁵⁰
/// turns of the exact fractional part at any `t` and any finite `f` (see the module's
/// documentation). The sign convention is `f · t` itself: a negative frequency gives the negative
/// of the positive one's.
///
/// Hand it to [`crate::trig::sin_cos_turns`] (adding a phase in turns first). Not a number if
/// `f` or `t` is not finite.
#[must_use]
pub fn turns(f: f64, t: Time) -> f64 {
    if f == 0.0 {
        return 0.0;
    }
    if !(f.is_finite() && t.is_finite()) {
        return f64::NAN;
    }
    let (negative, f) = (f < 0.0, f.abs());
    let (m, e) = decompose(f);
    // The span's part: m · span · 2^(e + 20) turns, whole turns dropped.
    let x = i128::from(m) * i128::from(t.span);
    let k = -(e + 20);
    let from_span = if k <= 0 || x == 0 {
        0.0
    } else if k >= 127 {
        scale2(x as f64, -k)
    } else {
        let whole = 1i128 << k;
        let low = x.rem_euclid(whole);
        let signed = if low >= whole >> 1 { low - whole } else { low };
        scale2(signed as f64, -k)
    };
    // The offset's: f · offset = p + q exactly.
    let (p, q) = two_product(f, t.offset);
    let a = p - p.round();
    // `q` and the time's own `low` are tiny: f · low is under 1e-7 turns, its rounding far below 2⁻⁵⁰.
    let mut r = (from_span + a) + (q + f * t.low);
    r -= r.round();
    if negative { -r } else { r }
}

impl PartialEq for Time {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl PartialOrd for Time {
    /// By the exact value; `None` when either is NaN.
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.offset.is_nan() || other.offset.is_nan() {
            return None;
        }
        if self.span == other.span {
            return self.offset.partial_cmp(&other.offset);
        }
        let infinity = |t: &Self| t.span == i64::MAX || t.span == i64::MIN;
        if infinity(self) || infinity(other) {
            return self.span.partial_cmp(&other.span);
        }
        let d = i128::from(self.span) - i128::from(other.span);
        if d.abs() >= 3 {
            return d.partial_cmp(&0);
        }
        // d · SPAN + (a − b), the offsets' difference exactly as two doubles.
        let (s, e) = two_sum(self.offset, -other.offset);
        let (hi, err) = two_sum(d as f64 * SPAN, s);
        sign_of(hi, err + e)
    }
}

impl PartialEq<f64> for Time {
    /// Whether this is exactly `seconds` (a time under a span, or exactly that many seconds).
    fn eq(&self, seconds: &f64) -> bool {
        *self == Self::from_seconds(*seconds)
    }
}

impl PartialOrd<f64> for Time {
    /// By the exact value, as against a time of `seconds`.
    fn partial_cmp(&self, seconds: &f64) -> Option<Ordering> {
        self.partial_cmp(&Self::from_seconds(*seconds))
    }
}

impl Add<f64> for Time {
    type Output = Self;
    /// The time `seconds` later: the whole spans of `seconds` are added to the count exactly, and
    /// the rest to the offset, rounded once (at most 2⁻³³ s). For span 0 and a result under a
    /// span it is `f64` addition, bit for bit. The result has no `low` ([`Time::add_exact`] keeps it).
    fn add(self, seconds: f64) -> Self {
        self.add_exact(seconds).without_low()
    }
}

impl Time {
    /// [`Self::add`] that keeps the rounding of the offset's sum in `low` (at most ½ ulp), so that
    /// a phase taken from the result is that of the exact sum: for a flight's node time
    /// (`readout − 2T`, then `+ τ`) and nothing that is stored, sent or compared. Each call adds
    /// its own rounding to `low`; chaining many is not what it is for (`docs` of the field).
    #[must_use]
    pub fn add_exact(self, seconds: f64) -> Self {
        if !seconds.is_finite() {
            return if seconds.is_nan() {
                Self { span: self.span, offset: f64::NAN, low: 0.0 }
            } else if seconds > 0.0 {
                Self::MAX
            } else {
                Self::MIN
            };
        }
        let k = (seconds / SPAN).trunc();
        let rest = seconds - k * SPAN;
        let span = i128::from(self.span) + k as i128;
        let (offset, rounded) = two_sum(self.offset, rest);
        let j = (offset / SPAN).trunc();
        Self::saturating(span + j as i128, offset - j * SPAN).with_low(self.low + rounded)
    }
}

impl Sub<f64> for Time {
    type Output = Self;
    /// The time `seconds` earlier; see [`Add<f64>`](Time#impl-Add<f64>-for-Time).
    fn sub(self, seconds: f64) -> Self {
        self + (-seconds)
    }
}

impl AddAssign<f64> for Time {
    fn add_assign(&mut self, seconds: f64) {
        *self = *self + seconds;
    }
}

impl SubAssign<f64> for Time {
    fn sub_assign(&mut self, seconds: f64) {
        *self = *self - seconds;
    }
}

impl Sub for Time {
    type Output = f64;
    /// The seconds from `rhs` to `self`: [`Time::since`].
    fn sub(self, rhs: Self) -> f64 {
        self.since(rhs)
    }
}

impl Neg for Time {
    type Output = Self;
    fn neg(self) -> Self {
        match self.span {
            i64::MAX => Self::MIN,
            i64::MIN => Self::MAX,
            span => Self { span: -span, offset: -self.offset, low: -self.low },
        }
    }
}

impl std::fmt::Display for Time {
    /// Seconds as an `f64` is written below a span, like the plain number it was; a later time is
    /// written as its spans and its offset, which keep every digit.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.span {
            0 => std::fmt::Display::fmt(&self.offset, f),
            i64::MAX => f.write_str("inf"),
            i64::MIN => f.write_str("-inf"),
            span => write!(f, "{span} spans of {SPAN} s and {} s", self.offset),
        }
    }
}

impl From<f64> for Time {
    fn from(seconds: f64) -> Self {
        Self::from_seconds(seconds)
    }
}

#[cfg(test)]
mod tests;
