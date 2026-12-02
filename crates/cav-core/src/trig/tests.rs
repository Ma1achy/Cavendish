//! The portable trigonometry against a 40-digit reference and a double-double one, its large
//! arguments, its symmetries and its special values (C7, `docs/slices/S29.md` §3).
//!
//! Each criterion was written before measuring: within 1 ulp everywhere; one degree less in the
//! polynomials misses by at least 4 ulp; a whole number of turns added changes no bit, where the
//! radian form loses more than 1000 ulp at 10⁹ turns; the half-turn, odd and even symmetries hold
//! to the bit, the quarter-turn shift too away from the ties of the reduction.

use super::*;

/// Where the 40-digit reference is (`scripts/trig_turns_at_40_digits.py`).
const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../oracle/fixtures/trig/sin_cos_turns.txt");
/// The fixture's SHA-256, as the script printed it: a remade fixture fails here first.
const FIXTURE_SHA256: &str = "4531e452319f8818f3f94796027dba34e800e6b2f9174359a7e7a919813fa81a";
/// The dense sweep: this many points `i × 10⁻⁶` over a turn.
const SWEEP: usize = 1_000_000;

/// A double-double: `hi + lo` with `|lo| ≤ ulp(hi)/2`.
#[derive(Clone, Copy, Debug)]
struct Dd(f64, f64);

/// `a + b` exactly (Knuth's two-sum).
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    Dd(s, (a - (s - bb)) + (b - bb))
}

fn dd_add(a: Dd, b: Dd) -> Dd {
    let s = two_sum(a.0, b.0);
    let t = two_sum(a.1, b.1);
    let u = two_sum(s.0, s.1 + t.0);
    two_sum(u.0, u.1 + t.1)
}

/// The product, by `mul_add` (natively a fused or a correctly rounded library multiply-add: not
/// the Dekker product the module uses, so a fault there is not shared).
fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = a.0 * b.0;
    let e = a.0.mul_add(b.0, -p);
    two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
}

fn dd_div(a: Dd, d: f64) -> Dd {
    let q = a.0 / d;
    let p = q * d;
    let rest = dd_add(a, Dd(-p, -q.mul_add(d, -p)));
    two_sum(q, rest.0 / d)
}

/// `2π`, `√2/2` as double-doubles.
const TAU_DD: Dd = Dd(std::f64::consts::TAU, 2.4492935982947064e-16);
const HALF_SQRT2_DD: Dd = Dd(std::f64::consts::FRAC_1_SQRT_2, -4.833646656726457e-17);

/// `sin a` and `cos a` for `|a| ≤ π/8` by their Taylor series in double-double, to 2⁻¹⁰⁴.
fn dd_sin_cos(a: Dd) -> (Dd, Dd) {
    let minus_a2 = dd_mul(a, Dd(-a.0, -a.1));
    let (mut s_term, mut s) = (a, a);
    let (mut c_term, mut c) = (Dd(1.0, 0.0), Dd(1.0, 0.0));
    for n in 1..=12 {
        let n = n as f64;
        s_term = dd_div(dd_mul(s_term, minus_a2), (2.0 * n) * (2.0 * n + 1.0));
        c_term = dd_div(dd_mul(c_term, minus_a2), (2.0 * n - 1.0) * (2.0 * n));
        s = dd_add(s, s_term);
        c = dd_add(c, c_term);
    }
    (s, c)
}

/// `sin(2πx)` and `cos(2πx)` for `x` in `[0, 1]` to about 2⁻¹⁰⁴ relative, by a reduction unlike
/// the module's: to the nearest eighth of a turn `k/8` (not the quarter), the rest `t` with
/// `|t| ≤ 1/16` turned to radians in double-double and rotated by `kπ/4` with `√2/2` in
/// double-double. Near a zero of either function the rotation is by a multiple of `π/2`, a swap,
/// so the reference keeps its relative accuracy there.
fn reference(x: f64) -> (Dd, Dd) {
    assert!((0.0..=1.0).contains(&x));
    let k = (8.0 * x).round();
    let t = x - k / 8.0; // exact: x and k/8 are within a factor of 2 (Sterbenz), or k is 0
    let (sa, ca) = dd_sin_cos(dd_mul(TAU_DD, Dd(t, 0.0)));
    let (h, z, one) = (HALF_SQRT2_DD, Dd(0.0, 0.0), Dd(1.0, 0.0));
    let neg = |d: Dd| Dd(-d.0, -d.1);
    let (sb, cb) = match k as i32 & 7 {
        0 => (z, one),
        1 => (h, h),
        2 => (one, z),
        3 => (h, neg(h)),
        4 => (z, neg(one)),
        5 => (neg(h), neg(h)),
        6 => (neg(one), z),
        _ => (neg(h), h),
    };
    let sin = dd_add(dd_mul(sb, ca), dd_mul(cb, sa));
    let cos = dd_add(dd_mul(cb, ca), neg(dd_mul(sb, sa)));
    (sin, cos)
}

/// The spacing of doubles in the binade of the exact value `v` (`hi + lo`): its ulp.
fn ulp_of(v: Dd) -> f64 {
    let h = v.0.abs();
    let exponent = h.to_bits() >> 52;
    // 2^(e − 1075) for the biased exponent e: a normal double's bits from e = 53 on, a
    // subnormal's below; subnormals (e = 0) share e = 1's spacing.
    let ulp = match exponent {
        53.. => f64::from_bits((exponent - 52) << 52),
        1..=52 => f64::from_bits(1 << (exponent - 1)),
        _ => f64::from_bits(1),
    };
    let power_of_two = h.to_bits() & ((1 << 52) - 1) == 0;
    // Rounded up to a power of two: the exact value is in the binade below.
    if power_of_two && h > 0.0 && v.1 * v.0 < 0.0 && exponent > 52 { ulp / 2.0 } else { ulp }
}

/// How far `ours` is from `exact`, in ulp of the exact value.
fn ulps(ours: f64, exact: Dd) -> f64 {
    ((ours - exact.0) - exact.1).abs() / ulp_of(exact)
}

/// One fixture line: `x`, and `sin(2πx)`, `cos(2πx)` at 40 digits.
struct Line {
    x: f64,
    sin: Dd,
    cos: Dd,
}

fn fixture() -> Vec<Line> {
    let bytes = std::fs::read(FIXTURE).expect("oracle/fixtures/trig/sin_cos_turns.txt");
    assert_eq!(sha256_hex(&bytes), FIXTURE_SHA256, "the fixture is not the one the script wrote");
    let text = String::from_utf8(bytes).expect("text");
    let bits = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).expect("hexadecimal bits"));
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let f: Vec<f64> = l.split(' ').map(bits).collect();
            Line { x: f[0], sin: Dd(f[1], f[2]), cos: Dd(f[3], f[4]) }
        })
        .collect()
}

/// The worst errors, in ulp, of `sin_cos` over the fixture and the dense sweep: (sine, cosine).
fn worst(sin_cos: impl Fn(f64) -> (f64, f64), lines: &[Line]) -> (f64, f64) {
    let (mut ws, mut wc) = (0.0f64, 0.0f64);
    for line in lines {
        let (s, c) = sin_cos(line.x);
        ws = ws.max(ulps(s, line.sin));
        wc = wc.max(ulps(c, line.cos));
    }
    for i in 0..SWEEP {
        let x = i as f64 * 1e-6;
        let (s, c) = sin_cos(x);
        let (rs, rc) = reference(x);
        ws = ws.max(ulps(s, rs));
        wc = wc.max(ulps(c, rc));
    }
    (ws, wc)
}

#[test]
fn sin_cos_turns_is_within_an_ulp() {
    let lines = fixture();
    assert!(lines.len() > 7000, "{} fixture lines", lines.len());
    // The double-double reference agrees with the 40-digit one wherever both are defined, so the
    // sweep is held to something right.
    let mut reference_off = 0.0f64;
    for line in lines.iter().filter(|l| (0.0..=1.0).contains(&l.x)) {
        let (s, c) = reference(line.x);
        for (ours, exact) in [(s, line.sin), (c, line.cos)] {
            let off = ((ours.0 - exact.0) + (ours.1 - exact.1)).abs() / ulp_of(exact);
            reference_off = reference_off.max(off);
        }
    }
    eprintln!("the double-double reference against the 40-digit one: {reference_off:e} ulp");
    assert!(reference_off < 1e-6, "{reference_off}");

    let (ws, wc) = worst(sin_cos_turns, &lines);
    eprintln!("sin_cos_turns: worst {ws:.4} ulp (sine), {wc:.4} ulp (cosine)");
    assert!(ws <= 1.0 && wc <= 1.0, "{ws} {wc}");
    // `sin_turns` and `cos_turns` are the same bits.
    for line in &lines {
        let (s, c) = sin_cos_turns(line.x);
        assert_eq!(sin_turns(line.x).to_bits(), s.to_bits(), "{:e}", line.x);
        assert_eq!(cos_turns(line.x).to_bits(), c.to_bits(), "{:e}", line.x);
    }

    // Control: one degree less in either polynomial misses by at least 4 ulp (each kernel gives
    // both outputs, a quarter turn apart, so the worse of the two is the kernel's).
    let fewer = |c: &[f64]| c[..c.len() - 1].to_vec();
    let (short_sin, short_cos) = (fewer(&SIN), fewer(&COS));
    let (a, b) = worst(|x| sin_cos_turns_with(x, &short_sin, &COS), &lines);
    let (c, d) = worst(|x| sin_cos_turns_with(x, &SIN, &short_cos), &lines);
    eprintln!(
        "control, one degree less: {:.1} ulp (the sine's), {:.1} ulp (the cosine's)",
        a.max(b),
        c.max(d)
    );
    assert!(a.max(b) >= 4.0 && c.max(d) >= 4.0, "{a} {b} {c} {d}");
}

/// The worst error in ulp, both functions, over the fixture and the sweep.
fn measured_worst() -> f64 {
    let (ws, wc) = worst(sin_cos_turns, &fixture());
    ws.max(wc)
}

cav_validate::case! {
    test: validation_trig_sin_cos_turns_within_an_ulp,
    name: "trig.sin_cos_turns",
    subsystem: "trig",
    slice: "S29",
    reference: Recording,
    against: "sin(2 pi x) and cos(2 pi x) of x in turns at 40 digits (mpmath, oracle/fixtures/trig: a turn, the hard cases by every eighth, the tiny and the huge) and in double-double at 1e6 points over a turn; largest error in ulp of the exact value",
    unit: Ulps,
    tolerance: 1.0,
    measure: cav_validate::Measured::Error(measured_worst()),
}

#[test]
fn whole_turns_change_no_bit() {
    let mut naive_worst = 0.0f64;
    for n in [1.0, 7.0, 1048576.0, 1e9, 1099511627776.0, 2f64.powi(48), 2f64.powi(51), 2f64.powi(52) - 1.0] {
        for f in [0.1, 0.123456789, 1.0 / 3.0, 0.7, 0.875, 0.999] {
            for sign in [1.0, -1.0] {
                let x = sign * (n + f);
                let rest = x - sign * n; // exact: both are multiples of ulp(x)
                let (a, b) = (sin_cos_turns(x), sin_cos_turns(rest));
                assert_eq!((a.0.to_bits(), a.1.to_bits()), (b.0.to_bits(), b.1.to_bits()), "{x:e}");
                if n >= 1e9 && n < 2f64.powi(40) {
                    // Control: the radian form, `sin(2πx)` with 2πx rounded, loses the phase.
                    let exact = Dd(a.0, 0.0); // within an ulp, and far finer than what it misses
                    naive_worst = naive_worst.max(ulps((std::f64::consts::TAU * x).sin(), exact));
                }
            }
        }
    }
    // From 2⁵² on every double is a whole number of turns.
    for x in [2f64.powi(52), 3.0 * 2f64.powi(60), 1e300, f64::MAX, -1e300] {
        assert_eq!(sin_cos_turns(x), (0.0, 1.0), "{x:e}");
    }
    eprintln!("control, the radian form at 1e9 turns: {naive_worst:.3e} ulp");
    assert!(naive_worst > 1000.0, "{naive_worst}");
}

/// Points over a few turns either side of zero: a keyed sweep and the eighths and their neighbours.
fn spread() -> Vec<f64> {
    let mut points: Vec<f64> = (0..100_000).map(|i| (i as f64 * 0.6180339887498949) % 3.0 - 1.5).collect();
    for k in -24..=24 {
        let x = k as f64 / 8.0;
        points.extend([x, x.next_up(), x.next_down(), x + 1e-9, x - 1e-9]);
    }
    points
}

#[test]
fn symmetries_hold_to_the_bit() {
    let mut quarter_checked = 0;
    for x in spread() {
        let (s, c) = sin_cos_turns(x);
        let (sn, cn) = sin_cos_turns(-x);
        assert_eq!(sn, -s, "odd at {x:e}");
        assert_eq!(cn, c, "even at {x:e}");
        let half = x + 0.5;
        if half - 0.5 == x {
            let (sh, ch) = sin_cos_turns(half);
            assert_eq!((sh, ch), (-s, -c), "half a turn at {x:e}");
        }
        // A quarter turn on, away from the reduction's ties (4x an odd half), where the remainder
        // falls to the other side of the quarter.
        let quarter = x + 0.25;
        let tie = (4.0 * x - 0.5) == (4.0 * x - 0.5).round();
        if quarter - 0.25 == x && !tie {
            assert_eq!(sin_turns(quarter), c, "a quarter turn at {x:e}");
            quarter_checked += 1;
        }
        let norm = s * s + c * c - 1.0;
        assert!(norm.abs() <= 4.0 * f64::EPSILON, "sin² + cos² − 1 = {norm:e} at {x:e}");
    }
    assert!(quarter_checked > 50_000, "{quarter_checked}");
    // Control: the platform's sine of a rounded 2πx breaks the half-turn symmetry somewhere.
    let broken = spread()
        .into_iter()
        .filter(|&x| (x + 0.5) - 0.5 == x)
        .filter(|&x| {
            let tau = std::f64::consts::TAU;
            (tau * (x + 0.5)).sin().to_bits() != (-(tau * x).sin()).to_bits()
        })
        .count();
    eprintln!("control, the radian form: half-turn symmetry broken at {broken} points");
    assert!(broken > 100, "{broken}");
}

#[test]
fn special_values() {
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let (s, c) = sin_cos_turns(x);
        assert!(s.is_nan() && c.is_nan() && sin_turns(x).is_nan() && cos_turns(x).is_nan(), "{x}");
    }
    // Zeros keep their sign; whole and quarter turns are exact.
    assert_eq!(sin_turns(-0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(sin_turns(0.0).to_bits(), 0.0f64.to_bits());
    for k in -8..=8 {
        let x = k as f64 / 4.0;
        let want = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)][(k & 3) as usize];
        assert_eq!(sin_cos_turns(x), want, "{x}");
    }
    // The smallest subnormal: sin(2π × 2⁻¹⁰⁷⁴) rounds to 6 × 2⁻¹⁰⁷⁴ (2π = 6.28…).
    assert_eq!(sin_turns(f64::from_bits(1)), f64::from_bits(6));
    // Never outside [−1, 1].
    for x in spread() {
        let (s, c) = sin_cos_turns(x);
        assert!(s.abs() <= 1.0 && c.abs() <= 1.0, "{x:e}");
    }
    // The constants are what they say: 2⁻⁵⁰⁰, 2⁶⁰⁰, 2⁻⁶⁰⁰.
    assert_eq!((TINY, UP * DOWN), (2f64.powi(-500), 1.0));
    assert_eq!(UP, 2f64.powi(600));
}

/// SHA-256 (FIPS 180-4) of `data`, as lower-case hexadecimal.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in message.chunks(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

#[test]
fn ulp_of_is_the_spacing() {
    assert_eq!(ulp_of(Dd(1.0, 0.0)), f64::EPSILON);
    assert_eq!(ulp_of(Dd(1.0, -1e-30)), f64::EPSILON / 2.0);
    assert_eq!(ulp_of(Dd(3.9e-293, 0.0)), 3.9e-293f64.next_up() - 3.9e-293);
    assert_eq!(ulp_of(Dd(f64::MIN_POSITIVE, 0.0)), f64::from_bits(1));
    assert_eq!(ulp_of(Dd(f64::from_bits(7), 0.0)), f64::from_bits(1));
    assert_eq!(ulp_of(Dd(0.0, 0.0)), f64::from_bits(1));
    // Control: every binade's spacing is the step to the next double.
    for e in -1074..1023 {
        let x = 2f64.powi(e) * 1.5;
        if x.is_finite() && x > 0.0 {
            assert_eq!(ulp_of(Dd(x, 0.0)), x.next_up() - x, "2^{e} × 1.5");
        }
    }
}

#[test]
fn sha256_is_the_standard_one() {
    // FIPS 180-4's examples, and a control: one byte changed changes the digest.
    assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_ne!(sha256_hex(b"abd"), sha256_hex(b"abc"));
}
