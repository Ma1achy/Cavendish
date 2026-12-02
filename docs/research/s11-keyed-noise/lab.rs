//! Standalone Rust check and benchmark of the note's sampler (no dependencies):
//! `rustc -O lab.rs -o lab && ./lab check` prints bit patterns that `07_cross_check.py` compares with
//! the Python reference; `./lab bench` prints ns per call. Not part of the workspace.
//! Everything used by the sampler is + - * / sqrt, integer operations and bit casts.

use std::time::Instant;

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
/// `cav_core::cadence::keyed`, verbatim.
const fn keyed(seed: u64, stream: u64, tower: u64, shot: u64) -> u64 {
    let mut word = mix(seed.wrapping_add(GOLDEN));
    word = mix((word ^ stream).wrapping_add(GOLDEN));
    word = mix((word ^ tower).wrapping_add(GOLDEN));
    mix((word ^ shot).wrapping_add(GOLDEN))
}

// ---- Philox4x32-10 and Threefry2x64-20, for the cost comparison only
fn philox4x32_10(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = 0xD251_1F53u64 * c[0] as u64;
        let p1 = 0xCD9E_8D57u64 * c[2] as u64;
        c = [((p1 >> 32) as u32) ^ c[1] ^ k[0], p1 as u32, ((p0 >> 32) as u32) ^ c[3] ^ k[1], p0 as u32];
        k = [k[0].wrapping_add(0x9E37_79B9), k[1].wrapping_add(0xBB67_AE85)];
    }
    c
}
fn threefry2x64_20(c: [u64; 2], k: [u64; 2]) -> [u64; 2] {
    const ROT: [u32; 8] = [16, 42, 12, 31, 16, 32, 24, 21];
    let ks = [k[0], k[1], 0x1BD1_1BDA_A9FC_1A22 ^ k[0] ^ k[1]];
    let mut x0 = c[0].wrapping_add(ks[0]);
    let mut x1 = c[1].wrapping_add(ks[1]);
    for r in 0..20usize {
        x0 = x0.wrapping_add(x1);
        x1 = x1.rotate_left(ROT[r % 8]);
        x1 ^= x0;
        if (r + 1) % 4 == 0 {
            let s = (r + 1) / 4;
            x0 = x0.wrapping_add(ks[s % 3]);
            x1 = x1.wrapping_add(ks[(s + 1) % 3]).wrapping_add(s as u64);
        }
    }
    [x0, x1]
}

// ---- portable ln and exp
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
const INV_LN2: f64 = f64::from_bits(0x3FF7_1547_652B_82FE);
const SQRT2: f64 = f64::from_bits(0x3FF6_A09E_667F_3BCD);

fn ln_portable(x: f64) -> f64 {
    let b = x.to_bits();
    let mut e = ((b >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((b & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > SQRT2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut p = 1.0 / 25.0;
    for k in [23.0, 21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
        p = p * s2 + 1.0 / k;
    }
    p = p * s2 + 1.0;
    let ef = e as f64;
    ef * LN2_HI + (2.0 * s * p + ef * LN2_LO)
}

fn exp_portable(x: f64) -> f64 {
    let k = (x * INV_LN2 + 0.5).floor();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut fact = [1.0f64; 16];
    for n in 1..16 {
        fact[n] = fact[n - 1] * n as f64;
    }
    let mut p = 0.0;
    for n in (0..16).rev() {
        p = p * r + 1.0 / fact[n];
    }
    p * f64::from_bits((((k as i64) + 1023) as u64 & 0x7ff) << 52)
}

// ---- AS241 PPND16 (Wichura 1988), coefficients from statlib
const A: [f64; 8] = [3.3871328727963666080, 1.3314166789178437745e2, 1.9715909503065514427e3, 1.3731693765509461125e4, 4.5921953931549871457e4, 6.7265770927008700853e4, 3.3430575583588128105e4, 2.5090809287301226727e3];
const B: [f64; 8] = [1.0, 4.2313330701600911252e1, 6.8718700749205790830e2, 5.3941960214247511077e3, 2.1213794301586595867e4, 3.9307895800092710610e4, 2.8729085735721942674e4, 5.2264952788528545610e3];
const C: [f64; 8] = [1.42343711074968357734, 4.63033784615654529590, 5.76949722146069140550, 3.64784832476320460504, 1.27045825245236838258, 2.41780725177450611770e-1, 2.27238449892691845833e-2, 7.74545014278341407640e-4];
const D: [f64; 8] = [1.0, 2.05319162663775882187, 1.67638483018380384940, 6.89767334985100004550e-1, 1.48103976427480074590e-1, 1.51986665636164571966e-2, 5.47593808499534494600e-4, 1.05075007164441684324e-9];
const E: [f64; 8] = [6.65790464350110377720, 5.46378491116411436990, 1.78482653991729133580, 2.96560571828504891230e-1, 2.65321895265761230930e-2, 1.24266094738807843860e-3, 2.71155556874348757815e-5, 2.01033439929228813265e-7];
const F: [f64; 8] = [1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2, 7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7, 2.04426310338993978564e-15];

fn poly(c: &[f64; 8], r: f64) -> f64 {
    let mut p = c[7];
    for i in (0..7).rev() {
        p = p * r + c[i];
    }
    p
}
fn ppnd16(p: f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q * poly(&A, r) / poly(&B, r);
    }
    let mut r = if q < 0.0 { p } else { 1.0 - p };
    r = (-ln_portable(r)).sqrt();
    let z = if r <= 5.0 {
        r -= 1.6;
        poly(&C, r) / poly(&D, r)
    } else {
        r -= 5.0;
        poly(&E, r) / poly(&F, r)
    };
    if q < 0.0 { -z } else { z }
}
fn gauss_from_word(w: u64) -> f64 {
    ppnd16(((w >> 12) as f64 + 0.5) / 4503599627370496.0)
}

// ---- the keyed bridge tree
const STREAM_NOISE_TREE: u64 = 17;
fn zigzag(n: i64) -> u64 {
    if n >= 0 { (n as u64) << 1 } else { (((-n) as u64) << 1) - 1 }
}
fn pow2(r: i32) -> f64 {
    f64::from_bits(((r + 1023) as u64) << 52)
}

struct OuTerm {
    sigma: f64,
    seed: u64,
    stream: u64,
    who: u64,
    d0: f64,
    h: f64,
    jj: usize,
    c: Vec<f64>,
    v: Vec<f64>,
    // sweep cache: the endpoints at each level for the last evaluated leaf index
    last_n: i64,
    lefts: Vec<f64>,
    rights: Vec<f64>,
    root_cache: Option<(i64, f64, f64)>,
    draws: u64,
}

impl OuTerm {
    fn new(sigma2: f64, tau: f64, seed: u64, term: u64, who: u64, leaf_over_tau: f64) -> Self {
        let mut r: i32 = 0;
        while pow2(r) < 16.0 * tau {
            r += 1;
        }
        while r > -40 && pow2(r - 1) >= 16.0 * tau {
            r -= 1;
        }
        let d0 = pow2(r);
        let mut j: usize = 0;
        while d0 / pow2(j as i32) > tau * leaf_over_tau {
            j += 1;
        }
        let mut a = vec![exp_portable(-d0 / tau)];
        for _ in 0..j {
            let last = *a.last().unwrap();
            a.push(last.sqrt());
        }
        let sigma = sigma2.sqrt();
        let mut c = vec![0.0];
        let mut v = vec![0.0];
        for jj in 1..=j {
            c.push(a[jj] / (1.0 + a[jj] * a[jj]));
            v.push(sigma * ((1.0 - a[jj] * a[jj]) / (1.0 + a[jj] * a[jj])).sqrt());
        }
        OuTerm { sigma, seed, stream: STREAM_NOISE_TREE + (term << 8), who, d0, h: d0 / pow2(j as i32), jj: j, c, v, last_n: i64::MIN, lefts: vec![0.0; j + 1], rights: vec![0.0; j + 1], root_cache: None, draws: 0 }
    }
    fn g(&mut self, level: u64, index: i64) -> f64 {
        self.draws += 1;
        gauss_from_word(keyed(self.seed, self.stream, self.who, (level << 56) | zigzag(index)))
    }
    /// No cache: the whole descent.
    fn value(&mut self, t: f64) -> f64 {
        let jj = self.jj;
        let nn = (t / self.h).floor() as i64;
        let s = t / self.h - nn as f64;
        let n0 = nn >> jj;
        let mut left = self.sigma * self.g(0, n0);
        let mut right = self.sigma * self.g(0, n0 + 1);
        for j in 1..=jj {
            let p = nn >> (jj - j + 1);
            let mid = self.c[j] * (left + right) + self.v[j] * self.g(j as u64, p);
            if (nn >> (jj - j)) & 1 == 1 { left = mid } else { right = mid }
        }
        (1.0 - s) * left + s * right
    }
    /// With the sweep cache: levels whose interval is unchanged since the last call are reused.
    fn value_sweep(&mut self, t: f64) -> f64 {
        let jj = self.jj;
        let nn = (t / self.h).floor() as i64;
        let s = t / self.h - nn as f64;
        // first level j (1..=jj) at which the parent index differs from the last call; roots at level 0
        let mut start = 0usize;
        if self.last_n != i64::MIN {
            let diff = (nn ^ self.last_n) as u64;
            // number of leading levels shared: the parent at level j is nn >> (jj - j + 1)
            start = 0;
            for j in 1..=jj {
                if (nn >> (jj - j + 1)) == (self.last_n >> (jj - j + 1)) && (nn >> (jj - j)) == (self.last_n >> (jj - j)) {
                    start = j;
                } else {
                    break;
                }
            }
            let _ = diff;
        }
        let (mut left, mut right);
        if start == 0 {
            let n0 = nn >> jj;
            left = self.sigma * self.g(0, n0);
            right = self.sigma * self.g(0, n0 + 1);
        } else {
            left = self.lefts[start];
            right = self.rights[start];
        }
        for j in (start + 1)..=jj {
            let p = nn >> (jj - j + 1);
            let mid = self.c[j] * (left + right) + self.v[j] * self.g(j as u64, p);
            if (nn >> (jj - j)) & 1 == 1 { left = mid } else { right = mid }
            self.lefts[j] = left;
            self.rights[j] = right;
        }
        if start == jj {
            // identical leaf: endpoints already cached at level jj
        }
        self.last_n = nn;
        (1.0 - s) * left + s * right
    }
}

fn hex(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

fn fnv(h: &mut u64, bytes: u64) {
    for i in 0..8 {
        *h ^= (bytes >> (8 * i)) & 0xff;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// FNV-1a 64 over little-endian words: 10^5 keyed words, their Gaussian bits, and tree sequences.
fn digests() {
    let (mut hw, mut hz) = (0xcbf2_9ce4_8422_2325u64, 0xcbf2_9ce4_8422_2325u64);
    for k in 0..100_000u64 {
        let w = keyed(2026, 16, k % 5, k);
        fnv(&mut hw, w);
        fnv(&mut hz, gauss_from_word(w).to_bits());
    }
    println!("digest keyed {hw:016x}");
    println!("digest gauss {hz:016x}");
    let mut t = OuTerm::new(1.0, 3.0, 2026, 1, 7, 1.0 / 512.0);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for k in 0..20_000u64 {
        let jitter = 0.1 * ((keyed(9, 1, 0, k) >> 11) as f64 / 9007199254740992.0 - 0.5);
        fnv(&mut h, t.value_sweep(1.0e5 + 1.46 * k as f64 + jitter).to_bits());
    }
    println!("digest ou3 {h:016x}");
    let mut t = OuTerm::new(2.5, 1e5, 2026, 2, 7, 1.0 / 512.0);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for k in 0..2_000u64 {
        fnv(&mut h, t.value_sweep(9.15e8 + 1.46 * k as f64).to_bits());
    }
    println!("digest ou1e5 {h:016x}");
    let w = Wiener::new(1e-3, 2026, 3, 7);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for k in 0..2_000u64 {
        fnv(&mut h, w.value(9.15e8 + 1.46 * k as f64).to_bits());
    }
    println!("digest wiener {h:016x}");
}

fn check() {
    digests();
    for i in 0..2000u64 {
        println!("keyed {i} {:016x}", keyed(i * 7 + 1, i % 5 + 1, i * 3, i * i + 5));
    }
    for i in 0..2000u64 {
        println!("gauss {i} {}", hex(gauss_from_word(keyed(11, 16, 0, i))));
    }
    for i in 0..2000u64 {
        let u = ((keyed(12, 1, 0, i) >> 11) as f64 + 0.5) / 9007199254740992.0;
        println!("ln {i} {}", hex(ln_portable(u)));
    }
    for i in 0..2000u64 {
        let x = -40.0 * ((keyed(13, 1, 0, i) >> 11) as f64 / 9007199254740992.0);
        println!("exp {i} {}", hex(exp_portable(x)));
    }
    let mut t1 = OuTerm::new(1.0, 3.0, 5, 2, 1, 1.0 / 512.0);
    let mut t2 = OuTerm::new(2.5, 1e5, 5, 3, 1, 1.0 / 512.0);
    let mut s1 = OuTerm::new(1.0, 3.0, 5, 2, 1, 1.0 / 512.0);
    let mut ok = true;
    for k in 0..300u64 {
        let jitter = ((keyed(99, 1, 0, k) >> 11) as f64 / 9007199254740992.0 - 0.5) * 0.2;
        let ta = 12.0 + 1.46 * k as f64 + jitter;
        let a = t1.value(ta);
        let b = s1.value_sweep(ta);
        ok &= a.to_bits() == b.to_bits();
        println!("ou3 {k} {} {}", hex(ta), hex(a));
        let tb = 9.15e8 + 1.46 * k as f64 + jitter;
        println!("ou1e5 {k} {} {}", hex(tb), hex(t2.value(tb)));
    }
    println!("sweep_equals_alone {ok}");
}

fn bench() {
    let n = 100_000_000u64;
    let time = |label: &str, f: &dyn Fn(u64) -> u64| {
        let mut best = f64::MAX;
        let mut sink = 0u64;
        for _ in 0..5 {
            let t = Instant::now();
            let mut acc = 0u64;
            for i in 0..n {
                acc = acc.wrapping_add(f(i));
            }
            sink ^= acc;
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{label:44} {:7.2} ns/call (best of 5, 1e8 calls; sink {sink:x})", best * 1e9 / n as f64);
    };
    time("keyed (4 mixes)", &|i| keyed(1, 2, 3, i));
    time("one mix", &|i| mix(i));
    time("Philox4x32-10 (one word of four)", &|i| philox4x32_10([i as u32, (i >> 32) as u32, 3, 2], [1, 0])[0] as u64);
    time("Threefry2x64-20 (one word of two)", &|i| threefry2x64_20([3, i], [1, 2])[0]);
    let m = 20_000_000u64;
    let timef = |label: &str, f: &dyn Fn(u64) -> f64| {
        let mut best = f64::MAX;
        let mut sink = 0.0f64;
        for _ in 0..5 {
            let t = Instant::now();
            let mut acc = 0.0;
            for i in 0..m {
                acc += f(i);
            }
            sink += acc;
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{label:44} {:7.2} ns/call (best of 5, 2e7 calls; sink {sink:e})", best * 1e9 / m as f64);
    };
    timef("keyed Gaussian (AS241, portable ln)", &|i| gauss_from_word(keyed(7, 16, 0, i)));
    timef("keyed Gaussian, central region only", &|i| ppnd16(0.25 + 0.5 * ((keyed(7, 16, 0, i) >> 12) as f64 + 0.5) / 4503599627370496.0));
    timef("Box-Muller per Gaussian (portable ln, libm sincos: a lower bound)", &|i| {
        let a = ((keyed(8, 16, 0, 2 * i) >> 11) as f64 + 0.5) / 9007199254740992.0;
        let b = (keyed(8, 16, 0, 2 * i + 1) >> 11) as f64 / 9007199254740992.0;
        let r = (-2.0 * ln_portable(a)).sqrt();
        let (sn, cs) = (std::f64::consts::TAU * b).sin_cos();
        0.5 * r * (sn + cs) // half a pair: the cost per Gaussian
    });
    timef("portable ln", &|i| ln_portable(0.1 + (i as f64) * 1e-9));
    timef("portable exp", &|i| exp_portable(-(i as f64) * 1e-6));
    timef("libm ln (not portable; reference)", &|i| (0.1 + (i as f64) * 1e-9).ln());
    // the tree: ns per shot per term for a 1.46 s cycle, jittered
    println!("bridge tree, increasing sweep with the ancestor cache, 1.46 s cycle +-0.1 s jitter, 2e6 shots:");
    println!("   tau (s)   leaf/tau   J   draws/shot   ns/shot (sweep)   ns/shot (no cache)");
    for leaf in [1.0 / 256.0, 1.0 / 512.0] {
        for tau in [1.0, 3.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6] {
            let shots = 2_000_000u64;
            let mut t = OuTerm::new(1.0, tau, 9, 0, 0, leaf);
            let times: Vec<f64> = (0..shots).map(|k| 1e5 + 1.46 * k as f64 + ((keyed(3, 1, 0, k) >> 11) as f64 / 9007199254740992.0 - 0.5) * 0.2).collect();
            let t0 = Instant::now();
            let mut acc = 0.0;
            for &x in &times {
                acc += t.value_sweep(x);
            }
            let dt = t0.elapsed().as_secs_f64();
            let draws = t.draws as f64 / shots as f64;
            let mut t2 = OuTerm::new(1.0, tau, 9, 0, 0, leaf);
            let t1 = Instant::now();
            for &x in times.iter().take(200_000) {
                acc += t2.value(x);
            }
            let dt2 = t1.elapsed().as_secs_f64() * 10.0;
            println!("   {tau:7.0e}   1/{:<4}  {:2}   {:8.2}   {:10.1}        {:10.1}   (sink {acc:.3e})", (1.0 / leaf) as u32, t.jj, draws, dt * 1e9 / shots as f64, dt2 * 1e9 / shots as f64);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// psd: the note's N3 at full scale (2^20 shots), Welch, 20 log bins, calibration and test seeds.
// Uses libm (sin, cos, exp, powf) for the *design and the model only*, never inside the sampler.
// ---------------------------------------------------------------------------------------------
use std::f64::consts::PI;

struct Wiener {
    q: f64,
    seed: u64,
    stream: u64,
    who: u64,
    j: usize,
    v: Vec<f64>,
    d0: f64,
    h: f64,
}
impl Wiener {
    fn new(q: f64, seed: u64, term: u64, who: u64) -> Self {
        let d0 = pow2(40);
        let h = pow2(-10);
        let j = 50usize;
        let mut v = vec![0.0];
        for jj in 1..=j {
            v.push((q * (d0 / pow2(jj as i32)) / 2.0).sqrt());
        }
        Wiener { q, seed, stream: STREAM_NOISE_TREE + (term << 8), who, j, v, d0, h }
    }
    fn value(&self, t: f64) -> f64 {
        let g = |level: u64, index: i64| gauss_from_word(keyed(self.seed, self.stream, self.who, (level << 56) | zigzag(index)));
        let nn = (t / self.h).floor() as i64;
        let s = t / self.h - nn as f64;
        let (mut left, mut right) = (0.0, (self.q * self.d0).sqrt() * g(0, 0));
        for j in 1..=self.j {
            let p = nn >> (self.j - j + 1);
            let mid = 0.5 * (left + right) + self.v[j] * g(j as u64, p);
            if (nn >> (self.j - j)) & 1 == 1 { left = mid } else { right = mid }
        }
        (1.0 - s) * left + s * right
    }
}

fn design(alpha: f64, f_lo: f64, f_hi: f64, ppd: f64, margin: f64) -> Vec<(f64, f64)> {
    let tmin = 1.0 / (2.0 * PI * f_hi) / 10f64.powf(margin);
    let tmax = 10f64.powf(margin) / (2.0 * PI * f_lo);
    let n = ((tmax / tmin).log10() * ppd).ceil() as usize + 1;
    let r = (tmax / tmin).powf(1.0 / (n as f64 - 1.0));
    let c = (2.0 * PI).powf(alpha) * (PI * alpha / 2.0).sin() * r.ln() / (2.0 * PI);
    (0..n).map(|i| { let tau = tmin * r.powi(i as i32); (tau, c * tau.powf(alpha - 1.0)) }).collect()
}

fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 { j ^= bit; bit >>= 1; }
        j ^= bit;
        if i < j { re.swap(i, j); im.swap(i, j); }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        let (wr, wi) = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0, 0.0);
            for k in 0..len / 2 {
                let (ur, ui) = (re[i + k], im[i + k]);
                let (xr, xi) = (re[i + k + len / 2], im[i + k + len / 2]);
                let (vr, vi) = (xr * cr - xi * ci, xr * ci + xi * cr);
                re[i + k] = ur + vr; im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
                let ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
        }
        len <<= 1;
    }
}

/// One-sided Welch PSD, Hann (centred), 50 % overlap, mean removed per segment; bins k = 0..=seg/2.
fn welch(x: &[f64], seg: usize, dt: f64) -> Vec<f64> {
    let w: Vec<f64> = (0..seg).map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / seg as f64).cos()).collect();
    let u: f64 = w.iter().map(|v| v * v).sum();
    let mut p = vec![0.0; seg / 2 + 1];
    let mut count = 0usize;
    let mut s = 0;
    while s + seg <= x.len() {
        let mean = x[s..s + seg].iter().sum::<f64>() / seg as f64;
        let mut re: Vec<f64> = (0..seg).map(|i| (x[s + i] - mean) * w[i]).collect();
        let mut im = vec![0.0; seg];
        fft(&mut re, &mut im);
        for k in 0..=seg / 2 { p[k] += re[k] * re[k] + im[k] * im[k]; }
        count += 1;
        s += seg / 2;
    }
    let scale = 2.0 * dt / (u * count as f64);
    for v in p.iter_mut() { *v *= scale; }
    p[0] /= 2.0;
    p[seg / 2] /= 2.0;
    p
}

#[derive(Clone, Copy, PartialEq)]
enum Kind { White, Lorentz, Walk, OneOverF2, OneOverF4 }

const CYCLE: f64 = 1.46;
fn terms_of(kind: Kind) -> Vec<(f64, f64)> {
    match kind {
        Kind::Lorentz => vec![(20.0, 1.0)],
        Kind::OneOverF2 => design(1.0, 1e-6, 0.3, 2.0, 1.5),
        Kind::OneOverF4 => design(1.0, 1e-6, 0.3, 4.0, 1.5),
        _ => vec![],
    }
}
fn series(kind: Kind, seed: u64, n: usize) -> Vec<f64> {
    series_leaf(kind, seed, n, 1.0 / 256.0)
}
fn series_leaf(kind: Kind, seed: u64, n: usize, leaf: f64) -> Vec<f64> {
    series_cap(kind, seed, n, leaf, f64::INFINITY)
}
/// `leaf` is the leaf spacing over tau; `hmax` caps the leaf spacing in seconds (the rule h <= 0.0015 T of the note).
fn series_cap(kind: Kind, seed: u64, n: usize, leaf: f64, hmax: f64) -> Vec<f64> {
    match kind {
        Kind::White => (0..n as u64).map(|k| gauss_from_word(keyed(seed, 16, 0, k))).collect(),
        Kind::Walk => { let w = Wiener::new(0.01, seed, 0, 0); (0..n).map(|k| w.value(1e5 + CYCLE * k as f64)).collect() }
        _ => {
            let mut ts: Vec<OuTerm> = terms_of(kind).iter().enumerate().map(|(i, &(tau, s2))| OuTerm::new(s2, tau, seed, i as u64, 0, leaf.min(hmax / tau))).collect();
            (0..n).map(|k| { let t = 3e5 + CYCLE * k as f64; ts.iter_mut().map(|o| o.value_sweep(t)).sum() }).collect()
        }
    }
}
fn model(kind: Kind, f: f64) -> f64 {
    let sampled = |tau: f64, s2: f64| { let a = (-CYCLE / tau).exp(); s2 * 2.0 * CYCLE * (1.0 - a * a) / (1.0 - 2.0 * a * (2.0 * PI * f * CYCLE).cos() + a * a) };
    match kind {
        Kind::White => 2.0 * CYCLE,
        Kind::Walk => 0.01 * CYCLE * CYCLE / (2.0 * (PI * f * CYCLE).sin().powi(2)),
        _ => terms_of(kind).iter().map(|&(tau, s2)| sampled(tau, s2)).sum(),
    }
}

fn psd_mode(hmax: f64) {
    let n = 1usize << 20;
    let seg = 1usize << 17;
    let nbins = 20;
    let f1 = 1.5 / (seg as f64 * CYCLE);
    let fny = 0.5 / CYCLE;
    let edges: Vec<f64> = (0..=nbins).map(|i| f1 * (fny / f1).powf(i as f64 / nbins as f64)).collect();
    let freqs: Vec<f64> = (0..=seg / 2).map(|k| k as f64 / (seg as f64 * CYCLE)).collect();
    let bins: Vec<Vec<usize>> = (0..nbins).map(|b| (1..=seg / 2).filter(|&k| freqs[k] >= edges[b] && freqs[k] < edges[b + 1] * (if b + 1 == nbins { 1.0001 } else { 1.0 })).collect()).collect();
    println!("leaf cap h_max = {hmax} s (infinity: none)");
    println!("N3 at full scale: {n} shots at {CYCLE} s, Welch segments {seg} (Hann, 50 % overlap, {} segments), {nbins} log bins {:.2e}..{:.3} Hz; 10/T_run = {:.2e} Hz", 2 * n / seg - 1, f1, fny, 10.0 / (n as f64 * CYCLE));
    for kind in [Kind::White, Kind::Lorentz, Kind::Walk, Kind::OneOverF2, Kind::OneOverF4] {
        let name = match kind { Kind::White => "white", Kind::Lorentz => "lorentzian tau 20 s", Kind::Walk => "random walk q 0.01", Kind::OneOverF2 => "1/f, 2 terms/decade", Kind::OneOverF4 => "1/f, 4 terms/decade" };
        let (ncal, ntest) = (40usize, 100usize);
        let run = |seeds: Vec<u64>| -> Vec<Vec<f64>> {
            // relative bin averages est/model, one vector per seed
            let chunks: Vec<Vec<u64>> = seeds.chunks(seeds.len().div_ceil(4)).map(|c| c.to_vec()).collect();
            let mut out: Vec<Vec<f64>> = Vec::new();
            std::thread::scope(|sc| {
                let hs: Vec<_> = chunks.iter().map(|c| { let (bins, freqs, kind) = (&bins, &freqs, kind); sc.spawn(move || c.iter().map(|&sd| {
                    let x = series_cap(kind, sd, n, 1.0 / 256.0, hmax);
                    let p = welch(&x, seg, CYCLE);
                    bins.iter().map(|b| if b.is_empty() { f64::NAN } else { (b.iter().map(|&k| p[k]).sum::<f64>() / b.len() as f64) / (b.iter().map(|&k| model(kind, freqs[k])).sum::<f64>() / b.len() as f64) }).collect::<Vec<f64>>()
                }).collect::<Vec<_>>()) }).collect();
                for h in hs { out.extend(h.join().unwrap()); }
            });
            out
        };
        let cal = run((1000..1000 + ncal as u64).collect());
        let test = run((5000..5000 + ntest as u64).collect());
        let mut sd = vec![f64::NAN; nbins];
        let mut mean_z = vec![f64::NAN; nbins];
        let mut sd_z = vec![f64::NAN; nbins];
        let (mut c2, mut c3, mut cells, mut any3) = (0, 0, 0, 0);
        for b in 0..nbins {
            if bins[b].is_empty() { continue; }
            let m = cal.iter().map(|r| r[b]).sum::<f64>() / ncal as f64;
            sd[b] = (cal.iter().map(|r| (r[b] - m).powi(2)).sum::<f64>() / (ncal as f64 - 1.0)).sqrt();
        }
        for r in &test {
            let mut flag = false;
            for b in 0..nbins {
                if bins[b].is_empty() { continue; }
                let z = (r[b] - 1.0) / sd[b];
                cells += 1;
                if z.abs() > 2.0 { c2 += 1; }
                if z.abs() > 3.0 { c3 += 1; flag = true; }
            }
            if flag { any3 += 1; }
        }
        for b in 0..nbins {
            if bins[b].is_empty() { continue; }
            let zs: Vec<f64> = test.iter().map(|r| (r[b] - 1.0) / sd[b]).collect();
            let m = zs.iter().sum::<f64>() / zs.len() as f64;
            mean_z[b] = m;
            sd_z[b] = (zs.iter().map(|z| (z - m).powi(2)).sum::<f64>() / (zs.len() as f64 - 1.0)).sqrt();
        }
        let first: Vec<String> = (0..nbins).filter(|&b| !bins[b].is_empty()).map(|b| format!("{:+.1}", (test[0][b] - 1.0) / sd[b])).collect();
        let first_ok = (0..nbins).filter(|&b| !bins[b].is_empty()).all(|b| ((test[0][b] - 1.0) / sd[b]).abs() < 3.0);
        println!("  {name:22} bins used {}; seed 5000 z [{}] -> {}", bins.iter().filter(|b| !b.is_empty()).count(), first.join(", "), if first_ok { "PASS" } else { "FAIL" });
        println!("  {:22} over {ntest} seeds: cells beyond 2 SE {:.3} (expect 0.046), beyond 3 SE {:.4} (expect 0.0027), realisations with any bin beyond 3 SE {}/{ntest}", "", c2 as f64 / cells as f64, c3 as f64 / cells as f64, any3);
        println!("  {:22} mean z by bin (bias; SE of the mean 0.1): [{}]", "", (0..nbins).filter(|&b| !bins[b].is_empty()).map(|b| format!("{:+.2}", mean_z[b])).collect::<Vec<_>>().join(", "));
        println!("  {:22} SD of z by bin (1 expected): [{}]", "", (0..nbins).filter(|&b| !bins[b].is_empty()).map(|b| format!("{:.2}", sd_z[b])).collect::<Vec<_>>().join(", "));
        println!("  {:22} first-bin / last-bin relative SD of the estimate: {:.3} / {:.3}", "", sd[(0..nbins).find(|&b| !bins[b].is_empty()).unwrap()], sd[nbins - 1]);
    }
    // control: the 1/f series judged against the exponent-1.2 design (amplitude matched at 0.02 Hz)
    let x = series_cap(Kind::OneOverF4, 5000, n, 1.0 / 256.0, hmax);
    let p = welch(&x, seg, CYCLE);
    let wrong = design(1.2, 1e-6, 0.3, 4.0, 1.5);
    let msum = |terms: &Vec<(f64, f64)>, f: f64| -> f64 { terms.iter().map(|&(tau, s2)| { let a = (-CYCLE / tau).exp(); s2 * 2.0 * CYCLE * (1.0 - a * a) / (1.0 - 2.0 * a * (2.0 * PI * f * CYCLE).cos() + a * a) }).sum() };
    let right = terms_of(Kind::OneOverF4);
    let scale = msum(&right, 0.02) / msum(&wrong, 0.02);
    let mut worst: f64 = 0.0;
    for b in 0..nbins {
        if bins[b].is_empty() { continue; }
        let est = bins[b].iter().map(|&k| p[k]).sum::<f64>() / bins[b].len() as f64;
        let mo = scale * bins[b].iter().map(|&k| msum(&wrong, freqs[k])).sum::<f64>() / bins[b].len() as f64;
        let rel = est / mo - 1.0;
        worst = worst.max(rel.abs());
    }
    println!("  control: 1/f series against the exponent-1.2 model (amplitude matched at 0.02 Hz): worst relative bin error {worst:.2} (the bin SEs are 0.01 to 0.3) -> {}", if worst > 0.5 { "FAIL (as it must)" } else { "PASSES: control too weak" });
}

/// How the leaf spacing biases the sampled PSD near Nyquist (the finding of the first full-scale run).
fn leaf_mode() {
    let n = 1usize << 18;
    let seg = 1usize << 13;
    let freqs: Vec<f64> = (0..=seg / 2).map(|k| k as f64 / (seg as f64 * CYCLE)).collect();
    let fny = 0.5 / CYCLE;
    println!("Leaf spacing against the bias of the sampled PSD, {n} shots, segments {seg}, 24 seeds; bias = mean over the band of est/model - 1");
    println!("  kind                 leaf h (s)   band 0.5-0.75 Nyq   0.75-1 Nyq   top 3 % of the band   ns/shot");
    for (kind, name) in [(Kind::Lorentz, "lorentzian tau 20 s"), (Kind::OneOverF2, "1/f, 2 terms/decade")] {
        for &leaf in &[1.0 / 64.0, 1.0 / 256.0, 1.0 / 1024.0, 1.0 / 4096.0, 1.0 / 16384.0] {
            if kind == Kind::OneOverF2 && leaf < 1.0 / 1024.0 { continue; }
            let hs: Vec<(usize, usize)> = vec![(0, 0)];
            let _ = hs;
            let mut acc = [0.0f64; 3];
            let mut cnt = [0usize; 3];
            let t0 = Instant::now();
            let runs: Vec<Vec<f64>> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..4u64).map(|w| sc.spawn(move || (0..6u64).map(|i| { let x = series_leaf(kind, 7000 + w * 6 + i, n, leaf); welch(&x, seg, CYCLE) }).collect::<Vec<_>>())).collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            let dt = t0.elapsed().as_secs_f64() * 4.0 / (24.0 * n as f64) * 1e9;
            for p in &runs {
                for (band, (lo, hi)) in [(0.5, 0.75), (0.75, 1.0), (0.97, 1.0)].iter().enumerate() {
                    for k in 1..=seg / 2 {
                        let x = freqs[k] / fny;
                        if x >= *lo && x < *hi + if band > 0 { 0.0001 } else { 0.0 } {
                            acc[band] += p[k] / model(kind, freqs[k]) - 1.0;
                            cnt[band] += 1;
                        }
                    }
                }
            }
            let h = { let t = OuTerm::new(1.0, 20.0, 1, 0, 0, leaf); t.h };
            println!("  {name:20} {h:10.5}     {:+.4}              {:+.4}       {:+.4}              {:6.0}", acc[0] / cnt[0] as f64, acc[1] / cnt[1] as f64, acc[2] / cnt[2] as f64, dt);
        }
    }
}

/// The sweep cache against the plain descent, over long jittered sweeps and many tau.
fn verify_sweep() {
    let mut bad = 0u64;
    let mut total = 0u64;
    for &tau in &[0.017, 0.1, 1.0, 20.0, 1e3, 1e5, 5e6] {
        for &leaf in &[1.0 / 64.0, 1.0 / 256.0, 1.0 / 1024.0] {
            let mut a = OuTerm::new(1.3, tau, 17, 3, 5, leaf);
            let mut b = OuTerm::new(1.3, tau, 17, 3, 5, leaf);
            for k in 0..200_000u64 {
                let t = 3e5 + CYCLE * k as f64 + ((keyed(4, 1, 0, k) >> 11) as f64 / 9007199254740992.0 - 0.5) * 0.2;
                total += 1;
                if a.value(t).to_bits() != b.value_sweep(t).to_bits() { bad += 1; }
            }
        }
    }
    println!("sweep cache vs plain descent: {bad} differences in {total} values (7 tau x 3 leaf ratios x 200000 jittered shots)");
}

/// Does the segment length bias the Welch estimate of a steep red spectrum near Nyquist?
fn seglen_mode() {
    let n = 1usize << 20;
    println!("Welch segment length against the bias near Nyquist, 1/f 2 terms/decade, leaf 1/1024, {n} shots, 8 seeds; bias of est/model - 1 in 0.75-1 Nyq");
    let kind = Kind::OneOverF2;
    let series_all: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..8u64).map(|i| sc.spawn(move || series_leaf(kind, 9000 + i, n, 1.0 / 1024.0))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for &seg in &[1usize << 9, 1 << 11, 1 << 13, 1 << 15, 1 << 17] {
        let fny = 0.5 / CYCLE;
        let mut acc = 0.0;
        let mut cnt = 0usize;
        for x in &series_all {
            let p = welch(x, seg, CYCLE);
            for k in 1..=seg / 2 {
                let f = k as f64 / (seg as f64 * CYCLE);
                if f / fny >= 0.75 { acc += p[k] / model(kind, f) - 1.0; cnt += 1; }
            }
        }
        println!("  segment 2^{:2}: bias {:+.4}", seg.trailing_zeros(), acc / cnt as f64);
    }
}

/// ns per shot of a whole 1/f (2 terms per decade), with and without the leaf cap, and per 31-shot window start.
fn cost_mode() {
    let n = 1usize << 18;
    println!("Cost of a 1/f noise (2 terms/decade, margin 1.5 decades, band 1e-6..0.3 Hz), one thread, 1.46 s cycle, {n} shots:");
    for (label, hmax) in [("leaf tau/256, no cap", f64::INFINITY), ("leaf capped at 2^-9 s", pow2(-9))] {
        let terms = terms_of(Kind::OneOverF2);
        let mut ts: Vec<OuTerm> = terms.iter().enumerate().map(|(i, &(tau, s2))| OuTerm::new(s2, tau, 5, i as u64, 0, (1.0f64 / 256.0).min(hmax / tau))).collect();
        let t0 = Instant::now();
        let mut acc = 0.0;
        for k in 0..n {
            let t = 3e5 + CYCLE * k as f64;
            for o in ts.iter_mut() { acc += o.value_sweep(t); }
        }
        let sweep = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
        // window starts: 31 shots from a random start, fresh evaluators (no cache) per tower-window
        let windows = 2000usize;
        let t1 = Instant::now();
        for wi in 0..windows {
            let start = 1e3 + 7.3e5 * (keyed(77, 1, 0, wi as u64) >> 11) as f64 / 9007199254740992.0 * 1e3;
            let mut ts: Vec<OuTerm> = terms.iter().enumerate().map(|(i, &(tau, s2))| OuTerm::new(s2, tau, 5, i as u64, 0, (1.0f64 / 256.0).min(hmax / tau))).collect();
            for k in 0..31 {
                let t = start + CYCLE * k as f64;
                for o in ts.iter_mut() { acc += o.value_sweep(t); }
            }
        }
        let win = t1.elapsed().as_secs_f64() * 1e6 / windows as f64;
        println!("  {label:24} {} terms: {sweep:7.0} ns/shot in a long sweep; {win:6.1} us per 31-shot tower-window including building the terms (sink {acc:.2e})", terms.len());
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("cost") => cost_mode(),
        Some("seglen") => seglen_mode(),
        Some("verify_sweep") => verify_sweep(),
        Some("leaf") => leaf_mode(),
        Some("psd") => psd_mode(std::env::args().nth(2).map(|v| v.parse().unwrap()).unwrap_or(f64::INFINITY)),
        Some("check") => check(),
        Some("bench") => bench(),
        _ => eprintln!("usage: lab check | lab bench"),
    }
}
