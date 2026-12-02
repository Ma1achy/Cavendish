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

fn check() {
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

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("check") => check(),
        Some("bench") => bench(),
        _ => eprintln!("usage: lab check | lab bench"),
    }
}
