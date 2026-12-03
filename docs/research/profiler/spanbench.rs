use std::cell::RefCell;
use std::hint::black_box;
use std::time::Instant;

const N: u64 = 2_000_000;

// The design's 32-byte record: callsite id, thread, depth, start, duration, two small arguments.
#[derive(Clone, Copy)]
struct Rec { meta: u32, tid: u16, depth: u16, start: u64, dur: u64, args: [u32; 2] }
const CAP: usize = 4096; // drained into the per-name histogram whenever it fills (a frame's worth of spans)
thread_local! {
    static BUF: RefCell<Vec<Rec>> = RefCell::new(Vec::with_capacity(CAP));
    static HIST: RefCell<[u64; 64]> = RefCell::new([0; 64]);
}
#[inline(always)]
fn push(r: Rec) {
    BUF.with(|b| {
        let mut b = b.borrow_mut();
        if b.len() == CAP {
            // the drain: log2 bucket of each duration, then the buffer is reused
            HIST.with(|h| { let mut h = h.borrow_mut(); for r in b.iter() { h[63 - (r.dur | 1).leading_zeros() as usize] += 1; } });
            b.clear();
        }
        b.push(r);
    });
}
static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct Own { meta: u32, start: u64 }
#[inline(always)]
fn tsc() -> u64 { unsafe { core::arch::x86_64::_rdtsc() } }
#[inline(always)]
fn own_begin(meta: u32) -> Option<Own> {
    if ON.load(std::sync::atomic::Ordering::Relaxed) { Some(Own { meta, start: tsc() }) } else { None }
}
#[inline(always)]
fn own_end(s: Option<Own>) {
    if let Some(s) = s { let d = tsc() - s.start; push(Rec { meta: s.meta, tid: 0, depth: 0, start: s.start, dur: d, args: [0; 2] }); }
}
#[inline(always)]
fn own_begin_instant(meta: u32) -> Option<(u32, Instant)> {
    if ON.load(std::sync::atomic::Ordering::Relaxed) { Some((meta, Instant::now())) } else { None }
}
#[inline(always)]
fn own_end_instant(s: Option<(u32, Instant)>, base: Instant) {
    if let Some((m, t)) = s { let d = t.elapsed().as_nanos() as u64; push(Rec { meta: m, tid: 0, depth: 0, start: (t - base).as_nanos() as u64, dur: d, args: [0; 2] }); }
}

fn work(i: u64) -> u64 { black_box(i.wrapping_mul(0x9E3779B97F4A7C15) >> 7) }

fn time(label: &str, mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX; let mut all = vec![];
    for _ in 0..7 { let t = Instant::now(); f(); let ns = t.elapsed().as_nanos() as f64 / N as f64; all.push(ns); best = best.min(ns); }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{label:<44} median {:7.1} ns/iter   min {:7.1}", all[3], best);
    all[3]
}

fn main() {
    let base_ns = time("bare loop (work only)", || { let mut a = 0; for i in 0..N { a ^= work(i); } black_box(a); });
    let _ = base_ns;
    ON.store(false, std::sync::atomic::Ordering::Relaxed);
    time("own: compiled, runtime OFF", || { let mut a = 0; for i in 0..N { let s = own_begin(1); a ^= work(i); own_end(s); } black_box(a); });
    ON.store(true, std::sync::atomic::Ordering::Relaxed);
    time("own: ON, rdtsc, thread-local Vec push", || { let mut a = 0; for i in 0..N { let s = own_begin(1); a ^= work(i); own_end(s); } black_box(a); });
    let base = Instant::now();
    time("own: ON, Instant::now, thread-local push", || { let mut a = 0; for i in 0..N { let s = own_begin_instant(1); a ^= work(i); own_end_instant(s, base); } black_box(a); });
    ON.store(false, std::sync::atomic::Ordering::Relaxed);
    time("Instant::now() alone, per call", || { let mut a = 0u64; for i in 0..N { a ^= work(i) ^ Instant::now().elapsed().as_nanos() as u64; } black_box(a); });

    // tracing, no subscriber (disabled at runtime)
    time("tracing span!, no subscriber (rt off)", || { let mut a = 0; for i in 0..N { let s = tracing::info_span!("w"); let _g = s.enter(); a ^= work(i); } black_box(a); });
    {
        use tracing_subscriber::prelude::*;
        let (layer, guard) = tracing_chrome::ChromeLayerBuilder::new().file("/dev/null").include_args(false).build();
        let sub = tracing_subscriber::registry().with(layer);
        tracing::subscriber::with_default(sub, || {
            time("tracing + tracing-chrome (registry), span", || { let mut a = 0; for i in 0..N { let s = tracing::info_span!("w"); let _g = s.enter(); a ^= work(i); } black_box(a); });
        });
        drop(guard);
        let sub = tracing_subscriber::registry();
        tracing::subscriber::with_default(sub, || {
            time("tracing + empty registry, span", || { let mut a = 0; for i in 0..N { let s = tracing::info_span!("w"); let _g = s.enter(); a ^= work(i); } black_box(a); });
        });
    }
    time("puffin scope, scopes OFF", || { let mut a = 0; for i in 0..N { puffin::profile_scope!("w"); a ^= work(i); } black_box(a); });
    puffin::set_scopes_on(true);
    time("puffin scope, scopes ON", || { let mut a = 0; for i in 0..N { puffin::profile_scope!("w"); a ^= work(i); } black_box(a); if true { puffin::GlobalProfiler::lock().new_frame(); } });
    let client = tracy_client::Client::start();
    time("tracy-client span (no viewer connected)", || { let mut a = 0; for i in 0..N { let _s = tracy_client::span!("w"); a ^= work(i); } black_box(a); });
    drop(client);
}
