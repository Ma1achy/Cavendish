//! How busy the machine is around a run: a background-load sampler and a speed canary
//! (`docs/research/profiler.md` §6.4). A timing taken on a loaded machine is not the timing of
//! the code, and the summary says how loaded it was so that a person or an agent can tell.
//!
//! * **Linux**: `/proc/stat` gives every core's busy and idle ticks and `/proc/self/stat` this
//!   process's; the load is the system's busy share *less this process's* (`other-processes`).
//! * **Windows**: `typeperf` reads the system's total busy share once a second (`system-total`,
//!   which includes this process: the safe-Rust way, since this workspace forbids the `unsafe` that
//!   `GetSystemTimes` needs; the build PC's `before` reading and the canary are the clean ones).
//! * **Elsewhere**: `unavailable`; the canary still runs.
//!
//! The **canary** is a fixed arithmetic loop (about 5 ms): the same machine in the same state
//! gives the same best-of-five time, a throttled or contended one a longer time.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::model::Load;

/// One reading of the system's CPU ticks and this process's, in the same unit.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ticks {
    /// All ticks of all cores.
    total: f64,
    /// Ticks spent busy (not idle, not waiting for input or output).
    busy: f64,
    /// Ticks this process spent (user and system).
    own: f64,
}

/// Parses `/proc/stat`'s first line (`cpu  user nice system idle iowait irq softirq steal …`):
/// `(total, busy)` in ticks. Compiled on Linux, where it is used, and in tests, where it is
/// checked on every platform.
#[cfg(any(target_os = "linux", test))]
#[must_use]
pub fn parse_proc_stat(text: &str) -> Option<(f64, f64)> {
    let line = text.lines().find(|l| l.starts_with("cpu "))?;
    let v: Vec<f64> = line.split_whitespace().skip(1).take(8).filter_map(|w| w.parse().ok()).collect();
    if v.len() < 8 {
        return None;
    }
    let total: f64 = v.iter().sum();
    let idle = v[3] + v[4];
    Some((total, total - idle))
}

/// Parses `/proc/<pid>/stat`: the process's user plus system ticks (fields 14 and 15; the name in
/// parentheses may hold spaces, so fields are counted from the last `)`). Compiled like
/// [`parse_proc_stat`].
#[cfg(any(target_os = "linux", test))]
#[must_use]
pub fn parse_proc_self_stat(text: &str) -> Option<f64> {
    let rest = &text[text.rfind(')')? + 1..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    // After the name: state is field 3, so utime and stime are the 12th and 13th words here.
    let (u, s) = (f.get(11)?.parse::<f64>().ok()?, f.get(12)?.parse::<f64>().ok()?);
    Some(u + s)
}

/// Parses `typeperf`'s answer to one sample of `\Processor(_Total)\% Processor Time`: a CSV with a
/// header and a line `"timestamp","12.345678"`; returns the busy share, 0 to 1.
#[cfg(any(windows, test))]
#[must_use]
pub fn parse_typeperf(text: &str) -> Option<f64> {
    let line = text.lines().filter(|l| l.starts_with('"')).nth(1)?;
    let value = line.split(',').nth(1)?.trim().trim_matches('"');
    let percent: f64 = value.parse().ok()?;
    (0.0..=100.0001).contains(&percent).then(|| (percent / 100.0).clamp(0.0, 1.0))
}

#[cfg(target_os = "linux")]
fn read_ticks() -> Option<Ticks> {
    let (total, busy) = parse_proc_stat(&std::fs::read_to_string("/proc/stat").ok()?)?;
    let own = parse_proc_self_stat(&std::fs::read_to_string("/proc/self/stat").ok()?)?;
    Some(Ticks { total, busy, own })
}

#[cfg(not(target_os = "linux"))]
fn read_ticks() -> Option<Ticks> {
    None
}

/// The busy share of the other processes between two readings, 0 to 1.
fn other_share(a: Ticks, b: Ticks) -> Option<(f64, f64)> {
    let total = b.total - a.total;
    if total <= 0.0 {
        return None;
    }
    let other = ((b.busy - a.busy) - (b.own - a.own)).max(0.0);
    Some((other, total))
}

#[cfg(windows)]
fn typeperf_share() -> Option<f64> {
    let out = std::process::Command::new("typeperf")
        .args(["\\Processor(_Total)\\% Processor Time", "-sc", "1"])
        .output()
        .ok()?;
    parse_typeperf(&String::from_utf8_lossy(&out.stdout))
}

#[cfg(not(windows))]
fn typeperf_share() -> Option<f64> {
    None
}

/// The processor's name as the operating system gives it, or `unknown`.
#[must_use]
pub fn cpu_name() -> String {
    let name = std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|text| {
        let line = text.lines().find(|l| l.starts_with("model name"))?;
        line.split_once(':').map(|(_, name)| name.trim().to_owned())
    });
    if let Some(name) = name {
        return name;
    }
    std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".to_owned())
}

/// CPU seconds this process has used so far (user plus system, all threads), where the operating
/// system says so without `unsafe` (Linux; `None` elsewhere).
///
/// Its resolution is the kernel's tick, 10 ms: `/proc` counts in `USER_HZ`, which is 100 on every
/// mainstream Linux.
#[must_use]
pub fn process_cpu_seconds() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        parse_proc_self_stat(&std::fs::read_to_string("/proc/self/stat").ok()?).map(|t| t / 100.0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// The canary kernel's best of five times, milliseconds. A fixed arithmetic loop with no memory
/// traffic, long enough (about 5 ms) to be above the clock's resolution.
#[must_use]
pub fn canary_ms() -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let started = Instant::now();
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        let mut acc = 0.0f64;
        for _ in 0..3_000_000 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            acc += (x >> 11) as f64 * 1e-16;
        }
        std::hint::black_box((x, acc));
        best = best.min(started.elapsed().as_secs_f64() * 1e3);
    }
    best
}

/// Where the load comes from: the per-process ticks where the platform gives them
/// (`other-processes`), else `typeperf` on Windows (`system-total`), else nothing (`unavailable`).
fn choose_basis(have_ticks: bool, windows: bool) -> &'static str {
    if have_ticks {
        "other-processes"
    } else if windows {
        "system-total"
    } else {
        "unavailable"
    }
}

/// A running sampler: started before the script, finished after it.
pub struct LoadSampler {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<(f64, f64, f64, u32)>>,
    basis: &'static str,
    before: Option<f64>,
    canary_before: f64,
}

impl LoadSampler {
    /// Measures the load for a third of a second and the canary, then samples every quarter of a
    /// second (a second under `typeperf`) in a thread until [`LoadSampler::finish`].
    #[must_use]
    pub fn start() -> Self {
        let first = read_ticks();
        let basis = choose_basis(first.is_some(), cfg!(windows));
        let before = match (basis, first) {
            ("other-processes", Some(a)) => {
                std::thread::sleep(Duration::from_millis(300));
                read_ticks().and_then(|b| other_share(a, b)).map(|(o, t)| o / t)
            }
            ("system-total", _) => typeperf_share(),
            _ => None,
        };
        let canary_before = canary_ms();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = (basis != "unavailable").then(|| {
            std::thread::Builder::new()
                .name("cav-load".into())
                .spawn(move || sample_loop(&flag, basis))
                .expect("a thread can be spawned")
        });
        Self { stop, handle, basis, before, canary_before }
    }

    /// Stops sampling, runs the canary again and returns the [`Load`].
    #[must_use]
    pub fn finish(self) -> Load {
        self.stop.store(true, Ordering::Relaxed);
        let (sum, weight, max, samples) =
            self.handle.and_then(|h| h.join().ok()).unwrap_or((0.0, 0.0, 0.0, 0));
        Load {
            basis: self.basis.to_owned(),
            before: self.before,
            during_mean: (weight > 0.0).then(|| sum / weight),
            during_max: (samples > 0).then_some(max),
            samples,
            canary_ms: self.canary_before,
            canary_after_ms: canary_ms(),
        }
    }
}

/// The `system-total` loop: one reading (a busy share, 0 to 1) at a time from `read` until `stop`,
/// waiting `pause` after a reading that failed. `(Σ shares, count, largest, count)`; the Windows
/// path, taking its reader as an argument so that it is tested on every platform.
fn sample_totals(
    stop: &AtomicBool,
    mut read: impl FnMut() -> Option<f64>,
    pause: Duration,
) -> (f64, f64, f64, u32) {
    let (mut sum, mut weight, mut max, mut n) = (0.0, 0.0, 0.0f64, 0u32);
    while !stop.load(Ordering::Relaxed) {
        if let Some(share) = read() {
            sum += share;
            weight += 1.0;
            max = max.max(share);
            n += 1;
        } else {
            std::thread::sleep(pause);
        }
    }
    (sum, weight, max, n)
}

/// Samples until `stop`: `(Σ other-busy ticks, Σ ticks, largest share, samples)`; under
/// `typeperf` each sample has weight 1.
fn sample_loop(stop: &AtomicBool, basis: &str) -> (f64, f64, f64, u32) {
    let (mut sum, mut weight, mut max, mut n) = (0.0, 0.0, 0.0f64, 0u32);
    if basis == "system-total" {
        return sample_totals(stop, typeperf_share, Duration::from_secs(1));
    }
    let mut last = read_ticks();
    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(250));
        let now = read_ticks();
        if let Some((other, total)) = last.zip(now).and_then(|(a, b)| other_share(a, b)) {
            sum += other;
            weight += total;
            max = max.max(other / total);
            n += 1;
        }
        last = now;
    }
    (sum, weight, max, n)
}

/// [`choose_basis`] for the tests.
#[cfg(test)]
pub fn choose_basis_for_test(have_ticks: bool, windows: bool) -> &'static str {
    choose_basis(have_ticks, windows)
}

/// [`sample_totals`] with no pause, for the tests.
#[cfg(test)]
pub fn sample_totals_for_test(stop: &AtomicBool, read: impl FnMut() -> Option<f64>) -> (f64, f64, f64, u32) {
    sample_totals(stop, read, Duration::ZERO)
}
