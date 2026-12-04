//! Cavendish's instrumentation facade (`docs/research/profiler.md`, `TASK-S25-35`).
//!
//! Provides statement macros [`span!`], [`count!`], [`gauge!`], and [`tag!`], cross-thread context
//! propagation ([`context`] and [`adopt`]), per-thread 32-byte [`SpanRecord`] buffers drained into
//! 1,900-bucket (~1 % logarithmic width) percentile histograms and a bounded 512-frame ring, plus
//! the compile-time `prof` feature and the atomic run-time [`PROF_STATE`] switch.
//!
//! ## What this crate is for
//! Recording deterministic work counters, state counters, gauges, run tags, and hierarchical CPU
//! spans across native worker pools and the single-threaded web build without vendor lock-in or
//! perturbation of engine arithmetic.
//!
//! Units and conventions: all timestamps and durations are monotonic `u64` nanoseconds measured
//! from process start via `web_time::Instant` (`std::time::Instant` natively, `performance.now()`
//! in a browser); British English throughout.
//!
//! ## What it may depend on
//! No workspace crate, and only `web-time` from outside (optional, enabled solely by the `prof`
//! feature). `#![forbid(unsafe_code)]` is enforced across the crate. Without the test-only
//! `prof-poison` feature, nothing in this crate has any path to alter an engine value.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "prof")]
pub mod histogram;
#[cfg(feature = "prof")]
pub mod overhead;
#[cfg(feature = "prof")]
pub mod ring;

use std::collections::BTreeMap;

/// Capacity (in 32-byte [`SpanRecord`]s) of each thread's local event buffer (`128 KiB`).
pub const THREAD_BUFFER_CAP: usize = 4096;

/// Maximum tracked same-thread nesting depth for self-time accounting.
pub const MAX_SPAN_DEPTH: usize = 64;

/// Run-time profiling state stored in `PROF_STATE` (`docs/research/profiler.md` §2.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum State {
    /// Run-time off: every macro performs one relaxed byte load and branches out.
    #[default]
    Off = 0,
    /// Counters, gauges, and tags are recorded; spans are skipped.
    Counters = 1,
    /// Counters, gauges, tags, and `L0` + `L1` spans are recorded.
    Spans = 2,
    /// Everything including fine `L2` (`--detail`) spans is recorded.
    Detail = 3,
}

impl State {
    /// Decodes the logical [`State`] from the low two bits of `raw`.
    #[inline(always)]
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw & 0x03 {
            1 => Self::Counters,
            2 => Self::Spans,
            3 => Self::Detail,
            _ => Self::Off,
        }
    }
}

/// Granularity level of a [`span!`] callsite (`docs/research/profiler.md` §2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Level {
    /// Frame root and top-level phases (a handful per frame).
    L0 = 0,
    /// Subsystem operations lasting at least `20 µs` at `p50` (up to a few hundred per frame).
    L1 = 1,
    /// Fine per-chunk or per-leaf-block operations lasting at least `5 µs` at `p50` (`--detail`).
    L2 = 2,
}

impl Level {
    /// Minimum [`State`] discriminant required for a span of this level to record.
    #[inline(always)]
    #[must_use]
    pub const fn min_state_raw(self) -> u8 {
        match self {
            Self::L0 | Self::L1 => State::Spans as u8,
            Self::L2 => State::Detail as u8,
        }
    }
}

/// Determinism class of a [`count!`] counter (`docs/research/profiler.md` §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CounterClass {
    /// Exact and thread-count-independent given scene, parameters, and synchronous script mode.
    Work = 0,
    /// Timing- or thread-schedule-dependent counter compared statistically across runs.
    State = 1,
}

impl CounterClass {
    /// Default class inferred from counter `name` (`state.*` → [`Self::State`], otherwise [`Self::Work`]).
    #[inline(always)]
    #[must_use]
    pub const fn from_name(name: &str) -> Self {
        let bytes = name.as_bytes();
        if bytes.len() >= 6
            && bytes[0] == b's'
            && bytes[1] == b't'
            && bytes[2] == b'a'
            && bytes[3] == b't'
            && bytes[4] == b'e'
            && bytes[5] == b'.'
        {
            Self::State
        } else {
            Self::Work
        }
    }
}

/// Static source metadata of a [`span!`] callsite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallsiteMeta {
    /// Stable `subsystem.operation` span name.
    pub name: &'static str,
    /// Rust module path (`module_path!()`).
    pub module: &'static str,
    /// Source file path (`file!()`).
    pub file: &'static str,
    /// Source line number (`line!()`).
    pub line: u32,
    /// Span granularity level.
    pub level: Level,
}

/// Fixed-size 32-byte span event written into a thread's local buffer (`docs/research/profiler.md` §2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SpanRecord {
    /// Registered callsite identifier.
    pub callsite: u32,
    /// Profiler thread identifier (`0..`).
    pub thread: u16,
    /// Same-thread nesting depth (`0` at thread root).
    pub depth: u16,
    /// Span start timestamp in nanoseconds since the profiler epoch.
    pub start_ns: u64,
    /// Span duration in nanoseconds.
    pub duration_ns: u64,
    /// Up to two small `u32` arguments attached to the span.
    pub args: [u32; 2],
}

const _: () = assert!(size_of::<SpanRecord>() == 32);

/// Aggregated statistics for one span callsite in a [`Snapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanStats {
    /// Callsite identifier (`0..`).
    pub id: u32,
    /// Static callsite metadata.
    pub meta: CallsiteMeta,
    /// Total invocations drained.
    pub count: u64,
    /// Sum of inclusive durations in nanoseconds.
    pub total_ns: u64,
    /// Sum of same-thread exclusive durations in nanoseconds (`duration - same_thread_children`).
    pub self_ns: u64,
    /// Sum of cross-thread adopted child durations in nanoseconds (`context` / `adopt`).
    pub adopted_work_ns: u64,
    /// Minimum duration in nanoseconds.
    pub min_ns: u64,
    /// Median (`p50`) duration in nanoseconds from the 1,900-bucket log histogram.
    pub p50_ns: u64,
    /// 90th-percentile (`p90`) duration in nanoseconds.
    pub p90_ns: u64,
    /// 99th-percentile (`p99`) duration in nanoseconds.
    pub p99_ns: u64,
    /// Exact maximum duration in nanoseconds.
    pub max_ns: u64,
}

/// Aggregated value of one counter in a [`Snapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CounterSnapshot {
    /// Counter name.
    pub name: &'static str,
    /// Counter class (`Work` vs `State`).
    pub class: CounterClass,
    /// Accumulated counter value.
    pub value: u64,
    /// Number of `count!` additions executed.
    pub adds: u64,
}

/// Aggregated distribution of one gauge in a [`Snapshot`].
#[derive(Clone, Debug, PartialEq)]
pub struct GaugeSnapshot {
    /// Gauge name.
    pub name: &'static str,
    /// Number of samples recorded.
    pub count: u64,
    /// Most recently flushed sample value.
    pub last: f64,
    /// Minimum sample value.
    pub min: f64,
    /// Median (`p50`) of non-negative magnitude from the log histogram.
    pub p50: f64,
    /// 99th-percentile (`p99`) of non-negative magnitude from the log histogram.
    pub p99: f64,
    /// Maximum sample value.
    pub max: f64,
}

/// Recorded cross-thread parent-to-child adoption link (`context` → `adopt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossThreadEdge {
    /// Monotonic flow identifier connecting parent to child.
    pub flow_id: u64,
    /// Parent span callsite identifier.
    pub parent_callsite: u32,
    /// Parent thread identifier.
    pub parent_thread: u16,
    /// Child root span callsite identifier on the worker thread.
    pub child_callsite: u32,
    /// Worker thread identifier.
    pub child_thread: u16,
    /// Duration of the adopted child root span in nanoseconds.
    pub duration_ns: u64,
}

/// Summary of a retained frame in a [`Snapshot`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameSummary {
    /// Monotonic 0-based frame index.
    pub index: u64,
    /// Frame start in nanoseconds since epoch.
    pub start_ns: u64,
    /// Frame duration in nanoseconds.
    pub duration_ns: u64,
    /// Span records retained in this frame's ring slot.
    pub spans: Vec<SpanRecord>,
    /// Span records dropped past the per-frame ring cap.
    pub dropped_spans: u64,
}

/// Point-in-time snapshot of all flushed profiler data.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// Run-level `tag!` metadata in deterministic key order.
    pub tags: BTreeMap<String, String>,
    /// Registered thread names indexed by thread id.
    pub threads: Vec<String>,
    /// Per-callsite span statistics and percentiles.
    pub spans: Vec<SpanStats>,
    /// Accumulated counters.
    pub counters: Vec<CounterSnapshot>,
    /// Sampled gauges.
    pub gauges: Vec<GaugeSnapshot>,
    /// Completed frames currently in the bounded 512-frame ring.
    pub frames: Vec<FrameSummary>,
    /// Total completed frames since start or last `reset`.
    pub total_frames: u64,
    /// Frame duration `p50` in nanoseconds across all completed frames.
    pub frame_p50_ns: u64,
    /// Frame duration `p90` in nanoseconds across all completed frames.
    pub frame_p90_ns: u64,
    /// Frame duration `p99` in nanoseconds across all completed frames.
    pub frame_p99_ns: u64,
    /// Exact maximum frame duration in nanoseconds.
    pub frame_max_ns: u64,
    /// Cross-thread adoption links (`context` / `adopt`).
    pub cross_thread: Vec<CrossThreadEdge>,
    /// Total instrumentation sites (`span!`, `count!`, `gauge!`) executed while active (`prof.sites`).
    pub sites_executed: u64,
    /// Total `count!` additions executed while active.
    pub counter_adds: u64,
}

/// Cross-thread parent span handle captured by [`context`] and installed on a worker by [`adopt`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Context {
    #[cfg(feature = "prof")]
    flow_id: u64,
    #[cfg(feature = "prof")]
    parent_callsite: u32,
    #[cfg(feature = "prof")]
    parent_thread: u16,
    #[cfg(feature = "prof")]
    active: bool,
}

/// Planted fault modes used solely by `PR-P2` control-arm tests (`docs/research/profiler.md` §2.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlantedFault {
    /// Normal operation: zero planted delay.
    #[default]
    None,
    /// `PR-P2a` control: 200 ns spin on every site (`span!`, `count!`, `gauge!`) while state is `Off`.
    SiteDelay200Ns,
    /// `PR-P2c` / `PR-P2e` control: 2 µs (2,000 ns) spin on every recorded span.
    SpanSpin2Us,
}

// ============================================================================
// Poison hook (`PR-P1` control, `docs/research/profiler.md` §2.6)
// ============================================================================

#[cfg(feature = "prof-poison")]
mod poison_imp {
    use std::sync::atomic::{AtomicBool, Ordering};

    static POISON_ARMED: AtomicBool = AtomicBool::new(true);

    #[inline(always)]
    pub fn poison(x: f64) -> f64 {
        if crate::state() != crate::State::Off && POISON_ARMED.load(Ordering::Relaxed) && x.is_finite() {
            x.next_up()
        } else {
            x
        }
    }

    pub fn with_poison_armed<R>(armed: bool, f: impl FnOnce() -> R) -> R {
        struct Guard(bool);
        impl Drop for Guard {
            fn drop(&mut self) {
                POISON_ARMED.store(self.0, Ordering::Relaxed);
            }
        }
        let prev = POISON_ARMED.swap(armed, Ordering::Relaxed);
        let _g = Guard(prev);
        f()
    }
}

/// Test-only `PR-P1` control hook (`docs/research/profiler.md` §2.6).
///
/// Without Cargo feature `prof-poison`, this is a `const` identity function with no access to any
/// profiler state. With `prof-poison` enabled, it returns `x` unchanged when [`state()`] is
/// [`State::Off`] and `x.next_up()` (+1 ulp) when profiling is active (and armed).
#[cfg(not(feature = "prof-poison"))]
#[inline(always)]
#[must_use]
pub const fn poison(x: f64) -> f64 {
    x
}

/// Test-only `PR-P1` control hook (`docs/research/profiler.md` §2.6): adds 1 ulp (`next_up`) when
/// [`state()`] is not [`State::Off`] and poison is armed (on by default under `prof-poison`).
#[cfg(feature = "prof-poison")]
#[inline(always)]
#[must_use]
pub fn poison(x: f64) -> f64 {
    poison_imp::poison(x)
}

/// Temporarily sets whether the `prof-poison` hook is armed while running `f` (no-op without
/// feature `prof-poison`).
#[inline(always)]
pub fn with_poison_armed<R>(armed: bool, f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "prof-poison")]
    {
        poison_imp::with_poison_armed(armed, f)
    }
    #[cfg(not(feature = "prof-poison"))]
    {
        let _ = armed;
        f()
    }
}

// ============================================================================
// Active implementation (`feature = "prof"`)
// ============================================================================

#[cfg(feature = "prof")]
mod imp {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;
    use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock, PoisonError};
    use web_time::Instant;

    use crate::histogram::Histogram;
    use crate::ring::{FRAME_RING_CAP, FrameRing};
    use crate::{
        CallsiteMeta, Context, CounterClass, CounterSnapshot, CrossThreadEdge, FrameSummary, GaugeSnapshot,
        MAX_SPAN_DEPTH, PlantedFault, SpanRecord, SpanStats, State, THREAD_BUFFER_CAP,
    };

    /// Bit set in `PROF_STATE` for the `PR-P2c` planted 2 µs span spin control.
    pub const FLAG_SPAN_SPIN_2US: u8 = 0x40;
    /// Bit set in `PROF_STATE` for the `PR-P2a` planted 200 ns site delay control.
    pub const FLAG_SITE_DELAY_200NS: u8 = 0x80;

    /// Maximum registered callsites / counters / gauges / cross-thread edges so memory stays bounded.
    const MAX_CALLSITES: usize = 4096;
    const MAX_COUNTERS: usize = 2048;
    const MAX_GAUGES: usize = 1024;
    const MAX_THREADS: usize = 1024;
    const MAX_CROSS_EDGES: usize = 16_384;

    /// Global atomic run-time switch read with `Ordering::Relaxed` at every instrumentation site.
    pub static PROF_STATE: AtomicU8 = AtomicU8::new(0);

    static EPOCH: OnceLock<Instant> = OnceLock::new();
    static NEXT_FLOW_ID: AtomicU64 = AtomicU64::new(1);
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();

    #[inline(always)]
    pub fn now_ns() -> u64 {
        EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }

    #[inline(always)]
    fn spin_ns(delay_ns: u64) {
        let start = Instant::now();
        while (start.elapsed().as_nanos() as u64) < delay_ns {
            std::hint::spin_loop();
        }
    }

    struct CallsiteSlot {
        meta: CallsiteMeta,
        histogram: Histogram,
        count: u64,
        total_ns: u64,
        self_ns: u64,
        adopted_work_ns: u64,
    }

    struct CounterSlot {
        name: &'static str,
        class: CounterClass,
        value: u64,
        adds: u64,
    }

    struct GaugeSlot {
        name: &'static str,
        histogram: Histogram,
        count: u64,
        last: f64,
        min: f64,
        max: f64,
    }

    struct Registry {
        callsites: Vec<CallsiteSlot>,
        counters: Vec<CounterSlot>,
        gauges: Vec<GaugeSlot>,
        threads: Vec<String>,
        tags: BTreeMap<String, String>,
        frame_ring: FrameRing,
        frame_histogram: Histogram,
        cross_thread: Vec<CrossThreadEdge>,
        sites_executed: u64,
        counter_adds: u64,
    }

    impl Registry {
        fn new() -> Self {
            Self {
                callsites: Vec::with_capacity(64),
                counters: Vec::with_capacity(32),
                gauges: Vec::with_capacity(16),
                threads: Vec::with_capacity(16),
                tags: BTreeMap::new(),
                frame_ring: FrameRing::new(FRAME_RING_CAP),
                frame_histogram: Histogram::new(),
                cross_thread: Vec::new(),
                sites_executed: 0,
                counter_adds: 0,
            }
        }

        fn reset_data(&mut self) {
            for c in &mut self.callsites {
                c.histogram.clear();
                c.count = 0;
                c.total_ns = 0;
                c.self_ns = 0;
                c.adopted_work_ns = 0;
            }
            for c in &mut self.counters {
                c.value = 0;
                c.adds = 0;
            }
            for g in &mut self.gauges {
                g.histogram.clear();
                g.count = 0;
                g.last = 0.0;
                g.min = f64::INFINITY;
                g.max = f64::NEG_INFINITY;
            }
            self.tags.clear();
            self.frame_ring.clear();
            self.frame_histogram.clear();
            self.cross_thread.clear();
            self.sites_executed = 0;
            self.counter_adds = 0;
        }
    }

    fn registry() -> &'static Mutex<Registry> {
        REGISTRY.get_or_init(|| Mutex::new(Registry::new()))
    }

    fn lock_registry() -> std::sync::MutexGuard<'static, Registry> {
        registry().lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[derive(Clone, Copy)]
    struct GaugeSample {
        id: u32,
        value: f64,
    }

    #[derive(Clone, Copy, Default)]
    struct OpenSpan {
        callsite: u32,
        raw_state: u8,
        depth: u16,
        prev_top: u32,
        start_ns: u64,
        args: [u32; 2],
    }

    const FAST_COUNTER_SLOTS: usize = 128;

    #[derive(Clone, Copy)]
    struct FastCounterCell {
        value: u64,
        adds: u64,
    }

    struct ThreadProf {
        tid: u16,
        open_spans: [OpenSpan; MAX_SPAN_DEPTH],
        /// Accumulated duration of completed direct children at each nesting depth, preserved across
        /// mid-frame buffer drains so self-time (`duration - children_ns[depth + 1]`) stays exact.
        children_ns: [u64; MAX_SPAN_DEPTH + 1],
        spans: Vec<SpanRecord>,
        counter_values: Vec<u64>,
        counter_adds_by_id: Vec<u64>,
        gauges: Vec<GaugeSample>,
        adopted_edges: Vec<CrossThreadEdge>,
        adopted_ctx: Option<Context>,
        adopted_root_depth: Option<u16>,
        sites_executed: u64,
        counter_adds: u64,
    }

    impl ThreadProf {
        fn new() -> Self {
            let default_name = std::thread::current().name().unwrap_or("thread").to_owned();
            let tid = {
                let mut reg = lock_registry();
                if reg.threads.len() < MAX_THREADS {
                    let id = reg.threads.len() as u16;
                    reg.threads.push(default_name);
                    id
                } else {
                    (MAX_THREADS - 1) as u16
                }
            };
            Self {
                tid,
                open_spans: [OpenSpan::default(); MAX_SPAN_DEPTH],
                children_ns: [0; MAX_SPAN_DEPTH + 1],
                spans: Vec::with_capacity(THREAD_BUFFER_CAP),
                counter_values: Vec::new(),
                counter_adds_by_id: Vec::new(),
                gauges: Vec::new(),
                adopted_edges: Vec::new(),
                adopted_ctx: None,
                adopted_root_depth: None,
                sites_executed: 0,
                counter_adds: 0,
            }
        }

        #[cold]
        fn drain_into_registry(&mut self) {
            let fast_sites = FAST_SITES.try_with(|c| c.replace(0)).unwrap_or(0);
            let fast_cadds = FAST_COUNTER_ADDS.try_with(|c| c.replace(0)).unwrap_or(0);
            self.sites_executed = self.sites_executed.saturating_add(fast_sites);
            self.counter_adds = self.counter_adds.saturating_add(fast_cadds);
            let _ = FAST_COUNTERS.try_with(|arr| {
                for (id, cell) in arr.iter().enumerate() {
                    let snap = cell.replace(FastCounterCell { value: 0, adds: 0 });
                    if snap.adds > 0 {
                        if self.counter_values.len() <= id {
                            self.counter_values.resize(id + 1, 0);
                            self.counter_adds_by_id.resize(id + 1, 0);
                        }
                        self.counter_values[id] = self.counter_values[id].saturating_add(snap.value);
                        self.counter_adds_by_id[id] = self.counter_adds_by_id[id].saturating_add(snap.adds);
                    }
                }
            });

            if self.spans.is_empty()
                && self.sites_executed == 0
                && self.counter_adds == 0
                && self.gauges.is_empty()
                && self.adopted_edges.is_empty()
                && self.counter_adds_by_id.iter().all(|&a| a == 0)
            {
                return;
            }
            let mut reg = lock_registry();
            reg.sites_executed = reg.sites_executed.saturating_add(self.sites_executed);
            self.sites_executed = 0;
            reg.counter_adds = reg.counter_adds.saturating_add(self.counter_adds);
            self.counter_adds = 0;

            if !self.spans.is_empty() {
                reg.frame_ring.push_records(&self.spans);
                for r in &self.spans {
                    let d = (r.depth as usize).min(MAX_SPAN_DEPTH - 1);
                    let child_sum = self.children_ns[d + 1];
                    self.children_ns[d + 1] = 0;
                    let self_ns = r.duration_ns.saturating_sub(child_sum);
                    if d > 0 {
                        self.children_ns[d] = self.children_ns[d].saturating_add(r.duration_ns);
                    } else {
                        self.children_ns[0] = 0;
                    }
                    if let Some(slot) = reg.callsites.get_mut(r.callsite as usize) {
                        slot.histogram.record(r.duration_ns);
                        slot.count = slot.count.saturating_add(1);
                        slot.total_ns = slot.total_ns.saturating_add(r.duration_ns);
                        slot.self_ns = slot.self_ns.saturating_add(self_ns);
                    }
                }
                self.spans.clear();
            }

            for (id, (&val, &adds)) in
                self.counter_values.iter().zip(self.counter_adds_by_id.iter()).enumerate()
            {
                if adds > 0
                    && let Some(slot) = reg.counters.get_mut(id)
                {
                    slot.value = slot.value.saturating_add(val);
                    slot.adds = slot.adds.saturating_add(adds);
                }
            }
            self.counter_values.fill(0);
            self.counter_adds_by_id.fill(0);

            for g in self.gauges.drain(..) {
                if let Some(slot) = reg.gauges.get_mut(g.id as usize) {
                    let mag = if g.value.is_finite() && g.value >= 0.0 { g.value.round() as u64 } else { 0 };
                    slot.histogram.record(mag);
                    slot.count = slot.count.saturating_add(1);
                    slot.last = g.value;
                    if g.value < slot.min {
                        slot.min = g.value;
                    }
                    if g.value > slot.max {
                        slot.max = g.value;
                    }
                }
            }

            for edge in self.adopted_edges.drain(..) {
                if let Some(parent) = reg.callsites.get_mut(edge.parent_callsite as usize) {
                    parent.adopted_work_ns = parent.adopted_work_ns.saturating_add(edge.duration_ns);
                }
                if reg.cross_thread.len() < MAX_CROSS_EDGES {
                    reg.cross_thread.push(edge);
                }
            }
        }
    }

    impl Drop for ThreadProf {
        fn drop(&mut self) {
            self.drain_into_registry();
        }
    }

    thread_local! {
        /// Fast `const`-initialised per-thread nesting depth (`gs:[offset]` with no lazy-init
        /// branch or `RefCell` borrow).
        static FAST_DEPTH: std::cell::Cell<u16> = const { std::cell::Cell::new(0) };
        /// Fast `const`-initialised top-of-stack callsite id for [`context`].
        static FAST_TOP_CALLSITE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// Fast `const`-initialised `prof.sites` counter.
        static FAST_SITES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// Fast `const`-initialised `count!` invocation counter.
        static FAST_COUNTER_ADDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// Fast `const`-initialised flat counter table for the first 128 counter callsites,
        /// avoiding `RefCell` / `Vec` bounds checks on `count!` hot loops.
        static FAST_COUNTERS: [std::cell::Cell<FastCounterCell>; FAST_COUNTER_SLOTS] =
            const { [const { std::cell::Cell::new(FastCounterCell { value: 0, adds: 0 }) }; FAST_COUNTER_SLOTS] };
        /// Ensure `TLS` destructor is registered on any thread that touches `FAST_COUNTERS` so
        /// OS thread exit flushes `FAST_COUNTERS` into the registry.
        static FAST_TLS_ARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static TLS: RefCell<ThreadProf> = RefCell::new(ThreadProf::new());
    }

    #[cold]
    fn register_callsite_slow(slot: &AtomicU32, meta: &CallsiteMeta) -> u32 {
        let mut reg = lock_registry();
        if let Some(existing) = reg
            .callsites
            .iter()
            .position(|c| c.meta.name == meta.name && c.meta.file == meta.file && c.meta.line == meta.line)
        {
            let id = existing as u32;
            slot.store(id, Ordering::Relaxed);
            return id;
        }
        let id = if reg.callsites.len() < MAX_CALLSITES {
            let id = reg.callsites.len() as u32;
            reg.callsites.push(CallsiteSlot {
                meta: *meta,
                histogram: Histogram::new(),
                count: 0,
                total_ns: 0,
                self_ns: 0,
                adopted_work_ns: 0,
            });
            id
        } else {
            (MAX_CALLSITES - 1) as u32
        };
        slot.store(id, Ordering::Relaxed);
        id
    }

    #[cold]
    fn register_counter_slow(slot: &AtomicU32, name: &'static str, class: CounterClass) -> u32 {
        let mut reg = lock_registry();
        if let Some(existing) = reg.counters.iter().position(|c| c.name == name) {
            let id = existing as u32;
            slot.store(id, Ordering::Relaxed);
            return id;
        }
        let id = if reg.counters.len() < MAX_COUNTERS {
            let id = reg.counters.len() as u32;
            reg.counters.push(CounterSlot { name, class, value: 0, adds: 0 });
            id
        } else {
            (MAX_COUNTERS - 1) as u32
        };
        slot.store(id, Ordering::Relaxed);
        id
    }

    #[cold]
    fn register_gauge_slow(slot: &AtomicU32, name: &'static str) -> u32 {
        let mut reg = lock_registry();
        if let Some(existing) = reg.gauges.iter().position(|g| g.name == name) {
            let id = existing as u32;
            slot.store(id, Ordering::Relaxed);
            return id;
        }
        let id = if reg.gauges.len() < MAX_GAUGES {
            let id = reg.gauges.len() as u32;
            reg.gauges.push(GaugeSlot {
                name,
                histogram: Histogram::new(),
                count: 0,
                last: 0.0,
                min: f64::INFINITY,
                max: f64::NEG_INFINITY,
            });
            id
        } else {
            (MAX_GAUGES - 1) as u32
        };
        slot.store(id, Ordering::Relaxed);
        id
    }

    /// RAII guard for an active [`crate::span!`]. Niche-optimised via [`NonZeroU32`] so
    /// `Option<SpanGuard>` occupies 24 bytes with no extra tag word.
    /// 4-byte register-only RAII guard for an active [`crate::span!`].
    ///
    /// Holding a single [`NonZeroU32`] (`slot_index + 1`) ensures `Option<SpanGuard>` is 4 bytes
    /// and returns in `eax` under the Windows x64 ABI (never an `sret` stack slot), with `drop`
    /// passing `self.0` by value so disabled sites allocate zero stack memory in callers.
    pub struct SpanGuard(NonZeroU32);

    const _: () = assert!(size_of::<Option<SpanGuard>>() == 4);

    /// Enters an active span for [`crate::span!`], returning its 4-byte RAII [`SpanGuard`].
    #[inline(never)]
    pub fn enter_span(
        raw_state: u8,
        min_state_raw: u8,
        callsite_slot: &AtomicU32,
        meta: &CallsiteMeta,
        args: [u32; 2],
    ) -> Option<SpanGuard> {
        if (raw_state & FLAG_SITE_DELAY_200NS) != 0 {
            spin_ns(200);
        }
        let logical = raw_state & 0x03;
        if logical < min_state_raw {
            return None;
        }
        let mut id = callsite_slot.load(Ordering::Relaxed);
        if id == u32::MAX {
            id = register_callsite_slow(callsite_slot, meta);
        }
        let depth = FAST_DEPTH.get();
        let prev_top = FAST_TOP_CALLSITE.get();
        FAST_DEPTH.set(depth.saturating_add(1));
        FAST_TOP_CALLSITE.set(id);
        FAST_SITES.set(FAST_SITES.get().saturating_add(1));
        let d_idx = (depth as usize).min(MAX_SPAN_DEPTH - 1);
        let start_ns = now_ns();
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                tls.open_spans[d_idx] = OpenSpan { callsite: id, raw_state, depth, prev_top, start_ns, args };
                if tls.adopted_ctx.is_some() && tls.adopted_root_depth.is_none() {
                    tls.adopted_root_depth = Some(depth);
                }
            }
        });
        let slot_plus_one = NonZeroU32::new((d_idx as u32) + 1).unwrap_or(NonZeroU32::MIN);
        Some(SpanGuard(slot_plus_one))
    }

    #[inline(never)]
    fn exit_span(slot_plus_one: NonZeroU32) {
        let d_idx = ((slot_plus_one.get() - 1) as usize).min(MAX_SPAN_DEPTH - 1);
        let end_ns = now_ns();
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                let open = tls.open_spans[d_idx];
                let final_end_ns = if (open.raw_state & FLAG_SPAN_SPIN_2US) != 0 {
                    spin_ns(2_000);
                    now_ns()
                } else {
                    end_ns
                };
                FAST_DEPTH.set(open.depth);
                FAST_TOP_CALLSITE.set(open.prev_top);
                let duration_ns = final_end_ns.saturating_sub(open.start_ns);
                let tid = tls.tid;
                if tls.adopted_root_depth == Some(open.depth) {
                    tls.adopted_root_depth = None;
                    if let Some(ctx) = tls.adopted_ctx {
                        tls.adopted_edges.push(CrossThreadEdge {
                            flow_id: ctx.flow_id,
                            parent_callsite: ctx.parent_callsite,
                            parent_thread: ctx.parent_thread,
                            child_callsite: open.callsite,
                            child_thread: tid,
                            duration_ns,
                        });
                    }
                }
                if tls.spans.len() == THREAD_BUFFER_CAP {
                    tls.drain_into_registry();
                }
                tls.spans.push(SpanRecord {
                    callsite: open.callsite,
                    thread: tid,
                    depth: open.depth,
                    start_ns: open.start_ns,
                    duration_ns,
                    args: open.args,
                });
            }
        });
    }

    impl Drop for SpanGuard {
        #[inline(always)]
        fn drop(&mut self) {
            exit_span(self.0);
        }
    }

    #[cold]
    fn arm_tls_for_thread_exit() {
        let _ = TLS.try_with(|cell| {
            let _ = cell.try_borrow();
        });
        FAST_TLS_ARMED.set(true);
    }

    /// Records a thread-local counter addition for [`crate::count!`].
    #[inline(never)]
    pub fn record_count(
        raw_state: u8,
        callsite_slot: &AtomicU32,
        name: &'static str,
        class: CounterClass,
        delta: u64,
    ) {
        if (raw_state & FLAG_SITE_DELAY_200NS) != 0 {
            spin_ns(200);
        }
        if (raw_state & 0x03) == 0 {
            return;
        }
        let mut id = callsite_slot.load(Ordering::Relaxed);
        if id == u32::MAX {
            id = register_counter_slow(callsite_slot, name, class);
        }
        if !FAST_TLS_ARMED.get() {
            arm_tls_for_thread_exit();
        }
        FAST_SITES.set(FAST_SITES.get().saturating_add(1));
        FAST_COUNTER_ADDS.set(FAST_COUNTER_ADDS.get().saturating_add(1));
        let idx = id as usize;
        if idx < FAST_COUNTER_SLOTS {
            FAST_COUNTERS.with(|arr| {
                let prev = arr[idx].get();
                arr[idx].set(FastCounterCell {
                    value: prev.value.saturating_add(delta),
                    adds: prev.adds.saturating_add(1),
                });
            });
            return;
        }
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                if tls.counter_values.len() <= idx {
                    tls.counter_values.resize(idx + 1, 0);
                    tls.counter_adds_by_id.resize(idx + 1, 0);
                }
                tls.counter_values[idx] = tls.counter_values[idx].saturating_add(delta);
                tls.counter_adds_by_id[idx] = tls.counter_adds_by_id[idx].saturating_add(1);
            }
        });
    }

    /// Records a thread-local gauge sample for [`crate::gauge!`].
    #[inline(never)]
    pub fn record_gauge(raw_state: u8, callsite_slot: &AtomicU32, name: &'static str, value: f64) {
        if (raw_state & FLAG_SITE_DELAY_200NS) != 0 {
            spin_ns(200);
        }
        if (raw_state & 0x03) == 0 {
            return;
        }
        let mut id = callsite_slot.load(Ordering::Relaxed);
        if id == u32::MAX {
            id = register_gauge_slow(callsite_slot, name);
        }
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                tls.sites_executed = tls.sites_executed.saturating_add(1);
                if tls.gauges.len() >= THREAD_BUFFER_CAP {
                    tls.drain_into_registry();
                }
                tls.gauges.push(GaugeSample { id, value });
            }
        });
    }

    /// Records a run-level `(key, value)` tag for [`crate::tag!`].
    pub fn record_tag(raw_state: u8, key: &str, value: &str) {
        if (raw_state & FLAG_SITE_DELAY_200NS) != 0 {
            spin_ns(200);
        }
        if (raw_state & 0x03) == 0 {
            return;
        }
        let mut reg = lock_registry();
        if reg.tags.len() < 256 || reg.tags.contains_key(key) {
            reg.tags.insert(key.to_owned(), value.to_owned());
        }
    }

    pub fn state() -> State {
        State::from_raw(PROF_STATE.load(Ordering::Relaxed))
    }

    pub fn set_state(new_state: State) {
        let flags = PROF_STATE.load(Ordering::Relaxed) & (FLAG_SPAN_SPIN_2US | FLAG_SITE_DELAY_200NS);
        PROF_STATE.store(flags | (new_state as u8), Ordering::Relaxed);
    }

    pub fn set_planted_fault(fault: PlantedFault) {
        let logical = PROF_STATE.load(Ordering::Relaxed) & 0x03;
        let flags = match fault {
            PlantedFault::None => 0,
            PlantedFault::SiteDelay200Ns => FLAG_SITE_DELAY_200NS,
            PlantedFault::SpanSpin2Us => FLAG_SPAN_SPIN_2US,
        };
        PROF_STATE.store(flags | logical, Ordering::Relaxed);
    }

    pub fn flush_current_thread() {
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                tls.drain_into_registry();
            }
        });
    }

    pub fn register_thread(name: &str) {
        let tid = TLS.with(|cell| cell.borrow().tid);
        let mut reg = lock_registry();
        if let Some(slot) = reg.threads.get_mut(tid as usize) {
            name.clone_into(slot);
        }
    }

    pub fn begin_frame() {
        flush_current_thread();
        let t = now_ns();
        let mut reg = lock_registry();
        reg.frame_ring.begin_frame(t);
    }

    pub fn end_frame() -> u64 {
        flush_current_thread();
        let t = now_ns();
        let mut reg = lock_registry();
        let dur = reg.frame_ring.end_frame(t);
        reg.frame_histogram.record(dur);
        dur
    }

    pub fn reset() {
        FAST_DEPTH.set(0);
        FAST_TOP_CALLSITE.set(0);
        FAST_SITES.set(0);
        FAST_COUNTER_ADDS.set(0);
        FAST_COUNTERS.with(|arr| {
            for cell in arr {
                cell.set(FastCounterCell { value: 0, adds: 0 });
            }
        });
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                tls.spans.clear();
                tls.counter_values.fill(0);
                tls.counter_adds_by_id.fill(0);
                tls.gauges.clear();
                tls.adopted_edges.clear();
                tls.sites_executed = 0;
                tls.counter_adds = 0;
                tls.children_ns = [0; MAX_SPAN_DEPTH + 1];
            }
        });
        let mut reg = lock_registry();
        reg.reset_data();
    }

    pub fn context() -> Context {
        if state() < State::Spans {
            return Context::default();
        }
        let depth = FAST_DEPTH.get();
        if depth == 0 {
            return Context::default();
        }
        let top_callsite = FAST_TOP_CALLSITE.get();
        let mut tid = 0u16;
        let _ = TLS.try_with(|cell| {
            if let Ok(tls) = cell.try_borrow() {
                tid = tls.tid;
            }
        });
        Context {
            flow_id: NEXT_FLOW_ID.fetch_add(1, Ordering::Relaxed),
            parent_callsite: top_callsite,
            parent_thread: tid,
            active: true,
        }
    }

    pub struct AdoptGuard {
        prev_ctx: Option<Context>,
        prev_root: Option<u16>,
        installed: bool,
        flush_on_drop: bool,
    }

    impl Drop for AdoptGuard {
        fn drop(&mut self) {
            if !self.installed {
                return;
            }
            let flush = self.flush_on_drop;
            let prev_ctx = self.prev_ctx;
            let prev_root = self.prev_root;
            let _ = TLS.try_with(|cell| {
                if let Ok(mut tls) = cell.try_borrow_mut() {
                    tls.adopted_ctx = prev_ctx;
                    tls.adopted_root_depth = prev_root;
                    if flush {
                        tls.drain_into_registry();
                    }
                }
            });
        }
    }

    pub fn adopt(ctx: Context) -> AdoptGuard {
        if !ctx.active && state() == State::Off {
            return AdoptGuard { prev_ctx: None, prev_root: None, installed: false, flush_on_drop: false };
        }
        let mut guard = AdoptGuard {
            prev_ctx: None,
            prev_root: None,
            installed: false,
            flush_on_drop: state() != State::Off,
        };
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                guard.prev_ctx = tls.adopted_ctx;
                guard.prev_root = tls.adopted_root_depth;
                guard.installed = true;
                tls.adopted_ctx = ctx.active.then_some(ctx);
                tls.adopted_root_depth = None;
            }
        });
        guard
    }

    pub fn snapshot() -> crate::Snapshot {
        flush_current_thread();
        let reg = lock_registry();
        let spans = reg
            .callsites
            .iter()
            .enumerate()
            .filter(|(_, c)| c.count > 0)
            .map(|(id, c)| SpanStats {
                id: id as u32,
                meta: c.meta,
                count: c.count,
                total_ns: c.total_ns,
                self_ns: c.self_ns,
                adopted_work_ns: c.adopted_work_ns,
                min_ns: c.histogram.min(),
                p50_ns: c.histogram.percentile(0.50),
                p90_ns: c.histogram.percentile(0.90),
                p99_ns: c.histogram.percentile(0.99),
                max_ns: c.histogram.max(),
            })
            .collect();
        let counters = reg
            .counters
            .iter()
            .filter(|c| c.adds > 0)
            .map(|c| CounterSnapshot { name: c.name, class: c.class, value: c.value, adds: c.adds })
            .collect();
        let gauges = reg
            .gauges
            .iter()
            .filter(|g| g.count > 0)
            .map(|g| GaugeSnapshot {
                name: g.name,
                count: g.count,
                last: g.last,
                min: g.min,
                p50: g.histogram.percentile(0.50) as f64,
                p99: g.histogram.percentile(0.99) as f64,
                max: g.max,
            })
            .collect();
        let frames = reg
            .frame_ring
            .frames()
            .into_iter()
            .map(|f| FrameSummary {
                index: f.index,
                start_ns: f.start_ns,
                duration_ns: f.duration_ns,
                spans: f.spans,
                dropped_spans: f.dropped_spans,
            })
            .collect();
        crate::Snapshot {
            tags: reg.tags.clone(),
            threads: reg.threads.clone(),
            spans,
            counters,
            gauges,
            frames,
            total_frames: reg.frame_ring.total_frames(),
            frame_p50_ns: reg.frame_histogram.percentile(0.50),
            frame_p90_ns: reg.frame_histogram.percentile(0.90),
            frame_p99_ns: reg.frame_histogram.percentile(0.99),
            frame_max_ns: reg.frame_histogram.max(),
            cross_thread: reg.cross_thread.clone(),
            sites_executed: reg.sites_executed,
            counter_adds: reg.counter_adds,
        }
    }
}

/// Hidden macro-support entry points when `prof` is compiled in.
#[cfg(feature = "prof")]
#[doc(hidden)]
pub mod __private {
    pub use super::imp::{PROF_STATE, SpanGuard, enter_span, record_count, record_gauge, record_tag};
}

// ============================================================================
// Public runtime control API (compiled to inline no-ops when `prof` is off)
// ============================================================================

/// Current run-time profiling [`State`] (`State::Off` when compiled without `prof`).
#[inline(always)]
#[must_use]
pub fn state() -> State {
    #[cfg(feature = "prof")]
    {
        imp::state()
    }
    #[cfg(not(feature = "prof"))]
    {
        State::Off
    }
}

/// Sets the global run-time profiling [`State`] (no-op when compiled without `prof`).
#[inline(always)]
pub fn set_state(new_state: State) {
    #[cfg(feature = "prof")]
    {
        imp::set_state(new_state);
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = new_state;
    }
}

/// Runs `f` with the global run-time state set to `temp_state`, restoring the previous [`State`]
/// and flushing the calling thread on return (panic-safe).
#[inline(always)]
pub fn with_state<R>(temp_state: State, f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "prof")]
    {
        struct Restore(State);
        impl Drop for Restore {
            fn drop(&mut self) {
                imp::flush_current_thread();
                imp::set_state(self.0);
            }
        }
        let prev = imp::state();
        imp::set_state(temp_state);
        let _restore = Restore(prev);
        let out = f();
        imp::flush_current_thread();
        out
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = temp_state;
        f()
    }
}

/// Runs `f` with a [`PlantedFault`] armed on `PROF_STATE` for `PR-P2` control-arm tests, restoring
/// `PlantedFault::None` afterwards (panic-safe).
#[inline(always)]
pub fn with_planted_fault<R>(fault: PlantedFault, f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "prof")]
    {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                imp::set_planted_fault(PlantedFault::None);
            }
        }
        imp::set_planted_fault(fault);
        let _restore = Restore;
        f()
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = fault;
        f()
    }
}

/// Registers a human-readable name (`"main"`, `"cav-read-0"`, …) for the calling thread.
#[inline(always)]
pub fn register_thread(name: &str) {
    #[cfg(feature = "prof")]
    {
        imp::register_thread(name);
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = name;
    }
}

/// Flushes the calling thread's local span, counter, and gauge buffers into the global registry.
#[inline(always)]
pub fn flush_current_thread() {
    #[cfg(feature = "prof")]
    {
        imp::flush_current_thread();
    }
}

/// Marks the start of a new frame in the bounded 512-frame ring.
#[inline(always)]
pub fn begin_frame() {
    #[cfg(feature = "prof")]
    {
        imp::begin_frame();
    }
}

/// Ends the current frame, pushes it into the bounded 512-frame ring and frame histogram, and
/// returns its duration in nanoseconds (`0` when `prof` is off).
#[inline(always)]
pub fn end_frame() -> u64 {
    #[cfg(feature = "prof")]
    {
        imp::end_frame()
    }
    #[cfg(not(feature = "prof"))]
    {
        0
    }
}

/// Clears all recorded spans, histograms, counters, gauges, tags, and retained frames.
#[inline(always)]
pub fn reset() {
    #[cfg(feature = "prof")]
    {
        imp::reset();
    }
}

/// Captures the calling thread's currently open span so worker threads can adopt it via [`adopt`].
#[inline(always)]
#[must_use]
pub fn context() -> Context {
    #[cfg(feature = "prof")]
    {
        imp::context()
    }
    #[cfg(not(feature = "prof"))]
    {
        Context::default()
    }
}

/// RAII guard returned by [`adopt`]; flushes worker-thread counters and adopted edges on drop.
pub struct AdoptGuard {
    #[cfg(feature = "prof")]
    _inner: imp::AdoptGuard,
}

/// Installs `ctx` on a worker thread for the lifetime of the returned [`AdoptGuard`], linking the
/// worker's root span back to the caller's span and flushing worker-local buffers when the step
/// finishes.
#[inline(always)]
#[must_use]
pub fn adopt(ctx: Context) -> AdoptGuard {
    #[cfg(feature = "prof")]
    {
        AdoptGuard { _inner: imp::adopt(ctx) }
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = ctx;
        AdoptGuard {}
    }
}

/// Returns a point-in-time [`Snapshot`] of all flushed spans, counters, gauges, tags, and frames.
#[inline(always)]
#[must_use]
pub fn snapshot() -> Snapshot {
    #[cfg(feature = "prof")]
    {
        imp::snapshot()
    }
    #[cfg(not(feature = "prof"))]
    {
        Snapshot::default()
    }
}

// ============================================================================
// Macros: `span!`, `count!`, `gauge!`, `tag!`
// ============================================================================

/// Opens a lexical scope span until the end of the enclosing block (`docs/research/profiler.md` §2.1).
///
/// Forms:
/// - `cav_prof::span!("subsystem.op");` (defaults to [`Level::L1`])
/// - `cav_prof::span!("subsystem.op", arg0);` / `cav_prof::span!("subsystem.op", arg0, arg1);`
/// - `cav_prof::span!(L0, "frame");`
/// - `cav_prof::span!(L1, "read.tower", tower_idx);`
/// - `cav_prof::span!(L2, "read.leaf_block", block_len, tau_class);`
///
/// When Cargo feature `prof` is disabled, expands to a zero-instruction dead check that still
/// type-checks arguments without unused-variable warnings.
#[cfg(feature = "prof")]
#[macro_export]
macro_rules! span {
    (L0, $name:literal) => {
        $crate::__span_impl!($crate::Level::L0, $name, 0u32, 0u32);
    };
    (L0, $name:literal, $a0:expr $(,)?) => {
        $crate::__span_impl!($crate::Level::L0, $name, $a0, 0u32);
    };
    (L0, $name:literal, $a0:expr, $a1:expr $(,)?) => {
        $crate::__span_impl!($crate::Level::L0, $name, $a0, $a1);
    };
    (L1, $name:literal) => {
        $crate::__span_impl!($crate::Level::L1, $name, 0u32, 0u32);
    };
    (L1, $name:literal, $a0:expr $(,)?) => {
        $crate::__span_impl!($crate::Level::L1, $name, $a0, 0u32);
    };
    (L1, $name:literal, $a0:expr, $a1:expr $(,)?) => {
        $crate::__span_impl!($crate::Level::L1, $name, $a0, $a1);
    };
    (L2, $name:literal) => {
        $crate::__span_impl!($crate::Level::L2, $name, 0u32, 0u32);
    };
    (L2, $name:literal, $a0:expr $(,)?) => {
        $crate::__span_impl!($crate::Level::L2, $name, $a0, 0u32);
    };
    (L2, $name:literal, $a0:expr, $a1:expr $(,)?) => {
        $crate::__span_impl!($crate::Level::L2, $name, $a0, $a1);
    };
    ($name:literal) => {
        $crate::__span_impl!($crate::Level::L1, $name, 0u32, 0u32);
    };
    ($name:literal, $a0:expr $(,)?) => {
        $crate::__span_impl!($crate::Level::L1, $name, $a0, 0u32);
    };
    ($name:literal, $a0:expr, $a1:expr $(,)?) => {
        $crate::__span_impl!($crate::Level::L1, $name, $a0, $a1);
    };
}

/// Internal expansion helper for [`span!`] when `prof` is enabled.
#[cfg(feature = "prof")]
#[doc(hidden)]
#[macro_export]
macro_rules! __span_impl {
    ($level:expr, $name:literal, $a0:expr, $a1:expr) => {
        let _cav_prof_guard = {
            static CALLSITE: ::core::sync::atomic::AtomicU32 =
                ::core::sync::atomic::AtomicU32::new(::core::primitive::u32::MAX);
            const META: $crate::CallsiteMeta = $crate::CallsiteMeta {
                name: $name,
                module: ::core::module_path!(),
                file: ::core::file!(),
                line: ::core::line!(),
                level: $level,
            };
            const MIN_RAW: ::core::primitive::u8 = ($level).min_state_raw();
            let raw = $crate::__private::PROF_STATE.load(::core::sync::atomic::Ordering::Relaxed);
            if raw >= MIN_RAW {
                $crate::__private::enter_span(raw, MIN_RAW, &CALLSITE, &META, [$a0, $a1])
            } else {
                ::core::option::Option::None
            }
        };
    };
}

/// Zero-cost no-op expansion of `span!` when Cargo feature `prof` is disabled.
#[cfg(not(feature = "prof"))]
#[macro_export]
macro_rules! span {
    (L0, $name:literal $(, $a0:expr $(, $a1:expr)?)? $(,)?) => {
        let _cav_prof_guard = if false {
            let _: &'static str = $name;
            $(let _: u32 = $a0; $(let _: u32 = $a1;)?)?
        };
    };
    (L1, $name:literal $(, $a0:expr $(, $a1:expr)?)? $(,)?) => {
        let _cav_prof_guard = if false {
            let _: &'static str = $name;
            $(let _: u32 = $a0; $(let _: u32 = $a1;)?)?
        };
    };
    (L2, $name:literal $(, $a0:expr $(, $a1:expr)?)? $(,)?) => {
        let _cav_prof_guard = if false {
            let _: &'static str = $name;
            $(let _: u32 = $a0; $(let _: u32 = $a1;)?)?
        };
    };
    ($name:literal $(, $a0:expr $(, $a1:expr)?)? $(,)?) => {
        let _cav_prof_guard = if false {
            let _: &'static str = $name;
            $(let _: u32 = $a0; $(let _: u32 = $a1;)?)?
        };
    };
}

/// Adds `delta` (`u64`) to a thread-local counter (`docs/research/profiler.md` §5).
///
/// Forms:
/// - `cav_prof::count!("read.leaves_read", n);` (class inferred: `state.*` → `State`, else `Work`)
/// - `cav_prof::count!(work, "read.leaves_read", n);`
/// - `cav_prof::count!(state, "stream.cache_hits", 1);`
#[cfg(feature = "prof")]
#[macro_export]
macro_rules! count {
    (work, $name:literal, $delta:expr $(,)?) => {{
        static CALLSITE: ::core::sync::atomic::AtomicU32 =
            ::core::sync::atomic::AtomicU32::new(::core::primitive::u32::MAX);
        let raw = $crate::__private::PROF_STATE.load(::core::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            $crate::__private::record_count(raw, &CALLSITE, $name, $crate::CounterClass::Work, $delta);
        }
    }};
    (state, $name:literal, $delta:expr $(,)?) => {{
        static CALLSITE: ::core::sync::atomic::AtomicU32 =
            ::core::sync::atomic::AtomicU32::new(::core::primitive::u32::MAX);
        let raw = $crate::__private::PROF_STATE.load(::core::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            $crate::__private::record_count(raw, &CALLSITE, $name, $crate::CounterClass::State, $delta);
        }
    }};
    ($name:literal, $delta:expr $(,)?) => {{
        static CALLSITE: ::core::sync::atomic::AtomicU32 =
            ::core::sync::atomic::AtomicU32::new(::core::primitive::u32::MAX);
        const CLASS: $crate::CounterClass = $crate::CounterClass::from_name($name);
        let raw = $crate::__private::PROF_STATE.load(::core::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            $crate::__private::record_count(raw, &CALLSITE, $name, CLASS, $delta);
        }
    }};
}

/// Zero-cost no-op expansion of `count!` when Cargo feature `prof` is disabled.
#[cfg(not(feature = "prof"))]
#[macro_export]
macro_rules! count {
    (work, $name:literal, $delta:expr $(,)?) => {{
        if false {
            let _: &'static str = $name;
            let _: u64 = $delta;
        }
    }};
    (state, $name:literal, $delta:expr $(,)?) => {{
        if false {
            let _: &'static str = $name;
            let _: u64 = $delta;
        }
    }};
    ($name:literal, $delta:expr $(,)?) => {{
        if false {
            let _: &'static str = $name;
            let _: u64 = $delta;
        }
    }};
}

/// Samples a scalar `f64` gauge value (`docs/research/profiler.md` §5).
#[cfg(feature = "prof")]
#[macro_export]
macro_rules! gauge {
    ($name:literal, $value:expr $(,)?) => {{
        static CALLSITE: ::core::sync::atomic::AtomicU32 =
            ::core::sync::atomic::AtomicU32::new(::core::primitive::u32::MAX);
        let raw = $crate::__private::PROF_STATE.load(::core::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            $crate::__private::record_gauge(raw, &CALLSITE, $name, $value);
        }
    }};
}

/// Zero-cost no-op expansion of `gauge!` when Cargo feature `prof` is disabled.
#[cfg(not(feature = "prof"))]
#[macro_export]
macro_rules! gauge {
    ($name:literal, $value:expr $(,)?) => {{
        if false {
            let _: &'static str = $name;
            let _: f64 = $value;
        }
    }};
}

/// Records a run-level metadata `(key, value)` tag (`docs/research/profiler.md` §2.1).
#[cfg(feature = "prof")]
#[macro_export]
macro_rules! tag {
    ($key:expr, $value:expr $(,)?) => {{
        let raw = $crate::__private::PROF_STATE.load(::core::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            $crate::__private::record_tag(raw, $key.as_ref(), $value.as_ref());
        }
    }};
}

/// Zero-cost no-op expansion of `tag!` when Cargo feature `prof` is disabled.
#[cfg(not(feature = "prof"))]
#[macro_export]
macro_rules! tag {
    ($key:expr, $value:expr $(,)?) => {{
        if false {
            let _: &str = $key.as_ref();
            let _: &str = $value.as_ref();
        }
    }};
}

/// Parses the `.text` section virtual size from a Windows PE32+ / PE32 binary image (`None` if not
/// a valid PE image). Used by `PR-P2a` / `PR-P3` binary size checks without external tools.
#[must_use]
pub fn pe_text_section_bytes(image: &[u8]) -> Option<u64> {
    if image.len() < 0x40 || &image[0..2] != b"MZ" {
        return None;
    }
    let pe_off = u32::from_le_bytes(image.get(0x3c..0x40)?.try_into().ok()?) as usize;
    if image.get(pe_off..pe_off + 4)? != b"PE\0\0" {
        return None;
    }
    let coff = pe_off + 4;
    let num_sections = u16::from_le_bytes(image.get(coff + 2..coff + 4)?.try_into().ok()?) as usize;
    let opt_hdr_size = u16::from_le_bytes(image.get(coff + 16..coff + 18)?.try_into().ok()?) as usize;
    let mut sec = coff + 20 + opt_hdr_size;
    for _ in 0..num_sections {
        let header = image.get(sec..sec + 40)?;
        let name = &header[0..8];
        if name == b".text\0\0\0" {
            let virtual_size = u32::from_le_bytes(header[8..12].try_into().ok()?) as u64;
            let raw_size = u32::from_le_bytes(header[16..20].try_into().ok()?) as u64;
            return Some(if virtual_size > 0 { virtual_size } else { raw_size });
        }
        sec += 40;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Probe exercising every macro (`PR-P3`: compiles to an empty function when `prof` is off).
    #[inline(never)]
    pub fn probe_all_macros(arg0: u32, arg1: u32, delta: u64, sample: f64) {
        crate::span!(L0, "probe.l0");
        crate::span!(L1, "probe.l1", arg0);
        crate::span!(L2, "probe.l2", arg0, arg1);
        crate::span!("probe.default", arg0);
        crate::count!("probe.work", delta);
        crate::count!(work, "probe.explicit_work", delta);
        crate::count!(state, "state.probe", delta);
        crate::gauge!("probe.gauge", sample);
        crate::tag!("probe.tag", "ok");
    }

    #[test]
    fn pr_p3_probe_and_poison_contract_in_current_feature_mode() {
        assert_eq!(size_of::<SpanRecord>(), 32);
        probe_all_macros(3, 9, 12, 4.5);
        // When `State::Off`, `poison` never alters any bit even if `prof-poison` is enabled.
        with_state(State::Off, || {
            for x in [0.0_f64, -0.0, 1.0, -42.5, f64::INFINITY] {
                assert_eq!(poison(x).to_bits(), x.to_bits());
            }
        });
        #[cfg(not(feature = "prof-poison"))]
        with_state(State::Detail, || {
            assert_eq!(poison(1.0).to_bits(), 1.0_f64.to_bits());
        });
        #[cfg(all(feature = "prof", feature = "prof-poison"))]
        with_state(State::Spans, || {
            assert_eq!(poison(1.0).to_bits(), 1.0_f64.next_up().to_bits());
            with_poison_armed(false, || {
                assert_eq!(poison(1.0).to_bits(), 1.0_f64.to_bits());
            });
        });
        #[cfg(not(feature = "prof"))]
        {
            assert_eq!(state(), State::Off);
            assert_eq!(end_frame(), 0);
            let snap = snapshot();
            assert!(snap.spans.is_empty() && snap.counters.is_empty() && snap.gauges.is_empty());
        }
    }

    #[test]
    fn pe_text_parser_reads_valid_pe_and_rejects_non_pe() {
        assert_eq!(pe_text_section_bytes(b"not a binary"), None);
        // Minimal synthetic PE image with `.text` virtual size = 0x12_3456.
        let mut fake = vec![0u8; 256];
        fake[0..2].copy_from_slice(b"MZ");
        fake[0x3c..0x40].copy_from_slice(&64u32.to_le_bytes());
        fake[64..68].copy_from_slice(b"PE\0\0");
        fake[68 + 2..68 + 4].copy_from_slice(&1u16.to_le_bytes()); // 1 section
        fake[68 + 16..68 + 18].copy_from_slice(&0u16.to_le_bytes()); // opt hdr = 0
        let sec = 68 + 20;
        fake[sec..sec + 8].copy_from_slice(b".text\0\0\0");
        fake[sec + 8..sec + 12].copy_from_slice(&0x0012_3456u32.to_le_bytes());
        assert_eq!(pe_text_section_bytes(&fake), Some(0x0012_3456));

        // On Windows, our own running test executable is a real PE32+ image with `.text > 0`.
        if cfg!(windows)
            && let Ok(exe) = std::env::current_exe()
            && let Ok(bytes) = std::fs::read(&exe)
        {
            let text_bytes = pe_text_section_bytes(&bytes).expect("test binary is PE32+");
            assert!(text_bytes > 4_096, ".text size = {text_bytes}");
        }
    }

    #[cfg(feature = "prof")]
    mod prof_enabled {
        use std::hint::black_box;
        use std::sync::{Mutex, PoisonError};
        use web_time::Instant;

        use crate::overhead::{
            ArithmeticBound, BASELINE_FLYTHROUGH_P50_NS, BOUND_COUNTERS_SHARE, BOUND_DETAIL_SHARE,
            BOUND_OFF_SHARE, BOUND_SPANS_SHARE, BUDGET_L1_SPANS_PER_FRAME, MAX_SITES_PER_FRAME,
            evaluate_paired_runs,
        };
        use crate::*;

        static TEST_MUTEX: Mutex<()> = Mutex::new(());

        fn spin_us(us: u64) {
            let start = Instant::now();
            let want = us * 1_000;
            while (start.elapsed().as_nanos() as u64) < want {
                std::hint::spin_loop();
            }
        }

        #[test]
        fn spans_counters_gauges_tags_and_self_time_across_drains() {
            let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
            reset();

            // 1. State::Off records nothing.
            with_state(State::Off, || {
                super::probe_all_macros(1, 2, 10, 5.0);
            });
            let off_snap = snapshot();
            assert_eq!(off_snap.sites_executed, 0);
            assert!(off_snap.spans.is_empty() && off_snap.counters.is_empty());

            // 2. State::Counters records counters, gauges, tags, and skips spans.
            reset();
            with_state(State::Counters, || {
                crate::span!(L0, "skipped.l0");
                crate::span!(L1, "skipped.l1");
                crate::count!("work.items", 7);
                crate::count!("work.items", 5);
                crate::count!("state.hits", 3);
                crate::gauge!("stream.queue", 14.0);
                crate::gauge!("stream.queue", 28.0);
                crate::tag!("scene", "town");
            });
            let cnt_snap = snapshot();
            assert!(cnt_snap.spans.is_empty(), "Counters mode must record no spans");
            assert_eq!(cnt_snap.tags.get("scene").map(String::as_str), Some("town"));
            let w = cnt_snap.counters.iter().find(|c| c.name == "work.items").unwrap();
            assert_eq!((w.class, w.value, w.adds), (CounterClass::Work, 12, 2));
            let st = cnt_snap.counters.iter().find(|c| c.name == "state.hits").unwrap();
            assert_eq!((st.class, st.value, st.adds), (CounterClass::State, 3, 1));
            let g = cnt_snap.gauges.iter().find(|g| g.name == "stream.queue").unwrap();
            assert_eq!((g.count, g.min, g.max, g.last), (2, 14.0, 28.0, 28.0));

            // 3. Lexical scope check: `span!` stays open until the end of the enclosing block.
            reset();
            with_state(State::Spans, || {
                begin_frame();
                {
                    crate::span!(L1, "scoped.held");
                    spin_us(60);
                }
                {
                    {
                        crate::span!(L1, "scoped.early_control");
                    }
                    spin_us(60);
                }
                crate::span!(L2, "skipped.in_spans_mode");
                end_frame();
            });
            let sp_snap = snapshot();
            assert!(
                !sp_snap.spans.iter().any(|s| s.meta.name == "skipped.in_spans_mode"),
                "L2 span must not record in State::Spans"
            );
            let held = sp_snap.spans.iter().find(|s| s.meta.name == "scoped.held").unwrap();
            let early = sp_snap.spans.iter().find(|s| s.meta.name == "scoped.early_control").unwrap();
            assert!(held.total_ns >= 45_000, "held span lasted {} ns", held.total_ns);
            assert!(
                early.total_ns < held.total_ns / 2,
                "control: inner-block span {} ns vs held {} ns",
                early.total_ns,
                held.total_ns
            );
            assert_eq!(sp_snap.total_frames, 1);

            // 4. State::Detail: > THREAD_BUFFER_CAP nested L2 spans force mid-parent drain while
            // preserving exact self_ns <= total_ns.
            reset();
            with_state(State::Detail, || {
                crate::span!(L1, "drain.parent");
                for i in 0..(THREAD_BUFFER_CAP + 400) {
                    crate::span!(L2, "drain.child", i as u32);
                    black_box(i);
                }
            });
            let det_snap = snapshot();
            let parent = det_snap.spans.iter().find(|s| s.meta.name == "drain.parent").unwrap();
            let child = det_snap.spans.iter().find(|s| s.meta.name == "drain.child").unwrap();
            assert_eq!(parent.count, 1);
            assert_eq!(child.count, (THREAD_BUFFER_CAP + 400) as u64);
            assert!(parent.total_ns >= child.total_ns);
            assert_eq!(parent.self_ns, parent.total_ns - child.total_ns);
        }

        #[test]
        fn cross_thread_context_adopt_and_thread_exit_flush() {
            let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
            reset();
            with_state(State::Spans, || {
                register_thread("main-test");
                crate::span!(L1, "step.parent");
                let ctx = context();
                std::thread::scope(|s| {
                    for w in 0..2u32 {
                        s.spawn(move || {
                            register_thread(&format!("adopted-{w}"));
                            let _a = adopt(ctx);
                            crate::span!(L1, "step.adopted_worker", w);
                            crate::count!("work.blocks", 10);
                            spin_us(20);
                        });
                    }
                    // Control: 2 OS threads without `adopt` still flush buffers on OS thread
                    // exit (`join()` waits on the OS thread handle after TLS destructors run),
                    // without creating `cross_thread` edges.
                    let mut handles = Vec::new();
                    for w in 0..2u32 {
                        handles.push(std::thread::spawn(move || {
                            register_thread(&format!("unadopted-{w}"));
                            crate::span!(L1, "step.unadopted_worker", w);
                            crate::count!("work.blocks", 10);
                        }));
                    }
                    for h in handles {
                        h.join().unwrap();
                    }
                });
            });
            let snap = snapshot();
            let blocks = snap.counters.iter().find(|c| c.name == "work.blocks").unwrap();
            assert_eq!(blocks.value, 40, "both adopted and thread-exit flushes kept every count");
            assert_eq!(snap.cross_thread.len(), 2, "only adopted workers create cross-thread edges");
            let parent = snap.spans.iter().find(|s| s.meta.name == "step.parent").unwrap();
            assert!(parent.adopted_work_ns >= 30_000, "adopted_work_ns={}", parent.adopted_work_ns);
            assert!(snap.threads.iter().any(|t| t == "adopted-0"));
        }

        fn work_body(i: u64) -> u64 {
            black_box(i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7)
        }

        /// Alternated paired microbenchmark returning `(median_bare_ns, median_measured_ns, median_diff_ns)`
        /// so thermal or boost-clock drift across trials falls equally on `bare` and `measured`.
        fn paired_marginal_ns(
            iters: u64,
            trials: usize,
            mut bare_fn: impl FnMut(u64),
            mut measured_fn: impl FnMut(u64),
        ) -> (f64, f64, f64) {
            let mut bare_all = Vec::with_capacity(trials);
            let mut meas_all = Vec::with_capacity(trials);
            let mut diffs = Vec::with_capacity(trials);
            for t in 0..trials {
                let (b, m) = if t % 2 == 0 {
                    let tb = Instant::now();
                    bare_fn(iters);
                    let b = (tb.elapsed().as_nanos() as f64) / (iters as f64);
                    let tm = Instant::now();
                    measured_fn(iters);
                    let m = (tm.elapsed().as_nanos() as f64) / (iters as f64);
                    (b, m)
                } else {
                    let tm = Instant::now();
                    measured_fn(iters);
                    let m = (tm.elapsed().as_nanos() as f64) / (iters as f64);
                    let tb = Instant::now();
                    bare_fn(iters);
                    let b = (tb.elapsed().as_nanos() as f64) / (iters as f64);
                    (b, m)
                };
                bare_all.push(b);
                meas_all.push(m);
                diffs.push(m - b);
            }
            bare_all.sort_by(f64::total_cmp);
            meas_all.sort_by(f64::total_cmp);
            diffs.sort_by(f64::total_cmp);
            (bare_all[trials / 2], meas_all[trials / 2], diffs[trials / 2])
        }

        /// Simulated instrumented frame with exact counted sites (`prof.sites` = 5,000):
        /// 1 L0 root + 299 L1 spans (= 300 L0/L1 spans) + 3,200 counters/gauges + 1,500 L2 spans
        /// (= 1,800 total spans in `--detail`, 5,000 total sites).
        fn run_instrumented_frame_sites() {
            crate::span!(L0, "sim.frame");
            for i in 0..299u32 {
                crate::span!(L1, "sim.l1", i);
                black_box(i);
            }
            for i in 0..3_000u64 {
                crate::count!("sim.work", i + 1);
            }
            for i in 0..200u32 {
                crate::gauge!("sim.gauge", f64::from(i));
            }
            for i in 0..1_500u32 {
                crate::span!(L2, "sim.l2", i);
                black_box(i);
            }
        }

        #[test]
        fn pr_p2_overhead_bounds_and_planted_controls() {
            let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

            // 1. Count exact sites per frame in one `State::Detail` run (`prof.sites` = 5,000).
            reset();
            with_state(State::Detail, run_instrumented_frame_sites);
            let snap = snapshot();
            assert_eq!(snap.sites_executed, MAX_SITES_PER_FRAME, "counted sites = 5,000");
            assert_eq!(snap.counter_adds, 3_000);
            let l0_l1_spans: u64 =
                snap.spans.iter().filter(|s| s.meta.level <= Level::L1).map(|s| s.count).sum();
            let all_spans: u64 = snap.spans.iter().map(|s| s.count).sum();
            assert_eq!(l0_l1_spans, BUDGET_L1_SPANS_PER_FRAME);
            assert_eq!(all_spans, 1_800);

            // 2. Interleaved paired microbenchmarks on this PC (median of 5 paired diffs over 80,000 iters).
            reset();
            let n_fast = 80_000u64;
            let bare_loop = |n: u64| {
                let mut acc = 0u64;
                for i in 0..n {
                    acc ^= work_body(i);
                }
                black_box(acc);
            };
            let (bare_ns, off_ns, off_diff) = with_state(State::Off, || {
                paired_marginal_ns(n_fast, 5, bare_loop, |n| {
                    let mut acc = 0u64;
                    for i in 0..n {
                        crate::span!(L1, "bench.span");
                        acc ^= work_body(i);
                    }
                    black_box(acc);
                })
            });
            let (_, cnt_ns, cnt_diff) = with_state(State::Counters, || {
                paired_marginal_ns(n_fast, 5, bare_loop, |n| {
                    let mut acc = 0u64;
                    for i in 0..n {
                        crate::count!("bench.cnt", 1);
                        acc ^= work_body(i);
                    }
                    black_box(acc);
                })
            });
            let (_, span_ns, span_diff) = with_state(State::Spans, || {
                paired_marginal_ns(n_fast, 5, bare_loop, |n| {
                    let mut acc = 0u64;
                    for i in 0..n {
                        crate::span!(L1, "bench.span");
                        acc ^= work_body(i);
                    }
                    black_box(acc);
                })
            });

            let p2a = ArithmeticBound::evaluate(
                off_diff,
                snap.sites_executed,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_OFF_SHARE,
            );
            let p2b = ArithmeticBound::evaluate(
                cnt_diff,
                snap.counter_adds,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_COUNTERS_SHARE,
            );
            let p2c = ArithmeticBound::evaluate(
                span_diff,
                l0_l1_spans,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_SPANS_SHARE,
            );
            let p2d = ArithmeticBound::evaluate(
                span_diff,
                all_spans,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_DETAIL_SHARE,
            );

            assert!(p2a.pass, "PR-P2a failed: bare={bare_ns:.2} off={off_ns:.2} {p2a:?}");
            assert!(p2b.pass, "PR-P2b failed: bare={bare_ns:.2} cnt={cnt_ns:.2} {p2b:?}");
            assert!(p2c.pass, "PR-P2c failed: bare={bare_ns:.2} span={span_ns:.2} {p2c:?}");
            assert!(p2d.pass, "PR-P2d failed: bare={bare_ns:.2} span={span_ns:.2} {p2d:?}");

            // 3. Control PR-P2a: planted 200 ns delay per site while State::Off MUST fail PR-P2a.
            let (_, _, planted_off_diff) = with_state(State::Off, || {
                with_planted_fault(PlantedFault::SiteDelay200Ns, || {
                    paired_marginal_ns(1_500, 3, bare_loop, |n| {
                        let mut acc = 0u64;
                        for i in 0..n {
                            crate::span!(L1, "bench.span");
                            acc ^= work_body(i);
                        }
                        black_box(acc);
                    })
                })
            });
            let p2a_ctrl = ArithmeticBound::evaluate(
                planted_off_diff,
                snap.sites_executed,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_OFF_SHARE,
            );
            assert!(!p2a_ctrl.pass, "200 ns site delay control must fail PR-P2a: {p2a_ctrl:?}");

            // 4. Control PR-P2c: planted 2 us spin per span MUST fail PR-P2c.
            let (_, _, planted_span_diff) = with_state(State::Spans, || {
                with_planted_fault(PlantedFault::SpanSpin2Us, || {
                    paired_marginal_ns(400, 3, bare_loop, |n| {
                        let mut acc = 0u64;
                        for i in 0..n {
                            crate::span!(L1, "bench.span");
                            acc ^= work_body(i);
                        }
                        black_box(acc);
                    })
                })
            });
            let p2c_ctrl = ArithmeticBound::evaluate(
                planted_span_diff,
                l0_l1_spans,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_SPANS_SHARE,
            );
            assert!(!p2c_ctrl.pass, "2 us span spin control must fail PR-P2c: {p2c_ctrl:?}");

            // 5. PR-P2e: 12 alternated pairs (`Off` vs `Spans` around 300 spans on a 4.4 ms frame),
            // plus its planted 2 us per-span spin control (`ConfidentlyOver` -> fails PR-P2e).
            let sim_frame = || {
                crate::span!(L0, "p2e.frame");
                spin_us(4_400);
                for i in 0..299u32 {
                    crate::span!(L1, "p2e.l1", i);
                    black_box(i);
                }
            };
            let mut pairs = Vec::with_capacity(12);
            for p in 0..12usize {
                let run_off = || {
                    with_state(State::Off, || {
                        let t = Instant::now();
                        sim_frame();
                        t.elapsed().as_nanos() as f64
                    })
                };
                let run_on = || {
                    with_state(State::Spans, || {
                        let t = Instant::now();
                        sim_frame();
                        t.elapsed().as_nanos() as f64
                    })
                };
                let pair = if p % 2 == 0 {
                    let a = run_off();
                    let b = run_on();
                    (a, b)
                } else {
                    let b = run_on();
                    let a = run_off();
                    (a, b)
                };
                pairs.push(pair);
            }
            let v_p2e = evaluate_paired_runs(&pairs, BOUND_SPANS_SHARE);
            assert!(!v_p2e.fails_pr_p2e(), "PR-P2e failed unexpectedly: {v_p2e:?}");

            let mut ctrl_pairs = Vec::with_capacity(12);
            for p in 0..12usize {
                let run_off = || {
                    with_state(State::Off, || {
                        let t = Instant::now();
                        sim_frame();
                        t.elapsed().as_nanos() as f64
                    })
                };
                let run_planted = || {
                    with_state(State::Spans, || {
                        with_planted_fault(PlantedFault::SpanSpin2Us, || {
                            let t = Instant::now();
                            sim_frame();
                            t.elapsed().as_nanos() as f64
                        })
                    })
                };
                let pair = if p % 2 == 0 {
                    (run_off(), run_planted())
                } else {
                    let b = run_planted();
                    (run_off(), b)
                };
                ctrl_pairs.push(pair);
            }
            let v_p2e_ctrl = evaluate_paired_runs(&ctrl_pairs, BOUND_SPANS_SHARE);
            assert!(
                v_p2e_ctrl.fails_pr_p2e(),
                "PR-P2e control (2 us spin * 300 spans) must be ConfidentlyOver: {v_p2e_ctrl:?}"
            );
        }

        /// Full 2,000,000-iteration median-of-7 release measurement matching `spanbench.rs`
        /// (`docs/research/profiler.md` §2.5).
        #[test]
        #[ignore = "measurement: cargo test -p cav-prof --release measure_pr_p2_on_pc -- --ignored --nocapture"]
        fn measure_pr_p2_on_pc() {
            let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);
            const N: u64 = 2_000_000;
            reset();
            let bare_loop = |n: u64| {
                let mut a = 0u64;
                for i in 0..n {
                    a ^= work_body(i);
                }
                black_box(a);
            };
            let (bare, off, off_diff) = with_state(State::Off, || {
                paired_marginal_ns(N, 7, bare_loop, |n| {
                    let mut a = 0u64;
                    for i in 0..n {
                        crate::span!(L1, "m.span");
                        a ^= work_body(i);
                    }
                    black_box(a);
                })
            });
            let (_, count_on, count_diff) = with_state(State::Counters, || {
                paired_marginal_ns(N, 7, bare_loop, |n| {
                    let mut a = 0u64;
                    for i in 0..n {
                        crate::count!("m.count", 1);
                        a ^= work_body(i);
                    }
                    black_box(a);
                })
            });
            let (_, span_on, span_diff) = with_state(State::Spans, || {
                paired_marginal_ns(N, 7, bare_loop, |n| {
                    let mut a = 0u64;
                    for i in 0..n {
                        crate::span!(L1, "m.span");
                        a ^= work_body(i);
                    }
                    black_box(a);
                })
            });
            let (_, instant_pair, instant_diff) = paired_marginal_ns(N, 7, bare_loop, |n| {
                let mut a = 0u64;
                for i in 0..n {
                    a ^= work_body(i) ^ (Instant::now().elapsed().as_nanos() as u64);
                }
                black_box(a);
            });
            let (_, ctrl_site, ctrl_site_diff) = with_state(State::Off, || {
                with_planted_fault(PlantedFault::SiteDelay200Ns, || {
                    paired_marginal_ns(10_000, 7, bare_loop, |n| {
                        let mut a = 0u64;
                        for i in 0..n {
                            crate::span!(L1, "m.span");
                            a ^= work_body(i);
                        }
                        black_box(a);
                    })
                })
            });
            let (_, ctrl_span, ctrl_span_diff) = with_state(State::Spans, || {
                with_planted_fault(PlantedFault::SpanSpin2Us, || {
                    paired_marginal_ns(5_000, 7, bare_loop, |n| {
                        let mut a = 0u64;
                        for i in 0..n {
                            crate::span!(L1, "m.span");
                            a ^= work_body(i);
                        }
                        black_box(a);
                    })
                })
            });

            reset();
            with_state(State::Detail, run_instrumented_frame_sites);
            let snap = snapshot();
            let p2a = ArithmeticBound::evaluate(
                off_diff,
                snap.sites_executed,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_OFF_SHARE,
            );
            let p2b = ArithmeticBound::evaluate(
                count_diff,
                snap.counter_adds,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_COUNTERS_SHARE,
            );
            let p2c = ArithmeticBound::evaluate(
                span_diff,
                BUDGET_L1_SPANS_PER_FRAME,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_SPANS_SHARE,
            );
            let p2d =
                ArithmeticBound::evaluate(span_diff, 1_800, BASELINE_FLYTHROUGH_P50_NS, BOUND_DETAIL_SHARE);
            let p2a_ctrl = ArithmeticBound::evaluate(
                ctrl_site_diff,
                snap.sites_executed,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_OFF_SHARE,
            );
            let p2c_ctrl = ArithmeticBound::evaluate(
                ctrl_span_diff,
                BUDGET_L1_SPANS_PER_FRAME,
                BASELINE_FLYTHROUGH_P50_NS,
                BOUND_SPANS_SHARE,
            );

            println!("=== PC SPANBENCH (2,000,000 iters, 7 interleaved pairs, release) ===");
            println!("bare body:                       {bare:8.2} ns/iter");
            println!(
                "cav-prof compiled, runtime OFF:  {off:8.2} ns/iter (paired marginal {off_diff:+.2} ns)"
            );
            println!(
                "cav-prof count! ON:              {count_on:8.2} ns/iter (paired marginal {count_diff:+.2} ns)"
            );
            println!(
                "cav-prof span! ON (32B+drain):   {span_on:8.2} ns/iter (paired marginal {span_diff:+.2} ns)"
            );
            println!(
                "Instant::now()+elapsed() pair:   {instant_pair:8.2} ns/iter (paired marginal {instant_diff:+.2} ns)"
            );
            println!(
                "control 200ns site delay (OFF):  {ctrl_site:8.2} ns/iter (paired marginal {ctrl_site_diff:+.2} ns)"
            );
            println!(
                "control 2us span spin (ON):      {ctrl_span:8.2} ns/iter (paired marginal {ctrl_span_diff:+.2} ns)"
            );
            println!("--- Arithmetic bounds against 4.40 ms flythrough p50 ---");
            println!(
                "PR-P2a (5000 sites off):   share={:7.4}% (bound <= 0.10%) pass={}",
                p2a.share * 100.0,
                p2a.pass
            );
            println!(
                "PR-P2b (3000 counts):      share={:7.4}% (bound <= 0.50%) pass={}",
                p2b.share * 100.0,
                p2b.pass
            );
            println!(
                "PR-P2c (300 L1 spans):     share={:7.4}% (bound <= 1.00%) pass={}",
                p2c.share * 100.0,
                p2c.pass
            );
            println!(
                "PR-P2d (1800 L0-L2 spans): share={:7.4}% (bound <= 5.00%) pass={}",
                p2d.share * 100.0,
                p2d.pass
            );
            println!(
                "PR-P2a ctrl (200ns/site):  share={:7.4}% pass={}",
                p2a_ctrl.share * 100.0,
                p2a_ctrl.pass
            );
            println!(
                "PR-P2c ctrl (2us/span):    share={:7.4}% pass={}",
                p2c_ctrl.share * 100.0,
                p2c_ctrl.pass
            );

            let sim_frame = || {
                crate::span!(L0, "m2e.frame");
                spin_us(4_400);
                for i in 0..299u32 {
                    crate::span!(L1, "m2e.l1", i);
                    black_box(i);
                }
            };
            let mut pairs = Vec::with_capacity(12);
            for p in 0..12usize {
                let off_run = || {
                    with_state(State::Off, || {
                        let t = Instant::now();
                        sim_frame();
                        t.elapsed().as_nanos() as f64
                    })
                };
                let on_run = || {
                    with_state(State::Spans, || {
                        let t = Instant::now();
                        sim_frame();
                        t.elapsed().as_nanos() as f64
                    })
                };
                if p % 2 == 0 {
                    pairs.push((off_run(), on_run()));
                } else {
                    let b = on_run();
                    pairs.push((off_run(), b));
                }
            }
            let v_p2e = evaluate_paired_runs(&pairs, BOUND_SPANS_SHARE);
            println!("PR-P2e (12 pairs, 4.4ms + 300 spans): {v_p2e:?} fails={}", v_p2e.fails_pr_p2e());
        }
    }
}
