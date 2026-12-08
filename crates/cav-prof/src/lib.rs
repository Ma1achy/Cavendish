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
//! Only `cav-prof-alloc` (optional, behind `prof-alloc`, off by default and off in shipped
//! release builds) from the workspace, and `web-time` from outside (optional, enabled solely by
//! the `prof` feature), and `tracy-client` (optional, enabled solely by the `tracy` feature: the
//! live back-end of [`live`], absent from the crate graph without it). `#![forbid(unsafe_code)]`
//! is enforced across the crate. Without the
//! test-only `prof-poison` feature, nothing in this crate has any path to alter an engine value.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "prof")]
pub mod check;
#[cfg(feature = "prof")]
pub mod histogram;
pub mod live;
pub mod memory;
#[cfg(feature = "prof")]
pub mod overhead;
#[cfg(feature = "prof")]
pub mod ring;
pub mod scripts;

/// The live back-end's own crate, for the facade's macros to name (`$crate::__tracy`); not for use.
#[cfg(feature = "tracy")]
#[doc(hidden)]
pub use tracy_client as __tracy;

use std::collections::BTreeMap;

/// Capacity (in 32-byte [`SpanRecord`]s) of each thread's local event buffer (`128 KiB`).
pub const THREAD_BUFFER_CAP: usize = 4096;

/// Maximum tracked same-thread nesting depth for self-time accounting.
pub const MAX_SPAN_DEPTH: usize = 64;

/// Maximum recent finite `f64` samples retained per gauge (`32 KiB` per gauge at capacity).
pub const GAUGE_SAMPLE_CAP: usize = 4096;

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

/// Per-span heap allocation deltas recorded on a span's thread while it was open
/// (`docs/research/profiler.md` §§4.1, 6.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpanAlloc {
    /// Bytes allocated on this thread while the span was open.
    pub alloc_bytes: u64,
    /// Number of allocations made on this thread while the span was open.
    pub alloc_count: u64,
}

/// Process-wide counting-allocator statistics attached to a [`Snapshot`] when `prof-alloc` or
/// [`install_alloc_hooks`] is active (`docs/research/profiler.md` §§4.1, 6.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocatorSnapshot {
    /// Bytes currently live across all threads.
    pub live_bytes: u64,
    /// Peak live bytes observed (exact for blocks `>= 4 KiB` and sampled at span ends for small blocks).
    pub peak_bytes: u64,
    /// Total allocation calls across all threads.
    pub alloc_count: u64,
    /// Cumulative allocated bytes across all threads.
    pub total_allocated_bytes: u64,
    /// Total deallocation calls across all threads.
    pub free_count: u64,
    /// Cumulative freed bytes across all threads.
    pub total_freed_bytes: u64,
}

/// Safe function-pointer hooks connecting a global counting allocator (`cav-prof-alloc::Counting`)
/// to `cav-prof` spans in binaries or tests compiled without the `prof-alloc` feature.
#[derive(Clone, Copy, Debug)]
pub struct AllocHooks {
    /// Reads `(alloc_bytes, alloc_count)` on the calling thread at span entry.
    pub thread_enter: fn() -> (u64, u64),
    /// Reads `(alloc_bytes, alloc_count)` on the calling thread and samples small-block peak at span exit.
    pub thread_exit: fn() -> (u64, u64),
    /// Reads process-wide [`AllocatorSnapshot`] during [`snapshot()`].
    pub snapshot: fn() -> AllocatorSnapshot,
}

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
    /// Cumulative bytes allocated on a span's thread while this callsite was open (`0` without `prof-alloc`).
    pub alloc_bytes: u64,
    /// Cumulative allocations made on a span's thread while this callsite was open (`0` without `prof-alloc`).
    pub alloc_count: u64,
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
    /// Number of finite samples recorded since start or last `reset`.
    pub count: u64,
    /// Most recently flushed finite sample value.
    pub last: f64,
    /// Minimum finite sample value.
    pub min: f64,
    /// Exact median (`p50`) over the retained sample window (up to [`GAUGE_SAMPLE_CAP`] samples).
    pub p50: f64,
    /// Exact 99th-percentile (`p99`) over the retained sample window.
    pub p99: f64,
    /// Maximum finite sample value.
    pub max: f64,
    /// Chronological window of recent finite samples (oldest to newest, at most [`GAUGE_SAMPLE_CAP`]).
    pub series: Vec<f64>,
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
    /// Start timestamp (`ns` since epoch) of the parent span instance.
    pub parent_start_ns: u64,
    /// Child root span callsite identifier on the worker thread.
    pub child_callsite: u32,
    /// Worker thread identifier.
    pub child_thread: u16,
    /// Start timestamp (`ns` since epoch) of the adopted child root span.
    pub child_start_ns: u64,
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
    /// Per-span allocation deltas aligned 1:1 with `spans` when allocator tracking is active.
    pub span_allocs: Vec<SpanAlloc>,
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
    /// Registered span callsite metadata indexed by callsite id (`0..`).
    pub callsites: Vec<CallsiteMeta>,
    /// Per-callsite span statistics and percentiles.
    pub spans: Vec<SpanStats>,
    /// Chronologically drained span records across all threads (capped at `MAX_TRACE_RECORDS`).
    pub records: Vec<SpanRecord>,
    /// Number of span records dropped past `MAX_TRACE_RECORDS`.
    pub dropped_records: u64,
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
    /// Counting-allocator summary when `prof-alloc` or [`install_alloc_hooks`] is active.
    pub allocator: Option<AllocatorSnapshot>,
}

/// What [`drain_trace`] hands over: the span records, adoption links and drop counts buffered
/// since the last drain (or the last [`reset`]), so a long run is not cut at the registry's cap.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TraceChunk {
    /// Span records in the order they reached the registry (not sorted by start).
    pub records: Vec<SpanRecord>,
    /// Records dropped because the registry's buffer was full when they arrived.
    pub dropped_records: u64,
    /// Cross-thread adoption links recorded since the last drain.
    pub cross_thread: Vec<CrossThreadEdge>,
}

/// Cross-thread parent span handle captured by [`context`] and installed on a worker by [`adopt`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Context {
    #[cfg(feature = "prof")]
    epoch: u64,
    #[cfg(feature = "prof")]
    flow_id: u64,
    #[cfg(feature = "prof")]
    parent_callsite: u32,
    #[cfg(feature = "prof")]
    parent_thread: u16,
    #[cfg(feature = "prof")]
    parent_start_ns: u64,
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
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock, PoisonError};
    use web_time::Instant;

    use crate::histogram::Histogram;
    use crate::ring::{FRAME_RING_CAP, FrameRing};
    use crate::{
        AllocHooks, AllocatorSnapshot, CallsiteMeta, Context, CounterClass, CounterSnapshot, CrossThreadEdge,
        FrameSummary, GAUGE_SAMPLE_CAP, GaugeSnapshot, MAX_SPAN_DEPTH, PlantedFault, SpanAlloc, SpanRecord,
        SpanStats, State, THREAD_BUFFER_CAP,
    };

    /// Bit set in `PROF_STATE` when `with_muted_callsites` is active (`PR-P6a` omission control).
    pub const FLAG_MUTE_CALLSITES: u8 = 0x20;
    /// Bit set in `PROF_STATE` for the `PR-P2c` planted 2 µs span spin control.
    pub const FLAG_SPAN_SPIN_2US: u8 = 0x40;
    /// Bit set in `PROF_STATE` for the `PR-P2a` planted 200 ns site delay control.
    pub const FLAG_SITE_DELAY_200NS: u8 = 0x80;
    /// Bit set in `PROF_STATE` while a planted slowdown (`CAV_PROF_PLANT`, `PR-S2`) is armed.
    pub const FLAG_PLANT: u8 = 0x10;
    /// Bit set in a span's saved state when this span is the planted one (never in `PROF_STATE`).
    const FLAG_PLANTED_HERE: u8 = 0x08;

    /// Maximum registered callsites / counters / gauges / cross-thread edges so memory stays bounded.
    const MAX_CALLSITES: usize = 4096;
    const MAX_COUNTERS: usize = 2048;
    const MAX_GAUGES: usize = 1024;
    const MAX_THREADS: usize = 1024;
    const MAX_CROSS_EDGES: usize = 65_536;
    const MAX_TRACE_RECORDS: usize = 131_072;
    const GUARD_EPOCH_MASK: u32 = 0x01ff_ffff;

    /// Global atomic run-time switch read with `Ordering::Relaxed` at every instrumentation site.
    pub static PROF_STATE: AtomicU8 = AtomicU8::new(0);

    /// Monotonic session epoch incremented on every [`reset()`] so persistent worker threads discard
    /// buffered pre-reset spans, counters, gauges, and open-span guards cleanly.
    static RESET_EPOCH: AtomicU64 = AtomicU64::new(1);

    static EPOCH: OnceLock<Instant> = OnceLock::new();
    static NEXT_FLOW_ID: AtomicU64 = AtomicU64::new(1);
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    static MUTED_CALLSITES: OnceLock<Mutex<Vec<&'static str>>> = OnceLock::new();
    /// The planted slowdown's span name as an FNV-1a hash (`PR-S2`); read only while
    /// [`FLAG_PLANT`] is set. A hash and not the name, so that a span entered while a plant is armed
    /// takes no lock: the other threads' bystander spans must not queue behind one.
    static PLANTED_SPAN_HASH: AtomicU64 = AtomicU64::new(0);
    /// The planted slowdown's extra time as a fraction of the span's own duration, as `f64` bits.
    static PLANT_FRACTION_BITS: AtomicU64 = AtomicU64::new(0);
    static HAS_ALLOC_HOOKS: AtomicBool = AtomicBool::new(false);
    static ALLOC_HOOKS: OnceLock<AllocHooks> = OnceLock::new();

    #[inline(always)]
    fn alloc_tracking_enabled() -> bool {
        #[cfg(feature = "prof-alloc")]
        {
            true
        }
        #[cfg(not(feature = "prof-alloc"))]
        {
            HAS_ALLOC_HOOKS.load(Ordering::Relaxed)
        }
    }

    #[inline(always)]
    fn raw_read_alloc_enter() -> (u64, u64) {
        #[cfg(feature = "prof-alloc")]
        {
            cav_prof_alloc::thread_counters()
        }
        #[cfg(not(feature = "prof-alloc"))]
        {
            if HAS_ALLOC_HOOKS.load(Ordering::Relaxed)
                && let Some(hooks) = ALLOC_HOOKS.get()
            {
                (hooks.thread_enter)()
            } else {
                (0, 0)
            }
        }
    }

    #[inline(always)]
    fn raw_read_alloc_exit() -> (u64, u64) {
        #[cfg(feature = "prof-alloc")]
        {
            cav_prof_alloc::thread_counters_and_sample_peak()
        }
        #[cfg(not(feature = "prof-alloc"))]
        {
            if HAS_ALLOC_HOOKS.load(Ordering::Relaxed)
                && let Some(hooks) = ALLOC_HOOKS.get()
            {
                (hooks.thread_exit)()
            } else {
                (0, 0)
            }
        }
    }

    #[inline(always)]
    fn read_alloc_enter() -> (u64, u64) {
        let (b, c) = raw_read_alloc_enter();
        (b.saturating_sub(FAST_PROF_INTERNAL_BYTES.get()), c.saturating_sub(FAST_PROF_INTERNAL_COUNT.get()))
    }

    #[inline(always)]
    fn read_alloc_exit() -> (u64, u64) {
        let (b, c) = raw_read_alloc_exit();
        (b.saturating_sub(FAST_PROF_INTERNAL_BYTES.get()), c.saturating_sub(FAST_PROF_INTERNAL_COUNT.get()))
    }

    #[cold]
    fn without_attributing_alloc<R>(f: impl FnOnce() -> R) -> R {
        if !alloc_tracking_enabled() {
            return f();
        }
        let (b0, c0) = raw_read_alloc_enter();
        let out = f();
        let (b1, c1) = raw_read_alloc_enter();
        let db = b1.saturating_sub(b0);
        let dc = c1.saturating_sub(c0);
        if db != 0 || dc != 0 {
            let _ = FAST_PROF_INTERNAL_BYTES.try_with(|c| c.set(c.get().saturating_add(db)));
            let _ = FAST_PROF_INTERNAL_COUNT.try_with(|c| c.set(c.get().saturating_add(dc)));
        }
        out
    }

    pub fn install_alloc_hooks(hooks: AllocHooks) {
        let _ = ALLOC_HOOKS.set(hooks);
        HAS_ALLOC_HOOKS.store(true, Ordering::Release);
    }

    pub fn allocator_snapshot() -> Option<AllocatorSnapshot> {
        #[cfg(feature = "prof-alloc")]
        {
            let s = cav_prof_alloc::snapshot();
            Some(AllocatorSnapshot {
                live_bytes: s.live_bytes,
                peak_bytes: s.peak_bytes,
                alloc_count: s.alloc_count,
                total_allocated_bytes: s.total_allocated_bytes,
                free_count: s.free_count,
                total_freed_bytes: s.total_freed_bytes,
            })
        }
        #[cfg(not(feature = "prof-alloc"))]
        {
            if HAS_ALLOC_HOOKS.load(Ordering::Acquire) {
                ALLOC_HOOKS.get().map(|h| (h.snapshot)())
            } else {
                None
            }
        }
    }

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
        alloc_bytes: u64,
        alloc_count: u64,
    }

    struct CounterSlot {
        name: &'static str,
        class: CounterClass,
        value: u64,
        adds: u64,
    }

    struct GaugeSlot {
        name: &'static str,
        samples: Vec<f64>,
        head: usize,
        count: u64,
        last: f64,
        min: f64,
        max: f64,
    }

    impl GaugeSlot {
        fn new(name: &'static str) -> Self {
            Self {
                name,
                samples: Vec::new(),
                head: 0,
                count: 0,
                last: 0.0,
                min: f64::INFINITY,
                max: f64::NEG_INFINITY,
            }
        }

        fn clear(&mut self) {
            self.samples.clear();
            self.head = 0;
            self.count = 0;
            self.last = 0.0;
            self.min = f64::INFINITY;
            self.max = f64::NEG_INFINITY;
        }

        fn record(&mut self, value: f64) {
            if !value.is_finite() {
                return;
            }
            if self.samples.len() < GAUGE_SAMPLE_CAP {
                self.samples.push(value);
            } else {
                self.samples[self.head] = value;
                self.head = (self.head + 1) % GAUGE_SAMPLE_CAP;
            }
            self.count = self.count.saturating_add(1);
            self.last = value;
            if value < self.min {
                self.min = value;
            }
            if value > self.max {
                self.max = value;
            }
        }

        fn snapshot(&self) -> GaugeSnapshot {
            let len = self.samples.len();
            let series: Vec<f64> = if len == 0 {
                Vec::new()
            } else {
                (0..len).map(|i| self.samples[(self.head + i) % len]).collect()
            };
            let mut sorted = series.clone();
            sorted.sort_by(f64::total_cmp);
            GaugeSnapshot {
                name: self.name,
                count: self.count,
                last: self.last,
                min: self.min,
                p50: sample_percentile(&sorted, 0.50),
                p99: sample_percentile(&sorted, 0.99),
                max: self.max,
                series,
            }
        }
    }

    fn sample_percentile(sorted: &[f64], q: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let n = sorted.len();
        let rank = ((q.clamp(0.0, 1.0) * (n as f64)).ceil() as usize).saturating_sub(1).min(n - 1);
        sorted[rank]
    }

    struct Registry {
        callsites: Vec<CallsiteSlot>,
        counters: Vec<CounterSlot>,
        gauges: Vec<GaugeSlot>,
        threads: Vec<String>,
        tags: BTreeMap<String, String>,
        frame_ring: FrameRing,
        frame_histogram: Histogram,
        records: Vec<SpanRecord>,
        dropped_records: u64,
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
                records: Vec::new(),
                dropped_records: 0,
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
                c.alloc_bytes = 0;
                c.alloc_count = 0;
            }
            for c in &mut self.counters {
                c.value = 0;
                c.adds = 0;
            }
            for g in &mut self.gauges {
                g.clear();
            }
            self.tags.clear();
            self.frame_ring.clear();
            self.frame_histogram.clear();
            self.records.clear();
            self.dropped_records = 0;
            self.cross_thread.clear();
            self.sites_executed = 0;
            self.counter_adds = 0;
        }

        fn push_trace_records(&mut self, incoming: &[SpanRecord]) {
            let room = MAX_TRACE_RECORDS.saturating_sub(self.records.len());
            let take = room.min(incoming.len());
            if take > 0 {
                self.records.extend_from_slice(&incoming[..take]);
            }
            if incoming.len() > take {
                self.dropped_records = self.dropped_records.saturating_add((incoming.len() - take) as u64);
            }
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
        epoch: u64,
        active: bool,
        alloc_tracked: bool,
        callsite: u32,
        raw_state: u8,
        depth: u16,
        prev_top: u32,
        start_ns: u64,
        start_alloc_bytes: u64,
        start_alloc_count: u64,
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
        epoch: u64,
        open_spans: [OpenSpan; MAX_SPAN_DEPTH],
        /// Accumulated duration of completed direct children at each nesting depth, preserved across
        /// mid-frame buffer drains so self-time (`duration - children_ns[depth + 1]`) stays exact.
        children_ns: [u64; MAX_SPAN_DEPTH + 1],
        spans: Vec<SpanRecord>,
        span_allocs: Vec<SpanAlloc>,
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
            without_attributing_alloc(|| {
                let default_name = std::thread::current().name().unwrap_or("thread").to_owned();
                let (tid, epoch) = {
                    let mut reg = lock_registry();
                    let cur_epoch = RESET_EPOCH.load(Ordering::Acquire);
                    let id = if reg.threads.len() < MAX_THREADS {
                        let id = reg.threads.len() as u16;
                        reg.threads.push(default_name);
                        id
                    } else {
                        (MAX_THREADS - 1) as u16
                    };
                    (id, cur_epoch)
                };
                Self {
                    tid,
                    epoch,
                    open_spans: [OpenSpan::default(); MAX_SPAN_DEPTH],
                    children_ns: [0; MAX_SPAN_DEPTH + 1],
                    spans: Vec::with_capacity(THREAD_BUFFER_CAP),
                    span_allocs: Vec::with_capacity(THREAD_BUFFER_CAP),
                    counter_values: Vec::new(),
                    counter_adds_by_id: Vec::new(),
                    gauges: Vec::with_capacity(16),
                    adopted_edges: Vec::with_capacity(16),
                    adopted_ctx: None,
                    adopted_root_depth: None,
                    sites_executed: 0,
                    counter_adds: 0,
                }
            })
        }

        fn clear_for_epoch(&mut self, new_epoch: u64) {
            self.epoch = new_epoch;
            self.open_spans = [OpenSpan::default(); MAX_SPAN_DEPTH];
            self.children_ns = [0; MAX_SPAN_DEPTH + 1];
            self.spans.clear();
            self.span_allocs.clear();
            self.counter_values.fill(0);
            self.counter_adds_by_id.fill(0);
            self.gauges.clear();
            self.adopted_edges.clear();
            self.adopted_ctx = None;
            self.adopted_root_depth = None;
            self.sites_executed = 0;
            self.counter_adds = 0;
        }

        #[cold]
        fn drain_into_registry(&mut self) {
            without_attributing_alloc(|| self.drain_into_registry_inner());
        }

        #[cold]
        fn drain_into_registry_inner(&mut self) {
            let cur_epoch = RESET_EPOCH.load(Ordering::Acquire);
            let fast_epoch = FAST_EPOCH.try_with(|c| c.get()).unwrap_or(self.epoch);
            if self.epoch != cur_epoch || (fast_epoch != 0 && fast_epoch != cur_epoch) {
                clear_fast_tls_cells(cur_epoch);
                self.clear_for_epoch(cur_epoch);
                return;
            }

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
            let locked_epoch = RESET_EPOCH.load(Ordering::Acquire);
            if self.epoch != locked_epoch {
                clear_fast_tls_cells(locked_epoch);
                self.clear_for_epoch(locked_epoch);
                return;
            }
            reg.sites_executed = reg.sites_executed.saturating_add(self.sites_executed);
            self.sites_executed = 0;
            reg.counter_adds = reg.counter_adds.saturating_add(self.counter_adds);
            self.counter_adds = 0;

            if !self.spans.is_empty() {
                reg.frame_ring.push_records_with_allocs(&self.spans, &self.span_allocs);
                reg.push_trace_records(&self.spans);
                for (idx, r) in self.spans.iter().enumerate() {
                    let d = (r.depth as usize).min(MAX_SPAN_DEPTH - 1);
                    let child_sum = self.children_ns[d + 1];
                    self.children_ns[d + 1] = 0;
                    let self_ns = r.duration_ns.saturating_sub(child_sum);
                    if d > 0 {
                        self.children_ns[d] = self.children_ns[d].saturating_add(r.duration_ns);
                    } else {
                        self.children_ns[0] = 0;
                    }
                    let sa = self.span_allocs.get(idx).copied().unwrap_or_default();
                    if let Some(slot) = reg.callsites.get_mut(r.callsite as usize) {
                        slot.histogram.record(r.duration_ns);
                        slot.count = slot.count.saturating_add(1);
                        slot.total_ns = slot.total_ns.saturating_add(r.duration_ns);
                        slot.self_ns = slot.self_ns.saturating_add(self_ns);
                        slot.alloc_bytes = slot.alloc_bytes.saturating_add(sa.alloc_bytes);
                        slot.alloc_count = slot.alloc_count.saturating_add(sa.alloc_count);
                    }
                }
                self.spans.clear();
                self.span_allocs.clear();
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
                    slot.record(g.value);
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
        /// Fast `const`-initialised last-seen [`RESET_EPOCH`] on this thread.
        static FAST_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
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
        /// Per-thread profiler-internal heap bytes excluded from user span `alloc_bytes`.
        static FAST_PROF_INTERNAL_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// Per-thread profiler-internal allocation count excluded from user span `alloc_count`.
        static FAST_PROF_INTERNAL_COUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static TLS: RefCell<ThreadProf> = RefCell::new(ThreadProf::new());
    }

    fn clear_fast_tls_cells(cur_epoch: u64) {
        let _ = FAST_EPOCH.try_with(|c| c.set(cur_epoch));
        let _ = FAST_DEPTH.try_with(|c| c.set(0));
        let _ = FAST_TOP_CALLSITE.try_with(|c| c.set(0));
        let _ = FAST_SITES.try_with(|c| c.set(0));
        let _ = FAST_COUNTER_ADDS.try_with(|c| c.set(0));
        let _ = FAST_COUNTERS.try_with(|arr| {
            for cell in arr {
                cell.set(FastCounterCell { value: 0, adds: 0 });
            }
        });
    }

    #[cold]
    fn sync_epoch_cold(cur_epoch: u64) {
        clear_fast_tls_cells(cur_epoch);
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                tls.clear_for_epoch(cur_epoch);
            }
        });
        FAST_TLS_ARMED.set(true);
    }

    #[cold]
    fn register_callsite_slow(slot: &AtomicU32, meta: &CallsiteMeta) -> u32 {
        without_attributing_alloc(|| {
            let mut reg = lock_registry();
            if let Some(existing) = reg.callsites.iter().position(|c| {
                c.meta.name == meta.name && c.meta.file == meta.file && c.meta.line == meta.line
            }) {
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
                    alloc_bytes: 0,
                    alloc_count: 0,
                });
                id
            } else {
                (MAX_CALLSITES - 1) as u32
            };
            slot.store(id, Ordering::Relaxed);
            id
        })
    }

    #[cold]
    fn register_counter_slow(slot: &AtomicU32, name: &'static str, class: CounterClass) -> u32 {
        without_attributing_alloc(|| {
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
        })
    }

    #[cold]
    fn register_gauge_slow(slot: &AtomicU32, name: &'static str) -> u32 {
        without_attributing_alloc(|| {
            let mut reg = lock_registry();
            if let Some(existing) = reg.gauges.iter().position(|g| g.name == name) {
                let id = existing as u32;
                slot.store(id, Ordering::Relaxed);
                return id;
            }
            let id = if reg.gauges.len() < MAX_GAUGES {
                let id = reg.gauges.len() as u32;
                reg.gauges.push(GaugeSlot::new(name));
                id
            } else {
                (MAX_GAUGES - 1) as u16 as u32
            };
            slot.store(id, Ordering::Relaxed);
            id
        })
    }

    /// 4-byte register-only RAII guard for an active [`crate::span!`].
    ///
    /// Packs `((epoch_low25) << 7) | (slot_index + 1)` into a single [`NonZeroU32`] so
    /// `Option<SpanGuard>` is 4 bytes and returns in `eax` under the Windows x64 ABI (never an
    /// `sret` stack slot), while guards opened before [`reset()`] become harmless no-ops on drop.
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
        loc: crate::live::ZoneLoc,
    ) -> Option<SpanGuard> {
        if (raw_state & FLAG_SITE_DELAY_200NS) != 0 {
            spin_ns(200);
        }
        let logical = raw_state & 0x03;
        if logical < min_state_raw {
            return None;
        }
        if (raw_state & FLAG_MUTE_CALLSITES) != 0 && is_callsite_muted(meta.name) {
            return None;
        }
        let cur_epoch = RESET_EPOCH.load(Ordering::Relaxed);
        if FAST_EPOCH.get() != cur_epoch {
            sync_epoch_cold(cur_epoch);
        }
        let mut id = callsite_slot.load(Ordering::Relaxed);
        if id == u32::MAX {
            id = register_callsite_slow(callsite_slot, meta);
        }
        FAST_SITES.set(FAST_SITES.get().saturating_add(1));
        let depth = FAST_DEPTH.get();
        let d_idx = depth as usize;
        if d_idx >= MAX_SPAN_DEPTH {
            // Do not overwrite `open_spans[MAX_SPAN_DEPTH - 1]` or corrupt `FAST_DEPTH` / self-time.
            return None;
        }
        let prev_top = FAST_TOP_CALLSITE.get();
        FAST_DEPTH.set(depth + 1);
        FAST_TOP_CALLSITE.set(id);
        let alloc_tracked = alloc_tracking_enabled();
        let raw_state = if (raw_state & FLAG_PLANT) != 0 && is_planted_span(meta.name) {
            raw_state | FLAG_PLANTED_HERE
        } else {
            raw_state & !FLAG_PLANTED_HERE
        };
        let start_ns = now_ns();
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                let (start_alloc_bytes, start_alloc_count) =
                    if alloc_tracked { read_alloc_enter() } else { (0, 0) };
                tls.children_ns[d_idx + 1] = 0;
                tls.open_spans[d_idx] = OpenSpan {
                    epoch: cur_epoch,
                    active: true,
                    alloc_tracked,
                    callsite: id,
                    raw_state,
                    depth,
                    prev_top,
                    start_ns,
                    start_alloc_bytes,
                    start_alloc_count,
                    args,
                };
                if tls.adopted_ctx.is_some() && tls.adopted_root_depth.is_none() {
                    tls.adopted_root_depth = Some(depth);
                }
            }
        });
        // After our own start time was taken, so the viewer's cost is outside the recorded interval.
        #[cfg(feature = "tracy")]
        crate::live::zone_begin(loc, d_idx);
        #[cfg(not(feature = "tracy"))]
        let () = loc;
        let packed = (((cur_epoch as u32) & GUARD_EPOCH_MASK) << 7) | ((d_idx as u32) + 1);
        let token = NonZeroU32::new(packed).unwrap_or(NonZeroU32::MIN);
        Some(SpanGuard(token))
    }

    #[inline(never)]
    fn exit_span(token: NonZeroU32) {
        let cur_epoch = RESET_EPOCH.load(Ordering::Relaxed);
        if FAST_EPOCH.get() != cur_epoch {
            sync_epoch_cold(cur_epoch);
            return;
        }
        let raw_token = token.get();
        if (raw_token >> 7) != ((cur_epoch as u32) & GUARD_EPOCH_MASK) {
            return;
        }
        let slot_plus_one = raw_token & 0x7f;
        if slot_plus_one == 0 {
            return;
        }
        let d_idx = (slot_plus_one - 1) as usize;
        if d_idx >= MAX_SPAN_DEPTH {
            return;
        }
        let end_ns = now_ns();
        // Straight after our own end time is taken, so the viewer's zone ends where the recorded
        // span does, not after the bookkeeping below.
        #[cfg(feature = "tracy")]
        crate::live::zone_end(d_idx);
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                let open = tls.open_spans[d_idx];
                if !open.active || open.epoch != cur_epoch {
                    return;
                }
                tls.open_spans[d_idx].active = false;
                let (end_b, end_c) = if open.alloc_tracked { read_alloc_exit() } else { (0, 0) };
                let final_end_ns = if (open.raw_state & FLAG_SPAN_SPIN_2US) != 0 {
                    spin_ns(2_000);
                    now_ns()
                } else if (open.raw_state & FLAG_PLANTED_HERE) != 0 {
                    // A planted slowdown: busy-wait for a fraction of the span's own duration.
                    let fraction = f64::from_bits(PLANT_FRACTION_BITS.load(Ordering::Relaxed));
                    spin_ns((end_ns.saturating_sub(open.start_ns) as f64 * fraction) as u64);
                    now_ns()
                } else {
                    end_ns
                };
                let mut new_depth = open.depth as usize;
                while new_depth > 0 && !tls.open_spans[new_depth - 1].active {
                    new_depth -= 1;
                }
                FAST_DEPTH.set(new_depth as u16);
                FAST_TOP_CALLSITE.set(open.prev_top);
                let duration_ns = final_end_ns.saturating_sub(open.start_ns);
                let tid = tls.tid;
                if tls.adopted_root_depth == Some(open.depth) {
                    tls.adopted_root_depth = None;
                    if let Some(ctx) = tls.adopted_ctx
                        && ctx.epoch == cur_epoch
                    {
                        tls.adopted_edges.push(CrossThreadEdge {
                            flow_id: ctx.flow_id,
                            parent_callsite: ctx.parent_callsite,
                            parent_thread: ctx.parent_thread,
                            parent_start_ns: ctx.parent_start_ns,
                            child_callsite: open.callsite,
                            child_thread: tid,
                            child_start_ns: open.start_ns,
                            duration_ns,
                        });
                    }
                }
                if tls.spans.len() == THREAD_BUFFER_CAP {
                    tls.drain_into_registry();
                }
                if open.alloc_tracked {
                    let cur_len = tls.spans.len();
                    if tls.span_allocs.len() < cur_len {
                        tls.span_allocs.resize(cur_len, SpanAlloc::default());
                    }
                    tls.span_allocs.push(SpanAlloc {
                        alloc_bytes: end_b.saturating_sub(open.start_alloc_bytes),
                        alloc_count: end_c.saturating_sub(open.start_alloc_count),
                    });
                } else if !tls.span_allocs.is_empty() {
                    tls.span_allocs.push(SpanAlloc::default());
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
        let cur_epoch = RESET_EPOCH.load(Ordering::Relaxed);
        if FAST_EPOCH.get() != cur_epoch {
            sync_epoch_cold(cur_epoch);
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
        let cur_epoch = RESET_EPOCH.load(Ordering::Relaxed);
        if FAST_EPOCH.get() != cur_epoch {
            sync_epoch_cold(cur_epoch);
        }
        let mut id = callsite_slot.load(Ordering::Relaxed);
        if id == u32::MAX {
            id = register_gauge_slow(callsite_slot, name);
        }
        if !FAST_TLS_ARMED.get() {
            arm_tls_for_thread_exit();
        }
        FAST_SITES.set(FAST_SITES.get().saturating_add(1));
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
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
        without_attributing_alloc(|| {
            let mut reg = lock_registry();
            if reg.tags.len() < 256 || reg.tags.contains_key(key) {
                reg.tags.insert(key.to_owned(), value.to_owned());
            }
        });
    }

    pub fn registry_resident_bytes() -> usize {
        let Some(mtx) = REGISTRY.get() else {
            return 0;
        };
        let reg = mtx.lock().unwrap_or_else(PoisonError::into_inner);
        let hist_heap = crate::histogram::NUM_BUCKETS * size_of::<u32>();
        let callsites_bytes =
            reg.callsites.capacity() * size_of::<CallsiteSlot>() + reg.callsites.len() * hist_heap;
        let counters_bytes = reg.counters.capacity() * size_of::<CounterSlot>();
        let gauges_bytes = reg.gauges.capacity() * size_of::<GaugeSlot>()
            + reg.gauges.iter().map(|g| g.samples.capacity() * size_of::<f64>()).sum::<usize>();
        let threads_bytes = reg.threads.capacity() * size_of::<String>()
            + reg.threads.iter().map(String::capacity).sum::<usize>();
        let tags_bytes = crate::memory::btreemap_heap_bytes::<String, String>(reg.tags.len())
            + reg.tags.iter().map(|(k, v)| k.capacity() + v.capacity()).sum::<usize>();
        let cross_bytes = reg.cross_thread.capacity() * size_of::<CrossThreadEdge>();
        callsites_bytes
            + counters_bytes
            + gauges_bytes
            + threads_bytes
            + tags_bytes
            + reg.frame_ring.resident_bytes()
            + hist_heap
            + cross_bytes
    }

    #[cold]
    fn is_callsite_muted(name: &'static str) -> bool {
        let Some(lock) = MUTED_CALLSITES.get() else { return false };
        let list = lock.lock().unwrap_or_else(PoisonError::into_inner);
        list.contains(&name)
    }

    pub fn set_muted_callsites(names: &[&'static str]) {
        let lock = MUTED_CALLSITES.get_or_init(|| Mutex::new(Vec::new()));
        let mut list = lock.lock().unwrap_or_else(PoisonError::into_inner);
        list.clear();
        list.extend_from_slice(names);
        let cur = PROF_STATE.load(Ordering::Relaxed);
        let next = if names.is_empty() { cur & !FLAG_MUTE_CALLSITES } else { cur | FLAG_MUTE_CALLSITES };
        PROF_STATE.store(next, Ordering::Relaxed);
    }

    fn fnv1a(name: &str) -> u64 {
        name.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
    }

    fn is_planted_span(name: &str) -> bool {
        fnv1a(name) == PLANTED_SPAN_HASH.load(Ordering::Relaxed)
    }

    pub fn set_plant(name: &str, fraction: f64) {
        PLANTED_SPAN_HASH.store(fnv1a(name), Ordering::Relaxed);
        PLANT_FRACTION_BITS.store(fraction.max(0.0).to_bits(), Ordering::Relaxed);
        PROF_STATE.fetch_or(FLAG_PLANT, Ordering::Relaxed);
    }

    pub fn clear_plant() {
        PROF_STATE.fetch_and(!FLAG_PLANT, Ordering::Relaxed);
        PLANTED_SPAN_HASH.store(0, Ordering::Relaxed);
    }

    pub fn state() -> State {
        State::from_raw(PROF_STATE.load(Ordering::Relaxed))
    }

    pub fn set_state(new_state: State) {
        let flags = PROF_STATE.load(Ordering::Relaxed)
            & (FLAG_MUTE_CALLSITES | FLAG_SPAN_SPIN_2US | FLAG_SITE_DELAY_200NS | FLAG_PLANT);
        PROF_STATE.store(flags | (new_state as u8), Ordering::Relaxed);
    }

    pub fn set_planted_fault(fault: PlantedFault) {
        let keep = PROF_STATE.load(Ordering::Relaxed) & (0x03 | FLAG_MUTE_CALLSITES | FLAG_PLANT);
        let flags = match fault {
            PlantedFault::None => 0,
            PlantedFault::SiteDelay200Ns => FLAG_SITE_DELAY_200NS,
            PlantedFault::SpanSpin2Us => FLAG_SPAN_SPIN_2US,
        };
        PROF_STATE.store(flags | keep, Ordering::Relaxed);
    }

    pub fn drain_trace() -> crate::TraceChunk {
        flush_current_thread();
        let mut reg = lock_registry();
        crate::TraceChunk {
            records: std::mem::take(&mut reg.records),
            dropped_records: std::mem::take(&mut reg.dropped_records),
            cross_thread: std::mem::take(&mut reg.cross_thread),
        }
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
        drop(reg);
        #[cfg(feature = "tracy")]
        crate::live::set_thread_name(name);
    }

    pub fn begin_frame() {
        let raw = PROF_STATE.load(Ordering::Relaxed);
        if (raw & FLAG_SITE_DELAY_200NS) != 0 {
            spin_ns(200);
        }
        if (raw & 0x03) == 0 {
            return;
        }
        flush_current_thread();
        let t = now_ns();
        let mut reg = lock_registry();
        reg.frame_ring.begin_frame(t);
    }

    pub fn end_frame() {
        let raw = PROF_STATE.load(Ordering::Relaxed);
        if (raw & FLAG_SITE_DELAY_200NS) != 0 {
            spin_ns(200);
        }
        if (raw & 0x03) == 0 {
            return;
        }
        flush_current_thread();
        let t = now_ns();
        let mut reg = lock_registry();
        let dur = reg.frame_ring.end_frame(t);
        reg.frame_histogram.record(dur);
        #[cfg(feature = "tracy")]
        if crate::live::enabled() {
            for (i, c) in reg.counters.iter().enumerate() {
                crate::live::plot_counter(i, c.name, c.value);
            }
            for (i, g) in reg.gauges.iter().enumerate() {
                if g.count > 0 {
                    crate::live::plot_gauge(i, g.name, g.last);
                }
            }
            crate::live::frame_mark();
        }
    }

    pub fn reset() {
        let new_epoch = {
            let mut reg = lock_registry();
            let next = RESET_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
            reg.reset_data();
            next
        };
        sync_epoch_cold(new_epoch);
    }

    pub fn context() -> Context {
        if state() < State::Spans {
            return Context::default();
        }
        let cur_epoch = RESET_EPOCH.load(Ordering::Relaxed);
        if FAST_EPOCH.get() != cur_epoch {
            sync_epoch_cold(cur_epoch);
            return Context::default();
        }
        let depth = FAST_DEPTH.get();
        if depth == 0 {
            return Context::default();
        }
        let top_callsite = FAST_TOP_CALLSITE.get();
        let mut tid = 0u16;
        let mut parent_start_ns = 0u64;
        let _ = TLS.try_with(|cell| {
            if let Ok(tls) = cell.try_borrow() {
                tid = tls.tid;
                let idx = (depth as usize).saturating_sub(1);
                if idx < MAX_SPAN_DEPTH {
                    parent_start_ns = tls.open_spans[idx].start_ns;
                }
            }
        });
        Context {
            epoch: cur_epoch,
            flow_id: NEXT_FLOW_ID.fetch_add(1, Ordering::Relaxed),
            parent_callsite: top_callsite,
            parent_thread: tid,
            parent_start_ns,
            active: true,
        }
    }

    pub struct AdoptGuard {
        prev_ctx: Option<Context>,
        prev_root: Option<u16>,
        installed: bool,
    }

    impl Drop for AdoptGuard {
        fn drop(&mut self) {
            if !self.installed {
                // Even if profiling was `State::Off` when `adopt` entered, flush if `set_state`
                // turned profiling on mid-step and recorded sites on this worker.
                if FAST_SITES.try_with(|c| c.get()).unwrap_or(0) > 0 {
                    flush_current_thread();
                }
                return;
            }
            let prev_ctx = self.prev_ctx;
            let prev_root = self.prev_root;
            let _ = TLS.try_with(|cell| {
                if let Ok(mut tls) = cell.try_borrow_mut() {
                    tls.adopted_ctx = prev_ctx;
                    tls.adopted_root_depth = prev_root;
                    tls.drain_into_registry();
                }
            });
        }
    }

    pub fn adopt(ctx: Context) -> AdoptGuard {
        let cur_epoch = RESET_EPOCH.load(Ordering::Relaxed);
        let valid_ctx = ctx.active && ctx.epoch == cur_epoch;
        if !valid_ctx && state() == State::Off {
            let local_epoch = FAST_EPOCH.get();
            if local_epoch != 0 && local_epoch != cur_epoch {
                sync_epoch_cold(cur_epoch);
            }
            return AdoptGuard { prev_ctx: None, prev_root: None, installed: false };
        }
        if FAST_EPOCH.get() != cur_epoch {
            sync_epoch_cold(cur_epoch);
        }
        let mut guard = AdoptGuard { prev_ctx: None, prev_root: None, installed: false };
        let _ = TLS.try_with(|cell| {
            if let Ok(mut tls) = cell.try_borrow_mut() {
                guard.prev_ctx = tls.adopted_ctx;
                guard.prev_root = tls.adopted_root_depth;
                guard.installed = true;
                tls.adopted_ctx = valid_ctx.then_some(ctx);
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
                alloc_bytes: c.alloc_bytes,
                alloc_count: c.alloc_count,
            })
            .collect();
        let counters = reg
            .counters
            .iter()
            .filter(|c| c.adds > 0)
            .map(|c| CounterSnapshot { name: c.name, class: c.class, value: c.value, adds: c.adds })
            .collect();
        let gauges = reg.gauges.iter().filter(|g| g.count > 0).map(GaugeSlot::snapshot).collect();
        let frames = reg
            .frame_ring
            .frames()
            .into_iter()
            .map(|f| FrameSummary {
                index: f.index,
                start_ns: f.start_ns,
                duration_ns: f.duration_ns,
                spans: f.spans,
                span_allocs: f.span_allocs,
                dropped_spans: f.dropped_spans,
            })
            .collect();
        let allocator = allocator_snapshot();
        crate::Snapshot {
            tags: reg.tags.clone(),
            threads: reg.threads.clone(),
            callsites: reg.callsites.iter().map(|c| c.meta).collect(),
            spans,
            records: reg.records.clone(),
            dropped_records: reg.dropped_records,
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
            allocator,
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

/// Parses a planted slowdown, `span.name:+50%` (the form of `CAV_PROF_PLANT`): the span's name and
/// the extra time as a fraction of its own duration (`0.5`). `+0%` is a valid plant that adds
/// nothing (the control arm of `PR-S2`).
///
/// # Errors
/// A spec with no `:`, an empty name, or an amount that is not `+<number>%` with a finite,
/// non-negative number.
pub fn parse_plant(spec: &str) -> Result<(String, f64), String> {
    let (name, amount) = spec.rsplit_once(':').ok_or_else(|| format!("`{spec}`: want span.name:+50%"))?;
    let percent = amount
        .strip_prefix('+')
        .and_then(|a| a.strip_suffix('%'))
        .and_then(|a| a.parse::<f64>().ok())
        .filter(|p| p.is_finite() && *p >= 0.0)
        .ok_or_else(|| format!("`{amount}`: want +<percent>%, for example +50%"))?;
    if name.is_empty() {
        return Err(format!("`{spec}`: the span's name is empty"));
    }
    Ok((name.to_owned(), percent / 100.0))
}

/// Arms a planted slowdown: every `name` span busy-waits for `fraction` of its own duration after
/// its work (its whole duration, children included: on a span with children its *self* time grows
/// by that fraction of the total, so plant a leaf to get exactly `fraction` of its self time), so a
/// comparison against an unplanted run has a real, known difference to find
/// (`docs/research/profiler.md` §6.4, `PR-S2`). Costs one flag test per span while off; does
/// nothing without the `prof` feature.
pub fn set_plant(name: &str, fraction: f64) {
    #[cfg(feature = "prof")]
    imp::set_plant(name, fraction);
    #[cfg(not(feature = "prof"))]
    let _ = (name, fraction);
}

/// Disarms the planted slowdown.
pub fn clear_plant() {
    #[cfg(feature = "prof")]
    imp::clear_plant();
}

/// Runs `f` with the given span callsite `names` muted (skipped at `enter_span`), restoring an
/// empty mute list afterwards (panic-safe). Used by the `PR-P6a` omission control arm.
#[inline(always)]
pub fn with_muted_callsites<R>(names: &[&'static str], f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "prof")]
    {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                imp::set_muted_callsites(&[]);
            }
        }
        imp::set_muted_callsites(names);
        let _restore = Restore;
        f()
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = names;
        f()
    }
}

/// Test-only manual span guard handle allowing `PR-P6b`'s control arm to drop an outer guard
/// before an inner guard (`docs/research/profiler.md` §11 `PR-P6b`).
pub struct ManualSpanGuard {
    #[cfg(feature = "prof")]
    _inner: Option<imp::SpanGuard>,
}

/// Opens a manual span guard for `PR-P6b` out-of-order guard-drop control tests.
#[doc(hidden)]
#[must_use]
pub fn enter_manual_span_for_test(level: Level, name: &'static str) -> ManualSpanGuard {
    #[cfg(feature = "prof")]
    {
        use std::sync::atomic::{AtomicU32, Ordering};
        // Dynamic lookup in registry (`u32::MAX` forces `register_callsite_slow` by `(name, file, line)`).
        let slot = AtomicU32::new(u32::MAX);
        let meta = CallsiteMeta { name, module: module_path!(), file: file!(), line: line!(), level };
        let raw = imp::PROF_STATE.load(Ordering::Relaxed);
        let guard = imp::enter_span(
            raw,
            level.min_state_raw(),
            &slot,
            &meta,
            [0, 0],
            crate::__zone_loc!("manual.test"),
        );
        ManualSpanGuard { _inner: guard }
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = (level, name);
        ManualSpanGuard {}
    }
}

/// Nanoseconds on the facade's monotonic clock now (0 without `prof`): the clock every span and
/// [`live::gpu_frame`] is placed on.
#[inline(always)]
#[must_use]
pub fn now_ns() -> u64 {
    #[cfg(feature = "prof")]
    {
        imp::now_ns()
    }
    #[cfg(not(feature = "prof"))]
    {
        0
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

/// Takes the span records and adoption links buffered in the registry, leaving it empty, so a
/// run of any length can be collected piecewise (`cav profile run` drains every 100 ms). The
/// per-span statistics, counters and gauges in [`snapshot`] are unaffected. Empty when `prof`
/// is compiled out.
#[inline(always)]
#[must_use]
pub fn drain_trace() -> TraceChunk {
    #[cfg(feature = "prof")]
    {
        imp::drain_trace()
    }
    #[cfg(not(feature = "prof"))]
    {
        TraceChunk::default()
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

/// Marks the start of a new frame in the bounded 512-frame ring (no-op when `prof` is disabled or
/// [`state()`] is [`State::Off`]).
#[inline(always)]
pub fn begin_frame() {
    #[cfg(feature = "prof")]
    {
        imp::begin_frame();
    }
}

/// Ends the current frame and records it in the bounded 512-frame ring and frame histogram
/// (no-op when `prof` is disabled or [`state()`] is [`State::Off`]).
///
/// Returns `()` so engine callers can never branch on profiler timing (`PR-P1`).
#[inline(always)]
pub fn end_frame() {
    #[cfg(feature = "prof")]
    {
        imp::end_frame();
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

/// Installs [`AllocHooks`] so `cav-prof` spans capture per-thread `alloc_bytes` and `alloc_count`
/// in binaries or tests compiled without the `prof-alloc` feature (no-op when `prof` is disabled).
#[inline]
pub fn install_alloc_hooks(hooks: AllocHooks) {
    #[cfg(feature = "prof")]
    {
        imp::install_alloc_hooks(hooks);
    }
    #[cfg(not(feature = "prof"))]
    {
        let _ = hooks;
    }
}

/// Returns the current [`AllocatorSnapshot`] when `prof-alloc` or [`install_alloc_hooks`] is active.
#[inline]
#[must_use]
pub fn allocator_snapshot() -> Option<AllocatorSnapshot> {
    #[cfg(feature = "prof")]
    {
        imp::allocator_snapshot()
    }
    #[cfg(not(feature = "prof"))]
    {
        None
    }
}

/// Heap bytes currently owned by the global profiler registry (`0` if uninitialised or `prof` off).
#[inline]
#[must_use]
pub fn registry_resident_bytes() -> usize {
    #[cfg(feature = "prof")]
    {
        imp::registry_resident_bytes()
    }
    #[cfg(not(feature = "prof"))]
    {
        0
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
                $crate::__private::enter_span(
                    raw,
                    MIN_RAW,
                    &CALLSITE,
                    &META,
                    [$a0, $a1],
                    $crate::__zone_loc!($name),
                )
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

    static POSITIVE_EXE_SENTINEL: &[u8] = b"cav_prof_pr_p3_positive_control_in_exe";

    fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
        !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
    }

    /// Probe exercising every macro (`PR-P3`: compiles to an empty function when `prof` is off,
    /// leaving zero callsite metadata or `PROF_STATE` references in the binary).
    #[inline(never)]
    pub fn probe_all_macros(arg0: u32, arg1: u32, delta: u64, sample: f64) {
        crate::span!(L0, "cav_prof_pr_p3_sentinel.l0");
        crate::span!(L1, "cav_prof_pr_p3_sentinel.l1", arg0);
        crate::span!(L2, "cav_prof_pr_p3_sentinel.l2", arg0, arg1);
        crate::span!("cav_prof_pr_p3_sentinel.span", arg0);
        crate::count!("cav_prof_pr_p3_sentinel.work", delta);
        crate::count!(work, "cav_prof_pr_p3_sentinel.explicit_work", delta);
        crate::count!(state, "state.cav_prof_pr_p3_sentinel", delta);
        crate::gauge!("cav_prof_pr_p3_sentinel.gauge", sample);
        crate::tag!("cav_prof_pr_p3_sentinel.tag", "cav_prof_pr_p3_sentinel.tag_val");
    }

    #[test]
    fn pr_p3_probe_and_poison_contract_in_current_feature_mode() {
        assert_eq!(size_of::<SpanRecord>(), 32);
        assert_eq!(std::hint::black_box(POSITIVE_EXE_SENTINEL).len(), 38);
        probe_all_macros(
            std::hint::black_box(3),
            std::hint::black_box(9),
            std::hint::black_box(12),
            std::hint::black_box(4.5),
        );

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

        // Binary scan of `current_exe()`: build needles at run time so the test assertions
        // themselves do not place sentinel string literals into `.rdata`.
        if let Ok(exe) = std::env::current_exe()
            && let Ok(exe_bytes) = std::fs::read(&exe)
        {
            let pos_needle = format!(
                "{}_{}",
                std::hint::black_box("cav_prof_pr_p3_positive"),
                std::hint::black_box("control_in_exe"),
            );
            assert!(
                contains_subslice(&exe_bytes, pos_needle.as_bytes()),
                "positive control sentinel must be readable in current_exe()"
            );

            let prefix =
                format!("{}_{}", std::hint::black_box("cav_prof"), std::hint::black_box("pr_p3_sentinel"));
            let sentinels = [
                format!("{prefix}.l0"),
                format!("{prefix}.span"),
                format!("{prefix}.work"),
                format!("{prefix}.gauge"),
                format!("{prefix}.tag"),
            ];

            #[cfg(not(feature = "prof"))]
            {
                for s in &sentinels {
                    assert!(
                        !contains_subslice(&exe_bytes, s.as_bytes()),
                        "PR-P3 violation: disabled macro sentinel `{s}` survived into binary"
                    );
                }
                let prof_state_sym =
                    format!("{}_{}", std::hint::black_box("PROF"), std::hint::black_box("STATE"));
                assert!(
                    !contains_subslice(&exe_bytes, prof_state_sym.as_bytes()),
                    "PR-P3 violation: {prof_state_sym} survived into --no-default-features binary"
                );
            }

            #[cfg(feature = "prof")]
            {
                // Control arm: when `prof` IS compiled in, those exact callsite sentinels are
                // present in `.rdata` of the executable.
                for s in &sentinels {
                    assert!(
                        contains_subslice(&exe_bytes, s.as_bytes()),
                        "PR-P3 control arm failed: enabled macro sentinel `{s}` missing from binary"
                    );
                }
            }
        }

        #[cfg(not(feature = "prof"))]
        {
            assert_eq!(state(), State::Off);
            begin_frame();
            end_frame();
            let snap = snapshot();
            assert_eq!(snap.total_frames, 0);
            assert!(snap.spans.is_empty() && snap.counters.is_empty() && snap.gauges.is_empty());
        }
    }

    fn extract_asm_instructions(asm: &str, symbol_substring: &str) -> Vec<String> {
        // LLVM MergeFunctions emits `alias_sym = target_sym` when two functions compile to
        // bit-identical machine code. Follow one alias hop if present.
        for raw_line in asm.lines() {
            let trimmed = raw_line.trim();
            if !raw_line.starts_with([' ', '\t'])
                && let Some((lhs, rhs)) = trimmed.split_once(" = ")
                && lhs.contains(symbol_substring)
                && !lhs.starts_with('@')
            {
                return extract_asm_instructions(asm, rhs.trim());
            }
        }
        let mut inside = false;
        let mut insts = Vec::new();
        for raw_line in asm.lines() {
            let trimmed = raw_line.trim();
            let is_top_label = !raw_line.starts_with([' ', '\t']) && trimmed.ends_with(':');
            if !inside {
                if is_top_label && trimmed.contains(symbol_substring) {
                    inside = true;
                }
                continue;
            }
            if is_top_label
                || trimmed.starts_with(".seh_endproc")
                || trimmed.starts_with(".cfi_endproc")
                || trimmed.starts_with(".Lfunc_end")
                || trimmed.starts_with("Lfunc_end")
            {
                break;
            }
            if trimmed.is_empty()
                || trimmed.starts_with(['#', ';', '.'])
                || trimmed.starts_with("//")
                || trimmed.ends_with(':')
            {
                continue;
            }
            let code = trimmed.split(['#', ';']).next().unwrap_or(trimmed).trim();
            if !code.is_empty() {
                insts.push(code.to_owned());
            }
        }
        insts
    }

    #[test]
    fn pr_p3_empty_probe_codegen_matches_empty_function() {
        let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
        let tmp = std::env::temp_dir().join(format!("cav-prof-pr-p3-asm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create temp dir");

        let lib_src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("lib.rs");
        let rlib_path = tmp.join("libcav_prof_nop.rlib");
        let out_rlib = std::process::Command::new(&rustc)
            .args(["--edition", "2024", "--crate-name", "cav_prof", "--crate-type", "rlib", "-O", "-o"])
            .arg(&rlib_path)
            .arg(&lib_src)
            .output()
            .expect("invoke rustc on cav-prof with prof disabled");
        assert!(
            out_rlib.status.success(),
            "rustc cav-prof (no prof) failed: {}",
            String::from_utf8_lossy(&out_rlib.stderr)
        );

        let probe_src = tmp.join("probe.rs");
        let asm_path = tmp.join("probe.s");
        std::fs::write(
            &probe_src,
            r#"
#[inline(never)]
pub fn probe_empty_control_7401(a0: u32, _a1: u32, _d: u64, _s: f64) -> u32 {
    a0
}

#[inline(never)]
pub fn probe_all_macros_7401(a0: u32, a1: u32, d: u64, s: f64) -> u32 {
    cav_prof::span!(L0, "pr_p3_asm_sentinel.l0");
    cav_prof::span!(L1, "pr_p3_asm_sentinel.l1", a0);
    cav_prof::span!(L2, "pr_p3_asm_sentinel.l2", a0, a1);
    cav_prof::span!("pr_p3_asm_sentinel.def", a0);
    cav_prof::count!("pr_p3_asm_sentinel.work", d);
    cav_prof::count!(work, "pr_p3_asm_sentinel.ework", d);
    cav_prof::count!(state, "state.pr_p3_asm_sentinel", d);
    cav_prof::gauge!("pr_p3_asm_sentinel.gauge", s);
    cav_prof::tag!("pr_p3_asm_sentinel.tag", "val");
    cav_prof::begin_frame();
    cav_prof::end_frame();
    a0
}

#[inline(never)]
pub fn probe_nonempty_control_7401(a0: u32, _a1: u32, _d: u64, _s: f64) -> u32 {
    a0.wrapping_mul(3).wrapping_add(1)
}
"#,
        )
        .unwrap();

        let extern_arg = format!("cav_prof={}", rlib_path.display());
        let out_asm = std::process::Command::new(&rustc)
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "-C",
                "opt-level=3",
                "--emit",
                "asm",
                "--extern",
                &extern_arg,
                "-o",
            ])
            .arg(&asm_path)
            .arg(&probe_src)
            .output()
            .expect("invoke rustc --emit asm on PR-P3 probe");
        assert!(
            out_asm.status.success(),
            "rustc --emit asm failed: {}",
            String::from_utf8_lossy(&out_asm.stderr)
        );

        let asm = std::fs::read_to_string(&asm_path).expect("read emitted assembly");
        let _ = std::fs::remove_dir_all(&tmp);

        let empty_insts = extract_asm_instructions(&asm, "probe_empty_control_7401");
        let macro_insts = extract_asm_instructions(&asm, "probe_all_macros_7401");
        let nonempty_insts = extract_asm_instructions(&asm, "probe_nonempty_control_7401");

        assert!(!empty_insts.is_empty(), "failed to parse empty probe instructions from asm:\n{asm}");
        assert_eq!(
            macro_insts, empty_insts,
            "PR-P3 failed: macro probe instructions {macro_insts:?} != empty function {empty_insts:?}"
        );
        // Control arm: a 1-operation arithmetic body produces distinct instructions.
        assert_ne!(
            nonempty_insts, empty_insts,
            "control arm failed: non-empty probe {nonempty_insts:?} matched empty {empty_insts:?}"
        );
        let prof_state_sym = format!("{}_{}", std::hint::black_box("PROF"), std::hint::black_box("STATE"));
        for forbidden in [
            prof_state_sym.as_str(),
            "enter_span",
            "record_count",
            "record_gauge",
            "record_tag",
            "pr_p3_asm_sentinel",
        ] {
            assert!(!asm.contains(forbidden), "PR-P3 failed: `{forbidden}` appeared in no-prof assembly");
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
        use std::sync::{Mutex, PoisonError, mpsc};
        use web_time::Instant;

        use crate::histogram::Histogram;
        use crate::overhead::{
            ArithmeticBound, BASELINE_FLYTHROUGH_P50_NS, BOUND_COUNTERS_SHARE, BOUND_DETAIL_SHARE,
            BOUND_OFF_SHARE, BOUND_SPANS_SHARE, BOUND_TEXT_GROWTH, BUDGET_L1_SPANS_PER_FRAME,
            MAX_SITES_PER_FRAME, PairedVerdict, TextGrowthBound, evaluate_paired_runs,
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

            // 1. State::Off records nothing — including `begin_frame()` / `end_frame()`.
            with_state(State::Off, || {
                begin_frame();
                super::probe_all_macros(1, 2, 10, 5.0);
                end_frame();
            });
            let off_snap = snapshot();
            assert_eq!(off_snap.sites_executed, 0);
            assert_eq!(off_snap.total_frames, 0, "begin_frame/end_frame must short-circuit when State::Off");
            assert!(off_snap.frames.is_empty() && off_snap.spans.is_empty() && off_snap.counters.is_empty());

            // 2. State::Counters records counters, gauges (fractional, negative, small integers,
            // ring wrap), tags, and frames, while skipping spans.
            reset();
            with_state(State::Counters, || {
                begin_frame();
                crate::span!(L0, "skipped.l0");
                crate::span!(L1, "skipped.l1");
                crate::count!("work.items", 7);
                crate::count!("work.items", 5);
                crate::count!("state.hits", 3);
                crate::gauge!("stream.queue", 14.0);
                crate::gauge!("stream.queue", 28.0);
                for _ in 0..100 {
                    crate::gauge!("read.share", 0.35);
                    crate::gauge!("stream.pending", 70.0);
                }
                for k in -100..=-1i32 {
                    crate::gauge!("signed.offset", f64::from(k));
                }
                // Non-finite samples must not corrupt min/max/percentiles.
                crate::gauge!("signed.offset", f64::NAN);
                crate::gauge!("signed.offset", f64::INFINITY);
                for i in 0..(GAUGE_SAMPLE_CAP + 300) {
                    crate::gauge!("wrapped.gauge", i as f64);
                }
                crate::tag!("scene", "town");
                end_frame();
            });
            let cnt_snap = snapshot();
            assert_eq!(cnt_snap.total_frames, 1, "control: State::Counters records frames");
            assert!(cnt_snap.spans.is_empty(), "Counters mode must record no spans");
            assert_eq!(cnt_snap.tags.get("scene").map(String::as_str), Some("town"));
            let w = cnt_snap.counters.iter().find(|c| c.name == "work.items").unwrap();
            assert_eq!((w.class, w.value, w.adds), (CounterClass::Work, 12, 2));
            let st = cnt_snap.counters.iter().find(|c| c.name == "state.hits").unwrap();
            assert_eq!((st.class, st.value, st.adds), (CounterClass::State, 3, 1));

            let g = cnt_snap.gauges.iter().find(|g| g.name == "stream.queue").unwrap();
            assert_eq!((g.count, g.min, g.p50, g.p99, g.max, g.last), (2, 14.0, 14.0, 28.0, 28.0, 28.0));
            assert_eq!(g.series, vec![14.0, 28.0]);

            let share = cnt_snap.gauges.iter().find(|g| g.name == "read.share").unwrap();
            assert_eq!((share.count, share.p50, share.p99), (100, 0.35, 0.35));

            let pending = cnt_snap.gauges.iter().find(|g| g.name == "stream.pending").unwrap();
            assert_eq!((pending.count, pending.p50, pending.p99), (100, 70.0, 70.0));

            let signed = cnt_snap.gauges.iter().find(|g| g.name == "signed.offset").unwrap();
            assert_eq!(
                (signed.count, signed.min, signed.p50, signed.p99, signed.max),
                (100, -100.0, -51.0, -2.0, -1.0)
            );

            let wrapped = cnt_snap.gauges.iter().find(|g| g.name == "wrapped.gauge").unwrap();
            assert_eq!(wrapped.count, (GAUGE_SAMPLE_CAP + 300) as u64);
            assert_eq!(wrapped.series.len(), GAUGE_SAMPLE_CAP);
            assert_eq!(wrapped.series[0], 300.0);
            assert_eq!(*wrapped.series.last().unwrap(), (GAUGE_SAMPLE_CAP + 299) as f64);

            // Control arm: passing unscaled `round() as u64` into the nanosecond `Histogram`
            // (`MIN_FINE_EXP = 10`) collapses `0.35` and `-51.0` to `0` and quantises `[70, 70, 250]`
            // to the `[64, 256)` coarse bucket midpoint `128` instead of `70.0`.
            let mut wrong_hist = Histogram::new();
            wrong_hist.record(0.35_f64.round() as u64);
            assert_eq!(wrong_hist.percentile(0.50), 0);
            let mut wrong_70 = Histogram::new();
            wrong_70.record(70);
            wrong_70.record(70);
            wrong_70.record(250);
            assert_eq!(wrong_70.percentile(0.50), 128);
            assert_ne!(wrong_70.percentile(0.50) as f64, pending.p50);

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

        fn recurse_nested_spans(cur: usize, target: usize) {
            if cur >= target {
                return;
            }
            if cur == 0 {
                crate::span!(L1, "deep.root");
                recurse_nested_spans(cur + 1, target);
            } else if cur == MAX_SPAN_DEPTH - 1 {
                crate::span!(L1, "deep.boundary_63");
                spin_us(15);
                recurse_nested_spans(cur + 1, target);
            } else if cur >= MAX_SPAN_DEPTH {
                crate::span!(L1, "deep.overflow_ignored", cur as u32);
                recurse_nested_spans(cur + 1, target);
            } else {
                crate::span!(L1, "deep.middle", cur as u32);
                recurse_nested_spans(cur + 1, target);
            }
        }

        #[test]
        fn deep_span_nesting_open_span_reset_and_cross_thread_epoch() {
            let _lock = TEST_MUTEX.lock().unwrap_or_else(PoisonError::into_inner);

            // 1. Nesting past `MAX_SPAN_DEPTH` (72 > 64) skips spans at depth >= 64 without
            // overwriting slot 63 (`deep.boundary_63`), corrupting self-time, or stranding depth.
            reset();
            with_state(State::Spans, || {
                begin_frame();
                recurse_nested_spans(0, 72);
                {
                    crate::span!(L1, "deep.after_unwind");
                }
                end_frame();
            });
            let deep_snap = snapshot();
            let root = deep_snap.spans.iter().find(|s| s.meta.name == "deep.root").unwrap();
            let mid = deep_snap.spans.iter().find(|s| s.meta.name == "deep.middle").unwrap();
            let b63 = deep_snap.spans.iter().find(|s| s.meta.name == "deep.boundary_63").unwrap();
            let after = deep_snap.spans.iter().find(|s| s.meta.name == "deep.after_unwind").unwrap();
            assert_eq!(root.count, 1);
            assert_eq!(mid.count, (MAX_SPAN_DEPTH - 2) as u64, "depths 1..=62 recorded cleanly");
            assert_eq!(b63.count, 1, "slot 63 must not be overwritten by depth >= 64");
            assert_eq!(b63.self_ns, b63.total_ns, "boundary depth 63 has no tracked children");
            assert!(
                !deep_snap.spans.iter().any(|s| s.meta.name == "deep.overflow_ignored"),
                "depths 64..71 must be skipped rather than clobbering slot 63"
            );
            assert_eq!(deep_snap.sites_executed, 73, "all 72 recursive + 1 after_unwind sites counted");
            let after_rec = deep_snap.frames[0]
                .spans
                .iter()
                .find(|r| r.callsite == after.id)
                .expect("after_unwind in frame ring");
            assert_eq!(after_rec.depth, 0, "FAST_DEPTH returned cleanly to 0 after 72-deep unwind");

            // Control arm: clamping `depth.min(63)` onto a 64-slot array overwrites slot 63 with
            // the overflow callsite (`71` instead of `63`).
            let mut clamped_slots = [0usize; MAX_SPAN_DEPTH];
            for d in 0..72usize {
                clamped_slots[d.min(MAX_SPAN_DEPTH - 1)] = d;
            }
            assert_eq!(clamped_slots[MAX_SPAN_DEPTH - 1], 71);

            // 2. Calling `reset()` inside an open outer span discards the pre-reset outer guard on
            // drop while preserving inner spans opened after `reset()` at depth 0.
            reset();
            set_state(State::Spans);
            {
                crate::span!(L1, "reset.outer_before");
                crate::count!("reset.stale_count", 99);
                reset();
                begin_frame();
                {
                    crate::span!(L1, "reset.inner_after");
                    crate::count!("reset.fresh_count", 5);
                }
                end_frame();
            }
            flush_current_thread();
            set_state(State::Off);
            let inner_snap = snapshot();
            assert!(
                !inner_snap.spans.iter().any(|s| s.meta.name == "reset.outer_before"),
                "pre-reset outer span guard must be ignored on drop"
            );
            assert!(
                !inner_snap.counters.iter().any(|c| c.name == "reset.stale_count"),
                "pre-reset counter must be cleared"
            );
            let fresh_span = inner_snap.spans.iter().find(|s| s.meta.name == "reset.inner_after").unwrap();
            assert_eq!(fresh_span.count, 1);
            assert_eq!(inner_snap.frames[0].spans[0].depth, 0, "post-reset inner span starts at depth 0");
            let fresh_cnt = inner_snap.counters.iter().find(|c| c.name == "reset.fresh_count").unwrap();
            assert_eq!(fresh_cnt.value, 5);

            // 3. Cross-thread `RESET_EPOCH`: persistent worker threads holding unflushed pre-reset
            // spans/counters/gauges discard them across `reset()`, and `AdoptGuard` flushes even if
            // profiling was `State::Off` when `adopt()` entered and turned on mid-step.
            reset();
            set_state(State::Spans);
            let (ready_tx, ready_rx) = mpsc::channel();
            let (go_a_tx, go_a_rx) = mpsc::channel();
            let (go_b_tx, go_b_rx) = mpsc::channel();

            // Worker A: records pre-reset data, waits for `reset()`, then records post-reset data.
            let worker_a = std::thread::spawn(move || {
                crate::span!(L1, "epoch.stale_worker_a");
                crate::count!("epoch.work", 100);
                crate::gauge!("epoch.gauge", 999.0);
                ready_tx.send(()).unwrap();
                go_a_rx.recv().unwrap();
                crate::count!("epoch.work", 7);
                flush_current_thread();
            });

            // Worker B: records pre-reset data, waits for `reset()`, then exits/flushes without
            // recording anything in the new epoch.
            let (ready_b_tx, ready_b_rx) = mpsc::channel();
            let worker_b = std::thread::spawn(move || {
                {
                    crate::span!(L1, "epoch.stale_worker_b");
                    crate::count!("epoch.work", 200);
                }
                ready_b_tx.send(()).unwrap();
                go_b_rx.recv().unwrap();
            });

            ready_rx.recv().unwrap();
            ready_b_rx.recv().unwrap();

            // Control arm before `reset()`: a worker that flushes within the SAME epoch contributes
            // its buffered count cleanly (`50`).
            std::thread::spawn(|| {
                crate::count!("epoch.work", 50);
            })
            .join()
            .unwrap();
            assert_eq!(
                snapshot().counters.iter().find(|c| c.name == "epoch.work").unwrap().value,
                50,
                "control: same-epoch worker flush lands in snapshot"
            );

            // Now `reset()` bumps `RESET_EPOCH`; wake both persistent workers.
            reset();
            go_a_tx.send(()).unwrap();
            go_b_tx.send(()).unwrap();
            worker_a.join().unwrap();
            worker_b.join().unwrap();
            set_state(State::Off);

            let epoch_snap = snapshot();
            let epoch_work = epoch_snap.counters.iter().find(|c| c.name == "epoch.work").unwrap();
            assert_eq!(
                epoch_work.value, 7,
                "stale pre-reset worker counts (100 + 200) must not leak into post-reset session"
            );
            assert!(
                !epoch_snap.spans.iter().any(|s| s.meta.name.starts_with("epoch.stale_worker")),
                "stale pre-reset worker spans must be discarded"
            );
            assert!(
                !epoch_snap.gauges.iter().any(|g| g.name == "epoch.gauge"),
                "stale pre-reset worker gauges must be discarded"
            );

            // Live `set_state` mid-`adopt`: worker enters `adopt` while `State::Off`, profiling
            // turns on mid-step, and `AdoptGuard::drop` flushes immediately without thread exit.
            reset();
            set_state(State::Off);
            let (entered_tx, entered_rx) = mpsc::channel();
            let (turned_on_tx, turned_on_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let (quit_tx, quit_rx) = mpsc::channel();
            let persistent = std::thread::spawn(move || {
                {
                    let _guard = adopt(Context::default());
                    entered_tx.send(()).unwrap();
                    turned_on_rx.recv().unwrap();
                    crate::count!("adopt.live_mid_step", 13);
                }
                done_tx.send(()).unwrap();
                // Stay alive until after the main thread inspects `snapshot()`!
                quit_rx.recv().unwrap();
            });
            entered_rx.recv().unwrap();
            set_state(State::Counters);
            turned_on_tx.send(()).unwrap();
            done_rx.recv().unwrap();
            set_state(State::Off);

            let live_snap = snapshot();
            assert_eq!(
                live_snap.counters.iter().find(|c| c.name == "adopt.live_mid_step").map(|c| c.value),
                Some(13),
                "AdoptGuard::drop must flush data even if profiling was Off when adopt() entered"
            );
            quit_tx.send(()).unwrap();
            persistent.join().unwrap();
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
            let strict_wall_clock = std::env::var("CAV_PERF_STRICT").as_deref() == Ok("1");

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

            // 2. Interleaved paired microbenchmarks. Recorded (not hard-gated) inside parallel
            // `cargo xtask quick` unless `CAV_PERF_STRICT=1` is set (`docs/research/profiler.md` §9);
            // `measure_pr_p2_on_pc` hard-asserts all four on a quiet machine.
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
            assert!(
                p2a.share.is_finite()
                    && p2b.share.is_finite()
                    && p2c.share.is_finite()
                    && p2d.share.is_finite()
            );
            if strict_wall_clock {
                assert!(p2a.pass, "PR-P2a failed: bare={bare_ns:.2} off={off_ns:.2} {p2a:?}");
                assert!(p2b.pass, "PR-P2b failed: bare={bare_ns:.2} cnt={cnt_ns:.2} {p2b:?}");
                assert!(p2c.pass, "PR-P2c failed: bare={bare_ns:.2} span={span_ns:.2} {p2c:?}");
                assert!(p2d.pass, "PR-P2d failed: bare={bare_ns:.2} span={span_ns:.2} {p2d:?}");
            } else if !(p2a.pass && p2b.pass && p2c.pass && p2d.pass) {
                eprintln!(
                    "cav-prof quick note (parallel load; set CAV_PERF_STRICT=1 to gate): \
                     p2a={:.3}% p2b={:.3}% p2c={:.3}% p2d={:.3}% (bare={bare_ns:.2} off={off_ns:.2} cnt={cnt_ns:.2} span={span_ns:.2})",
                    p2a.share * 100.0,
                    p2b.share * 100.0,
                    p2c.share * 100.0,
                    p2d.share * 100.0,
                );
            }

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
            assert!(!matches!(v_p2e, PairedVerdict::Invalid));
            if strict_wall_clock {
                assert!(!v_p2e.fails_pr_p2e(), "PR-P2e failed unexpectedly: {v_p2e:?}");
            } else if v_p2e.fails_pr_p2e() {
                eprintln!("cav-prof quick note (parallel load; set CAV_PERF_STRICT=1 to gate): {v_p2e:?}");
            }

            // 5a. Deterministic PR-P2e control on 4,400 us vs 5,000 us (+600 us = 300 * 2 us)
            // pairs with realistic ~2% jitter: always ConfidentlyOver.
            let synth_ctrl_pairs: Vec<(f64, f64)> = (0..12usize)
                .map(|i| {
                    let jitter = [
                        -0.018, 0.014, -0.009, 0.021, -0.012, 0.007, 0.019, -0.016, 0.005, -0.022, 0.011,
                        -0.006,
                    ][i];
                    let off = 4_400_000.0 * (1.0 + jitter);
                    let on = 5_000_000.0 * (1.0 - 0.5 * jitter);
                    (off, on)
                })
                .collect();
            let v_synth_ctrl = evaluate_paired_runs(&synth_ctrl_pairs, BOUND_SPANS_SHARE);
            assert!(
                v_synth_ctrl.fails_pr_p2e(),
                "deterministic PR-P2e +600 us control must be ConfidentlyOver: {v_synth_ctrl:?}"
            );

            // 5b. Live wall-clock PR-P2e control: must NEVER claim `Within` or `Invalid`, and
            // must be `ConfidentlyOver` whenever `CAV_PERF_STRICT=1` or host noise `mde <= 0.10`.
            let mut ctrl_pairs = Vec::with_capacity(20);
            let sample_ctrl_pair = |p: usize| {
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
                if p.is_multiple_of(2) {
                    (run_off(), run_planted())
                } else {
                    let b = run_planted();
                    (run_off(), b)
                }
            };
            for p in 0..12usize {
                ctrl_pairs.push(sample_ctrl_pair(p));
            }
            let mut v_p2e_ctrl = evaluate_paired_runs(&ctrl_pairs, BOUND_SPANS_SHARE);
            while matches!(v_p2e_ctrl, PairedVerdict::Unresolved { .. }) && ctrl_pairs.len() < 20 {
                let p = ctrl_pairs.len();
                ctrl_pairs.push(sample_ctrl_pair(p));
                v_p2e_ctrl = evaluate_paired_runs(&ctrl_pairs, BOUND_SPANS_SHARE);
            }
            if matches!(v_p2e_ctrl, PairedVerdict::Unresolved { .. }) && !strict_wall_clock {
                ctrl_pairs.clear();
                for p in 0..20usize {
                    ctrl_pairs.push(sample_ctrl_pair(p));
                }
                v_p2e_ctrl = evaluate_paired_runs(&ctrl_pairs, BOUND_SPANS_SHARE);
            }
            assert!(
                !matches!(v_p2e_ctrl, PairedVerdict::Within { .. } | PairedVerdict::Invalid),
                "PR-P2e control (2 us spin * 300 spans) must never pass Within: {v_p2e_ctrl:?}"
            );
            let ctrl_mde = match v_p2e_ctrl {
                PairedVerdict::ConfidentlyOver { mde, .. }
                | PairedVerdict::Unresolved { mde, .. }
                | PairedVerdict::Within { mde, .. } => mde,
                PairedVerdict::Invalid => f64::INFINITY,
            };
            if strict_wall_clock || ctrl_mde <= 0.10 {
                assert!(
                    v_p2e_ctrl.fails_pr_p2e(),
                    "PR-P2e control (2 us spin * 300 spans) must be ConfidentlyOver: {v_p2e_ctrl:?}"
                );
            } else if !v_p2e_ctrl.fails_pr_p2e() {
                eprintln!(
                    "cav-prof quick note (parallel load mde={:.1}% > 10%; set CAV_PERF_STRICT=1 on quiet host): {v_p2e_ctrl:?}",
                    ctrl_mde * 100.0
                );
            }
        }

        fn built_executable_from_cargo_json(stdout: &str) -> Option<std::path::PathBuf> {
            for line in stdout.lines().rev() {
                if !line.contains("\"compiler-artifact\"") {
                    continue;
                }
                if let Some((_, rest)) = line.split_once("\"executable\":\"")
                    && let Some((escaped, _)) = rest.split_once('"')
                {
                    let unescaped = escaped.replace("\\\\", "\\");
                    return Some(std::path::PathBuf::from(unescaped));
                }
            }
            None
        }

        /// End-to-end `PR-P3` & `PR-P2a` `.text <= +2.0 %` verification (`cargo xtask slow`):
        /// 1. `cargo test -p cav-prof --no-default-features` compiles and passes;
        /// 2. `cargo check -p cav-app --no-default-features` compiles cleanly without `prof`;
        /// 3. Release `cav` with `--no-default-features` contains zero `PROF_STATE` or instrumented
        ///    callsite strings (with default-`prof` `cav` as the positive control arm);
        /// 4. Release `.text` growth `(text_on - text_off) / text_off <= BOUND_TEXT_GROWTH` (+2.0 %),
        ///    with a +5.0 % synthetic growth failing `TextGrowthBound` as control.
        #[test]
        fn slow_no_default_features_strips_symbols_and_keeps_text_growth_within_bound() {
            let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .and_then(std::path::Path::parent)
                .expect("crates/cav-prof is two levels under workspace root");
            let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());

            let test_off = std::process::Command::new(&cargo)
                .current_dir(workspace_root)
                .args(["test", "-p", "cav-prof", "--no-default-features", "--locked", "--offline", "--quiet"])
                .output()
                .expect("run cargo test -p cav-prof --no-default-features");
            assert!(
                test_off.status.success(),
                "cav-prof --no-default-features test failed:\n{}",
                String::from_utf8_lossy(&test_off.stderr)
            );

            let check_app_off = std::process::Command::new(&cargo)
                .current_dir(workspace_root)
                .args(["check", "-p", "cav-app", "--no-default-features", "--locked", "--offline", "--quiet"])
                .output()
                .expect("run cargo check -p cav-app --no-default-features");
            assert!(
                check_app_off.status.success(),
                "cav-app --no-default-features check failed:\n{}",
                String::from_utf8_lossy(&check_app_off.stderr)
            );

            let build_off = std::process::Command::new(&cargo)
                .current_dir(workspace_root)
                .args([
                    "build",
                    "--release",
                    "-p",
                    "cav",
                    "--bin",
                    "cav",
                    "--no-default-features",
                    "--locked",
                    "--offline",
                    "--message-format=json",
                ])
                .output()
                .expect("build cav --release --no-default-features");
            assert!(
                build_off.status.success(),
                "cav --release --no-default-features failed:\n{}",
                String::from_utf8_lossy(&build_off.stderr)
            );
            let exe_off = built_executable_from_cargo_json(&String::from_utf8_lossy(&build_off.stdout))
                .expect("locate cav --no-default-features executable");
            let off_bytes = std::fs::read(&exe_off).expect("read cav --no-default-features binary");

            let build_on = std::process::Command::new(&cargo)
                .current_dir(workspace_root)
                .args([
                    "build",
                    "--release",
                    "-p",
                    "cav",
                    "--bin",
                    "cav",
                    "--locked",
                    "--offline",
                    "--message-format=json",
                ])
                .output()
                .expect("build cav --release (default prof)");
            assert!(
                build_on.status.success(),
                "cav --release (default prof) failed:\n{}",
                String::from_utf8_lossy(&build_on.stderr)
            );
            let exe_on = built_executable_from_cargo_json(&String::from_utf8_lossy(&build_on.stdout))
                .expect("locate cav default-prof executable");
            let on_bytes = std::fs::read(&exe_on).expect("read cav default-prof binary");

            assert!(
                !super::contains_subslice(&off_bytes, b"PROF_STATE"),
                "PR-P3 failed: PROF_STATE present in cav --no-default-features"
            );
            for site in [
                &b"read.tower"[..],
                &b"read.leaf_block"[..],
                &b"read.leaves_read"[..],
                &b"read.kernel_calls"[..],
                // Names that were once left behind as data (the MCP schema example, the debug table).
                &b"read.setup"[..],
                &b"stream.made"[..],
                &b"gauge.store_bytes"[..],
                &b"world.chunks_made"[..],
            ] {
                let label = std::str::from_utf8(site).unwrap();
                assert!(
                    !super::contains_subslice(&off_bytes, site),
                    "PR-P3 failed: callsite `{label}` present in cav --no-default-features"
                );
                assert!(
                    super::contains_subslice(&on_bytes, site),
                    "PR-P3 control failed: callsite `{label}` missing from default-prof cav"
                );
            }

            if cfg!(windows) {
                let text_off = pe_text_section_bytes(&off_bytes).expect("cav --no-default-features is PE32+");
                let text_on = pe_text_section_bytes(&on_bytes).expect("cav default-prof is PE32+");
                let growth = TextGrowthBound::evaluate(text_off, text_on, BOUND_TEXT_GROWTH);
                assert!(growth.pass, "PR-P2a .text growth exceeded +2.0%: {growth:?}");
                let over_ctrl =
                    TextGrowthBound::evaluate(text_off, text_off + text_off / 20, BOUND_TEXT_GROWTH);
                assert!(!over_ctrl.pass, "control (+5% .text growth) must fail BOUND_TEXT_GROWTH");
            }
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
                if p.is_multiple_of(2) {
                    pairs.push((off_run(), on_run()));
                } else {
                    let b = on_run();
                    pairs.push((off_run(), b));
                }
            }
            let v_p2e = evaluate_paired_runs(&pairs, BOUND_SPANS_SHARE);
            println!("PR-P2e (12 pairs, 4.4ms + 300 spans): {v_p2e:?} fails={}", v_p2e.fails_pr_p2e());

            assert!(p2a.pass, "PR-P2a failed: {p2a:?}");
            assert!(p2b.pass, "PR-P2b failed: {p2b:?}");
            assert!(p2c.pass, "PR-P2c failed: {p2c:?}");
            assert!(p2d.pass, "PR-P2d failed: {p2d:?}");
            assert!(!p2a_ctrl.pass, "PR-P2a 200 ns control must fail: {p2a_ctrl:?}");
            assert!(!p2c_ctrl.pass, "PR-P2c 2 us control must fail: {p2c_ctrl:?}");
            assert!(!v_p2e.fails_pr_p2e(), "PR-P2e failed: {v_p2e:?}");
        }
    }
}
