//! The optional live back-end of the profiler (`TASK-S25-44`, `docs/research/profiler.md` §6.5).
//!
//! Everything the facade records can also be streamed, as it happens, to a viewer on the dev PC:
//! spans become zones, counters and gauges become plots (one point a frame), GPU scopes become GPU
//! zones and allocations become the viewer's memory view. The back-end is the free, open-source
//! Tracy; it is built only with the Cargo feature `tracy` (it needs a C++ compiler), is absent from
//! the crate graph without it, and **nothing outside this module names it**: the engine calls the
//! same macros as ever, and the binaries that want the allocator ask for [`Allocator`].
//!
//! ## Cost
//! With the feature on and no viewer connected a span is the facade's own cost plus one branch in
//! Tracy's client (it is built with `ondemand`: nothing is recorded or queued until a viewer
//! connects, so a run nobody watches does not fill memory). The bound is written in
//! `docs/slices/S25.md` §7 under `TASK-S25-44` and checked by `tests/live_cost.rs`.
//!
//! ## What is placed where
//! Zones are begun *after* the facade has taken its own start time and ended *before* its end time
//! is taken, so the viewer's cost is outside the intervals the summary and the trace report.
//! A zone's name is the span's name; its source file and line are the macro's call site; its
//! function is the enclosing function's path.
//!
//! ## Units and frames
//! GPU scopes are given as milliseconds of the GPU's clock from the start of their frame
//! ([`GpuScope::start_ms`], [`GpuScope::ms`]) and the frame's start as nanoseconds on the facade's
//! own clock ([`crate::now_ns`]), which is how the renderer places the frame against the CPU
//! (`cav-render`'s `Alignment`). Without the feature every function here is a no-op.

use std::sync::atomic::{AtomicBool, Ordering};

/// Whether this build has a live back-end compiled in (the Cargo feature `tracy`).
pub const AVAILABLE: bool = cfg!(feature = "tracy");

/// The switch the facade's hooks read: set by [`set_enabled`], never set without the feature.
static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether the live back-end is compiled in **and** switched on ([`set_enabled`]).
#[inline(always)]
#[must_use]
pub fn enabled() -> bool {
    AVAILABLE && ENABLED.load(Ordering::Relaxed)
}

/// Switches the live stream on or off and returns whether it is now on (`false` always, without
/// the feature). Spans still need the facade's state to record them (`State::Spans` or above): the
/// stream mirrors what the facade records, it does not record on its own.
pub fn set_enabled(on: bool) -> bool {
    let on = on && AVAILABLE;
    ENABLED.store(on, Ordering::Relaxed);
    on
}

/// The environment variable that turns the live stream on for a binary that has no flag of its own
/// (`cav`, `cav-app`): `CAV_TRACY=1`.
pub const ENV_SWITCH: &str = "CAV_TRACY";

/// Switches the stream on when [`ENV_SWITCH`] is `1`, and makes the facade record spans if it was
/// off (a person who wants the viewer wants the spans; recording changes no engine value, see
/// `docs/research/profiler.md` §2.6). Returns whether the stream is now on. Call it first in
/// `main`, before threads are named, so their names reach the viewer.
pub fn init_from_env() -> bool {
    if std::env::var_os(ENV_SWITCH).is_none_or(|v| v != "1") {
        return false;
    }
    let on = set_enabled(true);
    if on && crate::state() == crate::State::Off {
        crate::set_state(crate::State::Spans);
    }
    on
}

/// Whether a viewer is connected right now (`false` without the feature).
#[must_use]
pub fn connected() -> bool {
    #[cfg(feature = "tracy")]
    {
        tracy_client::Client::is_connected()
    }
    #[cfg(not(feature = "tracy"))]
    {
        false
    }
}

// ============================================================================
// The allocator
// ============================================================================

/// A global allocator that also reports every allocation and free to the viewer's memory view:
/// `A` itself without the feature, so a binary names one type either way.
///
/// ```ignore
/// #[global_allocator]
/// static ALLOCATOR: cav_prof::live::Allocator<std::alloc::System> =
///     cav_prof::live::allocator(std::alloc::System);
/// ```
#[cfg(feature = "tracy")]
pub type Allocator<A> = tracy_client::ProfiledAllocator<A>;
/// A global allocator that also reports every allocation and free to the viewer's memory view:
/// `A` itself without the feature, so a binary names one type either way.
#[cfg(not(feature = "tracy"))]
pub type Allocator<A> = A;

/// Wraps `inner` as an [`Allocator`] (no call stacks are collected: they cost a lot a call).
#[must_use]
pub const fn allocator<A>(inner: A) -> Allocator<A> {
    #[cfg(feature = "tracy")]
    {
        tracy_client::ProfiledAllocator::new(inner, 0)
    }
    #[cfg(not(feature = "tracy"))]
    {
        inner
    }
}

// ============================================================================
// GPU scopes
// ============================================================================

/// One GPU scope of a frame, as the renderer's timer reads it back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuScope {
    /// The scope's name (`gpu.scene`, `gpu.scene.bricks`).
    pub name: &'static str,
    /// Milliseconds of the GPU's clock from the start of the frame to the scope's start.
    pub start_ms: f64,
    /// Milliseconds of the GPU's clock the scope lasts.
    pub ms: f64,
}

/// Whether a [`ZoneEvent`] opens or closes its scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZoneEdge {
    /// The zone opens.
    Begin,
    /// The zone closes.
    End,
}

/// One edge of the properly nested stream of GPU zones [`plan_gpu_zones`] makes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZoneEvent {
    /// Index into the scopes given.
    pub scope: usize,
    /// Open or close.
    pub edge: ZoneEdge,
    /// Milliseconds of the GPU's clock from the start of the frame at which the edge happens
    /// (a scope's end is clamped to its parent's, so a child never outlives it).
    pub at_ms: f64,
}

/// Orders `scopes` as the properly nested stream of begin and end edges a viewer's GPU timeline
/// needs (it builds its stack from the order the edges arrive in, and takes their times later).
///
/// Scopes are opened by start time, longer first at a tie, and a scope that would end after the
/// scope it opens inside is clamped to end with it. Scopes with a non-finite or negative start or
/// length are left out. Pure: no viewer is involved, so it is tested everywhere.
#[must_use]
pub fn plan_gpu_zones(scopes: &[GpuScope]) -> Vec<ZoneEvent> {
    let mut order: Vec<usize> = (0..scopes.len())
        .filter(|&i| {
            let s = &scopes[i];
            s.start_ms.is_finite() && s.ms.is_finite() && s.start_ms >= 0.0 && s.ms >= 0.0
        })
        .collect();
    let end_of = |i: usize| scopes[i].start_ms + scopes[i].ms;
    order.sort_by(|&a, &b| {
        scopes[a]
            .start_ms
            .total_cmp(&scopes[b].start_ms)
            .then(end_of(b).total_cmp(&end_of(a)))
            .then(a.cmp(&b))
    });
    let mut events = Vec::with_capacity(order.len() * 2);
    // Open scopes, innermost last, with the end each will really have.
    let mut stack: Vec<(usize, f64)> = Vec::new();
    for i in order {
        let start = scopes[i].start_ms;
        while let Some(&(top, top_end)) = stack.last() {
            if top_end > start {
                break;
            }
            events.push(ZoneEvent { scope: top, edge: ZoneEdge::End, at_ms: top_end });
            stack.pop();
        }
        let end = match stack.last() {
            Some(&(_, parent_end)) => end_of(i).min(parent_end),
            None => end_of(i),
        };
        events.push(ZoneEvent { scope: i, edge: ZoneEdge::Begin, at_ms: start });
        stack.push((i, end));
    }
    while let Some((top, top_end)) = stack.pop() {
        events.push(ZoneEvent { scope: top, edge: ZoneEdge::End, at_ms: top_end });
    }
    events
}

/// Sends one frame's GPU scopes to the viewer's GPU timeline.
///
/// `frame_start_ns` is where the frame's GPU work starts on the facade's clock ([`crate::now_ns`]);
/// the first call fixes the GPU timeline's origin (tick 0) at the facade's clock now, and a frame
/// that starts before that origin is skipped. A no-op unless [`enabled`]. Returns the number of
/// zones sent.
pub fn gpu_frame(frame_start_ns: u64, scopes: &[GpuScope]) -> usize {
    if !enabled() {
        return 0;
    }
    #[cfg(feature = "tracy")]
    {
        backend::gpu_frame(frame_start_ns, scopes)
    }
    #[cfg(not(feature = "tracy"))]
    {
        let _ = (frame_start_ns, scopes);
        0
    }
}

/// The work a counter did since the last frame mark: `total` minus `last`, or the whole of `total`
/// when it is below `last` (the facade was reset in between, and the totals started again).
#[must_use]
pub const fn counter_delta(last: u64, total: u64) -> u64 {
    if total < last { total } else { total - last }
}

/// How many zones the calling thread has open in the viewer (0 without the feature, or while the
/// stream is off): the facade's span stack as the viewer has it. For tests.
#[doc(hidden)]
#[must_use]
pub fn open_zones_on_this_thread() -> usize {
    #[cfg(feature = "tracy")]
    {
        backend::open_zones()
    }
    #[cfg(not(feature = "tracy"))]
    {
        0
    }
}

// ============================================================================
// Hooks the facade calls (crate-private)
// ============================================================================

/// What a callsite hands the facade so a zone can be begun without building anything unless the
/// stream is on: a function returning the callsite's static location. `()` without the feature.
#[cfg(feature = "tracy")]
pub type ZoneLoc = fn() -> &'static tracy_client::SpanLocation;
/// What a callsite hands the facade (nothing without the feature).
#[cfg(not(feature = "tracy"))]
pub type ZoneLoc = ();

/// Builds the [`ZoneLoc`] of a `span!` callsite from its literal name (`#[macro_export]`ed for the
/// facade's macros only).
#[cfg(feature = "tracy")]
#[doc(hidden)]
#[macro_export]
macro_rules! __zone_loc {
    ($name:literal) => {{
        fn loc() -> &'static $crate::__tracy::SpanLocation {
            $crate::__tracy::span_location!($name)
        }
        loc as $crate::live::ZoneLoc
    }};
}

/// Builds the [`ZoneLoc`] of a `span!` callsite (nothing without the feature).
#[cfg(not(feature = "tracy"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __zone_loc {
    ($name:literal) => {
        ()
    };
}

#[cfg(feature = "tracy")]
pub(crate) use backend::{frame_mark, plot_counter, plot_gauge, set_thread_name, zone_begin, zone_end};

#[cfg(feature = "tracy")]
mod backend {
    use std::cell::RefCell;
    use std::sync::{Mutex, OnceLock, PoisonError};

    use tracy_client::{Client, GpuContext, GpuContextType, PlotName};

    use super::{GpuScope, ZoneEdge, ZoneLoc, plan_gpu_zones};
    use crate::MAX_SPAN_DEPTH;

    thread_local! {
        /// The open zones of this thread, by span depth (the facade's own stack depth).
        static ZONES: RefCell<[Option<tracy_client::Span>; MAX_SPAN_DEPTH]> =
            const { RefCell::new([const { None }; MAX_SPAN_DEPTH]) };
    }

    /// Opens the zone of the span at `depth` on this thread.
    #[inline(always)]
    pub(crate) fn zone_begin(loc: ZoneLoc, depth: usize) {
        if !super::enabled() {
            return;
        }
        let Some(client) = Client::running() else { return };
        let zone = client.span(loc(), 0);
        let _ = ZONES.try_with(|z| {
            if let Ok(mut z) = z.try_borrow_mut() {
                z[depth] = Some(zone);
            }
        });
    }

    /// Closes the zone of the span at `depth` on this thread (a no-op if none was opened: the
    /// stream was switched on while the span was open).
    #[inline(always)]
    pub(crate) fn zone_end(depth: usize) {
        let _ = ZONES.try_with(|z| {
            if let Ok(mut z) = z.try_borrow_mut() {
                z[depth] = None;
            }
        });
    }

    /// The zones this thread has open.
    pub(super) fn open_zones() -> usize {
        ZONES
            .try_with(|z| z.try_borrow().map_or(0, |z| z.iter().filter(|s| s.is_some()).count()))
            .unwrap_or(0)
    }

    /// Names the calling thread in the viewer.
    pub(crate) fn set_thread_name(name: &str) {
        if super::enabled()
            && let Some(client) = Client::running()
        {
            client.set_thread_name(name);
        }
    }

    /// One plot's name (leaked once: a plot is for the life of the process) and the value it had
    /// at the previous frame mark, for counters (which are plotted as work a frame).
    struct Plot {
        name: PlotName,
        last: u64,
    }

    #[derive(Default)]
    struct Plots {
        counters: Vec<Option<Plot>>,
        gauges: Vec<Option<PlotName>>,
    }

    fn plots() -> std::sync::MutexGuard<'static, Plots> {
        static PLOTS: OnceLock<Mutex<Plots>> = OnceLock::new();
        PLOTS.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Plots counter number `index` (its running total `value`) as the work done since the last
    /// frame mark.
    pub(crate) fn plot_counter(index: usize, name: &str, value: u64) {
        let Some(client) = Client::running() else { return };
        let mut plots = plots();
        if plots.counters.len() <= index {
            plots.counters.resize_with(index + 1, || None);
        }
        let plot = plots.counters[index]
            .get_or_insert_with(|| Plot { name: PlotName::new_leak(name.to_owned()), last: 0 });
        client.plot(plot.name, super::counter_delta(plot.last, value) as f64);
        plot.last = value;
    }

    /// Plots gauge number `index`'s latest value.
    pub(crate) fn plot_gauge(index: usize, name: &str, value: f64) {
        let Some(client) = Client::running() else { return };
        let mut plots = plots();
        if plots.gauges.len() <= index {
            plots.gauges.resize_with(index + 1, || None);
        }
        let plot = *plots.gauges[index].get_or_insert_with(|| PlotName::new_leak(name.to_owned()));
        client.plot(plot, value);
    }

    /// Marks the end of a frame in the viewer.
    pub(crate) fn frame_mark() {
        if let Some(client) = Client::running() {
            client.frame_mark();
        }
    }

    /// The GPU timeline: one context, and the instant on the facade's clock its time 0 is.
    struct Gpu {
        context: GpuContext,
        origin_ns: u64,
    }

    pub(super) fn gpu_frame(frame_start_ns: u64, scopes: &[GpuScope]) -> usize {
        static GPU: OnceLock<Mutex<Option<Gpu>>> = OnceLock::new();
        let Some(client) = Client::running() else { return 0 };
        let mut guard = GPU.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(PoisonError::into_inner);
        if guard.is_none() {
            // Period 1: the timeline's ticks are nanoseconds; tick 0 is "now" on the facade's clock.
            let origin_ns = crate::now_ns();
            match client.new_gpu_context(Some("gpu"), GpuContextType::Invalid, 0, 1.0) {
                Ok(context) => *guard = Some(Gpu { context, origin_ns }),
                Err(_) => return 0,
            }
        }
        let Some(gpu) = guard.as_ref() else { return 0 };
        let Some(base) = frame_start_ns.checked_sub(gpu.origin_ns) else { return 0 };
        let ticks = |ms: f64| base as i64 + (ms * 1e6).round() as i64;
        let mut open: Vec<tracy_client::GpuSpan> = Vec::new();
        let mut sent = 0;
        for event in plan_gpu_zones(scopes) {
            match event.edge {
                ZoneEdge::Begin => {
                    let Ok(span) = gpu.context.span_alloc(scopes[event.scope].name, "gpu", "cav-render", 0)
                    else {
                        break;
                    };
                    span.upload_timestamp_start(ticks(event.at_ms));
                    open.push(span);
                }
                ZoneEdge::End => {
                    if let Some(mut span) = open.pop() {
                        span.end_zone();
                        span.upload_timestamp_end(ticks(event.at_ms));
                        sent += 1;
                    }
                }
            }
        }
        sent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(name: &'static str, start_ms: f64, ms: f64) -> GpuScope {
        GpuScope { name, start_ms, ms }
    }

    /// The stream as `+name` and `-name` at their times, to read a plan as a string.
    fn render(scopes: &[GpuScope], events: &[ZoneEvent]) -> String {
        events
            .iter()
            .map(|e| {
                let sign = if e.edge == ZoneEdge::Begin { '+' } else { '-' };
                format!("{sign}{}@{}", scopes[e.scope].name, e.at_ms)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn a_plan_is_properly_nested_whatever_order_the_scopes_come_in() {
        let scopes = [
            scope("bricks", 1.0, 2.0),
            scope("scene", 0.5, 4.0),
            scope("sky", 4.5, 1.0),
            scope("bricks.far", 2.0, 1.0),
        ];
        let plan = plan_gpu_zones(&scopes);
        assert_eq!(
            render(&scopes, &plan),
            "+scene@0.5 +bricks@1 +bricks.far@2 -bricks.far@3 -bricks@3 -scene@4.5 +sky@4.5 -sky@5.5"
        );
    }

    #[test]
    fn a_child_that_would_outlive_its_parent_is_clamped_to_it() {
        let scopes = [scope("parent", 0.0, 2.0), scope("child", 1.0, 5.0)];
        let plan = plan_gpu_zones(&scopes);
        assert_eq!(render(&scopes, &plan), "+parent@0 +child@1 -child@2 -parent@2");
    }

    #[test]
    fn scopes_that_cannot_be_placed_are_left_out_and_every_begin_has_an_end() {
        let scopes = [
            scope("ok", 0.0, 1.0),
            scope("nan", f64::NAN, 1.0),
            scope("neg", -1.0, 1.0),
            scope("inf", 0.0, f64::INFINITY),
        ];
        let plan = plan_gpu_zones(&scopes);
        assert_eq!(render(&scopes, &plan), "+ok@0 -ok@1");
        assert!(plan_gpu_zones(&[]).is_empty());
    }

    /// The control of the nesting tests: the order the scopes were recorded in is *not* a valid
    /// nesting (a pass recorded after its inner scope), so a plan that kept it would fail.
    #[test]
    fn the_recorded_order_alone_is_not_a_valid_nesting() {
        let scopes = [scope("inner", 1.0, 1.0), scope("pass", 0.0, 3.0)];
        let recorded: Vec<ZoneEvent> = (0..scopes.len())
            .flat_map(|i| {
                [
                    ZoneEvent { scope: i, edge: ZoneEdge::Begin, at_ms: scopes[i].start_ms },
                    ZoneEvent { scope: i, edge: ZoneEdge::End, at_ms: scopes[i].start_ms + scopes[i].ms },
                ]
            })
            .collect();
        assert!(!is_nested(&recorded), "the control stream must be un-nested");
        assert!(is_nested(&plan_gpu_zones(&scopes)));
    }

    /// Whether `events` open and close like brackets, with times that never go backwards.
    fn is_nested(events: &[ZoneEvent]) -> bool {
        let mut stack = Vec::new();
        let mut clock = 0.0_f64;
        for e in events {
            if e.at_ms < clock {
                return false;
            }
            clock = e.at_ms;
            match e.edge {
                ZoneEdge::Begin => stack.push(e.scope),
                ZoneEdge::End if stack.pop() != Some(e.scope) => return false,
                ZoneEdge::End => {}
            }
        }
        stack.is_empty()
    }

    #[test]
    fn a_counter_is_plotted_as_the_work_since_the_last_frame_and_survives_a_reset() {
        assert_eq!(counter_delta(0, 7), 7);
        assert_eq!(counter_delta(7, 19), 12);
        assert_eq!(counter_delta(19, 19), 0);
        // After a reset the total is below the last seen: the whole of it is new work.
        assert_eq!(counter_delta(19, 4), 4);
        // Control: the plain subtraction a first draft would make is not that (it underflows).
        assert!(4_u64.checked_sub(19).is_none());
    }

    #[test]
    fn without_the_feature_nothing_turns_on() {
        if AVAILABLE {
            return;
        }
        assert!(!set_enabled(true));
        assert!(!enabled());
        assert!(!connected());
        assert_eq!(gpu_frame(0, &[scope("a", 0.0, 1.0)]), 0);
    }
}
