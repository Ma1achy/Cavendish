//! GPU time without a stall (`TASK-S25-38`, `docs/research/profiler.md` §3).
//!
//! A frame's GPU time is read from timestamp queries the frame's own passes write. Reading them
//! back must not make the frame wait for the GPU, so the resources are a **ring** of
//! [`SLOTS`] frames: each slot has one query set, one resolve buffer and one read-back buffer,
//! made once. A frame writes into a free slot, resolves and copies at the end of its encoding, and
//! asks for the slot to be mapped once it is submitted; the map's callback (driven by the
//! non-blocking poll [`GpuTimer::begin_frame`] makes) says the numbers are there. They are read
//! **two to three frames later** and the slot is free again. No blocking wait is made, so
//! the CPU columns of a timed run are those of an untimed one (the old read-back waited for the
//! GPU after every submit: S25 §7.1's "CPU columns include the read-back, not used").
//!
//! ## Scopes
//! A *scope* is a named interval of GPU time, two timestamps in the frame's slot:
//! - **pass-level** ([`FrameTiming::render_writes`], [`FrameTiming::compute_writes`]): the
//!   pass's own `timestampWrites`. Needs only `TIMESTAMP_QUERY`, so the page has it where the
//!   browser offers `timestamp-query` (Chrome quantises to 100 µs unless its developer flag is
//!   on; [`GpuTimer::quantum_ms`] records which).
//! - **inner** ([`FrameTiming::mark`], [`FrameTiming::between`]): marks written *inside* a pass
//!   between draws, natively only (`TIMESTAMP_QUERY_INSIDE_PASSES`). Absent on the page, where
//!   the enclosing pass scope stands.
//!
//! More scopes than [`QUERIES`] allow are counted (`gpu.scopes_dropped`), never silently lost.
//! Without `TIMESTAMP_QUERY` the timer is inert ([`GpuTimer::available`] is `false`) and the
//! counters in [`crate::renderer`] still work.
//!
//! ## Frame, scopes and the alignment with the CPU
//! Natively the frame has its own pair of encoder-level timestamps (`TIMESTAMP_QUERY_INSIDE_ENCODERS`):
//! [`FrameSource::Encoder`]. Without them the frame is the first pass's start to the last pass's
//! end ([`FrameSource::Passes`]). The sum of the pass-level scopes divided by the frame is
//! `PR-G2`'s ratio ([`GpuFrameTimes::pass_sum_ms`]).
//!
//! The GPU's clock is not the CPU's. Durations and offsets *within* the frame are exact
//! (differences of one clock); where the frame sits on the CPU axis is bounded by the CPU
//! instants of `queue.submit` returning and of the queue reporting the work done
//! ([`Alignment`], whose `uncertainty_ms` is data, not a footnote).
//!
//! ## Units
//! Times are milliseconds of the GPU's clock; timestamps are ticks of `queue.get_timestamp_period`
//! nanoseconds; CPU instants are `web_time::Instant`s (the page's `performance.now`).

use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicU8, AtomicU64, Ordering},
};

use cav_gpu::Gpu;
use web_time::Instant;

/// Frames of timing resources in the ring: a frame's numbers arrive up to two frames after it,
/// so a third slot means a new frame always has a free one.
pub const SLOTS: usize = 3;

/// Timestamps a frame's query set holds: 32 scopes of two, fewer where marks are used.
pub const QUERIES: u32 = 64;

/// Where the pipeline statistics are resolved to in the slot's buffers: after the timestamps
/// (`QUERIES` of 8 bytes), at a multiple of `QUERY_RESOLVE_BUFFER_ALIGNMENT` (256).
const STATS_OFFSET: u64 = 512;
const _: () = assert!(STATS_OFFSET == QUERIES as u64 * 8 && STATS_OFFSET.is_multiple_of(256));

/// Bytes of one slot's resolve and read-back buffers: the timestamps, then the two statistics
/// (vertex and fragment shader invocations).
const SLOT_BYTES: u64 = STATS_OFFSET + 16;

/// How the whole frame's GPU time was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameSource {
    /// Encoder-level timestamps before the first command and after the last.
    Encoder,
    /// The first pass scope's start to the last one's end (the page, which has no encoder-level
    /// timestamps).
    Passes,
}

/// How deep in the frame a scope sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeLevel {
    /// A whole pass (`timestampWrites`): the scopes of this level do not overlap and are what
    /// [`GpuFrameTimes::pass_sum_ms`] adds.
    Pass,
    /// An interval inside a pass between two marks (native only); it lies within a pass scope.
    Inner,
}

/// One scope's measured time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuScopeTime {
    /// The scope's name: `gpu.` and then the pass or part (`gpu.scene`, `gpu.scene.bricks`).
    pub name: &'static str,
    /// Pass or inner.
    pub level: ScopeLevel,
    /// Milliseconds of the GPU's clock from the frame's start (the first timestamp of the frame, as
    /// [`GpuFrameTimes::frame_source`] says) to this scope's first timestamp; places the scope in
    /// the frame for a timeline.
    pub start_ms: f64,
    /// Milliseconds of GPU time between its two timestamps.
    pub ms: f64,
}

/// Where a frame's GPU time sits against the CPU clock, with what is not known about it
/// (`docs/research/profiler.md` §3.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    /// CPU milliseconds from `queue.submit` returning to the queue's work-done callback running
    /// (it runs inside a poll, so this is the true completion plus up to one poll interval:
    /// an upper bound on the completion).
    pub submit_to_done_ms: f64,
    /// `submit_to_done_ms` minus the GPU's duration of the frame: the true start offset (how
    /// long the frame waited after the submit) **plus** the observation lag of the poll that
    /// saw it finish, which can be up to a frame. Never negative (clamped).
    pub slack_ms: f64,
    /// The smallest `slack_ms` seen so far. Because every slack includes a lag of at least
    /// zero, this is an **upper** estimate of the smallest true start offset (it equals it
    /// only if some frame was seen finished at once). The trace places the GPU track at
    /// `submit + envelope_ms`, which is therefore never too early by more than the true spread
    /// and may be too late by the smallest lag seen.
    pub envelope_ms: f64,
    /// `slack_ms - envelope_ms`: how much later than the envelope this frame was observed or
    /// started. **One-sided**: it bounds how far this frame sits after the envelope, and says
    /// nothing about an error in the other direction (the envelope's own lag).
    pub uncertainty_ms: f64,
}

/// One frame's GPU numbers, read back a few frames after it was drawn.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuFrameTimes {
    /// The timer's frame counter when the frame was begun (starts at 0).
    pub frame: u64,
    /// The scopes, in the order they were recorded.
    pub scopes: Vec<GpuScopeTime>,
    /// The whole frame's GPU time, ms, found as [`GpuFrameTimes::frame_source`] says.
    pub frame_ms: f64,
    /// How `frame_ms` was found.
    pub frame_source: FrameSource,
    /// The frame against the CPU clock; `None` when the queue's work-done callback had not run
    /// by the time the numbers were read (no instant to align with).
    pub alignment: Option<Alignment>,
    /// Vertex-shader invocations of the scene pass, when pipeline statistics are on.
    pub vertex_invocations: Option<u64>,
    /// Fragment-shader invocations of the scene pass (the march's cost in work, not in time),
    /// when pipeline statistics are on.
    pub fragment_invocations: Option<u64>,
}

impl GpuFrameTimes {
    /// The time of the scope called `name`, if the frame had it.
    #[must_use]
    pub fn scope_ms(&self, name: &str) -> Option<f64> {
        self.scopes.iter().find(|s| s.name == name).map(|s| s.ms)
    }

    /// The sum of the pass-level scopes, ms: the passes' time, the numerator of `PR-G2`'s ratio.
    #[must_use]
    pub fn pass_sum_ms(&self) -> f64 {
        self.scopes.iter().filter(|s| s.level == ScopeLevel::Pass).map(|s| s.ms).sum()
    }

    /// [`Self::pass_sum_ms`] divided by the frame: `PR-G2`'s ratio, which must lie in
    /// 0.85 to 1.02 at the median over frames (the gaps between passes are below the floor, and a
    /// scope cannot exceed the frame by more than a timer tick).
    #[must_use]
    pub fn pass_share(&self) -> f64 {
        if self.frame_ms > 0.0 { self.pass_sum_ms() / self.frame_ms } else { f64::NAN }
    }
}

// ---------------------------------------------------------------------------------------------
// The ring's bookkeeping, with no device in it (so a fake driver can test it).
// ---------------------------------------------------------------------------------------------

/// What a slot of the [`Ring`] is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    /// Nothing in it: a new frame may take it.
    Free,
    /// A frame wrote into it and was submitted; the map has not completed.
    InFlight(u64),
    /// The map completed; the frame's numbers wait to be read.
    Ready(u64),
}

/// The ring of timing slots as bookkeeping: which are free, which hold a frame in flight, which
/// hold numbers to read. No device here: [`GpuTimer`] drives it with the real maps, tests with
/// a fake. The properties it holds are the slot's reuse, the overflow counted when no slot is
/// free (a frame that goes untimed, never one that waits) and the order results are read in
/// (oldest frame first).
#[derive(Clone, Debug)]
pub struct Ring {
    slots: Vec<SlotState>,
    skipped: u64,
    cursor: usize,
}

impl Ring {
    /// A ring of `slots` free slots (at least one).
    #[must_use]
    pub fn new(slots: usize) -> Self {
        Self { slots: vec![SlotState::Free; slots.max(1)], skipped: 0, cursor: 0 }
    }

    /// Takes a free slot for a frame (the next after the last taken, so the ring is used in
    /// turn), or `None` and one more [`Ring::skipped`] when every slot still holds a frame.
    pub fn acquire(&mut self, frame: u64) -> Option<usize> {
        let n = self.slots.len();
        for step in 0..n {
            let i = (self.cursor + step) % n;
            if self.slots[i] == SlotState::Free {
                self.slots[i] = SlotState::InFlight(frame);
                self.cursor = (i + 1) % n;
                return Some(i);
            }
        }
        self.skipped += 1;
        None
    }

    /// The slot's map completed: its numbers can be read.
    pub fn ready(&mut self, slot: usize) {
        if let SlotState::InFlight(frame) = self.slots[slot] {
            self.slots[slot] = SlotState::Ready(frame);
        }
    }

    /// The slot with the oldest ready frame, with that frame's number, or `None`.
    #[must_use]
    pub fn oldest_ready(&self) -> Option<(usize, u64)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if let SlotState::Ready(f) = s { Some((i, *f)) } else { None })
            .min_by_key(|&(_, f)| f)
    }

    /// The slot's numbers were read (or abandoned): it is free again.
    pub fn release(&mut self, slot: usize) {
        self.slots[slot] = SlotState::Free;
    }

    /// Frames that went untimed because every slot was still in use.
    #[must_use]
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Slots holding a frame (in flight or ready).
    #[must_use]
    pub fn busy(&self) -> usize {
        self.slots.iter().filter(|s| **s != SlotState::Free).count()
    }
}

/// A scope as the frame recorded it: a name and the two query indices whose difference is its
/// time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeRecord {
    /// The scope's name.
    pub name: &'static str,
    /// Pass or inner.
    pub level: ScopeLevel,
    /// The query index of its start.
    pub begin: u32,
    /// The query index of its end.
    pub end: u32,
}

/// Hands out the frame's query indices and keeps the scopes written: no device in it.
#[derive(Clone, Debug, Default)]
pub struct Allocator {
    capacity: u32,
    next: u32,
    scopes: Vec<ScopeRecord>,
    dropped: u64,
}

impl Allocator {
    /// An allocator of `capacity` query indices.
    #[must_use]
    pub fn new(capacity: u32) -> Self {
        Self { capacity, ..Self::default() }
    }

    fn take(&mut self, n: u32) -> Option<u32> {
        if self.next + n > self.capacity {
            self.dropped += 1;
            return None;
        }
        let at = self.next;
        self.next += n;
        Some(at)
    }

    /// A pass-level scope: two fresh indices, or `None` (counted in [`Self::dropped`]) when the
    /// set is full.
    pub fn scope(&mut self, name: &'static str) -> Option<(u32, u32)> {
        let begin = self.take(2)?;
        self.scopes.push(ScopeRecord { name, level: ScopeLevel::Pass, begin, end: begin + 1 });
        Some((begin, begin + 1))
    }

    /// One fresh index for a mark, or `None` (counted) when the set is full.
    pub fn mark(&mut self) -> Option<u32> {
        self.take(1)
    }

    /// An inner scope between two indices already written; nothing when either is absent (the
    /// adapter has no inner marks, or the set was full).
    pub fn between(&mut self, name: &'static str, begin: Option<u32>, end: Option<u32>) {
        if let (Some(begin), Some(end)) = (begin, end) {
            self.scopes.push(ScopeRecord { name, level: ScopeLevel::Inner, begin, end });
        }
    }

    /// Scopes that did not fit, or marks that did not.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Indices handed out.
    #[must_use]
    pub fn used(&self) -> u32 {
        self.next
    }

    /// The scopes recorded.
    #[must_use]
    pub fn scopes(&self) -> &[ScopeRecord] {
        &self.scopes
    }
}

/// Turns one slot's resolved timestamps into a frame's numbers.
///
/// `ticks` are the resolved timestamps (by query index), `period_ns` the length of a tick,
/// `frame_pair` the query indices of the encoder-level frame pair when the frame wrote one.
/// `submit_to_done_ms` is the CPU's measure for the alignment and `envelope_ms` the smallest slack
/// seen in earlier frames (updated here to include this frame's).
#[must_use]
pub fn derive(
    frame: u64,
    scopes: &[ScopeRecord],
    ticks: &[u64],
    period_ns: f64,
    frame_pair: Option<(u32, u32)>,
    submit_to_done_ms: Option<f64>,
    envelope_ms: &mut f64,
) -> GpuFrameTimes {
    let ms = |begin: u32, end: u32| {
        let (b, e) = (ticks[begin as usize], ticks[end as usize]);
        e.saturating_sub(b) as f64 * period_ns * 1e-6
    };
    // A scope whose two timestamps were never written (its pass did not run) reads 0 and 0: it
    // is absent, not a pass of zero length at the start of the GPU's clock.
    let written = |s: &&ScopeRecord| ticks[s.begin as usize] != 0 || ticks[s.end as usize] != 0;
    let scopes: Vec<ScopeRecord> = scopes.iter().filter(written).copied().collect();
    // Where the frame starts on the GPU's clock: its own pair's first timestamp, or the earliest
    // pass scope's (the same rule as the frame's length below).
    let frame_start_tick = match frame_pair {
        Some((begin, _)) => ticks[begin as usize],
        None => scopes
            .iter()
            .filter(|s| s.level == ScopeLevel::Pass)
            .map(|s| ticks[s.begin as usize])
            .min()
            .unwrap_or(0),
    };
    let timed: Vec<GpuScopeTime> = scopes
        .iter()
        .map(|s| GpuScopeTime {
            name: s.name,
            level: s.level,
            start_ms: ticks[s.begin as usize].saturating_sub(frame_start_tick) as f64 * period_ns * 1e-6,
            ms: ms(s.begin, s.end),
        })
        .collect();
    let (frame_ms, frame_source) = match frame_pair {
        Some((begin, end)) => (ms(begin, end), FrameSource::Encoder),
        None => {
            let pass = || scopes.iter().filter(|s| s.level == ScopeLevel::Pass);
            let first = pass().map(|s| ticks[s.begin as usize]).min();
            let last = pass().map(|s| ticks[s.end as usize]).max();
            let span = match (first, last) {
                (Some(a), Some(b)) => b.saturating_sub(a) as f64 * period_ns * 1e-6,
                _ => 0.0,
            };
            (span, FrameSource::Passes)
        }
    };
    let alignment = submit_to_done_ms.map(|submit_to_done_ms| {
        let slack_ms = (submit_to_done_ms - frame_ms).max(0.0);
        *envelope_ms = envelope_ms.min(slack_ms);
        Alignment {
            submit_to_done_ms,
            slack_ms,
            envelope_ms: *envelope_ms,
            uncertainty_ms: slack_ms - *envelope_ms,
        }
    });
    GpuFrameTimes {
        frame,
        scopes: timed,
        frame_ms,
        frame_source,
        alignment,
        vertex_invocations: None,
        fragment_invocations: None,
    }
}

// ---------------------------------------------------------------------------------------------
// The device side.
// ---------------------------------------------------------------------------------------------

/// What the callbacks of one slot tell the CPU (set from wgpu's callbacks, read by the poll).
#[derive(Debug, Default)]
struct SlotSignals {
    /// 0 waiting, 1 mapped, 2 the map failed.
    mapped: AtomicU8,
    /// Nanoseconds since the timer's epoch at which the queue's work-done callback was seen;
    /// 0 while it has not been.
    done_ns: AtomicU64,
}

struct SlotResources {
    timestamps: wgpu::QuerySet,
    statistics: Option<wgpu::QuerySet>,
    resolve: crate::tracked::TrackedBuffer,
    read: crate::tracked::TrackedBuffer,
    signals: Arc<SlotSignals>,
}

/// The frames' numbers that have been read back and not yet taken: the newest, and a bounded
/// queue of all of them in frame order, so that a caller that polls less often than frames
/// are read (or a collect that reads two at once) loses none until [`HISTORY`] are waiting.
#[derive(Clone, Debug, Default)]
pub struct Results {
    latest: Option<GpuFrameTimes>,
    queue: std::collections::VecDeque<GpuFrameTimes>,
    lost: u64,
}

/// How many read-back frames wait to be taken before the oldest is dropped (and counted).
pub const HISTORY: usize = 128;

impl Results {
    /// Adds a frame's numbers (in the order they are read: oldest frame first).
    pub fn push(&mut self, times: GpuFrameTimes) {
        if self.queue.len() >= HISTORY {
            self.queue.pop_front();
            self.lost += 1;
        }
        self.queue.push_back(times.clone());
        self.latest = Some(times);
    }

    /// The newest frame's numbers.
    #[must_use]
    pub fn latest(&self) -> Option<&GpuFrameTimes> {
        self.latest.as_ref()
    }

    /// Takes every frame's numbers waiting, oldest first.
    pub fn drain(&mut self) -> Vec<GpuFrameTimes> {
        self.queue.drain(..).collect()
    }

    /// Frames' numbers dropped unread because [`HISTORY`] were waiting.
    #[must_use]
    pub fn lost(&self) -> u64 {
        self.lost
    }
}

/// What a slot's frame left for the reader: the scopes it recorded and the CPU instant it was
/// submitted at.
struct Pending {
    frame: u64,
    scopes: Vec<ScopeRecord>,
    frame_pair: Option<(u32, u32)>,
    statistics: bool,
    submitted: Instant,
}

struct State {
    ring: Ring,
    pending: Vec<Option<Pending>>,
    next_frame: u64,
    results_store: Results,
    envelope_ms: f64,
    scopes_dropped: u64,
    results: u64,
    /// Test only: wait for the GPU after every timed submit, as the code before `TASK-S25-38`
    /// did (the control of `PR-G1`).
    legacy_blocking: bool,
}

/// The timing ring of one renderer: see the module docs.
pub struct GpuTimer {
    slots: Vec<SlotResources>,
    period_ns: f64,
    quantum_ms: f64,
    inside_encoders: bool,
    inside_passes: bool,
    epoch: Instant,
    state: Mutex<State>,
}

impl std::fmt::Debug for GpuTimer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTimer")
            .field("available", &self.available())
            .field("inside_passes", &self.inside_passes)
            .finish_non_exhaustive()
    }
}

impl GpuTimer {
    /// Makes the ring on `gpu`'s device, or an inert timer where the device was not given
    /// `TIMESTAMP_QUERY`. The slots' resources are made once, here.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        let device = &gpu.device;
        let features = device.features();
        let timestamps = features.contains(wgpu::Features::TIMESTAMP_QUERY);
        let statistics = timestamps && features.contains(wgpu::Features::PIPELINE_STATISTICS_QUERY);
        let slots = if timestamps {
            (0..SLOTS)
                .map(|i| SlotResources {
                    timestamps: device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some(&format!("gpu timing {i}")),
                        ty: wgpu::QueryType::Timestamp,
                        count: QUERIES,
                    }),
                    statistics: statistics.then(|| {
                        device.create_query_set(&wgpu::QuerySetDescriptor {
                            label: Some(&format!("gpu statistics {i}")),
                            ty: wgpu::QueryType::PipelineStatistics(
                                wgpu::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
                                    | wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS,
                            ),
                            count: 1,
                        })
                    }),
                    resolve: crate::tracked::buffer(
                        gpu,
                        crate::tracked::GpuMemoryKind::Readback,
                        "gpu timing resolve",
                        SLOT_BYTES,
                        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    ),
                    read: crate::tracked::buffer(
                        gpu,
                        crate::tracked::GpuMemoryKind::Readback,
                        "gpu timing read",
                        SLOT_BYTES,
                        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    ),
                    signals: Arc::new(SlotSignals::default()),
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            slots,
            period_ns: f64::from(gpu.queue.get_timestamp_period()),
            quantum_ms: gpu.timestamp_quantum_ms(),
            inside_encoders: features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            inside_passes: features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
            epoch: Instant::now(),
            state: Mutex::new(State {
                ring: Ring::new(SLOTS),
                pending: (0..SLOTS).map(|_| None).collect(),
                next_frame: 0,
                results_store: Results::default(),
                envelope_ms: f64::INFINITY,
                scopes_dropped: 0,
                results: 0,
                legacy_blocking: false,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the device can time passes at all (`TIMESTAMP_QUERY`). Without it the panel
    /// says `GPU time: unavailable (adapter)`.
    #[must_use]
    pub fn available(&self) -> bool {
        !self.slots.is_empty()
    }

    /// Whether marks can be written inside a pass (native, `TIMESTAMP_QUERY_INSIDE_PASSES`).
    #[must_use]
    pub fn has_inner_marks(&self) -> bool {
        self.available() && self.inside_passes
    }

    /// Whether pipeline statistics are on (`CAV_GPU_STATS`, native).
    #[must_use]
    pub fn has_statistics(&self) -> bool {
        self.slots.first().is_some_and(|s| s.statistics.is_some())
    }

    /// The smallest time the timestamps can tell apart, ms: the GPU's tick natively; 0.1 ms on
    /// the page, where Chrome quantises timestamps to 100 µs unless its developer flag is on
    /// (a recorded assumption: the browser does not say).
    #[must_use]
    pub fn quantum_ms(&self) -> f64 {
        self.quantum_ms
    }

    /// The newest frame's numbers that have been read back so far (two to three frames old).
    #[must_use]
    pub fn latest(&self) -> Option<GpuFrameTimes> {
        self.lock().results_store.latest().cloned()
    }

    /// Takes every frame's numbers read back since the last call, oldest frame first (at most
    /// [`HISTORY`] are kept; [`GpuTimer::overflow`]'s third number counts any lost). `latest`
    /// keeps only the newest: use this to account for every frame.
    pub fn drain_results(&self) -> Vec<GpuFrameTimes> {
        self.lock().results_store.drain()
    }

    /// Frames' numbers read back so far.
    #[must_use]
    pub fn results(&self) -> u64 {
        self.lock().results
    }

    /// Monotonic frame counter value to be assigned to the next timed frame.
    #[must_use]
    pub fn next_frame(&self) -> u64 {
        self.lock().next_frame
    }

    /// Frames that went untimed because the ring was full, scopes or marks dropped for want of
    /// query indices, and read-back frames dropped unread: `(frames_skipped, scopes_dropped,
    /// results_lost)`.
    #[must_use]
    pub fn overflow(&self) -> (u64, u64, u64) {
        let s = self.lock();
        (s.ring.skipped(), s.scopes_dropped, s.results_store.lost())
    }

    /// For tests: make every timed submit wait for the GPU, as the code before `TASK-S25-38`
    /// did. It exists to be the control of `PR-G1` (a frame that blocks is counted), and
    /// nothing else may set it.
    #[doc(hidden)]
    pub fn set_legacy_blocking(&self, on: bool) {
        self.lock().legacy_blocking = on;
    }

    /// Reads whatever the GPU has finished (a non-blocking poll, then the slots whose maps have
    /// completed), and takes a free slot for a new frame.
    ///
    /// The returned [`FrameTiming`] is inert when the device cannot time (see
    /// [`GpuTimer::available`]) or when every slot is still in use (counted in
    /// [`GpuTimer::overflow`]).
    pub fn begin_frame(&self, gpu: &Gpu) -> FrameTiming<'_> {
        if !self.available() {
            return FrameTiming::inert();
        }
        // Non-blocking: finishes callbacks of work that is already done, never waits for any.
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        let mut state = self.lock();
        self.collect(&mut state);
        let frame = state.next_frame;
        state.next_frame += 1;
        let Some(slot) = state.ring.acquire(frame) else {
            return FrameTiming::inert();
        };
        FrameTiming {
            timer: Some(self),
            slot,
            frame,
            allocator: Allocator::new(QUERIES),
            frame_start: None,
            frame_stop: None,
            statistics_pending: false,
        }
    }

    /// Waits, without blocking the GPU queue, until every frame submitted so far has had its
    /// numbers read back (none in flight), or `timeout` has passed; returns whether it settled.
    ///
    /// The ring's rule is that a full ring means an *untimed* frame, never a wait
    /// ([`GpuTimer::begin_frame`]), so a caller that must have every frame timed (a test, an
    /// offline render of a timed run) cannot rely on a fixed sleep between frames: on a slow or
    /// shared GPU the numbers come later than any chosen sleep. It calls this between frames
    /// instead. Only non-blocking polls are made (`gpu.blocking_polls` does not move); the wait is
    /// on the CPU thread, polling every 200 µs (`std::thread::sleep`), so it is for native callers
    /// (tests, offline renders): the page has no thread to sleep and must not call it.
    pub fn settle(&self, gpu: &Gpu, timeout: std::time::Duration) -> bool {
        if !self.available() {
            return true;
        }
        wait_for(timeout, std::time::Duration::from_micros(200), || {
            let _ = gpu.device.poll(wgpu::PollType::Poll);
            let mut state = self.lock();
            self.collect(&mut state);
            state.ring.busy() == 0
        })
    }

    /// Reads every slot whose map has completed, oldest frame first, into `latest`.
    fn collect(&self, state: &mut State) {
        for (i, slot) in self.slots.iter().enumerate() {
            match slot.signals.mapped.load(Ordering::Acquire) {
                1 => state.ring.ready(i),
                2 => {
                    slot.signals.mapped.store(0, Ordering::Release);
                    state.pending[i] = None;
                    state.ring.release(i);
                }
                _ => {}
            }
        }
        while let Some((i, _)) = state.ring.oldest_ready() {
            let slot = &self.slots[i];
            slot.signals.mapped.store(0, Ordering::Release);
            let pending = state.pending[i].take();
            if let Some(p) = pending {
                let done = slot.signals.done_ns.load(Ordering::Acquire);
                let data = slot.read.slice(..).get_mapped_range().map(|d| {
                    // Copied word by word: a `Vec<u8>` is not guaranteed to be 8-byte aligned.
                    d.as_chunks::<8>().0.iter().map(|w| u64::from_le_bytes(*w)).collect::<Vec<u64>>()
                });
                if let Ok(words) = data {
                    let ticks = &words[..QUERIES as usize];
                    let submitted_ns = p.submitted.saturating_duration_since(self.epoch).as_nanos() as u64;
                    // The work-done callback has not run (0): no instant, so no alignment.
                    let submit_to_done_ms =
                        (done != 0).then(|| done.saturating_sub(submitted_ns) as f64 * 1e-6);
                    let mut times = derive(
                        p.frame,
                        &p.scopes,
                        ticks,
                        self.period_ns,
                        p.frame_pair,
                        submit_to_done_ms,
                        &mut state.envelope_ms,
                    );
                    if p.statistics {
                        let at = (STATS_OFFSET / 8) as usize;
                        times.vertex_invocations = Some(words[at]);
                        times.fragment_invocations = Some(words[at + 1]);
                    }
                    send_to_live_view(&times, p.submitted);
                    state.results_store.push(times);
                    state.results += 1;
                }
                slot.read.unmap();
            }
            state.ring.release(i);
        }
    }
}

/// Calls `done` until it says `true` or `timeout` has passed, pausing `pause` between calls;
/// `done` is always called at least once, and once more at the deadline. Returns whether it
/// came back `true`. The loop of [`GpuTimer::settle`], with the device taken out so a fake can
/// drive it.
fn wait_for(
    timeout: std::time::Duration,
    pause: std::time::Duration,
    mut done: impl FnMut() -> bool,
) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if done() {
            return true;
        }
        if Instant::now() >= deadline {
            return done();
        }
        std::thread::sleep(pause);
    }
}

/// Hands a read-back frame's scopes to the live viewer's GPU timeline, where the frame starts
/// `envelope_ms` after the submit (the alignment of [`Alignment`]); a frame with no alignment (the
/// queue's work-done callback had not run) is not placed, as the trace does not place it.
fn send_to_live_view(times: &GpuFrameTimes, submitted: Instant) {
    if !cav_prof::live::enabled() {
        return;
    }
    let Some(alignment) = times.alignment else { return };
    // The submit's instant on the facade's clock is now minus how long ago it was.
    let submitted_ns = cav_prof::now_ns().saturating_sub(submitted.elapsed().as_nanos() as u64);
    let start_ns = submitted_ns + (alignment.envelope_ms * 1e6).round() as u64;
    let scopes: Vec<cav_prof::live::GpuScope> = times
        .scopes
        .iter()
        .map(|s| cav_prof::live::GpuScope { name: s.name, start_ms: s.start_ms, ms: s.ms })
        .collect();
    cav_prof::live::gpu_frame(start_ns, &scopes);
}

/// One frame's claim on a slot: the indices it has handed out and the scopes it has recorded.
/// Inert (every call a no-op returning `None`) when the device cannot time or the ring was full,
/// so the renderer's code is the same either way.
pub struct FrameTiming<'a> {
    timer: Option<&'a GpuTimer>,
    slot: usize,
    frame: u64,
    allocator: Allocator,
    frame_start: Option<u32>,
    frame_stop: Option<u32>,
    statistics_pending: bool,
}

impl<'a> FrameTiming<'a> {
    pub(crate) fn inert() -> Self {
        Self {
            timer: None,
            slot: 0,
            frame: 0,
            allocator: Allocator::new(0),
            frame_start: None,
            frame_stop: None,
            statistics_pending: false,
        }
    }

    fn query_set(&self) -> Option<&'a wgpu::QuerySet> {
        self.timer.map(|t| &t.slots[self.slot].timestamps)
    }

    /// Whether this frame is being timed.
    #[must_use]
    pub fn active(&self) -> bool {
        self.timer.is_some()
    }

    /// The scopes this frame has recorded so far.
    #[must_use]
    pub fn scopes(&self) -> &[ScopeRecord] {
        self.allocator.scopes()
    }

    /// Writes the frame's first timestamp (before its first command), where the adapter has
    /// timestamps in encoders; without them the frame is the passes' span ([`FrameSource::Passes`]).
    pub fn frame_begin(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(timer) = self.timer else { return };
        if !timer.inside_encoders {
            return;
        }
        let (Some(q), Some(i)) = (self.query_set(), self.allocator.mark()) else { return };
        encoder.write_timestamp(q, i);
        self.frame_start = Some(i);
    }

    /// Writes the frame's last timestamp (after its last command).
    pub fn frame_end(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.frame_start.is_none() {
            return;
        }
        let (Some(q), Some(i)) = (self.query_set(), self.allocator.mark()) else {
            self.frame_start = None;
            return;
        };
        encoder.write_timestamp(q, i);
        self.frame_stop = Some(i);
    }

    /// The `timestampWrites` of a render pass called `name`: its own start and end, a pass-level
    /// scope that works on the page. `None` (and nothing recorded) when untimed or the set is
    /// full (counted).
    pub fn render_writes(&mut self, name: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'a>> {
        let q = self.query_set()?;
        let (begin, end) = self.allocator.scope(name)?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: q,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    /// The `timestampWrites` of a compute pass called `name`; see [`Self::render_writes`].
    pub fn compute_writes(&mut self, name: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
        let q = self.query_set()?;
        let (begin, end) = self.allocator.scope(name)?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: q,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Writes a timestamp now, inside `pass`, between two draws, and returns its index for
    /// [`Self::between`]; `None` where the adapter cannot (the page) or the set is full.
    pub fn mark(&mut self, pass: &mut wgpu::RenderPass<'_>) -> Option<u32> {
        let timer = self.timer?;
        if !timer.inside_passes {
            return None;
        }
        let q = self.query_set()?;
        let i = self.allocator.mark()?;
        pass.write_timestamp(q, i);
        Some(i)
    }

    /// The query indices `(begin, end)` of the pass scope called `name` recorded so far, to
    /// close inner scopes against the pass's own edges.
    #[must_use]
    pub fn pass_edges(&self, name: &str) -> Option<(u32, u32)> {
        self.allocator
            .scopes()
            .iter()
            .find(|s| s.level == ScopeLevel::Pass && s.name == name)
            .map(|s| (s.begin, s.end))
    }

    /// Records an inner scope called `name` between two marks (nothing where either is absent).
    pub fn between(&mut self, name: &'static str, begin: Option<u32>, end: Option<u32>) {
        self.allocator.between(name, begin, end);
    }

    /// Begins the pipeline-statistics query (vertex and fragment invocations) in `pass`, where
    /// the device has it (`CAV_GPU_STATS`); end it with [`Self::statistics_end`].
    pub fn statistics_begin(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(timer) = self.timer else { return };
        if let Some(q) = &timer.slots[self.slot].statistics {
            pass.begin_pipeline_statistics_query(q, 0);
            self.statistics_pending = true;
        }
    }

    /// Ends the pipeline-statistics query begun in `pass`.
    pub fn statistics_end(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if self.statistics_pending {
            pass.end_pipeline_statistics_query();
        }
    }

    /// Resolves the frame's queries into the slot's buffer and copies it to the read-back
    /// buffer, at the end of the encoding.
    pub fn resolve(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(timer) = self.timer else { return };
        let slot = &timer.slots[self.slot];
        encoder.resolve_query_set(&slot.timestamps, 0..QUERIES, &slot.resolve, 0);
        if self.statistics_pending
            && let Some(q) = &slot.statistics
        {
            encoder.resolve_query_set(q, 0..1, &slot.resolve, STATS_OFFSET);
        }
        encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.read, 0, SLOT_BYTES);
    }

    /// To be called right after `queue.submit`: asks for the slot's map and the queue's
    /// work-done callback, notes the CPU instant, and returns at once. Nothing waits.
    pub fn submitted(self, gpu: &Gpu) {
        let Some(timer) = self.timer else { return };
        let slot = &timer.slots[self.slot];
        let submitted = Instant::now();
        // The queue's callback stamps the CPU instant the work was seen finished.
        let signals = Arc::clone(&slot.signals);
        let epoch = timer.epoch;
        signals.done_ns.store(0, Ordering::Release);
        gpu.queue.on_submitted_work_done(move || {
            let ns = Instant::now().saturating_duration_since(epoch).as_nanos() as u64;
            signals.done_ns.store(ns.max(1), Ordering::Release);
        });
        let signals = Arc::clone(&slot.signals);
        slot.read.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            signals.mapped.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
        let mut state = timer.lock();
        state.scopes_dropped += self.allocator.dropped();
        state.pending[self.slot] = Some(Pending {
            frame: self.frame,
            scopes: self.allocator.scopes().to_vec(),
            frame_pair: self.frame_start.zip(self.frame_stop),
            statistics: self.statistics_pending,
            submitted,
        });
        let legacy = state.legacy_blocking;
        drop(state);
        if self.allocator.dropped() > 0 {
            cav_prof::count!(work, "gpu.scopes_dropped", self.allocator.dropped());
        }
        if legacy {
            // The control of PR-G1: the old behaviour, a wait for the GPU after every submit.
            let _ = gpu.wait_idle();
            let mut state = timer.lock();
            timer.collect(&mut state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plays `frames` frames through a ring of `slots` slots where each frame's numbers become
    /// ready `latency` frames after it; returns the frames that went untimed.
    fn play(slots: usize, latency: u64, frames: u64) -> u64 {
        let mut ring = Ring::new(slots);
        let mut in_flight: Vec<(u64, usize)> = Vec::new();
        for frame in 0..frames {
            // Maps that complete this frame, then reading and freeing them.
            let (due, rest): (Vec<_>, Vec<_>) = in_flight.iter().partition(|(f, _)| f + latency <= frame);
            in_flight = rest;
            for (_, slot) in due {
                ring.ready(slot);
            }
            while let Some((slot, _)) = ring.oldest_ready() {
                ring.release(slot);
            }
            if let Some(slot) = ring.acquire(frame) {
                in_flight.push((frame, slot));
            }
        }
        ring.skipped()
    }

    #[test]
    fn a_ring_of_three_never_skips_when_numbers_arrive_three_frames_late() {
        // Criterion (written first): with the numbers up to three frames behind (the slowest the
        // design expects), three slots time every frame; the control, two slots, must skip
        // (so the test can fail). Two frames behind, two slots would do: the third is the margin.
        assert_eq!(play(SLOTS, 3, 1000), 0);
        assert_eq!(play(SLOTS, 2, 1000), 0);
        assert!(play(2, 3, 1000) > 200, "the control of two slots must skip a third of the frames");
    }

    /// A slow GPU as a fake: each frame's map completes `latency` ticks of the clock after its
    /// submit. A frame is drawn every `pause` ticks (the test's fixed sleep) and, when `settle`,
    /// the driver then ticks on until nothing is in flight (what [`GpuTimer::settle`] does, with
    /// the clock a tick at a time). Returns the frames that went untimed.
    fn slow_gpu(latency: u64, pause: u64, settle: bool, frames: u64) -> u64 {
        let mut ring = Ring::new(SLOTS);
        let mut in_flight: Vec<(u64, usize)> = Vec::new(); // (tick the map completes at, slot)
        let mut now = 0;
        let tick = |ring: &mut Ring, in_flight: &mut Vec<(u64, usize)>, now: &mut u64| {
            *now += 1;
            let (due, rest): (Vec<_>, Vec<_>) = in_flight.iter().partition(|(at, _)| *at <= *now);
            *in_flight = rest;
            for (_, slot) in due {
                ring.ready(slot);
            }
            while let Some((slot, _)) = ring.oldest_ready() {
                ring.release(slot);
            }
        };
        for frame in 0..frames {
            if let Some(slot) = ring.acquire(frame) {
                in_flight.push((now + latency, slot));
            }
            for _ in 0..pause {
                tick(&mut ring, &mut in_flight, &mut now);
            }
            while settle && ring.busy() > 0 {
                tick(&mut ring, &mut in_flight, &mut now);
            }
        }
        ring.skipped()
    }

    #[test]
    fn a_slow_gpu_skips_frames_after_a_fixed_pause_but_not_after_a_settle() {
        // Criterion (written first, from the build PC's flake: one frame untimed while another
        // GPU test shared the device): numbers that take 12 ticks to come back, a pause of 3 ticks
        // between frames, three slots. The fixed pause fills the ring (the old test's way: the
        // control, which must skip); settling after every frame leaves it empty for the next, so
        // no frame is skipped whatever the latency.
        assert!(slow_gpu(12, 3, false, 100) > 0, "the control: a fixed pause on a slow GPU must skip");
        assert_eq!(slow_gpu(12, 3, true, 100), 0, "settling after each frame must time every frame");
        assert_eq!(slow_gpu(500, 3, true, 100), 0, "however slow the GPU");
        // And the pause was enough when the GPU is fast: the control is not skipping for no reason.
        assert_eq!(slow_gpu(2, 3, false, 100), 0);
    }

    #[test]
    fn waiting_for_numbers_ends_when_they_are_in_or_the_time_is_up() {
        use std::time::Duration;
        let (long, none) = (Duration::from_secs(5), Duration::ZERO);
        let mut calls = 0;
        let settled = wait_for(long, none, || {
            calls += 1;
            calls == 4
        });
        assert!(settled && calls == 4, "waited for the fourth look: {calls}");
        // Already settled: one look, no wait.
        let mut looks = 0;
        assert!(wait_for(none, none, || {
            looks += 1;
            true
        }));
        assert_eq!(looks, 1);
        // Control: numbers that never come end by the deadline, saying so.
        assert!(!wait_for(Duration::from_millis(20), Duration::from_millis(1), || false));
    }

    #[test]
    fn slots_are_reused_in_turn_and_full_means_untimed_not_waiting() {
        let mut ring = Ring::new(3);
        assert_eq!(ring.acquire(0), Some(0));
        assert_eq!(ring.acquire(1), Some(1));
        assert_eq!(ring.acquire(2), Some(2));
        // Full: the frame goes untimed and is counted; nothing blocks.
        assert_eq!(ring.acquire(3), None);
        assert_eq!(ring.skipped(), 1);
        assert_eq!(ring.busy(), 3);
        // Frame 0's map completes and is read: its slot is the next taken.
        ring.ready(0);
        assert_eq!(ring.oldest_ready(), Some((0, 0)));
        ring.release(0);
        assert_eq!(ring.acquire(4), Some(0));
        assert_eq!(ring.skipped(), 1, "a free slot is not an overflow");
    }

    #[test]
    fn results_are_read_oldest_frame_first_whatever_order_the_maps_complete_in() {
        let mut ring = Ring::new(3);
        for f in 10..13 {
            ring.acquire(f);
        }
        // Slots 2, 0 then 1 complete (frames 12, 10, 11).
        ring.ready(2);
        ring.ready(0);
        assert_eq!(ring.oldest_ready(), Some((0, 10)));
        ring.release(0);
        assert_eq!(ring.oldest_ready(), Some((2, 12)));
        ring.ready(1);
        assert_eq!(ring.oldest_ready(), Some((1, 11)), "frame 11 before 12 once it is ready");
        // Control: a slot not ready is never offered.
        let mut idle = Ring::new(3);
        idle.acquire(0);
        assert_eq!(idle.oldest_ready(), None);
    }

    #[test]
    fn overflowing_scopes_are_counted_and_never_overlap_indices() {
        let mut a = Allocator::new(QUERIES);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..(QUERIES / 2) {
            let (b, e) = a.scope("gpu.x").expect("fits");
            assert!(seen.insert(b) && seen.insert(e), "an index handed out twice");
            assert!(e < QUERIES);
        }
        assert_eq!(a.dropped(), 0);
        assert!(a.scope("gpu.too_many").is_none());
        assert!(a.mark().is_none());
        assert_eq!(a.dropped(), 2, "each refusal is counted");
        assert_eq!(a.scopes().len() as u32, QUERIES / 2, "the dropped scope is not recorded");
        // Control: under the cap nothing is dropped.
        let mut small = Allocator::new(QUERIES);
        small.scope("gpu.a");
        assert_eq!(small.dropped(), 0);
    }

    #[test]
    fn inner_scopes_need_both_marks() {
        let mut a = Allocator::new(8);
        let m0 = a.mark();
        let m1 = a.mark();
        a.between("gpu.inner", m0, m1);
        a.between("gpu.missing", m0, None);
        assert_eq!(a.scopes().len(), 1);
        assert_eq!(a.scopes()[0].level, ScopeLevel::Inner);
    }

    fn frame_ticks() -> (Vec<ScopeRecord>, Vec<u64>) {
        // Passes: cull 0..1 (0.1 ms), scene 2..3 (7.0 ms), resolve 4..5 (0.8 ms); frame pair
        // 6..7 over 8.0 ms; an inner scope between marks 8 and 9 within the scene.
        let scopes = vec![
            ScopeRecord { name: "gpu.cull", level: ScopeLevel::Pass, begin: 0, end: 1 },
            ScopeRecord { name: "gpu.scene", level: ScopeLevel::Pass, begin: 2, end: 3 },
            ScopeRecord { name: "gpu.depth_resolve", level: ScopeLevel::Pass, begin: 4, end: 5 },
            ScopeRecord { name: "gpu.scene.bricks", level: ScopeLevel::Inner, begin: 8, end: 9 },
        ];
        let mut t = vec![0u64; QUERIES as usize];
        // Ticks of 1 ns: 1 ms is 1e6 ticks.
        let ms = |x: f64| (x * 1e6) as u64;
        t[6] = ms(100.0);
        t[0] = ms(100.05);
        t[1] = ms(100.15);
        t[2] = ms(100.2);
        t[8] = ms(101.0);
        t[9] = ms(106.0);
        t[3] = ms(107.2);
        t[4] = ms(107.25);
        t[5] = ms(108.05);
        t[7] = ms(108.0 + 0.05);
        (scopes, t)
    }

    #[test]
    fn scopes_sum_to_the_frame_within_the_stated_band() {
        // Criterion (PR-G2, on synthetic ticks): the pass scopes' sum over the frame lies in
        // 0.85 to 1.02, and the inner scope is not added (it lies within the scene pass).
        let (scopes, ticks) = frame_ticks();
        let mut envelope = f64::INFINITY;
        let times = derive(0, &scopes, &ticks, 1.0, Some((6, 7)), Some(9.0), &mut envelope);
        assert_eq!(times.frame_source, FrameSource::Encoder);
        assert!((times.frame_ms - 8.05).abs() < 1e-9);
        let share = times.pass_share();
        assert!((0.85..=1.02).contains(&share), "share {share}");
        assert!((times.scope_ms("gpu.scene.bricks").unwrap() - 5.0).abs() < 1e-9);
        // Control: the hottest pass dropped from the code (its scope absent) falls below 0.85.
        let without: Vec<ScopeRecord> = scopes.iter().copied().filter(|s| s.name != "gpu.scene").collect();
        let mut envelope = f64::INFINITY;
        let missing = derive(0, &without, &ticks, 1.0, Some((6, 7)), Some(9.0), &mut envelope);
        assert!(missing.pass_share() < 0.85, "share {}", missing.pass_share());
    }

    /// Whether every scope of `times` lies inside the frame (`0 <= start` and `start + ms <= frame`),
    /// with a tick of slack for the encoder pair's own two timestamps.
    fn scopes_lie_in_the_frame(times: &GpuFrameTimes) -> bool {
        times.scopes.iter().all(|s| s.start_ms >= 0.0 && s.start_ms + s.ms <= times.frame_ms + 0.1)
    }

    #[test]
    fn scopes_are_placed_from_the_frame_start_for_a_timeline() {
        // Criterion (TASK-S25-44, written before the code): with the frame pair, a scope's start is
        // its first tick minus the pair's first tick (scene 100.2 - 100.0 = 0.2 ms, the inner scope
        // 1.0 ms), the inner scope lies inside the scene pass, and every scope lies inside the
        // frame. Without the pair the frame starts at the earliest pass (cull, 100.05), so the scene
        // is 0.15 ms in.
        let (scopes, ticks) = frame_ticks();
        let start = |times: &GpuFrameTimes, name: &str| {
            times.scopes.iter().find(|s| s.name == name).map(|s| s.start_ms).unwrap()
        };
        let mut envelope = f64::INFINITY;
        let with_pair = derive(0, &scopes, &ticks, 1.0, Some((6, 7)), Some(9.0), &mut envelope);
        assert!((start(&with_pair, "gpu.scene") - 0.2).abs() < 1e-6);
        assert!((start(&with_pair, "gpu.scene.bricks") - 1.0).abs() < 1e-6);
        let scene = with_pair.scopes.iter().find(|s| s.name == "gpu.scene").unwrap();
        let bricks = with_pair.scopes.iter().find(|s| s.name == "gpu.scene.bricks").unwrap();
        assert!(
            bricks.start_ms >= scene.start_ms && bricks.start_ms + bricks.ms <= scene.start_ms + scene.ms
        );
        assert!(scopes_lie_in_the_frame(&with_pair));
        let mut envelope = f64::INFINITY;
        let without_pair = derive(0, &scopes, &ticks, 1.0, None, Some(9.0), &mut envelope);
        assert!((start(&without_pair, "gpu.scene") - 0.15).abs() < 1e-6);
        assert!(scopes_lie_in_the_frame(&without_pair));
        // Control: the origin forgotten (starts left as raw ticks, 100 ms too late) puts scopes
        // outside the frame, and the check says so.
        let mut forgotten = with_pair.clone();
        for s in &mut forgotten.scopes {
            s.start_ms += 100.0;
        }
        assert!(!scopes_lie_in_the_frame(&forgotten));
    }

    #[test]
    fn without_encoder_timestamps_the_frame_is_the_passes_span() {
        let (scopes, ticks) = frame_ticks();
        let mut envelope = f64::INFINITY;
        let times = derive(0, &scopes, &ticks, 1.0, None, Some(9.0), &mut envelope);
        assert_eq!(times.frame_source, FrameSource::Passes);
        // First pass start 100.05, last pass end 108.05.
        assert!((times.frame_ms - 8.0).abs() < 1e-9, "{}", times.frame_ms);
    }

    #[test]
    fn the_alignment_envelope_is_the_smallest_slack_and_the_uncertainty_the_excess() {
        let (scopes, ticks) = frame_ticks();
        let mut envelope = f64::INFINITY;
        // Frame duration 8.05 ms. Slacks 1.95, 0.95 and 3.0 ms.
        let a = derive(0, &scopes, &ticks, 1.0, Some((6, 7)), Some(10.0), &mut envelope);
        let b = derive(1, &scopes, &ticks, 1.0, Some((6, 7)), Some(9.0), &mut envelope);
        let c = derive(2, &scopes, &ticks, 1.0, Some((6, 7)), Some(11.05), &mut envelope);
        assert!(
            (a.alignment.unwrap().uncertainty_ms - 0.0).abs() < 1e-9,
            "the first frame sets the envelope"
        );
        assert!((b.alignment.unwrap().envelope_ms - 0.95).abs() < 1e-9);
        assert!((c.alignment.unwrap().envelope_ms - 0.95).abs() < 1e-9, "the envelope does not rise");
        assert!(
            (c.alignment.unwrap().uncertainty_ms - 2.05).abs() < 1e-9,
            "{}",
            c.alignment.unwrap().uncertainty_ms
        );
        // A completion seen before the GPU's own duration clamps to no slack, not a negative.
        let early = derive(3, &scopes, &ticks, 1.0, Some((6, 7)), Some(1.0), &mut envelope);
        assert_eq!(early.alignment.unwrap().slack_ms, 0.0);
    }

    #[test]
    fn a_scope_whose_pass_never_ran_is_absent_not_a_pass_at_clock_zero() {
        // Criterion: scopes `cull` (queries 0, 1: never written, so 0 and 0) and `scene` (2, 3
        // at 100 ms on the GPU's clock, 7 ms long), with no encoder pair (the page): the frame is
        // 7 ms and the cull scope is not in the result. Mutant: without the filter in `derive` the
        // frame is the whole 100 ms and the share about 0.07 (the reviewer's repro).
        let scopes = vec![
            ScopeRecord { name: "gpu.cull", level: ScopeLevel::Pass, begin: 0, end: 1 },
            ScopeRecord { name: "gpu.scene", level: ScopeLevel::Pass, begin: 2, end: 3 },
        ];
        let mut ticks = vec![0u64; QUERIES as usize];
        ticks[2] = 100_000_000;
        ticks[3] = 107_000_000;
        let mut envelope = f64::INFINITY;
        let times = derive(0, &scopes, &ticks, 1.0, None, Some(9.0), &mut envelope);
        assert!((times.frame_ms - 7.0).abs() < 1e-9, "frame {}", times.frame_ms);
        assert!(times.scope_ms("gpu.cull").is_none());
        assert!((times.pass_share() - 1.0).abs() < 1e-9);
        // Control: a pass that did run at the start of the clock (end written) is kept.
        ticks[1] = 1_000;
        let kept = derive(0, &scopes, &ticks, 1.0, None, Some(9.0), &mut envelope);
        assert!(kept.scope_ms("gpu.cull").is_some());
    }

    #[test]
    fn no_work_done_instant_means_no_alignment_and_does_not_zero_the_envelope() {
        // Criterion: a frame read before the queue's callback ran has `alignment: None` and
        // leaves the envelope as it was (mutant: treating the missing instant as 0 ms gives slack
        // 0 and pins the envelope at 0 for every later frame).
        let (scopes, ticks) = frame_ticks();
        let mut envelope = f64::INFINITY;
        let first = derive(0, &scopes, &ticks, 1.0, Some((6, 7)), Some(10.0), &mut envelope);
        let unseen = derive(1, &scopes, &ticks, 1.0, Some((6, 7)), None, &mut envelope);
        assert!(unseen.alignment.is_none());
        assert!((envelope - first.alignment.unwrap().envelope_ms).abs() < 1e-12 && envelope > 1.0);
        let later = derive(2, &scopes, &ticks, 1.0, Some((6, 7)), Some(11.0), &mut envelope);
        assert!((later.alignment.unwrap().uncertainty_ms - 1.0).abs() < 1e-9);
    }

    #[test]
    fn results_read_together_are_all_kept_and_drained_oldest_first() {
        // Criterion: two frames read in one collect are both retrievable (reviewer finding 1);
        // `latest` alone keeps one. Mutant: `push` that only keeps the newest loses frame 3.
        let (scopes, ticks) = frame_ticks();
        let mut envelope = f64::INFINITY;
        let mut results = Results::default();
        for f in [3, 4] {
            results.push(derive(f, &scopes, &ticks, 1.0, Some((6, 7)), None, &mut envelope));
        }
        assert_eq!(results.latest().unwrap().frame, 4);
        let all = results.drain();
        assert_eq!(all.iter().map(|t| t.frame).collect::<Vec<_>>(), vec![3, 4]);
        assert!(results.drain().is_empty(), "taken once");
        // The bound: more than HISTORY waiting drops the oldest and counts it.
        for f in 0..(HISTORY as u64 + 5) {
            results.push(derive(f, &scopes, &ticks, 1.0, Some((6, 7)), None, &mut envelope));
        }
        assert_eq!(results.lost(), 5);
        assert_eq!(results.drain().first().unwrap().frame, 5);
    }
}
