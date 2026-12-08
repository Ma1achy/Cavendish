//! From a run's captured spans, counters and gauges to a [`Summary`]'s numbers: call paths, self
//! and wall time, the frame distribution, and the hot-spot report with its slow-frame
//! differential (`docs/research/profiler.md` §6.3). Pure functions of a [`Capture`], so the
//! rules are tested on planted data with no engine and no clock.
//!
//! Terms. A span's **self time** is its duration less the durations of spans nested directly
//! inside it on the same thread. A span's **wall** is the length of the union of its intervals over
//! all threads; its **work** is the sum of its durations; `work / wall` is how many threads were
//! inside it on average. **Instrumented self time** is the sum of every span's self time: the
//! denominator of every `self_pct`.

use std::collections::{BTreeMap, HashMap};

use cav_prof::scripts::{ScriptMode, classify_for_script};
use cav_prof::{
    CallsiteMeta, CounterClass, CounterSnapshot, CrossThreadEdge, GaugeSnapshot, SpanRecord, SpanStats,
};

use super::model::{
    Bound, CounterEntry, Frames, GaugeEntry, Hist, Hitch, Hotspot, OverBudget, PathEntry, SlowEntry,
    SlowFrames, SpanEntry, WorstFrame,
};

/// Everything a run captured, ready to analyse.
#[derive(Clone, Debug, Default)]
pub struct Capture {
    /// Callsite metadata by callsite id.
    pub callsites: Vec<CallsiteMeta>,
    /// Exact per-callsite totals and percentiles from the profiler's registry.
    pub spans: Vec<SpanStats>,
    /// Counters.
    pub counters: Vec<CounterSnapshot>,
    /// Gauges.
    pub gauges: Vec<GaugeSnapshot>,
    /// Thread names by profiler thread id.
    pub threads: Vec<String>,
    /// The run's `tag!`s.
    pub tags: BTreeMap<String, String>,
    /// Every span record kept, in any order.
    pub records: Vec<SpanRecord>,
    /// Cross-thread adoption links.
    pub cross_thread: Vec<CrossThreadEdge>,
    /// Span records lost before they reached `records`.
    pub records_lost: u64,
}

/// What the analysis needs to know about the run besides the capture.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Which script ran (decides which counters are `work`).
    pub script: ScriptMode,
    /// Threads the read's pool used.
    pub threads_used: u32,
    /// The frame budget, milliseconds.
    pub budget_ms: f64,
    /// Whether the budget is enforced.
    pub budget_enforced: bool,
    /// Frames the script was asked to fly (`0` for a script that draws none).
    pub frames_asked: u64,
}

/// The numbers of a summary that come from the capture.
#[derive(Clone, Debug)]
pub struct Analysis {
    /// The frame distribution.
    pub frames: Frames,
    /// Spans by self time, heaviest first.
    pub spans: Vec<SpanEntry>,
    /// Counters by name.
    pub counters: Vec<CounterEntry>,
    /// Gauges by name.
    pub gauges: Vec<GaugeEntry>,
    /// The hot-spot report.
    pub hotspots: Vec<Hotspot>,
    /// The slow-frame differential.
    pub slow_frames: SlowFrames,
}

/// Self time share (percent) at and above which a span is a hot spot (rule (a)).
pub const HOT_SELF_PCT: f64 = 3.0;
/// Calls at and above which a hot span is a death by a thousand calls (rule (b)).
pub const MANY_CALLS: u64 = 10_000;
/// A parallel step is serial when its workers kept fewer than this share of the threads busy
/// (rule (c)).
pub const SERIAL_SHARE: f64 = 0.5;
/// The wall share of the run above which a serial step is reported (rule (c)).
pub const SERIAL_MIN_WALL_SHARE: f64 = 0.05;
/// Frames needed before the slow-frame differential says anything (rule (d) 1).
pub const MIN_FRAMES: usize = 200;
/// The slow set's least size (rule (d) 2).
pub const MIN_SLOW: usize = 20;
/// The slow set's mean excess must be at least this many milliseconds (rule (d) 3)…
pub const MIN_EXCESS_MS: f64 = 0.5;
/// …and at least this many spreads.
pub const MIN_EXCESS_SIGMAS: f64 = 3.0;
/// A span explains the slow frames when its extra time is at least this many milliseconds (rule (d) 4)…
pub const MIN_ENTRY_MS: f64 = 0.25;
/// …and at least this share of the excess…
pub const MIN_ENTRY_SHARE: f64 = 0.20;
/// …and it led in at least this many slow frames.
pub const MIN_LED: u64 = 3;
/// A span-frame is an isolated hitch at this many times its span's median (rule (d) 5)…
pub const HITCH_RATIO: f64 = 3.0;
/// …and at least this many milliseconds, so that microsecond spans' noise is not listed.
pub const HITCH_MIN_MS: f64 = 0.25;
/// How many isolated hitches are listed.
pub const HITCHES_LISTED: usize = 5;

/// The lower edges of the frame histogram's bins, milliseconds.
pub const HIST_EDGES_MS: [f64; 18] =
    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.7, 20.0, 25.0, 33.3, 50.0, 100.0, 250.0];

/// The work counters that belong to a span, so that a hot span shows what it did per call
/// (`docs/research/profiler.md` §5). Each name is in `docs/profile/spans.md`.
pub const SPAN_COUNTERS: &[(&str, &[&str])] = &[
    ("read.tower", &["read.leaves_read", "read.nodes_visited", "read.kernel_calls", "read.series_terms"]),
    ("read.leaf_block", &["read.kernel_calls", "read.series_terms"]),
    ("read.walk", &["read.nodes_visited", "read.chunks_opened"]),
    ("read.world", &["read.leaves_read", "read.nodes_visited", "read.chunks_opened"]),
    ("octree.build", &["octree.nodes_built"]),
    ("octree.update", &["octree.nodes_built"]),
    ("bake.signal", &["bake.shots", "bake.steps"]),
    ("chunk.voxelise", &["world.chunks_made"]),
    ("render.encode", &["gpu.draw_calls", "gpu.dispatches", "gpu.passes", "gpu.bytes_uploaded"]),
    ("render.prepare", &["gpu.bytes_uploaded", "gpu.buffers_created"]),
    ("chunk.mesh", &["mesh.vertices", "mesh.chunks_meshed"]),
];

/// One kept span record with the structure the analysis found for it.
struct Node {
    callsite: u32,
    thread: u16,
    start: u64,
    end: u64,
    self_ns: u64,
    /// Self time of this node and everything below it, on any thread (nested or adopted).
    tree_ns: u64,
    path: u32,
}

/// Analyses a capture.
#[must_use]
pub fn analyse(cap: &Capture, set: &Settings) -> Analysis {
    let (nodes, paths) = structure(cap);
    let spans = span_entries(cap, &nodes, &paths);
    let frame_data = frame_data(cap, &nodes);
    let frames = frames_of(cap, set, &frame_data, &spans);
    let counters = counter_entries(cap, set.script);
    let gauges = cap
        .gauges
        .iter()
        .map(|g| GaugeEntry { name: g.name.to_owned(), count: g.count, p50: g.p50, p99: g.p99, max: g.max })
        .collect();
    let slow_frames = slow_frames_of(cap, &frame_data);
    let hotspots = hotspots_of(cap, set, &spans, &slow_frames);
    Analysis { frames, spans, counters, gauges, hotspots, slow_frames }
}

/// Finds each record's parent on its own thread (by time containment) and across threads (by the
/// adoption links), computes self times and interns call paths. Returns the nodes and the interned
/// paths as `(parent path, callsite)`.
fn structure(cap: &Capture) -> (Vec<Node>, Vec<(u32, u32)>) {
    let mut order: Vec<usize> = (0..cap.records.len()).collect();
    order.sort_by_key(|&i| {
        let r = &cap.records[i];
        (r.thread, r.start_ns, r.depth, std::cmp::Reverse(r.duration_ns))
    });
    let mut nodes: Vec<Node> = Vec::with_capacity(order.len());
    let mut parent: Vec<usize> = Vec::with_capacity(order.len());
    let mut children_ns: Vec<u64> = Vec::with_capacity(order.len());
    let mut stack: Vec<usize> = Vec::new();
    let mut thread = u16::MAX;
    for &i in &order {
        let r = &cap.records[i];
        if r.thread != thread {
            thread = r.thread;
            stack.clear();
        }
        let end = r.start_ns.saturating_add(r.duration_ns);
        // Sorted by start, so the top contains this record exactly when it does not end first.
        while stack.last().is_some_and(|&top| nodes[top].end < end) {
            stack.pop();
        }
        let at = nodes.len();
        let up = stack.last().copied().unwrap_or(usize::MAX);
        if up != usize::MAX {
            children_ns[up] = children_ns[up].saturating_add(r.duration_ns);
        }
        nodes.push(Node {
            callsite: r.callsite,
            thread: r.thread,
            start: r.start_ns,
            end,
            self_ns: r.duration_ns,
            tree_ns: 0,
            path: u32::MAX,
        });
        parent.push(up);
        children_ns.push(0);
        stack.push(at);
    }
    for (node, child) in nodes.iter_mut().zip(&children_ns) {
        node.self_ns = node.self_ns.saturating_sub(*child);
    }
    // Adoption links: a worker's root span hangs under the span that handed it the work.
    let mut wanted: HashMap<(u16, u64, u32), usize> = HashMap::new();
    for e in &cap.cross_thread {
        wanted.insert((e.parent_thread, e.parent_start_ns, e.parent_callsite), usize::MAX);
    }
    if !wanted.is_empty() {
        for (at, n) in nodes.iter().enumerate() {
            if let Some(slot) = wanted.get_mut(&(n.thread, n.start, n.callsite)).filter(|s| **s == usize::MAX)
            {
                *slot = at;
            }
        }
    }
    let mut adopted: HashMap<(u16, u64), usize> = HashMap::new();
    for e in &cap.cross_thread {
        let up = wanted.get(&(e.parent_thread, e.parent_start_ns, e.parent_callsite)).copied();
        if let Some(up) = up.filter(|u| *u != usize::MAX) {
            adopted.insert((e.child_thread, e.child_start_ns), up);
        }
    }
    // Work below each node: later starts first, so a child is added before its parent is used.
    let up_of = |at: usize, nodes: &[Node]| {
        if parent[at] == usize::MAX {
            adopted.get(&(nodes[at].thread, nodes[at].start)).copied().unwrap_or(usize::MAX)
        } else {
            parent[at]
        }
    };
    for n in &mut nodes {
        n.tree_ns = n.self_ns;
    }
    let mut by_start: Vec<usize> = (0..nodes.len()).collect();
    by_start.sort_by_key(|&i| std::cmp::Reverse((nodes[i].start, i)));
    for &i in &by_start {
        let up = up_of(i, &nodes);
        if up != usize::MAX && up != i {
            let t = nodes[i].tree_ns;
            nodes[up].tree_ns += t;
        }
    }
    let mut interned: HashMap<(u32, u32), u32> = HashMap::new();
    let mut list: Vec<(u32, u32)> = Vec::new();
    for at in 0..nodes.len() {
        if nodes[at].path != u32::MAX {
            continue;
        }
        // Climb to a node with a path (or a root), then assign on the way down.
        let mut chain = vec![at];
        let mut cur = at;
        let mut guard = 0;
        loop {
            let up = if parent[cur] != usize::MAX {
                parent[cur]
            } else {
                adopted.get(&(nodes[cur].thread, nodes[cur].start)).copied().unwrap_or(usize::MAX)
            };
            guard += 1;
            if up == usize::MAX || guard > 128 || chain.contains(&up) {
                break;
            }
            if nodes[up].path != u32::MAX {
                chain.push(up);
                break;
            }
            chain.push(up);
            cur = up;
        }
        let mut above = u32::MAX;
        for &c in chain.iter().rev() {
            if nodes[c].path != u32::MAX {
                above = nodes[c].path;
                continue;
            }
            let key = (above, nodes[c].callsite);
            let id = *interned.entry(key).or_insert_with(|| {
                list.push(key);
                (list.len() - 1) as u32
            });
            nodes[c].path = id;
            above = id;
        }
    }
    (nodes, list)
}

/// The names along an interned path, root first, joined with ` > `.
fn path_string(cap: &Capture, list: &[(u32, u32)], mut id: u32) -> String {
    let mut names = Vec::new();
    let mut guard = 0;
    while id != u32::MAX && guard < 128 {
        let (up, callsite) = list[id as usize];
        names.push(cap.callsites.get(callsite as usize).map_or("?", |c| c.name));
        id = up;
        guard += 1;
    }
    names.reverse();
    names.join(" > ")
}

fn level_name(c: &CallsiteMeta) -> &'static str {
    match c.level {
        cav_prof::Level::L0 => "L0",
        cav_prof::Level::L1 => "L1",
        cav_prof::Level::L2 => "L2",
    }
}

/// Length of the union of the intervals `(start, end)`, which must be sorted by start.
fn union_len(sorted: &[(u64, u64)]) -> u64 {
    let (mut total, mut reach) = (0u64, 0u64);
    for &(s, e) in sorted {
        let s = s.max(reach);
        if e > s {
            total += e - s;
            reach = e;
        }
    }
    total
}

fn span_entries(cap: &Capture, nodes: &[Node], paths: &[(u32, u32)]) -> Vec<SpanEntry> {
    let mut intervals: HashMap<u32, Vec<(u64, u64)>> = HashMap::new();
    let mut by_path: HashMap<(u32, u32), (u64, u64)> = HashMap::new();
    let mut tree: HashMap<u32, u64> = HashMap::new();
    for n in nodes {
        *tree.entry(n.callsite).or_default() += n.tree_ns;
        intervals.entry(n.callsite).or_default().push((n.start, n.end));
        let slot = by_path.entry((n.callsite, n.path)).or_default();
        slot.0 += n.self_ns;
        slot.1 += 1;
    }
    let mut path_lists: HashMap<u32, Vec<(u32, u64, u64)>> = HashMap::new();
    for ((callsite, path), (self_ns, count)) in by_path {
        path_lists.entry(callsite).or_default().push((path, self_ns, count));
    }
    let total_self: u64 = cap.spans.iter().map(|s| s.self_ns).sum();
    let counter_value = |name: &str| cap.counters.iter().find(|c| c.name == name).map(|c| c.value);
    let mut out: Vec<SpanEntry> = cap
        .spans
        .iter()
        .map(|s| {
            let mut iv = intervals.remove(&s.id).unwrap_or_default();
            iv.sort_unstable();
            let work: u64 = iv.iter().map(|(a, b)| b - a).sum();
            let wall = union_len(&iv);
            let tree_work = tree.get(&s.id).copied().unwrap_or(0);
            let mut list = path_lists.remove(&s.id).unwrap_or_default();
            list.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut counters_per_call = BTreeMap::new();
            if let Some((_, names)) = SPAN_COUNTERS.iter().find(|(n, _)| *n == s.meta.name) {
                for name in *names {
                    if let Some(v) = counter_value(name) {
                        counters_per_call.insert((*name).to_owned(), v as f64 / s.count.max(1) as f64);
                    }
                }
            }
            SpanEntry {
                id: s.id,
                name: s.meta.name.to_owned(),
                module: s.meta.module.to_owned(),
                file: s.meta.file.to_owned(),
                line: s.meta.line,
                level: level_name(&s.meta).to_owned(),
                count: s.count,
                total_ns: s.total_ns,
                self_ns: s.self_ns,
                work_ns: work,
                wall_ns: wall,
                parallelism: (wall > 0).then(|| work as f64 / wall as f64),
                tree_work_ns: tree_work,
                busy_threads: (wall > 0).then(|| tree_work as f64 / wall as f64),
                p50_ns: s.p50_ns,
                p90_ns: s.p90_ns,
                p99_ns: s.p99_ns,
                max_ns: s.max_ns,
                self_pct: if total_self == 0 { 0.0 } else { 100.0 * s.self_ns as f64 / total_self as f64 },
                counters_per_call,
                paths: list
                    .into_iter()
                    .take(3)
                    .map(|(p, self_ns, count)| PathEntry { path: path_string(cap, paths, p), self_ns, count })
                    .collect(),
            }
        })
        .collect();
    out.sort_by(|a, b| b.self_ns.cmp(&a.self_ns).then_with(|| a.name.cmp(&b.name)));
    out
}

/// The frames of a run and what happened in each, on the frame's own thread.
struct FrameData {
    /// Frame durations, nanoseconds, in run order.
    dur_ns: Vec<u64>,
    /// Per callsite, its self time in each frame, nanoseconds.
    self_by_callsite: BTreeMap<u32, Vec<u64>>,
}

fn frame_data(cap: &Capture, nodes: &[Node]) -> FrameData {
    let Some(frame_id) = cap.callsites.iter().position(|c| c.name == "frame").map(|i| i as u32) else {
        return FrameData { dur_ns: Vec::new(), self_by_callsite: BTreeMap::new() };
    };
    let mut frames: Vec<&Node> = nodes.iter().filter(|n| n.callsite == frame_id).collect();
    frames.sort_by_key(|n| n.start);
    let thread = frames.first().map_or(0, |n| n.thread);
    frames.retain(|n| n.thread == thread);
    let starts: Vec<u64> = frames.iter().map(|n| n.start).collect();
    let mut by: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
    for n in nodes.iter().filter(|n| n.thread == thread) {
        let f = starts.partition_point(|s| *s <= n.start);
        if f == 0 {
            continue;
        }
        let f = f - 1;
        if n.start >= frames[f].end {
            continue;
        }
        by.entry(n.callsite).or_insert_with(|| vec![0; frames.len()])[f] += n.self_ns;
    }
    FrameData { dur_ns: frames.iter().map(|n| n.end - n.start).collect(), self_by_callsite: by }
}

/// The value at nearest-rank percentile `p` (0 to 1) of ascending `sorted`.
#[must_use]
pub fn nearest_rank(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let k = ((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    sorted[k - 1]
}

fn frames_of(cap: &Capture, set: &Settings, fd: &FrameData, spans: &[SpanEntry]) -> Frames {
    let ms: Vec<f64> = fd.dur_ns.iter().map(|d| *d as f64 * 1e-6).collect();
    let mut sorted = ms.clone();
    sorted.sort_by(f64::total_cmp);
    let n = ms.len();
    let mean = if n == 0 { 0.0 } else { ms.iter().sum::<f64>() / n as f64 };
    let mut counts = vec![0u64; HIST_EDGES_MS.len()];
    for v in &ms {
        let bin = HIST_EDGES_MS.partition_point(|e| *e <= *v).saturating_sub(1);
        counts[bin] += 1;
    }
    let over: Vec<usize> = (0..n).filter(|&i| ms[i] > set.budget_ms).collect();
    let mut worst: Vec<usize> = over.clone();
    worst.sort_by(|a, b| ms[*b].total_cmp(&ms[*a]));
    worst.truncate(5);
    let worst = worst
        .into_iter()
        .map(|f| {
            let top = fd
                .self_by_callsite
                .iter()
                .max_by_key(|(_, v)| v[f])
                .and_then(|(id, _)| cap.callsites.get(*id as usize))
                .map_or("frame", |c| c.name);
            WorstFrame { frame: f as u64, ms: ms[f], top_span: top.to_owned() }
        })
        .collect();
    let frame_total: u64 = fd.dur_ns.iter().sum();
    let submit = spans.iter().find(|s| s.name == "frame.submit").map(|s| s.self_ns);
    let bound = match submit {
        None => Bound::Unknown,
        Some(_) if frame_total == 0 => Bound::Unknown,
        Some(t) if t as f64 >= 0.5 * frame_total as f64 => Bound::Gpu,
        Some(_) => Bound::Cpu,
    };
    let all_self: u64 = spans.iter().map(|s| s.self_ns).sum();
    let read_self: u64 = spans.iter().filter(|s| s.name.starts_with("read.")).map(|s| s.self_ns).sum();
    Frames {
        n: n as u64,
        budget_ms: set.budget_ms,
        budget_enforced: set.budget_enforced,
        hist: Hist { edges_ms: HIST_EDGES_MS.to_vec(), counts },
        mean_ms: mean,
        p50_ms: nearest_rank(&sorted, 0.50),
        p90_ms: nearest_rank(&sorted, 0.90),
        p99_ms: nearest_rank(&sorted, 0.99),
        max_ms: sorted.last().copied().unwrap_or(0.0),
        over_budget: OverBudget {
            n: over.len() as u64,
            fraction: if n == 0 { 0.0 } else { over.len() as f64 / n as f64 },
            worst,
        },
        bound,
        asked: set.frames_asked,
        stopped_early: set.frames_asked > n as u64,
        read_share: if all_self == 0 { 0.0 } else { read_self as f64 / all_self as f64 },
    }
}

fn counter_entries(cap: &Capture, script: ScriptMode) -> Vec<CounterEntry> {
    let mut out: Vec<CounterEntry> = cap
        .counters
        .iter()
        .map(|c| CounterEntry {
            name: c.name.to_owned(),
            class: match classify_for_script(script, c) {
                CounterClass::Work => "work",
                CounterClass::State => "state",
            }
            .to_owned(),
            unit: cav_prof::scripts::rule_for_counter(c.name).map_or("", |r| r.unit).to_owned(),
            value: c.value,
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn slow_frames_of(cap: &Capture, fd: &FrameData) -> SlowFrames {
    let n = fd.dur_ns.len();
    let empty = |status: String| SlowFrames {
        status,
        n_slow: 0,
        excess_ms: 0.0,
        spread_ms: 0.0,
        distinct: false,
        entries: Vec::new(),
        isolated_hitches: Vec::new(),
    };
    if n == 0 {
        return empty("no frames (this script draws none)".to_owned());
    }
    if n < MIN_FRAMES {
        return empty(format!("too few frames ({n})"));
    }
    let ms: Vec<f64> = fd.dur_ns.iter().map(|d| *d as f64 * 1e-6).collect();
    let n_slow = MIN_SLOW.max(n / 100);
    let mut by_time: Vec<usize> = (0..n).collect();
    by_time.sort_by(|a, b| ms[*b].total_cmp(&ms[*a]).then(a.cmp(b)));
    let slow: Vec<usize> = by_time[..n_slow].to_vec();
    let mut is_slow = vec![false; n];
    for &f in &slow {
        is_slow[f] = true;
    }
    let others: Vec<usize> = (0..n).filter(|f| !is_slow[*f]).collect();
    let mean_of =
        |idx: &[usize], v: &dyn Fn(usize) -> f64| idx.iter().map(|&f| v(f)).sum::<f64>() / idx.len() as f64;
    let excess = mean_of(&slow, &|f| ms[f]) - mean_of(&others, &|f| ms[f]);
    let mut other_ms: Vec<f64> = others.iter().map(|&f| ms[f]).collect();
    other_ms.sort_by(f64::total_cmp);
    let med = median(&other_ms);
    let mut dev: Vec<f64> = other_ms.iter().map(|v| (v - med).abs()).collect();
    dev.sort_by(f64::total_cmp);
    let sigma = 1.4826 * median(&dev);
    let distinct = excess >= MIN_EXCESS_MS.max(MIN_EXCESS_SIGMAS * sigma);
    let name_of = |id: u32| cap.callsites.get(id as usize).map_or("?", |c| c.name).to_owned();

    // Isolated hitches: a span's time in one frame at three times its median or more.
    let mut hitches: Vec<Hitch> = Vec::new();
    let mut medians: BTreeMap<u32, f64> = BTreeMap::new();
    for (&id, per) in &fd.self_by_callsite {
        let mut v: Vec<f64> = per.iter().map(|d| *d as f64 * 1e-6).collect();
        v.sort_by(f64::total_cmp);
        let m = median(&v);
        medians.insert(id, m);
        if m <= 0.0 {
            continue;
        }
        for (f, d) in per.iter().enumerate() {
            let t = *d as f64 * 1e-6;
            if t >= HITCH_MIN_MS && t >= HITCH_RATIO * m {
                hitches.push(Hitch { span: name_of(id), frame: f as u64, ms: t, ratio_to_p50: t / m });
            }
        }
    }
    hitches.sort_by(|a, b| b.ms.total_cmp(&a.ms).then(a.frame.cmp(&b.frame)));
    hitches.truncate(HITCHES_LISTED);

    if !distinct {
        let mut s = empty(format!(
            "slow frames not distinct: +{excess:.1} ms, {:.1} sigma",
            if sigma > 0.0 { excess / sigma } else { f64::INFINITY }
        ));
        s.n_slow = n_slow as u64;
        s.excess_ms = excess;
        s.spread_ms = sigma;
        s.isolated_hitches = hitches;
        return s;
    }
    // Who led in each slow frame: the span furthest over its own median.
    let mut led: BTreeMap<u32, u64> = BTreeMap::new();
    for &f in &slow {
        let lead = fd
            .self_by_callsite
            .iter()
            .map(|(&id, per)| (id, per[f] as f64 * 1e-6 - medians[&id]))
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        if let Some((id, _)) = lead {
            *led.entry(id).or_default() += 1;
        }
    }
    let mut entries: Vec<SlowEntry> = fd
        .self_by_callsite
        .iter()
        .filter_map(|(&id, per)| {
            let extra =
                mean_of(&slow, &|f| per[f] as f64 * 1e-6) - mean_of(&others, &|f| per[f] as f64 * 1e-6);
            let led = led.get(&id).copied().unwrap_or(0);
            (extra >= MIN_ENTRY_MS && extra >= MIN_ENTRY_SHARE * excess && led >= MIN_LED).then(|| {
                SlowEntry {
                    name: name_of(id),
                    extra_ms: extra,
                    share_of_excess: extra / excess,
                    slow_frames_led: led,
                }
            })
        })
        .collect();
    entries.sort_by(|a, b| b.extra_ms.total_cmp(&a.extra_ms).then_with(|| a.name.cmp(&b.name)));
    SlowFrames {
        status: "ok".into(),
        n_slow: n_slow as u64,
        excess_ms: excess,
        spread_ms: sigma,
        distinct: true,
        entries,
        isolated_hitches: hitches,
    }
}

fn hotspots_of(cap: &Capture, set: &Settings, spans: &[SpanEntry], slow: &SlowFrames) -> Vec<Hotspot> {
    let _ = cap;
    let mut out: Vec<Hotspot> = Vec::new();
    let heaviest = |s: &SpanEntry| s.paths.first().map_or_else(|| s.name.clone(), |p| p.path.clone());
    let make = |s: &SpanEntry, rule: &str, why: String| Hotspot {
        rank: 0,
        rule: rule.to_owned(),
        name: s.name.clone(),
        why,
        self_pct: s.self_pct,
        count: s.count,
        path: heaviest(s),
        file: s.file.clone(),
        line: s.line,
        counters_per_call: s.counters_per_call.clone(),
    };
    // (a) and (b): spans arrive heaviest first.
    for s in spans.iter().filter(|s| s.self_pct >= HOT_SELF_PCT) {
        if s.count >= MANY_CALLS {
            out.push(make(
                s,
                "many-calls",
                format!(
                    "{:.1} % of self time in {} calls: reduce the count or the grain",
                    s.self_pct, s.count
                ),
            ));
        } else {
            out.push(make(s, "self", format!("{:.1} % of self time", s.self_pct)));
        }
    }
    // (c): a parallel step whose workers kept under half the threads busy.
    let run_wall: u64 = spans
        .iter()
        .filter(|s| s.name == "frame")
        .map(|s| s.total_ns)
        .sum::<u64>()
        .max(spans.iter().map(|s| s.wall_ns).max().unwrap_or(0));
    for s in spans {
        let Some(stats) = cap.spans.iter().find(|x| x.id == s.id) else { continue };
        if stats.adopted_work_ns == 0 || s.total_ns == 0 || run_wall == 0 {
            continue;
        }
        let Some(busy) = s.busy_threads else { continue };
        let wall_share = s.wall_ns as f64 / run_wall as f64;
        if wall_share >= SERIAL_MIN_WALL_SHARE && busy < SERIAL_SHARE * f64::from(set.threads_used) {
            out.push(make(
                s,
                "serial",
                format!(
                    "{:.1} % of the run's wall with {busy:.1} of {} threads busy: a serial section",
                    100.0 * wall_share,
                    set.threads_used
                ),
            ));
        }
    }
    // (d): the slow-frame differential's entries.
    for e in &slow.entries {
        if let Some(s) = spans.iter().find(|s| s.name == e.name) {
            out.push(make(
                s,
                "slow-frames",
                format!(
                    "+{:.2} ms a slow frame ({:.0} % of the excess), the largest in {} of {}",
                    e.extra_ms,
                    100.0 * e.share_of_excess,
                    e.slow_frames_led,
                    slow.n_slow
                ),
            ));
        }
    }
    for (i, h) in out.iter_mut().enumerate() {
        h.rank = i as u32 + 1;
    }
    out
}
