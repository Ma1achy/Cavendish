//! The summary of a recording, `cav-profile/1`: JSON built from a [`Snapshot`], and the text form
//! drawn from that JSON (so the two cannot disagree).
//!
//! This is the subset of the schema of `docs/research/profiler.md` §6.2 that a snapshot holds:
//! `schema`, `build`, `host`, `run`, `frames`, `spans`, `counters`, `gauges`, `hotspots` and
//! `verdict`. `gpu`, `memory` and `slow_frames` are added by the tasks that measure them, as new
//! optional fields within `/1`. When `cav profile run` (TASK-S25-37) lands its writer, [`build`]
//! is the one function to replace.

use cav_engine::debug::Level;
use cav_prof::{CounterClass, Snapshot, SpanStats};
use serde_json::{Value, json};

use crate::ms;

/// The schema name a summary declares.
pub const SCHEMA: &str = "cav-profile/1";

/// The most bytes a summary's JSON has over an interface, unless the caller asks for less.
pub const MAX_SUMMARY_JSON_BYTES: usize = 16 * 1024;

/// The most lines a summary's text has.
pub const MAX_SUMMARY_LINES: usize = 40;

/// The frame budget a summary reports against, milliseconds. Information only: no exit code
/// follows from it here (`cav profile run --budget-ms` enforces one).
pub const BUDGET_MS: f64 = 1000.0 / 60.0;

/// What is known about a recording beyond the snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meta {
    /// What was recorded.
    pub level: Level,
    /// Wall time from start to stop, seconds.
    pub wall_s: f64,
    /// Frames the client bracketed ([`crate::frame`]) or the window drove.
    pub frames_driven: u64,
    /// The `frames` limit the recording was started with.
    pub frames_limit: Option<u32>,
    /// The `seconds` limit it was started with.
    pub seconds_limit: Option<f64>,
}

fn span_json(s: &SpanStats, total_self: u64) -> Value {
    json!({
        "id": s.id, "name": s.meta.name, "module": s.meta.module, "file": s.meta.file, "line": s.meta.line,
        "level": format!("{:?}", s.meta.level), "count": s.count,
        "total_ns": s.total_ns, "self_ns": s.self_ns, "work_ns": s.adopted_work_ns,
        "p50_ns": s.p50_ns, "p90_ns": s.p90_ns, "p99_ns": s.p99_ns, "max_ns": s.max_ns,
        "self_pct": if total_self == 0 { 0.0 } else { 100.0 * s.self_ns as f64 / total_self as f64 },
    })
}

/// The summary of `snapshot`: `cav-profile/1` JSON, spans by self time, largest first.
#[must_use]
pub fn build(snapshot: &Snapshot, meta: &Meta) -> Value {
    let mut spans: Vec<&SpanStats> = snapshot.spans.iter().collect();
    spans.sort_by(|a, b| b.self_ns.cmp(&a.self_ns).then_with(|| a.meta.name.cmp(b.meta.name)));
    let total_self: u64 = spans.iter().map(|s| s.self_ns).sum();
    let span_values: Vec<Value> = spans.iter().map(|s| span_json(s, total_self)).collect();

    let mut counters: Vec<_> = snapshot.counters.iter().collect();
    counters.sort_by_key(|c| c.name);
    let counter_values: Vec<Value> = counters
        .iter()
        .map(|c| {
            json!({"name": c.name, "class": if c.class == CounterClass::Work { "work" } else { "state" }, "value": c.value})
        })
        .collect();
    let mut gauges: Vec<_> = snapshot.gauges.iter().collect();
    gauges.sort_by_key(|g| g.name);
    let gauge_values: Vec<Value> = gauges
        .iter()
        .map(|g| json!({"name": g.name, "p50": g.p50, "p99": g.p99, "max": g.max, "last": g.last}))
        .collect();

    let budget_ns = (BUDGET_MS * 1.0e6) as u64;
    let over: Vec<_> = snapshot.frames.iter().filter(|f| f.duration_ns > budget_ns).collect();
    let mut slowest: Vec<_> = snapshot.frames.iter().collect();
    slowest.sort_by_key(|f| std::cmp::Reverse(f.duration_ns));
    let worst: Vec<Value> = slowest
        .iter()
        .take(3)
        .map(|f| {
            let top = f
                .spans
                .iter()
                .filter(|r| {
                    r.depth > 0
                        || snapshot.callsites.get(r.callsite as usize).is_some_and(|c| c.name != "frame")
                })
                .max_by_key(|r| r.duration_ns)
                .and_then(|r| snapshot.callsites.get(r.callsite as usize))
                .map(|c| c.name);
            json!({"frame": f.index, "ms": ms(f.duration_ns), "top_span": top})
        })
        .collect();

    let hotspots: Vec<Value> = spans
        .iter()
        .filter(|s| s.self_ns > 0)
        .take(5)
        .enumerate()
        .map(|(i, s)| {
            let pct = 100.0 * s.self_ns as f64 / total_self.max(1) as f64;
            json!({
                "rank": i + 1, "name": s.meta.name, "why": format!("{pct:.1}% of the recorded self time"),
                "self_pct": pct, "count": s.count, "file": s.meta.file, "line": s.meta.line,
            })
        })
        .collect();

    let frames_n = snapshot.total_frames;
    let top = spans.first().map_or_else(
        || "none".to_owned(),
        |s| format!("{}:{:.0}%self", s.meta.name, 100.0 * s.self_ns as f64 / total_self.max(1) as f64),
    );
    let verdict = format!(
        "PROFILE ok frames={frames_n} p50={:.2}ms p99={:.2}ms budget={BUDGET_MS:.1}ms(info) over={} top={top} rc=0",
        ms(snapshot.frame_p50_ns),
        ms(snapshot.frame_p99_ns),
        over.len(),
    );
    let build = cav_engine::build();
    let features: Vec<&str> = if cfg!(feature = "prof") { vec!["prof"] } else { Vec::new() };
    json!({
        "schema": SCHEMA,
        "build": {
            "git": build.revision, "dirty": build.dirty, "version": build.version,
            "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            "features": features,
        },
        "host": {
            "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
            "cores": std::thread::available_parallelism().map_or(0, std::num::NonZero::get),
            "threads": snapshot.threads,
        },
        "run": {
            "command": "profile start … profile stop", "tags": snapshot.tags,
            "params": {
                "level": format!("{:?}", meta.level).to_lowercase(),
                "frames_limit": meta.frames_limit, "seconds_limit": meta.seconds_limit,
                "frame": "one script run through the client (an MCP `command`, a `cav exec`), or one frame of the window",
            },
            "wall_s": meta.wall_s,
        },
        "frames": {
            "n": frames_n, "driven": meta.frames_driven, "budget_ms": BUDGET_MS, "budget_enforced": false,
            "p50_ms": ms(snapshot.frame_p50_ns), "p90_ms": ms(snapshot.frame_p90_ns),
            "p99_ms": ms(snapshot.frame_p99_ns), "max_ms": ms(snapshot.frame_max_ns),
            "ring": snapshot.frames.len(),
            "over_budget": {"n": over.len(), "worst": worst},
        },
        "spans": span_values,
        "counters": counter_values,
        "gauges": gauge_values,
        "hotspots": hotspots,
        "dropped": {"spans": snapshot.dropped_records},
        "verdict": {"text": verdict, "exit": 0},
    })
}

/// The text form of a summary built by [`build`], at most [`MAX_SUMMARY_LINES`] lines: the
/// verdict, the frame line, the top `top` spans by self time, the work counters, the state
/// counters and the gauges.
#[must_use]
pub fn text(summary: &Value, top: usize) -> String {
    let get = |v: &Value, k: &str| v[k].as_f64().unwrap_or(0.0);
    let mut lines = vec![summary["verdict"]["text"].as_str().unwrap_or("PROFILE ?").to_owned()];
    let f = &summary["frames"];
    lines.push(format!(
        "level={} wall={:.2}s frames={} (driven {}) p50={:.2} p90={:.2} p99={:.2} max={:.2} ms; over budget {} of the {} in the ring",
        summary["run"]["params"]["level"].as_str().unwrap_or("?"),
        get(&summary["run"], "wall_s"),
        f["n"], f["driven"],
        get(f, "p50_ms"), get(f, "p90_ms"), get(f, "p99_ms"), get(f, "max_ms"),
        f["over_budget"]["n"], f["ring"],
    ));
    let spans = summary["spans"].as_array().map_or(&[][..], Vec::as_slice);
    lines.push(format!(
        "top {} of {} spans by self time (name count self% total p50/p99 file:line):",
        top.min(spans.len()),
        spans.len()
    ));
    for s in spans.iter().take(top) {
        lines.push(format!(
            "  {} {} {:.1}% total {:.2}ms p50 {:.1}us p99 {:.1}us {}:{}",
            s["name"].as_str().unwrap_or("?"),
            s["count"],
            get(s, "self_pct"),
            get(s, "total_ns") / 1.0e6,
            get(s, "p50_ns") / 1.0e3,
            get(s, "p99_ns") / 1.0e3,
            s["file"].as_str().unwrap_or("?"),
            s["line"],
        ));
    }
    let counters = summary["counters"].as_array().map_or(&[][..], Vec::as_slice);
    for (class, room) in [("work", 10), ("state", 5)] {
        let of_class: Vec<&Value> = counters.iter().filter(|c| c["class"] == class).collect();
        if of_class.is_empty() {
            continue;
        }
        lines.push(format!(
            "{class} counters ({}{}):",
            of_class.len(),
            if class == "work" { ", exact" } else { ", timing-dependent" }
        ));
        for c in of_class.iter().take(room) {
            lines.push(format!("  {} {}", c["name"].as_str().unwrap_or("?"), c["value"]));
        }
        if of_class.len() > room {
            lines.push(format!("  … {} more (--json has them all)", of_class.len() - room));
        }
    }
    let gauges = summary["gauges"].as_array().map_or(&[][..], Vec::as_slice);
    if !gauges.is_empty() {
        lines.push(format!("gauges ({}):", gauges.len()));
        for g in gauges.iter().take(5) {
            lines.push(format!(
                "  {} p50 {} p99 {} max {}",
                g["name"].as_str().unwrap_or("?"),
                g["p50"],
                g["p99"],
                g["max"]
            ));
        }
    }
    lines.join("\n")
}
