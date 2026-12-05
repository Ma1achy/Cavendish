//! The Perfetto trace: Chrome's Trace Event Format (`docs/research/profiler.md` §6.5), openable at
//! <https://ui.perfetto.dev>. `X` complete events for spans (with their file, line and arguments),
//! `s`/`f` flow events for the work a thread hands to another, `C` counter events for gauges, `M`
//! metadata for thread names.
//!
//! The file stops at **100 MB (100,000,000 bytes) or 1,000,000 events**, whichever comes first (a
//! cap in bytes, since an event with its arguments is about 200 bytes of JSON); what is left out is
//! counted (`trace.dropped`) and the file is still valid JSON. The cap bounds every event, the
//! metadata, flows and gauges as much as the spans; they are written before the spans, so the cap
//! drops the *latest* spans first.

use std::collections::BTreeMap;
use std::io::{self, Write};

use super::analysis::Capture;

/// The limits on a trace file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceLimits {
    /// Bytes at which the file stops taking events.
    pub max_bytes: u64,
    /// Events at which the file stops taking events.
    pub max_events: u64,
}

/// 100 MB (decimal, 100,000,000 bytes: a mebibyte count would let the file pass 104 MB) and
/// 1,000,000 events.
pub const DEFAULT_LIMITS: TraceLimits = TraceLimits { max_bytes: 100_000_000, max_events: 1_000_000 };

/// Bytes kept back for the closing brackets and `otherData`.
const TAIL_RESERVE: u64 = 512;

/// What was written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceStats {
    /// Events written.
    pub events: u64,
    /// Bytes written.
    pub bytes: u64,
    /// Events (spans, flows, gauge samples) left out by the limits.
    pub dropped: u64,
}

/// A writer that counts what passes through it.
struct Counting<W: Write> {
    inner: W,
    bytes: u64,
}

impl<W: Write> Counting<W> {
    fn put(&mut self, text: &str) -> io::Result<()> {
        self.bytes += text.len() as u64;
        self.inner.write_all(text.as_bytes())
    }
}

/// Microseconds with nanosecond digits, from integer nanoseconds (no floating rounding).
fn micros(ns: u64) -> String {
    format!("{}.{:03}", ns / 1000, ns % 1000)
}

fn quoted(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"?\"".to_owned())
}

/// Writes `cap` as a trace to `out`, within `limits`.
///
/// # Errors
/// When `out` cannot be written.
pub fn write_trace<W: Write>(out: W, cap: &Capture, limits: TraceLimits) -> io::Result<TraceStats> {
    let mut w = Counting { inner: out, bytes: 0 };
    let mut events = 0u64;
    let mut first = true;
    w.put("{\"traceEvents\":[\n")?;
    let mut dropped = 0u64;
    let mut emit = |w: &mut Counting<W>, line: String, dropped: &mut u64| -> io::Result<()> {
        let len = line.len() as u64 + 2;
        if events >= limits.max_events || w.bytes + len + TAIL_RESERVE > limits.max_bytes {
            *dropped += 1;
            return Ok(());
        }
        if !first {
            w.put(",\n")?;
        }
        first = false;
        w.put(&line)?;
        events += 1;
        Ok(())
    };
    emit(
        &mut w,
        "{\"ph\":\"M\",\"name\":\"process_name\",\"pid\":1,\"tid\":0,\"args\":{\"name\":\"cav\"}}".into(),
        &mut dropped,
    )?;
    for (id, name) in cap.threads.iter().enumerate() {
        emit(
            &mut w,
            format!(
                "{{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":1,\"tid\":{id},\"args\":{{\"name\":{}}}}}",
                quoted(name)
            ),
            &mut dropped,
        )?;
    }
    for e in &cap.cross_thread {
        emit(
            &mut w,
            format!(
                "{{\"ph\":\"s\",\"cat\":\"adopt\",\"name\":\"adopt\",\"id\":{},\"pid\":1,\"tid\":{},\"ts\":{}}}",
                e.flow_id,
                e.parent_thread,
                micros(e.parent_start_ns)
            ),
            &mut dropped,
        )?;
        emit(
            &mut w,
            format!(
                "{{\"ph\":\"f\",\"bp\":\"e\",\"cat\":\"adopt\",\"name\":\"adopt\",\"id\":{},\"pid\":1,\"tid\":{},\"ts\":{}}}",
                e.flow_id,
                e.child_thread,
                micros(e.child_start_ns)
            ),
            &mut dropped,
        )?;
    }
    // Gauges: one sample a frame when the counts match, else spread over the run.
    let mut order: Vec<usize> = (0..cap.records.len()).collect();
    order.sort_by_key(|&i| (cap.records[i].start_ns, cap.records[i].depth));
    let frame_starts: Vec<u64> = cap
        .callsites
        .iter()
        .position(|c| c.name == "frame")
        .map(|id| {
            let mut v: Vec<u64> =
                cap.records.iter().filter(|r| r.callsite == id as u32).map(|r| r.start_ns).collect();
            v.sort_unstable();
            v
        })
        .unwrap_or_default();
    let (t0, t1) = order.first().zip(order.last()).map_or((0, 0), |(a, b)| {
        (
            cap.records[*a].start_ns,
            cap.records.iter().map(|r| r.start_ns + r.duration_ns).max().unwrap_or(cap.records[*b].start_ns),
        )
    });
    for g in &cap.gauges {
        let n = g.series.len() as u64;
        for (i, v) in g.series.iter().enumerate() {
            let ts = if g.series.len() == frame_starts.len() {
                frame_starts[i]
            } else if n > 1 {
                t0 + (t1 - t0) * i as u64 / (n - 1)
            } else {
                t0
            };
            emit(
                &mut w,
                format!(
                    "{{\"ph\":\"C\",\"name\":{},\"pid\":1,\"tid\":0,\"ts\":{},\"args\":{{\"value\":{}}}}}",
                    quoted(g.name),
                    micros(ts),
                    serde_json::Number::from_f64(*v).map_or_else(|| "0".to_owned(), |n| n.to_string())
                ),
                &mut dropped,
            )?;
        }
    }
    for &i in &order {
        // Once anything was left out, everything after it is too: the file keeps a prefix.
        if dropped > 0 {
            dropped += 1;
            continue;
        }
        let r = &cap.records[i];
        let meta = cap.callsites.get(r.callsite as usize);
        let line = format!(
            "{{\"ph\":\"X\",\"name\":{},\"cat\":\"{}\",\"pid\":1,\"tid\":{},\"ts\":{},\"dur\":{},\"args\":{{\"file\":{},\"line\":{},\"a0\":{},\"a1\":{}}}}}",
            quoted(meta.map_or("?", |m| m.name)),
            meta.map_or("?", |m| match m.level {
                cav_prof::Level::L0 => "L0",
                cav_prof::Level::L1 => "L1",
                cav_prof::Level::L2 => "L2",
            }),
            r.thread,
            micros(r.start_ns),
            micros(r.duration_ns),
            quoted(meta.map_or("?", |m| m.file)),
            meta.map_or(0, |m| m.line),
            r.args[0],
            r.args[1],
        );
        emit(&mut w, line, &mut dropped)?;
    }
    let mut other = BTreeMap::new();
    other.insert("trace.dropped", dropped);
    other.insert("records_lost", cap.records_lost);
    w.put(&format!(
        "\n],\"displayTimeUnit\":\"ms\",\"otherData\":{}}}\n",
        serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_owned())
    ))?;
    w.inner.flush()?;
    Ok(TraceStats { events, bytes: w.bytes, dropped })
}

/// Checks a parsed trace against the rules Perfetto's importer holds `X` events to: every event
/// has its fields, and on one thread's track the spans nest (a child inside its parent, siblings
/// apart). Returns every violation found, in the order of the file.
///
/// # Errors
/// The violations, as sentences.
#[cfg(test)]
pub fn check_trace(trace: &serde_json::Value) -> Result<(), Vec<String>> {
    let mut bad = Vec::new();
    let Some(events) = trace.get("traceEvents").and_then(|e| e.as_array()) else {
        return Err(vec!["no traceEvents array".to_owned()]);
    };
    // (start, end, name) in integer nanoseconds, by thread.
    let mut tracks: BTreeMap<i64, Vec<(i64, i64, String)>> = BTreeMap::new();
    for (n, e) in events.iter().enumerate() {
        let Some(ph) = e.get("ph").and_then(|p| p.as_str()) else {
            bad.push(format!("event {n} has no ph"));
            continue;
        };
        if ph == "X" {
            let (ts, dur, tid) = (
                e.get("ts").and_then(|v| v.as_f64()),
                e.get("dur").and_then(|v| v.as_f64()),
                e.get("tid").and_then(|v| v.as_i64()),
            );
            let (Some(ts), Some(dur), Some(tid)) = (ts, dur, tid) else {
                bad.push(format!("X event {n} lacks ts, dur or tid"));
                continue;
            };
            if ts < 0.0 || dur < 0.0 {
                bad.push(format!("X event {n} has a negative time"));
                continue;
            }
            let name = e.get("name").and_then(|v| v.as_str()).unwrap_or("?").to_owned();
            let start = (ts * 1000.0).round() as i64;
            tracks.entry(tid).or_default().push((start, start + (dur * 1000.0).round() as i64, name));
        }
    }
    for (tid, mut list) in tracks {
        list.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        let mut stack: Vec<(i64, i64, String)> = Vec::new();
        for (s, e, name) in list {
            while stack.last().is_some_and(|top| top.1 <= s) {
                stack.pop();
            }
            if let Some(top) = stack.last().filter(|top| e > top.1) {
                bad.push(format!(
                    "thread {tid}: `{name}` [{s}, {e}] ns overlaps `{}` [{}, {}] ns without nesting",
                    top.2, top.0, top.1
                ));
            }
            stack.push((s, e, name));
        }
    }
    if bad.is_empty() { Ok(()) } else { Err(bad) }
}
