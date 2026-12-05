//! `cav-debug`: what lets the console, `cav debug`, the MCP tools and the window read the
//! profiler, so that every interface answers the same way.
//!
//! ## What this crate is for
//! `cav-engine` owns the debug table (`ui/debug.ron`), the console lines and the `cav-debug/1`
//! forms, but is held by a source scan never to read the profiler's values (so that profiling
//! cannot change a number). The reading is done here: a [`Host`] the client installs
//! ([`install`]) answers a counter set from `cav-prof`'s counters and gauges, and runs the
//! `profile` verbs: start and stop a recording, keep its [`Snapshot`](cav_prof::Snapshot), and
//! answer with its summary (`cav-profile/1`, [`summary`]), one span's tree ([`span`]) or two saved
//! summaries compared ([`diff`]). Every answer has a JSON form and a short text form drawn from
//! that JSON, and a stated cap ([`cav_engine::debug::cap_json`], [`cav_engine::debug::cap_text`]).
//!
//! ## What it may depend on
//! `cav-engine` (for the host trait and the caps), `cav-prof` (the readings), `serde_json` and
//! `web-time` (a clock that also runs in a page). Nothing that draws; no `unsafe`.
//!
//! ## What "a frame" is here
//! A recording counts frames. The window's loop brackets each of its frames itself; a client
//! with no loop (`cav exec`, the MCP server) brackets each *script it runs* with [`frame`], so
//! "frames driven" is the number of scripts run while recording.
//!
//! The profiler is a process-wide singleton (`cav-prof`), so a recording is too: one lives in a
//! static here, and a [`Host`] is a handle on it.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod diff;
pub mod span;
pub mod summary;

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use cav_engine::Engine;
use cav_engine::debug::{
    CounterReading, CounterSet, DebugHost, GaugeReading, Level, ProfileRequest, Reading, cap_json, cap_text,
};
use cav_prof::State;
use serde_json::json;
use web_time::Instant;

pub use summary::{MAX_SUMMARY_JSON_BYTES, MAX_SUMMARY_LINES, Meta};

/// The most bytes a `profile span` JSON answer has, unless the caller asks for less.
pub const MAX_SPAN_JSON_BYTES: usize = 32 * 1024;

/// The most nodes a span tree has: the tree says when it was cut here.
pub const MAX_SPAN_NODES: usize = 200;

/// The most bytes of a saved summary this crate reads back for a diff.
pub const MAX_SUMMARY_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// What was kept of a stopped recording.
struct Kept {
    snapshot: cav_prof::Snapshot,
    meta: Meta,
}

/// The process's recording.
#[derive(Default)]
struct Rec {
    /// Set while recording.
    running: Option<Running>,
    kept: Option<Kept>,
    /// Per counter set: when it was last read and the values then.
    reads: Vec<(String, Instant, HashMap<String, u64>)>,
}

struct Running {
    level: Level,
    started: Instant,
    frames: u64,
    frames_limit: Option<u32>,
    seconds_limit: Option<f64>,
    /// Set by `start`: the frame that is open when it runs began with the profiler off, so a
    /// client that brackets its own frames (the window) must not count that one.
    partial: bool,
}

static REC: Mutex<Rec> = Mutex::new(Rec { running: None, kept: None, reads: Vec::new() });

fn rec() -> MutexGuard<'static, Rec> {
    REC.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Installs a [`Host`] in `engine`: after this its `debug dump` and `profile` lines read the
/// profiler.
pub fn install(engine: &mut Engine) {
    engine.set_debug_host(Box::new(Host));
}

/// Runs `body` as one frame of a recording: the profiler's frame begins and ends around it, the
/// recording counts it, and a `frames` or `seconds` limit set by `profile start` stops the
/// recording when reached. With no recording it only runs `body`.
pub fn frame<R>(body: impl FnOnce() -> R) -> R {
    if rec().running.is_none() {
        return body();
    }
    cav_prof::begin_frame();
    let out = body();
    cav_prof::end_frame();
    frame_over(true);
    out
}

/// Counts a frame that has just ended (`cav_prof::end_frame`) in the recording, if one runs, and
/// stops the recording when its `frames` or `seconds` limit is reached. A client that brackets
/// its own frames, as the window does, calls this after each; [`frame`] does it for its own.
///
/// A `profile start` typed during a frame began that frame with the profiler off, so the frame is
/// not counted: the recording is cleared as it ends and starts clean with the next.
pub fn frame_ended() {
    frame_over(false);
}

fn frame_over(bracketed: bool) {
    let mut rec = rec();
    if let Some(run) = rec.running.as_mut() {
        if !bracketed && std::mem::take(&mut run.partial) {
            let level = run.level;
            cav_prof::reset();
            cav_prof::set_state(match level {
                Level::Counters => State::Counters,
                Level::Spans => State::Spans,
                Level::Detail => State::Detail,
            });
            return;
        }
        run.frames += 1;
        let over_frames = run.frames_limit.is_some_and(|n| run.frames >= u64::from(n));
        let over_time = run.seconds_limit.is_some_and(|s| run.started.elapsed().as_secs_f64() >= s);
        if over_frames || over_time {
            stop_locked(&mut rec);
        }
    }
}

/// Whether this build records anything: false when `cav-prof` is compiled out.
fn compiled_in() -> bool {
    static IN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *IN.get_or_init(|| {
        let before = cav_prof::state();
        cav_prof::set_state(State::Counters);
        let on = cav_prof::state() != State::Off;
        cav_prof::set_state(before);
        on
    })
}

/// The word the profiler's state goes by in answers.
fn word(state: State) -> &'static str {
    if !compiled_in() {
        return "compiled-out";
    }
    match state {
        State::Off => "off",
        State::Counters => "counters",
        State::Spans => "spans",
        State::Detail => "detail",
    }
}

fn stop_locked(rec: &mut Rec) -> Option<()> {
    let run = rec.running.take()?;
    cav_prof::flush_current_thread();
    cav_prof::set_state(State::Off);
    let snapshot = cav_prof::snapshot();
    rec.kept = Some(Kept {
        snapshot,
        meta: Meta {
            level: run.level,
            wall_s: run.started.elapsed().as_secs_f64(),
            frames_driven: run.frames,
            frames_limit: run.frames_limit,
            seconds_limit: run.seconds_limit,
        },
    });
    Some(())
}

/// The host: a handle on the process's recording, installed by [`install`].
#[derive(Debug, Default, Clone, Copy)]
pub struct Host;

impl DebugHost for Host {
    fn counters(&mut self, set: &CounterSet) -> Result<Reading, String> {
        let state = cav_prof::state();
        let snapshot = cav_prof::snapshot();
        let starts = |name: &str, prefixes: &[String]| prefixes.iter().any(|p| name.starts_with(p.as_str()));
        let key = set.counters.join(",");
        let now = Instant::now();
        let mut rec = rec();
        let before = rec.reads.iter().position(|(k, ..)| *k == key).map(|at| rec.reads.swap_remove(at));
        let interval_s = before.as_ref().map_or(0.0, |(_, at, _)| now.duration_since(*at).as_secs_f64());
        let previous = before.map(|(_, _, values)| values).unwrap_or_default();
        let counters: Vec<CounterReading> = snapshot
            .counters
            .iter()
            .filter(|c| starts(c.name, &set.counters))
            .map(|c| CounterReading {
                name: c.name.to_owned(),
                class: match c.class {
                    cav_prof::CounterClass::Work => "work",
                    cav_prof::CounterClass::State => "state",
                }
                .to_owned(),
                value: c.value,
                delta: c.value.saturating_sub(previous.get(c.name).copied().unwrap_or(0)),
            })
            .collect();
        rec.reads.push((key, now, counters.iter().map(|c| (c.name.clone(), c.value)).collect()));
        let gauges = snapshot
            .gauges
            .iter()
            .filter(|g| starts(g.name, &set.gauges))
            .map(|g| GaugeReading {
                name: g.name.to_owned(),
                last: g.last,
                p50: g.p50,
                p99: g.p99,
                max: g.max,
            })
            .collect();
        Ok(Reading { profiler: word(state).to_owned(), interval_s, counters, gauges })
    }

    fn profile(&mut self, request: &ProfileRequest) -> Result<String, String> {
        match request {
            ProfileRequest::Start { level, frames, seconds } => start(*level, *frames, *seconds),
            ProfileRequest::Stop { save } => stop(save.as_deref()),
            ProfileRequest::Status { json } => Ok(status(*json)),
            ProfileRequest::Summary { json, top, limit } => with_kept(|kept| {
                let value = summary::build(&kept.snapshot, &kept.meta);
                Ok(if *json {
                    cap_json(
                        value,
                        limit.unwrap_or(MAX_SUMMARY_JSON_BYTES).min(MAX_SUMMARY_JSON_BYTES),
                        &["spans", "counters", "gauges", "hotspots"],
                    )
                } else {
                    cap_text(&summary::text(&value, top.unwrap_or(8)), MAX_SUMMARY_LINES, 16 * 1024)
                })
            }),
            ProfileRequest::Span { name, frame, json, limit } => with_kept(|kept| {
                let tree = span::tree(&kept.snapshot, name, *frame)?;
                Ok(if *json {
                    cap_json(
                        tree.to_json(),
                        limit.unwrap_or(MAX_SPAN_JSON_BYTES).min(MAX_SPAN_JSON_BYTES),
                        &["children_flat"],
                    )
                } else {
                    cap_text(&tree.to_text(), MAX_SUMMARY_LINES, 16 * 1024)
                })
            }),
            ProfileRequest::Diff { a, b, json, limit } => diff::files(a, b, *json, *limit),
        }
    }
}

fn start(level: Level, frames: Option<u32>, seconds: Option<f64>) -> Result<String, String> {
    if !compiled_in() {
        return Err("this build has the profiler compiled out (`cav-prof` without its `prof` feature)".into());
    }
    let mut rec = rec();
    if rec.running.is_some() {
        return Err("a recording is running: `profile stop` first".into());
    }
    cav_prof::reset();
    cav_prof::set_state(match level {
        Level::Counters => State::Counters,
        Level::Spans => State::Spans,
        Level::Detail => State::Detail,
    });
    rec.kept = None;
    rec.reads.clear();
    rec.running = Some(Running {
        level,
        started: Instant::now(),
        frames: 0,
        frames_limit: frames,
        seconds_limit: seconds,
        partial: true,
    });
    Ok(format!(
        "profile: recording ({level:?}{}{}); run commands, then `profile stop` and `profile summary`",
        frames.map_or(String::new(), |n| format!(", stops after {n} frames")),
        seconds.map_or(String::new(), |s| format!(", stops after {s} s")),
    )
    .to_lowercase())
}

fn stop(save: Option<&str>) -> Result<String, String> {
    let mut rec = rec();
    let was_running = stop_locked(&mut rec).is_some();
    let Some(kept) = rec.kept.as_ref() else {
        return Err("nothing was recording: `profile start` first".into());
    };
    let value = summary::build(&kept.snapshot, &kept.meta);
    let frames = kept.meta.frames_driven;
    let mut said = format!(
        "profile: {} after {frames} frame(s), {} spans, {} counters",
        if was_running { "stopped" } else { "already stopped" },
        value["spans"].as_array().map_or(0, Vec::len),
        value["counters"].as_array().map_or(0, Vec::len)
    );
    if let Some(file) = save {
        std::fs::write(file, serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?)
            .map_err(|e| format!("{file}: {e}"))?;
        said.push_str(&format!("; summary written to {file}"));
    }
    Ok(said)
}

fn status(json: bool) -> String {
    let rec = rec();
    let state = word(cav_prof::state());
    let (running, level, frames, elapsed) = rec.running.as_ref().map_or((false, None, 0, 0.0), |r| {
        (true, Some(format!("{:?}", r.level).to_lowercase()), r.frames, r.started.elapsed().as_secs_f64())
    });
    let kept = rec.kept.as_ref().map(|k| k.meta.frames_driven);
    if json {
        json!({
            "schema": cav_engine::debug::SCHEMA, "what": "profile-status", "profiler": state,
            "recording": running, "level": level, "frames_driven": frames, "elapsed_s": elapsed,
            "kept_frames": kept,
        })
        .to_string()
    } else {
        format!(
            "profiler {state}; {}; summary {}",
            if running {
                format!("recording {} frame(s), {elapsed:.1} s", frames)
            } else {
                "not recording".into()
            },
            kept.map_or("none kept".into(), |n| format!("kept ({n} frame(s))")),
        )
    }
}

fn with_kept<R>(body: impl FnOnce(&Kept) -> Result<R, String>) -> Result<R, String> {
    let rec = rec();
    if rec.running.is_some() {
        return Err("a recording is running: `profile stop` first".into());
    }
    let Some(kept) = rec.kept.as_ref() else {
        return Err("no recording is kept: `profile start`, run something, `profile stop`".into());
    };
    body(kept)
}

/// A frame's duration in milliseconds, for text.
pub(crate) fn ms(ns: u64) -> f64 {
    ns as f64 / 1.0e6
}

/// Serialises tests that start and stop the process's recording.
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests;
