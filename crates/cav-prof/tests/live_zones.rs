//! `TASK-S25-44`: what the live back-end does with what the facade records, without a viewer to
//! look at it: zones open and close with the spans (the thread's open-zone count is the facade's
//! depth), the facade's own records are the same with the stream on and off, and GPU scopes are
//! sent as properly nested zones.
//!
//! Pass criteria, written before the first run:
//! 1. inside three nested spans with the stream on, three zones are open on the thread; after they
//!    end, none (control: with the stream off, none inside either);
//! 2. the facade's span counts and counter totals are equal with the stream on and off (the
//!    back-end only mirrors; `docs/research/profiler.md` §2.6);
//! 3. `gpu_frame` of three nested scopes sends three zones; a frame that starts before the
//!    timeline's origin sends none (control for the first);
//! 4. frames, counters and gauges pushed to the viewer's plots do not disturb the facade's snapshot.

#![cfg(feature = "tracy")]

use std::sync::Mutex;

use cav_prof::live::{self, GpuScope};
use cav_prof::{State, snapshot};

/// The facade is process-global: one test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Runs three nested spans and returns the open-zone count seen inside the innermost.
fn nested_spans() -> usize {
    cav_prof::span!(L0, "live_zones.a");
    cav_prof::span!(L1, "live_zones.b");
    cav_prof::span!(L1, "live_zones.c");
    live::open_zones_on_this_thread()
}

#[test]
fn zones_open_and_close_with_the_spans() {
    let _g = serial();
    cav_prof::reset();
    let off_inside = cav_prof::with_state(State::Spans, nested_spans);
    assert_eq!(off_inside, 0, "control: with the stream off no zone is open");

    assert!(live::set_enabled(true));
    let on_inside = cav_prof::with_state(State::Spans, nested_spans);
    assert_eq!(on_inside, 3, "three nested spans are three open zones");
    assert_eq!(live::open_zones_on_this_thread(), 0, "every zone ended with its span");

    // A span that starts while the stream is off and ends while it is on closes nothing it did not open.
    let straddle = cav_prof::with_state(State::Spans, || {
        live::set_enabled(false);
        let guard_depth = {
            cav_prof::span!(L1, "live_zones.straddle");
            live::set_enabled(true);
            live::open_zones_on_this_thread()
        };
        (guard_depth, live::open_zones_on_this_thread())
    });
    assert_eq!(straddle, (0, 0));
    live::set_enabled(false);
}

#[test]
fn the_stream_changes_nothing_the_facade_records() {
    let _g = serial();
    let run = |on: bool| {
        cav_prof::reset();
        live::set_enabled(on);
        cav_prof::with_state(State::Spans, || {
            for _ in 0..50 {
                cav_prof::begin_frame();
                nested_spans();
                cav_prof::count!(work, "live_zones.items", 3);
                cav_prof::gauge!("live_zones.level", 1.5);
                cav_prof::end_frame();
            }
        });
        live::set_enabled(false);
        let snap = snapshot();
        let spans: Vec<(&str, u64)> = snap.spans.iter().map(|s| (s.meta.name, s.count)).collect();
        let counters: Vec<(&str, u64)> = snap.counters.iter().map(|c| (c.name, c.value)).collect();
        (spans, counters, snap.total_frames)
    };
    let off = run(false);
    let on = run(true);
    assert_eq!(off, on, "the stream must not change what the facade records");
    assert_eq!(on.2, 50, "all fifty frames were counted (control: the comparison is not empty)");
    assert!(on.0.iter().any(|(n, c)| *n == "live_zones.c" && *c == 50));
    assert_eq!(on.1, vec![("live_zones.items", 150)]);
}

#[test]
fn gpu_scopes_are_sent_as_nested_zones_and_early_frames_are_skipped() {
    let _g = serial();
    assert!(live::set_enabled(true));
    let scopes = [
        GpuScope { name: "gpu.scene.bricks", start_ms: 1.0, ms: 2.0 },
        GpuScope { name: "gpu.scene", start_ms: 0.5, ms: 4.0 },
        GpuScope { name: "gpu.resolve", start_ms: 4.5, ms: 0.5 },
    ];
    // The first call fixes the timeline's origin at the facade's clock now; this frame starts a
    // millisecond after it.
    let sent = live::gpu_frame(cav_prof::now_ns() + 1_000_000, &scopes);
    assert_eq!(sent, 3, "three scopes, three zones");
    // Control: a frame that starts before the origin is not placed.
    assert_eq!(live::gpu_frame(0, &scopes), 0);
    // Nothing to send is nothing sent.
    assert_eq!(live::gpu_frame(cav_prof::now_ns() + 1_000_000, &[]), 0);
    live::set_enabled(false);
    assert_eq!(live::gpu_frame(cav_prof::now_ns() + 1_000_000, &scopes), 0, "off means no zones");
}
