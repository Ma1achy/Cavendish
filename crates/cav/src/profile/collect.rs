//! Collecting a run's span records: a thread drains the profiler's trace buffer every 100 ms into
//! a store of up to [`MAX_KEPT`] records, so a run of any length is captured (the registry's own
//! buffer holds 131,072 records and then drops). What does not fit the store is counted
//! (`records_lost`), never silently dropped.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use cav_prof::{CrossThreadEdge, SpanRecord};

use super::analysis::Capture;

/// The most records kept (64 MB of 32-byte records).
pub const MAX_KEPT: usize = 2_000_000;

/// The most adoption links kept.
pub const MAX_EDGES: usize = 200_000;

#[derive(Default)]
struct Store {
    records: Vec<SpanRecord>,
    edges: Vec<CrossThreadEdge>,
    lost: u64,
}

static STORE: Mutex<Store> = Mutex::new(Store { records: Vec::new(), edges: Vec::new(), lost: 0 });

fn store() -> MutexGuard<'static, Store> {
    STORE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Drains the profiler's trace buffer into the store. The drain and the push happen under the
/// store's lock, so a [`reset_now`] can never leave a pre-reset record behind.
fn pull() {
    let mut s = store();
    let chunk = cav_prof::drain_trace();
    s.lost += chunk.dropped_records;
    let room = MAX_KEPT.saturating_sub(s.records.len());
    let take = room.min(chunk.records.len());
    s.lost += (chunk.records.len() - take) as u64;
    s.records.extend_from_slice(&chunk.records[..take]);
    let room = MAX_EDGES.saturating_sub(s.edges.len());
    let take = room.min(chunk.cross_thread.len());
    s.edges.extend_from_slice(&chunk.cross_thread[..take]);
}

/// Forgets everything recorded so far, in the profiler and in the store: the run's own work starts
/// here. A script that loads its scene first (the flythrough) calls this when the load is done.
pub fn reset_now() {
    let mut s = store();
    cav_prof::reset();
    *s = Store::default();
}

/// A running collector thread.
pub struct Collector {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Collector {
    /// Empties the store and starts draining every 100 ms.
    #[must_use]
    pub fn start() -> Self {
        *store() = Store::default();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("cav-collect".into())
            .spawn(move || {
                while !flag.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(100));
                    pull();
                }
            })
            .ok();
        Self { stop, handle }
    }

    /// Stops the thread, drains once more and returns what the profiler holds as a [`Capture`].
    #[must_use]
    pub fn finish(mut self) -> Capture {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        // Recording stops *before* the last drain, so no span can close between the two and be
        // lost without being counted.
        cav_prof::set_state(cav_prof::State::Off);
        pull();
        let snap = cav_prof::snapshot();
        let s = std::mem::take(&mut *store());
        Capture {
            callsites: snap.callsites,
            spans: snap.spans,
            counters: snap.counters,
            gauges: snap.gauges,
            threads: snap.threads,
            tags: snap.tags,
            records: s.records,
            cross_thread: s.edges,
            records_lost: s.lost,
        }
    }
}
