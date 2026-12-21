//! Web Worker-backed world streaming maker (`wasm32`): dispatches `(level, ChunkKey)` jobs
//! through [`super::wire::Remote`] when a worker pool is installed, or falls back cleanly to
//! budget-sliced single-step execution when no remote is installed (e.g. Node.js tests).

use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

use cav_sim::world::World;

use super::{Cache, Made, SharedCoarseMemo, Want, wire};

/// Whether chunks can be made off the UI thread via an installed [`wire::Remote`].
pub fn available() -> bool {
    wire::remote().is_some()
}

/// Browser Dedicated Web Workers deliver results via the event loop, so `done(true)` cannot
/// synchronously block the main thread.
pub const fn can_wait() -> bool {
    false
}

/// Web-worker maker for one world, tracking tickets in flight across the browser worker pool.
pub(super) struct Maker {
    /// Disk-cache hash of the world (`WorldSpec::hash`).
    pub hash: u64,
    /// Full-specification worker key (`wire::spec_cache_key`).
    pub wire_key: u64,
    /// Whether coarse levels build linked smooth `SurfaceMesh`es.
    pub use_cut: bool,
    /// Minimum coarse LOD level that builds smooth Dual Contouring `SurfaceMesh`es.
    pub surface_min_level: u8,
    /// How many parallel workers are behind the remote pool.
    pub threads: usize,
    /// Handed out, not yet taken in.
    pub in_flight: HashSet<Want>,
    tickets: Vec<(u64, Want)>,
    remote: Option<Rc<dyn wire::Remote>>,
}

impl Maker {
    /// Creates a web maker bound to the currently installed [`wire::Remote`], if any.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hash: u64,
        wire_key: u64,
        use_cut: bool,
        surface_min_level: u8,
        _world: Arc<World>,
        _cache: Option<Arc<std::sync::Mutex<Cache>>>,
        _coarse_memo: Arc<SharedCoarseMemo>,
        threads: usize,
    ) -> Self {
        let remote = wire::remote();
        let threads = remote.as_ref().map_or(threads, |r| r.workers()).max(1);
        Self {
            hash,
            wire_key,
            use_cut,
            surface_min_level,
            threads,
            in_flight: HashSet::new(),
            tickets: Vec::new(),
            remote,
        }
    }

    /// Hands `want` to the browser Web Worker pool.
    pub fn send(&mut self, want: Want, _prof_ctx: cav_prof::Context) {
        let Some(remote) = &self.remote else { return };
        let req = wire::make_request(self.wire_key, self.use_cut, self.surface_min_level, want);
        let ticket = remote.send(req);
        self.tickets.push((ticket, want));
        self.in_flight.insert(want);
    }

    /// Collects completed worker jobs non-blockingly.
    pub fn done(&mut self, _wait: bool) -> Vec<(Want, Made)> {
        let Some(remote) = &self.remote else {
            self.in_flight.clear();
            self.tickets.clear();
            return Vec::new();
        };
        if !self.tickets.is_empty() {
            remote.flush();
        }
        let mut out = Vec::new();
        let mut pending = Vec::with_capacity(self.tickets.len());
        for (ticket, want) in self.tickets.drain(..) {
            if let Some(bytes) = remote.take_ready(ticket) {
                self.in_flight.remove(&want);
                let made = if bytes.is_empty() {
                    Made::Refused(format!(
                        "chunk {:?} could not be made: web worker returned no data",
                        want.1.to_array()
                    ))
                } else {
                    wire::decode_made_for(&bytes, want.0, self.use_cut, self.surface_min_level)
                        .unwrap_or_else(Made::Refused)
                };
                out.push((want, made));
            } else {
                pending.push((ticket, want));
            }
        }
        self.tickets = pending;
        out
    }
}

impl Drop for Maker {
    fn drop(&mut self) {
        if let Some(remote) = &self.remote {
            for (ticket, _) in self.tickets.drain(..) {
                remote.cancel(ticket);
            }
        }
    }
}
