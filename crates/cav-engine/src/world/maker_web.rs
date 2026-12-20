//! In a page there are no threads to make chunks on (TASK-S25-10): the streaming makes them in
//! the frame's own steps (`Streaming::set_background` stays off). This is the native maker's shape
//! (`maker_native.rs`), never made.

use std::collections::HashSet;
use std::sync::Arc;

use cav_sim::world::World;

use super::{Cache, Made, SharedCoarseMemo, Want};

/// Whether chunks can be made on threads of their own here.
pub const AVAILABLE: bool = false;

/// Never made in a page.
pub(super) struct Maker {
    /// The world it would make.
    pub hash: u64,
    /// Whether coarse levels build linked smooth `SurfaceMesh`es.
    pub use_cut: bool,
    /// Minimum coarse LOD level that builds smooth Dual Contouring `SurfaceMesh`es.
    pub surface_min_level: u8,
    /// How many threads it would have.
    pub threads: usize,
    /// Never anything.
    pub in_flight: HashSet<Want>,
}

impl Maker {
    /// A maker that makes nothing.
    pub fn new(
        hash: u64,
        use_cut: bool,
        surface_min_level: u8,
        _world: Arc<World>,
        _cache: Option<Arc<std::sync::Mutex<Cache>>>,
        _coarse_memo: Arc<SharedCoarseMemo>,
        threads: usize,
    ) -> Self {
        Self { hash, use_cut, surface_min_level, threads, in_flight: HashSet::new() }
    }

    /// Does nothing.
    pub fn send(&mut self, _want: Want, _prof_ctx: cav_prof::Context) {}

    /// Nothing.
    pub fn done(&mut self, _wait: bool) -> Vec<(Want, Made)> {
        Vec::new()
    }
}
