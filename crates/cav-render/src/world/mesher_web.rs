//! In a page there are no threads to mesh on (TASK-S25-10): the renderer meshes in the frame
//! (`WorldGpu::set_background` stays off). This is the native mesher's shape
//! (`mesher_native.rs`), never made.

use std::collections::HashSet;
use std::sync::Arc;

use cav_core::voxel::world::{ChunkCells, ChunkKey};

use super::{Mesh, SwayKind};

/// Whether chunks can be meshed on threads of their own here.
pub const AVAILABLE: bool = false;

/// How many chunks a thread may have handed to it and not yet taken back.
pub const IN_FLIGHT_PER_THREAD: usize = 16;

/// One chunk meshed.
type Done = (ChunkKey, Arc<ChunkCells>, [bool; 6], Mesh, Vec<u8>);

/// Never made in a page.
pub(super) struct Mesher {
    /// Never anything.
    pub in_flight: HashSet<ChunkKey>,
}

impl Mesher {
    /// A mesher that meshes nothing.
    pub fn new(_threads: usize) -> Self {
        Self { in_flight: HashSet::new() }
    }

    /// Does nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn send(
        &mut self,
        _key: ChunkKey,
        _cells: Arc<ChunkCells>,
        _neighbours: [Option<Arc<ChunkCells>>; 6],
        _around: [bool; 6],
        _ao: bool,
        _sway_kinds: Arc<[SwayKind]>,
        _prof_ctx: cav_prof::Context,
    ) {
    }

    /// Nothing.
    pub fn done(&mut self) -> Vec<Done> {
        Vec::new()
    }
}
