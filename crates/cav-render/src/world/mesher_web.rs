//! Dedicated Web Worker-backed mesher for browser builds (`TASK-S25-10`, Opt Wave 7):
//! dispatches L0 chunk and L1..L3 coarse brick greedy+AO+sway meshing to the multi-core
//! Dedicated Web Worker pool (`cav_app::lane::Lane`) via [`super::mesh_wire`].
//!
//! When no remote worker pool is installed (e.g. headless Node.js wasm tests), falls back to
//! synchronous local meshing in bounded steps without dropping chunks.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cav_core::voxel::world::{ChunkCells, ChunkKey};

use super::mesh_wire::{self, NeighbourSkirt};
use super::{
    ChunkMeshData, DoneEvent, Mesh, SwayKind, mesh_chunk_for_world_with_skirts, pack_quads_with_sway,
};

/// Whether chunks can be meshed off the UI thread on Dedicated Web Workers.
#[allow(dead_code)]
pub const AVAILABLE: bool = true;

/// How many in-flight chunks each worker slot may hold concurrently.
#[allow(dead_code)]
pub const IN_FLIGHT_PER_THREAD: usize = 16;

struct InFlightJob {
    ticket: u64,
    cells: Arc<ChunkCells>,
    around: [bool; 6],
}

/// Browser off-thread mesher tracking in-flight worker tickets and per-`Arc` refusal guards.
pub(super) struct Mesher {
    /// Handed out, not yet taken in.
    pub in_flight: HashSet<(u8, ChunkKey)>,
    pending: HashMap<(u8, ChunkKey), InFlightJob>,
    local_done: Vec<DoneEvent>,
    refused: HashMap<(u8, ChunkKey), usize>,
}

impl Mesher {
    /// Creates a web mesher backed by the installed [`mesh_wire::Remote`].
    pub fn new(_threads: usize) -> Self {
        Self {
            in_flight: HashSet::new(),
            pending: HashMap::new(),
            local_done: Vec::new(),
            refused: HashMap::new(),
        }
    }

    /// Parallel worker count backing this mesher (`1` when no remote pool is installed).
    pub fn workers(&self) -> usize {
        mesh_wire::remote().map_or(1, |r| r.workers().max(1))
    }

    /// Dispatches a chunk or coarse brick to a Dedicated Web Worker (or local fallback if no remote
    /// is installed).
    #[allow(clippy::too_many_arguments)]
    pub fn send(
        &mut self,
        item: (u8, ChunkKey),
        cells: Arc<ChunkCells>,
        skirts: [NeighbourSkirt; 6],
        around: [bool; 6],
        ao: bool,
        use_cell_ref: bool,
        _pack: bool,
        sway_kinds: Arc<[SwayKind]>,
        _prof_ctx: cav_prof::Context,
    ) {
        let cells_ptr = Arc::as_ptr(&cells) as usize;
        if self.refused.get(&item).copied() == Some(cells_ptr) {
            return;
        }
        if let Some(remote) = mesh_wire::remote() {
            if let Some(old) = self.pending.remove(&item) {
                remote.cancel(old.ticket);
            }
            let req = mesh_wire::encode_request(&cells, &skirts, ao, use_cell_ref, &sway_kinds);
            let ticket = remote.send(req);
            self.in_flight.insert(item);
            self.pending.insert(item, InFlightJob { ticket, cells, around });
        } else {
            let mut mesh = Mesh::default();
            let mut sway_bytes = Vec::new();
            mesh_chunk_for_world_with_skirts(
                &cells,
                &skirts,
                ao,
                use_cell_ref,
                &sway_kinds,
                &mut mesh,
                &mut sway_bytes,
            );
            let quads = pack_quads_with_sway(&mesh, &sway_bytes);
            self.in_flight.insert(item);
            self.local_done.push(DoneEvent::Ready {
                item,
                cells,
                around,
                data: ChunkMeshData::Packed { quads, ao: mesh.ao },
            });
        }
    }

    /// Cancels an in-flight ticket if `item` is no longer needed (`cells == None`) or superseded by
    /// a newer `Arc<ChunkCells>`.
    pub fn cancel_stale(&mut self, item: (u8, ChunkKey), current_cells: Option<&Arc<ChunkCells>>) {
        let stale = match (self.pending.get(&item), current_cells) {
            (Some(_), None) => true,
            (Some(job), Some(cur)) => !Arc::ptr_eq(&job.cells, cur),
            (None, _) => false,
        };
        if stale && let Some(job) = self.pending.remove(&item) {
            self.in_flight.remove(&item);
            if let Some(remote) = mesh_wire::remote() {
                remote.cancel(job.ticket);
            }
        }
    }

    /// Drains all completed worker replies without blocking.
    pub fn done(&mut self) -> Vec<DoneEvent> {
        let mut out = std::mem::take(&mut self.local_done);
        for ev in &out {
            let item = match ev {
                DoneEvent::Ready { item, .. } | DoneEvent::Refused { item, .. } => *item,
            };
            self.in_flight.remove(&item);
        }
        let Some(remote) = mesh_wire::remote() else {
            return out;
        };
        if self.pending.is_empty() {
            return out;
        }
        remote.flush();
        let mut finished = Vec::new();
        for (&item, job) in &self.pending {
            if let Some(bytes) = remote.take_ready(job.ticket) {
                finished.push((item, bytes));
            }
        }
        for (item, bytes) in finished {
            let Some(job) = self.pending.remove(&item) else { continue };
            self.in_flight.remove(&item);
            if bytes.is_empty() {
                self.refused.insert(item, Arc::as_ptr(&job.cells) as usize);
                out.push(DoneEvent::Refused {
                    item,
                    cells: job.cells,
                    why: format!("chunk ({}, {:?}) meshing worker failed", item.0, item.1.to_array()),
                });
                continue;
            }
            match mesh_wire::decode_answer(&bytes) {
                Ok(Ok(packed)) => {
                    out.push(DoneEvent::Ready {
                        item,
                        cells: job.cells,
                        around: job.around,
                        data: ChunkMeshData::Packed { quads: packed.quads, ao: packed.ao },
                    });
                }
                Ok(Err(why)) | Err(why) => {
                    self.refused.insert(item, Arc::as_ptr(&job.cells) as usize);
                    out.push(DoneEvent::Refused {
                        item,
                        cells: job.cells,
                        why: format!("chunk ({}, {:?}) mesh was refused: {why}", item.0, item.1.to_array()),
                    });
                }
            }
        }
        out
    }
}

impl Drop for Mesher {
    fn drop(&mut self) {
        if let Some(remote) = mesh_wire::remote() {
            for (_, job) in self.pending.drain() {
                remote.cancel(job.ticket);
            }
        } else {
            self.pending.clear();
        }
        self.in_flight.clear();
    }
}
