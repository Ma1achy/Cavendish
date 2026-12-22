//! The meshing threads, natively (TASK-S25-10): each takes the next chunk or coarse brick
//! from one channel, meshes it using pre-extracted 1-voxel boundary skirts, and sends the packed
//! quads (or raw `Mesh` under `per_chunk_draw`) back on another.

use std::collections::HashSet;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use cav_core::voxel::world::{ChunkCells, ChunkKey};

use super::mesh_wire::NeighbourSkirt;
use super::{
    ChunkMeshData, DoneEvent, Mesh, SwayKind, mesh_chunk_for_world_with_skirts, pack_quads_with_sway,
};

/// Whether chunks can be meshed on threads of their own here.
pub const AVAILABLE: bool = true;

/// How many chunks a thread may have handed to it and not yet taken back.
pub const IN_FLIGHT_PER_THREAD: usize = 16;

type Job = (
    (u8, ChunkKey),
    Arc<ChunkCells>,
    [NeighbourSkirt; 6],
    [bool; 6],
    bool,
    bool,
    bool,
    Arc<[SwayKind]>,
    cav_prof::Context,
);

/// The threads, and what has been handed to them and not yet taken back.
pub(super) struct Mesher {
    /// Handed out, not yet taken in.
    pub in_flight: HashSet<(u8, ChunkKey)>,
    threads: usize,
    jobs: Sender<Job>,
    done: Receiver<DoneEvent>,
}

impl Mesher {
    /// `threads` meshing threads (at least one).
    pub fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let (jobs, wanted) = channel::<Job>();
        let wanted = Arc::new(Mutex::new(wanted));
        let (sent, done) = channel();
        for n in 0..threads {
            let (wanted, sent) = (Arc::clone(&wanted), sent.clone());
            // A thread that cannot be made leaves the others to do the work.
            let _ = std::thread::Builder::new().name(format!("cav-mesh-{n}")).spawn(move || {
                cav_prof::register_thread(&format!("cav-mesh-{n}"));
                let mut local_mesh = Mesh::default();
                let mut local_sway = Vec::new();
                loop {
                    // The lock is held only while waiting for the next job.
                    let next = wanted.lock().map(|w| w.recv());
                    let Ok(Ok((item, cells, skirts, around, ao, use_cell_ref, pack, sway_kinds, prof_ctx))) =
                        next
                    else {
                        return;
                    };
                    let data = {
                        let _adopted = cav_prof::adopt(prof_ctx);
                        cav_prof::span!(L2, "chunk.mesh");
                        if pack {
                            mesh_chunk_for_world_with_skirts(
                                &cells,
                                &skirts,
                                ao,
                                use_cell_ref,
                                &sway_kinds,
                                &mut local_mesh,
                                &mut local_sway,
                            );
                            ChunkMeshData::Packed {
                                quads: pack_quads_with_sway(&local_mesh, &local_sway),
                                ao: local_mesh.ao,
                            }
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
                            ChunkMeshData::Mesh { mesh, sway_bytes }
                        }
                    };
                    if sent.send(DoneEvent::Ready { item, cells, around, data }).is_err() {
                        return;
                    }
                }
            });
        }
        Self { in_flight: HashSet::new(), threads, jobs, done }
    }

    /// Parallel worker count backing this mesher.
    pub const fn workers(&self) -> usize {
        self.threads
    }

    /// Hands a chunk or coarse brick to the threads.
    #[allow(clippy::too_many_arguments)]
    pub fn send(
        &mut self,
        item: (u8, ChunkKey),
        cells: Arc<ChunkCells>,
        skirts: [NeighbourSkirt; 6],
        around: [bool; 6],
        ao: bool,
        use_cell_ref: bool,
        pack: bool,
        sway_kinds: Arc<[SwayKind]>,
        prof_ctx: cav_prof::Context,
    ) {
        if self.jobs.send((item, cells, skirts, around, ao, use_cell_ref, pack, sway_kinds, prof_ctx)).is_ok()
        {
            self.in_flight.insert(item);
        }
    }

    /// Cancels an in-flight item if no longer needed or superseded (no-op on mpsc threads, which
    /// filter stale results on receipt).
    pub fn cancel_stale(&mut self, _item: (u8, ChunkKey), _cells: Option<&Arc<ChunkCells>>) {}

    /// What is done (never waits).
    pub fn done(&mut self) -> Vec<DoneEvent> {
        let out: Vec<DoneEvent> = self.done.try_iter().collect();
        for event in &out {
            let item = match event {
                DoneEvent::Ready { item, .. } | DoneEvent::Refused { item, .. } => *item,
            };
            self.in_flight.remove(&item);
        }
        out
    }
}
