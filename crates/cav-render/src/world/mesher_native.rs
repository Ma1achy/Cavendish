//! The meshing threads, natively (TASK-S25-10): each takes the next chunk to mesh from one
//! channel, meshes it (`greedy_mesh`, with its neighbours' facing layers as they were when it
//! was handed out, their facing layers taken there) and sends the mesh back on another. In a page there are none
//! (`mesher_web.rs`).

use std::collections::HashSet;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use cav_core::voxel::world::{ChunkCells, ChunkKey};

use super::{Mesh, facing_layer, greedy_mesh};

/// Whether chunks can be meshed on threads of their own here.
pub const AVAILABLE: bool = true;

/// How many chunks a thread may have handed to it and not yet taken back.
pub const IN_FLIGHT_PER_THREAD: usize = 16;

/// One chunk to mesh: its key, cells, its six neighbours (face order) and which were resident.
type Job = (ChunkKey, Arc<ChunkCells>, [Option<Arc<ChunkCells>>; 6], [bool; 6]);
/// One chunk meshed.
type Done = (ChunkKey, Arc<ChunkCells>, [bool; 6], Mesh);

/// The threads, and what has been handed to them and not yet taken back.
pub(super) struct Mesher {
    /// Handed out, not yet taken in.
    pub in_flight: HashSet<ChunkKey>,
    jobs: Sender<Job>,
    done: Receiver<Done>,
}

impl Mesher {
    /// `threads` meshing threads (at least one).
    pub fn new(threads: usize) -> Self {
        let (jobs, wanted) = channel::<Job>();
        let wanted = Arc::new(Mutex::new(wanted));
        let (sent, done) = channel();
        for n in 0..threads.max(1) {
            let (wanted, sent) = (Arc::clone(&wanted), sent.clone());
            // A thread that cannot be made leaves the others to do the work.
            let _ = std::thread::Builder::new().name(format!("cav-mesh-{n}")).spawn(move || {
                loop {
                    // The lock is held only while waiting for the next job.
                    let next = wanted.lock().map(|w| w.recv());
                    let Ok(Ok((key, cells, neighbours, around))) = next else { return };
                    // Of each neighbour only the layer against this chunk.
                    let layers: [Option<Vec<u8>>; 6] = std::array::from_fn(|face| {
                        neighbours[face].as_ref().map(|c| c.materials_layer(face / 2, facing_layer(face)))
                    });
                    let mesh = greedy_mesh(&cells.materials(), layers.each_ref().map(|n| n.as_deref()), 0);
                    if sent.send((key, cells, around, mesh)).is_err() {
                        return;
                    }
                }
            });
        }
        Self { in_flight: HashSet::new(), jobs, done }
    }

    /// Hands a chunk to the threads.
    pub fn send(
        &mut self,
        key: ChunkKey,
        cells: Arc<ChunkCells>,
        neighbours: [Option<Arc<ChunkCells>>; 6],
        around: [bool; 6],
    ) {
        if self.jobs.send((key, cells, neighbours, around)).is_ok() {
            self.in_flight.insert(key);
        }
    }

    /// What is done (never waits).
    pub fn done(&mut self) -> Vec<Done> {
        let out: Vec<Done> = self.done.try_iter().collect();
        for (key, ..) in &out {
            self.in_flight.remove(key);
        }
        out
    }
}
