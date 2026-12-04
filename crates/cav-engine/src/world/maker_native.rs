//! The background threads of the world's streaming, natively (TASK-S25-10): each takes the next
//! thing wanted from one channel, reads it from the region cache or makes it (`make_one`) and
//! writes it there, and sends it back on another, so that the frame never touches a file. Made
//! for one world; dropped (and its threads let go as they finish what they hold) when the world
//! changes. In a page there are none (`maker_web.rs`).

use std::collections::HashSet;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use cav_sim::world::World;

use super::{Cache, Made, Want, make_one};

/// Whether chunks can be made on threads of their own here.
pub const AVAILABLE: bool = true;

/// The threads of one world, and what has been handed to them and not yet taken back.
pub(super) struct Maker {
    /// The world they make.
    pub hash: u64,
    /// How many threads.
    pub threads: usize,
    /// Handed out, not yet taken in.
    pub in_flight: HashSet<Want>,
    jobs: Sender<Want>,
    done: Receiver<(Want, Made)>,
}

impl Maker {
    /// `threads` threads (at least one) making `world`'s chunks and bricks, reading each chunk
    /// from `cache` first when there is one and writing each one made to it.
    pub fn new(hash: u64, world: Arc<World>, cache: Option<Arc<Mutex<Cache>>>, threads: usize) -> Self {
        let threads = threads.max(1);
        let (jobs, wanted) = channel::<Want>();
        let wanted = Arc::new(Mutex::new(wanted));
        let (sent, done) = channel();
        for n in 0..threads {
            let (wanted, sent, world) = (Arc::clone(&wanted), sent.clone(), Arc::clone(&world));
            let cache = cache.clone();
            // A thread that cannot be made leaves the others to do the work.
            let _ = std::thread::Builder::new().name(format!("cav-world-{n}")).spawn(move || {
                loop {
                    // The lock is held only while waiting for the next job.
                    let next = wanted.lock().map(|w| w.recv());
                    let Ok(Ok(want)) = next else { return };
                    // A panic making one thing is that thing refused, not a job left in flight
                    // for good (the S25 interim review's M9).
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        made(&world, cache.as_ref(), hash, want)
                    }))
                    .unwrap_or_else(|_| {
                        Made::Refused(format!(
                            "chunk {:?} could not be made: its maker panicked",
                            want.1.to_array()
                        ))
                    });
                    if sent.send((want, result)).is_err() {
                        return;
                    }
                }
            });
        }
        Self { hash, threads, in_flight: HashSet::new(), jobs, done }
    }

    /// Hands `want` to the threads.
    pub fn send(&mut self, want: Want) {
        if self.jobs.send(want).is_ok() {
            self.in_flight.insert(want);
        }
    }

    /// What is done; when `wait` and nothing is, waits (up to a second) for the first.
    pub fn done(&mut self, wait: bool) -> Vec<(Want, Made)> {
        let mut out: Vec<(Want, Made)> = self.done.try_iter().collect();
        if out.is_empty()
            && wait
            && !self.in_flight.is_empty()
            && let Ok(first) = self.done.recv_timeout(std::time::Duration::from_secs(1))
        {
            out.push(first);
            out.extend(self.done.try_iter());
        }
        for (want, _) in &out {
            self.in_flight.remove(want);
        }
        out
    }
}

/// One thing wanted, made: a chunk read from `cache` when it is there, else made and staged for
/// background writing; a brick made.
fn made(world: &World, cache: Option<&Arc<Mutex<Cache>>>, hash: u64, want: Want) -> Made {
    let (level, key) = want;
    let record = if level == 0 {
        cache
            .map(|c| c.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
            .and_then(|mut c| c.load_record(hash, &world.grid, key))
    } else {
        None
    };
    if let Some(bytes) = record
        && let Ok(cells) = crate::sealed::decode_cells(&bytes, world.grid.supersample, key)
    {
        return Made::Cached(cells);
    }
    match (make_one(world, want), cache) {
        (Made::Chunk(cells), Some(cache)) => {
            // A cache poisoned by a panic elsewhere is still used (it holds only files).
            cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).store(
                hash,
                &world.grid,
                key,
                cells.as_ref(),
            );
            Made::Stored(cells)
        }
        (made, _) => made,
    }
}
