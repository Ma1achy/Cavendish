//! The background threads of the world's streaming, natively (TASK-S25-10): each takes the next
//! thing wanted from one channel, reads it from the region cache or makes it (`make_one`) and
//! writes it there, and sends it back on another, so that the frame never touches a file. Made
//! for one world; stopped and joined on drop before `Streaming` drops `Cache` (`TASK-S25-14`). In
//! a page there are none (`maker_web.rs`).

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;

use cav_core::voxel::packed;
use cav_sim::world::World;

use super::{Cache, Made, SharedCoarseMemo, Want, make_one};

/// Whether chunks can be made on threads of their own here.
pub const fn available() -> bool {
    true
}

/// Whether `done(true)` can block-wait synchronously on this platform.
pub const fn can_wait() -> bool {
    true
}

/// The threads of one world, and what has been handed to them and not yet taken back.
pub(super) struct Maker {
    /// Disk-cache hash of the world (`WorldSpec::hash`).
    pub hash: u64,
    /// Full-specification worker key.
    pub wire_key: u64,
    /// Whether coarse levels build linked smooth `SurfaceMesh`es (`TASK-S25-59`).
    pub use_cut: bool,
    /// Minimum coarse LOD level that builds smooth Dual Contouring `SurfaceMesh`es.
    pub surface_min_level: u8,
    /// How many threads.
    pub threads: usize,
    /// Handed out, not yet taken in.
    pub in_flight: HashSet<Want>,
    /// Unused natively (cuts step synchronously with `can_wait() == true`); present for shared interface.
    #[allow(dead_code)]
    pub cut_in_flight: HashSet<Want>,
    stopped: Arc<AtomicBool>,
    jobs: Option<Sender<(Want, cav_prof::Context)>>,
    done: Receiver<(Want, Made)>,
    handles: Vec<JoinHandle<()>>,
}

impl Maker {
    /// `threads` threads (at least one) making `world`'s chunks and bricks, reading each chunk
    /// from `cache` first when there is one and writing each one made to it. Workers hold only a
    /// [`Weak`] reference to `cache` and join cleanly on [`Drop`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hash: u64,
        wire_key: u64,
        use_cut: bool,
        surface_min_level: u8,
        world: Arc<World>,
        cache: Option<Arc<Mutex<Cache>>>,
        coarse_memo: Arc<SharedCoarseMemo>,
        threads: usize,
    ) -> Self {
        let threads = threads.max(1);
        let (jobs, wanted) = channel::<(Want, cav_prof::Context)>();
        let wanted = Arc::new(Mutex::new(wanted));
        let (sent, done) = channel();
        let stopped = Arc::new(AtomicBool::new(false));
        let weak_cache = cache.as_ref().map(Arc::downgrade);
        let weak_memo = Arc::downgrade(&coarse_memo);
        let mut handles = Vec::with_capacity(threads);
        for n in 0..threads {
            let (wanted, sent, world) = (Arc::clone(&wanted), sent.clone(), Arc::clone(&world));
            let worker_stop = Arc::clone(&stopped);
            let cache = weak_cache.clone();
            let memo = weak_memo.clone();
            // A thread that cannot be made leaves the others to do the work.
            if let Ok(handle) = std::thread::Builder::new().name(format!("cav-world-{n}")).spawn(move || {
                cav_prof::register_thread(&format!("cav-world-{n}"));
                loop {
                    if worker_stop.load(Ordering::Acquire) {
                        return;
                    }
                    // The lock is held only while waiting for the next job.
                    let next = wanted.lock().map(|w| w.recv());
                    let Ok(Ok((want, prof_ctx))) = next else { return };
                    if worker_stop.load(Ordering::Acquire) {
                        return;
                    }
                    // A panic making one thing is that thing refused, not a job left in flight
                    // for good (the S25 interim review's M9).
                    let result = {
                        let _adopted = cav_prof::adopt(prof_ctx);
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            made(&world, cache.as_ref(), &memo, use_cut, surface_min_level, hash, want)
                        }))
                        .unwrap_or_else(|_| {
                            Made::Refused(format!(
                                "chunk {:?} could not be made: its maker panicked",
                                want.1.to_array()
                            ))
                        })
                    };
                    if sent.send((want, result)).is_err() {
                        return;
                    }
                }
            }) {
                handles.push(handle);
            }
        }
        Self {
            hash,
            wire_key,
            use_cut,
            surface_min_level,
            threads,
            in_flight: HashSet::new(),
            cut_in_flight: HashSet::new(),
            stopped,
            jobs: Some(jobs),
            done,
            handles,
        }
    }

    /// Hands `want` to the threads.
    pub fn send(&mut self, want: Want, prof_ctx: cav_prof::Context) {
        if let Some(jobs) = &self.jobs
            && jobs.send((want, prof_ctx)).is_ok()
        {
            self.in_flight.insert(want);
        }
    }

    /// Unused natively (`can_wait() == true`); present for parity with [`super::maker_web::Maker`].
    #[allow(dead_code)]
    pub fn send_cut_error(&mut self, _want: Want) {}

    /// Unused natively (`can_wait() == true`); present for parity with [`super::maker_web::Maker`].
    #[allow(dead_code)]
    pub fn take_cut_errors(&mut self) -> Vec<(Want, super::wire::CutErrorWithBrickAnswer)> {
        Vec::new()
    }

    /// What is done; when `wait` and nothing is, waits (up to a second) for the first and, while
    /// enough work remains in flight to keep every worker busy, gathers a small wave so a settle of
    /// thousands of chunks does not wake the main thread once per item.
    pub fn done(&mut self, wait: bool) -> Vec<(Want, Made)> {
        let mut out: Vec<(Want, Made)> = self.done.try_iter().collect();
        if wait && !self.in_flight.is_empty() {
            if out.is_empty()
                && let Ok(first) = self.done.recv_timeout(std::time::Duration::from_secs(1))
            {
                out.push(first);
                out.extend(self.done.try_iter());
            }
            let wave = (2 * self.threads).clamp(8, 64);
            while out.len() < wave && self.in_flight.len().saturating_sub(out.len()) > self.threads {
                let Ok(next) = self.done.recv_timeout(std::time::Duration::from_millis(15)) else {
                    break;
                };
                out.push(next);
                out.extend(self.done.try_iter());
            }
        }
        for (want, _) in &out {
            self.in_flight.remove(want);
        }
        out
    }
}

impl Drop for Maker {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        self.jobs.take();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// One thing wanted, made: a chunk read from `cache` when it is there, else made and staged for
/// background writing; a brick made.
fn made(
    world: &World,
    cache: Option<&Weak<Mutex<Cache>>>,
    memo: &Weak<SharedCoarseMemo>,
    use_cut: bool,
    surface_min_level: u8,
    hash: u64,
    want: Want,
) -> Made {
    let (level, key) = want;
    let strong_cache = cache.and_then(Weak::upgrade);
    let record = if level == 0 {
        strong_cache
            .as_ref()
            .map(|c| c.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
            .and_then(|mut c| c.load_record(hash, &world.grid, key))
    } else {
        None
    };
    if let Some(bytes) = record
        && let Ok(cells) = packed::decode_cells(&bytes, world.grid.supersample, key)
    {
        return Made::Cached(cells.map(Arc::new));
    }
    let strong_memo = memo.upgrade();
    match (make_one(world, want, use_cut, surface_min_level, strong_memo.as_deref()), strong_cache) {
        (Made::Chunk(cells), Some(cache)) => {
            // A cache poisoned by a panic elsewhere is still used (it holds only files).
            cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).store(
                hash,
                &world.grid,
                key,
                cells.as_deref(),
            );
            Made::Stored(cells)
        }
        (made, _) => made,
    }
}
