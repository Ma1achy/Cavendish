//! Persistent single-worker builder for initial [`super::AutoLightVolume`] emitter trees so
//! frame 0 never blocks the UI thread and rapid scene switches never spawn unbounded OS threads.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use cav_sim::world::World;
use cav_sim::world::emitters::EmitterTree;
use cav_sim::world::light::LightParams;
use cav_sim::world::light::flat::FlatLight;

use super::ChunkMap;

pub(super) type BuildResult = Result<Option<(Option<Arc<World>>, EmitterTree, FlatLight)>, String>;

pub(super) enum BuildPoll {
    Pending,
    Ready(BuildResult),
}

struct PendingRequest {
    spec: cav_sim::world::WorldSpec,
    params: LightParams,
    resident: ChunkMap,
    cancel: Arc<AtomicBool>,
    tx: Sender<BuildResult>,
}

struct WorkerState {
    next: Option<PendingRequest>,
}

struct WorkerMailbox {
    state: Mutex<WorkerState>,
    wake: Condvar,
    alive: AtomicBool,
}

static WORKER: OnceLock<Arc<WorkerMailbox>> = OnceLock::new();

fn worker_mailbox() -> &'static Arc<WorkerMailbox> {
    WORKER.get_or_init(|| {
        let mailbox = Arc::new(WorkerMailbox {
            state: Mutex::new(WorkerState { next: None }),
            wake: Condvar::new(),
            alive: AtomicBool::new(true),
        });
        let runner = Arc::clone(&mailbox);
        let spawned = std::thread::Builder::new().name("cav-auto-light".into()).spawn(move || {
            loop {
                let req = {
                    let mut guard = runner.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    while guard.next.is_none() {
                        guard = runner.wake.wait(guard).unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    guard.next.take().expect("checked non-empty")
                };
                if req.cancel.load(Ordering::Acquire) {
                    continue;
                }
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let sim_world = Arc::new(World::new(&req.spec));
                    if req.cancel.load(Ordering::Acquire) {
                        return None;
                    }
                    Some(
                        sim_world
                            .build_flat_light_and_tree(req.params, Some(&req.resident))
                            .map(|opt| opt.map(|(tree, flat)| (Some(sim_world), tree, flat))),
                    )
                }))
                .unwrap_or_else(|_| Some(Err("background auto-light worker panicked".to_owned())));
                if let Some(res) = res
                    && !req.cancel.load(Ordering::Acquire)
                {
                    let _ = req.tx.send(res);
                }
            }
        });
        if spawned.is_err() {
            mailbox.alive.store(false, Ordering::Release);
        }
        mailbox
    })
}

pub(super) struct AutoLightJob {
    world: u64,
    cancel: Arc<AtomicBool>,
    rx: Receiver<BuildResult>,
}

impl AutoLightJob {
    pub fn start(
        world_hash: u64,
        world_spec: &cav_sim::world::WorldSpec,
        params: LightParams,
        chunks: &ChunkMap,
    ) -> Self {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let mailbox = worker_mailbox();
        if !mailbox.alive.load(Ordering::Acquire) {
            let _ = tx.send(Err("could not start background auto-light worker thread".to_owned()));
            return Self { world: world_hash, cancel, rx };
        }
        let req = PendingRequest {
            spec: world_spec.clone(),
            params,
            resident: chunks.clone(),
            cancel: Arc::clone(&cancel),
            tx,
        };
        {
            let mut guard = mailbox.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(superseded) = guard.next.replace(req) {
                superseded.cancel.store(true, Ordering::Release);
            }
        }
        mailbox.wake.notify_one();
        Self { world: world_hash, cancel, rx }
    }

    pub const fn world(&self) -> u64 {
        self.world
    }

    pub const fn is_resident_only(&self) -> bool {
        false
    }

    pub fn try_take(&mut self) -> BuildPoll {
        match self.rx.try_recv() {
            Ok(res) => BuildPoll::Ready(res),
            Err(TryRecvError::Empty) => BuildPoll::Pending,
            Err(TryRecvError::Disconnected) => {
                BuildPoll::Ready(Err("auto-light worker disconnected".to_owned()))
            }
        }
    }
}

impl Drop for AutoLightJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}
