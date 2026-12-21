//! Native background-thread builder for initial [`super::AutoLightVolume`] emitter trees so
//! frame 0 never blocks the UI thread on full-world voxelisation.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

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

pub(super) struct AutoLightJob {
    world: u64,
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
        let tx_thread = tx.clone();
        let spec = world_spec.clone();
        let resident = chunks.clone();
        let spawned = std::thread::Builder::new().name("cav-auto-light".into()).spawn(move || {
            let sim_world = Arc::new(World::new(&spec));
            let res = sim_world
                .build_flat_light_and_tree(params, Some(&resident))
                .map(|opt| opt.map(|(tree, flat)| (Some(sim_world), tree, flat)));
            let _ = tx_thread.send(res);
        });
        if spawned.is_err() {
            // If thread creation fails, fall back inline so lighting still converges.
            let sim_world = Arc::new(World::new(world_spec));
            let res = sim_world
                .build_flat_light_and_tree(params, Some(chunks))
                .map(|opt| opt.map(|(tree, flat)| (Some(sim_world), tree, flat)));
            let _ = tx.send(res);
        }
        Self { world: world_hash, rx }
    }

    pub const fn world(&self) -> u64 {
        self.world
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
