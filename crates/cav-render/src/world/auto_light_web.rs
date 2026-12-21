//! Browser Web Worker-backed builder for initial [`super::AutoLightVolume`] emitter trees.
//!
//! When an [`super::auto_light_wire::Remote`] worker pool is installed, the `(World::new +
//! build_flat_light_and_tree)` work runs off the UI thread on a Dedicated Web Worker. When no
//! remote is installed (e.g. Node.js tests), frame 0 returns immediately without blocking on
//! full-world voxelisation and subsequent polls build incrementally from resident chunks only.

use std::sync::Arc;

use cav_core::voxel::world::ChunkKey;
use cav_sim::world::World;
use cav_sim::world::emitters::{EmitterTree, WorldEmitters};
use cav_sim::world::light::flat::FlatLight;
use cav_sim::world::light::{LightParams, LightScene};
use cav_sim::world::octree;

use super::ChunkMap;

pub(super) type BuildResult = Result<Option<(Option<Arc<World>>, EmitterTree, FlatLight)>, String>;

pub(super) enum BuildPoll {
    Pending,
    Ready(BuildResult),
}

enum Mode {
    Remote {
        remote: std::rc::Rc<dyn super::auto_light_wire::Remote>,
        ticket: u64,
    },
    IncrementalFallback {
        spec: Box<cav_sim::world::WorldSpec>,
        params: LightParams,
        resident: ChunkMap,
        polls: u32,
    },
}

pub(super) struct AutoLightJob {
    world: u64,
    mode: Mode,
}

impl AutoLightJob {
    pub fn start(
        world_hash: u64,
        world_spec: &cav_sim::world::WorldSpec,
        params: LightParams,
        chunks: &ChunkMap,
    ) -> Self {
        let mode = if let Some(remote) = super::auto_light_wire::remote() {
            let ticket = remote.send(world_spec.full_spec_hash(), world_spec, params, chunks);
            Mode::Remote { remote, ticket }
        } else {
            Mode::IncrementalFallback {
                spec: Box::new(world_spec.clone()),
                params,
                resident: chunks.clone(),
                polls: 0,
            }
        };
        Self { world: world_hash, mode }
    }

    pub const fn world(&self) -> u64 {
        self.world
    }

    pub const fn is_resident_only(&self) -> bool {
        matches!(self.mode, Mode::IncrementalFallback { .. })
    }

    pub fn try_take(&mut self) -> BuildPoll {
        match &mut self.mode {
            Mode::Remote { remote, ticket } => match remote.take(*ticket) {
                Some(Ok(Some((tree, flat)))) => BuildPoll::Ready(Ok(Some((None, tree, flat)))),
                Some(Ok(None)) => BuildPoll::Ready(Ok(None)),
                Some(Err(err)) => BuildPoll::Ready(Err(err)),
                None => BuildPoll::Pending,
            },
            Mode::IncrementalFallback { spec, params, resident, polls } => {
                // Never block frame 0 on full-world voxelisation when no worker pool is present.
                if *polls == 0 {
                    *polls = 1;
                    return BuildPoll::Pending;
                }
                BuildPoll::Ready(build_resident_only(spec, *params, resident))
            }
        }
    }
}

impl Drop for AutoLightJob {
    fn drop(&mut self) {
        if let Mode::Remote { remote, ticket } = &self.mode {
            remote.cancel(*ticket);
        }
    }
}

fn build_resident_only(
    world_spec: &cav_sim::world::WorldSpec,
    params: LightParams,
    resident: &ChunkMap,
) -> BuildResult {
    let sim_world = Arc::new(World::new(world_spec));
    let keys: Vec<ChunkKey> = resident
        .iter()
        .filter(|(_, cells)| super::chunk_cells_has_glow(cells, &sim_world.glow))
        .map(|(k, _)| *k)
        .collect();
    if keys.is_empty() {
        return Ok(None);
    }
    let mut level_keys = keys.clone();
    let mut top = 0u8;
    while level_keys.len() > octree::MAX_ROOTS && top < octree::MAX_LEVEL {
        level_keys = level_keys.into_iter().map(|k| k.parent()).collect();
        level_keys.sort_unstable();
        level_keys.dedup();
        top += 1;
    }
    let field = WorldEmitters::from_world_with_resident(&sim_world, resident);
    let tree = EmitterTree::build(&field, &keys, top, 1).map_err(|e| e.to_string())?;
    if tree.is_empty() {
        return Ok(None);
    }
    let flat = LightScene::new(&field, &tree, None, params)?.flatten();
    Ok(Some((Some(sim_world), tree, flat)))
}
