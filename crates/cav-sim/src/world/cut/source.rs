//! A [`World`] as a [`CutSource`]: `E` and the cost of each node from its coarse brick
//! (`TASK-S25-56`'s [`cav_core::voxel::coarse::CoarseBrick`]).
//!
//! A node `(level, key)` is empty when no piece, layer or edit reaches its box, or when its brick
//! holds nothing. Otherwise `E` is the brick's [`cav_core::voxel::coarse::CoarseError::total`]
//! (metres: `max(E_geom, E_swap, E_app, children)`, monotone up the tree), converted by
//! [`to_error_units`] (rounded up); level-0 nodes are the finest matter and have `E = 0`. The cost
//! is the number of surface cells of the brick (its quadrics: one vertex each for a surface mesh,
//! at least 1). A brick that cannot be made (a chunk over its caps) is drawn with `E = 0` and cost
//! 1 (the cut does not hide it), **counted** in [`CutSource::failures`] (so [`super::Cut::failed`]
//! reports it) and **not remembered**: the next ask tries again, so a transient failure heals.
//!
//! Answers are remembered, so asking twice costs nothing; the coarse cache is the one
//! [`World::coarse_brick`] fills. Not `Sync` (interior mutability): one cut at a time.

use std::cell::RefCell;
use std::collections::BTreeMap;

use cav_core::voxel::coarse::CoarseCache;
use cav_core::voxel::world::ChunkKey;

use super::{CutSource, NodeInfo, to_error_units};
use crate::world::World;
use crate::world::clipmap::MAX_LEVELS;

/// The most roots a [`WorldCut`] starts from.
const MOST_ROOTS: usize = 8;

/// Cached per-node geometry/swap and appearance errors (`(NodeInfo, geom_error, app_error)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MemoEntry {
    info: NodeInfo,
    geom_error: u64,
    app_error: u64,
}

/// A world's bricks for the cut.
pub struct WorldCut<'a> {
    world: &'a World,
    top: u8,
    roots: Vec<ChunkKey>,
    cache: RefCell<CoarseCache>,
    memo: RefCell<BTreeMap<(u8, ChunkKey), MemoEntry>>,
    failed: std::cell::Cell<u64>,
}

impl<'a> WorldCut<'a> {
    /// The cut source of `world`, or `None` when the world holds nothing. The top level is the
    /// lowest at which the world's extent is at most [`MOST_ROOTS`] bricks.
    #[must_use]
    pub fn new(world: &'a World) -> Option<Self> {
        let extent = world.extent()?;
        for top in 0..MAX_LEVELS {
            let (lo, hi) = world.grid.bricks_of(top, &extent);
            let count = (hi.x - lo.x + 1) * (hi.y - lo.y + 1) * (hi.z - lo.z + 1);
            if count as usize <= MOST_ROOTS || top == MAX_LEVELS - 1 {
                let mut roots = Vec::new();
                for x in lo.x..=hi.x {
                    for y in lo.y..=hi.y {
                        for z in lo.z..=hi.z {
                            roots.push(ChunkKey::new(x, y, z));
                        }
                    }
                }
                return Some(Self {
                    world,
                    top,
                    roots,
                    cache: RefCell::new(CoarseCache::new()),
                    memo: RefCell::default(),
                    failed: std::cell::Cell::new(0),
                });
            }
        }
        None
    }
}

impl CutSource for WorldCut<'_> {
    fn top_level(&self) -> u8 {
        self.top
    }

    fn roots(&self) -> Vec<ChunkKey> {
        self.roots.clone()
    }

    fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
        if let Some(entry) = self.memo.borrow().get(&(level, key)) {
            return entry.info;
        }
        let empty =
            MemoEntry { info: NodeInfo { empty: true, error: 0, cost: 0 }, geom_error: 0, app_error: 0 };
        let entry = if !self.world.reaches_brick(level, key) {
            empty
        } else {
            match self.world.coarse_brick_status(level, key, &mut self.cache.borrow_mut()) {
                Ok(out) => match out.brick {
                    None if out.exact => empty,
                    None => {
                        let cell_err = to_error_units(
                            &self.world.grid,
                            self.world.grid.pitch * f64::from(1u32 << level),
                        );
                        MemoEntry {
                            info: NodeInfo { empty: false, error: cell_err, cost: 1 },
                            geom_error: cell_err,
                            app_error: cell_err,
                        }
                    }
                    Some(brick) => MemoEntry {
                        info: NodeInfo {
                            empty: false,
                            error: to_error_units(&self.world.grid, f64::from(brick.error.total())),
                            cost: (brick.quadric.len() as u64).max(1),
                        },
                        geom_error: to_error_units(&self.world.grid, f64::from(brick.error.geom_total())),
                        app_error: to_error_units(&self.world.grid, f64::from(brick.error.app_total())),
                    },
                },
                Err(_) => {
                    self.failed.set(self.failed.get() + 1);
                    return NodeInfo { empty: false, error: 0, cost: 1 };
                }
            }
        };
        self.memo.borrow_mut().insert((level, key), entry);
        entry.info
    }

    fn geom_error(&self, level: u8, key: ChunkKey) -> u64 {
        let _ = self.info(level, key);
        self.memo.borrow().get(&(level, key)).map_or(0, |e| e.geom_error)
    }

    fn app_error(&self, level: u8, key: ChunkKey) -> u64 {
        let _ = self.info(level, key);
        self.memo.borrow().get(&(level, key)).map_or(0, |e| e.app_error)
    }

    fn failures(&self) -> u64 {
        self.failed.get()
    }
}
