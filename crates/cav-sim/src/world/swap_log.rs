//! The swap log: which node of the world changed level, when, from what to what
//! (`TASK-S25-55`, `docs/research/lod-transitions.md` §6 `LT-7`).
//!
//! A frame of the world is a list of drawn items `(level, key)` (a brick of `2^level` chunks, as
//! [`crate::world::clipmap`] names them). Fed one frame after another, a [`SwapLog`] records a
//! [`Swap`] for each item that is drawn now and was not the frame before: its `node`, the `frame`
//! (counted from 0 by the log), the level that drew its place before (`from`; `None` where nothing
//! did) and its own level (`to`). A swap with `to < from` is a refinement, with `to > from` a
//! **coarsening**. The log has no renderer in it: the CPU cut simulator
//! ([`crate::world::lod_audit`]) and the renderer's `WorldGpu::swap_log` feed it the same way, so
//! the numbers of the two are comparable **when both are given the same kind of list**: the renderer's
//! lists hold bricks with matter only, so the CPU simulator is given a [`crate::world::lod_audit::Matter`]
//! (the first measurement listed air bricks too, and overstated `LT-7`; see `docs/slices/S25.md` §7.49).
//!
//! `from` is `None` not only where nothing was drawn before but also where an item **enters** the
//! picture (the frustum's edge, a streamed-in brick): such a swap is a first appearance, not a
//! change of level, and is never a coarsening. A node listed twice in one frame counts once.
//!
//! Memory: the log keeps one counter per node and per place ever drawn, so it grows with the
//! world's distinct nodes (bounded by the cut's reach, a few tens of thousands in the audits), and
//! at most [`MAX_SWAPS`] swaps; it is a measuring instrument, off in the application.
//!
//! Frames and units: frames are the caller's; keys are in the world's chunk lattice (chunks of
//! level 0 are the lattice's unit, so the place of an item is its box's minimum corner in chunks,
//! `key << level`).

use std::collections::{HashMap, HashSet};

use cav_core::voxel::world::ChunkKey;

use super::clipmap::{MAX_LEVELS, ancestor};

/// The most swaps a log keeps (the rest are counted in [`SwapLog::dropped`], and still count in
/// every tally).
pub const MAX_SWAPS: usize = 1 << 20;

/// One change of level of one place of the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swap {
    /// The item that is drawn from this frame on: its level and brick key.
    pub node: (u8, ChunkKey),
    /// The frame it first appears in, from 0.
    pub frame: u64,
    /// The level that drew the node's first chunk the frame before; `None` if nothing did.
    pub from: Option<u8>,
    /// The node's own level.
    pub to: u8,
}

impl Swap {
    /// Whether this swap makes its place coarser.
    #[must_use]
    pub fn is_coarsening(&self) -> bool {
        self.from.is_some_and(|from| self.to > from)
    }
}

/// What a log has counted, for a run of frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwapTally {
    /// Swaps in all (items that appeared, whether or not anything drew their place before).
    pub swaps: u64,
    /// Swaps that made their place coarser.
    pub coarsenings: u64,
    /// Items that came back: swaps of a node that was drawn, left and appeared again.
    pub reentries: u64,
    /// The most times any one node appeared.
    pub most_appearances: u32,
    /// The most swaps any one place (an item's first chunk) had.
    pub most_swaps_a_place: u32,
}

/// The log of a run of frames.
#[derive(Clone, Debug, Default)]
pub struct SwapLog {
    swaps: Vec<Swap>,
    dropped: u64,
    frame: u64,
    previous: HashSet<(u8, ChunkKey)>,
    appearances: HashMap<(u8, ChunkKey), u32>,
    per_place: HashMap<[i64; 3], u32>,
    tally: SwapTally,
}

/// The place of an item: its box's minimum corner, in chunks of level 0.
#[must_use]
pub fn place_of(node: (u8, ChunkKey)) -> [i64; 3] {
    let (level, key) = node;
    [key.x << level, key.y << level, key.z << level]
}

impl SwapLog {
    /// An empty log, before frame 0.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The next frame's drawn items. The first frame records no swap (nothing was drawn before it;
    /// the log starts from what is drawn).
    pub fn observe(&mut self, drawn: &[(u8, ChunkKey)]) {
        let first = self.frame == 0;
        let current: HashSet<(u8, ChunkKey)> = drawn.iter().copied().collect();
        let mut counted: HashSet<(u8, ChunkKey)> = HashSet::new();
        if !first {
            // In the order the caller gave, so that a log is a function of its input.
            for &node in drawn {
                if self.previous.contains(&node) || !counted.insert(node) {
                    continue;
                }
                let place = place_of(node);
                let corner = ChunkKey::new(place[0], place[1], place[2]);
                let from = (0..MAX_LEVELS).find(|&l| self.previous.contains(&(l, ancestor(0, corner, l))));
                let swap = Swap { node, frame: self.frame, from, to: node.0 };
                self.tally.swaps += 1;
                if swap.is_coarsening() {
                    self.tally.coarsenings += 1;
                }
                let seen = self.appearances.entry(node).or_insert(0);
                *seen += 1;
                if *seen > 1 {
                    self.tally.reentries += 1;
                }
                self.tally.most_appearances = self.tally.most_appearances.max(*seen);
                let at = self.per_place.entry(place).or_insert(0);
                *at += 1;
                self.tally.most_swaps_a_place = self.tally.most_swaps_a_place.max(*at);
                if self.swaps.len() < MAX_SWAPS {
                    self.swaps.push(swap);
                } else {
                    self.dropped += 1;
                }
            }
        } else {
            for &node in drawn {
                self.appearances.insert(node, 1);
            }
        }
        self.previous = current;
        self.frame += 1;
    }

    /// The frames observed.
    #[must_use]
    pub fn frames(&self) -> u64 {
        self.frame
    }

    /// The swaps kept, in the order they happened.
    #[must_use]
    pub fn swaps(&self) -> &[Swap] {
        &self.swaps
    }

    /// Swaps not kept for want of room ([`MAX_SWAPS`]); counted in [`Self::tally`] all the same.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// What the log has counted.
    #[must_use]
    pub fn tally(&self) -> SwapTally {
        self.tally
    }

    /// The log as text, one swap a line: `frame level key.x key.y key.z from to`, `from` `-` where
    /// nothing drew the place before. What the gpu tier writes for the record.
    #[must_use]
    pub fn to_text(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        for s in &self.swaps {
            let from = s.from.map_or_else(|| "-".to_owned(), |f| f.to_string());
            let _ = writeln!(
                out,
                "{} {} {} {} {} {} {}",
                s.frame, s.node.0, s.node.1.x, s.node.1.y, s.node.1.z, from, s.to
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(x: i64, y: i64, z: i64) -> ChunkKey {
        ChunkKey::new(x, y, z)
    }

    /// Eight level-0 chunks are replaced by their level-1 parent and back: two swaps of the
    /// parent and eight of the children, the coarsenings counted, the children's second
    /// appearance a re-entry.
    #[test]
    fn a_swap_is_recorded_with_its_levels_and_a_return_counts_as_a_reentry() {
        let kids: Vec<(u8, ChunkKey)> = (0..8).map(|i| (0u8, k(i & 1, (i >> 1) & 1, (i >> 2) & 1))).collect();
        let parent = [(1u8, k(0, 0, 0))];
        let mut log = SwapLog::new();
        log.observe(&kids); // frame 0: nothing recorded
        log.observe(&kids);
        log.observe(&parent); // frame 2: coarsening
        log.observe(&parent);
        log.observe(&kids); // frame 4: refinement, eight swaps, each a re-entry
        let t = log.tally();
        assert_eq!(log.frames(), 5);
        assert_eq!(t.swaps, 9);
        assert_eq!(t.coarsenings, 1);
        assert_eq!(log.swaps()[0], Swap { node: (1, k(0, 0, 0)), frame: 2, from: Some(0), to: 1 });
        assert_eq!(t.reentries, 8);
        assert_eq!(t.most_appearances, 2);
        // Control: a steady picture records nothing.
        let mut steady = SwapLog::new();
        for _ in 0..10 {
            steady.observe(&kids);
        }
        assert_eq!(steady.tally(), SwapTally::default());
        assert!(steady.swaps().is_empty());
    }

    /// A node listed twice in one frame is one swap.
    #[test]
    fn a_node_listed_twice_in_a_frame_counts_once() {
        let mut log = SwapLog::new();
        log.observe(&[(0, k(0, 0, 0))]);
        log.observe(&[(0, k(0, 0, 0)), (0, k(1, 0, 0)), (0, k(1, 0, 0))]);
        assert_eq!(log.tally().swaps, 1);
        // Control: counted twice it would be 2.
        assert_eq!(log.swaps().len(), 1);
    }

    /// An item over a place nothing drew has no `from`.
    #[test]
    fn a_swap_over_nothing_has_no_from() {
        let mut log = SwapLog::new();
        log.observe(&[(0, k(0, 0, 0))]);
        log.observe(&[(0, k(0, 0, 0)), (2, k(5, 0, 0))]);
        assert_eq!(log.swaps().len(), 1);
        assert_eq!(log.swaps()[0].from, None);
        assert!(!log.swaps()[0].is_coarsening());
    }
}
