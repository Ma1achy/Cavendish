//! What each scene pane draws of the world's levels (S5, `cav_sim::world::lod_view`): its LOD
//! view's draw list and its world overlay's boxes, made from what the forward stage's world read
//! made (the octree's nodes, each tower's cut), with no walk of its own.
//!
//! Made again when a command changes the scene or a view, and when a world read arrives
//! ([`crate::Engine::poll`]); each frame is bounded by `lod_view`'s caps.

use std::sync::Arc;

use cav_sim::voxel_view::Overlay;
use cav_sim::world::lod_view::{LodFrame, LodView, ReadView, WorldOverlay, lod_frame};
use cav_sim::{PaneContent, ViewSpec};

use crate::MAX_PANES;

/// The world overlay a pane draws for `overlay`: the one it names, or else, for the voxel
/// overlays that have a world's counterpart, `leaves` as the octree's leaves
/// ([`WorldOverlay::Leaves`]) and `tree` as its nodes by depth ([`WorldOverlay::Depth`]), so that
/// `overlay.leaf_bounds` and `overlay.octree_depth` draw for a scene whose matter is the world.
#[must_use]
pub fn world_overlay(overlay: &Overlay) -> WorldOverlay {
    match overlay.world {
        WorldOverlay::None if overlay.leaves => WorldOverlay::Leaves,
        WorldOverlay::None if overlay.tree.is_some() => WorldOverlay::Depth,
        named => named,
    }
}

/// Whether a pane's world overlay needs the world's read (the octree's nodes, the towers' cuts)
/// to have arrived before it can be drawn: every one but none and the level tint, which the
/// renderer works out itself.
#[must_use]
pub fn needs_read(view: &ViewSpec) -> bool {
    !matches!(world_overlay(&view.overlay), WorldOverlay::None | WorldOverlay::Level)
        || !matches!(view.lod_view, cav_sim::world::lod_view::LodView::Camera)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PaneLodKey {
    lod_view: LodView,
    overlay: WorldOverlay,
}

/// Each pane's LOD frame, and the read they were made from.
#[derive(Debug, Default)]
pub struct Lods {
    frames: [Option<LodFrame>; MAX_PANES],
    keys: [Option<PaneLodKey>; MAX_PANES],
    cut_stamps: [Option<(u64, u64, usize)>; MAX_PANES],
    /// The read the frames were made from (by pointer: a new read is a new value).
    read: Option<Arc<ReadView>>,
}

impl Lods {
    /// Makes each scene pane's frame for its view, from `read` (None before the world is read, and
    /// for a scene with no world: then a pane that asks for none has none).
    pub fn refresh(
        &mut self,
        views: &[ViewSpec],
        contents: &[PaneContent],
        read: Option<Arc<ReadView>>,
        world: bool,
    ) {
        let same_read = match (&self.read, &read) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        self.read = read;
        for (pane, slot) in self.frames.iter_mut().enumerate() {
            match (views.get(pane), contents.get(pane)) {
                (Some(view), Some(PaneContent::Scene)) if world => {
                    let overlay = world_overlay(&view.overlay);
                    let key = PaneLodKey { lod_view: view.lod_view.clone(), overlay };
                    if same_read && slot.is_some() && self.keys[pane].as_ref() == Some(&key) {
                        continue;
                    }
                    // A cut takes about 0.1 µs, under the spans' 5 µs grain (PR-P7): a counter.
                    cav_prof::count!(work, "lod.cuts", 1);
                    *slot = Some(lod_frame(&view.lod_view, overlay, self.read.as_deref()));
                    self.keys[pane] = Some(key);
                    self.cut_stamps[pane] = None;
                }
                _ => {
                    *slot = None;
                    self.keys[pane] = None;
                    self.cut_stamps[pane] = None;
                }
            }
        }
    }

    /// Gives each pane's frame the cut its camera wants and its [`cav_sim::world::lod_view::CutHandover`]
    /// payload (`TASK-S25-63`, `TASK-S25-64`), or none when [`LodFrame::list`] already names an
    /// explicit tower LOD draw list (`E6`).
    pub fn set_cuts(
        &mut self,
        mut cut: impl FnMut(
            usize,
        )
            -> (Option<Vec<crate::world::Entry>>, Option<cav_sim::world::lod_view::CutHandover>),
    ) {
        self.cut_stamps = [None; MAX_PANES];
        for (pane, slot) in self.frames.iter_mut().enumerate() {
            if let Some(frame) = slot {
                if frame.list.is_none() {
                    let (list, handover) = cut(pane);
                    frame.cut = list;
                    frame.handover = handover;
                } else {
                    frame.cut = None;
                    frame.handover = None;
                }
            }
        }
    }

    /// As [`Self::set_cuts`], skipping `cut(pane)` when `stamp(pane)` matches the pane's already-cached
    /// cut/handover stamp so camera drags avoid cloning `CutTree` and `Vec<Entry>` on steady cuts.
    pub fn set_cuts_stamped(
        &mut self,
        stamp: impl Fn(usize) -> Option<(u64, u64, usize)>,
        mut cut: impl FnMut(
            usize,
        )
            -> (Option<Vec<crate::world::Entry>>, Option<cav_sim::world::lod_view::CutHandover>),
    ) {
        for (pane, slot) in self.frames.iter_mut().enumerate() {
            if let Some(frame) = slot {
                if frame.list.is_none() {
                    let s = stamp(pane);
                    if (s.is_some() && self.cut_stamps[pane] == s)
                        || (s.is_none()
                            && self.cut_stamps[pane].is_none()
                            && frame.cut.is_none()
                            && frame.handover.is_none())
                    {
                        continue;
                    }
                    let (list, handover) = cut(pane);
                    frame.cut = list;
                    frame.handover = handover;
                    self.cut_stamps[pane] = s;
                } else {
                    frame.cut = None;
                    frame.handover = None;
                    self.cut_stamps[pane] = None;
                }
            } else {
                self.cut_stamps[pane] = None;
            }
        }
    }

    /// As [`Self::set_cuts_stamped`], updating `frame.cut` and `frame.handover` in place to reuse
    /// `Vec` allocations and also skipping updates when only `live.known()` changed without altering
    /// `handover_stamp` or [`CutTree`](cav_sim::world::live_cut::CutTree).
    pub fn set_cuts_stamped_in_place(
        &mut self,
        stamp: impl Fn(usize) -> Option<(u64, u64, usize)>,
        tree_unchanged: impl Fn(usize, &cav_sim::world::lod_view::CutHandover) -> bool,
        mut fill: impl FnMut(
            usize,
            &mut Option<Vec<crate::world::Entry>>,
            &mut Option<cav_sim::world::lod_view::CutHandover>,
        ),
    ) {
        for (pane, slot) in self.frames.iter_mut().enumerate() {
            if let Some(frame) = slot {
                if frame.list.is_none() {
                    let s = stamp(pane);
                    let unchanged = match (s, self.cut_stamps[pane]) {
                        (Some(cur), Some(prev)) => {
                            cur.0 == prev.0
                                && cur.1 == prev.1
                                && (cur.2 == prev.2
                                    || frame.handover.as_ref().is_some_and(|h| tree_unchanged(pane, h)))
                        }
                        (None, None) => frame.cut.is_none() && frame.handover.is_none(),
                        _ => false,
                    };
                    if unchanged {
                        self.cut_stamps[pane] = s;
                        continue;
                    }
                    fill(pane, &mut frame.cut, &mut frame.handover);
                    self.cut_stamps[pane] = s;
                } else {
                    frame.cut = None;
                    frame.handover = None;
                    self.cut_stamps[pane] = None;
                }
            } else {
                self.cut_stamps[pane] = None;
            }
        }
    }

    /// Whether `read` is not the one the frames were made from.
    #[must_use]
    pub fn stale(&self, read: Option<&Arc<ReadView>>) -> bool {
        match (&self.read, read) {
            (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
            (None, None) => false,
            _ => true,
        }
    }

    /// Pane `pane`'s frame, when it shows a scene with a world.
    #[must_use]
    pub fn frame(&self, pane: usize) -> Option<&LodFrame> {
        self.frames.get(pane).and_then(Option::as_ref)
    }
}
