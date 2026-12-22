//! Tests of [`LiveCut`]. The criteria were written before any was run:
//!
//! 1. **The rule, unchanged.** With all the allowance it needs, the nodes of levels 1 and up are
//!    exactly those of `select` over a `WorldCut` (the same eye, view and state); the live cut
//!    differs only in drawing a chunk that pieces reach but that voxelises empty (it never builds
//!    one), so its level-0 nodes are a superset. Control: no allowance gives the roots alone.
//! 2. **Never a hole, however little it may build.** At every allowance from 0 up, the drawn set is
//!    a partition of what the pieces reach (0 holes, 0 overlaps); `built` is at most the allowance;
//!    and asking again with the same view, a node at a time, reaches the full cut with
//!    `provisional == 0` in a bounded number of calls (at most the nodes of the full cut's ancestors).
//!    Control: a source that drops what it cannot make (the unknown node left out) has holes.
//! 3. **Kept, not remade.** A second cut of the same view builds 0 bricks; the memo holds a few
//!    bytes a node, and the pyramid cache never keeps more than `MAX_KEPT_BRICKS` bricks after a cut.
//! 4. **The budget is in nodes.** With a budget of 40 nodes the cost is at most 40, `tau_eff` is
//!    above `τ`, and the cut is still a partition. Control: no budget draws more than 40.
//! 5. **The same on every call.** Two fresh live cuts of one world give the same cut (a pure function
//!    of the world, the view and the state).

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::voxel::world::ChunkKey;

use super::*;
use crate::MaterialSpec;
use crate::world::cut::{CutOptions, CutState, WorldCut, partition_defects, select};
use crate::world::tests::world_of;
use crate::world::{PieceKind, PieceSpec, World, WorldSpec};

/// Terrain, a house and a thin wall at 0.2 m pitch (the same world as the cut's own tests).
fn spec() -> WorldSpec {
    let piece =
        |label: &str, material: usize, kind: PieceKind| PieceSpec { label: label.into(), material, kind };
    let mut spec = world_of(
        0.2,
        vec![
            piece("house", 1, PieceKind::Box { centre: [7.0, 6.0, 1.3], size: [3.4, 3.6, 2.6] }),
            piece("wall", 2, PieceKind::Box { centre: [14.0, 5.0, 1.3], size: [0.3, 8.0, 2.6] }),
            piece(
                "ground",
                0,
                PieceKind::Terrain {
                    lo: [-10.0, -10.0],
                    hi: [30.0, 30.0],
                    bottom: -2.0,
                    level: 0.5,
                    relief: 0.4,
                    wavelength: 9.0,
                    seed: 5,
                },
            ),
        ],
    );
    spec.materials = vec![
        MaterialSpec::plain("soil", 1800.0, "#78b45a"),
        MaterialSpec::plain("concrete", 2400.0, "#c8bebb"),
        MaterialSpec::plain("timber", 800.0, "#964b32"),
    ];
    spec
}

fn world() -> Arc<World> {
    Arc::new(World::new(&spec()))
}

fn view(world: &World, eye: Vec3) -> View {
    View::perspective(&world.grid, eye, 1080.0, crate::FOV_Y_DEGREES, 16.0 / 9.0, 1.0)
}

const EYE: Vec3 = Vec3::new(11.0, 3.0, 4.0);
const PLENTY: u64 = 100_000;

#[test]
fn a_live_cut_with_all_it_needs_is_the_world_cut() {
    let live = LiveCut::new(world()).expect("matter");
    let v = view(live.world(), EYE);
    let run = live.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY);
    assert_eq!(run.provisional, 0);
    let reference_world = World::new(&spec());
    let source = WorldCut::new(&reference_world).expect("matter");
    let reference = select(&source, &v, None, CutOptions::default(), &CutState::default());
    let coarse = |c: &Cut| c.drawn.iter().copied().filter(|n| n.0 >= 1).collect::<Vec<_>>();
    assert_eq!(coarse(&run.cut), coarse(&reference), "levels 1 and up are the rule's");
    assert!(coarse(&run.cut).len() > 3, "the test needs some coarse node");
    let fine =
        |c: &Cut| c.drawn.iter().copied().filter(|n| n.0 == 0).collect::<std::collections::BTreeSet<_>>();
    assert!(fine(&reference).is_subset(&fine(&run.cut)), "every chunk with matter is drawn");
    // Control: with no allowance nothing is known, and the roots alone are drawn.
    let none = LiveCut::new(world()).expect("matter");
    let bare = none.cut(&v, None, CutOptions::default(), &CutState::default(), 0);
    assert_ne!(coarse(&bare.cut), coarse(&reference), "the control differs: the cut is not the rule's");
    assert!(bare.cut.drawn.iter().all(|n| n.0 == none.top_level()), "the roots alone");
    assert_eq!(bare.provisional, bare.cut.drawn.len() as u64);
}

#[test]
fn a_cut_is_a_partition_at_every_allowance_and_grows_to_the_rule() {
    let live = LiveCut::new(world()).expect("matter");
    let v = view(live.world(), EYE);
    let full = LiveCut::new(world()).expect("matter").cut(
        &v,
        None,
        CutOptions::default(),
        &CutState::default(),
        PLENTY,
    );
    let mut state = CutState::default();
    let mut calls = 0;
    loop {
        let run = live.cut(&v, None, CutOptions::default(), &state, 1);
        assert!(run.built <= 1, "built {} with an allowance of 1", run.built);
        assert_eq!(partition_defects(&live, &run.cut.drawn), (0, 0), "call {calls}");
        state = run.cut.state();
        calls += 1;
        if run.provisional == 0 {
            assert_eq!(run.cut.drawn, full.cut.drawn, "it arrives at the full cut");
            break;
        }
        assert!(calls < 400, "does not arrive");
    }
    assert!(calls > 3, "one at a time takes some calls ({calls}), or the test shows nothing");
    // Control: a source that leaves out what it does not know has holes where the live cut has none.
    let bare = LiveCut::new(world()).expect("matter");
    let run = bare.cut(&v, None, CutOptions::default(), &CutState::default(), 2);
    assert_eq!(partition_defects(&bare, &run.cut.drawn), (0, 0));
    let mut thinned = run.cut.drawn.clone();
    thinned.pop();
    let (holes, _) = partition_defects(&bare, &thinned);
    assert!(holes > 0, "a cut with a node left out has holes: the check sees them");
}

#[test]
fn what_is_known_is_kept_and_the_pyramid_is_bounded() {
    let live = LiveCut::new(world()).expect("matter");
    let v = view(live.world(), EYE);
    let first = live.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY);
    assert!(first.built > 3, "the first cut builds {}", first.built);
    assert!(live.cache.borrow().len() <= MAX_KEPT_BRICKS, "{} bricks kept", live.cache.borrow().len());
    let again = live.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY);
    assert_eq!(again.built, 0, "a second cut makes nothing");
    assert_eq!(again.cut, first.cut);
    let per_node = live.resident_bytes() / live.known().max(1);
    assert!(per_node < 4096, "{per_node} bytes a node");
    // Control: a fresh live cut builds again (so `built == 0` above is the memo's doing).
    let fresh = LiveCut::new(world()).expect("matter");
    assert!(fresh.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY).built > 0);
}

#[test]
fn the_pyramid_is_bounded_during_a_call_and_the_cut_is_the_same() {
    // Pass criterion, written first (the PC ran out of memory over the flights: a settle of 256
    // builds in one call held 960 MB of pyramid): at no build does the pyramid hold more than its
    // bound, and the cut is the one an unbounded pyramid gives (it is only a memo).
    // Control: with the bound out of the way the same call holds more than the small bound, so the
    // bound is what holds it.
    const SMALL: usize = 4;
    let eye = |bound: usize| {
        let live = LiveCut::new(world()).expect("matter");
        live.bound.set(bound);
        let v = view(live.world(), EYE);
        let run = live.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY);
        (run.cut, live.most_bricks_held())
    };
    let (bounded, held) = eye(SMALL);
    assert!(held <= SMALL, "held {held} bricks against a bound of {SMALL}");
    let (free, held_free) = eye(usize::MAX);
    assert!(held_free > SMALL, "the control holds only {held_free}: the bound proves nothing");
    assert_eq!(bounded, free, "the bound changed the cut");
}

#[test]
fn the_budget_is_in_nodes() {
    let live = LiveCut::new(world()).expect("matter");
    let v = view(live.world(), EYE);
    let free = live.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY);
    assert!(free.cut.drawn.len() > 40, "the unbudgeted cut has {} nodes", free.cut.drawn.len());
    let tight = live.cut(&v, Some(Budget { cost: 40 }), CutOptions::default(), &CutState::default(), PLENTY);
    assert!(tight.cut.cost <= 40, "cost {}", tight.cut.cost);
    assert!(
        tight.cut.limited && tight.cut.tau_eff_milli > v.tau_milli,
        "tau_eff {}",
        tight.cut.tau_eff_milli
    );
    assert_eq!(partition_defects(&live, &tight.cut.drawn), (0, 0));
    assert_eq!(tight.cut.cost, tight.cut.drawn.len() as u64, "a node costs 1");
}

#[test]
fn the_same_world_and_view_give_the_same_cut() {
    let eyes = [EYE, Vec3::new(-3.0, 20.0, 1.0), Vec3::new(14.0, 5.0, 30.0)];
    for eye in eyes {
        let a = LiveCut::new(world()).expect("matter");
        let b = LiveCut::new(world()).expect("matter");
        let v = view(a.world(), eye);
        let (ra, rb) = (
            a.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY),
            b.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY),
        );
        assert_eq!(ra.cut, rb.cut, "{eye:?}");
    }
    // Control: another eye gives another cut (the test is not comparing constants).
    let l = LiveCut::new(world()).expect("matter");
    let near = l.cut(&view(l.world(), eyes[0]), None, CutOptions::default(), &CutState::default(), PLENTY);
    let far = l.cut(
        &view(l.world(), Vec3::new(400.0, 400.0, 60.0)),
        None,
        CutOptions::default(),
        &CutState::default(),
        PLENTY,
    );
    assert_ne!(near.cut.drawn, far.cut.drawn);
}

#[test]
fn a_cut_covers_the_world_in_z_as_well_as_in_x_and_y() {
    // TASK-S25-49's z-bounds: the nodes are 3D. An eye 30 m above the ground, then 3 m under it,
    // both draw the ground by nodes whose z reaches it; the near ground is finer than the far one
    // in both; and a node's key z spans at least two values somewhere (a 3D tree, not a column).
    let live = LiveCut::new(world()).expect("matter");
    for eye in [Vec3::new(11.0, 3.0, 30.0), Vec3::new(11.0, 3.0, -3.0)] {
        let v = view(live.world(), eye);
        let run = live.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY);
        assert_eq!(partition_defects(&live, &run.cut.drawn), (0, 0), "{eye:?}");
        let zs: std::collections::BTreeSet<i64> = run.cut.drawn.iter().map(|(_, k)| k.z).collect();
        assert!(zs.len() > 1, "{eye:?}: drawn keys all at one z");
        // The finest drawn level is nearer the eye than the coarsest (distance, not height alone).
        let centre = |(l, k): (u8, ChunkKey)| live.world().grid.brick_box(l, k).centre();
        let finest = run.cut.drawn.iter().filter(|n| n.0 == 0).map(|n| (centre(*n) - eye).length());
        let coarsest = run.cut.drawn.iter().filter(|n| n.0 >= 2).map(|n| (centre(*n) - eye).length());
        let (f, c) = (finest.fold(f64::MAX, f64::min), coarsest.fold(f64::MAX, f64::min));
        assert!(f < c, "{eye:?}: the nearest chunk {f:.1} m, the nearest coarse node {c:.1} m");
    }
}

#[test]
fn cut_tree_propagates_ancestor_emptiness_to_handover_and_direct_only_control_stalls() {
    use crate::world::handover::Handover;

    // Terrain with conservative AABB top `level + relief = -3.45 + 3.50 = +0.05 > 0.0` (`reaches_brick ==
    // true` on all `z = 0` roots and their `dz = 0` children) while every `z >= 0` cell centre sits at
    // `z >= +0.25 > +0.05`, so every `z = 0` root brick builds empty (`Ok(None)`) at `top_level` without
    // `LiveCut` ever visiting its descendants (`I4`).
    let mut wspec = world_of(
        0.5,
        vec![PieceSpec {
            label: "low-hills".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-250.0, -250.0],
                hi: [250.0, 250.0],
                bottom: -6.0,
                level: -3.45,
                relief: 3.50,
                wavelength: 50.0,
                seed: 3,
            },
        }],
    );
    wspec.materials = vec![MaterialSpec::plain("soil", 1800.0, "#78b45a")];
    let w = Arc::new(World::new(&wspec));
    let live = LiveCut::new(Arc::clone(&w)).expect("matter");
    let v = View::perspective(&w.grid, Vec3::new(4.0, 4.0, 1.5), 1080.0, 55.0, 16.0 / 9.0, 24.0);
    let run = live.cut(&v, None, CutOptions::default(), &CutState::default(), PLENTY);
    assert_eq!(run.provisional, 0);
    assert!(run.cut.drawn.iter().any(|&(l, _)| l == 0), "close view must refine z < 0 matter to L0");
    assert!(run.cut.drawn.iter().any(|&(l, _)| l >= 2), "far corners must stay at level >= 2");

    let tree = live.tree();
    let top = tree.top_level();
    assert!(top >= 2);
    // Find an empty z >= 0 root whose conservative `reaches_brick` is true on a child below it.
    let phantom_child = tree
        .roots()
        .into_iter()
        .filter(|&rk| tree.info(top, rk).empty)
        .flat_map(|rk| (0..2).map(move |dz| ChunkKey::new(2 * rk.x, 2 * rk.y, 2 * rk.z + dz)))
        .find(|&ck| w.reaches_brick(top - 1, ck))
        .expect("conservative Terrain AABB must reach at least one descendant of an empty z >= 0 root");
    assert!(
        tree.info(top - 1, phantom_child).empty,
        "CutTree::info must propagate ancestor emptiness to unvisited descendant ({}, {phantom_child:?})",
        top - 1
    );

    let ready = |_: NodeKey| true;

    assert_eq!(
        crate::world::handover::unbalanced(&tree, &run.cut.drawn),
        0,
        "settled cut must be 2:1 balanced over ancestor-propagating CutTree"
    );
    let mut adopted = Handover::new();
    assert!(
        adopted.adopt(&tree, &run.cut.drawn, &ready),
        "Handover::adopt must accept the settled cut over ancestor-propagating CutTree"
    );

    let mut handover = Handover::new();
    for _ in 0..=usize::from(top) + 2 {
        handover.step(&tree, &run.cut.drawn, &run.cut.needed, &ready);
    }
    assert_eq!(
        handover.drawn(),
        run.cut.drawn.as_slice(),
        "Handover over ancestor-propagating CutTree must converge to the settled cut"
    );

    // Paired single-variable failing control (`I4`): checking `empty.contains(&(level, key))` alone
    // without `(level..=top).any(...)` treats `phantom_child` as non-empty, breaking `2:1` `crowded`
    // and rejecting `Handover::adopt`!
    struct DirectOnlyTree<'a>(&'a CutTree);
    impl CutSource for DirectOnlyTree<'_> {
        fn top_level(&self) -> u8 {
            self.0.top_level()
        }
        fn roots(&self) -> Vec<ChunkKey> {
            self.0.roots()
        }
        fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
            let is_empty = self.0.empty.contains(&(level, key)) || !self.0.world.reaches_brick(level, key);
            NodeInfo { empty: is_empty, error: 0, cost: u64::from(!is_empty) }
        }
    }
    let ctrl_tree = DirectOnlyTree(&tree);
    assert!(!ctrl_tree.info(top - 1, phantom_child).empty);
    let ctrl_unbalanced = crate::world::handover::unbalanced(&ctrl_tree, &run.cut.drawn);
    let mut handover_ctrl = Handover::new();
    let ctrl_adopted = handover_ctrl.adopt(&ctrl_tree, &run.cut.drawn, &ready);
    assert!(
        ctrl_unbalanced > 0 && !ctrl_adopted,
        "control: direct-key-only CutTree must fail 2:1 crowded/adopt against phantom upper bricks (unbalanced={ctrl_unbalanced}, adopted={ctrl_adopted})"
    );
}

#[test]
fn thin_one_voxel_mast_in_l4_brick_is_never_pruned_as_empty_and_refines_close_up() {
    use crate::world::coarse::CoarseWorld;
    use cav_core::voxel::coarse::CoarseSource;

    let spec = WorldSpec {
        pitch: 1.0,
        supersample: 1,
        origin: [0.0; 3],
        materials: vec![MaterialSpec::plain("steel", 7800.0, "#8899aa")],
        pieces: vec![PieceSpec {
            label: "thin_mast".into(),
            material: 0,
            // 1-voxel-wide mast at (4.0, 32.0) spanning z=[0, 512) straddling y=32 chunk boundary:
            // touches 32 L0 chunks (> L4 exact budget 16) and sits strictly between cap=4 sample
            // midpoints (x: 2, 6; y: 30, 34).
            kind: PieceKind::Box { centre: [4.0, 32.0, 256.0], size: [1.0, 1.0, 512.0] },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: Default::default(),
        base: Default::default(),
        hills_frame: [0.0; 2],
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let world = Arc::new(World::new(&spec));
    let l4_key = ChunkKey::new(0, 0, 0);
    assert!(world.reaches_brick(4, l4_key));
    assert!(
        CoarseWorld::new(&world).sample(4, l4_key).is_none(),
        "control: coarse L4 sample misses the 1-voxel mast between sample midpoints"
    );

    // Must not be marked empty in WorldCut or LiveCut / CutTree.
    let world_cut = WorldCut::new(&world).expect("world cut");
    let wc_info = world_cut.info(4, l4_key);
    assert!(!wc_info.empty && wc_info.error > 0, "WorldCut must not mark L4 thin mast empty");

    let live = LiveCut::new(Arc::clone(&world)).expect("live cut");
    let far_view =
        View::perspective(&world.grid, Vec3::new(4.0, 32.0, 20_000.0), 1080.0, 45.0, 16.0 / 9.0, 1.0);
    let _far_run = live.cut(&far_view, None, CutOptions::default(), &CutState::default(), 64);
    let tree = live.tree();
    assert!(!tree.info(4, l4_key).empty, "CutTree must NEVER mark L4 thin mast subtree empty");
    assert!(!tree.info(0, ChunkKey::new(0, 1, 8)).empty, "L0 mast chunk must remain non-empty");

    // Approaching the mast must split L4 into exact finer children that keep the mast visible.
    let near_view =
        View::perspective(&world.grid, Vec3::new(4.0, 16.0, 256.0), 1080.0, 45.0, 16.0 / 9.0, 1.0);
    let mut state = CutState::default();
    let mut near_run;
    loop {
        near_run = live.cut(&near_view, None, CutOptions::default(), &state, 64);
        if near_run.provisional == 0 {
            break;
        }
        state = near_run.cut.state();
    }
    let mast_pos = Vec3::new(4.0, 32.0, 256.0);
    assert!(
        near_run.cut.drawn.iter().any(|&(lvl, k)| {
            let b = world.grid.brick_box(lvl, k);
            lvl < 4
                && b.lo.x <= mast_pos.x
                && mast_pos.x <= b.hi.x
                && b.lo.y <= mast_pos.y
                && mast_pos.y <= b.hi.y
                && b.lo.z <= mast_pos.z
                && mast_pos.z <= b.hi.z
        }),
        "near camera must refine past L4 and keep mast chunks/bricks drawn: {:?}",
        near_run.cut.drawn
    );
}
