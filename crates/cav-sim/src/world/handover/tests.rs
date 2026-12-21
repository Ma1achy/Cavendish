//! The handover's criteria (`LT-7`, `docs/research/lod-transitions.md` §5.5, §6), each written
//! before it was measured and each with the control arm that must fail it.
//!
//! The world is a ground slab (one brick thick, 64 × 64 bricks of 3.2 m, `E` = 5 % of a cell, so the
//! cut spans five levels) and the streaming is a model: a node asked for is ready after 1 to
//! `LATENCY` frames (a function of the node), a made node stays until nothing draws or waits for
//! it, the roots are resident from the start. Each flight first holds still for [`WARM_UP`] frames
//! (the picture refines from the roots to the cut); the log starts after it, so a node's
//! appearances are those of the flight alone.
//!
//! Criteria, written first (`H` the handover, `W` the wanted cut of [`crate::world::cut::select`]):
//!
//! * **`H1` partition, always.** Every frame of every flight: 0 holes, 0 overlaps, 0 drawn nodes
//!   that break 2:1, 0 drawn nodes that are not ready. Controls: refine by whichever children are
//!   ready (`atomic` off: holes), refine without the 2:1 look (`balance` off: unbalanced), draw
//!   without waiting (`wait` off: unready nodes drawn).
//! * **`H2` only atomic moves change the picture.** Replaying a frame's [`Move`]s on the frame
//!   before gives the frame exactly; a refine puts all of a node's non-empty children in, a coarsen
//!   takes them all out for the parent. Control: a set changed by hand (one child dropped) is caught.
//! * **`H3` converges.** A camera that stops reaches the wanted cut exactly (the drawn set equals
//!   `W`) within 40 frames, whatever the order the nodes become ready in. Control: a streaming
//!   that never makes one wanted node leaves the drawn set short of `W` and holds, without a hole.
//! * **`LT-7` once.** In a climb, a dive and a sweep, straight, **0 re-coarsenings** (a refined
//!   region made coarse again: a dive has no coarsening and a climb no refinement) and at most one
//!   appearance a node (two in the sweep, which approaches and leaves each place once); with a ±4 m
//!   wobble, **0 chatter** (a region refined and coarsened again with the camera's distance to it
//!   within 25 %). A hover of ±10 % across a switch, 400 frames: **0 moves**. Controls: today's
//!   snapped boxes (`lod_audit`) re-coarsen on a dive; the cut without its dead band
//!   (`CutOptions::hysteresis` off) chatters and moves in the hover.
//! * **Deterministic.** The same flight gives the same moves four times over in four threads.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use cav_core::Vec3;
use cav_core::voxel::Aabb;
use cav_core::voxel::world::{ChunkKey, WorldGrid};

use super::*;
use crate::world::clipmap::ancestor;
use crate::world::cut::{CutOptions, CutState, NodeInfo, Q, View, select};
use crate::world::swap_log::SwapLog;

const PITCH: f64 = 0.1;
/// The most frames a flight holds still before the log starts (it starts when the picture is the
/// cut).
const WARM_UP: u32 = 400;
/// The slowest a node is made, frames.
const LATENCY: u32 = 5;

fn grid() -> WorldGrid {
    WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch: PITCH, supersample: 1 }
}

/// A ground plate: matter only in the bricks at `key.z == 0` of every level, `E` 5 % of a cell,
/// and with `wire` a level-0 brick whose every ancestor holds 10 cells of error (a thin feature,
/// as the cut's tests use): it stays fine from any distance, so its neighbours are refined for it
/// by the 2:1 rule, which is what makes the balance gate matter.
struct Slab {
    top: u8,
    wire: Option<ChunkKey>,
}

impl CutSource for Slab {
    fn top_level(&self) -> u8 {
        self.top
    }
    fn roots(&self) -> Vec<ChunkKey> {
        vec![ChunkKey::new(0, 0, 0)]
    }
    fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
        let cell = 1u64 << level;
        let mut error = (5 * cell * Q as u64).div_ceil(100);
        if self.wire.is_some_and(|w| ancestor(0, w, level) == key) {
            error = error.max(10 * Q as u64);
        }
        NodeInfo {
            empty: key.z != 0
                || key.x < 0
                || key.y < 0
                || key.x >= (1 << (self.top - level))
                || key.y >= (1 << (self.top - level)),
            error,
            cost: 1000,
        }
    }
}

fn mix(n: NodeKey) -> u64 {
    let mut h = u64::from(n.0).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (n.1.x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (n.1.y as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ (n.1.z as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 31;
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^ (h >> 29)
}

/// The streaming of the model: what is made, and what is being made.
struct Stream {
    made: BTreeSet<NodeKey>,
    pending: BTreeMap<NodeKey, u32>,
    roots: BTreeSet<NodeKey>,
    /// Nodes that are never made (the control of `H3`).
    never: BTreeSet<NodeKey>,
}

impl Stream {
    fn new(source: &dyn CutSource) -> Self {
        let roots: BTreeSet<NodeKey> = source.roots().into_iter().map(|k| (source.top_level(), k)).collect();
        Self { made: roots.clone(), pending: BTreeMap::new(), roots, never: BTreeSet::new() }
    }

    fn ready(&self, node: NodeKey) -> bool {
        self.made.contains(&node)
    }

    /// One frame: starts what is waited for, finishes what is due, lets go what nothing draws or
    /// waits for.
    fn advance(&mut self, waiting: &[NodeKey], drawn: &[NodeKey]) {
        for &w in waiting {
            if !self.made.contains(&w) && !self.never.contains(&w) {
                self.pending.entry(w).or_insert(1 + (mix(w) % u64::from(LATENCY)) as u32);
            }
        }
        let due: Vec<NodeKey> = self
            .pending
            .iter_mut()
            .filter_map(|(n, left)| {
                *left -= 1;
                (*left == 0).then_some(*n)
            })
            .collect();
        for n in due {
            self.pending.remove(&n);
            self.made.insert(n);
        }
        let keep: BTreeSet<NodeKey> =
            drawn.iter().chain(waiting).copied().chain(self.roots.iter().copied()).collect();
        self.made.retain(|n| keep.contains(n));
        self.pending.retain(|n, _| keep.contains(n));
    }
}

/// What a flight did.
struct Run {
    log: SwapLog,
    moves: Vec<Move>,
    holes: u64,
    overlaps: u64,
    unbalanced: u64,
    unready: u64,
    replay_failures: u64,
    /// The drawn set and the wanted cut at the end.
    last_drawn: Vec<NodeKey>,
    last_wanted: Vec<NodeKey>,
    cameras: Vec<Vec3>,
    held_at_end: u32,
    /// Frames the warm-up took: the first frame of the flight.
    warm: u32,
    grid: WorldGrid,
    first_wanted: usize,
    capped: bool,
}

/// Replays `moves` on `before` and compares with `after`: false when a move's precondition fails
/// or the result differs.
fn replay(source: &dyn CutSource, before: &[NodeKey], moves: &[Move], after: &[NodeKey]) -> bool {
    let mut set: BTreeSet<NodeKey> = before.iter().copied().collect();
    for m in moves {
        let kids: Vec<NodeKey> =
            children(m.parent.0, m.parent.1).filter(|&(l, k)| !source.info(l, k).empty).collect();
        match m.kind {
            MoveKind::Refine => {
                if !set.remove(&m.parent) {
                    return false;
                }
                set.extend(kids);
            }
            MoveKind::Coarsen => {
                if kids.iter().any(|k| !set.remove(k)) {
                    return false;
                }
                set.insert(m.parent);
            }
        }
    }
    let after: BTreeSet<NodeKey> = after.iter().copied().collect();
    set == after
}

#[derive(Default)]
struct Setup {
    handover: HandoverOptions,
    cut: CutOptions,
    never: Vec<NodeKey>,
    /// Drops one non-root child from the replay (the control of `H2`).
    tamper: bool,
    /// The grid the pane is made on (the test grid when `None`).
    grid: Option<WorldGrid>,
}

/// Flies `camera` (frame → eye, metres) for `frames` frames after the warm-up at its first
/// position.
fn fly(source: &dyn CutSource, frames: u32, camera: &dyn Fn(u32) -> Vec3, setup: &Setup) -> Run {
    let grid = setup.grid.unwrap_or_else(grid);
    let mut handover = Handover::with_options(setup.handover);
    let mut stream = Stream::new(source);
    stream.never.extend(setup.never.iter().copied());
    let mut state = CutState::default();
    let mut cov = Coverage::new();
    let mut log = SwapLog::new();
    let mut run = Run {
        log: SwapLog::new(),
        moves: Vec::new(),
        holes: 0,
        overlaps: 0,
        unbalanced: 0,
        unready: 0,
        replay_failures: 0,
        last_drawn: Vec::new(),
        last_wanted: Vec::new(),
        cameras: Vec::new(),
        held_at_end: 0,
        warm: 0,
        grid,
        first_wanted: 0,
        capped: false,
    };
    // The roots are drawn from the first frame without a move (a first appearance).
    let mut before: Vec<NodeKey> = stream.roots.iter().copied().collect();
    let mut measured = 0;
    let mut frame = 0;
    let mut warm = true;
    while warm || measured < frames {
        let eye = camera(measured);
        let view = View::perspective(&grid, eye, 1080.0, crate::FOV_Y_DEGREES, 16.0 / 9.0, 1.0);
        let cut = select(source, &view, None, setup.cut, &state);
        state = cut.state();
        let step = handover.step(source, &cut.drawn, &cut.needed, &|n| stream.ready(n));
        let drawn = handover.drawn();
        // The partition, the balance, readiness and the replay hold on every frame, the warm-up
        // from the roots included.
        let (holes, overlaps) = cov.defects(source, &drawn);
        run.holes += holes;
        run.overlaps += overlaps;
        run.unbalanced += unbalanced(source, &drawn);
        run.unready += drawn.iter().filter(|&&n| !stream.ready(n)).count() as u64;
        let mut moves = step.moves.clone();
        if setup.tamper
            && let Some(m) = moves.iter_mut().find(|m| m.kind == MoveKind::Refine)
        {
            m.kind = MoveKind::Coarsen;
        }
        if !replay(source, &before, &moves, &drawn) {
            run.replay_failures += 1;
        }
        if warm {
            // Hold still until the picture is the cut (or the warm-up is spent, or the control's
            // stream never reaches it), then the log starts from this frame.
            if (drawn == cut.drawn && step.moves.is_empty() && frame > 0) || frame + 1 >= WARM_UP {
                warm = false;
                run.warm = frame + 1;
                log.observe(&drawn);
            }
        } else {
            run.moves.extend(step.moves.iter().copied());
            run.cameras.push(eye);
            log.observe(&drawn);
            measured += 1;
        }
        run.capped |= step.capped;
        run.held_at_end = step.held;
        if frame == 0 {
            run.first_wanted = cut.drawn.len();
        }
        run.last_wanted = cut.drawn.clone();
        run.last_drawn = drawn.clone();
        before = drawn;
        stream.advance(&step.waiting, &before);
        frame += 1;
    }
    run.log = log;
    run
}

/// The camera `bricks` of level 0 east, north and up of the world's corner.
fn eye(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z) * grid().chunk_side()
}

fn climb(f: u32) -> Vec3 {
    eye(32.0, 32.0, 0.5 + 29.5 * f64::from(f) / 599.0)
}
fn dive(f: u32) -> Vec3 {
    eye(32.0, 32.0, 30.0 - 29.5 * f64::from(f) / 599.0)
}
fn sweep(f: u32) -> Vec3 {
    eye(2.0 + 60.0 * f64::from(f) / 599.0, 32.0, 1.5)
}

/// A flight with a lateral wobble of ±4 m (period 150 frames), as `lod_audit::Flight` has.
fn wobbled(path: fn(u32) -> Vec3) -> impl Fn(u32) -> Vec3 {
    move |f| {
        let w = 4.0 * (std::f64::consts::TAU * f64::from(f) / 150.0).sin();
        let p = path(f);
        Vec3::new(p.x + w, p.y, p.z)
    }
}

/// A camera path: the frame of the flight to the eye, metres.
type Path = fn(u32) -> Vec3;

const FLIGHTS: [(&str, Path); 3] = [("climb", climb), ("dive", dive), ("sweep", sweep)];

/// Both sources under each flight: the plain slab and the slab with a wire at brick (20, 40).
fn sources_and_flights() -> Vec<(Slab, String, Path)> {
    let mut out = Vec::new();
    for wire in [None, Some(ChunkKey::new(20, 40, 0))] {
        for (name, path) in FLIGHTS {
            let tag = if wire.is_some() { "wire " } else { "" };
            out.push((Slab { top: 6, wire }, format!("{tag}{name}"), path));
        }
    }
    out
}

fn assert_h1(name: &str, run: &Run) {
    assert_eq!(run.holes, 0, "{name}: holes");
    assert_eq!(run.overlaps, 0, "{name}: overlaps");
    assert_eq!(run.unbalanced, 0, "{name}: 2:1 broken");
    assert_eq!(run.unready, 0, "{name}: a node drawn that is not ready");
}

#[test]
fn slow_h1_the_drawn_set_is_a_ready_balanced_partition_every_frame() {
    for (source, name, path) in sources_and_flights() {
        for (tag, run) in [
            ("straight", fly(&source, 600, &path, &Setup::default())),
            ("wobble", fly(&source, 600, &wobbled(path), &Setup::default())),
        ] {
            let label = format!("{name} {tag}");
            assert_h1(&label, &run);
            assert!(!run.moves.is_empty(), "{label}: the flight changed nothing, the criterion is vacuous");
        }
    }
}

#[test]
fn slow_h1_controls_a_non_atomic_refine_leaves_holes_an_unbalanced_one_breaks_2_1_and_an_impatient_one_draws_unready_nodes()
 {
    let mut holes = 0;
    let mut unbalanced = 0;
    let mut unready = 0;
    for (source, _, path) in sources_and_flights() {
        holes += fly(
            &source,
            600,
            &path,
            &Setup {
                handover: HandoverOptions { atomic: false, ..HandoverOptions::default() },
                ..Setup::default()
            },
        )
        .holes;
        unbalanced += fly(
            &source,
            600,
            &path,
            &Setup {
                handover: HandoverOptions { balance: false, ..HandoverOptions::default() },
                ..Setup::default()
            },
        )
        .unbalanced;
        unready += fly(
            &source,
            600,
            &path,
            &Setup {
                handover: HandoverOptions { wait: false, ..HandoverOptions::default() },
                ..Setup::default()
            },
        )
        .unready;
    }
    println!("H1 controls over the 6 flights: holes {holes}, unbalanced {unbalanced}, unready {unready}");
    assert!(holes > 0, "the non-atomic control leaves no hole");
    assert!(unbalanced > 0, "the unbalanced control breaks nothing");
    assert!(unready > 0, "the impatient control draws nothing unready");
}

#[test]
fn h2_replaying_the_moves_gives_the_frame_and_a_tampered_move_is_caught() {
    let source = Slab { top: 6, wire: None };
    for (name, path) in FLIGHTS {
        let run = fly(&source, 600, &path, &Setup::default());
        assert_eq!(run.replay_failures, 0, "{name}: a frame changed other than by its moves");
        assert!(run.moves.iter().any(|m| m.kind == MoveKind::Refine) || name == "climb");
        assert!(run.moves.iter().any(|m| m.kind == MoveKind::Coarsen) || name == "dive");
    }
    let tampered = fly(&source, 600, &dive, &Setup { tamper: true, ..Setup::default() });
    assert!(tampered.replay_failures > 0, "a swapped move kind replays without a failure");
}

#[test]
fn h3_a_camera_that_stops_reaches_the_wanted_cut_and_a_node_never_made_holds_without_a_hole() {
    let source = Slab { top: 6, wire: None };
    let still = |_: u32| eye(20.0, 40.0, 3.0);
    let run = fly(&source, 40, &still, &Setup::default());
    assert_eq!(
        run.last_drawn, run.last_wanted,
        "40 frames after the camera stops the picture is not the cut"
    );
    assert_eq!(run.held_at_end, 0);
    // Control: one wanted node never made. The picture stays short of the cut, whole.
    let node = *run.last_wanted.iter().find(|n| n.0 == 0).expect("a level-0 node is wanted");
    let held = fly(&source, 40, &still, &Setup { never: vec![node], ..Setup::default() });
    assert_ne!(held.last_drawn, held.last_wanted, "the control reached the cut without the node");
    assert!(held.held_at_end > 0);
    assert_h1("never made", &held);
}

/// Distance from `p` to the box of `node`.
fn distance(grid: &WorldGrid, node: NodeKey, p: Vec3) -> f64 {
    let b: Aabb = grid.brick_box(node.0, node.1);
    let c = |v: f64, lo: f64, hi: f64| (lo - v).max(v - hi).max(0.0);
    Vec3::new(c(p.x, b.lo.x, b.hi.x), c(p.y, b.lo.y, b.hi.y), c(p.z, b.lo.z, b.hi.z)).length()
}

/// Chatter: a region (the coarser node of a swap) refined and then made coarse again (or the
/// reverse) with the camera's distance to it within 25 % between the two.
fn chatter(run: &Run) -> u64 {
    let grid = run.grid;
    let mut last: HashMap<NodeKey, (bool, f64)> = HashMap::new();
    let mut n = 0;
    for m in &run.moves {
        let d = distance(&grid, m.parent, run.cameras[(m.frame - u64::from(run.warm)) as usize]);
        let coarsening = m.kind == MoveKind::Coarsen;
        if let Some((was, before)) = last.insert(m.parent, (coarsening, d))
            && was != coarsening
        {
            let (refined, coarsened) = if coarsening { (before, d) } else { (d, before) };
            if coarsened < 1.25 * refined {
                n += 1;
            }
        }
    }
    n
}

#[test]
fn slow_lt7_once_per_approach_no_re_coarsening_and_no_chatter() {
    let source = Slab { top: 6, wire: None };
    for (name, path) in FLIGHTS {
        let run = fly(&source, 600, &path, &Setup::default());
        let tally = run.log.tally();
        let most = run.log.tally().most_appearances;
        println!("LT-7 {name}: {tally:?}, moves {}", run.moves.len());
        let limit = if name == "sweep" { 2 } else { 1 };
        assert!(most <= limit, "{name}: a node appeared {most} times");
        match name {
            "dive" => assert_eq!(tally.coarsenings, 0, "dive: a re-coarsening"),
            "climb" => {
                assert!(run.moves.iter().all(|m| m.kind == MoveKind::Coarsen), "climb: a refinement");
                assert_eq!(tally.reentries, 0);
            }
            _ => {}
        }
        let wobble = fly(&source, 600, &wobbled(path), &Setup::default());
        assert_eq!(chatter(&wobble), 0, "{name}: chatter with a wobble");
    }
}

#[test]
fn lt7_hover_across_a_switch_makes_no_move_and_the_cut_without_a_dead_band_does() {
    let source = Slab { top: 6, wire: None };
    // Height of a level-2 node's switch for this source and pane: the eye 48 m above the plate
    // (E 0.2 cells = 0.02 m of a level-2 brick, kappa s = 1.41 x 1713).
    let hover = |f: u32| {
        let sway = 1.0 - 0.1 * (std::f64::consts::TAU * f64::from(f) / 40.0).cos();
        Vec3::new(32.0 * 3.2, 32.0 * 3.2, 48.0 * sway)
    };
    let moves_after_settling = |setup: &Setup| {
        let run = fly(&source, 400, &hover, setup);
        run.moves.len()
    };
    let held = moves_after_settling(&Setup::default());
    let raw = Setup { cut: CutOptions { hysteresis: false, ..CutOptions::default() }, ..Setup::default() };
    let loose = moves_after_settling(&raw);
    println!("hover moves: handover {held}, no dead band {loose}");
    assert_eq!(held, 0, "the hover moves the picture");
    assert!(loose > 0, "the control (no dead band) does not move in the hover");
}

#[test]
fn lt7_todays_snapped_boxes_re_coarsen_on_a_straight_dive_and_the_handover_does_not() {
    use crate::world::lod_audit::{Flight, fly_cut};
    let grid = grid();
    let extent = Aabb::new(Vec3::new(-100.0, -100.0, -6.0), Vec3::new(100.0, 100.0, 24.0));
    let today = fly_cut(Flight::Dive, &grid, &extent, 4.0, None, None);
    println!("today's boxes, a dive with a 4 m wobble: {today:?}");
    assert!(
        today.tally.coarsenings > 0 || today.chatter > 0 || today.tally.reentries > 0,
        "today's build is quiet on this dive; the control is vacuous: {today:?}"
    );
    let source = Slab { top: 6, wire: None };
    let run = fly(&source, 600, &wobbled(dive), &Setup::default());
    assert_eq!(chatter(&run), 0);
}

#[test]
fn the_same_flight_gives_the_same_moves_in_four_threads() {
    let source = Slab { top: 6, wire: None };
    let reference: Vec<Move> = fly(&source, 300, &wobbled(sweep), &Setup::default()).moves;
    assert!(!reference.is_empty());
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| fly(&Slab { top: 6, wire: None }, 300, &wobbled(sweep), &Setup::default()).moves)
            })
            .collect();
        for h in hs {
            assert_eq!(h.join().unwrap(), reference);
        }
    });
}

/// The real `town` scene's bricks (E from the coarse matter), flown with the streaming model: the
/// partition, balance, readiness and `LT-7` hold on the world the owner flies, not only on the slab.
/// The town's levels change only far out (every brick of its 200 m square holds thin matter, so the
/// cut is level 0 to 100 m and more), so the flights are the audit's, scaled: the climb and the dive
/// between 2 m and 1.5 km at the middle, the sweep along the diagonal at 150 m.
#[test]
fn slow_the_town_flights_hold_h1_and_lt7() {
    use crate::dev;
    use crate::world::World;
    use crate::world::cut::WorldCut;
    let world = World::new(dev::town().world.as_ref().expect("a world"));
    let source = WorldCut::new(&world).expect("the town holds matter");
    let setup = Setup { grid: Some(world.grid), ..Setup::default() };
    let up = |f: u32| 2.0 + 1498.0 * f64::from(f) / 599.0;
    type Wobbled = Box<dyn Fn(u32, f64) -> Vec3>;
    let flights: [(&str, Wobbled); 3] = [
        ("climb", Box::new(move |f, w| Vec3::new(w, 0.0, up(f)))),
        ("dive", Box::new(move |f, w| Vec3::new(w, 0.0, up(599 - f)))),
        ("sweep", Box::new(|f, w| Vec3::new(-400.0 + 800.0 * f64::from(f) / 599.0, w, 150.0))),
    ];
    for (name, path) in &flights {
        let straight = fly(&source, 600, &|f| path(f, 0.0), &setup);
        let wobble = fly(
            &source,
            600,
            &|f| path(f, 4.0 * (std::f64::consts::TAU * f64::from(f) / 150.0).sin()),
            &setup,
        );
        let tally = straight.log.tally();
        println!(
            "LT-7 town {name}: {tally:?}, moves {} (wobble: {} moves, chatter {})",
            straight.moves.len(),
            wobble.moves.len(),
            chatter(&wobble)
        );
        assert_h1(&format!("town {name}"), &straight);
        assert_h1(&format!("town {name} wobble"), &wobble);
        assert!(!straight.moves.is_empty(), "town {name}: nothing moved, the criterion is vacuous");
        let limit = if *name == "sweep" { 2 } else { 1 };
        assert!(
            tally.most_appearances <= limit,
            "town {name}: a node appeared {} times",
            tally.most_appearances
        );
        match *name {
            "dive" => assert_eq!(tally.coarsenings, 0, "town dive re-coarsens"),
            "climb" => {
                assert!(straight.moves.iter().all(|m| m.kind == MoveKind::Coarsen), "town climb refines")
            }
            _ => {}
        }
        assert_eq!(chatter(&wobble), 0, "town {name}: chatter with a wobble");
    }
}

/// A `wanted` that is not a partition (a node and its descendant) must not hang the step: the
/// passes are capped, the step says so, and the picture stays a partition. Control: the same
/// `wanted` cleaned to a partition settles without the cap; a valid flight never hits the cap.
#[test]
fn a_wanted_that_is_not_a_partition_is_capped_and_a_valid_one_is_not() {
    let source = Slab { top: 6, wire: None };
    let root = (6, ChunkKey::new(0, 0, 0));
    let bad = [root, (5, ChunkKey::new(0, 0, 0))];
    let mut h = Handover::new();
    let step = h.step(&source, &bad, &bad, &|_| true);
    assert!(step.capped, "a non-partition wanted ended without the cap");
    assert_eq!(Coverage::new().defects(&source, &h.drawn()), (0, 0));
    let good: Vec<NodeKey> =
        children(6, ChunkKey::new(0, 0, 0)).filter(|&(l, k)| !source.info(l, k).empty).collect();
    let mut h = Handover::new();
    assert!(!h.step(&source, &good, &good, &|_| true).capped);
    for (name, path) in FLIGHTS {
        let run = fly(&source, 200, &path, &Setup::default());
        assert!(!run.capped, "{name}: a valid flight hit the cap");
    }
}

#[test]
fn drawn_into_and_drawn_iter_match_drawn() {
    let source = Slab { top: 6, wire: None };
    let mut h = Handover::new();
    let mut buf = Vec::with_capacity(64);
    for frame in 0..40u32 {
        let view = View::perspective(
            &WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 },
            Vec3::new(0.0, 0.0, 2.0 + f64::from(frame) * 3.0),
            1080.0,
            60.0,
            16.0 / 9.0,
            1.0,
        );
        let cut = select(&source, &view, None, CutOptions::default(), &CutState::default());
        h.step(&source, &cut.drawn, &cut.needed, &|_| true);
        h.drawn_into(&mut buf);
        let expected = h.drawn();
        let collected: Vec<NodeKey> = h.drawn_iter().collect();
        assert_eq!(buf, expected, "frame {frame}: drawn_into mismatch");
        assert_eq!(collected, expected, "frame {frame}: drawn_iter mismatch");
    }
}
