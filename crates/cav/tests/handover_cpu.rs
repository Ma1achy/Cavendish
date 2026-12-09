//! CPU integration tests of the engine-to-renderer handover contract (`TASK-S25-64`,
//! `docs/research/lod-transitions.md` §5.5, §6 `LT-7`):
//!
//! * [`Streaming`] (`use_cut = true`) and a simulated GPU consumer communicating strictly through
//!   [`cav_sim::world::lod_view::CutHandover`] and [`cav_sim::world::lod_view::GpuReady`] hold a
//!   ready, 2:1-balanced partition (`holes == 0`, `overlaps == 0`, `unbalanced == 0`, `unready == 0`)
//!   on every frame of a multi-level climb, dive and sweep even when streaming builds at 6 nodes a
//!   frame and the GPU uploads at most 4 meshes a frame.
//! * Every node drawn by the GPU handover stays resident in [`Streaming::frame`] until the GPU
//!   itself transitions away from it, and [`SwapLog`] fed the GPU handover's drawn list satisfies
//!   `LT-7` (`<= 1` appearance per approach, `0` re-coarsenings, `0` chatter under ±4 m wobble,
//!   `0` swaps in a ±10 % hover).
//! * Controls (each must fail its criterion):
//!   1. `HandoverOptions { atomic: false, .. }` opens partition holes (`holes > 0`).
//!   2. `HandoverOptions { wait: false, .. }` draws unready nodes (`unready > 0`).
//!   3. `CutOptions { hysteresis: false, .. }` chatters in the ±10 % hover (`swaps > 0`,
//!      `coarsenings > 0`, `reentries > 0`).
//!   4. The bare clipmap (`use_cut = false`, stand-ins deleted) drops previously drawn regions
//!      before their replacements are resident (`vanished > 0`).

use std::collections::{BTreeSet, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use cav_core::Vec3;
use cav_engine::world::{CutMemory, Streaming};
use cav_engine::{Command, Engine};
use cav_sim::world::clipmap::{MAX_LEVELS, WorldFrame, ancestor, lod_centre};
use cav_sim::world::cut::{CutOptions, NodeKey};
use cav_sim::world::handover::{Coverage, Handover, HandoverOptions, unbalanced};
use cav_sim::world::swap_log::SwapLog;
use cav_sim::world::{PieceKind, PieceSpec};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

/// A 64 m × 64 m rolling terrain + thin central tower at 0.25 m pitch (`chunk_side = 8 m`, 5
/// octree levels): fast enough for the `quick` tier (< 1 s) while spanning multi-level `L0..L4`
/// transitions between `z = 4 m` and `z = 900 m`.
fn multi_level_world() -> SceneSpec {
    let mut spec = cav_sim::dev::world_box();
    spec.array.towers.clear();
    let world = spec.world.as_mut().expect("a world");
    world.pitch = 0.25;
    world.supersample = 1;
    world.lod.error_px = 16.0;
    world.pieces = vec![
        PieceSpec {
            label: "ground".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-32.0, -32.0],
                hi: [32.0, 32.0],
                bottom: -4.0,
                level: 0.0,
                relief: 1.5,
                wavelength: 24.0,
                seed: 7,
            },
        },
        PieceSpec {
            label: "wall".into(),
            material: 0,
            kind: PieceKind::Box { centre: [0.0, 0.0, 2.5], size: [0.6, 12.0, 5.0] },
        },
    ];
    spec
}

fn view_from(template: &ViewSpec, eye: Vec3) -> ViewSpec {
    let mut v = template.clone();
    v.yaw = 45.0;
    v.pitch = 25.0;
    v.distance = 1.0;
    let back = Vec3::from_array(v.basis().0);
    v.target = (eye - back * v.distance).to_array();
    debug_assert!((lod_centre(&v) - eye).length() < 1e-9);
    v
}

fn is_cpu_resident(frame: &WorldFrame, node: NodeKey) -> bool {
    if frame.empty.contains(&node) {
        return true;
    }
    if node.0 == 0 { frame.chunks.contains_key(&node.1) } else { frame.bricks.contains_key(&node) }
}

/// Simulated GPU consumer mirroring `WorldGpu::prepare_handover`: uploads at most `uploads_a_frame`
/// resident nodes per frame (all when `complete` is `true`), steps its own `Handover`, evicts
/// unreferenced uploads, and reports `(ready, drawn)` back via `CutHandover::gpu_ready`.
struct SimGpu {
    id: u64,
    uploaded: BTreeSet<NodeKey>,
    handover: Handover,
    log: SwapLog,
}

impl SimGpu {
    fn new(options: HandoverOptions) -> Self {
        Self {
            id: 1,
            uploaded: BTreeSet::new(),
            handover: Handover::with_options(options),
            log: SwapLog::new(),
        }
    }

    fn is_ready(&self, frame: &WorldFrame, node: NodeKey) -> bool {
        frame.empty.contains(&node) || self.uploaded.contains(&node)
    }

    fn draw_frame(
        &mut self,
        frame: &WorldFrame,
        handover_in: &cav_sim::world::lod_view::CutHandover,
        uploads_a_frame: usize,
        complete: bool,
    ) -> Vec<NodeKey> {
        // Keep uploads that are either resident in `frame` or still in `self.handover.drawn()`.
        let held: HashSet<NodeKey> = self.handover.drawn().into_iter().collect();
        self.uploaded.retain(|&n| held.contains(&n) || is_cpu_resident(frame, n));

        // Upload resident nodes up to the per-frame meshing/upload budget.
        let mut candidates: Vec<NodeKey> = frame
            .chunks
            .keys()
            .map(|&k| (0, k))
            .chain(frame.bricks.keys().copied())
            .filter(|n| !self.uploaded.contains(n))
            .collect();
        candidates.sort();
        let budget = if complete { usize::MAX } else { uploads_a_frame };
        for node in candidates.into_iter().take(budget) {
            self.uploaded.insert(node);
        }

        let mut handover = std::mem::take(&mut self.handover);
        if handover.is_empty() {
            let _ = handover.adopt(&handover_in.tree, &handover_in.initial, &|n| self.is_ready(frame, n));
        }
        let _ = handover
            .step(&handover_in.tree, &handover_in.wanted, &handover_in.needed, &|n| self.is_ready(frame, n));
        let drawn = handover.drawn();
        self.handover = handover;
        let drawn_set: HashSet<NodeKey> = drawn.iter().copied().collect();
        self.uploaded.retain(|&n| drawn_set.contains(&n) || is_cpu_resident(frame, n));

        let mut ready = self.uploaded.clone();
        ready.extend(frame.empty.iter().copied());
        handover_in.gpu_ready.report(self.id, ready, drawn.clone());
        self.log.observe(&drawn);
        drawn
    }
}

#[derive(Debug, Default)]
struct CpuRun {
    log: SwapLog,
    holes: u64,
    overlaps: u64,
    unbalanced: u64,
    unready: u64,
    evicted_while_drawn: u64,
}

fn run_handover_flight(
    spec: &SceneSpec,
    frames: u32,
    eye_at: impl Fn(u32) -> Vec3,
    cut_options: CutOptions,
    handover_options: HandoverOptions,
    builds_a_frame: usize,
    uploads_a_frame: usize,
) -> CpuRun {
    let template = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let contents = [PaneContent::Scene];
    let mut streaming = Streaming::default();
    streaming.use_cut = true;
    *streaming.cut_options_mut() = cut_options;
    *streaming.handover_options_mut() = handover_options;

    let first = view_from(&template, eye_at(0));
    static MEMO: OnceLock<Mutex<CutMemory>> = OnceLock::new();
    let memo_lock = MEMO.get_or_init(Default::default);
    streaming.refresh(spec, std::slice::from_ref(&first), &contents);
    {
        let known = memo_lock.lock().unwrap().clone();
        if !known.is_empty() {
            streaming.recall_cut(&known);
            streaming.refresh(spec, std::slice::from_ref(&first), &contents);
        }
    }
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
        if streaming.take_cut_dirty() {
            streaming.refresh(spec, std::slice::from_ref(&first), &contents);
        }
    }
    if let Some(mem) = streaming.cut_memory() {
        memo_lock.lock().unwrap().merge(&mem);
    }

    let mut gpu = SimGpu::new(handover_options);
    let mut out = CpuRun::default();

    for f in 0..frames {
        let view = if f == 0 { first.clone() } else { view_from(&template, eye_at(f)) };
        if f > 0 {
            streaming.refresh(spec, std::slice::from_ref(&view), &contents);
            streaming.step(builds_a_frame, f64::INFINITY);
            if streaming.take_cut_dirty() {
                streaming.refresh(spec, std::slice::from_ref(&view), &contents);
            }
        }
        let wf = streaming.frame().expect("a world frame");
        // Before the GPU steps this frame, every node the GPU drew on the previous frame (when
        // ready) must still be resident in `Streaming` (`Handover::drawn` stays resident).
        if f > 0 && handover_options.wait {
            for node in gpu.handover.drawn() {
                if !is_cpu_resident(wf, node) {
                    out.evicted_while_drawn += 1;
                }
            }
        }
        let ch = streaming.cut_handover(0).expect("cut handover");
        let drawn = gpu.draw_frame(wf, &ch, uploads_a_frame, f == 0);
        let (dh, do_) = Coverage::new().defects(&ch.tree, &drawn);
        out.holes += dh;
        out.overlaps += do_;
        out.unbalanced += unbalanced(&ch.tree, &drawn);
        out.unready += drawn.iter().filter(|&&n| !gpu.is_ready(wf, n)).count() as u64;
    }
    if let Some(mem) = streaming.cut_memory() {
        memo_lock.lock().unwrap().merge(&mem);
    }
    out.log = gpu.log;
    out
}

#[test]
fn the_engine_and_gpu_handover_hold_a_ready_balanced_partition_and_lt7_with_controls() {
    let spec = multi_level_world();
    let climb = |f: u32, w: f64| Vec3::new(w, 0.0, 4.0 + 896.0 * f64::from(f) / 199.0);
    let dive = |f: u32, w: f64| Vec3::new(w, 0.0, 900.0 - 896.0 * f64::from(f) / 199.0);
    let sweep = |f: u32, w: f64| Vec3::new(-320.0 + 640.0 * f64::from(f) / 199.0, w, 18.0);

    for (name, path, limit) in
        [("climb", &climb as &dyn Fn(u32, f64) -> Vec3, 1u32), ("dive", &dive, 1), ("sweep", &sweep, 2)]
    {
        for wobble in [0.0, 4.0] {
            let run = run_handover_flight(
                &spec,
                200,
                |f| {
                    let w = wobble * (std::f64::consts::TAU * f64::from(f) / 50.0).sin();
                    path(f, w)
                },
                CutOptions::default(),
                HandoverOptions::default(),
                6,
                4,
            );
            let t = run.log.tally();
            assert_eq!(run.holes, 0, "{name} (wobble {wobble}): partition holes");
            assert_eq!(run.overlaps, 0, "{name} (wobble {wobble}): partition overlaps");
            assert_eq!(run.unbalanced, 0, "{name} (wobble {wobble}): 2:1 balance broken");
            assert_eq!(run.unready, 0, "{name} (wobble {wobble}): unready node drawn");
            assert_eq!(
                run.evicted_while_drawn, 0,
                "{name} (wobble {wobble}): Streaming evicted a node still drawn on the GPU"
            );
            assert!(t.swaps > 0, "{name} (wobble {wobble}): 0 swaps (vacuous trajectory)");
            assert!(
                t.most_appearances <= limit,
                "{name} (wobble {wobble}): node appeared {} times (limit {limit})",
                t.most_appearances
            );
            if name == "dive" {
                assert_eq!(t.coarsenings, 0, "dive coarsened: {t:?}");
                assert_eq!(t.reentries, 0, "dive re-entered: {t:?}");
            } else if name == "climb" && wobble == 0.0 {
                assert_eq!(t.reentries, 0, "climb re-entered: {t:?}");
            }
        }
    }

    // Control 1: non-atomic refine (`atomic: false`) under 6 builds / 4 GPU uploads per frame
    // opens partition holes on the dive.
    let non_atomic = run_handover_flight(
        &spec,
        200,
        |f| dive(f, 0.0),
        CutOptions::default(),
        HandoverOptions { atomic: false, ..HandoverOptions::default() },
        6,
        4,
    );
    assert!(non_atomic.holes > 0, "control (atomic: false) opened 0 holes: {non_atomic:?}");

    // Control 2: impatient handover (`wait: false`) draws unready nodes on the dive.
    let impatient = run_handover_flight(
        &spec,
        200,
        |f| dive(f, 0.0),
        CutOptions::default(),
        HandoverOptions { wait: false, ..HandoverOptions::default() },
        6,
        4,
    );
    assert!(impatient.unready > 0, "control (wait: false) drew 0 unready nodes: {impatient:?}");

    // Control 3: ±10 % hover across a discovered switch altitude makes 0 swaps with the dead band
    // on, and chatters when `CutOptions::hysteresis` is off.
    let probe = run_handover_flight(
        &spec,
        200,
        |f| dive(f, 0.0),
        CutOptions::default(),
        HandoverOptions::default(),
        usize::MAX,
        usize::MAX,
    );
    let switch_z =
        probe.log.swaps().get(probe.log.swaps().len() / 2).map_or(160.0, |s| dive(s.frame as u32, 0.0).z);
    let hover = |f: u32| {
        let sway = 1.0 - 0.1 * (std::f64::consts::TAU * f64::from(f) / 30.0).cos();
        Vec3::new(0.0, 0.0, switch_z * sway)
    };
    let held_hover = run_handover_flight(
        &spec,
        120,
        hover,
        CutOptions::default(),
        HandoverOptions::default(),
        usize::MAX,
        usize::MAX,
    );
    let raw_hover = run_handover_flight(
        &spec,
        120,
        hover,
        CutOptions { hysteresis: false, ..CutOptions::default() },
        HandoverOptions::default(),
        usize::MAX,
        usize::MAX,
    );
    assert_eq!(held_hover.log.tally().swaps, 0, "hover with hysteresis swapped: {held_hover:?}");
    assert!(
        raw_hover.log.tally().swaps > 0
            && raw_hover.log.tally().coarsenings > 0
            && raw_hover.log.tally().reentries > 0,
        "control (hysteresis: false) did not chatter in hover at z={switch_z:.1}: {:?}",
        raw_hover.log.tally()
    );

    // Control 4: bare clipmap (`use_cut = false`, stand-ins deleted) drops previously resident
    // coarse bricks during a dive at 2 builds/frame before finer children cover them.
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let contents = [PaneContent::Scene];
    let mut clipmap = Streaming::default();
    let first = view_from(&template, dive(0, 0.0));
    clipmap.refresh(&spec, std::slice::from_ref(&first), &contents);
    while clipmap.pending() > 0 {
        clipmap.step(usize::MAX, f64::INFINITY);
    }
    let initial_items: Vec<NodeKey> = {
        let wf = clipmap.frame().unwrap();
        wf.chunks.keys().map(|&k| (0, k)).chain(wf.bricks.keys().copied()).collect()
    };
    assert!(!initial_items.is_empty());
    let mut uncovered_frames = 0usize;
    let mut prev_items = initial_items;
    for f in 1..200u32 {
        let view = view_from(&template, dive(f, 0.0));
        clipmap.refresh(&spec, std::slice::from_ref(&view), &contents);
        clipmap.step(2, f64::INFINITY);
        let wf = clipmap.frame().unwrap();
        let now: HashSet<NodeKey> =
            wf.chunks.keys().map(|&k| (0, k)).chain(wf.bricks.keys().copied()).collect();
        let mut under: HashSet<NodeKey> = HashSet::new();
        for &(l, k) in &now {
            for to in l..MAX_LEVELS {
                under.insert((to, ancestor(l, k, to)));
            }
        }
        let lost = prev_items.iter().any(|&(l, k)| {
            !under.contains(&(l, k)) && !(l..MAX_LEVELS).any(|to| now.contains(&(to, ancestor(l, k, to))))
        });
        uncovered_frames += usize::from(lost);
        prev_items = now.into_iter().collect();
    }
    assert!(
        uncovered_frames > 0,
        "bare clipmap control without stand-ins never dropped an uncovered region on the dive"
    );
}

#[test]
fn engine_frame_carries_cut_handover_when_cut_is_enabled_and_none_when_disabled() {
    let mut engine = Engine::new();
    engine.apply(Command::load(multi_level_world())).unwrap();
    if std::env::var_os("CAV_CUT").is_none_or(|v| v != "0") {
        assert!(
            engine.frame(0).unwrap().lod.and_then(|l| l.handover.as_ref()).is_some(),
            "Engine::new() must enable the cut + handover path by default"
        );
    }
    engine.set_cut(false);
    assert!(
        engine.frame(0).unwrap().lod.and_then(|l| l.handover.as_ref()).is_none(),
        "control: clipmap mode must not emit a CutHandover"
    );

    engine.set_cut(true);
    assert!(
        engine.settle_world(Duration::from_secs(10)),
        "cut world must settle: pending={}, cut_list={:?}, handover_drawn={:?}",
        engine.streaming().pending(),
        engine.streaming().cut_list(0).map(<[_]>::len),
        engine.streaming().handover_drawn(0).map(|v| v.len()),
    );
    let frame = engine.frame(0).expect("pane 0 frame");
    let handover =
        frame.lod.and_then(|l| l.handover.clone()).expect("cut mode must emit a CutHandover on LodFrame");
    assert!(!handover.initial.is_empty());
    assert_eq!(handover.initial, handover.wanted, "settled engine handover reaches wanted cut");
    assert_eq!(Coverage::new().defects(&handover.tree, &handover.initial), (0, 0));
    assert_eq!(unbalanced(&handover.tree, &handover.initial), 0);
}

#[test]
fn handover_adopt_accepts_a_ready_balanced_partition_and_refuses_defects() {
    use cav_core::voxel::world::ChunkKey;
    use cav_sim::world::cut::{CutSource, NodeInfo};

    struct OneRoot;
    impl CutSource for OneRoot {
        fn top_level(&self) -> u8 {
            2
        }
        fn roots(&self) -> Vec<ChunkKey> {
            vec![ChunkKey::new(0, 0, 0)]
        }
        fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
            let span = 1i64 << (2 - level);
            let inside = key.x >= 0 && key.x < span && key.y >= 0 && key.y < span && key.z == 0;
            NodeInfo { empty: !inside, error: 0, cost: u64::from(inside) }
        }
    }

    let mut kids: Vec<NodeKey> = [
        (1, ChunkKey::new(0, 0, 0)),
        (1, ChunkKey::new(0, 1, 0)),
        (1, ChunkKey::new(1, 0, 0)),
        (1, ChunkKey::new(1, 1, 0)),
    ]
    .to_vec();
    kids.sort();

    // Control 1: unready node refused.
    let mut h = Handover::new();
    assert!(!h.adopt(&OneRoot, &kids, &|n| n != kids[2]), "control: unready node must be refused");
    assert!(h.is_empty());

    // Control 2: partition with a missing octant (hole) refused.
    assert!(!h.adopt(&OneRoot, &kids[..3], &|_| true), "control: partition hole must be refused");
    assert!(h.is_empty());

    // Control 3: partition with ancestor overlap refused.
    let mut overlap = kids.clone();
    overlap.push((2, ChunkKey::new(0, 0, 0)));
    assert!(!h.adopt(&OneRoot, &overlap, &|_| true), "control: overlapping partition must be refused");

    // Passing case: complete, ready, balanced partition is adopted once.
    assert!(h.adopt(&OneRoot, &kids, &|_| true));
    assert_eq!(h.drawn(), kids);
    assert!(!h.adopt(&OneRoot, &[(2, ChunkKey::new(0, 0, 0))], &|_| true), "control: non-empty handover");
}

#[test]
fn first_owner_claims_gpu_ready_reporting_and_tracks_drawn_nodes() {
    use cav_core::voxel::world::ChunkKey;
    use cav_sim::world::lod_view::GpuReady;

    let ready = GpuReady::new();
    let other_stream = GpuReady::new();
    assert_ne!(ready.stream_id(), 0);
    assert_ne!(ready.stream_id(), other_stream.stream_id(), "each GpuReady gets a distinct stream_id");
    let weak = other_stream.downgrade();
    assert!(weak.is_alive());
    drop(other_stream);
    assert!(!weak.is_alive(), "WeakGpuReady expires as soon as its pane slot drops");

    let n0 = (0, ChunkKey::new(1, 2, 0));
    let n1 = (1, ChunkKey::new(0, 1, 0));
    assert!(!ready.is_attached());
    assert!(ready.is_ready(n0), "unattached GpuReady permits CPU-only stepping");
    assert!(ready.drawn().is_empty());

    let mut set1 = BTreeSet::new();
    set1.insert(n0);
    ready.report(101, set1, vec![n0]);
    assert!(ready.is_attached());
    assert!(ready.is_ready(n0));
    assert!(!ready.is_ready(n1), "control: unreported node is not GPU-ready once attached");
    assert_eq!(ready.drawn(), vec![n0]);
    assert!(ready.resident_bytes() > 0);

    // Control: a secondary diagnostic renderer (`id = 202 != 101`) must not clobber owner `101`.
    let mut set2 = BTreeSet::new();
    set2.insert(n1);
    ready.report(202, set2, vec![n1]);
    assert!(ready.is_ready(n0) && !ready.is_ready(n1));
    assert_eq!(ready.drawn(), vec![n0]);
}

#[test]
fn two_panes_at_different_altitudes_keep_independent_handovers_without_eviction_or_false_swaps() {
    // Criteria (`[B1]`, written before measuring): when two scene camera panes sit stationary at
    // very different altitudes (Pane 0 at 4 m refined to L0 chunks, Pane 1 at 600 m drawing coarse
    // bricks) and share one world/streaming and one multi-stream GPU handover table:
    //   1. Pane 0 and Pane 1 receive distinct `GpuReady::stream_id()` values and distinct settled
    //      partitions (`drawn_0 != drawn_1`, Pane 0 contains L0 chunks while Pane 1 is all coarse).
    //   2. Across 8 alternating stationary frames (`Pane 0 -> Pane 1 -> Pane 0 -> ...`), per-stream
    //      handovers and union residency protection keep `0` partition defects, `0` unready nodes,
    //      `0` slot evictions of either pane's drawn set, `waiting.is_empty()` (`incomplete == false`),
    //      and `0` swaps in each pane's `SwapLog`.
    //   3. Control: sharing a SINGLE `Handover` and `SwapLog` across both panes' `CutHandover`s
    //      ping-pongs refine/coarsen moves on every alternating draw (`shared_moves > 0`,
    //      `shared_log.swaps() > 0`) and evicts Pane 0's L0 slots during Pane 1's coarse turn.
    let spec = multi_level_world();
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let low = view_from(&template, Vec3::new(2.0, 2.0, 4.0));
    let high = view_from(&template, Vec3::new(2.0, 2.0, 600.0));
    let views = [low, high];
    let contents = [PaneContent::Scene, PaneContent::Scene];

    let mut streaming = Streaming::default();
    streaming.use_cut = true;
    streaming.refresh(&spec, &views, &contents);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
        if streaming.take_cut_dirty() {
            streaming.refresh(&spec, &views, &contents);
        }
    }

    let h0 = streaming.cut_handover(0).expect("pane 0 handover");
    let h1 = streaming.cut_handover(1).expect("pane 1 handover");
    assert_ne!(h0.gpu_ready.stream_id(), h1.gpu_ready.stream_id());

    let wf = streaming.frame().expect("world frame");
    let is_res = |f: &WorldFrame, n: NodeKey| {
        f.empty.contains(&n) || if n.0 == 0 { f.chunks.contains_key(&n.1) } else { f.bricks.contains_key(&n) }
    };

    // Simulated shared `WorldGpu` keyed by `stream_id`, with union eviction across active streams.
    let mut gpu_uploaded: BTreeSet<NodeKey> =
        wf.chunks.keys().map(|&k| (0, k)).chain(wf.bricks.keys().copied()).collect();
    let mut per_stream: std::collections::BTreeMap<u64, (Handover, SwapLog)> =
        std::collections::BTreeMap::new();
    let mut evictions = 0usize;

    for frame_idx in 0..8 {
        let wf = streaming.frame().expect("world frame");
        for pane in [0usize, 1] {
            let cin = streaming.cut_handover(pane).expect("cut handover");
            let sid = cin.gpu_ready.stream_id();
            for &k in wf.chunks.keys() {
                gpu_uploaded.insert((0, k));
            }
            for &item in wf.bricks.keys() {
                gpu_uploaded.insert(item);
            }
            let (mut ho, mut log) =
                per_stream.remove(&sid).unwrap_or_else(|| (Handover::new(), SwapLog::new()));
            if ho.is_empty() {
                assert!(ho.adopt(&cin.tree, &cin.initial, &|n| {
                    wf.empty.contains(&n) || gpu_uploaded.contains(&n)
                }));
            }
            let step = ho.step(&cin.tree, &cin.wanted, &cin.needed, &|n| {
                wf.empty.contains(&n) || gpu_uploaded.contains(&n)
            });
            assert!(step.waiting.is_empty(), "settled pane {pane} must not remain incomplete");
            let drawn = ho.drawn();
            assert_eq!(Coverage::new().defects(&cin.tree, &drawn), (0, 0));
            assert_eq!(unbalanced(&cin.tree, &drawn), 0);
            assert!(
                drawn.iter().all(|&n| is_res(wf, n) && (wf.empty.contains(&n) || gpu_uploaded.contains(&n)))
            );
            log.observe(&drawn);
            per_stream.insert(sid, (ho, log));

            // Union post-eviction across ALL active streams: nothing drawn by any pane is evicted.
            let before = gpu_uploaded.len();
            gpu_uploaded
                .retain(|&n| is_res(wf, n) || per_stream.values().any(|(other_ho, _)| other_ho.contains(n)));
            evictions += before - gpu_uploaded.len();
            cin.gpu_ready.report(1, gpu_uploaded.clone(), drawn);
        }
        if frame_idx == 0 {
            let d0 = per_stream[&h0.gpu_ready.stream_id()].0.drawn();
            let d1 = per_stream[&h1.gpu_ready.stream_id()].0.drawn();
            assert_ne!(d0, d1);
            assert!(d0.iter().any(|n| n.0 == 0), "low pane 0 must draw L0 chunks");
            assert!(d1.iter().all(|n| n.0 > 0), "high pane 1 at 600 m must draw coarse bricks");
        }
    }

    assert_eq!(evictions, 0, "active panes must never evict each other's GPU slots");
    for (&sid, (_, log)) in &per_stream {
        assert!(log.swaps().is_empty(), "stationary pane stream {sid} logged false swaps");
    }

    // Failing control A (multi-level separation, settled `wf` where intermediate L1/L2 bricks were
    // evicted): a single shared `Handover` stuck on Pane 0's L0 partition cannot step across the
    // missing intermediate levels to Pane 1's coarse cut, leaving `!step.waiting.is_empty()`
    // (perpetual `incomplete = true`) on every Pane 1 prepare and never reaching Pane 1's cut.
    let mut stuck_ho = Handover::new();
    let mut stuck_incomplete = 0usize;
    let wf = streaming.frame().expect("world frame");
    for _ in 0..4 {
        for pane in [0usize, 1] {
            let cin = streaming.cut_handover(pane).expect("cut handover");
            if stuck_ho.is_empty() {
                let _ = stuck_ho.adopt(&cin.tree, &cin.initial, &|n| is_res(wf, n));
            }
            let step = stuck_ho.step(&cin.tree, &cin.wanted, &cin.needed, &|n| is_res(wf, n));
            if pane == 1 && (!step.waiting.is_empty() || stuck_ho.drawn() != cin.wanted) {
                stuck_incomplete += 1;
            }
        }
    }
    assert_eq!(
        stuck_incomplete, 4,
        "control A: single shared Handover across 4 m and 600 m panes must stay perpetually incomplete"
    );

    // Failing control B (all candidate nodes uploaded on the shared GPU): a single shared `Handover`
    // and unscoped `SwapLog` ping-pongs refine/coarsen moves on every alternating pane prepare and
    // logs false swaps on stationary cameras.
    let mut thrash_ho = Handover::new();
    let mut thrash_log = SwapLog::new();
    let mut thrash_moves = 0usize;
    for _ in 0..4 {
        for pane in [0usize, 1] {
            let cin = streaming.cut_handover(pane).expect("cut handover");
            if thrash_ho.is_empty() {
                let _ = thrash_ho.adopt(&cin.tree, &cin.initial, &|_| true);
            }
            let step = thrash_ho.step(&cin.tree, &cin.wanted, &cin.needed, &|_| true);
            thrash_moves += step.moves.len();
            thrash_log.observe(&thrash_ho.drawn());
        }
    }
    assert!(thrash_moves > 0, "control B: single shared Handover with uploaded levels must thrash");
    assert!(
        !thrash_log.swaps().is_empty(),
        "control B: interleaved SwapLog across two panes must log false swaps"
    );
}

#[test]
fn switching_a_scene_pane_to_a_tower_lod_view_and_back_keeps_its_camera_handover_warm() {
    // Criteria (`[B2]` / `E6`, written before measuring): on `Engine::new()` (`use_cut = true`),
    // when Pane 1 holds `LodView::Tower(1)` and Pane 0 is settled on `LodView::Camera`:
    //   1. Switching Pane 0 to `LodView::Tower(1)` emits `LodFrame::list.is_some()` and
    //      `LodFrame::handover.is_none()` / `cut.is_none()` with `streaming().pending() == 0`,
    //      while keeping Pane 0's camera `PaneCut` warm in `Streaming`.
    //   2. Switching Pane 0 back to `LodView::Camera` immediately restores the exact same settled
    //      `CutHandover::initial` partition and `GpuReady::stream_id()` with `pending() == 0`.
    //   3. Control: once NO pane holds `LodView::Tower(1)` (Pane 1 also switched to `Camera` and
    //      settled), `Tower(1)`'s exclusive fine bricks are let go, so switching Pane 0 to
    //      `LodView::Tower(1)` afterwards asks streaming for missing nodes (`pending() > 0`).
    use cav_engine::ViewCommand;
    use cav_sim::world::lod_view::LodView;

    let mut spec = cav_sim::dev::world_box();
    {
        let world = spec.world.as_mut().expect("a world");
        world.pitch = 0.5;
        world.supersample = 1;
        world.lod.error_px = 64.0;
        world.pieces = vec![PieceSpec {
            label: "hills".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-120.0, -120.0],
                hi: [120.0, 120.0],
                bottom: -3.0,
                level: -1.0,
                relief: 1.5,
                wavelength: 60.0,
                seed: 3,
            },
        }];
    }

    let mut engine = Engine::new();
    engine.set_cut(true);
    engine.apply(Command::load(spec)).unwrap();
    engine.run_line("panes 2").unwrap();
    engine.apply(Command::View(ViewCommand::LodView { pane: 1, view: LodView::Tower(1) })).unwrap();
    assert!(engine.settle(Duration::from_secs(60)), "world read must arrive");
    assert!(engine.settle_world(Duration::from_secs(60)), "both panes' worlds must settle");

    let before = engine
        .frame(0)
        .unwrap()
        .lod
        .and_then(|l| l.handover.clone())
        .expect("camera pane 0 must carry CutHandover");
    let before_sid = before.gpu_ready.stream_id();
    let before_drawn = before.initial.clone();
    assert!(!before_drawn.is_empty());

    // Switch Pane 0 to `LodView::Tower(1)`: explicit tower list active, handover suppressed on
    // `LodFrame`, and `pending() == 0`.
    engine.apply(Command::View(ViewCommand::LodView { pane: 0, view: LodView::Tower(1) })).unwrap();
    engine.poll();
    assert_eq!(engine.streaming().pending(), 0, "switching to resident tower view must queue nothing");
    let tower_lod = engine.frame(0).unwrap().lod.cloned().expect("lod frame");
    assert!(tower_lod.list.is_some(), "tower LodView must populate LodFrame::list");
    assert!(
        tower_lod.cut.is_none() && tower_lod.handover.is_none(),
        "tower LodView must not attach camera cut/handover while list is present"
    );

    // Switch Pane 0 back to `LodView::Camera`: camera handover is warm, same stream_id, `pending == 0`.
    engine.apply(Command::View(ViewCommand::LodView { pane: 0, view: LodView::Camera })).unwrap();
    engine.poll();
    assert_eq!(
        engine.streaming().pending(),
        0,
        "switching back to LodView::Camera must not re-queue evicted camera bricks"
    );
    let after = engine
        .frame(0)
        .unwrap()
        .lod
        .and_then(|l| l.handover.clone())
        .expect("camera pane 0 must carry CutHandover again");
    assert_eq!(after.gpu_ready.stream_id(), before_sid, "warm PaneCut keeps its stream_id");
    assert_eq!(after.initial, before_drawn, "warm PaneCut keeps its settled drawn partition");

    // Control: with Pane 1 also on `Camera`, `Tower(1)`'s exclusive fine nodes are dropped, so
    // switching Pane 0 to `Tower(1)` now must queue missing bricks (`pending() > 0`).
    engine.apply(Command::View(ViewCommand::LodView { pane: 1, view: LodView::Camera })).unwrap();
    assert!(engine.settle_world(Duration::from_secs(60)));
    engine.apply(Command::View(ViewCommand::LodView { pane: 0, view: LodView::Tower(1) })).unwrap();
    assert!(
        engine.streaming().pending() > 0,
        "control: with no pane keeping Tower(1)'s list, switching to it must ask streaming"
    );
}
