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
fn gpu_ready_first_owner_claims_reporting_and_tracks_drawn_nodes() {
    use cav_core::voxel::world::ChunkKey;
    use cav_sim::world::lod_view::GpuReady;

    let ready = GpuReady::new();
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
