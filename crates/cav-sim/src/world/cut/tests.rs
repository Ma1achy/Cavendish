//! The level selection cut's criteria (`LT-1`, `LT-2`, `LT-10`, `LT-13`, `docs/research/lod-transitions.md`
//! §6), each written before it was measured and each with the control arm that must fail it.
//!
//! Criteria, written first:
//!
//! * **Partition and error** (`LT-10`'s invariant): every drawn node of level > 0 has `ε ≤ τ` and the
//!   cut has no hole and no overlap. Control: a cut made at 4 τ shown to the 1 px test (fails),
//!   and today's distance band (13 px or more, `lod_audit::band_error_px`).
//! * **`LT-1 (a)`**: on approaches whose backward excursion stays under 25 %, 0 coarsenings and 0
//!   re-entries. Control: today's snapped boxes re-coarsen on some of the same approaches
//!   (`lod_audit::approaches`, the `-55` measure).
//! * **`LT-1 (b)`**: a hover of ±10 % of the distance across a node's switch, 400 steps from the
//!   refined side: 0 swaps. Control: the raw rule (no dead band): more than 0.
//! * **`LT-2`**: the distance at which level ≥ k begins varies at most 1.15× over 1,000 directions
//!   (`E ∝ cell`, a point query of the rule). Control: the same rule on the Chebyshev distance of a
//!   cube shell varies more than 1.5×. With a thin feature holding its nodes fine, drawn
//!   neighbours differ by at most one level; control: balance off, two or more.
//! * **`LT-13`**: with the budget at 25 % of the cut's need: 0 holes and 0 overlaps, `τ_eff`
//!   within 1 % of the optimum (the least `τ` whose rule cut fits, found by bisection), falling at
//!   most 2 % a frame. Control: cutting the farthest nodes leaves holes.
//! * **Orthographic**: the cut does not depend on the eye's distance. Control: a perspective pane.
//! * **Determinism**: the golden swap log of a flight is identical (the fixture
//!   `tests/golden/lod_cut_swaps.txt` was written by the first run of this test on `x86_64` Linux
//!   and is never regenerated to make a test pass); the same cut from several threads is
//!   identical. Control: an `f32` build of the same rule gives another log.

use std::collections::{BTreeMap, BTreeSet};

use cav_core::Vec3;
use cav_core::voxel::world::{ChunkKey, WorldGrid};

use super::*;
use crate::world::lod_audit::{self, Rng, Rule};
use crate::world::swap_log::SwapLog;

const PITCH: f64 = 0.1;

fn grid() -> WorldGrid {
    WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch: PITCH, supersample: 1 }
}

/// A pane as the app's: 1080 rows, the engine's field of view, 16:9, τ = 1 px.
fn pane(eye: Vec3) -> View {
    View::perspective(&grid(), eye, 1080.0, crate::FOV_Y_DEGREES, 16.0 / 9.0, 1.0)
}

/// The eye `p` bricks of level 0 from the origin.
fn bricks(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z) * grid().chunk_side()
}

/// Matter everywhere in `2^top` bricks a side, with `E = fraction · cell` (a smooth surface) and
/// optionally a thin feature in the brick `wire`, which holds every node over it at `wire_cells`
/// cells of error (what a 0.3 m wall does, by §10.2).
struct Solid {
    top: u8,
    /// `E / cell` as a fraction `n/100`.
    percent: u64,
    wire: Option<(ChunkKey, u64)>,
}

impl CutSource for Solid {
    fn top_level(&self) -> u8 {
        self.top
    }
    fn roots(&self) -> Vec<ChunkKey> {
        vec![ChunkKey::new(0, 0, 0)]
    }
    fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
        let cell = 1u64 << level;
        let mut error = (self.percent * cell * Q as u64).div_ceil(100);
        if let Some((w, cells)) = self.wire {
            if ancestor(0, w, level) == key {
                error = error.max(cells * Q as u64);
            }
        }
        NodeInfo { empty: false, error, cost: 1 }
    }
}

/// A ground plate: matter only in the bricks at `key.z == 0` of every level (a plane of one
/// brick's thickness at the world's floor), `E = percent/100 · cell`, a cost of 1,000 a node (a
/// surface brick's vertices).
struct Slab {
    top: u8,
    percent: u64,
    /// The top-level key it lives under (`z` 0).
    root: ChunkKey,
}

impl CutSource for Slab {
    fn top_level(&self) -> u8 {
        self.top
    }
    fn roots(&self) -> Vec<ChunkKey> {
        vec![self.root]
    }
    fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
        let cell = 1u64 << level;
        NodeInfo { empty: key.z != 0, error: (self.percent * cell * Q as u64).div_ceil(100), cost: 1000 }
    }
}

fn level_of(drawn: &BTreeSet<NodeKey>, brick: ChunkKey, top: u8) -> Option<u8> {
    (0..=top).find(|&l| drawn.contains(&(l, ancestor(0, brick, l))))
}

#[test]
fn every_drawn_node_is_under_tau_and_the_cut_is_a_partition() {
    let source = Solid { top: 6, percent: 5, wire: None };
    let eye = bricks(31.5, 20.2, 40.7);
    let view = pane(eye);
    let cut = select(&source, &view, None, CutOptions::default(), &CutState::default());
    assert!(cut.drawn.iter().any(|n| n.0 >= 2), "the cut spans several levels");
    for &(l, k) in &cut.drawn {
        let info = source.info(l, k);
        let d2 = view.distance_squared(l, k);
        assert!(l == 0 || !view.exceeds(info.error, d2, view.tau_milli), "node {l} {k:?} is over 1 px");
    }
    assert_eq!(partition_defects(&source, &cut.drawn), (0, 0));
    assert_eq!(cut.tau_eff_milli, 1000);
    // Control: a cut made at 4 px is not under 1 px, so the check above is not vacuous.
    let coarse = View { tau_milli: 4000, ..view };
    let loose = select(&source, &coarse, None, CutOptions::default(), &CutState::default());
    let over = loose
        .drawn
        .iter()
        .filter(|&&(l, k)| {
            l > 0 && view.exceeds(source.info(l, k).error, view.distance_squared(l, k), view.tau_milli)
        })
        .count();
    assert!(over > 0, "a 4 px cut has nodes over 1 px");
    // Control: today's distance band is far over 1 px at every level (lod_audit, any-cover 1.04 cells).
    for k in 1..=3 {
        assert!(lod_audit::band_error_px(&grid(), k, 1.04) > 10.0);
    }
}

#[test]
fn a_node_of_error_zero_is_never_refined_and_empty_nodes_are_not_drawn() {
    let source = Slab { top: 5, percent: 0, root: ChunkKey::new(0, 0, 0) };
    let cut =
        select(&source, &pane(bricks(3.0, 3.0, 0.5)), None, CutOptions::default(), &CutState::default());
    assert_eq!(cut.drawn, vec![(5, ChunkKey::new(0, 0, 0))]);
    let source = Slab { top: 5, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let cut =
        select(&source, &pane(bricks(3.0, 3.0, 0.5)), None, CutOptions::default(), &CutState::default());
    assert!(cut.drawn.iter().all(|&(l, k)| k.z == 0 || l > 0 && source.info(l, k).empty == (k.z != 0)));
    assert!(cut.drawn.iter().all(|&(_, k)| k.z == 0), "no empty node is drawn");
}

/// An approach to the point `target` (bricks of level 0) from 400 bricks to 2, swaying across the
/// line by `sway` of the remaining distance, as `lod_audit::approaches` does.
fn approach(source: &Slab, options: CutOptions, sway: f64, rng: &mut Rng) -> (u32, f64) {
    let dir = rng.direction();
    let target = Vec3::new(64.0 * rng.unit(), 64.0 * rng.unit(), 0.0);
    let phase = Vec3::new(6.28 * rng.unit(), 6.28 * rng.unit(), 6.28 * rng.unit());
    let mut state = CutState::default();
    let probe = ChunkKey::new(target.x.floor() as i64, target.y.floor() as i64, 0);
    let (mut previous, mut rises) = (None::<u8>, 0u32);
    let (mut min_d, mut excursion) = (f64::INFINITY, 0.0f64);
    let mut s = 400.0;
    while s > 2.0 {
        let swing = Vec3::new(
            (0.05 * s + phase.x).sin(),
            (0.05 * s + phase.y).sin(),
            (0.05 * s + phase.z).sin().abs(),
        ) * (sway * s);
        let eye = target - dir * s + swing;
        let d = (target - eye).length();
        min_d = min_d.min(d);
        excursion = excursion.max(d / min_d - 1.0);
        let view = pane(eye * grid().chunk_side());
        let cut = select(source, &view, None, options, &state);
        let drawn: BTreeSet<NodeKey> = cut.drawn.iter().copied().collect();
        let level = level_of(&drawn, probe, source.top).expect("the probe is drawn");
        rises += u32::from(previous.is_some_and(|before| level > before));
        previous = Some(level);
        state = cut.state();
        s -= 3.1;
    }
    (rises, excursion)
}

#[test]
fn lt1_a_the_cut_does_not_re_coarsen_on_an_approach() {
    let source = Slab { top: 9, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let mut rng = Rng::new(7);
    let (mut small, mut bad) = (0, 0);
    for _ in 0..12 {
        let (rises, excursion) = approach(&source, CutOptions::default(), 0.05, &mut rng);
        if excursion < 0.25 {
            small += 1;
            bad += u32::from(rises > 0);
        }
    }
    assert!(small >= 8, "most approaches have a small excursion ({small}/12)");
    assert_eq!(bad, 0, "the target's level rose again on an approach");
    // Control (the `-55` measure, today's snapped boxes): re-coarsens on some such approaches.
    let today = lod_audit::approaches(Rule::Today, 0.05, 150, PITCH, 11);
    assert!(today.rises_small_excursion > 0, "today's boxes do not fail LT-1 (a): the control is dead");
}

#[test]
fn lt1_b_a_hover_across_a_switch_changes_nothing() {
    // A node's switch distance: the Slab's level-1 node at the origin refines when the eye is nearer
    // than R_1 to its box. Sway ±10 % of the distance across it for 400 steps, from the refined side.
    let source = Slab { top: 9, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let probe = pane(Vec3::ZERO);
    let error = source.info(3, ChunkKey::new(0, 0, 0)).error;
    // Find the distance (along +x from the level-3 node's face) where its ε = τ by bisection of
    // the integer test, so the hover is centred on the real switch.
    let side = (SIDE * Q * 8) as i64;
    let at = |d: i64| View { eye: [side + d, side / 2, 0], ..probe };
    let (mut lo, mut hi) = (0i64, 1i64 << 40);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        let v = at(mid);
        if v.exceeds(error, v.distance_squared(3, ChunkKey::new(0, 0, 0)), v.tau_milli) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let switch = hi as f64;
    let probe = ChunkKey::new(0, 0, 0);
    let changes_of = |options: CutOptions| {
        let (mut changes, mut state, mut previous) = (0u32, CutState::default(), None::<u8>);
        for step in 0..400u32 {
            // A triangle wave 0.9..1.1 of the distance, starting on the refined (near) side.
            let phase = (f64::from(step) * 0.037).fract();
            let tri = if phase < 0.5 { phase * 2.0 } else { 2.0 - phase * 2.0 };
            let d = switch * (0.9 + 0.2 * tri);
            let v = at(d as i64);
            let cut = select(&source, &v, None, options, &state);
            let drawn: BTreeSet<NodeKey> = cut.drawn.iter().copied().collect();
            let level = level_of(&drawn, probe, source.top);
            changes += u32::from(previous.is_some_and(|before| Some(before) != level));
            previous = level;
            state = cut.state();
        }
        changes
    };
    assert_eq!(changes_of(CutOptions::default()), 0, "a hover changed the level at the switch");
    let raw = changes_of(CutOptions { hysteresis: false, ..CutOptions::default() });
    assert!(raw > 0, "the raw rule does not chatter: the control is dead");
}

#[test]
fn lt2_the_start_distance_of_a_level_varies_under_1_15_over_directions() {
    // A point query: descend from the top to the node holding p; the level is where the descent stops.
    let source = Solid { top: 9, percent: 25, wire: None };
    let centre = 256.0;
    let view = pane(bricks(centre, centre, centre));
    let level_at = |dist_fn: &dyn Fn(u8, ChunkKey) -> u128, p: [f64; 3]| {
        let brick = ChunkKey::new(p[0].floor() as i64, p[1].floor() as i64, p[2].floor() as i64);
        let mut l = source.top;
        loop {
            let key = ancestor(0, brick, l);
            if l == 0 || !view.exceeds(source.info(l, key).error, dist_fn(l, key), view.tau_milli) {
                return l;
            }
            l -= 1;
        }
    };
    let euclid = |l: u8, k: ChunkKey| view.distance_squared(l, k);
    // The distance in the Chebyshev metric of a cube shell (today's boxes): the largest axis gap.
    let cube = |l: u8, k: ChunkKey| {
        let side = SIDE * Q * (1i64 << l);
        let kk = [k.x, k.y, k.z];
        let gap = (0..3)
            .map(|a| ((kk[a] * side - view.eye[a]).max(view.eye[a] - (kk[a] * side + side)).max(0)) as u128)
            .max()
            .unwrap_or(0);
        gap * gap
    };
    let spread = |dist: &dyn Fn(u8, ChunkKey) -> u128, k: u8| {
        let mut rng = Rng::new(3);
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for _ in 0..1000 {
            let dir = rng.direction();
            let mut t = 1.0;
            let found = loop {
                let p = [centre + dir.x * t, centre + dir.y * t, centre + dir.z * t];
                if level_at(dist, p) >= k {
                    break t;
                }
                t *= 1.01;
            };
            lo = lo.min(found);
            hi = hi.max(found);
        }
        hi / lo
    };
    for k in 1..=3u8 {
        let e = spread(&euclid, k);
        assert!(e <= 1.15, "level {k} begins {e:.3}x apart over directions (Euclid)");
    }
    let c = spread(&cube, 2);
    assert!(c > 1.5, "a cube shell's spread is {c:.3}: the control is dead");
}

/// The largest level difference between two face-adjacent drawn nodes.
fn worst_step(drawn: &BTreeSet<NodeKey>, top: u8) -> u8 {
    let mut worst = 0;
    for &(level, key) in drawn {
        for (l, k) in face_neighbours(level, key) {
            if let Some((m, _)) = holder(drawn, l, k, 0, top) {
                worst = worst.max(m.abs_diff(level));
            }
        }
    }
    worst
}

#[test]
fn lt2_neighbouring_nodes_differ_by_one_level_and_balance_is_what_does_it() {
    // A thin feature in one brick holds its nodes fine to a long way: a deep refinement inside a
    // coarse neighbourhood, the case balance exists for.
    let source = Solid { top: 6, percent: 12, wire: Some((ChunkKey::new(40, 9, 21), 40)) };
    let view = pane(bricks(4.3, 3.1, 5.7));
    let on = select(&source, &view, None, CutOptions::default(), &CutState::default());
    let off = select(
        &source,
        &view,
        None,
        CutOptions { balance: false, ..CutOptions::default() },
        &CutState::default(),
    );
    let set = |c: &Cut| c.drawn.iter().copied().collect::<BTreeSet<_>>();
    assert_eq!(worst_step(&set(&on), 6), 1, "balanced cut");
    assert!(
        worst_step(&set(&off), 6) >= 2,
        "without balance the cut has no 2-level jump: the control is dead"
    );
    assert_eq!(partition_defects(&source, &on.drawn), (0, 0));
    assert_eq!(partition_defects(&source, &off.drawn), (0, 0));
}

/// The least `τ` (thousandths of a pixel) whose rule cut costs at most `budget`, by bisection.
fn optimum(source: &dyn CutSource, view: &View, budget: u64) -> u64 {
    let cost_at = |t: u64| {
        let cut = select(
            source,
            &View { tau_milli: t, ..*view },
            None,
            CutOptions::default(),
            &CutState::default(),
        );
        cut.cost
    };
    let (mut lo, mut hi) = (view.tau_milli, 4_000_000u64);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if cost_at(mid) <= budget {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

#[test]
fn lt13_the_budget_is_spent_largest_error_first_and_leaves_no_holes() {
    let source = Slab { top: 9, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let view = pane(bricks(100.2, 90.7, 3.1));
    let free = select(&source, &view, None, CutOptions::default(), &CutState::default());
    let budget = Budget { cost: free.cost / 4 };
    let cut = select(&source, &view, Some(budget), CutOptions::default(), &CutState::default());
    assert!(cut.limited && cut.cost <= budget.cost, "cost {} budget {}", cut.cost, budget.cost);
    assert_eq!(partition_defects(&source, &cut.drawn), (0, 0), "a budgeted cut has holes");
    let best = optimum(&source, &view, budget.cost);
    let got = cut.tau_eff_milli;
    assert!(
        got.abs_diff(best) as f64 <= 0.01 * best as f64,
        "tau_eff {got} against the optimum {best} (more than 1 % off)"
    );
    assert!(got > view.tau_milli, "the budget did not bind");
    // Control: cut the farthest nodes of the free cut until it fits: holes.
    let mut farthest: Vec<NodeKey> = free.drawn.clone();
    farthest.sort_by_key(|&(l, k)| std::cmp::Reverse(view.distance_squared(l, k)));
    let mut cost = free.cost;
    while cost > budget.cost {
        let node = farthest.remove(0);
        cost -= source.info(node.0, node.1).cost;
    }
    let (holes, _) = partition_defects(&source, &farthest);
    assert!(holes > 0, "cutting the farthest leaves no hole: the control is dead");
}

#[test]
fn lt13_tau_eff_falls_at_most_two_percent_a_frame_and_rises_at_once() {
    let source = Slab { top: 9, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let far = pane(bricks(100.2, 90.7, 3.1));
    let free = select(&source, &far, None, CutOptions::default(), &CutState::default());
    let budget = Some(Budget { cost: free.cost / 4 });
    // A crunch from the first frame, then the budget is lifted: tau_eff comes down 2 % a frame.
    let mut state = CutState::default();
    let first = select(&source, &far, budget, CutOptions::default(), &state);
    state = first.state();
    let mut last = first.tau_eff_milli;
    assert!(last > 1000);
    let mut frames = 0;
    while last > 1000 {
        let cut = select(&source, &far, None, CutOptions::default(), &state);
        assert!(
            cut.tau_eff_milli * 100 >= last * 98 - 99,
            "fell more than 2 %: {last} to {}",
            cut.tau_eff_milli
        );
        assert!(cut.tau_eff_milli < last, "did not fall");
        last = cut.tau_eff_milli;
        state = cut.state();
        frames += 1;
        assert!(frames < 400);
    }
    // Rising: a tighter budget the next frame is met at once, by at least 5 %.
    let mut state = first.state();
    let tighter = Some(Budget { cost: free.cost / 10 });
    let cut = select(&source, &far, tighter, CutOptions::default(), &state);
    assert!(cut.tau_eff_milli * 100 >= state.tau_eff_milli * 105, "rose by under 5 %");
    assert!(cut.cost <= free.cost / 10);
    state = cut.state();
    assert_eq!(partition_defects(&source, &cut.drawn), (0, 0));
    assert!(state.tau_eff_milli > first.tau_eff_milli);
}

#[test]
fn an_orthographic_pane_does_not_depend_on_the_distance() {
    let source = Slab { top: 8, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let g = grid();
    let near = View::orthographic(&g, bricks(10.0, 10.0, 5.0), 1080.0, 40.0, 1.0);
    let far = near.at(&g, bricks(10.0, 10.0, 5000.0));
    let a = select(&source, &near, None, CutOptions::default(), &CutState::default());
    let b = select(&source, &far, None, CutOptions::default(), &CutState::default());
    assert_eq!(a.drawn, b.drawn);
    // Control: a perspective pane at the same two eyes differs.
    let p = pane(bricks(10.0, 10.0, 5.0));
    let q = p.at(&g, bricks(10.0, 10.0, 5000.0));
    let a = select(&source, &p, None, CutOptions::default(), &CutState::default());
    let b = select(&source, &q, None, CutOptions::default(), &CutState::default());
    assert_ne!(a.drawn, b.drawn);
}

/// A pane with literal integers (no `tan`): 1080 rows at 35° gives s = 1,713 px, κ = 1.41.
fn literal_pane(eye: [i64; 3]) -> View {
    View {
        eye,
        projection: Projection::Perspective { focal_16: 27_408, kappa_milli: 1_410 },
        tau_milli: 1000,
    }
}

/// The eye of frame `frame` of the golden flight, in integer units: a climb with a wobble.
fn flight_eye(frame: i64, at: [i64; 3]) -> [i64; 3] {
    let brick = SIDE * Q;
    let wobble = |k: i64| ((frame * k) % 23 - 11) * 300;
    [
        at[0] + 40 * brick + frame * 5_000 + wobble(37),
        at[1] + 70 * brick + frame * 2_200 + wobble(41),
        at[2] + 2 * brick + frame * frame * 9,
    ]
}

fn fly(mut cut_of: impl FnMut(&CutState, [i64; 3]) -> Vec<NodeKey>, at: [i64; 3], frames: i64) -> SwapLog {
    let mut log = SwapLog::new();
    let mut state = CutState::default();
    for frame in 0..frames {
        let drawn = cut_of(&state, flight_eye(frame, at));
        log.observe(&drawn);
        state = CutState { drawn: drawn.iter().copied().collect(), tau_eff_milli: 1000 };
    }
    log
}

fn golden_run() -> SwapLog {
    let source = Slab { top: 8, percent: 25, root: ChunkKey::new(0, 0, 0) };
    fly(
        |state, eye| select(&source, &literal_pane(eye), None, CutOptions::default(), state).drawn,
        [0, 0, 0],
        90,
    )
}

#[test]
fn the_swap_log_of_a_flight_is_the_golden_one_on_every_platform_and_thread() {
    let golden = include_str!("../../../tests/golden/lod_cut_swaps.txt");
    let log = golden_run();
    assert_eq!(log.to_text(), golden, "the cut's swap log changed (never regenerate to pass)");
    assert!(log.tally().swaps > 100, "the golden flight swaps something");
    // The same flight from several threads gives the same log.
    let texts: Vec<String> = (0..4)
        .map(|_| std::thread::spawn(|| golden_run().to_text()))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().unwrap())
        .collect();
    assert!(texts.iter().all(|t| t == golden));
}

/// The same rule decided in `f32` (`κ E s / d > τ` with a square root and the eye as `f32` cells):
/// a build that is not integer. The control of the golden log.
fn float_cut(source: &Slab, view: &View, state: &CutState) -> Vec<NodeKey> {
    let Projection::Perspective { focal_16, kappa_milli } = view.projection else { unreachable!() };
    let (kappa, s) = (kappa_milli as f32 / 1000.0, focal_16 as f32 / 16.0);
    let e = view.eye.map(|v| v as f32 / Q as f32);
    let refined = refined_above(&state.drawn, source.top);
    let mut drawn = BTreeSet::new();
    let mut stack = vec![(source.top, source.root)];
    while let Some((l, k)) = stack.pop() {
        let info = source.info(l, k);
        if info.empty {
            continue;
        }
        let side = 32.0f32 * (1u64 << l) as f32;
        let kk = [k.x as f32, k.y as f32, k.z as f32];
        let mut d2 = 0.0f32;
        for a in 0..3 {
            let lo = kk[a] * side;
            let gap = (lo - e[a]).max(e[a] - (lo + side)).max(0.0);
            d2 += gap * gap;
        }
        let eps = kappa * (info.error as f32 / Q as f32) * s / d2.sqrt().max(1e-6);
        let refine = l > 0 && (eps > 1.0 || (refined.contains(&(l, k)) && eps > 0.8));
        if refine {
            stack.extend(children(l, k));
        } else {
            drawn.insert((l, k));
        }
    }
    drawn.into_iter().collect()
}

#[test]
fn an_f32_cut_differs_from_the_integer_one_far_from_the_origin() {
    // 2^22 bricks out (13,000 km at 0.1 m: the planet's scale, S14) the f32 eye has a spacing of
    // 16 cells; the integer cut still has 1/256. Near the origin the two agree (the golden flight
    // is in integers and is not the f32 build's to match).
    let root = ChunkKey::new(1 << 13, 1 << 13, 0);
    let source = Slab { top: 9, percent: 25, root };
    let out = (1i64 << 22) * SIDE * Q;
    let at = [out - 256 * SIDE * Q, out - 256 * SIDE * Q, 0];
    let ints = fly(
        |state, eye| select(&source, &literal_pane(eye), None, CutOptions::default(), state).drawn,
        at,
        60,
    );
    let floats = fly(|state, eye| float_cut(&source, &literal_pane(eye), state), at, 60);
    assert_ne!(
        ints.to_text(),
        floats.to_text(),
        "an f32 rule gave the integer rule's log: the control is dead"
    );
    // And near the origin the control is a fair one: it agrees with the integer rule there.
    let near = Slab { top: 8, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let a = fly(
        |state, eye| select(&near, &literal_pane(eye), None, CutOptions::default(), state).drawn,
        [0, 0, 0],
        60,
    );
    let b = fly(|state, eye| float_cut(&near, &literal_pane(eye), state), [0, 0, 0], 60);
    assert_eq!(
        a.tally().swaps,
        b.tally().swaps,
        "the f32 control is not a faithful copy of the rule near the origin"
    );
}

#[test]
fn a_tree_of_bricks_gives_the_same_cut_whatever_the_order_the_source_is_asked_in() {
    // The same source seen through a wrapper that records the order of asking: the cut's result
    // must not depend on it (no hash order).
    struct Spy<'a>(&'a Slab, std::cell::RefCell<BTreeMap<NodeKey, u32>>);
    impl CutSource for Spy<'_> {
        fn top_level(&self) -> u8 {
            self.0.top_level()
        }
        fn roots(&self) -> Vec<ChunkKey> {
            self.0.roots()
        }
        fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
            *self.1.borrow_mut().entry((level, key)).or_insert(0) += 1;
            self.0.info(level, key)
        }
    }
    let slab = Slab { top: 8, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let spy = Spy(&slab, std::cell::RefCell::default());
    let view = pane(bricks(60.0, 50.0, 2.0));
    let a = select(&spy, &view, None, CutOptions::default(), &CutState::default());
    let b = select(&slab, &view, None, CutOptions::default(), &CutState::default());
    assert_eq!(a.drawn, b.drawn);
    assert!(!spy.1.borrow().is_empty());
}
