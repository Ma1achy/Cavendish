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
        if let Some((_, cells)) = self.wire.filter(|(w, _)| ancestor(0, *w, level) == key) {
            error = error.max(cells * Q as u64);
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
fn approach(source: &Slab, options: CutOptions, sway: f64, along: f64, rng: &mut Rng) -> (u32, f64) {
    let dir = rng.direction();
    let target = Vec3::new(64.0 * rng.unit(), 64.0 * rng.unit(), 0.0);
    let phase = Vec3::new(
        std::f64::consts::TAU * rng.unit(),
        std::f64::consts::TAU * rng.unit(),
        std::f64::consts::TAU * rng.unit(),
    );
    let mut state = CutState::default();
    let probe = ChunkKey::new(target.x.floor() as i64, target.y.floor() as i64, 0);
    let (mut previous, mut rises) = (None::<u8>, 0u32);
    let (mut min_d, mut excursion) = (f64::INFINITY, 0.0f64);
    let mut s = 200.0;
    while s > 2.0 {
        let swing = Vec3::new(
            (0.05 * s + phase.x).sin(),
            (0.05 * s + phase.y).sin(),
            (0.05 * s + phase.z).sin().abs(),
        ) * (sway * s);
        let eye = target - dir * (s * (1.0 + along * (0.1 * s + phase.x).sin())) + swing;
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

/// `(approaches with an excursion under 25 %, of those how many rose again)` over `count`
/// approaches from `seed` at `sway`, for `options`: the same camera paths for every option.
fn approach_counts(options: CutOptions, sway: f64, along: f64, count: u32, seed: u64) -> (u32, u32) {
    let source = Slab { top: 8, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let mut rng = Rng::new(seed);
    let (mut small, mut bad) = (0, 0);
    for _ in 0..count {
        let (rises, excursion) = approach(&source, options, sway, along, &mut rng);
        if excursion < 0.25 {
            small += 1;
            bad += u32::from(rises > 0);
        }
    }
    (small, bad)
}

#[test]
fn slow_lt1_a_the_cut_does_not_re_coarsen_on_an_approach() {
    // Written first: on approaches whose backward excursion stays under 25 %, the target's level
    // never rises again. The approaches and sway are chosen so that the control arm of this very
    // test, the raw rule (`hysteresis: false`) on the same camera paths, does re-coarsen. A sideways
    // sway alone never moves the camera back (the `-55` harness: raw 0 under 25 % excursion), so
    // the paths also wobble along the line by 20 % of the distance (period 63 bricks): backward
    // excursions of 10 to 60 %, of which the ones under 25 % (the dead band's range) are counted;
    // the raw rule follows them and the dead band must not. (The first version of this test, 6 sideways-only
    // approaches, could not tell the dead band from none; the review of PR 402 caught it.)
    let (small, bad) = approach_counts(CutOptions::default(), 0.05, 0.2, 16, 7);
    let (raw_small, raw_bad) =
        approach_counts(CutOptions { hysteresis: false, ..CutOptions::default() }, 0.05, 0.2, 16, 7);
    println!(
        "LT-1 (a), sway 5 %, radial wobble 20 %: cut {bad}/{small} rose again; raw rule {raw_bad}/{raw_small} (same paths)"
    );
    assert!(small >= 3, "too few approaches have a small excursion ({small}/16)");
    assert_eq!(bad, 0, "the target's level rose again on an approach");
    assert!(raw_bad >= 1, "the raw rule never re-coarsens on these paths: the control is dead");
    // The old build, on the `-55` harness, for the record of what the criterion replaces.
    let today = lod_audit::approaches(Rule::Today, 0.05, 150, PITCH, 11);
    assert!(today.rises_small_excursion > 0, "today's boxes do not fail LT-1 (a): the control is dead");
}

#[test]
fn lt1_b_a_hover_across_a_switch_changes_nothing() {
    // A node's switch distance: the Slab's level-1 node at the origin refines when the eye is nearer
    // than R_1 to its box (the probe brick's level is that node's or the chunk's). Sway ±10 % of the distance across it for 400 steps, from the refined side.
    let source = Slab { top: 7, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let probe = pane(Vec3::ZERO);
    let error = source.info(1, ChunkKey::new(0, 0, 0)).error;
    // Find the distance (along +x from the level-1 node's face) where its ε = τ by bisection of
    // the integer test, so the hover is centred on the real switch.
    let side = SIDE * Q * 2;
    let at = |d: i64| View { eye: [side + d, side / 2, 0], ..probe };
    let (mut lo, mut hi) = (0i64, 1i64 << 40);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        let v = at(mid);
        if v.exceeds(error, v.distance_squared(1, ChunkKey::new(0, 0, 0)), v.tau_milli) {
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
    println!("LT-1 (b): hysteresis 0 changes; raw {raw} in 400 steps");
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
        println!("LT-2: level {k} begins {e:.3}x apart over 1,000 directions (Euclid)");
        assert!(e <= 1.15, "level {k} begins {e:.3}x apart over directions (Euclid)");
    }
    let c = spread(&cube, 2);
    println!("LT-2 control: a cube shell, level 2: {c:.3}x");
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
    println!("LT-2 balance: worst step on {} off {}", worst_step(&set(&on), 6), worst_step(&set(&off), 6));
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
    println!("LT-13: budget {} of {}; tau_eff {got} milli-px, optimum {best}", budget.cost, free.cost);
    // Control: cut the farthest nodes of the free cut until it fits: holes.
    let mut farthest: Vec<NodeKey> = free.drawn.clone();
    farthest.sort_by_key(|&(l, k)| std::cmp::Reverse(view.distance_squared(l, k)));
    let mut cost = free.cost;
    while cost > budget.cost {
        let node = farthest.remove(0);
        cost -= source.info(node.0, node.1).cost;
    }
    let (holes, _) = partition_defects(&source, &farthest);
    println!("LT-13 control: cutting the farthest leaves {holes} holes");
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
    // The cut reads only its arguments (no clock, no shared state), so other threads must give the
    // same log: this arm checks that nothing global crept in; it cannot show more than purity.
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

// ---- the cut on a real world (`WorldCut`): LT-10 on the stored `E` --------------------------------

mod real {
    use cav_core::voxel::coarse::{CoarseBrick, CoarseCache};
    use cav_core::voxel::world::ChunkKey;

    use super::{CutOptions, CutSource, CutState, pane_for, partition_defects, select};
    use crate::MaterialSpec;
    use crate::world::cut::WorldCut;
    use crate::world::tests::world_of;
    use crate::world::{PieceKind, PieceSpec, World, WorldSpec};

    /// Terrain, a house, and a wall 0.3 m thick (the thin feature of `LT-10 (i)`), at 0.2 m pitch.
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

    /// The finest matter of node `(level, key)`: occupied where a finest cell has any sample inside,
    /// `side³` cells, index `x + side (y + side z)`, with `side = 32 · 2^level`.
    fn fine(world: &World, level: u8, key: ChunkKey) -> Vec<bool> {
        let side = 32usize << level;
        let mut out = vec![false; side * side * side];
        let span = 1i64 << level;
        for cz in 0..span {
            for cy in 0..span {
                for cx in 0..span {
                    let ck = ChunkKey::new(key.x * span + cx, key.y * span + cy, key.z * span + cz);
                    let Some(chunk) = world.chunk(ck).unwrap() else { continue };
                    let brick = CoarseBrick::of_chunk(&chunk, &world.grid, &world.densities);
                    for (i, f) in brick.fraction.iter().enumerate() {
                        if *f > 0.0 {
                            let [x, y, z] = cav_core::voxel::coarse::cell_of(i);
                            let (gx, gy, gz) =
                                (cx as usize * 32 + x, cy as usize * 32 + y, cz as usize * 32 + z);
                            out[gx + side * (gy + side * gz)] = true;
                        }
                    }
                }
            }
        }
        out
    }

    /// The thickness, in cells, of `set` by brute force (a different method from the build's
    /// distance transform): twice the largest distance from a member to the nearest non-member,
    /// less one cell; a set that fills the grid is cut at its edge.
    fn thickness(set: &[bool], side: usize) -> f64 {
        let at = |x: i64, y: i64, z: i64| -> bool {
            if x < 0 || y < 0 || z < 0 || x >= side as i64 || y >= side as i64 || z >= side as i64 {
                return false; // outside the grid is not matter: the set is cut at the edge
            }
            set[x as usize + side * (y as usize + side * z as usize)]
        };
        let mut worst = 0i64;
        for z in 0..side as i64 {
            for y in 0..side as i64 {
                for x in 0..side as i64 {
                    if !at(x, y, z) {
                        continue;
                    }
                    let mut best = i64::MAX;
                    let mut r = 1i64;
                    while r * r < best && r < 40 {
                        for dz in -r..=r {
                            for dy in -r..=r {
                                for dx in -r..=r {
                                    if dx.abs().max(dy.abs()).max(dz.abs()) != r || at(x + dx, y + dy, z + dz)
                                    {
                                        continue;
                                    }
                                    best = best.min(dx * dx + dy * dy + dz * dz);
                                }
                            }
                        }
                        r += 1;
                    }
                    worst = worst.max(best.min(40 * 40));
                }
            }
        }
        if worst == 0 { 0.0 } else { 2.0 * (worst as f64).sqrt() - 1.0 }
    }

    #[test]
    fn the_cut_of_a_real_world_is_a_partition_under_one_pixel() {
        let world = World::new(&spec());
        let source = WorldCut::new(&world).expect("matter");
        let eye = cav_core::Vec3::new(11.0, 3.0, 4.0);
        let view = pane_for(&world, eye);
        let cut = select(&source, &view, None, CutOptions::default(), &CutState::default());
        assert!(cut.drawn.iter().any(|n| n.0 >= 1), "some coarse node is drawn");
        assert_eq!(partition_defects(&source, &cut.drawn), (0, 0));
        for &(l, k) in &cut.drawn {
            let info = source.info(l, k);
            assert!(
                l == 0 || !view.exceeds(info.error, view.distance_squared(l, k), view.tau_milli),
                "{l} {k:?}"
            );
        }
        // Same eye, same cut, a second time: no state, no clock.
        let again = select(&source, &view, None, CutOptions::default(), &CutState::default());
        assert_eq!(cut, again);
    }

    #[test]
    fn lt10_i_the_stored_error_holds_the_measured_difference_from_the_finest_matter() {
        // Criterion (written first): for every occupied node of levels 1 and 2 over the house and
        // the wall, the stored E (metres) is at least the brute-force thickness of the symmetric
        // difference between its drawn shape (fraction >= 0.5, each cell its 2^level finest cells)
        // and the finest matter, less one finest cell (the distance transform's even-thickness
        // allowance, noted in `thickness_voxels`). Control: E = 0.1 cell is below it at some node.
        let world = World::new(&spec());
        let mut cache = CoarseCache::new();
        let pitch = world.grid.pitch;
        let (mut checked, mut control_fails, mut worst_slack) = (0, 0, f64::INFINITY);
        for level in 1..=2u8 {
            let span = 6i64 >> level;
            for x in 0..=span.max(1) {
                for y in 0..=span.max(1) {
                    for z in 0..=1 {
                        let key = ChunkKey::new(x, y, z - 1 + i64::from(z == 0));
                        let Some(brick) = world.coarse_brick(level, key, &mut cache).unwrap() else {
                            continue;
                        };
                        let side = 32usize << level;
                        let finest = fine(&world, level, key);
                        let drawn: Vec<bool> = (0..side * side * side)
                            .map(|i| {
                                let (x, y, z) = (i % side, i / side % side, i / (side * side));
                                let c = [x >> level, y >> level, z >> level];
                                brick.fraction[cav_core::voxel::coarse::index(c)]
                                    >= cav_core::voxel::coarse::DRAW_FRACTION
                            })
                            .collect();
                        let diff: Vec<bool> = finest.iter().zip(&drawn).map(|(a, b)| a != b).collect();
                        let measured = thickness(&diff, side) * pitch;
                        let stored = f64::from(brick.error.total());
                        checked += 1;
                        assert!(
                            stored + pitch >= measured,
                            "level {level} {key:?}: stored E {stored:.3} m under the measured {measured:.3} m"
                        );
                        worst_slack = worst_slack.min(stored + pitch - measured);
                        let cell = pitch * f64::from(1u32 << level);
                        control_fails += i32::from(0.1 * cell + pitch < measured);
                    }
                }
            }
        }
        assert!(checked >= 4, "only {checked} nodes checked");
        assert!(
            control_fails > 0,
            "E = 0.1 cell is sound everywhere: the control is dead (slack {worst_slack:.3})"
        );
    }

    #[test]
    fn lt10_i_the_stored_swap_holds_the_measured_swap_between_a_node_and_its_children() {
        // Written first: for every occupied node of levels 1 and 2, `error.swap` (metres) is at
        // least the brute-force thickness of the symmetric difference between the node's drawn
        // shape and its eight children's drawn shapes (fraction >= 0.5; a chunk's cell is drawn
        // where any sample is inside), measured at the children's resolution, less one child
        // cell (the distance transform's even-thickness allowance). `swap <= geometry` always.
        // Control: `E_swap = 0.1 cell` is below the measure at some node.
        let world = World::new(&spec());
        let mut cache = CoarseCache::new();
        let (mut checked, mut control_fails, mut positive) = (0, 0, 0);
        for level in 1..=2u8 {
            let span = 6i64 >> level;
            for x in 0..=span.max(1) {
                for y in 0..=span.max(1) {
                    for z in [-1i64, 0] {
                        let key = ChunkKey::new(x, y, z);
                        let Some(brick) = world.coarse_brick(level, key, &mut cache).unwrap() else {
                            continue;
                        };
                        let child_cell = world.grid.pitch * f64::from(1u32 << (level - 1));
                        let mut diff = vec![false; 64 * 64 * 64];
                        for o in 0..8usize {
                            let ck = ChunkKey::new(
                                key.x * 2 + (o & 1) as i64,
                                key.y * 2 + (o >> 1 & 1) as i64,
                                key.z * 2 + (o >> 2 & 1) as i64,
                            );
                            let child = world.coarse_brick(level - 1, ck, &mut cache).unwrap();
                            let threshold = if level == 1 {
                                f32::MIN_POSITIVE
                            } else {
                                cav_core::voxel::coarse::DRAW_FRACTION
                            };
                            for i in 0..32 * 32 * 32 {
                                let [cx, cy, cz] = cav_core::voxel::coarse::cell_of(i);
                                let fine = child.as_ref().is_some_and(|c| c.fraction[i] >= threshold);
                                let g = [(o & 1) * 32 + cx, (o >> 1 & 1) * 32 + cy, (o >> 2 & 1) * 32 + cz];
                                let drawn = brick.fraction
                                    [cav_core::voxel::coarse::index([g[0] / 2, g[1] / 2, g[2] / 2])]
                                    >= cav_core::voxel::coarse::DRAW_FRACTION;
                                diff[g[0] + 64 * (g[1] + 64 * g[2])] = fine != drawn;
                            }
                        }
                        let measured = thickness(&diff, 64) * child_cell;
                        let swap = f64::from(brick.error.swap);
                        checked += 1;
                        positive += i32::from(swap > 0.0);
                        assert!(
                            swap + child_cell >= measured,
                            "level {level} {key:?}: swap {swap:.3} under {measured:.3}"
                        );
                        assert!(
                            brick.error.swap <= brick.error.geometry,
                            "swap exceeds the chained geometry"
                        );
                        assert!(brick.error.total() >= brick.error.swap);
                        let cell = world.grid.pitch * f64::from(1u32 << level);
                        control_fails += i32::from(0.1 * cell < measured);
                    }
                }
            }
        }
        assert!(checked >= 4 && positive >= 1, "checked {checked}, positive {positive}");
        assert!(control_fails > 0, "E_swap = 0.1 cell is sound everywhere: the control is dead");
    }

    /// Nodes whose error is under a child's, below the roots (the monotone property the cut's
    /// partition rests on).
    fn monotone_violations(source: &dyn CutSource) -> (u64, u64) {
        let (mut checked, mut bad) = (0, 0);
        let mut stack: Vec<(u8, ChunkKey)> =
            source.roots().into_iter().map(|k| (source.top_level(), k)).collect();
        while let Some((level, key)) = stack.pop() {
            let info = source.info(level, key);
            if info.empty || level == 0 {
                continue;
            }
            for o in 0..8i64 {
                let child =
                    ChunkKey::new(key.x * 2 + (o & 1), key.y * 2 + (o >> 1 & 1), key.z * 2 + (o >> 2 & 1));
                let c = source.info(level - 1, child);
                if c.empty {
                    continue;
                }
                checked += 1;
                bad += u64::from(c.error > info.error);
                stack.push((level - 1, child));
            }
        }
        (checked, bad)
    }

    /// A source whose error is not monotone: every other node's error is halved.
    struct Halved<'a>(&'a WorldCut<'a>);
    impl CutSource for Halved<'_> {
        fn top_level(&self) -> u8 {
            self.0.top_level()
        }
        fn roots(&self) -> Vec<ChunkKey> {
            self.0.roots()
        }
        fn info(&self, level: u8, key: ChunkKey) -> super::NodeInfo {
            let mut i = self.0.info(level, key);
            if level % 2 == 1 {
                i.error /= 8;
            }
            i
        }
    }

    #[test]
    fn the_stored_error_is_monotone_up_the_tree() {
        let world = World::new(&spec());
        let source = WorldCut::new(&world).expect("matter");
        let (checked, bad) = monotone_violations(&source);
        assert!(checked > 100, "{checked} child nodes checked");
        assert_eq!(bad, 0, "a node's error is under a child's");
        // Control: an error that is not monotone is seen.
        assert!(
            monotone_violations(&Halved(&source)).1 > 0,
            "the check does not see a broken tree: the control is dead"
        );
    }
}

/// A perspective pane for `world`'s grid, 1080 rows at the engine's field of view.
fn pane_for(world: &crate::world::World, eye: Vec3) -> View {
    View::perspective(&world.grid, eye, 1080.0, crate::FOV_Y_DEGREES, 16.0 / 9.0, 1.0)
}

#[test]
fn the_pane_is_pinned_to_the_notes_numbers() {
    // §10.1: 1080 rows at the engine's field of view: s = 1,713 px (focal_16 = 16 s), and the 16:9
    // corner factor κ = 1 + tan²(fov/2)(1 + 16/9²), rounded up to a thousandth. Written first from
    // the formulas; the literal pane of the golden test is the same pane to a sixteenth of a pixel.
    let v = pane(Vec3::ZERO);
    let Projection::Perspective { focal_16, kappa_milli } = v.projection else { panic!("not perspective") };
    let t = (crate::FOV_Y_DEGREES.to_radians() * 0.5).tan();
    assert_eq!(focal_16, (1080.0 / (2.0 * t) * 16.0).round() as u64);
    assert!((focal_16 as f64 / 16.0 - 1713.0).abs() < 1.0, "s = {}", focal_16 as f64 / 16.0);
    let kappa = 1.0 + t * t * (1.0 + (16.0f64 / 9.0).powi(2));
    assert_eq!(kappa_milli, (kappa * 1000.0).ceil() as u64);
    assert!((1410..=1416).contains(&kappa_milli), "kappa {kappa_milli}");
    let Projection::Perspective { focal_16: lf, .. } = literal_pane([0; 3]).projection else { panic!() };
    assert!(focal_16.abs_diff(lf) <= 16, "the literal pane's s is not the engine's");
    assert_eq!(v.tau_milli, 1000);
    // Control: a κ of 1 (the centre pixel) refines less: a node at ε = 1.2 px (corner) is not
    // refined by it, which is the corner the pane must hold at 1 px.
    let centre = View { projection: Projection::Perspective { focal_16, kappa_milli: 1000 }, ..v };
    let e = 100_000;
    let d2 = (kappa_milli as u128 * e as u128 * focal_16 as u128 / (16 * 1000)).pow(2); // ε = 1 px at κ
    assert!(
        v.exceeds(e, d2 - d2 / 100, 1000),
        "the pane with the corner factor refines a node just inside 1 px"
    );
    assert!(
        !centre.exceeds(e, d2 - d2 / 100, 1000),
        "the control (κ = 1) does not: it is the arm that fails"
    );
}

#[test]
fn error_is_rounded_up_so_a_doubtful_node_is_refined() {
    let g = grid();
    // 0.3 m at 0.1 m pitch is 3 cells = 768 units exactly; a hair more must be 769, not 768.
    assert_eq!(to_error_units(&g, 0.3), 768);
    assert_eq!(to_error_units(&g, 0.3 + 1e-9), 769);
    assert_eq!(to_error_units(&g, 0.0), 0);
    assert_eq!(to_error_units(&g, -1.0), 0);
    // Rounded up never under-states: the units are at least the metres.
    for m in [0.0013, 0.0999, 0.1, 0.12345, 7.77] {
        assert!(to_error_units(&g, m) as f64 / Q as f64 * g.pitch >= m, "{m}");
    }
    // The decision uses it: an E of 1.2 units under a boundary rounds to 2 and refines where 1 does not.
    let v = pane(Vec3::ZERO);
    let d2 = (u128::from(1410u64) * 27_408 / 16_000).pow(2); // ε = 1 px at E = 1 unit
    assert!(v.exceeds(2, d2, 1000) && !v.exceeds(0, d2, 1000));
}

/// A source that reports failures, to see that the cut passes them on.
struct Failing(Slab, u64);
impl CutSource for Failing {
    fn top_level(&self) -> u8 {
        self.0.top_level()
    }
    fn roots(&self) -> Vec<ChunkKey> {
        self.0.roots()
    }
    fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
        self.0.info(level, key)
    }
    fn failures(&self) -> u64 {
        self.1
    }
}

#[test]
fn a_node_that_could_not_be_made_is_reported_by_the_cut() {
    let slab = Slab { top: 5, percent: 25, root: ChunkKey::new(0, 0, 0) };
    let view = pane(bricks(3.0, 3.0, 0.5));
    let ok = select(
        &Failing(Slab { top: 5, percent: 25, root: ChunkKey::new(0, 0, 0) }, 0),
        &view,
        None,
        CutOptions::default(),
        &CutState::default(),
    );
    let bad = select(&Failing(slab, 3), &view, None, CutOptions::default(), &CutState::default());
    assert_eq!((ok.failed, bad.failed), (0, 3));
    assert_eq!(ok.drawn, bad.drawn, "a failure does not change what the rule draws");
}

/// `Cut::needed` (`TASK-S25-60`): the cut with no memory, which the handover reads to refine only
/// what is worth refining now. Criteria, written first: it is a partition; every drawn node is the
/// same as, or under, a needed node (the dead band only ever holds a node finer); and when the eye
/// backs off by 2 to 20 % after an approach the dead band holds some node finer than needed (they
/// differ for at least one of those distances).
/// Control: with the dead band off, needed is exactly the drawn cut.
#[test]
fn the_needed_cut_is_the_memoryless_one_and_the_dead_band_holds_drawn_finer() {
    let source = Solid { top: 6, percent: 5, wire: None };
    let near = pane(bricks(31.5, 20.2, 3.0));
    let first = select(&source, &near, None, CutOptions::default(), &CutState::default());
    let mut held = false;
    for factor in [1.02, 1.05, 1.1, 1.15, 1.2] {
        let back = pane(bricks(31.5, 20.2, 3.0 * factor));
        let cut = select(&source, &back, None, CutOptions::default(), &first.state());
        assert_eq!(partition_defects(&source, &cut.needed), (0, 0));
        let needed: BTreeSet<NodeKey> = cut.needed.iter().copied().collect();
        for &(l, k) in &cut.drawn {
            let covered = (l..=source.top).any(|m| needed.contains(&(m, ancestor(l, k, m))));
            assert!(covered, "drawn node {l} {k:?} is coarser than needed at {factor}");
        }
        held |= cut.needed != cut.drawn;
    }
    assert!(held, "backing off by up to 20 % the dead band holds nothing finer: the criterion is vacuous");
    let back = pane(bricks(31.5, 20.2, 3.0 * 1.1));
    let raw = select(
        &source,
        &back,
        None,
        CutOptions { hysteresis: false, ..CutOptions::default() },
        &first.state(),
    );
    assert_eq!(raw.needed, raw.drawn, "control: with no dead band needed is the drawn cut");
}

#[test]
fn lt9_appearance_degrades_before_geometry_and_caps_world_bytes() {
    struct DualSource {
        top: u8,
    }
    impl CutSource for DualSource {
        fn top_level(&self) -> u8 {
            self.top
        }
        fn roots(&self) -> Vec<ChunkKey> {
            vec![ChunkKey::new(0, 0, -1)]
        }
        fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
            if key.z != -1 {
                return NodeInfo { empty: true, error: 0, cost: 0 };
            }
            let geom = self.geom_error(level, key);
            let app = self.app_error(level, key);
            NodeInfo { empty: false, error: geom.max(app), cost: 1 }
        }
        fn geom_error(&self, level: u8, key: ChunkKey) -> u64 {
            if key.z != -1 {
                return 0;
            }
            // Level 1 holds small geometry error (<= 0.76 px at d >= 32 m, no L0 needed for geometry);
            // coarser levels >= 2 exceed 1 px and must split down to at least L1.
            match level {
                0 => 0,
                1 => Q as u64 / 10, // 0.01 m
                _ => (1u64 << level) * Q as u64 / 4,
            }
        }
        fn app_error(&self, level: u8, key: ChunkKey) -> u64 {
            if key.z != -1 {
                return 0;
            }
            // Level 1 appearance error sits in (1 px, 2 px] at d = 32 m: needs L0 at 1 px, fits L1 at 2 px.
            match level {
                0 => 0,
                1 => Q as u64 / 5, // 0.02 m -> ~1.51 px at d = 32 m
                _ => (1u64 << level) * Q as u64 / 4,
            }
        }
    }

    let source = DualSource { top: 4 };
    let eye = bricks(1.5, 1.5, 10.0); // 32.0 m above z = 0 ground slab
    let view = pane(eye);
    let view_2px = View { tau_milli: 2000, ..view };
    let full = select(&source, &view, None, CutOptions::default(), &CutState::default());
    let at_2px = select(&source, &view_2px, None, CutOptions::default(), &CutState::default());
    assert!(full.cost > at_2px.cost, "1 px cut {} must refine beyond 2 px cut {}", full.cost, at_2px.cost);
    let budget = Budget { cost: (full.cost + at_2px.cost) / 2 };

    let app_cut = select_with_app(
        &source,
        &view,
        2000,
        1000,
        Some(budget),
        CutOptions::default(),
        &CutState::default(),
    );
    assert!(app_cut.cut.limited, "budget must trigger first-order τ_app degrade");
    assert!(app_cut.cut.cost <= budget.cost, "cost {} > budget {}", app_cut.cut.cost, budget.cost);
    assert!(
        app_cut.cut.tau_eff_milli <= 1000,
        "geometry tau_eff {} mpx must stay <= 1000 mpx while τ_app degrades first",
        app_cut.cut.tau_eff_milli
    );
    assert!(
        app_cut.tau_app_eff_milli > 1000 && app_cut.tau_app_eff_milli <= 2000,
        "appearance tau_app_eff {} mpx must sit in (1000, 2000] mpx",
        app_cut.tau_app_eff_milli
    );

    // Control: unified selection (`error = max(geom, app)`) without τ_app separation raises
    // geometry `tau_eff` above 1.0 px on the exact same budget.
    let unified = select(&source, &view, Some(budget), CutOptions::default(), &CutState::default());
    assert!(
        unified.tau_eff_milli > 1000,
        "control: unified selection must raise tau_eff above 1000 mpx (got {})",
        unified.tau_eff_milli
    );
}

#[test]
fn select_hysteresis_and_split_source_errors_match_contract() {
    let source = Solid { top: 4, percent: 25, wire: None };
    let near = pane(bricks(16.0, 16.0, 12.0));
    let far = pane(bricks(16.0, 16.0, 60.0));
    // Initial frame: empty prev state triggers single-pass cut (needed == drawn).
    let first = select(&source, &near, None, CutOptions::default(), &CutState::default());
    assert_eq!(first.drawn, first.needed);
    // Moving steadily without entering hysteresis dead band keeps fast-path equivalence.
    let same = select(&source, &near, None, CutOptions::default(), &first.state());
    assert_eq!(same.drawn, same.needed);
    // Pulling back slightly puts previously drawn nodes into the hysteresis dead band so
    // `drawn` stays finer than memoryless `needed` while `SplitSource::errors` preserves lookup parity.
    let hover = select(&source, &far, None, CutOptions::default(), &first.state());
    let raw_far =
        select(&source, &far, None, CutOptions { hysteresis: false, balance: true }, &first.state());
    assert_eq!(hover.needed, raw_far.drawn);
    let split = SplitSource { inner: &source, tau_geom_milli: 1000, tau_app_milli: 2000 };
    for &(l, k) in &hover.drawn {
        assert_eq!(split.errors(l, k), (split.info(l, k), split.geom_error(l, k), split.app_error(l, k)));
    }
    // Verify SplitSource scales `errors().0` identically to `info()` when `app_error != geom_error`.
    struct DualErr;
    impl CutSource for DualErr {
        fn top_level(&self) -> u8 {
            1
        }
        fn roots(&self) -> Vec<ChunkKey> {
            vec![ChunkKey::new(0, 0, 0)]
        }
        fn info(&self, _: u8, _: ChunkKey) -> NodeInfo {
            NodeInfo { empty: false, error: 2000, cost: 1 }
        }
        fn geom_error(&self, _: u8, _: ChunkKey) -> u64 {
            500
        }
        fn app_error(&self, _: u8, _: ChunkKey) -> u64 {
            2000
        }
    }
    let dual = SplitSource { inner: &DualErr, tau_geom_milli: 1000, tau_app_milli: 2000 };
    let e = dual.errors(1, ChunkKey::new(0, 0, 0));
    assert_eq!(
        e,
        (
            dual.info(1, ChunkKey::new(0, 0, 0)),
            dual.geom_error(1, ChunkKey::new(0, 0, 0)),
            dual.app_error(1, ChunkKey::new(0, 0, 0))
        )
    );
    assert_eq!(e.0.error, 1000);
}

cav_validate::case! {
    test: validation_lt1_hover_chatter,
    name: "world.lt1_hover_chatter",
    subsystem: "world",
    slice: "S25",
    reference: Exact,
    against: "LT-1b level changes during 400-step +/-10% hover across switch distance (control: hysteresis off chatters)",
    unit: Count,
    tolerance: 0.0,
    measure: {
        let source = Solid { top: 5, percent: 5, wire: None };
        let probe = ChunkKey::new(15, 10, 0);
        let switch = (0..500)
            .map(|i| 20.0 + f64::from(i) * 2.0)
            .find(|&h| {
                let c = select(&source, &pane(bricks(15.5, 10.5, h)), None, CutOptions { hysteresis: false, balance: true }, &CutState::default());
                level_of(&c.drawn.into_iter().collect(), probe, 5) != Some(0)
            })
            .expect("switch");
        let mut state = CutState::default();
        let mut last = None;
        let mut changes = 0u64;
        for step in 0..400u32 {
            let h = switch * (1.0 - 0.1 * (std::f64::consts::TAU * f64::from(step) / 40.0).cos());
            let c = select(&source, &pane(bricks(15.5, 10.5, h)), None, CutOptions::default(), &state);
            let lvl = level_of(&c.drawn.iter().copied().collect(), probe, 5);
            if last.is_some_and(|p| p != lvl) {
                changes += 1;
            }
            last = Some(lvl);
            state = c.state();
        }
        cav_validate::Measured::Error(changes as f64)
    },
}

#[test]
fn greedy_budget_u64_max_does_not_oom() {
    let source = Solid { top: 2, percent: 25, wire: None };
    let view = pane(bricks(1.0, 1.0, 1.0));
    let (drawn, cost) = greedy(&source, &view, view.tau_milli, Budget { cost: u64::MAX });
    assert!(cost > 0 && !drawn.is_empty());
}

cav_validate::case! {
    test: validation_lt2_start_isotropy,
    name: "world.lt2_start_isotropy",
    subsystem: "world",
    slice: "S25",
    reference: ClosedForm,
    against: "LT-2 relative spread (max/min - 1) of Euclidean cut level start distance across 100 directions (control: cubes 0.75)",
    unit: Relative,
    tolerance: 0.15,
    measure: {
        let source = Solid { top: 9, percent: 25, wire: None };
        let centre = 256.0;
        let view = pane(bricks(centre, centre, centre));
        let mut worst = 0.0f64;
        for k in 1..=3u8 {
            let mut rng = Rng::new(3);
            let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
            for _ in 0..100 {
                let dir = rng.direction();
                let mut t = 1.0;
                let found = loop {
                    let p = [centre + dir.x * t, centre + dir.y * t, centre + dir.z * t];
                    let brick = ChunkKey::new(p[0].floor() as i64, p[1].floor() as i64, p[2].floor() as i64);
                    let mut l = source.top;
                    let level = loop {
                        let key = ancestor(0, brick, l);
                        if l == 0 || !view.exceeds(source.info(l, key).error, view.distance_squared(l, key), view.tau_milli) {
                            break l;
                        }
                        l -= 1;
                    };
                    if level >= k {
                        break t;
                    }
                    t *= 1.01;
                };
                lo = lo.min(found);
                hi = hi.max(found);
            }
            worst = worst.max(hi / lo - 1.0);
        }
        cav_validate::Measured::Error(worst)
    },
}
