//! The CPU light held to its criteria (TASK-S21-09; T3, T4, T5, T8, T14 of
//! `docs/research/emissive-light.md` §8). Written before the first run:
//!
//! - **The scene is the tree.** The leaves a scene makes of a field sum, by colour, to the tree's
//!   summary of each chunk (fluxes, moments, reach). *Control:* a field with one lamp recoloured
//!   differs.
//! - **T8, the cut.** On random scenes (80 lamps, an eighth of them Volume cells, in a box of 192³
//!   cells), at 1000 random points and each of the six normals, the light with the cut at
//!   `ε = 5 %` differs from the sum of every face by the same leaf evaluator by at most **5 % of
//!   the normal-incidence irradiance of the flux** (`Σ Φ / π d²`, per colour: the quantity the
//!   gate bounds); the cut is exercised (it used groups at 20 % of the points at least). Two equal
//!   lamps at opposite corners of a chunk, seen from `3 s`, `4 s` and `8 s` (`s` the chunk's side)
//!   in 100 directions each: that bound **and** at most **5 % of the sum itself** where the sum is
//!   at least a fifth of the normal-incidence value (the note's wording; below that the sum is a
//!   graze and a ratio of it says nothing). *Controls:* the fit rule `0.1 (s/d)²` at the same `ε`
//!   exceeds 5 % of the sum on the two-corner scene; the gate without the plane rule is at least
//!   three times worse than with it for points in the plane of a cluster of lamps (the claim of
//!   the module's documentation, measured); the cap raises `ε` to fit and the bound holds at the
//!   `ε` it reports, where the cap off uses more nodes.
//! - **T3, a closed room.** An 8 m room of 0.25 m cells with a one-cell lamp at its centre: the
//!   irradiance at the centre of every wall cell (32 × 32 on each of six walls, a 1024th of a cell
//!   in front of it, normal into the room) times the cell's area, summed, is the lamp's flux
//!   `6 π a²` within **0.5 %** in each colour. *Control:* a sum without one wall is 16.6 % short.
//! - **T4, colours add.** Lamp A alone, lamp B alone and both (the dark one stays as a solid
//!   block, so it still shadows), at 200 points with occluders about: every face of the ambient
//!   cube of "both" equals the sum of the two runs to **1e-12** relative with the cut at
//!   `ε = 0`; for a pure red and a pure blue lamp in one chunk with the cut at `5 %` as well (the
//!   colours are cut separately), and for lamps in two chunks; for shared colours in one chunk with
//!   the cut at `5 %` the merged group is within 5 % of the normal-incidence irradiance of the sum
//!   (a node of two lamps is not two nodes). *Control:* combining by the per-channel `max` is off
//!   by more than 10 % somewhere.
//! - **T5, shadows.** A 1×1 voxel pillar between a one-cell lamp and a floor: along the row of
//!   floor points through the pillar's middle, the points at which the light falls below half of
//!   what it is without the pillar are within **2 cells** (one volume cell) of the geometric
//!   shadow of the pillar from the lamp's centre, in centre and in width. Behind a one-voxel wall,
//!   25 points two voxels from it get under **2 %** of what they get without it. In a half-plane
//!   penumbra over a bar of 16 lamps the RMS error of the shadowed light against one ray for
//!   every face is at most **5 %** of the bar's unshadowed light. *Controls:* the unshadowed
//!   light fails the wall (it is the unobstructed value); one ray a group (`strata = 1`) exceeds
//!   the penumbra bound.
//! - **T14, determinism.** The ambient cubes of 300 points with occluders about are the same bits
//!   on 1, 2 and 6 threads, and equal to the points one at a time. *Control:* a sum whose order
//!   follows the thread count differs between thread counts.

use std::collections::{BTreeMap, BTreeSet};

use cav_core::voxel::emitter::{Emission, Lobe};
use cav_core::voxel::ray::Occupancy;
use cav_core::voxel::world::{Brick, ChunkKey, WorldGrid};

use super::*;
use crate::world::emitters::{EmittingCell, chunk_of};

/// SplitMix64.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub(super) fn between(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo) as u64) as i64
    }
}

pub(super) const PITCH: f64 = 0.25;

/// Glowing cells and plain solid ones.
#[derive(Clone, Default)]
pub(super) struct TestField {
    pub(super) emit: BTreeMap<[i64; 3], Emission>,
    pub(super) block: BTreeSet<[i64; 3]>,
}

impl TestField {
    pub(super) fn lamp(&mut self, cell: [i64; 3], rgb: [f64; 3], volume: bool) {
        self.emit.insert(cell, Emission::from_linear_rgb(rgb, volume).unwrap());
    }

    pub(super) fn is_solid(&self, cell: [i64; 3]) -> bool {
        self.block.contains(&cell) || self.emit.contains_key(&cell)
    }

    pub(super) fn fill(&mut self, lo: [i64; 3], hi: [i64; 3]) {
        for x in lo[0]..hi[0] {
            for y in lo[1]..hi[1] {
                for z in lo[2]..hi[2] {
                    self.block.insert([x, y, z]);
                }
            }
        }
    }
}

impl EmitterField for TestField {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        Ok(self
            .emit
            .iter()
            .filter(|(c, _)| (0..3).all(|a| lo[a] <= c[a] && c[a] < lo[a] + 32))
            .map(|(&cell, &emission)| EmittingCell { cell, emission })
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.is_solid(cell))
    }
}

/// A field with its tree and its occupancy.
pub(super) struct Built {
    pub(super) field: TestField,
    pub(super) tree: EmitterTree,
    pub(super) occupancy: Occupancy,
}

pub(super) fn build(field: TestField) -> Built {
    let chunks: Vec<ChunkKey> =
        field.emit.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    let tree = EmitterTree::build(&field, &chunks, 4, 1).unwrap();
    let mut bricks: BTreeMap<ChunkKey, Brick> = BTreeMap::new();
    for &c in field.block.iter().chain(field.emit.keys()) {
        let key = chunk_of(c);
        let b = bricks.entry(key).or_insert_with(|| Brick::empty(0, key));
        b.set([0, 1, 2].map(|a| c[a].rem_euclid(32) as u32));
    }
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    Built { field, tree, occupancy: Occupancy::new(grid, bricks.into_values()) }
}

impl Built {
    pub(super) fn scene(&self, params: LightParams) -> LightScene<'_> {
        LightScene::new(&self.field, &self.tree, Some(&self.occupancy), params).unwrap()
    }
}

pub(super) fn params() -> LightParams {
    LightParams::new(PITCH, [0.0; 3])
}

/// The centre of a cell, metres.
fn centre(cell: [i64; 3]) -> [f64; 3] {
    cell.map(|c| (c as f64 + 0.5) * PITCH)
}

fn axis(i: usize) -> [f64; 3] {
    Lobe::FACES[i].normal().map(|v| v as f64)
}

// --- The scene is the tree ---------------------------------------------------------------------

pub(super) fn random_lamps(seed: u64, count: usize, span: i64) -> TestField {
    let mut rng = Rng(seed);
    let mut field = TestField::default();
    for _ in 0..count {
        let cell = [0, 1, 2].map(|_| rng.between(1, span));
        let rgb = [0, 1, 2].map(|_| rng.below(4000) as f64 / 1000.0);
        field.lamp(cell, rgb, rng.below(8) == 0);
    }
    field
}

#[test]
fn the_scenes_leaves_are_the_trees_summaries() {
    let b = build(random_lamps(11, 60, 150));
    let scene = b.scene(params());
    let mut chunks = 0;
    for (node, summary) in b.tree.level(0) {
        for c in 0..3 {
            let mine = scene.chunk_summary(node.key, c).unwrap();
            for l in 0..7 {
                assert_eq!(mine.flux[l][c], summary.flux[l][c], "flux of lobe {l}, colour {c}");
            }
            assert_eq!(mine.first[c], summary.first[c]);
            assert_eq!(mine.second[c], summary.second[c]);
            assert_eq!(mine.channel_bounds[c], summary.channel_bounds[c]);
        }
        chunks += 1;
    }
    assert!(chunks >= 8);
    // Control: a field with one lamp recoloured is not the tree's.
    let mut other = b.field.clone();
    let (&cell, &e) = other.emit.iter().next().unwrap();
    let mut rgb = e.face_flux.map(|f| f as f64 / 65536.0);
    rgb[0] += 1.0;
    other.emit.insert(cell, Emission::from_linear_rgb(rgb, e.volume).unwrap());
    let moved = LightScene::new(&other, &b.tree, Some(&b.occupancy), params()).unwrap();
    let differs = b.tree.level(0).any(|(node, _)| {
        moved.chunk_summary(node.key, 0).unwrap().flux != scene.chunk_summary(node.key, 0).unwrap().flux
    });
    assert!(differs, "a recoloured lamp must change the red flux");
}

// --- T8: the cut ---------------------------------------------------------------------------------

/// A random point in air (not inside any cell of the field) within `0 .. span` cells.
fn air_point(b: &Built, rng: &mut Rng, span: i64) -> [f64; 3] {
    loop {
        let p = [0, 1, 2].map(|_| rng.unit() * span as f64 * PITCH);
        let cell = p.map(|v| (v / PITCH).floor() as i64);
        if !b.field.is_solid(cell) {
            return p;
        }
    }
}

/// Worst `|cut − brute| / normal-incidence` over the colours.
fn cut_error(scene: &LightScene<'_>, p: [f64; 3], n: [f64; 3]) -> (f64, Stats) {
    let (cut, stats) = scene.irradiance(p, n);
    let all = scene.brute_force(p, n, false);
    let norm = scene.normal_incidence(p);
    let worst = (0..3)
        .map(|c| if norm[c] > 0.0 { (cut[c] - all[c]).abs() / norm[c] } else { 0.0 })
        .fold(0.0, f64::max);
    (worst, stats)
}

#[test]
fn the_cut_is_within_the_gate_of_every_face() {
    let b = build(random_lamps(5, 80, 190));
    let scene = b.scene(LightParams { shadows: false, ..params() });
    let mut rng = Rng(99);
    let mut worst = 0.0f64;
    let mut used = 0;
    for i in 0..1000 {
        let p = air_point(&b, &mut rng, 190);
        let (e, stats) = cut_error(&scene, p, axis(i % 6));
        worst = worst.max(e);
        used += usize::from(stats.nodes > 0);
    }
    assert!(worst <= 0.05, "worst error {worst} of the normal-incidence irradiance");
    assert!(used >= 200, "the cut used a group at only {used} of 1000 points");
}

/// Two equal lamps at opposite corners of chunk (0, 0, 0), seen from `ratio · s` in 100
/// directions: the worst error as a fraction of the normal-incidence irradiance, the worst as a
/// fraction of the sum (where the sum is at least a fifth of the normal-incidence value), and the
/// groups used.
fn two_corners(rule: CutRule) -> (f64, f64, u32) {
    let mut field = TestField::default();
    field.lamp([1, 1, 1], [1.0, 1.0, 1.0], false);
    field.lamp([30, 30, 30], [1.0, 1.0, 1.0], false);
    let b = build(field);
    let scene = b.scene(LightParams { shadows: false, rule, ..params() });
    let s = 32.0 * PITCH;
    let middle = [0.5 * s; 3];
    let (mut of_normal, mut of_sum, mut used) = (0.0f64, 0.0f64, 0);
    for ratio in [3.0, 4.0, 8.0] {
        for i in 0..100 {
            let z = 1.0 - 2.0 * (f64::from(i) + 0.5) / 100.0;
            let r = (1.0 - z * z).sqrt();
            let a = 2.399_963_229_728_653 * f64::from(i);
            let p = [0, 1, 2].map(|k| middle[k] + ratio * s * [r * a.cos(), r * a.sin(), z][k]);
            for k in 0..6 {
                let (cut, stats) = scene.irradiance(p, axis(k));
                let all = scene.brute_force(p, axis(k), false);
                let norm = scene.normal_incidence(p);
                of_normal = of_normal.max((cut[0] - all[0]).abs() / norm[0]);
                if all[0] >= 0.2 * norm[0] {
                    of_sum = of_sum.max((cut[0] - all[0]).abs() / all[0]);
                }
                used += stats.nodes;
            }
        }
    }
    (of_normal, of_sum, used)
}

#[test]
fn two_equal_lamps_at_opposite_corners_stay_within_the_gate_and_the_fit_rule_does_not() {
    let (normal, sum, used) = two_corners(CutRule::Gate);
    assert!(normal <= 0.05 && sum <= 0.05, "the gate: {normal} of normal incidence, {sum} of the sum");
    assert!(used > 0, "the gate never used the node: the test is vacuous");
    let (_, fit_sum, fit_used) = two_corners(CutRule::Fit);
    assert!(fit_used > 0);
    assert!(fit_sum > 0.05, "the fit rule only reaches {fit_sum} of the sum");
}

#[test]
fn a_group_at_the_points_own_height_needs_the_plane_rule() {
    // Lamps all over chunk (0, 0, 0) and points 3 to 10 sides away in the plane through its middle.
    let mut field = TestField::default();
    let mut rng = Rng(3);
    for _ in 0..60 {
        field.lamp([rng.between(0, 32), rng.between(0, 32), rng.between(0, 32)], [1.0, 1.0, 1.0], false);
    }
    let b = build(field);
    let run = |rule| {
        let scene = b.scene(LightParams { shadows: false, rule, ..params() });
        let mut rng = Rng(8);
        let (mut worst, mut nodes) = (0.0f64, 0);
        for _ in 0..200 {
            let ratio = 3.0 + rng.unit() * 7.0;
            let a = rng.unit() * std::f64::consts::TAU;
            let p = [4.0 + ratio * 8.0 * a.cos(), 4.0 + ratio * 8.0 * a.sin(), 4.0];
            for k in 0..6 {
                let (e, stats) = cut_error(&scene, p, axis(k));
                worst = worst.max(e);
                nodes += stats.nodes;
            }
        }
        (worst, nodes)
    };
    let (with, with_nodes) = run(CutRule::Gate);
    let (without, without_nodes) = run(CutRule::GateOnly);
    assert!(with <= 0.05, "the gate with the plane rule: {with}");
    assert!(without >= 3.0 * with, "without the plane rule {without}, with {with}");
    // Its price: it uses more, smaller groups.
    assert!(with_nodes > without_nodes, "{with_nodes} groups against {without_nodes}");
}

#[test]
fn a_cap_raises_epsilon_and_the_bound_holds_at_the_epsilon_it_reports() {
    let b = build(random_lamps(21, 120, 190));
    let free = b.scene(LightParams { shadows: false, max_nodes: usize::MAX, ..params() });
    let capped = b.scene(LightParams { shadows: false, max_nodes: 6, ..params() });
    let mut rng = Rng(4);
    let mut raised = 0;
    let mut fewer = 0;
    for i in 0..200 {
        let p = air_point(&b, &mut rng, 190);
        let n = axis(i % 6);
        let (_, free_stats) = free.irradiance(p, n);
        let (cut, stats) = capped.irradiance(p, n);
        let all = capped.brute_force(p, n, false);
        let norm = capped.normal_incidence(p);
        for c in 0..3 {
            assert!(
                (cut[c] - all[c]).abs() <= stats.epsilon * norm[c] + 1e-12,
                "colour {c}: error {} against ε {} × {}",
                (cut[c] - all[c]).abs(),
                stats.epsilon,
                norm[c]
            );
        }
        assert!(!stats.over_cap || stats.epsilon > 1e6);
        raised += usize::from(stats.epsilon > 0.05);
        fewer += usize::from(stats.nodes < free_stats.nodes);
        assert!(stats.nodes <= 3 * 6 || stats.over_cap, "{} nodes over three colours", stats.nodes);
    }
    // Control: the cap off keeps ε and uses more nodes; the cap on raised ε somewhere and cut nodes.
    assert!(raised > 0 && fewer > 0, "raised {raised}, fewer {fewer}");
    assert_eq!(free.params().epsilon, 0.05);
}

// --- T3: a closed room -----------------------------------------------------------------------

/// A room of 32³ cells (8 m) with walls two cells thick and a one-cell lamp at its centre.
fn room() -> Built {
    let mut field = TestField::default();
    field.fill([-2, -2, -2], [34, 34, 0]);
    field.fill([-2, -2, 32], [34, 34, 34]);
    field.fill([-2, -2, 0], [34, 0, 32]);
    field.fill([-2, 32, 0], [34, 34, 32]);
    field.fill([-2, 0, 0], [0, 32, 32]);
    field.fill([32, 0, 0], [34, 32, 32]);
    field.lamp([16, 16, 16], [1.0, 1.0, 1.0], false);
    build(field)
}

#[test]
fn a_closed_rooms_walls_sum_to_the_lamps_flux() {
    let b = room();
    let scene = b.scene(params());
    let flux = 6.0 * std::f64::consts::PI * PITCH * PITCH;
    let mut per_wall = [0.0; 6];
    let nudge = PITCH / 1024.0;
    for (w, lobe) in Lobe::FACES.iter().enumerate() {
        let out = lobe.normal().map(|v| v as f64); // the wall's outward normal
        let a = lobe.index() / 2;
        let (u, v) = ((a + 1) % 3, (a + 2) % 3);
        for i in 0..32 {
            for j in 0..32 {
                let mut p = [0.0; 3];
                p[a] = if out[a] > 0.0 { 8.0 } else { 0.0 } - out[a] * nudge;
                p[u] = (f64::from(i) + 0.5) * PITCH;
                p[v] = (f64::from(j) + 0.5) * PITCH;
                let (e, _) = scene.irradiance(p, out.map(|x| -x));
                assert!((e[0] - e[1]).abs() < 1e-12 * e[0].max(1.0), "white light has three equal colours");
                per_wall[w] += e[0] * PITCH * PITCH;
            }
        }
    }
    let total: f64 = per_wall.iter().sum();
    assert!((total / flux - 1.0).abs() <= 0.005, "the walls receive {} of the flux", total / flux);
    // Control: leave a wall out.
    for (w, wall) in per_wall.iter().enumerate() {
        let short = (total - wall) / flux;
        assert!(
            (1.0 - short - 1.0 / 6.0).abs() < 0.01 && 1.0 - short > 0.15,
            "wall {w} left out: {}",
            1.0 - short
        );
    }
}

// --- T4: colours add ---------------------------------------------------------------------------

/// A world of occluders (blocks) with two lamps; `on` says which of them glow (the dark one stays
/// as a block, so it still shadows).
fn two_lamps(a: [f64; 3], b_rgb: [f64; 3], on: [bool; 2], b_cell: [i64; 3]) -> Built {
    let mut field = TestField::default();
    let mut rng = Rng(77);
    for _ in 0..12 {
        let lo = [rng.between(5, 55), rng.between(5, 55), rng.between(5, 40)];
        field.fill(lo, [lo[0] + 3, lo[1] + 3, lo[2] + 2]);
    }
    for (i, (cell, rgb)) in [([8, 10, 12], a), (b_cell, b_rgb)].into_iter().enumerate() {
        if on[i] {
            field.lamp(cell, rgb, false);
        } else {
            field.block.insert(cell);
        }
    }
    build(field)
}

fn cubes(b: &Built, eps: f64, points: &[[f64; 3]]) -> Vec<[[f64; 3]; 6]> {
    let scene = b.scene(LightParams { epsilon: eps, ..params() });
    points.iter().map(|&p| scene.ambient_cube(p).faces).collect()
}

fn t4_points(n: usize) -> Vec<[f64; 3]> {
    let mut rng = Rng(5);
    let probe = two_lamps([1.0; 3], [1.0; 3], [true, true], FAR);
    (0..n).map(|_| air_point(&probe, &mut rng, 60)).collect()
}

/// Largest relative difference of `both` from `a + b`, over faces and colours with light.
fn additivity(a: &[[[f64; 3]; 6]], b: &[[[f64; 3]; 6]], both: &[[[f64; 3]; 6]]) -> f64 {
    let mut worst = 0.0f64;
    for k in 0..both.len() {
        for f in 0..6 {
            for c in 0..3 {
                let sum = a[k][f][c] + b[k][f][c];
                if sum > 1e-15 {
                    worst = worst.max((both[k][f][c] - sum).abs() / sum);
                } else {
                    assert!(both[k][f][c].abs() < 1e-15);
                }
            }
        }
    }
    worst
}

/// The second lamp, far from the first (another chunk) and near it (the same chunk).
const FAR: [i64; 3] = [50, 44, 30];
const NEAR: [i64; 3] = [20, 14, 16];

#[test]
fn colours_add_in_the_implementation() {
    let pts = t4_points(200);
    // (colours of A and B, ε, where B is, bound on the difference as a fraction of the sum or, for
    // the last, of the normal-incidence irradiance)
    type Run = ([f64; 3], [f64; 3], f64, [i64; 3], &'static str);
    let exact: [Run; 3] = [
        ([1.0, 0.5, 0.2], [0.2, 0.5, 1.0], 0.0, FAR, "shared colours, leaf by leaf"),
        ([2.0, 0.0, 0.0], [0.0, 0.0, 3.0], 0.05, NEAR, "pure red and pure blue, with the cut, one chunk"),
        ([1.0, 0.5, 0.2], [0.2, 0.5, 1.0], 0.05, FAR, "shared colours, with the cut, two chunks"),
    ];
    for (a, bb, eps, at, what) in exact {
        let only_a = cubes(&two_lamps(a, bb, [true, false], at), eps, &pts);
        let only_b = cubes(&two_lamps(a, bb, [false, true], at), eps, &pts);
        let both = cubes(&two_lamps(a, bb, [true, true], at), eps, &pts);
        let worst = additivity(&only_a, &only_b, &both);
        assert!(worst <= 1e-12, "{what}: {worst}");
        // The test lights something (not vacuous).
        let lit = both.iter().flatten().flatten().filter(|&&v| v > 0.0).count();
        assert!(lit > 1000, "{what}: only {lit} lit values");
        if what.starts_with("shared colours, leaf") {
            // Control: the per-channel `max` of the two runs is not their sum.
            let mut off = 0.0f64;
            for k in 0..both.len() {
                for f in 0..6 {
                    for c in 0..3 {
                        let m = only_a[k][f][c].max(only_b[k][f][c]);
                        let sum = only_a[k][f][c] + only_b[k][f][c];
                        if sum > 1e-12 {
                            off = off.max((m - sum).abs() / sum);
                        }
                    }
                }
            }
            assert!(off > 0.1, "max-combining is only {off} off the sum");
        }
    }
    // Shared colours in one chunk with the cut at 5 %: the merged group is not the sum of two, but
    // by no more than the gate's share of the normal-incidence irradiance.
    let (a, bb) = ([1.0, 0.5, 0.2], [0.2, 0.5, 1.0]);
    let (wa, wb, wboth) = (
        two_lamps(a, bb, [true, false], NEAR),
        two_lamps(a, bb, [false, true], NEAR),
        two_lamps(a, bb, [true, true], NEAR),
    );
    let scene = wboth.scene(params());
    let mut rng = Rng(12);
    let pts: Vec<[f64; 3]> = (0..200).map(|_| air_point(&wboth, &mut rng, 300)).collect();
    let (ca, cb, cboth) = (cubes(&wa, 0.05, &pts), cubes(&wb, 0.05, &pts), cubes(&wboth, 0.05, &pts));
    let mut worst = 0.0f64;
    let mut merged = 0;
    for (k, &p) in pts.iter().enumerate() {
        let norm = scene.normal_incidence(p);
        merged += usize::from(scene.ambient_cube(p).stats.nodes > 0);
        for f in 0..6 {
            for c in 0..3 {
                worst = worst.max((cboth[k][f][c] - ca[k][f][c] - cb[k][f][c]).abs() / norm[c]);
            }
        }
    }
    assert!(
        worst <= 0.05,
        "shared colours, one chunk, with the cut: {worst} of the normal-incidence irradiance"
    );
    assert!(merged > 20, "the merged group was used at only {merged} points");
}

// --- T5: shadows -------------------------------------------------------------------------------

/// The row of points above the floor's surface at `y` cells, `x` from `lo` to `hi` cells.
fn floor_row(y: f64, lo: i64, hi: i64) -> Vec<[f64; 3]> {
    (lo..hi).map(|x| [(x as f64 + 0.5) * PITCH, y * PITCH, 0.5 * PITCH]).collect()
}

fn floor_with(pillar: bool) -> Built {
    let mut field = TestField::default();
    field.fill([-40, -40, -2], [40, 40, 0]);
    field.lamp([0, 0, 20], [1.0, 1.0, 1.0], false);
    if pillar {
        field.fill([3, 0, 0], [4, 1, 12]);
    }
    build(field)
}

#[test]
fn a_pillars_shadow_is_where_the_geometry_puts_it() {
    let with = floor_with(true);
    let without = floor_with(false);
    let (a, b) = (with.scene(params()), without.scene(params()));
    let row = floor_row(0.5, -10, 20);
    let ratio: Vec<f64> = row
        .iter()
        .map(|&p| a.irradiance(p, [0.0, 0.0, 1.0]).0[0] / b.irradiance(p, [0.0, 0.0, 1.0]).0[0])
        .collect();
    let dark: Vec<i64> = (-10..20).zip(&ratio).filter(|(_, r)| **r < 0.5).map(|(x, _)| x).collect();
    assert!(!dark.is_empty(), "no shadow at all");
    let (lo, hi) = (*dark.first().unwrap() as f64, *dark.last().unwrap() as f64 + 1.0);
    // The geometric shadow of the pillar's box [3,4] × [0,1] × [0,12] from the lamp's centre
    // (0.5, 0.5, 20.5), on the plane z = 0.5, along y = 0.5: x from the pillar's foot to the
    // far end its top throws.
    let from = |x: f64, h: f64| 0.5 + (x - 0.5) * (20.5 - 0.5) / (20.5 - h);
    let (geo_lo, geo_hi) = (from(3.0, 0.5), from(4.0, 12.0));
    let (centre_m, width_m) = (0.5 * (lo + hi), hi - lo);
    let (centre_g, width_g) = (0.5 * (geo_lo + geo_hi), geo_hi - geo_lo);
    assert!((centre_m - centre_g).abs() <= 2.0, "centre {centre_m} against {centre_g}");
    assert!((width_m - width_g).abs() <= 2.0, "width {width_m} against {width_g}");
    // The points the pillar does not shadow are not darkened at all.
    assert!((ratio[0] - 1.0).abs() < 1e-12 && (ratio[ratio.len() - 1] - 1.0).abs() < 0.02);
}

fn wall_between(wall: bool) -> Built {
    let mut field = TestField::default();
    field.lamp([0, 0, 10], [1.0, 1.0, 1.0], false);
    if wall {
        field.fill([10, -30, -30], [11, 30, 50]);
    }
    build(field)
}

#[test]
fn a_one_voxel_wall_does_not_leak() {
    let with = wall_between(true);
    let without = wall_between(false);
    let (a, b, unshadowed) = (
        with.scene(params()),
        without.scene(params()),
        with.scene(LightParams { shadows: false, ..params() }),
    );
    let mut worst = 0.0f64;
    let mut worst_unshadowed = 1.0f64;
    for iy in -2..=2 {
        for iz in -2..=2 {
            let p = centre([13, 2 * iy, 10 + 2 * iz]);
            for n in [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] {
                let open = b.irradiance(p, n).0[0];
                // A point at the lamp's height has no light on a face that looks along the horizon.
                if open == 0.0 {
                    continue;
                }
                worst = worst.max(a.irradiance(p, n).0[0] / open);
                worst_unshadowed = worst_unshadowed.min(unshadowed.irradiance(p, n).0[0] / open);
            }
        }
    }
    assert!(worst < 0.02, "light behind the wall: {worst} of the unobstructed value");
    // Control: without shadows the light is the unobstructed value.
    assert!(worst_unshadowed > 0.5, "the unshadowed control is only {worst_unshadowed} of it");
}

fn bar_with_half_plane() -> Built {
    let mut field = TestField::default();
    for j in 0..16 {
        field.lamp([j, 0, 80], [1.0, 1.0, 1.0], false);
    }
    field.fill([8, -10, 60], [60, 12, 61]);
    build(field)
}

/// RMS over the penumbra points of `|shadowed − per-face reference| / unshadowed`, and how many
/// points were in the penumbra.
fn penumbra_rms(b: &Built, strata: usize) -> (f64, usize) {
    let scene = b.scene(LightParams { strata, ..params() });
    let mut sum = 0.0;
    let mut count = 0usize;
    let mut grouped = 0usize;
    for x in -20..40 {
        let p = [(x as f64 + 0.5) * PITCH, 6.0 * PITCH, 0.5 * PITCH];
        let n = [0.0, 0.0, 1.0];
        let open = scene.brute_force(p, n, false)[0];
        let truth = scene.brute_force(p, n, true)[0];
        if truth > 0.02 * open && truth < 0.98 * open {
            let (got, stats) = scene.irradiance(p, n);
            sum += ((got[0] - truth) / open).powi(2);
            count += 1;
            grouped += usize::from(stats.nodes > 0);
        }
    }
    assert!(grouped >= 15, "groups at only {grouped} of {count} penumbra points: the test is vacuous");
    ((sum / count.max(1) as f64).sqrt(), count)
}

#[test]
fn adaptive_rays_hold_the_penumbra_and_one_ray_a_group_does_not() {
    let b = bar_with_half_plane();
    let (adaptive, n) = penumbra_rms(&b, STRATA);
    assert!(n >= 10, "only {n} points in the penumbra");
    assert!(adaptive <= 0.05, "adaptive: RMS {adaptive} of the unshadowed light");
    let (single, _) = penumbra_rms(&b, 1);
    assert!(single > 0.05, "one ray a group: RMS {single}");
}

// --- T14: determinism --------------------------------------------------------------------------

#[test]
fn the_light_is_the_same_bits_on_any_thread_count() {
    let b = two_lamps([1.0, 0.5, 0.2], [0.2, 0.5, 1.0], [true, true], FAR);
    let scene = b.scene(params());
    let pts = t4_points(300);
    let bits = |v: &[AmbientCube]| -> Vec<u64> {
        v.iter().flat_map(|c| c.faces.iter().flatten().map(|x| x.to_bits())).collect()
    };
    let one = bits(&scene.ambient_cubes(&pts, 1));
    let singly: Vec<AmbientCube> = pts.iter().map(|&p| scene.ambient_cube(p)).collect();
    assert_eq!(one, bits(&singly));
    for threads in [2, 6] {
        assert_eq!(one, bits(&scene.ambient_cubes(&pts, threads)), "on {threads} threads");
    }
    // Control: a float sum made in per-thread partial sums, added in the order of the threads,
    // differs between thread counts on the same numbers.
    let values: Vec<f64> = singly.iter().flat_map(|c| c.faces.iter().flatten().copied()).collect();
    let partial = |t: usize| -> u64 {
        let per = values.len().div_ceil(t);
        values.chunks(per).map(|c| c.iter().sum::<f64>()).sum::<f64>().to_bits()
    };
    assert!(partial(1) != partial(2) || partial(2) != partial(6), "the control sum never differed");
}

// --- Lobes in different places (review of PR 413, IMPORTANT 1) ---------------------------------

/// Lamps of one chunk that each show one face only (the other five covered by blocks): four show
/// `+x` at cell `x = 4`, four show `−x` at `x = 27`. Their `+x` and `−x` lobes sit 23 cells apart
/// while their flux-weighted centroid is midway, so a node that put every lobe at that centroid
/// would put each 11 cells from where it is.
fn corridor() -> Built {
    let mut field = TestField::default();
    let walls = |field: &mut TestField, cell: [i64; 3], open: usize| {
        for (i, lobe) in Lobe::FACES.iter().enumerate() {
            if i != open {
                let n = lobe.normal();
                field.block.insert([0, 1, 2].map(|a| cell[a] + n[a]));
            }
        }
    };
    for (y, z) in [(8, 8), (11, 8), (8, 11), (11, 11)] {
        field.lamp([4, y, z], [1.0, 1.0, 1.0], false);
        walls(&mut field, [4, y, z], Lobe::PosX.index());
        field.lamp([27, y, z], [1.0, 1.0, 1.0], false);
        walls(&mut field, [27, y, z], Lobe::NegX.index());
    }
    build(field)
}

/// The worst cut error, as a fraction of the normal-incidence irradiance, over the six normals at
/// 200 points 20 to 300 cells from the corridor's middle on every side, and the groups used.
fn corridor_error(b: &Built, epsilon: f64) -> (f64, u32) {
    let scene = b.scene(LightParams { shadows: false, epsilon, max_nodes: usize::MAX, ..params() });
    let middle = [16.0, 10.0, 10.0].map(|c| c * PITCH);
    let (mut worst, mut used) = (0.0f64, 0);
    for i in 0..200 {
        let z = 1.0 - 2.0 * (f64::from(i) + 0.5) / 200.0;
        let r = (1.0 - z * z).sqrt();
        let a = 2.399_963_229_728_653 * f64::from(i);
        let dist = (20.0 + 280.0 * f64::from(i) / 199.0) * PITCH;
        let p = [0, 1, 2].map(|k| middle[k] + dist * [r * a.cos(), r * a.sin(), z][k]);
        for k in 0..6 {
            let (e, stats) = cut_error(&scene, p, axis(k));
            worst = worst.max(e);
            used += stats.nodes;
        }
    }
    (worst, used)
}

#[test]
fn lobes_that_sit_in_different_places_are_cut_where_they_are() {
    // Criterion, written before the run: the cut's error stays within 5 % of the normal-incidence
    // irradiance at ε = 5 % and within ε itself at ε = 1 % (the gate bounds it by ε), and the cut
    // is exercised. With every lobe placed at the group's centroid the review measured 7.6 % at
    // ε = 5 %: this test goes red on that behaviour.
    let b = corridor();
    let (at5, used5) = corridor_error(&b, 0.05);
    let (at1, used1) = corridor_error(&b, 0.01);
    println!("corridor: worst {at5} at ε = 5 %, {at1} at ε = 1 % ({used5}, {used1} groups)");
    assert!(used5 > 0 && used1 > 0, "the cut never used a group: the test is vacuous");
    assert!(at5 <= 0.05, "ε = 5 %: {at5} of the normal-incidence irradiance");
    assert!(at1 <= 0.01, "ε = 1 %: {at1} of the normal-incidence irradiance");
}

// --- The far guard (review of PR 413, MINOR 1) -------------------------------------------------

#[test]
fn a_group_is_not_used_where_the_leaf_rule_is_not_yet_a_point() {
    // Criterion, written before the run: one lamp (a group of zero spread, which the gate would
    // let stand for its faces at any distance) seen from 4.5 to 7.5 cells, at ε = 0.02 %, is cut
    // within ε of the normal-incidence irradiance of the sum of its faces by the leaf evaluator.
    // Within 8 cells the leaf rule has 2 × 2 points a face, which the one point of a group is not:
    // a point there is a percent out. *Control:* `FAR_OVER_SIDE = 0` fails this (run by hand).
    let mut field = TestField::default();
    field.lamp([16, 16, 16], [1.0, 1.0, 1.0], false);
    let b = build(field);
    let scene = b.scene(LightParams { shadows: false, epsilon: 0.0002, ..params() });
    let mut worst = 0.0f64;
    for i in 0..60 {
        let z = 1.0 - 2.0 * (f64::from(i) + 0.5) / 60.0;
        let r = (1.0 - z * z).sqrt();
        let a = 2.399_963_229_728_653 * f64::from(i);
        let dist = (4.5 + 3.0 * f64::from(i) / 59.0) * PITCH;
        let p = [0, 1, 2].map(|k| centre([16, 16, 16])[k] + dist * [r * a.cos(), r * a.sin(), z][k]);
        for k in 0..6 {
            let (e, _) = cut_error(&scene, p, axis(k));
            worst = worst.max(e);
        }
    }
    assert!(worst <= 0.0002, "worst {worst} of the normal-incidence irradiance at ε = 0.02 %");
}

// --- S21-12: T7 flux conservation, coarse unloaded emitters, E_MIN cut-off rule ----------------

#[test]
fn t7_flux_conservation_and_any_cover_fails_conservation() {
    let mut field = TestField::default();
    field.lamp([2, 3, 4], [1.0, 0.5, 0.25], false);
    field.lamp([35, 3, 4], [0.5, 1.0, 0.5], false);
    field.lamp([67, 5, 6], [0.25, 0.25, 1.0], true);
    let b = build(field);
    let mut level0_flux = [0u128; 3];
    for (_, sum) in b.tree.level(0) {
        for (c, slot) in level0_flux.iter_mut().enumerate() {
            *slot += sum.channel_flux(c).unwrap();
        }
    }
    let top = b.tree.levels() - 1;
    let mut top_flux = [0u128; 3];
    for (_, sum) in b.tree.level(top) {
        for (c, slot) in top_flux.iter_mut().enumerate() {
            *slot += sum.channel_flux(c).unwrap();
        }
    }
    assert_eq!(level0_flux, top_flux, "flux must be exactly conserved to the root");
    for l in 0..=top {
        let k = l as u32 + u32::from(cav_core::voxel::world::CHUNK_DEPTH);
        let face_area = (1u64 << (2 * k)) as f64;
        let vol_six = 6.0 * (1u64 << (3 * k)) as f64;
        let mut power = [0.0f64; 3];
        for (node, _) in b.tree.level(l) {
            for lobe in Lobe::FACES {
                let g = b.tree.coarse_glow(node, lobe);
                for c in 0..3 {
                    power[c] += g[c] * face_area;
                }
            }
        }
        let iso = b.tree.level(l).fold([0.0f64; 3], |mut acc, (node, _)| {
            let g = b.tree.coarse_glow(node, Lobe::Isotropic);
            for c in 0..3 {
                acc[c] += g[c] * vol_six;
            }
            acc
        });
        for c in 0..3 {
            let expected = (level0_flux[c] as f64) * UNIT;
            let got = power[c] + iso[c];
            assert!(
                (got - expected).abs() <= 1e-9 * expected.max(1.0),
                "level {l} ch {c}: power {got} vs {expected}"
            );
        }
    }
    let k1 = 1u32 + u32::from(cav_core::voxel::world::CHUNK_DEPTH);
    let area1 = (1u64 << (2 * k1)) as f64;
    let area0 = (1u64 << (2 * u32::from(cav_core::voxel::world::CHUNK_DEPTH))) as f64;
    let mut any_power = 0.0f64;
    for (node, _) in b.tree.level(1) {
        for lobe in Lobe::FACES {
            any_power += b.tree.coarse_glow_any_cover(node, lobe)[0] * area1;
        }
    }
    let exact_surface_red = b
        .tree
        .level(0)
        .flat_map(|(n, _)| Lobe::FACES.map(|l| b.tree.coarse_glow(n, l)[0] * area0))
        .sum::<f64>();
    assert!(
        any_power > 1.4 * exact_surface_red,
        "control: any-cover coarse power {any_power} must exceed 1.4x {exact_surface_red}"
    );
}

#[test]
fn t8_coarse_unloaded_emitters_light_scene_and_transition_within_gate() {
    let mut field = TestField::default();
    let near_chunk = ChunkKey::new(0, 0, 0);
    let far_chunk = ChunkKey::new(3, 0, 0);
    field.lamp([4, 16, 16], [0.5, 0.5, 0.5], false);
    for dy in 0..2 {
        for dz in 0..2 {
            field.lamp([98, 15 + dy, 15 + dz], [2.0, 1.5, 1.0], false);
        }
    }
    let b = build(field);
    let full = b.scene(LightParams { shadows: false, ..params() });
    let partial = LightScene::new_with_loaded(
        &b.field,
        &b.tree,
        Some(&b.occupancy),
        LightParams { shadows: false, ..params() },
        &|k| k != far_chunk,
    )
    .unwrap();
    let pts = [[12.0, 4.0, 4.0], [16.0, 8.0, 8.0], [10.0, 12.0, 4.0]];
    for p in pts {
        let loaded = full.irradiance(p, [-1.0, 0.0, 0.0]).0;
        let unloaded = partial.irradiance(p, [-1.0, 0.0, 0.0]).0;
        let norm = full.normal_incidence(p);
        for c in 0..3 {
            assert!(unloaded[c] > 0.0, "unloaded far chunk must still light {p:?}");
            assert!(
                (loaded[c] - unloaded[c]).abs() <= 0.05 * norm[c] + 1e-12,
                "transition delta {} exceeded 5% of norm {}",
                (loaded[c] - unloaded[c]).abs(),
                norm[c]
            );
        }
    }
    let partial_sh =
        LightScene::new_with_loaded(&b.field, &b.tree, Some(&b.occupancy), params(), &|k| k == near_chunk)
            .unwrap();
    assert!(partial_sh.irradiance(pts[0], [-1.0, 0.0, 0.0]).0[0] > 0.0);

    // Volume (`lobe == 6`) pure unloaded summary node must still pass its own cell via clear_point.
    let mut vol_field = TestField::default();
    let vol_chunk = ChunkKey::new(2, 0, 0);
    vol_field.lamp([68, 16, 16], [1.0, 1.0, 1.0], true);
    let vb = build(vol_field);
    let vol_unloaded =
        LightScene::new_with_loaded(&vb.field, &vb.tree, Some(&vb.occupancy), params(), &|k| k != vol_chunk)
            .unwrap();
    assert!(
        vol_unloaded.irradiance([10.0, 4.125, 4.125], [1.0, 0.0, 0.0]).0[0] > 0.0,
        "volume unloaded node must not self-occlude in clear_point"
    );

    let empty_tree = EmitterTree::from_chunks(Vec::new(), 4).unwrap();
    let no_fallback = LightScene::new(&TestField::default(), &empty_tree, None, params()).unwrap();
    assert_eq!(no_fallback.irradiance(pts[0], [-1.0, 0.0, 0.0]).0, [0.0; 3]);
}

#[test]
fn cut_off_radius_follows_e_min_for_display_step() {
    use cav_core::voxel::light::{E_MIN, cut_off_radius};
    assert!((E_MIN - std::f64::consts::PI / 1024.0).abs() < 1e-15);
    assert_eq!(cut_off_radius(0.0), 0.0);
    assert_eq!(cut_off_radius(-5.0), 0.0);
    let r100 = cut_off_radius(100.0 * 0.0625);
    assert!((r100 - 45.135_166_68).abs() < 1e-4, "got {r100}");
    let r4 = cut_off_radius(4.0 * 0.0625);
    assert!((r4 - 9.027_033_33).abs() < 1e-4, "got {r4}");
}

#[test]
fn build_flat_light_with_resident_matches_cold_world_build() {
    use crate::world::{PieceKind, PieceSpec, World, WorldSpec};
    use cav_core::voxel::world::{ChunkCells, ChunkKey};

    let mut stone = crate::MaterialSpec::plain("stone", 2400.0, "#888888");
    stone.glow = None;
    let mut lamp = crate::MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
    lamp.glow =
        Some(crate::GlowSpec { colour: "#ffb84d".into(), radiance: 0.03, mode: crate::GlowMode::Surface });
    let world_spec = WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![stone, lamp],
        pieces: vec![
            PieceSpec {
                label: "wall".into(),
                material: 0,
                kind: PieceKind::Box { centre: [1.0, 0.0, 0.0], size: [1.0, 3.0, 3.0] },
            },
            PieceSpec {
                label: "lamp".into(),
                material: 1,
                kind: PieceKind::Box { centre: [-1.0, 0.0, 0.0], size: [1.0, 1.0, 1.0] },
            },
        ],
        stream: Default::default(),
        read: Default::default(),
        lod: Default::default(),
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let world = World::new(&world_spec);
    let mut resident = std::collections::BTreeMap::new();
    for key in [ChunkKey::new(0, 0, 0), ChunkKey::new(-1, 0, 0), ChunkKey::new(-1, -1, -1)] {
        if let Some(chunk) = world.chunk(key).unwrap() {
            resident.insert(key, std::sync::Arc::new(ChunkCells::of(&chunk)));
        }
    }
    let light_params = LightParams::new(world.grid.pitch, world.grid.origin.to_array());
    let cold = world.build_flat_light(light_params, None).unwrap().expect("non-empty light");
    let warm = world.build_flat_light(light_params, Some(&resident)).unwrap().expect("non-empty light");
    assert_eq!(cold.pitch, warm.pitch);
    assert_eq!(cold.epsilon, warm.epsilon);
    assert_eq!(cold.max_nodes, warm.max_nodes);
    assert_eq!(cold.roots, warm.roots);
    assert_eq!(cold.nodes, warm.nodes);
    assert_eq!(cold.faces, warm.faces);
    assert_eq!(cold.fault, warm.fault);
}
