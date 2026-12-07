//! The CPU cut simulator and the measures of the LOD transitions' **before** state
//! (`TASK-S25-55`, `docs/research/lod-transitions.md` §6, §10; results in `docs/slices/S25.md`
//! §7.50 and `docs/slices/S25/TASK-S25-55-report.md`).
//!
//! What it is for: the criteria `LT-1` (once on approach and hover), `LT-2` (order of the levels),
//! `LT-7` (changes per node), `LT-10` (error at the switch) and the cost counts of §10.4 are
//! measured here on **today's clipmap** ([`crate::world::clipmap::levels`], the real code, not a
//! copy) and on two **reference rules** that are not the engine's and are not built into it: the
//! raw distance rule and the distance rule with a 25 % dead band (`τ_c = 0.8`, §10.3). A criterion
//! is a function of a rule; the engine's tests (`tests/lod_transitions_before.rs`) say which rule
//! must fail it (the control) and which passes. Nothing here draws, and nothing here is used by
//! the application.
//!
//! Units: metres in the world's frame unless a name says bricks (the brick of level 0 is a
//! chunk, `32 · pitch` metres a side); pixels are those of a 1080-row pane at
//! [`crate::FOV_Y_DEGREES`]; times are frames.

use std::collections::HashSet;

use cav_core::Vec3;
use cav_core::voxel::Aabb;
use cav_core::voxel::world::{ChunkKey, Piece, Terrain, WorldGrid, brick_of_pieces};

use super::clipmap::{self, Level, MAX_RING, levels};
use super::swap_log::{SwapLog, SwapTally};

/// The coarsest level the audits' cuts use (their roots).
const TOP: u8 = 9;

/// A small deterministic generator (SplitMix64), so that every number here is a function of its
/// seed on every platform.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// A generator from `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A unit vector, uniform on the sphere.
    pub fn direction(&mut self) -> Vec3 {
        let z = 2.0 * self.unit() - 1.0;
        let a = std::f64::consts::TAU * self.unit();
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * a.cos(), r * a.sin(), z)
    }
}

/// The distance, in bricks of level 0, at which level `k` (1 and up) begins on an axis in
/// today's build: the start of the seams' band of level `k − 1`, [`clipmap::seam_band`] of
/// [`MAX_RING`] bricks. Level `k + 1` begins twice as far.
#[must_use]
pub fn switch_bricks(k: u8) -> f64 {
    let d0 = clipmap::seam_band(MAX_RING).map_or(0.5 * MAX_RING as f64, |b| b.0);
    d0 * f64::from(1u32 << (k - 1))
}

/// A rule that gives a point's level from the camera's distance to it alone (the reference rules'
/// point form; today's snapped boxes are not one, they depend on the camera's place).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointRule {
    /// Level `k` from the distance at which it begins ([`switch_bricks`]), no memory.
    Raw,
    /// As `Raw`, but a point coarsens only when the coarser level's error is `margin` of the
    /// switch: the distance reaches `switch / margin` (`margin` 0.8: 25 % further).
    Hysteresis {
        /// `τ_c / τ`, 0 to 1.
        margin: f64,
    },
}

/// The state of a point under a [`PointRule`].
#[derive(Clone, Copy, Debug)]
pub struct PointState {
    rule: PointRule,
    level: u8,
}

/// The levels the point rules distinguish (0 to this).
pub const POINT_LEVELS: u8 = 6;

impl PointState {
    /// A point under `rule`, its level to be set by the first [`Self::step`].
    #[must_use]
    pub fn new(rule: PointRule) -> Self {
        Self { rule, level: u8::MAX }
    }

    /// The point's level when the camera is `bricks` bricks of level 0 from it.
    pub fn step(&mut self, bricks: f64) -> u8 {
        let raw = (1..POINT_LEVELS).take_while(|&k| bricks >= switch_bricks(k)).count() as u8;
        match self.rule {
            PointRule::Raw => self.level = raw,
            PointRule::Hysteresis { margin } => {
                if self.level == u8::MAX {
                    self.level = raw;
                }
                while self.level + 1 < POINT_LEVELS && bricks >= switch_bricks(self.level + 1) / margin {
                    self.level += 1;
                }
                while self.level > 0 && bricks < switch_bricks(self.level) {
                    self.level -= 1;
                }
            }
        }
        self.level
    }
}

/// What a chain of rules is asked of in [`approaches`] and [`hover`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// Today's clipmap: the level of the box that draws the point ([`level_today`]).
    Today,
    /// A [`PointRule`]: a function of the distance alone (the idealised rule; it cannot show a
    /// spread over directions, which is why it is no evidence for `LT-2`).
    Point(PointRule),
    /// The level of the node of [`ReferenceCut`] (raw, no dead band) that holds the point: the
    /// Euclidean rule applied to real octree node boxes, as a drawn cut would.
    Cut,
}

/// The level that draws `p` under `levels` (the clipmap levels around a camera), or `count` if
/// none does (beyond the coarsest box).
#[must_use]
pub fn level_today(grid: &WorldGrid, levels: &[Level], p: Vec3) -> u8 {
    for lv in levels {
        let side = grid.brick_side(lv.level);
        let key = |v: f64, o: f64| ((v - o) / side).floor() as i64;
        if lv.contains(ChunkKey::new(
            key(p.x, grid.origin.x),
            key(p.y, grid.origin.y),
            key(p.z, grid.origin.z),
        )) {
            return lv.level;
        }
    }
    levels.len() as u8
}

/// The result of [`approaches`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApproachResult {
    /// Approaches made.
    pub approaches: u32,
    /// Those whose backward excursion (distance over its running minimum) stays under 25 %.
    pub small_excursion: u32,
    /// Approaches on which the point's level rose again at least once.
    pub rises: u32,
    /// Of the `small_excursion` ones, those on which it rose again: what `LT-1 (a)` counts.
    pub rises_small_excursion: u32,
}

/// `LT-1 (a)`: `count` straight approaches to a random point from 900 bricks to 1, the camera
/// swaying across the line with an amplitude `sway` of the remaining distance (slow: a period of
/// `2π / 0.05` bricks), on a grid of pitch `pitch`; how many make the point's level rise again.
/// Distances inside are in **bricks of level 0** (`pitch · 32` metres each); the camera's world
/// position is that times the brick side.
#[must_use]
pub fn approaches(rule: Rule, sway: f64, count: u32, pitch: f64, seed: u64) -> ApproachResult {
    let grid = WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch, supersample: 1 };
    let side = grid.chunk_side();
    let mut rng = Rng::new(seed);
    let mut out = ApproachResult::default();
    for _ in 0..count {
        let dir = rng.direction();
        let p = Vec3::new(64.0 * rng.unit(), 64.0 * rng.unit(), 64.0 * rng.unit());
        let tau = std::f64::consts::TAU;
        let phase = Vec3::new(tau * rng.unit(), tau * rng.unit(), tau * rng.unit());
        let mut state = match rule {
            Rule::Point(r) => Some(PointState::new(r)),
            Rule::Today => None,
            Rule::Cut => unreachable!("Rule::Cut is for start_distances only"),
        };
        let (mut previous, mut rose) = (None::<u8>, false);
        let (mut min_dist, mut excursion) = (f64::INFINITY, 0.0f64);
        let mut s = 900.0;
        while s > 1.0 {
            let swing =
                Vec3::new((0.05 * s + phase.x).sin(), (0.05 * s + phase.y).sin(), (0.05 * s + phase.z).sin())
                    * (sway * s);
            let camera = p - dir * s + swing;
            let bricks = (p - camera).length();
            min_dist = min_dist.min(bricks);
            excursion = excursion.max(bricks / min_dist - 1.0);
            let level = match &mut state {
                Some(state) => state.step(bricks),
                None => level_today(&grid, &levels(&grid, camera * side, MAX_RING, 6), p * side),
            };
            if previous.is_some_and(|before| level > before) {
                rose = true;
            }
            previous = Some(level);
            s -= 0.37;
        }
        out.approaches += 1;
        out.rises += u32::from(rose);
        if excursion < 0.25 {
            out.small_excursion += 1;
            out.rises_small_excursion += u32::from(rose);
        }
    }
    out
}

/// `LT-1 (b)`: the camera sways `±10 %` of the distance across the distance at which level `k`
/// begins for 400 steps; how many times the point's level changes. For [`Rule::Today`] the
/// distance is where the box of level `k` begins along the +x axis from a camera at a random
/// place (the switch is not a function of distance alone there). Distances are in bricks of level
/// 0, as in [`approaches`].
#[must_use]
pub fn hover(rule: Rule, k: u8, pitch: f64, seed: u64) -> u32 {
    let grid = WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch, supersample: 1 };
    let side = grid.chunk_side();
    let mut rng = Rng::new(seed);
    let p = Vec3::new(1000.0 + 64.0 * rng.unit(), 64.0 * rng.unit(), 64.0 * rng.unit());
    let at = |distance: f64| p - Vec3::new(distance, 0.0, 0.0);
    let switch = match rule {
        Rule::Point(_) => switch_bricks(k),
        Rule::Cut => unreachable!("Rule::Cut is for start_distances only"),
        Rule::Today => {
            // Where the box of level k begins along the axis, found by bisection.
            let begins =
                |d: f64| level_today(&grid, &levels(&grid, at(d) * side, MAX_RING, 6), p * side) >= k;
            let (mut lo, mut hi) = (1.0, 400.0 * f64::from(1u32 << k));
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if begins(mid) { hi = mid } else { lo = mid }
            }
            hi
        }
    };
    let mut state = match rule {
        Rule::Point(r) => Some(PointState::new(r)),
        Rule::Today => None,
        Rule::Cut => unreachable!("Rule::Cut is for start_distances only"),
    };
    // The camera has first come within the hover's reach: the point is where an approach left it.
    let near = |bricks: f64, state: &mut Option<PointState>| match state {
        Some(state) => state.step(bricks),
        None => level_today(&grid, &levels(&grid, at(bricks) * side, MAX_RING, 6), p * side),
    };
    let mut previous = Some(near(switch * 0.9, &mut state));
    let mut changes = 0;
    for t in 0..400 {
        let bricks = switch * (1.0 + 0.1 * (0.3 * f64::from(t)).sin());
        let level = match &mut state {
            Some(state) => state.step(bricks),
            None => level_today(&grid, &levels(&grid, at(bricks) * side, MAX_RING, 6), p * side),
        };
        if previous.is_some_and(|before| before != level) {
            changes += 1;
        }
        previous = Some(level);
    }
    changes
}

/// The result of [`start_distances`] for one level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartSpread {
    /// The level that begins.
    pub level: u8,
    /// The nearest start over the directions, bricks of level 0.
    pub nearest: f64,
    /// The farthest.
    pub farthest: f64,
}

impl StartSpread {
    /// `farthest / nearest`: `LT-2` wants at most 1.15.
    #[must_use]
    pub fn ratio(&self) -> f64 {
        self.farthest / self.nearest
    }
}

/// `LT-2`: from a camera at a random place, along `directions` rays (a Fibonacci sphere), the
/// distance at which a level at least `k` first draws the ray; the spread over the directions,
/// for each `k` in `1..=3`, over the worst of `cameras` random places. With [`Rule::Today`] the
/// level is that of the snapped boxes; with a point rule it is a function of the distance.
#[must_use]
pub fn start_distances(rule: Rule, directions: u32, cameras: u32, pitch: f64, seed: u64) -> Vec<StartSpread> {
    let grid = WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch, supersample: 1 };
    let side = grid.chunk_side();
    let reference =
        ReferenceCut::new(grid, Aabb::new(Vec3::new(-1e9, -1e9, -1e9), Vec3::new(1e9, 1e9, 1e9)), None);
    let mut rng = Rng::new(seed);
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let dirs: Vec<Vec3> = (0..directions)
        .map(|i| {
            let z = 1.0 - 2.0 * (f64::from(i) + 0.5) / f64::from(directions);
            let r = (1.0 - z * z).sqrt();
            Vec3::new(r * (golden * f64::from(i)).cos(), r * (golden * f64::from(i)).sin(), z)
        })
        .collect();
    (1..=3u8)
        .map(|k| {
            let mut worst = StartSpread { level: k, nearest: 1.0, farthest: 1.0 };
            for _ in 0..cameras {
                let camera = Vec3::new(64.0 * rng.unit(), 64.0 * rng.unit(), 64.0 * rng.unit());
                let lv = levels(&grid, camera * side, MAX_RING, 6);
                let (mut near, mut far) = (f64::INFINITY, 0.0f64);
                for d in &dirs {
                    let level_at = |t: f64| match rule {
                        Rule::Today => level_today(&grid, &lv, (camera + *d * t) * side),
                        Rule::Point(_) => PointState::new(PointRule::Raw).step(t),
                        Rule::Cut => reference.level_at(camera * side, (camera + *d * t) * side),
                    };
                    // The first step of 1 brick that is at least k, then bisected.
                    let mut t = 1.0;
                    while level_at(t) < k && t < 3000.0 {
                        t += 1.0;
                    }
                    let (mut lo, mut hi) = (t - 1.0, t);
                    for _ in 0..20 {
                        let mid = 0.5 * (lo + hi);
                        if level_at(mid) >= k { hi = mid } else { lo = mid }
                    }
                    near = near.min(hi);
                    far = far.max(hi);
                }
                if far / near > worst.farthest / worst.nearest
                    || worst.nearest == 1.0 && worst.farthest == 1.0
                {
                    worst = StartSpread { level: k, nearest: near, farthest: far };
                }
            }
            worst
        })
        .collect()
}

/// The items today's clipmap draws of the world inside `extent` around `centre` (metres), `n`
/// bricks a ring, as the renderer asks for them (before any streaming): every brick of every level
/// that level draws. With `matter`, only the bricks that hold matter (the renderer draws no other;
/// the `Some` lists are what its swap log would see); with `None`, every brick of the extent, air
/// included (the lists of the first measurement, kept as the control of the filter).
#[must_use]
pub fn drawn_today(
    grid: &WorldGrid,
    extent: &Aabb,
    centre: Vec3,
    n: i64,
    mut matter: Option<&mut Matter<'_>>,
) -> Vec<(u8, ChunkKey)> {
    let count = clipmap::level_count(grid, extent, centre, n);
    let mut out = Vec::new();
    for lv in levels(grid, centre, n, count) {
        let range = grid.bricks_of(lv.level, extent);
        out.extend(
            lv.keys(range)
                .map(|key| (lv.level, key))
                .filter(|&node| matter.as_deref_mut().is_none_or(|m| m.has(node))),
        );
    }
    out
}

/// Which bricks of a real world hold matter, by the engine's own voxeliser ([`brick_of_pieces`]):
/// the renderer uploads and draws only those, so a drawn list that is to count what the renderer
/// draws (and what its swap log sees) has to leave the others out. Cached per node, shared by every
/// flight that is given the same `Matter`.
pub struct Matter<'a> {
    pieces: Vec<Piece<'a>>,
    grid: WorldGrid,
    cache: std::collections::HashMap<(u8, ChunkKey), bool>,
}

impl<'a> Matter<'a> {
    /// The matter of `pieces` on `grid`.
    #[must_use]
    pub fn new(pieces: Vec<Piece<'a>>, grid: WorldGrid) -> Self {
        Self { pieces, grid, cache: std::collections::HashMap::new() }
    }

    /// Whether the brick `node` holds any matter (any-cover, as today's coarse levels do).
    pub fn has(&mut self, node: (u8, ChunkKey)) -> bool {
        if let Some(&hit) = self.cache.get(&node) {
            return hit;
        }
        let boxed = self.grid.brick_box(node.0, node.1);
        let got = self.pieces.iter().any(|p| p.solid.bounds().overlaps(&boxed))
            && brick_of_pieces(&self.pieces, &self.grid, node.0, node.1).is_some();
        self.cache.insert(node, got);
        got
    }
}

/// The nearest distance from `p` to `b`, metres.
fn distance_to(b: &Aabb, p: Vec3) -> f64 {
    let c = |v: f64, lo: f64, hi: f64| (lo - v).max(v - hi).max(0.0);
    Vec3::new(c(p.x, b.lo.x, b.hi.x), c(p.y, b.lo.y, b.hi.y), c(p.z, b.lo.z, b.hi.z)).length()
}

/// A **reference** cut of the octree of the world's bricks, not the engine's: a node of level `k`
/// is drawn when the camera is at least [`switch_bricks`]`(k)` bricks from its box (the nearest
/// point: a Euclidean shell, so no direction is favoured); else its eight children are tried. With
/// `margin` below 1 a node that was split last frame is drawn again only when the camera is
/// `switch / margin` away: the dead band of §10.3. No 2:1 balance, no budget.
#[derive(Debug)]
pub struct ReferenceCut {
    grid: WorldGrid,
    extent: Aabb,
    margin: Option<f64>,
    split: HashSet<(u8, ChunkKey)>,
}

impl ReferenceCut {
    /// A cut of the bricks of `extent` on `grid`; `margin` the dead band's `τ_c / τ` (`None`: the
    /// raw distance rule).
    #[must_use]
    pub fn new(grid: WorldGrid, extent: Aabb, margin: Option<f64>) -> Self {
        Self { grid, extent, margin, split: HashSet::new() }
    }

    /// The items drawn with the camera at `camera`, metres; with `matter`, only bricks that hold
    /// matter (a brick without any has nothing below it either).
    pub fn cut(&mut self, camera: Vec3, mut matter: Option<&mut Matter<'_>>) -> Vec<(u8, ChunkKey)> {
        let (lo, hi) = self.grid.bricks_of(TOP, &self.extent);
        let mut out = Vec::new();
        let mut split = HashSet::new();
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    self.select(
                        (TOP, ChunkKey::new(x, y, z)),
                        camera,
                        matter.as_deref_mut(),
                        &mut out,
                        &mut split,
                    );
                }
            }
        }
        self.split = split;
        out
    }

    /// The level of the node of the raw cut that holds the point `p` (metres), for a camera at
    /// `camera`: the first level down from the top whose box is far enough.
    #[must_use]
    pub fn level_at(&self, camera: Vec3, p: Vec3) -> u8 {
        let side = self.grid.brick_side(TOP);
        let key = |v: f64, o: f64| ((v - o) / side).floor() as i64;
        let mut node = (
            TOP,
            ChunkKey::new(
                key(p.x, self.grid.origin.x),
                key(p.y, self.grid.origin.y),
                key(p.z, self.grid.origin.z),
            ),
        );
        loop {
            let (level, k) = node;
            let need = if level == 0 { 0.0 } else { switch_bricks(level) * self.grid.chunk_side() };
            if level == 0 || distance_to(&self.grid.brick_box(level, k), camera) >= need {
                return level;
            }
            let child = |v: f64, o: f64| ((v - o) / self.grid.brick_side(level - 1)).floor() as i64;
            node = (
                level - 1,
                ChunkKey::new(
                    child(p.x, self.grid.origin.x),
                    child(p.y, self.grid.origin.y),
                    child(p.z, self.grid.origin.z),
                ),
            );
        }
    }

    fn select(
        &self,
        node: (u8, ChunkKey),
        camera: Vec3,
        mut matter: Option<&mut Matter<'_>>,
        out: &mut Vec<(u8, ChunkKey)>,
        split: &mut HashSet<(u8, ChunkKey)>,
    ) {
        let (level, key) = node;
        let boxed = self.grid.brick_box(level, key);
        if !boxed.overlaps(&self.extent) || matter.as_deref_mut().is_some_and(|m| !m.has(node)) {
            return;
        }
        let side = self.grid.chunk_side();
        let need = if level == 0 { 0.0 } else { switch_bricks(level) * side };
        let need = match self.margin {
            Some(m) if self.split.contains(&node) => need / m,
            _ => need,
        };
        if level == 0 || distance_to(&boxed, camera) >= need {
            out.push(node);
            return;
        }
        split.insert(node);
        for i in 0..8i64 {
            let child =
                ChunkKey::new(2 * key.x + (i & 1), 2 * key.y + ((i >> 1) & 1), 2 * key.z + ((i >> 2) & 1));
            self.select((level - 1, child), camera, matter.as_deref_mut(), out, split);
        }
    }
}

/// A camera path of 600 frames over the audit's extent (`LT-7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flight {
    /// Straight up from 2 m to 100 m over the middle.
    Climb,
    /// Straight down.
    Dive,
    /// Across the extent in x at 20 m.
    Sweep,
}

impl Flight {
    /// Every one.
    pub const ALL: [Self; 3] = [Self::Climb, Self::Dive, Self::Sweep];

    /// The camera at `frame` of 600, metres, with a lateral wobble of ±`wobble` metres of a
    /// period of 150 frames (the hand's tremor; 0 for a straight line).
    #[must_use]
    pub fn at(self, frame: u32, extent: &Aabb, wobble: f64) -> Vec3 {
        let f = f64::from(frame) / 599.0;
        let w = wobble * (std::f64::consts::TAU * f64::from(frame) / 150.0).sin();
        let mid = extent.centre();
        match self {
            Self::Climb => Vec3::new(mid.x + w, mid.y, 2.0 + 98.0 * f),
            Self::Dive => Vec3::new(mid.x + w, mid.y, 100.0 - 98.0 * f),
            Self::Sweep => Vec3::new(extent.lo.x + (extent.hi.x - extent.lo.x) * f, mid.y + w, 20.0),
        }
    }
}

/// What a flown rule left in the log (`LT-7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlightReport {
    /// The log's tallies.
    pub tally: SwapTally,
    /// **Chatter**: pairs of consecutive swaps of one region in opposite directions (a node
    /// refined and then made coarse again, or the reverse) whose camera distances to the region's
    /// box differ by less than 25 %. A rule with a dead band of 25 % has none; any other is the
    /// kind of change `LT-1` and `LT-7` forbid. The *region* of a swap is the coarser of the two
    /// nodes it swaps (a refinement's parent, a coarsening's node), so a refinement and its undoing
    /// name the same box.
    pub chatter: u64,
    /// The most items one frame drew (of the bricks the flight was given: those with matter if it
    /// had a [`Matter`], else every brick of the extent).
    pub most_items: usize,
}

/// Flies `flight` and counts what changes, under today's clipmap (`rule` `None`) or a reference
/// cut with `margin` (`Some(None)` raw, `Some(Some(m))` with a dead band). With `matter` the
/// drawn lists hold only bricks with matter, as the renderer's do.
#[must_use]
pub fn fly_cut(
    flight: Flight,
    grid: &WorldGrid,
    extent: &Aabb,
    wobble: f64,
    rule: Option<Option<f64>>,
    mut matter: Option<&mut Matter<'_>>,
) -> FlightReport {
    let mut log = SwapLog::new();
    let mut cameras = Vec::with_capacity(600);
    let mut reference = rule.map(|margin| ReferenceCut::new(*grid, *extent, margin));
    let mut most_items = 0;
    for frame in 0..600 {
        let camera = flight.at(frame, extent, wobble);
        cameras.push(camera);
        let drawn = match &mut reference {
            Some(cut) => cut.cut(camera, matter.as_deref_mut()),
            None => drawn_today(grid, extent, camera, MAX_RING, matter.as_deref_mut()),
        };
        most_items = most_items.max(drawn.len());
        log.observe(&drawn);
    }
    // The last swap of each region: (coarsening?, the camera's distance to the region's box).
    let mut last: std::collections::HashMap<(u8, ChunkKey), (bool, f64)> = std::collections::HashMap::new();
    let mut chatter = 0;
    for s in log.swaps() {
        let Some(from) = s.from else { continue };
        let coarsening = s.is_coarsening();
        let region = if coarsening { s.node } else { (from, clipmap::ancestor(s.node.0, s.node.1, from)) };
        let d = distance_to(&grid.brick_box(region.0, region.1), cameras[s.frame as usize]);
        match last.insert(region, (coarsening, d)) {
            // A refinement of the same region, in the same frame, is its other children.
            Some((was_coarsening, before)) if was_coarsening != coarsening => {
                let (refined, coarsened) = if coarsening { (before, d) } else { (d, before) };
                if coarsened < 1.25 * refined {
                    chatter += 1;
                }
            }
            _ => {}
        }
    }
    FlightReport { tally: log.tally(), chatter, most_items }
}

/// How far today's any-cover coarse matter stands above the true surface of a terrain, in cells
/// of the level: the mean and the largest error, and the number of columns measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoverError {
    /// The level.
    pub level: u8,
    /// Mean of (top of the occupied cells − true height) over the column samples, cells.
    pub mean: f64,
    /// Largest of the same, cells.
    pub max: f64,
    /// Column samples.
    pub samples: usize,
}

/// The error of [`brick_of_pieces`] (any-cover) at `level` on `terrain` over its middle 60 m
/// square, from the real voxeliser: each column's top is the highest occupied cell's top; the
/// true height is sampled 4 × 4 times across the column.
#[must_use]
pub fn any_cover_error(terrain: &Terrain, grid: &WorldGrid, level: u8) -> CoverError {
    let solid = *terrain;
    let pieces = [Piece { solid: &solid, material: 0 }];
    let side = grid.brick_side(level);
    let cell = side / 32.0;
    let (lo, hi) = (-30.0, 30.0);
    let z_lo = terrain.level - terrain.relief.abs() - side;
    let z_hi = terrain.level + terrain.relief.abs() + side;
    let (a, b) = grid.bricks_of(level, &Aabb::new(Vec3::new(lo, lo, z_lo), Vec3::new(hi, hi, z_hi)));
    let columns = ((b.x - a.x + 1) * 32) as usize;
    let rows = ((b.y - a.y + 1) * 32) as usize;
    let mut tops = vec![f64::NEG_INFINITY; columns * rows];
    for kz in a.z..=b.z {
        for ky in a.y..=b.y {
            for kx in a.x..=b.x {
                let Some(brick) = brick_of_pieces(&pieces, grid, level, ChunkKey::new(kx, ky, kz)) else {
                    continue;
                };
                let corner = grid.brick_box(level, ChunkKey::new(kx, ky, kz)).lo;
                for cy in 0..32u32 {
                    for cx in 0..32u32 {
                        for cz in (0..32u32).rev() {
                            if brick.get([cx, cy, cz]) {
                                let i = ((ky - a.y) as usize * 32 + cy as usize) * columns
                                    + (kx - a.x) as usize * 32
                                    + cx as usize;
                                tops[i] = tops[i].max(corner.z + f64::from(cz + 1) * cell);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    let origin = grid.brick_box(level, a).lo;
    let (mut sum, mut max, mut n) = (0.0, f64::NEG_INFINITY, 0usize);
    for row in 0..rows {
        for col in 0..columns {
            let top = tops[row * columns + col];
            if !top.is_finite() {
                continue;
            }
            for sy in 0..4 {
                for sx in 0..4 {
                    let x = origin.x + (col as f64 + (f64::from(sx) + 0.5) / 4.0) * cell;
                    let y = origin.y + (row as f64 + (f64::from(sy) + 0.5) / 4.0) * cell;
                    if !(lo..hi).contains(&x) || !(lo..hi).contains(&y) {
                        continue;
                    }
                    let e = (top - terrain.height(x, y)) / cell;
                    sum += e;
                    max = max.max(e);
                    n += 1;
                }
            }
        }
    }
    CoverError { level, mean: sum / n as f64, max, samples: n }
}

/// `s`: pixels per radian at the centre of a pane of `rows` pixels at the engine's field of view.
#[must_use]
pub fn pixels_per_radian(rows: f64) -> f64 {
    0.5 * rows / (0.5 * crate::FOV_Y_DEGREES.to_radians()).tan()
}

/// `κ`: how much finer than the centre's one pixel the pane's corner is, for a 16:9 pane
/// (`1 / cos² α` at the corner, §10.1).
#[must_use]
pub fn corner_factor() -> f64 {
    let half = (0.5 * crate::FOV_Y_DEGREES.to_radians()).tan();
    let corner = (half * half * (16.0 / 9.0f64).powi(2) + half * half).sqrt();
    1.0 + corner * corner
}

/// `ε = κ E s / d` in pixels: the screen-space size of an error `error` metres at a distance of
/// `distance` metres, in a 1080-row pane, at its corner.
#[must_use]
pub fn error_px(error: f64, distance: f64) -> f64 {
    corner_factor() * error * pixels_per_radian(1080.0) / distance
}

/// The error in pixels of today's switch from level `k − 1` to level `k` with any-cover matter of
/// error `error_cells` coarse cells (`LT-10`'s control): at the start of the seams' band, which is
/// where level `k` begins, [`switch_bricks`]`(k)` bricks of level 0 away.
#[must_use]
pub fn band_error_px(grid: &WorldGrid, k: u8, error_cells: f64) -> f64 {
    let cell = grid.brick_side(k) / 32.0;
    error_px(error_cells * cell, switch_bricks(k) * grid.chunk_side())
}

/// What a cut of the world costs on the GPU (§10.4, §10.7): bricks and vertices (one per surface
/// cell, the surface-nets count), and the bytes of both at [`Cost::BYTES_PER_VERTEX`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cost {
    /// Bricks drawn that hold a surface, by level.
    pub bricks_by_level: Vec<u32>,
    /// Surface cells of those bricks (an occupied cell with an empty neighbour in its brick), by
    /// level.
    pub vertices_by_level: Vec<u64>,
}

impl Cost {
    /// Bytes a vertex and its share of the index buffer take in the design (§5.6): 16 for the
    /// vertex, 12 for the indices (16-bit, two triangles).
    pub const BYTES_PER_VERTEX: u64 = 28;

    /// All bricks.
    #[must_use]
    pub fn bricks(&self) -> u64 {
        self.bricks_by_level.iter().map(|&b| u64::from(b)).sum()
    }

    /// All vertices.
    #[must_use]
    pub fn vertices(&self) -> u64 {
        self.vertices_by_level.iter().sum()
    }

    /// Bytes of vertices and indices.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.vertices() * Self::BYTES_PER_VERTEX
    }
}

/// The surface cells of a brick **seen from above**: occupied cells with an empty neighbour inside
/// the brick to the east, west, north, south or above. A cell whose only empty neighbour is below
/// (the underside of a slab, which the audits' cameras, above the ground, never see and which a
/// back-face cull drops) is not counted: the town's ground is a slab 1.25 m thick, whose underside
/// would otherwise double its count.
fn surface_cells(brick: &cav_core::voxel::world::Brick) -> u32 {
    let mut n = 0;
    for z in 0..32u32 {
        for y in 0..32u32 {
            for x in 0..32u32 {
                if !brick.get([x, y, z]) {
                    continue;
                }
                let empty_next = |axis: usize, up: bool| {
                    let mut c = [x, y, z];
                    if up {
                        c[axis] += 1;
                    } else if c[axis] == 0 {
                        return false;
                    } else {
                        c[axis] -= 1;
                    }
                    c[axis] < 32 && !brick.get(c)
                };
                if (0..3).any(|a| empty_next(a, true)) || empty_next(0, false) || empty_next(1, false) {
                    n += 1;
                }
            }
        }
    }
    n
}

/// The cost of the drawn cut of a **real** world's pieces under the rule of §10 (a node of level
/// `k` is drawn when the camera is at least `R_k = κ E_k s / τ` from its box), the bricks made by
/// the engine's own voxeliser ([`brick_of_pieces`], any-cover: the surface cells counted are
/// today's matter's, which the fraction field's surface nets count to within a layer).
///
/// `E_k = max(0.1 · cell_k, [k ≥ 1] · a_app · pitch, E_{k−1})` metres, `a_app = 1 / τ_app`: the
/// geometry term is 0.1 cell (a plane's 0.086 cell, §3 F), the appearance term the voxel of the
/// level-0 cubes at one pixel, halved at two (`§10.2`); the note's own model, so that these counts
/// and its ground-only table differ only by the world's real shape and its structure.
pub struct CostModel<'a> {
    pieces: Vec<Piece<'a>>,
    grid: WorldGrid,
    extent: Aabb,
    cache: std::collections::HashMap<(u8, ChunkKey), Option<u32>>,
}

impl<'a> CostModel<'a> {
    /// A model of the world of `pieces` on `grid`, over `extent`.
    #[must_use]
    pub fn new(pieces: Vec<Piece<'a>>, grid: WorldGrid, extent: Aabb) -> Self {
        Self { pieces, grid, extent, cache: std::collections::HashMap::new() }
    }

    /// `R_k`, metres, for a pane of 1080 rows.
    #[must_use]
    pub fn reach(&self, k: u8, tau: f64, tau_app: f64) -> f64 {
        if k == 0 {
            return 0.0;
        }
        let pitch = self.grid.pitch;
        let e =
            (1..=k).map(|j| (0.1 * pitch * f64::from(1u32 << j)).max(pitch / tau_app)).fold(0.0, f64::max);
        corner_factor() * e * pixels_per_radian(1080.0) / tau
    }

    fn surface(&mut self, node: (u8, ChunkKey)) -> Option<u32> {
        if let Some(hit) = self.cache.get(&node) {
            return *hit;
        }
        let got = brick_of_pieces(&self.pieces, &self.grid, node.0, node.1)
            .map(|b| surface_cells(&b))
            .filter(|&n| n > 0);
        self.cache.insert(node, got);
        got
    }

    /// The cost of the cut with the camera at `camera`, for the errors `tau` and `tau_app`
    /// (pixels).
    pub fn count(&mut self, camera: Vec3, tau: f64, tau_app: f64) -> Cost {
        let mut cost = Cost {
            bricks_by_level: vec![0; usize::from(TOP) + 1],
            vertices_by_level: vec![0; usize::from(TOP) + 1],
        };
        let (lo, hi) = self.grid.bricks_of(TOP, &self.extent);
        let mut stack: Vec<(u8, ChunkKey)> = Vec::new();
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    stack.push((TOP, ChunkKey::new(x, y, z)));
                }
            }
        }
        while let Some(node) = stack.pop() {
            let (level, key) = node;
            let boxed = self.grid.brick_box(level, key);
            if !boxed.overlaps(&self.extent) {
                continue;
            }
            // A brick with no matter in it has nothing below it either.
            let surface = self.surface(node);
            if surface.is_none() && !self.has_matter(node) {
                continue;
            }
            if level == 0 || distance_to(&boxed, camera) >= self.reach(level, tau, tau_app) {
                if let Some(n) = surface {
                    cost.bricks_by_level[usize::from(level)] += 1;
                    cost.vertices_by_level[usize::from(level)] += u64::from(n);
                }
                continue;
            }
            for i in 0..8i64 {
                stack.push((
                    level - 1,
                    ChunkKey::new(
                        2 * key.x + (i & 1),
                        2 * key.y + ((i >> 1) & 1),
                        2 * key.z + ((i >> 2) & 1),
                    ),
                ));
            }
        }
        cost
    }

    /// Whether any piece reaches the node's box (a brick all inside matter has no surface but has
    /// matter, and the cut must look below it).
    fn has_matter(&self, node: (u8, ChunkKey)) -> bool {
        let boxed = self.grid.brick_box(node.0, node.1);
        self.pieces.iter().any(|p| p.solid.bounds().overlaps(&boxed))
    }
}

/// A feature of the 3D structure scenes of `TASK-S25-62` (`docs/research/lod-transitions.md`
/// §11.4), by its thinnest part `thickness` (m) and its surface `area` (m²), from the note's
/// dimensions: the cost estimate of what the town's plaza gains. **An estimate** ([D]): the scenes
/// are not built yet; `TASK-S25-62` replaces it with a count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feature {
    /// Its name.
    pub name: &'static str,
    /// Thickness of its thinnest part, metres.
    pub thickness: f64,
    /// Surface area, square metres.
    pub area: f64,
}

/// The seven scenes' features (§11.4): areas from their dimensions, counting every face.
#[must_use]
pub fn structure_features() -> Vec<Feature> {
    vec![
        Feature { name: "bridge deck 20 x 8 x 1 m", thickness: 1.0, area: 2.0 * 160.0 + 2.0 * (20.0 + 8.0) },
        Feature { name: "bridge piers (2 of 2 x 2 x 3 m)", thickness: 2.0, area: 2.0 * 4.0 * 6.0 },
        Feature {
            name: "railing posts and rail (0.1 m)",
            thickness: 0.1,
            area: 40.0 * 0.4 + 2.0 * 20.0 * 0.4,
        },
        Feature { name: "tree trunk r 0.4 m, 4 m", thickness: 0.8, area: 10.0 },
        Feature { name: "tree branches r 0.1 m (10)", thickness: 0.2, area: 13.0 },
        Feature { name: "tree canopy clumps 0.6 m", thickness: 0.6, area: 270.0 },
        Feature { name: "arch ring 0.8 m, span 6 m", thickness: 0.8, area: 85.0 },
        Feature { name: "overhang slab 1.5 m", thickness: 1.5, area: 50.0 },
        Feature { name: "thin wall 0.3 m", thickness: 0.3, area: 60.0 },
        Feature { name: "pole 0.1 m", thickness: 0.1, area: 1.6 },
        Feature { name: "wire 0.1 m", thickness: 0.1, area: 2.0 },
    ]
}

/// Bricks and vertices the features take with the camera `distance` metres away: each is held at
/// the coarsest level whose cell is at most half its thickness (so that it is present), until the
/// camera is `κ t s / τ` away (where its loss is under `τ` pixels), but never finer than the
/// ground rule's level there; vertices are its area over the cell squared, bricks that over a
/// brick's face, at least one.
#[must_use]
pub fn structure_cost(
    model: &CostModel<'_>,
    features: &[Feature],
    distance: f64,
    tau: f64,
    tau_app: f64,
) -> (u64, u64) {
    let (mut bricks, mut vertices) = (0u64, 0u64);
    for f in features {
        let ground = (0..=TOP).rev().find(|&k| distance >= model.reach(k, tau, tau_app)).unwrap_or(0);
        let present = (0..=TOP)
            .rev()
            .find(|&k| model.grid.pitch * f64::from(1u32 << k) <= 0.5 * f.thickness)
            .unwrap_or(0);
        let held = distance < corner_factor() * f.thickness * pixels_per_radian(1080.0) / tau;
        let level = if held { ground.min(present) } else { ground };
        let cell = model.grid.pitch * f64::from(1u32 << level);
        vertices += (f.area / (cell * cell)).ceil() as u64;
        bricks += ((f.area / (32.0 * cell).powi(2)).ceil() as u64).max(1);
    }
    (bricks, vertices)
}

/// The surface cells of one brick counted two ways: `counted` as the cost model does (a neighbour
/// over a brick face is taken as matter), and `exact`, which looks at the neighbouring bricks'
/// cells over the side and top faces (the underside stays excluded). `exact − counted` is the
/// model's undercount where a surface crosses a brick boundary.
#[must_use]
pub fn surface_cells_exact(pieces: &[Piece<'_>], grid: &WorldGrid, level: u8, key: ChunkKey) -> (u32, u32) {
    let Some(brick) = brick_of_pieces(pieces, grid, level, key) else { return (0, 0) };
    let counted = surface_cells(&brick);
    let side = |dx: i64, dy: i64, dz: i64| {
        brick_of_pieces(pieces, grid, level, ChunkKey::new(key.x + dx, key.y + dy, key.z + dz))
    };
    let mut extra = 0;
    let faces: [((i64, i64, i64), usize, u32); 5] =
        [((1, 0, 0), 0, 31), ((-1, 0, 0), 0, 0), ((0, 1, 0), 1, 31), ((0, -1, 0), 1, 0), ((0, 0, 1), 2, 31)];
    for ((dx, dy, dz), axis, at) in faces {
        let other = side(dx, dy, dz);
        for u in 0..32u32 {
            for v in 0..32u32 {
                let mut c = [u, v, 0];
                let (a, b) = match axis {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                c[axis] = at;
                c[a] = u;
                c[b] = v;
                if !brick.get(c) {
                    continue;
                }
                // Already counted if it has an empty neighbour inside the brick.
                let inside = (0..3).any(|ax| {
                    let mut d = c;
                    d[ax] += 1;
                    d[ax] < 32 && !brick.get(d)
                }) || [0usize, 1].iter().any(|&ax| {
                    c[ax] > 0 && {
                        let mut d = c;
                        d[ax] -= 1;
                        !brick.get(d)
                    }
                });
                if inside {
                    continue;
                }
                let mut d = c;
                d[axis] = 31 - at;
                if other.as_ref().is_none_or(|o| !o.get(d)) {
                    extra += 1;
                }
            }
        }
    }
    (counted, counted + extra)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_random_generator_is_a_function_of_its_seed() {
        let mut a = Rng::new(5);
        let mut b = Rng::new(5);
        assert_eq!(a.unit().to_bits(), b.unit().to_bits());
        assert_ne!(Rng::new(6).unit().to_bits(), Rng::new(5).unit().to_bits());
        let d = Rng::new(1).direction();
        assert!((d.length() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_point_rules_agree_where_nothing_sways() {
        // A straight approach: raw and hysteresis give the same levels once under the margin.
        let mut raw = PointState::new(PointRule::Raw);
        let mut hyst = PointState::new(PointRule::Hysteresis { margin: 0.8 });
        for d in (1..900).rev() {
            let d = f64::from(d);
            assert_eq!(raw.step(d), hyst.step(d));
        }
    }
}
