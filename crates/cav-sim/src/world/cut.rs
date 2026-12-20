//! The level selection rule: a Euclidean screen-space-error cut of the world's brick octree
//! (S25, `TASK-S25-58`; `docs/research/lod-transitions.md` §5.1, §10.1, §10.3, §10.7).
//!
//! **The rule.** A node `N` (a brick of level `k`, the cube of `32 · 2^k` finest cells at its key)
//! carries `E(N)`, metres: how far a viewer could tell its drawn shape from the matter it stands
//! for, measured when it was built ([`cav_core::voxel::coarse::CoarseError`]:
//! `max(E_geom, E_swap, E_app, children)`, monotone up the tree). Seen from the eye at `d` (the
//! Euclidean distance to the **nearest point of its box**) it subtends
//! `ε = κ · E · s / d` pixels, with `s` pixels the focal length and `κ = 1/cos²α_max` the corner
//! factor of the pane (1.41 for 16:9; an orthographic pane has `ε = E · pixels per metre`, with no
//! distance). The cut is the set of nodes with `ε ≤ τ` (`τ = 1 px`) whose parent has `ε > τ`.
//! Because `E` is monotone it is a partition of the occupied world for every eye.
//!
//! **Once.** A node refines when `ε > τ` and coarsens (its parent is drawn) only when the
//! **parent's** `ε ≤ 0.8 τ` ([`COARSEN_NUM`]/[`COARSEN_DEN`]): a dead band of 25 % in distance. A
//! camera that backs off by less than 25 % of its distance from its nearest approach changes no
//! level; a camera that turns changes nothing at all (the rule has no orientation: it reads
//! the eye's position only).
//!
//! **Balanced.** A node whose face neighbour is two or more levels finer is refined too
//! ([`CutOptions::balance`]), so neighbouring drawn nodes differ by at most one level and the level
//! of a point is within one of `ℓ(|p|)` (`LT-2`).
//!
//! **Budget.** When the cut costs more than the frame's budget ([`Budget`]: vertices, as the
//! source counts them) the nodes are refined **largest `ε` first** from the roots until the next
//! one would not fit, so the cut left has the smallest maximum error, [`Cut::tau_eff_milli`]
//! (reported). It rises at once (by at least 5 %) and falls at most 2 % a frame
//! ([`FALL_NUM`]/[`FALL_DEN`]), so a budget crunch does not churn the cut. The roots always
//! draw: the cut is a partition, never "the farthest bricks dropped".
//!
//! **Deterministic.** The cut uses no `sin`, `ln`, `atan2`, no hash order and no float in its
//! decisions: the eye, the boxes and `E` are integers (units of `1/`[`Q`] finest cell, `E` rounded
//! **up**, so a node is refined rather than trusted when the rounding is in doubt), the test
//! `ε > τ` is the integer comparison `(κ E s)² > (16 τ d)²` in `u128`, and every set is a
//! `BTreeSet`. So the same inputs give the same cut on every platform and in every thread (the
//! golden swap log of `tests/lod_cut.rs`). The only floats are the conversions in
//! [`View::perspective`], [`View::orthographic`] and [`to_error_units`], which are `+ − × ÷` and
//! `ceil`/`round` (correctly rounded everywhere) and `tan` once per pane, whose value is rounded
//! to a sixteenth of a pixel before it is used.
//!
//! Frames and units: the world's frame (x east, y north, z up); lengths in units of `1/Q` of a
//! finest cell from the grid's origin; pixels are the pane's physical pixels.
//!
//! Allowed dependencies: `std`, `cav-core`.

use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap, HashSet};
use std::hash::{BuildHasher, Hasher};

use cav_core::Vec3;
use cav_core::voxel::world::{ChunkKey, WorldGrid};

use super::clipmap::ancestor;

#[derive(Clone, Default)]
pub(super) struct FxBuildHasher;

pub(super) struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FxHasher(0)
    }
}

type NodeSet = HashSet<NodeKey, FxBuildHasher>;

/// A node of the cut: `(level, key)`, a brick of `2^level` chunks at `key` in that level's bricks.
pub type NodeKey = (u8, ChunkKey);

/// Integer units per finest cell for the eye, the boxes and `E`.
pub const Q: i64 = 256;
/// Cells along a brick's side.
const SIDE: i64 = 32;
/// A node coarsens only when its `ε ≤ COARSEN_NUM/COARSEN_DEN · τ`: 0.8, a 25 % dead band.
pub const COARSEN_NUM: u128 = 4;
/// See [`COARSEN_NUM`].
pub const COARSEN_DEN: u128 = 5;
/// `τ_eff` falls by at most `FALL_NUM/FALL_DEN` of itself a frame: 2 %.
pub const FALL_NUM: u64 = 98;
/// See [`FALL_NUM`].
pub const FALL_DEN: u64 = 100;
/// `τ_eff` rises by at least `RISE_NUM/RISE_DEN` of itself when it rises: 5 %.
pub const RISE_NUM: u64 = 105;
/// See [`RISE_NUM`].
pub const RISE_DEN: u64 = 100;

/// What a source says of one node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeInfo {
    /// Nothing here to draw (no matter reaches the node): it and everything below it is skipped.
    /// A node that is not empty has a non-empty child (a source's duty; the cut does not check).
    pub empty: bool,
    /// `E`, in units of `1/`[`Q`] finest cell, rounded up ([`to_error_units`]); monotone: at least
    /// each child's. 0 means "exact: never refined for being coarse".
    pub error: u64,
    /// What drawing the node costs the frame's [`Budget`] (vertices).
    pub cost: u64,
}

/// A world's bricks as the cut sees them. `info` may cost (it can build a brick): the cut asks
/// only for nodes it visits, once each per call.
pub trait CutSource {
    /// The level of [`Self::roots`]: the coarsest node there is.
    fn top_level(&self) -> u8;
    /// The keys, at [`Self::top_level`], that together cover everything that may be drawn, in
    /// ascending order.
    fn roots(&self) -> Vec<ChunkKey>;
    /// The node `(level, key)`.
    fn info(&self, level: u8, key: ChunkKey) -> NodeInfo;
    /// Geometry+swap error `E_geom` in units of `1/`[`Q`] finest cell (defaults to
    /// [`NodeInfo::error`]).
    fn geom_error(&self, level: u8, key: ChunkKey) -> u64 {
        self.info(level, key).error
    }
    /// Appearance-only error `E_app` in units of `1/`[`Q`] finest cell (`0` when unified into
    /// [`NodeInfo::error`], or returned separately by sources supporting `τ_app` degrade).
    fn app_error(&self, _level: u8, _key: ChunkKey) -> u64 {
        0
    }
    /// Node info together with `E_geom` and `E_app` fetched together in one lookup when possible.
    fn errors(&self, level: u8, key: ChunkKey) -> (NodeInfo, u64, u64) {
        (self.info(level, key), self.geom_error(level, key), self.app_error(level, key))
    }
    /// How many nodes could not be made (a chunk over its caps, say) and were drawn as exact
    /// stand-ins with `E = 0` so far. 0 for a source that cannot fail. [`Cut::failed`] reports it,
    /// so a corrupt or over-cap node is never a silent mask.
    fn failures(&self) -> u64 {
        0
    }
}

/// How the pane turns a length at a distance into pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    /// A pinhole: `ε = κ E s / d`. `focal_16` is `s` in sixteenths of a pixel, `kappa_milli` is `κ`
    /// in thousandths (rounded up).
    Perspective {
        /// The focal length in sixteenths of a pixel.
        focal_16: u64,
        /// The corner factor `1/cos²α_max` in thousandths.
        kappa_milli: u64,
    },
    /// An orthographic pane: `ε = E · pixels per cell`, with no distance. In sixteenths of a pixel
    /// per finest cell.
    Orthographic {
        /// Sixteenths of a pixel per finest cell.
        pixels_per_cell_16: u64,
    },
}

/// One pane's eye, projection and threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    /// The eye from the grid's origin, in units of `1/`[`Q`] finest cell.
    pub eye: [i64; 3],
    /// How a length becomes pixels.
    pub projection: Projection,
    /// `τ`, in thousandths of a pixel (1000 = the owner's 1 px).
    pub tau_milli: u64,
}

impl View {
    /// A perspective pane `rows` pixels tall with vertical field of view `fov_y_degrees` and
    /// width/height `aspect`, the eye at `eye` (metres, the world's frame), threshold `tau_px`.
    /// `s = rows / (2 tan(fov/2))` and `κ = 1 + tan²(fov/2)(1 + aspect²)` (the corner).
    ///
    /// `tan` is the platform's libm: `s` is rounded to a sixteenth of a pixel and `κ` up to a
    /// thousandth, so two libms differ only where the exact value sits on such a boundary (a 90°
    /// field of view at aspect 1 has `κ = 3` exactly, which `ceil` can send to 3.001 on one
    /// libm). A pane that must agree bit for bit across platforms builds its [`View`] from the
    /// literal integers, as the golden swap log does.
    #[must_use]
    pub fn perspective(
        grid: &WorldGrid,
        eye: Vec3,
        rows: f64,
        fov_y_degrees: f64,
        aspect: f64,
        tau_px: f64,
    ) -> Self {
        let t = (fov_y_degrees.to_radians() * 0.5).tan();
        let s = rows / (2.0 * t);
        let kappa = 1.0 + t * t * (1.0 + aspect * aspect);
        Self {
            eye: eye_units(grid, eye),
            projection: Projection::Perspective {
                focal_16: (s * 16.0).round() as u64,
                kappa_milli: (kappa * 1000.0).ceil() as u64,
            },
            tau_milli: (tau_px * 1000.0).round() as u64,
        }
    }

    /// An orthographic pane `rows` pixels tall that shows `height_m` metres, threshold `tau_px`.
    #[must_use]
    pub fn orthographic(grid: &WorldGrid, eye: Vec3, rows: f64, height_m: f64, tau_px: f64) -> Self {
        let per_cell = rows / height_m * grid.pitch;
        Self {
            eye: eye_units(grid, eye),
            projection: Projection::Orthographic {
                pixels_per_cell_16: (per_cell * 16.0).round().max(1.0) as u64,
            },
            tau_milli: (tau_px * 1000.0).round() as u64,
        }
    }

    /// The same pane with the eye moved to `eye`.
    #[must_use]
    pub fn at(mut self, grid: &WorldGrid, eye: Vec3) -> Self {
        self.eye = eye_units(grid, eye);
        self
    }

    /// Pure integer-ratio CDLOD morph view scale `κ · s / τ_eff` (`0.0` in orthographic views),
    /// matching the cut's exact integer `focal_16`, `kappa_milli`, and `tau_eff_milli` so every
    /// coarsening parent `P` at `level = k + 1` (`E(P) >= cell_k`) reaches `m_k == 1.0` before swap.
    #[must_use]
    pub fn morph_scale_f32(&self, tau_eff_milli: u64) -> f32 {
        match self.projection {
            Projection::Perspective { focal_16, kappa_milli } => {
                let tau_m = tau_eff_milli.max(self.tau_milli).max(1);
                (((kappa_milli as f64) * (focal_16 as f64)) / (16.0 * (tau_m as f64))) as f32
            }
            Projection::Orthographic { .. } => 0.0,
        }
    }

    /// Squared distance (units²) from the eye to the nearest point of the box of `(level, key)`.
    fn distance_squared(&self, level: u8, key: ChunkKey) -> u128 {
        let side = SIDE * Q * (1i64 << level);
        let k = [key.x, key.y, key.z];
        let mut sum = 0u128;
        for a in 0..3 {
            let lo = k[a] * side;
            let hi = lo + side;
            let gap = (lo - self.eye[a]).max(self.eye[a] - hi).max(0);
            sum += (gap as u128) * (gap as u128);
        }
        sum
    }

    /// Whether `ε(error, d) > τ·scale`, where `scale = num/den` of `τ`.
    fn exceeds(&self, error: u64, d2: u128, tau_milli: u64) -> bool {
        match self.projection {
            Projection::Perspective { focal_16, kappa_milli } => {
                // ε = κ E s / d, κ = κm/1000, s = f16/16: ε > τ  ⇔  κm E f16 > 16 τm d.
                let left = u128::from(kappa_milli) * u128::from(error) * u128::from(focal_16);
                left * left > (16 * u128::from(tau_milli)).pow(2) * d2
            }
            Projection::Orthographic { pixels_per_cell_16 } => {
                // ε = E/Q · p16/16 px; ε > τ ⇔ E p16 · 1000 > 16 Q τm.
                u128::from(error) * u128::from(pixels_per_cell_16) * 1000
                    > 16 * Q as u128 * u128::from(tau_milli)
            }
        }
    }

    /// Whether `ε ≤ COARSEN_NUM/COARSEN_DEN · τ`: the node may be drawn in place of its children.
    fn may_coarsen(&self, error: u64, d2: u128, tau_milli: u64) -> bool {
        match self.projection {
            Projection::Perspective { focal_16, kappa_milli } => {
                // ε ≤ 0.8 τ ⇔ den κm E f16 ≤ num 16 τm d.
                let left = COARSEN_DEN * u128::from(kappa_milli) * u128::from(error) * u128::from(focal_16);
                let right = COARSEN_NUM * 16 * u128::from(tau_milli);
                left * left <= right * right * d2
            }
            Projection::Orthographic { pixels_per_cell_16 } => {
                COARSEN_DEN * u128::from(error) * u128::from(pixels_per_cell_16) * 1000
                    <= COARSEN_NUM * 16 * Q as u128 * u128::from(tau_milli)
            }
        }
    }

    /// `ε` in thousandths of a pixel, rounded down (for reports; no decision reads it, so a
    /// reported `tau_eff` can sit under the true largest `ε` by less than 1 milli-px).
    #[must_use]
    pub fn epsilon_milli(&self, error: u64, d2: u128) -> u64 {
        match self.projection {
            Projection::Perspective { focal_16, kappa_milli } => {
                let d = isqrt(d2).max(1);
                // κm/1000 · E · f16/16 / d px = κm E f16 / (16 d) thousandths.
                (u128::from(kappa_milli) * u128::from(error) * u128::from(focal_16) / (16 * d)) as u64
            }
            Projection::Orthographic { pixels_per_cell_16 } => {
                (u128::from(error) * u128::from(pixels_per_cell_16) * 1000 / (16 * Q as u128)) as u64
            }
        }
    }
}

/// The eye in units of `1/`[`Q`] finest cell from the grid's origin (floor).
#[must_use]
pub fn eye_units(grid: &WorldGrid, eye: Vec3) -> [i64; 3] {
    let at = |v: f64, o: f64| (((v - o) / grid.pitch) * Q as f64).floor() as i64;
    [at(eye.x, grid.origin.x), at(eye.y, grid.origin.y), at(eye.z, grid.origin.z)]
}

/// `E` in metres as the cut's integer units (`1/`[`Q`] finest cell), rounded **up**.
#[must_use]
pub fn to_error_units(grid: &WorldGrid, metres: f64) -> u64 {
    ((metres.max(0.0) / grid.pitch) * Q as f64).ceil() as u64
}

fn isqrt(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = (n as f64).sqrt() as u128;
    while x * x > n {
        x -= 1;
    }
    while (x + 1) * (x + 1) <= n {
        x += 1;
    }
    x
}

/// What the cut may spend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// The most the drawn nodes' [`NodeInfo::cost`] may sum to (the roots always draw).
    pub cost: u64,
}

/// Switches of the rule; the default is the whole rule. The others exist as the control arms of
/// the tests (`LT-1`, `LT-2`): an engine does not turn them off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutOptions {
    /// Refine a node whose face neighbour is two or more levels finer.
    pub balance: bool,
    /// Keep a refined node refined until its `ε ≤ 0.8 τ` (the dead band); off is the raw rule.
    pub hysteresis: bool,
}

impl Default for CutOptions {
    fn default() -> Self {
        Self { balance: true, hysteresis: true }
    }
}

/// What persists from one frame's cut to the next: the drawn nodes and `τ_eff`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CutState {
    /// The nodes drawn last frame.
    pub drawn: BTreeSet<NodeKey>,
    /// `τ_eff` of last frame, thousandths of a pixel (0 before the first frame).
    pub tau_eff_milli: u64,
}

/// One frame's cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    /// The drawn nodes, a partition of what the source holds, ascending.
    pub drawn: Vec<NodeKey>,
    /// The largest `ε` of the cut among nodes that could still be refined, thousandths of a pixel
    /// (at most `τ` when the budget allows; the badge's "LOD error").
    pub tau_eff_milli: u64,
    /// The sum of the drawn nodes' costs.
    pub cost: u64,
    /// Whether the budget, not `τ`, set the cut.
    pub limited: bool,
    /// The source's [`CutSource::failures`] after this cut: nodes it could not make.
    pub failed: u64,
    /// The cut the rule makes **with no memory** (no dead band) at the same `τ_eff`: what is worth
    /// refining *now*. [`Self::drawn`] is as fine as this everywhere and finer where the dead band
    /// holds a node refined that the eye has since backed away from. The handover
    /// ([`crate::world::handover`]) refines only where this is finer than its picture, so a node the
    /// dead band merely holds is never refined late (a pop it would undo a few frames after).
    pub needed: Vec<NodeKey>,
}

impl Cut {
    /// This frame's state, to hand to the next [`select`].
    #[must_use]
    pub fn state(&self) -> CutState {
        CutState { drawn: self.drawn.iter().copied().collect(), tau_eff_milli: self.tau_eff_milli }
    }
}

pub(crate) fn children(level: u8, key: ChunkKey) -> impl Iterator<Item = NodeKey> {
    (0..8i64).map(move |o| {
        (level - 1, ChunkKey::new(key.x * 2 + (o & 1), key.y * 2 + (o >> 1 & 1), key.z * 2 + (o >> 2 & 1)))
    })
}

/// Every strict ancestor of a node of `drawn`.
fn refined_above(drawn: &BTreeSet<NodeKey>, top: u8) -> NodeSet {
    let mut out = NodeSet::with_capacity_and_hasher(drawn.len(), FxBuildHasher);
    for &(mut level, mut key) in drawn {
        while level < top {
            key = key.parent();
            level += 1;
            if !out.insert((level, key)) {
                break;
            }
        }
    }
    out
}

/// The cut at `tau_milli`: the rule and its dead band, before balance and budget.
/// Also returns whether hysteresis kept any node refined that the raw threshold would not have.
fn rule_cut(
    source: &dyn CutSource,
    view: &View,
    tau_milli: u64,
    options: CutOptions,
    refined: &NodeSet,
) -> (NodeSet, u64, bool) {
    let mut drawn = NodeSet::with_capacity_and_hasher(1024, FxBuildHasher);
    let mut cost = 0u64;
    let mut hyst_used = false;
    let top = source.top_level();
    let mut stack: Vec<NodeKey> = source.roots().into_iter().map(|k| (top, k)).collect();
    while let Some((level, key)) = stack.pop() {
        let info = source.info(level, key);
        if info.empty {
            continue;
        }
        let refine = level > 0 && info.error > 0 && {
            let d2 = view.distance_squared(level, key);
            if view.exceeds(info.error, d2, tau_milli) {
                true
            } else if options.hysteresis
                && refined.contains(&(level, key))
                && !view.may_coarsen(info.error, d2, tau_milli)
            {
                hyst_used = true;
                true
            } else {
                false
            }
        };
        if refine {
            stack.extend(children(level, key));
        } else if drawn.insert((level, key)) {
            cost += info.cost;
        }
    }
    (drawn, cost, hyst_used)
}

/// The face neighbours of `(level, key)`.
pub(crate) fn face_neighbours(level: u8, key: ChunkKey) -> [NodeKey; 6] {
    let k = |x, y, z| (level, ChunkKey::new(key.x + x, key.y + y, key.z + z));
    [k(-1, 0, 0), k(1, 0, 0), k(0, -1, 0), k(0, 1, 0), k(0, 0, -1), k(0, 0, 1)]
}

/// The leaf of `leaves` that holds the cell `(level, key)` and is at least `min_level` (coarser or
/// equal), if any.
pub(crate) fn holder(
    leaves: &BTreeSet<NodeKey>,
    level: u8,
    key: ChunkKey,
    min_level: u8,
    top: u8,
) -> Option<NodeKey> {
    (min_level.max(level)..=top).find_map(|m| {
        let a = (m, ancestor(level, key, m));
        leaves.contains(&a).then_some(a)
    })
}

fn holder_set(leaves: &NodeSet, level: u8, key: ChunkKey, min_level: u8, top: u8) -> Option<NodeKey> {
    (min_level.max(level)..=top).find_map(|m| {
        let a = (m, ancestor(level, key, m));
        leaves.contains(&a).then_some(a)
    })
}

/// Refine every node that has a face neighbour two or more levels finer, until none has.
fn balance(source: &dyn CutSource, drawn: &mut NodeSet, cost: &mut u64) {
    let top = source.top_level();
    let mut split: Vec<NodeKey> = Vec::new();
    let mut split_set = NodeSet::with_capacity_and_hasher(64, FxBuildHasher);
    loop {
        split.clear();
        split_set.clear();
        for &(level, key) in drawn.iter() {
            for (l, k) in face_neighbours(level, key) {
                if let Some(h) = holder_set(drawn, l, k, level + 2, top)
                    && split_set.insert(h)
                {
                    split.push(h);
                }
            }
        }
        if split.is_empty() {
            break;
        }
        split.sort_unstable();
        for &node in &split {
            if drawn.remove(&node) {
                *cost -= source.info(node.0, node.1).cost;
            }
            for child in children(node.0, node.1) {
                let info = source.info(child.0, child.1);
                if !info.empty && drawn.insert(child) {
                    *cost += info.cost;
                }
            }
        }
    }
}

/// A leaf waiting in the budget's queue, ordered by `ε` (largest first), then by node.
struct Waiting {
    error: u64,
    d2: u128,
    node: NodeKey,
}

impl Waiting {
    /// `error / sqrt(d2)` compared exactly: `error_a² d2_b` against `error_b² d2_a`.
    fn key(&self, other: &Self) -> Ordering {
        // `d2.max(1)`: a node holding the eye (d = 0) ranks as if 1/256 cell away, not infinitely
        // near; it is mis-ordered against others only inside that distance.
        let a = u128::from(self.error).pow(2) * other.d2.max(1);
        let b = u128::from(other.error).pow(2) * self.d2.max(1);
        a.cmp(&b)
    }
}

impl PartialEq for Waiting {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Waiting {}
impl PartialOrd for Waiting {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Waiting {
    fn cmp(&self, other: &Self) -> Ordering {
        // Largest ε first; ties by the lower node, so the order is a function of the input.
        self.key(other).then_with(|| other.node.cmp(&self.node))
    }
}

/// The nodes that must be refined before `node` can be (each has a face neighbour in `leaves` too
/// coarse for `node`'s children), `node` last; recursively.
fn closure(source: &dyn CutSource, leaves: &NodeSet, node: NodeKey, out: &mut BTreeSet<NodeKey>) {
    if !out.insert(node) {
        return;
    }
    let top = source.top_level();
    for (l, k) in face_neighbours(node.0, node.1) {
        // A leaf of level `node.0 + 1` or more next to the node's children (level `node.0 - 1`).
        if let Some(h) = holder_set(leaves, l, k, node.0 + 1, top) {
            closure(source, leaves, h, out);
        }
    }
}

/// The budgeted cut: refine largest `ε` first from the roots while the cost fits and `ε > floor`.
fn greedy(source: &dyn CutSource, view: &View, floor_milli: u64, budget: Budget) -> (NodeSet, u64) {
    let top = source.top_level();
    let mut leaves = NodeSet::with_capacity_and_hasher((budget.cost as usize).min(16_384), FxBuildHasher);
    let mut heap = BinaryHeap::new();
    let mut cost = 0u64;
    let consider = |heap: &mut BinaryHeap<Waiting>, node: NodeKey, info: &NodeInfo| {
        if node.0 > 0 && info.error > 0 {
            heap.push(Waiting { error: info.error, d2: view.distance_squared(node.0, node.1), node });
        }
    };
    for key in source.roots() {
        let info = source.info(top, key);
        if !info.empty {
            leaves.insert((top, key));
            cost += info.cost;
            consider(&mut heap, (top, key), &info);
        }
    }
    while let Some(next) = heap.pop() {
        if !leaves.contains(&next.node) {
            continue;
        }
        if !view.exceeds(next.error, next.d2, floor_milli) {
            break;
        }
        let mut set = BTreeSet::new();
        closure(source, &leaves, next.node, &mut set);
        let mut now = 0u64;
        let mut after = 0u64;
        for &(l, k) in &set {
            now += source.info(l, k).cost;
            after += children(l, k)
                .map(|(cl, ck)| source.info(cl, ck))
                .filter(|i| !i.empty)
                .map(|i| i.cost)
                .sum::<u64>();
        }
        if cost - now + after > budget.cost {
            break;
        }
        cost = cost - now + after;
        for node in set {
            leaves.remove(&node);
            for child in children(node.0, node.1) {
                let info = source.info(child.0, child.1);
                if !info.empty {
                    leaves.insert(child);
                    consider(&mut heap, child, &info);
                }
            }
        }
    }
    (leaves, cost)
}

/// The largest `ε` of a drawn node that could still be refined, thousandths of a pixel.
fn largest_epsilon(source: &dyn CutSource, view: &View, drawn: &NodeSet) -> u64 {
    drawn
        .iter()
        .filter(|(l, _)| *l > 0)
        .map(|&(l, k)| view.epsilon_milli(source.info(l, k).error, view.distance_squared(l, k)))
        .max()
        .unwrap_or(0)
}

/// This frame's cut for `view`, given last frame's [`CutState`], `budget` and `options`.
///
/// The rule is run at `max(τ, 0.98 · τ_eff of last frame)` (so `τ_eff` falls at most 2 % a frame);
/// if its cost fits the budget that is the cut. Otherwise the budget's largest-`ε`-first cut gives
/// the least `τ_eff` that fits, taken at least 5 % above last frame's if it is above it, and the
/// rule is run at that. The state must come from the same source and view `τ`.
#[must_use]
pub fn select(
    source: &dyn CutSource,
    view: &View,
    budget: Option<Budget>,
    options: CutOptions,
    prev: &CutState,
) -> Cut {
    let top = source.top_level();
    let refined = if options.hysteresis && !prev.drawn.is_empty() {
        refined_above(&prev.drawn, top)
    } else {
        NodeSet::with_hasher(FxBuildHasher)
    };
    let base = view.tau_milli;
    let floor = base.max(prev.tau_eff_milli * FALL_NUM / FALL_DEN);
    let run = |tau: u64| {
        let (mut drawn, mut cost, hyst_used) = rule_cut(source, view, tau, options, &refined);
        if options.balance {
            balance(source, &mut drawn, &mut cost);
        }
        (drawn, cost, hyst_used)
    };
    let (mut drawn, mut cost, mut used_hyst) = run(floor);
    let mut tau_eff = floor;
    let mut limited = false;
    let mut from_rule = true;
    if let Some(budget) = budget.filter(|b| cost > b.cost) {
        limited = true;
        let (mut best, mut best_cost) = greedy(source, view, base, budget);
        if options.balance {
            balance(source, &mut best, &mut best_cost);
        }
        let need = largest_epsilon(source, view, &best).max(floor);
        tau_eff =
            if need > prev.tau_eff_milli { need.max(prev.tau_eff_milli * RISE_NUM / RISE_DEN) } else { need };
        let (smoothed, smoothed_cost, smoothed_hyst) = run(tau_eff);
        if smoothed_cost <= budget.cost {
            drawn = smoothed;
            cost = smoothed_cost;
            used_hyst = smoothed_hyst;
        } else {
            tau_eff = need;
            cost = best_cost;
            drawn = best;
            from_rule = false;
        }
    }
    let need_separate_raw = options.hysteresis && !prev.drawn.is_empty() && (!from_rule || used_hyst);
    let needed = if need_separate_raw {
        let (mut raw, mut raw_cost, _) =
            rule_cut(source, view, tau_eff, CutOptions { hysteresis: false, ..options }, &refined);
        if options.balance {
            balance(source, &mut raw, &mut raw_cost);
        }
        let mut out: Vec<NodeKey> = raw.into_iter().collect();
        out.sort_unstable();
        Some(out)
    } else {
        None
    };
    let mut drawn_vec: Vec<NodeKey> = drawn.into_iter().collect();
    drawn_vec.sort_unstable();
    let needed_vec = needed.unwrap_or_else(|| drawn_vec.clone());
    Cut {
        drawn: drawn_vec,
        tau_eff_milli: tau_eff,
        cost,
        limited,
        failed: source.failures(),
        needed: needed_vec,
    }
}

/// Result of [`select_with_app`]: the [`Cut`] (whose `tau_eff_milli` holds geometry `τ_eff`) plus
/// the reached appearance threshold `τ_app,eff` in thousandths of a pixel (`§10.7`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppCut {
    /// The selected cut (`tau_eff_milli` is the geometry+swap threshold reached).
    pub cut: Cut,
    /// Reached appearance threshold `τ_app,eff`, thousandths of a pixel (`>= cut.tau_eff_milli`).
    pub tau_app_eff_milli: u64,
}

/// View over a [`CutSource`] combining geometry+swap error `g` at `tau_geom_milli` with monotone
/// appearance error `a` weighted by `tau_geom_milli / tau_app_milli`, so `τ_app` can degrade first
/// (`1 -> 2 px`, §10.7) while keeping [`select`]'s single-threshold integer monotonicity exact.
struct SplitSource<'a, S: CutSource + ?Sized> {
    inner: &'a S,
    tau_geom_milli: u64,
    tau_app_milli: u64,
}

impl<S: CutSource + ?Sized> SplitSource<'_, S> {
    fn split_errors(&self, level: u8, key: ChunkKey) -> (NodeInfo, u64, u64) {
        let (base, geom, app) = self.inner.errors(level, key);
        if self.tau_app_milli <= self.tau_geom_milli
            || base.empty
            || base.error == 0
            || (app == 0 && geom == 0)
        {
            return (base, geom, app);
        }
        let scaled_app =
            (u128::from(app) * u128::from(self.tau_geom_milli)).div_ceil(u128::from(self.tau_app_milli));
        let info = NodeInfo {
            empty: base.empty,
            error: geom.max(scaled_app.min(u128::from(u64::MAX)) as u64),
            cost: base.cost,
        };
        (info, geom, app)
    }
}

impl<S: CutSource + ?Sized> CutSource for SplitSource<'_, S> {
    fn top_level(&self) -> u8 {
        self.inner.top_level()
    }

    fn roots(&self) -> Vec<ChunkKey> {
        self.inner.roots()
    }

    fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
        if self.tau_app_milli <= self.tau_geom_milli {
            return self.inner.info(level, key);
        }
        self.split_errors(level, key).0
    }

    fn geom_error(&self, level: u8, key: ChunkKey) -> u64 {
        self.inner.geom_error(level, key)
    }

    fn app_error(&self, level: u8, key: ChunkKey) -> u64 {
        self.inner.app_error(level, key)
    }

    fn errors(&self, level: u8, key: ChunkKey) -> (NodeInfo, u64, u64) {
        self.split_errors(level, key)
    }

    fn failures(&self) -> u64 {
        self.inner.failures()
    }
}

/// First-order `τ_app` degrade (`1 -> 2 px`, `lod-transitions.md` §10.7) atop [`select`]:
/// tries to fit `budget` by relaxing `τ_app` from `τ` up to `app_cap_milli` while holding geometry
/// at `τ_eff` (`floor`), falling back to [`select`] on geometry+appearance only if `app_cap_milli`
/// still exceeds the budget.
#[must_use]
pub fn select_with_app<S: CutSource + ?Sized>(
    source: &S,
    view: &View,
    app_cap_milli: u64,
    prev_tau_app_milli: u64,
    budget: Option<Budget>,
    options: CutOptions,
    prev: &CutState,
) -> AppCut {
    let base = view.tau_milli.max(1);
    let app_cap = app_cap_milli.max(base);
    let floor_geom = base.max(prev.tau_eff_milli * FALL_NUM / FALL_DEN);
    let floor_app = base.max(prev_tau_app_milli * FALL_NUM / FALL_DEN).min(app_cap);
    let initial = SplitSource { inner: source, tau_geom_milli: floor_geom, tau_app_milli: floor_app };
    let first = select(&initial, view, None, options, prev);
    if budget.is_none_or(|b| first.cost <= b.cost) {
        let mut cut = first;
        cut.limited |= floor_app > base || floor_geom > base;
        return AppCut { cut, tau_app_eff_milli: floor_app };
    }
    let Some(budget) = budget else {
        return AppCut { cut: first, tau_app_eff_milli: floor_app };
    };
    if app_cap > floor_app {
        // Step τ_app upward across quarter steps up to `app_cap` while keeping geometry at `floor_geom`.
        for step in 1..=4u64 {
            let cand = floor_app + (app_cap - floor_app) * step / 4;
            let smoothed = if cand > prev_tau_app_milli && prev_tau_app_milli > 0 {
                cand.max(prev_tau_app_milli * RISE_NUM / RISE_DEN).min(app_cap)
            } else {
                cand
            };
            let split = SplitSource { inner: source, tau_geom_milli: floor_geom, tau_app_milli: smoothed };
            let probe = select(&split, view, None, options, prev);
            if probe.cost <= budget.cost {
                let mut cut = probe;
                cut.limited = true;
                return AppCut { cut, tau_app_eff_milli: smoothed };
            }
        }
    }
    // Even `app_cap` exceeds `budget`: run greedy min-max budget cut with `app` relaxed to `app_cap`.
    let split = SplitSource { inner: source, tau_geom_milli: floor_geom, tau_app_milli: app_cap };
    let cut = select(&split, view, Some(budget), options, prev);
    let tau_app_eff_milli = cut.tau_eff_milli.saturating_mul(app_cap).div_ceil(floor_geom);
    AppCut { cut, tau_app_eff_milli: tau_app_eff_milli.max(app_cap) }
}

/// How many cells of the occupied tree below the roots are not covered by `drawn` (holes), and how
/// many are covered by more than one drawn node (overlaps): both 0 for a partition. Counts the
/// source's occupied level-0 bricks, so use it on small sources.
#[must_use]
pub fn partition_defects(source: &dyn CutSource, drawn: &[NodeKey]) -> (u64, u64) {
    let set: BTreeSet<NodeKey> = drawn.iter().copied().collect();
    let top = source.top_level();
    let mut holes = 0;
    let mut overlaps = 0;
    let mut stack: Vec<NodeKey> = source.roots().into_iter().map(|k| (top, k)).collect();
    while let Some((l, k)) = stack.pop() {
        if source.info(l, k).empty {
            continue;
        }
        if l == 0 {
            let covering = (0..=top).filter(|&m| set.contains(&(m, ancestor(0, k, m)))).count();
            match covering {
                0 => holes += 1,
                1 => {}
                _ => overlaps += 1,
            }
        } else {
            stack.extend(children(l, k));
        }
    }
    (holes, overlaps)
}

mod source;
pub use source::WorldCut;

#[cfg(test)]
mod tests;
