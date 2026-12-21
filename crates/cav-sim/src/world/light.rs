//! The light of the world's emitters on the CPU, the reference the GPU's light volume is held to
//! (`docs/research/emissive-light.md` §3, §4, TASK-S21-09): at a point, the irradiance of six
//! face normals (an **ambient cube**) or of any one normal, in linear RGB, from the emitter tree
//! ([`EmitterTree`]) and the occupancy the shadows are cast through
//! ([`Occupancy`]).
//!
//! **One colour at a time.** The three colour channels are three independent runs of one
//! monochrome pipeline: a channel sees only the faces that carry flux in it, its own centroid and
//! spread, its own reach ([`EmitterSummary::reach_about_channel`]). So the light of a lamp does not
//! depend on the colour of its neighbour, and colours add linearly in the cut as in the sum.
//!
//! **A group** is what is evaluated as one source: a tree node (the faces under it), or a slice of
//! the faces of one lobe in a chunk. Its sources are a lobe each, each at that lobe's own flux-weighted
//! centroid ([`node_irradiance`]), and the gate's `A₂` is the spread of each lobe about its own
//! centroid ([`EmitterSummary::lobe_spread`]): lamps that show only +x beside lamps that show only
//! −x are cut where they are, not at their common centroid (a review of PR 413 measured 7.6 % at
//! `ε = 5 %` when they were).
//!
//! **The cut** is a pure function of the point and the world; nothing remembers a camera. Walk
//! from the tree's top: a group of at most [`DIRECT`] faces is evaluated face by face, by the leaf
//! evaluator ([`face_irradiance`], [`volume_irradiance`]); a larger group stands for its faces
//! when it is **usable**:
//! 1. its whole reach is more than eight cells from the point ([`FAR_OVER_SIDE`]), so every face
//!    under it is in the leaf evaluator's one-point regime, which is the model the gate bounds;
//! 2. none of the planes through the point, perpendicular to an axis or to a requested normal,
//!    passes through its faces (their cells, a half-voxel either side of the centres): the
//!    irradiance is `max(n·ω, 0)` of a lobe's `max(d̂·ω, 0)`, whose kink at a plane the gate's
//!    second-order bound does not cover (a group at the point's own height is wrong at first order
//!    in `s/d`, measured in `tests.rs`);
//! 3. the rigorous gate `3 A₂ / (d − e)⁴ ≤ ε Φ / d²` ([`gate_passes`]) holds in this colour.
//!
//! Otherwise it is split: a node into its children, a chunk into its lobes, a slice into halves.
//! If the nodes used pass [`LightParams::max_nodes`] the point's ε is **raised** (doubled until
//! they fit), never a node dropped; the ε used is reported ([`Stats::epsilon`]).
//!
//! **Shadows** ([`LightParams::shadows`], through [`Occupancy::cast`], the shared ray query).
//! A face's target is the air cell in front of it (the ray ends at its centre); a volume cell's is
//! its own centre (it is blocked unless the first cell met is that cell). Faces that point away
//! from the point are not asked (their light is zero and their own cube would shadow them). A usable
//! group of more than four facing faces casts **four rays for each lobe that faces the point**,
//! evenly spaced through that lobe's faces (Morton order) and including its first and its last: all clear, it is lit; all blocked, it is dark; they
//! disagree, it is **split** and each part asked again, down to single faces, each a ray of its
//! own. So a penumbra costs about sixteen rays and a cell wholly lit or wholly in shadow four.
//!
//! **Determinism** (T14). Every sum is made in one fixed order (tree order: lobes, octants, Morton
//! order), nothing depends on how many threads there are, and the arithmetic is `+ − × ÷` and
//! `sqrt` ([`crate::world::light`] uses no other `f64` function): [`LightScene::ambient_cubes`] gives the same bits
//! on 1, 2 and 6 threads, and in the page.
//!
//! Frames and units: the world's frame, metres, x east, y north, z up; radiance relative to the
//! look's reference white; irradiance in radiance · steradians (`π` for a white diffuse surface
//! under radiance 1 from the whole hemisphere), per colour channel.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use cav_core::Vec3;
use cav_core::voxel::emitter::{EmitterError, EmitterSummary, FLUX_ONE, Lobe, face_centre};
use cav_core::voxel::light::{
    Cube, FAR_OVER_SIDE, LeafMode, face_irradiance, fit_passes, gate_passes, node_irradiance, straddles,
    volume_irradiance,
};
use cav_core::voxel::ray::Occupancy;
use cav_core::voxel::world::{CHUNK_SIDE, ChunkKey};

use super::emitters::{ChunkSolidCache, EmitterField, EmitterTree};
use super::octree::NodeKey;

/// Finest cells along a chunk's side, as an `i64`.
const SIDE: i64 = CHUNK_SIDE as i64;
/// A group of at most this many faces is evaluated face by face (a ray each), not as a source.
pub const DIRECT: usize = 4;
/// Rays a usable group casts before it is lit, dark or split.
pub const STRATA: usize = 4;
/// `2^-16`, the radiance of one flux unit of a face.
const UNIT: f64 = 1.0 / FLUX_ONE as f64;

/// Which rule decides whether a group may stand for its faces. [`Self::Gate`] is the design; the
/// others are the controls the tests show it beats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutRule {
    /// The rigorous gate and the plane rule: the design.
    Gate,
    /// The rigorous gate without the plane rule (control: wrong at first order for a group at the
    /// point's own height).
    GateOnly,
    /// The typical-error fit `0.1 (s/d)² ≤ ε`, `s` the side of the node (control: 21 times too
    /// optimistic for two equal emitters at opposite corners).
    Fit,
}

/// How the light is computed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightParams {
    /// The side of a finest cell, metres.
    pub pitch: f64,
    /// The corner of cell `[0, 0, 0]`, metres (the occupancy's grid origin).
    pub origin: [f64; 3],
    /// The gate's `ε`, a fraction of the normal-incidence irradiance of the flux (5 % by default).
    pub epsilon: f64,
    /// The most nodes one point's cut may use before `ε` is raised (256 by default).
    pub max_nodes: usize,
    /// The rule for using a group.
    pub rule: CutRule,
    /// Whether to cast shadow rays (when there is an occupancy).
    pub shadows: bool,
    /// Rays a usable group casts (4 by default; 1 is the control the penumbra test must beat).
    pub strata: usize,
}

impl LightParams {
    /// The defaults for a grid of cells `pitch` metres across with its corner at `origin`.
    #[must_use]
    pub fn new(pitch: f64, origin: [f64; 3]) -> Self {
        Self {
            pitch,
            origin,
            epsilon: 0.05,
            max_nodes: 256,
            rule: CutRule::Gate,
            shadows: true,
            strata: STRATA,
        }
    }
}

/// What a point's light cost and how it was cut.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// Shadow rays cast.
    pub rays: u64,
    /// Groups used as sources (each by its centroid), summed over the colours.
    pub nodes: u32,
    /// Faces evaluated one by one, summed over the colours.
    pub leaves: u32,
    /// The largest `ε` a colour's cut used: the parameter's unless the cap raised it.
    pub epsilon: f64,
    /// Whether some colour still had more nodes than the cap at the largest `ε` tried.
    pub over_cap: bool,
}

impl Stats {
    fn merge(&mut self, o: &Self) {
        self.rays += o.rays;
        self.nodes += o.nodes;
        self.leaves += o.leaves;
        self.epsilon = self.epsilon.max(o.epsilon);
        self.over_cap |= o.over_cap;
    }
}

/// The six face irradiances at a point, linear RGB, in [`Lobe::FACES`] order (+x, −x, +y, −y, +z,
/// −z; the face's normal pointing out of the point), with how it was cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientCube {
    /// `faces[i][c]`: the irradiance on the face whose normal is [`Lobe::FACES`]`[i]`, colour `c`.
    pub faces: [[f64; 3]; 6],
    /// The cost: `nodes`, `leaves` and `rays` are sums over the three colours (each is cut and cast
    /// on its own), `epsilon` is the largest any colour used.
    pub stats: Stats,
}

/// One emitting face or volume cell, for one colour channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Leaf {
    /// The emitting cell.
    cell: [i64; 3],
    /// Its fixed-point flux in this colour (a face's; six times that for a volume cell).
    flux: u64,
}

/// A chunk's leaves: `by[colour][lobe]`, each sorted by the Morton order of the cell.
type ChunkLeaves = [[Vec<Leaf>; 7]; 3];
/// How many leaves a node holds, `[colour][lobe]`.
type Counts = [[u32; 7]; 3];

/// The world's light sources, ready to be read at points ([module docs](self)).
pub struct LightScene<'a> {
    params: LightParams,
    tree: &'a EmitterTree,
    occupancy: Option<&'a Occupancy>,
    chunks: BTreeMap<ChunkKey, ChunkLeaves>,
    /// How many loaded leaves each node holds, `[colour][lobe]`.
    counts: BTreeMap<NodeKey, Counts>,
    /// Per-node `[bool; 3]` flag: true when the node itself or a descendant in colour `c` is an
    /// unloaded coarse summary node (not backed by loaded `L0` leaves).
    unloaded: BTreeMap<NodeKey, [bool; 3]>,
    top: u8,
}

/// A set of faces of one colour evaluated together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Group {
    /// Every face under a node of the tree.
    Node(NodeKey),
    /// The faces `lo..hi` of one lobe in a chunk.
    Slice { chunk: ChunkKey, lobe: usize, lo: usize, hi: usize },
}

/// A group seen as sources.
struct Info {
    /// The centroid, metres.
    x: [f64; 3],
    /// The centroid of each lobe, metres (the lobe's own place; `x` where it has no flux).
    lobe_x: [[f64; 3]; 7],
    /// `Φ/π` of each lobe, m².
    weights: [f64; 7],
    /// The flux, units.
    flux: f64,
    /// `A₂`, m² · units.
    spread: f64,
    /// The reach from the centroid, metres.
    reach: f64,
    /// The box of the faces' cells, metres: `[lo, hi]`.
    lo: [f64; 3],
    hi: [f64; 3],
    /// The side of the node it is, metres (for the fit rule).
    side: f64,
}

/// The state of one colour's evaluation at one point.
struct Ctx<'c> {
    p: [f64; 3],
    normals: &'c [[f64; 3]],
    epsilon: f64,
    count_only: bool,
    /// Whether rays are cast (the scene's flag, switched off by the unshadowed reference).
    shadows: bool,
    acc: Vec<f64>,
    stats: Stats,
}

/// Morton interleave of three 5-bit local coordinates.
fn morton(local: [i64; 3]) -> u32 {
    let mut m = 0u32;
    for bit in 0..5 {
        for (a, &v) in local.iter().enumerate() {
            m |= (((v >> bit) & 1) as u32) << (3 * bit + a);
        }
    }
    m
}

/// Build the leaves and lobe-colour counts of a single loaded level-0 chunk from `field`.
fn build_chunk_leaves(field: &dyn EmitterField, key: ChunkKey) -> Result<(ChunkLeaves, Counts), String> {
    let mut leaves: ChunkLeaves = Default::default();
    let mut solid_cache = ChunkSolidCache::new(field, key)?;
    for emitting in field.emitters_in(key)? {
        if emitting.emission.is_dark() {
            continue;
        }
        let mut put = |lobe: Lobe, flux: [u64; 3]| {
            for c in 0..3 {
                if flux[c] > 0 {
                    leaves[c][lobe.index()].push(Leaf { cell: emitting.cell, flux: flux[c] });
                }
            }
        };
        if emitting.emission.volume {
            put(Lobe::Isotropic, emitting.emission.face_flux.map(|f| 6 * f));
            continue;
        }
        for (lobe_idx, lobe) in Lobe::FACES.into_iter().enumerate() {
            let n = lobe.normal();
            let front = [0, 1, 2].map(|a| emitting.cell[a] + n[a]);
            if !solid_cache.solid(lobe_idx, front)? {
                put(lobe, emitting.emission.face_flux);
            }
        }
    }
    let base = key.to_array().map(|k| k * SIDE);
    let mut n = [[0u32; 7]; 3];
    for c in 0..3 {
        for l in 0..7 {
            leaves[c][l].sort_unstable_by_key(|f| (morton([0, 1, 2].map(|a| f.cell[a] - base[a])), f.cell));
            n[c][l] = leaves[c][l].len() as u32;
        }
    }
    Ok((leaves, n))
}

/// Recomputes `counts` and `unloaded` entries for an ancestor `node` (`level >= 1`) from its eight
/// octant children in `tree`.
fn recompute_ancestor_node(
    tree: &EmitterTree,
    node: NodeKey,
    counts: &mut BTreeMap<NodeKey, Counts>,
    unloaded: &mut BTreeMap<NodeKey, [bool; 3]>,
) {
    let Some(summary) = tree.get(node) else {
        counts.remove(&node);
        unloaded.remove(&node);
        return;
    };
    let mut n = [[0u32; 7]; 3];
    let mut any_loaded = false;
    let mut any_child = false;
    let mut child_unloaded = [false; 3];
    for o in 0..8 {
        let child = node.child(o);
        if tree.get(child).is_some() {
            any_child = true;
            if let Some(cu) = unloaded.get(&child) {
                for c in 0..3 {
                    child_unloaded[c] |= cu[c];
                }
            }
        }
        if let Some(k) = counts.get(&child) {
            any_loaded = true;
            for c in 0..3 {
                for l in 0..7 {
                    n[c][l] += k[c][l];
                }
            }
        }
    }
    if any_loaded {
        counts.insert(node, n);
    } else {
        counts.remove(&node);
    }
    let flags = std::array::from_fn(|c| {
        if any_child { child_unloaded[c] } else { summary.channel_flux(c).is_ok_and(|f| f > 0) }
    });
    if flags.iter().any(|&b| b) {
        unloaded.insert(node, flags);
    } else {
        unloaded.remove(&node);
    }
}

impl<'a> LightScene<'a> {
    /// The scene of `field`'s emitters in `tree` (the tree the field's chunks were summarised
    /// into), shadowed by `occupancy` if given. `occupancy`'s grid must be the params'.
    ///
    /// # Errors
    /// Words when the field fails, or when the occupancy is on another grid.
    pub fn new(
        field: &dyn EmitterField,
        tree: &'a EmitterTree,
        occupancy: Option<&'a Occupancy>,
        params: LightParams,
    ) -> Result<Self, String> {
        Self::new_with_loaded(field, tree, occupancy, params, &|_| true)
    }

    /// As [`Self::new`], reading `L0` leaves from `field` only for chunks where `is_loaded(key)`
    /// returns `true`. Chunks where `is_loaded(key)` is `false` are represented by the coarsest
    /// resident [`EmitterTree`] node summaries above them (far and unloaded emitters still light the
    /// scene; when a chunk loads, the unshadowed field changes by at most `ε`).
    ///
    /// # Errors
    /// Words when the field fails, or when the occupancy is on another grid.
    pub fn new_with_loaded(
        field: &dyn EmitterField,
        tree: &'a EmitterTree,
        occupancy: Option<&'a Occupancy>,
        params: LightParams,
        is_loaded: &dyn Fn(ChunkKey) -> bool,
    ) -> Result<Self, String> {
        cav_prof::span!(L1, "light.scene");
        if let Some(o) = occupancy {
            let g = o.grid();
            if g.pitch != params.pitch || g.origin.to_array() != params.origin {
                return Err("the occupancy is on another grid than the light's".to_owned());
            }
        }
        let mut chunks = BTreeMap::new();
        let mut counts: BTreeMap<NodeKey, Counts> = BTreeMap::new();
        let mut unloaded: BTreeMap<NodeKey, [bool; 3]> = BTreeMap::new();
        let mut loaded_level0: Vec<NodeKey> = Vec::new();
        for (node, summary) in tree.level(0) {
            if is_loaded(node.key) {
                loaded_level0.push(node);
            } else {
                let flags = std::array::from_fn(|c| summary.channel_flux(c).is_ok_and(|f| f > 0));
                if flags.iter().any(|&b| b) {
                    unloaded.insert(node, flags);
                }
            }
        }
        if !loaded_level0.is_empty() {
            type BuiltChunk = Result<(NodeKey, ChunkLeaves, Counts), String>;
            let next = AtomicUsize::new(0);
            let workers = super::super::read::threads().clamp(1, loaded_level0.len());
            let built: Vec<Mutex<Option<BuiltChunk>>> =
                (0..loaded_level0.len()).map(|_| Mutex::new(None)).collect();
            let work = |_: usize| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    if at >= loaded_level0.len() {
                        break;
                    }
                    let node = loaded_level0[at];
                    let res = build_chunk_leaves(field, node.key).map(|(leaves, n)| (node, leaves, n));
                    *built[at].lock().unwrap_or_else(PoisonError::into_inner) = Some(res);
                }
            };
            crate::pool::run(workers, workers, &work);
            for slot in built {
                let (node, leaves, n) = slot
                    .into_inner()
                    .unwrap_or_else(PoisonError::into_inner)
                    .expect("every loaded level-0 chunk processed")?;
                counts.insert(node, n);
                chunks.insert(node.key, leaves);
            }
        }
        let top = u8::try_from(tree.levels().saturating_sub(1)).unwrap_or(u8::MAX);
        for level in 1..=top {
            let nodes: Vec<NodeKey> = tree.level(usize::from(level)).map(|(n, _)| n).collect();
            for node in nodes {
                recompute_ancestor_node(tree, node, &mut counts, &mut unloaded);
            }
        }
        Ok(Self { params, tree, occupancy, chunks, counts, unloaded, top })
    }

    /// The parameters.
    #[must_use]
    pub fn params(&self) -> &LightParams {
        &self.params
    }

    /// Whether level-0 chunk `key` has its leaves loaded in this scene.
    #[must_use]
    pub fn is_chunk_loaded(&self, key: ChunkKey) -> bool {
        self.chunks.contains_key(&key)
    }

    /// Combined emitter summary of `key`'s loaded leaves across all three colour channels.
    ///
    /// # Errors
    /// [`EmitterError::FluxOverflow`] when summing exceeds the integer range.
    pub fn chunk_summary_all(&self, key: ChunkKey) -> Result<EmitterSummary, EmitterError> {
        let mut sum = EmitterSummary::empty();
        for c in 0..3 {
            sum = sum.checked_add(&self.chunk_summary(key, c)?)?;
        }
        Ok(sum)
    }

    /// Returns `true` when `self` and `other` hold bit-identical params, emitter trees, chunk
    /// leaves, node counts, and unloaded flags.
    #[must_use]
    pub fn matches_state(&self, other: &Self) -> bool {
        self.params == other.params
            && self.top == other.top
            && self.tree == other.tree
            && self.chunks == other.chunks
            && self.counts == other.counts
            && self.unloaded == other.unloaded
    }

    /// The summary the leaves of chunk `key` make in colour `c` (what the tree holds, restricted
    /// to that colour): for checking the scene against the tree.
    ///
    /// # Errors
    /// The range of a sum.
    pub fn chunk_summary(&self, key: ChunkKey, c: usize) -> Result<EmitterSummary, EmitterError> {
        let Some(leaves) = self.chunks.get(&key) else { return Ok(EmitterSummary::empty()) };
        let mut sum = EmitterSummary::empty();
        for (lobe, run) in leaves[c].iter().enumerate() {
            sum = sum.checked_add(&self.slice_summary(key, c, lobe, run)?)?;
        }
        Ok(sum)
    }

    fn slice_summary(
        &self,
        chunk: ChunkKey,
        c: usize,
        lobe: usize,
        leaves: &[Leaf],
    ) -> Result<EmitterSummary, EmitterError> {
        let corner = EmitterTree::corner(NodeKey::chunk(chunk));
        let l = Lobe::ALL[lobe];
        let mut sum = EmitterSummary::empty();
        for f in leaves {
            let at = face_centre(f.cell, l);
            let rel = [0, 1, 2].map(|a| at[a] - corner[a]);
            let mut flux = [0u64; 3];
            flux[c] = f.flux;
            sum = sum.checked_add(&EmitterSummary::of_face(l, rel, flux)?)?;
        }
        Ok(sum)
    }

    fn leaves_of(&self, chunk: ChunkKey, c: usize, lobe: usize) -> &[Leaf] {
        self.chunks.get(&chunk).map_or(&[][..], |l| &l[c][lobe])
    }

    /// How many faces of colour `c` in lobes `which` the group holds.
    fn count(&self, g: Group, c: usize, which: &[bool; 7]) -> usize {
        match g {
            Group::Node(node) => self
                .counts
                .get(&node)
                .map_or(0, |n| (0..7).filter(|&l| which[l]).map(|l| n[c][l] as usize).sum()),
            Group::Slice { lobe, lo, hi, .. } => {
                if which[lobe] {
                    hi - lo
                } else {
                    0
                }
            }
        }
    }

    /// The `k`-th face (in the group's order) of colour `c` among the lobes `which`.
    fn nth(&self, g: Group, c: usize, which: &[bool; 7], mut k: usize) -> Option<(Leaf, usize)> {
        match g {
            Group::Slice { chunk, lobe, lo, hi } => {
                if which[lobe] && lo + k < hi {
                    Some((self.leaves_of(chunk, c, lobe)[lo + k], lobe))
                } else {
                    None
                }
            }
            Group::Node(node) if node.level == 0 => {
                for lobe in (0..7).filter(|&l| which[l]) {
                    let leaves = self.leaves_of(node.key, c, lobe);
                    if k < leaves.len() {
                        return Some((leaves[k], lobe));
                    }
                    k -= leaves.len();
                }
                None
            }
            Group::Node(node) => {
                for o in 0..8 {
                    let child = Group::Node(node.child(o));
                    let n = self.count(child, c, which);
                    if k < n {
                        return self.nth(child, c, which, k);
                    }
                    k -= n;
                }
                None
            }
        }
    }

    /// The sources of a group in colour `c`; `None` when it has none.
    fn info(&self, g: Group, c: usize) -> Option<Info> {
        let h = 0.5 * self.params.pitch;
        let (summary, corner, side_cells) = match g {
            Group::Node(node) => (
                std::borrow::Cow::Borrowed(self.tree.get(node)?),
                EmitterTree::corner(node),
                SIDE << node.level,
            ),
            Group::Slice { chunk, lobe, lo, hi } => {
                let leaves = &self.leaves_of(chunk, c, lobe)[lo..hi];
                let s = self.slice_summary(chunk, c, lobe, leaves).ok()?;
                (std::borrow::Cow::Owned(s), EmitterTree::corner(NodeKey::chunk(chunk)), SIDE)
            }
        };
        let phi = summary.channel_flux(c).ok().filter(|&p| p > 0)?;
        let cen = summary.centroid(c)?;
        let bounds = summary.channel_bounds[c]?;
        let at = |half: f64, a: usize| self.params.origin[a] + half * h;
        let x = [0, 1, 2].map(|a| at(corner[a] as f64 + cen[a], a));
        let scale = self.params.pitch * self.params.pitch * UNIT;
        let lobe_x: [[f64; 3]; 7] = std::array::from_fn(|l| match summary.lobe_centroid(l, c) {
            Some(lc) => [0, 1, 2].map(|a| at(corner[a] as f64 + lc[a], a)),
            None => x,
        });
        let weights = [0, 1, 2, 3, 4, 5, 6].map(|l| summary.flux[l][c] as f64 * scale);
        // Faces extend half a voxel (one half-voxel unit) either side of their centres.
        let lo = [0, 1, 2].map(|a| at(corner[a] as f64 + bounds.lo[a] as f64 - 1.0, a));
        let hi = [0, 1, 2].map(|a| at(corner[a] as f64 + bounds.hi[a] as f64 + 1.0, a));
        Some(Info {
            x,
            lobe_x,
            weights,
            flux: phi as f64,
            spread: summary.lobe_spread(c) * h * h,
            reach: summary.reach_about_channel(c, cen) * h,
            lo,
            hi,
            side: side_cells as f64 * self.params.pitch,
        })
    }

    /// Whether the group may stand for its faces at `ctx.p` ([module docs](self)).
    fn usable(&self, info: &Info, ctx: &Ctx<'_>) -> bool {
        let p = ctx.p;
        let d = {
            let u = [0, 1, 2].map(|a| p[a] - info.x[a]);
            (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt()
        };
        if d - info.reach <= FAR_OVER_SIDE * self.params.pitch {
            return false;
        }
        if self.params.rule != CutRule::GateOnly {
            let corners: [[f64; 3]; 8] = std::array::from_fn(|i| {
                [0, 1, 2].map(|a| if i >> a & 1 == 1 { info.hi[a] } else { info.lo[a] })
            });
            let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            if axes.iter().chain(ctx.normals).any(|n| straddles(p, *n, &corners)) {
                return false;
            }
        }
        match self.params.rule {
            CutRule::Fit => fit_passes(info.side, d, ctx.epsilon),
            CutRule::Gate | CutRule::GateOnly => {
                gate_passes(info.spread, info.flux, d, info.reach, ctx.epsilon)
            }
        }
    }

    /// Adds a group's light, as sources at its centroid, to the accumulators.
    fn add_node(&self, info: &Info, ctx: &mut Ctx<'_>) {
        ctx.stats.nodes += 1;
        if ctx.count_only {
            return;
        }
        for (i, &n) in ctx.normals.iter().enumerate() {
            ctx.acc[i] += node_irradiance(ctx.p, n, &info.lobe_x, &info.weights);
        }
    }

    /// The cube of a leaf, metres.
    fn cube(&self, cell: [i64; 3]) -> Cube {
        let pitch = self.params.pitch;
        Cube {
            centre: [0, 1, 2].map(|a| self.params.origin[a] + (cell[a] as f64 + 0.5) * pitch),
            side: pitch,
        }
    }

    /// Whether the point sees the face (or the volume cell) `leaf` of `lobe`: a ray to the air cell
    /// in front of it (to the cell itself for a volume cell).
    fn clear(&self, p: [f64; 3], leaf: Leaf, lobe: usize, rays: &mut u64) -> bool {
        let Some(occupancy) = self.occupancy else { return true };
        let cell = if lobe == 6 {
            leaf.cell
        } else {
            let n = Lobe::ALL[lobe].normal();
            [0, 1, 2].map(|a| leaf.cell[a] + n[a])
        };
        let target = self.cube(cell).centre;
        *rays += 1;
        let cast = occupancy.cast(
            Vec3::new(p[0], p[1], p[2]),
            Vec3::new(target[0] - p[0], target[1] - p[1], target[2] - p[2]),
            1.0,
        );
        match cast.hit {
            None => !cast.stopped,
            Some(hit) => lobe == 6 && hit.cell == leaf.cell,
        }
    }

    /// One face by the leaf evaluator, shadowed by one ray: added to the accumulators.
    fn add_leaf(&self, leaf: Leaf, lobe: usize, ctx: &mut Ctx<'_>) {
        ctx.stats.leaves += 1;
        let cube = self.cube(leaf.cell);
        let l = Lobe::ALL[lobe];
        // A face pointing away from the point has no light and no ray.
        if lobe != 6 {
            let n = l.normal();
            let facing: f64 = (0..3).map(|a| n[a] as f64 * (ctx.p[a] - cube.face_centre(l)[a])).sum();
            if facing <= 0.0 {
                return;
            }
        }
        if ctx.count_only {
            return;
        }
        let u = [0, 1, 2].map(|a| ctx.p[a] - cube.centre[a]);
        let mode = LeafMode::for_distance((u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt(), cube.side);
        let radiance = leaf.flux as f64 * UNIT;
        let mut per_normal = [0.0f64; 6];
        let mut any = false;
        for (i, &n) in ctx.normals.iter().enumerate() {
            let e = if lobe == 6 {
                volume_irradiance(ctx.p, n, &cube) * (radiance / 6.0)
            } else {
                face_irradiance(ctx.p, n, &cube, l, mode) * radiance
            };
            per_normal[i] = e;
            any |= e != 0.0;
        }
        if !any || (ctx.shadows && !self.clear(ctx.p, leaf, lobe, &mut ctx.stats.rays)) {
            return;
        }
        for (i, e) in per_normal.iter().enumerate().take(ctx.normals.len()) {
            ctx.acc[i] += e;
        }
    }

    /// Whether group `g` carries any flux in colour `c` (loaded or unloaded).
    fn has_channel_flux(&self, g: Group, c: usize) -> bool {
        match g {
            Group::Node(node) => self.tree.get(node).is_some_and(|s| s.channel_flux(c).is_ok_and(|f| f > 0)),
            Group::Slice { lo, hi, .. } => hi > lo,
        }
    }

    /// Whether group `g` has any unloaded coarse summary in colour `c`.
    fn has_unloaded(&self, g: Group, c: usize) -> bool {
        match g {
            Group::Node(node) => self.unloaded.get(&node).is_some_and(|f| f[c]),
            Group::Slice { .. } => false,
        }
    }

    /// Splits a group into the groups it is made of.
    fn children(&self, g: Group, c: usize) -> Vec<Group> {
        match g {
            Group::Node(node) if node.level > 0 && self.count(g, c, &[true; 7]) > 0 => {
                (0..8).map(|o| Group::Node(node.child(o))).filter(|&k| self.has_channel_flux(k, c)).collect()
            }
            Group::Node(node) if node.level > 0 => Vec::new(),
            Group::Node(node) => (0..7)
                .filter_map(|lobe| {
                    let n = self.leaves_of(node.key, c, lobe).len();
                    (n > 0).then_some(Group::Slice { chunk: node.key, lobe, lo: 0, hi: n })
                })
                .collect(),
            Group::Slice { chunk, lobe, lo, hi } => {
                let mid = lo + (hi - lo) / 2;
                vec![Group::Slice { chunk, lobe, lo, hi: mid }, Group::Slice { chunk, lobe, lo: mid, hi }]
            }
        }
    }

    /// Every face of the group, one by one.
    fn each_face(&self, g: Group, c: usize, f: &mut dyn FnMut(Leaf, usize)) {
        match g {
            Group::Slice { chunk, lobe, lo, hi } => {
                for &leaf in &self.leaves_of(chunk, c, lobe)[lo..hi] {
                    f(leaf, lobe);
                }
            }
            Group::Node(node) if node.level == 0 => {
                for lobe in 0..7 {
                    for &leaf in self.leaves_of(node.key, c, lobe) {
                        f(leaf, lobe);
                    }
                }
            }
            Group::Node(node) => {
                for o in 0..8 {
                    let child = Group::Node(node.child(o));
                    if self.count(child, c, &[true; 7]) > 0 {
                        self.each_face(child, c, f);
                    }
                }
            }
        }
    }

    /// The lobes whose faces point at the point, judged from the centroid.
    fn facing(info: &Info, p: [f64; 3]) -> [bool; 7] {
        let mut which = [true; 7];
        for lobe in Lobe::FACES {
            let n = lobe.normal();
            let s: f64 = (0..3).map(|a| n[a] as f64 * (p[a] - info.x[a])).sum();
            which[lobe.index()] = s > 0.0;
        }
        which
    }

    /// Whether the point sees a lobe centroid (for an unloaded coarse summary node): a ray to the
    /// air side half a voxel in front of it.
    fn clear_point(&self, p: [f64; 3], pos: [f64; 3], lobe: usize, rays: &mut u64) -> bool {
        let Some(occupancy) = self.occupancy else { return true };
        let target = if lobe == 6 {
            pos
        } else {
            let n = Lobe::ALL[lobe].normal();
            let step = 0.5 * self.params.pitch;
            [0, 1, 2].map(|a| pos[a] + n[a] as f64 * step)
        };
        let target_cell =
            [0, 1, 2].map(|a| ((pos[a] - self.params.origin[a]) / self.params.pitch).floor() as i64);
        *rays += 1;
        let cast = occupancy.cast(
            Vec3::new(p[0], p[1], p[2]),
            Vec3::new(target[0] - p[0], target[1] - p[1], target[2] - p[2]),
            1.0,
        );
        match cast.hit {
            None => !cast.stopped,
            Some(hit) => lobe == 6 && hit.cell == target_cell,
        }
    }

    /// One colour's light of a group at `ctx.p`, added to `ctx.acc`.
    fn eval(&self, g: Group, c: usize, ctx: &mut Ctx<'_>) {
        if !self.has_channel_flux(g, c) {
            return;
        }
        let total = self.count(g, c, &[true; 7]);
        let mixed_unloaded = self.has_unloaded(g, c);
        if !mixed_unloaded && total <= DIRECT {
            self.each_face(g, c, &mut |leaf, lobe| self.add_leaf(leaf, lobe, ctx));
            return;
        }
        let Some(info) = self.info(g, c) else { return };
        if total == 0 {
            // Pure unloaded coarse summary node: no finer children loaded, so evaluate as a node.
            let which = Self::facing(&info, ctx.p);
            if !(0..7).any(|l| which[l] && info.weights[l] > 0.0) {
                return;
            }
            let shadowed = ctx.shadows && self.occupancy.is_some() && !ctx.count_only;
            if !shadowed {
                self.add_node(&info, ctx);
                return;
            }
            let (mut lit, mut asked) = (0usize, 0usize);
            for (l, &on) in which.iter().enumerate() {
                if on && info.weights[l] > 0.0 {
                    lit += usize::from(self.clear_point(ctx.p, info.lobe_x[l], l, &mut ctx.stats.rays));
                    asked += 1;
                }
            }
            if lit == asked {
                self.add_node(&info, ctx);
            } else if lit > 0 {
                ctx.stats.nodes += 1;
                let vis = lit as f64 / asked as f64;
                for (i, &n) in ctx.normals.iter().enumerate() {
                    ctx.acc[i] += node_irradiance(ctx.p, n, &info.lobe_x, &info.weights) * vis;
                }
            }
            return;
        }
        if !self.usable(&info, ctx) {
            for k in self.children(g, c) {
                self.eval(k, c, ctx);
            }
            return;
        }
        // Usable: the faces on one side of every plane through the point, so the lobes that face
        // it are the same for all of them.
        let which = Self::facing(&info, ctx.p);
        let facing = self.count(g, c, &which);
        let has_facing_flux = (0..7).any(|l| which[l] && info.weights[l] > 0.0);
        if !has_facing_flux || (!mixed_unloaded && facing == 0) {
            return;
        }
        let shadowed = ctx.shadows && self.occupancy.is_some() && !ctx.count_only;
        if !shadowed {
            self.add_node(&info, ctx);
            return;
        }
        let missing_loaded = mixed_unloaded
            && (0..7).any(|l| {
                if !which[l] || info.weights[l] <= 0.0 {
                    return false;
                }
                let mut only = [false; 7];
                only[l] = true;
                self.count(g, c, &only) == 0
            });
        if mixed_unloaded && (facing <= DIRECT || missing_loaded) {
            for k in self.children(g, c) {
                self.eval(k, c, ctx);
            }
            return;
        }
        if facing <= DIRECT {
            for i in 0..facing {
                if let Some((leaf, lobe)) = self.nth(g, c, &which, i) {
                    self.add_leaf(leaf, lobe, ctx);
                }
            }
            return;
        }
        // Rays for each lobe that faces the point: the faces of one lobe are one run, ordered along
        // the tree, and a shadow's edge crosses a run once; so a run sampled at both of its ends
        // and between cannot hide an edge from them.
        let strata = self.params.strata.max(1);
        let (mut lit, mut asked) = (0, 0);
        for lobe in (0..7).filter(|&l| which[l]) {
            let mut only = [false; 7];
            only[lobe] = true;
            let n = self.count(g, c, &only);
            if n == 0 {
                continue;
            }
            for j in 0..strata {
                let k = if strata == 1 { (n - 1) / 2 } else { j * (n - 1) / (strata - 1) };
                let (leaf, lobe) = self.nth(g, c, &only, k).expect("a rank below the count");
                lit += usize::from(self.clear(ctx.p, leaf, lobe, &mut ctx.stats.rays));
                asked += 1;
            }
        }
        if lit == asked {
            self.add_node(&info, ctx);
        } else if lit > 0 {
            for k in self.children(g, c) {
                self.eval(k, c, ctx);
            }
        }
    }

    /// One colour at one point, with the cap raising `ε`.
    fn channel(&self, c: usize, p: [f64; 3], normals: &[[f64; 3]], acc: &mut [f64], stats: &mut Stats) {
        let mut roots: Vec<Group> = self
            .tree
            .level(usize::from(self.top))
            .map(|(n, _)| Group::Node(n))
            .filter(|&g| self.has_channel_flux(g, c))
            .collect();
        roots.sort_by_key(|g| match g {
            Group::Node(n) => n.key,
            Group::Slice { chunk, .. } => *chunk,
        });
        let mut epsilon = self.params.epsilon;
        let mut over_cap = false;
        // The cut at `ε`, counted without rays; raised while it is over the cap.
        for _ in 0..64 {
            let mut probe = Ctx {
                p,
                normals,
                epsilon,
                count_only: true,
                shadows: false,
                acc: Vec::new(),
                stats: Stats::default(),
            };
            for &g in &roots {
                self.eval(g, c, &mut probe);
            }
            if probe.stats.nodes as usize <= self.params.max_nodes {
                over_cap = false;
                break;
            }
            over_cap = true;
            epsilon *= 2.0;
        }
        let mut ctx = Ctx {
            p,
            normals,
            epsilon,
            count_only: false,
            shadows: self.params.shadows,
            acc: vec![0.0; normals.len()],
            stats: Stats::default(),
        };
        for &g in &roots {
            self.eval(g, c, &mut ctx);
        }
        for (a, e) in acc.iter_mut().zip(&ctx.acc) {
            *a = *e;
        }
        ctx.stats.epsilon = epsilon;
        ctx.stats.over_cap = over_cap;
        stats.merge(&ctx.stats);
    }

    /// The irradiance at `p` on a surface of unit normal `n`, linear RGB.
    ///
    /// Rays start at `p`: a point on a surface must be given a little in front of it.
    #[must_use]
    pub fn irradiance(&self, p: [f64; 3], n: [f64; 3]) -> ([f64; 3], Stats) {
        let mut out = [0.0; 3];
        let mut stats = Stats { epsilon: self.params.epsilon, ..Stats::default() };
        for (c, slot) in out.iter_mut().enumerate() {
            let mut acc = [0.0];
            self.channel(c, p, &[n], &mut acc, &mut stats);
            *slot = acc[0];
        }
        (out, stats)
    }

    /// The ambient cube at `p`: the irradiance of each of the six axis normals.
    #[must_use]
    pub fn ambient_cube(&self, p: [f64; 3]) -> AmbientCube {
        let normals = Lobe::FACES.map(|l| l.normal().map(|v| v as f64));
        let mut faces = [[0.0; 3]; 6];
        let mut stats = Stats { epsilon: self.params.epsilon, ..Stats::default() };
        for c in 0..3 {
            let mut acc = [0.0; 6];
            self.channel(c, p, &normals, &mut acc, &mut stats);
            for (face, &e) in faces.iter_mut().zip(&acc) {
                face[c] = e;
            }
        }
        AmbientCube { faces, stats }
    }

    /// The ambient cube at each of `points`, on `threads` threads: the same bits for any number of
    /// them (each point is one piece of work, its sums in a fixed order).
    #[must_use]
    pub fn ambient_cubes(&self, points: &[[f64; 3]], threads: usize) -> Vec<AmbientCube> {
        cav_prof::span!(L1, "light.cubes");
        let next = AtomicUsize::new(0);
        let found: Mutex<Vec<(usize, AmbientCube)>> = Mutex::new(Vec::with_capacity(points.len()));
        let work = |_: usize| {
            let mut mine = Vec::new();
            loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                if at >= points.len() {
                    break;
                }
                mine.push((at, self.ambient_cube(points[at])));
            }
            found.lock().unwrap_or_else(PoisonError::into_inner).extend(mine);
        };
        let workers = threads.clamp(1, points.len().max(1));
        crate::pool::run(workers, workers, &work);
        let mut found = found.into_inner().unwrap_or_else(PoisonError::into_inner);
        found.sort_unstable_by_key(|(at, _)| *at);
        let out: Vec<AmbientCube> = found.into_iter().map(|(_, c)| c).collect();
        cav_prof::count!(work, "light.rays", out.iter().map(|c| c.stats.rays).sum::<u64>());
        cav_prof::count!(work, "light.cells", out.len() as u64);
        out
    }

    /// The reference: the irradiance at `p`, normal `n`, of **every face** one by one by the leaf
    /// evaluator, each with a ray of its own if `shadowed`: what the cut and the adaptive rays
    /// are measured against.
    #[must_use]
    pub fn brute_force(&self, p: [f64; 3], n: [f64; 3], shadowed: bool) -> [f64; 3] {
        let mut out = [0.0; 3];
        let normals = [n];
        for (c, slot) in out.iter_mut().enumerate() {
            let mut ctx = Ctx {
                p,
                normals: &normals,
                epsilon: 0.0,
                count_only: false,
                shadows: shadowed,
                acc: vec![0.0],
                stats: Stats::default(),
            };
            for &chunk in self.chunks.keys() {
                self.each_face(Group::Node(NodeKey::chunk(chunk)), c, &mut |leaf, lobe| {
                    self.add_leaf(leaf, lobe, &mut ctx);
                });
            }
            *slot = ctx.acc[0];
        }
        out
    }

    /// The normal-incidence irradiance of all the flux at `p` in each colour: `Σ Φ/(π d²)` over
    /// every face, the scale the cut's error is measured against.
    #[must_use]
    pub fn normal_incidence(&self, p: [f64; 3]) -> [f64; 3] {
        let mut out = [0.0; 3];
        for (c, slot) in out.iter_mut().enumerate() {
            for &chunk in self.chunks.keys() {
                self.each_face(Group::Node(NodeKey::chunk(chunk)), c, &mut |leaf, lobe| {
                    let cube = self.cube(leaf.cell);
                    let at = if lobe == 6 { cube.centre } else { cube.face_centre(Lobe::ALL[lobe]) };
                    let u = [0, 1, 2].map(|a| p[a] - at[a]);
                    let d2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                    if d2 > 0.0 {
                        *slot += leaf.flux as f64 * UNIT * self.params.pitch * self.params.pitch / d2;
                    }
                });
            }
        }
        out
    }
}

pub mod flat;
pub mod flood;
pub mod relight;
pub mod shadow;

pub use relight::{DirtyRegion, RelightControl, RelightEdit, RelightEditKind, RelightReport};

#[cfg(test)]
mod flat_shadow_tests;
#[cfg(test)]
mod flat_tests;
#[cfg(test)]
mod flood_tests;
#[cfg(test)]
mod relight_tests;
#[cfg(test)]
mod tests;
