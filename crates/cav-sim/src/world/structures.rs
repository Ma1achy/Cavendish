//! The 3D structure test scenes and their CPU fixtures (S25, `TASK-S25-62`;
//! `docs/research/lod-transitions.md` §11).
//!
//! The owner wants bridges, trees, arches and overhangs to keep their shape at every level of
//! detail. This module is the test bench for that, before any coarse rule is written: the seven
//! structures of [`cav_core::recipe::Structure`] voxelised at the finest pitch (0.1 m) by the
//! world's own generator, each as a [`Fixture`] (a dense occupancy grid on the ground, the
//! feature that must survive, and the gap that must stay open), the coarse rules the research
//! compares ([`Rule`]) and the measures the criteria use:
//!
//! - **`E`**, the thickness of the two-sided difference between a coarse shape and the fine
//!   matter ([`Fixture::e`]): twice the largest inscribed radius of the cells where they
//!   disagree, matter lost and matter added alike, metres;
//! - **the feature's own `E`** ([`Fixture::own_e`]): the same, inside the feature's neighbourhood
//!   only, the ground excluded;
//! - **air kept** ([`Fixture::air_kept`]): the share of the gap's air that stays air;
//! - **recall** ([`Fixture::recall`]): the share of the feature's fine matter the coarse shape
//!   still holds.
//!
//! **`LT-11`** ([`Fixture::lt11`]) passes at a level only if the gap is kept (at least
//! [`GAP_KEPT`] of its air stays air) **and** the feature is present (recall at least
//! [`RECALL`]) or the node's own stored `E` is at least [`HELD`] of the feature's thickness (the
//! selection then keeps that node fine). It applies at every level whose cell is at most a third
//! of the gap ([`Fixture::applies`]); a scene without a gap has the feature check at every
//! level.
//!
//! The coarse shapes are drawn at the fine grid (a cell of the coarse level repeated), so the
//! difference is taken cell by cell. Everything is `f64` arithmetic on dyadic numbers or integer
//! counts, so the verdicts are the same on every platform.
//!
//! Frames and units: the world's frame (x east, y north, z up), metres; a grid index counts
//! finest cells from the fixture's corner.

use cav_core::recipe::{Generator, Layer, Recipe, Structure};
use cav_core::voxel::world::{CHUNK_SIDE, ChunkKey, WorldGrid};

use cav_core::Vec3;

use super::recipe::LayerSpec;

/// The finest pitch the fixtures are voxelised at, metres.
pub const PITCH: f64 = 0.1;
/// The coarsening factors the levels use: cells of 0.2, 0.4, 0.8 and 1.6 m.
pub const FACTORS: [usize; 4] = [2, 4, 8, 16];
/// The share of a gap's air that must stay air for `LT-11`.
pub const GAP_KEPT: f64 = 0.95;
/// The recall of the feature's matter at which it counts as present.
pub const RECALL: f64 = 0.5;
/// The share of the feature's thickness its node's own `E` must reach to hold it fine.
pub const HELD: f64 = 0.8;
/// The ground under each fixture, metres thick.
pub const GROUND: f64 = 1.0;
/// The margin round a structure on the ground, metres (a multiple of the finest pitch).
const MARGIN: f64 = 1.0;

/// The gap between neighbouring structures in a row, metres.
pub const ROW_GAP: f64 = 4.0;

/// The seven structures laid out in a row along x, as recipe layers of one material, the first at
/// `origin` (the south-west-bottom corner of the bridge) and each [`ROW_GAP`] clear of the last:
/// bridge, tree, arch, overhang, wall, then the pole with the wire hung from its top. They stand
/// on whatever is below `origin[2]`: a plaza of the 3D town, or the `thin3d` scene's ground.
///
/// The row is [`row_length`] metres long and 10 m deep (the tree's 10 m is the widest).
#[must_use]
pub fn plaza_layers(material: u8, origin: [f64; 3]) -> Vec<LayerSpec> {
    let mut layers = Vec::new();
    let mut x = origin[0];
    for kind in cav_core::recipe::ALL_STRUCTURES {
        match kind {
            // The wire starts at the pole and hangs from its top, 0.1 m into it.
            Structure::Wire => {
                let at = [x, origin[1], origin[2] + Structure::Pole.size()[2] - kind.size()[2]];
                layers.push(LayerSpec::Structure { material, kind: kind.into(), at });
            }
            _ => {
                layers.push(LayerSpec::Structure {
                    material,
                    kind: kind.into(),
                    at: [x, origin[1], origin[2]],
                });
                // The wire shares the pole's place; the others are a gap apart.
                if kind != Structure::Pole {
                    x += kind.size()[0] + ROW_GAP;
                }
            }
        }
    }
    layers
}

/// The length of the row [`plaza_layers`] lays out along x, metres: the bridge, tree, arch,
/// overhang and wall with a gap after each, then the wire's 5 m (the pole stands at its start).
#[must_use]
pub fn row_length() -> f64 {
    use Structure::{Arch, Bridge, Overhang, Tree, Wall, Wire};
    [Bridge, Tree, Arch, Overhang, Wall].iter().map(|k| k.size()[0] + ROW_GAP).sum::<f64>() + Wire.size()[0]
}

/// A dense occupancy grid, `n` finest cells along x, y and z; a cell is matter or air.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grid {
    /// Cells along x, y and z.
    pub n: [usize; 3],
    cells: Vec<bool>,
}

impl Grid {
    /// An empty grid.
    #[must_use]
    pub fn new(n: [usize; 3]) -> Self {
        Self { n, cells: vec![false; n[0] * n[1] * n[2]] }
    }

    fn index(&self, at: [usize; 3]) -> usize {
        (at[0] * self.n[1] + at[1]) * self.n[2] + at[2]
    }

    /// Whether cell `at` is matter.
    #[must_use]
    pub fn get(&self, at: [usize; 3]) -> bool {
        self.cells[self.index(at)]
    }

    /// Sets cell `at`.
    pub fn set(&mut self, at: [usize; 3], value: bool) {
        let i = self.index(at);
        self.cells[i] = value;
    }

    /// The number of matter cells.
    #[must_use]
    pub fn count(&self) -> usize {
        self.cells.iter().filter(|c| **c).count()
    }

    /// A 64-bit digest of the grid's size and cells (FNV-1a over the packed bits): what a fixture is
    /// pinned by.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |b: u8| h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        for n in self.n {
            for b in (n as u64).to_le_bytes() {
                eat(b);
            }
        }
        for chunk in self.cells.chunks(8) {
            eat(chunk.iter().enumerate().fold(0u8, |acc, (i, c)| acc | (u8::from(*c) << i)));
        }
        h
    }

    /// Cell-wise `self ≠ other`.
    fn xor(&self, other: &Self) -> Self {
        Self { n: self.n, cells: self.cells.iter().zip(&other.cells).map(|(a, b)| a != b).collect() }
    }

    /// Cell-wise `self ∧ mask`.
    fn and(&self, mask: &Self) -> Self {
        Self { n: self.n, cells: self.cells.iter().zip(&mask.cells).map(|(a, b)| *a && *b).collect() }
    }
}

/// A coarse rule: how a cell of side `s` finest cells is drawn from the matter in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// The control: each column filled from the ground to its highest matter. Fills every gap.
    HeightField,
    /// Matter where at least half of the cell's cells are matter. Erases what is thin.
    Majority,
    /// Matter where any of the cell's cells is matter. Fills and swells.
    AnyCover,
    /// The fraction field (the mean of the cells) read at the cell centres, trilinearly, with the
    /// 0.5 iso-surface: the rule `docs/research/lod-transitions.md` §11 recommends.
    Fraction,
}

/// The four rules, the recommended one last.
pub const RULES: [Rule; 4] = [Rule::HeightField, Rule::Majority, Rule::AnyCover, Rule::Fraction];

/// `grid` drawn by `rule` at cells of `s` finest cells, as a grid of the same size.
///
/// # Panics
/// When a side of `grid` is not a multiple of `s`.
#[must_use]
pub fn coarsen(grid: &Grid, s: usize, rule: Rule) -> Grid {
    assert!(grid.n.iter().all(|n| n % s == 0), "grid {:?} is not a multiple of {s}", grid.n);
    let nc = [grid.n[0] / s, grid.n[1] / s, grid.n[2] / s];
    let mut count = vec![0u32; nc[0] * nc[1] * nc[2]];
    let cell = |c: [usize; 3]| (c[0] * nc[1] + c[1]) * nc[2] + c[2];
    for x in 0..grid.n[0] {
        for y in 0..grid.n[1] {
            for z in 0..grid.n[2] {
                if grid.get([x, y, z]) {
                    count[cell([x / s, y / s, z / s])] += 1;
                }
            }
        }
    }
    let total = (s * s * s) as u32;
    let mut out = Grid::new(grid.n);
    match rule {
        Rule::Majority | Rule::AnyCover => {
            for x in 0..grid.n[0] {
                for y in 0..grid.n[1] {
                    for z in 0..grid.n[2] {
                        let c = count[cell([x / s, y / s, z / s])];
                        out.set([x, y, z], if rule == Rule::AnyCover { c > 0 } else { 2 * c >= total });
                    }
                }
            }
        }
        Rule::HeightField => {
            for x in 0..grid.n[0] {
                for y in 0..grid.n[1] {
                    let top = (0..nc[2]).rev().find(|&cz| count[cell([x / s, y / s, cz])] > 0);
                    for z in 0..grid.n[2] {
                        out.set([x, y, z], top.is_some_and(|t| z / s <= t));
                    }
                }
            }
        }
        Rule::Fraction => {
            // The cell centres' trilinear interpolation of the means, clamped at the edge: all
            // dyadic, so exact in f64 and the same on every platform.
            let lerp = |i: usize, axis: usize| -> (usize, usize, f64) {
                let u = (i as f64 + 0.5) / s as f64 - 0.5;
                let u = u.max(0.0).min((nc[axis] - 1) as f64);
                let i0 = u.floor() as usize;
                (i0, (i0 + 1).min(nc[axis] - 1), u - i0 as f64)
            };
            let mean = |c: [usize; 3]| f64::from(count[cell(c)]) / f64::from(total);
            for x in 0..grid.n[0] {
                let (x0, x1, wx) = lerp(x, 0);
                for y in 0..grid.n[1] {
                    let (y0, y1, wy) = lerp(y, 1);
                    for z in 0..grid.n[2] {
                        let (z0, z1, wz) = lerp(z, 2);
                        let mut v = 0.0;
                        for (cx, ax) in [(x0, 1.0 - wx), (x1, wx)] {
                            for (cy, ay) in [(y0, 1.0 - wy), (y1, wy)] {
                                for (cz, az) in [(z0, 1.0 - wz), (z1, wz)] {
                                    v += ax * ay * az * mean([cx, cy, cz]);
                                }
                            }
                        }
                        out.set([x, y, z], v >= 0.5);
                    }
                }
            }
        }
    }
    out
}

/// The thickness of `mask`, metres: twice the largest distance from a cell of it to the nearest
/// cell outside it, less one cell (so a single cell is 0.1 m, a slab of `k` cells `k` cells).
/// Zero for an empty mask. The distance is exact Euclidean (Felzenszwalb and Huttenlocher's
/// separable transform); the grid's edge is not a boundary.
#[must_use]
pub fn thickness(mask: &Grid) -> f64 {
    if mask.count() == 0 {
        return 0.0;
    }
    const FAR: f64 = 1.0e12;
    let [nx, ny, nz] = mask.n;
    let mut d: Vec<f64> = mask.cells.iter().map(|m| if *m { FAR } else { 0.0 }).collect();
    let stride = [ny * nz, nz, 1];
    for (axis, len) in [nx, ny, nz].into_iter().enumerate() {
        let mut line = vec![0.0; len];
        let mut out = vec![0.0; len];
        for a in 0..[nx, ny, nz][(axis + 1) % 3] {
            for b in 0..[nx, ny, nz][(axis + 2) % 3] {
                let base = a * stride[(axis + 1) % 3] + b * stride[(axis + 2) % 3];
                for (i, v) in line.iter_mut().enumerate() {
                    *v = d[base + i * stride[axis]];
                }
                squared_distance_1d(&line, &mut out);
                for (i, v) in out.iter().enumerate() {
                    d[base + i * stride[axis]] = *v;
                }
            }
        }
    }
    let largest = d.iter().fold(0.0f64, |m, v| m.max(*v)).sqrt();
    (2.0 * largest - 1.0) * PITCH
}

/// One line of the squared-distance transform: `out[i] = min_j (f[j] + (i − j)²)`.
fn squared_distance_1d(f: &[f64], out: &mut [f64]) {
    let n = f.len();
    let mut v = vec![0usize; n]; // parabolas' vertices
    let mut z = vec![0.0f64; n + 1]; // the boundaries between them
    let mut k = 0usize;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let mut s;
        loop {
            let p = v[k];
            s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
            if s <= z[k] {
                k -= 1; // z[0] is −∞, so k never goes below 0
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for (q, o) in out.iter_mut().enumerate() {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        *o = (q as f64 - p as f64).powi(2) + f[p];
    }
}

/// A box of cells, `lo` inclusive to `hi` exclusive, as indices from the fixture's corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// The lowest cell.
    pub lo: [usize; 3],
    /// One past the highest cell.
    pub hi: [usize; 3],
}

impl Region {
    fn mask(&self, n: [usize; 3]) -> Grid {
        let mut g = Grid::new(n);
        for x in self.lo[0]..self.hi[0].min(n[0]) {
            for y in self.lo[1]..self.hi[1].min(n[1]) {
                for z in self.lo[2]..self.hi[2].min(n[2]) {
                    g.set([x, y, z], true);
                }
            }
        }
        g
    }
}

/// What a fixture holds to be kept.
#[derive(Clone, Debug, PartialEq)]
pub struct Feature {
    /// Its name: the deck, the ring, the slab, the trunk, the wall, the pole, the wire.
    pub name: &'static str,
    /// Its thickness, metres: what `E` must reach for its node to be held fine.
    pub thickness: f64,
    /// Where it is: the fine matter of the structure inside this box is the feature.
    pub region: Region,
}

/// The air that must stay air: the gap under a bridge, the arch's opening, the cave.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gap {
    /// Where it is.
    pub region: Region,
    /// Its smallest extent, metres: `LT-11` applies at cells up to a third of it.
    pub extent: f64,
}

/// One structure on its ground at the finest pitch, with what must be kept of it.
#[derive(Clone, Debug)]
pub struct Fixture {
    /// Which structure.
    pub kind: Structure,
    /// The fine matter: ground and structure.
    pub grid: Grid,
    /// The feature that must be present.
    pub feature: Feature,
    /// The gap that must stay open, if the structure has one.
    pub gap: Option<Gap>,
    /// The fine matter of the feature (the structure's matter inside the feature's region). Kept
    /// when [`Self::without_feature`] deletes it, so recall is of the original.
    feature_cells: Grid,
}

/// What `LT-11` found at one level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// The cell's side, metres.
    pub cell: f64,
    /// The whole scene's two-sided `E`, metres (the ground included).
    pub e: f64,
    /// The feature's own `E`, metres (the ground excluded).
    pub own_e: f64,
    /// The share of the gap's air kept, or `None` for a scene without a gap.
    pub air_kept: Option<f64>,
    /// The share of the feature's matter present.
    pub recall: f64,
    /// Matter in the drawn shape over matter in the fine one.
    pub volume_ratio: f64,
    /// Whether `LT-11` applies at this level ([`Fixture::applies`]).
    pub applies: bool,
}

/// The verdict of `LT-11` at one level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// The gap is kept (`true` when there is no gap, or the level is beyond a third of it).
    pub gap_kept: bool,
    /// The feature is present, or its node's `E` holds it fine.
    pub feature_kept: bool,
}

impl Verdict {
    /// Both held.
    #[must_use]
    pub const fn pass(self) -> bool {
        self.gap_kept && self.feature_kept
    }
}

/// The layers of one structure on a ground slab: the recipe the fixture voxelises, and the
/// scene `thin3d` places seven of.
#[must_use]
pub fn recipe_for(kind: Structure, lift: usize) -> (Recipe, [f64; 3], [f64; 3]) {
    let at = place(kind, lift);
    let size = kind.size();
    let extent = [at[0] + size[0] + MARGIN, at[1] + size[1] + MARGIN, at[2] + size[2] + 0.5];
    let ground = Layer::Slab {
        material: 0,
        lo: [0.0, 0.0, 0.0],
        hi: [extent[0], extent[1], GROUND + lift as f64 * PITCH],
    };
    let piece = Layer::Structure { material: 0, kind, at };
    (Recipe { seed: 1, layers: vec![piece, ground] }, at, extent)
}

/// Where a structure stands in its fixture: a margin in from the corner, on the ground (the wire
/// hangs 3 m above it), raised by `lift` finest cells (the ground thicker by as much), which moves
/// it against the coarse levels' cell faces.
#[must_use]
pub fn place(kind: Structure, lift: usize) -> [f64; 3] {
    let hang = if kind == Structure::Wire { 3.0 } else { 0.0 };
    [MARGIN, MARGIN, GROUND + hang + lift as f64 * PITCH]
}

impl Fixture {
    /// The fixture of `kind`, voxelised by the world's generator at [`PITCH`] and 2 samples a
    /// side, padded to a multiple of the coarsest cell (1.6 m).
    #[must_use]
    pub fn build(kind: Structure) -> Self {
        Self::build_lifted(kind, 0)
    }

    /// [`Self::build`] with the structure and its ground raised by `lift` finest cells against the
    /// grid of coarse cells: the same scene at another alignment. `lift` 0 is the research's
    /// (`thin3d_audit.py`: the ground's top and the structure's faces on whole metres).
    ///
    /// # Panics
    /// When the generator refuses its own recipe (a bug).
    #[must_use]
    pub fn build_lifted(kind: Structure, lift: usize) -> Self {
        let (recipe, at, extent) = recipe_for(kind, lift);
        let up = |m: f64| ((m / PITCH).ceil() as usize).div_ceil(16) * 16;
        let n = [up(extent[0]), up(extent[1]), up(extent[2])];
        let generator = Generator::new(&recipe).expect("the fixture's recipe is valid");
        let grid_spec = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 2 };
        let side = CHUNK_SIDE as usize;
        let mut grid = Grid::new(n);
        for kz in 0..n[2].div_ceil(side) {
            for ky in 0..n[1].div_ceil(side) {
                for kx in 0..n[0].div_ceil(side) {
                    let key = ChunkKey { x: kx as i64, y: ky as i64, z: kz as i64 };
                    let Some(chunk) = generator.chunk(&grid_spec, key).expect("a chunk of the fixture")
                    else {
                        continue;
                    };
                    let (counts, _) = chunk.expand();
                    for lz in 0..side {
                        for ly in 0..side {
                            for lx in 0..side {
                                let c = [kx * side + lx, ky * side + ly, kz * side + lz];
                                // Half the 2 × 2 × 2 samples, or more: a cell is matter.
                                if c[0] < n[0]
                                    && c[1] < n[1]
                                    && c[2] < n[2]
                                    && counts[lx + side * (ly + side * lz)] >= 4
                                {
                                    grid.set(c, true);
                                }
                            }
                        }
                    }
                }
            }
        }
        let cell = |m: f64| (m / PITCH).round() as usize;
        let region = |lo: [f64; 3], hi: [f64; 3]| Region {
            lo: [cell(at[0] + lo[0]), cell(at[1] + lo[1]), cell(at[2] + lo[2])],
            hi: [cell(at[0] + hi[0]), cell(at[1] + hi[1]), cell(at[2] + hi[2])],
        };
        let size = kind.size();
        let (feature, gap) = match kind {
            Structure::Bridge => (
                Feature { name: "deck", thickness: 1.0, region: region([0.0, 0.0, 3.0], [20.0, 8.0, 4.0]) },
                Some(Gap { region: region([1.0, 0.0, 0.0], [19.0, 8.0, 3.0]), extent: 3.0 }),
            ),
            Structure::Tree => (
                Feature { name: "trunk", thickness: 0.8, region: region([4.6, 4.6, 0.0], [5.4, 5.4, 5.9]) },
                None,
            ),
            Structure::Arch => (
                Feature { name: "ring", thickness: 0.8, region: region([0.0, 0.0, 0.0], size) },
                Some(Gap { region: region([1.8, 0.0, 0.0], [5.8, 2.0, 1.5]), extent: 1.5 }),
            ),
            Structure::Overhang => (
                Feature { name: "slab", thickness: 1.5, region: region([4.0, 0.0, 4.5], [7.0, 6.0, 6.0]) },
                Some(Gap { region: region([4.0, 0.0, 0.0], [7.0, 6.0, 4.5]), extent: 4.5 }),
            ),
            Structure::Wall => {
                (Feature { name: "wall", thickness: 0.3, region: region([0.0; 3], size) }, None)
            }
            Structure::Pole => {
                (Feature { name: "pole", thickness: 0.1, region: region([0.0; 3], size) }, None)
            }
            Structure::Wire => {
                (Feature { name: "wire", thickness: 0.1, region: region([0.0; 3], size) }, None)
            }
        };
        // The feature's cells: structure matter in the box, the ground excluded (the arch's box
        // starts at the ground's top, the others' at or above it).
        let feature_cells = grid.and(&feature.region.mask(n));
        Self { kind, grid, feature, gap, feature_cells }
    }

    /// The same scene with the feature deleted from the fine matter (the control: the gap is as
    /// open as before, the feature is gone, and recall is still of the original).
    #[must_use]
    pub fn without_feature(&self) -> Self {
        let mut out = self.clone();
        for x in 0..out.grid.n[0] {
            for y in 0..out.grid.n[1] {
                for z in 0..out.grid.n[2] {
                    if self.feature_cells.get([x, y, z]) {
                        out.grid.set([x, y, z], false);
                    }
                }
            }
        }
        out
    }

    /// The cells of feature matter in the fine grid.
    #[must_use]
    pub fn feature_count(&self) -> usize {
        self.feature_cells.count()
    }

    /// Whether `LT-11` applies at cells of `s` finest cells: always for a scene without a gap, and
    /// for one with a gap when the cell is at most a third of the gap.
    #[must_use]
    pub fn applies(&self, s: usize) -> bool {
        self.gap.is_none_or(|g| s as f64 * PITCH <= g.extent / 3.0 + 1e-9)
    }

    /// The whole scene's two-sided `E` of `coarse` against the fine matter, metres.
    #[must_use]
    pub fn e(&self, coarse: &Grid) -> f64 {
        thickness(&self.grid.xor(coarse))
    }

    /// The feature's own `E`: the two-sided difference inside the feature's box grown by one
    /// coarse cell of `s` finest cells, the ground slab excluded, metres.
    #[must_use]
    pub fn own_e(&self, coarse: &Grid, s: usize) -> f64 {
        let r = self.feature.region;
        let grow = |v: usize, up: bool, axis: usize| {
            if up { (v + s).min(self.grid.n[axis]) } else { v.saturating_sub(s) }
        };
        let near = Region {
            lo: [grow(r.lo[0], false, 0), grow(r.lo[1], false, 1), grow(r.lo[2], false, 2)],
            hi: [grow(r.hi[0], true, 0), grow(r.hi[1], true, 1), grow(r.hi[2], true, 2)],
        };
        let mut region = near.mask(self.grid.n);
        // The ground is the slab below GROUND: not the feature's.
        let ground_top = (GROUND / PITCH).round() as usize;
        for x in 0..self.grid.n[0] {
            for y in 0..self.grid.n[1] {
                for z in 0..ground_top {
                    region.set([x, y, z], false);
                }
            }
        }
        thickness(&self.grid.xor(coarse).and(&region))
    }

    /// The share of the gap's air that is air in `coarse`; `None` without a gap.
    #[must_use]
    pub fn air_kept(&self, coarse: &Grid) -> Option<f64> {
        let gap = self.gap?;
        let (mut air, mut kept) = (0usize, 0usize);
        for x in gap.region.lo[0]..gap.region.hi[0] {
            for y in gap.region.lo[1]..gap.region.hi[1] {
                for z in gap.region.lo[2]..gap.region.hi[2] {
                    // Air in the original scene: the feature's cells count as matter there.
                    if !self.grid.get([x, y, z]) && !self.feature_cells.get([x, y, z]) {
                        air += 1;
                        kept += usize::from(!coarse.get([x, y, z]));
                    }
                }
            }
        }
        Some(kept as f64 / air.max(1) as f64)
    }

    /// The share of the original feature's matter that is matter in `coarse`.
    #[must_use]
    pub fn recall(&self, coarse: &Grid) -> f64 {
        let total = self.feature_cells.count();
        self.feature_cells.and(coarse).count() as f64 / total.max(1) as f64
    }

    /// Everything measured at one level by `rule`.
    #[must_use]
    pub fn level(&self, rule: Rule, s: usize) -> Level {
        let coarse = coarsen(&self.grid, s, rule);
        Level {
            cell: s as f64 * PITCH,
            e: self.e(&coarse),
            own_e: self.own_e(&coarse, s),
            air_kept: self.air_kept(&coarse),
            recall: self.recall(&coarse),
            volume_ratio: coarse.count() as f64 / self.grid.count().max(1) as f64,
            applies: self.applies(s),
        }
    }

    /// `LT-11` at a level, with the node's stored `E` (metres) that would hold the feature: the
    /// measured [`Level::own_e`] for a node built honestly, or whatever a faulty node stores.
    #[must_use]
    pub fn lt11(&self, level: &Level, stored_e: f64) -> Verdict {
        Verdict {
            gap_kept: !level.applies || level.air_kept.is_none_or(|a| a >= GAP_KEPT),
            feature_kept: level.recall >= RECALL || stored_e >= HELD * self.feature.thickness,
        }
    }
}

#[cfg(test)]
mod surface;
#[cfg(test)]
mod tests;
