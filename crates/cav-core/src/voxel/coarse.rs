//! Coarse matter that agrees with the mass (S25, `TASK-S25-56`; `docs/research/lod-transitions.md`
//! §5.2, §10.2, §11.3).
//!
//! A far brick used to say "occupied" wherever any piece reached a cell (`world::brick_of_pieces`:
//! any-cover), which puts a coarse surface up to a cell above the true one and swells every
//! building. A [`CoarseBrick`] says **how much** of each cell is matter, as the mean of its eight
//! children, built bottom-up from the finest chunks exactly as the world octree's `Summary` is, so
//! the mass in a coarse brick is the mass the gravity read uses for the same node (one cut
//! description, `TASK-S25-12`):
//!
//! - **fraction** `f`: the volume fraction of the cell that holds matter (`f32`, 0 to 1), the mean
//!   of the children's;
//! - **mass** `m`: kilograms in the cell, signed as the read's cubes are, the **sum** of the
//!   children's. `Σ m` over a brick is the node's `Summary.mass` to rounding (`LT-5`, `LT-12`);
//!   the `f ρ V` of the research note with `ρ` the cell's own mean density;
//! - **material**: the world material holding most of the cell's mass (ties: most volume, then the
//!   lower index); the few cells that hold several materials keep their tally ([`CoarseBrick::tally`]);
//! - **normal**: the outward unit normal as two bytes (octahedral), from the gradient of `f` over
//!   the cell's 3×3×3 neighbourhood inside the brick;
//! - **quadric**: for a cell with matter and a normal (a surface cell), the sum of the planes of the
//!   finest surface cells under it (Garland–Heckbert), sparse; its minimum is where a vertex
//!   goes (`TASK-S25-57`), its residual says whether the cell holds one surface or a feature;
//! - **error** `E`, metres: how far a viewer could tell the cell from the matter it stands for
//!   ([`CoarseError`]), monotone up the tree.
//!
//! Frames and units: a brick of level `k` and key `[x, y, z]` is the cube of `32 · 2^k` finest
//! cells whose lowest corner is `origin + side · key` (the world's frame: x east, y north, z up,
//! metres); cell `[i, j, k]` of a brick is entry `i + 32 j + 1024 k` of every per-cell array.
//! Masses are kilograms. This module holds no world: a brick is made from chunks and children
//! given to it. Allowed dependencies: `std` and the rest of `cav-core`.

use std::cell::RefCell;
use std::collections::BTreeMap;

use super::morton::decode;
use super::world::{BRICK_SIDE, Brick, Chunk, ChunkKey, WorldGrid, sub_index};

/// Cells along each side of a brick.
pub const SIDE: usize = BRICK_SIDE as usize;
/// Cells in a brick.
pub const CELLS: usize = SIDE * SIDE * SIDE;

/// The fraction at or above which a cell is drawn when the existing march draws a coarse brick
/// ([`CoarseBrick::to_brick`]): the iso-0.5 surface of the fraction field.
pub const DRAW_FRACTION: f32 = 0.5;

/// What `normal` holds where a cell has none (a uniform neighbourhood): a pair of bytes no
/// octahedral encoding produces (it lies outside the diamond).
pub const NO_NORMAL: [u8; 2] = [255, 0];

/// A cell's quadric counts as holding a feature, not one surface, when its residual (squared
/// distance in cells, summed over the planes it holds) is above this many squared cells per plane.
pub const FEATURE_RESIDUAL: f64 = 0.01;

/// The light of the world shader (`world_render.wgsl`, `shade`): towards the light, unnormalised.
const LIGHT: [f64; 3] = [-0.45, -0.55, 0.70];

/// The index of cell `[x, y, z]` of a brick.
#[must_use]
pub const fn index(cell: [usize; 3]) -> usize {
    cell[0] + SIDE * (cell[1] + SIDE * cell[2])
}

/// The cell `[x, y, z]` of index `i`.
#[must_use]
pub const fn cell_of(i: usize) -> [usize; 3] {
    [i % SIDE, (i / SIDE) % SIDE, i / (SIDE * SIDE)]
}

/// How far the drawn coarse matter may differ from what it stands for, metres (`§10.2`).
///
/// `E = max(geometry, swap, appearance, children)`, monotone: a parent's error is at least any child's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoarseError {
    /// The thickness of the symmetric difference between the brick's drawn shape (`f ≥ 0.5`) and
    /// its children's drawn shapes (the level-0 chunks', occupied where any sample is inside),
    /// plus the largest geometric error of the children: a sound chain, exact where the children
    /// are the finest matter (level 1). Metres.
    pub geometry: f32,
    /// `E_swap` (`TASK-S25-58`, note §10.2): the thickness of the symmetric difference between
    /// this brick's drawn shape and its children's alone (not chained to theirs): what a viewer
    /// sees change at the moment the selection replaces the brick by its children. It is the
    /// "own" part of [`Self::geometry`] (`geometry = swap + the largest child geometry`), so it
    /// never exceeds it and **no decision reads it**: [`CoarseError::total`] is unchanged by it.
    /// It is stored so the swap alone can be tested (`LT-10 (i)`) and reported. Metres.
    pub swap: f32,
    /// The side of the largest finer cell whose lit colour differs from its parent cell's by more
    /// than 1/255 (the mip-map rule: detail is lost only where it is resolvable). Metres.
    pub appearance: f32,
    /// The largest `max(geometry, appearance, children)` of any child. Metres.
    pub children: f32,
    /// The largest `max(appearance, children_app)` of any child, keeping appearance error monotone up
    /// the octree independently of geometry (`LT-9`, §10.7 `τ_app` degrade). Metres.
    pub children_app: f32,
}

impl CoarseError {
    /// `E`, metres: `max(E_geom, E_swap, E_app, children)`.
    #[must_use]
    pub fn total(&self) -> f32 {
        self.geometry.max(self.swap).max(self.appearance).max(self.children)
    }

    /// Monotone geometry+swap error `E_geom`, metres (`max(geometry, swap)` — `geometry` already
    /// includes `own + max(child.geometry)`).
    #[must_use]
    pub fn geom_total(&self) -> f32 {
        self.geometry.max(self.swap)
    }

    /// Monotone appearance error `E_app`, metres (`max(appearance, children_app)`).
    #[must_use]
    pub fn app_total(&self) -> f32 {
        self.appearance.max(self.children_app)
    }
}

/// A coarse brick: the matter of a `32³` block of cells of `2^level` finest cells, as fractions,
/// masses, materials, normals and quadrics. See the module's documentation.
#[derive(Clone, Debug, PartialEq)]
pub struct CoarseBrick {
    /// Its level: cells of `2^level` finest cells (0 is a chunk's own).
    pub level: u8,
    /// Where it is, in units of bricks of its level.
    pub key: ChunkKey,
    /// Volume fraction of each cell that is matter, 0 to 1.
    pub fraction: Vec<f32>,
    /// Mass in each cell, kg, signed.
    pub mass: Vec<f64>,
    /// The mass-majority world material of each cell (0 where it is empty).
    pub material: Vec<u8>,
    /// The outward normal of each cell, octahedral, [`NO_NORMAL`] where it has none.
    pub normal: Vec<[u8; 2]>,
    /// Cells that hold several materials: `(world material, mass kg, volume fraction)` of each,
    /// in ascending material order. A cell not listed holds one material, [`Self::material`].
    pub tally: BTreeMap<u32, Vec<(u8, f64, f32)>>,
    /// The plane sums of the surface cells (matter with a normal), in the brick's own cell
    /// units (cell `[0, 0, 0]` spans `0..1` along each axis), by cell index.
    pub quadric: BTreeMap<u32, Quadric>,
    /// What the brick's drawn shape may be wrong by.
    pub error: CoarseError,
    /// Whether every number here is the bottom-up sum from the finest chunks (and so agrees with
    /// the octree's `Summary` to rounding) or an estimate made by sampling the pieces where the
    /// exact build would cost too much (`LT-12` holds for exact bricks only).
    pub exact: bool,
}

impl CoarseBrick {
    /// An empty brick (every cell air).
    #[must_use]
    pub fn empty(level: u8, key: ChunkKey) -> Self {
        Self {
            level,
            key,
            fraction: vec![0.0; CELLS],
            mass: vec![0.0; CELLS],
            material: vec![0; CELLS],
            normal: vec![NO_NORMAL; CELLS],
            tally: BTreeMap::new(),
            quadric: BTreeMap::new(),
            error: CoarseError::default(),
            exact: true,
        }
    }

    /// Resident heap bytes owned by this coarse brick's dense cell arrays (`fraction`, `mass`,
    /// `material`, `normal`: 480 KiB at `32³`) plus its sparse `tally` and `quadric` B-trees (`PR-M2b`).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use std::mem::size_of;
        let ptr_overhead = 2 * size_of::<usize>();
        let tally_bytes: usize = self
            .tally
            .values()
            .map(|v| {
                size_of::<(u32, Vec<(u8, f64, f32)>)>()
                    + ptr_overhead
                    + v.capacity() * size_of::<(u8, f64, f32)>()
            })
            .sum();
        let quadric_bytes = self.quadric.len() * (size_of::<(u32, Quadric)>() + ptr_overhead);
        self.fraction.capacity() * size_of::<f32>()
            + self.mass.capacity() * size_of::<f64>()
            + self.material.capacity() * size_of::<u8>()
            + self.normal.capacity() * size_of::<[u8; 2]>()
            + tally_bytes
            + quadric_bytes
    }

    /// The level-0 brick of `chunk`: a finest cell's fraction is its leaf's `count / k³` of
    /// samples, its mass the leaf's mass shared evenly (a leaf is a uniform cube), `densities`
    /// the world materials' kg/m³.
    #[must_use]
    pub fn of_chunk(chunk: &Chunk, grid: &WorldGrid, densities: &[f64]) -> Self {
        let masses: Vec<(u32, u8, f64)> = chunk
            .tree
            .leaves
            .iter()
            .zip(chunk.cubes(grid, densities))
            .map(|(leaf, (_, mass, _))| (leaf.key, leaf.level, mass))
            .collect();
        Self::of_chunk_with_masses(chunk, grid, &masses)
    }

    /// As [`Self::of_chunk`] with the leaves' masses given: `(Morton key, level, mass kg)` of each
    /// mass leaf, which are what the gravity read sums (`World::read_leaves`'s cubes; they differ
    /// from the chunk's own leaves where a base is merged). The fractions and materials come from
    /// the chunk, the masses from `masses`, each shared evenly over the leaf's cells.
    #[must_use]
    pub fn of_chunk_with_masses(chunk: &Chunk, grid: &WorldGrid, masses: &[(u32, u8, f64)]) -> Self {
        let mut brick = Self::empty(0, chunk.key);
        let full = f64::from(u32::from(grid.supersample).pow(3));
        for leaf in &chunk.tree.leaves {
            let [cx, cy, cz] = decode(leaf.key).map(|v| v as usize);
            let side = 1usize << leaf.level;
            let f = (f64::from(leaf.count) / full) as f32;
            let m = chunk.material(leaf);
            for z in cz..cz + side {
                for y in cy..cy + side {
                    for x in cx..cx + side {
                        let i = index([x, y, z]);
                        brick.fraction[i] = f;
                        brick.material[i] = m;
                    }
                }
            }
        }
        for &(key, level, mass) in masses {
            let [cx, cy, cz] = decode(key).map(|v| v as usize);
            let side = 1usize << level;
            let share = mass / (side * side * side) as f64;
            for z in cz..cz + side {
                for y in cy..cy + side {
                    for x in cx..cx + side {
                        brick.mass[index([x, y, z])] += share;
                    }
                }
            }
        }
        brick.finish_surface(grid);
        brick
    }

    /// A brick of one material filling every cell: what a block wholly inside a piece is, made
    /// without voxelising it. `density` is the material's kg/m³.
    #[must_use]
    pub fn uniform(level: u8, key: ChunkKey, grid: &WorldGrid, material: u8, density: f64) -> Self {
        let mut brick = Self::empty(level, key);
        let cell = grid.pitch * f64::from(1u32 << level);
        brick.fraction.fill(1.0);
        brick.mass.fill(density * cell * cell * cell);
        brick.material.fill(material);
        // Every cell is identically 1.0, so every Sobel gradient is 0 and no surface plane exists.
        brick
    }

    /// The brick of `level` and `key` from its eight children, `children[o]` the one at octant
    /// `o = x + 2y + 4z` (`None` for air): each cell's fraction is the mean of its eight
    /// children's, its mass their sum, its material the mass-majority of theirs, its quadric the
    /// sum of theirs, its error [`CoarseError`] measured against them. `colours` are the world
    /// materials' sRGB. `None` when nothing is in it.
    #[must_use]
    pub fn of_children(
        level: u8,
        key: ChunkKey,
        children: &[Option<&CoarseBrick>; 8],
        grid: &WorldGrid,
        colours: &[[u8; 3]],
    ) -> Option<Self> {
        let mut brick = Self::empty(level, key);
        let mut any = false;
        let mut seen = vec![false; CELLS];
        let mut children_error = 0.0f32;
        let mut children_app = 0.0f32;
        for (octant, child) in children.iter().enumerate() {
            let Some(child) = child else { continue };
            debug_assert_eq!(child.level + 1, level);
            brick.exact &= child.exact;
            children_error = children_error.max(child.error.total());
            children_app = children_app.max(child.error.app_total());
            let o = [octant & 1, octant >> 1 & 1, octant >> 2 & 1];
            for z in 0..SIDE {
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        let ci = index([x, y, z]);
                        let f = child.fraction[ci];
                        let m = child.mass[ci];
                        if f == 0.0 && m == 0.0 {
                            continue;
                        }
                        any = true;
                        let p = index([(o[0] * SIDE + x) / 2, (o[1] * SIDE + y) / 2, (o[2] * SIDE + z) / 2]);
                        match child.tally.get(&(ci as u32)) {
                            Some(parts) => {
                                for &(pm, pmass, pf) in parts {
                                    brick.add_part(p, &mut seen, pm, pmass, pf);
                                }
                            }
                            None => brick.add_part(p, &mut seen, child.material[ci], m, f),
                        }
                    }
                }
            }
        }
        if !any {
            return None;
        }
        brick.settle_materials();
        brick.compute_normals();
        brick.error = brick.measure_error(children, grid, colours, children_error, children_app);
        brick.sum_quadrics(children);
        Some(brick)
    }

    /// What a finest-cell-scale surface needs after the fractions, masses and materials are set:
    /// normals and quadrics (the level-0 and uniform bricks have no children to sum from).
    fn finish_surface(&mut self, _grid: &WorldGrid) {
        self.compute_normals();
        self.own_quadrics();
    }

    /// Adds one child part (material `m`, mass `mass` kg, the child's volume fraction `f`) into
    /// cell `p` while the fractions are summed: the first material seen is held in `material`,
    /// a second turns the cell into a tally.
    fn add_part(&mut self, p: usize, seen: &mut [bool], m: u8, mass: f64, f: f32) {
        let share = f / 8.0;
        if !seen[p] {
            seen[p] = true;
            self.material[p] = m;
        } else if let Some(entry) = self.tally.get_mut(&(p as u32)) {
            match entry.iter_mut().find(|e| e.0 == m) {
                Some(e) => {
                    e.1 += mass;
                    e.2 += share;
                }
                None => entry.push((m, mass, share)),
            }
            self.fraction[p] += share;
            self.mass[p] += mass;
            return;
        } else if self.material[p] != m {
            let first = (self.material[p], self.mass[p], self.fraction[p]);
            self.tally.insert(p as u32, vec![first, (m, mass, share)]);
        }
        self.fraction[p] += share;
        self.mass[p] += mass;
    }

    /// Picks each cell's mass-majority material from its tally and drops the tallies of cells
    /// that hold one material.
    fn settle_materials(&mut self) {
        let mut mixed = BTreeMap::new();
        for (cell, mut parts) in std::mem::take(&mut self.tally) {
            parts.sort_by_key(|p| p.0);
            let best = parts.iter().fold(parts[0], |b, p| {
                let better = p.1.abs() > b.1.abs() || (p.1.abs() == b.1.abs() && p.2 > b.2);
                if better { *p } else { b }
            });
            self.material[cell as usize] = best.0;
            if parts.len() > 1 {
                mixed.insert(cell, parts);
            }
        }
        self.tally = mixed;
    }

    /// Fills `normal` from the gradient of `fraction` over each cell's 3×3×3 neighbourhood
    /// (Sobel weights 1-2-1; indices clamped at the brick's faces): the outward normal is the
    /// negative gradient, as matter has the higher fraction.
    #[allow(clippy::needless_range_loop)]
    pub fn compute_normals(&mut self) {
        const W: [f64; 3] = [1.0, 2.0, 1.0];
        let frac = &self.fraction;
        let stride_y = SIDE;
        let stride_z = SIDE * SIDE;
        let mut normals = vec![NO_NORMAL; CELLS];
        for z in 0..SIDE {
            let cz_lo = if z == 0 { 0 } else { z - 1 };
            let cz_hi = if z + 1 == SIDE { z } else { z + 1 };
            let inner_z = z > 0 && z + 1 < SIDE;
            for y in 0..SIDE {
                let cy_lo = if y == 0 { 0 } else { y - 1 };
                let cy_hi = if y + 1 == SIDE { y } else { y + 1 };
                let inner_yz = inner_z && y > 0 && y + 1 < SIDE;
                let row = stride_y * y + stride_z * z;
                for x in 0..SIDE {
                    let idx = row + x;
                    let f = frac[idx];
                    if inner_yz && x > 0 && x + 1 < SIDE {
                        let near = frac[idx - 1] != f
                            || frac[idx + 1] != f
                            || frac[idx - stride_y] != f
                            || frac[idx + stride_y] != f
                            || frac[idx - stride_z] != f
                            || frac[idx + stride_z] != f;
                        if !near {
                            continue;
                        }
                        let mut g = [0.0f64; 3];
                        for (ib, wb) in W.iter().enumerate() {
                            let oy = (ib as isize - 1) * stride_y as isize;
                            for (ic, wc) in W.iter().enumerate() {
                                let oz = (ic as isize - 1) * stride_z as isize;
                                let w = wb * wc;
                                let base = (idx as isize + oy + oz) as usize;
                                g[0] += w * (f64::from(frac[base + 1]) - f64::from(frac[base - 1]));
                                let base1 = (idx as isize + (ib as isize - 1) + oz) as usize;
                                g[1] += w
                                    * (f64::from(frac[base1 + stride_y]) - f64::from(frac[base1 - stride_y]));
                                let base2 = (idx as isize + (ib as isize - 1) + oy) as usize;
                                g[2] += w
                                    * (f64::from(frac[base2 + stride_z]) - f64::from(frac[base2 - stride_z]));
                            }
                        }
                        let n = [-g[0], -g[1], -g[2]];
                        if n.iter().map(|v| v * v).sum::<f64>() > 1e-12 {
                            normals[idx] = encode_normal(n);
                        }
                        continue;
                    }
                    let cx_lo = if x == 0 { 0 } else { x - 1 };
                    let cx_hi = if x + 1 == SIDE { x } else { x + 1 };
                    let near = frac[row + cx_lo] != f
                        || frac[row + cx_hi] != f
                        || frac[stride_y * cy_lo + stride_z * z + x] != f
                        || frac[stride_y * cy_hi + stride_z * z + x] != f
                        || frac[stride_y * y + stride_z * cz_lo + x] != f
                        || frac[stride_y * y + stride_z * cz_hi + x] != f;
                    if !near {
                        continue;
                    }
                    let zs = [cz_lo, z, cz_hi];
                    let ys = [cy_lo, y, cy_hi];
                    let xs = [cx_lo, x, cx_hi];
                    let mut g = [0.0f64; 3];
                    for (ib, wb) in W.iter().enumerate() {
                        for (ic, wc) in W.iter().enumerate() {
                            let w = wb * wc;
                            let r0 = stride_y * ys[ib] + stride_z * zs[ic];
                            g[0] += w * (f64::from(frac[r0 + cx_hi]) - f64::from(frac[r0 + cx_lo]));
                            let r1 = xs[ib] + stride_z * zs[ic];
                            g[1] += w
                                * (f64::from(frac[r1 + stride_y * cy_hi])
                                    - f64::from(frac[r1 + stride_y * cy_lo]));
                            let r2 = xs[ib] + stride_y * ys[ic];
                            g[2] += w
                                * (f64::from(frac[r2 + stride_z * cz_hi])
                                    - f64::from(frac[r2 + stride_z * cz_lo]));
                        }
                    }
                    let n = [-g[0], -g[1], -g[2]];
                    if n.iter().map(|v| v * v).sum::<f64>() > 1e-12 {
                        normals[idx] = encode_normal(n);
                    }
                }
            }
        }
        self.normal = normals;
    }

    /// A level-0 (or uniform) brick's quadrics: one plane per surface cell.
    pub(super) fn own_quadrics(&mut self) {
        self.quadric.clear();
        for i in 0..CELLS {
            if let Some(q) = self.plane_of(i) {
                self.quadric.insert(i as u32, q);
            }
        }
    }

    /// The plane the cell's fraction and normal describe, in the brick's cell units. A partial cell
    /// (`0 < f < 1`): through the point `s = (0.5 − f) / A` cells from its centre along the normal,
    /// `A` the cube's central cross-section for that normal (exact for an axis-aligned normal,
    /// about 3 % off for the diagonal; the quadric places a vertex, `TASK-S25-57` checks it). A
    /// full cell with a normal (it has air beside it): through the face it shows, `s = ½ max|nᵢ|`.
    /// An empty cell has none.
    fn plane_of(&self, i: usize) -> Option<Quadric> {
        let f = f64::from(self.fraction[i]);
        if f <= 0.0 {
            return None;
        }
        let n = decode_normal(self.normal[i])?;
        let big = n.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let s = if f >= 1.0 {
            0.5 * big
        } else {
            // `big` is the largest component of the unit normal, from 1 (axis-aligned) down to
            // 1/√3 = 0.577 (the cube's diagonal), so `a = 1/big` runs from 1 to √3. The cube's
            // central cross-section is 1 for a face and 3√3/4 = 1.299 (a hexagon) for the
            // diagonal; `area` interpolates linearly in `a` between the two (0.299 = 1.299 − 1).
            let a = 1.0 / big.max(0.577_350_269);
            let area = 1.0 + 0.299_038 * (a - 1.0) / (1.732_050_8 - 1.0);
            (0.5 - f) / area.max(1.0)
        };
        let [x, y, z] = cell_of(i);
        let c = [x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5];
        let p = [c[0] + n[0] * s, c[1] + n[1] * s, c[2] + n[2] * s];
        Some(Quadric::plane(n, p))
    }

    /// Sums the children's quadrics into this brick's, moved to its cell units (a child cell is
    /// half a cell here), and keeps a cell's own plane when it has no child quadric.
    fn sum_quadrics(&mut self, children: &[Option<&CoarseBrick>; 8]) {
        let mut sums: BTreeMap<u32, Quadric> = BTreeMap::new();
        for (octant, child) in children.iter().enumerate() {
            let Some(child) = child else { continue };
            let o = [octant & 1, octant >> 1 & 1, octant >> 2 & 1];
            for (&ci, q) in &child.quadric {
                let [x, y, z] = cell_of(ci as usize);
                let p = index([(o[0] * SIDE + x) / 2, (o[1] * SIDE + y) / 2, (o[2] * SIDE + z) / 2]);
                let moved = q.to_parent([o[0] as f64, o[1] as f64, o[2] as f64]);
                sums.entry(p as u32).and_modify(|s| s.add(&moved)).or_insert(moved);
            }
        }
        self.quadric = sums;
    }

    /// The error of this brick against its `children` (built; see [`CoarseError`]).
    fn measure_error(
        &self,
        children: &[Option<&CoarseBrick>; 8],
        grid: &WorldGrid,
        colours: &[[u8; 3]],
        children_error: f32,
        children_app: f32,
    ) -> CoarseError {
        let child_cell = grid.pitch * f64::from(1u32 << (self.level - 1));
        // Geometry: the symmetric difference of the drawn shapes at the children's resolution.
        let side = 2 * SIDE;
        let half = SIDE / 2;
        let mut diff = vec![false; side * side * side];
        let mut any_diff = false;
        for (octant, child) in children.iter().enumerate() {
            let [ox, oy, oz] = [octant & 1, (octant >> 1) & 1, (octant >> 2) & 1];
            let child_ref = *child;
            let threshold =
                if child_ref.is_some_and(|c| c.level == 0) { f32::MIN_POSITIVE } else { DRAW_FRACTION };
            for pz in 0..half {
                let fz0 = oz * SIDE + 2 * pz;
                for py in 0..half {
                    let fy0 = oy * SIDE + 2 * py;
                    for px in 0..half {
                        let p = index([ox * half + px, oy * half + py, oz * half + pz]);
                        let drawn = self.fraction[p] >= DRAW_FRACTION;
                        for dz in 0..2 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    let ci = index([2 * px + dx, 2 * py + dy, 2 * pz + dz]);
                                    let fine = child_ref.is_some_and(|c| c.fraction[ci] >= threshold);
                                    let d = fine != drawn;
                                    if d {
                                        any_diff = true;
                                        diff[(ox * SIDE + 2 * px + dx)
                                            + side * ((fy0 + dy) + side * (fz0 + dz))] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let own = if any_diff { thickness_voxels(&diff, [side; 3]) * child_cell } else { 0.0 };
        let geometry =
            (own + f64::from(children.iter().flatten().map(|c| c.error.geometry).fold(0.0, f32::max))) as f32;
        // Appearance: a child cell whose lit colour is not its parent cell's to within 1/255.
        let mut appearance = 0.0f64;
        for (octant, child) in children.iter().enumerate() {
            let Some(child) = child else { continue };
            let [ox, oy, oz] = [octant & 1, (octant >> 1) & 1, (octant >> 2) & 1];
            for pz in 0..half {
                for py in 0..half {
                    for px in 0..half {
                        let p = index([ox * half + px, oy * half + py, oz * half + pz]);
                        if self.fraction[p] <= 0.0 || self.normal[p] == NO_NORMAL {
                            continue;
                        }
                        let mut parent_lit: Option<[f64; 3]> = None;
                        for dz in 0..2 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    let ci = index([2 * px + dx, 2 * py + dy, 2 * pz + dz]);
                                    if child.fraction[ci] <= 0.0
                                        || child.normal[ci] == NO_NORMAL
                                        || (self.material[p] == child.material[ci]
                                            && self.normal[p] == child.normal[ci])
                                    {
                                        continue;
                                    }
                                    let a = match parent_lit {
                                        Some(v) => v,
                                        None => {
                                            let Some(pn) = decode_normal(self.normal[p]) else {
                                                continue;
                                            };
                                            let v = lit(colours, self.material[p], pn);
                                            parent_lit = Some(v);
                                            v
                                        }
                                    };
                                    let Some(cn) = decode_normal(child.normal[ci]) else {
                                        continue;
                                    };
                                    let b = lit(colours, child.material[ci], cn);
                                    if a.iter().zip(b).any(|(u, v)| (u - v).abs() > 1.0) {
                                        appearance = appearance.max(child_cell);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        CoarseError {
            geometry,
            swap: own as f32,
            appearance: appearance as f32,
            children: children_error,
            children_app,
        }
    }

    /// Moves this brick by what an edit did to the finest cells under it: for every finest cell
    /// of chunk brick `new` (the edited chunk, `None` for air) and `old` (what it was, `None` for
    /// air) that sits in this brick, the cell holding it gains `Δfraction / 8^level` and `Δmass`.
    /// For a sampled brick that cannot see the edit (`TASK-S25-56` review): the fractions are
    /// clamped to 0..1 and the normals and quadrics are made again.
    pub fn apply_fine_delta(
        &mut self,
        chunk: ChunkKey,
        new: Option<&CoarseBrick>,
        old: Option<&CoarseBrick>,
    ) {
        let side = (SIDE as i128) << self.level;
        let origin = [self.key.x, self.key.y, self.key.z].map(|k| i128::from(k) * side);
        let corner = [chunk.x, chunk.y, chunk.z].map(|k| i128::from(k) * SIDE as i128);
        let share = 0.125f64.powi(i32::from(self.level));
        let mut touched = false;
        for i in 0..CELLS {
            let (f_new, m_new) = new.map_or((0.0, 0.0), |b| (f64::from(b.fraction[i]), b.mass[i]));
            let (f_old, m_old) = old.map_or((0.0, 0.0), |b| (f64::from(b.fraction[i]), b.mass[i]));
            if f_new == f_old && m_new == m_old {
                continue;
            }
            let [x, y, z] = cell_of(i);
            let rel = [0, 1, 2].map(|a| corner[a] + [x, y, z][a] as i128 - origin[a]);
            if rel.iter().any(|&r| r < 0 || r >= side) {
                continue;
            }
            let cell = index(rel.map(|r| (r >> self.level) as usize));
            self.fraction[cell] =
                (f64::from(self.fraction[cell]) + (f_new - f_old) * share).clamp(0.0, 1.0) as f32;
            self.mass[cell] += m_new - m_old;
            touched = true;
        }
        if touched {
            self.compute_normals();
            self.own_quadrics();
        }
    }

    /// Total mass, kg: what the node's `Summary.mass` is, for an exact brick.
    #[must_use]
    pub fn total_mass(&self) -> f64 {
        self.mass.iter().sum()
    }

    /// Total volume of matter, m³: `Σ f · cell³`.
    #[must_use]
    pub fn volume(&self, grid: &WorldGrid) -> f64 {
        let cell = grid.pitch * f64::from(1u32 << self.level);
        self.fraction.iter().map(|&f| f64::from(f)).sum::<f64>() * cell * cell * cell
    }

    /// The outward unit normal of cell `i`, if it has one.
    #[must_use]
    pub fn normal_of(&self, i: usize) -> Option<[f64; 3]> {
        decode_normal(self.normal[i])
    }

    /// The residual of cell `i`'s quadric: its least squared distance from its planes, in cells²
    /// per plane (0 for one surface or an edge or a corner of planes that meet; above
    /// [`FEATURE_RESIDUAL`] where the cell holds a feature the planes do not agree on).
    #[must_use]
    pub fn residual(&self, i: usize) -> Option<f64> {
        let q = self.quadric.get(&(i as u32))?;
        let [x, y, z] = cell_of(i);
        Some(q.residual([x as f64 + 0.5, y as f64 + 0.5, z as f64 + 0.5]).1)
    }

    /// The existing renderer's brick of this one: a cell is occupied where its fraction is at
    /// least [`DRAW_FRACTION`], each 8³ sub-block takes the material holding most of its cells'
    /// mass. The first picture of the coarse matter (the march is unchanged). `None` when empty.
    #[must_use]
    pub fn to_brick(&self) -> Option<Brick> {
        let mut brick = Brick::empty(self.level, self.key);
        let mut tally = vec![BTreeMap::<u8, f64>::new(); 64];
        for i in 0..CELLS {
            if self.fraction[i] >= DRAW_FRACTION {
                let [x, y, z] = cell_of(i).map(|v| v as u32);
                brick.set([x, y, z]);
                *tally[sub_index([x, y, z])].entry(self.material[i]).or_insert(0.0) +=
                    self.mass[i].abs() + 1e-300;
            }
        }
        if brick.mask == 0 {
            return None;
        }
        for (s, t) in tally.iter().enumerate() {
            if let Some((&m, _)) = t.iter().fold(None, |b: Option<(&u8, &f64)>, e| match b {
                Some(x) if x.1 >= e.1 => Some(x),
                _ => Some(e),
            }) {
                brick.materials[s] = m;
            }
        }
        Some(brick)
    }
}

/// `colour` of `material` lit as the world shader lights a face with `normal`, in 8-bit units.
fn lit(colours: &[[u8; 3]], material: u8, normal: [f64; 3]) -> [f64; 3] {
    let base = colours.get(usize::from(material)).copied().unwrap_or([128; 3]);
    let l = (LIGHT[0] * LIGHT[0] + LIGHT[1] * LIGHT[1] + LIGHT[2] * LIGHT[2]).sqrt();
    let key = ((normal[0] * LIGHT[0] + normal[1] * LIGHT[1] + normal[2] * LIGHT[2]) / l).max(0.0);
    base.map(|c| f64::from(c) * (0.38 + 0.62 * key))
}

/// Packs a unit vector (not necessarily normalised on entry) as two bytes, octahedral.
#[must_use]
pub fn encode_normal(n: [f64; 3]) -> [u8; 2] {
    let s = n[0].abs() + n[1].abs() + n[2].abs();
    let (mut u, mut v) = (n[0] / s, n[1] / s);
    if n[2] < 0.0 {
        let (ou, ov) = (u, v);
        u = (1.0 - ov.abs()) * ou.signum_or_one();
        v = (1.0 - ou.abs()) * ov.signum_or_one();
    }
    let q = |t: f64| ((t.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
    [q(u), q(v)]
}

/// The unit vector two octahedral bytes stand for, `None` for [`NO_NORMAL`].
#[must_use]
pub fn decode_normal(b: [u8; 2]) -> Option<[f64; 3]> {
    if b == NO_NORMAL {
        return None;
    }
    let (u, v) = (f64::from(b[0]) / 127.5 - 1.0, f64::from(b[1]) / 127.5 - 1.0);
    let mut n = [u, v, 1.0 - u.abs() - v.abs()];
    if n[2] < 0.0 {
        let (ou, ov) = (n[0], n[1]);
        n[0] = (1.0 - ov.abs()) * ou.signum_or_one();
        n[1] = (1.0 - ou.abs()) * ov.signum_or_one();
    }
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    Some(n.map(|c| c / l))
}

trait SignumOrOne {
    fn signum_or_one(self) -> f64;
}
impl SignumOrOne for f64 {
    fn signum_or_one(self) -> f64 {
        if self < 0.0 { -1.0 } else { 1.0 }
    }
}

/// A sum of squared distances to planes, as the symmetric 4×4 matrix of `[x, y, z, 1]`: the
/// entries `xx xy xz xw yy yz yw zz zw ww`. Frame: a brick's cell units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quadric(pub [f32; 10]);

impl Quadric {
    /// The squared distance to the plane through `p` with unit normal `n`.
    #[must_use]
    pub fn plane(n: [f64; 3], p: [f64; 3]) -> Self {
        let e = -(n[0] * p[0] + n[1] * p[1] + n[2] * p[2]);
        let v = [n[0], n[1], n[2], e];
        Self::of_vector(v, 1.0)
    }

    #[allow(clippy::needless_range_loop)]
    fn of_vector(v: [f64; 4], w: f64) -> Self {
        let mut out = [0.0f32; 10];
        let mut k = 0;
        for a in 0..4 {
            for b in a..4 {
                out[k] = (w * v[a] * v[b]) as f32;
                k += 1;
            }
        }
        Self(out)
    }

    #[allow(clippy::needless_range_loop)]
    fn matrix(&self) -> [[f64; 4]; 4] {
        let mut m = [[0.0; 4]; 4];
        let mut k = 0;
        for a in 0..4 {
            for b in a..4 {
                m[a][b] = f64::from(self.0[k]);
                m[b][a] = m[a][b];
                k += 1;
            }
        }
        m
    }

    #[allow(clippy::needless_range_loop)]
    fn of_matrix(m: &[[f64; 4]; 4]) -> Self {
        let mut out = [0.0f32; 10];
        let mut k = 0;
        for a in 0..4 {
            for b in a..4 {
                out[k] = m[a][b] as f32;
                k += 1;
            }
        }
        Self(out)
    }

    /// Adds `other` (same frame).
    pub fn add(&mut self, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a += b;
        }
    }

    /// This quadric in the frame of the brick one level up, for the child at octant offset `o`
    /// (each 0 or 1): a child cell is half a parent cell, so a plane's offset halves, and its
    /// weight (the area of the cell it stands for) quarters.
    #[must_use]
    pub fn to_parent(&self, o: [f64; 3]) -> Self {
        let m = self.matrix();
        // v' = A v with A = [[I, 0], [-16 oᵀ, 1/2]]: e' = e/2 − 16 (o·n).
        let a = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-(SIDE as f64) / 2.0 * o[0], -(SIDE as f64) / 2.0 * o[1], -(SIDE as f64) / 2.0 * o[2], 0.5],
        ];
        let mut tmp = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                tmp[i][j] = (0..4).map(|k| a[i][k] * m[k][j]).sum();
            }
        }
        let mut out = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                out[i][j] = 0.25 * (0..4).map(|k| tmp[i][k] * a[j][k]).sum::<f64>();
            }
        }
        Self::of_matrix(&out)
    }

    /// The point minimising the sum (pulled gently towards `toward`, the cell's centre, where the
    /// planes leave a direction free) and the sum there, cells².
    #[must_use]
    pub fn residual(&self, toward: [f64; 3]) -> ([f64; 3], f64) {
        let m = self.matrix();
        let trace = m[0][0] + m[1][1] + m[2][2];
        let lambda = 1e-3 * trace + 1e-9;
        let mut a = [[0.0; 3]; 3];
        let mut b = [0.0; 3];
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] = m[i][j] + if i == j { lambda } else { 0.0 };
            }
            b[i] = -m[i][3] + lambda * toward[i];
        }
        let x = solve3(a, b).unwrap_or(toward);
        let v = [x[0], x[1], x[2], 1.0];
        let mut e = 0.0;
        for i in 0..4 {
            for j in 0..4 {
                e += v[i] * m[i][j] * v[j];
            }
        }
        (x, e.max(0.0))
    }
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-18 {
        return None;
    }
    let mut out = [0.0; 3];
    for (c, o) in out.iter_mut().enumerate() {
        let mut t = a;
        for r in 0..3 {
            t[r][c] = b[r];
        }
        let d = t[0][0] * (t[1][1] * t[2][2] - t[1][2] * t[2][1])
            - t[0][1] * (t[1][0] * t[2][2] - t[1][2] * t[2][0])
            + t[0][2] * (t[1][0] * t[2][1] - t[1][1] * t[2][0]);
        *o = d / det;
    }
    Some(out)
}

const STACK_EDT: usize = 64;

struct EdtScratch {
    d: Vec<f64>,
    line: Vec<f64>,
    out: Vec<f64>,
    v: Vec<usize>,
    z: Vec<f64>,
}

thread_local! {
    static EDT_SCRATCH: RefCell<EdtScratch> = const {
        RefCell::new(EdtScratch {
            d: Vec::new(),
            line: Vec::new(),
            out: Vec::new(),
            v: Vec::new(),
            z: Vec::new(),
        })
    };
}

/// The thickness, in voxels, of the set `set` (a `dims` grid, index `x + nx (y + ny z)`): twice
/// the largest distance from a member's centre to the nearest non-member's, less one voxel. A
/// slab `t` voxels thick has thickness `t`; a set of one voxel has 1; the empty set 0. This is
/// the width of a *visible extent of change* (§10.2): a surface moved by `δ` is a shell `δ` thick,
/// matter lost or air filled is as thick as it is. Exact (Felzenszwalb–Huttenlocher's squared
/// distance transform).
#[must_use]
pub fn thickness_voxels(set: &[bool], dims: [usize; 3]) -> f64 {
    assert_eq!(set.len(), dims[0] * dims[1] * dims[2], "set and dims must agree");
    if !set.iter().any(|&b| b) {
        return 0.0;
    }
    let big = 1e20f64;
    let [nx, ny, nz] = dims;
    EDT_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let EdtScratch { d, line: h_line, out: h_out, v: h_v, z: h_z } = &mut *scratch;
        // Squared distance to the nearest non-member; a grid with no non-member is bounded by the
        // brick's edge (the set reaching the edge is cut there, as every measurement here is).
        d.clear();
        d.extend(set.iter().map(|&b| if b { big } else { 0.0 }));
        let mut line_stack = [0.0f64; STACK_EDT];
        let mut out_stack = [0.0f64; STACK_EDT];
        let mut v_stack = [0usize; STACK_EDT];
        let mut z_stack = [0.0f64; STACK_EDT + 1];
        for axis in 0..3 {
            let (n, stride) = match axis {
                0 => (nx, 1),
                1 => (ny, nx),
                _ => (nz, nx * ny),
            };
            let (outer_a, outer_b) = match axis {
                0 => (ny, nz),
                1 => (nx, nz),
                _ => (nx, ny),
            };
            let (line, out, v, z) = if n <= STACK_EDT {
                (&mut line_stack[..n], &mut out_stack[..n], &mut v_stack[..n], &mut z_stack[..=n])
            } else {
                h_line.resize(n, 0.0);
                h_out.resize(n, 0.0);
                h_v.resize(n, 0);
                h_z.resize(n + 1, 0.0);
                (&mut h_line[..], &mut h_out[..], &mut h_v[..], &mut h_z[..])
            };
            for b in 0..outer_b {
                for a in 0..outer_a {
                    let base = match axis {
                        0 => a * nx + b * nx * ny,
                        1 => a + b * nx * ny,
                        _ => a + b * nx,
                    };
                    for (i, dst) in line.iter_mut().enumerate() {
                        *dst = d[base + i * stride];
                    }
                    edt_line_into(line, out, v, z);
                    for (i, &val) in out.iter().enumerate() {
                        d[base + i * stride] = val;
                    }
                }
            }
        }
        let m = d.iter().zip(set).filter(|(_, b)| **b).map(|(v, _)| *v).fold(0.0, f64::max);
        if m >= big {
            // No non-member anywhere: the set fills the grid; its thickness is the grid's.
            return nx.min(ny).min(nz) as f64;
        }
        // A ball centred on a voxel: twice its distance to the nearest non-member's centre, less the
        // voxel. Exact for an odd thickness; an even one is under-reported by one voxel (its ball is
        // centred between two voxels), which callers allow for.
        2.0 * m.sqrt() - 1.0
    })
}

/// One line of the squared distance transform of `f` (lower envelope of parabolas) written into `out`.
fn edt_line_into(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    v[0] = 0;
    let mut k = 0usize;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let mut s;
        loop {
            let p = v[k];
            s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
            if s <= z[k] {
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    let mut k = 0;
    for (q, o) in out.iter_mut().enumerate() {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let d = q as f64 - v[k] as f64;
        *o = d * d + f[v[k]];
    }
}

pub mod mesh;
mod source;
pub use source::{
    CoarseCache, CoarseSource, PieceSource, Probe, build, build_with_seed, probe_pieces, sample_pieces,
};

#[cfg(test)]
mod tests;
