//! Smooth coarse surfaces (S25, `TASK-S25-57`; `docs/research/lod-transitions.md` §5.2 to §5.4, §11):
//! the mesh of a [`CoarseBrick`]'s iso-0.5 surface, one vertex a surface cell, in place of the cubic
//! quads of the greedy mesher.
//!
//! **The method.** Dual contouring of the fraction field with a manifold cell rule, surface nets
//! where the surface is smooth:
//!
//! - the *samples* are the cells' centres, each *inside* when its fraction is at least
//!   [`DRAW_FRACTION`]; a *dual cell* is the cube between eight neighbouring samples;
//! - a dual cell with both kinds of corner holds one vertex for each **connected piece of the
//!   surface in it** (Schaefer, Ju and Warren's manifold dual contouring: the crossing edges are
//!   joined face by face, and each piece, a loop, is a vertex). So a cell on a thin wall, on a
//!   saddle or on the junction of two sheets gets two or more vertices where the plain rule would
//!   pinch them into one; the mesh stays a manifold. On a face with two inside corners opposite
//!   each other (the ambiguous case) the inside corners are *separated*: matter does not bridge a
//!   diagonal, so a gap (the air under a bridge, the arch's opening) is never closed by the rule;
//! - a **crossing** on a grid edge is placed by the matter in its column: where four cells in a row run from matter
//!   to air (or back) the surface is as far along as their fractions sum to (exact for a plane at any tilt, since a cell's
//!   fraction is the mean height of the surface over its footprint), else by the linear crossing of the fraction at 0.5
//!   (off by up to 0.086 cell for a plane); its normal is the fraction's Sobel gradient, so it does not step with the cell grid;
//! - where a piece's crossing normals agree to [`FEATURE_COS`] it is a smooth surface and its vertex is the mass
//!   point of its crossings (a surface net); where they do not it holds a feature (a box's edge or corner) and the vertex
//!   is the minimiser of the quadratic error of its crossings' planes (a truncated eigen solve, pulled to the mass
//!   point where the planes leave a direction free) if that lies inside the dual cell, else the mass point. The planes
//!   are the crossings' own Hermite data, not the bricks' stored quadrics: those were tried and sharpened the corner no
//!   better, since a box edge's cell holds the blurred planes of the finest cells (`docs/slices/S25.md` §7);
//! - each edge of the sample grid where the inside changes gets one quad from the four dual cells around it, wound
//!   **counter-clockwise seen from outside** (the renderer's front face; `Face::Back` is culled),
//!   split along its shorter diagonal.
//!
//! **Bricks tile.** A brick owns the grid edges that start at its own samples, and so the quads over them; the
//! quads at its faces use vertices of the dual cells in the neighbouring bricks, made here again
//! from the same samples in the same order, so the two bricks put the same vertex in the same place to the bit
//! (a [`Neighbourhood`] holds the 26 neighbours that are made; an absent one is air). The window of samples is
//! `32 + 2 · 2` wide: two more on each side, for the gradient at the outermost corners.
//!
//! **A vertex** ([`SurfaceVertex`]) holds its place (cell units, from the brick's lowest corner), a normal
//! (octahedral, from the fraction's Sobel gradient at the crossings, so it does not step with the cell
//! grid), the colour of the mass-majority material of its inside corners, and **its parent's** place, normal
//! and colour: the vertex of the dual cell one level up that contains this one's cell (vertex clustering, Rossignac and
//! Borrel 1993; [`SurfaceMesh::link_parent`]). The geomorph of `TASK-S25-59` moves `p = mix(v, v_p, m)`.
//! A vertex whose parent cell holds no surface (a feature thinner than a coarse cell) is flagged
//! [`FLAG_NO_PARENT`] and is its own parent.
//!
//! Frames and units: positions are in the brick's **cell units** (one level-`k` cell is `2^k` finest cells), origin
//! the brick's lowest corner, axes the world's (x east, y north, z up); the first cell's centre is `(0.5, 0.5, 0.5)`.
//! Colours are sRGB bytes. Only `+ − × ÷ √` are used (no sine, logarithm or arc tangent), so the same samples
//! give the same bits on every platform. Allowed dependencies: `std` and the rest of `cav-core`.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::{CoarseBrick, DRAW_FRACTION, SIDE, encode_normal};
use crate::voxel::world::ChunkKey;

/// How far the window of samples reaches past the brick on each side, cells.
pub const PAD: usize = 2;
/// The window's side, samples.
const WINDOW: usize = SIDE + 2 * PAD;
/// Samples in the window.
const WINDOW_CELLS: usize = WINDOW * WINDOW * WINDOW;
/// The dual cells of the window: `33` along each axis (their lowest corners run `−1..=31`).
const DUALS: usize = SIDE + 1;

/// A piece whose crossing normals all lie within the angle whose cosine this is (about 18°) of their
/// mean is a smooth surface and takes the mass point; otherwise it holds a feature and takes the
/// quadratic-error minimiser.
pub const FEATURE_COS: f64 = 0.95;
/// Eigenvalues of the quadratic error's matrix (unit normals, so they sum to the number of crossings)
/// below this are not inverted: the solve stays at the mass point along those directions.
const EIGEN_CUTOFF: f64 = 0.1;

/// The vertex has no parent vertex: its parent's dual cell holds no surface (`flags`).
pub const FLAG_NO_PARENT: u8 = 1;
/// The vertex was placed by the quadratic-error minimiser, not the mass point (`flags`).
pub const FLAG_FEATURE: u8 = 2;
/// The vertex is one of several in its dual cell (a thin wall, a saddle, a sheet junction) (`flags`).
pub const FLAG_SPLIT: u8 = 4;

const NONE: u32 = u32::MAX;

/// A vertex of a coarse surface. See the module's documentation for frames and units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceVertex {
    /// Where it is, brick cell units.
    pub position: [f32; 3],
    /// The outward unit normal, octahedral ([`encode_normal`]).
    pub normal: [u8; 2],
    /// The colour of the cell's mass-majority material, sRGB.
    pub colour: [u8; 3],
    /// The dual cell this vertex is in: the cell units of its lowest sample, from the brick's lowest cell
    /// (`−1..=31`).
    pub cell: [i8; 3],
    /// [`FLAG_NO_PARENT`], [`FLAG_FEATURE`], [`FLAG_SPLIT`].
    pub flags: u8,
    /// The parent vertex's place, in **this** brick's cell units (so the morph needs no frame change).
    pub parent_position: [f32; 3],
    /// The parent vertex's normal.
    pub parent_normal: [u8; 2],
    /// The parent vertex's colour.
    pub parent_colour: [u8; 3],
}

/// The bytes a vertex takes on the GPU: nine words (36 B). See [`SurfaceMesh::pack`].
pub const PACKED_WORDS: usize = 9;

/// A coarse brick's surface: vertices and counter-clockwise triangles.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceMesh {
    /// The brick's level (cells of `2^level` finest cells).
    pub level: u8,
    /// The brick's key, in bricks of its level.
    pub key: ChunkKey,
    /// The vertices, in the order of the dual cells (z, then y, then x) and of each cell's pieces.
    pub vertices: Vec<SurfaceVertex>,
    /// Three indices a triangle, counter-clockwise seen from outside.
    pub indices: Vec<u32>,
}

impl SurfaceMesh {
    /// Triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// The mesh packed for the vertex arena: per vertex [`PACKED_WORDS`] words —
    /// `position.xyz` (`f32` bits), `normal` and `parent_normal` (two bytes each, one word), `colour` and
    /// `flags` (three bytes and one), `parent_position.xyz`, `parent_colour` (three bytes, one spare).
    #[must_use]
    pub fn pack(&self) -> Vec<[u32; PACKED_WORDS]> {
        self.vertices
            .iter()
            .map(|v| {
                let n = u32::from(v.normal[0])
                    | u32::from(v.normal[1]) << 8
                    | u32::from(v.parent_normal[0]) << 16
                    | u32::from(v.parent_normal[1]) << 24;
                let c = u32::from(v.colour[0])
                    | u32::from(v.colour[1]) << 8
                    | u32::from(v.colour[2]) << 16
                    | u32::from(v.flags) << 24;
                let pc = u32::from(v.parent_colour[0])
                    | u32::from(v.parent_colour[1]) << 8
                    | u32::from(v.parent_colour[2]) << 16;
                [
                    v.position[0].to_bits(),
                    v.position[1].to_bits(),
                    v.position[2].to_bits(),
                    n,
                    c,
                    v.parent_position[0].to_bits(),
                    v.parent_position[1].to_bits(),
                    v.parent_position[2].to_bits(),
                    pc,
                ]
            })
            .collect()
    }

    /// The volume enclosed by the triangles, cell units³, by the divergence theorem about
    /// `origin` (added to every vertex first). A closed mesh has the same volume about any origin; the
    /// meshes of bricks that tile a closed surface sum to its volume when each is given its own brick
    /// corner as `origin`.
    #[must_use]
    pub fn signed_volume(&self, origin: [f64; 3]) -> f64 {
        let at = |i: u32| {
            let p = self.vertices[i as usize].position;
            [f64::from(p[0]) + origin[0], f64::from(p[1]) + origin[1], f64::from(p[2]) + origin[2]]
        };
        self.indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let (a, b, c) = (at(t[0]), at(t[1]), at(t[2]));
                (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum()
    }

    /// The unit normal of triangle `t` (counter-clockwise), `None` for a zero-area one.
    #[must_use]
    pub fn face_normal(&self, t: usize) -> Option<[f64; 3]> {
        let p = |i: usize| self.vertices[self.indices[3 * t + i] as usize].position.map(f64::from);
        let (a, b, c) = (p(0), p(1), p(2));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        (l > 1e-12).then(|| n.map(|c| c / l))
    }

    /// Links every vertex to its parent vertex in `parent`, the mesh of the brick one level up that
    /// contains this one (`parent.level == self.level + 1`, its key this key halved, rounding down).
    ///
    /// The parent of a vertex is the vertex of the parent's dual cell `⌊cell / 2⌋` (the cell of
    /// the coarser grid that holds this cell's centre; on a boundary between two, the lower); if that cell holds several
    /// the nearest, and if it holds none the nearest vertex of the 26 cells around it; if there are none,
    /// the vertex is its own parent and carries [`FLAG_NO_PARENT`]. Positions are converted to this brick's cell
    /// units.
    ///
    /// # Panics
    /// When `parent` is not the next level up over this brick.
    pub fn link_parent(&mut self, parent: &Self) {
        assert_eq!(parent.level, self.level + 1, "the parent is one level up");
        let half = |k: i64| k.div_euclid(2);
        assert!(
            [self.key.x, self.key.y, self.key.z].map(half) == [parent.key.x, parent.key.y, parent.key.z],
            "the parent brick must contain this one"
        );
        let side = SIDE as i64;
        // The parent's vertices by their dual cell in global units of the parent's cells.
        let mut by_cell: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
        let pkey = [parent.key.x, parent.key.y, parent.key.z];
        for (i, v) in parent.vertices.iter().enumerate() {
            let g = [0, 1, 2].map(|a| pkey[a] * side + i64::from(v.cell[a]));
            by_cell.entry(g).or_default().push(i as u32);
        }
        let ckey = [self.key.x, self.key.y, self.key.z];
        // This brick's cell units from the parent's: x_fine = 64 key_p − 32 key_c + 2 x_parent.
        let offset = [0, 1, 2].map(|a| (2 * side * pkey[a] - side * ckey[a]) as f64);
        for v in &mut self.vertices {
            let g = [0, 1, 2].map(|a| ckey[a] * side + i64::from(v.cell[a]));
            let home = g.map(half);
            let mine = [0, 1, 2].map(|a| (ckey[a] * side) as f64 + f64::from(v.position[a]));
            // The parent's place of a parent vertex, in the parent's global cell units, to compare.
            let dist = |pv: &SurfaceVertex| {
                let p = [0, 1, 2].map(|a| (pkey[a] * side) as f64 + f64::from(pv.position[a]));
                // `mine` is in fine cells, `p` in parent cells: compare in fine cells.
                (0..3).map(|a| (mine[a] - 2.0 * p[a]).powi(2)).sum::<f64>()
            };
            let mut best: Option<(f64, u32)> = None;
            let consider = |best: &mut Option<(f64, u32)>, cell: [i64; 3]| {
                if let Some(list) = by_cell.get(&cell) {
                    for &i in list {
                        let d = dist(&parent.vertices[i as usize]);
                        if best.is_none_or(|(bd, bi)| d < bd || (d == bd && i < bi)) {
                            *best = Some((d, i));
                        }
                    }
                }
            };
            consider(&mut best, home);
            if best.is_none() {
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            consider(&mut best, [home[0] + dx, home[1] + dy, home[2] + dz]);
                        }
                    }
                }
            }
            match best {
                Some((_, i)) => {
                    let p = &parent.vertices[i as usize];
                    v.parent_position =
                        [0, 1, 2].map(|a| (offset[a] + 2.0 * f64::from(p.position[a])) as f32);
                    v.parent_normal = p.normal;
                    v.parent_colour = p.colour;
                    v.flags &= !FLAG_NO_PARENT;
                }
                None => {
                    v.parent_position = v.position;
                    v.parent_normal = v.normal;
                    v.parent_colour = v.colour;
                    v.flags |= FLAG_NO_PARENT;
                }
            }
        }
    }
}

/// The bricks around one: the brick itself and up to 26 neighbours of its level (an absent one is air).
#[derive(Clone, Copy, Debug)]
pub struct Neighbourhood<'a> {
    bricks: [Option<&'a CoarseBrick>; 27],
}

impl<'a> Neighbourhood<'a> {
    /// `brick` with no neighbour made: its faces' quads are made as if the air began there.
    #[must_use]
    pub fn alone(brick: &'a CoarseBrick) -> Self {
        let mut bricks = [None; 27];
        bricks[Self::slot([0, 0, 0])] = Some(brick);
        Self { bricks }
    }

    /// This neighbourhood with `brick` as the neighbour at offset `d` (each `−1`, `0` or `1`; `[0, 0, 0]` is the
    /// brick itself).
    #[must_use]
    pub fn with(mut self, d: [i32; 3], brick: &'a CoarseBrick) -> Self {
        self.bricks[Self::slot(d)] = Some(brick);
        self
    }

    fn slot(d: [i32; 3]) -> usize {
        ((d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1)) as usize
    }

    /// The brick at the centre.
    fn centre(&self) -> &CoarseBrick {
        self.bricks[Self::slot([0, 0, 0])].expect("a neighbourhood holds its own brick")
    }
}

/// The corner `c` of a dual cell: bit `a` is its offset along axis `a`.
const fn corner_offset(c: usize) -> [usize; 3] {
    [c & 1, (c >> 1) & 1, (c >> 2) & 1]
}

/// The two corners of the dual cell's edge `e = 4 a + (db + 2 dc)` (along axis `a`, at offset `db` along
/// `(a + 1) mod 3` and `dc` along `(a + 2) mod 3`).
const fn edge_corners(e: usize) -> (usize, usize) {
    let a = e / 4;
    let r = e % 4;
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let c0 = ((r & 1) << b) | ((r >> 1) << c);
    (c0, c0 | (1 << a))
}

/// The edge joining corners `c0` and `c1`.
const fn edge_between(c0: usize, c1: usize) -> usize {
    let mut e = 0;
    while e < 12 {
        let (a, b) = edge_corners(e);
        if (a == c0 && b == c1) || (a == c1 && b == c0) {
            return e;
        }
        e += 1;
    }
    panic!("the corners share no edge")
}

/// The four corners of face `f` (axis `f / 2`, side `f % 2`) in cyclic order.
const fn face_corners(f: usize) -> [usize; 4] {
    let (a, s) = (f / 2, f % 2);
    let (u, v) = ((a + 1) % 3, (a + 2) % 3);
    let base = s << a;
    [base, base | (1 << u), base | (1 << u) | (1 << v), base | (1 << v)]
}

/// For each of the 256 sign patterns of a dual cell's corners: for each edge the piece of surface
/// it belongs to (`NO_PIECE` where the edge does not cross), and how many pieces there are.
#[derive(Clone, Copy)]
struct Pieces {
    of_edge: [u8; 12],
    count: u8,
}

const NO_PIECE: u8 = 0xFF;

fn piece_table() -> &'static [Pieces; 256] {
    static TABLE: OnceLock<Box<[Pieces; 256]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut out: Vec<Pieces> = Vec::with_capacity(256);
        for mask in 0..256usize {
            let inside = |c: usize| (mask >> c) & 1 == 1;
            let crosses = |e: usize| {
                let (a, b) = edge_corners(e);
                inside(a) != inside(b)
            };
            // Union-find over the 12 edges.
            let mut parent: [u8; 12] = std::array::from_fn(|i| i as u8);
            fn find(parent: &mut [u8; 12], mut i: u8) -> u8 {
                while parent[i as usize] != i {
                    parent[i as usize] = parent[parent[i as usize] as usize];
                    i = parent[i as usize];
                }
                i
            }
            let join = |parent: &mut [u8; 12], a: usize, b: usize| {
                let (ra, rb) = (find(parent, a as u8), find(parent, b as u8));
                if ra != rb {
                    parent[ra.max(rb) as usize] = ra.min(rb);
                }
            };
            for f in 0..6 {
                let corners = face_corners(f);
                let edges: [usize; 4] =
                    std::array::from_fn(|i| edge_between(corners[i], corners[(i + 1) % 4]));
                let crossing: Vec<usize> = (0..4).filter(|&i| crosses(edges[i])).collect();
                match crossing.len() {
                    2 => join(&mut parent, edges[crossing[0]], edges[crossing[1]]),
                    4 => {
                        // Ambiguous: separate the inside corners, so each is cut off alone (the two
                        // edges at an inside corner are one piece) and the air stays joined.
                        for i in 0..4 {
                            if inside(corners[i]) {
                                join(&mut parent, edges[(i + 3) % 4], edges[i]);
                            }
                        }
                    }
                    _ => {}
                }
            }
            let mut of_edge = [NO_PIECE; 12];
            let mut labels: Vec<u8> = Vec::new();
            #[allow(clippy::needless_range_loop)]
            for e in 0..12 {
                if !crosses(e) {
                    continue;
                }
                let root = find(&mut parent, e as u8);
                let label = match labels.iter().position(|&l| l == root) {
                    Some(p) => p,
                    None => {
                        labels.push(root);
                        labels.len() - 1
                    }
                };
                of_edge[e] = label as u8;
            }
            out.push(Pieces { of_edge, count: labels.len() as u8 });
        }
        out.into_boxed_slice().try_into().ok().expect("256 patterns")
    })
}

/// One crossing of the surface with a grid edge: its place (window cell units) and unit outward normal.
#[derive(Clone, Copy)]
struct Crossing {
    position: [f64; 3],
    normal: [f64; 3],
}

/// What one dual cell holds: where its first vertex is and its sign pattern.
#[derive(Clone, Copy)]
struct Record {
    first: u32,
    slot: u32,
    /// The dual cell's lowest sample, window units.
    w: [u8; 3],
    mask: u8,
}

/// Makes surface meshes, keeping its working memory between bricks (a worker holds one).
pub struct Mesher {
    fraction: Vec<f32>,
    inside: Vec<u8>,
    gradient_slot: Vec<u32>,
    gradients: Vec<[f64; 3]>,
    gradient_keys: Vec<u32>,
    edge_slot: Vec<u32>,
    crossings: Vec<Crossing>,
    edge_keys: Vec<u32>,
    /// Per row of the window along x (`y + 36 z`): 0 all air, 1 all matter, 2 both.
    row_state: Vec<u8>,
    records: Vec<Record>,
    record_of: Vec<u32>,
    /// Control arms of the tests: one vertex a dual cell (plain dual contouring, which pinches).
    pub(crate) single_vertex: bool,
    /// Control arm of the tests: do not clear the working memory between bricks.
    pub(crate) skip_reset: bool,
    /// Control arm and switch: place a crossing by the matter in its column (on), or by the fraction's linear
    /// crossing of 0.5 alone (off).
    pub(crate) exact_columns: bool,
}

impl Default for Mesher {
    fn default() -> Self {
        Self::new()
    }
}

impl Mesher {
    /// A mesher with empty buffers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fraction: vec![0.0; WINDOW_CELLS],
            inside: vec![0; WINDOW_CELLS],
            gradient_slot: vec![NONE; WINDOW_CELLS],
            gradients: Vec::new(),
            gradient_keys: Vec::new(),
            edge_slot: vec![NONE; 3 * WINDOW_CELLS],
            crossings: Vec::new(),
            edge_keys: Vec::new(),
            row_state: vec![0; WINDOW * WINDOW],
            records: Vec::new(),
            record_of: vec![NONE; DUALS * DUALS * DUALS],
            single_vertex: false,
            skip_reset: false,
            exact_columns: true,
        }
    }

    /// The pieces of the dual cell with sign pattern `mask`.
    fn pieces_of(&self, mask: usize) -> Pieces {
        let table = piece_table();
        if !self.single_vertex {
            return table[mask];
        }
        let mut of_edge = table[mask].of_edge;
        for p in &mut of_edge {
            if *p != NO_PIECE {
                *p = 0;
            }
        }
        Pieces { of_edge, count: 1 }
    }

    /// The surface of `hood`'s own brick; `colours` are the world materials' sRGB.
    ///
    /// # Panics
    /// When `hood` holds no brick at its centre (it cannot: see [`Neighbourhood::alone`]).
    pub fn mesh(&mut self, hood: &Neighbourhood<'_>, colours: &[[u8; 3]]) -> SurfaceMesh {
        let brick = hood.centre();
        self.fill_window(hood);
        let mut mesh =
            SurfaceMesh { level: brick.level, key: brick.key, vertices: Vec::new(), indices: Vec::new() };
        let t1 = std::time::Instant::now();
        self.make_vertices(hood, colours, &mut mesh);
        let t2 = std::time::Instant::now();
        self.make_quads(&mut mesh);
        if std::env::var("MESHPROF").is_ok() {
            eprintln!(
                "vertices {:?} quads {:?}: {} verts {} crossings {} grads {} tris",
                t2 - t1,
                t2.elapsed(),
                mesh.vertices.len(),
                self.crossings.len(),
                self.gradients.len(),
                mesh.triangle_count()
            );
        }
        self.reset();
        mesh
    }

    /// Copies the brick and its neighbours' fractions into the window, air where a neighbour is absent.
    fn fill_window(&mut self, hood: &Neighbourhood<'_>) {
        self.fraction.fill(0.0);
        // For each axis the three bands of the window: (neighbour offset, window range, cell range).
        let band = |d: i32| -> (usize, usize, usize) {
            match d {
                -1 => (0, PAD, SIDE - PAD),
                0 => (PAD, SIDE, 0),
                _ => (PAD + SIDE, PAD, 0),
            }
        };
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let Some(b) = hood.bricks[Neighbourhood::slot([dx, dy, dz])] else { continue };
                    let ((wx, nx, cx), (wy, ny, cy), (wz, nz, cz)) = (band(dx), band(dy), band(dz));
                    for z in 0..nz {
                        for y in 0..ny {
                            let src = super::index([cx, cy + y, cz + z]);
                            let dst = wx + WINDOW * (wy + y + WINDOW * (wz + z));
                            self.fraction[dst..dst + nx].copy_from_slice(&b.fraction[src..src + nx]);
                        }
                    }
                }
            }
        }
        for (s, &f) in self.inside.iter_mut().zip(&self.fraction) {
            *s = u8::from(f >= DRAW_FRACTION);
        }
        for (r, state) in self.row_state.iter_mut().enumerate() {
            let row = &self.inside[r * WINDOW..(r + 1) * WINDOW];
            let n: usize = row.iter().map(|&v| usize::from(v)).sum();
            *state = if n == 0 {
                0
            } else if n == WINDOW {
                1
            } else {
                2
            };
        }
    }

    /// Clears what a mesh's making set, for the next brick.
    fn reset(&mut self) {
        if self.skip_reset {
            return;
        }
        // Only the entries a mesh touched are cleared.
        for &i in &self.gradient_keys {
            self.gradient_slot[i as usize] = NONE;
        }
        for &i in &self.edge_keys {
            self.edge_slot[i as usize] = NONE;
        }
        for r in &self.records {
            self.record_of[r.slot as usize] = NONE;
        }
        self.gradient_keys.clear();
        self.edge_keys.clear();
        self.gradients.clear();
        self.crossings.clear();
        self.records.clear();
    }

    /// The Sobel gradient of the fraction at window sample `q` (1-2-1 weights across), cached.
    fn gradient(&mut self, q: [usize; 3]) -> [f64; 3] {
        let i = q[0] + WINDOW * (q[1] + WINDOW * q[2]);
        if self.gradient_slot[i] != NONE {
            return self.gradients[self.gradient_slot[i] as usize];
        }
        let g = {
            // The 27 fractions of the cell's neighbourhood, one slice a row along x.
            let mut v = [[[0.0f64; 3]; 3]; 3];
            for (b, plane) in v.iter_mut().enumerate() {
                for (c, row) in plane.iter_mut().enumerate() {
                    let at = (q[0] - 1) + WINDOW * ((q[1] + b - 1) + WINDOW * (q[2] + c - 1));
                    let s = &self.fraction[at..at + 3];
                    *row = [f64::from(s[0]), f64::from(s[1]), f64::from(s[2])];
                }
            }
            const W: [f64; 3] = [1.0, 2.0, 1.0];
            let mut g = [0.0f64; 3];
            for (j, wj) in W.iter().enumerate() {
                for (k, wk) in W.iter().enumerate() {
                    let w = wj * wk;
                    g[0] += w * (v[j][k][2] - v[j][k][0]);
                    g[1] += w * (v[2][k][j] - v[0][k][j]);
                    g[2] += w * (v[k][2][j] - v[k][0][j]);
                }
            }
            g
        };
        self.gradient_slot[i] = self.gradients.len() as u32;
        self.gradient_keys.push(i as u32);
        self.gradients.push(g);
        g
    }

    /// The crossing on the grid edge from window sample `q` along `axis` (the inside changes between
    /// its ends), made once.
    fn crossing(&mut self, q: [usize; 3], axis: usize) -> Crossing {
        let i = q[0] + WINDOW * (q[1] + WINDOW * q[2]) + axis * WINDOW_CELLS;
        if self.edge_slot[i] != NONE {
            return self.crossings[self.edge_slot[i] as usize];
        }
        let mut q1 = q;
        q1[axis] += 1;
        let at = |s: &Self, q: [usize; 3]| f64::from(s.fraction[q[0] + WINDOW * (q[1] + WINDOW * q[2])]);
        let (f0, f1) = (at(self, q), at(self, q1));
        let iso = f64::from(DRAW_FRACTION);
        let mut t = ((iso - f0) / (f1 - f0)).clamp(0.0, 1.0);
        // Where the column through this edge runs from matter to air (or back) over four cells, the
        // matter in it says where the surface is (exact for a plane at any tilt: a cell's fraction is
        // its footprint's mean height); otherwise the linear crossing of the fraction (off by up to
        // 0.086 cell for a plane) stands.
        if self.exact_columns {
            let step = |k: i32| {
                let mut r = q;
                r[axis] = (q[axis] as i32 + k) as usize;
                f64::from(self.fraction[r[0] + WINDOW * (r[1] + WINDOW * r[2])])
            };
            let (a, b) = (step(-1), step(2));
            const EDGE: f64 = 1e-3;
            let sum = a + f0 + f1 + b;
            if f0 >= iso && a >= 1.0 - EDGE && b <= EDGE {
                // Matter below: its surface is `sum` above the start of cell `q − 1`; `t` from `q`'s centre.
                t = (sum - 1.5).clamp(0.0, 1.0);
            } else if f0 < iso && a <= EDGE && b >= 1.0 - EDGE {
                // Matter above: the surface is `sum` below the end of cell `q + 2`.
                t = (2.5 - sum).clamp(0.0, 1.0);
            }
        }
        let mut position = [0, 1, 2].map(|a| q[a] as f64 - PAD as f64 + 0.5);
        position[axis] += t;
        let (g0, g1) = (self.gradient(q), self.gradient(q1));
        let g = [0, 1, 2].map(|a| g0[a] + t * (g1[a] - g0[a]));
        let l = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        let normal = if l > 1e-9 {
            // Matter has the higher fraction, so the outward normal is the negative gradient.
            g.map(|c| -c / l)
        } else {
            // A flat neighbourhood (a one-cell sheet): across the edge, from the inside end.
            let mut n = [0.0; 3];
            n[axis] = if f0 >= f64::from(DRAW_FRACTION) { 1.0 } else { -1.0 };
            n
        };
        let c = Crossing { position, normal };
        self.edge_slot[i] = self.crossings.len() as u32;
        self.edge_keys.push(i as u32);
        self.crossings.push(c);
        c
    }

    /// Makes a vertex for every piece of surface of every dual cell.
    fn make_vertices(&mut self, hood: &Neighbourhood<'_>, colours: &[[u8; 3]], mesh: &mut SurfaceMesh) {
        // Dual cell lowest corners run window 1..=33 (cell units −1..=31). A row of cells whose four
        // rows of samples are all air or all matter holds no surface: skipped without a look.
        for wz in 1..=SIDE + 1 {
            for wy in 1..=SIDE + 1 {
                let rows = [
                    wy + WINDOW * wz,
                    wy + 1 + WINDOW * wz,
                    wy + WINDOW * (wz + 1),
                    wy + 1 + WINDOW * (wz + 1),
                ];
                let states = rows.map(|r| self.row_state[r]);
                if states[0] != 2 && states.iter().all(|&v| v == states[0]) {
                    continue;
                }
                for wx in 1..=SIDE + 1 {
                    let mut mask = 0usize;
                    for (k, &r) in rows.iter().enumerate() {
                        let base = r * WINDOW + wx;
                        mask |= usize::from(self.inside[base]) << (2 * k);
                        mask |= usize::from(self.inside[base + 1]) << (2 * k + 1);
                    }
                    if mask == 0 || mask == 255 {
                        continue;
                    }
                    let pieces = self.pieces_of(mask);
                    let first = mesh.vertices.len() as u32;
                    for piece in 0..pieces.count {
                        let vertex = self.vertex(hood, [wx, wy, wz], mask, piece, &pieces, colours);
                        mesh.vertices.push(SurfaceVertex {
                            flags: vertex.flags | if pieces.count > 1 { FLAG_SPLIT } else { 0 },
                            ..vertex
                        });
                    }
                    let slot = (wx - 1) + DUALS * ((wy - 1) + DUALS * (wz - 1));
                    self.record_of[slot] = self.records.len() as u32;
                    self.records.push(Record {
                        first,
                        slot: slot as u32,
                        w: [wx as u8, wy as u8, wz as u8],
                        mask: mask as u8,
                    });
                }
            }
        }
    }

    /// The vertex of piece `piece` of the dual cell whose lowest sample is window `w`.
    fn vertex(
        &mut self,
        hood: &Neighbourhood<'_>,
        w: [usize; 3],
        mask: usize,
        piece: u8,
        pieces: &Pieces,
        colours: &[[u8; 3]],
    ) -> SurfaceVertex {
        let mut points = [Crossing { position: [0.0; 3], normal: [0.0; 3] }; 12];
        let mut count = 0;
        #[allow(clippy::needless_range_loop)]
        for e in 0..12 {
            if pieces.of_edge[e] != piece {
                continue;
            }
            let (c0, _) = edge_corners(e);
            let o = corner_offset(c0);
            points[count] = self.crossing([w[0] + o[0], w[1] + o[1], w[2] + o[2]], e / 4);
            count += 1;
        }
        let points = &points[..count];
        let n = count as f64;
        let mut mass_point = [0.0f64; 3];
        let mut normal_sum = [0.0f64; 3];
        for p in points {
            for a in 0..3 {
                mass_point[a] += p.position[a] / n;
                normal_sum[a] += p.normal[a];
            }
        }
        let l =
            (normal_sum[0] * normal_sum[0] + normal_sum[1] * normal_sum[1] + normal_sum[2] * normal_sum[2])
                .sqrt();
        let mean = if l > 1e-12 { normal_sum.map(|c| c / l) } else { [0.0, 0.0, 1.0] };
        let mut position = mass_point;
        let mut flags = 0;
        let inside_cell = |x: [f64; 3]| {
            (0..3).all(|a| {
                let lo = w[a] as f64 - PAD as f64 + 0.5;
                x[a] >= lo && x[a] <= lo + 1.0
            })
        };
        // A feature: the crossings' normals disagree by more than `FEATURE_COS`.
        let feature = points
            .iter()
            .any(|p| p.normal[0] * mean[0] + p.normal[1] * mean[1] + p.normal[2] * mean[2] < FEATURE_COS);
        if feature {
            let x = minimise(points, mass_point);
            // A solution outside the dual cell means the planes disagree too much to name one point (a
            // thin, strongly curved piece): keep the mass point, which is always inside.
            if inside_cell(x) {
                position = x;
                flags |= FLAG_FEATURE;
            }
        }
        // The mass-majority material of the inside corners.
        let mut tally = [(0u8, 0.0f32, 0.0f32); 8];
        let mut kinds = 0;
        for c in 0..8 {
            if (mask >> c) & 1 == 0 {
                continue;
            }
            let o = corner_offset(c);
            let r = [0, 1, 2].map(|k| (w[k] + o[k]) as i64 - PAD as i64);
            let (brick, cell) = if r.iter().all(|&v| (0..SIDE as i64).contains(&v)) {
                (hood.centre(), super::index(r.map(|v| v as usize)))
            } else {
                let d = r.map(|v| v.div_euclid(SIDE as i64) as i32);
                let cell = super::index(r.map(|v| v.rem_euclid(SIDE as i64) as usize));
                let Some(brick) = hood.bricks[Neighbourhood::slot(d)] else { continue };
                (brick, cell)
            };
            let (m, score, vol) = (brick.material[cell], brick.mass[cell].abs() as f32, brick.fraction[cell]);
            match tally[..kinds].iter_mut().find(|t| t.0 == m) {
                Some(t) => {
                    t.1 += score;
                    t.2 += vol;
                }
                None => {
                    tally[kinds] = (m, score, vol);
                    kinds += 1;
                }
            }
        }
        let best = tally[..kinds]
            .iter()
            .fold(None::<&(u8, f32, f32)>, |b, t| match b {
                Some(x) if (x.1, x.2) > (t.1, t.2) || ((x.1, x.2) == (t.1, t.2) && x.0 <= t.0) => Some(x),
                _ => Some(t),
            })
            .map_or(0, |t| t.0);
        let colour = colours.get(usize::from(best)).copied().unwrap_or([128; 3]);
        let normal = encode_normal(mean);
        let cell = [0, 1, 2].map(|a| (w[a] as i64 - PAD as i64) as i8);
        let position = position.map(|c| c as f32);
        SurfaceVertex {
            position,
            normal,
            colour,
            cell,
            flags,
            parent_position: position,
            parent_normal: normal,
            parent_colour: colour,
        }
    }

    /// The quads over every grid edge the brick owns (it starts at one of the brick's own samples) where the
    /// inside changes: found from the dual cells that hold a surface, each owning the three edges that leave its
    /// lowest sample.
    fn make_quads(&mut self, mesh: &mut SurfaceMesh) {
        let own = PAD..PAD + SIDE;
        for ri in 0..self.records.len() {
            let r = self.records[ri];
            let w = r.w.map(usize::from);
            if !w.iter().all(|v| own.contains(v)) {
                continue;
            }
            let here = r.mask & 1;
            for axis in 0..3 {
                if (r.mask >> (1 << axis)) & 1 == here {
                    continue;
                }
                let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut ids = [0u32; 4];
                for (k, (db, dc)) in [(0usize, 0usize), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
                    let mut v = w;
                    v[b] -= db;
                    v[c] -= dc;
                    let slot = (v[0] - 1) + DUALS * ((v[1] - 1) + DUALS * (v[2] - 1));
                    let n = self.records[self.record_of[slot] as usize];
                    let piece = self.pieces_of(usize::from(n.mask)).of_edge[4 * axis + db + 2 * dc];
                    debug_assert_ne!(piece, NO_PIECE, "a crossing edge belongs to a piece");
                    ids[k] = n.first + u32::from(piece);
                }
                // Counter-clockwise about +axis; reversed when the inside is on the high side.
                if here == 0 {
                    ids.reverse();
                }
                let d = |i: usize, j: usize| {
                    let (p, q) =
                        (mesh.vertices[ids[i] as usize].position, mesh.vertices[ids[j] as usize].position);
                    (0..3).map(|a| (p[a] - q[a]) * (p[a] - q[a])).sum::<f32>()
                };
                let tris = if d(0, 2) <= d(1, 3) {
                    [[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]]
                } else {
                    [[ids[1], ids[2], ids[3]], [ids[1], ids[3], ids[0]]]
                };
                for t in tris {
                    if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                        mesh.indices.extend_from_slice(&t);
                    }
                }
            }
        }
    }
}

/// The point minimising `Σ (nᵢ · (x − pᵢ))²` over the crossings, near `mass_point` along the directions
/// the planes leave free (a truncated eigen solve: Ju et al., *Dual contouring of Hermite data*).
fn minimise(points: &[Crossing], mass_point: [f64; 3]) -> [f64; 3] {
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for p in points {
        let d = [0, 1, 2].map(|i| p.position[i] - mass_point[i]);
        let nd = p.normal[0] * d[0] + p.normal[1] * d[1] + p.normal[2] * d[2];
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] += p.normal[i] * p.normal[j];
            }
            b[i] += p.normal[i] * nd;
        }
    }
    let (values, vectors) = eigen3(a);
    let mut x = mass_point;
    for k in 0..3 {
        if values[k] > EIGEN_CUTOFF {
            let v = [vectors[0][k], vectors[1][k], vectors[2][k]];
            let s = (v[0] * b[0] + v[1] * b[1] + v[2] * b[2]) / values[k];
            for i in 0..3 {
                x[i] += s * v[i];
            }
        }
    }
    x
}

/// The eigenvalues and eigenvectors (the columns of the second matrix) of a symmetric 3×3 matrix, by
/// cyclic Jacobi rotations (a fixed number of sweeps, so the same input gives the same bits).
#[allow(clippy::needless_range_loop)]
fn eigen3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..8 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The surface of `hood`'s brick with a fresh [`Mesher`] (a worker keeps one and calls
/// [`Mesher::mesh`]).
#[must_use]
pub fn surface_mesh(hood: &Neighbourhood<'_>, colours: &[[u8; 3]]) -> SurfaceMesh {
    Mesher::new().mesh(hood, colours)
}

#[cfg(test)]
mod tests;
