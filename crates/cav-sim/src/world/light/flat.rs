//! The light scene as flat arrays for the GPU (TASK-S21-10), and the same cut run over them on the
//! CPU in `f32`: the shader's twin.
//!
//! **Why flat.** The compute pass cannot walk a `BTreeMap`. [`LightScene::flatten`] lays the cut's
//! tree out once per colour as a list of [`NODE_WORDS`]-word records whose children are contiguous
//! (`first_child`, `child_count`), with the faces of every group of at most [`DIRECT`] faces in
//! one list (`first_face`, `face_count`). The groups are exactly the CPU reference's: the world's
//! octree nodes, below a chunk its lobes' runs of faces in Morton order, and below those the
//! halves of a run ([`LightScene::children`]). Nothing is rounded but the conversion of the
//! per-group numbers to `f32`.
//!
//! **What the GPU is given** (words are `u32`; a float is its bits, `f32::to_bits`):
//!
//! | node word(s)  | what                                                                          |
//! |---------------|-------------------------------------------------------------------------------|
//! | `0..3`        | the centroid `x`, metres from the grid's origin                               |
//! | `3`           | the reach about it, metres                                                    |
//! | `4 + 4 l ..`  | lobe `l`'s centroid (3 words) and its `Φ_l / π`, m² (1 word), `l = 0..7`      |
//! | `32`          | `A₂ / Φ`, m² (the flux cancels in the gate)                                   |
//! | `33`          | the faces the group holds, all lobes                                          |
//! | `34`, `35`    | its first face, and how many (only a group of at most [`DIRECT`] faces)       |
//! | `36..39`      | the box of its faces' cells, **half-voxels** from the origin, `i32`           |
//! | `39`          | its first child                                                               |
//! | `40..43`      | the same box's top corner                                                     |
//! | `43`          | its child count                                                               |
//! | `44..51`      | the faces it holds in each lobe                                               |
//! | `51`          | the node's side, metres (`f32::to_bits`)                                      |
//! | `52`          | the octree node's level (`0` for `L0` chunks and sub-chunk slices)            |
//! | `53`          | flags: bit 0 pure unloaded summary node; bit 1 mixed unloaded descendant      |
//!
//! A face is two `vec4`s: its cell (`i32`, three words) and lobe, then its radiance (the flux over
//! `2^16`, the unit of the materials' `glow.radiance`). The box and the point are **integers** so
//! that the plane rule (`lo < p < hi` on an axis) is decided exactly on every target; a cell's
//! centre is on a voxel boundary, where the box's edges are.
//!
//! **The twin.** [`FlatLight::ambient_cube`] runs the cut and the leaf evaluator over these
//! arrays in `f32` with the shader's own function names and steps, so that the layout and the
//! arithmetic are tested on the CPU (against [`LightScene::ambient_cube`] to `2^-10`) and the
//! WGSL is a transliteration. **Shadows** (TASK-S21-11) are optional ([`Shadows`]): with none the
//! volume is the **unshadowed** field; with a [`BlockGrid`](super::shadow::BlockGrid) the leaf
//! rays and the adaptive rule of the reference run over the integer march of
//! [`shadow`](super::shadow), as the shader's do. The plane rule, the far rule, the cap that
//! raises `ε` and the leaf rules are the reference's.
//!
//! Frames and units: metres from the grid's origin (`LightParams::origin`), x east, y north, z up;
//! radiance relative to the look's reference white; irradiance in radiance · steradians.

use super::shadow::BlockGrid;
use super::{DIRECT, Group, LightScene, STRATA, UNIT};

/// Words in a node's record: four `vec4<u32>` rows of four, sixteen in all (one spare row).
pub const NODE_WORDS: usize = 64;
/// `vec4`s in a node's record.
pub const NODE_VECS: usize = NODE_WORDS / 4;
/// `vec4`s in a face's record.
pub const FACE_VECS: usize = 2;
/// A node's `A₂/Φ` word.
const W_S2: usize = 32;
/// The total faces.
const W_TOTAL: usize = 33;
/// The first face, and the face count.
const W_FACE: usize = 34;
/// The box's low corner (three words) and the first child (the fourth).
const W_LO: usize = 36;
/// The box's high corner (three words) and the child count (the fourth).
const W_HI: usize = 40;
/// The faces in each lobe (seven words).
const W_COUNTS: usize = 44;
/// The node's side, metres (`f32::to_bits`).
const W_SIDE: usize = 51;
/// The octree node's level (`0` for `L0` chunks and slices).
const W_LEVEL: usize = 52;
/// Node flags: [`FLAG_UNLOADED_NODE`] and [`FLAG_MIXED_UNLOADED`].
const W_FLAGS: usize = 53;
/// Pure unloaded coarse summary node (no loaded leaf faces underneath).
pub const FLAG_UNLOADED_NODE: u32 = 1;
/// Interior node that has at least one unloaded descendant.
pub const FLAG_MIXED_UNLOADED: u32 = 2;
/// A node is used only beyond this many cells from its nearest part ([`cav_core::voxel::light::FAR_OVER_SIDE`]).
const FAR_CELLS: f32 = 8.0;

/// The light scene as the GPU reads it: see the [module documentation](self).
#[derive(Clone, Debug, PartialEq)]
pub struct FlatLight {
    /// The side of a finest cell, metres.
    pub pitch: f64,
    /// The gate's `ε` (a fraction of the normal-incidence irradiance).
    pub epsilon: f32,
    /// The most nodes a point's cut may use before `ε` is doubled.
    pub max_nodes: u32,
    /// Every colour's nodes, [`NODE_VECS`] `[u32; 4]` rows each, red then green then blue; child
    /// indices are into this whole list.
    pub nodes: Vec<[u32; 4]>,
    /// Every leaf group's faces, [`FACE_VECS`] rows each.
    pub faces: Vec<[u32; 4]>,
    /// For tests, a planted fault the control arms use:
    /// - `0`: none (the rigorous gate and path-independent cut);
    /// - `1`: wrong cosine on the `+x` receiver face (turned 30° towards `+y`);
    /// - `2`: per-frame dither in the GPU shader;
    /// - `3`: typical-error fit gate `0.1 (s/d)² <= ε` instead of the rigorous gate (T8 control);
    /// - `4`: camera-history ratchet cut (breaks path independence T8 control);
    /// - `5`: drop nodes past `max_nodes` without raising `ε` (over-cap control).
    pub fault: u32,
    /// For each colour, the index of its first root node and how many roots it has.
    pub roots: [[u32; 2]; 3],
}

/// The ambient cube of one point from the flat arrays, in `f32`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlatCube {
    /// `faces[i][c]`: the irradiance on the face whose normal is `Lobe::FACES[i]`, colour `c`.
    pub faces: [[f32; 3]; 6],
    /// Groups used as sources, summed over the colours.
    pub nodes: u32,
    /// The largest `ε` a colour's cut ended on (the parameter's unless the cap raised it).
    pub epsilon: f32,
    /// Whether some colour was still over the cap at the largest `ε` tried.
    pub over_cap: bool,
}

/// How a node's faces are asked about the shadows (the controls plant the others).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayRule {
    /// The reference's: `strata` rays a lobe that faces the point, the node split where they
    /// disagree.
    Adaptive,
    /// A control: one ray, to a face chosen by a hash of the point, for the whole node, which is
    /// used or dropped on its answer.
    OneHashed,
}

/// The shadows a cell's rays are cast through, and the rule they are cast by.
#[derive(Clone, Copy, Debug)]
pub struct Shadows<'a> {
    /// The level's window of blocks.
    pub grid: &'a BlockGrid,
    /// Rays a lobe in the adaptive rule (the reference's [`STRATA`]; 1 is a control).
    pub strata: u32,
    /// The rule.
    pub rule: RayRule,
}

impl<'a> Shadows<'a> {
    /// The reference's rule over `grid`.
    #[must_use]
    pub fn new(grid: &'a BlockGrid) -> Self {
        Self { grid, strata: STRATA as u32, rule: RayRule::Adaptive }
    }
}

/// What the rays of a cell cost: the shader's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayStats {
    /// Rays cast.
    pub rays: u32,
    /// Blocks they visited.
    pub steps: u32,
    /// Rays that ended at the range, not at their target.
    pub clipped: u32,
}

/// The records' words for a node of `nodes`, as `vec4` rows.
fn row(nodes: &[[u32; 4]], g: usize, word: usize) -> u32 {
    nodes[g * NODE_VECS + word / 4][word % 4]
}

fn rowf(nodes: &[[u32; 4]], g: usize, word: usize) -> f32 {
    f32::from_bits(row(nodes, g, word))
}

impl LightScene<'_> {
    /// The scene as flat arrays for the GPU ([module documentation](self)).
    ///
    /// # Panics
    /// When a count or an index passes `u32`, or a cell is farther from the origin than `i32`'s
    /// half-voxels (a world of 2 000 km at 1 m cells).
    #[must_use]
    pub fn flatten(&self) -> FlatLight {
        let mut out = FlatLight {
            pitch: self.params.pitch,
            epsilon: self.params.epsilon as f32,
            max_nodes: u32::try_from(self.params.max_nodes).expect("the cap fits u32"),
            nodes: Vec::new(),
            faces: Vec::new(),
            fault: 0,
            roots: [[0; 2]; 3],
        };
        for c in 0..3 {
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
            let first = out.nodes.len() / NODE_VECS;
            out.roots[c] = [first as u32, roots.len() as u32];
            out.nodes.resize(out.nodes.len() + roots.len() * NODE_VECS, [0; 4]);
            for (i, g) in roots.into_iter().enumerate() {
                self.put(g, c, first + i, &mut out);
            }
        }
        out
    }

    /// Writes group `g`'s record at slot `at` and, below it, its children's.
    fn put(&self, g: Group, c: usize, at: usize, out: &mut FlatLight) {
        let h = 0.5 * self.params.pitch;
        let counts: [u32; 7] = std::array::from_fn(|l| {
            let mut which = [false; 7];
            which[l] = true;
            self.count(g, c, &which) as u32
        });
        let total: u32 = counts.iter().sum();
        let mixed_unloaded = self.has_unloaded(g, c);
        let mut w = [0u32; NODE_WORDS];
        if !mixed_unloaded && total as usize <= DIRECT {
            w[W_TOTAL] = total;
            for (l, &n) in counts.iter().enumerate() {
                w[W_COUNTS + l] = n;
            }
            w[W_FACE] = (out.faces.len() / FACE_VECS) as u32;
            w[W_FACE + 1] = total;
            w[W_SIDE] = (self.params.pitch as f32).to_bits();
            self.each_face(g, c, &mut |leaf, lobe| {
                let [x, y, z] = leaf.cell.map(|v| i32::try_from(v).expect("a cell within i32"));
                out.faces.push([x as u32, y as u32, z as u32, lobe as u32]);
                out.faces.push([((leaf.flux as f64 * UNIT) as f32).to_bits(), 0, 0, 0]);
            });
            store(out, at, &w);
            return;
        }
        let Some(info) = self.info(g, c) else {
            w[W_TOTAL] = 0;
            store(out, at, &w);
            return;
        };
        w[W_SIDE] = (info.side as f32).to_bits();
        w[W_LEVEL] = match g {
            Group::Node(n) => u32::from(n.level),
            Group::Slice { .. } => 0,
        };
        let rel = |v: [f64; 3]| [0, 1, 2].map(|a| (v[a] - self.params.origin[a]) as f32);
        let x = rel(info.x);
        for a in 0..3 {
            w[a] = x[a].to_bits();
        }
        w[3] = (info.reach as f32).to_bits();
        for l in 0..7 {
            let lx = rel(info.lobe_x[l]);
            for a in 0..3 {
                w[4 + 4 * l + a] = lx[a].to_bits();
            }
            w[4 + 4 * l + 3] = (info.weights[l] as f32).to_bits();
        }
        w[W_S2] = ((info.spread / info.flux) as f32).to_bits();
        let half = |m: f64, a: usize| {
            let v = ((m - self.params.origin[a]) / h).round();
            i32::try_from(v as i64).expect("a box within i32 half-voxels") as u32
        };
        for a in 0..3 {
            w[W_LO + a] = half(info.lo[a], a);
            w[W_HI + a] = half(info.hi[a], a);
        }
        if total == 0 {
            // Pure unloaded coarse summary node: leave W_TOTAL and W_COUNTS at zero so parent
            // `nth_face` walks skip it, and flag it for coarse node evaluation + clear_point rays.
            w[W_FLAGS] = FLAG_UNLOADED_NODE;
            store(out, at, &w);
            return;
        }
        w[W_TOTAL] = total;
        for (l, &n) in counts.iter().enumerate() {
            w[W_COUNTS + l] = n;
        }
        if mixed_unloaded {
            w[W_FLAGS] = FLAG_MIXED_UNLOADED;
        }
        let kids = self.children(g, c);
        let first = out.nodes.len() / NODE_VECS;
        w[W_LO + 3] = first as u32;
        w[W_HI + 3] = kids.len() as u32;
        out.nodes.resize(out.nodes.len() + kids.len() * NODE_VECS, [0; 4]);
        store(out, at, &w);
        for (i, k) in kids.into_iter().enumerate() {
            self.put(k, c, first + i, out);
        }
    }
}

/// Stores a node's words at slot `at`.
fn store(out: &mut FlatLight, at: usize, w: &[u32; NODE_WORDS]) {
    for v in 0..NODE_VECS {
        out.nodes[at * NODE_VECS + v] = [w[4 * v], w[4 * v + 1], w[4 * v + 2], w[4 * v + 3]];
    }
}

// ---- the twin: the shader's functions in f32 ---------------------------------------------------

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// `atan(x)` for `x ≥ 0`: three halvings, then the series to `t⁹` (within `tan(π/32)` the next term
/// is `10⁻¹⁰` of the value), the shader's `atan_portable`.
#[must_use]
pub fn atan_f32(x: f32) -> f32 {
    let flip = x > 1.0;
    let mut t = if flip { 1.0 / x } else { x };
    for _ in 0..3 {
        t /= 1.0 + (1.0 + t * t).sqrt();
    }
    let z = -(t * t);
    let s = t * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z * (1.0 / 9.0)))));
    let r = 8.0 * s;
    if flip { std::f32::consts::FRAC_PI_2 - r } else { r }
}

/// `atan2(y, x)` for `y ≥ 0`, in `[0, π]`.
#[must_use]
pub fn atan2_f32(y: f32, x: f32) -> f32 {
    if x > 0.0 {
        atan_f32(y / x)
    } else if x < 0.0 {
        std::f32::consts::PI - atan_f32(y / -x)
    } else if y > 0.0 {
        std::f32::consts::FRAC_PI_2
    } else {
        0.0
    }
}

fn lambert_point(p: [f32; 3], n: [f32; 3], x: [f32; 3], nf: [f32; 3], weight: f32) -> f32 {
    let u = sub(p, x);
    let r2 = dot(u, u);
    let a = dot(nf, u);
    let b = -dot(n, u);
    if r2 == 0.0 || a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    weight * a * b / (r2 * r2)
}

fn isotropic_point(p: [f32; 3], n: [f32; 3], x: [f32; 3], weight: f32) -> f32 {
    let u = sub(p, x);
    let r2 = dot(u, u);
    let b = -dot(n, u);
    if r2 == 0.0 || b <= 0.0 {
        return 0.0;
    }
    0.25 * weight * b / (r2 * r2.sqrt())
}

/// The face normals in [`Lobe::FACES` (in `cav_core::voxel::emitter`)] order.
const NORMALS: [[f32; 3]; 6] =
    [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];

/// The corners of face `lobe` of the cube at `centre`, side `side`, counter-clockwise seen from
/// outside.
fn face_corners(centre: [f32; 3], side: f32, lobe: usize) -> [[f32; 3]; 4] {
    let (axis, positive) = (lobe / 2, lobe.is_multiple_of(2));
    let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
    let hh = 0.5 * side;
    let mut at = centre;
    at[axis] += if positive { hh } else { -hh };
    let corner = |sb: f32, sc: f32| {
        let mut v = at;
        v[b] += sb * hh;
        v[c] += sc * hh;
        v
    };
    let ccw = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
    if positive { ccw } else { [ccw[0], ccw[3], ccw[2], ccw[1]] }
}

fn straddles(p: [f32; 3], n: [f32; 3], corners: &[[f32; 3]; 4]) -> bool {
    let (mut above, mut below) = (false, false);
    for &c in corners {
        let h = dot(n, sub(c, p));
        above |= h > 0.0;
        below |= h < 0.0;
    }
    above && below
}

/// Lambert's formula for the quad `corners` as the receiver `p`, normal `n` sees it above its horizon.
fn exact_rectangle(p: [f32; 3], n: [f32; 3], corners: &[[f32; 3]; 4]) -> f32 {
    let mut poly = [[0.0f32; 3]; 8];
    let mut len = 0;
    for i in 0..4 {
        let (a, b) = (sub(corners[i], p), sub(corners[(i + 1) % 4], p));
        let (da, db) = (dot(n, a), dot(n, b));
        if da >= 0.0 {
            poly[len] = a;
            len += 1;
        }
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let t = da / (da - db);
            poly[len] = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
            len += 1;
        }
    }
    if len < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..len {
        let (a, b) = (poly[i], poly[(i + 1) % len]);
        let (la, lb) = (dot(a, a).sqrt(), dot(b, b).sqrt());
        if la == 0.0 || lb == 0.0 {
            continue;
        }
        let g = cross(a, b);
        let s = dot(g, g).sqrt();
        if s == 0.0 {
            continue;
        }
        let m = la * lb;
        let (s, c) = (s / m, dot(a, b) / m);
        let g = [g[0] / m, g[1] / m, g[2] / m];
        sum += atan2_f32(s, c) / s * dot(n, g);
    }
    -0.5 * sum
}

/// One face of the cube at `centre` (side `side`) at `p`, normal `n`, per unit radiance, by the
/// leaf rule: exact below 4 sides, 2 × 2 points to 8, one point beyond, exact where the horizon
/// cuts the face. `r2` is the squared distance from `p` to the cube's centre.
fn face_irradiance(p: [f32; 3], n: [f32; 3], centre: [f32; 3], side: f32, lobe: usize, r2: f32) -> f32 {
    let nf = NORMALS[lobe];
    let hh = 0.5 * side;
    let at = [centre[0] + hh * nf[0], centre[1] + hh * nf[1], centre[2] + hh * nf[2]];
    if dot(nf, sub(p, at)) <= 0.0 {
        return 0.0;
    }
    let corners = face_corners(centre, side, lobe);
    let (exact_below, point_beyond) = (16.0 * side * side, 64.0 * side * side);
    let exact = r2 < exact_below || straddles(p, n, &corners);
    if exact {
        return exact_rectangle(p, n, &corners);
    }
    if r2 > point_beyond {
        return lambert_point(p, n, at, nf, side * side);
    }
    // Four points, one in each quarter of the face.
    let axis = lobe / 2;
    let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
    let step = 0.5 * side;
    let mut sum = 0.0;
    for i in 0..2 {
        for j in 0..2 {
            let mut x = at;
            x[b] += (i as f32 + 0.5) * step - hh;
            x[c] += (j as f32 + 0.5) * step - hh;
            sum += lambert_point(p, n, x, nf, step * step);
        }
    }
    sum
}

impl FlatLight {
    /// The six receiver normals, the planted fault applied.
    fn normals(&self) -> [[f32; 3]; 6] {
        let mut n = NORMALS;
        if self.fault == 1 {
            n[0] = [0.866_025_4, 0.5, 0.0];
        }
        n
    }

    fn nf(&self, g: usize, word: usize) -> f32 {
        rowf(&self.nodes, g, word)
    }

    fn vec3(&self, g: usize, word: usize) -> [f32; 3] {
        [self.nf(g, word), self.nf(g, word + 1), self.nf(g, word + 2)]
    }

    /// Whether the way from `ph` to the air in front of `face` (the cell of a volume cell) is
    /// clear of the blocks of `sh`.
    fn clear(&self, face: usize, ph: [i32; 3], sh: &Shadows<'_>, st: &mut RayStats) -> bool {
        let a = self.faces[face * FACE_VECS];
        let lobe = a[3] as usize;
        let cell = [a[0] as i32, a[1] as i32, a[2] as i32];
        let front = if lobe == 6 { cell } else { [0, 1, 2].map(|k| cell[k] + NORMALS[lobe][k] as i32) };
        let ray = sh.grid.cast(ph, front.map(|c| 2 * c + 1));
        st.rays += 1;
        st.steps += ray.steps;
        st.clipped += u32::from(ray.clipped);
        !ray.blocked
    }

    /// One face of a leaf group, at `p` (`ph` in half-voxels), into `acc` (the six faces'
    /// irradiance); with `sh`, only if its ray is clear.
    #[allow(clippy::too_many_arguments)] // the shader's own parameter list, kept one for one
    fn add_leaf(
        &self,
        face: usize,
        p: [f32; 3],
        ph: [i32; 3],
        pitch: f32,
        acc: &mut [f32; 6],
        sh: Option<&Shadows<'_>>,
        st: &mut RayStats,
    ) {
        let normals = self.normals();
        let a = self.faces[face * FACE_VECS];
        let radiance = f32::from_bits(self.faces[face * FACE_VECS + 1][0]);
        let cell = [a[0] as i32, a[1] as i32, a[2] as i32];
        let lobe = a[3] as usize;
        let centre = cell.map(|v| (v as f32 + 0.5) * pitch);
        if lobe != 6 {
            let nf = NORMALS[lobe];
            let hh = 0.5 * pitch;
            let at = [centre[0] + hh * nf[0], centre[1] + hh * nf[1], centre[2] + hh * nf[2]];
            if dot(nf, sub(p, at)) <= 0.0 {
                return;
            }
        }
        let u = sub(p, centre);
        let r2 = dot(u, u);
        let mut e = [0.0f32; 6];
        let mut any = false;
        for (i, n) in normals.iter().enumerate() {
            e[i] = if lobe == 6 {
                isotropic_point(p, *n, centre, 6.0 * pitch * pitch) * (radiance / 6.0)
            } else {
                face_irradiance(p, *n, centre, pitch, lobe, r2) * radiance
            };
            any |= e[i] != 0.0;
        }
        if !any || sh.is_some_and(|sh| !self.clear(face, ph, sh, st)) {
            return;
        }
        for (a, e) in acc.iter_mut().zip(e) {
            *a += e;
        }
    }

    /// The `k`-th face (in the order the reference walks them) of lobe `lobe` below group `g`.
    fn nth_face(&self, mut g: usize, lobe: usize, mut k: u32) -> Option<usize> {
        loop {
            let flags = row(&self.nodes, g, W_FLAGS);
            let total = row(&self.nodes, g, W_TOTAL) as usize;
            if (flags & FLAG_MIXED_UNLOADED) == 0 && total <= DIRECT {
                let first = row(&self.nodes, g, W_FACE) as usize;
                let mut seen = 0;
                for f in first..first + total {
                    if self.faces[f * FACE_VECS][3] as usize == lobe {
                        if seen == k {
                            return Some(f);
                        }
                        seen += 1;
                    }
                }
                return None;
            }
            let first = row(&self.nodes, g, W_LO + 3) as usize;
            let n = row(&self.nodes, g, W_HI + 3) as usize;
            let mut next = None;
            for c in first..first + n {
                let count = row(&self.nodes, c, W_COUNTS + lobe);
                if k < count {
                    next = Some(c);
                    break;
                }
                k -= count;
            }
            g = next?;
        }
    }

    /// Whether the way from `ph` to a point just in front of `pos` (`pos` in metres from grid
    /// origin) is clear of blocks in `sh`.
    fn clear_point(
        &self,
        pos: [f32; 3],
        lobe: usize,
        ph: [i32; 3],
        pitch: f32,
        sh: &Shadows<'_>,
        st: &mut RayStats,
    ) -> bool {
        let target = if lobe == 6 {
            pos
        } else {
            let n = NORMALS[lobe];
            let step = 0.5 * pitch;
            [0, 1, 2].map(|a| pos[a] + n[a] * step)
        };
        let th = target.map(|v| (v / (0.5 * pitch)).round() as i32);
        let ray = sh.grid.cast(ph, th);
        st.rays += 1;
        st.steps += ray.steps;
        st.clipped += u32::from(ray.clipped);
        !ray.blocked
    }

    /// Maximum cut-off radius `r_cut = sqrt(L A / E_MIN)` (metres) over every leaf face,
    /// finest-level node summary, and pure unloaded coarse summary node present in this scene.
    #[must_use]
    pub fn max_cut_off_radius(&self) -> f64 {
        let a2 = self.pitch * self.pitch;
        let mut max_w = 0.0f64;
        for f in 0..self.faces.len() / FACE_VECS {
            let lobe = self.faces[f * FACE_VECS][3];
            let rad = f64::from(f32::from_bits(self.faces[f * FACE_VECS + 1][0]));
            let w = if lobe == 6 { 0.25 * rad * a2 } else { rad * a2 };
            max_w = max_w.max(w);
        }
        let node_count = self.nodes.len() / NODE_VECS;
        for g in 0..node_count {
            let flags = row(&self.nodes, g, W_FLAGS);
            let level = row(&self.nodes, g, W_LEVEL);
            let kids = row(&self.nodes, g, W_HI + 3);
            if (flags & FLAG_UNLOADED_NODE) != 0 || (level == 0 && kids > 0) {
                for l in 0..7 {
                    let w = f64::from(self.nf(g, 4 + 4 * l + 3));
                    let eff = if l == 6 { 0.25 * w } else { w };
                    max_w = max_w.max(eff);
                }
            }
        }
        cav_core::voxel::light::cut_off_radius(max_w)
    }

    /// Control helper for T7 (`docs/research/emissive-light.md` §4.4): replaces coarse (`level >= 1`)
    /// parent node lobe weights with an `any-cover` rule (each parent lobe adopts `4×` its
    /// brightest child's surface lobe weight, or `8×` for isotropic volume), breaking exact flux
    /// conservation across hierarchy levels.
    #[must_use]
    pub fn with_any_cover_coarse_nodes(&self) -> Self {
        let mut out = self.clone();
        let node_count = out.nodes.len() / NODE_VECS;
        for g in (0..node_count).rev() {
            let level = row(&out.nodes, g, W_LEVEL);
            let first = row(&out.nodes, g, W_LO + 3) as usize;
            let kids = row(&out.nodes, g, W_HI + 3) as usize;
            if level == 0 || kids == 0 {
                continue;
            }
            for l in 0..7 {
                let scale = if l == 6 { 8.0f32 } else { 4.0f32 };
                let mut brightest = 0.0f32;
                for c in first..first + kids {
                    let cw = rowf(&out.nodes, c, 4 + 4 * l + 3);
                    brightest = brightest.max(cw);
                }
                if brightest > 0.0 {
                    let word = 4 + 4 * l + 3;
                    out.nodes[g * NODE_VECS + word / 4][word % 4] = (brightest * scale).to_bits();
                }
            }
        }
        out
    }

    /// Control helper for `EL-4` (`docs/research/emissive-light.md` §4.4): strips
    /// [`FLAG_UNLOADED_NODE`] from pure unloaded coarse summary nodes so they are skipped like
    /// pre-LOD zero-leaf nodes (reproducing the dark-unloaded-chunk failing control).
    #[must_use]
    pub fn without_unloaded_coarse_nodes(&self) -> Self {
        let mut out = self.clone();
        let node_count = out.nodes.len() / NODE_VECS;
        for g in 0..node_count {
            let flags = row(&out.nodes, g, W_FLAGS);
            if (flags & FLAG_UNLOADED_NODE) != 0 {
                out.nodes[g * NODE_VECS + W_FLAGS / 4][W_FLAGS % 4] = flags & !FLAG_UNLOADED_NODE;
            }
        }
        out
    }

    /// Encodes this [`FlatLight`] into a lossless little-endian byte stream for cross-worker
    /// transfer.
    #[must_use]
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(48 + (self.nodes.len() + self.faces.len()) * 16);
        out.extend_from_slice(&self.pitch.to_bits().to_le_bytes());
        out.extend_from_slice(&self.epsilon.to_bits().to_le_bytes());
        out.extend_from_slice(&self.max_nodes.to_le_bytes());
        out.extend_from_slice(&self.fault.to_le_bytes());
        for pair in &self.roots {
            for &v in pair {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        for row in &self.nodes {
            for &w in row {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.faces.len() as u32).to_le_bytes());
        for row in &self.faces {
            for &w in row {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    /// Decodes a [`FlatLight`] previously encoded with [`Self::to_wire_bytes`].
    ///
    /// # Errors
    /// Returns an error if `bytes` is truncated, malformed, or has trailing bytes.
    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut at = 0usize;
        let take = |at: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = at.checked_add(n).ok_or_else(|| "flat light wire overflow".to_owned())?;
            let slice = bytes.get(*at..end).ok_or_else(|| "flat light wire truncated".to_owned())?;
            *at = end;
            Ok(slice)
        };
        let get_u32 = |at: &mut usize| -> Result<u32, String> {
            Ok(u32::from_le_bytes(take(at, 4)?.try_into().expect("4 bytes")))
        };
        let get_u64 = |at: &mut usize| -> Result<u64, String> {
            Ok(u64::from_le_bytes(take(at, 8)?.try_into().expect("8 bytes")))
        };
        let get_rows = |at: &mut usize| -> Result<Vec<[u32; 4]>, String> {
            let count = get_u32(at)? as usize;
            let need = count.checked_mul(16).ok_or_else(|| "flat light count overflow".to_owned())?;
            if bytes.len().saturating_sub(*at) < need {
                return Err("flat light row count exceeds buffer".to_owned());
            }
            let mut rows = Vec::with_capacity(count);
            for _ in 0..count {
                rows.push([get_u32(at)?, get_u32(at)?, get_u32(at)?, get_u32(at)?]);
            }
            Ok(rows)
        };
        let pitch = f64::from_bits(get_u64(&mut at)?);
        let epsilon = f32::from_bits(get_u32(&mut at)?);
        let max_nodes = get_u32(&mut at)?;
        let fault = get_u32(&mut at)?;
        let mut roots = [[0u32; 2]; 3];
        for pair in &mut roots {
            *pair = [get_u32(&mut at)?, get_u32(&mut at)?];
        }
        let nodes = get_rows(&mut at)?;
        let faces = get_rows(&mut at)?;
        if at != bytes.len() {
            return Err("flat light wire trailing bytes".to_owned());
        }
        Ok(Self { pitch, epsilon, max_nodes, fault, nodes, faces, roots })
    }

    /// Whether group `g` may stand for its faces at `p` (`ph` the same point in half-voxels).
    fn usable(
        &self,
        g: usize,
        p: [f32; 3],
        ph: [i32; 3],
        pitch: f32,
        eps: f32,
        history_eye: Option<[f32; 3]>,
    ) -> bool {
        let x = self.vec3(g, 0);
        let u = sub(p, x);
        let d = dot(u, u).sqrt();
        let reach = self.nf(g, 3);
        if d - reach <= FAR_CELLS * pitch {
            return false;
        }
        for (a, &q) in ph.iter().enumerate() {
            let lo = row(&self.nodes, g, W_LO + a) as i32;
            let hi = row(&self.nodes, g, W_HI + a) as i32;
            if lo < q && q < hi {
                return false;
            }
        }
        if self.fault == 3 {
            let side = self.nf(g, W_SIDE);
            return d > 0.0 && 0.1 * (side / d) * (side / d) <= eps;
        }
        let mut gate_d = d;
        if self.fault == 4
            && let Some(he) = history_eye
        {
            let hu = sub(he, x);
            let hd = dot(hu, hu).sqrt();
            if hd > gate_d {
                gate_d = hd;
            }
        }
        let gap = gate_d - reach;
        if gap <= 0.0 {
            return false;
        }
        let s2 = self.nf(g, W_S2);
        3.0 * s2 * gate_d * gate_d <= eps * (gap * gap) * (gap * gap)
    }

    /// The node's analytic light at `p`, added to `acc`.
    fn add_node(&self, g: usize, p: [f32; 3], acc: &mut [f32; 6]) {
        for (i, n) in self.normals().iter().enumerate() {
            let mut e = 0.0;
            for (l, normal) in NORMALS.iter().enumerate() {
                let w = self.nf(g, 4 + 4 * l + 3);
                if w != 0.0 {
                    e += lambert_point(p, *n, self.vec3(g, 4 + 4 * l), *normal, w);
                }
            }
            let w = self.nf(g, 4 + 4 * 6 + 3);
            if w != 0.0 {
                e += isotropic_point(p, *n, self.vec3(g, 4 + 4 * 6), w);
            }
            acc[i] += e;
        }
    }

    /// One colour's light at `p` with the cut at `eps`: the six faces and how many groups it used.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn cut(
        &self,
        colour: usize,
        p: [f32; 3],
        ph: [i32; 3],
        eps: f32,
        sh: Option<&Shadows<'_>>,
        history_eye: Option<[f32; 3]>,
        st: &mut RayStats,
    ) -> ([f32; 6], u32) {
        let pitch = self.pitch as f32;
        let mut acc = [0.0f32; 6];
        let mut nodes = 0u32;
        let [first, count] = self.roots[colour];
        let mut stack: Vec<usize> = (first..first + count).rev().map(|g| g as usize).collect();
        while let Some(g) = stack.pop() {
            if self.fault == 5 && nodes >= self.max_nodes {
                break;
            }
            let flags = row(&self.nodes, g, W_FLAGS);
            if (flags & FLAG_UNLOADED_NODE) != 0 {
                let x = self.vec3(g, 0);
                let mut facing_lobe = [false; 7];
                facing_lobe[6] = true;
                let mut has_facing_flux = self.nf(g, 4 + 4 * 6 + 3) > 0.0;
                for (l, normal) in NORMALS.iter().enumerate() {
                    if dot(*normal, sub(p, x)) > 0.0 {
                        facing_lobe[l] = true;
                        has_facing_flux |= self.nf(g, 4 + 4 * l + 3) > 0.0;
                    }
                }
                if !has_facing_flux {
                    continue;
                }
                let Some(sh) = sh else {
                    nodes += 1;
                    self.add_node(g, p, &mut acc);
                    continue;
                };
                let (mut lit, mut asked) = (0u32, 0u32);
                for (l, &on) in facing_lobe.iter().enumerate() {
                    if on && self.nf(g, 4 + 4 * l + 3) > 0.0 {
                        lit += u32::from(self.clear_point(self.vec3(g, 4 + 4 * l), l, ph, pitch, sh, st));
                        asked += 1;
                    }
                }
                if lit == asked {
                    nodes += 1;
                    self.add_node(g, p, &mut acc);
                } else if lit > 0 {
                    nodes += 1;
                    let vis = lit as f32 / asked as f32;
                    let mut tmp = [0.0f32; 6];
                    self.add_node(g, p, &mut tmp);
                    for (a, t) in acc.iter_mut().zip(tmp) {
                        *a += t * vis;
                    }
                }
                continue;
            }
            let total = row(&self.nodes, g, W_TOTAL) as usize;
            if total == 0 {
                continue;
            }
            let mixed_unloaded = (flags & FLAG_MIXED_UNLOADED) != 0;
            if !mixed_unloaded && total <= DIRECT {
                let first = row(&self.nodes, g, W_FACE) as usize;
                for f in first..first + total {
                    self.add_leaf(f, p, ph, pitch, &mut acc, sh, st);
                }
                continue;
            }
            let first_child = row(&self.nodes, g, W_LO + 3) as usize;
            let child_count = row(&self.nodes, g, W_HI + 3) as usize;
            if !self.usable(g, p, ph, pitch, eps, history_eye) {
                stack.extend((first_child..first_child + child_count).rev());
                continue;
            }
            // The lobes that face the point, judged from the centroid.
            let x = self.vec3(g, 0);
            let mut facing_lobe = [false; 7];
            facing_lobe[6] = true;
            let mut facing = row(&self.nodes, g, W_COUNTS + 6);
            let mut has_facing_flux = self.nf(g, 4 + 4 * 6 + 3) > 0.0;
            for (l, normal) in NORMALS.iter().enumerate() {
                if dot(*normal, sub(p, x)) > 0.0 {
                    facing_lobe[l] = true;
                    facing += row(&self.nodes, g, W_COUNTS + l);
                    has_facing_flux |= self.nf(g, 4 + 4 * l + 3) > 0.0;
                }
            }
            if !has_facing_flux || (!mixed_unloaded && facing == 0) {
                continue;
            }
            let Some(sh) = sh else {
                nodes += 1;
                self.add_node(g, p, &mut acc);
                continue;
            };
            if mixed_unloaded
                && (facing as usize <= DIRECT
                    || (0..7).any(|l| {
                        facing_lobe[l]
                            && self.nf(g, 4 + 4 * l + 3) > 0.0
                            && row(&self.nodes, g, W_COUNTS + l) == 0
                    }))
            {
                stack.extend((first_child..first_child + child_count).rev());
                continue;
            }
            if facing as usize <= DIRECT {
                for (l, &on) in facing_lobe.iter().enumerate().filter(|(_, on)| **on) {
                    debug_assert!(on);
                    for k in 0..row(&self.nodes, g, W_COUNTS + l) {
                        if let Some(f) = self.nth_face(g, l, k) {
                            self.add_leaf(f, p, ph, pitch, &mut acc, Some(sh), st);
                        }
                    }
                }
                continue;
            }
            // Rays: `strata` a lobe that faces the point, at both ends of its run of faces and
            // between (or, as a control, one for the whole node).
            let (mut lit, mut asked) = (0u32, 0u32);
            match sh.rule {
                RayRule::Adaptive => {
                    for (l, &on) in facing_lobe.iter().enumerate() {
                        let n = row(&self.nodes, g, W_COUNTS + l);
                        if !on || n == 0 {
                            continue;
                        }
                        for j in 0..sh.strata {
                            let k = if sh.strata == 1 { (n - 1) / 2 } else { j * (n - 1) / (sh.strata - 1) };
                            let f = self.nth_face(g, l, k).expect("a rank below the count");
                            lit += u32::from(self.clear(f, ph, sh, st));
                            asked += 1;
                        }
                    }
                }
                RayRule::OneHashed => {
                    let mut k = hash_unit(ph) % facing;
                    for (l, &on) in facing_lobe.iter().enumerate() {
                        let n = row(&self.nodes, g, W_COUNTS + l);
                        if !on {
                            continue;
                        }
                        if k < n {
                            let f = self.nth_face(g, l, k).expect("a rank below the count");
                            lit += u32::from(self.clear(f, ph, sh, st));
                            asked += 1;
                            break;
                        }
                        k -= n;
                    }
                }
            }
            if lit == asked {
                nodes += 1;
                self.add_node(g, p, &mut acc);
            } else if lit > 0 && sh.rule == RayRule::Adaptive {
                stack.extend((first_child..first_child + child_count).rev());
            }
        }
        (acc, nodes)
    }

    /// The ambient cube at the point `ph` half-voxels from the grid's origin on each axis (a
    /// volume cell's centre is `(2 i + 1) · cell` there, `cell` its side in voxels), unshadowed.
    #[must_use]
    pub fn ambient_cube(&self, ph: [i32; 3]) -> FlatCube {
        self.ambient_cube_with(ph, None).0
    }

    /// The same, with the rays of `sh` (if any), and what they cost.
    #[must_use]
    pub fn ambient_cube_with(&self, ph: [i32; 3], sh: Option<&Shadows<'_>>) -> (FlatCube, RayStats) {
        self.ambient_cube_with_history(ph, sh, None)
    }

    /// As [`Self::ambient_cube_with`], supplying an optional previous camera eye position `history_eye`
    /// (metres from grid origin) for the `fault == 4` camera-history control.
    #[must_use]
    pub fn ambient_cube_with_history(
        &self,
        ph: [i32; 3],
        sh: Option<&Shadows<'_>>,
        history_eye: Option<[f32; 3]>,
    ) -> (FlatCube, RayStats) {
        let h = (0.5 * self.pitch) as f32;
        let p = ph.map(|v| v as f32 * h);
        let mut faces = [[0.0f32; 3]; 6];
        let mut nodes = 0;
        let mut epsilon = self.epsilon;
        let mut over_cap = false;
        let mut st = RayStats::default();
        for c in 0..3 {
            let mut eps = self.epsilon;
            let mut found = None;
            let mut over = false;
            for _ in 0..64 {
                let r = self.cut(c, p, ph, eps, sh, history_eye, &mut st);
                if self.fault == 5 || r.1 <= self.max_nodes {
                    found = Some(r);
                    break;
                }
                over = true;
                eps *= 2.0;
            }
            let (acc, n) = found.unwrap_or_else(|| self.cut(c, p, ph, eps, sh, history_eye, &mut st));
            for (face, &e) in faces.iter_mut().zip(&acc) {
                face[c] = e;
            }
            nodes += n;
            epsilon = epsilon.max(eps);
            over_cap |= over;
        }
        (FlatCube { faces, nodes, epsilon, over_cap }, st)
    }
}

/// A number from a point (the control's hash, PCG's output step over the three indices).
fn hash_unit(ph: [i32; 3]) -> u32 {
    let mut x = (ph[0] as u32).wrapping_mul(73_856_093)
        ^ (ph[1] as u32).wrapping_mul(19_349_663)
        ^ (ph[2] as u32).wrapping_mul(83_492_791);
    x = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    (x >> 22) ^ x
}
