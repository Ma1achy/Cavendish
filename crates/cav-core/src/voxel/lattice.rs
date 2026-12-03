//! Lattice moments: a sampled tree's mass moments as **integer sums**, exact and free of order and
//! of thread count, and the mass properties of a rigid body made from them (`docs/slices/S7.md`
//! §2, TASK-S7-08).
//!
//! **Why integers.** A tree of sampled counts is a pile of uniform cubes on a lattice. Every
//! quantity a rigid body needs from it (mass, centre of mass, inertia) is a sum over those cubes
//! of a polynomial in integers: the count of samples, the cube's position on the lattice, its
//! side. Integer sums have no rounding, so they do not depend on the order the leaves are
//! visited or on how many threads add them up, and two bodies cut from one parent add up to the
//! parent exactly. `f64` partial sums are none of those. The floating-point work is left to the
//! end: one conversion and one division.
//!
//! **Units of the lattice.** Lengths are counted in **half a finest cell**, from the grid's
//! corner ([`Grid::origin`](super::Grid)), so that the centre of every cube, whatever its level,
//! is a whole number: a cube of `2^level` cells starting at cell `c` has its centre at
//! `2c + 2^level` half cells. Samples are counted in [`LatticeSums::n`]: `Σ count × 8^level`
//! (a body of at most 1024³ cells and at most 216 samples a cell has `n < 2³⁸`; the centres are at
//! most `2¹¹`). The moments are raw (about the grid's corner, not central):
//!
//! - first, `Σ n·C_a`;
//! - second, `Σ n·(C_a C_b + δ_ab s²/3)` with `s` the cube's side in cells, which is the cube's
//!   own variance `(2s)²/12` in half cells; the sums are held **times 3**, so that they are
//!   integers (the 12 of a uniform cube's second moment, `docs/slices/S7.md` §2);
//! - third, `Σ n·(C_a C_b C_c + (s²/3)(δ_ab C_c + δ_ac C_b + δ_bc C_a))`, also times 3. The
//!   third moments are below `2⁷³`, inside `i128`.
//!
//! A body of several materials ([`VoxTree::units`]) keeps one set of sums per material, since each
//! material weighs its own `kg` a sample.
//!
//! **What is exact and what is not.** The sums, and the central second moments made from them (an
//! `i128` numerator over `3 N`: [`LatticeSums::central_second_numerators`]) are exact. A body of
//! one weight a sample has its mass as `N × unit` with one rounding, its centre of mass as one
//! division of exact integers and its inertia as exact integers times one factor. A body of
//! several weights adds its materials' `f64` contributions in material order (a fixed order, so
//! the same bits on every run, but not exact). A tree with cut cells ([`VoxTree::cuts`]) or cells
//! several materials share ([`VoxTree::mixed`]) holds `f64` piece masses that no integer sum
//! holds: [`LatticeMoments::of`] refuses it, and [`MassProperties::of_tree`] takes the tree's own
//! `f64` moments ([`VoxTree::body`]) and says so ([`MassSource::Moments`]).
//!
//! **The collision surface and the mass.** The body weighed here is the body the read reads: each
//! leaf a uniform cube of `count × 8^level × unit` kilograms, not a solid made of the cells whose
//! `count` is more than half. The dynamics' collision surface is within half a cell of this mass
//! surface, as `docs/slices/S7.md` §2 says.
//!
//! **The principal frame** ([`Principal`]) is a cyclic Jacobi eigendecomposition of the inertia
//! tensor in a fixed sweep order with a fixed sign rule, in `+ − × ÷ √` only, so it is the same
//! bits on every machine.

use std::ops::{Add, AddAssign};

use crate::{Quat, Vec3};

use super::morton::decode;
use super::tree::{Leaf, VoxTree};
use super::{Grid, VoxelError};

/// The integer sums of one set of leaves (one material's, or all of them): see the module's
/// header for the units. Adding two is exact, so the sums of a body are the sums of its parts, in
/// any order and in any grouping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LatticeSums {
    /// `N`: sample points, `Σ count × 8^level`.
    pub n: i128,
    /// `Σ n·C_a` for `a` = x, y, z; `C` the cube's centre in half cells from the grid's corner.
    pub first: [i128; 3],
    /// Three times the raw second moments `Σ n (C_a C_b + δ_ab s²/3)`, in the order xx, yy, zz,
    /// xy, xz, yz (as [`Moments::second`](super::Moments::second)).
    pub second3: [i128; 6],
    /// Three times the raw third moments, in the order of [`Moments::third`](super::Moments::third).
    pub third3: [i128; 10],
}

/// The axis pairs of [`LatticeSums::second3`], in its order.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

impl LatticeSums {
    /// The sums of no leaf.
    pub const ZERO: Self = Self { n: 0, first: [0; 3], second3: [0; 6], third3: [0; 10] };

    /// Adds one leaf (a uniform cube of `count × 8^level` samples).
    pub fn add_leaf(&mut self, leaf: &Leaf) {
        let n = i128::from(leaf.samples());
        let side = i128::from(1u32 << leaf.level);
        let corner = decode(leaf.key);
        let centre = [0, 1, 2].map(|a| 2 * i128::from(corner[a]) + side);
        // The cube's own variance times three, per unit of n: s².
        let own = n * side * side;
        self.n += n;
        for a in 0..3 {
            self.first[a] += n * centre[a];
        }
        for (i, &(a, b)) in PAIRS.iter().enumerate() {
            self.second3[i] += 3 * n * centre[a] * centre[b] + if a == b { own } else { 0 };
        }
        for (i, &(a, b, c)) in super::tree::THIRD.iter().enumerate() {
            let delta = |p: usize, q: usize| i128::from(p == q);
            self.third3[i] += 3 * n * centre[a] * centre[b] * centre[c]
                + own * (delta(a, b) * centre[c] + delta(a, c) * centre[b] + delta(b, c) * centre[a]);
        }
    }

    /// The sums of `leaves`, in any order: the same however they are split and merged.
    #[must_use]
    pub fn of_leaves(leaves: &[Leaf]) -> Self {
        let mut sums = Self::ZERO;
        for leaf in leaves {
            sums.add_leaf(leaf);
        }
        sums
    }

    /// The sums with every position measured from the half-cell point `origin` instead of the
    /// grid's corner, all of first, second and third moments, exact (the shift is a polynomial in
    /// integers).
    #[must_use]
    pub fn about(&self, origin: [i128; 3]) -> Self {
        let mut out = *self;
        for a in 0..3 {
            out.first[a] = self.first[a] - self.n * origin[a];
        }
        for (i, &(a, b)) in PAIRS.iter().enumerate() {
            out.second3[i] = self.second3[i] - 3 * origin[b] * self.first[a] - 3 * origin[a] * self.first[b]
                + 3 * self.n * origin[a] * origin[b];
        }
        // Σ n Π(x_i − o_i) = xyz − o_a·x_b x_c − o_b·x_a x_c − o_c·x_a x_b + o_a o_b x_c + o_a o_c x_b
        // + o_b o_c x_a − o_a o_b o_c, all times three, from the unshifted sums.
        for (i, &(a, b, c)) in super::tree::THIRD.iter().enumerate() {
            let pair = |p: usize, q: usize| self.second3[super::tree::second_index(p, q)];
            out.third3[i] =
                self.third3[i] - origin[a] * pair(b, c) - origin[b] * pair(a, c) - origin[c] * pair(a, b)
                    + 3 * (origin[a] * origin[b] * self.first[c]
                        + origin[a] * origin[c] * self.first[b]
                        + origin[b] * origin[c] * self.first[a])
                    - 3 * self.n * origin[a] * origin[b] * origin[c];
        }
        out
    }

    /// `N · Σ n (x_a x_b)·3 − 3 F_a F_b`: the central second moments, times `3 N`, for the axis
    /// pairs in the order xx, yy, zz, xy, xz, yz, each an exact integer. Dividing by `3 N` gives
    /// the central second moment in squared half cells per sample: `Σ n (x_a − c_a)(x_b − c_b)`.
    /// Below `2^104` for any tree.
    #[must_use]
    pub fn central_second_numerators(&self) -> [i128; 6] {
        let mut out = [0i128; 6];
        for (i, &(a, b)) in PAIRS.iter().enumerate() {
            out[i] = self.n * self.second3[i] - 3 * self.first[a] * self.first[b];
        }
        out
    }
}

impl Add for LatticeSums {
    type Output = Self;

    fn add(mut self, o: Self) -> Self {
        self += o;
        self
    }
}

impl AddAssign for LatticeSums {
    fn add_assign(&mut self, o: Self) {
        self.n += o.n;
        for a in 0..3 {
            self.first[a] += o.first[a];
        }
        for i in 0..6 {
            self.second3[i] += o.second3[i];
        }
        for i in 0..10 {
            self.third3[i] += o.third3[i];
        }
    }
}

/// One material's sums and what a sample point of it weighs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialSums {
    /// The material: an index into the body's palette.
    pub material: u8,
    /// Kilograms a sample point of this material.
    pub unit: f64,
    /// Its leaves' sums.
    pub sums: LatticeSums,
}

/// A tree's lattice moments, per material, with the grid they are counted on.
#[derive(Clone, Debug, PartialEq)]
pub struct LatticeMoments {
    /// The grid the half-cell positions are counted on.
    pub grid: Grid,
    /// The materials with any leaf, ascending by material.
    pub materials: Vec<MaterialSums>,
}

impl LatticeMoments {
    /// The lattice moments of `tree`.
    ///
    /// # Errors
    /// When the tree has cut cells or cells several materials share: their masses are `f64` piece
    /// masses, not counts, and no integer sum holds them (use [`MassProperties::of_tree`], which
    /// takes the tree's own moments for such a body).
    pub fn of(tree: &VoxTree) -> Result<Self, VoxelError> {
        if !tree.cuts.is_empty() || !tree.mixed.is_empty() {
            return Err(VoxelError(
                "lattice moments are for trees of sampled counts: this tree has cut cells or shared cells, \
                 whose masses are not counts"
                    .into(),
            ));
        }
        let mut materials: Vec<MaterialSums> = Vec::new();
        for leaf in &tree.leaves {
            let at = match materials.binary_search_by_key(&leaf.material, |m| m.material) {
                Ok(at) => at,
                Err(at) => {
                    let unit = if tree.units.is_empty() {
                        tree.unit
                    } else {
                        tree.units[usize::from(leaf.material)]
                    };
                    materials
                        .insert(at, MaterialSums { material: leaf.material, unit, sums: LatticeSums::ZERO });
                    at
                }
            };
            materials[at].sums.add_leaf(leaf);
        }
        Ok(Self { grid: tree.grid, materials })
    }

    /// All the materials' sums together, exact. (Only meaningful as a mass when every material
    /// weighs the same.)
    #[must_use]
    pub fn total(&self) -> LatticeSums {
        self.materials.iter().fold(LatticeSums::ZERO, |sum, m| sum + m.sums)
    }

    /// `N`: the sample points of the whole body.
    #[must_use]
    pub fn samples(&self) -> i128 {
        self.materials.iter().map(|m| m.sums.n).sum()
    }

    /// The body's mass properties, from the sums. See the module's header for what is exact.
    #[must_use]
    pub fn mass_properties(&self) -> MassProperties {
        let total = self.total();
        // The integer point nearest below the centre of the samples: every sum is then moved to be
        // about it, exactly, so that what is left to round is small.
        let origin = [0, 1, 2].map(|a| total.first[a].div_euclid(total.n));
        let h = 0.5 * self.grid.pitch;
        let one_weight = self.materials.windows(2).all(|w| w[0].unit.to_bits() == w[1].unit.to_bits());
        let (mass, offset, second) = if one_weight {
            let unit = self.materials[0].unit;
            let shifted = total.about(origin);
            let numer = shifted.central_second_numerators();
            // Central second moments Σ m (x−c)(x−c) in kg m²: unit · numerator / (3 N) · h².
            // The numerator is exact; it is converted once and divided by 3 N once.
            let per = unit * h * h / (3.0 * total.n as f64);
            let mass = total.n as f64 * unit;
            let offset = [0, 1, 2].map(|a| shifted.first[a] as f64 / total.n as f64);
            (mass, offset, numer.map(|v| v as f64 * per))
        } else {
            // Weights differ by material: the sums about the integer point, weighted, in material
            // order (a fixed order).
            let mut mass = 0.0;
            let mut first = [0.0; 3];
            let mut raw = [0.0; 6];
            for m in &self.materials {
                let s = m.sums.about(origin);
                mass += m.unit * s.n as f64;
                for a in 0..3 {
                    first[a] += m.unit * s.first[a] as f64;
                }
                for i in 0..6 {
                    raw[i] += m.unit * (s.second3[i] as f64) / 3.0;
                }
            }
            let offset = first.map(|f| f / mass);
            let mut second = [0.0; 6];
            for (i, &(a, b)) in PAIRS.iter().enumerate() {
                second[i] = (raw[i] - first[a] * first[b] / mass) * h * h;
            }
            (mass, offset, second)
        };
        let at = |a: usize| self.grid_origin(a) + h * (origin[a] as f64 + offset[a]);
        let centre = Vec3::new(at(0), at(1), at(2));
        MassProperties::from_second(mass, centre, second, MassSource::Lattice)
    }

    fn grid_origin(&self, axis: usize) -> f64 {
        [self.grid.origin.x, self.grid.origin.y, self.grid.origin.z][axis]
    }
}

/// Where a body's mass properties came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MassSource {
    /// Integer lattice sums ([`LatticeMoments`]): exact and order-free.
    Lattice,
    /// The tree's `f64` moments ([`VoxTree::body`]), for a tree with cut cells or shared cells.
    Moments,
}

/// A rigid body's mass properties: what the dynamics need of a tree. The frame is the tree's own
/// (the body's frame: metres, x east, y north, z up when the body is unturned); kilograms and
/// kg m².
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProperties {
    /// Kilograms.
    pub mass: f64,
    /// The centre of mass, metres, the body's frame.
    pub centre: Vec3,
    /// The inertia tensor about the centre of mass in the body's axes, kg m², as
    /// `[xx, yy, zz, xy, xz, yz]` with the products of inertia negated, as
    /// [`Moments::inertia`](super::Moments::inertia).
    pub inertia: [f64; 6],
    /// Its principal axes and moments.
    pub principal: Principal,
    /// How they were made.
    pub source: MassSource,
}

impl MassProperties {
    /// The mass properties of `tree`: by integer sums when it is a tree of sampled counts
    /// ([`MassSource::Lattice`]), by its `f64` moments otherwise ([`MassSource::Moments`]).
    #[must_use]
    pub fn of_tree(tree: &VoxTree) -> Self {
        match LatticeMoments::of(tree) {
            Ok(lattice) => lattice.mass_properties(),
            Err(_) => {
                let body = tree.body();
                Self::from_second(body.mass, body.centre, body.second, MassSource::Moments)
            }
        }
    }

    /// From the central second moments `S = Σ m (x−c)(x−c)ᵀ` (as [`Moments::second`](super::Moments::second)).
    fn from_second(mass: f64, centre: Vec3, second: [f64; 6], source: MassSource) -> Self {
        let trace = second[0] + second[1] + second[2];
        let inertia =
            [trace - second[0], trace - second[1], trace - second[2], -second[3], -second[4], -second[5]];
        Self { mass, centre, inertia, principal: Principal::of(inertia), source }
    }
}

/// The principal frame of an inertia tensor: its eigenvectors and eigenvalues by a cyclic Jacobi
/// method in a fixed order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Principal {
    /// The principal moments, kg m², ascending.
    pub moments: [f64; 3],
    /// The principal axes in the body's frame, unit vectors, by principal moment: `axes[i]` is the
    /// axis of `moments[i]`. Right-handed (`axes[0] × axes[1] = axes[2]`); each of the first two has
    /// its largest component positive (the first of equals), the third is made from them.
    pub axes: [[f64; 3]; 3],
}

/// The most sweeps of the Jacobi method. A 3×3 converges in about six.
const MAX_SWEEPS: usize = 32;

impl Principal {
    /// The principal frame of the symmetric tensor `[xx, yy, zz, xy, xz, yz]` (the products with
    /// their sign, as the matrix's own entries).
    ///
    /// Each sweep rotates away the entries `(0,1)`, `(0,2)`, `(1,2)` in that order, with the
    /// smaller angle of the two that do it. It stops when the off-diagonal entries are zero or
    /// negligible against both diagonal entries it joins (`|a_pq| × 100` adds nothing to either, Numerical Recipes' test), or after
    /// [`MAX_SWEEPS`]. Basic operations and `√` only.
    #[must_use]
    pub fn of(tensor: [f64; 6]) -> Self {
        let mut a = [
            [tensor[0], tensor[3], tensor[4]],
            [tensor[3], tensor[1], tensor[5]],
            [tensor[4], tensor[5], tensor[2]],
        ];
        let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..MAX_SWEEPS {
            let mut rotated = false;
            for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
                let apq = a[p][q];
                // Negligible against both diagonal entries it joins: set to zero and skip.
                if apq == 0.0
                    || (a[p][p].abs() + 100.0 * apq.abs() == a[p][p].abs()
                        && a[q][q].abs() + 100.0 * apq.abs() == a[q][q].abs())
                {
                    a[p][q] = 0.0;
                    a[q][p] = 0.0;
                    continue;
                }
                rotated = true;
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if theta == 0.0 {
                    1.0
                } else if theta.abs() > 1e100 {
                    0.5 / theta
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                // A ← Jᵀ A J, with J the rotation in the (p, q) plane.
                for row in &mut a {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                for k in 0..3 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for row in &mut v {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
            if !rotated {
                break;
            }
        }
        // Eigenpairs, ascending by value (a stable order: equal values keep their column order).
        let mut order = [0usize, 1, 2];
        for i in 1..3 {
            let mut j = i;
            while j > 0 && a[order[j - 1]][order[j - 1]] > a[order[j]][order[j]] {
                order.swap(j - 1, j);
                j -= 1;
            }
        }
        let moments = order.map(|i| a[i][i]);
        let mut axes = order.map(|i| [v[0][i], v[1][i], v[2][i]]);
        // The sign rule: the largest component of each of the first two is positive.
        for axis in &mut axes[..2] {
            let mut at = 0;
            for k in 1..3 {
                if axis[k].abs() > axis[at].abs() {
                    at = k;
                }
            }
            if axis[at] < 0.0 {
                *axis = axis.map(|x| -x);
            }
        }
        // The third completes a right-handed frame.
        let (x, y) = (axes[0], axes[1]);
        let z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        let length = (z[0] * z[0] + z[1] * z[1] + z[2] * z[2]).sqrt();
        axes[2] = z.map(|c| c / length);
        Self { moments, axes }
    }

    /// The rotation matrix `Q` whose columns are the axes: it takes principal coordinates to the
    /// body's, `v_body = Q v_principal`.
    #[must_use]
    pub fn matrix(&self) -> [[f64; 3]; 3] {
        let ax = &self.axes;
        [[ax[0][0], ax[1][0], ax[2][0]], [ax[0][1], ax[1][1], ax[2][1]], [ax[0][2], ax[1][2], ax[2][2]]]
    }

    /// `Q` as a unit quaternion (Shepperd's method: the largest of four candidates, so no
    /// division by a small number).
    #[must_use]
    pub fn rotation(&self) -> Quat {
        let m = self.matrix();
        let trace = m[0][0] + m[1][1] + m[2][2];
        let q = if trace >= m[0][0] && trace >= m[1][1] && trace >= m[2][2] {
            let s = 2.0 * (1.0 + trace).sqrt();
            Quat {
                w: 0.25 * s,
                x: (m[2][1] - m[1][2]) / s,
                y: (m[0][2] - m[2][0]) / s,
                z: (m[1][0] - m[0][1]) / s,
            }
        } else if m[0][0] >= m[1][1] && m[0][0] >= m[2][2] {
            let s = 2.0 * (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt();
            Quat {
                w: (m[2][1] - m[1][2]) / s,
                x: 0.25 * s,
                y: (m[0][1] + m[1][0]) / s,
                z: (m[0][2] + m[2][0]) / s,
            }
        } else if m[1][1] >= m[2][2] {
            let s = 2.0 * (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt();
            Quat {
                w: (m[0][2] - m[2][0]) / s,
                x: (m[0][1] + m[1][0]) / s,
                y: 0.25 * s,
                z: (m[1][2] + m[2][1]) / s,
            }
        } else {
            let s = 2.0 * (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt();
            Quat {
                w: (m[1][0] - m[0][1]) / s,
                x: (m[0][2] + m[2][0]) / s,
                y: (m[1][2] + m[2][1]) / s,
                z: 0.25 * s,
            }
        };
        q.normalised()
    }

    /// `Q Λ Qᵀ` as `[xx, yy, zz, xy, xz, yz]`: the tensor the frame was made from, up to rounding.
    #[must_use]
    pub fn tensor(&self) -> [f64; 6] {
        let q = self.matrix();
        let entry = |a: usize, b: usize| (0..3).map(|k| q[a][k] * self.moments[k] * q[b][k]).sum::<f64>();
        [entry(0, 0), entry(1, 1), entry(2, 2), entry(0, 1), entry(0, 2), entry(1, 2)]
    }
}
