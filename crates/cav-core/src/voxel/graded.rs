//! The read of a graded leaf: a cube whose density varies ([`crate::density`], TASK-S6-07).
//!
//! A graded leaf of side `s` centred at `c` carries its exact moments to third order. It is read
//! as two parts (`docs/slices/S6.md` §2, "The tree"):
//!
//! - **its best linear density**, `ρ̄ + g·(x − c)`: `ρ̄` the leaf's mean (its mass over its
//!   volume) and `g = 12 F / (V s²)` from its first moment `F` about `c` (the linear density with
//!   the same mass and first moment). For a field of degree ≤ 1 this *is* the leaf's density. It
//!   is read exactly: the uniform cube `ρ̄` by the cube kernel ([`super::kernel::cube_difference`]),
//!   and the zero-mean part `g·(x − c)` within [`LINEAR_CUBE_WITHIN`] sides by the linear closed
//!   form of TASK-S6-16 ([`crate::polyhedral::Faceted::field_linear`]) on a cube, beyond by a
//!   5 × 5 × 5 Gauss–Legendre set of points, whose moments are the part's to the eighth order
//!   (what it leaves out starts at the ninth: `(s/R)⁹` of the part), and farther, where the fifth
//!   order on is bounded ([`super::kernel::moments_bound`]) within `ε` of the leaf's monopole (the
//!   rounding the cube kernel allows itself), by its dipole and octupole alone (it is odd: its
//!   even moments vanish);
//! - **the residual**, the leaf's second and third moments less the linear density's: zero for a
//!   linear field, otherwise the curvature of the field across the leaf. It is read as a
//!   quadrupole and an octupole about `c`; within [`RESIDUAL_WITHIN`] reaches of an arm point
//!   (where that expansion does not converge) it is left out. What it leaves out is **bounded**
//!   ([`GradedCube::residual_bound`], summed by [`super::kernel::GradedLedger`] and added to the
//!   read's estimate): the residual's whole absolute mass over the distance within, the orders
//!   from the fourth ([`super::kernel::moments_bound`]) beyond. A field of degree ≤ 1 has no
//!   residual (its bound is 0). A field with curvature is graded on the finest cells only
//!   (`cav_sim`'s `ShapeSpec`, [`crate::voxel::VoxTree::unmerged`]): a merged leaf of a curved
//!   field would span many cells, and its bound would not be small.
//!
//! Frames and units: offsets are the point less the leaf's centre, metres; masses kg; the results
//! `(V(upper) − V(lower))/G`, kg/m, as `cube_difference` gives them.

use std::sync::OnceLock;

use crate::Vec3;
use crate::polyhedral::Faceted;

use super::kernel::{
    SERIES_EPSILON, cube_difference, cube_difference_along, moments_bound, moments_bound_along,
    octupole_difference, octupole_difference_along, quadrupole_difference, quadrupole_difference_along,
};
use super::shape::Cuboid;
use super::tree::{Moments, THIRD, second_index, third_index};

/// Within this many sides of the nearer arm point the zero-mean linear part is read by the closed
/// form on a cube (TASK-S6-16), beyond by its point set ([`LINEAR_POINTS`]). Measured
/// (`the_linear_part_s_hand_over`, `docs/slices/S6/TASK-S6-07.md` §4).
pub const LINEAR_CUBE_WITHIN: f64 = 5.0;

/// Within this many reaches (the leaf's half-diagonal) of an arm point the residual's expansion is
/// not taken (it converges slowly or not at all): the residual is left out there (not bounded yet).
pub const RESIDUAL_WITHIN: f64 = 2.0;

/// A graded leaf as the read takes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradedCube {
    /// The leaf's centre, metres, the body's frame.
    pub centre: Vec3,
    /// Its side, metres.
    pub side: f64,
    /// Its mass, kg.
    pub mass: f64,
    /// The best linear density's gradient, kg/m⁴.
    pub gradient: Vec3,
    /// The residual's second moments about `centre`, kg m² (xx, yy, zz, xy, xz, yz).
    pub second: [f64; 6],
    /// The residual's third moments about `centre`, kg m³ ([`Moments::third`]'s order).
    pub third: [f64; 10],
    /// A bound on the residual's absolute mass `∫|ρ − ρ_lin| dV`, kg: `2m + (Σ|g_a|) s V / 4` (the
    /// density is never negative, so `∫|ρ| = m`, and `∫|ρ_lin| ≤ m + Σ|g_a| ∫|x_a|`). 0 for a
    /// leaf with no curvature ([`Self::of`]'s `curved` false).
    pub residual_mass: f64,
}

/// `∫ x_a x_b x_c x_d dV` over a cube of side `s` about its centre, over `V`: `s⁴/80` when all four
/// axes are one, `s⁴/144` when they are two pairs, else 0.
fn fourth(s: f64, axes: [usize; 4]) -> f64 {
    let mut counts = [0usize; 3];
    for a in axes {
        counts[a] += 1;
    }
    let s4 = s * s * s * s;
    match counts {
        [4, 0, 0] | [0, 4, 0] | [0, 0, 4] => s4 / 80.0,
        c if c.iter().all(|n| n % 2 == 0) => s4 / 144.0,
        _ => 0.0,
    }
}

/// The third moments about the centre of the zero-mean linear density `g·x` on a cube of side `s`
/// (volume `v`), kg m³: `T_abc = Σ_d g_d ∫x_d x_a x_b x_c`.
fn linear_third(g: Vec3, s: f64, v: f64) -> [f64; 10] {
    let g = g.to_array();
    let mut out = [0.0; 10];
    for (a, b, c) in THIRD {
        out[third_index(a, b, c)] = (0..3).map(|d| g[d] * v * fourth(s, [d, a, b, c])).sum();
    }
    out
}

impl GradedCube {
    /// The leaf of side `side` centred at `centre` (metres, the body's frame) whose density has the
    /// moments `m`; `curved` whether the density has curvature across it (false: it is its best
    /// linear density, and its residual is zero); `residual` a bound on the residual's absolute
    /// mass from the field's second derivatives ([`crate::density::residual_mass`]; infinity where
    /// it is not known: the leaf's mass alone then bounds it).
    #[must_use]
    pub fn of(m: &Moments, centre: Vec3, side: f64, curved: bool, residual: f64) -> Self {
        let v = side * side * side;
        let d = m.centre - centre;
        let f = d * m.mass; // the first moment about the centre
        let gradient = f * (12.0 / (v * side * side));
        // The leaf's raw moments about its centre, from its central ones.
        let dd = d.to_array();
        let mut second = [0.0; 6];
        for a in 0..3 {
            for b in a..3 {
                second[second_index(a, b)] = m.second_at(a, b) + m.mass * dd[a] * dd[b];
            }
        }
        let mut third = [0.0; 10];
        for (a, b, c) in THIRD {
            third[third_index(a, b, c)] = m.third_at(a, b, c)
                + m.second_at(a, b) * dd[c]
                + m.second_at(a, c) * dd[b]
                + m.second_at(b, c) * dd[a]
                + m.mass * dd[a] * dd[b] * dd[c];
        }
        // Less the linear density's: `ρ̄ V s²/12` on the diagonal, and its odd third moments.
        let own = m.mass * side * side / 12.0;
        for a in 0..3 {
            second[second_index(a, a)] -= own;
        }
        let lin = linear_third(gradient, side, v);
        for (t, l) in third.iter_mut().zip(lin) {
            *t -= l;
        }
        let residual_mass = if curved {
            let crude =
                2.0 * m.mass + (gradient.x.abs() + gradient.y.abs() + gradient.z.abs()) * 0.25 * side * v;
            crude.min(residual)
        } else {
            0.0
        };
        Self { centre, side, mass: m.mass, gradient, second, third, residual_mass }
    }

    /// The most that what [`Self::difference`] leaves out of the residual can change it, kg/m
    /// (same arguments; never negative): within [`RESIDUAL_WITHIN`] reaches of the nearer arm point
    /// the whole residual is left out, and its absolute mass over each point's distance from the
    /// cube bounds it (`|∫r/|p − x|| ≤ ∫|r| / d`, or, along the line, `gap ∫|r| / d²` for the
    /// least distance `d`); beyond, the orders from the fourth are
    /// ([`super::kernel::moments_bound`] of the residual's absolute mass). Infinite where an arm
    /// point is in the cube and the residual is left out. The rounding is not in it.
    #[must_use]
    pub fn residual_bound(&self, across: [f64; 2], below: f64, above: f64) -> f64 {
        if self.residual_mass == 0.0 {
            return 0.0;
        }
        let reach = 0.5 * self.side * 3f64.sqrt();
        let horizontal = across[0] * across[0] + across[1] * across[1];
        let nearer = (horizontal + below * below).min(horizontal + above * above).sqrt();
        if nearer >= RESIDUAL_WITHIN * reach {
            return moments_bound(self.residual_mass, reach, 4, across, below, above);
        }
        whole_residual_bound(self.residual_mass, self.side, across, below, above)
    }

    /// `(V(upper) − V(lower))/G`, kg/m, at two points on a vertical line `across` (offset from the
    /// centre, metres) at heights `below` and `above` over it, `gap = below − above`.
    #[must_use]
    pub fn difference(&self, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
        if gap == 0.0 {
            return 0.0;
        }
        let uniform = cube_difference(self.mass, self.side, across, below, above, gap);
        let horizontal = across[0] * across[0] + across[1] * across[1];
        let nearer = (horizontal + below * below).min(horizontal + above * above).sqrt();
        let linear = gradient_difference(self.side, self.gradient, self.mass, across, below, above, gap);
        let reach = 0.5 * self.side * 3f64.sqrt();
        let residual = if nearer < RESIDUAL_WITHIN * reach {
            0.0
        } else {
            quadrupole_difference(0.0, &self.second, across, below, above, gap)
                + octupole_difference(&self.third, across, below, above)
        };
        uniform + linear + residual
    }

    /// [`Self::residual_bound`] along an arbitrary unit line `direction` in the leaf's frame:
    /// upper arm point at `d` (metres from `self.centre`), lower arm point at
    /// `d + gap · direction` (`TASK-S6-31`, for graded foliage bones on a turning rig).
    #[must_use]
    pub fn residual_bound_along(&self, d: Vec3, direction: Vec3, gap: f64) -> f64 {
        if self.residual_mass == 0.0 {
            return 0.0;
        }
        let reach = 0.5 * self.side * 3f64.sqrt();
        let lower = d + direction * gap;
        let nearer = d.length().min(lower.length());
        if nearer >= RESIDUAL_WITHIN * reach {
            return moments_bound_along(self.residual_mass, reach, 4, d, direction, gap);
        }
        whole_residual_bound_along(self.residual_mass, self.side, d, direction, gap)
    }

    /// [`Self::difference`] along an arbitrary unit line `direction` in the leaf's frame:
    /// upper arm point at `d` (metres from `self.centre`), lower arm point at
    /// `d + gap · direction`, `gap = lower − upper` (`TASK-S6-31`).
    #[must_use]
    pub fn difference_along(&self, d: Vec3, direction: Vec3, gap: f64) -> f64 {
        if gap == 0.0 {
            return 0.0;
        }
        let uniform = cube_difference_along(self.mass, self.side, d, direction, gap);
        let lower = d + direction * gap;
        let nearer = d.length().min(lower.length());
        let linear = gradient_difference_along(self.side, self.gradient, self.mass, d, direction, gap);
        let reach = 0.5 * self.side * 3f64.sqrt();
        let residual = if nearer < RESIDUAL_WITHIN * reach {
            0.0
        } else {
            quadrupole_difference_along(0.0, &self.second, d, direction, gap)
                + octupole_difference_along(&self.third, d, direction, gap)
        };
        uniform + linear + residual
    }
}

/// The most that leaving out all of a density of absolute mass `mass` kg (never negative) inside a
/// cube of side `side` centred at the origin can change `(V(upper) − V(lower))/G`, kg/m, at two
/// points on a vertical line `across` (offset from the centre) at heights `below` and `above`
/// over it: the smaller of the two points' `mass/d` added and the line's `gap · mass/d²`, `d` the
/// distance from the cube (infinite where an arm point is in it).
#[must_use]
pub fn whole_residual_bound(mass: f64, side: f64, across: [f64; 2], below: f64, above: f64) -> f64 {
    let h = 0.5 * side;
    let outside = |x: f64| (x.abs() - h).max(0.0);
    let (ex, ey) = (outside(across[0]), outside(across[1]));
    let from = |z: f64| (ex * ex + ey * ey + outside(z) * outside(z)).sqrt();
    let (low, high) = (below.min(above), below.max(above));
    let along = (low - h).max(-h - high).max(0.0);
    let least = (ex * ex + ey * ey + along * along).sqrt();
    let ends = mass / from(below) + mass / from(above);
    let path = (above - below).abs() * mass / (least * least);
    let bound = ends.min(path);
    if bound.is_nan() { f64::INFINITY } else { bound }
}

/// [`whole_residual_bound`] along an arbitrary unit line `direction` in the cube's frame:
/// upper arm point at `d` (metres from the cube's centre), lower arm point at `d + gap · direction`.
/// Computes the exact minimum Euclidean distance from the segment `[d, d + gap · direction]` to the
/// axis-aligned cube `[−side/2, side/2]³` over the ≤ 7 slab intervals between its six face planes.
#[must_use]
pub fn whole_residual_bound_along(mass: f64, side: f64, d: Vec3, direction: Vec3, gap: f64) -> f64 {
    let h = 0.5 * side;
    let outside = |x: f64| (x.abs() - h).max(0.0);
    let box_dist = |p: Vec3| {
        let (ex, ey, ez) = (outside(p.x), outside(p.y), outside(p.z));
        (ex * ex + ey * ey + ez * ez).sqrt()
    };
    let lower = d + direction * gap;
    let (t_lo, t_hi) = (gap.min(0.0), gap.max(0.0));
    let mut cuts = [t_lo, t_hi, t_lo, t_lo, t_lo, t_lo, t_lo, t_lo];
    let mut count = 2usize;
    let d_arr = d.to_array();
    let dir_arr = direction.to_array();
    for a in 0..3 {
        let v = dir_arr[a];
        if v.abs() > 1.0e-30 {
            for edge in [-h, h] {
                let t = ((edge - d_arr[a]) / v).clamp(t_lo, t_hi);
                if t.is_finite() {
                    cuts[count] = t;
                    count += 1;
                }
            }
        }
    }
    cuts[..count].sort_by(f64::total_cmp);
    let mut least = box_dist(d).min(box_dist(lower));
    for w in cuts[..count].windows(2) {
        let (u, v) = (w[0], w[1]);
        if v <= u {
            continue;
        }
        let mid = d + direction * (0.5 * (u + v));
        let mid_arr = mid.to_array();
        let (mut quad_a, mut quad_b) = (0.0, 0.0);
        for a in 0..3 {
            if mid_arr[a] > h {
                quad_a += dir_arr[a] * dir_arr[a];
                quad_b += (d_arr[a] - h) * dir_arr[a];
            } else if mid_arr[a] < -h {
                quad_a += dir_arr[a] * dir_arr[a];
                quad_b += (d_arr[a] + h) * dir_arr[a];
            }
        }
        let t_star = if quad_a > 0.0 { (-quad_b / quad_a).clamp(u, v) } else { u };
        least = least.min(box_dist(d + direction * t_star));
    }
    let ends = mass / box_dist(d) + mass / box_dist(lower);
    let path = gap.abs() * mass / (least * least);
    let bound = ends.min(path);
    if bound.is_nan() { f64::INFINITY } else { bound }
}

/// A cut cell's best linear density in the frame of its cell's centre `cell` (metres, the body's
/// frame): `(a, b)`, kg/m³ and kg/m⁴, with `ρ(x) = a + b·x` of the same mass and first moment as
/// the graded moments `m` over the piece `piece` (filled at unit density). With `V`, `c` and `J`
/// the piece's volume, centroid and central second moments, `b = J⁻¹ m (c_m − c)` and
/// `a = m/V + b·(cell − c)`. A piece too thin to give `J⁻¹` (its determinant under 1e-30 of
/// `|J|³`) gets no gradient: its mean density. That is a departure from the piece's best linear
/// density, left out of the read like any residual: the bound ([`GradedCube::residual_bound`]'s
/// cut-cell counterpart, `TreeBody::graded_ledger`) takes the piece's whole absolute mass over
/// the distance, so it covers the dropped gradient (`docs/slices/S6/TASK-S6-07.md` §4).
#[must_use]
pub fn best_linear(piece: &super::cut::Piece, m: &Moments, cell: Vec3) -> (f64, Vec3) {
    let j = |a: usize, b: usize| piece.second[second_index(a, b)];
    let r = (m.centre - piece.centroid) * m.mass;
    let cofactor = |a: usize, b: usize| {
        let (a1, a2) = ((a + 1) % 3, (a + 2) % 3);
        let (b1, b2) = ((b + 1) % 3, (b + 2) % 3);
        j(a1, b1) * j(a2, b2) - j(a1, b2) * j(a2, b1)
    };
    let det = j(0, 0) * cofactor(0, 0) + j(0, 1) * cofactor(0, 1) + j(0, 2) * cofactor(0, 2);
    let size = (j(0, 0) + j(1, 1) + j(2, 2)).abs();
    let mean = m.mass / piece.volume;
    if det.is_nan() || det.abs() <= 1e-30 * size * size * size {
        return (mean, Vec3::ZERO);
    }
    let r = r.to_array();
    // J is symmetric, so its inverse is its cofactors over the determinant.
    let b = Vec3::new(
        (0..3).map(|k| cofactor(0, k) * r[k]).sum::<f64>() / det,
        (0..3).map(|k| cofactor(1, k) * r[k]).sum::<f64>() / det,
        (0..3).map(|k| cofactor(2, k) * r[k]).sum::<f64>() / det,
    );
    (mean + b.dot(cell - piece.centroid), b)
}

/// The unit cube about the origin as a solid, made once.
fn unit_cube() -> &'static Faceted {
    static CUBE: OnceLock<Faceted> = OnceLock::new();
    CUBE.get_or_init(|| {
        Faceted::from_cuboid(&Cuboid { centre: Vec3::ZERO, half: Vec3::new(0.5, 0.5, 0.5) })
            .expect("the unit cube is a solid")
    })
}

/// The potential over `G` (kg/m) at `p` (metres, from the cube's centre) of a cube of side `s`
/// with the zero-mean density `g·x`: `s³` times the unit cube's at `p/s` (the closed form).
fn linear_cube_potential(s: f64, g: Vec3, p: Vec3) -> f64 {
    s * s * s * unit_cube().field_linear(0.0, g, p * (1.0 / s)).potential
}

/// Points an axis of the Gauss–Legendre product rule that stands for the zero-mean linear part
/// beyond [`LINEAR_CUBE_WITHIN`] sides: 5, so that the point set has every moment of `g·x` to the
/// eighth order exactly (the rule is exact to degree 9 an axis), and what it leaves out starts at
/// the ninth (both the density's and the set's even moments vanish by symmetry).
pub const LINEAR_POINTS: usize = 5;

/// The unit cube's product rule of `n`³ points: offsets from the centre (side 1) and weights
/// (summing to 1).
fn product_rule(n: usize) -> Vec<(Vec3, f64)> {
    let r = crate::forward::gauss_legendre(n);
    let mut out = Vec::with_capacity(r.len().pow(3));
    for (x, wx) in &r {
        for (y, wy) in &r {
            for (z, wz) in &r {
                out.push((Vec3::new(0.5 * x, 0.5 * y, 0.5 * z), 0.125 * wx * wy * wz));
            }
        }
    }
    out
}

/// [`product_rule`] of [`LINEAR_POINTS`], made once: its moments of `g·x` are exact to the eighth
/// order, so it leaves out from the ninth.
fn unit_rule() -> &'static [(Vec3, f64)] {
    static RULE: OnceLock<Vec<(Vec3, f64)>> = OnceLock::new();
    RULE.get_or_init(|| product_rule(LINEAR_POINTS))
}

/// [`product_rule`] of 4, made once: exact to the sixth order, leaving out from the seventh.
fn small_rule() -> &'static [(Vec3, f64)] {
    static RULE: OnceLock<Vec<(Vec3, f64)>> = OnceLock::new();
    RULE.get_or_init(|| product_rule(4))
}

/// `(V(upper) − V(lower))/G` of a point of `mass` at the origin, at the two points (`across`,
/// `below`, `above` from it), the monopole's difference formed without cancellation.
fn point_difference(mass: f64, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
    let horizontal = across[0] * across[0] + across[1] * across[1];
    let (b, a) = ((horizontal + below * below).sqrt(), (horizontal + above * above).sqrt());
    -mass * gap * (below + above) / (a * b * (a + b))
}

/// The difference of the zero-mean linear density `g·x` on a cube of side `side` and mass `mass`
/// (arguments as [`GradedCube::difference`]): within [`LINEAR_CUBE_WITHIN`] sides of the nearer
/// point by the closed form; beyond, by the cheapest of its dipole and octupole, the 4³ point set
/// and the [`LINEAR_POINTS`]³ one whose left-out orders (from the fifth, seventh, ninth; twice the
/// bound for a point set, which leaves out as much again) are within `ε` of the monopole `M/R`,
/// the rounding the cube kernel allows itself; the largest set where none is.
fn gradient_difference(
    side: f64,
    g: Vec3,
    mass: f64,
    across: [f64; 2],
    below: f64,
    above: f64,
    gap: f64,
) -> f64 {
    if g == Vec3::ZERO {
        return 0.0;
    }
    let horizontal = across[0] * across[0] + across[1] * across[1];
    let (b2, a2) = (horizontal + below * below, horizontal + above * above);
    let nearer = b2.min(a2).sqrt();
    if nearer < LINEAR_CUBE_WITHIN * side {
        let upper = linear_cube_potential(side, g, Vec3::new(across[0], across[1], above));
        let lower = linear_cube_potential(side, g, Vec3::new(across[0], across[1], below));
        return upper - lower;
    }
    let volume = side * side * side;
    // Far: the dipole and the octupole alone, where what they leave out (the fifth order on,
    // bounded) is within the rounding the cube kernel allows itself, ε of the monopole M/R.
    let absolute = (g.x.abs() + g.y.abs() + g.z.abs()) * 0.25 * side * volume;
    let reach = 0.5 * side * 3f64.sqrt();
    let allowed = SERIES_EPSILON * mass.abs() / nearer;
    if moments_bound(absolute, reach, 5, across, below, above) <= allowed {
        let p = g * (volume * side * side / 12.0);
        let dipole = |d: Vec3, r2: f64| -p.dot(d) / (r2 * r2.sqrt());
        let third = linear_third(g, side, volume);
        return dipole(Vec3::new(across[0], across[1], above), a2)
            - dipole(Vec3::new(across[0], across[1], below), b2)
            + octupole_difference(&third, across, below, above);
    }
    let points = if 2.0 * moments_bound(absolute, reach, 7, across, below, above) <= allowed {
        small_rule()
    } else {
        unit_rule()
    };
    points
        .iter()
        .map(|(u, w)| {
            let at = *u * side;
            let mass = g.dot(at) * w * volume;
            point_difference(mass, [across[0] - at.x, across[1] - at.y], below - at.z, above - at.z, gap)
        })
        .sum()
}

/// `(V(upper) − V(lower))/G` of a point of `mass` at the origin, with upper arm point at `d` and
/// lower arm point at `d + gap · direction`, differenced without cancellation.
fn point_difference_along(mass: f64, d: Vec3, direction: Vec3, gap: f64) -> f64 {
    let lower = d + direction * gap;
    let (a, b) = (d.length(), lower.length());
    -mass * gap * direction.dot(d + lower) / (a * b * (a + b))
}

/// [`gradient_difference`] along an arbitrary unit line `direction` in the cube's frame.
fn gradient_difference_along(side: f64, g: Vec3, mass: f64, d: Vec3, direction: Vec3, gap: f64) -> f64 {
    if g == Vec3::ZERO {
        return 0.0;
    }
    let lower = d + direction * gap;
    let (a2, b2) = (d.dot(d), lower.dot(lower));
    let nearer = a2.min(b2).sqrt();
    if nearer < LINEAR_CUBE_WITHIN * side {
        let upper_pot = linear_cube_potential(side, g, d);
        let lower_pot = linear_cube_potential(side, g, lower);
        return upper_pot - lower_pot;
    }
    let volume = side * side * side;
    let absolute = (g.x.abs() + g.y.abs() + g.z.abs()) * 0.25 * side * volume;
    let reach = 0.5 * side * 3f64.sqrt();
    let allowed = SERIES_EPSILON * mass.abs() / nearer;
    if moments_bound_along(absolute, reach, 5, d, direction, gap) <= allowed {
        let p = g * (volume * side * side / 12.0);
        let dipole = |pt: Vec3, r2: f64| -p.dot(pt) / (r2 * r2.sqrt());
        let third = linear_third(g, side, volume);
        return dipole(d, a2) - dipole(lower, b2) + octupole_difference_along(&third, d, direction, gap);
    }
    let points = if 2.0 * moments_bound_along(absolute, reach, 7, d, direction, gap) <= allowed {
        small_rule()
    } else {
        unit_rule()
    };
    points
        .iter()
        .map(|(u, w)| {
            let at = *u * side;
            let pt_mass = g.dot(at) * w * volume;
            point_difference_along(pt_mass, d - at, direction, gap)
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::density::{DensityField, box_moments};
    use crate::voxel::Aabb;

    /// The potential over G of a cube of side `s` centred at the origin with density
    /// `rho0 + g·x` by the closed form (the whole of it, not split): the reference near.
    fn closed(s: f64, rho0: f64, g: Vec3, p: Vec3) -> f64 {
        let cube =
            Faceted::from_cuboid(&Cuboid { centre: Vec3::ZERO, half: Vec3::new(0.5 * s, 0.5 * s, 0.5 * s) })
                .unwrap();
        cube.field_linear(rho0, g, p).potential
    }

    /// The zero-mean part `g·x` of a unit cube by a 20-point product rule (8,000 points): the
    /// reference beyond two sides.
    fn reference(g: Vec3, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
        let r = crate::forward::gauss_legendre(20);
        let mut sum = 0.0;
        for (x, wx) in &r {
            for (y, wy) in &r {
                for (z, wz) in &r {
                    let at = Vec3::new(0.5 * x, 0.5 * y, 0.5 * z);
                    let m = g.dot(at) * 0.125 * wx * wy * wz;
                    sum += point_difference(
                        m,
                        [across[0] - at.x, across[1] - at.y],
                        below - at.z,
                        above - at.z,
                        gap,
                    );
                }
            }
        }
        sum
    }

    /// The point set's gate beyond the hand-over, over the monopole difference: the uniform
    /// kernel's own allowance for its closed form ([`DIFFERENCE_EPSILON`], 1e-12), the same as the
    /// closed form's within. It was 1e-14 against 7.8e-15 measured in one direction (a margin of
    /// 1.3×); over six directions and two gaps the 5³ set at 5 sides is 7.0e-13 (and the closed form
    /// at 4.9 sides 6.2e-13): the two curves cross at about 7e-13, so no hand-over does better
    /// than that, and 1e-12 is the allowance both are held to (1.4× margin, not 1.3× of a number
    /// measured once). `docs/slices/S6/TASK-S6-07.md` §4.
    const POINTS_LIMIT: f64 = super::super::kernel::DIFFERENCE_EPSILON;

    #[test]
    fn the_linear_part_s_hand_over() {
        // The closed form and the point set for the zero-mean part against a 20-point rule, at 2
        // to 40 sides, over the leaf's monopole difference `M gap/R²` (ρ̄ = 2000 kg/m³, a 10 %
        // gradient across the leaf). The criterion first written (points ≤ 1e-15 beyond the
        // hand-over, the closed form ≤ 1e-13 within) is met by no hand-over: at 4 sides the closed
        // form is 1.9e-13 and the points 9e-14; at 5, 7.6e-13 and 7.8e-15 in the one direction
        // first measured (TASK-S6-07.md §4). Held instead to the uniform kernel's own allowance for
        // its closed form (DIFFERENCE_EPSILON, 1e-12) within and beyond ([`POINTS_LIMIT`]), over
        // six directions and two gaps, with the hand-over at 5 sides. Control: the dipole alone
        // misses by ≥ 1e-6 at 4 sides.
        let g = Vec3::new(120.0, -60.0, 150.0);
        // Over six directions (the axes' neighbourhoods, a diagonal, below the leaf) and a gap of
        // 2 cm and of 0.4 sides, the worst of each distance: the first version of this test took
        // one direction, and gated 1e-14 against a 7.8e-15 it measured there (1.3×, no margin).
        let directions = [
            Vec3::new(0.48, -0.36, 0.8),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.05),
            Vec3::new(0.577, 0.577, 0.577),
            Vec3::new(-0.3, 0.7, -0.64),
            Vec3::new(0.8, 0.1, -0.59),
        ];
        let mut rows = Vec::new();
        for ratio in [2.0, 3.0, 4.0, 4.9, 5.0, 5.5, 6.0, 10.0, 20.0, 40.0] {
            let (mut worst_closed, mut worst_points, mut worst_dipole) = (0f64, 0f64, 0f64);
            for dir in directions {
                for gap in [0.02, 0.4] {
                    let p = dir.normalised() * ratio;
                    let (across, below, above) = ([p.x, p.y], p.z, p.z - gap);
                    let scale = 2000.0 * gap / (ratio * ratio);
                    let want = reference(g, across, below, above, gap);
                    let closed = linear_cube_potential(1.0, g, Vec3::new(across[0], across[1], above))
                        - linear_cube_potential(1.0, g, Vec3::new(across[0], across[1], below));
                    let points: f64 = unit_rule()
                        .iter()
                        .map(|(u, w)| {
                            point_difference(
                                g.dot(*u) * w,
                                [across[0] - u.x, across[1] - u.y],
                                below - u.z,
                                above - u.z,
                                gap,
                            )
                        })
                        .sum();
                    let dipole = {
                        let pd = g * (1.0 / 12.0);
                        let f = |d: Vec3| -pd.dot(d) / d.dot(d).powf(1.5);
                        f(Vec3::new(across[0], across[1], above)) - f(Vec3::new(across[0], across[1], below))
                    };
                    worst_closed = worst_closed.max((closed - want).abs() / scale);
                    worst_points = worst_points.max((points - want).abs() / scale);
                    worst_dipole = worst_dipole.max((dipole - want).abs() / scale);
                }
            }
            rows.push((ratio, worst_closed, worst_points, worst_dipole));
        }
        for (ratio, closed, points, dipole) in &rows {
            eprintln!("{ratio:>5} sides: closed {closed:.1e}, points {points:.1e}, dipole {dipole:.1e}");
        }
        for (ratio, closed, points, _) in &rows {
            if *ratio >= LINEAR_CUBE_WITHIN {
                assert!(*points <= POINTS_LIMIT, "{ratio}: points {points:e}");
            } else {
                assert!(*closed <= super::super::kernel::DIFFERENCE_EPSILON, "{ratio}: closed {closed:e}");
            }
        }
        assert!(rows[2].3 >= 1e-6, "{rows:?}");
    }

    #[test]
    fn a_sliver_s_gradient_is_dropped_and_a_thick_piece_s_is_not() {
        // A flat piece (no thickness: its second moment about z is 0) cannot give a best linear
        // density: its mean, no gradient (recorded, bounded: see `best_linear`). Control: the same
        // piece with thickness, and its mass centred off its centroid, has a gradient along z.
        use crate::voxel::cut::Piece;
        let flat = Piece {
            volume: 0.01,
            centroid: Vec3::ZERO,
            second: [1e-4, 1e-4, 0.0, 0.0, 0.0, 0.0],
            third: [0.0; 10],
        };
        let thick = Piece { second: [1e-4, 1e-4, 1e-6, 0.0, 0.0, 0.0], ..flat };
        let m =
            Moments { mass: 20.0, centre: Vec3::new(0.0, 0.0, 0.002), second: [0.0; 6], third: [0.0; 10] };
        let (a, b) = best_linear(&flat, &m, Vec3::ZERO);
        assert_eq!((a, b), (2000.0, Vec3::ZERO));
        let (_, b) = best_linear(&thick, &m, Vec3::ZERO);
        assert!(b.z > 1e3 && b.x == 0.0, "{b:?}");
    }

    #[test]
    fn a_linear_leaf_reads_as_its_closed_form_at_every_distance() {
        // A linear leaf has no residual: its read is the cube kernel plus the zero-mean part,
        // exact at every distance. Against the whole closed form within 20 sizes (TASK-S6-16's
        // range), relative to the difference: ≤ 1e-11. Control: the gradient read as zero misses
        // by the dipole's share, ≥ 1e-4.
        let (s, rho0) = (0.4, 2000.0);
        let g = Vec3::new(300.0, -150.0, 500.0);
        let field = DensityField::Polynomial(vec![([1, 0, 0], g.x), ([0, 1, 0], g.y), ([0, 0, 1], g.z)]);
        let half = Vec3::new(0.5 * s, 0.5 * s, 0.5 * s);
        let (m, _) = box_moments(rho0, &field, &Aabb::new(-half, half)).unwrap();
        let leaf = GradedCube::of(&m, Vec3::ZERO, s, false, f64::INFINITY);
        assert!((leaf.gradient - g).length() <= 1e-12 * g.length(), "{:?}", leaf.gradient);
        assert!(leaf.second.iter().chain(&leaf.third).all(|r| r.abs() <= 1e-13 * m.mass * s * s), "{leaf:?}");
        let mut worst = 0f64;
        let mut control = f64::INFINITY;
        for (k, dist) in [0.3, 0.6, 1.0, 2.0].into_iter().enumerate() {
            let across = [dist * 0.6, -dist * 0.3 + 0.01 * k as f64];
            let (below, above) = (dist * 0.7, dist * 0.7 - 0.05);
            let want = closed(s, rho0, g, Vec3::new(across[0], across[1], above))
                - closed(s, rho0, g, Vec3::new(across[0], across[1], below));
            let got = leaf.difference(across, below, above, below - above);
            worst = worst.max((got - want).abs() / want.abs());
            let flat = cube_difference(m.mass, s, across, below, above, below - above);
            control = control.min((flat - want).abs() / want.abs());
        }
        assert!(worst <= 1e-11, "{worst:e}");
        assert!(control >= 1e-4, "{control:e}");
    }

    #[test]
    fn residual_bound_along_holds_near_and_far_and_near_omission_control_fails() {
        // I2(a): `GradedCube::residual_bound_along` and `whole_residual_bound_along` against a
        // dense independent `4³` sub-box × `7³` Gauss–Legendre quadrature (`21 952` nodes, exact to
        // degree 13 on `s/4` sub-boxes; independent of the kernel's `4³`/`5³` rules) on a curved
        // quadratic leaf `ρ(x) = 2000 + 180 x − 90 y + 240 z + 3500 z²`. Checks both regimes:
        // - near (`nearer < RESIDUAL_WITHIN * reach`), including face, edge and multi-slab crossings;
        // - far (`nearer ≥ RESIDUAL_WITHIN * reach`), where orders ≥ 4 are bounded by `moments_bound_along`.
        // Asserts `bound ≥ err > 0` and `bound ≤ 1000 × err` on every segment, `INFINITY` inside the
        // cube, and that two plausible wrong `whole_residual_bound_along` formulas fail:
        // (1) measuring distance to the cube's centre (`|p|`) instead of its `[−h, h]³` boundary
        //     underestimates the residual difference of an admissible corner-concentrated residual
        //     mass (`wrong_centre < true_corner_diff ≤ whole_residual_bound_along`) and stays finite
        //     at an interior arm point; and
        // (2) evaluating `least` at the segment endpoints only (`box_dist(d).min(box_dist(lower))`),
        //     omitting the 7-slab interior minimum, underestimates `whole_residual_bound_along` on a
        //     corner-grazing oblique segment.
        use crate::density::{DensityField, box_moments, residual_mass};
        use crate::voxel::Aabb;

        let (s, rho0) = (0.4, 2000.0);
        let h = 0.5 * s;
        let reach = h * 3.0_f64.sqrt();
        let field = DensityField::Polynomial(vec![
            ([1, 0, 0], 180.0),
            ([0, 1, 0], -90.0),
            ([0, 0, 1], 240.0),
            ([0, 0, 2], 3500.0),
        ]);
        let half = Vec3::new(h, h, h);
        let block = Aabb::new(-half, half);
        let (m, _) = box_moments(rho0, &field, &block).unwrap();
        let res_m = residual_mass(&field, &block, None);
        let leaf = GradedCube::of(&m, Vec3::ZERO, s, true, res_m);
        assert!(leaf.residual_mass > 0.0 && leaf.residual_mass <= res_m);

        // Dense independent `4³ × 7³` quadrature of `ρ(x)` along `(d, dir, gap)`.
        let gl7 = crate::forward::gauss_legendre(7);
        let dense_exact = |d: Vec3, dir: Vec3, gap: f64| -> f64 {
            let bot = d + dir * gap;
            let sub = 4usize;
            let ds = s / (sub as f64);
            let jac = 0.125 * ds * ds * ds;
            let mut sum = 0.0;
            for ix in 0..sub {
                let cx = -h + (ix as f64 + 0.5) * ds;
                for iy in 0..sub {
                    let cy = -h + (iy as f64 + 0.5) * ds;
                    for iz in 0..sub {
                        let cz = -h + (iz as f64 + 0.5) * ds;
                        for &(gx, wx) in &gl7 {
                            let x = cx + 0.5 * ds * gx;
                            for &(gy, wy) in &gl7 {
                                let y = cy + 0.5 * ds * gy;
                                for &(gz, wz) in &gl7 {
                                    let z = cz + 0.5 * ds * gz;
                                    let rho = rho0 + 180.0 * x - 90.0 * y + 240.0 * z + 3500.0 * z * z;
                                    let dm = rho * (jac * wx * wy * wz);
                                    let p = Vec3::new(x, y, z);
                                    let (du, dl) = (d - p, bot - p);
                                    let (a, b) = (du.length(), dl.length());
                                    sum += -dm * gap * dir.dot(du + dl) / (a * b * (a + b));
                                }
                            }
                        }
                    }
                }
            }
            sum
        };

        let cases = [
            ("near_face", Vec3::new(0.04, -0.03, 0.30), Vec3::new(0.48, -0.64, 0.60), 0.18, true),
            ("near_slab_cross", Vec3::new(-0.21, 0.02, 0.29), Vec3::new(0.80, 0.0, 0.60), 0.54, true),
            ("near_edge", Vec3::new(0.23, 0.03, 0.25), Vec3::new(0.36, -0.48, 0.80), 0.18, true),
            ("far_2.2x", Vec3::new(0.08, -0.06, 2.2 * reach), Vec3::new(0.48, -0.64, 0.60), 0.30, false),
            ("far_3.5x", Vec3::new(0.10, 0.08, 3.5 * reach), Vec3::new(-0.36, 0.48, 0.80), 0.40, false),
        ];

        for (label, d, dir, gap, expect_near) in cases {
            let bot = d + dir * gap;
            let nearer = d.length().min(bot.length());
            assert_eq!(nearer < RESIDUAL_WITHIN * reach, expect_near, "{label}");
            let got = leaf.difference_along(d, dir, gap);
            let want = dense_exact(d, dir, gap);
            let err = (got - want).abs();
            let bnd = leaf.residual_bound_along(d, dir, gap);
            assert!(err > 0.0, "{label}: expected non-zero curvature error");
            assert!(bnd >= err, "{label}: bound {bnd:e} < error {err:e}");
            assert!(bnd <= 1_000.0 * err, "{label}: bound/err = {:.1} > 1000", bnd / err);
        }

        // Plausible wrong bound control 1: replacing `box_dist(p)` with cube-centre distance `|p|`
        // fails (`wrong_centre < true_corner_diff <= bnd_corner`) for an admissible residual mass `m0`
        // concentrated near corner `(h, h, h)` inside `[−h, h]³`, and fails to return `INFINITY` inside.
        let m0 = 1.0;
        let p_corner = Vec3::new(h - 1.0e-4, h - 1.0e-4, h - 1.0e-4);
        let d_corner = Vec3::new(h + 0.004, h + 0.004, h + 0.004);
        let dir_corner = Vec3::new(1.0, 1.0, 1.0).normalised();
        let gap_corner = 0.25;
        let lo_corner = d_corner + dir_corner * gap_corner;
        let true_corner_diff =
            (m0 / (d_corner - p_corner).length() - m0 / (lo_corner - p_corner).length()).abs();
        let bnd_corner = whole_residual_bound_along(m0, s, d_corner, dir_corner, gap_corner);
        let centre_ends = m0 / d_corner.length() + m0 / lo_corner.length();
        let foot_c = (-d_corner.dot(dir_corner)).clamp(0.0, gap_corner);
        let least_c = (d_corner + dir_corner * foot_c).length();
        let wrong_centre = centre_ends.min(gap_corner * m0 / (least_c * least_c));
        assert!(
            bnd_corner >= true_corner_diff && wrong_centre < true_corner_diff,
            "cube-centre control must underestimate corner residual ({wrong_centre:e} < {true_corner_diff:e} <= {bnd_corner:e})"
        );

        // Plausible wrong bound control 2: endpoint-only `least = box_dist(d).min(box_dist(lower))`
        // (omitting the 7-slab interior minimum) underestimates `whole_residual_bound_along` on a
        // short oblique segment grazing past corner `(h, h, 0)`.
        let d_graze = Vec3::new(0.19, 0.30, 0.0);
        let lo_graze = Vec3::new(0.30, 0.19, 0.0);
        let delta_g = lo_graze - d_graze;
        let gap_g = delta_g.length();
        let dir_g = delta_g * (1.0 / gap_g);
        let bnd_graze = whole_residual_bound_along(m0, s, d_graze, dir_g, gap_g);
        let box_dist = |p: Vec3| {
            let ex = (p.x.abs() - h).max(0.0);
            let ey = (p.y.abs() - h).max(0.0);
            let ez = (p.z.abs() - h).max(0.0);
            (ex * ex + ey * ey + ez * ez).sqrt()
        };
        let ends_g = m0 / box_dist(d_graze) + m0 / box_dist(lo_graze);
        let least_ends_only = box_dist(d_graze).min(box_dist(lo_graze));
        let wrong_endpoint_only = ends_g.min(gap_g * m0 / (least_ends_only * least_ends_only));
        assert!(
            wrong_endpoint_only < bnd_graze,
            "endpoint-only `least` control ({wrong_endpoint_only:e}) must underestimate true slab-minimum bound ({bnd_graze:e})"
        );

        // An arm endpoint inside the cube must return `INFINITY` (whereas cube-centre distance is finite).
        let d_inside = Vec3::new(0.05, -0.02, 0.01);
        assert!(whole_residual_bound_along(leaf.residual_mass, s, d_inside, Vec3::Z, 0.30).is_infinite());
        assert!((leaf.residual_mass / d_inside.length()).is_finite());
    }
}
