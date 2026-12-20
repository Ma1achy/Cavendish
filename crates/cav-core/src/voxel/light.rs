//! The light of emitting voxels at a point: the leaf evaluator and the cut's gate
//! (`docs/research/emissive-light.md` §3.1, §4.2, TASK-S21-09), the maths under the reference the
//! GPU is held to.
//!
//! **What is computed.** The irradiance `E = ∫ L cosθ dω` (radiance · steradians, in the unit the
//! materials' `glow.radiance` is in: a white diffuse surface under a hemisphere of radiance 1 has
//! `E = π`) at a point `p` on a surface of unit outward normal `n`, from the Lambertian faces of
//! emitting cubes. A face of side `a` and radiance `L` has the flux `Φ = π L a²`; its intensity is
//! `L a² cosθ_e`. Every function here is **per unit radiance**; the caller multiplies by the
//! radiance of the colour channel.
//!
//! **The leaf evaluator** ([`face_irradiance`], the rule of §3.1): a face of a cube whose centre
//! is `r` from the point is
//! - **exact** below `4a` ([`LeafMode::Exact`]): the form factor of the rectangle by Lambert's
//!   formula, `E = (L/2) Σ θ_i (n · ĝ_i)` over the edges of the polygon (cut at the receiver's
//!   horizon first, so a cube that straddles it is right), `θ_i` the angle the edge subtends and
//!   `ĝ_i` the unit normal of its plane through the point;
//! - **always exact when the receiver's horizon cuts the face**, whatever the distance (a point is
//!   above the horizon or below it; the half of the face that is above is all the light at
//!   grazing incidence, 2 to 3 % of the normal-incidence irradiance at 8a to 12a if a point stands
//!   in for it, measured in `tests.rs`);
//! - **2 × 2 points** from `4a` to `8a` ([`LeafMode::Grid2`]), each a quarter of the face;
//! - **one point** at the face's centre beyond `8a` ([`LeafMode::Point`]).
//!
//! **A node** is evaluated as sources, one for each of its seven lobes, each at the flux-weighted
//! centroid of that lobe's own faces ([`node_irradiance`]; the lobes of a node can sit far apart):
//! six Lambertian faces' worth of flux in the six normal directions
//! and an isotropic one. A [`Lobe::Isotropic`] source is a point of intensity `Φ / 4π`: a cell
//! that glows from within does not favour the corners of the lattice (at the same flux six
//! Lambert lobes are a third too dim on an axis and 15 % too bright on a body diagonal).
//!
//! **The gate** ([`gate_passes`]): a node is used instead of its leaves for the receiver at
//! distance `d` from its centroid, with the reach `e` and the second moment `A₂` of the flux of each
//! lobe about that lobe's own centroid (summed over the lobes), when `d > e` and `3 A₂ / (d − e)⁴ ≤ ε Φ / d²`; derivation in the note §4.2. It
//! bounds the node's error against its own **faces as points** (the dipole of each lobe about
//! its own centroid vanishes, so lobes in different places are no weaker a case; every lobe's
//! centroid is within the reach, so every lobe is at least `d − e` away); the leaf evaluator's own error is the separate and smaller one above. A node is also
//! used only beyond [`FAR_OVER_SIDE`] cells from its nearest part, where the leaf rule is one
//! point per face, so that the gate's bound is a bound on the same model the leaf uses.
//!
//! **Determinism.** Only `+ − × ÷` and `sqrt` of `f64` are used (each correctly rounded on every
//! target, in an order Rust does not change; no `mul_add`, no `sin`, `cos`, `exp`, `pow` or
//! `atan`): the angle of an edge is [`atan2_nonneg`], made here from them. So the result is the
//! same bits natively and in the page (T14).
//!
//! Frames and units: metres in the world's frame, x east, y north, z up; irradiance per unit
//! radiance; fluxes as the caller's `W = Φ/π` in m² (a face of side `a` has `W = L a²`).

use std::f64::consts::FRAC_PI_2;

use super::emitter::Lobe;

/// A cube is a point-source stand-in (one point per face) beyond this many sides from the point
/// (`§3.1`: worst 0.64 % of the normal-incidence irradiance at 8a, 1.0 % of the exact value).
pub const POINT_BEYOND: f64 = 8.0;
/// A cube is evaluated exactly below this many sides from the point.
pub const EXACT_BELOW: f64 = 4.0;
/// A node is used only when its whole reach is more than this many cells from the point, so
/// that every leaf under it is in the one-point regime ([`POINT_BEYOND`]).
pub const FAR_OVER_SIDE: f64 = POINT_BEYOND;
/// Display cut-off irradiance (`2⁻¹⁰ · π`, `docs/research/emissive-light.md` §5): below this a
/// face's light cannot be seen above the display step.
pub const E_MIN: f64 = std::f64::consts::PI / 1024.0;

/// Cut-off radius `r_cut = sqrt(L A / E_MIN)` (metres) for a source whose intensity along its
/// normal is `flux_over_pi = L A = Φ / π` (m² · radiance). Returns `0.0` for non-positive or
/// non-finite input.
#[must_use]
pub fn cut_off_radius(flux_over_pi: f64) -> f64 {
    if !flux_over_pi.is_finite() || flux_over_pi <= 0.0 { 0.0 } else { (flux_over_pi / E_MIN).sqrt() }
}

/// `atan(x)` for finite `x` from `+ − × ÷ sqrt` only (so the same bits on every target): the
/// argument is halved three times by `atan x = 2 atan(x / (1 + sqrt(1 + x²)))`, bringing it
/// within `tan(π/32) = 0.0985` where its Taylor series to `t^17` is exact to `10⁻¹⁹` of the value.
/// Within a few ulps of the true value.
#[must_use]
pub fn atan_portable(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    let (mut t, flip) = if a > 1.0 { (1.0 / a, true) } else { (a, false) };
    for _ in 0..3 {
        t /= 1.0 + (1.0 + t * t).sqrt();
    }
    let r = 8.0 * series(t);
    let r = if flip { FRAC_PI_2 - r } else { r };
    if x.is_sign_negative() { -r } else { r }
}

/// `t (1 − t²/3 + t⁴/5 − … + t¹⁶/17)`, Horner in `z = −t²`.
fn series(t: f64) -> f64 {
    let z = -(t * t);
    let mut s = 1.0 / 17.0;
    for k in (0..8).rev() {
        s = 1.0 / f64::from(2 * k + 1) + z * s;
    }
    t * s
}

/// `atan2(y, x)` for `y ≥ 0`, in `[0, π]`: the angle between a vector's `x` and its length in the
/// `y` direction. From [`atan_portable`] only.
#[must_use]
pub fn atan2_nonneg(y: f64, x: f64) -> f64 {
    if x > 0.0 {
        atan_portable(y / x)
    } else if x < 0.0 {
        std::f64::consts::PI - atan_portable(y / -x)
    } else if y > 0.0 {
        FRAC_PI_2
    } else {
        0.0
    }
}

/// How a face is evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafMode {
    /// Lambert's formula for the rectangle (below [`EXACT_BELOW`] sides).
    Exact,
    /// Four points, one in each quarter of the face (from [`EXACT_BELOW`] to [`POINT_BEYOND`]).
    Grid2,
    /// One point at the face's centre (beyond [`POINT_BEYOND`]).
    Point,
}

impl LeafMode {
    /// The mode for a cube whose centre is `distance` from the point, `side` across: exact below
    /// four sides, 2 × 2 from four to eight (inclusive), one point beyond.
    #[must_use]
    pub fn for_distance(distance: f64, side: f64) -> Self {
        let r = distance / side;
        if r < EXACT_BELOW {
            Self::Exact
        } else if r <= POINT_BEYOND {
            Self::Grid2
        } else {
            Self::Point
        }
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// A cube emitter: its centre (metres) and its side (metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cube {
    /// The centre, metres.
    pub centre: [f64; 3],
    /// The side, metres.
    pub side: f64,
}

impl Cube {
    /// The centre of face `lobe`, metres.
    ///
    /// # Panics
    /// When `lobe` is [`Lobe::Isotropic`].
    #[must_use]
    pub fn face_centre(&self, lobe: Lobe) -> [f64; 3] {
        assert!(lobe != Lobe::Isotropic, "the isotropic lobe has no face");
        let n = lobe.normal();
        let h = 0.5 * self.side;
        [0, 1, 2].map(|a| self.centre[a] + h * n[a] as f64)
    }

    /// The corners of face `lobe`, counter-clockwise seen from outside (about its outward normal).
    ///
    /// # Panics
    /// When `lobe` is [`Lobe::Isotropic`].
    #[must_use]
    pub fn face_corners(&self, lobe: Lobe) -> [[f64; 3]; 4] {
        let (axis, positive) = Self::axis_of(lobe);
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        let h = 0.5 * self.side;
        let at = self.face_centre(lobe);
        let corner = |sb: f64, sc: f64| {
            let mut v = at;
            v[b] += sb * h;
            v[c] += sc * h;
            v
        };
        // b × c = +axis: counter-clockwise about +axis; reversed for the face that points the
        // other way.
        let ccw = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
        if positive { ccw } else { [ccw[0], ccw[3], ccw[2], ccw[1]] }
    }

    fn axis_of(lobe: Lobe) -> (usize, bool) {
        assert!(lobe != Lobe::Isotropic, "the isotropic lobe has no face");
        (lobe.index() / 2, lobe.index().is_multiple_of(2))
    }
}

/// The irradiance at `p`, normal `n`, per unit radiance, of **one point** of a Lambertian emitter:
/// at `x`, outward normal `nf`, carrying `weight = L · area`: `weight cosθ_e cosθ_r / ρ²`, zero
/// when the point is behind the emitter's face or the receiver's surface.
#[must_use]
pub fn lambert_point(p: [f64; 3], n: [f64; 3], x: [f64; 3], nf: [f64; 3], weight: f64) -> f64 {
    let u = sub(p, x);
    let r2 = dot(u, u);
    let a = dot(nf, u);
    let b = -dot(n, u);
    if r2 == 0.0 || a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    weight * a * b / (r2 * r2)
}

/// The irradiance at `p`, normal `n`, of an **isotropic** point at `x` whose flux over `π` is
/// `weight` (so its intensity is `weight / 4`): `weight cosθ_r / (4 ρ²)`.
#[must_use]
pub fn isotropic_point(p: [f64; 3], n: [f64; 3], x: [f64; 3], weight: f64) -> f64 {
    let u = sub(p, x);
    let r2 = dot(u, u);
    let b = -dot(n, u);
    if r2 == 0.0 || b <= 0.0 {
        return 0.0;
    }
    0.25 * weight * b / (r2 * r2.sqrt())
}

/// The irradiance at `p` (normal `n`), per unit radiance, of the face `lobe` of `cube`, by `mode`.
/// Zero when `p` is not in front of the face's plane.
///
/// # Panics
/// When `lobe` is [`Lobe::Isotropic`].
#[must_use]
pub fn face_irradiance(p: [f64; 3], n: [f64; 3], cube: &Cube, lobe: Lobe, mode: LeafMode) -> f64 {
    let nf = lobe.normal().map(|v| v as f64);
    let centre = cube.face_centre(lobe);
    if dot(nf, sub(p, centre)) <= 0.0 {
        return 0.0;
    }
    // A face the receiver's horizon cuts is exact at any distance: a point is above the horizon or
    // below it, and the half of the face that is above is the whole of the light at grazing
    // incidence (worth 2 to 3 % of the normal-incidence irradiance at 8a to 12a, measured).
    let mode = if mode != LeafMode::Exact && straddles(p, n, &cube.face_corners(lobe)) {
        LeafMode::Exact
    } else {
        mode
    };
    match mode {
        LeafMode::Exact => exact_rectangle(p, n, &cube.face_corners(lobe)),
        LeafMode::Point => lambert_point(p, n, centre, nf, cube.side * cube.side),
        LeafMode::Grid2 => grid_points(p, n, cube, lobe, 2),
    }
}

/// Whether the receiver's horizon plane (through `p`, normal `n`) passes through the interior of
/// the polygon `corners`: some corner strictly above it and some strictly below.
#[must_use]
pub fn straddles(p: [f64; 3], n: [f64; 3], corners: &[[f64; 3]]) -> bool {
    let mut above = false;
    let mut below = false;
    for &c in corners {
        let h = dot(n, sub(c, p));
        above |= h > 0.0;
        below |= h < 0.0;
    }
    above && below
}

/// `g × g` points, one at the centre of each of the face's equal squares (the quadrature the
/// controls and the references use at any `g`; the evaluator uses 2).
///
/// # Panics
/// When `lobe` is [`Lobe::Isotropic`].
#[must_use]
pub fn grid_points(p: [f64; 3], n: [f64; 3], cube: &Cube, lobe: Lobe, g: u32) -> f64 {
    let (axis, _) = Cube::axis_of(lobe);
    let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
    let nf = lobe.normal().map(|v| v as f64);
    let at = cube.face_centre(lobe);
    let step = cube.side / f64::from(g);
    let weight = step * step;
    let mut sum = 0.0;
    for i in 0..g {
        for j in 0..g {
            let mut x = at;
            x[b] += (f64::from(i) + 0.5) * step - 0.5 * cube.side;
            x[c] += (f64::from(j) + 0.5) * step - 0.5 * cube.side;
            sum += lambert_point(p, n, x, nf, weight);
        }
    }
    sum
}

/// Lambert's formula for a convex planar polygon `corners` (counter-clockwise seen from the
/// receiver's side): the irradiance per unit radiance at `p`, normal `n`, of the part of it above
/// the receiver's horizon plane.
fn exact_rectangle(p: [f64; 3], n: [f64; 3], corners: &[[f64; 3]; 4]) -> f64 {
    // Vertices relative to the receiver, cut by n · v ≥ 0 (Sutherland–Hodgman against one plane).
    // A quad cut by one plane has at most five corners (eight is room to spare).
    let mut poly = [[0.0f64; 3]; 8];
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
            poly[len] = [0, 1, 2].map(|k| a[k] + t * (b[k] - a[k]));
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
        // The edge's plane through the receiver: g = â × b̂, |g| = sin θ, â · b̂ = cos θ. The term
        // θ (n · ĝ) = (θ / sin θ) (n · g), with θ = atan2(sin θ, cos θ).
        let g = cross(a, b);
        let s = dot(g, g).sqrt();
        if s == 0.0 {
            continue;
        }
        let (s, c) = (s / (la * lb), dot(a, b) / (la * lb));
        let g = g.map(|v| v / (la * lb));
        sum += atan2_nonneg(s, c) / s * dot(n, g);
    }
    // Counter-clockwise about the face's outward normal, which points at the receiver: the cross
    // products point away from it, so the sign is reversed.
    -0.5 * sum
}

/// The irradiance at `p` (normal `n`), per unit radiance, of a Volume cell at its centre `cube`:
/// an isotropic point whose flux is the six faces' worth, `Φ = 6 π L a²`.
#[must_use]
pub fn volume_irradiance(p: [f64; 3], n: [f64; 3], cube: &Cube) -> f64 {
    isotropic_point(p, n, cube.centre, 6.0 * cube.side * cube.side)
}

/// The irradiance at `p` (normal `n`) of a node's sources, each lobe a point at its own centroid
/// `xs[l]` (metres): `weights[l]` is `Φ_l / π` (m²) of lobe `l`, in [`Lobe::index`] order; six
/// Lambert lobes and the isotropic one.
#[must_use]
pub fn node_irradiance(p: [f64; 3], n: [f64; 3], xs: &[[f64; 3]; 7], weights: &[f64; 7]) -> f64 {
    let mut sum = 0.0;
    for lobe in Lobe::FACES {
        let w = weights[lobe.index()];
        if w != 0.0 {
            sum += lambert_point(p, n, xs[lobe.index()], lobe.normal().map(|v| v as f64), w);
        }
    }
    let w = weights[Lobe::Isotropic.index()];
    if w != 0.0 {
        sum += isotropic_point(p, n, xs[Lobe::Isotropic.index()], w);
    }
    sum
}

/// The rigorous gate: whether a node of flux `flux`, second moment `spread` about its centroid
/// (flux × length², the same length unit as `d` and `e` squared), reach `e` from the centroid,
/// may stand for its leaves at the distance `d` from the centroid, at tolerance `epsilon`:
/// `d > e` and `3 A₂ / (d − e)⁴ ≤ ε Φ / d²`, written without the division.
#[must_use]
pub fn gate_passes(spread: f64, flux: f64, d: f64, e: f64, epsilon: f64) -> bool {
    if d.is_nan() || d <= e || !spread.is_finite() || !flux.is_finite() {
        return false;
    }
    let gap = d - e;
    3.0 * spread * d * d <= epsilon * flux * (gap * gap) * (gap * gap)
}

/// The fit rule the research note warns against (the typical error `0.1 (s/d)²`, `s` the node's
/// side): kept as the control the gate must beat on two equal emitters at opposite corners
/// (T8), where it is 21 times too optimistic.
#[must_use]
pub fn fit_passes(side: f64, d: f64, epsilon: f64) -> bool {
    d > 0.0 && 0.1 * (side / d) * (side / d) <= epsilon
}

#[cfg(test)]
mod tests;
