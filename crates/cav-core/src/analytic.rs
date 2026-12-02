//! Bodies read exactly by closed forms and exact 1-D integrals, with no voxels (TASK-S5-07;
//! `docs/slices/S29.md` §2, rows B2 and B3; the method is `docs/research/s29-analytic-bodies.md`).
//!
//! A uniform body of one of these shapes has a potential that is, or reduces to, a few special
//! functions of the field point:
//!
//! | body | method | rounding of the potential |
//! |---|---|---|
//! | [`Ellipsoid`] (and the sphere) | Kellogg's integral in `R_F`, `R_D`; `λ` by monotone Newton | flat |
//! | [`Ring`] | Gauss's `m/M(r₁, r₂)` by the AGM | flat |
//! | [`Rod`] | `2λL R_C(s², (s−L)(s+L))`, `s − L` without cancellation | flat |
//! | [`Disc`] (annulus) | rings over the radius, graded Gauss order 12 | flat |
//! | [`Sheet`] (polygon, rectangle) | Werner & Scheeres eq. (8), one face of [`Faceted`] | `ε (R/s)²` |
//! | [`Revolved`] (cylinder, cone, torus, any profile) | divergence theorem, ring kernels along the profile | `ε (R/s)^0.7` |
//!
//! Everything is `+ − × ÷ √` ([`special`]), so the same bits come out on every platform and no
//! label joins `THROUGH_LIBM`. `g` and `T` come from the same programs run on second-order
//! [`Jet`]s, and the read never pays for them. A body is read near by its form, and far by its
//! exact [`Moments`] through the multipole summary (`cav_sim::exact`); [`Analytic::rounding`] says
//! where the form's rounding stops being negligible.
//!
//! **Conventions.** `U = ∫ dm/r` (positive), `g = ∇U` (points at the mass), `T = ∇∇U`, `G = 1`;
//! the [`Analytic`] methods return the repository's `V/G = −U` (negative, kg/m). Density is
//! kg/m³ for a solid, kg/m² for a [`Sheet`] or [`Disc`], kg/m for a [`Rod`] or [`Ring`]. Each body
//! is in its own frame, metres; one with an axis ([`Turned`]) has it along z until turned.
//!
//! Allowed dependencies: this crate only (`std`).

use crate::Vec3;
use crate::polyhedral::Faceted;
use crate::voxel::tree::Moments;

pub mod ellipsoid;
pub mod gauss;
pub mod real;
pub mod revolve;
pub mod ring;
pub mod rod;
pub mod special;

pub use gauss::Quadrature;
pub use real::{Jet, Real};
pub use revolve::Piece;

use rod::Polygon;

#[cfg(test)]
mod tests;

const PI: f64 = std::f64::consts::PI;

/// How the rounding of a body's closed form grows with distance, for the switch to its moments.
///
/// The relative error of the arm difference `U(upper) − U(lower)` at distance `R` from a body of
/// size `s`, arms `G` apart, is `c ε (R/s)^p · R/G` (`ε` = [`f64::EPSILON`]): the potentials are
/// of one size and their difference loses `R/G` of their digits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rounding {
    /// `U` keeps relative `ε` at every distance: the difference's error is `c ε R/G` (measured
    /// 2.4e-11 at `R/G = 1e5` for the ellipsoid; `c` = 4).
    Flat,
    /// `U`'s error grows as `ε (R/s)^power`: `Faceted` and the sheets `100 ε (R/s)²`, a revolved
    /// solid `16 ε (R/s)^0.7` (held to power 1, which bounds it from above for `R ≥ s`).
    Grows {
        /// The constant `c`.
        constant: f64,
        /// The power of `R/s` (an integer: exact multiplication, the same on every platform).
        power: u32,
    },
}

impl Rounding {
    /// `(c, p)` of the law `c ε (R/s)^p R/G`.
    #[must_use]
    pub const fn law(&self) -> (f64, u32) {
        match *self {
            Self::Flat => (4.0, 0),
            Self::Grows { constant, power } => (constant, power),
        }
    }

    /// Whether the closed form's rounding in the arm difference is within `1e-9`: `ratio` is `R/s`
    /// and `over_gap` is `R/G`.
    #[must_use]
    pub fn within(&self, ratio: f64, over_gap: f64) -> bool {
        let (c, p) = self.law();
        let mut grown = over_gap;
        for _ in 0..p {
            // Nearer than one size the rounding is at ε and the law's factor stays at 1.
            grown *= ratio.max(1.0);
        }
        // The same expression as `exact::CLOSED_WITHIN` for `Faceted`: `1e-9 / (100 ε)`.
        grown <= 1e-9 / (c * f64::EPSILON)
    }
}

/// A uniform body read without voxels: its own frame, metres; `G = 1`, so results are per kg/m³.
pub trait Analytic: Sync + Send {
    /// `V/G`, kg/m (negative), at `point` of the body at uniform `density` (kg/m³ for a solid,
    /// kg/m² for a sheet, kg/m for a rod or ring).
    fn potential(&self, density: f64, point: Vec3) -> f64;

    /// `∇U/G`, kg/m², at `point`: the attraction, pointing at the mass.
    fn attraction(&self, density: f64, point: Vec3) -> Vec3;

    /// The exact mass moments at `density`: mass (kg), centroid, central second and third
    /// ([`Moments`]'s orders), in the body's frame.
    fn moments(&self, density: f64) -> Moments;

    /// Volume (m³), area (m²) or length (m): what `density` multiplies to make the mass.
    fn measure(&self) -> f64;

    /// A length `s` of the body (twice its reach), metres, for [`Rounding`].
    fn size(&self) -> f64;

    /// Every bit of the body is within this of its centroid, metres (a rigorous bound).
    fn reach(&self) -> f64;

    /// How the closed form's rounding grows with distance.
    fn rounding(&self) -> Rounding;

    /// About how many kernel evaluations (a ring, a triangle) one point costs, for the read's
    /// work budget.
    fn cost(&self) -> usize;

    /// `(V(upper) − V(lower))/G`, kg/m, for the two points on a vertical line at `across`
    /// (horizontal offset from the origin, metres) at heights `below`, `above` over it. `gap` is
    /// `below − above` as the caller knows it exactly; a zero gap is exactly zero.
    fn difference(&self, density: f64, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
        if gap == 0.0 {
            return 0.0;
        }
        let upper = self.potential(density, Vec3::new(across[0], across[1], above));
        let lower = self.potential(density, Vec3::new(across[0], across[1], below));
        upper - lower
    }

    /// `(V(upper) − V(lower))/G`, kg/m, for the upper arm point `upper` (metres, the body's own
    /// frame) and the lower at `upper + gap · direction`, `direction` a unit vector in the same
    /// frame and `gap` as the caller knows it exactly (zero gives exactly zero). A turned body is
    /// read so (TASK-S6-09): the arm line taken into its frame is no longer vertical. The two
    /// potentials are formed and subtracted as [`Analytic::difference`] does, so its rounding is
    /// the same law ([`Analytic::rounding`]).
    fn difference_along(&self, density: f64, upper: Vec3, direction: Vec3, gap: f64) -> f64 {
        if gap == 0.0 {
            return 0.0;
        }
        self.potential(density, upper) - self.potential(density, upper + direction * gap)
    }
}

impl Analytic for Faceted {
    fn potential(&self, density: f64, point: Vec3) -> f64 {
        Self::potential(self, density, point)
    }

    fn attraction(&self, density: f64, point: Vec3) -> Vec3 {
        Self::attraction(self, density, point)
    }

    fn moments(&self, density: f64) -> Moments {
        Self::moments(self, density)
    }

    fn measure(&self) -> f64 {
        self.volume()
    }

    fn size(&self) -> f64 {
        Self::size(self)
    }

    fn reach(&self) -> f64 {
        0.5 * Self::size(self)
    }

    fn rounding(&self) -> Rounding {
        Rounding::Grows { constant: 100.0, power: 2 }
    }

    fn cost(&self) -> usize {
        self.faces().len()
    }

    fn difference(&self, density: f64, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
        Self::difference(self, density, across, below, above, gap)
    }

    fn difference_along(&self, density: f64, upper: Vec3, direction: Vec3, gap: f64) -> f64 {
        Self::difference_along(self, density, upper, direction, gap)
    }
}

fn cube(v: Vec3, scale: f64) -> Vec3 {
    v * scale
}

/// The ellipsoid with semi-axes `radii` along x, y and z, centred on the origin. The sphere is
/// the case of three equal radii.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ellipsoid {
    /// The semi-axes, metres.
    pub radii: [f64; 3],
}

impl Ellipsoid {
    /// `(U, g, T)` at unit density at `point` (positive `U`, `g = ∇U`); `with_lambda_term = false`
    /// is the test's control arm (the Hessian without the motion of the shell `λ`).
    #[must_use]
    pub fn field(&self, point: Vec3, with_lambda_term: bool) -> (f64, [f64; 3], [[f64; 3]; 3]) {
        ellipsoid::ellipsoid_field(self.radii, point.to_array(), with_lambda_term)
    }
}

impl Analytic for Ellipsoid {
    fn potential(&self, density: f64, point: Vec3) -> f64 {
        -density * ellipsoid::ellipsoid_potential(self.radii, point.to_array())
    }

    fn attraction(&self, density: f64, point: Vec3) -> Vec3 {
        let (_, g, _) = ellipsoid::ellipsoid_field(self.radii, point.to_array(), false);
        cube(Vec3::from_array(g), density)
    }

    fn moments(&self, density: f64) -> Moments {
        ellipsoid::ellipsoid_moments(self.radii, density)
    }

    fn measure(&self) -> f64 {
        4.0 * PI * self.radii[0] * self.radii[1] * self.radii[2] / 3.0
    }

    fn size(&self) -> f64 {
        2.0 * self.reach()
    }

    fn reach(&self) -> f64 {
        self.radii.iter().copied().fold(0.0, f64::max)
    }

    fn rounding(&self) -> Rounding {
        Rounding::Flat
    }

    fn cost(&self) -> usize {
        4
    }
}

/// A thin ring of radius `radius` in the plane `z = 0`, centred on the origin: a wire of line
/// density `density` kg/m, mass `2π radius · density`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ring {
    /// Metres.
    pub radius: f64,
}

impl Ring {
    /// `(U, g, T)` at unit **mass** at `point`, `g` and `T` by jets through the ring kernel.
    #[must_use]
    pub fn field(&self, point: Vec3) -> (f64, [f64; 3], [[f64; 3]; 3]) {
        let a = self.radius;
        ring::axisymmetric_field(
            |rho: Jet<2>, z: Jet<2>| ring::ring_kernels(a, -z, rho).0 / (2.0 * PI),
            point.x,
            point.y,
            point.z,
        )
    }
}

impl Analytic for Ring {
    fn potential(&self, density: f64, point: Vec3) -> f64 {
        -density
            * 2.0
            * PI
            * self.radius
            * ring::ring_potential(self.radius, real::norm2(point.x, point.y), point.z)
    }

    fn attraction(&self, density: f64, point: Vec3) -> Vec3 {
        let rho = real::norm2(point.x, point.y);
        let (g_rho, g_z) = ring::ring_attraction(self.radius, rho, point.z);
        let m = density * 2.0 * PI * self.radius;
        if rho == 0.0 {
            Vec3::new(0.0, 0.0, m * g_z)
        } else {
            Vec3::new(m * g_rho * point.x / rho, m * g_rho * point.y / rho, m * g_z)
        }
    }

    fn moments(&self, density: f64) -> Moments {
        ring::ring_moments(self.radius, density * 2.0 * PI * self.radius)
    }

    fn measure(&self) -> f64 {
        2.0 * PI * self.radius
    }

    fn size(&self) -> f64 {
        2.0 * self.radius
    }

    fn reach(&self) -> f64 {
        self.radius
    }

    fn rounding(&self) -> Rounding {
        Rounding::Flat
    }

    fn cost(&self) -> usize {
        2
    }
}

/// A thin straight rod from `from` to `to`, a line density `density` kg/m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rod {
    /// One end, metres.
    pub from: Vec3,
    /// The other end, metres.
    pub to: Vec3,
}

impl Rod {
    /// Its length, metres.
    #[must_use]
    pub fn length(&self) -> f64 {
        (self.to - self.from).length()
    }

    /// `T = ∇∇U` at unit line density, in closed form.
    #[must_use]
    pub fn hessian(&self, point: Vec3) -> [[f64; 3]; 3] {
        rod::rod_hessian(self.from.to_array(), self.to.to_array(), point.to_array())
    }
}

impl Analytic for Rod {
    fn potential(&self, density: f64, point: Vec3) -> f64 {
        -density * rod::rod_potential(self.from.to_array(), self.to.to_array(), point.to_array())
    }

    fn attraction(&self, density: f64, point: Vec3) -> Vec3 {
        let g = rod::rod_attraction(self.from.to_array(), self.to.to_array(), point.to_array());
        cube(Vec3::from_array(g), density)
    }

    fn moments(&self, density: f64) -> Moments {
        rod::rod_moments(self.from.to_array(), self.to.to_array(), density)
    }

    fn measure(&self) -> f64 {
        self.length()
    }

    fn size(&self) -> f64 {
        self.length()
    }

    fn reach(&self) -> f64 {
        0.5 * self.length()
    }

    fn rounding(&self) -> Rounding {
        Rounding::Flat
    }

    fn cost(&self) -> usize {
        1
    }
}

/// A plane polygon (a rectangle is four corners) of surface density `density` kg/m².
pub struct Sheet {
    poly: Polygon,
    reach: f64,
}

impl Sheet {
    /// The sheet through `corners` (3 or more, anticlockwise about the normal, in one plane),
    /// metres, the body's frame.
    ///
    /// # Errors
    /// When the corners are fewer than three, repeated, off one plane or enclose no area.
    pub fn new(corners: &[Vec3]) -> Result<Self, String> {
        let poly = Polygon::new(corners)?;
        let centre = sheet_centre(&poly);
        let reach =
            poly.vertices().iter().map(|v| (Vec3::from_array(*v) - centre).length()).fold(0.0, f64::max);
        Ok(Self { poly, reach })
    }

    /// The polygon.
    #[must_use]
    pub const fn polygon(&self) -> &Polygon {
        &self.poly
    }

    /// `(U, g, T)` at unit surface density at `point`, `T` by jets through the face form.
    #[must_use]
    pub fn field(&self, point: Vec3) -> (f64, [f64; 3], [[f64; 3]; 3]) {
        let p = point.to_array();
        let u = rod::sheet_potential(
            &self.poly,
            [Jet::<3>::variable(p[0], 0), Jet::variable(p[1], 1), Jet::variable(p[2], 2)],
        );
        (u.v, rod::sheet_attraction(&self.poly, p), u.h)
    }
}

fn sheet_centre(poly: &Polygon) -> Vec3 {
    rod::sheet_moments(poly, 1.0).centre
}

impl Analytic for Sheet {
    fn potential(&self, density: f64, point: Vec3) -> f64 {
        -density * rod::sheet_potential(&self.poly, point.to_array())
    }

    fn attraction(&self, density: f64, point: Vec3) -> Vec3 {
        cube(Vec3::from_array(rod::sheet_attraction(&self.poly, point.to_array())), density)
    }

    fn moments(&self, density: f64) -> Moments {
        rod::sheet_moments(&self.poly, density)
    }

    fn measure(&self) -> f64 {
        self.poly.area()
    }

    fn size(&self) -> f64 {
        2.0 * self.reach
    }

    fn reach(&self) -> f64 {
        self.reach
    }

    fn rounding(&self) -> Rounding {
        Rounding::Grows { constant: 100.0, power: 2 }
    }

    fn cost(&self) -> usize {
        self.poly.vertices().len()
    }
}

/// A flat disc (`inner = 0`) or annulus in the plane `z = 0`, centred on the origin, of surface
/// density `density` kg/m².
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Disc {
    /// The inner radius, metres: 0 for a disc.
    pub inner: f64,
    /// The outer radius, metres.
    pub outer: f64,
    /// The quadrature of the rings over the radius.
    pub quadrature: Quadrature,
}

impl Disc {
    /// A disc or annulus read at the standard quadrature.
    #[must_use]
    pub const fn new(inner: f64, outer: f64) -> Self {
        Self { inner, outer, quadrature: Quadrature::STANDARD }
    }

    /// `(U, g, T)` at unit surface density, `g` and `T` by jets through the ring kernel.
    #[must_use]
    pub fn field(&self, point: Vec3) -> (f64, [f64; 3], [[f64; 3]; 3]) {
        let (inner, outer, q) = (self.inner, self.outer, self.quadrature);
        ring::axisymmetric_field(
            |rho: Jet<2>, z: Jet<2>| ring::disc_potential(inner, outer, rho, z, q),
            point.x,
            point.y,
            point.z,
        )
    }
}

impl Analytic for Disc {
    fn potential(&self, density: f64, point: Vec3) -> f64 {
        -density
            * ring::disc_potential(
                self.inner,
                self.outer,
                real::norm2(point.x, point.y),
                point.z,
                self.quadrature,
            )
    }

    fn attraction(&self, density: f64, point: Vec3) -> Vec3 {
        let (_, g, _) = self.field(point);
        cube(Vec3::from_array(g), density)
    }

    fn moments(&self, density: f64) -> Moments {
        ring::disc_moments(self.inner, self.outer, density)
    }

    fn measure(&self) -> f64 {
        PI * (self.outer * self.outer - self.inner * self.inner)
    }

    fn size(&self) -> f64 {
        2.0 * self.outer
    }

    fn reach(&self) -> f64 {
        self.outer
    }

    fn rounding(&self) -> Rounding {
        Rounding::Flat
    }

    fn cost(&self) -> usize {
        // About 40 panels of 12 rings, near the edge.
        200
    }
}

/// A solid of revolution about the z axis: the cylinder, the cone, the torus or any profile of
/// [`Piece`]s traversed anticlockwise in the `(s, z)` half-plane.
#[derive(Clone, Debug, PartialEq)]
pub struct Revolved {
    pieces: Vec<Piece>,
    /// The moments at density 1, about the centroid.
    unit: Moments,
    reach: f64,
    quadrature: Quadrature,
}

impl Revolved {
    /// A cylinder of radius `a` and length `l`, centred on the origin, axis z.
    #[must_use]
    pub fn cylinder(a: f64, l: f64) -> Self {
        let reach = real::norm2(a, 0.5 * l);
        Self::named(revolve::cylinder_profile(a, -0.5 * l, 0.5 * l), revolve::cylinder_moments(a, l), reach)
    }

    /// A cone of base radius `a` and height `h`: the base at `z = −h/2`, the apex at `h/2`.
    #[must_use]
    pub fn cone(a: f64, h: f64) -> Self {
        let reach = (0.75 * h).max(real::norm2(a, 0.25 * h));
        Self::named(revolve::cone_profile(a, -0.5 * h, h), revolve::cone_moments(a, h), reach)
    }

    /// A torus: tube radius `b` about the circle of radius `big_r` in the plane `z = 0`.
    #[must_use]
    pub fn torus(big_r: f64, b: f64) -> Self {
        Self::named(revolve::torus_profile(big_r, b), revolve::torus_moments(big_r, b), big_r + b)
    }

    fn named(pieces: Vec<Piece>, unit: Moments, reach: f64) -> Self {
        Self { pieces, unit, reach, quadrature: Quadrature::STANDARD }
    }

    /// The solid of any closed profile (anticlockwise in `(s, z)`, `s ≥ 0`), its moments from the
    /// profile by Green's theorem.
    ///
    /// # Errors
    /// When the profile is empty, has a negative `s`, or encloses no volume.
    pub fn from_profile(pieces: Vec<Piece>) -> Result<Self, String> {
        if pieces.is_empty() {
            return Err("a profile has at least one piece".into());
        }
        let unit = revolve::profile_moments(&pieces);
        if unit.mass.is_nan() || unit.mass <= 0.0 || !unit.mass.is_finite() {
            return Err(
                "the profile encloses no volume (it must run anticlockwise in (s, z) with s ≥ 0)".into()
            );
        }
        let c = unit.centre.z;
        let mut reach = 0.0_f64;
        for piece in &pieces {
            match *piece {
                Piece::Line { from, to } => {
                    for p in [from, to] {
                        if p[0] < 0.0 {
                            return Err("a profile has s ≥ 0".into());
                        }
                        reach = reach.max(real::norm2(p[0], p[1] - c));
                    }
                }
                Piece::Arc { centre, a, b, .. } => {
                    // The arc's s at 33 parameters (a rational curve: no extremum between).
                    let low = (0..=32)
                        .map(|k| piece.at(-1.0 + f64::from(k) / 16.0).0)
                        .fold(f64::INFINITY, f64::min);
                    if low < -1e-12 * a.max(b) {
                        return Err("a profile has s ≥ 0".into());
                    }
                    reach = reach.max(real::norm2(centre[0], centre[1] - c) + a.max(b));
                }
            }
        }
        Ok(Self { pieces, unit, reach, quadrature: Quadrature::STANDARD })
    }

    /// The same solid read with another quadrature (the test's control arm).
    #[must_use]
    pub fn with_quadrature(mut self, quadrature: Quadrature) -> Self {
        self.quadrature = quadrature;
        self
    }

    /// The profile.
    #[must_use]
    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// `(U, g, T)` at unit density, `g` and `T` by jets.
    #[must_use]
    pub fn field(&self, point: Vec3) -> (f64, [f64; 3], [[f64; 3]; 3]) {
        revolve::revolve_field(&self.pieces, point.x, point.y, point.z, self.quadrature)
    }
}

impl Analytic for Revolved {
    fn potential(&self, density: f64, point: Vec3) -> f64 {
        -density
            * revolve::revolve_potential(
                &self.pieces,
                real::norm2(point.x, point.y),
                point.z,
                self.quadrature,
            )
    }

    fn attraction(&self, density: f64, point: Vec3) -> Vec3 {
        let rho = real::norm2(point.x, point.y);
        let (g_rho, g_z) = revolve::revolve_attraction(&self.pieces, rho, point.z, self.quadrature);
        if rho == 0.0 {
            Vec3::new(0.0, 0.0, density * g_z)
        } else {
            Vec3::new(density * g_rho * point.x / rho, density * g_rho * point.y / rho, density * g_z)
        }
    }

    fn moments(&self, density: f64) -> Moments {
        revolve::scaled(&self.unit, density)
    }

    fn measure(&self) -> f64 {
        self.unit.mass
    }

    fn size(&self) -> f64 {
        2.0 * self.reach
    }

    fn reach(&self) -> f64 {
        self.reach
    }

    fn rounding(&self) -> Rounding {
        Rounding::Grows { constant: 16.0, power: 1 }
    }

    fn cost(&self) -> usize {
        // 100 to 800 ring kernels a point (§4.6); the dearest is near the surface.
        800
    }
}

/// A body whose axis (z in its own description) lies along x, y or z of the frame it is placed in:
/// a cyclic permutation of the axes, so the turn is proper.
pub struct Turned<B> {
    inner: B,
    /// For local axis `i`, the frame's axis: `[0, 1, 2]` (z), `[1, 2, 0]` (x), `[2, 0, 1]` (y).
    to_frame: [usize; 3],
}

impl<B> Turned<B> {
    /// `inner` with its z axis along frame axis `axis` (0 x, 1 y, 2 z).
    #[must_use]
    pub const fn new(inner: B, axis: usize) -> Self {
        let to_frame = match axis {
            0 => [1, 2, 0],
            1 => [2, 0, 1],
            _ => [0, 1, 2],
        };
        Self { inner, to_frame }
    }

    fn local(&self, v: Vec3) -> Vec3 {
        let a = v.to_array();
        Vec3::new(a[self.to_frame[0]], a[self.to_frame[1]], a[self.to_frame[2]])
    }

    fn global(&self, v: Vec3) -> Vec3 {
        let a = v.to_array();
        let mut out = [0.0; 3];
        for i in 0..3 {
            out[self.to_frame[i]] = a[i];
        }
        Vec3::from_array(out)
    }
}

const SECOND_AXES: [[usize; 2]; 6] = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
const THIRD_AXES: [[usize; 3]; 10] = [
    [0, 0, 0],
    [1, 1, 1],
    [2, 2, 2],
    [0, 0, 1],
    [0, 0, 2],
    [0, 1, 1],
    [1, 1, 2],
    [0, 2, 2],
    [1, 2, 2],
    [0, 1, 2],
];

/// The position of the sorted index set `axes` in `table`.
fn slot<const K: usize, const N: usize>(table: &[[usize; K]; N], axes: [usize; K]) -> usize {
    let mut sorted = axes;
    sorted.sort_unstable();
    table.iter().position(|t| *t == sorted).unwrap_or(0)
}

impl<B: Analytic> Analytic for Turned<B> {
    fn potential(&self, density: f64, point: Vec3) -> f64 {
        self.inner.potential(density, self.local(point))
    }

    fn attraction(&self, density: f64, point: Vec3) -> Vec3 {
        self.global(self.inner.attraction(density, self.local(point)))
    }

    fn moments(&self, density: f64) -> Moments {
        let m = self.inner.moments(density);
        let p = self.to_frame;
        let mut second = [0.0; 6];
        for (k, axes) in SECOND_AXES.iter().enumerate() {
            // The frame's tensor entry `axes` is the local entry whose axes map to it.
            let local = [inverse(p, axes[0]), inverse(p, axes[1])];
            second[k] = m.second[slot(&SECOND_AXES, local)];
        }
        let mut third = [0.0; 10];
        for (k, axes) in THIRD_AXES.iter().enumerate() {
            let local = [inverse(p, axes[0]), inverse(p, axes[1]), inverse(p, axes[2])];
            third[k] = m.third[slot(&THIRD_AXES, local)];
        }
        Moments { mass: m.mass, centre: self.global(m.centre), second, third }
    }

    fn measure(&self) -> f64 {
        self.inner.measure()
    }

    fn size(&self) -> f64 {
        self.inner.size()
    }

    fn reach(&self) -> f64 {
        self.inner.reach()
    }

    fn rounding(&self) -> Rounding {
        self.inner.rounding()
    }

    fn cost(&self) -> usize {
        self.inner.cost()
    }
}

/// The local axis that maps to frame axis `axis`.
fn inverse(to_frame: [usize; 3], axis: usize) -> usize {
    to_frame.iter().position(|&a| a == axis).unwrap_or(0)
}
