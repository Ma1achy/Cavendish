//! Solids made from a 2-D [`Profile`]: extruded, turned about an axis, or swept along a path
//! (TASK-S6-06).
//!
//! - [`Extruded`]: the profile `(u, v)` pushed along the axis `w`, `|w| ≤ half_height`.
//! - [`Lathe`]: the profile `(ρ, w)` turned about the axis through an angle (a whole turn, or a
//!   wedge of it); `ρ` is the distance from the axis and the profile lies at `ρ ≥ 0`. A revolved
//!   circle off the axis is a torus; a revolved rectangle against it a cylinder.
//! - [`Swept`]: the profile in the plane across a polyline path, carried along by parallel
//!   transport and joined at each bend by a mitre (see [`swept`]).
//!
//! Frames and units: the body's own, metres. An axis is 0, 1 or 2 for x, y or z; the plane across it
//! is spanned by `u = (axis + 1) mod 3` and `v = (axis + 2) mod 3` in that order, so `(u, v, axis)`
//! is a right-handed set (axis `z`: `u = x`, `v = y`).
//!
//! Each gives its volume, centroid and second moments in closed form from the profile's moments
//! ([`Profile::moments`]): extrusion by the prism formulas, revolution by Pappus's integrals
//! `∫ρⁿzᵐ dA`, a sweep by the segments' prisms cut by the mitre planes. The tests hold the
//! voxelised bodies to them.

mod profile;
pub mod swept;

pub use profile::{
    MAX_HOLES, MAX_PROFILE_POINTS, Outline, Profile, ProfileError, catmull_rom, gauss_legendre,
};
pub use swept::{MAX_SWEEP_SEGMENTS, Swept};

#[cfg(test)]
mod tests;

use super::shape::{Cover, Shape};
use super::{Aabb, Vec3};
use crate::trig::sin_cos_turns;

/// The relative margin every shape keeps for rounding (as `shape.rs`).
const MARGIN: f64 = 1e-12;
const TAU: f64 = 2.0 * std::f64::consts::PI;

fn component(v: Vec3, axis: usize) -> f64 {
    [v.x, v.y, v.z][axis]
}

/// The largest absolute coordinate of a box, for scaling margins.
fn reach_of(b: &Aabb) -> f64 {
    [b.lo.x, b.lo.y, b.lo.z, b.hi.x, b.hi.y, b.hi.z].iter().fold(0f64, |m, v| m.max(v.abs()))
}

/// The axes across `axis`, in cyclic order.
const fn across(axis: usize) -> (usize, usize) {
    ((axis + 1) % 3, (axis + 2) % 3)
}

/// A solid's volume, first moments and second moments about the origin, in a frame `(a, b, c)`
/// whose axes are body axes `index`: the one thing the three solids compute, turned into the
/// [`Shape`] answers by [`Self::volume`], [`Self::centroid`] and [`Self::about_centroid`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Raw {
    pub(super) volume: f64,
    pub(super) first: [f64; 3],
    pub(super) second: [[f64; 3]; 3],
}

impl Raw {
    /// The same with local axes `0, 1, 2` meaning body axes `index`.
    pub(super) fn in_body(self, index: [usize; 3]) -> Self {
        let mut out = Self { volume: self.volume, first: [0.0; 3], second: [[0.0; 3]; 3] };
        for a in 0..3 {
            out.first[index[a]] = self.first[a];
            for b in 0..3 {
                out.second[index[a]][index[b]] = self.second[a][b];
            }
        }
        out
    }

    pub(super) fn centroid(&self) -> Vec3 {
        Vec3::new(self.first[0], self.first[1], self.first[2]) * (1.0 / self.volume)
    }

    /// `∫ (x_a − c_a)(x_b − c_b) dV` in the order xx, yy, zz, xy, xz, yz.
    pub(super) fn about_centroid(&self) -> [f64; 6] {
        let c = self.centroid().to_array();
        let s = |a: usize, b: usize| self.second[a][b] - self.volume * c[a] * c[b];
        [s(0, 0), s(1, 1), s(2, 2), s(0, 1), s(0, 2), s(1, 2)]
    }
}

/// A [`Profile`] pushed along an axis.
#[derive(Clone, Debug, PartialEq)]
pub struct Extruded {
    /// The profile in `(u, v)`: metres from the body's position, across the axis.
    pub profile: Profile,
    /// The axis: 0 for x, 1 for y, 2 for z.
    pub axis: usize,
    /// Half the length along the axis, metres; positive. The solid is `|w| ≤ half_height`.
    pub half_height: f64,
}

impl Extruded {
    fn raw(&self) -> Raw {
        let m = self.profile.moments();
        let h = 2.0 * self.half_height;
        Raw {
            volume: h * m[0][0],
            first: [h * m[1][0], h * m[0][1], 0.0],
            second: [
                [h * m[2][0], h * m[1][1], 0.0],
                [h * m[1][1], h * m[0][2], 0.0],
                [0.0, 0.0, 2.0 * self.half_height.powi(3) / 3.0 * m[0][0]],
            ],
        }
        .in_body([across(self.axis).0, across(self.axis).1, self.axis])
    }
}

impl Shape for Extruded {
    fn bounds(&self) -> Aabb {
        let (lo, hi) = self.profile.bounds();
        let (u, v) = across(self.axis);
        let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
        (a[u], a[v], a[self.axis]) = (lo[0], lo[1], -self.half_height);
        (b[u], b[v], b[self.axis]) = (hi[0], hi[1], self.half_height);
        Aabb::new(Vec3::from_array(a), Vec3::from_array(b))
    }

    fn contains(&self, p: Vec3) -> bool {
        let (u, v) = across(self.axis);
        component(p, self.axis).abs() <= self.half_height
            && self.profile.contains([component(p, u), component(p, v)])
    }

    fn cover(&self, b: &Aabb) -> Cover {
        let (blo, bhi) = self.profile.bounds();
        let size = (bhi[0] - blo[0]).max(bhi[1] - blo[1]).max(2.0 * self.half_height);
        let slack = MARGIN * (size + reach_of(b));
        let a = self.axis;
        let (lo, hi) = (component(b.lo, a), component(b.hi, a));
        if hi < -self.half_height - slack || lo > self.half_height + slack {
            return Cover::Outside;
        }
        let along_inside = lo > -self.half_height + slack && hi < self.half_height - slack;
        let (u, v) = across(a);
        let flat = self.profile.rect(
            [component(b.lo, u), component(b.lo, v)],
            [component(b.hi, u), component(b.hi, v)],
            slack,
        );
        match flat {
            Cover::Outside => Cover::Outside,
            Cover::Inside if along_inside => Cover::Inside,
            _ => Cover::Mixed,
        }
    }

    fn volume(&self) -> f64 {
        self.raw().volume
    }

    fn centroid(&self) -> Vec3 {
        self.raw().centroid()
    }

    fn second_moments(&self) -> [f64; 6] {
        self.raw().about_centroid()
    }
}

/// A [`Profile`] turned about an axis through the body's position.
#[derive(Clone, Debug, PartialEq)]
pub struct Lathe {
    profile: Profile,
    axis: usize,
    turns: f64,
    /// The cosine and sine of the end of the wedge, `2π·turns`.
    end: (f64, f64),
}

impl Lathe {
    /// The profile `(ρ, w)` (x is the distance from the axis, y the position along it) turned
    /// about `axis` through `turns` of a full turn, from the direction `u` of the axis' across
    /// plane anticlockwise (towards `v`).
    ///
    /// # Errors
    /// In words, when the profile reaches `ρ < 0` (it would cross the axis and overlap itself), or
    /// `turns` is not in `(0, 1]`.
    pub fn new(profile: Profile, axis: usize, turns: f64) -> Result<Self, ProfileError> {
        if !(turns > 0.0 && turns <= 1.0) {
            return Err(ProfileError(format!(
                "the angle {turns} turns must be above 0 and at most 1 (a whole turn)"
            )));
        }
        let (lo, _) = profile.bounds();
        if lo[0] < 0.0 {
            return Err(ProfileError(format!(
                "the profile reaches {} m on the wrong side of the axis (its x is the distance from the axis, so \
                 at least 0); a revolve of a profile that crosses the axis would overlap itself",
                lo[0]
            )));
        }
        let (sin, cos) = sin_cos_turns(turns);
        Ok(Self { profile, axis, turns, end: (cos, sin) })
    }

    /// Whether the wedge is the whole turn.
    fn is_full(&self) -> bool {
        self.turns >= 1.0
    }

    /// Whether the across-plane offset `(du, dv)` is in the wedge (its edges inside).
    fn in_wedge(&self, du: f64, dv: f64) -> bool {
        if self.is_full() {
            return true;
        }
        let (c, s) = self.end;
        if self.turns <= 0.5 {
            dv >= 0.0 && du * s - dv * c >= 0.0
        } else {
            // Outside only strictly inside the complementary wedge, which is the convex one.
            !(c * dv - s * du > 0.0 && dv < 0.0)
        }
    }

    /// What the wedge says about the four corners `(du, dv)` of a box's cross-section.
    fn wedge_cover(&self, corners: &[(f64, f64); 4], slack: f64) -> Cover {
        if self.is_full() {
            return Cover::Inside;
        }
        let (c, s) = self.end;
        let all = |f: &dyn Fn(f64, f64) -> f64, sign: f64| {
            corners.iter().all(|(du, dv)| sign * f(*du, *dv) > slack)
        };
        let first = |_: f64, dv: f64| dv;
        let second = |du: f64, dv: f64| du * s - dv * c;
        if self.turns <= 0.5 {
            if all(&first, -1.0) || all(&second, -1.0) {
                Cover::Outside
            } else if all(&first, 1.0) && all(&second, 1.0) {
                Cover::Inside
            } else {
                Cover::Mixed
            }
        } else {
            // The box misses the open complementary wedge when it lies wholly off one of its sides.
            let side = |du: f64, dv: f64| c * dv - s * du;
            if all(&side, -1.0) || all(&first, 1.0) { Cover::Inside } else { Cover::Mixed }
        }
    }

    fn raw(&self) -> Raw {
        let m = self.profile.moments();
        let phi = TAU * self.turns;
        let (sin, cos) = (self.end.1, self.end.0);
        // The whole turn's sine and cosine are exactly 0 and 1.
        let (sin, cos) = if self.is_full() { (0.0, 1.0) } else { (sin, cos) };
        let sc = sin * cos;
        Raw {
            volume: phi * m[1][0],
            first: [m[2][0] * sin, m[2][0] * (1.0 - cos), phi * m[1][1]],
            second: {
                let xx = m[3][0] * (0.5 * phi + 0.5 * sc);
                let yy = m[3][0] * (0.5 * phi - 0.5 * sc);
                let xy = m[3][0] * 0.5 * sin * sin;
                let zz = phi * m[1][2];
                let xz = m[2][1] * sin;
                let yz = m[2][1] * (1.0 - cos);
                [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
            },
        }
        .in_body([across(self.axis).0, across(self.axis).1, self.axis])
    }
}

impl Shape for Lathe {
    fn bounds(&self) -> Aabb {
        let (lo, hi) = self.profile.bounds();
        let (u, v) = across(self.axis);
        // The farthest and nearest ρ at the angles 0, the end, and each quarter turn between.
        let mut angles = vec![(1.0, 0.0), (self.end.0, self.end.1)];
        for (k, quarter) in [(0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)].into_iter().enumerate() {
            if 0.25 * (k as f64 + 1.0) < self.turns {
                angles.push(quarter);
            }
        }
        let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
        a[self.axis] = lo[1];
        b[self.axis] = hi[1];
        let (mut ulo, mut uhi, mut vlo, mut vhi) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        if self.is_full() {
            (ulo, uhi, vlo, vhi) = (-hi[0], hi[0], -hi[0], hi[0]);
        } else {
            for (c, s) in angles {
                for rho in [lo[0], hi[0]] {
                    ulo = ulo.min(rho * c);
                    uhi = uhi.max(rho * c);
                    vlo = vlo.min(rho * s);
                    vhi = vhi.max(rho * s);
                }
            }
        }
        (a[u], a[v], b[u], b[v]) = (ulo, vlo, uhi, vhi);
        Aabb::new(Vec3::from_array(a), Vec3::from_array(b))
    }

    fn contains(&self, p: Vec3) -> bool {
        let (u, v) = across(self.axis);
        let (du, dv) = (component(p, u), component(p, v));
        self.profile.contains([(du * du + dv * dv).sqrt(), component(p, self.axis)]) && self.in_wedge(du, dv)
    }

    fn cover(&self, b: &Aabb) -> Cover {
        let (lo, hi) = self.profile.bounds();
        let slack = MARGIN * (hi[0].max(hi[1].abs()).max(lo[1].abs()) + reach_of(b));
        let a = self.axis;
        let (u, v) = across(a);
        let (mut near, mut far) = (0.0, 0.0);
        for axis in [u, v] {
            let (l, h) = (component(b.lo, axis), component(b.hi, axis));
            let n = if 0.0 < l {
                l
            } else if 0.0 > h {
                -h
            } else {
                0.0
            };
            let f = l.abs().max(h.abs());
            near += n * n;
            far += f * f;
        }
        let flat =
            self.profile.rect([near.sqrt(), component(b.lo, a)], [far.sqrt(), component(b.hi, a)], slack);
        if flat == Cover::Outside {
            return Cover::Outside;
        }
        let corners = [
            (component(b.lo, u), component(b.lo, v)),
            (component(b.hi, u), component(b.lo, v)),
            (component(b.lo, u), component(b.hi, v)),
            (component(b.hi, u), component(b.hi, v)),
        ];
        match (flat, self.wedge_cover(&corners, slack)) {
            (_, Cover::Outside) => Cover::Outside,
            (Cover::Inside, Cover::Inside) => Cover::Inside,
            _ => Cover::Mixed,
        }
    }

    fn volume(&self) -> f64 {
        self.raw().volume
    }

    fn centroid(&self) -> Vec3 {
        self.raw().centroid()
    }

    fn second_moments(&self) -> [f64; 6] {
        self.raw().about_centroid()
    }
}
