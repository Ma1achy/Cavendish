//! Solids of revolution that can be voxelised: the cone, the torus and the annulus (TASK-S5-07).
//!
//! Each is a section in the half-plane `(ρ, z)` turned about an axis along x, y or z through a
//! centre: `ρ` is the distance from the axis, `z` the position along it from the centre. They are
//! the voxel shapes of the analytic bodies ([`crate::analytic`]): a `Cone`, a `Torus`, and an
//! `Annulus` (a disc or ring of some thickness, the drawing proxy of the thin bodies). Their
//! `cover` is exact in `(ρ, z)`: a box maps onto the rectangle of the `ρ` and `z` its corners
//! span, which is tested against the section.
//!
//! Frames: the body's own, metres; the axis is a cyclic turn of z, so the solids are right-handed.

use super::shape::{Cover, Shape};
use super::{Aabb, Vec3};

/// The relative margin every shape keeps for rounding (as `shape.rs`).
const MARGIN: f64 = 1e-12;
const PI: f64 = std::f64::consts::PI;

/// The section that is turned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Section {
    /// A cone: base radius `radius` at `z = −height/2`, apex at `z = +height/2`.
    Cone {
        /// The base's radius, metres.
        radius: f64,
        /// Its height, metres.
        height: f64,
    },
    /// A torus: a tube of radius `minor` about the circle of radius `major` in the plane `z = 0`.
    Torus {
        /// The circle's radius, metres.
        major: f64,
        /// The tube's radius, metres; less than `major`.
        minor: f64,
    },
    /// A flat ring: `inner ≤ ρ ≤ outer`, `|z| ≤ half`.
    Annulus {
        /// The inner radius, metres: 0 for a disc.
        inner: f64,
        /// The outer radius, metres.
        outer: f64,
        /// Half the thickness, metres.
        half: f64,
    },
}

/// A [`Section`] turned about an axis through `centre`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Revolved {
    /// The middle of the body on its axis, metres.
    pub centre: Vec3,
    /// The axis: 0 for x, 1 for y, 2 for z.
    pub axis: usize,
    /// What is turned.
    pub section: Section,
}

impl Revolved {
    /// The two axes across the axis, in cyclic order.
    const fn across(&self) -> (usize, usize) {
        match self.axis {
            0 => (1, 2),
            1 => (2, 0),
            _ => (0, 1),
        }
    }

    fn component(v: Vec3, axis: usize) -> f64 {
        [v.x, v.y, v.z][axis]
    }

    /// The largest `ρ` and the half-length along the axis, for the box and the margins.
    fn extent(&self) -> (f64, f64) {
        match self.section {
            Section::Cone { radius, height } => (radius, 0.5 * height),
            Section::Torus { major, minor } => (major + minor, minor),
            Section::Annulus { outer, half, .. } => (outer, half),
        }
    }

    /// Whether the local point `(ρ², z)` is in the section.
    fn inside(&self, rho2: f64, z: f64) -> bool {
        match self.section {
            Section::Cone { radius, height } => {
                let up = z + 0.5 * height;
                if up < 0.0 || up > height {
                    return false;
                }
                let r = radius * (1.0 - up / height);
                rho2 <= r * r
            }
            Section::Torus { major, minor } => {
                let d = rho2.sqrt() - major;
                d * d + z * z <= minor * minor
            }
            Section::Annulus { inner, outer, half } => {
                z.abs() <= half && rho2 >= inner * inner && rho2 <= outer * outer
            }
        }
    }

    /// The section's cover of the rectangle `[rho_lo, rho_hi] × [z_lo, z_hi]`.
    fn rectangle(&self, rho: (f64, f64), z: (f64, f64), slack: f64) -> Cover {
        let ((rlo, rhi), (zlo, zhi)) = (rho, z);
        match self.section {
            Section::Cone { radius, height } => {
                let (bottom, top) = (-0.5 * height, 0.5 * height);
                // f > 0 is outside the slanted wall; it grows with both ρ and z.
                let f = |r: f64, z: f64| r - radius * (1.0 - (z - bottom) / height);
                if zhi < bottom - slack || zlo > top + slack || f(rlo, zlo) > slack {
                    Cover::Outside
                } else if zlo > bottom + slack && zhi < top - slack && f(rhi, zhi) < -slack {
                    Cover::Inside
                } else {
                    Cover::Mixed
                }
            }
            Section::Torus { major, minor } => {
                let dr_near = (rlo - major).max(major - rhi).max(0.0);
                let dz_near = zlo.max(-zhi).max(0.0);
                let near = dr_near.hypot(dz_near);
                let far = (rlo - major).abs().max((rhi - major).abs()).hypot(zlo.abs().max(zhi.abs()));
                if near > minor + slack {
                    Cover::Outside
                } else if far < minor - slack {
                    Cover::Inside
                } else {
                    Cover::Mixed
                }
            }
            Section::Annulus { inner, outer, half } => {
                if zhi < -half - slack || zlo > half + slack || rhi < inner - slack || rlo > outer + slack {
                    Cover::Outside
                } else if zlo > -half + slack
                    && zhi < half - slack
                    && rlo > inner + slack
                    && rhi < outer - slack
                {
                    Cover::Inside
                } else {
                    Cover::Mixed
                }
            }
        }
    }

    /// The solid's volume in cubic metres and its second moments about its centroid along the axis
    /// and across it: `(V, S_axial, S_across)` per unit density, in the order `∫ z² dV`, `∫ x² dV`.
    fn closed(&self) -> (f64, f64, f64) {
        match self.section {
            Section::Cone { radius, height } => {
                let v = PI * radius * radius * height / 3.0;
                (v, 3.0 * v * height * height / 80.0, 3.0 * v * radius * radius / 20.0)
            }
            Section::Torus { major, minor } => {
                let v = 2.0 * PI * PI * major * minor * minor;
                (v, v * minor * minor / 4.0, v * (major * major / 2.0 + 3.0 * minor * minor / 8.0))
            }
            Section::Annulus { inner, outer, half } => {
                let v = PI * (outer * outer - inner * inner) * 2.0 * half;
                (v, v * (2.0 * half) * (2.0 * half) / 12.0, v * (outer * outer + inner * inner) / 4.0)
            }
        }
    }
}

impl Shape for Revolved {
    fn bounds(&self) -> Aabb {
        let (rho, half) = self.extent();
        let mut h = [rho; 3];
        h[self.axis] = half;
        let h = Vec3::from_array(h);
        Aabb::new(self.centre - h, self.centre + h)
    }

    fn contains(&self, p: Vec3) -> bool {
        let d = p - self.centre;
        let (u, v) = self.across();
        let (du, dv) = (Self::component(d, u), Self::component(d, v));
        self.inside(du * du + dv * dv, Self::component(d, self.axis))
    }

    fn cover(&self, b: &Aabb) -> Cover {
        let (rho_max, half) = self.extent();
        let reach = [b.lo.x, b.lo.y, b.lo.z, b.hi.x, b.hi.y, b.hi.z].iter().fold(0f64, |m, v| m.max(v.abs()));
        let slack = MARGIN * (rho_max + half + reach);
        let a = self.axis;
        let c = Self::component(self.centre, a);
        let z = (Self::component(b.lo, a) - c, Self::component(b.hi, a) - c);
        let (mut near, mut far) = (0.0, 0.0);
        let (u, v) = self.across();
        for axis in [u, v] {
            let (lo, hi) = (Self::component(b.lo, axis), Self::component(b.hi, axis));
            let ctr = Self::component(self.centre, axis);
            let n = if ctr < lo {
                lo - ctr
            } else if ctr > hi {
                ctr - hi
            } else {
                0.0
            };
            let f = (lo - ctr).abs().max((hi - ctr).abs());
            near += n * n;
            far += f * f;
        }
        self.rectangle((near.sqrt(), far.sqrt()), z, slack)
    }

    fn volume(&self) -> f64 {
        self.closed().0
    }

    fn centroid(&self) -> Vec3 {
        let mut c = [0.0; 3];
        if let Section::Cone { height, .. } = self.section {
            // The centroid is a quarter of the height above the base.
            c[self.axis] = -0.25 * height;
        }
        self.centre + Vec3::from_array(c)
    }

    fn second_moments(&self) -> [f64; 6] {
        let (_, axial, across) = self.closed();
        let mut s = [across; 3];
        s[self.axis] = axial;
        [s[0], s[1], s[2], 0.0, 0.0, 0.0]
    }
}
