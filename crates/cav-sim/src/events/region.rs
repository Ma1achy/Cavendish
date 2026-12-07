//! Regions of space, each with an exact signed distance (TASK-S6-14).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::spec::{SpecError, finite, positive};

/// A region of the world, metres, the world's frame (x east, y north, z up). Its **signed
/// distance** is the distance to the surface, negative inside: exact, so it changes by no more
/// than a point moves, and a scan can step by it ([`crate::events::scan`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Region {
    /// A box with its sides along the axes.
    Box {
        /// The centre, metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// Half the size along each axis, metres, above 0.
        #[schemars(extend("x-unit" = "m"))]
        half: [f64; 3],
    },
    /// A sphere.
    Sphere {
        /// The centre, metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// Metres, above 0.
        #[schemars(range(max = 1.0e6), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        radius: f64,
    },
    /// Everything behind a plane: *inside* is on the side the normal points away from.
    HalfSpace {
        /// A point on the plane, metres.
        #[schemars(extend("x-unit" = "m"))]
        point: [f64; 3],
        /// The plane's normal (any length but 0), pointing out of the region.
        #[schemars(extend("x-unit" = "1"))]
        normal: [f64; 3],
    },
    /// A finite cylinder.
    Cylinder {
        /// The middle of the axis, metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// The axis's direction (any length but 0).
        #[schemars(extend("x-unit" = "1"))]
        axis: [f64; 3],
        /// Metres, above 0.
        #[schemars(range(max = 1.0e6), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        radius: f64,
        /// Half its length along the axis, metres, above 0.
        #[schemars(range(max = 1.0e6), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        half_length: f64,
    },
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Region {
    /// Checks the numbers.
    ///
    /// # Errors
    /// The first field that fails, by its path under `at`.
    pub fn validate(&self, at: &str) -> Result<(), SpecError> {
        let direction = |path: &str, v: [f64; 3]| {
            finite(path, &v)?;
            if dot(v, v) > 0.0 && dot(v, v).is_finite() {
                Ok(())
            } else {
                Err(SpecError(format!("{path}: a direction needs a length above 0")))
            }
        };
        match self {
            Self::Box { centre, half } => {
                finite(&format!("{at}.Box.centre"), centre)?;
                for (axis, &h) in half.iter().enumerate() {
                    positive(&format!("{at}.Box.half[{axis}]"), h, 1.0e6)?;
                }
            }
            Self::Sphere { centre, radius } => {
                finite(&format!("{at}.Sphere.centre"), centre)?;
                positive(&format!("{at}.Sphere.radius"), *radius, 1.0e6)?;
            }
            Self::HalfSpace { point, normal } => {
                finite(&format!("{at}.HalfSpace.point"), point)?;
                direction(&format!("{at}.HalfSpace.normal"), *normal)?;
            }
            Self::Cylinder { centre, axis, radius, half_length } => {
                finite(&format!("{at}.Cylinder.centre"), centre)?;
                direction(&format!("{at}.Cylinder.axis"), *axis)?;
                positive(&format!("{at}.Cylinder.radius"), *radius, 1.0e6)?;
                positive(&format!("{at}.Cylinder.half_length"), *half_length, 1.0e6)?;
            }
        }
        Ok(())
    }

    /// The signed distance from `p` to the region's surface, metres: negative inside, zero on the
    /// surface. It is 1-Lipschitz, so `|sd(p) − sd(q)| ≤ |p − q|`.
    #[must_use]
    pub fn signed_distance(&self, p: [f64; 3]) -> f64 {
        match *self {
            Self::Box { centre, half } => {
                let d = sub(p, centre);
                let q = [d[0].abs() - half[0], d[1].abs() - half[1], d[2].abs() - half[2]];
                let outside = dot([q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)], [
                    q[0].max(0.0),
                    q[1].max(0.0),
                    q[2].max(0.0),
                ])
                .sqrt();
                outside + q[0].max(q[1]).max(q[2]).min(0.0)
            }
            Self::Sphere { centre, radius } => {
                let d = sub(p, centre);
                dot(d, d).sqrt() - radius
            }
            Self::HalfSpace { point, normal } => dot(sub(p, point), normal) / dot(normal, normal).sqrt(),
            Self::Cylinder { centre, axis, radius, half_length } => {
                let length = dot(axis, axis).sqrt();
                let a = [axis[0] / length, axis[1] / length, axis[2] / length];
                let d = sub(p, centre);
                let along = dot(d, a);
                let across = [d[0] - along * a[0], d[1] - along * a[1], d[2] - along * a[2]];
                let qx = dot(across, across).sqrt() - radius;
                let qy = along.abs() - half_length;
                qx.max(qy).min(0.0) + qx.max(0.0).hypot(qy.max(0.0))
            }
        }
    }
}
