//! Small `f64` vectors and 4×4 matrices: enough for cameras and frames, no generics.
//!
//! Positions are metres in a right-handed frame with x east, y north and z up. Everything on the CPU
//! is `f64`; values are rounded to `f32` only after an offset from a nearby origin has been formed
//! (REBUILD §3.4).

use std::ops::{Add, Mul, Neg, Sub};

/// A vector or point, `f64`.
///
/// The type carries no unit and no frame: what it holds says which. Throughout the workspace a
/// position is metres in the world's frame (x east, y north, z up) unless its documentation says
/// otherwise (an offset from a tower's base, a camera's view space, normalised device
/// coordinates).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Vec3 {
    /// The first component: east, for a position or direction in the world's frame.
    pub x: f64,
    /// The second component: north, in the world's frame.
    pub y: f64,
    /// The third component: up, in the world's frame.
    pub z: f64,
}

impl Vec3 {
    /// The zero vector; as a position, the frame's origin.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    /// The unit vector along x: east, in the world's frame.
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    /// The unit vector along y: north, in the world's frame.
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    /// The unit vector along z: up, in the world's frame.
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    /// The vector with components `x`, `y`, `z`, in whatever unit and frame the caller means.
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// The vector `[x, y, z]`: the order every positional array in the scene spec uses.
    #[must_use]
    pub const fn from_array(a: [f64; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }

    /// The components as `[x, y, z]`, unit and frame unchanged.
    #[must_use]
    pub const fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    /// `[x, y, z]` rounded to `f32`. Call it on offsets from a nearby origin, never on world
    /// positions: an `f32` holds a position 10 km from the origin to about a millimetre.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn to_f32(self) -> [f32; 3] {
        [self.x as f32, self.y as f32, self.z as f32]
    }

    /// The scalar product, in the product of the two vectors' units.
    #[must_use]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    /// The vector product `self × o`, right-handed: `X × Y = Z`.
    #[must_use]
    pub fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }

    /// The Euclidean length, in the vector's own unit.
    #[must_use]
    pub fn length(self) -> f64 {
        self.dot(self).sqrt()
    }

    /// The unit vector along `self`; the zero vector stays zero.
    #[must_use]
    pub fn normalised(self) -> Self {
        let l = self.length();
        if l > 0.0 { self * (1.0 / l) } else { self }
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

/// A 4×4 matrix, `f64`, stored by columns (`m[column][row]`), acting on column vectors.
///
/// For cameras: world to view, view to clip, and their product. Not a general linear-algebra
/// type (there is no inverse), and not for the forward model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    /// The entries by columns: `m[column][row]`, so `m[3]` is the translation column
    /// `[x, y, z, w]` of an affine transform.
    pub m: [[f64; 4]; 4],
}

impl Mat4 {
    /// The matrix that changes nothing.
    pub const IDENTITY: Self =
        Self { m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]] };

    /// A view matrix: a camera at `eye` looking at `target`, right-handed, looking down its own −z.
    /// `eye` and `target` are positions and `up` a direction (it need not be a unit vector, and
    /// must not be parallel to the line of sight), all in the world's frame, metres. The result
    /// takes world positions to view space: x right, y up, −z ahead, metres from the eye.
    #[must_use]
    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).normalised();
        let s = f.cross(up).normalised();
        let u = s.cross(f);
        Self {
            m: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }

    /// An infinite Reversed-Z perspective projection from view space to wgpu's `[0, 1]` clip space
    /// (`ndc_z = near / (-z)`: depth `1` at `near`, approaching `0` at infinity; `TASK-S25-47`,
    /// `WL-R1`). `fov_y` is the full vertical angle in radians; `aspect` is width over height;
    /// `near` is the positive distance ahead of the eye, metres (`_far` is kept in the signature
    /// for symmetry with [`Self::orthographic`]; no far plane clips).
    #[must_use]
    pub fn perspective(fov_y: f64, aspect: f64, near: f64, _far: f64) -> Self {
        let f = 1.0 / (0.5 * fov_y).tan();
        Self {
            m: [
                [f / aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, near, 0.0],
            ],
        }
    }

    /// A Reversed-Z orthographic projection from view space to wgpu's `[0, 1]` clip space
    /// (`TASK-S25-47`, `WL-R1`). `half_height` is half the visible height in metres; `aspect` is
    /// width over height; `near` and `far` are signed distances ahead of the eye, metres (depth `1`
    /// at `near`, `0` at `far`, matching [`Self::perspective`]'s `GreaterEqual` depth order).
    #[must_use]
    pub fn orthographic(half_height: f64, aspect: f64, near: f64, far: f64) -> Self {
        let r = 1.0 / (far - near);
        Self {
            m: [
                [1.0 / (half_height * aspect), 0.0, 0.0, 0.0],
                [0.0, 1.0 / half_height, 0.0, 0.0],
                [0.0, 0.0, r, 0.0],
                [0.0, 0.0, r * far, 1.0],
            ],
        }
    }

    /// The homogeneous image of a point: `self · (p, 1)`, as `[x, y, z, w]`, before any division
    /// by `w`.
    #[must_use]
    pub fn transform(&self, p: Vec3) -> [f64; 4] {
        let v = [p.x, p.y, p.z, 1.0];
        let mut out = [0.0; 4];
        for (row, o) in out.iter_mut().enumerate() {
            *o = (0..4).map(|col| self.m[col][row] * v[col]).sum();
        }
        out
    }

    /// A point taken to normalised device coordinates, or `None` when it is not in front of the
    /// camera. In the result `x` runs −1…1 from the left edge to the right, `y` −1…1 from the
    /// bottom to the top, and `z` is Reversed-Z depth, `1` at the near plane and `0` at the far
    /// plane (or infinity in perspective); values outside those ranges are off the screen.
    /// Meaningful when `self` is a projection times a view.
    #[must_use]
    pub fn project(&self, p: Vec3) -> Option<Vec3> {
        let [x, y, z, w] = self.transform(p);
        (w > 0.0).then(|| Vec3::new(x / w, y / w, z / w))
    }

    /// Rounded to `f32`, by columns (`[column][row]`), as a shader expects it. Round a matrix
    /// whose translation is small (a view relative to a nearby origin), not one that carries
    /// world positions.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn to_f32(&self) -> [[f32; 4]; 4] {
        self.m.map(|col| col.map(|v| v as f32))
    }
}

impl Mul for Mat4 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let mut m = [[0.0; 4]; 4];
        for (col, out_col) in m.iter_mut().enumerate() {
            for (row, out) in out_col.iter_mut().enumerate() {
                *out = (0..4).map(|k| self.m[k][row] * o.m[col][k]).sum();
            }
        }
        Self { m }
    }
}

/// A unit quaternion `w + x i + y j + z k`: a rotation, `f64`, Hamilton's convention.
///
/// `rotate` takes a vector from a body's frame to the frame the body is turned in (the world's),
/// so a body's pose `(position, rotation)` places a body-frame point `p` at
/// `position + rotation.rotate(p)`. Plain `f64` with no `mul_add`, so the arithmetic is the same
/// on every machine (`docs/research/rigid-bodies.md` §4); the constructors that take an angle use
/// the platform's `sin` and `cos`, as `Motion` does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    /// The scalar part: `cos(angle/2)` for a turn by `angle`.
    pub w: f64,
    /// The first component of the vector part: `sin(angle/2)` times the axis' x.
    pub x: f64,
    /// The second component of the vector part.
    pub y: f64,
    /// The third component of the vector part.
    pub z: f64,
}

impl Quat {
    /// No turn.
    pub const IDENTITY: Self = Self { w: 1.0, x: 0.0, y: 0.0, z: 0.0 };

    /// The turn by `angle` radians, right-handed, about the unit vector `axis` (it is normalised
    /// here, so a vector that is nearly one is fine; the zero vector gives no turn).
    #[must_use]
    pub fn from_axis_angle(axis: Vec3, angle: f64) -> Self {
        let n = axis.normalised();
        if n == Vec3::ZERO {
            return Self::IDENTITY;
        }
        let (s, c) = (0.5 * angle).sin_cos();
        Self { w: c, x: n.x * s, y: n.y * s, z: n.z * s }
    }

    /// The turn by `turns` whole turns (one turn is 2π rad), right-handed, about `axis`, through
    /// the portable sine and cosine ([`crate::trig`]): the same bits on every platform. A phase
    /// built from [`crate::time::turns`] belongs here, never as radians.
    #[must_use]
    pub fn from_axis_turns(axis: Vec3, turns: f64) -> Self {
        let n = axis.normalised();
        if n == Vec3::ZERO {
            return Self::IDENTITY;
        }
        let (s, c) = crate::trig::sin_cos_turns(0.5 * turns);
        Self { w: c, x: n.x * s, y: n.y * s, z: n.z * s }
    }

    /// [`Self::from_euler_zxz`] with the three angles in turns, through the portable trig.
    #[must_use]
    pub fn from_euler_zxz_turns(phi: f64, theta: f64, psi: f64) -> Self {
        Self::from_axis_turns(Vec3::Z, phi)
            .mul(Self::from_axis_turns(Vec3::X, theta))
            .mul(Self::from_axis_turns(Vec3::Z, psi))
    }

    /// The turn `Rz(phi) · Rx(theta) · Rz(psi)` (z–x–z Euler angles, radians): `psi` about the
    /// body's own z first, then `theta` about x, then `phi` about the world's z.
    #[must_use]
    pub fn from_euler_zxz(phi: f64, theta: f64, psi: f64) -> Self {
        Self::from_axis_angle(Vec3::Z, phi)
            .mul(Self::from_axis_angle(Vec3::X, theta))
            .mul(Self::from_axis_angle(Vec3::Z, psi))
    }

    /// The shortest turn that takes the unit vector `from` to the unit vector `to` (the
    /// identity when they agree; a half turn about a perpendicular axis when they are opposite).
    #[must_use]
    pub fn between(from: Vec3, to: Vec3) -> Self {
        let (a, b) = (from.normalised(), to.normalised());
        let d = a.dot(b);
        if d > 1.0 - 1e-15 {
            return Self::IDENTITY;
        }
        if d < -1.0 + 1e-15 {
            let perpendicular = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            return Self::from_axis_angle(a.cross(perpendicular), std::f64::consts::PI);
        }
        let c = a.cross(b);
        Self { w: 1.0 + d, x: c.x, y: c.y, z: c.z }.normalised()
    }

    /// The Hamilton product `self · o`: the turn `o` first, then `self`.
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, o: Self) -> Self {
        Self {
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        }
    }

    /// The opposite turn (the inverse, for a unit quaternion).
    #[must_use]
    pub const fn conjugate(self) -> Self {
        Self { w: self.w, x: -self.x, y: -self.y, z: -self.z }
    }

    /// The same turn scaled to unit length (the identity for the zero quaternion).
    #[must_use]
    pub fn normalised(self) -> Self {
        let l = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if l > 0.0 {
            Self { w: self.w / l, x: self.x / l, y: self.y / l, z: self.z / l }
        } else {
            Self::IDENTITY
        }
    }

    /// Whether this is exactly no turn (`w = 1`, the vector part zero, a negative zero counting
    /// as zero). The reads take their old vertical path exactly then.
    #[must_use]
    pub fn is_identity(self) -> bool {
        self.w == 1.0 && self.x == 0.0 && self.y == 0.0 && self.z == 0.0
    }

    /// `v` turned: `v + 2w (u × v) + 2 u × (u × v)`, `u` the vector part.
    #[must_use]
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let u = Vec3::new(self.x, self.y, self.z);
        let t = u.cross(v) * 2.0;
        v + t * self.w + u.cross(t)
    }

    /// `v` turned back: [`Self::rotate`] of the opposite turn, so `rotate_inverse(rotate(v)) = v`.
    /// It takes a world-frame vector to the body's frame.
    #[must_use]
    pub fn rotate_inverse(self, v: Vec3) -> Vec3 {
        self.conjugate().rotate(v)
    }

    /// The turn as a matrix `R` with `R v = rotate(v)`, rows first: `m[row][column]`.
    #[must_use]
    pub fn to_matrix(self) -> [[f64; 3]; 3] {
        let cols = [Vec3::X, Vec3::Y, Vec3::Z].map(|e| self.rotate(e).to_array());
        [
            [cols[0][0], cols[1][0], cols[2][0]],
            [cols[0][1], cols[1][1], cols[2][1]],
            [cols[0][2], cols[1][2], cols[2][2]],
        ]
    }

    /// The normalised linear blend from `self` (at `s = 0`) to `o` (at `s = 1`), taking the short
    /// way round. Its rate is not constant along the way: for a constant-rate turn use the
    /// closed forms of the scene's `Orientation`.
    #[must_use]
    pub fn nlerp(self, o: Self, s: f64) -> Self {
        let sign = if self.w * o.w + self.x * o.x + self.y * o.y + self.z * o.z < 0.0 { -1.0 } else { 1.0 };
        let k = s * sign;
        Self {
            w: self.w * (1.0 - s) + o.w * k,
            x: self.x * (1.0 - s) + o.x * k,
            y: self.y * (1.0 - s) + o.y * k,
            z: self.z * (1.0 - s) + o.z * k,
        }
        .normalised()
    }
}

/// Where a body's frame is, and how it is turned: the position of its origin in the world's
/// frame (metres) and the turn that takes its own axes to the world's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// Where the body's origin (its centre) is, metres, in the world's frame.
    pub position: Vec3,
    /// How the body is turned: body frame to world frame.
    pub rotation: Quat,
}

impl Pose {
    /// A pose at `position` with no turn.
    #[must_use]
    pub const fn at(position: Vec3) -> Self {
        Self { position, rotation: Quat::IDENTITY }
    }

    /// The world-frame point of body-frame point `p`, metres.
    #[must_use]
    pub fn apply(&self, p: Vec3) -> Vec3 {
        self.position + self.rotation.rotate(p)
    }

    /// The body-frame point of world-frame point `p`, metres: the inverse of [`Self::apply`].
    #[must_use]
    pub fn invert(&self, p: Vec3) -> Vec3 {
        self.rotation.rotate_inverse(p - self.position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12
    }

    #[test]
    fn cross_product_is_right_handed() {
        assert_eq!(Vec3::X.cross(Vec3::Y), Vec3::Z);
        assert_eq!(Vec3::Y.cross(Vec3::Z), Vec3::X);
        // Control: the other order is the opposite vector, so a left-handed mistake would be seen.
        assert_eq!(Vec3::Y.cross(Vec3::X), -Vec3::Z);
    }

    #[test]
    fn look_at_puts_the_target_on_the_axis_ahead() {
        let eye = Vec3::new(3.0, -7.0, 2.0);
        let target = Vec3::new(-1.0, 4.0, 0.5);
        let view = Mat4::look_at(eye, target, Vec3::Z);
        let [x, y, z, w] = view.transform(target);
        assert!(close(x, 0.0) && close(y, 0.0) && close(w, 1.0));
        assert!(close(z, -(target - eye).length()), "the target is straight ahead, down -z: {z}");
        // "Up" stays up: a point above the target lands at positive y.
        assert!(view.transform(target + Vec3::Z)[1] > 0.0);
        // Control: a point to the side of the target is not on the axis.
        assert!(view.transform(target + Vec3::X)[0].abs() > 0.1);
    }

    #[test]
    fn perspective_maps_near_and_far_to_depth_zero_and_one() {
        // Infinite Reversed-Z (`TASK-S25-47`, `WL-R1`): `near` maps to depth 1, distance -> inf
        // maps towards depth 0 (`ndc_z = near / d`), and Reversed-Z orthographic maps `near -> 1`
        // and `far -> 0`.
        let p = Mat4::perspective(1.0, 1.5, 0.1, 100.0);
        let near = p.project(Vec3::new(0.0, 0.0, -0.1)).unwrap();
        let far = p.project(Vec3::new(0.0, 0.0, -100.0)).unwrap();
        let horizon = p.project(Vec3::new(0.0, 0.0, -1.0e12)).unwrap();
        assert!(close(near.z, 1.0) && close(far.z, 1e-3) && horizon.z > 0.0 && horizon.z <= 1e-12);
        let o = Mat4::orthographic(5.0, 1.5, 0.1, 100.0);
        assert!(close(o.project(Vec3::new(0.0, 0.0, -0.1)).unwrap().z, 1.0));
        assert!(close(o.project(Vec3::new(0.0, 0.0, -100.0)).unwrap().z, 0.0));
        // A point behind the camera does not project.
        assert!(p.project(Vec3::new(0.0, 0.0, 1.0)).is_none());
    }

    #[test]
    fn perspective_shrinks_with_distance_and_orthographic_does_not() {
        let persp = Mat4::perspective(0.8, 1.0, 0.1, 100.0);
        let ortho = Mat4::orthographic(5.0, 1.0, 0.1, 100.0);
        let near = Vec3::new(1.0, 1.0, -2.0);
        let far = Vec3::new(1.0, 1.0, -20.0);
        assert!(close(ortho.project(near).unwrap().x, ortho.project(far).unwrap().x));
        assert!(close(ortho.project(near).unwrap().x, 0.2));
        // Control arm: the same two points under perspective differ by their distance ratio.
        let ratio = persp.project(near).unwrap().x / persp.project(far).unwrap().x;
        assert!(close(ratio, 10.0), "ratio {ratio}");
    }

    #[test]
    fn matrix_product_applies_the_right_factor_first() {
        let view = Mat4::look_at(Vec3::new(0.0, -5.0, 0.0), Vec3::ZERO, Vec3::Z);
        let proj = Mat4::perspective(1.0, 1.0, 0.1, 50.0);
        let p = Vec3::new(0.3, 0.2, 0.1);
        let [vx, vy, vz, _] = view.transform(p);
        let two_steps = proj.transform(Vec3::new(vx, vy, vz));
        let one_step = (proj * view).transform(p);
        for i in 0..4 {
            assert!(close(two_steps[i], one_step[i]));
        }
        // Control: the product does not commute.
        assert!((view * proj).transform(p) != one_step);
    }

    cav_validate::case! {
        test: validation_perspective_scales_inversely_with_distance,
        name: "maths.perspective_divide",
        subsystem: "maths",
        slice: "S0",
        reference: ClosedForm,
        against: "the CPU matrix Mat4::perspective only, not the renderer: a point ten times further away projects ten times nearer the axis",
        unit: Relative,
        tolerance: 1e-12,
        measure: {
            let projection = Mat4::perspective(0.8, 1.0, 0.1, 100.0);
            let near = projection.project(Vec3::new(1.0, 1.0, -2.0)).unwrap().x;
            let far = projection.project(Vec3::new(1.0, 1.0, -20.0)).unwrap().x;
            cav_validate::Measured::Error((near / far / 10.0 - 1.0).abs())
        },
    }

    /// Standard `[0, 1]` Forward-Z perspective matrix (`maths.rs:154` before `TASK-S25-47`), kept
    /// only in tests as the deterministic failing control for `WL-R1`.
    fn forward_z_perspective(fov_y: f64, aspect: f64, near: f64, far: f64) -> Mat4 {
        let f = 1.0 / (0.5 * fov_y).tan();
        let r = far / (near - far);
        Mat4 {
            m: [
                [f / aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, r, -1.0],
                [0.0, 0.0, r * near, 0.0],
            ],
        }
    }

    /// Standard `[0, 1]` Forward-Z orthographic matrix (`maths.rs:171` before `TASK-S25-47`), kept
    /// only in tests as the deterministic failing control for `WL-R1`.
    fn forward_z_orthographic(half_height: f64, aspect: f64, near: f64, far: f64) -> Mat4 {
        let r = 1.0 / (near - far);
        Mat4 {
            m: [
                [1.0 / (half_height * aspect), 0.0, 0.0, 0.0],
                [0.0, 1.0 / half_height, 0.0, 0.0],
                [0.0, 0.0, r, 0.0],
                [0.0, 0.0, r * near, 1.0],
            ],
        }
    }

    /// Projects `[0, 0, -z]` through a column-major `f32` matrix (`Mat4::to_f32`) exactly as the
    /// vertex shader + hardware perspective divide do on `Depth32Float` / `Depth32FloatStencil8`.
    fn project_f32_depth(m: &[[f32; 4]; 4], z: f32) -> f32 {
        let vz = -z;
        let clip_z = m[2][2] * vz + m[3][2];
        let clip_w = m[2][3] * vz + m[3][3];
        clip_z / clip_w
    }

    fn f32_ulp(v: f32) -> f32 {
        let a = v.abs();
        let bits = a.to_bits();
        assert!(bits < 0x7F80_0000, "non-finite f32 depth {v}");
        (f32::from_bits(bits + 1) - a).abs()
    }

    #[test]
    fn wl_r1_infinite_reversed_z_f32_ulp_bound_and_forward_z_control() {
        // WL-R1 (`docs/research/world-lod-and-town.md` §4.1, §6):
        // 1. On `Depth32Float` / `Depth32FloatStencil8`, Infinite Reversed-Z `Mat4::perspective`
        //    with `near = 0.02 m` keeps the 1-ULP world depth step `dz <= 1.25e-7 * z` across the
        //    entire 8.3-decade span `0.05 m .. 10,000 km` (`1.0e7 m`), with zero far-plane
        //    clipping (`0.0 < ndc_z < 1.0` everywhere).
        // 2. Coplanar fine-vs-coarse grazing interpolation across `2 m .. 4,500 m` produces
        //    `0 / 1,000` z-fights under Reversed-Z + 2-ULP bias.
        // 3. Control: Forward-Z `perspective` (`near = 0.02 m`, `far = 5,000 m` and `10,000 km`)
        //    suffers catastrophic `1.0 - near / z` mantissa cancellation (`2.98 m` per ULP at
        //    `1 km`, `> 30,000×` coarser than Reversed-Z at `1 km`, missing the `WL-R1` bound by
        //    `> 23,000×` at `1 km` and `> 30,000×` from `1.25 km` onwards, and z-fighting on
        //    `> 400 / 1,000` coplanar trials).
        let near = 0.02;
        let rev = Mat4::perspective(0.8, 16.0 / 9.0, near, 5_000.0).to_f32();
        let fwd_5km = forward_z_perspective(0.8, 16.0 / 9.0, near, 5_000.0).to_f32();
        let fwd_10mm = forward_z_perspective(0.8, 16.0 / 9.0, near, 1.0e7).to_f32();

        let rev_step_m = |z: f64| -> f64 {
            let d = project_f32_depth(&rev, z as f32);
            assert!(d > 0.0 && d < 1.0, "z={z}: ndc_z={d} outside (0, 1)");
            let deriv = near / (z * z);
            let by_deriv = f64::from(f32_ulp(d)) / deriv;
            // Also check exact world-space separation between adjacent `f32` depth buckets `d` and `prev_d`.
            let near_f32_as_f64 = f64::from(rev[3][2]);
            let prev_d = f32::from_bits(d.to_bits() - 1);
            let by_inv = (near_f32_as_f64 / f64::from(prev_d) - near_f32_as_f64 / f64::from(d)).abs();
            by_deriv.max(by_inv)
        };
        let fwd_step_m = |m: &[[f32; 4]; 4], far: f64, z: f64| -> f64 {
            let d = project_f32_depth(m, z as f32);
            if !(0.0..1.0).contains(&d) {
                return f64::INFINITY;
            }
            let deriv = (near * far / (far - near)) / (z * z);
            f64::from(f32_ulp(d)) / deriv
        };

        let mut distances: Vec<f64> = vec![
            0.05,
            0.1,
            1.0,
            10.0,
            100.0,
            1_000.0,
            1_500.0,
            4_500.0,
            100_000.0,
            6_371_000.0,
            10_000_000.0,
        ];
        for i in 0..=256 {
            let t = f64::from(i) / 256.0;
            distances.push(0.05 * (1.0e7 / 0.05f64).powf(t));
        }

        let mut worst_ratio = 0.0f64;
        for z in distances {
            let dz = rev_step_m(z);
            let bound = 1.25e-7 * z;
            worst_ratio = worst_ratio.max(dz / z);
            assert!(dz <= bound, "WL-R1 ULP bound violated at z={z} m: dz={dz:e} m > {bound:e} m");
        }

        let dz_rev_1km = rev_step_m(1_000.0);
        let dz_fwd_1km = fwd_step_m(&fwd_5km, 5_000.0, 1_000.0);
        let dz_fwd_1500m = fwd_step_m(&fwd_5km, 5_000.0, 1_500.0);
        let dz_fwd_4500m = fwd_step_m(&fwd_5km, 5_000.0, 4_500.0);
        let dz_fwd_10mm_1km = fwd_step_m(&fwd_10mm, 1.0e7, 1_000.0);
        assert!(
            dz_fwd_1km / dz_rev_1km > 30_000.0 && dz_fwd_10mm_1km / dz_rev_1km > 30_000.0,
            "control: Forward-Z at 1 km ({dz_fwd_1km} m) should be > 30,000x coarser than Reversed-Z ({dz_rev_1km} m)"
        );
        assert!(
            dz_fwd_1500m / (1.25e-7 * 1_500.0) > 30_000.0 && dz_fwd_4500m / (1.25e-7 * 4_500.0) > 100_000.0,
            "control: Forward-Z misses WL-R1 bound by > 30,000x ({dz_fwd_1500m} m, {dz_fwd_4500m} m)"
        );
        assert!(
            fwd_step_m(&fwd_5km, 5_000.0, 100_000.0).is_infinite(),
            "control: finite 5 km Forward-Z clips 100 km horizon"
        );

        // 1,000-sample coplanar fine-vs-coarse z-fighting audit (`render_octree_opt_audit.py`).
        let mut fwd_fights = 0usize;
        let mut rev_biased_fights = 0usize;
        for base_z in [2.0f32, 20.0, 200.0, 1_500.0, 4_500.0] {
            for i in 0..200u32 {
                let frac = (i as f32 + 0.5) / 200.0;
                let z_fine = base_z + (frac * 0.25);
                let z_coarse = (base_z - 0.25) + ((frac + 0.5) * 0.5);
                let d_fwd_fine = project_f32_depth(&fwd_5km, z_fine);
                let d_fwd_coarse = project_f32_depth(&fwd_5km, z_coarse);
                if d_fwd_coarse <= d_fwd_fine {
                    fwd_fights += 1;
                }
                let d_rev_fine = project_f32_depth(&rev, z_fine);
                let d_rev_coarse = project_f32_depth(&rev, z_coarse);
                let d_rev_coarse_pushed_back = d_rev_coarse - 2.0 * f32_ulp(d_rev_coarse);
                if d_rev_coarse_pushed_back >= d_rev_fine {
                    rev_biased_fights += 1;
                }
            }
        }
        eprintln!(
            "WL-R1 f32 depth: worst dz/z={worst_ratio:.3e} (<= 1.25e-7), 1 km rev={:.5} mm vs fwd={:.2} mm ({:.1}x); \
             coplanar fights rev={rev_biased_fights}/1000 vs fwd={fwd_fights}/1000",
            dz_rev_1km * 1e3,
            dz_fwd_1km * 1e3,
            dz_fwd_1km / dz_rev_1km
        );
        assert_eq!(rev_biased_fights, 0);
        assert!(fwd_fights > 400, "control: Forward-Z z-fought on only {fwd_fights}/1000 samples");
    }

    #[test]
    fn wl_r1_reversed_z_orthographic_maps_near_one_far_zero_and_preserves_occlusion() {
        // WL-R1 (`docs/research/world-lod-and-town.md` §4.1 item 2, §6):
        // Reversed-Z `Mat4::orthographic` maps `near -> 1.0`, `far -> 0.0`, and orders nearer
        // surfaces strictly above farther ones under `CompareFunction::GreaterEqual` + clear `0.0`.
        // Control: un-reversed `orthographic` inverts depth order under `GreaterEqual`.
        for (near, far) in [(0.1, 500.0), (-5_000.0, 5_000.0)] {
            let rev = Mat4::orthographic(12.0, 1.5, near, far);
            let fwd = forward_z_orthographic(12.0, 1.5, near, far);
            let p_near = rev.project(Vec3::new(3.0, -2.0, -near)).unwrap();
            let p_far = rev.project(Vec3::new(3.0, -2.0, -far)).unwrap();
            assert!(close(p_near.z, 1.0), "near={near}: got {}", p_near.z);
            assert!(close(p_far.z, 0.0), "far={far}: got {}", p_far.z);

            let rev_f32 = rev.to_f32();
            let fwd_f32 = fwd.to_f32();
            let d_front = near + 0.25 * (far - near);
            let d_back = near + 0.75 * (far - near);
            let z_rev_front = project_f32_depth(&rev_f32, d_front as f32);
            let z_rev_back = project_f32_depth(&rev_f32, d_back as f32);
            assert!(
                z_rev_front > z_rev_back && z_rev_back > 0.0 && z_rev_front < 1.0,
                "Reversed-Z ortho GreaterEqual failed: front={z_rev_front}, back={z_rev_back}"
            );

            // Control: Forward-Z ortho under `GreaterEqual` gives `z_fwd_back > z_fwd_front`,
            // letting the farther surface overwrite the nearer one.
            let z_fwd_front = project_f32_depth(&fwd_f32, d_front as f32);
            let z_fwd_back = project_f32_depth(&fwd_f32, d_back as f32);
            assert!(
                z_fwd_front < z_fwd_back,
                "control: un-reversed ortho did not invert GreaterEqual order ({z_fwd_front} vs {z_fwd_back})"
            );
        }
    }
}
