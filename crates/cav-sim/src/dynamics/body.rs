//! The rigid body of the dynamics (TASK-S7-01): a mass, a principal inertia, a pose and a velocity
//! in the world's frame, an analytic collider, and whether it is in **flight** (closed form,
//! never stepped) or in **contact** (stepped by the soft solver).
//!
//! Frames and units: metres, x east, y north, z up; seconds on the scene's clock; velocities in
//! m s⁻¹ and rad s⁻¹ about the world's axes; the attitude `q` is a unit quaternion taking the body's
//! **principal frame** to the world's (`docs/slices/S7.md` §2: the state is the principal frame's,
//! so the inertia is the diagonal `inertia`). A cuboid's and a sphere's principal axes are their
//! own, so for them the collider's frame is the principal frame.
//!
//! Arithmetic: `+ − × ÷ √` and S29's portable trig only, never `mul_add` (so the bits are the
//! page's too, D3).

use cav_core::time::Time;
use cav_core::{Quat, Vec3};

use crate::live::integrate::Rotor;
use crate::live::{Live, LiveState, closed_rotation};

/// The analytic shapes a body collides as (S7's `Collider::Analytic`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// A ball: radius in metres.
    Sphere {
        /// Radius, metres.
        radius: f64,
    },
    /// A cuboid, axes along the body's principal frame: half extents in metres.
    Cuboid {
        /// Half the side lengths along the body's x, y, z, metres.
        half: [f64; 3],
    },
    /// A half-space `normal · p ≤ offset` that never moves: the floor, a wall. `normal` is a unit
    /// vector in the world's frame pointing out of the solid; `offset` in metres.
    Plane {
        /// Unit outward normal, world frame.
        normal: Vec3,
        /// Signed distance of the surface from the origin along `normal`, metres.
        offset: f64,
    },
}

impl Shape {
    /// The radius of the smallest sphere about the body's centre that holds the shape, metres.
    /// A plane has none and gives infinity.
    #[must_use]
    pub fn bound(&self) -> f64 {
        match *self {
            Self::Sphere { radius } => radius,
            Self::Cuboid { half } => (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt(),
            Self::Plane { .. } => f64::INFINITY,
        }
    }

    /// The order the pair table takes (a sphere, then a cuboid, then a plane).
    pub(crate) const fn rank(&self) -> u8 {
        match self {
            Self::Sphere { .. } => 0,
            Self::Cuboid { .. } => 1,
            Self::Plane { .. } => 2,
        }
    }
}

/// Whether the solver may move a body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Moved by gravity and by what it touches.
    Dynamic,
    /// Never moves, has infinite mass: the floor, a fixed block.
    Static,
}

/// Where a flight began: the closed form `x₀ + v₀τ + ½gτ²` is evaluated from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    /// Seconds on the world's clock at the start.
    pub t0: f64,
    /// Position of the centre at `t0`, metres.
    pub x0: Vec3,
    /// Velocity at `t0`, m s⁻¹.
    pub v0: Vec3,
}

/// How a dynamic body is advanced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum State {
    /// Free: its centre is evaluated in closed form from the segment, never stepped.
    Flight(Segment),
    /// Touching something (or about to): stepped by the soft solver in substeps.
    Contact,
}

/// A rigid body with an analytic collider.
#[derive(Clone, Debug, PartialEq)]
pub struct RigidBody {
    /// What it collides as.
    pub shape: Shape,
    /// Whether it moves.
    pub kind: Kind,
    /// Kilograms; infinite mass is `kind == Static`.
    pub mass: f64,
    /// Principal moments of inertia, kg m².
    pub inertia: [f64; 3],
    /// Coulomb friction of its surface, dimensionless, 0 to 5.
    pub friction: f64,
    /// Restitution of its surface, dimensionless, 0 to 1.
    pub restitution: f64,
    /// Position of the centre of mass, metres, world frame.
    pub x: Vec3,
    /// Attitude: principal frame to world frame, unit.
    pub q: Quat,
    /// Velocity of the centre, m s⁻¹, world frame.
    pub v: Vec3,
    /// Angular velocity, rad s⁻¹, world frame.
    pub w: Vec3,
    /// Flight or contact.
    pub state: State,
}

/// The least spread of the principal moments for which a turn is not the closed form: below it the
/// body is isotropic (a sphere, a cube) and turns at a constant spin exactly.
const ISOTROPIC: f64 = 1.0e-12;

impl RigidBody {
    /// A solid sphere of `mass` and `radius` at `x`, at rest, in flight.
    #[must_use]
    pub fn sphere(mass: f64, radius: f64, x: Vec3) -> Self {
        let i = 0.4 * mass * radius * radius;
        Self::new(Shape::Sphere { radius }, mass, [i, i, i], x)
    }

    /// A solid cuboid of `mass` and half extents `half` at `x`, at rest, in flight; its inertia is
    /// the closed form `m (b² + c²)/3` about each axis for half extents `a, b, c`.
    #[must_use]
    pub fn cuboid(mass: f64, half: [f64; 3], x: Vec3) -> Self {
        let m3 = mass / 3.0;
        let inertia = [
            m3 * (half[1] * half[1] + half[2] * half[2]),
            m3 * (half[0] * half[0] + half[2] * half[2]),
            m3 * (half[0] * half[0] + half[1] * half[1]),
        ];
        Self::new(Shape::Cuboid { half }, mass, inertia, x)
    }

    /// The floor: the half-space `z ≤ height`, static.
    #[must_use]
    pub fn floor(height: f64) -> Self {
        Self::plane(Vec3::Z, height)
    }

    /// A static half-space `normal · p ≤ offset` (`normal` is normalised).
    #[must_use]
    pub fn plane(normal: Vec3, offset: f64) -> Self {
        let n = normal.normalised();
        let mut b =
            Self::new(Shape::Plane { normal: n, offset }, f64::INFINITY, [f64::INFINITY; 3], n * offset);
        b.kind = Kind::Static;
        b
    }

    fn new(shape: Shape, mass: f64, inertia: [f64; 3], x: Vec3) -> Self {
        let state = State::Flight(Segment { t0: 0.0, x0: x, v0: Vec3::ZERO });
        Self {
            shape,
            kind: Kind::Dynamic,
            mass,
            inertia,
            friction: super::DEFAULT_FRICTION,
            restitution: super::DEFAULT_RESTITUTION,
            x,
            q: Quat { w: 1.0, x: 0.0, y: 0.0, z: 0.0 },
            v: Vec3::ZERO,
            w: Vec3::ZERO,
            state,
        }
    }

    /// The body with velocity `v` (m s⁻¹) and spin `w` (rad s⁻¹, world frame).
    #[must_use]
    pub fn moving(mut self, v: Vec3, w: Vec3) -> Self {
        self.v = v;
        self.w = w;
        self.state = State::Flight(Segment { t0: 0.0, x0: self.x, v0: v });
        self
    }

    /// The body turned to `q` (normalised here).
    #[must_use]
    pub fn turned(mut self, q: Quat) -> Self {
        self.q = q.normalised();
        self
    }

    /// The body with its surface's friction and restitution.
    #[must_use]
    pub const fn with_surface(mut self, friction: f64, restitution: f64) -> Self {
        self.friction = friction;
        self.restitution = restitution;
        self
    }

    /// The body made static: it never moves.
    #[must_use]
    pub const fn fixed(mut self) -> Self {
        self.kind = Kind::Static;
        self
    }

    /// Whether the body is dynamic and in flight (closed form).
    #[must_use]
    pub fn is_flight(&self) -> bool {
        self.kind == Kind::Dynamic && matches!(self.state, State::Flight(_))
    }

    /// Whether the body is dynamic and in contact (stepped).
    #[must_use]
    pub fn is_contact(&self) -> bool {
        self.kind == Kind::Dynamic && matches!(self.state, State::Contact)
    }

    /// `1/m`, zero for a static body.
    #[must_use]
    pub fn inv_mass(&self) -> f64 {
        if self.kind == Kind::Static { 0.0 } else { 1.0 / self.mass }
    }

    /// Whether the three principal moments are equal to rounding: a turn at constant spin is then
    /// exact and torque-free spin is constant.
    #[must_use]
    pub fn is_isotropic(&self) -> bool {
        let [a, b, c] = self.inertia;
        let big = a.max(b).max(c);
        big - a.min(b).min(c) <= ISOTROPIC * big
    }

    /// The inverse inertia in the world frame, `R diag(1/I) Rᵀ`, rows first. Zero for a static
    /// body.
    #[must_use]
    pub fn inv_inertia_world(&self) -> [[f64; 3]; 3] {
        if self.kind == Kind::Static {
            return [[0.0; 3]; 3];
        }
        let r = self.q.to_matrix();
        let inv = [1.0 / self.inertia[0], 1.0 / self.inertia[1], 1.0 / self.inertia[2]];
        let mut m = [[0.0; 3]; 3];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, e) in row.iter_mut().enumerate() {
                *e = r[i][0] * inv[0] * r[j][0] + r[i][1] * inv[1] * r[j][1] + r[i][2] * inv[2] * r[j][2];
            }
        }
        m
    }

    /// An upper bound on the spin speed `|ω|` at any later instant of a torque-free turn, rad/s.
    /// A body whose principal moments differ does not keep `|ω|` (the intermediate-axis flip takes
    /// it from `|L|/I_mid` towards `|L|/I_min`), but it keeps `|L|`, and `|ω| ≤ |L|/I_min` always.
    /// An isotropic body keeps `|ω|` itself.
    #[must_use]
    pub fn spin_bound(&self) -> f64 {
        if self.kind == Kind::Static {
            return 0.0;
        }
        if self.is_isotropic() {
            return self.w.length();
        }
        let wb = self.q.rotate_inverse(self.w);
        let l = Vec3::new(self.inertia[0] * wb.x, self.inertia[1] * wb.y, self.inertia[2] * wb.z).length();
        l / self.inertia[0].min(self.inertia[1]).min(self.inertia[2])
    }

    /// Linear momentum `m v`, kg m s⁻¹.
    #[must_use]
    pub fn momentum(&self) -> Vec3 {
        self.v * self.mass
    }

    /// Angular momentum about the world's origin: `m x × v + R I Rᵀ ω`, kg m² s⁻¹.
    #[must_use]
    pub fn angular_momentum(&self) -> Vec3 {
        let wb = self.q.rotate_inverse(self.w);
        let lb = Vec3::new(self.inertia[0] * wb.x, self.inertia[1] * wb.y, self.inertia[2] * wb.z);
        self.x.cross(self.v) * self.mass + self.q.rotate(lb)
    }

    /// Kinetic energy `½ m v² + ½ ω · L`, joules.
    #[must_use]
    pub fn kinetic_energy(&self) -> f64 {
        let wb = self.q.rotate_inverse(self.w);
        0.5 * self.mass * self.v.dot(self.v)
            + 0.5
                * (self.inertia[0] * wb.x * wb.x
                    + self.inertia[1] * wb.y * wb.y
                    + self.inertia[2] * wb.z * wb.z)
    }

    /// The velocity of the body's material point at world position `p`, m s⁻¹.
    #[must_use]
    pub fn point_velocity(&self, p: Vec3) -> Vec3 {
        self.v + self.w.cross(p - self.x)
    }

    /// Turns the body by its spin for `dt` seconds: a closed form for an isotropic body (a
    /// constant spin), S29's Yoshida–Cayley splitting of the free rigid body otherwise (in steps of
    /// at most `max_step`). Leaves `w` as the splitting's, which holds `|L|` to rounding.
    pub fn turn(&mut self, dt: f64, max_step: f64) {
        if self.kind == Kind::Static || dt <= 0.0 || (self.w.x == 0.0 && self.w.y == 0.0 && self.w.z == 0.0) {
            return;
        }
        if self.is_isotropic() {
            self.q = turned_by(self.q, self.w, dt);
        } else {
            let (q, w) = rotor_advance(self.q, self.w, self.inertia, dt, max_step);
            self.q = q;
            self.w = w;
        }
    }

    /// Turns the body for `dt` seconds at the **mean spin** `w_mean` of the substep when it is
    /// isotropic (the closed form), so that a spin changing steadily (a rolling ball's friction)
    /// gives the right angle to second order; an anisotropic body is turned by the splitting from
    /// its present spin, as [`turn`](Self::turn).
    pub fn turn_at(&mut self, w_mean: Vec3, dt: f64, max_step: f64) {
        if self.kind == Kind::Dynamic && self.is_isotropic() {
            if dt > 0.0 && (w_mean.x != 0.0 || w_mean.y != 0.0 || w_mean.z != 0.0) {
                self.q = turned_by(self.q, w_mean, dt);
            }
        } else {
            self.turn(dt, max_step);
        }
    }

    /// Where the attitude and spin would be `dt` seconds from now at the present spin, without
    /// changing the body (the time-of-impact search asks it).
    #[must_use]
    pub fn turned_after(&self, dt: f64, max_step: f64) -> (Quat, Vec3) {
        if self.kind == Kind::Static || dt <= 0.0 || (self.w.x == 0.0 && self.w.y == 0.0 && self.w.z == 0.0) {
            return (self.q, self.w);
        }
        if self.is_isotropic() {
            (turned_by(self.q, self.w, dt), self.w)
        } else {
            rotor_advance(self.q, self.w, self.inertia, dt, max_step)
        }
    }
}

/// `q` turned by the constant spin `w` for `dt` seconds (S29's closed rotation).
fn turned_by(q: Quat, w: Vec3, dt: f64) -> Quat {
    let state = LiveState {
        position: [0.0; 3],
        velocity: [0.0; 3],
        orientation: [q.w, q.x, q.y, q.z],
        spin: w.to_array(),
    };
    closed_rotation(&state, dt)
}

/// The torque-free rotation of a body with principal moments `inertia`, by S29's rotor.
fn rotor_advance(q: Quat, w: Vec3, inertia: [f64; 3], dt: f64, max_step: f64) -> (Quat, Vec3) {
    let state = LiveState {
        position: [0.0; 3],
        velocity: [0.0; 3],
        orientation: [q.w, q.x, q.y, q.z],
        spin: w.to_array(),
    };
    let mut live = Live::thrown(Time::from_seconds(0.0), state);
    live.law.inertia = Some(inertia);
    let mut rotor = Rotor::new(&live);
    let mut left = dt;
    while left > 0.0 {
        let step = left.min(max_step);
        rotor.step(step);
        left -= step;
    }
    (rotor.q, Vec3::from_array(rotor.spin()))
}

/// `x₀ + v₀τ + ½gτ²`, written as S29's `flight` writes it (so a free body is its bits): `x₀ + v₀τ`
/// with `+ ½ g τ τ` added, in that order. Returns `(position, velocity)` `τ` seconds on.
#[must_use]
pub fn closed_flight(x0: Vec3, v0: Vec3, g: Vec3, tau: f64) -> (Vec3, Vec3) {
    // A component with no gravity is `x₀ + v₀τ` alone, as S29 writes the horizontal ones.
    let lin = |x: f64, v: f64, a: f64| if a == 0.0 { x + v * tau } else { x + v * tau + 0.5 * a * tau * tau };
    let p = Vec3::new(lin(x0.x, v0.x, g.x), lin(x0.y, v0.y, g.y), lin(x0.z, v0.z, g.z));
    let v = Vec3::new(v0.x + g.x * tau, v0.y + g.y * tau, v0.z + g.z * tau);
    (p, v)
}
