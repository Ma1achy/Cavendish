//! The integrators of live motion: classical RK4 for the translation of a system of bodies, and
//! the fourth-order Yoshida composition of the Strang splitting of the free rigid body with Cayley
//! rotations for the rotation.
//!
//! Only `+ − × ÷ √`, in a fixed order, no `mul_add`: the same bits on every machine and thread
//! count (`docs/research/rigid-bodies.md` §4). A source check in `tests.rs` holds the rule.

use super::{Drag, Force, Live, Spring, SpringEnd, total};
use cav_core::{Quat, Vec3};

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// One body of a translating system: its law, mass and where its springs go.
#[derive(Clone, Debug)]
pub struct Member {
    /// Kilograms.
    pub mass: f64,
    /// Whether gravity pulls it.
    pub gravity: bool,
    /// Its drag.
    pub drag: Option<Drag>,
    /// Its springs, with a far end that is a member's index in the group, or a point.
    pub springs: Vec<(Spring, End)>,
    /// Its forces, N.
    pub forces: Vec<Force>,
    /// Where it starts: position, velocity.
    pub start: (V3, V3),
}

/// A spring's far end inside a group.
#[derive(Clone, Copy, Debug)]
pub enum End {
    /// A fixed point.
    Point(V3),
    /// Member `k` of the group.
    Member(usize),
    /// A partner that is not here: no pull.
    Nothing,
}

impl Member {
    /// A member made from a live body's law. A spring to another body is `End::Nothing` unless
    /// `resolve` finds the partner's index in the group.
    #[must_use]
    pub fn new(live: &Live, mass: f64, resolve: &dyn Fn(usize) -> Option<usize>) -> Self {
        let springs = live
            .law
            .springs
            .iter()
            .map(|s| {
                let end = match s.to {
                    SpringEnd::Point { position } => End::Point(position),
                    SpringEnd::Body { body } => resolve(body).map_or(End::Nothing, End::Member),
                };
                (*s, end)
            })
            .collect();
        Self {
            mass,
            gravity: live.law.gravity,
            drag: live.law.drag,
            springs,
            forces: live.law.forces.clone(),
            start: (live.state.position, live.state.velocity),
        }
    }
}

/// A system of translating bodies, stepped together by RK4: the state of every member at one
/// instant.
#[derive(Clone, Debug)]
pub struct Group {
    members: Vec<Member>,
    gravity: f64,
    /// Positions of the members.
    pub x: Vec<V3>,
    /// Velocities of the members.
    pub v: Vec<V3>,
    /// Seconds since the spawn.
    pub tau: f64,
    /// The applied forces at `tau`.
    now: Vec<V3>,
    stages: Stages,
}

impl Group {
    /// The group at its spawn.
    #[must_use]
    pub fn new(members: Vec<Member>, gravity: f64) -> Self {
        let x = members.iter().map(|m| m.start.0).collect();
        let v = members.iter().map(|m| m.start.1).collect();
        let now = members.iter().map(|m| total(&m.forces, 0.0)).collect();
        Self { members, gravity, x, v, tau: 0.0, now, stages: Stages::default() }
    }

    /// How many members.
    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// The forces the members' time functions give at `tau`, N.
    fn applied(&self, tau: f64, out: &mut Vec<V3>) {
        out.clear();
        out.extend(self.members.iter().map(|m| total(&m.forces, tau)));
    }

    /// The acceleration of every member in the state `(x, v)` under the applied forces
    /// `applied` (N, the members' [`Force`]s at the instant), m/s².
    fn accelerations(&self, applied: &[V3], x: &[V3], v: &[V3], out: &mut [V3]) {
        for (i, member) in self.members.iter().enumerate() {
            let mut force = [0.0; 3];
            if let Some(drag) = member.drag {
                let k = match drag {
                    Drag::Linear { b } => b,
                    Drag::Quadratic { c } => c * dot(v[i], v[i]).sqrt(),
                };
                for d in 0..3 {
                    force[d] -= k * v[i][d];
                }
            }
            for (spring, end) in &member.springs {
                let (anchor, anchor_v) = match *end {
                    End::Point(p) => (p, [0.0; 3]),
                    End::Member(k) => (x[k], v[k]),
                    End::Nothing => continue,
                };
                let d = [x[i][0] - anchor[0], x[i][1] - anchor[1], x[i][2] - anchor[2]];
                let length = dot(d, d).sqrt();
                if length == 0.0 {
                    continue;
                }
                let n = [d[0] / length, d[1] / length, d[2] / length];
                let rel = [v[i][0] - anchor_v[0], v[i][1] - anchor_v[1], v[i][2] - anchor_v[2]];
                let pull = spring.stiffness * (length - spring.rest) + spring.damping * dot(rel, n);
                for d in 0..3 {
                    force[d] -= pull * n[d];
                }
            }
            let mut a = [0.0; 3];
            if member.mass.is_finite() && member.mass > 0.0 {
                for d in 0..3 {
                    a[d] = (force[d] + applied[i][d]) / member.mass;
                }
            }
            if member.gravity {
                a[2] += -self.gravity;
            }
            out[i] = a;
        }
    }

    /// The acceleration of every member now.
    #[must_use]
    pub fn acceleration_now(&self) -> Vec<V3> {
        let mut a = vec![[0.0; 3]; self.members.len()];
        self.accelerations(&self.now, &self.x, &self.v, &mut a);
        a
    }

    /// One RK4 step of `h` seconds. The stages live in buffers the group keeps, so a step
    /// allocates nothing.
    pub fn step(&mut self, h: f64) {
        self.advance(h, self.tau + h);
    }

    /// One RK4 step from the group's current time to `next_tau` seconds (for sub-stepping up to an
    /// interior keyframe knot or the end of a grid step without rounding drift in `tau`).
    pub fn step_to(&mut self, next_tau: f64) {
        let h = next_tau - self.tau;
        if h > 0.0 {
            self.advance(h, next_tau);
        }
    }

    fn advance(&mut self, h: f64, next_tau: f64) {
        let n = self.members.len();
        let (tau, half) = (self.tau, 0.5 * h);
        let mut st = std::mem::take(&mut self.stages);
        st.ensure(n);
        // The time functions at the three instants of the step, the first known from the last
        // step's end: two evaluations a step, not four.
        let mut middle = std::mem::take(&mut st.middle);
        self.applied(tau + half, &mut middle);
        let mut end = std::mem::take(&mut st.end);
        self.applied(next_tau, &mut end);
        self.accelerations(&self.now, &self.x, &self.v, &mut st.a1);
        for i in 0..n {
            for d in 0..3 {
                st.x2[i][d] = self.x[i][d] + self.v[i][d] * half;
                st.v2[i][d] = self.v[i][d] + st.a1[i][d] * half;
            }
        }
        self.accelerations(&middle, &st.x2, &st.v2, &mut st.a2);
        for i in 0..n {
            for d in 0..3 {
                st.x3[i][d] = self.x[i][d] + st.v2[i][d] * half;
                st.v3[i][d] = self.v[i][d] + st.a2[i][d] * half;
            }
        }
        self.accelerations(&middle, &st.x3, &st.v3, &mut st.a3);
        for i in 0..n {
            for d in 0..3 {
                st.x4[i][d] = self.x[i][d] + st.v3[i][d] * h;
                st.v4[i][d] = self.v[i][d] + st.a3[i][d] * h;
            }
        }
        self.accelerations(&end, &st.x4, &st.v4, &mut st.a4);
        let sixth = h / 6.0;
        for i in 0..n {
            for d in 0..3 {
                // k1 + 2 (k2 + k3) + k4, in this order.
                let dx = self.v[i][d] + (st.v2[i][d] + st.v3[i][d]) * 2.0 + st.v4[i][d];
                let dv = st.a1[i][d] + (st.a2[i][d] + st.a3[i][d]) * 2.0 + st.a4[i][d];
                self.x[i][d] += dx * sixth;
                self.v[i][d] += dv * sixth;
            }
        }
        // The next step's first instant is this one's last.
        std::mem::swap(&mut self.now, &mut end);
        st.middle = middle;
        st.end = end;
        self.stages = st;
        self.tau = next_tau;
    }
}

/// The buffers of one RK4 step: the states and accelerations of the four stages.
#[derive(Clone, Debug, Default)]
struct Stages {
    x2: Vec<V3>,
    v2: Vec<V3>,
    x3: Vec<V3>,
    v3: Vec<V3>,
    x4: Vec<V3>,
    v4: Vec<V3>,
    a1: Vec<V3>,
    a2: Vec<V3>,
    a3: Vec<V3>,
    a4: Vec<V3>,
    middle: Vec<V3>,
    end: Vec<V3>,
}

impl Stages {
    fn ensure(&mut self, n: usize) {
        for buffer in [
            &mut self.x2,
            &mut self.v2,
            &mut self.x3,
            &mut self.v3,
            &mut self.x4,
            &mut self.v4,
            &mut self.a1,
            &mut self.a2,
            &mut self.a3,
            &mut self.a4,
        ] {
            buffer.resize(n, [0.0; 3]);
        }
    }
}

/// The first Yoshida weight, `1 / (2 − 2^{1/3})`, correct to `f64` (40-digit value in B10's note).
const W1: f64 = 1.3512071919596575;
/// The middle Yoshida weight, `−2^{1/3} / (2 − 2^{1/3})`: negative, and `2·W1 + W0 = 1`.
const W0: f64 = -1.7024143839193153;

/// The rotation of one body: the **fourth-order Yoshida composition** of the Strang splitting of
/// the free rigid body (Dullweber, Leimkuhler and McLachlan 1997, Eq. 7: rotations about the
/// body's axes 1, 2, 3, 2, 1 by half, half, whole, half, half of the step's turn), each rotation
/// by the **Cayley** form (`docs/research/rigid-bodies.md` §1.1, B9: no sine or cosine, orthogonal
/// in exact arithmetic), with the torque as half kicks of the body's angular momentum between
/// the rotations. The free top agrees with the exact form of van Zon and Schofield (B10) to
/// 3.5e-11 rad over 20 s at h = 1/240; |L| is held to rounding. Only `+ − × ÷ √`.
#[derive(Clone, Debug)]
pub struct Rotor {
    /// Body frame to world frame, unit.
    pub q: Quat,
    /// The angular momentum in the body's frame, kg m²/s.
    pub pi: V3,
    inertia: V3,
    torques: Vec<Force>,
    /// Whether every torque is smooth over the whole step and its neighbours (a constant or a
    /// periodic law). The composition evaluates the torque before the step's start and after its
    /// end, so a keyframed torque, whose kinks the track steps to, is advanced by the plain
    /// Strang step instead (second order, every kick inside its step).
    smooth: bool,
    /// Seconds since the spawn.
    pub tau: f64,
}

impl Rotor {
    /// The rotor of `live` at its spawn, whose `law.inertia` is `Some`.
    ///
    /// # Panics
    /// When the law has no inertia.
    #[must_use]
    pub fn new(live: &Live) -> Self {
        let inertia = live.law.inertia.expect("a stepped rotation has an inertia");
        let q = live.state.quat();
        let w = q.rotate_inverse(Vec3::from_array(live.state.spin)).to_array();
        let pi = [inertia[0] * w[0], inertia[1] * w[1], inertia[2] * w[2]];
        let smooth = live.law.torques.iter().all(|t| !matches!(t.law, super::TimeFunction::Keyframes { .. }));
        Self { q, pi, inertia, torques: live.law.torques.clone(), smooth, tau: 0.0 }
    }

    /// The angular velocity in the world's frame, rad/s.
    #[must_use]
    pub fn spin(&self) -> V3 {
        let w = [self.pi[0] / self.inertia[0], self.pi[1] / self.inertia[1], self.pi[2] / self.inertia[2]];
        self.q.rotate(Vec3::from_array(w)).to_array()
    }

    /// The angular acceleration in the world's frame, rad/s² (Euler's equations), at the
    /// rotor's own time.
    #[must_use]
    pub fn acceleration(&self) -> V3 {
        let i = self.inertia;
        let w = [self.pi[0] / i[0], self.pi[1] / i[1], self.pi[2] / i[2]];
        let torque = self.q.rotate_inverse(Vec3::from_array(total(&self.torques, self.tau))).to_array();
        let l = cross(w, self.pi);
        let dot_w = [(torque[0] - l[0]) / i[0], (torque[1] - l[1]) / i[1], (torque[2] - l[2]) / i[2]];
        self.q.rotate(Vec3::from_array(dot_w)).to_array()
    }

    fn kick(&mut self, h: f64, tau: f64) {
        let torque = self.q.rotate_inverse(Vec3::from_array(total(&self.torques, tau))).to_array();
        for d in 0..3 {
            self.pi[d] += torque[d] * h;
        }
    }

    /// Turn the body about its axis `axis` by the Cayley rotation of `phi` radians.
    fn turn(&mut self, axis: usize, phi: f64) {
        let u = 0.5 * phi;
        let norm = (1.0 + u * u).sqrt();
        let mut r = Quat { w: 1.0 / norm, x: 0.0, y: 0.0, z: 0.0 };
        let part = u / norm;
        match axis {
            0 => r.x = part,
            1 => r.y = part,
            _ => r.z = part,
        }
        self.q = self.q.mul(r);
        // The body's components of a vector fixed in space turn the other way: R(−φ).
        let (c, s) = ((1.0 - u * u) / (1.0 + u * u), 2.0 * u / (1.0 + u * u));
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        let (pa, pb) = (self.pi[a], self.pi[b]);
        self.pi[a] = c * pa + s * pb;
        self.pi[b] = c * pb - s * pa;
    }

    /// One step of `h` seconds: the Yoshida composition (the Strang step for a keyframed
    /// torque), see [`advance`](Self::advance).
    pub fn step(&mut self, h: f64) {
        self.advance(h, self.tau + h);
    }

    /// One step from the rotor's current time to `next_tau` seconds (for sub-stepping up to an
    /// interior keyframe knot or the end of a grid step).
    pub fn step_to(&mut self, next_tau: f64) {
        let h = next_tau - self.tau;
        if h > 0.0 {
            self.advance(h, next_tau);
        }
    }

    /// The free rotation of the Strang splitting over `h` seconds: rotations about the body's
    /// axes 1, 2, 3, 2, 1 by half, half, whole, half, half of the step's turn (the angle taken
    /// from the momentum at that moment).
    fn free(&mut self, h: f64) {
        for (axis, share) in [(0, 0.5), (1, 0.5), (2, 1.0), (1, 0.5), (0, 0.5)] {
            let phi = h * share * (self.pi[axis] / self.inertia[axis]);
            self.turn(axis, phi);
        }
    }

    /// One step of the plain second-order Strang splitting, `kick(h/2) free(h) kick(h/2)`: the
    /// piece the composition is made of, public as the **control** of the free-top oracle
    /// (`oracle/tests/free_top.rs`), which must fail where [`step`](Self::step) holds, and the
    /// step a keyframed torque is advanced by.
    #[doc(hidden)]
    pub fn step_second_order(&mut self, h: f64) {
        let next = self.tau + h;
        self.strang(h, next);
    }

    fn strang(&mut self, h: f64, next: f64) {
        self.kick(0.5 * h, self.tau);
        self.free(h);
        self.q = self.q.normalised();
        self.kick(0.5 * h, next);
        self.tau = next;
    }

    /// One step: the fourth-order Yoshida composition `S(w₁h) S(w₀h) S(w₁h)` of the Strang step
    /// `S(τ) = kick(τ/2) free(τ) kick(τ/2)` (Yoshida 1990; Hairer, Lubich and Wanner 2006, II.4).
    /// The kick that closes one `S` and the one that opens the next meet at the same instant and
    /// attitude, so they are one kick of the mean of the two half steps, evaluated once; `w₀` is
    /// negative, so the middle of the step runs the free rotation backwards.
    fn advance(&mut self, h: f64, next_tau: f64) {
        if !self.smooth {
            self.strang(h, next_tau);
            return;
        }
        let t0 = self.tau;
        let t1 = t0 + W1 * h;
        let t2 = t1 + W0 * h;
        self.kick(0.5 * W1 * h, t0);
        self.free(W1 * h);
        self.kick(0.5 * (W1 + W0) * h, t1);
        self.free(W0 * h);
        self.kick(0.5 * (W0 + W1) * h, t2);
        self.free(W1 * h);
        self.q = self.q.normalised();
        self.kick(0.5 * W1 * h, next_tau);
        self.tau = next_tau;
    }

    /// The kinetic energy, J.
    #[must_use]
    pub fn energy(&self) -> f64 {
        let i = self.inertia;
        0.5 * (self.pi[0] * self.pi[0] / i[0]
            + self.pi[1] * self.pi[1] / i[1]
            + self.pi[2] * self.pi[2] / i[2])
    }
}
