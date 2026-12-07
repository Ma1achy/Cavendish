//! The wheels and steering rig of a vehicle (TASK-S6-24; `docs/research/vehicles.md` §4.1, §4.3, §7 W1 to W3).
//!
//! Given how far the vehicle's **reference point** (the centre of the rear axle: the kinematic
//! bicycle's reference, §4.1) has run along a lane and how the lane curves, this module says, for
//! each wheel, where its centre is, how far it is **steered** and how far it has **spun**:
//!
//! * a fixed wheel at lateral offset `y` (left positive) rolls over a curve of arc length
//!   `s − y·ψ`, where `s` is the reference's arc length and `ψ` the heading turned since the
//!   start. That is exact for any lane, because the offset curve's speed is `(1 − κ y)` times
//!   the reference's: **no integration, so no drift** (the spin is `(s − y ψ) / r_eff`);
//! * a front wheel at `(L, y)` from the rear axle goes at `v·(1 − κ y, L κ)`: it is steered by
//!   `atan2(L κ, 1 − κ y)` and rolls over `∫ √((1 − κ y)² + L² κ²) ds`, a smooth integral taken
//!   by Gauss–Legendre on each stretch of the lane, to about 1e-15 of its value;
//! * the **Ackermann pair** is this, evaluated at `y = ±t/2`: `cot δ_out − cot δ_in = t / L` holds
//!   exactly, and the *bicycle's* angle is `δ = atan(L κ)` ([`bicycle_steer`]);
//! * the tyres of a **twin** pair share a hub, so they spin together at the rate of the hub's
//!   lateral offset; each tyre's contact then slips by `κ (y_tyre − y_hub)` of the vehicle's speed
//!   ([`WheelState::slip_per_speed`]): the scrub a twin tyre really has, stated, not hidden.
//!
//! **Spin is for the picture, not the read** ([`WheelState::pose_for_read`]): an axisymmetric
//! wheel's density does not change when it turns, so its read must not. An analytic wheel turned
//! about its axle reads the same to about 1e-16, not to the bit; a voxel wheel's lattice turns with
//! it and adds an artefact of `1e-7` rad at 10 cm cells at 3 m (measured, `tests/wheels.rs`). The
//! read pose therefore carries the steer and leaves the spin out; the draw pose carries both.
//!
//! ## Frame and units
//! The vehicle frame of [`super`]: x forward, y left, z up, metres, the origin on the road under
//! the front axle, the rear axle at `x = −wheelbase`. Angles in radians, curvature `κ` in 1/m
//! (positive to the left, so a left turn has `κ > 0`, the left wheels on the inside), arc length
//! in metres. A spin is positive for a wheel rolling forward (a turn about +y).
//!
//! ## What it may depend on
//! `cav-core` (the quaternion) and the parent module's [`VehicleSpec`]. It is pure: no clock, no
//! files. It does not need the part library of TASK-S6-23, only the wheels a spec lists.

use super::{PartShape, VehicleClass, VehicleSpec};
use cav_core::{Quat, Vec3};

/// The 8-point Gauss–Legendre rule on [−1, 1] (positive nodes and weights; the rule is
/// symmetric).
const GL8: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
];

/// The longest stretch one quadrature rule is applied to, metres: at the sharpest curvatures of a
/// road (`κ ≤ 0.1`) the integrand is smooth to many digits over this.
const CHUNK: f64 = 2.0;

/// One piece of a lane's alignment, in the road engineer's words.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Piece {
    /// A straight: curvature 0.
    Straight {
        /// Length, metres.
        length: f64,
    },
    /// A circular arc of constant curvature (positive to the left).
    Arc {
        /// Length, metres.
        length: f64,
        /// Curvature, 1/m.
        curvature: f64,
    },
    /// A clothoid transition: curvature linear in arc length, from `from` to `to`.
    Clothoid {
        /// Length, metres.
        length: f64,
        /// Curvature at the start, 1/m.
        from: f64,
        /// Curvature at the end, 1/m.
        to: f64,
    },
}

impl Piece {
    /// The piece's length, metres.
    #[must_use]
    pub const fn length(&self) -> f64 {
        match *self {
            Self::Straight { length } | Self::Arc { length, .. } | Self::Clothoid { length, .. } => length,
        }
    }

    /// Curvature `u` metres in (`0 ≤ u ≤ length`), 1/m.
    #[must_use]
    pub fn curvature(&self, u: f64) -> f64 {
        match *self {
            Self::Straight { .. } => 0.0,
            Self::Arc { curvature, .. } => curvature,
            Self::Clothoid { length, from, to } => from + (to - from) * u / length,
        }
    }

    /// The heading turned over the first `u` metres: the integral of the curvature, exact (it is a
    /// polynomial of degree two), radians.
    #[must_use]
    pub fn turned(&self, u: f64) -> f64 {
        match *self {
            Self::Straight { .. } => 0.0,
            Self::Arc { curvature, .. } => curvature * u,
            Self::Clothoid { length, from, to } => from * u + 0.5 * (to - from) * u * u / length,
        }
    }
}

/// A lane's alignment: straights, arcs and clothoids end to end, starting at heading 0, arc length
/// 0. (The road kinematics of TASK-S6-25 builds lanes from the world's roads; this is the shape
/// the rig needs of one: curvature and heading by arc length.)
#[derive(Clone, Debug, PartialEq)]
pub struct Alignment {
    pieces: Vec<Piece>,
    /// Arc length at the start of each piece, then the total.
    starts: Vec<f64>,
}

impl Alignment {
    /// The alignment of `pieces`.
    ///
    /// # Errors
    /// In words: no pieces, or a piece whose length or curvature is not finite or whose length is
    /// not positive.
    pub fn new(pieces: Vec<Piece>) -> Result<Self, String> {
        if pieces.is_empty() {
            return Err("an alignment needs at least one piece".into());
        }
        let mut starts = vec![0.0];
        for (i, p) in pieces.iter().enumerate() {
            let numbers = match *p {
                Piece::Straight { length } => [length, 0.0, 0.0],
                Piece::Arc { length, curvature } => [length, curvature, 0.0],
                Piece::Clothoid { length, from, to } => [length, from, to],
            };
            if !numbers.iter().all(|n| n.is_finite()) || p.length() <= 0.0 {
                return Err(format!("piece {i}: its length must be positive and its numbers finite: {p:?}"));
            }
            starts.push(starts[i] + p.length());
        }
        Ok(Self { pieces, starts })
    }

    /// The whole length, metres.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.starts[self.starts.len() - 1]
    }

    /// The arc lengths at which one piece ends and the next begins, metres: where the curvature's
    /// derivative jumps (and for an arc against a straight, the curvature itself).
    #[must_use]
    pub fn joints(&self) -> &[f64] {
        &self.starts[1..self.starts.len() - 1]
    }

    /// The pieces.
    #[must_use]
    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// The piece that `s` is in, and how far into it (`s` is clamped to the lane).
    fn locate(&self, s: f64) -> (usize, f64) {
        let s = s.clamp(0.0, self.length());
        let i = self.starts[1..].partition_point(|&e| e < s).min(self.pieces.len() - 1);
        (i, s - self.starts[i])
    }

    /// Curvature at arc length `s`, 1/m (positive to the left).
    #[must_use]
    pub fn curvature(&self, s: f64) -> f64 {
        let (i, u) = self.locate(s);
        self.pieces[i].curvature(u)
    }

    /// The heading turned since the start of the lane at arc length `s`, radians: exact.
    #[must_use]
    pub fn turned(&self, s: f64) -> f64 {
        let (i, u) = self.locate(s);
        let before: f64 = self.pieces[..i].iter().map(|p| p.turned(p.length())).sum();
        before + self.pieces[i].turned(u)
    }

    /// `∫₀ˢ f(κ(u)) du` by Gauss–Legendre on stretches of [`CHUNK`] metres from the start of each
    /// piece (the last stretch of a piece is the remainder), so two nearby `s` share every whole
    /// stretch, bit for bit, and a difference of two integrals is not blurred by quadrature noise.
    #[must_use]
    pub fn integrate(&self, s: f64, f: impl Fn(f64) -> f64) -> f64 {
        let (last, u_last) = self.locate(s);
        let mut total = 0.0;
        for (i, piece) in self.pieces.iter().enumerate().take(last + 1) {
            let end = if i == last { u_last } else { piece.length() };
            total += Self::over(piece, 0.0, end, &f);
        }
        total
    }

    /// `∫ f(κ(u)) du` over `[u0, u1]` metres into `piece`, on the grid of whole [`CHUNK`]s.
    fn over(piece: &Piece, u0: f64, u1: f64, f: &impl Fn(f64) -> f64) -> f64 {
        let mut total = 0.0;
        let mut a = u0;
        while a < u1 {
            let b = (((a / CHUNK).floor() + 1.0) * CHUNK).min(u1);
            let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
            let mut sum = 0.0;
            for &(x, w) in &GL8 {
                sum += w * (f(piece.curvature(mid + half * x)) + f(piece.curvature(mid - half * x)));
            }
            total += sum * half;
            a = b;
        }
        total
    }

    /// The vector from the reference's position at arc length `a` to its position at `b`, metres,
    /// in the lane's own frame (heading 0 along +x at the start), by Gauss–Legendre on the heading
    /// over the stretch `[a, b]` only. This is the geometry the tests measure a wheel's speed
    /// against, independently of the rig's own formulas.
    #[must_use]
    pub fn displacement(&self, a: f64, b: f64) -> [f64; 2] {
        let (a, b) = (a.clamp(0.0, self.length()), b.clamp(0.0, self.length()));
        if b < a {
            let back = self.displacement(b, a);
            return [-back[0], -back[1]];
        }
        let (mut dx, mut dy) = (0.0, 0.0);
        let mut psi0 = 0.0;
        for (i, piece) in self.pieces.iter().enumerate() {
            let (start, end) = (self.starts[i], self.starts[i + 1]);
            let (lo, hi) = (a.max(start), b.min(end));
            if hi > lo {
                let n = ((hi - lo) / CHUNK).ceil().max(1.0);
                let h = (hi - lo) / n;
                for c in 0..n as usize {
                    let (u0, u1) = (lo - start + c as f64 * h, lo - start + (c + 1) as f64 * h);
                    let (mid, half) = (0.5 * (u0 + u1), 0.5 * (u1 - u0));
                    for &(node, w) in &GL8 {
                        for sign in [-1.0, 1.0] {
                            let psi = psi0 + piece.turned(mid + sign * half * node);
                            dx += w * half * psi.cos();
                            dy += w * half * psi.sin();
                        }
                    }
                }
            }
            psi0 += piece.turned(piece.length());
        }
        [dx, dy]
    }

    /// The position of the reference at arc length `s`, metres, in the lane's own frame: the
    /// displacement from the start.
    #[must_use]
    pub fn position(&self, s: f64) -> [f64; 2] {
        self.displacement(0.0, s)
    }
}

/// The bicycle model's steer angle for a path of curvature `κ` (1/m) and a wheelbase `L` (m):
/// `δ = atan(L κ)` (radians, positive to the left).
#[must_use]
pub fn bicycle_steer(wheelbase: f64, curvature: f64) -> f64 {
    (wheelbase * curvature).atan()
}

/// The Ackermann pair for a vehicle whose rear axle's centre follows curvature `κ`: the steer
/// angles `(inner, outer)` of the two front wheels at `y = ±track/2`, radians, the inner one
/// being the wheel on the side the vehicle turns to. They satisfy
/// `cot δ_out − cot δ_in = track / wheelbase` exactly. For `κ < 0` (a right turn) the angles are
/// negative.
///
/// # Errors
/// In words, when the inner wheel would be on or past the turning centre (`|κ| · track / 2 ≥ 1`).
pub fn ackermann(wheelbase: f64, track: f64, curvature: f64) -> Result<(f64, f64), String> {
    let half = 0.5 * track;
    if curvature.abs() * half >= 1.0 {
        return Err(format!(
            "a turning radius of {:.3} m puts the inner front wheel on the turning centre (half track {half} m)",
            1.0 / curvature.abs()
        ));
    }
    let (inner_y, outer_y) = (half.copysign(curvature), -half.copysign(curvature));
    let angle = |y: f64| (wheelbase * curvature).atan2(1.0 - curvature * y);
    Ok((angle(inner_y), angle(outer_y)))
}

/// One wheel of a rig.
#[derive(Clone, Debug, PartialEq)]
pub struct Wheel {
    /// Its name, as the spec's part ("wheel 0", "lorry wheel 1L0").
    pub name: String,
    /// Where the tyre's centre is, vehicle frame (x forward from the front axle, y left), metres.
    pub x: f64,
    /// See `x`.
    pub y: f64,
    /// The lateral position of the **hub** the tyre turns on, metres: equal to `y` for a single
    /// tyre, the middle of the pair for a twin.
    pub hub_y: f64,
    /// Height of the wheel's centre above the road, metres.
    pub z: f64,
    /// The effective rolling radius `r_eff`, metres: the spec's wheel radius.
    pub radius: f64,
    /// Whether it is on the steered axle.
    pub steered: bool,
}

/// Where a wheel is and how it is turned at one place along the lane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelState {
    /// The wheel's index in [`Rig::wheels`].
    pub index: usize,
    /// The centre of the wheel, vehicle frame, metres.
    pub centre: [f64; 3],
    /// The steer about the vertical, radians, positive to the left (0 for a fixed wheel).
    pub steer: f64,
    /// The spin about the axle since the start of the lane, radians, positive rolling forward:
    /// the arc length rolled over divided by `r_eff`.
    pub spin: f64,
    /// The spin rate divided by the vehicle's speed, radians per metre: `ω = v ·` this. Rolling
    /// without slip, the wheel centre's speed along its own plane equals `ω r_eff`.
    pub rate_per_speed: f64,
    /// How much faster the tyre's tread runs than the wheel's centre goes, along the tyre's
    /// rolling direction, divided by the vehicle's speed (metres per metre): the scrub. It is 0 for
    /// a single tyre and `κ (y_tyre − y_hub)` for a tyre of a twin pair (the contact point's
    /// velocity is minus this).
    pub slip_per_speed: f64,
}

impl WheelState {
    /// The wheel's orientation for the **picture**: the steer about z, then the spin about the
    /// axle (+y): `Rz(steer) · Ry(spin)`, body frame to vehicle frame.
    #[must_use]
    pub fn pose_for_draw(&self) -> Quat {
        Quat::from_axis_angle(Vec3::Z, self.steer).mul(Quat::from_axis_angle(Vec3::Y, self.spin))
    }

    /// The wheel's orientation for the **read**: the steer alone. An axisymmetric wheel's density
    /// is unchanged by its spin, so the read must not see it; leaving it out is what makes that
    /// true to the bit (see the module's note).
    #[must_use]
    pub fn pose_for_read(&self) -> Quat {
        Quat::from_axis_angle(Vec3::Z, self.steer)
    }
}

/// The wheels of a vehicle and how to move them.
#[derive(Clone, Debug, PartialEq)]
pub struct Rig {
    /// Front axle to the reference (the kinematic rear axle), metres.
    pub wheelbase: f64,
    /// The wheels, as the spec lists them.
    pub wheels: Vec<Wheel>,
}

impl Rig {
    /// A rig of `wheels`; `wheelbase` is the front axle's distance to the reference point.
    ///
    /// # Errors
    /// In words: a wheelbase or radius that is not positive and finite, or no wheel.
    pub fn new(wheelbase: f64, wheels: Vec<Wheel>) -> Result<Self, String> {
        if !(wheelbase.is_finite() && wheelbase > 0.0) {
            return Err(format!("wheelbase {wheelbase} m must be positive"));
        }
        if wheels.is_empty() {
            return Err("a rig needs at least one wheel".into());
        }
        for w in &wheels {
            if !(w.radius.is_finite() && w.radius > 0.0) {
                return Err(format!("wheel `{}`: radius {} m must be positive", w.name, w.radius));
            }
            if ![w.x, w.y, w.hub_y, w.z].iter().all(|v| v.is_finite()) {
                return Err(format!("wheel `{}`: a position is not a finite number", w.name));
            }
        }
        Ok(Self { wheelbase, wheels })
    }

    /// The rig of a spec's wheel parts. The wheels on the front axle (`x` within a tenth of the
    /// wheelbase of the origin) are steered; the reference is the rear axle at `−wheelbase`; a pair
    /// of tyres on the same side of one axle (a lorry's twins) share a hub at their middle.
    /// **A semi-trailer's wheels are left out** (parts named `trailer …`): they follow the trailer's
    /// own heading, which the hitch angle of TASK-S6-25 supplies; build theirs with [`Self::new`].
    ///
    /// # Errors
    /// In words, from [`Self::new`], or when the spec has no wheel.
    pub fn from_spec(spec: &VehicleSpec) -> Result<Self, String> {
        let mut wheels: Vec<Wheel> = Vec::new();
        for part in &spec.parts {
            let PartShape::Wheel { centre, radius, .. } = part.shape else { continue };
            if spec.class == VehicleClass::ArticulatedLorry && part.name.starts_with("trailer") {
                continue;
            }
            wheels.push(Wheel {
                name: part.name.clone(),
                x: centre[0],
                y: centre[1],
                hub_y: centre[1],
                z: centre[2],
                radius,
                steered: centre[0].abs() < 0.1 * spec.wheelbase,
            });
        }
        // Twin tyres: the same axle, the same side: the hub is their middle.
        let snapshot = wheels.clone();
        for w in &mut wheels {
            let mates: Vec<f64> = snapshot
                .iter()
                .filter(|o| (o.x - w.x).abs() < 1e-9 && o.y * w.y > 0.0)
                .map(|o| o.y)
                .collect();
            if !mates.is_empty() {
                w.hub_y = mates.iter().sum::<f64>() / mates.len() as f64;
            }
        }
        Self::new(spec.wheelbase, wheels)
    }

    /// Every wheel's state after the reference has run `s` metres of `lane`.
    ///
    /// # Errors
    /// In words: a wheel that the lane's curvature would put on or inside the turning centre
    /// (`κ y ≥ 1`: it would roll backwards), which is a lane too tight for the vehicle.
    pub fn at(&self, lane: &Alignment, s: f64) -> Result<Vec<WheelState>, String> {
        let kappa = lane.curvature(s);
        let turned = lane.turned(s);
        let mut out = Vec::with_capacity(self.wheels.len());
        for (index, w) in self.wheels.iter().enumerate() {
            let forward = |y: f64, name: &str| {
                let f = 1.0 - kappa * y;
                if f <= 0.0 {
                    return Err(format!(
                        "wheel `{name}` at y = {y} m is on or inside the turning centre (κ = {kappa} 1/m)"
                    ));
                }
                Ok(f)
            };
            let hub = forward(w.hub_y, &w.name)?;
            let (steer, rolled, rate) = if w.steered {
                // Its own offset sets its steer (an Ackermann pair is two wheels at ±t/2).
                let l = self.wheelbase + w.x;
                let speed = |k: f64| ((1.0 - k * w.hub_y).powi(2) + (l * k).powi(2)).sqrt();
                ((l * kappa).atan2(hub), lane.integrate(s, speed), speed(kappa))
            } else {
                (0.0, s - w.hub_y * turned, hub)
            };
            out.push(WheelState {
                index,
                centre: [w.x, w.y, w.z],
                steer,
                spin: rolled / w.radius,
                rate_per_speed: rate / w.radius,
                slip_per_speed: kappa * (w.y - w.hub_y),
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
