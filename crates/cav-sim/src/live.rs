//! Live motion (TASK-S6-13; `docs/slices/S29.md` §2 "Live motion"): a body spawned at any time with
//! a position, a velocity, an orientation and a spin, moved on the fly by a law given as data.
//!
//! **What it is.** [`Motion::Live`](crate::Motion::Live) holds a [`Live`]: the instant of the
//! spawn, the state then ([`LiveState`]), the law that moves it ([`Law`]: gravity, drag, springs,
//! forces and torques as [`TimeFunction`]s) and a fixed step. The pose at any later instant is
//! found by the integrators of `docs/research/rigid-bodies.md` §1.1 and recorded in a
//! [`Tracks`], never stepped twice.
//!
//! **How it is integrated** (every one with `+ − × ÷ √` and no `mul_add`, so the bits are the
//! same on every machine and thread count):
//! - gravity alone is a **flight segment**, `x₀ + v₀τ + ½gτ²`, evaluated at the asked instant
//!   ([`flight`]); no stepping and no error but one rounding;
//! - any other law is classical **RK4** at the step, all the bodies a spring joins as one system
//!   in body order ([`integrate::Group`]);
//! - a turning body with an `inertia` or a torque is the fourth-order Yoshida composition of the
//!   Strang splitting of the free rigid body with Cayley rotations, the torque as half kicks
//!   ([`integrate::Rotor`], TASK-S29-05); one without is a constant spin, in closed form
//!   ([`closed_rotation`]).
//!
//! **How the read sees it.** A [`Track`](track) records `(x, v, a, q, ω, α)` at each step's end
//! and the pose between steps is a quintic Hermite in time (C², so a Gauss panel needs no cut at
//! a step). The error is carried in the ledger ([`LiveBound`]): the integration error by step
//! doubling (the track run at `step` and `step/2`, twice their difference at the step's bounding
//! nodes, plus a rounding floor linear in the steps) and the interpolation error (the quintic's
//! distance from the cubic Hermite at the step's middle), each turned into radians by the
//! point-mass bound (below).
//!
//! **The point-mass bound.** A source of mass `m` moved by `δx` changes the potential at a point
//! `r` away by at most `G m δx / r²`; so the radians the flight reads from a live body are
//! wrong by at most `phase_scale · m · δx · Σ w (1/r_l² + 1/r_u²)` over its nodes, with `r` the
//! arm point's distance to the body's bounding sphere and `δx` the position error plus the
//! bounding radius times the rotation error. [`LiveBound`] is that sum as a source, read through
//! the same flight as the body (as the exact body's bound is).
//!
//! **Where it parts from the brief** (recorded in `docs/slices/S29/TASK-S6-13-report.md`): the
//! inertia is a field of the law, not taken from the body's tree; a force or torque's time
//! function is a constant, keyframes or a periodic law (S25 has no expression language to reuse);
//! a track is held whole (to [`MAX_TRACK_STEPS`] a body) rather than windowed with checkpoints;
//! and a spring pulls the body that lists it only (list it on both ends for a pair).
//!
//! Frames: metres, x east, y north, z up, the world's; seconds on the scene's clock; the body's
//! orientation is a unit quaternion `[w, x, y, z]`, body frame to world frame; its spin is in the
//! world frame, radians per second; a torque is in N m, the world frame.

use cav_core::forward::Source;
use cav_core::time::{Time, turns};
use cav_core::trig::sin_cos_turns;
use cav_core::{Pose, Quat, Vec3};

use crate::motion::Motion;
use crate::spec::BodySpec;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub mod integrate;
pub mod track;

#[cfg(test)]
mod tests;

pub use track::{ErrorParts, Tracks};

/// The most live bodies in a scene.
pub const MAX_LIVE_BODIES: usize = 256;
/// The most forces (and, separately, torques, springs) one law may list.
pub const MAX_FORCES: usize = 64;
/// The shortest step, seconds: 2⁻¹⁶.
pub const STEP_MIN: f64 = 1.0 / 65_536.0;
/// The longest step, seconds: 2⁻².
pub const STEP_MAX: f64 = 0.25;
/// The default step, seconds: 2⁻⁸.
pub const STEP_DEFAULT: f64 = 1.0 / 256.0;
/// The most steps one body's track holds, 2²⁰. A scene whose stepped law would need more is
/// refused in words (a coarser step, or a `vanishes`). (The brief said 2²²; this is the memory:
/// a node is 19 numbers and two errors, so 2²⁰ nodes are 176 MB.)
pub const MAX_TRACK_STEPS: usize = 1 << 20;
/// The most bytes all of a scene's live tracks may hold together, 1 GiB: [`MAX_TRACK_STEPS`] a body
/// bounds one body, this bounds the scene (256 bodies at 2²⁰ steps would be 45 GB).
pub const MAX_TRACK_BYTES: usize = 1 << 30;
/// The least principal moment of inertia a stepped rotation may take, kg m².
pub const INERTIA_MIN: f64 = 1.0e-18;

/// How a time function varies: a pure number of one, from 0, or a number from a table or a wave.
///
/// Times are seconds **after the body's spawn** (`τ = t − at`); the value is dimensionless and
/// multiplies the [`Force`]'s vector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum TimeFunction {
    /// Always one.
    Constant,
    /// Straight lines between `[τ, value]` points, held at the first value before the first
    /// point and at the last after it. At most 256 points, `τ` strictly rising.
    Keyframes {
        /// The points: `[seconds after the spawn, value]`.
        #[schemars(length(min = 1, max = 256))]
        points: Vec<Keyframe>,
    },
    /// `cos(2π·frequency·τ + phase)`, its phase reduced exactly ([`cav_core::time::turns`]).
    Periodic {
        /// Hertz.
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        frequency: f64,
        /// Degrees.
        #[schemars(range(min = -3.6e5, max = 3.6e5))]
        #[schemars(extend("x-unit" = "°"))]
        phase: f64,
    },
}

/// One point of a [`TimeFunction::Keyframes`]: `[seconds after the spawn, the value there]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
#[schemars(extend("x-unit" = "s, 1"))]
pub struct Keyframe(pub [f64; 2]);

/// The most points in a [`TimeFunction::Keyframes`].
pub const MAX_KEYFRAMES: usize = 256;

impl TimeFunction {
    /// The value at `tau` seconds after the spawn.
    #[must_use]
    pub fn at(&self, tau: f64) -> f64 {
        match self {
            Self::Constant => 1.0,
            Self::Keyframes { points } => {
                let (Some(first), Some(last)) = (points.first(), points.last()) else { return 0.0 };
                if tau <= first.0[0] {
                    return first.0[1];
                }
                if tau >= last.0[0] {
                    return last.0[1];
                }
                // The first point past `tau`; the one before it starts the segment.
                let next = points.partition_point(|p| p.0[0] <= tau);
                let (a, b) = (points[next - 1].0, points[next].0);
                a[1] + (b[1] - a[1]) * ((tau - a[0]) / (b[0] - a[0]))
            }
            Self::Periodic { frequency, phase } => {
                cav_core::trig::cos_turns(turns(*frequency, Time::from_seconds(tau)) + phase / 360.0)
            }
        }
    }

    /// [`Self::at`] for an instant on the scene's clock, `τ` taken as the time itself: a periodic
    /// law's phase is reduced exactly by [`cav_core::time::turns`], so it keeps every digit at
    /// year 29, where `f64` seconds are 1.2e-7 s apart.
    #[must_use]
    pub fn at_time(&self, t: Time) -> f64 {
        match self {
            Self::Periodic { frequency, phase } => {
                cav_core::trig::cos_turns(turns(*frequency, t) + phase / 360.0)
            }
            _ => self.at(t.seconds()),
        }
    }

    pub(crate) fn validate(&self, at: &str) -> Result<(), String> {
        match self {
            Self::Constant => Ok(()),
            Self::Keyframes { points } => {
                if points.is_empty() || points.len() > MAX_KEYFRAMES {
                    return Err(format!(
                        "{at}.Keyframes.points: {} points; from 1 to {MAX_KEYFRAMES}",
                        points.len()
                    ));
                }
                for (k, p) in points.iter().map(|p| p.0).enumerate() {
                    if !p[0].is_finite() || !p[1].is_finite() || p[1].abs() > 1.0e12 {
                        return Err(format!(
                            "{at}.Keyframes.points[{k}]: {p:?} must be finite (value within ±1e12)"
                        ));
                    }
                    if k > 0 && p[0] <= points[k - 1].0[0] {
                        return Err(format!(
                            "{at}.Keyframes.points[{k}]: its time must be later than the one before"
                        ));
                    }
                }
                Ok(())
            }
            Self::Periodic { frequency, phase } => {
                if !(frequency.is_finite() && (0.0..=1.0e3).contains(frequency)) {
                    return Err(format!("{at}.Periodic.frequency: {frequency} must be from 0 to 1000 Hz"));
                }
                if !(phase.is_finite() && phase.abs() <= 3.6e5) {
                    return Err(format!("{at}.Periodic.phase: {phase} must be within ±360000°"));
                }
                Ok(())
            }
        }
    }
}

/// A force (N) or a torque (N m) as data: a vector in the world's frame times a time function.
/// It acts at the centre of the body, so a force makes no torque.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Force {
    /// The vector at a time-function value of one: newtons for a force, newton metres for a
    /// torque, the world's frame (east, north, up).
    #[schemars(extend("x-unit" = "N"))]
    pub vector: [f64; 3],
    /// How it varies after the spawn; always one if absent.
    #[serde(default = "constant")]
    pub law: TimeFunction,
}

fn constant() -> TimeFunction {
    TimeFunction::Constant
}

/// The sum of `forces` at `tau` seconds after the spawn, in the order listed.
#[must_use]
pub fn total(forces: &[Force], tau: f64) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for force in forces {
        let s = force.law.at(tau);
        sum[0] += force.vector[0] * s;
        sum[1] += force.vector[1] * s;
        sum[2] += force.vector[2] * s;
    }
    sum
}

/// Drag, opposing the velocity.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum Drag {
    /// `−b·v`.
    Linear {
        /// Newton seconds per metre.
        #[schemars(range(min = 0.0, max = 1.0e9))]
        #[schemars(extend("x-unit" = "N s/m"))]
        b: f64,
    },
    /// `−c·|v|·v`.
    Quadratic {
        /// Newton seconds squared per metre squared.
        #[schemars(range(min = 0.0, max = 1.0e9))]
        #[schemars(extend("x-unit" = "N s²/m²"))]
        c: f64,
    },
}

/// What a spring's far end is fixed to.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum SpringEnd {
    /// A point of the world, at rest.
    Point {
        /// Metres, the world's frame.
        #[schemars(extend("x-unit" = "m"))]
        position: [f64; 3],
    },
    /// The centre of another live body of the scene (its index in `bodies`), which must spawn at
    /// the same instant and step at the same step.
    Body {
        /// The body's index.
        body: usize,
    },
}

/// A spring from the body's centre to a point or to another live body's centre. It pulls the body
/// that lists it only: list one on both bodies for a pair.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Spring {
    /// The far end.
    pub to: SpringEnd,
    /// Newtons per metre.
    #[schemars(range(min = 0.0, max = 1.0e9))]
    #[schemars(extend("x-unit" = "N/m"))]
    pub stiffness: f64,
    /// The length at which it pulls nothing, metres.
    #[serde(default)]
    #[schemars(range(min = 0.0, max = 1.0e6))]
    #[schemars(extend("x-unit" = "m"))]
    pub rest: f64,
    /// Damping along the spring, newton seconds per metre.
    #[serde(default)]
    #[schemars(range(min = 0.0, max = 1.0e9))]
    #[schemars(extend("x-unit" = "N s/m"))]
    pub damping: f64,
}

/// The law that moves a live body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Law {
    /// Whether the site's gravity pulls it (down, the instrument's `gravity`). On by default.
    #[serde(default = "yes")]
    pub gravity: bool,
    /// Drag, or none (the default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drag: Option<Drag>,
    /// Springs, at most 64.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub springs: Vec<Spring>,
    /// Forces, N, the world's frame; at most 64.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forces: Vec<Force>,
    /// Torques, N m, the world's frame; at most 64. They need an `inertia`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub torques: Vec<Force>,
    /// The principal moments of inertia about the body's own axes, kg m² (x, y, z of the body's
    /// frame); none (the default) for a body that turns at a constant spin and takes no torque.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "kg m²"))]
    pub inertia: Option<[f64; 3]>,
}

fn yes() -> bool {
    true
}

impl Default for Law {
    fn default() -> Self {
        Self {
            gravity: true,
            drag: None,
            springs: Vec::new(),
            forces: Vec::new(),
            torques: Vec::new(),
            inertia: None,
        }
    }
}

/// The state of a live body when it is spawned.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LiveState {
    /// Where its centre is, metres, the world's frame.
    #[schemars(extend("x-unit" = "m"))]
    pub position: [f64; 3],
    /// How fast it moves, metres per second, the world's frame; at rest by default.
    #[serde(default)]
    #[schemars(extend("x-unit" = "m/s"))]
    pub velocity: [f64; 3],
    /// How it is turned, a quaternion `[w, x, y, z]` taking the body's frame to the world's; it
    /// is normalised when used. No turn by default.
    #[serde(default = "no_turn")]
    #[schemars(extend("x-unit" = "1"))]
    pub orientation: [f64; 4],
    /// How fast it turns, radians per second about the world's axes; not at all by default.
    #[serde(default)]
    #[schemars(extend("x-unit" = "rad/s"))]
    pub spin: [f64; 3],
}

fn no_turn() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

impl LiveState {
    /// A state at rest at `position`.
    #[must_use]
    pub const fn at_rest(position: [f64; 3]) -> Self {
        Self { position, velocity: [0.0; 3], orientation: [1.0, 0.0, 0.0, 0.0], spin: [0.0; 3] }
    }

    /// The orientation as a unit quaternion.
    #[must_use]
    pub fn quat(&self) -> Quat {
        let [w, x, y, z] = self.orientation;
        Quat { w, x, y, z }.normalised()
    }
}

/// A body that is thrown and then moves under its law: the primitive of
/// [`Motion::Live`](crate::Motion::Live).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Live {
    /// When it is spawned, seconds on the scene's clock. Before this it waits where it was thrown
    /// from, and the quadrature is cut here.
    #[serde(with = "crate::time_serde")]
    #[schemars(with = "crate::time_serde::TimeRepr")]
    pub at: Time,
    /// Where it is then, and its velocity, orientation and spin.
    pub state: LiveState,
    /// What moves it afterwards.
    #[serde(default)]
    pub law: Law,
    /// The fixed step the law is integrated at, seconds: a power of two from 2⁻¹⁶ to 2⁻² (2⁻⁸
    /// by default), so that `at + n·step` is exact.
    #[serde(default = "default_step")]
    #[schemars(extend("x-unit" = "s"))]
    pub step: f64,
}

fn default_step() -> f64 {
    STEP_DEFAULT
}

/// What a body at an instant is, by what the law can say of it: the position, the velocity and
/// the turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// Metres, the world's frame.
    pub position: Vec3,
    /// Metres per second.
    pub velocity: Vec3,
    /// Body frame to world frame.
    pub rotation: Quat,
}

impl Live {
    /// A body thrown at `at` with `state`, under gravity alone, at the default step.
    #[must_use]
    pub fn thrown(at: Time, state: LiveState) -> Self {
        Self { at, state, law: Law::default(), step: STEP_DEFAULT }
    }

    /// Whether the translation is a closed-form flight: gravity alone.
    #[must_use]
    pub fn is_flight(&self) -> bool {
        self.law.drag.is_none() && self.law.springs.is_empty() && self.law.forces.is_empty()
    }

    /// Whether the rotation is a constant spin in closed form: no inertia and no torque.
    #[must_use]
    pub fn is_constant_spin(&self) -> bool {
        self.law.inertia.is_none() && self.law.torques.is_empty()
    }

    /// What one step of this body's track holds, bytes: a node of `(x, v, a)` and its error for a
    /// stepped translation, `(q, q̇, q̈)` and its error for a stepped rotation.
    #[must_use]
    pub fn track_bytes_a_step(&self) -> usize {
        8 * (if self.is_flight() { 0 } else { 10 } + if self.is_constant_spin() { 0 } else { 13 })
    }

    /// Whether the body's pose needs a recorded track at all (anything stepped).
    #[must_use]
    pub fn is_stepped(&self) -> bool {
        !self.is_flight() || !self.is_constant_spin()
    }

    /// The quickest oscillation the law can make, hertz, for a body of `mass` kilograms: a spring's
    /// `√(k/m)/2π` and a periodic force's frequency, the largest. An estimate, for choosing how
    /// finely to look at the path before measuring it (the validator's own check of the step
    /// against the law is [`Self::resolved`], which counts damping, drag and joined bodies too);
    /// zero for a flight.
    #[must_use]
    pub fn fastest(&self, mass: f64) -> f64 {
        let springs = self.law.springs.iter().map(|s| (s.stiffness / mass).sqrt() / std::f64::consts::TAU);
        let waves = self.law.forces.iter().chain(&self.law.torques).filter_map(|f| match f.law {
            TimeFunction::Periodic { frequency, .. } => Some(frequency),
            _ => None,
        });
        springs.chain(waves).fold(0.0, f64::max)
    }

    /// The times at which the motion is not smooth: the spawn, and any positive keyframe instants
    /// of its forces and torques (where the third derivative jumps).
    #[must_use]
    pub fn breaks(&self) -> Vec<Time> {
        let mut knots: Vec<f64> = self
            .law
            .forces
            .iter()
            .chain(&self.law.torques)
            .filter_map(|f| match &f.law {
                TimeFunction::Keyframes { points } => Some(points.as_slice()),
                _ => None,
            })
            .flatten()
            .map(|p| p.0[0])
            .filter(|tau| tau.is_finite() && *tau > 0.0)
            .collect();
        knots.sort_by(f64::total_cmp);
        knots.dedup_by(|a, b| a.to_bits() == b.to_bits());
        let mut out = Vec::with_capacity(1 + knots.len());
        out.push(self.at);
        out.extend(knots.into_iter().map(|tau| self.at + tau));
        out
    }

    /// The pose of the body alone at `t` (`gravity`, m/s², the site's; `mass`, kg): its state at
    /// the spawn before the spawn, the closed form or a track made here and dropped after.
    ///
    /// A spring to another body's centre is **left out**: one body does not know its partner (a
    /// scene's bodies are given by [`Tracks`], through [`crate::Poses`]). A stepped law is
    /// integrated from the spawn at every call, `O(steps)`: for the read, build [`Tracks`].
    #[must_use]
    pub fn solo(&self, t: Time, gravity: f64, mass: f64) -> Sample {
        if !self.is_stepped() {
            return self.sample_closed(t, gravity);
        }
        if !(mass.is_finite() && mass > 0.0) {
            return self.sample_closed(self.at, gravity);
        }
        solo_memo_mass(self, gravity, mass, |tracks| {
            tracks.sample(0, t).unwrap_or_else(|| self.sample_closed(t, gravity))
        })
    }

    /// [`Self::solo`] for `body`, resolving `body.mass_from(materials)` at most once per memoized
    /// track when `body.weighs_its_materials()`.
    pub(crate) fn solo_body(
        &self,
        body: &BodySpec,
        materials: &[crate::materials::MaterialSpec],
        t: Time,
        gravity: f64,
    ) -> Sample {
        if !self.is_stepped() {
            return self.sample_closed(t, gravity);
        }
        if !body.weighs_its_materials() {
            return self.solo(t, gravity, body.mass);
        }
        if body.rig.is_some() {
            // A walker weighs its parts, not its `mass` field (TASK-S6-02).
            return self.solo(t, gravity, body.mass_from(materials).unwrap_or(body.mass));
        }
        let Some(shape) = body.shape.as_ref() else {
            return self.solo(t, gravity, body.mass);
        };
        solo_memo_shaped(self, gravity, shape, materials, body.mass, |tracks| {
            tracks.sample(0, t).unwrap_or_else(|| self.sample_closed(t, gravity))
        })
        .unwrap_or_else(|| self.sample_closed(self.at, gravity))
    }

    /// The closed-form sample (a flight and a constant spin); a stepped part is its state at the
    /// spawn.
    pub(crate) fn sample_closed(&self, t: Time, gravity: f64) -> Sample {
        let tau = t.since(self.at).max(0.0);
        let (position, velocity) = flight(&self.state, gravity, tau);
        Sample {
            position: Vec3::from_array(position),
            velocity: Vec3::from_array(velocity),
            rotation: closed_rotation(&self.state, tau),
        }
    }

    /// The pose of [`Self::solo`].
    #[must_use]
    pub fn pose(&self, t: Time, gravity: f64, mass: f64) -> Pose {
        let s = self.solo(t, gravity, mass);
        Pose { position: s.position, rotation: s.rotation }
    }

    /// Checks the numbers.
    ///
    /// # Errors
    /// The first field that fails, by its path under `at` (such as `bodies[0].motion`).
    pub fn validate(&self, at: &str) -> Result<(), String> {
        use crate::spec::limits;
        let here = |name: &str| format!("{at}.Live.{name}");
        let point = |name: &str, p: [f64; 3], most: f64| {
            p.iter()
                .all(|c| c.is_finite() && c.abs() <= most)
                .then_some(())
                .ok_or_else(|| format!("{}: {p:?} must be within ±{most}", here(name)))
        };
        if !self.at.is_finite() || self.at.seconds().abs() > limits::DURATION {
            return Err(format!("{}: must be within ±{} s", here("at"), limits::DURATION));
        }
        point("state.position", self.state.position, limits::POSITION)?;
        point("state.velocity", self.state.velocity, limits::SPEED)?;
        point("state.spin", self.state.spin, 1.0e4)?;
        let q = self.state.orientation;
        let length = q.iter().map(|c| c * c).sum::<f64>().sqrt();
        if !q.iter().all(|c| c.is_finite()) || length <= 1.0e-6 || length > 1.0e6 {
            return Err(format!(
                "{}: {q:?} must be a quaternion of some length, not zero",
                here("state.orientation")
            ));
        }
        let power_of_two =
            self.step.is_finite() && self.step > 0.0 && self.step.to_bits() & ((1 << 52) - 1) == 0;
        if !power_of_two || !(STEP_MIN..=STEP_MAX).contains(&self.step) {
            return Err(format!(
                "{}: {} must be a power of two from 2^-16 ({STEP_MIN}) to 2^-2 ({STEP_MAX}) seconds, so that \
                 times at + n·step are exact",
                here("step"),
                self.step
            ));
        }
        let law = &self.law;
        if let Some(drag) = law.drag {
            let (name, v) = match drag {
                Drag::Linear { b } => ("law.drag.Linear.b", b),
                Drag::Quadratic { c } => ("law.drag.Quadratic.c", c),
            };
            if !(v.is_finite() && (0.0..=1.0e9).contains(&v)) {
                return Err(format!("{}: {v} must be from 0 to 1e9", here(name)));
            }
        }
        for (name, count) in
            [("springs", law.springs.len()), ("forces", law.forces.len()), ("torques", law.torques.len())]
        {
            if count > MAX_FORCES {
                return Err(format!(
                    "{}: {count} listed; at most {MAX_FORCES}",
                    here(&format!("law.{name}"))
                ));
            }
        }
        for (k, spring) in law.springs.iter().enumerate() {
            let name = format!("law.springs[{k}]");
            for (field, v, most) in [
                ("stiffness", spring.stiffness, 1.0e9),
                ("rest", spring.rest, 1.0e6),
                ("damping", spring.damping, 1.0e9),
            ] {
                if !(v.is_finite() && (0.0..=most).contains(&v)) {
                    return Err(format!(
                        "{}: {v} must be from 0 to {most}",
                        here(&format!("{name}.{field}"))
                    ));
                }
            }
            if let SpringEnd::Point { position } = spring.to {
                point(&format!("{name}.to.Point.position"), position, limits::POSITION)?;
            }
        }
        for (what, list) in [("forces", &law.forces), ("torques", &law.torques)] {
            for (k, force) in list.iter().enumerate() {
                let name = format!("law.{what}[{k}]");
                point(&format!("{name}.vector"), force.vector, 1.0e12)?;
                force.law.validate(&here(&format!("{name}.law")))?;
            }
        }
        if let Some(inertia) = law.inertia {
            if !inertia.iter().all(|i| i.is_finite() && (INERTIA_MIN..=1.0e15).contains(i)) {
                return Err(format!(
                    "{}: {inertia:?} must be from {INERTIA_MIN:e} to 1e15 kg m²",
                    here("law.inertia")
                ));
            }
            // A body can be no more spread on one axis than the other two together allow.
            let [a, b, c] = inertia;
            if a > b + c || b > a + c || c > a + b {
                return Err(format!(
                    "{}: {inertia:?} breaks the triangle inequality: no body has principal moments so",
                    here("law.inertia")
                ));
            }
        } else if !law.torques.is_empty() {
            return Err(format!("{}: torques need the body's inertia", here("law.torques")));
        }
        self.resolved_in_time(at)
    }

    /// The most a law's fastest rate may be times the step: `rate · step ≤ 0.5`. RK4 and the
    /// splitting are accurate, and step doubling's difference is a fair estimate of their error,
    /// only while the step resolves the law; past it the ledger can say 1e-12 m of an error of the
    /// amplitude (an undamped spring at ωh = 1.2 is 1.3× its line; at 2.75 it is 10¹² ×), and past
    /// 2.8 the run blows up.
    pub const RESOLVED: f64 = 0.5;

    /// The checks of [`Self::validate`] that need no mass: a periodic force or torque, a spin and
    /// single-step torque under an inertia, and a keyframed law's spacing, each against the step.
    fn resolved_in_time(&self, at: &str) -> Result<(), String> {
        let here = |name: &str| format!("{at}.Live.{name}");
        let h = self.step;
        let law = &self.law;
        for (what, list) in [("forces", &law.forces), ("torques", &law.torques)] {
            for (k, force) in list.iter().enumerate() {
                let name = here(&format!("law.{what}[{k}].law"));
                match &force.law {
                    TimeFunction::Periodic { frequency, .. } => {
                        let rate = std::f64::consts::TAU * frequency * h;
                        if rate > Self::RESOLVED {
                            return Err(format!(
                                "{name}.Periodic.frequency: {frequency} Hz at a step of {h} s is {rate:.2} radians a step \
                                 (at most {}): the step samples it at a few phases and aliases it; use a step of at most \
                                 {} s or a lower frequency",
                                Self::RESOLVED,
                                largest_step(Self::RESOLVED / (std::f64::consts::TAU * frequency))
                            ));
                        }
                    }
                    TimeFunction::Keyframes { points } => {
                        let narrowest =
                            points.windows(2).map(|w| w[1].0[0] - w[0].0[0]).fold(f64::INFINITY, f64::min);
                        if narrowest < h {
                            return Err(format!(
                                "{name}.Keyframes.points: two points {narrowest} s apart are closer than the step, \
                                 {h} s: the step would step over what is between them"
                            ));
                        }
                    }
                    TimeFunction::Constant => {}
                }
            }
        }
        if let Some(inertia) = law.inertia {
            let i_min = inertia[0].min(inertia[1]).min(inertia[2]);
            let l0 = initial_angular_momentum(&self.state, inertia);
            let spin_rate = (l0 / i_min) * h;
            if spin_rate > Self::RESOLVED {
                return Err(format!(
                    "{}: {:?} rad/s with inertia {inertia:?} kg m² can turn up to {:.2} rad/s about its \
                     lightest axis ({spin_rate:.2} radians a step of {h} s, at most {}); use a step of at \
                     most {} s",
                    here("state.spin"),
                    self.state.spin,
                    l0 / i_min,
                    Self::RESOLVED,
                    largest_step(Self::RESOLVED * i_min / l0.max(f64::MIN_POSITIVE))
                ));
            }
            let t_peak = peak_force_sum(&law.torques);
            let step_rate = ((l0 + t_peak * h) / i_min) * h;
            if step_rate > Self::RESOLVED {
                return Err(format!(
                    "{}: peak torque {t_peak} N m on inertia {inertia:?} kg m² spins up to {step_rate:.2} \
                     radians in one step of {h} s (at most {}); use a smaller step or less torque",
                    here("law.torques"),
                    Self::RESOLVED
                ));
            }
        }
        Ok(())
    }

    /// The checks that need the body's mass (kilograms): the rates of its springs, its summed
    /// damping and linear drag, and its quadratic drag against the step ([`Self::RESOLVED`]). A
    /// spring to another body, whose own mass is not here, is bounded by twice its stiffness and
    /// damping (row-Gershgorin).
    ///
    /// # Errors
    /// The law and the number that is too fast for the step, in words.
    pub fn resolved(&self, at: &str, mass: f64) -> Result<(), String> {
        self.resolved_with(at, mass, self.step, &|_| None, (0.0, 0.0))
    }

    fn resolved_with(
        &self,
        at: &str,
        mass: f64,
        span: f64,
        partner_pos: &dyn Fn(usize) -> Option<[f64; 3]>,
        group_extra: (f64, f64),
    ) -> Result<(), String> {
        if !(mass.is_finite() && mass > 0.0) {
            return Err(format!(
                "{at}: a stepped live body must have positive mass (got {mass} kg; check its material \
                 density and pitch, or its `mass`)"
            ));
        }
        let h = self.step;
        let law = &self.law;
        let name = |field: &str| format!("{at}.Live.law.{field}");
        if let Some(inertia) = law.inertia {
            let i_min = inertia[0].min(inertia[1]).min(inertia[2]);
            let l0 = initial_angular_momentum(&self.state, inertia);
            let l_max = l0 + integrated_impulse(&law.torques, span.max(h));
            let rate = (l_max / i_min) * h;
            if rate > Self::RESOLVED {
                let target = if (l0 / i_min) * h > Self::RESOLVED {
                    format!("{at}.Live.state.spin")
                } else {
                    name("torques")
                };
                return Err(format!(
                    "{target}: angular momentum up to {l_max:.3} kg m²/s on inertia {inertia:?} kg m² \
                     turns up to {:.2} rad/s ({rate:.2} radians a step of {h} s, at most {}): the step \
                     does not resolve the rotation; use a step of at most {} s, less torque, or an earlier \
                     `vanishes`",
                    l_max / i_min,
                    Self::RESOLVED,
                    largest_step(Self::RESOLVED * i_min / l_max.max(f64::MIN_POSITIVE))
                ));
            }
        }
        let stiffness: f64 = law.springs.iter().map(|s| s.stiffness).sum();
        let spring_damping: f64 = law
            .springs
            .iter()
            .map(|s| (if matches!(s.to, SpringEnd::Body { .. }) { 2.0 } else { 1.0 }) * s.damping)
            .sum();
        let linear_drag = match law.drag {
            Some(Drag::Linear { b }) => b,
            _ => 0.0,
        };
        let damping_total = linear_drag + spring_damping;
        let damping_rate = damping_total / mass * h;
        if damping_rate > Self::RESOLVED {
            let what = match (spring_damping > 0.0, linear_drag > 0.0) {
                (true, false) => format!("{}: damping {spring_damping} N s/m", name("springs")),
                (false, true) => format!("{}: drag {:?}", name("drag"), law.drag.unwrap()),
                (true, true) => {
                    format!("{}: damping and drag ({damping_total} N s/m)", name("springs"))
                }
                (false, false) => unreachable!(),
            };
            return Err(format!(
                "{what} on {mass} kg at a step of {h} s slows the body {damping_rate:.2} a step \
                 (at most {}): a larger mass, less damping or drag, or a step of at most {} s",
                Self::RESOLVED,
                largest_step(Self::RESOLVED * mass / damping_total.max(f64::MIN_POSITIVE))
            ));
        }
        // A body's own springs, and the springs of the bodies joined to it (each at most the same
        // sum), make a rate of at most `√(2 Σk / m)`.
        let joined = law.springs.iter().any(|s| matches!(s.to, SpringEnd::Body { .. }));
        let omega = ((if joined { 2.0 } else { 1.0 }) * stiffness / mass).sqrt();
        if omega * h > Self::RESOLVED {
            return Err(format!(
                "{}: stiffness {stiffness} N/m on {mass} kg swings at {omega:.3} rad/s, {:.2} radians a step of {h} s \
                 (at most {}): the step does not resolve it, and the ledger would not be a bound; a step of at most \
                 {} s, or a softer spring or a heavier body",
                name("springs"),
                omega * h,
                Self::RESOLVED,
                largest_step(Self::RESOLVED / omega.max(f64::MIN_POSITIVE))
            ));
        }
        if let Some(Drag::Quadratic { c }) = law.drag
            && c > 0.0
        {
            let (own_pe2, own_pull) = self.spring_energy_and_pull(partner_pos);
            let v0 = vec_norm(self.state.velocity);
            let energy2 = mass * v0 * v0 + own_pe2 + group_extra.0;
            let v_energy = (energy2 / mass).sqrt();
            let f_peak = mass * crate::spec::limits::GRAVITY.1
                + peak_force_sum(&law.forces)
                + own_pull
                + group_extra.1;
            let v_terminal = (f_peak / c).sqrt();
            let v_step = (f_peak / mass) * h;
            let v_bound = (v_energy + v_terminal).max(v_step);
            let rate = 2.0 * c * v_bound / mass * h;
            if rate > Self::RESOLVED {
                return Err(format!(
                    "{}: drag {:?} on {mass} kg at a step of {h} s slows the body {rate:.2} a step \
                     (at most {}): less drag, weaker driving force or spring stretch, a heavier body or a \
                     step of at most {} s",
                    name("drag"),
                    law.drag.unwrap(),
                    Self::RESOLVED,
                    largest_step(Self::RESOLVED * mass / (2.0 * c * v_bound).max(f64::MIN_POSITIVE))
                ));
            }
        }
        Ok(())
    }

    fn spring_energy_and_pull(&self, partner_pos: &dyn Fn(usize) -> Option<[f64; 3]>) -> (f64, f64) {
        let mut pe2 = 0.0;
        let mut pull = 0.0;
        for s in &self.law.springs {
            let delta = match s.to {
                SpringEnd::Point { position } => (dist3(self.state.position, position) - s.rest).abs(),
                SpringEnd::Body { body } => match partner_pos(body) {
                    Some(p) => (dist3(self.state.position, p) - s.rest).abs(),
                    None => (vec_norm(self.state.position) + crate::spec::limits::POSITION).max(s.rest),
                },
            };
            pe2 += s.stiffness * delta * delta;
            pull += s.stiffness * delta;
        }
        (pe2, pull)
    }

    /// The velocity of the body, m/s, at `t`: [`Self::solo`]'s.
    #[must_use]
    pub fn velocity(&self, t: Time, gravity: f64, mass: f64) -> Vec3 {
        self.solo(t, gravity, mass).velocity
    }
}

#[derive(PartialEq)]
enum SoloKey {
    Mass(u64),
    Shaped(Box<(crate::shape::ShapeSpec, Vec<crate::materials::MaterialSpec>, u64)>),
}

thread_local! {
    /// The solo tracks this thread asked for lately: `(live, gravity, key, tracks)`, newest
    /// first. A memo of a pure function, so that a drawing that asks a stepped body's pose every
    /// frame runs its law (and weighs a material body) once, not once a frame; what it holds never
    /// changes an answer (a track is the same bits however far it has been run; a test holds it).
    static SOLO: std::cell::RefCell<Vec<(Live, f64, SoloKey, Tracks)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The solo tracks a thread keeps: at most this many bodies, each at most [`SOLO_STEPS`] steps.
const SOLO_KEPT: usize = 4;
/// The most steps a solo track may have run and still be kept.
const SOLO_STEPS: usize = 1 << 18;

fn solo_memo_mass<R>(live: &Live, gravity: f64, mass: f64, ask: impl Fn(&Tracks) -> R) -> R {
    let key = SoloKey::Mass(mass.to_bits());
    SOLO.with(|memo| {
        let mut memo = memo.borrow_mut();
        let found =
            memo.iter().position(|(l, g, k, _)| g.to_bits() == gravity.to_bits() && *k == key && l == live);
        let index = found.unwrap_or_else(|| {
            let tracks = Tracks::solo(live, gravity, mass).expect("a stepped body has tracks");
            memo.insert(0, (live.clone(), gravity, key, tracks));
            memo.truncate(SOLO_KEPT);
            0
        });
        let answer = ask(&memo[index].3);
        // Too long to keep: drop it (the next ask starts over, as a call with no memo does).
        if memo[index].3.built_steps(0) > SOLO_STEPS {
            memo.remove(index);
        }
        answer
    })
}

fn solo_memo_shaped<R>(
    live: &Live,
    gravity: f64,
    shape: &crate::shape::ShapeSpec,
    materials: &[crate::materials::MaterialSpec],
    placeholder_mass: f64,
    ask: impl Fn(&Tracks) -> R,
) -> Option<R> {
    SOLO.with(|memo| {
        let mut memo = memo.borrow_mut();
        let found = memo.iter().position(|(l, g, k, _)| {
            g.to_bits() == gravity.to_bits()
                && matches!(k, SoloKey::Shaped(b) if &b.0 == shape && b.1.as_slice() == materials && b.2 == placeholder_mass.to_bits())
                && l == live
        });
        let index = match found {
            Some(i) => i,
            None => {
                let mass = if shape.representation == crate::Representation::Exact {
                    let density =
                        shape.materials(materials, "material").ok()?.first().map_or(0.0, |m| m.density);
                    density * shape.kind.analytic().ok()?.measure()
                } else {
                    shape.tree(placeholder_mass, materials).ok()?.body().mass
                };
                if !(mass.is_finite() && mass > 0.0) {
                    return None;
                }
                let tracks = Tracks::solo(live, gravity, mass)?;
                let key = SoloKey::Shaped(Box::new((
                    shape.clone(),
                    materials.to_vec(),
                    placeholder_mass.to_bits(),
                )));
                memo.insert(0, (live.clone(), gravity, key, tracks));
                memo.truncate(SOLO_KEPT);
                0
            }
        };
        let answer = ask(&memo[index].3);
        if memo[index].3.built_steps(0) > SOLO_STEPS {
            memo.remove(index);
        }
        Some(answer)
    })
}

fn vec_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    vec_norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn peak_force_sum(forces: &[Force]) -> f64 {
    forces
        .iter()
        .map(|f| {
            let v = vec_norm(f.vector);
            let scale = match &f.law {
                TimeFunction::Constant | TimeFunction::Periodic { .. } => 1.0,
                TimeFunction::Keyframes { points } => points.iter().map(|p| p.0[1].abs()).fold(0.0, f64::max),
            };
            v * scale
        })
        .sum()
}

fn initial_angular_momentum(state: &LiveState, inertia: [f64; 3]) -> f64 {
    let w = state.quat().rotate_inverse(Vec3::from_array(state.spin)).to_array();
    vec_norm([inertia[0] * w[0], inertia[1] * w[1], inertia[2] * w[2]])
}

/// Upper bound on `|∫₀^span F(τ) dτ|` across `forces`: linear in `span` for a constant, capped at
/// `2 / (2π f)` for a periodic wave of frequency `f > 0`, and integrated piecewise over `[0, span]`
/// for keyframes.
fn integrated_impulse(forces: &[Force], span: f64) -> f64 {
    let span = span.max(0.0);
    forces
        .iter()
        .map(|f| {
            let v = vec_norm(f.vector);
            let area = match &f.law {
                TimeFunction::Constant => span,
                TimeFunction::Periodic { frequency, .. } if *frequency > 0.0 => {
                    span.min(2.0 / (std::f64::consts::TAU * frequency))
                }
                TimeFunction::Periodic { .. } => span,
                TimeFunction::Keyframes { points } => {
                    let (Some(first), Some(last)) = (points.first(), points.last()) else {
                        return 0.0;
                    };
                    let mut sum = 0.0;
                    if first.0[0] > 0.0 {
                        sum += first.0[0].min(span) * first.0[1].abs();
                    }
                    for w in points.windows(2) {
                        let (t0, y0) = (w[0].0[0], w[0].0[1].abs());
                        let (t1, y1) = (w[1].0[0], w[1].0[1].abs());
                        let lo = t0.max(0.0);
                        let hi = t1.min(span);
                        if hi > lo {
                            sum += (hi - lo) * y0.max(y1);
                        }
                    }
                    if span > last.0[0] {
                        sum += (span - last.0[0].max(0.0)) * last.0[1].abs();
                    }
                    sum
                }
            };
            v * area
        })
        .sum()
}

/// Gives a body an impulse at an instant: the body becomes live there, with the state it had
/// (its position and its exact velocity, [`BodySpec::velocity`]; its turn) and then the changes
/// `Δv = J/m` and `ΔL = r × J`, `r` the point struck relative to the centre. A pre-baked body
/// (any of [`crate::Motion`]'s kinds) is turned into [`Motion::Live`] under `law`; a live one
/// keeps its law and continues from where its track is.
///
/// `impulse` is `J`, newton seconds, the world's frame; `point` is where it is applied, metres,
/// the world's frame (the centre for none). A blow off the centre needs `law.inertia`, to turn
/// `ΔL` into a spin: `Δω = R I⁻¹ Rᵀ ΔL`. The result has no `orientation` (a live body's turn is
/// its own) and keeps everything else of the body.
///
/// # Errors
/// A blow off the centre on a body with no inertia; one on a live body whose rotation is stepped
/// (its spin at the instant is not read back from the track yet); the new body's checks.
pub fn impulse(
    body: &BodySpec,
    t: Time,
    gravity: f64,
    impulse: [f64; 3],
    point: [f64; 3],
    law: Law,
) -> Result<BodySpec, String> {
    impulse_with_materials(body, &[], t, gravity, impulse, point, law)
}

/// [`impulse`] in `scene`: resolves `In` frames, orientations, spring-coupled live tracks, custom
/// materials and gravity through [`crate::Poses`].
///
/// # Errors
/// As [`impulse`], plus a zero or non-finite mass, an unvoxelisable material body, or a reachable
/// live frame whose rotation is stepped.
pub fn impulse_in(
    scene: &crate::spec::SceneSpec,
    body: &BodySpec,
    t: Time,
    impulse: [f64; 3],
    point: [f64; 3],
    law: Law,
) -> Result<BodySpec, String> {
    let mass = body.mass_in(scene).map_err(|e| format!("`{}`: {e}", body.label))?;
    if !(mass.is_finite() && mass > 0.0) {
        return Err(format!("`{}`: an impulse needs a body of positive mass (got {mass} kg)", body.label));
    }
    if let Some(n) = scene
        .bodies
        .iter()
        .position(|b| std::ptr::eq(b, body))
        .or_else(|| scene.bodies.iter().position(|b| b == body))
    {
        return impulse_from_poses(scene, n, body, mass, t, impulse, point, law);
    }
    if !body.motion.frame_labels().is_empty() {
        let mut extended = scene.clone();
        extended.bodies.push(body.clone());
        let n = extended.bodies.len() - 1;
        return impulse_from_poses(&extended, n, body, mass, t, impulse, point, law);
    }
    impulse_with_materials(body, &scene.materials, t, scene.array.instrument.gravity, impulse, point, law)
}

#[allow(clippy::too_many_arguments)]
fn impulse_from_poses(
    scene: &crate::spec::SceneSpec,
    n: usize,
    body: &BodySpec,
    mass: f64,
    t: Time,
    impulse: [f64; 3],
    point: [f64; 3],
    law: Law,
) -> Result<BodySpec, String> {
    let poses = crate::Poses::of(scene, n);
    for u in poses.reachable_bodies(n) {
        if scene.bodies[u].motion.as_live().is_some_and(|l| !l.is_constant_spin()) {
            return if u == n {
                Err(format!(
                    "`{}`: an impulse on a live body that turns under an inertia is not built yet (its spin \
                     at the instant is not read back from the track)",
                    body.label
                ))
            } else {
                Err(format!(
                    "`{}`: an impulse on a body in the frame of live body `{}` that turns under an inertia \
                     is not built yet (its spin at the instant is not read back from the track)",
                    body.label, scene.bodies[u].label
                ))
            };
        }
    }
    let (pose, velocity, spin0) = match body.motion.as_live() {
        Some(l) if t < l.at => (poses.pose(n, t), l.state.velocity, l.state.spin),
        _ => {
            let (p, v, w) = poses.kinematics(n, t);
            (p, v.to_array(), w.to_array())
        }
    };
    let law = body.motion.as_live().map_or(law, |l| l.law.clone());
    apply_impulse(body, mass, t, pose, velocity, spin0, impulse, point, law)
}

/// [`impulse`] given a scene's custom `materials` slice (`&[]` when only library materials are
/// used), so a material-weighed body weighs its materials rather than `body.mass`.
///
/// # Errors
/// As [`impulse`], plus a zero or non-finite mass or an unvoxelisable material body.
pub fn impulse_with_materials(
    body: &BodySpec,
    materials: &[crate::materials::MaterialSpec],
    t: Time,
    gravity: f64,
    impulse: [f64; 3],
    point: [f64; 3],
    law: Law,
) -> Result<BodySpec, String> {
    let mass = body.mass_from(materials).map_err(|e| format!("`{}`: {e}", body.label))?;
    if !(mass.is_finite() && mass > 0.0) {
        return Err(format!("`{}`: an impulse needs a body of positive mass (got {mass} kg)", body.label));
    }
    let pose = body.pose_with_materials(materials, t, gravity);
    let live = body.motion.as_live();
    if live.is_some_and(|l| !l.is_constant_spin()) {
        return Err(format!(
            "`{}`: an impulse on a live body that turns under an inertia is not built yet (its spin at the \
             instant is not read back from the track)",
            body.label
        ));
    }
    let (law, velocity, spin0) = match live {
        Some(l) => (l.law.clone(), body.velocity_with_materials(materials, t, gravity), l.state.spin),
        None => {
            let v_anchor = body.velocity_with_materials(materials, t, gravity);
            match &body.orientation {
                None => (law, v_anchor, [0.0; 3]),
                Some(ori) => {
                    let w = ori.angular_velocity(t);
                    let pivot = ori.pivot();
                    let v = if pivot == Vec3::ZERO {
                        v_anchor
                    } else {
                        (Vec3::from_array(v_anchor) - w.cross(pose.rotation.rotate(pivot))).to_array()
                    };
                    (law, v, w.to_array())
                }
            }
        }
    };
    apply_impulse(body, mass, t, pose, velocity, spin0, impulse, point, law)
}

#[allow(clippy::too_many_arguments)]
fn apply_impulse(
    body: &BodySpec,
    mass: f64,
    t: Time,
    pose: Pose,
    velocity: [f64; 3],
    spin0: [f64; 3],
    impulse: [f64; 3],
    point: [f64; 3],
    law: Law,
) -> Result<BodySpec, String> {
    let r = [point[0] - pose.position.x, point[1] - pose.position.y, point[2] - pose.position.z];
    let arm = [
        r[1] * impulse[2] - r[2] * impulse[1],
        r[2] * impulse[0] - r[0] * impulse[2],
        r[0] * impulse[1] - r[1] * impulse[0],
    ];
    let off_centre = arm.iter().any(|c| *c != 0.0);
    let mut spin = spin0;
    if off_centre {
        let Some(inertia) = law.inertia else {
            return Err(format!(
                "`{}`: a blow off the centre needs the body's inertia (`law.inertia`) to become a spin",
                body.label
            ));
        };
        let body_arm = pose.rotation.rotate_inverse(Vec3::from_array(arm)).to_array();
        let turn = Vec3::new(body_arm[0] / inertia[0], body_arm[1] / inertia[1], body_arm[2] / inertia[2]);
        let delta = pose.rotation.rotate(turn).to_array();
        for d in 0..3 {
            spin[d] += delta[d];
        }
    }
    let state = LiveState {
        position: pose.position.to_array(),
        velocity: [
            velocity[0] + impulse[0] / mass,
            velocity[1] + impulse[1] / mass,
            velocity[2] + impulse[2] / mass,
        ],
        orientation: [pose.rotation.w, pose.rotation.x, pose.rotation.y, pose.rotation.z],
        spin,
    };
    let step = body.motion.as_live().map_or(STEP_DEFAULT, |l| l.step);
    let mut made = body.clone();
    made.motion = Motion::Live(Live { at: t, state, law, step });
    made.orientation = None;
    Ok(made)
}

/// What `spawn` adds: the body of the starter named `starter` ([`crate::starters`]) put at `at`
/// (metres, the world's frame), thrown at the instant `time` with `velocity` (m/s) and `spin`
/// (rad/s, the world's frame), under gravity alone at the default step, and there from that
/// instant (`appears`). Returns the scene's list and the item as JSON: one `Insert`, the same
/// bytes from the console, the command line, the panel and MCP.
///
/// # Errors
/// A starter that is not a body (a tower), a name that is not a starter, or numbers that are
/// not finite.
pub fn spawn(
    spec: &crate::spec::SceneSpec,
    starter: &str,
    at: [f64; 3],
    velocity: [f64; 3],
    spin: [f64; 3],
    time: Time,
) -> Result<(&'static str, serde_json::Value), String> {
    let (list, value) = crate::starters::make(spec, starter, at)?;
    if list != "bodies" {
        return Err(format!("`{starter}` is not a body; only a body can be thrown"));
    }
    let mut body: BodySpec = serde_json::from_value(value).map_err(|e| e.to_string())?;
    let state = LiveState { position: at, velocity, orientation: [1.0, 0.0, 0.0, 0.0], spin };
    let live = Live::thrown(time, state);
    live.validate("spawn")?;
    body.motion = Motion::Live(live);
    body.orientation = None;
    body.appears = Some(time.seconds());
    let value = serde_json::to_value(&body).map_err(|e| e.to_string())?;
    Ok((list, value))
}

/// The largest power of two, from [`STEP_MIN`] to [`STEP_MAX`], at most `seconds` (the step to
/// suggest in a refusal); [`STEP_MIN`] if none.
fn largest_step(seconds: f64) -> f64 {
    let mut step = STEP_MAX;
    while step > seconds && step > STEP_MIN {
        step *= 0.5;
    }
    step
}

impl Law {
    /// Whether the law has no inertia and no torque: a constant spin in closed form.
    #[must_use]
    pub fn is_constant_spin_law(&self) -> bool {
        self.inertia.is_none() && self.torques.is_empty()
    }
}

/// The scene-level checks of live bodies: how many, where a spring to another body goes, and
/// whether a stepped body's track fits.
///
/// # Errors
/// The first problem, in words naming the body.
pub fn validate_scene(spec: &crate::spec::SceneSpec) -> Result<(), String> {
    let live: Vec<(usize, &Live)> =
        spec.bodies.iter().enumerate().filter_map(|(n, b)| b.motion.as_live().map(|l| (n, l))).collect();
    if live.is_empty() {
        return Ok(());
    }
    if live.len() > MAX_LIVE_BODIES {
        return Err(format!("bodies: {} live bodies; at most {MAX_LIVE_BODIES}", live.len()));
    }
    let body_count = spec.bodies.len();
    let mut parent: Vec<usize> = (0..body_count).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut coupled = vec![false; body_count];
    for &(n, l) in &live {
        let at = format!("bodies[{n}].motion.Live");
        for (k, spring) in l.law.springs.iter().enumerate() {
            let SpringEnd::Body { body } = spring.to else { continue };
            let name = format!("{at}.law.springs[{k}].to.Body.body");
            let Some(other) = spec.bodies.get(body).and_then(|b| b.motion.as_live()) else {
                return Err(format!("{name}: body {body} is not a live body of the scene"));
            };
            if body == n {
                return Err(format!("{name}: a spring cannot join a body to itself"));
            }
            if other.at != l.at || other.step != l.step {
                return Err(format!(
                    "{name}: bodies joined by a spring must spawn at the same instant and step alike; body \
                     {n} spawns at {} s with step {} and body {body} at {} s with step {}",
                    l.at.seconds(),
                    l.step,
                    other.at.seconds(),
                    other.step
                ));
            }
            coupled[n] = true;
            coupled[body] = true;
            let (a, b) = (root(&mut parent, n), root(&mut parent, body));
            parent[a.max(b)] = a.min(b);
        }
    }
    let own_end: Vec<f64> =
        spec.bodies.iter().map(|b| b.vanishes.map_or(spec.duration, |v| v.min(spec.duration))).collect();
    let mut by_label: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::with_capacity(body_count);
    for (idx, b) in spec.bodies.iter().enumerate() {
        by_label.entry(b.label.as_str()).or_insert(idx);
    }
    let mut used_by: Vec<Vec<usize>> = vec![Vec::new(); body_count];
    for (cur, b) in spec.bodies.iter().enumerate() {
        for label in b.motion.frame_labels() {
            if let Some(&f) = by_label.get(label) {
                used_by[f].push(cur);
            }
        }
    }
    let mut active_until = own_end.clone();
    let mut seen = vec![false; body_count];
    let mut queue = std::collections::VecDeque::new();
    for &(n, _) in &live {
        if used_by[n].is_empty() {
            continue;
        }
        seen.fill(false);
        seen[n] = true;
        queue.push_back(n);
        let mut end = own_end[n];
        while let Some(cur) = queue.pop_front() {
            for &rider in &used_by[cur] {
                if !std::mem::replace(&mut seen[rider], true) {
                    end = end.max(own_end[rider]);
                    queue.push_back(rider);
                }
            }
        }
        active_until[n] = end;
    }
    let mut own_steps = vec![0.0_f64; body_count];
    let mut own_span = vec![0.0_f64; body_count];
    let mut group_steps = vec![0.0_f64; body_count];
    for &(n, l) in &live {
        let end = active_until[n];
        let span = Time::from_seconds(end).since(l.at).max(0.0);
        let steps = span / l.step;
        own_steps[n] = steps;
        own_span[n] = span;
        if coupled[n] {
            let r = root(&mut parent, n);
            group_steps[r] = group_steps[r].max(steps);
        }
    }
    let partner_pos =
        |j: usize| spec.bodies.get(j).and_then(|b| b.motion.as_live()).map(|l| l.state.position);
    let mut masses = vec![0.0_f64; body_count];
    let mut group_energy2 = vec![0.0_f64; body_count];
    let mut group_force = vec![0.0_f64; body_count];
    let mut own_energy2 = vec![0.0_f64; body_count];
    let mut own_force = vec![0.0_f64; body_count];
    for &(n, l) in &live {
        if !(l.is_stepped() || coupled[n]) {
            continue;
        }
        let body = &spec.bodies[n];
        let mass = body.mass_in(spec).map_err(|e| format!("bodies[{n}]: {e}"))?;
        if !(mass.is_finite() && mass > 0.0) {
            return Err(format!(
                "bodies[{n}]: a stepped live body must have positive mass (got {mass} kg; check its \
                 material density and pitch, or its `mass`)"
            ));
        }
        masses[n] = mass;
        if coupled[n] {
            let r = root(&mut parent, n);
            let (pe2, pull) = l.spring_energy_and_pull(&partner_pos);
            let v0 = vec_norm(l.state.velocity);
            let e2 = mass * v0 * v0 + pe2;
            let f = mass * crate::spec::limits::GRAVITY.1 + peak_force_sum(&l.law.forces) + pull;
            own_energy2[n] = e2;
            own_force[n] = f;
            group_energy2[r] += e2;
            group_force[r] += f;
        }
    }
    let mut held = 0.0_f64;
    for &(n, l) in &live {
        let trans_stepped = !l.is_flight() || coupled[n];
        let rot_stepped = !l.is_constant_spin();
        if !(trans_stepped || rot_stepped) {
            continue;
        }
        let at = format!("bodies[{n}].motion.Live");
        let end = active_until[n];
        let trans_steps = if coupled[n] { group_steps[root(&mut parent, n)] } else { own_steps[n] };
        let steps_needed = own_steps[n].max(if trans_stepped { trans_steps } else { 0.0 });
        if steps_needed > MAX_TRACK_STEPS as f64 {
            return Err(format!(
                "{at}.step: {steps_needed:.0} steps from the spawn to {end} s; a stepped body holds at \
                 most {MAX_TRACK_STEPS} (a coarser step, a `vanishes`, or gravity alone, which is a closed \
                 form with no steps)"
            ));
        }
        if trans_stepped {
            held += trans_steps * 80.0;
        }
        if rot_stepped {
            held += own_steps[n] * 104.0;
        }
        let extra = if coupled[n] {
            let r = root(&mut parent, n);
            ((group_energy2[r] - own_energy2[n]).max(0.0), (group_force[r] - own_force[n]).max(0.0))
        } else {
            (0.0, 0.0)
        };
        l.resolved_with(
            &format!("bodies[{n}].motion"),
            masses[n],
            own_span[n].max(l.step),
            &partner_pos,
            extra,
        )?;
    }
    if held > MAX_TRACK_BYTES as f64 {
        return Err(format!(
            "bodies: the live bodies' tracks would hold {:.2} GB (at most {:.2} GB in all, whatever their number): \
             a coarser step or an earlier `vanishes` for some of them",
            held / 1.0e9,
            MAX_TRACK_BYTES as f64 / 1.0e9
        ));
    }
    Ok(())
}

/// Gravity alone, written out so that a test can write the same: with `τ` seconds after the
/// spawn, `x = x₀ + v₀·τ + ½·g·τ·τ` (that order) and `v = v₀ + g·τ`, `g` pointing down. One
/// rounding of the expression whatever the duration. Returns `(position, velocity)`.
#[must_use]
pub fn flight(state: &LiveState, gravity: f64, tau: f64) -> ([f64; 3], [f64; 3]) {
    let [x, y, z] = state.position;
    let [vx, vy, vz] = state.velocity;
    let position = [x + vx * tau, y + vy * tau, z + vz * tau + 0.5 * -gravity * tau * tau];
    let velocity = [vx, vy, vz + -gravity * tau];
    (position, velocity)
}

/// The turn of a body at a constant spin: `exp(½ω·τ)` applied to the orientation at the spawn,
/// the angle reduced exactly (in turns, [`cav_core::time::turns`]) and the sine and cosine
/// portable ([`cav_core::trig`]).
#[must_use]
pub fn closed_rotation(state: &LiveState, tau: f64) -> Quat {
    let q0 = state.quat();
    let w = state.spin;
    let rate = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    if rate == 0.0 || tau == 0.0 {
        return q0;
    }
    // Half the angle |ω|·τ, in turns: frequency |ω|/4π hertz for τ seconds.
    let half = turns(rate / (2.0 * std::f64::consts::TAU), Time::from_seconds(tau));
    let (s, c) = sin_cos_turns(half);
    let r = Quat { w: c, x: s * w[0] / rate, y: s * w[1] / rate, z: s * w[2] / rate };
    r.mul(q0).normalised()
}

/// The bound on what a live body's stepped track leaves wrong in the read, as a source: read
/// through the flight (the quadrature's weights are positive), it gives radians (the module's
/// point-mass bound).
pub struct LiveBound<'a, P: Fn(Time) -> Vec3 + Sync, E: Fn(Time) -> f64 + Sync> {
    /// Kilograms.
    pub mass: f64,
    /// The bounding sphere's radius of the body, metres.
    pub reach: f64,
    /// Where its centre is, as the read has it.
    pub position: &'a P,
    /// The error of the pose at a time, metres: the position's plus `reach` times the rotation's.
    pub error: &'a E,
    /// When the body exists, as [`cav_core::forward::Mass`]'s field.
    pub exists: (Time, Time),
    /// Times at which the body's motion is not smooth.
    pub breaks: Vec<Time>,
}

impl<P: Fn(Time) -> Vec3 + Sync, E: Fn(Time) -> f64 + Sync> Source for LiveBound<'_, P, E> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        if !(time >= self.exists.0 && time < self.exists.1) {
            return [0.0; 2];
        }
        let delta = (self.error)(time);
        if delta == 0.0 {
            return [0.0; 2];
        }
        let offset = (self.position)(time) - tower;
        let across = offset.x * offset.x + offset.y * offset.y;
        heights.map(|height| {
            let r = |arm: f64| {
                let above = height + arm - offset.z;
                // The distance to the bounding sphere, never less than a millimetre.
                ((across + above * above).sqrt() - self.reach).max(1.0e-3)
            };
            let (rl, ru) = (r(lower), r(upper));
            self.mass * delta * (1.0 / (rl * rl) + 1.0 / (ru * ru))
        })
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        out.extend(self.breaks.iter().copied().filter(|b| *b > from && *b < to));
    }
}
