//! Road kinematics: where a vehicle on a lane is, how fast, which way it points and how its wheels
//! and trailer are turned (TASK-S6-25; the research is `docs/research/vehicles.md` §4.1, §4.2 and
//! §7, tasks K1 to K4).
//!
//! ## What this is for
//! A lane is a path of the motion tree ([`crate::Motion::Path`]: a polyline with rounded corners,
//! a Catmull–Rom curve or Bézier pieces). A car driven along it must not go through a 15 m arc at
//! 20 m/s, must slow down for it by a rate a person would call comfortable, and must stop where it
//! is told to. This module turns a lane and a vehicle class into that drive:
//!
//! - [`Limits`]: the class's cruise ceiling, acceleration, braking, jerk, lateral acceleration
//!   and steering lock, each with its source in the table's comments;
//! - [`Lane`]: the path with its signed curvature and heading, built from a motion tree's `Path`;
//! - [`Drive::plan`]: a **jerk-limited** speed profile along the lane (piecewise constant jerk, so
//!   every piece is a cubic polynomial in time and the position is exact to rounding), slowed for
//!   every bend to the cornering speed `v = √(a_lat / κ)`, stopping at the end and at any listed
//!   junction stops for their dwell;
//! - [`Drive::state`]: at a time, the rear axle's position and heading, the front wheels' steering
//!   angle `δ = atan(L κ)`, the centre of mass's side-slip angle `β = atan(l_r κ)`, and the
//!   lateral and longitudinal acceleration (which [`Drive::attitude`], TASK-S6-26, turns into
//!   pitch and roll);
//! - [`Articulation`]: a tractor and semi-trailer in a steady turn (hitch angle, off-tracking),
//!   **refusing** a radius too tight for the trailer to follow.
//!
//! ## The model, and its limits
//! The **kinematic bicycle** whose reference point is the **rear axle** (research §4.1): the
//! lane is the rear axle's path, the vehicle points along the path's tangent, and
//! `ψ̇ = v tan δ / L` exactly. The centre of mass, `l_r` ahead of the rear axle, then moves in a
//! direction `β = atan(l_r κ) = atan(l_r tan δ / L)` off the heading (Kong 2015's `β` for this
//! reference point). There are no tyre forces: the model is valid up to a lateral acceleration
//! of about 0.5 µg = 4 m/s² (Polack 2017, read), and no class here is allowed above it. The
//! road is taken as flat for the heading and the bicycle (`z` of the lane moves the position
//! only); the lane's slope is [`Lane::grade`] and its pitch is
//! [`Drive::attitude`]'s (TASK-S6-26). The trailer is **quasi-steady**: it takes the
//! hitch angle of the curvature the tractor is on now, with no lag (a real trailer needs about
//! its own length of road to settle), so a rapid change of curvature makes the trailer jump
//! where a real one would swing; recorded in `docs/slices/S6.md` §7.
//!
//! ## Frames and units
//! The lane's frame: east, north, up, metres; heading is the azimuth from east (+x) towards north
//! (+y), radians, counter-clockwise; curvature is signed, positive when the lane turns **left**
//! (towards +y when heading east), 1/m; speeds m/s; accelerations m/s²; jerk m/s³; time seconds
//! from the drive's own start (the `start` of its [`Request`] is on the scene's clock).
//! Distance `s` is the arc length along the lane from its first point.
//!
//! ## What it may depend on
//! The crate's own [`crate::vehicle`] (for a class's wheelbase and centre of mass) and the
//! private path geometry [`crate::curve`]. No files, no clock, no threads: every function is pure,
//! and the same lane and request give the same bits on one platform and any thread count. **Not yet
//! across platforms**: the heading, the steering and the centre use the platform's `atan2`, `atan`,
//! `sin` and `cos` (the lane's own arcs use `cav_core::trig`); when a drive joins the read they move to
//! the portable routines.
//!
//! ## What is not here yet
//! Junction stops are a list of distances and dwells in the [`Request`]; when TASK-S29-06's
//! events exist, a stop can come from one. Following another vehicle (IDM) needs neighbours'
//! state, which independent keyed members of a population do not have, and is left to a later
//! task (research §4.2). The profile is not yet a [`crate::Motion`] node: the pose a vehicle
//! needs comes from [`Drive::state`] and the wiring into the read is the population's (TASK-S6-01).

use crate::curve::{Route, Through};
use crate::motion::Motion;
use crate::motion_tree::CurveKind;
use crate::vehicle::VehicleClass;
use crate::vehicle::attitude::{Attitude, AttitudeError, Suspension};

#[cfg(test)]
mod tests;

type V = [f64; 3];

/// A road model that cannot be built or driven, in words.
#[derive(Clone, Debug, PartialEq)]
pub struct RoadError(pub String);

impl std::fmt::Display for RoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RoadError {}

fn err<T>(text: String) -> Result<T, RoadError> {
    Err(RoadError(text))
}

/// The limits one class of vehicle drives within. Every number of the table
/// ([`Limits::of_class`]) says whether it is read from a source or assumed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// The fastest the class cruises, m/s: a scene's cruise speed may be lower, never higher.
    pub speed: f64,
    /// The acceleration it speeds up with, m/s² (SUMO's `accel`, read, "convenient values, not
    /// maxima").
    pub accel: f64,
    /// The deceleration it slows down with when it has the choice, m/s² (assumed: 3 m/s² for a
    /// car, below SUMO's 4.5; a bus's is for standing passengers).
    pub brake: f64,
    /// The deceleration of an emergency stop, m/s² (the Highway Code's 6.5 for a car, derived;
    /// UN R13's 5.0 m/s² type-0 floor for heavy vehicles, read; SUMO's for two wheels, read).
    pub emergency: f64,
    /// The jerk the acceleration changes at, m/s³; `f64::INFINITY` for none (a stop of constant
    /// deceleration, research K2). The tables use DMRB CD 109's 0.6 m/s³ (read, as a limit for
    /// transitions; taken as the drive's jerk limit: assumed).
    pub jerk: f64,
    /// The lateral acceleration a bend is driven at, m/s²: a car 2 m/s² (research §4.2), a bus
    /// 0.1 g, a heavy lorry 1 m/s² (assumed). Never above [`MAX_LATERAL`].
    pub lateral: f64,
    /// The steering lock of the front wheels, radians (the MAN truck's 39° is read; the rest are
    /// assumed alike for the class).
    pub steer: f64,
}

/// The lateral acceleration above which the kinematic bicycle is not valid, m/s²: 0.5 µg for
/// µ = 0.8 (Polack et al. 2017, read, "errors can become very large" above).
pub const MAX_LATERAL: f64 = 4.0;

impl Limits {
    /// The table: one class's limits (research §4.2).
    #[must_use]
    pub fn of_class(class: VehicleClass) -> Self {
        let deg = std::f64::consts::PI / 180.0;
        // (speed ceiling, accel, brake, emergency, lateral, steer lock). The ceilings are IDM's 120 km/h
        // free speed (Treiber 2000, read) for the light vehicles, the 25 m/s limiter of heavy
        // vehicles (secondary), and 30 km/h (assumed) for the bicycle.
        let (speed, accel, brake, emergency, lateral, steer) = match class {
            VehicleClass::Hatchback
            | VehicleClass::Saloon
            | VehicleClass::Suv
            | VehicleClass::ElectricHatchback
            | VehicleClass::Supermini
            | VehicleClass::Van => (33.3, 2.6, 3.0, 6.5, 2.0, 35.0 * deg),
            VehicleClass::Bus => (25.0, 1.2, 1.5, 5.0, 0.981, 39.0 * deg),
            VehicleClass::RigidLorry => (25.0, 1.3, 2.5, 5.0, 1.0, 39.0 * deg),
            VehicleClass::ArticulatedLorry => (25.0, 1.0, 2.5, 5.0, 1.0, 39.0 * deg),
            VehicleClass::Motorbike => (33.3, 6.0, 3.0, 10.0, 2.0, 30.0 * deg),
            VehicleClass::Bicycle => (8.3, 1.2, 2.0, 7.0, 2.0, 40.0 * deg),
        };
        Self { speed, accel, brake, emergency, jerk: 0.6, lateral, steer }
    }

    /// The same limits with no jerk limit: a constant-deceleration stop.
    #[must_use]
    pub const fn without_jerk(self) -> Self {
        Self { jerk: f64::INFINITY, ..self }
    }

    /// The limits of a vehicle whose bends are not capped: a **control** for the tests, never a
    /// setting a scene should use.
    #[must_use]
    pub const fn without_cornering(self) -> Self {
        Self { lateral: f64::INFINITY, ..self }
    }

    /// Checks every number is usable.
    ///
    /// # Errors
    /// In words: a limit that is not positive, a lateral acceleration above [`MAX_LATERAL`], a
    /// steering lock of 90° or more, or an emergency deceleration below the comfortable one.
    pub fn check(&self) -> Result<(), RoadError> {
        let positive = [
            ("speed", self.speed),
            ("accel", self.accel),
            ("brake", self.brake),
            ("emergency", self.emergency),
            ("jerk", self.jerk),
            ("lateral", self.lateral),
            ("steer", self.steer),
        ];
        for (name, v) in positive {
            if v.is_nan() || v <= 0.0 {
                return err(format!("limit `{name}` is {v}; every limit must be a positive number"));
            }
        }
        if !self.speed.is_finite() || !self.accel.is_finite() || !self.brake.is_finite() {
            return err("speed, accel and brake limits must be finite".to_string());
        }
        if self.lateral > MAX_LATERAL && self.lateral.is_finite() {
            return err(format!(
                "lateral limit {} m/s² is above {MAX_LATERAL} m/s², where the bicycle model is not valid",
                self.lateral
            ));
        }
        if self.steer >= std::f64::consts::FRAC_PI_2 {
            return err(format!("steering lock {} rad is not below a right angle", self.steer));
        }
        if self.emergency < self.brake {
            return err(format!(
                "emergency braking {} m/s² is gentler than comfortable braking {} m/s²",
                self.emergency, self.brake
            ));
        }
        Ok(())
    }
}

/// The distance to stop from `speed` at a constant deceleration `decel` with the acceleration
/// ramped at `jerk`: `v²/2b + v b/2j`, metres (`jerk` infinite: `v²/2b`; research K2).
#[must_use]
pub fn stopping_distance(speed: f64, decel: f64, jerk: f64) -> f64 {
    change_distance(speed, 0.0, decel, jerk)
}

/// Time to change the speed by `delta ≥ 0` at most `a` and jerk `j` with the acceleration ramped
/// up and down (a trapezoid of acceleration, or a triangle when `delta < a²/j`), seconds.
fn change_time(delta: f64, a: f64, j: f64) -> f64 {
    if delta >= a * a / j { delta / a + a / j } else { 2.0 * (delta / j).sqrt() }
}

/// The distance covered while the speed changes from `x` to `y` as above: the acceleration
/// profile is symmetric, so the mean speed `(x + y)/2` holds for the whole time. `a` is the limit
/// of the direction of the change, in the [`Limits`] sense.
fn change_distance(x: f64, y: f64, a: f64, j: f64) -> f64 {
    0.5 * (x + y) * change_time((y - x).abs(), a, j)
}

fn span(x: f64, y: f64, lim: &Limits) -> f64 {
    change_distance(x, y, if y >= x { lim.accel } else { lim.brake }, lim.jerk)
}

/// The largest `x` in `[lo, hi]` with `ok(x)` for a monotone `ok` that is true at `lo`.
fn largest(lo: f64, hi: f64, ok: impl Fn(f64) -> bool) -> f64 {
    if ok(hi) {
        return hi;
    }
    let (mut a, mut b) = (lo, hi);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if ok(m) {
            a = m;
        } else {
            b = m;
        }
        if b - a <= 1.0e-15 * hi.max(1.0) {
            break;
        }
    }
    a
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn norm(a: V) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// A lane: the rear axle's path, with its signed curvature.
#[derive(Clone, Debug)]
pub struct Lane {
    route: Route,
    /// The distances of the route's piece boundaries, metres, ends included.
    edges: Vec<f64>,
    /// An upper bound on `|κ|` over each piece, 1/m: exact for a line and an arc, **certified**
    /// for a cubic (branch and bound, within [`CURVATURE_TOLERANCE`] of the largest found).
    bound: Vec<f64>,
}

/// The relative slack of a cubic piece's curvature bound: the bound is at most this much above
/// the largest curvature it found.
const CURVATURE_TOLERANCE: f64 = 1.0e-3;
/// A turn of the tangent across a joint above which the lane has a corner: the length of the
/// difference of the two unit tangents (a chord, equal to the angle in radians to 1e-12).
const CORNER: f64 = 1.0e-6;

impl Lane {
    /// A lane through `points` (a Bézier lane's controls too), metres.
    ///
    /// # Errors
    /// In words: too few points, neighbours that coincide, a corner arc that does not fit, or a
    /// **sharp corner** (a polyline with `corners` 0 and a turn, or a Bézier join that is not
    /// smooth): a vehicle cannot turn through it, so the lane must round it.
    pub fn from_points(points: &[V], curve: CurveKind, corners: f64) -> Result<Self, RoadError> {
        let through = match curve {
            CurveKind::Polyline => Through::Polyline,
            CurveKind::CatmullRom => Through::CatmullRom,
            CurveKind::Bezier => Through::Bezier,
        };
        let radii = vec![corners; points.len()];
        let route = Route::new(points, through, &radii).map_err(RoadError)?;
        let mut edges = vec![0.0];
        edges.extend(route.joints());
        edges.push(route.length());
        let bound: Vec<f64> = edges
            .windows(2)
            .map(|w| route.curvature_bound(0.5 * (w[0] + w[1]), CURVATURE_TOLERANCE))
            .collect();
        if let Some(k) = bound.iter().position(|b| !b.is_finite()) {
            return err(format!(
                "the lane's curvature cannot be bounded between {:.2} m and {:.2} m: the curve has a cusp or a loop \
                 too tight to drive; move its points apart",
                edges[k],
                edges[k + 1]
            ));
        }
        let lane = Self { route, edges, bound };
        for &joint in &lane.route.joints() {
            let (before, after) = (lane.route.tangent(joint - 1.0e-9), lane.route.tangent(joint));
            let turn = norm(sub(after, before));
            if turn > CORNER {
                return err(format!(
                    "the lane turns by {turn:.3e} rad at {joint:.3} m with no arc: a vehicle cannot take a sharp corner; \
                     give the path a corner radius"
                ));
            }
        }
        Ok(lane)
    }

    /// The lane a motion's `Path` is.
    ///
    /// # Errors
    /// The motion is not a `Path`, or [`Lane::from_points`] refuses it.
    pub fn from_motion(motion: &Motion) -> Result<Self, RoadError> {
        match motion {
            Motion::Path { points, curve, corners, .. } => {
                let points: Vec<V> = points.iter().map(|p| p.0).collect();
                Self::from_points(&points, *curve, *corners)
            }
            _ => {
                err("a lane is a `Path` motion (a polyline, a Catmull–Rom curve or Bézier pieces)"
                    .to_string())
            }
        }
    }

    /// The length, metres.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.route.length()
    }

    /// The point `s` metres along the lane (clamped to its ends), metres.
    #[must_use]
    pub fn position(&self, s: f64) -> V {
        self.route.at(s)
    }

    /// The heading at `s`, radians counter-clockwise from east.
    #[must_use]
    pub fn heading(&self, s: f64) -> f64 {
        let t = self.route.tangent(s);
        t[1].atan2(t[0])
    }

    /// The signed curvature at `s`, 1/m: positive when the lane turns left, and the length of
    /// the tangent's turning rate. A joint takes the piece after it.
    #[must_use]
    pub fn curvature(&self, s: f64) -> f64 {
        let (t, k) = (self.route.tangent(s), self.route.turning(s));
        let magnitude = norm(k);
        let left = t[0] * k[1] - t[1] * k[0];
        if left < 0.0 { -magnitude } else { magnitude }
    }

    /// The slope of the lane at `s`, radians, uphill positive: `atan2(t_z, √(t_x² + t_y²))` of
    /// the unit tangent `t` (zero on a flat lane). The vehicle's pitch on a slope; the heading and
    /// the bicycle above stay flat.
    #[must_use]
    pub fn grade(&self, s: f64) -> f64 {
        let t = self.route.tangent(s);
        t[2].atan2(t[0].hypot(t[1]))
    }

    /// The distances of the lane's piece boundaries, metres, ends included.
    fn boundaries(&self) -> Vec<f64> {
        self.edges.clone()
    }

    /// An upper bound on `|κ|` over `[lo, hi]`, 1/m: that of the piece holding the middle (so a
    /// stop inside a cubic piece does not change it).
    fn curvature_max(&self, lo: f64, hi: f64) -> f64 {
        let mid = 0.5 * (lo + hi);
        let k = self.edges.partition_point(|&e| e <= mid).saturating_sub(1).min(self.bound.len() - 1);
        self.bound[k]
    }

    /// The smallest radius of curvature of the lane, metres (`f64::INFINITY` for a straight lane).
    #[must_use]
    pub fn min_radius(&self) -> f64 {
        let worst = self.bound.iter().copied().fold(0.0, f64::max);
        if worst > 0.0 { 1.0 / worst } else { f64::INFINITY }
    }
}

/// The vehicle that drives a lane: its limits and the two lengths of its bicycle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chassis {
    /// What it may do.
    pub limits: Limits,
    /// The wheelbase `L`, metres: the front axle to the rear axle.
    pub wheelbase: f64,
    /// The distance from the rear axle forward to the centre of mass `l_r`, metres (the front
    /// axle's share of the weight times `L`).
    pub rear_to_centre: f64,
}

impl Chassis {
    /// The chassis of one of the 11 classes: its wheelbase and its centre of mass from the
    /// class's layout of parts. **The articulated lorry's** is the tractor's bicycle with the
    /// reference at its rear axle (`l_r` 0): the combination's centre of mass is not a point of
    /// one rigid body, and the trailer is [`Articulation`]'s.
    #[must_use]
    pub fn of_class(class: VehicleClass) -> Self {
        let spec = crate::vehicle::classes::spec(class);
        let rear_to_centre = if class == VehicleClass::ArticulatedLorry {
            0.0
        } else {
            // The vehicle frame's origin is under the front axle, x forward: the rear axle is at −L.
            spec.properties().centre[0] + spec.wheelbase
        };
        Self { limits: Limits::of_class(class), wheelbase: spec.wheelbase, rear_to_centre }
    }
}

/// What a drive is asked to do.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    /// The speed it cruises at on a straight, m/s, up to the class's ceiling.
    pub cruise: f64,
    /// The speed at the lane's first point, m/s (a vehicle that appears on the lane at the drive's
    /// start; 0 for one that sets off).
    pub start_speed: f64,
    /// The speed at the lane's last point, m/s (0: it stops there).
    pub end_speed: f64,
    /// Junction stops: `(distance along the lane, dwell)`, metres and seconds. The vehicle stops
    /// exactly there and stays for the dwell. Order is free.
    pub stops: Vec<(f64, f64)>,
    /// When it sets off, on the scene's clock, seconds.
    pub start: f64,
}

impl Request {
    /// A vehicle that sets off from rest at time 0, cruises at `cruise` and stops at the end.
    #[must_use]
    pub const fn cruising(cruise: f64) -> Self {
        Self { cruise, start_speed: 0.0, end_speed: 0.0, stops: Vec::new(), start: 0.0 }
    }
}

/// One piece of constant jerk of the speed profile.
#[derive(Clone, Copy, Debug)]
struct Seg {
    t0: f64,
    s0: f64,
    v0: f64,
    a0: f64,
    jerk: f64,
    dur: f64,
}

impl Seg {
    /// Distance, speed and acceleration `dt` seconds into the piece.
    fn at(&self, dt: f64) -> (f64, f64, f64) {
        let s = self.s0 + self.v0 * dt + 0.5 * self.a0 * dt * dt + self.jerk * dt * dt * dt / 6.0;
        let v = self.v0 + self.a0 * dt + 0.5 * self.jerk * dt * dt;
        (s, v, self.a0 + self.jerk * dt)
    }
}

/// The speed profile builder: pieces end to end, the running state at their end.
struct Builder {
    segs: Vec<Seg>,
    t: f64,
    s: f64,
    v: f64,
}

impl Builder {
    fn push(&mut self, dur: f64, a0: f64, jerk: f64) {
        if dur <= 0.0 {
            return;
        }
        let seg = Seg { t0: self.t, s0: self.s, v0: self.v, a0, jerk, dur };
        let (s, v, _) = seg.at(dur);
        self.segs.push(seg);
        self.t += dur;
        self.s = s;
        self.v = v;
    }

    /// Changes the speed to `to` with the limits' acceleration (or braking) and jerk, ending with
    /// zero acceleration.
    fn change(&mut self, to: f64, lim: &Limits) {
        let delta = to - self.v;
        if delta == 0.0 {
            return;
        }
        let sigma = delta.signum();
        let a = if delta > 0.0 { lim.accel } else { lim.brake };
        let (j, magnitude) = (lim.jerk, delta.abs());
        if magnitude >= a * a / j {
            let ramp = a / j;
            self.push(ramp, 0.0, sigma * j);
            self.push(magnitude / a - ramp, sigma * a, 0.0);
            self.push(ramp, sigma * a, -sigma * j);
        } else {
            let half = (magnitude / j).sqrt();
            self.push(half, 0.0, sigma * j);
            self.push(half, sigma * j * half, -sigma * j);
        }
        self.v = to;
    }
}

/// A lane driven by a vehicle: the plan and the way to read it at a time.
#[derive(Clone, Debug)]
pub struct Drive {
    lane: Lane,
    chassis: Chassis,
    segs: Vec<Seg>,
    start: f64,
    start_speed: f64,
}

/// Where a vehicle on a lane is at one time (see the module's frames).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    /// Time on the scene's clock, seconds.
    pub time: f64,
    /// Distance along the lane, metres.
    pub distance: f64,
    /// Speed along the lane, m/s.
    pub speed: f64,
    /// Acceleration along the lane, m/s² (negative when slowing).
    pub accel: f64,
    /// The rear axle, metres.
    pub position: V,
    /// The heading, radians counter-clockwise from east.
    pub heading: f64,
    /// The lane's signed curvature, 1/m.
    pub curvature: f64,
    /// The steering angle of the front wheels, radians, positive left: `atan(L κ)`.
    pub steer: f64,
    /// The side-slip angle of the centre of mass, radians: `atan(l_r κ)`. Its velocity points at
    /// `heading + beta`.
    pub beta: f64,
    /// The heading's rate, rad/s: `v κ`.
    pub yaw_rate: f64,
    /// The lateral (centripetal) acceleration, m/s², positive to the left: `v² κ`.
    pub lateral: f64,
    /// The centre of mass, metres (on the horizontal forward axis from the rear axle).
    pub centre: V,
}

impl Drive {
    /// Plans the drive of `chassis` along `lane`.
    ///
    /// The speed is capped in each stretch of the lane by `min(cruise, √(a_lat / κ_max))` (the
    /// stretch's largest curvature), raised from rest and lowered to each cap by the
    /// jerk-limited changes of speed of [`Limits`], at the latest distance that lets it arrive at
    /// the cap's start: a forward pass limits what can be reached by accelerating, a backward pass
    /// what can be braked from. Where a stretch is too short to reach its cap the speed peaks lower,
    /// found by bisection to 1e-15 of the cap.
    ///
    /// # Errors
    /// In words: limits that [`Limits::check`] refuses, a cruise speed above the class's ceiling,
    /// a bend whose steering angle `atan(L κ)` is beyond the lock (with its radius and distance),
    /// a stop outside the lane or a start or end speed above what the lane allows there.
    pub fn plan(lane: &Lane, chassis: &Chassis, request: &Request) -> Result<Self, RoadError> {
        let lim = &chassis.limits;
        lim.check()?;
        if !(request.cruise > 0.0 && request.cruise <= lim.speed) {
            return err(format!(
                "cruise speed {} m/s is outside (0, {}] m/s, the class's ceiling",
                request.cruise, lim.speed
            ));
        }
        let length = lane.length();
        // Boundaries: the lane's pieces and the stops, merged to within a nanometre.
        let mut cuts: Vec<(f64, Option<f64>)> = lane.boundaries().into_iter().map(|s| (s, None)).collect();
        for &(at, dwell) in &request.stops {
            if !(0.0..=length).contains(&at) || !at.is_finite() || !(dwell >= 0.0 && dwell.is_finite()) {
                return err(format!(
                    "a stop at {at} m for {dwell} s: the distance must be on the lane (0 to {length:.3} m) and the dwell not negative"
                ));
            }
            cuts.push((at, Some(dwell)));
        }
        cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut bounds: Vec<(f64, Option<f64>)> = Vec::with_capacity(cuts.len());
        for (s, d) in cuts {
            match bounds.last_mut() {
                Some(last) if s - last.0 < 1.0e-9 => last.1 = last.1.or(d).map(|x| x.max(d.unwrap_or(0.0))),
                _ => bounds.push((s, d)),
            }
        }
        // The cap of each zone between bounds, and the steering it needs.
        let mut caps = Vec::with_capacity(bounds.len() - 1);
        for w in bounds.windows(2) {
            let kappa = lane.curvature_max(w[0].0, w[1].0);
            let steer = (chassis.wheelbase * kappa).atan();
            if steer > lim.steer {
                return err(format!(
                    "the lane bends with radius {:.2} m near {:.1} m: that takes {:.1}° of steering, past this class's lock of {:.1}°",
                    1.0 / kappa,
                    w[0].0,
                    steer.to_degrees(),
                    lim.steer.to_degrees()
                ));
            }
            caps.push(if kappa > 0.0 {
                request.cruise.min((lim.lateral / kappa).sqrt())
            } else {
                request.cruise
            });
        }
        let n = bounds.len();
        // Speed at each bound.
        let mut x = vec![0.0; n];
        for (k, xk) in x.iter_mut().enumerate() {
            let before = if k > 0 { caps[k - 1] } else { f64::INFINITY };
            let after = if k + 1 < n { caps[k] } else { f64::INFINITY };
            *xk = if bounds[k].1.is_some() { 0.0 } else { before.min(after) };
        }
        let ends = [(0, request.start_speed, "start"), (n - 1, request.end_speed, "end")];
        for (k, speed, what) in ends {
            if speed < 0.0 || !speed.is_finite() {
                return err(format!("{what} speed {speed} m/s is not a speed"));
            }
            if bounds[k].1.is_some() && speed > 0.0 {
                return err(format!("a stop at the {what} of the lane, but the {what} speed is {speed} m/s"));
            }
            if speed > x[k] {
                return err(format!(
                    "{what} speed {speed} m/s is above the {:.3} m/s the lane's first bend (or the cruise) allows there",
                    x[k]
                ));
            }
            x[k] = speed;
        }
        let zone = |k: usize| bounds[k + 1].0 - bounds[k].0;
        for k in 0..n - 1 {
            let (len, cap, from) = (zone(k), caps[k], x[k]);
            let reach = largest(from, cap, |y| span(from, y, lim) <= len);
            x[k + 1] = x[k + 1].min(reach);
        }
        for k in (0..n - 1).rev() {
            let (len, cap, to) = (zone(k), caps[k], x[k + 1]);
            let reach = largest(to, cap, |y| span(y, to, lim) <= len);
            x[k] = x[k].min(reach);
        }
        // The passes may have lowered the ends below what was asked: refuse, never quietly replace.
        if x[0] < request.start_speed - 1.0e-9 {
            return err(format!(
                "start speed {} m/s cannot be braked to the next stop or bend within the lane: at most {:.3} m/s can (stopping distance {:.2} m, lane {:.2} m)",
                request.start_speed,
                x[0],
                stopping_distance(request.start_speed, lim.brake, lim.jerk),
                length
            ));
        }
        if x[n - 1] < request.end_speed - 1.0e-9 {
            return err(format!(
                "end speed {} m/s cannot be reached within the lane: at most {:.3} m/s can",
                request.end_speed,
                x[n - 1]
            ));
        }
        // The pieces.
        let mut b = Builder { segs: Vec::new(), t: 0.0, s: 0.0, v: x[0] };
        for k in 0..n - 1 {
            if let Some(dwell) = bounds[k].1 {
                b.push(dwell, 0.0, 0.0);
            }
            let (len, cap, from, to) = (zone(k), caps[k], x[k], x[k + 1]);
            let lowest = from.max(to);
            let distance = |p: f64| span(from, p, lim) + span(p, to, lim);
            let peak = largest(lowest, cap, |p| distance(p) <= len);
            b.change(peak, lim);
            let cruise = (len - distance(peak)).max(0.0);
            if peak > 0.0 {
                b.push(cruise / peak, 0.0, 0.0);
            }
            b.change(to, lim);
        }
        if let Some(dwell) = bounds[n - 1].1 {
            b.push(dwell, 0.0, 0.0);
        }
        Ok(Self {
            lane: lane.clone(),
            chassis: *chassis,
            segs: b.segs,
            start: request.start,
            start_speed: request.start_speed,
        })
    }

    /// [`Drive::plan`] for a tractor with a trailer: refuses a lane the trailer cannot follow
    /// ([`Articulation::check_lane`]) as well. Plain `plan` does not know of the trailer.
    ///
    /// # Errors
    /// The trailer's refusal, or `plan`'s.
    pub fn plan_articulated(
        lane: &Lane,
        chassis: &Chassis,
        trailer: &Articulation,
        request: &Request,
    ) -> Result<Self, RoadError> {
        trailer.check_lane(lane)?;
        Self::plan(lane, chassis, request)
    }

    /// The lane driven.
    #[must_use]
    pub const fn lane(&self) -> &Lane {
        &self.lane
    }

    /// The vehicle driving.
    #[must_use]
    pub const fn chassis(&self) -> &Chassis {
        &self.chassis
    }

    /// How long the drive takes from setting off to stopping at the end, seconds.
    #[must_use]
    pub fn duration(&self) -> f64 {
        self.segs.last().map_or(0.0, |s| s.t0 + s.dur)
    }

    /// The times, on the scene's clock, at which the profile's jerk changes: where the speed's
    /// slope has a kink, for the read's quadrature to cut at. Sorted, the ends included.
    #[must_use]
    pub fn kinks(&self) -> Vec<f64> {
        let mut out: Vec<f64> = self.segs.iter().map(|s| self.start + s.t0).collect();
        out.push(self.start + self.duration());
        out
    }

    /// Distance, speed and acceleration along the lane `tau` seconds after setting off.
    fn profile(&self, tau: f64) -> (f64, f64, f64) {
        let Some(last) = self.segs.last() else { return (0.0, 0.0, 0.0) };
        if tau <= 0.0 {
            return (0.0, self.start_speed.min(self.segs[0].v0), 0.0);
        }
        if tau >= last.t0 + last.dur {
            let (s, v, _) = last.at(last.dur);
            return (s.min(self.lane.length()), v, 0.0);
        }
        let k = self.segs.partition_point(|s| s.t0 <= tau).saturating_sub(1);
        self.segs[k].at(tau - self.segs[k].t0)
    }

    /// The vehicle's state at `time` on the scene's clock: waiting at the lane's start before
    /// the drive's `start`, at rest at its end after the last piece.
    #[must_use]
    pub fn state(&self, time: f64) -> State {
        let (distance, speed, accel) = self.profile(time - self.start);
        let curvature = self.lane.curvature(distance);
        let heading = self.lane.heading(distance);
        let position = self.lane.position(distance);
        let (wheelbase, lr) = (self.chassis.wheelbase, self.chassis.rear_to_centre);
        let centre = [position[0] + lr * heading.cos(), position[1] + lr * heading.sin(), position[2]];
        State {
            time,
            distance,
            speed,
            accel,
            position,
            heading,
            curvature,
            steer: (wheelbase * curvature).atan(),
            beta: (lr * curvature).atan(),
            yaw_rate: speed * curvature,
            lateral: speed * speed * curvature,
            centre,
        }
    }
}

impl Drive {
    /// The body's steady attitude at `time` (TASK-S6-26): the pitch and roll of `suspension` under
    /// this drive's longitudinal and lateral acceleration then, and the lane's slope there. See
    /// [`Attitude::steady`] for the signs; the closed form, with no lag (the second-order live
    /// filter waits for TASK-S29).
    ///
    /// # Errors
    /// A [`Suspension::check`] refusal.
    pub fn attitude(&self, time: f64, suspension: &Suspension) -> Result<Attitude, AttitudeError> {
        let state = self.state(time);
        Attitude::steady(suspension, state.accel, state.lateral, self.lane.grade(state.distance))
    }
}

/// A tractor and a semi-trailer in a steady turn (research §4.1, derived; Zhe and Minor 2022
/// give the hitch-angle equation, their signs not checked here: the tests rebuild the geometry
/// independently).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Articulation {
    /// The tractor's wheelbase `L₁`, metres.
    pub tractor_wheelbase: f64,
    /// How far ahead of the tractor's rear axle the fifth wheel (kingpin) is, `a`, metres.
    pub fifth_wheel: f64,
    /// From the kingpin back to the trailer axle that is followed, `L₂`, metres.
    pub trailer_length: f64,
}

/// The trailers' axles of the articulated lorry's layout, metres behind the kingpin (the three
/// axles of the tri-axle group, `vehicle::classes::articulated_lorry_parts`).
pub const TRAILER_AXLES: [f64; 3] = [8.19, 9.5, 10.81];

/// The result of [`Articulation::steady`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Steady {
    /// The tractor's rear axle's radius `R₁`, metres.
    pub r1: f64,
    /// The kingpin's radius `R_kp = √(R₁² + a²)`, metres.
    pub r_kingpin: f64,
    /// The trailer axle's radius `R₂ = √(R_kp² − L₂²)`, metres.
    pub r2: f64,
    /// The tractor's front axle's radius `√(R₁² + L₁²)`, metres.
    pub r_front: f64,
    /// The hitch angle, radians: the tractor's heading minus the trailer's, positive in a left
    /// turn: `atan(L₂/R₂) − atan(a/R₁)`.
    pub hitch: f64,
    /// The off-tracking, metres: the front axle's radius minus the trailer axle's, `R_front − R₂`.
    pub off_tracking: f64,
}

/// Where the trailer is when the tractor is in a given [`State`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trailer {
    /// The steady turn's numbers for the tractor's curvature.
    pub steady: Steady,
    /// The trailer's heading, radians counter-clockwise from east.
    pub heading: f64,
    /// The kingpin, metres.
    pub kingpin: V,
    /// The trailer axle that is followed, metres.
    pub axle: V,
}

impl Articulation {
    /// The articulated lorry's tractor with the trailer axle `axle` metres behind the kingpin
    /// (one of [`TRAILER_AXLES`]); wheelbase 3.8 m, fifth wheel 0.3 m ahead of the drive axle.
    #[must_use]
    pub const fn lorry(axle: f64) -> Self {
        Self { tractor_wheelbase: 3.8, fifth_wheel: 0.3, trailer_length: axle }
    }

    /// The smallest rear-axle radius the trailer can follow, metres: `√(L₂² − a²)` (below it the
    /// kingpin's radius is under the trailer's length, and the trailer would have to swing outside
    /// the circle: it jackknifes).
    #[must_use]
    pub fn min_radius(&self) -> f64 {
        (self.trailer_length * self.trailer_length - self.fifth_wheel * self.fifth_wheel).max(0.0).sqrt()
    }

    /// The steady turn on a circle of `radius` for the tractor's rear axle, `0` or infinity being
    /// a straight line (no hitch angle, no off-tracking: `R_front − R₂` is taken as 0 there).
    ///
    /// # Errors
    /// A radius that is not positive, or below [`Articulation::min_radius`], in words with the
    /// radius that would do.
    pub fn steady(&self, radius: f64) -> Result<Steady, RoadError> {
        if radius.is_nan() || radius <= 0.0 {
            return err(format!("a turn of radius {radius} m is not a radius"));
        }
        let (l1, a, l2) = (self.tractor_wheelbase, self.fifth_wheel, self.trailer_length);
        let r_kingpin = radius.hypot(a);
        if r_kingpin < l2 {
            return err(format!(
                "the tractor's rear axle on a circle of {radius:.2} m puts the kingpin at {r_kingpin:.2} m, inside the \
                 trailer's {l2:.2} m: there is no steady turn (the trailer jackknifes); the smallest radius is {:.2} m",
                self.min_radius()
            ));
        }
        let r2 = (r_kingpin * r_kingpin - l2 * l2).sqrt();
        let r_front = radius.hypot(l1);
        Ok(Steady {
            r1: radius,
            r_kingpin,
            r2,
            r_front,
            hitch: (l2 / r2).atan() - (a / radius).atan(),
            off_tracking: r_front - r2,
        })
    }

    /// The trailer behind a tractor in `state`: the steady turn of its curvature (a straight lane
    /// gives a trailer in line), the trailer's heading, the kingpin and the axle.
    ///
    /// # Errors
    /// [`Articulation::steady`]'s, for the state's radius.
    pub fn trailer(&self, state: &State) -> Result<Trailer, RoadError> {
        let (steady, sign) = if state.curvature == 0.0 {
            let infinite = f64::INFINITY;
            (
                Steady {
                    r1: infinite,
                    r_kingpin: infinite,
                    r2: infinite,
                    r_front: infinite,
                    hitch: 0.0,
                    off_tracking: 0.0,
                },
                1.0,
            )
        } else {
            (self.steady(1.0 / state.curvature.abs())?, state.curvature.signum())
        };
        let heading = state.heading - sign * steady.hitch;
        let (c, s) = (state.heading.cos(), state.heading.sin());
        let kingpin = [
            state.position[0] + self.fifth_wheel * c,
            state.position[1] + self.fifth_wheel * s,
            state.position[2],
        ];
        let axle = [
            kingpin[0] - self.trailer_length * heading.cos(),
            kingpin[1] - self.trailer_length * heading.sin(),
            kingpin[2],
        ];
        Ok(Trailer { steady, heading, kingpin, axle })
    }

    /// Checks a lane can be followed by the trailer all along.
    ///
    /// # Errors
    /// In words: the lane's smallest radius is below [`Articulation::min_radius`].
    pub fn check_lane(&self, lane: &Lane) -> Result<(), RoadError> {
        let (radius, min) = (lane.min_radius(), self.min_radius());
        if radius < min {
            return err(format!(
                "the lane bends with radius {radius:.2} m; this trailer needs {min:.2} m or more (it would jackknife)"
            ));
        }
        Ok(())
    }
}
