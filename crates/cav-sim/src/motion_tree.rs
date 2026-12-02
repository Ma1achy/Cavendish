//! Motion trees: compositional motion as data (TASK-S6-10; `docs/slices/S6.md` §2).
//!
//! A [`crate::Motion`] is a tree. Its leaves are the closed forms the engine always had (a pass, an
//! oscillator, a pendulum) and the new primitives (a path along a polyline or a curve, waypoints
//! with dwells, keyframes); its inner nodes are combinators that act on whatever is beneath them
//! (sum, sequence, repeat, time warp, reverse, mirror, scale, and motion in another body's
//! frame). This module holds the tree's data types, the [`Node`] it is compiled into once, and
//! everything that is *derived through the tree*: where it is, where it has kinks
//! ([`Node::breaks`]), whether and how often it repeats ([`Node::cycle`]), and how quick its
//! quickest part is ([`Node::fastest`]). The read cuts its quadrature at the kinks and the drawn
//! path uses the same list, so a kink that is not listed is a failing test (M2), not a silent loss
//! of accuracy.
//!
//! **Compiled once.** A path's arc-length tables are built when the tree is compiled
//! ([`Node::compile`]), not at every position: ask [`crate::Poses`] for a scene's bodies, which
//! compiles each body once and resolves `In` frames (and refuses a cycle of them, or a frame that
//! is no body, in words). [`crate::Motion::position`] on a tree compiles on every call: fine for a
//! test, not for a loop.
//!
//! **Time.** Every combinator speaks seconds on the scene's clock. Nothing re-bases a child's
//! clock: a child sees the same `t` as its parent unless the combinator says it maps time
//! (`Repeat`, `Warp`, `Reverse`), so a sequence of two passes is each pass in its window, bit for
//! bit. Wrap a child in `Warp { Rate { rate: 1, offset: -start } }` to give it a clock of its own.
//!
//! **Frames and units.** Positions are `[x, y, z]` (east, north, up), metres, in the frame of the
//! body the motion belongs to (the world's, unless the motion is under `In`); times seconds;
//! speeds metres per second; angles degrees.

use cav_core::{Pose, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::curve::{Route, Through, Timing};
use crate::motion::Motion;

/// The deepest a motion tree may nest.
pub const MAX_MOTION_DEPTH: usize = 16;
/// The most nodes a motion tree may have.
pub const MAX_MOTION_NODES: usize = 256;
/// The most points of a path, stops of a walk, keys of a keyframe motion or pieces of a sequence.
pub const MAX_PATH_POINTS: usize = 4096;
/// The most kinks one body may have in the stretch of time it is read over.
pub const MAX_BREAKS: usize = 100_000;
/// How far apart two pieces of a sequence may be at their joint, metres.
pub const JOINT_TOLERANCE: f64 = 1.0e-9;

type V = [f64; 3];

/// Which curve goes through the points of a [`Motion::Path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum CurveKind {
    /// Straight lines between the points; each corner rounded by an arc of the path's `corners`
    /// radius (a sharp corner when it is 0).
    Polyline,
    /// A smooth curve through every point (a uniform Catmull–Rom spline).
    CatmullRom,
    /// Cubic Bézier pieces: points 0 to 3, then 3 to 6, and so on, so the number of points is
    /// 3n + 1 (the points between are controls the curve does not pass through).
    Bezier,
}

/// How a keyframe motion goes between its keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Between {
    /// It holds each key's position until the next key, then jumps.
    Step,
    /// Straight lines between the keys.
    Linear,
    /// A smooth cubic through the keys (Catmull–Rom tangents), at rest outside the first and last.
    Cubic,
}

/// A way to ease: a rising curve from 0 at `u = 0` to 1 at `u = 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Ease {
    /// No easing: `u`.
    Linear,
    /// Slow at both ends: `3u² − 2u³`.
    Smoothstep,
    /// Slower at both ends, with no jump in acceleration: `6u⁵ − 15u⁴ + 10u³`.
    Smootherstep,
    /// A half cosine: `(1 − cos πu)/2`.
    SineInOut,
    /// Slow to start: `u²`.
    QuadIn,
    /// Slow to stop: `1 − (1 − u)²`.
    QuadOut,
}

impl Ease {
    /// The names of the easings, as the spec writes them.
    pub const NAMES: [&'static str; 6] =
        ["Linear", "Smoothstep", "Smootherstep", "SineInOut", "QuadIn", "QuadOut"];

    /// The curve at `u` (a fraction from 0 to 1): 0 at 0 and 1 at 1 exactly.
    #[must_use]
    pub fn apply(self, u: f64) -> f64 {
        if u <= 0.0 {
            return 0.0;
        }
        if u >= 1.0 {
            return 1.0;
        }
        match self {
            Self::Linear => u,
            Self::Smoothstep => u * u * (3.0 - 2.0 * u),
            Self::Smootherstep => u * u * u * (u * (6.0 * u - 15.0) + 10.0),
            Self::SineInOut => 0.5 * (1.0 - (std::f64::consts::PI * u).cos()),
            Self::QuadIn => u * u,
            Self::QuadOut => 1.0 - (1.0 - u) * (1.0 - u),
        }
    }

    /// The largest slope of the curve.
    #[must_use]
    pub fn steepest(self) -> f64 {
        match self {
            Self::Linear => 1.0,
            Self::Smoothstep | Self::QuadIn | Self::QuadOut => 2.0,
            Self::Smootherstep => 1.875,
            Self::SineInOut => std::f64::consts::FRAC_PI_2,
        }
    }

    /// The `u` at which the curve is `y` (every easing here rises, so there is one), by
    /// bisection to the last bit.
    #[must_use]
    pub fn invert(self, y: f64) -> f64 {
        let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if self.apply(mid) < y {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

/// How a [`Motion::Warp`] maps the clock to its motion's clock.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum TimeMap {
    /// The motion's clock runs `rate` times as fast, started `offset` seconds in: it sees
    /// `offset + rate · t`. A rate of 2 plays it twice as fast; an offset of −10 starts it 10 s
    /// late.
    Rate {
        /// How many seconds of its own clock the motion sees per second; above 0.
        #[schemars(range(max = 1.0e6), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "1"))]
        rate: f64,
        /// What its clock reads at `t = 0`, seconds.
        #[schemars(extend("x-unit" = "s"))]
        offset: f64,
    },
    /// Between `from` and `until` the motion's clock is eased: it starts at `from` and ends at
    /// `until` (so it has played the same stretch of itself) but along the easing curve instead of
    /// at an even rate. Outside the window its clock is the scene's.
    Eased {
        /// When the easing begins, seconds.
        #[schemars(extend("x-unit" = "s"))]
        from: f64,
        /// When it ends, seconds; after `from`.
        #[schemars(extend("x-unit" = "s"))]
        until: f64,
        /// The curve.
        ease: Ease,
    },
}

impl TimeMap {
    /// The motion's clock at the scene's `t`.
    #[must_use]
    pub fn apply(&self, t: f64) -> f64 {
        match *self {
            Self::Rate { rate, offset } => offset + rate * t,
            Self::Eased { from, until, ease } => {
                if t <= from || t >= until {
                    t
                } else {
                    from + (until - from) * ease.apply((t - from) / (until - from))
                }
            }
        }
    }

    /// The scene's time at which the motion's clock reads `tau`.
    #[must_use]
    pub fn invert(&self, tau: f64) -> f64 {
        match *self {
            Self::Rate { rate, offset } => (tau - offset) / rate,
            Self::Eased { from, until, ease } => {
                if tau <= from || tau >= until {
                    tau
                } else {
                    from + (until - from) * ease.invert((tau - from) / (until - from))
                }
            }
        }
    }

    /// The most the motion's clock runs ahead of the scene's: how much quicker the motion's
    /// quickest part goes.
    #[must_use]
    pub fn steepest(&self) -> f64 {
        match *self {
            Self::Rate { rate, .. } => rate,
            Self::Eased { ease, .. } => ease.steepest().max(1.0),
        }
    }
}

/// A stop on a walk: where, and how long it waits there.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Stop {
    /// The place, metres.
    #[schemars(extend("x-unit" = "m"))]
    pub at: [f64; 3],
    /// How long it stands there, seconds; 0 to walk through. A stop with a dwell is reached
    /// exactly (its corner is not rounded).
    #[schemars(range(min = 0.0, max = 1.0e6))]
    #[schemars(extend("x-unit" = "s"))]
    pub dwell: f64,
}

/// A keyframe: where the body is at a time.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Key {
    /// The time, seconds. Later than the key before it.
    #[schemars(extend("x-unit" = "s"))]
    pub t: f64,
    /// The place, metres.
    #[schemars(extend("x-unit" = "m"))]
    pub at: [f64; 3],
}

/// One piece of a [`Motion::Sequence`]: a motion that plays until a time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Piece {
    /// When the piece ends and the next begins, seconds. The pieces' ends rise; after the last the
    /// body stays where the last piece ended.
    #[schemars(extend("x-unit" = "s"))]
    pub until: f64,
    /// What the body does until then. Its own clock is the scene's.
    pub motion: Motion,
}

/// Whether a motion repeats.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cycle {
    /// It never changes: the same place at every time.
    Still,
    /// It repeats exactly every this many seconds, and in no shorter time.
    Every(f64),
    /// It does not repeat (or its repeat is not one number).
    Never,
}

impl Cycle {
    /// The cycle of two motions added: they repeat together when their periods fit (a whole
    /// number of the one in a whole number, up to 64, of the other, to 1e-9).
    #[must_use]
    pub fn together(self, other: Self) -> Self {
        match (self, other) {
            (Self::Never, _) | (_, Self::Never) => Self::Never,
            (Self::Still, x) | (x, Self::Still) => x,
            (Self::Every(a), Self::Every(b)) => {
                if a == b {
                    return Self::Every(a);
                }
                let (long, short) = if a >= b { (a, b) } else { (b, a) };
                // The first number of long periods that is a whole number of short ones.
                for n in 1..=64_u32 {
                    let m = f64::from(n) * long / short;
                    if (m - m.round()).abs() <= 1.0e-9 * m.max(1.0) {
                        return Self::Every(f64::from(n) * long);
                    }
                }
                Self::Never
            }
        }
    }

    /// The cycle of a motion repeated (or run `factor` times as fast): the period is divided.
    #[must_use]
    pub fn faster(self, factor: f64) -> Self {
        match self {
            Self::Every(p) => Self::Every(p / factor),
            other => other,
        }
    }
}

/// What a tree needs to know about the bodies its `In` nodes name: where they are, and what the
/// derived properties of their own motions are. [`crate::Poses`] is the scene's; [`NoFrames`] is
/// for a motion with no scene around it (every frame at rest at the origin, unturned).
pub trait Frames {
    /// The pose of body `body` (an index into the scene's bodies) at `t` seconds.
    fn pose(&self, body: usize, t: f64) -> Pose;
    /// Adds the times in `[lo, hi]` at which body `body`'s pose has a kink.
    fn breaks(&self, body: usize, lo: f64, hi: f64, out: &mut Vec<f64>);
    /// Whether (and how) body `body`'s pose repeats.
    fn cycle(&self, body: usize) -> Cycle;
    /// The quickest oscillation in body `body`'s pose, hertz.
    fn fastest(&self, body: usize) -> f64;
}

/// Frames for a motion with no scene: every frame is at rest at the origin, unturned.
#[derive(Clone, Copy, Debug)]
pub struct NoFrames;

impl Frames for NoFrames {
    fn pose(&self, _: usize, _: f64) -> Pose {
        Pose::at(Vec3::ZERO)
    }
    fn breaks(&self, _: usize, _: f64, _: f64, _: &mut Vec<f64>) {}
    fn cycle(&self, _: usize) -> Cycle {
        Cycle::Still
    }
    fn fastest(&self, _: usize) -> f64 {
        0.0
    }
}

/// A motion tree compiled for evaluation: paths have their tables, `In` frames are body indices.
#[derive(Clone, Debug)]
pub(crate) enum Node {
    /// One of the closed forms the engine always had.
    Plain(Motion),
    /// A walk along a route.
    Walk {
        /// The geometry.
        route: Box<Route>,
        /// The speed profile or the dwells.
        timing: Timing,
        /// When it sets off, seconds.
        start: f64,
    },
    /// Keyframes, with their tangents worked out.
    Keys {
        /// The keys.
        keys: Vec<Key>,
        /// How to go between.
        between: Between,
        /// The tangent at each key, metres per second (for `Cubic`).
        tangents: Vec<V>,
    },
    /// The sum of positions.
    Sum(Vec<Node>),
    /// Pieces one after another.
    Sequence {
        /// Where each piece ends, seconds.
        ends: Vec<f64>,
        /// The pieces.
        nodes: Vec<Node>,
    },
    /// The first `period` seconds, over and over.
    Repeat {
        /// Seconds.
        period: f64,
        /// What is repeated.
        node: Box<Node>,
    },
    /// A mapped clock.
    Warp {
        /// The map.
        map: TimeMap,
        /// What it plays.
        node: Box<Node>,
    },
    /// Played backwards about a time.
    Reverse {
        /// Seconds.
        about: f64,
        /// What is reversed.
        node: Box<Node>,
    },
    /// Reflected in a plane.
    Mirror {
        /// A point on the plane, metres.
        point: V,
        /// The plane's unit normal.
        normal: V,
        /// What is reflected.
        node: Box<Node>,
    },
    /// Scaled about a point.
    Scale {
        /// The point that stays, metres.
        about: V,
        /// The factor.
        factor: f64,
        /// What is scaled.
        node: Box<Node>,
    },
    /// In another body's frame.
    In {
        /// The body, as an index into the scene's bodies.
        frame: usize,
        /// The motion in that body's frame.
        node: Box<Node>,
    },
}

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scaled(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn distance(a: V, b: V) -> f64 {
    dot(sub(a, b), sub(a, b)).sqrt()
}

/// Every kind a motion can be, in the order the schema lists them.
pub const KINDS: [&str; 18] = [
    "Static",
    "Pass",
    "Linear",
    "Circular",
    "Pendulum",
    "Sphere",
    "Modes",
    "Path",
    "Waypoints",
    "Keys",
    "Sum",
    "Sequence",
    "Repeat",
    "Warp",
    "Reverse",
    "Mirror",
    "Scale",
    "In",
];

impl Node {
    /// Compiles `motion`. `resolve` turns the label an `In` names into a body's index.
    ///
    /// # Errors
    /// In words: a frame that names no body, a path whose corners do not fit, and the rest of
    /// what makes a tree unbuildable. The numbers' ranges are [`Motion::validate`]'s.
    pub fn compile(motion: &Motion, resolve: &dyn Fn(&str) -> Option<usize>) -> Result<Self, String> {
        Self::compile_at(motion, resolve, "motion")
    }

    /// As [`Self::compile`], with the motion's path in the spec (such as `bodies[2].motion`) for
    /// the errors to say.
    ///
    /// # Errors
    /// As [`Self::compile`].
    pub fn compile_at(
        motion: &Motion,
        resolve: &dyn Fn(&str) -> Option<usize>,
        at: &str,
    ) -> Result<Self, String> {
        let child = |m: &Motion, at: String| Self::compile_at(m, resolve, &at).map(Box::new);
        Ok(match motion {
            Motion::Static { .. }
            | Motion::Pass { .. }
            | Motion::Linear { .. }
            | Motion::Circular { .. }
            | Motion::Pendulum { .. }
            | Motion::Sphere { .. }
            | Motion::Modes { .. } => Self::Plain(motion.clone()),
            Motion::Path { points, curve, corners, speed, ramp, start } => {
                let through = match curve {
                    CurveKind::Polyline => Through::Polyline,
                    CurveKind::CatmullRom => Through::CatmullRom,
                    CurveKind::Bezier => Through::Bezier,
                };
                let radii = vec![*corners; points.len()];
                let route =
                    Route::new(points, through, &radii).map_err(|e| format!("{at}.Path.points: {e}"))?;
                let timing = Timing::Profile { speed: *speed, ramp: *ramp, length: route.length() };
                Self::Walk { route: Box::new(route), timing, start: *start }
            }
            Motion::Waypoints { stops, speed, corners, start } => {
                let points: Vec<V> = stops.iter().map(|s| s.at).collect();
                // A stop with a dwell is reached exactly; the others are cut at the corner's radius.
                let radii: Vec<f64> =
                    stops.iter().map(|s| if s.dwell > 0.0 { 0.0 } else { *corners }).collect();
                let route = Route::new(&points, Through::Polyline, &radii)
                    .map_err(|e| format!("{at}.Waypoints.stops: {e}"))?;
                let at_stops: Vec<(f64, f64)> =
                    route.vertices().iter().copied().zip(stops.iter().map(|s| s.dwell)).collect();
                let timing = Timing::holds(*speed, route.length(), &at_stops);
                Self::Walk { route: Box::new(route), timing, start: *start }
            }
            Motion::Keys { keys, between } => {
                let n = keys.len();
                let slope =
                    |a: usize, b: usize| scaled(sub(keys[b].at, keys[a].at), 1.0 / (keys[b].t - keys[a].t));
                let tangents = (0..n)
                    .map(|i| match (i, n) {
                        (_, 1) => [0.0; 3],
                        (0, _) => slope(0, 1),
                        (i, n) if i == n - 1 => slope(n - 2, n - 1),
                        (i, _) => slope(i - 1, i + 1),
                    })
                    .collect();
                Self::Keys { keys: keys.clone(), between: *between, tangents }
            }
            Motion::Sum(parts) => Self::Sum(
                parts
                    .iter()
                    .enumerate()
                    .map(|(i, m)| Self::compile_at(m, resolve, &format!("{at}.Sum[{i}]")))
                    .collect::<Result<_, _>>()?,
            ),
            Motion::Sequence(pieces) => Self::Sequence {
                ends: pieces.iter().map(|p| p.until).collect(),
                nodes: pieces
                    .iter()
                    .enumerate()
                    .map(|(i, p)| Self::compile_at(&p.motion, resolve, &format!("{at}.Sequence[{i}].motion")))
                    .collect::<Result<_, _>>()?,
            },
            Motion::Repeat { period, motion } => {
                Self::Repeat { period: *period, node: child(motion, format!("{at}.Repeat.motion"))? }
            }
            Motion::Warp { map, motion } => {
                Self::Warp { map: *map, node: child(motion, format!("{at}.Warp.motion"))? }
            }
            Motion::Reverse { about, motion } => {
                Self::Reverse { about: *about, node: child(motion, format!("{at}.Reverse.motion"))? }
            }
            Motion::Mirror { point, normal, motion } => {
                let length = dot(*normal, *normal).sqrt();
                Self::Mirror {
                    point: *point,
                    normal: scaled(*normal, 1.0 / length),
                    node: child(motion, format!("{at}.Mirror.motion"))?,
                }
            }
            Motion::Scale { about, factor, motion } => Self::Scale {
                about: *about,
                factor: *factor,
                node: child(motion, format!("{at}.Scale.motion"))?,
            },
            Motion::In { frame, motion } => {
                let body = resolve(frame).ok_or_else(|| {
                    format!("{at}.In.frame: `{frame}` is not the label of any body of the scene")
                })?;
                Self::In { frame: body, node: child(motion, format!("{at}.In.motion"))? }
            }
        })
    }

    /// The bodies whose frames this tree is in, with repeats.
    pub fn frames_used(&self, out: &mut Vec<usize>) {
        match self {
            Self::In { frame, node } => {
                out.push(*frame);
                node.frames_used(out);
            }
            Self::Sum(nodes) | Self::Sequence { nodes, .. } => nodes.iter().for_each(|n| n.frames_used(out)),
            Self::Repeat { node, .. }
            | Self::Warp { node, .. }
            | Self::Reverse { node, .. }
            | Self::Mirror { node, .. }
            | Self::Scale { node, .. } => node.frames_used(out),
            Self::Plain(_) | Self::Walk { .. } | Self::Keys { .. } => {}
        }
    }

    /// The pose at `t` seconds: the position, metres, in the frame of the body the motion belongs
    /// to; the rotation is that of the frame the motion is in (identity unless it is under `In`
    /// at its root, through the combinators that only map time). `gravity` is the site's, metres
    /// per second squared.
    #[must_use]
    pub fn eval(&self, t: f64, gravity: f64, frames: &dyn Frames) -> Pose {
        match self {
            Self::Plain(motion) => Pose::at(Vec3::from_array(motion.position(t, gravity))),
            Self::Walk { route, timing, start } => {
                Pose::at(Vec3::from_array(route.at(timing.distance(t - start))))
            }
            Self::Keys { keys, between, tangents } => {
                Pose::at(Vec3::from_array(eval_keys(keys, *between, tangents, t)))
            }
            Self::Sum(nodes) => {
                let mut sum = [0.0; 3];
                let mut first = true;
                for node in nodes {
                    let p = node.eval(t, gravity, frames).position.to_array();
                    sum = if first { p } else { add(sum, p) };
                    first = false;
                }
                Pose::at(Vec3::from_array(sum))
            }
            Self::Sequence { ends, nodes } => {
                let k = ends.partition_point(|&end| end < t);
                if k < nodes.len() {
                    nodes[k].eval(t, gravity, frames)
                } else {
                    // After the last piece: where it ended.
                    nodes[nodes.len() - 1].eval(ends[ends.len() - 1], gravity, frames)
                }
            }
            Self::Repeat { period, node } => {
                let mut tau = t - period * (t / period).floor();
                if tau >= *period {
                    tau -= period;
                }
                node.eval(tau, gravity, frames)
            }
            Self::Warp { map, node } => node.eval(map.apply(t), gravity, frames),
            Self::Reverse { about, node } => node.eval(2.0 * about - t, gravity, frames),
            Self::Mirror { point, normal, node } => {
                let mut pose = node.eval(t, gravity, frames);
                let p = pose.position.to_array();
                pose.position = Vec3::from_array(sub(p, scaled(*normal, 2.0 * dot(*normal, sub(p, *point)))));
                pose
            }
            Self::Scale { about, factor, node } => {
                let mut pose = node.eval(t, gravity, frames);
                let p = pose.position.to_array();
                pose.position = Vec3::from_array(add(*about, scaled(sub(p, *about), *factor)));
                pose
            }
            Self::In { frame, node } => {
                let local = node.eval(t, gravity, frames);
                let frame = frames.pose(*frame, t);
                let position = if frame.rotation.is_identity() {
                    frame.position + local.position
                } else {
                    frame.position + frame.rotation.rotate(local.position)
                };
                let rotation = if frame.rotation.is_identity() {
                    local.rotation
                } else if local.rotation.is_identity() {
                    frame.rotation
                } else {
                    frame.rotation.mul(local.rotation)
                };
                Pose { position, rotation }
            }
        }
    }

    /// The times in `[lo, hi]` at which the motion has a kink (a jump, or a change of velocity or
    /// of curvature), seconds, unsorted: [`Self::breaks`] sorts. Derived through the tree: a
    /// sequence's joints and its pieces' kinks within their windows, a repeat's seams and its
    /// child's kinks in every copy, a warp's, reverse's and frame's mapped.
    pub fn breaks_into(&self, lo: f64, hi: f64, gravity: f64, frames: &dyn Frames, out: &mut Vec<f64>) {
        let mut push = |t: f64, out: &mut Vec<f64>| {
            if t >= lo && t <= hi {
                out.push(t);
            }
        };
        match self {
            Self::Plain(motion) => {
                for t in motion.breaks() {
                    push(t, out);
                }
            }
            Self::Walk { route, timing, start } => {
                for k in timing.kinks() {
                    push(start + k, out);
                }
                for s in route.joints() {
                    push(start + timing.time_at(s), out);
                }
            }
            Self::Keys { keys, between, .. } => {
                let (first, last) = (keys[0].t, keys[keys.len() - 1].t);
                match between {
                    Between::Step | Between::Linear => keys.iter().for_each(|k| push(k.t, out)),
                    Between::Cubic => {
                        push(first, out);
                        push(last, out);
                    }
                }
            }
            Self::Sum(nodes) => nodes.iter().for_each(|n| n.breaks_into(lo, hi, gravity, frames, out)),
            Self::Sequence { ends, nodes } => {
                let mut from = f64::NEG_INFINITY;
                for (end, node) in ends.iter().zip(nodes) {
                    push(*end, out);
                    // The piece's own kinks, inside its window.
                    let mut inner = Vec::new();
                    node.breaks_into(lo.max(from), hi.min(*end), gravity, frames, &mut inner);
                    out.extend(inner.into_iter().filter(|t| *t > from && *t <= *end));
                    from = *end;
                }
            }
            Self::Repeat { period, node } => {
                // One seam, and the child's kinks, in every copy that meets the window.
                let first = (lo / period).floor() as i64;
                let last = (hi / period).floor() as i64;
                if last - first > MAX_BREAKS as i64 {
                    // Too many to list: the scene's check refuses a repeat this fine (see
                    // `Poses::check`), so this is only a guard against building a vast list.
                    return;
                }
                let mut inner = Vec::new();
                node.breaks_into(0.0, *period, gravity, frames, &mut inner);
                for k in first..=last + 1 {
                    let base = period * k as f64;
                    push(base, out);
                    for t in &inner {
                        push(base + t, out);
                    }
                }
            }
            Self::Warp { map, node } => {
                let (a, b) = (map.apply(lo), map.apply(hi));
                let mut inner = Vec::new();
                node.breaks_into(a.min(b), a.max(b), gravity, frames, &mut inner);
                for tau in inner {
                    push(map.invert(tau), out);
                }
                if let TimeMap::Eased { from, until, .. } = map {
                    push(*from, out);
                    push(*until, out);
                }
            }
            Self::Reverse { about, node } => {
                let mut inner = Vec::new();
                node.breaks_into(2.0 * about - hi, 2.0 * about - lo, gravity, frames, &mut inner);
                for tau in inner {
                    push(2.0 * about - tau, out);
                }
            }
            Self::Mirror { node, .. } | Self::Scale { node, .. } => {
                node.breaks_into(lo, hi, gravity, frames, out)
            }
            Self::In { frame, node } => {
                frames.breaks(*frame, lo, hi, out);
                node.breaks_into(lo, hi, gravity, frames, out);
            }
        }
    }

    /// The kinks in `[lo, hi]`, sorted, each once: see [`Self::breaks_into`].
    #[must_use]
    pub fn breaks(&self, lo: f64, hi: f64, gravity: f64, frames: &dyn Frames) -> Vec<f64> {
        let mut out = Vec::new();
        self.breaks_into(lo, hi, gravity, frames, &mut out);
        out.sort_by(f64::total_cmp);
        out.dedup();
        out
    }

    /// Whether the motion repeats: see [`Cycle`].
    #[must_use]
    pub fn cycle(&self, gravity: f64, frames: &dyn Frames) -> Cycle {
        match self {
            Self::Plain(motion) => {
                if let Some(period) = motion.period(gravity) {
                    Cycle::Every(period)
                } else if motion.is_still() {
                    Cycle::Still
                } else {
                    Cycle::Never
                }
            }
            Self::Walk { .. } => Cycle::Never,
            Self::Keys { keys, .. } => {
                if keys.len() == 1 {
                    Cycle::Still
                } else {
                    Cycle::Never
                }
            }
            Self::Sum(nodes) => nodes.iter().fold(Cycle::Still, |c, n| c.together(n.cycle(gravity, frames))),
            Self::Sequence { nodes, .. } => {
                if nodes.len() == 1 {
                    nodes[0].cycle(gravity, frames)
                } else {
                    Cycle::Never
                }
            }
            Self::Repeat { period, node } => match node.cycle(gravity, frames) {
                Cycle::Still => Cycle::Still,
                // The child's own period when the stated one is a whole number of them.
                Cycle::Every(c) if ((period / c) - (period / c).round()).abs() <= 1.0e-9 * (period / c) => {
                    Cycle::Every(c)
                }
                _ => Cycle::Every(*period),
            },
            Self::Warp { map, node } => match map {
                TimeMap::Rate { rate, .. } => node.cycle(gravity, frames).faster(*rate),
                TimeMap::Eased { .. } => match node.cycle(gravity, frames) {
                    Cycle::Still => Cycle::Still,
                    _ => Cycle::Never,
                },
            },
            Self::Reverse { node, .. } | Self::Mirror { node, .. } | Self::Scale { node, .. } => {
                node.cycle(gravity, frames)
            }
            Self::In { frame, node } => frames.cycle(*frame).together(node.cycle(gravity, frames)),
        }
    }

    /// The quickest oscillation in the motion, hertz: an upper estimate, as
    /// [`Motion::fastest`] is.
    #[must_use]
    pub fn fastest(&self, gravity: f64, frames: &dyn Frames) -> f64 {
        match self {
            Self::Plain(motion) => motion.fastest(gravity),
            Self::Walk { route, timing, .. } => {
                // Each smooth stretch is one piece of the route: it is looked at as often as the
                // longest piece takes to walk.
                let longest = route.longest_piece();
                if longest > 0.0 { timing.top_speed() / longest } else { 0.0 }
            }
            Self::Keys { keys, .. } => {
                let widest = keys.windows(2).map(|w| w[1].t - w[0].t).fold(0.0, f64::max);
                if widest > 0.0 { 1.0 / widest } else { 0.0 }
            }
            Self::Sum(nodes) => nodes.iter().map(|n| n.fastest(gravity, frames)).sum(),
            Self::Sequence { nodes, .. } => {
                nodes.iter().map(|n| n.fastest(gravity, frames)).fold(0.0, f64::max)
            }
            Self::Repeat { period, node } => node.fastest(gravity, frames).max(1.0 / period),
            Self::Warp { map, node } => node.fastest(gravity, frames) * map.steepest(),
            Self::Reverse { node, .. } | Self::Mirror { node, .. } | Self::Scale { node, .. } => {
                node.fastest(gravity, frames)
            }
            Self::In { frame, node } => frames.fastest(*frame) + node.fastest(gravity, frames),
        }
    }

    /// The rotation the motion carries (that of its frame): identity unless it is `In`.
    #[must_use]
    pub fn carries_a_frame(&self) -> bool {
        match self {
            Self::In { .. } => true,
            Self::Repeat { node, .. } | Self::Warp { node, .. } | Self::Reverse { node, .. } => {
                node.carries_a_frame()
            }
            Self::Sequence { nodes, .. } => nodes.iter().any(Self::carries_a_frame),
            _ => false,
        }
    }

    /// Checks that the pieces of every sequence meet, and every repeat closes, to
    /// [`JOINT_TOLERANCE`], at the times they are given: the first place two pieces differ is
    /// named in words, with the gap. `at` is the path of the motion in the spec (such as
    /// `bodies[2].motion`).
    ///
    /// # Errors
    /// The joint or seam that is a jump.
    pub fn check_joints(&self, at: &str, gravity: f64, frames: &dyn Frames) -> Result<(), String> {
        match self {
            Self::Plain(_) | Self::Walk { .. } | Self::Keys { .. } => Ok(()),
            Self::Sum(nodes) => nodes
                .iter()
                .enumerate()
                .try_for_each(|(i, n)| n.check_joints(&format!("{at}.Sum[{i}]"), gravity, frames)),
            Self::Sequence { ends, nodes } => {
                for (k, node) in nodes.iter().enumerate() {
                    node.check_joints(&format!("{at}.Sequence[{k}].motion"), gravity, frames)?;
                }
                for k in 0..nodes.len().saturating_sub(1) {
                    let t = ends[k];
                    let (a, b) = (
                        nodes[k].eval(t, gravity, frames).position.to_array(),
                        nodes[k + 1].eval(t, gravity, frames).position.to_array(),
                    );
                    let gap = distance(a, b);
                    if gap > JOINT_TOLERANCE {
                        return Err(format!(
                            "{at}.Sequence[{k}]: the joint at t = {t} s is a jump of {gap:.6e} m: piece {k} ends at \
                             {a:?} and piece {} starts at {b:?}; the pieces must meet to within {JOINT_TOLERANCE:e} m",
                            k + 1
                        ));
                    }
                }
                Ok(())
            }
            Self::Repeat { period, node } => {
                node.check_joints(&format!("{at}.Repeat.motion"), gravity, frames)?;
                let (a, b) = (
                    node.eval(0.0, gravity, frames).position.to_array(),
                    node.eval(*period, gravity, frames).position.to_array(),
                );
                let gap = distance(a, b);
                if gap > JOINT_TOLERANCE {
                    return Err(format!(
                        "{at}.Repeat: the seam every {period} s is a jump of {gap:.6e} m: the motion is at {b:?} \
                         when its period ends and at {a:?} when it starts again; give the period it closes in"
                    ));
                }
                Ok(())
            }
            Self::Warp { node, .. } => node.check_joints(&format!("{at}.Warp.motion"), gravity, frames),
            Self::Reverse { node, .. } => node.check_joints(&format!("{at}.Reverse.motion"), gravity, frames),
            Self::Mirror { node, .. } => node.check_joints(&format!("{at}.Mirror.motion"), gravity, frames),
            Self::Scale { node, .. } => node.check_joints(&format!("{at}.Scale.motion"), gravity, frames),
            Self::In { node, .. } => node.check_joints(&format!("{at}.In.motion"), gravity, frames),
        }
    }

    /// The rotation of the frame the motion is in, at `t` (identity when it is in none).
    #[must_use]
    pub fn frame_rotation(&self, t: f64, gravity: f64, frames: &dyn Frames) -> Quat {
        if self.carries_a_frame() { self.eval(t, gravity, frames).rotation } else { Quat::IDENTITY }
    }
}

/// Where the keys put the body at `t`: the first key's place before it and the last's after it.
fn eval_keys(keys: &[Key], between: Between, tangents: &[V], t: f64) -> V {
    let n = keys.len();
    if t <= keys[0].t {
        return keys[0].at;
    }
    if t >= keys[n - 1].t {
        return keys[n - 1].at;
    }
    let i = keys.partition_point(|k| k.t <= t) - 1;
    let (a, b) = (keys[i], keys[i + 1]);
    match between {
        Between::Step => a.at,
        Between::Linear => {
            let u = (t - a.t) / (b.t - a.t);
            add(a.at, scaled(sub(b.at, a.at), u))
        }
        Between::Cubic => {
            let h = b.t - a.t;
            let u = (t - a.t) / h;
            let (u2, u3) = (u * u, u * u * u);
            let (h00, h10, h01, h11) =
                (2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2);
            add(
                add(scaled(a.at, h00), scaled(tangents[i], h10 * h)),
                add(scaled(b.at, h01), scaled(tangents[i + 1], h11 * h)),
            )
        }
    }
}

impl Motion {
    /// How many nodes the tree has (a leaf is 1).
    #[must_use]
    pub fn nodes(&self) -> usize {
        1 + match self {
            Self::Sum(parts) => parts.iter().map(Self::nodes).sum(),
            Self::Sequence(pieces) => pieces.iter().map(|p| p.motion.nodes()).sum(),
            Self::Repeat { motion, .. }
            | Self::Warp { motion, .. }
            | Self::Reverse { motion, .. }
            | Self::Mirror { motion, .. }
            | Self::Scale { motion, .. }
            | Self::In { motion, .. } => motion.nodes(),
            _ => 0,
        }
    }

    /// How deep the tree nests (a leaf is 1).
    #[must_use]
    pub fn depth(&self) -> usize {
        1 + match self {
            Self::Sum(parts) => parts.iter().map(Self::depth).max().unwrap_or(0),
            Self::Sequence(pieces) => pieces.iter().map(|p| p.motion.depth()).max().unwrap_or(0),
            Self::Repeat { motion, .. }
            | Self::Warp { motion, .. }
            | Self::Reverse { motion, .. }
            | Self::Mirror { motion, .. }
            | Self::Scale { motion, .. }
            | Self::In { motion, .. } => motion.depth(),
            _ => 0,
        }
    }

    /// The labels of the bodies whose frames the tree is in.
    #[must_use]
    pub fn frame_labels(&self) -> Vec<&str> {
        let mut out = Vec::new();
        self.collect_frames(&mut out);
        out
    }

    fn collect_frames<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Self::In { frame, motion } => {
                out.push(frame);
                motion.collect_frames(out);
            }
            Self::Sum(parts) => parts.iter().for_each(|m| m.collect_frames(out)),
            Self::Sequence(pieces) => pieces.iter().for_each(|p| p.motion.collect_frames(out)),
            Self::Repeat { motion, .. }
            | Self::Warp { motion, .. }
            | Self::Reverse { motion, .. }
            | Self::Mirror { motion, .. }
            | Self::Scale { motion, .. } => motion.collect_frames(out),
            _ => {}
        }
    }
}
