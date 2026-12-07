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

use cav_core::time::{SPAN, Time};
use cav_core::{Pose, Vec3};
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

thread_local! {
    /// Extra metres a sequence's joint may be a jump of, on this thread: set only while the
    /// scene a rule's events make is checked ([`JointSlack`]).
    static JOINT_SLACK: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

/// While alive, the joints of sequences on this thread may be `slack` metres further apart than
/// [`JOINT_TOLERANCE`]. An event switches a body's motion at the instant its condition is found,
/// within 2⁻³⁰ s of the crossing; two motions that meet at the crossing are `(v₁ + v₂) · 2⁻³⁰` m
/// apart there, which no author can avoid (TASK-S6-14).
pub(crate) struct JointSlack(f64);

impl JointSlack {
    /// Allows `slack` metres until the guard is dropped.
    pub(crate) fn allow(slack: f64) -> Self {
        Self(JOINT_SLACK.replace(slack))
    }
}

impl Drop for JointSlack {
    fn drop(&mut self) {
        JOINT_SLACK.set(self.0);
    }
}

fn joint_tolerance() -> f64 {
    JOINT_TOLERANCE + JOINT_SLACK.get()
}

/// Raw kink buffer cap before sorting and 1-ns deduplication; at least a third of a repeat's
/// entries (seam plus both copy endpoints at worst) are distinct past 1 ns, so deduplicating and
/// truncating to [`BREAKS_DEDUP_CAP`] never brings an over-limit body back within [`MAX_BREAKS`].
pub(crate) const BREAKS_RAW_CAP: usize = 3 * MAX_BREAKS + 6;
/// Sorted, 1-ns-deduplicated kink cap: two past [`MAX_BREAKS`] so `Poses::check` refuses.
pub(crate) const BREAKS_DEDUP_CAP: usize = MAX_BREAKS + 2;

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
            Self::SineInOut => 0.5 * (1.0 - cav_core::trig::cos_turns(0.5 * u)),
            Self::QuadIn => u * u,
            Self::QuadOut => 1.0 - (1.0 - u) * (1.0 - u),
        }
    }

    /// The derivative `d(apply)/du` on `(0, 1)` (`0` outside).
    #[must_use]
    pub fn slope(self, u: f64) -> f64 {
        if !(0.0..1.0).contains(&u) {
            return 0.0;
        }
        match self {
            Self::Linear => 1.0,
            Self::Smoothstep => 6.0 * u * (1.0 - u),
            Self::Smootherstep => {
                let w = 1.0 - u;
                30.0 * u * u * w * w
            }
            Self::SineInOut => std::f64::consts::FRAC_PI_2 * cav_core::trig::sin_turns(0.5 * u),
            Self::QuadIn => 2.0 * u,
            Self::QuadOut => 2.0 * (1.0 - u),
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

/// `a + b = s + e` exactly (Knuth).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `a · b = p + q` exactly (Dekker, `+ − ×` only, no fused multiply-add: the same bits on every
/// target).
fn two_product(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2²⁷ + 1
    let split = |x: f64| {
        let c = SPLIT * x;
        let hi = c - (c - x);
        (hi, x - hi)
    };
    let p = a * b;
    if !p.is_finite() {
        return (p, 0.0);
    }
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

/// `x > 0` decomposed as `m · 2ᵉ` with `m` odd.
fn decompose_pos(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let (biased, fraction) = (((bits >> 52) & 0x7ff) as i32, bits & ((1 << 52) - 1));
    let (m, e) = if biased == 0 { (fraction, -1074) } else { (fraction | (1 << 52), biased - 1075) };
    let tz = m.trailing_zeros();
    (m >> tz, e + tz as i32)
}

/// `rate · t` as a time, the span's part exact (`span · (rate · 2²⁰)` in integers via
/// [`Time::from_periods`]), the offset's split with Dekker's [`two_product`] (`rate · offset = p +
/// q` exactly), and `q` and `rate · low` added with their roundings kept ([`Time::add_exact`]), so
/// that any dyadic rate (not only powers of two) gives the same bits for the same instant however
/// it was reached. When `rate == 1.0` and `span == 0`, `q == 0.0` so `t` is returned bit for bit.
fn scale_time(t: Time, rate: f64) -> Time {
    if !t.is_finite() || !rate.is_finite() {
        return Time::from_seconds(t.seconds() * rate);
    }
    let (p, q) = two_product(rate, t.offset());
    let mut out = if t.span() == 0 {
        Time::from_seconds(p)
    } else {
        Time::from_periods(t.span(), rate * SPAN).add_exact(p)
    };
    if q != 0.0 {
        out = out.add_exact(q);
    }
    if t.low() != 0.0 {
        out = out.add_exact(rate * t.low());
    }
    out
}

/// `t / rate` as a time, the span's part by exact `i128` division: `rate = m · 2ᵉ` and
/// `span · 2²⁰ / rate = span · 2^(20 − e) / m`, whole seconds and a remainder over `m`, so a
/// quotient at thirty years (or a millennium) keeps its sub-nanosecond digits for non-dyadic as
/// well as dyadic rates. Falls back to `f64` seconds only when `|span| · 2^(20 − e)` overflows
/// `i128`.
fn divide_time(t: Time, rate: f64) -> Time {
    if !(t.is_finite() && rate.is_finite() && rate > 0.0) {
        return Time::from_seconds(t.seconds() / rate);
    }
    if t.span() == 0 {
        return Time::from_seconds((t.offset() + t.low()) / rate);
    }
    let (m, e) = decompose_pos(rate);
    let shift = 20 - e;
    let m = i128::from(m);
    let (whole, rest, denom) = if shift >= 0 {
        let Some(sh) = u32::try_from(shift).ok() else {
            return Time::from_seconds(t.seconds() / rate);
        };
        let Some(mag) =
            u128::from(t.span().unsigned_abs()).checked_shl(sh).filter(|&u| u <= i128::MAX as u128)
        else {
            return Time::from_seconds(t.seconds() / rate);
        };
        let n = if t.span() < 0 { -(mag as i128) } else { mag as i128 };
        (n.div_euclid(m), n.rem_euclid(m), m as f64)
    } else {
        let Some(down) = u32::try_from(-shift).ok() else {
            return Time::from_seconds(t.seconds() / rate);
        };
        let Some(d) = m.checked_shl(down).filter(|&d| d >> down == m) else {
            return Time::from_seconds(t.seconds() / rate);
        };
        let n = i128::from(t.span());
        (n.div_euclid(d), n.rem_euclid(d), d as f64)
    };
    let (spans, seconds) = (whole.div_euclid(1 << 20), whole.rem_euclid(1 << 20));
    let extra = (t.offset() + t.low()) / rate;
    if !extra.is_finite() {
        return if extra > 0.0 { Time::MAX } else { Time::MIN };
    }
    let k = (extra / SPAN).trunc();
    let extra_rest = extra - k * SPAN;
    let total_spans = spans.saturating_add(k as i128);
    let Some(total_spans) = i64::try_from(total_spans).ok().filter(|&s| s != i64::MIN && s != i64::MAX)
    else {
        return if total_spans > 0 { Time::MAX } else { Time::MIN };
    };
    let (s1, e1) = two_sum(seconds as f64, extra_rest);
    Time::new(total_spans, s1 + (e1 + rest as f64 / denom))
}

impl TimeMap {
    /// The motion's clock at the scene's `t`. A rate scales the span's part in integers and the
    /// offset's by `two_product`, an easing takes its window's seconds from the exact difference,
    /// so neither loses a digit at a late time.
    #[must_use]
    pub fn apply(&self, t: Time) -> Time {
        match *self {
            Self::Rate { rate, offset } => {
                let scaled = scale_time(t, rate);
                if offset == 0.0 { scaled } else { scaled.add_exact(offset) }
            }
            Self::Eased { from, until, ease } => {
                let (start, end) = (Time::from_seconds(from), Time::from_seconds(until));
                if t <= start || t >= end {
                    t
                } else {
                    start + (until - from) * ease.apply(t.since_exact(start) / (until - from))
                }
            }
        }
    }

    /// The scene's time at which the motion's clock reads `tau`.
    #[must_use]
    pub fn invert(&self, tau: Time) -> Time {
        match *self {
            Self::Rate { rate, offset } => divide_time(tau.add_exact(-offset), rate),
            Self::Eased { from, until, ease } => {
                let (start, end) = (Time::from_seconds(from), Time::from_seconds(until));
                if tau <= start || tau >= end {
                    tau
                } else {
                    start + (until - from) * ease.invert(tau.since_exact(start) / (until - from))
                }
            }
        }
    }

    /// Instantaneous rate `d(apply(t))/dt` (right-hand at an easing window's start).
    #[must_use]
    pub fn rate_at(&self, t: Time) -> f64 {
        match *self {
            Self::Rate { rate, .. } => rate,
            Self::Eased { from, until, ease } => {
                let (start, end) = (Time::from_seconds(from), Time::from_seconds(until));
                if t < start || t >= end { 1.0 } else { ease.slope(t.since_exact(start) / (until - from)) }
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

/// A point on a path: `[x, y, z]` (east, north, up), metres, in the frame of the motion.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
#[schemars(extend("x-unit" = "m"))]
pub struct Point(pub [f64; 3]);

/// A stop on a walk: where, and how long it waits there.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Stop {
    /// The place, metres.
    #[schemars(extend("x-unit" = "m"))]
    pub at: [f64; 3],
    /// How long it stands there, seconds; 0 to walk through. A stop with a dwell is reached
    /// exactly (its corner is not rounded).
    #[schemars(range(min = 0.0, max = 1.0e12))]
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
    fn pose(&self, body: usize, t: Time) -> Pose;
    /// The world-frame velocity (m/s) of body `body`'s centre at `t`.
    fn velocity(&self, _body: usize, _t: Time) -> [f64; 3] {
        [0.0; 3]
    }
    /// The world-frame angular velocity (rad/s) of body `body` at `t`.
    fn spin(&self, _body: usize, _t: Time) -> [f64; 3] {
        [0.0; 3]
    }
    /// Adds the times in `[lo, hi]` at which body `body`'s pose has a kink.
    fn breaks(&self, body: usize, lo: Time, hi: Time, out: &mut Vec<Time>);
    /// Whether (and how) body `body`'s pose repeats.
    fn cycle(&self, body: usize) -> Cycle;
    /// The quickest oscillation in body `body`'s pose, hertz.
    fn fastest(&self, body: usize) -> f64;
}

/// Frames for a motion with no scene: every frame is at rest at the origin, unturned.
#[derive(Clone, Copy, Debug)]
pub struct NoFrames;

impl Frames for NoFrames {
    fn pose(&self, _: usize, _: Time) -> Pose {
        Pose::at(Vec3::ZERO)
    }
    fn breaks(&self, _: usize, _: Time, _: Time, _: &mut Vec<Time>) {}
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
    Plain(Box<Motion>),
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
pub const KINDS: [&str; 19] = [
    "Static",
    "Pass",
    "Linear",
    "Circular",
    "Pendulum",
    "Sphere",
    "Modes",
    "Live",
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
            | Motion::Modes { .. }
            | Motion::Live(_) => Self::Plain(Box::new(motion.clone())),
            Motion::Path { points, curve, corners, speed, ramp, start } => {
                let through = match curve {
                    CurveKind::Polyline => Through::Polyline,
                    CurveKind::CatmullRom => Through::CatmullRom,
                    CurveKind::Bezier => Through::Bezier,
                };
                let radii = vec![*corners; points.len()];
                let route = Route::new(&points.iter().map(|p| p.0).collect::<Vec<V>>(), through, &radii)
                    .map_err(|e| format!("{at}.Path.points: {e}"))?;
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
                if !length.is_finite() || length < 1.0e-12 {
                    return Err(format!(
                        "{at}.Mirror.normal: {normal:?} has no direction; the plane needs a normal"
                    ));
                }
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
    pub fn eval(&self, t: Time, gravity: f64, frames: &dyn Frames) -> Pose {
        match self {
            Self::Plain(motion) => Pose::at(Vec3::from_array(motion.position(t, gravity))),
            Self::Walk { route, timing, start } => Pose::at(Vec3::from_array(
                route.at(timing.distance(t.since_exact(Time::from_seconds(*start)))),
            )),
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
                let k = ends.partition_point(|&end| Time::from_seconds(end) < t);
                if k < nodes.len() {
                    nodes[k].eval(t, gravity, frames)
                } else {
                    // After the last piece: where it ended.
                    nodes[nodes.len() - 1].eval(Time::from_seconds(ends[ends.len() - 1]), gravity, frames)
                }
            }
            Self::Repeat { period, node } => {
                // The phase of the repeat, from the exact remainder: no digit lost at a late time.
                node.eval(Time::from_seconds(t.rem(*period)), gravity, frames)
            }
            Self::Warp { map, node } => node.eval(map.apply(t), gravity, frames),
            Self::Reverse { about, node } => node.eval((-t).add_exact(2.0 * about), gravity, frames),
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

    /// Analytical velocity `[vx, vy, vz]` (m/s) of the compiled tree at `t` (right-hand at a kink).
    #[must_use]
    pub fn velocity(&self, t: Time, gravity: f64, frames: &dyn Frames) -> V {
        match self {
            Self::Plain(motion) => motion.velocity(t, gravity),
            Self::Walk { route, timing, start } => {
                let tau = t.since_exact(Time::from_seconds(*start));
                let speed = timing.speed_at(tau);
                if speed == 0.0 { [0.0; 3] } else { scaled(route.tangent(timing.distance(tau)), speed) }
            }
            Self::Keys { keys, between, tangents } => velocity_keys(keys, *between, tangents, t),
            Self::Sum(nodes) => nodes.iter().fold([0.0; 3], |v, n| add(v, n.velocity(t, gravity, frames))),
            Self::Sequence { ends, nodes } => {
                let k = ends.partition_point(|&end| Time::from_seconds(end) <= t);
                if k < nodes.len() { nodes[k].velocity(t, gravity, frames) } else { [0.0; 3] }
            }
            Self::Repeat { period, node } => {
                node.velocity(Time::from_seconds(t.rem(*period)), gravity, frames)
            }
            Self::Warp { map, node } => {
                let rate = map.rate_at(t);
                if rate == 0.0 {
                    [0.0; 3]
                } else {
                    scaled(node.velocity(map.apply(t), gravity, frames), rate)
                }
            }
            Self::Reverse { about, node } => {
                scaled(node.velocity((-t).add_exact(2.0 * about), gravity, frames), -1.0)
            }
            Self::Mirror { normal, node, .. } => {
                let v = node.velocity(t, gravity, frames);
                sub(v, scaled(*normal, 2.0 * dot(*normal, v)))
            }
            Self::Scale { factor, node, .. } => scaled(node.velocity(t, gravity, frames), *factor),
            Self::In { frame, node } => {
                let local_pos = node.eval(t, gravity, frames).position;
                let local_vel = Vec3::from_array(node.velocity(t, gravity, frames));
                let frame_pose = frames.pose(*frame, t);
                let v_frame = Vec3::from_array(frames.velocity(*frame, t));
                let w_frame = Vec3::from_array(frames.spin(*frame, t));
                let (r_world, v_rel) = if frame_pose.rotation.is_identity() {
                    (local_pos, local_vel)
                } else {
                    (frame_pose.rotation.rotate(local_pos), frame_pose.rotation.rotate(local_vel))
                };
                (v_frame + w_frame.cross(r_world) + v_rel).to_array()
            }
        }
    }

    /// World-frame angular velocity `[wx, wy, wz]` (rad/s) of [`Self::eval`]'s rotation at `t`
    /// (zero unless the tree passes through an `In` frame that turns).
    #[must_use]
    pub fn spin(&self, t: Time, frames: &dyn Frames) -> V {
        match self {
            Self::Plain(_) | Self::Walk { .. } | Self::Keys { .. } | Self::Sum(_) => [0.0; 3],
            Self::Sequence { ends, nodes } => {
                let k = ends.partition_point(|&end| Time::from_seconds(end) <= t);
                if k < nodes.len() { nodes[k].spin(t, frames) } else { [0.0; 3] }
            }
            Self::Repeat { period, node } => node.spin(Time::from_seconds(t.rem(*period)), frames),
            Self::Warp { map, node } => {
                let rate = map.rate_at(t);
                if rate == 0.0 { [0.0; 3] } else { scaled(node.spin(map.apply(t), frames), rate) }
            }
            Self::Reverse { about, node } => scaled(node.spin((-t).add_exact(2.0 * about), frames), -1.0),
            Self::Mirror { node, .. } | Self::Scale { node, .. } => node.spin(t, frames),
            Self::In { frame, node } => {
                let w_frame = Vec3::from_array(frames.spin(*frame, t));
                let w_local = Vec3::from_array(node.spin(t, frames));
                let q = frames.pose(*frame, t).rotation;
                let w_rel = if q.is_identity() { w_local } else { q.rotate(w_local) };
                (w_frame + w_rel).to_array()
            }
        }
    }

    /// Appends `(frame_body, query_time)` for every `In` node that [`Self::eval`] or
    /// [`Self::velocity`] at `t` will ask `frames` for, so [`crate::Poses::pose`] and
    /// [`crate::Poses::kinematics`] can evaluate reachable frames bottom-up iteratively.
    pub(crate) fn frame_queries(&self, t: Time, out: &mut Vec<(usize, Time)>) {
        match self {
            Self::Plain(_) | Self::Walk { .. } | Self::Keys { .. } => {}
            Self::Sum(nodes) => nodes.iter().for_each(|n| n.frame_queries(t, out)),
            Self::Sequence { ends, nodes } => {
                let k = ends.partition_point(|&end| Time::from_seconds(end) < t);
                if k < nodes.len() {
                    nodes[k].frame_queries(t, out);
                } else if let (Some(&end), Some(last)) = (ends.last(), nodes.last()) {
                    last.frame_queries(Time::from_seconds(end), out);
                }
                let kv = ends.partition_point(|&end| Time::from_seconds(end) <= t);
                if kv != k && kv < nodes.len() {
                    nodes[kv].frame_queries(t, out);
                }
            }
            Self::Repeat { period, node } => node.frame_queries(Time::from_seconds(t.rem(*period)), out),
            Self::Warp { map, node } => node.frame_queries(map.apply(t), out),
            Self::Reverse { about, node } => node.frame_queries((-t).add_exact(2.0 * about), out),
            Self::Mirror { node, .. } | Self::Scale { node, .. } => node.frame_queries(t, out),
            Self::In { frame, node } => {
                out.push((*frame, t));
                node.frame_queries(t, out);
            }
        }
    }

    /// The times in `[lo, hi]` at which the motion has a kink (a jump, or a change of velocity or
    /// of curvature), seconds, unsorted: [`Self::breaks`] sorts. Derived through the tree: a
    /// sequence's joints and its pieces' kinks within their windows, a repeat's seams and its
    /// child's kinks in every copy, a warp's, reverse's and frame's mapped. Saturates past
    /// [`MAX_BREAKS`] so nested repeats cannot blow up memory or time.
    pub fn breaks_into(&self, lo: Time, hi: Time, frames: &dyn Frames, out: &mut Vec<Time>) {
        if lo.partial_cmp(&hi).is_none_or(std::cmp::Ordering::is_gt) || out.len() >= BREAKS_RAW_CAP {
            return;
        }
        let push = |t: Time, out: &mut Vec<Time>| {
            if out.len() < BREAKS_RAW_CAP && t >= lo && t <= hi {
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
                let start = Time::from_seconds(*start);
                for k in timing.kinks() {
                    push(start + k, out);
                }
                for s in route.joints() {
                    push(start + timing.time_at(s), out);
                }
            }
            // Every key, for every kind: a cubic through Catmull–Rom tangents is smooth in velocity
            // there but its acceleration jumps at each (a kink, by this module's definition).
            Self::Keys { keys, .. } => keys.iter().for_each(|k| push(Time::from_seconds(k.t), out)),
            Self::Sum(nodes) => {
                for n in nodes {
                    n.breaks_into(lo, hi, frames, out);
                    if out.len() >= BREAKS_RAW_CAP {
                        dedup_breaks(out);
                        if out.len() >= BREAKS_DEDUP_CAP {
                            return;
                        }
                    }
                }
            }
            Self::Sequence { ends, nodes } => {
                let mut from: Option<Time> = None;
                for (end, node) in ends.iter().zip(nodes) {
                    let end = Time::from_seconds(*end);
                    push(end, out);
                    // The piece's own kinks, inside its window.
                    let start = from.map_or(lo, |f| if f > lo { f } else { lo });
                    let stop = if end < hi { end } else { hi };
                    if start <= stop {
                        let inner = node.breaks(start, stop, frames);
                        for t in inner {
                            if from.is_none_or(|f| t > f) && t <= end {
                                out.push(t);
                                if out.len() >= BREAKS_RAW_CAP {
                                    break;
                                }
                            }
                        }
                    }
                    from = Some(end);
                    if out.len() >= BREAKS_RAW_CAP {
                        dedup_breaks(out);
                        if out.len() >= BREAKS_DEDUP_CAP {
                            return;
                        }
                    }
                }
            }
            Self::Repeat { period, node } => {
                // One seam, and the child's kinks, in every copy that meets the window. Saturates
                // both the inner list (`breaks` caps at `BREAKS_DEDUP_CAP`) and the outer buffer
                // (`BREAKS_RAW_CAP`), so nested repeats stop in bounded time and memory.
                if !(*period > 0.0 && period.is_finite()) {
                    return;
                }
                let period_t = Time::from_seconds(*period);
                if *period <= 2.0e-9 {
                    // Sub-2-ns repeats step directly in `Time` without `i64` copy indices (which
                    // overflow at `period <= 2e-28` s or clamp past `2.3e18` copies). Every `Time`
                    // has `|offset| < 2²⁰` (`ulp <= 1.16e-10` s), so `stride >= 2e-9` s strictly
                    // advances by `> 1.88` ns (> 1 ns dedup threshold) at every instant.
                    let span = hi.since(lo);
                    if span > 2.0e-9 {
                        let base_stride = if *period >= 1.0e-18 {
                            ((2.0e-9 / *period).ceil() * *period).max(2.0e-9)
                        } else {
                            2.0e-9
                        };
                        let span_stride =
                            if span.is_finite() { span / (BREAKS_RAW_CAP as f64 + 1.0) } else { base_stride };
                        let stride = if span_stride > base_stride && *period >= 1.0e-18 {
                            ((span_stride / *period).floor() * *period).max(base_stride)
                        } else if span_stride > base_stride {
                            span_stride
                        } else {
                            base_stride
                        };
                        let mut t = lo;
                        while t <= hi && out.len() < BREAKS_RAW_CAP {
                            out.push(t);
                            let next = t + stride;
                            if next <= t {
                                break;
                            }
                            t = next;
                        }
                    } else {
                        let rem = lo.rem(*period);
                        if rem.is_finite() {
                            let mut t = if rem == 0.0 { lo } else { lo + (*period - rem) };
                            let step = (*period).max(1.0e-9);
                            for _ in 0..3 {
                                if t > hi {
                                    break;
                                }
                                push(t, out);
                                let next = t + step;
                                if next <= t {
                                    break;
                                }
                                t = next;
                            }
                        }
                    }
                } else if hi.since(lo) / *period > (BREAKS_RAW_CAP as f64 + 2.0) {
                    // `[lo, hi]` spans more than `BREAKS_RAW_CAP` copies of `*period > 2e-9` s:
                    // saturate `out` with evenly spaced true seams across `[lo, hi]` directly in
                    // `Time`, so neither a late warped clock (`|lo / period| > i64::MAX`) nor an
                    // outer high-rate `Warp` collapses the count below `MAX_BREAKS`.
                    let copies = hi.since(lo) / *period;
                    let every = if copies.is_finite() {
                        (copies / (BREAKS_RAW_CAP as f64 + 1.0)).floor().max(1.0)
                    } else {
                        1.0
                    };
                    let stride = every * *period;
                    let rem = lo.rem(*period);
                    let mut t = if rem.is_finite() && rem > 0.0 { lo + (*period - rem) } else { lo };
                    while t <= hi && out.len() < BREAKS_RAW_CAP {
                        out.push(t);
                        let next = t + stride;
                        if next <= t {
                            break;
                        }
                        t = next;
                    }
                } else if let (Some(first), Some(raw_last)) =
                    (try_copy_of(lo, *period), try_copy_of(hi, *period))
                {
                    if raw_last.saturating_sub(first) <= 2 {
                        for k in first..=raw_last.saturating_add(1) {
                            let base = Time::from_periods(k, *period);
                            let next = Time::from_periods(k.saturating_add(1), *period);
                            push(base, out);
                            if next >= lo && base <= hi {
                                let sub_lo = if lo <= base {
                                    Time::ZERO
                                } else {
                                    (lo.minus(base) + -1.0e-7).clamp(Time::ZERO, period_t)
                                };
                                let sub_hi = if hi >= next {
                                    period_t
                                } else {
                                    (hi.minus(base) + 1.0e-7).clamp(Time::ZERO, period_t)
                                };
                                for t in node.breaks(sub_lo, sub_hi, frames) {
                                    push(base.plus(t), out);
                                    if out.len() >= BREAKS_RAW_CAP {
                                        return;
                                    }
                                }
                            }
                        }
                    } else {
                        let inner = node.breaks(Time::ZERO, period_t, frames);
                        for k in first..=raw_last.saturating_add(1) {
                            let base = Time::from_periods(k, *period);
                            push(base, out);
                            if out.len() >= BREAKS_RAW_CAP {
                                return;
                            }
                            for &t in &inner {
                                push(base.plus(t), out);
                                if out.len() >= BREAKS_RAW_CAP {
                                    return;
                                }
                            }
                        }
                    }
                } else {
                    // `|lo / period|` exceeds `i64` copy indices while `[lo, hi]` spans at most
                    // `BREAKS_RAW_CAP + 2` copies: step copy bases from `lo - rem` in `Time`.
                    let rem = lo.rem(*period);
                    let mut base = if rem.is_finite() { lo.minus(Time::from_seconds(rem)) } else { lo };
                    let limit = hi.plus(period_t);
                    if hi.since(lo) <= 2.0 * *period {
                        for _ in 0..4 {
                            let next = base.plus(period_t);
                            push(base, out);
                            if next >= lo && base <= hi {
                                let sub_lo = if lo <= base {
                                    Time::ZERO
                                } else {
                                    (lo.minus(base) + -1.0e-7).clamp(Time::ZERO, period_t)
                                };
                                let sub_hi = if hi >= next {
                                    period_t
                                } else {
                                    (hi.minus(base) + 1.0e-7).clamp(Time::ZERO, period_t)
                                };
                                for t in node.breaks(sub_lo, sub_hi, frames) {
                                    push(base.plus(t), out);
                                    if out.len() >= BREAKS_RAW_CAP {
                                        return;
                                    }
                                }
                            }
                            if next <= base || next > limit {
                                break;
                            }
                            base = next;
                        }
                    } else {
                        let inner = node.breaks(Time::ZERO, period_t, frames);
                        while base <= limit && out.len() < BREAKS_RAW_CAP {
                            push(base, out);
                            if out.len() >= BREAKS_RAW_CAP {
                                return;
                            }
                            for &t in &inner {
                                push(base.plus(t), out);
                                if out.len() >= BREAKS_RAW_CAP {
                                    return;
                                }
                            }
                            let next = base.plus(period_t);
                            if next <= base {
                                break;
                            }
                            base = next;
                        }
                    }
                }
            }
            Self::Warp { map, node } => {
                let (a, b) = (map.apply(lo), map.apply(hi));
                let (lo_m, hi_m) = if a < b { (a, b) } else { (b, a) };
                for tau in node.breaks(lo_m, hi_m, frames) {
                    push(map.invert(tau), out);
                    if out.len() >= BREAKS_RAW_CAP {
                        break;
                    }
                }
                if let TimeMap::Eased { from, until, .. } = map {
                    push(Time::from_seconds(*from), out);
                    push(Time::from_seconds(*until), out);
                }
            }
            Self::Reverse { about, node } => {
                let reflect = |x: Time| (-x) + 2.0 * about;
                for tau in node.breaks(reflect(hi), reflect(lo), frames) {
                    push(reflect(tau), out);
                    if out.len() >= BREAKS_RAW_CAP {
                        break;
                    }
                }
            }
            Self::Mirror { node, .. } | Self::Scale { node, .. } => node.breaks_into(lo, hi, frames, out),
            Self::In { frame, node } => {
                frames.breaks(*frame, lo, hi, out);
                if out.len() >= BREAKS_RAW_CAP {
                    dedup_breaks(out);
                    if out.len() >= BREAKS_DEDUP_CAP {
                        return;
                    }
                }
                node.breaks_into(lo, hi, frames, out);
            }
        }
    }

    /// The kinks in `[lo, hi]`, sorted, each once (capped past [`MAX_BREAKS`]): see
    /// [`Self::breaks_into`].
    #[must_use]
    pub fn breaks(&self, lo: Time, hi: Time, frames: &dyn Frames) -> Vec<Time> {
        let mut out = Vec::new();
        self.breaks_into(lo, hi, frames, &mut out);
        dedup_breaks(&mut out);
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
            // A sequence stops after its last piece: it repeats only if it never moves.
            Self::Sequence { nodes, .. } => {
                if nodes.iter().all(|n| n.cycle(gravity, frames) == Cycle::Still) {
                    Cycle::Still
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
        let raw = match self {
            Self::Plain(motion) => motion.fastest(gravity),
            Self::Walk { route, timing, .. } => {
                // Each smooth stretch is one piece of the route: it is looked at as often as the
                // longest piece takes to walk.
                let longest = route.longest_piece();
                if longest > 0.0 { (timing.top_speed() / longest).min(f64::MAX) } else { 0.0 }
            }
            Self::Keys { keys, .. } => {
                let widest = keys.windows(2).map(|w| w[1].t - w[0].t).fold(0.0, f64::max);
                if widest > 0.0 { (1.0 / widest).min(f64::MAX) } else { 0.0 }
            }
            Self::Sum(nodes) => {
                nodes.iter().map(|n| n.fastest(gravity, frames)).fold(0.0, |a, b| (a + b).min(f64::MAX))
            }
            Self::Sequence { nodes, .. } => {
                nodes.iter().map(|n| n.fastest(gravity, frames)).fold(0.0, f64::max)
            }
            Self::Repeat { period, node } => node.fastest(gravity, frames).max((1.0 / period).min(f64::MAX)),
            Self::Warp { map, node } => (node.fastest(gravity, frames) * map.steepest()).min(f64::MAX),
            Self::Reverse { node, .. } | Self::Mirror { node, .. } | Self::Scale { node, .. } => {
                node.fastest(gravity, frames)
            }
            Self::In { frame, node } => {
                (frames.fastest(*frame) + node.fastest(gravity, frames)).min(f64::MAX)
            }
        };
        raw.min(f64::MAX)
    }

    /// A bound on the speed over all time, metres per second ([`Motion::speed_bound`]): `None`
    /// where there is none (`Step` keys, a body in another body's frame, a live body).
    #[must_use]
    pub fn speed_bound(&self, gravity: f64) -> Option<f64> {
        let norm = |v: V| dot(v, v).sqrt();
        match self {
            Self::Plain(motion) => motion.plain_speed_bound(gravity),
            Self::Walk { timing, .. } => Some(timing.top_speed()),
            Self::Keys { keys, between, tangents } => match between {
                Between::Step => None,
                Between::Linear => Some(
                    keys.windows(2)
                        .map(|w| norm(sub(w[1].at, w[0].at)) / (w[1].t - w[0].t))
                        .fold(0.0, f64::max),
                ),
                // The velocity of a cubic Hermite piece is a quadratic Bézier with control points
                // `m0`, `3Δ/h − m0 − m1`, `m1`: it stays in their convex hull.
                Between::Cubic => {
                    let mut most = 0.0_f64;
                    for (i, w) in keys.windows(2).enumerate() {
                        let h = w[1].t - w[0].t;
                        let (m0, m1) = (tangents[i], tangents[i + 1]);
                        let middle = sub(sub(scaled(sub(w[1].at, w[0].at), 3.0 / h), m0), m1);
                        most = most.max(norm(m0)).max(norm(m1)).max(norm(middle));
                    }
                    Some(most)
                }
            },
            Self::Sum(nodes) => nodes.iter().map(|n| n.speed_bound(gravity)).sum::<Option<f64>>(),
            Self::Sequence { nodes, .. } => nodes
                .iter()
                .map(|n| n.speed_bound(gravity))
                .try_fold(0.0_f64, |most, s| s.map(|s| most.max(s))),
            Self::Repeat { node, .. } | Self::Reverse { node, .. } | Self::Mirror { node, .. } => {
                node.speed_bound(gravity)
            }
            Self::Warp { map, node } => node.speed_bound(gravity).map(|s| s * map.steepest()),
            Self::Scale { factor, node, .. } => node.speed_bound(gravity).map(|s| s * factor.abs()),
            Self::In { .. } => None,
        }
        .filter(|s| s.is_finite())
    }

    /// [`Self::speed_bound`] from `from`, valid up to an instant `until ≤ limit` ([`Motion::speed_until`]).
    #[must_use]
    pub fn speed_until(&self, gravity: f64, from: Time, limit: Time) -> Option<(f64, Time)> {
        let sooner = |a: Time, b: Time| if b < a { b } else { a };
        match self {
            Self::Plain(motion) => motion.plain_speed_until(gravity, from, limit),
            Self::Walk { start, .. } => {
                let begin = Time::from_seconds(*start);
                if from < begin {
                    Some((0.0, sooner(limit, begin)))
                } else {
                    self.speed_bound(gravity).map(|s| (s, limit))
                }
            }
            Self::Keys { keys, between, .. } if *between != Between::Step => {
                let (first, last) =
                    (Time::from_seconds(keys[0].t), Time::from_seconds(keys[keys.len() - 1].t));
                if from < first {
                    Some((0.0, sooner(limit, first)))
                } else if from >= last {
                    Some((0.0, limit))
                } else {
                    self.speed_bound(gravity).map(|s| (s, sooner(limit, last)))
                }
            }
            Self::Sum(nodes) => {
                let (mut speed, mut until) = (0.0, limit);
                for node in nodes {
                    let (s, u) = node.speed_until(gravity, from, limit)?;
                    speed += s;
                    until = sooner(until, u);
                }
                Some((speed, until))
            }
            Self::Sequence { ends, nodes } => {
                let k = ends.partition_point(|&end| Time::from_seconds(end) <= from);
                if k >= nodes.len() {
                    return Some((0.0, limit));
                }
                let end = Time::from_seconds(ends[k]);
                let (s, u) = nodes[k].speed_until(gravity, from, sooner(limit, end))?;
                Some((s, sooner(u, end)))
            }
            _ => self.speed_bound(gravity).map(|s| (s, limit)),
        }
    }

    /// Checks that the pieces of every sequence meet, and every repeat closes, to
    /// [`JOINT_TOLERANCE`] in world metres (accounting for any enclosing [`Self::Scale`]), at the
    /// times they are given: the first place two pieces differ is named in words, with the gap.
    /// `at` is the path of the motion in the spec (such as `bodies[2].motion`).
    ///
    /// # Errors
    /// The joint or seam that is a jump.
    pub fn check_joints(&self, at: &str, gravity: f64, frames: &dyn Frames) -> Result<(), String> {
        self.check_joints_scaled(at, gravity, 1.0, frames)
    }

    fn check_joints_scaled(
        &self,
        at: &str,
        gravity: f64,
        scale: f64,
        frames: &dyn Frames,
    ) -> Result<(), String> {
        match self {
            Self::Plain(_) | Self::Walk { .. } | Self::Keys { .. } => Ok(()),
            Self::Sum(nodes) => nodes.iter().enumerate().try_for_each(|(i, n)| {
                n.check_joints_scaled(&format!("{at}.Sum[{i}]"), gravity, scale, frames)
            }),
            Self::Sequence { ends, nodes } => {
                for (k, node) in nodes.iter().enumerate() {
                    node.check_joints_scaled(&format!("{at}.Sequence[{k}].motion"), gravity, scale, frames)?;
                }
                for k in 0..nodes.len().saturating_sub(1) {
                    let t = Time::from_seconds(ends[k]);
                    let (a, b) = (
                        nodes[k].eval(t, gravity, frames).position.to_array(),
                        nodes[k + 1].eval(t, gravity, frames).position.to_array(),
                    );
                    let gap = scale * distance(a, b);
                    if gap > joint_tolerance() {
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
                node.check_joints_scaled(&format!("{at}.Repeat.motion"), gravity, scale, frames)?;
                let (a, b) = (
                    node.eval(Time::ZERO, gravity, frames).position.to_array(),
                    node.eval(Time::from_seconds(*period), gravity, frames).position.to_array(),
                );
                let gap = scale * distance(a, b);
                if gap > JOINT_TOLERANCE {
                    return Err(format!(
                        "{at}.Repeat: the seam every {period} s is a jump of {gap:.6e} m: the motion is at {b:?} \
                         when its period ends and at {a:?} when it starts again; give the period it closes in"
                    ));
                }
                Ok(())
            }
            Self::Warp { node, .. } => {
                node.check_joints_scaled(&format!("{at}.Warp.motion"), gravity, scale, frames)
            }
            Self::Reverse { node, .. } => {
                node.check_joints_scaled(&format!("{at}.Reverse.motion"), gravity, scale, frames)
            }
            Self::Mirror { node, .. } => {
                node.check_joints_scaled(&format!("{at}.Mirror.motion"), gravity, scale, frames)
            }
            Self::Scale { factor, node, .. } => {
                node.check_joints_scaled(&format!("{at}.Scale.motion"), gravity, scale * factor.abs(), frames)
            }
            Self::In { node, .. } => {
                node.check_joints_scaled(&format!("{at}.In.motion"), gravity, scale, frames)
            }
        }
    }
}

pub(crate) fn dedup_breaks(out: &mut Vec<Time>) {
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // Each once: two that differ by rounding alone (a copy's end and the next copy's seam, a
    // nanosecond at most) are one.
    out.dedup_by(|a, b| a.since(*b).abs() <= 1.0e-9);
    out.truncate(BREAKS_DEDUP_CAP);
}

/// Which copy of a repeat of `period` seconds `t` is in: `k = ⌊t / period⌋` with
/// `k · period ≤ t < (k + 1) · period`, worked in exact `i128` integers so it keeps integer copy
/// accuracy even when `|t / period| ≥ 2⁵³`. Returns `None` when `|k|` exceeds `i64::MAX / 4` (so
/// the caller never confuses a clamped copy index with a small span of copies).
fn try_copy_of(t: Time, period: f64) -> Option<i64> {
    const LIMIT: i128 = (i64::MAX / 4) as i128;
    if !(period > 0.0 && period.is_finite() && t.is_finite()) {
        return None;
    }
    if t == Time::ZERO {
        return Some(0);
    }
    let (m, e) = decompose_pos(period);
    let (mo, eo) = if t.offset() == 0.0 { (0, 20) } else { decompose_pos(t.offset().abs()) };
    let b = e.min(eo).min(20);
    let up = |x: u128, from: i32| -> Option<i128> {
        let sh = u32::try_from(from - b).ok()?;
        let y = x.checked_shl(sh).filter(|&y| y >> sh == x)?;
        i128::try_from(y).ok()
    };
    if let (Some(a_span), Some(a_off), Some(step)) =
        (up(u128::from(t.span().unsigned_abs()), 20), up(u128::from(mo), eo), up(u128::from(m), e))
    {
        let s_span = if t.span() < 0 { -a_span } else { a_span };
        let s_off = if t.offset() < 0.0 { -a_off } else { a_off };
        if let Some(total) = s_span.checked_add(s_off) {
            let k = total.div_euclid(step);
            return (-LIMIT..=LIMIT).contains(&k).then_some(k as i64);
        }
    }
    let shift = 20 - e;
    if let Some(sh) = u32::try_from(shift).ok()
        && let Some(mag) =
            u128::from(t.span().unsigned_abs()).checked_shl(sh).filter(|&u| u <= i128::MAX as u128)
    {
        let n = if t.span() < 0 { -(mag as i128) } else { mag as i128 };
        let m = i128::from(m);
        let (q1, rem1) = (n.div_euclid(m), n.rem_euclid(m));
        let rem_sec = (rem1 as f64) * (period / m as f64) + t.offset();
        if rem_sec.is_finite() && (rem_sec / period).abs() < (i128::MAX / 2) as f64 {
            let q2 = (rem_sec / period).floor() as i128;
            if let Some(k) = q1.checked_add(q2) {
                return (-LIMIT..=LIMIT).contains(&k).then_some(k as i64);
            }
        }
    }
    let approx = (t.seconds() / period).floor();
    (approx.is_finite() && approx.abs() <= LIMIT as f64).then_some(approx as i64)
}

fn velocity_keys(keys: &[Key], between: Between, tangents: &[V], t: Time) -> V {
    let n = keys.len();
    let at = |k: &Key| Time::from_seconds(k.t);
    if n < 2 || t < at(&keys[0]) || t >= at(&keys[n - 1]) {
        return [0.0; 3];
    }
    let i = keys.partition_point(|k| at(k) <= t) - 1;
    let (a, b) = (keys[i], keys[i + 1]);
    let h = b.t - a.t;
    match between {
        Between::Step => [0.0; 3],
        Between::Linear => scaled(sub(b.at, a.at), 1.0 / h),
        Between::Cubic => {
            let u = t.since_exact(at(&a)) / h;
            let u2 = u * u;
            let (dh00, dh10, dh01, dh11) =
                (6.0 * (u2 - u), 3.0 * u2 - 4.0 * u + 1.0, 6.0 * (u - u2), 3.0 * u2 - 2.0 * u);
            add(
                add(scaled(a.at, dh00 / h), scaled(tangents[i], dh10)),
                add(scaled(b.at, dh01 / h), scaled(tangents[i + 1], dh11)),
            )
        }
    }
}

/// Where the keys put the body at `t`: the first key's place before it and the last's after it.
fn eval_keys(keys: &[Key], between: Between, tangents: &[V], t: Time) -> V {
    let n = keys.len();
    let at = |k: &Key| Time::from_seconds(k.t);
    if t <= at(&keys[0]) {
        return keys[0].at;
    }
    if t >= at(&keys[n - 1]) {
        return keys[n - 1].at;
    }
    let i = keys.partition_point(|k| at(k) <= t) - 1;
    let (a, b) = (keys[i], keys[i + 1]);
    // Seconds since the key before, exact whatever the date.
    let since = t.since_exact(at(&a));
    match between {
        Between::Step => a.at,
        Between::Linear => {
            let u = since / (b.t - a.t);
            add(a.at, scaled(sub(b.at, a.at), u))
        }
        Between::Cubic => {
            let h = b.t - a.t;
            let u = since / h;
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

    /// Whether any node in the tree is [`Self::Live`].
    #[must_use]
    pub fn contains_live(&self) -> bool {
        match self {
            Self::Live(_) => true,
            Self::Sum(parts) => parts.iter().any(Self::contains_live),
            Self::Sequence(pieces) => pieces.iter().any(|p| p.motion.contains_live()),
            Self::Repeat { motion, .. }
            | Self::Warp { motion, .. }
            | Self::Reverse { motion, .. }
            | Self::Mirror { motion, .. }
            | Self::Scale { motion, .. }
            | Self::In { motion, .. } => motion.contains_live(),
            _ => false,
        }
    }
}
