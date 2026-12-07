//! How a body moves: the oscillator library and the straight pass, as plain data.
//!
//! Every motion is a closed form in time, so the forward model can ask where a body is at any
//! instant of a flight. `Linear` and `Circular` are the reference scripts' oscillators
//! (`traj_linear`; `traj_vertical_circle`, `traj_horizontal_circle` and `traj_inclined_circle` are
//! `Circular` with different `u` and `v`); `Pendulum` is their spherical pendulum with its slow
//! precession (`traj_pendulum` of `fig2_multi_directional.py`). `Sphere` is not from the
//! scripts: "forced motion on a sphere" (upgrade report §2.5.1) was not available to read, and
//! the parametrisation was written here first. George has confirmed that it matches the
//! report's (23 Nov 2026).
//!
//! Since TASK-S6-10 a motion is also a *tree* (see [`crate::motion_tree`]): `Path`, `Waypoints` and
//! `Keys` are new leaves, and `Sum`, `Sequence`, `Repeat`, `Warp`, `Reverse`, `Mirror`, `Scale` and
//! `In` are combinators that hold motions of their own. The seven closed forms above keep their
//! bytes and their arithmetic.
//!
//! Frame: metres, x east, y north, z up; seconds; angles in degrees; frequencies in hertz.

use std::f64::consts::TAU;

use cav_core::time::{Time, turns};
use cav_core::trig::{cos_turns, sin_cos_turns, sin_turns};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::motion_tree::{
    Between, CurveKind, Cycle, Key, MAX_MOTION_DEPTH, MAX_MOTION_NODES, MAX_PATH_POINTS, NoFrames, Node,
    Piece, Point, Stop, TimeMap,
};

/// Where a body is as a function of time. Every position is `[x, y, z]` (east, north, up) in
/// metres in the world's frame; a displacement (`amplitude`, `u`, `v`) is in the same axes,
/// relative to its centre. Times are seconds on the scene's clock.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Motion {
    /// At rest.
    Static {
        /// Where it is, metres.
        #[schemars(extend("x-unit" = "m"))]
        position: [f64; 3],
    },
    /// A straight pass at constant speed: at `from` until `start`, then towards `to`, where it stops.
    Pass {
        /// Where it waits before `start`, metres.
        #[schemars(extend("x-unit" = "m"))]
        from: [f64; 3],
        /// Where it stops, metres. Not the same point as `from`.
        #[schemars(extend("x-unit" = "m"))]
        to: [f64; 3],
        /// When it sets off, seconds.
        #[schemars(extend("x-unit" = "s"))]
        start: f64,
        /// Its speed on the way, metres per second.
        #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m/s"))]
        speed: f64,
    },
    /// A linear oscillator: `centre + amplitude · cos(2π·frequency·t + phase)`.
    Linear {
        /// The middle of the swing, metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// The displacement at the top of the swing, metres: its direction is the line of motion.
        #[schemars(extend("x-unit" = "m"))]
        amplitude: [f64; 3],
        /// Hertz.
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        frequency: f64,
        /// Degrees.
        #[schemars(range(min = -3.6e5, max = 3.6e5))]
        #[schemars(extend("x-unit" = "°"))]
        phase: f64,
    },
    /// A circle, or an ellipse: `centre + u · cos θ + v · sin θ`, with `θ = 2π·frequency·t + phase`.
    /// A circle when `u` and `v` are perpendicular and equally long.
    Circular {
        /// The middle of the orbit, metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// Where the body is at θ = 0, relative to the centre, metres.
        #[schemars(extend("x-unit" = "m"))]
        u: [f64; 3],
        /// Where it is a quarter of a turn later, relative to the centre, metres.
        #[schemars(extend("x-unit" = "m"))]
        v: [f64; 3],
        /// Turns per second, hertz.
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        frequency: f64,
        /// Degrees.
        #[schemars(range(min = -3.6e5, max = 3.6e5))]
        #[schemars(extend("x-unit" = "°"))]
        phase: f64,
    },
    /// A spherical pendulum under gravity, small-amplitude solution with the leading precession:
    /// the bob traces an ellipse of semi-axes `major` and `minor` at `√(g/L)/2π` hertz, and the
    /// ellipse turns at `Ω = (3/8)·√(g/L)·major·minor/L²`. The bob hangs `√(L² − x² − y²)` below
    /// the pivot, so its height moves at twice the frequency of its swing.
    Pendulum {
        /// The point it hangs from, metres.
        #[schemars(extend("x-unit" = "m"))]
        pivot: [f64; 3],
        /// The length of the string, metres.
        #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        length: f64,
        /// The longer semi-axis of the bob's ellipse, metres; less than `length`.
        #[schemars(range(min = 0.0, max = 1.0e4))]
        #[schemars(extend("x-unit" = "m"))]
        major: f64,
        /// The shorter semi-axis, metres; zero for a plane pendulum.
        #[schemars(range(min = 0.0, max = 1.0e4))]
        #[schemars(extend("x-unit" = "m"))]
        minor: f64,
        /// The compass direction of the major axis at t = 0, degrees anticlockwise from east.
        #[schemars(range(min = -3.6e5, max = 3.6e5))]
        #[schemars(extend("x-unit" = "°"))]
        azimuth: f64,
    },
    /// Forced motion on a sphere (the upgrade report's, as George confirmed; see the module's note): the
    /// body is `radius` from `centre`, at an angle `tilt · cos(2π·tilt_frequency·t)` from straight
    /// down, in a vertical plane that turns about the vertical at `spin_frequency`.
    Sphere {
        /// The centre of the sphere, metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// Metres.
        #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        radius: f64,
        /// The largest angle from straight down, degrees.
        #[schemars(range(min = 0.0, max = 180.0))]
        #[schemars(extend("x-unit" = "°"))]
        tilt: f64,
        /// Hertz.
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        tilt_frequency: f64,
        /// Turns of the plane per second, hertz.
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        spin_frequency: f64,
    },
    /// Several modes sharing one shape: `centre + amplitude · α(t)` with the scalar
    /// `α(t) = Σ scale · cos(2π·frequency·t + phase)` over `modes`. George's scaffold moves each
    /// member this way (`scaffold`, `scaffold_multimode`): every member by its own amplitude,
    /// all by the same α. At most 64 modes.
    Modes {
        /// The position at rest, metres.
        #[schemars(extend("x-unit" = "m"))]
        centre: [f64; 3],
        /// The displacement for α = 1, metres: its direction is the line of motion.
        #[schemars(extend("x-unit" = "m"))]
        amplitude: [f64; 3],
        /// The modes whose sum is α; from 1 to 64 of them.
        #[schemars(length(min = 1, max = 64))]
        modes: Vec<ModeSpec>,
    },
    /// A body thrown at an instant and moved by a law on the fly (TASK-S6-13, `crate::live`):
    /// gravity, drag, springs, forces and torques as data, integrated at a fixed step and read
    /// through its recorded track. It takes its whole pose, so the body has no `orientation`.
    Live(crate::live::Live),
    /// A walk along a path through `points`: a polyline with rounded corners, a Catmull–Rom curve
    /// or Bézier pieces, at `speed` (after a ramp up and before a ramp down, if `ramp` is set).
    /// The body waits at the first point until `start` and stays at the last.
    Path {
        /// The points the path goes through (a Bézier path's controls too), metres, at least two,
        /// neighbours apart.
        #[schemars(length(min = 2, max = 4096))]
        points: Vec<Point>,
        /// Which curve goes through them.
        curve: CurveKind,
        /// For a polyline: the radius of the arc that rounds each corner, metres; 0 for sharp
        /// corners.
        #[schemars(range(min = 0.0, max = 1.0e6))]
        #[schemars(extend("x-unit" = "m"))]
        corners: f64,
        /// The cruising speed along the path, metres per second.
        #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m/s"))]
        speed: f64,
        /// How long it takes to speed up from rest to `speed` and, at the end, to slow to rest,
        /// seconds; 0 sets off and stops at once.
        #[schemars(range(min = 0.0, max = 1.0e12))]
        #[schemars(extend("x-unit" = "s"))]
        ramp: f64,
        /// When it sets off, seconds.
        #[schemars(extend("x-unit" = "s"))]
        start: f64,
    },
    /// A walk through `stops` in order, at `speed`, standing at each for its `dwell`. A stop with
    /// no dwell has its corner rounded by `corners`; one with a dwell is reached exactly.
    Waypoints {
        /// The stops, at least two.
        #[schemars(length(min = 2, max = 4096))]
        stops: Vec<Stop>,
        /// The walking speed, metres per second.
        #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m/s"))]
        speed: f64,
        /// The radius of the arc that rounds a corner it walks through, metres; 0 for sharp.
        #[schemars(range(min = 0.0, max = 1.0e6))]
        #[schemars(extend("x-unit" = "m"))]
        corners: f64,
        /// When it sets off (or begins the first stop's dwell), seconds.
        #[schemars(extend("x-unit" = "s"))]
        start: f64,
    },
    /// Keyframes: where the body is at given times, and how it goes between them. It is at the
    /// first key's place before the first time and the last key's after the last.
    Keys {
        /// The keys, at least one, each later than the one before.
        #[schemars(length(min = 1, max = 4096))]
        keys: Vec<Key>,
        /// How it goes from key to key.
        between: Between,
    },
    /// The positions of its motions added: an offset is a `Sum` with a `Static`. At least one.
    Sum(#[schemars(length(min = 1, max = 256))] Vec<Motion>),
    /// Motions one after another, each until its time; they must meet where they join (to a
    /// nanometre), or the sequence is refused. After the last it stays where it ended.
    Sequence(#[schemars(length(min = 1, max = 4096))] Vec<Piece>),
    /// The motion's first `period` seconds, over and over (from `t = 0`, and backwards). It must
    /// close: where it is at `period` is where it was at 0.
    Repeat {
        /// Seconds.
        #[schemars(range(max = 1.0e12), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "s"))]
        period: f64,
        /// What is repeated.
        motion: Box<Motion>,
    },
    /// A motion whose clock is mapped: played faster or slower, started later, or eased.
    Warp {
        /// How the clock is mapped.
        map: TimeMap,
        /// What is played.
        motion: Box<Motion>,
    },
    /// A motion played backwards about a time: at `about + d` it is where it was at `about − d`.
    Reverse {
        /// The time it turns round at, seconds.
        #[schemars(extend("x-unit" = "s"))]
        about: f64,
        /// What is played backwards.
        motion: Box<Motion>,
    },
    /// A motion reflected in a plane.
    Mirror {
        /// A point on the plane, metres.
        #[schemars(extend("x-unit" = "m"))]
        point: [f64; 3],
        /// The plane's normal (any length but 0).
        #[schemars(extend("x-unit" = "1"))]
        normal: [f64; 3],
        /// What is reflected.
        motion: Box<Motion>,
    },
    /// A motion scaled about a point: every displacement from `about` is `factor` times as long.
    Scale {
        /// The point that stays where it is, metres.
        #[schemars(extend("x-unit" = "m"))]
        about: [f64; 3],
        /// The factor; negative turns it through the point.
        #[schemars(range(min = -1.0e6, max = 1.0e6))]
        #[schemars(extend("x-unit" = "1"))]
        factor: f64,
        /// What is scaled.
        motion: Box<Motion>,
    },
    /// A motion in another body's frame: the body named by `frame` is the origin and the axes of
    /// this one's positions, so a person walking in a moving train is a walk `In` the train. The
    /// frame body's pose (its position and its turn) at each instant is composed with this
    /// motion's. Frames may nest (a person in a train in a ship), never in a circle.
    In {
        /// The label of the body whose frame it is.
        frame: String,
        /// The motion in that frame, metres from the frame body's centre in its axes.
        motion: Box<Motion>,
    },
}

/// One mode of [`Motion::Modes`]: `scale · cos(2π·frequency·t + phase)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModeSpec {
    /// Hertz.
    #[schemars(range(min = 0.0, max = 1.0e3))]
    #[schemars(extend("x-unit" = "Hz"))]
    pub frequency: f64,
    /// How much of the shared amplitude this mode moves, a pure number.
    #[schemars(range(min = -1.0e3, max = 1.0e3))]
    #[schemars(extend("x-unit" = "1"))]
    pub scale: f64,
    /// Degrees.
    #[schemars(range(min = -3.6e5, max = 3.6e5))]
    #[schemars(extend("x-unit" = "°"))]
    pub phase: f64,
}

/// The most modes a [`Motion::Modes`] may have.
pub const MAX_MODES: usize = 64;

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scaled(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// A `Sum`, `Mirror`, `Scale`, `Warp`, `Repeat` or `Reverse` acts on positions in the world's frame
/// or maps the clock: a part that is in another body's frame would be added, reflected or scaled
/// with the frame's position in it, or see the frame at the mapped clock, and its turn would not
/// follow. Refused in words, with what to write instead (the combinator inside the `In`: the frame
/// is the frame body's pose at each instant of the scene's clock).
fn refuse_frames_below(at: &str, combinator: &str, field: &str, below: &Motion) -> Result<(), String> {
    match below.frame_labels().first() {
        None => Ok(()),
        Some(frame) => Err(format!(
            "{at}.{field}: a motion in the frame of `{frame}` cannot be inside a `{combinator}`, which would act on \
the frame's position or clock too; put the `{combinator}` inside the `In` instead"
        )),
    }
}

/// A `Live` motion takes a body's whole pose and recorded track (`Poses::tracks`, `live_ledger`),
/// so it sits at the root of `BodySpec.motion`, never inside a motion-tree combinator.
fn refuse_live_below(at: &str, combinator: &str, field: &str, below: &Motion) -> Result<(), String> {
    if below.contains_live() {
        Err(format!(
            "{at}.{field}: a `Live` motion takes a body's whole pose and track, so it cannot be inside `{combinator}`; \
             set `Live` on the body itself"
        ))
    } else {
        Ok(())
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `p` reflected in the plane through `point` with the (not necessarily unit) `normal`.
fn mirrored(p: [f64; 3], point: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    let len = dot(normal, normal).sqrt();
    if !len.is_finite() || len <= 0.0 {
        return p;
    }
    let n = scaled(normal, 1.0 / len);
    sub(p, scaled(n, 2.0 * dot(n, sub(p, point))))
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

impl Motion {
    /// The names of the kinds of motion, as the spec writes them.
    pub const KINDS: [&'static str; 19] = crate::motion_tree::KINDS;

    /// A motion of the named kind that passes through or about `at` (`[x, y, z]`, metres, the
    /// world's frame) and is valid as it
    /// stands: what a body is given when its kind of motion is changed, to be edited from there.
    /// `None` for a name that is not a kind.
    #[must_use]
    pub fn starter(kind: &str, at: [f64; 3]) -> Option<Self> {
        let [x, y, z] = at;
        Some(match kind {
            "Static" => Self::Static { position: at },
            "Pass" => Self::Pass { from: at, to: [x + 4.0, y, z], start: 0.0, speed: 1.0 },
            "Linear" => Self::Linear { centre: at, amplitude: [0.0, 0.0, 0.5], frequency: 0.05, phase: 0.0 },
            "Circular" => Self::Circular {
                centre: at,
                u: [0.5, 0.0, 0.0],
                v: [0.0, 0.0, 0.5],
                frequency: 0.05,
                phase: 0.0,
            },
            "Pendulum" => {
                Self::Pendulum { pivot: [x, y, z + 2.0], length: 2.0, major: 0.5, minor: 0.0, azimuth: 0.0 }
            }
            "Sphere" => Self::Sphere {
                centre: [x, y, z + 1.0],
                radius: 1.0,
                tilt: 20.0,
                tilt_frequency: 0.05,
                spin_frequency: 0.01,
            },
            "Modes" => Self::Modes {
                centre: at,
                amplitude: [1e-3, 0.0, 0.0],
                modes: vec![ModeSpec { frequency: 2.3, scale: 1.0, phase: 0.0 }],
            },
            "Live" => Self::Live(crate::live::Live::thrown(
                Time::ZERO,
                crate::live::LiveState { velocity: [1.0, 0.0, 3.0], ..crate::live::LiveState::at_rest(at) },
            )),
            "Path" => Self::Path {
                points: vec![Point(at), Point([x + 4.0, y, z]), Point([x + 4.0, y + 4.0, z])],
                curve: CurveKind::Polyline,
                corners: 1.0,
                speed: 1.0,
                ramp: 0.0,
                start: 0.0,
            },
            "Waypoints" => Self::Waypoints {
                stops: vec![
                    Stop { at, dwell: 2.0 },
                    Stop { at: [x + 4.0, y, z], dwell: 0.0 },
                    Stop { at: [x + 4.0, y + 4.0, z], dwell: 2.0 },
                ],
                speed: 1.0,
                corners: 1.0,
                start: 0.0,
            },
            "Keys" => Self::Keys {
                keys: vec![Key { t: 0.0, at }, Key { t: 10.0, at: [x + 4.0, y, z] }],
                between: Between::Linear,
            },
            "Sum" => Self::Sum(vec![
                Self::Static { position: at },
                Self::Linear { centre: [0.0; 3], amplitude: [0.0, 0.0, 0.5], frequency: 0.05, phase: 0.0 },
            ]),
            "Sequence" => Self::Sequence(vec![
                Piece {
                    until: 10.0,
                    motion: Self::Pass { from: at, to: [x + 4.0, y, z], start: 0.0, speed: 1.0 },
                },
                Piece {
                    until: 20.0,
                    motion: Self::Pass {
                        from: [x + 4.0, y, z],
                        to: [x + 4.0, y + 4.0, z],
                        start: 10.0,
                        speed: 1.0,
                    },
                },
            ]),
            "Repeat" => Self::Repeat {
                period: 20.0,
                motion: Box::new(Self::Linear {
                    centre: at,
                    amplitude: [0.0, 0.0, 0.5],
                    frequency: 0.05,
                    phase: 0.0,
                }),
            },
            "Warp" => Self::Warp {
                map: TimeMap::Rate { rate: 0.5, offset: 0.0 },
                motion: Box::new(Self::Linear {
                    centre: at,
                    amplitude: [0.0, 0.0, 0.5],
                    frequency: 0.1,
                    phase: 0.0,
                }),
            },
            "Reverse" => Self::Reverse {
                about: 0.0,
                motion: Box::new(Self::Pass { from: at, to: [x + 4.0, y, z], start: 0.0, speed: 1.0 }),
            },
            "Mirror" => Self::Mirror {
                point: at,
                normal: [1.0, 0.0, 0.0],
                motion: Box::new(Self::Linear {
                    centre: [x + 1.0, y, z],
                    amplitude: [0.0, 0.0, 0.5],
                    frequency: 0.05,
                    phase: 0.0,
                }),
            },
            "Scale" => Self::Scale {
                about: at,
                factor: 2.0,
                motion: Box::new(Self::Linear {
                    centre: at,
                    amplitude: [0.0, 0.0, 0.5],
                    frequency: 0.05,
                    phase: 0.0,
                }),
            },
            "In" => Self::In {
                frame: "frame".to_owned(),
                motion: Box::new(Self::Linear {
                    centre: [0.0; 3],
                    amplitude: [0.0, 0.0, 0.5],
                    frequency: 0.05,
                    phase: 0.0,
                }),
            },
            _ => return None,
        })
    }

    /// Whether this is one of the non-tree kinds (`Static`..`Modes`, `Live`), not a path or a
    /// combinator: it compiles no tree tables of its own.
    #[must_use]
    pub const fn is_plain(&self) -> bool {
        matches!(
            self,
            Self::Static { .. }
                | Self::Pass { .. }
                | Self::Linear { .. }
                | Self::Circular { .. }
                | Self::Pendulum { .. }
                | Self::Sphere { .. }
                | Self::Modes { .. }
                | Self::Live(_)
        )
    }

    /// The live law, if this is a [`Self::Live`] motion.
    #[must_use]
    pub const fn as_live(&self) -> Option<&crate::live::Live> {
        match self {
            Self::Live(live) => Some(live),
            _ => None,
        }
    }

    /// For a `Path` or a `Waypoints`: the length of its route and the bound on the error of that
    /// length, metres. Exact for a polyline (the bound is 0); for Catmull–Rom and Bézier curves
    /// the bound is the quadrature's own estimate (`crate::curve`'s notes). `None` for every
    /// other motion, and for a path that cannot be built.
    #[must_use]
    pub fn path_length(&self) -> Option<(f64, f64)> {
        match self.compiled()? {
            Node::Walk { route, .. } => Some((route.length(), route.length_error())),
            _ => None,
        }
    }

    /// Whether a closed form stays where it is at every time (`false` for every tree kind: ask
    /// the tree's [`Cycle`]).
    #[must_use]
    pub fn is_still(&self) -> bool {
        match *self {
            Self::Static { .. } => true,
            Self::Linear { frequency, .. } | Self::Circular { frequency, .. } => frequency == 0.0,
            Self::Sphere { tilt_frequency, spin_frequency, .. } => {
                tilt_frequency == 0.0 && spin_frequency == 0.0
            }
            Self::Modes { ref modes, .. } => modes.iter().all(|m| m.frequency == 0.0),
            _ => false,
        }
    }

    /// This motion compiled for evaluation with no scene around it: every `In` frame is at rest
    /// at the origin. `None` when it cannot be built (a path whose corners do not fit: the spec's
    /// validation says so in words).
    fn compiled(&self) -> Option<Node> {
        Node::compile(self, &|_| Some(0)).ok()
    }
    /// Where the body is at `t` on the scene's clock: `[x, y, z]` (east, north, up), metres, in
    /// the world's frame. `gravity` is the site's, metres per second squared; only the pendulum
    /// uses it.
    ///
    /// Every periodic law takes its phase from the instant exactly ([`cav_core::time::turns`]:
    /// the fraction of `frequency · t` in turns, with the whole turns removed in integer
    /// arithmetic) and goes through the portable trig ([`cav_core::trig`]), so the position at
    /// `t + N` whole periods is the position at `t` to the last bit for a dyadic period, at any
    /// `t` (`docs/slices/S29.md` §2, row C4). A phase in degrees is turned into turns once.
    #[must_use]
    pub fn position(&self, t: impl Into<Time>, gravity: f64) -> [f64; 3] {
        let t = t.into();
        if !self.is_plain() {
            // A tree: compiled here, at every call (see `crate::motion_tree`). Ask `Poses` in a loop.
            return self.compiled().map_or_else(
                || self.anchor().0,
                |node| node.eval(t, gravity, &NoFrames).position.to_array(),
            );
        }
        if let Self::Modes { centre, amplitude, modes } = self {
            return add(*centre, scaled(*amplitude, Self::alpha(modes, t)));
        }
        if let Self::Live(live) = self {
            // A motion alone has no mass: a stepped law is read here for one kilogram. A body's
            // own pose (`BodySpec::pose`, `Poses`) uses its mass.
            return live.solo(t, gravity, 1.0).position.to_array();
        }
        match *self {
            Self::Modes { .. } | Self::Live(_) => unreachable!("taken above"),
            Self::Static { position } => position,
            Self::Pass { from, to, start, speed } => {
                let length = distance(from, to);
                let along = (t.since(Time::from_seconds(start)) * speed).clamp(0.0, length);
                // Written so that the ends are exact: `from` before the start, `to` at the stop.
                if along <= 0.0 {
                    from
                } else if along >= length {
                    to
                } else {
                    add(from, scaled([to[0] - from[0], to[1] - from[1], to[2] - from[2]], along / length))
                }
            }
            Self::Linear { centre, amplitude, frequency, phase } => {
                add(centre, scaled(amplitude, cos_turns(turns(frequency, t) + phase / 360.0)))
            }
            Self::Circular { centre, u, v, frequency, phase } => {
                let (sin, cos) = sin_cos_turns(turns(frequency, t) + phase / 360.0);
                add(centre, add(scaled(u, cos), scaled(v, sin)))
            }
            Self::Pendulum { pivot, length, major, minor, azimuth } => {
                // Both rates are made into frequencies once (hertz), then reduced from the instant.
                let swing = (gravity / length).sqrt();
                let precession = 0.375 * swing * major * minor / (length * length);
                let swing_turns = turns(swing / TAU, t);
                let (x0, y0) = (major * cos_turns(swing_turns), minor * sin_turns(swing_turns));
                let (sin, cos) = sin_cos_turns(turns(precession / TAU, t) + azimuth / 360.0);
                let (x, y) = (x0 * cos - y0 * sin, x0 * sin + y0 * cos);
                add(pivot, [x, y, -(length * length - x * x - y * y).max(0.0).sqrt()])
            }
            Self::Sphere { centre, radius, tilt, tilt_frequency, spin_frequency } => {
                // The angle from straight down, in turns.
                let from_down = tilt / 360.0 * cos_turns(turns(tilt_frequency, t));
                let (sin, cos) = sin_cos_turns(turns(spin_frequency, t));
                let (sin_down, cos_down) = sin_cos_turns(from_down);
                let across = radius * sin_down;
                add(centre, [across * cos, across * sin, -radius * cos_down])
            }
            _ => unreachable!("a plain motion is taken here: the rest are above"),
        }
    }

    /// A function of time that gives [`Self::position`], compiled once: the way to place a tree
    /// many times (a drawn path, a test over 10⁴ times). Frames are at rest at the origin.
    pub fn placed(&self, gravity: f64) -> impl Fn(f64) -> [f64; 3] + Send + Sync + '_ {
        let node = if self.is_plain() { None } else { Some(self.compiled()) };
        move |t| match &node {
            None => self.position(t, gravity),
            Some(Some(node)) => node.eval(Time::from_seconds(t), gravity, &NoFrames).position.to_array(),
            Some(None) => self.anchor().0,
        }
    }

    /// How fast the body moves at `t`: `[vx, vy, vz]`, metres per second, the world's frame, the
    /// exact derivative of [`Self::position`] by the closed forms (a pass is at rest before its
    /// start and after its stop, and at its speed between: the right-hand derivative at a kink).
    /// What an impulse on a pre-baked body adds to ([`crate::live::impulse`], TASK-S6-13).
    /// `gravity` is the site's, m/s²; a live body's velocity is its own law's, for one kilogram
    /// (a body's own: [`crate::BodySpec::velocity`]).
    #[must_use]
    pub fn velocity(&self, t: impl Into<Time>, gravity: f64) -> [f64; 3] {
        let t = t.into();
        if !self.is_plain() {
            return self.compiled().map_or([0.0; 3], |node| node.velocity(t, gravity, &NoFrames));
        }
        let omega = |f: f64| TAU * f;
        match *self {
            Self::Static { .. } => [0.0; 3],
            Self::Pass { from, to, start, speed } => {
                let length = distance(from, to);
                let along = t.since(Time::from_seconds(start)) * speed;
                if along < 0.0 || along >= length {
                    [0.0; 3]
                } else {
                    scaled([to[0] - from[0], to[1] - from[1], to[2] - from[2]], speed / length)
                }
            }
            Self::Linear { amplitude, frequency, phase, .. } => {
                let sin = sin_turns(turns(frequency, t) + phase / 360.0);
                scaled(amplitude, -omega(frequency) * sin)
            }
            Self::Circular { u, v, frequency, phase, .. } => {
                let (sin, cos) = sin_cos_turns(turns(frequency, t) + phase / 360.0);
                add(scaled(u, -omega(frequency) * sin), scaled(v, omega(frequency) * cos))
            }
            Self::Pendulum { length, major, minor, azimuth, .. } => {
                let swing = (gravity / length).sqrt();
                let precession = 0.375 * swing * major * minor / (length * length);
                let swing_turns = turns(swing / TAU, t);
                let (s_sin, s_cos) = sin_cos_turns(swing_turns);
                let (x0, y0) = (major * s_cos, minor * s_sin);
                let (dx0, dy0) = (-major * swing * s_sin, minor * swing * s_cos);
                let (sin, cos) = sin_cos_turns(turns(precession / TAU, t) + azimuth / 360.0);
                let (x, y) = (x0 * cos - y0 * sin, x0 * sin + y0 * cos);
                let (dx, dy) =
                    (dx0 * cos - dy0 * sin - precession * y, dx0 * sin + dy0 * cos + precession * x);
                let radicand = length * length - x * x - y * y;
                let dz = if radicand > 0.0 { (x * dx + y * dy) / radicand.sqrt() } else { 0.0 };
                [dx, dy, dz]
            }
            Self::Sphere { radius, tilt, tilt_frequency, spin_frequency, .. } => {
                // θ = 2π · tilt/360 · cos(2π f_t t), φ = 2π f_s t.
                let lean = tilt / 360.0;
                let (t_sin, t_cos) = sin_cos_turns(turns(tilt_frequency, t));
                let dtheta = -TAU * lean * omega(tilt_frequency) * t_sin;
                let dphi = omega(spin_frequency);
                let (sin, cos) = sin_cos_turns(turns(spin_frequency, t));
                let (sin_t, cos_t) = sin_cos_turns(lean * t_cos);
                [
                    radius * (cos_t * dtheta * cos - sin_t * dphi * sin),
                    radius * (cos_t * dtheta * sin + sin_t * dphi * cos),
                    radius * sin_t * dtheta,
                ]
            }
            Self::Modes { amplitude, ref modes, .. } => {
                let rate: f64 = modes
                    .iter()
                    .map(|m| {
                        -m.scale * omega(m.frequency) * sin_turns(turns(m.frequency, t) + m.phase / 360.0)
                    })
                    .sum();
                scaled(amplitude, rate)
            }
            // A motion alone has no mass: for one kilogram, as `position`.
            Self::Live(ref live) => live.solo(t, gravity, 1.0).velocity.to_array(),
            _ => unreachable!("a plain motion is taken here"),
        }
    }

    /// The times at which the motion is not smooth, on the scene's clock, in rising order: a pass
    /// starts and stops. Empty for a motion that is smooth throughout.
    #[must_use]
    pub fn breaks(&self) -> Vec<Time> {
        if !self.is_plain() {
            let reach = Time::from_seconds(crate::spec::limits::DURATION);
            return self.breaks_within(-reach, reach);
        }
        match *self {
            Self::Pass { from, to, start, speed } => {
                vec![Time::from_seconds(start), Time::from_seconds(start + distance(from, to) / speed)]
            }
            Self::Live(ref live) => live.breaks(),
            // Each kind is named, so that a new one is a compile error here until someone has
            // said whether its path has kinks: these are smooth throughout.
            Self::Static { .. }
            | Self::Linear { .. }
            | Self::Circular { .. }
            | Self::Pendulum { .. }
            | Self::Sphere { .. }
            | Self::Modes { .. } => Vec::new(),
            _ => unreachable!("a plain motion is taken here"),
        }
    }

    /// The times in `[from, to]` (seconds on the scene's clock) at which the motion is not
    /// smooth, in rising order, each once: [`Self::breaks`] for a motion of any tree, in a
    /// stretch of time (a repeat has a kink in every copy, so the stretch says how many). `In`
    /// frames are at rest: [`crate::Poses::breaks`] has the frames' own kinks.
    #[must_use]
    pub fn breaks_within(&self, from: impl Into<Time>, to: impl Into<Time>) -> Vec<Time> {
        let (from, to) = (from.into(), to.into());
        if self.is_plain() {
            return self.breaks().into_iter().filter(|t| *t >= from && *t <= to).collect();
        }
        self.compiled().map_or_else(Vec::new, |node| node.breaks(from, to, &NoFrames))
    }

    /// `α(t) = Σ scale · cos(2π·frequency·t + phase)` over `modes`: the shared coordinate of
    /// [`Motion::Modes`], summed in the order given, each phase reduced exactly from `t`.
    /// Dimensionless.
    #[must_use]
    pub fn alpha(modes: &[ModeSpec], t: impl Into<Time>) -> f64 {
        let t = t.into();
        modes.iter().map(|m| m.scale * cos_turns(turns(m.frequency, t) + m.phase / 360.0)).sum()
    }

    /// `(point, field)`: the point a drag moves (`[x, y, z]`, metres, the world's frame), and the
    /// path of that field within the motion (after `bodies[n].motion.`): the position of a static
    /// body, the start of a pass, the centre of an oscillator, the pivot of a pendulum, the first
    /// point of a path, the first key. Moving it moves the whole path without changing its shape,
    /// except for a pass, whose far end stays where it is. A combinator's is its first motion's
    /// (through a `Mirror` or a `Scale` the point is where it appears, and [`Self::anchor_for`]
    /// says what to set to put it somewhere; through an `In` it is in the frame's coordinates).
    #[must_use]
    pub fn anchor(&self) -> ([f64; 3], String) {
        let named = |p: [f64; 3], path: &str| (p, path.to_owned());
        let through = |inner: &Self, prefix: &str| {
            let (p, path) = inner.anchor();
            (p, format!("{prefix}.{path}"))
        };
        match self {
            Self::Static { position } => named(*position, "Static.position"),
            Self::Pass { from, .. } => named(*from, "Pass.from"),
            Self::Linear { centre, .. } => named(*centre, "Linear.centre"),
            Self::Circular { centre, .. } => named(*centre, "Circular.centre"),
            Self::Pendulum { pivot, .. } => named(*pivot, "Pendulum.pivot"),
            Self::Sphere { centre, .. } => named(*centre, "Sphere.centre"),
            Self::Modes { centre, .. } => named(*centre, "Modes.centre"),
            Self::Live(live) => named(live.state.position, "Live.state.position"),
            Self::Path { points, .. } => named(points[0].0, "Path.points[0]"),
            Self::Waypoints { stops, .. } => named(stops[0].at, "Waypoints.stops[0].at"),
            Self::Keys { keys, .. } => named(keys[0].at, "Keys.keys[0].at"),
            Self::Sum(parts) => through(&parts[0], "Sum[0]"),
            Self::Sequence(pieces) => through(&pieces[0].motion, "Sequence[0].motion"),
            Self::Repeat { motion, .. } => through(motion, "Repeat.motion"),
            Self::Warp { motion, .. } => through(motion, "Warp.motion"),
            Self::Reverse { motion, .. } => through(motion, "Reverse.motion"),
            Self::In { motion, .. } => through(motion, "In.motion"),
            Self::Mirror { point, normal, motion } => {
                let (p, path) = motion.anchor();
                (mirrored(p, *point, *normal), format!("Mirror.motion.{path}"))
            }
            Self::Scale { about, factor, motion } => {
                let (p, path) = motion.anchor();
                (add(*about, scaled(sub(p, *about), *factor)), format!("Scale.motion.{path}"))
            }
        }
    }

    /// What to set the field [`Self::anchor`] names to, so that the point it moves appears at
    /// `world` (`[x, y, z]`, metres): `world` itself for a motion that is not mirrored or scaled,
    /// and the point that is mirrored or scaled to it for one that is.
    #[must_use]
    pub fn anchor_for(&self, world: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Sum(parts) => parts[0].anchor_for(world),
            Self::Sequence(pieces) => pieces[0].motion.anchor_for(world),
            Self::Repeat { motion, .. }
            | Self::Warp { motion, .. }
            | Self::Reverse { motion, .. }
            | Self::In { motion, .. } => motion.anchor_for(world),
            // A reflection is its own inverse.
            Self::Mirror { point, normal, motion } => motion.anchor_for(mirrored(world, *point, *normal)),
            Self::Scale { about, factor, motion } => {
                motion.anchor_for(add(*about, scaled(sub(world, *about), 1.0 / factor)))
            }
            _ => world,
        }
    }

    /// The same motion moved by `by` (metres, the world's frame): every point it is defined by
    /// (a position, a pass's both ends, a centre, a pivot, a path's points) shifted alike;
    /// displacements, frequencies and phases unchanged. What `add` and `duplicate` place a body
    /// with. A `Sum` moves its first motion; a `Mirror` and a `Scale` move theirs by what puts the
    /// result `by` away; an `In` moves its local path by `by` (right while its frame is not
    /// turned).
    #[must_use]
    pub fn shifted(&self, by: [f64; 3]) -> Self {
        let mut moved = self.clone();
        match &mut moved {
            Self::Static { position: p }
            | Self::Linear { centre: p, .. }
            | Self::Circular { centre: p, .. }
            | Self::Pendulum { pivot: p, .. }
            | Self::Sphere { centre: p, .. }
            | Self::Modes { centre: p, .. } => *p = add(*p, by),
            Self::Pass { from, to, .. } => {
                *from = add(*from, by);
                *to = add(*to, by);
            }
            Self::Live(live) => {
                live.state.position = add(live.state.position, by);
                for spring in &mut live.law.springs {
                    if let crate::live::SpringEnd::Point { position } = &mut spring.to {
                        *position = add(*position, by);
                    }
                }
            }
            Self::Path { points, .. } => points.iter_mut().for_each(|p| p.0 = add(p.0, by)),
            Self::Waypoints { stops, .. } => stops.iter_mut().for_each(|s| s.at = add(s.at, by)),
            Self::Keys { keys, .. } => keys.iter_mut().for_each(|k| k.at = add(k.at, by)),
            Self::Sum(parts) => parts[0] = parts[0].shifted(by),
            Self::Sequence(pieces) => pieces.iter_mut().for_each(|p| p.motion = p.motion.shifted(by)),
            Self::Repeat { motion, .. }
            | Self::Warp { motion, .. }
            | Self::Reverse { motion, .. }
            | Self::In { motion, .. } => **motion = motion.shifted(by),
            Self::Mirror { normal, motion, .. } => {
                // The reflection of a displacement: the displacement less twice its part along the normal.
                let len = dot(*normal, *normal).sqrt();
                let reflected = if len > 0.0 {
                    let n = scaled(*normal, 1.0 / len);
                    sub(by, scaled(n, 2.0 * dot(n, by)))
                } else {
                    by
                };
                **motion = motion.shifted(reflected);
            }
            Self::Scale { factor, motion, .. } => **motion = motion.shifted(scaled(by, 1.0 / *factor)),
        }
        moved
    }

    /// The fundamental frequency of the motion, hertz, if it repeats: what a comb of harmonics is
    /// drawn from. `None` for a body at rest or on a pass, or an oscillator that does not move.
    #[must_use]
    pub fn frequency(&self, gravity: f64) -> Option<f64> {
        if !self.is_plain() {
            return self.period(gravity).map(|period| (1.0 / period).min(f64::MAX));
        }
        let frequency = match *self {
            Self::Static { .. } | Self::Pass { .. } | Self::Live(_) => return None,
            Self::Linear { frequency, .. } | Self::Circular { frequency, .. } => frequency,
            Self::Pendulum { length, .. } => (gravity / length).sqrt() / TAU,
            Self::Sphere { tilt_frequency, .. } => tilt_frequency,
            // One mode has a comb; several modes have several, which one number cannot say.
            Self::Modes { ref modes, .. } => match modes.as_slice() {
                [one] => one.frequency,
                _ => return None,
            },
            _ => unreachable!("a plain motion is taken here"),
        };
        (frequency > 0.0).then_some(frequency)
    }

    /// The time after which the motion repeats exactly, seconds: `position(t + period) =
    /// position(t)` for every `t`, and for no shorter time. `None` for a motion that never
    /// repeats (at rest, a pass), or whose repeat is not one number: a pendulum whose ellipse
    /// precesses, a forced sphere that both tilts and spins, several modes of different
    /// frequencies. `gravity` is the site's, metres per second squared (the pendulum's).
    ///
    /// What a drawing of the path needs: a motion with a period is drawn over one of them, the
    /// whole of its closed curve, however many times the timeline goes round it. A new kind of
    /// motion states its period here, its kinks in [`Self::breaks`] and its quickest part in
    /// [`Self::fastest`]; with those three its path is drawn right at any frequency.
    #[must_use]
    pub fn period(&self, gravity: f64) -> Option<f64> {
        if !self.is_plain() {
            return match self.compiled()?.cycle(gravity, &NoFrames) {
                Cycle::Every(period) => Some(period),
                Cycle::Still | Cycle::Never => None,
            };
        }
        let frequency = match *self {
            Self::Static { .. } | Self::Pass { .. } | Self::Live(_) => return None,
            Self::Linear { frequency, .. } | Self::Circular { frequency, .. } => frequency,
            // A plane pendulum (or one that does not swing) does not precess; an ellipse does.
            Self::Pendulum { length, major, minor, .. } if major * minor == 0.0 => {
                (gravity / length).sqrt() / TAU
            }
            Self::Pendulum { .. } => return None,
            // Tilting in a plane that stands still, or turning at a fixed tilt: one frequency.
            Self::Sphere { tilt, tilt_frequency, spin_frequency, .. } => {
                if spin_frequency == 0.0 {
                    tilt_frequency
                } else if tilt_frequency == 0.0 || tilt == 0.0 {
                    spin_frequency
                } else {
                    return None;
                }
            }
            Self::Modes { ref modes, .. } => match modes.as_slice() {
                [first, rest @ ..] if rest.iter().all(|m| m.frequency == first.frequency) => first.frequency,
                _ => return None,
            },
            _ => unreachable!("a plain motion is taken here"),
        };
        (frequency.is_finite() && frequency > 0.0).then(|| 1.0 / frequency)
    }

    /// The quickest oscillation in the motion, hertz: no part of the path goes round, or to and
    /// fro, more often than this. Zero for a motion with none (at rest, a pass). An upper
    /// estimate, for choosing how finely to look at the path before measuring it (a drawing
    /// starts with four pieces to each of these periods); never read into a signal.
    #[must_use]
    pub fn fastest(&self, gravity: f64) -> f64 {
        if !self.is_plain() {
            return self.compiled().map_or(0.0, |node| node.fastest(gravity, &NoFrames));
        }
        match *self {
            Self::Static { .. } | Self::Pass { .. } | Self::Live(_) => 0.0,
            Self::Linear { frequency, .. } | Self::Circular { frequency, .. } => frequency,
            // The bob's height moves at twice the frequency of its swing; the precession is slow.
            Self::Pendulum { length, major, minor, .. } => {
                let swing = (gravity / length).sqrt();
                (2.0 * swing + 0.375 * swing * major * minor / (length * length)) / TAU
            }
            // The angle from straight down swings through `tilt` radians each way, so its sine
            // and cosine hold harmonics of the tilt up to about that many (and one more).
            Self::Sphere { tilt, tilt_frequency, spin_frequency, .. } => {
                2.0 * (1.0 + tilt.to_radians().ceil()) * tilt_frequency + spin_frequency
            }
            Self::Modes { ref modes, .. } => modes.iter().map(|m| m.frequency).fold(0.0, f64::max),
            _ => unreachable!("a plain motion is taken here"),
        }
    }

    /// A bound on the body's speed over all time, metres per second: `|velocity(t)| ≤` this for
    /// every `t`, from the closed forms (a pass's speed, an oscillator's amplitude times its
    /// angular frequency, the sum of a sum's parts, the quickest piece of a sequence). It is the
    /// Lipschitz constant of the path that the scan of [`crate::events`] steps by, so it is
    /// never below the truth; it may be above it.
    ///
    /// `None` when there is no closed bound: a `Live` body (its track is bounded by
    /// [`crate::Poses::speed_bound`]), a `Keys` with `Step` (a jump has no speed), a pendulum
    /// swung to the pivot's height, and a body in another body's frame (`In`: its bound is the
    /// frame body's, which only the scene knows).
    #[must_use]
    pub fn speed_bound(&self, gravity: f64) -> Option<f64> {
        if !self.is_plain() {
            return self.compiled().and_then(|node| node.speed_bound(gravity));
        }
        self.plain_speed_bound(gravity)
    }

    /// [`Self::speed_bound`] from `from`, valid up to an instant `until ≤ limit`: `(bound, until)`.
    /// A pass is at rest before it starts and after it stops, so a scan of a body that waits for
    /// its pass (or has finished it) jumps over the wait instead of creeping through it at the
    /// pass's speed; a sequence's pieces, a sum's parts and keys' stretches likewise. `None` as
    /// [`Self::speed_bound`].
    #[must_use]
    pub fn speed_until(&self, gravity: f64, from: Time, limit: Time) -> Option<(f64, Time)> {
        if !self.is_plain() {
            return self.compiled().and_then(|node| node.speed_until(gravity, from, limit));
        }
        self.plain_speed_until(gravity, from, limit)
    }

    pub(crate) fn plain_speed_until(&self, gravity: f64, from: Time, limit: Time) -> Option<(f64, Time)> {
        if let Self::Pass { from: a, to: b, start, speed } = *self {
            let begin = Time::from_seconds(start);
            let stop = begin + distance(a, b) / speed;
            return Some(if from < begin {
                (0.0, if begin < limit { begin } else { limit })
            } else if from < stop {
                (speed, if stop < limit { stop } else { limit })
            } else {
                (0.0, limit)
            });
        }
        self.plain_speed_bound(gravity).map(|s| (s, limit))
    }

    pub(crate) fn plain_speed_bound(&self, gravity: f64) -> Option<f64> {
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        match *self {
            Self::Static { .. } => Some(0.0),
            Self::Pass { speed, .. } => Some(speed),
            Self::Linear { amplitude, frequency, .. } => Some(norm(amplitude) * TAU * frequency),
            // |−u sin + v cos| ≤ √(|u|² + |v|²) by Cauchy–Schwarz.
            Self::Circular { u, v, frequency, .. } => Some(norm(u).hypot(norm(v)) * TAU * frequency),
            Self::Pendulum { length, major, minor, .. } => {
                let swing = (gravity / length).sqrt();
                let precession = 0.375 * swing * major * minor / (length * length);
                // The horizontal reach `m` stays under the length, or the bob would be at the pivot's height.
                let m = major.max(minor);
                if m >= length * (1.0 - 1.0e-9) {
                    return None;
                }
                let horizontal = (swing + precession) * m;
                // dz = (x dx + y dy) / √(L² − x² − y²) ≤ m · horizontal / √(L² − m²).
                let vertical = m * horizontal / (length * length - m * m).sqrt();
                Some(horizontal.hypot(vertical))
            }
            Self::Sphere { radius, tilt, tilt_frequency, spin_frequency, .. } => {
                // θ̇ ≤ 2π·(tilt/360)·2π f_t and φ̇ = 2π f_s; |v|² = r² (θ̇² + sin²θ φ̇²).
                let d_theta = TAU * (tilt / 360.0) * TAU * tilt_frequency;
                Some(radius * d_theta.hypot(TAU * spin_frequency))
            }
            Self::Modes { amplitude, ref modes, .. } => {
                Some(norm(amplitude) * modes.iter().map(|m| m.scale.abs() * TAU * m.frequency).sum::<f64>())
            }
            Self::Live(_) => None,
            _ => unreachable!("a plain motion is taken here"),
        }
        .filter(|s| s.is_finite())
    }

    /// One word for what kind of motion it is.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Static { .. } => "static",
            Self::Pass { .. } => "pass",
            Self::Linear { .. } => "linear",
            Self::Circular { .. } => "circular",
            Self::Pendulum { .. } => "pendulum",
            Self::Sphere { .. } => "sphere",
            Self::Modes { .. } => "modes",
            Self::Live(_) => "live",
            Self::Path { .. } => "path",
            Self::Waypoints { .. } => "waypoints",
            Self::Keys { .. } => "keys",
            Self::Sum(_) => "sum",
            Self::Sequence(_) => "sequence",
            Self::Repeat { .. } => "repeat",
            Self::Warp { .. } => "warp",
            Self::Reverse { .. } => "reverse",
            Self::Mirror { .. } => "mirror",
            Self::Scale { .. } => "scale",
            Self::In { .. } => "in",
        }
    }

    /// Checks the numbers: finite, inside the spec's ranges, and describing a path.
    ///
    /// # Errors
    /// The first field that fails, by its path under `at` (such as `bodies[0].motion`), assuming
    /// standard gravity (`9.81` m/s²); see [`Self::validate_with`] for a scene's own gravity.
    pub fn validate(&self, at: &str) -> Result<(), String> {
        self.validate_with(at, 9.81)
    }

    /// As [`Self::validate`], with the site's `gravity` (metres per second squared, for a
    /// [`Self::Pendulum`]'s joints inside a [`Self::Sequence`] or [`Self::Repeat`]).
    ///
    /// # Errors
    /// The first field or joint that fails, by its path under `at`.
    pub fn validate_with(&self, at: &str, gravity: f64) -> Result<(), String> {
        let (depth, nodes) = (self.depth(), self.nodes());
        if depth > MAX_MOTION_DEPTH {
            return Err(format!("{at}: the motion is nested {depth} deep; at most {MAX_MOTION_DEPTH}"));
        }
        if nodes > MAX_MOTION_NODES {
            return Err(format!("{at}: the motion has {nodes} parts; at most {MAX_MOTION_NODES}"));
        }
        self.validate_fields(at)?;
        self.check_joints(at, gravity)
    }

    fn validate_fields(&self, at: &str) -> Result<(), String> {
        const MIN_SEPARATION: f64 = 1.0e-12;
        use crate::spec::limits;
        let point = |name: &str, p: [f64; 3]| {
            p.iter().all(|c| c.is_finite() && c.abs() <= limits::POSITION).then_some(()).ok_or_else(|| {
                format!("{at}.{}.{name}: {p:?} must be within ±{} m", self.variant(), limits::POSITION)
            })
        };
        let number = |name: &str, value: f64, least: f64, most: f64, open: bool| {
            let inside =
                value.is_finite() && value <= most && if open { value > least } else { value >= least };
            inside.then_some(()).ok_or_else(|| {
                let bound = if open { "above" } else { "at least" };
                format!("{at}.{}.{name}: {value} must be {bound} {least} and at most {most}", self.variant())
            })
        };
        let count = |name: &str, n: usize, least: usize| {
            (least..=MAX_PATH_POINTS).contains(&n).then_some(()).ok_or_else(|| {
                format!("{at}.{}.{name}: {n} of them; from {least} to {MAX_PATH_POINTS}", self.variant())
            })
        };
        match *self {
            Self::Static { position } => point("position", position),
            Self::Pass { from, to, start, speed } => {
                point("from", from)?;
                point("to", to)?;
                number("start", start, -limits::DURATION, limits::DURATION, false)?;
                number("speed", speed, 0.0, limits::SPEED, true)?;
                if distance(from, to) < MIN_SEPARATION {
                    return Err(format!("{at}.Pass.to: a pass needs somewhere to go; `to` is `from`"));
                }
                Ok(())
            }
            Self::Linear { centre, amplitude, frequency, phase } => {
                point("centre", centre)?;
                point("amplitude", amplitude)?;
                number("frequency", frequency, 0.0, limits::FREQUENCY, false)?;
                number("phase", phase, -limits::ANGLE, limits::ANGLE, false)
            }
            Self::Circular { centre, u, v, frequency, phase } => {
                point("centre", centre)?;
                point("u", u)?;
                point("v", v)?;
                number("frequency", frequency, 0.0, limits::FREQUENCY, false)?;
                number("phase", phase, -limits::ANGLE, limits::ANGLE, false)
            }
            Self::Pendulum { pivot, length, major, minor, azimuth } => {
                point("pivot", pivot)?;
                number("length", length, 0.0, limits::ROOM_SIZE, true)?;
                number("major", major, 0.0, limits::ROOM_SIZE, false)?;
                number("minor", minor, 0.0, limits::ROOM_SIZE, false)?;
                number("azimuth", azimuth, -limits::ANGLE, limits::ANGLE, false)?;
                if minor > major || major * major + minor * minor >= length * length {
                    return Err(format!(
                        "{at}.Pendulum.major: the ellipse ({major} m by {minor} m, major first) must fit inside \
                         the string's reach, {length} m"
                    ));
                }
                Ok(())
            }
            Self::Sphere { centre, radius, tilt, tilt_frequency, spin_frequency } => {
                point("centre", centre)?;
                number("radius", radius, 0.0, limits::ROOM_SIZE, true)?;
                number("tilt", tilt, 0.0, 180.0, false)?;
                number("tilt_frequency", tilt_frequency, 0.0, limits::FREQUENCY, false)?;
                number("spin_frequency", spin_frequency, 0.0, limits::FREQUENCY, false)
            }
            Self::Modes { centre, amplitude, ref modes } => {
                point("centre", centre)?;
                point("amplitude", amplitude)?;
                if modes.is_empty() || modes.len() > MAX_MODES {
                    return Err(format!("{at}.Modes.modes: {} modes; from 1 to {MAX_MODES}", modes.len()));
                }
                for (k, mode) in modes.iter().enumerate() {
                    number(&format!("modes[{k}].frequency"), mode.frequency, 0.0, limits::FREQUENCY, false)?;
                    number(&format!("modes[{k}].scale"), mode.scale, -1.0e3, 1.0e3, false)?;
                    number(&format!("modes[{k}].phase"), mode.phase, -limits::ANGLE, limits::ANGLE, false)?;
                }
                Ok(())
            }
            Self::Live(ref live) => live.validate(at),
            Self::Path { ref points, curve, corners, speed, ramp, start } => {
                count("points", points.len(), 2)?;
                for (k, p) in points.iter().enumerate() {
                    point(&format!("points[{k}]"), p.0)?;
                    if k > 0 && distance(p.0, points[k - 1].0) < MIN_SEPARATION {
                        return Err(format!(
                            "{at}.Path.points[{k}]: the same point as points[{}]; neighbours must be apart",
                            k - 1
                        ));
                    }
                }
                number("corners", corners, 0.0, limits::POSITION, false)?;
                number("speed", speed, 0.0, limits::SPEED, true)?;
                number("ramp", ramp, 0.0, limits::DURATION, false)?;
                number("start", start, -limits::DURATION, limits::DURATION, false)?;
                let _ = curve;
                Node::compile_at(self, &|_| Some(0), at)?;
                Ok(())
            }
            Self::Waypoints { ref stops, speed, corners, start } => {
                count("stops", stops.len(), 2)?;
                for (k, stop) in stops.iter().enumerate() {
                    point(&format!("stops[{k}].at"), stop.at)?;
                    number(&format!("stops[{k}].dwell"), stop.dwell, 0.0, limits::DURATION, false)?;
                    if k > 0 && distance(stop.at, stops[k - 1].at) < MIN_SEPARATION {
                        return Err(format!(
                            "{at}.Waypoints.stops[{k}].at: the same place as stops[{}]; neighbours must be apart",
                            k - 1
                        ));
                    }
                }
                number("speed", speed, 0.0, limits::SPEED, true)?;
                number("corners", corners, 0.0, limits::POSITION, false)?;
                number("start", start, -limits::DURATION, limits::DURATION, false)?;
                Node::compile_at(self, &|_| Some(0), at)?;
                Ok(())
            }
            Self::Keys { ref keys, between: _ } => {
                count("keys", keys.len(), 1)?;
                for (k, key) in keys.iter().enumerate() {
                    number(&format!("keys[{k}].t"), key.t, -limits::DURATION, limits::DURATION, false)?;
                    point(&format!("keys[{k}].at"), key.at)?;
                    if k > 0 && key.t <= keys[k - 1].t {
                        return Err(format!(
                            "{at}.Keys.keys[{k}].t: {} s is not after keys[{}] at {} s; the keys must rise in time",
                            key.t,
                            k - 1,
                            keys[k - 1].t
                        ));
                    }
                }
                Ok(())
            }
            Self::Sum(ref parts) => {
                count("parts", parts.len(), 1).map_err(|e| e.replace(".Sum.parts", ".Sum"))?;
                for (k, part) in parts.iter().enumerate() {
                    refuse_frames_below(at, "Sum", &format!("Sum[{k}]"), part)?;
                    refuse_live_below(at, "Sum", &format!("Sum[{k}]"), part)?;
                    part.validate_fields(&format!("{at}.Sum[{k}]"))?;
                }
                Ok(())
            }
            Self::Sequence(ref pieces) => {
                count("pieces", pieces.len(), 1).map_err(|e| e.replace(".Sequence.pieces", ".Sequence"))?;
                for (k, piece) in pieces.iter().enumerate() {
                    number(&format!("[{k}].until"), piece.until, -limits::DURATION, limits::DURATION, false)
                        .map_err(|e| e.replace(".Sequence.[", ".Sequence["))?;
                    if k > 0 && piece.until <= pieces[k - 1].until {
                        return Err(format!(
                            "{at}.Sequence[{k}].until: {} s is not after piece {} ending at {} s; the pieces' ends must rise",
                            piece.until,
                            k - 1,
                            pieces[k - 1].until
                        ));
                    }
                    refuse_live_below(at, "Sequence", &format!("Sequence[{k}].motion"), &piece.motion)?;
                    piece.motion.validate_fields(&format!("{at}.Sequence[{k}].motion"))?;
                }
                Ok(())
            }
            Self::Repeat { period, ref motion } => {
                number("period", period, 0.0, limits::DURATION, true)?;
                refuse_frames_below(at, "Repeat", "Repeat.motion", motion)?;
                refuse_live_below(at, "Repeat", "Repeat.motion", motion)?;
                motion.validate_fields(&format!("{at}.Repeat.motion"))
            }
            Self::Warp { map, ref motion } => {
                match map {
                    TimeMap::Rate { rate, offset } => {
                        number("map.Rate.rate", rate, 0.0, 1.0e6, true)?;
                        number("map.Rate.offset", offset, -limits::DURATION, limits::DURATION, false)?;
                    }
                    TimeMap::Eased { from, until, ease: _ } => {
                        number("map.Eased.from", from, -limits::DURATION, limits::DURATION, false)?;
                        number("map.Eased.until", until, -limits::DURATION, limits::DURATION, false)?;
                        if until <= from {
                            return Err(format!(
                                "{at}.Warp.map.Eased.until: {until} s is not after `from` ({from} s): the easing needs a window"
                            ));
                        }
                    }
                }
                refuse_frames_below(at, "Warp", "Warp.motion", motion)?;
                refuse_live_below(at, "Warp", "Warp.motion", motion)?;
                motion.validate_fields(&format!("{at}.Warp.motion"))
            }
            Self::Reverse { about, ref motion } => {
                number("about", about, -limits::DURATION, limits::DURATION, false)?;
                refuse_frames_below(at, "Reverse", "Reverse.motion", motion)?;
                refuse_live_below(at, "Reverse", "Reverse.motion", motion)?;
                motion.validate_fields(&format!("{at}.Reverse.motion"))
            }
            Self::Mirror { point: on, normal, ref motion } => {
                point("point", on)?;
                point("normal", normal)?;
                if dot(normal, normal).sqrt() < MIN_SEPARATION {
                    return Err(format!(
                        "{at}.Mirror.normal: {normal:?} has no direction; the plane needs a normal"
                    ));
                }
                refuse_frames_below(at, "Mirror", "Mirror.motion", motion)?;
                refuse_live_below(at, "Mirror", "Mirror.motion", motion)?;
                motion.validate_fields(&format!("{at}.Mirror.motion"))
            }
            Self::Scale { about, factor, ref motion } => {
                point("about", about)?;
                number("factor", factor, -1.0e6, 1.0e6, false)?;
                if factor == 0.0 {
                    return Err(format!("{at}.Scale.factor: 0 would put the whole motion at one point"));
                }
                refuse_frames_below(at, "Scale", "Scale.motion", motion)?;
                refuse_live_below(at, "Scale", "Scale.motion", motion)?;
                motion.validate_fields(&format!("{at}.Scale.motion"))
            }
            Self::In { ref frame, ref motion } => {
                if frame.is_empty() || frame.len() > 256 {
                    return Err(format!(
                        "{at}.In.frame: the label of the body whose frame it is (1 to 256 characters), not `{frame}`"
                    ));
                }
                refuse_live_below(at, "In", "In.motion", motion)?;
                motion.validate_fields(&format!("{at}.In.motion"))
            }
        }
    }

    /// Checks the joints of a tree with no `In` in it: its sequences' pieces meet and its repeats
    /// close (a tree with an `In` is checked by the scene, with the frames).
    fn check_joints(&self, at: &str, gravity: f64) -> Result<(), String> {
        if !self.frame_labels().is_empty() {
            return Ok(());
        }
        match self.compiled() {
            Some(node) => node.check_joints(at, gravity, &NoFrames),
            None => Ok(()),
        }
    }

    /// The variant's name as it is written in a scene file.
    const fn variant(&self) -> &'static str {
        match self {
            Self::Static { .. } => "Static",
            Self::Pass { .. } => "Pass",
            Self::Linear { .. } => "Linear",
            Self::Circular { .. } => "Circular",
            Self::Pendulum { .. } => "Pendulum",
            Self::Sphere { .. } => "Sphere",
            Self::Modes { .. } => "Modes",
            Self::Live(_) => "Live",
            Self::Path { .. } => "Path",
            Self::Waypoints { .. } => "Waypoints",
            Self::Keys { .. } => "Keys",
            Self::Sum(_) => "Sum",
            Self::Sequence(_) => "Sequence",
            Self::Repeat { .. } => "Repeat",
            Self::Warp { .. } => "Warp",
            Self::Reverse { .. } => "Reverse",
            Self::Mirror { .. } => "Mirror",
            Self::Scale { .. } => "Scale",
            Self::In { .. } => "In",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: f64 = 9.81;

    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        distance(a, b) < 1e-12
    }

    #[test]
    fn a_period_is_when_the_motion_repeats() {
        // What a drawn path relies on (S20): after its period a motion is where it was, to the
        // last few bits, at any time; half a period on it is not. A motion that does not repeat
        // has none. Control: a precessing pendulum is not back after one swing.
        let modes = |second: f64| {
            vec![
                ModeSpec { frequency: 2.5, scale: 1.0, phase: 0.0 },
                ModeSpec { frequency: second, scale: 0.5, phase: 90.0 },
            ]
        };
        let line = [0.3, 0.1, 0.0];
        let repeating = [
            Motion::Linear { centre: [1.0; 3], amplitude: [0.0, 0.0, 0.5], frequency: 7.0, phase: 30.0 },
            Motion::Circular {
                centre: [1.0; 3],
                u: [2.0, 0.0, 0.0],
                v: [0.0, 1.0, 0.0],
                frequency: 50.0,
                phase: 10.0,
            },
            Motion::Pendulum { pivot: [0.0, 0.0, 4.0], length: 2.0, major: 0.6, minor: 0.0, azimuth: 30.0 },
            Motion::Sphere {
                centre: [0.0; 3],
                radius: 1.0,
                tilt: 40.0,
                tilt_frequency: 0.7,
                spin_frequency: 0.0,
            },
            Motion::Sphere {
                centre: [0.0; 3],
                radius: 1.0,
                tilt: 40.0,
                tilt_frequency: 0.0,
                spin_frequency: 0.3,
            },
            Motion::Modes { centre: [0.0; 3], amplitude: line, modes: modes(2.5) },
        ];
        // TASK-S6-10: composed motions, whose periods are worked by hand. A sum repeats when its
        // parts do together (0.5 Hz and 0.25 Hz: every 4 s; 0.3 Hz and 0.2 Hz, 3⅓ s and 5 s: every
        // 10 s); a warp divides the period by its rate; a reverse, a mirror and a scale keep it; a
        // repeat has its child's period when the stated one is a whole number of them (8 s of a
        // 4 s oscillator), and its own when it is not.
        let osc = |frequency: f64| Motion::Linear {
            centre: [1.0; 3],
            amplitude: [0.0, 0.0, 0.5],
            frequency,
            phase: 30.0,
        };
        let ring = |frequency: f64| Motion::Circular {
            centre: [0.0; 3],
            u: [1.0, 0.0, 0.0],
            v: [0.0, 1.0, 0.0],
            frequency,
            phase: 0.0,
        };
        let composed = [
            (Motion::Sum(vec![osc(0.5), ring(0.25)]), 4.0),
            (Motion::Sum(vec![osc(0.3), osc(0.2)]), 10.0),
            (Motion::Sum(vec![Motion::Static { position: [1.0; 3] }, osc(0.25)]), 4.0),
            (Motion::Warp { map: TimeMap::Rate { rate: 2.0, offset: 1.5 }, motion: Box::new(osc(0.5)) }, 1.0),
            (Motion::Reverse { about: 3.0, motion: Box::new(ring(0.125)) }, 8.0),
            (Motion::Mirror { point: [0.0; 3], normal: [1.0, 2.0, 2.0], motion: Box::new(ring(0.5)) }, 2.0),
            (Motion::Scale { about: [0.0; 3], factor: 3.0, motion: Box::new(ring(0.5)) }, 2.0),
            (Motion::Repeat { period: 8.0, motion: Box::new(osc(0.25)) }, 4.0),
            (Motion::Repeat { period: 5.0, motion: Box::new(osc(0.4)) }, 2.5),
            (
                // Out and back along a line in 3 s each, then still until 10 s: closes at 10.
                Motion::Repeat {
                    period: 10.0,
                    motion: Box::new(Motion::Sequence(vec![
                        Piece {
                            until: 3.0,
                            motion: Motion::Pass {
                                from: [0.0; 3],
                                to: [3.0, 0.0, 0.0],
                                start: 0.0,
                                speed: 1.0,
                            },
                        },
                        Piece {
                            until: 6.0,
                            motion: Motion::Pass {
                                from: [3.0, 0.0, 0.0],
                                to: [0.0; 3],
                                start: 3.0,
                                speed: 1.0,
                            },
                        },
                    ])),
                },
                10.0,
            ),
        ];
        for (motion, period) in &composed {
            assert_eq!(motion.period(G), Some(*period), "{}", motion.kind());
            assert_eq!(motion.frequency(G), Some(1.0 / period), "{}", motion.kind());
            assert!(motion.fastest(G) >= 1.0 / period, "{}: its quickest part", motion.kind());
            let mut moved: f64 = 0.0;
            for t in [0.0, 0.123, 3.7, 11.9] {
                let (now, later) = (motion.position(t, G), motion.position(t + period, G));
                assert!(distance(now, later) < 1e-9, "{}: {now:?} then {later:?}", motion.kind());
                moved = moved.max(distance(now, motion.position(t + 0.5 * period, G)));
            }
            assert!(moved > 1e-3, "{}: half its period is not a period", motion.kind());
        }
        // No period: parts that do not fit (1 Hz and √2 Hz), a sequence, a path, keys, an easing.
        let never_composed = [
            Motion::Sum(vec![osc(1.0), osc(std::f64::consts::SQRT_2)]),
            Motion::Sequence(vec![
                Piece { until: 4.0, motion: Motion::Static { position: [0.0; 3] } },
                Piece { until: 8.0, motion: Motion::Static { position: [0.0; 3] } },
            ]),
            // One piece stops after its `until`: it does not repeat though its piece does (1 Hz).
            Motion::Sequence(vec![Piece { until: 10.0, motion: ring(1.0) }]),
            Motion::starter("Path", [0.0; 3]).unwrap(),
            Motion::starter("Waypoints", [0.0; 3]).unwrap(),
            Motion::Keys {
                keys: vec![Key { t: 0.0, at: [0.0; 3] }, Key { t: 1.0, at: [1.0, 0.0, 0.0] }],
                between: Between::Linear,
            },
            Motion::Warp {
                map: TimeMap::Eased { from: 0.0, until: 4.0, ease: crate::Ease::Smoothstep },
                motion: Box::new(osc(0.5)),
            },
        ];
        for motion in &never_composed {
            assert_eq!(motion.period(G), None, "{}", motion.kind());
        }
        // Control: a repeat that states half the period of what it repeats does not repeat what
        // it was given; it repeats half of it, and the seam is a jump a scene refuses.
        let liar = Motion::Repeat { period: 2.0, motion: Box::new(osc(0.25)) };
        assert_eq!(liar.period(G), Some(2.0));
        assert!(
            distance(liar.position(0.0, G), liar.position(2.0 - 1e-9, G)) > 0.5,
            "the seam is a jump of a metre"
        );
        assert!(liar.validate("motion").unwrap_err().contains("seam"));
        // A sum with a body at rest is as still as the rest.
        let rest =
            Motion::Sum(vec![Motion::Static { position: [0.0; 3] }, Motion::Static { position: [1.0; 3] }]);
        assert_eq!(rest.period(G), None);
        assert_eq!(rest.frequency(G), None);
        for motion in &repeating {
            let period = motion.period(G).unwrap_or_else(|| panic!("{} repeats", motion.kind()));
            assert!(motion.fastest(G) >= 1.0 / period, "{}: its quickest part", motion.kind());
            let mut moved: f64 = 0.0;
            for t in [0.0, 0.123, 3.7] {
                let (now, later) = (motion.position(t, G), motion.position(t + period, G));
                assert!(distance(now, later) < 1e-9, "{}: {now:?} then {later:?}", motion.kind());
                moved = moved.max(distance(now, motion.position(t + 0.5 * period, G)));
            }
            assert!(moved > 1e-3, "{}: half its period is not a period", motion.kind());
        }
        let never = [
            Motion::Static { position: [0.0; 3] },
            Motion::Pass { from: [0.0; 3], to: [1.0, 0.0, 0.0], start: 0.0, speed: 1.0 },
            Motion::Pendulum { pivot: [0.0, 0.0, 4.0], length: 2.0, major: 0.6, minor: 0.3, azimuth: 0.0 },
            Motion::Sphere {
                centre: [0.0; 3],
                radius: 1.0,
                tilt: 40.0,
                tilt_frequency: 0.7,
                spin_frequency: 0.3,
            },
            Motion::Modes { centre: [0.0; 3], amplitude: line, modes: modes(12.7) },
            Motion::Linear { centre: [0.0; 3], amplitude: line, frequency: 0.0, phase: 0.0 },
        ];
        for motion in &never {
            assert_eq!(motion.period(G), None, "{}", motion.kind());
        }
        assert_eq!((never[0].fastest(G), never[1].fastest(G)), (0.0, 0.0));
        // Control: the precessing pendulum, one swing on, is beside where it was.
        let swing = TAU / (G / 2.0_f64).sqrt();
        let (now, later) = (never[2].position(1.0, G), never[2].position(1.0 + swing, G));
        assert!(distance(now, later) > 1e-3, "{now:?} then {later:?}");
    }

    #[test]
    fn motions_follow_their_formulas() {
        let still = Motion::Static { position: [5.0, 0.0, 1.0] };
        assert_eq!(still.position(-3.0, G), still.position(1e5, G));

        // George's scaffold: every member at its own amplitude along x, the same α(t) for all.
        let modes = vec![
            ModeSpec { frequency: 2.3, scale: 1.0, phase: 0.0 },
            ModeSpec { frequency: 12.7, scale: 0.5, phase: 90.0 },
        ];
        let member =
            Motion::Modes { centre: [0.5, 0.5, 5.0], amplitude: [1e-3, 0.0, 0.0], modes: modes.clone() };
        for t in [0.0, 0.1, 1.37] {
            let alpha = (TAU * 2.3 * t).cos() + 0.5 * (TAU * 12.7 * t + std::f64::consts::FRAC_PI_2).cos();
            assert!(close(member.position(t, G), [0.5 + 1e-3 * alpha, 0.5, 5.0]), "{t}");
        }
        assert!(close(member.position(0.0, G), [0.5 + 1e-3, 0.5, 5.0]));
        // One mode is a comb at its frequency; several are not one comb.
        assert_eq!(member.frequency(G), None);
        let single =
            Motion::Modes { centre: [0.0; 3], amplitude: [1e-3, 0.0, 0.0], modes: modes[..1].to_vec() };
        assert_eq!(single.frequency(G), Some(2.3));
        // Control: a different scale is a different path.
        let other = Motion::Modes {
            centre: [0.5, 0.5, 5.0],
            amplitude: [1e-3, 0.0, 0.0],
            modes: vec![modes[0], ModeSpec { scale: 0.4, ..modes[1] }],
        };
        assert!(!close(other.position(0.1, G), member.position(0.1, G)));

        // The scripts' linear oscillator: h = h0 + A cos(2π f t) at fixed D.
        let linear = Motion::Linear {
            centre: [5.0, 0.0, 1.0],
            amplitude: [0.0, 0.0, 1.0],
            frequency: 0.1,
            phase: 0.0,
        };
        assert!(close(linear.position(0.0, G), [5.0, 0.0, 2.0]));
        assert!(
            close(linear.position(2.5, G), [5.0, 0.0, 1.0]),
            "a quarter of a period later it is at the centre"
        );
        assert!(close(linear.position(5.0, G), [5.0, 0.0, 0.0]));
        assert!(close(linear.position(10.0, G), linear.position(0.0, G)), "it repeats after 1/f");
        // A phase of 90° is a quarter of a period early.
        let early = Motion::Linear {
            centre: [5.0, 0.0, 1.0],
            amplitude: [0.0, 0.0, 1.0],
            frequency: 0.1,
            phase: 90.0,
        };
        assert!(close(early.position(0.0, G), linear.position(2.5, G)));

        // The scripts' vertical circle: h = h0 + A sin φ, D = D0 + A cos φ.
        let circle = Motion::Circular {
            centre: [3.0, 0.0, 1.0],
            u: [0.5, 0.0, 0.0],
            v: [0.0, 0.0, 0.5],
            frequency: 0.25,
            phase: 0.0,
        };
        assert!(close(circle.position(0.0, G), [3.5, 0.0, 1.0]));
        assert!(close(circle.position(1.0, G), [3.0, 0.0, 1.5]));
        for step in 0..40 {
            let p = circle.position(0.1 * f64::from(step), G);
            assert!((distance(p, [3.0, 0.0, 1.0]) - 0.5).abs() < 1e-12, "always on the circle");
        }

        // Forced motion on a sphere stays on the sphere and passes straight below the centre.
        let sphere = Motion::Sphere {
            centre: [0.0, 0.0, 6.0],
            radius: 2.0,
            tilt: 30.0,
            tilt_frequency: 0.2,
            spin_frequency: 0.05,
        };
        for step in 0..60 {
            let p = sphere.position(0.37 * f64::from(step), G);
            assert!((distance(p, [0.0, 0.0, 6.0]) - 2.0).abs() < 1e-12);
        }
        assert!(
            close(sphere.position(1.25, G), [0.0, 0.0, 4.0]),
            "a quarter of a tilt period: straight down"
        );
        let top = sphere.position(0.0, G);
        assert!((top[0] - 1.0).abs() < 1e-12 && (top[2] - (6.0 - 3f64.sqrt())).abs() < 1e-12, "{top:?}");

        // Control: another frequency is another place.
        let faster = Motion::Linear {
            centre: [5.0, 0.0, 1.0],
            amplitude: [0.0, 0.0, 1.0],
            frequency: 0.2,
            phase: 0.0,
        };
        assert!(!close(faster.position(2.5, G), linear.position(2.5, G)));
    }

    #[test]
    fn the_pendulum_is_the_scripts_pendulum() {
        // fig2_multi_directional.py: L = 14.5 m, semi-axes 0.5 and 0.25 m; the source hangs at
        // about h0 = 1 m, at D = 3 m from the axis, the major axis along the line to the axis.
        let (length, major, minor) = (14.5, 0.5, 0.25);
        let pendulum =
            Motion::Pendulum { pivot: [3.0, 0.0, 1.0 + length], length, major, minor, azimuth: 0.0 };
        let swing = (G / length).sqrt();
        assert!((pendulum.frequency(G).unwrap() - 0.1309).abs() < 1e-4, "f0 = sqrt(g/L)/2π, about 0.1309 Hz");
        let precession = 0.375 * swing * major * minor / (length * length);
        for &t in &[0.0, 1.3, 77.7, 4321.0] {
            // The script's formulas, written out.
            let (x0, y0) = (major * (swing * t).cos(), minor * (swing * t).sin());
            let (x, y) = (
                x0 * (precession * t).cos() - y0 * (precession * t).sin(),
                x0 * (precession * t).sin() + y0 * (precession * t).cos(),
            );
            let h = 1.0 + length - (length * length - x * x - y * y).sqrt();
            assert!(close(pendulum.position(t, G), [3.0 + x, y, h]), "t = {t}");
        }
        // The bob is at its highest at both ends of a swing: its height runs at twice f0.
        let period = TAU / swing;
        let height = |t: f64| pendulum.position(t, G)[2];
        assert!(height(0.0) > height(0.25 * period) && height(0.5 * period) > height(0.25 * period));
        // Control: weaker gravity swings it more slowly.
        assert!(pendulum.frequency(1.62).unwrap() < 0.06);
    }

    #[test]
    fn a_pass_starts_and_stops_and_says_where() {
        let pass = Motion::Pass { from: [10.0, 0.0, -10.0], to: [10.0, 0.0, 15.0], start: 2.0, speed: 2.5 };
        assert_eq!(pass.position(-5.0, G), [10.0, 0.0, -10.0], "it waits at the start");
        assert_eq!(pass.position(2.0, G), [10.0, 0.0, -10.0]);
        assert!(close(pass.position(6.0, G), [10.0, 0.0, 0.0]), "4 s at 2.5 m/s is 10 m");
        assert_eq!(pass.position(12.0, G), [10.0, 0.0, 15.0], "25 m takes 10 s");
        assert_eq!(pass.position(99.0, G), [10.0, 0.0, 15.0], "and there it stays");
        // Its two kinks are what the forward model has to cut a flight at.
        assert_eq!(pass.breaks(), [Time::from_seconds(2.0), Time::from_seconds(12.0)]);
        assert!(pass.frequency(G).is_none());
        // Control: smooth motions have no breaks.
        let still = Motion::Static { position: [0.0; 3] };
        assert!(still.breaks().is_empty());
        let linear =
            Motion::Linear { centre: [0.0; 3], amplitude: [1.0, 0.0, 0.0], frequency: 1.0, phase: 0.0 };
        assert!(linear.breaks().is_empty());
        assert_eq!(linear.frequency(G), Some(1.0));
    }

    #[test]
    fn every_kind_has_a_starter_that_is_valid() {
        for kind in Motion::KINDS {
            let motion = Motion::starter(kind, [3.0, -1.0, 2.0]).unwrap();
            assert_eq!(motion.validate("motion"), Ok(()), "{kind}");
            // It is written as its name: the starter of `Pass` is a `Pass`.
            let written = serde_json::to_value(&motion).unwrap();
            assert_eq!(written.as_object().unwrap().keys().next().unwrap(), kind);
        }
        // Control: a name that is not a kind has none, and the list is the enum's own variants.
        assert_eq!(Motion::starter("Wobble", [0.0; 3]), None);
        let schema = serde_json::to_value(schemars::schema_for!(Motion)).unwrap();
        assert_eq!(schema["oneOf"].as_array().unwrap().len(), Motion::KINDS.len());
    }

    #[test]
    fn every_motion_names_the_point_a_drag_moves() {
        let motions = [
            Motion::Static { position: [1.0, 2.0, 3.0] },
            Motion::Pass { from: [1.0, 2.0, 3.0], to: [4.0, 2.0, 3.0], start: 0.0, speed: 1.0 },
            Motion::Linear {
                centre: [1.0, 2.0, 3.0],
                amplitude: [0.0, 0.0, 1.0],
                frequency: 0.1,
                phase: 0.0,
            },
            Motion::Circular {
                centre: [1.0, 2.0, 3.0],
                u: [1.0, 0.0, 0.0],
                v: [0.0, 1.0, 0.0],
                frequency: 0.1,
                phase: 0.0,
            },
            Motion::Pendulum { pivot: [1.0, 2.0, 3.0], length: 2.0, major: 0.5, minor: 0.0, azimuth: 0.0 },
            Motion::Sphere {
                centre: [1.0, 2.0, 3.0],
                radius: 1.0,
                tilt: 10.0,
                tilt_frequency: 0.1,
                spin_frequency: 0.0,
            },
            Motion::Modes {
                centre: [1.0, 2.0, 3.0],
                amplitude: [1e-3, 0.0, 0.0],
                modes: vec![ModeSpec { frequency: 1.0, scale: 1.0, phase: 0.0 }],
            },
            Motion::Live(crate::live::Live::thrown(
                Time::ZERO,
                crate::live::LiveState::at_rest([1.0, 2.0, 3.0]),
            )),
        ];
        for motion in &motions {
            let (anchor, path) = motion.anchor();
            assert_eq!(anchor, [1.0, 2.0, 3.0], "{}", motion.kind());
            // The path is the field's place in the serialised motion: a drag sets it by that path.
            let json = serde_json::to_value(motion).unwrap();
            let pointer = format!("/{}", path.replace('.', "/"));
            assert_eq!(json.pointer(&pointer), Some(&serde_json::json!([1.0, 2.0, 3.0])), "{path}");
            assert_eq!(motion.validate("bodies[0].motion"), Ok(()), "{}", motion.kind());
        }
        // The trees (TASK-S6-10): each places its anchor at (1, 2, 3) as it appears, through whatever
        // it mirrors or scales; the field it names holds what `anchor_for` says.
        let leaf = |centre: [f64; 3]| Motion::Linear {
            centre,
            amplitude: [0.0, 0.0, 1.0],
            frequency: 0.1,
            phase: 0.0,
        };
        let here = [1.0, 2.0, 3.0];
        let trees = [
            Motion::Path {
                points: vec![Point(here), Point([4.0, 2.0, 3.0])],
                curve: CurveKind::Polyline,
                corners: 0.0,
                speed: 1.0,
                ramp: 0.0,
                start: 0.0,
            },
            Motion::Waypoints {
                stops: vec![Stop { at: here, dwell: 0.0 }, Stop { at: [4.0, 2.0, 3.0], dwell: 1.0 }],
                speed: 1.0,
                corners: 0.0,
                start: 0.0,
            },
            Motion::Keys { keys: vec![Key { t: 0.0, at: here }], between: Between::Linear },
            Motion::Sum(vec![leaf(here), leaf([0.0; 3])]),
            Motion::Sequence(vec![Piece { until: 5.0, motion: leaf(here) }]),
            Motion::Repeat { period: 10.0, motion: Box::new(leaf(here)) },
            Motion::Warp { map: TimeMap::Rate { rate: 2.0, offset: 0.0 }, motion: Box::new(leaf(here)) },
            Motion::Reverse { about: 0.0, motion: Box::new(leaf(here)) },
            Motion::In { frame: "other".into(), motion: Box::new(leaf(here)) },
            // Mirrored in x = 0 and scaled by 2 about the origin: the child's field is where the
            // anchor appears, undone.
            Motion::Mirror {
                point: [0.0; 3],
                normal: [1.0, 0.0, 0.0],
                motion: Box::new(leaf([-1.0, 2.0, 3.0])),
            },
            Motion::Scale { about: [0.0; 3], factor: 2.0, motion: Box::new(leaf([0.5, 1.0, 1.5])) },
        ];
        for motion in &trees {
            let (anchor, path) = motion.anchor();
            assert!(distance(anchor, here) < 1e-15, "{}: {anchor:?}", motion.kind());
            let json = serde_json::to_value(motion).unwrap();
            let field = crate::paths::get(&json, &path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let stored = motion.anchor_for(here);
            assert_eq!(field, &serde_json::json!(stored), "{path}");
            // And what a drag sets puts the anchor where it was asked.
            let moved = motion.anchor_for([5.0, -1.0, 0.5]);
            let mut json = json.clone();
            let slot = crate::paths::parse(&path).unwrap();
            let _ = slot;
            crate::paths::set(&mut json, &path, serde_json::json!(moved)).unwrap();
            let dragged: Motion = serde_json::from_value(json).unwrap();
            assert!(
                distance(dragged.anchor().0, [5.0, -1.0, 0.5]) < 1e-12,
                "{}: dragged to {:?}",
                motion.kind(),
                dragged.anchor().0
            );
            if !matches!(motion, Motion::In { .. }) {
                assert_eq!(motion.validate("bodies[0].motion"), Ok(()), "{}", motion.kind());
            }
        }
        // Control: the mirror's field is not the point it appears at.
        let mirrored = &trees[9];
        assert!(distance(mirrored.anchor_for(here), here) > 1.0);
        // Control: the kinds are as many different words as there are kinds.
        let mut kinds: Vec<&str> = motions.iter().map(Motion::kind).collect();
        kinds.dedup();
        assert_eq!(kinds.len(), 8, "the seven closed forms and live");
    }

    #[test]
    fn motions_that_describe_no_path_are_refused_with_the_field() {
        let refused = [
            (
                Motion::Modes { centre: [0.0; 3], amplitude: [1e-3, 0.0, 0.0], modes: Vec::new() },
                "Modes.modes",
            ),
            (
                Motion::Modes {
                    centre: [0.0; 3],
                    amplitude: [1e-3, 0.0, 0.0],
                    modes: vec![ModeSpec { frequency: 1.0, scale: 1.0, phase: 0.0 }; MAX_MODES + 1],
                },
                "Modes.modes",
            ),
            (
                Motion::Modes {
                    centre: [0.0; 3],
                    amplitude: [1e-3, 0.0, 0.0],
                    modes: vec![ModeSpec { frequency: -2.0, scale: 1.0, phase: 0.0 }],
                },
                "Modes.modes[0].frequency",
            ),
            (Motion::Static { position: [f64::NAN, 0.0, 0.0] }, "Static.position"),
            (Motion::Static { position: [2e6, 0.0, 0.0] }, "Static.position"),
            (Motion::Pass { from: [0.0; 3], to: [0.0; 3], start: 0.0, speed: 1.0 }, "Pass.to"),
            (Motion::Pass { from: [0.0; 3], to: [1.0, 0.0, 0.0], start: 0.0, speed: 0.0 }, "Pass.speed"),
            (
                Motion::Linear { centre: [0.0; 3], amplitude: [1.0, 0.0, 0.0], frequency: -1.0, phase: 0.0 },
                "Linear.frequency",
            ),
            (
                Motion::Circular {
                    centre: [0.0; 3],
                    u: [1.0, 0.0, 0.0],
                    v: [0.0, f64::INFINITY, 0.0],
                    frequency: 1.0,
                    phase: 0.0,
                },
                "Circular.v",
            ),
            (
                Motion::Pendulum { pivot: [0.0; 3], length: 1.0, major: 2.0, minor: 0.0, azimuth: 0.0 },
                "Pendulum.major",
            ),
            (
                Motion::Pendulum { pivot: [0.0; 3], length: 0.0, major: 0.0, minor: 0.0, azimuth: 0.0 },
                "Pendulum.length",
            ),
            (
                Motion::Sphere {
                    centre: [0.0; 3],
                    radius: 1.0,
                    tilt: 200.0,
                    tilt_frequency: 1.0,
                    spin_frequency: 0.0,
                },
                "Sphere.tilt",
            ),
        ];
        for (motion, field) in refused {
            let why = motion.validate("bodies[2].motion").unwrap_err();
            assert!(why.starts_with(&format!("bodies[2].motion.{field}")), "`{why}` should name `{field}`");
        }
    }
}
