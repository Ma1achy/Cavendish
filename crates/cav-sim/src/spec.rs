//! The scene spec: everything that can be edited about a scene, as plain data.
//!
//! A scene file is this type in RON; MCP, the CLI and (later) Python speak the same type as JSON, and
//! `scene_schema` is its JSON Schema. Only plain structs and externally tagged enums are used, because
//! RON supports nothing else reliably (research note §4).
//!
//! Frame: metres, x east, y north, z up. Times are seconds.

use cav_core::defaults;
use schemars::JsonSchema;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::motion::Motion;

/// The ranges a spec must stay within. They are wide (a thousand kilometres, a kilometre of tower)
/// and they are finite, so that nothing downstream has to cope with a number chosen to break it:
/// a renderer's loop over a room's metres, a timeline's loop over shots.
pub mod limits {
    /// Every coordinate lies within this distance of the origin, metres.
    pub const POSITION: f64 = 1.0e6;
    /// The longest side of a room, metres.
    pub const ROOM_SIZE: f64 = 1.0e4;
    /// The tallest tower, metres.
    pub const TOWER_HEIGHT: f64 = 1.0e3;
    /// The most towers in an array.
    pub const TOWERS: usize = 1000;
    /// The longest cycle (and half-sequence), seconds.
    pub const CYCLE: f64 = 1.0e4;
    /// The shortest half-sequence, seconds.
    pub const HALF_SEQUENCE_MIN: f64 = 1.0e-3;
    /// The longest half-sequence, seconds. AION-10's is 0.73 s and AICE's 2.5 s; proposed space
    /// instruments interrogate for hundreds of seconds. A thousand holds all of them, and keeps the
    /// work of one read (which grows with the time the atoms are in the air) inside its budget.
    pub const HALF_SEQUENCE_MAX: f64 = 1.0e3;
    /// The longest timeline, seconds: 1e12 s, 31,700 years (S29: a long run is read in windows,
    /// [`crate::read::Shots::window`]; it was 1e6 s before).
    pub const DURATION: f64 = 1.0e12;
    /// The longest a timeline the transport grows by running on may become, seconds: 1e6 s, what
    /// the longest timeline was before S29. The forever mode (TASK-S22-01) is what plays past it.
    pub const RUN_ON: f64 = 1.0e6;
    /// The longest period or length of a repeating window of a schedule, seconds.
    pub const WINDOW: f64 = 1.0e6;
    /// Daily windows a schedule has, `window` and `windows` together.
    pub const WINDOWS: usize = 16;
    /// The most shots a schedule's `count` may ask for (a 1000-year run at 1 s is 3.2×10¹⁰). It
    /// bounds a number in a file; what one read holds is `read::MAX_SHOTS` (a window), and how far a
    /// walk is summed is `timing::MAX_WALK_SHOTS`.
    pub const SHOTS_MOST: u64 = 1 << 40;
    /// The fastest launch, metres per second.
    pub const LAUNCH_VELOCITY: f64 = 1.0e4;
    /// The densest floor, kilograms per cubic metre.
    pub const DENSITY: f64 = 1.0e5;
    /// The most bodies in a scene.
    pub const BODIES: usize = 1000;
    /// The heaviest body, kilograms.
    pub const MASS: f64 = 1.0e12;
    /// The largest sphere, metres.
    pub const RADIUS: f64 = 1.0e3;
    /// The fastest pass, metres per second.
    pub const SPEED: f64 = 1.0e4;
    /// The highest frequency of an oscillator, hertz.
    pub const FREQUENCY: f64 = 1.0e3;
    /// The largest angle written in a spec, degrees either way.
    pub const ANGLE: f64 = 3.6e5;
    /// The atom's mass, kilograms, `(least, greatest)`: from a hydrogen atom to well past any
    /// atom there is.
    pub const ATOM_MASS: (f64, f64) = (1.0e-27, 1.0e-24);
    /// Local gravity, metres per second squared, `(least, greatest)`.
    pub const GRAVITY: (f64, f64) = (0.1, 100.0);
    /// The kick number n (photon momenta a kick gives), `(least, greatest)`: a whole number, from
    /// a single photon to a hundred times AION-10's thousand (George, 24 Nov 2026: n is a positive
    /// integer).
    pub const KICKS: (u32, u32) = (1, 100_000);
    /// The longest name or label, characters.
    pub const LABEL: usize = 200;
    /// The longest description, characters.
    pub const DESCRIPTION: usize = 4000;
}

/// The version of the spec format this build reads and writes.
pub const SPEC_VERSION: u32 = 1;

/// A scene: the array, and what surrounds it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SceneSpec {
    /// Version of the spec format; this build reads version 1.
    #[schemars(extend("x-stage" = "nothing"))]
    pub version: u32,
    /// Short name, as shown in the library and the title bar. At most 200 characters.
    #[schemars(length(min = 1, max = 200))]
    #[schemars(extend("x-stage" = "nothing"))]
    pub name: String,
    /// One or two sentences on what the scene is and what it checks. At most 4000 characters.
    #[schemars(length(max = 4000))]
    #[schemars(extend("x-stage" = "nothing"))]
    pub description: String,
    /// Length of the timeline, seconds.
    #[schemars(range(max = 1.0e12), extend("exclusiveMinimum" = 0.0))]
    #[schemars(extend("x-stage" = "forward", "x-unit" = "s"))]
    pub duration: f64,
    /// The towers and the instrument they share.
    #[schemars(extend("x-stage" = "forward"))]
    pub array: ArraySpec,
    /// The room around the array, or none for an open scene.
    #[schemars(extend("x-stage" = "view"))]
    pub room: Option<RoomSpec>,
    /// A floor under the array that extends to the horizon, or none. Its top lies at or below
    /// every tower's base: in S1 the floor is an analytic slab, and the atoms fly above it.
    #[schemars(extend("x-stage" = "forward"))]
    pub floor: Option<FloorSpec>,
    /// The bodies: point masses and uniform spheres, each on its path. At most 1000.
    #[serde(default)]
    #[schemars(extend("x-stage" = "forward"))]
    pub bodies: Vec<BodySpec>,
    /// Static matter (terrain, buildings, slabs) in one world volume of chunks, or none (S4,
    /// `crate::world`). Moving bodies keep their own trees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-stage" = "forward"))]
    pub world: Option<crate::world::WorldSpec>,
    /// The scene's own materials, 0 to 255, looked in before the library's
    /// (`scenes/materials.ron`) when a voxel body names one (S19, `crate::materials`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 255))]
    #[schemars(extend("x-stage" = "forward"))]
    pub materials: Vec<crate::materials::MaterialSpec>,
    /// The scene tree's folders (S20, `crate::folders`): names that group bodies and towers,
    /// at most 256, nested at most 8 deep. For people only: nothing reads them into a signal.
    /// Not written when there are none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 256))]
    #[schemars(extend("x-stage" = "nothing"))]
    pub folders: Vec<crate::folders::FolderSpec>,
    /// What is put onto the readings besides matter (TASK-S11-11): a ULDM-like tone. At most 64.
    /// They make the signal's `uldm` channel ([`crate::channels`]). Not written when there are none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 64))]
    #[schemars(extend("x-stage" = "forward"))]
    pub injections: Vec<crate::channels::Injection>,
    /// Rules, *when condition, do actions* (TASK-S6-14, [`crate::events`]): a body spawned or
    /// removed, a motion switched, an impulse, a material changed, at the instant a time, a region
    /// crossing or a meeting says. The read, the renderer and the bundle see the scene
    /// [`SceneSpec::resolved`] from them. At most 1,024. Not written when there are none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 1024))]
    #[schemars(extend("x-stage" = "forward"))]
    pub events: Vec<crate::events::RuleSpec>,
    /// How the bodies with `contact` are simulated (S7, [`crate::dynamics`]): the tier (how
    /// finely it steps), the dynamics' gravity, when islands sleep and when an island is solved
    /// exactly. Absent (the default) for the defaults; nothing is simulated while no body has
    /// `contact`. Not written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-stage" = "forward"))]
    pub dynamics: Option<crate::dynamics::DynamicsSpec>,
    /// The look the scene's panes draw in unless a pane has chosen its own (TASK-S21-06): the data
    /// look (the default, not written) leaves colour maps exactly as they are; the beauty look
    /// lights and finishes the world ([`crate::look::LookSpec`]). Not read by the towers.
    #[serde(default, skip_serializing_if = "crate::look::LookSpec::is_data")]
    #[schemars(extend("x-stage" = "nothing"))]
    pub look: crate::look::LookSpec,
    /// Optional scene-wide analytic wind field (`TASK-S6-34`, `TASK-S6-33`) driving visual-only
    /// vertex sway and leaf flutter on world materials in the beauty look when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-stage" = "forward"))]
    pub wind: Option<crate::rig::SwayWindSpec>,
    /// User-placed acoustic emitters (`TASK-S31-10`, `TASK-S31-15`, `docs/research/audio.md`
    /// §§4.1, 4.3, 4.4, 8). Not written when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 256))]
    #[schemars(extend("x-stage" = "forward"))]
    pub emitters: Vec<crate::audio::SoundEmitterSpec>,
}

/// The array of gradiometer towers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArraySpec {
    /// The array's instrument: every tower's, except where a tower overrides a part of it
    /// (`towers[n].instrument`). Its gravity is also the site's: a falling body or a pendulum
    /// moves under it, whatever a tower says about its own.
    pub instrument: InstrumentSpec,
    /// The towers, in display order; tower 1 is the first. From 0 to 1000 of them: a scene
    /// with none is allowed, and reads nothing.
    pub towers: Vec<TowerSpec>,
    /// When the array fires: how its shots depart from one every `cycle`, and which are not
    /// taken. The default is one shot every cycle, all taken.
    #[serde(default)]
    pub schedule: ScheduleSpec,
    /// The noise of every tower that has none of its own (TASK-S11-08, [`crate::noise`]), or
    /// none. Each tower's random numbers are keyed by its own number, so one default gives
    /// each tower its own draw. Not written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-stage" = "forward"))]
    pub noise: Option<crate::noise::NoiseSpec>,
    /// The towers that have noise of their own: tower number (0 is the first tower) to its
    /// [`crate::noise::NoiseSpec`], in place of `noise` for that tower. A spec with no noise in it
    /// makes that tower silent whatever `noise` says. Held here, beside the towers, and not on
    /// each tower, so that a scene that sets none costs nothing per tower (the undo history holds
    /// whole scenes, a thousand towers each). A number must name a tower. The numbers follow
    /// positions: reordering towers moves their noise to other towers, as it moves their random
    /// numbers. Not written when empty.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    #[schemars(extend("x-stage" = "forward"))]
    pub tower_noise: BTreeMap<usize, crate::noise::NoiseSpec>,
    /// What rules write into the array from instants on (TASK-S29-06, [`crate::pieces`]): changes
    /// of a tower's schedule and noise, when the array records, and marks. Written by the
    /// resolver for a scene whose rules do any of it, and by hand to say the same thing without
    /// rules. Absent (the default) costs eight bytes. Not written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-stage" = "forward"))]
    pub pieces: Option<Box<crate::pieces::Pieces>>,
}

/// The array's cadence: how the launch times depart from one shot every `cycle`, and which
/// shots are not taken. Every part is optional and they combine: the launch times come from the
/// cycle, the alternation and the jitter; of those shots, the planned gaps and the daily window
/// say which are fired at all, and the loss takes some of the rest at random, tower by tower.
///
/// Random numbers are keyed by `(seed, shot)` (and the tower, for loss), never drawn from a
/// stream: the same schedule is the same shots on any machine, in any order.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScheduleSpec {
    /// Random variation of the timing, or none.
    #[serde(default)]
    pub jitter: Option<JitterSpec>,
    /// A second cycle time, seconds, taken in turn with `cycle`: `cycle`, this, `cycle`, this, …
    /// At least a shot (2T). None for a single cycle time.
    #[serde(default)]
    #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0, "x-unit" = "s"))]
    pub alternate: Option<f64>,
    /// Planned gaps: so many shots fired of every so many, or none.
    #[serde(default)]
    pub gaps: Option<GapSpec>,
    /// A window of time that repeats, outside which nothing is fired (night-only running, say),
    /// or none.
    #[serde(default)]
    pub window: Option<WindowSpec>,
    /// The probability that a shot is lost, for each shot of each tower on its own. From 0 (the
    /// default) to 0.99.
    #[serde(default)]
    #[schemars(range(min = 0.0, max = 0.99), extend("x-unit" = "1"), title = "Shots lost, fraction")]
    pub loss: f64,
    /// The seed of the schedule's random numbers. At most 2⁵³, so that it survives any JSON
    /// client. The default is 0.
    #[serde(default)]
    #[schemars(range(max = 9_007_199_254_740_992u64), title = "Random seed")]
    pub seed: u64,
    /// When the first shot is launched, seconds on the timeline: every launch is this much later
    /// than the cycle, jitter and the rest say. From 0 (the default). Not written when 0.
    #[serde(default, skip_serializing_if = "is_zero")]
    #[schemars(range(min = 0.0, max = 1.0e12), extend("x-unit" = "s"), title = "Start")]
    pub start: f64,
    /// When the schedule stops: no shot whose place on the clock (the grid, or the walk's sum,
    /// before any jitter about a grid) is at or after this time is launched, as for the timeline's
    /// end; jitter about a grid may carry a launch a little past it. Absent (the default) for the
    /// timeline's end. Not written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(max = 1.0e12), extend("exclusiveMinimum" = 0.0, "x-unit" = "s"), title = "End")]
    pub end: Option<f64>,
    /// The most shots launched in all, counting those the planned gaps, the window and the loss
    /// leave untaken: the schedule stops after this many. Absent (the default) for as many as
    /// fit before the end; 0 is no shots. Not written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(title = "Shot limit")]
    pub count: Option<u64>,
    /// More daily windows, in the union with `window`: a shot is fired if it is launched inside
    /// any of them. At most 15 (16 with `window`). Not written when there are none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 15), title = "More windows")]
    pub windows: Vec<WindowSpec>,
}

/// Whether `x` is zero: the default of a field that is not written then.
fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

/// Random variation of the shots' timing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JitterSpec {
    /// What is jittered: the cycle (a late shot delays every later one), or each shot about a
    /// clock that keeps time.
    pub model: JitterModel,
    /// Either way, or late only.
    pub kind: JitterKind,
    /// The width of the variation, seconds: uniform on `[−delta, delta]` (`Symmetric`) or on
    /// `[0, delta]` (`Positive`). No shot may begin before the one before it has been read out.
    #[schemars(range(min = 0.0, max = 1.0e4), extend("x-unit" = "s"))]
    pub delta: f64,
}

/// What a schedule's jitter is applied to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum JitterModel {
    /// The cycle time: each cycle is drawn afresh, so the shot times are a random walk. This is
    /// what the reference scripts do. The alias lines broaden and recede as shots are added.
    Walk,
    /// Each shot's time about a grid that keeps time. The alias lines stay, lowered, for ever.
    Grid,
}

/// Which way a schedule's jitter goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum JitterKind {
    /// Early or late, equally.
    Symmetric,
    /// Late only.
    Positive,
}

/// Planned gaps in a schedule: of every `period` shots, the first `on` are fired.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GapSpec {
    /// How many shots are fired in each period. From 1 to `period`.
    #[schemars(range(min = 1, max = 1_000_000))]
    pub on: u32,
    /// The length of the pattern, shots. At most 1,000,000.
    #[schemars(range(min = 1, max = 1_000_000))]
    pub period: u32,
}

/// A repeating window of time in which shots are fired: from `start` for `length` seconds, every
/// `period` seconds. A shot is fired if it is launched inside the window.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WindowSpec {
    /// When the window opens in each period, seconds from the period's start. From 0 to less
    /// than `period`.
    #[schemars(range(min = 0.0, max = 1.0e6), extend("x-unit" = "s"))]
    pub start: f64,
    /// How long it stays open, seconds. Above 0, at most `period`.
    #[schemars(range(max = 1.0e6), extend("exclusiveMinimum" = 0.0, "x-unit" = "s"))]
    pub length: f64,
    /// How often it repeats, seconds: 86400 for a day.
    #[schemars(range(max = 1.0e6), extend("exclusiveMinimum" = 0.0, "x-unit" = "s"))]
    pub period: f64,
}

impl ScheduleSpec {
    /// Whether this is the plain schedule: one shot every cycle, all taken.
    #[must_use]
    pub fn is_uniform(&self) -> bool {
        *self == Self::default() || (*self == Self { seed: self.seed, ..Self::default() })
    }

    /// Every daily window of the schedule: `window` and then `windows`.
    pub fn all_windows(&self) -> impl Iterator<Item = &WindowSpec> {
        self.window.iter().chain(&self.windows)
    }

    /// The time the schedule stops launching shots, seconds, on a timeline of `duration`
    /// seconds: `end`, or the timeline's end if that is sooner or absent.
    #[must_use]
    pub fn stop(&self, duration: f64) -> f64 {
        self.end.map_or(duration, |end| end.min(duration))
    }

    /// The shortest time from one launch to the next, seconds, for an instrument with this
    /// `cycle`: what must be at least a shot.
    #[must_use]
    pub fn shortest_cycle(&self, cycle: f64) -> f64 {
        let base = self.alternate.map_or(cycle, |other| other.min(cycle));
        match self.jitter {
            None | Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, .. }) => base,
            Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Symmetric, delta }) => base - delta,
            // About a grid, one shot may be late and the next early (or on time).
            Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta }) => {
                base - 2.0 * delta
            }
            Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Positive, delta }) => base - delta,
        }
    }

    /// The mean time from one launch to the next, seconds.
    #[must_use]
    pub fn mean_cycle(&self, cycle: f64) -> f64 {
        let base = self.alternate.map_or(cycle, |other| 0.5 * (other + cycle));
        match self.jitter {
            Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, delta }) => {
                base + 0.5 * delta
            }
            _ => base,
        }
    }
}

/// A tower's own schedule, as the parts in which it differs from the array's
/// ([`ScheduleSpec`]): every field is the array's when absent, as [`InstrumentOverride`]'s are.
/// (A tower's cycle is its instrument's, `instrument.cycle`.) A part the array has but this tower
/// does not is set to `null` (`jitter`, `alternate`, `gaps`, `window`, `end`, `count`) or to an
/// empty list (`windows`); setting the whole override to null gives the array's back.
///
/// The ranges and the rules between fields are those of [`ScheduleSpec`], held on the tower's
/// resolved schedule ([`ArraySpec::schedule_of`]). Jitter is keyed by `(seed, shot)` without the
/// tower, so towers with one seed jitter together; a tower with a seed of its own jitters on its
/// own. Loss is keyed by the tower as well.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScheduleOverride {
    /// This tower's jitter; `null` for none; absent for the array's.
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    pub jitter: Option<Option<JitterSpec>>,
    /// This tower's second cycle time, seconds; `null` for none; absent for the array's.
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0, "x-unit" = "s"))]
    pub alternate: Option<Option<f64>>,
    /// This tower's planned gaps; `null` for none; absent for the array's.
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    pub gaps: Option<Option<GapSpec>>,
    /// This tower's daily window; `null` for none; absent for the array's.
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    pub window: Option<Option<WindowSpec>>,
    /// This tower's more daily windows (the list replaces the array's, `[]` for none); absent for
    /// the array's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(max = 15), title = "More windows")]
    pub windows: Option<Vec<WindowSpec>>,
    /// The fraction of this tower's shots lost; absent for the array's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 0.99), extend("x-unit" = "1"), title = "Shots lost, fraction")]
    pub loss: Option<f64>,
    /// The seed of this tower's random numbers; absent for the array's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(max = 9_007_199_254_740_992u64), title = "Random seed")]
    pub seed: Option<u64>,
    /// When this tower's first shot is launched, seconds; absent for the array's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0e12), extend("x-unit" = "s"), title = "Start")]
    pub start: Option<f64>,
    /// When this tower stops, seconds; `null` for the timeline's end; absent for the array's.
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    #[schemars(range(max = 1.0e12), extend("exclusiveMinimum" = 0.0, "x-unit" = "s"), title = "End")]
    pub end: Option<Option<f64>>,
    /// The most shots this tower launches; `null` for as many as fit; absent for the array's.
    #[serde(default, deserialize_with = "present", skip_serializing_if = "Option::is_none")]
    #[schemars(title = "Shot limit")]
    pub count: Option<Option<u64>>,
}

/// A field that may be absent (the array's), `null` (none) or a value: `Some(None)` when it is
/// there and null.
fn present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<Option<T>>, D::Error> {
    // `Option<Option<T>>` read as it is written: JSON's `null` is the outer `None`, RON's `Some(None)` the inner.
    Option::<Option<T>>::deserialize(deserializer).map(|value| Some(value.flatten()))
}

impl ScheduleOverride {
    /// `base` with this override's fields in place of its own.
    #[must_use]
    pub fn applied_to(&self, base: &ScheduleSpec) -> ScheduleSpec {
        ScheduleSpec {
            jitter: self.jitter.unwrap_or(base.jitter),
            alternate: self.alternate.unwrap_or(base.alternate),
            gaps: self.gaps.unwrap_or(base.gaps),
            window: self.window.unwrap_or(base.window),
            windows: self.windows.clone().unwrap_or_else(|| base.windows.clone()),
            loss: self.loss.unwrap_or(base.loss),
            seed: self.seed.unwrap_or(base.seed),
            start: self.start.unwrap_or(base.start),
            end: self.end.unwrap_or(base.end),
            count: self.count.unwrap_or(base.count),
        }
    }

    /// The override that turns `base` into `full`: each field that differs, and only those
    /// (a number by its bits, so `-0.0` differs from `0.0`, as the read's clocks keep them).
    #[must_use]
    pub fn between(base: &ScheduleSpec, full: &ScheduleSpec) -> Self {
        let differs = |a: f64, b: f64| (a.to_bits() != b.to_bits()).then_some(b);
        Self {
            jitter: (base.jitter != full.jitter).then_some(full.jitter),
            alternate: (base.alternate != full.alternate).then_some(full.alternate),
            gaps: (base.gaps != full.gaps).then_some(full.gaps),
            window: (base.window != full.window).then_some(full.window),
            windows: (base.windows != full.windows).then(|| full.windows.clone()),
            loss: differs(base.loss, full.loss),
            seed: (base.seed != full.seed).then_some(full.seed),
            start: differs(base.start, full.start),
            end: (base.end != full.end).then_some(full.end),
            count: (base.count != full.count).then_some(full.count),
        }
    }
}

/// One gradiometer: two atom interferometers stacked in a vertical tower.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InstrumentSpec {
    /// Height of the tower, metres.
    #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0))]
    #[schemars(extend("x-unit" = "m"))]
    pub tower_height: f64,
    /// Vertical separation of the two interferometers (Δr), metres. Less than `tower_height`.
    #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0))]
    #[schemars(extend("x-unit" = "m"), title = "Separation Δr")]
    pub ifo_separation: f64,
    /// Half the interrogation sequence, T, seconds; a shot lasts 2T from launch to readout.
    /// 2T is at most `cycle`. At most 1000 s.
    #[schemars(range(min = 1.0e-3, max = 1.0e3))]
    #[schemars(extend("x-unit" = "s"), title = "Half sequence T")]
    pub half_sequence: f64,
    /// Launch velocity u₀, metres per second.
    #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0))]
    #[schemars(extend("x-unit" = "m/s"), title = "Launch speed u₀")]
    pub launch_velocity: f64,
    /// Time between shots of one tower, seconds. At least a shot: `cycle` ≥ 2 × `half_sequence`
    /// (AICE's 5 s cycle is exactly its 2T: each shot is launched as the last is read out).
    #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0))]
    #[schemars(extend("x-unit" = "s"))]
    pub cycle: f64,
    /// The atom's mass, kilograms. The default is ⁸⁷Sr, 1.443 155 87e-25 kg.
    #[serde(default = "default_atom_mass")]
    #[schemars(range(min = 1.0e-27, max = 1.0e-24))]
    #[schemars(extend("x-unit" = "kg"))]
    pub atom_mass: f64,
    /// Local gravity, metres per second squared. The default is 9.81.
    #[serde(default = "default_gravity")]
    #[schemars(range(min = 0.1, max = 100.0))]
    #[schemars(extend("x-unit" = "m/s²"))]
    pub gravity: f64,
    /// The kick number n of the large-momentum-transfer sequence: how many photon momenta ħk of
    /// the 698 nm clock light a kick gives an arm, so that `v_kick = n·ħk/m` with `atom_mass`.
    /// A whole number from 1 to 100000 (George, 24 Nov 2026); a fraction is refused, never
    /// rounded. The default is 1000, AION-10's; a longer baseline such as AICE's would support
    /// more. The launch velocity does not follow it by itself: `launch symmetric` sets the launch
    /// that closes the arms again.
    #[serde(default = "default_kicks", deserialize_with = "whole_kicks")]
    #[schemars(range(min = limits::KICKS.0, max = limits::KICKS.1))]
    #[schemars(extend("x-unit" = "1"), title = "Kicks n")]
    pub kicks: u32,
    /// Whether an arm that falls back to its launch height stops there and waits (for the kick at
    /// T, or for the next sequence). The default is true.
    #[serde(default = "default_launch_floor")]
    #[schemars(title = "Wait at launch")]
    pub launch_floor: bool,
    /// Which way round the two interferometers are differenced. The default is lower minus upper.
    #[serde(default)]
    #[schemars(title = "Sign of ΔΦ")]
    pub sign: SignSpec,
}

fn default_atom_mass() -> f64 {
    cav_core::constants::SR87_MASS
}

fn default_gravity() -> f64 {
    cav_core::constants::LOCAL_GRAVITY
}

/// AION-10's kick number, [`cav_core::constants::LMT_KICKS`] as the whole number it is.
const fn default_kicks() -> u32 {
    1000
}

/// Reads a kick number: a whole number, written as one (`1000`) or as a float with nothing after
/// the point (`1000.0`, as files saved before 24 Nov 2026 have it). A fraction, a negative number
/// or one too large for the field is refused with the reason, never rounded.
fn whole_kicks<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    struct Whole;
    impl serde::de::Visitor<'_> for Whole {
        type Value = u32;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("the kick number: a whole number of photon momenta")
        }
        fn visit_u64<E: serde::de::Error>(self, n: u64) -> Result<u32, E> {
            u32::try_from(n).map_err(|_| E::custom(format!("`kicks`: {n} is too large for a kick number")))
        }
        fn visit_i64<E: serde::de::Error>(self, n: i64) -> Result<u32, E> {
            u32::try_from(n).map_err(|_| E::custom(format!("`kicks`: {n} is not a positive whole number")))
        }
        fn visit_f64<E: serde::de::Error>(self, n: f64) -> Result<u32, E> {
            if n.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&n) {
                Ok(n as u32)
            } else {
                Err(E::custom(format!(
                    "`kicks`: {n} is not a whole number; the kick number n is a count of photon momenta and is \
                     never rounded"
                )))
            }
        }
    }
    deserializer.deserialize_any(Whole)
}

/// An optional kick number, read as [`whole_kicks`] reads one; `null` is none.
fn whole_kicks_or_none<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<u32>, D::Error> {
    #[derive(Deserialize)]
    struct Kicks(#[serde(deserialize_with = "whole_kicks")] u32);
    Ok(Option::<Kicks>::deserialize(deserializer)?.map(|Kicks(n)| n))
}

const fn default_launch_floor() -> bool {
    true
}

/// Which way round a tower's two interferometers are differenced. Interferometer 1 is the lower one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
pub enum SignSpec {
    /// ΔΦ = δφ₁ − δφ₂: the lower interferometer minus the upper.
    #[default]
    LowerMinusUpper,
    /// ΔΦ = δφ₂ − δφ₁: the upper minus the lower, as v1 had it.
    UpperMinusLower,
}

/// A body: a point mass, or a uniform sphere, on a path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BodySpec {
    /// Name shown in the outliner; no two bodies share one. At most 200 characters.
    #[schemars(length(min = 1, max = 200))]
    pub label: String,
    /// Kilograms, above 0, for a point, a sphere or a uniform voxel body. A voxel body with a
    /// material weighs its materials and this is not read (validation then asks only that it be
    /// a number from 0 to 1e12, so 0 is allowed with a material, whatever the schema's
    /// exclusive minimum says of the uniform case): what any body weighs is
    /// [`BodySpec::mass_in`], never this field alone.
    #[schemars(range(max = 1.0e12), extend("exclusiveMinimum" = 0.0))]
    #[schemars(extend("x-unit" = "kg"))]
    pub mass: f64,
    /// The radius of the sphere, metres; zero (the default) for a point. A sphere is a point
    /// outside itself and may cross an atom's path, where a point may not. A body with a shape
    /// has its size in the shape and this at zero: hence the editor's name, "Point radius".
    #[serde(default)]
    #[schemars(range(min = 0.0, max = 1.0e3))]
    #[schemars(extend("x-unit" = "m"), title = "Point radius")]
    pub radius: f64,
    /// The solid it is, made of voxels and centred on its position; none (the default) for a
    /// point or a sphere. A body with a shape has a radius of zero.
    #[serde(default)]
    pub shape: Option<crate::shape::ShapeSpec>,
    /// How it moves.
    pub motion: Motion,
    /// How it is turned, as a closed form in time (TASK-S6-09): none (the default) for a body
    /// that is not turned, which is read as it always was. A voxel or exact body is read turned,
    /// exactly, with no re-voxelising; a point or a sphere ignores it except through a `Spin`'s
    /// `pivot`, which moves its centre. Not written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation: Option<crate::orientation::Orientation>,
    /// When it comes into being, seconds; from the start if absent.
    #[serde(default)]
    #[schemars(range(min = -1.0e12, max = 1.0e12))]
    #[schemars(extend("x-unit" = "s"))]
    pub appears: Option<f64>,
    /// When it ceases to be, seconds; never if absent. Later than `appears`.
    #[serde(default)]
    #[schemars(range(min = -1.0e12, max = 1.0e12))]
    #[schemars(extend("x-unit" = "s"))]
    pub vanishes: Option<f64>,
    /// The label of the folder of the scene tree it is in (one of the Bodies' folders,
    /// `folders`); absent (the default) for none. For people only: the read ignores it. Not
    /// written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1, max = 200))]
    #[schemars(extend("x-stage" = "nothing"))]
    pub folder: Option<String>,
    /// Which channel of the signal its phase is part of (TASK-S11-11): `Target` (the default)
    /// or `Ambient`. The channels add up to the phase ([`crate::channels`]). Not written when it
    /// is the default.
    #[serde(default, skip_serializing_if = "crate::channels::Channel::is_default")]
    #[schemars(extend("x-stage" = "forward"))]
    pub channel: crate::channels::Channel,
    /// Whether and how it collides (S7, [`crate::dynamics`]): none (the default) for a body that
    /// collides with nothing and passes through everything, as before. With `contact` and a
    /// `Live` motion it is **dynamic** (it falls, strikes, bounces, slides and sleeps); with any
    /// other motion **kinematic** (infinite mass, its pose prescribed: a platform, a car); with
    /// `Static` a **static collider**. Not written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-stage" = "forward"))]
    pub contact: Option<crate::dynamics::ContactRef>,
    /// Parametric articulated tree specification (`TreeRigSpec`), expanded into `rig` during
    /// scene loading and compilation so `.ron` scenes can spawn swaying multi-species trees
    /// concisely without writing 48 explicit bones. Mutually exclusive with `rig` and `shape`.
    /// Boxed like `rig` so point/shape bodies pay one pointer rather than an inline tree spec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tree: Option<Box<crate::rig::TreeRigSpec>>,
    /// A skeleton of bones, each carrying a voxel part, moved by a gait (TASK-S6-02): none (the
    /// default) for a body that is not articulated. A walker has no `shape` (its bones carry the
    /// parts) and weighs its parts, so `mass` is not read ([`BodySpec::weighs_its_materials`]);
    /// its `motion` and `orientation` carry the whole figure. Not written when absent. Boxed, so
    /// that a body with no rig costs one pointer and not a skeleton (a scene of a thousand bodies
    /// is held whole, twice, in every undo step). Last in the struct on purpose: the editor lists a
    /// body's fields in this order up to a cap, and a walker's many bones must not push
    /// `appears`, `folder` or `channel` past it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rig: Option<Box<crate::rig::RigSpec>>,
}

/// One tower's placement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TowerSpec {
    /// Name shown in the outliner and on the timeline lane. At most 200 characters.
    #[schemars(length(min = 1, max = 200))]
    pub label: String,
    /// The base of the tower (the lower launch point): x east, y north, z up, metres; each within ±1e6.
    #[schemars(extend("x-unit" = "m"))]
    pub position: [f64; 3],
    /// The tower's own clock: when it fires relative to the array's schedule.
    #[serde(default)]
    pub timing: TimingSpec,
    /// What of the array's instrument this tower has differently, or none (the default): a
    /// field left out is the array's. `set array.towers[n].instrument {half_sequence: 0.9}`
    /// overrides one; setting the whole override to null takes it away.
    #[serde(default)]
    #[schemars(extend("x-stage" = "forward"))]
    pub instrument: Option<InstrumentOverride>,
    /// What of the array's schedule this tower has differently (its own cycle is `instrument.cycle`),
    /// or none (the default): a field left out is the array's. `set
    /// array.towers[n].schedule {count: 100}` gives one tower a hundred shots; setting the whole
    /// override to null takes it away. Not written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-stage" = "forward"))]
    pub schedule: Option<ScheduleOverride>,
    /// The label of the folder of the scene tree it is in (one of the Array's folders,
    /// `folders`); absent (the default) for none. For people only: the read ignores it. Not
    /// written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1, max = 200))]
    #[schemars(extend("x-stage" = "nothing"))]
    pub folder: Option<String>,
}

/// A tower's own instrument, as the parts in which it differs from the array's: each field is
/// the array's ([`InstrumentSpec`]) when absent. The ranges and the rules between fields are
/// those of [`InstrumentSpec`], held on the tower's resolved instrument
/// ([`ArraySpec::instrument_of`]).
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InstrumentOverride {
    /// Height of this tower, metres; absent for the array's.
    #[serde(default)]
    #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0, "x-unit" = "m"))]
    pub tower_height: Option<f64>,
    /// Vertical separation of this tower's two interferometers (Δr), metres; absent for the array's.
    #[serde(default)]
    #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0, "x-unit" = "m"))]
    #[schemars(title = "Separation Δr")]
    pub ifo_separation: Option<f64>,
    /// This tower's half sequence, T, seconds; absent for the array's.
    #[serde(default)]
    #[schemars(range(min = 1.0e-3, max = 1.0e3), extend("x-unit" = "s"), title = "Half sequence T")]
    pub half_sequence: Option<f64>,
    /// This tower's launch velocity u₀, metres per second; absent for the array's.
    #[serde(default)]
    #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0, "x-unit" = "m/s"))]
    #[schemars(title = "Launch speed u₀")]
    pub launch_velocity: Option<f64>,
    /// This tower's time between shots, seconds; absent for the array's. The array's schedule
    /// (jitter, alternation, gaps, window, loss) applies to it as to the array's own cycle.
    #[serde(default)]
    #[schemars(range(max = 1.0e4), extend("exclusiveMinimum" = 0.0, "x-unit" = "s"))]
    pub cycle: Option<f64>,
    /// This tower's atom's mass, kilograms; absent for the array's.
    #[serde(default)]
    #[schemars(range(min = 1.0e-27, max = 1.0e-24), extend("x-unit" = "kg"))]
    pub atom_mass: Option<f64>,
    /// The gravity this tower's atoms fall in, metres per second squared; absent for the
    /// array's. It does not move the bodies: they fall in the array's.
    #[serde(default)]
    #[schemars(range(min = 0.1, max = 100.0), extend("x-unit" = "m/s²"))]
    pub gravity: Option<f64>,
    /// This tower's kick number n, a whole number (George, 24 Nov 2026); absent for the array's.
    /// A fraction is refused, never rounded.
    #[serde(default, deserialize_with = "whole_kicks_or_none")]
    #[schemars(range(min = limits::KICKS.0, max = limits::KICKS.1), extend("x-unit" = "1"))]
    #[schemars(title = "Kicks n")]
    pub kicks: Option<u32>,
    /// Whether this tower's arms stop at their launch height; absent for the array's.
    #[serde(default)]
    #[schemars(title = "Wait at launch")]
    pub launch_floor: Option<bool>,
    /// Which way round this tower's interferometers are differenced; absent for the array's.
    #[serde(default)]
    #[schemars(title = "Sign of ΔΦ")]
    pub sign: Option<SignSpec>,
}

impl InstrumentOverride {
    /// `base` with this override's fields in place of its own.
    #[must_use]
    pub fn applied_to(&self, base: &InstrumentSpec) -> InstrumentSpec {
        InstrumentSpec {
            tower_height: self.tower_height.unwrap_or(base.tower_height),
            ifo_separation: self.ifo_separation.unwrap_or(base.ifo_separation),
            half_sequence: self.half_sequence.unwrap_or(base.half_sequence),
            launch_velocity: self.launch_velocity.unwrap_or(base.launch_velocity),
            cycle: self.cycle.unwrap_or(base.cycle),
            atom_mass: self.atom_mass.unwrap_or(base.atom_mass),
            gravity: self.gravity.unwrap_or(base.gravity),
            kicks: self.kicks.unwrap_or(base.kicks),
            launch_floor: self.launch_floor.unwrap_or(base.launch_floor),
            sign: self.sign.unwrap_or(base.sign),
        }
    }

    /// The override that turns `base` into `full`: each field that differs, and only those.
    #[must_use]
    pub fn between(base: &InstrumentSpec, full: &InstrumentSpec) -> Self {
        let differs = |a: f64, b: f64| (a.to_bits() != b.to_bits()).then_some(b);
        Self {
            tower_height: differs(base.tower_height, full.tower_height),
            ifo_separation: differs(base.ifo_separation, full.ifo_separation),
            half_sequence: differs(base.half_sequence, full.half_sequence),
            launch_velocity: differs(base.launch_velocity, full.launch_velocity),
            cycle: differs(base.cycle, full.cycle),
            atom_mass: differs(base.atom_mass, full.atom_mass),
            gravity: differs(base.gravity, full.gravity),
            kicks: (base.kicks != full.kicks).then_some(full.kicks),
            launch_floor: (base.launch_floor != full.launch_floor).then_some(full.launch_floor),
            sign: (base.sign != full.sign).then_some(full.sign),
        }
    }
}

/// One tower's clock. Every tower takes the same shots as the array's schedule says; a tower's
/// timing shifts all of its shots together.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimingSpec {
    /// How much later than the array's schedule this tower launches (and reads out) each shot,
    /// seconds; negative for earlier. Within ± the longest cycle, 1e4 s. The default is 0: every
    /// tower fires together.
    #[serde(default)]
    #[schemars(range(min = -1.0e4, max = 1.0e4), extend("x-unit" = "s"))]
    pub offset: f64,
}

impl TowerSpec {
    /// A tower at `position` (its base: `[x, y, z]`, east, north, up, metres, the world's frame)
    /// that fires with the array's schedule.
    #[must_use]
    pub fn at(label: &str, position: [f64; 3]) -> Self {
        Self {
            label: label.to_owned(),
            position,
            timing: TimingSpec::default(),
            instrument: None,
            schedule: None,
            folder: None,
        }
    }
}

impl ArraySpec {
    /// Tower `tower`'s instrument (from 0): the array's, with the tower's override in place.
    ///
    /// # Panics
    /// When there is no such tower.
    #[must_use]
    pub fn instrument_of(&self, tower: usize) -> InstrumentSpec {
        match &self.towers[tower].instrument {
            Some(own) => own.applied_to(&self.instrument),
            None => self.instrument.clone(),
        }
    }

    /// Tower `tower`'s schedule (from 0): the array's, with the tower's override in place.
    ///
    /// # Panics
    /// When there is no such tower.
    #[must_use]
    pub fn schedule_of(&self, tower: usize) -> ScheduleSpec {
        match &self.towers[tower].schedule {
            Some(own) => own.applied_to(&self.schedule),
            None => self.schedule.clone(),
        }
    }

    /// Every tower's schedule, in the towers' order.
    #[must_use]
    pub fn schedules(&self) -> Vec<ScheduleSpec> {
        (0..self.towers.len()).map(|tower| self.schedule_of(tower)).collect()
    }

    /// Every tower's instrument, in the towers' order.
    #[must_use]
    pub fn instruments(&self) -> Vec<InstrumentSpec> {
        (0..self.towers.len()).map(|tower| self.instrument_of(tower)).collect()
    }

    /// Whether every tower flies the array's instrument (no override changes anything).
    #[must_use]
    pub fn is_uniform(&self) -> bool {
        (0..self.towers.len()).all(|tower| self.instrument_of(tower) == self.instrument)
    }
}

/// An axis-aligned room.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoomSpec {
    /// The corner with the smallest x, y and z, metres; each within ±1e6.
    #[schemars(extend("x-unit" = "m"))]
    pub origin: [f64; 3],
    /// Extent along x, y and z, metres; each above 0 and at most 1e4.
    #[schemars(extend("x-unit" = "m"))]
    pub size: [f64; 3],
}

/// A horizontal floor that extends to the horizon.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FloorSpec {
    /// Height of the floor's top surface, metres.
    #[schemars(range(min = -1.0e6, max = 1.0e6))]
    #[schemars(extend("x-unit" = "m"))]
    pub height: f64,
    /// What lies below the surface.
    pub kind: FloorKind,
    /// Density of the floor's matter, kilograms per cubic metre.
    #[schemars(range(max = 1.0e5), extend("exclusiveMinimum" = 0.0))]
    #[schemars(extend("x-unit" = "kg/m³"))]
    pub density: f64,
    /// How fast the density grows with depth below the surface, kg/m⁴ (TASK-S6-07): the density
    /// at depth `d` is `density + gradient·d`, so positive is denser downward. Read in closed form
    /// as the slab of the same column mass (a half-space's gradiometer reads none of it either
    /// way). Not written when there is none, so files made before it keep their bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-unit" = "kg/m^4"))]
    pub gradient: Option<f64>,
    /// Friction of the floor's top surface for bodies in contact with it (S7), dimensionless, 0 to
    /// 5; absent for [`crate::dynamics::DEFAULT_FRICTION`]. The floor is an analytic half-space at
    /// `height`. Not written when absent, so files made before it keep their bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 5.0), extend("x-unit" = "1"))]
    pub friction: Option<f64>,
    /// Restitution of the floor's top surface (S7), dimensionless, 0 (dead) to 1 (elastic); absent
    /// for [`crate::dynamics::DEFAULT_RESTITUTION`]. Not written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub restitution: Option<f64>,
}

impl FloorSpec {
    /// The uniform density of the slab of the same column mass, kg/m³: `density + gradient·t/2`
    /// for a slab `t` thick; the surface density for a half-space (its difference does not depend
    /// on the depth of matter).
    #[must_use]
    pub fn column_density(&self) -> f64 {
        match (self.kind.clone(), self.gradient) {
            (FloorKind::Slab { thickness }, Some(g)) => self.density + 0.5 * g * thickness,
            _ => self.density,
        }
    }
}

/// What an infinite floor is made of, in depth.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum FloorKind {
    /// Matter all the way down.
    HalfSpace,
    /// A slab of the given thickness, metres, with nothing below it.
    Slab {
        /// Thickness of the slab, metres.
        #[schemars(range(max = 1.0e6), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        thickness: f64,
    },
}

/// Something in a scene that can be selected and highlighted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Target {
    /// A tower, counted from 1 as on screen.
    Tower(usize),
    /// The room.
    Room,
    /// The floor.
    Floor,
    /// A body, counted from 1 as on screen.
    Body(usize),
    /// The world volume (`world`): its terrain, buildings and slabs, as one source.
    World,
    /// One piece of the world volume (`world.pieces`), counted from 1 as on screen.
    WorldPiece(usize),
}

/// Why a spec was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecError(pub String);

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SpecError {}

impl Default for InstrumentSpec {
    /// The AION-10 preset.
    fn default() -> Self {
        Self {
            tower_height: defaults::TOWER_HEIGHT,
            ifo_separation: defaults::IFO_SEPARATION,
            half_sequence: defaults::HALF_SEQUENCE,
            launch_velocity: defaults::LAUNCH_VELOCITY,
            cycle: defaults::CYCLE,
            atom_mass: default_atom_mass(),
            gravity: default_gravity(),
            kicks: default_kicks(),
            launch_floor: default_launch_floor(),
            sign: SignSpec::default(),
        }
    }
}

impl InstrumentSpec {
    /// The instrument as the forward model takes it: this spec's geometry, atom, gravity, kick
    /// number, floor and sign, with the engine's constants and quadrature.
    #[must_use]
    pub fn instrument(&self) -> cav_core::forward::Instrument {
        cav_core::forward::Instrument {
            ifo_separation: self.ifo_separation,
            half_sequence: self.half_sequence,
            launch_velocity: self.launch_velocity,
            gravity: self.gravity,
            atom_mass: self.atom_mass,
            kicks: f64::from(self.kicks),
            floor: self.launch_floor,
            sign: match self.sign {
                SignSpec::LowerMinusUpper => cav_core::forward::Sign::LowerMinusUpper,
                SignSpec::UpperMinusLower => cav_core::forward::Sign::UpperMinusLower,
            },
            ..cav_core::forward::Instrument::aion10()
        }
    }
}

impl BodySpec {
    /// A point mass of `mass` kilograms at rest at `position` (`[x, y, z]`, east, north, up,
    /// metres, the world's frame).
    #[must_use]
    pub fn point(label: &str, mass: f64, position: [f64; 3]) -> Self {
        Self::moving(label, mass, Motion::Static { position })
    }

    /// A point mass of `mass` kilograms on a path, there for the whole timeline.
    #[must_use]
    pub fn moving(label: &str, mass: f64, motion: Motion) -> Self {
        Self {
            contact: None,
            label: label.to_owned(),
            mass,
            radius: 0.0,
            shape: None,
            motion,
            orientation: None,
            tree: None,
            rig: None,
            appears: None,
            vanishes: None,
            folder: None,
            channel: crate::channels::Channel::Target,
        }
    }

    /// A parametric tree body placed at `position` (`[x, y, z]`, metres) that expands into an
    /// articulated swaying [`RigSpec`].
    #[must_use]
    pub fn tree(label: &str, tree: crate::rig::TreeRigSpec, position: [f64; 3]) -> Self {
        let mass = tree.stem_mass_kg + tree.branch_mass_kg + tree.foliage_mass_kg;
        Self { tree: Some(Box::new(tree)), ..Self::moving(label, mass, Motion::Static { position }) }
    }

    /// Where the body is and how it is turned at `t` seconds on the scene's clock: its motion's
    /// position and its orientation's turn (TASK-S6-09). `gravity` is the site's, metres per
    /// second squared (only the pendulum and a live body use it). A body with no orientation is
    /// its motion's position, the same bits, with no turn. Every place that put a body by
    /// `motion.position` asks this (or [`crate::Poses`], which asks it for each body of a scene).
    #[must_use]
    pub fn pose(&self, t: impl Into<cav_core::time::Time>, gravity: f64) -> cav_core::Pose {
        self.pose_with_materials(&[], t, gravity)
    }

    /// [`Self::pose`] in `scene`: resolves `In` frames and spring-coupled live tracks when `self`
    /// is one of `scene.bodies` (or names a frame in `scene`), with `scene`'s custom materials and
    /// gravity.
    #[must_use]
    pub fn pose_in(&self, scene: &SceneSpec, t: impl Into<cav_core::time::Time>) -> cav_core::Pose {
        let t = t.into();
        if let Some(n) = scene.bodies.iter().position(|b| std::ptr::eq(b, self)) {
            return crate::Poses::of(scene, n).pose(n, t);
        }
        if !self.motion.frame_labels().is_empty()
            && let Some(n) = scene.bodies.iter().position(|b| b == self)
        {
            return crate::Poses::of(scene, n).pose(n, t);
        }
        self.pose_with_materials(&scene.materials, t, scene.array.instrument.gravity)
    }

    /// [`Self::pose`] given a scene's custom `materials` list (`&[]` when only library materials
    /// are used), so a live body of materials weighs its materials rather than `self.mass`.
    #[must_use]
    pub fn pose_with_materials(
        &self,
        materials: &[crate::materials::MaterialSpec],
        t: impl Into<cav_core::time::Time>,
        gravity: f64,
    ) -> cav_core::Pose {
        let t = t.into();
        // A live body takes its whole pose from its law (alone: a scene's `Poses` solves the
        // springs between live bodies).
        if let Some(live) = self.motion.as_live() {
            let s = live.solo_body(self, materials, t, gravity);
            return cav_core::Pose { position: s.position, rotation: s.rotation };
        }
        let anchor = cav_core::Vec3::from_array(self.motion.position(t, gravity));
        match &self.orientation {
            None => cav_core::Pose::at(anchor),
            Some(orientation) => orientation.pose_at(anchor, t),
        }
    }

    /// How fast the body's centre moves at `t`, metres per second, the world's frame: its
    /// motion's exact velocity ([`crate::Motion::velocity`]), or a live body's own with the body's
    /// mass (from its materials when [`Self::weighs_its_materials`]). (A `Spin` orientation's
    /// pivot, which moves the centre, is not read.)
    #[must_use]
    pub fn velocity(&self, t: impl Into<cav_core::time::Time>, gravity: f64) -> [f64; 3] {
        self.velocity_with_materials(&[], t, gravity)
    }

    /// [`Self::velocity`] given a scene's custom `materials` list.
    #[must_use]
    pub fn velocity_with_materials(
        &self,
        materials: &[crate::materials::MaterialSpec],
        t: impl Into<cav_core::time::Time>,
        gravity: f64,
    ) -> [f64; 3] {
        let t = t.into();
        match self.motion.as_live() {
            Some(live) => live.solo_body(self, materials, t, gravity).velocity.to_array(),
            None => self.motion.velocity(t, gravity),
        }
    }

    /// Where the body's centre is at `t` (metres, the world's frame): [`Self::pose`]'s position,
    /// as `[x, y, z]`.
    #[must_use]
    pub fn position(&self, t: impl Into<cav_core::time::Time>, gravity: f64) -> [f64; 3] {
        self.pose(t, gravity).position.to_array()
    }

    /// [`Self::position`] in `scene` (with `scene`'s custom materials and gravity).
    #[must_use]
    pub fn position_in(&self, scene: &SceneSpec, t: impl Into<cav_core::time::Time>) -> [f64; 3] {
        self.pose_in(scene, t).position.to_array()
    }

    /// A body of `mass` kilograms that is `shape`, voxelised, on `motion`, there for the whole
    /// timeline.
    #[must_use]
    pub fn shaped(label: &str, mass: f64, shape: crate::shape::ShapeSpec, motion: Motion) -> Self {
        Self { shape: Some(shape), ..Self::moving(label, mass, motion) }
    }

    /// When the body exists, `(from, until)`: from the first time up to the second, on the
    /// scene's clock; [`cav_core::time::Time::MIN`] and `MAX` where the spec gives no time.
    #[must_use]
    pub fn exists(&self) -> (cav_core::time::Time, cav_core::time::Time) {
        let from = self.appears.map_or(cav_core::time::Time::MIN, cav_core::time::Time::from_seconds);
        // A live body is thrown at an exact `Time` and `appears` holds that instant as `f64`
        // seconds, rounded: when the two are one rounding apart the body exists from the throw
        // itself, so that a spawn after many spans is not an ulp off its own start.
        let from = match (self.motion.as_live(), self.appears) {
            (Some(live), Some(appears))
                if (appears - live.at.seconds()).abs() <= live.at.seconds().abs() * f64::EPSILON =>
            {
                live.at
            }
            _ => from,
        };
        (from, self.vanishes.map_or(cav_core::time::Time::MAX, cav_core::time::Time::from_seconds))
    }

    /// Whether the body weighs its materials (a voxel body with a `material`) rather than its
    /// `mass` field.
    #[must_use]
    pub fn weighs_its_materials(&self) -> bool {
        self.rig.is_some() || self.tree.is_some() || self.shape.as_ref().is_some_and(|s| s.material.is_some())
    }

    /// What the body weighs in `scene`, kilograms: the one rule every consumer of a body's mass
    /// uses (the bundle's `source_mass`, the inspector). A body of materials weighs
    /// its densities times its volumes as voxelised (the tree's mass, which is what the forward
    /// model reads), or, read `Exact`, its density times its solid's exact volume; any other body
    /// weighs its `mass` field, exactly.
    ///
    /// This voxelises a body of materials, so where the tree is already made use
    /// [`Self::mass_with`].
    ///
    /// # Errors
    /// When a body of materials cannot be voxelised (a material not found, a mesh's file not
    /// there, too fine), in the voxeliser's words.
    pub fn mass_in(&self, scene: &SceneSpec) -> Result<f64, String> {
        self.mass_from(&scene.materials)
    }

    /// [`Self::mass_in`] given the scene's `materials` slice (`&[]` when only library materials
    /// are named).
    ///
    /// # Errors
    /// As [`Self::mass_in`].
    pub fn mass_from(&self, materials: &[crate::materials::MaterialSpec]) -> Result<f64, String> {
        if let Some(rig) = &self.rig {
            // A walker weighs its parts, summed in bone order: the same in every pose.
            return rig.mass(materials);
        }
        if let Some(tree) = &self.tree {
            return Ok(tree.stem_mass_kg + tree.branch_mass_kg + tree.foliage_mass_kg);
        }
        match &self.shape {
            // An `Exact` body of a material weighs its density times the solid's exact volume.
            Some(shape)
                if shape.material.is_some() && shape.representation == crate::Representation::Exact =>
            {
                let density = shape.materials(materials, "material")?.first().map_or(0.0, |m| m.density);
                Ok(density * shape.kind.analytic()?.measure())
            }
            Some(shape) if shape.material.is_some() => Ok(shape.tree(self.mass, materials)?.body().mass),
            _ => Ok(self.mass),
        }
    }

    /// [`Self::mass_in`] given the body's tree when it is already made (`None` for a point or a
    /// sphere, or a tree not made): the tree's mass for a body of materials, else the `mass`
    /// field. `None` when the body weighs its materials and no tree is given, or weighs its
    /// material read `Exact` (its tree is not its mass: ask [`Self::mass_in`]).
    #[must_use]
    pub fn mass_with(&self, tree: Option<&cav_core::voxel::VoxTree>) -> Option<f64> {
        let exact = self.shape.as_ref().is_some_and(|s| s.representation == crate::Representation::Exact);
        match (self.weighs_its_materials(), exact) {
            // Its tree is not what it weighs: `mass_in` makes the solid.
            (true, true) => None,
            (true, false) => tree.map(|t| t.body().mass),
            (false, _) => Some(self.mass),
        }
    }
}

impl Default for ArraySpec {
    /// Five AION-10 towers: one at the centre and four on a cross with 4 m arms. A default
    /// layout; there is no real one: this is a prospective study (George, 23 Nov 2026).
    fn default() -> Self {
        let towers = defaults::TOWER_POSITIONS
            .iter()
            .enumerate()
            .map(|(i, p)| TowerSpec::at(&format!("tower {}", i + 1), [p[0], p[1], 0.0]))
            .collect();
        Self {
            instrument: InstrumentSpec::default(),
            towers,
            schedule: ScheduleSpec::default(),
            noise: None,
            tower_noise: BTreeMap::new(),
            pieces: None,
        }
    }
}

impl SceneSpec {
    /// The default scene: the five towers of the default layout in their room.
    #[must_use]
    pub fn room() -> Self {
        Self {
            version: SPEC_VERSION,
            name: "room".into(),
            description: "Five towers in a room: a default layout; there is no real one: this is a prospective study. Nothing moves yet."
                .into(),
            duration: defaults::DURATION,
            array: ArraySpec::default(),
            room: Some(RoomSpec { origin: defaults::ROOM_ORIGIN, size: defaults::ROOM_SIZE }),
            floor: None,
            bodies: Vec::new(),
            world: None,
            materials: Vec::new(),
            folders: Vec::new(),
            injections: Vec::new(),
            events: Vec::new(),
            dynamics: None,
            look: crate::look::LookSpec::data(),
            wind: None,
            emitters: Vec::new(),
        }
    }

    /// Reads a spec from RON, refusing unknown fields and specs that make no sense.
    ///
    /// # Errors
    /// The parse error with its line and column, or the first failed check of [`Self::validate`].
    pub fn from_ron(text: &str) -> Result<Self, SpecError> {
        let mut spec: Self = ron::from_str(text).map_err(|e| SpecError(format!("scene spec (RON): {e}")))?;
        spec.reject_tree_with_rig()?;
        spec.expand_trees()?;
        spec.validate()?;
        Ok(spec)
    }

    /// Strips derived `rig` fields on bodies that originated from `tree` so saved RON/JSON stays
    /// compact and round-trips cleanly back through [`Self::from_ron`] / [`Self::from_json`].
    fn compact_for_serialisation(&self) -> std::borrow::Cow<'_, Self> {
        if !self.bodies.iter().any(|b| b.tree.is_some() && b.rig.is_some()) {
            return std::borrow::Cow::Borrowed(self);
        }
        let mut compact = self.clone();
        for body in &mut compact.bodies {
            if body.tree.is_some() {
                body.rig = None;
            }
        }
        std::borrow::Cow::Owned(compact)
    }

    /// The spec as RON, laid out for people to read.
    #[must_use]
    pub fn to_ron(&self) -> String {
        let pretty = ron::ser::PrettyConfig::new().struct_names(false);
        ron::ser::to_string_pretty(self.compact_for_serialisation().as_ref(), pretty)
            .expect("a scene spec always serialises")
    }

    /// Writes the scene to a `.ron` file, replacing what is there. The scene is checked first, and
    /// the text is written beside the file and moved into place, so a refusal or a failure half
    /// way leaves the file as it was. Comments in a file that is saved over are not kept.
    ///
    /// # Errors
    /// The first failed check of [`Self::validate`], or why the file could not be written.
    pub fn save(&self, path: &str) -> Result<(), SpecError> {
        self.validate()?;
        let failed = |e: std::io::Error| SpecError(format!("{path}: the scene was not saved: {e}"));
        let beside = format!("{path}.saving");
        std::fs::write(&beside, self.to_ron()).map_err(failed)?;
        std::fs::rename(&beside, path).map_err(|e| {
            let _ = std::fs::remove_file(&beside);
            failed(e)
        })
    }

    /// Reads a spec from JSON, refusing unknown fields and specs that make no sense.
    ///
    /// # Errors
    /// The parse error, or the first failed check of [`Self::validate`].
    pub fn from_json(text: &str) -> Result<Self, SpecError> {
        let mut spec: Self =
            serde_json::from_str(text).map_err(|e| SpecError(format!("scene spec (JSON): {e}")))?;
        spec.reject_tree_with_rig()?;
        spec.expand_trees()?;
        spec.validate()?;
        Ok(spec)
    }

    /// The spec as JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self.compact_for_serialisation().as_ref())
            .expect("a scene spec always serialises")
    }

    /// The JSON Schema of the scene spec (draft 2020-12), with every field's doc string.
    #[must_use]
    pub fn schema() -> serde_json::Value {
        Self::schema_ref().clone()
    }

    /// The same schema, made once and kept: it is derived from the types, so it cannot change
    /// while the program runs. Paths read it on every look-up.
    #[must_use]
    pub fn schema_ref() -> &'static serde_json::Value {
        static SCHEMA: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        SCHEMA.get_or_init(|| serde_json::to_value(schemars::schema_for!(Self)).expect("a schema is JSON"))
    }

    /// Checks that the spec describes something that can exist.
    ///
    /// # Errors
    /// The first check that fails, naming the field and its value.
    pub fn validate(&self) -> Result<(), SpecError> {
        let fail = |why: String| Err(SpecError(why));
        if self.version != SPEC_VERSION {
            return fail(format!(
                "version: {} is not supported; this build reads {SPEC_VERSION}",
                self.version
            ));
        }
        if self.name.trim().is_empty() {
            return fail("name: must not be empty".into());
        }
        short("name", &self.name, limits::LABEL)?;
        short("description", &self.description, limits::DESCRIPTION)?;
        positive("duration", self.duration, limits::DURATION)?;
        validate_instrument("array.instrument", &self.array.instrument)?;
        if self.array.towers.len() > limits::TOWERS {
            return fail(format!(
                "array.towers: {} towers is more than {}",
                self.array.towers.len(),
                limits::TOWERS
            ));
        }
        // Labels seen so far, for the check that no two are the same: a set, so that a thousand
        // towers are a thousand look-ups and not a million comparisons.
        let mut seen = std::collections::HashSet::with_capacity(self.array.towers.len());
        for (n, tower) in self.array.towers.iter().enumerate() {
            finite(&format!("array.towers[{n}].position"), &tower.position)?;
            if tower.label.trim().is_empty() {
                return fail(format!("array.towers[{n}].label: must not be empty"));
            }
            short(&format!("array.towers[{n}].label"), &tower.label, limits::LABEL)?;
            if !seen.insert(tower.label.as_str()) {
                return fail(format!("array.towers[{n}].label: `{}` is used twice", tower.label));
            }
            within(
                &format!("array.towers[{n}].timing.offset"),
                tower.timing.offset,
                (-limits::CYCLE, limits::CYCLE),
            )?;
            // A tower's own instrument is held to every rule the array's is, under its own path.
            if tower.instrument.is_some() {
                let at = format!("array.towers[{n}].instrument");
                let own = self.array.instrument_of(n);
                validate_instrument(&at, &own)?;
                self.validate_schedule_for(&at, &self.array.schedule_of(n), &own)?;
            }
        }
        if let Some(room) = &self.room {
            finite("room.origin", &room.origin)?;
            for (axis, &s) in room.size.iter().enumerate() {
                positive(&format!("room.size[{axis}]"), s, limits::ROOM_SIZE)?;
            }
        }
        if let Some(floor) = &self.floor {
            finite("floor.height", &[floor.height])?;
            positive("floor.density", floor.density, limits::DENSITY)?;
            if let FloorKind::Slab { thickness } = floor.kind {
                positive("floor.kind.Slab.thickness", thickness, limits::POSITION)?;
                // The density at the slab's bottom: matter never weighs less than nothing.
                if let Some(g) = floor.gradient {
                    finite("floor.gradient", &[g])?;
                    let bottom = floor.density + g * thickness;
                    if bottom < 0.0 {
                        return fail(format!(
                            "floor.gradient: {g} kg/m⁴ makes the density {bottom} kg/m³ at the slab's bottom: below 0"
                        ));
                    }
                }
            } else if let Some(g) = floor.gradient {
                finite("floor.gradient", &[g])?;
                if g < 0.0 {
                    return fail(format!(
                        "floor.gradient: {g} kg/m⁴ makes a half-space's density fall below 0 at depth"
                    ));
                }
            }
            // The floor is an analytic slab whose field is uniform above it and only there.
            if let Some(tower) = self.array.towers.iter().find(|t| t.position[2] < floor.height) {
                return fail(format!(
                    "floor.height: {} m is above the base of `{}` ({} m); the floor lies at or below every \
                     tower's base",
                    floor.height, tower.label, tower.position[2]
                ));
            }
        }
        if let Some(world) = &self.world {
            world.validate()?;
            // A base's closed form holds on and above its surface only.
            if let Some(base) = crate::world::base::Base::of(&world.base)
                && let Some(tower) = self
                    .array
                    .towers
                    .iter()
                    .find(|t| !base.stands_above(cav_core::Vec3::from_array(t.position)))
            {
                return Err(SpecError(format!(
                    "array.towers: `{}` at {:?} m stands below {}; every tower stands on or above the world's base",
                    tower.label,
                    tower.position,
                    base.surface_words()
                )));
            }
        }
        crate::materials::validate(&self.materials)?;
        self.validate_schedule()?;
        if self.bodies.len() > limits::BODIES {
            return fail(format!("bodies: {} bodies is more than {}", self.bodies.len(), limits::BODIES));
        }
        let mut seen = std::collections::HashSet::with_capacity(self.bodies.len());
        for (n, body) in self.bodies.iter().enumerate() {
            let at = format!("bodies[{n}]");
            if body.label.trim().is_empty() {
                return fail(format!("{at}.label: must not be empty"));
            }
            short(&format!("{at}.label"), &body.label, limits::LABEL)?;
            if !seen.insert(body.label.as_str()) {
                return fail(format!("{at}.label: `{}` is used twice", body.label));
            }
            if body.weighs_its_materials() {
                // Not read: the body weighs its materials. Any number in range is kept (an
                // import writes a placeholder), but not a NaN, which would not round-trip.
                within(&format!("{at}.mass"), body.mass, (0.0, limits::MASS))?;
            } else {
                positive(&format!("{at}.mass"), body.mass, limits::MASS)?;
            }
            within(&format!("{at}.radius"), body.radius, (0.0, limits::RADIUS))?;
            if let Some(tree) = &body.tree {
                if body.shape.is_some() || body.radius != 0.0 {
                    return fail(format!(
                        "{at}.tree: a tree spec expands into `rig`; leave `rig` and `shape` out and `radius` at 0"
                    ));
                }
                tree.validate().map_err(SpecError)?;
            }
            if let Some(rig) = &body.rig {
                if body.shape.is_some() || body.radius != 0.0 {
                    return fail(format!(
                        "{at}.rig: a walker's bones carry its parts; leave `shape` out and the radius at 0"
                    ));
                }
                rig.validate(&format!("{at}.rig"), &self.materials).map_err(SpecError)?;
            }
            if let Some(shape) = &body.shape {
                if body.radius != 0.0 {
                    return fail(format!(
                        "{at}.radius: {} m; a body with a shape is its shape, and its radius is 0",
                        body.radius
                    ));
                }
                shape.validate(&format!("{at}.shape")).map_err(SpecError)?;
                shape.materials(&self.materials, &format!("{at}.shape.material")).map_err(SpecError)?;
            }
            body.motion.validate_with(&format!("{at}.motion"), self.array.instrument.gravity).map_err(
                |why| {
                    // A tree's refusals name the body too: the path alone is an index that moves.
                    SpecError(if body.motion.is_plain() {
                        why
                    } else {
                        format!("{why} (body `{}`)", body.label)
                    })
                },
            )?;
            if body.motion.as_live().is_some() && body.orientation.is_some() {
                return fail(format!(
                    "{at}.orientation: a live body takes its whole pose from its law; set its turn in \
                     `motion.Live.state.orientation` and `spin`, and leave `orientation` out"
                ));
            }
            if let Some(orientation) = &body.orientation {
                orientation.validate(&format!("{at}.orientation")).map_err(SpecError)?;
            }
            for (name, time) in [("appears", body.appears), ("vanishes", body.vanishes)] {
                if let Some(time) = time {
                    within(&format!("{at}.{name}"), time, (-limits::DURATION, limits::DURATION))?;
                }
            }
            if let (Some(appears), Some(vanishes)) = (body.appears, body.vanishes)
                && vanishes <= appears
            {
                return fail(format!("{at}.vanishes: {vanishes} s is not later than `appears`, {appears} s"));
            }
        }
        if self.injections.len() > crate::channels::MAX_INJECTIONS {
            return fail(format!(
                "injections: {} injections is more than {}",
                self.injections.len(),
                crate::channels::MAX_INJECTIONS
            ));
        }
        for (n, injection) in self.injections.iter().enumerate() {
            injection.validate(&format!("injections[{n}]"), self.array.towers.len()).map_err(SpecError)?;
        }
        crate::live::validate_scene(self).map_err(SpecError)?;
        self.validate_dynamics()?;
        crate::noise::check(self).map_err(SpecError)?;
        // Rules last: they are checked against the bodies and towers above, and resolved, so that
        // an edit whose rule cannot be applied is refused where it is made, in words.
        crate::events::validate(self)?;
        // What only the whole scene can say: frames that name bodies, that do not go in a circle,
        // and sequences and repeats that meet with the frames in place (TASK-S6-10).
        if self.bodies.iter().any(|b| !b.motion.is_plain()) {
            let poses = crate::Poses::try_new(self).map_err(SpecError)?;
            poses.check(self.duration).map_err(SpecError)?;
        }
        self.look.validate_at("look").map_err(SpecError)?;
        if let Some(wind) = &self.wind {
            wind.validate("wind").map_err(SpecError)?;
        }
        crate::audio::validate_scene_emitters(&self.emitters, &self.bodies)?;
        crate::folders::validate(self)
    }

    fn reject_tree_with_rig(&self) -> Result<(), SpecError> {
        for (n, body) in self.bodies.iter().enumerate() {
            if body.tree.is_some() && body.rig.is_some() {
                return Err(SpecError(format!(
                    "bodies[{n}].tree: a tree spec expands into `rig`; leave `rig` and `shape` out and `radius` at 0"
                )));
            }
        }
        Ok(())
    }

    /// Expands every unexpanded `body.tree` ([`crate::rig::TreeRigSpec`]) into an articulated
    /// `body.rig` and merges any derived crown/branch materials into `self.materials`.
    ///
    /// Retains `body.tree` so [`Self::to_ron`] and [`Self::to_json`] can serialise the compact
    /// parametric spec rather than the expanded bone list.
    ///
    /// # Errors
    /// Returns [`SpecError`] if a body mixes `tree` with `shape`/`radius != 0`, or if
    /// [`crate::rig::TreeRigSpec::generate`] fails.
    pub fn expand_trees(&mut self) -> Result<(), SpecError> {
        if !self.bodies.iter().any(|b| b.tree.is_some() && b.rig.is_none()) {
            return Ok(());
        }
        let towers: Vec<[f64; 3]> = self.array.towers.iter().map(|t| t.position).collect();
        let gravity = self.array.instrument.gravity;
        for (n, body) in self.bodies.iter_mut().enumerate() {
            if body.rig.is_some() {
                continue;
            }
            let Some(mut tree) = body.tree.clone() else {
                continue;
            };
            if body.shape.is_some() || body.radius != 0.0 {
                return Err(SpecError(format!(
                    "bodies[{n}].tree: a tree spec expands into `rig`; leave `rig` and `shape` out and `radius` at 0"
                )));
            }
            if tree.tree_position == [0.0, 0.0, 0.0] {
                tree.tree_position = body.motion.position(cav_core::time::Time::ZERO, gravity);
            }
            let built = tree
                .generate(&self.materials, &towers)
                .map_err(|why| SpecError(format!("bodies[{n}].tree: {why}")))?;
            for mat in built.materials {
                if !self.materials.iter().any(|m| m.label == mat.label) {
                    self.materials.push(mat);
                }
            }
            body.rig = Some(Box::new(built.rig));
        }
        Ok(())
    }

    /// The scene with its rules written out ([`crate::events::resolve`]): this scene itself, with
    /// nothing copied, when it has no rules. What the read, the renderer and the bundle look at.
    ///
    /// # Errors
    /// What [`crate::events::resolve`] says.
    pub fn resolved(&self) -> Result<std::borrow::Cow<'_, Self>, String> {
        let has_unexpanded_trees = self.bodies.iter().any(|b| b.tree.is_some() && b.rig.is_none());
        if self.events.is_empty() && !has_unexpanded_trees {
            Ok(std::borrow::Cow::Borrowed(self))
        } else {
            let mut scene =
                if self.events.is_empty() { self.clone() } else { crate::events::resolve(self)?.scene };
            scene.expand_trees().map_err(|e| e.0)?;
            Ok(std::borrow::Cow::Owned(scene))
        }
    }

    /// The poses of the scene's bodies, compiled once ([`crate::Poses`]): ask this for every body
    /// in a loop.
    #[must_use]
    pub fn poses(&self) -> crate::Poses {
        crate::Poses::new(self)
    }

    /// Where body `n`'s centre is at `time` seconds, `[x, y, z]` metres, the world's frame:
    /// through the scene, so that a body in another body's frame (`In`) is placed by it. Builds
    /// the scene's poses each call; use [`Self::poses`] in a loop.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn body_position(&self, n: usize, time: impl Into<cav_core::time::Time>) -> [f64; 3] {
        crate::Poses::of(self, n).position(n, time).to_array()
    }

    /// The schedule's own checks: the array's, and then each tower's resolved one (a tower that
    /// overrides any part of it) under its own path.
    fn validate_schedule(&self) -> Result<(), SpecError> {
        validate_schedule_fields("array.schedule", &self.array.schedule)?;
        self.validate_schedule_for("array.schedule", &self.array.schedule, &self.array.instrument)?;
        for (n, tower) in self.array.towers.iter().enumerate() {
            let at = format!("array.towers[{n}].schedule");
            if tower.schedule.is_some() {
                let own = self.array.schedule_of(n);
                validate_schedule_fields(&at, &own)?;
            }
            // Whether the array's schedule or the tower's own, it must fly the tower's instrument
            // (an instrument override is checked against the array's schedule in `validate`).
            if tower.schedule.is_some() {
                self.validate_schedule_for(&at, &self.array.schedule_of(n), &self.array.instrument_of(n))?;
            }
        }
        crate::pieces::validate(self)
    }

    /// That `schedule` can fly an instrument `i`: no shot begun before the one before it
    /// has been read out. `owner` is where the schedule or instrument is (`array.schedule` for
    /// the array's, a tower's `instrument` or `schedule` for its own): a tower's refusal names
    /// the tower.
    pub(crate) fn validate_schedule_for(
        &self,
        owner: &str,
        schedule: &ScheduleSpec,
        i: &InstrumentSpec,
    ) -> Result<(), SpecError> {
        let fail = |why: String| Err(SpecError(why));
        let shortest = schedule.shortest_cycle(i.cycle);
        if shortest < 2.0 * i.half_sequence {
            // The field at fault: the alternate cycle if it is already shorter than a shot with
            // no jitter at all; the jitter only if it is the jitter
            // that takes an otherwise long enough cycle below a shot. For a tower of its own, the
            // tower's instrument is named, with the part of the schedule that cuts it short.
            let shot = 2.0 * i.half_sequence;
            let part = match schedule.alternate {
                Some(other) if other < shot => "alternate",
                _ => "jitter.delta",
            };
            let at = if owner.ends_with(".schedule") {
                format!("{owner}.{part}")
            } else {
                format!("{owner}.cycle: with array.schedule.{part},")
            };
            return fail(format!(
                "{at}: the shortest time between launches would be {shortest} s, less than a shot, 2T = {} s",
                2.0 * i.half_sequence
            ));
        }
        Ok(())
    }

    /// The box that holds everything the spec places: `(minimum corner, maximum corner)`, each
    /// `[x, y, z]` (east, north, up), metres, in the world's frame.
    #[must_use]
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut include = |p: [f64; 3]| {
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p[axis]);
                hi[axis] = hi[axis].max(p[axis]);
            }
        };
        for (n, tower) in self.array.towers.iter().enumerate() {
            let [x, y, z] = tower.position;
            include([x, y, z]);
            include([x, y, z + self.array.instrument_of(n).tower_height]);
        }
        if let Some(room) = &self.room {
            include(room.origin);
            include([
                room.origin[0] + room.size[0],
                room.origin[1] + room.size[1],
                room.origin[2] + room.size[2],
            ]);
        }
        // Each body where it is at nine times along the timeline: enough to hold a pass or an orbit.
        let poses = crate::Poses::new(self);
        for n in 0..self.bodies.len() {
            for step in 0..=8 {
                let time = self.duration * f64::from(step) / 8.0;
                include(poses.position(n, time).to_array());
            }
        }
        // A scene that places nothing (no towers, no room, no bodies) is a box about the origin,
        // a metre across, rather than an infinite one that no camera can frame.
        if lo.iter().zip(&hi).any(|(l, h)| l > h || l.is_nan() || h.is_nan()) {
            return ([-0.5; 3], [0.5; 3]);
        }
        (lo, hi)
    }

    /// The arms of each tower that rise above it, in words: a tower whose instrument flies its
    /// atoms higher than the tower is a warning, not a refusal (AICE's arms reach 108.9 m in its
    /// 100 m tower, a question with George).
    #[must_use]
    pub fn reach_warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (n, tower) in self.array.towers.iter().enumerate() {
            let own = self.array.instrument_of(n);
            let reach = own.instrument().reach();
            if reach > own.tower_height {
                out.push(format!(
                    "{}: the arms reach {reach:.3} m above the base, above the tower's {} m",
                    tower.label, own.tower_height
                ));
            }
        }
        out
    }
}

/// The checks of a schedule's own fields (`schedule` is the array's, or a tower's resolved one;
/// `at` is the path refusals name): every number in its range, the pattern, the windows (at most
/// 16 with `window`), and `start` before `end`.
pub(crate) fn validate_schedule_fields(at: &str, schedule: &ScheduleSpec) -> Result<(), SpecError> {
    let fail = |why: String| Err(SpecError(why));
    if let Some(other) = schedule.alternate {
        positive(&format!("{at}.alternate"), other, limits::CYCLE)?;
    }
    if let Some(jitter) = schedule.jitter {
        within(&format!("{at}.jitter.delta"), jitter.delta, (0.0, limits::CYCLE))?;
    }
    if let Some(gaps) = schedule.gaps
        && !(gaps.on >= 1 && gaps.on <= gaps.period && gaps.period <= 1_000_000)
    {
        return fail(format!(
            "{at}.gaps: {} shots on of every {} is not a pattern: from 1 to the period, and the period at most \
             1000000",
            gaps.on, gaps.period
        ));
    }
    let windows: Vec<&WindowSpec> = schedule.all_windows().collect();
    if windows.len() > limits::WINDOWS {
        return fail(format!(
            "{at}.windows: {} windows (with `window`) is more than {}",
            windows.len(),
            limits::WINDOWS
        ));
    }
    for (n, window) in windows.iter().enumerate() {
        let name = if n == 0 && schedule.window.is_some() {
            format!("{at}.window")
        } else {
            format!("{at}.windows[{}]", n - usize::from(schedule.window.is_some()))
        };
        positive(&format!("{name}.period"), window.period, limits::WINDOW)?;
        positive(&format!("{name}.length"), window.length, limits::WINDOW)?;
        if window.length > window.period {
            return fail(format!(
                "{name}.length: {} s must be at most the period, {} s",
                window.length, window.period
            ));
        }
        if !(window.start >= 0.0 && window.start < window.period) {
            return fail(format!(
                "{name}.start: {} s must be at least 0 and less than the period, {} s",
                window.start, window.period
            ));
        }
    }
    within(&format!("{at}.loss"), schedule.loss, (0.0, 0.99))?;
    if schedule.seed > (1 << 53) {
        return fail(format!("{at}.seed: {} is more than 2^53 = 9007199254740992", schedule.seed));
    }
    within(&format!("{at}.start"), schedule.start, (0.0, limits::DURATION))?;
    if let Some(end) = schedule.end {
        positive(&format!("{at}.end"), end, limits::DURATION)?;
        if end <= schedule.start {
            return fail(format!("{at}.end: {end} s is not later than `start`, {} s", schedule.start));
        }
    }
    if let Some(count) = schedule.count
        && count > limits::SHOTS_MOST
    {
        return fail(format!("{at}.count: {count} shots is more than {}", limits::SHOTS_MOST));
    }
    Ok(())
}

/// The checks every instrument passes, the array's and each tower's resolved one; `at` is the
/// path refusals name (`array.instrument`, or `array.towers[n].instrument`).
fn validate_instrument(at: &str, i: &InstrumentSpec) -> Result<(), SpecError> {
    let fail = |why: String| Err(SpecError(why));
    positive(&format!("{at}.tower_height"), i.tower_height, limits::TOWER_HEIGHT)?;
    positive(&format!("{at}.ifo_separation"), i.ifo_separation, limits::TOWER_HEIGHT)?;
    positive(&format!("{at}.half_sequence"), i.half_sequence, limits::HALF_SEQUENCE_MAX)?;
    positive(&format!("{at}.launch_velocity"), i.launch_velocity, limits::LAUNCH_VELOCITY)?;
    positive(&format!("{at}.cycle"), i.cycle, limits::CYCLE)?;
    if i.ifo_separation >= i.tower_height {
        return fail(format!(
            "{at}.ifo_separation: {} m does not fit in a tower of {} m",
            i.ifo_separation, i.tower_height
        ));
    }
    if 2.0 * i.half_sequence > i.cycle {
        return fail(format!(
            "{at}.cycle: {} s is shorter than a shot, 2T = {} s",
            i.cycle,
            2.0 * i.half_sequence
        ));
    }
    if i.half_sequence < limits::HALF_SEQUENCE_MIN {
        return fail(format!(
            "{at}.half_sequence: {} s is shorter than {} s",
            i.half_sequence,
            limits::HALF_SEQUENCE_MIN
        ));
    }
    within(&format!("{at}.atom_mass"), i.atom_mass, limits::ATOM_MASS)?;
    within(&format!("{at}.gravity"), i.gravity, limits::GRAVITY)?;
    if !(limits::KICKS.0..=limits::KICKS.1).contains(&i.kicks) {
        return Err(SpecError(format!(
            "{at}.kicks: {} must be a whole number at least {} and at most {}",
            i.kicks,
            limits::KICKS.0,
            limits::KICKS.1
        )));
    }
    Ok(())
}

/// Text in a spec has a length: a label of a gigabyte is a valid string and not a valid label.
pub(crate) fn short(path: &str, text: &str, most: usize) -> Result<(), SpecError> {
    let length = text.chars().count();
    if length <= most {
        Ok(())
    } else {
        Err(SpecError(format!("{path}: {length} characters is longer than {most}")))
    }
}

pub(crate) fn positive(path: &str, value: f64, most: f64) -> Result<(), SpecError> {
    if value.is_finite() && value > 0.0 && value <= most {
        Ok(())
    } else {
        Err(SpecError(format!("{path}: {value} must be a positive number, at most {most}")))
    }
}

pub(crate) fn within(path: &str, value: f64, (least, most): (f64, f64)) -> Result<(), SpecError> {
    if value.is_finite() && value >= least && value <= most {
        Ok(())
    } else {
        Err(SpecError(format!("{path}: {value} must be at least {least} and at most {most}")))
    }
}

pub(crate) fn finite(path: &str, values: &[f64]) -> Result<(), SpecError> {
    match values.iter().find(|v| !(v.is_finite() && v.abs() <= limits::POSITION)) {
        None => Ok(()),
        Some(v) => Err(SpecError(format!("{path}: {v} must be within ±{} m", limits::POSITION))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A spec whose numbers have no short decimal form, to make a lossy round trip visible.
    fn awkward() -> SceneSpec {
        let mut spec = SceneSpec::room();
        spec.duration = 0.1 + 0.2; // 0.30000000000000004
        spec.array.towers[1].position = [std::f64::consts::PI, -1.0 / 3.0, 5e-324];
        spec.array.instrument.launch_velocity = 3.86 * (1.0 + f64::EPSILON);
        spec.floor = Some(FloorSpec {
            friction: None,
            restitution: None,
            height: -1e-17,
            kind: FloorKind::Slab { thickness: 0.7 },
            density: 2.4e3,
            gradient: None,
        });
        spec.room = Some(RoomSpec {
            origin: [-5.0, -5.0, 0.0],
            size: [9_999.999_999_999_9, 10.0, 2.999_999_999_999_999_6],
        });
        spec
    }

    /// Library scenes added after the hash's anchor commit (the one before folders): they had no
    /// bytes then to be held to, so the hash leaves them out. Each must still write no folder
    /// (the loop over the whole library in `folders_save_and_cost_nothing_unused`).
    /// `town-colour` (TASK-S21-05) is one, as is `thin3d` (TASK-S25-62): a new scene has no pre-folders bytes, so a value for it cannot
    /// come from the old code (2d8add9 has no such scene); it is kept out of the hash, and held to
    /// "writes no folder" by the loop, rather than given a value taken from the code under test.
    const ADDED_SINCE_THE_ANCHOR: [&str; 15] = [
        "exact-solids",
        "cut-cells",
        "plane",
        "planet",
        "thin3d",
        "town-colour",
        "alpine-valley",
        "aegean-village",
        "tree-arboretum",
        "sway-garden",
        "lighting-plaza",
        "weather-observatory",
        "lod-canyon",
        "acoustics-courtyard",
        "physics-sandbox",
    ];

    /// FNV-1a of every library scene's RON and JSON, as this build writes them, but those in
    /// [`ADDED_SINCE_THE_ANCHOR`].
    fn library_bytes_hash() -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for scene in crate::LIBRARY.iter().filter(|s| !ADDED_SINCE_THE_ANCHOR.contains(&s.name)) {
            let spec = crate::load(scene.name).unwrap();
            for byte in spec.to_ron().bytes().chain(spec.to_json().bytes()) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        hash
    }

    #[test]
    fn folders_save_and_cost_nothing_unused() {
        use crate::folders::{FolderEdit, FolderGroup, FolderItem, FolderSpec};
        // F1 (`docs/slices/S20.md` §4). Criterion, written before measuring: a scene with nested
        // folders round-trips RON and JSON to an equal scene; a scene without them serialises to
        // the bytes it did before folders existed (the hash below was taken of every library
        // scene's RON and JSON on the commit before the fields were added, and is not to be
        // regenerated); folders change no bit of what a tower reads. Control: a member of an
        // unknown folder is refused in words, on the way in from a file too.
        // S5 (TASK-S5-12) changed three library scenes' content on purpose, nothing about folders:
        // `world-box`'s `read.radius` took the walk's default (the bubble, 0), `town`'s read
        // tolerance went from 1e-3 to 1e-2 and its description and `stress-1e10`'s say what the
        // whole-world read does. So the bytes moved from 0xd80e_19ec_a98d_7fc8 (S20's, held to the
        // commit before folders) to this value. It is anchored to the code before folders, not to
        // this code: on 2d8add9 (the commit before TASK-S20-07) with only those three scene files
        // changed to S5's, the same hash gives 0x4008_1bb9_1070_44c6, and with them as they were
        // there 0xd80e_19ec_a98d_7fc8 (the control). A change to a scene's content takes a new value
        // the same way: from the old code with the new scene files, never from the code under test.
        assert_eq!(library_bytes_hash(), 0x4008_1bb9_1070_44c6, "a scene without folders changed its bytes");
        for scene in crate::LIBRARY {
            let spec = crate::load(scene.name).unwrap();
            let (ron, json) = (spec.to_ron(), spec.to_json());
            assert!(!ron.contains("folder") && !json.contains("folder"), "{}", scene.name);
        }
        // Nested folders in both groups, with a body and a tower in them.
        let plain = crate::dev::oscillator_zoo();
        let mut spec = plain.clone();
        let edits = [
            FolderEdit::New { name: "rig".into(), within: None },
            FolderEdit::New { name: "inner".into(), within: Some("rig".into()) },
            FolderEdit::New { name: "north".into(), within: Some("array".into()) },
            FolderEdit::Move { items: vec![FolderItem::Body(1)], to: Some("inner".into()) },
            FolderEdit::Move { items: vec![FolderItem::Body(2)], to: Some("rig".into()) },
            FolderEdit::Move { items: vec![FolderItem::Tower(1)], to: Some("north".into()) },
        ];
        for edit in &edits {
            spec = spec.folder_edit(edit).unwrap();
        }
        assert_eq!(spec.folders.len(), 3);
        assert_eq!(
            spec.folders[1],
            FolderSpec { label: "inner".into(), group: FolderGroup::Bodies, parent: Some("rig".into()) }
        );
        assert_eq!(SceneSpec::from_ron(&spec.to_ron()).unwrap(), spec, "RON");
        assert_eq!(SceneSpec::from_json(&spec.to_json()).unwrap(), spec, "JSON");
        assert_ne!(spec.to_ron(), plain.to_ron(), "control: folders in use are written");
        // The schema documents each field, and an edit of one invalidates nothing.
        let schema = SceneSpec::schema();
        for site in [
            &schema["properties"]["folders"],
            &schema["$defs"]["BodySpec"]["properties"]["folder"],
            &schema["$defs"]["TowerSpec"]["properties"]["folder"],
        ] {
            assert!(site["description"].as_str().is_some_and(|d| d.contains("folder")), "{site}");
            assert_eq!(site["x-stage"], "nothing", "{site}");
        }
        for field in ["label", "group", "parent"] {
            let site = &schema["$defs"]["FolderSpec"]["properties"][field];
            assert!(site["description"].as_str().is_some_and(|d| !d.is_empty()), "{field}");
        }
        assert_eq!(crate::paths::diff(&plain, &spec), crate::paths::Stage::Nothing);
        // The read ignores folders: every tower's every shot, bit for bit.
        let bits = |spec: &SceneSpec| -> Vec<u64> {
            let signal = crate::read::signal(spec).unwrap();
            signal.lower.iter().chain(&signal.upper).chain(&signal.gradiometer).map(|v| v.to_bits()).collect()
        };
        let (with, without) = (bits(&spec), bits(&plain));
        assert!(with.len() >= 30, "{} values compared", with.len());
        assert_eq!(with, without, "folders changed what a tower reads");
        let mut heavier = spec.clone();
        heavier.bodies[0].mass *= 2.0;
        assert_ne!(bits(&heavier), with, "control: the comparison sees a change of mass");
        // Control: a member of an unknown folder is refused in words, from a file too.
        let mut stray = spec.clone();
        stray.bodies[2].folder = Some("attic".into());
        let why = stray.validate().unwrap_err().0;
        assert_eq!(why, "bodies[2].folder: `attic` is not a folder of this scene");
        assert!(SceneSpec::from_ron(&stray.to_ron()).unwrap_err().0.contains("`attic` is not a folder"));
        let mut crossed = spec.clone();
        crossed.array.towers[1].folder = Some("rig".into());
        let why = crossed.validate().unwrap_err().0;
        assert!(why.starts_with("array.towers[1].folder: `rig` is a folder of the Bodies"), "{why}");
    }

    #[test]
    fn spec_round_trips_through_ron_and_json() {
        for spec in [SceneSpec::room(), awkward()] {
            // `PartialEq` on f64 is bitwise here apart from ±0 and NaN, which `validate` and the
            // values above exclude, so equality is the bit-for-bit claim.
            assert_eq!(SceneSpec::from_ron(&spec.to_ron()).unwrap(), spec, "RON: {}", spec.name);
            assert_eq!(SceneSpec::from_json(&spec.to_json()).unwrap(), spec, "JSON: {}", spec.name);
        }
        // Control arm: a change of one unit in the last place survives the trip, so the equality
        // above is not blind to small differences.
        let spec = awkward();
        let mut nudged = spec.clone();
        nudged.duration = f64::from_bits(spec.duration.to_bits() + 1);
        assert_ne!(SceneSpec::from_ron(&nudged.to_ron()).unwrap(), spec);
        assert_ne!(SceneSpec::from_json(&nudged.to_json()).unwrap(), spec);
        assert_eq!(
            SceneSpec::from_ron(&nudged.to_ron()).unwrap().duration.to_bits(),
            nudged.duration.to_bits()
        );
    }

    #[test]
    fn bodies_round_trip_and_are_validated() {
        use crate::dev;
        // Every kind of motion, a sphere and a body that comes and goes, through both forms.
        let mut spec = dev::oscillator_zoo();
        spec.bodies.extend(dev::pass().bodies);
        spec.bodies.extend(dev::flash().bodies);
        spec.bodies[5].label = "flash".into();
        spec.bodies[5].radius = 1.0 / 3.0;
        spec.array.instrument.sign = SignSpec::UpperMinusLower;
        spec.array.instrument.launch_floor = false;
        assert_eq!(spec.validate(), Ok(()));
        assert_eq!(SceneSpec::from_ron(&spec.to_ron()).unwrap(), spec);
        assert_eq!(SceneSpec::from_json(&spec.to_json()).unwrap(), spec);
        // A file from S0, with no bodies and no word about the atom, loads with George's defaults.
        let old = SceneSpec::room()
            .to_ron()
            .lines()
            .filter(|l| {
                !["atom_mass", "gravity", "kicks", "launch_floor", "sign", "bodies"]
                    .iter()
                    .any(|f| l.contains(f))
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!old.contains("bodies") && !old.contains("atom_mass") && !old.contains("kicks"));
        let loaded = SceneSpec::from_ron(&old).unwrap();
        assert_eq!(loaded, SceneSpec::room());
        assert_eq!(loaded.array.instrument.atom_mass, cav_core::constants::SR87_MASS);
        assert_eq!(loaded.array.instrument.kicks, 1000);
        assert!(loaded.array.instrument.launch_floor && loaded.bodies.is_empty());
        // Refusals name the field.
        type Break = fn(&mut SceneSpec);
        let cases: [(&str, Break); 10] = [
            ("array.instrument.kicks", |s| s.array.instrument.kicks = 0),
            ("bodies[1].label", |s| s.bodies[1].label = "linear".into()),
            ("bodies[0].label", |s| s.bodies[0].label = " ".into()),
            ("bodies[0].mass", |s| s.bodies[0].mass = 0.0),
            ("bodies[2].radius", |s| s.bodies[2].radius = -0.1),
            ("bodies[5].vanishes", |s| s.bodies[5].vanishes = Some(4.5)),
            ("bodies[5].appears", |s| s.bodies[5].appears = Some(f64::NAN)),
            ("bodies[0].motion.Linear.frequency", |s| {
                if let Motion::Linear { frequency, .. } = &mut s.bodies[0].motion {
                    *frequency = 1e9;
                }
            }),
            ("array.instrument.atom_mass", |s| s.array.instrument.atom_mass = 1.0),
            ("floor.height", |s| {
                s.floor = Some(FloorSpec {
                    friction: None,
                    restitution: None,
                    height: 0.5,
                    kind: FloorKind::HalfSpace,
                    density: 2400.0,
                    gradient: None,
                });
            }),
        ];
        for (field, break_it) in cases {
            let mut broken = spec.clone();
            break_it(&mut broken);
            let why = broken.validate().expect_err(field).0;
            assert!(why.starts_with(field), "`{why}` should name `{field}`");
        }
        // The schema describes a body and the atom.
        let schema = SceneSpec::schema().to_string();
        for name in
            ["bodies", "BodySpec", "Motion", "Pendulum", "atom_mass", "kicks", "launch_floor", "SignSpec"]
        {
            assert!(schema.contains(&format!("\"{name}\"")), "the schema does not mention `{name}`");
        }
        // The bounds hold a body's path: the pass ends 15 m up, well above the towers.
        assert_eq!(dev::pass().bounds().1[2], 15.0);
    }

    #[test]
    fn the_kick_number_is_a_whole_number() {
        // George, 24 Nov 2026: n is a positive integer. A fraction is refused, never rounded,
        // from a file (RON or JSON) and from an edit by path, naming the field.
        let spec = SceneSpec::room();
        let ron = spec.to_ron();
        assert!(ron.contains("kicks: 1000,"), "written as a whole number");
        for (written, accepted) in
            [("1000", true), ("1000.0", true), ("1000.5", false), ("0.5", false), ("0", false), ("-3", false)]
        {
            let text = ron.replace("kicks: 1000,", &format!("kicks: {written},"));
            let loaded = SceneSpec::from_ron(&text);
            assert_eq!(loaded.is_ok(), accepted, "RON kicks: {written}: {loaded:?}");
            if let Err(why) = loaded {
                assert!(why.0.contains("kicks"), "{written}: {why}");
            }
            let json = spec.to_json().replace("\"kicks\": 1000,", &format!("\"kicks\": {written},"));
            assert_eq!(SceneSpec::from_json(&json).is_ok(), accepted, "JSON kicks: {written}");
        }
        assert_eq!(SceneSpec::from_ron(&ron.replace("kicks: 1000,", "kicks: 1000.0,")).unwrap(), spec);
        let why = SceneSpec::from_ron(&ron.replace("kicks: 1000,", "kicks: 1000.5,")).unwrap_err().0;
        assert!(why.contains("not a whole number") && why.contains("never rounded"), "{why}");
        // By path, as the console, `cav set`, MCP and the editors set it.
        let why = spec.edited("array.instrument.kicks", &serde_json::json!(1000.5)).unwrap_err();
        assert!(why.contains("array.instrument.kicks") && why.contains("whole number"), "{why}");
        let why = spec.edited("array.instrument.kicks", &serde_json::json!(0)).unwrap_err();
        assert!(why.starts_with("array.instrument.kicks:"), "{why}");
        // A tower's own kick number is a whole number too.
        let why =
            spec.edited("array.towers[1].instrument", &serde_json::json!({ "kicks": 1000.5 })).unwrap_err();
        assert!(why.contains("whole number"), "{why}");
        let why = spec.edited("array.towers[1].instrument", &serde_json::json!({ "kicks": 0 })).unwrap_err();
        assert!(why.starts_with("array.towers[1].instrument.kicks:"), "{why}");
        let (towered, _) =
            spec.edited("array.towers[1].instrument", &serde_json::json!({ "kicks": 1200 })).unwrap();
        assert_eq!(towered.array.instrument_of(1).kicks, 1200);
        // Control: a whole number in range is taken, as itself.
        let (edited, before) = spec.edited("array.instrument.kicks", &serde_json::json!(4000)).unwrap();
        assert_eq!((edited.array.instrument.kicks, before), (4000, serde_json::json!(1000)));
        // The schema says integer, with the range `validate` holds it to.
        let field = field_schema(&SceneSpec::schema(), &["InstrumentSpec", "kicks"]);
        assert_eq!(field["type"], "integer", "{field}");
        assert_eq!(
            (field["minimum"].as_u64(), field["maximum"].as_u64()),
            (Some(1), Some(100_000)),
            "{field}"
        );
    }

    #[test]
    fn the_spec_gives_the_forward_model_its_instrument() {
        use cav_core::forward::{Instrument, Sign};
        // The default spec is the engine's default instrument: George's answers.
        assert_eq!(InstrumentSpec::default().instrument(), Instrument::aion10());
        let spec = InstrumentSpec {
            ifo_separation: 70.0,
            half_sequence: 2.5,
            launch_velocity: 21.0,
            atom_mass: 1.46e-25,
            gravity: 9.8,
            kicks: 2000,
            launch_floor: false,
            sign: SignSpec::UpperMinusLower,
            ..InstrumentSpec::default()
        };
        let instrument = spec.instrument();
        assert_eq!(
            (instrument.ifo_separation, instrument.half_sequence, instrument.launch_velocity),
            (70.0, 2.5, 21.0)
        );
        assert_eq!((instrument.atom_mass, instrument.gravity, instrument.floor), (1.46e-25, 9.8, false));
        // The kick number reaches the one place the kick's velocity is made, which is linear in
        // it: twice the photons, exactly twice the velocity.
        assert_eq!(instrument.kicks, 2000.0);
        let thousand = InstrumentSpec { kicks: 1000, ..spec.clone() }.instrument();
        assert_eq!(instrument.kick_velocity(), 2.0 * thousand.kick_velocity());
        assert_eq!(f64::from(InstrumentSpec::default().kicks), cav_core::constants::LMT_KICKS);
        assert_eq!(instrument.sign, Sign::UpperMinusLower);
        // Control: what the spec does not set is the engine's, not changed on the way.
        assert_eq!(instrument.hbar, Instrument::aion10().hbar);
        assert_eq!(instrument.quadrature, Instrument::aion10().quadrature);
    }

    #[test]
    fn unknown_fields_are_refused() {
        let good = SceneSpec::room().to_ron();
        assert!(SceneSpec::from_ron(&good).is_ok());
        // A misspelt or stale field must not be dropped in silence.
        let extra = good.replacen("duration:", "colour: \"red\",\n    duration:", 1);
        assert_ne!(extra, good);
        let why = SceneSpec::from_ron(&extra).unwrap_err().0;
        assert!(why.contains("colour"), "{why}");
        let nested = good.replacen("cycle:", "cadence: 2.0,\n            cycle:", 1);
        assert_ne!(nested, good);
        assert!(SceneSpec::from_ron(&nested).unwrap_err().0.contains("cadence"));
        let json = SceneSpec::room().to_json().replacen("\"duration\"", "\"extra\": 1, \"duration\"", 1);
        assert!(SceneSpec::from_json(&json).unwrap_err().0.contains("extra"));
    }

    #[test]
    fn invalid_specs_are_refused_with_the_reason() {
        type Break = fn(&mut SceneSpec);
        let cases: [(&str, Break); 10] = [
            ("version", |s| s.version = 2),
            ("name", |s| s.name = "  ".into()),
            ("duration", |s| s.duration = 0.0),
            ("array.towers[1].instrument.cycle", |s| {
                s.array.towers[1].instrument =
                    Some(InstrumentOverride { cycle: Some(1.0), ..InstrumentOverride::default() });
            }),
            ("array.towers[1].label", |s| s.array.towers[1].label = "tower 1".into()),
            ("array.towers[2].position", |s| s.array.towers[2].position[1] = f64::NAN),
            ("array.instrument.ifo_separation", |s| s.array.instrument.ifo_separation = 10.1),
            ("array.instrument.cycle", |s| s.array.instrument.cycle = 1.45),
            ("room.size[2]", |s| s.room.as_mut().unwrap().size[2] = -3.0),
            ("floor.density", |s| s.floor.as_mut().unwrap().density = f64::INFINITY),
        ];
        let mut base = SceneSpec::room();
        base.floor = Some(FloorSpec {
            friction: None,
            restitution: None,
            height: 0.0,
            kind: FloorKind::HalfSpace,
            density: 2400.0,
            gradient: None,
        });
        assert_eq!(base.validate(), Ok(()), "the control: the unbroken spec is valid");
        for (field, break_it) in cases {
            let mut spec = base.clone();
            break_it(&mut spec);
            let why = spec.validate().expect_err(field).0;
            assert!(why.starts_with(field), "`{why}` should name `{field}`");
            // The same refusal reaches a file on the way in.
            assert!(SceneSpec::from_json(&spec.to_json()).is_err());
        }
    }

    #[test]
    fn schema_names_every_field_with_its_description() {
        let schema = SceneSpec::schema();
        let text = schema.to_string();
        // Every field of every struct, by reading the serialised default scene.
        fn fields(value: &serde_json::Value, out: &mut Vec<String>) {
            match value {
                serde_json::Value::Object(map) => {
                    for (key, v) in map {
                        out.push(key.clone());
                        fields(v, out);
                    }
                }
                serde_json::Value::Array(items) => items.iter().for_each(|v| fields(v, out)),
                _ => {}
            }
        }
        let mut names = Vec::new();
        let mut spec = SceneSpec::room();
        spec.floor = Some(FloorSpec {
            friction: None,
            restitution: None,
            height: 0.0,
            kind: FloorKind::Slab { thickness: 1.0 },
            density: 1.0,
            gradient: None,
        });
        fields(&serde_json::to_value(&spec).unwrap(), &mut names);
        names.sort();
        names.dedup();
        assert!(names.len() >= 22, "the walk found the nested fields: {names:?}");
        for name in &names {
            assert!(text.contains(&format!("\"{name}\"")), "the schema does not mention `{name}`");
        }
        // Doc strings become descriptions.
        let duration = &schema["properties"]["duration"];
        assert_eq!(duration["description"], "Length of the timeline, seconds.");
        assert_eq!(duration["type"], "number");
        let required: Vec<&str> =
            schema["required"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        assert!(required.contains(&"array") && required.contains(&"version"));
        // Control: a name that is not a field is not in the schema.
        assert!(!text.contains("\"cadence\""));
    }

    #[test]
    fn bounds_hold_the_towers_and_the_room() {
        let (lo, hi) = SceneSpec::room().bounds();
        assert_eq!(lo, [-5.0, -5.0, 0.0]);
        assert_eq!(hi, [5.0, 5.0, 10.1]);
        // Control: without the room the box shrinks to the towers.
        let (lo, hi) = SceneSpec { room: None, ..SceneSpec::room() }.bounds();
        assert_eq!(lo, [-4.0, -4.0, 0.0]);
        assert_eq!(hi, [4.0, 4.0, 10.1]);
    }

    /// How many numbers of `spec` come back with different bits from `trip`.
    fn changed_numbers(spec: &SceneSpec, back: &SceneSpec) -> f64 {
        fn numbers(value: &serde_json::Value, out: &mut Vec<u64>) {
            match value {
                serde_json::Value::Number(n) => out.push(n.as_f64().map_or(u64::MAX, f64::to_bits)),
                serde_json::Value::Array(items) => items.iter().for_each(|v| numbers(v, out)),
                serde_json::Value::Object(map) => map.values().for_each(|v| numbers(v, out)),
                _ => {}
            }
        }
        let (mut before, mut after) = (Vec::new(), Vec::new());
        numbers(&serde_json::to_value(spec).unwrap(), &mut before);
        numbers(&serde_json::to_value(back).unwrap(), &mut after);
        assert!(before.len() >= 25, "the awkward spec has {} numbers", before.len());
        if before.len() != after.len() {
            return f64::INFINITY;
        }
        before.iter().zip(&after).filter(|(a, b)| a != b).count() as f64
    }

    cav_validate::case! {
        test: validation_spec_ron_round_trip,
        name: "spec.ron_round_trip",
        subsystem: "spec",
        slice: "S0",
        reference: Exact,
        against: "a spec of awkward numbers written to RON and read back; numbers whose bits differ",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let spec = awkward();
            cav_validate::Measured::Error(changed_numbers(&spec, &SceneSpec::from_ron(&spec.to_ron()).unwrap()))
        },
    }

    cav_validate::case! {
        test: validation_spec_json_round_trip,
        name: "spec.json_round_trip",
        subsystem: "spec",
        slice: "S0",
        reference: Exact,
        against: "a spec of awkward numbers written to JSON and read back; numbers whose bits differ",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let spec = awkward();
            cav_validate::Measured::Error(changed_numbers(&spec, &SceneSpec::from_json(&spec.to_json()).unwrap()))
        },
    }

    #[test]
    fn the_round_trip_measure_sees_one_changed_number() {
        // The control arm of the two cases above: nudge one number by one unit in the last place.
        let spec = awkward();
        let mut nudged = spec.clone();
        nudged.duration = f64::from_bits(spec.duration.to_bits() + 1);
        assert_eq!(changed_numbers(&spec, &nudged), 1.0);
        assert_eq!(changed_numbers(&spec, &spec), 0.0);
    }

    cav_validate::case! {
        test: validation_array_geometry_matches_the_v2_recording,
        name: "array.geometry_vs_v2_recording",
        subsystem: "array",
        slice: "S0",
        reference: Recording,
        against: "tower x, y and base z, the room and 2T of docs/viewer-mockup/replay.json (the v2 recording); largest difference",
        unit: Metres,
        tolerance: 0.0,
        measure: {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/viewer-mockup/replay.json");
            let recording: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            let number = |v: &serde_json::Value| v.as_f64().expect("a number");
            let scene = SceneSpec::room();
            let mut worst = 0f64;
            let towers = recording["towers"].as_array().expect("towers");
            assert_eq!(towers.len(), scene.array.towers.len(), "the recording has five towers");
            for (recorded, tower) in towers.iter().zip(&scene.array.towers) {
                for axis in 0..2 {
                    worst = worst.max((number(&recorded[axis]) - tower.position[axis]).abs());
                }
            }
            // The recording's air grid is the room: origin, and cells × pitch along each axis.
            let room = scene.room.as_ref().expect("the default scene has a room");
            let grid = &recording["grid"];
            for axis in 0..3 {
                worst = worst.max((number(&grid["origin"][axis]) - room.origin[axis]).abs());
                worst = worst.max((number(&grid["n"][axis]) * number(&grid["h"]) - room.size[axis]).abs());
            }
            // The towers stand on the recording's floor: their base is at the grid's lowest z. (The
            // recording has no tower height; `instrument_defaults_are_the_aion_10_preset` pins that.)
            for tower in &scene.array.towers {
                worst = worst.max((number(&grid["origin"][2]) - tower.position[2]).abs());
            }
            // And the flight is the recording's: 2T.
            worst = worst.max((number(&recording["two_t"]) - 2.0 * scene.array.instrument.half_sequence).abs());
            cav_validate::Measured::Error(worst)
        },
    }

    #[test]
    fn specs_outside_the_stated_ranges_are_refused() {
        type Break = fn(&mut SceneSpec);
        // The first three are the specs that hung the renderer or exhausted memory before the
        // ranges existed (S0 review, finding 1).
        let cases: [(&str, Break); 18] = [
            ("name", |s| s.name = "n".repeat(limits::LABEL + 1)),
            ("description", |s| s.description = "d".repeat(limits::DESCRIPTION + 1)),
            ("array.towers[2].label", |s| s.array.towers[2].label = "t".repeat(limits::LABEL + 1)),
            ("bodies[0].label", |s| s.bodies[0].label = "b".repeat(limits::LABEL + 1)),
            ("room.origin", |s| s.room.as_mut().unwrap().origin[0] = 1e17),
            ("room.size[0]", |s| s.room.as_mut().unwrap().size[0] = 1e10),
            ("array.instrument.tower_height", |s| {
                s.array.instrument.tower_height = 3e6;
                s.array.instrument.ifo_separation = 5.0;
            }),
            ("duration", |s| s.duration = 1e13),
            ("array.instrument.cycle", |s| s.array.instrument.cycle = 1e5),
            ("array.instrument.half_sequence", |s| s.array.instrument.half_sequence = 1e-6),
            ("array.instrument.launch_velocity", |s| s.array.instrument.launch_velocity = 1e9),
            ("array.towers[3].position", |s| s.array.towers[3].position[2] = -2e6),
            ("array.towers", |s| {
                let tower = s.array.towers[0].clone();
                s.array.towers =
                    (0..1001).map(|n| TowerSpec { label: format!("t{n}"), ..tower.clone() }).collect();
            }),
            ("array.towers[1].timing.offset", |s| s.array.towers[1].timing.offset = 2.0e4),
            ("array.towers[4].timing.offset", |s| {
                s.array.towers[4].timing.offset = f64::NAN;
            }),
            ("floor.height", |s| s.floor.as_mut().unwrap().height = 1e7),
            ("floor.density", |s| s.floor.as_mut().unwrap().density = 1e6),
            ("floor.kind.Slab.thickness", |s| {
                s.floor.as_mut().unwrap().kind = FloorKind::Slab { thickness: 1e7 }
            }),
        ];
        let mut base = SceneSpec::room();
        base.floor = Some(FloorSpec {
            friction: None,
            restitution: None,
            height: 0.0,
            kind: FloorKind::HalfSpace,
            density: 2400.0,
            gradient: None,
        });
        base.bodies.push(BodySpec::point("mass", 1.0, [3.0, 0.0, 1.0]));
        for (field, break_it) in cases {
            let mut spec = base.clone();
            break_it(&mut spec);
            let why = spec.validate().expect_err(field).0;
            assert!(why.starts_with(field), "`{why}` should name `{field}`");
            assert!(SceneSpec::from_ron(&spec.to_ron()).is_err(), "{field}: a file with it is refused too");
        }
        // Control: a spec at the edge of every range is accepted, so the ranges are the stated ones.
        let mut edge = base;
        edge.duration = limits::DURATION;
        edge.name = "é".repeat(limits::LABEL);
        edge.description = "d".repeat(limits::DESCRIPTION);
        edge.bodies[0].label = "b".repeat(limits::LABEL);
        edge.array.instrument.tower_height = limits::TOWER_HEIGHT;
        edge.array.instrument.ifo_separation = 500.0;
        edge.array.instrument.half_sequence = limits::HALF_SEQUENCE_MIN;
        edge.array.instrument.cycle = limits::CYCLE;
        edge.array.towers[0].position = [limits::POSITION, -limits::POSITION, 0.0];
        let room = edge.room.as_mut().unwrap();
        (room.origin, room.size) = ([-limits::POSITION; 3], [limits::ROOM_SIZE; 3]);
        assert_eq!(edge.validate(), Ok(()));
        // The schema states the ranges.
        let schema = SceneSpec::schema();
        assert_eq!(schema["properties"]["duration"]["maximum"], 1.0e12);
        assert_eq!(schema["$defs"]["InstrumentSpec"]["properties"]["tower_height"]["maximum"], 1.0e3);
        assert!(schema.to_string().contains("each above 0 and at most 1e4"));
        assert_eq!(schema["properties"]["name"]["maxLength"], limits::LABEL);
        assert_eq!(schema["properties"]["description"]["maxLength"], limits::DESCRIPTION);
        assert_eq!(schema["$defs"]["BodySpec"]["properties"]["label"]["maxLength"], limits::LABEL);
    }

    /// The schema of the field at `path`: `["InstrumentSpec", "cycle"]`, or `["duration"]` at the root.
    fn field_schema(schema: &serde_json::Value, path: &[&str]) -> serde_json::Value {
        match path {
            [field] => schema["properties"][field].clone(),
            [owner, field] => schema["$defs"][owner]["properties"][field].clone(),
            _ => panic!("{path:?}"),
        }
    }

    #[test]
    fn angles_and_lifetimes_have_their_ranges_in_the_schema() {
        use serde_json::json;
        // S2's review, finding 18: `validate` held these to a range that the schema, and so
        // `ls`, the editors and an agent reading the schema, did not state.
        let mut spec = SceneSpec::room();
        for (label, kind) in [("a", "Linear"), ("b", "Circular"), ("c", "Pendulum")] {
            let motion = Motion::starter(kind, [2.0, 0.0, 1.0]).unwrap();
            spec.bodies.push(BodySpec::moving(label, 1.0, motion));
        }
        spec.bodies[0].appears = Some(1.0);
        spec.bodies[0].vanishes = Some(2.0);
        assert_eq!(spec.validate(), Ok(()));
        for (path, most) in [
            ("bodies[0].motion.Linear.phase", limits::ANGLE),
            ("bodies[1].motion.Circular.phase", limits::ANGLE),
            ("bodies[2].motion.Pendulum.azimuth", limits::ANGLE),
            ("bodies[0].appears", limits::DURATION),
            ("bodies[0].vanishes", limits::DURATION),
        ] {
            let entry = crate::paths::entry(&spec, path).unwrap();
            assert_eq!((entry.minimum, entry.maximum), (Some((-most, false)), Some(most)), "{path}");
            // The schema's range is the one `validate` enforces: the bound is taken, a hair
            // beyond it is refused, naming the field.
            let at_bound = if path.ends_with("appears") { -most } else { most };
            assert!(spec.edited(path, &json!(at_bound)).is_ok(), "{path} at {at_bound}");
            let beyond = if path.ends_with("appears") { -most * 1.001 } else { most * 1.001 };
            let why = spec.edited(path, &json!(beyond)).unwrap_err();
            assert!(why.contains(path.rsplit('.').next().unwrap()), "{path}: {why}");
        }
        // Control: a field with no range in the schema says none (a position's components are
        // held by `validate` alone, each within ±1e6, as its doc says).
        let free = crate::paths::entry(&spec, "bodies[0].motion.Linear.centre").unwrap();
        assert_eq!((free.minimum, free.maximum), (None, None));
    }

    /// A scene in which every optional part is present and every kind of motion is used, so
    /// that every field with a range has a value to set.
    fn every_field() -> SceneSpec {
        let mut spec = SceneSpec::room();
        spec.floor = Some(FloorSpec {
            friction: None,
            restitution: None,
            height: -1.0,
            kind: FloorKind::Slab { thickness: 1.0 },
            density: 2400.0,
            gradient: None,
        });
        spec.array.schedule = ScheduleSpec {
            jitter: Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, delta: 0.1 }),
            alternate: Some(2.5),
            gaps: Some(GapSpec { on: 3, period: 4 }),
            window: Some(WindowSpec { start: 0.0, length: 100.0, period: 200.0 }),
            loss: 0.01,
            seed: 7,
            ..ScheduleSpec::default()
        };
        for (n, kind) in Motion::KINDS.iter().enumerate() {
            let mut motion = Motion::starter(kind, [3.0, 0.0, 1.0]).unwrap();
            // The starter of a motion in a frame names a body that is not there: the first body's.
            if let Motion::In { frame, .. } = &mut motion {
                *frame = "b0".to_owned();
            }
            let mut body = BodySpec::moving(&format!("b{n}"), 1.0, motion);
            (body.appears, body.vanishes) = (Some(1.0), Some(2.0));
            body.radius = 0.1;
            spec.bodies.push(body);
        }
        spec.emitters = vec![
            crate::audio::SoundEmitterSpec {
                label: "tone-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [1.0, 2.0, 1.5] },
                kind: crate::audio::SoundEmitterKind::Tone { frequency_hz: 440.0, phase_turns: 0.0 },
                power_w: 0.01,
                band_power_w: None,
                infra_power_w: Some([0.0; 9]),
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Monopole,
                gain_law: crate::audio::EmitterGainLaw::FreeField,
            },
            crate::audio::SoundEmitterSpec {
                label: "engine-emitter".into(),
                placement: crate::audio::EmitterPlacement::Body { body: "b0".into() },
                kind: crate::audio::SoundEmitterKind::Engine {
                    rpm: 2_400.0,
                    cylinders: 4,
                    four_stroke: true,
                    load: 0.5,
                    is_electric: false,
                    phase_turns: 0.0,
                },
                power_w: 0.05,
                band_power_w: Some([0.005; 8]),
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Dipole { weight: 0.5, axis: [1.0, 0.0, 0.0] },
                gain_law: crate::audio::EmitterGainLaw::GroundPlane,
            },
            crate::audio::SoundEmitterSpec {
                label: "tyre-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [0.0, 0.0, 0.3] },
                kind: crate::audio::SoundEmitterKind::Tyre {
                    speed_m_s: 20.0,
                    scrub_speed_m_s: 0.5,
                    wheel_count: 4,
                    road_texture: 1.0,
                    seed: 7,
                },
                power_w: 0.04,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Cardioid { axis: [0.0, 1.0, 0.0] },
                gain_law: crate::audio::EmitterGainLaw::GroundPlane,
            },
            crate::audio::SoundEmitterSpec {
                label: "wind-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [0.0, 0.0, 2.0] },
                kind: crate::audio::SoundEmitterKind::Wind { mean_speed_m_s: 8.0, u_star_m_s: 0.5, seed: 9 },
                power_w: 2.0e-4,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Monopole,
                gain_law: crate::audio::EmitterGainLaw::FreeField,
            },
            crate::audio::SoundEmitterSpec {
                label: "noise-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [-1.0, 0.0, 1.0] },
                kind: crate::audio::SoundEmitterKind::BandNoise { seed: 11 },
                power_w: 0.01,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Monopole,
                gain_law: crate::audio::EmitterGainLaw::FreeField,
            },
            crate::audio::SoundEmitterSpec {
                label: "sample-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [2.0, 0.0, 1.0] },
                kind: crate::audio::SoundEmitterKind::Sample {
                    id: "horn".into(),
                    start_sample: 0,
                    looping: false,
                },
                power_w: 0.02,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Monopole,
                gain_law: crate::audio::EmitterGainLaw::FreeField,
            },
            crate::audio::SoundEmitterSpec {
                label: "aeolian-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [3.0, 0.0, 2.0] },
                kind: crate::audio::SoundEmitterKind::Aeolian {
                    diameter_m: 0.005,
                    span_m: 1.0,
                    flow_velocity_m_s: [10.0, 0.0, 0.0],
                    axis: [0.0, 0.0, 1.0],
                    strouhal: 0.20,
                    lift_rms_coeff: 0.40,
                },
                power_w: 0.001,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Monopole,
                gain_law: crate::audio::EmitterGainLaw::FreeField,
            },
            crate::audio::SoundEmitterSpec {
                label: "foliage-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [-2.0, 1.0, 2.0] },
                kind: crate::audio::SoundEmitterKind::Foliage {
                    wind_speed_m_s: 8.0,
                    leaf_area_m2: 12.0,
                    seed: 13,
                },
                power_w: 0.001,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Monopole,
                gain_law: crate::audio::EmitterGainLaw::FreeField,
            },
            crate::audio::SoundEmitterSpec {
                label: "bluff-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [1.0, -2.0, 1.5] },
                kind: crate::audio::SoundEmitterKind::BluffBody {
                    flow_speed_m_s: 12.0,
                    characteristic_width_m: 0.3,
                    frontal_area_m2: 0.4,
                    strouhal: 0.20,
                    seed: 14,
                },
                power_w: 0.001,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Monopole,
                gain_law: crate::audio::EmitterGainLaw::FreeField,
            },
            crate::audio::SoundEmitterSpec {
                label: "fan-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [0.0, 3.0, 2.0] },
                kind: crate::audio::SoundEmitterKind::Fan {
                    fan_type: crate::audio::FanTypeSpec::VaneAxial,
                    flow_rate_m3_s: 1.0,
                    pressure_rise_pa: 250.0,
                    rpm: 1_800.0,
                    blades: 7,
                    is_passive_vent: false,
                    specific_power_offset_db: 0.0,
                    seed: 15,
                },
                power_w: 0.001,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Monopole,
                gain_law: crate::audio::EmitterGainLaw::FreeField,
            },
            crate::audio::SoundEmitterSpec {
                label: "proudman-emitter".into(),
                placement: crate::audio::EmitterPlacement::World { position: [4.0, 1.0, 2.0] },
                kind: crate::audio::SoundEmitterKind::Proudman {
                    turbulent_velocity_m_s: 1.0,
                    length_scale_m: 0.5,
                    volume_m3: 1_000.0,
                    alpha_epsilon: 0.1,
                    seed: 16,
                },
                power_w: 0.001,
                band_power_w: None,
                infra_power_w: None,
                physical_coupling: false,
                directivity: crate::audio::EmitterDirectivity::Monopole,
                gain_law: crate::audio::EmitterGainLaw::FreeField,
            },
        ];
        assert_eq!(spec.validate(), Ok(()));
        spec
    }

    /// A field's range as the schema states it: its path, whether it is whole, the least value
    /// and whether that is excluded, and the greatest.
    type Range = (String, bool, Option<(f64, bool)>, Option<f64>);

    /// Where the schema and `validate` disagree, for each of `ranges` in `spec`: a value beyond
    /// a stated bound that is not refused (or refused without naming the field), and a value at
    /// a bound the schema admits that `validate` refuses as out of that field's range.
    fn disagreements(spec: &SceneSpec, ranges: &[Range]) -> Vec<String> {
        let mut out = Vec::new();
        let name =
            |path: &str| path.rsplit(['.', '[']).next().unwrap_or(path).trim_end_matches(']').to_owned();
        let number =
            |whole: bool, v: f64| if whole { serde_json::json!(v as i64) } else { serde_json::json!(v) };
        for (path, whole, least, most) in ranges {
            // One step beyond a bound: the next whole number, or a thousandth of the bound.
            let beyond = |bound: f64, up: bool| {
                let sign = if up { 1.0 } else { -1.0 };
                if *whole {
                    serde_json::json!(bound as i64 + if up { 1 } else { -1 })
                } else {
                    serde_json::json!(bound + sign * (bound.abs() * 1e-3).max(1e-9))
                }
            };
            let mut outside = Vec::new();
            let mut inside = Vec::new();
            if let Some(most) = most {
                outside.push(beyond(*most, true));
                inside.push(number(*whole, *most));
            }
            if let Some((least, excluded)) = least {
                if *excluded {
                    outside.push(number(*whole, *least));
                } else {
                    outside.push(beyond(*least, false));
                    inside.push(number(*whole, *least));
                }
            }
            // The other fields beside this one: a refusal that names one of them is a rule
            // between fields (a window no longer than its period), which no range can state.
            let parent = path.rsplit_once('.').map_or("", |(parent, _)| parent);
            let siblings: Vec<String> = crate::paths::ls(spec, parent)
                .map(|entries| {
                    entries.into_iter().map(|entry| entry.name).filter(|other| *other != name(path)).collect()
                })
                .unwrap_or_default();
            for value in outside {
                match spec.edited(path, &value) {
                    Ok(_) => {
                        out.push(format!("{path} = {value} is outside the schema's range and is accepted"))
                    }
                    Err(why) if !why.contains(&name(path)) => {
                        out.push(format!("{path} = {value} is refused without naming the field: {why}"));
                    }
                    Err(_) => {}
                }
            }
            for value in inside {
                if let Err(why) = spec.edited(path, &value)
                    && why.starts_with(path.as_str())
                    && why.contains("must be")
                    && !siblings.iter().any(|other| {
                        why.contains(&format!("the {other}")) || why.contains(&format!("`{other}`"))
                    })
                {
                    out.push(format!(
                        "{path} = {value} is inside the schema's range and refused as outside: {why}"
                    ));
                }
            }
        }
        out
    }

    #[test]
    fn every_range_in_the_schema_is_the_validators() {
        // S2's second review, item 7: the ranges were held by a hand-written list, which a field
        // could leave (the kick number's range was written into the schema by hand). Here every
        // number of a scene with everything in it is found from the schema, and its stated range
        // is held to what `validate` does.
        let spec = every_field();
        let ranges: Vec<Range> = crate::paths::leaves(&spec, "", 10_000)
            .unwrap()
            .into_iter()
            .filter(|entry| matches!(entry.kind, crate::paths::Kind::Number | crate::paths::Kind::Integer))
            .filter(|entry| entry.minimum.is_some() || entry.maximum.is_some())
            .map(|entry| {
                (entry.path, entry.kind == crate::paths::Kind::Integer, entry.minimum, entry.maximum)
            })
            .collect();
        let paths: Vec<&str> = ranges.iter().map(|range| range.0.as_str()).collect();
        for expected in
            ["duration", "array.instrument.kicks", "array.schedule.loss", "array.schedule.gaps.period"]
        {
            assert!(paths.contains(&expected), "{expected} was not found: {paths:?}");
        }
        assert!(ranges.len() >= 30, "{} ranges: {paths:?}", ranges.len());
        let found = disagreements(&spec, &ranges);
        assert!(found.is_empty(), "{found:#?}");
        // Control: a schema that said `duration` may be twice as long, or `kicks` may be zero,
        // disagrees with `validate`, and is caught.
        for (path, doctor) in [
            (
                "duration",
                Box::new(|r: &mut Range| r.3 = r.3.map(|most| 2.0 * most)) as Box<dyn Fn(&mut Range)>,
            ),
            ("array.instrument.kicks", Box::new(|r: &mut Range| r.2 = Some((0.0, false)))),
        ] {
            let mut wrong: Vec<Range> = ranges.iter().filter(|range| range.0 == path).cloned().collect();
            doctor(&mut wrong[0]);
            assert!(!disagreements(&spec, &wrong).is_empty(), "{path}: a wrong range passes");
        }
    }

    #[test]
    fn a_cycle_too_short_names_the_field_that_makes_it_so() {
        // S2's review, finding 19: an alternate cycle below 2T was blamed on the jitter when
        // the scene had jitter as well.
        let mut spec = SceneSpec::room();
        let shot = 2.0 * spec.array.instrument.half_sequence;
        spec.array.schedule.jitter =
            Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Symmetric, delta: 0.1 });
        assert_eq!(spec.validate(), Ok(()));
        let mut short = spec.clone();
        short.array.schedule.alternate = Some(0.5 * shot);
        let why = short.validate().unwrap_err().0;
        assert!(why.starts_with("array.schedule.alternate:"), "{why}");
        // The jitter is named when it is the jitter: an alternate cycle long enough on its own
        // that the jitter takes below a shot.
        let mut jittered = spec.clone();
        jittered.array.schedule.alternate = Some(shot + 0.05);
        let why = jittered.validate().unwrap_err().0;
        assert!(why.starts_with("array.schedule.jitter.delta:"), "{why}");
        // Control: the same alternate with no jitter is a schedule that can fly.
        jittered.array.schedule.jitter = None;
        assert_eq!(jittered.validate(), Ok(()));
    }

    #[test]
    fn the_schema_states_the_ranges_validate_enforces() {
        let schema = SceneSpec::schema();
        let mut base = SceneSpec::room();
        base.floor = Some(FloorSpec {
            friction: None,
            restitution: None,
            height: 0.0,
            kind: FloorKind::Slab { thickness: 1.0 },
            density: 2400.0,
            gradient: None,
        });
        assert_eq!(base.validate(), Ok(()));
        // Control: a bound that is inclusive is stated as inclusive, and validate accepts it.
        let half = field_schema(&schema, &["InstrumentSpec", "half_sequence"]);
        assert_eq!(half["minimum"], limits::HALF_SEQUENCE_MIN);
        assert!(half.get("exclusiveMinimum").is_none());
        let mut edge = base.clone();
        edge.array.instrument.half_sequence = limits::HALF_SEQUENCE_MIN;
        assert_eq!(edge.validate(), Ok(()));
        let height = field_schema(&schema, &["FloorSpec", "height"]);
        assert_eq!(
            (&height["minimum"], &height["maximum"]),
            (&serde_json::json!(-1.0e6), &serde_json::json!(1.0e6))
        );
        // The rules between fields are in the words, since a schema range cannot hold them.
        let text = |path: &[&str]| field_schema(&schema, path)["description"].as_str().unwrap().to_owned();
        assert!(text(&["InstrumentSpec", "ifo_separation"]).contains("Less than `tower_height`"));
        assert!(text(&["InstrumentSpec", "cycle"]).contains("`cycle` ≥ 2 × `half_sequence`"));
        assert!(text(&["InstrumentSpec", "half_sequence"]).contains("2T is at most `cycle`"));
        // And they are the rules: at equality each is refused, just inside each is accepted.
        let mut spec = base.clone();
        spec.array.instrument.ifo_separation = spec.array.instrument.tower_height;
        assert!(spec.validate().is_err());
        spec.array.instrument.ifo_separation = spec.array.instrument.tower_height - 0.01;
        assert_eq!(spec.validate(), Ok(()));
        // A cycle may be exactly a shot (the plan's AICE: 2T = 5 s, one shot every 5 s); it may
        // not be shorter.
        spec.array.instrument.cycle = 2.0 * spec.array.instrument.half_sequence;
        assert_eq!(spec.validate(), Ok(()));
        spec.array.instrument.cycle = 2.0 * spec.array.instrument.half_sequence - 0.01;
        assert!(spec.validate().is_err());
    }

    #[test]
    fn a_tower_s_instrument_is_the_array_s_with_its_override() {
        let mut spec = SceneSpec::room();
        let aice = crate::presets::aice();
        let own = InstrumentOverride::between(&spec.array.instrument, &aice);
        // Only what differs is written, and applied it gives the whole instrument back.
        assert!(own.atom_mass.is_none() && own.half_sequence == Some(2.5));
        assert_eq!(own.applied_to(&spec.array.instrument), aice);
        spec.array.towers[2].instrument = Some(own);
        assert_eq!(spec.validate(), Ok(()));
        assert_eq!(spec.array.instrument_of(2), aice);
        assert_eq!(spec.array.instrument_of(1), spec.array.instrument);
        assert!(!spec.array.is_uniform());
        // Arms above a tower are said, not refused: AICE's 108.9 m fit its 140 m tower (George,
        // 24 Nov 2026), and in a tower of 100 m they would not.
        assert!(spec.reach_warnings().is_empty(), "{:?}", spec.reach_warnings());
        let mut short = spec.clone();
        short.array.towers[2].instrument.as_mut().unwrap().tower_height = Some(100.0);
        let warnings = short.reach_warnings();
        assert!(
            warnings.len() == 1 && warnings[0].starts_with("tower 3: the arms reach 108.8"),
            "{warnings:?}"
        );
        // A field left out follows the array's: editing the default reaches the tower.
        spec.array.instrument.atom_mass *= 1.01;
        assert_eq!(spec.array.instrument_of(2).atom_mass, spec.array.instrument.atom_mass);
        // It round-trips; a file written before S3 (no `instrument` in a tower) still loads, and
        // a tower with none writes none.
        assert_eq!(SceneSpec::from_ron(&spec.to_ron()).unwrap(), spec);
        assert!(!SceneSpec::room().to_ron().contains("instrument: Some"));
        // Refusals name the tower: an override that makes a shot longer than its cycle.
        spec.array.towers[2].instrument.as_mut().unwrap().cycle = Some(4.0);
        let why = spec.validate().unwrap_err().0;
        assert!(why.starts_with("array.towers[2].instrument.cycle:"), "{why}");
        // The schema describes it with units, and the path machinery reaches into it.
        let schema = SceneSpec::schema();
        assert_eq!(schema["$defs"]["InstrumentOverride"]["properties"]["half_sequence"]["x-unit"], "s");
        // A scene may have no towers, and its box is finite.
        let mut none = SceneSpec { room: None, ..SceneSpec::room() };
        none.array.towers.clear();
        assert_eq!(none.validate(), Ok(()));
        assert_eq!(none.bounds(), ([-0.5; 3], [0.5; 3]));
        // Control: the default scene warns of nothing.
        assert!(SceneSpec::room().reach_warnings().is_empty());
    }

    #[test]
    fn calibrated_library_scenes_parse_with_s21_40_radiances_and_instant_auto_exposure() {
        for name in [
            "aegean-village",
            "lighting-plaza",
            "alpine-valley",
            "acoustics-courtyard",
            "lod-canyon",
            "sway-garden",
            "tree-arboretum",
            "weather-observatory",
        ] {
            let spec = crate::load(name).unwrap_or_else(|e| panic!("failed to load {name}: {e}"));
            assert_eq!(spec.validate(), Ok(()), "{name} failed validation");
            let post = spec.look.post.as_ref().unwrap_or_else(|| panic!("{name} missing look.post"));
            assert_eq!(post.exposure_ev, 0.0, "{name} must have exposure_ev == 0.0");
            assert_eq!(
                post.auto_exposure,
                crate::look::AutoExposureSpec::Instant,
                "{name} must use AutoExposureSpec::Instant"
            );
            let world = spec.world.as_ref().unwrap_or_else(|| panic!("{name} missing world"));
            let glowing: Vec<_> = world
                .materials
                .iter()
                .filter_map(|m| m.glow.as_ref().map(|g| (&m.label, g.radiance)))
                .collect();
            assert!(!glowing.is_empty(), "{name} should have calibrated glow materials");
            for (label, rad) in glowing {
                assert!(
                    rad > 0.0 && rad <= 0.1,
                    "{name}.{label} radiance {rad} is outside S21-40 photometric range"
                );
            }
        }
    }
}
