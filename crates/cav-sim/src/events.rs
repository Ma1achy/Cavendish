//! Events and triggers as data (TASK-S6-14; `docs/slices/S29.md` §2 "Events"): a scene carries
//! rules, *when condition, do actions*, and the read, the renderer and the bundle see a scene
//! **without** them, [`resolve`]d: each rule fired at the instant its condition is met, found by
//! root-finding and not at the next frame, and its actions written into the scene as the plain data
//! a person would have written by hand (a body that `appears`, a motion that is a
//! [`crate::Motion::Sequence`], a body of a new material from that instant, and, for the array, the
//! [`crate::pieces`] of a clock, a noise and a record).
//!
//! ## What this module is for
//! The rule types ([`RuleSpec`], [`Condition`], [`Action`], [`Region`]) and their checks; the
//! crossing scan ([`scan`]); the resolver ([`resolve`]) with its [`Firing`]s.
//!
//! ## Readings as conditions (TASK-S29-06)
//! A [`Condition::Reading`] is found **at shots**, not between them: the instant it is met is the
//! readout of the first shot whose reading is past the level. A scene with any is read in
//! *time-ordered blocks*: a block of a tower's shots is read together (each shot is a pure
//! function of the scene as it stands, so the block may be read on any number of threads), then
//! **checked in shot order**; a firing at a shot changes the scene from its instant, and the shots
//! after it are read again under the new history. A rule fires on a *transition* (a reading that
//! becomes past the level), as a region's does: a reading already past at the first shot has not
//! crossed. The result does not depend on the thread count, the block's size or the order the
//! block's shots finish in (row E5).
//!
//! ## Frames, units
//! Metres in the world's frame, seconds on the scene's clock ([`cav_core::time::Time`]).
//!
//! ## What it may depend on
//! The rest of `cav-sim` (motions, poses, the schedule's clock) and `cav-core`.
//!
//! ## What a firing means
//! * A rule **fires once per crossing**: a condition that *becomes* true. A body that appears (or
//!   is spawned) inside a region has not entered it; it leaves and enters as it moves. A rule is
//!   armed from the instant of its last action.
//! * It fires at the **right end of a bracket** of width at most [`TOLERANCE`] (2⁻³⁰ s): the first
//!   instant found on the condition's side, the same bits on every machine. A touch without a
//!   crossing does not fire, and an excursion shorter than [`TOLERANCE`] is not seen.
//! * Its actions apply `after` seconds later, in order, from that instant on.
//! * Firings are ordered by `(instant, rule index, firing count)`; at most [`MAX_CASCADE`] at one
//!   instant and [`MAX_FIRINGS`] in a run.

use cav_core::time::Time;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use self::resolve::{Firing, Resolved, resolve, resolve_until};
use crate::Motion;
use crate::spec::{BodySpec, SceneSpec, SpecError, limits};

mod reading;
mod region;
mod resolve;
pub mod scan;

pub use reading::{BLOCK, with_block};
pub use region::Region;

/// The most rules a scene holds.
pub const MAX_RULES: usize = 1024;
/// The most actions a rule holds.
pub const MAX_ACTIONS: usize = 64;
/// The most firings a run holds; one past it is refused at its instant, with the count.
pub const MAX_FIRINGS: usize = 1_000_000;
/// The most firings at one instant (a cascade); one past it is refused at the instant, with the count.
pub const MAX_CASCADE: usize = 64;
/// How closely a crossing is found: the bracket's width when the scan stops, 2⁻³⁰ s (0.93 ns).
pub const TOLERANCE: f64 = 1.0 / 1_073_741_824.0;
/// What a rule's motion ends at, seconds: the last piece of a switched motion is held to here.
pub(crate) const FOREVER: f64 = limits::DURATION;

/// How often a rule fires.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Repeat {
    /// The first time its condition is met (the default).
    #[default]
    Once,
    /// Every time its condition becomes true again.
    Every,
    /// The first `n` times, `n` from 1 to [`MAX_FIRINGS`].
    Times(u32),
}

impl Repeat {
    /// Whether this is the default, so that a file leaves it out.
    #[must_use]
    pub const fn is_once(&self) -> bool {
        matches!(self, Self::Once)
    }

    /// How many times at most, `None` for as often as it happens.
    #[must_use]
    pub const fn most(&self) -> Option<u32> {
        match self {
            Self::Once => Some(1),
            Self::Every => None,
            Self::Times(n) => Some(*n),
        }
    }
}

/// When a rule fires.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Condition {
    /// At an instant of the scene's clock, seconds (not before 0).
    At(
        #[serde(with = "crate::time_serde")]
        #[schemars(with = "crate::time_serde::TimeRepr")]
        Time,
    ),
    /// At the launch of shot `k` (from 0, of the tower's whole run) of the tower with this label,
    /// including the tower's own offset: the shot flies in the scene the rule makes.
    Shot {
        /// The tower's label.
        tower: String,
        /// The shot's number in the tower's run, from 0.
        #[schemars(extend("x-unit" = "1"))]
        k: u64,
    },
    /// When the body goes into the region.
    Enters {
        /// The body's label (or the label of a body some rule spawns).
        body: String,
        /// Where.
        region: Region,
        /// Whether the body is *in* when its bounding sphere is wholly inside, not just its
        /// centre (the default).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        whole: bool,
    },
    /// When the body comes out of the region (`whole` as for `Enters`: out is not wholly in).
    Leaves {
        /// The body's label.
        body: String,
        /// Where it was.
        region: Region,
        /// Whether *in* means the bounding sphere wholly inside (the default is the centre).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        whole: bool,
    },
    /// When two bodies' centres come within `distance` of each other.
    Meet {
        /// One body's label.
        a: String,
        /// The other's.
        b: String,
        /// Metres, above 0.
        #[schemars(range(max = 1.0e6), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        distance: f64,
    },
    /// When a tower's reading becomes past a level, found at its shots (see the module's
    /// documentation): the first shot whose `channel` is above (or below) the level after one that
    /// was not. A shot the tower does not take has no reading and is passed over. The rule fires at
    /// that shot's **readout**, and the shots read out after it are read again under the history it
    /// makes.
    Reading {
        /// The tower's label.
        tower: String,
        /// Which of the tower's phases is watched.
        channel: ReadingChannel,
        /// The level, and which side of it fires the rule.
        level: Level,
    },
    /// Whenever the rule with this label fires, `after` this rule's own `after` seconds later.
    Fired {
        /// The other rule's label.
        rule: String,
    },
}

/// Which phase of a tower a [`Condition::Reading`] watches, radians.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ReadingChannel {
    /// ΔΦ, the gradiometer's phase with its noise: what the tower reports.
    Gradiometer,
    /// δφ₁, the lower interferometer's phase.
    Lower,
    /// δφ₂, the upper interferometer's.
    Upper,
    /// ΔΦ of the matter declared `Target` alone: no noise, no injected tone, no ambient body.
    Targets,
}

/// A level a reading is compared with, radians, and which side fires a rule.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Level {
    /// Past the level when the reading is greater than it.
    Above(#[schemars(extend("x-unit" = "rad"))] f64),
    /// Past the level when the reading is less than it.
    Below(#[schemars(extend("x-unit" = "rad"))] f64),
}

impl Level {
    /// Whether `reading` is past the level.
    #[must_use]
    pub fn past(&self, reading: f64) -> bool {
        match *self {
            Self::Above(level) => reading > level,
            Self::Below(level) => reading < level,
        }
    }

    /// The level, radians.
    #[must_use]
    pub const fn value(&self) -> f64 {
        match *self {
            Self::Above(level) | Self::Below(level) => level,
        }
    }
}

/// What a rule does, at the instant it fires and after its `after`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Action {
    /// Brings a body into being at the instant: its `appears` must be absent. A body live-thrown
    /// (`Motion::Live`) is thrown at the instant, whatever its `at` says. A rule that fires more
    /// than once makes its bodies `label`, `label#2`, `label#3`, …
    Spawn(Box<BodySpec>),
    /// Takes the body away from the instant on.
    Remove {
        /// The body's label.
        body: String,
    },
    /// Switches the body's motion at the instant. A pre-baked motion is joined to the old one as
    /// a [`Motion::Sequence`] (the joint must meet, to a nanometre, or the rule is refused in
    /// words); a live one starts a new segment of the body, thrown at the instant.
    Motion {
        /// The body's label.
        body: String,
        /// The motion from then on.
        motion: Box<Motion>,
    },
    /// Strikes the body with an impulse at the instant ([`crate::live::impulse_in`]): it becomes
    /// live there, from its own state, with `Δv = J/m` (a zero impulse hands a pre-baked body to
    /// the live law, continuing as it was).
    Impulse {
        /// The body's label.
        body: String,
        /// `J`, newton seconds, the world's frame.
        #[schemars(extend("x-unit" = "N s"))]
        impulse: [f64; 3],
        /// Where it is struck, metres, the world's frame; the centre when absent.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(extend("x-unit" = "m"))]
        at: Option<[f64; 3]>,
        /// The law a pre-baked body is given when it becomes live (gravity alone when absent).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        law: Option<crate::live::Law>,
    },
    /// Gives the body another material from the instant (a new segment of the body).
    Material {
        /// The body's label.
        body: String,
        /// The material's label: the scene's or the library's.
        material: String,
    },
    /// Gives the body's material another density field from the instant: the field of the
    /// material the body has, replaced (none for uniform), as a material of the scene's own.
    Density {
        /// The body's label.
        body: String,
        /// The field from then on; none for a uniform density.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        field: Option<crate::materials::DensityFieldSpec>,
    },
    /// Changes a tower's schedule from the instant on: a [`crate::pieces::SchedulePiece`]. The
    /// tower's shots go on being numbered from where they were (jitter and loss, keyed by the
    /// number, run on); its `start`, `end` and `count` are the piece's own. The tower's cycle is
    /// its instrument's and does not change.
    Schedule {
        /// The tower's label.
        tower: String,
        /// The fields that change; the rest are the tower's schedule's as it was.
        schedule: Box<crate::spec::ScheduleOverride>,
    },
    /// Gives a tower another noise from the instant on, a [`crate::pieces::NoisePiece`]: the
    /// shots read out after it have this noise (a [`crate::NoiseSpec`] with none in it makes the
    /// tower silent). Keyed by the tower and the run's shot number, so a draw does not depend on
    /// where the piece began.
    Noise {
        /// The tower's label.
        tower: String,
        /// The noise from then on.
        noise: Box<crate::noise::NoiseSpec>,
    },
    /// Starts (`true`) or stops (`false`) recording from the instant on: the bundle's `recorded`
    /// mask says which shots were read out while the array was recording. It records until a rule
    /// says otherwise.
    Record(bool),
    /// Marks the instant in the dataset: an entry of the bundle's `marks.json`, with this label.
    Mark(String),
}

impl Action {
    /// The tower this action is about, `None` if it is not about one.
    #[must_use]
    pub fn tower(&self) -> Option<&str> {
        match self {
            Self::Schedule { tower, .. } | Self::Noise { tower, .. } => Some(tower),
            _ => None,
        }
    }

    /// The body this action is about, `None` for a spawn and for the actions on the array.
    #[must_use]
    pub fn body(&self) -> Option<&str> {
        match self {
            Self::Spawn(_) | Self::Schedule { .. } | Self::Noise { .. } | Self::Record(_) | Self::Mark(_) => {
                None
            }
            Self::Remove { body }
            | Self::Motion { body, .. }
            | Self::Impulse { body, .. }
            | Self::Material { body, .. }
            | Self::Density { body, .. } => Some(body),
        }
    }
}

/// One rule: *when* `when` (and `after` seconds later), do `then`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuleSpec {
    /// Name shown in the outliner and the log; no two rules share one. At most 200 characters.
    #[schemars(length(min = 1, max = 200))]
    pub label: String,
    /// The condition.
    pub when: Condition,
    /// Seconds from the condition to the actions (default 0), at most 1e6.
    #[serde(default, skip_serializing_if = "is_zero")]
    #[schemars(range(min = 0.0, max = 1.0e6))]
    #[schemars(extend("x-unit" = "s"))]
    pub after: f64,
    /// How often it fires: once (the default), every time, or a number of times.
    #[serde(default, skip_serializing_if = "Repeat::is_once")]
    pub repeat: Repeat,
    /// What it does, in order. At most [`MAX_ACTIONS`].
    #[schemars(length(min = 1, max = 64))]
    pub then: Vec<Action>,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

impl RuleSpec {
    /// A rule that fires once, at `time`, and does `then`.
    #[must_use]
    pub fn at(label: &str, time: impl Into<Time>, then: Vec<Action>) -> Self {
        Self { label: label.into(), when: Condition::At(time.into()), after: 0.0, repeat: Repeat::Once, then }
    }
}

/// Checks the rules' own fields and how they name things: labels, regions, repeats, what a
/// condition can be watched on, and a cycle of zero-delay `Fired` rules. (Whether the actions can
/// be applied — a joint that is a jump, a material that does not exist — is found by
/// [`resolve`], which [`SceneSpec::validate`] runs.)
///
/// # Errors
/// The first check that fails, naming the rule's path and the field.
pub fn validate(spec: &SceneSpec) -> Result<(), SpecError> {
    let fail = |why: String| Err(SpecError(why));
    let rules = &spec.events;
    if rules.len() > MAX_RULES {
        return fail(format!("events: {} rules is more than {MAX_RULES}", rules.len()));
    }
    let mut seen = std::collections::HashSet::with_capacity(rules.len());
    // The bodies a rule can name: the scene's and the ones some rule spawns.
    let mut known: std::collections::HashSet<&str> = spec.bodies.iter().map(|b| b.label.as_str()).collect();
    for rule in rules {
        for action in &rule.then {
            if let Action::Spawn(body) = action {
                known.insert(body.label.as_str());
            }
        }
    }
    let towers: std::collections::HashSet<&str> =
        spec.array.towers.iter().map(|t| t.label.as_str()).collect();
    for (n, rule) in rules.iter().enumerate() {
        let at = format!("events[{n}]");
        if rule.label.trim().is_empty() {
            return fail(format!("{at}.label: must not be empty"));
        }
        crate::spec::short(&format!("{at}.label"), &rule.label, limits::LABEL)?;
        if !seen.insert(rule.label.as_str()) {
            return fail(format!("{at}.label: `{}` is used twice", rule.label));
        }
        crate::spec::within(&format!("{at}.after"), rule.after, (0.0, 1.0e6))?;
        if let Repeat::Times(k) = rule.repeat
            && !(1..=MAX_FIRINGS as u32).contains(&k)
        {
            return fail(format!("{at}.repeat.Times: {k} must be from 1 to {MAX_FIRINGS}"));
        }
        if rule.then.is_empty() || rule.then.len() > MAX_ACTIONS {
            return fail(format!(
                "{at}.then: {} actions; a rule has from 1 to {MAX_ACTIONS}",
                rule.then.len()
            ));
        }
        let body = |what: &str, label: &str| -> Result<(), SpecError> {
            if known.contains(label) {
                Ok(())
            } else {
                Err(SpecError(format!(
                    "{at}.{what}: `{label}` is not a body of the scene, nor one a rule spawns"
                )))
            }
        };
        let once_only = |what: &str| -> Result<(), SpecError> {
            if rule.repeat.is_once() {
                Ok(())
            } else {
                Err(SpecError(format!(
                    "{at}.repeat: {what} happens once, so a rule on it fires once; leave `repeat` out"
                )))
            }
        };
        match &rule.when {
            Condition::At(t) => {
                if !t.is_finite() || *t < Time::ZERO || *t > Time::from_seconds(limits::DURATION) {
                    return fail(format!(
                        "{at}.when.At: {t} must be from 0 s to {} s (nothing happens before the timeline begins)",
                        limits::DURATION
                    ));
                }
                once_only("an instant")?;
            }
            Condition::Shot { tower, .. } => {
                if !towers.contains(tower.as_str()) {
                    return fail(format!("{at}.when.Shot.tower: `{tower}` is not a tower of the array"));
                }
                once_only("a shot")?;
            }
            Condition::Enters { body: b, region, .. } | Condition::Leaves { body: b, region, .. } => {
                body("when.body", b)?;
                region.validate(&format!("{at}.when.region"))?;
            }
            Condition::Meet { a, b, distance } => {
                body("when.a", a)?;
                body("when.b", b)?;
                if a == b {
                    return fail(format!("{at}.when: a body does not meet itself (`{a}` twice)"));
                }
                crate::spec::positive(&format!("{at}.when.Meet.distance"), *distance, 1.0e6)?;
            }
            Condition::Reading { tower, level, .. } => {
                if !towers.contains(tower.as_str()) {
                    return fail(format!("{at}.when.Reading.tower: `{tower}` is not a tower of the array"));
                }
                if !level.value().is_finite() || level.value().abs() > crate::channels::MAX_AMPLITUDE {
                    return fail(format!(
                        "{at}.when.Reading.level: {} rad is not a level a reading can have (at most {} rad)",
                        level.value(),
                        crate::channels::MAX_AMPLITUDE
                    ));
                }
            }
            Condition::Fired { rule: other } => {
                if !rules.iter().any(|r| &r.label == other) {
                    return fail(format!("{at}.when.Fired.rule: `{other}` is not a rule of the scene"));
                }
            }
        }
        for (k, action) in rule.then.iter().enumerate() {
            let here = format!("{at}.then[{k}]");
            if let Some(label) = action.body() {
                body(&format!("then[{k}].body"), label)?;
            }
            match action {
                Action::Spawn(b) => {
                    if b.appears.is_some() {
                        return fail(format!(
                            "{here}.Spawn.appears: a spawned body appears at the instant the rule fires; \
                             leave `appears` out"
                        ));
                    }
                    if known.len() > limits::BODIES + MAX_RULES {
                        return fail(format!("{here}: too many bodies"));
                    }
                    crate::spec::short(&format!("{here}.Spawn.label"), &b.label, limits::LABEL - 12)?;
                }
                Action::Impulse { impulse, at: point, .. } => {
                    crate::spec::finite(&format!("{here}.Impulse.impulse"), impulse)?;
                    if let Some(p) = point {
                        crate::spec::finite(&format!("{here}.Impulse.at"), p)?;
                    }
                }
                Action::Motion { motion, .. } => {
                    motion.validate(&format!("{here}.Motion.motion")).map_err(SpecError)?;
                }
                Action::Schedule { tower, .. } | Action::Noise { tower, .. } => {
                    if !towers.contains(tower.as_str()) {
                        return fail(format!("{here}.tower: `{tower}` is not a tower of the array"));
                    }
                    if let Action::Noise { noise, .. } = action {
                        noise.validate(&format!("{here}.Noise.noise")).map_err(SpecError)?;
                    }
                }
                Action::Mark(label) => {
                    if label.trim().is_empty() {
                        return fail(format!("{here}.Mark: the label must not be empty"));
                    }
                    crate::spec::short(&format!("{here}.Mark"), label, limits::LABEL)?;
                }
                Action::Remove { .. }
                | Action::Material { .. }
                | Action::Density { .. }
                | Action::Record(_) => {}
            }
        }
    }
    zero_delay_cycle(rules)
}

/// A chain of `Fired` rules, every one with `after: 0`, that comes back to where it began would
/// fire for ever at one instant: refused, naming the rules.
fn zero_delay_cycle(rules: &[RuleSpec]) -> Result<(), SpecError> {
    let index = |label: &str| rules.iter().position(|r| r.label == label);
    for (start, rule) in rules.iter().enumerate() {
        let mut path = vec![start];
        let mut here = rule;
        while let Condition::Fired { rule: next } = &here.when {
            if here.after != 0.0 {
                break;
            }
            let Some(n) = index(next) else { break };
            if n == start {
                let names: Vec<&str> = path.iter().rev().map(|&i| rules[i].label.as_str()).collect();
                return Err(SpecError(format!(
                    "events: rules `{}` fire one another with no delay, for ever at one instant; give one of \
                     them an `after`",
                    names.join("` → `")
                )));
            }
            if path.contains(&n) || path.len() > rules.len() {
                break;
            }
            path.push(n);
            here = &rules[n];
        }
    }
    Ok(())
}
