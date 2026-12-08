//! What a scene's rules write into the array's clock, noise and record (TASK-S29-06,
//! `docs/slices/S29.md` §2 "Events"): pieces that take over **from an instant on**.
//!
//! A rule's `Schedule`, `Noise`, `Record` and `Mark` actions are not applied to a body: they edit
//! the array. [`crate::events::resolve`] writes each one here, as the plain data a person could
//! write by hand, so that *"a `Schedule` action at shot 5,000 equals two schedule pieces written
//! by hand"* holds by construction (S29 row E6) and the read, the lanes and the bundle need no
//! knowledge of rules.
//!
//! | what | where | meaning |
//! |---|---|---|
//! | [`SchedulePiece`] | [`TowerPieces::schedule`] | from `at` the tower's clock is the previous piece's with these fields changed; its shots are numbered on from the last piece's |
//! | [`NoisePiece`] | [`TowerPieces::noise`] | from `at` the tower's noise is this [`NoiseSpec`] (a silent one for none); a shot is read with the piece its **readout** is in |
//! | [`RecordPiece`] | [`Pieces::record`] | from `at` the array records (`on`) or does not; a shot is recorded by the piece its **readout** is in; the default is on |
//! | [`Mark`] | [`Pieces::marks`] | a labelled instant, written to the bundle's `marks.json` |
//!
//! ## Frames and units
//! Instants are [`Time`]s on the scene's clock (seconds from the timeline's start; a bare number
//! in a file below one span of 2²⁰ s). A tower is its number in the array, from 0.
//!
//! ## Cost
//! The whole thing is one `Option<Box<Pieces>>` on the array, absent for a scene whose rules do
//! none of this, and a sorted list of the towers that have any: a scene of a thousand towers and
//! bodies that uses no piece pays eight bytes, and the undo history, which holds whole scenes, nothing more.
//!
//! ## What it may depend on
//! `cav-core` and the schedule and noise types of this crate.

use cav_core::time::Time;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::noise::NoiseSpec;
use crate::spec::{ArraySpec, ScheduleOverride, ScheduleSpec, SpecError};

/// The most pieces a tower holds in each of its lists, and the array in each of its own.
pub const MAX_PIECES: usize = 4096;

/// A change of a tower's clock from an instant on.
///
/// The piece's schedule is the previous piece's (the tower's own, for the first) with the fields
/// of `schedule` changed, **except** `start`, `end` and `count`, which belong to the piece and are
/// not inherited: absent they are 0 s (the piece launches its first shot at `at`), none (the
/// timeline's end) and none. `start` is counted from `at`; `end` is an instant of the scene's
/// clock; `count` is the most shots *of the piece*. The tower's cycle stays its instrument's.
///
/// The piece ends where the next begins: the shots of the piece before are those whose place on
/// the clock is before `at`. **Numbering runs on**: the piece's first shot is numbered as many as
/// the earlier pieces launched (taken or not), so jitter and loss, keyed by the shot's number, go
/// on where they were; the planned gaps and the daily windows count from the piece's own start.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SchedulePiece {
    /// When the piece begins, seconds on the scene's clock.
    #[serde(with = "crate::time_serde")]
    #[schemars(with = "crate::time_serde::TimeRepr")]
    pub at: Time,
    /// The fields that change; a field left out is the previous piece's.
    pub schedule: ScheduleOverride,
}

/// A change of a tower's noise from an instant on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NoisePiece {
    /// When the piece begins, seconds on the scene's clock: a shot read out at or after it has this
    /// noise.
    #[serde(with = "crate::time_serde")]
    #[schemars(with = "crate::time_serde::TimeRepr")]
    pub at: Time,
    /// The tower's noise from then on (replacing the array's and the tower's own; a spec with no
    /// noise in it makes the tower silent). Keyed by the tower and the run's shot number, as the
    /// first piece's is, so the draws of a shot do not depend on where a piece began.
    pub noise: NoiseSpec,
}

/// Whether the array records from an instant on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordPiece {
    /// When the piece begins, seconds on the scene's clock.
    #[serde(with = "crate::time_serde")]
    #[schemars(with = "crate::time_serde::TimeRepr")]
    pub at: Time,
    /// Whether shots read out from then on are recorded.
    pub on: bool,
}

/// A labelled instant of the run, for the dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mark {
    /// When, seconds on the scene's clock.
    #[serde(with = "crate::time_serde")]
    #[schemars(with = "crate::time_serde::TimeRepr")]
    pub at: Time,
    /// What it marks. At most 200 characters.
    #[schemars(length(min = 1, max = 200))]
    pub label: String,
}

/// One tower's pieces.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TowerPieces {
    /// The tower's number in the array, from 0.
    pub tower: usize,
    /// Changes of the tower's clock, in time order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 4096))]
    pub schedule: Vec<SchedulePiece>,
    /// Changes of the tower's noise, in time order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 4096))]
    pub noise: Vec<NoisePiece>,
}

/// Everything rules write into the array: see the module's documentation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Pieces {
    /// The towers with pieces of their own, each once, in the order of their numbers (a list and
    /// not a map, so that every field can be edited by its path).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub towers: Vec<TowerPieces>,
    /// Whether the array records, from instants on, in time order (it records until the first).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 4096))]
    pub record: Vec<RecordPiece>,
    /// Marks, in time order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 4096))]
    pub marks: Vec<Mark>,
}

impl Pieces {
    /// Tower `tower`'s pieces, if it has any.
    #[must_use]
    pub fn tower(&self, tower: usize) -> Option<&TowerPieces> {
        self.towers.binary_search_by_key(&tower, |t| t.tower).ok().map(|at| &self.towers[at])
    }

    /// Tower `tower`'s pieces, made (in its place in the order) if it has none.
    pub fn tower_mut(&mut self, tower: usize) -> &mut TowerPieces {
        let at = match self.towers.binary_search_by_key(&tower, |t| t.tower) {
            Ok(at) => at,
            Err(at) => {
                self.towers.insert(at, TowerPieces { tower, ..TowerPieces::default() });
                at
            }
        };
        &mut self.towers[at]
    }

    /// Whether there is nothing here (so a scene leaves the field out).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.towers.iter().all(|t| t.schedule.is_empty() && t.noise.is_empty())
            && self.record.is_empty()
            && self.marks.is_empty()
    }

    /// Whether the array records a shot read out at `readout`: the last record piece at or before
    /// it, recording where there is none.
    #[must_use]
    pub fn recorded_at(&self, readout: Time) -> bool {
        let n = self.record.partition_point(|p| p.at <= readout);
        n.checked_sub(1).is_none_or(|last| self.record[last].on)
    }
}

impl ArraySpec {
    /// Tower `tower`'s schedule pieces (none when the rules wrote none).
    #[must_use]
    pub fn schedule_pieces(&self, tower: usize) -> &[SchedulePiece] {
        self.pieces.as_ref().and_then(|p| p.tower(tower)).map_or(&[], |t| t.schedule.as_slice())
    }

    /// Tower `tower`'s noise pieces (none when the rules wrote none).
    #[must_use]
    pub fn noise_pieces(&self, tower: usize) -> &[NoisePiece] {
        self.pieces.as_ref().and_then(|p| p.tower(tower)).map_or(&[], |t| t.noise.as_slice())
    }

    /// Whether the array records a shot read out at `readout` (see [`Pieces::recorded_at`]).
    #[must_use]
    pub fn records_at(&self, readout: Time) -> bool {
        self.pieces.as_ref().is_none_or(|p| p.recorded_at(readout))
    }

    /// Whether any rule has written a record piece or a mark (so that the bundle holds
    /// `recorded.npy` and `marks.json`).
    #[must_use]
    pub fn has_record(&self) -> bool {
        self.pieces.as_ref().is_some_and(|p| !p.record.is_empty() || !p.marks.is_empty())
    }
}

/// The schedule a piece makes: `piece`'s fields over `previous`, with the piece's own `start`,
/// `end` and `count` (see [`SchedulePiece`]).
#[must_use]
pub fn next_schedule(previous: &ScheduleSpec, piece: &SchedulePiece) -> ScheduleSpec {
    let mut base = previous.clone();
    base.start = 0.0;
    base.end = None;
    base.count = None;
    piece.schedule.applied_to(&base)
}

/// Checks that no schedule piece of tower `tower` launches a shot while the one before it is still
/// in flight: its first launch must come at least a shot, 2T, after the last launch before it (the
/// rule `validate_schedule_for` holds each piece to inside itself, held across the join).
///
/// # Errors
/// In words, naming the tower, the piece's instant and the gap; or when the shots cannot be counted.
pub fn check_joins(array: &crate::spec::ArraySpec, tower: usize, duration: f64) -> Result<(), String> {
    let pieces = array.schedule_pieces(tower);
    if pieces.is_empty() {
        return Ok(());
    }
    let instrument = array.instrument_of(tower);
    let shot = 2.0 * instrument.half_sequence;
    let clock = crate::timing::PiecedClock::new(array, tower, instrument.cycle, duration)?;
    match clock.short_join(shot)? {
        None => Ok(()),
        Some((n, first, gap)) => {
            let at = pieces[n - 1].at;
            Err(format!(
                "tower `{}`: the schedule piece at {} s first launches at {} s, only {gap} s after the shot before it, \
                 less than a shot, 2T = {shot} s: two shots of one tower would be in flight together; begin the \
                 piece at least {shot} s after a launch (a readout is one)",
                array.towers[tower].label, at, first
            ))
        }
    }
}

/// Checks the pieces: towers that exist, instants finite and rising, at most [`MAX_PIECES`] of each
/// list, each schedule piece's schedule and each noise piece's noise valid.
///
/// # Errors
/// The first check that fails, naming the path.
pub fn validate(spec: &crate::spec::SceneSpec) -> Result<(), SpecError> {
    let (array, duration) = (&spec.array, spec.duration);
    let Some(pieces) = &array.pieces else { return Ok(()) };
    let fail = |why: String| Err(SpecError(why));
    let limit = Time::from_seconds(duration);
    let instants = |what: &str, ats: Vec<Time>| -> Result<(), SpecError> {
        if ats.len() > MAX_PIECES {
            return Err(SpecError(format!("{what}: {} pieces is more than {MAX_PIECES}", ats.len())));
        }
        for (k, at) in ats.iter().enumerate() {
            if !at.is_finite() || *at < Time::ZERO {
                return Err(SpecError(format!("{what}[{k}].at: {at} must be a time from 0 s on")));
            }
            if k > 0 && *at < ats[k - 1] {
                return Err(SpecError(format!(
                    "{what}[{k}].at: {at} s is before the piece before it ({} s); pieces are in time order",
                    ats[k - 1]
                )));
            }
        }
        Ok(())
    };
    for (n, own) in pieces.towers.iter().enumerate() {
        let tower = own.tower;
        let at = format!("array.pieces.towers[{n}]");
        if tower >= array.towers.len() {
            return fail(format!(
                "{at}.tower: there is no tower {tower} (the array has {})",
                array.towers.len()
            ));
        }
        if n > 0 && pieces.towers[n - 1].tower >= tower {
            return fail(format!("{at}.tower: towers are listed once each, in the order of their numbers"));
        }
        instants(&format!("{at}.schedule"), own.schedule.iter().map(|p| p.at).collect())?;
        instants(&format!("{at}.noise"), own.noise.iter().map(|p| p.at).collect())?;
        let instrument = array.instrument_of(tower);
        let mut schedule = array.schedule_of(tower);
        for (k, piece) in own.schedule.iter().enumerate() {
            schedule = next_schedule(&schedule, piece);
            let here = format!("{at}.schedule[{k}].schedule");
            crate::spec::validate_schedule_fields(&here, &schedule)?;
            spec.validate_schedule_for(&here, &schedule, &instrument)?;
        }
        check_joins(array, tower, duration).map_err(|why| SpecError(format!("{at}.schedule: {why}")))?;
        for (k, piece) in own.noise.iter().enumerate() {
            piece.noise.validate(&format!("{at}.noise[{k}].noise")).map_err(SpecError)?;
        }
    }
    instants("array.pieces.record", pieces.record.iter().map(|p| p.at).collect())?;
    instants("array.pieces.marks", pieces.marks.iter().map(|m| m.at).collect())?;
    for (k, mark) in pieces.marks.iter().enumerate() {
        crate::spec::short(
            &format!("array.pieces.marks[{k}].label"),
            &mark.label,
            crate::spec::limits::LABEL,
        )?;
        if mark.label.trim().is_empty() {
            return fail(format!("array.pieces.marks[{k}].label: must not be empty"));
        }
        if mark.at > limit + 1.0e6 {
            return fail(format!(
                "array.pieces.marks[{k}].at: {} s is long past the timeline's end",
                mark.at
            ));
        }
    }
    Ok(())
}
