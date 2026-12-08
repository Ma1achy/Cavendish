//! The resolver (TASK-S6-14): a scene with rules becomes a scene without them, plus its firings.
//!
//! Rules are taken in time order. Each rule has at most one *candidate* firing, found by scanning
//! the scene as it stands (every earlier firing already written into it); the earliest by
//! `(instant, rule index, firing count)` fires. Its actions edit the scene **from its instant on**,
//! so everything before it, and every candidate found before it, stays true: only the rules that
//! watch a body the actions touched are scanned again, from that instant. The edits are the plain
//! data a person would write: a body that `appears`, a [`Motion::Sequence`], a new segment of a
//! body (`label#2`, appended after the scene's own bodies, so every index keeps its meaning).

use std::collections::{HashMap, HashSet};

use cav_core::time::Time;

use super::reading::{Cursor, Shotline, find};
use super::scan::{Bound, Work, first_crossing};
use super::{Action, Condition, FOREVER, MAX_CASCADE, MAX_FIRINGS, RuleSpec, validate as validate_rules};
use crate::live::Live;
use crate::motion_tree::Piece;
use crate::spec::{BodySpec, SceneSpec, limits};
use crate::{Motion, Poses};

/// One firing: a rule's actions applied at an instant.
#[derive(Clone, Debug, PartialEq)]
pub struct Firing {
    /// The rule's index in `events`.
    pub rule: usize,
    /// The rule's label.
    pub label: String,
    /// Which firing of the rule this is, from 1.
    pub n: u32,
    /// When the condition was met: the bracket's right end, within [`super::TOLERANCE`] of the crossing.
    pub crossing: Time,
    /// When the actions applied: the crossing plus the rule's `after`.
    pub instant: Time,
}

/// A scene with its rules written out.
#[derive(Clone, Debug, PartialEq)]
pub struct Resolved {
    /// The scene the read, the renderer and the bundle see: the same scene with no `events`.
    pub scene: SceneSpec,
    /// What fired, in order: by `(instant, rule index, firing count)`.
    pub firings: Vec<Firing>,
}

/// A rule's next firing.
#[derive(Clone, Copy, Debug)]
struct Cand {
    rule: usize,
    crossing: Time,
    instant: Time,
    count: u32,
}

impl Cand {
    fn key(&self) -> (Time, usize, u32) {
        (self.instant, self.rule, self.count)
    }
}

/// Resolves `spec`'s rules over its timeline (and the flight of a shot launched at its end).
///
/// # Errors
/// In words, naming the rule and the instant: an action that cannot be applied (a body that is
/// not there then, a joint that is a jump, a material that does not exist), a body whose motion
/// has no speed bound, a cascade past [`MAX_CASCADE`] at one instant, more than [`MAX_FIRINGS`]
/// firings, and a scene the rules make that is not valid.
pub fn resolve(spec: &SceneSpec) -> Result<Resolved, String> {
    let flight = spec
        .array
        .towers
        .iter()
        .enumerate()
        .map(|(n, _)| 2.0 * spec.array.instrument_of(n).half_sequence)
        .fold(2.0 * spec.array.instrument.half_sequence, f64::max);
    resolve_until(spec, Time::from_seconds(spec.duration) + flight)
}

/// [`resolve`] up to `until` instead of the end of the timeline and the last flight.
///
/// # Errors
/// As [`resolve`].
pub fn resolve_until(spec: &SceneSpec, until: Time) -> Result<Resolved, String> {
    cav_prof::span!(L1, "events.resolve", spec.events.len() as u32);
    validate_rules(spec).map_err(|e| e.0)?;
    let mut scene = spec.clone();
    let rules = std::mem::take(&mut scene.events);
    let mut state = State::new(scene, &rules, until);
    state.run()?;
    let State { scene, firings, work, .. } = state;
    cav_prof::count!(work, "events.evaluations", work.evaluations);
    cav_prof::count!(work, "events.readings", work.readings);
    if !firings.is_empty() {
        // A switched motion meets the old one at the crossing; it is applied up to 2⁻³⁰ s later
        // (`TOLERANCE`), so the joint may be that long a step of the faster of them.
        let poses = Poses::new(&scene);
        let fastest = (0..scene.bodies.len())
            .filter_map(|n| poses.speed_bound(n, Time::ZERO, until))
            .fold(0.0_f64, f64::max);
        let _slack = crate::motion_tree::JointSlack::allow(2.0 * fastest * super::TOLERANCE);
        scene.validate().map_err(|e| format!("the scene the rules make is not valid: {e}"))?;
    }
    Ok(Resolved { scene, firings })
}

struct State<'a> {
    scene: SceneSpec,
    rules: &'a [RuleSpec],
    until: Time,
    /// Each body's label to the indices of its segments, in time order.
    segments: HashMap<String, Vec<usize>>,
    /// Every body label in use.
    labels: HashSet<String>,
    /// The logical body each index is a segment of.
    logical: Vec<String>,
    fired: Vec<u32>,
    candidates: Vec<Option<Cand>>,
    /// Where each `Reading` rule's look along its tower's shots has got to (none for other rules).
    cursors: Vec<Option<Cursor>>,
    /// The towers whose clock the firing being applied changed (by label).
    scheduled: HashSet<String>,
    /// Firings the rule `Fired` chain has made certain.
    pending: Vec<Cand>,
    firings: Vec<Firing>,
    work: Work,
}

impl<'a> State<'a> {
    fn new(scene: SceneSpec, rules: &'a [RuleSpec], until: Time) -> Self {
        let mut segments: HashMap<String, Vec<usize>> = HashMap::new();
        let mut logical = Vec::with_capacity(scene.bodies.len());
        for (n, body) in scene.bodies.iter().enumerate() {
            segments.entry(body.label.clone()).or_default().push(n);
            logical.push(body.label.clone());
        }
        let labels = scene.bodies.iter().map(|b| b.label.clone()).collect();
        Self {
            scene,
            rules,
            until,
            segments,
            labels,
            logical,
            fired: vec![0; rules.len()],
            candidates: vec![None; rules.len()],
            cursors: rules
                .iter()
                .map(|r| matches!(r.when, Condition::Reading { .. }).then(Cursor::default))
                .collect(),
            scheduled: HashSet::new(),
            pending: Vec::new(),
            firings: Vec::new(),
            work: Work::default(),
        }
    }

    fn run(&mut self) -> Result<(), String> {
        if self.rules.is_empty() {
            return Ok(());
        }
        let poses = self.poses()?;
        for j in 0..self.rules.len() {
            self.candidates[j] = self.scan_rule(&poses, j, Time::ZERO)?;
        }
        let mut at_instant = (Time::MIN, 0usize);
        loop {
            // The earliest: by (instant, rule, count).
            let mut best = self.earliest();
            // The readings are looked at up to there, and no further: a shot read out after the
            // earliest firing may be read again under what it makes.
            let horizon = best.map_or(self.until, |(c, _)| c.instant);
            for j in 0..self.rules.len() {
                if self.cursors[j].is_some() && self.candidates[j].is_none() {
                    self.candidates[j] = self.scan_reading(j, horizon)?;
                }
            }
            if self.candidates.iter().flatten().any(|c| best.is_none_or(|(b, _)| c.key() < b.key())) {
                best = self.earliest();
            }
            let Some((cand, from_pending)) = best else { break };
            match from_pending {
                Some(p) => {
                    self.pending.remove(p);
                }
                None => self.candidates[cand.rule] = None,
            }
            if cand.instant > self.until {
                continue;
            }
            if self.firings.len() >= MAX_FIRINGS {
                return Err(format!(
                    "events: more than {MAX_FIRINGS} firings by t = {} s (rule `{}`): a rule that fires every \
                     time is firing too often; give it an `after`, a `repeat` of fewer times or a rarer condition",
                    cand.instant, self.rules[cand.rule].label
                ));
            }
            if cand.instant == at_instant.0 {
                at_instant.1 += 1;
                if at_instant.1 > MAX_CASCADE {
                    return Err(format!(
                        "events: {} firings at t = {} s (rule `{}`) is more than {MAX_CASCADE} at one instant; \
                         a chain of rules fires itself without end, or a rule `Every` fires on a body it moves",
                        at_instant.1, cand.instant, self.rules[cand.rule].label
                    ));
                }
            } else {
                at_instant = (cand.instant, 1);
            }
            self.fire(cand)?;
        }
        Ok(())
    }

    /// The earliest firing waiting: by `(instant, rule, count)`, and whether it is a pending one's index.
    fn earliest(&self) -> Option<(Cand, Option<usize>)> {
        let mut best: Option<(Cand, Option<usize>)> = None;
        for c in self.candidates.iter().flatten() {
            if best.as_ref().is_none_or(|(b, _)| c.key() < b.key()) {
                best = Some((*c, None));
            }
        }
        for (p, c) in self.pending.iter().enumerate() {
            if best.as_ref().is_none_or(|(b, _)| c.key() < b.key()) {
                best = Some((*c, Some(p)));
            }
        }
        best
    }

    fn poses(&self) -> Result<Poses, String> {
        Poses::try_new(&self.scene)
    }

    /// Looks along the shots of rule `j`'s tower, under the scene as it stands, for the first
    /// that becomes past its level among those read out at or before `horizon`.
    fn scan_reading(&mut self, j: usize, horizon: Time) -> Result<Option<Cand>, String> {
        let rule = &self.rules[j];
        let Condition::Reading { tower, channel, level } = &rule.when else { return Ok(None) };
        if rule.repeat.most().is_some_and(|most| self.fired[j] >= most) {
            return Ok(None);
        }
        let line = Shotline::new(&self.scene, tower)?;
        let mut cursor = self.cursors[j].expect("a reading rule has a cursor");
        let mut reads = 0;
        let found = find(&self.scene, &line, &mut cursor, *channel, *level, horizon, &mut reads);
        self.cursors[j] = Some(cursor);
        self.work.readings += reads;
        Ok(found?.and_then(|(_, crossing)| {
            (crossing + rule.after <= self.until).then_some(Cand {
                rule: j,
                crossing,
                instant: crossing + rule.after,
                count: self.fired[j],
            })
        }))
    }

    /// After a firing at `instant`: the readings read out after it are read again. A rule whose
    /// candidate is of a shot read out at or before `instant` keeps it (it is the old history's);
    /// any other whose look has gone past `instant` looks again from the last shot before it.
    fn rewind_readings(&mut self, instant: Time) -> Result<(), String> {
        for j in 0..self.rules.len() {
            let Some(cursor) = self.cursors[j] else { continue };
            if self.candidates[j].is_some_and(|c| c.crossing <= instant) {
                continue;
            }
            let Condition::Reading { tower, .. } = &self.rules[j].when else { continue };
            let line = Shotline::new(&self.scene, tower)?;
            let first = line.first_after(instant)?;
            if cursor.next > first {
                self.candidates[j] = None;
                self.cursors[j] = Some(match first.checked_sub(1) {
                    Some(before) => Cursor { next: before, prev: None, quiet: true },
                    None => Cursor::default(),
                });
            }
        }
        Ok(())
    }

    fn fire(&mut self, cand: Cand) -> Result<(), String> {
        let rule = &self.rules[cand.rule];
        self.fired[cand.rule] += 1;
        let n = self.fired[cand.rule];
        self.firings.push(Firing {
            rule: cand.rule,
            label: rule.label.clone(),
            n,
            crossing: cand.crossing,
            instant: cand.instant,
        });
        let mut affected: HashSet<String> = HashSet::new();
        self.scheduled.clear();
        for (k, action) in rule.then.iter().enumerate() {
            self.apply(action, cand.instant, n, &mut affected).map_err(|why| {
                format!("events: rule `{}`, action {}, at t = {} s: {why}", rule.label, k + 1, cand.instant)
            })?;
        }
        // The rules that follow this one.
        for (j, other) in self.rules.iter().enumerate() {
            if matches!(&other.when, Condition::Fired { rule: label } if *label == rule.label) {
                let waiting = self.pending.iter().filter(|c| c.rule == j).count() as u32;
                let done = other.repeat.most().is_some_and(|most| self.fired[j] + waiting >= most);
                if !done {
                    self.pending.push(Cand {
                        rule: j,
                        crossing: cand.instant,
                        instant: cand.instant + other.after,
                        count: self.fired[j] + waiting,
                    });
                }
            }
        }
        self.rewind_readings(cand.instant)?;
        // A rule on a shot of a tower whose clock changed is found again on the new clock.
        for j in 0..self.rules.len() {
            if let Condition::Shot { tower, .. } = &self.rules[j].when
                && self.scheduled.contains(tower)
                && self.fired[j] == 0
                && !self.candidates[j].is_some_and(|c| c.crossing <= cand.instant)
            {
                let poses = self.poses()?;
                self.candidates[j] = self.scan_rule(&poses, j, cand.instant)?;
            }
        }
        // Scan again the rules the edits can have moved, from this instant: the ones whose
        // condition was already met stay as they are.
        let poses = self.poses()?;
        let coupled =
            self.scene.bodies.iter().any(|b| b.motion.as_live().is_some_and(|l| !l.law.springs.is_empty()));
        for j in 0..self.rules.len() {
            if !self.geometric(j) {
                continue;
            }
            let own = j == cand.rule;
            let exhausted = self.rules[j].repeat.most().is_some_and(|most| self.fired[j] >= most);
            if exhausted {
                self.candidates[j] = None;
                continue;
            }
            if !own {
                if self.candidates[j].is_some_and(|c| c.crossing <= cand.instant) {
                    continue;
                }
                if !(coupled || self.watches(&poses, j, &affected)) {
                    continue;
                }
            }
            self.candidates[j] = self.scan_rule(&poses, j, cand.instant)?;
        }
        Ok(())
    }

    /// Whether rule `j` is found by scanning motion (`Enters`, `Leaves`, `Meet`).
    fn geometric(&self, j: usize) -> bool {
        matches!(
            self.rules[j].when,
            Condition::Enters { .. } | Condition::Leaves { .. } | Condition::Meet { .. }
        )
    }

    fn labels_of(&self, j: usize) -> Vec<&str> {
        match &self.rules[j].when {
            Condition::Enters { body, .. } | Condition::Leaves { body, .. } => vec![body],
            Condition::Meet { a, b, .. } => vec![a, b],
            _ => Vec::new(),
        }
    }

    /// Whether any body rule `j` watches is moved by one of `affected` (itself, or a frame it is in).
    fn watches(&self, poses: &Poses, j: usize, affected: &HashSet<String>) -> bool {
        self.labels_of(j).into_iter().any(|label| {
            affected.contains(label)
                || self.segments.get(label).is_some_and(|segs| {
                    segs.iter().any(|&n| {
                        poses.reachable_bodies(n).into_iter().any(|u| affected.contains(&self.logical[u]))
                    })
                })
        })
    }

    // ---- scanning -------------------------------------------------------------------------

    fn scan_rule(&mut self, poses: &Poses, j: usize, from: Time) -> Result<Option<Cand>, String> {
        let rule = &self.rules[j];
        let candidate = |crossing: Time, fired: u32| Cand {
            rule: j,
            crossing,
            instant: crossing + rule.after,
            count: fired,
        };
        let fired = self.fired[j];
        let found = match &rule.when {
            Condition::At(t) => (*t >= from || from == Time::ZERO).then_some(*t),
            Condition::Shot { tower, k } => self.launch_of(tower, *k)?.filter(|t| *t >= from),
            Condition::Fired { .. } | Condition::Reading { .. } => None,
            Condition::Enters { .. } | Condition::Leaves { .. } | Condition::Meet { .. } => {
                self.scan_motion(poses, j, from)?
            }
        };
        Ok(found.filter(|t| *t + rule.after <= self.until).map(|t| candidate(t, fired)))
    }

    /// The launch of shot `k` of `tower`, `None` for a shot the run does not have.
    fn launch_of(&self, tower: &str, k: u64) -> Result<Option<Time>, String> {
        let Some(n) = self.scene.array.towers.iter().position(|t| t.label == tower) else {
            return Err(format!("`{tower}` is not a tower"));
        };
        let clock = crate::timing::PiecedClock::new(
            &self.scene.array,
            n,
            self.scene.array.instrument_of(n).cycle,
            self.scene.duration,
        )?;
        if clock.count()? <= k {
            return Ok(None);
        }
        Ok(Some(clock.launch(k) + self.scene.array.towers[n].timing.offset))
    }

    fn scan_motion(&mut self, poses: &Poses, j: usize, from: Time) -> Result<Option<Time>, String> {
        let rule = &self.rules[j];
        let view = View { scene: &self.scene, poses, segments: &self.segments };
        let labels = self.labels_of(j);
        // The stretch where every body is there.
        let mut lo = from;
        let mut hi = self.until;
        for label in &labels {
            let Some((start, end)) = view.window(label) else { return Ok(None) };
            lo = later(lo, start);
            hi = earlier(hi, end);
        }
        if lo >= hi {
            return Ok(None);
        }
        let h = |t: Time| -> f64 {
            match &rule.when {
                Condition::Enters { body, region, whole } => {
                    view.position(body, t).map_or(f64::INFINITY, |p| {
                        region.signed_distance(p) + if *whole { view.reach(body) } else { 0.0 }
                    })
                }
                Condition::Leaves { body, region, whole } => {
                    view.position(body, t).map_or(f64::INFINITY, |p| {
                        -(region.signed_distance(p) + if *whole { view.reach(body) } else { 0.0 })
                    })
                }
                Condition::Meet { a, b, distance } => match (view.position(a, t), view.position(b, t)) {
                    (Some(pa), Some(pb)) => {
                        let d = [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]];
                        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - distance
                    }
                    _ => f64::INFINITY,
                },
                _ => f64::INFINITY,
            }
        };
        let bound = |t: Time, limit: Time| -> Result<Bound, String> {
            let mut speed = 0.0;
            let mut until = limit;
            for label in &labels {
                let b = view.bound(label, t, limit)?;
                speed += b.speed;
                until = earlier(until, b.until);
            }
            Ok(Bound { speed, until })
        };
        let mut work = Work::default();
        let mut at = lo;
        // Armed: a condition that already holds must stop holding before it can be met again.
        let found = (|| {
            if h(at) < 0.0 {
                match first_crossing(&h, &bound, at, hi, false, &mut work)? {
                    Some(t) => at = t,
                    None => return Ok(None),
                }
            }
            first_crossing(&h, &bound, at, hi, true, &mut work)
        })();
        self.work.evaluations += work.evaluations;
        found
    }

    // ---- actions --------------------------------------------------------------------------

    /// The index of the segment of `label` an action at `at` is about: the one there then, else
    /// the first one still to come.
    fn current(&self, label: &str, at: Time) -> Result<usize, String> {
        let Some(segs) = self.segments.get(label) else {
            return Err(format!("`{label}` is not a body of the scene"));
        };
        let exists = |n: usize| self.scene.bodies[n].exists();
        if let Some(&n) = segs.iter().rev().find(|&&n| exists(n).0 <= at && at < exists(n).1) {
            return Ok(n);
        }
        if let Some(&n) = segs.iter().find(|&&n| exists(n).0 > at) {
            return Ok(n);
        }
        let last = *segs.last().expect("a body has a segment");
        Err(format!("`{label}` had already vanished, at {} s", exists(last).1))
    }

    /// The number of the tower with this label.
    fn tower(&self, label: &str) -> Result<usize, String> {
        self.scene
            .array
            .towers
            .iter()
            .position(|t| t.label == label)
            .ok_or_else(|| format!("`{label}` is not a tower of the array"))
    }

    /// The array's pieces, made when a rule first writes one.
    fn array_pieces(&mut self) -> &mut crate::pieces::Pieces {
        self.scene.array.pieces.get_or_insert_with(Default::default)
    }

    /// Tower `n`'s pieces.
    fn pieces_of(&mut self, n: usize) -> &mut crate::pieces::TowerPieces {
        self.array_pieces().tower_mut(n)
    }

    fn fresh_label(&self, base: &str) -> String {
        let base: String = base.chars().take(limits::LABEL - 12).collect();
        (2u32..).map(|n| format!("{base}#{n}")).find(|l| !self.labels.contains(l)).expect("a free label")
    }

    /// Splits the body's segment at `at`: the old one stops there and `make` gives the one that
    /// goes on from there. A body that has not appeared yet is changed in place.
    fn split(
        &mut self,
        label: &str,
        n: usize,
        at: Time,
        make: impl FnOnce(&BodySpec) -> Result<BodySpec, String>,
    ) -> Result<(), String> {
        let old = self.scene.bodies[n].clone();
        let mut new = make(&old)?;
        if at <= old.exists().0 {
            new.label = old.label;
            new.appears = old.appears;
            self.scene.bodies[n] = new;
            return Ok(());
        }
        new.label = self.fresh_label(label);
        new.appears = Some(at.seconds());
        new.vanishes = old.vanishes;
        self.scene.bodies[n].vanishes = Some(at.seconds());
        self.labels.insert(new.label.clone());
        self.scene.bodies.push(new);
        let index = self.scene.bodies.len() - 1;
        self.segments.get_mut(label).expect("known").push(index);
        self.logical.push(label.to_owned());
        Ok(())
    }

    fn apply(
        &mut self,
        action: &Action,
        at: Time,
        count: u32,
        affected: &mut HashSet<String>,
    ) -> Result<(), String> {
        if let Some(label) = action.body() {
            affected.insert(label.to_owned());
        }
        match action {
            Action::Spawn(body) => {
                let mut body = (**body).clone();
                if count > 1 {
                    body.label = format!("{}#{count}", body.label);
                }
                if self.labels.contains(&body.label) {
                    return Err(format!("a body called `{}` is already in the scene", body.label));
                }
                if self.scene.bodies.len() >= limits::BODIES {
                    return Err(format!("the scene would hold more than {} bodies", limits::BODIES));
                }
                body.appears = Some(at.seconds());
                if let Motion::Live(live) = &mut body.motion {
                    live.at = at;
                }
                affected.insert(body.label.clone());
                self.labels.insert(body.label.clone());
                self.segments.insert(body.label.clone(), vec![self.scene.bodies.len()]);
                self.logical.push(body.label.clone());
                self.scene.bodies.push(body);
            }
            Action::Schedule { tower, schedule } => {
                let n = self.tower(tower)?;
                let pieces = self.pieces_of(n);
                if pieces.schedule.len() >= crate::pieces::MAX_PIECES {
                    return Err(format!(
                        "tower `{tower}` would hold more than {} schedule pieces",
                        crate::pieces::MAX_PIECES
                    ));
                }
                pieces.schedule.push(crate::pieces::SchedulePiece { at, schedule: (**schedule).clone() });
                crate::pieces::check_joins(&self.scene.array, n, self.scene.duration)?;
                self.scheduled.insert(tower.clone());
            }
            Action::Noise { tower, noise } => {
                let n = self.tower(tower)?;
                let pieces = self.pieces_of(n);
                if pieces.noise.len() >= crate::pieces::MAX_PIECES {
                    return Err(format!(
                        "tower `{tower}` would hold more than {} noise pieces",
                        crate::pieces::MAX_PIECES
                    ));
                }
                pieces.noise.push(crate::pieces::NoisePiece { at, noise: (**noise).clone() });
            }
            Action::Record(on) => {
                let pieces = self.array_pieces();
                if pieces.record.len() >= crate::pieces::MAX_PIECES {
                    return Err(format!(
                        "the record would hold more than {} changes",
                        crate::pieces::MAX_PIECES
                    ));
                }
                pieces.record.push(crate::pieces::RecordPiece { at, on: *on });
            }
            Action::Mark(label) => {
                let pieces = self.array_pieces();
                if pieces.marks.len() >= crate::pieces::MAX_PIECES {
                    return Err(format!(
                        "the dataset would hold more than {} marks",
                        crate::pieces::MAX_PIECES
                    ));
                }
                pieces.marks.push(crate::pieces::Mark { at, label: label.clone() });
            }
            Action::Remove { body } => {
                let n = self.current(body, at)?;
                if at <= self.scene.bodies[n].exists().0 {
                    return Err(format!(
                        "`{body}` is removed before it appears (at {} s)",
                        self.scene.bodies[n].exists().0
                    ));
                }
                self.scene.bodies[n].vanishes = Some(at.seconds());
            }
            Action::Motion { body, motion } => {
                let n = self.current(body, at)?;
                let old = self.scene.bodies[n].clone();
                match (&**motion, &old.motion) {
                    (Motion::Live(live), _) => {
                        let live = Live { at, ..live.clone() };
                        let motion = Motion::Live(live);
                        self.split(body, n, at, |old| {
                            Ok(BodySpec { motion, orientation: None, ..old.clone() })
                        })?;
                    }
                    (new, Motion::Live(_)) => {
                        let new = new.clone();
                        self.split(body, n, at, |old| Ok(BodySpec { motion: new, ..old.clone() }))?;
                    }
                    (new, _) => {
                        let until = at.seconds();
                        self.scene.bodies[n].motion = join(old.motion, new.clone(), until);
                    }
                }
            }
            Action::Impulse { body, impulse, at: point, law } => {
                let n = self.current(body, at)?;
                let old = self.scene.bodies[n].clone();
                if at <= old.exists().0 {
                    return Err(format!("`{body}` has not appeared yet, so there is nothing to strike"));
                }
                let centre = Poses::of(&self.scene, n).position(n, at).to_array();
                let struck = crate::live::impulse_in(
                    &self.scene,
                    &old,
                    at,
                    *impulse,
                    point.unwrap_or(centre),
                    law.clone().unwrap_or_default(),
                )?;
                self.split(body, n, at, |_| Ok(struck))?;
            }
            Action::Material { body, material } => {
                let n = self.current(body, at)?;
                if crate::materials::find(&self.scene.materials, material).is_none() {
                    return Err(format!("`{material}` is not a material of the scene or the library"));
                }
                if self.scene.bodies[n].shape.is_none() {
                    return Err(format!("`{body}` has no shape, so no material to change"));
                }
                let name = material.clone();
                self.split(body, n, at, |old| {
                    let mut new = old.clone();
                    new.shape.as_mut().expect("checked").material = Some(name);
                    Ok(new)
                })?;
            }
            Action::Density { body, field } => {
                let n = self.current(body, at)?;
                let Some(current) = self.scene.bodies[n].shape.as_ref().and_then(|s| s.material.clone())
                else {
                    return Err(format!(
                        "`{body}` has no material, so no density field to change; give it a material first"
                    ));
                };
                let Some(base) = crate::materials::find(&self.scene.materials, &current).cloned() else {
                    return Err(format!("`{current}` is not a material of the scene or the library"));
                };
                if self.scene.materials.len() >= crate::materials::MAX_SCENE_MATERIALS {
                    return Err("the scene would hold more than 255 materials".into());
                }
                let stem: String = base.label.chars().take(limits::LABEL - 12).collect();
                let label = (2u32..)
                    .map(|k| format!("{stem}~{k}"))
                    .find(|l| crate::materials::find(&self.scene.materials, l).is_none())
                    .expect("a free label");
                self.scene.materials.push(crate::materials::MaterialSpec {
                    label: label.clone(),
                    field: field.clone(),
                    ..base
                });
                self.split(body, n, at, |old| {
                    let mut new = old.clone();
                    new.shape.as_mut().expect("has a material").material = Some(label);
                    Ok(new)
                })?;
            }
        }
        Ok(())
    }
}

/// `old` until `until`, then `new`: a [`Motion::Sequence`], flattened onto the one a former
/// switch made (its last piece held to [`FOREVER`]).
fn join(old: Motion, new: Motion, until: f64) -> Motion {
    if let Motion::Sequence(mut pieces) = old {
        if pieces.last().is_some_and(|p| p.until == FOREVER) {
            let k = pieces.len();
            if k >= 2 && pieces[k - 2].until >= until {
                pieces[k - 1].motion = new;
            } else {
                pieces[k - 1].until = until;
                pieces.push(Piece { until: FOREVER, motion: new });
            }
            return Motion::Sequence(pieces);
        }
        return Motion::Sequence(vec![
            Piece { until, motion: Motion::Sequence(pieces) },
            Piece { until: FOREVER, motion: new },
        ]);
    }
    Motion::Sequence(vec![Piece { until, motion: old }, Piece { until: FOREVER, motion: new }])
}

/// The scene as the scan reads it: bodies by label through their segments.
struct View<'a> {
    scene: &'a SceneSpec,
    poses: &'a Poses,
    segments: &'a HashMap<String, Vec<usize>>,
}

impl View<'_> {
    /// When the body is there: from its first segment's start to its last's end.
    fn window(&self, label: &str) -> Option<(Time, Time)> {
        let segs = self.segments.get(label)?;
        let first = self.scene.bodies[*segs.first()?].exists().0;
        let last = self.scene.bodies[*segs.last()?].exists().1;
        Some((first, last))
    }

    /// The segment there at `t`: the last one that has begun.
    fn segment_at(&self, label: &str, t: Time) -> Option<usize> {
        let segs = self.segments.get(label)?;
        segs.iter()
            .rev()
            .copied()
            .find(|&n| self.scene.bodies[n].exists().0 <= t)
            .or_else(|| segs.first().copied())
    }

    fn position(&self, label: &str, t: Time) -> Option<[f64; 3]> {
        let n = self.segment_at(label, t)?;
        Some(self.poses.position(n, t).to_array())
    }

    /// The radius of a sphere about the body's centre that holds all of it, metres.
    fn reach(&self, label: &str) -> f64 {
        self.segments.get(label).map_or(0.0, |segs| {
            segs.iter().map(|&n| crate::starters::reach(&self.scene.bodies[n])).fold(0.0, f64::max)
        })
    }

    /// A speed bound for the body from `t`, valid to an instant at most `limit`: its segment's
    /// there (a stepped live body's, a few seconds on; a pass's before it starts, zero).
    fn bound(&self, label: &str, t: Time, limit: Time) -> Result<Bound, String> {
        let Some(n) = self.segment_at(label, t) else { return Ok(Bound { speed: 0.0, until: limit }) };
        let end = self.scene.bodies[n].exists().1;
        let limit = earlier(limit, end);
        let Some((speed, until)) = self.poses.speed_until(n, t, limit) else {
            return Err(format!(
                "`{label}` ({}) has no bound on its speed, so a rule cannot watch it: a `Step` between \
                 keys jumps, and a body in another body's frame (`In`) is not bounded yet",
                self.scene.bodies[n].motion.kind()
            ));
        };
        Ok(Bound { speed, until })
    }
}

fn later(a: Time, b: Time) -> Time {
    if b > a { b } else { a }
}

fn earlier(a: Time, b: Time) -> Time {
    if b < a { b } else { a }
}
