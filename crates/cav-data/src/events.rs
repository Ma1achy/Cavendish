//! Events and marks as rows, and the record's gaps (TASK-S11-13, `docs/slices/S11.md` §2 "Long
//! runs and events", rows F5 and D6).
//!
//! An [`EventLog`] is what a run did that a model may be asked about: S29's firings (`Spawn`,
//! `Remove`, `Motion`, `Impulse`), its `Mark`s and its `Record(false)` stretches. A window gets
//! the rows **whose interval holds its start** (`[from, to)`), so an event at a window's edge is in
//! exactly one of two neighbouring windows. `Mark(label)` and `Mark(label/end)` pair into one row
//! with a start and an end; a lone mark is an instant.
//!
//! *Where the log comes from.* The scene's own events and marks are TASK-S29-06's. Until they
//! are, a scene has no log of its own ([`EventLog::empty`]) and a caller (a test, a recorded run,
//! S29-06's adapter) builds the log from firings and marks it has with [`EventLog::new`]; the
//! window code does not care where the rows came from.
//!
//! Times are [`Time`]; a row written to the `events` table splits each into its span and its
//! offset (`start_span` and `start`).

use cav_core::time::Time;

/// The label suffix that closes a pair of marks: `label` opens, `label/end` closes.
pub const END_SUFFIX: &str = "/end";

/// What kind of thing happened (the `events.kind` column).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    /// A body came into being.
    Spawn,
    /// A body was taken away.
    Remove,
    /// A body's motion was switched.
    Motion,
    /// An impulse was applied to a body.
    Impulse,
    /// A mark of the scene: a label, an instant or a pair.
    Mark,
    /// The instrument was not recording (`Record(false)`).
    Gap,
}

impl EventKind {
    /// The name written in the `events.kind` column.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Spawn => "spawn",
            Self::Remove => "remove",
            Self::Motion => "motion",
            Self::Impulse => "impulse",
            Self::Mark => "mark",
            Self::Gap => "gap",
        }
    }
}

/// One row of the `events` table.
#[derive(Clone, Debug, PartialEq)]
pub struct EventRow {
    /// What happened.
    pub kind: EventKind,
    /// When it began, on the scene's clock.
    pub start: Time,
    /// When it ended; equal to `start` for an instant.
    pub end: Time,
    /// The index of the body it is about, or -1 for none.
    pub source: i64,
    /// A mark's label, empty for the rest.
    pub label: String,
}

/// A firing of S29's events: the instant a rule did something to a body.
#[derive(Clone, Debug, PartialEq)]
pub struct Firing {
    /// When it fired.
    pub time: Time,
    /// `Spawn`, `Remove`, `Motion` or `Impulse` (others are refused by [`EventLog::new`]).
    pub kind: EventKind,
    /// The body it acted on, from 0.
    pub source: usize,
}

/// A mark: a label put on an instant (`label/end` closes a `label`).
#[derive(Clone, Debug, PartialEq)]
pub struct Mark {
    /// When.
    pub time: Time,
    /// Its label.
    pub label: String,
}

/// A window's events, and when the instrument was not recording.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EventLog {
    /// Every row, by start (then by kind and label, so the order is fixed).
    rows: Vec<EventRow>,
    /// The stretches the instrument was off, `[from, to)`, by start.
    off: Vec<[Time; 2]>,
}

impl EventLog {
    /// A run with no events and no gaps.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// The log of a run's `firings`, `marks` and `off` stretches (`Record(false)` to the next
    /// `Record(true)`, or to the end of time). Marks are paired; each off stretch is also a `gap`
    /// row. A firing of kind `Mark` or `Gap` is not a firing and is dropped.
    #[must_use]
    pub fn new(firings: &[Firing], marks: &[Mark], off: &[[Time; 2]]) -> Self {
        let mut rows: Vec<EventRow> = firings
            .iter()
            .filter(|f| !matches!(f.kind, EventKind::Mark | EventKind::Gap))
            .map(|f| EventRow {
                kind: f.kind,
                start: f.time,
                end: f.time,
                source: f.source as i64,
                label: String::new(),
            })
            .collect();
        rows.extend(pair_marks(marks));
        rows.extend(off.iter().map(|[a, b]| EventRow {
            kind: EventKind::Gap,
            start: *a,
            end: *b,
            source: -1,
            label: String::new(),
        }));
        rows.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.kind.name().cmp(b.kind.name()))
                .then_with(|| a.label.cmp(&b.label))
                .then_with(|| a.source.cmp(&b.source))
        });
        let mut off = off.to_vec();
        off.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        Self { rows, off }
    }

    /// Every row of the log.
    #[must_use]
    pub fn rows(&self) -> &[EventRow] {
        &self.rows
    }

    /// The rows of the window `[from, to)`: those whose start is in it, each in one window only.
    #[must_use]
    pub fn in_window(&self, [from, to]: [Time; 2]) -> Vec<&EventRow> {
        self.rows.iter().filter(|r| r.start >= from && r.start < to).collect()
    }

    /// Whether the instrument is recording at `t`: not inside an off stretch `[from, to)`.
    #[must_use]
    pub fn recording(&self, t: Time) -> bool {
        !self.off.iter().any(|[a, b]| t >= *a && t < *b)
    }

    /// Whether a mark labelled `label` (an instant or a pair) touches the window `[from, to)`,
    /// half-open as [`Self::in_window`] is: a pair `[start, end)` shares time with it when
    /// `start < to` and `end > from`; an instant (`start == end`) is in it when `from <= start < to`.
    /// So a mark at exactly a boundary belongs to one window and not both neighbours, and the label
    /// filter agrees with the rows a window holds.
    #[must_use]
    pub fn overlaps(&self, label: &str, [from, to]: [Time; 2]) -> bool {
        self.rows.iter().any(|r| {
            r.kind == EventKind::Mark
                && r.label == label
                && if r.start == r.end {
                    r.start >= from && r.start < to
                } else {
                    r.start < to && r.end > from
                }
        })
    }
}

/// Pairs marks: each `label` takes the earliest unused `label/end` after it; a mark with no
/// partner is an instant (an unmatched `label/end` keeps its whole label).
fn pair_marks(marks: &[Mark]) -> Vec<EventRow> {
    let mut sorted: Vec<&Mark> = marks.iter().collect();
    sorted.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap_or(std::cmp::Ordering::Equal));
    let mut used = vec![false; sorted.len()];
    let mut rows = Vec::new();
    for (n, open) in sorted.iter().enumerate() {
        if used[n] || open.label.ends_with(END_SUFFIX) {
            continue;
        }
        let close = format!("{}{END_SUFFIX}", open.label);
        let partner = (n + 1..sorted.len())
            .find(|&m| !used[m] && sorted[m].label == close && sorted[m].time >= open.time);
        let end = partner.map_or(open.time, |m| {
            used[m] = true;
            sorted[m].time
        });
        used[n] = true;
        rows.push(EventRow {
            kind: EventKind::Mark,
            start: open.time,
            end,
            source: -1,
            label: open.label.clone(),
        });
    }
    for (n, lone) in sorted.iter().enumerate() {
        if !used[n] {
            rows.push(EventRow {
                kind: EventKind::Mark,
                start: lone.time,
                end: lone.time,
                source: -1,
                label: lone.label.clone(),
            });
        }
    }
    rows
}
