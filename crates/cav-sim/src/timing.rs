//! A tower's shot clock: when each shot of a run is launched, taken or not, however long the run
//! (`docs/slices/S29.md` §2 "Schedules", TASK-S29-03).
//!
//! A [`TowerClock`] answers for any shot `k` (a `u64` counted from the start of the *run*, never
//! of a window) without making the shots before it:
//!
//! - [`TowerClock::launch`] is the schedule's **exact** value rounded **once** to a
//!   [`Time`]. The value is held as a whole number of **ticks of 2⁻⁶⁴ s** in an `i128`
//!   ([`ticks_of`], [`time_of`]): the grid `k · cycle` is `k · m · 2ᵉ` (a cycle is a
//!   dyadic number of seconds, so it is a whole number of ticks), the alternation and the
//!   jitter are sums of such numbers, and nothing rounds until the last step (a jitter draw
//!   finer than a tick, below 2⁻¹² s, is rounded to the nearest tick: within 2⁻⁶⁵ s). Below a span the
//!   plain grid is therefore today's correctly rounded `k as f64 * cycle`, bit for bit.
//! - **Walk jitter** is a running sum, kept exactly in ticks. Each increment is
//!   `cycle + delta · u`, an `f64` of at least a shot (2T ≥ 2⁻⁹ s), so its unit in the last place
//!   is at least 2⁻⁶¹ s and it is a whole number of ticks: it adds without error. A checkpoint
//!   of the sum is kept every [`CHECKPOINT_EVERY`] = 2¹⁶ shots, made lazily the first time a
//!   shot past it is asked for, so a seek costs at most 2¹⁶ additions after the first walk to it.
//! - [`TowerClock::count`] is how many shots the run has; [`TowerClock::range`] the shots
//!   launched in a window; [`TowerClock::taken`] whether the tower takes one (planned gaps, the
//!   daily window and the shots lost, each keyed by the shot's global index).
//!
//! Which shots are the run's: shot `k` is one of them if its **place on the clock** (the grid, or
//! the walk's sum, rounded once) is before the end of the timeline, as it always was. A jittered
//! launch may land after the end.
//!
//! Allowed dependencies: `cav-core` only, and the schedule's types from [`crate::spec`]. The
//! sums are integers: the same bits on every platform and in the page.

use std::ops::Range;
use std::sync::Mutex;
use std::sync::OnceLock;

use cav_core::cadence::{STREAM_JITTER, STREAM_LOSS, unit};
use cav_core::time::Time;

use crate::spec::{JitterKind, JitterModel, ScheduleSpec};

/// How many bits of a second a tick has: a tick is 2⁻⁶⁴ s.
pub const TICK_BITS: u32 = 64;

/// One span ([`cav_core::time::SPAN`], 2²⁰ s) in ticks: 2⁸⁴.
const SPAN_TICKS: i128 = 1 << (TICK_BITS + 20);

/// A walk-jitter checkpoint is kept every this many shots, 2¹⁶ (7,220 for thirty years at 2 s).
pub const CHECKPOINT_EVERY: u64 = 1 << 16;

/// The most shots a walk-jittered clock sums to, 2³¹ (about 2.1 × 10⁹: sixty-eight years at 1 s,
/// and a few minutes of one core). A running sum has no closed form, so reaching shot `k` costs
/// `k` additions the first time; past this a clock says so rather than run for hours.
pub const MAX_WALK_SHOTS: u64 = 1 << 31;

/// 2⁻⁶⁴ as an `f64`, from its bits: no platform maths library is called (the same bits natively and in the page).
const TICK: f64 = f64::from_bits(0x3bf0_0000_0000_0000);

/// The most shots any clock counts: a search past it stops. 2⁶².
const MOST: u64 = 1 << 62;

/// `x` seconds as ticks: exact for every `x` that is a whole number of 2⁻⁶⁴ s (any `f64` of at
/// least 2⁻¹² s is), rounded to the nearest tick (ties to even) otherwise. Saturates at ±2¹²⁰
/// ticks (2⁵⁶ s, past every scene's limit) and is 0 for NaN.
#[must_use]
pub fn ticks_of(x: f64) -> i128 {
    if x.is_nan() || x == 0.0 {
        return 0;
    }
    let bits = x.to_bits();
    let (biased, fraction) = (((bits >> 52) & 0x7ff) as i32, bits & ((1 << 52) - 1));
    let (m, e) = if biased == 0 { (fraction, -1074) } else { (fraction | (1 << 52), biased - 1075) };
    let shift = e + TICK_BITS as i32; // ticks = m · 2^shift
    let magnitude: i128 = if shift >= 0 {
        if shift > 67 { 1 << 120 } else { (i128::from(m) << shift).min(1 << 120) }
    } else if -shift >= 64 {
        0
    } else {
        let s = (-shift) as u32;
        let (whole, rest) = (i128::from(m >> s), m & ((1u64 << s) - 1));
        let half = 1u64 << (s - 1);
        whole + i128::from(rest > half || (rest == half && whole & 1 == 1))
    };
    if x < 0.0 { -magnitude } else { magnitude }
}

/// `t` as ticks: its whole spans exactly, and its offset as [`ticks_of`] (exact for an offset of at
/// least 2⁻¹² s).
#[must_use]
pub fn ticks_of_time(t: Time) -> i128 {
    i128::from(t.span()).saturating_mul(SPAN_TICKS).saturating_add(ticks_of(t.offset()))
}

/// The [`Time`] of `ticks` of 2⁻⁶⁴ s, rounded **once**: whole spans are split off exactly, and
/// the rest (under 2⁸⁴ ticks) is rounded to an `f64` (nearest, ties to even) and scaled by
/// 2⁻⁶⁴, which is exact. Within 2⁻³³ s at any instant.
#[must_use]
pub fn time_of(ticks: i128) -> Time {
    let span = ticks.div_euclid(SPAN_TICKS);
    let rest = ticks.rem_euclid(SPAN_TICKS);
    let span = i64::try_from(span).unwrap_or(if span > 0 { i64::MAX } else { i64::MIN });
    Time::new(span, rest as f64 * TICK)
}

/// A tower's clock for a schedule at a cycle: see the module's documentation. Cheap to make;
/// the walk's checkpoints and the count are made when first asked for. `Sync`, so threads share
/// one.
#[derive(Debug)]
pub struct TowerClock {
    /// The cycle, seconds, and its ticks.
    cycle: f64,
    cycle_ticks: i128,
    /// The alternate cycle, seconds, and its ticks.
    other: Option<(f64, i128)>,
    /// The jitter, if any: its width in seconds, which way, and what it is applied to.
    jitter: Option<(JitterModel, JitterKind, f64)>,
    /// The schedule's own: planned gaps, the daily window, loss and the seed.
    schedule: ScheduleSpec,
    /// Where the clock stops launching shots: the schedule's `end` or the timeline's end,
    /// whichever is sooner.
    duration: Time,
    /// The schedule's `start`, ticks: added to every launch.
    start_ticks: i128,
    /// The schedule's `count`: the most shots, if it names one.
    most: Option<u64>,
    /// The walk's running sum at shots `0, 2¹⁶, 2·2¹⁶, …`, in ticks; made as far as asked.
    checkpoints: Mutex<Vec<i128>>,
    /// The shots the run has, once counted.
    count: OnceLock<Result<u64, String>>,
    /// Where a piece of a tower's clock hands over to the next ([`PiecedClock`]): no shot is
    /// launched at or after it. Held to a launch, not a place (a jittered shot is cut by when it
    /// launches), and rising with the shots, as the launches do.
    cut: Option<Time>,
    /// The run's number of this clock's first shot: 0, or, for a later piece of a tower's clock
    /// ([`PiecedClock`]), the shots the earlier pieces launched. Jitter and loss are keyed by it
    /// and the shot's number here, so the numbering runs on.
    base: u64,
}

impl TowerClock {
    /// The clock of `schedule` for a tower whose cycle is `cycle` seconds, on a timeline of
    /// `duration` seconds.
    #[must_use]
    pub fn new(schedule: &ScheduleSpec, cycle: f64, duration: f64) -> Self {
        Self::piece(schedule, cycle, Time::ZERO, Time::from_seconds(schedule.stop(duration)), None, 0)
    }

    /// A piece of a tower's clock: `schedule` at `cycle`, whose `start` is counted from `origin`
    /// (exactly: an `i128` of ticks), launching no shot whose place is at or after `stop`, and
    /// whose first shot is the run's shot number `base` (jitter and loss are keyed by it), and
    /// which launches nothing at or after `cut` (the next piece's beginning). `end`
    /// and `count` in `schedule` hold as well. [`Self::new`] is the piece from time 0 to the
    /// schedule's stop, numbered from 0.
    #[must_use]
    pub fn piece(
        schedule: &ScheduleSpec,
        cycle: f64,
        origin: Time,
        stop: Time,
        cut: Option<Time>,
        base: u64,
    ) -> Self {
        let stop_of_schedule = schedule.end.map(Time::from_seconds);
        let mut duration = match stop_of_schedule {
            Some(end) if end < stop => end,
            _ => stop,
        };
        // A walk's launch is its place, so the cut is just an earlier end.
        if let Some(cut) = cut
            && matches!(schedule.jitter, Some(j) if j.model == JitterModel::Walk)
            && cut < duration
        {
            duration = cut;
        }
        Self {
            cycle,
            cycle_ticks: ticks_of(cycle),
            other: schedule.alternate.map(|other| (other, ticks_of(other))),
            jitter: schedule.jitter.map(|j| (j.model, j.kind, j.delta)),
            schedule: schedule.clone(),
            duration,
            start_ticks: ticks_of_time(origin) + ticks_of(schedule.start),
            most: schedule.count,
            checkpoints: Mutex::new(vec![0]),
            count: OnceLock::new(),
            cut,
            base,
        }
    }

    /// Whether the jitter is a walk (a running sum).
    fn is_walk(&self) -> bool {
        matches!(self.jitter, Some((JitterModel::Walk, ..)))
    }

    /// The draw of shot `k` that the jitter scales: `u`, or `2u − 1` for symmetric jitter.
    fn draw(&self, k: u64) -> f64 {
        let u = unit(self.schedule.seed, STREAM_JITTER, 0, self.base + k);
        match self.jitter {
            Some((_, JitterKind::Symmetric, _)) => 2.0 * u - 1.0,
            _ => u,
        }
    }

    /// The increment of the walk after shot `k`, ticks: `own + delta · draw`, the `f64` the
    /// scene has always had, as a whole number of ticks (see the module's documentation).
    fn increment(&self, k: u64) -> i128 {
        let own = if k % 2 == 1 { self.other.map_or(self.cycle, |(other, _)| other) } else { self.cycle };
        let delta = self.jitter.map_or(0.0, |(.., delta)| delta);
        ticks_of(own + delta * self.draw(k))
    }

    /// The grid's place of shot `k`, ticks: `k · cycle`, or the two cycles in turn. Saturates.
    fn grid_ticks(&self, k: u64) -> i128 {
        let k = i128::from(k);
        match self.other {
            None => k.saturating_mul(self.cycle_ticks),
            Some((_, other)) => {
                (k / 2).saturating_mul(self.cycle_ticks + other).saturating_add((k % 2) * self.cycle_ticks)
            }
        }
    }

    /// The running sum of the walk at shot `k` (the sum of the first `k` increments), exact.
    /// The first call that reaches a checkpoint makes every checkpoint up to it.
    fn walk_ticks(&self, k: u64) -> i128 {
        let chunk = (k / CHECKPOINT_EVERY) as usize;
        let from = {
            let mut checkpoints = self.checkpoints.lock().expect("a clock's checkpoints are not poisoned");
            while checkpoints.len() <= chunk {
                let made = checkpoints.len() as u64 - 1;
                let start = made * CHECKPOINT_EVERY;
                let mut sum = checkpoints[made as usize];
                for j in start..start + CHECKPOINT_EVERY {
                    sum += self.increment(j);
                }
                checkpoints.push(sum);
            }
            checkpoints[chunk]
        };
        let mut sum = from;
        for j in chunk as u64 * CHECKPOINT_EVERY..k {
            sum += self.increment(j);
        }
        sum
    }

    /// Shot `k`'s place on the clock, ticks: the grid, or the walk's sum. Before the jitter that
    /// moves a shot about its place (grid jitter).
    fn place_ticks(&self, k: u64) -> i128 {
        self.start_ticks + if self.is_walk() { self.walk_ticks(k) } else { self.grid_ticks(k) }
    }

    /// Shot `k`'s place on the clock, rounded once.
    fn place(&self, k: u64) -> Time {
        time_of(self.place_ticks(k))
    }

    /// When the clock launches shot `k` (from 0, of the run): its exact value rounded once. The
    /// grid `k · cycle` (or the two cycles in turn) plus, for jitter about the grid, the shot's
    /// `delta · u` and, for symmetric jitter, the shift of `delta` that keeps every launch at or
    /// after zero; the walk's running sum for walk jitter. **Not for a walk past
    /// [`MAX_WALK_SHOTS`]**: that is summed (slowly) all the same, so ask [`Self::count`] first.
    #[must_use]
    pub fn launch(&self, k: u64) -> Time {
        match self.jitter {
            Some((JitterModel::Grid, kind, delta)) => {
                let late = ticks_of(delta * self.draw(k));
                let shift = if kind == JitterKind::Symmetric { ticks_of(delta) } else { 0 };
                time_of(self.start_ticks + self.grid_ticks(k) + late + shift)
            }
            _ => self.place(k),
        }
    }

    /// Whether shot `k` is one of the run's: its place is before the end of the timeline.
    fn in_run(&self, k: u64) -> bool {
        self.place(k) < self.duration && self.cut.is_none_or(|cut| self.launch(k) < cut)
    }

    /// How many shots the run has: those whose place is before the end of the timeline (see the
    /// module's documentation). Exact: found by bisection on the exact place for the grid kinds,
    /// and by the checkpoints for a walk.
    ///
    /// # Errors
    /// When a walk-jittered run has more than [`MAX_WALK_SHOTS`] shots.
    pub fn count(&self) -> Result<u64, String> {
        self.count.get_or_init(|| self.counted().map(|n| n.min(self.most.unwrap_or(u64::MAX)))).clone()
    }

    fn counted(&self) -> Result<u64, String> {
        if self.is_walk() {
            // The first checkpoint at or past the end bounds the count; the last stretch is
            // scanned, one increment a step.
            // A `count` bounds the scan: the run is at most that many shots, so the sum is never
            // taken past them (a ten-shot walk on a decade-long timeline costs ten additions).
            let cap = self.most.unwrap_or(u64::MAX);
            if cap == 0 {
                return Ok(0);
            }
            // A run that ends inside the first chunk is found by scanning, one increment a step,
            // with no checkpoint made: a piece of two shots costs two increments, not a chunk's
            // 2¹⁶ (a tower with a thousand pieces counts each of them).
            {
                let (mut k, mut sum) = (0u64, 0i128);
                while k < cap.min(CHECKPOINT_EVERY) && time_of(self.start_ticks + sum) < self.duration {
                    sum += self.increment(k);
                    k += 1;
                }
                if k < CHECKPOINT_EVERY || k >= cap {
                    return Ok(k);
                }
            }
            let mut chunk = 1usize;
            loop {
                let first = chunk as u64 * CHECKPOINT_EVERY;
                if first >= cap {
                    // Past the cap: the count is at most `cap`, found from the checkpoint before.
                    let mut k = first - CHECKPOINT_EVERY;
                    let mut sum = self.checkpoints.lock().expect("not poisoned")[chunk - 1];
                    while k < cap && time_of(self.start_ticks + sum) < self.duration {
                        sum += self.increment(k);
                        k += 1;
                    }
                    return Ok(k);
                }
                if first > MAX_WALK_SHOTS {
                    return Err(format!(
                        "a walk-jittered schedule is summed shot by shot, and this run has more than the \
                         {MAX_WALK_SHOTS} shots that can be reached; read a shorter timeline or use jitter about \
                         a grid"
                    ));
                }
                self.walk_ticks(first); // makes the checkpoint
                let sum = self.checkpoints.lock().expect("not poisoned")[chunk];
                if time_of(self.start_ticks + sum) >= self.duration {
                    if chunk == 0 {
                        return Ok(0);
                    }
                    // The sum is at or past the end at shot `first`; the count is the first shot
                    // at or past it, found from the checkpoint before.
                    let mut k = first - CHECKPOINT_EVERY;
                    let mut sum = self.checkpoints.lock().expect("not poisoned")[chunk - 1];
                    while k < cap && time_of(self.start_ticks + sum) < self.duration {
                        sum += self.increment(k);
                        k += 1;
                    }
                    return Ok(k);
                }
                chunk += 1;
            }
        }
        // Grid kinds: places rise, so double until one is past the end, then bisect.
        if !self.in_run(0) {
            return Ok(0);
        }
        let mut high = 1u64;
        while self.in_run(high) {
            if high >= MOST {
                return Ok(MOST);
            }
            high *= 2;
        }
        let (mut low, mut high) = (high / 2, high); // in_run(low), !in_run(high)
        while high - low > 1 {
            let mid = low + (high - low) / 2;
            if self.in_run(mid) { low = mid } else { high = mid }
        }
        Ok(high)
    }

    /// The first shot `k` of the run, `k < count`, for which `before(launch(k))` is false: the
    /// launches rise, so this is one bisection. `count` if there is none.
    ///
    /// # Errors
    /// As [`Self::count`].
    pub fn first_where(&self, before: impl Fn(Time) -> bool) -> Result<u64, String> {
        let (mut low, mut high) = (0u64, self.count()?);
        while low < high {
            let mid = low + (high - low) / 2;
            if before(self.launch(mid)) { low = mid + 1 } else { high = mid }
        }
        Ok(low)
    }

    /// The shots of the run launched in `[from, to)`: one stretch, since the launches rise.
    ///
    /// # Errors
    /// As [`Self::count`].
    pub fn range(&self, from: Time, to: Time) -> Result<Range<u64>, String> {
        let first = self.first_where(|launch| launch < from)?;
        let end = self.first_where(|launch| launch < to)?;
        Ok(first..end.max(first))
    }

    /// The shots `range` of the run and their launches, in order: `(k, launch(k))`. One seek
    /// to the first shot, then the walk's sum is carried along, so a window of a walk costs
    /// its length and not its length times a checkpoint's stretch. The same times as
    /// [`Self::launch`], bit for bit.
    pub fn launches(&self, range: Range<u64>) -> impl Iterator<Item = (u64, Time)> + '_ {
        let mut sum = if self.is_walk() && !range.is_empty() { self.walk_ticks(range.start) } else { 0 };
        range.map(move |k| {
            if self.is_walk() {
                let at = time_of(self.start_ticks + sum);
                sum += self.increment(k);
                (k, at)
            } else {
                (k, self.launch(k))
            }
        })
    }

    /// Whether the schedule itself fires shot `k`, which launches at `launch`: it is inside the
    /// planned pattern and the daily window. The same for every tower of this cycle.
    #[must_use]
    pub fn planned_at(&self, k: u64, launch: Time) -> bool {
        let schedule = &self.schedule;
        let in_pattern = schedule.gaps.is_none_or(|gaps| (k % u64::from(gaps.period)) < u64::from(gaps.on));
        in_pattern
            && (schedule.window.is_none() && schedule.windows.is_empty()
                || schedule.all_windows().any(|window| {
                    let phase = launch.rem(window.period) - window.start;
                    // The window may run past the end of the period into the next.
                    (0.0..window.length).contains(&phase) || phase + window.period < window.length
                }))
    }

    /// [`Self::planned_at`] for shot `k` at its own launch.
    #[must_use]
    pub fn planned(&self, k: u64) -> bool {
        self.planned_at(k, self.launch(k))
    }

    /// Whether tower `tower` (from 0) takes shot `k`, launched at `launch`: [`Self::planned_at`],
    /// and not lost (each tower loses its own, keyed by the seed, the tower and the shot).
    #[must_use]
    pub fn taken_at(&self, tower: usize, k: u64, launch: Time) -> bool {
        self.planned_at(k, launch)
            && (self.schedule.loss == 0.0
                || unit(self.schedule.seed, STREAM_LOSS, tower as u64, self.base + k) >= self.schedule.loss)
    }

    /// [`Self::taken_at`] for shot `k` at its own launch.
    #[must_use]
    pub fn taken(&self, tower: usize, k: u64) -> bool {
        self.taken_at(tower, k, self.launch(k))
    }
}

/// One stretch of a tower's clock: a schedule from `origin`, until the next stretch begins or the
/// timeline ends (see [`PiecedClock`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ClockPiece {
    /// Where the piece's `start` is counted from, on the scene's clock.
    pub origin: Time,
    /// The timeline's end.
    pub stop: Time,
    /// Where the next piece begins, if there is one: no shot of this piece is launched at or after it.
    pub cut: Option<Time>,
    /// The piece's schedule.
    pub schedule: ScheduleSpec,
}

/// The stretches of tower `tower`'s clock: the tower's own schedule until its first piece, then
/// each [`crate::pieces::SchedulePiece`] ([`crate::pieces::next_schedule`]) until the next. One
/// stretch for a tower with no pieces.
#[must_use]
pub fn clock_pieces(array: &crate::spec::ArraySpec, tower: usize, duration: f64) -> Vec<ClockPiece> {
    let end = Time::from_seconds(duration);
    let pieces = array.schedule_pieces(tower);
    let mut made = Vec::with_capacity(pieces.len() + 1);
    let mut schedule = array.schedule_of(tower);
    let mut origin = Time::ZERO;
    for piece in pieces {
        made.push(ClockPiece { origin, stop: end, cut: Some(piece.at), schedule: schedule.clone() });
        schedule = crate::pieces::next_schedule(&schedule, piece);
        origin = piece.at;
    }
    made.push(ClockPiece { origin, stop: end, cut: None, schedule });
    made
}

/// What a join of two pieces may fall short of a shot by: the resolver's bracket, 2⁻³⁰ s
/// (`2.0_f64.powi(-30)`, written out because `powi` is not `const`).
const JOIN_SLACK: f64 = 9.313_225_746_154_785e-10;

/// A tower's clock as the rules leave it: [`TowerClock`]s one after another, the shots numbered
/// on from one to the next (`docs/slices/S29.md` §2 "Events", row E6). For a tower with no pieces it
/// is its one [`TowerClock`], numbered from 0, and every answer is that clock's bit for bit.
///
/// The shots of a piece are those its clock launches before it stops; the first shot of the next
/// piece is the run's shot number of the first's count. Launches are taken to rise from one piece
/// to the next: a piece's last (jittered) launch may not pass the next piece's first. That is
/// **checked**, not hoped: `pieces::check_joins` ([`Self::short_join`]) refuses a piece whose first
/// launch is less than a shot, 2T, after the last launch before it, and a launch that is earlier
/// than the one before it is a gap under 2T; so a scene that passes `validate` (or whose rules
/// resolve) has rising launches and `first_where` is a valid bisection.
#[derive(Debug)]
pub struct PiecedClock {
    pieces: Vec<TowerClock>,
    /// The run's number of each piece's first shot, and, last, of the shot after the last piece's.
    bases: Vec<u64>,
}

impl ClockPiece {
    /// Where the piece ends: the next one's beginning, or the timeline's end.
    #[must_use]
    pub fn until(&self) -> Time {
        match self.cut {
            Some(cut) if cut < self.stop => cut,
            _ => self.stop,
        }
    }
}

impl PiecedClock {
    /// The clock of tower `tower` (from 0) of `array` on a timeline of `duration` seconds, at
    /// `cycle` seconds a shot.
    ///
    /// # Errors
    /// When an earlier piece's shots cannot be counted ([`TowerClock::count`]).
    pub fn new(
        array: &crate::spec::ArraySpec,
        tower: usize,
        cycle: f64,
        duration: f64,
    ) -> Result<Self, String> {
        Self::of(&clock_pieces(array, tower, duration), cycle)
    }

    /// The clock of these stretches, at `cycle` seconds a shot.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn of(stretches: &[ClockPiece], cycle: f64) -> Result<Self, String> {
        let mut pieces = Vec::with_capacity(stretches.len());
        let mut bases = vec![0u64];
        for stretch in stretches {
            let base = *bases.last().expect("a base");
            let clock =
                TowerClock::piece(&stretch.schedule, cycle, stretch.origin, stretch.stop, stretch.cut, base);
            let more = if pieces.len() + 1 < stretches.len() { clock.count()? } else { 0 };
            bases.push(base.saturating_add(more));
            pieces.push(clock);
        }
        Ok(Self { pieces, bases })
    }

    /// How many shots the run has, in all the pieces.
    ///
    /// # Errors
    /// As [`TowerClock::count`].
    pub fn count(&self) -> Result<u64, String> {
        let last = self.pieces.len() - 1;
        Ok(self.bases[last].saturating_add(self.pieces[last].count()?))
    }

    /// The piece shot `k` of the run is in, and its number in that piece.
    fn locate(&self, k: u64) -> (usize, u64) {
        let piece = self.bases[..self.pieces.len()].partition_point(|&base| base <= k).saturating_sub(1);
        (piece, k - self.bases[piece])
    }

    /// When the clock launches shot `k` of the run.
    #[must_use]
    pub fn launch(&self, k: u64) -> Time {
        let (piece, local) = self.locate(k);
        self.pieces[piece].launch(local)
    }

    /// The first shot `k`, `k < count`, for which `before(launch(k))` is false (`count` if none):
    /// the launches rise, so this is one bisection.
    ///
    /// # Errors
    /// As [`Self::count`].
    pub fn first_where(&self, before: impl Fn(Time) -> bool) -> Result<u64, String> {
        let (mut low, mut high) = (0u64, self.count()?);
        while low < high {
            let mid = low + (high - low) / 2;
            if before(self.launch(mid)) { low = mid + 1 } else { high = mid }
        }
        Ok(low)
    }

    /// The shots of the run launched in `[from, to)`.
    ///
    /// # Errors
    /// As [`Self::count`].
    pub fn range(&self, from: Time, to: Time) -> Result<Range<u64>, String> {
        let first = self.first_where(|launch| launch < from)?;
        let end = self.first_where(|launch| launch < to)?;
        Ok(first..end.max(first))
    }

    /// The shots `range` of the run and their launches, in order: `(k, launch(k))`, a piece's walk
    /// carried along as [`TowerClock::launches`] does.
    pub fn launches(&self, range: Range<u64>) -> impl Iterator<Item = (u64, Time)> + '_ {
        self.pieces.iter().enumerate().flat_map(move |(n, clock)| {
            let base = self.bases[n];
            let end = if n + 1 < self.pieces.len() { range.end.min(self.bases[n + 1]) } else { range.end };
            let (from, to) = (range.start.max(base) - base, end.saturating_sub(base));
            let local = if from < to { from..to } else { 0..0 };
            clock.launches(local).map(move |(k, launch)| (base + k, launch))
        })
    }

    /// Whether tower `tower` takes shot `k` of the run, launched at `launch`
    /// ([`TowerClock::taken_at`] of its piece).
    #[must_use]
    pub fn taken_at(&self, tower: usize, k: u64, launch: Time) -> bool {
        let (piece, local) = self.locate(k);
        self.pieces[piece].taken_at(tower, local, launch)
    }

    /// The first place where a piece's first launch is less than `shot` seconds after the last
    /// launch before it, as `(index of the piece, its first launch, the gap in seconds)`: two shots
    /// of one tower would then be in flight together. A piece with no shots is passed over, and the
    /// gap is allowed `2⁻³⁰ s` (the resolver's bracket) under `shot` for the rounding of a piece that
    /// begins at a readout.
    ///
    /// # Errors
    /// As [`Self::count`].
    pub fn short_join(&self, shot: f64) -> Result<Option<(usize, Time, f64)>, String> {
        let mut last: Option<Time> = None;
        for (n, clock) in self.pieces.iter().enumerate() {
            let shots = clock.count()?;
            if shots == 0 {
                continue;
            }
            if let Some(before) = last {
                let first = clock.launch(0);
                let gap = first.since(before);
                if gap < shot - JOIN_SLACK {
                    return Ok(Some((n, first, gap)));
                }
            }
            last = Some(clock.launch(shots - 1));
        }
        Ok(None)
    }

    /// How many pieces there are: 1 for a tower the rules did not touch.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Never: a clock has at least one piece.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{GapSpec, JitterSpec, WindowSpec};

    fn plain() -> ScheduleSpec {
        ScheduleSpec::default()
    }

    fn walk(delta: f64, kind: JitterKind) -> ScheduleSpec {
        ScheduleSpec {
            jitter: Some(JitterSpec { model: JitterModel::Walk, kind, delta }),
            seed: 11,
            ..plain()
        }
    }

    /// Criterion, written before measuring: `ticks_of` is exact for a number of seconds that is
    /// a whole number of ticks (every `f64` from 2⁻¹² s up to 2⁴⁰ s here), and `time_of` its inverse
    /// to the Time's one rounding: `time_of(ticks_of(x))` is `x` for a time under a span, bit for
    /// bit, and `Time::from_seconds(x)` for a larger one within 2⁻³³ s. Control: a time rounded
    /// to a millisecond tick (the design not taken) moves 1.46 s.
    #[test]
    fn ticks_and_times_round_trip() {
        let mut x = 0.003_f64;
        while x < 1.0e6 {
            assert_eq!(ticks_of(x) as f64 * TICK, x, "{x}");
            assert_eq!(time_of(ticks_of(x)), Time::from_seconds(x), "{x}");
            assert_eq!(time_of(ticks_of(x)).offset().to_bits(), x.to_bits());
            x = x * 1.37 + 0.001;
        }
        for x in [1.46, 3.0, 0.25, 2.0, 1.0e9 + 0.5] {
            assert_eq!(time_of(ticks_of(x)).since(Time::from_seconds(x)), 0.0, "{x}");
        }
        assert_eq!(ticks_of(-1.5), -(3 << 63));
        assert_eq!(time_of(-ticks_of(2.0)), Time::from_seconds(-2.0));
        assert_ne!(
            (1.46_f64 * 1000.0).round() / 1000.0,
            1.46_f64 + 1e-12,
            "control: a 1 ms tick is a different time"
        );
        // Below a tick: rounded to the nearest, ties to even.
        assert_eq!(ticks_of(f64::MIN_POSITIVE), 0);
        assert_eq!(ticks_of(f64::NAN), 0);
        // Ties go to the even tick: half a tick is 0, one and a half is 2, two and a half is 2.
        let ties = [0.5, 1.5, 2.5, 3.5].map(|n| ticks_of(n * TICK));
        assert_eq!(ties, [0, 2, 2, 4]);
        assert_ne!(ties, [1, 2, 3, 4], "control: round-half-up would differ");
    }

    /// Criterion, written before measuring: below a span the plain grid is today's
    /// `k as f64 * cycle`, bit for bit, for 10⁵ shots of several cycles; past a span it is
    /// `Time::from_periods(k, cycle)` (the product formed exactly and rounded once), and
    /// `count()` is the exact count. Control: summing the cycle shot by shot in `f64` (a
    /// running sum) misses the product at 10⁵ shots of 1.46 s.
    #[test]
    fn the_plain_grid_is_the_product_rounded_once() {
        for cycle in [2.0, 1.46, 3.0, 0.25, 0.1, 0.3] {
            let clock = TowerClock::new(&plain(), cycle, 1.0e6);
            for k in (0..100_000u64).step_by(7) {
                assert_eq!(clock.launch(k).seconds().to_bits(), (k as f64 * cycle).to_bits(), "{cycle} {k}");
                assert_eq!(clock.launch(k), Time::from_periods(k as i64, cycle));
            }
            let far = TowerClock::new(&plain(), cycle, 3.0e8);
            for k in [1u64 << 20, 123_456_789] {
                assert_eq!(far.launch(k), Time::from_periods(k as i64, cycle), "{cycle} {k}");
            }
        }
        let mut sum = 0.0_f64;
        for _ in 0..100_000 {
            sum += 1.46;
        }
        assert!((sum - 100_000.0 * 1.46).abs() > 1e-10, "control: a running sum drifts");
    }

    /// Criterion, written before measuring: the walk's launch at shot `k`, by checkpoints, is
    /// the running sum of the increments, as exact integers, bit for bit, at 2,000 random `k`
    /// to 3 · 2¹⁶ + 5 (past three checkpoints), in any order of asking. The test's sum is made
    /// independently: `x · 2⁶⁴ as i128` of the `f64` increment. Control: an `f64` running sum of
    /// the same increments is not the exact sum's time at the last shot.
    /// Review of PR 414, round 3, IMPORTANT 1. Criterion, written before the fix: counting a
    /// walk-jittered run that ends inside the first chunk of 2¹⁶ shots makes **no checkpoint** (the
    /// work is the shots' own increments, not a chunk's), and the count is the one the chunked path
    /// gives. Control: the same walk on a timeline long enough to pass the first chunk does make
    /// one (so the counter of checkpoints sees the chunked path), and the short counts equal the
    /// counts found by launching shot by shot.
    #[test]
    fn counting_a_short_walk_makes_no_checkpoint() {
        for duration in [0.0, 3.0, 8.0, 41.0, 1000.0] {
            let clock = TowerClock::new(&walk(0.1, JitterKind::Positive), 2.0, duration);
            let n = clock.count().unwrap();
            assert_eq!(
                clock.checkpoints.lock().unwrap().len(),
                1,
                "a run of {n} shots makes no checkpoint (duration {duration})"
            );
            // The same count by the definition: the shots whose place is before the end.
            let by_hand = (0..).take_while(|&k| clock.place(k) < Time::from_seconds(duration)).count() as u64;
            assert_eq!(n, by_hand, "duration {duration}");
        }
        let long = TowerClock::new(&walk(0.1, JitterKind::Positive), 2.0, 5.0 * CHECKPOINT_EVERY as f64);
        let _ = long.count().unwrap();
        assert!(long.checkpoints.lock().unwrap().len() > 1, "a long run does use its checkpoints");
    }

    #[test]
    fn a_walk_is_its_exact_sum_through_the_checkpoints() {
        let schedule = walk(0.6, JitterKind::Symmetric);
        let clock = TowerClock::new(&schedule, 2.0, 1.0e12);
        let last = 3 * CHECKPOINT_EVERY + 5;
        let mut exact = Vec::with_capacity(last as usize + 1);
        let (mut sum, mut float) = (0i128, 0.0f64);
        for k in 0..=last {
            exact.push(sum);
            let draw = 2.0 * unit(schedule.seed, STREAM_JITTER, 0, k) - 1.0;
            let step = 2.0 + 0.6 * draw;
            assert_eq!((step * 2f64.powi(64)).fract(), 0.0);
            sum += (step * 2f64.powi(64)) as i128;
            float += step;
        }
        // Asked in a scrambled order: the later seeks make the checkpoints the earlier ones use.
        let mut k = 12_345u64;
        for _ in 0..2_000 {
            k = k.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407)
                % (last + 1);
            assert_eq!(clock.launch(k), time_of(exact[k as usize]), "shot {k}");
        }
        assert_eq!(clock.launch(last), time_of(exact[last as usize]));
        assert_ne!(Time::from_seconds(float), time_of(exact[last as usize]), "control: the f64 sum differs");
    }

    /// Criterion, written before measuring: a run's count is exact. For the grid kinds at 2, 1.46,
    /// 3 and 0.25 s over a duration of 10⁷ s the count is the smallest `n` with the rounded
    /// `n · cycle ≥ duration`, found here by scanning from the closed-form estimate; for a walk
    /// it is the first shot whose running sum is at or past the end, found here by summing
    /// every increment. Control: the count one less is not the count.
    #[test]
    fn the_count_is_the_first_shot_past_the_end() {
        for cycle in [2.0, 1.46, 3.0, 0.25] {
            let duration = 1.0e7;
            let clock = TowerClock::new(&plain(), cycle, duration);
            let count = clock.count().unwrap();
            let guess = (duration / cycle) as u64;
            let n = (guess.saturating_sub(3)..).find(|&n| n as f64 * cycle >= duration).unwrap();
            assert_eq!(count, n, "{cycle}");
            assert!(Time::from_periods(count as i64 - 1, cycle) < Time::from_seconds(duration));
            assert_ne!(count - 1, n, "control");
        }
        let schedule = walk(0.5, JitterKind::Positive);
        let duration = 3.0e5; // about 1.2 × 10⁵ shots: past one checkpoint
        let clock = TowerClock::new(&schedule, 2.0, duration);
        let mut sum = 0i128;
        let mut k = 0u64;
        while time_of(sum) < Time::from_seconds(duration) {
            let step = 2.0 + 0.5 * unit(schedule.seed, STREAM_JITTER, 0, k);
            sum += (step * 2f64.powi(64)) as i128;
            k += 1;
        }
        assert!(k > CHECKPOINT_EVERY);
        assert_eq!(clock.count().unwrap(), k, "count of the walk");
        assert_ne!(clock.count().unwrap(), k - 1, "control");
    }

    /// Criterion, written before measuring: a window `[from, to)` is the shots whose launch is in
    /// it: `range` agrees with a scan of every launch, for each kind of schedule, at many
    /// windows; the windows tile the run (their ranges abut, and cover `0..count`). Control: a
    /// range found with launches numbered from the window's start gives other shots.
    #[test]
    fn a_range_is_the_shots_launched_in_it() {
        let kinds = [
            plain(),
            ScheduleSpec { alternate: Some(2.5), ..plain() },
            ScheduleSpec {
                jitter: Some(JitterSpec {
                    model: JitterModel::Grid,
                    kind: JitterKind::Symmetric,
                    delta: 0.4,
                }),
                seed: 3,
                ..plain()
            },
            walk(0.4, JitterKind::Positive),
        ];
        for schedule in &kinds {
            let clock = TowerClock::new(schedule, 2.0, 2000.0);
            let count = clock.count().unwrap();
            let all: Vec<Time> = (0..count).map(|k| clock.launch(k)).collect();
            let cuts = [0.0, 1.0, 17.3, 400.0, 999.9, 1500.0, 2000.0, 2500.0];
            for pair in cuts.windows(2) {
                let (from, to) = (Time::from_seconds(pair[0]), Time::from_seconds(pair[1]));
                let want: Vec<u64> =
                    (0..count).filter(|&k| all[k as usize] >= from && all[k as usize] < to).collect();
                let got = clock.range(from, to).unwrap();
                assert_eq!(got.clone().collect::<Vec<_>>(), want, "{schedule:?} {pair:?}");
            }
            let tiles: Vec<_> = cuts
                .windows(2)
                .map(|p| clock.range(Time::from_seconds(p[0]), Time::from_seconds(p[1])).unwrap())
                .collect();
            assert!(tiles.windows(2).all(|p| p[0].end == p[1].start));
            assert_eq!(tiles[0].start, 0);
            assert!(
                tiles.last().unwrap().end
                    >= count.min(clock.first_where(|l| l < Time::from_seconds(2500.0)).unwrap())
            );
        }
        // Control: the window [400, 1500) numbered from its own start is not the same shots.
        let clock = TowerClock::new(&plain(), 2.0, 2000.0);
        let right = clock.range(Time::from_seconds(400.0), Time::from_seconds(1500.0)).unwrap();
        assert_eq!(right, 200..750);
        assert_ne!(right.start, 0);
    }

    /// Criterion, written before measuring: `launches(range)` yields `(k, launch(k))`, bit for
    /// bit, for each kind of schedule and for a range that starts past a checkpoint of a walk
    /// (65,530 to 65,600) and one that starts at 0; an empty range yields nothing. Control: a clock
    /// that numbered its window from 0 yields other launches at those shots.
    #[test]
    fn launches_are_the_launch_of_each_shot() {
        for schedule in
            [plain(), walk(0.4, JitterKind::Positive), ScheduleSpec { alternate: Some(2.5), ..plain() }]
        {
            let clock = TowerClock::new(&schedule, 2.0, 1.0e12);
            for range in [0..40u64, 65_530..65_600, 7..7] {
                let got: Vec<_> = clock.launches(range.clone()).collect();
                let want: Vec<_> = range.clone().map(|k| (k, clock.launch(k))).collect();
                assert_eq!(got, want, "{schedule:?} {range:?}");
            }
        }
        let clock = TowerClock::new(&walk(0.4, JitterKind::Positive), 2.0, 1.0e12);
        let late: Vec<_> = clock.launches(65_530..65_540).map(|(_, t)| t).collect();
        let from_zero: Vec<_> = clock.launches(0..10).map(|(_, t)| t).collect();
        assert_ne!(late[0], from_zero[0]);
    }

    /// Criterion, written before measuring: the planned pattern and the window go by the global
    /// shot (a 3-of-4 gap pattern removes every fourth shot at any distance; a 100 s window every
    /// 200 s takes what the launch says), and a tower's loss is keyed by `(seed, tower, k)`:
    /// two towers lose different shots, the same tower the same ones whichever way it is asked.
    #[test]
    fn taken_goes_by_the_global_shot() {
        let schedule = ScheduleSpec {
            gaps: Some(GapSpec { on: 3, period: 4 }),
            window: Some(WindowSpec { start: 0.0, length: 100.0, period: 200.0 }),
            loss: 0.3,
            seed: 5,
            ..plain()
        };
        let clock = TowerClock::new(&schedule, 2.0, 1.0e9);
        let far = 123_456_789u64;
        for k in far..far + 400 {
            let launch = clock.launch(k).seconds();
            let in_window = launch.rem_euclid(200.0) < 100.0;
            assert_eq!(clock.planned(k), k % 4 < 3 && in_window, "{k}");
        }
        let (a, b): (Vec<bool>, Vec<bool>) =
            (0..2000).map(|k| (clock.taken(0, k), clock.taken(1, k))).unzip();
        assert_ne!(a, b, "towers lose their own");
        assert_eq!(a, (0..2000).map(|k| clock.taken(0, k)).collect::<Vec<_>>());
        // Control: the pattern numbered from a window's start (k from zero) is another shot's.
        let gaps_only = TowerClock::new(
            &ScheduleSpec { gaps: Some(GapSpec { on: 3, period: 4 }), ..plain() },
            2.0,
            1.0e9,
        );
        assert_eq!(far % 4, 1);
        assert!((far..far + 4).any(|k| gaps_only.planned(k) != ((k - far) % 4 < 3)));
    }
}
