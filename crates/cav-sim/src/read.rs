//! From a scene to what its towers read: the shots, each source's contribution, and their sum.
//!
//! The phase is a sum over sources, so each source's contribution is computed on its own
//! ([`contribution`]) and the signal is their sum in a fixed order: the floor first, then the
//! bodies as the scene lists them. The engine keeps the contributions apart, so that moving one
//! body recomputes that body alone, and the sum is the same bits however it was arrived at.
//!
//! Every shot is read until it stops changing (`Reader::read_to`), and the largest of the
//! estimates that leaves is the signal's own error estimate, in radians.

use cav_core::Vec3;
use cav_core::forward::{Channel, Mass, PHASE_TOLERANCE, Reader, Sign, Slab};
use cav_core::time::Time;
use cav_core::voxel::kernel::{MAX_KERNEL_WORK, TreeBody};

use crate::exact::{ExactBody, ExactBound};
use crate::shape::Representation;
pub use crate::sway_ledger::{SwayLedger, TowerSwayLedger};
use crate::world::store::WorldStore;

use crate::SourceChannel;
use crate::channels::Part;
use crate::{FloorKind, SceneSpec};

/// The most shots a signal is computed for. A scene with more is refused, with the count.
pub const MAX_SHOTS: usize = 2_000_000;

/// The most values (towers × shots) one channel of a signal holds. A source's contribution is
/// three such arrays of `f64`, 96 MiB at this cap, and so is the signal; a scene that asks for
/// more is refused with the numbers before anything is reserved. (A signal that holds its channels
/// apart, for an ambient body, a tone or noise, holds up to four more such arrays.) The schema allows a thousand
/// towers and two million shots: together they would be 48 GB a source.
pub const MAX_SIGNAL_VALUES: usize = 4_000_000;

/// Whether a signal of `towers` towers and `shots` shots is one the engine makes.
///
/// # Errors
/// When it holds more than [`MAX_SIGNAL_VALUES`] values, with the counts.
pub fn fits(towers: usize, shots: usize) -> Result<(), String> {
    match towers.checked_mul(shots) {
        Some(values) if values <= MAX_SIGNAL_VALUES => Ok(()),
        _ => Err(format!(
            "{towers} tower(s) × {shots} shot(s) is more than the {MAX_SIGNAL_VALUES} values a signal holds;              shorten the timeline, lengthen the cycle or use fewer towers"
        )),
    }
}

/// One thing in a scene that has mass or gravitationally coupled wave energy (`TASK-S31-15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SourceId {
    /// The floor.
    Floor,
    /// The world volume's static matter (`crate::world`).
    World,
    /// Body `n` of the scene, from 0.
    Body(usize),
    /// Physically-coupled infrasound emitter `n` of the scene (`spec.emitters[n]`), from 0.
    Emitter(usize),
}

/// Which channel a source's phase is part of: a body's own (`Target` unless the scene says
/// `Ambient`); the floor, world, and acoustic emitters are always `Target` (see [`crate::channels::Channel`]).
#[must_use]
pub fn channel_of(spec: &SceneSpec, source: SourceId) -> SourceChannel {
    match source {
        SourceId::Floor | SourceId::World | SourceId::Emitter(_) => SourceChannel::Target,
        SourceId::Body(n) => spec.bodies[n].channel,
    }
}

/// The sources of a scene, in the order their contributions are summed.
///
/// Acoustic emitters appear only when `physical_coupling` is enabled and their infrasound power
/// is strictly positive, leaving scenes without active physical acoustics unchanged to the bit.
#[must_use]
pub fn sources(spec: &SceneSpec) -> Vec<SourceId> {
    spec.floor
        .iter()
        .map(|_| SourceId::Floor)
        .chain(spec.world.iter().map(|_| SourceId::World))
        .chain((0..spec.bodies.len()).map(SourceId::Body))
        .chain(
            spec.emitters
                .iter()
                .enumerate()
                .filter(|(_, e)| e.has_active_physical_coupling())
                .map(|(n, _)| SourceId::Emitter(n)),
        )
        .collect()
}

/// Control-arm selector for acoustic gravitational coupling (`TASK-S31-15`, `SA-15`).
///
/// Normal forward reads always use [`Self::Physical`]. Control variants intentionally trigger the
/// failure modes catalogued in `docs/research/audio.md` §6.2 to confirm test sensitivity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcousticCouplingControl {
    /// Physical adiabatic air (`c_ad`), RMS pressure, full shell theorem with `-4 pi G delta_rho(d)`,
    /// and zero residue when acoustic physics is off.
    #[default]
    Physical,
    /// Control 1 (`SA-15`): uses isothermal sound speed `c_iso = c_ad / sqrt(gamma)` (`~40 %` error
    /// in `delta_rho = p / c^2`).
    IsothermalSoundSpeedControl,
    /// Control 2 (`SA-15`): uses peak pressure `sqrt(2) * p_rms` in place of RMS (`2x` energy).
    PeakInsteadOfRmsControl,
    /// Control 3 (`SA-15`): drops the local density term `-4 pi G delta_rho(d)` from radial `T_rr`.
    OmitLocalDensityControl,
    /// Control 4 (`SA-15`): injects a tiny non-zero phase residue when acoustic physics is off.
    NonZeroResidueWhenOffControl,
}

/// The shots of a scene: when each tower reads each of its shots out, and which it takes at all.
///
/// **Each tower has its own shots.** A tower flies its own instrument
/// ([`crate::ArraySpec::instrument_of`]): its own cycle and its own 2T. So the towers need not
/// have as many shots as each other, and what is read is ragged, stored flat: tower `d`'s shots
/// are entries `starts[d]..starts[d + 1]` of `clock` and `valid` (CSR). [`Self::count`],
/// [`Self::times`], [`Self::readout`] and the rest take a tower and a shot of that tower, and
/// every caller goes through them.
///
/// `clock` is when the array's clock reads each shot out: the launch the array's schedule gives
/// at the tower's cycle, and the tower's 2T. Tower `d` launches its shot `k` at
/// `clock[starts[d] + k] + offsets[d] − 2T_d` and reads it out at `clock[…] + offsets[d]`. A shot
/// a tower does not take (a planned gap, a lost shot) keeps its place and is marked not valid.
/// Towers that fly the array's instrument have the same clock, shot for shot and bit for bit.
///
/// This is the one source of shot times and of which shots are taken: the read, the timeline's
/// lanes, the flight diagram, the signal plot and every caption that counts shots go by it.
#[derive(Clone, Debug, PartialEq)]
pub struct Shots {
    /// When the array's clock reads each shot out, tower after tower (see `starts`): the launch
    /// plus the tower's 2T, on the scene's clock, however late. They rise within a tower.
    pub clock: Vec<Time>,
    /// Where each tower's shots begin in `clock` and `valid`, and, last, where the last tower's
    /// end: one more entry than there are towers, the first 0.
    pub starts: Vec<usize>,
    /// The run's shot that is each tower's first here, from 0, in the towers' order: 0 for the
    /// whole run, and the first of a window ([`Shots::window`]). Shot indices are the tower's own
    /// **in the run**, so a window numbers its shots as the run does: jitter, loss and noise are
    /// keyed by them.
    pub first: Vec<u64>,
    /// How many shots each tower's whole run has, in the towers' order (those in this window are
    /// [`Shots::count`]); `None` for towers whose run is not counted (shots made [`Shots::together`]).
    pub run: Vec<Option<u64>>,
    /// How much later than its clock each tower reads out, seconds, in the towers' order.
    pub offsets: Vec<f64>,
    /// Whether each tower takes each of its shots, laid out as `clock`.
    pub valid: Vec<bool>,
    /// How long each tower's shot is in flight, seconds: its 2T, from launch to readout.
    pub flights: Vec<f64>,
    /// What a person should know about the schedule: a tower whose offset puts shots outside
    /// the timeline. The signal read from these shots carries them.
    pub warnings: Vec<Warning>,
}

impl Default for Shots {
    /// No towers and no shots.
    fn default() -> Self {
        Self {
            clock: Vec::new(),
            starts: vec![0],
            first: Vec::new(),
            run: Vec::new(),
            offsets: Vec::new(),
            valid: Vec::new(),
            flights: Vec::new(),
            warnings: Vec::new(),
        }
    }
}

/// One shot of one tower, as it is drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flown {
    /// Which shot of the tower's run it is, from 0 (global: a window's first shot is not 0).
    pub k: u64,
    /// When the tower launches it.
    pub launch: Time,
    /// When the tower reads it out: the launch and the tower's 2T.
    pub readout: Time,
    /// Whether the tower takes it.
    pub taken: bool,
}

impl Shots {
    /// Shots that every tower reads out at `times` (readout times on the scene's clock, in the
    /// order given), all of them taken: the towers of `spec` with no offsets, whatever the
    /// scene's own schedule and offsets are. For reading a scene at times of one's choosing; not
    /// the scene's own shots, which are [`shots`].
    #[must_use]
    pub fn together<T: Into<Time>>(spec: &SceneSpec, times: Vec<T>) -> Self {
        let times: Vec<Time> = times.into_iter().map(Into::into).collect();
        let towers = spec.array.towers.len();
        let count = times.len();
        let mut clock = Vec::with_capacity(towers * count);
        for _ in 0..towers {
            clock.extend_from_slice(&times);
        }
        Self {
            valid: vec![true; towers * count],
            starts: (0..=towers).map(|d| d * count).collect(),
            first: vec![0; towers],
            run: vec![None; towers],
            offsets: vec![0.0; towers],
            clock,
            flights: (0..towers).map(|d| 2.0 * spec.array.instrument_of(d).half_sequence).collect(),
            warnings: Vec::new(),
        }
    }

    /// The shots of the run launched in `window = [from, to)` on the scene's clock, every tower's,
    /// as they are in the whole run: the same times, the same shots taken, bit for bit, and
    /// numbered as the run numbers them ([`Self::first`]), so a window is a slice of the whole
    /// (`a_window_is_the_run_s_shots`). A run of decades is read this way, never whole.
    ///
    /// The same bounds as [`shots`], on the window: each tower's shots at most [`MAX_SHOTS`], and
    /// all the towers' at most [`MAX_SIGNAL_VALUES`].
    ///
    /// # Errors
    /// When the window holds more shots than that (with the counts), or a walk-jittered run is too
    /// long to sum to ([`crate::timing::MAX_WALK_SHOTS`]).
    pub fn window(spec: &SceneSpec, [from, to]: [Time; 2]) -> Result<Self, String> {
        build(spec, from, to, |_| Ok(()))
    }

    /// The shots `range` (the run's numbers) of tower `tower` alone, from its `clock`, as the whole
    /// run's: the same launches, the same shots taken, numbered as the run numbers them; every
    /// other tower has no shot. For reading one tower's shots a few at a time under the scene as
    /// it stands (a rule's [`crate::events::Condition::Reading`]): a block read so is the same bits
    /// as those shots in the whole run's read, since a shot is a function of the scene and its own
    /// time and number.
    ///
    /// # Panics
    /// When there is no tower `tower`.
    #[must_use]
    pub fn of_tower(
        spec: &SceneSpec,
        tower: usize,
        clock: &crate::timing::PiecedClock,
        range: std::ops::Range<u64>,
    ) -> Self {
        let towers = spec.array.towers.len();
        let flights: Vec<f64> =
            (0..towers).map(|d| 2.0 * spec.array.instrument_of(d).half_sequence).collect();
        let flight = flights[tower];
        let (mut times, mut valid) = (Vec::new(), Vec::new());
        for (k, launch) in clock.launches(range.clone()) {
            valid.push(clock.taken_at(tower, k, launch));
            times.push(launch + flight);
        }
        let n = times.len();
        let mut first = vec![0; towers];
        first[tower] = range.start;
        Self {
            clock: times,
            starts: (0..=towers).map(|d| if d <= tower { 0 } else { n }).collect(),
            first,
            run: vec![None; towers],
            offsets: spec.array.towers.iter().map(|t| t.timing.offset).collect(),
            valid,
            flights,
            warnings: Vec::new(),
        }
    }

    /// As [`shots`] (when `window` is `None`) or [`Self::window`], running `check(total)` on the
    /// exact shot count **before** reserving `clock` and `valid` so a caller with its own byte cap
    /// (`cav-engine`'s contribution store) refuses without allocating the arrays first.
    ///
    /// # Errors
    /// As [`shots`] / [`Self::window`], or whatever `check` refuses.
    pub fn checked(
        spec: &SceneSpec,
        window: Option<[Time; 2]>,
        check: impl FnOnce(usize) -> Result<(), String>,
    ) -> Result<Self, String> {
        match window {
            None => shots_checked(spec, check),
            Some([from, to]) => build(spec, from, to, check),
        }
    }

    /// How many towers there are.
    #[must_use]
    pub fn towers(&self) -> usize {
        self.offsets.len()
    }

    /// How many shots tower `tower` (from 0) has here, taken or not.
    #[must_use]
    pub fn count(&self, tower: usize) -> usize {
        self.starts[tower + 1] - self.starts[tower]
    }

    /// How many shots there are over every tower: the length of `clock`.
    #[must_use]
    pub fn total(&self) -> usize {
        self.clock.len()
    }

    /// Resident heap bytes owned by this schedule's vectors.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.clock.capacity() * size_of::<Time>()
            + self.starts.capacity() * size_of::<usize>()
            + self.first.capacity() * size_of::<u64>()
            + self.run.capacity() * size_of::<Option<u64>>()
            + self.offsets.capacity() * size_of::<f64>()
            + self.valid.capacity() * size_of::<bool>()
            + self.flights.capacity() * size_of::<f64>()
            + self.warnings.capacity() * size_of::<Warning>()
            + self.warnings.iter().map(|w| w.text.capacity()).sum::<usize>()
    }

    /// The most shots any one tower has: the rows of the padded view of a bundle. Zero with no
    /// towers.
    #[must_use]
    pub fn most(&self) -> usize {
        (0..self.towers()).map(|d| self.count(d)).max().unwrap_or(0)
    }

    /// Tower `tower`'s shots read out on the array's clock (before its offset).
    #[must_use]
    pub fn times(&self, tower: usize) -> &[Time] {
        &self.clock[self.starts[tower]..self.starts[tower + 1]]
    }

    /// Tower `tower`'s 2T, seconds.
    #[must_use]
    pub fn flight(&self, tower: usize) -> f64 {
        self.flights[tower]
    }

    /// The run's index of tower `tower`'s `k`th shot here: [`Self::first`] and `k`.
    #[must_use]
    pub fn global(&self, tower: usize, k: usize) -> u64 {
        self.first[tower] + k as u64
    }

    /// When tower `tower` (from 0) reads its `k`th shot here out. With no offset this is its
    /// clock's time to the bit: adding 0.0 changes nothing.
    #[must_use]
    pub fn readout(&self, tower: usize, k: usize) -> Time {
        self.clock[self.starts[tower] + k] + self.offsets[tower]
    }

    /// Whether tower `tower` takes its `k`th shot here.
    #[must_use]
    pub fn taken(&self, tower: usize, k: usize) -> bool {
        self.valid[self.starts[tower] + k]
    }

    /// Whether tower `tower` takes each of its shots, in shot order.
    #[must_use]
    pub fn taken_all(&self, tower: usize) -> &[bool] {
        &self.valid[self.starts[tower]..self.starts[tower + 1]]
    }

    /// When tower `tower` (from 0) launches its `k`th shot here: its readout less its 2T.
    #[must_use]
    pub fn launch(&self, tower: usize, k: usize) -> Time {
        self.readout(tower, k) - self.flights[tower]
    }

    /// The `k`th shot here of tower `tower` (from 0), as it is drawn.
    #[must_use]
    pub fn flown(&self, tower: usize, k: usize) -> Flown {
        let readout = self.readout(tower, k);
        Flown {
            k: self.global(tower, k),
            launch: readout - self.flights[tower],
            readout,
            taken: self.taken(tower, k),
        }
    }

    /// The shots of tower `tower` (from 0) any part of whose flight is inside `[from, to]`:
    /// launched at or before `to` and read out at or after `from`. One stretch, since the times
    /// rise; found by bisection, so it costs the same for six shots and two million.
    #[must_use]
    pub fn touching(&self, tower: usize, [from, to]: [Time; 2]) -> std::ops::Range<usize> {
        let (offset, flight) = (self.offsets[tower], self.flights[tower]);
        let times = self.times(tower);
        let first = times.partition_point(|time| *time + offset < from);
        let end = times.partition_point(|time| *time + offset - flight <= to);
        first..end.max(first)
    }
}

/// When the array's clock launches each shot of the run, by the scene's schedule at the array's
/// own cycle: a [`crate::timing::TowerClock`]'s launches, made whole (so for a run of at most
/// [`MAX_SHOTS`] shots).
///
/// # Errors
/// As [`most_launches`], or when the run has more shots than the bound.
pub fn launches(spec: &SceneSpec) -> Result<Vec<Time>, String> {
    let cycle = spec.array.instrument.cycle;
    let most = most_launches(spec, cycle)?;
    fits(spec.array.towers.len().max(1), most)?;
    let clock = crate::timing::TowerClock::new(&spec.array.schedule, cycle, spec.duration);
    // One seek and a carried sum: `launch(k)` in a loop would seek from a checkpoint every time.
    Ok(clock.launches(0..clock.count()?).map(|(_, launch)| launch).collect())
}

/// The most shots the schedule can launch on the timeline at a cycle of `cycle` seconds: one
/// every shortest cycle the schedule allows. (For the plain schedule this is the count itself.)
///
/// # Errors
/// When it is more than [`MAX_SHOTS`].
pub fn most_launches(spec: &SceneSpec, cycle: f64) -> Result<usize, String> {
    most_launches_of(spec, &spec.array.schedule, cycle)
}

/// [`most_launches`] for a tower with its own `schedule` (its start, end and count too): the
/// shots between its start and its stop at the shortest cycle it allows, and no more than its
/// `count`.
///
/// # Errors
/// When it is more than [`MAX_SHOTS`].
pub fn most_launches_of(
    spec: &SceneSpec,
    schedule: &crate::ScheduleSpec,
    cycle: f64,
) -> Result<usize, String> {
    let span = (schedule.stop(spec.duration) - schedule.start).max(0.0);
    let by_time = (span / schedule.shortest_cycle(cycle).max(f64::MIN_POSITIVE)).ceil();
    // A `count` bounds it too; written in `f64` so a count past `usize` still compares.
    let most = schedule.count.map_or(by_time, |count| by_time.min(count as f64));
    if !(most.is_finite() && most <= MAX_SHOTS as f64) {
        return Err(format!(
            "the timeline holds {most} shots ({span} s at one every {} s); a signal is computed for at most \
             {MAX_SHOTS}; read a window of it (`Shots::window`, `cav run --from --to`)",
            schedule.shortest_cycle(cycle)
        ));
    }
    Ok(most as usize)
}

/// When the array's clock reads each shot of the array's own instrument out: its launch
/// ([`launches`]) and 2T. A tower with an instrument of its own has its own ([`Shots::times`]).
///
/// # Errors
/// As [`launches`].
pub fn readouts(spec: &SceneSpec) -> Result<Vec<Time>, String> {
    let flight = 2.0 * spec.array.instrument.half_sequence;
    Ok(launches(spec)?.into_iter().map(|launch| launch + flight).collect())
}

/// The scene's shots: each tower's clock (the array's schedule at the tower's own cycle, read
/// out at its own 2T), each tower's offset from it, and which shots each tower takes: those inside
/// the planned pattern and the daily window, less the ones lost (each tower loses its own, keyed
/// by seed, tower and shot).
///
/// **A tower's offset moves its shots and nothing else.** Every shot stays as it was, taken or
/// not, and is read at the tower's own time, either side of the timeline's ends (an offset may
/// be negative: that tower's clock is ahead of the array's). When an offset puts a launch before
/// time zero, or at or after the end of the timeline a shot the array's clock launches before
/// it, the shots carry a warning about that tower, and so does the signal read from them.
///
/// # Errors
/// When a tower could have more than [`MAX_SHOTS`] shots, or the towers together more than
/// [`MAX_SIGNAL_VALUES`]. Every tower's count is taken from the shortest time between launches
/// the schedule allows at its cycle, and their sum checked, before anything is reserved. A run
/// longer than that is read in windows ([`Shots::window`]).
pub fn shots(spec: &SceneSpec) -> Result<Shots, String> {
    shots_checked(spec, |_| Ok(()))
}

fn shots_checked(spec: &SceneSpec, check: impl FnOnce(usize) -> Result<(), String>) -> Result<Shots, String> {
    let instruments = spec.array.instruments();
    let schedules = spec.array.schedules();
    // Each tower's most, and their sum, before anything is made.
    let mut most = Vec::with_capacity(instruments.len());
    for (tower, (instrument, schedule)) in instruments.iter().zip(&schedules).enumerate() {
        most.push(if spec.array.schedule_pieces(tower).is_empty() {
            most_launches_of(spec, schedule, instrument.cycle)?
        } else {
            // A tower the rules changed the clock of: its pieces' shots, each at the shortest cycle it allows.
            let mut sum = 0usize;
            for piece in crate::timing::clock_pieces(&spec.array, tower, spec.duration) {
                let span = (piece.until().since(piece.origin) - piece.schedule.start).max(0.0);
                let by_time = (span / piece.schedule.shortest_cycle(instrument.cycle).max(f64::MIN_POSITIVE)).ceil();
                let most = piece.schedule.count.map_or(by_time, |count| by_time.min(count as f64));
                if !(most.is_finite() && most <= MAX_SHOTS as f64) {
                    return Err(format!(
                        "a piece of tower {}'s schedule could hold {most} shots; a signal is computed for at most \
                         {MAX_SHOTS}: read a window of it (`Shots::window`, `cav run --from --to`)",
                        tower + 1
                    ));
                }
                sum += most as usize;
            }
            sum
        });
    }
    let budget = most.iter().try_fold(0usize, |sum, n| sum.checked_add(*n)).unwrap_or(usize::MAX);
    if budget > MAX_SIGNAL_VALUES {
        return Err(format!(
            "{} tower(s) with up to {budget} shot(s) between them is more than the {MAX_SIGNAL_VALUES} values a \
             signal holds; shorten the timeline, lengthen the cycle or use fewer towers",
            instruments.len()
        ));
    }
    build(spec, Time::ZERO, Time::MAX, check)
}

/// The shots launched in `[from, to)`: [`Shots::window`], and [`shots`] over the whole run.
fn build(
    spec: &SceneSpec,
    from: Time,
    to: Time,
    check: impl FnOnce(usize) -> Result<(), String>,
) -> Result<Shots, String> {
    use crate::timing::PiecedClock;
    let instruments = spec.array.instruments();
    let schedules = spec.array.schedules();
    let offsets: Vec<f64> = spec.array.towers.iter().map(|tower| tower.timing.offset).collect();
    // Towers of one cycle and one schedule launch together: one clock for each pair (the cycle by
    // its bits). A tower with a schedule of its own has a clock of its own.
    // (The schedule is compared by its bits, as its JSON text: `-0.0` is not `0.0` to a clock.)
    let mut clocks: Vec<(u64, String, PiecedClock)> = Vec::new();
    let mut ranges = Vec::with_capacity(instruments.len());
    let mut budget = 0usize;
    for (tower, (instrument, schedule)) in instruments.iter().zip(&schedules).enumerate() {
        let key = instrument.cycle.to_bits();
        let mut text = serde_json::to_string(schedule).unwrap_or_default();
        let pieces = spec.array.schedule_pieces(tower);
        if !pieces.is_empty() {
            text.push_str(&serde_json::to_string(pieces).unwrap_or_default());
        }
        let at = match clocks.iter().position(|(cycle, own, _)| *cycle == key && *own == text) {
            Some(at) => at,
            None => {
                let clock = PiecedClock::new(&spec.array, tower, instrument.cycle, spec.duration)?;
                clocks.push((key, text, clock));
                clocks.len() - 1
            }
        };
        // A walk is summed shot by shot: refuse a run that could pass the bound before summing.
        if matches!(schedule.jitter, Some(j) if j.model == crate::JitterModel::Walk) {
            let by_time = ((schedule.stop(spec.duration) - schedule.start).max(0.0)
                / schedule.shortest_cycle(instrument.cycle).max(f64::MIN_POSITIVE))
            .ceil();
            let most = schedule.count.map_or(by_time, |count| by_time.min(count as f64));
            if !(most.is_finite() && most <= crate::timing::MAX_WALK_SHOTS as f64) {
                return Err(format!(
                    "a walk-jittered schedule is summed shot by shot, and a timeline of {} s at one shot every {} s \
                     may hold {most} shots, more than the {} that can be reached; shorten the timeline or use jitter \
                     about a grid",
                    spec.duration,
                    schedule.shortest_cycle(instrument.cycle),
                    crate::timing::MAX_WALK_SHOTS
                ));
            }
        }
        let range = clocks[at].2.range(from, to)?;
        let n = range.end - range.start;
        if n > MAX_SHOTS as u64 {
            return Err(format!(
                "the window holds {n} shots of a tower at a cycle of {} s; a signal is computed for at most \
                 {MAX_SHOTS}: read a shorter window",
                instrument.cycle
            ));
        }
        budget += n as usize;
        ranges.push((at, range));
    }
    if budget > MAX_SIGNAL_VALUES {
        return Err(format!(
            "{} tower(s) with {budget} shot(s) between them in the window is more than the {MAX_SIGNAL_VALUES} \
             values a signal holds; read a shorter window",
            instruments.len()
        ));
    }
    check(budget)?;
    let (mut clock, mut valid) = (Vec::with_capacity(budget), Vec::with_capacity(budget));
    let (mut starts, mut first, mut run) = (vec![0], Vec::new(), Vec::new());
    let mut flights = Vec::with_capacity(instruments.len());
    let mut warnings = Vec::new();
    for (tower, instrument) in instruments.iter().enumerate() {
        let (at, range) = &ranges[tower];
        let tower_clock = &clocks[*at].2;
        let flight = 2.0 * instrument.half_sequence;
        for (k, launch) in tower_clock.launches(range.clone()) {
            valid.push(tower_clock.taken_at(tower, k, launch));
            clock.push(launch + flight);
        }
        starts.push(clock.len());
        first.push(range.start);
        run.push(tower_clock.count().ok());
        flights.push(flight);
        let offset = offsets[tower];
        if offset != 0.0 {
            let label = &spec.array.towers[tower].label;
            // The launches rise, so those an offset puts outside are a stretch at one end of the
            // run, found by bisection (the run's, not the window's: one text for every window).
            let (Ok(count), Some(zero), Some(end)) =
                (tower_clock.count(), Some(Time::ZERO), Some(Time::from_seconds(spec.duration)))
            else {
                continue;
            };
            let early = tower_clock.first_where(|launch| launch + offset < zero)?;
            if early > 0 {
                warnings.push(Warning::about(
                    tower,
                    format!(
                        "{label}'s clock is offset by {offset} s: {early} of its {count} shot(s) are launched before \
                         the timeline begins, the first at {} s",
                        tower_clock.launch(0) + offset
                    ),
                ));
            }
            let inside = tower_clock.first_where(|launch| launch < end)?;
            let late = inside - tower_clock.first_where(|launch| launch + offset < end)?.min(inside);
            if late > 0 {
                warnings.push(Warning::about(
                    tower,
                    format!(
                        "{label}'s clock is offset by {offset} s: {late} of its {count} shot(s) are launched at or after \
                         the end of the timeline ({} s), the last at {} s",
                        spec.duration,
                        tower_clock.launch(inside - 1) + offset
                    ),
                ));
            }
        }
    }
    Ok(Shots { clock, starts, first, run, offsets, valid, flights, warnings })
}

/// Something a person should know about a reading, and the tower it is about.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct Warning {
    /// The tower it concerns, from 0 in the scene's order; `None` when it concerns them all.
    pub tower: Option<usize>,
    /// The warning, in words.
    pub text: String,
}

impl Warning {
    /// A warning about every tower.
    #[must_use]
    pub fn general(text: impl Into<String>) -> Self {
        Self { tower: None, text: text.into() }
    }

    /// A warning about tower `tower` (from 0).
    #[must_use]
    pub fn about(tower: usize, text: impl Into<String>) -> Self {
        Self { tower: Some(tower), text: text.into() }
    }

    /// Whether the warning is about tower `tower` (from 0), or about all of them.
    #[must_use]
    pub fn concerns(&self, tower: usize) -> bool {
        self.tower.is_none_or(|own| own == tower)
    }
}

impl std::ops::Deref for Warning {
    type Target = str;
    fn deref(&self) -> &str {
        &self.text
    }
}

impl std::fmt::Display for Warning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

/// How the world was read at one tower: its walk's ledger, the size of its cut and its local
/// expansion (`docs/slices/S5.md` §2 "The walk", "The local expansion"; in a bundle's manifest,
/// TASK-S5-04).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct TowerLedger {
    /// The ledger, radians: the bounds of the nodes read through their expansion, read through
    /// the flight, the two interferometers' added (so it bounds the gradiometer's share, and each
    /// interferometer's). Infinite when the walk stopped with a node it could not accept: in
    /// JSON the string `"inf"`.
    #[serde(with = "crate::json_f64")]
    #[schemars(schema_with = "crate::json_f64::schema")]
    pub ledger: f64,
    /// The octree's nodes read through their expansion.
    pub accepted: usize,
    /// Chunks the walk opened (into their own trees' blocks and leaves).
    pub opened: usize,
    /// The octree's nodes accepted at each level, from the chunks (level 0) up.
    pub per_level: Vec<usize>,
    /// Blocks of the opened chunks' trees read through their expansion.
    pub blocks: usize,
    /// Those blocks by level, `[1, 2, 3, 4]`: 2, 4, 8 and 16 finest cells a side.
    pub blocks_per_level: Vec<usize>,
    /// Leaves read one by one with the exact cube kernel.
    pub leaves: u64,
    /// The local expansion's degree; 0 when the far field was read node by node.
    pub degree: usize,
    /// Accepted nodes gathered into the local expansion.
    pub far: usize,
    /// Accepted nodes read directly beside it.
    pub near: usize,
    /// The local expansion's audit, radians (0 with none): added to the read's estimate beside
    /// the ledger. An audit, not a bound (`world::local`).
    #[serde(with = "crate::json_f64")]
    #[schemars(schema_with = "crate::json_f64::schema")]
    pub audit: f64,
    /// Whether the walk reached `world.read.tolerance` (false when a cap stopped it).
    pub settled: bool,
}

/// How the world was read: the tolerance its walks were held to and each tower's ledger.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct WorldLedger {
    /// `world.read.tolerance`, radians.
    pub tolerance: f64,
    /// Each tower's, in the towers' order.
    pub towers: Vec<TowerLedger>,
}

impl WorldLedger {
    /// The largest of any tower's ledger and its local expansion's audit added, radians: what the
    /// world's part of the read is said to be within, beside the quadrature's estimate.
    #[must_use]
    pub fn worst(&self) -> f64 {
        self.towers.iter().map(|t| t.ledger + t.audit).fold(0.0, f64::max)
    }

    /// The most entries of any tower's cut (octree nodes and blocks accepted, chunks opened).
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.towers.iter().map(|t| t.accepted + t.blocks + t.opened).max().unwrap_or(0)
    }

    /// Whether every tower's walk reached the tolerance.
    #[must_use]
    pub fn settled(&self) -> bool {
        self.towers.iter().all(|t| t.settled)
    }
}

/// One tower's three phases from one shot, radians. Interferometer 1 is the lower one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Phases {
    /// δφ₁, the lower interferometer alone.
    pub lower: f64,
    /// δφ₂, the upper interferometer alone.
    pub upper: f64,
    /// ΔΦ, the gradiometer, with the instrument's sign (lower minus upper by default).
    pub gradiometer: f64,
}

/// What one source adds to every tower's every shot.
#[derive(Clone, Debug, PartialEq)]
pub struct Contribution {
    /// δφ₁ of each shot of each tower, radians: tower by tower, `towers × shots` values.
    pub lower: Vec<f64>,
    /// δφ₂ likewise.
    pub upper: Vec<f64>,
    /// ΔΦ likewise, with the instrument's sign. Formed as its own number, not always from the two
    /// channels above: a world on a base differences the base's part node by node
    /// ([`crate::world::TowerRead::gradiometer`]), so there it can differ from `lower − upper` by
    /// those two phases' rounding (some ulps of each: 1e-4 rad at the largest planet).
    pub gradiometer: Vec<f64>,
    /// The largest quadrature estimate of any shot, radians.
    pub estimate: f64,
    /// The same for each tower on its own, radians, in the towers' order (includes any unread
    /// visual-sway ledger bound for this source).
    pub estimates: Vec<f64>,
    /// Per-tower non-sway quadrature/world error estimate before adding `sway` or
    /// `merge_estimates` (`estimates[at] = non_sway_estimates[at] + sway[at] +
    /// merge_estimates[at]`), so [`Signal::add_in`] combines sources without floating-point
    /// subtraction.
    pub non_sway_estimates: Vec<f64>,
    /// Per-tower physical sway far-merge second-moment ledger (`TASK-S6-36`), radians: summed
    /// additively across far-merged swaying rigs in [`Signal::add_in`] while keeping
    /// [`TowerSwayLedger::ledger`] at `0.0` for `SwayRung::Physical`.
    pub merge_estimates: Vec<f64>,
    /// Whether every shot's read settled to the tolerance and read all of the source's matter.
    /// When false, `estimate` is not a bound on the error: it is how far the worst read was from
    /// settling, or (with [`Self::truncated`]) the quadrature's error on part of the matter only.
    pub settled: bool,
    /// `Some(r)` when matter was left out: only what is within `r` metres of each tower's atoms'
    /// path was read, so these numbers are of that matter, not of the whole scene (and `settled`
    /// is false). Since S5 the world is read whole, so this is `Some(0.0)` only for a world that
    /// was refused (past the octree's caps: the warnings say why). `None` when everything was
    /// read.
    pub truncated: Option<f64>,
    /// For the world: how its walks read it at each tower. `None` for every other source, and for
    /// a world that was not read.
    pub world: Option<WorldLedger>,
    /// For a swaying object (`TASK-S6-35`): each tower's unread visual-sway bound and rung counts.
    /// `None` when this source has no swaying objects.
    pub sway: Option<SwayLedger>,
    /// What a person should know about this source's readings.
    pub warnings: Vec<Warning>,
    /// For the world: the octree's nodes and each tower's cut, for the views that draw them
    /// (`crate::world::lod_view`); not in a bundle. `None` for every other source.
    pub view: Option<std::sync::Arc<crate::world::lod_view::ReadView>>,
}

impl Contribution {
    /// Resident heap bytes owned by this contribution (including any attached [`crate::world::lod_view::ReadView`]).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let world_bytes = self.world.as_ref().map_or(0, |w| {
            w.towers.capacity() * size_of::<TowerLedger>()
                + w.towers
                    .iter()
                    .map(|t| (t.per_level.capacity() + t.blocks_per_level.capacity()) * size_of::<usize>())
                    .sum::<usize>()
        });
        let sway_bytes = self.sway.as_ref().map_or(0, |s| s.towers.capacity() * size_of::<TowerSwayLedger>());
        let view_bytes = self
            .view
            .as_ref()
            .map_or(0, |v| 16 + size_of::<crate::world::lod_view::ReadView>() + v.resident_bytes());
        (self.lower.capacity()
            + self.upper.capacity()
            + self.gradiometer.capacity()
            + self.estimates.capacity()
            + self.non_sway_estimates.capacity()
            + self.merge_estimates.capacity())
            * size_of::<f64>()
            + world_bytes
            + sway_bytes
            + self.warnings.capacity() * size_of::<Warning>()
            + self.warnings.iter().map(|w| w.text.capacity()).sum::<usize>()
            + view_bytes
    }
}

/// Two truncations together: the nearer radius, when either left matter out.
#[must_use]
pub fn nearer(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn base(position: [f64; 3]) -> Vec3 {
    Vec3::from_array(position)
}

/// The body as the forward model takes it.
#[cfg(test)]
fn mass(spec: &SceneSpec, n: usize) -> Mass<impl Fn(Time) -> Vec3 + Sync + '_> {
    mass_with(spec, n, crate::Poses::of(spec, n))
}

/// [`mass`] with the body's poses already made (a live body's tracks and `In` frames are made once,
/// there).
fn mass_with<'a>(
    spec: &'a SceneSpec,
    n: usize,
    poses: crate::Poses,
) -> Mass<impl Fn(Time) -> Vec3 + Sync + 'a> {
    let body = &spec.bodies[n];
    let (from, to) = crate::Poses::window(spec.duration);
    Mass {
        mass: body.mass,
        radius: body.radius,
        breaks: poses.breaks(n, from, to),
        position: move |t| poses.position(n, t),
        exists: body.exists(),
    }
}

/// The ledger line of a live body's track (or of any stepped live frame it rides `In`) at one
/// shot, radians: what the point-mass bound (`crate::live`) says the body's recorded pose may be
/// wrong by in the phase a tower reads out at `readout` (seconds on the scene's clock). Zero when
/// neither the body nor any frame it is in has a stepped live track. `mass` is the body's,
/// kilograms.
#[must_use]
pub fn live_ledger(
    spec: &SceneSpec,
    poses: &crate::Poses,
    n: usize,
    mass: f64,
    reader: &Reader,
    tower: Vec3,
    readout: impl Into<Time>,
) -> f64 {
    let Some(tracks) = poses.tracks() else { return 0.0 };
    let stepped = poses.stepped_sources(n);
    if stepped.is_empty() {
        return 0.0;
    }
    let readout = readout.into();
    let place = |t: Time| poses.position(n, t);
    let reach = crate::starters::reach(&spec.bodies[n]).max(spec.bodies[n].radius);
    if stepped.as_slice() == [n] {
        let error = |t: Time| tracks.error(n, t).unwrap_or(0.0);
        let source = crate::live::LiveBound {
            mass,
            reach: tracks.reach(n),
            position: &place,
            error: &error,
            exists: spec.bodies[n].exists(),
            breaks: spec.bodies[n].motion.breaks(),
        };
        let bound = reader.read(tower, &source, readout);
        let bound = bound.lower.abs() + bound.upper.abs();
        return if bound.is_nan() { f64::INFINITY } else { bound };
    }
    let error = |t: Time| {
        let xn = poses.position(n, t);
        stepped.iter().fold(0.0, |sum, &u| {
            let Some(parts) = tracks.error_parts(u, t) else { return sum };
            let arm = if u == n { reach } else { (xn - poses.position(u, t)).length() + reach };
            sum + parts.translation() + if arm > 0.0 { arm * parts.rotation } else { 0.0 }
        })
    };
    let lo = readout + (-2.0 * reader.instrument().half_sequence);
    let source = crate::live::LiveBound {
        mass,
        reach,
        position: &place,
        error: &error,
        exists: spec.bodies[n].exists(),
        breaks: poses.breaks(n, lo, readout),
    };
    let bound = reader.read(tower, &source, readout);
    let bound = bound.lower.abs() + bound.upper.abs();
    if bound.is_nan() { f64::INFINITY } else { bound }
}

/// The key an instrument's reader is shared by: every field of the forward model's
/// [`cav_core::forward::Instrument`] by its bits (with −0 taken as +0), and its enums by
/// variant. Two towers whose instruments give the same key read alike, bit for bit, and share one
/// [`Reader`].
#[must_use]
pub fn instrument_key(instrument: &cav_core::forward::Instrument) -> Vec<u64> {
    use cav_core::forward::Quadrature;
    let bits = |x: f64| if x == 0.0 { 0 } else { x.to_bits() };
    // Every field by name, with no `..`: a field added to the instrument does not compile here
    // until it is in the key.
    let cav_core::forward::Instrument {
        ifo_separation,
        half_sequence,
        launch_velocity,
        gravity,
        atom_mass,
        hbar,
        big_g,
        wavelength,
        kicks,
        floor,
        sign,
        quadrature,
    } = *instrument;
    let mut key = vec![
        bits(ifo_separation),
        bits(half_sequence),
        bits(launch_velocity),
        bits(gravity),
        bits(atom_mass),
        bits(hbar),
        bits(big_g),
        bits(wavelength),
        bits(kicks),
        u64::from(floor),
        match sign {
            Sign::LowerMinusUpper => 0,
            Sign::UpperMinusLower => 1,
        },
    ];
    match quadrature {
        Quadrature::Gauss { order, panel } => key.extend([0, order as u64, bits(panel)]),
        Quadrature::Simpson { step } => key.extend([1, bits(step)]),
        Quadrature::ScriptTrapezoid { step, nodes, lag } => {
            key.extend([2, bits(step), nodes as u64, lag as u64])
        }
    }
    key
}

/// A reader for each distinct instrument of an array, and which one each tower uses: towers that
/// fly the same instrument ([`instrument_key`]) share one, by `Arc`, across threads. At most one
/// a tower, each a few kilobytes (its Gauss rule).
#[derive(Clone, Debug)]
pub struct Readers {
    /// One reader for each distinct instrument, in the order of the first tower that flies it.
    pub readers: Vec<std::sync::Arc<Reader>>,
    /// For each tower, in the towers' order, the index of its reader in `readers`.
    pub of_tower: Vec<usize>,
}

impl Readers {
    /// The readers of `spec`'s towers.
    #[must_use]
    pub fn new(spec: &SceneSpec) -> Self {
        let mut keys: Vec<Vec<u64>> = Vec::new();
        let mut readers = Vec::new();
        let mut of_tower = Vec::with_capacity(spec.array.towers.len());
        for tower in 0..spec.array.towers.len() {
            let instrument = spec.array.instrument_of(tower).instrument();
            let key = instrument_key(&instrument);
            let index = keys.iter().position(|k| *k == key).unwrap_or_else(|| {
                keys.push(key);
                readers.push(std::sync::Arc::new(Reader::new(instrument)));
                readers.len() - 1
            });
            of_tower.push(index);
        }
        Self { readers, of_tower }
    }

    /// The reader of tower `tower` (from 0).
    #[must_use]
    pub fn of(&self, tower: usize) -> &Reader {
        &self.readers[self.of_tower[tower]]
    }
}

/// The contribution of `source` to `shots`: each tower's every shot, read out at that tower's own
/// time. A shot a tower does not take contributes exactly zero. `cancelled` is asked between
/// shots; when it says yes the work stops and nothing is returned.
///
/// # Panics
/// When towers × shots is more than [`MAX_SIGNAL_VALUES`]: [`readouts`] and [`signal_at`] refuse
/// such a scene first, so reaching here with one is a fault in the caller, and nothing has been
/// reserved when it is found.
#[must_use]
pub fn contribution(
    spec: &SceneSpec,
    source: SourceId,
    shots: &Shots,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<Contribution> {
    contribution_in(&one_call(), spec, source, shots, cancelled)
}

/// A world store for one call: each chunk of the world voxelised once in it, nothing kept after.
fn one_call() -> WorldStore {
    WorldStore::new(crate::world::store::MAX_WORLD_STORE_BYTES)
}

/// [`contribution`] with the world read through `store`: what it holds of the world is taken
/// (the same bits), and what the read makes is kept there for the next read
/// ([`crate::world::read_world_in`]).
///
/// # Panics
/// As [`contribution`].
#[must_use]
pub fn contribution_in(
    store: &WorldStore,
    spec: &SceneSpec,
    source: SourceId,
    shots: &Shots,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<Contribution> {
    contribution_with(store, threads(), spec, source, shots, cancelled)
}

/// How far a walker's gait speed may be from its pass's before the read says its feet slide, as a
/// fraction of the larger (TASK-S6-02).
const STRIDE_MISMATCH: f64 = 0.25;

thread_local! {
    /// Whether this thread's reads of a body that is not made of voxels use the Gauss rule's first
    /// level alone (see [`with_fixed_rule`]).
    static FIXED_RULE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Active acoustic coupling control arm for this thread (`AcousticCouplingControl::Physical` by
    /// default).
    static ACOUSTIC_CONTROL: std::cell::Cell<AcousticCouplingControl> =
        const { std::cell::Cell::new(AcousticCouplingControl::Physical) };
}

fn with_acoustic_control<R>(control: AcousticCouplingControl, f: impl FnOnce() -> R) -> R {
    struct Restore(AcousticCouplingControl);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACOUSTIC_CONTROL.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(ACOUSTIC_CONTROL.with(|c| c.replace(control)));
    f()
}

struct TowerReadSummary {
    inside: Option<usize>,
    unsettled: Option<(usize, f64)>,
}

type SignedDiffFn<'a> = &'a (dyn Fn(usize, f64, f64) -> f64 + Sync);
type ShotReadFn<'a> = &'a (dyn Fn(usize, &Reader, Vec3, Time) -> (cav_core::forward::Audited, bool) + Sync);

struct ShotPieceEnv<'a> {
    threads: usize,
    towers: &'a [crate::spec::TowerSpec],
    shots: &'a Shots,
    readers: &'a Readers,
    signed: SignedDiffFn<'a>,
    cancelled: &'a (dyn Fn() -> bool + Sync),
}

/// Runs the shared parallel shot-piece reader over all `towers` and `shots`, filling
/// `out.lower`, `out.upper`, `out.gradiometer` and updating `out.estimate`, `out.estimates`,
/// `out.non_sway_estimates`, and `out.settled`. Returns `None` if cancelled; otherwise returns per-tower
/// [`TowerReadSummary`] entries.
fn evaluate_shot_pieces(
    env: &ShotPieceEnv<'_>,
    out: &mut Contribution,
    read_one: ShotReadFn<'_>,
) -> Option<Vec<TowerReadSummary>> {
    let count = env.shots.total();
    for channel in [&mut out.lower, &mut out.upper, &mut out.gradiometer] {
        channel.resize(count, 0.0);
    }
    let mut pieces = Vec::new();
    let (mut lower_rest, mut upper_rest, mut gradiometer_rest) =
        (&mut out.lower[..], &mut out.upper[..], &mut out.gradiometer[..]);
    for at in 0..env.towers.len() {
        let own = env.shots.count(at);
        let (lower, rest) = std::mem::take(&mut lower_rest).split_at_mut(own);
        lower_rest = rest;
        let (upper, rest) = std::mem::take(&mut upper_rest).split_at_mut(own);
        upper_rest = rest;
        let (gradiometer, rest) = std::mem::take(&mut gradiometer_rest).split_at_mut(own);
        gradiometer_rest = rest;
        let cut = lower.chunks_mut(PIECE).zip(upper.chunks_mut(PIECE)).zip(gradiometer.chunks_mut(PIECE));
        for (piece, ((lower, upper), gradiometer)) in cut.enumerate() {
            pieces.push(Piece { at, start: piece * PIECE, lower, upper, gradiometer });
        }
    }
    let read_piece = |piece: Piece<'_>| -> Option<Found> {
        let tower = &env.towers[piece.at];
        let mut found = Found { estimate: 0.0, inside: None, unsettled: None };
        for step in 0..piece.lower.len() {
            let k = piece.start + step;
            if (env.cancelled)() {
                return None;
            }
            if !env.shots.taken(piece.at, k) {
                continue;
            }
            let readout = env.shots.readout(piece.at, k);
            let (audited, crossed) =
                read_one(piece.at, env.readers.of(piece.at), base(tower.position), readout);
            let (lower, upper) = (audited.reading.lower, audited.reading.upper);
            let estimate = audited.estimate.unwrap_or(0.0);
            if !audited.settled {
                found.unsettled.get_or_insert((k, estimate));
            }
            if found.inside.is_none() && crossed {
                found.inside = Some(k);
            }
            found.estimate = found.estimate.max(if estimate.is_nan() { f64::INFINITY } else { estimate });
            piece.lower[step] = lower;
            piece.upper[step] = upper;
            piece.gradiometer[step] = (env.signed)(piece.at, lower, upper);
        }
        Some(found)
    };
    let workers = env.threads.min(pieces.len()).max(1);
    let meta: Vec<usize> = pieces.iter().map(|piece| piece.at).collect();
    let queue = std::sync::Mutex::new(pieces.into_iter().enumerate());
    let results = std::sync::Mutex::new(Vec::with_capacity(meta.len()));
    let stopped = std::sync::atomic::AtomicBool::new(false);
    let work = || {
        loop {
            let next = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).next();
            let Some((index, piece)) = next else { break };
            if stopped.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            match read_piece(piece) {
                Some(found) => {
                    results.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((index, found));
                }
                None => {
                    stopped.store(true, std::sync::atomic::Ordering::Relaxed);
                    break;
                }
            }
        }
    };
    if workers == 1 {
        work();
    } else {
        crate::pool::run(workers, workers, &|_| work());
    }
    if stopped.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let mut results = results.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    results.sort_by_key(|(index, _)| *index);
    let mut summary = Vec::with_capacity(env.towers.len());
    for at in 0..env.towers.len() {
        let (mut inside, mut unsettled) = (None, None);
        for (_, found) in results.iter().filter(|(index, _)| meta[*index] == at) {
            out.estimate = out.estimate.max(found.estimate);
            out.estimates[at] = out.estimates[at].max(found.estimate);
            out.non_sway_estimates[at] = out.non_sway_estimates[at].max(found.estimate);
            inside = inside.or(found.inside);
            unsettled = unsettled.or(found.unsettled);
        }
        if unsettled.is_some() {
            out.settled = false;
        }
        summary.push(TowerReadSummary { inside, unsettled });
    }
    Some(summary)
}

/// Runs `f` with this thread's reads of point and sphere bodies made at the first level of the
/// Gauss rule only, without the audit's halvings (about a third of the nodes for a smooth
/// source). The values are the rule's own; the audit's estimate is not made and the reads are not
/// checked, so use it only where the rule's error is known to be far below what matters (the
/// likelihood toolkit bounds it in `docs/slices/S11.md` §7). It applies to reads started on this
/// thread and is restored when `f` returns, even by a panic.
pub fn with_fixed_rule<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FIXED_RULE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(FIXED_RULE.with(|c| c.replace(true)));
    f()
}

/// How many shots of one tower a thread takes at a time. A constant: the cut does not depend on
/// how many threads there are, and nothing is summed across pieces, so neither does any value.
const PIECE: usize = 64;

/// One piece of a contribution: where a tower's consecutive shots from `start` are written.
struct Piece<'a> {
    at: usize,
    start: usize,
    lower: &'a mut [f64],
    upper: &'a mut [f64],
    gradiometer: &'a mut [f64],
}

/// What reading one piece found, besides the values: the largest estimate, the first shot in
/// which the body crossed the atoms' path, and the first that did not settle, with its estimate.
struct Found {
    estimate: f64,
    inside: Option<usize>,
    unsettled: Option<(usize, f64)>,
}

/// How many threads a contribution is read on: what [`crate::pool::on_threads`] asked for on
/// this thread, else `CAV_THREADS` if it is set to a number from 1 to 64, else one fewer than the
/// machine's cores (the window keeps one), at least 1 and at most 8. While a window draws
/// ([`crate::pool::share_with_window`]) the answer is at most the cores less two, `CAV_THREADS`
/// included (§3.1 X3 of `docs/slices/S25.md`). The number changes how long a read takes and
/// nothing else (`engine.thread_count`, `the_read_is_the_same_on_any_thread_count`).
#[must_use]
pub fn threads() -> usize {
    if let Some(asked) = crate::pool::asked() {
        return asked;
    }
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let asked = std::env::var("CAV_THREADS").ok().and_then(|text| text.trim().parse::<usize>().ok());
    threads_for(cores, crate::pool::window_draws(), asked)
}

/// [`threads`] on a machine of `cores` cores, with or without a window, `CAV_THREADS` as `asked`.
#[must_use]
pub fn threads_for(cores: usize, window: bool, asked: Option<usize>) -> usize {
    let count = match asked {
        Some(count) if (1..=64).contains(&count) => count,
        _ => cores.saturating_sub(1).clamp(1, 8),
    };
    if window { count.min(cores.saturating_sub(2).max(1)) } else { count }
}

/// [`contribution`] on a stated number of threads.
///
/// # Panics
/// As [`contribution`].
#[must_use]
pub fn contribution_on(
    threads: usize,
    spec: &SceneSpec,
    source: SourceId,
    shots: &Shots,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<Contribution> {
    contribution_with(&one_call(), threads, spec, source, shots, cancelled)
}

/// [`contribution_in`] on a stated number of threads.
fn contribution_with(
    store: &WorldStore,
    threads: usize,
    spec: &SceneSpec,
    source: SourceId,
    shots: &Shots,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<Contribution> {
    let readers = Readers::new(spec);
    let fixed_rule = FIXED_RULE.with(std::cell::Cell::get);
    let towers = &spec.array.towers;
    assert_eq!(shots.towers(), towers.len(), "shots of another array");
    let count = shots.total();
    if count > MAX_SIGNAL_VALUES {
        panic!("a contribution was asked for a signal that is refused: {count} values");
    }
    let mut out = Contribution {
        lower: Vec::with_capacity(count),
        upper: Vec::with_capacity(count),
        gradiometer: Vec::with_capacity(count),
        estimate: 0.0,
        estimates: vec![0.0; towers.len()],
        non_sway_estimates: vec![0.0; towers.len()],
        merge_estimates: vec![0.0; towers.len()],
        settled: true,
        truncated: None,
        world: None,
        sway: None,
        view: None,
        warnings: Vec::new(),
    };
    // Each tower's own sign: the gradiometer is differenced as its instrument says.
    let signed = |tower: usize, lower: f64, upper: f64| match readers.of(tower).instrument().sign {
        Sign::LowerMinusUpper => lower - upper,
        Sign::UpperMinusLower => upper - lower,
    };
    match source {
        SourceId::Floor => {
            let floor = spec.floor.as_ref()?;
            // The slab's field is uniform above it, so one reading serves every shot; it is read
            // for each tower all the same, so that the null below is what the forward model gives
            // for that tower and not a zero written here.
            for (at, tower) in towers.iter().enumerate() {
                let (lower, upper, difference) = match floor.kind {
                    FloorKind::Slab { thickness } => {
                        // A graded slab reads as the uniform slab of the same column mass (TASK-S6-07).
                        let slab = Slab { density: floor.column_density(), thickness };
                        let reading = readers.of(at).read(base(tower.position), &slab, 0.0);
                        (reading.lower, reading.upper, signed(at, reading.lower, reading.upper))
                    }
                    FloorKind::HalfSpace => {
                        // Each interferometer's own phase grows without bound with the depth of
                        // matter; their difference does not depend on the depth at all, and is
                        // read from a slab one metre thick.
                        let unit = readers.of(at).read(
                            base(tower.position),
                            &Slab { density: floor.density, thickness: 1.0 },
                            0.0,
                        );
                        (f64::INFINITY, f64::INFINITY, signed(at, unit.lower, unit.upper))
                    }
                };
                // A shot that is not taken reads nothing; the others all read the same.
                let taken = |value: f64| {
                    (0..shots.count(at)).map(move |k| if shots.taken(at, k) { value } else { 0.0 })
                };
                out.lower.extend(taken(lower));
                out.upper.extend(taken(upper));
                out.gradiometer.extend(taken(difference));
            }
            if floor.kind == FloorKind::HalfSpace {
                out.warnings.push(Warning::general(
                    "the floor is a half-space: its uniform field is unbounded, so each interferometer's \
                     own phase is infinite; it is the same for both and the gradiometer reads none of it",
                ));
            }
        }
        SourceId::World => {
            world_contribution(store, spec, shots, &readers, &mut out, &signed, cancelled)?;
        }
        SourceId::Body(n) => {
            let poses = crate::Poses::of(spec, n);
            let body = mass_with(spec, n, poses.clone());
            let label = &spec.bodies[n].label;
            // A body made of voxels: its tree, built here and dropped with the contribution.
            let (voxels, sway_ledger) = match voxel_body(spec, n, &readers, &poses) {
                Ok(Some((voxels, sway))) => (Some(voxels), sway),
                Ok(None) => (None, None),
                Err(why) => {
                    for channel in [&mut out.lower, &mut out.upper, &mut out.gradiometer] {
                        channel.resize(count, 0.0);
                    }
                    out.settled = false;
                    out.warnings.push(Warning::general(format!("`{label}` is not read: {why}")));
                    return Some(out);
                }
            };
            // A walker whose stride does not match the pace it is carried at slides (TASK-S6-02):
            // said, not refused (a figure may stride on the spot or glide on a train).
            if let (Some(rig), crate::Motion::Pass { speed, .. }) =
                (&spec.bodies[n].rig, &spec.bodies[n].motion)
            {
                let pace = rig.gait.speed();
                if pace > 0.0 && (pace - speed).abs() > STRIDE_MISMATCH * speed.max(pace) {
                    out.warnings.push(Warning::general(format!(
                        "`{label}`: its gait steps at {pace:.2} m/s (stride × step frequency) but its pass \
                         goes at {speed:.2} m/s: the feet slide"
                    )));
                }
            }
            // What one shot of one tower reads, and whether the body crossed the atoms' path.
            // A live body on a stepped law carries its track's error in the ledger, read through
            // the flight as a source (`crate::live`'s point-mass bound), added to the estimate.
            let live_mass = spec.bodies[n].mass_in(spec).unwrap_or(spec.bodies[n].mass);
            let live_bound = |reader: &Reader, tower: Vec3, readout: Time| -> f64 {
                live_ledger(spec, &poses, n, live_mass, reader, tower, readout)
            };
            let read_one = |tower_idx: usize,
                            reader: &Reader,
                            tower: Vec3,
                            readout: Time|
             -> (cav_core::forward::Audited, bool) {
                let (mut audited, crossed) = match &voxels {
                    Some(voxels) => (voxels.read(tower_idx, reader, tower, readout), false),
                    None => {
                        // The body is watched as it is read: the crossing check costs no node of its own.
                        let watched = Watched::new(&body);
                        let audited = if fixed_rule {
                            // The first level of the Gauss rule alone: no audit, no estimate.
                            let reading = reader.read(tower, &watched, readout);
                            cav_core::forward::Audited {
                                reading,
                                estimate: None,
                                halvings: 0,
                                settled: true,
                                nodes: 0,
                            }
                        } else {
                            reader.read_to(tower, &watched, readout, PHASE_TOLERANCE)
                        };
                        (audited, watched.crossed())
                    }
                };
                let bound = live_bound(reader, tower, readout);
                if bound.is_nan() {
                    audited.estimate = Some(f64::INFINITY);
                    audited.settled = false;
                } else if bound > 0.0 {
                    audited.estimate = Some(audited.estimate.unwrap_or(0.0) + bound);
                    if !bound.is_finite() {
                        audited.settled = false;
                    }
                }
                (audited, crossed)
            };
            let env = ShotPieceEnv { threads, towers, shots, readers: &readers, signed: &signed, cancelled };
            let tower_summary = evaluate_shot_pieces(&env, &mut out, &read_one)?;
            for (at, (tower, TowerReadSummary { inside, unsettled })) in
                towers.iter().zip(tower_summary).enumerate()
            {
                if let Some(k) = inside {
                    out.warnings.push(Warning::about(
                        at,
                        format!(
                            "`{label}` passes through the atoms' path of {} during shot {} (read out at {} s)",
                            tower.label,
                            k + 1,
                            shots.readout(at, k)
                        ),
                    ));
                }
                if let Some((k, estimate)) = unsettled {
                    let curved = spec.bodies[n].shape.as_ref().is_some_and(|shape| {
                        shape.materials(&spec.materials, "material").is_ok_and(|palette| {
                            palette
                                .first()
                                .and_then(|m| m.field.as_ref())
                                .is_some_and(|f| f.core().linear().is_none())
                        })
                    });
                    let point = if spec.bodies[n].radius == 0.0 && spec.bodies[n].shape.is_none() {
                        " (a point mass on the atoms' path has no finite phase)"
                    } else if curved {
                        // Two things, both of the density's curvature: the read has a small step
                        // where a graded leaf's residual enters it (two half-diagonals from an arm
                        // point), which the flight's rules cannot settle to the tolerance; and the
                        // estimate has the bound on what the read leaves out of it added.
                        " (its density field has curvature: each graded leaf's residual enters the read \
                         within two half-diagonals of an arm point, a step the flight does not settle, and \
                         the estimate includes the bound on what the read leaves out of it; a finer pitch \
                         or a tower farther from the body lowers both)"
                    } else {
                        ""
                    };
                    out.warnings.push(Warning::about(
                        at,
                        format!(
                            "`{label}` at {}: shot {} did not settle; its estimate is \
                             {estimate:.1e} rad{point}",
                            tower.label,
                            k + 1
                        ),
                    ));
                }
            }
            if let Some(voxels) = &voxels {
                for (at, slot) in out.merge_estimates.iter_mut().enumerate() {
                    let merge = voxels.merge_ledger(at);
                    if merge.is_nan() {
                        *slot = f64::INFINITY;
                        out.settled = false;
                    } else if merge > 0.0 {
                        *slot = merge;
                        if !merge.is_finite() {
                            out.settled = false;
                        }
                    }
                }
            }
            for (at, est) in out.estimates.iter_mut().enumerate() {
                let sway_est = sway_ledger.as_ref().and_then(|s| s.towers.get(at)).map_or(0.0, |t| t.ledger);
                let merge_est = out.merge_estimates[at];
                if sway_est > 0.0 {
                    *est += sway_est;
                }
                if merge_est > 0.0 {
                    *est += merge_est;
                }
                out.estimate = out.estimate.max(*est);
            }
            out.sway = sway_ledger;
        }
        SourceId::Emitter(n) => {
            emitter_contribution(threads, spec, n, shots, &readers, &mut out, &signed, cancelled)?;
        }
    }
    Some(out)
}

/// Forward phase contribution of one physically-coupled infrasound emitter `n` (`TASK-S31-15`),
/// sharing [`SoundEmitterSpec`] radiated power with the audio pipeline.
#[allow(clippy::too_many_arguments)]
fn emitter_contribution(
    threads: usize,
    spec: &SceneSpec,
    n: usize,
    shots: &Shots,
    readers: &Readers,
    out: &mut Contribution,
    signed: &(dyn Fn(usize, f64, f64) -> f64 + Sync),
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<()> {
    let emitter = spec.emitters.get(n)?;
    if !emitter.has_active_physical_coupling() {
        let count = shots.total();
        for channel in [&mut out.lower, &mut out.upper, &mut out.gradiometer] {
            channel.resize(count, 0.0);
        }
        return Some(());
    }
    let control = ACOUSTIC_CONTROL.with(std::cell::Cell::get);
    let medium = match control {
        AcousticCouplingControl::IsothermalSoundSpeedControl => {
            cav_core::acoustics::AcousticMediumState::standard_20c()
                .with_sound_speed_law(cav_core::acoustics::SoundSpeedLaw::IsothermalControl)
        }
        _ => cav_core::acoustics::AcousticMediumState::standard_20c(),
    };
    let norm = match control {
        AcousticCouplingControl::PeakInsteadOfRmsControl => {
            cav_core::acoustics::PressureNorm::PeakAsRmsControl
        }
        _ => cav_core::acoustics::PressureNorm::Rms,
    };
    let waves = emitter.physical_monopole_waves(Vec3::ZERO, medium, norm);
    let fixed_rule = FIXED_RULE.with(std::cell::Cell::get);
    let towers = &spec.array.towers;
    let label = &emitter.label;

    let (exists, breaks, pos_fn): ((Time, Time), Vec<Time>, Place<'_>) = match &emitter.placement {
        crate::EmitterPlacement::World { position } => {
            let p = Vec3::from_array(*position);
            ((Time::MIN, Time::MAX), Vec::new(), Box::new(move |_| p))
        }
        crate::EmitterPlacement::Body { body } => {
            let b_idx = spec.bodies.iter().position(|b| b.label == *body)?;
            let poses = crate::Poses::of(spec, b_idx);
            let (from, to) = crate::Poses::window(spec.duration);
            let breaks = poses.breaks(b_idx, from, to);
            let exists = spec.bodies[b_idx].exists();
            (exists, breaks, Box::new(move |t| poses.position(b_idx, t)))
        }
    };

    let source = cav_core::acoustics::AcousticWaveBank { position: pos_fn, waves, exists, breaks };
    let read_one = |_tower_idx: usize,
                    reader: &Reader,
                    tower: Vec3,
                    readout: Time|
     -> (cav_core::forward::Audited, bool) {
        let audited = if fixed_rule {
            let reading = reader.read(tower, &source, readout);
            cav_core::forward::Audited { reading, estimate: None, halvings: 0, settled: true, nodes: 0 }
        } else {
            reader.read_to(tower, &source, readout, PHASE_TOLERANCE)
        };
        (audited, false)
    };

    let env = ShotPieceEnv { threads, towers, shots, readers, signed: &signed, cancelled };
    let summary = evaluate_shot_pieces(&env, out, &read_one)?;
    for (at, (tower, TowerReadSummary { unsettled, .. })) in towers.iter().zip(summary).enumerate() {
        if let Some((k, estimate)) = unsettled {
            out.warnings.push(Warning::about(
                at,
                format!(
                    "emitter `{label}` at {}: shot {} did not settle; its estimate is {estimate:.1e} rad",
                    tower.label,
                    k + 1
                ),
            ));
        }
    }
    Some(())
}

/// The world's contribution (S5): each tower reads the whole world once, since it does not move,
/// and that reading holds for every shot it takes ([`crate::world::read_world`]). Each tower's
/// ledger is added to its estimate; a walk stopped by its caps is not settled and says by how much
/// its ledger is over the tolerance; a world that cannot be read (past the octree's caps) reads
/// nothing and says why. `None` when cancelled.
fn world_contribution(
    store: &WorldStore,
    spec: &SceneSpec,
    shots: &Shots,
    readers: &Readers,
    out: &mut Contribution,
    signed: &dyn Fn(usize, f64, f64) -> f64,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<()> {
    let world_spec = spec.world.as_ref()?;
    // A static world's read does not depend on the readout (it is in no key), so a nearest-seconds
    // number is all the world is told.
    let readouts: Vec<f64> = (0..spec.array.towers.len())
        .map(|at| if shots.count(at) > 0 { shots.readout(at, 0).seconds() } else { 0.0 })
        .collect();
    let (reads, view) = match crate::world::read_world_in(store, spec, readers, &readouts, cancelled) {
        Ok(Some(read)) => (read.towers, read.view),
        Ok(None) => return None,
        Err(why) => {
            for channel in [&mut out.lower, &mut out.upper, &mut out.gradiometer] {
                channel.clear();
                channel.resize(shots.total(), 0.0);
            }
            out.settled = false;
            // Nothing of the world was read: within 0 m.
            out.truncated = Some(0.0);
            out.warnings.push(Warning::general(format!("the world is not read: {why}")));
            return Some(());
        }
    };
    let tolerance = world_spec.read.tolerance;
    let mut towers = Vec::with_capacity(reads.len());
    for (at, (tower, read)) in spec.array.towers.iter().zip(reads).enumerate() {
        let count = shots.count(at);
        let (lower, upper) = (read.audited.reading.lower, read.audited.reading.upper);
        let ledger = read.ledger[0] + read.ledger[1];
        // The local expansion's audit (radians) joins the ledger in the estimate.
        let estimate = read.audited.estimate.unwrap_or(0.0) + ledger + read.local.audit;
        out.estimates[at] = estimate;
        out.non_sway_estimates[at] = estimate;
        out.estimate = out.estimate.max(estimate);
        if !read.audited.settled {
            out.settled = false;
            out.warnings.push(Warning::about(
                at,
                format!("the world at {} did not settle; its estimate is {estimate:.1e} rad", tower.label),
            ));
        }
        let cut = &read.cut;
        if !cut.settled {
            out.settled = false;
            let why = cut.stopped.as_deref().unwrap_or("it stopped short");
            out.warnings.push(Warning::about(
                at,
                format!(
                    "the world at {}: the walk stopped ({why}); its bounds sum to {:.1e} rad, {:.1e} over \
                     world.read.tolerance ({tolerance:.0e}); the ledger read through the flight is {ledger:.1e} rad",
                    tower.label,
                    cut.ledger,
                    cut.ledger - tolerance
                ),
            ));
        }
        towers.push(TowerLedger {
            ledger,
            accepted: cut.accepted.len(),
            opened: cut.opened.len(),
            per_level: cut.per_level.clone(),
            blocks: cut.inner.len(),
            blocks_per_level: cut.inner_per_level.to_vec(),
            leaves: cut.leaves,
            degree: read.local.degree,
            far: read.local.far,
            near: read.local.near,
            audit: read.local.audit,
            settled: cut.settled,
        });
        let value = |v: f64| (0..count).map(move |k| if shots.taken(at, k) { v } else { 0.0 });
        out.lower.extend(value(lower));
        out.upper.extend(value(upper));
        // The read's own gradiometer (lower minus upper; on a base its part differenced node by
        // node), signed as the instrument says: on a patch the same bits as the two differenced.
        out.gradiometer.extend(value(signed(at, read.gradiometer, 0.0)));
    }
    out.world = Some(WorldLedger { tolerance, towers });
    out.view = Some(std::sync::Arc::new(view));
    Some(())
}
/// A body with a shape, ready to read: its leaves as uniform cubes where the body is (or, for an
/// `Exact` body, the solid itself), the work one read may do, and (for a body that never moves
/// and is always there) each tower's reading once it has been made.
struct VoxelBody<'a> {
    source: Shaped<'a>,
    /// The most flight nodes one read of this body may evaluate: its share of
    /// [`MAX_KERNEL_WORK`] ([`kernel_share`]) over the cubes (or triangles) a node costs.
    max_nodes: u64,
    /// For a still body: the reading at each tower (by its position's bits). It does not depend
    /// on the readout time, so every shot has the same bits; it is made once.
    still: Option<std::sync::Mutex<StillReadings>>,
}

/// Where a shaped body is at a time: seconds on the scene's clock in, metres (the world's frame)
/// out.
type Place<'a> = Box<dyn Fn(Time) -> Vec3 + Sync + 'a>;

/// How a shaped body is read: by its voxels, or exactly ([`crate::shape::Representation`]).
enum Shaped<'a> {
    /// Leaf by leaf, each a uniform cube.
    Leaves(Box<TreeBody<Place<'a>>>),
    /// The solid itself ([`crate::exact`]).
    Exact(Box<ExactBody<Place<'a>>>),
    /// A walker: every bone's tree at the bone's pose, summed in bone order (TASK-S6-02).
    Rigged(Box<crate::rig::Rigged>),
    /// Physically-promoted swaying rig with per-tower far-merge ladder (`TASK-S6-36`, `sway.md` §4.6).
    SwayMerged(Box<SwayRigTowers>),
}

/// Per-tower far-merge sources and second-moment ledgers for a physically-promoted swaying rig.
struct SwayRigTowers {
    full: Option<crate::rig::Rigged>,
    per_tower: Vec<TowerSwayRead>,
}

enum TowerSwayRead {
    Full {
        max_nodes: u64,
    },
    Merged {
        source: crate::sway_ledger::FarMergeSwaySource,
        static_higher: Option<cav_core::forward::Audited>,
        merge_ledger: f64,
        max_nodes: u64,
    },
}

fn read_rigged(
    reader: &Reader,
    source: &crate::rig::Rigged,
    tower: Vec3,
    readout: Time,
    max_nodes: u64,
) -> cav_core::forward::Audited {
    let mut audited = reader.read_to_within(tower, source, readout, PHASE_TOLERANCE, max_nodes);
    if let Some(ledger) = source.graded_ledger() {
        let bound = reader.read(tower, &ledger, readout);
        let bound = bound.lower.abs() + bound.upper.abs();
        let bound = if bound.is_nan() { f64::INFINITY } else { bound };
        if bound > 0.0 {
            audited.estimate = Some(audited.estimate.unwrap_or(0.0) + bound);
        }
    }
    audited
}

/// Each tower's reading of a still body, by the bits of the tower's position and its instrument's key.
type StillReadings = Vec<(Vec<u64>, cav_core::forward::Audited)>;

impl VoxelBody<'_> {
    fn merge_ledger(&self, tower_idx: usize) -> f64 {
        match &self.source {
            Shaped::SwayMerged(sway) => match sway.per_tower.get(tower_idx) {
                Some(TowerSwayRead::Merged { merge_ledger, .. }) => *merge_ledger,
                _ => 0.0,
            },
            _ => 0.0,
        }
    }

    fn read(
        &self,
        tower_idx: usize,
        reader: &Reader,
        tower: Vec3,
        readout: Time,
    ) -> cav_core::forward::Audited {
        let read = || match &self.source {
            Shaped::Leaves(source) => {
                let mut audited =
                    reader.read_to_within(tower, source.as_ref(), readout, PHASE_TOLERANCE, self.max_nodes);
                // A graded body whose density curves: what the read leaves out of the curvature
                // (near an arm, and the high orders far), bounded and read through the same flight,
                // added to the estimate as the exact body's is (TASK-S6-07's review, I1).
                if let Some(ledger) = source.graded_ledger() {
                    let bound = reader.read(tower, &ledger, readout);
                    let bound = bound.lower.abs() + bound.upper.abs();
                    let bound = if bound.is_nan() { f64::INFINITY } else { bound };
                    if bound > 0.0 {
                        audited.estimate = Some(audited.estimate.unwrap_or(0.0) + bound);
                    }
                }
                audited
            }
            Shaped::Rigged(source) => read_rigged(reader, source.as_ref(), tower, readout, self.max_nodes),
            Shaped::SwayMerged(sway) => match &sway.per_tower[tower_idx] {
                TowerSwayRead::Full { max_nodes } => {
                    let full =
                        sway.full.as_ref().expect("full rigged source built when any tower is FullPieces");
                    read_rigged(reader, full, tower, readout, *max_nodes)
                }
                TowerSwayRead::Merged { source, static_higher, max_nodes, .. } => {
                    let mut audited =
                        reader.read_to_within(tower, source, readout, PHASE_TOLERANCE, *max_nodes);
                    if let Some(sh) = static_higher {
                        audited.reading.lower += sh.reading.lower;
                        audited.reading.upper += sh.reading.upper;
                        if let Some(sh_est) = sh.estimate {
                            audited.estimate = Some(audited.estimate.unwrap_or(0.0) + sh_est);
                        }
                        audited.settled &= sh.settled;
                    }
                    audited
                }
            },
            Shaped::Exact(source) => {
                let mut audited =
                    reader.read_to_within(tower, source.as_ref(), readout, PHASE_TOLERANCE, self.max_nodes);
                // What reading it through its moments far away leaves out, bounded (S4's bound,
                // rigorous for a polyhedron) and read through the same flight: added to the
                // estimate, as the world's far chunks' bound is.
                let bound = reader.read(tower, &ExactBound(source.as_ref()), readout);
                let bound = bound.lower.abs() + bound.upper.abs();
                if bound > 0.0 {
                    audited.estimate = Some(audited.estimate.unwrap_or(0.0) + bound);
                }
                audited
            }
        };
        let Some(still) = &self.still else { return read() };
        // By the tower's place and its instrument: two towers at one place may fly two.
        let mut key: Vec<u64> = tower.to_array().map(f64::to_bits).to_vec();
        key.extend(instrument_key(reader.instrument()));
        if let Some((_, audited)) =
            still.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().find(|(k, _)| *k == key)
        {
            return *audited;
        }
        // Read outside the lock: two threads may both read a tower, and get the same bits.
        let audited = read();
        still.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((key, audited));
        audited
    }
}

/// Each voxel body's share of the cube evaluations one read of a scene may make: the scene's
/// [`MAX_KERNEL_WORK`] split evenly between its bodies made of voxels, so that one shot at one
/// tower costs at most that however many there are (S3's review: it was that much a body, and a
/// scene may have 1000).
#[must_use]
pub fn kernel_share(spec: &SceneSpec) -> u64 {
    // The world volume counts as one more voxel body (S4).
    let voxel = spec.bodies.iter().filter(|b| b.shape.is_some() || b.rig.is_some()).count()
        + usize::from(spec.world.is_some());
    MAX_KERNEL_WORK / voxel.max(1) as u64
}

/// Body `n` as voxels (or, for an `Exact` body, as its solid), if it has a shape: `Ok(None)` for a
/// point or a sphere.
///
/// # Errors
/// When the shape cannot be voxelised (or its solid made), or when even the first rule of one read
/// would cost more than the body's share of [`MAX_KERNEL_WORK`] ([`kernel_share`]), with the
/// numbers.
fn voxel_body<'a>(
    spec: &'a SceneSpec,
    n: usize,
    readers: &Readers,
    poses: &crate::Poses,
) -> Result<Option<(VoxelBody<'a>, Option<SwayLedger>)>, String> {
    let body = &spec.bodies[n];
    if let Some(rig) = &body.rig {
        return rigged_body(spec, n, rig, readers, poses).map(Some);
    }
    let Some(shape) = &body.shape else { return Ok(None) };
    let (from, to) = crate::Poses::window(spec.duration);
    let breaks = poses.breaks(n, from, to);
    let turned = poses.is_turned(n);
    let place = poses.clone();
    let position: Place<'a> = Box::new(move |t| place.position(n, t));
    let rotator = poses.clone();
    let turn = move |t: cav_core::time::Time| rotator.rotation(n, t);
    // Each flight node evaluates every cube (or triangle) at two points for each of two
    // interferometers.
    let (source, per_node, what) = if shape.representation == Representation::Exact {
        let field = shape.materials(&spec.materials, "material")?.first().and_then(|m| m.field.clone());
        // The narrowest of the instruments' widest arm separations: the closed form is held to it.
        let separation = readers
            .readers
            .iter()
            .map(|reader| {
                let instrument = reader.instrument();
                instrument.kick_velocity().abs() * instrument.half_sequence
            })
            .fold(f64::INFINITY, f64::min);
        let mut source = match field.map(|f| f.core()) {
            None => {
                let solid = shape.kind.analytic()?;
                let density = exact_density(spec, n, solid.as_ref())?;
                ExactBody::analytic(solid, density, separation, position)
            }
            Some(f) => {
                let Some((a, b)) = f.linear() else {
                    return Err(
                        "an Exact body's density field must be a polynomial of degree at most 1 (read it \
                         Pieces for any other)"
                            .into(),
                    );
                };
                // The linear closed form is of a polyhedron or a mesh.
                let solid = shape.kind.faceted().map_err(|why| {
                    format!("an Exact body with a density field must be a polyhedron or a mesh: {why}")
                })?;
                let density = exact_density(spec, n, &solid)?;
                ExactBody::linear(solid, density + a, b, separation, position)?
            }
        };
        if turned {
            source = source.turned(turn);
        }
        source.exists = body.exists();
        source.breaks = breaks;
        let faces = source.faces();
        let what = if shape.kind.is_polyhedral() {
            format!("{faces} triangles")
        } else {
            format!("{faces} kernel evaluations a point")
        };
        (Shaped::Exact(Box::new(source)), 4 * faces as u64, what)
    } else {
        let tree = shape.tree(body.mass, &spec.materials)?;
        if !tree.graded.is_empty() && turned {
            // Standalone turned graded `BodySpec`s are not audited here yet (graded bones on a
            // `RigSpec` are read and bounded through `Rigged::graded_ledger`, `TASK-S6-31`).
            return Err(
                "a turned body whose material has a density field is not audited on a standalone body yet \
                 (read it Exact with a linear field, put it on a rig, or leave it unturned)"
                    .into(),
            );
        }
        let mut source = if shape.representation == Representation::Pieces {
            let solid = shape.kind.solid()?;
            let solids = cav_core::voxel::cut::piece_solids(solid.as_ref(), &tree).map_err(|e| e.0)?;
            TreeBody::with_pieces(&tree, solids, position)
        } else {
            TreeBody::read_as(&tree, shape.representation.core(), position)
        };
        if turned {
            source = source.turned(turn);
        }
        source.exists = body.exists();
        source.breaks = breaks;
        let cubes = source.cubes();
        (Shaped::Leaves(Box::new(source)), 4 * cubes as u64, format!("{cubes} leaves"))
    };
    // The longest flight of any tower's instrument sets the work of a read.
    let first = readers.readers.iter().map(|reader| reader.instrument().node_count(&[])).max().unwrap_or(0);
    let share = kernel_share(spec);
    if first * per_node > share {
        return Err(format!(
            "{what} × {first} flight nodes is more than the {share} cube evaluations one read may make of \
             this body ({MAX_KERNEL_WORK} a read, shared by the scene's voxel bodies); use a coarser pitch"
        ));
    }
    let still = (matches!(body.motion, crate::Motion::Static { .. })
        && body.orientation.as_ref().is_none_or(crate::Orientation::is_constant)
        && body.appears.is_none()
        && body.vanishes.is_none())
    .then(|| std::sync::Mutex::new(Vec::new()));
    Ok(Some((VoxelBody { source, max_nodes: share / per_node.max(1), still }, None)))
}

/// Walker `n` of `spec`, ready to read: every bone's tree (made once, at rest) carried by the
/// bone's pose and the body's, as one source (TASK-S6-02), with [`crate::sway_ledger`] promotion
/// (`TASK-S6-35`) for static [`Gait::Sway`] rigs.
///
/// # Errors
/// When a bone's tree cannot be made, or one read of it would cost more than the body's share of
/// [`MAX_KERNEL_WORK`], in words with the numbers.
fn rigged_body<'a>(
    spec: &'a SceneSpec,
    n: usize,
    rig: &crate::RigSpec,
    readers: &Readers,
    poses: &crate::Poses,
) -> Result<(VoxelBody<'a>, Option<SwayLedger>), String> {
    let body = &spec.bodies[n];
    let (from, to) = crate::Poses::window(spec.duration);
    let breaks = poses.breaks(n, from, to);
    let shared = std::sync::Arc::new(poses.clone());
    let static_pose = matches!(body.motion, crate::Motion::Static { .. })
        && body.orientation.as_ref().is_none_or(crate::Orientation::is_constant);

    let first = readers.readers.iter().map(|reader| reader.instrument().node_count(&[])).max().unwrap_or(0);
    let share = kernel_share(spec);
    let check_work = |cubes: usize, bones: usize| -> Result<u64, String> {
        let per_node = 4 * cubes as u64;
        if first * per_node > share {
            return Err(format!(
                "{cubes} leaves in {bones} bones × {first} flight nodes is more than the {share} cube evaluations \
                 one read may make of this body ({MAX_KERNEL_WORK} a read, shared by the scene's voxel bodies); \
                 use a coarser pitch"
            ));
        }
        Ok(share / per_node.max(1))
    };

    if let crate::rig::Gait::Sway(sway) = &rig.gait {
        let compiled = std::sync::Arc::new(rig.compiled()?);
        let trees = rig.trees(&spec.materials)?;
        let masses: Vec<f64> = trees.iter().map(|t| t.body().mass).collect();
        if static_pose {
            let body_pose = poses.pose(n, Time::ZERO);
            let tower_positions: Vec<Vec3> = spec.array.towers.iter().map(|t| base(t.position)).collect();
            let tower_readers: Vec<&Reader> = (0..spec.array.towers.len()).map(|at| readers.of(at)).collect();
            let promotion = crate::sway_ledger::promote_rig_with(
                rig,
                &compiled,
                &masses,
                body_pose,
                &tower_readers,
                &tower_positions,
            );
            let ledger = promotion.to_ledger();
            if promotion.rung.is_visual() {
                // Visual-only sway: read the rest geometry in physics and keep B(d) in the ledger.
                let still_rig = crate::RigSpec { gait: crate::rig::Gait::Still, ..rig.clone() };
                let still_compiled = std::sync::Arc::new(still_rig.compiled()?);
                let source = crate::rig::Rigged::from_compiled_trees(
                    &still_rig,
                    still_compiled,
                    trees,
                    &shared,
                    n,
                    body.exists(),
                    &breaks,
                )?;
                let max_nodes = check_work(source.cubes(), source.len())?;
                let still = (body.appears.is_none() && body.vanishes.is_none())
                    .then(|| std::sync::Mutex::new(Vec::new()));
                return Ok((
                    VoxelBody { source: Shaped::Rigged(Box::new(source)), max_nodes, still },
                    Some(ledger),
                ));
            }

            // Physical sway: apply the per-tower far-merge ladder (`TASK-S6-36`, `sway.md` §4.6).
            let tolerance = sway.tolerance.unwrap_or(cav_core::sway::DEFAULT_POPULATION_TOLERANCE_RAD);
            let merge_rig = std::sync::Arc::new(crate::sway_ledger::SwayFarMergeRig::from_trees(
                rig,
                std::sync::Arc::clone(&compiled),
                &trees,
            ));
            let plans = merge_rig.plan_towers(&tower_readers, &tower_positions, body_pose, tolerance, None);
            let any_full = plans.iter().any(|p| p.rung == cav_core::sway::SwayMergeRung::FullPieces);
            let full = if any_full {
                let source = crate::rig::Rigged::from_compiled_trees(
                    rig,
                    compiled,
                    trees,
                    &shared,
                    n,
                    body.exists(),
                    &breaks,
                )?;
                let _ = check_work(source.cubes(), source.len())?;
                Some(source)
            } else {
                None
            };
            let full_max_nodes = full.as_ref().map_or(1, |s| share / (4 * s.cubes() as u64).max(1));
            let merged_max_nodes = share / 4;
            if first * 4 > share && !any_full {
                return Err(format!(
                    "1 merged sway evaluation × {first} flight nodes is more than the {share} cube evaluations \
                     one read may make of this body ({MAX_KERNEL_WORK} a read, shared by the scene's voxel bodies)"
                ));
            }
            let infinite_life = body.appears.is_none() && body.vanishes.is_none();
            let mut per_tower = Vec::with_capacity(plans.len());
            for (at, plan) in plans.into_iter().enumerate() {
                match plan.rung {
                    cav_core::sway::SwayMergeRung::FullPieces => {
                        per_tower.push(TowerSwayRead::Full { max_nodes: full_max_nodes });
                    }
                    cav_core::sway::SwayMergeRung::RigidLean => {
                        let source = crate::sway_ledger::FarMergeSwaySource::new(
                            std::sync::Arc::clone(&merge_rig),
                            std::sync::Arc::clone(&shared),
                            n,
                            body.exists(),
                            breaks.clone(),
                            cav_core::sway::SwayMergeRung::RigidLean,
                            false,
                        );
                        per_tower.push(TowerSwayRead::Merged {
                            source,
                            static_higher: None,
                            merge_ledger: plan.ledger,
                            max_nodes: merged_max_nodes,
                        });
                    }
                    cav_core::sway::SwayMergeRung::MovingPointMass => {
                        let source = crate::sway_ledger::FarMergeSwaySource::new(
                            std::sync::Arc::clone(&merge_rig),
                            std::sync::Arc::clone(&shared),
                            n,
                            body.exists(),
                            breaks.clone(),
                            cav_core::sway::SwayMergeRung::MovingPointMass,
                            !infinite_life,
                        );
                        let static_higher = infinite_life.then(|| {
                            source.static_rest_higher_reading(readers.of(at), tower_positions[at], body_pose)
                        });
                        per_tower.push(TowerSwayRead::Merged {
                            source,
                            static_higher,
                            merge_ledger: plan.ledger,
                            max_nodes: merged_max_nodes,
                        });
                    }
                }
            }
            let still = (!rig.is_moving() && infinite_life).then(|| std::sync::Mutex::new(Vec::new()));
            return Ok((
                VoxelBody {
                    source: Shaped::SwayMerged(Box::new(SwayRigTowers { full, per_tower })),
                    max_nodes: full_max_nodes,
                    still,
                },
                Some(ledger),
            ));
        }

        let tolerance = sway.tolerance.unwrap_or(cav_core::sway::DEFAULT_POPULATION_TOLERANCE_RAD);
        let ledger = SwayLedger {
            tolerance,
            towers: vec![
                TowerSwayLedger { ledger: 0.0, visual_objects: 0, physical_objects: 1 };
                spec.array.towers.len()
            ],
        };
        let source = crate::rig::Rigged::from_compiled_trees(
            rig,
            compiled,
            trees,
            &shared,
            n,
            body.exists(),
            &breaks,
        )?;
        let max_nodes = check_work(source.cubes(), source.len())?;
        return Ok((
            VoxelBody { source: Shaped::Rigged(Box::new(source)), max_nodes, still: None },
            Some(ledger),
        ));
    }

    let source = crate::rig::Rigged::new(rig, &spec.materials, &shared, n, body.exists(), &breaks)?;
    let max_nodes = check_work(source.cubes(), source.len())?;
    let still = (!rig.is_moving() && static_pose && body.appears.is_none() && body.vanishes.is_none())
        .then(|| std::sync::Mutex::new(Vec::new()));
    Ok((VoxelBody { source: Shaped::Rigged(Box::new(source)), max_nodes, still }, None))
}

/// The uniform density of `Exact` body `n` whose solid is `solid`: its material's (kg/m³), or its
/// `mass` over the solid's volume, area or length when it has none (kg/m³, kg/m² or kg/m).
///
/// # Errors
/// When its material is found neither in the scene nor in the library.
pub(crate) fn exact_density(
    spec: &SceneSpec,
    n: usize,
    solid: &dyn cav_core::analytic::Analytic,
) -> Result<f64, String> {
    let body = &spec.bodies[n];
    let shape = body.shape.as_ref().ok_or("not a shaped body")?;
    match shape.materials(&spec.materials, "material")?.first() {
        Some(material) => Ok(material.density),
        None => Ok(body.mass / solid.measure()),
    }
}
/// A body watched while it is read: it is the body as a [`Source`], and it notes whether its
/// surface (or, for a point, a millimetre about it) came between the two arms of an
/// interferometer at any node the read evaluated.
///
/// The check rides on the read's own nodes, so it is inside the read's budget of work
/// ([`cav_core::forward::MAX_NODES`]) by construction. (In S1 it was a second pass over the
/// flight at a quarter of the spacing: up to 480,000 nodes that no budget counted.)
struct Watched<'a, P: Fn(Time) -> Vec3 + Sync> {
    body: &'a Mass<P>,
    /// How near the atoms' path counts as on it, metres.
    reach: f64,
    crossed: std::sync::atomic::AtomicBool,
}

impl<'a, P: Fn(Time) -> Vec3 + Sync> Watched<'a, P> {
    fn new(body: &'a Mass<P>) -> Self {
        Self { body, reach: body.radius.max(1e-3), crossed: std::sync::atomic::AtomicBool::new(false) }
    }

    /// Whether the body came between an interferometer's arms during the reads so far.
    fn crossed(&self) -> bool {
        self.crossed.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl<P: Fn(Time) -> Vec3 + Sync> cav_core::forward::Source for Watched<'_, P> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        if time >= self.body.exists.0 && time < self.body.exists.1 && !self.crossed() {
            let offset = (self.body.position)(time) - tower;
            let reach = self.reach;
            // Between the two arms of an interferometer, give or take the body's reach.
            if offset.x.hypot(offset.y) <= reach
                && heights
                    .iter()
                    .any(|height| offset.z >= height + lower - reach && offset.z <= height + upper + reach)
            {
                self.crossed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.body.difference(tower, heights, lower, upper, time)
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        self.body.breaks(from, to, out);
    }
}

/// What every tower reads over the timeline.
///
/// Laid out as its [`Shots`] are: tower after tower, each its own number of shots (CSR), tower
/// `d`'s values at `starts[d]..starts[d + 1]` of every per-shot array. [`Self::channel`],
/// [`Self::times`], [`Self::readouts`] and [`Self::taken`] give one tower's.
#[derive(Clone, Debug, PartialEq)]
pub struct Signal {
    /// When the array's clock reads each shot out, tower after tower. A tower with an
    /// offset reads out that much later: [`Self::readout`].
    pub clock: Vec<Time>,
    /// Where each tower's shots begin in every per-shot array, and where the last tower's end:
    /// one more entry than there are towers, the first 0.
    pub starts: Vec<usize>,
    /// How many towers there are.
    pub towers: usize,
    /// The run's shot that is each tower's first, from 0 ([`Shots::first`]): 0 unless the
    /// signal is of a window.
    pub first: Vec<u64>,
    /// How much later than its clock each tower reads out, seconds, in the towers' order.
    pub offsets: Vec<f64>,
    /// Each tower's 2T, seconds, in the towers' order.
    pub flights: Vec<f64>,
    /// Whether each tower took each of its shots, laid out as `clock`. A shot not taken holds
    /// zeros, which are not measurements.
    pub valid: Vec<bool>,
    /// δφ₁ of each shot of each tower, radians, laid out as `clock`.
    pub lower: Vec<f64>,
    /// δφ₂ likewise.
    pub upper: Vec<f64>,
    /// ΔΦ likewise, with each tower's sign: **the sum of the four channels** ([`Part`], in their
    /// order), `((targets + ambient) + uldm) + noise` ([`crate::channels::add4`]), bit for bit.
    /// Written only through [`Self::add_in`], [`Self::inject`] and [`Self::add_noise`], which keep
    /// it so; the channels are read through [`Self::part`] and [`Self::parts`].
    pub gradiometer: Vec<f64>,
    /// Whether the signal holds its channels apart. Until a source is ambient, a tone is injected
    /// or noise is added, the `targets` *are* `gradiometer` (the old running sum, no second copy),
    /// and the arrays below are empty; the first of those makes them (`targets` as a copy).
    split: bool,
    /// ΔΦ of the sources whose channel is `Target`, laid out as `clock`; empty unless `split`.
    targets: Vec<f64>,
    /// ΔΦ of the bodies declared `Ambient`; empty while there are none.
    ambient: Vec<f64>,
    /// What the scene's injections put on ΔΦ; empty while there are none.
    uldm: Vec<f64>,
    /// The readout's noise on ΔΦ (TASK-S11-08); empty while there is none.
    noise: Vec<f64>,
    /// The largest quadrature estimate of any source's any shot, radians.
    pub estimate: f64,
    /// The same for each tower on its own, radians, in the towers' order: the largest non-sway
    /// estimate of any one source's any shot at that tower, plus the sum of unread visual-sway
    /// bounds at that tower (`TASK-S6-35`).
    pub estimates: Vec<f64>,
    /// Per-tower estimate composition: `estimates[at] = non_sway_estimates[at] + sway[at] +
    /// merge_estimates[at]`, combining quadrature maxima with additive visual-sway and physical
    /// far-merge ledgers without floating-point subtraction (`TASK-S6-35`, `TASK-S6-36`).
    non_sway_estimates: Vec<f64>,
    /// Additive per-tower physical sway far-merge ledger sum across sources (`TASK-S6-36`).
    merge_estimates: Vec<f64>,
    /// Whether every read of every source settled to the tolerance and read all its matter.
    pub settled: bool,
    /// `Some(r)` when some source's matter was left out: the world read only within `r` metres
    /// of the towers' atoms ([`Contribution::truncated`]). `None` when everything was read.
    pub truncated: Option<f64>,
    /// How the world was read, when the scene has one and it was read ([`Contribution::world`]).
    pub world: Option<WorldLedger>,
    /// Unread visual-only sway ledger across all swaying objects in the scene (`TASK-S6-35`).
    /// `None` when the scene holds no swaying objects.
    pub sway: Option<SwayLedger>,
    /// What a person should know about these readings.
    pub warnings: Vec<Warning>,
}

/// The shots of a tower made together by one block of work in [`Signal::put_noise`].
pub const NOISE_BLOCK: usize = 4096;

impl Signal {
    /// Resident heap bytes owned by this signal's channel and schedule arrays.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let world_bytes = self.world.as_ref().map_or(0, |w| {
            w.towers.capacity() * size_of::<TowerLedger>()
                + w.towers
                    .iter()
                    .map(|t| (t.per_level.capacity() + t.blocks_per_level.capacity()) * size_of::<usize>())
                    .sum::<usize>()
        });
        let sway_bytes = self.sway.as_ref().map_or(0, |s| s.towers.capacity() * size_of::<TowerSwayLedger>());
        self.clock.capacity() * size_of::<Time>()
            + self.starts.capacity() * size_of::<usize>()
            + self.first.capacity() * size_of::<u64>()
            + (self.offsets.capacity()
                + self.flights.capacity()
                + self.lower.capacity()
                + self.upper.capacity()
                + self.gradiometer.capacity()
                + self.targets.capacity()
                + self.ambient.capacity()
                + self.uldm.capacity()
                + self.noise.capacity()
                + self.estimates.capacity()
                + self.non_sway_estimates.capacity()
                + self.merge_estimates.capacity())
                * size_of::<f64>()
            + self.valid.capacity() * size_of::<bool>()
            + world_bytes
            + sway_bytes
            + self.warnings.capacity() * size_of::<Warning>()
            + self.warnings.iter().map(|w| w.text.capacity()).sum::<usize>()
    }

    /// Reports this signal's resident bytes into `ledger` under `"forward"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("forward", self.resident_bytes() as u64, None);
    }
}

impl Signal {
    /// A signal of zeros for the scene's towers and shots: what the void reads, and what the sum
    /// starts from.
    #[must_use]
    pub fn silent(shots: &Shots) -> Self {
        let towers = shots.towers();
        let zeros = vec![0.0; shots.total()];
        Self {
            clock: shots.clock.clone(),
            starts: shots.starts.clone(),
            towers,
            first: shots.first.clone(),
            offsets: shots.offsets.clone(),
            flights: shots.flights.clone(),
            valid: shots.valid.clone(),
            lower: zeros.clone(),
            upper: zeros.clone(),
            gradiometer: zeros,
            split: false,
            targets: Vec::new(),
            ambient: Vec::new(),
            uldm: Vec::new(),
            noise: Vec::new(),
            estimate: 0.0,
            estimates: vec![0.0; towers],
            non_sway_estimates: vec![0.0; towers],
            merge_estimates: vec![0.0; towers],
            settled: true,
            truncated: None,
            world: None,
            sway: None,
            warnings: shots.warnings.clone(),
        }
    }

    /// Adds a source's contribution to the `Target` channel. The order of the additions is the
    /// order of the calls. Use [`Self::add_for`] when the scene is to hand: it puts the source in
    /// the channel the scene declares.
    ///
    /// # Panics
    /// When the contribution is for another number of towers or shots.
    pub fn add(&mut self, contribution: &Contribution) {
        self.add_in(contribution, SourceChannel::Target);
    }

    /// Adds `source`'s contribution to the channel `spec` declares for it ([`channel_of`]).
    ///
    /// # Panics
    /// When the contribution is for another number of towers or shots.
    pub fn add_for(&mut self, spec: &SceneSpec, source: SourceId, contribution: &Contribution) {
        self.add_in(contribution, channel_of(spec, source));
    }

    /// Adds a contribution to the given channel: its two interferometers' phases to the totals, its
    /// ΔΦ to the channel, and the observed ΔΦ re-formed from the four channels.
    ///
    /// # Panics
    /// When the contribution is for another number of towers or shots.
    pub fn add_in(&mut self, contribution: &Contribution, channel: SourceChannel) {
        assert_eq!(contribution.gradiometer.len(), self.gradiometer.len(), "another scene's contribution");
        for (sum, part) in [(&mut self.lower, &contribution.lower), (&mut self.upper, &contribution.upper)] {
            sum.iter_mut().zip(part).for_each(|(s, p)| *s += p);
        }
        match channel {
            // Nothing else yet: the targets are the observed phase itself, summed as ever.
            SourceChannel::Target if !self.split => {
                self.gradiometer.iter_mut().zip(&contribution.gradiometer).for_each(|(s, p)| *s += p);
            }
            SourceChannel::Target => {
                self.targets.iter_mut().zip(&contribution.gradiometer).for_each(|(s, p)| *s += p);
                self.resum();
            }
            SourceChannel::Ambient => {
                self.split();
                self.ambient.resize(self.gradiometer.len(), 0.0);
                self.ambient.iter_mut().zip(&contribution.gradiometer).for_each(|(s, p)| *s += p);
                self.resum();
            }
        }
        if let Some(part) = &contribution.sway {
            match &mut self.sway {
                None => self.sway = Some(part.clone()),
                Some(total) => total.merge(part),
            }
        }
        for (at, own) in self.estimates.iter_mut().enumerate() {
            let part_other =
                contribution.non_sway_estimates.get(at).copied().unwrap_or(contribution.estimates[at]);
            let part_merge = contribution.merge_estimates.get(at).copied().unwrap_or(0.0);
            self.non_sway_estimates[at] = self.non_sway_estimates[at].max(part_other);
            self.merge_estimates[at] += part_merge;
            let total_sway = self.sway.as_ref().and_then(|s| s.towers.get(at)).map_or(0.0, |t| t.ledger);
            let total_merge = self.merge_estimates[at];
            *own = match (total_sway > 0.0, total_merge > 0.0) {
                (false, false) => self.non_sway_estimates[at],
                (true, false) => self.non_sway_estimates[at] + total_sway,
                (false, true) => self.non_sway_estimates[at] + total_merge,
                (true, true) => self.non_sway_estimates[at] + total_sway + total_merge,
            };
        }
        self.estimate = self.estimate.max(contribution.estimate);
        for &est in &self.estimates {
            self.estimate = self.estimate.max(est);
        }
        self.settled &= contribution.settled;
        self.truncated = nearer(self.truncated, contribution.truncated);
        if contribution.world.is_some() {
            self.world.clone_from(&contribution.world);
        }
        self.warnings.extend(contribution.warnings.iter().cloned());
    }

    /// Holds the channels apart from here on: the targets are what the observed phase is now.
    fn split(&mut self) {
        if !self.split {
            self.targets.clone_from(&self.gradiometer);
            self.split = true;
        }
    }

    /// Forms the observed ΔΦ from the four channels: the one place that does. An absent channel
    /// (empty) is zero.
    fn resum(&mut self) {
        if !self.split {
            return;
        }
        let at = |channel: &[f64], i: usize| channel.get(i).copied().unwrap_or(0.0);
        for (i, phase) in self.gradiometer.iter_mut().enumerate() {
            *phase = crate::channels::add4(
                self.targets[i],
                at(&self.ambient, i),
                at(&self.uldm, i),
                at(&self.noise, i),
            );
        }
    }

    /// One channel of ΔΦ for every shot, laid out as `clock`, radians: borrowed when the signal
    /// holds it, zeros when it has none.
    #[must_use]
    pub fn part(&self, part: Part) -> std::borrow::Cow<'_, [f64]> {
        let held = match part {
            Part::Targets if !self.split => &self.gradiometer,
            Part::Targets => &self.targets,
            Part::Ambient => &self.ambient,
            Part::Uldm => &self.uldm,
            Part::Noise => &self.noise,
        };
        if held.is_empty() && !self.gradiometer.is_empty() {
            std::borrow::Cow::Owned(vec![0.0; self.gradiometer.len()])
        } else {
            std::borrow::Cow::Borrowed(held)
        }
    }

    /// The four channels of shot `at` (an index into the arrays laid out as `clock`): targets,
    /// ambient, uldm, noise, radians. Their sum, in that order, is `gradiometer[at]`.
    #[must_use]
    pub fn parts(&self, at: usize) -> [f64; 4] {
        let held = |channel: &[f64]| channel.get(at).copied().unwrap_or(0.0);
        let targets = if self.split { self.targets[at] } else { self.gradiometer[at] };
        [targets, held(&self.ambient), held(&self.uldm), held(&self.noise)]
    }

    /// Puts the scene's injections on the signal: the `uldm` channel is made again from them (so
    /// calling it twice is the same as once), each tone evaluated at each taken shot's readout
    /// ([`crate::channels::Injection::phase`]), a shot not taken holding 0.
    pub fn inject(&mut self, spec: &SceneSpec) {
        self.inject_all(&spec.injections);
    }

    /// [`Self::inject`] for the injections alone (a caller that holds them and not the scene).
    pub fn inject_all(&mut self, injections: &[crate::Injection]) {
        if injections.is_empty() {
            if !self.uldm.is_empty() {
                self.uldm = Vec::new();
                self.resum();
            }
            return;
        }
        self.split();
        self.uldm.resize(self.gradiometer.len(), 0.0);
        for tower in 0..self.towers {
            for k in 0..self.count(tower) {
                let at = self.starts[tower] + k;
                self.uldm[at] = if self.valid[at] {
                    let readout = self.readout(tower, k);
                    injections.iter().fold(0.0, |sum, injection| sum + injection.phase(tower, readout))
                } else {
                    0.0
                };
            }
        }
        self.resum();
    }

    /// Adds `values` (radians, laid out as `clock`) to the `noise` channel: how the noise model
    /// (TASK-S11-08) puts its draws on the signal, a shot not taken staying 0.
    ///
    /// # Panics
    /// When `values` is not one number for each shot.
    pub fn add_noise(&mut self, values: &[f64]) {
        assert_eq!(values.len(), self.gradiometer.len(), "one noise value for each shot");
        self.split();
        self.noise.resize(self.gradiometer.len(), 0.0);
        for (at, value) in values.iter().enumerate() {
            if self.valid[at] {
                self.noise[at] += value;
            }
        }
        self.resum();
    }

    /// Puts the noise of `model` on the signal: the `noise` channel is made again from it (so
    /// calling it twice is the same as once), shot `k` of tower `d` getting
    /// [`crate::noise::TowerNoise::phase`] of the run's shot number `first[d] + k` at its readout
    /// time, and a shot not taken holding 0. A model with no noise empties the channel, so a
    /// scene without noise keeps every bit of every channel (N6).
    ///
    /// Each tower is made in blocks of [`NOISE_BLOCK`] shots on the pool; a shot's value does not
    /// depend on its block (it is a function of its key and time), so the bits are the same on
    /// any number of threads.
    pub fn put_noise(&mut self, model: &crate::noise::NoiseModel) {
        if model.is_empty() {
            if !self.noise.is_empty() {
                self.noise = Vec::new();
                self.resum();
            }
            return;
        }
        cav_prof::span!("noise.put");
        let mut values = vec![0.0; self.gradiometer.len()];
        for tower in 0..self.towers {
            let pieces = model.pieces(tower);
            if pieces == 0 && model.tower(tower).is_none() {
                continue;
            }
            let count = self.count(tower);
            let start = self.starts[tower];
            let blocks = count.div_ceil(NOISE_BLOCK);
            let made = crate::pool::map(crate::read::threads(), blocks, &|block| {
                // One sweep for each piece of the tower's noise, made when a shot first needs it.
                let mut sweeps: Vec<Option<crate::noise::Sweep>> = (0..=pieces).map(|_| None).collect();
                (block * NOISE_BLOCK..count.min((block + 1) * NOISE_BLOCK))
                    .map(|k| {
                        if !self.valid[start + k] {
                            return 0.0;
                        }
                        let readout = self.readout(tower, k);
                        let (piece, noise) = model.tower_at(tower, readout);
                        let Some(noise) = noise else { return 0.0 };
                        let sweep = sweeps[piece].get_or_insert_with(|| noise.sweep());
                        noise.phase_with(sweep, self.first[tower] + k as u64, readout)
                    })
                    .collect::<Vec<f64>>()
            });
            for (block, part) in made.into_iter().enumerate() {
                values[start + block * NOISE_BLOCK..][..part.len()].copy_from_slice(&part);
            }
            cav_prof::count!(work, "noise.shots", count as u64);
        }
        self.split();
        self.noise = values;
        self.resum();
    }

    /// [`Self::put_noise`] for the noise a scene's spec describes.
    ///
    /// # Errors
    /// When the spec's noise does not compile ([`crate::noise::NoiseModel::compile`]).
    pub fn put_noise_of(&mut self, spec: &SceneSpec) -> Result<(), String> {
        self.put_noise(&crate::noise::NoiseModel::compile(spec)?);
        Ok(())
    }

    /// How many shots tower `tower` (from 0) has, taken or not.
    #[must_use]
    pub fn count(&self, tower: usize) -> usize {
        self.starts[tower + 1] - self.starts[tower]
    }

    /// The most shots any one tower has; zero with no towers.
    #[must_use]
    pub fn most(&self) -> usize {
        (0..self.towers).map(|d| self.count(d)).max().unwrap_or(0)
    }

    /// Tower `tower`'s shots on the array's clock (before its offset).
    #[must_use]
    pub fn times(&self, tower: usize) -> &[Time] {
        &self.clock[self.starts[tower]..self.starts[tower + 1]]
    }

    /// When tower `tower` (from 0) read its shot `k` out.
    #[must_use]
    pub fn readout(&self, tower: usize, k: usize) -> Time {
        self.clock[self.starts[tower] + k] + self.offsets[tower]
    }

    /// Tower `tower`'s own readout times, one for each of its shots.
    #[must_use]
    pub fn readouts(&self, tower: usize) -> Vec<Time> {
        let offset = self.offsets[tower];
        self.times(tower).iter().map(|time| *time + offset).collect()
    }

    /// Whether tower `tower` took each of its shots.
    ///
    /// # Panics
    /// When there is no such tower.
    #[must_use]
    pub fn taken(&self, tower: usize) -> &[bool] {
        &self.valid[self.starts[tower]..self.starts[tower + 1]]
    }

    /// One channel of one tower (from 0): a value for each of its shots.
    ///
    /// # Panics
    /// When there is no such tower.
    #[must_use]
    pub fn channel(&self, tower: usize, channel: Channel) -> &[f64] {
        assert!(tower < self.towers, "there is no tower {}", tower + 1);
        let all = match channel {
            Channel::Gradiometer => &self.gradiometer,
            Channel::Lower => &self.lower,
            Channel::Upper => &self.upper,
        };
        &all[self.starts[tower]..self.starts[tower + 1]]
    }
}
fn push_sway_overflow_warnings(total: &mut Signal, towers: &[crate::spec::TowerSpec]) {
    let Some(sway) = &total.sway else { return };
    if sway.within_tolerance() {
        return;
    }
    let tau = sway.tolerance;
    for (at, (tower, entry)) in towers.iter().zip(&sway.towers).enumerate() {
        if !entry.ledger.is_finite() || !tau.is_finite() || entry.ledger > tau {
            total.warnings.push(Warning::about(
                at,
                format!(
                    "visual sway at {}: unread bounds sum to {:.1e} rad, {:.1e} over τ ({tau:.0e} rad)",
                    tower.label,
                    entry.ledger,
                    entry.ledger - tau
                ),
            ));
        }
    }
}

/// The scene's signal, computed here and now: every source's contribution, summed in the order
/// of [`sources`].
///
/// # Errors
/// When the timeline holds too many shots.
pub fn signal(spec: &SceneSpec) -> Result<Signal, String> {
    signal_of(spec, &shots(spec)?)
}

/// The signal for the given shots: every source's contribution, summed in the order of
/// [`sources`].
///
/// # Errors
/// When the towers' shots together are more than [`MAX_SIGNAL_VALUES`].
pub fn signal_of(spec: &SceneSpec, shots: &Shots) -> Result<Signal, String> {
    let resolved = spec.resolved()?;
    let spec = &*resolved;
    fits(1, shots.total())?;
    cav_prof::span!(L1, "bake.signal", shots.total() as u32);
    cav_prof::count!(work, "bake.shots", shots.total() as u64);
    let half_space = spec.floor.as_ref().is_some_and(|f| f.kind == FloorKind::HalfSpace);
    let mut total = Signal::silent(shots);
    for source in sources(spec) {
        cav_prof::count!(work, "bake.steps", 1);
        let part = contribution(spec, source, shots, &|| false).expect("not cancelled");
        let allow_pos_inf = half_space && source == SourceId::Floor;
        for (name, values) in [
            ("gradiometer", &part.gradiometer),
            ("lower interferometer", &part.lower),
            ("upper interferometer", &part.upper),
        ] {
            let bad = if allow_pos_inf && name != "gradiometer" {
                values.iter().position(|v| v.is_nan() || *v == f64::NEG_INFINITY)
            } else {
                values.iter().position(|v| !v.is_finite())
            };
            if let Some(at) = bad {
                return Err(format!(
                    "the {name}'s value {at} is not a number (or is infinite): a live body's law is \
                     unstable at its step (a smaller step, a softer spring or less drag), or another \
                     source is singular"
                ));
            }
        }
        total.add_for(spec, source, &part);
    }
    total.inject(spec);
    total.put_noise_of(spec)?;
    push_sway_overflow_warnings(&mut total, &spec.array.towers);
    // Every channel of the summed signal must also be finite (except the two interferometers' own
    // +∞ over a half-space floor), and no estimate may be NaN or negative.
    for (name, values) in [
        ("gradiometer", &total.gradiometer),
        ("lower interferometer", &total.lower),
        ("upper interferometer", &total.upper),
    ] {
        let bad = if half_space && name != "gradiometer" {
            values.iter().position(|v| v.is_nan() || *v == f64::NEG_INFINITY)
        } else {
            values.iter().position(|v| !v.is_finite())
        };
        if let Some(at) = bad {
            return Err(format!(
                "the {name}'s value {at} is not a number (or is infinite): a live body's law is unstable \
                 at its step (a smaller step, a softer spring or less drag), or another source is singular"
            ));
        }
    }
    if total.estimate.is_nan() || total.estimate < 0.0 {
        return Err("the signal's error estimate is not a number".into());
    }
    if let Some(d) = total.estimates.iter().position(|e| e.is_nan() || *e < 0.0) {
        return Err(format!("tower {}'s error estimate is not a number", d + 1));
    }
    Ok(total)
}

/// The signal for shots that every tower reads out together at the given times, which need not
/// be the scene's own (the towers' offsets are not applied).
///
/// # Errors
/// When towers × shots is more than [`MAX_SIGNAL_VALUES`].
pub fn signal_at<T: Into<Time>>(spec: &SceneSpec, times: Vec<T>) -> Result<Signal, String> {
    fits(spec.array.towers.len(), times.len())?;
    signal_of(spec, &Shots::together(spec, times))
}

/// What every tower would read from one shot.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadingAt {
    /// When the shot is read out, on the scene's clock.
    pub time: Time,
    /// Each tower's phases, in the towers' order.
    pub towers: Vec<Phases>,
    /// The largest quadrature estimate of any source at any tower, radians.
    pub estimate: f64,
    /// Whether every read settled to the tolerance and read all its matter.
    pub settled: bool,
    /// `Some(r)` when the world was read only within `r` metres of the towers ([`Signal::truncated`]).
    pub truncated: Option<f64>,
    /// How the world was read ([`Signal::world`]).
    pub world: Option<WorldLedger>,
    /// Unread visual-only sway ledger across all swaying objects ([`Signal::sway`]).
    pub sway: Option<SwayLedger>,
    /// What a person should know about these numbers: a reading that did not settle, a body in
    /// the atoms' path, an unbounded floor.
    pub warnings: Vec<Warning>,
}

/// What each tower would read from a shot read out at `time`: the live reading under the
/// playhead, with the audit's estimate and its warnings. `cancelled` is asked as it goes; when it
/// says yes the work stops and nothing is returned.
#[must_use]
pub fn reading(
    spec: &SceneSpec,
    time: impl Into<Time>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<ReadingAt> {
    reading_in(&one_call(), spec, time, cancelled)
}

/// [`reading`] with the world read through `store` ([`contribution_in`]): the playhead's reading
/// of a world whose read `store` holds (the signal's, kept by the engine) is composed from it,
/// the same bits as reading it, since a static world's read does not depend on the readout.
#[must_use]
pub fn reading_in(
    store: &WorldStore,
    spec: &SceneSpec,
    time: impl Into<Time>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Option<ReadingAt> {
    let time = time.into();
    let resolved = spec.resolved().ok()?;
    let spec = &*resolved;
    let shot = Shots::together(spec, vec![time]);
    let mut total = Signal::silent(&shot);
    for source in sources(spec) {
        total.add_for(spec, source, &contribution_in(store, spec, source, &shot, cancelled)?);
    }
    total.inject(spec);
    push_sway_overflow_warnings(&mut total, &spec.array.towers);
    let towers = (0..total.towers)
        .map(|t| Phases { lower: total.lower[t], upper: total.upper[t], gradiometer: total.gradiometer[t] })
        .collect();
    Some(ReadingAt {
        time,
        towers,
        estimate: total.estimate,
        settled: total.settled,
        truncated: total.truncated,
        world: total.world,
        sway: total.sway,
        warnings: total.warnings,
    })
}

/// A scene with only the listed bodies kept, for reading sources apart.
#[must_use]
pub fn only(spec: &SceneSpec, bodies: &[usize]) -> SceneSpec {
    let mut scene = spec.clone();
    scene.bodies = bodies.iter().map(|&n| spec.bodies[n].clone()).collect();
    scene
}

/// Evaluates the full signal of `spec` with acoustic physical coupling explicitly toggled
/// (`enabled`) and an optional [`AcousticCouplingControl`] arm (`TASK-S31-15`).
///
/// When `enabled == false` and `control == AcousticCouplingControl::Physical`, all emitters have
/// `physical_coupling = false`, producing readings **bit-identical** to a scene without audio.
/// [`AcousticCouplingControl::NonZeroResidueWhenOffControl`] adds a tiny synthetic perturbation when
/// off to verify bit-identity detection fails.
///
/// # Errors
/// As [`signal`].
pub fn signal_with_acoustic_control(
    spec: &SceneSpec,
    enabled: bool,
    control: AcousticCouplingControl,
) -> Result<Signal, String> {
    let mut tuned = spec.clone();
    for emitter in &mut tuned.emitters {
        emitter.physical_coupling = enabled;
    }
    let mut out = with_acoustic_control(control, || signal(&tuned))?;
    if !enabled && control == AcousticCouplingControl::NonZeroResidueWhenOffControl {
        for v in [&mut out.lower, &mut out.gradiometer] {
            if let Some(first) = v.first_mut() {
                *first += 1.0e-12;
            }
        }
    }
    Ok(out)
}

/// Evaluates [`reading`] at `time` with explicit acoustic physical coupling toggle `enabled` and
/// [`AcousticCouplingControl`] arm (`TASK-S31-15`).
#[must_use]
pub fn reading_with_acoustic_control(
    spec: &SceneSpec,
    time: impl Into<Time>,
    enabled: bool,
    control: AcousticCouplingControl,
) -> Option<ReadingAt> {
    let mut tuned = spec.clone();
    for emitter in &mut tuned.emitters {
        emitter.physical_coupling = enabled;
    }
    let mut out = with_acoustic_control(control, || reading(&tuned, time, &|| false))?;
    if !enabled
        && control == AcousticCouplingControl::NonZeroResidueWhenOffControl
        && let Some(first) = out.towers.first_mut()
    {
        first.lower += 1.0e-12;
        first.gradiometer += 1.0e-12;
    }
    Some(out)
}

/// Calibrates the vertical gradiometer sensitivity `(scale_rad_per_s2, centroid_z_above_base_m)`
/// for `instrument` by feeding an exact unit vertical gravity gradient potential
/// `V(z) / G = -0.5 * z^2 / G` (`T_zz = +1.0 s^-2`) through [`Reader::read`].
#[must_use]
pub fn gradiometer_sensitivity(instrument: &cav_core::forward::Instrument) -> (f64, f64) {
    struct UnitVerticalGradient(f64);
    impl cav_core::forward::Source for UnitVerticalGradient {
        fn difference(
            &self,
            _tower: Vec3,
            heights: [f64; 2],
            lower: f64,
            upper: f64,
            _time: Time,
        ) -> [f64; 2] {
            heights.map(|h| {
                let z_l = h + lower;
                let z_u = h + upper;
                -((z_u * z_u) - (z_l * z_l)) / (2.0 * self.0)
            })
        }
    }

    let reader = Reader::new(*instrument);
    let reading = reader.read(Vec3::ZERO, &UnitVerticalGradient(instrument.big_g), Time::ZERO);
    let scale = reading.gradiometer(instrument.sign);

    let flight = instrument.flight(&[]);
    let mut w_z = 0.0;
    let mut w_tot = 0.0;
    for node in &flight.nodes {
        let dz = node.upper - node.lower;
        let z_arm_mid = 0.5 * (node.upper + node.lower);
        let contrib = node.weight * dz;
        w_tot += contrib;
        w_z += contrib * (0.5 * instrument.ifo_separation + z_arm_mid);
    }
    let centroid = if w_tot.abs() > 0.0 { w_z / w_tot } else { 0.5 * instrument.ifo_separation };
    (scale, centroid)
}

/// Converts a tower's differential gradiometer phase `delta_phi` (radians) to measured vertical
/// gravity gradient `T_zz` (`s^-2`) using [`gradiometer_sensitivity`], returning `None` if `scale == 0.0`.
#[must_use]
pub fn phase_to_gradient_s2(instrument: &cav_core::forward::Instrument, delta_phi_rad: f64) -> Option<f64> {
    let (scale, _) = gradiometer_sensitivity(instrument);
    if scale == 0.0 || !scale.is_finite() { None } else { Some(delta_phi_rad / scale) }
}

#[cfg(test)]
mod tests {

    #[test]
    fn every_field_of_the_instrument_is_in_its_reader_key() {
        use cav_core::forward::{Instrument, Quadrature};
        let base = Instrument::aion10();
        let key = instrument_key(&base);
        // One field at a time: each change gives another key (and so another reader).
        let changed: Vec<(&str, Instrument)> = vec![
            ("ifo_separation", Instrument { ifo_separation: 4.0, ..base }),
            ("half_sequence", Instrument { half_sequence: 0.7, ..base }),
            ("launch_velocity", Instrument { launch_velocity: 3.9, ..base }),
            ("gravity", Instrument { gravity: 9.8, ..base }),
            ("atom_mass", Instrument { atom_mass: base.atom_mass * 1.01, ..base }),
            ("hbar", Instrument { hbar: base.hbar * 1.01, ..base }),
            ("big_g", Instrument { big_g: base.big_g * 1.01, ..base }),
            ("wavelength", Instrument { wavelength: base.wavelength * 1.01, ..base }),
            ("kicks", Instrument { kicks: base.kicks + 1.0, ..base }),
            ("floor", Instrument { floor: !base.floor, ..base }),
            ("sign", Instrument { sign: Sign::UpperMinusLower, ..base }),
            ("quadrature", Instrument { quadrature: Quadrature::Gauss { order: 5, panel: 0.1 }, ..base }),
            (
                "quadrature panel",
                Instrument { quadrature: Quadrature::Gauss { order: 6, panel: 0.05 }, ..base },
            ),
        ];
        for (field, instrument) in &changed {
            assert_ne!(instrument_key(instrument), key, "{field} is not in the key");
        }
        // Control: the same instrument (and −0 for +0) gives the same key.
        assert_eq!(instrument_key(&Instrument { ..base }), key);
    }

    use super::*;
    use crate::{BodySpec, FloorSpec, dev};
    use cav_core::forward::Source;
    use cav_validate::Measured;

    const CHANNELS: [Channel; 3] = Channel::ALL;

    fn peak(values: &[f64]) -> f64 {
        values.iter().fold(0.0f64, |m, v| m.max(v.abs()))
    }

    /// The largest difference between two series, as a fraction of the second's peak.
    fn worst_of_peak(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs())) / peak(b)
    }

    #[test]
    fn shots_are_the_timeline_s_shots() {
        let spec = SceneSpec::room();
        let times = readouts(&spec).unwrap();
        assert_eq!(times, [1.46, 3.46, 5.46, 7.46, 9.46, 11.46], "launched at 0, 2 … 10 s, read 2T later");
        // A timeline that ends inside a cycle still launches that shot.
        let longer = SceneSpec { duration: 12.5, ..SceneSpec::room() };
        assert_eq!(readouts(&longer).unwrap().len(), 7);
        // Control: too many shots are refused with the count, not attempted.
        let mut huge = SceneSpec { duration: 1.0e6, ..SceneSpec::room() };
        huge.array.instrument.half_sequence = 0.001;
        huge.array.instrument.cycle = 0.0021;
        assert_eq!(huge.validate(), Ok(()));
        assert!(readouts(&huge).unwrap_err().contains("at most 2000000"));
    }

    cav_validate::case! {
        test: validation_void_reads_exactly_zero,
        name: "nulls.void",
        subsystem: "nulls",
        slice: "S1",
        reference: Exact,
        against: "the void: the array and nothing else; values of any channel of any tower's any shot that are not exactly zero",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let count = |spec: &SceneSpec| {
                let signal = signal(spec).unwrap();
                assert_eq!(signal.times(0).len() * signal.towers, 30, "five towers, six shots");
                let all = signal.lower.iter().chain(&signal.upper).chain(&signal.gradiometer);
                all.filter(|v| v.to_bits() != 0).count()
            };
            // Control: one kilogram anywhere, and the count is not zero.
            let mut touched = dev::void();
            touched.bodies.push(BodySpec::point("speck", 1.0, [50.0, 50.0, 50.0]));
            assert_eq!(count(&touched), 90, "every value of every channel feels a speck 87 m away");
            Measured::Error(count(&dev::void()) as f64)
        },
    }

    cav_validate::case! {
        test: validation_infinite_floor_null,
        name: "nulls.infinite_floor",
        subsystem: "nulls",
        slice: "S1",
        reference: ClosedForm,
        against: "an infinite uniform slab (and the half-space) gives uniform g: the forward model's reading of the slab at each of five towers at different heights, lower minus upper; values over five towers and six shots that are not exactly zero",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let nonzero = |spec: &SceneSpec| {
                signal(spec).unwrap().gradiometer.iter().filter(|v| v.to_bits() != 0).count()
            };
            // The half-space of the dev scene, and a slab under towers standing at different heights.
            let mut slab = dev::infinite_floor();
            slab.floor = Some(FloorSpec { friction: None, restitution: None, height: -0.3, kind: FloorKind::Slab { thickness: 1.0 }, density: 2400.0, gradient: None });
            for (n, tower) in slab.array.towers.iter_mut().enumerate() {
                tower.position[2] = 0.37 * n as f64;
            }
            assert_eq!(slab.validate(), Ok(()));
            let read = signal(&slab).unwrap();
            // Each interferometer does feel the slab: k_eff·2πGρh·T², about 4.8e3 rad, the same for both.
            assert!((read.channel(3, Channel::Lower)[2] / 4.8e3 - 1.0).abs() < 0.02, "{}", read.lower[0]);
            assert_eq!(read.lower, read.upper);
            // The half-space's own phase is unbounded, and says so; its difference is still nothing.
            let half = signal(&dev::infinite_floor()).unwrap();
            assert!(half.lower.iter().all(|v| *v == f64::INFINITY) && half.warnings[0].contains("half-space"));
            // Control: the null is computed, and a floor that is not uniform in depth for the two
            // interferometers would show. Here: the same reading with one interferometer's part doubled.
            let reader = Reader::new(slab.array.instrument.instrument());
            let reading = reader.read(Vec3::ZERO, &Slab { density: 2400.0, thickness: 1.0 }, 0.0);
            assert_eq!((reading.lower - reading.upper).to_bits(), 0f64.to_bits());
            assert!((2.0 * reading.lower - reading.upper).abs() > 1e3);
            // Control: a body beside the slab is read through it; the null is the slab's, not a stuck zero.
            let mut with_body = slab.clone();
            with_body.bodies.push(BodySpec::point("mass", 10.0, [3.0, 0.0, 1.0]));
            assert_eq!(nonzero(&with_body), 30);
            Measured::Error((nonzero(&slab) + nonzero(&dev::infinite_floor())) as f64)
        },
    }

    cav_validate::case! {
        test: validation_superposition_is_exact,
        name: "scenes.superposition",
        subsystem: "scenes",
        slice: "S1",
        reference: Exact,
        against: "superposition: A alone, B alone, A + B; values of any channel, tower and shot where the reading of both is not the sum of the two, to the bit",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let scene = dev::superposition();
            let (a, b, both) = (
                signal(&only(&scene, &[0])).unwrap(),
                signal(&only(&scene, &[1])).unwrap(),
                signal(&scene).unwrap(),
            );
            let mut differing = 0;
            for tower in 0..both.towers {
                for channel in CHANNELS {
                    let (x, y, sum) = (a.channel(tower, channel), b.channel(tower, channel), both.channel(tower, channel));
                    differing += (0..sum.len()).filter(|&k| (x[k] + y[k]).to_bits() != sum[k].to_bits()).count();
                }
            }
            // Control: the two parts are different things of comparable size, so a sum that dropped one would show.
            assert!(peak(a.channel(0, Channel::Gradiometer)) > 1e-4 && peak(b.channel(0, Channel::Gradiometer)) > 1e-4);
            assert_ne!(a.gradiometer, both.gradiometer);
            Measured::Error(differing as f64)
        },
    }

    cav_validate::case! {
        test: validation_mirror_pair_swaps,
        name: "scenes.mirror_pair",
        subsystem: "scenes",
        slice: "S1",
        reference: Exact,
        against: "mirror-pair: towers 2 and 3 swap their readings of the two bodies, and towers 1, 4 and 5 read the same from each; values that differ, to the bit",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let scene = dev::mirror_pair();
            let (east, west) = (signal(&only(&scene, &[0])).unwrap(), signal(&only(&scene, &[1])).unwrap());
            let differing = |a: &[f64], b: &[f64]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let mut wrong = 0;
            for channel in CHANNELS {
                // Towers 2 (x = +4) and 3 (x = −4) are each other's mirror image.
                wrong += differing(east.channel(1, channel), west.channel(2, channel));
                wrong += differing(east.channel(2, channel), west.channel(1, channel));
                for on_plane in [0, 3, 4] {
                    wrong += differing(east.channel(on_plane, channel), west.channel(on_plane, channel));
                }
            }
            // Control: the swap is a swap. Tower 2 does not read the east body as tower 3 does.
            assert!(worst_of_peak(east.channel(1, Channel::Gradiometer), east.channel(2, Channel::Gradiometer)) > 0.1);
            Measured::Error(wrong as f64)
        },
    }

    cav_validate::case! {
        test: validation_ring_orbit_is_constant,
        name: "scenes.ring_orbit",
        subsystem: "scenes",
        slice: "S1",
        reference: ClosedForm,
        against: "ring-orbit: a mass circling the centre tower at fixed radius and height reads the same every shot; largest departure from the mean as a fraction of it",
        unit: Relative,
        tolerance: 1e-12,
        measure: {
            let read = signal(&dev::ring_orbit()).unwrap();
            let ripple = |tower: usize| {
                let series = read.channel(tower, Channel::Gradiometer);
                let mean = series.iter().sum::<f64>() / series.len() as f64;
                series.iter().fold(0.0f64, |m, v| m.max((v - mean).abs())) / mean.abs()
            };
            assert_eq!(read.times(0).len(), 30);
            // Control: an outer tower sees the mass come and go.
            assert!(ripple(1) > 0.5, "tower 2's reading ripples by {}", ripple(1));
            Measured::Error(ripple(0))
        },
    }

    /// The forward body's series at tower `tower` against the backward body's, reversed.
    fn reversal_error(scene: &SceneSpec, tower: usize) -> f64 {
        let (there, back) = (signal(&only(scene, &[0])).unwrap(), signal(&only(scene, &[1])).unwrap());
        let mut reversed: Vec<f64> = back.channel(tower, Channel::Gradiometer).to_vec();
        reversed.reverse();
        worst_of_peak(&reversed, there.channel(tower, Channel::Gradiometer))
    }

    cav_validate::case! {
        test: validation_time_reversal_mirrors,
        name: "scenes.time_reversal",
        subsystem: "scenes",
        slice: "S1",
        reference: ClosedForm,
        against: "time-reversal: with the launch that closes the arms at 2T (u0 = gT - v_kick/2), a pass played backwards reads the forward pass's series in reverse; largest difference over five towers as a fraction of the peak",
        unit: Relative,
        tolerance: 1e-12,
        measure: {
            let scene = dev::time_reversal();
            // Control, and a number worth having: AION-10's 3.86 m/s with the floor is not symmetric.
            let mut aion = scene.clone();
            aion.array.instrument.launch_velocity = 3.86;
            let asymmetry = reversal_error(&aion, 0);
            eprintln!("time-reversal: with u0 = 3.86 m/s and the floor the reversed series differs by {asymmetry:e} of the peak");
            assert!(asymmetry > 1e-6, "{asymmetry:e}");
            let worst = (0..5).fold(0.0f64, |worst, tower| worst.max(reversal_error(&scene, tower)));
            Measured::Error(worst)
        },
    }

    cav_validate::case! {
        test: validation_switch_on_step_response,
        name: "scenes.switch_on",
        subsystem: "scenes",
        slice: "S1",
        reference: Exact,
        against: "switch-on: the shot in flight when the mass appears reads the always-there mass's integral from the switch to the readout (12 nodes on 2 ms panels); shots before read nothing, shots after read all of it; largest difference as a fraction of the full reading",
        unit: Relative,
        tolerance: 1e-10,
        measure: {
            let scene = dev::switch_on();
            let read = signal(&scene).unwrap();
            let mut always = scene.clone();
            always.bodies[0].appears = None;
            let full = signal(&always).unwrap();
            // The reference for the straddling shot: the same mass, a far finer rule, the flight cut at the switch.
            let instrument = scene.array.instrument.instrument();
            let fine = Reader::new(cav_core::forward::Instrument {
                quadrature: cav_core::forward::Quadrature::Gauss { order: 12, panel: 0.002 },
                ..instrument
            });
            let mut worst = 0.0f64;
            for tower in 0..read.towers {
                let (ours, whole) = (read.channel(tower, Channel::Lower), full.channel(tower, Channel::Lower));
                assert_eq!(&ours[..2], [0.0, 0.0], "launched at 0 and 2 s: over before the mass appears");
                let partial = fine.read(base(scene.array.towers[tower].position), &mass(&scene, 0), read.times(0)[2]).lower;
                worst = worst.max((ours[2] - partial).abs() / whole[2].abs());
                for k in 3..6 {
                    worst = worst.max((ours[k] - whole[k]).abs() / whole[k].abs());
                }
                // Control: the straddling shot is a part of the whole, neither nothing nor all of it.
                let share = ours[2] / whole[2];
                eprintln!("switch-on: tower {} reads {share:.4} of the whole in the shot in flight", tower + 1);
                assert!(share.abs() > 1e-3 && (share - 1.0).abs() > 1e-3, "{share}");
            }
            Measured::Error(worst)
        },
    }

    cav_validate::case! {
        test: validation_flash_impulse_response,
        name: "scenes.flash",
        subsystem: "scenes",
        slice: "S1",
        reference: ClosedForm,
        against: "flash: a mass that exists for 1 ms reads, in the one shot in flight, the integrand at the middle of that millisecond times its length; largest difference over five towers as a fraction of that",
        unit: Relative,
        tolerance: 1e-5,
        measure: {
            let scene = dev::flash();
            let read = signal(&scene).unwrap();
            let instrument = scene.array.instrument.instrument();
            let [lower, upper] = instrument.arms();
            let (appears, vanishes) = scene.bodies[0].exists();
            let (appears, vanishes) = (appears.seconds(), vanishes.seconds());
            let middle = 0.5 * (appears + vanishes);
            let tau = middle - 4.0;
            let mut worst = 0.0f64;
            for tower in 0..read.towers {
                let ours = read.channel(tower, Channel::Lower);
                // Only the shot launched at 4 s sees it.
                assert!(ours.iter().enumerate().all(|(k, v)| (k == 2) == (*v != 0.0)), "{ours:?}");
                let mut always = mass(&scene, 0);
                always.exists = (Time::MIN, Time::MAX);
                let integrand = always.difference(
                    base(scene.array.towers[tower].position),
                    [0.0, instrument.ifo_separation],
                    lower.rise(tau),
                    upper.rise(tau),
                    Time::from_seconds(middle),
                )[0];
                let expected = instrument.phase_scale() * integrand * (vanishes - appears);
                worst = worst.max((ours[2] / expected - 1.0).abs());
            }
            // Control: twice as long a flash is twice the reading, not the same one.
            let mut longer = scene.clone();
            longer.bodies[0].vanishes = Some(4.502);
            let ratio = signal(&longer).unwrap().channel(0, Channel::Lower)[2] / read.channel(0, Channel::Lower)[2];
            // (Not exactly twice: the integrand changes by 0.7% over the extra millisecond.)
            assert!((ratio - 2.0).abs() < 0.02, "{ratio}");
            Measured::Error(worst)
        },
    }

    cav_validate::case! {
        test: validation_precision_far_scene,
        name: "scenes.precision_far",
        subsystem: "scenes",
        slice: "S1",
        reference: Exact,
        against: "precision-far: the scene 10 km from the origin against the same scene at the origin, all five towers; largest difference as a fraction of each tower's peak",
        unit: Relative,
        tolerance: 1e-11,
        measure: {
            let (far, near) = (signal(&dev::precision_far()).unwrap(), signal(&dev::precision_far_at([0.0; 3])).unwrap());
            let worst = (0..5).fold(0.0f64, |worst, tower| {
                worst.max(worst_of_peak(far.channel(tower, Channel::Gradiometer), near.channel(tower, Channel::Gradiometer)))
            });
            // Control: a millimetre's shift of the towers alone is seen.
            let mut nudged = dev::precision_far();
            nudged.array.towers.iter_mut().for_each(|t| t.position[0] += 1e-3);
            let moved = signal(&nudged).unwrap();
            assert!(worst_of_peak(moved.channel(1, Channel::Gradiometer), near.channel(1, Channel::Gradiometer)) > 1e-5);
            Measured::Error(worst)
        },
    }

    cav_validate::case! {
        test: validation_precision_far_planet,
        name: "scenes.precision_far_planet",
        subsystem: "scenes",
        slice: "S25",
        reference: Exact,
        against: "precision-far at the planet's scale (TASK-S24-03): the scene 10^7 m from the origin against the same scene at the origin, all five towers; largest difference as a fraction of each tower's peak",
        unit: Relative,
        // Criterion, written before the first run: the inputs themselves round at 2^-29 m (1.9 nm)
        // at 10^7 m, 5e-10 of the 4 m between towers, so the gradiometer moves by at most about
        // 3 times that over a few such roundings: 1e-8. The control (a millimetre of the towers
        // alone, 1e-3 / 4 m) must be seen above 1e-5.
        tolerance: 1e-8,
        measure: {
            let (far, near) = (signal(&dev::precision_far_planet()).unwrap(), signal(&dev::precision_far_at([0.0; 3])).unwrap());
            let worst = (0..5).fold(0.0f64, |worst, tower| {
                worst.max(worst_of_peak(far.channel(tower, Channel::Gradiometer), near.channel(tower, Channel::Gradiometer)))
            });
            eprintln!("precision-far at 1e7 m: worst gradiometer difference {worst:e} of the peak");
            let mut nudged = dev::precision_far_planet();
            nudged.array.towers.iter_mut().for_each(|t| t.position[0] += 1e-3);
            let moved = signal(&nudged).unwrap();
            assert!(worst_of_peak(moved.channel(1, Channel::Gradiometer), near.channel(1, Channel::Gradiometer)) > 1e-5);
            Measured::Error(worst)
        },
    }

    #[test]
    fn a_sphere_through_the_tower_is_finite_and_warned() {
        let scene = dev::through_the_tower();
        let read = signal(&scene).unwrap();
        assert!(read.lower.iter().chain(&read.upper).all(|v| v.is_finite()), "every reading is finite");
        // The warning names the body and each tower whose atoms it crosses: 3, 1 and 2.
        for tower in ["tower 1", "tower 2", "tower 3"] {
            let named =
                read.warnings.iter().any(|w| w.contains("`ball` passes through") && w.contains(tower));
            assert!(named, "no warning for {tower}: {:?}", read.warnings);
        }
        assert!(!read.warnings.iter().any(|w| w.contains("tower 4") || w.contains("tower 5")));
        // Control: a point mass on the atoms' own path is not hidden behind a finite number. It is
        // warned as unsettled, and the signal's estimate is far above the tolerance.
        let mut point = dev::point();
        point.bodies[0].motion = crate::Motion::Static { position: [0.0, 0.0, 1.0] };
        let singular = signal(&point).unwrap();
        let unsettled =
            singular.warnings.iter().any(|w| w.contains("did not settle") && w.contains("tower 1"));
        assert!(unsettled, "{:?}", singular.warnings);
        assert!(singular.estimate > 1e3 * PHASE_TOLERANCE);
        // And a ball that keeps clear is read without a word.
        let mut clear = scene;
        if let crate::Motion::Pass { from, to, .. } = &mut clear.bodies[0].motion {
            (from[1], to[1]) = (2.0, 2.0);
        }
        let quiet = signal(&clear).unwrap();
        assert!(quiet.warnings.is_empty(), "{:?}", quiet.warnings);
        assert!(quiet.estimate <= PHASE_TOLERANCE);
    }

    /// The comb's signal against the tag's printout (`tower time phase` lines): every readout time
    /// to the bit, or the line where one differs; then the worst phase difference, the printout's
    /// peak and how many lines were compared.
    fn against_the_tag(frozen: &str, ours: &Signal) -> Result<(f64, f64, usize), String> {
        let mut compared = 0;
        let (mut worst_phase, mut peak) = (0.0f64, 0.0f64);
        for line in frozen.lines().filter(|line| !line.starts_with('#')) {
            let mut words = line.split_whitespace();
            let tower: usize = words.next().unwrap().parse().unwrap();
            let (time, phase): (f64, f64) =
                (words.next().unwrap().parse().unwrap(), words.next().unwrap().parse().unwrap());
            let k = compared % ours.times(0).len();
            let here = ours.channel(tower - 1, Channel::Gradiometer)[k];
            if ours.times(0)[k].seconds().to_bits() != time.to_bits() {
                return Err(format!("line {compared}: the schedule is not the tag's"));
            }
            worst_phase = worst_phase.max((here - phase).abs());
            peak = peak.max(phase.abs());
            compared += 1;
        }
        Ok((worst_phase, peak, compared))
    }

    /// How many values of two series differ in any bit.
    fn bits_differing(a: &[f64], b: &[f64]) -> usize {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
    }

    cav_validate::case! {
        test: validation_zero_offsets_are_the_old_schedule,
        name: "timing.zero_offsets",
        subsystem: "timing",
        slice: "S2",
        reference: Exact,
        against: "the comb's signal against what the engine at the tag s1-point-mass printed (a fixture: 5000 readout times and phases); and the comb and the pass with every tower's offset zero, against each shot read as S1 read it (the audited read at k·cycle + 2T, sources summed in the scene's order); values of any channel that differ in any bit",
        unit: Relative,
        tolerance: 1e-12,
        measure: {
            // Restated in TASK-S6-12 (`docs/slices/S29.md` §7). Criteria, written before measuring:
            // (1) the schedule is the old one *exactly*: every readout time against the tag's, and
            // with every offset zero each channel against S1's own arithmetic by today's reader, to the
            // bit (the same code on both sides, so no maths library in the difference); (2) the comb's
            // phases against the tag's: within 1e-12 of the signal's peak. The comb is a `Linear`
            // oscillator, whose phase is now reduced in turns and placed by the portable cosine
            // (`cav_core::trig`, 1 ulp) where the tag called the platform's `cos`: its position moves
            // by a few ulps, not bits-for-bits, on any platform. The bound is the oscillator's own
            // rounding: 2 ulp of a position of 1 m through the read's sensitivity, 1e-12 of peak is
            // three orders above it. (3) Controls: one bit of a time still fails; a phase moved by
            // 1e-9 of the peak leaves the bound.
            let mut differing = 0;
            for scene in [dev::comb(), dev::pass(), dev::superposition()] {
                let ours = signal(&scene).unwrap();
                let instrument = scene.array.instrument.instrument();
                let reader = Reader::new(instrument);
                let (cycle, flight) = (scene.array.instrument.cycle, instrument.flight_time());
                let shots = ours.times(0).len();
                assert!(ours.offsets.iter().all(|offset| *offset == 0.0) && ours.valid.iter().all(|taken| *taken));
                for (tower, placed) in scene.array.towers.iter().enumerate() {
                    let (mut lower, mut upper, mut gradiometer) = (vec![0.0; shots], vec![0.0; shots], vec![0.0; shots]);
                    for n in 0..scene.bodies.len() {
                        let body = mass(&scene, n);
                        for k in 0..shots {
                            // S1's own arithmetic for the readout: no offset in it at all.
                            let readout = k as f64 * cycle + flight;
                            let read = reader.read_to(base(placed.position), &body, readout, PHASE_TOLERANCE).reading;
                            lower[k] += read.lower;
                            upper[k] += read.upper;
                            gradiometer[k] += read.lower - read.upper;
                        }
                    }
                    differing += bits_differing(ours.channel(tower, Channel::Lower), &lower);
                    differing += bits_differing(ours.channel(tower, Channel::Upper), &upper);
                    differing += bits_differing(ours.channel(tower, Channel::Gradiometer), &gradiometer);
                    assert_eq!(ours.readouts(tower), ours.times(0), "with no offset a tower's times are the array's");
                }
            }
            // And against what S1 itself computed, not S1's arithmetic done by today's reader
            // (S2's review, finding 23): the comb's signal as the engine at the tag
            // `s1-point-mass` printed it, every readout time and every phase, to the bit.
            let frozen = include_str!("../tests/fixtures/s1-comb-signal.txt");
            let ours = signal(&dev::comb()).unwrap();
            let (worst_phase, peak, compared) = against_the_tag(frozen, &ours).unwrap();
            assert_eq!(differing, 0, "the engine's own arithmetic is the schedule's, to the bit");
            eprintln!("timing.zero_offsets: worst phase difference to the tag {worst_phase:e} rad = {:e} of the peak {peak:e} rad", worst_phase / peak);
            assert_eq!(compared, 5 * ours.times(0).len(), "the fixture has every shot of every tower");
            // Controls, through the same comparison: the printout with one phase moved by 1e-9 of
            // the peak is outside the bound; with one readout time's last bit flipped, refused.
            let edit = |f: &dyn Fn(f64, f64) -> (f64, f64)| -> String {
                let mut lines: Vec<String> = frozen.lines().map(str::to_owned).collect();
                let i = lines.iter().position(|line| !line.starts_with('#')).unwrap() + 7;
                let w: Vec<&str> = lines[i].split_whitespace().collect();
                let (time, phase) = f(w[1].parse().unwrap(), w[2].parse().unwrap());
                lines[i] = format!("{} {time:?} {phase:?}", w[0]);
                lines.join("\n")
            };
            let moved = against_the_tag(&edit(&|t, p| (t, p + 1e-9 * peak)), &ours).unwrap();
            assert!(moved.0 / moved.1 > 1e-12, "a phase moved by 1e-9 of the peak is found");
            let unmoved = against_the_tag(&edit(&|t, p| (t, p)), &ours).unwrap();
            assert_eq!(unmoved.0.to_bits(), worst_phase.to_bits(), "the edit alone moves nothing");
            assert!(against_the_tag(&edit(&|t, p| (f64::from_bits(t.to_bits() ^ 1), p)), &ours).is_err());
            // Control: an offset of a millisecond on one tower changes that tower's bits.
            let mut nudged = dev::comb();
            nudged.array.towers[2].timing.offset = 1e-3;
            let (moved, still) = (signal(&nudged).unwrap(), signal(&dev::comb()).unwrap());
            assert!(bits_differing(moved.channel(2, Channel::Gradiometer), still.channel(2, Channel::Gradiometer)) > 100);
            Measured::Error(worst_phase / peak)
        },
    }

    cav_validate::case! {
        test: validation_offset_shifts_one_tower_only,
        name: "timing.offset_shifts_one_tower",
        subsystem: "timing",
        slice: "S2",
        reference: Exact,
        against: "the comb with tower 3 fired 0.292 s late: that tower reads what the synchronous scene reads at t + 0.292 s; largest difference as a fraction of the peak (the other towers must be unchanged to the bit)",
        unit: Relative,
        tolerance: 1e-12,
        measure: {
            let delta = 0.292;
            let sync = dev::comb();
            let mut late = sync.clone();
            late.array.towers[2].timing.offset = delta;
            let (ours, together) = (signal(&late).unwrap(), signal(&sync).unwrap());
            // The synchronous scene read at the shifted times.
            let shifted = signal_at(&sync, together.times(0).iter().map(|t| *t + delta).collect()).unwrap();
            for tower in [0, 1, 3, 4] {
                for channel in CHANNELS {
                    assert_eq!(bits_differing(ours.channel(tower, channel), together.channel(tower, channel)), 0, "tower {}", tower + 1);
                }
            }
            assert_eq!(ours.readout(2, 7), together.times(0)[7] + delta);
            assert_eq!(ours.readout(1, 7), together.times(0)[7]);
            // Control: the offset matters. Read at the unshifted times the tower is far from it.
            let unshifted = worst_of_peak(ours.channel(2, Channel::Gradiometer), together.channel(2, Channel::Gradiometer));
            assert!(unshifted > 1e-3, "{unshifted:e}");
            Measured::Error(worst_of_peak(ours.channel(2, Channel::Gradiometer), shifted.channel(2, Channel::Gradiometer)))
        },
    }

    #[test]
    fn staggered_array_end_to_end() {
        let scene = dev::staggered();
        let read = signal(&scene).unwrap();
        // Five towers, each a fifth of a flight after the one before, on their own times.
        let step = 2.0 * 0.73 / 5.0;
        for tower in 0..5 {
            assert_eq!(read.offsets[tower], tower as f64 * step);
            assert_eq!(read.readouts(tower)[3], read.times(0)[3] + tower as f64 * step);
        }
        assert!(read.settled && read.warnings.is_empty());
        // The sum over sources is still exact, tower by tower.
        let alone = signal(&only(&scene, &[0])).unwrap();
        assert_eq!(bits_differing(&alone.gradiometer, &read.gradiometer), 0);
        // Each tower's periodogram, on its own (evenly spaced) times, has the oscillator's line
        // on the same bin: an offset moves a tower's phase, not its frequencies.
        let frequency = scene.bodies[0].motion.frequency(scene.array.instrument.gravity).unwrap();
        for tower in 0..5 {
            let spectrum = cav_core::spectrum::periodogram(
                read.channel(tower, Channel::Gradiometer),
                scene.array.instrument.cycle,
                cav_core::spectrum::Classical::SCRIPTS,
            );
            let (bin, _, _) = spectrum.peak().unwrap();
            assert_eq!(Some(bin), spectrum.bin_of(frequency), "tower {}", tower + 1);
        }
        // Control: the towers do not read the same thing at the same shot: they are at different
        // places and fire at different times.
        assert!(
            bits_differing(read.channel(3, Channel::Gradiometer), read.channel(4, Channel::Gradiometer))
                > 100
        );
        // A shot that is not taken reads exactly nothing and says so.
        let mut shots = shots(&scene).unwrap();
        let count = shots.times(0).len();
        shots.valid[2 * count + 5] = false;
        let gapped = signal_of(&scene, &shots).unwrap();
        assert_eq!(gapped.channel(2, Channel::Gradiometer)[5].to_bits(), 0);
        assert!(!gapped.taken(2)[5] && gapped.taken(2)[4] && gapped.taken(1)[5]);
        assert_eq!(gapped.channel(2, Channel::Gradiometer)[4], read.channel(2, Channel::Gradiometer)[4]);
    }

    /// The comb with a schedule, short enough to look at shot by shot.
    fn scheduled(edit: impl FnOnce(&mut crate::ScheduleSpec)) -> SceneSpec {
        let mut scene = dev::comb();
        scene.duration = 400.0;
        edit(&mut scene.array.schedule);
        assert_eq!(scene.validate(), Ok(()));
        scene
    }

    #[test]
    fn schedules_draw_what_they_say() {
        use crate::{GapSpec, JitterKind, JitterModel, JitterSpec, WindowSpec};
        use cav_core::cadence;
        let jitter = |model, kind, delta| Some(JitterSpec { model, kind, delta });
        // The plain schedule: k·cycle, to the bit, all taken.
        let plain = launches(&scheduled(|_| {})).unwrap();
        assert_eq!(plain.iter().map(|t| t.seconds()).collect::<Vec<_>>(), cadence::uniform_times(200, 2.0));
        // Cycle jitter is the reference scripts' random walk, and is the generator the closed
        // forms were checked against, shot for shot.
        for (kind, symmetric) in [(JitterKind::Positive, false), (JitterKind::Symmetric, true)] {
            let scene = scheduled(|s| (s.jitter, s.seed) = (jitter(JitterModel::Walk, kind, 0.3), 9));
            let walk = launches(&scene).unwrap();
            // TASK-S29-03 restates this oracle. It pinned the walk to the generator's `f64`
            // running sum, which rounds at every addition; the clock's launch is the exact sum
            // of the same increments rounded once (S29 §2). Criterion, written first: shot k's
            // launch is the exact sum, formed here in `i128` ticks of 2⁻⁶⁴ s and rounded once,
            // bit for bit; and it is within the running sum's own rounding bound, (k + 1) · 2⁻⁵²
            // of the larger of its value and 1, of the generator's. Control: the generator's
            // sum is not the exact one's bits for some shot, so the old assertion was pinning
            // the double rounding.
            let reference = cadence::walk_times(walk.len(), 2.0, 0.3, symmetric, 9);
            let (mut ticks, mut moved) = (0i128, 0usize);
            for (k, (ours, old)) in walk.iter().zip(&reference).enumerate() {
                let exact = ticks as f64 * 2f64.powi(-64);
                assert_eq!(ours.seconds().to_bits(), exact.to_bits(), "shot {k}");
                assert!(
                    (ours.seconds() - old).abs() <= (k + 1) as f64 * f64::EPSILON * old.max(1.0),
                    "shot {k}"
                );
                moved += usize::from(old.to_bits() != exact.to_bits());
                let draw = cadence::unit(9, cadence::STREAM_JITTER, 0, k as u64);
                let draw = if symmetric { 2.0 * draw - 1.0 } else { draw };
                ticks += ((2.0 + 0.3 * draw) * 2f64.powi(64)) as i128;
            }
            assert!(moved > 0, "control: the running sum is not the exact one");
            assert!(
                walk.windows(2)
                    .all(|w| w[1] - w[0] >= if symmetric { 1.7 } else { 2.0 } && w[1] - w[0] <= 2.3)
            );
            assert!(*walk.last().unwrap() < 400.0, "every launch is before the end");
            let grid =
                launches(&scheduled(|s| (s.jitter, s.seed) = (jitter(JitterModel::Grid, kind, 0.2), 9)))
                    .unwrap();
            // The generator's times; the symmetric grid stands δ after zero (finding 22 of S2's
            // review: no shot is launched before the clock starts), to the bit.
            let shift = if symmetric { 0.2 } else { 0.0 };
            // Restated by TASK-S29-03 as the walk's is: the launch is `k·2 + ε` (and `+ δ`) summed
            // exactly and rounded once, where the generator rounds each of the two sums; so it
            // is the exact value's bits, and within one ulp of the generator's.
            let expected: Vec<f64> = cadence::grid_times(200, 2.0, 0.2, symmetric, 9)
                .into_iter()
                .map(|time| if symmetric { time + shift } else { time })
                .collect();
            let mut moved = 0;
            for (k, (ours, old)) in grid.iter().zip(&expected).enumerate() {
                let draw = cadence::unit(9, cadence::STREAM_JITTER, 0, k as u64);
                let late = 0.2 * if symmetric { 2.0 * draw - 1.0 } else { draw };
                let exact = ((2.0 * k as f64 * 2f64.powi(64)).round() as i128
                    + (late * 2f64.powi(64)).round() as i128
                    + (shift * 2f64.powi(64)).round() as i128) as f64
                    * 2f64.powi(-64);
                assert_eq!(ours.seconds().to_bits(), exact.to_bits(), "shot {k}");
                assert!((ours.seconds() - old).abs() <= 2.0 * f64::EPSILON * old.abs().max(1.0), "shot {k}");
                moved += usize::from(old.to_bits() != exact.to_bits());
            }
            let _ = moved; // some seeds agree to the bit with the double rounding, some do not
        }
        // Alternation: the two cycle times in turn.
        let alternating = launches(&scheduled(|s| s.alternate = Some(2.5))).unwrap();
        let alternating: Vec<f64> = alternating.iter().map(|t| t.seconds()).collect();
        assert_eq!(alternating[..5], [0.0, 2.0, 4.5, 6.5, 9.0]);
        assert_eq!(alternating, cadence::alternating_times(alternating.len(), 2.0, 2.5));
        // Planned gaps and the window say which shots are fired; the times are still all there.
        let gapped = shots(&scheduled(|s| s.gaps = Some(GapSpec { on: 3, period: 5 }))).unwrap();
        assert_eq!(gapped.times(0).len(), 200);
        for tower in 0..5 {
            assert!((0..200).all(|k| gapped.taken(tower, k) == (k % 5 < 3)));
        }
        let windowed =
            shots(&scheduled(|s| s.window = Some(WindowSpec { start: 30.0, length: 20.0, period: 100.0 })))
                .unwrap();
        for k in 0..200 {
            let launch = k as f64 * 2.0;
            assert_eq!(
                windowed.taken(0, k),
                (30.0..50.0).contains(&(launch % 100.0)),
                "shot {k} at {launch} s"
            );
        }
        // A window that runs past the end of its period wraps into the next.
        let late =
            shots(&scheduled(|s| s.window = Some(WindowSpec { start: 90.0, length: 20.0, period: 100.0 })))
                .unwrap();
        assert!(
            late.taken(0, 2) && late.taken(0, 47) && !late.taken(0, 20),
            "4 s and 94 s are in, 40 s is out"
        );
        // Loss: about the stated fraction, each tower its own shots.
        let lossy = shots(&scheduled(|s| (s.loss, s.seed) = (0.2, 3))).unwrap();
        let lost: Vec<usize> =
            (0..5).map(|tower| (0..200).filter(|&k| !lossy.taken(tower, k)).count()).collect();
        assert!(lost.iter().all(|n| (20..=60).contains(n)), "{lost:?} of 200 at p = 0.2");
        assert!((0..200).any(|k| lossy.taken(0, k) != lossy.taken(1, k)), "towers lose their own shots");
        // Control: no loss, nothing lost; and the schedule that is plain says so.
        assert!(shots(&scheduled(|_| {})).unwrap().valid.iter().all(|taken| *taken));
        assert!(scheduled(|s| s.seed = 5).array.schedule.is_uniform());
        assert!(!scheduled(|s| s.loss = 0.1).array.schedule.is_uniform());
    }

    #[test]
    fn jitter_is_keyed_not_ordered() {
        use crate::{JitterKind, JitterModel, JitterSpec};
        let scene = scheduled(|s| {
            s.jitter =
                Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta: 0.25 });
            (s.loss, s.seed) = (0.1, 42);
        });
        let whole = shots(&scene).unwrap();
        // The same shots, asked for again, on four threads at once, and as part of a timeline
        // twice as long: each shot's time and fate depend on the seed, the tower and the shot's
        // own number, and on nothing that was drawn before it.
        assert_eq!(shots(&scene).unwrap(), whole);
        let threads: Vec<Shots> = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..4).map(|_| scope.spawn(|| shots(&scene).unwrap())).collect();
            jobs.into_iter().map(|job| job.join().unwrap()).collect()
        });
        assert!(threads.iter().all(|other| *other == whole));
        let mut longer = scene.clone();
        longer.duration = 800.0;
        let more = shots(&longer).unwrap();
        assert_eq!(more.times(0)[..200], whole.times(0)[..]);
        for tower in 0..5 {
            assert_eq!(more.taken_all(tower)[..200], whole.taken_all(tower)[..]);
        }
        // Fewer towers: the towers that remain keep their shots.
        let mut fewer = scene.clone();
        fewer.array.towers.truncate(2);
        assert_eq!(shots(&fewer).unwrap().taken_all(1), whole.taken_all(1));
        // Control: another seed is another schedule.
        let mut other = scene.clone();
        other.array.schedule.seed = 43;
        let reseeded = shots(&other).unwrap();
        assert_ne!(reseeded.times(0), whole.times(0));
        assert_ne!(reseeded.valid, whole.valid);
    }

    #[test]
    fn a_schedule_that_cannot_fly_is_refused() {
        use crate::{GapSpec, JitterKind, JitterModel, JitterSpec, WindowSpec};
        type Break = fn(&mut crate::ScheduleSpec);
        let walk = |kind, delta| Some(JitterSpec { model: JitterModel::Walk, kind, delta });
        let cases: [(&str, Break); 10] = [
            // The comb's cycle is 2 s and a shot 1.46 s: a cycle may not be drawn shorter.
            ("array.schedule.jitter.delta", |s| {
                s.jitter =
                    Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Symmetric, delta: 0.6 })
            }),
            ("array.schedule.jitter.delta", |s| {
                s.jitter =
                    Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta: 0.3 })
            }),
            ("array.schedule.jitter.delta", |s| {
                s.jitter =
                    Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Positive, delta: f64::NAN })
            }),
            ("array.schedule.alternate", |s| s.alternate = Some(1.4)),
            ("array.schedule.alternate", |s| s.alternate = Some(-2.0)),
            ("array.schedule.gaps", |s| s.gaps = Some(GapSpec { on: 0, period: 5 })),
            ("array.schedule.gaps", |s| s.gaps = Some(GapSpec { on: 6, period: 5 })),
            ("array.schedule.window.length", |s| {
                s.window = Some(WindowSpec { start: 0.0, length: 200.0, period: 100.0 })
            }),
            ("array.schedule.loss", |s| s.loss = 1.0),
            ("array.schedule.seed", |s| s.seed = (1 << 53) + 2),
        ];
        for (field, break_it) in cases {
            let mut scene = dev::comb();
            break_it(&mut scene.array.schedule);
            let why = scene.validate().expect_err(field).0;
            assert!(why.starts_with(field), "`{why}` should name `{field}`");
        }
        // At the edge each is accepted: a cycle drawn down to exactly a shot, late-only jitter of
        // any size the cycle allows, the largest seed.
        let edge = scheduled(|s| {
            s.jitter = walk(JitterKind::Symmetric, 2.0 - 1.46);
            s.seed = 1 << 53;
            s.loss = 0.99;
        });
        assert!(shots(&edge).is_ok());
        assert!(shots(&scheduled(|s| s.jitter = walk(JitterKind::Positive, 500.0))).is_ok());
        // Too many shots are refused by count before anything is made, jitter or not: the count
        // is taken at the shortest cycle the schedule allows.
        let mut long = scheduled(|s| s.jitter = walk(JitterKind::Positive, 1.0));
        long.array.instrument.half_sequence = 0.001;
        long.array.instrument.cycle = 0.0021;
        long.duration = 1.0e6;
        assert_eq!(long.validate(), Ok(()));
        assert!(launches(&long).unwrap_err().contains("at most 2000000"));
        // Control: the schema describes the schedule, with units.
        assert_eq!(crate::paths::schema_at("array.schedule.jitter.delta").unwrap()["x-unit"], "s");
        assert_eq!(crate::paths::entry(&dev::cadence_lab(), "array.schedule.loss").unwrap().value, 0.02);
    }

    cav_validate::case! {
        test: validation_threads_do_not_change_a_bit,
        name: "engine.thread_count",
        subsystem: "engine",
        slice: "S2",
        reference: Exact,
        against: "the signals of three scenes (staggered towers on a jittered, thinned cadence; a sphere through the towers, with its warnings; two bodies) read on 1, 2, 3 and 6 threads; values, estimates, warnings and flags that differ in any way from the one-thread read",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let mut uneven = dev::staggered();
            uneven.duration = 700.0;
            uneven.array.schedule.loss = 0.1;
            uneven.array.schedule.jitter = Some(crate::JitterSpec {
                model: crate::JitterModel::Walk,
                kind: crate::JitterKind::Positive,
                delta: 0.3,
            });
            let scenes = [uneven, dev::through_the_tower(), dev::superposition()];
            let on = |threads: usize, scene: &SceneSpec| {
                let shots = shots(scene).unwrap();
                let mut total = Signal::silent(&shots);
                for source in sources(scene) {
                    total.add_for(scene, source, &contribution_on(threads, scene, source, &shots, &|| false).unwrap());
                }
                total
            };
            let mut differing = 0;
            for scene in &scenes {
                let one = on(1, scene);
                // More pieces than threads, and more threads than towers: the queue is shared.
                assert!(one.times(0).len() > 2 * PIECE || scene.name != "staggered", "{} shots", one.times(0).len());
                for threads in [2, 3, 6] {
                    let many = on(threads, scene);
                    differing += bits_differing(&one.lower, &many.lower)
                        + bits_differing(&one.upper, &many.upper)
                        + bits_differing(&one.gradiometer, &many.gradiometer)
                        + bits_differing(&one.estimates, &many.estimates)
                        + usize::from(one.warnings != many.warnings)
                        + usize::from(one.settled != many.settled || one.valid != many.valid);
                }
                // The read that the engine makes (however many threads this machine gives it) is
                // the same again.
                assert_eq!(signal(scene).unwrap(), one, "{}", scene.name);
            }
            // The warnings are there to be compared, in tower order.
            let warned = on(6, &scenes[1]);
            assert!(warned.warnings.len() >= 3 && warned.warnings.windows(2).all(|w| w[0].tower <= w[1].tower));
            // Control: one bit of one value is one difference, so the count can fail.
            let mut nudged = on(1, &scenes[2]);
            nudged.upper[7] = f64::from_bits(nudged.upper[7].to_bits() ^ 1);
            assert_eq!(bits_differing(&nudged.upper, &on(2, &scenes[2]).upper), 1);
            // And a read that is cancelled part-way gives nothing, on any number of threads.
            let shots = shots(&scenes[0]).unwrap();
            let asked = std::sync::atomic::AtomicUsize::new(0);
            let cancel = || asked.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 200;
            assert_eq!(contribution_on(6, &scenes[0], SourceId::Body(0), &shots, &cancel), None);
            Measured::Error(differing as f64)
        },
    }

    #[test]
    fn the_thread_count_is_stated_and_bounded() {
        // What the environment asks for is taken when it is a count; anything else is the default.
        let default = threads();
        assert!((1..=64).contains(&default));
        let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        if std::env::var_os("CAV_THREADS").is_none() {
            assert_eq!(default, cores.saturating_sub(1).clamp(1, 8));
        }
        // More threads than pieces is as many as there are pieces: nothing is spawned for nothing.
        let scene = dev::point();
        let shots = shots(&scene).unwrap();
        let few = contribution_on(64, &scene, SourceId::Body(0), &shots, &|| false).unwrap();
        assert_eq!(Some(few), contribution_on(1, &scene, SourceId::Body(0), &shots, &|| false));
    }

    #[test]
    fn error_estimates_are_per_tower() {
        // A sphere that passes through tower 1's atoms and well clear of tower 5: the read at
        // tower 1 does not settle and says how far it was off; tower 5's is good to the tolerance.
        let scene = dev::through_the_tower();
        let read = signal(&scene).unwrap();
        assert_eq!(read.estimates.len(), 5);
        assert!(read.estimates[0] > PHASE_TOLERANCE && !read.settled, "{:e}", read.estimates[0]);
        assert!(read.estimates[4] <= PHASE_TOLERANCE, "{:e}", read.estimates[4]);
        // The signal's one number is the largest of them.
        let largest = read.estimates.iter().fold(0.0f64, |m, e| m.max(*e));
        assert_eq!(read.estimate, largest);
        // With two sources a tower's estimate is the larger of the two, not their sum.
        let both = signal(&dev::superposition()).unwrap();
        let (a, b) = (
            signal(&only(&dev::superposition(), &[0])).unwrap(),
            signal(&only(&dev::superposition(), &[1])).unwrap(),
        );
        for tower in 0..5 {
            assert_eq!(both.estimates[tower], a.estimates[tower].max(b.estimates[tower]));
        }
        // Control: a scene with nothing in it has nothing to estimate.
        assert_eq!(signal(&dev::void()).unwrap().estimates, [0.0; 5]);
    }

    #[test]
    fn a_warning_marks_its_own_tower_only() {
        // Twelve towers in a row, and a point mass on the axis of the twelfth. Its label, "tower
        // 12", begins with the first tower's: a mark found by looking for the label in the words
        // of the warning (as the outliner once did) lights tower 1 as well.
        let mut scene = dev::point();
        scene.array.towers = (0..12)
            .map(|n| crate::TowerSpec::at(&format!("tower {}", n + 1), [f64::from(n) * 3.0, 0.0, 0.0]))
            .collect();
        scene.bodies[0].motion = crate::Motion::Static { position: [33.0, 0.0, 1.0] };
        let read = reading(&scene, 3.0, &|| false).unwrap();
        assert!(!read.warnings.is_empty());
        assert!(read.warnings.iter().all(|w| w.tower == Some(11)), "{:?}", read.warnings);
        let marked: Vec<usize> =
            (0..12).filter(|&n| read.warnings.iter().any(|w| w.tower == Some(n))).collect();
        assert_eq!(marked, [11]);
        // Control: the words alone cannot tell the two apart.
        let by_words: Vec<usize> = (0..12)
            .filter(|&n| read.warnings.iter().any(|w| w.contains(&scene.array.towers[n].label)))
            .collect();
        assert_eq!(by_words, [0, 11], "matching by substring marks tower 1 too");
    }

    #[test]
    fn the_crossing_check_is_inside_the_reads_budget() {
        use std::sync::atomic::{AtomicU64, Ordering};
        // A long flight with the floor off and a ball on the atoms' own path: the most work a
        // read is asked for, and a crossing to find.
        let instrument = cav_core::forward::Instrument {
            half_sequence: 30.0,
            floor: false,
            ..cav_core::forward::Instrument::aion10()
        };
        let reader = Reader::new(instrument);
        let asked = AtomicU64::new(0);
        let ball = Mass {
            mass: 1.0,
            radius: 0.2,
            position: |_| {
                asked.fetch_add(1, Ordering::Relaxed);
                Vec3::new(0.0, 0.0, 1.0)
            },
            exists: (Time::MIN, Time::MAX),
            breaks: Vec::new(),
        };
        let watched = Watched::new(&ball);
        let audited = reader.read_to(Vec3::ZERO, &watched, 90.0, PHASE_TOLERANCE);
        assert!(watched.crossed(), "a ball on the path is seen");
        // The body was asked where it is at the read's own nodes and nowhere else: once by the
        // watch until it has seen a crossing, once by the kernel. No second pass over the flight.
        let asked = asked.load(Ordering::Relaxed);
        assert!(audited.nodes <= cav_core::forward::MAX_NODES);
        assert!(
            asked <= 2 * audited.nodes && asked >= audited.nodes / 2,
            "{asked} for {} nodes",
            audited.nodes
        );
        // Control: a ball that keeps clear is not seen, and the watch changes no reading.
        let clear = Mass { mass: 1.0, radius: 0.2, ..Mass::point(1.0, |_| Vec3::new(3.0, 0.0, 1.0)) };
        let watched = Watched::new(&clear);
        let audited = reader.read_to(Vec3::ZERO, &watched, 90.0, PHASE_TOLERANCE);
        assert!(!watched.crossed());
        assert_eq!(audited, reader.read_to(Vec3::ZERO, &clear, 90.0, PHASE_TOLERANCE));
    }

    #[test]
    fn the_reading_is_the_series_at_a_readout_and_contributions_can_be_cancelled() {
        let scene = dev::pass();
        let read = signal(&scene).unwrap();
        // The live reading at a shot's readout is that shot's value, to the bit.
        let live = reading(&scene, read.times(0)[3], &|| false).unwrap().towers;
        for (tower, values) in live.iter().enumerate() {
            assert_eq!(values.gradiometer.to_bits(), read.channel(tower, Channel::Gradiometer)[3].to_bits());
            assert_eq!(values.lower.to_bits(), read.channel(tower, Channel::Lower)[3].to_bits());
        }
        // Control: at another time it is another value.
        assert_ne!(
            reading(&scene, read.times(0)[3] + 0.3, &|| false).unwrap().towers[0].gradiometer,
            live[0].gradiometer
        );
        // The reading carries what the audit found. A point mass on a tower's axis does not
        // settle, and the number beside that tower says so.
        let mut point = dev::point();
        point.bodies[0].motion = crate::Motion::Static { position: [0.0, 0.0, 1.0] };
        let unsettled = reading(&point, 3.0, &|| false).unwrap();
        assert!(unsettled.estimate > 1e3 * PHASE_TOLERANCE, "{:e}", unsettled.estimate);
        assert!(unsettled.warnings.iter().any(|w| w.contains("did not settle") && w.contains("tower 1")));
        assert!(!unsettled.settled, "and it says so as a fact, not only in words");
        // A warning names its tower by number: tower 1 is the one on whose axis the mass sits,
        // and a tower whose label merely starts the same way is not it.
        assert!(unsettled.warnings.iter().all(|w| w.tower == Some(0)), "{:?}", unsettled.warnings);
        assert!(unsettled.warnings[0].concerns(0) && !unsettled.warnings[0].concerns(1));
        assert!(Warning::general("the floor").concerns(3));
        let settled = reading(&dev::point(), 3.0, &|| false).unwrap();
        assert!(settled.warnings.is_empty() && settled.settled && settled.estimate <= PHASE_TOLERANCE);
        // And it can be cancelled like any other read.
        assert_eq!(reading(&scene, 3.0, &|| true), None);
        // Cancelled work returns nothing at all: no half-filled contribution.
        let asked = std::sync::atomic::AtomicUsize::new(0);
        let cancel_after_ten = || asked.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 10;
        assert_eq!(contribution(&scene, SourceId::Body(0), &shots(&scene).unwrap(), &cancel_after_ten), None);
        assert!(contribution(&scene, SourceId::Body(0), &shots(&scene).unwrap(), &|| false).is_some());
        assert_eq!(sources(&dev::infinite_floor()), [SourceId::Floor]);
        assert_eq!(sources(&dev::superposition()), [SourceId::Body(0), SourceId::Body(1)]);
    }

    #[test]
    fn no_shot_is_launched_before_the_clock_starts() {
        use crate::{JitterKind, JitterModel, JitterSpec};
        use cav_core::cadence;
        // Symmetric jitter about a grid, a quarter of a second either way, on 200 seeds: shot 0
        // would be drawn early for about half of them.
        let (mut early, delta) = (0, 0.25);
        for seed in 0..200 {
            let scene = scheduled(|s| {
                s.jitter = Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta });
                s.seed = seed;
            });
            let ours: Vec<f64> = launches(&scene).unwrap().iter().map(|t| t.seconds()).collect();
            let least = ours.iter().fold(f64::INFINITY, |m, t| m.min(*t));
            assert!(least >= 0.0, "seed {seed}: a shot is launched at {least} s");
            // The generator the closed forms were held to, and the grid standing δ late.
            let unshifted = cadence::grid_times(ours.len(), 2.0, delta, true, seed);
            // Restated by TASK-S29-03: one rounding of the exact sum where the generator rounds
            // twice, so each launch is within one ulp of the generator's `b + δ` (S29 §2).
            assert!(
                ours.iter()
                    .zip(&unshifted)
                    .all(|(a, b)| (a - (b + delta)).abs() <= 2.0 * f64::EPSILON * a.abs().max(1.0)),
                "seed {seed}"
            );
            // Control: without the shift the same schedule launches shot 0 before zero.
            early += usize::from(unshifted[0] < 0.0);
        }
        assert!((60..=140).contains(&early), "{early} of 200 seeds would launch shot 0 before zero");
        // Jitter that only delays, a walk and the plain schedule begin at zero or after as they did.
        for (model, kind) in [
            (JitterModel::Grid, JitterKind::Positive),
            (JitterModel::Walk, JitterKind::Positive),
            (JitterModel::Walk, JitterKind::Symmetric),
        ] {
            let scene = scheduled(|s| s.jitter = Some(JitterSpec { model, kind, delta }));
            assert!(launches(&scene).unwrap()[0] >= 0.0);
        }
    }

    /// The least time from one launch to the next, and the largest departure of a shot's length
    /// (readout less launch) from 2T, over the array's clock.
    fn spacing_and_length(scene: &SceneSpec) -> (f64, f64) {
        let launched: Vec<f64> = launches(scene).unwrap().iter().map(|t| t.seconds()).collect();
        let all = shots(scene).unwrap();
        let flight = 2.0 * scene.array.instrument.half_sequence;
        assert_eq!((all.flight(0), all.times(0).len()), (flight, launched.len()));
        let least = launched.windows(2).fold(f64::INFINITY, |m, w| m.min(w[1] - w[0]));
        let off = launched
            .iter()
            .zip(all.times(0))
            .fold(0.0f64, |m, (l, r)| m.max((r.seconds() - l - flight).abs()));
        (least, off)
    }

    #[test]
    fn a_shot_is_two_t_long_and_shots_do_not_overlap() {
        // George: lateness is only ever in the pause between shots; the sequence itself never
        // varies (2T for every shot), and shots do not overlap. So whatever the schedule, the
        // array's launches are at least 2T apart and every readout is its launch and 2T; gaps,
        // the window and loss say which shots are taken and move none.
        use crate::{GapSpec, JitterKind, JitterModel, JitterSpec, WindowSpec};
        type Edit = fn(&mut crate::ScheduleSpec);
        fn jitter(model: JitterModel, kind: JitterKind, delta: f64) -> Option<JitterSpec> {
            Some(JitterSpec { model, kind, delta })
        }
        let schedules: [(&str, Edit); 9] = [
            ("plain", |_| {}),
            ("walk, late only", |s| s.jitter = jitter(JitterModel::Walk, JitterKind::Positive, 0.5)),
            ("walk, either way", |s| s.jitter = jitter(JitterModel::Walk, JitterKind::Symmetric, 0.5)),
            ("grid, late only", |s| s.jitter = jitter(JitterModel::Grid, JitterKind::Positive, 0.5)),
            ("grid, either way", |s| s.jitter = jitter(JitterModel::Grid, JitterKind::Symmetric, 0.25)),
            ("alternating", |s| s.alternate = Some(1.5)),
            ("gaps", |s| s.gaps = Some(GapSpec { on: 3, period: 5 })),
            ("window", |s| s.window = Some(WindowSpec { start: 30.0, length: 20.0, period: 100.0 })),
            ("loss", |s| s.loss = 0.3),
        ];
        let flight = 1.46;
        let plain = shots(&scheduled(|_| {})).unwrap();
        for (name, edit) in schedules {
            for seed in [0, 1, 7] {
                let scene = scheduled(|s| {
                    edit(s);
                    s.seed = seed;
                });
                let (least, off) = spacing_and_length(&scene);
                assert!(
                    least >= flight - 1e-12,
                    "{name}, seed {seed}: launches {least} s apart, a shot is {flight} s"
                );
                assert!(off <= 1e-12, "{name}, seed {seed}: a shot's length is {off} s from 2T");
                let all = shots(&scene).unwrap();
                // Every tower's shot is 2T long as well, whatever its offset would be.
                assert!((0..all.towers()).all(|d| all.readout(d, 3) - all.launch(d, 3) == flight));
                if ["gaps", "window", "loss"].contains(&name) {
                    assert_eq!(all.times(0), plain.times(0), "{name} moves no shot");
                    assert!(all.valid.iter().any(|taken| !taken), "{name} does leave shots out");
                }
            }
        }
        // The library's uneven scene is the random walk, late only: lateness accumulates.
        let lab = dev::cadence_lab().array.schedule.jitter.unwrap();
        assert_eq!((lab.model, lab.kind), (JitterModel::Walk, JitterKind::Positive));
        // Control: a jitter the validation refuses (a cycle may be drawn shorter than a shot)
        // does overlap, and the same measure sees it.
        let mut overlapping = dev::comb();
        overlapping.duration = 400.0;
        overlapping.array.schedule.jitter = jitter(JitterModel::Walk, JitterKind::Symmetric, 0.9);
        assert!(overlapping.validate().is_err());
        let (least, _) = spacing_and_length(&overlapping);
        assert!(least < flight, "the control's closest launches are {least} s apart");
    }

    #[test]
    fn an_offset_that_puts_shots_outside_the_timeline_is_said() {
        let mut plain = dev::comb();
        plain.duration = 12.0;
        let mut scene = plain.clone();
        scene.array.towers[1].timing.offset = -0.5;
        scene.array.towers[3].timing.offset = 3.0;
        assert_eq!(scene.validate(), Ok(()));
        let all = shots(&scene).unwrap();
        assert_eq!(all.warnings.len(), 2, "{:?}", all.warnings);
        let (early, late) = (&all.warnings[0], &all.warnings[1]);
        assert_eq!((early.tower, late.tower), (Some(1), Some(3)));
        assert!(
            early.contains("1 of its 6 shot(s) are launched before the timeline begins, the first at -0.5 s"),
            "{early}"
        );
        assert!(
            late.contains(
                "1 of its 6 shot(s) are launched at or after the end of the timeline (12 s), the last at 13 s"
            ),
            "{late}"
        );
        // The offset moves the shots and nothing else: all are still taken, the signal says the
        // same two things, and every other tower reads the bits it read.
        assert!(all.valid.iter().all(|taken| *taken));
        let (moved, still) = (signal(&scene).unwrap(), signal(&plain).unwrap());
        assert_eq!(moved.warnings, all.warnings);
        for tower in [0, 2, 4] {
            for channel in CHANNELS {
                assert_eq!(moved.channel(tower, channel), still.channel(tower, channel));
            }
        }
        assert_ne!(moved.channel(1, Channel::Gradiometer), still.channel(1, Channel::Gradiometer));
        // Control: no offsets, and offsets that keep every launch inside, say nothing.
        assert!(shots(&plain).unwrap().warnings.is_empty() && still.warnings.is_empty());
        assert!(shots(&dev::staggered()).unwrap().warnings.is_empty());
    }

    #[test]
    fn shots_touching_a_span_are_one_stretch() {
        use crate::{JitterKind, JitterModel, JitterSpec};
        let mut scene = scheduled(|s| {
            s.jitter = Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, delta: 0.5 });
            s.seed = 4;
        });
        scene.array.towers[2].timing.offset = 0.7;
        let all = shots(&scene).unwrap();
        let spans =
            [[10.0, 20.0], [-5.0, 3.0], [300.0, 320.0], [395.0, 500.0], [1000.0, 1100.0], [50.0, 50.0]];
        for tower in [0, 2] {
            for [from, to] in spans {
                let found: Vec<usize> = (0..all.times(0).len())
                    .filter(|&k| all.launch(tower, k) <= to && all.readout(tower, k) >= from)
                    .collect();
                let stretch: Vec<usize> = all.touching(tower, [from.into(), to.into()]).collect();
                assert_eq!(stretch, found, "tower {tower}, {from} to {to} s");
                for k in stretch {
                    let shot = all.flown(tower, k);
                    assert_eq!(
                        (shot.k, shot.readout, shot.taken),
                        (k as u64, all.readout(tower, k), all.taken(tower, k))
                    );
                    assert_eq!(shot.launch, shot.readout - 1.46);
                }
            }
        }
        assert!(
            all.touching(0, [1000.0.into(), 1100.0.into()]).is_empty()
                && !all.touching(0, [10.0.into(), 20.0.into()]).is_empty()
        );
        // Control: these are the schedule's shots, not the plain one's: by 300 s the walk is
        // tens of seconds behind an even clock, and other shots touch the span.
        let even = shots(&scheduled(|_| {})).unwrap();
        assert_ne!(
            all.touching(0, [300.0.into(), 320.0.into()]),
            even.touching(0, [300.0.into(), 320.0.into()])
        );
        // And the tower with the offset has its own.
        assert_ne!(all.touching(2, [50.0.into(), 50.0.into()]), all.touching(0, [50.0.into(), 50.0.into()]));
    }

    /// Four towers that do not share an instrument (AION-10; AICE, late by 0.3 s; AION-10 with
    /// T = 0.9 s; AION-10 with Δr = 4 m and 800 kicks, whose shots are tower 1's to the bit) and
    /// two moving bodies.
    fn unequal() -> SceneSpec {
        use crate::{InstrumentOverride, InstrumentSpec, TowerSpec};
        let mut scene = dev::mixed_array();
        scene.duration = 40.0;
        let base = scene.array.instrument.clone();
        let short = InstrumentSpec { ifo_separation: 4.0, kicks: 800, ..base.clone() };
        scene.array.towers[1].timing.offset = 0.3;
        scene.array.towers.push(TowerSpec {
            instrument: Some(InstrumentOverride::between(&base, &short)),
            ..TowerSpec::at("short", [-5.0, 0.0, 0.0])
        });
        scene.bodies.push(BodySpec::moving(
            "walker",
            70.0,
            crate::Motion::Pass { from: [-8.0, 3.0, 1.0], to: [8.0, 3.0, 1.0], start: 2.0, speed: 0.5 },
        ));
        assert_eq!(scene.validate(), Ok(()));
        scene
    }

    /// Tower `tower` of `scene` alone: a one-tower scene of that tower's resolved instrument,
    /// position and offset.
    fn alone(scene: &SceneSpec, tower: usize) -> SceneSpec {
        let mut one = scene.clone();
        one.array.instrument = scene.array.instrument_of(tower);
        one.array.towers = vec![crate::TowerSpec { instrument: None, ..scene.array.towers[tower].clone() }];
        one
    }

    /// The signal of `scene` read on `threads` threads.
    fn read_on(threads: usize, scene: &SceneSpec) -> Signal {
        let shots = shots(scene).unwrap();
        let mut total = Signal::silent(&shots);
        for source in sources(scene) {
            total.add_for(
                scene,
                source,
                &contribution_on(threads, scene, source, &shots, &|| false).unwrap(),
            );
        }
        total
    }

    /// How many values (each channel and each readout time of every shot) of each tower of
    /// `mixed` differ in any bit from what `singles[d]` reads as its one tower.
    fn against_alone(mixed: &Signal, singles: &[Signal]) -> Vec<usize> {
        (0..mixed.towers)
            .map(|d| {
                let single = &singles[d];
                let mut wrong = usize::from(mixed.count(d) != single.count(0));
                if wrong == 0 {
                    for channel in CHANNELS {
                        wrong += bits_differing(mixed.channel(d, channel), single.channel(0, channel));
                    }
                    wrong += usize::from(mixed.readouts(d) != single.readouts(0));
                    wrong += mixed.taken(d).iter().zip(single.taken(0)).filter(|(a, b)| a != b).count();
                }
                wrong
            })
            .collect()
    }

    cav_validate::case! {
        test: validation_unequal_towers_read_as_each_alone,
        name: "array.unequal_towers_read_as_each_alone",
        subsystem: "array",
        slice: "S3",
        reference: Exact,
        against: "four towers of four instruments (AION-10; AICE 0.3 s late; T = 0.9 s; Δr = 4 m and 800 kicks) and two moving bodies: each tower's every shot, every channel and readout time, against a one-tower scene of that tower's resolved instrument, position and offset, at 1 and 6 threads; values that differ in any bit",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let scene = unequal();
            let singles: Vec<Signal> = (0..scene.array.towers.len()).map(|d| read_on(1, &alone(&scene, d))).collect();
            let counts: Vec<usize> = (0..4).map(|d| singles[d].count(0)).collect();
            assert!(counts[1] < counts[0] && counts[2] == counts[0], "ragged: {counts:?}");
            let mut differing = 0;
            for threads in [1, 6] {
                differing += against_alone(&read_on(threads, &scene), &singles).iter().sum::<usize>();
            }
            // One reader for each distinct instrument, shared by the towers that fly it.
            assert_eq!(Readers::new(&scene).readers.len(), 4);
            Measured::Error(differing as f64)
        },
    }

    #[test]
    fn unequal_towers_controls() {
        use crate::InstrumentOverride;
        let scene = unequal();
        let whole = read_on(1, &scene);
        // (a) One tower's T changed by one ulp changes that tower's bits and no other's.
        let mut nudged = scene.clone();
        let t = scene.array.instrument_of(2).half_sequence;
        nudged.array.towers[2].instrument.as_mut().unwrap().half_sequence =
            Some(f64::from_bits(t.to_bits() + 1));
        let moved = read_on(1, &nudged);
        for d in 0..4 {
            let changed = bits_differing(
                moved.channel(d, Channel::Gradiometer),
                whole.channel(d, Channel::Gradiometer),
            );
            assert_eq!(changed > 0, d == 2, "tower {}: {changed} values changed", d + 1);
        }
        // (b) An override equal to the default is no override: the same bits, one reader.
        let mut plain = dev::comb();
        plain.duration = 20.0;
        let mut same = plain.clone();
        same.array.towers[3].instrument = Some(InstrumentOverride {
            half_sequence: Some(plain.array.instrument.half_sequence),
            ..InstrumentOverride::default()
        });
        assert_eq!(same.validate(), Ok(()));
        assert_eq!(bits_differing(&read_on(1, &same).gradiometer, &read_on(1, &plain).gradiometer), 0);
        assert_eq!(Readers::new(&same).readers.len(), 1);
        assert!(same.array.is_uniform() && !scene.array.is_uniform());
        // (c) Swapping two towers' instruments changes what they read, and each then reads as
        // it would alone with its new instrument; swapping whole towers swaps their readings.
        let mut swapped = scene.clone();
        let (a, b) = (swapped.array.towers[0].instrument.clone(), swapped.array.towers[3].instrument.clone());
        (swapped.array.towers[0].instrument, swapped.array.towers[3].instrument) = (b, a);
        let read = read_on(1, &swapped);
        assert!(
            bits_differing(read.channel(0, Channel::Gradiometer), whole.channel(0, Channel::Gradiometer)) > 0
        );
        let singles: Vec<Signal> = (0..4).map(|d| read_on(1, &alone(&swapped, d))).collect();
        assert_eq!(against_alone(&read, &singles), [0, 0, 0, 0]);
        let mut exchanged = scene.clone();
        exchanged.array.towers.swap(1, 2);
        let read = read_on(1, &exchanged);
        for channel in CHANNELS {
            assert_eq!(bits_differing(read.channel(1, channel), whole.channel(2, channel)), 0);
            assert_eq!(bits_differing(read.channel(2, channel), whole.channel(1, channel)), 0);
        }
        // (d) A cache of readings keyed on the readout time alone would give tower 4 (whose shots
        // are tower 1's to the bit, on another instrument) tower 1's numbers: the comparison
        // with each tower alone sees it.
        let shots = shots(&scene).unwrap();
        assert_eq!(shots.times(3), shots.times(0), "the two towers' shots coincide");
        let mut cached = whole.clone();
        let mut cache: std::collections::HashMap<u64, f64> = std::collections::HashMap::new();
        for d in [0, 3] {
            for k in 0..cached.count(d) {
                let key = cached.readout(d, k).seconds().to_bits();
                let at = cached.starts[d] + k;
                let value = *cache.entry(key).or_insert(whole.gradiometer[at]);
                cached.gradiometer[at] = value;
            }
        }
        let singles: Vec<Signal> = (0..4).map(|d| read_on(1, &alone(&scene, d))).collect();
        let wrong = against_alone(&cached, &singles);
        assert!(wrong[3] > 0 && wrong[0] == 0, "{wrong:?}");
    }

    #[test]
    fn a_scene_with_no_towers_is_a_scene() {
        let scene = dev::no_towers();
        assert_eq!(scene.validate(), Ok(()));
        let all = shots(&scene).unwrap();
        assert_eq!((all.towers(), all.total(), all.most(), all.starts.clone()), (0, 0, 0, vec![0]));
        let read = signal(&scene).unwrap();
        assert!(read.gradiometer.is_empty() && read.estimates.is_empty() && read.settled);
        assert_eq!(read.most(), 0);
        let live = reading(&scene, 3.0, &|| false).unwrap();
        assert!(live.towers.is_empty());
        assert!(Readers::new(&scene).readers.is_empty());
        // The schedule still says what it would be, and the box of the scene is finite.
        assert!(!readouts(&scene).unwrap().is_empty());
        let (lo, hi) = scene.bounds();
        assert!(lo.iter().chain(&hi).all(|v| v.is_finite()));
        // Control: one tower put back reads the mass.
        let mut one = scene.clone();
        one.array.towers.push(crate::TowerSpec::at("tower 1", [0.0, 3.0, 0.0]));
        assert!(signal(&one).unwrap().gradiometer.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn a_ragged_array_is_bounded_by_its_sum() {
        // Three towers of 1.5 million shots each: each is within MAX_SHOTS, together they are past
        // the signal's cap, and they are refused by count before anything is made.
        let mut scene = dev::no_towers();
        scene.bodies.clear();
        scene.duration = 1.5e6;
        scene.array.instrument.half_sequence = 0.1;
        scene.array.instrument.cycle = 1.0;
        for (n, label) in ["a", "b", "c"].into_iter().enumerate() {
            scene.array.towers.push(crate::TowerSpec::at(label, [n as f64, 0.0, 0.0]));
        }
        let why = shots(&scene).unwrap_err();
        assert!(why.contains("4500000 shot(s) between them") && why.contains("4000000 values"), "{why}");
        // Control: a timeline a thousand times shorter is made.
        scene.duration = 1.5e3;
        assert_eq!(shots(&scene).unwrap().total(), 4500);
    }
}
