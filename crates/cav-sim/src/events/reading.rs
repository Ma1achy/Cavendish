//! Reading conditions (TASK-S29-06): a tower's shots read a block at a time under the scene as it
//! stands, then checked in shot order (see [`super`], "Readings as conditions").
//!
//! The block is the unit of parallel work and of nothing else: the shots of a block are read
//! together ([`crate::read::signal_of`], which cuts them into pieces of a fixed size whatever the
//! thread count), and the answer for a shot is a function of the scene, the shot's launch and its
//! number alone. The check then walks the block **in shot order**, so the shot a rule fires at is
//! the first past the level by number and never the first to finish.

use std::ops::Range;

use cav_core::time::Time;

use super::{Level, ReadingChannel};
use crate::read::{Shots, signal_of};
use crate::spec::SceneSpec;
use crate::timing::PiecedClock;

/// How many shots of a tower are read at once. A constant: the answer does not depend on it (a
/// test varies it through [`set_block`]), only the work wasted when a firing makes the shots after it
/// be read again.
pub const BLOCK: u64 = 256;

thread_local! {
    static BLOCK_OVERRIDE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with this thread's blocks of `size` shots (at least 1) instead of [`BLOCK`]: for a
/// test that shows the answer does not depend on the block.
pub fn with_block<R>(size: u64, f: impl FnOnce() -> R) -> R {
    let before = BLOCK_OVERRIDE.with(|c| c.replace(Some(size.max(1))));
    let result = f();
    BLOCK_OVERRIDE.with(|c| c.set(before));
    result
}

/// The block's size on this thread.
pub(super) fn block() -> u64 {
    BLOCK_OVERRIDE.with(std::cell::Cell::get).unwrap_or(BLOCK)
}

/// Where a rule's scan of its tower's shots has got to: the next shot to look at, whether the
/// shot before was past the level, and whether the next is for the state alone.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Cursor {
    /// The run's number of the next shot to look at.
    pub next: u64,
    /// Whether the last shot looked at was past the level: `None` before any.
    pub prev: Option<bool>,
    /// Whether the next shot is looked at only to learn `prev` (the shot just before a change:
    /// its reading is the old history's, so it cannot fire again).
    pub quiet: bool,
}

/// One tower's clock as the scene has it, with what a shot's readout is made of.
pub(super) struct Shotline {
    /// The tower's number in the array.
    pub tower: usize,
    clock: PiecedClock,
    flight: f64,
    offset: f64,
    /// How many shots the run has.
    pub count: u64,
}

impl Shotline {
    /// The tower named `label`'s clock in `scene`.
    pub fn new(scene: &SceneSpec, label: &str) -> Result<Self, String> {
        let Some(tower) = scene.array.towers.iter().position(|t| t.label == label) else {
            return Err(format!("`{label}` is not a tower"));
        };
        let instrument = scene.array.instrument_of(tower);
        let clock = PiecedClock::new(&scene.array, tower, instrument.cycle, scene.duration)?;
        let count = clock.count()?;
        if count > crate::read::MAX_SHOTS as u64 {
            return Err(format!(
                "tower `{label}` has {count} shots, more than the {} a rule on its readings can follow shot by shot: \
                 a reading condition reads every shot up to the instant it is met; shorten the timeline, or lengthen \
                 the tower's cycle",
                crate::read::MAX_SHOTS
            ));
        }
        Ok(Self {
            tower,
            clock,
            flight: 2.0 * instrument.half_sequence,
            offset: scene.array.towers[tower].timing.offset,
            count,
        })
    }

    /// When the tower reads shot `k` out: the launch, 2T and the tower's offset, as the signal has it.
    pub fn readout(&self, k: u64) -> Time {
        (self.clock.launch(k) + self.flight) + self.offset
    }

    /// The first shot read out after `instant` (`count` if none): a shot read out at or before an
    /// instant is not changed by anything that happens from it.
    pub fn first_after(&self, instant: Time) -> Result<u64, String> {
        self.clock.first_where(|launch| (launch + self.flight) + self.offset <= instant)
    }

    /// Reads the shots `range` under `scene` and gives each one's readout and its reading of
    /// `channel`, radians (`None` for a shot the tower does not take).
    pub fn read(
        &self,
        scene: &SceneSpec,
        range: Range<u64>,
        channel: ReadingChannel,
    ) -> Result<Vec<(Time, Option<f64>)>, String> {
        let shots = Shots::of_tower(scene, self.tower, &self.clock, range);
        let signal = signal_of(scene, &shots)?;
        let at = signal.starts[self.tower];
        let values: Vec<f64> = match channel {
            ReadingChannel::Gradiometer => signal.gradiometer[at..].to_vec(),
            ReadingChannel::Lower => signal.lower[at..].to_vec(),
            ReadingChannel::Upper => signal.upper[at..].to_vec(),
            ReadingChannel::Targets => {
                signal.part(crate::channels::Part::Targets).into_owned()[at..].to_vec()
            }
        };
        Ok((0..shots.count(self.tower))
            .map(|i| (shots.readout(self.tower, i), shots.taken(self.tower, i).then_some(values[i])))
            .collect())
    }
}

/// Looks along `line`'s shots from `cursor`, a block at a time, for the first one that becomes
/// past `level`, among those read out at or before `horizon`. Returns its number and readout and
/// leaves `cursor` just after it; or `None`, with `cursor` after the last shot looked at.
///
/// A shot read out after `horizon` is not looked at (the caller will ask again with a later one, or
/// the history will change first). Each block is read whole and checked in shot order.
pub(super) fn find(
    scene: &SceneSpec,
    line: &Shotline,
    cursor: &mut Cursor,
    channel: ReadingChannel,
    level: Level,
    horizon: Time,
    reads: &mut u64,
) -> Result<Option<(u64, Time)>, String> {
    while cursor.next < line.count {
        if line.readout(cursor.next) > horizon && !cursor.quiet {
            return Ok(None);
        }
        let first = cursor.next;
        let end = (first + block()).min(line.count);
        let read = line.read(scene, first..end, channel)?;
        *reads += read.len() as u64;
        for (i, (readout, value)) in read.into_iter().enumerate() {
            let k = first + i as u64;
            if readout > horizon && !cursor.quiet {
                cursor.next = k;
                return Ok(None);
            }
            let Some(value) = value else {
                cursor.next = k + 1;
                cursor.quiet = false;
                continue;
            };
            let past = level.past(value);
            let fires = past && cursor.prev == Some(false) && !cursor.quiet;
            cursor.prev = Some(past);
            cursor.quiet = false;
            cursor.next = k + 1;
            if fires {
                return Ok(Some((k, readout)));
            }
        }
    }
    Ok(None)
}
