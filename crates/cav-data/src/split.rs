//! Which side of the split a unit falls on, and the guard around a long run's blocks
//! (TASK-S11-13 for the keys and the guard; shards, manifests and the manifest's counts are
//! TASK-S11-03's, which builds on this).
//!
//! A **unit** is what must never be on two sides: a scene's seed, the value of a family path
//! (a population, a shared seed), or a block of a long run. A unit's side is fixed by one keyed
//! number of `salt:key` against the cumulative fractions, so it does not change when the count
//! grows (`docs/slices/S11.md` §2 "Splits", row M3). Windows of one long run are never split by
//! window: by block, and the windows near a block edge whose neighbour block is on the other side
//! are dropped and counted (row D5).

use cav_core::cadence::unit;

use crate::scene::sha256_hex;
use crate::spec::STREAM_DATASET_SPLIT;

/// The three sides of a split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Learned from.
    Train,
    /// Tuned on.
    Val,
    /// Judged on, once.
    Test,
}

/// `salt` and the fractions of a split.
#[derive(Clone, Debug)]
pub struct Splitter {
    salt: String,
    val: f64,
    test: f64,
}

impl Splitter {
    /// A splitter: `val` and `test` are fractions of the units, their sum under 1.
    #[must_use]
    pub fn new(salt: &str, val: f64, test: f64) -> Self {
        Self { salt: salt.to_owned(), val, test }
    }

    /// The side of the unit with key `key`: one keyed number of `salt:key`, read against
    /// `[0, 1 - val - test)` (train), then val, then test.
    #[must_use]
    pub fn side(&self, key: &str) -> Side {
        let digest = sha256_hex(format!("{}:{key}", self.salt).as_bytes());
        let seed = u64::from_str_radix(&digest[..16], 16).expect("hex");
        let u = unit(seed, STREAM_DATASET_SPLIT, 0, 0);
        if u < 1.0 - self.val - self.test {
            Side::Train
        } else if u < 1.0 - self.test {
            Side::Val
        } else {
            Side::Test
        }
    }
}

/// How many units are on more than one side: each `(unit, side)` pair of the windows made, and a
/// unit seen with two sides counts once. A correct split gives 0; the manifest holds this number.
#[must_use]
pub fn leaks<'a>(pairs: impl IntoIterator<Item = (&'a str, Side)>) -> u64 {
    use std::collections::HashMap;
    let mut seen: HashMap<&str, (Side, bool)> = HashMap::new();
    for (unit, side) in pairs {
        let entry = seen.entry(unit).or_insert((side, false));
        if entry.0 != side {
            entry.1 = true;
        }
    }
    seen.values().filter(|(_, split)| *split).count() as u64
}

/// The block of a long run that a time is in: whole blocks of `block` seconds from the run's 0.
#[must_use]
pub fn block_of(seconds: f64, block: f64) -> i64 {
    (seconds / block).floor() as i64
}

/// Whether the window `[start, end]` (seconds) of block `b` is kept by the guard: it is dropped
/// when it is within `guard` seconds of an edge of its block whose neighbouring block is on
/// another side. A window that runs across the edge is within the guard (its distance is
/// negative). Kept windows of different sides are therefore at least `guard` from each other's
/// edge, so no two windows of one stretch of time are on both sides. This needs `block` at least
/// the window's length (`Dataset::new` refuses less: a window could then reach over a whole block).
/// The right-hand test is redundant with the neighbour's left-hand one (the guard is symmetric), so
/// a mutant that drops it is equivalent and no test can tell; it is kept so the rule reads whole.
#[must_use]
pub fn keeps(splitter: &Splitter, block: f64, guard: f64, start: f64, end: f64) -> (Side, bool) {
    let b = block_of(start, block);
    let side = splitter.side(&b.to_string());
    let (left, right) = (b as f64 * block, (b + 1) as f64 * block);
    let near_left = start - left < guard && splitter.side(&(b - 1).to_string()) != side;
    let near_right = right - end < guard && splitter.side(&(b + 1).to_string()) != side;
    (side, !(near_left || near_right))
}
