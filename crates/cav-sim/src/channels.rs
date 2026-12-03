//! The signal's channels, and what is injected into it (TASK-S11-11, `docs/slices/S11.md` §2).
//!
//! The observed gradiometer phase is the sum of four channels, **in this order**:
//! `targets + ambient + uldm + noise`, `((targets + ambient) + uldm) + noise`, each term a
//! per-shot array (radians) laid out as the signal is. A model that learns to find a body, to
//! find a tone or to remove noise needs the part of the phase each of them made, and a dataset
//! needs them stored apart ([`NAMES`] is their order in `channel.npy`).
//!
//! - **targets**: the matter whose [`Channel`] is `Target`: by default every body, the floor and
//!   the world, summed in the order of [`crate::read::sources`] (so a scene with no ambient body
//!   reads, bit for bit, as it did before channels).
//! - **ambient**: the bodies a scene declares `Ambient` (a population's members, once S6's
//!   populations are in: their default), likewise in the order of sources.
//! - **uldm**: the scene's [`Injection`]s, in their order: a phase put on the readings, not matter.
//! - **noise**: the readout's noise (TASK-S11-08); zero until a scene has any.
//!
//! The channels add up to the phase with no rounding of their own to explain: the phase **is**
//! that sum, formed by the one function, [`add4`], that every writer of the signal goes through.
//!
//! Frame: radians; times on the scene's clock (seconds, [`cav_core::time::Time`]); frequencies in
//! hertz; a phase in turns.

use cav_core::time::{Time, turns};
use cav_core::trig::sin_turns;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The names of the four channels, in the order they are added and stored: the last axis of
/// `channel.npy`.
pub const NAMES: [&str; 4] = ["targets", "ambient", "uldm", "noise"];

/// One of the four channels of ΔΦ, in the order they are added ([`NAMES`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The matter declared `Target`.
    Targets,
    /// The matter declared `Ambient`.
    Ambient,
    /// The injected tones.
    Uldm,
    /// The readout's noise.
    Noise,
}

/// The most injections a scene holds.
pub const MAX_INJECTIONS: usize = 64;

/// The largest tone, radians. A gradiometer phase beyond a thousand radians is not a reading.
pub const MAX_AMPLITUDE: f64 = 1.0e3;

/// The range of a tone's frequency, hertz: 1e-12 Hz (a period of 30,000 years) to 1e6 Hz.
pub const FREQUENCY: std::ops::RangeInclusive<f64> = 1.0e-12..=1.0e6;

/// Which channel a source's phase is part of.
///
/// A body is a `Target` unless the scene says otherwise (the thing being looked for); an
/// `Ambient` body is part of what is in the way (a crowd, traffic, a lift). It is written in a
/// scene only when it is not the default, so a file made before channels keeps its bytes.
///
/// The floor and the world are always `Target`: the static matter of the scene is what the
/// array reads, and keeping them in one channel with the bodies keeps the sum of a scene with no
/// ambient body bit for bit what it was before channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum Channel {
    /// Part of the signal looked for (the default for a body).
    #[default]
    Target,
    /// Part of the background: matter that is there but not the subject.
    Ambient,
}

impl Channel {
    /// Whether this is the default, which a scene file leaves out.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::Target
    }
}

/// The towers an injection reaches.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Towers {
    /// Every tower of the array (the default).
    #[default]
    All,
    /// These towers, by index from 0, each at most once and each in the array.
    List(Vec<usize>),
}

impl Towers {
    /// Whether tower `tower` (from 0) is among them.
    #[must_use]
    pub fn has(&self, tower: usize) -> bool {
        match self {
            Self::All => true,
            Self::List(list) => list.contains(&tower),
        }
    }
}

/// Something put onto the readings, not made by matter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Injection {
    /// A tone: `amplitude · sin(2π(frequency · t + phase))` radians, added to the gradiometer
    /// phase of each shot of the towers named, `t` being that shot's readout time. It is the
    /// phase a ULDM field of that frequency would put on a gradiometer, taken as the same on
    /// every tower named; it has no harmonics. It is evaluated through
    /// [`cav_core::time::turns`] (within 2⁻⁵⁰ turns of the exact fraction of `frequency · t` at any
    /// time in a run of decades) plus the `phase`'s fractional turn (exact), added in one `f64`
    /// sum of two numbers within a turn each: the angle is within 2⁻⁴⁹ turns (1.1e-14 rad) of
    /// the exact one, so the tone is within `amplitude × 1.1e-14` rad of its closed form, plus
    /// `sin_turns`' one ulp. It is read into the gradiometer's ΔΦ only, not into the two interferometers'.
    Tone {
        /// The peak phase, radians, from 0 to 1,000.
        #[schemars(range(max = 1.0e3))]
        #[schemars(extend("x-unit" = "rad"))]
        amplitude: f64,
        /// Hertz, from 1e-12 to 1e6.
        #[schemars(range(min = 1.0e-12, max = 1.0e6))]
        #[schemars(extend("x-unit" = "Hz"))]
        frequency: f64,
        /// Where in its cycle it is at `t = 0`, turns (a whole number of turns changes nothing),
        /// within ±1,000.
        #[serde(default)]
        #[schemars(range(min = -1.0e3, max = 1.0e3))]
        #[schemars(extend("x-unit" = "turn"))]
        phase: f64,
        /// The towers it reaches: all, by default.
        #[serde(default)]
        towers: Towers,
    },
}

impl Injection {
    /// What this injection adds to tower `tower`'s (from 0) gradiometer at a shot read out at
    /// `readout`, radians: zero for a tower it does not reach.
    #[must_use]
    pub fn phase(&self, tower: usize, readout: Time) -> f64 {
        match self {
            Self::Tone { amplitude, frequency, phase, towers } => {
                if towers.has(tower) {
                    // `fract` is exact for a double, so the sum below is of two numbers within a turn.
                    amplitude * sin_turns(turns(*frequency, readout) + phase.fract())
                } else {
                    0.0
                }
            }
        }
    }

    /// Checks one injection of a scene of `towers` towers; `at` names where it is, for the message.
    ///
    /// # Errors
    /// The first thing wrong, naming the field and its value.
    pub fn validate(&self, at: &str, towers: usize) -> Result<(), String> {
        match self {
            Self::Tone { amplitude, frequency, phase, towers: reached } => {
                if !(amplitude.is_finite() && (0.0..=MAX_AMPLITUDE).contains(amplitude)) {
                    return Err(format!("{at}.amplitude: {amplitude} is not from 0 to {MAX_AMPLITUDE} rad"));
                }
                if !(frequency.is_finite() && FREQUENCY.contains(frequency)) {
                    return Err(format!(
                        "{at}.frequency: {frequency} is not from {:e} to {:e} Hz",
                        FREQUENCY.start(),
                        FREQUENCY.end()
                    ));
                }
                if !(phase.is_finite() && phase.abs() <= 1.0e3) {
                    return Err(format!("{at}.phase: {phase} is not within ±1000 turns"));
                }
                if let Towers::List(list) = reached {
                    for (n, tower) in list.iter().enumerate() {
                        if *tower >= towers {
                            return Err(format!(
                                "{at}.towers: tower {tower} is not in an array of {towers} (they count from 0)"
                            ));
                        }
                        if list[..n].contains(tower) {
                            return Err(format!("{at}.towers: tower {tower} is listed twice"));
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

/// The observed phase from its four channels: `((targets + ambient) + uldm) + noise`, the one
/// order, so that the phase is always bit for bit the sum of the channels as stored.
#[must_use]
pub fn add4(targets: f64, ambient: f64, uldm: f64, noise: f64) -> f64 {
    ((targets + ambient) + uldm) + noise
}
