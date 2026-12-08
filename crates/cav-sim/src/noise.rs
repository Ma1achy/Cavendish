//! Each tower its own noise (TASK-S11-08, `docs/slices/S11.md` §2 "Noise", criteria N1–N5;
//! the method and its error bounds are `docs/research/s11-keyed-noise.md`, "[N]").
//!
//! A tower's noise is **data** ([`NoiseSpec`]) and **a pure function of a key and a time**: the
//! noise of shot `k` of tower `d` is made from `(seed, stream, d, k)` and the shot's readout
//! [`Time`] alone, never from a generator that has run before it. So any shot's noise is the
//! same bits whether the run is 10 shots or 10⁹, whichever window or thread count reads it, in
//! the page or on a laptop (the arithmetic is integers and `+ − × ÷ √` only: [`cav_core::portable`]).
//!
//! | part | what it is | key |
//! |---|---|---|
//! | white | `σ · z`, `σ = white / √(2·cycle)` rad, `z` a standard normal | `(seed, STREAM_NOISE_WHITE, tower, shot)` |
//! | coloured | a sum of Ornstein–Uhlenbeck (OU) terms; a power law `S = A²f⁻ᵅ` is a log-spaced sum with weights `σᵢ² ∝ τᵢ^(α−1)`; `α = 2` is one Wiener term | a bridge tree per term, keyed by node (below) |
//! | shared | the same tree, keyed by the *group* instead of the tower, mixed in by `fraction` | `(group seed, STREAM_NOISE_SHARED + term·256, group, node)` |
//! | line | `a·sin(2π(f t + φ))`, `φ` a keyed phase, through [`cav_core::time::turns`] | `(seed, STREAM_NOISE_LINE + term·256, tower, 0)` |
//! | drift | a deterministic [`TimeFunction`] times a scale; not random | none |
//!
//! ## The bridge tree
//! An OU term with variance σ² and time constant τ has covariance `σ² e^(−|Δ|/τ)`. Its values at
//! the nodes of dyadic grids of spacing `D₀/2ʲ` are drawn from the exact Gaussian conditional laws:
//! level 0 values are independent `N(0, σ²)` (one per root, keyed by its index), and a node at
//! level `j` is the midpoint of its parent interval, with mean `a/(1+a²)·(left + right)` and
//! variance `σ²(1−a²)/(1+a²)`, `a = e^(−d/τ)`, `d` the spacing of level `j`. Evaluating at a time `t`
//! descends from the root keeping the current interval's two endpoints and returns the linear
//! interpolation at the leaf. **No block, hence no join**: the noise at year 29 is the same bits
//! as the same shots read in a longer window (N5). A Wiener term is the same tree with the
//! Brownian bridge (`a → 1`), from `W(0) = 0` on `[−2⁴⁰, 2⁴⁰]` s.
//!
//! **Bounded approximations** (note §4.4), the only two:
//! 1. roots are independent where they should be correlated by `e^(−D₀/τ)`, `D₀ ≥ 16τ`: a
//!    correlation error `≤ e⁻¹⁶ = 1.1×10⁻⁷`, and not a seam (a root is shared by the intervals it
//!    bounds);
//! 2. the leaf is linear, which takes `≈ h/(3τ)` of a term's variance (so `h ≤ 10⁻³τ` for every
//!    term, [`LEAF_PER_TAU`]: at most `3.3×10⁻⁴`, on or off the grid of the cycle) and biases the *sampled* spectrum near Nyquist by about `0.65·h/T`
//!    (`h` leaf spacing, `T` the shortest cycle), so `h ≤ 10⁻³ T/0.65` rounded down to a power
//!    of two ([`LEAF_PER_CYCLE`]): at most 0.1 %.
//!
//! The band of a power law is extended by `1.5/min(α, 2−α)` decades each side, at two terms per
//! decade ([`TERMS_PER_DECADE`]); the ripple inside the band is under 0.07 dB (note §4.3).
//!
//! Readouts must lie within ±2⁴⁰ s (1.1×10¹² s) for a Wiener term; the scene's duration limit
//! (`limits::DURATION`, 10¹² s) and a tower offset of at most 10⁴ s keep every readout inside, so a
//! scene that validates cannot reach the assertion in the tree.
//!
//! ## Frames and units
//! Phases in radians; `white` and `amplitude` of a power law in rad/√Hz (one-sided amplitude
//! spectral density; `amplitude` at 1 Hz); times on the scene's clock in seconds; shot numbers are
//! the run's (a window numbers its shots as the run does: [`crate::read::Shots::first`]).
//!
//! ## For S29's `Noise` action
//! `TASK-S6-14`'s events are not yet in the tree. When they land, the action swaps a tower's
//! [`TowerNoise`] (compiled by [`TowerNoise::compile`], or [`NoiseModel::with_tower`]) for the
//! shots after its time; it needs nothing else from here, because a tower's noise is keyed by the
//! tower and the shot, not by a stream that a swap could disturb.

use crate::live::TimeFunction;
use crate::spec::SceneSpec;
use cav_core::cadence::{
    STREAM_NOISE_LINE, STREAM_NOISE_SHARED, STREAM_NOISE_TREE, STREAM_NOISE_WHITE, keyed,
};
use cav_core::portable::{exp, gaussian, ln};
use cav_core::time::{Time, turns};
use cav_core::trig::sin_turns;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The most coloured, line and white parts a tower's [`NoiseSpec`] lists (spec-level entries).
pub const MAX_PSDS: usize = 16;
/// The most OU terms a tower's coloured noise expands to ([`MAX_PSDS`] entries make many).
pub const MAX_NOISE_TERMS: usize = 64;
/// The most distinct groups a scene's towers share noise in.
pub const MAX_NOISE_GROUPS: usize = 16;
/// OU terms per decade of a power law (note §4.3: ripple 0.15 dB at margin 1, 0.07 dB at 1.5).
pub const TERMS_PER_DECADE: f64 = 2.0;
/// The leaf spacing as a fraction of the shortest cycle, `δ = 10⁻³` (note §4.4: `h ≤ δT/0.65`).
pub const LEAF_PER_CYCLE: f64 = 1.0e-3 / 0.65;
/// The Wiener term's root range: `W` is made on `[−2⁴⁰, 2⁴⁰]` seconds, beyond `limits::DURATION`.
pub const WIENER_RANGE_EXPONENT: i32 = 40;
/// A coarse root is `D₀ ∈ [16τ, 32τ)`: the correlation lost is `≤ e⁻¹⁶`.
const ROOT_PER_TAU: f64 = 16.0;
/// A term's leaf is at most this fraction of its `τ`: the variance a linear leaf takes is `≈ h/(3τ)`, at most `3.3×10⁻⁴`.
pub const LEAF_PER_TAU: f64 = 1.0e-3;
/// The deepest tree: a level number must fit the key's top byte, and shots index below 2⁵⁵.
const MAX_LEVELS: i32 = 62;
/// Indices of a node must be under this to be injective in the key (level < 256).
const MAX_INDEX: i128 = 1 << 55;

/// Everything a tower's noise is, as data. Radians throughout. Nothing here is a stream: the
/// noise of a shot depends on this value, the tower's number and the shot's number alone.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NoiseSpec {
    /// The seed of this tower's random numbers (at most 2⁵³, so that it survives any JSON
    /// client). Changing it changes this tower's noise and no other tower's.
    #[serde(default)]
    #[schemars(range(max = 9_007_199_254_740_992u64), title = "Random seed")]
    pub seed: u64,
    /// White phase noise per shot: its one-sided amplitude spectral density, rad/√Hz. A shot's
    /// standard deviation is `white / √(2·cycle)`, the tower's cycle time in seconds
    /// (10⁻⁴ rad/√Hz at a 2 s cycle is 5×10⁻⁵ rad). Absent for none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0, "x-unit" = "rad/√Hz"))]
    pub white: Option<f64>,
    /// Coloured noise: power laws, Lorentzians and lines, added. At most 16; the OU terms they
    /// expand to are at most 64 a tower.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 16))]
    pub colour: Vec<Psd>,
    /// The groups of towers this tower shares noise with: of each coloured term, the `fraction`
    /// of its power that is common to the group. At most 16.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(length(max = 16))]
    pub shared: Vec<Shared>,
    /// A slow change that is not random, radians, or none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift: Option<Drift>,
}

/// One coloured part of a tower's noise.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub enum Psd {
    /// A power law, `S(f) = amplitude² · f^(−exponent)` rad²/Hz one-sided. For `exponent`
    /// between 0.2 and 1.8 it is a sum of OU terms over `f_low…f_high` (both required: the law
    /// holds between them, to the ripple of the note, and falls away outside); for `exponent`
    /// 2 it is a random walk (a Wiener term from zero at time zero), with neither.
    Power {
        /// Rad/√Hz at 1 Hz: `√S(1 Hz)`.
        #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0, "x-unit" = "rad/√Hz"))]
        amplitude: f64,
        /// `α` in `f^(−α)`: from 0.2 to 1.8, or exactly 2.
        #[schemars(range(min = 0.2, max = 2.0), extend("x-unit" = "1"))]
        exponent: f64,
        /// The band's low edge, hertz, from 1e-9; required unless `exponent` is 2.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0, "x-unit" = "Hz"))]
        f_low: Option<f64>,
        /// The band's high edge, hertz, above `f_low`; required unless `exponent` is 2.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0, "x-unit" = "Hz"))]
        f_high: Option<f64>,
    },
    /// One Ornstein–Uhlenbeck term: `S(f) = 4σ²τ / (1 + (2πfτ)²)` rad²/Hz, standard deviation `sigma`.
    Lorentzian {
        /// The standard deviation, radians.
        #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0, "x-unit" = "rad"))]
        sigma: f64,
        /// The correlation time, seconds, from 1e-3 to 1e9.
        #[schemars(range(min = 1.0e-3, max = 1.0e9), extend("x-unit" = "s"))]
        tau: f64,
    },
    /// A sinusoid at a fixed frequency with a keyed phase: `amplitude·sin(2π(f·t + φ))`.
    Line {
        /// The peak, radians.
        #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0, "x-unit" = "rad"))]
        amplitude: f64,
        /// Hertz, from 1e-12 to 1e3.
        #[schemars(range(min = 1.0e-12, max = 1.0e3), extend("x-unit" = "Hz"))]
        frequency: f64,
    },
}

/// A tower's membership of a group that shares its coloured noise.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Shared {
    /// The group's name. Towers naming one group must list the same `colour` and the same `seed`
    /// here (the scene is refused otherwise: they would share nothing).
    #[schemars(length(min = 1, max = 200))]
    pub group: String,
    /// The fraction of each coloured term's power that is the group's, from 0 to 1; the
    /// fractions of one tower's groups add to at most 1. Two members with fractions `f₁`, `f₂`
    /// have coherence `√(f₁f₂)` (magnitude) at every frequency the term covers.
    #[schemars(range(min = 0.0, max = 1.0), extend("x-unit" = "1"))]
    pub fraction: f64,
    /// The seed of the group's random numbers (at most 2⁵³): the same for every member.
    #[serde(default)]
    #[schemars(range(max = 9_007_199_254_740_992u64), title = "Group seed")]
    pub seed: u64,
}

/// A slow change that is not random: `scale · law(t)` radians at `t` seconds on the scene's clock
/// (so [`TimeFunction::Keyframes`] is in units of `scale` and [`TimeFunction::Periodic`] is a
/// cosine of that amplitude).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Drift {
    /// The value at a law of one, radians, within ±1000.
    #[schemars(range(min = -1.0e3, max = 1.0e3), extend("x-unit" = "rad"))]
    pub scale: f64,
    /// How it varies with the scene's time `t` (not time since a spawn here).
    pub law: TimeFunction,
}

impl NoiseSpec {
    /// Whether this spec makes no noise at all.
    #[must_use]
    pub fn is_silent(&self) -> bool {
        self.white.is_none() && self.colour.is_empty() && self.drift.is_none()
    }

    /// Checks every number is in its range.
    ///
    /// # Errors
    /// A message naming the field `at` and what is wrong.
    pub fn validate(&self, at: &str) -> Result<(), String> {
        let range = |name: &str, v: f64, lo: f64, hi: f64| {
            if v.is_finite() && v > lo && v <= hi {
                Ok(())
            } else {
                Err(format!("{at}.{name}: {v} must be above {lo} and at most {hi}"))
            }
        };
        if self.seed > 1 << 53 {
            return Err(format!("{at}.seed: {} is more than 2⁵³", self.seed));
        }
        if let Some(white) = self.white {
            range("white", white, 0.0, 1.0e3)?;
        }
        if self.colour.len() > MAX_PSDS {
            return Err(format!("{at}.colour: {} parts is more than {MAX_PSDS}", self.colour.len()));
        }
        for (n, part) in self.colour.iter().enumerate() {
            let at = format!("{at}.colour[{n}]");
            match part {
                Psd::Power { amplitude, exponent, f_low, f_high } => {
                    range("amplitude", *amplitude, 0.0, 1.0e3)
                        .map_err(|e| e.replace(&format!("{at}."), &format!("{at}.Power.")))?;
                    if (*exponent - 2.0).abs() == 0.0 {
                        if f_low.is_some() || f_high.is_some() {
                            return Err(format!(
                                "{at}.Power: a random walk (exponent 2) has no f_low or f_high"
                            ));
                        }
                    } else {
                        if !(exponent.is_finite() && (0.2..=1.8).contains(exponent)) {
                            return Err(format!(
                                "{at}.Power.exponent: {exponent} must be from 0.2 to 1.8, or exactly 2"
                            ));
                        }
                        let (Some(lo), Some(hi)) = (f_low, f_high) else {
                            return Err(format!("{at}.Power: exponent {exponent} needs f_low and f_high"));
                        };
                        if !(lo.is_finite() && hi.is_finite() && *lo >= 1.0e-9 && *hi <= 1.0e3 && lo < hi) {
                            return Err(format!(
                                "{at}.Power: f_low {lo} and f_high {hi} must satisfy 1e-9 ≤ f_low < f_high ≤ 1000 Hz"
                            ));
                        }
                    }
                }
                Psd::Lorentzian { sigma, tau } => {
                    range("sigma", *sigma, 0.0, 1.0e3)?;
                    if !(tau.is_finite() && (1.0e-3..=1.0e9).contains(tau)) {
                        return Err(format!("{at}.Lorentzian.tau: {tau} s must be from 1e-3 to 1e9"));
                    }
                }
                Psd::Line { amplitude, frequency } => {
                    range("amplitude", *amplitude, 0.0, 1.0e3)?;
                    if !(frequency.is_finite() && (1.0e-12..=1.0e3).contains(frequency)) {
                        return Err(format!(
                            "{at}.Line.frequency: {frequency} Hz must be from 1e-12 to 1000"
                        ));
                    }
                }
            }
        }
        if self.shared.len() > MAX_NOISE_GROUPS {
            return Err(format!("{at}.shared: {} groups is more than {MAX_NOISE_GROUPS}", self.shared.len()));
        }
        let mut total = 0.0;
        for (n, share) in self.shared.iter().enumerate() {
            if share.group.is_empty() || share.group.len() > 200 {
                return Err(format!("{at}.shared[{n}].group: a name of 1 to 200 characters"));
            }
            if !(share.fraction.is_finite() && (0.0..=1.0).contains(&share.fraction)) {
                return Err(format!("{at}.shared[{n}].fraction: {} must be from 0 to 1", share.fraction));
            }
            if share.seed > 1 << 53 {
                return Err(format!("{at}.shared[{n}].seed: {} is more than 2⁵³", share.seed));
            }
            if self.shared[..n].iter().any(|other| other.group == share.group) {
                return Err(format!("{at}.shared[{n}].group: {:?} is named twice", share.group));
            }
            total += share.fraction;
        }
        if total > 1.0 + 1.0e-12 {
            return Err(format!("{at}.shared: the fractions add to {total}, more than 1"));
        }
        if let Some(drift) = &self.drift {
            if !(drift.scale.is_finite() && drift.scale.abs() <= 1.0e3) {
                return Err(format!("{at}.drift.scale: {} must be within ±1000 rad", drift.scale));
            }
            drift.law.validate(&format!("{at}.drift.law"))?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The tree

/// The exact power of two `2^e`.
fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// `⌊log₂ x⌋` for a positive normal `x`, from the exponent field: exact, the same everywhere.
fn floor_log2(x: f64) -> i32 {
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

/// The key's shot field of a node: its level in the top byte, the zigzag of its index below.
fn node(level: u32, index: i128) -> u64 {
    debug_assert!(index.abs() < MAX_INDEX, "a node index of 2⁵⁵ or more is not a key");
    let zigzag = ((index << 1) ^ (index >> 127)) as u64;
    (u64::from(level) << 56) | zigzag
}

/// What a tree is made of, apart from its random numbers.
#[derive(Clone, Debug, PartialEq)]
struct Geometry {
    /// The leaf spacing is `2^leaf` seconds.
    leaf: i32,
    /// The levels below the roots: the roots are `2^(leaf + levels)` apart.
    levels: u32,
    /// The kind of tree.
    kind: Kind,
}

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    /// An OU term of unit variance: the midpoint's mean coefficient and standard deviation, by level.
    Ou { mean: Vec<f64>, sd: Vec<f64> },
    /// A Wiener term of unit rate (1 rad²/s): the root's standard deviation `√D₀` and the midpoint's by level.
    Wiener { root: f64, sd: Vec<f64> },
}

impl Geometry {
    /// An OU tree for correlation time `tau` seconds, its leaf at most `leaf_max` (an exponent)
    /// and at most `LEAF_PER_TAU·τ` (a power of two). The second bound is what keeps a short
    /// term honest: a linear leaf of spacing `h` takes `≈ h/(3τ)` of the term's variance (note
    /// §4.4; off the grid of the cycle a leaf of `τ` takes 40 %), so `h ≤ 10⁻³τ` bounds it by
    /// `3.3×10⁻⁴` whatever the cadence.
    fn ou(tau: f64, leaf_max: i32) -> Self {
        Self::ou_with_leaf(tau, leaf_max.min(floor_log2(LEAF_PER_TAU * tau)))
    }

    /// An OU tree with its leaf exactly `2^leaf` seconds (the reference's own settings in tests).
    fn ou_with_leaf(tau: f64, leaf: i32) -> Self {
        let wanted = ROOT_PER_TAU * tau;
        let mut root = floor_log2(wanted);
        if pow2(root) < wanted {
            root += 1;
        }
        let leaf = leaf.min(root - 4);
        let levels = (root - leaf) as u32;
        let mut a = exp(-pow2(root) / tau);
        let (mut mean, mut sd) = (vec![0.0], vec![0.0]);
        for _ in 1..=levels {
            a = a.sqrt();
            mean.push(a / (1.0 + a * a));
            sd.push(((1.0 - a * a) / (1.0 + a * a)).sqrt());
        }
        Self { leaf, levels, kind: Kind::Ou { mean, sd } }
    }

    /// A Wiener tree with its leaf at most `leaf_max`.
    fn wiener(leaf_max: i32) -> Self {
        let levels = (WIENER_RANGE_EXPONENT - leaf_max) as u32;
        let mut sd = vec![0.0];
        for level in 1..=levels {
            // The midpoint of an interval of length ℓ = D₀/2^(level−1) has variance q·ℓ/4 = q·d/2, d = D₀/2^level.
            sd.push((pow2(WIENER_RANGE_EXPONENT - level as i32) / 2.0).sqrt());
        }
        Self { leaf: leaf_max, levels, kind: Kind::Wiener { root: pow2(WIENER_RANGE_EXPONENT / 2), sd } }
    }

    /// The leaf interval's number and the fraction of the way across it that `t` is, exactly:
    /// `⌊t/h⌋` as an integer and `t/h − ⌊t/h⌋ ∈ [0, 1)`, `h = 2^leaf`. The time's own `low` (under
    /// 2⁻³³ s, only after `add_exact`) is dropped: it moves a value by under 10⁻⁹ of a leaf.
    fn locate(&self, t: Time) -> (i128, f64) {
        let scaled = t.offset() * pow2(-self.leaf);
        let whole = scaled.floor();
        let spans = i128::from(t.span()) << (20 - self.leaf);
        (spans + whole as i128, scaled - whole)
    }
}

/// The endpoints of the interval a tree has descended to at each level, kept between calls so
/// that a run of increasing times reuses its ancestors. It changes no bit of any value: a fresh
/// [`Walk`] gives the same bits (`a_sweep_equals_a_cold_descent`).
#[derive(Clone, Debug, Default)]
struct Walk {
    index: Vec<i128>,
    left: Vec<f64>,
    right: Vec<f64>,
    ready: bool,
}

/// Where a tree's random numbers come from.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Key {
    seed: u64,
    stream: u64,
    who: u64,
}

impl Key {
    /// The standard normal value of one node.
    fn normal(self, level: u32, index: i128) -> f64 {
        gaussian(keyed(self.seed, self.stream, self.who, node(level, index)))
    }
}

impl Geometry {
    /// The tree's value at `t`, for unit variance (OU) or unit rate (Wiener), through `walk`.
    fn value(&self, key: Key, t: Time, walk: &mut Walk) -> f64 {
        let (n, s) = self.locate(t);
        let l = self.levels;
        if walk.index.len() != l as usize + 1 {
            walk.index = vec![0; l as usize + 1];
            walk.left = vec![0.0; l as usize + 1];
            walk.right = vec![0.0; l as usize + 1];
            walk.ready = false;
        }
        // The levels whose interval is the one already held: ancestors of one interval are held
        // together, so the first mismatch ends the run.
        let mut held = 0;
        if walk.ready {
            while held <= l && walk.index[held as usize] == n >> (l - held) {
                held += 1;
            }
        }
        let mut level = held;
        if held == 0 {
            let root = n >> l;
            let (left, right) = match &self.kind {
                Kind::Ou { .. } => (key.normal(0, root), key.normal(0, root + 1)),
                Kind::Wiener { root: scale, .. } => {
                    assert!((-1..=0).contains(&root), "a Wiener term holds times within ±2⁴⁰ s");
                    let z = key.normal(0, root) * scale;
                    if root == 0 { (0.0, z) } else { (z, 0.0) }
                }
            };
            walk.index[0] = root;
            (walk.left[0], walk.right[0]) = (left, right);
            level = 1;
        }
        while level <= l {
            let parent = n >> (l - level + 1);
            let (left, right) = (walk.left[level as usize - 1], walk.right[level as usize - 1]);
            let z = key.normal(level, parent);
            let mid = match &self.kind {
                Kind::Ou { mean, sd } => mean[level as usize] * (left + right) + sd[level as usize] * z,
                Kind::Wiener { sd, .. } => 0.5 * (left + right) + sd[level as usize] * z,
            };
            let (a, b) = if (n >> (l - level)) & 1 == 1 { (mid, right) } else { (left, mid) };
            walk.index[level as usize] = n >> (l - level);
            (walk.left[level as usize], walk.right[level as usize]) = (a, b);
            level += 1;
        }
        walk.ready = true;
        (1.0 - s) * walk.left[l as usize] + s * walk.right[l as usize]
    }
}

// ---------------------------------------------------------------------------------------------
// A tower's compiled noise

/// One coloured term: a tree, its scale, and where its random numbers are.
#[derive(Clone, Debug, PartialEq)]
struct Term {
    geometry: Geometry,
    /// The standard deviation (OU), radians, or `√q`, rad/√s (Wiener).
    scale: f64,
    /// The tower's own numbers and its weight `√(1 − Σ fractions)`.
    own: (Key, f64),
    /// Each group's numbers and weight `√fraction`.
    groups: Vec<(Key, f64)>,
}

/// A line: a keyed phase and a fixed frequency.
#[derive(Clone, Debug, PartialEq)]
struct Line {
    amplitude: f64,
    frequency: f64,
    /// The phase, turns in `[0, 1)`.
    phase: f64,
}

/// The state a run of calls to [`TowerNoise::phase_with`] keeps: one walk for each tree it
/// descends. Reusing it across increasing shots is a speed-up and changes no bit.
#[derive(Clone, Debug, Default)]
pub struct Sweep {
    walks: Vec<Walk>,
}

/// One tower's noise, compiled: ready to say the noise of any shot.
#[derive(Clone, Debug, PartialEq)]
pub struct TowerNoise {
    tower: u64,
    seed: u64,
    /// The white σ per shot, radians; 0 for none.
    white: f64,
    terms: Vec<Term>,
    lines: Vec<Line>,
    drift: Option<(f64, TimeFunction)>,
}

/// The design of a power law as OU terms `(τ, σ²)`: `S(f) = A·f^(−α)` between `f_low` and `f_high`
/// (note §4.3). Only the portable functions are used, so the list is the same on every platform.
fn design(amplitude_squared: f64, alpha: f64, f_low: f64, f_high: f64) -> Vec<(f64, f64)> {
    design_with(amplitude_squared, alpha, f_low, f_high, 1.5 / alpha.min(2.0 - alpha))
}

/// [`design`] with the band extended by `margin` decades each side.
fn design_with(amplitude_squared: f64, alpha: f64, f_low: f64, f_high: f64, margin: f64) -> Vec<(f64, f64)> {
    let tau_of = |f: f64| 1.0 / (std::f64::consts::TAU * f);
    let widen = exp(margin * ln(10.0));
    let (tau_min, tau_max) = (tau_of(f_high) / widen, tau_of(f_low) * widen);
    let decades = ln(tau_max / tau_min) / ln(10.0);
    let n = (decades * TERMS_PER_DECADE).ceil() as usize + 1;
    let step = ln(tau_max / tau_min) / (n - 1) as f64;
    // c = A (2π)^α sin(πα/2) ln r / 2π, with ln r = step; σᵢ² = c τᵢ^(α−1).
    let c = amplitude_squared * exp(alpha * ln(std::f64::consts::TAU)) * sin_turns(alpha / 4.0) * step
        / std::f64::consts::TAU;
    (0..n)
        .map(|i| {
            let ln_tau = ln(tau_min) + i as f64 * step;
            (exp(ln_tau), c * exp((alpha - 1.0) * ln_tau))
        })
        .collect()
}

impl Psd {
    /// The OU terms `(τ seconds, σ² rad²)` this part is, in the order the tower's noise sums them
    /// (a power law of exponent below 2: the log-spaced design of the note; a Lorentzian: its
    /// one term; a random walk and a line: none, they are not OU). The same list serves the
    /// noise's covariance `Σ τσ² e^(−|Δ|/τ)` for the likelihood, so the generator and the
    /// likelihood cannot disagree on what the noise is. Uses only portable functions, so it is
    /// the same list on every platform.
    #[must_use]
    pub fn ou_terms(&self) -> Vec<(f64, f64)> {
        match self {
            Self::Power { amplitude, exponent, f_low: Some(lo), f_high: Some(hi) } if *exponent < 2.0 => {
                design(amplitude * amplitude, *exponent, *lo, *hi)
            }
            Self::Lorentzian { sigma, tau } => vec![(*tau, sigma * sigma)],
            _ => Vec::new(),
        }
    }
}

/// The 64-bit name of a group: FNV-1a over the label's bytes (integers only, so the same everywhere).
fn group_id(label: &str) -> u64 {
    label
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, byte| (h ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3))
}

impl TowerNoise {
    /// Compiles tower `tower`'s noise from its `spec`, for a tower of cycle `cycle` seconds whose
    /// array's shortest cycle is `shortest` seconds.
    ///
    /// # Errors
    /// A range or a count out of bounds ([`MAX_NOISE_TERMS`]): a message naming the field.
    pub fn compile(tower: usize, spec: &NoiseSpec, cycle: f64, shortest: f64) -> Result<Self, String> {
        spec.validate("noise")?;
        let leaf = floor_log2(LEAF_PER_CYCLE * shortest);
        debug_assert!(leaf <= 3, "a leaf above 8 s is not made: the cycle is bounded");
        let fractions: f64 = spec.shared.iter().map(|s| s.fraction).sum();
        let own_weight = (1.0 - fractions).max(0.0).sqrt();
        let mut parts: Vec<(Geometry, f64)> = Vec::new();
        let mut lines = Vec::new();
        for (n, part) in spec.colour.iter().enumerate() {
            match part {
                Psd::Power { amplitude, exponent, f_low, f_high } => {
                    if (*exponent - 2.0).abs() == 0.0 {
                        // S = 2q/(2πf)² one-sided: q = 2π²A².
                        let q = 2.0 * std::f64::consts::PI * std::f64::consts::PI * amplitude * amplitude;
                        parts.push((Geometry::wiener(leaf), q.sqrt()));
                    } else {
                        let (lo, hi) = (f_low.unwrap_or(1.0), f_high.unwrap_or(1.0));
                        for (tau, variance) in design(amplitude * amplitude, *exponent, lo, hi) {
                            if tau * ROOT_PER_TAU * 2.0 > pow2(WIENER_RANGE_EXPONENT) {
                                return Err(format!(
                                    "noise.colour[{n}]: f_low {lo} Hz needs a time constant of {tau:.3e} s: too slow"
                                ));
                            }
                            parts.push((Geometry::ou(tau, leaf), variance.sqrt()));
                        }
                    }
                }
                Psd::Lorentzian { sigma, tau } => parts.push((Geometry::ou(*tau, leaf), *sigma)),
                Psd::Line { amplitude, frequency } => {
                    let key = keyed(spec.seed, STREAM_NOISE_LINE + ((n as u64) << 8), tower as u64, 0);
                    lines.push(Line {
                        amplitude: *amplitude,
                        frequency: *frequency,
                        phase: (key >> 11) as f64 / 9_007_199_254_740_992.0,
                    });
                }
            }
            if parts.iter().any(|(g, _)| g.levels > MAX_LEVELS as u32) {
                return Err(format!(
                    "noise.colour[{n}]: a tree of more than {MAX_LEVELS} levels (a cycle too short for the term)"
                ));
            }
            if parts.len() > MAX_NOISE_TERMS {
                return Err(format!(
                    "noise.colour: more than {MAX_NOISE_TERMS} OU terms (a narrower band, fewer parts)"
                ));
            }
        }
        let terms = parts
            .into_iter()
            .enumerate()
            .map(|(i, (geometry, scale))| {
                let own =
                    Key { seed: spec.seed, stream: STREAM_NOISE_TREE + ((i as u64) << 8), who: tower as u64 };
                let groups = spec
                    .shared
                    .iter()
                    .map(|share| {
                        let key = Key {
                            seed: share.seed,
                            stream: STREAM_NOISE_SHARED + ((i as u64) << 8),
                            who: group_id(&share.group),
                        };
                        (key, share.fraction.sqrt())
                    })
                    .collect();
                Term { geometry, scale, own: (own, own_weight), groups }
            })
            .collect();
        Ok(Self {
            tower: tower as u64,
            seed: spec.seed,
            white: spec.white.map_or(0.0, |w| w / (2.0 * cycle).sqrt()),
            terms,
            lines,
            drift: spec.drift.as_ref().map(|d| (d.scale, d.law.clone())),
        })
    }

    /// How many OU and Wiener terms the coloured noise is.
    #[must_use]
    pub fn terms(&self) -> usize {
        self.terms.len()
    }

    /// A [`Sweep`] for this tower, to reuse across increasing shots.
    #[must_use]
    pub fn sweep(&self) -> Sweep {
        Sweep { walks: vec![Walk::default(); self.terms.iter().map(|t| 1 + t.groups.len()).sum()] }
    }

    /// The noise of shot `shot` (the run's number, from 0) read out at `readout`, radians, from
    /// nothing before it: the same bits as [`Self::phase_with`] through any sweep.
    #[must_use]
    pub fn phase(&self, shot: u64, readout: Time) -> f64 {
        self.phase_with(&mut self.sweep(), shot, readout)
    }

    /// [`Self::phase`], reusing what `sweep` holds from the shots before (any shots: it checks).
    ///
    /// The sum is `((white + Σ coloured terms) + Σ lines) + drift`, in the order of the spec.
    pub fn phase_with(&self, sweep: &mut Sweep, shot: u64, readout: Time) -> f64 {
        let mut sum = if self.white == 0.0 {
            0.0
        } else {
            self.white * gaussian(keyed(self.seed, STREAM_NOISE_WHITE, self.tower, shot))
        };
        let mut walks = sweep.walks.iter_mut();
        for term in &self.terms {
            let mut value = 0.0;
            let walk = walks.next().expect("a walk for the own tree");
            if term.own.1 != 0.0 {
                value += term.own.1 * term.geometry.value(term.own.0, readout, walk);
            }
            for (key, weight) in &term.groups {
                let walk = walks.next().expect("a walk for the group's tree");
                if *weight != 0.0 {
                    value += weight * term.geometry.value(*key, readout, walk);
                }
            }
            sum += term.scale * value;
        }
        for line in &self.lines {
            sum += line.amplitude * sin_turns(turns(line.frequency, readout) + line.phase);
        }
        if let Some((scale, law)) = &self.drift {
            sum += scale * law.at_time(readout);
        }
        sum
    }
}

/// Every tower's noise: what [`crate::read::Signal::put_noise`] adds to the readings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NoiseModel {
    towers: Vec<Option<TowerNoise>>,
    /// Towers whose noise a rule changed (`array.pieces`): from each instant, in time order, the
    /// noise (none for silent) a shot read out at or after it has.
    later: BTreeMap<usize, Vec<(Time, Option<TowerNoise>)>>,
}

impl NoiseModel {
    /// Compiles the noise of every tower of `spec`: a tower's own [`NoiseSpec`], or the array's
    /// default where it has none.
    ///
    /// # Errors
    /// A bad spec, members of one group that disagree on their `colour` or `seed`, or too many groups.
    pub fn compile(spec: &SceneSpec) -> Result<Self, String> {
        let array = &spec.array;
        if let Some(n) = array.tower_noise.keys().find(|&&n| n >= array.towers.len()) {
            return Err(format!(
                "array.tower_noise.{n}: there is no tower {n} (the array has {})",
                array.towers.len()
            ));
        }
        let mut groups: BTreeMap<&str, (&[Psd], u64, usize)> = BTreeMap::new();
        let mut towers = Vec::with_capacity(array.towers.len());
        let mut later: BTreeMap<usize, Vec<(Time, Option<TowerNoise>)>> = BTreeMap::new();
        for n in 0..array.towers.len() {
            let (noise, at) = match array.tower_noise.get(&n) {
                Some(own) => (Some(own), format!("array.tower_noise.{n}")),
                None => match array.noise.as_ref() {
                    Some(default) => (Some(default), "array.noise".to_owned()),
                    None => (None, String::new()),
                },
            };
            towers.push(match noise {
                Some(noise) => Self::one(array, n, noise, &at, &mut groups)?,
                None => None,
            });
        }
        // What a rule's `Noise` action wrote (TASK-S29-06): from its instant on a tower has this noise.
        for n in 0..array.towers.len() {
            for (k, piece) in array.noise_pieces(n).iter().enumerate() {
                let at = format!("array.pieces.towers.{n}.noise[{k}].noise");
                let made = Self::one(array, n, &piece.noise, &at, &mut groups)?;
                later.entry(n).or_default().push((piece.at, made));
            }
        }
        Ok(Self { towers, later })
    }

    /// One tower's noise from one spec: `None` for a silent one; the spec checked, its groups agreed on
    /// with the others', and compiled.
    fn one<'a>(
        array: &crate::spec::ArraySpec,
        n: usize,
        noise: &'a NoiseSpec,
        at: &str,
        groups: &mut BTreeMap<&'a str, (&'a [Psd], u64, usize)>,
    ) -> Result<Option<TowerNoise>, String> {
        if noise.is_silent() && noise.shared.is_empty() {
            return Ok(None);
        }
        noise.validate(at)?;
        for share in &noise.shared {
            match groups.get(share.group.as_str()) {
                None => {
                    groups.insert(&share.group, (&noise.colour, share.seed, n));
                }
                Some((colour, seed, first)) => {
                    if *colour != noise.colour.as_slice() {
                        return Err(format!(
                            "{at}.shared: group {:?} has the `colour` of tower {first} and this tower's differs: members must list the same terms",
                            share.group
                        ));
                    }
                    if *seed != share.seed {
                        return Err(format!(
                            "{at}.shared: group {:?} has seed {seed} in tower {first} and {} here: members share one seed",
                            share.group, share.seed
                        ));
                    }
                }
            }
        }
        if groups.len() > MAX_NOISE_GROUPS {
            return Err(format!("{at}.shared: more than {MAX_NOISE_GROUPS} groups in the scene"));
        }
        let instrument = array.instrument_of(n);
        let shortest = array.schedule.shortest_cycle(instrument.cycle);
        Ok(Some(
            TowerNoise::compile(n, noise, instrument.cycle, shortest)
                .map_err(|e| format!("array.towers[{n}].{e}"))?,
        ))
    }

    /// Whether no tower has any noise, from the start or after a rule.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.towers.iter().all(Option::is_none)
            && self.later.values().all(|v| v.iter().all(|p| p.1.is_none()))
    }

    /// How many pieces of noise a rule left tower `tower` (from 0): 0 for a tower whose noise never
    /// changes. The noise of a shot read out at `readout` is [`Self::tower_at`].
    #[must_use]
    pub fn pieces(&self, tower: usize) -> usize {
        self.later.get(&tower).map_or(0, Vec::len)
    }

    /// The noise of tower `tower` for a shot read out at `readout`: the last piece at or before it,
    /// else the tower's own ([`Self::tower`]). Returns the piece's number (0 for the tower's own, `n` for
    /// the `n`th piece) with it, so that a caller can keep one [`Sweep`] for each.
    #[must_use]
    pub fn tower_at(&self, tower: usize, readout: Time) -> (usize, Option<&TowerNoise>) {
        match self.later.get(&tower) {
            Some(pieces) => {
                let n = pieces.partition_point(|(at, _)| *at <= readout);
                match n.checked_sub(1) {
                    Some(last) => (n, pieces[last].1.as_ref()),
                    None => (0, self.tower(tower)),
                }
            }
            None => (0, self.tower(tower)),
        }
    }

    /// Tower `tower`'s noise (from 0), or `None` for a tower with none.
    #[must_use]
    pub fn tower(&self, tower: usize) -> Option<&TowerNoise> {
        self.towers.get(tower).and_then(Option::as_ref)
    }

    /// This model with tower `tower`'s noise replaced (or removed): the hook S29's `Noise`
    /// action uses once events exist. Every other tower keeps its noise, bit for bit.
    #[must_use]
    pub fn with_tower(mut self, tower: usize, noise: Option<TowerNoise>) -> Self {
        if tower >= self.towers.len() {
            self.towers.resize(tower + 1, None);
        }
        self.towers[tower] = noise;
        self
    }

    /// The noise of shot `shot` of tower `tower` read out at `readout`, radians; 0 for a tower
    /// with none.
    #[must_use]
    pub fn phase(&self, tower: usize, shot: u64, readout: Time) -> f64 {
        self.tower_at(tower, readout).1.map_or(0.0, |noise| noise.phase(shot, readout))
    }
}

/// Takes every tower's noise (and the array's default) out of `spec`: the scene as the signal
/// model sees it, whose phases are matter alone. A fit's model and its Jacobian are made from
/// a scene stripped so; the noise is the data's and the covariance's, never the model's.
pub fn strip(spec: &mut SceneSpec) {
    spec.array.noise = None;
    spec.array.tower_noise.clear();
}

/// Checks that the scene's noise compiles: what [`SceneSpec::validate`] calls.
///
/// # Errors
/// As [`NoiseModel::compile`].
pub(crate) fn check(spec: &SceneSpec) -> Result<(), String> {
    NoiseModel::compile(spec).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FNV-1a over the little-endian bytes of words: the digest the research note's independent
    /// Rust program (`docs/research/s11-keyed-noise/lab.rs`) prints.
    fn fnv(words: impl IntoIterator<Item = u64>) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for w in words {
            for i in 0..8 {
                h ^= (w >> (8 * i)) & 0xff;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    /// The reference's three tree sequences, as times: `lab.rs digests()`.
    fn sequences(geometry: &[Geometry; 3]) -> [u64; 3] {
        let ou = |g: &Geometry, key: Key, at: &dyn Fn(u64) -> f64, n: u64| {
            let mut walk = Walk::default();
            fnv((0..n).map(|k| g.value(key, Time::from_seconds(at(k)), &mut walk).to_bits()))
        };
        let jitter = |k: u64| 0.1 * ((keyed(9, 1, 0, k) >> 11) as f64 / 9_007_199_254_740_992.0 - 0.5);
        [
            ou(
                &geometry[0],
                Key { seed: 2026, stream: STREAM_NOISE_TREE + (1 << 8), who: 7 },
                &|k| 1.0e5 + 1.46 * k as f64 + jitter(k),
                20_000,
            ),
            ou(
                &geometry[1],
                Key { seed: 2026, stream: STREAM_NOISE_TREE + (2 << 8), who: 7 },
                &|k| 9.15e8 + 1.46 * k as f64,
                2_000,
            ),
            ou(
                &geometry[2],
                Key { seed: 2026, stream: STREAM_NOISE_TREE + (3 << 8), who: 7 },
                &|k| 9.15e8 + 1.46 * k as f64,
                2_000,
            ),
        ]
    }

    /// Criterion (written before measuring): the three tree sequences of the research note's
    /// independent program (OU at τ = 3 s near 10⁵ s with jittered times; OU at τ = 10⁵ s at
    /// year 29; a Wiener term at year 29) have the same FNV digests as `lab.rs` prints, bit for
    /// bit: the first the reference's own digest, the other two from the same program run with
    /// σ = 1 and q = 1 (this module scales a tree at the end, the program inside it; the two
    /// agree to rounding for other σ, and exactly at one). Control: a tree one level shallower,
    /// and a tree whose midpoint takes none of its parent (mean coefficient 0), have other digests.
    #[test]
    fn the_trees_are_the_references_bits() {
        let geometry =
            [Geometry::ou_with_leaf(3.0, -8), Geometry::ou_with_leaf(1.0e5, 7), Geometry::wiener(-10)];
        assert_eq!(geometry[0].levels, 14);
        assert_eq!(geometry[1].levels, 14);
        assert_eq!(geometry[2].levels, 50);
        assert_eq!(
            sequences(&geometry),
            [0x4ada_6b4f_3317_d011, 0x25b1_591b_d09d_9955, 0xc02f_84e6_d590_985e]
        );
        let shallow =
            [Geometry::ou_with_leaf(3.0, -7), Geometry::ou_with_leaf(1.0e5, 8), Geometry::wiener(-9)];
        let mut flat = geometry.clone();
        for g in &mut flat {
            if let Kind::Ou { mean, .. } = &mut g.kind {
                mean.iter_mut().for_each(|m| *m = 0.0);
            } else if let Kind::Wiener { sd, .. } = &mut g.kind {
                sd.iter_mut().for_each(|m| *m *= 1.5);
            }
        }
        for control in [shallow, flat] {
            let got = sequences(&control);
            assert!(
                got.iter()
                    .zip([0x4ada_6b4f_3317_d011u64, 0x25b1_591b_d09d_9955, 0xc02f_84e6_d590_985e])
                    .all(|(a, b)| *a != b),
                "{got:x?}"
            );
        }
    }

    /// Criterion: a sweep with its ancestor cache gives the bits of a cold descent for every
    /// access order: increasing, decreasing, shuffled, and a restart in the middle, on an OU tree
    /// and on a Wiener tree. Control: a cache that is not checked against the interval (skipping
    /// the comparison) would reuse a stale interval; here, two walks on different keys must not
    /// share values (a walk is per tree).
    #[test]
    fn a_sweep_equals_a_cold_descent() {
        for g in [Geometry::ou(3.0, -9), Geometry::wiener(-9)] {
            let key = Key { seed: 5, stream: STREAM_NOISE_TREE, who: 1 };
            let times: Vec<Time> = (0..600)
                .map(|k: u64| {
                    Time::from_seconds(
                        12.0 + 0.731 * k as f64 + 0.3 * ((keyed(1, 1, 0, k) >> 11) as f64 / 9.0e15),
                    )
                })
                .collect();
            let cold: Vec<u64> =
                times.iter().map(|&t| g.value(key, t, &mut Walk::default()).to_bits()).collect();
            let mut order: Vec<usize> = (0..times.len()).collect();
            let routes: [Vec<usize>; 3] = [order.clone(), order.iter().rev().copied().collect(), {
                order.sort_by_key(|&k| keyed(3, 3, 3, k as u64));
                order.clone()
            }];
            for route in routes {
                let mut walk = Walk::default();
                for &k in &route {
                    assert_eq!(g.value(key, times[k], &mut walk).to_bits(), cold[k], "shot {k}");
                }
            }
            let other = Key { who: 2, ..key };
            let mut walk = Walk::default();
            let a = g.value(key, times[10], &mut walk);
            // The same walk handed to another key must be told apart by the caller (one walk a tree).
            assert_ne!(
                g.value(other, times[10], &mut Walk::default()).to_bits(),
                a.to_bits(),
                "control: keys differ"
            );
        }
    }

    /// Criterion: the leaf index and fraction are exact integers: at any time `span·2²⁰ + offset`
    /// the index times the leaf plus the fraction times the leaf is that time, in exact 128-bit
    /// arithmetic (offsets that are multiples of 2⁻³⁰), up to 10¹² s where `f64` seconds are not
    /// exact; and where `f64` seconds are exact (below 2³³ s) the route through `from_seconds` agrees.
    #[test]
    fn the_leaf_of_a_time_is_exact() {
        let g = Geometry::ou(3.0, -9);
        for span in [0i64, 1, 872, 953_674, -3, -953_674] {
            for offset in [0.0, 0.5, 1234.125, 1_048_575.999_999_999] {
                let offset = (offset * 2f64.powi(30)).floor() / 2f64.powi(30);
                let t = Time::new(span, offset);
                let (n, s) = g.locate(t);
                assert!((0.0..1.0).contains(&s), "fraction {s}");
                // In units of 2⁻³⁰ s: n·h + s·h against the time.
                let unit = |x: f64| (x * 2f64.powi(30)) as i128;
                let exact = i128::from(span) * (1 << 50) + unit(offset);
                let h = 1i128 << 21; // 2⁻⁹ s in 2⁻³⁰ s
                assert_eq!(n * h + unit(s / 512.0), exact, "span {span} offset {offset}");
            }
        }
        for seconds in [0.0, 0.3, 17.25, 1.0e5, 3.0e6, 9.15e8, 4.0e9] {
            let by_time = g.locate(Time::from_seconds(seconds));
            let by_seconds = ((seconds * 512.0).floor() as i128, seconds * 512.0 - (seconds * 512.0).floor());
            assert_eq!(by_time, by_seconds, "seconds {seconds}");
        }
    }

    /// Criterion (T4): the tree is the OU process. For 4000 seeds, at six places (a root
    /// boundary; first-level and mid-level midpoints; a leaf boundary; a generic time; year 29)
    /// and twelve lags from 0.1τ to 8τ, the mean of `x(t)·x(t + lag)` is `e^(−lag/τ)` within 4
    /// standard errors, `√((1 + ρ²)/n)` of Gaussians. Control: a tree whose midpoints ignore their
    /// parents fails by more than 8 σ somewhere, and so does the true tree against a τ 20 % off.
    #[test]
    fn the_tree_is_the_ou_process() {
        let tau = 20.0;
        // D₀ = 2⁹ = 512 s for τ = 20 s (16τ = 320): 512 is a root boundary, 256 a first-level
        // midpoint, 128 a second-level one; then a leaf boundary, a generic time and year 29.
        let places = [512.0 - 0.01, 256.0, 128.0, 1.0 + 3.0 * 2.0f64.powi(-9), 1234.5678, 9.15e8];
        let lags: Vec<f64> = (0..12).map(|i| 0.1 * tau * 80.0f64.powf(f64::from(i) / 11.0)).collect();
        let good = Geometry::ou(tau, -9);
        let mut broken = good.clone();
        if let Kind::Ou { mean, .. } = &mut broken.kind {
            mean.iter_mut().for_each(|m| *m = 0.0);
        }
        let worst = |g: &Geometry, claimed_tau: f64| {
            let n = 4000u64;
            let mut worst = 0.0f64;
            for &place in &places {
                for &lag in &lags {
                    let rho = (-lag / claimed_tau).exp();
                    let mean = (0..n)
                        .map(|seed| {
                            let key = Key { seed, stream: STREAM_NOISE_TREE, who: 0 };
                            let (mut w1, mut w2) = (Walk::default(), Walk::default());
                            g.value(key, Time::from_seconds(place), &mut w1)
                                * g.value(key, Time::from_seconds(place + lag), &mut w2)
                        })
                        .sum::<f64>()
                        / n as f64;
                    let z = (mean - rho) / ((1.0 + rho * rho) / n as f64).sqrt();
                    worst = worst.max(z.abs());
                }
            }
            worst
        };
        let ours = worst(&good, tau);
        assert!(ours < 4.0, "the tree against the OU covariance: worst |z| = {ours}");
        let jump = worst(&broken, tau);
        assert!(jump > 8.0, "control: midpoints that ignore their parents are caught: worst |z| = {jump}");
        let off = worst(&good, tau * 1.2);
        assert!(off > 4.0, "control: a τ 20 % off is caught: worst |z| = {off}");
    }

    /// Criterion (C6 of the note), written first: the term list's continuous spectrum
    /// `Σ 4σ²τ/(1 + (2πfτ)²)` follows `A f^(−α)` within 0.3 dB over the whole band, for exponents
    /// 0.5, 1 and 1.5 over 1e-3…0.2 Hz (the note measured 0.15 dB at a margin of 1 decade and 0.07
    /// at 1.5, where the design sits); the terms number at most 64. Control: the same design
    /// with no margin is off by more than 1 dB at an edge, so the margin is what holds the band.
    #[test]
    fn the_term_list_is_the_power_law_in_its_band() {
        let (lo, hi, a) = (1.0e-3f64, 0.2f64, 1.0e-4f64);
        let deviation = |terms: &[(f64, f64)], alpha: f64| {
            (0..400)
                .map(|i| {
                    let f = lo * (hi / lo).powf(f64::from(i) / 399.0);
                    let s: f64 = terms
                        .iter()
                        .map(|&(tau, var)| {
                            4.0 * var * tau / (1.0 + (std::f64::consts::TAU * f * tau).powi(2))
                        })
                        .sum();
                    (10.0 * (s / (a * a * f.powf(-alpha))).log10()).abs()
                })
                .fold(0.0, f64::max)
        };
        for alpha in [0.2, 0.5, 1.0, 1.5, 1.8] {
            let terms = design(a * a, alpha, lo, hi);
            assert!(terms.len() <= MAX_NOISE_TERMS, "alpha {alpha}: {} terms", terms.len());
            let worst = deviation(&terms, alpha);
            println!("alpha {alpha}: {} terms, worst deviation {worst:.3} dB", terms.len());
            assert!(worst <= 0.3, "alpha {alpha}: {worst} dB");
            let bare = deviation(&design_with(a * a, alpha, lo, hi, 0.0), alpha);
            assert!(bare > 1.0, "control: no margin, alpha {alpha}: {bare} dB");
        }
    }
}
