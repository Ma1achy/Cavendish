//! The laws a dataset varies a value by, and the keyed numbers they are drawn from
//! (TASK-S11-13, `docs/slices/S11.md` §2 "The dataset spec").
//!
//! A law is data: `Fixed`, `Uniform`, `LogUniform`, `Normal` (truncated to its bounds),
//! `IntUniform` and `Choice`. A draw has no state. It is a function of
//! `(scene seed, path index, draw number)` through [`cav_core::cadence::keyed`], so the value a
//! scene k gets for a path does not depend on how many scenes there are, on the order they are
//! made in, or on how many threads make them (S6's N1 rule).
//!
//! Units: a law's numbers are in the unit of the path it is on (the schema says which); a draw is
//! a JSON value ready for [`cav_sim::paths::set`].

use cav_core::cadence::unit;
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value};

use crate::portable::{exp, ln};
use crate::spec::{MAX_CHOICES, STREAM_DATASET_VARY};

/// The most draws a truncated normal makes before it is called unsatisfiable: its interval holds
/// so little of the bell that 10⁴ keyed draws (each a Box–Muller pair) never landed in it.
pub const MAX_REJECTIONS: u64 = 10_000;

/// How many standard deviations out a truncated normal's whole interval may lie.
pub const MAX_TAIL_SD: f64 = 8.0;

/// One literal a `Fixed` or a `Choice` gives to a path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Literal {
    /// A whole number (a count, an index, a seed): written to the scene as a JSON integer.
    Int(i64),
    /// A real number, in the path's unit.
    Number(f64),
    /// Text: a variant of an enum, a label.
    Text(String),
    /// A flag.
    Flag(bool),
}

impl Literal {
    /// The literal as the JSON value a scene holds.
    ///
    /// # Errors
    /// [`LawError::NotFinite`] for a NaN or an infinity.
    pub fn to_json(&self) -> Result<Value, LawError> {
        Ok(match self {
            Self::Int(i) => Value::Number((*i).into()),
            Self::Number(x) => Value::Number(Number::from_f64(*x).ok_or(LawError::NotFinite)?),
            Self::Text(t) => Value::String(t.clone()),
            Self::Flag(b) => Value::Bool(*b),
        })
    }
}

/// How the value at a path is drawn for each scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Law {
    /// The same value every scene (a path held, or a seed fixed so that a `Vary` stops the
    /// default of drawing it from the scene's seed).
    Fixed(Literal),
    /// Uniform on `[low, high)`.
    Uniform {
        /// The least value.
        low: f64,
        /// The bound it stays under.
        high: f64,
    },
    /// Log-uniform on `[low, high]`: the logarithm is uniform. Both bounds above 0.
    LogUniform {
        /// The least value, above 0.
        low: f64,
        /// The greatest value.
        high: f64,
    },
    /// Normal, **truncated** to `[low, high]`: a draw that falls outside is discarded and the next
    /// keyed draw of the same path is taken (so the law has no pile-up at its bounds).
    Normal {
        /// The mean of the bell before it is truncated.
        mean: f64,
        /// Its standard deviation, above 0.
        sd: f64,
        /// The least value kept.
        low: f64,
        /// The greatest value kept.
        high: f64,
    },
    /// A whole number, uniform over `low..=high` (both ends are drawn).
    IntUniform {
        /// The least value.
        low: i64,
        /// The greatest value.
        high: i64,
    },
    /// One of the values, each with its weight (equal when `weights` is absent).
    Choice {
        /// The values to choose from, 1 to [`MAX_CHOICES`].
        values: Vec<Literal>,
        /// The weights, one for each value, none negative and not all zero; or absent.
        weights: Option<Vec<f64>>,
    },
}

/// Why a law cannot be drawn from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LawError {
    /// A number that is NaN or infinite.
    NotFinite,
    /// A bound that is not a bound (`low` not under `high`, a log-uniform from 0 or below, an sd
    /// that is not above 0).
    BadBounds(String),
    /// A choice with no values, too many, or weights that do not fit them.
    BadChoice(String),
    /// A truncated normal whose interval holds none of its draws in [`MAX_REJECTIONS`].
    Unsatisfiable,
}

impl std::fmt::Display for LawError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFinite => f.write_str("a law's number is not finite"),
            Self::BadBounds(why) | Self::BadChoice(why) => f.write_str(why),
            Self::Unsatisfiable => write!(
                f,
                "a normal law's interval holds none of {MAX_REJECTIONS} draws: it is too far out in the tail"
            ),
        }
    }
}

impl Law {
    /// The law's own parameters, checked.
    ///
    /// # Errors
    /// [`LawError`] for the first thing wrong.
    pub fn check(&self) -> Result<(), LawError> {
        let finite = |xs: &[f64]| xs.iter().all(|x| x.is_finite()).then_some(()).ok_or(LawError::NotFinite);
        match self {
            Self::Fixed(l) => l.to_json().map(|_| ()),
            Self::Uniform { low, high } => {
                finite(&[*low, *high])?;
                if low < high {
                    Ok(())
                } else {
                    Err(LawError::BadBounds(format!("a uniform law needs low {low} under high {high}")))
                }
            }
            Self::LogUniform { low, high } => {
                finite(&[*low, *high])?;
                if *low > 0.0 && low <= high {
                    Ok(())
                } else {
                    Err(LawError::BadBounds(format!(
                        "a log-uniform law needs 0 under low {low}, and low not over high {high}"
                    )))
                }
            }
            Self::Normal { mean, sd, low, high } => {
                finite(&[*mean, *sd, *low, *high])?;
                if *sd > 0.0 && low < high {
                    // An interval more than 8 sd out holds about 1e-15 of the bell: 10⁴ rejections
                    // per scene would never land. Refused when the spec is checked, not per scene.
                    if (low - mean) / sd > MAX_TAIL_SD || (mean - high) / sd > MAX_TAIL_SD {
                        return Err(LawError::BadBounds(format!(
                            "a normal law's interval [{low}, {high}] is more than {MAX_TAIL_SD} sd from its mean {mean}"
                        )));
                    }
                    Ok(())
                } else {
                    Err(LawError::BadBounds(format!(
                        "a normal law needs sd {sd} above 0 and low {low} under high {high}"
                    )))
                }
            }
            Self::IntUniform { low, high } => {
                if low <= high {
                    Ok(())
                } else {
                    Err(LawError::BadBounds(format!("an integer law needs low {low} not over high {high}")))
                }
            }
            Self::Choice { values, weights } => {
                if values.is_empty() || values.len() > MAX_CHOICES {
                    return Err(LawError::BadChoice(format!(
                        "a choice holds 1 to {MAX_CHOICES} values, not {}",
                        values.len()
                    )));
                }
                for v in values {
                    v.to_json()?;
                }
                if let Some(w) = weights {
                    let sum: f64 = w.iter().sum();
                    if w.len() != values.len()
                        || w.iter().any(|x| !x.is_finite() || *x < 0.0)
                        || sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
                    {
                        return Err(LawError::BadChoice(format!(
                            "{} weight(s) for {} value(s): one each, none negative, not all zero",
                            w.len(),
                            values.len()
                        )));
                    }
                }
                Ok(())
            }
        }
    }

    /// The `draw`th value of path number `path` for the scene with seed `seed`: keyed, so the same
    /// whenever and wherever it is asked. `draw` is 0 unless the law rejects (a truncated normal
    /// counts its attempts in its own keys and ignores `draw`'s value beyond the first).
    ///
    /// # Errors
    /// [`LawError`] when the law is not drawable ([`Self::check`]) or a normal never lands.
    pub fn draw(&self, seed: u64, path: u64) -> Result<Value, LawError> {
        self.check()?;
        let u = |n: u64| unit(seed, STREAM_DATASET_VARY, path, n);
        let real = |x: f64| Number::from_f64(x).map(Value::Number).ok_or(LawError::NotFinite);
        match self {
            Self::Fixed(l) => l.to_json(),
            Self::Uniform { low, high } => real((low + u(0) * (high - low)).clamp(*low, high.next_down())),
            Self::LogUniform { low, high } => {
                let (a, b) = (ln(*low), ln(*high));
                let x = exp(a + u(0) * (b - a));
                real(x.clamp(*low, *high))
            }
            Self::Normal { mean, sd, low, high } => {
                for attempt in 0..MAX_REJECTIONS {
                    // Box–Muller on two keyed numbers; `1 - u` keeps the logarithm finite.
                    let (a, b) = (1.0 - u(2 * attempt), u(2 * attempt + 1));
                    let radius = (-2.0 * ln(a)).sqrt();
                    let (_, cos) = cav_core::trig::sin_cos_turns(b);
                    let x = mean + sd * radius * cos;
                    if (*low..=*high).contains(&x) {
                        return real(x);
                    }
                }
                Err(LawError::Unsatisfiable)
            }
            Self::IntUniform { low, high } => {
                let count = (i128::from(*high) - i128::from(*low) + 1) as f64;
                let pick = ((u(0) * count) as i128).min(i128::from(*high) - i128::from(*low));
                Ok(Value::Number(i64::try_from(i128::from(*low) + pick).expect("within the bounds").into()))
            }
            Self::Choice { values, weights } => {
                let at = match weights {
                    None => ((u(0) * values.len() as f64) as usize).min(values.len() - 1),
                    Some(w) => {
                        let target = u(0) * w.iter().sum::<f64>();
                        let mut cumulative = 0.0;
                        // The last value with weight is the fall-through for rounding.
                        let mut last = 0;
                        let mut found = None;
                        for (n, weight) in w.iter().enumerate() {
                            if *weight > 0.0 {
                                last = n;
                            }
                            cumulative += weight;
                            if found.is_none() && target < cumulative && *weight > 0.0 {
                                found = Some(n);
                            }
                        }
                        found.unwrap_or(last)
                    }
                };
                values[at].to_json()
            }
        }
    }
}
