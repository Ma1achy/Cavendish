//! A tanker's slosh as a spring-attached live body (TASK-S6-27; `docs/research/vehicles.md` §4.5,
//! §2.3 and task L3).
//!
//! ## What this is for
//! A car's fuel slosh is an AUDIT effect (47 µrad at 5 m); a **part-filled tanker's** is not: 16 mrad
//! at 5 m per 10 cm of liquid shift (§0 and §5). The liquid does not move rigidly with the lorry:
//! its first mode is a pendulum. This module turns a tank's size and fill into that pendulum:
//! [`Slosh::cylindrical`] (Abramson's equivalent pendulum, the note's §4.5) and
//! [`rectangular_omega`] (the first-mode frequency of a rectangular tank), and
//! [`Slosh::live`] gives the sloshing mass as a [`Live`] body on a spring, which is how S29's live
//! motion integrates it.
//!
//! ## The model, and what it leaves out
//! Small amplitude and one mode: `l = (R/1.84)·coth(1.84 h/R)`, `m = m_F·(R/(2.2 h))·tanh(1.84 h/R)`,
//! `ω² = g/l`, with `R` the tank's radius, `h` the liquid's depth and `m_F` the liquid's mass; the
//! rest of the liquid, `m_F − m`, is rigid with the tank (UMTRI: a circular tank's liquid acts as if
//! its mass sat at the tank centre). The pendulum's horizontal motion is the spring's:
//! `k = m ω²`, so the live body's period is `2π/ω` exactly for the linear law. **Limits, stated:**
//! Abramson's formula is for a tank with a vertical axis; a lying tanker's free surface is a
//! different problem, and the note carries the formula as a first estimate, **not verified against
//! a tanker**. Damping, the second mode, rotation of the surface and the transient (about twice the
//! steady amplitude, UMTRI) are not modelled. The spring is anchored to a point at rest: a tanker
//! under way anchors it to the tank's own live body (`SpringEnd::Body`), which is the population's
//! wiring (TASK-S6-01). `tanh` and `coth` are the platform's, so the numbers are within the
//! platform's rounding (the 3 % bar of L3 does not see it) and not bit-reproducible across machines.
//!
//! ## Frames and units
//! Metres, kilograms, seconds, radians per second; standard gravity [`super::attitude::STANDARD_GRAVITY`].
//! The slosh is along x of the world frame the anchor is given in.

use crate::live::{Law, Live, LiveState, Spring, SpringEnd};
use cav_core::time::Time;

/// A refused tank, in words.
#[derive(Clone, Debug, PartialEq)]
pub struct SloshError(pub String);

impl std::fmt::Display for SloshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SloshError {}

/// The equivalent pendulum of a cylindrical tank's liquid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slosh {
    /// The sloshing mass, kilograms.
    pub mass: f64,
    /// The mass that moves with the tank, kilograms: the liquid's less [`Self::mass`].
    pub rigid: f64,
    /// The pendulum's length, metres.
    pub length: f64,
    /// The first mode's angular frequency, rad/s: `√(g / length)`.
    pub omega: f64,
}

fn positive(what: &str, v: f64) -> Result<(), SloshError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(SloshError(format!("{what} must be a positive number, not {v}")))
    }
}

/// The first-mode angular frequency of a rectangular tank of `length` along the motion with the
/// liquid `depth` deep, rad/s: `ω² = (π g / L)·tanh(π h / L)` (the note's §4.5, from memory,
/// unverified).
///
/// # Errors
/// A [`SloshError`] for a size or gravity that is not a positive number.
pub fn rectangular_omega(length: f64, depth: f64, gravity: f64) -> Result<f64, SloshError> {
    positive("the tank's length", length)?;
    positive("the liquid's depth", depth)?;
    positive("gravity", gravity)?;
    let pi = std::f64::consts::PI;
    Ok((pi * gravity / length * (pi * depth / length).tanh()).sqrt())
}

impl Slosh {
    /// The pendulum of a cylindrical tank of `radius` holding `liquid_mass` of liquid `depth` deep
    /// under `gravity`.
    ///
    /// # Errors
    /// A [`SloshError`] for a size, mass or gravity that is not a positive number.
    pub fn cylindrical(radius: f64, depth: f64, liquid_mass: f64, gravity: f64) -> Result<Self, SloshError> {
        positive("the tank's radius", radius)?;
        positive("the liquid's depth", depth)?;
        positive("the liquid's mass", liquid_mass)?;
        positive("gravity", gravity)?;
        let x = 1.84 * depth / radius;
        let length = radius / 1.84 / x.tanh();
        let mass = liquid_mass * (radius / (2.2 * depth)) * x.tanh();
        Ok(Self { mass, rigid: liquid_mass - mass, length, omega: (gravity / length).sqrt() })
    }

    /// The period, seconds: `2π/ω`.
    #[must_use]
    pub fn period(&self) -> f64 {
        std::f64::consts::TAU / self.omega
    }

    /// The spring that makes the horizontal motion of the sloshing mass the pendulum's, N/m:
    /// `m ω²`.
    #[must_use]
    pub fn stiffness(&self) -> f64 {
        self.mass * self.omega * self.omega
    }

    /// The sloshing mass as a live body released at `at` from `displacement` metres along x of
    /// `anchor` (the tank's centre), on its spring, with no gravity of its own (the spring is the
    /// pendulum's restoring force).
    #[must_use]
    pub fn live(&self, at: Time, anchor: [f64; 3], displacement: f64) -> Live {
        let law = Law {
            gravity: false,
            springs: vec![Spring {
                to: SpringEnd::Point { position: anchor },
                stiffness: self.stiffness(),
                rest: 0.0,
                damping: 0.0,
            }],
            ..Law::default()
        };
        Live {
            at,
            state: LiveState::at_rest([anchor[0] + displacement, anchor[1], anchor[2]]),
            law,
            step: 1.0 / 1024.0,
        }
    }
}

#[cfg(test)]
mod tests;
