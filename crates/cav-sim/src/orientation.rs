//! How a body is turned: closed forms in time, as plain data (TASK-S6-09; `docs/slices/S6.md` §2).
//!
//! A body's pose is where it is ([`crate::Motion`]) and how it is turned ([`Orientation`]). The
//! orientation is a unit quaternion, a function of `t` alone, written in the scene file as an
//! axis and angles in **degrees**, frequencies in hertz (people type those; the quaternion is
//! formed once, here). A body with no orientation is not turned, and the read takes the code it
//! always had.
//!
//! - [`Orientation::Fixed`]: turned by an angle about an axis, for good.
//! - [`Orientation::Spin`]: turning about an axis at a steady rate: a rotor, a fan, a centrifuge.
//!   With a `pivot` the body turns about a point other than its centre, which moves the centre
//!   (an offset rotor).
//! - [`Orientation::WindSpin`]: a rotor or windmill turning about `axis` at
//!   `ω = tip_speed_ratio · v_wind / radius` coupled to the scene wind field.
//! - [`Orientation::Precession`]: z–x–z Euler angles, the first (`φ`) and last (`ψ`) steady and the
//!   middle (`θ`) a tilt that may nod: a gyroscope, a wobbling top.
//! - [`Orientation::FreeTop`]: the torque-free symmetric top, whose regular precession is exact in
//!   closed form. (The asymmetric top has no closed form without elliptic functions and goes to
//!   S29's live motion.)
//!
//! Frames: the axes are in the world's frame (x east, y north, z up); the body's own axes are the
//! world's at `t = 0` for an orientation whose angles start at zero. `pivot` is in the body's
//! frame, metres from its centre. Times are seconds on the scene's clock.
//!
//! Every angle is carried in turns and reduced exactly from the instant ([`cav_core::time::turns`]),
//! then turned into a quaternion through the portable trig ([`cav_core::trig`]): the same bits at
//! any time of any run, on every platform (`docs/slices/S29.md` §2). A degree is turned into turns
//! once, by `/ 360`.

use cav_core::time::{Time, turns};
use cav_core::trig::{cos_turns, sin_turns};
use cav_core::{Pose, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// How a body is turned as a function of time. Axes are `[x, y, z]` unit vectors in the world's
/// frame; angles are degrees, frequencies hertz, times seconds on the scene's clock.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Orientation {
    /// Turned by `angle` about `axis`, for good.
    Fixed {
        /// The axis of the turn: a unit vector in the world's frame.
        #[schemars(extend("x-unit" = "1"))]
        axis: [f64; 3],
        /// The turn, degrees, right-handed about `axis`.
        #[schemars(range(min = -3.6e5, max = 3.6e5))]
        #[schemars(extend("x-unit" = "°"))]
        angle: f64,
    },
    /// Turning about `axis` at a steady rate: the turn at time `t` is
    /// `2π·frequency·t + phase` about `axis`.
    Spin {
        /// The axis: a unit vector in the world's frame.
        #[schemars(extend("x-unit" = "1"))]
        axis: [f64; 3],
        /// Turns per second, hertz.
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        frequency: f64,
        /// The turn at `t = 0`, degrees.
        #[schemars(range(min = -3.6e5, max = 3.6e5))]
        #[schemars(extend("x-unit" = "°"))]
        phase: f64,
        /// The point the body turns about, in the body's frame, metres from its centre: zero (the
        /// default) turns it about its centre. The body's motion is then where this point is, and
        /// the centre goes round it.
        #[serde(default)]
        #[schemars(extend("x-unit" = "m"))]
        pivot: [f64; 3],
    },
    /// Wind-driven rotor turning about `axis` at angular speed
    /// `ω = tip_speed_ratio · |v_wind · axis| / radius` (`rad/s`), with `frequency = ω / (2π)`:
    /// a windmill or turbine rotor coupled to the scene's wind field (or an explicit `wind_speed`
    /// in `m/s` when given).
    WindSpin {
        /// The rotor axis: a unit vector in the world's frame.
        #[schemars(extend("x-unit" = "1"))]
        axis: [f64; 3],
        /// Rotor radius `R`, metres (above 0, at most 1000).
        #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        radius: f64,
        /// Tip-speed ratio `λ = ω R / v_wind`, dimensionless (`0` to `100`).
        #[schemars(range(min = 0.0, max = 100.0))]
        #[schemars(extend("x-unit" = "1"))]
        tip_speed_ratio: f64,
        /// Effective wind speed `v_wind` along `axis`, metres per second (`0` to `200`). When
        /// absent (`None`), coupled automatically from [`crate::SceneSpec::wind`] at the body's
        /// anchor; zero if the scene has no wind.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 0.0, max = 200.0))]
        #[schemars(extend("x-unit" = "m/s"))]
        wind_speed: Option<f64>,
        /// The turn at `t = 0`, degrees.
        #[schemars(range(min = -3.6e5, max = 3.6e5))]
        #[schemars(extend("x-unit" = "°"))]
        phase: f64,
        /// The point the rotor turns about, in the body's frame, metres from its centre: zero (the
        /// default) turns it about its centre.
        #[serde(default)]
        #[schemars(extend("x-unit" = "m"))]
        pivot: [f64; 3],
    },
    /// z–x–z Euler angles: the turn is `Rz(φ)·Rx(θ)·Rz(ψ)` taken in a frame whose z is `axis`,
    /// with `φ = 2π·precession_frequency·t`, `θ = tilt + nutation·sin(2π·nutation_frequency·t)`
    /// and `ψ = 2π·spin_frequency·t`. The body's own z leans `θ` from `axis` and goes round it
    /// at the precession frequency, nodding by `nutation`, while the body spins about its own z.
    Precession {
        /// The precession axis: a unit vector in the world's frame.
        #[schemars(extend("x-unit" = "1"))]
        axis: [f64; 3],
        /// The mean lean of the body's own z from `axis`, degrees.
        #[schemars(range(min = 0.0, max = 180.0))]
        #[schemars(extend("x-unit" = "°"))]
        tilt: f64,
        /// How often the lean goes round `axis`, hertz.
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        precession_frequency: f64,
        /// The nod: how far the lean swings either side of `tilt`, degrees. `tilt ± nutation`
        /// stays within 0 to 180.
        #[schemars(range(min = 0.0, max = 180.0))]
        #[schemars(extend("x-unit" = "°"))]
        nutation: f64,
        /// How often it nods, hertz.
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        nutation_frequency: f64,
        /// The spin about the body's own z, hertz.
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        spin_frequency: f64,
    },
    /// The torque-free symmetric top: a body with two equal moments of inertia `I⊥` and a third
    /// `I∥ = inertia_ratio · I⊥` about its own z, turning with its angular momentum fixed along
    /// `axis`. Its own z leans a constant `tilt` from `axis` and goes round it at
    /// `precession_frequency` (`= L/(2π I⊥)`), while it spins about its own z at
    /// `precession_frequency · cos(tilt) · (1/inertia_ratio − 1)` (Euler's equations, solved).
    /// A prolate body (ratio below 1) spins the same way it precesses, an oblate one (above 1)
    /// the opposite. Exact in closed form: no integration.
    FreeTop {
        /// The fixed direction of the angular momentum: a unit vector in the world's frame.
        #[schemars(extend("x-unit" = "1"))]
        axis: [f64; 3],
        /// The constant lean of the body's own z from `axis`, degrees.
        #[schemars(range(min = 0.0, max = 180.0))]
        #[schemars(extend("x-unit" = "°"))]
        tilt: f64,
        /// How often the body's z goes round `axis`, hertz (`L/(2π I⊥)`).
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "Hz"))]
        precession_frequency: f64,
        /// `I∥ / I⊥`, above 0 and at most 2 (a flat body has `I∥ = 2 I⊥`).
        #[schemars(range(max = 2.0), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "1"))]
        inertia_ratio: f64,
        /// How far round `axis` the body's z is at `t = 0`, degrees.
        #[schemars(range(min = -3.6e5, max = 3.6e5))]
        #[schemars(extend("x-unit" = "°"))]
        phase: f64,
    },
}

/// How close to 1 an axis' length must be: it is a direction, and the quaternion is built from it
/// as it stands, so a length that is not 1 is a mistake to name, not to normalise away.
pub const AXIS_LENGTH_TOLERANCE: f64 = 1.0e-9;

fn radians(degrees: f64) -> f64 {
    degrees.to_radians()
}

/// Degrees as turns.
fn in_turns(degrees: f64) -> f64 {
    degrees / 360.0
}

impl Orientation {
    /// The names of the kinds of orientation, as the spec writes them.
    pub const KINDS: [&'static str; 5] = ["Fixed", "Spin", "WindSpin", "Precession", "FreeTop"];

    /// Computes rotor angular speed `ω = λ · |v_wind · â| / R` (`rad/s`) in `wind` at
    /// `position` and instant `t` along `axis`.
    #[must_use]
    pub fn wind_omega(
        wind: &dyn cav_core::wind::WindField,
        axis: [f64; 3],
        position: Vec3,
        radius: f64,
        tip_speed_ratio: f64,
        t: impl Into<Time>,
    ) -> f64 {
        if !(radius.is_finite() && radius > 0.0 && tip_speed_ratio.is_finite() && tip_speed_ratio >= 0.0) {
            return 0.0;
        }
        let unit = Vec3::from_array(axis).normalised();
        if unit == Vec3::ZERO {
            return 0.0;
        }
        let v_along = wind.velocity(position, t.into()).dot(unit).abs();
        tip_speed_ratio * v_along / radius
    }

    fn wind_spin_omega_rad_per_s(radius: f64, tip_speed_ratio: f64, wind_speed: Option<f64>) -> f64 {
        let v = wind_speed.unwrap_or(0.0);
        if radius.is_finite()
            && radius > 0.0
            && tip_speed_ratio.is_finite()
            && tip_speed_ratio >= 0.0
            && v.is_finite()
            && v > 0.0
        {
            tip_speed_ratio * v / radius
        } else {
            0.0
        }
    }

    fn wind_spin_rate_hz(radius: f64, tip_speed_ratio: f64, wind_speed: Option<f64>) -> f64 {
        Self::wind_spin_omega_rad_per_s(radius, tip_speed_ratio, wind_speed) / std::f64::consts::TAU
    }

    /// Couples a [`Self::WindSpin`] with `wind_speed: None` to `wind` at `position` and `t`.
    /// Non-wind variants or already-specified `wind_speed` are returned unchanged.
    #[must_use]
    pub fn coupled_to_wind(
        &self,
        wind: &dyn cav_core::wind::WindField,
        position: Vec3,
        t: impl Into<Time>,
    ) -> Self {
        match *self {
            Self::WindSpin { axis, radius, tip_speed_ratio, wind_speed: None, phase, pivot } => {
                let unit = Vec3::from_array(axis).normalised();
                let v_along =
                    if unit == Vec3::ZERO { 0.0 } else { wind.velocity(position, t.into()).dot(unit).abs() };
                Self::WindSpin { axis, radius, tip_speed_ratio, wind_speed: Some(v_along), phase, pivot }
            }
            _ => self.clone(),
        }
    }

    /// An orientation of the named kind that is valid as it stands: what a body is given when it
    /// is first turned, to be edited from there. `None` for a name that is not a kind.
    #[must_use]
    pub fn starter(kind: &str) -> Option<Self> {
        let z = [0.0, 0.0, 1.0];
        Some(match kind {
            "Fixed" => Self::Fixed { axis: z, angle: 0.0 },
            "Spin" => Self::Spin { axis: z, frequency: 0.05, phase: 0.0, pivot: [0.0; 3] },
            "WindSpin" => Self::WindSpin {
                axis: [1.0, 0.0, 0.0],
                radius: 4.0,
                tip_speed_ratio: 5.0,
                wind_speed: Some(8.0),
                phase: 0.0,
                pivot: [0.0; 3],
            },
            "Precession" => Self::Precession {
                axis: z,
                tilt: 20.0,
                precession_frequency: 0.02,
                nutation: 0.0,
                nutation_frequency: 0.0,
                spin_frequency: 0.05,
            },
            "FreeTop" => Self::FreeTop {
                axis: z,
                tilt: 20.0,
                precession_frequency: 0.02,
                inertia_ratio: 0.5,
                phase: 0.0,
            },
            _ => return None,
        })
    }

    /// The kind's name as it is written in a scene file.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Fixed { .. } => "Fixed",
            Self::Spin { .. } => "Spin",
            Self::WindSpin { .. } => "WindSpin",
            Self::Precession { .. } => "Precession",
            Self::FreeTop { .. } => "FreeTop",
        }
    }

    /// How the body is turned at `t` on the scene's clock: body frame to world frame.
    /// A turn of nothing (a `Fixed` angle of 0, a `Spin` at `t = 0` with no phase) is exactly
    /// [`Quat::IDENTITY`] (up to the sign of a zero), which the read takes as no turn at all.
    #[must_use]
    pub fn rotation(&self, t: impl Into<Time>) -> Quat {
        let t = t.into();
        match *self {
            Self::Fixed { axis, angle } => Quat::from_axis_turns(Vec3::from_array(axis), in_turns(angle)),
            Self::Spin { axis, frequency, phase, .. } => {
                Quat::from_axis_turns(Vec3::from_array(axis), turns(frequency, t) + in_turns(phase))
            }
            Self::WindSpin { axis, radius, tip_speed_ratio, wind_speed, phase, .. } => {
                let frequency = Self::wind_spin_rate_hz(radius, tip_speed_ratio, wind_speed);
                Quat::from_axis_turns(Vec3::from_array(axis), turns(frequency, t) + in_turns(phase))
            }
            Self::Precession {
                axis,
                tilt,
                precession_frequency,
                nutation,
                nutation_frequency,
                spin_frequency,
            } => {
                let theta = in_turns(tilt) + in_turns(nutation) * sin_turns(turns(nutation_frequency, t));
                Self::frame_of(axis).mul(Quat::from_euler_zxz_turns(
                    turns(precession_frequency, t),
                    theta,
                    turns(spin_frequency, t),
                ))
            }
            Self::FreeTop { axis, tilt, precession_frequency, inertia_ratio, phase } => {
                let theta = in_turns(tilt);
                let phi = turns(precession_frequency, t) + in_turns(phase);
                // ψ̇ = φ̇ cos θ (1/ratio − 1): Euler's equations for I₁ = I₂, torque-free. The
                // rate is one frequency, so that its phase is reduced exactly.
                let psi = turns(precession_frequency * cos_turns(theta) * (1.0 / inertia_ratio - 1.0), t);
                Self::frame_of(axis).mul(Quat::from_euler_zxz_turns(phi, theta, psi))
            }
        }
    }

    /// The turn that takes the world's z to `axis`: the frame the Euler angles are taken in.
    fn frame_of(axis: [f64; 3]) -> Quat {
        Quat::between(Vec3::Z, Vec3::from_array(axis))
    }

    /// The point the body turns about, in the body's frame, metres from its centre (zero for every
    /// kind but a `Spin` with a pivot).
    #[must_use]
    pub fn pivot(&self) -> Vec3 {
        match self {
            Self::Spin { pivot, .. } | Self::WindSpin { pivot, .. } => Vec3::from_array(*pivot),
            _ => Vec3::ZERO,
        }
    }

    /// Whether the turn is the same at every time: the read of a still body may then be kept.
    #[must_use]
    pub fn is_constant(&self) -> bool {
        matches!(self, Self::Fixed { .. })
    }

    /// The fastest rate at which the turn comes round, hertz: 0 for a fixed turn. The
    /// periodogram's comb of a turning body is at multiples (or twice multiples) of it.
    #[must_use]
    pub fn frequency(&self) -> Option<f64> {
        match *self {
            Self::Fixed { .. } => None,
            Self::Spin { frequency, .. } => Some(frequency),
            Self::WindSpin { radius, tip_speed_ratio, wind_speed, .. } => {
                Some(Self::wind_spin_rate_hz(radius, tip_speed_ratio, wind_speed))
            }
            Self::Precession { precession_frequency, spin_frequency, .. } => {
                Some(precession_frequency.max(spin_frequency))
            }
            Self::FreeTop { precession_frequency, tilt, inertia_ratio, .. } => {
                let spin =
                    precession_frequency * radians(tilt).cos().abs() * (1.0 / inertia_ratio - 1.0).abs();
                Some(precession_frequency.max(spin))
            }
        }
    }

    /// The world-frame angular velocity `ω(t)` (rad/s) of [`Self::rotation`]: `Ṙ(t) u = ω(t) × (R(t) u)`.
    #[must_use]
    pub fn angular_velocity(&self, t: impl Into<Time>) -> Vec3 {
        let t = t.into();
        let tau = std::f64::consts::TAU;
        match *self {
            Self::Fixed { .. } => Vec3::ZERO,
            Self::Spin { axis, frequency, .. } => Vec3::from_array(axis).normalised() * (tau * frequency),
            Self::WindSpin { axis, radius, tip_speed_ratio, wind_speed, .. } => {
                let omega = Self::wind_spin_omega_rad_per_s(radius, tip_speed_ratio, wind_speed);
                Vec3::from_array(axis).normalised() * omega
            }
            Self::Precession {
                axis,
                tilt,
                precession_frequency,
                nutation,
                nutation_frequency,
                spin_frequency,
            } => {
                let nut_turns = turns(nutation_frequency, t);
                let theta = in_turns(tilt) + in_turns(nutation) * sin_turns(nut_turns);
                let phi = turns(precession_frequency, t);
                let dphi = tau * precession_frequency;
                let dtheta = tau * in_turns(nutation) * (tau * nutation_frequency) * cos_turns(nut_turns);
                let dpsi = tau * spin_frequency;
                let f = Self::frame_of(axis);
                let f_phi = f.mul(Quat::from_axis_turns(Vec3::Z, phi));
                let f_phi_theta = f_phi.mul(Quat::from_axis_turns(Vec3::X, theta));
                f.rotate(Vec3::Z) * dphi + f_phi.rotate(Vec3::X) * dtheta + f_phi_theta.rotate(Vec3::Z) * dpsi
            }
            Self::FreeTop { axis, tilt, precession_frequency, inertia_ratio, phase } => {
                let theta = in_turns(tilt);
                let phi = turns(precession_frequency, t) + in_turns(phase);
                let spin_freq = precession_frequency * cos_turns(theta) * (1.0 / inertia_ratio - 1.0);
                let dphi = tau * precession_frequency;
                let dpsi = tau * spin_freq;
                let f = Self::frame_of(axis);
                let f_phi_theta =
                    f.mul(Quat::from_axis_turns(Vec3::Z, phi)).mul(Quat::from_axis_turns(Vec3::X, theta));
                f.rotate(Vec3::Z) * dphi + f_phi_theta.rotate(Vec3::Z) * dpsi
            }
        }
    }

    /// The pose of a body whose motion is at `anchor` (metres, the world's frame) at time `t`: the
    /// turn at `t` and the position of the body's centre. With a pivot the motion says where the
    /// pivot is, and the centre is `anchor − R·pivot`; with none the centre is `anchor` itself,
    /// the same bits.
    #[must_use]
    pub fn pose_at(&self, anchor: Vec3, t: impl Into<Time>) -> Pose {
        let t = t.into();
        let rotation = self.rotation(t);
        let pivot = self.pivot();
        let position = if pivot == Vec3::ZERO { anchor } else { anchor - rotation.rotate(pivot) };
        Pose { position, rotation }
    }

    /// Checks the numbers: finite, inside the spec's ranges, axes of length 1.
    ///
    /// # Errors
    /// The first field that fails, by its path under `at` (such as `bodies[0].orientation`).
    pub fn validate(&self, at: &str) -> Result<(), String> {
        use crate::spec::limits;
        let variant = self.kind();
        let axis = |name: &str, a: [f64; 3]| {
            let length = Vec3::from_array(a).length();
            (a.iter().all(|c| c.is_finite()) && (length - 1.0).abs() <= AXIS_LENGTH_TOLERANCE)
                .then_some(())
                .ok_or_else(|| {
                    format!(
                        "{at}.{variant}.{name}: {a:?} must be a unit vector (length 1 within \
                         {AXIS_LENGTH_TOLERANCE}); its length is {length}"
                    )
                })
        };
        let number = |name: &str, value: f64, least: f64, most: f64, open: bool| {
            let inside =
                value.is_finite() && value <= most && if open { value > least } else { value >= least };
            inside.then_some(()).ok_or_else(|| {
                let bound = if open { "above" } else { "at least" };
                format!("{at}.{variant}.{name}: {value} must be {bound} {least} and at most {most}")
            })
        };
        match *self {
            Self::Fixed { axis: a, angle } => {
                axis("axis", a)?;
                number("angle", angle, -limits::ANGLE, limits::ANGLE, false)
            }
            Self::Spin { axis: a, frequency, phase, pivot } => {
                axis("axis", a)?;
                number("frequency", frequency, 0.0, limits::FREQUENCY, false)?;
                number("phase", phase, -limits::ANGLE, limits::ANGLE, false)?;
                if !pivot.iter().all(|c| c.is_finite() && c.abs() <= limits::ROOM_SIZE) {
                    return Err(format!(
                        "{at}.Spin.pivot: {pivot:?} must be within ±{} m of the body's centre",
                        limits::ROOM_SIZE
                    ));
                }
                Ok(())
            }
            Self::WindSpin { axis: a, radius, tip_speed_ratio, wind_speed, phase, pivot } => {
                axis("axis", a)?;
                number("radius", radius, 0.0, 1.0e3, true)?;
                number("tip_speed_ratio", tip_speed_ratio, 0.0, 100.0, false)?;
                if let Some(ws) = wind_speed {
                    number("wind_speed", ws, 0.0, 200.0, false)?;
                }
                number("phase", phase, -limits::ANGLE, limits::ANGLE, false)?;
                if !pivot.iter().all(|c| c.is_finite() && c.abs() <= limits::ROOM_SIZE) {
                    return Err(format!(
                        "{at}.WindSpin.pivot: {pivot:?} must be within ±{} m of the body's centre",
                        limits::ROOM_SIZE
                    ));
                }
                Ok(())
            }
            Self::Precession {
                axis: a,
                tilt,
                precession_frequency,
                nutation,
                nutation_frequency,
                spin_frequency,
            } => {
                axis("axis", a)?;
                number("tilt", tilt, 0.0, 180.0, false)?;
                number("precession_frequency", precession_frequency, 0.0, limits::FREQUENCY, false)?;
                number("nutation", nutation, 0.0, 180.0, false)?;
                number("nutation_frequency", nutation_frequency, 0.0, limits::FREQUENCY, false)?;
                number("spin_frequency", spin_frequency, 0.0, limits::FREQUENCY, false)?;
                if tilt - nutation < 0.0 || tilt + nutation > 180.0 {
                    return Err(format!(
                        "{at}.Precession.nutation: tilt ± nutation ({tilt}° ± {nutation}°) must stay within 0° to 180°"
                    ));
                }
                Ok(())
            }
            Self::FreeTop { axis: a, tilt, precession_frequency, inertia_ratio, phase } => {
                axis("axis", a)?;
                number("tilt", tilt, 0.0, 180.0, false)?;
                number("precession_frequency", precession_frequency, 0.0, limits::FREQUENCY, false)?;
                number("inertia_ratio", inertia_ratio, 0.0, 2.0, true)?;
                number("phase", phase, -limits::ANGLE, limits::ANGLE, false)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;

    fn close(a: Vec3, b: Vec3, tolerance: f64) -> bool {
        (a - b).length() <= tolerance
    }

    #[test]
    fn a_spin_turns_by_its_angle() {
        // 0.25 Hz about z: a quarter turn at 1 s takes x to y.
        let spin = Orientation::Spin { axis: [0.0, 0.0, 1.0], frequency: 0.25, phase: 0.0, pivot: [0.0; 3] };
        assert!(close(spin.rotation(1.0).rotate(Vec3::X), Vec3::Y, 1e-15));
        // A phase of 90° is the same turn at t = 0.
        let phased =
            Orientation::Spin { axis: [0.0, 0.0, 1.0], frequency: 0.25, phase: 90.0, pivot: [0.0; 3] };
        assert!(close(phased.rotation(0.0).rotate(Vec3::X), Vec3::Y, 1e-15));
        // Control: the opposite axis turns the other way.
        let back = Orientation::Spin { axis: [0.0, 0.0, -1.0], frequency: 0.25, phase: 0.0, pivot: [0.0; 3] };
        assert!(close(back.rotation(1.0).rotate(Vec3::X), -Vec3::Y, 1e-15));
    }

    #[test]
    fn nothing_turned_is_exactly_the_identity() {
        // The read takes "exactly the identity" as "not turned": the bit-for-bit rule (P1).
        for axis in [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.6, 0.0, -0.8]] {
            assert!(Orientation::Fixed { axis, angle: 0.0 }.rotation(3.0).is_identity(), "{axis:?}");
        }
        let at_rest =
            Orientation::Spin { axis: [0.0, 0.0, 1.0], frequency: 0.3, phase: 0.0, pivot: [0.0; 3] };
        assert!(at_rest.rotation(0.0).is_identity());
        // Control: a turn of a billionth of a radian is not.
        let tiny = Orientation::Fixed { axis: [1.0, 0.0, 0.0], angle: 1e-9_f64.to_degrees() };
        assert!(!tiny.rotation(0.0).is_identity());
    }

    #[test]
    fn a_precession_leans_its_own_z_from_the_axis_and_carries_it_round() {
        let top = Orientation::Precession {
            axis: [0.0, 0.0, 1.0],
            tilt: 30.0,
            precession_frequency: 0.1,
            nutation: 0.0,
            nutation_frequency: 0.0,
            spin_frequency: 0.7,
        };
        for k in 0..50 {
            let t = f64::from(k) * 0.37;
            let z = top.rotation(t).rotate(Vec3::Z);
            // Its z leans 30° from the axis at every time, and goes round at 0.1 Hz.
            assert!((z.z - 30f64.to_radians().cos()).abs() < 1e-14, "{t}");
            let azimuth = z.y.atan2(z.x);
            let want = (TAU * 0.1 * t + std::f64::consts::FRAC_PI_2).rem_euclid(TAU);
            // Rz(φ)Rx(θ) takes z to (sin φ sin θ, −cos φ sin θ, cos θ): azimuth φ − 90°.
            let want = (want - std::f64::consts::PI).rem_euclid(TAU);
            let d = (azimuth.rem_euclid(TAU) - want).abs();
            assert!(d < 1e-12 || (TAU - d) < 1e-12, "azimuth {azimuth} against {want} at {t}");
        }
        // Nutation nods the lean between tilt ∓ nutation.
        let nodding = Orientation::Precession {
            axis: [0.0, 0.0, 1.0],
            tilt: 30.0,
            precession_frequency: 0.1,
            nutation: 10.0,
            nutation_frequency: 0.25,
            spin_frequency: 0.0,
        };
        let lean = |t: f64| nodding.rotation(t).rotate(Vec3::Z).z.acos().to_degrees();
        assert!((lean(1.0) - 40.0).abs() < 1e-12 && (lean(3.0) - 20.0).abs() < 1e-12);
        // Control: the same precession with no nutation does not nod.
        assert!((lean(1.0) - lean(3.0)).abs() > 1.0);
    }

    /// The body-frame angular velocity of the turn `R(t)`, `ω = 2 Im(q* q̇)`, by a symmetric
    /// difference.
    fn body_angular_velocity(o: &Orientation, t: f64) -> Vec3 {
        let h = 1e-5;
        let (a, b) = (o.rotation(t - h), o.rotation(t + h));
        let q = o.rotation(t);
        let d = b.mul(a.conjugate());
        // q̇ q* in the world frame is ω_world / 2.
        let world = Vec3::new(d.x, d.y, d.z) * (1.0 / h);
        q.rotate_inverse(world)
    }

    #[test]
    fn a_free_top_conserves_its_angular_momentum() {
        // Euler's equations for I₁ = I₂ = 1, I₃ = ratio: L = R · diag(1, 1, ratio) · ω_body must
        // be constant (a fixed vector along the axis) at every time.
        for ratio in [0.4, 1.0, 1.6] {
            let axis = [0.6, 0.0, 0.8];
            let top = Orientation::FreeTop {
                axis,
                tilt: 35.0,
                precession_frequency: 0.2,
                inertia_ratio: ratio,
                phase: 10.0,
            };
            let l = |t: f64| {
                let w = body_angular_velocity(&top, t);
                top.rotation(t).rotate(Vec3::new(w.x, w.y, ratio * w.z))
            };
            let first = l(0.3);
            // Along the axis, with |L| = 2π f_p (I⊥ = 1).
            assert!(close(first, Vec3::from_array(axis) * (TAU * 0.2), 1e-6), "{ratio}: {first:?}");
            for k in 1..40 {
                let t = 0.3 + f64::from(k) * 0.91;
                assert!(close(l(t), first, 1e-6), "ratio {ratio}, t = {t}: {:?} against {first:?}", l(t));
            }
        }
        // Control: a spin rate with the wrong sign does not conserve it.
        let wrong = Orientation::FreeTop {
            axis: [0.0, 0.0, 1.0],
            tilt: 35.0,
            precession_frequency: 0.2,
            inertia_ratio: 0.4,
            phase: 0.0,
        };
        let right = |t: f64| {
            let w = body_angular_velocity(&wrong, t);
            wrong.rotation(t).rotate(Vec3::new(w.x, w.y, 0.4 * w.z))
        };
        assert!(close(right(0.3), right(5.0), 1e-6));
        let flipped = Orientation::Precession {
            axis: [0.0, 0.0, 1.0],
            tilt: 35.0,
            precession_frequency: 0.2,
            nutation: 0.0,
            nutation_frequency: 0.0,
            // The spin of a ratio-0.4 top, with its sign reversed.
            spin_frequency: -0.2 * 35f64.to_radians().cos() * (1.0 / 0.4 - 1.0),
        };
        let l = |t: f64| {
            let w = body_angular_velocity(&flipped, t);
            flipped.rotation(t).rotate(Vec3::new(w.x, w.y, 0.4 * w.z))
        };
        assert!(!close(l(0.3), l(5.0), 1e-3), "a reversed spin changes L");
    }

    #[test]
    fn a_pivot_moves_the_centre_and_none_moves_nothing() {
        let anchor = Vec3::new(1.0, 2.0, 3.0);
        let spin = |pivot| Orientation::Spin { axis: [0.0, 0.0, 1.0], frequency: 0.25, phase: 0.0, pivot };
        // No pivot: the centre is the anchor, the same bits.
        assert_eq!(spin([0.0; 3]).pose_at(anchor, 1.0).position, anchor);
        // A pivot 0.5 m along the body's x: the pivot stays on the anchor, the centre goes round it.
        let o = spin([0.5, 0.0, 0.0]);
        for k in 0..20 {
            let t = f64::from(k) * 0.43;
            let pose = o.pose_at(anchor, t);
            assert!(close(pose.apply(Vec3::new(0.5, 0.0, 0.0)), anchor, 1e-15), "{t}");
            assert!(((pose.position - anchor).length() - 0.5).abs() < 1e-15);
        }
    }

    #[test]
    fn a_non_unit_axis_is_refused_naming_the_field() {
        let bad = Orientation::Spin { axis: [0.0, 0.0, 2.0], frequency: 0.1, phase: 0.0, pivot: [0.0; 3] };
        let message = bad.validate("bodies[0].orientation").unwrap_err();
        assert!(message.contains("bodies[0].orientation.Spin.axis"), "{message}");
        // Control: the unit vector is accepted.
        assert!(Orientation::starter("Spin").unwrap().validate("x").is_ok());
        for kind in Orientation::KINDS {
            assert!(Orientation::starter(kind).unwrap().validate("x").is_ok(), "{kind}");
        }
        let nod = Orientation::Precession {
            axis: [0.0, 0.0, 1.0],
            tilt: 170.0,
            precession_frequency: 0.1,
            nutation: 20.0,
            nutation_frequency: 0.1,
            spin_frequency: 0.0,
        };
        assert!(nod.validate("x").unwrap_err().contains("Precession.nutation"));
    }

    #[test]
    fn wind_spin_couples_omega_to_wind_speed_calm_and_breeze() {
        use cav_core::wind::{AnalyticWind, CalmWind, MeanProfile, WindSpec};

        let axis = [1.0, 0.0, 0.0];
        let pos = Vec3::new(0.0, 0.0, 10.0);
        let radius = 4.0;
        let lambda = 5.0;

        // Calm wind -> ω = 0 rad/s and no rotation across time.
        let calm_omega = Orientation::wind_omega(&CalmWind, axis, pos, radius, lambda, 2.0);
        assert_eq!(calm_omega, 0.0);
        let uncoupled = Orientation::WindSpin {
            axis,
            radius,
            tip_speed_ratio: lambda,
            wind_speed: None,
            phase: 0.0,
            pivot: [0.0; 3],
        };
        let calm_rot = uncoupled.coupled_to_wind(&CalmWind, pos, 0.0);
        assert_eq!(calm_rot.angular_velocity(0.0), Vec3::ZERO);
        assert!(calm_rot.rotation(5.0).is_identity());

        // Steady 8 m/s breeze along the rotor axis -> ω = λ * v / R = 5 * 8 / 4 = 10 rad/s.
        let wind_spec = WindSpec {
            direction: [1.0, 0.0],
            ground_z_m: 0.0,
            reference_height_m: 10.0,
            u_star_m_per_s: 0.0,
            profile: MeanProfile::PowerLaw {
                reference_speed_m_per_s: 8.0,
                exponent: 0.0,
                displacement_m: 0.0,
            },
            ..WindSpec::default()
        };
        let wind = AnalyticWind::new(wind_spec).unwrap();
        let omega = Orientation::wind_omega(&wind, axis, pos, radius, lambda, 0.0);
        assert!((omega - 10.0).abs() < 1e-12, "expected 10 rad/s, got {omega}");

        let breeze_rot = uncoupled.coupled_to_wind(&wind, pos, 0.0);
        let w_vec = breeze_rot.angular_velocity(1.0);
        assert!(close(w_vec, Vec3::new(10.0, 0.0, 0.0), 1e-12));
        // Over dt = pi / 20 s, turns = ω * dt / (2π) = 0.25 -> 90° rotation takes +Y to +Z.
        let q = breeze_rot.rotation(std::f64::consts::FRAC_PI_2 / 10.0);
        assert!(close(q.rotate(Vec3::Y), Vec3::Z, 1e-12));
    }
}
