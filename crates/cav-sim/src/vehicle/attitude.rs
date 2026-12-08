//! Body attitude: how far a vehicle's sprung body pitches and rolls under the acceleration of its
//! path, and where that moves the mass (TASK-S6-26; `docs/research/vehicles.md` §4.4 and §7, tasks
//! A1 to A3).
//!
//! ## What this is for
//! A car braking dips its nose and a car turning left rolls to the right. The research (§5, row 4)
//! puts a held roll of 1.5° on a car at 1.9 mrad at 5 m and a laden lorry's 4° at 0.34 rad, so the
//! attitude is a thing the read can see, and the **sprung centre** moves with it. This module is
//! the closed form, given the path's acceleration:
//!
//! * [`Suspension`]: per class, a pitch gradient, a roll law and the height of the axis the body
//!   turns about (every number marked read or assumed in [`Suspension::of_class`]);
//! * [`Attitude::steady`]: `pitch = g_p · a_x` and `roll = g_r · a_y` for a four-wheeler, and the
//!   balance law `tan(lean) = a_y / g` for a two-wheeler, which leans instead of rolling on springs;
//! * [`tilted_properties`]: the mass, centre and inertia of a layout once its sprung parts are
//!   turned about the axis. The **mass is the same to the bit**; the centre moves by
//!   `(m_s / m) · h · sin φ` sideways (roll, towards the side that went down) and `−(m_s / m) · h · sin θ` along x (pitch: nose up moves the sprung mass **back**, as a squatting car's body goes), with `m_s` the sprung
//!   mass and `h` the sprung centre's height over the axis ([`centre_shift`]).
//!
//! ## What is not here
//! The **second-order live filter** (`θ̈ + 2ζω θ̇ + ω² θ = forcing`, research A2) needs live motion,
//! which waits for TASK-S29's time and events: a state carried from one step to the next is a
//! `Motion` that does not exist yet. The closed form here is its steady state (its gradient is
//! the filter's DC gain), so the filter will take [`Suspension`] as it is. Bounce (a vertical
//! mode) and the trailer's own roll are not modelled. On a slope the longitudinal acceleration is
//! taken along the lane and the weight's component along the slope is not added to it (second
//! order in the grade).
//!
//! ## Frames, signs and units
//! The vehicle frame of [`super`]: x forward, y left, z up, metres, the origin on the road under
//! the front axle. Accelerations m/s²: `a_x` along the path (positive speeding up), `a_y`
//! positive to the **left** (a left turn has `a_y > 0`). Angles radians. **Pitch is positive nose
//! up** (accelerating squats, braking dips). **Roll is the right-handed turn about +x**: positive
//! raises the left side, so a car turning left, whose body leans outwards, has positive roll, and a
//! bicycle leaning into a left turn has negative roll. The tilt turns a part about the pivot
//! `(x_s, 0, z_axis)`: `x_s` is the sprung centre's own x, so pitch and roll act through the
//! sprung centre's vertical line; `z_axis` is [`Suspension::axis_height`] above the road. Rotation
//! order: roll first (about the body's long axis), then pitch.
//!
//! ## What it may depend on
//! `cav-core` (the quaternion) and the parent module's parts. Pure: no clock, no files, no
//! threads; the same bits on one platform (the quaternions use the platform's `sin` and `cos`,
//! like every angle-taking constructor in `cav-core`; the matrices and the moments use none).

use super::{Group, MassProperties, Part, VehicleClass};
use cav_core::{Quat, Vec3};

/// Standard gravity, m/s² (the exact definition), the unit of the gradients' "per g" and of the
/// two-wheeler's balance law.
pub const STANDARD_GRAVITY: f64 = 9.806_65;

/// A turn from a row-major matrix: the product `a · b`.
fn matmul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn apply(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// How the body rolls: on its springs, in proportion to the lateral acceleration, or (a
/// two-wheeler) by leaning until the weight balances the turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RollLaw {
    /// `roll = gradient · a_y`; the gradient in radians per m/s². Positive: the body leans
    /// outwards, as a car's does.
    Gradient(f64),
    /// `tan(roll) = −a_y / g`: the whole vehicle with its rider leans **into** the turn about the
    /// contact line, so a balanced steady turn has no sideways force on the rider's frame.
    Lean,
}

/// What a class of vehicle does under acceleration: the numbers of research §4.4, one table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Suspension {
    /// The pitch gradient, radians of nose-up pitch per m/s² of forward acceleration (so braking
    /// at `b` m/s² dips by `gradient · b`). Positive.
    pub pitch_gradient: f64,
    /// How the body rolls.
    pub roll: RollLaw,
    /// The height of the axis the body turns about, metres above the road (the roll centre, taken
    /// as the pitch centre's height too). Zero for a two-wheeler, which turns about the contact
    /// line.
    pub axis_height: f64,
}

/// A gradient given in the units of the literature, degrees per g, as radians per m/s².
const fn per_g(degrees: f64) -> f64 {
    degrees * (std::f64::consts::PI / 180.0) / STANDARD_GRAVITY
}

/// A suspension that cannot be used, in words.
#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeError(pub String);

impl std::fmt::Display for AttitudeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AttitudeError {}

impl Suspension {
    /// The table: one class's suspension.
    ///
    /// **Source and status.** The note (`vehicles.md` §4.4) found **no primary source**: the
    /// brackets "3 to 6°/g of roll for cars, 6 to 9°/g for trucks and buses; nose dive 1 to 2°
    /// per 0.5 g (2 to 4°/g)" are from a course note and memory, and its effect calculation used
    /// 3.75°/g for the hatchback (1.5° at 0.4 g). **Every gradient below is assumed**, chosen
    /// inside those brackets by the class's height and stiffness (a taller body rolls more; an
    /// electric car's low pack rolls less), and `the_gradients_sit_in_the_notes_brackets` pins
    /// that. The note's SUV figure (3° at 0.4 g, 7.5°/g) is *outside* its own 3 to 6 bracket; this table
    /// takes 5°/g, and TASK-S6-28's E1 must say which it reads. The roll axis heights (0.10 to
    /// 0.20 m for cars, up to 0.60 m for the articulated lorry's tractor) are assumed from the usual
    /// range of roll-centre heights. The two-wheelers' pitch gradient is assumed (4°/g, the top of
    /// the bracket, for their softer forks); their lean is the balance law, exact for a point mass
    /// at the centre, which ignores the rider's offset from it.
    #[must_use]
    pub fn of_class(class: VehicleClass) -> Self {
        // (pitch °/g, roll °/g, roll-axis height m)
        let (pitch, roll, axis) = match class {
            VehicleClass::Hatchback => (3.0, 3.75, 0.12),
            VehicleClass::Saloon => (3.0, 4.0, 0.12),
            VehicleClass::Suv => (3.5, 5.0, 0.20),
            VehicleClass::ElectricHatchback => (3.0, 3.5, 0.10),
            VehicleClass::Supermini => (3.5, 4.5, 0.10),
            VehicleClass::Van => (3.5, 6.0, 0.30),
            VehicleClass::Bus => (3.0, 6.0, 0.40),
            VehicleClass::RigidLorry => (3.0, 7.5, 0.50),
            VehicleClass::ArticulatedLorry => (3.0, 8.0, 0.60),
            VehicleClass::Motorbike | VehicleClass::Bicycle => {
                return Self { pitch_gradient: per_g(4.0), roll: RollLaw::Lean, axis_height: 0.0 };
            }
        };
        Self { pitch_gradient: per_g(pitch), roll: RollLaw::Gradient(per_g(roll)), axis_height: axis }
    }

    /// Whether every part tilts with the body: a leaning two-wheeler turns whole, wheels and all.
    /// Otherwise only the [`Group::Sprung`] parts turn and the wheels stay on the road.
    #[must_use]
    pub const fn whole_body(&self) -> bool {
        matches!(self.roll, RollLaw::Lean)
    }

    /// Whether `part` turns with the body.
    #[must_use]
    pub fn tilts(&self, part: &Part) -> bool {
        self.whole_body() || part.group == Group::Sprung
    }

    /// Checks the numbers.
    ///
    /// # Errors
    /// A gradient that is not a finite positive number, or an axis height that is not finite or
    /// is negative.
    pub fn check(&self) -> Result<(), AttitudeError> {
        let bad =
            |name: &str, v: f64| AttitudeError(format!("suspension: {name} is {v}, which cannot be used"));
        if !(self.pitch_gradient.is_finite() && self.pitch_gradient > 0.0) {
            return Err(bad("the pitch gradient (must be a positive number)", self.pitch_gradient));
        }
        if let RollLaw::Gradient(g) = self.roll
            && !(g.is_finite() && g > 0.0)
        {
            return Err(bad("the roll gradient (must be a positive number)", g));
        }
        if !(self.axis_height.is_finite() && self.axis_height >= 0.0) {
            return Err(bad("the axis height (must be zero or more)", self.axis_height));
        }
        Ok(())
    }
}

/// The turn of a body: pitch and roll, and the road's slope under it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attitude {
    /// Pitch of the sprung body on its springs, radians, nose up positive.
    pub pitch: f64,
    /// Roll of the body, radians, about +x (left side up positive).
    pub roll: f64,
    /// The road's slope under the vehicle, radians, uphill positive: it turns **every** part, wheels
    /// included, and is not part of the tilt about the axis.
    pub grade: f64,
}

impl Attitude {
    /// No pitch, roll or slope.
    pub const LEVEL: Self = Self { pitch: 0.0, roll: 0.0, grade: 0.0 };

    /// The steady attitude under the longitudinal acceleration `a_x` and the lateral `a_y` (m/s²,
    /// the module's signs) on a road of slope `grade` (radians): `pitch = g_p · a_x`, and
    /// `roll = g_r · a_y` or `−atan(a_y / g)` by the class's [`RollLaw`].
    ///
    /// # Errors
    /// A [`Suspension::check`] refusal (a NaN or non-positive gradient, a negative axis height).
    pub fn steady(suspension: &Suspension, a_x: f64, a_y: f64, grade: f64) -> Result<Self, AttitudeError> {
        suspension.check()?;
        let roll = match suspension.roll {
            RollLaw::Gradient(g) => g * a_y,
            RollLaw::Lean => -(a_y / STANDARD_GRAVITY).atan(),
        };
        Ok(Self { pitch: suspension.pitch_gradient * a_x, roll, grade })
    }

    /// The turn of the tilting parts about the pivot, as a matrix `R_y(−pitch) · R_x(roll)`, rows
    /// first. Built from sines and cosines of the two angles (platform `sin` and `cos`).
    #[must_use]
    pub fn tilt_matrix(&self) -> [[f64; 3]; 3] {
        let (sr, cr) = self.roll.sin_cos();
        let (sp, cp) = (-self.pitch).sin_cos();
        let rx = [[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]];
        let ry = [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]];
        matmul(&ry, &rx)
    }

    /// The same turn as a quaternion (roll first, then pitch): the pose the sprung parts are
    /// drawn and read with, about the pivot of [`pivot`].
    #[must_use]
    pub fn tilt_quat(&self) -> Quat {
        Quat::from_axis_angle(Vec3::Y, -self.pitch).mul(Quat::from_axis_angle(Vec3::X, self.roll))
    }

    /// The turn of the whole vehicle by the road's slope, a quaternion about +y.
    #[must_use]
    pub fn grade_quat(&self) -> Quat {
        Quat::from_axis_angle(Vec3::Y, -self.grade)
    }
}

/// The mass and the centre of the parts that tilt, `(m_s, c_s)` (kilograms, metres, vehicle
/// frame). `None` when no part tilts.
#[must_use]
pub fn tilting_mass(parts: &[Part], suspension: &Suspension) -> Option<(f64, [f64; 3])> {
    let mut m = 0.0;
    let mut c = [0.0; 3];
    for p in parts.iter().filter(|p| suspension.tilts(p)) {
        let pc = p.centre();
        m += p.mass;
        for a in 0..3 {
            c[a] += p.mass * pc[a];
        }
    }
    if m > 0.0 { Some((m, c.map(|v| v / m))) } else { None }
}

/// The pivot the tilting parts turn about: `(x_s, 0, axis_height)`, with `x_s` the tilting
/// parts' centre's x. With no tilting part, the origin at the axis height.
#[must_use]
pub fn pivot(parts: &[Part], suspension: &Suspension) -> [f64; 3] {
    let x = tilting_mass(parts, suspension).map_or(0.0, |(_, c)| c[0]);
    [x, 0.0, suspension.axis_height]
}

/// The displacement of a layout's centre of mass when its tilting parts turn by `attitude`,
/// metres, vehicle frame: `(m_s / m) · (R − I)(c_s − pivot)`, the **closed form** of the module's
/// tests. For a pure roll with the tilting centre on the mid-line it is `(0, −(m_s/m) h sin φ,
/// −(m_s/m) h (1 − cos φ))`, `h` the height of `c_s` over the axis; for a pure pitch
/// `(−(m_s/m) h sin θ, 0, −(m_s/m) h (1 − cos θ))`: nose up moves the sprung mass **back** and down (the
/// turn is `R_y(−θ)`, which takes a point `h` above the pivot to `x = −h sin θ`).
///
/// # Errors
/// A [`Suspension::check`] refusal.
pub fn centre_shift(
    parts: &[Part],
    suspension: &Suspension,
    attitude: &Attitude,
) -> Result<[f64; 3], AttitudeError> {
    suspension.check()?;
    let Some((ms, cs)) = tilting_mass(parts, suspension) else {
        return Ok([0.0; 3]);
    };
    let m: f64 = parts.iter().map(|p| p.mass).sum();
    let p = pivot(parts, suspension);
    let r = attitude.tilt_matrix();
    let d = [cs[0] - p[0], cs[1] - p[1], cs[2] - p[2]];
    let rd = apply(&r, d);
    Ok([0, 1, 2].map(|a| ms / m * (rd[a] - d[a])))
}

/// The mass, centre and inertia of `parts` once the tilting parts are turned by `attitude` about
/// the pivot: each tilting part's centre moves to `pivot + R (c − pivot)` and its own tensor
/// becomes `R I Rᵀ`; the rest stay. Inertia is about the new centre, parallel-axis rule, axes as
/// the vehicle's. **The mass is summed in the same order as [`super::mass_properties`], so it is
/// the same number to the bit**; with [`Attitude::LEVEL`] the whole result agrees with it to
/// rounding. The grade is not applied (it turns the whole vehicle, which is the pose's).
///
/// # Errors
/// A [`Suspension::check`] refusal.
///
/// # Panics
/// On a layout [`super::mass_properties`] would panic on (no parts, no mass).
pub fn tilted_properties(
    parts: &[Part],
    suspension: &Suspension,
    attitude: &Attitude,
) -> Result<MassProperties, AttitudeError> {
    suspension.check()?;
    let mass: f64 = parts.iter().map(|p| p.mass).sum();
    assert!(mass.is_finite() && mass > 0.0, "tilted_properties: the parts' mass is {mass} kg");
    let r = attitude.tilt_matrix();
    let rt = [[r[0][0], r[1][0], r[2][0]], [r[0][1], r[1][1], r[2][1]], [r[0][2], r[1][2], r[2][2]]];
    let pv = pivot(parts, suspension);
    // Each part's centre and own tensor after the turn.
    let moved: Vec<([f64; 3], [[f64; 3]; 3])> = parts
        .iter()
        .map(|p| {
            let c = p.centre();
            let o = p.own_inertia();
            let diag = [[o[0], 0.0, 0.0], [0.0, o[1], 0.0], [0.0, 0.0, o[2]]];
            if suspension.tilts(p) {
                let rd = apply(&r, [c[0] - pv[0], c[1] - pv[1], c[2] - pv[2]]);
                ([pv[0] + rd[0], pv[1] + rd[1], pv[2] + rd[2]], matmul(&matmul(&r, &diag), &rt))
            } else {
                (c, diag)
            }
        })
        .collect();
    let mut centre = [0.0; 3];
    for (p, (c, _)) in parts.iter().zip(&moved) {
        for a in 0..3 {
            centre[a] += p.mass * c[a];
        }
    }
    for c in &mut centre {
        *c /= mass;
    }
    let mut inertia = [[0.0; 3]; 3];
    for (p, (c, own)) in parts.iter().zip(&moved) {
        let d = [c[0] - centre[0], c[1] - centre[1], c[2] - centre[2]];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { r2 } else { 0.0 };
                inertia[a][b] += own[a][b] + p.mass * (delta - d[a] * d[b]);
            }
        }
    }
    Ok(MassProperties { mass, centre, inertia })
}

#[cfg(test)]
mod tests;
