//! TASK-S6-28: the vehicle-effects ledger, as the engine reads it (E1 of `docs/research/vehicles.md`
//! §7). Test code only: it reads a layout of [`Part`]s through the real forward model
//! ([`cav_core::forward::Reader`]) the way the note's probe did, so that the note's table of §5 can
//! be held to the code that now carries the layouts.
//!
//! **Which layout.** The layouts of the spec table ([`super::classes`]), the checker's, not the part
//! library's ([`super::library`]): the note's numbers were read on the spec's own layouts (the Rust
//! port of `docs/research/vehicles/classes.py`), and the library's cars are 6 to 25 % light in
//! inertia (TASK-S6-23), so reading them would test the library against a table it was never made
//! to match. **Which attitude figures.** The roll rows turn the sprung parts by the note's angle
//! about the note's pivot height (not [`super::attitude::Suspension::of_class`]'s gradients, which
//! are the module's own, and whose SUV figure the note's own bracket disagrees with): E1 holds the
//! engine's read of the *effect*, not the suspension table.
//!
//! **Frame.** The road frame of the note: the tower stands at the origin, the road passes at lateral
//! distance `D` along `x`, the tower's base is [`TOWER_DROP`] above the road, and the vehicle's centre
//! of mass is put at `(0, D)`. `heading` 0 is broadside (the vehicle's x along the road), `π/2` is
//! end-on. Metres, kilograms, radians.

use super::{Group, Part, PartShape, mass_properties};
use cav_core::forward::{Instrument, Mass, Reader, Sign, Source};
use cav_core::maths::Vec3;
use cav_core::time::Time;

#[cfg(test)]
mod tests;

/// How far the tower's base is above the road, metres (the S5 defaults; the note's `TOWER_DROP`).
pub const TOWER_DROP: f64 = 9.5;

/// The readout time of every read, seconds on the scene's clock (the note's; a static source does
/// not depend on it).
pub const READOUT: f64 = 10.0;

/// The ranges the note tabulates, metres: the lateral distance from the tower to the vehicle's
/// centre of mass.
pub const RANGES: [f64; 9] = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0];

/// Points of equal mass, a part's sampling: `(position, kilograms)`.
pub type Points = Vec<([f64; 3], f64)>;

/// A part sampled as the note samples it: a box by the two-point Gauss rule on each axis (8 points, so
/// its mass, centre, second and third moments are exact); a wheel by three equal-area rings of twelve
/// angles and two Gauss points across its width (72 points).
#[must_use]
pub fn sample(part: &Part) -> Points {
    match part.shape {
        PartShape::Cuboid { centre, size } => {
            let g = 0.5 / 3.0_f64.sqrt();
            let mut out = Vec::with_capacity(8);
            for sx in [-g, g] {
                for sy in [-g, g] {
                    for sz in [-g, g] {
                        out.push((
                            [centre[0] + sx * size[0], centre[1] + sy * size[1], centre[2] + sz * size[2]],
                            part.mass / 8.0,
                        ));
                    }
                }
            }
            out
        }
        PartShape::Wheel { centre, radius, width } => {
            let (rings, angles) = (3_usize, 12_usize);
            let g = 0.5 * width / 3.0_f64.sqrt();
            let n = (rings * angles * 2) as f64;
            let mut out = Vec::with_capacity(rings * angles * 2);
            for i in 0..rings {
                let r = radius * ((i as f64 + 0.5) / rings as f64).sqrt();
                for j in 0..angles {
                    let a = (j as f64 + 0.5) / angles as f64 * std::f64::consts::TAU;
                    for y in [-g, g] {
                        out.push((
                            [centre[0] + r * a.cos(), centre[1] + y, centre[2] + r * a.sin()],
                            part.mass / n,
                        ));
                    }
                }
            }
            out
        }
    }
}

/// All the points of a layout.
#[must_use]
pub fn sample_all(parts: &[Part]) -> Points {
    parts.iter().flat_map(sample).collect()
}

/// A static cloud of point masses as a [`Source`], positions in the tower's frame (base at the
/// origin, z up).
pub struct Cloud(pub Points);

impl Source for Cloud {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let mut out = [0.0; 2];
        for &(p, m) in &self.0 {
            let at = Vec3::new(p[0], p[1], p[2]);
            let d = Mass::point(m, move |_| at).difference(tower, heights, lower, upper, time);
            out[0] += d[0];
            out[1] += d[1];
        }
        out
    }
}

/// The engine's gradiometer reading of a cloud, radians (lower minus upper, AION-10, the tower at the
/// origin of the cloud's frame), by a reader built once (a ledger reads thousands of clouds).
#[must_use]
pub fn read_with(reader: &Reader, cloud: &Cloud) -> f64 {
    reader.read(Vec3::new(0.0, 0.0, 0.0), cloud, READOUT).gradiometer(Sign::LowerMinusUpper)
}

/// Points of a vehicle's frame put on the road: the centre of mass `centre` (its x and y, the
/// vehicle's frame) goes to `(0, d)`, the vehicle turned by `heading` about the vertical through it,
/// and the heights are the road's less [`TOWER_DROP`], with `dz` metres added (a rigid lift).
#[must_use]
pub fn place(points: &Points, centre: [f64; 3], d: f64, heading: f64, dz: f64) -> Points {
    let (s, c) = heading.sin_cos();
    points
        .iter()
        .map(|&(p, m)| {
            let (x, y) = (p[0] - centre[0], p[1] - centre[1]);
            ([x * c - y * s, x * s + y * c + d, p[2] - TOWER_DROP + dz], m)
        })
        .collect()
}

/// A layout's engine reading at lateral distance `d` and `heading`, its own centre of mass at
/// `(0, d)`.
#[must_use]
pub fn layout_reading(reader: &Reader, parts: &[Part], d: f64, heading: f64) -> f64 {
    let c = mass_properties(parts).centre;
    read_with(reader, &Cloud(place(&sample_all(parts), c, d, heading, 0.0)))
}

/// A point of the layout's whole mass at its centre of mass, shifted by `by` metres (the vehicle
/// frame), at lateral distance `d`. The note's `point`: the centre is at height `centre_z` above the
/// road and `(0, d)` on it.
#[must_use]
pub fn point_reading(reader: &Reader, parts: &[Part], d: f64, by: [f64; 3]) -> f64 {
    let p = mass_properties(parts);
    let at = ([by[0], d + by[1], p.centre[2] + by[2] - TOWER_DROP], p.mass);
    read_with(reader, &Cloud(vec![at]))
}

/// The layout with its sprung parts turned about a horizontal axis through `(x_pivot, 0, pivot_z)`
/// by `angle` radians: `roll` about +x (left side up), or `pitch` about +y (the note's own `tilt`;
/// its sign is not used, the rows take the worse of both). Wheels and every unsprung part stay on the road. The turned parts are
/// returned as sample points (a turned box is sampled at the turned Gauss points, which is the
/// note's own way: it turns the points, not the boxes).
#[must_use]
pub fn tilted_points(parts: &[Part], axis: Tilt, angle: f64, pivot: [f64; 3]) -> Points {
    let (s, c) = angle.sin_cos();
    let mut out = Points::new();
    for part in parts {
        for (p, m) in sample(part) {
            if part.group == Group::Sprung {
                let d = [p[0] - pivot[0], p[1] - pivot[1], p[2] - pivot[2]];
                let q = match axis {
                    // about x: y -> y c - z s, z -> y s + z c
                    Tilt::Roll => [d[0], d[1] * c - d[2] * s, d[1] * s + d[2] * c],
                    // about y: x -> x c - z s, z -> x s + z c (the note's `tilt`; both signs are read)
                    Tilt::Pitch => [d[0] * c - d[2] * s, d[1], d[0] * s + d[2] * c],
                };
                out.push(([pivot[0] + q[0], pivot[1] + q[1], pivot[2] + q[2]], m));
            } else {
                out.push((p, m));
            }
        }
    }
    out
}

/// The axis a [`tilted_points`] turn is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tilt {
    /// About the vehicle's x.
    Roll,
    /// About the vehicle's y.
    Pitch,
}
