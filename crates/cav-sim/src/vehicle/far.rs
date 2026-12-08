//! TASK-S6-29: the far read of a vehicle member, by its root moments, with the omitted order in the
//! ledger (F1 of `docs/research/vehicles.md` §7; the idea is S5's walk in miniature, `docs/slices/S6.md`
//! §2 "A population is one source with its own ledger").
//!
//! ## What this is for
//! A car 80 m from a tower is read by the leaf-by-leaf sum of its parts' sample points (some 150
//! point masses), each point through the whole flight. Its shape matters to the near field only: the
//! note's §5 row 1 puts the shape effect at 2e-2 rad at 5 m, 1.7e-3 at 20 m and 1.3e-6 at 100 m for a
//! hatchback. A traffic population of thousands of members cannot afford the near read for all of
//! them. This module reads a member by **one** expansion about its centre of mass, to the moments
//! the plan names (mass and centre; the second moments; the third), and says in a [`FarPlan`] which
//! order it left out and **how much that can change the reading, in radians** (the ledger). The
//! tolerance is the population's: the member is read far when the ledger is under it, near when not.
//!
//! ## How
//! [`FarVehicle`] is a [`Summary`] about the vehicle's centre of mass of its sample points (a part a
//! box is its eight Gauss points, [`sample`], which hold the box's mass, centre, second and third
//! moments exactly). The expansion is read by [`Summary::difference_to`] to the order kept; the orders
//! left out are bounded by the same `Σ_{l>kept} A_l`-series bound the world's walk takes
//! ([`Summary::bound`]): the absolute moments `A_l = Σ |m| s^l` of a point cloud are exact, so the
//! bound is the tightest the series gives. The bound is read through the flight like any source
//! ([`LedgerSource`], positive terms through positive weights, so the reading *is* a bound on the
//! gradiometer's error: `|lower| + |upper|`).
//!
//! **Orders.** `kept = 1` is the mass at the centre (the dipole about the centre of mass is zero, so
//! "mass and centre" is the first order), `2` adds the second moments, `3` the third. Nothing past
//! the octupole is read, though the summary carries it: a vehicle that needs it is read near.
//!
//! ## Frames and units
//! A [`FarVehicle`] is in its own frame (the sample points'; metres, kilograms). [`FarVehicle::placed`]
//! turns it by a [`Quat`] (vehicle frame to world frame, about the vehicle's origin) and puts its
//! centre of mass at a world point. The tower's frame is the world's, z up. Readings are radians,
//! bounds radians.

use cav_core::forward::{Reader, Reading, Sign, Source};
use cav_core::time::Time;
use cav_core::voxel::summary::Summary;
use cav_core::{Quat, Vec3};

use super::{Part, PartShape};
use crate::world::walk::{LedgerSource, Rule};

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

/// The highest order of moments a far read keeps: the octupole, the third moments.
pub const MAX_ORDER: usize = 3;

/// How the far read is taken at one tower: the order kept, the first order left out, and what that
/// leaves out in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FarPlan {
    /// The highest order of moments read: 1 the mass at the centre of mass, 2 with the second moments,
    /// 3 with the third.
    pub kept: usize,
    /// The first order of the expansion left out (`kept + 1`): the order the ledger bounds from.
    pub omitted: usize,
    /// Radians: an upper bound on the error of the gradiometer's reading, and of each
    /// interferometer's, from the orders left out (`|lower| + |upper|` of the bound read through the
    /// flight; the two interferometers' errors added, so the gradiometer's difference is inside it).
    pub ledger: f64,
}

/// A vehicle's layout read by its moments about its centre of mass.
#[derive(Clone, Debug, PartialEq)]
pub struct FarVehicle {
    /// The sample points' summary about their centre of mass, vehicle frame; its `kept` is 3.
    moments: Summary,
}

/// Why a layout cannot be read by its moments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarError(pub String);

impl std::fmt::Display for FarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FarError {}

impl FarVehicle {
    /// The vehicle of a cloud of point masses (their kilograms and their metres, the vehicle's frame).
    ///
    /// # Errors
    /// When there are no points, a number is not finite, or the mass is not positive, in words.
    pub fn of_points(points: &[([f64; 3], f64)]) -> Result<Self, FarError> {
        if points.is_empty() {
            return Err(FarError("a vehicle read by its moments needs at least one point".into()));
        }
        if points.iter().any(|(p, m)| !m.is_finite() || p.iter().any(|v| !v.is_finite())) {
            return Err(FarError("a vehicle's points must have finite positions and masses".into()));
        }
        let mass: f64 = points.iter().map(|&(_, m)| m).sum();
        if mass <= 0.0 {
            return Err(FarError(format!("a vehicle's mass must be positive, it is {mass} kg")));
        }
        let mut centre = [0.0; 3];
        for &(p, m) in points {
            for a in 0..3 {
                centre[a] += m * p[a];
            }
        }
        let centre = Vec3::new(centre[0] / mass, centre[1] / mass, centre[2] / mass);
        let mut moments = Summary::empty(centre);
        for &(p, m) in points {
            moments.add_cube(Vec3::new(p[0], p[1], p[2]), m, 0.0);
        }
        moments.kept = MAX_ORDER;
        Ok(Self { moments })
    }

    /// The vehicle of a layout of parts, each sampled by [`sample`].
    ///
    /// # Errors
    /// As [`Self::of_points`].
    pub fn of_parts(parts: &[Part]) -> Result<Self, FarError> {
        Self::of_points(&sample_all(parts))
    }

    /// The vehicle's mass, kilograms.
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.moments.mass
    }

    /// The vehicle's centre of mass in its own frame, metres.
    #[must_use]
    pub fn centre(&self) -> Vec3 {
        self.moments.centre
    }

    /// Metres: every point of the vehicle is within this of its centre of mass.
    #[must_use]
    pub fn reach(&self) -> f64 {
        self.moments.reach
    }

    /// The moments placed: turned by `turn` (the vehicle's frame to the world's, about the vehicle's
    /// origin; the second and third moments as tensors), the centre of mass at `at` metres in the
    /// world's frame, and read to the order `kept` (1 to [`MAX_ORDER`]).
    ///
    /// # Panics
    /// When `kept` is not in `1..=MAX_ORDER`.
    #[must_use]
    pub fn placed(&self, at: Vec3, turn: Quat, kept: usize) -> Summary {
        assert!((1..=MAX_ORDER).contains(&kept), "the far read keeps order 1 to {MAX_ORDER}, not {kept}");
        let mut s = self.moments.turned(turn);
        // The moments are about the centre of mass, so moving the centre is the whole translation.
        s.centre = at;
        s.kept = kept;
        s
    }

    /// The lowest order whose ledger at this tower is within `tolerance` radians, the vehicle's
    /// centre of mass at `at` and turned by `turn`; `None` when even the third moments leave out
    /// more (the vehicle is too near, or the tolerance too tight: read it leaf by leaf).
    #[must_use]
    pub fn plan(
        &self,
        reader: &Reader,
        tower: Vec3,
        at: Vec3,
        turn: Quat,
        tolerance: f64,
    ) -> Option<FarPlan> {
        (1..=MAX_ORDER).find_map(|kept| {
            let ledger = ledger(reader, tower, &self.placed(at, turn, kept));
            (ledger <= tolerance).then_some(FarPlan { kept, omitted: kept + 1, ledger })
        })
    }

    /// The far read at `plan`'s order: the vehicle as a [`Source`].
    #[must_use]
    pub fn source(&self, at: Vec3, turn: Quat, kept: usize) -> FarSource {
        FarSource(self.placed(at, turn, kept))
    }

    /// The gradiometer's reading of the far read, radians, lower minus upper (the sign of
    /// [`Sign::LowerMinusUpper`]).
    #[must_use]
    pub fn read(&self, reader: &Reader, tower: Vec3, at: Vec3, turn: Quat, kept: usize) -> f64 {
        reader
            .read(tower, &self.source(at, turn, kept), crate::vehicle::far::READOUT)
            .gradiometer(Sign::LowerMinusUpper)
    }
}

/// The readout time of the far read's reads, seconds on the scene's clock (a static source does not
/// depend on it).
pub const READOUT: f64 = 10.0;

/// A placed vehicle's expansion as a source: [`Summary::difference_to`] at the order the summary
/// keeps.
#[derive(Clone, Debug, PartialEq)]
pub struct FarSource(pub Summary);

impl Source for FarSource {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _time: Time) -> [f64; 2] {
        heights.map(|height| {
            let at = self.0.centre - tower;
            let (below, above) = (height + lower - at.z, height + upper - at.z);
            self.0.difference([-at.x, -at.y], below, above, lower - upper)
        })
    }
}

/// The ledger of a placed summary read to its own order: what the orders it leaves out can change
/// the gradiometer's reading, radians (`|lower| + |upper|` of its [`Summary::bound`] read through the
/// flight). Infinite when the vehicle's reach reaches the atoms' path (the series does not converge).
#[must_use]
pub fn ledger(reader: &Reader, tower: Vec3, placed: &Summary) -> f64 {
    let b: Reading = reader.read(
        tower,
        &LedgerSource { nodes: std::slice::from_ref(placed), rule: Rule::Multipole },
        READOUT,
    );
    b.lower.abs() + b.upper.abs()
}

#[cfg(test)]
mod tests;
