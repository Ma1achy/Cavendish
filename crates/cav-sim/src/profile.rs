//! A 2-D profile as plain data, and the solids made from one (TASK-S6-06): the scene's `Extrude`,
//! `Revolve` and `Sweep` shapes carry a [`ProfileSpec`].
//!
//! A profile is an outline with holes, in the profile's own plane, metres. The outline is a
//! polygon, a circle, a rounded rectangle or a closed Catmull–Rom curve; each hole is any of the
//! same. What the plane's two axes mean depends on the solid: for `Extrude` they are the two axes
//! across the extrusion's axis (axis `Z`: x and y), for `Revolve` they are the distance from the
//! axis and the position along it, for `Sweep` they are the plane across the path. A bad profile
//! (open, self-intersecting, of no area, a hole outside or touching) is refused in words, with the
//! path of the field at fault. The geometry is in [`cav_core::voxel::profiled`].

use cav_core::Vec3;
use cav_core::voxel::profiled::{self, MAX_HOLES, MAX_PROFILE_POINTS, Outline, Profile};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::shape::{MAX_SIZE, Vertex};

/// The default chords a Catmull–Rom span is flattened to.
const fn default_per_span() -> u8 {
    16
}

/// The default centre of a circle or rounded rectangle: the profile's origin.
const fn origin() -> Point2 {
    Point2([0.0, 0.0])
}

/// A point of a profile's plane: `[x, y]`, metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
#[schemars(extend("x-unit" = "m"))]
pub struct Point2(pub [f64; 2]);

/// One closed outline of a profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum OutlineSpec {
    /// A simple polygon: its corners in order (either way round), each once; it closes itself.
    Polygon {
        /// The corners; from 3 to 4,096 (the whole profile), each coordinate within ±1e3 m.
        #[schemars(length(min = 3, max = 4096))]
        points: Vec<Point2>,
    },
    /// A circle.
    Circle {
        /// Its middle, metres (default the profile's origin).
        #[serde(default = "origin")]
        centre: Point2,
        /// Metres.
        #[schemars(range(max = 1.0e3), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        radius: f64,
    },
    /// A rectangle with quarter-circle corners (sharp when `corner` is 0).
    RoundedRect {
        /// Its middle, metres (default the profile's origin).
        #[serde(default = "origin")]
        centre: Point2,
        /// Its width and height, metres; each above 0.
        #[schemars(extend("x-unit" = "m"))]
        size: [f64; 2],
        /// The corners' radius, metres: from 0 to half the shorter side.
        #[serde(default)]
        #[schemars(range(min = 0.0, max = 1.0e3))]
        #[schemars(extend("x-unit" = "m"))]
        corner: f64,
    },
    /// A closed Catmull–Rom curve through the points, flattened to `per_span` chords between
    /// neighbours; that polygon is the outline (its chord error is `L²κ/8n²` for a span of length
    /// `L`, curvature `κ`, `n` chords).
    CatmullRom {
        /// The points the curve passes through; from 3 to 256.
        #[schemars(length(min = 3, max = 256))]
        points: Vec<Point2>,
        /// Chords a span between neighbours is flattened to, from 2 to 64 (default 16).
        #[serde(default = "default_per_span")]
        #[schemars(range(min = 2, max = 64))]
        #[schemars(extend("x-unit" = "1"))]
        per_span: u8,
    },
}

/// A 2-D profile: an outline with holes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileSpec {
    /// The outline.
    pub outline: OutlineSpec,
    /// Holes in it, each wholly inside the outline and clear of the others: at most 64.
    #[serde(default)]
    #[schemars(length(max = 64))]
    pub holes: Vec<OutlineSpec>,
}

impl OutlineSpec {
    /// The core outline, or the reason in words (the field's path under `at`).
    fn build(&self, at: &str) -> Result<Outline, String> {
        let coordinate = |p: &Point2| p.0.iter().all(|c| c.is_finite() && c.abs() <= MAX_SIZE);
        let bound = |name: &str, p: &Point2| -> Result<(), String> {
            coordinate(p)
                .then_some(())
                .ok_or_else(|| format!("{at}.{name}: every coordinate within ±{MAX_SIZE} m"))
        };
        let size = |name: &str, v: f64| -> Result<(), String> {
            (v.is_finite() && v > 0.0 && v <= MAX_SIZE)
                .then_some(())
                .ok_or_else(|| format!("{at}.{name}: {v} m must be above 0 and at most {MAX_SIZE}"))
        };
        Ok(match self {
            Self::Polygon { points } => {
                points.iter().try_for_each(|p| bound("Polygon.points", p))?;
                Outline::Polygon(points.iter().map(|p| p.0).collect())
            }
            Self::Circle { centre, radius } => {
                bound("Circle.centre", centre)?;
                size("Circle.radius", *radius)?;
                Outline::circle(centre.0, *radius)
            }
            Self::RoundedRect { centre, size: s, corner } => {
                bound("RoundedRect.centre", centre)?;
                size("RoundedRect.size", s[0])?;
                size("RoundedRect.size", s[1])?;
                if !(corner.is_finite() && *corner >= 0.0 && *corner <= 0.5 * s[0].min(s[1])) {
                    return Err(format!(
                        "{at}.RoundedRect.corner: {corner} m must be from 0 to half the shorter side ({} m)",
                        0.5 * s[0].min(s[1])
                    ));
                }
                Outline::rectangle(centre.0, [0.5 * s[0], 0.5 * s[1]], *corner)
            }
            Self::CatmullRom { points, per_span } => {
                points.iter().try_for_each(|p| bound("CatmullRom.points", p))?;
                if !(3..=256).contains(&points.len()) {
                    return Err(format!("{at}.CatmullRom.points: {} points; from 3 to 256", points.len()));
                }
                if !(2..=64).contains(per_span) {
                    return Err(format!("{at}.CatmullRom.per_span: {per_span} must be from 2 to 64"));
                }
                let pts: Vec<[f64; 2]> = points.iter().map(|p| p.0).collect();
                Outline::Polygon(profiled::catmull_rom(&pts, usize::from(*per_span), true))
            }
        })
    }
}

impl ProfileSpec {
    /// A profile of one polygon.
    #[must_use]
    pub fn polygon(points: &[[f64; 2]]) -> Self {
        Self {
            outline: OutlineSpec::Polygon { points: points.iter().map(|p| Point2(*p)).collect() },
            holes: Vec::new(),
        }
    }

    /// A profile of one circle about the origin.
    #[must_use]
    pub const fn circle(radius: f64) -> Self {
        Self { outline: OutlineSpec::Circle { centre: origin(), radius }, holes: Vec::new() }
    }

    /// The profile, checked.
    ///
    /// # Errors
    /// In words, the field's path under `at` and what is wrong: a number out of range, an open,
    /// zero-area or self-intersecting outline, a hole outside or touching (see
    /// [`Profile::new`]).
    pub fn build(&self, at: &str) -> Result<Profile, String> {
        if self.holes.len() > MAX_HOLES {
            return Err(format!("{at}.holes: {} holes; at most {MAX_HOLES}", self.holes.len()));
        }
        let corners = |o: &OutlineSpec| match o {
            OutlineSpec::Polygon { points } | OutlineSpec::CatmullRom { points, .. } => points.len(),
            _ => 0,
        };
        let total = corners(&self.outline) + self.holes.iter().map(corners).sum::<usize>();
        if total > MAX_PROFILE_POINTS {
            return Err(format!("{at}: {total} points in the profile; at most {MAX_PROFILE_POINTS}"));
        }
        let outer = self.outline.build(&format!("{at}.outline"))?;
        let holes = self
            .holes
            .iter()
            .enumerate()
            .map(|(i, h)| h.build(&format!("{at}.holes[{i}]")))
            .collect::<Result<Vec<_>, _>>()?;
        Profile::new(outer, holes).map_err(|e| format!("{at}: {}", e.0))
    }
}

/// How the points of a sweep's path are joined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum PathCurve {
    /// Straight segments between the points, joined by mitres.
    #[default]
    Polyline,
    /// A Catmull–Rom curve through the points (open: the end points are repeated), flattened to
    /// `per_span` straight segments between neighbours.
    CatmullRom,
}

/// The path a profile is swept along, in the body's frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SweepPath {
    /// The points, metres from the body's position: from 2 to 513 (a polyline), each coordinate
    /// within ±1e3 m. The profile's origin rides the path.
    #[schemars(length(min = 2, max = 513))]
    pub points: Vec<Vertex>,
    /// How they are joined.
    #[serde(default)]
    pub curve: PathCurve,
    /// For a Catmull–Rom curve: segments between neighbours, from 1 to 64 (default 16). The path
    /// may not have more than 512 segments in all.
    #[serde(default = "default_per_span")]
    #[schemars(range(min = 1, max = 64))]
    #[schemars(extend("x-unit" = "1"))]
    pub per_span: u8,
}

impl SweepPath {
    /// A straight or bent path through `points`.
    #[must_use]
    pub fn polyline(points: &[[f64; 3]]) -> Self {
        Self { points: points.iter().map(|p| Vertex(*p)).collect(), curve: PathCurve::Polyline, per_span: 16 }
    }

    /// The vertices of the path as the sweep takes them (a curve flattened), metres.
    ///
    /// # Errors
    /// In words, a number out of range or a path of more than 512 segments.
    pub fn vertices(&self, at: &str) -> Result<Vec<Vec3>, String> {
        if self.points.iter().any(|p| p.0.iter().any(|c| !(c.is_finite() && c.abs() <= MAX_SIZE))) {
            return Err(format!("{at}.points: every coordinate within ±{MAX_SIZE} m"));
        }
        if self.points.len() < 2 {
            return Err(format!(
                "{at}.points: a path needs at least 2 points, this has {}",
                self.points.len()
            ));
        }
        let points: Vec<[f64; 3]> = self.points.iter().map(|p| p.0).collect();
        let flat = match self.curve {
            PathCurve::Polyline => points,
            PathCurve::CatmullRom => {
                if !(1..=64).contains(&self.per_span) {
                    return Err(format!("{at}.per_span: {} must be from 1 to 64", self.per_span));
                }
                // A curve's chords are counted before it is flattened.
                if (points.len() - 1) * usize::from(self.per_span) > profiled::MAX_SWEEP_SEGMENTS {
                    return Err(format!(
                        "{at}: {} points of {} chords each make more than {} segments",
                        points.len(),
                        self.per_span,
                        profiled::MAX_SWEEP_SEGMENTS
                    ));
                }
                profiled::catmull_rom(&points, usize::from(self.per_span), false)
            }
        };
        if flat.len() > profiled::MAX_SWEEP_SEGMENTS + 1 {
            return Err(format!(
                "{at}.points: {} segments in the path; at most {}",
                flat.len() - 1,
                profiled::MAX_SWEEP_SEGMENTS
            ));
        }
        Ok(flat.into_iter().map(Vec3::from_array).collect())
    }
}
