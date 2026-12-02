//! A [`Profile`] swept along a polyline path (TASK-S6-06).
//!
//! The profile's origin rides the path. Along each straight segment the profile is in the plane
//! across the segment, with axes `(u, v)` that are carried from segment to segment by the minimal
//! rotation taking one direction to the next (parallel transport: no twist). Each segment's solid
//! is the prism of the profile along it, cut at its two ends by **mitre planes**: through the path
//! point, with the normal along the bisector of the two directions (the first and last ends are
//! cut square). A point of a mitre plane has the same profile coordinates from both sides (the
//! rotation maps one side's cross-section to the other's; see the test
//! `the_two_sides_of_a_mitre_agree`), so the pieces fit with no gap and no overlap. The solid is
//! the union of the pieces; a curve (Catmull–Rom) is flattened to such a path first by the caller.
//!
//! A sweep is refused, in words, where it would fold or overlap itself: a bend sharper than a
//! right angle, two neighbouring mitres that meet inside the segment (the profile too big for the
//! bend), a segment of no length, or two parts of the path that are not neighbours coming within
//! 2√2 times the profile's reach of each other (unless they are the same gentle bend: within π
//! times the reach of each other along the path and turning through at most a right angle).

use super::super::shape::{Cover, Shape};
use super::super::{Aabb, Vec3};
use super::{MARGIN, Profile, ProfileError, Raw, reach_of};

/// The most segments a sweep's path may have (a curve flattened counts its chords).
pub const MAX_SWEEP_SEGMENTS: usize = 512;

/// A polynomial in the profile's `(x, y)` of degree at most 4: `c[i][j]` is the coefficient of
/// `x^i y^j`.
#[derive(Clone, Copy)]
struct Poly([[f64; 5]; 5]);

impl Poly {
    const ZERO: Self = Self([[0.0; 5]; 5]);

    fn constant(c: f64) -> Self {
        let mut p = Self::ZERO;
        p.0[0][0] = c;
        p
    }

    fn linear(c: f64, x: f64, y: f64) -> Self {
        let mut p = Self::constant(c);
        p.0[1][0] = x;
        p.0[0][1] = y;
        p
    }

    fn add(self, o: Self) -> Self {
        let mut p = self;
        for i in 0..5 {
            for j in 0..5 {
                p.0[i][j] += o.0[i][j];
            }
        }
        p
    }

    fn scale(self, k: f64) -> Self {
        let mut p = self;
        for row in &mut p.0 {
            for c in row {
                *c *= k;
            }
        }
        p
    }

    fn mul(self, o: Self) -> Self {
        let mut p = Self::ZERO;
        for i1 in 0..5 {
            for j1 in 0..5 {
                if self.0[i1][j1] == 0.0 {
                    continue;
                }
                for i2 in 0..5 - i1 {
                    for j2 in 0..5 - j1 {
                        p.0[i1 + i2][j1 + j2] += self.0[i1][j1] * o.0[i2][j2];
                    }
                }
            }
        }
        p
    }

    /// The integral over the profile whose moments `m` are given.
    fn integral(&self, m: &[[f64; 5]; 5]) -> f64 {
        let mut s = 0.0;
        for i in 0..5 {
            for j in 0..5 - i {
                s += self.0[i][j] * m[i][j];
            }
        }
        s
    }
}

/// One straight piece of the path.
#[derive(Clone, Debug, PartialEq)]
struct Segment {
    /// Its start, metres.
    start: Vec3,
    /// Its end.
    end: Vec3,
    /// The unit direction.
    t: Vec3,
    /// The profile's axes across it.
    u: Vec3,
    v: Vec3,
    /// The unit normals of the mitre planes at the start and end (along the path).
    ma: Vec3,
    mb: Vec3,
    /// A box holding the piece.
    lo: Vec3,
    hi: Vec3,
}

/// A profile swept along a path.
#[derive(Clone, Debug, PartialEq)]
pub struct Swept {
    profile: Profile,
    segments: Vec<Segment>,
    lo: Vec3,
    hi: Vec3,
}

/// `p` rotated about the unit `axis` by the angle whose cosine and sine are `c` and `s`.
fn rotated(p: Vec3, axis: Vec3, c: f64, s: f64) -> Vec3 {
    p * c + axis.cross(p) * s + axis * (axis.dot(p) * (1.0 - c))
}

impl Swept {
    /// The profile swept along the polyline through `points` (metres, the body's frame). The first
    /// profile axis `u` starts along the body axis that the first direction is least along
    /// (x, then y, then z on ties), made perpendicular to the direction, and `v = t × u`.
    ///
    /// # Errors
    /// In words, naming the point: fewer than two points; a segment with no length; a bend of
    /// more than a right angle; a profile too big for the bend (neighbouring mitres meeting inside
    /// a segment); two parts of the path closer than 2√2 times the profile's reach (unless the
    /// same gentle bend: within π times the reach along the path and turning through at most a
    /// right angle); more than [`MAX_SWEEP_SEGMENTS`] segments; a coordinate that is not finite.
    pub fn new(profile: Profile, points: &[Vec3]) -> Result<Self, ProfileError> {
        let n = points.len();
        if n < 2 {
            return Err(ProfileError("a path needs at least 2 points".into()));
        }
        if n - 1 > MAX_SWEEP_SEGMENTS {
            return Err(ProfileError(format!(
                "{} segments in the path; at most {MAX_SWEEP_SEGMENTS}",
                n - 1
            )));
        }
        if points.iter().any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite()) {
            return Err(ProfileError("a path point is not a finite number".into()));
        }
        let total: f64 = points.windows(2).map(|w| (w[1] - w[0]).length()).sum();
        let mut dirs = Vec::with_capacity(n - 1);
        let mut lengths = Vec::with_capacity(n - 1);
        for (i, w) in points.windows(2).enumerate() {
            let d = w[1] - w[0];
            let len = d.length();
            if len.is_nan() || len <= 1e-9 * total {
                return Err(ProfileError(format!(
                    "path points {i} and {} are the same point (no segment)",
                    i + 1
                )));
            }
            dirs.push(d * (1.0 / len));
            lengths.push(len);
        }
        let reach = profile.reach();
        // The half-angle tangent at each interior point: the mitre's reach along the segment is
        // `reach × tan(φ/2)`.
        let mut tan_half = vec![0.0; n];
        for i in 1..n - 1 {
            let c = dirs[i - 1].dot(dirs[i]);
            if c < 0.0 {
                return Err(ProfileError(format!(
                    "the path turns by more than a right angle at point {i}; round the corner with more points"
                )));
            }
            // tan(φ/2) = sin φ / (1 + cos φ).
            tan_half[i] = dirs[i - 1].cross(dirs[i]).length() / (1.0 + c);
        }
        for i in 0..n - 1 {
            let (a, b) = (tan_half[i], tan_half[i + 1]);
            if reach * (a + b) > lengths[i] {
                return Err(ProfileError(format!(
                    "the sweep folds on itself between points {i} and {}: the profile reaches {reach} m, so its \
                     mitres at the bends meet inside the {} m segment; shrink the profile or add points to round \
                     the bend",
                    i + 1,
                    lengths[i]
                )));
            }
        }
        // Frames by parallel transport.
        let t0 = dirs[0];
        let axis = if t0.x.abs() <= t0.y.abs() && t0.x.abs() <= t0.z.abs() {
            Vec3::X
        } else if t0.y.abs() <= t0.z.abs() {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let mut u = (axis - t0 * axis.dot(t0)).normalised();
        let mut segments = Vec::with_capacity(n - 1);
        let (plo, phi) = profile.bounds();
        for i in 0..n - 1 {
            let t = dirs[i];
            if i > 0 {
                let c = dirs[i - 1].dot(t);
                let k = dirs[i - 1].cross(t);
                let s = k.length();
                if s > 0.0 {
                    u = rotated(u, k * (1.0 / s), c, s);
                }
                u = (u - t * u.dot(t)).normalised();
            }
            let v = t.cross(u);
            let mitre = |a: Vec3, b: Vec3| (a + b).normalised();
            let ma = if i == 0 { t } else { mitre(dirs[i - 1], t) };
            let mb = if i == n - 2 { t } else { mitre(t, dirs[i + 1]) };
            let (start, end) = (points[i], points[i + 1]);
            let mut seg = Segment { start, end, t, u, v, ma, mb, lo: start, hi: start };
            let (mut lo, mut hi) =
                (Vec3::new(f64::MAX, f64::MAX, f64::MAX), Vec3::new(f64::MIN, f64::MIN, f64::MIN));
            // The corners of the prism between the two mitre planes over the profile's box.
            for (x, y) in [(plo[0], plo[1]), (phi[0], plo[1]), (plo[0], phi[1]), (phi[0], phi[1])] {
                for (at, m) in [(start, ma), (end, mb)] {
                    let q = at + u * x + v * y;
                    // Back along `t` to the mitre plane through `at`.
                    let p = q - t * (m.dot(q - at) / m.dot(t));
                    lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
                    hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
                }
            }
            let pad = MARGIN * (reach + total);
            seg.lo = lo - Vec3::new(pad, pad, pad);
            seg.hi = hi + Vec3::new(pad, pad, pad);
            segments.push(seg);
        }
        // Two pieces cannot meet while their segments are more than 2√2 × reach apart (a mitred
        // piece reaches up to √2 × reach from its segment). Pairs are tested unless they are the
        // same gentle bend: within π × reach of each other along the path *and* turning through at
        // most a right angle between them. The fold check alone does not bound a pair that close:
        // it lets three bends of 90°, 53° and 90° (233° in all) sit in a window under π × reach,
        // whose first and last pieces then cross (TASK-S6-06's second review, N1). Where this is
        // conservative, it refuses a legal bend: a circular-arc tube of bend radius under 2 × reach
        // is refused once the arc passes about 120°.
        let apart = 2.0 * std::f64::consts::SQRT_2 * reach;
        let gap = std::f64::consts::PI * reach;
        let mut before = vec![0.0; n];
        let mut turned = vec![0.0; n];
        for i in 1..n {
            before[i] = before[i - 1] + lengths[i - 1];
            if i < n - 1 {
                let c = dirs[i - 1].dot(dirs[i]);
                turned[i] = turned[i - 1] + dirs[i - 1].cross(dirs[i]).length().atan2(c);
            }
        }
        for i in 0..n - 1 {
            for j in i + 2..n - 1 {
                // From the end of segment i to the start of segment j: the length of path between
                // them, and the turning at the joints between (joints i + 1 to j).
                let same_bend =
                    before[j] - before[i + 1] < gap && turned[j] - turned[i] <= std::f64::consts::FRAC_PI_2;
                if same_bend {
                    continue;
                }
                let d = segment_distance(points[i], points[i + 1], points[j], points[j + 1]);
                if d < apart {
                    return Err(ProfileError(format!(
                        "the sweep overlaps itself: path segments {i} and {j} are {d} m apart, less than \
                         2√2 × the profile's reach ({apart} m; the reach is {reach} m)"
                    )));
                }
            }
        }
        let lo = segments
            .iter()
            .fold(segments[0].lo, |a, s| Vec3::new(a.x.min(s.lo.x), a.y.min(s.lo.y), a.z.min(s.lo.z)));
        let hi = segments
            .iter()
            .fold(segments[0].hi, |a, s| Vec3::new(a.x.max(s.hi.x), a.y.max(s.hi.y), a.z.max(s.hi.z)));
        Ok(Self { profile, segments, lo, hi })
    }

    /// The path's points, metres.
    #[must_use]
    pub fn points(&self) -> Vec<Vec3> {
        let mut p: Vec<Vec3> = self.segments.iter().map(|s| s.start).collect();
        p.push(self.segments[self.segments.len() - 1].end);
        p
    }

    /// The profile's axes `(u, v)` across each segment, for drawing and tests.
    #[must_use]
    pub fn frames(&self) -> Vec<(Vec3, Vec3)> {
        self.segments.iter().map(|s| (s.u, s.v)).collect()
    }

    fn raw(&self) -> Raw {
        let m = self.profile.moments();
        let mut total = Raw { volume: 0.0, first: [0.0; 3], second: [[0.0; 3]; 3] };
        for s in &self.segments {
            let len = (s.end - s.start).length();
            // The distance along the segment from the start to a mitre plane, over the profile
            // point (x, y): `s_a = −(ma · (x u + y v)) / (ma · t)`, and the end likewise from `end`.
            let plane = |m: Vec3| {
                let k = -1.0 / m.dot(s.t);
                (k * m.dot(s.u), k * m.dot(s.v))
            };
            let (ax, ay) = plane(s.ma);
            let (bx, by) = plane(s.mb);
            let sa = Poly::linear(0.0, ax, ay);
            let sb = Poly::linear(len, bx, by);
            let ell = sb.add(sa.scale(-1.0));
            let sq = sb.mul(sb).add(sa.mul(sa).scale(-1.0)).scale(0.5);
            let cube = sb.mul(sb).mul(sb).add(sa.mul(sa).mul(sa).scale(-1.0)).scale(1.0 / 3.0);
            // The point on the axis plus the profile offset, per body axis.
            let q: Vec<Poly> = (0..3)
                .map(|k| {
                    let (u, v, p) = (
                        [s.u.x, s.u.y, s.u.z][k],
                        [s.v.x, s.v.y, s.v.z][k],
                        [s.start.x, s.start.y, s.start.z][k],
                    );
                    Poly::linear(p, u, v)
                })
                .collect();
            let t = [s.t.x, s.t.y, s.t.z];
            total.volume += ell.integral(m);
            for a in 0..3 {
                total.first[a] += q[a].mul(ell).add(sq.scale(t[a])).integral(m);
                for b in 0..3 {
                    let term = q[a]
                        .mul(q[b])
                        .mul(ell)
                        .add(q[a].scale(t[b]).add(q[b].scale(t[a])).mul(sq))
                        .add(cube.scale(t[a] * t[b]));
                    total.second[a][b] += term.integral(m);
                }
            }
        }
        total
    }
}

/// The shortest distance between the segments `a0`–`a1` and `b0`–`b1`, metres.
fn segment_distance(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> f64 {
    let (d1, d2, r) = (a1 - a0, b1 - b0, a0 - b0);
    let (a, e, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let (c, b) = (d1.dot(r), d1.dot(d2));
    let denom = a * e - b * b;
    let mut s = if denom > 0.0 { ((b * f - c * e) / denom).clamp(0.0, 1.0) } else { 0.0 };
    let mut t = (b * s + f) / e;
    if t < 0.0 {
        t = 0.0;
        s = (-c / a).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((b - c) / a).clamp(0.0, 1.0);
    }
    ((a0 + d1 * s) - (b0 + d2 * t)).length()
}

impl Shape for Swept {
    fn bounds(&self) -> Aabb {
        Aabb::new(self.lo, self.hi)
    }

    fn contains(&self, p: Vec3) -> bool {
        self.segments.iter().any(|s| {
            if p.x < s.lo.x || p.y < s.lo.y || p.z < s.lo.z || p.x > s.hi.x || p.y > s.hi.y || p.z > s.hi.z {
                return false;
            }
            let d = p - s.start;
            d.dot(s.ma) >= 0.0
                && (p - s.end).dot(s.mb) <= 0.0
                && self.profile.contains([d.dot(s.u), d.dot(s.v)])
        })
    }

    fn cover(&self, b: &Aabb) -> Cover {
        let slack = MARGIN * (self.hi - self.lo).length() + MARGIN * reach_of(b);
        let corners: Vec<Vec3> = (0..8)
            .map(|i| {
                Vec3::new(
                    if i & 1 == 0 { b.lo.x } else { b.hi.x },
                    if i & 2 == 0 { b.lo.y } else { b.hi.y },
                    if i & 4 == 0 { b.lo.z } else { b.hi.z },
                )
            })
            .collect();
        let mut maybe = false;
        for s in &self.segments {
            if b.hi.x < s.lo.x
                || b.hi.y < s.lo.y
                || b.hi.z < s.lo.z
                || b.lo.x > s.hi.x
                || b.lo.y > s.hi.y
                || b.lo.z > s.hi.z
            {
                continue;
            }
            let (mut before, mut after, mut inside) = (true, true, true);
            let ([mut ulo, mut vlo], [mut uhi, mut vhi]) = ([f64::MAX; 2], [f64::MIN; 2]);
            for c in &corners {
                let (da, db) = ((*c - s.start).dot(s.ma), (*c - s.end).dot(s.mb));
                before &= da < -slack;
                after &= db > slack;
                inside &= da > slack && db < -slack;
                let d = *c - s.start;
                let (x, y) = (d.dot(s.u), d.dot(s.v));
                (ulo, uhi, vlo, vhi) = (ulo.min(x), uhi.max(x), vlo.min(y), vhi.max(y));
            }
            if before || after {
                continue;
            }
            match self.profile.rect([ulo, vlo], [uhi, vhi], slack) {
                Cover::Outside => {}
                Cover::Inside if inside => return Cover::Inside,
                _ => maybe = true,
            }
        }
        if maybe { Cover::Mixed } else { Cover::Outside }
    }

    fn volume(&self) -> f64 {
        self.raw().volume
    }

    fn centroid(&self) -> Vec3 {
        self.raw().centroid()
    }

    fn second_moments(&self) -> [f64; 6] {
        self.raw().about_centroid()
    }
}
