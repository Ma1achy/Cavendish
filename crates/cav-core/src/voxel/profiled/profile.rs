//! A 2-D profile: the cross-section that [`super::Extruded`], [`super::Lathe`] and [`super::Swept`]
//! carry (TASK-S6-06).
//!
//! A profile is an *outline* with holes. An outline is a simple polygon, or a *rounded rectangle*
//! (a rectangle of half sides `inner` grown by `radius`; with `inner = 0` it is a circle). The
//! circle and the rounded rectangle are exact, not polygons: their inside test is a distance, and
//! their moments are Green integrals along arcs. A closed Catmull–Rom curve is not an outline of
//! its own: [`catmull_rom`] flattens it into a polygon, and that polygon *is* the profile (its
//! chord error against the smooth curve is `L²κ/(8n²)` for a span of length `L`, curvature `κ`
//! and `n` chords, which the caller chooses).
//!
//! Frame: the profile's own plane, coordinates `(x, y)` in metres; what they mean in a body
//! (across and along an axis) is up to the solid that carries it. Every outline and hole is
//! checked when the profile is made, and refused in words if it is open, too small to hold area,
//! self-intersecting, or if a hole touches the outline or another hole.

use super::super::shape::Cover;
use crate::trig::sin_cos_turns;

/// The most holes a profile may have.
pub const MAX_HOLES: usize = 64;
/// The most corners a profile may have, outline and holes together.
pub const MAX_PROFILE_POINTS: usize = 4_096;

/// Chords per quarter turn when an arc is flattened to check a profile (not to read it).
const CHECK_ARC: usize = 16;

/// What an outline says about a rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rel {
    /// Every point of the rectangle is inside, by more than the slack.
    In,
    /// No point of it is inside, by more than the slack.
    Out,
    /// Neither is known.
    Mix,
}

/// One closed outline.
#[derive(Clone, Debug, PartialEq)]
pub enum Outline {
    /// A simple polygon: its corners in order (either way round), each given once; it closes
    /// itself.
    Polygon(Vec<[f64; 2]>),
    /// The rectangle `centre ± inner` grown by `radius` (every point within `radius` of it): a
    /// circle when `inner` is `[0, 0]`, a rectangle with quarter-circle corners otherwise.
    Rounded {
        /// The middle, metres.
        centre: [f64; 2],
        /// Half the sides of the rectangle that is grown, metres; each at least 0.
        inner: [f64; 2],
        /// How far it is grown, metres; positive.
        radius: f64,
    },
}

impl Outline {
    /// A circle of `radius` about `centre`.
    #[must_use]
    pub const fn circle(centre: [f64; 2], radius: f64) -> Self {
        Self::Rounded { centre, inner: [0.0, 0.0], radius }
    }

    /// A rectangle of full sides `2·half` about `centre` with corners rounded by `corner` (0 for
    /// sharp corners, which makes it a polygon).
    #[must_use]
    pub fn rectangle(centre: [f64; 2], half: [f64; 2], corner: f64) -> Self {
        if corner > 0.0 {
            Self::Rounded { centre, inner: [half[0] - corner, half[1] - corner], radius: corner }
        } else {
            let [cx, cy] = centre;
            let [hx, hy] = half;
            Self::Polygon(vec![
                [cx - hx, cy - hy],
                [cx + hx, cy - hy],
                [cx + hx, cy + hy],
                [cx - hx, cy + hy],
            ])
        }
    }

    /// The box `[lo, hi]` holding it.
    fn bounds(&self) -> ([f64; 2], [f64; 2]) {
        match self {
            Self::Polygon(p) => {
                let mut lo = p[0];
                let mut hi = p[0];
                for q in p {
                    for k in 0..2 {
                        lo[k] = lo[k].min(q[k]);
                        hi[k] = hi[k].max(q[k]);
                    }
                }
                (lo, hi)
            }
            Self::Rounded { centre, inner, radius } => (
                [centre[0] - inner[0] - radius, centre[1] - inner[1] - radius],
                [centre[0] + inner[0] + radius, centre[1] + inner[1] + radius],
            ),
        }
    }

    /// The farthest the outline reaches from the origin, metres.
    fn reach(&self) -> f64 {
        match self {
            Self::Polygon(p) => p.iter().map(|q| q[0].hypot(q[1])).fold(0.0, f64::max),
            Self::Rounded { centre, inner, radius } => {
                (centre[0].abs() + inner[0]).hypot(centre[1].abs() + inner[1]) + radius
            }
        }
    }

    /// The outline as a polygon, an arc as chords, anticlockwise: for the checks only.
    fn flattened(&self) -> Vec<[f64; 2]> {
        match self {
            Self::Polygon(p) => oriented(p),
            Self::Rounded { centre, inner, radius } => {
                let mut out = Vec::with_capacity(4 * (CHECK_ARC + 1));
                // The four corners' centres, anticlockwise from the lower right.
                let corners = [
                    [inner[0], -inner[1]],
                    [inner[0], inner[1]],
                    [-inner[0], inner[1]],
                    [-inner[0], -inner[1]],
                ];
                for (q, c) in corners.iter().enumerate() {
                    for s in 0..=CHECK_ARC {
                        let turn = 0.25 * (q as f64 - 1.0) + 0.25 * s as f64 / CHECK_ARC as f64;
                        let (sin, cos) = sin_cos_turns(turn);
                        out.push([centre[0] + c[0] + radius * cos, centre[1] + c[1] + radius * sin]);
                    }
                }
                if inner[0] == 0.0 && inner[1] == 0.0 {
                    // A circle's corners are one point each: keep every second set.
                    out.dedup_by(|a, b| a[0] == b[0] && a[1] == b[1]);
                }
                out
            }
        }
    }

    /// Whether `p` is inside or on the outline.
    fn contains_closed(&self, p: [f64; 2]) -> bool {
        match self {
            Self::Polygon(pts) => polygon_side(pts, p, true),
            Self::Rounded { centre, inner, radius } => {
                let dx = ((p[0] - centre[0]).abs() - inner[0]).max(0.0);
                let dy = ((p[1] - centre[1]).abs() - inner[1]).max(0.0);
                dx * dx + dy * dy <= radius * radius
            }
        }
    }

    /// Whether `p` is strictly inside the outline.
    fn contains_open(&self, p: [f64; 2]) -> bool {
        match self {
            Self::Polygon(pts) => polygon_side(pts, p, false),
            Self::Rounded { centre, inner, radius } => {
                let dx = ((p[0] - centre[0]).abs() - inner[0]).max(0.0);
                let dy = ((p[1] - centre[1]).abs() - inner[1]).max(0.0);
                dx * dx + dy * dy < radius * radius
            }
        }
    }

    /// What the outline says about the rectangle `[lo, hi]` grown by `slack`.
    fn rect(&self, lo: [f64; 2], hi: [f64; 2], slack: f64) -> Rel {
        match self {
            Self::Polygon(pts) => {
                let (blo, bhi) = self.bounds();
                if hi[0] < blo[0] - slack
                    || lo[0] > bhi[0] + slack
                    || hi[1] < blo[1] - slack
                    || lo[1] > bhi[1] + slack
                {
                    return Rel::Out;
                }
                let (glo, ghi) = ([lo[0] - slack, lo[1] - slack], [hi[0] + slack, hi[1] + slack]);
                for (i, a) in pts.iter().enumerate() {
                    let b = pts[(i + 1) % pts.len()];
                    if segment_meets_rect(*a, b, glo, ghi) {
                        return Rel::Mix;
                    }
                }
                // No edge comes near the rectangle: it is wholly in or wholly out.
                let middle = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
                if polygon_side(pts, middle, true) { Rel::In } else { Rel::Out }
            }
            Self::Rounded { centre, inner, radius } => {
                // The rectangle's distance from the inner rectangle, nearest and farthest: the
                // set is the points within `radius` of the inner rectangle, which is convex.
                let mid = [0.5 * (lo[0] + hi[0]) - centre[0], 0.5 * (lo[1] + hi[1]) - centre[1]];
                let half = [0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1])];
                let gap = |k: usize| (mid[k].abs() - inner[k] - half[k]).max(0.0);
                let near = gap(0).hypot(gap(1));
                let mut far: f64 = 0.0;
                for sx in [-1.0, 1.0] {
                    for sy in [-1.0, 1.0] {
                        let dx = ((mid[0] + sx * half[0]).abs() - inner[0]).max(0.0);
                        let dy = ((mid[1] + sy * half[1]).abs() - inner[1]).max(0.0);
                        far = far.max(dx.hypot(dy));
                    }
                }
                if near > radius + slack {
                    Rel::Out
                } else if far < radius - slack {
                    Rel::In
                } else {
                    Rel::Mix
                }
            }
        }
    }

    /// `∫ x^i y^j dA` for `i + j ≤ 4`, over the outline taken anticlockwise (positive area).
    fn moments(&self) -> [[f64; 5]; 5] {
        let mut m = [[0.0; 5]; 5];
        match self {
            Self::Polygon(pts) => {
                let pts = oriented(pts);
                let line = gauss_legendre(4);
                for (i, a) in pts.iter().enumerate() {
                    let b = pts[(i + 1) % pts.len()];
                    green(
                        &mut m,
                        &line,
                        |t| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])],
                        b[1] - a[1],
                    );
                }
            }
            Self::Rounded { centre, inner, radius } => {
                let nodes = gauss_legendre(16);
                let line = gauss_legendre(4);
                let corners = [
                    [inner[0], -inner[1]],
                    [inner[0], inner[1]],
                    [-inner[0], inner[1]],
                    [-inner[0], -inner[1]],
                ];
                for q in 0..4 {
                    // The arc of corner `q`, then the straight side to the next corner.
                    let c = [centre[0] + corners[q][0], centre[1] + corners[q][1]];
                    let start = 0.25 * (q as f64 - 1.0);
                    let r = *radius;
                    green_arc(&mut m, &nodes, c, r, start);
                    let end =
                        [c[0] + r * sin_cos_turns(start + 0.25).1, c[1] + r * sin_cos_turns(start + 0.25).0];
                    let n = corners[(q + 1) % 4];
                    let next = [centre[0] + n[0], centre[1] + n[1]];
                    let nstart = 0.25 * ((q + 1) as f64 - 1.0);
                    let to = [next[0] + r * sin_cos_turns(nstart).1, next[1] + r * sin_cos_turns(nstart).0];
                    green(
                        &mut m,
                        &line,
                        |t| [end[0] + t * (to[0] - end[0]), end[1] + t * (to[1] - end[1])],
                        to[1] - end[1],
                    );
                }
            }
        }
        m
    }
}

/// `∮ x^(i+1) y^j / (i+1) dy` over one straight edge, added to `m[i][j]`: the point at `t ∈ [0, 1]`
/// is `at(t)` and `dy` is the edge's rise.
fn green(m: &mut [[f64; 5]; 5], rule: &[(f64, f64)], at: impl Fn(f64) -> [f64; 2], dy: f64) {
    for &(node, weight) in rule {
        let t = 0.5 * (node + 1.0);
        let [x, y] = at(t);
        for (i, row) in m.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate().take(5 - i) {
                *cell += 0.5 * weight * dy * x.powi(i as i32 + 1) * y.powi(j as i32) / (i as f64 + 1.0);
            }
        }
    }
}

/// The same along a quarter circle of radius `r` about `c` from `start` turns to `start + 0.25`.
fn green_arc(m: &mut [[f64; 5]; 5], rule: &[(f64, f64)], c: [f64; 2], r: f64, start: f64) {
    for &(node, weight) in rule {
        let turn = start + 0.125 * (node + 1.0);
        let (sin, cos) = sin_cos_turns(turn);
        let (x, y) = (c[0] + r * cos, c[1] + r * sin);
        // dy = r cos(φ) dφ, φ = 2π·turn, and `turn` runs over a quarter: dφ = 2π · 0.125 dnode.
        let dy = r * cos * 2.0 * std::f64::consts::PI * 0.125;
        for (i, row) in m.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate().take(5 - i) {
                *cell += weight * dy * x.powi(i as i32 + 1) * y.powi(j as i32) / (i as f64 + 1.0);
            }
        }
    }
}

/// The `n`-point Gauss–Legendre rule on `[−1, 1]`: `(node, weight)`. Newton's method from starting
/// points by [`crate::trig`], so the same bits on every platform.
#[must_use]
pub fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let mut x = -sin_cos_turns((k as f64 + 0.75) / (2.0 * n as f64 + 1.0)).1;
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for j in 2..=n {
                let p2 = ((2 * j - 1) as f64 * x * p1 - (j - 1) as f64 * p0) / j as f64;
                p0 = p1;
                p1 = p2;
            }
            if n == 1 {
                p0 = 1.0;
                p1 = x;
            }
            dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let step = p1 / dp;
            x -= step;
            if step.abs() < 1e-16 {
                break;
            }
        }
        out.push((x, 2.0 / ((1.0 - x * x) * dp * dp)));
    }
    out
}

/// The corners anticlockwise (reversed if they run clockwise).
fn oriented(p: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut v = p.to_vec();
    if signed_area(p) < 0.0 {
        v.reverse();
    }
    v
}

/// The shoelace area of a polygon: positive when anticlockwise.
fn signed_area(p: &[[f64; 2]]) -> f64 {
    let mut s = 0.0;
    for (i, a) in p.iter().enumerate() {
        let b = p[(i + 1) % p.len()];
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s
}

/// Which side of the polygon `p` is on: with `closed`, the boundary counts as inside; without, it
/// does not. By the crossing number with half-open edges.
fn polygon_side(pts: &[[f64; 2]], p: [f64; 2], closed: bool) -> bool {
    let mut inside = false;
    for (i, a) in pts.iter().enumerate() {
        let b = pts[(i + 1) % pts.len()];
        // On the edge: the cross product is exactly zero and `p` is between the ends.
        let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        if cross == 0.0
            && p[0] >= a[0].min(b[0])
            && p[0] <= a[0].max(b[0])
            && p[1] >= a[1].min(b[1])
            && p[1] <= a[1].max(b[1])
        {
            return closed;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) {
            // The edge crosses the horizontal through `p`: to its right?
            let x = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
            if p[0] < x {
                inside = !inside;
            }
        }
    }
    inside
}

/// Whether the segment `a`–`b` meets the rectangle `[lo, hi]` (Liang–Barsky).
fn segment_meets_rect(a: [f64; 2], b: [f64; 2], lo: [f64; 2], hi: [f64; 2]) -> bool {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for k in 0..2 {
        let d = b[k] - a[k];
        if d == 0.0 {
            if a[k] < lo[k] || a[k] > hi[k] {
                return false;
            }
        } else {
            let (mut s, mut e) = ((lo[k] - a[k]) / d, (hi[k] - a[k]) / d);
            if s > e {
                std::mem::swap(&mut s, &mut e);
            }
            t0 = t0.max(s);
            t1 = t1.min(e);
            if t0 > t1 {
                return false;
            }
        }
    }
    true
}

/// Whether the segments `a`–`b` and `c`–`d` meet (touching counts).
fn segments_meet(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let side =
        |p: [f64; 2], q: [f64; 2], r: [f64; 2]| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let on = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        r[0] >= p[0].min(q[0]) && r[0] <= p[0].max(q[0]) && r[1] >= p[1].min(q[1]) && r[1] <= p[1].max(q[1])
    };
    let (d1, d2, d3, d4) = (side(c, d, a), side(c, d, b), side(a, b, c), side(a, b, d));
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    (d1 == 0.0 && on(c, d, a))
        || (d2 == 0.0 && on(c, d, b))
        || (d3 == 0.0 && on(a, b, c))
        || (d4 == 0.0 && on(a, b, d))
}

/// Two polylines (closed) that meet anywhere, the first pair of edges found.
fn boundaries_meet(p: &[[f64; 2]], q: &[[f64; 2]]) -> Option<(usize, usize)> {
    for (i, a) in p.iter().enumerate() {
        let b = p[(i + 1) % p.len()];
        let (alo, ahi) = ([a[0].min(b[0]), a[1].min(b[1])], [a[0].max(b[0]), a[1].max(b[1])]);
        for (j, c) in q.iter().enumerate() {
            let d = q[(j + 1) % q.len()];
            if c[0].min(d[0]) > ahi[0]
                || c[0].max(d[0]) < alo[0]
                || c[1].min(d[1]) > ahi[1]
                || c[1].max(d[1]) < alo[1]
            {
                continue;
            }
            if segments_meet(*a, b, *c, d) {
                return Some((i, j));
            }
        }
    }
    None
}

/// A closed Catmull–Rom curve through `points`, flattened to a polygon with `per_span` chords
/// between each pair of neighbours (uniform parametrisation, the curve passing through every
/// point). The result has `points.len() · per_span` corners.
#[must_use]
pub fn catmull_rom<const N: usize>(points: &[[f64; N]], per_span: usize, closed: bool) -> Vec<[f64; N]> {
    let n = points.len();
    let at = |i: isize| -> [f64; N] {
        if closed {
            points[i.rem_euclid(n as isize) as usize]
        } else {
            points[i.clamp(0, n as isize - 1) as usize]
        }
    };
    let spans = if closed { n } else { n - 1 };
    let mut out = Vec::with_capacity(spans * per_span + 1);
    for s in 0..spans {
        let (p0, p1, p2, p3) = (at(s as isize - 1), at(s as isize), at(s as isize + 1), at(s as isize + 2));
        for k in 0..per_span {
            let t = k as f64 / per_span as f64;
            let mut q = [0.0; N];
            for d in 0..N {
                q[d] = 0.5
                    * (2.0 * p1[d]
                        + (p2[d] - p0[d]) * t
                        + (2.0 * p0[d] - 5.0 * p1[d] + 4.0 * p2[d] - p3[d]) * t * t
                        + (3.0 * p1[d] - p0[d] - 3.0 * p2[d] + p3[d]) * t * t * t);
            }
            out.push(q);
        }
    }
    if !closed {
        out.push(points[n - 1]);
    }
    out
}

/// A profile that cannot be made, with the reason in words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileError(pub String);

/// An outline with holes: the region between them, the boundary counting as inside.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    outer: Outline,
    holes: Vec<Outline>,
    bounds: ([f64; 2], [f64; 2]),
    moments: [[f64; 5]; 5],
}

impl Profile {
    /// The region inside `outer` and outside every hole.
    ///
    /// # Errors
    /// In words, naming the outline (`the outline`, `hole 3`): an outline with fewer than three
    /// corners (open), whose last corner repeats the first, with two corners the same, with a
    /// coordinate that is not finite, with no area, or that crosses itself (naming the two edges);
    /// a circle or rounded rectangle with a radius that is not positive or sides below 0; a hole
    /// that touches the outline or another hole or lies outside it; more than [`MAX_HOLES`] holes
    /// or [`MAX_PROFILE_POINTS`] corners.
    pub fn new(outer: Outline, holes: Vec<Outline>) -> Result<Self, ProfileError> {
        if holes.len() > MAX_HOLES {
            return Err(ProfileError(format!("{} holes; at most {MAX_HOLES}", holes.len())));
        }
        let corners = |o: &Outline| if let Outline::Polygon(p) = o { p.len() } else { 0 };
        let total = corners(&outer) + holes.iter().map(corners).sum::<usize>();
        if total > MAX_PROFILE_POINTS {
            return Err(ProfileError(format!(
                "{total} corners in the profile; at most {MAX_PROFILE_POINTS}"
            )));
        }
        let names: Vec<String> = std::iter::once("the outline".to_owned())
            .chain((1..=holes.len()).map(|i| format!("hole {i}")))
            .collect();
        let mut flat = Vec::new();
        for (o, name) in std::iter::once(&outer).chain(&holes).zip(&names) {
            check(o, name)?;
            flat.push(o.flattened());
        }
        // Holes: inside the outline, apart from each other.
        for h in 1..flat.len() {
            if boundaries_meet(&flat[0], &flat[h]).is_some() {
                return Err(ProfileError(format!("{} touches or crosses the outline", names[h])));
            }
            if !outer.contains_open(flat[h][0]) {
                return Err(ProfileError(format!("{} lies outside the outline", names[h])));
            }
            for k in 1..h {
                if boundaries_meet(&flat[k], &flat[h]).is_some() {
                    return Err(ProfileError(format!("{} touches or crosses {}", names[h], names[k])));
                }
                if holes[k - 1].contains_open(flat[h][0]) || holes[h - 1].contains_open(flat[k][0]) {
                    return Err(ProfileError(format!("{} lies inside {}", names[h], names[k])));
                }
            }
        }
        let bounds = outer.bounds();
        let mut moments = outer.moments();
        for hole in &holes {
            let hm = hole.moments();
            for i in 0..5 {
                for j in 0..5 {
                    moments[i][j] -= hm[i][j];
                }
            }
        }
        let size = (bounds.1[0] - bounds.0[0]).max(bounds.1[1] - bounds.0[1]);
        if moments[0][0].is_nan() || moments[0][0] <= 1e-12 * size * size {
            return Err(ProfileError(format!(
                "the profile has no area ({:e} m² in a box {size} m across): its holes fill it",
                moments[0][0]
            )));
        }
        Ok(Self { outer, holes, bounds, moments })
    }

    /// The box `[lo, hi]` holding the profile, metres.
    #[must_use]
    pub const fn bounds(&self) -> ([f64; 2], [f64; 2]) {
        self.bounds
    }

    /// The farthest a point of the profile is from the origin, metres.
    #[must_use]
    pub fn reach(&self) -> f64 {
        self.outer.reach()
    }

    /// The area, square metres.
    #[must_use]
    pub const fn area(&self) -> f64 {
        self.moments[0][0]
    }

    /// `∫ x^i y^j dA` over the profile for `i + j ≤ 4`, in metres to the `2 + i + j`: exact to
    /// rounding for polygons (Gauss–Legendre on each edge), and for arcs to far below it (16 nodes
    /// a quarter turn, the integrand a trigonometric polynomial of degree 6).
    #[must_use]
    pub const fn moments(&self) -> &[[f64; 5]; 5] {
        &self.moments
    }

    /// Whether `p` is in the profile (the boundary counts as inside).
    #[must_use]
    pub fn contains(&self, p: [f64; 2]) -> bool {
        self.outer.contains_closed(p) && !self.holes.iter().any(|h| h.contains_open(p))
    }

    /// What the profile says about the rectangle `[lo, hi]`, conservatively: `Inside` only if every
    /// point is in, `Outside` only if none is, both by more than `slack`.
    #[must_use]
    pub fn rect(&self, lo: [f64; 2], hi: [f64; 2], slack: f64) -> Cover {
        match self.outer.rect(lo, hi, slack) {
            Rel::Out => return Cover::Outside,
            Rel::In | Rel::Mix => {}
        }
        let mut all_out = true;
        for hole in &self.holes {
            match hole.rect(lo, hi, slack) {
                Rel::In => return Cover::Outside,
                Rel::Mix => all_out = false,
                Rel::Out => {}
            }
        }
        if self.outer.rect(lo, hi, slack) == Rel::In && all_out { Cover::Inside } else { Cover::Mixed }
    }
}

/// One outline's own checks.
fn check(o: &Outline, name: &str) -> Result<(), ProfileError> {
    let bad = |m: String| Err(ProfileError(format!("{name}: {m}")));
    match o {
        Outline::Polygon(p) => {
            if p.iter().any(|q| !q[0].is_finite() || !q[1].is_finite()) {
                return bad("a corner is not a finite number".into());
            }
            if p.len() < 3 {
                return bad(format!(
                    "{} corner(s): an open profile is a line, not an area; give at least 3, and it closes itself",
                    p.len()
                ));
            }
            if p[0] == p[p.len() - 1] {
                return bad(
                    "the last corner repeats the first; a profile closes itself, so give each corner once"
                        .into(),
                );
            }
            for (i, a) in p.iter().enumerate() {
                if let Some(j) = (i + 1..p.len()).find(|j| p[*j] == *a) {
                    return bad(format!("corners {i} and {j} are the same point"));
                }
            }
            let line = |q: &[f64; 2]| {
                (p[1][0] - p[0][0]) * (q[1] - p[0][1]) - (p[1][1] - p[0][1]) * (q[0] - p[0][0]) == 0.0
            };
            if p.iter().all(line) {
                return bad(format!("zero area: its {} corners are in a line", p.len()));
            }
            // Neighbouring edges may not fold back along each other; edges that are not neighbours
            // may not meet at all.
            let n = p.len();
            for i in 0..n {
                let (a, b, c) = (p[i], p[(i + 1) % n], p[(i + 2) % n]);
                let (d1, d2) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
                if d1[0] * d2[1] - d1[1] * d2[0] == 0.0 && d1[0] * d2[0] + d1[1] * d2[1] < 0.0 {
                    return bad(format!("edges {i} and {} fold back along each other", (i + 1) % n));
                }
                for j in i + 2..n {
                    if i == 0 && j == n - 1 {
                        continue;
                    }
                    if segments_meet(a, b, p[j], p[(j + 1) % n]) {
                        return bad(format!("it crosses itself: edges {i} and {j} meet"));
                    }
                }
            }
            let (lo, hi) = o.bounds();
            let size = (hi[0] - lo[0]).max(hi[1] - lo[1]);
            if signed_area(p).abs().is_nan() || signed_area(p).abs() <= 1e-12 * size * size {
                return bad(format!("zero area: its {} corners are in a line", p.len()));
            }
            Ok(())
        }
        Outline::Rounded { centre, inner, radius } => {
            if !centre.iter().chain(inner).chain([radius]).all(|v| v.is_finite()) {
                return bad("a number is not finite".into());
            }
            if *radius <= 0.0 {
                return bad(format!("radius {radius} m must be above 0 (zero area otherwise)"));
            }
            if inner[0] < 0.0 || inner[1] < 0.0 {
                return bad(format!(
                    "the corner radius {radius} m is more than half a side (the sides left are {} and {} m)",
                    inner[0], inner[1]
                ));
            }
            Ok(())
        }
    }
}
