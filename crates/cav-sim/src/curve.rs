//! Paths in space, walked by arc length (TASK-S6-10; `docs/slices/S6.md` §2).
//!
//! A [`Route`] is a curve in the world's frame (metres) held as pieces, each of which can say
//! where it is after a given distance along it:
//!
//! - **a polyline with rounded corners** is straight lines and circular arcs: a closed form, so
//!   its position at a distance is exact to the rounding of a few operations;
//! - **Catmull–Rom and Bézier curves** are cubic pieces. Their arc length is not a closed form,
//!   so each cubic carries a table of its length at 32 equal steps of its parameter (each step
//!   integrated by 8-point Gauss–Legendre), and a distance is turned into a parameter by a
//!   safeguarded Newton iteration whose length is 8-point Gauss–Legendre from the table's step
//!   below it. The bound is recorded: [`Route::length_error`] is the sum of the differences
//!   between the 8-point and the 6-point rule on every step, an overestimate of the 8-point
//!   rule's error by orders of magnitude for a curve with no cusp.
//!
//! The *timing* of a walk along a route (a speed, a ramp, dwells) is [`Timing`]: it turns a time
//! into a distance, and a distance back into a time (for where the kinks are).
//!
//! Frames and units: points are `[x, y, z]` (east, north, up), metres; times seconds; speeds
//! metres per second.

type V = [f64; 3];

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V) -> V {
    let len = norm(a);
    if len > 0.0 { mul(a, 1.0 / len) } else { [0.0; 3] }
}

/// Least separation allowed between neighbouring points of a route, metres.
const MIN_SEPARATION: f64 = 1.0e-12;

/// `atan x` for `x ≥ 0` by `+ − × ÷ √` alone: the argument is halved three times
/// (`atan x = 2 atan(x / (1 + √(1 + x²)))`, after `atan x = π/2 − atan(1/x)` for `x > 1`) to below
/// 0.2, and a Taylor series of 14 terms is summed. Within 1e-15 of the platform's `atan`, and the
/// same bits on every platform.
pub(crate) fn portable_atan(x: f64) -> f64 {
    if x > 1.0 {
        return std::f64::consts::FRAC_PI_2 - portable_atan(1.0 / x);
    }
    let mut y = x;
    for _ in 0..3 {
        y /= 1.0 + (1.0 + y * y).sqrt();
    }
    let y2 = y * y;
    let mut term = y;
    let mut sum = 0.0;
    for k in 0..14 {
        sum += term / f64::from(2 * k + 1);
        term = -term * y2;
    }
    8.0 * sum
}

/// Steps of a cubic's parameter its length table has.
const TABLE_STEPS: usize = 32;

/// The 8-point Gauss–Legendre rule on [−1, 1]: nodes (the positive ones; the rule is symmetric)
/// and weights.
const GL8: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_5),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_3),
];

/// The 6-point rule, for the error estimate.
const GL6: [(f64, f64); 3] = [
    (0.238_619_186_083_196_9, 0.467_913_934_572_691),
    (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
    (0.932_469_514_203_152, 0.171_324_492_379_170_35),
];

/// `∫ f` over `[a, b]` by a Gauss–Legendre rule given as `(node, weight)` pairs on [−1, 1], both
/// signs of every node listed.
fn gauss(rule: &[(f64, f64)], a: f64, b: f64, f: impl Fn(f64) -> f64) -> f64 {
    let (middle, half) = (0.5 * (a + b), 0.5 * (b - a));
    rule.iter().map(|&(x, w)| w * f(middle + half * x)).sum::<f64>() * half
}

/// One cubic Bézier piece with its length table.
#[derive(Clone, Debug)]
struct Cubic {
    b: [V; 4],
    /// The length from the start to the parameter `k / TABLE_STEPS`, metres, for k = 0..=32.
    knots: [f64; TABLE_STEPS + 1],
}

impl Cubic {
    /// `B'(u)`, metres per unit of the parameter.
    fn derivative(&self, u: f64) -> V {
        let w = 1.0 - u;
        let [b0, b1, b2, b3] = self.b;
        let (d0, d1, d2) = (sub(b1, b0), sub(b2, b1), sub(b3, b2));
        mul(add(add(mul(d0, w * w), mul(d1, 2.0 * w * u)), mul(d2, u * u)), 3.0)
    }

    fn speed(&self, u: f64) -> f64 {
        norm(self.derivative(u))
    }

    /// `B''(u)`, metres per unit of the parameter squared.
    fn second_derivative(&self, u: f64) -> V {
        let [b0, b1, b2, b3] = self.b;
        let (e0, e1) = (add(sub(b2, mul(b1, 2.0)), b0), add(sub(b3, mul(b2, 2.0)), b1));
        mul(add(mul(e0, 1.0 - u), mul(e1, u)), 6.0)
    }

    /// An upper bound on the curvature `|B' x B''| / |B'|^3` over the whole piece, per metre,
    /// within a relative `tolerance` of the largest value found (`f64::INFINITY` when the speed
    /// cannot be bounded away from zero: a cusp, or too many cells needed).
    ///
    /// Branch and bound on the parameter. On a cell of half-width `h` about `u_m`, with
    /// `M2 = max |B''|` (at the ends, as `B''` is linear), the speed is at least `|B'(u_m)| - M2 h`
    /// and at most `|B'(u_m)| + M2 h`, and `|B' x B''|` changes by at most `h * speed_max * |B'''|`
    /// (since `d(B' x B'')/du = B' x B'''` and `B'''` is constant). So the cell's curvature is at most
    /// `(|B' x B''|(u_m) + h * speed_max * |B'''|) / speed_min^3`. A cell whose bound is within
    /// `tolerance` of the best curvature actually seen is kept as it is; the others are halved.
    fn curvature_bound(&self, tolerance: f64) -> f64 {
        const MAX_CELLS: usize = 200_000;
        const MAX_DEPTH: u32 = 48;
        let [b0, b1, b2, b3] = self.b;
        let (e0, e1) = (add(sub(b2, mul(b1, 2.0)), b0), add(sub(b3, mul(b2, 2.0)), b1));
        let third = norm(mul(sub(e1, e0), 6.0));
        let cross_norm = |d1: V, d2: V| {
            norm([
                d1[1] * d2[2] - d1[2] * d2[1],
                d1[2] * d2[0] - d1[0] * d2[2],
                d1[0] * d2[1] - d1[1] * d2[0],
            ])
        };
        let kappa = |u: f64| {
            let d1 = self.derivative(u);
            cross_norm(d1, self.second_derivative(u)) / norm(d1).powi(3)
        };
        let mut best = kappa(0.0).max(kappa(1.0));
        let (mut stack, mut cells, mut bound) = (vec![(0.0_f64, 1.0_f64, 0_u32)], 0, 0.0_f64);
        while let Some((lo, hi, depth)) = stack.pop() {
            cells += 1;
            let (um, h) = (0.5 * (lo + hi), 0.5 * (hi - lo));
            let (d1, d2) = (self.derivative(um), self.second_derivative(um));
            let m2 = norm(self.second_derivative(lo)).max(norm(self.second_derivative(hi)));
            let speed = norm(d1);
            let (speed_min, speed_max) = (speed - m2 * h, speed + m2 * h);
            let cross = cross_norm(d1, d2);
            if speed > 0.0 {
                best = best.max(cross / (speed * speed * speed));
            }
            let upper = if speed_min > 0.0 {
                (cross + h * speed_max * third) / speed_min.powi(3)
            } else {
                f64::INFINITY
            };
            if upper <= best * (1.0 + tolerance) || (depth >= MAX_DEPTH && upper.is_finite()) {
                bound = bound.max(upper);
            } else if depth >= MAX_DEPTH || cells >= MAX_CELLS {
                return f64::INFINITY;
            } else {
                stack.push((lo, um, depth + 1));
                stack.push((um, hi, depth + 1));
            }
        }
        bound
    }

    /// `dT/ds` at distance `distance` along the piece: the curvature vector, per metre.
    fn turning(&self, distance: f64) -> V {
        let u = if distance <= 0.0 {
            0.0
        } else if distance >= self.length() {
            1.0
        } else {
            self.u_at(distance)
        };
        let (d1, d2) = (self.derivative(u), self.second_derivative(u));
        let speed2 = dot(d1, d1);
        // dT/ds = (B'' − (B''·T) T) / |B'|², T = B' / |B'|.
        sub(mul(d2, 1.0 / speed2), mul(d1, dot(d2, d1) / (speed2 * speed2)))
    }

    fn point(&self, u: f64) -> V {
        let w = 1.0 - u;
        let [b0, b1, b2, b3] = self.b;
        add(
            add(mul(b0, w * w * w), mul(b1, 3.0 * w * w * u)),
            add(mul(b2, 3.0 * w * u * u), mul(b3, u * u * u)),
        )
    }

    /// Builds the piece and its table; the second value is the table's error estimate, metres.
    fn new(b: [V; 4]) -> (Self, f64) {
        let mut cubic = Self { b, knots: [0.0; TABLE_STEPS + 1] };
        let mut error = 0.0;
        let step = 1.0 / TABLE_STEPS as f64;
        for k in 0..TABLE_STEPS {
            let (a, c) = (k as f64 * step, (k + 1) as f64 * step);
            let fine = gauss(&GL8_FULL, a, c, |u| cubic.speed(u));
            let coarse = gauss(&GL6_FULL, a, c, |u| cubic.speed(u));
            error += (fine - coarse).abs();
            cubic.knots[k + 1] = cubic.knots[k] + fine;
        }
        (cubic, error)
    }

    fn length(&self) -> f64 {
        self.knots[TABLE_STEPS]
    }

    /// Parameter `u` in `[0, 1]` at `distance` metres along `(0, length)`.
    fn u_at(&self, distance: f64) -> f64 {
        let length = self.length();
        // The step the distance is in.
        let k = self.knots.partition_point(|&s| s <= distance).saturating_sub(1).min(TABLE_STEPS - 1);
        let step = 1.0 / TABLE_STEPS as f64;
        let (lo_u, hi_u) = (k as f64 * step, (k + 1) as f64 * step);
        let (lo_s, hi_s) = (self.knots[k], self.knots[k + 1]);
        // A safeguarded Newton iteration on `length(u) − distance` inside the step's bracket.
        let (mut lo, mut hi) = (lo_u, hi_u);
        let mut u = lo_u + (hi_u - lo_u) * ((distance - lo_s) / (hi_s - lo_s));
        for _ in 0..60 {
            let f = lo_s + gauss(&GL8_FULL, lo_u, u, |w| self.speed(w)) - distance;
            if f > 0.0 {
                hi = u;
            } else {
                lo = u;
            }
            if f.abs() <= 4.0e-16 * length.max(1.0) || hi - lo <= 1.0e-17 {
                break;
            }
            let slope = self.speed(u);
            let newton = u - f / slope;
            u = if slope > 0.0 && newton > lo && newton < hi { newton } else { 0.5 * (lo + hi) };
        }
        u
    }

    /// The point `distance` metres along the piece (clamped to its ends).
    fn at(&self, distance: f64) -> V {
        let length = self.length();
        if distance <= 0.0 {
            return self.b[0];
        }
        if distance >= length {
            return self.b[3];
        }
        self.point(self.u_at(distance))
    }

    /// The unit tangent `dB/ds` at `distance` metres along the piece.
    fn tangent(&self, distance: f64) -> V {
        let u = if distance <= 0.0 {
            0.0
        } else if distance >= self.length() {
            1.0
        } else {
            self.u_at(distance)
        };
        unit(self.derivative(u))
    }
}

/// The 8-point rule as the full list of nodes, both signs.
const GL8_FULL: [(f64, f64); 8] = full8();
const GL6_FULL: [(f64, f64); 6] = full6();

const fn full8() -> [(f64, f64); 8] {
    let mut out = [(0.0, 0.0); 8];
    let mut i = 0;
    while i < 4 {
        out[2 * i] = (-GL8[i].0, GL8[i].1);
        out[2 * i + 1] = (GL8[i].0, GL8[i].1);
        i += 1;
    }
    out
}

const fn full6() -> [(f64, f64); 6] {
    let mut out = [(0.0, 0.0); 6];
    let mut i = 0;
    while i < 3 {
        out[2 * i] = (-GL6[i].0, GL6[i].1);
        out[2 * i + 1] = (GL6[i].0, GL6[i].1);
        i += 1;
    }
    out
}

/// One piece of a route.
#[derive(Clone, Debug)]
enum Piece {
    /// A straight line of `length` metres from `from` along the unit vector `direction`.
    Line { from: V, direction: V, length: f64 },
    /// A circular arc: `centre + radial · cos φ + radius · tangent · sin φ`, φ from 0 to `angle`.
    Arc { centre: V, radial: V, tangent: V, radius: f64, angle: f64 },
    /// A cubic Bézier piece.
    Cubic(Box<Cubic>),
}

impl Piece {
    fn length(&self) -> f64 {
        match self {
            Self::Line { length, .. } => *length,
            Self::Arc { radius, angle, .. } => radius * angle,
            Self::Cubic(c) => c.length(),
        }
    }

    fn at(&self, distance: f64) -> V {
        match self {
            Self::Line { from, direction, .. } => add(*from, mul(*direction, distance)),
            Self::Arc { centre, radial, tangent, radius, .. } => {
                let (sin, cos) = cav_core::trig::sin_cos_turns(distance / radius / std::f64::consts::TAU);
                add(*centre, add(mul(*radial, cos), mul(*tangent, radius * sin)))
            }
            Self::Cubic(c) => c.at(distance),
        }
    }

    fn tangent(&self, distance: f64) -> V {
        match self {
            Self::Line { direction, .. } => *direction,
            Self::Arc { radial, tangent, radius, .. } => {
                let (sin, cos) = cav_core::trig::sin_cos_turns(distance / radius / std::f64::consts::TAU);
                add(mul(*radial, -sin / radius), mul(*tangent, cos))
            }
            Self::Cubic(c) => c.tangent(distance),
        }
    }

    /// `dT/ds`, the rate at which the unit tangent turns, per metre: zero on a line, `−(p − c)/r²`
    /// on an arc, the curvature vector of a cubic.
    fn turning(&self, distance: f64) -> V {
        match self {
            Self::Line { .. } => [0.0; 3],
            Self::Arc { radial, tangent, radius, .. } => {
                let (sin, cos) = cav_core::trig::sin_cos_turns(distance / radius / std::f64::consts::TAU);
                let from_centre = add(mul(*radial, cos), mul(*tangent, radius * sin));
                mul(from_centre, -1.0 / (radius * radius))
            }
            Self::Cubic(c) => c.turning(distance),
        }
    }
}

/// A curve walked by arc length: pieces end to end, from `start` to `end`.
#[derive(Clone, Debug)]
pub(crate) struct Route {
    pieces: Vec<Piece>,
    /// The distance at the start of each piece, then the whole length.
    starts: Vec<f64>,
    start: V,
    end: V,
    error: f64,
    /// For a polyline: the distance at which the route passes each of its points (for a rounded
    /// corner, the middle of its arc). Empty for the other curves.
    vertices: Vec<f64>,
}

/// Which curve through a path's points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Through {
    /// Straight lines, corners rounded by arcs of the given radii.
    Polyline,
    /// A uniform Catmull–Rom spline through every point.
    CatmullRom,
    /// Cubic Bézier pieces: points 0–3, then 3–6, and so on.
    Bezier,
}

impl Route {
    /// A route through `points` (at least two, no two neighbours equal). `radii[i]` is the radius
    /// of the arc that rounds the corner at point `i` for a polyline; it is ignored by the ends
    /// and by the other curves.
    ///
    /// # Errors
    /// In words: a corner whose arc does not fit between its neighbours, a reversal with a
    /// rounded corner, or the wrong number of points for Bézier pieces.
    pub(crate) fn new(points: &[V], through: Through, radii: &[f64]) -> Result<Self, String> {
        if points.len() < 2 {
            return Err(format!("{} point; a path needs at least 2", points.len()));
        }
        for k in 1..points.len() {
            let sep = norm(sub(points[k], points[k - 1]));
            if !sep.is_finite() || sep < MIN_SEPARATION {
                return Err(format!(
                    "points[{k}]: within {MIN_SEPARATION:e} m of points[{}]; neighbours must be apart",
                    k - 1
                ));
            }
        }
        let mut pieces = Vec::new();
        let mut vertices = Vec::new();
        let mut error = 0.0;
        match through {
            Through::Polyline => Self::polyline(points, radii, &mut pieces, &mut vertices)?,
            Through::CatmullRom => {
                // Tangents (per unit of the parameter): central differences, one-sided at the ends.
                let last = points.len() - 1;
                let tangent = |i: usize| {
                    if i == 0 {
                        sub(points[1], points[0])
                    } else if i == last {
                        sub(points[last], points[last - 1])
                    } else {
                        mul(sub(points[i + 1], points[i - 1]), 0.5)
                    }
                };
                for i in 0..last {
                    let b = [
                        points[i],
                        add(points[i], mul(tangent(i), 1.0 / 3.0)),
                        sub(points[i + 1], mul(tangent(i + 1), 1.0 / 3.0)),
                        points[i + 1],
                    ];
                    let (cubic, e) = Cubic::new(b);
                    error += e;
                    pieces.push(Piece::Cubic(Box::new(cubic)));
                }
            }
            Through::Bezier => {
                if !(points.len() - 1).is_multiple_of(3) {
                    return Err(format!(
                        "{} points; Bézier pieces need 3n + 1 (4, 7, 10, …): each piece has its two ends and two controls",
                        points.len()
                    ));
                }
                for piece in points[..points.len() - 1].chunks(3).zip(points[3..].iter().step_by(3)) {
                    let (chunk, end) = piece;
                    let (cubic, e) = Cubic::new([chunk[0], chunk[1], chunk[2], *end]);
                    error += e;
                    pieces.push(Piece::Cubic(Box::new(cubic)));
                }
            }
        }
        let mut starts = Vec::with_capacity(pieces.len() + 1);
        let mut total = 0.0;
        for piece in &pieces {
            starts.push(total);
            total += piece.length();
        }
        starts.push(total);
        Ok(Self { pieces, starts, start: points[0], end: points[points.len() - 1], error, vertices })
    }

    fn polyline(
        points: &[V],
        radii: &[f64],
        pieces: &mut Vec<Piece>,
        vertices: &mut Vec<f64>,
    ) -> Result<(), String> {
        let n = points.len();
        let directions: Vec<V> = points.windows(2).map(|w| unit(sub(w[1], w[0]))).collect();
        let lengths: Vec<f64> = points.windows(2).map(|w| norm(sub(w[1], w[0]))).collect();
        // The corner at point i (0 < i < n − 1): how much of each leg its arc takes, and its angle.
        let radius = |i: usize| if i == 0 || i == n - 1 { 0.0 } else { radii.get(i).copied().unwrap_or(0.0) };
        // The turn at corner i: `(θ, tan θ/2, cos θ/2)` from the two unit directions by `+ − × ÷ √`
        // and `portable_atan` alone, so that the page and the desktop build the same arcs, and
        // `|b − a| = 2 sin(θ/2)`, `|a + b| = 2 cos(θ/2)` avoid the `1 + a·b` cancellation near a
        // hairpin turn (`θ → π`).
        let turn = |i: usize| {
            let (a, b) = (directions[i - 1], directions[i]);
            let half_sin = 0.5 * norm(sub(b, a));
            let half_cos = 0.5 * norm(add(a, b));
            let half_tan = half_sin / half_cos;
            (2.0 * portable_atan(half_tan), half_tan, half_cos)
        };
        let mut cut = vec![0.0_f64; n];
        for (i, c) in cut.iter_mut().enumerate().take(n - 1).skip(1) {
            let r = radius(i);
            if r > 0.0 {
                let (theta, half_tan, _) = turn(i);
                // (A turn within a nanoradian of a half turn is a reversal.)
                if !half_tan.is_finite() || half_tan >= 2.0e9 {
                    return Err(format!(
                        "points[{i}] turns the path back on itself; a reversal cannot be rounded (use a corner radius of 0)"
                    ));
                }
                *c = if theta < 1.0e-12 { 0.0 } else { r * half_tan };
            }
        }
        for leg in 0..n - 1 {
            if cut[leg] + cut[leg + 1] > lengths[leg] * (1.0 + 1.0e-12) {
                return Err(format!(
                    "the corners at points[{leg}] and points[{}] take {:.6} m of the {:.6} m leg between them; \
                     lower the corner radius or move the points apart",
                    leg + 1,
                    cut[leg] + cut[leg + 1],
                    lengths[leg]
                ));
            }
        }
        let mut walked = 0.0;
        vertices.push(0.0);
        for leg in 0..n - 1 {
            let from = add(points[leg], mul(directions[leg], cut[leg]));
            let length = (lengths[leg] - cut[leg] - cut[leg + 1]).max(0.0);
            if length > 0.0 {
                pieces.push(Piece::Line { from, direction: directions[leg], length });
                walked += length;
            }
            let corner = leg + 1;
            if corner < n - 1 && cut[corner] > 0.0 {
                let (d1, d2) = (directions[leg], directions[corner]);
                let ((theta, _, half_cos), r) = (turn(corner), radius(corner));
                let inward = unit(sub(d2, d1));
                let centre = add(points[corner], mul(inward, r / half_cos));
                let a = sub(add(points[corner], mul(d1, -cut[corner])), centre);
                pieces.push(Piece::Arc { centre, radial: a, tangent: d1, radius: r, angle: theta });
                vertices.push(walked + 0.5 * r * theta);
                walked += r * theta;
            } else {
                vertices.push(walked);
            }
        }
        Ok(())
    }

    /// The whole length, metres.
    pub(crate) fn length(&self) -> f64 {
        self.starts[self.starts.len() - 1]
    }

    /// For a polyline, the distance at which the route passes each of its points, metres (a
    /// rounded corner: the middle of its arc).
    pub(crate) fn vertices(&self) -> &[f64] {
        &self.vertices
    }

    /// The length of the longest piece, metres.
    pub(crate) fn longest_piece(&self) -> f64 {
        self.pieces.iter().map(Piece::length).fold(0.0, f64::max)
    }

    /// The bound on the error of the length, metres: zero for a polyline, the quadrature's
    /// estimate for a cubic (see the module's notes).
    pub(crate) const fn length_error(&self) -> f64 {
        self.error
    }

    /// The distances at which one piece ends and the next begins, metres, in rising order, the
    /// ends of the route not included: where a polyline's lines meet its arcs, and where cubic
    /// pieces meet (the curvature jumps there).
    pub(crate) fn joints(&self) -> Vec<f64> {
        self.starts[1..self.starts.len() - 1].to_vec()
    }

    /// The point `distance` metres along the route, clamped to its ends (which are returned
    /// exactly).
    pub(crate) fn at(&self, distance: f64) -> V {
        if distance <= 0.0 {
            return self.start;
        }
        if distance >= self.length() {
            return self.end;
        }
        let k = self.starts.partition_point(|&s| s <= distance).saturating_sub(1).min(self.pieces.len() - 1);
        self.pieces[k].at(distance - self.starts[k])
    }

    /// How fast the unit tangent turns, `dT/ds`, at `distance` metres along the route, per metre
    /// (right-hand at a joint). Its length is the curvature; the road kinematics
    /// (`crate::road`) sign it by the side it turns to.
    pub(crate) fn turning(&self, distance: f64) -> V {
        let s = distance.clamp(0.0, self.length());
        let k = self.starts.partition_point(|&start| start <= s).saturating_sub(1).min(self.pieces.len() - 1);
        self.pieces[k].turning(s - self.starts[k])
    }

    /// An upper bound on the largest curvature of the piece at `distance`, per metre, within a
    /// relative `tolerance`: exact for a line (0) and an arc (`1/r`), certified by branch and
    /// bound for a cubic (`f64::INFINITY` if it cannot be: a cusp).
    pub(crate) fn curvature_bound(&self, distance: f64, tolerance: f64) -> f64 {
        let s = distance.clamp(0.0, self.length());
        let k = self.starts.partition_point(|&start| start <= s).saturating_sub(1).min(self.pieces.len() - 1);
        match &self.pieces[k] {
            Piece::Line { .. } => 0.0,
            Piece::Arc { radius, .. } => 1.0 / radius,
            Piece::Cubic(c) => c.curvature_bound(tolerance),
        }
    }

    /// The unit tangent at `distance` metres along the route (right-hand at a sharp corner).
    pub(crate) fn tangent(&self, distance: f64) -> V {
        let s = distance.clamp(0.0, self.length());
        let k = self.starts.partition_point(|&start| start <= s).saturating_sub(1).min(self.pieces.len() - 1);
        self.pieces[k].tangent(s - self.starts[k])
    }
}

/// How a walk along a route goes in time.
#[derive(Clone, Debug)]
pub(crate) enum Timing {
    /// Cruising at `speed` after speeding up for `ramp` seconds from rest, slowing the same way
    /// to stop at the end (`ramp` 0: instant). When the route is too short to reach `speed` the
    /// walk speeds up to half way and slows down for the other half.
    Profile { speed: f64, ramp: f64, length: f64 },
    /// Walking at `speed`, standing still at each hold.
    Holds { speed: f64, length: f64, holds: Vec<Hold> },
}

/// A stop on a walk: at distance `s` along the route, from `t0` to `t1` seconds after the start.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hold {
    pub s: f64,
    pub t0: f64,
    pub t1: f64,
}

impl Timing {
    /// For a ramped profile: the time spent speeding up, and the acceleration (`speed / ramp`).
    /// A route too short to reach `speed` speeds up for half its length: the time to that is
    /// `√(length · ramp / speed)`.
    fn shape(speed: f64, ramp: f64, length: f64) -> (f64, f64) {
        let accel = speed / ramp;
        (if length < speed * ramp { (length / accel).sqrt() } else { ramp }, accel)
    }

    /// A walk with stops at the given distances (rising) for the given times, seconds.
    pub(crate) fn holds(speed: f64, length: f64, stops: &[(f64, f64)]) -> Self {
        let mut holds = Vec::new();
        let mut waited = 0.0;
        for &(s, dwell) in stops {
            if dwell > 0.0 {
                let t0 = s / speed + waited;
                holds.push(Hold { s, t0, t1: t0 + dwell });
                waited += dwell;
            }
        }
        Self::Holds { speed, length, holds }
    }

    /// How long the whole walk takes, seconds.
    pub(crate) fn duration(&self) -> f64 {
        match self {
            Self::Profile { speed, ramp, length } => {
                if *ramp > 0.0 && *length < speed * ramp {
                    2.0 * Self::shape(*speed, *ramp, *length).0
                } else {
                    length / speed + ramp
                }
            }
            Self::Holds { speed, length, holds } => {
                length / speed + holds.iter().map(|h| h.t1 - h.t0).sum::<f64>()
            }
        }
    }

    /// The distance walked `t` seconds after the start, metres: 0 before it, the whole length
    /// from the end of the walk on (exactly).
    pub(crate) fn distance(&self, t: f64) -> f64 {
        match self {
            Self::Profile { speed, ramp, length } => {
                let total = self.duration();
                if t <= 0.0 {
                    return 0.0;
                }
                if t >= total {
                    return *length;
                }
                if *ramp <= 0.0 {
                    return (t * speed).min(*length);
                }
                let (up, accel) = Self::shape(*speed, *ramp, *length);
                if t <= up {
                    0.5 * accel * t * t
                } else if t >= total - up {
                    let rest = total - t;
                    length - 0.5 * accel * rest * rest
                } else {
                    0.5 * accel * up * up + accel * up * (t - up)
                }
            }
            Self::Holds { speed, length, holds } => {
                if t <= 0.0 {
                    return 0.0;
                }
                // Holds finished by now, and the time spent waiting in them.
                let done = holds.partition_point(|h| h.t1 <= t);
                if let Some(h) = holds.get(done)
                    && h.t0 <= t
                {
                    return h.s;
                }
                let waited: f64 = holds[..done].iter().map(|h| h.t1 - h.t0).sum();
                ((t - waited) * speed).min(*length)
            }
        }
    }

    /// The time at which the walk reaches distance `s`, seconds after the start (for a hold, the
    /// time it arrives).
    pub(crate) fn time_at(&self, s: f64) -> f64 {
        match self {
            Self::Profile { speed, ramp, length } => {
                if *ramp <= 0.0 {
                    return s / speed;
                }
                let total = self.duration();
                let (up, accel) = Self::shape(*speed, *ramp, *length);
                let reach = 0.5 * accel * up * up;
                if s <= reach {
                    (2.0 * s / accel).sqrt()
                } else if s >= length - reach {
                    total - (2.0 * (length - s) / accel).sqrt()
                } else {
                    up + (s - reach) / speed
                }
            }
            Self::Holds { speed, holds, .. } => {
                s / speed + holds.iter().filter(|h| h.s < s).map(|h| h.t1 - h.t0).sum::<f64>()
            }
        }
    }

    /// The times (seconds after the start) at which the walk is not smooth: its start and end,
    /// where a ramp ends, and the start and end of every hold.
    pub(crate) fn kinks(&self) -> Vec<f64> {
        let mut out = vec![0.0, self.duration()];
        match self {
            Self::Profile { speed, ramp, length } => {
                if *ramp > 0.0 {
                    let (up, _) = Self::shape(*speed, *ramp, *length);
                    out.extend([up, self.duration() - up]);
                }
            }
            Self::Holds { holds, .. } => out.extend(holds.iter().flat_map(|h| [h.t0, h.t1])),
        }
        out
    }

    /// The speed along the route `t` seconds after the start, metres per second (right-hand at a
    /// start or dwell end, zero from the end of the walk on).
    pub(crate) fn speed_at(&self, t: f64) -> f64 {
        let total = self.duration();
        if t < 0.0 || t >= total {
            return 0.0;
        }
        match self {
            Self::Profile { speed, ramp, length } => {
                if *ramp <= 0.0 {
                    return *speed;
                }
                let (up, accel) = Self::shape(*speed, *ramp, *length);
                if t <= up {
                    accel * t
                } else if t >= total - up {
                    accel * (total - t)
                } else {
                    accel * up
                }
            }
            Self::Holds { speed, holds, .. } => {
                let done = holds.partition_point(|h| h.t1 <= t);
                if holds.get(done).is_some_and(|h| h.t0 <= t) { 0.0 } else { *speed }
            }
        }
    }

    /// The speed of the quickest part, metres per second.
    pub(crate) const fn top_speed(&self) -> f64 {
        match self {
            Self::Profile { speed, .. } | Self::Holds { speed, .. } => *speed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gauss_legendre_rules_are_exact_for_their_degree() {
        // ∫₀¹ x^k = 1/(k+1), for every degree a rule of n points holds exactly (2n − 1).
        for k in 0..=15 {
            let exact = 1.0 / f64::from(k + 1);
            let got = gauss(&GL8_FULL, 0.0, 1.0, |x| x.powi(k));
            assert!((got - exact).abs() < 1e-15, "8-point, degree {k}: {got} against {exact}");
        }
        for k in 0..=11 {
            let exact = 1.0 / f64::from(k + 1);
            let got = gauss(&GL6_FULL, 0.0, 1.0, |x| x.powi(k));
            assert!((got - exact).abs() < 1e-15, "6-point, degree {k}: {got} against {exact}");
        }
        // Control: one degree past what a rule holds, it is not exact.
        assert!((gauss(&GL6_FULL, 0.0, 1.0, |x| x.powi(12)) - 1.0 / 13.0).abs() > 1e-9);
    }

    #[test]
    fn the_portable_atan_is_the_platforms_to_a_few_ulps() {
        let mut worst: f64 = 0.0;
        for k in 0..2000 {
            let x = f64::from(k) * 0.0137;
            worst = worst.max((portable_atan(x) - x.atan()).abs());
        }
        for x in [1e-12, 1e-6, 1.0, 1e3, 2e9] {
            worst = worst.max((portable_atan(x) - x.atan()).abs());
        }
        assert!(worst < 1e-15, "{worst:e}");
        // Control: a series cut short (three terms) is far off.
        let y: f64 = 0.19;
        let short = 8.0 * (y - y.powi(3) / 3.0);
        assert!((short - (8.0 * y).atan()).abs() > 1e-6, "control: two terms are not enough");
    }

    #[test]
    fn a_straight_cubic_has_its_chord_for_a_length() {
        let (c, error) = Cubic::new([[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]);
        assert!((c.length() - 3.0).abs() < 1e-14 && error < 1e-14);
        assert!((c.at(1.25)[0] - 1.25).abs() < 1e-14);
    }
}
