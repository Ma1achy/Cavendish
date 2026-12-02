//! What a node of the world's octree knows of its matter: the mass moments about the node's own
//! centre, the absolute moments that bound what an expansion to those moments leaves out, and how
//! far its matter reaches (`docs/slices/S5.md` §2 "The world octree"; the upward rule is
//! `docs/research/s5-world-octree.md` §2's table).
//!
//! A [`Summary`] describes a set of signed point-like masses and uniform cubes about a fixed
//! **expansion centre** `c` (for a node, its geometric centre, never its centre of mass):
//!
//! - raw moments about `c`, `M = Σ m`, `F_a = Σ m u_a`, `S_ab = Σ m u_a u_b`,
//!   `T_abc = Σ m u_a u_b u_c`, `H_abcd = Σ m u_a u_b u_c u_d` and the fifth `F_abcde` with
//!   `u = x − c` (the fourth and fifth since TASK-S25-16, where the summary carries them:
//!   [`Summary::kept`]). They are **additive**: the summary of two sets is
//!   the sum of their summaries about the same centre, whatever the signs of the masses, so a
//!   negative departure (a ditch carved from a plane, TASK-S5-13) adds as a building does;
//! - absolute moments `A_k = Σ |m| s^k`, `s = |u|`, `k = 0 … 16`: upper bounds (exact for points,
//!   for a cube exact at even `k` and, at odd `k`, the smaller of its far corner's and
//!   Cauchy–Schwarz's bound from the even ones on either side, since TASK-S25-16);
//! - the reach `e`: every bit of matter is within `e` of `c`.
//!
//! The expansion of the potential about `c` to order 5 ([`Summary::difference`]; to the
//! octupole for an analytic body's summary) leaves out the orders `l ≥ 6` (`l ≥ 4`); their
//! gradient is at most `Σ_{l≥6} (l+1) A_l / R^{l+2}` at a distance `R > e`
//! from `c` ([`Summary::bound`], S4's `Multipole::bound` about a geometric centre: the dipole is
//! kept, so nothing needs the centre of mass).
//!
//! **What must not be done.** Raw moments are only ever formed about a nearby centre: about the
//! node's own centre each term is at most `|m| side^k`, while about a far origin `D` away the
//! third moment would hold `m D³` and lose the node's own octupole to rounding. Moving a summary is
//! [`Summary::shifted`], whose binomial algebra is exact but whose rounding grows as `(δ/side)^k`:
//! move by about a node's size (a child to its parent), not across the world. The `A_k` are bounds,
//! never subtracted from one another: they are only added and enlarged.
//!
//! Frames and units: whatever frame the caller's points are in (the world's, for the octree),
//! metres; masses kg; `A_k` kg m^k; the evaluator's result kg/m (`V/G`).

use crate::Vec3;

use super::tree::{THIRD, second_index, third_index};

/// How many absolute moments a [`Summary`] carries: `A_k` for `k = 0 … 16`.
pub const ABSOLUTE_ORDERS: usize = 17;

/// The first order the expansion of [`Summary::difference`] leaves out (it keeps the monopole,
/// dipole, quadrupole and octupole). Since TASK-S25-16 a summary of cubes also carries the
/// fourth and fifth orders, and its bound starts at order 6 ([`Summary::kept`]); this is the first order
/// left out by one that carries the octupole only, and what the controls take.
pub const FIRST_LEFT_OUT: usize = 4;

/// The mass moments and the bounds of a set of signed masses about a fixed centre. See the
/// module's documentation for what each field is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    /// The expansion centre `c`, metres, the caller's frame.
    pub centre: Vec3,
    /// `Σ m`, kg (signed).
    pub mass: f64,
    /// `Σ m u_a`, kg m, in the order x, y, z (`u = x − c`).
    pub first: [f64; 3],
    /// `Σ m u_a u_b`, kg m², in the order xx, yy, zz, xy, xz, yz (raw, about `c`).
    pub second: [f64; 6],
    /// `Σ m u_a u_b u_c`, kg m³, in the order xxx, yyy, zzz, xxy, xxz, xyy, yyz, xzz, yzz, xyz
    /// (raw, about `c`).
    pub third: [f64; 10],
    /// `Σ m u_a u_b u_c u_d`, kg m⁴, raw, about `c`, one entry for each set of axes in the order of
    /// [`FOURTH`] (xxxx, yyyy, zzzz, xxxy, xxxz, xyyy, yyyz, xzzz, yzzz, xxyy, xxzz, yyzz, xxyz,
    /// xyyz, xyzz); read through [`Self::fourth_at`]. TASK-S25-16.
    pub fourth: [f64; 15],
    /// `Σ m u_a u_b u_c u_d u_e`, kg m⁵, raw, about `c`, one entry for each sorted set of axes in
    /// the order of [`FIFTH`]; read through [`Self::fifth_at`]. TASK-S25-16: with the
    /// hexadecapole alone the bound from order 5 was thousands of times the error (the order-5
    /// term of a nearly symmetric block nearly cancels, while `A_5` does not), so the summary
    /// carries the fifth order too and its bound starts at order 6.
    pub fifth: [f64; 21],
    /// The highest order whose moments are carried and read: 5 for a summary of cubes or points
    /// and for sums and moves of such; 3 for one made from moments to the octupole only (an
    /// analytic body's), whose `fourth` and `fifth` are not its own and are never read. The
    /// expansion is read to this order ([`Self::difference`]) and the bound starts past it
    /// ([`Self::bound`]).
    pub kept: usize,
    /// `absolute[k]` bounds `Σ |m| s^k` from above, kg m^k, `s` the distance from `c`;
    /// `absolute[0]` is `Σ |m|` exactly.
    pub absolute: [f64; ABSOLUTE_ORDERS],
    /// Metres: every bit of the matter is within this distance of `c` (0 when there is none).
    pub reach: f64,
}

/// `C(n, k)` as a float, for the small `n` used here (at most 32: exact in `f64`).
fn binomial(n: usize, k: usize) -> f64 {
    let mut out = 1.0;
    for i in 0..k {
        out = out * (n - i) as f64 / (i + 1) as f64;
    }
    out
}

impl Summary {
    /// No matter, about `centre`.
    #[must_use]
    pub const fn empty(centre: Vec3) -> Self {
        Self {
            centre,
            mass: 0.0,
            first: [0.0; 3],
            second: [0.0; 6],
            third: [0.0; 10],
            fourth: [0.0; 15],
            fifth: [0.0; 21],
            kept: 5,
            absolute: [0.0; ABSOLUTE_ORDERS],
            reach: 0.0,
        }
    }

    /// Whether it holds no matter: `Σ |m| = 0`. (A summary whose signed masses sum to zero is not
    /// empty.)
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.absolute[0] == 0.0
    }

    /// The summary about `centre` of uniform cubes `(centre, metres; mass, kg, signed; side, m)`,
    /// added in the order given. A side of 0 is a point mass.
    #[must_use]
    pub fn of_cubes(centre: Vec3, cubes: impl IntoIterator<Item = (Vec3, f64, f64)>) -> Self {
        let mut out = Self::empty(centre);
        for (at, mass, side) in cubes {
            out.add_cube(at, mass, side);
        }
        out
    }

    /// Adds a uniform cube of `mass` kg (signed) and side `side` m centred at `at`: its raw
    /// moments exactly (`S_ab = m(u_a u_b + δ_ab h²/12)`, `T_abc = m u_a u_b u_c + m h²/12 (δ_ab
    /// u_c + δ_ac u_b + δ_bc u_a)`; the fourth and fifth as `m Π_a E(u_a + v_a)^{n_a}` over the
    /// cube's own offset `v`, its axes being independent), `A_2 = |m|(d² + h²/4)` and `A_4 = |m|(d⁴ + 5d²h²/6 +
    /// 19h⁴/240)` exactly, the other even `A_k` exactly ([`cube_even_powers`]) and each odd one
    /// the smaller of all its mass at its far corner, `d + h√3/2`, and `√(A_{k−1} A_{k+1})`.
    /// Nothing is added for a mass of 0.
    pub fn add_cube(&mut self, at: Vec3, mass: f64, side: f64) {
        if mass == 0.0 {
            return;
        }
        let u = at - self.centre;
        let u = [u.x, u.y, u.z];
        let own = mass * side * side / 12.0;
        self.mass += mass;
        for a in 0..3 {
            self.first[a] += mass * u[a];
            for b in a..3 {
                let delta = if a == b { own } else { 0.0 };
                self.second[second_index(a, b)] += mass * u[a] * u[b] + delta;
            }
        }
        for (a, b, c) in THIRD {
            let spread = |p: usize, q: usize, r: usize| if p == q { own * u[r] } else { 0.0 };
            self.third[third_index(a, b, c)] +=
                mass * u[a] * u[b] * u[c] + spread(a, b, c) + spread(a, c, b) + spread(b, c, a);
        }
        // The fourth and fifth, and the even absolute moments below, from each axis's means `E(u_a + v_a)^n`
        // over the cube (`v` the offset within it): its three axes are independent, so a moment
        // with `n_a` places on axis `a` is `m Π_a E(u_a + v_a)^{n_a}` (TASK-S25-16: one product
        // a slot, as this is made for every leaf).
        let means = axis_means(u, side);
        for (o, n) in self.fourth.iter_mut().zip(FOURTH_COUNTS) {
            *o += mass * means[0][n[0]] * means[1][n[1]] * means[2][n[2]];
        }
        for (o, n) in self.fifth.iter_mut().zip(FIFTH_COUNTS) {
            *o += mass * means[0][n[0]] * means[1][n[1]] * means[2][n[2]];
        }
        let weight = mass.abs();
        let d2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        let far = d2.sqrt() + 0.5 * side * 3f64.sqrt();
        let h2 = side * side;
        // The even orders exact (`cube_even_powers`; 2 and 4 in closed form), and each odd one
        // the smaller of the far corner's and Cauchy–Schwarz's `√(A_{k−1} A_{k+1})` of the exact
        // even ones: both hold for the cube alone, so their sum over cubes holds (TASK-S25-16: the
        // far corner's `A_6` of a cell in a block of two cells a side is about 15 times the truth).
        let even = if side > 0.0 { even_powers(&means) } else { [0.0; EVEN_POWERS] };
        let mut power = weight;
        for (k, a) in self.absolute.iter_mut().enumerate() {
            *a += match k {
                0 => weight,
                2 => weight * (d2 + 0.25 * h2),
                4 => weight * (d2 * d2 + 5.0 * d2 * h2 / 6.0 + 19.0 * h2 * h2 / 240.0),
                _ if side == 0.0 => power,
                _ if k % 2 == 0 => weight * even[k / 2],
                _ if k + 1 < ABSOLUTE_ORDERS => power.min(weight * (even[k / 2] * even[k / 2 + 1]).sqrt()),
                _ => power,
            };
            power *= far;
        }
        self.reach = self.reach.max(far);
    }

    /// The second moment `ab` (axes 0, 1, 2 for x, y, z), raw, about the centre.
    #[must_use]
    pub const fn second_at(&self, a: usize, b: usize) -> f64 {
        self.second[second_index(a, b)]
    }

    /// The third moment `abc`, raw, about the centre.
    #[must_use]
    pub const fn third_at(&self, a: usize, b: usize, c: usize) -> f64 {
        self.third[third_index(a, b, c)]
    }

    /// The fifth moment of the axes `x` (in any order), raw, about the centre.
    #[must_use]
    pub const fn fifth_at(&self, x: [usize; 5]) -> f64 {
        self.fifth[fifth_slot(x)]
    }

    /// The raw moment of the axes `x` (none to four of them; the mass for none), about the centre.
    fn raw(&self, x: &[usize]) -> f64 {
        match *x {
            [] => self.mass,
            [a] => self.first[a],
            [a, b] => self.second_at(a, b),
            [a, b, c] => self.third_at(a, b, c),
            [a, b, c, d] => self.fourth_at(a, b, c, d),
            _ => unreachable!("raw moments to the fourth"),
        }
    }

    /// The fourth moment `abcd`, raw, about the centre.
    #[must_use]
    pub const fn fourth_at(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        self.fourth[fourth_slot(a, b, c, d)]
    }

    /// The same matter about `to`: the raw moments moved by the binomial rules (exact algebra:
    /// with `δ = to − c`, `F' = F − Mδ`, `S'_ab = S_ab − F_a δ_b − F_b δ_a + M δ_a δ_b`, and the
    /// third moments likewise); the reach `e + |δ|`; each `A_l` the smaller of the triangle
    /// inequality's `Σ_k C(l,k) A_k |δ|^{l−k}` and `A_0 e'^l`. Move by about the summary's own size
    /// at most (the module's documentation says why).
    #[must_use]
    pub fn shifted(&self, to: Vec3) -> Self {
        let step = to - self.centre;
        let d = [step.x, step.y, step.z];
        let m = self.mass;
        let mut out = Self::empty(to);
        out.mass = m;
        for a in 0..3 {
            out.first[a] = self.first[a] - m * d[a];
            for b in a..3 {
                out.second[second_index(a, b)] =
                    self.second_at(a, b) - self.first[a] * d[b] - self.first[b] * d[a] + m * d[a] * d[b];
            }
        }
        for (a, b, c) in THIRD {
            out.third[third_index(a, b, c)] = self.third_at(a, b, c)
                - (self.second_at(a, b) * d[c] + self.second_at(a, c) * d[b] + self.second_at(b, c) * d[a])
                + (self.first[a] * d[b] * d[c] + self.first[b] * d[a] * d[c] + self.first[c] * d[a] * d[b])
                - m * d[a] * d[b] * d[c];
        }
        // The fourth: Π(u_i − δ_i) expanded, each term once for each choice of its axes.
        for (slot, &(a, b, c, e)) in FOURTH.iter().enumerate() {
            let x = [a, b, c, e];
            let mut v = self.fourth_at(a, b, c, e);
            for skip in 0..4 {
                let [p, q, r] = others3(x, skip);
                v -= self.third_at(p, q, r) * d[x[skip]];
            }
            for (i, j) in PAIRS {
                let [p, q] = others2(x, i, j);
                v += self.second_at(p, q) * d[x[i]] * d[x[j]];
            }
            for keep in 0..4 {
                let [p, q, r] = others3(x, keep);
                v -= self.first[x[keep]] * d[p] * d[q] * d[r];
            }
            out.fourth[slot] = v + m * d[a] * d[b] * d[c] * d[e];
        }
        // The fifth: Π(u_i − δ_i) expanded over the 32 choices of the places that take `−δ`.
        for (slot, x) in FIFTH.iter().enumerate() {
            let mut v = self.fifth[slot];
            for mask in 1u32..32 {
                let mut rest = [0usize; 4];
                let (mut n, mut factor) = (0, 1.0);
                for (k, &axis) in x.iter().enumerate() {
                    if mask >> k & 1 == 1 {
                        factor *= -d[axis];
                    } else {
                        rest[n] = axis;
                        n += 1;
                    }
                }
                v += factor * self.raw(&rest[..n]);
            }
            out.fifth[slot] = v;
        }
        out.kept = self.kept;
        if self.is_empty() {
            return out;
        }
        let delta = step.length();
        out.reach = self.reach + delta;
        out.absolute = self.carried(delta, out.reach);
        out
    }

    /// The absolute moments about a centre `delta` metres away whose reach is `reach`.
    fn carried(&self, delta: f64, reach: f64) -> [f64; ABSOLUTE_ORDERS] {
        let mut out = [0.0; ABSOLUTE_ORDERS];
        out[0] = self.absolute[0];
        let mut cap = self.absolute[0];
        for (l, slot) in out.iter_mut().enumerate().skip(1) {
            cap *= reach;
            let mut sum = 0.0;
            let mut power = 1.0;
            for k in (0..=l).rev() {
                sum += binomial(l, k) * self.absolute[k] * power;
                power *= delta;
            }
            *slot = sum.min(cap);
        }
        out
    }

    /// The summary about `centre` of `parts` together: each moved to `centre` ([`Self::shifted`])
    /// and added in the order given (the octree gives its children in octant order, so the bits
    /// do not depend on how the parts were made). The `A_l` are then also capped by `A_0 e^l`
    /// with the whole's reach `e`. Empty parts are skipped.
    #[must_use]
    pub fn sum(centre: Vec3, parts: &[Self]) -> Self {
        let mut out = Self::empty(centre);
        for part in parts.iter().filter(|p| !p.is_empty()) {
            let moved = part.shifted(centre);
            out.mass += moved.mass;
            for (o, p) in out.first.iter_mut().zip(moved.first) {
                *o += p;
            }
            for (o, p) in out.second.iter_mut().zip(moved.second) {
                *o += p;
            }
            for (o, p) in out.third.iter_mut().zip(moved.third) {
                *o += p;
            }
            for (o, p) in out.fourth.iter_mut().zip(moved.fourth) {
                *o += p;
            }
            for (o, p) in out.fifth.iter_mut().zip(moved.fifth) {
                *o += p;
            }
            out.kept = out.kept.min(moved.kept);
            for (o, p) in out.absolute.iter_mut().zip(moved.absolute) {
                *o += p;
            }
            out.reach = out.reach.max(moved.reach);
        }
        let mut cap = out.absolute[0];
        for a in &mut out.absolute[1..] {
            cap *= out.reach;
            *a = a.min(cap);
        }
        out
    }

    /// `(V(upper) − V(lower))/G`, kg/m, at two points on a vertical line, by the expansion about
    /// the centre to [`Self::kept`] (order 5, or the octupole for an analytic body's): `across`
    /// is the line's horizontal offset from the centre,
    /// `below` and `above` the two points' heights over it, metres, and `gap = below − above` as
    /// the caller knows it exactly (as [`super::kernel::cube_difference`] takes them). The
    /// monopole's and the dipole's differences are formed without cancellation (`1/a − 1/b =
    /// gap (below + above)/(ab(a + b))`, and `1/a³ − 1/b³` from it); the quadrupole and higher
    /// as the difference of their values. Good to the bound [`Self::bound`] when both points are
    /// farther than the reach.
    #[must_use]
    pub fn difference(&self, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
        self.difference_to(self.kept, across, below, above, gap)
    }

    /// [`Self::difference`] with the expansion kept to `order` (0 the monopole … 3 the octupole, 4
    /// the hexadecapole, 5; never past [`Self::kept`]): for controls that leave orders out, and for
    /// measuring what each order is worth.
    #[must_use]
    pub fn difference_to(&self, order: usize, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
        let order = order.min(self.kept);
        let horizontal = across[0] * across[0] + across[1] * across[1];
        let (b, a) = ((horizontal + below * below).sqrt(), (horizontal + above * above).sqrt());
        // 1/a − 1/b, from b² − a² = (below − above)(below + above).
        let k1 = gap * (below + above) / (a * b * (a + b));
        let mut sum = self.mass * k1;
        if order >= 1 {
            // 1/a³ − 1/b³ = (1/a − 1/b)(1/a² + 1/(ab) + 1/b²); and above/a³ − below/b³ =
            // (above − below)/a³ + below (1/a³ − 1/b³).
            let k3 = k1 * (1.0 / (a * a) + 1.0 / (a * b) + 1.0 / (b * b));
            sum += (self.first[0] * across[0] + self.first[1] * across[1]) * k3
                + self.first[2] * (-gap / (a * a * a) + below * k3);
        }
        if order >= 2 {
            let du = [across[0], across[1], above];
            let dl = [across[0], across[1], below];
            sum += self.higher(order, du) - self.higher(order, dl);
        }
        -sum
    }

    /// `−V/G`'s quadrupole, (for `order` 3) octupole, (for 4) hexadecapole and (for 5) fifth-order
    /// terms (the last as written in the code) at offset `d`
    /// from the centre, kg/m: `Σ S_ab (3 d_a d_b − δ_ab R²)/(2R⁵) + [5 Σ T_abc d_a d_b d_c − 3R²
    /// Σ T_aac d_c]/(2R⁷) + [35 Σ H_abcd d_a d_b d_c d_d − 30 R² Σ H_aacd d_c d_d + 3 R⁴ Σ
    /// H_aacc]/(8R⁹)`.
    fn higher(&self, order: usize, d: [f64; 3]) -> f64 {
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let r = r2.sqrt();
        let (mut quad, mut cube, mut trace) = (0.0, 0.0, 0.0);
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { r2 } else { 0.0 };
                quad += self.second_at(a, b) * (3.0 * d[a] * d[b] - delta);
                for c in 0..3 {
                    cube += self.third_at(a, b, c) * d[a] * d[b] * d[c];
                }
                trace += self.third_at(a, a, b) * d[b];
            }
        }
        let mut out = quad / (2.0 * r2 * r2 * r);
        if order >= 3 {
            out += (5.0 * cube - 3.0 * r2 * trace) / (2.0 * r2 * r2 * r2 * r);
        }
        if order >= 4 {
            // (1/24) Σ H_abcd ∂_abcd(1/R) = (35 H·dddd − 30 R² Σ H_aacd d_c d_d + 3 R⁴ Σ H_aacc)/(8R⁹).
            let (mut four, mut two, mut zero) = (0.0, 0.0, 0.0);
            for (slot, &(a, b, c, e)) in FOURTH.iter().enumerate() {
                let times =
                    [1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 6.0, 6.0, 6.0, 12.0, 12.0, 12.0][slot];
                four += times * self.fourth[slot] * d[a] * d[b] * d[c] * d[e];
            }
            for a in 0..3 {
                for c in 0..3 {
                    for e in 0..3 {
                        two += self.fourth_at(a, a, c, e) * d[c] * d[e];
                    }
                    zero += self.fourth_at(a, a, c, c);
                }
            }
            let r4 = r2 * r2;
            out += (35.0 * four - 30.0 * r2 * two + 3.0 * r4 * zero) / (8.0 * r4 * r4 * r);
        }
        if order >= 5 {
            // (−1/120) Σ F_abcde ∂_abcde(1/R) = (63 F·ddddd − 70 R² Σ F_aacde d_c d_d d_e + 15 R⁴
            // Σ F_aabbe d_e)/(8R¹¹): `Σ m s⁵ P_5(cos γ)/R⁶`, P_5(x) = (63x⁵ − 70x³ + 15x)/8.
            let (mut five, mut three, mut one) = (0.0, 0.0, 0.0);
            for (slot, x) in FIFTH.iter().enumerate() {
                five +=
                    FIFTH_TIMES[slot] * self.fifth[slot] * d[x[0]] * d[x[1]] * d[x[2]] * d[x[3]] * d[x[4]];
            }
            for a in 0..3 {
                for c in 0..3 {
                    for e in 0..3 {
                        one += self.fifth_at([a, a, c, c, e]) * d[e];
                        for f in 0..3 {
                            three += self.fifth_at([a, a, c, e, f]) * d[c] * d[e] * d[f];
                        }
                    }
                }
            }
            let r4 = r2 * r2;
            out += (63.0 * five - 70.0 * r2 * three + 15.0 * r4 * one) / (8.0 * r4 * r4 * r2 * r);
        }
        out
    }

    /// The most the orders the expansion leaves out (`l ≥ 6`, or `l ≥ 4` when [`Self::kept`] is 3:
    /// written below for 4) can change `V/G` between two points
    /// `separation` metres apart on a line every point of which is at least `distance` (`R`)
    /// metres from the centre, kg/m: `Σ_{l≥4} A_l min((l+1) separation / R^{l+2}, 2 / R^{l+1})`,
    /// the `A_l` to `l = 16` and past it `A_16 e^{l−16}` (since `s ≤ e`), summed until its terms are
    /// below 1e-17 of the first. Each order's term is the smaller of two bounds that each hold:
    /// its gradient along the line (`(l+1)/R^{l+2}` is the most the gradient of an order-`l` term
    /// per unit `s^l` can be, S4's `the_legendre_gradient_bound_holds`) times the separation, and
    /// its value at the two points added (`|P_l| ≤ 1`: at most `1/R^{l+1}` per unit `s^l` at each),
    /// which is the smaller once the separation passes `2R/(l+1)` (a node near a tall tower;
    /// TASK-S25-16, as [`crate::voxel::kernel::moments_bound`] takes it for bodies). Infinite when
    /// `e/R ≥ 1` (the series does not converge) or `R` is not positive.
    #[must_use]
    pub fn bound(&self, distance: f64, separation: f64) -> f64 {
        let value = 2.0 * distance / separation.abs();
        self.bound_by(self.kept + 1, &|l| ((l + 1) as f64).min(value), distance, separation)
    }

    /// [`Self::bound`] for the orders from `first` on, with `factor(l)` in place of the gradient's
    /// `l + 1`: for controls that break the bound on purpose (a factor of 1, an order too few),
    /// never for a read.
    #[must_use]
    pub fn bound_by(
        &self,
        first: usize,
        factor: &dyn Fn(usize) -> f64,
        distance: f64,
        separation: f64,
    ) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        if distance.is_nan() || distance <= 0.0 || self.reach >= distance {
            return f64::INFINITY;
        }
        let q = self.reach / distance;
        let mut sum = 0.0;
        let mut scale = distance.powi(-(first as i32 + 2));
        for (l, a) in self.absolute.iter().enumerate().skip(first) {
            sum += factor(l) * a * scale;
            scale /= distance;
        }
        // The tail: (l + 1) A_16 e^{l−16} / R^{l+2} for l > 16, that is A_16/R^18 (l + 1) q^{l−16}.
        let last = self.absolute[ABSOLUTE_ORDERS - 1] * distance.powi(-(ABSOLUTE_ORDERS as i32 + 1));
        let (mut power, mut l) = (q, ABSOLUTE_ORDERS);
        while power > 1e-17 && l < 4000 {
            sum += factor(l) * last * power;
            power *= q;
            l += 1;
        }
        separation.abs() * sum
    }
}

/// The fourth moments' sets of axes, each sorted, in the order [`Summary::fourth`] holds them.
pub const FOURTH: [(usize, usize, usize, usize); 15] = [
    (0, 0, 0, 0),
    (1, 1, 1, 1),
    (2, 2, 2, 2),
    (0, 0, 0, 1),
    (0, 0, 0, 2),
    (0, 1, 1, 1),
    (1, 1, 1, 2),
    (0, 2, 2, 2),
    (1, 2, 2, 2),
    (0, 0, 1, 1),
    (0, 0, 2, 2),
    (1, 1, 2, 2),
    (0, 0, 1, 2),
    (0, 1, 1, 2),
    (0, 1, 2, 2),
];

/// [`FOURTH`]'s slot of the axes `(a, b, c, d)` in any order, at `27a + 9b + 3c + d`.
const FOURTH_AT: [usize; 81] = {
    let mut out = [0; 81];
    let mut i = 0;
    while i < 81 {
        let mut counts = [0; 3];
        counts[i / 27] += 1;
        counts[i / 9 % 3] += 1;
        counts[i / 3 % 3] += 1;
        counts[i % 3] += 1;
        let mut slot = 0;
        while slot < 15 {
            let (a, b, c, d) = FOURTH[slot];
            let mut want = [0; 3];
            want[a] += 1;
            want[b] += 1;
            want[c] += 1;
            want[d] += 1;
            if want[0] == counts[0] && want[1] == counts[1] && want[2] == counts[2] {
                out[i] = slot;
            }
            slot += 1;
        }
        i += 1;
    }
    out
};

/// [`FOURTH`]'s slot (and [`Summary::fourth`]'s) of the axes `(a, b, c, d)` in any order.
#[must_use]
pub const fn fourth_slot(a: usize, b: usize, c: usize, d: usize) -> usize {
    FOURTH_AT[a * 27 + b * 9 + c * 3 + d]
}

/// The fifth moments' sets of axes, each sorted, in lexicographic order: the order
/// [`Summary::fifth`] holds them.
pub const FIFTH: [[usize; 5]; 21] = {
    let mut out = [[0; 5]; 21];
    let mut n = 0;
    let mut i = 0;
    // Every `[a, b, c, d, e]` with `a ≤ b ≤ c ≤ d ≤ e`, found by counting through `3^5` in order.
    while i < 243 {
        let x = [i / 81, i / 27 % 3, i / 9 % 3, i / 3 % 3, i % 3];
        if x[0] <= x[1] && x[1] <= x[2] && x[2] <= x[3] && x[3] <= x[4] {
            out[n] = x;
            n += 1;
        }
        i += 1;
    }
    out
};

/// How many orderings each of [`FIFTH`]'s sets has, `5!/(n_x! n_y! n_z!)`: its weight in a full
/// contraction.
const FIFTH_TIMES: [f64; 21] = {
    let factorial = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0];
    let mut out = [0.0; 21];
    let mut slot = 0;
    while slot < 21 {
        let counts = axis_counts(&FIFTH[slot]);
        out[slot] = 120.0 / (factorial[counts[0]] * factorial[counts[1]] * factorial[counts[2]]);
        slot += 1;
    }
    out
};

/// How many places each axis holds in each of [`FOURTH`]'s sets.
const FOURTH_COUNTS: [[usize; 3]; 15] = {
    let mut out = [[0; 3]; 15];
    let mut slot = 0;
    while slot < 15 {
        let (a, b, c, d) = FOURTH[slot];
        out[slot] = axis_counts(&[a, b, c, d]);
        slot += 1;
    }
    out
};

/// How many places each axis holds in each of [`FIFTH`]'s sets.
const FIFTH_COUNTS: [[usize; 3]; 21] = {
    let mut out = [[0; 3]; 21];
    let mut slot = 0;
    while slot < 21 {
        out[slot] = axis_counts(&FIFTH[slot]);
        slot += 1;
    }
    out
};

/// How many of `x`'s places hold each axis.
const fn axis_counts(x: &[usize]) -> [usize; 3] {
    let mut counts = [0; 3];
    let mut k = 0;
    while k < x.len() {
        counts[x[k]] += 1;
        k += 1;
    }
    counts
}

/// [`FIFTH`]'s slot of the axes at `81a + 27b + 9c + 3d + e`, in any order.
const FIFTH_AT: [usize; 243] = {
    let mut out = [0; 243];
    let mut i = 0;
    while i < 243 {
        let want = axis_counts(&[i / 81, i / 27 % 3, i / 9 % 3, i / 3 % 3, i % 3]);
        let mut slot = 0;
        while slot < 21 {
            let got = axis_counts(&FIFTH[slot]);
            if got[0] == want[0] && got[1] == want[1] && got[2] == want[2] {
                out[i] = slot;
            }
            slot += 1;
        }
        i += 1;
    }
    out
};

/// [`FIFTH`]'s slot (and [`Summary::fifth`]'s) of the axes `x` in any order.
#[must_use]
pub const fn fifth_slot(x: [usize; 5]) -> usize {
    FIFTH_AT[x[0] * 81 + x[1] * 27 + x[2] * 9 + x[3] * 3 + x[4]]
}

/// The six pairs of four places.
const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

/// The three axes of `x` other than the one at place `skip`.
const fn others3(x: [usize; 4], skip: usize) -> [usize; 3] {
    match skip {
        0 => [x[1], x[2], x[3]],
        1 => [x[0], x[2], x[3]],
        2 => [x[0], x[1], x[3]],
        _ => [x[0], x[1], x[2]],
    }
}

/// The two axes of `x` other than those at places `i` and `j` (`i < j`).
const fn others2(x: [usize; 4], i: usize, j: usize) -> [usize; 2] {
    match (i, j) {
        (0, 1) => [x[2], x[3]],
        (0, 2) => [x[1], x[3]],
        (0, 3) => [x[1], x[2]],
        (1, 2) => [x[0], x[3]],
        (1, 3) => [x[0], x[2]],
        _ => [x[0], x[1]],
    }
}

/// How many even powers [`cube_even_powers`] gives: `s^0, s^2, …, s^16`.
pub const EVEN_POWERS: usize = ABSOLUTE_ORDERS / 2 + 1;

/// The means of `|u + v|^{2n}` for `n = 0 … 8` over `v` uniform in a cube of side `side` metres
/// centred on the origin, m^{2n}: so `mass × cube_even_powers(u, side)[n]` is a uniform cube's
/// exact `Σ m s^{2n}` about a point `u` from its centre. By the multinomial theorem and the
/// independence of the three axes, `Σ_{i+j+k=n} n!/(i!j!k!) X_i Y_j Z_k` with `X_i = E(u_x +
/// v_x)^{2i} = Σ_{m even} C(2i, m) u_x^{2i−m} (h/2)^m/(m + 1)`. For checking the absolute
/// moments' bounds (and for tightening them: `plan/IDEAS.md`).
#[must_use]
pub fn cube_even_powers(u: Vec3, side: f64) -> [f64; EVEN_POWERS] {
    even_powers(&axis_means([u.x, u.y, u.z], side))
}

/// For each axis `a`, `E(x + v)^n` with `x = u[a]` for `n = 0 … 16`, `v` uniform on `[−h/2, h/2]`,
/// `h = side`: `Σ_{j even} C(n, j) x^{n−j} (h/2)^j/(j + 1)`. Every even `n`, and the odd ones to
/// 5 (all that [`Summary::add_cube`] reads); the odd ones past 5 are left 0.
fn axis_means(u: [f64; 3], side: f64) -> [[f64; 17]; 3] {
    // The three axes side by side in the inner loops, and `j` outside `n`, so that no sum waits
    // on another (TASK-S25-16: made for every leaf; the odd `n` past 5 have no terms).
    let mut powers = [[1.0f64; 3]; 17];
    let mut halves = [1.0f64; 17];
    for k in 1..17 {
        for a in 0..3 {
            powers[k][a] = powers[k - 1][a] * u[a];
        }
        halves[k] = halves[k - 1] * 0.5 * side;
    }
    let mut out = [[0.0f64; 3]; 17];
    for j in (0..17).step_by(2) {
        for n in j..17 {
            let w = MEAN_TERMS[n][j] * halves[j];
            for a in 0..3 {
                out[n][a] += w * powers[n - j][a];
            }
        }
    }
    std::array::from_fn(|a| std::array::from_fn(|n| out[n][a]))
}

/// `C(n, j)/(j + 1)`: the weight of `x^{n−j} (h/2)^j` in [`axis_means`].
const MEAN_TERMS: [[f64; 17]; 17] = {
    let mut out = [[0.0f64; 17]; 17];
    let mut n: usize = 0;
    while n < 17 {
        let mut j: usize = 0;
        while j <= n {
            // Even `j` only; and for odd `n` past 5 nothing (no caller reads them).
            if j.is_multiple_of(2) && (n.is_multiple_of(2) || n <= 5) {
                out[n][j] = CHOOSE[n][j] / (j + 1) as f64;
            }
            j += 1;
        }
        n += 1;
    }
    out
};

/// The means of `s^{2n}` from each axis's [`axis_means`]: by the multinomial theorem and the
/// axes' independence, `Σ_{i+j+k=n} n!/(i!j!k!) X_i Y_j Z_k` with `X_i` the x axis's mean of its
/// `2i`-th power, as two convolutions of `X_i/i!`.
fn even_powers(means: &[[f64; 17]; 3]) -> [f64; EVEN_POWERS] {
    let scaled =
        |a: usize| -> [f64; EVEN_POWERS] { std::array::from_fn(|i| means[a][2 * i] * INVERSE_FACTORIAL[i]) };
    let (xs, ys, zs) = (scaled(0), scaled(1), scaled(2));
    let (mut xy, mut out) = ([0.0f64; EVEN_POWERS], [0.0f64; EVEN_POWERS]);
    for i in 0..EVEN_POWERS {
        for n in i..EVEN_POWERS {
            xy[n] += xs[i] * ys[n - i];
        }
    }
    for k in 0..EVEN_POWERS {
        for n in k..EVEN_POWERS {
            out[n] += xy[n - k] * zs[k];
        }
    }
    for (o, f) in out.iter_mut().zip(FACTORIAL) {
        *o *= f;
    }
    out
}

/// `n!` for `n = 0 … 8`, exact in `f64`.
const FACTORIAL: [f64; EVEN_POWERS] = [1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0];

/// `1/n!` for `n = 0 … 8`.
const INVERSE_FACTORIAL: [f64; EVEN_POWERS] = {
    let mut out = [1.0; EVEN_POWERS];
    let mut n = 0;
    while n < EVEN_POWERS {
        out[n] = 1.0 / FACTORIAL[n];
        n += 1;
    }
    out
};

/// Pascal's triangle to row 16, exact in `f64`.
const CHOOSE: [[f64; 17]; 17] = {
    let mut out = [[0.0f64; 17]; 17];
    let mut n = 0;
    while n < 17 {
        out[n][0] = 1.0;
        let mut k = 1;
        while k <= n {
            out[n][k] = out[n - 1][k - 1] + if k < n { out[n - 1][k] } else { 0.0 };
            k += 1;
        }
        n += 1;
    }
    out
};

/// The true `Σ |m| s^l` of uniform cubes `(centre, mass, side)` about `centre` for even `l`
/// (exact, [`cube_even_powers`]), and for odd `l` the Cauchy–Schwarz bound `√(A_{l−1} A_{l+1})`
/// of the exact even ones, which is never below the truth: what a [`Summary`]'s `absolute` must
/// not be below. For tests of the bounds and for measuring how loose they are.
#[must_use]
pub fn cubes_absolute(
    centre: Vec3,
    cubes: impl IntoIterator<Item = (Vec3, f64, f64)>,
) -> [f64; ABSOLUTE_ORDERS] {
    // ABSOLUTE_ORDERS is odd: its last order, 16, is even.
    let mut out = [0.0; ABSOLUTE_ORDERS];
    for (at, mass, side) in cubes {
        for (n, p) in cube_even_powers(at - centre, side).into_iter().enumerate() {
            out[2 * n] += mass.abs() * p;
        }
    }
    for l in (1..ABSOLUTE_ORDERS).step_by(2) {
        out[l] = (out[l - 1] * out[l + 1]).sqrt();
    }
    out
}

#[cfg(test)]
mod tests;
