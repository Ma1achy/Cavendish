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

/// `√3`, rounded to the nearest `f64` (checked bit-for-bit against `3f64.sqrt()` in tests).
const SQRT_3: f64 = 1.732_050_807_568_877_293_527_446_341_505_872_367;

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
    #[inline]
    pub fn add_cube(&mut self, at: Vec3, mass: f64, side: f64) {
        if mass == 0.0 {
            return;
        }
        let u = at - self.centre;
        let u = [u.x, u.y, u.z];
        let own = mass * side * side / 12.0;
        self.mass += mass;
        self.first[0] += mass * u[0];
        self.first[1] += mass * u[1];
        self.first[2] += mass * u[2];
        self.second[0] += mass * u[0] * u[0] + own;
        self.second[3] += mass * u[0] * u[1] + 0.0;
        self.second[4] += mass * u[0] * u[2] + 0.0;
        self.second[1] += mass * u[1] * u[1] + own;
        self.second[5] += mass * u[1] * u[2] + 0.0;
        self.second[2] += mass * u[2] * u[2] + own;
        for (slot, &(a, b, c)) in THIRD.iter().enumerate() {
            let spread = |p: usize, q: usize, r: usize| if p == q { own * u[r] } else { 0.0 };
            self.third[slot] +=
                mass * u[a] * u[b] * u[c] + spread(a, b, c) + spread(a, c, b) + spread(b, c, a);
        }
        // The fourth and fifth, and the even absolute moments below, from each axis's means `E(u_a + v_a)^n`
        // over the cube (`v` the offset within it): its three axes are independent, so a moment
        // with `n_a` places on axis `a` is `m Π_a E(u_a + v_a)^{n_a}` (TASK-S25-16, TASK-S25-52).
        let (low, even_means) = axis_means_split(u, side);
        add_fourth_and_fifth(&mut self.fourth, &mut self.fifth, mass, &low);
        let weight = mass.abs();
        let d2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        let far = d2.sqrt() + 0.5 * side * SQRT_3;
        let h2 = side * side;
        // The even orders exact (`cube_even_powers`; 2 and 4 in closed form), and each odd one
        // the smaller of the far corner's and Cauchy–Schwarz's `√(A_{k−1} A_{k+1})` of the exact
        // even ones: both hold for the cube alone, so their sum over cubes holds (TASK-S25-16).
        // TASK-S25-52: keep exact IEEE-754 left-to-right op order while batching the 8 odd
        // `f64::sqrt` calls into two `[f64; 4]` chunks so LLVM lowers them to SIMD `sqrtpd` /
        // `vsqrtpd` / `fsqrt` / `f64x2.sqrt` with 0-ULP bit identity.
        if side > 0.0 {
            let even = even_powers_from(&even_means);
            let r0 =
                [even[0] * even[1], even[1] * even[2], even[2] * even[3], even[3] * even[4]].map(f64::sqrt);
            let r1 =
                [even[4] * even[5], even[5] * even[6], even[6] * even[7], even[7] * even[8]].map(f64::sqrt);
            let mut power = weight;
            self.absolute[0] += weight;
            power *= far;
            self.absolute[1] += power.min(weight * r0[0]);
            power *= far;
            self.absolute[2] += weight * (d2 + 0.25 * h2);
            power *= far;
            self.absolute[3] += power.min(weight * r0[1]);
            power *= far;
            self.absolute[4] += weight * (d2 * d2 + 5.0 * d2 * h2 / 6.0 + 19.0 * h2 * h2 / 240.0);
            power *= far;
            self.absolute[5] += power.min(weight * r0[2]);
            power *= far;
            self.absolute[6] += weight * even[3];
            power *= far;
            self.absolute[7] += power.min(weight * r0[3]);
            power *= far;
            self.absolute[8] += weight * even[4];
            power *= far;
            self.absolute[9] += power.min(weight * r1[0]);
            power *= far;
            self.absolute[10] += weight * even[5];
            power *= far;
            self.absolute[11] += power.min(weight * r1[1]);
            power *= far;
            self.absolute[12] += weight * even[6];
            power *= far;
            self.absolute[13] += power.min(weight * r1[2]);
            power *= far;
            self.absolute[14] += weight * even[7];
            power *= far;
            self.absolute[15] += power.min(weight * r1[3]);
            self.absolute[16] += weight * even[8];
        } else {
            let mut power = weight;
            for (k, a) in self.absolute.iter_mut().enumerate() {
                *a += match k {
                    0 => weight,
                    2 => weight * (d2 + 0.25 * h2),
                    4 => weight * (d2 * d2 + 5.0 * d2 * h2 / 6.0 + 19.0 * h2 * h2 / 240.0),
                    _ if side == 0.0 => power,
                    _ if k % 2 == 0 => weight * 0.0,
                    _ if k + 1 < ABSOLUTE_ORDERS => power.min(weight * 0.0f64.sqrt()),
                    _ => power,
                };
                power *= far;
            }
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
        out.kept = self.kept;
        if self.is_empty()
            && m == 0.0
            && self.first == [0.0; 3]
            && self.second == [0.0; 6]
            && self.third == [0.0; 10]
            && self.fourth == [0.0; 15]
            && self.fifth == [0.0; 21]
            && d[0].is_finite()
            && d[1].is_finite()
            && d[2].is_finite()
        {
            return out;
        }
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
            let mut v = self.fourth[slot];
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
        // The fifth: Π(u_i − δ_i) expanded over the 31 non-empty subsets of `1..32` in exact mask
        // order (TASK-S25-52: precomputed `-δ` products and raw-moment indices, 0-ULP identical).
        let neg_d = neg_step_products(d);
        let mut raw = [0.0f64; 35];
        raw[0] = m;
        raw[1..4].copy_from_slice(&self.first);
        raw[4..10].copy_from_slice(&self.second);
        raw[10..20].copy_from_slice(&self.third);
        raw[20..35].copy_from_slice(&self.fourth);
        for (slot, terms) in FIFTH_SHIFT_TERMS.iter().enumerate() {
            let mut v = self.fifth[slot];
            for &(prod_idx, raw_idx) in terms {
                v += neg_d[prod_idx as usize] * raw[raw_idx as usize];
            }
            out.fifth[slot] = v;
        }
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
        let mut powers = [1.0; ABSOLUTE_ORDERS];
        for m in 1..ABSOLUTE_ORDERS {
            powers[m] = powers[m - 1] * delta;
        }
        let mut cap = self.absolute[0];
        for (l, slot) in out.iter_mut().enumerate().skip(1) {
            cap *= reach;
            let row = &CHOOSE[l];
            let mut sum = 0.0;
            for k in (0..=l).rev() {
                sum += row[k] * self.absolute[k] * powers[l - k];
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

    /// Paired interferometer evaluation of [`Self::difference_to`], sharing `across` and
    /// `horizontal = across[0]² + across[1]²` across both interferometers.
    #[inline]
    #[must_use]
    pub fn difference_to_paired(
        &self,
        order: usize,
        across: [f64; 2],
        below: [f64; 2],
        above: [f64; 2],
        gap: f64,
    ) -> [f64; 2] {
        let order = order.min(self.kept);
        let horizontal = across[0] * across[0] + across[1] * across[1];
        let [b0, b1] = [(horizontal + below[0] * below[0]).sqrt(), (horizontal + below[1] * below[1]).sqrt()];
        let [a0, a1] = [(horizontal + above[0] * above[0]).sqrt(), (horizontal + above[1] * above[1]).sqrt()];
        let k1_0 = gap * (below[0] + above[0]) / (a0 * b0 * (a0 + b0));
        let k1_1 = gap * (below[1] + above[1]) / (a1 * b1 * (a1 + b1));
        let mut s0 = self.mass * k1_0;
        let mut s1 = self.mass * k1_1;
        if order >= 1 {
            let f_xy = self.first[0] * across[0] + self.first[1] * across[1];
            let k3_0 = k1_0 * (1.0 / (a0 * a0) + 1.0 / (a0 * b0) + 1.0 / (b0 * b0));
            let k3_1 = k1_1 * (1.0 / (a1 * a1) + 1.0 / (a1 * b1) + 1.0 / (b1 * b1));
            s0 += f_xy * k3_0 + self.first[2] * (-gap / (a0 * a0 * a0) + below[0] * k3_0);
            s1 += f_xy * k3_1 + self.first[2] * (-gap / (a1 * a1 * a1) + below[1] * k3_1);
        }
        if order >= 2 {
            s0 += self.higher(order, [across[0], across[1], above[0]])
                - self.higher(order, [across[0], across[1], below[0]]);
            s1 += self.higher(order, [across[0], across[1], above[1]])
                - self.higher(order, [across[0], across[1], below[1]]);
        }
        [-s0, -s1]
    }

    /// Precomputes the vertical-line polynomial invariants of `self` for [`VerticalLinePoly::eval_4`]:
    /// `(V(z) − V(z_m))/G` along the vertical line at `across = [dx, dy]` with fixed midpoint
    /// `below = z_m − centre.z` evaluated at batches of 4 heights `above_4 = z_4 − centre.z`.
    #[must_use]
    pub fn vertical_line_poly(&self, order: usize, across: [f64; 2], below: f64) -> VerticalLinePoly {
        let order = order.min(self.kept).min(5);
        let dx = across[0];
        let dy = across[1];
        let horiz = dx * dx + dy * dy;
        let b = (horiz + below * below).sqrt();
        let inv_b = 1.0 / b;
        let inv_b2 = inv_b * inv_b;
        let f_xy = self.first[0] * dx + self.first[1] * dy;
        let higher_mid = if order >= 2 { self.higher(order, [dx, dy, below]) } else { 0.0 };
        let mut q = [0.0; 3];
        let mut o = [0.0; 4];
        let mut h = [0.0; 5];
        let mut p = [0.0; 6];
        if order >= 2 {
            let s = &self.second;
            let tr_s = s[0] + s[1] + s[2];
            q[0] = 3.0 * (s[0] * dx * dx + s[1] * dy * dy + 2.0 * s[3] * dx * dy) - horiz * tr_s;
            q[1] = 6.0 * (s[4] * dx + s[5] * dy);
            q[2] = 3.0 * s[2] - tr_s;
        }
        if order >= 3 {
            let t = &self.third;
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let tx = t[0] + t[5] + t[7];
            let ty = t[3] + t[1] + t[8];
            let tz = t[4] + t[6] + t[2];
            let tr_xy = tx * dx + ty * dy;
            let c0 = t[0] * dx2 * dx + t[1] * dy2 * dy + 3.0 * dx * dy * (t[3] * dx + t[5] * dy);
            let c1 = 3.0 * (t[4] * dx2 + t[6] * dy2 + 2.0 * t[9] * dx * dy);
            let c2 = 3.0 * (t[7] * dx + t[8] * dy);
            let c3 = t[2];
            o[0] = 5.0 * c0 - 3.0 * horiz * tr_xy;
            o[1] = 5.0 * c1 - 3.0 * horiz * tz;
            o[2] = 5.0 * c2 - 3.0 * tr_xy;
            o[3] = 5.0 * c3 - 3.0 * tz;
        }
        if order >= 4 {
            let f = &self.fourth;
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let h2_xx = f[0] + f[9] + f[10];
            let h2_yy = f[9] + f[1] + f[11];
            let h2_zz = f[10] + f[11] + f[2];
            let h2_xy = f[3] + f[5] + f[14];
            let h2_xz = f[4] + f[13] + f[7];
            let h2_yz = f[12] + f[6] + f[8];
            let zero = h2_xx + h2_yy + h2_zz;
            let f0 = f[0] * dx2 * dx2
                + f[1] * dy2 * dy2
                + 4.0 * dx * dy * (f[3] * dx2 + f[5] * dy2)
                + 6.0 * f[9] * dx2 * dy2;
            let f1 = 4.0 * (f[4] * dx2 * dx + f[6] * dy2 * dy) + 12.0 * dx * dy * (f[12] * dx + f[13] * dy);
            let f2 = 6.0 * (f[10] * dx2 + f[11] * dy2) + 12.0 * f[14] * dx * dy;
            let f3 = 4.0 * (f[7] * dx + f[8] * dy);
            let f4 = f[2];
            let t0 = h2_xx * dx2 + h2_yy * dy2 + 2.0 * h2_xy * dx * dy;
            let t1 = 2.0 * (h2_xz * dx + h2_yz * dy);
            let t2 = h2_zz;
            h[0] = 35.0 * f0 - 30.0 * horiz * t0 + 3.0 * horiz * horiz * zero;
            h[1] = 35.0 * f1 - 30.0 * horiz * t1;
            h[2] = 35.0 * f2 - 30.0 * (horiz * t2 + t0) + 6.0 * horiz * zero;
            h[3] = 35.0 * f3 - 30.0 * t1;
            h[4] = 35.0 * f4 - 30.0 * t2 + 3.0 * zero;
        }
        if order >= 5 {
            let f = &self.fifth;
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let dx3 = dx2 * dx;
            let dy3 = dy2 * dy;
            let dx4 = dx2 * dx2;
            let dy4 = dy2 * dy2;
            let t3_xxx = f[0] + f[3] + f[5];
            let t3_yyy = f[6] + f[15] + f[17];
            let t3_zzz = f[9] + f[18] + f[20];
            let t3_xxy = f[1] + f[6] + f[8];
            let t3_xxz = f[2] + f[7] + f[9];
            let t3_xyy = f[3] + f[10] + f[12];
            let t3_yyz = f[7] + f[16] + f[18];
            let t3_xzz = f[5] + f[12] + f[14];
            let t3_yzz = f[8] + f[17] + f[19];
            let t3_xyz = f[4] + f[11] + f[13];
            let v1_x = t3_xxx + t3_xyy + t3_xzz;
            let v1_y = t3_xxy + t3_yyy + t3_yzz;
            let v1_z = t3_xxz + t3_yyz + t3_zzz;
            let p5_0 = f[0] * dx4 * dx
                + 5.0 * f[1] * dx4 * dy
                + 10.0 * f[3] * dx3 * dy2
                + 10.0 * f[6] * dx2 * dy3
                + 5.0 * f[10] * dx * dy4
                + f[15] * dy4 * dy;
            let p5_1 = 5.0 * f[2] * dx4
                + 20.0 * f[4] * dx3 * dy
                + 30.0 * f[7] * dx2 * dy2
                + 20.0 * f[11] * dx * dy3
                + 5.0 * f[16] * dy4;
            let p5_2 =
                10.0 * f[5] * dx3 + 30.0 * f[8] * dx2 * dy + 30.0 * f[12] * dx * dy2 + 10.0 * f[17] * dy3;
            let p5_3 = 10.0 * f[9] * dx2 + 20.0 * f[13] * dx * dy + 10.0 * f[18] * dy2;
            let p5_4 = 5.0 * (f[14] * dx + f[19] * dy);
            let p5_5 = f[20];
            let u0 = t3_xxx * dx3 + t3_yyy * dy3 + 3.0 * dx * dy * (t3_xxy * dx + t3_xyy * dy);
            let u1 = 3.0 * (t3_xxz * dx2 + t3_yyz * dy2 + 2.0 * t3_xyz * dx * dy);
            let u2 = 3.0 * (t3_xzz * dx + t3_yzz * dy);
            let u3 = t3_zzz;
            let w0 = v1_x * dx + v1_y * dy;
            let w1 = v1_z;
            p[0] = 63.0 * p5_0 - 70.0 * horiz * u0 + 15.0 * horiz * horiz * w0;
            p[1] = 63.0 * p5_1 - 70.0 * horiz * u1 + 15.0 * horiz * horiz * w1;
            p[2] = 63.0 * p5_2 - 70.0 * (horiz * u2 + u0) + 30.0 * horiz * w0;
            p[3] = 63.0 * p5_3 - 70.0 * (horiz * u3 + u1) + 30.0 * horiz * w1;
            p[4] = 63.0 * p5_4 - 70.0 * u2 + 15.0 * w0;
            p[5] = 63.0 * p5_5 - 70.0 * u3 + 15.0 * w1;
        }
        VerticalLinePoly {
            order: order as u8,
            horiz,
            below,
            b,
            inv_b,
            inv_b2,
            mass: self.mass,
            f_xy,
            fz: self.first[2],
            higher_mid,
            q,
            o,
            h,
            p,
        }
    }

    /// `−V/G`'s quadrupole, (for `order` 3) octupole, (for 4) hexadecapole and (for 5) fifth-order
    /// terms at offset `d` from the centre, kg/m: unrolled symmetric contractions using a single
    /// `1/R` instead of nested table lookups and repeated divisions.
    #[inline]
    fn higher(&self, order: usize, d: [f64; 3]) -> f64 {
        let (dx, dy, dz) = (d[0], d[1], d[2]);
        let (dx2, dy2, dz2) = (dx * dx, dy * dy, dz * dz);
        let r2 = dx2 + dy2 + dz2;
        let r = r2.sqrt();
        let inv_r = 1.0 / r;
        let inv_r2 = inv_r * inv_r;
        let inv_r4 = inv_r2 * inv_r2;
        let inv_r5 = inv_r4 * inv_r;
        let s = &self.second;
        let quad = 3.0
            * (s[0] * dx2
                + s[1] * dy2
                + s[2] * dz2
                + 2.0 * (s[3] * dx * dy + s[4] * dx * dz + s[5] * dy * dz))
            - r2 * (s[0] + s[1] + s[2]);
        let mut out = 0.5 * quad * inv_r5;
        if order >= 3 {
            let t = &self.third;
            let cube = t[0] * dx2 * dx
                + t[1] * dy2 * dy
                + t[2] * dz2 * dz
                + 3.0
                    * (t[3] * dx2 * dy
                        + t[4] * dx2 * dz
                        + t[5] * dx * dy2
                        + t[6] * dy2 * dz
                        + t[7] * dx * dz2
                        + t[8] * dy * dz2)
                + 6.0 * t[9] * dx * dy * dz;
            let trace = (t[0] + t[5] + t[7]) * dx + (t[3] + t[1] + t[8]) * dy + (t[4] + t[6] + t[2]) * dz;
            let inv_r7 = inv_r5 * inv_r2;
            out += 0.5 * (5.0 * cube - 3.0 * r2 * trace) * inv_r7;
        }
        if order >= 4 {
            let f = &self.fourth;
            let (dx3, dy3, dz3) = (dx2 * dx, dy2 * dy, dz2 * dz);
            let four = f[0] * dx2 * dx2
                + f[1] * dy2 * dy2
                + f[2] * dz2 * dz2
                + 4.0
                    * (f[3] * dx3 * dy
                        + f[4] * dx3 * dz
                        + f[5] * dx * dy3
                        + f[6] * dy3 * dz
                        + f[7] * dx * dz3
                        + f[8] * dy * dz3)
                + 6.0 * (f[9] * dx2 * dy2 + f[10] * dx2 * dz2 + f[11] * dy2 * dz2)
                + 12.0 * dx * dy * dz * (f[12] * dx + f[13] * dy + f[14] * dz);
            let h2_xx = f[0] + f[9] + f[10];
            let h2_yy = f[9] + f[1] + f[11];
            let h2_zz = f[10] + f[11] + f[2];
            let h2_xy = f[3] + f[5] + f[14];
            let h2_xz = f[4] + f[13] + f[7];
            let h2_yz = f[12] + f[6] + f[8];
            let two = h2_xx * dx2
                + h2_yy * dy2
                + h2_zz * dz2
                + 2.0 * (h2_xy * dx * dy + h2_xz * dx * dz + h2_yz * dy * dz);
            let zero = h2_xx + h2_yy + h2_zz;
            let r4 = r2 * r2;
            let inv_r9 = inv_r4 * inv_r5;
            out += 0.125 * (35.0 * four - 30.0 * r2 * two + 3.0 * r4 * zero) * inv_r9;
        }
        if order >= 5 {
            let f = &self.fifth;
            let (dx3, dy3, dz3) = (dx2 * dx, dy2 * dy, dz2 * dz);
            let (dx4, dy4, dz4) = (dx2 * dx2, dy2 * dy2, dz2 * dz2);
            let five = f[0] * dx4 * dx
                + f[15] * dy4 * dy
                + f[20] * dz4 * dz
                + 5.0
                    * (f[1] * dx4 * dy
                        + f[2] * dx4 * dz
                        + f[10] * dx * dy4
                        + f[16] * dy4 * dz
                        + f[14] * dx * dz4
                        + f[19] * dy * dz4)
                + 10.0
                    * (f[3] * dx3 * dy2
                        + f[5] * dx3 * dz2
                        + f[6] * dx2 * dy3
                        + f[17] * dy3 * dz2
                        + f[9] * dx2 * dz3
                        + f[18] * dy2 * dz3)
                + 20.0 * dx * dy * dz * (f[4] * dx2 + f[11] * dy2 + f[13] * dz2)
                + 30.0 * dx * dy * dz * (f[7] * dx * dy + f[8] * dx * dz + f[12] * dy * dz);
            let t3_xxx = f[0] + f[3] + f[5];
            let t3_yyy = f[6] + f[15] + f[17];
            let t3_zzz = f[9] + f[18] + f[20];
            let t3_xxy = f[1] + f[6] + f[8];
            let t3_xxz = f[2] + f[7] + f[9];
            let t3_xyy = f[3] + f[10] + f[12];
            let t3_yyz = f[7] + f[16] + f[18];
            let t3_xzz = f[5] + f[12] + f[14];
            let t3_yzz = f[8] + f[17] + f[19];
            let t3_xyz = f[4] + f[11] + f[13];
            let three = t3_xxx * dx3
                + t3_yyy * dy3
                + t3_zzz * dz3
                + 3.0
                    * (t3_xxy * dx2 * dy
                        + t3_xxz * dx2 * dz
                        + t3_xyy * dx * dy2
                        + t3_yyz * dy2 * dz
                        + t3_xzz * dx * dz2
                        + t3_yzz * dy * dz2)
                + 6.0 * t3_xyz * dx * dy * dz;
            let one = (t3_xxx + t3_xyy + t3_xzz) * dx
                + (t3_xxy + t3_yyy + t3_yzz) * dy
                + (t3_xxz + t3_yyz + t3_zzz) * dz;
            let r4 = r2 * r2;
            let inv_r11 = inv_r4 * inv_r4 * inv_r2 * inv_r;
            out += 0.125 * (63.0 * five - 70.0 * r2 * three + 15.0 * r4 * one) * inv_r11;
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
    #[inline]
    #[must_use]
    pub fn bound(&self, distance: f64, separation: f64) -> f64 {
        let value = 2.0 * distance / separation.abs();
        self.bound_by_impl(self.kept + 1, |l| ((l + 1) as f64).min(value), distance, separation)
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
        self.bound_by_impl(first, factor, distance, separation)
    }

    #[inline]
    fn bound_by_impl(
        &self,
        first: usize,
        mut factor: impl FnMut(usize) -> f64,
        distance: f64,
        separation: f64,
    ) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        if distance.is_nan() || distance <= 0.0 || self.reach >= distance {
            return f64::INFINITY;
        }
        let inv_d = 1.0 / distance;
        let q = self.reach * inv_d;
        let inv_d2 = inv_d * inv_d;
        let inv_d4 = inv_d2 * inv_d2;
        let mut scale = match first {
            6 => inv_d4 * inv_d4, // d^-8
            4 => inv_d4 * inv_d2, // d^-6
            _ => distance.powi(-(first as i32 + 2)),
        };
        let mut sum = 0.0;
        for (l, &abs_l) in self.absolute.iter().enumerate().skip(first) {
            sum += factor(l) * abs_l * scale;
            scale *= inv_d;
        }
        // The tail: (l + 1) A_16 e^{l−16} / R^{l+2} for l > 16, that is A_16/R^18 (l + 1) q^{l−16}.
        let inv_d18 = inv_d4 * inv_d4 * inv_d4 * inv_d4 * inv_d2;
        let last = self.absolute[ABSOLUTE_ORDERS - 1] * inv_d18;
        let (mut power, mut l) = (q, ABSOLUTE_ORDERS);
        while power > 1e-17 && l < 4000 {
            sum += factor(l) * last * power;
            power *= q;
            l += 1;
        }
        separation.abs() * sum
    }
}

/// Precomputed vertical-line multipole polynomial coefficients for a [`Summary`] node at fixed
/// horizontal offset `(dx, dy)` and midpoint `below = z_m − centre.z`.
///
/// Allows `Local::gather` to evaluate `(V(z) − V(z_m))/G` in 4-wide `[f64; 4]` SIMD across
/// batches of Chebyshev sample heights `above = z − centre.z`.
#[derive(Clone, Copy, Debug)]
pub struct VerticalLinePoly {
    order: u8,
    horiz: f64,
    below: f64,
    b: f64,
    inv_b: f64,
    inv_b2: f64,
    mass: f64,
    f_xy: f64,
    fz: f64,
    higher_mid: f64,
    q: [f64; 3],
    o: [f64; 4],
    h: [f64; 5],
    p: [f64; 6],
}

impl VerticalLinePoly {
    /// Evaluates `(V(z) − V(z_m))/G` at 4 `above` heights `[f64; 4]` simultaneously, where
    /// `above[i] = z[i] − centre.z` and `gap[i] = z_m − z[i]` (passed directly to avoid
    /// cancellation when `|centre.z| ≫ |z[i] − z_m|`).
    #[inline]
    #[must_use]
    pub fn eval_4(&self, above: [f64; 4], gap: [f64; 4]) -> [f64; 4] {
        let a2 = [
            self.horiz + above[0] * above[0],
            self.horiz + above[1] * above[1],
            self.horiz + above[2] * above[2],
            self.horiz + above[3] * above[3],
        ];
        let a = [a2[0].sqrt(), a2[1].sqrt(), a2[2].sqrt(), a2[3].sqrt()];
        let inv_a = [1.0 / a[0], 1.0 / a[1], 1.0 / a[2], 1.0 / a[3]];
        let inv_a2 = [inv_a[0] * inv_a[0], inv_a[1] * inv_a[1], inv_a[2] * inv_a[2], inv_a[3] * inv_a[3]];
        let b = self.b;
        let k1 = [
            gap[0] * (self.below + above[0]) * (inv_a[0] * self.inv_b) / (a[0] + b),
            gap[1] * (self.below + above[1]) * (inv_a[1] * self.inv_b) / (a[1] + b),
            gap[2] * (self.below + above[2]) * (inv_a[2] * self.inv_b) / (a[2] + b),
            gap[3] * (self.below + above[3]) * (inv_a[3] * self.inv_b) / (a[3] + b),
        ];
        let mut sum = [self.mass * k1[0], self.mass * k1[1], self.mass * k1[2], self.mass * k1[3]];
        if self.order >= 1 {
            let k3 = [
                k1[0] * (inv_a2[0] + inv_a[0] * self.inv_b + self.inv_b2),
                k1[1] * (inv_a2[1] + inv_a[1] * self.inv_b + self.inv_b2),
                k1[2] * (inv_a2[2] + inv_a[2] * self.inv_b + self.inv_b2),
                k1[3] * (inv_a2[3] + inv_a[3] * self.inv_b + self.inv_b2),
            ];
            let inv_a3 =
                [inv_a2[0] * inv_a[0], inv_a2[1] * inv_a[1], inv_a2[2] * inv_a[2], inv_a2[3] * inv_a[3]];
            sum[0] += self.f_xy * k3[0] + self.fz * (-gap[0] * inv_a3[0] + self.below * k3[0]);
            sum[1] += self.f_xy * k3[1] + self.fz * (-gap[1] * inv_a3[1] + self.below * k3[1]);
            sum[2] += self.f_xy * k3[2] + self.fz * (-gap[2] * inv_a3[2] + self.below * k3[2]);
            sum[3] += self.f_xy * k3[3] + self.fz * (-gap[3] * inv_a3[3] + self.below * k3[3]);
        }
        if self.order >= 2 {
            let inv_a4 =
                [inv_a2[0] * inv_a2[0], inv_a2[1] * inv_a2[1], inv_a2[2] * inv_a2[2], inv_a2[3] * inv_a2[3]];
            let inv_a5 =
                [inv_a4[0] * inv_a[0], inv_a4[1] * inv_a[1], inv_a4[2] * inv_a[2], inv_a4[3] * inv_a[3]];
            let mut hi = [
                0.5 * (self.q[0] + above[0] * (self.q[1] + above[0] * self.q[2])) * inv_a5[0],
                0.5 * (self.q[0] + above[1] * (self.q[1] + above[1] * self.q[2])) * inv_a5[1],
                0.5 * (self.q[0] + above[2] * (self.q[1] + above[2] * self.q[2])) * inv_a5[2],
                0.5 * (self.q[0] + above[3] * (self.q[1] + above[3] * self.q[2])) * inv_a5[3],
            ];
            if self.order >= 3 {
                let inv_a7 = [
                    inv_a5[0] * inv_a2[0],
                    inv_a5[1] * inv_a2[1],
                    inv_a5[2] * inv_a2[2],
                    inv_a5[3] * inv_a2[3],
                ];
                for i in 0..4 {
                    let dz = above[i];
                    hi[i] +=
                        0.5 * (self.o[0] + dz * (self.o[1] + dz * (self.o[2] + dz * self.o[3]))) * inv_a7[i];
                }
            }
            if self.order >= 4 {
                let inv_a9 = [
                    inv_a5[0] * inv_a4[0],
                    inv_a5[1] * inv_a4[1],
                    inv_a5[2] * inv_a4[2],
                    inv_a5[3] * inv_a4[3],
                ];
                for i in 0..4 {
                    let dz = above[i];
                    hi[i] += 0.125
                        * (self.h[0]
                            + dz * (self.h[1] + dz * (self.h[2] + dz * (self.h[3] + dz * self.h[4]))))
                        * inv_a9[i];
                }
            }
            if self.order >= 5 {
                let inv_a11 = [
                    inv_a5[0] * inv_a4[0] * inv_a2[0],
                    inv_a5[1] * inv_a4[1] * inv_a2[1],
                    inv_a5[2] * inv_a4[2] * inv_a2[2],
                    inv_a5[3] * inv_a4[3] * inv_a2[3],
                ];
                for i in 0..4 {
                    let dz = above[i];
                    hi[i] += 0.125
                        * (self.p[0]
                            + dz * (self.p[1]
                                + dz * (self.p[2] + dz * (self.p[3] + dz * (self.p[4] + dz * self.p[5])))))
                        * inv_a11[i];
                }
            }
            sum[0] += hi[0] - self.higher_mid;
            sum[1] += hi[1] - self.higher_mid;
            sum[2] += hi[2] - self.higher_mid;
            sum[3] += hi[3] - self.higher_mid;
        }
        [-sum[0], -sum[1], -sum[2], -sum[3]]
    }

    /// Scalar evaluation at a single `above` height and `gap = z_m − z`, sharing the precomputed
    /// midpoint polynomial.
    #[inline]
    #[must_use]
    pub fn eval_1(&self, above: f64, gap: f64) -> f64 {
        self.eval_4([above, above, above, above], [gap, gap, gap, gap])[0]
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

/// How many places each axis holds in each of [`FOURTH`]'s sets.
#[cfg(test)]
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
#[cfg(test)]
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

/// For each of [`FIFTH`]'s 21 slots and each mask `1..32` in ascending order, `(prod_idx, raw_idx)`
/// into [`neg_step_products`] (`55` sorted products of `−δ`) and the 35-slot raw-moment buffer
/// (`[mass, first(3), second(6), third(10), fourth(15)]`), matching the exact `mask = 1..32` order.
const FIFTH_SHIFT_TERMS: [[(u8, u8); 31]; 21] = {
    let mut out = [[(0u8, 0u8); 31]; 21];
    let mut slot = 0;
    while slot < 21 {
        let x = FIFTH[slot];
        let mut mask = 1u32;
        while mask < 32 {
            let mut picked = [0usize; 5];
            let mut rest = [0usize; 4];
            let (mut np, mut nr) = (0, 0);
            let mut k = 0;
            while k < 5 {
                if (mask >> k) & 1 == 1 {
                    picked[np] = x[k];
                    np += 1;
                } else {
                    rest[nr] = x[k];
                    nr += 1;
                }
                k += 1;
            }
            let prod_idx = match np {
                1 => picked[0],
                2 => 3 + second_index(picked[0], picked[1]),
                3 => 9 + third_index(picked[0], picked[1], picked[2]),
                4 => 19 + fourth_slot(picked[0], picked[1], picked[2], picked[3]),
                _ => 34 + fifth_slot(picked),
            };
            let raw_idx = match nr {
                0 => 0,
                1 => 1 + rest[0],
                2 => 4 + second_index(rest[0], rest[1]),
                3 => 10 + third_index(rest[0], rest[1], rest[2]),
                _ => 20 + fourth_slot(rest[0], rest[1], rest[2], rest[3]),
            };
            out[slot][(mask - 1) as usize] = (prod_idx as u8, raw_idx as u8);
            mask += 1;
        }
        slot += 1;
    }
    out
};

/// All 55 non-empty sorted products of `[-d[0], -d[1], -d[2]]` of degree `1..=5`, formed in exact
/// left-to-right order `(((1.0 * (-d[a0])) * (-d[a1])) * ...)` to match [`FIFTH_SHIFT_TERMS`].
#[inline]
fn neg_step_products(d: [f64; 3]) -> [f64; 55] {
    const SECOND_AXES: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    let nd = [-d[0], -d[1], -d[2]];
    let mut out = [0.0f64; 55];
    out[0] = nd[0];
    out[1] = nd[1];
    out[2] = nd[2];
    for (i, &(a, b)) in SECOND_AXES.iter().enumerate() {
        out[3 + i] = nd[a] * nd[b];
    }
    for (i, &(a, b, c)) in THIRD.iter().enumerate() {
        out[9 + i] = out[3 + second_index(a, b)] * nd[c];
    }
    for (i, &(a, b, c, e)) in FOURTH.iter().enumerate() {
        out[19 + i] = out[9 + third_index(a, b, c)] * nd[e];
    }
    for (i, &[a, b, c, e, f]) in FIFTH.iter().enumerate() {
        out[34 + i] = out[19 + fourth_slot(a, b, c, e)] * nd[f];
    }
    out
}

/// Unrolled fourth and fifth moment updates from `low[a][n] = E(u_a + v_a)^n` (`n = 0..=5`),
/// preserving exact left-to-right `(((mass * mx) * my) * mz)` association without dynamic stack loads.
#[inline(always)]
fn add_fourth_and_fifth(fourth: &mut [f64; 15], fifth: &mut [f64; 21], mass: f64, low: &[[f64; 6]; 3]) {
    let [mx, my, mz] = low;
    macro_rules! prod {
        ($nx:literal, $ny:literal, $nz:literal) => {
            mass * mx[$nx] * my[$ny] * mz[$nz]
        };
    }
    // `FOURTH` in exact slot order (`FOURTH_COUNTS`).
    fourth[0] += prod!(4, 0, 0);
    fourth[1] += prod!(0, 4, 0);
    fourth[2] += prod!(0, 0, 4);
    fourth[3] += prod!(3, 1, 0);
    fourth[4] += prod!(3, 0, 1);
    fourth[5] += prod!(1, 3, 0);
    fourth[6] += prod!(0, 3, 1);
    fourth[7] += prod!(1, 0, 3);
    fourth[8] += prod!(0, 1, 3);
    fourth[9] += prod!(2, 2, 0);
    fourth[10] += prod!(2, 0, 2);
    fourth[11] += prod!(0, 2, 2);
    fourth[12] += prod!(2, 1, 1);
    fourth[13] += prod!(1, 2, 1);
    fourth[14] += prod!(1, 1, 2);

    // `FIFTH` in exact lexicographic slot order (`FIFTH_COUNTS`).
    fifth[0] += prod!(5, 0, 0); // [0,0,0,0,0]
    fifth[1] += prod!(4, 1, 0); // [0,0,0,0,1]
    fifth[2] += prod!(4, 0, 1); // [0,0,0,0,2]
    fifth[3] += prod!(3, 2, 0); // [0,0,0,1,1]
    fifth[4] += prod!(3, 1, 1); // [0,0,0,1,2]
    fifth[5] += prod!(3, 0, 2); // [0,0,0,2,2]
    fifth[6] += prod!(2, 3, 0); // [0,0,1,1,1]
    fifth[7] += prod!(2, 2, 1); // [0,0,1,1,2]
    fifth[8] += prod!(2, 1, 2); // [0,0,1,2,2]
    fifth[9] += prod!(2, 0, 3); // [0,0,2,2,2]
    fifth[10] += prod!(1, 4, 0); // [0,1,1,1,1]
    fifth[11] += prod!(1, 3, 1); // [0,1,1,1,2]
    fifth[12] += prod!(1, 2, 2); // [0,1,1,2,2]
    fifth[13] += prod!(1, 1, 3); // [0,1,2,2,2]
    fifth[14] += prod!(1, 0, 4); // [0,2,2,2,2]
    fifth[15] += prod!(0, 5, 0); // [1,1,1,1,1]
    fifth[16] += prod!(0, 4, 1); // [1,1,1,1,2]
    fifth[17] += prod!(0, 3, 2); // [1,1,1,2,2]
    fifth[18] += prod!(0, 2, 3); // [1,1,2,2,2]
    fifth[19] += prod!(0, 1, 4); // [1,2,2,2,2]
    fifth[20] += prod!(0, 0, 5); // [2,2,2,2,2]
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
    even_powers_from(&axis_even_means([u.x, u.y, u.z], side))
}

/// Computes `E(u_a + v_a)^n` over `v_a` uniform on `[−h/2, h/2]` (`h = side`) for all three axes
/// in 4-wide `[f64; 4]` SIMD-friendly lanes, skipping all 90 zero-weight odd orders `n ∈ {7, 9,
/// 11, 13, 15}` while preserving exact IEEE-754 left-to-right `j = 0, 2, …, n & !1` rounding order.
/// Returns `(low[a][0..6], even[a][0..9])` (`even[a][i] = E(u_a + v_a)^{2i}`).
#[inline(always)]
fn axis_means_split(u: [f64; 3], side: f64) -> ([[f64; 6]; 3], [[f64; EVEN_POWERS]; 3]) {
    let u4 = [u[0], u[1], u[2], 0.0];
    let mut p = [[1.0f64; 4]; 17];
    let mut h = [1.0f64; 17];
    for k in 1..17 {
        p[k] = [p[k - 1][0] * u4[0], p[k - 1][1] * u4[1], p[k - 1][2] * u4[2], p[k - 1][3] * u4[3]];
        h[k] = h[k - 1] * 0.5 * side;
    }
    macro_rules! mean4 {
        ($n:literal; 0) => {
            [0.0 + p[$n][0], 0.0 + p[$n][1], 0.0 + p[$n][2], 0.0 + p[$n][3]]
        };
        ($n:literal; 0, $($j:literal),+ $(,)?) => {{
            let mut acc = [0.0 + p[$n][0], 0.0 + p[$n][1], 0.0 + p[$n][2], 0.0 + p[$n][3]];
            $(
                let w = MEAN_TERMS[$n][$j] * h[$j];
                acc = [
                    acc[0] + w * p[$n - $j][0],
                    acc[1] + w * p[$n - $j][1],
                    acc[2] + w * p[$n - $j][2],
                    acc[3] + w * p[$n - $j][3],
                ];
            )+
            acc
        }};
    }
    let m0 = mean4!(0; 0);
    let m1 = mean4!(1; 0);
    let m2 = mean4!(2; 0, 2);
    let m3 = mean4!(3; 0, 2);
    let m4 = mean4!(4; 0, 2, 4);
    let m5 = mean4!(5; 0, 2, 4);
    let m6 = mean4!(6; 0, 2, 4, 6);
    let m8 = mean4!(8; 0, 2, 4, 6, 8);
    let m10 = mean4!(10; 0, 2, 4, 6, 8, 10);
    let m12 = mean4!(12; 0, 2, 4, 6, 8, 10, 12);
    let m14 = mean4!(14; 0, 2, 4, 6, 8, 10, 12, 14);
    let m16 = mean4!(16; 0, 2, 4, 6, 8, 10, 12, 14, 16);
    let low = [
        [m0[0], m1[0], m2[0], m3[0], m4[0], m5[0]],
        [m0[1], m1[1], m2[1], m3[1], m4[1], m5[1]],
        [m0[2], m1[2], m2[2], m3[2], m4[2], m5[2]],
    ];
    let even = [
        [m0[0], m2[0], m4[0], m6[0], m8[0], m10[0], m12[0], m14[0], m16[0]],
        [m0[1], m2[1], m4[1], m6[1], m8[1], m10[1], m12[1], m14[1], m16[1]],
        [m0[2], m2[2], m4[2], m6[2], m8[2], m10[2], m12[2], m14[2], m16[2]],
    ];
    (low, even)
}

/// Even-order axis means only (`n = 0, 2, …, 16`), for [`cube_even_powers`] where odd `n = 1, 3, 5`
/// are not read.
#[inline(always)]
fn axis_even_means(u: [f64; 3], side: f64) -> [[f64; EVEN_POWERS]; 3] {
    let u4 = [u[0], u[1], u[2], 0.0];
    let mut p = [[1.0f64; 4]; 17];
    let mut h = [1.0f64; 17];
    for k in 1..17 {
        p[k] = [p[k - 1][0] * u4[0], p[k - 1][1] * u4[1], p[k - 1][2] * u4[2], p[k - 1][3] * u4[3]];
        h[k] = h[k - 1] * 0.5 * side;
    }
    macro_rules! mean4 {
        ($n:literal; 0) => {
            [0.0 + p[$n][0], 0.0 + p[$n][1], 0.0 + p[$n][2], 0.0 + p[$n][3]]
        };
        ($n:literal; 0, $($j:literal),+ $(,)?) => {{
            let mut acc = [0.0 + p[$n][0], 0.0 + p[$n][1], 0.0 + p[$n][2], 0.0 + p[$n][3]];
            $(
                let w = MEAN_TERMS[$n][$j] * h[$j];
                acc = [
                    acc[0] + w * p[$n - $j][0],
                    acc[1] + w * p[$n - $j][1],
                    acc[2] + w * p[$n - $j][2],
                    acc[3] + w * p[$n - $j][3],
                ];
            )+
            acc
        }};
    }
    let m0 = mean4!(0; 0);
    let m2 = mean4!(2; 0, 2);
    let m4 = mean4!(4; 0, 2, 4);
    let m6 = mean4!(6; 0, 2, 4, 6);
    let m8 = mean4!(8; 0, 2, 4, 6, 8);
    let m10 = mean4!(10; 0, 2, 4, 6, 8, 10);
    let m12 = mean4!(12; 0, 2, 4, 6, 8, 10, 12);
    let m14 = mean4!(14; 0, 2, 4, 6, 8, 10, 12, 14);
    let m16 = mean4!(16; 0, 2, 4, 6, 8, 10, 12, 14, 16);
    [
        [m0[0], m2[0], m4[0], m6[0], m8[0], m10[0], m12[0], m14[0], m16[0]],
        [m0[1], m2[1], m4[1], m6[1], m8[1], m10[1], m12[1], m14[1], m16[1]],
        [m0[2], m2[2], m4[2], m6[2], m8[2], m10[2], m12[2], m14[2], m16[2]],
    ]
}

/// `C(n, j)/(j + 1)`: the weight of `x^{n−j} (h/2)^j` in [`axis_means_split`].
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

/// The means of `s^{2n}` from each axis's even means `even_means[a][i] = E(u_a + v_a)^{2i}`: by
/// the multinomial theorem and the axes' independence, `Σ_{i+j+k=n} n!/(i!j!k!) X_i Y_j Z_k` as
/// two unrolled convolutions of `X_i/i!` in exact `i = 0..=n` and `k = 0..=n` order.
#[inline(always)]
fn even_powers_from(even_means: &[[f64; EVEN_POWERS]; 3]) -> [f64; EVEN_POWERS] {
    let scale = |m: &[f64; EVEN_POWERS]| -> [f64; EVEN_POWERS] {
        std::array::from_fn(|i| m[i] * INVERSE_FACTORIAL[i])
    };
    let (xs, ys, zs) = (scale(&even_means[0]), scale(&even_means[1]), scale(&even_means[2]));
    macro_rules! conv_xy {
        ($n:literal; $($i:literal),+ $(,)?) => {{
            let mut acc = 0.0f64;
            $( acc += xs[$i] * ys[$n - $i]; )+
            acc
        }};
    }
    let xy = [
        conv_xy!(0; 0),
        conv_xy!(1; 0, 1),
        conv_xy!(2; 0, 1, 2),
        conv_xy!(3; 0, 1, 2, 3),
        conv_xy!(4; 0, 1, 2, 3, 4),
        conv_xy!(5; 0, 1, 2, 3, 4, 5),
        conv_xy!(6; 0, 1, 2, 3, 4, 5, 6),
        conv_xy!(7; 0, 1, 2, 3, 4, 5, 6, 7),
        conv_xy!(8; 0, 1, 2, 3, 4, 5, 6, 7, 8),
    ];
    macro_rules! conv_xyz {
        ($n:literal; $($k:literal),+ $(,)?) => {{
            let mut acc = 0.0f64;
            $( acc += xy[$n - $k] * zs[$k]; )+
            acc * FACTORIAL[$n]
        }};
    }
    [
        conv_xyz!(0; 0),
        conv_xyz!(1; 0, 1),
        conv_xyz!(2; 0, 1, 2),
        conv_xyz!(3; 0, 1, 2, 3),
        conv_xyz!(4; 0, 1, 2, 3, 4),
        conv_xyz!(5; 0, 1, 2, 3, 4, 5),
        conv_xyz!(6; 0, 1, 2, 3, 4, 5, 6),
        conv_xyz!(7; 0, 1, 2, 3, 4, 5, 6, 7),
        conv_xyz!(8; 0, 1, 2, 3, 4, 5, 6, 7, 8),
    ]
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
