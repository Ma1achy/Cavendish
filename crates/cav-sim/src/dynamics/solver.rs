//! The soft step's contact rows (TASK-S7-01): one row a contact point, solved at velocity level.
//!
//! The method is Catto's *soft step* (Box2D v3), as `docs/research/rigid-bodies.md` §1.2 B3 "B"
//! has it: per substep gravity, warm start, **one** Gauss–Seidel sweep with *soft* contacts, the
//! positions, then a **relax** sweep with no bias; restitution at velocity level from the
//! pre-solve approach speed above a threshold; Coulomb friction as a circular cone clamped by
//! `μ λₙ`, so a slide stops exactly. No position projection: the bias is a velocity.
//!
//! A row keeps the surface points in each body's own frame (`la`, `lb`), so after the positions
//! move its separation is `n · (pb − pa)` of the moved points, exact for the frozen normal, with no
//! new contact search between the solve and the relax.
//!
//! Arithmetic: `+ − × ÷ √` only.

use cav_core::Vec3;

use super::analytic::ContactPoint;
use super::body::RigidBody;

/// What a row needs to be solved.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    /// Index of the first body.
    pub a: usize,
    /// Index of the second body.
    pub b: usize,
    /// Unit normal from `a` to `b`.
    pub normal: Vec3,
    /// First tangent, unit, perpendicular to `normal`.
    pub t1: Vec3,
    /// Second tangent, `normal × t1`.
    pub t2: Vec3,
    /// The surface point on `a`, in `a`'s frame, metres.
    pub la: Vec3,
    /// The surface point on `b`, in `b`'s frame, metres.
    pub lb: Vec3,
    /// From `a`'s centre to its surface point, world frame, metres.
    pub ra: Vec3,
    /// From `b`'s centre to its surface point, world frame, metres.
    pub rb: Vec3,
    /// The separation now, metres; negative overlapping.
    pub sep: f64,
    /// Effective mass along the normal (the inverse of the inverse effective mass), kg.
    pub n_mass: f64,
    /// The 2×2 inverse of the tangential inverse effective mass, kg.
    pub t_mass: [[f64; 2]; 2],
    /// The 2×2 tangential inverse effective mass (the inverse of `t_mass`), kg⁻¹.
    pub t_k: [[f64; 2]; 2],
    /// Accumulated normal impulse, N s, never negative.
    pub n_imp: f64,
    /// Accumulated tangential impulse along `t1`, `t2`, N s.
    pub t_imp: [f64; 2],
    /// The relative normal speed before the solve (negative approaching), m s⁻¹.
    pub vn_pre: f64,
    /// The largest accumulated normal impulse, N s.
    pub max_n_imp: f64,
    /// Coulomb friction coefficient of the pair.
    pub friction: f64,
    /// Restitution of the pair.
    pub restitution: f64,
    /// The feature id of the point.
    pub id: u32,
}

/// The two tangents of a unit `n`: deterministic, the first built from the world axis `n` is least
/// along.
#[must_use]
pub fn tangents(n: Vec3) -> (Vec3, Vec3) {
    let axis = if n.x.abs() <= n.y.abs() && n.x.abs() <= n.z.abs() {
        Vec3::X
    } else if n.y.abs() <= n.z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let t1 = n.cross(axis).normalised();
    (t1, n.cross(t1))
}

/// `m v` for a 3×3 matrix by rows.
#[must_use]
pub fn mat_vec(m: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

/// The soft constraint's three numbers for substep `h`: `(bias rate, mass scale, impulse scale)`
/// of a spring at `hertz` and damping ratio `zeta` (Box2D's `b2MakeSoft`).
#[must_use]
pub fn soft(hertz: f64, zeta: f64, h: f64) -> (f64, f64, f64) {
    if hertz == 0.0 {
        return (0.0, 1.0, 0.0);
    }
    let omega = std::f64::consts::TAU * hertz;
    let a1 = 2.0 * zeta + h * omega;
    let a2 = h * omega * a1;
    let a3 = 1.0 / (1.0 + a2);
    (omega / a1, a2 * a3, a3)
}

/// How a row's separation turns into a velocity bias.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PositionBias {
    /// The soft constraint with a relax sweep (the default).
    Soft,
    /// Baumgarte stabilisation: the penetration fed back as a velocity `β s / h`, with no relax. It
    /// is the **control** of the energy budget (Q1): it gains energy, which the soft step does not.
    #[doc(hidden)]
    Baumgarte(f64),
}

/// The constants a sweep needs.
#[derive(Clone, Copy, Debug)]
pub struct Sweep {
    /// The substep, seconds.
    pub h: f64,
    /// Soft constraint: bias rate, s⁻¹.
    pub bias_rate: f64,
    /// Soft constraint: mass scale.
    pub mass_scale: f64,
    /// Soft constraint: impulse scale.
    pub impulse_scale: f64,
    /// The fastest push-out the bias may ask, m s⁻¹.
    pub push_out: f64,
    /// The bias in use.
    pub bias: PositionBias,
}

/// Builds the rows of one manifold's points.
#[must_use]
pub fn make_rows(
    bodies: &[RigidBody],
    a: usize,
    b: usize,
    normal: Vec3,
    points: &[ContactPoint],
    friction: f64,
    restitution: f64,
) -> Vec<Row> {
    let (t1, t2) = tangents(normal);
    points
        .iter()
        .map(|p| {
            let (ba, bb) = (&bodies[a], &bodies[b]);
            Row {
                a,
                b,
                normal,
                t1,
                t2,
                la: ba.q.rotate_inverse(p.pa - ba.x),
                lb: bb.q.rotate_inverse(p.pb - bb.x),
                // Both arms reach the one point, the midpoint of the surface points, so an impulse
                // `P` and `−P` there cancel in angular momentum about any origin (a separation is
                // not a lever).
                ra: (p.pa + p.pb) * 0.5 - ba.x,
                rb: (p.pa + p.pb) * 0.5 - bb.x,
                sep: p.sep,
                n_mass: 0.0,
                t_mass: [[0.0; 2]; 2],
                t_k: [[0.0; 2]; 2],
                n_imp: 0.0,
                t_imp: [0.0; 2],
                vn_pre: 0.0,
                max_n_imp: 0.0,
                friction,
                restitution,
                id: p.id,
            }
        })
        .collect()
}

/// The inverse effective masses of `row` for the bodies' present attitudes.
pub fn prepare(row: &mut Row, bodies: &[RigidBody], iinv: &[[[f64; 3]; 3]]) {
    let (ia, ib) = (bodies[row.a].inv_mass(), bodies[row.b].inv_mass());
    let (wa, wb) = (&iinv[row.a], &iinv[row.b]);
    // The rotational part of the inverse effective mass of the directions `u`, `w`.
    let k = |u: Vec3, w: Vec3| {
        (row.ra.cross(u)).dot(mat_vec(wa, row.ra.cross(w)))
            + (row.rb.cross(u)).dot(mat_vec(wb, row.rb.cross(w)))
    };
    let kn = (ia + ib) + k(row.normal, row.normal);
    row.n_mass = if kn > 0.0 { 1.0 / kn } else { 0.0 };
    let k11 = (ia + ib) + k(row.t1, row.t1);
    let k22 = (ia + ib) + k(row.t2, row.t2);
    let k12 = k(row.t1, row.t2);
    row.t_k = [[k11, k12], [k12, k22]];
    let det = k11 * k22 - k12 * k12;
    row.t_mass = if det > 0.0 {
        let inv = 1.0 / det;
        [[k22 * inv, -k12 * inv], [-k12 * inv, k11 * inv]]
    } else {
        [[0.0; 2]; 2]
    };
}

/// Moves a row's surface points with the bodies: its arms and its separation, normal frozen.
pub fn refresh(row: &mut Row, bodies: &[RigidBody]) {
    let (ba, bb) = (&bodies[row.a], &bodies[row.b]);
    let pa = ba.x + ba.q.rotate(row.la);
    let pb = bb.x + bb.q.rotate(row.lb);
    let mid = (pa + pb) * 0.5;
    row.ra = mid - ba.x;
    row.rb = mid - bb.x;
    row.sep = row.normal.dot(pb - pa);
}

/// The velocity of `b`'s surface point relative to `a`'s, m s⁻¹.
#[must_use]
pub fn relative_velocity(row: &Row, bodies: &[RigidBody]) -> Vec3 {
    let (ba, bb) = (&bodies[row.a], &bodies[row.b]);
    (bb.v + bb.w.cross(row.rb)) - (ba.v + ba.w.cross(row.ra))
}

/// Applies the impulse `p` (N s, world frame) at the row's point: `−p` on `a`, `+p` on `b`.
pub fn apply(row: &Row, bodies: &mut [RigidBody], iinv: &[[[f64; 3]; 3]], p: Vec3) {
    let (ia, ib) = (bodies[row.a].inv_mass(), bodies[row.b].inv_mass());
    {
        let ba = &mut bodies[row.a];
        ba.v = ba.v - p * ia;
        ba.w = ba.w - mat_vec(&iinv[row.a], row.ra.cross(p));
    }
    let bb = &mut bodies[row.b];
    bb.v = bb.v + p * ib;
    bb.w = bb.w + mat_vec(&iinv[row.b], row.rb.cross(p));
}

/// The impulse of the row's accumulated normal and tangential parts, N s.
#[must_use]
pub fn total_impulse(row: &Row) -> Vec3 {
    row.normal * row.n_imp + row.t1 * row.t_imp[0] + row.t2 * row.t_imp[1]
}

/// The closest point to `trial` on the disc `|λ| ≤ limit` in the norm of the contact's tangential
/// effective mass `k` (the one that leaves the least kinetic energy, Coulomb's maximum dissipation):
/// `λ = (K + ηI)⁻¹ K · trial` with `η ≥ 0` found by 64 halvings, so the direction follows the
/// sliding and not the contact's anisotropy (scaling `trial` instead cost a cube on a floor 6 % of
/// its friction), and a trial just outside the disc is moved just inside it.
fn project_to_cone(k: [[f64; 2]; 2], trial: [f64; 2], limit: f64) -> [f64; 2] {
    let at = |eta: f64| -> [f64; 2] {
        let (a, b, d) = (k[0][0] + eta, k[0][1], k[1][1] + eta);
        let det = a * d - b * b;
        let rhs = [k[0][0] * trial[0] + k[0][1] * trial[1], k[1][0] * trial[0] + k[1][1] * trial[1]];
        [(d * rhs[0] - b * rhs[1]) / det, (a * rhs[1] - b * rhs[0]) / det]
    };
    let norm = |v: [f64; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();
    let trial_len = norm(trial);
    let k_max = k[0][0].max(k[1][1]) + k[0][1].abs();
    if limit <= 0.0 {
        return [0.0, 0.0];
    }
    let (mut lo, mut hi) = (0.0_f64, k_max * trial_len / limit);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if norm(at(mid)) > limit {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let l = at(hi);
    let len = norm(l);
    // Land exactly on the circle (the halving leaves a rounding's difference).
    if len > 0.0 { [l[0] * (limit / len), l[1] * (limit / len)] } else { [0.0, 0.0] }
}

/// Friction: drives the tangential relative velocity to zero, the accumulated impulse held inside
/// the circle `|λₜ| ≤ μ λₙ`. Returns the largest change of an impulse component.
pub fn solve_friction(row: &mut Row, bodies: &mut [RigidBody], iinv: &[[[f64; 3]; 3]]) -> f64 {
    let dv = relative_velocity(row, bodies);
    let vt = [dv.dot(row.t1), dv.dot(row.t2)];
    let m = row.t_mass;
    let d = [-(m[0][0] * vt[0] + m[0][1] * vt[1]), -(m[1][0] * vt[0] + m[1][1] * vt[1])];
    let mut new = [row.t_imp[0] + d[0], row.t_imp[1] + d[1]];
    let limit = row.friction * row.n_imp;
    let len = (new[0] * new[0] + new[1] * new[1]).sqrt();
    if len > limit {
        new = project_to_cone(row.t_k, new, limit);
    }
    let change = [new[0] - row.t_imp[0], new[1] - row.t_imp[1]];
    row.t_imp = new;
    apply(row, bodies, iinv, row.t1 * change[0] + row.t2 * change[1]);
    change[0].abs().max(change[1].abs())
}

/// The normal row. `use_bias` is the solve sweep (soft or Baumgarte) and not the relax sweep;
/// `target` is the least normal speed to reach, m s⁻¹ (restitution's, else zero, with the
/// speculative allowance for a gap). Returns the change of the impulse.
pub fn solve_normal(
    row: &mut Row,
    bodies: &mut [RigidBody],
    iinv: &[[[f64; 3]; 3]],
    sweep: &Sweep,
    use_bias: bool,
) -> f64 {
    let dv = relative_velocity(row, bodies);
    let vn = dv.dot(row.normal);
    let s = row.sep;
    let (mut bias, mut mass_scale, mut impulse_scale) = (0.0, 1.0, 0.0);
    if s > 0.0 {
        // Speculative: it may close the gap but not more in this substep.
        bias = s / sweep.h;
    } else if use_bias {
        match sweep.bias {
            PositionBias::Soft => {
                bias = (sweep.bias_rate * s).max(-sweep.push_out);
                mass_scale = sweep.mass_scale;
                impulse_scale = sweep.impulse_scale;
            }
            PositionBias::Baumgarte(beta) => bias = (beta * s / sweep.h).max(-sweep.push_out),
        }
    }
    let impulse = -row.n_mass * mass_scale * (vn + bias) - impulse_scale * row.n_imp;
    let new = (row.n_imp + impulse).max(0.0);
    let change = new - row.n_imp;
    row.n_imp = new;
    row.max_n_imp = row.max_n_imp.max(new);
    apply(row, bodies, iinv, row.normal * change);
    change.abs()
}

/// Restitution after the relax sweep: lifts the normal speed to `−e · vn_pre` for a row that
/// carried an impulse and was approaching faster than `threshold`.
pub fn solve_restitution(row: &mut Row, bodies: &mut [RigidBody], iinv: &[[[f64; 3]; 3]], threshold: f64) {
    if row.restitution == 0.0 || row.vn_pre > -threshold || row.max_n_imp == 0.0 {
        return;
    }
    let vn = relative_velocity(row, bodies).dot(row.normal);
    let impulse = -row.n_mass * (vn + row.restitution * row.vn_pre);
    let new = (row.n_imp + impulse).max(0.0);
    let change = new - row.n_imp;
    row.n_imp = new;
    apply(row, bodies, iinv, row.normal * change);
}
