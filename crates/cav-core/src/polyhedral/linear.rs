//! The gravity of a polyhedron whose density varies linearly in space, `ρ(x) = ρ₀ + g·x`, in
//! closed form: potential, attraction and gradient tensor, after Holstein 2003 (*Geophysics*
//! 68(1), 157–167), built on the uniform kernel's own edge and face terms ([`super`]).
//!
//! **Formulation** (`docs/research/s6-density-and-skinning.md` §1.2, Decision). Write the density
//! about the observation point `p`: `ρ(x) = ρ(p) + g·(x − p)`. With `r⃗ = x − p`, `r = |r⃗|`,
//!
//! ```text
//! U/G = ∫ρ/r dV = ρ(p) I + g·W,       I = ∫1/r dV,   W = ∫r⃗/r dV = Σ_f n_f ∫_f r dS
//! ```
//!
//! (Holstein's `V = V₁ + V₂`, eq. 3–4). `I`, its gradient `A₀ = ∇I = −Σ_f n_f F_f` and its
//! Hessian `T₀ = Σ_f m_f ⊗ n_f` are the uniform kernel's, with per face `F_f = ∫_f 1/r dS =
//! S_f − h_f ω_f` and `m_f = Σ_e n_e L_e − n_f ω_f = −∇F_f` (Werner & Scheeres' tensor, face
//! by face). The rest is the plane divergence theorem on the same edges:
//!
//! ```text
//! ∫_f r dS      = ⅓ [Σ_e (n_e·r_e) J_e + h_f² F_f]          J_e = ∫_e r dl
//! ∫_f r⃗/r dS   = h_f F_f n_f + Σ_e n_e J_e =: P_f
//! ∫_e r⃗/r dl   = r⃗_⊥ L_e + ê (b − a) =: c_e                 (r⃗_⊥ from p to the edge's line)
//! J_e           = ½ [ (ℓ/2)((a + b) + (l₁ + l₂)²/(a + b)) + r₀² L_e ]
//! b − a         = ℓ (l₁ + l₂)/(a + b)                        (Pohánka's edge-length form)
//! ```
//!
//! with `a`, `b` the distances to the edge's ends, `l₁`, `l₂` their offsets along `ê`, `ℓ` its
//! length and `r₀` the distance to its line. `J_e`'s first term is `l₂b − l₁a` written as a sum of
//! positive parts (no cancellation), and `b − a` by `b² − a² = ℓ(l₁ + l₂)`. Then
//!
//! ```text
//! a/G = ∇(U/G) = ρ(p) A₀ + g I − Σ_f (g·n_f) P_f
//! T/G = ∇∇(U/G) = ρ(p) T₀ + A₀⊗g + g⊗A₀ + Σ_f (g·n_f)[(F_f n_f + h_f m_f)⊗n_f + Σ_e c_e⊗n_e]
//! ```
//!
//! The trace is `ρ(p) tr T₀ = −ρ(p) Σ_f ω_f` identically: 0 outside, `−4πρ(p)` inside (Poisson).
//!
//! **Signs and frames.** As the uniform kernel: `V/G = −∫ρ/r` (kg/m, negative for positive
//! density), the attraction `g/G = −∇V/G` (kg/m², pointing at the mass), and the tensor
//! `T/G = −∇∇V/G` (kg/m³; `T[i][k] = ∂a_k/∂p_i`, symmetric, trace `−4πρ(p)` inside). Everything
//! is in the solid's own frame, metres, and the density's origin is that frame's origin.
//!
//! **Where it holds.** Near the body only. Holstein 2003 (eq. 26–28, Fig. 2) shows that the split
//! about `p` multiplies the uniform pieces' rounding by `R/s`: the relative error grows about one
//! order faster than the uniform kernel's `ε(R/s)²` ([`super::EXACT_WITHIN`] does not apply).
//! Measured on Holstein's target against volume quadrature (`docs/slices/S6/TASK-S6-16.md`
//! §4): on Holstein's horizontal diagonal, slopes 2.7–3.1 for `V`, `g_x`, `g_y` and the tensor's
//! horizontal and `zz` components, and 3.8–4.1 for the foreshortened `g_z`, `T_xz`, `T_yz` (each
//! ±0.1–0.2 over 24 distances): his line class (eq. 28, Table 1). 1e-9 holds to
//! [`LINEAR_EXACT_WITHIN`] sizes. Beyond it a graded body is read through its moments.
//!
//! **Not for:** a point on an edge or a vertex, where the tensor is infinite (as the uniform
//! tensor is: `L_e` has no vanishing factor there); the potential and attraction stay finite.
//! On a face's plane `ω_f = 0` (the uniform kernel's rule), so the tensor there is the mean of
//! its two one-sided limits.

use super::Faceted;
use crate::Vec3;

/// A gradient tensor, kg/m³ when divided by `G`: `t[i][k] = ∂a_k/∂p_i`, the solid's frame.
pub type Tensor = [[f64; 3]; 3];

/// Within this many sizes ([`Faceted::size`]) of a solid the linear-density closed form keeps
/// a relative error of 1e-9 in `V`, `g` and `T` (vector and Frobenius norms). Measured on
/// Holstein's target over 16 directions against volume quadrature (the case
/// `polyhedral.linear_near_field`): worst 4.8e-10 within 20 sizes, 1.3e-9 within 30. The error
/// grows as about `ε(R/s)³`, so this is 50 times nearer than the uniform kernel's
/// [`super::EXACT_WITHIN`]. Beyond it read the body through its moments.
pub const LINEAR_EXACT_WITHIN: f64 = 20.0;

/// A density that varies linearly in space: `ρ(x) = at_origin + gradient·x`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearDensity {
    /// `ρ` at the solid's origin, kg/m³.
    pub at_origin: f64,
    /// `∇ρ`, kg/m⁴, the solid's frame.
    pub gradient: Vec3,
}

impl LinearDensity {
    /// A uniform density of `density` kg/m³ (no gradient).
    #[must_use]
    pub const fn uniform(density: f64) -> Self {
        Self { at_origin: density, gradient: Vec3::ZERO }
    }

    /// `ρ` at `point` (metres, the solid's frame), kg/m³.
    #[must_use]
    pub fn at(&self, point: Vec3) -> f64 {
        self.at_origin + self.gradient.dot(point)
    }
}

/// The potential, attraction, gradient tensor and solid-angle sum of a linearly graded solid at
/// one point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearField {
    /// `V/G`, kg/m (the repository's convention `V = −G∫ρ/r`).
    pub potential: f64,
    /// `g/G = −∇V/G`, kg/m², the solid's frame.
    pub attraction: Vec3,
    /// `T/G = −∇∇V/G`, kg/m³ ([`Tensor`]): symmetric; trace 0 outside, `−4πρ(p)` inside.
    /// Not finite on an edge or at a vertex.
    pub tensor: Tensor,
    /// `Σ_f ω_f`, steradians: 0 outside, 4π inside, 2π on a face.
    pub solid_angle: f64,
}

/// The pieces of the linear form at one point, before they are combined: the uniform kernel's
/// `I`, `A₀`, `T₀` and `Σω` (unit density) and the gradient's `W`, `∇(g·W)` and `∇∇(g·W)`.
#[derive(Clone, Copy, Debug)]
struct Parts {
    /// `I = ∫1/r dV`, m².
    i: f64,
    /// `A₀ = ∇I`, m.
    a0: Vec3,
    /// `T₀ = ∇∇I`, dimensionless.
    t0: Tensor,
    /// `W = ∫(x − p)/r dV`, m³.
    w: Vec3,
    /// `∇(g·W)`, kg/m² for `g` in kg/m⁴.
    gw: Vec3,
    /// `∇∇(g·W)`, kg/m³.
    hw: Tensor,
    /// `Σ_f ω_f`, steradians.
    omega: f64,
}

/// `t += u ⊗ v · scale` (`t[i][k] += u_i v_k scale`).
fn add_outer(t: &mut Tensor, u: Vec3, v: Vec3, scale: f64) {
    let (u, v) = (u.to_array(), v.to_array());
    for i in 0..3 {
        for k in 0..3 {
            t[i][k] += u[i] * v[k] * scale;
        }
    }
}

/// An edge's `J_e = ∫_e r dl` (m²) and `c_e = ∫_e r⃗/r dl` (m²) from its ends' offsets `ra`, `rb`
/// (metres, from the point), their lengths `a`, `b`, its unit `direction` from the first end to
/// the second, its `length` and its `log` `L_e` (infinite on the edge, where its factors `r₀²`
/// and `r⃗_⊥` vanish and their terms are dropped).
fn edge_line(ra: Vec3, rb: Vec3, a: f64, b: f64, direction: Vec3, length: f64, log: f64) -> (f64, Vec3) {
    let (l1, l2) = (ra.dot(direction), rb.dot(direction));
    let (sum, along) = (a + b, l1 + l2);
    let difference = length * along / sum;
    let (r0sq_log, perp_log) = if log.is_finite() {
        let c = ra.cross(direction);
        (c.dot(c) * log, (ra - direction * l1) * log)
    } else {
        (0.0, Vec3::ZERO)
    };
    let j = 0.5 * (0.5 * length * (sum + along * along / sum) + r0sq_log);
    (j, perp_log + direction * difference)
}

impl Faceted {
    /// The pieces of the linear form at `point` for a density gradient `gradient` kg/m⁴.
    fn linear_parts(&self, gradient: Vec3, point: Vec3) -> Parts {
        self.linear_parts_by(gradient, point, super::edge_log)
    }

    /// [`Self::linear_parts`] with each edge's `L_e` by `log` (a test's control: the vertex form).
    fn linear_parts_by(&self, gradient: Vec3, point: Vec3, log: super::EdgeLog) -> Parts {
        self.with_point_terms_by(point, log, |terms, lines| {
            lines.clear();
            lines.extend(self.edges.iter().zip(terms.logs).map(|(e, &log)| {
                let (ra, a) = terms.r[e.ends[0] as usize];
                let (rb, b) = terms.r[e.ends[1] as usize];
                edge_line(ra, rb, a, b, e.direction, e.length, log)
            }));
            let mut p = Parts {
                i: 0.0,
                a0: Vec3::ZERO,
                t0: [[0.0; 3]; 3],
                w: Vec3::ZERO,
                gw: Vec3::ZERO,
                hw: [[0.0; 3]; 3],
                omega: 0.0,
            };
            for f in &self.faces {
                let (h, w, s) = self.face_terms(f, terms);
                let big_f = s - h * w;
                p.i += 0.5 * h * big_f;
                p.a0 = p.a0 - f.normal * big_f;
                p.omega += w;
                let (mut m, mut s_j, mut n_j) = (f.normal * -w, 0.0, Vec3::ZERO);
                for k in 0..3 {
                    let e = f.edges[k] as usize;
                    let ne = f.edge_normals[k];
                    m = m + ne * terms.logs[e];
                    s_j += ne.dot(terms.r[f.corners[k] as usize].0) * lines[e].0;
                    n_j = n_j + ne * lines[e].0;
                }
                add_outer(&mut p.t0, m, f.normal, 1.0);
                p.w = p.w + f.normal * ((s_j + h * h * big_f) / 3.0);
                let gn = gradient.dot(f.normal);
                p.gw = p.gw - (f.normal * (h * big_f) + n_j) * gn;
                add_outer(&mut p.hw, f.normal * big_f + m * h, f.normal, gn);
                for k in 0..3 {
                    add_outer(&mut p.hw, lines[f.edges[k] as usize].1, f.edge_normals[k], gn);
                }
            }
            p
        })
    }

    /// The potential, attraction, gradient tensor and solid-angle sum at `point` (metres, the
    /// solid's frame) of the solid of density `ρ(x) = a + b·x` (`a` kg/m³ at the solid's
    /// origin, `b` kg/m⁴, the solid's frame), by Holstein 2003's closed form. Accurate within
    /// [`LINEAR_EXACT_WITHIN`] sizes; the tensor is not finite on an edge.
    ///
    /// With no gradient the potential and attraction equal [`Faceted::field`]'s (the same
    /// operations on the same terms, plus exact zeros).
    #[must_use]
    pub fn field_linear(&self, a: f64, b: Vec3, point: Vec3) -> LinearField {
        Self::combine(LinearDensity { at_origin: a, gradient: b }, point, &self.linear_parts(b, point))
    }

    /// The field from its pieces (Holstein's `V₁ + V₂` and their derivatives).
    fn combine(density: LinearDensity, point: Vec3, p: &Parts) -> LinearField {
        let g = density.gradient;
        let rho = density.at(point);
        let potential = -(rho * p.i + g.dot(p.w));
        let attraction = p.a0 * rho + g * p.i + p.gw;
        let (a0, ga) = (p.a0.to_array(), g.to_array());
        let mut tensor = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                tensor[i][k] = rho * p.t0[i][k] + (a0[i] * ga[k] + ga[i] * a0[k]) + p.hw[i][k];
            }
        }
        LinearField { potential, attraction, tensor, solid_angle: p.omega }
    }

    /// The mass (kg) and the centre of mass (metres, the solid's frame) of the solid with the
    /// linear `density`, from its exact volume moments: `M = V ρ(c)` and `c + J g / M`, with `c`
    /// the centroid and `J` the central second moments of the volume.
    #[must_use]
    pub fn linear_mass_and_centre(&self, density: LinearDensity) -> (f64, Vec3) {
        let m = self.moments(1.0);
        let mass = m.mass * density.at(m.centre);
        let [xx, yy, zz, xy, xz, yz] = m.second;
        let g = density.gradient;
        let jg = Vec3::new(
            xx * g.x + xy * g.y + xz * g.z,
            xy * g.x + yy * g.y + yz * g.z,
            xz * g.x + yz * g.y + zz * g.z,
        );
        (mass, m.centre + jg * (1.0 / mass))
    }
}

#[cfg(test)]
mod tests;
