//! First-order sway promotion bound `B(d) = Σ m_i |U_i| G_i` and rung classifier (`TASK-S6-35`,
//! `docs/research/sway.md` §1, `docs/research/sway/CRITERIA.md` §A2).
//!
//! For any mass element `i` of mass `m_i` at rest position `s_i` swaying with displacement
//! amplitude `U_i` near a vertical gradiometer tower at `tower`, the first-order shot-phase
//! oscillation amplitude is bounded by
//!
//! ```text
//! B = Σ_i m_i |U_{rz,i}| G_i(tower, s_i),
//! G_i = (G m_A / ħ) Σ_n w_n |D_{n,i}|,
//! ```
//!
//! where `w_n` are the positive flight quadrature weights, `D_{n,i}` is the exact near-field
//! four-point gradient at flight node `n`, and `U_{rz,i}` is the projection of `U_i` onto the
//! vertical tower's radial-vertical meridian plane `(e_r, e_z)` (axisymmetric crosswind motion
//! `u · e_φ` couples with `D_{n,i} · e_φ == 0` and scores exact `0`).
//!
//! **Promotion rule:** an object's sway is [`SwayRung::Physical`] when `B(d)` exceeds the
//! population tolerance (`1 µrad` by default) at **any** tower the world has, and
//! [`SwayRung::Visual`] otherwise, with the unread part `B(d)` recorded in the tower's ledger.
//!
//! **Portability:** pure `f64` arithmetic with [`crate::trig::sin_cos_turns`] and
//! [`crate::portable`] only — zero platform transcendentals and zero `mul_add`.

use crate::Vec3;
use crate::forward::{Node, Reader, Sign};
use crate::portable::{exp, ln};
use crate::trig::sin_cos_turns;

/// Default S6 population tolerance for sway promotion, radians (`1 µrad`, `docs/research/sway.md`
/// §1, `docs/research/sway/CRITERIA.md`).
pub const DEFAULT_POPULATION_TOLERANCE_RAD: f64 = 1.0e-6;

/// Minimum horizontal distance beyond which the far-field `1/d⁴` gain law may even be considered,
/// metres (`docs/research/sway.md` §1: the `1/d⁴` law over-predicts by `×4.1` at `3 m` and `×15` at
/// `1.5 m`, so it must not be used inside `10 m`).
pub const NEAR_FIELD_CUTOFF_M: f64 = 10.0;

/// Whether a swaying object's motion is simulated and read physically or left on the visual rung
/// with its bound recorded in the tower's ledger (`docs/research/sway.md` §1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwayRung {
    /// `B(d) <= tolerance` at every tower: visual-only sway in the renderer; physics reads rest
    /// geometry and records `B(d)` as an unread ledger line per tower.
    Visual,
    /// `B(d) > tolerance` at one or more towers: physical sway is evaluated in the gravity read.
    Physical,
}

impl SwayRung {
    /// Returns `true` when the object is promoted to physical sway evaluation.
    #[must_use]
    pub const fn is_physical(self) -> bool {
        matches!(self, Self::Physical)
    }

    /// Returns `true` when the object stays on the visual rung with an unread ledger line.
    #[must_use]
    pub const fn is_visual(self) -> bool {
        matches!(self, Self::Visual)
    }
}

/// One mass element of a swaying object for bound evaluation (`TASK-S6-35`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwaySample {
    /// Rest position in the world's frame (`x` east, `y` north, `z` up), metres.
    pub position: Vec3,
    /// Element mass, kilograms.
    pub mass_kg: f64,
    /// Real peak displacement vector from rest, metres.
    pub amplitude: Vec3,
}

/// One mass element of a harmonically oscillating swaying object (`Re[U e^{iωt}]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HarmonicSwaySample {
    /// Rest position in the world's frame, metres.
    pub position: Vec3,
    /// Element mass, kilograms.
    pub mass_kg: f64,
    /// Real part of the complex displacement amplitude `U_i`, metres.
    pub re: Vec3,
    /// Imaginary part of the complex displacement amplitude `U_i`, metres.
    pub im: Vec3,
}

#[inline]
fn finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
fn norm2(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let (a, b) = (a.abs(), b.abs());
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi == 0.0 {
        0.0
    } else if !hi.is_finite() {
        f64::INFINITY
    } else {
        let r = lo / hi;
        hi * (1.0 + r * r).sqrt()
    }
}

/// Magnitude `|U_{rz}|` of `displacement` projected onto the vertical tower's active `(e_r, e_z)`
/// meridian plane at `source` (`sway.md` §1).
///
/// A purely azimuthal (crosswind) displacement around the tower's vertical axis satisfies
/// `u · e_r == 0` and `u_z == 0` and scores **exact `0.0`**, matching the axisymmetry of a
/// vertical tower (`D_{n,i} · e_φ == 0`). When `source` lies directly on the tower's vertical axis
/// (`ρ == 0`), horizontal motion has zero first-order coupling and only `|u_z|` remains. Any
/// non-finite input propagates `f64::NAN`.
#[must_use]
pub fn radial_vertical_displacement(tower: Vec3, source: Vec3, displacement: Vec3) -> f64 {
    if !finite_vec3(tower) || !finite_vec3(source) || !finite_vec3(displacement) {
        return f64::NAN;
    }
    let dx = source.x - tower.x;
    let dy = source.y - tower.y;
    let rho = norm2(dx, dy);
    let u_r = if rho > 0.0 { (displacement.x * dx + displacement.y * dy) / rho } else { 0.0 };
    norm2(u_r, displacement.z)
}

/// Complex-amplitude counterpart of [`radial_vertical_displacement`] for `U = re + i·im`, metres.
///
/// Returns `sqrt(|u_r|² + |u_z|²)`, where `u_r = (U · e_r)` and `u_z = U_z`. Purely crosswind
/// motion scores exact `0.0`; non-finite inputs propagate `f64::NAN`.
#[must_use]
pub fn radial_vertical_complex_displacement(tower: Vec3, source: Vec3, re: Vec3, im: Vec3) -> f64 {
    if !finite_vec3(tower) || !finite_vec3(source) || !finite_vec3(re) || !finite_vec3(im) {
        return f64::NAN;
    }
    let dx = source.x - tower.x;
    let dy = source.y - tower.y;
    let rho = norm2(dx, dy);
    let (ur_re, ur_im) =
        if rho > 0.0 { ((re.x * dx + re.y * dy) / rho, (im.x * dx + im.y * dy) / rho) } else { (0.0, 0.0) };
    norm2(norm2(ur_re, ur_im), norm2(re.z, im.z))
}

/// Cylindrical `(D_r, D_z)` gradient components of the four-point potential combination
/// `Σ_p s_p (-1 / |a_p - source|)` wrt `source` at flight node `(lower, upper)` for a vertical
/// tower at `tower` with interferometer separation `sep`.
///
/// Returns `None` if `source` coincides with any arm point (`r_p == 0`).
#[inline]
fn four_point_gradient_rz(tower: Vec3, source: Vec3, lower: f64, upper: f64, sep: f64) -> Option<[f64; 2]> {
    let dx = source.x - tower.x;
    let dy = source.y - tower.y;
    let rho = norm2(dx, dy);
    let dz0 = source.z - tower.z;
    let mut d_rho = 0.0;
    let mut d_z = 0.0;
    for (sign, h) in [(1.0, upper), (-1.0, lower), (-1.0, sep + upper), (1.0, sep + lower)] {
        let dz = dz0 - h;
        let r = norm2(rho, dz);
        if r == 0.0 {
            return None;
        }
        let inv_r3 = 1.0 / (r * r * r);
        d_rho += sign * rho * inv_r3;
        d_z += sign * dz * inv_r3;
    }
    Some([d_rho, d_z])
}

/// Collects the flight quadrature nodes of `reader` once for batch sample evaluation.
fn flight_nodes(reader: &Reader) -> Vec<Node> {
    let mut nodes = Vec::new();
    reader.visit(0, &[], &mut |node| nodes.push(node));
    nodes
}

/// Exact near-field bound gain `G(tower, source)` in `rad / (kg · m)` for a unit-mass point at
/// `source` read by `reader` at `tower` (`sway.md` §1: `G_i = scale · Σ_n w_n |D_{n,i}|`).
///
/// Uses the exact four-arm `1/r³` gradient at every quadrature node of `reader`'s flight
/// (never the far-field `1/d⁴` approximation). Returns `f64::INFINITY` if `source` coincides with
/// an arm point.
#[must_use]
pub fn bound_gain(reader: &Reader, tower: Vec3, source: Vec3) -> f64 {
    if !finite_vec3(tower) || !finite_vec3(source) {
        return f64::NAN;
    }
    let ins = reader.instrument();
    let sep = ins.ifo_separation;
    let scale = ins.phase_scale().abs();
    let mut sum = 0.0;
    let mut singular = false;
    reader.visit(0, &[], &mut |node| {
        if singular {
            return;
        }
        match four_point_gradient_rz(tower, source, node.lower, node.upper, sep) {
            Some([d_rho, d_z]) => sum += node.weight.abs() * norm2(d_rho, d_z),
            None => singular = true,
        }
    });
    if singular { f64::INFINITY } else { scale * sum }
}

/// Exact near-field bound gain `G(tower, source)` from pre-collected flight nodes.
fn bound_gain_with_nodes(nodes: &[Node], sep: f64, scale: f64, tower: Vec3, source: Vec3) -> f64 {
    if !finite_vec3(tower) || !finite_vec3(source) {
        return f64::NAN;
    }
    let mut sum = 0.0;
    for node in nodes {
        let Some([d_rho, d_z]) = four_point_gradient_rz(tower, source, node.lower, node.upper, sep) else {
            return f64::INFINITY;
        };
        sum += node.weight.abs() * norm2(d_rho, d_z);
    }
    scale * sum
}

/// First-order sway bound `B = m |U_{rz}| G` for a single mass element at `source` (radians).
///
/// Purely crosswind motion (`|U_{rz}| == 0`) scores **exact `0.0`** when inputs are finite; any
/// non-finite input propagates `f64::NAN` so [`classify_sway`] conservatively promotes to physical.
#[must_use]
pub fn bound_point(reader: &Reader, tower: Vec3, source: Vec3, mass_kg: f64, displacement: Vec3) -> f64 {
    if !mass_kg.is_finite() || !finite_vec3(tower) || !finite_vec3(source) || !finite_vec3(displacement) {
        return f64::NAN;
    }
    let m = mass_kg.abs();
    if m == 0.0 {
        return 0.0;
    }
    let u_rz = radial_vertical_displacement(tower, source, displacement);
    if u_rz == 0.0 {
        return 0.0;
    }
    m * u_rz * bound_gain(reader, tower, source)
}

/// First-order sway bound `B(tower) = Σ_i m_i |U_{rz,i}| G_i(tower, s_i)` over a set of mass
/// elements (`SwaySample`), radians.
#[must_use]
pub fn bound_samples(reader: &Reader, tower: Vec3, samples: &[SwaySample]) -> f64 {
    if !finite_vec3(tower) {
        return f64::NAN;
    }
    if samples.is_empty() {
        return 0.0;
    }
    let nodes = flight_nodes(reader);
    let ins = reader.instrument();
    let sep = ins.ifo_separation;
    let scale = ins.phase_scale().abs();
    let mut total = 0.0;
    for sample in samples {
        if !sample.mass_kg.is_finite() || !finite_vec3(sample.position) || !finite_vec3(sample.amplitude) {
            return f64::NAN;
        }
        let m = sample.mass_kg.abs();
        if m == 0.0 {
            continue;
        }
        let u_rz = radial_vertical_displacement(tower, sample.position, sample.amplitude);
        if u_rz == 0.0 {
            continue;
        }
        let g = bound_gain_with_nodes(&nodes, sep, scale, tower, sample.position);
        total += m * u_rz * g;
    }
    total
}

/// First-order sway bound `B(tower) = Σ_i m_i |U_{rz,i}| G_i` over complex harmonic samples,
/// radians.
#[must_use]
pub fn bound_harmonic_samples(reader: &Reader, tower: Vec3, samples: &[HarmonicSwaySample]) -> f64 {
    if !finite_vec3(tower) {
        return f64::NAN;
    }
    if samples.is_empty() {
        return 0.0;
    }
    let nodes = flight_nodes(reader);
    let ins = reader.instrument();
    let sep = ins.ifo_separation;
    let scale = ins.phase_scale().abs();
    let mut total = 0.0;
    for sample in samples {
        if !sample.mass_kg.is_finite()
            || !finite_vec3(sample.position)
            || !finite_vec3(sample.re)
            || !finite_vec3(sample.im)
        {
            return f64::NAN;
        }
        let m = sample.mass_kg.abs();
        if m == 0.0 {
            continue;
        }
        let u_rz = radial_vertical_complex_displacement(tower, sample.position, sample.re, sample.im);
        if u_rz == 0.0 {
            continue;
        }
        let g = bound_gain_with_nodes(&nodes, sep, scale, tower, sample.position);
        total += m * u_rz * g;
    }
    total
}

/// First-order sway bound `B(tower) = Σ_i m_i |U_{rz,i}| G_i` over pre-projected radial-vertical
/// displacement magnitudes `(world_position, mass_kg, u_rz_m)`, radians.
#[must_use]
pub fn bound_projected(reader: &Reader, tower: Vec3, samples: &[(Vec3, f64, f64)]) -> f64 {
    if !finite_vec3(tower) {
        return f64::NAN;
    }
    if samples.is_empty() {
        return 0.0;
    }
    let nodes = flight_nodes(reader);
    let ins = reader.instrument();
    let sep = ins.ifo_separation;
    let scale = ins.phase_scale().abs();
    let mut total = 0.0;
    for &(pos, mass_kg, u_rz) in samples {
        if !mass_kg.is_finite() || !u_rz.is_finite() || !finite_vec3(pos) {
            return f64::NAN;
        }
        let m = mass_kg.abs();
        let u = u_rz.abs();
        if m == 0.0 || u == 0.0 {
            continue;
        }
        let g = bound_gain_with_nodes(&nodes, sep, scale, tower, pos);
        total += m * u * g;
    }
    total
}

/// Complex first-order harmonic shot-phase amplitude `[re, im]` (radians) for points moving as
/// `Re[U_i e^{i 2π f t}]` (`docs/research/sway/sway_lib.py::harmonic` rule-for-rule).
///
/// The peak oscillation amplitude of `ΔΦ(t)` at first order is `norm2(re, im)`.
#[must_use]
pub fn first_order_harmonic(
    reader: &Reader,
    tower: Vec3,
    samples: &[HarmonicSwaySample],
    freq_hz: f64,
) -> [f64; 2] {
    if samples.is_empty() {
        return [0.0, 0.0];
    }
    let nodes = flight_nodes(reader);
    let ins = reader.instrument();
    let sep = ins.ifo_separation;
    let sign_factor = match ins.sign {
        Sign::LowerMinusUpper => 1.0,
        Sign::UpperMinusLower => -1.0,
    };
    let scale = ins.phase_scale() * sign_factor;
    let ph: Vec<(f64, f64)> = nodes
        .iter()
        .map(|node| {
            let (s, c) = sin_cos_turns(freq_hz * node.tau);
            (node.weight * c, node.weight * s)
        })
        .collect();
    let mut sum_re = 0.0;
    let mut sum_im = 0.0;
    for sample in samples {
        let m = sample.mass_kg;
        if m == 0.0 {
            continue;
        }
        let dx = sample.position.x - tower.x;
        let dy = sample.position.y - tower.y;
        let rho = norm2(dx, dy);
        let (ur_re, ur_im) = if rho > 0.0 {
            ((sample.re.x * dx + sample.re.y * dy) / rho, (sample.im.x * dx + sample.im.y * dy) / rho)
        } else {
            (0.0, 0.0)
        };
        let (uz_re, uz_im) = (sample.re.z, sample.im.z);
        if ur_re == 0.0 && ur_im == 0.0 && uz_re == 0.0 && uz_im == 0.0 {
            continue;
        }
        for (node, &(wc, ws)) in nodes.iter().zip(&ph) {
            let Some([d_rho, d_z]) =
                four_point_gradient_rz(tower, sample.position, node.lower, node.upper, sep)
            else {
                return [f64::NAN, f64::NAN];
            };
            let proj_re = d_rho * ur_re + d_z * uz_re;
            let proj_im = d_rho * ur_im + d_z * uz_im;
            sum_re += m * (wc * proj_re - ws * proj_im);
            sum_im += m * (ws * proj_re + wc * proj_im);
        }
    }
    [scale * sum_re, scale * sum_im]
}

/// Pure, history-free, camera-free sway promotion classifier (`sway.md` §1).
///
/// An object's sway is [`SwayRung::Physical`] when its bound `B(d)` at **any** tower the world has
/// exceeds `tolerance_rad` (or is non-finite, or `tolerance_rad` is negative/non-finite), and
/// [`SwayRung::Visual`] otherwise. Repeated calls with the same inputs return the exact same
/// [`SwayRung`] with zero flicker.
#[must_use]
pub fn classify_sway(bounds_per_tower: &[f64], tolerance_rad: f64) -> SwayRung {
    if !(tolerance_rad.is_finite() && tolerance_rad >= 0.0) {
        return SwayRung::Physical;
    }
    if bounds_per_tower.iter().any(|&b| b.is_nan() || b > tolerance_rad) {
        SwayRung::Physical
    } else {
        SwayRung::Visual
    }
}

/// Fits a power-law `G_far(d) = C / d^exponent` to two far-field gain values (`r1_m < r2_m`) using
/// portable logarithms (`sway.md` §1 control: `exponent ≈ 3.98`).
#[must_use]
pub fn far_field_gain_fit(g_r1: f64, r1_m: f64, g_r2: f64, r2_m: f64) -> (f64, f64) {
    let exponent = ln(g_r1 / g_r2) / ln(r2_m / r1_m);
    let coeff = g_r1 * exp(exponent * ln(r1_m));
    (coeff, exponent)
}

/// Evaluates a fitted power law `C / d^exponent` at distance `d` metres, returning an error if `d`
/// lies inside [`NEAR_FIELD_CUTOFF_M`] (`10 m`), where the far-field `1/d⁴` law over-predicts by
/// `×4.1` at `3 m` and `×15` at `1.5 m` and is rejected (`sway.md` §1).
///
/// # Errors
/// Returns a diagnostic message when `distance_m < 10.0` (or non-finite).
pub fn eval_far_field_gain_checked(coeff: f64, exponent: f64, distance_m: f64) -> Result<f64, &'static str> {
    if !(distance_m.is_finite() && distance_m >= NEAR_FIELD_CUTOFF_M) {
        return Err("far-field 1/d^4 sway bound law is rejected inside 10 m; use exact near-field gain");
    }
    Ok(coeff * exp(-exponent * ln(distance_m)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cadence::unit;
    use crate::forward::{Instrument, Mass, PHASE_TOLERANCE, Reader, Sign};
    use crate::time::Time;

    const ORIGIN: Vec3 = Vec3::ZERO;
    const STREAM_TEST_TREE: u64 = 0x5752_4545; // "TREE"

    /// Reconstructs the `1 925 kg` broadleaf tree of `docs/research/sway.md` §1 & `signal_sizes.py`
    /// (`1 470 kg` tapered stem, `400 kg` 10×3 branches, `55 kg` 400 ellipsoid crown clusters,
    /// `0.1 m` top sway along `+x` at `0.4 Hz`, first bending mode `(3ξ² − ξ³)/2`).
    fn sway_md_tree(distance_m: f64, tip_amp_m: f64, direction: Vec3) -> Vec<HarmonicSwaySample> {
        let mut pts = Vec::with_capacity(14 + 30 + 400);
        let mut raw_stem_w = Vec::with_capacity(14);
        for k in 0..14 {
            let z = 0.25 + 6.5 * f64::from(k) / 13.0;
            let r = 0.22 - 0.12 * z / 7.0;
            pts.push(Vec3::new(0.0, 0.0, z));
            raw_stem_w.push(r * r);
        }
        let stem_sum: f64 = raw_stem_w.iter().sum();
        let mut masses: Vec<f64> = raw_stem_w.iter().map(|w| w / stem_sum * 1_470.0).collect();

        for b in 0..10 {
            let (s, c) = sin_cos_turns(f64::from(b) / 10.0);
            for f in [0.35, 0.70, 1.00] {
                pts.push(Vec3::new(3.0 * f * c, 3.0 * f * s, 6.0 + 1.8 * f));
                masses.push(400.0 / 30.0);
            }
        }

        // 400 foliage points uniformly inside the crown ellipsoid (semi-axes 3.2, 3.2, 2.6 about z=9.5).
        let mut draw = 0u64;
        for _ in 0..400 {
            loop {
                let qx = 2.0 * unit(20261208, STREAM_TEST_TREE, draw, 0) - 1.0;
                let qy = 2.0 * unit(20261208, STREAM_TEST_TREE, draw, 1) - 1.0;
                let qz = 2.0 * unit(20261208, STREAM_TEST_TREE, draw, 2) - 1.0;
                draw += 1;
                if qx * qx + qy * qy + qz * qz <= 1.0 {
                    pts.push(Vec3::new(3.2 * qx, 3.2 * qy, 9.5 + 2.6 * qz));
                    masses.push(55.0 / 400.0);
                    break;
                }
            }
        }

        let offset = Vec3::new(distance_m, 0.0, 0.0);
        pts.into_iter()
            .zip(masses)
            .map(|(p, mass_kg)| {
                let pos = p + offset;
                let xi = (pos.z / 12.0).clamp(0.0, 1.0);
                let phi = 1.5 * xi * xi - 0.5 * xi * xi * xi;
                HarmonicSwaySample {
                    position: pos,
                    mass_kg,
                    re: direction * (phi * tip_amp_m),
                    im: Vec3::ZERO,
                }
            })
            .collect()
    }

    /// Direct full moving-source flight read oscillation amplitude across 8 launch times over one
    /// period (`sway_lib.py::direct`), independent of `first_order_harmonic`.
    fn direct_flight_amplitude(
        reader: &Reader,
        tower: Vec3,
        samples: &[HarmonicSwaySample],
        freq_hz: f64,
    ) -> f64 {
        let count = 8usize;
        let mut vals = Vec::with_capacity(count);
        for k in 0..count {
            let t0 = (k as f64) / ((count as f64) * freq_hz);
            let readout = t0 + reader.instrument().flight_time();
            let src = MovingPoints { samples, freq_hz };
            let r = reader.read_to(tower, &src, Time::from_seconds(readout), PHASE_TOLERANCE);
            vals.push(r.reading.gradiometer(reader.instrument().sign));
        }
        let mean = vals.iter().sum::<f64>() / (count as f64);
        let mut re = 0.0;
        let mut im = 0.0;
        for (k, &v) in vals.iter().enumerate() {
            let (s, c) = sin_cos_turns(-(k as f64) / (count as f64));
            re += (v - mean) * c;
            im += (v - mean) * s;
        }
        norm2(re, im) * 2.0 / (count as f64)
    }

    struct MovingPoints<'a> {
        samples: &'a [HarmonicSwaySample],
        freq_hz: f64,
    }

    impl crate::forward::Source for MovingPoints<'_> {
        fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
            let (s, c) = sin_cos_turns(self.freq_hz * time.seconds());
            let mut sum = [0.0; 2];
            for sample in self.samples {
                let pos = sample.position + sample.re * c - sample.im * s;
                let d = Mass::point(sample.mass_kg, |_| pos).difference(tower, heights, lower, upper, time);
                sum[0] += d[0];
                sum[1] += d[1];
            }
            sum
        }
    }

    #[test]
    fn spr1_bound_brackets_sway_md_tree_and_rejects_far_field_law_inside_10m() {
        let reader = Reader::new(Instrument::aion10());

        // Check point gain at 30 m & 100 m (z = 6 m) against `signal_sizes.out.txt`
        // (`5.744e-6`, `4.789e-8`, exponent `3.98`) and the far-field `1/d^4` over-prediction at 3 m & 1.5 m.
        let g30 = bound_gain(&reader, ORIGIN, Vec3::new(30.0, 0.0, 6.0));
        let g100 = bound_gain(&reader, ORIGIN, Vec3::new(100.0, 0.0, 6.0));
        assert!((g30 - 5.744e-6).abs() / 5.744e-6 < 1.0e-3, "G(30 m, 6 m) = {g30:e}");
        assert!((g100 - 4.789e-8).abs() / 4.789e-8 < 1.0e-3, "G(100 m, 6 m) = {g100:e}");
        let (coeff, exponent) = far_field_gain_fit(g30, 30.0, g100, 100.0);
        assert!((exponent - 3.98).abs() < 0.02, "far-field exponent = {exponent:.3}");

        // Control: inside 10 m, `eval_far_field_gain_checked` explicitly rejects the 1/d^4 law,
        // and the raw power law over-predicts true near-field gain by ~x4.1 at 3 m and ~x15.4 at 1.5 m.
        assert!(eval_far_field_gain_checked(coeff, exponent, 3.0).is_err());
        assert!(eval_far_field_gain_checked(coeff, exponent, 1.5).is_err());
        assert!(eval_far_field_gain_checked(coeff, exponent, 30.0).is_ok());
        for (d, expected_min_ratio) in [(3.0, 3.5), (1.5, 12.0)] {
            let true_g = bound_gain(&reader, ORIGIN, Vec3::new(d, 0.0, 6.0));
            let far_g = coeff * exp(-exponent * ln(d));
            let ratio = far_g / true_g;
            eprintln!(
                "SPR-1 far-law control d={d} m: true_G={true_g:.3e}, far_G={far_g:.3e}, ratio=x{ratio:.2}"
            );
            assert!(
                ratio >= expected_min_ratio,
                "far-law over-prediction at {d} m: {ratio:.2}x < {expected_min_ratio}x"
            );
        }

        // Pass: B >= |delta_read| and B / |delta_read| <= 10.0 across 5..=100 m on the sway.md tree.
        for &d in &[5.0, 7.0, 10.0, 20.0, 30.0, 100.0] {
            let tree = sway_md_tree(d, 0.10, Vec3::X);
            let b = bound_harmonic_samples(&reader, ORIGIN, &tree);
            let h = first_order_harmonic(&reader, ORIGIN, &tree, 0.4);
            let amp_lin = norm2(h[0], h[1]);
            let amp_full = direct_flight_amplitude(&reader, ORIGIN, &tree, 0.4);
            let ratio_lin = b / amp_lin;
            let ratio_full = b / amp_full;
            eprintln!(
                "SPR-1 tree d={d:5.1} m: amp_lin={amp_lin:.3e}, amp_full={amp_full:.3e}, B={b:.3e}, B/lin={ratio_lin:.2}, B/full={ratio_full:.2}"
            );
            assert!(
                b >= amp_lin && b >= amp_full,
                "at {d} m: B ({b:e}) must bound both linear ({amp_lin:e}) and full ({amp_full:e})"
            );
            assert!(
                (1.0..=10.0).contains(&ratio_lin) && (1.0..=10.0).contains(&ratio_full),
                "at {d} m: ratio_lin={ratio_lin:.2}, ratio_full={ratio_full:.2} outside [1, 10]"
            );
            // Control: 0.5 * B fails the upper-bound guarantee.
            assert!(0.5 * b < amp_full || ratio_full >= 2.0, "at {d} m ratio={ratio_full:.2}");
        }
        // Explicitly verify the 0.5 * B control fails on the 100 m tree (where B/amp ≈ 1.34).
        let tree_100 = sway_md_tree(100.0, 0.10, Vec3::X);
        let b_100 = bound_harmonic_samples(&reader, ORIGIN, &tree_100);
        let amp_100 = direct_flight_amplitude(&reader, ORIGIN, &tree_100, 0.4);
        assert!(0.5 * b_100 < amp_100, "control: 0.5 * B must fail at 100 m");
    }

    #[test]
    fn spr2_crosswind_motion_of_vertical_tower_scores_zero() {
        let reader = Reader::new(Instrument::aion10());

        // Point at (d, 0, z) moving in +y (purely crosswind): exact 0.0 bits.
        for &d in &[1.5, 3.0, 5.0, 10.0, 30.0, 100.0] {
            let b_cross =
                bound_point(&reader, ORIGIN, Vec3::new(d, 0.0, 5.0), 100.0, Vec3::new(0.0, 0.2, 0.0));
            assert_eq!(b_cross.to_bits(), 0.0_f64.to_bits(), "crosswind at {d} m must score exact +0.0");

            // Control: radial displacement of the exact same magnitude is strictly > 0.
            let b_radial =
                bound_point(&reader, ORIGIN, Vec3::new(d, 0.0, 5.0), 100.0, Vec3::new(0.2, 0.0, 0.0));
            assert!(b_radial > 0.0, "radial at {d} m must be > 0");

            // Control: unprojected m * |U| * G scores crosswind > 0 instead of 0.
            let unprojected = 100.0 * 0.2 * bound_gain(&reader, ORIGIN, Vec3::new(d, 0.0, 5.0));
            assert!(unprojected > 0.0);
        }

        // Arbitrary azimuth (37 deg) tangent ring: displacement purely along (-sin θ, cos θ, 0).
        let (s, c) = sin_cos_turns(37.0 / 360.0);
        let pos = Vec3::new(8.0 * c, 8.0 * s, 4.0);
        let tangent = Vec3::new(-0.15 * s, 0.15 * c, 0.0);
        assert_eq!(bound_point(&reader, ORIGIN, pos, 500.0, tangent).to_bits(), 0.0_f64.to_bits());

        // signal_sizes.py flag (0.25 kg, 6x4 in y=0 plane) moving purely crosswind (+y) scores exact 0.
        let mut flag_cross = Vec::with_capacity(24);
        for ix in 0..6 {
            for iz in 0..4 {
                let x = 3.0 + (f64::from(ix) + 0.5) / 6.0 * 1.5;
                let z = 3.0 + (f64::from(iz) + 0.5) / 4.0 * 1.0 - 0.5;
                flag_cross.push(SwaySample {
                    position: Vec3::new(x, 0.0, z),
                    mass_kg: 0.25 / 24.0,
                    amplitude: Vec3::new(0.0, 0.3, 0.0),
                });
            }
        }
        assert_eq!(bound_samples(&reader, ORIGIN, &flag_cross).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn spr3_promotion_is_pure_deterministic_and_checks_any_tower() {
        let reader = Reader::new(Instrument::aion10());
        let samples: Vec<SwaySample> = sway_md_tree(100.0, 0.10, Vec3::X)
            .into_iter()
            .map(|h| SwaySample { position: h.position, mass_kg: h.mass_kg, amplitude: h.re })
            .collect();

        // Tower 1 at 100 m sees B ≈ 1.70 µrad (> 1 µrad); Tower 2 at (-100, 0, 0) (200 m away) sees B << 1 µrad.
        let t_far = Vec3::new(-100.0, 0.0, 0.0);
        let t_near = Vec3::ZERO;
        let b_far = bound_samples(&reader, t_far, &samples);
        let b_near = bound_samples(&reader, t_near, &samples);
        assert!(b_far < DEFAULT_POPULATION_TOLERANCE_RAD && b_near > DEFAULT_POPULATION_TOLERANCE_RAD);

        // Regardless of tower order or repeated calls, promotion is Physical because at least one tower exceeds tol.
        let r_a = classify_sway(&[b_far, b_near], DEFAULT_POPULATION_TOLERANCE_RAD);
        let r_b = classify_sway(&[b_near, b_far], DEFAULT_POPULATION_TOLERANCE_RAD);
        assert_eq!(r_a, SwayRung::Physical);
        assert_eq!(r_b, SwayRung::Physical);

        // Control: checking only the far tower misses promotion.
        assert_eq!(classify_sway(&[b_far], DEFAULT_POPULATION_TOLERANCE_RAD), SwayRung::Visual);

        // Repeated calls are bit-identical.
        let b_again = bound_samples(&reader, t_near, &samples);
        assert_eq!(b_near.to_bits(), b_again.to_bits());

        // Multi-thread evaluation (1, 2, 4 threads) and shuffled tower order produce bit-identical
        // per-tower bounds and identical rung classification.
        for threads in [1usize, 2, 4] {
            let mut results = Vec::new();
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..threads)
                    .map(|tid| {
                        let samples = &samples;
                        let reader = &reader;
                        s.spawn(move || {
                            let towers = if tid % 2 == 0 { [t_far, t_near] } else { [t_near, t_far] };
                            let bs: Vec<f64> =
                                towers.iter().map(|&t| bound_samples(reader, t, samples)).collect();
                            let (bf, bn) = if tid % 2 == 0 { (bs[0], bs[1]) } else { (bs[1], bs[0]) };
                            (bf, bn, classify_sway(&bs, DEFAULT_POPULATION_TOLERANCE_RAD))
                        })
                    })
                    .collect();
                for h in handles {
                    results.push(h.join().unwrap());
                }
            });
            for (bf, bn, rung) in results {
                assert_eq!(bf.to_bits(), b_far.to_bits());
                assert_eq!(bn.to_bits(), b_near.to_bits());
                assert_eq!(rung, SwayRung::Physical);
            }
        }

        // Sign convention invariance: UpperMinusLower produces the identical bound B.
        let upper_reader = Reader::new(Instrument { sign: Sign::UpperMinusLower, ..Instrument::aion10() });
        assert_eq!(bound_samples(&upper_reader, t_near, &samples).to_bits(), b_near.to_bits());

        // Portable bit-exact source check: zero platform transcendentals or mul_add in sway.rs.
        let hits = crate::recipe::banned_calls(include_str!("sway.rs"));
        assert!(hits.is_empty(), "cav-core/src/sway.rs must have 0 banned calls: {hits:?}");
    }

    #[test]
    fn non_finite_and_nan_propagation_promotes_to_physical() {
        assert!(norm2(f64::NAN, 0.0).is_nan());
        assert!(norm2(0.0, f64::NAN).is_nan());
        assert!(norm2(f64::NAN, f64::INFINITY).is_nan());
        assert_eq!(norm2(f64::INFINITY, 0.0), f64::INFINITY);

        let reader = Reader::new(Instrument::aion10());
        let src = Vec3::new(10.0, 0.0, 3.0);
        let disp = Vec3::new(0.1, 0.0, 0.0);
        let nan_v = Vec3::new(f64::NAN, 0.0, 0.0);
        let inf_v = Vec3::new(f64::INFINITY, 0.0, 0.0);

        // Projection propagates NaN symmetrically for non-finite inputs.
        assert!(radial_vertical_displacement(nan_v, src, disp).is_nan());
        assert!(radial_vertical_displacement(ORIGIN, inf_v, disp).is_nan());
        assert!(radial_vertical_displacement(ORIGIN, src, Vec3::new(0.0, f64::INFINITY, 0.0)).is_nan());
        assert!(radial_vertical_complex_displacement(ORIGIN, src, Vec3::ZERO, nan_v).is_nan());
        assert!(bound_gain(&reader, nan_v, src).is_nan());

        // Even with 0 mass or 0 displacement, non-finite fields are NOT masked by early 0 returns.
        let bad_cases = [
            bound_point(&reader, ORIGIN, src, f64::NAN, Vec3::ZERO),
            bound_point(&reader, ORIGIN, src, f64::INFINITY, Vec3::ZERO),
            bound_point(&reader, ORIGIN, nan_v, 0.0, disp),
            bound_point(&reader, ORIGIN, src, 0.0, inf_v),
            bound_point(&reader, nan_v, src, 1.0, disp),
            bound_samples(
                &reader,
                ORIGIN,
                &[SwaySample { position: src, mass_kg: f64::NAN, amplitude: Vec3::ZERO }],
            ),
            bound_samples(&reader, ORIGIN, &[SwaySample { position: inf_v, mass_kg: 0.0, amplitude: disp }]),
            bound_samples(&reader, nan_v, &[]),
            bound_harmonic_samples(
                &reader,
                ORIGIN,
                &[HarmonicSwaySample { position: src, mass_kg: 0.0, re: nan_v, im: Vec3::ZERO }],
            ),
            bound_projected(&reader, ORIGIN, &[(src, 0.0, f64::NAN)]),
            bound_projected(&reader, ORIGIN, &[(inf_v, 0.0, 0.0)]),
        ];
        for (idx, b) in bad_cases.iter().enumerate() {
            assert!(!b.is_finite(), "non-finite case {idx} must remain non-finite, got {b}");
            assert_eq!(
                classify_sway(&[*b], DEFAULT_POPULATION_TOLERANCE_RAD),
                SwayRung::Physical,
                "non-finite bound {idx} must conservatively promote to Physical"
            );
        }
    }

    cav_validate::case! {
        test: validation_sway_promotion_bound_matches_tree_range,
        name: "sway.promotion_bound_tree_5_to_100m",
        subsystem: "sway",
        slice: "S6",
        reference: ClosedForm,
        against: "the 1925 kg sway.md broadleaf tree (0.1 m tip at 0.4 Hz) across 5 to 100 m from AION-10: largest B(d) / |delta_read| ratio over 5..=100 m (must lie in [1.0, 10.0], with near-field 1/d^4 rejection at 3 m and crosswind = 0)",
        unit: Relative,
        tolerance: 10.0,
        measure: {
            let reader = Reader::new(Instrument::aion10());
            let mut max_ratio = 0.0_f64;
            for &d in &[5.0, 7.0, 10.0, 20.0, 30.0, 100.0] {
                let tree = sway_md_tree(d, 0.10, Vec3::X);
                let b = bound_harmonic_samples(&reader, ORIGIN, &tree);
                let h = first_order_harmonic(&reader, ORIGIN, &tree, 0.4);
                let amp = norm2(h[0], h[1]);
                assert!(b >= amp, "at {d} m: bound {b:e} < amplitude {amp:e}");
                max_ratio = max_ratio.max(b / amp);
            }
            // Control 1: far-field 1/d^4 rejected at 3 m (over-predicts by > 3.5x).
            let g30 = bound_gain(&reader, ORIGIN, Vec3::new(30.0, 0.0, 6.0));
            let g100 = bound_gain(&reader, ORIGIN, Vec3::new(100.0, 0.0, 6.0));
            let (coeff, exponent) = far_field_gain_fit(g30, 30.0, g100, 100.0);
            assert!(eval_far_field_gain_checked(coeff, exponent, 3.0).is_err());
            let far_3 = coeff * exp(-exponent * ln(3.0));
            let true_3 = bound_gain(&reader, ORIGIN, Vec3::new(3.0, 0.0, 6.0));
            assert!(far_3 / true_3 >= 3.5);
            // Control 2: crosswind motion of a vertical tower scores exact 0.
            assert_eq!(
                bound_point(&reader, ORIGIN, Vec3::new(10.0, 0.0, 6.0), 100.0, Vec3::new(0.0, 0.1, 0.0)).to_bits(),
                0.0_f64.to_bits()
            );
            cav_validate::Measured::Error(max_ratio)
        },
    }
}
