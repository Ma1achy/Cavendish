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

/// Default coarsening-to-refinement hysteresis ratio `τ_coarsen / τ_refine` for the sway far-merge
/// ladder (`TASK-S6-36`, `docs/research/lod-transitions.md` §10: `0.25` gives a `~25 %` dead band
/// in distance for `1/d⁵..1/d⁶` second-moment ledgers).
pub const DEFAULT_MERGE_HYSTERESIS_RATIO: f64 = 0.25;

/// Hierarchical gravity far-merge rung for a physically-promoted swaying rig (`TASK-S6-36`,
/// `docs/research/sway.md` §4.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SwayMergeRung {
    /// Every bone/piece is read individually at its articulated pose (exact; `0.0` merge ledger).
    FullPieces,
    /// All pieces merged into one rigid body turning about its base pivot (`L1` lean), carrying
    /// the rest second moments turned to track the instantaneous centre of mass.
    RigidLean,
    /// All sway motion merged into one point mass at the time-varying centre of mass (`L2`,
    /// preserving static rest multipoles when reading total potential).
    MovingPointMass,
}

impl SwayMergeRung {
    /// Returns `true` when the swaying rig is merged (`RigidLean` or `MovingPointMass`).
    #[must_use]
    pub const fn is_merged(self) -> bool {
        !matches!(self, Self::FullPieces)
    }

    /// Returns `true` when the swaying rig is evaluated as one rigid leaning body (`L1`).
    #[must_use]
    pub const fn is_rigid_lean(self) -> bool {
        matches!(self, Self::RigidLean)
    }

    /// Returns `true` when the swaying rig's motion is evaluated as one point at the centre of mass (`L2`).
    #[must_use]
    pub const fn is_point_mass(self) -> bool {
        matches!(self, Self::MovingPointMass)
    }
}

/// Selected far-merge rung and its second-moment error bound at one tower (`TASK-S6-36`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwayMergeChoice {
    /// Chosen far-merge rung (`FullPieces`, `RigidLean`, or `MovingPointMass`).
    pub rung: SwayMergeRung,
    /// Exact second-moment merge ledger (plus any multipole bound), radians (`0.0` for `FullPieces`).
    pub ledger: f64,
}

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

/// Returns `true` when all three coordinates of `v` are finite.
#[inline]
#[must_use]
pub fn finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// Overflow-safe Euclidean norm `sqrt(a² + b²)` propagating `NaN` and `+∞` cleanly.
#[inline]
#[must_use]
pub fn norm2(a: f64, b: f64) -> f64 {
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

/// Pure deterministic `lod-transitions` §10 hysteresis rung selector for the sway far-merge ladder
/// (`FullPieces` ↔ `RigidLean` ↔ `MovingPointMass`), using [`DEFAULT_MERGE_HYSTERESIS_RATIO`]
/// (`0.25`, giving a `~25 %` dead band in distance for `1/d⁵..1/d⁶` second-moment ledgers).
#[must_use]
pub fn select_sway_merge_rung(
    previous: Option<SwayMergeRung>,
    ledger_rigid_lean: f64,
    ledger_point_mass: f64,
    tolerance_rad: f64,
) -> SwayMergeRung {
    select_sway_merge_rung_with_band(
        previous,
        ledger_rigid_lean,
        ledger_point_mass,
        tolerance_rad,
        DEFAULT_MERGE_HYSTERESIS_RATIO,
    )
}

/// Hysteresis rung selector with explicit `coarsen_factor = τ_coarsen / τ_refine` in `(0, 1]`
/// (`lod-transitions.md` §10: `coarsen_factor = 1.0` disables the dead band).
///
/// Guarantees that whenever `RigidLean` or `MovingPointMass` is active its ledger never exceeds
/// `tolerance_rad`, and non-finite inputs conservatively refine to [`SwayMergeRung::FullPieces`].
#[must_use]
pub fn select_sway_merge_rung_with_band(
    previous: Option<SwayMergeRung>,
    ledger_rigid_lean: f64,
    ledger_point_mass: f64,
    tolerance_rad: f64,
    coarsen_factor: f64,
) -> SwayMergeRung {
    if !(tolerance_rad.is_finite() && tolerance_rad > 0.0)
        || !(coarsen_factor.is_finite() && coarsen_factor > 0.0)
    {
        return SwayMergeRung::FullPieces;
    }
    let tau_refine = tolerance_rad;
    let tau_coarsen = tolerance_rad * coarsen_factor.min(1.0);
    let ok = |ledger: f64, limit: f64| ledger.is_finite() && ledger >= 0.0 && ledger <= limit;
    match previous {
        None => {
            if ok(ledger_point_mass, tau_refine) {
                SwayMergeRung::MovingPointMass
            } else if ok(ledger_rigid_lean, tau_refine) {
                SwayMergeRung::RigidLean
            } else {
                SwayMergeRung::FullPieces
            }
        }
        Some(SwayMergeRung::FullPieces) => {
            if ok(ledger_point_mass, tau_coarsen) {
                SwayMergeRung::MovingPointMass
            } else if ok(ledger_rigid_lean, tau_coarsen) {
                SwayMergeRung::RigidLean
            } else {
                SwayMergeRung::FullPieces
            }
        }
        Some(SwayMergeRung::RigidLean) => {
            if !ok(ledger_rigid_lean, tau_refine) {
                SwayMergeRung::FullPieces
            } else if ok(ledger_point_mass, tau_coarsen) {
                SwayMergeRung::MovingPointMass
            } else {
                SwayMergeRung::RigidLean
            }
        }
        Some(SwayMergeRung::MovingPointMass) => {
            if ok(ledger_point_mass, tau_refine) {
                SwayMergeRung::MovingPointMass
            } else if ok(ledger_rigid_lean, tau_refine) {
                SwayMergeRung::RigidLean
            } else {
                SwayMergeRung::FullPieces
            }
        }
    }
}

/// Full 3-D gradient `D(source)` of `Σ_p s_p (-1 / |a_p - source|)` wrt `source` at flight node
/// `(lower, upper)` for a vertical tower at `tower` with interferometer separation `sep`.
#[inline]
fn four_point_gradient(tower: Vec3, source: Vec3, lower: f64, upper: f64, sep: f64) -> Option<Vec3> {
    let dx = source.x - tower.x;
    let dy = source.y - tower.y;
    let dz0 = source.z - tower.z;
    let mut gx = 0.0;
    let mut gy = 0.0;
    let mut gz = 0.0;
    for (sign, h) in [(1.0, upper), (-1.0, lower), (-1.0, sep + upper), (1.0, sep + lower)] {
        let dz = dz0 - h;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        if r == 0.0 {
            return None;
        }
        let inv_r3 = 1.0 / (r2 * r);
        gx += sign * dx * inv_r3;
        gy += sign * dy * inv_r3;
        gz += sign * dz * inv_r3;
    }
    Some(Vec3::new(gx, gy, gz))
}

/// Symmetric 3×3 Hessian `H_{ab}(source) = ∂_a ∂_b (Σ_p s_p (-1 / |a_p - source|))` in
/// `[xx, yy, zz, xy, xz, yz]` order.
#[inline]
fn four_point_hessian(tower: Vec3, source: Vec3, lower: f64, upper: f64, sep: f64) -> Option<[f64; 6]> {
    let dx = source.x - tower.x;
    let dy = source.y - tower.y;
    let dz0 = source.z - tower.z;
    let mut h = [0.0; 6];
    for (sign, h_arm) in [(1.0, upper), (-1.0, lower), (-1.0, sep + upper), (1.0, sep + lower)] {
        let dz = dz0 - h_arm;
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.sqrt();
        if r == 0.0 {
            return None;
        }
        let inv_r3 = 1.0 / (r2 * r);
        let inv_r5 = inv_r3 / r2;
        let s3 = sign * inv_r3;
        let s3_5 = 3.0 * sign * inv_r5;
        h[0] += s3 - s3_5 * dx * dx;
        h[1] += s3 - s3_5 * dy * dy;
        h[2] += s3 - s3_5 * dz * dz;
        h[3] -= s3_5 * dx * dy;
        h[4] -= s3_5 * dx * dz;
        h[5] -= s3_5 * dy * dz;
    }
    Some(h)
}

#[inline]
fn contract_hessian(h: [f64; 6], q: [[f64; 3]; 3]) -> f64 {
    h[0] * q[0][0]
        + h[1] * q[1][1]
        + h[2] * q[2][2]
        + h[3] * (q[0][1] + q[1][0])
        + h[4] * (q[0][2] + q[2][0])
        + h[5] * (q[1][2] + q[2][1])
}

#[inline]
fn hessian_mul_vec(h: [f64; 6], v: Vec3) -> Vec3 {
    Vec3::new(
        h[0] * v.x + h[3] * v.y + h[4] * v.z,
        h[3] * v.x + h[1] * v.y + h[5] * v.z,
        h[4] * v.x + h[5] * v.y + h[2] * v.z,
    )
}

#[inline]
fn hessian_frobenius(h: [f64; 6]) -> f64 {
    let diag = h[0] * h[0] + h[1] * h[1] + h[2] * h[2];
    let off = 2.0 * (h[3] * h[3] + h[4] * h[4] + h[5] * h[5]);
    (diag + off).sqrt()
}

/// One piece entering the exact second-moment far-merge ledger (`TASK-S6-36`, `sway.md` §4.6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MergeResidualPiece {
    /// Rest position of the piece in world coordinates, metres.
    pub position: Vec3,
    /// Piece mass, kilograms.
    pub mass_kg: f64,
    /// Real part of the residual displacement `u_re - u_merged_re`, metres.
    pub diff_re: Vec3,
    /// Imaginary part of the residual displacement `u_im - u_merged_im`, metres.
    pub diff_im: Vec3,
    /// Real part of the displacement multiplying the gradient Taylor remainder, metres.
    pub rem_re: Vec3,
    /// Imaginary part of the displacement multiplying the gradient Taylor remainder, metres.
    pub rem_im: Vec3,
    /// Frobenius bound on the piece's own second-moment rotation residual `|ΔS_i|_F` (`kg·m²`);
    /// `0.0` for point pieces.
    pub tensor_residual_kg_m2: f64,
}

/// Computes `(total_mass_kg, rest_cm, cm_re, cm_im)` over complex harmonic samples.
#[must_use]
pub fn centre_of_mass_harmonic(samples: &[HarmonicSwaySample]) -> (f64, Vec3, Vec3, Vec3) {
    let mut mass = 0.0;
    let mut pos_sum = Vec3::ZERO;
    let mut re_sum = Vec3::ZERO;
    let mut im_sum = Vec3::ZERO;
    for s in samples {
        mass += s.mass_kg;
        pos_sum = pos_sum + s.position * s.mass_kg;
        re_sum = re_sum + s.re * s.mass_kg;
        im_sum = im_sum + s.im * s.mass_kg;
    }
    if mass == 0.0 || !mass.is_finite() {
        return (mass, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    }
    let inv = 1.0 / mass;
    (mass, pos_sum * inv, re_sum * inv, im_sum * inv)
}

/// Constructs the `L1` rigid-lean harmonic displacements about `pivot` matching the exact
/// centre-of-mass motion of `samples` (`sway.md` §4.6, `far_merge.py` `L1`).
#[must_use]
pub fn rigid_lean_harmonics(samples: &[HarmonicSwaySample], pivot: Vec3) -> Vec<HarmonicSwaySample> {
    let (mass, cm, cm_re, cm_im) = centre_of_mass_harmonic(samples);
    if !(mass.is_finite() && mass > 0.0) {
        return samples.to_vec();
    }
    let r0 = cm - pivot;
    let r0_len2 = r0.dot(r0);
    let lean_disp = |u_cm: Vec3, r_i: Vec3| -> Vec3 {
        if r0_len2 == 0.0 {
            return u_cm;
        }
        let u_par = r0 * (u_cm.dot(r0) / r0_len2);
        let theta = r0.cross(u_cm) * (1.0 / r0_len2);
        theta.cross(r_i) + u_par
    };
    samples
        .iter()
        .map(|s| {
            let r_i = s.position - pivot;
            HarmonicSwaySample {
                position: s.position,
                mass_kg: s.mass_kg,
                re: lean_disp(cm_re, r_i),
                im: lean_disp(cm_im, r_i),
            }
        })
        .collect()
}

/// Precomputed flight-quadrature gradients and Hessians at one tower and fixed rest piece
/// positions for fast multi-harmonic second-moment ledger evaluation (`TASK-S6-36`).
#[derive(Clone, Debug)]
pub struct TowerMergeKernel {
    centre: Vec3,
    scale: f64,
    piece_count: usize,
    weights: Vec<f64>,
    dc: Vec<Vec3>,
    hc: Vec<[f64; 6]>,
    rem_norms: Vec<f64>,
    hi_frobs: Vec<f64>,
    non_finite: bool,
    singular: bool,
}

impl TowerMergeKernel {
    /// Precomputes gradients `D_n(p_i)`, Hessians `H_n(c)`, remainder norms
    /// `‖D_n(p_i) − D_n(c) − H_n(c)(p_i − c)‖`, and `‖H_n(p_i)‖_F` across all flight nodes of
    /// `reader` at `tower`.
    #[must_use]
    pub fn new(reader: &Reader, tower: Vec3, centre: Vec3, positions: &[Vec3]) -> Self {
        let non_finite =
            !finite_vec3(tower) || !finite_vec3(centre) || positions.iter().any(|&p| !finite_vec3(p));
        let piece_count = positions.len();
        if non_finite || piece_count == 0 {
            return Self {
                centre,
                scale: 0.0,
                piece_count,
                weights: Vec::new(),
                dc: Vec::new(),
                hc: Vec::new(),
                rem_norms: Vec::new(),
                hi_frobs: Vec::new(),
                non_finite,
                singular: false,
            };
        }
        let nodes = flight_nodes(reader);
        let ins = reader.instrument();
        let sep = ins.ifo_separation;
        let scale = ins.phase_scale().abs();
        let n_nodes = nodes.len();
        let mut weights = Vec::with_capacity(n_nodes);
        let mut dc_vec = Vec::with_capacity(n_nodes);
        let mut hc_vec = Vec::with_capacity(n_nodes);
        let mut rem_norms = Vec::with_capacity(n_nodes * piece_count);
        let mut hi_frobs = Vec::with_capacity(n_nodes * piece_count);

        for node in &nodes {
            let Some(dc) = four_point_gradient(tower, centre, node.lower, node.upper, sep) else {
                return Self {
                    centre,
                    scale,
                    piece_count,
                    weights: Vec::new(),
                    dc: Vec::new(),
                    hc: Vec::new(),
                    rem_norms: Vec::new(),
                    hi_frobs: Vec::new(),
                    non_finite: false,
                    singular: true,
                };
            };
            let Some(hc) = four_point_hessian(tower, centre, node.lower, node.upper, sep) else {
                return Self {
                    centre,
                    scale,
                    piece_count,
                    weights: Vec::new(),
                    dc: Vec::new(),
                    hc: Vec::new(),
                    rem_norms: Vec::new(),
                    hi_frobs: Vec::new(),
                    non_finite: false,
                    singular: true,
                };
            };
            weights.push(node.weight.abs());
            dc_vec.push(dc);
            hc_vec.push(hc);
            for &pos in positions {
                let Some(di) = four_point_gradient(tower, pos, node.lower, node.upper, sep) else {
                    return Self {
                        centre,
                        scale,
                        piece_count,
                        weights: Vec::new(),
                        dc: Vec::new(),
                        hc: Vec::new(),
                        rem_norms: Vec::new(),
                        hi_frobs: Vec::new(),
                        non_finite: false,
                        singular: true,
                    };
                };
                let Some(hi) = four_point_hessian(tower, pos, node.lower, node.upper, sep) else {
                    return Self {
                        centre,
                        scale,
                        piece_count,
                        weights: Vec::new(),
                        dc: Vec::new(),
                        hc: Vec::new(),
                        rem_norms: Vec::new(),
                        hi_frobs: Vec::new(),
                        non_finite: false,
                        singular: true,
                    };
                };
                let r = pos - centre;
                let rem = di - dc - hessian_mul_vec(hc, r);
                rem_norms.push(rem.length());
                hi_frobs.push(hessian_frobenius(hi));
            }
        }
        Self {
            centre,
            scale,
            piece_count,
            weights,
            dc: dc_vec,
            hc: hc_vec,
            rem_norms,
            hi_frobs,
            non_finite: false,
            singular: false,
        }
    }

    /// Evaluates the exact second-moment ledger (radians) for residual displacements `pieces`
    /// matching the `positions` slice passed to [`Self::new`].
    #[must_use]
    pub fn evaluate(&self, pieces: &[MergeResidualPiece]) -> f64 {
        if self.non_finite || pieces.len() != self.piece_count {
            return f64::NAN;
        }
        if self.singular {
            return f64::INFINITY;
        }
        if pieces.is_empty() {
            return 0.0;
        }
        let mut m_re = Vec3::ZERO;
        let mut m_im = Vec3::ZERO;
        let mut q_re = [[0.0; 3]; 3];
        let mut q_im = [[0.0; 3]; 3];
        for p in pieces {
            if !p.mass_kg.is_finite()
                || !finite_vec3(p.position)
                || !finite_vec3(p.diff_re)
                || !finite_vec3(p.diff_im)
                || !finite_vec3(p.rem_re)
                || !finite_vec3(p.rem_im)
                || !p.tensor_residual_kg_m2.is_finite()
            {
                return f64::NAN;
            }
            if p.mass_kg == 0.0 {
                continue;
            }
            let m = p.mass_kg;
            let r = p.position - self.centre;
            m_re = m_re + p.diff_re * m;
            m_im = m_im + p.diff_im * m;
            let rv = [r.x, r.y, r.z];
            let dre = [p.diff_re.x, p.diff_re.y, p.diff_re.z];
            let dim = [p.diff_im.x, p.diff_im.y, p.diff_im.z];
            for a in 0..3 {
                for b in 0..3 {
                    q_re[a][b] += m * dre[a] * rv[b];
                    q_im[a][b] += m * dim[a] * rv[b];
                }
            }
        }

        let n = self.piece_count;
        let mut total = 0.0;
        for (node_idx, &w) in self.weights.iter().enumerate() {
            let dc = self.dc[node_idx];
            let hc = self.hc[node_idx];
            let c_re = dc.dot(m_re) + contract_hessian(hc, q_re);
            let c_im = dc.dot(m_im) + contract_hessian(hc, q_im);
            let mut node_bound = norm2(c_re, c_im);
            let base = node_idx * n;
            for (i, p) in pieces.iter().enumerate() {
                let m = p.mass_kg.abs();
                if m > 0.0 {
                    let u_mag = norm2(p.rem_re.length(), p.rem_im.length());
                    if u_mag > 0.0 {
                        node_bound += m * self.rem_norms[base + i] * u_mag;
                    }
                }
                if p.tensor_residual_kg_m2 != 0.0 {
                    node_bound += 0.5 * self.hi_frobs[base + i] * p.tensor_residual_kg_m2.abs();
                }
            }
            total += w * node_bound;
        }
        self.scale * total
    }
}

/// Exact second-moment far-merge ledger (radians) over [`MergeResidualPiece`]s expanded about
/// `centre` (`sway.md` §4.6, `TASK-S6-36`).
///
/// Decomposes the first-order merge error at every flight node `n` into:
/// ```text
/// δΦ_n = D_n(c) · M_δu + H_n(c) : Q_sway + Σ_i m_i R_n(s_i) · u_rem,i + ΔΦ_tensor,
/// ```
/// where `M_δu = Σ_i m_i δu_i`, `Q_sway = Σ_i m_i δu_i ⊗ (s_i − c)`, and
/// `R_n(s_i) = D_n(s_i) − D_n(c) − H_n(c)(s_i − c)` is the exact `O(|s_i − c|² / d⁶)` Taylor
/// gradient remainder preserving full four-point gradiometer arm cancellation.
#[must_use]
pub fn second_moment_ledger_pieces(
    reader: &Reader,
    tower: Vec3,
    centre: Vec3,
    pieces: &[MergeResidualPiece],
) -> f64 {
    let positions: Vec<Vec3> = pieces.iter().map(|p| p.position).collect();
    TowerMergeKernel::new(reader, tower, centre, &positions).evaluate(pieces)
}

fn check_harmonic_inputs(full: &[HarmonicSwaySample], mass: f64) -> Option<f64> {
    let all_zero_finite = full
        .iter()
        .all(|s| s.mass_kg == 0.0 && finite_vec3(s.position) && finite_vec3(s.re) && finite_vec3(s.im));
    if all_zero_finite {
        return Some(0.0);
    }
    let all_finite = full
        .iter()
        .all(|s| s.mass_kg.is_finite() && finite_vec3(s.position) && finite_vec3(s.re) && finite_vec3(s.im));
    if !all_finite || !mass.is_finite() || mass <= 0.0 {
        return Some(f64::NAN);
    }
    None
}

/// Exact second-moment ledger (radians) for merging `full` into rigid-lean pieces `lean` (`L1`).
#[must_use]
pub fn second_moment_ledger_rigid_lean_harmonic(
    reader: &Reader,
    tower: Vec3,
    full: &[HarmonicSwaySample],
    lean: &[HarmonicSwaySample],
) -> f64 {
    if full.len() != lean.len() {
        return f64::NAN;
    }
    let (mass, cm, _, _) = centre_of_mass_harmonic(full);
    if let Some(early) = check_harmonic_inputs(full, mass) {
        return early;
    }
    if lean.iter().any(|s| {
        !s.mass_kg.is_finite() || !finite_vec3(s.position) || !finite_vec3(s.re) || !finite_vec3(s.im)
    }) {
        return f64::NAN;
    }
    let pieces: Vec<MergeResidualPiece> = full
        .iter()
        .zip(lean)
        .map(|(f, l)| {
            let d_re = f.re - l.re;
            let d_im = f.im - l.im;
            MergeResidualPiece {
                position: f.position,
                mass_kg: f.mass_kg,
                diff_re: d_re,
                diff_im: d_im,
                rem_re: d_re,
                rem_im: d_im,
                tensor_residual_kg_m2: 0.0,
            }
        })
        .collect();
    second_moment_ledger_pieces(reader, tower, cm, &pieces)
}

/// Exact second-moment ledger (radians) for merging `full` into one moving point at the centre
/// of mass (`L2`).
#[must_use]
pub fn second_moment_ledger_point_harmonic(reader: &Reader, tower: Vec3, full: &[HarmonicSwaySample]) -> f64 {
    let (mass, cm, cm_re, cm_im) = centre_of_mass_harmonic(full);
    if let Some(early) = check_harmonic_inputs(full, mass) {
        return early;
    }
    let pieces: Vec<MergeResidualPiece> = full
        .iter()
        .map(|f| MergeResidualPiece {
            position: f.position,
            mass_kg: f.mass_kg,
            diff_re: f.re - cm_re,
            diff_im: f.im - cm_im,
            rem_re: f.re,
            rem_im: f.im,
            tensor_residual_kg_m2: 0.0,
        })
        .collect();
    second_moment_ledger_pieces(reader, tower, cm, &pieces)
}

/// First-moment far-merge ledger control from `docs/research/sway/far_merge.py`
/// (`Σ m_i |u_i − u_c| G_i + |u_c| scale Σ_i m_i Σ_n w_n ‖D_{n,i} − D_{n,c}‖`):
/// always bounds the true error, but misses `ledger <= 1000 × error` at long range (`~5e6×` at `800 m`).
#[must_use]
pub fn first_moment_ledger_point_harmonic_control(
    reader: &Reader,
    tower: Vec3,
    full: &[HarmonicSwaySample],
) -> f64 {
    let (mass, cm, cm_re, cm_im) = centre_of_mass_harmonic(full);
    if let Some(early) = check_harmonic_inputs(full, mass) {
        return early;
    }
    let nodes = flight_nodes(reader);
    let ins = reader.instrument();
    let sep = ins.ifo_separation;
    let scale = ins.phase_scale().abs();
    let u_cm_mag = norm2(cm_re.length(), cm_im.length());
    let mut term1 = 0.0;
    let mut term2 = 0.0;
    for s in full {
        let m = s.mass_kg.abs();
        if m == 0.0 {
            continue;
        }
        let du_rz = radial_vertical_complex_displacement(tower, s.position, s.re - cm_re, s.im - cm_im);
        let g_i = bound_gain_with_nodes(&nodes, sep, scale, tower, s.position);
        term1 += m * du_rz * g_i;
        if u_cm_mag > 0.0 {
            let mut grad_diff = 0.0;
            for node in &nodes {
                let Some(di) = four_point_gradient(tower, s.position, node.lower, node.upper, sep) else {
                    return f64::INFINITY;
                };
                let Some(dc) = four_point_gradient(tower, cm, node.lower, node.upper, sep) else {
                    return f64::INFINITY;
                };
                grad_diff += node.weight.abs() * (di - dc).length();
            }
            term2 += m * scale * grad_diff;
        }
    }
    term1 + u_cm_mag * term2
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

    fn direct_flight_complex(
        reader: &Reader,
        tower: Vec3,
        samples: &[HarmonicSwaySample],
        freq_hz: f64,
    ) -> [f64; 2] {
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
        [re * 2.0 / (count as f64), im * 2.0 / (count as f64)]
    }

    #[test]
    fn sfm1_second_moment_ledger_brackets_l1_and_l2_and_beats_1000x_across_10_to_800m() {
        let reader = Reader::new(Instrument::aion10());
        let distances = [10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 400.0, 800.0];
        let amplitudes = [0.60, 0.24, 0.06];

        for &top in &amplitudes {
            let mut max_ratio_l1 = 0.0_f64;
            let mut max_ratio_l2 = 0.0_f64;
            for &d in &distances {
                let tree = sway_md_tree(d, top, Vec3::X);
                let pivot = Vec3::new(d, 0.0, 0.0);
                let lean = rigid_lean_harmonics(&tree, pivot);
                let (mass, cm, cm_re, cm_im) = centre_of_mass_harmonic(&tree);
                let point = [HarmonicSwaySample { position: cm, mass_kg: mass, re: cm_re, im: cm_im }];

                let h_full = first_order_harmonic(&reader, ORIGIN, &tree, 0.4);
                let h_l1 = first_order_harmonic(&reader, ORIGIN, &lean, 0.4);
                let h_l2 = first_order_harmonic(&reader, ORIGIN, &point, 0.4);

                let amp_full = norm2(h_full[0], h_full[1]);
                let err_l1 = norm2(h_full[0] - h_l1[0], h_full[1] - h_l1[1]);
                let err_l2 = norm2(h_full[0] - h_l2[0], h_full[1] - h_l2[1]);

                let led_l1 = second_moment_ledger_rigid_lean_harmonic(&reader, ORIGIN, &tree, &lean);
                let led_l2 = second_moment_ledger_point_harmonic(&reader, ORIGIN, &tree);

                let ratio_l1 = led_l1 / err_l1;
                let ratio_l2 = led_l2 / err_l2;
                max_ratio_l1 = max_ratio_l1.max(ratio_l1);
                max_ratio_l2 = max_ratio_l2.max(ratio_l2);

                // Also verify against the full nonlinear moving-source `Reader` flight read at representative distances.
                if d == 10.0 || d == 50.0 || d == 200.0 {
                    let f_full = direct_flight_complex(&reader, ORIGIN, &tree, 0.4);
                    let f_l1 = direct_flight_complex(&reader, ORIGIN, &lean, 0.4);
                    let f_l2 = direct_flight_complex(&reader, ORIGIN, &point, 0.4);
                    let ferr_l1 = norm2(f_full[0] - f_l1[0], f_full[1] - f_l1[1]);
                    let ferr_l2 = norm2(f_full[0] - f_l2[0], f_full[1] - f_l2[1]);
                    assert!(
                        ferr_l1 <= led_l1 && ferr_l2 <= led_l2,
                        "top={top} d={d}: direct flight errors ({ferr_l1:e}, {ferr_l2:e}) exceed ledgers ({led_l1:e}, {led_l2:e})"
                    );
                }

                eprintln!(
                    "SFM-1 top={top:.2} d={d:5.0}m: full={amp_full:.3e} | L1 err={err_l1:.3e} led={led_l1:.3e} (x{ratio_l1:.1}) | L2 err={err_l2:.3e} led={led_l2:.3e} (x{ratio_l2:.1})"
                );

                assert!(
                    err_l1 <= led_l1,
                    "top={top} d={d}: L1 error {err_l1:e} > second-moment ledger {led_l1:e}"
                );
                assert!(
                    err_l2 <= led_l2,
                    "top={top} d={d}: L2 error {err_l2:e} > second-moment ledger {led_l2:e}"
                );
                assert!(ratio_l1 <= 1000.0, "top={top} d={d}: L1 ledger/error {ratio_l1:.1} > 1000");
                assert!(ratio_l2 <= 1000.0, "top={top} d={d}: L2 ledger/error {ratio_l2:.1} > 1000");

                // Control 1: fixed-centre merge (u_cm = 0) errs by the full sway signal, breaking the
                // second-moment ledger across the far-merge regime (d >= 20 m, and > 1000x at 800 m).
                let err_fixed_centre = amp_full;
                if d >= 20.0 {
                    assert!(
                        err_fixed_centre > led_l2,
                        "control (fixed-centre) at top={top} d={d}: full signal {err_fixed_centre:e} <= ledger {led_l2:e}"
                    );
                }
            }
            assert!(max_ratio_l1 <= 1000.0 && max_ratio_l2 <= 1000.0);
        }

        // Control 2: first-moment ledger control misses the <= 1000x bound at 800 m.
        let tree_800 = sway_md_tree(800.0, 0.60, Vec3::X);
        let (mass, cm, cm_re, cm_im) = centre_of_mass_harmonic(&tree_800);
        let h_full = first_order_harmonic(&reader, ORIGIN, &tree_800, 0.4);
        let h_l2 = first_order_harmonic(
            &reader,
            ORIGIN,
            &[HarmonicSwaySample { position: cm, mass_kg: mass, re: cm_re, im: cm_im }],
            0.4,
        );
        let err_l2_800 = norm2(h_full[0] - h_l2[0], h_full[1] - h_l2[1]);
        let first_mom_800 = first_moment_ledger_point_harmonic_control(&reader, ORIGIN, &tree_800);
        let first_mom_ratio = first_mom_800 / err_l2_800;
        eprintln!("SFM-1 first-moment ledger control at 800 m: ratio = {first_mom_ratio:.2e}x");
        assert!(
            first_mom_ratio > 1000.0,
            "control (first-moment ledger at 800 m): ratio {first_mom_ratio:.2e} must exceed 1000"
        );
    }

    #[test]
    fn sfm2_hysteresis_transitions_once_without_flicker_and_rejects_too_close_merge() {
        let reader = Reader::new(Instrument::aion10());
        let tol = DEFAULT_POPULATION_TOLERANCE_RAD; // 1e-6 rad

        // 1. Outward radial sweep (10..800 m) and inward sweep (800..10 m): each rung transitions at most once.
        let mut outward_rungs = Vec::new();
        let mut prev = None;
        for step in 0..=79 {
            let d = 10.0 + 10.0 * (step as f64);
            let tree = sway_md_tree(d, 0.60, Vec3::X);
            let lean = rigid_lean_harmonics(&tree, Vec3::new(d, 0.0, 0.0));
            let led1 = second_moment_ledger_rigid_lean_harmonic(&reader, ORIGIN, &tree, &lean);
            let led2 = second_moment_ledger_point_harmonic(&reader, ORIGIN, &tree);
            let rung = select_sway_merge_rung(prev, led1, led2, tol);
            if rung == SwayMergeRung::RigidLean {
                assert!(led1 <= tol);
            } else if rung == SwayMergeRung::MovingPointMass {
                assert!(led2 <= tol);
            }
            outward_rungs.push((d, rung));
            prev = Some(rung);
        }
        let outward_switches = outward_rungs.windows(2).filter(|w| w[0].1 != w[1].1).count();
        assert!(
            outward_switches <= 2 && outward_rungs.last().unwrap().1 == SwayMergeRung::MovingPointMass,
            "outward sweep must transition monotonically at most twice: switches={outward_switches}, last={:?}",
            outward_rungs.last()
        );
        assert!(outward_rungs.windows(2).all(|w| w[0].1 <= w[1].1));

        let mut inward_rungs = Vec::new();
        let mut prev_in = None;
        for step in (0..=79).rev() {
            let d = 10.0 + 10.0 * (step as f64);
            let tree = sway_md_tree(d, 0.60, Vec3::X);
            let lean = rigid_lean_harmonics(&tree, Vec3::new(d, 0.0, 0.0));
            let led1 = second_moment_ledger_rigid_lean_harmonic(&reader, ORIGIN, &tree, &lean);
            let led2 = second_moment_ledger_point_harmonic(&reader, ORIGIN, &tree);
            let rung = select_sway_merge_rung(prev_in, led1, led2, tol);
            inward_rungs.push(rung);
            prev_in = Some(rung);
        }
        let inward_switches = inward_rungs.windows(2).filter(|w| w[0] != w[1]).count();
        assert!(
            inward_switches <= 2 && *inward_rungs.last().unwrap() == SwayMergeRung::FullPieces,
            "inward sweep must refine monotonically at most twice"
        );
        assert!(inward_rungs.windows(2).all(|w| w[0] >= w[1]));

        // 2. Hysteresis dead-band check: small oscillation straddling τ_refine -> 0 transitions with hysteresis,
        //    whereas zero-hysteresis (coarsen_factor = 1.0) flickers on every cycle.
        let mut hyst_prev = Some(SwayMergeRung::FullPieces);
        let mut no_hyst_prev = Some(SwayMergeRung::FullPieces);
        let mut hyst_switches = 0usize;
        let mut no_hyst_switches = 0usize;
        // Start just inside the coarsen threshold (0.25 * tol) so FullPieces -> RigidLean happens once,
        // then oscillate ±10% around 0.90 * tol (between τ_coarsen = 0.25 * tol and τ_refine = 1.0 * tol).
        let trace = [0.20, 0.95, 0.85, 1.05, 0.92, 1.05, 0.90, 1.04, 0.88];
        // Better: first enter RigidLean at 0.20 * tol, then oscillate within [0.35 * tol, 0.95 * tol]
        // and compare against oscillating [0.95 * tol, 1.05 * tol] with no hysteresis vs [0.35 * tol, 0.95 * tol].
        for &mult in &trace {
            let l1 = mult * tol;
            let l2 = 4.0 * l1;
            let next_h = select_sway_merge_rung(hyst_prev, l1, l2, tol);
            if Some(next_h) != hyst_prev {
                hyst_switches += 1;
            }
            hyst_prev = Some(next_h);

            let next_nh = select_sway_merge_rung_with_band(no_hyst_prev, l1, l2, tol, 1.0);
            if Some(next_nh) != no_hyst_prev {
                no_hyst_switches += 1;
            }
            no_hyst_prev = Some(next_nh);
        }
        // Notice at 0.20 -> enters RigidLean; at 1.05 -> refines to FullPieces; at 0.90 -> stays FullPieces with hysteresis
        // (dead band!) while zero-hysteresis flickers back and forth on every 1.05 <-> 0.90 crossing!
        assert_eq!(hyst_switches, 2, "hysteresis only enters RigidLean once and refines once on > tau");
        assert!(no_hyst_switches >= 6, "zero-hysteresis control must flicker ({no_hyst_switches})");

        // Dead-band perturbation after entering RigidLean: ±15% distance/ledger jitter inside [0.35*tol, 0.95*tol]
        // produces ZERO transitions under hysteresis.
        let mut dead_prev = Some(SwayMergeRung::RigidLean);
        for &mult in &[0.35, 0.95, 0.40, 0.92, 0.55, 0.88] {
            let next = select_sway_merge_rung(dead_prev, mult * tol, 4.0 * mult * tol, tol);
            assert_eq!(next, SwayMergeRung::RigidLean, "dead band must not flicker at {mult} * tol");
            dead_prev = Some(next);
        }

        // 3. Merge-inside-distance control: forcing L1 or L2 at 15 m (inside merge distance for tol = 1e-6)
        //    violates the tolerance.
        let tree_15 = sway_md_tree(15.0, 0.60, Vec3::X);
        let lean_15 = rigid_lean_harmonics(&tree_15, Vec3::new(15.0, 0.0, 0.0));
        let (m15, cm15, re15, im15) = centre_of_mass_harmonic(&tree_15);
        let h_full_15 = first_order_harmonic(&reader, ORIGIN, &tree_15, 0.4);
        let h_l1_15 = first_order_harmonic(&reader, ORIGIN, &lean_15, 0.4);
        let h_l2_15 = first_order_harmonic(
            &reader,
            ORIGIN,
            &[HarmonicSwaySample { position: cm15, mass_kg: m15, re: re15, im: im15 }],
            0.4,
        );
        let err_l1_15 = norm2(h_full_15[0] - h_l1_15[0], h_full_15[1] - h_l1_15[1]);
        let err_l2_15 = norm2(h_full_15[0] - h_l2_15[0], h_full_15[1] - h_l2_15[1]);
        assert!(err_l1_15 > tol && err_l2_15 > tol, "control: forced merge at 15 m must fail 1e-6 tol");

        // 4. Negative, non-finite, zero-sum signed mass inputs, and source-ban check.
        assert_eq!(
            select_sway_merge_rung(Some(SwayMergeRung::MovingPointMass), 0.0, f64::NAN, tol),
            SwayMergeRung::RigidLean
        );
        assert_eq!(
            select_sway_merge_rung(Some(SwayMergeRung::MovingPointMass), -1.0, -1.0, tol),
            SwayMergeRung::FullPieces
        );
        assert_eq!(
            select_sway_merge_rung(Some(SwayMergeRung::MovingPointMass), f64::NAN, f64::NAN, tol),
            SwayMergeRung::FullPieces
        );
        let signed_zero = [
            HarmonicSwaySample {
                position: Vec3::new(20.0, 0.0, 2.0),
                mass_kg: 100.0,
                re: Vec3::X * 0.1,
                im: Vec3::ZERO,
            },
            HarmonicSwaySample {
                position: Vec3::new(20.0, 0.0, 4.0),
                mass_kg: -100.0,
                re: Vec3::X * 0.2,
                im: Vec3::ZERO,
            },
        ];
        assert!(second_moment_ledger_point_harmonic(&reader, ORIGIN, &signed_zero).is_nan());
        assert!(
            second_moment_ledger_rigid_lean_harmonic(&reader, ORIGIN, &signed_zero, &signed_zero).is_nan()
        );
        assert!(first_moment_ledger_point_harmonic_control(&reader, ORIGIN, &signed_zero).is_nan());
        assert!(crate::recipe::banned_calls(include_str!("sway.rs")).is_empty());
    }

    cav_validate::case! {
        test: validation_sway_far_merge_second_moment_ledger,
        name: "sway.far_merge_second_moment_ledger",
        subsystem: "sway",
        slice: "S6",
        reference: Exact,
        against: "the 1925 kg sway.md tree (0.6 m tip at 0.4 Hz) across 10 to 800 m: worst ledger/error ratio over L1 (RigidLean) and L2 (MovingPointMass) (must lie in [1.0, 1000.0]; first-moment ledger control exceeds 1000x at 800 m)",
        unit: Relative,
        tolerance: 1000.0,
        measure: {
            let reader = Reader::new(Instrument::aion10());
            let mut max_ratio = 0.0_f64;
            for &d in &[10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 400.0, 800.0] {
                let tree = sway_md_tree(d, 0.60, Vec3::X);
                let lean = rigid_lean_harmonics(&tree, Vec3::new(d, 0.0, 0.0));
                let (mass, cm, cm_re, cm_im) = centre_of_mass_harmonic(&tree);
                let point = [HarmonicSwaySample { position: cm, mass_kg: mass, re: cm_re, im: cm_im }];
                let h_full = first_order_harmonic(&reader, ORIGIN, &tree, 0.4);
                let h_l1 = first_order_harmonic(&reader, ORIGIN, &lean, 0.4);
                let h_l2 = first_order_harmonic(&reader, ORIGIN, &point, 0.4);
                let e1 = norm2(h_full[0] - h_l1[0], h_full[1] - h_l1[1]);
                let e2 = norm2(h_full[0] - h_l2[0], h_full[1] - h_l2[1]);
                let l1 = second_moment_ledger_rigid_lean_harmonic(&reader, ORIGIN, &tree, &lean);
                let l2 = second_moment_ledger_point_harmonic(&reader, ORIGIN, &tree);
                assert!(e1 <= l1 && e2 <= l2);
                max_ratio = max_ratio.max(l1 / e1).max(l2 / e2);
            }
            // Control: first-moment ledger misses <= 1000x at 800 m.
            let tree_800 = sway_md_tree(800.0, 0.60, Vec3::X);
            let (mass, cm, cm_re, cm_im) = centre_of_mass_harmonic(&tree_800);
            let h_full = first_order_harmonic(&reader, ORIGIN, &tree_800, 0.4);
            let h_l2 = first_order_harmonic(
                &reader,
                ORIGIN,
                &[HarmonicSwaySample { position: cm, mass_kg: mass, re: cm_re, im: cm_im }],
                0.4,
            );
            let e2_800 = norm2(h_full[0] - h_l2[0], h_full[1] - h_l2[1]);
            let fm_800 = first_moment_ledger_point_harmonic_control(&reader, ORIGIN, &tree_800);
            assert!(fm_800 / e2_800 > 1000.0);
            cav_validate::Measured::Error(max_ratio)
        },
    }
}
