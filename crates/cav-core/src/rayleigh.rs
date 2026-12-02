//! The Rayleigh wave of a homogeneous elastic half-space and the gravity it makes, in closed form.
//!
//! A [`HalfSpace`] (density, Poisson's ratio, shear speed) carries a fundamental Rayleigh wave of
//! any wavenumber. This module answers, for one such wave and no more: how fast it goes
//! ([`HalfSpace::rayleigh_speed`]), how the ground moves in it ([`Wave::horizontal_displacement`],
//! [`Wave::vertical_displacement`], [`Wave::dilatation`]), and what gravity potential, acceleration
//! and vertical gradient it makes below the surface (where AION-10's stairwell is) and above it.
//! A field of many waves, their directions and phases, the spectrum, the tower's place and the
//! time are the business of `cav_sim::ground` (S12, TASK-S12-02), which sums these amplitudes; none of that is here.
//!
//! ## The equations (the source of each)
//! With `k` the wavenumber, `c_P`, `c_S` the compressional and shear speeds, `c_R` the Rayleigh
//! speed, `q_P = k√(1 − c_R²/c_P²)`, `q_S = k√(1 − c_R²/c_S²)` and `ζ = √(q_P/q_S)`:
//!
//! ```text
//! (2 − x)² = 4√(1−x)√(1−κx),  x = (c_R/c_S)²,  κ = (c_S/c_P)² = (1−2ν)/(2(1−ν))
//!                                           the secular equation (Vinh & Ogden 2004 Eq. 1)
//! x³ − 8x² + 8(3−2κ)x − 16(1−κ) = 0        the same, rationalised: one root in (0, 1)
//! ξ_x = −A (k e^{−q_P h} − ζ q_S e^{−q_S h}) sin θ                    (Harms 2019 Eq. 39,
//! ξ_z =  A (q_P e^{−q_P h} − ζ k e^{−q_S h}) cos θ                     the sign of ξ_x corrected)
//! A = ξ_z(0)/(q_P − kζ)                                                (Harms Eq. 98)
//! φ(h) = 2πGρ A [−2 e^{−h q_P} + (1+ζ) e^{−hk}] cos θ                 (Harms Eq. 97, below)
//! φ(z) = −2πGρ γ ξ_z(0) e^{−kz}/k · cos θ                              (Harms Eq. 96, above)
//! γ = k(1 − ζ)/(q_P − kζ)                                              (Harms Eq. 99)
//! ```
//!
//! `h` is the depth below the surface, `z` the height above it, `θ = kx − ωt + φ₀`, and `ω = k c_R`.
//!
//! **The sign of Harms Eq. 39.** As printed in the Living Review (p. 29), `ξ_x` has no minus sign
//! and the field is *not* traction-free at the surface (σ_xz = 1.24, σ_zz = 0.85 at ν = 0.25 in
//! units ρ = c_S = A = 1); with the minus, derived from the potentials, both vanish to rounding
//! (`docs/research/elastic-solids.md` §5.2). The closed forms for the potential are unaffected.
//! This module has the traction-free field, and its test holds both the corrected sign and the
//! printed one's failure.
//!
//! **Cross-checks held in the tests:** Hughes & Thorne's reduced transfer `β′` (they get 0.86 at
//! ν = 0.33; the same `γ` by an independent route), Junca et al. 2019 Eq. 13 for `γ` and Eqs. 12–14
//! for the horizontal acceleration, Badurina et al. Eq. B.19 for the potential below ground, and the
//! layered-sheet sum (the displaced surface as a mass sheet `ρξ_z` and the bulk density
//! `−ρ∇·ξ`, each layer making `−2πGσ e^{−k|Δz|}/k`), to 1e-12 and better.
//!
//! ## Frame, units and the phase
//! Metres, kilograms, seconds, SI. `x` is the direction the wave travels, `z` points up and the
//! surface is `z = 0`; the half-space is `z < 0`. Everything is returned as the **amplitude at the
//! phase where the vertical surface displacement is `+ξ_z cos θ`**: the potential, the vertical
//! acceleration and the gradient are the coefficient of `cos θ`; the horizontal displacement and
//! horizontal acceleration are the coefficient of `sin θ` (a Rayleigh wave is retrograde at the
//! surface: its horizontal motion is a quarter cycle off the vertical). The caller multiplies by
//! `cos θ` or `sin θ`, made from the phase in turns by `cav_core::trig::sin_cos_turns` wherever the
//! bits must match in wasm.
//!
//! The potential's sign is the repository's: `V = −G∫ρ/r`, the acceleration `a = −∇V`, so mass
//! above an observer makes the potential more negative and the acceleration point up; the vertical
//! gradient `Γ_zz` is `∂a_z/∂z`, the sign Harms differentiates to.
//!
//! ## What it may depend on
//! Plain `f64` and `+ − × ÷ √` (correctly rounded, the same bits on every platform) and `exp`
//! (the platform's: not portable yet, `docs/slices/S12.md` §6; the web check `THROUGH_LIBM` names
//! it if a page differs), and [`crate::constants::BIG_G`]. Nothing else in the workspace, no
//! scene, no time, no random numbers: a physics kernel, as `polyhedral` is. The one
//! sine and cosine its callers need are `trig`'s.
//!
//! ## What it leaves out
//! The cavity of the stairwell (an `O((ka)²)` correction, [K] §5.3, bounded by `cav_sim::ground`'s
//! ledger), body waves and local sources (which dominate at depth near a pump or a lift), layering
//! and topography. This is the fundamental mode of a homogeneous half-space and nothing else.

use std::f64::consts::PI;
use std::fmt;

use crate::constants::BIG_G;

/// The largest density, kg m⁻³, a half-space may have (`docs/slices/S12.md` §3.1, X5).
pub const MAX_DENSITY: f64 = 1.0e5;

/// The smallest wavenumber, rad m⁻¹, a [`Wave`] may have (a wavelength of 6×10⁹ m).
pub const MIN_WAVENUMBER: f64 = 1.0e-9;

/// The largest wavenumber, rad m⁻¹, a [`Wave`] may have (a wavelength of 6 µm); well inside what
/// `k²` can hold in `f64`.
pub const MAX_WAVENUMBER: f64 = 1.0e6;

/// The largest shear speed, m s⁻¹, a half-space may have (X5).
pub const MAX_SHEAR_SPEED: f64 = 1.0e4;

/// An input outside what the closed forms hold for: it names the field and the rule.
#[derive(Clone, Debug, PartialEq)]
pub struct RayleighError {
    /// The field, as a spec file spells it: `"density"`, `"poisson"`, `"shear_speed"`,
    /// `"wavenumber"` or `"vertical_amplitude"`.
    pub field: &'static str,
    /// The value that was refused.
    pub value: f64,
    /// What is allowed, in words.
    pub rule: &'static str,
}

impl fmt::Display for RayleighError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} = {} is refused: {}", self.field, self.value, self.rule)
    }
}

impl std::error::Error for RayleighError {}

/// A homogeneous, isotropic, elastic half-space `z < 0`, free at the surface `z = 0`.
///
/// The fields are plain data so that a scene file can hold them; build one with [`HalfSpace::new`]
/// or call [`HalfSpace::validate`] on one that was read, before using its methods (which assume the
/// ranges of X5 hold and give nonsense, not an error, outside them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfSpace {
    /// The density `ρ`, kg m⁻³, in `(0, MAX_DENSITY]`.
    pub density: f64,
    /// Poisson's ratio `ν`, dimensionless, in `[0, 0.5)`. At 0.5 the medium is incompressible
    /// (`c_P` infinite) and the closed forms are refused rather than approached.
    pub poisson: f64,
    /// The shear speed `c_S`, m s⁻¹, in `(0, MAX_SHEAR_SPEED]`.
    pub shear_speed: f64,
}

impl HalfSpace {
    /// A half-space, or the first field found out of its range.
    pub fn new(density: f64, poisson: f64, shear_speed: f64) -> Result<Self, RayleighError> {
        let space = HalfSpace { density, poisson, shear_speed };
        space.validate()?;
        Ok(space)
    }

    /// Checks the ranges of X5: `0 < ρ ≤ 10⁵`, `0 ≤ ν < 0.5`, `0 < c_S ≤ 10⁴`, all finite.
    pub fn validate(&self) -> Result<(), RayleighError> {
        check_poisson(self.poisson)?;
        if !(self.density > 0.0 && self.density <= MAX_DENSITY) {
            return Err(RayleighError {
                field: "density",
                value: self.density,
                rule: "the density must be above 0 and at most 100000 kg/m^3",
            });
        }
        if !(self.shear_speed > 0.0 && self.shear_speed <= MAX_SHEAR_SPEED) {
            return Err(RayleighError {
                field: "shear_speed",
                value: self.shear_speed,
                rule: "the shear speed must be above 0 and at most 10000 m/s",
            });
        }
        Ok(())
    }

    /// The compressional speed `c_P = c_S √(2(1−ν)/(1−2ν))`, m s⁻¹.
    pub fn compressional_speed(&self) -> f64 {
        self.shear_speed * (2.0 * (1.0 - self.poisson) / (1.0 - 2.0 * self.poisson)).sqrt()
    }

    /// The Rayleigh speed `c_R = c_S · speed_ratio(ν)`, m s⁻¹.
    pub fn rayleigh_speed(&self) -> f64 {
        self.shear_speed * ratio_unchecked(self.poisson)
    }
}

fn check_poisson(poisson: f64) -> Result<(), RayleighError> {
    if (0.0..0.5).contains(&poisson) {
        Ok(())
    } else {
        Err(RayleighError {
            field: "poisson",
            value: poisson,
            rule: "Poisson's ratio must be in [0, 0.5): at 0.5 the medium is incompressible and \
                   the secular equation and gamma are singular",
        })
    }
}

/// `κ = (c_S/c_P)² = (1−2ν)/(2(1−ν))`.
fn kappa(poisson: f64) -> f64 {
    (1.0 - 2.0 * poisson) / (2.0 * (1.0 - poisson))
}

/// The rationalised secular cubic in `x = (c_R/c_S)²` ([`kappa`] given): negative at 0, `+1` at 1.
fn secular(x: f64, kappa: f64) -> f64 {
    ((x - 8.0) * x + 8.0 * (3.0 - 2.0 * kappa)) * x - 16.0 * (1.0 - kappa)
}

/// `c_R/c_S` for a Poisson's ratio already checked: the square root of [`ratio_squared`].
fn ratio_unchecked(poisson: f64) -> f64 {
    ratio_squared(poisson).sqrt()
}

/// `x = (c_R/c_S)²`, by bisection of the secular cubic on `[0, 1]` until the interval cannot
/// shrink. Bisection, not Newton, so that it cannot leave the bracket; about 55 steps, the same on
/// every run.
fn ratio_squared(poisson: f64) -> f64 {
    let kappa = kappa(poisson);
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if secular(mid, kappa) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // the endpoint with the smaller residual
    if secular(lo, kappa).abs() <= secular(hi, kappa).abs() { lo } else { hi }
}

/// The Rayleigh speed over the shear speed, `c_R/c_S`, for Poisson's ratio `ν` in `[0, 0.5)`:
/// the root in `(0, 1)` of the secular equation (Vinh & Ogden 2004 Eq. 1). 0.8740 at 0, 0.9194 at
/// 0.25, 0.9553 as ν → 0.5.
pub fn speed_ratio(poisson: f64) -> Result<f64, RayleighError> {
    check_poisson(poisson)?;
    Ok(ratio_unchecked(poisson))
}

/// The geometry of a wave of unit wavenumber: `(q_P/k, q_S/k, ζ)`.
fn unit_geometry(poisson: f64) -> (f64, f64, f64) {
    let kappa = kappa(poisson);
    let x = ratio_squared(poisson);
    let q_p = (1.0 - x * kappa).sqrt();
    let q_s = (1.0 - x).sqrt();
    (q_p, q_s, (q_p / q_s).sqrt())
}

/// Harms's `γ(ν) = k(1−ζ)/(q_P − kζ)` (Eq. 99), the ratio of the vertical acceleration just above
/// the ground to the surface term `2πGρξ_z k` alone: the compression inside the ground cancels
/// `1 − γ` of it. 0.631 at ν = 0.10, 0.754 at 0.25, 0.827 at 0.33, 0.989 at 0.49. Independent of
/// the wavenumber and the density.
pub fn gamma(poisson: f64) -> Result<f64, RayleighError> {
    check_poisson(poisson)?;
    let (q_p, _, zeta) = unit_geometry(poisson);
    Ok((1.0 - zeta) / (q_p - zeta))
}

/// One fundamental Rayleigh wave of a half-space: its geometry and the fields it makes.
///
/// Built by [`Wave::new`] from a half-space, a wavenumber and the vertical surface amplitude. The
/// phase conventions and the units are in the module's top; `depth` is metres below the surface
/// (`≥ 0`; the field formulas continue analytically above it but are not the field there) and
/// `height` metres above it (`≥ 0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wave {
    /// The wavenumber `k = 2π/λ`, rad m⁻¹.
    pub wavenumber: f64,
    /// The vertical surface displacement amplitude `ξ_z(0)`, m (may be zero or negative: a sign
    /// is a half cycle).
    pub vertical_amplitude: f64,
    /// The density `ρ`, kg m⁻³.
    pub density: f64,
    /// The Rayleigh speed `c_R`, m s⁻¹; the angular frequency is `ω = k c_R`.
    pub speed: f64,
    /// `q_P = k√(1 − c_R²/c_P²)`, m⁻¹: the decay rate of the compressional part.
    pub q_p: f64,
    /// `q_S = k√(1 − c_R²/c_S²)`, m⁻¹: the decay rate of the shear part.
    pub q_s: f64,
    /// `ζ = √(q_P/q_S)`, dimensionless.
    pub zeta: f64,
    /// `k_P² = (ω/c_P)²`, m⁻²: the compressional wavenumber squared, formed without cancelling
    /// `k² − q_P²`.
    pub k_p_squared: f64,
}

impl Wave {
    /// The wave of wavenumber `k` (rad m⁻¹, in `[MIN_WAVENUMBER, MAX_WAVENUMBER]`) and vertical surface amplitude
    /// `vertical_amplitude` (m, finite) in `medium`, or the field that is out of range. A depth or height passed to the fields later is the caller's
    /// to keep `≥ 0`; a negative one gives the analytic continuation, not the field.
    pub fn new(medium: &HalfSpace, wavenumber: f64, vertical_amplitude: f64) -> Result<Self, RayleighError> {
        medium.validate()?;
        if !(MIN_WAVENUMBER..=MAX_WAVENUMBER).contains(&wavenumber) {
            return Err(RayleighError {
                field: "wavenumber",
                value: wavenumber,
                rule: "the wavenumber must be between 1e-9 and 1e6 rad/m",
            });
        }
        if !vertical_amplitude.is_finite() {
            return Err(RayleighError {
                field: "vertical_amplitude",
                value: vertical_amplitude,
                rule: "the amplitude must be finite",
            });
        }
        let (u_p, u_s, zeta) = unit_geometry(medium.poisson);
        let x = ratio_squared(medium.poisson);
        let wave = Wave {
            wavenumber,
            vertical_amplitude,
            density: medium.density,
            speed: medium.shear_speed * x.sqrt(),
            q_p: wavenumber * u_p,
            q_s: wavenumber * u_s,
            zeta,
            k_p_squared: wavenumber * wavenumber * x * kappa(medium.poisson),
        };
        // the largest field the amplitude can make, the gradient's k² A, must not overflow
        let largest = wave.gravity_factor() * wave.amplitude() * wavenumber * wavenumber;
        if !largest.is_finite() {
            return Err(RayleighError {
                field: "vertical_amplitude",
                value: vertical_amplitude,
                rule: "the amplitude is so large that the fields overflow",
            });
        }
        Ok(wave)
    }

    /// Harms's `A = ξ_z(0)/(q_P − kζ)` (Eq. 98), m²; negative for a positive `ξ_z(0)`, since
    /// `q_P < kζ`.
    pub fn amplitude(&self) -> f64 {
        self.vertical_amplitude / (self.q_p - self.wavenumber * self.zeta)
    }

    /// `γ`, Harms Eq. 99: the same as [`gamma`] at this wave's medium.
    pub fn gamma(&self) -> f64 {
        self.wavenumber * (1.0 - self.zeta) / (self.q_p - self.wavenumber * self.zeta)
    }

    /// The angular frequency `ω = k c_R`, rad s⁻¹.
    pub fn angular_frequency(&self) -> f64 {
        self.wavenumber * self.speed
    }

    /// `2πGρ`, the factor of every gravity amplitude, s⁻² (`G` is [`BIG_G`]).
    fn gravity_factor(&self) -> f64 {
        2.0 * PI * BIG_G * self.density
    }

    /// The horizontal displacement at `depth`, m: the coefficient of `sin θ` (Harms Eq. 39 with
    /// the traction-free sign, `−A(k e^{−q_P h} − ζ q_S e^{−q_S h})`).
    pub fn horizontal_displacement(&self, depth: f64) -> f64 {
        -self.amplitude()
            * (self.wavenumber * (-self.q_p * depth).exp() - self.zeta * self.q_s * (-self.q_s * depth).exp())
    }

    /// The vertical (upward) displacement at `depth`, m: the coefficient of `cos θ`
    /// (`A(q_P e^{−q_P h} − ζ k e^{−q_S h})`; at depth 0 it is `ξ_z(0)`).
    pub fn vertical_displacement(&self, depth: f64) -> f64 {
        self.amplitude()
            * (self.q_p * (-self.q_p * depth).exp() - self.zeta * self.wavenumber * (-self.q_s * depth).exp())
    }

    /// The dilatation `∇·ξ` at `depth`, dimensionless: the coefficient of `cos θ`,
    /// `−A k_P² e^{−q_P h}`. Only the compressional part has one; the bulk density change of the
    /// ground is `−ρ∇·ξ`, the second source of the wave's gravity beside the displaced surface.
    pub fn dilatation(&self, depth: f64) -> f64 {
        -self.amplitude() * self.k_p_squared * (-self.q_p * depth).exp()
    }

    /// The gravity potential below the surface at `depth`, m² s⁻²: the coefficient of `cos θ`
    /// (Harms Eq. 97, Badurina et al. B.19, Junca et al. Eq. 11),
    /// `2πGρ A [−2 e^{−h q_P} + (1+ζ) e^{−hk}]`.
    pub fn potential_below(&self, depth: f64) -> f64 {
        self.gravity_factor()
            * self.amplitude()
            * (-2.0 * (-self.q_p * depth).exp() + (1.0 + self.zeta) * (-self.wavenumber * depth).exp())
    }

    /// The vertical acceleration `a_z = −∂V/∂z` below the surface at `depth`, m s⁻² (up is
    /// positive): the coefficient of `cos θ`, `2πGρ A [2 q_P e^{−h q_P} − (1+ζ) k e^{−hk}]`.
    pub fn vertical_acceleration_below(&self, depth: f64) -> f64 {
        self.gravity_factor()
            * self.amplitude()
            * (2.0 * self.q_p * (-self.q_p * depth).exp()
                - (1.0 + self.zeta) * self.wavenumber * (-self.wavenumber * depth).exp())
    }

    /// The vertical gradient `Γ_zz = ∂a_z/∂z` below the surface at `depth`, s⁻²: the coefficient
    /// of `cos θ`, `2πGρ A [2 q_P² e^{−h q_P} − (1+ζ) k² e^{−hk}]` ([K] §5.3). A gradiometer reads
    /// the difference of the potential between its two heights, the integral of this.
    pub fn vertical_gradient_below(&self, depth: f64) -> f64 {
        self.gravity_factor()
            * self.amplitude()
            * (2.0 * self.q_p * self.q_p * (-self.q_p * depth).exp()
                - (1.0 + self.zeta) * self.wavenumber * self.wavenumber * (-self.wavenumber * depth).exp())
    }

    /// The horizontal acceleration `a_x = −∂V/∂x` below the surface at `depth`, m s⁻²: the
    /// coefficient of `sin θ`, `k` times the potential's amplitude (Junca et al. Eqs. 12–14
    /// write it as `−2πGρ γ ξ_z [e^{−hk} + b(e^{−h q_P} − e^{−hk})]`).
    pub fn horizontal_acceleration_below(&self, depth: f64) -> f64 {
        self.wavenumber * self.potential_below(depth)
    }

    /// The gravity potential above the surface at `height`, m² s⁻²: the coefficient of `cos θ`
    /// (Harms Eq. 96), `−2πGρ γ ξ_z(0) e^{−kz}/k`. It equals [`Wave::potential_below`] at depth 0.
    pub fn potential_above(&self, height: f64) -> f64 {
        -self.gravity_factor() * self.gamma() * self.vertical_amplitude * (-self.wavenumber * height).exp()
            / self.wavenumber
    }

    /// The vertical acceleration above the surface at `height`, m s⁻²: the coefficient of `cos θ`,
    /// `−2πGρ γ ξ_z(0) e^{−kz}` (Harms Eq. 100). Just above the ground it is `4πGρξ_z(0)` less
    /// than [`Wave::vertical_acceleration_below`] at depth 0: the surface is a mass sheet `ρξ_z`.
    pub fn vertical_acceleration_above(&self, height: f64) -> f64 {
        -self.gravity_factor() * self.gamma() * self.vertical_amplitude * (-self.wavenumber * height).exp()
    }

    /// The vertical gradient `Γ_zz = ∂a_z/∂z` above the surface at `height`, s⁻²: the coefficient
    /// of `cos θ`, `2πGρ γ k ξ_z(0) e^{−kz}`.
    pub fn vertical_gradient_above(&self, height: f64) -> f64 {
        self.gravity_factor()
            * self.gamma()
            * self.wavenumber
            * self.vertical_amplitude
            * (-self.wavenumber * height).exp()
    }

    /// The horizontal acceleration above the surface at `height`, m s⁻²: the coefficient of
    /// `sin θ`, `−2πGρ γ ξ_z(0) e^{−kz}` (Harms Eq. 100's `i cos φ` part).
    pub fn horizontal_acceleration_above(&self, height: f64) -> f64 {
        self.wavenumber * self.potential_above(height)
    }
}

#[cfg(test)]
mod tests;
