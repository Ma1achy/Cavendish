//! Aeroacoustic sound sources driven by resolved flow state (`WindField`,
//! `cav_core::fluid::MacGrid`, [`crate::MediumClipmap`], or explicit flow parameters) — never a
//! Lighthill volume integral (`TASK-S31-14`, `docs/research/audio.md` §§5.2, 6.2 `SA-14`).
//!
//! Implemented physical families:
//! - **Aeolian tones** ([`AeolianSpec`]): Strouhal shedding `f = St * U_perp / d` (`St = 0.20`),
//!   Curle/Phillips/Etkin compact dipole `U_perp^6` radiated power and crossflow-lift dipole
//!   directivity, with exact silence at zero crossflow;
//! - **Resolved-flow wind, foliage, and bluff-body noise** ([`FoliageWindSpec`],
//!   [`BluffBodyFlowSpec`], plus `MacGrid` / `MediumClipmap` adapters for [`WindNoiseSpec`]);
//! - **Fans & vents by ASHRAE specific sound power** ([`FanNoiseSpec`], [`FanType`]):
//!   `L_W = K_{W,SI}(b) + 10 lg Q + 20 lg dP` + Blade Frequency Increment (`BFI`) tonal harmonics
//!   at `k * B * N / 60`, with exact silence at zero flow, zero pressure, or zero RPM;
//! - **Proudman subgrid isotropic turbulence** ([`ProudmanSpec`]):
//!   `P_A = alpha_eps * rho_0 * eps * M_t^5 = 9 sqrt(3) alpha_eps rho_0 u'^8 / (c_0^5 L)` with
//!   Smagorinsky `MacGrid` cell integration and exact silence at zero turbulence or uniform flow.
//!
//! Every builder uses only `+`, `-`, `*`, `/`, `sqrt`, [`cav_core::portable`],
//! [`cav_core::acoustics::portable_log10`], and [`cav_core::trig`], guaranteeing bit-identical
//! output across native and WebAssembly builds (`SA-7`, `SA-20`) and `<= 1 %` octave-band
//! Parseval power agreement (`SA-15a`).

use std::f64::consts::{LN_10, PI};

use cav_core::acoustics::portable_log10;
use cav_core::fluid::{FluidScalar, MacGrid};
use cav_core::maths::Vec3;
use cav_core::portable::exp as portable_exp;
use cav_core::time::Time;
use cav_core::voxel::Aabb;
use cav_core::wind::WindField;

use crate::{
    AIR_DENSITY_KG_M3, AudioError, Directivity, EAR_BANDS, GainLaw, Generator, INFRA_BANDS, MediumClipmap,
    SOUND_SPEED_M_S, SoundSource, SourceAttachment, SourceId, TonePartial, WindNoiseSpec,
    builders::DEFAULT_WIND_REF_POWER_W,
    source::{EAR_BAND_MAX_HZ, EAR_BAND_MIN_HZ},
};

/// Default subcritical circular-cylinder Strouhal number `St` (`0.20`, Williamson 1996 / Roshko 1954).
pub const DEFAULT_AEOLIAN_STROUHAL: f64 = 0.20;

/// Default subcritical circular-cylinder RMS oscillating lift coefficient `C_{L,rms}` (`0.40`,
/// Norberg 2003 / Etkin, Korbacher & Keefe 1957).
pub const DEFAULT_AEOLIAN_CL_RMS: f64 = 0.40;

/// Default spanwise vortex-shedding correlation length in cylinder diameters `l_c / d` (`4.0`,
/// Phillips 1956 / Norberg 2003).
pub const DEFAULT_AEOLIAN_CORRELATION_DIAMETERS: f64 = 4.0;

/// Default leaf/canopy wind-flutter aero-acoustic conversion efficiency `k_leaf` (`2.0e-8`).
pub const DEFAULT_FOLIAGE_EFFICIENCY: f64 = 2.0e-8;

/// Default bluff-body broadband Curle surface-dipole coefficient `C_bluff` (`5.0e-4`).
pub const DEFAULT_BLUFF_BODY_COEFF: f64 = 5.0e-4;

/// Default Proudman / Sarkar–Hussaini isotropic turbulence acoustic power constant `alpha_eps` (`0.1`).
pub const DEFAULT_PROUDMAN_ALPHA_EPSILON: f64 = 0.1;

/// Default Smagorinsky subgrid constant `C_s` (`0.17`) for `MacGrid` subgrid strain-rate closure.
pub const DEFAULT_SMAGORINSKY_CS: f64 = 0.17;

/// ASHRAE specific sound power unit conversion from IP (`cfm`, `in. w.g.`) to SI (`m^3/s`, `Pa`):
/// `10 * lg(2118.8800032893153) - 20 * lg(249.08891) = -14.666024220134588 dB`.
pub const ASHRAE_IP_TO_SI_OFFSET_DB: f64 = -14.666_024_220_134_588;

/// Reference acoustic power `W_0 = 1 pW = 1e-12 W` for decibel sound power `L_W`.
const REF_SOUND_POWER_W: f64 = 1.0e-12;

/// `9 * sqrt(3)` factor appearing in `M_t^5 = (sqrt(3) u' / c_0)^5 = 9 sqrt(3) (u'/c_0)^5`.
const NINE_SQRT_3: f64 = 9.0 * 1.732_050_807_568_877_2;

/// `sqrt(3)` for isotropic turbulent Mach number `M_t = sqrt(3) u' / c_0`.
const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// Converts sound power level `L_W` (`dB re 1 pW`) to acoustic power in watts (`1e-12 * 10^(L_W/10)`).
#[inline]
fn db_lw_to_watts(lw_db: f64) -> f64 {
    if !lw_db.is_finite() {
        return 0.0;
    }
    let arg = (lw_db * 0.1) * LN_10;
    if arg < -700.0 {
        0.0
    } else if arg > 700.0 {
        f64::INFINITY
    } else {
        REF_SOUND_POWER_W * portable_exp(arg)
    }
}

/// Validates `value` is finite and within `[lo, hi]`, returning [`AudioError::InvalidAirMedium`] on
/// failure.
fn check_range(field: &'static str, value: f64, lo: f64, hi: f64) -> Result<(), AudioError> {
    if value.is_finite() && value >= lo && value <= hi {
        Ok(())
    } else {
        Err(AudioError::InvalidAirMedium { field, value })
    }
}

/// Validates that all components of `v` are finite.
fn check_vec3_finite(field: &'static str, v: Vec3) -> Result<(), AudioError> {
    if v.x.is_finite() && v.y.is_finite() && v.z.is_finite() {
        Ok(())
    } else {
        Err(AudioError::InvalidAirMedium { field, value: f64::NAN })
    }
}

/// Builds a silent [`SoundSource`] with `[0.0; EAR_BANDS]`, `[0.0; INFRA_BANDS]`, and
/// [`Generator::Silence`].
fn silent_source(
    id: SourceId,
    attachment: SourceAttachment,
    directivity: Directivity,
    gain_law: GainLaw,
) -> Result<SoundSource, AudioError> {
    SoundSource::try_new(
        id,
        attachment,
        [0.0; EAR_BANDS],
        [0.0; INFRA_BANDS],
        directivity,
        gain_law,
        Generator::Silence,
    )
}

/// Paired control arm switches for Aeolian tone validation (`SA-14`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AeolianControl {
    /// Physical Strouhal frequency `f = St * U_perp / d`, Curle `U_perp^6` power, exact silence at
    /// zero crossflow.
    #[default]
    Physical,
    /// Paired failing control 1a: emits a constant tone (`440 Hz`) independent of flow speed `U`.
    ConstantToneControl,
    /// Paired failing control 1b: leaks a non-zero noise floor (`1e-10 W`) at zero flow.
    ZeroFlowNoiseFloorControl,
    /// Paired failing control 1c: uses `U_perp^4` power scaling instead of `U_perp^6` dipole law.
    WrongSpeedExponentControl,
}

/// Physical parameters for Aeolian vortex-shedding tone synthesis from a cylinder, wire, or strut
/// in crossflow (`docs/research/audio.md` §5.2; Williamson 1996, Curle 1955, Phillips 1956, Etkin
/// et al. 1957).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AeolianSpec {
    /// Cylinder/wire outer diameter `d`, metres (`> 0`).
    pub diameter_m: f64,
    /// Exposed span length `L`, metres (`>= 0`).
    pub span_m: f64,
    /// Local resolved flow velocity vector `u`, `m/s`.
    pub flow_velocity_m_s: Vec3,
    /// Cylinder span axis vector `e` (normalised on evaluation; default `Vec3::Z`).
    pub axis: Vec3,
    /// Dimensionless Strouhal number `St` (`0.20` default for subcritical crossflow).
    pub strouhal: f64,
    /// RMS fluctuating lift coefficient `C_{L,rms}` (`0.40` default).
    pub lift_rms_coeff: f64,
    /// Spanwise vortex-shedding correlation length in diameters `l_c / d` (`4.0` default).
    pub correlation_diameters: f64,
    /// Air mass density `rho_0`, `kg/m^3` (`1.204` default).
    pub air_density_kg_m3: f64,
    /// Sound speed `c_0`, `m/s` (`343.2` default).
    pub sound_speed_m_s: f64,
    /// Initial phase at sample `0`, turns.
    pub phase_turns: f64,
}

impl Default for AeolianSpec {
    fn default() -> Self {
        Self {
            diameter_m: 0.005,
            span_m: 1.0,
            flow_velocity_m_s: Vec3::new(10.0, 0.0, 0.0),
            axis: Vec3::Z,
            strouhal: DEFAULT_AEOLIAN_STROUHAL,
            lift_rms_coeff: DEFAULT_AEOLIAN_CL_RMS,
            correlation_diameters: DEFAULT_AEOLIAN_CORRELATION_DIAMETERS,
            air_density_kg_m3: AIR_DENSITY_KG_M3,
            sound_speed_m_s: SOUND_SPEED_M_S,
            phase_turns: 0.0,
        }
    }
}

impl AeolianSpec {
    /// Convenience constructor for crossflow speed `speed_m_s` perpendicular to a `Z`-aligned
    /// cylinder of diameter `diameter_m` and span `span_m`.
    #[must_use]
    pub fn from_crossflow_speed(speed_m_s: f64, diameter_m: f64, span_m: f64) -> Self {
        Self { diameter_m, span_m, flow_velocity_m_s: Vec3::new(speed_m_s, 0.0, 0.0), ..Self::default() }
    }

    /// Validates all physical parameters against domain bounds.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or out of range.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_range("diameter_m", self.diameter_m, 1.0e-4, 100.0)?;
        check_range("span_m", self.span_m, 0.0, 1.0e4)?;
        check_vec3_finite("flow_velocity_m_s", self.flow_velocity_m_s)?;
        check_range("flow_speed_m_s", self.flow_velocity_m_s.length(), 0.0, 200.0)?;
        check_vec3_finite("axis", self.axis)?;
        let axis_len_sq = self.axis.dot(self.axis);
        if !axis_len_sq.is_finite() || axis_len_sq <= 1.0e-24 {
            return Err(AudioError::InvalidAirMedium { field: "axis", value: axis_len_sq });
        }
        check_range("strouhal", self.strouhal, 0.05, 0.50)?;
        check_range("lift_rms_coeff", self.lift_rms_coeff, 0.01, 2.0)?;
        check_range("correlation_diameters", self.correlation_diameters, 0.5, 100.0)?;
        check_range("air_density_kg_m3", self.air_density_kg_m3, 1.0e-3, 100.0)?;
        check_range("sound_speed_m_s", self.sound_speed_m_s, 50.0, 2_000.0)?;
        check_range("phase_turns", self.phase_turns, -1.0e6, 1.0e6)?;
        Ok(())
    }

    /// Flow velocity component perpendicular to [`Self::axis`], `m/s`.
    #[must_use]
    pub fn crossflow_velocity(&self) -> Vec3 {
        let e = self.axis.normalised();
        if e == Vec3::ZERO {
            self.flow_velocity_m_s
        } else {
            self.flow_velocity_m_s - e * self.flow_velocity_m_s.dot(e)
        }
    }

    /// Crossflow speed `U_perp = ||u - (u . e) e||`, `m/s`.
    #[must_use]
    pub fn crossflow_speed_m_s(&self) -> f64 {
        self.crossflow_velocity().length()
    }

    /// Strouhal vortex-shedding frequency `f = St * U_perp / d`, hertz (`0.0` at zero crossflow).
    #[must_use]
    pub fn shedding_frequency_hz(&self) -> f64 {
        self.shedding_frequency_hz_with_control(AeolianControl::Physical)
    }

    /// Strouhal vortex-shedding frequency under `control`, hertz.
    #[must_use]
    pub fn shedding_frequency_hz_with_control(&self, control: AeolianControl) -> f64 {
        if control == AeolianControl::ConstantToneControl {
            return 440.0;
        }
        let u_perp = self.crossflow_speed_m_s();
        if u_perp <= 0.0 || self.diameter_m <= 0.0 {
            return 0.0;
        }
        self.strouhal * u_perp / self.diameter_m
    }

    /// Curle / Phillips compact dipole acoustic power `W_Aeolian` (`watts`).
    #[must_use]
    pub fn radiated_power_watts(&self) -> f64 {
        self.radiated_power_watts_with_control(AeolianControl::Physical)
    }

    /// Radiated acoustic power under `control`, watts.
    #[must_use]
    pub fn radiated_power_watts_with_control(&self, control: AeolianControl) -> f64 {
        let u_perp = self.crossflow_speed_m_s();
        if u_perp <= 0.0 || self.diameter_m <= 0.0 || self.span_m <= 0.0 {
            return if control == AeolianControl::ZeroFlowNoiseFloorControl { 1.0e-10 } else { 0.0 };
        }
        let l_corr = self.correlation_diameters * self.diameter_m;
        let l_eff_sq = self.span_m * self.span_m.min(l_corr);
        let coeff = (PI * self.strouhal * self.strouhal * self.lift_rms_coeff * self.lift_rms_coeff) / 12.0;
        let c3 = self.sound_speed_m_s * self.sound_speed_m_s * self.sound_speed_m_s;
        let u_pow = match control {
            AeolianControl::WrongSpeedExponentControl => {
                // Wrong U^4 scaling instead of U^6 dipole law (reference speed 10 m/s).
                let u2 = u_perp * u_perp;
                u2 * u2 * 100.0
            }
            _ => {
                let u2 = u_perp * u_perp;
                u2 * u2 * u2
            }
        };
        coeff * (self.air_density_kg_m3 * u_pow / c3) * l_eff_sq
    }

    /// Crossflow fluctuating-lift dipole directivity perpendicular to both `u_perp` and `axis`.
    #[must_use]
    pub fn lift_directivity(&self) -> Directivity {
        let u_hat = self.crossflow_velocity().normalised();
        let e_hat = self.axis.normalised();
        if u_hat == Vec3::ZERO || e_hat == Vec3::ZERO {
            return Directivity::Monopole;
        }
        let lift = u_hat.cross(e_hat).normalised();
        if lift == Vec3::ZERO {
            Directivity::Monopole
        } else {
            Directivity::Dipole { weight: 1.0, axis: lift }
        }
    }
}

/// Paired control arm switches for broadband wind / foliage / bluff-body flow models (`SA-14`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AeroFlowControl {
    /// Physical flow-speed scaling with exact zero-flow silence.
    #[default]
    Physical,
    /// Paired failing control: leaks a non-zero noise floor (`1e-10 W`) at zero flow.
    ZeroFlowNoiseFloorControl,
    /// Paired failing control: constant power independent of flow speed (`U^0`).
    SpeedIndependentControl,
}

/// Physical parameters for broadband foliage / canopy wind-flutter noise (`W ~ rho_0 A_leaf U^3`,
/// `docs/research/audio.md` §5.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoliageWindSpec {
    /// Local mean flow speed `U = ||u||`, `m/s` (`>= 0`).
    pub wind_speed_m_s: f64,
    /// Effective foliage/leaf area `A_leaf`, `m^2` (`>= 0`).
    pub leaf_area_m2: f64,
    /// Aero-acoustic leaf-flutter efficiency `k_leaf`, dimensionless (`2.0e-8` default).
    pub efficiency: f64,
    /// Air mass density `rho_0`, `kg/m^3` (`1.204` default).
    pub air_density_kg_m3: f64,
    /// Deterministic keyed noise seed.
    pub seed: u64,
}

impl Default for FoliageWindSpec {
    fn default() -> Self {
        Self {
            wind_speed_m_s: 8.0,
            leaf_area_m2: 10.0,
            efficiency: DEFAULT_FOLIAGE_EFFICIENCY,
            air_density_kg_m3: AIR_DENSITY_KG_M3,
            seed: 141,
        }
    }
}

impl FoliageWindSpec {
    /// Validates physical bounds before building a source.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or out of range.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_range("wind_speed_m_s", self.wind_speed_m_s, 0.0, 200.0)?;
        check_range("leaf_area_m2", self.leaf_area_m2, 0.0, 1.0e6)?;
        check_range("efficiency", self.efficiency, 0.0, 1.0e-2)?;
        check_range("air_density_kg_m3", self.air_density_kg_m3, 1.0e-3, 100.0)?;
        Ok(())
    }

    /// Radiated broadband foliage acoustic power `W = k_leaf * rho_0 * A_leaf * U^3`, watts.
    #[must_use]
    pub fn radiated_power_watts(&self) -> f64 {
        self.radiated_power_watts_with_control(AeroFlowControl::Physical)
    }

    /// Radiated broadband foliage acoustic power under `control`, watts.
    #[must_use]
    pub fn radiated_power_watts_with_control(&self, control: AeroFlowControl) -> f64 {
        if self.wind_speed_m_s <= 0.0 || self.leaf_area_m2 <= 0.0 || self.efficiency <= 0.0 {
            return if control == AeroFlowControl::ZeroFlowNoiseFloorControl { 1.0e-10 } else { 0.0 };
        }
        let u_cubed = if control == AeroFlowControl::SpeedIndependentControl {
            1_000.0
        } else {
            self.wind_speed_m_s * self.wind_speed_m_s * self.wind_speed_m_s
        };
        self.efficiency * self.air_density_kg_m3 * self.leaf_area_m2 * u_cubed
    }
}

/// Physical parameters for broadband bluff-body turbulent wake / surface-dipole noise
/// (`W = C_bluff * (rho_0 U^6 / c_0^3) * A`, `docs/research/audio.md` §5.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BluffBodyFlowSpec {
    /// Local resolved flow speed `U = ||u||`, `m/s` (`>= 0`).
    pub flow_speed_m_s: f64,
    /// Characteristic obstacle width `D`, metres (`> 0`).
    pub characteristic_width_m: f64,
    /// Frontal projected area `A`, `m^2` (`>= 0`).
    pub frontal_area_m2: f64,
    /// Broadband surface-dipole coefficient `C_bluff` (`5.0e-4` default).
    pub dipole_coeff: f64,
    /// Peak wake Strouhal number `St` (`0.20` default).
    pub strouhal: f64,
    /// Air mass density `rho_0`, `kg/m^3` (`1.204` default).
    pub air_density_kg_m3: f64,
    /// Sound speed `c_0`, `m/s` (`343.2` default).
    pub sound_speed_m_s: f64,
    /// Deterministic keyed noise seed.
    pub seed: u64,
}

impl Default for BluffBodyFlowSpec {
    fn default() -> Self {
        Self {
            flow_speed_m_s: 10.0,
            characteristic_width_m: 0.25,
            frontal_area_m2: 0.25,
            dipole_coeff: DEFAULT_BLUFF_BODY_COEFF,
            strouhal: DEFAULT_AEOLIAN_STROUHAL,
            air_density_kg_m3: AIR_DENSITY_KG_M3,
            sound_speed_m_s: SOUND_SPEED_M_S,
            seed: 142,
        }
    }
}

impl BluffBodyFlowSpec {
    /// Validates physical bounds before building a source.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or out of range.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_range("flow_speed_m_s", self.flow_speed_m_s, 0.0, 200.0)?;
        check_range("characteristic_width_m", self.characteristic_width_m, 1.0e-3, 100.0)?;
        check_range("frontal_area_m2", self.frontal_area_m2, 0.0, 1.0e5)?;
        check_range("dipole_coeff", self.dipole_coeff, 0.0, 1.0)?;
        check_range("strouhal", self.strouhal, 0.05, 0.50)?;
        check_range("air_density_kg_m3", self.air_density_kg_m3, 1.0e-3, 100.0)?;
        check_range("sound_speed_m_s", self.sound_speed_m_s, 50.0, 2_000.0)?;
        Ok(())
    }

    /// Peak broadband wake spectral frequency `f_p = St * U / D`, hertz (`0.0` at zero flow).
    #[must_use]
    pub fn peak_frequency_hz(&self) -> f64 {
        if self.flow_speed_m_s <= 0.0 || self.characteristic_width_m <= 0.0 {
            0.0
        } else {
            self.strouhal * self.flow_speed_m_s / self.characteristic_width_m
        }
    }

    /// Radiated broadband bluff-body dipole acoustic power `W`, watts.
    #[must_use]
    pub fn radiated_power_watts(&self) -> f64 {
        self.radiated_power_watts_with_control(AeroFlowControl::Physical)
    }

    /// Radiated broadband bluff-body dipole acoustic power under `control`, watts.
    #[must_use]
    pub fn radiated_power_watts_with_control(&self, control: AeroFlowControl) -> f64 {
        if self.flow_speed_m_s <= 0.0 || self.frontal_area_m2 <= 0.0 || self.dipole_coeff <= 0.0 {
            return if control == AeroFlowControl::ZeroFlowNoiseFloorControl { 1.0e-10 } else { 0.0 };
        }
        let u_sixth = if control == AeroFlowControl::SpeedIndependentControl {
            1.0e6
        } else {
            let u2 = self.flow_speed_m_s * self.flow_speed_m_s;
            u2 * u2 * u2
        };
        let c3 = self.sound_speed_m_s * self.sound_speed_m_s * self.sound_speed_m_s;
        self.dipole_coeff * (self.air_density_kg_m3 * u_sixth / c3) * self.frontal_area_m2
    }
}

/// ASHRAE fan & vent aerodynamic classification (Graham 1972 / ASHRAE Handbook — HVAC Applications).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FanType {
    /// Centrifugal fan with backward-curved blades (quietest high-efficiency centrifugal, `BFI = 3 dB`).
    #[default]
    CentrifugalBackward,
    /// Centrifugal fan with forward-curved blades (`BFI = 2 dB`).
    CentrifugalForward,
    /// Vane-axial duct fan (`BFI = 6 dB`).
    VaneAxial,
    /// Tube-axial duct fan (`BFI = 7 dB`).
    TubeAxial,
    /// Open propeller fan or ventilation grille (`BFI = 5 dB`).
    PropellerVent,
}

impl FanType {
    /// Published ASHRAE octave-band specific sound power levels `K_{W,IP}` (`63 Hz … 8 000 Hz`,
    /// `dB re 1 pW` at `Q = 1 cfm`, `dP = 1 in. w.g.`).
    #[must_use]
    pub const fn ashrae_kw_ip_bands(self) -> [f64; EAR_BANDS] {
        match self {
            Self::CentrifugalBackward => [35.0, 35.0, 34.0, 32.0, 31.0, 26.0, 22.0, 18.0],
            Self::CentrifugalForward => [40.0, 38.0, 34.0, 30.0, 27.0, 24.0, 21.0, 18.0],
            Self::VaneAxial => [42.0, 39.0, 41.0, 42.0, 40.0, 37.0, 35.0, 33.0],
            Self::TubeAxial => [44.0, 42.0, 43.0, 41.0, 39.0, 36.0, 33.0, 30.0],
            Self::PropellerVent => [51.0, 48.0, 49.0, 47.0, 45.0, 45.0, 43.0, 39.0],
        }
    }

    /// SI octave-band specific sound power levels `K_{W,SI} = K_{W,IP} - 14.66602 dB` (`63 Hz …
    /// 8 000 Hz`, `dB re 1 pW` at `Q = 1 m^3/s`, `dP = 1 Pa`).
    #[must_use]
    pub const fn ashrae_kw_si_bands(self) -> [f64; EAR_BANDS] {
        let ip = self.ashrae_kw_ip_bands();
        [
            ip[0] + ASHRAE_IP_TO_SI_OFFSET_DB,
            ip[1] + ASHRAE_IP_TO_SI_OFFSET_DB,
            ip[2] + ASHRAE_IP_TO_SI_OFFSET_DB,
            ip[3] + ASHRAE_IP_TO_SI_OFFSET_DB,
            ip[4] + ASHRAE_IP_TO_SI_OFFSET_DB,
            ip[5] + ASHRAE_IP_TO_SI_OFFSET_DB,
            ip[6] + ASHRAE_IP_TO_SI_OFFSET_DB,
            ip[7] + ASHRAE_IP_TO_SI_OFFSET_DB,
        ]
    }

    /// ASHRAE Blade Frequency Increment (`BFI`), decibels added in the octave band containing the
    /// blade-passing frequency `f_BPF = B * N / 60`.
    #[must_use]
    pub const fn bfi_db(self) -> f64 {
        match self {
            Self::CentrifugalBackward => 3.0,
            Self::CentrifugalForward => 2.0,
            Self::VaneAxial => 6.0,
            Self::TubeAxial => 7.0,
            Self::PropellerVent => 5.0,
        }
    }
}

/// Paired control arm switches for fan and vent specific sound power (`SA-14`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FanControl {
    /// Physical ASHRAE specific sound power + `f_BPF = B * N / 60` + zero-flow/zero-RPM silence.
    #[default]
    Physical,
    /// Paired failing control 3a: constant power independent of `Q` and `dP`.
    ConstantPowerControl,
    /// Paired failing control 3b: omits `/ 60` in blade-passing frequency (`B * N` instead of `B * N / 60`).
    WrongBpfFormulaControl,
    /// Paired failing control 3c: leaks a non-zero noise floor (`1e-10 W`) at zero flow / zero RPM.
    ZeroFlowNoiseFloorControl,
}

/// Physical parameters for fan and vent noise using ASHRAE specific sound power
/// (`L_W = K_{W,SI} + 10 lg Q + 20 lg dP`) and blade-passing frequency harmonics (`f_BPF = B N / 60`,
/// `docs/research/audio.md` §5.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FanNoiseSpec {
    /// ASHRAE fan / vent family selecting `K_{W,SI}` spectrum and `BFI`.
    pub fan_type: FanType,
    /// Volumetric air flow rate `Q`, `m^3/s` (`>= 0`).
    pub flow_rate_m3_s: f64,
    /// Static / total pressure rise or drop `dP`, `Pa` (`>= 0`).
    pub pressure_rise_pa: f64,
    /// Rotational speed `N`, revolutions per minute (`>= 0`; `0` = stopped -> silence unless
    /// `is_passive_vent == true`).
    pub rpm: f64,
    /// Impeller blade count `B` (`0..=64`; `0` for passive grilles/vents).
    pub blades: u8,
    /// Whether this unit is a passive ventilation grille/louvre driven purely by pressure/flow
    /// rather than a rotating impeller.
    pub is_passive_vent: bool,
    /// Optional overall specific sound power calibration offset `Delta K_W`, `dB` (`0.0` default).
    pub specific_power_offset_db: f64,
    /// Initial phase offset of BPF harmonics at sample `0`, turns.
    pub phase_turns: f64,
    /// Deterministic keyed seed for the broadband component.
    pub seed: u64,
}

impl Default for FanNoiseSpec {
    fn default() -> Self {
        Self {
            fan_type: FanType::VaneAxial,
            flow_rate_m3_s: 1.0,
            pressure_rise_pa: 250.0,
            rpm: 1_800.0,
            blades: 7,
            is_passive_vent: false,
            specific_power_offset_db: 0.0,
            phase_turns: 0.0,
            seed: 143,
        }
    }
}

impl FanNoiseSpec {
    /// Validates physical bounds before building a source.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or out of range.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_range("flow_rate_m3_s", self.flow_rate_m3_s, 0.0, 1.0e5)?;
        check_range("pressure_rise_pa", self.pressure_rise_pa, 0.0, 1.0e6)?;
        check_range("rpm", self.rpm, 0.0, 60_000.0)?;
        if self.blades > 64 {
            return Err(AudioError::InvalidAirMedium { field: "blades", value: f64::from(self.blades) });
        }
        check_range("specific_power_offset_db", self.specific_power_offset_db, -60.0, 60.0)?;
        check_range("phase_turns", self.phase_turns, -1.0e6, 1.0e6)?;
        Ok(())
    }

    /// Whether this fan or vent is actively flowing and rotating (if powered).
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.flow_rate_m3_s > 0.0 && self.pressure_rise_pa > 0.0 && (self.is_passive_vent || self.rpm > 0.0)
    }

    /// Blade-passing frequency `f_BPF = B * N / 60`, hertz (`0.0` when `rpm == 0` or `blades == 0`).
    #[must_use]
    pub fn blade_passing_frequency_hz(&self) -> f64 {
        self.blade_passing_frequency_hz_with_control(FanControl::Physical)
    }

    /// Blade-passing frequency under `control`, hertz (`0.0` when inactive, `is_passive_vent`,
    /// `rpm == 0`, or `blades == 0`).
    #[must_use]
    pub fn blade_passing_frequency_hz_with_control(&self, control: FanControl) -> f64 {
        if !self.is_active() || self.is_passive_vent || self.rpm <= 0.0 || self.blades == 0 {
            return 0.0;
        }
        match control {
            FanControl::WrongBpfFormulaControl => f64::from(self.blades) * self.rpm,
            _ => (f64::from(self.blades) * self.rpm) / 60.0,
        }
    }

    /// Computes `(ear_power_watts, infra_power_watts, partials)` consistently for both
    /// [`Self::total_power_watts_with_control`] and [`SoundSource::from_fan_vent_with_control`],
    /// omitting harmonics at or above [`EAR_BAND_MAX_HZ`].
    fn power_breakdown(
        &self,
        control: FanControl,
    ) -> ([f64; EAR_BANDS], [f64; INFRA_BANDS], Vec<TonePartial>) {
        let broad = self.broadband_ear_power_watts_with_control(control);
        let mut ear_power = broad;
        let mut infra_power = [0.0; INFRA_BANDS];
        let mut partials = Vec::new();
        let f_bpf = self.blade_passing_frequency_hz_with_control(control);
        if !self.is_active() || f_bpf <= 0.0 || f_bpf >= EAR_BAND_MAX_HZ {
            return (ear_power, infra_power, partials);
        }
        let b_bpf = SoundSource::octave_band_for_hz(f_bpf);
        let bfi_mult = db_lw_to_watts(self.fan_type.bfi_db() + 120.0) - 1.0;
        let tonal_total = if bfi_mult > 0.0 { broad[b_bpf] * bfi_mult } else { 0.0 };
        if tonal_total > 0.0 {
            const HARMONIC_WEIGHTS: [f64; 3] = [1.0, 0.25, 0.08];
            const WEIGHT_NORM: f64 = 1.0 + 0.25 + 0.08;
            for (idx, &hw) in HARMONIC_WEIGHTS.iter().enumerate() {
                let fk = ((idx + 1) as f64) * f_bpf;
                let pw = tonal_total * (hw / WEIGHT_NORM);
                if fk < EAR_BAND_MIN_HZ {
                    infra_power[SoundSource::infra_band_for_hz(fk.max(0.125))] += pw;
                } else if fk < EAR_BAND_MAX_HZ {
                    let b = SoundSource::octave_band_for_hz(fk);
                    ear_power[b] += pw;
                    partials.push(TonePartial {
                        frequency_hz: fk,
                        phase_turns: self.phase_turns + 0.11 * (idx as f64),
                        weight: pw,
                    });
                }
            }
        }
        (ear_power, infra_power, partials)
    }

    /// Broadband octave-band acoustic power (`63 Hz … 8 000 Hz`, watts) from
    /// `L_W = K_{W,SI}(b) + Delta K_W + 10 lg Q + 20 lg dP`.
    #[must_use]
    pub fn broadband_ear_power_watts(&self) -> [f64; EAR_BANDS] {
        self.broadband_ear_power_watts_with_control(FanControl::Physical)
    }

    /// Broadband octave-band acoustic power under `control`, watts.
    #[must_use]
    pub fn broadband_ear_power_watts_with_control(&self, control: FanControl) -> [f64; EAR_BANDS] {
        if !self.is_active() {
            return if control == FanControl::ZeroFlowNoiseFloorControl {
                [1.0e-10 / (EAR_BANDS as f64); EAR_BANDS]
            } else {
                [0.0; EAR_BANDS]
            };
        }
        let flow_term_db = if control == FanControl::ConstantPowerControl {
            0.0
        } else {
            10.0 * portable_log10(self.flow_rate_m3_s) + 20.0 * portable_log10(self.pressure_rise_pa)
        };
        let kw = self.fan_type.ashrae_kw_si_bands();
        std::array::from_fn(|b| db_lw_to_watts(kw[b] + self.specific_power_offset_db + flow_term_db))
    }

    /// Total radiated acoustic power (broadband + in-band BPF BFI tonal power), watts.
    #[must_use]
    pub fn total_power_watts(&self) -> f64 {
        self.total_power_watts_with_control(FanControl::Physical)
    }

    /// Total radiated acoustic power under `control`, watts (matches `SoundSource::total_ear_power_watts()
    /// + total_infra_power_watts()` identically across the full `(rpm, blades)` domain).
    #[must_use]
    pub fn total_power_watts_with_control(&self, control: FanControl) -> f64 {
        let (ear_power, infra_power, _) = self.power_breakdown(control);
        let mut total = 0.0;
        for &w in &ear_power {
            total += w;
        }
        for &w in &infra_power {
            total += w;
        }
        total
    }
}

/// Paired control arm switches for Proudman subgrid isotropic turbulence (`SA-14`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProudmanControl {
    /// Physical `P_A = alpha_eps * rho_0 * eps * M_t^5` with exact zero-turbulence silence.
    #[default]
    Physical,
    /// Paired failing control 4a: uses `M_t^3` (`u'^6`) instead of `M_t^5` (`u'^8`).
    WrongMachExponentControl,
    /// Paired failing control 4b: leaks a non-zero noise floor (`1e-10 W`) at zero turbulence.
    ZeroTurbulenceFloorControl,
}

/// Physical parameters for Proudman subgrid isotropic turbulence noise
/// (`P_A = alpha_eps * rho_0 * eps * M_t^5`, `docs/research/audio.md` §5.2; Proudman 1952,
/// Sarkar & Hussaini 1993).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProudmanSpec {
    /// Single-component RMS turbulent velocity `u'`, `m/s` (`>= 0`; `k = 1.5 * u'^2`).
    pub turbulent_velocity_m_s: f64,
    /// Integral / subgrid length scale `L`, metres (`> 0`; used as `eps = u'^3 / L` when
    /// `dissipation_w_kg` is `None`).
    pub length_scale_m: f64,
    /// Optional explicit turbulent dissipation rate `eps`, `m^2/s^3` (`W/kg`).
    pub dissipation_w_kg: Option<f64>,
    /// Active turbulent fluid volume `V`, `m^3` (`>= 0`).
    pub volume_m3: f64,
    /// Proudman / Sarkar–Hussaini coefficient `alpha_eps` (`0.1` default).
    pub alpha_epsilon: f64,
    /// Air mass density `rho_0`, `kg/m^3` (`1.204` default).
    pub air_density_kg_m3: f64,
    /// Sound speed `c_0`, `m/s` (`343.2` default).
    pub sound_speed_m_s: f64,
    /// Deterministic keyed noise seed.
    pub seed: u64,
}

impl Default for ProudmanSpec {
    fn default() -> Self {
        Self {
            turbulent_velocity_m_s: 1.0,
            length_scale_m: 0.5,
            dissipation_w_kg: None,
            volume_m3: 1_000.0,
            alpha_epsilon: DEFAULT_PROUDMAN_ALPHA_EPSILON,
            air_density_kg_m3: AIR_DENSITY_KG_M3,
            sound_speed_m_s: SOUND_SPEED_M_S,
            seed: 144,
        }
    }
}

impl ProudmanSpec {
    /// Validates physical bounds before building a source.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or out of range.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_range("turbulent_velocity_m_s", self.turbulent_velocity_m_s, 0.0, 200.0)?;
        check_range("length_scale_m", self.length_scale_m, 1.0e-5, 1.0e4)?;
        if let Some(eps) = self.dissipation_w_kg {
            check_range("dissipation_w_kg", eps, 0.0, 1.0e12)?;
        }
        check_range("volume_m3", self.volume_m3, 0.0, 1.0e12)?;
        check_range("alpha_epsilon", self.alpha_epsilon, 0.0, 100.0)?;
        check_range("air_density_kg_m3", self.air_density_kg_m3, 1.0e-3, 100.0)?;
        check_range("sound_speed_m_s", self.sound_speed_m_s, 50.0, 2_000.0)?;
        Ok(())
    }

    /// Isotropic turbulent kinetic energy `k = (3 / 2) * u'^2`, `m^2/s^2`.
    #[must_use]
    pub fn turbulent_kinetic_energy(&self) -> f64 {
        1.5 * self.turbulent_velocity_m_s * self.turbulent_velocity_m_s
    }

    /// Turbulent Mach number `M_t = sqrt(2 k) / c_0 = sqrt(3) * u' / c_0`.
    #[must_use]
    pub fn turbulent_mach(&self) -> f64 {
        if self.turbulent_velocity_m_s <= 0.0 || self.sound_speed_m_s <= 0.0 {
            0.0
        } else {
            (SQRT_3 * self.turbulent_velocity_m_s) / self.sound_speed_m_s
        }
    }

    /// Turbulent dissipation rate `eps`, `m^2/s^3` (`u'^3 / L` unless `dissipation_w_kg` is set).
    #[must_use]
    pub fn dissipation_rate(&self) -> f64 {
        if let Some(eps) = self.dissipation_w_kg {
            eps.max(0.0)
        } else {
            let u = self.turbulent_velocity_m_s;
            (u * u * u) / self.length_scale_m
        }
    }

    /// Acoustic power density `P_A = alpha_eps * rho_0 * eps * M_t^5`, `W/m^3`.
    #[must_use]
    pub fn acoustic_power_density_w_m3(&self) -> f64 {
        self.acoustic_power_density_with_control(ProudmanControl::Physical)
    }

    /// Acoustic power density under `control`, `W/m^3`.
    #[must_use]
    pub fn acoustic_power_density_with_control(&self, control: ProudmanControl) -> f64 {
        let eps = self.dissipation_rate();
        let mt = self.turbulent_mach();
        if eps <= 0.0 || mt <= 0.0 || self.alpha_epsilon <= 0.0 {
            return if control == ProudmanControl::ZeroTurbulenceFloorControl { 1.0e-10 } else { 0.0 };
        }
        let mt2 = mt * mt;
        let mt_pow = match control {
            ProudmanControl::WrongMachExponentControl => mt2 * mt,
            _ => mt2 * mt2 * mt,
        };
        self.alpha_epsilon * self.air_density_kg_m3 * eps * mt_pow
    }

    /// Total radiated acoustic power `W = P_A * V`, watts.
    #[must_use]
    pub fn radiated_power_watts(&self) -> f64 {
        self.radiated_power_watts_with_control(ProudmanControl::Physical)
    }

    /// Total radiated acoustic power under `control`, watts.
    #[must_use]
    pub fn radiated_power_watts_with_control(&self, control: ProudmanControl) -> f64 {
        if self.volume_m3 <= 0.0 {
            return if control == ProudmanControl::ZeroTurbulenceFloorControl { 1.0e-10 } else { 0.0 };
        }
        self.acoustic_power_density_with_control(control) * self.volume_m3
    }
}

/// Distributes `total_w` across the 8 audible octave bands centred around `f_peak` with a
/// smooth `-6 dB/octave` roll-off away from the peak band.
fn peaked_broadband_ear_power(f_peak: f64, total_w: f64) -> [f64; EAR_BANDS] {
    if total_w <= 0.0 || !total_w.is_finite() {
        return [0.0; EAR_BANDS];
    }
    let f_ref = f_peak.clamp(40.0, 12_000.0);
    let mut weights = [0.0; EAR_BANDS];
    let mut sum = 0.0;
    for (b, dst) in weights.iter_mut().enumerate() {
        let fc = crate::EAR_BAND_CENTRES_HZ[b];
        let ratio = if fc >= f_ref { fc / f_ref } else { f_ref / fc };
        // Smooth dipole-wake spectral shape: 1 / (1 + (ratio / 1.5)^2).
        let r = ratio / 1.5;
        let w = 1.0 / (1.0 + r * r);
        *dst = w;
        sum += w;
    }
    std::array::from_fn(|b| total_w * (weights[b] / sum))
}

impl SoundSource {
    /// Builds an Aeolian vortex-shedding [`SoundSource`] (`SA-14`, `docs/research/audio.md` §5.2).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` and `[0.0; INFRA_BANDS]` at zero
    /// crossflow (`U_perp == 0`, including still air and purely axial flow).
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter in `spec` is non-finite or out of physical bounds.
    pub fn from_aeolian(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &AeolianSpec,
    ) -> Result<Self, AudioError> {
        Self::from_aeolian_with_control(id, attachment, spec, AeolianControl::Physical)
    }

    /// Builds an Aeolian [`SoundSource`] under `control` (`SA-14` paired failing controls).
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter in `spec` is non-finite or out of physical bounds.
    pub fn from_aeolian_with_control(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &AeolianSpec,
        control: AeolianControl,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        let power_w = spec.radiated_power_watts_with_control(control);
        let freq_hz = spec.shedding_frequency_hz_with_control(control);
        let directivity = spec.lift_directivity();

        if power_w <= 0.0 || (freq_hz <= 0.0 && control != AeolianControl::ZeroFlowNoiseFloorControl) {
            return silent_source(id, attachment, directivity, GainLaw::FreeField);
        }

        if control == AeolianControl::ZeroFlowNoiseFloorControl && spec.crossflow_speed_m_s() <= 0.0 {
            let mut ear = [0.0; EAR_BANDS];
            ear[3] = power_w;
            return Self::try_new(
                id,
                attachment,
                ear,
                [0.0; INFRA_BANDS],
                directivity,
                GainLaw::FreeField,
                Generator::BandNoise { seed: 14 },
            );
        }

        if freq_hz < EAR_BAND_MIN_HZ {
            let mut infra = [0.0; INFRA_BANDS];
            infra[Self::infra_band_for_hz(freq_hz.max(0.125))] = power_w;
            return Self::try_new(
                id,
                attachment,
                [0.0; EAR_BANDS],
                infra,
                directivity,
                GainLaw::FreeField,
                Generator::Silence,
            );
        }

        let mut ear = [0.0; EAR_BANDS];
        ear[Self::octave_band_for_hz(freq_hz)] = power_w;
        Self::try_new(
            id,
            attachment,
            ear,
            [0.0; INFRA_BANDS],
            directivity,
            GainLaw::FreeField,
            Generator::Tone { frequency_hz: freq_hz, phase_turns: spec.phase_turns },
        )
    }

    /// Builds an Aeolian [`SoundSource`] by evaluating a [`WindField`] at `pos` and scene instant
    /// `t`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if evaluated flow speed or `spec` parameters are out of bounds.
    pub fn from_aeolian_in_wind_field(
        id: SourceId,
        attachment: SourceAttachment,
        wind: &dyn WindField,
        pos: Vec3,
        t: Time,
        base: &AeolianSpec,
    ) -> Result<Self, AudioError> {
        let mut spec = *base;
        spec.flow_velocity_m_s = wind.velocity(pos, t);
        Self::from_aeolian(id, attachment, &spec)
    }

    /// Builds an Aeolian [`SoundSource`] by sampling local velocity from an `S8` [`MacGrid`] at
    /// world position `pos`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if sampled flow speed or `spec` parameters are out of bounds.
    pub fn from_aeolian_in_mac_grid<T: FluidScalar>(
        id: SourceId,
        attachment: SourceAttachment,
        grid: &MacGrid<T>,
        pos: Vec3,
        base: &AeolianSpec,
    ) -> Result<Self, AudioError> {
        let mut spec = *base;
        spec.flow_velocity_m_s = grid.sample_velocity_trilinear(pos);
        Self::from_aeolian(id, attachment, &spec)
    }

    /// Builds an Aeolian [`SoundSource`] by sampling local velocity and sound speed from a
    /// [`MediumClipmap`] at world position `pos`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if sampled medium values or `spec` parameters are out of bounds.
    pub fn from_aeolian_in_medium_clipmap(
        id: SourceId,
        attachment: SourceAttachment,
        clipmap: &MediumClipmap,
        pos: Vec3,
        base: &AeolianSpec,
    ) -> Result<Self, AudioError> {
        let sample = clipmap.sample(pos);
        let mut spec = *base;
        spec.flow_velocity_m_s = sample.wind_m_s;
        spec.sound_speed_m_s = sample.sound_speed_m_s;
        Self::from_aeolian(id, attachment, &spec)
    }

    /// Builds a wind-noise [`SoundSource`] by sampling resolved velocity from an `S8` [`MacGrid`]
    /// at world position `pos` (with optional explicit friction velocity `u_star_m_s`).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` when resolved velocity is zero and
    /// `u_star_m_s` is `None` or `0.0`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if sampled velocity or `u_star_m_s` is invalid.
    pub fn from_wind_mac_grid<T: FluidScalar>(
        id: SourceId,
        attachment: SourceAttachment,
        grid: &MacGrid<T>,
        pos: Vec3,
        u_star_m_s: Option<f64>,
        seed: u64,
    ) -> Result<Self, AudioError> {
        let vel = grid.sample_velocity_trilinear(pos);
        let spec = WindNoiseSpec {
            mean_speed_m_s: vel.length(),
            u_star_m_s: u_star_m_s.unwrap_or(0.0),
            reference_power_at_10m_s_w: DEFAULT_WIND_REF_POWER_W,
            seed,
        };
        Self::from_wind_speed(id, attachment, &spec)
    }

    /// Builds a wind-noise [`SoundSource`] by sampling resolved velocity from a [`MediumClipmap`]
    /// at world position `pos`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if sampled velocity or `u_star_m_s` is invalid.
    pub fn from_wind_medium_clipmap(
        id: SourceId,
        attachment: SourceAttachment,
        clipmap: &MediumClipmap,
        pos: Vec3,
        u_star_m_s: Option<f64>,
        seed: u64,
    ) -> Result<Self, AudioError> {
        let vel = clipmap.sample(pos).wind_m_s;
        let spec = WindNoiseSpec {
            mean_speed_m_s: vel.length(),
            u_star_m_s: u_star_m_s.unwrap_or(0.0),
            reference_power_at_10m_s_w: DEFAULT_WIND_REF_POWER_W,
            seed,
        };
        Self::from_wind_speed(id, attachment, &spec)
    }

    /// Builds a broadband foliage / canopy wind-rustle [`SoundSource`] (`W ~ rho_0 A_leaf U^3`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of range.
    pub fn from_foliage_wind(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &FoliageWindSpec,
    ) -> Result<Self, AudioError> {
        Self::from_foliage_wind_with_control(id, attachment, spec, AeroFlowControl::Physical)
    }

    /// Builds a foliage wind-rustle [`SoundSource`] under `control`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of range.
    pub fn from_foliage_wind_with_control(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &FoliageWindSpec,
        control: AeroFlowControl,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        let total_w = spec.radiated_power_watts_with_control(control);
        if total_w <= 0.0 {
            return silent_source(id, attachment, Directivity::Monopole, GainLaw::FreeField);
        }
        // High-frequency leaf-flutter octave spectrum peaking around 1 kHz .. 2 kHz.
        const FOLIAGE_SHAPE: [f64; EAR_BANDS] = [0.03, 0.05, 0.09, 0.14, 0.22, 0.24, 0.15, 0.08];
        let ear_power = std::array::from_fn(|b| total_w * FOLIAGE_SHAPE[b]);
        Self::try_new(
            id,
            attachment,
            ear_power,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::BandNoise { seed: spec.seed },
        )
    }

    /// Builds a foliage wind-rustle [`SoundSource`] driven by a [`WindField`] at `(pos, t)`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if evaluated wind speed or `base` is invalid.
    pub fn from_foliage_in_wind_field(
        id: SourceId,
        attachment: SourceAttachment,
        wind: &dyn WindField,
        pos: Vec3,
        t: Time,
        base: &FoliageWindSpec,
    ) -> Result<Self, AudioError> {
        let mut spec = *base;
        spec.wind_speed_m_s = wind.velocity(pos, t).length();
        Self::from_foliage_wind(id, attachment, &spec)
    }

    /// Builds a foliage wind-rustle [`SoundSource`] driven by an `S8` [`MacGrid`] at `pos`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if sampled flow speed or `base` is invalid.
    pub fn from_foliage_in_mac_grid<T: FluidScalar>(
        id: SourceId,
        attachment: SourceAttachment,
        grid: &MacGrid<T>,
        pos: Vec3,
        base: &FoliageWindSpec,
    ) -> Result<Self, AudioError> {
        let mut spec = *base;
        spec.wind_speed_m_s = grid.sample_velocity_trilinear(pos).length();
        Self::from_foliage_wind(id, attachment, &spec)
    }

    /// Builds a broadband bluff-body wake / surface-dipole [`SoundSource`]
    /// (`W = C_bluff (rho_0 U^6 / c_0^3) A`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of range.
    pub fn from_bluff_body_flow(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &BluffBodyFlowSpec,
    ) -> Result<Self, AudioError> {
        Self::from_bluff_body_flow_with_control(id, attachment, spec, AeroFlowControl::Physical)
    }

    /// Builds a bluff-body wake [`SoundSource`] under `control`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of range.
    pub fn from_bluff_body_flow_with_control(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &BluffBodyFlowSpec,
        control: AeroFlowControl,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        let total_w = spec.radiated_power_watts_with_control(control);
        if total_w <= 0.0 {
            return silent_source(id, attachment, Directivity::Monopole, GainLaw::FreeField);
        }
        let ear_power = peaked_broadband_ear_power(spec.peak_frequency_hz(), total_w);
        Self::try_new(
            id,
            attachment,
            ear_power,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::BandNoise { seed: spec.seed },
        )
    }

    /// Builds a bluff-body wake [`SoundSource`] driven by a [`WindField`] at `(pos, t)`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if evaluated wind speed or `base` is invalid.
    pub fn from_bluff_body_in_wind_field(
        id: SourceId,
        attachment: SourceAttachment,
        wind: &dyn WindField,
        pos: Vec3,
        t: Time,
        base: &BluffBodyFlowSpec,
    ) -> Result<Self, AudioError> {
        let mut spec = *base;
        spec.flow_speed_m_s = wind.velocity(pos, t).length();
        Self::from_bluff_body_flow(id, attachment, &spec)
    }

    /// Builds a bluff-body wake [`SoundSource`] driven by an `S8` [`MacGrid`] at `pos`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if sampled flow speed or `base` is invalid.
    pub fn from_bluff_body_in_mac_grid<T: FluidScalar>(
        id: SourceId,
        attachment: SourceAttachment,
        grid: &MacGrid<T>,
        pos: Vec3,
        base: &BluffBodyFlowSpec,
    ) -> Result<Self, AudioError> {
        let mut spec = *base;
        spec.flow_speed_m_s = grid.sample_velocity_trilinear(pos).length();
        Self::from_bluff_body_flow(id, attachment, &spec)
    }

    /// Builds a fan or vent [`SoundSource`] using the ASHRAE specific sound power law
    /// `L_W = K_{W,SI} + 10 lg Q + 20 lg dP` and blade-passing frequency harmonics
    /// `f_BPF = B * N / 60` (`SA-14`).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` and `[0.0; INFRA_BANDS]` at zero
    /// flow (`Q == 0`), zero pressure (`dP == 0`), or zero RPM (`N == 0` when `!is_passive_vent`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of physical bounds.
    pub fn from_fan_vent(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &FanNoiseSpec,
    ) -> Result<Self, AudioError> {
        Self::from_fan_vent_with_control(id, attachment, spec, FanControl::Physical)
    }

    /// Builds a fan or vent [`SoundSource`] under `control`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of physical bounds.
    pub fn from_fan_vent_with_control(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &FanNoiseSpec,
        control: FanControl,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        let broad = spec.broadband_ear_power_watts_with_control(control);
        let mut broad_sum = 0.0;
        for &w in &broad {
            broad_sum += w;
        }
        if broad_sum <= 0.0 {
            return silent_source(id, attachment, Directivity::Monopole, GainLaw::FreeField);
        }

        let (ear_power, infra_power, partials) = spec.power_breakdown(control);
        let generator = if partials.is_empty() {
            Generator::BandNoise { seed: spec.seed }
        } else {
            Generator::TonePlusBandNoise { partials, noise_power_watts: broad, seed: spec.seed }
        };
        Self::try_new(
            id,
            attachment,
            ear_power,
            infra_power,
            Directivity::Monopole,
            GainLaw::FreeField,
            generator,
        )
    }

    /// Builds a vent or duct-fan [`SoundSource`] by integrating volumetric air flow `Q` and static
    /// pressure drop `dP` across an aperture of `area_m2` centred at `centre` with unit normal
    /// `normal` in an `S8` [`MacGrid`].
    ///
    /// Uses `grid.params.rho0` when converting kinematic pressure `p' / rho0` to `Pa` and computing
    /// `dP_dyn = 0.5 * rho0 * (Q / A)^2 * loss_coeff`. Requires both `centre ± h * normal` probe
    /// points to lie in fluid cells and `dP_static > 1e-9 * max(dP_dyn, 1.0)` before using the
    /// static drop; otherwise falls back to `dP_dyn` (and returns exact silence when `Q == 0`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if aperture geometry or fan parameters are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn from_vent_mac_grid<T: FluidScalar>(
        id: SourceId,
        attachment: SourceAttachment,
        grid: &MacGrid<T>,
        centre: Vec3,
        normal: Vec3,
        area_m2: f64,
        loss_coeff: f64,
        base: &FanNoiseSpec,
    ) -> Result<Self, AudioError> {
        check_vec3_finite("centre", centre)?;
        check_vec3_finite("normal", normal)?;
        check_range("area_m2", area_m2, 0.0, 1.0e5)?;
        check_range("loss_coeff", loss_coeff, 0.0, 100.0)?;
        let n_hat = normal.normalised();
        if area_m2 <= 0.0 || n_hat == Vec3::ZERO {
            let mut spec = *base;
            spec.flow_rate_m3_s = 0.0;
            spec.pressure_rise_pa = 0.0;
            return Self::from_fan_vent(id, attachment, &spec);
        }

        // 5-point aperture stencil (centre + 4 orthogonal points at r = 0.25 * sqrt(area)).
        let ref_v = if n_hat.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let t1 = n_hat.cross(ref_v).normalised();
        let t2 = n_hat.cross(t1).normalised();
        let r = 0.25 * area_m2.sqrt();
        let pts = [centre, centre + t1 * r, centre - t1 * r, centre + t2 * r, centre - t2 * r];
        let mut mean_vn = 0.0;
        for pt in pts {
            mean_vn += grid.sample_velocity_trilinear(pt).dot(n_hat).abs();
        }
        mean_vn *= 0.2;
        let flow_q = mean_vn * area_m2;
        let rho = grid.params.rho0;
        let p_plus = centre + n_hat * grid.dims.h;
        let p_minus = centre - n_hat * grid.dims.h;
        let both_fluid = grid.is_fluid_at(p_plus) && grid.is_fluid_at(p_minus);
        let dp_static = if both_fluid {
            rho * (grid.sample_pressure_trilinear(p_plus) - grid.sample_pressure_trilinear(p_minus)).abs()
        } else {
            0.0
        };
        let dp_dyn = 0.5 * rho * mean_vn * mean_vn * loss_coeff;
        let dp = if flow_q <= 0.0 {
            0.0
        } else if both_fluid && dp_static > 1.0e-9 * dp_dyn.max(1.0) {
            dp_static
        } else {
            dp_dyn
        };

        let mut spec = *base;
        spec.flow_rate_m3_s = flow_q;
        spec.pressure_rise_pa = dp;
        Self::from_fan_vent(id, attachment, &spec)
    }

    /// Builds a Proudman subgrid isotropic turbulence [`SoundSource`]
    /// (`P_A = alpha_eps * rho_0 * eps * M_t^5`, `W = P_A * V`, `SA-14`).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` and `[0.0; INFRA_BANDS]` when
    /// turbulence or volume is zero.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of range.
    pub fn from_proudman_turbulence(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &ProudmanSpec,
    ) -> Result<Self, AudioError> {
        Self::from_proudman_with_control(id, attachment, spec, ProudmanControl::Physical)
    }

    /// Builds a Proudman subgrid turbulence [`SoundSource`] under `control`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of range.
    pub fn from_proudman_with_control(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &ProudmanSpec,
        control: ProudmanControl,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        let total_w = spec.radiated_power_watts_with_control(control);
        if total_w <= 0.0 {
            return silent_source(id, attachment, Directivity::Monopole, GainLaw::FreeField);
        }
        let f_peak = if spec.turbulent_velocity_m_s > 0.0 {
            (spec.turbulent_velocity_m_s / spec.length_scale_m).max(63.0)
        } else {
            250.0
        };
        let ear_power = peaked_broadband_ear_power(f_peak, total_w);
        Self::try_new(
            id,
            attachment,
            ear_power,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::BandNoise { seed: spec.seed },
        )
    }

    /// Integrates Smagorinsky subgrid Proudman turbulence power over all fluid cells of an `S8`
    /// [`MacGrid`] (optionally bounded by `region`), returning `Generator::Silence` (`0.0 W`) when
    /// the flow is quiescent or uniform (`|S| == 0`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if `smagorinsky_cs` or `base` parameters (`alpha_epsilon`,
    /// `sound_speed_m_s`, `air_density_kg_m3`) are invalid.
    pub fn from_proudman_mac_grid<T: FluidScalar>(
        id: SourceId,
        attachment: SourceAttachment,
        grid: &MacGrid<T>,
        region: Option<&Aabb>,
        smagorinsky_cs: f64,
        base: &ProudmanSpec,
    ) -> Result<Self, AudioError> {
        check_range("smagorinsky_cs", smagorinsky_cs, 0.01, 1.0)?;
        check_range("alpha_epsilon", base.alpha_epsilon, 0.0, 100.0)?;
        check_range("air_density_kg_m3", base.air_density_kg_m3, 1.0e-3, 100.0)?;
        check_range("sound_speed_m_s", base.sound_speed_m_s, 50.0, 2_000.0)?;
        let h = grid.dims.h;
        let cell_vol = h * h * h;
        let l_sgs = smagorinsky_cs * h;
        let c5 = {
            let c2 = base.sound_speed_m_s * base.sound_speed_m_s;
            c2 * c2 * base.sound_speed_m_s
        };

        let mut total_w = 0.0;
        let mut weighted_f = 0.0;
        for k in 0..grid.dims.nz {
            for j in 0..grid.dims.ny {
                for i in 0..grid.dims.nx {
                    if grid.mask.solid[grid.dims.cell_idx(i, j, k)] != 0 {
                        continue;
                    }
                    if let Some(aabb) = region {
                        let c = grid.dims.cell_centre(i, j, k);
                        if c.x < aabb.lo.x
                            || c.x > aabb.hi.x
                            || c.y < aabb.lo.y
                            || c.y > aabb.hi.y
                            || c.z < aabb.lo.z
                            || c.z > aabb.hi.z
                        {
                            continue;
                        }
                    }
                    let s_mag = grid.cell_strain_rate_mag(i, j, k);
                    if s_mag <= 0.0 {
                        continue;
                    }
                    let u_prime = l_sgs * s_mag;
                    let u2 = u_prime * u_prime;
                    let u4 = u2 * u2;
                    let u8 = u4 * u4;
                    let pa = (NINE_SQRT_3 * base.alpha_epsilon * base.air_density_kg_m3 * u8) / (c5 * l_sgs);
                    let w_cell = pa * cell_vol;
                    total_w += w_cell;
                    weighted_f += w_cell * (u_prime / l_sgs);
                }
            }
        }

        if total_w <= 0.0 {
            return silent_source(id, attachment, Directivity::Monopole, GainLaw::FreeField);
        }
        let f_peak = (weighted_f / total_w).max(63.0);
        let ear_power = peaked_broadband_ear_power(f_peak, total_w);
        Self::try_new(
            id,
            attachment,
            ear_power,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::BandNoise { seed: base.seed },
        )
    }
}

/// Checks `base^exponent` scaling helper equivalence for Proudman `u'^8 / (c_0^5 L)` validation.
#[must_use]
pub fn proudman_closed_form_power_density_w_m3(
    u_prime_m_s: f64,
    length_scale_m: f64,
    alpha_epsilon: f64,
    air_density_kg_m3: f64,
    sound_speed_m_s: f64,
) -> f64 {
    if !(u_prime_m_s > 0.0 && length_scale_m > 0.0 && alpha_epsilon > 0.0 && sound_speed_m_s > 0.0) {
        return 0.0;
    }
    let u2 = u_prime_m_s * u_prime_m_s;
    let u4 = u2 * u2;
    let u8 = u4 * u4;
    let c2 = sound_speed_m_s * sound_speed_m_s;
    let c5 = c2 * c2 * sound_speed_m_s;
    (NINE_SQRT_3 * alpha_epsilon * air_density_kg_m3 * u8) / (c5 * length_scale_m)
}
