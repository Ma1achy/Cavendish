//! Physical [`SoundSource`] builders with 8-octave-band power spectra (`W`) for contact impacts,
//! footsteps, vehicle engine orders and tyre rolling noise, and wind noise
//! (`TASK-S31-10`, `docs/research/audio.md` §§4.1, 4.4, 5.2, 8).
//!
//! Every builder is a pure function using only `+`, `-`, `*`, `/`, `sqrt`,
//! [`cav_core::trig::sin_turns`], [`cav_core::portable`], [`cav_core::cadence::keyed`], and
//! [`portable_radix2_fft`], guaranteeing bit-for-bit identical output between native and WebAssembly
//! builds (`SA-7`, `SA-20`) and `<= 1 %` band-power consistency (`SA-15a`).

use std::f64::consts::PI;

use cav_core::cadence::keyed;
use cav_core::maths::Vec3;
use cav_core::portable::{exp as portable_exp, ln as portable_ln};
use cav_core::time::Time;
use cav_core::trig::sin_turns;
use cav_core::wind::{AnalyticWind, WindField};

use crate::{
    AcousticMaterial, AudioError, Directivity, EAR_BANDS, GainLaw, Generator, INFRA_BANDS, SAMPLE_RATE,
    SAMPLE_RATE_HZ, SoundSource, SourceAttachment, SourceId, TonePartial,
    hrtf::{PortableComplex, portable_radix2_fft},
    source::{EAR_BAND_MAX_HZ, EAR_BAND_MIN_HZ, measure_octave_band_powers},
};

/// Keyed SplitMix64 stream identifier for modal impact & footstep phase seeding.
const BUILDER_STREAM: u64 = 3110;

/// Free-free Euler–Bernoulli bar eigenvalues `beta_n * L` for modes `n = 1 ..= 4`
/// (`docs/research/audio.md` §8: `beta_1 L = 4.730`). Higher modes follow `(n + 0.5) * pi`.
const FREE_FREE_BETA_L: [f64; 4] =
    [4.730_040_744_862_704, 7.853_204_624_095_838, 10.995_607_838_001_671, 14.137_165_491_257_464];

/// Window length (samples at `48 kHz`, `0.341333 s`) for procedural contact-impact modal transients.
pub const IMPACT_WINDOW_SAMPLES: usize = 16_384;

/// Default CNOSSOS / Sandberg & Ejsmont tyre-rolling speed exponent (`3.5` <-> `35 lg v`, inside
/// `30..40 lg v`; `docs/research/audio.md` §8).
pub const DEFAULT_TYRE_SPEED_EXPONENT: f64 = 3.5;

/// Reference road speed for [`VehicleTyreSpec`], metres per second (`20 m/s` = `72 km/h`).
pub const DEFAULT_TYRE_REF_SPEED_M_S: f64 = 20.0;

/// Reference acoustic power of 4 passenger tyres rolling at `20 m/s` on smooth asphalt, watts.
pub const DEFAULT_TYRE_REF_POWER_W: f64 = 0.04;

/// Reference wind noise acoustic power at `10 m/s` flow speed, watts.
pub const DEFAULT_WIND_REF_POWER_W: f64 = 2.0e-4;

/// Portable `x^p` for positive finite `x` via [`cav_core::portable::ln`] and `exp`.
#[inline]
fn portable_pow(base: f64, exponent: f64) -> f64 {
    if !(base > 0.0 && base.is_finite()) {
        return 0.0;
    }
    if base == 1.0 || exponent == 0.0 {
        return 1.0;
    }
    let arg = exponent * portable_ln(base);
    if arg < -700.0 {
        0.0
    } else if arg > 700.0 {
        f64::INFINITY
    } else {
        portable_exp(arg)
    }
}

/// Validates a finite number within `[lo, hi]`, returning [`AudioError::InvalidAirMedium`] on failure.
fn check_finite_range(field: &'static str, value: f64, lo: f64, hi: f64) -> Result<(), AudioError> {
    if value.is_finite() && value >= lo && value <= hi {
        Ok(())
    } else {
        Err(AudioError::InvalidAirMedium { field, value })
    }
}

/// Physical parameters for synthesising an `S7` contact-impact modal [`SoundSource`]
/// (`docs/research/audio.md` §§4.3c, 8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactImpactSpec {
    /// Normal contact impulse magnitude `J`, newton-seconds (`>= 0`).
    pub impulse_ns: f64,
    /// Relative approach speed before impact `v_in`, `m/s` (`>= 0`).
    pub approach_speed_m_s: f64,
    /// Relative separation speed after impact `v_out`, `m/s` (`>= 0`).
    pub separation_speed_m_s: f64,
    /// Effective reduced mass `m_eff = 1 / (1/m_a + 1/m_b)` of the colliding pair, `kg` (`> 0`).
    pub effective_mass_kg: f64,
    /// Struck body bounding dimensions `[L, W, H]`, metres (each `> 0`).
    pub dimensions_m: [f64; 3],
    /// Material mass density `rho`, `kg/m³` (`> 0`).
    pub density_kg_m3: f64,
    /// Material Young's modulus `E`, pascals (`> 0`).
    pub young_pa: f64,
    /// Internal structural damping loss factor `eta` (`> 0`, `zeta = 0.5 * eta`).
    pub loss_factor: f64,
    /// Acoustic radiation efficiency `eta_rad` in `[0, 0.5]` converting mechanical impact energy
    /// into radiated sound (`E_rad <= E_mech`).
    pub radiation_efficiency: f64,
    /// Audio sample index at which the impact begins.
    pub start_sample: i64,
    /// Deterministic phase seed.
    pub seed: u64,
}

impl Default for ContactImpactSpec {
    fn default() -> Self {
        Self {
            impulse_ns: 2.0,
            approach_speed_m_s: 2.0,
            separation_speed_m_s: 1.0,
            effective_mass_kg: 1.0,
            dimensions_m: [0.6, 0.4, 0.015],
            density_kg_m3: 7_850.0,
            young_pa: 200.0e9,
            loss_factor: 2.0e-4,
            radiation_efficiency: 2.0e-3,
            start_sample: 0,
            seed: 1,
        }
    }
}

impl ContactImpactSpec {
    /// Validates physical bounds before building a source.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or outside domain.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_finite_range("impulse_ns", self.impulse_ns, 0.0, 1.0e12)?;
        check_finite_range("approach_speed_m_s", self.approach_speed_m_s, 0.0, 1.0e6)?;
        check_finite_range("separation_speed_m_s", self.separation_speed_m_s, 0.0, 1.0e6)?;
        check_finite_range("effective_mass_kg", self.effective_mass_kg, 1.0e-9, 1.0e12)?;
        for &dim in &self.dimensions_m {
            check_finite_range("dimensions_m", dim, 1.0e-4, 1.0e4)?;
        }
        check_finite_range("density_kg_m3", self.density_kg_m3, 1.0e-3, 1.0e6)?;
        check_finite_range("young_pa", self.young_pa, 1.0, 1.0e14)?;
        check_finite_range("loss_factor", self.loss_factor, 1.0e-9, 1.0)?;
        check_finite_range("radiation_efficiency", self.radiation_efficiency, 0.0, 0.5)?;
        Ok(())
    }

    /// Mechanical impact energy scale `E_mech <= 0.5 * J^2 / m_eff`, joules.
    #[must_use]
    pub fn mechanical_energy_j(&self) -> f64 {
        if self.impulse_ns <= 0.0 || self.effective_mass_kg <= 0.0 {
            return 0.0;
        }
        let e_bound = 0.5 * (self.impulse_ns * self.impulse_ns) / self.effective_mass_kg;
        let e_diss = if self.approach_speed_m_s > self.separation_speed_m_s {
            0.5 * self.impulse_ns * (self.approach_speed_m_s - self.separation_speed_m_s)
        } else {
            0.05 * e_bound
        };
        e_diss.max(0.05 * e_bound).min(e_bound)
    }

    /// Total radiated acoustic energy `E_rad = radiation_efficiency * E_mech <= E_mech`, joules.
    #[must_use]
    pub fn radiated_acoustic_energy_j(&self) -> f64 {
        self.radiation_efficiency.clamp(0.0, 0.5) * self.mechanical_energy_j()
    }

    /// Free-free Euler–Bernoulli bar bending mode frequencies (`docs/research/audio.md` §8) along
    /// the longest bounding span `L` and secondary span `W`, hertz.
    #[must_use]
    pub fn modal_frequencies_hz(&self) -> Vec<f64> {
        let mut dims = self.dimensions_m;
        // Sort descending: dims[0] = L, dims[1] = W, dims[2] = H.
        if dims[0] < dims[1] {
            dims.swap(0, 1);
        }
        if dims[1] < dims[2] {
            dims.swap(1, 2);
        }
        if dims[0] < dims[1] {
            dims.swap(0, 1);
        }
        let len_l = dims[0].max(1.0e-4);
        let width_w = dims[1].max(1.0e-4);
        let thick_h = dims[2].max(1.0e-4);
        let c_long = (self.young_pa / self.density_kg_m3).sqrt();
        let r_gyr_h = thick_h / 12.0_f64.sqrt();
        let r_gyr_w = width_w / 12.0_f64.sqrt();

        let mut freqs = Vec::with_capacity(14);
        for n in 0..8usize {
            let beta_l = FREE_FREE_BETA_L.get(n).copied().unwrap_or(((n as f64) + 1.5) * PI);
            let f_l = ((beta_l * beta_l) / (2.0 * PI)) * c_long * r_gyr_h / (len_l * len_l);
            freqs.push(f_l);
            if n < 6 {
                let f_w = ((beta_l * beta_l) / (2.0 * PI)) * c_long * r_gyr_w / (width_w * width_w);
                freqs.push(f_w);
            }
        }
        freqs
    }
}

/// Physical parameters for procedural footstep synthesis (`docs/research/audio.md` §8) from
/// walker gait cadence and ground surface [`AcousticMaterial`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootstepSpec {
    /// Walk step cadence, hertz (`0.0` = still -> exact silence).
    pub step_frequency_hz: f64,
    /// Stride (single-step) length, metres (`0.0` -> silence).
    pub stride_m: f64,
    /// Walker mass, kilograms (`> 0`).
    pub walker_mass_kg: f64,
    /// Ground surface acoustic material controlling brightness, ringing and damping.
    pub surface: AcousticMaterial,
    /// Audio sample index of the first step.
    pub start_sample: i64,
    /// Whether the single-step waveform loops at the exact `step_frequency_hz` cadence.
    pub looping: bool,
    /// Deterministic noise seed for the scuff component.
    pub seed: u64,
}

impl Default for FootstepSpec {
    fn default() -> Self {
        Self {
            step_frequency_hz: 2.0,
            stride_m: 0.75,
            walker_mass_kg: 75.0,
            surface: AcousticMaterial::try_new(
                2_400.0,
                Some(30.0e9),
                Some(0.20),
                [0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.03, 0.03],
                0.05,
                0.015,
                60.0,
            )
            .expect("default concrete footstep surface is valid"),
            start_sample: 0,
            looping: true,
            seed: 2,
        }
    }
}

impl FootstepSpec {
    /// Validates physical bounds before building a source.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or outside domain.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_finite_range("step_frequency_hz", self.step_frequency_hz, 0.0, 20.0)?;
        check_finite_range("stride_m", self.stride_m, 0.0, 10.0)?;
        check_finite_range("walker_mass_kg", self.walker_mass_kg, 0.0, 1.0e5)?;
        Ok(())
    }

    /// Walk speed `step_frequency_hz * stride_m`, `m/s`.
    #[must_use]
    pub fn walk_speed_m_s(&self) -> f64 {
        self.step_frequency_hz * self.stride_m
    }

    /// Single-step period in `48 000 Hz` samples (`0` when stationary).
    #[must_use]
    pub fn step_period_samples(&self) -> usize {
        if self.step_frequency_hz <= 0.0 {
            return 0;
        }
        let raw = (SAMPLE_RATE / self.step_frequency_hz) + 0.5;
        (raw as usize).clamp(2_400, 192_000)
    }
}

/// Physical parameters for vehicle engine harmonic-order synthesis (`docs/research/audio.md` §8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleEngineSpec {
    /// Engine crankshaft speed, revolutions per minute (`0.0` = off -> exact silence).
    pub rpm: f64,
    /// Cylinder count (`1..=16`, e.g. `4`).
    pub cylinders: u8,
    /// `true` for four-stroke (`f_fire = rpm/60 * cylinders/2`), `false` for two-stroke.
    pub four_stroke: bool,
    /// Normalised engine torque/throttle load in `[0.0, 1.0]`.
    pub load: f64,
    /// Rated full-load acoustic power at `3 000 rpm`, watts.
    pub rated_acoustic_power_w: f64,
    /// Whether this powertrain is electric (shifts harmonic balance to higher motor orders).
    pub is_electric: bool,
    /// Initial phase offset at sample `0`, turns.
    pub phase_turns: f64,
}

impl Default for VehicleEngineSpec {
    fn default() -> Self {
        Self {
            rpm: 2_400.0,
            cylinders: 4,
            four_stroke: true,
            load: 0.5,
            rated_acoustic_power_w: 0.05,
            is_electric: false,
            phase_turns: 0.0,
        }
    }
}

impl VehicleEngineSpec {
    /// Validates physical bounds before building a source.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or outside domain.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_finite_range("rpm", self.rpm, 0.0, 30_000.0)?;
        if self.cylinders == 0 || self.cylinders > 16 {
            return Err(AudioError::InvalidAirMedium {
                field: "cylinders",
                value: f64::from(self.cylinders),
            });
        }
        check_finite_range("load", self.load, 0.0, 1.0)?;
        check_finite_range("rated_acoustic_power_w", self.rated_acoustic_power_w, 0.0, 1.0e6)?;
        check_finite_range("phase_turns", self.phase_turns, -1.0e6, 1.0e6)?;
        Ok(())
    }

    /// Primary cylinder firing frequency `f_fire = (rpm / 60) * (cylinders / 2)` for four-stroke
    /// (`* cylinders` for two-stroke), hertz (`docs/research/audio.md` §8).
    #[must_use]
    pub fn firing_frequency_hz(&self) -> f64 {
        if self.rpm <= 0.0 || self.cylinders == 0 {
            return 0.0;
        }
        let stroke_div = if self.four_stroke { 2.0 } else { 1.0 };
        (self.rpm / 60.0) * f64::from(self.cylinders) / stroke_div
    }

    /// Paired failing control for four-stroke firing frequency: omits the `/ 2` stroke factor,
    /// returning `2x` the true firing frequency.
    #[must_use]
    pub fn firing_frequency_missing_half_control_hz(&self) -> f64 {
        if self.rpm <= 0.0 || self.cylinders == 0 {
            return 0.0;
        }
        (self.rpm / 60.0) * f64::from(self.cylinders)
    }
}

/// Physical parameters for broadband vehicle tyre rolling and cornering-scrub noise synthesis
/// (`docs/research/audio.md` §8, `TASK-S6-24` `psi_dot * d`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleTyreSpec {
    /// Vehicle longitudinal road speed `v`, `m/s` (`>= 0`).
    pub speed_m_s: f64,
    /// Lateral / twin-tyre scrub speed `|psi_dot * d|` (`WheelState::slip_per_speed * v`), `m/s` (`>= 0`).
    pub scrub_speed_m_s: f64,
    /// Active wheel count (`1..=32`, e.g. `4`).
    pub wheel_count: u8,
    /// Reference acoustic power of 4 tyres rolling at `20 m/s`, watts.
    pub reference_power_w: f64,
    /// Dimensionless road macrotexture multiplier (`1.0` = smooth asphalt, in `[0.2, 3.0]`).
    pub road_texture: f64,
    /// Speed-law exponent (`3.5` = `35 lg v`, inside CNOSSOS / Sandberg & Ejsmont `30..40 lg v`).
    pub speed_exponent: f64,
    /// Deterministic noise seed.
    pub seed: u64,
}

impl Default for VehicleTyreSpec {
    fn default() -> Self {
        Self {
            speed_m_s: 20.0,
            scrub_speed_m_s: 0.0,
            wheel_count: 4,
            reference_power_w: DEFAULT_TYRE_REF_POWER_W,
            road_texture: 1.0,
            speed_exponent: DEFAULT_TYRE_SPEED_EXPONENT,
            seed: 3,
        }
    }
}

impl VehicleTyreSpec {
    /// Validates physical bounds before building a source.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or outside domain.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_finite_range("speed_m_s", self.speed_m_s, 0.0, 200.0)?;
        check_finite_range("scrub_speed_m_s", self.scrub_speed_m_s, 0.0, 200.0)?;
        if self.wheel_count == 0 || self.wheel_count > 32 {
            return Err(AudioError::InvalidAirMedium {
                field: "wheel_count",
                value: f64::from(self.wheel_count),
            });
        }
        check_finite_range("reference_power_w", self.reference_power_w, 0.0, 1.0e6)?;
        check_finite_range("road_texture", self.road_texture, 0.1, 10.0)?;
        check_finite_range("speed_exponent", self.speed_exponent, 0.0, 6.0)?;
        Ok(())
    }

    /// Total radiated tyre acoustic power (rolling + cornering scrub), watts.
    #[must_use]
    pub fn total_power_watts(&self) -> f64 {
        let wheels = f64::from(self.wheel_count) / 4.0;
        let roll = if self.speed_m_s > 0.0 {
            self.reference_power_w
                * wheels
                * self.road_texture
                * portable_pow(self.speed_m_s / DEFAULT_TYRE_REF_SPEED_M_S, self.speed_exponent)
        } else {
            0.0
        };
        let scrub = if self.scrub_speed_m_s > 0.0 {
            let s = self.scrub_speed_m_s / 2.0;
            self.reference_power_w * wheels * 0.6 * s * s
        } else {
            0.0
        };
        roll + scrub
    }
}

/// Physical parameters for local turbulent boundary-layer wind noise synthesis
/// (`docs/research/audio.md` §5.2, §8; `cav-core::wind::WindField`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindNoiseSpec {
    /// Local mean wind speed `|U|`, `m/s` (`>= 0`).
    pub mean_speed_m_s: f64,
    /// Atmospheric surface-layer friction velocity `u_*`, `m/s` (`>= 0`).
    pub u_star_m_s: f64,
    /// Reference audible wind-noise acoustic power at `10 m/s` effective flow speed, watts.
    pub reference_power_at_10m_s_w: f64,
    /// Deterministic noise seed.
    pub seed: u64,
}

impl Default for WindNoiseSpec {
    fn default() -> Self {
        Self {
            mean_speed_m_s: 8.0,
            u_star_m_s: 0.5,
            reference_power_at_10m_s_w: DEFAULT_WIND_REF_POWER_W,
            seed: 4,
        }
    }
}

impl WindNoiseSpec {
    /// Validates physical bounds before building a source.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] if any field is non-finite or outside domain.
    pub fn validate(&self) -> Result<(), AudioError> {
        check_finite_range("mean_speed_m_s", self.mean_speed_m_s, 0.0, 200.0)?;
        check_finite_range("u_star_m_s", self.u_star_m_s, 0.0, 100.0)?;
        check_finite_range("reference_power_at_10m_s_w", self.reference_power_at_10m_s_w, 0.0, 1.0e6)?;
        Ok(())
    }
}

impl SoundSource {
    /// Builds a physical modal impact [`SoundSource`] from an `S7` contact event
    /// ([`ContactImpactSpec`]; `docs/research/audio.md` §§4.3c, 8).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` when `impulse_ns == 0` or
    /// `radiation_efficiency == 0`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of physical range.
    pub fn from_contact_impact(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &ContactImpactSpec,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        let e_rad = spec.radiated_acoustic_energy_j();
        if e_rad <= 0.0 {
            return Self::try_new(
                id,
                attachment,
                [0.0; EAR_BANDS],
                [0.0; INFRA_BANDS],
                Directivity::Monopole,
                GainLaw::FreeField,
                Generator::Silence,
            );
        }

        let n = IMPACT_WINDOW_SAMPLES;
        let window_s = (n as f64) / SAMPLE_RATE;
        let total_power_w = e_rad / window_s;

        let zeta = (0.5 * spec.loss_factor).clamp(1.0e-5, 0.45);
        let freqs = spec.modal_frequencies_hz();
        let mut infra_power = [0.0; INFRA_BANDS];
        let mut active_modes = Vec::new();
        for (mode_idx, &f_n) in freqs.iter().enumerate() {
            if f_n < EAR_BAND_MIN_HZ {
                let ib = Self::infra_band_for_hz(f_n.max(0.125));
                infra_power[ib] += total_power_w * (0.08 / ((mode_idx + 1) as f64));
            } else if f_n < EAR_BAND_MAX_HZ {
                let weight = 1.0 / ((mode_idx + 1) as f64);
                active_modes.push((f_n, weight, mode_idx as u64));
            }
        }
        // If every bar bending mode sits above Nyquist or below 44.5 Hz, seed two Hertzian contact
        // thud resonances in the 63 Hz / 125 Hz bands so the mechanical impulse still radiates
        // audibly while keeping `E_rad <= E_mech`.
        if active_modes.is_empty() {
            active_modes.push((80.0, 0.65, 100));
            active_modes.push((160.0, 0.35, 101));
        }

        let mut samples = vec![0.0; n];
        for (f_n, weight, m_idx) in active_modes {
            let phase =
                ((keyed(spec.seed, BUILDER_STREAM, id.0, m_idx) >> 11) as f64) / ((1u64 << 53) as f64);
            let decay_rate = zeta * 2.0 * PI * f_n;
            let amp = weight.sqrt();
            for (k, dst) in samples.iter_mut().enumerate() {
                let t = (k as f64) / SAMPLE_RATE;
                let arg = -decay_rate * t;
                if arg > -40.0 {
                    *dst += amp * portable_exp(arg) * sin_turns(f_n * t + phase);
                }
            }
        }

        // Project strictly into the 8 audible octave bands [44.55 Hz, 11 313.7 Hz) so Parseval
        // band powers match `ear_power_watts` to machine precision (`SA-15a`).
        let ear_power = bandlimit_and_measure_ear_powers(&mut samples, total_power_w);
        Self::try_new(
            id,
            attachment,
            ear_power,
            infra_power,
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::Sample { samples, start_sample: spec.start_sample, looping: false },
        )
    }

    /// Builds a physical walker footstep [`SoundSource`] driven by gait cadence and ground surface
    /// [`AcousticMaterial`] ([`FootstepSpec`]; `docs/research/audio.md` §8).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` when `step_frequency_hz == 0`,
    /// `stride_m == 0`, or `walker_mass_kg == 0`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of physical range.
    pub fn from_footstep(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &FootstepSpec,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        let period = spec.step_period_samples();
        if period == 0 || spec.stride_m <= 0.0 || spec.walker_mass_kg <= 0.0 {
            return Self::try_new(
                id,
                attachment,
                [0.0; EAR_BANDS],
                [0.0; INFRA_BANDS],
                Directivity::Monopole,
                GainLaw::GroundPlane,
                Generator::Silence,
            );
        }

        let v_walk = spec.walk_speed_m_s();
        let m_foot = (0.12 * spec.walker_mass_kg).clamp(0.5, 25.0);
        let v_heel = (0.30 * v_walk + 0.35).clamp(0.1, 5.0);
        let e_heel = 0.5 * m_foot * v_heel * v_heel;

        // Hard, elastic, low-absorption surfaces couple more energy into radiated sound than soft
        // high-absorption soil.
        let abs = spec.surface.absorption();
        let mut mean_refl = 0.0;
        for &a in abs {
            mean_refl += 1.0 - a;
        }
        mean_refl /= EAR_BANDS as f64;
        let stiffness_norm = match spec.surface.young_pa() {
            Some(e) => (portable_ln((e / 1.0e7).max(1.0)) / 10.0).clamp(0.25, 1.5),
            None => 0.20,
        };
        let eff = (1.5e-4 * mean_refl * stiffness_norm).clamp(1.0e-5, 3.0e-3);
        let e_rad = eff * e_heel;
        let step_s = (period as f64) / SAMPLE_RATE;
        let total_power_w = e_rad / step_s;

        // Synthesise a grounded modal + scuff transient inside the first `<= 8 192` samples so it
        // decays cleanly before the next step boundary.
        let n_trans = period.min(8_192);
        let zeta = (0.5 * spec.surface.loss_factor() + 0.03 * (1.0 - mean_refl)).clamp(0.01, 0.45);
        let f_fund = (75.0 + 110.0 * stiffness_norm).clamp(60.0, 280.0);
        let mut samples = vec![0.0; period];
        let mut mode_freqs = [0.0; EAR_BANDS];
        for (b, dst) in mode_freqs.iter_mut().enumerate() {
            let (flo, fhi) = Self::octave_band_bounds(b);
            let mult = 1.0 + 0.5 * (b as f64);
            *dst = (f_fund * mult).clamp(flo * 1.08, fhi * 0.92);
        }

        let mut scuff_freqs = [(0.0_f64, 0.0_f64); EAR_BANDS * 2];
        for (b, slot) in scuff_freqs.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (flo, fhi) = Self::octave_band_bounds(b);
            let w0 = keyed(spec.seed, BUILDER_STREAM ^ 0xF007, id.0, (b * 2) as u64);
            let w1 = keyed(spec.seed, BUILDER_STREAM ^ 0xF007, id.0, (b * 2 + 1) as u64);
            let p0 = ((w0 >> 11) as f64) / ((1u64 << 53) as f64);
            let p1 = ((w1 >> 11) as f64) / ((1u64 << 53) as f64);
            slot[0] = (flo * (1.08 + 0.15 * p0), p0);
            slot[1] = (fhi * (0.78 + 0.14 * p1), p1);
        }

        let onset = 256usize.min(n_trans / 4);
        for (k, dst) in samples.iter_mut().enumerate().take(n_trans).skip(onset) {
            let t = ((k - onset) as f64) / SAMPLE_RATE;
            let attack =
                if t < 0.006 { 0.5 * (1.0 - cav_core::trig::cos_turns(0.5 * t / 0.006)) } else { 1.0 };
            let env = attack * portable_exp(-(28.0 + 60.0 * zeta) * t);
            let mut val = 0.0;
            for (b, &f_b) in mode_freqs.iter().enumerate() {
                let refl_b = (1.0 - abs[b]).clamp(0.05, 1.0);
                let bright = if b <= 2 { 1.0 } else { 0.45 * stiffness_norm };
                let amp_b = (refl_b * bright).sqrt();
                let mode_decay = portable_exp(-zeta * 2.0 * PI * f_b * t);
                val += amp_b * mode_decay * sin_turns(f_b * t);
            }
            let mut scuff = 0.0;
            for (b, pair) in scuff_freqs.as_chunks::<2>().0.iter().enumerate() {
                let refl_b = (1.0 - abs[b]).clamp(0.05, 1.0).sqrt();
                scuff +=
                    refl_b * (sin_turns(pair[0].0 * t + pair[0].1) + sin_turns(pair[1].0 * t + pair[1].1));
            }
            let scuff_env = attack * portable_exp(-100.0 * t);
            *dst = env * (0.75 * val + 0.12 * spec.surface.scattering() * scuff_env * scuff);
        }

        let fft_len = period.next_power_of_two();
        samples.resize(fft_len, 0.0);
        let _ = bandlimit_and_measure_ear_powers(&mut samples, total_power_w);
        samples.truncate(period);
        let taper = 128usize.min(period / 4);
        for i in 0..taper {
            let w = 0.5 * (1.0 - cav_core::trig::cos_turns(0.5 * (i as f64) / (taper as f64)));
            samples[i] *= w;
            samples[period - 1 - i] *= w;
        }

        let meas = measure_octave_band_powers(&samples, SAMPLE_RATE_HZ, false);
        let mut meas_sum = 0.0;
        for &m in &meas {
            meas_sum += m;
        }
        let ear_power = if meas_sum > 0.0 {
            std::array::from_fn(|b| total_power_w * (meas[b] / meas_sum))
        } else {
            [0.0; EAR_BANDS]
        };

        // Low-frequency footfall thud energy into 8 / 16 / 32 Hz physics band (`audio.md` §4.3b).
        let mut infra_power = [0.0; INFRA_BANDS];
        infra_power[6] = 0.05 * total_power_w; // 8 Hz

        Self::try_new(
            id,
            attachment,
            ear_power,
            infra_power,
            Directivity::Monopole,
            GainLaw::GroundPlane,
            Generator::Sample { samples, start_sample: spec.start_sample, looping: spec.looping },
        )
    }

    /// Builds a vehicle engine harmonic-order [`SoundSource`] ([`VehicleEngineSpec`];
    /// `docs/research/audio.md` §8).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` when `rpm == 0` or
    /// `rated_acoustic_power_w == 0`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of physical range.
    pub fn from_vehicle_engine(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &VehicleEngineSpec,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        let f_fire = spec.firing_frequency_hz();
        if f_fire <= 0.0 || spec.rated_acoustic_power_w <= 0.0 {
            return Self::try_new(
                id,
                attachment,
                [0.0; EAR_BANDS],
                [0.0; INFRA_BANDS],
                Directivity::Monopole,
                GainLaw::FreeField,
                Generator::Silence,
            );
        }

        let rpm_ratio = (spec.rpm / 3_000.0).clamp(0.1, 4.0);
        let load_factor = 0.15 + 0.85 * spec.load;
        let base_power = spec.rated_acoustic_power_w * load_factor * (0.20 + 0.80 * rpm_ratio * rpm_ratio);

        let mut partials = Vec::new();
        let mut infra_power = [0.0; INFRA_BANDS];
        let mut weight_sum = 0.0;

        for order in 1..=12usize {
            let f_k = (order as f64) * f_fire * if spec.is_electric { 4.0 } else { 1.0 };
            let raw_w = if spec.is_electric {
                1.0 / ((order as f64) * (order as f64))
            } else {
                // Exhaust/intake pulse train envelope: strong firing fundamental + 2nd/3rd orders.
                1.0 / portable_pow(order as f64, 1.45)
            };
            if f_k < EAR_BAND_MIN_HZ {
                let ib = Self::infra_band_for_hz(f_k.max(0.125));
                infra_power[ib] += base_power * 0.25 * raw_w;
            } else if f_k < EAR_BAND_MAX_HZ {
                let p_phase = spec.phase_turns + 0.07 * (order as f64);
                partials.push(TonePartial { frequency_hz: f_k, phase_turns: p_phase, weight: raw_w });
                weight_sum += raw_w;
            }
        }

        if partials.is_empty() || weight_sum <= 0.0 {
            return Self::try_new(
                id,
                attachment,
                [0.0; EAR_BANDS],
                infra_power,
                Directivity::Monopole,
                GainLaw::FreeField,
                Generator::Silence,
            );
        }

        let mut ear_power = [0.0; EAR_BANDS];
        for p in &partials {
            let b = Self::octave_band_for_hz(p.frequency_hz);
            ear_power[b] += base_power * (p.weight / weight_sum);
        }

        Self::try_new(
            id,
            attachment,
            ear_power,
            infra_power,
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::MultiTone { partials },
        )
    }

    /// Builds a broadband vehicle tyre-rolling and cornering-scrub [`SoundSource`]
    /// ([`VehicleTyreSpec`]; `docs/research/audio.md` §8, `TASK-S6-24` `psi_dot * d`).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` when `speed_m_s == 0` and
    /// `scrub_speed_m_s == 0`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of physical range.
    pub fn from_vehicle_tyres(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &VehicleTyreSpec,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        let wheels = f64::from(spec.wheel_count) / 4.0;
        let roll_w = if spec.speed_m_s > 0.0 {
            spec.reference_power_w
                * wheels
                * spec.road_texture
                * portable_pow(spec.speed_m_s / DEFAULT_TYRE_REF_SPEED_M_S, spec.speed_exponent)
        } else {
            0.0
        };
        let scrub_w = if spec.scrub_speed_m_s > 0.0 {
            let s = spec.scrub_speed_m_s / 2.0;
            spec.reference_power_w * wheels * 0.6 * s * s
        } else {
            0.0
        };
        if roll_w + scrub_w <= 0.0 {
            return Self::try_new(
                id,
                attachment,
                [0.0; EAR_BANDS],
                [0.0; INFRA_BANDS],
                Directivity::Monopole,
                GainLaw::GroundPlane,
                Generator::Silence,
            );
        }

        // Standard CNOSSOS / Sandberg & Ejsmont tyre-road spectrum peaking around 500 Hz .. 2 kHz,
        // plus higher-frequency 1 .. 4 kHz weighting for lateral scrub (`psi_dot * d`).
        const ROLL_SHAPE: [f64; EAR_BANDS] = [0.04, 0.07, 0.12, 0.18, 0.28, 0.19, 0.08, 0.04];
        const SCRUB_SHAPE: [f64; EAR_BANDS] = [0.01, 0.02, 0.05, 0.10, 0.24, 0.30, 0.20, 0.08];
        let ear_power = std::array::from_fn(|b| roll_w * ROLL_SHAPE[b] + scrub_w * SCRUB_SHAPE[b]);

        Self::try_new(
            id,
            attachment,
            ear_power,
            [0.0; INFRA_BANDS],
            Directivity::Monopole,
            GainLaw::GroundPlane,
            Generator::BandNoise { seed: spec.seed },
        )
    }

    /// Builds a turbulent wind-noise [`SoundSource`] from explicit [`WindNoiseSpec`]
    /// (`docs/research/audio.md` §§5.2, 8).
    ///
    /// Returns [`Generator::Silence`] with `[0.0; EAR_BANDS]` and `[0.0; INFRA_BANDS]` when
    /// `mean_speed_m_s == 0` and `u_star_m_s == 0` (`exact silence`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite or out of physical range.
    pub fn from_wind_speed(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &WindNoiseSpec,
    ) -> Result<Self, AudioError> {
        spec.validate()?;
        if (spec.mean_speed_m_s <= 0.0 && spec.u_star_m_s <= 0.0) || spec.reference_power_at_10m_s_w <= 0.0 {
            return Self::try_new(
                id,
                attachment,
                [0.0; EAR_BANDS],
                [0.0; INFRA_BANDS],
                Directivity::Monopole,
                GainLaw::FreeField,
                Generator::Silence,
            );
        }

        // Effective turbulent flow speed combining mean flow and Kaimal friction velocity scale.
        let gust_rms = 2.185 * spec.u_star_m_s;
        let u_eff = (spec.mean_speed_m_s * spec.mean_speed_m_s + gust_rms * gust_rms).sqrt();
        let turb_factor = 0.5 + 0.5 * (spec.u_star_m_s / 0.5).clamp(0.0, 4.0);
        let total_ear_w = spec.reference_power_at_10m_s_w * portable_pow(u_eff / 10.0, 3.5) * turb_factor;

        // Boundary-layer 1/f-like spectrum peaking at low audible frequencies and rolling off ~-6 dB/oct.
        const WIND_SHAPE: [f64; EAR_BANDS] = [0.34, 0.24, 0.16, 0.10, 0.07, 0.045, 0.028, 0.017];
        let ear_power = std::array::from_fn(|b| total_ear_w * WIND_SHAPE[b]);

        let mut infra_power = [0.0; INFRA_BANDS];
        if spec.u_star_m_s > 0.0 {
            let infra_scale = 0.25 * total_ear_w * (spec.u_star_m_s / 0.5).clamp(0.0, 4.0);
            infra_power[6] = 0.30 * infra_scale; // 8 Hz
            infra_power[7] = 0.40 * infra_scale; // 16 Hz
            infra_power[8] = 0.30 * infra_scale; // 32 Hz
        }

        Self::try_new(
            id,
            attachment,
            ear_power,
            infra_power,
            Directivity::Monopole,
            GainLaw::FreeField,
            Generator::BandNoise { seed: spec.seed },
        )
    }

    /// Builds a wind-noise [`SoundSource`] driven directly by a [`cav_core::wind::WindField`]
    /// evaluated at world position `pos` and scene instant `t` (`docs/research/audio.md` §5.2).
    ///
    /// # Errors
    /// Returns [`AudioError`] if evaluated wind speeds or `u_star_m_s` are non-finite or out of range.
    pub fn from_wind_field(
        id: SourceId,
        attachment: SourceAttachment,
        wind: &dyn WindField,
        pos: Vec3,
        t: Time,
        u_star_m_s: Option<f64>,
        seed: u64,
    ) -> Result<Self, AudioError> {
        let vel = wind.velocity(pos, t);
        let speed = vel.length();
        let spec = WindNoiseSpec {
            mean_speed_m_s: speed,
            u_star_m_s: u_star_m_s.unwrap_or(0.0),
            reference_power_at_10m_s_w: DEFAULT_WIND_REF_POWER_W,
            seed,
        };
        Self::from_wind_speed(id, attachment, &spec)
    }

    /// Builds a wind-noise [`SoundSource`] driven by [`cav_core::wind::AnalyticWind`] at world
    /// position `pos` and scene instant `t`, reading both local velocity and `u_*`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if evaluated wind speeds are non-finite or out of range.
    pub fn from_analytic_wind(
        id: SourceId,
        attachment: SourceAttachment,
        wind: &AnalyticWind,
        pos: Vec3,
        t: Time,
        seed: u64,
    ) -> Result<Self, AudioError> {
        Self::from_wind_field(id, attachment, wind, pos, t, Some(wind.spec().u_star_m_per_s), seed)
    }
}

/// Band-limits `samples` (`len` must be power of two) strictly into `[EAR_BAND_MIN_HZ,
/// EAR_BAND_MAX_HZ)` via [`portable_radix2_fft`] and returns the exact `8`-octave-band powers
/// summing to `total_power_w`.
fn bandlimit_and_measure_ear_powers(samples: &mut [f64], total_power_w: f64) -> [f64; EAR_BANDS] {
    let n = samples.len();
    debug_assert!(n.is_power_of_two());
    let mut spec = Vec::with_capacity(n);
    for &x in samples.iter() {
        spec.push(PortableComplex::new(x, 0.0));
    }
    portable_radix2_fft(&mut spec, false);

    let df = SAMPLE_RATE / (n as f64);
    let half = n / 2;
    spec[0] = PortableComplex::default();
    spec[half] = PortableComplex::default();
    let mut band_energy = [0.0; EAR_BANDS];
    let mut total_energy = 0.0;

    for k in 1..half {
        let freq = (k as f64) * df;
        if freq < EAR_BAND_MIN_HZ || freq >= EAR_BAND_MAX_HZ {
            spec[k] = PortableComplex::default();
            spec[n - k] = PortableComplex::default();
        } else {
            let e_k = spec[k].re * spec[k].re + spec[k].im * spec[k].im;
            let band = SoundSource::octave_band_for_hz(freq);
            band_energy[band] += e_k;
            total_energy += e_k;
        }
    }

    portable_radix2_fft(&mut spec, true);
    for (dst, c) in samples.iter_mut().zip(spec.iter()) {
        *dst = c.re;
    }

    if total_energy > 0.0 {
        std::array::from_fn(|b| total_power_w * (band_energy[b] / total_energy))
    } else {
        [0.0; EAR_BANDS]
    }
}
