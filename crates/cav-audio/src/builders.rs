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
    SAMPLE_RATE_HZ, SoundSource, SourceAttachment, SourceId, StereoFrame, TonePartial,
    hrtf::{PortableComplex, portable_radix2_fft},
    sonification::equal_power_pan_gains,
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

/// Keyed SplitMix64 stream identifier for interactive footstep & landing transient synthesis.
const FOOTSTEP_TRANSIENT_STREAM: u64 = 0xF007_57E9;

/// Maximum simultaneous overlapping footstep/landing transient voices mixed without allocation.
pub const MAX_TRANSIENT_VOICES: usize = 8;

/// Maximum synthesised footstep transient duration, seconds (`0.28 s`).
const MAX_FOOTSTEP_DURATION_S: f64 = 0.28;

/// Default cloth/banner/sail flutter acoustic power at `10 m/s` per square metre, watts.
pub const DEFAULT_CLOTH_REF_POWER_W: f64 = 8.0e-5;

/// Default gentle shoreline/river water-lap acoustic power at `1 m` distance, watts.
pub const DEFAULT_WATER_REF_POWER_W: f64 = 6.0e-5;

/// Ground surface material category controlling physical footstep transient resonance, grain
/// noise, spectral centroid, and damping (`Stone`, `Wood`, `Grass`, `GravelDirt`, `Snow`,
/// `WaterShallow`, `Metal`, `Default`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FootstepSurface {
    /// Hard masonry, cobble, granite, slate, plaster, cliff rock, concrete, or brick.
    Stone,
    /// Timber decking, oak planks, logs, bridges, or wooden gallery floors.
    Wood,
    /// Meadow grass, moss, turf, foliage litter, or clover.
    Grass,
    /// Packed earth, dirt trails, gravel, sand, pebbles, or mud.
    GravelDirt,
    /// Snowpack, crust, or ice surfaces.
    Snow,
    /// Shallow stream, river, harbour edge, or reflecting pool water.
    WaterShallow,
    /// Steel, iron, copper, or metallic grates/walkways.
    Metal,
    /// Fallback medium-hard ground surface.
    #[default]
    Default,
}

impl FootstepSurface {
    /// Wire encoding byte tag (`0..=7`).
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Stone => 0,
            Self::Wood => 1,
            Self::Grass => 2,
            Self::GravelDirt => 3,
            Self::Snow => 4,
            Self::WaterShallow => 5,
            Self::Metal => 6,
            Self::Default => 7,
        }
    }

    /// Decodes a wire byte tag (`0..=7`) into [`FootstepSurface`].
    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Stone),
            1 => Some(Self::Wood),
            2 => Some(Self::Grass),
            3 => Some(Self::GravelDirt),
            4 => Some(Self::Snow),
            5 => Some(Self::WaterShallow),
            6 => Some(Self::Metal),
            7 => Some(Self::Default),
            _ => None,
        }
    }
}

/// Parameters controlling physical one-shot synthesis of a single footstep or jump landing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootstepTransientSpec {
    /// Ground surface material under the foot.
    pub surface: FootstepSurface,
    /// Horizontal gait speed (walking/sprinting) or vertical impact speed `|v_z|` on landing, `m/s`.
    pub impact_speed_mps: f64,
    /// Surface moisture fraction in `[0.0, 1.0]` (`0.0` dry, `1.0` soaked/puddled).
    pub wetness: f32,
    /// `true` for a jump/fall landing impact, `false` for a normal alternating walk/sprint step.
    pub is_landing: bool,
    /// `true` for the left foot, `false` for the right foot.
    pub is_left: bool,
    /// Monotonic step counter driving deterministic seeded timbral & micro-timing variation.
    pub step_index: u64,
    /// Equal-power stereo pan in `[-1.0, 1.0]` from listener-frame lateral foot offset.
    pub pan: f64,
    /// Distance/listener attenuation multiplier (`1.0` nominal for player's own footsteps).
    pub gain: f64,
}

impl Default for FootstepTransientSpec {
    fn default() -> Self {
        Self {
            surface: FootstepSurface::Stone,
            impact_speed_mps: 4.3,
            wetness: 0.0,
            is_landing: false,
            is_left: true,
            step_index: 0,
            pan: 0.0,
            gain: 1.0,
        }
    }
}

impl FootstepTransientSpec {
    /// Validates finite numeric domains and bounded ranges before wire transport or DSP synthesis.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidAirMedium`] when any numeric field is non-finite or out of
    /// range (`impact_speed_mps` in `0.0..=200.0`, `wetness` in `0.0..=1.0`, `pan` in `-1.0..=1.0`,
    /// `gain` in `0.0..=4.0`).
    pub fn validate(&self) -> Result<(), AudioError> {
        check_finite_range("footstep_impact_speed_mps", self.impact_speed_mps, 0.0, 200.0)?;
        check_finite_range("footstep_wetness", f64::from(self.wetness), 0.0, 1.0)?;
        check_finite_range("footstep_pan", self.pan, -1.0, 1.0)?;
        check_finite_range("footstep_gain", self.gain, 0.0, 4.0)?;
        Ok(())
    }
}

#[inline]
fn soft_limit_headroom(x: f64, knee: f64, ceiling: f64) -> f64 {
    let ax = x.abs();
    if ax <= knee {
        return x;
    }
    let head = (ceiling - knee).max(1.0e-6);
    let excess = ax - knee;
    x.signum() * (knee + head * excess / (head + excess))
}

/// Unit float in `[0.0, 1.0)` from keyed SplitMix64.
#[inline]
fn keyed_unit(seed: u64, domain: u64, a: u64, b: u64) -> f64 {
    let bits = keyed(seed, domain, a, b);
    ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[derive(Clone, Copy)]
struct FootstepMaterialParams {
    modes_hz: [f64; 5],
    mode_weights: [f64; 5],
    mode_decays: [f64; 5],
    noise_level: f64,
    noise_decay: f64,
    noise_hp_hz: f64,
    noise_lp_hz: f64,
    grain_count: usize,
    grain_level: f64,
    splash_level: f64,
    duration_s: f64,
    overall_scale: f64,
}

const fn footstep_material_params(surface: FootstepSurface) -> FootstepMaterialParams {
    match surface {
        FootstepSurface::Stone => FootstepMaterialParams {
            modes_hz: [165.0, 490.0, 1_360.0, 2_720.0, 4_250.0],
            mode_weights: [0.24, 0.24, 0.50, 0.44, 0.26],
            mode_decays: [58.0, 78.0, 112.0, 138.0, 165.0],
            noise_level: 0.44,
            noise_decay: 96.0,
            noise_hp_hz: 1_100.0,
            noise_lp_hz: 5_800.0,
            grain_count: 4,
            grain_level: 0.14,
            splash_level: 0.0,
            duration_s: 0.11,
            overall_scale: 0.26,
        },
        FootstepSurface::Wood => FootstepMaterialParams {
            modes_hz: [88.0, 192.0, 415.0, 880.0, 1_650.0],
            mode_weights: [0.82, 0.58, 0.34, 0.14, 0.06],
            mode_decays: [26.0, 34.0, 48.0, 68.0, 92.0],
            noise_level: 0.22,
            noise_decay: 72.0,
            noise_hp_hz: 240.0,
            noise_lp_hz: 1_850.0,
            grain_count: 0,
            grain_level: 0.0,
            splash_level: 0.0,
            duration_s: 0.18,
            overall_scale: 0.28,
        },
        FootstepSurface::Grass => FootstepMaterialParams {
            modes_hz: [68.0, 132.0, 260.0, 520.0, 980.0],
            mode_weights: [0.36, 0.18, 0.06, 0.03, 0.01],
            mode_decays: [46.0, 58.0, 75.0, 95.0, 120.0],
            noise_level: 0.72,
            noise_decay: 26.0,
            noise_hp_hz: 1_350.0,
            noise_lp_hz: 4_800.0,
            grain_count: 6,
            grain_level: 0.12,
            splash_level: 0.0,
            duration_s: 0.19,
            overall_scale: 0.22,
        },
        FootstepSurface::GravelDirt => FootstepMaterialParams {
            modes_hz: [78.0, 165.0, 390.0, 950.0, 2_100.0],
            mode_weights: [0.42, 0.24, 0.14, 0.12, 0.08],
            mode_decays: [52.0, 64.0, 82.0, 98.0, 118.0],
            noise_level: 0.42,
            noise_decay: 38.0,
            noise_hp_hz: 850.0,
            noise_lp_hz: 5_200.0,
            grain_count: 26,
            grain_level: 0.62,
            splash_level: 0.0,
            duration_s: 0.18,
            overall_scale: 0.24,
        },
        FootstepSurface::Snow => FootstepMaterialParams {
            modes_hz: [72.0, 145.0, 310.0, 1_450.0, 3_200.0],
            mode_weights: [0.40, 0.20, 0.08, 0.18, 0.22],
            mode_decays: [48.0, 60.0, 78.0, 65.0, 82.0],
            noise_level: 0.58,
            noise_decay: 30.0,
            noise_hp_hz: 1_800.0,
            noise_lp_hz: 6_400.0,
            grain_count: 14,
            grain_level: 0.34,
            splash_level: 0.0,
            duration_s: 0.16,
            overall_scale: 0.22,
        },
        FootstepSurface::WaterShallow => FootstepMaterialParams {
            modes_hz: [84.0, 168.0, 340.0, 720.0, 1_420.0],
            mode_weights: [0.34, 0.18, 0.10, 0.06, 0.04],
            mode_decays: [38.0, 48.0, 62.0, 78.0, 95.0],
            noise_level: 0.28,
            noise_decay: 20.0,
            noise_hp_hz: 900.0,
            noise_lp_hz: 6_800.0,
            grain_count: 4,
            grain_level: 0.12,
            splash_level: 1.0,
            duration_s: 0.26,
            overall_scale: 0.26,
        },
        FootstepSurface::Metal => FootstepMaterialParams {
            modes_hz: [238.0, 602.0, 1_345.0, 2_710.0, 4_420.0],
            mode_weights: [0.36, 0.42, 0.48, 0.34, 0.20],
            mode_decays: [15.0, 19.0, 24.0, 30.0, 38.0],
            noise_level: 0.28,
            noise_decay: 82.0,
            noise_hp_hz: 1_200.0,
            noise_lp_hz: 6_500.0,
            grain_count: 0,
            grain_level: 0.0,
            splash_level: 0.0,
            duration_s: 0.25,
            overall_scale: 0.25,
        },
        FootstepSurface::Default => FootstepMaterialParams {
            modes_hz: [108.0, 295.0, 780.0, 1_850.0, 3_300.0],
            mode_weights: [0.46, 0.36, 0.24, 0.16, 0.08],
            mode_decays: [40.0, 52.0, 70.0, 88.0, 108.0],
            noise_level: 0.32,
            noise_decay: 56.0,
            noise_hp_hz: 650.0,
            noise_lp_hz: 4_200.0,
            grain_count: 4,
            grain_level: 0.10,
            splash_level: 0.0,
            duration_s: 0.14,
            overall_scale: 0.24,
        },
    }
}

/// Evaluates deterministic modal + scuff transient and writes up to `out.len()` mono samples into
/// `out`, returning the exact active sample length written (`0` if velocity or gain is zero).
/// Performs zero heap allocations.
pub fn synthesise_footstep_transient_into(
    spec: &FootstepTransientSpec,
    sample_rate_hz: u32,
    out: &mut [f64],
) -> usize {
    if !(spec.impact_speed_mps.is_finite() && spec.impact_speed_mps > 0.0)
        || !(spec.gain.is_finite() && spec.gain > 0.0)
        || sample_rate_hz == 0
        || out.is_empty()
    {
        return 0;
    }
    let sr = f64::from(sample_rate_hz);
    let nyquist_safe = 0.45 * sr;
    let impact_speed = spec.impact_speed_mps.clamp(0.0, 200.0);
    let gain = spec.gain.clamp(0.0, 4.0);
    let mat = footstep_material_params(spec.surface);
    let wetness = if spec.wetness.is_finite() { f64::from(spec.wetness).clamp(0.0, 1.0) } else { 0.0 };
    let eff_splash = mat.splash_level.max(wetness * 0.72);
    let duration_s = (mat.duration_s + 0.09 * eff_splash).clamp(0.06, MAX_FOOTSTEP_DURATION_S);
    let len = ((duration_s * sr) as usize).min(out.len());
    if len == 0 {
        return 0;
    }
    out[..len].fill(0.0);

    let speed_norm = if spec.is_landing {
        (impact_speed / 3.8).clamp(0.22, 2.2)
    } else {
        (impact_speed / 4.3).clamp(0.25, 1.55)
    };
    let s_tag = u64::from(spec.surface.tag());
    let lr_tag = u64::from(!spec.is_left);
    let u_pitch = keyed_unit(spec.step_index, FOOTSTEP_TRANSIENT_STREAM, s_tag, lr_tag);
    let u_amp = keyed_unit(spec.step_index, FOOTSTEP_TRANSIENT_STREAM ^ 1, s_tag, lr_tag);
    let lr_pitch = if spec.is_left { 0.974 } else { 1.026 };
    let pitch_jitter = lr_pitch * (0.97 + 0.06 * u_pitch);
    let amp_scale = mat.overall_scale * speed_norm * gain * (0.94 + 0.12 * u_amp);

    let mut phases = [0.0; 5];
    for (idx, p) in phases.iter_mut().enumerate() {
        *p = keyed_unit(spec.step_index, FOOTSTEP_TRANSIENT_STREAM ^ 0xA5, s_tag * 8 + lr_tag, idx as u64);
    }

    // Dual-phase human stride envelope: primary heel strike at t=0, plus toe roll at t=42ms (or
    // quick planted double-heel at 16ms for jump landings).
    let secondary_t_s = if spec.is_landing { 0.016 } else { 0.042 };
    let secondary_weight = if spec.is_landing { 0.55 } else { 0.42 };
    let secondary_pitch = if spec.is_landing { 0.94 } else { 1.08 };
    let secondary_idx = (secondary_t_s * sr) as usize;

    let alpha_lp = {
        let arg = (-2.0 * PI * mat.noise_lp_hz.min(nyquist_safe) / sr).clamp(-40.0, 0.0);
        1.0 - portable_exp(arg)
    };
    let alpha_hp = {
        let arg = (-2.0 * PI * mat.noise_hp_hz.min(nyquist_safe) / sr).clamp(-40.0, 0.0);
        portable_exp(arg)
    };
    let splash_lp = {
        let arg = (-2.0 * PI * 5_800.0_f64.min(nyquist_safe) / sr).clamp(-40.0, 0.0);
        1.0 - portable_exp(arg)
    };
    let splash_hp = {
        let arg = (-2.0 * PI * 1_650.0_f64.min(nyquist_safe) / sr).clamp(-40.0, 0.0);
        portable_exp(arg)
    };

    let mut lp_state = 0.0;
    let mut hp_prev_in = 0.0;
    let mut hp_state = 0.0;
    let mut splash_lp_state = 0.0;
    let mut splash_hp_prev = 0.0;
    let mut splash_hp_state = 0.0;

    // Precompute deterministic granular impulse schedule (`grain_count <= 26`).
    let mut grain_samples = [0usize; 26];
    let mut grain_freqs = [0.0f64; 26];
    let mut grain_amps = [0.0f64; 26];
    let g_count = mat.grain_count.min(26);
    for g in 0..g_count {
        let ut = keyed_unit(spec.step_index, FOOTSTEP_TRANSIENT_STREAM ^ 0x4752, s_tag, (g * 3) as u64);
        let uf = keyed_unit(spec.step_index, FOOTSTEP_TRANSIENT_STREAM ^ 0x4752, s_tag, (g * 3 + 1) as u64);
        let ua = keyed_unit(spec.step_index, FOOTSTEP_TRANSIENT_STREAM ^ 0x4752, s_tag, (g * 3 + 2) as u64);
        // Cluster slightly near heel (0..45 ms) and toe (40..120 ms).
        let t_g = (0.002 + 0.125 * ut * ut.sqrt()).clamp(0.0, duration_s * 0.85);
        grain_samples[g] = ((t_g * sr) as usize).min(len.saturating_sub(1));
        grain_freqs[g] = ((950.0 + 3_900.0 * uf) * pitch_jitter).min(nyquist_safe * 0.95);
        grain_amps[g] = (0.45 + 0.55 * ua) * mat.grain_level;
    }
    grain_samples[..g_count].sort_unstable();
    let mut grain_ring_v = 0.0_f64;
    let mut grain_ring_f = 2_400.0_f64.min(nyquist_safe * 0.95);
    let mut grain_ring_t = 1.0_f64;

    let mut grain_cursor = 0usize;
    for (k, dst) in out[..len].iter_mut().enumerate() {
        let t = (k as f64) / sr;
        let heel_attack = if t < 0.0035 { t / 0.0035 } else { 1.0 };

        // Modal resonances (primary heel strike + secondary toe/impact phase).
        let mut modal = 0.0;
        for m in 0..5usize {
            let f_m = mat.modes_hz[m] * pitch_jitter;
            let low_boost = if spec.is_landing && m == 0 { 1.65 } else { 1.0 };
            let w_m = mat.mode_weights[m] * low_boost;
            let d_m = mat.mode_decays[m];
            if f_m < nyquist_safe {
                let arg = -d_m * t;
                if arg > -32.0 {
                    modal += heel_attack * w_m * portable_exp(arg) * sin_turns(f_m * t + phases[m]);
                }
            }
            let f_m2 = f_m * secondary_pitch;
            if k >= secondary_idx && f_m2 < nyquist_safe {
                let t2 = ((k - secondary_idx) as f64) / sr;
                let atk2 = if t2 < 0.004 { t2 / 0.004 } else { 1.0 };
                let arg2 = -d_m * 1.15 * t2;
                if arg2 > -32.0 {
                    modal += secondary_weight
                        * atk2
                        * w_m
                        * portable_exp(arg2)
                        * sin_turns(f_m2 * t2 + phases[m] + 0.19);
                }
            }
        }

        // Band-limited scuff / foliage / snow friction burst.
        let white = 2.0
            * keyed_unit(spec.step_index, FOOTSTEP_TRANSIENT_STREAM ^ 0x4E53, s_tag * 4 + lr_tag, k as u64)
            - 1.0;
        lp_state += alpha_lp * (white - lp_state);
        hp_state = alpha_hp * (hp_state + lp_state - hp_prev_in);
        hp_prev_in = lp_state;

        let noise_rise = if spec.surface == FootstepSurface::Grass {
            if t < 0.014 { t / 0.014 } else { 1.0 }
        } else {
            heel_attack
        };
        let noise_env = noise_rise * portable_exp((-mat.noise_decay * t).clamp(-32.0, 0.0));
        let mut scuff = mat.noise_level * noise_env * hp_state;
        if k >= secondary_idx {
            let t2 = ((k - secondary_idx) as f64) / sr;
            let atk2 = if t2 < 0.006 { t2 / 0.006 } else { 1.0 };
            let env2 = atk2 * portable_exp((-mat.noise_decay * 1.2 * t2).clamp(-32.0, 0.0));
            scuff += 0.55 * secondary_weight * mat.noise_level * env2 * hp_state;
        }

        // Deterministic micro-grain clicks (gravel crunch, brittle snow crust).
        while grain_cursor < g_count && grain_samples[grain_cursor] <= k {
            if grain_samples[grain_cursor] == k {
                grain_ring_v = grain_amps[grain_cursor];
                grain_ring_f = grain_freqs[grain_cursor];
                grain_ring_t = 0.0;
            }
            grain_cursor += 1;
        }
        let grain_val = if grain_ring_v > 0.0 && grain_ring_t < 0.008 && grain_ring_f < nyquist_safe {
            let g_env = portable_exp((-620.0 * grain_ring_t).clamp(-32.0, 0.0));
            grain_ring_t += 1.0 / sr;
            grain_ring_v * g_env * sin_turns(grain_ring_f * grain_ring_t)
        } else {
            0.0
        };

        // Liquid splash spray + rising bubble chirps for shallow water & wet surfaces.
        let mut splash = 0.0;
        if eff_splash > 0.0 {
            splash_lp_state += splash_lp * (white - splash_lp_state);
            splash_hp_state = splash_hp * (splash_hp_state + splash_lp_state - splash_hp_prev);
            splash_hp_prev = splash_lp_state;
            let spray_atk = if t < 0.012 { t / 0.012 } else { 1.0 };
            let spray_decay = if spec.surface == FootstepSurface::WaterShallow { 14.5 } else { 24.0 };
            let spray_env = spray_atk * portable_exp((-spray_decay * t).clamp(-32.0, 0.0));

            // 3 staggered liquid bubble/droplet upward-chirps.
            let mut bubbles = 0.0;
            for b in 0..3usize {
                let tb0 = 0.006 + (b as f64) * 0.022;
                if t >= tb0 {
                    let tb = t - tb0;
                    if tb < 0.055 {
                        let f_b = (520.0 + 380.0 * (b as f64)) * (1.0 + 9.0 * tb) * pitch_jitter;
                        if f_b < nyquist_safe {
                            let env_b = portable_exp((-85.0 * tb).clamp(-32.0, 0.0));
                            bubbles += 0.24 * env_b * sin_turns(f_b * tb);
                        }
                    }
                }
            }
            splash = eff_splash * (0.95 * spray_env * splash_hp_state + bubbles);
        }

        let sample = amp_scale * (modal + scuff + grain_val + splash);
        *dst = soft_limit_headroom(sample, 0.55, 0.92);
    }

    // Smooth 1.5 ms edge fade to guarantee zero click on truncation.
    let fade = ((0.0015 * sr) as usize).min(len / 4);
    for i in 0..fade {
        let w = 0.5 * (1.0 - cav_core::trig::cos_turns(0.5 * ((i + 1) as f64) / (fade as f64)));
        out[i] *= w;
        out[len - 1 - i] *= w;
    }
    len
}

/// Pure allocator wrapper returning a freshly synthesised mono footstep waveform for offline
/// verification and tests.
#[must_use]
pub fn synthesise_footstep_transient(spec: &FootstepTransientSpec, sample_rate_hz: u32) -> Vec<f64> {
    if sample_rate_hz == 0 {
        return Vec::new();
    }
    let max_len = ((MAX_FOOTSTEP_DURATION_S * f64::from(sample_rate_hz)) as usize).clamp(1, 131_072);
    let mut buf = vec![0.0; max_len];
    let n = synthesise_footstep_transient_into(spec, sample_rate_hz, &mut buf);
    buf.truncate(n);
    buf
}

#[derive(Clone, Debug)]
struct TransientVoice {
    samples: Vec<f64>,
    len: usize,
    cursor: usize,
    left_gain: f64,
    right_gain: f64,
    itd_left: usize,
    itd_right: usize,
    age: u64,
}

impl TransientVoice {
    fn preallocated(max_len: usize) -> Self {
        Self {
            samples: vec![0.0; max_len],
            len: 0,
            cursor: 0,
            left_gain: 0.0,
            right_gain: 0.0,
            itd_left: 0,
            itd_right: 0,
            age: 0,
        }
    }

    const fn is_active(&self) -> bool {
        let itd_max = if self.itd_left > self.itd_right { self.itd_left } else { self.itd_right };
        self.len > 0 && self.cursor < self.len + itd_max
    }
}

/// Pre-allocated fixed-capacity (`8`-voice) real-time mixer for interactive footstep & landing
/// transients (`0` heap allocations after [`Self::try_new`]).
#[derive(Clone, Debug)]
pub struct TransientMixer {
    sample_rate_hz: u32,
    voices: Vec<TransientVoice>,
    trigger_seq: u64,
}

impl TransientMixer {
    /// Constructs a pre-allocated transient mixer for `sample_rate_hz`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `sample_rate_hz == 0`.
    pub fn try_new(sample_rate_hz: u32) -> Result<Self, AudioError> {
        if sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz });
        }
        let max_len = ((MAX_FOOTSTEP_DURATION_S * f64::from(sample_rate_hz)) as usize).clamp(64, 131_072);
        let mut voices = Vec::with_capacity(MAX_TRANSIENT_VOICES);
        for _ in 0..MAX_TRANSIENT_VOICES {
            voices.push(TransientVoice::preallocated(max_len));
        }
        Ok(Self { sample_rate_hz, voices, trigger_seq: 0 })
    }

    /// Configured mixer sample rate, hertz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Whether any transient voice is currently sounding.
    #[must_use]
    pub fn has_active_voices(&self) -> bool {
        self.voices.iter().any(TransientVoice::is_active)
    }

    /// Synthesises `spec` directly into an idle voice slot (or steals the oldest slot) without
    /// allocating on the audio thread.
    pub fn trigger(&mut self, spec: &FootstepTransientSpec) {
        if !(spec.impact_speed_mps.is_finite() && spec.impact_speed_mps > 0.0)
            || !(spec.gain.is_finite() && spec.gain > 0.0)
        {
            return;
        }
        let slot_idx = self.voices.iter().position(|v| !v.is_active()).unwrap_or_else(|| {
            self.voices.iter().enumerate().min_by_key(|(_, v)| v.age).map_or(0, |(i, _)| i)
        });
        self.trigger_seq = self.trigger_seq.saturating_add(1);
        let age = self.trigger_seq;
        let sr = self.sample_rate_hz;
        let slot = &mut self.voices[slot_idx];
        let written = synthesise_footstep_transient_into(spec, sr, &mut slot.samples);
        if written == 0 {
            slot.len = 0;
            slot.cursor = 0;
            return;
        }
        let pan = if spec.pan.is_finite() { spec.pan.clamp(-1.0, 1.0) } else { 0.0 };
        let (lg, rg) = equal_power_pan_gains(pan);
        let itd_max = (0.000_25 * f64::from(sr) * pan.abs() + 0.5) as usize;
        let (itd_left, itd_right) = if pan >= 0.0 { (itd_max, 0) } else { (0, itd_max) };
        slot.len = written;
        slot.cursor = 0;
        slot.left_gain = lg;
        slot.right_gain = rg;
        slot.itd_left = itd_left;
        slot.itd_right = itd_right;
        slot.age = age;
    }

    /// Sums all active footstep transients into `out` (`0` cost when no voice is active).
    pub fn render_add(&mut self, out: &mut [StereoFrame]) {
        if !self.has_active_voices() || out.is_empty() {
            return;
        }
        for dst in out.iter_mut() {
            let mut sum_l = 0.0;
            let mut sum_r = 0.0;
            for voice in &mut self.voices {
                if !voice.is_active() {
                    continue;
                }
                let c = voice.cursor;
                let s_l = if c >= voice.itd_left {
                    let idx = c - voice.itd_left;
                    if idx < voice.len { voice.samples[idx] } else { 0.0 }
                } else {
                    0.0
                };
                let s_r = if c >= voice.itd_right {
                    let idx = c - voice.itd_right;
                    if idx < voice.len { voice.samples[idx] } else { 0.0 }
                } else {
                    0.0
                };
                sum_l += s_l * voice.left_gain;
                sum_r += s_r * voice.right_gain;
                voice.cursor = c + 1;
                if !voice.is_active() {
                    voice.len = 0;
                    voice.cursor = 0;
                    voice.itd_left = 0;
                    voice.itd_right = 0;
                }
            }
            dst.left += soft_limit_headroom(sum_l, 0.55, 0.94);
            dst.right += soft_limit_headroom(sum_r, 0.55, 0.94);
        }
    }
}

/// Physical wind-driven cloth/banner/sail flutter parameters (`W ~ rho_0 A_cloth U^3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClothFlutterSpec {
    /// Local mean wind speed `U`, `m/s` (`>= 0`).
    pub wind_speed_m_s: f64,
    /// Exposed cloth area `A_cloth`, `m^2` (`>= 0`).
    pub area_m2: f64,
    /// Acoustic conversion multiplier (`DEFAULT_CLOTH_REF_POWER_W` nominal scale).
    pub reference_power_w_per_m2_at_10m_s: f64,
    /// Deterministic noise seed.
    pub seed: u64,
}

impl Default for ClothFlutterSpec {
    fn default() -> Self {
        Self {
            wind_speed_m_s: 6.0,
            area_m2: 3.0,
            reference_power_w_per_m2_at_10m_s: DEFAULT_CLOTH_REF_POWER_W,
            seed: 41,
        }
    }
}

/// Physical ambient water-lap / stream-babble parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterLapSpec {
    /// Relative water turbulence/flow intensity (`0.0` calm mirror = silence, `1.0` gentle lap/stream).
    pub flow_intensity: f64,
    /// Radiated acoustic power at unit intensity, watts.
    pub reference_power_w: f64,
    /// Deterministic noise seed.
    pub seed: u64,
}

impl Default for WaterLapSpec {
    fn default() -> Self {
        Self { flow_intensity: 0.7, reference_power_w: DEFAULT_WATER_REF_POWER_W, seed: 73 }
    }
}

impl SoundSource {
    /// Builds a wind-driven cloth/banner/sail flutter [`SoundSource`] (`0` watts & [`Generator::Silence`]
    /// at `wind_speed_m_s == 0.0`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if parameters are non-finite or negative.
    pub fn from_cloth_flutter(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &ClothFlutterSpec,
    ) -> Result<Self, AudioError> {
        check_finite_range("wind_speed_m_s", spec.wind_speed_m_s, 0.0, 200.0)?;
        check_finite_range("area_m2", spec.area_m2, 0.0, 1.0e5)?;
        check_finite_range(
            "reference_power_w_per_m2_at_10m_s",
            spec.reference_power_w_per_m2_at_10m_s,
            0.0,
            1.0e4,
        )?;
        if spec.wind_speed_m_s <= 0.0 || spec.area_m2 <= 0.0 || spec.reference_power_w_per_m2_at_10m_s <= 0.0
        {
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
        let u_ratio = spec.wind_speed_m_s / 10.0;
        let power_w = spec.reference_power_w_per_m2_at_10m_s * spec.area_m2 * u_ratio * u_ratio * u_ratio;
        // Billow weighted around 63..250 Hz + crisp sail edge flutter in 500..2000 Hz.
        const CLOTH_SHAPE: [f64; EAR_BANDS] = [0.22, 0.28, 0.20, 0.14, 0.09, 0.05, 0.015, 0.005];
        let ear_power = std::array::from_fn(|b| power_w * CLOTH_SHAPE[b]);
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

    /// Builds an ambient water-lap / babble [`SoundSource`]. Returns [`Generator::Silence`] if
    /// `flow_intensity <= 0.0`.
    ///
    /// # Errors
    /// Returns [`AudioError`] if parameters are non-finite or out of bounds.
    pub fn from_water_lap(
        id: SourceId,
        attachment: SourceAttachment,
        spec: &WaterLapSpec,
    ) -> Result<Self, AudioError> {
        check_finite_range("flow_intensity", spec.flow_intensity, 0.0, 20.0)?;
        check_finite_range("reference_power_w", spec.reference_power_w, 0.0, 1.0e4)?;
        if spec.flow_intensity <= 0.0 || spec.reference_power_w <= 0.0 {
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
        let power_w = spec.reference_power_w * spec.flow_intensity;
        // Gentle liquid babble and shoreline lap spectrum peaking at 500..4000 Hz.
        const WATER_SHAPE: [f64; EAR_BANDS] = [0.04, 0.07, 0.12, 0.20, 0.24, 0.18, 0.10, 0.05];
        let ear_power = std::array::from_fn(|b| power_w * WATER_SHAPE[b]);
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spectral_centroid_and_decay_s(samples: &[f64], sr: f64) -> (f64, f64) {
        let n = samples.len().next_power_of_two();
        let mut buf = Vec::with_capacity(n);
        for &s in samples {
            buf.push(PortableComplex::new(s, 0.0));
        }
        buf.resize(n, PortableComplex::default());
        portable_radix2_fft(&mut buf, false);
        let df = sr / (n as f64);
        let mut num = 0.0;
        let mut den = 0.0;
        for (k, c) in buf.iter().enumerate().take(n / 2).skip(1) {
            let e = c.re * c.re + c.im * c.im;
            let f = (k as f64) * df;
            num += f * e;
            den += e;
        }
        let centroid = if den > 0.0 { num / den } else { 0.0 };

        // Energy 85% settling time (t85).
        let total_e: f64 = samples.iter().map(|s| s * s).sum();
        let mut cum = 0.0;
        let mut t85 = 0.0;
        for (i, &s) in samples.iter().enumerate() {
            cum += s * s;
            if total_e > 0.0 && cum >= 0.85 * total_e {
                t85 = (i as f64) / sr;
                break;
            }
        }
        (centroid, t85)
    }

    #[test]
    fn footstep_transients_have_distinct_surface_centroids_and_decay_times() {
        let make = |surface, wetness| {
            synthesise_footstep_transient(
                &FootstepTransientSpec {
                    surface,
                    impact_speed_mps: 4.3,
                    wetness,
                    is_landing: false,
                    is_left: true,
                    step_index: 5,
                    pan: 0.0,
                    gain: 1.0,
                },
                SAMPLE_RATE_HZ,
            )
        };
        let stone = make(FootstepSurface::Stone, 0.0);
        let wood = make(FootstepSurface::Wood, 0.0);
        let grass = make(FootstepSurface::Grass, 0.0);
        let water = make(FootstepSurface::WaterShallow, 0.0);
        let stone_wet = make(FootstepSurface::Stone, 0.9);

        for buf in [&stone, &wood, &grass, &water, &stone_wet] {
            assert!(!buf.is_empty());
            assert!(buf.iter().all(|s| s.is_finite() && s.abs() < 1.0));
        }

        let sr = f64::from(SAMPLE_RATE_HZ);
        let (c_stone, d_stone) = spectral_centroid_and_decay_s(&stone, sr);
        let (c_wood, _d_wood) = spectral_centroid_and_decay_s(&wood, sr);
        let (c_grass, _d_grass) = spectral_centroid_and_decay_s(&grass, sr);
        let (c_water, d_water) = spectral_centroid_and_decay_s(&water, sr);
        let (c_wet, _) = spectral_centroid_and_decay_s(&stone_wet, sr);

        // Stone high-Q click sits much brighter than warm low-mid Wood resonance.
        assert!(c_stone > c_wood * 1.5, "c_stone={c_stone} vs c_wood={c_wood}");
        // Shallow water splash decays noticeably longer than crisp Stone heel strike.
        assert!(d_water > d_stone * 1.4, "d_water={d_water} vs d_stone={d_stone}");
        // Grass vs Stone differs cleanly in waveform & energy profile.
        let rms = |xs: &[f64]| (xs.iter().map(|x| x * x).sum::<f64>() / (xs.len() as f64)).sqrt();
        assert!(rms(&grass) > 1.0e-4 && c_grass != c_wood && c_water > 400.0);
        // Wet stone lifts HF spray spectral centroid vs dry stone (paired failing control: wetness=0).
        assert!(c_wet > c_stone, "wet centroid {c_wet} should exceed dry {c_stone}");

        // Zero impact speed -> exact silence.
        let silent = synthesise_footstep_transient(
            &FootstepTransientSpec { impact_speed_mps: 0.0, ..FootstepTransientSpec::default() },
            SAMPLE_RATE_HZ,
        );
        assert!(silent.is_empty());
    }

    #[test]
    fn transient_mixer_renders_panning_and_completes_cleanly() {
        let mut mixer = TransientMixer::try_new(SAMPLE_RATE_HZ).unwrap();
        assert!(!mixer.has_active_voices());
        mixer.trigger(&FootstepTransientSpec {
            surface: FootstepSurface::GravelDirt,
            pan: -0.6,
            ..FootstepTransientSpec::default()
        });
        assert!(mixer.has_active_voices());
        let mut out = vec![StereoFrame::ZERO; 1_024];
        mixer.render_add(&mut out);
        let l_e: f64 = out.iter().map(|f| f.left * f.left).sum();
        let r_e: f64 = out.iter().map(|f| f.right * f.right).sum();
        assert!(l_e > r_e && r_e > 0.0, "left-panned step must favour left ear: l={l_e}, r={r_e}");

        // Render full transient duration (`~0.30 s`) and verify all voices drain cleanly.
        let mut tail = vec![StereoFrame::ZERO; 14_400];
        mixer.render_add(&mut tail);
        assert!(!mixer.has_active_voices(), "mixer must deactivate finished voice cleanly");

        // Trigger 8 overlapping high-gain landing transients and verify soft headroom prevents clipping.
        let mut hot = TransientMixer::try_new(SAMPLE_RATE_HZ).unwrap();
        for i in 0..8u64 {
            hot.trigger(&FootstepTransientSpec {
                surface: FootstepSurface::Stone,
                impact_speed_mps: 25.0,
                is_landing: true,
                step_index: i,
                pan: if i % 2 == 0 { -0.4 } else { 0.4 },
                gain: 4.0,
                ..FootstepTransientSpec::default()
            });
        }
        let mut hot_buf = vec![StereoFrame::ZERO; 1_024];
        hot.render_add(&mut hot_buf);
        let peak = hot_buf.iter().fold(0.0_f64, |acc, f| acc.max(f.left.abs()).max(f.right.abs()));
        assert!(hot_buf.iter().all(|f| f.left.is_finite() && f.right.is_finite()));
        assert!(
            peak > 0.5 && peak < 0.95,
            "high-gain overlapping steps must soft-limit below 0.95 (peak={peak})"
        );

        // Low sample-rate (8 kHz) Nyquist guard yields finite bounded samples.
        let low_sr = synthesise_footstep_transient(&FootstepTransientSpec::default(), 8_000);
        assert!(!low_sr.is_empty() && low_sr.iter().all(|s| s.is_finite() && s.abs() < 0.95));
    }
}
