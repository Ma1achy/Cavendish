//! `R1` direct-sound propagation: free-field `1 / r` distance law, ISO 9613-1:1993 atmospheric
//! absorption, exact retarded-time trajectory Doppler (`t_e + r(t_e) / c = t`), and Woodworth-ITD
//! panning with the 3-band head-shadow shelf (`TASK-S31-03`, `docs/research/audio.md` §§2.1, 2.6,
//! 2.8, 6.2 `SA-1`, `SA-6`, `SA-8`).
//!
//! Units and conventions:
//! - Positions in world metres `(x east, y north, z up)`, velocities in `m/s`, times in seconds
//!   (`s`) on [`crate::SampleClock`];
//! - Acoustic power `W` in watts, acoustic pressure in pascals (`Pa` RMS; `1.0` output amplitude
//!   corresponds to `full_scale_pa` pascals, `1.0 Pa` = `94 dB SPL` by default);
//! - **Portable bit-exact arithmetic**: uses only `+`, `-`, `*`, `/` and `sqrt` of `f64` together
//!   with [`crate::air::AirMedium`] and [`crate::panning`].

use std::sync::Arc;

use cav_core::maths::{Pose, Vec3};

use crate::{
    AIR_DENSITY_KG_M3, AcousticWorld, AudibilityConfig, AudibilityItemInput, AudioDebugProbe, AudioDebugRay,
    AudioDebugRayKind, AudioDebugSnapshot, AudioDebugSource, AudioError, AudioOutputMode, BLOCK_LEN,
    BLOCKS_PER_TICK, BandFilterKind, BinauralParams, BinauralSpatialiser, ControlTick,
    DEFAULT_ECHO_HIST_BIN_M, DEFAULT_ECHO_MAX_DIST_M, DEFAULT_ECHO_TAPS, DEFAULT_OCCLUSION_RING_RADIUS_M,
    DEFAULT_PROBE_SPACING_M, DEFAULT_RAMP_SAMPLES, DelayKind, DiffractionParams, EAR_BANDS, ECHO_FAN_RAYS,
    EchoFanConfig, EchoTapParams, GainLaw, HrtfInterpolation, HrtfSet, MAX_AUDIO_OVERLAY_PROBES,
    MAX_AUDIO_OVERLAY_RAYS, MAX_DELAY_SAMPLES, MAX_ECHO_TAPS, MIN_DISTANCE_M, OcclusionStats, ProbeField,
    ProbeFieldConfig, ProbeTraceConfig, QualityRung, RenderConfig, ReverbParams, SAMPLE_RATE_HZ, SampleClock,
    SoundSource, SourceCutConfig, SourceCutResult, SourceParams, SourceTree, SourceTreeError, TickSnapshot,
    air::{AirMedium, REFERENCE_DISTANCE_M},
    cull_audibility, default_hrtf_set,
    echo::{fibonacci_sphere_direction, trace_echo_fan, trace_echo_taps_for_source},
    listener_local_direction,
    medium::{
        AcousticMediumField, CurvedRayControl, EigenrayOutcome, MediumCouplingConfig,
        solve_curved_eigenray_outcome,
    },
    occlusion::trace_occlusion_and_diffraction,
    panning::{
        CENTRE_EAR_GAIN, SpatialMode, WOODWORTH_HEAD_RADIUS_M, head_shadow_ear_gains,
        head_shadow_itd_bias_seconds, lateral_coordinate, woodworth_itd_seconds,
    },
};

/// Four-pi spherical surface factor `4 * pi`.
const FOUR_PI: f64 = 4.0 * std::f64::consts::PI;

/// Central finite-difference step (seconds) used when differentiating a position-only trajectory
/// `Fn(f64) -> Pose` to obtain instantaneous velocity (`100 µs`).
const VELOCITY_FD_STEP_S: f64 = 1.0e-4;

/// Solved retarded emission state for one wave packet arriving at the listener at `recv_time_s`
/// (`t_e + |p_s(t_e) - p_l(t)| / c = t`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetardedSolution {
    /// Emission time `t_e <= recv_time_s`, seconds.
    pub emission_time_s: f64,
    /// Retarded propagation delay `tau = recv_time_s - t_e >= 0.0`, seconds.
    pub delay_s: f64,
    /// True geometric distance `r = |p_s(t_e) - p_l(t)|` at emission, metres.
    pub distance_m: f64,
    /// Near-field clamped distance `r.max(MIN_DISTANCE_M)` (`>= 0.25 m`), metres.
    pub clamped_distance_m: f64,
    /// Unit vector in the world frame pointing from the listener at `t` toward the retarded
    /// source position `p_s(t_e)` (`Vec3::ZERO` when `distance_m == 0`).
    pub direction_to_source: Vec3,
    /// Retarded source world [`Pose`] at `t_e`.
    pub source_pose: Pose,
    /// Radial velocity of the source away from the listener `v_{s,r} = dir · v_s(t_e)`, `m/s`
    /// (**negative** when approaching, **positive** when receding; `docs/research/audio/audio_signal.py`
    /// line 87).
    pub source_radial_speed_m_s: f64,
    /// Radial velocity of the listener along `direction_to_source` `v_{l,r} = dir · v_l(t)`, `m/s`
    /// (positive when moving toward the source).
    pub listener_radial_speed_m_s: f64,
    /// Instantaneous Doppler frequency ratio `f_obs / f_emit = dt_e / dt = (c + v_{l,r}) / (c +
    /// v_{s,r})`, dimensionless (`f * c / (c + v_r)` for a stationary listener, `SA-8`).
    pub doppler_ratio: f64,
    /// Per-sample delay derivative `d(tau) / dt = 1 - doppler_ratio = d(delay_samples) / dn`,
    /// dimensionless.
    pub delay_rate: f64,
}

/// Solves the exact retarded-time equation `t_e + |p_s(t_e) - p_l| / c = recv_time_s` by
/// safeguarded Newton iteration (`<= 12` steps, `< 1e-14 s` residual for subsonic motion), using
/// only `+`, `-`, `*`, `/` and `sqrt`.
///
/// `source_state(t_e)` returns `(source_pose_at_te, source_velocity_m_s_at_te)` in the world
/// frame. Clamps `delay_s` to `[0.0, max_delay_s]` and returns a total finite fallback solution if
/// any input is non-finite.
#[must_use]
pub fn solve_retarded_time(
    recv_time_s: f64,
    listener_pos: Vec3,
    listener_vel_m_s: Vec3,
    sound_speed_m_s: f64,
    max_delay_s: f64,
    source_state: impl Fn(f64) -> (Pose, Vec3),
) -> RetardedSolution {
    let vec3_finite = |v: Vec3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
    if !recv_time_s.is_finite() || !vec3_finite(listener_pos) {
        return RetardedSolution {
            emission_time_s: 0.0,
            delay_s: 0.0,
            distance_m: MIN_DISTANCE_M,
            clamped_distance_m: MIN_DISTANCE_M,
            direction_to_source: Vec3::ZERO,
            source_pose: Pose::at(Vec3::ZERO),
            source_radial_speed_m_s: 0.0,
            listener_radial_speed_m_s: 0.0,
            doppler_ratio: 1.0,
            delay_rate: 0.0,
        };
    }
    let c =
        if sound_speed_m_s.is_finite() { sound_speed_m_s.clamp(1.0, 1.0e5) } else { crate::SOUND_SPEED_M_S };
    let max_tau = if max_delay_s.is_finite() && max_delay_s > 0.0 { max_delay_s } else { 0.0 };
    let safe_listener_vel = if vec3_finite(listener_vel_m_s) { listener_vel_m_s } else { Vec3::ZERO };
    let t_min = (recv_time_s - max_tau).max(-1.0e300);

    let (pose_now, _) = source_state(recv_time_s);
    if !vec3_finite(pose_now.position) {
        return RetardedSolution {
            emission_time_s: recv_time_s,
            delay_s: 0.0,
            distance_m: MIN_DISTANCE_M,
            clamped_distance_m: MIN_DISTANCE_M,
            direction_to_source: Vec3::ZERO,
            source_pose: Pose::at(listener_pos),
            source_radial_speed_m_s: 0.0,
            listener_radial_speed_m_s: 0.0,
            doppler_ratio: 1.0,
            delay_rate: 0.0,
        };
    }
    let r_now = (pose_now.position - listener_pos).length();
    let init_tau = if r_now.is_finite() { (r_now / c).min(max_tau) } else { 0.0 };
    let mut te = (recv_time_s - init_tau).clamp(t_min, recv_time_s);

    for _ in 0..12 {
        let (pose_e, vel_e) = source_state(te);
        if !vec3_finite(pose_e.position) {
            break;
        }
        let diff = pose_e.position - listener_pos;
        let r = diff.length();
        if !r.is_finite() {
            break;
        }
        let g = (te + r / c) - recv_time_s;
        if g.abs() <= 1.0e-14 {
            break;
        }
        let safe_vel_e = if vec3_finite(vel_e) { vel_e } else { Vec3::ZERO };
        let v_sr = if r > 1.0e-12 { diff.dot(safe_vel_e) / r } else { 0.0 };
        // Safeguard derivative 1 + v_{s,r} / c >= 0.05 against transonic/supersonic inputs.
        let dg = (1.0 + v_sr / c).max(0.05);
        let next_te = (te - g / dg).clamp(t_min, recv_time_s);
        let step = (next_te - te).abs();
        te = next_te;
        if step <= 1.0e-15 {
            break;
        }
    }

    let (raw_pose, raw_vel_e) = source_state(te);
    let source_pose = if vec3_finite(raw_pose.position) { raw_pose } else { pose_now };
    let vel_e = if vec3_finite(raw_vel_e) { raw_vel_e } else { Vec3::ZERO };
    let diff = source_pose.position - listener_pos;
    let raw_dist = diff.length();
    let distance_m = if raw_dist.is_finite() { raw_dist } else { MIN_DISTANCE_M };
    let clamped_distance_m = if distance_m > MIN_DISTANCE_M { distance_m } else { MIN_DISTANCE_M };
    let direction_to_source =
        if distance_m > 1.0e-12 && vec3_finite(diff) { diff * (1.0 / distance_m) } else { Vec3::ZERO };
    let v_sr = direction_to_source.dot(vel_e);
    let v_lr = direction_to_source.dot(safe_listener_vel);
    let denom = (c + v_sr).max(0.05 * c);
    let doppler_ratio = ((c + v_lr).max(0.0)) / denom;
    let delay_rate = 1.0 - doppler_ratio;
    let delay_s = (recv_time_s - te).clamp(0.0, max_tau);

    RetardedSolution {
        emission_time_s: recv_time_s - delay_s,
        delay_s,
        distance_m,
        clamped_distance_m,
        direction_to_source,
        source_pose,
        source_radial_speed_m_s: v_sr,
        listener_radial_speed_m_s: v_lr,
        doppler_ratio,
        delay_rate,
    }
}

/// Convenience wrapper around [`solve_retarded_time`] for position/pose trajectories
/// `Fn(f64) -> Pose`, estimating instantaneous source velocity by central finite differences over
/// `±100 µs`.
#[must_use]
pub fn solve_retarded_time_from_poses(
    recv_time_s: f64,
    listener_pos: Vec3,
    listener_vel_m_s: Vec3,
    sound_speed_m_s: f64,
    max_delay_s: f64,
    source_pose_at: impl Fn(f64) -> Pose,
) -> RetardedSolution {
    solve_retarded_time(recv_time_s, listener_pos, listener_vel_m_s, sound_speed_m_s, max_delay_s, |te| {
        let pose = source_pose_at(te);
        let p_plus = source_pose_at(te + VELOCITY_FD_STEP_S).position;
        let p_minus = source_pose_at(te - VELOCITY_FD_STEP_S).position;
        let vel = (p_plus - p_minus) * (0.5 / VELOCITY_FD_STEP_S);
        (pose, vel)
    })
}

/// Broadband distance-attenuation scaling rule for [`DirectConfig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DistanceGainLaw {
    /// Physical SI acoustic pressure conversion: maps a [`SoundSource`]'s radiated power `W`
    /// (watts) to acoustic pressure `p(r) = sqrt(rho_0 * c / (4 * pi)) * sqrt(W) / r` (doubled for
    /// [`GainLaw::GroundPlane`]), normalised by `full_scale_pa` pascals (`1.0 Pa` = `0 dBFS` by
    /// default).
    PhysicalPressurePa {
        /// Acoustic pressure corresponding to `1.0` linear full-scale amplitude, pascals (`> 0`).
        full_scale_pa: f64,
    },
    /// Dimensionless `r_0 / r` spherical spreading relative to `ref_distance_m` (`1.0 m` default,
    /// so `gain(r_0) = 1.0` before air absorption and binaural panning).
    InverseDistance {
        /// Reference distance `r_0`, metres (`> 0`).
        ref_distance_m: f64,
    },
    /// Control-arm diagnostic for `SA-1`: erroneous `sqrt(r_0 / r)` amplitude law (`1 / r` in
    /// amplitude-squared intensity -> `3.0103 dB` per distance doubling instead of `6.0206 dB`).
    IntensityControl {
        /// Reference distance `r_0`, metres (`> 0`).
        ref_distance_m: f64,
    },
}

impl Default for DistanceGainLaw {
    fn default() -> Self {
        Self::PhysicalPressurePa { full_scale_pa: 1.0 }
    }
}

/// Configuration for `R1`–`R2` direct-sound, occlusion and diffraction propagation ([`DirectModel`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectConfig {
    /// Active audio propagation quality rung (`R0` off, `R1` free-field direct sound, `R2`
    /// 9-ray occlusion + slab transmission + nearest-edge Fresnel diffraction).
    pub rung: QualityRung,
    /// Atmospheric medium (temperature, relative humidity, pressure, sound speed).
    pub air: AirMedium,
    /// Binaural Woodworth + head-shadow shelf or stereo equal-power speaker panning.
    pub spatial_mode: SpatialMode,
    /// Effective spherical head radius for Woodworth ITD, metres (`0.1024 m` KEMAR default).
    pub head_radius_m: f64,
    /// Fractional delay-line interpolation rule (`Sinc16` default for `R1` direct sound; `Cubic`
    /// for lower-cost reflection taps).
    pub delay_kind: DelayKind,
    /// Distance-to-amplitude conversion rule.
    pub distance_law: DistanceGainLaw,
    /// Whether to apply ISO 9613-1 per-band air absorption (`true` in production; `false` only for
    /// air-free Doppler or `SA-1` control checks).
    pub enable_air_absorption: bool,
    /// Perpendicular ring radius for the 8 outer rays of the `R2` 9-ray occlusion bundle, metres
    /// (`0.15 m` default).
    pub occlusion_ring_radius_m: f64,
    /// Whether `R2` evaluates nearest-edge Fresnel diffraction (`true` in production; `false` is
    /// the `SA-4` geometric-shadow no-diffraction control arm).
    pub enable_diffraction: bool,
    /// Control-arm switch (`SA-4`): replaces `v = sqrt(2 N)` with the erroneous `v = sqrt(N)`
    /// (`false` in production; `true` reproduces the 3 dB deep-shadow error).
    pub use_sqrt_n_diffraction_control: bool,
    /// Maximum propagation delay supported per voice, samples (`<= MAX_DELAY_SAMPLES`).
    pub max_delay_samples: usize,
    /// Audio sample rate, hertz (`48 000 Hz` default).
    pub sample_rate_hz: u32,
    /// World-snapped reverberation probe grid spacing in metres (`2.0 m` default, `R3`–`R4`).
    pub probe_spacing_m: f64,
    /// Late-reverb wet send multiplier (`1.0` default, `R3`–`R4`).
    pub reverb_wet_scale: f64,
    /// Whether `R3`–`R4` casts the 256-ray Fibonacci echo & early-reflection fan (`true` default;
    /// `false` is the `SA-11` no-fan control arm).
    pub enable_echo_fan: bool,
    /// Maximum early-reflection / echo taps emitted per source (`8` default in `R3`, `<=
    /// MAX_ECHO_TAPS` = `16`).
    pub max_echo_taps: usize,
    /// Maximum ray distance for the 256-ray echo fan, metres (`200.0 m` default).
    pub echo_max_dist_m: f64,
    /// Minimum reflection tap delay, seconds (`0.0 s` default).
    pub min_echo_delay_s: f64,
    /// Flag gating `R4` diffracted early-reflection paths around foreground barriers (`false`
    /// default; active only when `rung == QualityRung::R4 && enable_r4_diffraction_paths`).
    pub enable_r4_diffraction_paths: bool,
    /// Whether fixed-point integer audibility culling (`TASK-S31-08`, `docs/research/audio.md` §7)
    /// silences sources below threshold / masking floor before `R2`–`R4` ray tracing (`false`
    /// default).
    pub enable_audibility_culling: bool,
    /// Threshold and integer masking-floor configuration used when `enable_audibility_culling` is
    /// `true`.
    pub audibility: AudibilityConfig,
    /// Atmospheric `(T, u)` medium coupling configuration (`TASK-S31-13`, `SA-13`; disabled by
    /// default so uncoupled straight-ray propagation is bit-identical).
    pub medium_coupling: MediumCouplingConfig,
}

impl Default for DirectConfig {
    fn default() -> Self {
        Self {
            rung: QualityRung::R1,
            air: AirMedium::standard_20c_70rh(),
            spatial_mode: SpatialMode::WoodworthHeadShadow,
            head_radius_m: WOODWORTH_HEAD_RADIUS_M,
            delay_kind: DelayKind::Sinc16,
            distance_law: DistanceGainLaw::default(),
            enable_air_absorption: true,
            occlusion_ring_radius_m: DEFAULT_OCCLUSION_RING_RADIUS_M,
            enable_diffraction: true,
            use_sqrt_n_diffraction_control: false,
            max_delay_samples: 48_000, // 1.0 s (~343 m) default; configurable up to 96 000 (2.0 s)
            sample_rate_hz: SAMPLE_RATE_HZ,
            probe_spacing_m: DEFAULT_PROBE_SPACING_M,
            reverb_wet_scale: 1.0,
            enable_echo_fan: true,
            max_echo_taps: DEFAULT_ECHO_TAPS,
            echo_max_dist_m: DEFAULT_ECHO_MAX_DIST_M,
            min_echo_delay_s: 0.0,
            enable_r4_diffraction_paths: false,
            enable_audibility_culling: false,
            audibility: AudibilityConfig::default(),
            medium_coupling: MediumCouplingConfig::default(),
        }
    }
}

impl DirectConfig {
    /// Validates all parameters of this [`DirectConfig`].
    ///
    /// # Errors
    /// Returns [`AudioError`] if `sample_rate_hz == 0`, `max_delay_samples > MAX_DELAY_SAMPLES`,
    /// `head_radius_m` or `occlusion_ring_radius_m` is negative/non-finite, or `distance_law`
    /// carries a non-positive/non-finite reference scale.
    pub fn validate(&self) -> Result<(), AudioError> {
        if self.sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz: self.sample_rate_hz });
        }
        if matches!(self.spatial_mode, SpatialMode::Hrtf(_) | SpatialMode::AmbisonicDirect(_))
            && self.sample_rate_hz != SAMPLE_RATE_HZ
        {
            return Err(AudioError::InvalidHrtfDataset {
                reason: "HRTF and ambisonic spatialisation require 48 000 Hz sample rate",
            });
        }
        if self.max_delay_samples > MAX_DELAY_SAMPLES {
            return Err(AudioError::DelayTooLong {
                requested_samples: self.max_delay_samples,
                max_samples: MAX_DELAY_SAMPLES,
            });
        }
        if !(self.head_radius_m.is_finite() && (0.0..=1.0).contains(&self.head_radius_m)) {
            return Err(AudioError::InvalidAirMedium { field: "head_radius_m", value: self.head_radius_m });
        }
        if !(self.occlusion_ring_radius_m.is_finite() && (0.0..=10.0).contains(&self.occlusion_ring_radius_m))
        {
            return Err(AudioError::InvalidAirMedium {
                field: "occlusion_ring_radius_m",
                value: self.occlusion_ring_radius_m,
            });
        }
        if !(self.probe_spacing_m.is_finite() && (0.5..=32.0).contains(&self.probe_spacing_m)) {
            return Err(AudioError::InvalidAirMedium {
                field: "probe_spacing_m",
                value: self.probe_spacing_m,
            });
        }
        if !(self.reverb_wet_scale.is_finite() && (0.0..=10.0).contains(&self.reverb_wet_scale)) {
            return Err(AudioError::InvalidAirMedium {
                field: "reverb_wet_scale",
                value: self.reverb_wet_scale,
            });
        }
        if self.max_echo_taps > MAX_ECHO_TAPS {
            return Err(AudioError::InvalidAirMedium {
                field: "max_echo_taps",
                value: self.max_echo_taps as f64,
            });
        }
        if !(self.echo_max_dist_m.is_finite() && (0.5..=2_000.0).contains(&self.echo_max_dist_m)) {
            return Err(AudioError::InvalidAirMedium {
                field: "echo_max_dist_m",
                value: self.echo_max_dist_m,
            });
        }
        if !(self.min_echo_delay_s.is_finite() && self.min_echo_delay_s >= 0.0) {
            return Err(AudioError::InvalidAirMedium {
                field: "min_echo_delay_s",
                value: self.min_echo_delay_s,
            });
        }
        self.medium_coupling.validate()?;
        if let Err(err) = self.audibility.validate() {
            return match err {
                SourceTreeError::InvalidCutConfig { field, value } => {
                    Err(AudioError::InvalidAirMedium { field, value })
                }
                _ => Err(AudioError::InvalidAirMedium { field: "audibility", value: 0.0 }),
            };
        }
        match self.distance_law {
            DistanceGainLaw::PhysicalPressurePa { full_scale_pa } => {
                if !(full_scale_pa.is_finite() && full_scale_pa > 0.0) {
                    return Err(AudioError::InvalidAirMedium {
                        field: "full_scale_pa",
                        value: full_scale_pa,
                    });
                }
            }
            DistanceGainLaw::InverseDistance { ref_distance_m }
            | DistanceGainLaw::IntensityControl { ref_distance_m } => {
                if !(ref_distance_m.is_finite() && ref_distance_m > 0.0) {
                    return Err(AudioError::InvalidAirMedium {
                        field: "ref_distance_m",
                        value: ref_distance_m,
                    });
                }
            }
        }
        Ok(())
    }

    /// Matching [`RenderConfig`] for [`crate::AudioRenderer`] (`OctaveShelf` calibrated 8-band air
    /// filter and negative-time source pre-rolling enabled).
    #[must_use]
    pub const fn render_config(&self) -> RenderConfig {
        let max_echo_taps = match self.rung {
            QualityRung::R3 | QualityRung::R4 => self.max_echo_taps,
            QualityRung::R0 | QualityRung::R1 | QualityRung::R2 => 0,
        };
        RenderConfig {
            sample_rate_hz: self.sample_rate_hz,
            ramp_samples: DEFAULT_RAMP_SAMPLES,
            max_delay_samples: self.max_delay_samples,
            threads: 1,
            track_late_ticks: false,
            band_filter: BandFilterKind::OctaveShelf,
            pre_roll_sources: true,
            max_echo_taps,
        }
    }

    /// Returns a copy of this configuration with `spatial_mode` set for `(self.rung, output_mode)`.
    #[must_use]
    pub const fn with_output_mode(mut self, output_mode: AudioOutputMode) -> Self {
        self.spatial_mode = output_mode.spatial_mode_for(self.rung, self.sample_rate_hz);
        self
    }
}

/// Stateless `R1`–`R4` control-plane evaluator turning world trajectories and voxel occlusion into
/// per-tick [`TickSnapshot`]s for [`crate::AudioRenderer`].
#[derive(Clone, Debug)]
pub struct DirectModel {
    config: DirectConfig,
    hrtf: Option<Arc<HrtfSet>>,
    world: Option<Arc<AcousticWorld>>,
    probe_field: Option<Arc<ProbeField>>,
    source_tree: Option<Arc<SourceTree>>,
    medium: Option<Arc<AcousticMediumField>>,
    diffuse_send: f64,
}

impl PartialEq for DirectModel {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.hrtf == other.hrtf
            && self.diffuse_send == other.diffuse_send
            && self.world.as_ref().map(Arc::as_ptr) == other.world.as_ref().map(Arc::as_ptr)
            && self.probe_field.as_ref().map(Arc::as_ptr) == other.probe_field.as_ref().map(Arc::as_ptr)
            && self.source_tree.as_ref().map(Arc::as_ptr) == other.source_tree.as_ref().map(Arc::as_ptr)
            && self.medium.as_ref().map(Arc::as_ptr) == other.medium.as_ref().map(Arc::as_ptr)
    }
}

impl DirectModel {
    /// Validates `config` and constructs a [`DirectModel`] (attaching [`default_hrtf_set`] when
    /// `config.spatial_mode` uses HRTF or ambisonic spatialisation).
    ///
    /// # Errors
    /// Propagates any [`AudioError`] from [`DirectConfig::validate`].
    pub fn try_new(config: DirectConfig) -> Result<Self, AudioError> {
        config.validate()?;
        let hrtf = match config.spatial_mode {
            SpatialMode::Hrtf(_) => Some(default_hrtf_set()),
            SpatialMode::AmbisonicDirect(_) => {
                let _ = crate::default_ambisonic_decoders();
                Some(default_hrtf_set())
            }
            SpatialMode::WoodworthHeadShadow | SpatialMode::EqualPower | SpatialMode::WoodworthNoShelf => {
                None
            }
        };
        Ok(Self {
            config,
            hrtf,
            world: None,
            probe_field: None,
            source_tree: None,
            medium: None,
            diffuse_send: 0.0,
        })
    }

    /// Validates `config` and constructs a [`DirectModel`] bound to an [`AcousticWorld`] for `R2`
    /// occlusion, transmission and diffraction tracing.
    ///
    /// # Errors
    /// Propagates any [`AudioError`] from [`Self::try_new`].
    pub fn try_with_world(config: DirectConfig, world: Arc<AcousticWorld>) -> Result<Self, AudioError> {
        Ok(Self::try_new(config)?.with_world(world))
    }

    /// Validates `config` and constructs a [`DirectModel`] bound to a caller-supplied `48 000 Hz`
    /// [`HrtfSet`] (`SA-5` custom / resampled KEMAR or planted-control datasets).
    ///
    /// # Errors
    /// Returns [`AudioError`] if `config` fails validation, `hrtf.sample_rate_hz() !=
    /// config.sample_rate_hz`, or `config.spatial_mode` requests an [`crate::AmbisonicOrder`] that
    /// `hrtf` has too few distinct directions to support.
    pub fn try_with_hrtf(config: DirectConfig, hrtf: Arc<HrtfSet>) -> Result<Self, AudioError> {
        config.validate()?;
        if hrtf.sample_rate_hz() != config.sample_rate_hz {
            return Err(AudioError::InvalidHrtfDataset {
                reason: "HrtfSet sample rate does not match DirectConfig sample_rate_hz",
            });
        }
        if let SpatialMode::AmbisonicDirect(order) = config.spatial_mode {
            crate::AmbisonicDecoder::fit_from_hrtf(&hrtf, order, crate::DEFAULT_SH_RIDGE_LAMBDA)?;
        }
        Ok(Self {
            config,
            hrtf: Some(hrtf),
            world: None,
            probe_field: None,
            source_tree: None,
            medium: None,
            diffuse_send: 0.0,
        })
    }

    /// Attaches or replaces the [`AcousticWorld`] used in [`QualityRung::R2`] and
    /// [`QualityRung::R3`].
    #[must_use]
    pub fn with_world(mut self, world: Arc<AcousticWorld>) -> Self {
        self.world = Some(world);
        self
    }

    /// Replaces or clears the [`AcousticWorld`] in place.
    pub fn set_world(&mut self, world: Option<Arc<AcousticWorld>>) {
        self.world = world;
    }

    /// Attaches or replaces the world-snapped [`ProbeField`] used in [`QualityRung::R3`].
    #[must_use]
    pub fn with_probe_field(mut self, field: Arc<ProbeField>) -> Self {
        self.probe_field = Some(field);
        self
    }

    /// Replaces or clears the [`ProbeField`] in place.
    pub fn set_probe_field(&mut self, field: Option<Arc<ProbeField>>) {
        self.probe_field = field;
    }

    /// Attached [`ProbeField`], if any.
    #[must_use]
    pub fn probe_field(&self) -> Option<&Arc<ProbeField>> {
        self.probe_field.as_ref()
    }

    /// Attaches or replaces the world-snapped [`SourceTree`].
    #[must_use]
    pub fn with_source_tree(mut self, tree: Arc<SourceTree>) -> Self {
        self.source_tree = Some(tree);
        self
    }

    /// Replaces or clears the attached [`SourceTree`] in place.
    pub fn set_source_tree(&mut self, tree: Option<Arc<SourceTree>>) {
        self.source_tree = tree;
    }

    /// Attached [`SourceTree`], if any.
    #[must_use]
    pub fn source_tree(&self) -> Option<&Arc<SourceTree>> {
        self.source_tree.as_ref()
    }

    /// Attaches or replaces the atmospheric `(T, u)` [`AcousticMediumField`] used for curved
    /// geometric-acoustics ray tracing (`TASK-S31-13`, `SA-13`).
    #[must_use]
    pub fn with_medium(mut self, medium: Arc<AcousticMediumField>) -> Self {
        self.medium = Some(medium);
        self
    }

    /// Replaces or clears the attached [`AcousticMediumField`] in place.
    pub fn set_medium(&mut self, medium: Option<Arc<AcousticMediumField>>) {
        self.medium = medium;
    }

    /// Attached [`AcousticMediumField`], if any.
    #[must_use]
    pub fn medium(&self) -> Option<&Arc<AcousticMediumField>> {
        self.medium.as_ref()
    }

    /// Evaluates the attached [`SourceTree`]'s world-snapped unshadowed cut at `listener_pos`.
    ///
    /// # Errors
    /// Propagates [`SourceTreeError`] if `cut_config` is invalid.
    pub fn evaluate_source_tree_cut(
        &self,
        listener_pos: Vec3,
        cut_config: &SourceCutConfig,
    ) -> Result<Option<SourceCutResult>, SourceTreeError> {
        let Some(tree) = self.source_tree.as_deref() else {
            return Ok(None);
        };
        let air = if self.config.enable_air_absorption { Some(&self.config.air) } else { None };
        tree.evaluate_cut(listener_pos, cut_config, air, self.config.air.sound_speed_m_s()).map(Some)
    }

    /// Builds and attaches a [`ProbeField`] over `bounds` from the attached [`AcousticWorld`].
    ///
    /// # Errors
    /// Returns [`AudioError`] if the grid spans more than [`crate::MAX_PROBE_GRID_PROBES`].
    pub fn build_probe_field(
        &mut self,
        bounds: &cav_core::voxel::Aabb,
        threads: usize,
    ) -> Result<(), AudioError> {
        let Some(world) = self.world.as_deref() else {
            self.probe_field = None;
            return Ok(());
        };
        let cfg = ProbeFieldConfig {
            spacing_m: self.config.probe_spacing_m,
            origin: Vec3::ZERO,
            trace: ProbeTraceConfig {
                threads: threads.max(1),
                enable_air_absorption: self.config.enable_air_absorption,
                ..ProbeTraceConfig::default()
            },
        };
        let field = ProbeField::build(world, &self.config.air, cfg, bounds)?;
        self.probe_field = Some(Arc::new(field));
        Ok(())
    }

    /// Switches the active [`QualityRung`] in place.
    pub const fn set_rung(&mut self, rung: QualityRung) {
        self.config.rung = rung;
    }

    /// Replaces the active [`SpatialMode`], attaching [`default_hrtf_set`] if needed at `48 000 Hz`.
    pub fn set_spatial_mode(&mut self, spatial_mode: SpatialMode) {
        self.config.spatial_mode = spatial_mode;
        if matches!(spatial_mode, SpatialMode::Hrtf(_) | SpatialMode::AmbisonicDirect(_))
            && self.config.sample_rate_hz == SAMPLE_RATE_HZ
            && self.hrtf.is_none()
        {
            if matches!(spatial_mode, SpatialMode::AmbisonicDirect(_)) {
                let _ = crate::default_ambisonic_decoders();
            }
            self.hrtf = Some(default_hrtf_set());
        }
    }

    /// Updates both [`QualityRung`] and [`AudioOutputMode`] together so spatialisation matches the
    /// rung and playback device (`Headphones` vs `Speakers`).
    pub fn set_rung_and_output_mode(&mut self, rung: QualityRung, output_mode: AudioOutputMode) {
        self.config.rung = rung;
        self.set_spatial_mode(output_mode.spatial_mode_for(rung, self.config.sample_rate_hz));
    }

    /// Extracts deterministic listener, source, ray, and probe markers for 3-D debug overlays
    /// (`TASK-S31-11`).
    #[must_use]
    pub fn build_debug_overlay(
        &self,
        sources: &[SoundSource],
        listener_pose: Pose,
        source_pose_at: impl Fn(&SoundSource) -> Pose,
        body_pose_at: impl Fn(u64) -> Pose,
        include_rays: bool,
        include_probes: bool,
    ) -> AudioDebugSnapshot {
        let mut snap = AudioDebugSnapshot {
            listener_pos: listener_pose.position,
            listener_forward: listener_pose.rotation.rotate(Vec3::Y).normalised(),
            listener_right: listener_pose.rotation.rotate(Vec3::X).normalised(),
            sources: Vec::new(),
            rays: Vec::new(),
            probes: Vec::new(),
        };

        if include_rays {
            let kept_sources: Option<Vec<bool>> = if self.config.enable_audibility_culling {
                let mut items = Vec::with_capacity(sources.len());
                for src in sources {
                    let sp = source_pose_at(src);
                    let d = (sp.position - listener_pose.position).length();
                    let factor = match src.gain_law() {
                        GainLaw::FreeField => 1.0,
                        GainLaw::GroundPlane => 4.0,
                    };
                    let ear = src.ear_power_watts();
                    let band_power_watts = std::array::from_fn(|b| ear[b] * factor);
                    items.push(AudibilityItemInput {
                        band_power_watts,
                        distance_m: d,
                        tl_lower_bound_db: [0.0; EAR_BANDS],
                    });
                }
                cull_audibility(
                    &items,
                    &self.config.air,
                    self.config.enable_air_absorption,
                    &self.config.audibility,
                )
                .ok()
                .map(|r| r.kept)
            } else {
                None
            };

            let echo_cfg = EchoFanConfig {
                rays: ECHO_FAN_RAYS,
                max_dist_m: self.config.echo_max_dist_m,
                hist_bin_m: DEFAULT_ECHO_HIST_BIN_M,
                min_delay_s: self.config.min_echo_delay_s,
                min_cluster_rays: 1,
                max_taps_per_source: self.config.max_echo_taps,
                use_coarse_normals: true,
                enable_r4_diffraction_paths: self.config.rung == QualityRung::R4
                    && self.config.enable_r4_diffraction_paths,
            };
            let mut stats = OcclusionStats::default();
            let echo_fan = if matches!(self.config.rung, QualityRung::R3 | QualityRung::R4)
                && self.config.enable_echo_fan
                && self.config.max_echo_taps > 0
                && let Some(world) = self.world.as_deref()
            {
                let step = (echo_cfg.rays / 64).max(1);
                for idx in (0..echo_cfg.rays).step_by(step) {
                    if snap.rays.len() >= MAX_AUDIO_OVERLAY_RAYS {
                        break;
                    }
                    let dir = fibonacci_sphere_direction(idx, echo_cfg.rays);
                    if let Some(hit) = world.cast_closest(
                        listener_pose.position,
                        dir,
                        echo_cfg.max_dist_m,
                        &body_pose_at,
                        &mut stats,
                    ) {
                        let d = hit.distance();
                        if d.is_finite() && d > 1.0e-4 {
                            snap.rays.push(AudioDebugRay {
                                start: listener_pose.position,
                                end: listener_pose.position + dir * d,
                                kind: AudioDebugRayKind::EchoFanHit,
                            });
                        }
                    }
                }
                trace_echo_fan(
                    world,
                    &self.config.air,
                    listener_pose.position,
                    &echo_cfg,
                    &body_pose_at,
                    &mut stats,
                )
                .ok()
            } else {
                None
            };

            let c = self.config.air.sound_speed_m_s();
            let max_delay_m =
                ((self.config.max_delay_samples as f64) / f64::from(self.config.sample_rate_hz)) * c;
            for (src_idx, src) in sources.iter().take(crate::MAX_SOURCES).enumerate() {
                let sp = source_pose_at(src);
                let culled = kept_sources.as_ref().is_some_and(|k| !k[src_idx]);
                let mut occluded = false;

                if !culled && self.config.rung != QualityRung::R0 {
                    if matches!(self.config.rung, QualityRung::R2 | QualityRung::R3 | QualityRung::R4)
                        && let Some(world) = self.world.as_deref()
                    {
                        let occ_res = trace_occlusion_and_diffraction(
                            world,
                            sp.position,
                            listener_pose.position,
                            self.config.occlusion_ring_radius_m,
                            c,
                            self.config.enable_diffraction,
                            self.config.use_sqrt_n_diffraction_control,
                            &body_pose_at,
                        );
                        occluded = occ_res.blocked_rays > 0;
                        if snap.rays.len() < MAX_AUDIO_OVERLAY_RAYS {
                            snap.rays.push(AudioDebugRay {
                                start: sp.position,
                                end: listener_pose.position,
                                kind: if occluded {
                                    AudioDebugRayKind::DirectOccluded
                                } else {
                                    AudioDebugRayKind::DirectClear
                                },
                            });
                        }
                        if let Some(diff) = occ_res.diffraction
                            && snap.rays.len() + 2 <= MAX_AUDIO_OVERLAY_RAYS
                        {
                            snap.rays.push(AudioDebugRay {
                                start: sp.position,
                                end: diff.edge_point,
                                kind: AudioDebugRayKind::Diffraction,
                            });
                            snap.rays.push(AudioDebugRay {
                                start: diff.edge_point,
                                end: listener_pose.position,
                                kind: AudioDebugRayKind::Diffraction,
                            });
                        }
                        if let Some(fan) = echo_fan.as_ref() {
                            let taps = trace_echo_taps_for_source(
                                world,
                                &self.config.air,
                                fan,
                                sp.position,
                                listener_pose.position,
                                max_delay_m,
                                self.config.enable_air_absorption,
                                &echo_cfg,
                                &body_pose_at,
                                &mut stats,
                            );
                            for tap in taps {
                                if snap.rays.len() + 2 > MAX_AUDIO_OVERLAY_RAYS {
                                    break;
                                }
                                snap.rays.push(AudioDebugRay {
                                    start: sp.position,
                                    end: tap.reflection_point,
                                    kind: AudioDebugRayKind::EchoReflection,
                                });
                                snap.rays.push(AudioDebugRay {
                                    start: tap.reflection_point,
                                    end: listener_pose.position,
                                    kind: AudioDebugRayKind::EchoReflection,
                                });
                            }
                        }
                    } else if snap.rays.len() < MAX_AUDIO_OVERLAY_RAYS {
                        snap.rays.push(AudioDebugRay {
                            start: sp.position,
                            end: listener_pose.position,
                            kind: AudioDebugRayKind::DirectClear,
                        });
                    }
                }

                snap.sources.push(AudioDebugSource {
                    id: src.id().0,
                    position: sp.position,
                    culled,
                    occluded,
                    power_watts: src.total_ear_power_watts(),
                });
            }
        }

        if include_probes && let Some(pf) = self.probe_field.as_deref() {
            let spacing = pf.config().spacing_m;
            for probe in pf.probes().values().take(MAX_AUDIO_OVERLAY_PROBES) {
                let t60_mid_s = 0.5 * (probe.t60_s[3] + probe.t60_s[4]);
                snap.probes.push(AudioDebugProbe {
                    position: probe.position,
                    cell_size_m: spacing,
                    t60_mid_s,
                    in_solid: probe.in_solid,
                });
            }
        }

        snap
    }

    /// Sets the linear diffuse-field ambisonic send gain (`>= 0.0`, `0.0` default) stamped onto
    /// emitted [`BinauralParams`] for `R3` / `SA-7` diffuse-bus rendering.
    #[must_use]
    pub fn with_diffuse_send(mut self, diffuse_send: f64) -> Self {
        self.diffuse_send = if diffuse_send.is_finite() && diffuse_send > 0.0 { diffuse_send } else { 0.0 };
        self
    }

    /// Attached [`HrtfSet`], if any.
    #[must_use]
    pub fn hrtf(&self) -> Option<&Arc<HrtfSet>> {
        self.hrtf.as_ref()
    }

    /// Attached [`AcousticWorld`], if any.
    #[must_use]
    pub fn world(&self) -> Option<&Arc<AcousticWorld>> {
        self.world.as_ref()
    }

    /// Active [`DirectConfig`].
    #[must_use]
    pub const fn config(&self) -> &DirectConfig {
        &self.config
    }

    /// Free-field excess propagation level `20 lg(r_0 / r) - alpha(f) * r` (`dB` re `r_0 = 1 m`)
    /// in this model's [`AirMedium`].
    ///
    /// # Errors
    /// Propagates [`AudioError::InvalidAirMedium`] if `distance_m` or `frequency_hz` is invalid.
    pub fn free_field_level_db(&self, distance_m: f64, frequency_hz: f64) -> Result<f64, AudioError> {
        if self.config.enable_air_absorption {
            self.config.air.free_field_level_db(distance_m, frequency_hz)
        } else {
            if !(distance_m.is_finite() && distance_m >= 0.0) {
                return Err(AudioError::InvalidAirMedium { field: "distance_m", value: distance_m });
            }
            let r = if distance_m > MIN_DISTANCE_M { distance_m } else { MIN_DISTANCE_M };
            Ok(20.0 * cav_core::acoustics::portable_log10(REFERENCE_DISTANCE_M / r))
        }
    }

    /// Computes one `1 024`-sample [`TickSnapshot`] at `tick` on `clock` for `sources`, evaluating
    /// retarded emission times, Doppler delay derivatives, Woodworth ITDs, `1 / r` distance gains,
    /// directivity, ISO 9613-1 band absorption, head-shadow shelf targets, and (in `R2`) 9-ray
    /// occlusion, slab transmission and nearest-edge Fresnel diffraction.
    #[must_use]
    pub fn build_tick_snapshot(
        &self,
        clock: &SampleClock,
        tick: ControlTick,
        sources: &[SoundSource],
        listener_pose_at: impl Fn(f64) -> Pose,
        source_pose_at: impl Fn(&SoundSource, f64) -> Pose,
    ) -> TickSnapshot {
        self.build_tick_snapshot_with_bodies(
            clock,
            tick,
            sources,
            listener_pose_at,
            source_pose_at,
            |_, _| Pose::at(Vec3::ZERO),
        )
        .0
    }

    /// Like [`Self::build_tick_snapshot`], additionally supplying dynamic [`crate::BodyOccluder`]
    /// poses `(body_id, t_audio) -> Pose` and returning [`OcclusionStats`] (`SA-3`, `SA-4`,
    /// measured CPU ray cost).
    #[must_use]
    pub fn build_tick_snapshot_with_bodies(
        &self,
        clock: &SampleClock,
        tick: ControlTick,
        sources: &[SoundSource],
        listener_pose_at: impl Fn(f64) -> Pose,
        source_pose_at: impl Fn(&SoundSource, f64) -> Pose,
        body_pose_at: impl Fn(u64, f64) -> Pose,
    ) -> (TickSnapshot, OcclusionStats) {
        let sr = f64::from(self.config.sample_rate_hz);
        let c = self.config.air.sound_speed_m_s();
        let max_delay_f = self.config.max_delay_samples as f64;
        let max_delay_s = max_delay_f / sr;
        let tick_start_sample = tick.sample_start();
        let t_tick = clock.sample_seconds(tick_start_sample);
        let listener_pose = listener_pose_at(t_tick);

        // Pre-sample listener pose & velocity at all 9 internal 128-sample block boundaries.
        let mut knot_times = [0.0; BLOCKS_PER_TICK + 1];
        let mut listener_poses = [Pose::at(Vec3::ZERO); BLOCKS_PER_TICK + 1];
        let mut listener_vels = [Vec3::ZERO; BLOCKS_PER_TICK + 1];
        for k in 0..=BLOCKS_PER_TICK {
            let sample_k = tick_start_sample + ((k * BLOCK_LEN) as u64);
            let t_k = clock.sample_seconds(sample_k);
            knot_times[k] = t_k;
            listener_poses[k] = listener_pose_at(t_k);
            let p_plus = listener_pose_at(t_k + VELOCITY_FD_STEP_S).position;
            let p_minus = listener_pose_at(t_k - VELOCITY_FD_STEP_S).position;
            listener_vels[k] = (p_plus - p_minus) * (0.5 / VELOCITY_FD_STEP_S);
        }

        let mut total_stats = OcclusionStats::default();
        let mut source_params = Vec::with_capacity(sources.len());

        if self.config.rung == QualityRung::R0 {
            for src in sources {
                let mut p = SourceParams::unity(src.id());
                p.gain = 0.0;
                source_params.push(p);
            }
            return (
                TickSnapshot {
                    tick,
                    listener_pose,
                    sources: source_params,
                    events: Vec::new(),
                    reverb: None,
                },
                total_stats,
            );
        }

        let tick_reverb = if matches!(self.config.rung, QualityRung::R3 | QualityRung::R4) {
            let mut rev = self.probe_field.as_deref().map_or_else(ReverbParams::dry, |pf| {
                pf.sample_trilinear(listener_poses[BLOCKS_PER_TICK / 2].position)
            });
            rev.wet_gain *= self.config.reverb_wet_scale;
            Some(rev)
        } else {
            None
        };
        let effective_diffuse_send = if self.diffuse_send > 0.0 {
            self.diffuse_send
        } else if tick_reverb.is_some_and(|r| r.wet_gain > 0.0) {
            1.0
        } else {
            0.0
        };

        let echo_cfg = EchoFanConfig {
            rays: ECHO_FAN_RAYS,
            max_dist_m: self.config.echo_max_dist_m,
            hist_bin_m: DEFAULT_ECHO_HIST_BIN_M,
            min_delay_s: self.config.min_echo_delay_s,
            min_cluster_rays: 1,
            max_taps_per_source: self.config.max_echo_taps,
            use_coarse_normals: true,
            enable_r4_diffraction_paths: self.config.rung == QualityRung::R4
                && self.config.enable_r4_diffraction_paths,
        };
        let mid_pose_tick = listener_poses[BLOCKS_PER_TICK / 2];
        let mid_time_tick = knot_times[BLOCKS_PER_TICK / 2];

        let kept_sources: Option<Vec<bool>> = if self.config.enable_audibility_culling {
            let mut items = Vec::with_capacity(sources.len());
            for src in sources {
                let sp = source_pose_at(src, mid_time_tick);
                let d = (sp.position - mid_pose_tick.position).length();
                let factor = match src.gain_law() {
                    GainLaw::FreeField => 1.0,
                    GainLaw::GroundPlane => 4.0,
                };
                let ear = src.ear_power_watts();
                let band_power_watts = std::array::from_fn(|b| ear[b] * factor);
                items.push(AudibilityItemInput {
                    band_power_watts,
                    distance_m: d,
                    tl_lower_bound_db: [0.0; EAR_BANDS],
                });
            }
            cull_audibility(
                &items,
                &self.config.air,
                self.config.enable_air_absorption,
                &self.config.audibility,
            )
            .ok()
            .map(|r| r.kept)
        } else {
            None
        };
        let any_audible = kept_sources.as_ref().is_none_or(|k| k.iter().any(|&v| v));

        let echo_fan = if any_audible
            && matches!(self.config.rung, QualityRung::R3 | QualityRung::R4)
            && self.config.enable_echo_fan
            && self.config.max_echo_taps > 0
            && let Some(world) = self.world.as_deref()
        {
            trace_echo_fan(
                world,
                &self.config.air,
                mid_pose_tick.position,
                &echo_cfg,
                &|body_id| body_pose_at(body_id, mid_time_tick),
                &mut total_stats,
            )
            .ok()
        } else {
            None
        };

        for (src_idx, src) in sources.iter().enumerate() {
            if kept_sources.as_ref().is_some_and(|k| !k[src_idx]) {
                total_stats.culled_sources += 1;
                let mut culled_params = SourceParams::unity(src.id());
                culled_params.gain = 0.0;
                source_params.push(culled_params);
                continue;
            }
            let mut centre_delays = [0.0; BLOCKS_PER_TICK + 1];
            let mut centre_rates = [0.0; BLOCKS_PER_TICK + 1];
            let mut itd_samples = [0.0; BLOCKS_PER_TICK + 1];
            let mut dist_gains = [0.0; BLOCKS_PER_TICK + 1];
            let mut dist_rates = [0.0; BLOCKS_PER_TICK + 1];
            let mut mid_sol = None;

            let base_scale = self.source_numerator_scale(src);

            for k in 0..=BLOCKS_PER_TICK {
                let sol = solve_retarded_time_from_poses(
                    knot_times[k],
                    listener_poses[k].position,
                    listener_vels[k],
                    c,
                    max_delay_s,
                    |te| source_pose_at(src, te),
                );
                if k == BLOCKS_PER_TICK / 2 {
                    mid_sol = Some(sol);
                }
                centre_delays[k] = (sol.delay_s * sr).clamp(0.0, max_delay_f);
                centre_rates[k] = sol.delay_rate;

                let dir_from_source = Vec3::new(
                    -sol.direction_to_source.x,
                    -sol.direction_to_source.y,
                    -sol.direction_to_source.z,
                );
                let local_from_source = sol.source_pose.rotation.conjugate().rotate(dir_from_source);
                let directivity = src.directivity().amplitude_factor(local_from_source);

                let (g_dist, dg_per_sample) = self.evaluate_distance_gain_and_rate(
                    base_scale * directivity,
                    sol.distance_m,
                    sol.clamped_distance_m,
                    sol.delay_rate,
                    c,
                    sr,
                );
                dist_gains[k] = g_dist;
                dist_rates[k] = dg_per_sample;

                let u_k = lateral_coordinate(listener_poses[k], sol.direction_to_source);
                itd_samples[k] = self.itd_samples_for(listener_poses[k], sol.direction_to_source, u_k, c, sr);
            }

            let rep = mid_sol.expect("BLOCKS_PER_TICK / 2 visited");
            let mid_pose = listener_poses[BLOCKS_PER_TICK / 2];
            let mid_time = knot_times[BLOCKS_PER_TICK / 2];
            let mut arrival_dir_to_source = rep.direction_to_source;
            let mut eff_dist_m = rep.clamped_distance_m;
            let mut shadowed_by_medium = false;
            let mut curved_clear_over_world = false;

            if self.config.medium_coupling.control == CurvedRayControl::NonZeroOffResidueControl {
                for delay in &mut centre_delays {
                    *delay = (*delay + 1.0e-6).clamp(0.0, max_delay_f);
                }
            } else if self.config.medium_coupling.enabled
                && let Some(medium) = self.medium.as_deref()
                && !medium.is_uniform_quiescent(self.config.air.temperature_c())
                && rep.distance_m >= self.config.medium_coupling.min_distance_m
                && medium.max_gradient_s() >= self.config.medium_coupling.gradient_threshold_s
            {
                let ray_cfg = self.config.medium_coupling.ray_config(rep.distance_m * 2.5 + 20.0);
                if let Ok(outcome) = solve_curved_eigenray_outcome(
                    medium,
                    self.world.as_deref(),
                    rep.source_pose.position,
                    mid_pose.position,
                    &|body_id| body_pose_at(body_id, mid_time),
                    &ray_cfg,
                    &mut total_stats,
                ) {
                    match outcome {
                        EigenrayOutcome::Converged(eigen) => {
                            let delta_samples = (eigen.travel_time_s - rep.delay_s) * sr;
                            for k in 0..=BLOCKS_PER_TICK {
                                centre_delays[k] = (centre_delays[k] + delta_samples).clamp(0.0, max_delay_f);
                                let u_k = lateral_coordinate(listener_poses[k], eigen.direction_to_source);
                                itd_samples[k] = self.itd_samples_for(
                                    listener_poses[k],
                                    eigen.direction_to_source,
                                    u_k,
                                    c,
                                    sr,
                                );
                            }
                            arrival_dir_to_source = eigen.direction_to_source;
                            eff_dist_m = eigen.path_length_m.max(MIN_DISTANCE_M);
                            curved_clear_over_world = self.world.is_some();
                        }
                        EigenrayOutcome::Shadowed => {
                            shadowed_by_medium = true;
                            dist_gains = [0.0; BLOCKS_PER_TICK + 1];
                            dist_rates = [0.0; BLOCKS_PER_TICK + 1];
                        }
                        EigenrayOutcome::Blocked => {
                            if self.world.is_none() {
                                shadowed_by_medium = true;
                                dist_gains = [0.0; BLOCKS_PER_TICK + 1];
                                dist_rates = [0.0; BLOCKS_PER_TICK + 1];
                            }
                        }
                        EigenrayOutcome::OutOfRange => {}
                    }
                }
            }

            let itd_rates = knot_derivatives_per_sample(&itd_samples);
            let mut left_delay_knots = [(0.0, 0.0); BLOCKS_PER_TICK + 1];
            let mut right_delay_knots = [(0.0, 0.0); BLOCKS_PER_TICK + 1];
            let mut distance_gain_knots = [(0.0, 0.0); BLOCKS_PER_TICK + 1];
            for k in 0..=BLOCKS_PER_TICK {
                let tl = (centre_delays[k] + 0.5 * itd_samples[k]).clamp(0.0, max_delay_f);
                let tr = (centre_delays[k] - 0.5 * itd_samples[k]).clamp(0.0, max_delay_f);
                left_delay_knots[k] = (tl, centre_rates[k] + 0.5 * itd_rates[k]);
                right_delay_knots[k] = (tr, centre_rates[k] - 0.5 * itd_rates[k]);
                distance_gain_knots[k] = (dist_gains[k], dist_rates[k]);
            }

            let u_mid = lateral_coordinate(mid_pose, arrival_dir_to_source);

            let mut band_gains = if shadowed_by_medium {
                [0.0; EAR_BANDS]
            } else if self.config.enable_air_absorption {
                self.config.air.band_air_absorption_gains(eff_dist_m)
            } else {
                [1.0; EAR_BANDS]
            };

            let (left_shelf_gains, right_shelf_gains, spatialiser) =
                self.spatial_terms_for(mid_pose, arrival_dir_to_source, u_mid);

            let mut diffraction_params = None;
            if !curved_clear_over_world
                && matches!(self.config.rung, QualityRung::R2 | QualityRung::R3 | QualityRung::R4)
                && let Some(world) = self.world.as_deref()
            {
                let occ_res = trace_occlusion_and_diffraction(
                    world,
                    rep.source_pose.position,
                    mid_pose.position,
                    self.config.occlusion_ring_radius_m,
                    c,
                    self.config.enable_diffraction,
                    self.config.use_sqrt_n_diffraction_control,
                    &|body_id| body_pose_at(body_id, mid_time),
                );
                total_stats.add_assign(&occ_res.stats);
                for b in 0..EAR_BANDS {
                    band_gains[b] *= occ_res.transmission_gains[b];
                }

                if let Some(diff) = occ_res.diffraction {
                    let diff_dist_m = rep.clamped_distance_m + diff.path_diff_m;
                    let diff_air = if self.config.enable_air_absorption {
                        self.config.air.band_air_absorption_gains(diff_dist_m)
                    } else {
                        [1.0; EAR_BANDS]
                    };
                    let mut diff_bands = [0.0; EAR_BANDS];
                    for b in 0..EAR_BANDS {
                        diff_bands[b] = diff_air[b] * diff.band_gains[b];
                    }

                    let r_edge_mid = (diff.edge_point - mid_pose.position).length();
                    let prefix_len_m = diff.path_length_m - r_edge_mid;
                    let u_edge = lateral_coordinate(mid_pose, diff.dir_to_edge);
                    let edge_itd_samples = self.itd_samples_for(mid_pose, diff.dir_to_edge, u_edge, c, sr);
                    let (dl_shelf, dr_shelf, diff_spatialiser) =
                        self.spatial_terms_for(mid_pose, diff.dir_to_edge, u_edge);

                    let mut diff_left_knots = [(0.0, 0.0); BLOCKS_PER_TICK + 1];
                    let mut diff_right_knots = [(0.0, 0.0); BLOCKS_PER_TICK + 1];
                    for k in 0..=BLOCKS_PER_TICK {
                        let to_edge = diff.edge_point - listener_poses[k].position;
                        let r_edge_k = to_edge.length();
                        let len_k = prefix_len_m + r_edge_k;
                        let base_d = ((len_k / c) * sr).clamp(0.0, max_delay_f);
                        let edge_rate_k = if r_edge_k > 1.0e-12 {
                            -to_edge.dot(listener_vels[k]) / (r_edge_k * c)
                        } else {
                            0.0
                        };
                        let itd_k = if r_edge_k > 1.0e-12 {
                            let dir_k = to_edge * (1.0 / r_edge_k);
                            let u_k = lateral_coordinate(listener_poses[k], dir_k);
                            self.itd_samples_for(listener_poses[k], dir_k, u_k, c, sr)
                        } else {
                            edge_itd_samples
                        };
                        diff_left_knots[k] = ((base_d + 0.5 * itd_k).clamp(0.0, max_delay_f), edge_rate_k);
                        diff_right_knots[k] = ((base_d - 0.5 * itd_k).clamp(0.0, max_delay_f), edge_rate_k);
                    }

                    diffraction_params = Some(DiffractionParams {
                        gain: occ_res.occlusion_fraction * dist_gains[BLOCKS_PER_TICK / 2],
                        band_gains: diff_bands,
                        left_delay_knots: diff_left_knots,
                        right_delay_knots: diff_right_knots,
                        left_shelf_gains: dl_shelf,
                        right_shelf_gains: dr_shelf,
                        spatialiser: diff_spatialiser,
                    });
                }
            }

            let mut echo_taps = Vec::new();
            if let Some(fan) = echo_fan.as_ref()
                && let Some(world) = self.world.as_deref()
            {
                let tap_candidates = trace_echo_taps_for_source(
                    world,
                    &self.config.air,
                    fan,
                    rep.source_pose.position,
                    mid_pose.position,
                    max_delay_s * c,
                    self.config.enable_air_absorption,
                    &echo_cfg,
                    &|body_id| body_pose_at(body_id, mid_time),
                    &mut total_stats,
                );
                let tap_spatial_mode = match self.config.spatial_mode {
                    SpatialMode::Hrtf(_) => SpatialMode::Hrtf(if self.config.rung == QualityRung::R4 {
                        HrtfInterpolation::TimeAligned
                    } else {
                        HrtfInterpolation::Nearest
                    }),
                    other => other,
                };
                for cand in tap_candidates {
                    let extra_delay_s = cand.diffraction_delta_m / c;
                    let mut tap_centre_delays = [0.0; BLOCKS_PER_TICK + 1];
                    let mut tap_centre_rates = [0.0; BLOCKS_PER_TICK + 1];
                    let mut tap_itd_samples = [0.0; BLOCKS_PER_TICK + 1];
                    let mut tap_dist_gains = [0.0; BLOCKS_PER_TICK + 1];
                    let mut tap_dist_rates = [0.0; BLOCKS_PER_TICK + 1];

                    for k in 0..=BLOCKS_PER_TICK {
                        let sol_k = solve_retarded_time_from_poses(
                            knot_times[k],
                            listener_poses[k].position,
                            listener_vels[k],
                            c,
                            max_delay_s,
                            |te| {
                                let sp = source_pose_at(src, te);
                                let d = (sp.position - cand.plane_point).dot(cand.plane_normal);
                                Pose {
                                    position: sp.position - cand.plane_normal * (2.0 * d),
                                    rotation: sp.rotation,
                                }
                            },
                        );
                        let tau_k = (sol_k.delay_s + extra_delay_s).clamp(0.0, max_delay_s);
                        tap_centre_delays[k] = (tau_k * sr).clamp(0.0, max_delay_f);
                        tap_centre_rates[k] = sol_k.delay_rate;

                        let eff_dist_k =
                            (sol_k.clamped_distance_m + cand.diffraction_delta_m).max(MIN_DISTANCE_M);
                        let raw_from_src = cand.reflection_point - sol_k.source_pose.position;
                        let dir_from_src = raw_from_src.normalised();
                        let local_from_src = sol_k.source_pose.rotation.conjugate().rotate(dir_from_src);
                        let directivity = src.directivity().amplitude_factor(local_from_src);

                        let (g_dist, dg_per_sample) = self.evaluate_distance_gain_and_rate(
                            base_scale * directivity,
                            eff_dist_k,
                            eff_dist_k,
                            sol_k.delay_rate,
                            c,
                            sr,
                        );
                        tap_dist_gains[k] = g_dist;
                        tap_dist_rates[k] = dg_per_sample;

                        let dir_k = if cand.is_diffracted || sol_k.direction_to_source == Vec3::ZERO {
                            cand.dir_to_tap
                        } else {
                            sol_k.direction_to_source
                        };
                        let u_k = lateral_coordinate(listener_poses[k], dir_k);
                        tap_itd_samples[k] =
                            self.itd_samples_for_mode(tap_spatial_mode, listener_poses[k], dir_k, u_k, c, sr);
                    }

                    let tap_itd_rates = knot_derivatives_per_sample(&tap_itd_samples);
                    let mut tap_left_knots = [(0.0, 0.0); BLOCKS_PER_TICK + 1];
                    let mut tap_right_knots = [(0.0, 0.0); BLOCKS_PER_TICK + 1];
                    let mut tap_dist_knots = [(0.0, 0.0); BLOCKS_PER_TICK + 1];
                    for k in 0..=BLOCKS_PER_TICK {
                        let tl = (tap_centre_delays[k] + 0.5 * tap_itd_samples[k]).clamp(0.0, max_delay_f);
                        let tr = (tap_centre_delays[k] - 0.5 * tap_itd_samples[k]).clamp(0.0, max_delay_f);
                        tap_left_knots[k] = (tl, tap_centre_rates[k] + 0.5 * tap_itd_rates[k]);
                        tap_right_knots[k] = (tr, tap_centre_rates[k] - 0.5 * tap_itd_rates[k]);
                        tap_dist_knots[k] = (tap_dist_gains[k], tap_dist_rates[k]);
                    }

                    let u_tap = lateral_coordinate(mid_pose, cand.dir_to_tap);
                    let (tl_shelf, tr_shelf, tap_spatialiser) =
                        self.spatial_terms_for_mode(tap_spatial_mode, mid_pose, cand.dir_to_tap, u_tap);

                    echo_taps.push(EchoTapParams {
                        tap_key: cand.tap_key,
                        gain: 1.0,
                        band_gains: cand.band_gains,
                        left_delay_knots: tap_left_knots,
                        right_delay_knots: tap_right_knots,
                        distance_gain_knots: tap_dist_knots,
                        left_shelf_gains: tl_shelf,
                        right_shelf_gains: tr_shelf,
                        spatialiser: tap_spatialiser,
                        dir_world: cand.dir_to_tap,
                        delay_s: cand.delay_s,
                        is_diffracted: cand.is_diffracted,
                    });
                }
            }

            source_params.push(SourceParams {
                id: src.id(),
                gain: 1.0,
                band_gains,
                delay_samples: centre_delays[0],
                pan: u_mid,
                delay_kind: self.config.delay_kind,
                binaural: Some(BinauralParams {
                    left_delay_knots,
                    right_delay_knots,
                    distance_gain_knots,
                    left_shelf_gains,
                    right_shelf_gains,
                    spatialiser,
                    diffuse_send: effective_diffuse_send,
                }),
                diffraction: diffraction_params,
                echo_taps,
            });
        }

        (
            TickSnapshot {
                tick,
                listener_pose,
                sources: source_params,
                events: Vec::new(),
                reverb: tick_reverb,
            },
            total_stats,
        )
    }

    /// Builds the full sequence of [`TickSnapshot`]s needed to render `total_frames` stereo frames
    /// on `clock`.
    #[must_use]
    pub fn build_snapshots_for_frames(
        &self,
        clock: &SampleClock,
        total_frames: usize,
        sources: &[SoundSource],
        listener_pose_at: impl Fn(f64) -> Pose,
        source_pose_at: impl Fn(&SoundSource, f64) -> Pose,
    ) -> Vec<TickSnapshot> {
        self.build_snapshots_for_frames_with_bodies(
            clock,
            total_frames,
            sources,
            listener_pose_at,
            source_pose_at,
            |_, _| Pose::at(Vec3::ZERO),
        )
        .0
    }

    /// Like [`Self::build_snapshots_for_frames`], additionally supplying dynamic body occluder
    /// poses and returning accumulated [`OcclusionStats`].
    #[must_use]
    pub fn build_snapshots_for_frames_with_bodies(
        &self,
        clock: &SampleClock,
        total_frames: usize,
        sources: &[SoundSource],
        listener_pose_at: impl Fn(f64) -> Pose,
        source_pose_at: impl Fn(&SoundSource, f64) -> Pose,
        body_pose_at: impl Fn(u64, f64) -> Pose,
    ) -> (Vec<TickSnapshot>, OcclusionStats) {
        let needed_ticks =
            ((total_frames as u64) + crate::CONTROL_TICK_SAMPLES).div_ceil(crate::CONTROL_TICK_SAMPLES) + 1;
        let mut snapshots = Vec::with_capacity(needed_ticks as usize);
        let mut total_stats = OcclusionStats::default();
        for t in 0..needed_ticks {
            let (snap, stats) = self.build_tick_snapshot_with_bodies(
                clock,
                ControlTick(t),
                sources,
                &listener_pose_at,
                &source_pose_at,
                &body_pose_at,
            );
            total_stats.add_assign(&stats);
            snapshots.push(snap);
        }
        (snapshots, total_stats)
    }

    #[inline]
    fn itd_samples_for(
        &self,
        listener_pose: Pose,
        direction_to_source: Vec3,
        lateral_u: f64,
        sound_speed_m_s: f64,
        sr: f64,
    ) -> f64 {
        self.itd_samples_for_mode(
            self.config.spatial_mode,
            listener_pose,
            direction_to_source,
            lateral_u,
            sound_speed_m_s,
            sr,
        )
    }

    #[inline]
    fn itd_samples_for_mode(
        &self,
        spatial_mode: SpatialMode,
        listener_pose: Pose,
        direction_to_source: Vec3,
        lateral_u: f64,
        sound_speed_m_s: f64,
        sr: f64,
    ) -> f64 {
        match spatial_mode {
            SpatialMode::WoodworthHeadShadow => {
                let raw_s = woodworth_itd_seconds(lateral_u, self.config.head_radius_m, sound_speed_m_s);
                let shelf_bias_s = head_shadow_itd_bias_seconds(lateral_u, sr);
                (raw_s - shelf_bias_s) * sr
            }
            SpatialMode::WoodworthNoShelf => {
                woodworth_itd_seconds(lateral_u, self.config.head_radius_m, sound_speed_m_s) * sr
            }
            SpatialMode::Hrtf(HrtfInterpolation::TimeAligned) => {
                let local_dir = listener_local_direction(listener_pose, direction_to_source);
                self.hrtf.as_deref().map_or(0.0, |set| set.interpolated_excess_itd_samples(local_dir))
            }
            SpatialMode::EqualPower
            | SpatialMode::Hrtf(HrtfInterpolation::Nearest)
            | SpatialMode::AmbisonicDirect(_) => 0.0,
        }
    }

    #[inline]
    fn spatial_terms_for(
        &self,
        listener_pose: Pose,
        direction_to_source: Vec3,
        lateral_u: f64,
    ) -> ([f64; 3], [f64; 3], BinauralSpatialiser) {
        self.spatial_terms_for_mode(self.config.spatial_mode, listener_pose, direction_to_source, lateral_u)
    }

    #[inline]
    fn spatial_terms_for_mode(
        &self,
        spatial_mode: SpatialMode,
        listener_pose: Pose,
        direction_to_source: Vec3,
        lateral_u: f64,
    ) -> ([f64; 3], [f64; 3], BinauralSpatialiser) {
        let dir_listener = listener_local_direction(listener_pose, direction_to_source);
        let (left_shelf_gains, right_shelf_gains) = match spatial_mode {
            SpatialMode::WoodworthHeadShadow => head_shadow_ear_gains(lateral_u),
            SpatialMode::WoodworthNoShelf => ([CENTRE_EAR_GAIN; 3], [CENTRE_EAR_GAIN; 3]),
            SpatialMode::EqualPower => {
                let pan_turns = (lateral_u + 1.0) * 0.125;
                let (right_w, left_w) = cav_core::trig::sin_cos_turns(pan_turns);
                ([left_w; 3], [right_w; 3])
            }
            SpatialMode::Hrtf(_) | SpatialMode::AmbisonicDirect(_) => ([1.0; 3], [1.0; 3]),
        };
        let spatialiser = match spatial_mode {
            SpatialMode::WoodworthHeadShadow | SpatialMode::WoodworthNoShelf | SpatialMode::EqualPower => {
                BinauralSpatialiser::HeadShadowShelf
            }
            SpatialMode::Hrtf(interpolation) => BinauralSpatialiser::Hrtf { dir_listener, interpolation },
            SpatialMode::AmbisonicDirect(order) => {
                BinauralSpatialiser::AmbisonicDirect { dir_listener, order }
            }
        };
        (left_shelf_gains, right_shelf_gains, spatialiser)
    }

    #[inline]
    fn source_numerator_scale(&self, src: &SoundSource) -> f64 {
        let ground = match src.gain_law() {
            GainLaw::FreeField => 1.0,
            GainLaw::GroundPlane => 2.0,
        };
        match self.config.distance_law {
            DistanceGainLaw::PhysicalPressurePa { full_scale_pa } => {
                let c = self.config.air.sound_speed_m_s();
                let k_pa = ((AIR_DENSITY_KG_M3 * c) / FOUR_PI).sqrt();
                (ground * k_pa) / full_scale_pa
            }
            DistanceGainLaw::InverseDistance { ref_distance_m } => ground * ref_distance_m,
            DistanceGainLaw::IntensityControl { ref_distance_m } => ground * ref_distance_m.sqrt(),
        }
    }

    #[inline]
    fn evaluate_distance_gain_and_rate(
        &self,
        numerator: f64,
        raw_distance_m: f64,
        clamped_distance_m: f64,
        delay_rate: f64,
        sound_speed_m_s: f64,
        sample_rate_hz: f64,
    ) -> (f64, f64) {
        // dr / dn = (dr / dt) / f_s = (c * dtau / dt) / f_s.
        let dr_per_sample = (sound_speed_m_s * delay_rate) / sample_rate_hz;
        match self.config.distance_law {
            DistanceGainLaw::PhysicalPressurePa { .. } | DistanceGainLaw::InverseDistance { .. } => {
                let g = numerator / clamped_distance_m;
                let dg = if raw_distance_m > MIN_DISTANCE_M {
                    -(g / clamped_distance_m) * dr_per_sample
                } else {
                    0.0
                };
                (g, dg)
            }
            DistanceGainLaw::IntensityControl { .. } => {
                let g = numerator / clamped_distance_m.sqrt();
                let dg = if raw_distance_m > MIN_DISTANCE_M {
                    -0.5 * (g / clamped_distance_m) * dr_per_sample
                } else {
                    0.0
                };
                (g, dg)
            }
        }
    }
}

/// Second-order finite-difference derivative `df / dn` (`per sample`) across the `9` evenly spaced
/// `128`-sample block boundaries of a `ControlTick`. Returns exact `0.0` when all knots are equal.
#[inline]
fn knot_derivatives_per_sample(values: &[f64; BLOCKS_PER_TICK + 1]) -> [f64; BLOCKS_PER_TICK + 1] {
    let first = values[0];
    if values.iter().all(|&v| v == first) {
        return [0.0; BLOCKS_PER_TICK + 1];
    }
    let two_h = 2.0 * (BLOCK_LEN as f64);
    let mut rates = [0.0; BLOCKS_PER_TICK + 1];
    rates[0] = (-3.0 * values[0] + 4.0 * values[1] - values[2]) / two_h;
    for k in 1..BLOCKS_PER_TICK {
        rates[k] = (values[k + 1] - values[k - 1]) / two_h;
    }
    let last = BLOCKS_PER_TICK;
    rates[last] = (3.0 * values[last] - 4.0 * values[last - 1] + values[last - 2]) / two_h;
    rates
}
