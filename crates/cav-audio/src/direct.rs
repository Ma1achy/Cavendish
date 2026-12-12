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
    AIR_DENSITY_KG_M3, AudioError, BLOCK_LEN, BLOCKS_PER_TICK, BandFilterKind, BinauralParams,
    BinauralSpatialiser, ControlTick, DEFAULT_RAMP_SAMPLES, DelayKind, GainLaw, HrtfInterpolation, HrtfSet,
    MAX_DELAY_SAMPLES, MIN_DISTANCE_M, RenderConfig, SAMPLE_RATE_HZ, SampleClock, SoundSource, SourceParams,
    TickSnapshot,
    air::{AirMedium, REFERENCE_DISTANCE_M},
    default_hrtf_set, listener_local_direction,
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

/// Configuration for the `R1` direct-sound propagation model ([`DirectModel`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectConfig {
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
    /// Maximum propagation delay supported per voice, samples (`<= MAX_DELAY_SAMPLES`).
    pub max_delay_samples: usize,
    /// Audio sample rate, hertz (`48 000 Hz` default).
    pub sample_rate_hz: u32,
}

impl Default for DirectConfig {
    fn default() -> Self {
        Self {
            air: AirMedium::standard_20c_70rh(),
            spatial_mode: SpatialMode::WoodworthHeadShadow,
            head_radius_m: WOODWORTH_HEAD_RADIUS_M,
            delay_kind: DelayKind::Sinc16,
            distance_law: DistanceGainLaw::default(),
            enable_air_absorption: true,
            max_delay_samples: 48_000, // 1.0 s (~343 m) default; configurable up to 96 000 (2.0 s)
            sample_rate_hz: SAMPLE_RATE_HZ,
        }
    }
}

impl DirectConfig {
    /// Validates all parameters of this [`DirectConfig`].
    ///
    /// # Errors
    /// Returns [`AudioError`] if `sample_rate_hz == 0`, `max_delay_samples > MAX_DELAY_SAMPLES`,
    /// `head_radius_m` is negative/non-finite, or `distance_law` carries a non-positive/non-finite
    /// reference scale.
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
        RenderConfig {
            sample_rate_hz: self.sample_rate_hz,
            ramp_samples: DEFAULT_RAMP_SAMPLES,
            max_delay_samples: self.max_delay_samples,
            threads: 1,
            track_late_ticks: false,
            band_filter: BandFilterKind::OctaveShelf,
            pre_roll_sources: true,
        }
    }
}

/// Stateless `R1`–`R4` control-plane evaluator turning world trajectories into per-tick
/// [`TickSnapshot`]s for [`crate::AudioRenderer`].
#[derive(Clone, Debug, PartialEq)]
pub struct DirectModel {
    config: DirectConfig,
    hrtf: Option<Arc<HrtfSet>>,
    diffuse_send: f64,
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
        Ok(Self { config, hrtf, diffuse_send: 0.0 })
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
        Ok(Self { config, hrtf: Some(hrtf), diffuse_send: 0.0 })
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
    /// directivity, ISO 9613-1 band absorption, and head-shadow shelf targets.
    #[must_use]
    pub fn build_tick_snapshot(
        &self,
        clock: &SampleClock,
        tick: ControlTick,
        sources: &[SoundSource],
        listener_pose_at: impl Fn(f64) -> Pose,
        source_pose_at: impl Fn(&SoundSource, f64) -> Pose,
    ) -> TickSnapshot {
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

        let mut source_params = Vec::with_capacity(sources.len());
        for src in sources {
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
                itd_samples[k] = match self.config.spatial_mode {
                    SpatialMode::WoodworthHeadShadow => {
                        let raw_s = woodworth_itd_seconds(u_k, self.config.head_radius_m, c);
                        let shelf_bias_s = head_shadow_itd_bias_seconds(u_k, sr);
                        (raw_s - shelf_bias_s) * sr
                    }
                    SpatialMode::WoodworthNoShelf => {
                        woodworth_itd_seconds(u_k, self.config.head_radius_m, c) * sr
                    }
                    SpatialMode::Hrtf(HrtfInterpolation::TimeAligned) => {
                        let local_dir_k =
                            listener_local_direction(listener_poses[k], sol.direction_to_source);
                        self.hrtf
                            .as_deref()
                            .map_or(0.0, |set| set.interpolated_excess_itd_samples(local_dir_k))
                    }
                    SpatialMode::EqualPower
                    | SpatialMode::Hrtf(HrtfInterpolation::Nearest)
                    | SpatialMode::AmbisonicDirect(_) => 0.0,
                };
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

            let rep = mid_sol.expect("BLOCKS_PER_TICK / 2 visited");
            let mid_pose = listener_poses[BLOCKS_PER_TICK / 2];
            let u_mid = lateral_coordinate(mid_pose, rep.direction_to_source);
            let dir_listener = listener_local_direction(mid_pose, rep.direction_to_source);

            let band_gains = if self.config.enable_air_absorption {
                self.config.air.band_air_absorption_gains(rep.clamped_distance_m)
            } else {
                [1.0; crate::EAR_BANDS]
            };

            let (left_shelf_gains, right_shelf_gains) = match self.config.spatial_mode {
                SpatialMode::WoodworthHeadShadow => head_shadow_ear_gains(u_mid),
                SpatialMode::WoodworthNoShelf => ([CENTRE_EAR_GAIN; 3], [CENTRE_EAR_GAIN; 3]),
                SpatialMode::EqualPower => {
                    let pan_turns = (u_mid + 1.0) * 0.125;
                    let (right_w, left_w) = cav_core::trig::sin_cos_turns(pan_turns);
                    ([left_w; 3], [right_w; 3])
                }
                SpatialMode::Hrtf(_) | SpatialMode::AmbisonicDirect(_) => ([1.0; 3], [1.0; 3]),
            };

            let spatialiser = match self.config.spatial_mode {
                SpatialMode::WoodworthHeadShadow
                | SpatialMode::WoodworthNoShelf
                | SpatialMode::EqualPower => BinauralSpatialiser::HeadShadowShelf,
                SpatialMode::Hrtf(interpolation) => BinauralSpatialiser::Hrtf { dir_listener, interpolation },
                SpatialMode::AmbisonicDirect(order) => {
                    BinauralSpatialiser::AmbisonicDirect { dir_listener, order }
                }
            };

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
                    diffuse_send: self.diffuse_send,
                }),
            });
        }

        TickSnapshot { tick, listener_pose, sources: source_params, events: Vec::new() }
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
        let needed_ticks =
            ((total_frames as u64) + crate::CONTROL_TICK_SAMPLES).div_ceil(crate::CONTROL_TICK_SAMPLES) + 1;
        let mut snapshots = Vec::with_capacity(needed_ticks as usize);
        for t in 0..needed_ticks {
            snapshots.push(self.build_tick_snapshot(
                clock,
                ControlTick(t),
                sources,
                &listener_pose_at,
                &source_pose_at,
            ));
        }
        snapshots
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
