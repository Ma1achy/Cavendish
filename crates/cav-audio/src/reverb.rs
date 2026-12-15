//! `R3` late reverberation: world-snapped probe field (`4 096` counter-based rays, `24` bounces,
//! `u64` fixed-point integer histograms, coarse-LOD stair-step normals, trilinear mix, incremental
//! edits) and `8`-line Jot/Hadamard Feedback Delay Network (`TASK-S31-06`,
//! `docs/research/audio.md` §§2.4, 2.5, 6.2 `SA-2`, `SA-2b`, `SA-9`, `SA-10`, 7, 9.2).
//!
//! Conventions and determinism rules:
//! - SI units throughout: positions in metres `(x east, y north, z up)`, times in seconds (`s`),
//!   frequencies in hertz (`Hz`), sound speed in `m/s`;
//! - **Counter-based RNG & order-free integer sums**: every probe cell `[ix, iy, iz]` derives its
//!   ray directions and bounce random numbers solely from `cav_core::cadence::keyed` / `unit`
//!   (never a shared stateful stream), and accumulates energy-time histograms in `u64` fixed-point
//!   integers (`PROBE_FIXED_SCALE = 2^40`), guaranteeing `0` differing bits across build order,
//!   thread count, and `100` incremental edits (`SA-9`);
//! - **Portable bit-exact arithmetic**: uses only `+`, `-`, `*`, `/`, `sqrt`,
//!   [`cav_core::portable::exp`], [`cav_core::portable::ln`],
//!   [`cav_core::acoustics::portable_log10`], and [`cav_core::trig::sin_cos_turns`] (`0` `mul_add`,
//!   `0` platform `libm`, `0` `HashMap` float iterations, `0` `unsafe`).

use std::collections::BTreeMap;
use std::f64::consts::{LN_10, LOG10_E, SQRT_2};

use cav_core::acoustics::{EAR_BAND_CENTRES_HZ, EAR_BANDS, portable_log10};
use cav_core::cadence::{keyed, unit};
use cav_core::maths::Vec3;
use cav_core::portable::exp;
use cav_core::trig::sin_cos_turns;
use cav_core::voxel::Aabb;
use cav_core::voxel::ray::Occupancy;

use crate::air::AirMedium;
use crate::bands::EAR_CROSSOVERS_HZ;
use crate::occlusion::{AcousticWorld, entry_face_normal};
use crate::{AudioError, Ramp, SAMPLE_RATE_HZ, StereoFrame, portable_floor_i64};

/// Default number of rays traced per world-snapped reverberation probe (`4 096`;
/// `docs/research/audio.md` §2.5, §9.2).
pub const PROBE_RAYS: usize = 4_096;

/// Default maximum bounces per probe ray (`24`; `docs/research/audio.md` §2.5, §9.2).
pub const PROBE_MAX_BOUNCES: usize = 24;

/// Maximum ray count permitted per probe trace (`docs/slices/S2.md` §3.1).
pub const MAX_PROBE_RAYS: usize = 65_536;

/// Maximum bounce count permitted per probe ray (`docs/slices/S2.md` §3.1).
pub const MAX_PROBE_BOUNCES: usize = 512;

/// Default energy-time histogram bin width in seconds (`5 ms`, matching
/// `docs/research/audio/audio_room.py`).
pub const PROBE_DT_BIN_S: f64 = 0.005;

/// Default energy-time histogram span in seconds (`3.0 s` = `600` bins at `5 ms`).
pub const PROBE_MAX_TIME_S: f64 = 3.0;

/// Default number of time bins in a probe energy-time histogram (`600`).
pub const PROBE_HIST_BINS: usize = 600;

/// Maximum histogram bins permitted per probe trace (`docs/slices/S2.md` §3.1).
pub const MAX_PROBE_HIST_BINS: usize = 2_048;

/// Maximum probes admitted in one [`ProbeField`] (`docs/slices/S2.md` §3.1).
pub const MAX_PROBE_GRID_PROBES: usize = 16_384;

/// Default world-snapped probe grid spacing in metres (`2.0 m`; `docs/research/audio.md` §2.5).
pub const DEFAULT_PROBE_SPACING_M: f64 = 2.0;

/// Fixed-point integer scale (`2^40`) for order-free probe energy-time histogram accumulation
/// (`SA-9`).
pub const PROBE_FIXED_SCALE: f64 = 1_099_511_627_776.0;

/// Maximum clamped `T60` stored per probe band, seconds (`20.0 s`).
pub const MAX_PROBE_T60_S: f64 = 20.0;

/// Number of delay lines in the Jot/Hadamard FDN reverb (`8`; `docs/research/audio.md` §2.5).
pub const FDN_LINES: usize = 8;

/// Mutually prime delay-line lengths at `48 000 Hz`, samples (`18.9 ms … 76.9 ms`).
pub const FDN_DELAY_SAMPLES: [usize; FDN_LINES] = [907, 1_109, 1_361, 1_657, 2_027, 2_473, 3_019, 3_691];

/// Maximum delay length permitted for an FDN line, samples (`docs/slices/S2.md` §3.1).
pub const MAX_FDN_DELAY_SAMPLES: usize = 4_096;

/// Eight cube-corner listener-frame directions `(±1, ±1, ±1) / sqrt(3)` for encoding the `8` FDN
/// lines into [`crate::AmbisonicBus`].
pub const FDN_AMBISONIC_DIRECTIONS: [[f64; 3]; FDN_LINES] = [
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [1.0, -1.0, 1.0],
    [-1.0, -1.0, 1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [1.0, -1.0, -1.0],
    [-1.0, -1.0, -1.0],
];

const INV_SQRT_8: f64 = 0.353_553_390_593_273_8;
const INV_SQRT_3: f64 = 0.577_350_269_189_625_7;
const FIXED_CHORD_SCALE: f64 = 1_048_576.0;
const SHELF_STAGES: usize = EAR_BANDS - 1;

/// Diffuse reflection hemisphere distribution for probe ray tracing (`SA-2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BounceLaw {
    /// True Lambert cosine law (`cos(theta) = sqrt(u_1)`).
    #[default]
    Lambert,
    /// Non-Lambert grazing-biased bounce control (`cos(theta) = u_1^2`) for `SA-2`.
    NonLambertGrazing,
    /// Non-Lambert normal-focused bounce control (`cos(theta) = 1 - 0.1 * u_1`) for `SA-2`.
    NonLambertNormal,
}

/// Configuration for tracing a single probe or closed-room decay experiment (`SA-2`, `SA-2b`,
/// `SA-9`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeTraceConfig {
    /// Rays traced from each probe (`4 096` default; `<= MAX_PROBE_RAYS`).
    pub rays: usize,
    /// Maximum reflections per ray (`24` default; `<= MAX_PROBE_BOUNCES`).
    pub max_bounces: usize,
    /// Energy-time histogram bin width, seconds (`0.005 s` default).
    pub dt_bin_s: f64,
    /// Maximum histogram time span, seconds (`3.0 s` default).
    pub max_time_s: f64,
    /// Diffuse bounce law (`Lambert` default).
    pub bounce_law: BounceLaw,
    /// Whether to use coarse-LOD octahedral normals below `500 Hz` (`true` default; `false` is
    /// the `SA-2b` stair-normal control).
    pub use_coarse_normals: bool,
    /// Whether to apply Rayleigh stair-step scattering above `500 Hz` (`true` default).
    pub enable_stair_scattering: bool,
    /// Whether to apply ISO 9613-1 per-band air absorption during flight (`true` default).
    pub enable_air_absorption: bool,
    /// Control-arm switch (`SA-2`): subtracts `alpha` as an amplitude (`(1 - alpha)^2` energy
    /// factor per bounce instead of `1 - alpha`).
    pub energy_as_amplitude_control: bool,
    /// Worker thread count for probe ray tracing (`1` inline, `>= 2` via `std::thread::scope`).
    pub threads: usize,
    /// Control-arm switch (`SA-9`): accumulates histogram energy directly in `f64` across threads in
    /// reversed/interleaved order rather than fixed-point `u64` integers.
    pub float_thread_order_control: bool,
}

impl Default for ProbeTraceConfig {
    fn default() -> Self {
        Self {
            rays: PROBE_RAYS,
            max_bounces: PROBE_MAX_BOUNCES,
            dt_bin_s: PROBE_DT_BIN_S,
            max_time_s: PROBE_MAX_TIME_S,
            bounce_law: BounceLaw::Lambert,
            use_coarse_normals: true,
            enable_stair_scattering: true,
            enable_air_absorption: true,
            energy_as_amplitude_control: false,
            threads: 1,
            float_thread_order_control: false,
        }
    }
}

impl ProbeTraceConfig {
    /// Validates ray, bounce and histogram bin counts against `docs/slices/S2.md` §3.1 caps.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any count is zero or exceeds its hard cap, or if `dt_bin_s` /
    /// `max_time_s` are non-positive or non-finite.
    pub fn validate(&self) -> Result<usize, AudioError> {
        if self.rays == 0 || self.rays > MAX_PROBE_RAYS {
            return Err(AudioError::InvalidAirMedium { field: "probe_rays", value: self.rays as f64 });
        }
        if self.max_bounces == 0 || self.max_bounces > MAX_PROBE_BOUNCES {
            return Err(AudioError::InvalidAirMedium {
                field: "probe_max_bounces",
                value: self.max_bounces as f64,
            });
        }
        if !(self.dt_bin_s.is_finite()
            && self.dt_bin_s > 0.0
            && self.max_time_s.is_finite()
            && self.max_time_s > self.dt_bin_s)
        {
            return Err(AudioError::InvalidAirMedium { field: "probe_dt_bin_s", value: self.dt_bin_s });
        }
        let bins = ((self.max_time_s / self.dt_bin_s) as usize).max(1);
        if bins > MAX_PROBE_HIST_BINS {
            return Err(AudioError::InvalidAirMedium { field: "probe_hist_bins", value: bins as f64 });
        }
        Ok(bins)
    }
}

/// Reverberation parameters sampled at the listener's position for one `1 024`-sample
/// [`crate::ControlTick`] (`R3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReverbParams {
    /// Per-octave-band reverberation decay time `T60` (`63 Hz … 8 kHz`), seconds.
    pub t60_s: [f64; EAR_BANDS],
    /// Per-octave-band early-to-late energy ratio (`C80` linear energy ratio `E(t < 80 ms) /
    /// E(t >= 80 ms)`).
    pub early_to_late: [f64; EAR_BANDS],
    /// Broadband late-reverb wet send gain (`>= 0.0`), dimensionless.
    pub wet_gain: f64,
    /// Traced mean free path at the listener, metres.
    pub mean_free_path_m: f64,
}

impl ReverbParams {
    /// Dry / anechoic reverberation parameters (`T60 = 0`, `wet_gain = 0`).
    #[must_use]
    pub const fn dry() -> Self {
        Self {
            t60_s: [0.0; EAR_BANDS],
            early_to_late: [1.0; EAR_BANDS],
            wet_gain: 0.0,
            mean_free_path_m: 0.0,
        }
    }
}

/// Cached reverberation metrics and exact ray-reach bounds for one world-snapped probe cell.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeData {
    /// Integer lattice coordinates `[ix, iy, iz]` on the world-snapped probe grid.
    pub cell: [i64; 3],
    /// World-space probe centre, metres.
    pub position: Vec3,
    /// Whether the probe centre lies inside solid matter.
    pub in_solid: bool,
    /// Fitted per-band reverberation time `T60` (`63 Hz … 8 kHz`), seconds.
    pub t60_s: [f64; EAR_BANDS],
    /// Per-band early-to-late energy ratio (`< 80 ms` over `>= 80 ms`), dimensionless.
    pub early_to_late: [f64; EAR_BANDS],
    /// Mean free path across all valid ray-wall segments, metres.
    pub mean_free_path_m: f64,
    /// Conservative axis-aligned bounding box enclosing all ray paths and hits of this probe,
    /// metres (`None` when `in_solid` or empty).
    pub reach_bounds: Option<Aabb>,
}

impl ProbeData {
    fn in_solid(cell: [i64; 3], position: Vec3) -> Self {
        Self {
            cell,
            position,
            in_solid: true,
            t60_s: [0.0; EAR_BANDS],
            early_to_late: [1.0; EAR_BANDS],
            mean_free_path_m: 0.0,
            reach_bounds: None,
        }
    }
}

/// Detailed single-probe or closed-room decay diagnostic returned by [`trace_room_decay`] (`SA-2`).
#[derive(Clone, Debug, PartialEq)]
pub struct RoomDecayReport {
    /// Fitted per-band total-energy `T60` (`63 Hz … 8 kHz`), seconds.
    pub t60_total_s: [f64; EAR_BANDS],
    /// Fitted per-band receiver-sphere Schroeder `T20 × 3` (`-5` to `-25 dB`), seconds.
    pub t60_receiver_s: [f64; EAR_BANDS],
    /// Traced mean free path across all wall-to-wall chords, metres.
    pub mean_chord_m: f64,
    /// Fraction of rays escaping to open air without hitting a wall on bounce `0`.
    pub escape_fraction: f64,
    /// Collected wall-to-wall chord times from flights `6..=8` (for independent renewal-equation
    /// cross-checks, matching `docs/research/audio/audio_room.py`), seconds.
    pub renewal_chords_s: Vec<f64>,
    /// Renewal-equation `T60` solved on `renewal_chords_s` at each band's effective wall `alpha`,
    /// seconds (`None` when chords are empty or `alpha == 0`).
    pub renewal_t60_s: [Option<f64>; EAR_BANDS],
}

#[derive(Clone)]
struct RayChunkAccum {
    hist_total_fixed: [Vec<u64>; EAR_BANDS],
    hist_rec_fixed: [Vec<u64>; EAR_BANDS],
    hist_total_float: [Vec<f64>; EAR_BANDS],
    terminated_bins: Vec<u64>,
    chord_sum_fixed: u128,
    chord_count: u64,
    escaped_first: u64,
    reach_lo: Vec3,
    reach_hi: Vec3,
    has_reach: bool,
    renewal_chords_s: Vec<f64>,
}

impl RayChunkAccum {
    fn new(bins: usize) -> Self {
        Self {
            hist_total_fixed: std::array::from_fn(|_| vec![0u64; bins]),
            hist_rec_fixed: std::array::from_fn(|_| vec![0u64; bins]),
            hist_total_float: std::array::from_fn(|_| vec![0.0f64; bins]),
            terminated_bins: vec![0u64; bins],
            chord_sum_fixed: 0,
            chord_count: 0,
            escaped_first: 0,
            reach_lo: Vec3::ZERO,
            reach_hi: Vec3::ZERO,
            has_reach: false,
            renewal_chords_s: Vec::new(),
        }
    }

    fn expand_reach(&mut self, p: Vec3) {
        if !self.has_reach {
            self.reach_lo = p;
            self.reach_hi = p;
            self.has_reach = true;
        } else {
            self.reach_lo =
                Vec3::new(self.reach_lo.x.min(p.x), self.reach_lo.y.min(p.y), self.reach_lo.z.min(p.z));
            self.reach_hi =
                Vec3::new(self.reach_hi.x.max(p.x), self.reach_hi.y.max(p.y), self.reach_hi.z.max(p.z));
        }
    }

    fn merge_from(&mut self, other: &Self, float_order_control: bool) {
        for b in 0..EAR_BANDS {
            for i in 0..self.hist_total_fixed[b].len() {
                self.hist_total_fixed[b][i] =
                    self.hist_total_fixed[b][i].saturating_add(other.hist_total_fixed[b][i]);
                self.hist_rec_fixed[b][i] =
                    self.hist_rec_fixed[b][i].saturating_add(other.hist_rec_fixed[b][i]);
                if float_order_control {
                    self.hist_total_float[b][i] += other.hist_total_float[b][i];
                }
            }
        }
        for i in 0..self.terminated_bins.len() {
            self.terminated_bins[i] = self.terminated_bins[i].saturating_add(other.terminated_bins[i]);
        }
        self.chord_sum_fixed = self.chord_sum_fixed.saturating_add(other.chord_sum_fixed);
        self.chord_count = self.chord_count.saturating_add(other.chord_count);
        self.escaped_first = self.escaped_first.saturating_add(other.escaped_first);
        if other.has_reach {
            self.expand_reach(other.reach_lo);
            self.expand_reach(other.reach_hi);
        }
        if !other.renewal_chords_s.is_empty() {
            self.renewal_chords_s.extend_from_slice(&other.renewal_chords_s);
        }
    }
}

/// Deterministic 64-bit seed derived solely from integer world-snapped probe cell `[ix, iy, iz]`.
#[inline]
#[must_use]
pub const fn probe_cell_seed(cell: [i64; 3]) -> u64 {
    keyed(cell[0] as u64, cell[1] as u64, cell[2] as u64, 0x5052_4f42_4530_3031)
}

#[inline]
fn sample_unit_sphere(seed: u64, ray_idx: u64) -> Vec3 {
    let u1 = unit(seed, ray_idx, 0, 0);
    let u2 = unit(seed, ray_idx, 0, 1);
    let z = 2.0 * u1 - 1.0;
    let r_xy = (1.0 - z * z).max(0.0).sqrt();
    let (s, c) = sin_cos_turns(u2);
    Vec3::new(r_xy * c, r_xy * s, z)
}

#[inline]
fn orthonormal_tangent_basis(n: Vec3) -> (Vec3, Vec3) {
    let ref_axis = if n.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let t1 = n.cross(ref_axis).normalised();
    let t2 = n.cross(t1).normalised();
    (t1, t2)
}

#[inline]
fn sample_diffuse_bounce(seed: u64, ray_idx: u64, bounce_idx: u64, normal: Vec3, law: BounceLaw) -> Vec3 {
    let u1 = unit(seed, ray_idx, bounce_idx + 1, 0);
    let u2 = unit(seed, ray_idx, bounce_idx + 1, 1);
    let (cos_theta, sin_theta) = match law {
        BounceLaw::Lambert => {
            // Match `audio_room.py`: r = sqrt(u1), cos_theta = sqrt(1 - u1).
            ((1.0 - u1).max(0.0).sqrt(), u1.max(0.0).sqrt())
        }
        BounceLaw::NonLambertGrazing => {
            let ct = (u1 * u1).clamp(0.0, 1.0);
            (ct, (1.0 - ct * ct).max(0.0).sqrt())
        }
        BounceLaw::NonLambertNormal => {
            let ct = (1.0 - 0.1 * u1).clamp(0.0, 1.0);
            (ct, (1.0 - ct * ct).max(0.0).sqrt())
        }
    };
    let (s, c) = sin_cos_turns(u2);
    let (t1, t2) = orthonormal_tangent_basis(normal);
    (normal * cos_theta + t1 * (sin_theta * c) + t2 * (sin_theta * s)).normalised()
}

#[inline]
fn reflect_specular(dir: Vec3, normal: Vec3) -> Vec3 {
    let d = dir - normal * (2.0 * dir.dot(normal));
    let len = d.length();
    if len > 1.0e-12 { d * (1.0 / len) } else { normal }
}

/// Traces a single world-snapped probe at `position` (`cell` lattice key) and fits per-band `T60`
/// and early-to-late ratio from `u64` fixed-point integer histograms (`SA-2`, `SA-9`).
///
/// # Errors
/// Propagates [`AudioError`] if `config.validate()` fails.
pub fn trace_probe(
    world: &AcousticWorld,
    air: &AirMedium,
    cell: [i64; 3],
    position: Vec3,
    config: &ProbeTraceConfig,
) -> Result<ProbeData, AudioError> {
    let (probe, _) = trace_probe_internal(world, air, cell, position, config, None, false)?;
    Ok(probe)
}

/// Traces a closed-room decay experiment from `source_pos` with optional spherical receiver
/// `(rec_pos, rec_radius_m)` and returns [`RoomDecayReport`] including total-energy `T60`,
/// Schroeder `T20 × 3`, mean chord and renewal-equation reference (`SA-2`).
///
/// # Errors
/// Propagates [`AudioError`] if `config.validate()` fails.
pub fn trace_room_decay(
    world: &AcousticWorld,
    air: &AirMedium,
    source_pos: Vec3,
    receiver: Option<(Vec3, f64)>,
    config: &ProbeTraceConfig,
) -> Result<RoomDecayReport, AudioError> {
    let (_, report) = trace_probe_internal(world, air, [0, 0, 0], source_pos, config, receiver, true)?;
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn trace_probe_internal(
    world: &AcousticWorld,
    air: &AirMedium,
    cell: [i64; 3],
    position: Vec3,
    config: &ProbeTraceConfig,
    receiver: Option<(Vec3, f64)>,
    collect_chords: bool,
) -> Result<(ProbeData, RoomDecayReport), AudioError> {
    let bins = config.validate()?;
    let Some(occ) = world.static_occupancy().map(std::sync::Arc::as_ref) else {
        return Ok((
            ProbeData::in_solid(cell, position),
            RoomDecayReport {
                t60_total_s: [0.0; EAR_BANDS],
                t60_receiver_s: [0.0; EAR_BANDS],
                mean_chord_m: 0.0,
                escape_fraction: 1.0,
                renewal_chords_s: Vec::new(),
                renewal_t60_s: [None; EAR_BANDS],
            },
        ));
    };

    let grid = occ.grid();
    let start_cell = [
        portable_floor_i64((position.x - grid.origin.x) / grid.pitch),
        portable_floor_i64((position.y - grid.origin.y) / grid.pitch),
        portable_floor_i64((position.z - grid.origin.z) / grid.pitch),
    ];
    if occ.is_occupied(start_cell) {
        return Ok((
            ProbeData::in_solid(cell, position),
            RoomDecayReport {
                t60_total_s: [0.0; EAR_BANDS],
                t60_receiver_s: [0.0; EAR_BANDS],
                mean_chord_m: 0.0,
                escape_fraction: 0.0,
                renewal_chords_s: Vec::new(),
                renewal_t60_s: [None; EAR_BANDS],
            },
        ));
    }

    let c = air.sound_speed_m_s();
    let mut m_air = [0.0; EAR_BANDS];
    if config.enable_air_absorption {
        for (b, &f_hz) in EAR_BAND_CENTRES_HZ.iter().enumerate() {
            let alpha_db_m = air.alpha_db_per_m(f_hz)?;
            m_air[b] = alpha_db_m / (10.0 * LOG10_E);
        }
    }

    let seed = probe_cell_seed(cell);
    let threads = config.threads.max(1).min(config.rays);
    let mut combined = RayChunkAccum::new(bins);

    if threads <= 1 {
        let mut local = RayChunkAccum::new(bins);
        trace_ray_range(
            world,
            occ,
            position,
            c,
            &m_air,
            bins,
            seed,
            0..config.rays,
            config,
            receiver,
            collect_chords,
            &mut local,
        );
        combined.merge_from(&local, config.float_thread_order_control);
    } else {
        let chunk_len = config.rays.div_ceil(threads);
        let mut parts: Vec<RayChunkAccum> = (0..threads).map(|_| RayChunkAccum::new(bins)).collect();
        std::thread::scope(|scope| {
            for (t_idx, part) in parts.iter_mut().enumerate() {
                let start = t_idx * chunk_len;
                let end = ((t_idx + 1) * chunk_len).min(config.rays);
                if start >= end {
                    continue;
                }
                scope.spawn(move || {
                    trace_ray_range(
                        world,
                        occ,
                        position,
                        c,
                        &m_air,
                        bins,
                        seed,
                        start..end,
                        config,
                        receiver,
                        collect_chords,
                        part,
                    );
                });
            }
        });
        if config.float_thread_order_control {
            // Control arm: reverse worker reduction order to expose float non-associativity.
            for part in parts.iter().rev() {
                combined.merge_from(part, true);
            }
        } else {
            for part in &parts {
                combined.merge_from(part, false);
            }
        }
    }

    let mut t60_total_s = [0.0; EAR_BANDS];
    let mut t60_receiver_s = [0.0; EAR_BANDS];
    let mut early_to_late = [1.0; EAR_BANDS];
    let inv_scale = 1.0 / PROBE_FIXED_SCALE;
    let early_bins = ((0.08 / config.dt_bin_s) as usize).clamp(1, bins);

    for b in 0..EAR_BANDS {
        let hist: Vec<f64> = if config.float_thread_order_control {
            combined.hist_total_float[b].clone()
        } else {
            combined.hist_total_fixed[b].iter().map(|&v| (v as f64) * inv_scale).collect()
        };
        let mut early = 0.0;
        let mut late = 0.0;
        for (idx, &v) in hist.iter().enumerate() {
            if idx < early_bins {
                early += v;
            } else {
                late += v;
            }
        }
        early_to_late[b] = if late > 1.0e-18 { (early / late).clamp(0.0, 1.0e6) } else { 1.0e6 };

        t60_total_s[b] =
            fit_t60_from_total_energy(&hist, &combined.terminated_bins, config.rays, config.dt_bin_s);

        let rec_hist: Vec<f64> = combined.hist_rec_fixed[b].iter().map(|&v| (v as f64) * inv_scale).collect();
        t60_receiver_s[b] = schroeder_t20_x3(&rec_hist, config.dt_bin_s);
    }

    let mean_chord_m = if combined.chord_count > 0 {
        ((combined.chord_sum_fixed as f64) / FIXED_CHORD_SCALE) / (combined.chord_count as f64)
    } else {
        0.0
    };
    let escape_fraction = (combined.escaped_first as f64) / (config.rays as f64);

    let mut renewal_t60_s = [None; EAR_BANDS];
    if collect_chords && !combined.renewal_chords_s.is_empty() {
        // Evaluate renewal equation using the dominant wall material's absorption.
        let alpha_band = default_renewal_alpha(world);
        for (b, &a) in alpha_band.iter().enumerate() {
            renewal_t60_s[b] = solve_renewal_t60_s(&combined.renewal_chords_s, a, m_air[b], c);
        }
    }

    let reach_bounds =
        if combined.has_reach { Some(Aabb::new(combined.reach_lo, combined.reach_hi)) } else { None };

    let probe = ProbeData {
        cell,
        position,
        in_solid: false,
        t60_s: t60_total_s,
        early_to_late,
        mean_free_path_m: mean_chord_m,
        reach_bounds,
    };
    let report = RoomDecayReport {
        t60_total_s,
        t60_receiver_s,
        mean_chord_m,
        escape_fraction,
        renewal_chords_s: combined.renewal_chords_s,
        renewal_t60_s,
    };
    Ok((probe, report))
}

#[allow(clippy::too_many_arguments)]
fn trace_ray_range(
    world: &AcousticWorld,
    occ: &Occupancy,
    origin_pos: Vec3,
    c: f64,
    m_air: &[f64; EAR_BANDS],
    bins: usize,
    seed: u64,
    ray_range: std::ops::Range<usize>,
    config: &ProbeTraceConfig,
    receiver: Option<(Vec3, f64)>,
    collect_chords: bool,
    out: &mut RayChunkAccum,
) {
    let pitch = occ.grid().pitch;
    let inv_rays = 1.0 / (config.rays as f64);
    let energy_floor = 1.0e-9 * inv_rays;
    let eps_step = (1.0e-7 * pitch).max(1.0e-9);

    out.expand_reach(origin_pos);

    for r_idx in ray_range {
        let dir0 = sample_unit_sphere(seed, r_idx as u64);
        trace_single_branch(
            world,
            occ,
            origin_pos,
            dir0,
            0.0,
            [inv_rays; EAR_BANDS],
            0,
            0..EAR_BANDS,
            true,
            c,
            m_air,
            bins,
            seed,
            r_idx as u64,
            pitch,
            eps_step,
            energy_floor,
            config,
            receiver,
            collect_chords,
            out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_single_branch(
    world: &AcousticWorld,
    occ: &Occupancy,
    mut pos: Vec3,
    mut dir: Vec3,
    mut t_cur: f64,
    mut energy: [f64; EAR_BANDS],
    start_bounce: usize,
    band_range: std::ops::Range<usize>,
    allow_split: bool,
    c: f64,
    m_air: &[f64; EAR_BANDS],
    bins: usize,
    seed: u64,
    ray_idx: u64,
    pitch: f64,
    eps_step: f64,
    energy_floor: f64,
    config: &ProbeTraceConfig,
    receiver: Option<(Vec3, f64)>,
    collect_chords: bool,
    out: &mut RayChunkAccum,
) {
    let low_end = band_range.start.max(3).min(band_range.end);
    let high_start = band_range.start.max(3).min(band_range.end);

    for bounce in start_bounce..config.max_bounces {
        if t_cur >= config.max_time_s {
            break;
        }
        let max_dist = (config.max_time_s - t_cur) * c + pitch;
        let cast = occ.cast(pos, dir, max_dist);
        let Some(hit) = cast.hit else {
            if bounce == 0 && band_range.start == 0 {
                out.escaped_first += 1;
            }
            break;
        };

        let dist = hit.t.max(0.0);
        let t_next = t_cur + dist / c;
        let p_hit = pos + dir * dist;
        out.expand_reach(p_hit);

        if band_range.start == 0 {
            let chord_q = ((dist * FIXED_CHORD_SCALE) + 0.5).max(0.0) as u128;
            out.chord_sum_fixed = out.chord_sum_fixed.saturating_add(chord_q);
            out.chord_count += 1;
            if collect_chords && (5..=7).contains(&bounce) {
                out.renewal_chords_s.push(dist / c);
            }
        }

        // Accumulate total flying energy over `[t_cur, t_next]` via 4 midpoint samples.
        let dt_seg = t_next - t_cur;
        if dt_seg > 0.0 {
            let bin_scale = dt_seg / (4.0 * config.dt_bin_s);
            for k in 0..4usize {
                let frac = (k as f64 + 0.5) * 0.25;
                let tk = t_cur + frac * dt_seg;
                if tk >= config.max_time_s {
                    continue;
                }
                let bk = (tk / config.dt_bin_s) as usize;
                if bk >= bins {
                    continue;
                }
                for b in band_range.clone() {
                    let ek =
                        if m_air[b] > 0.0 { energy[b] * exp(-m_air[b] * frac * dist) } else { energy[b] };
                    let contrib = ek * bin_scale;
                    if config.float_thread_order_control {
                        out.hist_total_float[b][bk] += contrib;
                    } else {
                        let q = ((contrib * PROBE_FIXED_SCALE) + 0.5).max(0.0) as u64;
                        out.hist_total_fixed[b][bk] = out.hist_total_fixed[b][bk].saturating_add(q);
                    }
                }
            }
        }

        // Optional spherical receiver chord accumulation (`SA-2` Schroeder check).
        if let Some((rec_pos, rec_r)) = receiver {
            let rc = rec_pos - pos;
            let tc = rc.dot(dir).clamp(0.0, dist);
            let perp = rc - dir * tc;
            let dmin2 = perp.dot(perp);
            let r2 = rec_r * rec_r;
            if dmin2 < r2 {
                let half = (r2 - dmin2).max(0.0).sqrt();
                let tin = (tc - half).clamp(0.0, dist);
                let tout = (tc + half).clamp(0.0, dist);
                let chord = tout - tin;
                if chord > 0.0 {
                    let s_mid = 0.5 * (tin + tout);
                    let tm = t_cur + s_mid / c;
                    if tm < config.max_time_s {
                        let bk = (tm / config.dt_bin_s) as usize;
                        if bk < bins {
                            for b in band_range.clone() {
                                let e_mid = if m_air[b] > 0.0 {
                                    energy[b] * exp(-m_air[b] * s_mid)
                                } else {
                                    energy[b]
                                };
                                let q = ((e_mid * chord * PROBE_FIXED_SCALE) + 0.5).max(0.0) as u64;
                                out.hist_rec_fixed[b][bk] = out.hist_rec_fixed[b][bk].saturating_add(q);
                            }
                        }
                    }
                }
            }
        }

        if bounce + 1 == config.max_bounces && band_range.start == 0 {
            let bk = ((t_next / config.dt_bin_s) as usize).min(bins - 1);
            out.terminated_bins[bk] = out.terminated_bins[bk].saturating_add(1);
        }

        let mat = world.static_material_at(hit.cell);
        let alpha_arr = mat.absorption();
        let mut any_alive = false;
        for b in band_range.clone() {
            let e_air = if m_air[b] > 0.0 { energy[b] * exp(-m_air[b] * dist) } else { energy[b] };
            let alpha = alpha_arr[b].clamp(0.0, 1.0);
            let refl =
                if config.energy_as_amplitude_control { (1.0 - alpha) * (1.0 - alpha) } else { 1.0 - alpha };
            energy[b] = e_air * refl;
            if energy[b] > energy_floor {
                any_alive = true;
            }
        }
        if !any_alive || t_next >= config.max_time_s {
            break;
        }

        let n_arr = entry_face_normal(occ, pos, dir, hit.cell, dist);
        let stair_normal = Vec3::new(n_arr[0] as f64, n_arr[1] as f64, n_arr[2] as f64);
        let (low_norm, low_s_stair) = world.surface_normal_and_scattering(
            hit.cell,
            stair_normal,
            125.0,
            c,
            config.use_coarse_normals,
            config.enable_stair_scattering,
        );
        let (high_norm, high_s_stair) = world.surface_normal_and_scattering(
            hit.cell,
            stair_normal,
            2_000.0,
            c,
            config.use_coarse_normals,
            config.enable_stair_scattering,
        );
        let s_mat = mat.scattering().clamp(0.0, 1.0);
        let s_low = s_mat.max(low_s_stair);
        let s_high = s_mat.max(high_s_stair);

        // If low (< 500 Hz) and high (>= 500 Hz) bands diverge on a sloped stair-stepped face,
        // split the high-band tail once cleanly from this bounce.
        let diverges = allow_split
            && band_range.start < 3
            && band_range.end > 3
            && (low_norm.dot(high_norm) < 0.995 || (s_low - s_high).abs() > 1.0e-6);

        let u_scat = unit(seed, ray_idx, bounce as u64 + 1, 2);
        let next_pos_for = |surf_norm: Vec3| -> Vec3 {
            // Step into the air cell along the entry stair normal (plus a small safety offset
            // along the active reflection normal) so the next DDA starts cleanly in air.
            let mut p = p_hit + stair_normal * eps_step + surf_norm * (0.25 * eps_step);
            if let Some(c_pos) = occ_cell_if_occupied(occ, p) {
                let _ = c_pos;
                p = p_hit + stair_normal * (10.0 * eps_step);
            }
            p
        };

        if diverges {
            let raw_high = if u_scat < s_high {
                sample_diffuse_bounce(seed, ray_idx, bounce as u64, high_norm, config.bounce_law)
            } else {
                reflect_specular(dir, high_norm)
            };
            let high_dir = ensure_into_air(dir, raw_high, stair_normal);
            let high_pos = next_pos_for(high_norm);
            trace_single_branch(
                world,
                occ,
                high_pos,
                high_dir,
                t_next,
                energy,
                bounce + 1,
                high_start..band_range.end,
                false,
                c,
                m_air,
                bins,
                seed,
                ray_idx,
                pitch,
                eps_step,
                energy_floor,
                config,
                receiver,
                false,
                out,
            );
            // Continue low bands (`0..3`) in the main loop.
            let raw_low = if u_scat < s_low {
                sample_diffuse_bounce(seed, ray_idx, bounce as u64, low_norm, config.bounce_law)
            } else {
                reflect_specular(dir, low_norm)
            };
            let low_dir = ensure_into_air(dir, raw_low, stair_normal);
            pos = next_pos_for(low_norm);
            dir = low_dir;
            t_cur = t_next;
            // Recurse for `0..low_end` with `allow_split = false` so band_range stays exact.
            trace_single_branch(
                world,
                occ,
                pos,
                dir,
                t_cur,
                energy,
                bounce + 1,
                band_range.start..low_end,
                false,
                c,
                m_air,
                bins,
                seed,
                ray_idx,
                pitch,
                eps_step,
                energy_floor,
                config,
                receiver,
                false,
                out,
            );
            return;
        }

        let (active_norm, active_s) =
            if band_range.start >= 3 { (high_norm, s_high) } else { (low_norm, s_low) };
        let raw_dir = if u_scat < active_s {
            sample_diffuse_bounce(seed, ray_idx, bounce as u64, active_norm, config.bounce_law)
        } else {
            reflect_specular(dir, active_norm)
        };
        dir = ensure_into_air(dir, raw_dir, stair_normal);
        pos = next_pos_for(active_norm);
        t_cur = t_next;
    }
}

#[inline]
fn ensure_into_air(dir_in: Vec3, candidate: Vec3, stair_normal: Vec3) -> Vec3 {
    if candidate.dot(stair_normal) > 1.0e-3 {
        return candidate;
    }
    let fallback = reflect_specular(dir_in, stair_normal);
    if fallback.dot(stair_normal) > 1.0e-3 { fallback } else { stair_normal }
}

#[inline]
fn occ_cell_if_occupied(occ: &Occupancy, p: Vec3) -> Option<[i64; 3]> {
    let grid = occ.grid();
    let cell = [
        portable_floor_i64((p.x - grid.origin.x) / grid.pitch),
        portable_floor_i64((p.y - grid.origin.y) / grid.pitch),
        portable_floor_i64((p.z - grid.origin.z) / grid.pitch),
    ];
    if occ.is_occupied(cell) { Some(cell) } else { None }
}

fn default_renewal_alpha(world: &AcousticWorld) -> [f64; EAR_BANDS] {
    if let Some(m) = world.materials().first() {
        *m.absorption()
    } else {
        *AcousticWorld::default_concrete_material().absorption()
    }
}

/// Solves the renewal equation `(1 - alpha) * mean(exp(gamma * tau_k)) * exp(-m_air * c * tau_k) = 1`
/// on `chords_s` by bisection and returns `T60 = 60 / (10 * log10(e) * gamma)`, seconds
/// (`docs/research/audio.md` §2.5, `SA-2`).
#[must_use]
pub fn solve_renewal_t60_s(chords_s: &[f64], alpha: f64, m_air_per_m: f64, c_m_s: f64) -> Option<f64> {
    if chords_s.is_empty() || !(0.0..1.0).contains(&alpha) {
        return None;
    }
    if alpha == 0.0 && m_air_per_m <= 0.0 {
        return Some(MAX_PROBE_T60_S);
    }
    let inv_n = 1.0 / (chords_s.len() as f64);
    let eval = |g: f64| -> f64 {
        let mut sum = 0.0;
        for &tau in chords_s {
            let exponent = (g - m_air_per_m * c_m_s) * tau;
            let e_term = if exponent >= 700.0 {
                return f64::INFINITY;
            } else if exponent <= -700.0 {
                0.0
            } else {
                exp(exponent)
            };
            sum += e_term;
        }
        (1.0 - alpha) * sum * inv_n
    };
    let mut lo = 0.0;
    let mut hi = 400.0;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if eval(mid) > 1.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let gamma = 0.5 * (lo + hi);
    if gamma <= 1.0e-12 {
        Some(MAX_PROBE_T60_S)
    } else {
        Some((60.0 / (10.0 * LOG10_E * gamma)).min(MAX_PROBE_T60_S))
    }
}

fn fit_t60_from_total_energy(hist: &[f64], terminated_bins: &[u64], total_rays: usize, dt_bin_s: f64) -> f64 {
    let n = hist.len();
    if n < 6 || total_rays == 0 {
        return 0.0;
    }
    // 5-bin moving average (`audio_room.py` line 168).
    let mut smooth = vec![0.0; n];
    for (i, dst) in smooth.iter_mut().enumerate() {
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(n - 1);
        let mut s = 0.0;
        for &v in &hist[lo..=hi] {
            s += v;
        }
        *dst = s * 0.2;
    }

    // Find earliest bin where bounce-cap attrition starts (>= 5 % of rays finished max_bounces).
    let term_thresh = ((total_rays as f64) * 0.05).max(1.0) as u64;
    let mut cum_term = 0u64;
    let mut i_cap = n;
    for (i, &cnt) in terminated_bins.iter().enumerate() {
        cum_term = cum_term.saturating_add(cnt);
        if cum_term >= term_thresh {
            i_cap = i.saturating_sub(3);
            break;
        }
    }

    let mut i_start = ((0.02 / dt_bin_s) as usize).min(n - 1);
    if i_cap <= i_start + 4 {
        i_start = (i_cap / 5).max(1).min(i_cap.saturating_sub(1));
    }
    if i_start >= i_cap || smooth[i_start] <= 1.0e-30 {
        return 0.0;
    }

    let ref_e = smooth[i_start];
    let mut level_db = Vec::with_capacity(i_cap - i_start);
    let mut times_s = Vec::with_capacity(i_cap - i_start);
    for (offset, &val) in smooth[i_start..i_cap].iter().enumerate() {
        if val <= 1.0e-30 {
            break;
        }
        let db = 10.0 * portable_log10(val / ref_e);
        if db < -40.0 {
            break;
        }
        level_db.push(db);
        times_s.push(((i_start + offset) as f64) * dt_bin_s);
    }

    if level_db.len() < 4 {
        return 0.0;
    }
    let min_db = level_db.iter().copied().fold(0.0, f64::min);

    // Prefer the `-3 .. -30 dB` window when decay reaches `-30 dB`, matching `audio_room.py`.
    let (fit_t, fit_l): (Vec<f64>, Vec<f64>) = if min_db <= -30.0 {
        times_s
            .iter()
            .zip(level_db.iter())
            .filter(|(_, l)| **l <= -3.0 && **l >= -30.0)
            .map(|(&t, &l)| (t, l))
            .unzip()
    } else {
        (times_s, level_db)
    };

    if fit_t.len() < 3 {
        return 0.0;
    }
    let slope = linear_regression_slope(&fit_t, &fit_l);
    if slope >= -1.0e-6 {
        return 0.0;
    }
    (-60.0 / slope).clamp(0.0, MAX_PROBE_T60_S)
}

/// Computes `T60` via Schroeder backward integration (`T20 × 3`, `-5` to `-25 dB`) over a
/// time-binned energy histogram (`SA-2`, `SA-10`).
#[must_use]
pub fn schroeder_t20_x3(energy_bins: &[f64], dt_bin_s: f64) -> f64 {
    if energy_bins.len() < 4 || !(dt_bin_s.is_finite() && dt_bin_s > 0.0) {
        return 0.0;
    }
    let mut sch = vec![0.0; energy_bins.len()];
    let mut acc = 0.0;
    for i in (0..energy_bins.len()).rev() {
        acc += energy_bins[i].max(0.0);
        sch[i] = acc;
    }
    if sch[0] <= 1.0e-30 {
        return 0.0;
    }
    let mut fit_t = Vec::new();
    let mut fit_l = Vec::new();
    for (i, &s_val) in sch.iter().enumerate() {
        if s_val <= 1.0e-30 {
            break;
        }
        let db = 10.0 * portable_log10(s_val / sch[0]);
        if (-25.0..=-5.0).contains(&db) {
            fit_t.push((i as f64) * dt_bin_s);
            fit_l.push(db);
        }
    }
    if fit_t.len() < 3 {
        return 0.0;
    }
    let slope = linear_regression_slope(&fit_t, &fit_l);
    if slope >= -1.0e-6 { 0.0 } else { (-60.0 / slope).clamp(0.0, MAX_PROBE_T60_S) }
}

fn linear_regression_slope(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        num += dx * (yi - my);
        den += dx * dx;
    }
    if den <= 1.0e-18 { 0.0 } else { num / den }
}

/// Evaluates directional reflection directions of a ray bundle striking `world` near `wall_point`
/// along `incident_dir` at `frequency_hz` (`SA-2b`).
///
/// Returns `(outgoing_directions, mean_effective_scattering)` using the exact same
/// [`AcousticWorld::surface_normal_and_scattering`] and diffuse/specular rule as [`trace_probe`].
#[must_use]
pub fn trace_surface_reflection_bundle(
    world: &AcousticWorld,
    air: &AirMedium,
    origins: &[Vec3],
    incident_dir: Vec3,
    max_t: f64,
    frequency_hz: f64,
    config: &ProbeTraceConfig,
) -> (Vec<Vec3>, f64) {
    let Some(occ) = world.static_occupancy().map(std::sync::Arc::as_ref) else {
        return (Vec::new(), 0.0);
    };
    let dir = incident_dir.normalised();
    let c = air.sound_speed_m_s();
    let mut dirs = Vec::with_capacity(origins.len());
    let mut s_sum = 0.0;
    for (idx, &o) in origins.iter().enumerate() {
        let cast = occ.cast(o, dir, max_t);
        let Some(hit) = cast.hit else {
            continue;
        };
        let n_arr = entry_face_normal(occ, o, dir, hit.cell, hit.t);
        let stair_n = Vec3::new(n_arr[0] as f64, n_arr[1] as f64, n_arr[2] as f64);
        let (norm, s_stair) = world.surface_normal_and_scattering(
            hit.cell,
            stair_n,
            frequency_hz,
            c,
            config.use_coarse_normals,
            config.enable_stair_scattering,
        );
        let s_mat = world.static_material_at(hit.cell).scattering().clamp(0.0, 1.0);
        let s_eff = s_mat.max(s_stair);
        s_sum += s_eff;
        let u_scat = unit(0x5341_3242, idx as u64, 1, 2);
        let out_dir = if u_scat < s_eff {
            sample_diffuse_bounce(0x5341_3242, idx as u64, 0, norm, config.bounce_law)
        } else {
            reflect_specular(dir, norm)
        };
        dirs.push(out_dir);
    }
    let mean_s = if dirs.is_empty() { 0.0 } else { s_sum / (dirs.len() as f64) };
    (dirs, mean_s)
}

/// Configuration for a world-snapped [`ProbeField`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeFieldConfig {
    /// World-snapped cubic grid spacing between adjacent probes, metres (`2.0 m` default).
    pub spacing_m: f64,
    /// World-space grid origin of probe cell `[0, 0, 0]`, metres.
    pub origin: Vec3,
    /// Per-probe ray trace settings.
    pub trace: ProbeTraceConfig,
}

impl Default for ProbeFieldConfig {
    fn default() -> Self {
        Self { spacing_m: DEFAULT_PROBE_SPACING_M, origin: Vec3::ZERO, trace: ProbeTraceConfig::default() }
    }
}

impl ProbeFieldConfig {
    /// Validates grid spacing, origin and trace configuration.
    ///
    /// # Errors
    /// Returns [`AudioError`] if `spacing_m` is non-positive/non-finite or `trace` is invalid.
    pub fn validate(&self) -> Result<(), AudioError> {
        if !(self.spacing_m.is_finite() && (0.5..=32.0).contains(&self.spacing_m)) {
            return Err(AudioError::InvalidAirMedium { field: "probe_spacing_m", value: self.spacing_m });
        }
        if !self.origin.x.is_finite() || !self.origin.y.is_finite() || !self.origin.z.is_finite() {
            return Err(AudioError::InvalidAirMedium { field: "probe_origin", value: self.origin.x });
        }
        let _ = self.trace.validate()?;
        Ok(())
    }
}

/// World-snapped lattice of reverberation probes providing history-free trilinear parameter lookup
/// and deterministic incremental edits (`SA-9`).
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeField {
    config: ProbeFieldConfig,
    probes: BTreeMap<[i64; 3], ProbeData>,
}

impl ProbeField {
    /// Builds a [`ProbeField`] covering every world-snapped lattice point inside `bounds`
    /// (`<= MAX_PROBE_GRID_PROBES`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if `config` is invalid or the grid spans more than
    /// [`MAX_PROBE_GRID_PROBES`] probes.
    pub fn build(
        world: &AcousticWorld,
        air: &AirMedium,
        config: ProbeFieldConfig,
        bounds: &Aabb,
    ) -> Result<Self, AudioError> {
        config.validate()?;
        let lo = [
            portable_floor_i64((bounds.lo.x - config.origin.x) / config.spacing_m),
            portable_floor_i64((bounds.lo.y - config.origin.y) / config.spacing_m),
            portable_floor_i64((bounds.lo.z - config.origin.z) / config.spacing_m),
        ];
        let hi = [
            portable_floor_i64((bounds.hi.x - config.origin.x) / config.spacing_m) + 1,
            portable_floor_i64((bounds.hi.y - config.origin.y) / config.spacing_m) + 1,
            portable_floor_i64((bounds.hi.z - config.origin.z) / config.spacing_m) + 1,
        ];
        let span = |a: i64, b: i64| -> u128 { if b < a { 0 } else { (b - a + 1) as u128 } };
        let count = span(lo[0], hi[0]).saturating_mul(span(lo[1], hi[1])).saturating_mul(span(lo[2], hi[2]));
        if count > (MAX_PROBE_GRID_PROBES as u128) {
            return Err(AudioError::InvalidAirMedium { field: "probe_grid_count", value: count as f64 });
        }
        let mut cells = Vec::with_capacity(count as usize);
        for iz in lo[2]..=hi[2] {
            for iy in lo[1]..=hi[1] {
                for ix in lo[0]..=hi[0] {
                    cells.push([ix, iy, iz]);
                }
            }
        }
        Self::build_cells(world, air, config, &cells)
    }

    /// Builds a [`ProbeField`] for an explicit list of world-snapped lattice `cells` in the given
    /// order (supporting forward, reverse and shuffled build-order invariance verification in
    /// `SA-9`).
    ///
    /// # Errors
    /// Returns [`AudioError`] if `config` is invalid or `cells.len() > MAX_PROBE_GRID_PROBES`.
    pub fn build_cells(
        world: &AcousticWorld,
        air: &AirMedium,
        config: ProbeFieldConfig,
        cells: &[[i64; 3]],
    ) -> Result<Self, AudioError> {
        config.validate()?;
        if cells.len() > MAX_PROBE_GRID_PROBES {
            return Err(AudioError::InvalidAirMedium {
                field: "probe_grid_count",
                value: cells.len() as f64,
            });
        }
        let mut probes = BTreeMap::new();
        for &cell in cells {
            let pos = cell_world_position(&config, cell);
            let data = trace_probe(world, air, cell, pos, &config.trace)?;
            probes.insert(cell, data);
        }
        Ok(Self { config, probes })
    }

    /// Field configuration.
    #[must_use]
    pub const fn config(&self) -> &ProbeFieldConfig {
        &self.config
    }

    /// Deterministic `BTreeMap` of stored probes keyed by world lattice cell `[ix, iy, iz]`.
    #[must_use]
    pub const fn probes(&self) -> &BTreeMap<[i64; 3], ProbeData> {
        &self.probes
    }

    /// Marks and rebuilds only the probes whose `reach_bounds` (or solid cell neighbourhood)
    /// overlap any edited [`Aabb`] padded by the coarse-LOD normal halo (`SA-9`), returning the
    /// number of probes rebuilt.
    ///
    /// # Errors
    /// Propagates [`AudioError`] if tracing a dirty probe fails validation.
    pub fn apply_edits(
        &mut self,
        world: &AcousticWorld,
        air: &AirMedium,
        edit_aabbs: &[Aabb],
    ) -> Result<usize, AudioError> {
        if edit_aabbs.is_empty() {
            return Ok(0);
        }
        let pitch = world.static_occupancy().map_or(0.25, |o| o.grid().pitch);
        let coarse_step = pitch * f64::from(1u32 << world.coarse_level());
        let halo = 2.0 * coarse_step + pitch + 1.0e-4;

        let padded_edits: Vec<Aabb> = edit_aabbs
            .iter()
            .map(|b| Aabb::new(b.lo - Vec3::new(halo, halo, halo), b.hi + Vec3::new(halo, halo, halo)))
            .collect();

        let mut dirty_cells = Vec::new();
        for (&cell, data) in &self.probes {
            let is_dirty = if let Some(reach) = data.reach_bounds {
                padded_edits.iter().any(|eb| reach.overlaps(eb))
            } else {
                // Solid probe or no recorded reach: check if any edit overlaps the probe cell's box.
                let pad_p = Vec3::new(halo, halo, halo);
                let pbox = Aabb::new(data.position - pad_p, data.position + pad_p);
                padded_edits.iter().any(|eb| pbox.overlaps(eb))
            };
            if is_dirty {
                dirty_cells.push(cell);
            }
        }

        for &cell in &dirty_cells {
            let pos = cell_world_position(&self.config, cell);
            let data = trace_probe(world, air, cell, pos, &self.config.trace)?;
            self.probes.insert(cell, data);
        }
        Ok(dirty_cells.len())
    }

    /// Pure-function trilinear interpolation of the `8` surrounding world-snapped probes at
    /// `listener_pos` (zero history, independent of any prior listener position, `SA-9`).
    #[must_use]
    pub fn sample_trilinear(&self, listener_pos: Vec3) -> ReverbParams {
        if self.probes.is_empty()
            || !listener_pos.x.is_finite()
            || !listener_pos.y.is_finite()
            || !listener_pos.z.is_finite()
        {
            return ReverbParams::dry();
        }
        let inv = 1.0 / self.config.spacing_m;
        let fx = (listener_pos.x - self.config.origin.x) * inv;
        let fy = (listener_pos.y - self.config.origin.y) * inv;
        let fz = (listener_pos.z - self.config.origin.z) * inv;
        let ix = portable_floor_i64(fx);
        let iy = portable_floor_i64(fy);
        let iz = portable_floor_i64(fz);
        let tx = (fx - (ix as f64)).clamp(0.0, 1.0);
        let ty = (fy - (iy as f64)).clamp(0.0, 1.0);
        let tz = (fz - (iz as f64)).clamp(0.0, 1.0);

        let mut w_sum = 0.0;
        let mut t60_acc = [0.0; EAR_BANDS];
        let mut e2l_acc = [0.0; EAR_BANDS];
        let mut mfp_acc = 0.0;

        for dz in 0..=1i64 {
            let wz = if dz == 0 { 1.0 - tz } else { tz };
            for dy in 0..=1i64 {
                let wy = if dy == 0 { 1.0 - ty } else { ty };
                for dx in 0..=1i64 {
                    let wx = if dx == 0 { 1.0 - tx } else { tx };
                    let w = wx * wy * wz;
                    if w <= 0.0 {
                        continue;
                    }
                    let Some(p) = self.probes.get(&[ix + dx, iy + dy, iz + dz]) else {
                        continue;
                    };
                    if p.in_solid {
                        continue;
                    }
                    w_sum += w;
                    for b in 0..EAR_BANDS {
                        t60_acc[b] += w * p.t60_s[b];
                        e2l_acc[b] += w * p.early_to_late[b];
                    }
                    mfp_acc += w * p.mean_free_path_m;
                }
            }
        }

        if w_sum <= 1.0e-12 {
            // Fallback to nearest non-solid probe inside a `1`-cell radius when listener sits on
            // the boundary of the traced probe box.
            let mut best: Option<(f64, &ProbeData)> = None;
            for p in self.probes.values() {
                if p.in_solid {
                    continue;
                }
                let d2 = (p.position - listener_pos).dot(p.position - listener_pos);
                if d2 <= 3.0 * self.config.spacing_m * self.config.spacing_m
                    && best.is_none_or(|(bd2, _)| d2 < bd2)
                {
                    best = Some((d2, p));
                }
            }
            if let Some((_, p)) = best {
                let wet_gain = compute_wet_gain_from_probe(&p.t60_s, &p.early_to_late);
                return ReverbParams {
                    t60_s: p.t60_s,
                    early_to_late: p.early_to_late,
                    wet_gain,
                    mean_free_path_m: p.mean_free_path_m,
                };
            }
            return ReverbParams::dry();
        }

        let inv_w = 1.0 / w_sum;
        let mut t60_s = [0.0; EAR_BANDS];
        let mut early_to_late = [0.0; EAR_BANDS];
        for b in 0..EAR_BANDS {
            t60_s[b] = t60_acc[b] * inv_w;
            early_to_late[b] = e2l_acc[b] * inv_w;
        }
        let mean_free_path_m = mfp_acc * inv_w;
        let wet_gain = compute_wet_gain_from_probe(&t60_s, &early_to_late);
        ReverbParams { t60_s, early_to_late, wet_gain, mean_free_path_m }
    }
}

#[inline]
fn cell_world_position(config: &ProbeFieldConfig, cell: [i64; 3]) -> Vec3 {
    Vec3::new(
        config.origin.x + (cell[0] as f64) * config.spacing_m,
        config.origin.y + (cell[1] as f64) * config.spacing_m,
        config.origin.z + (cell[2] as f64) * config.spacing_m,
    )
}

fn compute_wet_gain_from_probe(t60_s: &[f64; EAR_BANDS], early_to_late: &[f64; EAR_BANDS]) -> f64 {
    let mean_t60 = t60_s.iter().sum::<f64>() / (EAR_BANDS as f64);
    if mean_t60 <= 0.02 {
        return 0.0;
    }
    let mean_e2l = early_to_late.iter().sum::<f64>() / (EAR_BANDS as f64);
    (1.0 / (1.0 + mean_e2l).sqrt()).clamp(0.0, 1.0)
}

/// Configuration for the `8`-line Jot/Hadamard [`FdnReverb`] (`SA-10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FdnConfig {
    /// Audio sample rate, hertz (`48 000 Hz` default).
    pub sample_rate_hz: u32,
    /// Delay line lengths in samples (`<= MAX_FDN_DELAY_SAMPLES`).
    pub delay_lengths: [usize; FDN_LINES],
    /// Parameter ramp duration in samples (`>= MIN_RAMP_SAMPLES` in production).
    pub ramp_samples: usize,
    /// Whether each line's decay gain matches its own `delay_lengths[i]` (`true` in production;
    /// `false` is the `SA-10` unmatched-gain control arm).
    pub match_gains_to_lengths: bool,
    /// Line index whose delay length is reused for all 8 lines when `match_gains_to_lengths` is
    /// `false` (`0` default).
    pub unmatched_gain_line: usize,
}

impl Default for FdnConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: SAMPLE_RATE_HZ,
            delay_lengths: FDN_DELAY_SAMPLES,
            ramp_samples: crate::DEFAULT_RAMP_SAMPLES,
            match_gains_to_lengths: true,
            unmatched_gain_line: 0,
        }
    }
}

impl FdnConfig {
    /// Validates sample rate, delay lengths and ramp duration.
    ///
    /// # Errors
    /// Returns [`AudioError`] if `sample_rate_hz == 0`, any delay length is `0` or
    /// `> MAX_FDN_DELAY_SAMPLES`, or `ramp_samples < 30 ms`.
    pub fn validate(&self) -> Result<(), AudioError> {
        if self.sample_rate_hz == 0 {
            return Err(AudioError::InvalidSampleRate { sample_rate_hz: self.sample_rate_hz });
        }
        let min_ramp = crate::min_ramp_samples_for_rate(self.sample_rate_hz);
        if self.ramp_samples < min_ramp {
            return Err(AudioError::RampTooShort {
                requested_samples: self.ramp_samples,
                min_samples: min_ramp,
            });
        }
        for &len in &self.delay_lengths {
            if len == 0 || len > MAX_FDN_DELAY_SAMPLES {
                return Err(AudioError::DelayTooLong {
                    requested_samples: len,
                    max_samples: MAX_FDN_DELAY_SAMPLES,
                });
            }
        }
        Ok(())
    }
}

/// One calibrated 2nd-order Butterworth high-shelf section (`|H|^2 = (1 + v * omega^4) / (1 +
/// omega^4)`) with fixed poles and smoothly ramped numerator coefficients `(b0, b1, b2)`.
#[derive(Clone, Copy, Debug)]
struct FdnShelfStage {
    k_tan: f64,
    k_sq: f64,
    inv_d0: f64,
    a1: f64,
    a2: f64,
    b0: Ramp,
    b1: Ramp,
    b2: Ramp,
    s1: f64,
    s2: f64,
}

impl FdnShelfStage {
    fn try_new(cutoff_hz: f64, sr_f: f64, ramp_samples: usize, sr: u32) -> Result<Self, AudioError> {
        let clamped = cutoff_hz.min(0.495 * sr_f);
        let (s, c) = sin_cos_turns(0.5 * clamped / sr_f);
        let k_tan = s / c.max(1.0e-9);
        let k_sq = k_tan * k_tan;
        let d0 = k_sq + SQRT_2 * k_tan + 1.0;
        let inv_d0 = 1.0 / d0;
        let a1 = 2.0 * (k_sq - 1.0) * inv_d0;
        let a2 = (k_sq - SQRT_2 * k_tan + 1.0) * inv_d0;
        Ok(Self {
            k_tan,
            k_sq,
            inv_d0,
            a1,
            a2,
            b0: Ramp::try_new(1.0, ramp_samples, sr)?,
            b1: Ramp::try_new(a1, ramp_samples, sr)?,
            b2: Ramp::try_new(a2, ramp_samples, sr)?,
            s1: 0.0,
            s2: 0.0,
        })
    }

    fn set_ratio(&mut self, v_pow_gain: f64, snap: bool) {
        if (v_pow_gain - 1.0).abs() <= 1.0e-15 {
            if snap {
                self.b0.snap(1.0);
                self.b1.snap(self.a1);
                self.b2.snap(self.a2);
            } else {
                self.b0.set_target(1.0);
                self.b1.set_target(self.a1);
                self.b2.set_target(self.a2);
            }
            return;
        }
        let sqrt_v = v_pow_gain.max(0.0).sqrt();
        let fourth_v = sqrt_v.sqrt();
        let mid = SQRT_2 * fourth_v * self.k_tan;
        let nb0 = (self.k_sq + mid + sqrt_v) * self.inv_d0;
        let nb1 = 2.0 * (self.k_sq - sqrt_v) * self.inv_d0;
        let nb2 = (self.k_sq - mid + sqrt_v) * self.inv_d0;
        if snap {
            self.b0.snap(nb0);
            self.b1.snap(nb1);
            self.b2.snap(nb2);
        } else {
            self.b0.set_target(nb0);
            self.b1.set_target(nb1);
            self.b2.set_target(nb2);
        }
    }

    fn reset(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let b0 = self.b0.next_sample();
        let b1 = self.b1.next_sample();
        let b2 = self.b2.next_sample();
        let y = b0 * x + self.s1;
        self.s1 = (b1 * x - self.a1 * y) + self.s2;
        self.s2 = b2 * x - self.a2 * y;
        y
    }
}

/// Per-line 8-octave-band calibrated damping filter for [`FdnReverb`].
#[derive(Clone, Debug)]
struct FdnLineFilter {
    stages: [FdnShelfStage; SHELF_STAGES],
    omega4: [[f64; SHELF_STAGES]; EAR_BANDS],
    dc_gain: Ramp,
    cached_gains: [f64; EAR_BANDS],
}

impl FdnLineFilter {
    fn try_new(ramp_samples: usize, sr: u32) -> Result<Self, AudioError> {
        let sr_f = f64::from(sr);
        let stages = [
            FdnShelfStage::try_new(EAR_CROSSOVERS_HZ[0], sr_f, ramp_samples, sr)?,
            FdnShelfStage::try_new(EAR_CROSSOVERS_HZ[1], sr_f, ramp_samples, sr)?,
            FdnShelfStage::try_new(EAR_CROSSOVERS_HZ[2], sr_f, ramp_samples, sr)?,
            FdnShelfStage::try_new(EAR_CROSSOVERS_HZ[3], sr_f, ramp_samples, sr)?,
            FdnShelfStage::try_new(EAR_CROSSOVERS_HZ[4], sr_f, ramp_samples, sr)?,
            FdnShelfStage::try_new(EAR_CROSSOVERS_HZ[5], sr_f, ramp_samples, sr)?,
            FdnShelfStage::try_new(EAR_CROSSOVERS_HZ[6], sr_f, ramp_samples, sr)?,
        ];
        let mut omega4 = [[0.0; SHELF_STAGES]; EAR_BANDS];
        for (i, &f_band) in EAR_BAND_CENTRES_HZ.iter().enumerate() {
            let clamped = f_band.min(0.495 * sr_f);
            let (s, c) = sin_cos_turns(0.5 * clamped / sr_f);
            let tan_f = s / c.max(1.0e-9);
            for (k, st) in stages.iter().enumerate() {
                let om = tan_f / st.k_tan;
                let om2 = om * om;
                omega4[i][k] = om2 * om2;
            }
        }
        Ok(Self {
            stages,
            omega4,
            dc_gain: Ramp::try_new(0.0, ramp_samples, sr)?,
            cached_gains: [0.0; EAR_BANDS],
        })
    }

    fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
    }

    fn set_gains(&mut self, gains: &[f64; EAR_BANDS], snap: bool) {
        if !snap && *gains == self.cached_gains {
            return;
        }
        self.cached_gains = *gains;
        let g0 = gains[0].clamp(0.0, 0.999_999);
        if gains.iter().all(|&g| (g - gains[0]).abs() <= 1.0e-12) {
            if snap {
                self.dc_gain.snap(g0);
            } else {
                self.dc_gain.set_target(g0);
            }
            for st in &mut self.stages {
                st.set_ratio(1.0, snap);
            }
            return;
        }
        let mut dc = g0.max(1.0e-12);
        let mut v = [1.0; SHELF_STAGES];
        for k in 0..SHELF_STAGES {
            let prev = gains[k].max(1.0e-12);
            let next = gains[k + 1].max(1.0e-12);
            let ratio = next / prev;
            v[k] = (ratio * ratio).clamp(1.0e-4, 1.0e4);
        }
        for _ in 0..48 {
            let mut prod0 = 1.0;
            for k in 0..SHELF_STAGES {
                let c = self.omega4[0][k];
                prod0 *= (1.0 + v[k] * c) / (1.0 + c);
            }
            let prod0_sqrt = prod0.max(1.0e-18).sqrt();
            dc = g0 / prod0_sqrt;
            for k in 0..SHELF_STAGES {
                let i = k + 1;
                let mut other = dc * dc;
                for (m, &vm) in v.iter().enumerate() {
                    if m != k {
                        let c = self.omega4[i][m];
                        other *= (1.0 + vm * c) / (1.0 + c);
                    }
                }
                if other > 1.0e-18 {
                    let c_ik = self.omega4[i][k];
                    let g_i = gains[i].clamp(0.0, 0.999_999);
                    let wanted_pow = (g_i * g_i) / other;
                    let raw_v = (wanted_pow * (1.0 + c_ik) - 1.0) / c_ik;
                    v[k] = 0.5 * v[k] + 0.5 * raw_v.clamp(1.0e-4, 1.0e4);
                }
            }
        }
        if snap {
            self.dc_gain.snap(dc.clamp(0.0, 1.0));
        } else {
            self.dc_gain.set_target(dc.clamp(0.0, 1.0));
        }
        for (st, &vk) in self.stages.iter_mut().zip(v.iter()) {
            st.set_ratio(vk, snap);
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let mut y = x;
        for st in &mut self.stages {
            y = st.process(y);
        }
        y * self.dc_gain.next_sample()
    }
}

/// Eight-line Jot Feedback Delay Network with an orthonormal `8 × 8` Walsh–Hadamard mixing
/// matrix and per-line calibrated 8-band decay filters (`SA-10`).
#[derive(Clone, Debug)]
pub struct FdnReverb {
    config: FdnConfig,
    buffers: Vec<Vec<f64>>,
    write_pos: [usize; FDN_LINES],
    filters: Vec<FdnLineFilter>,
    target_t60_s: [f64; EAR_BANDS],
    active_tail: bool,
}

impl FdnReverb {
    /// Constructs a silent [`FdnReverb`] validated against [`FdnConfig`].
    ///
    /// # Errors
    /// Propagates [`AudioError`] if `config.validate()` fails.
    pub fn try_new(config: FdnConfig) -> Result<Self, AudioError> {
        config.validate()?;
        let buffers = config.delay_lengths.iter().map(|&len| vec![0.0; len]).collect();
        let mut filters = Vec::with_capacity(FDN_LINES);
        for _ in 0..FDN_LINES {
            filters.push(FdnLineFilter::try_new(config.ramp_samples, config.sample_rate_hz)?);
        }
        Ok(Self {
            config,
            buffers,
            write_pos: [0; FDN_LINES],
            filters,
            target_t60_s: [0.0; EAR_BANDS],
            active_tail: false,
        })
    }

    /// Active FDN configuration.
    #[must_use]
    pub const fn config(&self) -> &FdnConfig {
        &self.config
    }

    /// Clears all delay lines and filter states to `0.0`.
    pub fn reset(&mut self) {
        for buf in &mut self.buffers {
            buf.fill(0.0);
        }
        self.write_pos = [0; FDN_LINES];
        for f in &mut self.filters {
            f.reset();
        }
        self.active_tail = false;
    }

    /// Updates the target per-band `T60` (`63 Hz … 8 kHz`, seconds) on all `8` lines, computing
    /// Jot decay gains `g_{i,b} = 10^(-3 m_i / (f_s T60[b]))` (`SA-10`).
    pub fn set_target_t60(&mut self, t60_s: &[f64; EAR_BANDS], snap: bool) {
        self.target_t60_s = *t60_s;
        let sr = f64::from(self.config.sample_rate_hz);
        let any_nonzero = t60_s.iter().any(|&t| t.is_finite() && t > 1.0e-4);
        if any_nonzero {
            self.active_tail = true;
        }
        for i in 0..FDN_LINES {
            let m_eff = if self.config.match_gains_to_lengths {
                self.config.delay_lengths[i]
            } else {
                self.config.delay_lengths[self.config.unmatched_gain_line.min(FDN_LINES - 1)]
            };
            let mut gains = [0.0; EAR_BANDS];
            for (b, &t60) in t60_s.iter().enumerate() {
                gains[b] = if t60.is_finite() && t60 > 1.0e-4 {
                    let exponent = (-3.0 * LN_10 * (m_eff as f64)) / (sr * t60);
                    if exponent <= -700.0 { 0.0 } else { exp(exponent).clamp(0.0, 0.999_999) }
                } else {
                    0.0
                };
            }
            self.filters[i].set_gains(&gains, snap);
        }
    }

    /// Whether the FDN has non-zero reverberation target or active energy.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active_tail
    }

    /// Steps the 8-line Hadamard FDN by one mono input sample `input_mono` and returns the `8`
    /// delay-line tap outputs `[y_0, …, y_7]`.
    #[inline]
    pub fn process_sample_lines(&mut self, input_mono: f64) -> [f64; FDN_LINES] {
        let mut read_vals = [0.0; FDN_LINES];
        for i in 0..FDN_LINES {
            let wp = self.write_pos[i];
            let raw = self.buffers[i][wp];
            read_vals[i] = self.filters[i].process(raw);
        }
        let mixed = hadamard8_orthonormal(read_vals);
        let inj = input_mono * INV_SQRT_8;
        for i in 0..FDN_LINES {
            let wp = self.write_pos[i];
            let len = self.config.delay_lengths[i];
            self.buffers[i][wp] = inj + mixed[i];
            let next_wp = wp + 1;
            self.write_pos[i] = if next_wp >= len { 0 } else { next_wp };
        }
        read_vals
    }

    /// Steps the FDN by one sample and projects the `8` lines onto a decorrelated orthonormal
    /// stereo pair `(left, right)`.
    #[inline]
    pub fn process_sample_stereo(&mut self, input_mono: f64) -> StereoFrame {
        let y = self.process_sample_lines(input_mono);
        // Orthogonal Walsh output weights (`||l|| = ||r|| = 1`, `l · r = 0`).
        let left = (y[0] - y[1] + y[2] - y[3] + y[4] - y[5] + y[6] - y[7]) * INV_SQRT_8;
        let right = (y[0] + y[1] - y[2] - y[3] + y[4] + y[5] - y[6] - y[7]) * INV_SQRT_8;
        StereoFrame::new(left, right)
    }
}

/// Normalised `8 × 8` Walsh–Hadamard transform (`H_8 / sqrt(8)`, orthonormal `A^T A = I`).
#[inline]
fn hadamard8_orthonormal(mut x: [f64; FDN_LINES]) -> [f64; FDN_LINES] {
    for half in [1usize, 2, 4] {
        let step = half * 2;
        let mut i = 0;
        while i < FDN_LINES {
            for j in 0..half {
                let a = x[i + j];
                let b = x[i + j + half];
                x[i + j] = a + b;
                x[i + j + half] = a - b;
            }
            i += step;
        }
    }
    for v in &mut x {
        *v *= INV_SQRT_8;
    }
    x
}

/// Listener-frame unit direction (`1 / sqrt(3) * (±1, ±1, ±1)`) for FDN line `line_idx` (`0..8`)
/// when feeding [`crate::AmbisonicBus`].
#[must_use]
pub fn fdn_ambisonic_direction(line_idx: usize) -> Vec3 {
    let d = FDN_AMBISONIC_DIRECTIONS[line_idx % FDN_LINES];
    Vec3::new(d[0] * INV_SQRT_3, d[1] * INV_SQRT_3, d[2] * INV_SQRT_3)
}
