//! `R3`–`R4` echoes and early reflections: deterministic 256-ray listener-centred Fibonacci
//! sphere fan, first-hit distance histogram and planar reflector clustering, image-source delay taps
//! (`2d / c`, `(1 - alpha)^(1/2) / (2d)`), and flagged `R4` diffracted reflection paths
//! (`TASK-S31-07`, `docs/research/audio.md` §§2.4, 2.6, 6.2 `SA-11`, 9.2, 10).
//!
//! Conventions and determinism rules:
//! - SI units throughout: world positions in metres `(x east, y north, z up)`, delays in seconds
//!   (`s`), sound speed in `m/s`;
//! - **Deterministic ray fan**: [`fibonacci_sphere_direction`] uses only `+ - * / sqrt` and
//!   [`cav_core::trig::sin_cos_turns`] with zero mutable RNG state and identical directions on
//!   every tick;
//! - **Bit-exact arithmetic & ordered storage**: reflector clusters live in a [`BTreeMap`] and are
//!   sorted deterministically (`0` `HashMap`, `0` `mul_add`, `0` platform `libm`, `0` `unsafe`).

use std::cmp::Reverse;
use std::collections::BTreeMap;

use cav_core::acoustics::EAR_BANDS;
use cav_core::cadence::keyed;
use cav_core::maths::{Pose, Vec3};
use cav_core::trig::sin_cos_turns;
use cav_core::voxel::ray::plane;

use crate::air::AirMedium;
use crate::material::AcousticMaterial;
use crate::occlusion::{AcousticWorld, OcclusionStats, entry_face_normal, find_diffraction_path};
use crate::{AudioError, MIN_DISTANCE_M, portable_rint_i64};

/// Default ray count in the deterministic listener-centred Fibonacci echo fan (`256`;
/// `docs/research/audio.md` §2.4, §9.2).
pub const ECHO_FAN_RAYS: usize = 256;

/// Hard upper bound on echo-fan ray count (`docs/slices/S2.md` §3.1 `A32`).
pub const MAX_ECHO_FAN_RAYS: usize = 1_024;

/// Hard upper bound on distance-histogram bins for the echo fan (`docs/slices/S2.md` §3.1 `A32`).
pub const MAX_ECHO_HIST_BINS: usize = 1_024;

/// Default maximum ray length for the echo fan, metres (`200.0 m`; `2d = 400 m` ≈ `1.17 s`).
pub const DEFAULT_ECHO_MAX_DIST_M: f64 = 200.0;

/// Default distance-histogram bin width for the echo fan, metres (`0.5 m`).
pub const DEFAULT_ECHO_HIST_BIN_M: f64 = 0.5;

/// Hard upper bound on planar reflector candidates retained from one echo fan
/// (`docs/slices/S2.md` §3.1 `A32`).
pub const MAX_REFLECTOR_CANDIDATES: usize = 64;

/// Default per-source early-reflection / echo tap cap in `R3` (`8`; `docs/research/audio.md` §9.2).
pub const DEFAULT_ECHO_TAPS: usize = 8;

/// Hard upper bound on per-source early-reflection / echo taps (`docs/slices/S2.md` §3.1 `A32`).
pub const MAX_ECHO_TAPS: usize = 16;

/// Deterministic unit direction `index` (`0 .. count`) on the unit sphere using a Fibonacci
/// golden-angle spiral (`+ - * / sqrt` and [`cav_core::trig::sin_cos_turns`] only).
///
/// Identical across every control tick, worker thread count, and platform (`SA-7`, `SA-11`).
#[must_use]
pub fn fibonacci_sphere_direction(index: usize, count: usize) -> Vec3 {
    if count == 0 || index >= count {
        return Vec3::Y;
    }
    // Golden-angle fraction in turns: (3 - sqrt(5)) / 2 = 1 / phi^2.
    let golden_turns = 0.5 * (3.0 - 5.0_f64.sqrt());
    let n = count as f64;
    let idx_f = (index as f64) + 0.5;
    let z = (1.0 - (2.0 * idx_f) / n).clamp(-1.0, 1.0);
    let r_xy = (1.0 - z * z).max(0.0).sqrt();
    let turns = idx_f * golden_turns;
    let (s, c) = sin_cos_turns(turns);
    Vec3::new(r_xy * c, r_xy * s, z).normalised()
}

/// Configuration for the deterministic Fibonacci echo & early-reflection fan (`SA-11`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EchoFanConfig {
    /// Ray count in the listener-centred Fibonacci fan (`256` default; `1 ..= MAX_ECHO_FAN_RAYS`).
    pub rays: usize,
    /// Maximum ray cast distance from the listener, metres (`200.0 m` default).
    pub max_dist_m: f64,
    /// First-hit distance-histogram bin width, metres (`0.5 m` default).
    pub hist_bin_m: f64,
    /// Minimum reflection arrival delay, seconds (`0.0 s` default so both early reflections and
    /// `>= 50 ms` echoes are captured).
    pub min_delay_s: f64,
    /// Minimum supporting hit count per reflector plane (`1` default when flat-face continuity
    /// holds; `>= 2` otherwise).
    pub min_cluster_rays: usize,
    /// Maximum reflection taps emitted per source (`8` default in `R3`; `<= MAX_ECHO_TAPS`).
    pub max_taps_per_source: usize,
    /// Whether to use coarse-LOD octahedral normals on sloped walls (`true` default).
    pub use_coarse_normals: bool,
    /// Whether `R4` diffracted early-reflection paths are enabled (`false` default; behind flag).
    pub enable_r4_diffraction_paths: bool,
}

impl Default for EchoFanConfig {
    fn default() -> Self {
        Self {
            rays: ECHO_FAN_RAYS,
            max_dist_m: DEFAULT_ECHO_MAX_DIST_M,
            hist_bin_m: DEFAULT_ECHO_HIST_BIN_M,
            min_delay_s: 0.0,
            min_cluster_rays: 1,
            max_taps_per_source: DEFAULT_ECHO_TAPS,
            use_coarse_normals: true,
            enable_r4_diffraction_paths: false,
        }
    }
}

impl EchoFanConfig {
    /// Validates ray count, distance bounds, histogram bin count, and per-source tap cap against
    /// `docs/slices/S2.md` §3.1 (`A32`) before allocating.
    ///
    /// # Errors
    /// Returns [`AudioError`] if any parameter is non-finite, zero, or exceeds its hard cap.
    pub fn validate(&self) -> Result<usize, AudioError> {
        if self.rays == 0 || self.rays > MAX_ECHO_FAN_RAYS {
            return Err(AudioError::InvalidAirMedium { field: "echo_fan_rays", value: self.rays as f64 });
        }
        if !(self.max_dist_m.is_finite() && (0.5..=2_000.0).contains(&self.max_dist_m)) {
            return Err(AudioError::InvalidAirMedium { field: "echo_max_dist_m", value: self.max_dist_m });
        }
        if !(self.hist_bin_m.is_finite() && self.hist_bin_m > 0.0) {
            return Err(AudioError::InvalidAirMedium { field: "echo_hist_bin_m", value: self.hist_bin_m });
        }
        let raw_bins = self.max_dist_m / self.hist_bin_m;
        let bins_i = portable_rint_i64(raw_bins).max(1);
        let bins = if (bins_i as f64) * self.hist_bin_m < self.max_dist_m {
            (bins_i + 1) as usize
        } else {
            bins_i as usize
        };
        if bins > MAX_ECHO_HIST_BINS {
            return Err(AudioError::InvalidAirMedium { field: "echo_hist_bins", value: bins as f64 });
        }
        if !(self.min_delay_s.is_finite() && self.min_delay_s >= 0.0) {
            return Err(AudioError::InvalidAirMedium { field: "echo_min_delay_s", value: self.min_delay_s });
        }
        if self.min_cluster_rays == 0 {
            return Err(AudioError::InvalidAirMedium { field: "echo_min_cluster_rays", value: 0.0 });
        }
        if self.max_taps_per_source > MAX_ECHO_TAPS {
            return Err(AudioError::InvalidAirMedium {
                field: "max_echo_taps",
                value: self.max_taps_per_source as f64,
            });
        }
        Ok(bins)
    }
}

/// Planar reflector cluster extracted from the listener-centred 256-ray Fibonacci fan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectorPlane {
    /// Deterministic key derived from quantised plane normal and offset for cross-tick DSP slot
    /// matching (`SA-6`).
    pub tap_key: u64,
    /// Unit outward surface normal pointing from the wall into air.
    pub normal: Vec3,
    /// Representative world-space point lying on the reflector plane, metres.
    pub point: Vec3,
    /// Perpendicular distance from the listener to this reflector plane `(p_l - point) · normal`,
    /// metres (`> 0`).
    pub plane_dist_m: f64,
    /// Representative acoustic material of this reflector.
    pub material: AcousticMaterial,
    /// Number of Fibonacci fan rays hitting this plane.
    pub hit_count: usize,
    /// Shortest raw ray hit distance among hits in this cluster, metres.
    pub min_hit_dist_m: f64,
}

/// Output of one deterministic 256-ray listener-centred Fibonacci fan trace (`trace_echo_fan`).
#[derive(Clone, Debug, PartialEq)]
pub struct EchoFanResult {
    /// Total rays cast (`config.rays` when world is non-empty, `0` when world has no geometry).
    pub rays_cast: usize,
    /// First-hit distance histogram (`hist_bin_m` bin width).
    pub distance_histogram: Vec<u16>,
    /// Histogram bin width, metres.
    pub hist_bin_m: f64,
    /// Sorted reflector plane candidates (`<= MAX_REFLECTOR_CANDIDATES`).
    pub reflectors: Vec<ReflectorPlane>,
}

/// One resolved first-order specular (or flagged `R4` diffracted) reflection tap for a specific
/// source–listener pair (`SA-11`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EchoTapCandidate {
    /// Deterministic plane key (`tap_key`, including `is_diffracted` bit).
    pub tap_key: u64,
    /// Total propagation path length `|p_img - p_l| + delta_diff`, metres.
    pub path_length_m: f64,
    /// Arrival delay `path_length_m / c`, seconds.
    pub delay_s: f64,
    /// Unit vector in world space from the listener toward the tap arrival direction (the
    /// reflection point on the wall, or the foreground diffracting edge for an occluded leg).
    pub dir_to_tap: Vec3,
    /// World-space specular reflection point on the wall plane, metres.
    pub reflection_point: Vec3,
    /// Image-source world position `p_s - 2 ((p_s - p_plane) · n) n`, metres.
    pub image_source_pos: Vec3,
    /// Outward unit normal of the reflecting plane.
    pub plane_normal: Vec3,
    /// Representative point on the reflecting plane, metres.
    pub plane_point: Vec3,
    /// Dimensionless `1 / path_length_m` spherical spreading factor (before source power scale).
    pub spreading_gain: f64,
    /// Per-octave-band reflection * air absorption (* Fresnel diffraction when `is_diffracted`)
    /// linear amplitude gains (`63 Hz … 8 kHz`).
    pub band_gains: [f64; EAR_BANDS],
    /// Combined excess propagation amplitude `spreading_gain * band_gains[b]` relative to `1 m`
    /// free field (`20 lg(1 / (2d)) + 10 lg(1 - alpha_b)` for a normal-incidence flat wall).
    pub excess_band_gains: [f64; EAR_BANDS],
    /// Whether this tap passed through a foreground edge diffraction path (`R4` flag only).
    pub is_diffracted: bool,
    /// Extra diffraction path difference `delta >= 0` (`0.0` for unoccluded specular taps), metres.
    pub diffraction_delta_m: f64,
    /// Diffraction edge point if `is_diffracted` is `true`.
    pub diffraction_edge: Option<Vec3>,
}

#[derive(Clone, Copy, Debug)]
struct PlaneAccum {
    hit_count: usize,
    has_flat_continuity: bool,
    normal_sum: Vec3,
    point_sum: Vec3,
    best_align: f64,
    best_normal: Vec3,
    best_point: Vec3,
    best_mat: AcousticMaterial,
    min_hit_dist_m: f64,
}

/// Casts the deterministic 256-ray Fibonacci sphere fan from `listener_pos`, populates the
/// first-hit distance histogram, and clusters planar reflectors (`SA-11`).
///
/// # Errors
/// Propagates [`AudioError`] if `config.validate()` fails.
pub fn trace_echo_fan(
    world: &AcousticWorld,
    air: &AirMedium,
    listener_pos: Vec3,
    config: &EchoFanConfig,
    body_pose: &dyn Fn(u64) -> Pose,
    stats: &mut OcclusionStats,
) -> Result<EchoFanResult, AudioError> {
    let bins = config.validate()?;
    let mut distance_histogram = vec![0u16; bins];

    if !listener_pos.x.is_finite()
        || !listener_pos.y.is_finite()
        || !listener_pos.z.is_finite()
        || (world.static_occupancy().is_none() && world.bodies().is_empty())
    {
        return Ok(EchoFanResult {
            rays_cast: 0,
            distance_histogram,
            hist_bin_m: config.hist_bin_m,
            reflectors: Vec::new(),
        });
    }

    let c = air.sound_speed_m_s();
    let static_occ = world.static_occupancy().map(std::sync::Arc::as_ref);
    let pitch = static_occ
        .map(|o| o.grid().pitch)
        .or_else(|| world.bodies().first().map(|b| b.occupancy.grid().pitch))
        .unwrap_or(0.25);
    let plane_quant_m = (0.5 * pitch).clamp(0.05, 0.5);

    let mut local_stats = OcclusionStats::default();
    let mut clusters: BTreeMap<([i64; 3], i64), PlaneAccum> = BTreeMap::new();

    for i in 0..config.rays {
        let dir = fibonacci_sphere_direction(i, config.rays);
        let Some(hit) = world.cast_closest(listener_pos, dir, config.max_dist_m, body_pose, &mut local_stats)
        else {
            continue;
        };
        let dist = hit.distance();
        if !dist.is_finite() || dist <= 1.0e-4 {
            continue;
        }
        let bin = ((dist / config.hist_bin_m) as usize).min(bins - 1);
        distance_histogram[bin] = distance_histogram[bin].saturating_add(1);

        let p_hit = listener_pos + dir * dist;
        let stair_n = hit.outward_normal(world, listener_pos, dir);
        let normal = match hit {
            crate::occlusion::WorldHit::Static(h)
                if config.use_coarse_normals && world.has_coarse_normals() =>
            {
                let (n_c, _) = world.surface_normal_and_scattering(h.cell, stair_n, 250.0, c, true, false);
                let align = n_c.dot(stair_n);
                if align > 0.05 && align < 0.995 { n_c } else { stair_n }
            }
            _ => stair_n,
        };
        if normal == Vec3::ZERO || dir.dot(normal) >= -1.0e-4 {
            continue;
        }

        // For axis-aligned static faces, snap `p_hit` along the entry plane exactly.
        let p_plane = match hit {
            crate::occlusion::WorldHit::Static(h) if (normal - stair_n).length() <= 1.0e-6 => {
                if let Some(occ) = static_occ {
                    let grid = occ.grid();
                    let n_arr = entry_face_normal(occ, listener_pos, dir, h.cell, h.t);
                    let mut arr = p_hit.to_array();
                    for ax in 0..3 {
                        if n_arr[ax] != 0 {
                            let idx = if n_arr[ax] > 0 { h.cell[ax] + 1 } else { h.cell[ax] };
                            arr[ax] = plane(grid, ax, idx);
                        }
                    }
                    Vec3::from_array(arr)
                } else {
                    p_hit
                }
            }
            _ => p_hit,
        };

        let has_flat_continuity = match hit {
            crate::occlusion::WorldHit::Static(h) => static_occ.is_some_and(|occ| {
                let n_arr = entry_face_normal(occ, listener_pos, dir, h.cell, h.t);
                let f_ax = n_arr.iter().position(|&v| v != 0).unwrap_or(0);
                let u_ax = (f_ax + 1) % 3;
                let v_ax = (f_ax + 2) % 3;
                let mut adj_count = 0usize;
                for &(ax, s) in &[(u_ax, 1i64), (u_ax, -1), (v_ax, 1), (v_ax, -1)] {
                    let mut c_adj = h.cell;
                    c_adj[ax] += s;
                    let mut c_front = c_adj;
                    c_front[f_ax] += n_arr[f_ax];
                    if occ.is_occupied(c_adj) && !occ.is_occupied(c_front) {
                        adj_count += 1;
                    }
                }
                adj_count >= 1
            }),
            crate::occlusion::WorldHit::Body { index, .. } => {
                world.bodies()[index].occupancy.cells().len() >= 4
            }
        };

        let n_q = [
            portable_rint_i64(normal.x * 64.0),
            portable_rint_i64(normal.y * 64.0),
            portable_rint_i64(normal.z * 64.0),
        ];
        let plane_offset = normal.dot(p_plane);
        let d_q = portable_rint_i64(plane_offset / plane_quant_m);
        let key = (n_q, d_q);

        let align = -dir.dot(normal);
        let mat = *hit.material(world);

        clusters
            .entry(key)
            .and_modify(|acc| {
                acc.hit_count += 1;
                acc.has_flat_continuity |= has_flat_continuity;
                acc.normal_sum = acc.normal_sum + normal;
                acc.point_sum = acc.point_sum + p_plane;
                if align > acc.best_align {
                    acc.best_align = align;
                    acc.best_normal = normal;
                    acc.best_point = p_plane;
                    acc.best_mat = mat;
                }
                if dist < acc.min_hit_dist_m {
                    acc.min_hit_dist_m = dist;
                }
            })
            .or_insert(PlaneAccum {
                hit_count: 1,
                has_flat_continuity,
                normal_sum: normal,
                point_sum: p_plane,
                best_align: align,
                best_normal: normal,
                best_point: p_plane,
                best_mat: mat,
                min_hit_dist_m: dist,
            });
    }

    stats.echo_rays += local_stats.occlusion_rays;
    stats.dda_steps += local_stats.dda_steps;

    let mut reflectors = Vec::new();
    for ((n_q, d_q), acc) in clusters {
        if acc.hit_count < config.min_cluster_rays {
            continue;
        }
        if acc.hit_count == 1 && !acc.has_flat_continuity {
            continue;
        }
        let avg_n = acc.normal_sum.normalised();
        if avg_n == Vec3::ZERO {
            continue;
        }
        let (normal, point) = if avg_n.dot(acc.best_normal) > 0.999 {
            (acc.best_normal, acc.best_point)
        } else {
            (avg_n, acc.point_sum * (1.0 / (acc.hit_count as f64)))
        };
        let plane_dist_m = (listener_pos - point).dot(normal);
        if !plane_dist_m.is_finite() || plane_dist_m <= 0.1 {
            continue;
        }
        let tap_key = keyed(n_q[0] as u64, n_q[1] as u64, n_q[2] as u64, d_q as u64);
        reflectors.push(ReflectorPlane {
            tap_key,
            normal,
            point,
            plane_dist_m,
            material: acc.best_mat,
            hit_count: acc.hit_count,
            min_hit_dist_m: acc.min_hit_dist_m,
        });
    }

    reflectors.sort_by(|a, b| {
        Reverse(a.hit_count)
            .cmp(&Reverse(b.hit_count))
            .then_with(|| a.plane_dist_m.total_cmp(&b.plane_dist_m))
            .then_with(|| a.tap_key.cmp(&b.tap_key))
    });
    reflectors.truncate(MAX_REFLECTOR_CANDIDATES);

    Ok(EchoFanResult {
        rays_cast: config.rays,
        distance_histogram,
        hist_bin_m: config.hist_bin_m,
        reflectors,
    })
}

/// Evaluates first-order image-source taps (and flagged `R4` diffracted reflection paths when
/// `config.enable_r4_diffraction_paths` is `true`) against `fan.reflectors` for `(source_pos,
/// listener_pos)`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn trace_echo_taps_for_source(
    world: &AcousticWorld,
    air: &AirMedium,
    fan: &EchoFanResult,
    source_pos: Vec3,
    listener_pos: Vec3,
    max_path_m: f64,
    enable_air_absorption: bool,
    config: &EchoFanConfig,
    body_pose: &dyn Fn(u64) -> Pose,
    stats: &mut OcclusionStats,
) -> Vec<EchoTapCandidate> {
    if config.max_taps_per_source == 0
        || fan.reflectors.is_empty()
        || !source_pos.x.is_finite()
        || !source_pos.y.is_finite()
        || !source_pos.z.is_finite()
        || !listener_pos.x.is_finite()
        || !listener_pos.y.is_finite()
        || !listener_pos.z.is_finite()
    {
        return Vec::new();
    }

    let c = air.sound_speed_m_s();
    let static_occ = world.static_occupancy().map(std::sync::Arc::as_ref);
    let pitch = static_occ
        .map(|o| o.grid().pitch)
        .or_else(|| world.bodies().first().map(|b| b.occupancy.grid().pitch))
        .unwrap_or(0.25);
    let air_nudge = (0.1 * pitch).max(1.0e-3);

    let mut local_cast_stats = OcclusionStats::default();
    let mut local_diff_stats = OcclusionStats::default();
    let mut taps = Vec::new();

    for refl in &fan.reflectors {
        let d_l = (listener_pos - refl.point).dot(refl.normal);
        let d_s = (source_pos - refl.point).dot(refl.normal);
        if d_l <= 0.1 || d_s <= 0.1 {
            continue;
        }

        let image_source_pos = source_pos - refl.normal * (2.0 * d_s);
        let delta_img = image_source_pos - listener_pos;
        let dist_img = delta_img.length();
        if !dist_img.is_finite() || dist_img < MIN_DISTANCE_M || dist_img > max_path_m {
            continue;
        }
        let dir_to_img = delta_img * (1.0 / dist_img);
        let denom = dir_to_img.dot(refl.normal);
        if denom >= -1.0e-6 {
            continue;
        }
        let t_refl = -d_l / denom;
        if !t_refl.is_finite() || t_refl <= 0.05 {
            continue;
        }
        let p_refl = listener_pos + dir_to_img * t_refl;

        // Verify Leg 1 (listener -> reflection point) and Leg 2 (source -> reflection point).
        let cast1 = world.cast_closest(
            listener_pos,
            dir_to_img,
            t_refl + 2.0 * pitch,
            body_pose,
            &mut local_cast_stats,
        );

        let mut tap_mat = refl.material;
        let mut p_refl_exact = p_refl;
        let mut dir_to_tap = dir_to_img;
        let mut total_path_m = dist_img;
        let mut is_diffracted = false;
        let mut diffraction_delta_m = 0.0;
        let mut diffraction_edge = None;
        let mut diff_gains = [1.0; EAR_BANDS];

        let mut leg1_clear = false;
        let mut leg1_obs: Option<(crate::occlusion::WorldHit, f64)> = None;
        if let Some(h1) = cast1 {
            let h1_n = h1.outward_normal(world, listener_pos, dir_to_img);
            if (h1.distance() - t_refl).abs() <= 2.0 * pitch && h1_n.dot(refl.normal) > 0.5 {
                leg1_clear = true;
                tap_mat = *h1.material(world);
                p_refl_exact = listener_pos + dir_to_img * h1.distance();
            } else if h1.distance() < t_refl - 2.0 * pitch {
                leg1_obs = Some((h1, h1.distance()));
            }
        }

        if !leg1_clear {
            if !config.enable_r4_diffraction_paths {
                continue;
            }
            let Some((obs_hit, _)) = leg1_obs else {
                continue;
            };
            // Ensure reflector exists behind the foreground obstacle around `p_refl`.
            if let Some(occ) = static_occ {
                let wall_probe = p_refl - refl.normal * (0.5 * pitch);
                let grid = occ.grid();
                let cell = [
                    crate::portable_floor_i64((wall_probe.x - grid.origin.x) / grid.pitch),
                    crate::portable_floor_i64((wall_probe.y - grid.origin.y) / grid.pitch),
                    crate::portable_floor_i64((wall_probe.z - grid.origin.z) / grid.pitch),
                ];
                if !occ.is_occupied(cell) {
                    continue;
                }
            }
            let p_refl_air = p_refl + refl.normal * air_nudge;
            if !world.is_segment_clear(source_pos, p_refl_air, body_pose, &mut local_cast_stats) {
                continue;
            }
            let rev_diff = listener_pos - p_refl_air;
            let rev_len = rev_diff.length();
            if rev_len <= 1.0e-4 {
                continue;
            }
            let rev_dir = rev_diff * (1.0 / rev_len);
            let Some(obs_from_refl) =
                world.cast_closest(p_refl_air, rev_dir, rev_len, body_pose, &mut local_cast_stats)
            else {
                let _ = obs_hit;
                continue;
            };
            let Some(diff1) = find_diffraction_path(
                world,
                p_refl_air,
                listener_pos,
                rev_dir,
                rev_len,
                obs_from_refl,
                c,
                false,
                body_pose,
                &mut local_diff_stats,
            ) else {
                continue;
            };
            is_diffracted = true;
            diffraction_delta_m = diff1.path_diff_m;
            diffraction_edge = Some(diff1.edge_point);
            total_path_m = dist_img + diff1.path_diff_m;
            dir_to_tap = diff1.dir_to_edge;
            diff_gains = diff1.band_gains;
            local_diff_stats.r4_diffraction_paths += 1;
        } else {
            // Leg 1 is clear; verify Leg 2 (source -> reflection point).
            let p_refl_air = p_refl_exact + refl.normal * air_nudge;
            let seg2 = p_refl_air - source_pos;
            let len2 = seg2.length();
            if len2 <= 1.0e-4 {
                continue;
            }
            let dir2 = seg2 * (1.0 / len2);
            let cast2 = world.cast_closest(source_pos, dir2, len2, body_pose, &mut local_cast_stats);
            if let Some(obs2) = cast2
                && obs2.distance() < len2 - air_nudge
            {
                if !config.enable_r4_diffraction_paths {
                    continue;
                }
                let Some(diff2) = find_diffraction_path(
                    world,
                    source_pos,
                    p_refl_air,
                    dir2,
                    len2,
                    obs2,
                    c,
                    false,
                    body_pose,
                    &mut local_diff_stats,
                ) else {
                    continue;
                };
                is_diffracted = true;
                diffraction_delta_m = diff2.path_diff_m;
                diffraction_edge = Some(diff2.edge_point);
                total_path_m = dist_img + diff2.path_diff_m;
                diff_gains = diff2.band_gains;
                local_diff_stats.r4_diffraction_paths += 1;
            }
        }

        if !total_path_m.is_finite() || total_path_m < MIN_DISTANCE_M || total_path_m > max_path_m {
            continue;
        }
        let delay_s = total_path_m / c;
        if delay_s < config.min_delay_s {
            continue;
        }

        let refl_amp = tap_mat.band_reflection_amplitude();
        let air_gains = if enable_air_absorption {
            air.band_air_absorption_gains(total_path_m)
        } else {
            [1.0; EAR_BANDS]
        };
        let spreading_gain = 1.0 / total_path_m;
        let mut band_gains = [0.0; EAR_BANDS];
        let mut excess_band_gains = [0.0; EAR_BANDS];
        for b in 0..EAR_BANDS {
            let g = refl_amp[b] * air_gains[b] * diff_gains[b];
            band_gains[b] = g;
            excess_band_gains[b] = spreading_gain * g;
        }

        let tap_key = if is_diffracted { keyed(refl.tap_key, 1, 0, 0x5234_4449) } else { refl.tap_key };

        taps.push(EchoTapCandidate {
            tap_key,
            path_length_m: total_path_m,
            delay_s,
            dir_to_tap,
            reflection_point: p_refl_exact,
            image_source_pos,
            plane_normal: refl.normal,
            plane_point: refl.point,
            spreading_gain,
            band_gains,
            excess_band_gains,
            is_diffracted,
            diffraction_delta_m,
            diffraction_edge,
        });
    }

    taps.sort_by(|a, b| a.delay_s.total_cmp(&b.delay_s).then_with(|| a.tap_key.cmp(&b.tap_key)));
    taps.truncate(config.max_taps_per_source);

    stats.echo_rays += local_cast_stats.occlusion_rays;
    stats.diffraction_rays += local_diff_stats.diffraction_rays;
    stats.r4_diffraction_paths += local_diff_stats.r4_diffraction_paths;
    stats.graph_nodes += local_diff_stats.graph_nodes;
    stats.graph_expansions += local_diff_stats.graph_expansions;
    stats.dda_steps += local_cast_stats.dda_steps + local_diff_stats.dda_steps;
    stats.echo_taps += taps.len() as u64;

    taps
}
