//! Visual-only wind sway and leaf-flutter sidecar (`TASK-S6-34`, `docs/research/sway.md` §§3–4):
//! per-voxel pivot/weight sidecars (`≤ 2 B`/voxel), zero-bloat packing into `QuadArena` `word.y`
//! bits `16..23` and `GpuRigQuad.coords[3]`, smooth modal bend (`1 + L ≤ 1.25`), `1 px` per-leaf
//! flutter attenuation (`d_1px ≈ 72 m` for `3 cm` flutter), and exact CPU twins of `sway.wgsl`.
//!
//! Units and frames: positions are target-relative metres (`x` east, `y` north, `z` up); time is in
//! seconds; wind speeds are in metres per second; angular size is in pixels at `1080` rows
//! (`s = 1713 px`, `κ = 1.41`, `docs/research/lod-transitions.md` §10).

use std::f32::consts::{PI, TAU};

use bytemuck::{Pod, Zeroable};
use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::world::ChunkCells;
use cav_core::wind::{AnalyticWind, WindField};
use cav_sim::SceneSpec;
pub use cav_sim::materials::SwayKind;
use cav_sim::materials::SwayRuleSpec;
use cav_sim::rig::Gait;

/// Nominal vertical pixel scale at `1080` rows and `35°` vertical FOV (`lod-transitions.md` §10.1).
pub const ONE_PX_SCALE: f32 = 1713.0;
/// Worst-case perspective corner magnification across a `16:9` viewport (`lod-transitions.md` §10.1).
pub const ONE_PX_KAPPA: f32 = 1.41;
/// Spatial wrap period for camera-relative wave phases, metres (must match `WORLD_WRAP_M`).
pub const WIND_WRAP_M: f64 = 256.0;
/// Default ambient visual breeze speed used when a swaying material is drawn in the beauty look
/// without an explicit `SceneSpec::wind` or `Gait::Sway` wind driver, metres per second.
pub const DEFAULT_VISUAL_WIND_SPEED_MPS: f64 = 3.0;

/// Two-byte per-voxel pivot and weight sidecar entry (`sway.md` §§3, 4.1).
///
/// `packed` fits directly into bits `16..23` of `QuadArena` `word.y` (zero `QuadArena` bloat) and
/// bits `0..7` of `GpuRigQuad.coords[3]`:
/// - bits `0..=2`: `SwayKind` tag (`0..=5`)
/// - bits `3..=6`: 4-bit quantised bend/flutter weight (`0..=15` mapped to `0.0..=1.0`, when bit 7 is 0),
///   or 4-bit per-corner rigid-pin mask (`c.x + 2 * c.y`) when bit `7` (`0x80`) is set
/// - bit `7`: `0` for legacy weight mode, `1` (`0x80`) for `WorldGpu` per-corner pin mask mode
///
/// `pivot_q` stores a quantised pivot coordinate (`0..=255` mapped to `0.0..=1.0`) for CPU-side
/// pivot lookups and rig/mesh sidecar generation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SwaySidecarEntry {
    /// Packed `kind` (3 bits) and quantised weight (4 bits, bit 7 = 0).
    pub packed: u8,
    /// Quantised relative pivot coordinate (`0..=255`).
    pub pivot_q: u8,
}

impl SwaySidecarEntry {
    /// Encodes a [`SwayKind`], normalised bend/flutter `weight` (`0..=1`), and normalised `pivot`
    /// (`0..=1`) into two bytes.
    #[must_use]
    pub fn new(kind: SwayKind, weight: f32, pivot: f32) -> Self {
        Self { packed: pack_sway_byte(kind, weight), pivot_q: (pivot.clamp(0.0, 1.0) * 255.0).round() as u8 }
    }

    /// Decodes the [`SwayKind`] (`SwayKind::None` for reserved tags `6..=7`).
    #[must_use]
    pub const fn kind(self) -> SwayKind {
        match SwayKind::from_u8(self.packed & 7) {
            Some(k) => k,
            None => SwayKind::None,
        }
    }

    /// Decodes the quantised bend/flutter weight in `[0.0, 1.0]`.
    #[must_use]
    pub fn weight(self) -> f32 {
        f32::from((self.packed >> 3) & 15) / 15.0
    }

    /// Decodes the quantised pivot coordinate in `[0.0, 1.0]`.
    #[must_use]
    pub fn pivot(self) -> f32 {
        f32::from(self.pivot_q) / 255.0
    }
}

/// Packs a [`SwayKind`] (`0..=5`) and normalised `weight` (`0..=1`) into bits `0..=6` for
/// `QuadArena` `word.y` (`sway_byte_of`) and `GpuRigQuad.coords[3]`, leaving bit `7` (`0x80`)
/// strictly `0` so legacy weights never collide with `0x80`-tagged per-corner pin masks.
#[must_use]
pub fn pack_sway_byte(kind: SwayKind, weight: f32) -> u8 {
    let w_q = (weight.clamp(0.0, 1.0) * 15.0).round() as u8;
    (kind.as_u8() & 7) | ((w_q & 15) << 3)
}

/// Packs a [`SwayKind`] (`0..=5`) and 4-bit per-corner free-vertex pin mask (`0..=15`, bit
/// `c.x + 2 * c.y` = `1` when free, `0` when pinned to a rigid solid voxel) with bit `7` (`0x80`)
/// set for watertight `WorldGpu` quads.
#[must_use]
pub const fn pack_corner_sway_byte(kind: SwayKind, corner_free_mask: u8) -> u8 {
    (kind.as_u8() & 7) | ((corner_free_mask & 15) << 3) | 0x80
}

/// Unpacks `(SwayKind, weight)` from an 8-bit `word.y` sway sidecar byte (`0` decodes to
/// `(SwayKind::None, 0.0)`).
#[must_use]
pub fn unpack_sway_byte(byte: u8) -> (SwayKind, f32) {
    let kind = SwayKind::from_u8(byte & 7).unwrap_or(SwayKind::None);
    let weight = f32::from((byte >> 3) & 15) / 15.0;
    (kind, weight)
}

/// Per-voxel pivot/weight sidecar built beside a chunk's [`ChunkCells`] (`sway.md` §§3, 4.1).
///
/// Holds `0` bytes on heap when no voxel in the chunk sways.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SwaySidecar {
    /// One 2-byte entry per leaf of the chunk (empty when rigid).
    pub entries: Vec<SwaySidecarEntry>,
}

impl SwaySidecar {
    /// Builds a per-leaf sidecar for `cells` from the material rule slice `rules` (indexed by
    /// world material) and a world-space `pivot_z` / `height_scale_m` for smooth weight grading.
    /// Returns an empty (`0`-byte) sidecar if none of `cells.palette` sways.
    #[must_use]
    pub fn for_chunk(cells: &ChunkCells, rules: &[SwayRule]) -> Self {
        let any_sway = cells
            .palette
            .iter()
            .any(|&m| rules.get(usize::from(m)).is_some_and(|r| r.kind() != SwayKind::None));
        if !any_sway || cells.leaves.is_empty() {
            return Self::default();
        }
        let mut entries = Vec::with_capacity(cells.leaves.len());
        for leaf in &cells.leaves {
            let mat = cells.palette.get(usize::from(leaf.material)).copied().unwrap_or(0);
            let rule = rules.get(usize::from(mat)).copied().unwrap_or_default();
            let kind = rule.kind();
            if kind == SwayKind::None {
                entries.push(SwaySidecarEntry::default());
            } else {
                let [_, _, cz] = cav_core::voxel::morton::decode(leaf.key);
                let pivot = (cz as f32 + 0.5) / 32.0;
                entries.push(SwaySidecarEntry::new(kind, 1.0, pivot));
            }
        }
        Self { entries }
    }

    /// Returns `true` when the sidecar holds no swaying voxels (`0` bytes).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total memory footprint of the sidecar entries, bytes (`2` bytes per leaf).
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.entries.len() * size_of::<SwaySidecarEntry>()
    }
}

/// Two-row GPU uniform representation of one [`SwayRuleSpec`] (`sway_rules[2 * material]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SwayRule {
    /// `[kind_tag, amplitude_m, frequency_hz, height_or_stiffness]`.
    pub row0: [f32; 4],
    /// `[wavenumber_rad_per_m, flutter_amplitude_m, flutter_frequency_hz, fade_distance_m]`.
    pub row1: [f32; 4],
}

impl SwayRule {
    /// Reads material `index`'s rule from a flat table of `[f32; 4]` pairs (`cav_sim::materials::sway_rules`).
    #[must_use]
    pub fn of(table: &[[f32; 4]], index: usize) -> Self {
        let row = |i: usize| table.get(i).copied().unwrap_or([0.0; 4]);
        Self { row0: row(2 * index), row1: row(2 * index + 1) }
    }

    /// Builds a [`SwayRule`] directly from a [`SwayRuleSpec`].
    #[must_use]
    pub fn from_spec(spec: &SwayRuleSpec) -> Self {
        let scale_or_stiff = match spec.kind {
            SwayKind::Foliage | SwayKind::Grass => spec.height_scale_m as f32,
            _ => spec.stiffness as f32,
        };
        Self {
            row0: [
                f32::from(spec.kind.as_u8()),
                spec.amplitude_m as f32,
                spec.frequency_hz as f32,
                scale_or_stiff,
            ],
            row1: [
                spec.wavenumber_rad_per_m as f32,
                spec.flutter_amplitude_m as f32,
                spec.flutter_frequency_hz as f32,
                spec.fade_distance_m as f32,
            ],
        }
    }

    /// Decodes the active [`SwayKind`] (`SwayKind::None` when zeroed).
    #[must_use]
    pub fn kind(self) -> SwayKind {
        let tag = (self.row0[0] + 0.5).floor().clamp(0.0, 255.0) as u8;
        SwayKind::from_u8(tag).unwrap_or(SwayKind::None)
    }

    /// Worst-case horizontal/vertical/3D displacement magnitude of this rule across any valid wind
    /// speed and gust factor, metres (used for static frustum/Hi-Z culling inflation bounds).
    #[must_use]
    pub fn max_amplitude_m(self) -> f32 {
        self.max_displacement_m(24.0, 2.0)
    }

    /// Strict upper bound on `‖u(x_0, t)‖_2` for this rule under active frame wind `speed_mps` and
    /// `gust`, matching every mode in [`sway_displace`].
    #[must_use]
    pub fn max_displacement_m(self, speed_mps: f32, gust: f32) -> f32 {
        let u_norm = (speed_mps / 12.0).clamp(0.0, 2.0);
        let g = gust.abs();
        let a = self.row0[1].abs();
        let f = self.row1[1].abs();
        let s_or_h = self.row0[3].abs();
        match self.kind() {
            SwayKind::None => 0.0,
            SwayKind::Foliage => (a + 3.0_f32.sqrt() * f) * (0.25 + 0.75 * u_norm) * g,
            SwayKind::Grass => {
                let lean = a * u_norm * g;
                let horiz_sq = lean * lean * (1.0 + 0.15 * 0.15);
                let drop = 0.5 * horiz_sq / self.row0[3].max(0.5);
                (horiz_sq + drop * drop).sqrt()
            }
            SwayKind::ClothSail => {
                let billow = s_or_h * 0.45 * u_norm * u_norm;
                let lat = (a + f) * (0.2 + 0.8 * u_norm) * g;
                (billow * billow + 1.0625 * lat * lat).sqrt()
            }
            SwayKind::RopeCable | SwayKind::RopeHanging => {
                let lat = (a + f) * u_norm * g;
                let along = s_or_h * 0.25 * u_norm * u_norm;
                let vert = 0.15 * a * u_norm;
                ((lat + along) * (lat + along) + vert * vert).sqrt()
            }
        }
    }
}

/// Pads a `cav_sim::materials::sway_rules` slice into the GPU's `512 × vec4<f32>` uniform array
/// (`8 KiB`, zeroed past `rules`).
#[must_use]
pub fn sway_rules_table(rules: &[[f32; 4]]) -> [[f32; 4]; 512] {
    let mut out = [[0f32; 4]; 512];
    for (row, r) in out.iter_mut().zip(rules) {
        *row = *r;
    }
    out
}

/// Per-frame visual wind state uploaded into `WorldUniform::wind` (`[[f32; 4]; 3]`) and `RigWind`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindFrameState {
    /// `[enabled (0.0 | 1.0), time_wrapped_s, wind_speed_mps, gust_strength]`.
    pub wind0: [f32; 4],
    /// `[dir_x, dir_y, origin_mod_x, origin_mod_y]`.
    pub wind1: [f32; 4],
    /// `[origin_mod_z, pivot_z_rel, default_height_m, inflate_m]` (`pivot_z_rel = ground_z - origin.z`).
    pub wind2: [f32; 4],
}

impl WindFrameState {
    /// All-zero wind state (used in `LookSpec::data()`, disabling visual sway bit-identically).
    pub const OFF: Self = Self { wind0: [0.0; 4], wind1: [0.0; 4], wind2: [0.0; 4] };

    /// Computes the frame wind uniform state in `f64` from `scene`, `time`, camera `origin`,
    /// `visual_sway` flag, and maximum active sway amplitude `inflate_m`.
    ///
    /// Returns [`Self::OFF`] whenever `visual_sway` is `false` (`LookSpec::data()`).
    #[must_use]
    pub fn resolve(scene: &SceneSpec, time: Time, origin: Vec3, visual_sway: bool, inflate_m: f32) -> Self {
        if !visual_sway {
            return Self::OFF;
        }
        let origin_mod = [
            origin.x.rem_euclid(WIND_WRAP_M) as f32,
            origin.y.rem_euclid(WIND_WRAP_M) as f32,
            origin.z.rem_euclid(WIND_WRAP_M) as f32,
        ];
        // Wrap time modulo `3600 s` in `f64` so multi-hour timelines preserve sub-millisecond `f32` precision.
        let t_wrapped = time.seconds().rem_euclid(3600.0) as f32;

        // Pick scene wind if explicitly authored, else inherit from the first `Gait::Sway` rig,
        // else use a gentle ambient breeze when world/rig materials have visual sway rules.
        let rig_sway = scene.bodies.iter().find_map(|b| match b.rig.as_ref().map(|r| &r.gait) {
            Some(Gait::Sway(sway)) => Some(sway),
            _ => None,
        });

        let (dir, speed, gust, pivot_z_rel) = if let Some(w_spec) = &scene.wind {
            let core_spec = w_spec.to_core_spec();
            let (speed, dir, gust) = eval_analytic_wind(&core_spec, origin, time);
            (dir, speed, gust, (w_spec.ground_z - origin.z) as f32)
        } else if let Some(sway) = rig_sway {
            if sway.scale == 0.0 {
                return Self::OFF;
            }
            let core_spec = sway.wind.to_core_spec();
            let (speed, dir, gust) = eval_analytic_wind(&core_spec, origin, time);
            (dir, speed * sway.scale as f32, gust, (sway.wind.ground_z - origin.z) as f32)
        } else if scene.world.is_some() {
            ([1.0f32, 0.0f32], DEFAULT_VISUAL_WIND_SPEED_MPS as f32, 1.0f32, -origin.z as f32)
        } else {
            return Self::OFF;
        };

        Self {
            wind0: [1.0, t_wrapped, speed, gust],
            wind1: [dir[0], dir[1], origin_mod[0], origin_mod[1]],
            wind2: [origin_mod[2], pivot_z_rel, 12.0, inflate_m.max(0.0)],
        }
    }
}

fn eval_analytic_wind(spec: &cav_core::wind::WindSpec, origin: Vec3, time: Time) -> (f32, [f32; 2], f32) {
    let dir_len = (spec.direction[0] * spec.direction[0] + spec.direction[1] * spec.direction[1]).sqrt();
    let dir = if dir_len > 1.0e-12 {
        [(spec.direction[0] / dir_len) as f32, (spec.direction[1] / dir_len) as f32]
    } else {
        [1.0, 0.0]
    };
    let Ok(wind) = AnalyticWind::new(*spec) else {
        return (0.0, dir, 0.0);
    };
    let sample_at = Vec3::new(origin.x, origin.y, spec.ground_z_m + spec.reference_height_m);
    let vel = wind.velocity(sample_at, time);
    let speed = vel.length() as f32;
    let gust = if spec.u_star_m_per_s == 0.0 { 1.0 } else { (0.7 + 0.3 * (speed / 10.0)).clamp(0.2, 2.0) };
    (speed, dir, gust)
}

/// Projected worst-case corner pixel amplitude of a displacement `amplitude_m` at distance
/// `distance_m` (`κ · A · s / d`, `lod-transitions.md` §10.1, `visible.py` D1).
#[must_use]
pub fn angular_size_px(amplitude_m: f32, distance_m: f32) -> f32 {
    if distance_m <= 0.0 { f32::INFINITY } else { ONE_PX_KAPPA * amplitude_m * ONE_PX_SCALE / distance_m }
}

/// Distance beyond which an oscillation of `amplitude_m` drops below `1 px` at the viewport
/// corner (`κ · A · s`, metres; `72.46 m` for `0.03 m` leaf flutter).
#[must_use]
pub fn one_px_distance_m(amplitude_m: f32) -> f32 {
    ONE_PX_KAPPA * amplitude_m * ONE_PX_SCALE
}

/// Exact CPU twin of `sway_flutter_fade` in `sway.wgsl`.
#[must_use]
pub fn flutter_fade(dist_m: f32, level: u32, fade_dist_m: f32) -> f32 {
    if level > 0 || fade_dist_m <= 0.0 || dist_m >= fade_dist_m {
        return 0.0;
    }
    let e0 = fade_dist_m * 0.65;
    let t = ((dist_m - e0) / (fade_dist_m - e0)).clamp(0.0, 1.0);
    1.0 - (t * t * (3.0 - 2.0 * t))
}

fn smooth_wave(turns: f32) -> f32 {
    let f = (turns + 0.5).rem_euclid(1.0);
    let tri = (f * 2.0 - 1.0).abs();
    (tri * tri * (3.0 - 2.0 * tri)) * 2.0 - 1.0
}

/// Exact `f32` CPU twin of `world_sway_displace` in `sway.wgsl` (pure function of wrapped rest
/// position `pos_rel`, `SwayKind`, `0x80` corner-pin mask + `corner_uv`, and time in `wind`).
#[must_use]
pub fn sway_displace(
    pos_rel: [f32; 3],
    level: u32,
    sway_byte: u8,
    rule: SwayRule,
    wind: &WindFrameState,
    eye: [f32; 3],
    corner_uv: [u32; 2],
) -> [f32; 3] {
    if wind.wind0[0] < 0.5 {
        return [0.0; 3];
    }
    let mut mode = rule.kind().as_u8();
    let mut pin = 1.0_f32;
    let mut legacy_packed = false;
    if sway_byte != 0 {
        mode = sway_byte & 7;
        if (sway_byte & 0x80) != 0 {
            let c_idx = corner_uv[0] + 2 * corner_uv[1];
            pin = f32::from((sway_byte >> (3 + c_idx)) & 1);
        } else {
            legacy_packed = true;
            pin = unpack_sway_byte(sway_byte).1;
        }
    }
    if mode == 0 || pin <= 0.0 {
        return [0.0; 3];
    }

    let t = wind.wind0[1];
    let speed = wind.wind0[2];
    let gust = wind.wind0[3];
    let d_hat = [wind.wind1[0], wind.wind1[1]];
    let e_v = [-d_hat[1], d_hat[0]];
    let p_w = [pos_rel[0] + wind.wind1[2], pos_rel[1] + wind.wind1[3], pos_rel[2] + wind.wind2[0]];
    let pivot_z_rel = wind.wind2[1];
    let default_h = wind.wind2[2].max(1.0);
    let along = p_w[0] * d_hat[0] + p_w[1] * d_hat[1];
    let cross_p = p_w[0] * e_v[0] + p_w[1] * e_v[1];
    let u_norm = (speed / 12.0).clamp(0.0, 2.0);
    let dx = pos_rel[0] - eye[0];
    let dy = pos_rel[1] - eye[1];
    let dz = pos_rel[2] - eye[2];
    let dist_m = (dx * dx + dy * dy + dz * dz).sqrt();
    let r0 = rule.row0;
    let r1 = rule.row1;

    match mode {
        1 => {
            let h_scale = (if r0[3] > 0.0 { r0[3] } else { default_h }).max(1.0);
            let xi = ((pos_rel[2] - pivot_z_rel) / h_scale).clamp(0.0, 1.0);
            let modal_shape = 1.5 * xi * xi - 0.5 * xi * xi * xi;
            let gust_env = 0.65 + 0.35 * (along * r1[0] - t * r0[2] * TAU).sin();
            let scale = r0[1] * modal_shape * pin * gust_env * (0.25 + 0.75 * u_norm) * gust;
            let bend = [d_hat[0] * scale, d_hat[1] * scale, 0.0];
            let fade = flutter_fade(dist_m, level, r1[3]);
            if fade > 0.0 && r1[1] > 0.0 {
                let px = p_w[0] * 1.73 + p_w[1] * 0.91 + p_w[2] * 1.37;
                let py = p_w[0] * 0.83 + p_w[1] * 1.97 + p_w[2] * 1.13;
                let pz = p_w[0] * 1.41 + p_w[1] * 1.29 + p_w[2] * 2.11;
                let f_scale = r1[1] * pin * fade * (0.25 + 0.75 * u_norm) * gust;
                [
                    bend[0] + smooth_wave(t * r1[2] + px * 0.25) * f_scale,
                    bend[1] + smooth_wave(t * (r1[2] * 1.13) + py * 0.25) * f_scale,
                    smooth_wave(t * (r1[2] * 0.89) + pz * 0.31) * f_scale,
                ]
            } else {
                bend
            }
        }
        2 => {
            let bend = if legacy_packed { pin * pin } else { pin };
            let ripple = smooth_wave(
                ((along * r1[0] - t * r0[2] * speed.max(0.5)) * 0.159_154_94)
                    + cross_p * 0.11
                    + p_w[2] * 0.05,
            );
            let lean = (0.45 + 0.55 * ripple) * r0[1] * u_norm * gust * bend;
            let cross_term = 0.15 * lean * smooth_wave(t * r1[2] + cross_p * 0.7 + along * 0.23);
            let hx = d_hat[0] * lean + e_v[0] * cross_term;
            let hy = d_hat[1] * lean + e_v[1] * cross_term;
            let drop_z = -0.5 * (hx * hx + hy * hy) / r0[3].max(0.5);
            [hx, hy, drop_z]
        }
        3 => {
            let phase = along * r1[0] + cross_p * 0.35 + p_w[2] * 0.25;
            let travel = (phase - t * r0[2] * speed.max(1.0)).sin();
            let billow =
                r0[3] * 0.45 * (u_norm * u_norm) * (0.75 + 0.25 * (phase * 0.5 - t * r0[2] * 0.7).cos());
            let edge_flutter = (phase * 3.5 - t * r1[2] * speed.max(1.0)).sin() * r1[1];
            let lat = (travel * r0[1] + edge_flutter) * (0.2 + 0.8 * u_norm) * gust;
            [
                (d_hat[0] * billow + e_v[0] * lat) * pin,
                (d_hat[1] * billow + e_v[1] * lat) * pin,
                (0.25 * lat) * pin,
            ]
        }
        4 => {
            let env = if legacy_packed { (PI * pin).sin() } else { pin };
            let sway = smooth_wave(t * r0[2] + along * 0.05 + cross_p * 0.07);
            let flutter = (t * r1[2] + along * 0.6 + cross_p * 0.6 + p_w[2] * 0.4).sin() * r1[1];
            let lat = (sway * r0[1] + flutter) * u_norm * gust;
            let hx = e_v[0] * lat + d_hat[0] * (r0[3] * 0.25 * u_norm * u_norm);
            let hy = e_v[1] * lat + d_hat[1] * (r0[3] * 0.25 * u_norm * u_norm);
            [hx * env, hy * env, -0.15 * sway.abs() * r0[1] * u_norm * env]
        }
        5 => {
            let sway = smooth_wave(t * r0[2] + along * 0.05 + cross_p * 0.07);
            let flutter = (t * r1[2] + along * 0.2 + cross_p * 0.13 + p_w[2] * 0.35).sin() * r1[1];
            let lat = (sway * r0[1] + flutter) * u_norm * gust;
            let hx = e_v[0] * lat + d_hat[0] * (r0[3] * 0.25 * u_norm * u_norm);
            let hy = e_v[1] * lat + d_hat[1] * (r0[3] * 0.25 * u_norm * u_norm);
            [hx * pin, hy * pin, -0.15 * sway.abs() * r0[1] * u_norm * pin]
        }
        _ => [0.0; 3],
    }
}

/// Applies the `TASK-S25-65` `LevelDependentSwayControl` (`(1 + level) * u(x_0, t)` when enabled
/// and `level > 0`), matching `sway_apply_level_control` in `sway.wgsl`.
#[must_use]
pub fn sway_apply_level_control(disp: [f32; 3], level: u32, level_dependent_control: bool) -> [f32; 3] {
    if level_dependent_control && level > 0 {
        let scale = 1.0 + level as f32;
        [disp[0] * scale, disp[1] * scale, disp[2] * scale]
    } else {
        disp
    }
}

/// First-mode cantilever bend field (`visible.py` D2 reference):
/// `u_x(z) = amplitude_m * (1.5 * ξ² - 0.5 * ξ³)`, `ξ = clamp((z - pivot_z) / height_m, 0, 1)`.
#[must_use]
pub fn modal_bend_only(rest_pos: [f32; 3], amplitude_m: f32, height_m: f32, pivot_z: f32) -> [f32; 3] {
    let xi = ((rest_pos[2] - pivot_z) / height_m.max(0.1)).clamp(0.0, 1.0);
    [amplitude_m * (1.5 * xi * xi - 0.5 * xi * xi * xi), 0.0, 0.0]
}

/// Failing control field (`visible.py` D2): per-leaf random phase hashed from discrete lattice cell
/// `floor(pos / cell_m)` (`L ≥ 1.14`, breaking the `25 %` LOD dead-band bound).
#[must_use]
pub fn random_phase_flutter_control(rest_pos: [f32; 3], amplitude_m: f32, cell_m: f32) -> [f32; 3] {
    let ix = (rest_pos[0] / cell_m).floor() as i64;
    let iy = (rest_pos[1] / cell_m).floor() as i64;
    let iz = (rest_pos[2] / cell_m).floor() as i64;
    let h = (ix.wrapping_mul(73_856_093)) ^ (iy.wrapping_mul(19_349_663)) ^ (iz.wrapping_mul(83_492_791));
    let angle = ((h.rem_euclid(100_003)) as f32 / 100_003.0) * TAU;
    [amplitude_m * angle.cos(), amplitude_m * angle.sin(), 0.0]
}

/// Measures the worst pair Lipschitz ratio `L = max(|u(p) - u(c)| / |p - c|)` over points `p` and
/// their `coarse_cell_m` cell centroids `c` separated by `> min_sep_m`, returning `(L, 1 + L)`.
#[must_use]
pub fn lipschitz_swap_multiplier(
    points: &[[f32; 3]],
    coarse_cell_m: f32,
    min_sep_m: f32,
    field: &dyn Fn([f32; 3]) -> [f32; 3],
) -> (f32, f32) {
    use std::collections::HashMap;
    let mut accum: HashMap<[i64; 3], ([f64; 3], usize)> = HashMap::new();
    let keys: Vec<[i64; 3]> = points
        .iter()
        .map(|p| {
            let k = [
                (p[0] / coarse_cell_m).floor() as i64,
                (p[1] / coarse_cell_m).floor() as i64,
                (p[2] / coarse_cell_m).floor() as i64,
            ];
            let entry = accum.entry(k).or_insert(([0.0; 3], 0));
            for a in 0..3 {
                entry.0[a] += f64::from(p[a]);
            }
            entry.1 += 1;
            k
        })
        .collect();
    let mut lip = 0.0f32;
    for (p, k) in points.iter().zip(&keys) {
        let (sum, count) = accum[k];
        let cent =
            [(sum[0] / count as f64) as f32, (sum[1] / count as f64) as f32, (sum[2] / count as f64) as f32];
        let dx = [p[0] - cent[0], p[1] - cent[1], p[2] - cent[2]];
        let dist = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
        if dist > min_sep_m {
            let up = field(*p);
            let uc = field(cent);
            let du = [up[0] - uc[0], up[1] - uc[1], up[2] - uc[2]];
            let du_len = (du[0] * du[0] + du[1] * du[1] + du[2] * du[2]).sqrt();
            lip = lip.max(du_len / dist);
        }
    }
    (lip, 1.0 + lip)
}

/// Analytic spectral-norm upper bound `L = sup ‖∇_{x_0} u(x_0, t)‖_2` on the spatial Jacobian of
/// [`sway_displace`] for `rule` under `wind` at camera distances `>= min_dist_m` (when `pin = 1.0`,
/// `TASK-S25-65`, `sway.md` §4.6). Returns `(L, 1 + L)`.
///
/// At LOD swap distances `min_dist_m >= rule.row1[3]` (`fade_distance_m`), foliage flutter is
/// strictly `0.0` so `L` reflects only the smooth modal bend.
#[must_use]
pub fn sway_lipschitz_bound(rule: SwayRule, wind: &WindFrameState, min_dist_m: f32) -> (f32, f32) {
    if wind.wind0[0] < 0.5 || rule.kind() == SwayKind::None {
        return (0.0, 1.0);
    }
    let speed = wind.wind0[2];
    let gust = wind.wind0[3].abs();
    let default_h = wind.wind2[2].max(1.0);
    let u_norm = (speed / 12.0).clamp(0.0, 2.0);
    let r0 = rule.row0;
    let r1 = rule.row1;

    let lip = match rule.kind() {
        SwayKind::None => 0.0,
        SwayKind::Foliage => {
            let h_scale = (if r0[3] > 0.0 { r0[3] } else { default_h }).max(1.0);
            let a_bend = r0[1].abs() * (0.25 + 0.75 * u_norm) * gust;
            let d_along = a_bend * 0.35 * r1[0].abs();
            let d_z = a_bend * (1.5 / h_scale);
            let mut l_bend = (d_along * d_along + d_z * d_z).sqrt();
            let fade_dist = r1[3];
            if min_dist_m < fade_dist && fade_dist > 0.0 && r1[1] > 0.0 {
                let fade = flutter_fade(min_dist_m.max(0.0), 0, fade_dist);
                let f_scale = r1[1].abs() * fade * (0.25 + 0.75 * u_norm) * gust;
                let dfade = 1.5 / (0.35 * fade_dist);
                let gx = (1.73_f32 * 1.73 + 0.91 * 0.91 + 1.37 * 1.37).sqrt() * 0.25 * 6.0;
                let gy = (0.83_f32 * 0.83 + 1.97 * 1.97 + 1.13 * 1.13).sqrt() * 0.25 * 6.0;
                let gz = (1.41_f32 * 1.41 + 1.29 * 1.29 + 2.11 * 2.11).sqrt() * 0.31 * 6.0;
                let l_flut = (gx * gx + gy * gy + gz * gz).sqrt() * f_scale
                    + 3.0_f32.sqrt() * r1[1].abs() * (0.25 + 0.75 * u_norm) * gust * dfade;
                l_bend += l_flut;
            }
            l_bend
        }
        SwayKind::Grass => {
            let amp = r0[1].abs() * u_norm * gust;
            let g_rip = ((0.159_154_94 * r1[0]).powi(2) + 0.11_f32.powi(2) + 0.05_f32.powi(2)).sqrt();
            let d_lean = 0.55 * amp * 6.0 * g_rip;
            let g_cross = (0.7_f32.powi(2) + 0.23_f32.powi(2)).sqrt();
            let d_cross = 0.15 * amp * 6.0 * g_cross;
            let d_horiz = (d_lean.powi(2) + (0.15 * d_lean + d_cross).powi(2)).sqrt();
            let h_max = amp * 1.012;
            let d_drop = h_max * d_horiz / r0[3].max(0.5);
            (d_horiz * d_horiz + d_drop * d_drop).sqrt()
        }
        SwayKind::ClothSail => {
            let grad_phase = (r1[0] * r1[0] + 0.35 * 0.35 + 0.25 * 0.25).sqrt();
            let d_billow = r0[3].abs() * 0.45 * (u_norm * u_norm) * 0.25 * 0.5;
            let d_lat = (r0[1].abs() + 3.5 * r1[1].abs()) * (0.2 + 0.8 * u_norm) * gust;
            let du_dphase = (d_billow * d_billow + 1.0625 * d_lat * d_lat).sqrt();
            grad_phase * du_dphase
        }
        SwayKind::RopeCable | SwayKind::RopeHanging => {
            let grad_sway = (0.05_f32 * 0.05 + 0.07 * 0.07).sqrt() * 6.0;
            let grad_flut = if rule.kind() == SwayKind::RopeCable {
                (0.6_f32 * 0.6 + 0.6 * 0.6 + 0.4 * 0.4).sqrt()
            } else {
                (0.2_f32 * 0.2 + 0.13 * 0.13 + 0.35 * 0.35).sqrt()
            };
            let d_lat = (r0[1].abs() * grad_sway + r1[1].abs() * grad_flut) * u_norm * gust;
            let d_sag = 0.15 * grad_sway * r0[1].abs() * u_norm;
            (d_lat * d_lat + d_sag * d_sag).sqrt()
        }
    };
    (lip, 1.0 + lip)
}
