//! `R2` voxel occlusion, per-band material transmission, and nearest-edge Fresnel diffraction
//! (`TASK-S31-05`, `docs/research/audio.md` §§2.2, 2.3, 6.2 `SA-3` & `SA-4`, 9.2).
//!
//! Conventions and rules:
//! - World coordinates in metres `(x east, y north, z up)`, frequencies in hertz (`Hz`), sound speed
//!   in `m/s`;
//! - **9-ray deterministic occlusion pattern** (`OCCLUSION_RAYS = 9`): `1` centre ray plus an
//!   `8`-point circular ring perpendicular to the source–listener line using
//!   [`cav_core::trig::sin_cos_turns`];
//! - **Per-band slab transmission**: each blocked ray recovers the hit cell's voxel face normal,
//!   marches through contiguous occupied cells up to [`MAX_SLAB_MARCH_CELLS`] to measure true slab
//!   thickness, and evaluates [`AcousticMaterial::band_transmission_gains`] (mass law below `f_c / 2`,
//!   Sharp coincidence damping above, capped by `max_tl` = `60 dB` default; falling back to
//!   `max_tl`-capped limp mass law when a material lacks `young` or `poisson`);
//! - **Nearest-edge Fresnel diffraction**: discovers exposed convex voxel edges around the occluder
//!   and runs a bounded lazy A\* shortest-path search over the corner graph (`<=
//!   MAX_CORNER_GRAPH_NODES` vertices, `<= MAX_CORNER_ASTAR_EXPANSIONS` expansions), evaluating
//!   portable Fresnel knife-edge loss `A(v) = -20 lg |F(v)|` with `v = sqrt(2 N) = sqrt(4 delta /
//!   lambda)` and excess arrival delay `delta / c`;
//! - **Bit-exact arithmetic & determinism**: zero `HashMap` iteration into floats or outputs, zero
//!   `mul_add`, zero platform `libm` calls, zero `unsafe`, and bounded work per source–listener pair.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};
use std::sync::Arc;

use cav_core::acoustics::{
    EAR_BAND_CENTRES_HZ, EAR_BANDS, MAX_THICKNESS_M, MIN_THICKNESS_M, db_to_amplitude_gain,
    limp_mass_law_tl_db, portable_log10,
};
use cav_core::maths::{Pose, Vec3};
use cav_core::portable::exp;
use cav_core::trig::sin_cos_turns;
use cav_core::voxel::Aabb;
use cav_core::voxel::coarse::{
    CoarseBrick, SIDE as COARSE_SIDE, cell_of as coarse_cell_of, encode_normal as encode_coarse_normal,
    index as coarse_index,
};
use cav_core::voxel::morton;
use cav_core::voxel::ray::{Cast, Hit, Occupancy, plane};
use cav_core::voxel::world::{BRICK_SIDE, ChunkCells, ChunkKey};

use crate::{AcousticMaterial, AcousticMaterialError, DEFAULT_MAX_TL_DB};

/// Number of rays in the deterministic `R2` occlusion pattern (`1` centre + `8`-point ring;
/// `docs/research/audio.md` §2.2).
pub const OCCLUSION_RAYS: usize = 9;

/// Default perpendicular ring radius around the source–listener line for the `8` outer occlusion
/// rays, metres (`0.15 m`, head/source extent).
pub const DEFAULT_OCCLUSION_RING_RADIUS_M: f64 = 0.15;

/// Maximum contiguous voxel cells marched inward through a hit wall to measure slab thickness
/// (`docs/slices/S2.md` §3.1).
pub const MAX_SLAB_MARCH_CELLS: usize = 1_024;

/// Maximum cells walked along each cardinal/diagonal direction on a hit face when searching for an
/// exposed convex occluder edge (`docs/slices/S2.md` §3.1).
pub const MAX_FACE_WALK_CELLS: usize = 1_024;

/// Maximum cells walked along an exposed voxel edge to determine its finite span `[s_min, s_max]`
/// (`docs/slices/S2.md` §3.1).
pub const MAX_EDGE_SPAN_CELLS: usize = 1_024;

/// Maximum vertices admitted into one source–listener corner graph for Fresnel diffraction search
/// (`docs/slices/S2.md` §3.1).
pub const MAX_CORNER_GRAPH_NODES: usize = 64;

/// Maximum A\* node expansions per source–listener diffraction query (`docs/slices/S2.md` §3.1).
pub const MAX_CORNER_ASTAR_EXPANSIONS: usize = 256;

/// Maximum dynamic rigid-body occluders attached to an [`AcousticWorld`] (`docs/slices/S2.md`
/// §3.1).
pub const MAX_DYNAMIC_BODY_OCCLUDERS: usize = 256;

/// Maximum material palette entries attached to an [`AcousticWorld`] (`docs/slices/S2.md` §3.1).
pub const MAX_WORLD_MATERIALS: usize = 256;

/// Maximum coarse-LOD normal bricks retained by an [`AcousticWorld`] (`docs/slices/S2.md` §3.1).
pub const MAX_COARSE_NORMAL_BRICKS: usize = 4_096;

/// Audio propagation quality rung (`docs/research/audio.md` §9.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QualityRung {
    /// `R0`: audio disabled / silent.
    R0,
    /// `R1`: distance `1 / r`, ISO 9613-1 air absorption, exact retarded-time Doppler, panning / HRTF
    /// with zero occlusion.
    #[default]
    R1,
    /// `R2`: `R1` plus 9-ray voxel occlusion, per-band slab transmission (`max_tl`), and
    /// nearest-edge Fresnel diffraction with arrival delay `delta / c`.
    R2,
    /// `R3`: `R2` plus world-snapped reverberation probe field (4 096 counter-based rays, 24
    /// bounces, fixed-point integer histograms, coarse-LOD stair-step normals), 8-line FDN
    /// reverb, and the 256-ray listener-centred echo & early-reflection fan (`SA-11`).
    R3,
    /// `R4`: `R3` plus per-path time-aligned HRIR, order-2 diffuse bus, and optional flagged
    /// diffracted early-reflection paths (`enable_r4_diffraction_paths`; native only per
    /// `docs/research/audio.md` §9.2).
    R4,
}

impl QualityRung {
    /// Recommended diffuse [`crate::AmbisonicBus`] spherical-harmonic order for this rung
    /// (`Order1` in `R3`, `Order2` in `R4`, `None` in `R0`–`R2`; `docs/research/audio.md` §9.2).
    #[must_use]
    pub const fn recommended_diffuse_order(self) -> Option<crate::AmbisonicOrder> {
        match self {
            Self::R0 | Self::R1 | Self::R2 => None,
            Self::R3 => Some(crate::AmbisonicOrder::Order1),
            Self::R4 => Some(crate::AmbisonicOrder::Order2),
        }
    }
}

/// Fresnel number `N = 2 * delta / lambda` (dimensionless) for path difference `path_diff_m` (`m`)
/// and wavelength `wavelength_m` (`m`).
#[inline]
#[must_use]
pub fn fresnel_number(path_diff_m: f64, wavelength_m: f64) -> f64 {
    if !path_diff_m.is_finite() || !wavelength_m.is_finite() || wavelength_m <= 0.0 {
        return 0.0;
    }
    (2.0 * path_diff_m) / wavelength_m
}

/// Fresnel diffraction parameter `v = sign(delta) * sqrt(2 * |N|) = sign(delta) * sqrt(4 * |delta| /
/// lambda)` (`docs/research/audio.md` §2.3, `SA-4`).
#[inline]
#[must_use]
pub fn fresnel_parameter(path_diff_m: f64, wavelength_m: f64) -> f64 {
    if !path_diff_m.is_finite() || !wavelength_m.is_finite() || wavelength_m <= 0.0 || path_diff_m == 0.0 {
        return 0.0;
    }
    let mag = ((4.0 * path_diff_m.abs()) / wavelength_m).sqrt();
    if path_diff_m < 0.0 { -mag } else { mag }
}

/// Failing-control Fresnel parameter `v_wrong = sign(delta) * sqrt(|N|) = sign(delta) * sqrt(2 *
/// |delta| / lambda)` missing the factor of `2` (`3 dB` deep-shadow error recorded in
/// `docs/research/audio.md` §2.3 & `SA-4`).
#[inline]
#[must_use]
pub fn fresnel_parameter_sqrt_n_control(path_diff_m: f64, wavelength_m: f64) -> f64 {
    if !path_diff_m.is_finite() || !wavelength_m.is_finite() || wavelength_m <= 0.0 || path_diff_m == 0.0 {
        return 0.0;
    }
    let mag = ((2.0 * path_diff_m.abs()) / wavelength_m).sqrt();
    if path_diff_m < 0.0 { -mag } else { mag }
}

/// Complex knife-edge Fresnel diffraction factor
/// `F(v) = ((1 + j) / 2) * integral_v^inf exp(-j * pi * t^2 / 2) dt`, returned as `(re, im)`,
/// computed using only `+`, `-`, `*`, `/`, `sqrt`, [`cav_core::trig::sin_cos_turns`] and
/// [`cav_core::portable::exp`] (`0` platform `libm` calls, identical bits natively and on
/// `wasm32`).
///
/// Exact `F(0) = (0.5, 0.0)` (`6.0206 dB` loss at the shadow boundary); uses the identity
/// `F(-v) = 1 - F(v)` for `v < 0`, a `u = s^2` rotated-contour 128-panel Simpson quadrature for
/// `0 <= v <= 5`, and a 13-term asymptotic series for `v > 5`.
#[must_use]
pub fn fresnel_diffraction_f(v: f64) -> (f64, f64) {
    if !v.is_finite() {
        return if v.is_nan() {
            (f64::NAN, f64::NAN)
        } else if v > 0.0 {
            (0.0, 0.0)
        } else {
            (1.0, 0.0)
        };
    }
    if v == 0.0 {
        return (0.5, 0.0);
    }
    if v < 0.0 {
        let (re, im) = fresnel_diffraction_f_nonneg(-v);
        return (1.0 - re, -im);
    }
    fresnel_diffraction_f_nonneg(v)
}

fn fresnel_diffraction_f_nonneg(v: f64) -> (f64, f64) {
    if v <= 5.0 {
        const PANELS: usize = 128;
        const S_MAX: f64 = 2.5;
        const DS: f64 = S_MAX / (PANELS as f64);

        let mut sum_re = 0.0;
        let mut sum_im = 0.0;
        let v2 = v * v;
        for i in 1..=PANELS {
            let s = (i as f64) * DS;
            let u = s * s;
            let w = if i == PANELS {
                1.0
            } else if i & 1 == 1 {
                4.0
            } else {
                2.0
            };
            let exponent = -0.5 * PI * u * u - PI * FRAC_1_SQRT_2 * v * u;
            let damp = if exponent <= -700.0 { 0.0 } else { exp(exponent) };
            let turns = -0.25 * (v2 + SQRT_2 * v * u);
            let (sin_t, cos_t) = sin_cos_turns(turns);
            let scale = w * 2.0 * s * damp;
            sum_re += scale * cos_t;
            sum_im += scale * sin_t;
        }
        let norm = (FRAC_1_SQRT_2 * DS) / 3.0;
        (sum_re * norm, sum_im * norm)
    } else {
        // Asymptotic expansion for v > 5:
        // ((1 + j) / 2) * (e^{-j pi v^2 / 2} / (j pi v)) * sum_{k=0}^{13} (2k - 1)!! / (-j pi v^2)^k
        // where (1 + j) / (2 j) = (1 - j) / 2.
        let (sin_v, cos_v) = sin_cos_turns(-0.25 * v * v);
        let pi_v2 = PI * v * v;
        let mut term_re = 1.0;
        let mut term_im = 0.0;
        let mut tot_re = 1.0;
        let mut tot_im = 0.0;
        for k in 1..14 {
            // Divide complex `term` by `z = -j * pi * v^2`: (a + j b) / (-j r) = (-b + j a) / r.
            let factor = ((2 * k - 1) as f64) / pi_v2;
            let next_re = -term_im * factor;
            let next_im = term_re * factor;
            term_re = next_re;
            term_im = next_im;
            tot_re += term_re;
            tot_im += term_im;
        }
        // Multiply e_val * total:
        let prod_re = cos_v * tot_re - sin_v * tot_im;
        let prod_im = cos_v * tot_im + sin_v * tot_re;
        // Multiply by (1 - j) / (2 * pi * v):
        let inv = 0.5 / (PI * v);
        ((prod_re + prod_im) * inv, (prod_im - prod_re) * inv)
    }
}

/// Linear knife-edge Fresnel amplitude gain `|F(v)|` (dimensionless; `0.5` at `v = 0`).
#[inline]
#[must_use]
pub fn fresnel_knife_edge_gain(v: f64) -> f64 {
    let (re, im) = fresnel_diffraction_f(v);
    let mag_sq = re * re + im * im;
    if !mag_sq.is_finite() { 0.0 } else { mag_sq.sqrt() }
}

/// Knife-edge Fresnel attenuation `A(v) = -20 * lg |F(v)|` in decibels (`+6.0206 dB` at `v = 0`,
/// negative in the lit Fresnel bright fringes where `|F(v)| > 1`).
#[inline]
#[must_use]
pub fn fresnel_knife_edge_loss_db(v: f64) -> f64 {
    let (re, im) = fresnel_diffraction_f(v);
    let mag_sq = re * re + im * im;
    if mag_sq <= 0.0 { f64::INFINITY } else { -10.0 * portable_log10(mag_sq) }
}

/// Per-band linear Fresnel knife-edge amplitude gains `|F(v_b)|` across the `8` audible octave
/// bands (`63 Hz … 8 kHz`) for path difference `path_diff_m >= 0` (`m`) and `sound_speed_m_s`
/// (`m/s`).
#[must_use]
pub fn band_fresnel_diffraction_gains(
    path_diff_m: f64,
    sound_speed_m_s: f64,
    use_sqrt_n_control: bool,
) -> [f64; EAR_BANDS] {
    if !(path_diff_m.is_finite()
        && path_diff_m >= 0.0
        && sound_speed_m_s.is_finite()
        && sound_speed_m_s > 0.0)
    {
        return [0.0; EAR_BANDS];
    }
    let mut gains = [0.0; EAR_BANDS];
    for (slot, &freq_hz) in gains.iter_mut().zip(EAR_BAND_CENTRES_HZ.iter()) {
        let wavelength_m = sound_speed_m_s / freq_hz;
        let v = if use_sqrt_n_control {
            fresnel_parameter_sqrt_n_control(path_diff_m, wavelength_m)
        } else {
            fresnel_parameter(path_diff_m, wavelength_m)
        };
        *slot = fresnel_knife_edge_gain(v).min(1.0);
    }
    gains
}

/// Dynamic moving voxel body occluder evaluated via [`Occupancy::cast_posed`].
#[derive(Clone, Debug)]
pub struct BodyOccluder {
    /// Scene body index / identifier matching [`crate::SourceAttachment::Body`].
    pub body_id: u64,
    /// Body-local voxel occupancy (`Occupancy::of_tree`).
    pub occupancy: Arc<Occupancy>,
    /// Acoustic material of this body.
    pub material: AcousticMaterial,
    /// Bounding sphere radius around body-local origin for fast ray-miss culling, metres.
    pub bound_radius_m: f64,
}

impl BodyOccluder {
    /// Constructs a [`BodyOccluder`] and computes its conservative bounding radius around the
    /// body's origin in its local grid.
    #[must_use]
    pub fn new(body_id: u64, occupancy: Arc<Occupancy>, material: AcousticMaterial) -> Self {
        let grid = occupancy.grid();
        let cells = occupancy.cells();
        let mut max_r2 = 0.0_f64;
        for c in cells {
            let p = [0, 1, 2].map(|a| {
                let lo = plane(grid, a, c[a]);
                let hi = plane(grid, a, c[a] + 1);
                if lo.abs() > hi.abs() { lo } else { hi }
            });
            let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            if r2 > max_r2 {
                max_r2 = r2;
            }
        }
        let bound_radius_m = max_r2.sqrt() + grid.pitch;
        Self { body_id, occupancy, material, bound_radius_m }
    }
}

/// Static voxel world occupancy, per-chunk material palette lookup, and optional dynamic body
/// occluders for `R2`–`R4` CPU ray tracing (`cav-core` types only; zero `cav-sim` or `serde`
/// dependencies).
#[derive(Clone, Debug)]
pub struct AcousticWorld {
    static_occupancy: Option<Arc<Occupancy>>,
    materials: Vec<AcousticMaterial>,
    chunks: BTreeMap<ChunkKey, Arc<ChunkCells>>,
    cell_material_overrides: BTreeMap<[i64; 3], u8>,
    default_material: AcousticMaterial,
    bodies: Vec<BodyOccluder>,
    coarse_bricks: BTreeMap<ChunkKey, Arc<CoarseBrick>>,
    coarse_level: u8,
}

impl AcousticWorld {
    /// Default hard concrete material fallback (`rho = 2 400 kg/m^3`, `E = 30 GPa`, `nu = 0.2`,
    /// `eta = 0.015`, `max_tl = 60 dB`) used when a chunk has no explicit material table.
    #[must_use]
    pub fn default_concrete_material() -> AcousticMaterial {
        AcousticMaterial::try_new(
            2_400.0,
            Some(30.0e9),
            Some(0.20),
            [0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.03, 0.03],
            0.05,
            0.015,
            DEFAULT_MAX_TL_DB,
        )
        .expect("default concrete constants are valid")
    }

    /// Empty acoustic world with no static or dynamic occluders.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            static_occupancy: None,
            materials: Vec::new(),
            chunks: BTreeMap::new(),
            cell_material_overrides: BTreeMap::new(),
            default_material: Self::default_concrete_material(),
            bodies: Vec::new(),
            coarse_bricks: BTreeMap::new(),
            coarse_level: 0,
        }
    }

    /// Builds an [`AcousticWorld`] from a static voxel [`Occupancy`], a palette of
    /// [`AcousticMaterial`]s, and per-chunk [`ChunkCells`] material indices (`<=
    /// MAX_WORLD_MATERIALS`).
    ///
    /// # Errors
    /// Returns [`AcousticMaterialError::InvalidMaxTl`] if `materials.len() > MAX_WORLD_MATERIALS`.
    pub fn try_from_static(
        occupancy: Option<Arc<Occupancy>>,
        materials: Vec<AcousticMaterial>,
        chunks: BTreeMap<ChunkKey, Arc<ChunkCells>>,
        default_material: AcousticMaterial,
    ) -> Result<Self, AcousticMaterialError> {
        if materials.len() > MAX_WORLD_MATERIALS {
            return Err(AcousticMaterialError::InvalidMaxTl { max_tl_db: materials.len() as f64 });
        }
        Ok(Self {
            static_occupancy: occupancy,
            materials,
            chunks,
            cell_material_overrides: BTreeMap::new(),
            default_material,
            bodies: Vec::new(),
            coarse_bricks: BTreeMap::new(),
            coarse_level: 0,
        })
    }

    /// Attaches dynamic [`BodyOccluder`]s (sorted deterministically by `body_id`, capped at
    /// [`MAX_DYNAMIC_BODY_OCCLUDERS`]).
    #[must_use]
    pub fn with_bodies(mut self, mut bodies: Vec<BodyOccluder>) -> Self {
        bodies.sort_by_key(|b| b.body_id);
        bodies.truncate(MAX_DYNAMIC_BODY_OCCLUDERS);
        self.bodies = bodies;
        self
    }

    /// Attaches pre-built coarse-LOD [`CoarseBrick`]s (`<= MAX_COARSE_NORMAL_BRICKS`) storing
    /// octahedral surface normals at `coarse_level` (`docs/research/audio.md` §2.4, `SA-2b`).
    #[must_use]
    pub fn with_coarse_bricks(mut self, level: u8, bricks: BTreeMap<ChunkKey, Arc<CoarseBrick>>) -> Self {
        self.coarse_level = level;
        self.coarse_bricks = bricks.into_iter().take(MAX_COARSE_NORMAL_BRICKS).collect();
        self
    }

    /// Builds coarse-LOD [`CoarseBrick`] octahedral surface normals directly from static occupancy
    /// at a coarse cell size targeting `~0.4 m` (`0.2 .. 0.5 m`), up to
    /// [`MAX_COARSE_NORMAL_BRICKS`].
    #[must_use]
    pub fn with_built_coarse_normals(mut self) -> Self {
        self.rebuild_coarse_normals();
        self
    }

    /// Coarse LOD level used by [`Self::surface_normal_and_scattering`] (`0` when unset).
    #[must_use]
    pub const fn coarse_level(&self) -> u8 {
        self.coarse_level
    }

    /// Whether coarse-LOD octahedral normals are populated on this world.
    #[must_use]
    pub fn has_coarse_normals(&self) -> bool {
        !self.coarse_bricks.is_empty()
    }

    /// Static world occupancy, if any.
    #[must_use]
    pub fn static_occupancy(&self) -> Option<&Arc<Occupancy>> {
        self.static_occupancy.as_ref()
    }

    /// Registered static materials palette.
    #[must_use]
    pub fn materials(&self) -> &[AcousticMaterial] {
        &self.materials
    }

    /// Dynamic body occluders.
    #[must_use]
    pub fn bodies(&self) -> &[BodyOccluder] {
        &self.bodies
    }

    /// Resolves the [`AcousticMaterial`] at static world cell `cell` (`[i64; 3]`).
    #[must_use]
    pub fn static_material_at(&self, cell: [i64; 3]) -> &AcousticMaterial {
        if let Some(&mat_idx) = self.cell_material_overrides.get(&cell)
            && let Some(mat) = self.materials.get(usize::from(mat_idx))
        {
            return mat;
        }
        let side = i64::from(BRICK_SIDE);
        let key = ChunkKey::new(cell[0].div_euclid(side), cell[1].div_euclid(side), cell[2].div_euclid(side));
        if let Some(cells) = self.chunks.get(&key) {
            let local = cell.map(|c| c.rem_euclid(side) as u32);
            let mkey = morton::encode(local);
            let idx = cells.leaves.partition_point(|l| l.end() <= u64::from(mkey));
            if let Some(leaf) = cells.leaves.get(idx)
                && leaf.key <= mkey
                && let Some(&world_mat) = cells.palette.get(usize::from(leaf.material))
                && let Some(mat) = self.materials.get(usize::from(world_mat))
            {
                return mat;
            }
        }
        self.materials.first().unwrap_or(&self.default_material)
    }

    /// Returns a copy of this world with finest-cell `edits` (`(cell, occupied, material_index)`)
    /// applied to static occupancy, material overrides and coarse normals, plus the world-space
    /// [`Aabb`] of each edited cell (for incremental probe-field dirtying, `SA-9`).
    #[must_use]
    pub fn with_cell_edits(&self, edits: &[([i64; 3], bool, u8)]) -> (Self, Vec<Aabb>) {
        let mut out = self.clone();
        if edits.is_empty() {
            return (out, Vec::new());
        }
        let Some(occ) = &self.static_occupancy else {
            return (out, Vec::new());
        };
        let grid = *occ.grid();
        let occ_edits: Vec<([i64; 3], bool)> = edits.iter().map(|&(c, occ_flag, _)| (c, occ_flag)).collect();
        let next_occ = Arc::new(occ.with_cell_edits(&occ_edits));
        let mut aabbs = Vec::with_capacity(edits.len());
        for &(cell, occupied, mat_idx) in edits {
            if occupied {
                out.cell_material_overrides.insert(cell, mat_idx);
            } else {
                out.cell_material_overrides.remove(&cell);
            }
            let lo = Vec3::new(plane(&grid, 0, cell[0]), plane(&grid, 1, cell[1]), plane(&grid, 2, cell[2]));
            let hi = Vec3::new(
                plane(&grid, 0, cell[0] + 1),
                plane(&grid, 1, cell[1] + 1),
                plane(&grid, 2, cell[2] + 1),
            );
            aabbs.push(Aabb::new(lo, hi));
        }
        out.static_occupancy = Some(next_occ);
        if !self.coarse_bricks.is_empty() {
            out.rebuild_coarse_normals();
        }
        (out, aabbs)
    }

    /// Returns `(reflection_normal, stair_scattering_floor)` for a ray hitting static cell `cell`
    /// with axis-aligned voxel entry normal `stair_normal` at `frequency_hz` (`SA-2b`).
    ///
    /// Below `500 Hz`, uses the coarse node's stored octahedral normal when available so sloped
    /// voxel walls reflect about their true normal; at `>= 500 Hz` on stair-stepped faces
    /// (`n_coarse · n_stair < 0.995`), evaluates Rayleigh stair-step roughness `k * h_r` to switch
    /// to Lambert scattering (`>= 0.50` at `>= 500 Hz`).
    #[must_use]
    pub fn surface_normal_and_scattering(
        &self,
        cell: [i64; 3],
        stair_normal: Vec3,
        frequency_hz: f64,
        sound_speed_m_s: f64,
        use_coarse_normals: bool,
        enable_stair_scattering: bool,
    ) -> (Vec3, f64) {
        if !use_coarse_normals || self.coarse_bricks.is_empty() {
            return (stair_normal, 0.0);
        }
        let pitch = self.static_occupancy.as_ref().map_or(0.25, |o| o.grid().pitch);
        let coarse_n = self.lookup_coarse_normal(cell, stair_normal);
        let Some(n_c) = coarse_n else {
            return (stair_normal, 0.0);
        };
        let alignment = n_c.dot(stair_normal);
        if alignment <= 0.05 {
            return (stair_normal, 0.0);
        }
        let is_stair_stepped = alignment < 0.995;
        if frequency_hz < 500.0 {
            return (n_c, 0.0);
        }
        if enable_stair_scattering && is_stair_stepped && sound_speed_m_s > 0.0 {
            let k_hr = ((2.0 * PI * frequency_hz) / sound_speed_m_s) * pitch;
            let k_hr2 = k_hr * k_hr;
            let s_stair = if k_hr2 >= 700.0 { 1.0 } else { 1.0 - exp(-k_hr2) };
            (stair_normal, s_stair.clamp(0.0, 1.0))
        } else {
            (stair_normal, 0.0)
        }
    }

    fn lookup_coarse_normal(&self, cell: [i64; 3], stair_normal: Vec3) -> Option<Vec3> {
        let lvl = self.coarse_level;
        let query_at = |c: [i64; 3]| -> Option<Vec3> {
            let cc = [c[0] >> lvl, c[1] >> lvl, c[2] >> lvl];
            let side = COARSE_SIDE as i64;
            let bkey = ChunkKey::new(cc[0].div_euclid(side), cc[1].div_euclid(side), cc[2].div_euclid(side));
            let brick = self.coarse_bricks.get(&bkey)?;
            let local = cc.map(|v| v.rem_euclid(side) as usize);
            let arr = brick.normal_of(coarse_index(local))?;
            let v = Vec3::new(arr[0], arr[1], arr[2]).normalised();
            if v == Vec3::ZERO { None } else { Some(v) }
        };
        if let Some(n) = query_at(cell)
            && n.dot(stair_normal) > 0.05
        {
            return Some(n);
        }
        let step = [
            if stair_normal.x > 0.5 {
                1
            } else if stair_normal.x < -0.5 {
                -1
            } else {
                0
            },
            if stair_normal.y > 0.5 {
                1
            } else if stair_normal.y < -0.5 {
                -1
            } else {
                0
            },
            if stair_normal.z > 0.5 {
                1
            } else if stair_normal.z < -0.5 {
                -1
            } else {
                0
            },
        ];
        let step_c = 1i64 << lvl;
        let air_cell = [cell[0] + step[0] * step_c, cell[1] + step[1] * step_c, cell[2] + step[2] * step_c];
        query_at(air_cell).filter(|n| n.dot(stair_normal) > 0.05)
    }

    fn rebuild_coarse_normals(&mut self) {
        self.coarse_bricks.clear();
        self.coarse_level = 0;
        let Some(occ) = self.static_occupancy.as_deref() else {
            return;
        };
        let pitch = occ.grid().pitch;
        let mut target_level = 1u8;
        while target_level < 4 && (pitch * f64::from(1u32 << (target_level + 1))) <= 0.45 {
            target_level += 1;
        }
        if pitch >= 0.45 {
            target_level = 0;
        }
        self.coarse_level = target_level;

        let keys = occ.chunk_keys();
        if keys.is_empty() {
            return;
        }
        let side = i64::from(BRICK_SIDE);
        let mut current: BTreeMap<ChunkKey, CoarseBrick> = BTreeMap::new();
        for key in keys.into_iter().take(MAX_COARSE_NORMAL_BRICKS) {
            let mut brick = CoarseBrick::empty(0, key);
            let base = [key.x * side, key.y * side, key.z * side];
            let mut any = false;
            for z in 0..COARSE_SIDE {
                for y in 0..COARSE_SIDE {
                    for x in 0..COARSE_SIDE {
                        if occ.is_occupied([base[0] + x as i64, base[1] + y as i64, base[2] + z as i64]) {
                            brick.fraction[coarse_index([x, y, z])] = 1.0;
                            any = true;
                        }
                    }
                }
            }
            if any {
                current.insert(key, brick);
            }
        }

        for lvl in 1..=target_level {
            let mut parent_keys: BTreeMap<ChunkKey, ()> = BTreeMap::new();
            for &ck in current.keys() {
                let pk = ChunkKey::new(ck.x.div_euclid(2), ck.y.div_euclid(2), ck.z.div_euclid(2));
                parent_keys.insert(pk, ());
            }
            let mut next: BTreeMap<ChunkKey, CoarseBrick> = BTreeMap::new();
            for pk in parent_keys.keys().copied().take(MAX_COARSE_NORMAL_BRICKS) {
                let mut parent = CoarseBrick::empty(lvl, pk);
                let mut any = false;
                for octant in 0..8i64 {
                    let ox = (octant & 1) as usize;
                    let oy = ((octant >> 1) & 1) as usize;
                    let oz = ((octant >> 2) & 1) as usize;
                    let ck = ChunkKey::new(
                        2 * pk.x + (octant & 1),
                        2 * pk.y + ((octant >> 1) & 1),
                        2 * pk.z + ((octant >> 2) & 1),
                    );
                    let Some(child) = current.get(&ck) else {
                        continue;
                    };
                    for (i, &f) in child.fraction.iter().enumerate() {
                        if f == 0.0 {
                            continue;
                        }
                        any = true;
                        let [x, y, z] = coarse_cell_of(i);
                        let pi = coarse_index([
                            (ox * COARSE_SIDE + x) / 2,
                            (oy * COARSE_SIDE + y) / 2,
                            (oz * COARSE_SIDE + z) / 2,
                        ]);
                        parent.fraction[pi] += f * 0.125;
                    }
                }
                if any {
                    next.insert(pk, parent);
                }
            }
            current = next;
        }

        // Compute Sobel normals with cross-brick neighbour lookup so walls crossing chunk seams
        // have unbiased normals.
        let mut out = BTreeMap::new();
        for (&pk, brick) in &current {
            let mut finished = brick.clone();
            finished.compute_normals();
            compute_boundary_normals(&current, pk, &mut finished);
            out.insert(pk, Arc::new(finished));
        }
        self.coarse_bricks = out;
    }

    /// Casts `origin + t * dir_unit` (`0 <= t <= max_t`) against static world voxels and dynamic
    /// bodies, returning the closest hit and updating `stats`.
    pub(crate) fn cast_closest(
        &self,
        origin: Vec3,
        dir_unit: Vec3,
        max_t: f64,
        body_pose: &dyn Fn(u64) -> Pose,
        stats: &mut OcclusionStats,
    ) -> Option<WorldHit> {
        let mut best_t = max_t;
        let mut best: Option<WorldHit> = None;

        if let Some(occ) = &self.static_occupancy {
            let cast: Cast = occ.cast(origin, dir_unit, best_t);
            stats.occlusion_rays += 1;
            stats.dda_steps += cast.steps;
            if let Some(hit) = cast.hit {
                best_t = hit.t;
                best = Some(WorldHit::Static(hit));
            }
        }

        for (idx, body) in self.bodies.iter().enumerate() {
            let pose = body_pose(body.body_id);
            // Quick ray-sphere cull against the body's bounding radius before cast_posed.
            let to_center = pose.position - origin;
            let proj = to_center.dot(dir_unit);
            let r_bound = body.bound_radius_m;
            if proj + r_bound < 0.0 || proj - r_bound > best_t {
                continue;
            }
            let d2 = to_center.dot(to_center) - proj * proj;
            if d2 > r_bound * r_bound {
                continue;
            }
            let cast = body.occupancy.cast_posed(pose.position, pose.rotation, origin, dir_unit, best_t);
            stats.occlusion_rays += 1;
            stats.dda_steps += cast.steps;
            if let Some(hit) = cast.hit
                && (best.is_none() || hit.t < best_t)
            {
                best_t = hit.t;
                best = Some(WorldHit::Body { index: idx, pose, hit });
            }
        }

        best
    }

    /// Whether the straight segment `a -> b` (trimmed inside `[eps, dist - eps]` at endpoints) is
    /// clear of all static and dynamic occluders.
    pub(crate) fn is_segment_clear(
        &self,
        a: Vec3,
        b: Vec3,
        body_pose: &dyn Fn(u64) -> Pose,
        stats: &mut OcclusionStats,
    ) -> bool {
        let diff = b - a;
        let len = diff.length();
        if len <= 1.0e-9 {
            return true;
        }
        let dir = diff * (1.0 / len);
        let mut hit_any = false;
        if let Some(occ) = &self.static_occupancy {
            let cast = occ.cast(a, dir, len);
            stats.diffraction_rays += 1;
            stats.dda_steps += cast.steps;
            if cast.hit.is_some() {
                hit_any = true;
            }
        }
        if !hit_any {
            for body in &self.bodies {
                let pose = body_pose(body.body_id);
                let to_center = pose.position - a;
                let proj = to_center.dot(dir);
                let r = body.bound_radius_m;
                if proj + r < 0.0 || proj - r > len {
                    continue;
                }
                let d2 = to_center.dot(to_center) - proj * proj;
                if d2 > r * r {
                    continue;
                }
                let cast = body.occupancy.cast_posed(pose.position, pose.rotation, a, dir, len);
                stats.diffraction_rays += 1;
                stats.dda_steps += cast.steps;
                if cast.hit.is_some() {
                    hit_any = true;
                    break;
                }
            }
        }
        !hit_any
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum WorldHit {
    Static(Hit),
    Body { index: usize, pose: Pose, hit: Hit },
}

impl WorldHit {
    pub(crate) fn distance(self) -> f64 {
        match self {
            Self::Static(h) | Self::Body { hit: h, .. } => h.t,
        }
    }

    pub(crate) fn outward_normal(self, world: &AcousticWorld, origin: Vec3, dir: Vec3) -> Vec3 {
        match self {
            Self::Static(h) => {
                let Some(occ) = world.static_occupancy() else {
                    return Vec3::Z;
                };
                let n = entry_face_normal(occ, origin, dir, h.cell, h.t);
                Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64)
            }
            Self::Body { index, pose, hit } => {
                let occ = &world.bodies[index].occupancy;
                let (local_o, local_d) = if pose.rotation.is_identity() {
                    (origin - pose.position, dir)
                } else {
                    (pose.rotation.rotate_inverse(origin - pose.position), pose.rotation.rotate_inverse(dir))
                };
                let n = entry_face_normal(occ, local_o, local_d, hit.cell, hit.t);
                let local_n = Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64);
                if pose.rotation.is_identity() { local_n } else { pose.rotation.rotate(local_n).normalised() }
            }
        }
    }

    pub(crate) fn material(self, world: &AcousticWorld) -> &AcousticMaterial {
        match self {
            Self::Static(h) => world.static_material_at(h.cell),
            Self::Body { index, .. } => &world.bodies[index].material,
        }
    }
}

/// Deterministic ray and graph counters emitted by `R2`–`R4` tracing (`TASK-S31-05`, `TASK-S31-07`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OcclusionStats {
    /// Total straight-line occlusion rays cast (`Occupancy::cast` / `cast_posed`).
    pub occlusion_rays: u64,
    /// Total straight-line occlusion rays blocked by static or dynamic matter.
    pub blocked_rays: u64,
    /// Total corner-graph visibility & grazing probe rays cast for diffraction.
    pub diffraction_rays: u64,
    /// Total successful diffraction paths found.
    pub diffraction_paths: u64,
    /// Total 256-ray echo fan & specular-verification rays cast (`R3`–`R4`).
    pub echo_rays: u64,
    /// Total discrete early-reflection / echo taps emitted (`R3`–`R4`).
    pub echo_taps: u64,
    /// Total `R4` diffracted early-reflection paths found behind `enable_r4_diffraction_paths`.
    pub r4_diffraction_paths: u64,
    /// Total hierarchical DDA steps reported across all casts.
    pub dda_steps: u64,
    /// Candidate convex edge/corner nodes evaluated in corner-graph A\*.
    pub graph_nodes: u64,
    /// A\* node expansions executed.
    pub graph_expansions: u64,
    /// Sources culled by fixed-point integer audibility culling (`TASK-S31-08`).
    pub culled_sources: u64,
}

impl OcclusionStats {
    /// Total rays (`occlusion_rays + diffraction_rays + echo_rays`).
    #[must_use]
    pub const fn total_rays(&self) -> u64 {
        self.occlusion_rays + self.diffraction_rays + self.echo_rays
    }

    /// Accumulates counters from another trace.
    pub fn add_assign(&mut self, other: &Self) {
        self.occlusion_rays += other.occlusion_rays;
        self.blocked_rays += other.blocked_rays;
        self.diffraction_rays += other.diffraction_rays;
        self.diffraction_paths += other.diffraction_paths;
        self.echo_rays += other.echo_rays;
        self.echo_taps += other.echo_taps;
        self.r4_diffraction_paths += other.r4_diffraction_paths;
        self.dda_steps += other.dda_steps;
        self.graph_nodes += other.graph_nodes;
        self.graph_expansions += other.graph_expansions;
        self.culled_sources += other.culled_sources;
    }
}

/// Shortest edge-diffraction path found around an occluder's voxel corner graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffractionPath {
    /// Extra propagation path length `L_diff - |p_l - p_s| >= 0`, metres (`delta`).
    pub path_diff_m: f64,
    /// Total diffracted path length `L_diff`, metres.
    pub path_length_m: f64,
    /// Number of corner/edge vertices traversed between source and listener (`>= 1`).
    pub edge_count: usize,
    /// World-space position of the last corner/edge before the listener, metres.
    pub edge_point: Vec3,
    /// Unit vector from the listener toward `edge_point` in the world frame.
    pub dir_to_edge: Vec3,
    /// Per-band linear Fresnel knife-edge amplitude gains (`63 Hz … 8 kHz`).
    pub band_gains: [f64; EAR_BANDS],
}

/// Complete `R2` occlusion, material transmission and Fresnel diffraction result for one
/// source–listener pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OcclusionResult {
    /// Fraction of the `9` occlusion rays blocked (`0.0 ..= 1.0`).
    pub occlusion_fraction: f64,
    /// Number of the `9` rays blocked (`0 ..= 9`).
    pub blocked_rays: usize,
    /// Effective direct/transmitted per-band linear amplitude gains (`1.0` when `blocked_rays ==
    /// 0`, `(1 - occ) + occ * T_mat[b]` when partially/fully occluded).
    pub transmission_gains: [f64; EAR_BANDS],
    /// Nearest-edge / shortest corner-graph diffraction path when the centre ray is occluded and an
    /// unobstructed edge path exists.
    pub diffraction: Option<DiffractionPath>,
    /// Ray and corner-graph work counters.
    pub stats: OcclusionStats,
}

impl Default for OcclusionResult {
    fn default() -> Self {
        Self {
            occlusion_fraction: 0.0,
            blocked_rays: 0,
            transmission_gains: [1.0; EAR_BANDS],
            diffraction: None,
            stats: OcclusionStats::default(),
        }
    }
}

/// Evaluates `R2` 9-ray occlusion, per-band slab transmission (with `max_tl`), and nearest-edge
/// Fresnel diffraction via corner-graph path search for `(source_pos, listener_pos)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn trace_occlusion_and_diffraction(
    world: &AcousticWorld,
    source_pos: Vec3,
    listener_pos: Vec3,
    ring_radius_m: f64,
    sound_speed_m_s: f64,
    enable_diffraction: bool,
    use_sqrt_n_control: bool,
    body_pose: &dyn Fn(u64) -> Pose,
) -> OcclusionResult {
    let delta_sl = listener_pos - source_pos;
    let dist_sl = delta_sl.length();
    if !dist_sl.is_finite() || dist_sl <= 1.0e-6 {
        return OcclusionResult::default();
    }
    if world.static_occupancy.is_none() && world.bodies.is_empty() {
        return OcclusionResult::default();
    }

    let dir_sl = delta_sl * (1.0 / dist_sl);
    let safe_radius = if ring_radius_m.is_finite() && ring_radius_m >= 0.0 { ring_radius_m } else { 0.0 };
    let (t1, t2) = orthonormal_perp_basis(dir_sl);

    let mut stats = OcclusionStats::default();
    let mut blocked_rays = 0usize;
    let mut tau_power_sum = [0.0; EAR_BANDS];
    let mut centre_hit: Option<WorldHit> = None;

    for ray_idx in 0..OCCLUSION_RAYS {
        let offset = if ray_idx == 0 || safe_radius == 0.0 {
            Vec3::ZERO
        } else {
            let (sin_k, cos_k) = sin_cos_turns(((ray_idx - 1) as f64) / 8.0);
            (t1 * cos_k + t2 * sin_k) * safe_radius
        };
        let o = source_pos + offset;
        if let Some(hit) = world.cast_closest(o, dir_sl, dist_sl, body_pose, &mut stats) {
            if ray_idx == 0 {
                centre_hit = Some(hit);
            }
            blocked_rays += 1;
            let t_amp = hit_band_transmission_gains(world, hit, o, dir_sl);
            for b in 0..EAR_BANDS {
                tau_power_sum[b] += t_amp[b] * t_amp[b];
            }
        }
    }

    let occ_frac = (blocked_rays as f64) / (OCCLUSION_RAYS as f64);
    let mut transmission_gains = [1.0; EAR_BANDS];
    if blocked_rays > 0 {
        let inv_blocked = 1.0 / (blocked_rays as f64);
        for b in 0..EAR_BANDS {
            let t_blocked = (tau_power_sum[b] * inv_blocked).sqrt();
            transmission_gains[b] = (1.0 - occ_frac) + occ_frac * t_blocked;
        }
    }

    let diffraction = if enable_diffraction && let Some(c_hit) = centre_hit {
        find_diffraction_path(
            world,
            source_pos,
            listener_pos,
            dir_sl,
            dist_sl,
            c_hit,
            sound_speed_m_s,
            use_sqrt_n_control,
            body_pose,
            &mut stats,
        )
    } else {
        None
    };

    stats.blocked_rays += blocked_rays as u64;
    if diffraction.is_some() {
        stats.diffraction_paths += 1;
    }

    OcclusionResult { occlusion_fraction: occ_frac, blocked_rays, transmission_gains, diffraction, stats }
}

/// Deterministic orthonormal pair `(t1, t2)` perpendicular to unit `dir`.
#[inline]
fn orthonormal_perp_basis(dir: Vec3) -> (Vec3, Vec3) {
    let ref_axis = if dir.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let t1 = dir.cross(ref_axis).normalised();
    let t2 = dir.cross(t1).normalised();
    (t1, t2)
}

/// Recovers the outward voxel entry face normal `[-1|0|+1; 3]` when a ray enters `cell` from
/// `origin` along `dir`.
pub(crate) fn entry_face_normal(
    occ: &Occupancy,
    origin: Vec3,
    dir: Vec3,
    cell: [i64; 3],
    hit_t: f64,
) -> [i64; 3] {
    let grid = occ.grid();
    let (o, d) = (origin.to_array(), dir.to_array());
    if hit_t > 0.0 {
        let mut best_axis = 0usize;
        let mut best_t = f64::NEG_INFINITY;
        for a in 0..3 {
            if d[a] == 0.0 {
                continue;
            }
            let p_idx = if d[a] > 0.0 { cell[a] } else { cell[a] + 1 };
            let t_a = (plane(grid, a, p_idx) - o[a]) / d[a];
            if t_a > best_t {
                best_t = t_a;
                best_axis = a;
            }
        }
        let mut n = [0i64; 3];
        n[best_axis] = if d[best_axis] > 0.0 { -1 } else { 1 };
        return n;
    }
    let mut best_axis = 0usize;
    for a in 1..3 {
        if d[a].abs() > d[best_axis].abs() {
            best_axis = a;
        }
    }
    let mut n = [0i64; 3];
    n[best_axis] = if d[best_axis] >= 0.0 { -1 } else { 1 };
    n
}

/// Computes per-band amplitude transmission gains `10^(-TL_b / 20)` by marching inward from the
/// hit face normal to measure true slab thickness across contiguous occupied voxel cells.
fn hit_band_transmission_gains(
    world: &AcousticWorld,
    hit: WorldHit,
    origin: Vec3,
    dir: Vec3,
) -> [f64; EAR_BANDS] {
    match hit {
        WorldHit::Static(h) => {
            let Some(occ) = world.static_occupancy() else {
                return [1.0; EAR_BANDS];
            };
            let n_enter = entry_face_normal(occ, origin, dir, h.cell, h.t);
            let inward = [-n_enter[0], -n_enter[1], -n_enter[2]];
            let pitch = occ.grid().pitch;

            let mut total_tl = [0.0; EAR_BANDS];
            let mut max_cap = 0.0_f64;
            let mut cur = h.cell;
            let mut active_mat: Option<&AcousticMaterial> = None;
            let mut active_count = 0usize;

            for _ in 0..MAX_SLAB_MARCH_CELLS {
                if !occ.is_occupied(cur) {
                    break;
                }
                let mat = world.static_material_at(cur);
                if let Some(prev) = active_mat {
                    if std::ptr::eq(prev, mat) {
                        active_count += 1;
                    } else {
                        accumulate_slab_tl(prev, (active_count as f64) * pitch, &mut total_tl, &mut max_cap);
                        active_mat = Some(mat);
                        active_count = 1;
                    }
                } else {
                    active_mat = Some(mat);
                    active_count = 1;
                }
                cur = [cur[0] + inward[0], cur[1] + inward[1], cur[2] + inward[2]];
            }
            if let Some(mat) = active_mat {
                accumulate_slab_tl(mat, (active_count as f64) * pitch, &mut total_tl, &mut max_cap);
            }
            let cap = if max_cap > 0.0 { max_cap } else { DEFAULT_MAX_TL_DB };
            total_tl.map(|tl| db_to_amplitude_gain(tl.min(cap)))
        }
        WorldHit::Body { index, pose, hit: h } => {
            let body = &world.bodies[index];
            let occ = &body.occupancy;
            let (local_o, local_d) = if pose.rotation.is_identity() {
                (origin - pose.position, dir)
            } else {
                (pose.rotation.rotate_inverse(origin - pose.position), pose.rotation.rotate_inverse(dir))
            };
            let n_enter = entry_face_normal(occ, local_o, local_d, h.cell, h.t);
            let inward = [-n_enter[0], -n_enter[1], -n_enter[2]];
            let mut cur = h.cell;
            let mut count = 0usize;
            for _ in 0..MAX_SLAB_MARCH_CELLS {
                if !occ.is_occupied(cur) {
                    break;
                }
                count += 1;
                cur = [cur[0] + inward[0], cur[1] + inward[1], cur[2] + inward[2]];
            }
            let thickness_m =
                ((count.max(1) as f64) * occ.grid().pitch).clamp(MIN_THICKNESS_M, MAX_THICKNESS_M);
            let mut total_tl = [0.0; EAR_BANDS];
            let mut max_cap = 0.0_f64;
            accumulate_slab_tl(&body.material, thickness_m, &mut total_tl, &mut max_cap);
            total_tl.map(|tl| db_to_amplitude_gain(tl.min(body.material.max_tl_db())))
        }
    }
}

fn accumulate_slab_tl(
    mat: &AcousticMaterial,
    raw_thickness_m: f64,
    total_tl: &mut [f64; EAR_BANDS],
    max_cap: &mut f64,
) {
    let thickness_m = raw_thickness_m.clamp(MIN_THICKNESS_M, MAX_THICKNESS_M);
    *max_cap = (*max_cap).max(mat.max_tl_db());
    if let Ok(slab) = mat.slab(thickness_m) {
        let band_tl = slab.band_transmission_loss_db();
        for (dst, tl) in total_tl.iter_mut().zip(band_tl) {
            *dst += tl;
        }
    } else {
        // Fallback for materials without isotropic E or nu (water, dry soil, oak): limp mass law
        // capped at `max_tl_db`, or `max_tl_db` if zero density.
        let areal_mass = mat.density_kg_m3() * thickness_m;
        for (dst, &f_hz) in total_tl.iter_mut().zip(EAR_BAND_CENTRES_HZ.iter()) {
            let tl = if areal_mass > 0.0 {
                limp_mass_law_tl_db(areal_mass, f_hz).unwrap_or(0.0).min(mat.max_tl_db())
            } else {
                0.0
            };
            *dst += tl;
        }
    }
}

/// Discovers convex voxel edges around the occluding hit and runs a bounded lazy A\* search on
/// the corner graph for the shortest unobstructed path from `p_s` to `p_l`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_diffraction_path(
    world: &AcousticWorld,
    p_s: Vec3,
    p_l: Vec3,
    dir_sl: Vec3,
    dist_sl: f64,
    centre_hit: WorldHit,
    sound_speed_m_s: f64,
    use_sqrt_n_control: bool,
    body_pose: &dyn Fn(u64) -> Pose,
    stats: &mut OcclusionStats,
) -> Option<DiffractionPath> {
    let mut nodes: Vec<Vec3> = Vec::with_capacity(MAX_CORNER_GRAPH_NODES);
    nodes.push(p_s);
    nodes.push(p_l);

    // 1. Collect exposed convex edge points from the entry and exit static hits.
    if let Some(occ) = world.static_occupancy() {
        if let WorldHit::Static(h_in) = centre_hit {
            collect_static_face_edges(occ, h_in, p_s, p_l, dir_sl, &mut nodes);
        }
        // Reverse ray from L to S finds the exit face (handles thick walls and second walls).
        let neg_dir = Vec3::new(-dir_sl.x, -dir_sl.y, -dir_sl.z);
        let rev_cast = occ.cast(p_l, neg_dir, dist_sl);
        stats.diffraction_rays += 1;
        stats.dda_steps += rev_cast.steps;
        if let Some(h_out) = rev_cast.hit {
            collect_static_face_edges(occ, h_out, p_l, p_s, neg_dir, &mut nodes);
        }

        // Angular grazing sweep catches disconnected obstacles or slots outside the face-walk cap.
        collect_angular_grazing_edges(
            occ,
            p_s,
            p_l,
            dir_sl,
            dist_sl,
            centre_hit.distance(),
            &mut nodes,
            stats,
        );
        if let Some(h_out) = rev_cast.hit {
            collect_angular_grazing_edges(occ, p_l, p_s, neg_dir, dist_sl, h_out.t, &mut nodes, stats);
        }
    }

    // 2. Collect silhouette edge points for any dynamic body hit.
    if let WorldHit::Body { index, pose, .. } = centre_hit {
        collect_body_edges(&world.bodies[index], pose, p_s, p_l, &mut nodes);
    }

    if nodes.len() <= 2 {
        return None;
    }

    // 3. Lazy A* over `nodes[0..N]` from `0` (source) to `1` (listener).
    let n = nodes.len();
    stats.graph_nodes += n as u64;
    let mut g = [f64::INFINITY; MAX_CORNER_GRAPH_NODES];
    let mut f = [f64::INFINITY; MAX_CORNER_GRAPH_NODES];
    let mut parent = [usize::MAX; MAX_CORNER_GRAPH_NODES];
    let mut closed = [false; MAX_CORNER_GRAPH_NODES];
    g[0] = 0.0;
    f[0] = dist_sl;

    for _ in 0..MAX_CORNER_ASTAR_EXPANSIONS {
        let mut best_u = None;
        let mut best_f = f64::INFINITY;
        for u in 0..n {
            if !closed[u] && f[u] < best_f {
                best_f = f[u];
                best_u = Some(u);
            }
        }
        let Some(u) = best_u else { break };
        if u == 1 {
            break;
        }
        if best_f >= g[1] {
            break;
        }
        closed[u] = true;
        stats.graph_expansions += 1;

        for v in 1..n {
            if closed[v] || (u == 0 && v == 1) {
                continue;
            }
            let step_len = (nodes[v] - nodes[u]).length();
            let tentative_g = g[u] + step_len;
            let h_v = (nodes[1] - nodes[v]).length();
            if tentative_g >= g[v] || tentative_g + h_v >= g[1] {
                continue;
            }
            if world.is_segment_clear(nodes[u], nodes[v], body_pose, stats) {
                g[v] = tentative_g;
                f[v] = tentative_g + h_v;
                parent[v] = u;
            }
        }
    }

    if !g[1].is_finite() || parent[1] >= n {
        return None;
    }
    let path_length_m = g[1];
    let path_diff_m = (path_length_m - dist_sl).max(0.0);
    let edge_point = nodes[parent[1]];
    let mut edge_count = 0usize;
    let mut walk = parent[1];
    while walk != 0 && walk < n && edge_count < MAX_CORNER_GRAPH_NODES {
        edge_count += 1;
        walk = parent[walk];
    }
    let dir_to_edge = (edge_point - p_l).normalised();
    let band_gains = band_fresnel_diffraction_gains(path_diff_m, sound_speed_m_s, use_sqrt_n_control);

    Some(DiffractionPath { path_diff_m, path_length_m, edge_count, edge_point, dir_to_edge, band_gains })
}

fn push_unique_node(nodes: &mut Vec<Vec3>, candidate: Vec3) {
    if nodes.len() >= MAX_CORNER_GRAPH_NODES {
        return;
    }
    if !candidate.x.is_finite() || !candidate.y.is_finite() || !candidate.z.is_finite() {
        return;
    }
    if nodes.iter().any(|&p| (p - candidate).length() <= 1.0e-5) {
        return;
    }
    nodes.push(candidate);
}

/// Walks the hit face along the 4 cardinal and 4 diagonal tangent directions to find exposed convex
/// edges and back-face edges, computing exact Fermat stationary points along straight voxel edges.
fn collect_static_face_edges(
    occ: &Occupancy,
    hit: Hit,
    ray_origin: Vec3,
    ray_target: Vec3,
    ray_dir: Vec3,
    nodes: &mut Vec<Vec3>,
) {
    let n_face = entry_face_normal(occ, ray_origin, ray_dir, hit.cell, hit.t);
    let face_axis = n_face.iter().position(|&v| v != 0).unwrap_or(0);
    let u_axis = (face_axis + 1) % 3;
    let v_axis = (face_axis + 2) % 3;

    let mut dirs = [[0i64; 3]; 8];
    dirs[0][u_axis] = 1;
    dirs[1][u_axis] = -1;
    dirs[2][v_axis] = 1;
    dirs[3][v_axis] = -1;
    dirs[4][u_axis] = 1;
    dirs[4][v_axis] = 1;
    dirs[5][u_axis] = 1;
    dirs[5][v_axis] = -1;
    dirs[6][u_axis] = -1;
    dirs[6][v_axis] = 1;
    dirs[7][u_axis] = -1;
    dirs[7][v_axis] = -1;

    let eps = (1.0e-4 * occ.grid().pitch).clamp(1.0e-5, 1.0e-3);

    for step in dirs {
        if nodes.len() >= MAX_CORNER_GRAPH_NODES {
            break;
        }
        let mut cur = hit.cell;
        for _ in 0..MAX_FACE_WALK_CELLS {
            let next = [cur[0] + step[0], cur[1] + step[1], cur[2] + step[2]];
            let next_occ = occ.is_occupied(next);
            let front_next = [next[0] + n_face[0], next[1] + n_face[1], next[2] + n_face[2]];
            let front_occ = occ.is_occupied(front_next);

            if !next_occ && !front_occ {
                // Found exposed boundary between `cur` (occupied) and `next` (air) on `n_face`.
                if step[u_axis] != 0 && step[v_axis] != 0 {
                    // Diagonal step: project onto whichever cardinal step also enters air.
                    for ax in [u_axis, v_axis] {
                        let mut c_step = [0i64; 3];
                        c_step[ax] = step[ax];
                        let adj = [cur[0] + c_step[0], cur[1] + c_step[1], cur[2] + c_step[2]];
                        if !occ.is_occupied(adj) {
                            emit_edge_and_back(occ, cur, n_face, c_step, ray_origin, ray_target, eps, nodes);
                        }
                    }
                } else {
                    emit_edge_and_back(occ, cur, n_face, step, ray_origin, ray_target, eps, nodes);
                }
                break;
            }
            if front_occ {
                // Stepped onto a protruding block or concave wall corner.
                let mut probe = [cur[0] + n_face[0], cur[1] + n_face[1], cur[2] + n_face[2]];
                if !occ.is_occupied(probe) {
                    // Convex step-out corner of the protruding block on `next + n_face`:
                    probe = front_next;
                    for _ in 0..16 {
                        let ahead = [probe[0] + n_face[0], probe[1] + n_face[1], probe[2] + n_face[2]];
                        if !occ.is_occupied(ahead) {
                            let inv_step = [-step[0], -step[1], -step[2]];
                            if inv_step[u_axis] == 0 || inv_step[v_axis] == 0 {
                                emit_edge_and_back(
                                    occ, probe, n_face, inv_step, ray_origin, ray_target, eps, nodes,
                                );
                            }
                            break;
                        }
                        probe = ahead;
                    }
                }
                break;
            }
            cur = next;
        }
    }
}

/// Emits Fermat stationary point (and finite end-corners if the edge ends) for both the front
/// convex edge at `(cell, n_face, side_step)` and the corresponding back-face edge of the wall.
#[allow(clippy::too_many_arguments)]
fn emit_edge_and_back(
    occ: &Occupancy,
    cell: [i64; 3],
    n_face: [i64; 3],
    side_step: [i64; 3],
    p_s: Vec3,
    p_l: Vec3,
    eps: f64,
    nodes: &mut Vec<Vec3>,
) {
    emit_single_edge(occ, cell, n_face, side_step, p_s, p_l, eps, nodes);

    // March inward along `-n_face` to locate the back face of the wall/block.
    let inward = [-n_face[0], -n_face[1], -n_face[2]];
    let mut cur = cell;
    for _ in 0..MAX_SLAB_MARCH_CELLS {
        let next = [cur[0] + inward[0], cur[1] + inward[1], cur[2] + inward[2]];
        if !occ.is_occupied(next) {
            // `cur` is the last occupied cell on the back face (outward normal `inward`).
            let back_side = [cur[0] + side_step[0], cur[1] + side_step[1], cur[2] + side_step[2]];
            let back_diag = [back_side[0] + inward[0], back_side[1] + inward[1], back_side[2] + inward[2]];
            if !occ.is_occupied(back_side) && !occ.is_occupied(back_diag) {
                emit_single_edge(occ, cur, inward, side_step, p_s, p_l, eps, nodes);
            }
            break;
        }
        cur = next;
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_single_edge(
    occ: &Occupancy,
    cell: [i64; 3],
    out_normal: [i64; 3],
    side_step: [i64; 3],
    p_s: Vec3,
    p_l: Vec3,
    eps: f64,
    nodes: &mut Vec<Vec3>,
) {
    let grid = occ.grid();
    let n_ax = out_normal.iter().position(|&v| v != 0).unwrap_or(0);
    let s_ax = side_step.iter().position(|&v| v != 0).unwrap_or(1);
    if n_ax == s_ax {
        return;
    }
    let e_ax = 3 - n_ax - s_ax;

    let mut base = [0.0; 3];
    base[n_ax] = plane(grid, n_ax, if out_normal[n_ax] > 0 { cell[n_ax] + 1 } else { cell[n_ax] });
    base[s_ax] = plane(grid, s_ax, if side_step[s_ax] > 0 { cell[s_ax] + 1 } else { cell[s_ax] });
    base[e_ax] = plane(grid, e_ax, cell[e_ax]);
    let edge_origin = Vec3::from_array(base);
    let mut edge_arr = [0.0; 3];
    edge_arr[e_ax] = 1.0;
    let edge_dir = Vec3::from_array(edge_arr);

    // Measure exposed span `[c_lo, c_hi]` along `e_ax`.
    let is_edge_cell = |c: [i64; 3]| -> bool {
        occ.is_occupied(c)
            && !occ.is_occupied([c[0] + out_normal[0], c[1] + out_normal[1], c[2] + out_normal[2]])
            && !occ.is_occupied([c[0] + side_step[0], c[1] + side_step[1], c[2] + side_step[2]])
    };

    let mut lo_idx = cell[e_ax];
    let mut lo_bounded = false;
    for _ in 0..MAX_EDGE_SPAN_CELLS {
        let prev = [
            if e_ax == 0 { lo_idx - 1 } else { cell[0] },
            if e_ax == 1 { lo_idx - 1 } else { cell[1] },
            if e_ax == 2 { lo_idx - 1 } else { cell[2] },
        ];
        if !is_edge_cell(prev) {
            lo_bounded = true;
            break;
        }
        lo_idx -= 1;
    }

    let mut hi_idx = cell[e_ax];
    let mut hi_bounded = false;
    for _ in 0..MAX_EDGE_SPAN_CELLS {
        let next = [
            if e_ax == 0 { hi_idx + 1 } else { cell[0] },
            if e_ax == 1 { hi_idx + 1 } else { cell[1] },
            if e_ax == 2 { hi_idx + 1 } else { cell[2] },
        ];
        if !is_edge_cell(next) {
            hi_bounded = true;
            break;
        }
        hi_idx += 1;
    }

    let s_lo = plane(grid, e_ax, lo_idx) - base[e_ax];
    let s_hi = plane(grid, e_ax, hi_idx + 1) - base[e_ax];
    let s_star = fermat_edge_param(edge_origin, edge_dir, p_s, p_l).clamp(s_lo, s_hi);

    let out_vec = Vec3::new(
        (out_normal[0] + side_step[0]) as f64,
        (out_normal[1] + side_step[1]) as f64,
        (out_normal[2] + side_step[2]) as f64,
    )
    .normalised();

    push_unique_node(nodes, edge_origin + edge_dir * s_star + out_vec * eps);

    if lo_bounded {
        let corner_dir = (out_vec - edge_dir).normalised();
        push_unique_node(nodes, edge_origin + edge_dir * s_lo + corner_dir * eps);
    }
    if hi_bounded {
        let corner_dir = (out_vec + edge_dir).normalised();
        push_unique_node(nodes, edge_origin + edge_dir * s_hi + corner_dir * eps);
    }
}

/// Fermat shortest-path parameter `s*` along infinite line `origin + s * dir` between `p_s` and
/// `p_l` (minimising `|p_s - (origin + s dir)| + |p_l - (origin + s dir)|`).
#[inline]
fn fermat_edge_param(origin: Vec3, dir_unit: Vec3, p_s: Vec3, p_l: Vec3) -> f64 {
    let ds = p_s - origin;
    let dl = p_l - origin;
    let us = ds.dot(dir_unit);
    let ul = dl.dot(dir_unit);
    let rs = (ds - dir_unit * us).length();
    let rl = (dl - dir_unit * ul).length();
    let denom = rs + rl;
    if denom > 1.0e-12 { (rl * us + rs * ul) / denom } else { 0.5 * (us + ul) }
}

/// Angular grazing sweep around `ray_dir` from `origin` toward `target` to bracket silhouette
/// edges even across disconnected walls or fine grid pitches beyond `MAX_FACE_WALK_CELLS`.
#[allow(clippy::too_many_arguments)]
fn collect_angular_grazing_edges(
    occ: &Occupancy,
    origin: Vec3,
    target: Vec3,
    ray_dir: Vec3,
    dist_sl: f64,
    first_hit_t: f64,
    nodes: &mut Vec<Vec3>,
    stats: &mut OcclusionStats,
) {
    const AZIMUTHS: usize = 8;
    const THETAS: [f64; 6] = [0.05, 0.12, 0.25, 0.50, 0.85, 1.25];

    let (t1, t2) = orthonormal_perp_basis(ray_dir);
    let eps = (1.0e-4 * occ.grid().pitch).clamp(1.0e-5, 1.0e-3);
    let clear_threshold = first_hit_t + 2.0 * occ.grid().pitch;

    for az in 0..AZIMUTHS {
        if nodes.len() >= MAX_CORNER_GRAPH_NODES {
            break;
        }
        let (sin_a, cos_a) = sin_cos_turns((az as f64) / (AZIMUTHS as f64));
        let perp = t1 * cos_a + t2 * sin_a;

        let mut lo_theta = 0.0;
        let mut last_hit: Option<Hit> = None;
        let mut bracketed = None;

        for &theta in &THETAS {
            let (sin_t, cos_t) = sin_cos_turns(theta / (2.0 * PI));
            let dir = (ray_dir * cos_t + perp * sin_t).normalised();
            let cast = occ.cast(origin, dir, dist_sl);
            stats.diffraction_rays += 1;
            stats.dda_steps += cast.steps;
            match cast.hit {
                None => {
                    bracketed = Some((lo_theta, theta));
                    break;
                }
                Some(h) if h.t > clear_threshold => {
                    bracketed = Some((lo_theta, theta));
                    break;
                }
                Some(h) => {
                    lo_theta = theta;
                    last_hit = Some(h);
                }
            }
        }

        if let Some((mut lo, mut hi)) = bracketed {
            for _ in 0..7 {
                let mid = 0.5 * (lo + hi);
                let (sin_t, cos_t) = sin_cos_turns(mid / (2.0 * PI));
                let dir = (ray_dir * cos_t + perp * sin_t).normalised();
                let cast = occ.cast(origin, dir, dist_sl);
                stats.diffraction_rays += 1;
                stats.dda_steps += cast.steps;
                if cast.hit.is_none_or(|h| h.t > clear_threshold) {
                    hi = mid;
                } else {
                    lo = mid;
                    last_hit = cast.hit;
                }
            }
            if let Some(h) = last_hit {
                let (sin_t, cos_t) = sin_cos_turns(lo / (2.0 * PI));
                let lo_dir = (ray_dir * cos_t + perp * sin_t).normalised();
                let n_face = entry_face_normal(occ, origin, lo_dir, h.cell, h.t);
                let face_axis = n_face.iter().position(|&v| v != 0).unwrap_or(0);
                // Pick the cardinal tangent direction closest to `perp`.
                let mut best_ax = (face_axis + 1) % 3;
                let p_arr = perp.to_array();
                let alt_ax = (face_axis + 2) % 3;
                if p_arr[alt_ax].abs() > p_arr[best_ax].abs() {
                    best_ax = alt_ax;
                }
                let mut side_step = [0i64; 3];
                side_step[best_ax] = if p_arr[best_ax] >= 0.0 { 1 } else { -1 };
                let mut edge_cell = h.cell;
                for _ in 0..4 {
                    let adj = [
                        edge_cell[0] + side_step[0],
                        edge_cell[1] + side_step[1],
                        edge_cell[2] + side_step[2],
                    ];
                    if !occ.is_occupied(adj) {
                        if !occ.is_occupied([
                            edge_cell[0] + n_face[0],
                            edge_cell[1] + n_face[1],
                            edge_cell[2] + n_face[2],
                        ]) {
                            emit_edge_and_back(occ, edge_cell, n_face, side_step, origin, target, eps, nodes);
                        }
                        break;
                    }
                    edge_cell = adj;
                }
            }
        }
    }
}

/// Adds the 12 bounding-box edges' Fermat points and corners for a dynamic [`BodyOccluder`].
fn collect_body_edges(body: &BodyOccluder, pose: Pose, p_s: Vec3, p_l: Vec3, nodes: &mut Vec<Vec3>) {
    let grid = body.occupancy.grid();
    let cells = body.occupancy.cells();
    if cells.is_empty() {
        return;
    }
    let mut c_lo = cells[0];
    let mut c_hi = cells[0];
    for c in cells {
        for a in 0..3 {
            c_lo[a] = c_lo[a].min(c[a]);
            c_hi[a] = c_hi[a].max(c[a]);
        }
    }
    let lo = Vec3::from_array([0, 1, 2].map(|a| plane(grid, a, c_lo[a])));
    let hi = Vec3::from_array([0, 1, 2].map(|a| plane(grid, a, c_hi[a] + 1)));
    let eps = (1.0e-4 * grid.pitch).clamp(1.0e-5, 1.0e-3);

    // Transform endpoints into body-local frame, sample the 12 edges, and transform back.
    let (ls, ll) = if pose.rotation.is_identity() {
        (p_s - pose.position, p_l - pose.position)
    } else {
        (pose.rotation.rotate_inverse(p_s - pose.position), pose.rotation.rotate_inverse(p_l - pose.position))
    };
    let to_world = |local: Vec3| -> Vec3 { pose.position + pose.rotation.rotate(local) };

    for axis in 0..3 {
        let ax1 = (axis + 1) % 3;
        let ax2 = (axis + 2) % 3;
        let mut e_arr = [0.0; 3];
        e_arr[axis] = 1.0;
        let edge_dir = Vec3::from_array(e_arr);
        let s_hi = hi.to_array()[axis] - lo.to_array()[axis];

        for b1 in [-1.0_f64, 1.0] {
            for b2 in [-1.0_f64, 1.0] {
                let mut base = [0.0; 3];
                base[axis] = lo.to_array()[axis];
                base[ax1] = if b1 < 0.0 { lo.to_array()[ax1] } else { hi.to_array()[ax1] };
                base[ax2] = if b2 < 0.0 { lo.to_array()[ax2] } else { hi.to_array()[ax2] };
                let edge_origin = Vec3::from_array(base);
                let mut out_arr = [0.0; 3];
                out_arr[ax1] = b1;
                out_arr[ax2] = b2;
                let out_vec = Vec3::from_array(out_arr).normalised();
                let s_star = fermat_edge_param(edge_origin, edge_dir, ls, ll).clamp(0.0, s_hi);
                push_unique_node(nodes, to_world(edge_origin + edge_dir * s_star + out_vec * eps));
            }
        }
    }
}

/// Refines octahedral normals on the `1`-cell outer shell of `brick` using neighbouring coarse
/// bricks in `bricks` so surfaces crossing chunk boundaries have unbiased 3×3×3 Sobel normals.
fn compute_boundary_normals(
    bricks: &BTreeMap<ChunkKey, CoarseBrick>,
    key: ChunkKey,
    brick: &mut CoarseBrick,
) {
    const W: [f64; 3] = [1.0, 2.0, 1.0];
    let side = COARSE_SIDE as isize;
    let at = |gx: isize, gy: isize, gz: isize| -> f64 {
        let bx = key.x + (gx.div_euclid(side) as i64);
        let by = key.y + (gy.div_euclid(side) as i64);
        let bz = key.z + (gz.div_euclid(side) as i64);
        let Some(nb) = bricks.get(&ChunkKey::new(bx, by, bz)) else {
            return 0.0;
        };
        let lx = gx.rem_euclid(side) as usize;
        let ly = gy.rem_euclid(side) as usize;
        let lz = gz.rem_euclid(side) as usize;
        f64::from(nb.fraction[coarse_index([lx, ly, lz])])
    };
    for z in 0..COARSE_SIDE {
        for y in 0..COARSE_SIDE {
            for x in 0..COARSE_SIDE {
                let on_border = x == 0
                    || x + 1 == COARSE_SIDE
                    || y == 0
                    || y + 1 == COARSE_SIDE
                    || z == 0
                    || z + 1 == COARSE_SIDE;
                if !on_border {
                    continue;
                }
                let (xi, yi, zi) = (x as isize, y as isize, z as isize);
                let f = at(xi, yi, zi);
                let near = at(xi - 1, yi, zi) != f
                    || at(xi + 1, yi, zi) != f
                    || at(xi, yi - 1, zi) != f
                    || at(xi, yi + 1, zi) != f
                    || at(xi, yi, zi - 1) != f
                    || at(xi, yi, zi + 1) != f;
                if !near {
                    continue;
                }
                let mut g = [0.0f64; 3];
                for (a, ga) in g.iter_mut().enumerate() {
                    for (ib, wb) in W.iter().enumerate() {
                        for (ic, wc) in W.iter().enumerate() {
                            let (b, c) = (ib as isize - 1, ic as isize - 1);
                            let w = wb * wc;
                            let (lo, hi) = match a {
                                0 => (at(xi - 1, yi + b, zi + c), at(xi + 1, yi + b, zi + c)),
                                1 => (at(xi + b, yi - 1, zi + c), at(xi + b, yi + 1, zi + c)),
                                _ => (at(xi + b, yi + c, zi - 1), at(xi + b, yi + c, zi + 1)),
                            };
                            *ga += w * (hi - lo);
                        }
                    }
                }
                let n = [-g[0], -g[1], -g[2]];
                if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 1.0e-12 {
                    brick.normal[coarse_index([x, y, z])] = encode_coarse_normal(n);
                }
            }
        }
    }
}
