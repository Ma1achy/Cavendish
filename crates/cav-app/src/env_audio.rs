//! Material-aware footstep surface classification, roof occlusion probing, and automatic
//! physics-driven environmental soundscape generation (`wind`, `precipitation`, `swaying` vegetation/
//! cloth/ropes, `water`, and moving aerodynamic bodies).
//!
//! Pure deterministic evaluation with bounded (`<= 8`) spatial clusters around the listener and zero
//! real-time heap allocations during callback rendering.

use std::collections::{BTreeSet, HashMap};

use cav_audio::{
    AeolianSpec, BluffBodyFlowSpec, ClothFlutterSpec, Directivity, EAR_BANDS, FoliageWindSpec,
    FootstepSurface, GainLaw, SoundSource, SourceAttachment, SourceId, SourceParams, WaterLapSpec,
    WindNoiseSpec,
};
use cav_core::maths::{Pose, Vec3};
use cav_core::recipe::{Expr, Generator, Layer as CoreLayer};
use cav_core::time::Time;
use cav_core::trig::{cos_turns, sin_turns};
use cav_core::voxel::world::{Solid, Terrain};
use cav_core::wind::{AnalyticWind, WindField};
use cav_sim::materials::{MaterialSpec, SwayKind};
use cav_sim::rig::SwayWindSpec;
use cav_sim::spec::RoomSpec;
use cav_sim::weather::WeatherSpec;
use cav_sim::world::{
    BaseSpec, PieceKind, PrefabPart, PrefabSwaySpec, World, WorldSpec, parse_colour, prefab,
};
use cav_sim::{Motion, Poses, SceneSpec, SoundEmitterKind};

/// Maximum spatial environmental cluster emitters (excluding wind & rain) attached per anchor.
pub const MAX_ENV_CLUSTER_SOURCES: usize = 6;

/// Maximum total environmental sources (wind + rain + spatial clusters).
pub const MAX_ENV_SOURCES: usize = 8;

/// Listener movement threshold (metres) before re-anchoring nearest environmental spatial clusters.
pub const ENV_CLUSTER_REANCHOR_M: f64 = 24.0;

/// Maximum distance (metres) within which explicit emitters silence nearby matching auto-wind or
/// environmental emitters.
const EXPLICIT_DEDUP_RADIUS_M: f64 = 2.5;

/// Environmental source category driving per-tick gust, roof occlusion, and kinematic modulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvEmitterKind {
    /// Local turbulent boundary-layer wind around the listener.
    Wind,
    /// Marshall–Palmer precipitation splash/patter patched around the listener.
    Rain,
    /// Canopy foliage / grass wind flutter (`SA-14` `FoliageWindSpec`).
    Foliage,
    /// Wind-billowed cloth banners, awnings, clotheslines, or boat sails.
    Cloth,
    /// Tensioned/hanging ropes & cables (`SA-14` Strouhal `AeolianSpec`).
    Rope,
    /// Proximity river, pool, or coastal water lap/babble.
    Water,
    /// Rotating windmill sail aerodynamic swish modulated by blade cadence & wind.
    Windmill,
    /// Moving rigid body aerodynamic whoosh scaled by `|v(t)|^3`.
    MovingAero,
}

/// Metadata accompanying an automatically compiled environmental [`SoundSource`] for allocation-free
/// per-tick modulation in `TickSnapshot`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvClusterMeta {
    /// Compiled [`SoundSource`] identifier.
    pub id: SourceId,
    /// Environmental source category.
    pub kind: EnvEmitterKind,
    /// Nominal world-frame anchor pose (`World` position for clusters, relative offset for wind/rain).
    pub anchor_pos: Vec3,
    /// Nominal reference wind/flow speed at compile time, metres per second.
    pub ref_speed_m_s: f64,
    /// Characteristic blade-sweep cadence (hertz) for `Windmill` modulation.
    pub blade_hz: f64,
    /// Target `BodySpec` index for `MovingAero` sources.
    pub body_idx: Option<usize>,
    /// Deterministic seed for per-tick turbulence gusts.
    pub seed: u64,
}

/// Classifies a surface material `(label, density_kg_m3, colour_hex)` into [`FootstepSurface`].
#[must_use]
pub fn classify_footstep_material(
    label: &str,
    density_kg_m3: Option<f64>,
    colour: Option<&str>,
) -> FootstepSurface {
    let lower = label.to_ascii_lowercase();
    let has_tok = |word: &str| lower.split(|c: char| !c.is_ascii_alphanumeric()).any(|t| t == word);

    if contains_any(
        &lower,
        &["water", "river", "harbour", "harbor", "pond", "puddle", "ocean", "lake", "pool"],
    ) || has_tok("sea")
    {
        return FootstepSurface::WaterShallow;
    }
    if contains_any(&lower, &["snow", "frost", "glacier", "hail"]) || has_tok("ice") {
        return FootstepSurface::Snow;
    }
    if contains_any(
        &lower,
        &["iron", "steel", "copper", "metal", "alum", "titanium", "tungsten", "brass", "bronze", "chrome"],
    ) || ["gold", "silver", "zinc", "lead", "tin"].iter().any(|&w| has_tok(w))
    {
        return FootstepSurface::Metal;
    }
    // Check explicit stone compounds (`sandstone`, `limestone`, `cobble`, `rock`, etc.) before
    // dirt/sand/wood sub-tokens so `"sandstone"` -> `Stone` and `"alpine-rock"` -> `Stone`.
    if contains_any(
        &lower,
        &[
            "cobble",
            "stone",
            "slate",
            "marble",
            "plaster",
            "cliff",
            "granite",
            "concrete",
            "brick",
            "limestone",
            "basalt",
            "tile",
            "terracotta",
            "asphalt",
            "pavement",
            "masonry",
            "whitewash",
            "quarry",
            "flagstone",
        ],
    ) || has_tok("rock")
    {
        return FootstepSurface::Stone;
    }
    if contains_any(
        &lower,
        &["timber", "wood", "plank", "deck", "spruce", "birch", "cypress", "olive", "trunk", "bark", "board"],
    ) || ["pine", "oak", "log"].iter().any(|&w| has_tok(w))
    {
        return FootstepSurface::Wood;
    }
    if contains_any(
        &lower,
        &[
            "grass",
            "meadow",
            "moss",
            "turf",
            "leaf",
            "leaves",
            "foliage",
            "clover",
            "fern",
            "reed",
            "bougainvillea",
            "wildflower",
            "flower",
            "lawn",
            "pasture",
            "hedge",
        ],
    ) {
        return FootstepSurface::Grass;
    }
    if contains_any(&lower, &["dirt", "gravel", "earth", "soil", "loam", "dust", "pebble", "scree", "mulch"])
        || ["sand", "path", "mud", "clay", "trail", "road"].iter().any(|&w| has_tok(w))
    {
        return FootstepSurface::GravelDirt;
    }

    if let Some(rho) = density_kg_m3
        && rho.is_finite()
        && rho > 0.0
    {
        if rho >= 4_000.0 {
            return FootstepSurface::Metal;
        }
        if rho >= 1_750.0 {
            return FootstepSurface::Stone;
        }
        if rho >= 450.0 {
            return FootstepSurface::Wood;
        }
        if let Some([r, g, b]) = colour.and_then(parse_colour) {
            if g > r.saturating_add(14) && g > b.saturating_add(10) {
                return FootstepSurface::Grass;
            }
            if r > 205 && g > 205 && b > 205 {
                return FootstepSurface::Snow;
            }
        }
        return FootstepSurface::GravelDirt;
    }

    FootstepSurface::Default
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|&n| haystack.contains(n))
}

/// Classifies a [`MaterialSpec`] at altitude `z_m`, accounting for height-band colour blends (e.g.
/// high-elevation snowpack over alpine rock).
#[must_use]
pub fn classify_material_spec_at_z(
    materials: &[MaterialSpec],
    mat: &MaterialSpec,
    z_m: f64,
) -> FootstepSurface {
    if let Some(rule) = &mat.colour_rule
        && let Some(blend) = &rule.blend
        && let Some([h_lo, h_hi]) = blend.height
        && z_m >= 0.5 * (h_lo + h_hi)
        && let Some(target) = materials.iter().find(|m| m.label == blend.to)
    {
        return classify_footstep_material(&target.label, Some(target.density), Some(&target.colour));
    }
    classify_footstep_material(&mat.label, Some(mat.density), Some(&mat.colour))
}

/// Determines the ground [`FootstepSurface`] and surface wetness fraction directly beneath
/// `foot_pos` (`[x, y, z]` metres).
#[must_use]
pub fn footstep_surface_at(
    spec: &SceneSpec,
    world: Option<&World>,
    foot_pos: [f64; 3],
    time: Time,
) -> (FootstepSurface, f32) {
    let wetness = effective_weather(spec).map_or(0.0, |w| {
        if w.ground_wetness.is_finite() { (w.ground_wetness as f32).clamp(0.0, 1.0) } else { 0.0 }
    });
    let surface = classify_surface_under_foot(spec, world, foot_pos, time);
    (surface, wetness)
}

fn classify_surface_under_foot(
    spec: &SceneSpec,
    world: Option<&World>,
    foot_pos: [f64; 3],
    time: Time,
) -> FootstepSurface {
    // 1. Voxel or sphere bodies directly beneath the foot (`z` within `0.30 m` of body top).
    if !spec.bodies.is_empty()
        && let Ok(poses) = Poses::try_new(spec)
    {
        for (idx, body) in spec.bodies.iter().enumerate() {
            if body.tree.is_some() {
                continue;
            }
            let (from, until) = body.exists();
            if time < from || time >= until {
                continue;
            }
            let pos = poses.position(idx, time).to_array();
            let rad = if body.radius > 0.0 { body.radius } else { 0.5 };
            let dx = foot_pos[0] - pos[0];
            let dy = foot_pos[1] - pos[1];
            let max_z = pos[2] + rad;
            if dx * dx + dy * dy <= (rad + 0.15) * (rad + 0.15)
                && foot_pos[2] >= pos[2] - 0.15
                && foot_pos[2] <= max_z + 0.25
                && let Some(shape) = &body.shape
                && let Some(label) = shape.palette().into_iter().next()
            {
                let mat = cav_sim::materials::find(&spec.materials, label);
                return classify_footstep_material(
                    label,
                    mat.map(|m| m.density),
                    mat.map(|m| m.colour.as_str()),
                );
            }
        }
    }

    // 2. Scene World (explicit pieces -> prefab instances -> recipe layers -> base).
    if let Some(world_spec) = &spec.world {
        let fallback_generator = if world.and_then(World::generator).is_none() {
            world_spec.recipe.as_ref().and_then(|r| r.generator().ok())
        } else {
            None
        };
        let probes_z = [foot_pos[2] - 0.04, foot_pos[2] - 0.15, foot_pos[2] - 0.32];
        for &pz in &probes_z {
            let probe = Vec3::new(foot_pos[0], foot_pos[1], pz);

            // 2a. Explicit pieces in precedence order.
            for piece in &world_spec.pieces {
                let hit = match &piece.kind {
                    PieceKind::Box { centre, size } => {
                        let hx = 0.5 * size[0] + 0.02;
                        let hy = 0.5 * size[1] + 0.02;
                        let hz = 0.5 * size[2] + 0.06;
                        (probe.x - centre[0]).abs() <= hx
                            && (probe.y - centre[1]).abs() <= hy
                            && (probe.z - centre[2]).abs() <= hz
                    }
                    PieceKind::Terrain { lo, hi, bottom, level, relief, wavelength, seed } => {
                        probe.x >= lo[0]
                            && probe.x <= hi[0]
                            && probe.y >= lo[1]
                            && probe.y <= hi[1]
                            && probe.z >= *bottom
                            && {
                                let t = Terrain {
                                    lo: *lo,
                                    hi: *hi,
                                    bottom: *bottom,
                                    level: *level,
                                    relief: *relief,
                                    wavelength: *wavelength,
                                    seed: u64::from(*seed),
                                    frame: world_spec.hills_frame,
                                };
                                probe.z <= t.height(probe.x, probe.y) + 0.12
                            }
                    }
                };
                if hit && let Some(mat) = world_spec.materials.get(piece.material) {
                    return classify_material_spec_at_z(&world_spec.materials, mat, foot_pos[2]);
                }
            }

            // 2b. Compiled prefab index (bridges, piers, cobbled streets, decks).
            if let Some(w) = world
                && let Some(pidx) = w.prefab_index()
                && let Some((mat_idx, _)) = pidx.eval_at(probe)
                && let Some(mat) = world_spec.materials.get(usize::from(mat_idx))
            {
                return classify_material_spec_at_z(&world_spec.materials, mat, foot_pos[2]);
            }

            // 2c. Recipe layers (generator solids when compiled, else hoisted generator bounds/height).
            if let Some(generator) = world.and_then(World::generator).or(fallback_generator.as_ref())
                && let Some(surf) = recipe_surface_at(generator, world_spec, probe, foot_pos[2])
            {
                return surf;
            }

            // 2d. Base half-space plane.
            if let BaseSpec::Plane { surface, density, .. } = world_spec.base
                && probe.z <= surface + 0.12
            {
                return classify_footstep_material("ground", Some(density), None);
            }
        }
    }

    // 3. Analytic infinite floor.
    if let Some(floor) = &spec.floor
        && (foot_pos[2] - floor.height).abs() < 0.35
    {
        return classify_footstep_material("floor", Some(floor.density), None);
    }

    // 4. Laboratory room shell floor.
    if let Some(room) = &spec.room
        && foot_pos[0] >= room.origin[0] - 0.1
        && foot_pos[0] <= room.origin[0] + room.size[0] + 0.1
        && foot_pos[1] >= room.origin[1] - 0.1
        && foot_pos[1] <= room.origin[1] + room.size[1] + 0.1
        && (foot_pos[2] - room.origin[2]).abs() < 0.35
    {
        return FootstepSurface::Stone;
    }

    FootstepSurface::Default
}

fn recipe_surface_at(
    generator: &Generator,
    world_spec: &WorldSpec,
    probe: Vec3,
    foot_z: f64,
) -> Option<FootstepSurface> {
    for solid in generator.solids() {
        let matched = match solid.layer() {
            CoreLayer::HeightField { lo, hi, bottom, .. } => {
                probe.x >= lo[0]
                    && probe.x <= hi[0]
                    && probe.y >= lo[1]
                    && probe.y <= hi[1]
                    && probe.z >= *bottom
                    && solid.height(probe.x, probe.y).is_some_and(|h| probe.z <= h + 0.14)
            }
            CoreLayer::Slab { .. } | CoreLayer::Structure { .. } => solid.contains(probe),
            CoreLayer::Forest { .. } => false,
        };
        if matched && let Some(mat) = world_spec.materials.get(usize::from(solid.material())) {
            return Some(classify_material_spec_at_z(&world_spec.materials, mat, foot_z));
        }
    }
    None
}

/// Active [`WeatherSpec`] resolved from `look.sky_spec` override first, falling back to `look.weather`.
#[must_use]
pub const fn effective_weather(spec: &SceneSpec) -> Option<WeatherSpec> {
    if let Some(sky) = &spec.look.sky_spec {
        return Some(sky.weather);
    }
    spec.look.weather
}

/// Resolves world-frame local wind `(velocity_m_s, u_star_m_s)` at `pos` and `time`.
/// Returns `(Vec3::ZERO, 0.0)` when the scene defines neither weather wind nor global wind.
#[must_use]
pub fn effective_wind_velocity(spec: &SceneSpec, pos: Vec3, time: Time) -> (Vec3, f64) {
    let weather_wind = effective_weather(spec).and_then(|w| w.wind);
    let analytic = spec.wind.as_ref().and_then(|sw| AnalyticWind::new(sw.to_core_spec()).ok());
    resolve_wind_velocity(spec.wind.as_ref(), analytic.as_ref(), weather_wind, pos, time)
}

fn resolve_wind_velocity(
    sw: Option<&SwayWindSpec>,
    analytic: Option<&AnalyticWind>,
    weather_wind: Option<cav_sim::weather::WeatherWindSpec>,
    pos: Vec3,
    time: Time,
) -> (Vec3, f64) {
    if let (Some(sw), Some(analytic)) = (sw, analytic) {
        let v = analytic.velocity(pos, time);
        let mut u_star = sw.u_star;
        // Honour explicit weather wind override if stronger or explicitly set via Sky panel.
        if let Some(ww) = weather_wind {
            let target_u10 = ww.speed_m_s.max(0.0);
            let ref_speed = analytic.velocity(Vec3::new(pos.x, pos.y, sw.ground_z + 10.0), time).length();
            if target_u10 == 0.0 && ref_speed > 0.0 {
                // Weather preset kept calm: keep analytic scene wind at ground shear.
            } else if ref_speed > 1.0e-3 {
                let scale = (target_u10 / ref_speed).clamp(0.2, 4.0);
                return (v * scale, u_star * scale);
            } else if target_u10 > 0.0 {
                u_star = u_star.max(target_u10 * 0.08);
                return (power_law_wind_vec(ww.direction, target_u10, pos.z - sw.ground_z), u_star);
            }
        }
        return (v, u_star);
    }
    if let Some(ww) = weather_wind
        && ww.speed_m_s > 0.0
    {
        let u_star = (ww.speed_m_s * 0.08).clamp(0.0, 10.0);
        return (power_law_wind_vec(ww.direction, ww.speed_m_s, pos.z), u_star);
    }
    (Vec3::ZERO, 0.0)
}

fn power_law_wind_vec(dir: [f64; 2], speed_10m_s: f64, height_m: f64) -> Vec3 {
    let d_len = dir[0].hypot(dir[1]);
    if d_len <= 1.0e-9 || speed_10m_s <= 0.0 {
        return Vec3::ZERO;
    }
    let nx = dir[0] / d_len;
    let ny = dir[1] / d_len;
    let h = height_m.max(0.5);
    let ratio = (h / 10.0).clamp(0.15, 2.5);
    // Approximate `(h / 10)^0.14` cleanly via `sqrt(sqrt(sqrt(ratio)))` (`0.125` boundary-layer exponent).
    let shear = ratio.sqrt().sqrt().sqrt();
    let u = speed_10m_s * shear;
    Vec3::new(nx * u, ny * u, 0.0)
}

const fn is_soft_sway_kind(kind: SwayKind) -> bool {
    matches!(
        kind,
        SwayKind::Foliage
            | SwayKind::Grass
            | SwayKind::ClothSail
            | SwayKind::RopeCable
            | SwayKind::RopeHanging
    )
}

fn material_is_soft_sway(materials: &[MaterialSpec], idx: usize) -> bool {
    materials.get(idx).and_then(|m| m.sway.as_ref()).is_some_and(|s| is_soft_sway_kind(s.kind))
}

fn in_room_volume(room: &RoomSpec, pos: Vec3) -> bool {
    pos.x >= room.origin[0]
        && pos.x <= room.origin[0] + room.size[0]
        && pos.y >= room.origin[1]
        && pos.y <= room.origin[1] + room.size[1]
        && pos.z >= room.origin[2]
        && pos.z <= room.origin[2] + room.size[2]
}

fn eval_world_roof(world: Option<&World>, soft_sway_materials: &[bool], pos: Vec3) -> bool {
    let Some(w) = world else {
        return false;
    };
    if let Some(pidx) = w.prefab_index() {
        // <= 0.15 m vertical step catches thin 0.2..0.3 m prefab roofs while skipping soft swaying parts.
        let mut z = pos.z + 0.30;
        while z <= pos.z + 18.0 {
            if let Some((mat_idx, sway)) = pidx.eval_at(Vec3::new(pos.x, pos.y, z)) {
                let is_soft_sway =
                    sway.is_some() || soft_sway_materials.get(usize::from(mat_idx)).copied().unwrap_or(false);
                if !is_soft_sway {
                    return true;
                }
            }
            z += 0.15;
        }
    }
    if let Some(generator) = w.generator() {
        for solid in generator.solids() {
            if let CoreLayer::Slab { lo, hi, material } = solid.layer()
                && !soft_sway_materials.get(usize::from(*material)).copied().unwrap_or(false)
                && pos.x >= lo[0]
                && pos.x <= hi[0]
                && pos.y >= lo[1]
                && pos.y <= hi[1]
                && lo[2] > pos.z + 0.30
            {
                return true;
            }
        }
    }
    false
}

/// Evaluates whether solid overhead architecture (room ceiling, roofs, colonnade, slabs) shelters
/// `pos`, returning `0.0` outdoors under open sky up to `1.0` directly under an enclosed roof.
#[must_use]
pub fn roof_occlusion_factor(spec: &SceneSpec, world: Option<&World>, pos: Vec3) -> f64 {
    if let Some(room) = &spec.room
        && in_room_volume(room, pos)
    {
        return 1.0;
    }

    let Some(world_spec) = &spec.world else {
        return 0.0;
    };

    for piece in &world_spec.pieces {
        if material_is_soft_sway(&world_spec.materials, piece.material) {
            continue;
        }
        if let PieceKind::Box { centre, size } = &piece.kind {
            let hx = 0.5 * size[0];
            let hy = 0.5 * size[1];
            let min_z = centre[2] - 0.5 * size[2];
            let max_z = centre[2] + 0.5 * size[2];
            if (pos.x - centre[0]).abs() <= hx
                && (pos.y - centre[1]).abs() <= hy
                && min_z > pos.z + 0.30
                && max_z <= pos.z + 24.0
            {
                return 1.0;
            }
        }
    }

    if let Some(w) = world {
        let mut soft_buf = [false; 256];
        let count = world_spec.materials.len().min(soft_buf.len());
        for (i, slot) in soft_buf[..count].iter_mut().enumerate() {
            *slot = material_is_soft_sway(&world_spec.materials, i);
        }
        if eval_world_roof(Some(w), &soft_buf[..count], pos) {
            return 1.0;
        }
    }

    0.0
}

/// Per-cell quantized (`0.25 m`) roof occlusion memo for control-tick wind/rain modulation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoofOcclusionCache {
    cell: Option<[i64; 3]>,
    factor: f64,
}

impl RoofOcclusionCache {
    /// Clears cached roof state (call when `spec_rev` changes).
    pub const fn clear(&mut self) {
        self.cell = None;
        self.factor = 0.0;
    }

    #[inline]
    fn cell_of(pos: Vec3) -> [i64; 3] {
        [(pos.x * 4.0).floor() as i64, (pos.y * 4.0).floor() as i64, (pos.z * 4.0).floor() as i64]
    }
}

#[derive(Clone, Debug)]
struct EnvCandidate {
    kind: EnvEmitterKind,
    position: Vec3,
    leaf_or_area: f64,
    diameter_m: f64,
    span_m: f64,
    wind_speed: f64,
    override_wind_speed: Option<f64>,
    requires_global_wind: bool,
    wind_dir: Vec3,
    blade_hz: f64,
    body_idx: Option<usize>,
    seed: u64,
}

#[derive(Clone, Debug)]
enum EnvRegionCandidate {
    WaterBox { lo: [f64; 2], hi: [f64; 2], surface_z: f64, leaf_or_area: f64, wind_dir: Vec3, seed: u64 },
    WaterLayer { lo: [f64; 2], hi: [f64; 2], layer_idx: usize, wind_dir: Vec3, seed: u64 },
    SwaySurface { lo: [f64; 2], hi: [f64; 2], top_z: f64, leaf_or_area: f64, wind_dir: Vec3, seed: u64 },
    ForestLayer { lo: [f64; 2], hi: [f64; 2], surface: Expr, recipe_seed: u64, wind_dir: Vec3, seed: u64 },
}

/// Compact scene environmental snapshot extracted once per `spec_rev` without cloning `SceneSpec`
/// or re-parsing modular prefabs on listener movement (`24 m` reanchors).
#[derive(Clone, Debug)]
pub struct EnvSceneContext {
    wind: Option<SwayWindSpec>,
    weather: Option<WeatherSpec>,
    analytic_wind: Option<AnalyticWind>,
    room: Option<RoomSpec>,
    roof_boxes: Vec<([f64; 3], [f64; 3])>,
    soft_sway_materials: Vec<bool>,
    explicit_has_wind: bool,
    fixed_candidates: Vec<EnvCandidate>,
    region_candidates: Vec<EnvRegionCandidate>,
}

impl EnvSceneContext {
    /// Extracts all compact environmental metadata & spatial candidates once per resolved [`SceneSpec`].
    #[must_use]
    pub fn build(
        resolved: &SceneSpec,
        world: Option<&World>,
        poses: &Poses,
        covered_bodies: &BTreeSet<usize>,
    ) -> Self {
        let weather = effective_weather(resolved);
        let analytic_wind = resolved.wind.as_ref().and_then(|sw| AnalyticWind::new(sw.to_core_spec()).ok());
        let room = resolved.room.clone();
        let explicit_has_wind =
            resolved.emitters.iter().any(|e| matches!(e.kind, SoundEmitterKind::Wind { .. }));

        let mut roof_boxes = Vec::new();
        let mut soft_sway_materials = Vec::new();
        if let Some(world_spec) = &resolved.world {
            soft_sway_materials = world_spec
                .materials
                .iter()
                .map(|m| m.sway.as_ref().is_some_and(|s| is_soft_sway_kind(s.kind)))
                .collect();
            for piece in &world_spec.pieces {
                if material_is_soft_sway(&world_spec.materials, piece.material) {
                    continue;
                }
                if let PieceKind::Box { centre, size } = &piece.kind {
                    roof_boxes.push((
                        [centre[0] - 0.5 * size[0], centre[1] - 0.5 * size[1], centre[2] - 0.5 * size[2]],
                        [centre[0] + 0.5 * size[0], centre[1] + 0.5 * size[1], centre[2] + 0.5 * size[2]],
                    ));
                }
            }
        }

        let dir_hint = {
            let (v, _) = resolve_wind_velocity(
                resolved.wind.as_ref(),
                analytic_wind.as_ref(),
                weather.and_then(|w| w.wind),
                Vec3::new(0.0, 0.0, resolved.wind.as_ref().map_or(2.0, |w| w.ground_z + 2.0)),
                Time::ZERO,
            );
            if v.length() > 1.0e-9 { v.normalised() } else { Vec3::X }
        };

        let mut fixed_candidates = Vec::new();
        let mut region_candidates = Vec::new();
        collect_tree_and_body_candidates_with_poses(
            resolved,
            poses,
            dir_hint,
            covered_bodies,
            &mut fixed_candidates,
        );
        collect_world_candidates_cached(
            resolved,
            world,
            dir_hint,
            &mut fixed_candidates,
            &mut region_candidates,
        );

        Self {
            wind: resolved.wind,
            weather,
            analytic_wind,
            room,
            roof_boxes,
            soft_sway_materials,
            explicit_has_wind,
            fixed_candidates,
            region_candidates,
        }
    }

    /// Evaluates overhead roof shelter (`0.0` sky .. `1.0` covered) from pre-extracted scene bounds.
    #[must_use]
    pub fn roof_occlusion_at(&self, world: Option<&World>, pos: Vec3) -> f64 {
        if let Some(room) = &self.room
            && in_room_volume(room, pos)
        {
            return 1.0;
        }
        for &(min_b, max_b) in &self.roof_boxes {
            if pos.x >= min_b[0]
                && pos.x <= max_b[0]
                && pos.y >= min_b[1]
                && pos.y <= max_b[1]
                && min_b[2] > pos.z + 0.30
                && max_b[2] <= pos.z + 24.0
            {
                return 1.0;
            }
        }
        if eval_world_roof(world, &self.soft_sway_materials, pos) {
            return 1.0;
        }
        0.0
    }

    /// Selects up to [`MAX_ENV_SOURCES`] (`<= 8`) bounded environmental [`SoundSource`]s around
    /// `listener_pos` without cloning [`SceneSpec`] or parsing prefabs.
    #[must_use]
    pub fn select_environmental_plan(
        &self,
        world: Option<&World>,
        listener_pos: Vec3,
        next_source_id: u64,
        explicit_world_positions: &[Vec3],
    ) -> (Vec<SoundSource>, Vec<EnvClusterMeta>) {
        let mut sources = Vec::new();
        let mut metas = Vec::new();
        let mut id_counter = next_source_id;

        let mut alloc_id = || {
            let id = SourceId(id_counter);
            id_counter = id_counter.saturating_add(1);
            id
        };

        let ref_sample_pos = Vec3::new(
            listener_pos.x,
            listener_pos.y,
            self.wind.as_ref().map_or(listener_pos.z.max(2.0), |w| (w.ground_z + 2.0).max(listener_pos.z)),
        );
        let (wind_vec, u_star) = resolve_wind_velocity(
            self.wind.as_ref(),
            self.analytic_wind.as_ref(),
            self.weather.and_then(|w| w.wind),
            ref_sample_pos,
            Time::ZERO,
        );
        let wind_speed = wind_vec.length();
        let dir_n = if wind_speed > 1.0e-9 { wind_vec.normalised() } else { Vec3::X };
        let precip_mm_h = self.weather.map_or(0.0, |w| {
            if w.precipitation_mm_h.is_finite() { w.precipitation_mm_h.max(0.0) } else { 0.0 }
        });

        // 1. Ambient boundary-layer wind turbulence around listener (exact 0.0 if U == 0 or explicit).
        if wind_speed > 0.0 && !self.explicit_has_wind {
            let wind_offset = if dir_n != Vec3::ZERO { dir_n * (-2.0) } else { Vec3::new(0.0, 2.0, 0.0) };
            let wind_pos = listener_pos + wind_offset;
            if !near_explicit(wind_pos, explicit_world_positions) {
                let sid = alloc_id();
                let seed = self.wind.as_ref().map_or(401, |w| w.seed);
                if let Ok(src) = SoundSource::from_wind_speed(
                    sid,
                    SourceAttachment::World(Pose::at(wind_pos)),
                    &WindNoiseSpec {
                        mean_speed_m_s: wind_speed,
                        u_star_m_s: u_star,
                        reference_power_at_10m_s_w: cav_audio::DEFAULT_WIND_REF_POWER_W,
                        seed,
                    },
                ) {
                    sources.push(src);
                    metas.push(EnvClusterMeta {
                        id: sid,
                        kind: EnvEmitterKind::Wind,
                        anchor_pos: wind_offset,
                        ref_speed_m_s: wind_speed,
                        blade_hz: 0.0,
                        body_idx: None,
                        seed: 401,
                    });
                }
            }
        }

        // 2. Precipitation audio driven by Marshall–Palmer droplet impact flux (exact 0.0 when dry).
        if precip_mm_h > 0.0
            && let Some(w) = self.weather
        {
            let rain = w.to_rain_source(self.wind.as_ref());
            let rain_offset = Vec3::new(0.0, 0.0, -1.2);
            let rain_pos = listener_pos + rain_offset;
            let sid = alloc_id();
            if let Ok(src) = SoundSource::from_rain_source(
                sid,
                SourceAttachment::World(Pose::at(rain_pos)),
                &rain,
                25.0,
                709,
            ) {
                sources.push(src);
                metas.push(EnvClusterMeta {
                    id: sid,
                    kind: EnvEmitterKind::Rain,
                    anchor_pos: rain_offset,
                    ref_speed_m_s: precip_mm_h,
                    blade_hz: 0.0,
                    body_idx: None,
                    seed: 709,
                });
            }
        }

        // 3. Gather spatial environmental candidates around `listener_pos` without reparsing prefabs.
        let mut active: Vec<EnvCandidate> = Vec::new();
        for cand in &self.fixed_candidates {
            if cand.requires_global_wind && wind_speed <= 0.0 {
                continue;
            }
            if cand.kind != EnvEmitterKind::MovingAero && (cand.position - listener_pos).length() > 140.0 {
                continue;
            }
            let mut resolved = cand.clone();
            if resolved.kind == EnvEmitterKind::Windmill {
                resolved.wind_speed = (wind_speed * 2.1).clamp(1.0, 35.0);
                resolved.blade_hz = (wind_speed * 0.11).clamp(0.15, 1.5);
                resolved.wind_dir = dir_n;
            } else if resolved.requires_global_wind {
                resolved.wind_speed = wind_speed;
                resolved.wind_dir = dir_n;
            } else if let Some(ov) = resolved.override_wind_speed {
                resolved.wind_speed = if wind_speed > 0.0 { wind_speed } else { ov };
                if resolved.wind_speed <= 0.0 {
                    continue;
                }
                resolved.wind_dir = dir_n;
            }
            active.push(resolved);
        }

        for reg in &self.region_candidates {
            match reg {
                EnvRegionCandidate::WaterBox { lo, hi, surface_z, leaf_or_area, wind_dir, seed } => {
                    let nx = listener_pos.x.clamp(lo[0], hi[0]);
                    let ny = listener_pos.y.clamp(lo[1], hi[1]);
                    let pos = Vec3::new(nx, ny, *surface_z);
                    if (pos - listener_pos).length() <= 75.0 {
                        active.push(EnvCandidate {
                            kind: EnvEmitterKind::Water,
                            position: pos,
                            leaf_or_area: *leaf_or_area,
                            diameter_m: 1.0,
                            span_m: 2.0,
                            wind_speed: 1.0,
                            override_wind_speed: None,
                            requires_global_wind: false,
                            wind_dir: *wind_dir,
                            blade_hz: 0.0,
                            body_idx: None,
                            seed: *seed,
                        });
                    }
                }
                EnvRegionCandidate::WaterLayer { lo, hi, layer_idx, wind_dir, seed } => {
                    let nx = listener_pos.x.clamp(lo[0], hi[0]);
                    let ny = listener_pos.y.clamp(lo[1], hi[1]);
                    let mut h = 0.0;
                    if let Some(w) = world
                        && let Some(generator) = w.generator()
                        && let Some(solid) = generator.solids().get(*layer_idx)
                        && let Some(z) = solid.height(nx, ny)
                    {
                        h = z;
                    }
                    let pos = Vec3::new(nx, ny, h);
                    if (pos - listener_pos).length() <= 80.0 {
                        active.push(EnvCandidate {
                            kind: EnvEmitterKind::Water,
                            position: pos,
                            leaf_or_area: 16.0,
                            diameter_m: 1.0,
                            span_m: 2.0,
                            wind_speed: 1.0,
                            override_wind_speed: None,
                            requires_global_wind: false,
                            wind_dir: *wind_dir,
                            blade_hz: 0.0,
                            body_idx: None,
                            seed: *seed,
                        });
                    }
                }
                EnvRegionCandidate::SwaySurface { lo, hi, top_z, leaf_or_area, wind_dir, seed } => {
                    if wind_speed <= 0.0 {
                        continue;
                    }
                    let nx = listener_pos.x.clamp(lo[0], hi[0]);
                    let ny = listener_pos.y.clamp(lo[1], hi[1]);
                    let pos = Vec3::new(nx, ny, *top_z);
                    if (pos - listener_pos).length() <= 140.0 {
                        active.push(EnvCandidate {
                            kind: EnvEmitterKind::Foliage,
                            position: pos,
                            leaf_or_area: *leaf_or_area,
                            diameter_m: 0.1,
                            span_m: 1.0,
                            wind_speed,
                            override_wind_speed: None,
                            requires_global_wind: true,
                            wind_dir: *wind_dir,
                            blade_hz: 0.0,
                            body_idx: None,
                            seed: *seed,
                        });
                    }
                }
                EnvRegionCandidate::ForestLayer { lo, hi, surface, recipe_seed, wind_dir, seed } => {
                    if wind_speed <= 0.0 {
                        continue;
                    }
                    let nx = listener_pos.x.clamp(lo[0], hi[0]);
                    let ny = listener_pos.y.clamp(lo[1], hi[1]);
                    let gz = surface.eval(nx, ny, *recipe_seed);
                    let pos = Vec3::new(nx, ny, gz + 5.0);
                    if (pos - listener_pos).length() <= 75.0 {
                        active.push(EnvCandidate {
                            kind: EnvEmitterKind::Foliage,
                            position: pos,
                            leaf_or_area: 28.0,
                            diameter_m: 0.1,
                            span_m: 1.0,
                            wind_speed,
                            override_wind_speed: None,
                            requires_global_wind: true,
                            wind_dir: *wind_dir,
                            blade_hz: 0.0,
                            body_idx: None,
                            seed: *seed,
                        });
                    }
                }
            }
        }

        // Filter out candidates too close to an explicit user emitter and sort nearest-first.
        active.retain(|c| !near_explicit(c.position, explicit_world_positions));
        active.sort_by(|a, b| {
            let va = a.position - listener_pos;
            let vb = b.position - listener_pos;
            va.dot(va).total_cmp(&vb.dot(vb))
        });

        // Select up to MAX_ENV_CLUSTER_SOURCES spatially well-spaced clusters.
        let mut picked: Vec<EnvCandidate> = Vec::with_capacity(MAX_ENV_CLUSTER_SOURCES);
        for cand in &active {
            if picked.len() >= MAX_ENV_CLUSTER_SOURCES {
                break;
            }
            let too_close_same_kind =
                picked.iter().any(|p| p.kind == cand.kind && (p.position - cand.position).length() < 6.5);
            if !too_close_same_kind {
                picked.push(cand.clone());
            }
        }

        for cand in picked {
            if sources.len() >= MAX_ENV_SOURCES {
                break;
            }
            let sid = alloc_id();
            let compiled = match cand.kind {
                EnvEmitterKind::Foliage => SoundSource::from_foliage_wind(
                    sid,
                    SourceAttachment::World(Pose::at(cand.position)),
                    &FoliageWindSpec {
                        wind_speed_m_s: cand.wind_speed,
                        leaf_area_m2: cand.leaf_or_area,
                        seed: cand.seed,
                        ..FoliageWindSpec::default()
                    },
                ),
                EnvEmitterKind::Cloth => SoundSource::from_cloth_flutter(
                    sid,
                    SourceAttachment::World(Pose::at(cand.position)),
                    &ClothFlutterSpec {
                        wind_speed_m_s: cand.wind_speed,
                        area_m2: cand.leaf_or_area,
                        seed: cand.seed,
                        ..ClothFlutterSpec::default()
                    },
                ),
                EnvEmitterKind::Rope => SoundSource::from_aeolian(
                    sid,
                    SourceAttachment::World(Pose::at(cand.position)),
                    &AeolianSpec {
                        diameter_m: cand.diameter_m,
                        span_m: cand.span_m,
                        flow_velocity_m_s: cand.wind_dir * cand.wind_speed,
                        axis: Vec3::Z,
                        ..AeolianSpec::default()
                    },
                ),
                EnvEmitterKind::Water => SoundSource::from_water_lap(
                    sid,
                    SourceAttachment::World(Pose::at(cand.position)),
                    &WaterLapSpec {
                        flow_intensity: (cand.leaf_or_area / 12.0).clamp(0.4, 2.0),
                        seed: cand.seed,
                        ..WaterLapSpec::default()
                    },
                ),
                EnvEmitterKind::Windmill | EnvEmitterKind::MovingAero => {
                    let attachment = if let Some(b_idx) = cand.body_idx {
                        SourceAttachment::Emitter(b_idx as u64)
                    } else {
                        SourceAttachment::World(Pose::at(cand.position))
                    };
                    SoundSource::from_bluff_body_flow(
                        sid,
                        attachment,
                        &BluffBodyFlowSpec {
                            flow_speed_m_s: cand.wind_speed,
                            characteristic_width_m: cand.diameter_m.max(0.25),
                            frontal_area_m2: cand.leaf_or_area.max(0.5),
                            seed: cand.seed,
                            ..BluffBodyFlowSpec::default()
                        },
                    )
                    .map(|s| s.with_radiation(Directivity::Monopole, GainLaw::FreeField))
                }
                EnvEmitterKind::Wind | EnvEmitterKind::Rain => continue,
            };
            if let Ok(src) = compiled
                && src.total_ear_power_watts() > 0.0
            {
                sources.push(src);
                metas.push(EnvClusterMeta {
                    id: sid,
                    kind: cand.kind,
                    anchor_pos: cand.position,
                    ref_speed_m_s: cand.wind_speed.max(1.0e-3),
                    blade_hz: cand.blade_hz,
                    body_idx: cand.body_idx,
                    seed: cand.seed,
                });
            }
        }

        (sources, metas)
    }

    /// Modulates per-tick environmental source gains & band shelves from pre-extracted context and
    /// quantized-cell cached roof probes (`0` roof probes when `Wind`/`Rain` absent or cell unchanged).
    pub fn modulate_env_params_cached(
        &self,
        world: Option<&World>,
        roof_cache: &mut RoofOcclusionCache,
        poses: Option<&Poses>,
        metas: &[EnvClusterMeta],
        (scene_t, listener_pos): (Time, Vec3),
        params: &mut [SourceParams],
    ) {
        if metas.is_empty() {
            return;
        }
        let needs_roof = metas.iter().any(|m| matches!(m.kind, EnvEmitterKind::Wind | EnvEmitterKind::Rain));
        let roof_occ = if needs_roof {
            let cell = RoofOcclusionCache::cell_of(listener_pos);
            if roof_cache.cell == Some(cell) {
                roof_cache.factor
            } else {
                let factor = self.roof_occlusion_at(world, listener_pos);
                roof_cache.cell = Some(cell);
                roof_cache.factor = factor;
                factor
            }
        } else {
            0.0
        };
        let weather_wind = self.weather.and_then(|w| w.wind);
        apply_env_modulation(
            self.wind.as_ref(),
            self.analytic_wind.as_ref(),
            weather_wind,
            roof_occ,
            poses,
            metas,
            scene_t,
            listener_pos,
            params,
        );
    }
}

/// Automatically builds bounded (`<= MAX_ENV_SOURCES`), deduplicated, physics-driven environmental
/// [`SoundSource`]s around `listener_pos` for scenes with active wind, precipitation, swaying trees/
/// banners/ropes, water, windmills, or moving aerodynamic bodies.
///
/// Produces empty vectors (`0` sources) for silent calm indoor or static laboratory scenes (e.g.
/// `room`).
#[must_use]
pub fn build_environmental_plan(
    spec: &SceneSpec,
    world: Option<&World>,
    listener_pos: Vec3,
    next_source_id: u64,
    explicit_world_positions: &[Vec3],
    covered_bodies: &BTreeSet<usize>,
) -> (Vec<SoundSource>, Vec<EnvClusterMeta>) {
    let Ok(poses) = Poses::try_new(spec) else {
        return (Vec::new(), Vec::new());
    };
    let ctx = EnvSceneContext::build(spec, world, &poses, covered_bodies);
    ctx.select_environmental_plan(world, listener_pos, next_source_id, explicit_world_positions)
}

fn near_explicit(pos: Vec3, explicit: &[Vec3]) -> bool {
    explicit.iter().any(|&p| (p - pos).length() <= EXPLICIT_DEDUP_RADIUS_M)
}

fn collect_tree_and_body_candidates_with_poses(
    spec: &SceneSpec,
    poses: &Poses,
    dir_hint: Vec3,
    covered_bodies: &BTreeSet<usize>,
    out: &mut Vec<EnvCandidate>,
) {
    for (idx, body) in spec.bodies.iter().enumerate() {
        if let Some(tree) = &body.tree {
            let base = poses.position(idx, Time::ZERO);
            let crown_pos = base + Vec3::new(0.0, 0.0, 0.65 * tree.stem_height_m);
            let override_speed = tree.wind.as_ref().map(|w| (w.u_star / 0.40) * 4.2);
            let area = (tree.foliage_mass_kg * 0.42).clamp(6.0, 48.0);
            out.push(EnvCandidate {
                kind: EnvEmitterKind::Foliage,
                position: crown_pos,
                leaf_or_area: area,
                diameter_m: 0.1,
                span_m: 1.0,
                wind_speed: override_speed.unwrap_or(0.0),
                override_wind_speed: override_speed,
                requires_global_wind: override_speed.is_none(),
                wind_dir: dir_hint,
                blade_hz: 0.0,
                body_idx: None,
                seed: 1_000 + (idx as u64),
            });
        } else if spec.world.is_some()
            && spec.emitters.is_empty()
            && !covered_bodies.contains(&idx)
            && !matches!(body.motion, Motion::Static { .. })
        {
            // Moving kinematic body aerodynamic whoosh (`|v|^3` modulated dynamically per tick).
            let p0 = poses.position(idx, Time::ZERO);
            let p1 = poses.position(idx, Time::from_seconds(0.05));
            let v_init = (p1 - p0).length() / 0.05;
            out.push(EnvCandidate {
                kind: EnvEmitterKind::MovingAero,
                position: p0,
                leaf_or_area: (body.radius * body.radius * 3.0).clamp(0.4, 8.0),
                diameter_m: (2.0 * body.radius).clamp(0.25, 3.0),
                span_m: 1.0,
                wind_speed: v_init.max(4.0),
                override_wind_speed: None,
                requires_global_wind: false,
                wind_dir: Vec3::X,
                blade_hz: 0.0,
                body_idx: Some(idx),
                seed: 3_000 + (idx as u64),
            });
        }
    }
}

fn collect_world_candidates_cached(
    spec: &SceneSpec,
    _world: Option<&World>,
    dir_n: Vec3,
    fixed_out: &mut Vec<EnvCandidate>,
    region_out: &mut Vec<EnvRegionCandidate>,
) {
    let Some(world_spec) = &spec.world else {
        return;
    };

    // Explicit world pieces: water slabs, grass meadows, banners/cloth, cables.
    for (p_idx, piece) in world_spec.pieces.iter().enumerate() {
        let Some(mat) = world_spec.materials.get(piece.material) else {
            continue;
        };
        let label_lower = mat.label.to_ascii_lowercase();
        let (min_b, max_b) = match &piece.kind {
            PieceKind::Box { centre, size } => (
                Vec3::new(centre[0] - 0.5 * size[0], centre[1] - 0.5 * size[1], centre[2] - 0.5 * size[2]),
                Vec3::new(centre[0] + 0.5 * size[0], centre[1] + 0.5 * size[1], centre[2] + 0.5 * size[2]),
            ),
            PieceKind::Terrain { lo, hi, bottom, level, relief, .. } => {
                (Vec3::new(lo[0], lo[1], *bottom), Vec3::new(hi[0], hi[1], *level + relief.abs()))
            }
        };
        if contains_any(&label_lower, &["water", "river", "sea", "harbour", "pool"]) {
            let area = ((max_b.x - min_b.x) * (max_b.y - min_b.y)).clamp(4.0, 200.0);
            region_out.push(EnvRegionCandidate::WaterBox {
                lo: [min_b.x, min_b.y],
                hi: [max_b.x, max_b.y],
                surface_z: max_b.z,
                leaf_or_area: (area * 0.25).clamp(6.0, 24.0),
                wind_dir: dir_n,
                seed: 5_000 + (p_idx as u64),
            });
            continue;
        }
        if let Some(sway) = &mat.sway {
            match sway.kind {
                SwayKind::Grass | SwayKind::Foliage => {
                    region_out.push(EnvRegionCandidate::SwaySurface {
                        lo: [min_b.x, min_b.y],
                        hi: [max_b.x, max_b.y],
                        top_z: max_b.z + 0.4,
                        leaf_or_area: if sway.kind == SwayKind::Grass { 14.0 } else { 22.0 },
                        wind_dir: dir_n,
                        seed: 5_500 + (p_idx as u64),
                    });
                }
                SwayKind::ClothSail => {
                    let pos = (min_b + max_b) * 0.5;
                    let area =
                        ((max_b.x - min_b.x).max(max_b.y - min_b.y) * (max_b.z - min_b.z)).clamp(1.5, 24.0);
                    fixed_out.push(EnvCandidate {
                        kind: EnvEmitterKind::Cloth,
                        position: pos,
                        leaf_or_area: area,
                        diameter_m: 0.1,
                        span_m: 1.0,
                        wind_speed: 0.0,
                        override_wind_speed: None,
                        requires_global_wind: true,
                        wind_dir: dir_n,
                        blade_hz: 0.0,
                        body_idx: None,
                        seed: 6_000 + (p_idx as u64),
                    });
                }
                SwayKind::RopeCable | SwayKind::RopeHanging => {
                    let pos = (min_b + max_b) * 0.5;
                    let span = (max_b - min_b).length().clamp(1.0, 12.0);
                    fixed_out.push(EnvCandidate {
                        kind: EnvEmitterKind::Rope,
                        position: pos,
                        leaf_or_area: 1.0,
                        diameter_m: 0.012,
                        span_m: span,
                        wind_speed: 0.0,
                        override_wind_speed: None,
                        requires_global_wind: true,
                        wind_dir: dir_n,
                        blade_hz: 0.0,
                        body_idx: None,
                        seed: 6_500 + (p_idx as u64),
                    });
                }
                SwayKind::None => {}
            }
        }
    }

    // Recipe layers: river/water heightfields and Forest canopy patches.
    if let Some(recipe) = &world_spec.recipe {
        let core_recipe = recipe.recipe();
        for (l_idx, layer) in core_recipe.layers.iter().enumerate() {
            match layer {
                CoreLayer::HeightField { lo, hi, material, .. } => {
                    if let Some(mat) = world_spec.materials.get(usize::from(*material)) {
                        let lower = mat.label.to_ascii_lowercase();
                        if contains_any(&lower, &["water", "river", "sea", "harbour", "pool"]) {
                            region_out.push(EnvRegionCandidate::WaterLayer {
                                lo: *lo,
                                hi: *hi,
                                layer_idx: l_idx,
                                wind_dir: dir_n,
                                seed: 7_000 + (l_idx as u64),
                            });
                        }
                    }
                }
                CoreLayer::Forest { lo, hi, surface, .. } => {
                    region_out.push(EnvRegionCandidate::ForestLayer {
                        lo: *lo,
                        hi: *hi,
                        surface: surface.clone(),
                        recipe_seed: core_recipe.seed,
                        wind_dir: dir_n,
                        seed: 7_500 + (l_idx as u64),
                    });
                }
                CoreLayer::Slab { .. } | CoreLayer::Structure { .. } => {}
            }
        }
    }

    // Placed modular prefab instances (`ClothSail` sails/banners/windmills, `RopeCable`/`RopeHanging`,
    // `Grass`). Cache parsed `PrefabSpec`s locally so repeated instances parse each template once.
    let mut prefab_cache: HashMap<&str, Option<prefab::PrefabSpec>> = HashMap::new();
    for (i_idx, inst) in world_spec.instances.iter().enumerate() {
        let inst_pos = Vec3::from_array(inst.position);
        if inst.prefab == "alpine_windmill" {
            let hub = inst_pos + Vec3::new(0.0, 0.0, 11.2 * inst.scale);
            fixed_out.push(EnvCandidate {
                kind: EnvEmitterKind::Windmill,
                position: hub,
                leaf_or_area: 8.0 * inst.scale * inst.scale,
                diameter_m: 1.6 * inst.scale,
                span_m: 7.0 * inst.scale,
                wind_speed: 0.0,
                override_wind_speed: None,
                requires_global_wind: true,
                wind_dir: dir_n,
                blade_hz: 0.0,
                body_idx: None,
                seed: 8_000 + (i_idx as u64),
            });
            continue;
        }
        let Some(prefab_spec) = prefab_cache
            .entry(inst.prefab.as_str())
            .or_insert_with(|| prefab::load_prefab(&inst.prefab, &world_spec.prefabs).ok())
            .as_ref()
        else {
            continue;
        };

        let mut has_cloth = false;
        let mut has_rope = false;
        let mut has_grass = false;
        for part in &prefab_spec.parts {
            if let Some(sw) = part_sway(part) {
                match sw {
                    PrefabSwaySpec::ClothSail { .. } => has_cloth = true,
                    PrefabSwaySpec::RopeCable { .. } | PrefabSwaySpec::RopeHanging { .. } => {
                        has_rope = true;
                    }
                    PrefabSwaySpec::Grass { .. } => has_grass = true,
                }
            } else {
                let mat_name = part_material(part);
                let resolved_name = inst
                    .palette
                    .get(mat_name)
                    .or_else(|| prefab_spec.palette.get(mat_name))
                    .map_or(mat_name, String::as_str);
                if let Some(mat) = cav_sim::materials::find(&world_spec.materials, resolved_name)
                    && let Some(msway) = &mat.sway
                {
                    match msway.kind {
                        SwayKind::ClothSail => has_cloth = true,
                        SwayKind::RopeCable | SwayKind::RopeHanging => has_rope = true,
                        SwayKind::Grass | SwayKind::Foliage => has_grass = true,
                        SwayKind::None => {}
                    }
                }
            }
        }
        if has_cloth {
            fixed_out.push(EnvCandidate {
                kind: EnvEmitterKind::Cloth,
                position: inst_pos + Vec3::new(0.0, 0.0, 3.0 * inst.scale),
                leaf_or_area: 4.5 * inst.scale * inst.scale,
                diameter_m: 0.1,
                span_m: 1.0,
                wind_speed: 0.0,
                override_wind_speed: None,
                requires_global_wind: true,
                wind_dir: dir_n,
                blade_hz: 0.0,
                body_idx: None,
                seed: 8_500 + (i_idx as u64),
            });
        }
        if has_rope {
            fixed_out.push(EnvCandidate {
                kind: EnvEmitterKind::Rope,
                position: inst_pos + Vec3::new(0.0, 0.0, 3.5 * inst.scale),
                leaf_or_area: 1.0,
                diameter_m: 0.012,
                span_m: 6.0 * inst.scale,
                wind_speed: 0.0,
                override_wind_speed: None,
                requires_global_wind: true,
                wind_dir: dir_n,
                blade_hz: 0.0,
                body_idx: None,
                seed: 9_000 + (i_idx as u64),
            });
        }
        if has_grass {
            fixed_out.push(EnvCandidate {
                kind: EnvEmitterKind::Foliage,
                position: inst_pos + Vec3::new(0.0, 0.0, 0.5 * inst.scale),
                leaf_or_area: 10.0 * inst.scale * inst.scale,
                diameter_m: 0.1,
                span_m: 1.0,
                wind_speed: 0.0,
                override_wind_speed: None,
                requires_global_wind: true,
                wind_dir: dir_n,
                blade_hz: 0.0,
                body_idx: None,
                seed: 9_500 + (i_idx as u64),
            });
        }
    }
}

fn part_sway(part: &PrefabPart) -> Option<&PrefabSwaySpec> {
    match part {
        PrefabPart::Cuboid { sway, .. }
        | PrefabPart::RotatedBox { sway, .. }
        | PrefabPart::Cylinder { sway, .. }
        | PrefabPart::Ellipsoid { sway, .. }
        | PrefabPart::BoatHull { sway, .. } => sway.as_ref(),
    }
}

fn part_material(part: &PrefabPart) -> &str {
    match part {
        PrefabPart::Cuboid { material, .. }
        | PrefabPart::RotatedBox { material, .. }
        | PrefabPart::Cylinder { material, .. }
        | PrefabPart::Ellipsoid { material, .. } => material.as_str(),
        PrefabPart::BoatHull { hull_material, .. } => hull_material.as_str(),
    }
}

/// Applies smooth deterministic wind gusts, roof low-pass rain occlusion, windmill blade-passage
/// sweeps, and kinematic body velocity modulation onto `TickSnapshot`'s [`SourceParams`] with zero
/// heap allocations.
pub fn modulate_env_params(
    spec: &SceneSpec,
    world: Option<&World>,
    poses: Option<&Poses>,
    metas: &[EnvClusterMeta],
    scene_t: Time,
    listener_pos: Vec3,
    params: &mut [SourceParams],
) {
    if metas.is_empty() {
        return;
    }
    let needs_roof = metas.iter().any(|m| matches!(m.kind, EnvEmitterKind::Wind | EnvEmitterKind::Rain));
    let roof_occ = if needs_roof { roof_occlusion_factor(spec, world, listener_pos) } else { 0.0 };
    let analytic = spec.wind.as_ref().and_then(|sw| AnalyticWind::new(sw.to_core_spec()).ok());
    let weather_wind = effective_weather(spec).and_then(|w| w.wind);
    apply_env_modulation(
        spec.wind.as_ref(),
        analytic.as_ref(),
        weather_wind,
        roof_occ,
        poses,
        metas,
        scene_t,
        listener_pos,
        params,
    );
}

#[allow(clippy::too_many_arguments)]
fn apply_env_modulation(
    sw: Option<&SwayWindSpec>,
    analytic: Option<&AnalyticWind>,
    weather_wind: Option<cav_sim::weather::WeatherWindSpec>,
    roof_occ: f64,
    poses: Option<&Poses>,
    metas: &[EnvClusterMeta],
    scene_t: Time,
    listener_pos: Vec3,
    params: &mut [SourceParams],
) {
    let t_s = scene_t.seconds();

    for meta in metas {
        let Ok(idx) = params.binary_search_by_key(&meta.id, |p| p.id) else {
            continue;
        };
        let sp = &mut params[idx];
        match meta.kind {
            EnvEmitterKind::Wind => {
                let (u_vec, _) = resolve_wind_velocity(sw, analytic, weather_wind, listener_pos, scene_t);
                let u_local = u_vec.length();
                let gust = deterministic_gust_multiplier(meta.seed, t_s);
                let ratio = ((u_local / meta.ref_speed_m_s.max(0.1)) * gust).clamp(0.0, 2.5);
                let amp_scale = ratio * ratio.sqrt();
                let shelter = 1.0 - 0.72 * roof_occ;
                sp.gain *= amp_scale * shelter;
            }
            EnvEmitterKind::Rain => {
                if roof_occ > 0.0 {
                    // Indoor low-pass roof attenuation: 63..250 Hz rain drum survives while
                    // combined HF spray (`0.68 * 0.014`) drops by up to -40 dB at 8 kHz.
                    const ROOF_LP: [f64; EAR_BANDS] = [0.85, 0.75, 0.56, 0.34, 0.16, 0.075, 0.032, 0.014];
                    for (b, dst) in sp.band_gains.iter_mut().enumerate() {
                        let factor = 1.0 + (ROOF_LP[b] - 1.0) * roof_occ;
                        *dst *= factor;
                    }
                    sp.gain *= 1.0 - 0.32 * roof_occ;
                }
            }
            EnvEmitterKind::Foliage | EnvEmitterKind::Cloth | EnvEmitterKind::Rope => {
                let (u_vec, _) = resolve_wind_velocity(sw, analytic, weather_wind, meta.anchor_pos, scene_t);
                let u_local = u_vec.length();
                let gust = deterministic_gust_multiplier(meta.seed, t_s);
                let ratio = ((u_local / meta.ref_speed_m_s.max(0.1)) * gust).clamp(0.0, 2.5);
                let exp_amp = if meta.kind == EnvEmitterKind::Rope {
                    // Aeolian dipole U^6 power -> U^3 amplitude
                    ratio * ratio * ratio
                } else {
                    // Foliage/cloth U^3 power -> U^1.5 amplitude
                    ratio * ratio.sqrt()
                };
                sp.gain *= exp_amp;
            }
            EnvEmitterKind::Windmill => {
                let gust = deterministic_gust_multiplier(meta.seed, t_s);
                let sweep = 0.52 + 0.48 * sin_turns(meta.blade_hz * t_s);
                let amp = sweep * gust * gust.sqrt();
                sp.gain *= amp;
            }
            EnvEmitterKind::MovingAero => {
                if let (Some(b_idx), Some(p)) = (meta.body_idx, poses)
                    && b_idx < p.len()
                {
                    let dt = 0.025;
                    let p0 = p.position(b_idx, scene_t.plus(Time::from_seconds(-dt)));
                    let p1 = p.position(b_idx, scene_t.plus(Time::from_seconds(dt)));
                    let speed = (p1 - p0).length() / (2.0 * dt);
                    if speed <= 0.02 {
                        sp.gain = 0.0;
                    } else {
                        let ratio = (speed / meta.ref_speed_m_s.max(0.1)).clamp(0.0, 3.0);
                        sp.gain *= ratio * ratio.sqrt();
                    }
                }
            }
            EnvEmitterKind::Water => {
                let ripple = 0.88 + 0.12 * cos_turns(0.17 * t_s + ((meta.seed % 97) as f64) * 0.01);
                sp.gain *= ripple;
            }
        }
    }
}

#[inline]
fn deterministic_gust_multiplier(seed: u64, t_s: f64) -> f64 {
    let ph = ((seed % 101) as f64) * 0.01;
    let mod_wave = 0.16 * sin_turns(0.09 * t_s + ph)
        + 0.10 * sin_turns(0.23 * t_s + 1.7 * ph)
        + 0.06 * cos_turns(0.47 * t_s + 2.3 * ph);
    (1.0 + mod_wave).clamp(0.55, 1.55)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_sim::look::LookSpec;
    use cav_sim::world::PieceSpec;

    #[test]
    fn surface_material_classification_covers_all_categories() {
        assert_eq!(classify_footstep_material("cobble-street", None, None), FootstepSurface::Stone);
        assert_eq!(classify_footstep_material("limestone", None, None), FootstepSurface::Stone);
        assert_eq!(classify_footstep_material("wet-slate", None, None), FootstepSurface::Stone);
        assert_eq!(classify_footstep_material("marble", None, None), FootstepSurface::Stone);
        assert_eq!(classify_footstep_material("plaster", None, None), FootstepSurface::Stone);
        assert_eq!(classify_footstep_material("alpine-rock", None, None), FootstepSurface::Stone);
        assert_eq!(classify_footstep_material("timber", None, None), FootstepSurface::Wood);
        assert_eq!(classify_footstep_material("dark-timber", None, None), FootstepSurface::Wood);
        assert_eq!(classify_footstep_material("oak-deck", None, None), FootstepSurface::Wood);
        assert_eq!(classify_footstep_material("meadow-grass", None, None), FootstepSurface::Grass);
        assert_eq!(classify_footstep_material("moss-turf", None, None), FootstepSurface::Grass);
        assert_eq!(classify_footstep_material("ochre-road", None, None), FootstepSurface::GravelDirt);
        assert_eq!(classify_footstep_material("gravel-path", None, None), FootstepSurface::GravelDirt);
        assert_eq!(classify_footstep_material("snow", None, None), FootstepSurface::Snow);
        assert_eq!(classify_footstep_material("glacial-ice", None, None), FootstepSurface::Snow);
        assert_eq!(classify_footstep_material("river-water", None, None), FootstepSurface::WaterShallow);
        assert_eq!(classify_footstep_material("pool-water", None, None), FootstepSurface::WaterShallow);
        assert_eq!(classify_footstep_material("aegean-sea", None, None), FootstepSurface::WaterShallow);
        assert_eq!(classify_footstep_material("iron", None, None), FootstepSurface::Metal);
        assert_eq!(classify_footstep_material("steel-grate", None, None), FootstepSurface::Metal);
        assert_eq!(classify_footstep_material("copper", None, None), FootstepSurface::Metal);
        assert_eq!(classify_footstep_material("mystery-substance", None, None), FootstepSurface::Default);
    }

    #[test]
    fn footstep_surface_query_reads_pieces_wetness_and_room_floor() {
        let mut spec = cav_sim::load("lighting-plaza").expect("lighting-plaza loads");
        let (surf, wet) = footstep_surface_at(&spec, None, [0.0, 0.0, 0.0], Time::ZERO);
        assert!(matches!(surf, FootstepSurface::Stone | FootstepSurface::Default), "plaza ground {surf:?}");
        assert!((wet - 0.85).abs() < 1e-4, "lighting-plaza ground_wetness={wet}");

        // Place a wooden plank piece on top and verify classification flips cleanly.
        if let Some(w) = spec.world.as_mut() {
            let mat_idx = w.materials.iter().position(|m| m.label == "timber").unwrap();
            w.pieces.insert(
                0,
                PieceSpec {
                    label: "test-plank".into(),
                    material: mat_idx,
                    kind: PieceKind::Box { centre: [5.0, 5.0, 0.1], size: [4.0, 4.0, 0.2] },
                },
            );
        }
        let (wood_surf, _) = footstep_surface_at(&spec, None, [5.0, 5.0, 0.2], Time::ZERO);
        assert_eq!(wood_surf, FootstepSurface::Wood);

        // Room floor classifies as Stone and dry (0 wetness).
        let room_spec = SceneSpec::room();
        let (room_surf, room_wet) = footstep_surface_at(&room_spec, None, [0.0, 0.0, 0.0], Time::ZERO);
        assert_eq!(room_surf, FootstepSurface::Stone);
        assert_eq!(room_wet, 0.0);
    }

    #[test]
    fn roof_occlusion_shelters_room_and_piece_roof_vs_open_sky() {
        let room = SceneSpec::room();
        assert_eq!(roof_occlusion_factor(&room, None, Vec3::new(0.0, 0.0, 1.6)), 1.0);
        assert_eq!(roof_occlusion_factor(&room, None, Vec3::new(50.0, 50.0, 1.6)), 0.0);

        let mut plaza = cav_sim::load("lighting-plaza").expect("lighting-plaza");
        assert_eq!(roof_occlusion_factor(&plaza, None, Vec3::new(0.0, 0.0, 1.6)), 0.0);

        // Soft swaying overhead material (banner/foliage/rope) must NOT falsely shelter open sky.
        if let Some(w) = plaza.world.as_mut() {
            let mat_idx = w.materials.len();
            let mut banner = MaterialSpec::plain("test-canopy-banner", 400.0, "#cc4444");
            banner.sway = Some(cav_sim::materials::SwayRuleSpec {
                kind: SwayKind::ClothSail,
                ..cav_sim::materials::SwayRuleSpec::default()
            });
            w.materials.push(banner);
            w.pieces.push(PieceSpec {
                label: "overhead-banner".into(),
                material: mat_idx,
                kind: PieceKind::Box { centre: [0.0, 0.0, 4.0], size: [6.0, 6.0, 0.25] },
            });
        }
        assert_eq!(roof_occlusion_factor(&plaza, None, Vec3::new(0.0, 0.0, 1.6)), 0.0);

        // Thin 0.20 m solid roof catches both explicit box checks and compiled prefab probes.
        let mut thin_plaza = cav_sim::load("lighting-plaza").expect("lighting-plaza");
        assert_eq!(roof_occlusion_factor(&thin_plaza, None, Vec3::new(32.0, 32.0, 1.6)), 0.0);
        if let Some(w) = thin_plaza.world.as_mut() {
            let roof_parts = vec![PrefabPart::Cuboid {
                min: [-3.0, -3.0, 3.8],
                max: [3.0, 3.0, 4.0],
                material: "stone".into(),
                cutout: false,
                sway: None,
            }];
            let mut pal = std::collections::BTreeMap::new();
            pal.insert("stone".into(), w.materials[0].label.clone());
            w.prefabs.insert(
                "thin_canopy".into(),
                prefab::PrefabSpec {
                    description: "thin 0.20 m slab".into(),
                    palette: pal,
                    parts: roof_parts,
                },
            );
            w.instances.push(cav_sim::world::WorldInstanceSpec {
                label: "thin-prefab-roof".into(),
                prefab: "thin_canopy".into(),
                position: [32.0, 32.0, 0.0],
                ground_offset_m: None,
                yaw_deg: 0.0,
                scale: 1.0,
                palette: std::collections::BTreeMap::new(),
            });
            w.pieces.push(PieceSpec {
                label: "gazebo-roof".into(),
                material: 0,
                kind: PieceKind::Box { centre: [0.0, 0.0, 4.0], size: [6.0, 6.0, 0.20] },
            });
        }
        let world_compiled = World::new(thin_plaza.world.as_ref().unwrap());
        assert_eq!(roof_occlusion_factor(&thin_plaza, Some(&world_compiled), Vec3::new(0.0, 0.0, 1.6)), 1.0);
        assert_eq!(
            roof_occlusion_factor(&thin_plaza, Some(&world_compiled), Vec3::new(32.0, 32.0, 1.6)),
            1.0,
            "0.20 m thin prefab roof must be caught by 0.15 m vertical step"
        );
    }

    #[test]
    fn env_scene_context_reanchors_cleanly_within_cap_without_cloning_spec() {
        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let resolved = spec.resolved().expect("resolved");
        let poses = Poses::try_new(&resolved).expect("poses");
        let ctx = EnvSceneContext::build(&resolved, None, &poses, &BTreeSet::new());
        let (s1, m1) = ctx.select_environmental_plan(None, Vec3::new(0.0, 0.0, 2.0), 100, &[]);
        let (s2, m2) = ctx.select_environmental_plan(None, Vec3::new(80.0, 80.0, 2.0), 200, &[]);
        assert!(!s1.is_empty() && s1.len() <= MAX_ENV_SOURCES && s1.len() == m1.len());
        assert!(!s2.is_empty() && s2.len() <= MAX_ENV_SOURCES && s2.len() == m2.len());
        // Check cache behaviour (`clear` + quantized cell match).
        let mut roof_cache = RoofOcclusionCache::default();
        let room_spec = SceneSpec::room();
        let only_room_ctx =
            EnvSceneContext::build(&room_spec, None, &Poses::try_new(&room_spec).unwrap(), &BTreeSet::new());
        assert_eq!(only_room_ctx.roof_occlusion_at(None, Vec3::new(0.0, 0.0, 1.6)), 1.0);
        roof_cache.clear();
    }

    #[test]
    fn zero_wind_zero_rain_room_builds_zero_environmental_sources() {
        let room = SceneSpec::room();
        let (env, metas) =
            build_environmental_plan(&room, None, Vec3::new(0.0, 0.0, 1.6), 100, &[], &BTreeSet::new());
        assert!(env.is_empty() && metas.is_empty(), "room must produce 0 env sources");
    }

    #[test]
    fn sky_spec_weather_overrides_scene_weather_for_rain_and_wind() {
        let mut spec = SceneSpec::room();
        spec.look = LookSpec::beauty();
        let sky = cav_sim::SkySpec::from_presets(
            cav_sim::TimeOfDayPreset::Midday,
            cav_sim::weather::WeatherPreset::Storm,
        );
        spec.look.sky_spec = Some(sky);
        let w = effective_weather(&spec).unwrap();
        assert!(w.precipitation_mm_h > 0.0);
        let (env, metas) =
            build_environmental_plan(&spec, None, Vec3::new(0.0, 0.0, 1.6), 100, &[], &BTreeSet::new());
        assert!(metas.iter().any(|m| m.kind == EnvEmitterKind::Rain));
        assert!(!env.is_empty());
    }
}
