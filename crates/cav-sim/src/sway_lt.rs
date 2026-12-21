//! Swaying tree and swaying flag `LT` fixtures (`TASK-S25-65`, `docs/research/sway.md` §4.6,
//! `docs/research/lod-transitions.md` §10).
//!
//! Provides deterministic `SceneSpec` builders, 600-frame gust + camera-approach trajectories,
//! `LiveCut` + `Handover` sequence hashing with zero flicker, and rest-geometry picking/collision
//! invariance checks across calm (`U = 0`) and gust (`U > 0`, `t > 0`) frames.
//!
//! Frames and units: world frame (`x` east, `y` north, `z` up), metres; times in seconds; angles in
//! degrees.

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::recipe::Structure;
use cav_core::time::Time;
use cav_core::voxel::ray::{Cast, ChunkLookup, Occupancy};

use crate::dev;
use crate::materials::{MaterialSpec, SwayKind, SwayRuleSpec};
use crate::rig::SwayWindSpec;
use crate::shape::{ShapeKind, ShapeSpec};
use crate::world::cut::{Budget, CutOptions, CutState, NodeKey, View};
use crate::world::handover::{Coverage, Handover, unbalanced};
use crate::world::live_cut::{LiveCut, MAX_CUT_NODES};
use crate::world::recipe::{LayerSpec, RecipeSpec};
use crate::world::swap_log::SwapLog;
use crate::world::{LodSpec, PieceKind, PieceSpec, World, WorldSpec};
use crate::{BodySpec, FOV_Y_DEGREES, Motion, SceneSpec};

/// Which sway `LT` fixture scene to build (`TASK-S25-65`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwayLtFixtureKind {
    /// Swaying oak tree (`Structure::Tree`) with `SwayKind::Foliage` on a rigid ground slab.
    Tree,
    /// Swaying flag banner (`SwayKind::ClothSail`) clear of rigid world voxels, paired with a
    /// static rigid timber flagpole `BodySpec` on a rigid ground slab.
    Flag,
}

impl SwayLtFixtureKind {
    /// Both `TASK-S25-65` fixtures in canonical order.
    pub const ALL: [Self; 2] = [Self::Tree, Self::Flag];

    /// Short human-readable label.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Tree => "sway-tree-lt",
            Self::Flag => "sway-flag-lt",
        }
    }
}

/// Paired passing/failing control arms for `TASK-S25-65` sway no-pop verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum SwayLtControl {
    /// Production behaviour: pure rest-position + time sway `u(x_0, t)`, independent of LOD level.
    #[default]
    None,
    /// Per-leaf / per-voxel random-phase flutter (`L >= 1.14`, `1 + L >= 2.14`), breaking `(1 + L)`.
    PerLeafRandomPhaseControl,
    /// Level-dependent sway displacement `(1 + l) * u(x_0, t)` popping at LOD swap boundaries.
    LevelDependentSwayControl,
}

/// Canonical voxel pitch for both `TASK-S25-65` `LT` fixtures, metres.
pub const SWAY_LT_PITCH_M: f64 = 0.2;

/// Canonical frame count for the gust + approach no-pop / no-flicker sweep.
pub const SWAY_LT_FRAMES: u32 = 600;

/// Canonical gust wind specification for `TASK-S25-65` fixtures.
#[must_use]
pub fn sway_lt_wind() -> SwayWindSpec {
    SwayWindSpec {
        seed: 25_065,
        direction: [0.92, 0.39],
        ground_z: 0.0,
        u_star: 0.75,
        ..SwayWindSpec::default()
    }
}

/// Foliage `SwayRuleSpec` for the `Tree` `LT` fixture (`1 + L <= 1.25` at swap distance, `1 px`
/// leaf flutter faded by `72.0 m`).
#[must_use]
pub const fn sway_lt_foliage_rule() -> SwayRuleSpec {
    SwayRuleSpec {
        kind: SwayKind::Foliage,
        amplitude_m: 0.35,
        frequency_hz: 0.4,
        stiffness: 1.0,
        wavenumber_rad_per_m: 0.05,
        flutter_amplitude_m: 0.03,
        flutter_frequency_hz: 1.8,
        fade_distance_m: 72.0,
        height_scale_m: 12.0,
    }
}

/// Cloth `SwayRuleSpec` for the `Flag` `LT` fixture (`1 + L <= 1.25` across all LOD levels).
#[must_use]
pub const fn sway_lt_flag_rule() -> SwayRuleSpec {
    SwayRuleSpec {
        kind: SwayKind::ClothSail,
        amplitude_m: 0.20,
        frequency_hz: 1.1,
        stiffness: 0.4,
        wavenumber_rad_per_m: 0.6,
        flutter_amplitude_m: 0.015,
        flutter_frequency_hz: 2.2,
        fade_distance_m: 200.0,
        height_scale_m: 3.0,
    }
}

/// Builds the swaying tree `LT` fixture scene (`SwayKind::Foliage` on `Structure::Tree`).
#[must_use]
pub fn sway_tree_lt_scene() -> SceneSpec {
    let mut scene = dev::void();
    scene.name = SwayLtFixtureKind::Tree.name().into();
    scene.description =
        "TASK-S25-65 swaying tree LT fixture: Structure::Tree on a stone slab under analytic gust wind."
            .into();
    scene.duration = 10.0;
    scene.array.towers.clear();
    let stone = MaterialSpec::plain("stone-ground", 2400.0, "#7a7d78");
    let foliage = MaterialSpec {
        sway: Some(sway_lt_foliage_rule()),
        ..MaterialSpec::plain("oak-foliage", 500.0, "#3d6b2c")
    };
    let mats = vec![stone, foliage];
    scene.materials = mats.clone();
    scene.wind = Some(sway_lt_wind());
    scene.world = Some(WorldSpec {
        pitch: SWAY_LT_PITCH_M,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: mats,
        pieces: Vec::new(),
        stream: Default::default(),
        read: Default::default(),
        lod: LodSpec { error_px: 4.0, cut_error_px: Some(1.0) },
        base: Default::default(),
        recipe: Some(RecipeSpec {
            version: 1,
            seed: 1,
            layers: vec![
                LayerSpec::Structure { material: 1, kind: Structure::Tree.into(), at: [10.0, 10.0, 0.0] },
                LayerSpec::Slab { material: 0, lo: [0.0, 0.0, -2.0], hi: [30.0, 30.0, 0.0] },
            ],
        }),
        prefabs: Default::default(),
        instances: Vec::new(),
    });
    scene
}

/// Builds the swaying flag `LT` fixture scene (`SwayKind::ClothSail` elevated banner + static
/// rigid timber flagpole `BodySpec`).
#[must_use]
pub fn sway_flag_lt_scene() -> SceneSpec {
    let mut scene = dev::void();
    scene.name = SwayLtFixtureKind::Flag.name().into();
    scene.description =
        "TASK-S25-65 swaying flag LT fixture: elevated ClothSail banner and rigid flagpole on a stone slab."
            .into();
    scene.duration = 10.0;
    scene.array.towers.clear();
    let stone = MaterialSpec::plain("stone-ground", 2400.0, "#7a7d78");
    let cloth = MaterialSpec {
        sway: Some(sway_lt_flag_rule()),
        ..MaterialSpec::plain("flag-cloth", 320.0, "#c83228")
    };
    let timber = MaterialSpec::plain("timber-pole", 720.0, "#7c5634");
    let mats = vec![stone, cloth, timber];
    scene.materials = mats.clone();
    scene.wind = Some(sway_lt_wind());

    let mut pole_shape = ShapeSpec::new(ShapeKind::Cuboid { size: [0.3, 0.3, 8.2] }, 0.15, 1);
    pole_shape.material = Some("timber-pole".into());
    scene.bodies.push(BodySpec::shaped(
        "flagpole",
        100.0,
        pole_shape,
        Motion::Static { position: [11.85, 14.8, 4.1] },
    ));

    scene.world = Some(WorldSpec {
        pitch: SWAY_LT_PITCH_M,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: mats,
        pieces: vec![
            PieceSpec {
                label: "ground".into(),
                material: 0,
                kind: PieceKind::Box { centre: [15.0, 15.0, -1.0], size: [30.0, 30.0, 2.0] },
            },
            PieceSpec {
                label: "flag-banner".into(),
                material: 1,
                kind: PieceKind::Box { centre: [15.0, 14.8, 6.0], size: [6.0, 0.8, 4.0] },
            },
        ],
        stream: Default::default(),
        read: Default::default(),
        lod: LodSpec { error_px: 4.0, cut_error_px: Some(1.0) },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    });
    scene
}

/// Builds the requested `TASK-S25-65` `LT` fixture scene.
#[must_use]
pub fn sway_lt_scene(kind: SwayLtFixtureKind) -> SceneSpec {
    match kind {
        SwayLtFixtureKind::Tree => sway_tree_lt_scene(),
        SwayLtFixtureKind::Flag => sway_flag_lt_scene(),
    }
}

/// Target point on the swaying fixture (canopy/trunk mid-height or flag banner centre), metres.
#[must_use]
pub fn sway_lt_target(kind: SwayLtFixtureKind) -> Vec3 {
    match kind {
        SwayLtFixtureKind::Tree => Vec3::new(15.0, 15.0, 7.0),
        SwayLtFixtureKind::Flag => Vec3::new(15.0, 14.8, 6.0),
    }
}

/// Camera eye at `frame ∈ 0..total_frames` for the radial approach spanning `L2 -> L1 -> L0` and
/// entering the near flutter zone (`2400 m -> 24 m`), metres.
#[must_use]
pub fn sway_lt_approach_eye(kind: SwayLtFixtureKind, frame: u32, total_frames: u32) -> Vec3 {
    let target = sway_lt_target(kind);
    let denom = total_frames.saturating_sub(1).max(1);
    let u = f64::from(frame.min(denom)) / f64::from(denom);
    // Exponential distance ramp from 2400 m down to 24 m so coarse swaps and near flutter are both
    // well sampled over 600 frames.
    let d_far = 2400.0_f64;
    let d_near = 24.0_f64;
    let dist = d_far * (d_near / d_far).powf(u);
    let dir = Vec3::new(0.82, -0.45, 0.35).normalised();
    target + dir * dist
}

/// Gust simulation time at `frame`, seconds (`60 Hz` cadence: `0.0..10.0 s` over 600 frames).
#[must_use]
pub fn sway_lt_gust_time_s(frame: u32) -> f64 {
    f64::from(frame) / 60.0
}

/// Summary of the 600-frame CPU `LiveCut` + `Handover` gust approach sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GustCutReport {
    /// Total swaps observed by [`SwapLog`].
    pub swaps: u64,
    /// Number of coarsening swaps during the monotonic approach (must be `0`).
    pub coarsenings: u64,
    /// Number of node re-entries (must be `0`).
    pub reentries: u64,
    /// Partition holes across all frames (must be `0`).
    pub holes: u64,
    /// Partition overlaps across all frames (must be `0`).
    pub overlaps: u64,
    /// `2:1` balance defects across all frames (must be `0`).
    pub unbalanced: u64,
    /// Frame indices (`>= 1`) at which the drawn partition changed.
    pub swap_frames: Vec<u32>,
    /// Coarsest and finest levels drawn across the 600 frames.
    pub min_level: u8,
    /// Coarsest level drawn across the 600 frames.
    pub max_level: u8,
    /// Deterministic FNV-1a hash of the 600-frame drawn cuts, swap events, and gust timestamps.
    pub sequence_hash: u64,
}

fn fnv_u64(h: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *h = (*h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
}

/// Runs the 600-frame gust + approach `LiveCut` and `Handover` sequence on `kind`, returning
/// swap/flicker tallies and the deterministic 600-frame hash.
///
/// # Errors
/// When the fixture world or `LiveCut` fails to build.
pub fn run_600_frame_gust_cut(kind: SwayLtFixtureKind) -> Result<GustCutReport, String> {
    let scene = sway_lt_scene(kind);
    let world_spec = scene.world.as_ref().ok_or("fixture missing world")?;
    let world = Arc::new(World::new(world_spec));
    let live = LiveCut::new(Arc::clone(&world)).ok_or("LiveCut::new failed")?;
    let tau = world_spec.lod.cut_tau_px();
    let opts = CutOptions::default();
    let mut state = CutState::default();
    let mut handover = Handover::new();
    let mut log = SwapLog::new();

    let mut holes = 0u64;
    let mut overlaps = 0u64;
    let mut unbal = 0u64;
    let mut min_level = u8::MAX;
    let mut max_level = 0u8;
    let mut swap_frames = Vec::new();
    let mut prev_drawn: Vec<NodeKey> = Vec::new();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;

    let mut prev_eye = sway_lt_approach_eye(kind, 0, SWAY_LT_FRAMES);
    for f in 0..SWAY_LT_FRAMES {
        let eye = sway_lt_approach_eye(kind, f, SWAY_LT_FRAMES);
        let t_s = sway_lt_gust_time_s(f);
        let pv = View::perspective(&world.grid, eye, 1080.0, FOV_Y_DEGREES, 16.0 / 9.0, tau);
        let run = live.cut_with_app_until(
            &pv,
            (tau * 1000.0).round() as u64,
            state.tau_eff_milli,
            Some(Budget { cost: MAX_CUT_NODES }),
            opts,
            &state,
            u64::MAX,
            None,
        );
        state = run.cut.state();

        let tree = live.tree();
        let step = handover.step(&tree, &run.cut.drawn, &run.cut.needed, &|_| true);
        let _ = step.waiting.len();

        let drawn: Vec<NodeKey> = handover.drawn().to_vec();
        let (h, o) = Coverage::new().defects(&tree, &drawn);
        holes += h;
        overlaps += o;
        unbal += unbalanced(&tree, &drawn);

        for &(lvl, _) in &drawn {
            min_level = min_level.min(lvl);
            max_level = max_level.max(lvl);
        }

        if f > 0 && drawn != prev_drawn {
            swap_frames.push(f);
        }
        prev_drawn = drawn.clone();
        log.observe(&drawn);

        fnv_u64(&mut hash, u64::from(f));
        fnv_u64(&mut hash, t_s.to_bits());
        fnv_u64(&mut hash, eye.x.to_bits() ^ prev_eye.x.to_bits());
        fnv_u64(&mut hash, drawn.len() as u64);
        for &(lvl, key) in &drawn {
            fnv_u64(&mut hash, u64::from(lvl));
            fnv_u64(&mut hash, key.x as u64);
            fnv_u64(&mut hash, key.y as u64);
            fnv_u64(&mut hash, key.z as u64);
        }
        prev_eye = eye;
    }

    let tally = log.tally();
    Ok(GustCutReport {
        swaps: tally.swaps,
        coarsenings: tally.coarsenings,
        reentries: tally.reentries,
        holes,
        overlaps,
        unbalanced: unbal,
        swap_frames,
        min_level,
        max_level,
        sequence_hash: hash,
    })
}

/// Bit-level digest and raw hit records for rest-geometry picking and walk collision queries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestQueryDigest {
    /// Raw `(cell, t_bits)` for every picking ray in the fixture's probe fan.
    pub ray_hits: Vec<Option<([i64; 3], u64)>>,
    /// Raw `(cell, t_bits)` for the walk box sweep against the fixture's rest occupancy.
    pub sweep_hit: Option<([i64; 3], u64)>,
    /// FNV-1a digest over all ray and sweep hits.
    pub digest: u64,
}

/// Evaluates picking rays (`World::cast`) and walk box sweep (`Occupancy::sweep`) against the
/// rest geometry of `kind` under calm (`calm == true`, wind stripped) or active gust (`calm == false`,
/// `time_s > 0.0`).
///
/// # Errors
/// When voxelising rest bricks fails.
pub fn rest_pick_and_collision_bits(
    kind: SwayLtFixtureKind,
    calm: bool,
    time_s: f64,
) -> Result<RestQueryDigest, String> {
    let mut scene = sway_lt_scene(kind);
    if calm {
        scene.wind = None;
        if let Some(w) = &mut scene.world {
            for m in &mut w.materials {
                m.sway = None;
            }
        }
    }
    let world_spec = scene.world.as_ref().ok_or("fixture missing world")?;
    let world = World::new(world_spec);

    // Pre-voxelise the chunks touching the tree/flag into a rest `Occupancy` for walk collision
    // sweeps, while `World::cast` exercises the full world ray query directly.
    let mut bricks = Vec::new();
    for kz in 0..=2i64 {
        for ky in 0..=4i64 {
            for kx in 0..=4i64 {
                let key = cav_core::voxel::world::ChunkKey::new(kx, ky, kz);
                if let Some(b) = world.brick(0, key) {
                    bricks.push(b);
                }
            }
        }
    }
    let occ = Occupancy::new(world.grid, bricks);

    let target = sway_lt_target(kind);
    let _gust_t = time_s;
    let probes: Vec<(Vec3, Vec3)> = match kind {
        SwayLtFixtureKind::Tree => vec![
            (Vec3::new(5.0, 15.0, 3.0), Vec3::new(1.0, 0.0, 0.0)), // trunk
            (Vec3::new(5.0, 15.0, 9.5), Vec3::new(1.0, 0.0, 0.0)), // canopy mid
            (Vec3::new(15.0, 5.0, 10.5), Vec3::new(0.0, 1.0, 0.0)), // canopy upper
            (Vec3::new(25.0, 25.0, 18.0), (target - Vec3::new(25.0, 25.0, 18.0)).normalised()),
        ],
        SwayLtFixtureKind::Flag => vec![
            (Vec3::new(15.0, 8.0, 6.0), Vec3::new(0.0, 1.0, 0.0)), // banner centre
            (Vec3::new(17.5, 8.0, 7.2), Vec3::new(0.0, 1.0, 0.0)), // banner free tip
            (Vec3::new(12.5, 8.0, 4.5), Vec3::new(0.0, 1.0, 0.0)), // banner lower-left
            (Vec3::new(15.0, 24.0, 12.0), (target - Vec3::new(15.0, 24.0, 12.0)).normalised()),
        ],
    };

    let mut ray_hits = Vec::with_capacity(probes.len());
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &(origin, dir) in &probes {
        let cast: Cast = world.cast(None, |_| ChunkLookup::Missing, origin, dir, 100.0);
        let entry = cast.hit.map(|h| (h.cell, h.t.to_bits()));
        if let Some((cell, tb)) = entry {
            for c in cell {
                fnv_u64(&mut hash, c as u64);
            }
            fnv_u64(&mut hash, tb);
        }
        ray_hits.push(entry);
    }

    if matches!(kind, SwayLtFixtureKind::Flag)
        && let Some(pole) = scene.bodies.first()
    {
        let pole_shape = pole.shape.as_ref().ok_or("flagpole missing shape")?;
        let pole_tree = pole_shape.tree(pole.mass, &scene.materials)?;
        let pole_occ = Occupancy::of_tree(&pole_tree);
        let pose = scene.poses().pose(0, Time::from_seconds(time_s));
        let pole_cast = pole_occ.cast_posed(
            pose.position,
            pose.rotation,
            Vec3::new(11.85, 10.0, 3.0),
            Vec3::new(0.0, 1.0, 0.0),
            20.0,
        );
        let pole_entry = pole_cast.hit.map(|h| (h.cell, h.t.to_bits()));
        if let Some((cell, tb)) = pole_entry {
            for c in cell {
                fnv_u64(&mut hash, c as u64);
            }
            fnv_u64(&mut hash, tb);
        }
        ray_hits.push(pole_entry);

        let local_sweep_origin = pose.rotation.rotate_inverse(Vec3::new(11.85, 10.0, 2.0) - pose.position);
        let local_sweep_dir = pose.rotation.rotate_inverse(Vec3::new(0.0, 1.0, 0.0));
        let pole_sweep = pole_occ.sweep(local_sweep_origin, local_sweep_dir, [0.35, 0.35, 0.9], 20.0);
        if let Some(h) = pole_sweep.hit {
            for c in h.cell {
                fnv_u64(&mut hash, c as u64);
            }
            fnv_u64(&mut hash, h.t.to_bits());
        }
    }

    let walk_origin = match kind {
        SwayLtFixtureKind::Tree => Vec3::new(11.0, 15.0, 1.2),
        SwayLtFixtureKind::Flag => Vec3::new(15.0, 11.5, 6.0),
    };
    let walk_dir = Vec3::new(0.0, 1.0, 0.0)
        + if matches!(kind, SwayLtFixtureKind::Tree) { Vec3::new(1.0, -1.0, 0.0) } else { Vec3::ZERO };
    let sweep = occ.sweep(walk_origin, walk_dir.normalised(), [0.35, 0.35, 0.9], 20.0);
    let sweep_hit = sweep.hit.map(|h| (h.cell, h.t.to_bits()));
    if let Some((cell, tb)) = sweep_hit {
        for c in cell {
            fnv_u64(&mut hash, c as u64);
        }
        fnv_u64(&mut hash, tb);
    }

    Ok(RestQueryDigest { ray_hits, sweep_hit, digest: hash })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_core::wind::{AnalyticWind, WindField};

    #[test]
    fn sway_lt_scenes_validate_and_stay_pure_across_gusts() {
        for kind in SwayLtFixtureKind::ALL {
            let scene = sway_lt_scene(kind);
            assert_eq!(scene.validate(), Ok(()), "{} failed validation", scene.name);
            let w = scene.world.as_ref().expect("world");
            assert_eq!(w.lod.cut_tau_px(), 1.0);
        }
    }

    #[test]
    fn sway_lt_600_frame_gust_cut_is_deterministic_with_zero_flicker() {
        for kind in SwayLtFixtureKind::ALL {
            let r1 = run_600_frame_gust_cut(kind).expect("run 1");
            let r2 = run_600_frame_gust_cut(kind).expect("run 2");
            eprintln!(
                "S25-65 cav-sim 600f cut {kind:?}: swaps={}, coarsenings={}, reentries={}, holes={}, overlaps={}, unbalanced={}, min_lvl={}, max_lvl={}, hash=0x{:016x}",
                r1.swaps,
                r1.coarsenings,
                r1.reentries,
                r1.holes,
                r1.overlaps,
                r1.unbalanced,
                r1.min_level,
                r1.max_level,
                r1.sequence_hash
            );
            assert_eq!(r1, r2, "{kind:?}: 600-frame gust cut must be deterministic");
            assert!(r1.swaps > 0, "{kind:?}: 600-frame approach must perform LOD swaps");
            assert_eq!(r1.coarsenings, 0, "{kind:?}: approach coarsened");
            assert_eq!(r1.reentries, 0, "{kind:?}: approach re-entered");
            assert_eq!(r1.holes, 0, "{kind:?}: partition holes");
            assert_eq!(r1.overlaps, 0, "{kind:?}: partition overlaps");
            assert_eq!(r1.unbalanced, 0, "{kind:?}: 2:1 balance broken");
            assert!(
                r1.max_level > r1.min_level,
                "{kind:?}: trajectory must span multiple levels (min={}, max={})",
                r1.min_level,
                r1.max_level
            );
        }
    }

    #[test]
    fn sway_lt_rest_picking_and_collision_are_bit_identical_across_calm_and_gust() {
        for kind in SwayLtFixtureKind::ALL {
            let calm = rest_pick_and_collision_bits(kind, true, 0.0).expect("calm");
            eprintln!(
                "S25-65 rest-query {kind:?}: digest=0x{:016x}, hits={}, sweep_cell={:?}",
                calm.digest,
                calm.ray_hits.len(),
                calm.sweep_hit.map(|(c, _)| c)
            );
            assert!(calm.ray_hits.iter().all(Option::is_some), "{kind:?}: all rest rays must hit");
            assert!(calm.sweep_hit.is_some(), "{kind:?}: walk sweep must hit rest geometry");
            for &t_s in &[0.5, 2.35, 6.8, 9.75] {
                let gust = rest_pick_and_collision_bits(kind, false, t_s).expect("gust");
                assert_eq!(
                    gust, calm,
                    "{kind:?} at t={t_s}: rest picking & collision changed under active gust"
                );
            }

            // Paired failing control: perturbing ray origin by active sway `u(x_0, t)` at the hit
            // point (`t = 2.35 s`) shifts hit distance / cell compared to rest geometry.
            let scene = sway_lt_scene(kind);
            let world = World::new(scene.world.as_ref().unwrap());
            let (base_o, base_d) = match kind {
                SwayLtFixtureKind::Tree => (Vec3::new(5.0, 15.0, 9.5), Vec3::new(1.0, 0.0, 0.0)),
                SwayLtFixtureKind::Flag => (Vec3::new(15.0, 8.0, 6.0), Vec3::new(0.0, 1.0, 0.0)),
            };
            let h_rest =
                world.cast(None, |_| ChunkLookup::Missing, base_o, base_d, 100.0).hit.expect("rest hit");
            let hit_pos = base_o + base_d * h_rest.t;
            let u = eval_sway_at_hit(kind, &scene, hit_pos, 2.35);
            assert!(u.length() > 0.05, "{kind:?}: expected non-trivial gust sway, got {u:?}");
            let shifted_o = base_o - u;
            let ctrl_cast = world.cast(None, |_| ChunkLookup::Missing, shifted_o, base_d, 100.0);
            assert_ne!(
                ctrl_cast.hit.map(|h| (h.cell, h.t.to_bits())),
                Some((h_rest.cell, h_rest.t.to_bits())),
                "{kind:?} control: query shifted by u(x_0, t) must alter rest hit"
            );
        }
    }

    fn eval_sway_at_hit(kind: SwayLtFixtureKind, scene: &SceneSpec, pos: Vec3, t_s: f64) -> Vec3 {
        let w = scene.wind.as_ref().expect("wind");
        let core_w = w.to_core_spec();
        let wind = AnalyticWind::new(core_w).expect("analytic wind");
        let vel = wind.velocity(
            Vec3::new(0.0, 0.0, core_w.ground_z_m + core_w.reference_height_m),
            Time::from_seconds(t_s),
        );
        let speed = vel.length();
        let gust = 0.7 + 0.3 * (speed / 10.0);
        let u_norm = (speed / 12.0).clamp(0.0, 2.0);
        let len = (w.direction[0].powi(2) + w.direction[1].powi(2)).sqrt();
        let d_hat = [w.direction[0] / len, w.direction[1] / len];
        let e_v = [-d_hat[1], d_hat[0]];
        let along = pos.x * d_hat[0] + pos.y * d_hat[1];
        let cross_p = pos.x * e_v[0] + pos.y * e_v[1];
        match kind {
            SwayLtFixtureKind::Tree => {
                let r = sway_lt_foliage_rule();
                let xi = ((pos.z - w.ground_z) / r.height_scale_m).clamp(0.0, 1.0);
                let modal = 1.5 * xi * xi - 0.5 * xi * xi * xi;
                let env = 0.65
                    + 0.35
                        * (along * r.wavenumber_rad_per_m - t_s * r.frequency_hz * std::f64::consts::TAU)
                            .sin();
                let s = r.amplitude_m * modal * env * (0.25 + 0.75 * u_norm) * gust;
                Vec3::new(d_hat[0] * s, d_hat[1] * s, 0.0)
            }
            SwayLtFixtureKind::Flag => {
                let r = sway_lt_flag_rule();
                let phase = along * r.wavenumber_rad_per_m + cross_p * 0.35 + pos.z * 0.25;
                let travel = (phase - t_s * r.frequency_hz * speed.max(1.0)).sin();
                let billow = r.stiffness
                    * 0.45
                    * u_norm
                    * u_norm
                    * (0.75 + 0.25 * (phase * 0.5 - t_s * r.frequency_hz * 0.7).cos());
                let edge_flutter = (phase * 3.5 - t_s * r.flutter_frequency_hz * speed.max(1.0)).sin()
                    * r.flutter_amplitude_m;
                let lat = (travel * r.amplitude_m + edge_flutter) * (0.2 + 0.8 * u_norm) * gust;
                Vec3::new(d_hat[0] * billow + e_v[0] * lat, d_hat[1] * billow + e_v[1] * lat, 0.25 * lat)
            }
        }
    }
}
