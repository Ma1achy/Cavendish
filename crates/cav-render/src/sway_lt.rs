//! CPU and shared helpers for `TASK-S25-65` sway no-pop fixtures (`docs/research/sway.md` §4.6,
//! `docs/research/lod-transitions.md` §10).
//!
//! Provides analytic Jacobian Lipschitz vs measured swap-error verification (`e_sway <= (1 + L) * e_rest`),
//! `PerLeafRandomPhaseControl` and `LevelDependentSwayControl` paired failing controls, the shared
//! `LT-10 (ii)` interior pixel diff detector, and the 600-frame CPU gust no-pop / deterministic hash
//! verifier.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::recipe::Structure;
use cav_core::time::Time;
use cav_core::voxel::coarse::CoarseCache;
use cav_core::voxel::coarse::mesh::{Mesher, evaluate_packed_vertex};
use cav_core::voxel::world::{ChunkCells, ChunkKey};
use cav_sim::materials::sway_rules;
use cav_sim::sway_lt::{
    SWAY_LT_FRAMES, SWAY_LT_PITCH_M, SwayLtControl, SwayLtFixtureKind, sway_lt_approach_eye,
    sway_lt_flag_rule, sway_lt_foliage_rule, sway_lt_gust_time_s, sway_lt_scene, sway_lt_target,
};
use cav_sim::world::World;
use cav_sim::world::cut::{Budget, CutOptions, CutState, NodeKey, View};
use cav_sim::world::handover::Handover;
use cav_sim::world::live_cut::{LiveCut, MAX_CUT_NODES};
use cav_sim::{DrawStyle, FOV_Y_DEGREES, NamedView, Projection, ViewSpec};

use crate::Camera;
use crate::sway::{
    ONE_PX_KAPPA, ONE_PX_SCALE, SwayRule, WindFrameState, angular_size_px, lipschitz_swap_multiplier,
    random_phase_flutter_control, sway_apply_level_control, sway_displace, sway_lipschitz_bound,
    sway_rules_table,
};
use crate::world::{Mesh, greedy_mesh_chunk_with_sway, sway_kinds_from_rules};

/// Summary of analytic Lipschitz bound and displaced swap error for one fixture and control.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwayLipschitzReport {
    /// Analytic Jacobian spectral-norm Lipschitz bound `L`.
    pub analytic_l: f32,
    /// Analytic `(1 + L)` swap multiplier.
    pub analytic_multiplier: f32,
    /// Maximum measured finite-difference / centroid-pair ratio `‖Δu‖ / ‖Δx_0‖`.
    pub measured_l: f32,
    /// Measured `(1 + L)` multiplier.
    pub measured_multiplier: f32,
    /// Maximum `‖u(x_0, t, l=1) - u(x_0, t, l=0)‖` across fixture points, metres.
    pub level_diff_m: f32,
    /// Maximum rest-geometry surface error between `L1` and `L2` coarse surfaces, metres.
    pub e_rest_m: f32,
    /// Maximum displaced surface error between `L1` and `L2` coarse surfaces, metres.
    pub e_sway_m: f32,
    /// Rest distance of the worst swap-ratio witness pair across fixture samples, metres.
    pub worst_pair_rest_m: f32,
    /// Displaced distance of the worst swap-ratio witness pair across fixture samples, metres.
    pub worst_pair_sway_m: f32,
    /// Worst-case corner projected level jump `κ · level_diff · s / swap_dist`, pixels.
    pub max_proj_jump_px: f32,
}

/// Summary of the 600-frame CPU gust + approach no-pop verification.
#[derive(Clone, Debug, PartialEq)]
pub struct CpuGustSwapResult {
    /// Number of LOD swap frames evaluated during the 600-frame sweep.
    pub swap_frames: usize,
    /// Worst interior pixel diff count (`> 2/255` outside `1 px` edge band) at any swap frame.
    pub worst_interior_diffs: usize,
    /// Worst projected vertex displacement across any swap frame, pixels.
    pub worst_proj_disp_px: f32,
    /// Deterministic FNV-1a hash across the 600-frame approach + gust + swap verification.
    pub sequence_hash: u64,
}

/// Samples rest-geometry coordinates across the swaying region of `kind` at `0.2 m` spacing,
/// plus dense interior samples (`~0.06 m` spacing, matching the `40,000`-point canopy crown) so
/// Lipschitz checks detect high-frequency per-leaf phase discontinuities cleanly.
#[must_use]
pub fn fixture_surface_samples(kind: SwayLtFixtureKind) -> Vec<[f32; 3]> {
    let mut pts = Vec::new();
    let step = SWAY_LT_PITCH_M;
    match kind {
        SwayLtFixtureKind::Tree => {
            let mut z = 0.5_f64;
            while z <= 12.6 {
                let mut y = 10.2_f64;
                while y <= 19.8 {
                    let mut x = 10.2_f64;
                    while x <= 19.8 {
                        if Structure::Tree.contains(x - 10.0, y - 10.0, z, 1) {
                            pts.push([x as f32, y as f32, z as f32]);
                        }
                        x += step;
                    }
                    y += step;
                }
                z += step;
            }
        }
        SwayLtFixtureKind::Flag => {
            let mut z = 4.1_f64;
            while z <= 7.9 {
                let mut y = 14.4_f64;
                while y <= 15.2 {
                    let mut x = 12.1_f64;
                    while x <= 17.9 {
                        pts.push([x as f32, y as f32, z as f32]);
                        x += step;
                    }
                    y += step;
                }
                z += step;
            }
        }
    }
    // Add deterministic dense crown/banner samples (`0.05..0.8 m` sub-cell pairs) to expose
    // cell-hashed random-phase flutter controls without altering smooth modal sway bounds.
    let mut rng = 0x517c_c1b7_2722_0a95_u64;
    let next_unit = |s: &mut u64| -> f32 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / ((1u32 << 24) as f32)
    };
    let mut dense = 0usize;
    while dense < 40_000 {
        let u = next_unit(&mut rng);
        let v = next_unit(&mut rng);
        let w = next_unit(&mut rng);
        let p = match kind {
            SwayLtFixtureKind::Tree => {
                let q0 = u * 2.0 - 1.0;
                let q1 = v * 2.0 - 1.0;
                let q2 = w * 2.0 - 1.0;
                if q0 * q0 + q1 * q1 + q2 * q2 > 1.0 {
                    continue;
                }
                [15.0 + 3.0 * q0, 15.0 + 3.0 * q1, 9.0 + 2.4 * q2]
            }
            SwayLtFixtureKind::Flag => [12.1 + 5.8 * u, 14.4 + 0.8 * v, 4.1 + 3.8 * w],
        };
        pts.push(p);
        dense += 1;
    }
    pts
}

fn fixture_rule(kind: SwayLtFixtureKind) -> SwayRule {
    match kind {
        SwayLtFixtureKind::Tree => SwayRule::from_spec(&sway_lt_foliage_rule()),
        SwayLtFixtureKind::Flag => SwayRule::from_spec(&sway_lt_flag_rule()),
    }
}

fn eval_field(
    kind: SwayLtFixtureKind,
    control: SwayLtControl,
    rule: SwayRule,
    wind: &WindFrameState,
    eye: [f32; 3],
    pos: [f32; 3],
    level: u32,
) -> [f32; 3] {
    let _ = kind;
    match control {
        SwayLtControl::None => sway_displace(pos, level, 0, rule, wind, eye, [0, 0]),
        SwayLtControl::PerLeafRandomPhaseControl => random_phase_flutter_control(pos, 0.03, 0.15),
        SwayLtControl::LevelDependentSwayControl => {
            sway_apply_level_control(sway_displace(pos, level, 0, rule, wind, eye, [0, 0]), level, true)
        }
    }
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn collect_surface_points(world: &World, level: u8, z_min: f32) -> Result<Vec<[f32; 3]>, String> {
    let mut cache = CoarseCache::new();
    let mut parents = BTreeMap::new();
    let mut mesher = Mesher::new();
    let mut out = Vec::new();
    let cell = world.grid.brick_side(level) as f32 / 32.0;
    let span = 2i64;
    for kz in -1..=span {
        for ky in -1..=span {
            for kx in -1..=span {
                let key = ChunkKey::new(kx, ky, kz);
                let Some((_, mesh)) =
                    world.coarse_surface_linked_cached(level, key, &mut cache, &mut parents, &mut mesher)?
                else {
                    continue;
                };
                let lo = world.grid.brick_lo_from(level, key, Vec3::ZERO);
                for v in mesh.vertices.iter().chain(&mesh.extra_vertices) {
                    let p = [
                        lo.x as f32 + v.position[0] * cell,
                        lo.y as f32 + v.position[1] * cell,
                        lo.z as f32 + v.position[2] * cell,
                    ];
                    if p[2] >= z_min {
                        out.push(p);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Evaluates the analytic Lipschitz bound `L`, empirical finite-difference `L`, level-independence,
/// and displaced `L1 <-> L2` surface swap error on `kind` under `control`.
///
/// # Errors
/// When coarse surface generation fails.
pub fn measure_sway_lipschitz_and_swap_error(
    kind: SwayLtFixtureKind,
    control: SwayLtControl,
    t_s: f64,
    swap_dist_m: f32,
) -> Result<SwayLipschitzReport, String> {
    let scene = sway_lt_scene(kind);
    let wind = WindFrameState::resolve(&scene, Time::from_seconds(t_s), Vec3::ZERO, true, 0.5);
    let rule = fixture_rule(kind);
    let (analytic_l, analytic_multiplier) = sway_lipschitz_bound(rule, &wind, swap_dist_m);

    let samples = fixture_surface_samples(kind);
    let eye = [
        sway_lt_target(kind).x as f32 + swap_dist_m * 0.82,
        sway_lt_target(kind).y as f32 - swap_dist_m * 0.45,
        sway_lt_target(kind).z as f32 + swap_dist_m * 0.35,
    ];

    let (_, mult_cells) = lipschitz_swap_multiplier(&samples, 0.8, 0.05, &|p| {
        eval_field(kind, control, rule, &wind, eye, p, 0)
    });
    let mut measured_l = mult_cells - 1.0;
    let mut level_diff_m = 0.0_f32;
    let mut worst_ratio = 0.0_f32;
    let mut worst_pair_rest_m = 0.0_f32;
    let mut worst_pair_sway_m = 0.0_f32;
    let mut check_pair = |p: [f32; 3], u_p: [f32; 3], q: [f32; 3]| {
        let d0 = dist3(p, q);
        if d0 > 0.05 {
            let u_q = eval_field(kind, control, rule, &wind, eye, q, 0);
            measured_l = measured_l.max(dist3(u_p, u_q) / d0);
            let d_sway = dist3(add3(p, u_p), add3(q, u_q));
            let r = d_sway / d0;
            if r > worst_ratio {
                worst_ratio = r;
                worst_pair_rest_m = d0;
                worst_pair_sway_m = d_sway;
            }
        }
    };
    let probe_count = samples.len().min(512);
    let step_idx = (samples.len() / probe_count.max(1)).max(1);
    for (idx, &p) in samples.iter().step_by(step_idx).enumerate() {
        let u0 = eval_field(kind, control, rule, &wind, eye, p, 0);
        let u1 = eval_field(kind, control, rule, &wind, eye, p, 1);
        level_diff_m = level_diff_m.max(dist3(u0, u1));
        for delta in [[0.051_f32, 0.0, 0.0], [0.0, 0.051, 0.0], [0.0, 0.0, 0.051]] {
            check_pair(p, u0, add3(p, delta));
        }
        for &q in samples.iter().step_by(step_idx).skip(idx + 1).take(16) {
            check_pair(p, u0, q);
        }
    }

    let world = World::new(scene.world.as_ref().ok_or("fixture missing world")?);
    let z_min = match kind {
        SwayLtFixtureKind::Tree => 0.8,
        SwayLtFixtureKind::Flag => 3.5,
    };
    let fine_pts = collect_surface_points(&world, 1, z_min)?;
    let coarse_pts = collect_surface_points(&world, 2, z_min)?;
    if fine_pts.is_empty() || coarse_pts.is_empty() {
        return Err(format!("{kind:?}: empty coarse surface points"));
    }

    let mut e_rest_m = 0.0_f32;
    let mut e_sway_m = 0.0_f32;
    for &pf in &fine_pts {
        let mut best_rest = f32::INFINITY;
        let mut nearest_pc = coarse_pts[0];
        for &pc in &coarse_pts {
            let d = dist3(pf, pc);
            if d < best_rest {
                best_rest = d;
                nearest_pc = pc;
            }
        }
        e_rest_m = e_rest_m.max(best_rest);
        let uf = eval_field(kind, control, rule, &wind, eye, pf, 1);
        let uc = eval_field(kind, control, rule, &wind, eye, nearest_pc, 2);
        let d_sway = dist3(add3(pf, uf), add3(nearest_pc, uc));
        e_sway_m = e_sway_m.max(d_sway);
    }

    let max_proj_jump_px = angular_size_px(level_diff_m, swap_dist_m);
    Ok(SwayLipschitzReport {
        analytic_l,
        analytic_multiplier,
        measured_l,
        measured_multiplier: 1.0 + measured_l,
        level_diff_m,
        e_rest_m,
        e_sway_m,
        worst_pair_rest_m,
        worst_pair_sway_m,
        max_proj_jump_px,
    })
}

fn compute_edge_mask(rgba: &[u8], depth: &[f32], size: [u32; 2]) -> Vec<bool> {
    let [w, h] = size;
    let mut edges = vec![false; depth.len()];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let i = (y as u32 * w + x as u32) as usize;
            let d = depth[i];
            let b = i * 4;
            let mut edge = false;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = (x + dx).clamp(0, w as i32 - 1) as u32;
                    let ny = (y + dy).clamp(0, h as i32 - 1) as u32;
                    let ni = (ny * w + nx) as usize;
                    let nd = depth[ni];
                    let nb = ni * 4;
                    let rgb_edge = (0..3).any(|c| rgba[b + c].abs_diff(rgba[nb + c]) > 4);
                    if (d == 0.0) != (nd == 0.0) || (d - nd).abs() > 0.08 * d.max(nd) || rgb_edge {
                        edge = true;
                    }
                }
            }
            edges[i] = edge;
        }
    }
    edges
}

/// Counts pixels with non-sky depth (`depth > 0`) lying farther than `1 px` from any silhouette,
/// depth, or RGB edge (`> 4/255`), guarding against vacuous zero-interior `LT-10 (ii)` checks.
#[must_use]
pub fn count_non_sky_interior_pixels(rgba: &[u8], depth: &[f32], size: [u32; 2]) -> usize {
    let [w, h] = size;
    if w < 3 || h < 3 {
        return 0;
    }
    let edges = compute_edge_mask(rgba, depth, size);
    let mut count = 0usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = (y * w + x) as usize;
            if depth[i] <= 0.0 {
                continue;
            }
            let near_edge = (-1i32..=1).any(|dy| {
                (-1i32..=1).any(|dx| {
                    let ni = ((y as i32 + dy) as u32 * w + (x as i32 + dx) as u32) as usize;
                    edges[ni]
                })
            });
            if !near_edge {
                count += 1;
            }
        }
    }
    count
}

/// Counts pixels differing by `> 2/255` in any RGB channel that lie farther than `1 px` from any
/// silhouette, depth, or RGB edge of either image (`LT-10 (ii)`).
#[must_use]
pub fn count_interior_pixel_diffs_rgba(
    rgba_a: &[u8],
    depth_a: &[f32],
    rgba_b: &[u8],
    depth_b: &[f32],
    size: [u32; 2],
) -> usize {
    let [w, h] = size;
    if w < 3 || h < 3 {
        return 0;
    }
    let ea = compute_edge_mask(rgba_a, depth_a, size);
    let eb = compute_edge_mask(rgba_b, depth_b, size);
    let mut interior = 0usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = (y * w + x) as usize;
            let base = i * 4;
            let delta = (0..3).map(|c| rgba_a[base + c].abs_diff(rgba_b[base + c])).max().unwrap_or(0);
            if delta <= 2 {
                continue;
            }
            let near_edge = (-1i32..=1).any(|dy| {
                (-1i32..=1).any(|dx| {
                    let ni = ((y as i32 + dy) as u32 * w + (x as i32 + dx) as u32) as usize;
                    ea[ni] || eb[ni]
                })
            });
            if !near_edge {
                interior += 1;
            }
        }
    }
    interior
}

type PackedSurface = (
    Vec<[u32; cav_core::voxel::coarse::mesh::GPU_PACKED_WORDS]>,
    Vec<cav_core::voxel::coarse::mesh::SurfaceVertex>,
    Vec<u32>,
);

type ParentSurface = Option<(f32, Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>)>;

#[derive(Default)]
struct CpuCutCaches {
    chunks: HashMap<ChunkKey, Option<Arc<ChunkCells>>>,
    surfaces: HashMap<NodeKey, Option<PackedSurface>>,
    coarse: CoarseCache,
    parents: BTreeMap<NodeKey, ParentSurface>,
    mesher: Mesher,
}

fn rasterise_cpu_cut(
    world: &World,
    scene: &cav_sim::SceneSpec,
    drawn: &[NodeKey],
    pose: (Vec3, Vec3, f64, [u32; 2]),
    control: SwayLtControl,
    caches: &mut CpuCutCaches,
) -> Result<(Vec<u8>, Vec<f32>, f32), String> {
    let (eye, target, t_s, size) = pose;
    let [width, height] = size;
    let to_eye = (eye - target).normalised();
    let mut view = ViewSpec::framing(scene, NamedView::Top, Projection::Perspective, DrawStyle::Flat);
    view.target = target.to_array();
    view.yaw = to_eye.y.atan2(to_eye.x).to_degrees();
    view.pitch = to_eye.z.clamp(-1.0, 1.0).asin().to_degrees();
    view.distance = (target - eye).length();

    let cam = Camera::new(&view, f64::from(width) / f64::from(height));
    let vp = cam.view_proj;
    let eye_rel = [cam.eye.x as f32, cam.eye.y as f32, cam.eye.z as f32];
    let wind = WindFrameState::resolve(scene, Time::from_seconds(t_s), cam.origin, true, 0.5);
    let raw_rules = sway_rules(&scene.world.as_ref().ok_or("world")?.materials);
    let table = sway_rules_table(&raw_rules);
    let kinds = sway_kinds_from_rules(&raw_rules);
    let lvl_ctrl = control == SwayLtControl::LevelDependentSwayControl;

    let pv = View::perspective(&world.grid, eye, 1080.0, FOV_Y_DEGREES, 16.0 / 9.0, 1.0);
    let morph_scale = pv.morph_scale_f32(1000);

    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for p in rgba.as_chunks_mut::<4>().0 {
        p.copy_from_slice(&[14, 18, 24, 255]);
    }
    let mut depth = vec![0.0_f32; (width * height) as usize];
    let mut max_disp_px = 0.0_f32;

    let px_scale_1080 = 1080.0 / height as f32;
    let project = |p_rel: Vec3| -> Option<[f32; 3]> {
        let ndc = vp.project(p_rel)?;
        Some([
            (ndc.x as f32 * 0.5 + 0.5) * width as f32,
            (0.5 - ndc.y as f32 * 0.5) * height as f32,
            ndc.z as f32,
        ])
    };

    let mut raster_tri = |a: [f32; 3], b: [f32; 3], c: [f32; 3], col: [u8; 3]| {
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area.abs() < 1e-4 {
            return;
        }
        let x0 = (a[0].min(b[0]).min(c[0]).floor() as i32).max(0);
        let y0 = (a[1].min(b[1]).min(c[1]).floor() as i32).max(0);
        let x1 = (a[0].max(b[0]).max(c[0]).ceil() as i32).min(width as i32 - 1);
        let y1 = (a[1].max(b[1]).max(c[1]).ceil() as i32).min(height as i32 - 1);
        for py in y0..=y1 {
            for px in x0..=x1 {
                let sx = px as f32 + 0.5;
                let sy = py as f32 + 0.5;
                let w0 = ((b[0] - sx) * (c[1] - sy) - (b[1] - sy) * (c[0] - sx)) / area;
                let w1 = ((c[0] - sx) * (a[1] - sy) - (c[1] - sy) * (a[0] - sx)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let z = w0 * a[2] + w1 * b[2] + w2 * c[2];
                    let pi = (py as u32 * width + px as u32) as usize;
                    if z > depth[pi] {
                        depth[pi] = z;
                        let off = pi * 4;
                        rgba[off] = col[0];
                        rgba[off + 1] = col[1];
                        rgba[off + 2] = col[2];
                        rgba[off + 3] = 255;
                    }
                }
            }
        }
    };

    for &(lvl, key) in drawn {
        if lvl == 0 {
            let entry = if let Some(c) = caches.chunks.get(&key) {
                c.clone()
            } else {
                let built = world.chunk(key)?.map(|c| Arc::new(ChunkCells::of(&c)));
                caches.chunks.insert(key, built.clone());
                built
            };
            let Some(cells) = entry else { continue };
            let (mesh, sway_bytes): (Mesh, Vec<u8>) = greedy_mesh_chunk_with_sway(&cells, [None; 6], 0, None);
            let lo = world.grid.brick_lo_from(0, key, cam.origin);
            let pitch = world.grid.pitch as f32;
            let mut proj = Vec::with_capacity(mesh.vertices.len());
            let mut cols = Vec::with_capacity(mesh.vertices.len());
            for (vi, v) in mesh.vertices.iter().enumerate() {
                let mat = usize::from(v.attributes[1]);
                let rule = SwayRule::of(&table, mat);
                let sb = sway_bytes.get(vi / 4).copied().unwrap_or(0);
                let pos_rel = [
                    lo.x as f32 + f32::from(v.cell[0]) * pitch,
                    lo.y as f32 + f32::from(v.cell[1]) * pitch,
                    lo.z as f32 + f32::from(v.cell[2]) * pitch,
                ];
                let cuv = [u32::from(v.attributes[2] & 1), u32::from((v.attributes[2] >> 1) & 1)];
                let d_pure = sway_displace(pos_rel, 0, sb, rule, &wind, eye_rel, cuv);
                let d_ctrl = sway_apply_level_control(d_pure, 0, lvl_ctrl);
                let p_ctrl = add3(pos_rel, d_ctrl);
                let s_ctrl =
                    project(Vec3::new(f64::from(p_ctrl[0]), f64::from(p_ctrl[1]), f64::from(p_ctrl[2])));
                if rule.kind() != cav_sim::materials::SwayKind::None {
                    let c_step = pitch * 2.0;
                    let w_origin = [wind.wind1[2], wind.wind1[3], wind.wind2[0]];
                    let coarse_pos = [
                        ((pos_rel[0] + w_origin[0]) / c_step).floor() * c_step + 0.5 * c_step - w_origin[0],
                        ((pos_rel[1] + w_origin[1]) / c_step).floor() * c_step + 0.5 * c_step - w_origin[1],
                        ((pos_rel[2] + w_origin[2]) / c_step).floor() * c_step + 0.5 * c_step - w_origin[2],
                    ];
                    let d_coarse = sway_apply_level_control(
                        sway_displace(coarse_pos, 1, sb, rule, &wind, eye_rel, cuv),
                        1,
                        lvl_ctrl,
                    );
                    let p_coarse = add3(pos_rel, d_coarse);
                    let s_coarse = project(Vec3::new(
                        f64::from(p_coarse[0]),
                        f64::from(p_coarse[1]),
                        f64::from(p_coarse[2]),
                    ));
                    if let (Some(a), Some(b)) = (s_ctrl, s_coarse) {
                        max_disp_px = max_disp_px.max((a[0] - b[0]).hypot(a[1] - b[1]) * px_scale_1080);
                    }
                }
                proj.push(s_ctrl);
                cols.push(world.colours.get(mat).copied().unwrap_or([180, 180, 180]));
            }
            let _ = kinds.len();
            for tri in mesh.indices.as_chunks::<3>().0 {
                if let [Some(a), Some(b), Some(c)] =
                    [proj[tri[0] as usize], proj[tri[1] as usize], proj[tri[2] as usize]]
                {
                    raster_tri(a, b, c, cols[tri[0] as usize]);
                }
            }
        } else {
            let entry = if let Some(cached) = caches.surfaces.get(&(lvl, key)) {
                cached.clone()
            } else {
                let built = world
                    .coarse_surface_linked_cached(
                        lvl,
                        key,
                        &mut caches.coarse,
                        &mut caches.parents,
                        &mut caches.mesher,
                    )?
                    .map(|(_, m)| {
                        let packed = m.pack_gpu();
                        let verts: Vec<_> = m.vertices.iter().chain(&m.extra_vertices).cloned().collect();
                        (packed, verts, m.indices)
                    });
                caches.surfaces.insert((lvl, key), built.clone());
                built
            };
            let Some((words, verts, idx)) = entry else { continue };
            let side = world.grid.brick_side(lvl) as f32;
            let cell = side / 32.0;
            let lo = world.grid.brick_lo_from(lvl, key, cam.origin);
            let hi =
                world.grid.brick_lo_from(lvl, ChunkKey::new(key.x + 1, key.y + 1, key.z + 1), cam.origin);
            let lo_cell = [lo.x as f32, lo.y as f32, lo.z as f32, cell];
            let hi_pad = [hi.x as f32, hi.y as f32, hi.z as f32];
            let mut proj = Vec::with_capacity(verts.len());
            let mut cols = Vec::with_capacity(verts.len());
            for (w, v) in words.iter().zip(&verts) {
                let (pos_m, m) =
                    evaluate_packed_vertex(w, lo_cell, hi_pad, eye_rel, morph_scale, 0, 0, None, false);
                let mat = usize::from(v.material);
                let rule = SwayRule::of(&table, mat);
                let d_pure = sway_displace(pos_m, u32::from(lvl), 0, rule, &wind, eye_rel, [0, 0]);
                let d_ctrl = sway_apply_level_control(d_pure, u32::from(lvl), lvl_ctrl);
                let p_ctrl = add3(pos_m, d_ctrl);
                let p_pure = add3(pos_m, d_pure);
                let s_ctrl =
                    project(Vec3::new(f64::from(p_ctrl[0]), f64::from(p_ctrl[1]), f64::from(p_ctrl[2])));
                let s_pure =
                    project(Vec3::new(f64::from(p_pure[0]), f64::from(p_pure[1]), f64::from(p_pure[2])));
                if lvl_ctrl {
                    if let (Some(a), Some(b)) = (s_ctrl, s_pure) {
                        max_disp_px = max_disp_px.max((a[0] - b[0]).hypot(a[1] - b[1]) * px_scale_1080);
                    }
                } else if rule.kind() != cav_sim::materials::SwayKind::None {
                    let (parent_pos, _) = evaluate_packed_vertex(
                        w,
                        lo_cell,
                        hi_pad,
                        eye_rel,
                        morph_scale,
                        0,
                        0,
                        Some(1.0),
                        false,
                    );
                    let dp = sway_displace(parent_pos, u32::from(lvl) + 1, 0, rule, &wind, eye_rel, [0, 0]);
                    let pp = add3(pos_m, dp);
                    if let (Some(a), Some(b)) =
                        (s_ctrl, project(Vec3::new(f64::from(pp[0]), f64::from(pp[1]), f64::from(pp[2]))))
                    {
                        max_disp_px = max_disp_px.max((a[0] - b[0]).hypot(a[1] - b[1]) * px_scale_1080);
                    }
                }
                proj.push(s_ctrl);
                let r = (f32::from(v.colour[0]) * (1.0 - m) + f32::from(v.parent_colour[0]) * m)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let g = (f32::from(v.colour[1]) * (1.0 - m) + f32::from(v.parent_colour[1]) * m)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let b = (f32::from(v.colour[2]) * (1.0 - m) + f32::from(v.parent_colour[2]) * m)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                cols.push([r, g, b]);
            }
            for tri in idx.as_chunks::<3>().0 {
                if let [Some(a), Some(b), Some(c)] =
                    [proj[tri[0] as usize], proj[tri[1] as usize], proj[tri[2] as usize]]
                {
                    raster_tri(a, b, c, cols[tri[0] as usize]);
                }
            }
        }
    }
    let _ = (ONE_PX_KAPPA, ONE_PX_SCALE);
    Ok((rgba, depth, max_disp_px))
}

/// Runs the 600-frame gust + approach sequence on `kind` on CPU, comparing consecutive cuts
/// across every LOD swap at identical `(cam_f, t_f)` with `LT-10 (ii)` interior pixel diffs and
/// computing a deterministic 600-frame sequence hash.
///
/// # Errors
/// When the world cut or mesh generation fails.
pub fn verify_600_frame_gust_cpu_nopop(
    kind: SwayLtFixtureKind,
    control: SwayLtControl,
) -> Result<CpuGustSwapResult, String> {
    verify_600_frame_gust_cpu_nopop_with_tau(kind, control, None)
}

/// Runs the 600-frame gust + approach sequence with an optional `tau_px` cut-threshold override
/// (`None` uses the fixture's `cut_tau_px()`).
///
/// # Errors
/// When the world cut or mesh generation fails.
pub fn verify_600_frame_gust_cpu_nopop_with_tau(
    kind: SwayLtFixtureKind,
    control: SwayLtControl,
    tau_override: Option<f64>,
) -> Result<CpuGustSwapResult, String> {
    let scene = sway_lt_scene(kind);
    let world_spec = scene.world.as_ref().ok_or("fixture missing world")?;
    let world = Arc::new(World::new(world_spec));
    let live = LiveCut::new(Arc::clone(&world)).ok_or("LiveCut::new failed")?;
    let tau = tau_override.unwrap_or_else(|| world_spec.lod.cut_tau_px());
    let target = sway_lt_target(kind);
    let size = [960u32, 540u32];

    let mut state = CutState::default();
    let mut handover = Handover::new();
    let mut prev_drawn: Vec<NodeKey> = Vec::new();
    let mut swap_frames = 0usize;
    let mut worst_interior_diffs = 0usize;
    let mut worst_proj_disp_px = 0.0_f32;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;

    let mut caches = CpuCutCaches::default();

    for f in 0..SWAY_LT_FRAMES {
        let eye = sway_lt_approach_eye(kind, f, SWAY_LT_FRAMES);
        let t_s = sway_lt_gust_time_s(f);
        let pv = View::perspective(&world.grid, eye, 1080.0, FOV_Y_DEGREES, 16.0 / 9.0, tau);
        let run = live.cut_with_app_until(
            &pv,
            (tau * 1000.0).round() as u64,
            state.tau_eff_milli,
            Some(Budget { cost: MAX_CUT_NODES }),
            CutOptions::default(),
            &state,
            u64::MAX,
            None,
        );
        state = run.cut.state();
        let tree = live.tree();
        let _ = handover.step(&tree, &run.cut.drawn, &run.cut.needed, &|_| true);
        let drawn: Vec<NodeKey> = handover.drawn().to_vec();

        if f > 0 && drawn != prev_drawn {
            swap_frames += 1;
            let (rgba_a, depth_a, disp_a) = rasterise_cpu_cut(
                &world,
                &scene,
                &prev_drawn,
                (eye, target, t_s, size),
                control,
                &mut caches,
            )?;
            let (rgba_b, depth_b, disp_b) =
                rasterise_cpu_cut(&world, &scene, &drawn, (eye, target, t_s, size), control, &mut caches)?;
            let diffs = count_interior_pixel_diffs_rgba(&rgba_a, &depth_a, &rgba_b, &depth_b, size);
            worst_interior_diffs = worst_interior_diffs.max(diffs);
            worst_proj_disp_px = worst_proj_disp_px.max(disp_a).max(disp_b);
            for b in (diffs as u64).to_le_bytes() {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        for &(lvl, key) in &drawn {
            for b in [lvl]
                .into_iter()
                .chain(key.x.to_le_bytes())
                .chain(key.y.to_le_bytes())
                .chain(key.z.to_le_bytes())
            {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        prev_drawn = drawn;
    }

    Ok(CpuGustSwapResult { swap_frames, worst_interior_diffs, worst_proj_disp_px, sequence_hash: hash })
}

/// Evaluates a concrete `L1 -> L0` swaying-region swap under `LevelDependentSwayControl` at
/// `(dist_m, t_s)`, returning `(non_sky_interior_px, interior_pixel_diffs, max_proj_disp_px)`.
///
/// # Errors
/// When coarse surface or chunk meshing fails.
pub fn measure_level_control_swap_pop(
    kind: SwayLtFixtureKind,
    dist_m: f64,
    t_s: f64,
) -> Result<(usize, usize, f32), String> {
    let scene = sway_lt_scene(kind);
    let world_spec = scene.world.as_ref().ok_or("fixture missing world")?;
    let world = World::new(world_spec);
    let target = sway_lt_target(kind);
    let dir = Vec3::new(0.82, -0.45, 0.35).normalised();
    let eye = target + dir * dist_m;
    let size = [960u32, 540u32];

    let mut l1_cut = Vec::new();
    let mut l0_cut = Vec::new();
    for kz in 0..=2i64 {
        for ky in 0..=2i64 {
            for kx in 0..=2i64 {
                l1_cut.push((1, ChunkKey::new(kx, ky, kz)));
            }
        }
    }
    for kz in 0..=2i64 {
        for ky in 0..=4i64 {
            for kx in 0..=4i64 {
                l0_cut.push((0, ChunkKey::new(kx, ky, kz)));
            }
        }
    }

    let mut caches = CpuCutCaches::default();
    let (rgba_a, depth_a, disp_a) = rasterise_cpu_cut(
        &world,
        &scene,
        &l1_cut,
        (eye, target, t_s, size),
        SwayLtControl::LevelDependentSwayControl,
        &mut caches,
    )?;
    let (rgba_b, depth_b, disp_b) = rasterise_cpu_cut(
        &world,
        &scene,
        &l0_cut,
        (eye, target, t_s, size),
        SwayLtControl::LevelDependentSwayControl,
        &mut caches,
    )?;
    let non_sky = count_non_sky_interior_pixels(&rgba_a, &depth_a, size);
    let diffs = count_interior_pixel_diffs_rgba(&rgba_a, &depth_a, &rgba_b, &depth_b, size);
    Ok((non_sky, diffs, disp_a.max(disp_b)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sway_lt_lipschitz_and_swap_error_bound_hold_with_controls() {
        for kind in SwayLtFixtureKind::ALL {
            for &t_s in &[0.5, 2.35, 6.4] {
                let rep = measure_sway_lipschitz_and_swap_error(kind, SwayLtControl::None, t_s, 150.0)
                    .expect("measure");
                eprintln!(
                    "S25-65 Lipschitz {kind:?} t={t_s}: analytic_L={:.4} (1+L={:.4}), measured_L={:.4}, e_rest={:.4} m, e_sway={:.4} m, ratio={:.4}",
                    rep.analytic_l,
                    rep.analytic_multiplier,
                    rep.measured_l,
                    rep.e_rest_m,
                    rep.e_sway_m,
                    rep.e_sway_m / rep.e_rest_m.max(1e-6)
                );
                assert!(
                    rep.analytic_multiplier <= 1.25,
                    "{kind:?} t={t_s}: analytic 1+L={} > 1.25",
                    rep.analytic_multiplier
                );
                assert!(
                    rep.measured_l <= rep.analytic_l + 1e-4,
                    "{kind:?} t={t_s}: measured L={} exceeded analytic L={}",
                    rep.measured_l,
                    rep.analytic_l
                );
                assert!(
                    rep.level_diff_m < 1e-6,
                    "{kind:?} t={t_s}: sway depended on level (diff={} m)",
                    rep.level_diff_m
                );
                assert!(
                    rep.e_sway_m <= rep.analytic_multiplier * rep.e_rest_m + 1e-4,
                    "{kind:?} t={t_s}: e_sway={} > (1+L)*e_rest={}",
                    rep.e_sway_m,
                    rep.analytic_multiplier * rep.e_rest_m
                );
            }

            // Paired failing control 1: PerLeafRandomPhaseControl breaks (1 + L <= 1.25) and the
            // smooth (1 + L_smooth) * e_rest swap-error bound.
            let smooth_ref =
                measure_sway_lipschitz_and_swap_error(kind, SwayLtControl::None, 2.35, 150.0).expect("ref");
            let rand_rep = measure_sway_lipschitz_and_swap_error(
                kind,
                SwayLtControl::PerLeafRandomPhaseControl,
                2.35,
                150.0,
            )
            .expect("random control");
            eprintln!(
                "S25-65 PerLeafRandomPhaseControl {kind:?}: measured_L={:.4}, 1+L={:.4}, worst_pair=({:.4} -> {:.4} m vs smooth bound {:.4} m)",
                rand_rep.measured_l,
                rand_rep.measured_multiplier,
                rand_rep.worst_pair_rest_m,
                rand_rep.worst_pair_sway_m,
                smooth_ref.analytic_multiplier * rand_rep.worst_pair_rest_m
            );
            assert!(
                rand_rep.measured_l >= 1.14 && rand_rep.measured_multiplier >= 2.14,
                "{kind:?}: PerLeafRandomPhaseControl must break 1+L>=2.14, got L={} 1+L={}",
                rand_rep.measured_l,
                rand_rep.measured_multiplier
            );
            assert!(
                rand_rep.worst_pair_sway_m > smooth_ref.analytic_multiplier * rand_rep.worst_pair_rest_m,
                "{kind:?}: PerLeafRandomPhaseControl must violate (1+L_smooth)*e_rest ({} <= {})",
                rand_rep.worst_pair_sway_m,
                smooth_ref.analytic_multiplier * rand_rep.worst_pair_rest_m
            );

            // Paired failing control 2: LevelDependentSwayControl exceeds 1 px jump at swap distance.
            let lvl_rep = measure_sway_lipschitz_and_swap_error(
                kind,
                SwayLtControl::LevelDependentSwayControl,
                2.35,
                150.0,
            )
            .expect("level control");
            eprintln!(
                "S25-65 LevelDependentSwayControl {kind:?} @150m: level_diff={:.4} m, jump={:.2} px",
                lvl_rep.level_diff_m, lvl_rep.max_proj_jump_px
            );
            assert!(
                lvl_rep.max_proj_jump_px > 1.0,
                "{kind:?}: LevelDependentSwayControl must exceed 1 px, got {} px",
                lvl_rep.max_proj_jump_px
            );
        }

        // Verify conservative `max_displacement_m` / `max_amplitude_m` and `Grass` / near-fade `Foliage`
        // `sway_lipschitz_bound` across strong wind speeds and phases.
        use cav_sim::materials::SwayRuleSpec;
        let wind_strong = WindFrameState {
            wind0: [1.0, 2.35, 22.0, 1.8],
            wind1: [0.8, 0.6, 0.0, 0.0],
            wind2: [0.0, 0.0, 12.0, 0.0],
        };
        let test_rules = [
            SwayRule::from_spec(&sway_lt_foliage_rule()),
            SwayRule::from_spec(&SwayRuleSpec {
                kind: cav_sim::materials::SwayKind::Grass,
                height_scale_m: 1.0,
                ..SwayRuleSpec::oak_foliage()
            }),
            SwayRule::from_spec(&sway_lt_flag_rule()),
            SwayRule::from_spec(&SwayRuleSpec {
                kind: cav_sim::materials::SwayKind::RopeCable,
                ..SwayRuleSpec::oak_foliage()
            }),
            SwayRule::from_spec(&SwayRuleSpec {
                kind: cav_sim::materials::SwayKind::RopeHanging,
                ..SwayRuleSpec::oak_foliage()
            }),
        ];
        for rule in test_rules {
            let bound = rule.max_displacement_m(wind_strong.wind0[2], wind_strong.wind0[3]);
            let worst = rule.max_amplitude_m();
            assert!(worst >= bound, "{:?}: max_amplitude_m {} < {}", rule.kind(), worst, bound);
            for ix in 0..8 {
                let p = [10.0 + ix as f32 * 0.7, 12.0 + ix as f32 * 0.5, 5.0 + ix as f32 * 0.4];
                let u = sway_displace(p, 0, 0, rule, &wind_strong, [0.0; 3], [0, 0]);
                let mag = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
                assert!(mag <= bound + 1e-4, "{:?}: |u|={} > bound={}", rule.kind(), mag, bound);
            }
        }
        let grass_rule = test_rules[1];
        let (l_grass, _) = sway_lipschitz_bound(grass_rule, &wind_strong, 150.0);
        let p0 = [11.0_f32, 12.0, 3.0];
        let u0 = sway_displace(p0, 0, 0, grass_rule, &wind_strong, [0.0; 3], [0, 0]);
        for delta in [[0.03_f32, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.03]] {
            let u1 = sway_displace(add3(p0, delta), 0, 0, grass_rule, &wind_strong, [0.0; 3], [0, 0]);
            assert!(dist3(u0, u1) / 0.03 <= l_grass + 1e-4, "Grass finite diff > L_grass");
        }
        let (l_fol_near, _) = sway_lipschitz_bound(test_rules[0], &wind_strong, 40.0);
        let (l_fol_inside, _) = sway_lipschitz_bound(test_rules[0], &wind_strong, 55.0);
        assert!(
            l_fol_near >= l_fol_inside,
            "Foliage Lipschitz bound should include fade slope for all d < fade_dist"
        );
    }

    #[test]
    fn sway_lt_600_frame_gust_cpu_nopop_and_level_control() {
        for kind in SwayLtFixtureKind::ALL {
            let r1 = verify_600_frame_gust_cpu_nopop(kind, SwayLtControl::None).expect("run 1");
            let r2 = verify_600_frame_gust_cpu_nopop(kind, SwayLtControl::None).expect("run 2");
            eprintln!(
                "S25-65 600f CPU {kind:?}: swaps={}, worst_interior={}, worst_disp={:.4} px, hash=0x{:016x}",
                r1.swap_frames, r1.worst_interior_diffs, r1.worst_proj_disp_px, r1.sequence_hash
            );
            assert_eq!(r1.sequence_hash, r2.sequence_hash, "{kind:?}: hash must be deterministic");
            assert!(r1.swap_frames > 0, "{kind:?}: approach must cross LOD swaps");
            assert_eq!(
                r1.worst_interior_diffs, 0,
                "{kind:?}: CPU swap produced {} interior pixel diffs > 2/255",
                r1.worst_interior_diffs
            );
            assert!(
                r1.worst_proj_disp_px > 0.0 && r1.worst_proj_disp_px <= 1.0,
                "{kind:?}: projected sway swap delta {} px must lie in (0, 1.0]",
                r1.worst_proj_disp_px
            );

            // Paired failing control: LevelDependentSwayControl pops > 1 px on swap frames and produces
            // > 0 interior pixel diffs across an L1 -> L0 swaying-region swap.
            let ctrl = verify_600_frame_gust_cpu_nopop_with_tau(
                kind,
                SwayLtControl::LevelDependentSwayControl,
                Some(16.0),
            )
            .expect("level control");
            let (ctrl_non_sky, ctrl_diffs, ctrl_near_px) =
                measure_level_control_swap_pop(kind, 18.0, 2.35).expect("near swap pop");
            eprintln!(
                "S25-65 600f LevelControl {kind:?}: swaps={}, sweep_disp={:.2} px, L1->L0@18m=(non_sky={}, interior_diffs={}, disp={:.2} px)",
                ctrl.swap_frames, ctrl.worst_proj_disp_px, ctrl_non_sky, ctrl_diffs, ctrl_near_px
            );
            assert!(
                ctrl.worst_proj_disp_px > 1.0 && ctrl_near_px > 1.0,
                "{kind:?}: LevelDependentSwayControl must pop > 1 px, got sweep={} near={}",
                ctrl.worst_proj_disp_px,
                ctrl_near_px
            );
            assert!(
                ctrl_non_sky > 0 && ctrl_diffs > 0,
                "{kind:?}: LevelDependentSwayControl must produce > 0 interior pixel diffs (non_sky={}, diffs={})",
                ctrl_non_sky,
                ctrl_diffs
            );
        }
    }
}
