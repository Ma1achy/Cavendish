//! Sway promotion rule and unread visual-sway ledger (`TASK-S6-35`, `docs/research/sway.md` §1).
//!
//! An object's sway is promoted to [`SwayRung::Physical`] when its first-order bound
//! `B(d) = Σ m_i |U_{rz,i}| G_i` exceeds the population tolerance (`1 µrad` by default) at **any**
//! tower the world can have, and kept on [`SwayRung::Visual`] otherwise (evaluated at rest in the
//! physics read), with the unread bound `B(d)` recorded as a ledger line in each tower's budget.

use cav_core::forward::Reader;
use cav_core::sway::{
    DEFAULT_POPULATION_TOLERANCE_RAD, SwayRung, SwaySample, bound_projected, bound_samples, classify_sway,
};
use cav_core::voxel::VoxTree;
use cav_core::{Pose, Vec3};

use crate::materials::{MaterialSpec, SwayKind, SwayRuleSpec};
use crate::rig::{CompiledRig, Gait, RigSpec};

/// Unread visual-only sway ledger line for one tower (`TASK-S6-35`, `docs/research/sway.md` §1).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct TowerSwayLedger {
    /// Sum of `B = Σ m_i |U_{rz,i}| G_i` across all visual-only swaying objects at this tower,
    /// radians: an upper bound on what the visual rung leaves unread in the gravity signal.
    #[serde(with = "crate::json_f64")]
    #[schemars(schema_with = "crate::json_f64::schema")]
    pub ledger: f64,
    /// Number of swaying objects left on the visual rung (evaluated at rest in physics).
    pub visual_objects: usize,
    /// Number of swaying objects promoted to the physical rung (evaluated with full motion).
    pub physical_objects: usize,
}

impl TowerSwayLedger {
    /// Merges another source's tower sway ledger line into `self` (unread bounds sum linearly).
    pub fn merge(&mut self, other: Self) {
        self.ledger += other.ledger;
        self.visual_objects += other.visual_objects;
        self.physical_objects += other.physical_objects;
    }
}

/// How swaying objects in a scene were classified and budgeted across towers (`TASK-S6-35`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct SwayLedger {
    /// The population tolerance `τ` against which each object's max-over-towers bound `B` was
    /// tested (`1e-6` rad by default), radians.
    pub tolerance: f64,
    /// Each tower's unread sway ledger line, in the towers' order.
    pub towers: Vec<TowerSwayLedger>,
}

impl SwayLedger {
    /// Largest unread visual-sway bound at any tower, radians (`0.0` when no towers exist).
    #[must_use]
    pub fn worst(&self) -> f64 {
        self.towers.iter().map(|t| t.ledger).fold(0.0, f64::max)
    }

    /// Number of swaying objects kept on the visual rung across the scene.
    #[must_use]
    pub fn visual_objects(&self) -> usize {
        self.towers.first().map_or(0, |t| t.visual_objects)
    }

    /// Number of swaying objects promoted to the physical rung across the scene.
    #[must_use]
    pub fn physical_objects(&self) -> usize {
        self.towers.first().map_or(0, |t| t.physical_objects)
    }

    /// Whether every tower's unread visual-sway bound stays within [`Self::tolerance`].
    #[must_use]
    pub fn within_tolerance(&self) -> bool {
        self.tolerance.is_finite()
            && self.tolerance >= 0.0
            && self.towers.iter().all(|t| t.ledger.is_finite() && t.ledger <= self.tolerance)
    }

    /// Merges another source's sway ledger into `self`, summing unread bounds per tower.
    ///
    /// A source with zero visual objects (or zero unread bound) never overwrites the tolerance of a
    /// source that actually carries an unread visual-sway budget.
    pub fn merge(&mut self, other: &Self) {
        let min_tol = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) };
        let self_vis = self.visual_objects();
        let other_vis = other.visual_objects();
        let self_budget = self_vis > 0 && self.worst() > 0.0;
        let other_budget = other_vis > 0 && other.worst() > 0.0;
        self.tolerance = match (self_budget, other_budget) {
            (true, true) => min_tol(self.tolerance, other.tolerance),
            (true, false) => self.tolerance,
            (false, true) => other.tolerance,
            (false, false) => match (self_vis > 0, other_vis > 0) {
                (true, false) => self.tolerance,
                (false, true) => other.tolerance,
                _ => min_tol(self.tolerance, other.tolerance),
            },
        };
        if self.towers.len() < other.towers.len() {
            self.towers.resize(
                other.towers.len(),
                TowerSwayLedger { ledger: 0.0, visual_objects: 0, physical_objects: 0 },
            );
        }
        for (dst, src) in self.towers.iter_mut().zip(&other.towers) {
            dst.merge(*src);
        }
    }
}

/// Result of applying the sway promotion rule to one swaying object across an array of towers.
#[derive(Clone, Debug, PartialEq)]
pub struct SwayPromotion {
    /// Promoted rung (`Physical` iff any tower's bound exceeds `tolerance`, else `Visual`).
    pub rung: SwayRung,
    /// Population tolerance used for promotion, radians.
    pub tolerance: f64,
    /// Exact first-order bound `B(d)` evaluated at each tower, radians.
    pub per_tower_bounds: Vec<f64>,
}

impl SwayPromotion {
    /// Converts this single-object promotion decision into a per-source [`SwayLedger`].
    #[must_use]
    pub fn to_ledger(&self) -> SwayLedger {
        let (visual_objects, physical_objects, zero_unread) = match self.rung {
            SwayRung::Visual => (1, 0, false),
            SwayRung::Physical => (0, 1, true),
        };
        let towers = self
            .per_tower_bounds
            .iter()
            .map(|&b| TowerSwayLedger {
                ledger: if zero_unread { 0.0 } else { b },
                visual_objects,
                physical_objects,
            })
            .collect();
        SwayLedger { tolerance: self.tolerance, towers }
    }
}

/// Pure, history-free promotion classifier over point samples `(position, mass_kg, amplitude)`
/// across all towers in the scene (`sway.md` §1).
///
/// # Panics
/// When `readers.len() != towers.len()`.
#[must_use]
pub fn evaluate_sway_samples<R: std::borrow::Borrow<Reader>>(
    readers: &[R],
    towers: &[Vec3],
    samples: &[SwaySample],
    tolerance_rad: f64,
) -> SwayPromotion {
    assert_eq!(readers.len(), towers.len(), "one reader per tower");
    let per_tower_bounds: Vec<f64> =
        readers.iter().zip(towers).map(|(r, &t)| bound_samples(r.borrow(), t, samples)).collect();
    let rung = classify_sway(&per_tower_bounds, tolerance_rad);
    SwayPromotion { rung, tolerance: tolerance_rad, per_tower_bounds }
}

/// Applies the sway promotion rule to a precompiled [`RigSpec`] with exact per-bone tree masses
/// `bone_masses` at static world pose `body_pose` across all `towers` (`TASK-S6-35`).
///
/// # Panics
/// When `readers.len() != towers.len()`.
#[must_use]
pub fn promote_rig_with<R: std::borrow::Borrow<Reader>>(
    rig: &RigSpec,
    compiled: &CompiledRig,
    bone_masses: &[f64],
    body_pose: Pose,
    readers: &[R],
    towers: &[Vec3],
) -> SwayPromotion {
    assert_eq!(readers.len(), towers.len(), "one reader per tower");
    let tolerance = match &rig.gait {
        Gait::Sway(sway) => sway.tolerance.unwrap_or(DEFAULT_POPULATION_TOLERANCE_RAD),
        _ => DEFAULT_POPULATION_TOLERANCE_RAD,
    };
    let per_tower_bounds: Vec<f64> = readers
        .iter()
        .zip(towers)
        .map(|(reader, &tower)| {
            let samples = compiled.sway_projected_samples(bone_masses, body_pose, tower);
            bound_projected(reader.borrow(), tower, &samples)
        })
        .collect();
    let rung = classify_sway(&per_tower_bounds, tolerance);
    SwayPromotion { rung, tolerance, per_tower_bounds }
}

/// Pure promotion classifier for a [`RigSpec`] at `body_pose` across `towers` (`TASK-S6-35`).
///
/// # Errors
/// When the rig fails to compile or voxelise its parts against `materials`.
pub fn promote_rig<R: std::borrow::Borrow<Reader>>(
    rig: &RigSpec,
    materials: &[MaterialSpec],
    body_pose: Pose,
    readers: &[R],
    towers: &[Vec3],
) -> Result<SwayPromotion, String> {
    let compiled = rig.compiled()?;
    let trees = rig.trees(materials)?;
    let masses: Vec<f64> = trees.iter().map(|t| t.body().mass).collect();
    Ok(promote_rig_with(rig, &compiled, &masses, body_pose, readers, towers))
}

#[inline]
fn norm2(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let (a, b) = (a.abs(), b.abs());
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi == 0.0 {
        0.0
    } else if !hi.is_finite() {
        f64::INFINITY
    } else {
        let r = lo / hi;
        hi * (1.0 + r * r).sqrt()
    }
}

/// Conservative per-leaf radial-vertical displacement upper bound `|U_{rz}|` matching
/// `crates/cav-render/src/sway.wgsl` across all five [`SwayKind`] displacement rules, metres.
fn visual_material_ur_uz_bound(rule: &SwayRuleSpec, c_d: f64, c_v: f64, wind_speed_mps: f64) -> f64 {
    let u_norm = (wind_speed_mps.max(0.0) / 12.0).clamp(0.0, 2.0);
    // Worst-case `WindFrameState` gust factor `(0.7 + 0.3 * (speed / 10.0)).clamp(0.2, 2.0)`.
    let gust = 2.0;
    let amp = rule.amplitude_m.abs();
    let flutter = rule.flutter_amplitude_m.abs();
    match rule.kind {
        SwayKind::None => 0.0,
        SwayKind::Foliage => {
            // `bend_xy = d_hat * r0.y * modal * pin * gust_env * (0.25 + 0.75 * u_norm) * gust`,
            // plus 3-axis sub-voxel `flutter` (`sway.wgsl:101-121`).
            let scale = (0.25 + 0.75 * u_norm) * gust;
            let f_scale = flutter * scale;
            let u_r = amp * scale * c_d + std::f64::consts::SQRT_2 * f_scale;
            norm2(u_r, f_scale)
        }
        SwayKind::Grass => {
            // `horiz = d_hat * lean + e_v * (0.15 * lean * wave)`, `drop_z = -0.5 * |horiz|² / H`
            // (`sway.wgsl:125-131`).
            let lean_max = amp * u_norm * gust;
            let u_r = lean_max * (c_d + 0.15 * c_v);
            let u_z = 0.5 * 1.0225 * lean_max * lean_max / rule.height_scale_m.max(0.5);
            norm2(u_r, u_z)
        }
        SwayKind::ClothSail => {
            // Travelling wave & flutter move crosswind (`e_v`) and vertically (`0.25 * lat`)
            // while stiffness produces downwind billow along `d_hat` (`sway.wgsl:135-145`).
            let billow_max = rule.stiffness.abs() * 0.45 * u_norm * u_norm;
            let lat_max = (amp + flutter) * (0.2 + 0.8 * u_norm) * gust;
            let u_r = billow_max * c_d + lat_max * c_v;
            norm2(u_r, 0.25 * lat_max)
        }
        SwayKind::RopeCable | SwayKind::RopeHanging => {
            // Primary span/pendulum swing moves along crosswind `e_v`, plus downwind billow and
            // vertical sag `-0.15 * |sway| * amplitude * u_norm` (`sway.wgsl:149-162`).
            let billow_max = rule.stiffness.abs() * 0.25 * u_norm * u_norm;
            let lat_max = (amp + flutter) * u_norm * gust;
            let u_r = billow_max * c_d + lat_max * c_v;
            let u_z = 0.15 * amp * u_norm;
            norm2(u_r, u_z)
        }
    }
}

/// Conservative first-order bound `B(tower)` for a voxelised [`VoxTree`] whose material carries a
/// [`SwayRuleSpec`] (`TASK-S6-34` visual sway), placed at `body_pose` under mean wind direction
/// `wind_dir_xy` and speed `wind_speed_mps` (`sway.md` §§1, 3, matching `crates/cav-render/src/sway.wgsl`).
///
/// Accounts for crosswind motion (`ClothSail`, `RopeCable`, `RopeHanging`, `Grass`'s `0.15 * lean`),
/// 3-axis `Foliage` flutter, downwind billow, and vertical drop `drop_z`. Non-finite inputs propagate
/// `f64::NAN` so callers conservatively promote.
#[must_use]
pub fn visual_material_sway_bound(
    reader: &Reader,
    tower: Vec3,
    rule: &SwayRuleSpec,
    tree: &VoxTree,
    body_pose: Pose,
    wind_dir_xy: [f64; 2],
    wind_speed_mps: f64,
) -> f64 {
    let finite_rule = rule.amplitude_m.is_finite()
        && rule.stiffness.is_finite()
        && rule.flutter_amplitude_m.is_finite()
        && rule.height_scale_m.is_finite();
    let finite_inputs = tower.x.is_finite()
        && tower.y.is_finite()
        && tower.z.is_finite()
        && body_pose.position.x.is_finite()
        && body_pose.position.y.is_finite()
        && body_pose.position.z.is_finite()
        && wind_dir_xy[0].is_finite()
        && wind_dir_xy[1].is_finite()
        && wind_speed_mps.is_finite()
        && finite_rule;
    if !finite_inputs {
        return f64::NAN;
    }
    if rule.kind == SwayKind::None || tree.leaves.is_empty() {
        return 0.0;
    }
    let dir_len = norm2(wind_dir_xy[0], wind_dir_xy[1]);
    let d_hat = if dir_len > 0.0 { [wind_dir_xy[0] / dir_len, wind_dir_xy[1] / dir_len] } else { [1.0, 0.0] };
    let e_v = [-d_hat[1], d_hat[0]];

    let samples: Vec<(Vec3, f64, f64)> = tree
        .leaves
        .iter()
        .map(|leaf| {
            let m = tree.leaf_moments(leaf);
            let pos_world = body_pose.apply(m.centre);
            let dx = pos_world.x - tower.x;
            let dy = pos_world.y - tower.y;
            let rho = norm2(dx, dy);
            let (c_d, c_v) = if rho > 0.0 {
                ((d_hat[0] * dx + d_hat[1] * dy).abs() / rho, (e_v[0] * dx + e_v[1] * dy).abs() / rho)
            } else {
                (0.0, 0.0)
            };
            let u_rz = visual_material_ur_uz_bound(rule, c_d, c_v, wind_speed_mps);
            (pos_world, m.mass, u_rz)
        })
        .collect();
    bound_projected(reader, tower, &samples)
}
