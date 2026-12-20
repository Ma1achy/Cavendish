//! Sway promotion rule and unread visual-sway ledger (`TASK-S6-35`, `docs/research/sway.md` §1).
//!
//! An object's sway is promoted to [`SwayRung::Physical`] when its first-order bound
//! `B(d) = Σ m_i |U_{rz,i}| G_i` exceeds the population tolerance (`1 µrad` by default) at **any**
//! tower the world can have, and kept on [`SwayRung::Visual`] otherwise (evaluated at rest in the
//! physics read), with the unread bound `B(d)` recorded as a ledger line in each tower's budget.

use std::sync::Arc;

use cav_core::forward::{Audited, Mass, PHASE_TOLERANCE, Reader, Source};
use cav_core::sway::{
    DEFAULT_MERGE_HYSTERESIS_RATIO, DEFAULT_POPULATION_TOLERANCE_RAD, SwayMergeRung, SwayRung, SwaySample,
    bound_projected, bound_samples, classify_sway, norm2, select_sway_merge_rung_with_band,
};
use cav_core::time::Time;
use cav_core::voxel::VoxTree;
use cav_core::voxel::summary::{ABSOLUTE_ORDERS, Summary};
use cav_core::{Pose, Quat, Vec3};

use crate::Poses;
use crate::materials::{MaterialSpec, SwayKind, SwayRuleSpec};
use crate::rig::{CompiledRig, Gait, RigSpec};
use crate::vehicle::far::{FarSource, READOUT};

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

struct MinDistanceLedgerSource<'a> {
    nodes: &'a [Summary],
    shift: f64,
}

impl Source for MinDistanceLedgerSource<'_> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _time: Time) -> [f64; 2] {
        heights.map(|height| {
            let (z0, z1) = (tower.z + height + lower.min(upper), (upper - lower).abs());
            let base = Vec3::new(tower.x, tower.y, z0);
            self.nodes
                .iter()
                .map(|n| {
                    let r_min = crate::world::to_segment(n.centre, base, z1) - self.shift;
                    if !r_min.is_finite() || r_min <= 0.0 { f64::INFINITY } else { n.bound(r_min, z1) }
                })
                .sum()
        })
    }
}

/// Per-tower far-merge plan and exact second-moment ledger breakdown for a swaying rig
/// (`TASK-S6-36`, `docs/research/sway.md` §4.6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwayTowerMergePlan {
    /// Selected far-merge rung at this tower.
    pub rung: SwayMergeRung,
    /// Total merge error bound at [`Self::rung`], radians (`0.0` for `FullPieces`).
    pub ledger: f64,
    /// Total `L1` (`RigidLean`) ledger = `second_moment_l1 + multipole_bound_l1`, radians.
    pub ledger_rigid_lean: f64,
    /// Total `L2` (`MovingPointMass`) ledger = `second_moment_l2 + multipole_bound_l2`, radians.
    pub ledger_point_mass: f64,
    /// Second-moment sway residual bound for `RigidLean`, radians.
    pub second_moment_l1: f64,
    /// Second-moment sway residual bound for `MovingPointMass`, radians.
    pub second_moment_l2: f64,
    /// Multipole truncation bound on `RigidLean`'s rest `Summary`, radians.
    pub multipole_bound_l1: f64,
    /// Multipole truncation bound on `MovingPointMass`'s static rest `Summary`, radians.
    pub multipole_bound_l2: f64,
}

fn summary_from_vox_tree(tree: &VoxTree, body_offset: Vec3) -> (Summary, Vec<(Vec3, f64, f64)>) {
    if tree.cuts.is_empty() && tree.graded.is_empty() {
        let mut s = Summary::of_cubes(
            Vec3::ZERO,
            tree.leaves.iter().map(|leaf| {
                (tree.block_centre(leaf.key, leaf.level), tree.leaf_mass(leaf), tree.side(leaf.level))
            }),
        );
        s.centre = body_offset;
        return (s, Vec::new());
    }
    let mut parts = Vec::with_capacity(tree.leaves.len());
    let mut cut_residuals = Vec::new();
    for leaf in &tree.leaves {
        let cell = tree.block_centre(leaf.key, leaf.level);
        let h = tree.side(leaf.level);
        if tree.cut_of(leaf).is_none() && tree.graded_of(leaf).is_none() {
            parts.push(Summary::of_cubes(Vec3::ZERO, [(cell, tree.leaf_mass(leaf), h)]));
        } else {
            let m = tree.leaf_moments(leaf);
            let r_cut = (cell - m.centre).length() + 0.5 * h * 3.0_f64.sqrt();
            let mut s = Summary::empty(m.centre);
            s.mass = m.mass;
            s.second = m.second;
            s.third = m.third;
            // Orders 0..=3 are exact about `m.centre`; shifting to `rest_com` preserves all
            // `u^4, u^2 v^2, u v^3` and `u^5, u^3 v^2, u^2 v^3` terms, while omitting only
            // internal degree 4..5 moments within `r_cut` (bounded separately by `cut_residuals`).
            s.kept = 5;
            s.reach = r_cut;
            let mut pow = m.mass.abs();
            for slot in &mut s.absolute {
                *slot = pow;
                pow *= r_cut;
            }
            parts.push(s);
            let r2 = r_cut * r_cut;
            let a4 = m.mass.abs() * r2 * r2;
            let a5 = a4 * r_cut;
            cut_residuals.push((body_offset + m.centre, a4, a5));
        }
    }
    let mut out = Summary::sum(Vec3::ZERO, &parts);
    out.centre = body_offset;
    (out, cut_residuals)
}

#[inline]
fn second_moment_frob(s: &[f64; 6]) -> f64 {
    let diag = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
    let off = 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]);
    (diag + off).sqrt()
}

/// Precomputed rest moments and per-bone centroids enabling O(1)-voxel far-merge evaluation
/// (`RigidLean` and `MovingPointMass`) and exact second-moment ledger planning for a `RigSpec`
/// (`TASK-S6-36`, `docs/research/sway.md` §4.6).
#[derive(Clone, Debug)]
pub struct SwayFarMergeRig {
    compiled: Arc<CompiledRig>,
    pivot_body: Vec3,
    bone_masses: Vec<f64>,
    bone_local_coms: Vec<Vec3>,
    bone_centres_com: Vec<Vec3>,
    bone_tensor_norms: Vec<f64>,
    total_mass: f64,
    rest_com_body: Vec3,
    rest_summary: Summary,
    rest_higher_summary: Summary,
    /// Sum of `|m| r_cut^4` across cut/graded leaves (for `l = 4` internal residual bound).
    cut_internal_a4: f64,
    /// Sum of `|m| (5 |pos - rest_com| r_cut^4 + r_cut^5)` across cut/graded leaves (`l = 5`).
    cut_internal_a5: f64,
}

impl SwayFarMergeRig {
    /// Builds a [`SwayFarMergeRig`] from an already-compiled rig and its per-bone rest [`VoxTree`]s.
    ///
    /// # Panics
    /// When `rig.bones.is_empty()` or `trees.len() != rig.bones.len()`.
    #[must_use]
    pub fn from_trees(rig: &RigSpec, compiled: Arc<CompiledRig>, trees: &[VoxTree]) -> Self {
        assert!(!rig.bones.is_empty(), "swaying rig must have at least one bone");
        assert_eq!(trees.len(), rig.bones.len(), "one VoxTree per bone");
        let n = rig.bones.len();
        let mut bone_masses = Vec::with_capacity(n);
        let mut bone_local_coms = Vec::with_capacity(n);
        let mut bone_centres_com = Vec::with_capacity(n);
        let mut bone_tensor_norms = Vec::with_capacity(n);
        let mut bone_summaries = Vec::with_capacity(n);
        let mut all_cut_residuals = Vec::new();
        let mut total_mass = 0.0;
        let mut cm_acc = Vec3::ZERO;

        for (bone, tree) in rig.bones.iter().zip(trees) {
            let body_centre = Vec3::from_array(bone.centre);
            let (s, cuts) = summary_from_vox_tree(tree, body_centre);
            all_cut_residuals.extend(cuts);
            let m = s.mass;
            let local_com = if m != 0.0 { Vec3::from_array(s.first) * (1.0 / m) } else { Vec3::ZERO };
            let mut s_origin = s;
            s_origin.centre = Vec3::ZERO;
            let s_com = s_origin.shifted(local_com);
            let fnorm = second_moment_frob(&s_com.second);
            let com_in_body = body_centre + local_com;
            bone_masses.push(m);
            bone_local_coms.push(local_com);
            bone_centres_com.push(com_in_body);
            bone_tensor_norms.push(fnorm);
            bone_summaries.push(s);
            total_mass += m;
            cm_acc = cm_acc + com_in_body * m;
        }
        let rest_com_body = if total_mass > 0.0 { cm_acc * (1.0 / total_mass) } else { Vec3::ZERO };
        let rest_summary = Summary::sum(rest_com_body, &bone_summaries);
        let mut rest_higher_summary = rest_summary;
        rest_higher_summary.mass = 0.0;
        rest_higher_summary.first = [0.0; 3];
        rest_higher_summary.absolute = [0.0; ABSOLUTE_ORDERS];

        let mut cut_internal_a4 = 0.0;
        let mut cut_internal_a5 = 0.0;
        for (pos_body, a4, a5) in all_cut_residuals {
            let d = (pos_body - rest_com_body).length();
            cut_internal_a4 += a4;
            cut_internal_a5 += 5.0 * d * a4 + a5;
        }

        Self {
            compiled,
            pivot_body: Vec3::from_array(rig.bones[0].head),
            bone_masses,
            bone_local_coms,
            bone_centres_com,
            bone_tensor_norms,
            total_mass,
            rest_com_body,
            rest_summary,
            rest_higher_summary,
            cut_internal_a4,
            cut_internal_a5,
        }
    }

    /// Total mass of the rig across all bones, kilograms.
    #[must_use]
    pub const fn total_mass(&self) -> f64 {
        self.total_mass
    }

    /// Rest centre of mass in the rig's body frame, metres.
    #[must_use]
    pub const fn rest_com_body(&self) -> Vec3 {
        self.rest_com_body
    }

    /// Combined rest [`Summary`] of all bones about [`Self::rest_com_body`].
    #[must_use]
    pub const fn rest_summary(&self) -> &Summary {
        &self.rest_summary
    }

    /// Instantaneous centre of mass in the rig's body frame at scene time `t`, metres.
    #[must_use]
    pub fn instantaneous_com_body(&self, t: Time) -> Vec3 {
        if !self.compiled.is_moving() || self.total_mass == 0.0 {
            return self.rest_com_body;
        }
        let poses = self.compiled.transforms(t);
        let mut sum = Vec3::ZERO;
        for (i, pose) in poses.iter().enumerate() {
            let p = if pose.rotation.is_identity() {
                pose.position + self.bone_centres_com[i]
            } else {
                pose.position + pose.rotation.rotate(self.bone_centres_com[i])
            };
            sum = sum + p * self.bone_masses[i];
        }
        sum * (1.0 / self.total_mass)
    }

    /// Rigid lean rotation about [`Self::pivot_body`] tracking `com_body` from [`Self::rest_com_body`].
    #[must_use]
    pub fn lean_rotation(&self, com_body: Vec3) -> Quat {
        let r0 = self.rest_com_body - self.pivot_body;
        let rt = com_body - self.pivot_body;
        if r0.dot(r0) > 0.0 && rt.dot(rt) > 0.0 { Quat::between(r0, rt) } else { Quat::IDENTITY }
    }

    /// Placed static higher-order multipole summary (`l = 2..=kept`, zero monopole & dipole) in
    /// world coordinates for `body_pose` (`MovingPointMass`).
    #[must_use]
    pub fn placed_rest_higher(&self, body_pose: Pose) -> Summary {
        let mut s = self.rest_higher_summary.turned(body_pose.rotation);
        s.centre = body_pose.apply(self.rest_com_body);
        s
    }

    /// Computes the far-merge plan and exact second-moment ledger for one tower with optional
    /// hysteresis state `previous` and custom `coarsen_factor` in `(0, 1]`.
    #[must_use]
    pub fn plan_tower_with_band(
        &self,
        reader: &Reader,
        tower: Vec3,
        body_pose: Pose,
        tolerance_rad: f64,
        previous: Option<SwayMergeRung>,
        coarsen_factor: f64,
    ) -> SwayTowerMergePlan {
        let (sm_l1, sm_l2, max_cm_shift) = self.compiled.sway_far_merge_ledgers(
            &self.bone_masses,
            &self.bone_local_coms,
            &self.bone_tensor_norms,
            body_pose,
            tower,
            reader,
        );
        let mut placed_rest = self.rest_summary.turned(body_pose.rotation);
        placed_rest.centre = body_pose.apply(self.rest_com_body);

        // `RigidLean` rotates rigidly about `com_world(t)`, so its rest `absolute[l]`, `reach`,
        // and cut internal residuals (`a4`, `a5`) about `com_world(t)` are rotation-invariant,
        // while `com_world(t)` can approach the tower segment to `r_min = d_rest - max_cm_shift`.
        let mut nodes = Vec::with_capacity(2);
        nodes.push(placed_rest);
        if self.cut_internal_a4 > 0.0 || self.cut_internal_a5 > 0.0 {
            let mut cut_s = Summary::empty(placed_rest.centre);
            cut_s.kept = 3;
            cut_s.absolute[0] = 1.0;
            cut_s.absolute[4] = self.cut_internal_a4;
            cut_s.absolute[5] = self.cut_internal_a5;
            cut_s.reach = placed_rest.reach;
            nodes.push(cut_s);
        }

        let b1 = reader.read(tower, &MinDistanceLedgerSource { nodes: &nodes, shift: max_cm_shift }, READOUT);
        let mp_l1 = b1.lower.abs() + b1.upper.abs();

        let b2 = reader.read(tower, &MinDistanceLedgerSource { nodes: &nodes, shift: 0.0 }, READOUT);
        let mp_l2 = b2.lower.abs() + b2.upper.abs();

        let ledger_rigid_lean = sm_l1 + mp_l1;
        let ledger_point_mass = sm_l2 + mp_l2;
        let rung = select_sway_merge_rung_with_band(
            previous,
            ledger_rigid_lean,
            ledger_point_mass,
            tolerance_rad,
            coarsen_factor,
        );
        let ledger = match rung {
            SwayMergeRung::FullPieces => 0.0,
            SwayMergeRung::RigidLean => ledger_rigid_lean,
            SwayMergeRung::MovingPointMass => ledger_point_mass,
        };
        SwayTowerMergePlan {
            rung,
            ledger,
            ledger_rigid_lean,
            ledger_point_mass,
            second_moment_l1: sm_l1,
            second_moment_l2: sm_l2,
            multipole_bound_l1: mp_l1,
            multipole_bound_l2: mp_l2,
        }
    }

    /// Computes the far-merge plan at one tower using [`DEFAULT_MERGE_HYSTERESIS_RATIO`] (`0.25`).
    #[must_use]
    pub fn plan_tower(
        &self,
        reader: &Reader,
        tower: Vec3,
        body_pose: Pose,
        tolerance_rad: f64,
        previous: Option<SwayMergeRung>,
    ) -> SwayTowerMergePlan {
        self.plan_tower_with_band(
            reader,
            tower,
            body_pose,
            tolerance_rad,
            previous,
            DEFAULT_MERGE_HYSTERESIS_RATIO,
        )
    }

    /// Computes per-tower far-merge plans across an array of towers.
    ///
    /// # Panics
    /// When `readers.len() != towers.len()` or `previous` is `Some` with mismatched length.
    #[must_use]
    pub fn plan_towers<R: std::borrow::Borrow<Reader>>(
        &self,
        readers: &[R],
        towers: &[Vec3],
        body_pose: Pose,
        tolerance_rad: f64,
        previous: Option<&[SwayMergeRung]>,
    ) -> Vec<SwayTowerMergePlan> {
        assert_eq!(readers.len(), towers.len(), "one reader per tower");
        if let Some(prev) = previous {
            assert_eq!(prev.len(), towers.len(), "one previous rung per tower");
        }
        readers
            .iter()
            .zip(towers)
            .enumerate()
            .map(|(idx, (r, &t))| {
                let prev = previous.map(|p| p[idx]);
                self.plan_tower(r.borrow(), t, body_pose, tolerance_rad, prev)
            })
            .collect()
    }
}

/// Gravity [`Source`] evaluating a far-merged swaying rig (`RigidLean` or `MovingPointMass`)
/// (`TASK-S6-36`, `docs/research/sway.md` §4.6).
pub struct FarMergeSwaySource {
    rig: Arc<SwayFarMergeRig>,
    poses: Arc<Poses>,
    body_index: usize,
    exists: (Time, Time),
    breaks: Vec<Time>,
    rung: SwayMergeRung,
    /// When `true`, `MovingPointMass` freezes the centre of mass at rest (fixed-centre control).
    fixed_centre_control: bool,
    /// When `true`, `MovingPointMass` evaluates the static higher-order rest moments inline at each
    /// flight node instead of relying on the caller to add a precomputed per-tower static offset.
    include_rest_higher: bool,
}

impl FarMergeSwaySource {
    /// Creates a [`FarMergeSwaySource`] for `body_index` at `rung`.
    #[must_use]
    pub fn new(
        rig: Arc<SwayFarMergeRig>,
        poses: Arc<Poses>,
        body_index: usize,
        exists: (Time, Time),
        breaks: Vec<Time>,
        rung: SwayMergeRung,
        include_rest_higher: bool,
    ) -> Self {
        Self {
            rig,
            poses,
            body_index,
            exists,
            breaks,
            rung,
            fixed_centre_control: false,
            include_rest_higher,
        }
    }

    /// Enables or disables the fixed-centre merge control (freezes CoM motion to rest).
    #[must_use]
    pub const fn with_fixed_centre_control(mut self, fixed: bool) -> Self {
        self.fixed_centre_control = fixed;
        self
    }

    /// Precomputes the time-independent static higher-order rest audited reading (`l = 2..=kept`)
    /// for a static body with infinite lifetime (`exists == (Time::MIN, Time::MAX)`) under
    /// `MovingPointMass`.
    #[must_use]
    pub fn static_rest_higher_reading(&self, reader: &Reader, tower: Vec3, body_pose: Pose) -> Audited {
        let higher = self.rig.placed_rest_higher(body_pose);
        reader.read_to(tower, &FarSource(higher), READOUT, PHASE_TOLERANCE)
    }
}

impl Source for FarMergeSwaySource {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        if time < self.exists.0 || time >= self.exists.1 {
            return [0.0, 0.0];
        }
        let body_pose = self.poses.pose(self.body_index, time);
        let com_body = if self.fixed_centre_control {
            self.rig.rest_com_body
        } else {
            self.rig.instantaneous_com_body(time)
        };
        let com_world = body_pose.apply(com_body);
        match self.rung {
            SwayMergeRung::RigidLean => {
                let lean =
                    if self.fixed_centre_control { Quat::IDENTITY } else { self.rig.lean_rotation(com_body) };
                let rot_world = if lean.is_identity() {
                    body_pose.rotation
                } else if body_pose.rotation.is_identity() {
                    lean
                } else {
                    body_pose.rotation.mul(lean)
                };
                let placed = self.rig.rest_summary.turned(rot_world);
                let at = com_world - tower;
                heights.map(|h| {
                    placed.difference([-at.x, -at.y], h + lower - at.z, h + upper - at.z, lower - upper)
                })
            }
            SwayMergeRung::MovingPointMass | SwayMergeRung::FullPieces => {
                let mut out = Mass::point(self.rig.total_mass, |_| com_world)
                    .difference(tower, heights, lower, upper, time);
                if self.include_rest_higher {
                    let higher = self.rig.placed_rest_higher(body_pose);
                    let at = higher.centre - tower;
                    for (slot, &h) in out.iter_mut().zip(&heights) {
                        *slot += higher.difference(
                            [-at.x, -at.y],
                            h + lower - at.z,
                            h + upper - at.z,
                            lower - upper,
                        );
                    }
                }
                out
            }
        }
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        if self.exists.0 > from && self.exists.0 < to {
            out.push(self.exists.0);
        }
        if self.exists.1 > from && self.exists.1 < to {
            out.push(self.exists.1);
        }
        for &b in &self.breaks {
            if b > from && b < to {
                out.push(b);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use cav_core::forward::{Instrument, Reader};
    use cav_core::voxel::summary::Summary;
    use cav_core::{Pose, Vec3};

    use super::MinDistanceLedgerSource;
    use crate::rig::{SwayWindProfile, SwayWindSpec, TreeRigSpec};
    use crate::vehicle::far::READOUT;

    #[test]
    fn far_merge_ledgers_propagates_nan_on_non_finite_inputs() {
        let mut spec = TreeRigSpec::sway_oak();
        spec.wind = Some(SwayWindSpec {
            seed: 2_026_036,
            direction: [1.0, 0.0],
            ground_z: 0.0,
            reference_height: 10.0,
            u_star: 2.0,
            profile: SwayWindProfile::LogLaw { roughness_length: 0.12, displacement: 0.0 },
            gust_harmonics: 4,
            min_frequency: 0.25,
            max_frequency: 1.0,
            lateral_scale: 0.0,
            lateral_spread: 2.8,
        });
        let built = spec.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap();
        let compiled = built.rig.compiled().unwrap();
        let n = built.rig.bones.len();
        let masses = vec![10.0; n];
        let coms = vec![Vec3::ZERO; n];
        let tensors = vec![1.0; n];
        let reader = Reader::new(Instrument::aion10());

        let mut bad_com = coms.clone();
        bad_com[0] = Vec3::new(f64::NAN, 0.0, 0.0);
        let (l1, l2, sh) = compiled.sway_far_merge_ledgers(
            &masses,
            &bad_com,
            &tensors,
            Pose::at(Vec3::ZERO),
            Vec3::ZERO,
            &reader,
        );
        assert!(l1.is_nan() && l2.is_nan() && sh.is_nan());

        let mut bad_tensor = tensors;
        bad_tensor[0] = f64::NAN;
        let (l1, l2, sh) = compiled.sway_far_merge_ledgers(
            &masses,
            &coms,
            &bad_tensor,
            Pose::at(Vec3::ZERO),
            Vec3::ZERO,
            &reader,
        );
        assert!(l1.is_nan() && l2.is_nan() && sh.is_nan());

        let s = Summary::of_cubes(Vec3::new(20.0, 0.0, 0.0), [(Vec3::ZERO, 100.0, 1.0)]);
        let inf_read =
            reader.read(Vec3::ZERO, &MinDistanceLedgerSource { nodes: &[s], shift: 25.0 }, READOUT);
        assert!(inf_read.lower.is_infinite() || inf_read.upper.is_infinite());
    }
}
