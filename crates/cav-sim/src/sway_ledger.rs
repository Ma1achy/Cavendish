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

    /// Merges another source's sway ledger into `self`, summing unread bounds per tower.
    pub fn merge(&mut self, other: &Self) {
        self.tolerance = self.tolerance.min(other.tolerance);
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

/// Conservative first-order bound `B(tower)` for a voxelised [`VoxTree`] whose material carries a
/// [`SwayRuleSpec`] (`TASK-S6-34` visual sway), placed at `body_pose` under mean wind direction
/// `wind_dir_xy` (`sway.md` §§1, 3).
#[must_use]
pub fn visual_material_sway_bound(
    reader: &Reader,
    tower: Vec3,
    rule: &SwayRuleSpec,
    tree: &VoxTree,
    body_pose: Pose,
    wind_dir_xy: [f64; 2],
) -> f64 {
    if rule.kind == SwayKind::None || tree.leaves.is_empty() {
        return 0.0;
    }
    let dir_len = (wind_dir_xy[0] * wind_dir_xy[0] + wind_dir_xy[1] * wind_dir_xy[1]).sqrt();
    let wind_dir = if dir_len > 0.0 {
        Vec3::new(wind_dir_xy[0] / dir_len, wind_dir_xy[1] / dir_len, 0.0)
    } else {
        Vec3::X
    };
    let amp = rule.amplitude_m.abs() + rule.flutter_amplitude_m.abs();
    if amp == 0.0 {
        return 0.0;
    }
    let disp = wind_dir * amp;
    let samples: Vec<SwaySample> = tree
        .leaves
        .iter()
        .map(|leaf| {
            let m = tree.leaf_moments(leaf);
            SwaySample { position: body_pose.apply(m.centre), mass_kg: m.mass, amplitude: disp }
        })
        .collect();
    bound_samples(reader, tower, &samples)
}
