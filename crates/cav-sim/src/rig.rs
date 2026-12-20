//! Walkers and swaying trees: an articulated figure or beam hierarchy on per-bone voxel trees
//! (TASK-S6-02, TASK-S6-30; `docs/slices/S6.md` §2, `docs/research/sway.md` §2.2).
//!
//! A body with a [`RigSpec`] is a skeleton. Each [`BoneSpec`] has a joint (its `head`), a
//! parent, a part (a [`ShapeSpec`], voxelised once into a tree in the bone's own frame) and a
//! mass. A [`Gait`] turns the bones as closed-form sinusoids in time (`Walk` for a stepping
//! figure, `Sway` for steady-state modal beam response to [`cav_core::wind::AnalyticWind`]), and
//! [`RigSpec::transforms`] composes them down the skeleton (forward kinematics).
//!
//! **One source.** The read takes the walker as one source ([`Rigged`]): every bone's tree is a
//! [`cav_core::voxel::TreeBody`] placed and turned by the bone's pose, composed with the body's own
//! pose (its motion and orientation), and the bones' differences are summed in bone order. A pose
//! never touches a leaf: the trees are made once at rest, so the walker's mass is the parts'
//! masses summed in bone order, the same bits in every pose ([`RigSpec::mass`]).
//!
//! **Frames.** The rest pose is written in the body's frame (metres, x east, y north, z up at
//! rest with no orientation, the origin at the body's position): a bone's `head` is its joint and
//! its `centre` is where its part's centre sits. A bone's pose ([`RigSpec::transforms`]) maps a
//! rest-frame point `x` to `c + R x` in the body's frame, turning about the bone's head, with the
//! head carried by the parent: `c + R head` is the parent's image of `head`, at every time.
//! Axes of a swing are in the body's frame at rest (a unit vector). Angles are written in
//! degrees, frequencies in hertz, and reduced exactly from the instant through
//! [`cav_core::time::turns`] and the portable trig ([`cav_core::trig`]), as
//! [`crate::Orientation`]'s are: the same bits on every platform.
//!
//! **Gait.** `Walk { step_frequency, stride, swing }`: a bone's swing about `axis` is
//! `amplitude · sin(2π · harmonic · (step_frequency / 2) · t + phase)`. A step is half a gait
//! cycle (a leg swings once every two steps), so `harmonic: 1` is the stride's own cycle and
//! `harmonic: 2` is once a step (a knee that bends on every step). Swings on the same bone are
//! composed in the order written. `stride` is the step length, metres: the walker's speed on the
//! level is `stride · step_frequency` ([`Gait::speed`]), which a path should match (the feet are
//! not planted by this module: the camera's body, TASK-S6-20, plants them).
//!
//! **Allowed dependencies.** `cav-core` and the scene's own types only.

use std::sync::Arc;

use cav_core::time::{Time, turns};
use cav_core::trig::sin_turns;
use cav_core::voxel::kernel::TreeBody;
use cav_core::{Pose, Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::materials::MaterialSpec;
use crate::{Poses, Representation, ShapeSpec};

pub mod sway;
pub mod tree;

pub use sway::{
    BendingMode, ChainBeamSpec, DEFAULT_AIR_DENSITY_KG_PER_M3, DEFAULT_BASE_STIFFNESS_FACTOR,
    DEFAULT_SWAY_MODES, MAX_SWAY_MODES, SwayJointSpec, SwaySpec, SwayWindProfile, SwayWindSpec, chain_modes,
    chain_modes_with,
};
pub use tree::{
    DEFAULT_BRANCH_COUNT, DEFAULT_BRANCH_MASS_KG, DEFAULT_BRANCH_PIECES, DEFAULT_FALLBACK_SWAY_DAMPING_RATIO,
    DEFAULT_FOLIAGE_MASS_KG, DEFAULT_FOLIAGE_SCAFFOLD_RADIUS_M, DEFAULT_NEAR_RADIUS_M, DEFAULT_STEM_MASS_KG,
    DEFAULT_STEM_PIECES, GeneratedTreeRig, TreeCrownShape, TreeMassBreakdown, TreeRigSpec,
    single_material_library_tree_masses,
};

/// The most bones a rig has.
pub const MAX_BONES: usize = 64;
/// The most swings a gait has.
pub const MAX_SWINGS: usize = 256;
/// The furthest any rest-pose point of a rig is from the body's origin, metres.
pub const MAX_REACH: f64 = 100.0;
/// The fastest a gait steps, steps per second.
pub const MAX_STEP_FREQUENCY: f64 = 20.0;
/// The most harmonics of the stride cycle a swing may use.
pub const MAX_HARMONIC: u32 = 8;

/// A skeleton: bones, how they move, and how they are skinned.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RigSpec {
    /// The bones, parents before children: the first is the root (no parent). At most
    /// [`MAX_BONES`]. The walker's masses and its read are summed in this order.
    pub bones: Vec<BoneSpec>,
    /// How the bones move. Rest (the default, not written) holds every bone at its rest pose.
    #[serde(default, skip_serializing_if = "Gait::is_still")]
    pub gait: Gait,
    /// How a bone's matter follows it. Each bone's own tree (the default, not written).
    #[serde(default, skip_serializing_if = "Skin::is_bones")]
    pub skin: Skin,
}

/// One bone: a joint, a parent and a part of the body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BoneSpec {
    /// Its name; no two bones share one. At most 200 characters.
    #[schemars(length(min = 1, max = 200))]
    pub name: String,
    /// The bone it hangs from, by name; none for the root, which is the first bone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1, max = 200))]
    pub parent: Option<String>,
    /// Its joint at rest, in the body's frame, metres: what the bone turns about, and where its
    /// parent carries it.
    #[schemars(extend("x-unit" = "m"))]
    pub head: [f64; 3],
    /// Where its part's centre sits at rest, in the body's frame, metres.
    #[schemars(extend("x-unit" = "m"))]
    pub centre: [f64; 3],
    /// The solid it carries, voxelised once into a tree in the bone's own frame (the shape centred
    /// on `centre` at rest). Read `Exact` is not supported for a bone.
    pub part: ShapeSpec,
    /// What the part weighs, kilograms, when it has no material (for gravity, a part with a
    /// material weighs its density times its volume as voxelised; [`Gait::Sway`] always uses this
    /// field as the piece's dynamic mass in the modal inertia matrix `M_rel`).
    #[schemars(range(max = 1.0e12), extend("exclusiveMinimum" = 0.0))]
    #[schemars(extend("x-unit" = "kg"))]
    pub mass: f64,
}

/// How a rig's bones move.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub enum Gait {
    /// Every bone at its rest pose, at every time.
    #[default]
    Still,
    /// Closed-form sinusoids: a stepping figure.
    Walk {
        /// Steps per second, hertz. A leg swings once every two steps.
        #[schemars(range(max = 20.0), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "Hz"))]
        step_frequency: f64,
        /// The length of one step on the level, metres: the walker's speed is this times
        /// `step_frequency`.
        #[schemars(range(max = 5.0), extend("exclusiveMinimum" = 0.0))]
        #[schemars(extend("x-unit" = "m"))]
        stride: f64,
        /// The swings, at most [`MAX_SWINGS`].
        swing: Vec<Swing>,
    },
    /// A named clip of an imported rig (TASK-S6-17): not yet read; refused in words.
    Clip {
        /// The clip's name.
        name: String,
    },
    /// Closed-form modal beam sway driven by [`cav_core::wind::AnalyticWind`] (`TASK-S6-30`,
    /// `docs/research/sway.md` §2.2): each joint turns as a sum of steady-state harmonic mode
    /// responses with portable trig and no time-stepping solver.
    Sway(Box<SwaySpec>),
}

impl Gait {
    /// Whether this is [`Gait::Still`] (what a file does not write).
    #[must_use]
    pub const fn is_still(&self) -> bool {
        matches!(self, Self::Still)
    }

    /// The walker's speed on the level, metres per second: `stride · step_frequency`, or 0 for a
    /// gait that does not step.
    #[must_use]
    pub fn speed(&self) -> f64 {
        match self {
            Self::Walk { step_frequency, stride, .. } => step_frequency * stride,
            _ => 0.0,
        }
    }
}

/// One bone's swing about one axis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Swing {
    /// The bone that swings, by name.
    #[schemars(length(min = 1, max = 200))]
    pub bone: String,
    /// The axis it turns about, through the bone's head: a unit vector in the body's frame at
    /// rest.
    #[schemars(extend("x-unit" = "1"))]
    pub axis: [f64; 3],
    /// How far it swings either side of rest, degrees, from 0 to 180.
    #[schemars(range(min = 0.0, max = 180.0))]
    #[schemars(extend("x-unit" = "°"))]
    pub amplitude: f64,
    /// Where in its cycle it is at `t = 0`, degrees.
    #[serde(default)]
    #[schemars(range(min = -3.6e5, max = 3.6e5))]
    #[schemars(extend("x-unit" = "°"))]
    pub phase: f64,
    /// Which multiple of the stride cycle (`step_frequency / 2`) it swings at, from 1 to
    /// [`MAX_HARMONIC`]: 1 (the default) is once a stride, 2 once a step.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    #[schemars(range(min = 1, max = 8))]
    #[schemars(extend("x-unit" = "1"))]
    pub harmonic: u32,
}

const fn one() -> u32 {
    1
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_one(h: &u32) -> bool {
    *h == 1
}

/// How a bone's matter follows its bone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Skin {
    /// Each bone's part is its own voxel tree, read with the bone's pose: the per-bone trees. (A
    /// cage that blends between bones is TASK-S6-08's.)
    #[default]
    Bones,
}

impl Skin {
    /// Whether this is [`Skin::Bones`] (what a file does not write).
    #[must_use]
    pub const fn is_bones(&self) -> bool {
        matches!(self, Self::Bones)
    }
}

fn in_turns(degrees: f64) -> f64 {
    degrees / 360.0
}

impl RigSpec {
    /// The index of each bone's parent (`None` for the root), assuming a valid rig: a name that
    /// is not found, or found later, gives `None`.
    #[must_use]
    pub fn parents(&self) -> Vec<Option<usize>> {
        self.bones
            .iter()
            .enumerate()
            .map(|(i, bone)| {
                let name = bone.parent.as_deref()?;
                self.bones[..i].iter().position(|b| b.name == name)
            })
            .collect()
    }

    /// The index of the bone named `name`.
    #[must_use]
    pub fn bone(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }

    /// How far below the body's origin the lowest point of the rig's parts is at rest, metres (0
    /// when nothing is below it): what lifts a standing figure onto the surface it is put on. A
    /// part whose box is not known without a file counts as its centre.
    #[must_use]
    pub fn lowest(&self) -> f64 {
        self.bones
            .iter()
            .map(|b| b.centre[2] + b.part.kind.bounds().map_or(0.0, |a| a.lo.z))
            .fold(0.0_f64, f64::min)
            .abs()
    }

    /// The radius of the sphere about the body's origin that holds the rig's parts at rest,
    /// metres: what framing the figure fits into a view.
    #[must_use]
    pub fn reach(&self) -> f64 {
        self.bones
            .iter()
            .map(|b| {
                let far = b.part.kind.bounds().map_or(0.0, |a| a.lo.length().max(a.hi.length()));
                Vec3::from_array(b.centre).length() + far
            })
            .fold(0.0_f64, f64::max)
    }

    /// Whether any bone ever moves from its rest pose: a stepping gait with swings, or an active
    /// modal wind sway.
    #[must_use]
    pub fn is_moving(&self) -> bool {
        match &self.gait {
            Gait::Walk { swing, .. } => !swing.is_empty(),
            Gait::Sway(_) => self.compiled().is_ok_and(|c| c.is_moving()),
            Gait::Still | Gait::Clip { .. } => false,
        }
    }

    /// The fastest swing or gust harmonic driving the rig, hertz: 0 for a rig that does not move.
    /// A walker's comb is at multiples of this and the stride cycle ([`Gait`]).
    #[must_use]
    pub fn frequency(&self) -> f64 {
        match &self.gait {
            Gait::Walk { step_frequency, swing, .. } => {
                swing.iter().map(|s| f64::from(s.harmonic)).fold(0.0, f64::max) * 0.5 * step_frequency
            }
            Gait::Sway(_) => self.compiled().map_or(0.0, |c| c.frequency()),
            Gait::Still | Gait::Clip { .. } => 0.0,
        }
    }

    /// Precompiles parent links and any [`Gait::Sway`] beam modes and gust response tables once, so
    /// repeated pose evaluations across quadrature nodes or frames perform no matrix solves and
    /// return the exact bits of [`Self::transforms`] and [`Self::bone_pose`].
    ///
    /// # Errors
    /// When the skeleton's parent links or [`Gait::Sway`] parameters are invalid, in words.
    pub fn compiled(&self) -> Result<CompiledRig, String> {
        CompiledRig::new(self)
    }

    /// The swings' turn of every bone at `t`, in the bone's parent's frame at rest: the gait's
    /// own, before the skeleton composes them. [`Quat::IDENTITY`] exactly for a bone with no swing
    /// and for every bone of a gait that does not move.
    #[must_use]
    pub fn local_turns(&self, t: impl Into<Time>) -> Vec<Quat> {
        let t = t.into();
        if matches!(self.gait, Gait::Sway(_)) {
            return self
                .compiled()
                .map_or_else(|_| vec![Quat::IDENTITY; self.bones.len()], |c| c.local_turns(t));
        }
        (0..self.bones.len()).map(|i| self.local_turn(i, t)).collect()
    }

    /// Bone `i`'s own swings at `t`, composed in the order written ([`Self::local_turns`]'s `i`th,
    /// the same bits, for the cost of that bone's swings alone).
    ///
    /// # Panics
    /// When there is no bone `i`.
    #[must_use]
    pub fn local_turn(&self, i: usize, t: Time) -> Quat {
        let name = &self.bones[i].name;
        match &self.gait {
            Gait::Walk { step_frequency, swing, .. } => walk_local_turn(name, *step_frequency, swing, t),
            Gait::Sway(_) => self.compiled().map_or(Quat::IDENTITY, |c| c.local_turn(i, t)),
            Gait::Still | Gait::Clip { .. } => Quat::IDENTITY,
        }
    }

    /// Forward kinematics: every bone's pose at `t`, the map from the rest frame to the body's
    /// frame (`x ↦ position + rotation · x`). A bone turns about its head, which its parent
    /// carries: `position + rotation · head` is the parent's image of the head, at every time. The
    /// root turns about its own head. At rest every pose is the identity, exactly.
    ///
    /// Takes the skeleton in order, parents first. Use [`Self::bone_pose`] for one bone.
    #[must_use]
    pub fn transforms(&self, t: impl Into<Time>) -> Vec<Pose> {
        let local = self.local_turns(t);
        let mut poses: Vec<Pose> = Vec::with_capacity(self.bones.len());
        let parents = self.parents();
        for (i, bone) in self.bones.iter().enumerate() {
            let head = Vec3::from_array(bone.head);
            poses.push(compose(parents[i].map(|p| poses[p]), local[i], head));
        }
        poses
    }

    /// One bone's pose at `t`, from its ancestors alone: [`Self::transforms`]'s `i`th, the same bits,
    /// at a cost of the bone's depth and not the skeleton's size.
    ///
    /// # Panics
    /// When there is no bone `i`.
    #[must_use]
    pub fn bone_pose(&self, i: usize, t: impl Into<Time>) -> Pose {
        self.bone_pose_with(&self.parents(), i, t.into())
    }

    /// [`Self::bone_pose`] given [`Self::parents`] already made (what a read asks at every node).
    ///
    /// # Panics
    /// When there is no bone `i`.
    #[must_use]
    pub fn bone_pose_with(&self, parents: &[Option<usize>], i: usize, t: Time) -> Pose {
        if matches!(self.gait, Gait::Sway(_))
            && let Ok(compiled) = self.compiled()
        {
            return compiled.bone_pose(i, t);
        }
        let mut chain = vec![i];
        while let Some(p) = parents[*chain.last().expect("a chain")] {
            chain.push(p);
        }
        let mut pose: Option<Pose> = None;
        for &k in chain.iter().rev() {
            pose = Some(compose(pose, self.local_turn(k, t), Vec3::from_array(self.bones[k].head)));
        }
        pose.expect("a root")
    }

    /// Where bone `i`'s part's centre is at `t`, in the body's frame, metres.
    ///
    /// # Panics
    /// When there is no bone `i`.
    #[must_use]
    pub fn centre_at(&self, i: usize, t: impl Into<Time>) -> Vec3 {
        self.centre_with(&self.parents(), i, t.into())
    }

    /// [`Self::centre_at`] given [`Self::parents`] already made.
    ///
    /// # Panics
    /// When there is no bone `i`.
    #[must_use]
    pub fn centre_with(&self, parents: &[Option<usize>], i: usize, t: Time) -> Vec3 {
        let pose = self.bone_pose_with(parents, i, t);
        let centre = Vec3::from_array(self.bones[i].centre);
        place(&pose, centre)
    }

    /// Each bone's tree, made once at rest in the bone's own frame (the part centred on the
    /// origin), in bone order.
    ///
    /// # Errors
    /// When a part cannot be voxelised, in the voxeliser's words with the bone's name.
    pub fn trees(&self, materials: &[MaterialSpec]) -> Result<Vec<cav_core::voxel::VoxTree>, String> {
        self.bones
            .iter()
            .map(|bone| {
                bone.part.tree(bone.mass, materials).map_err(|why| format!("bone `{}`: {why}", bone.name))
            })
            .collect()
    }

    /// What the walker weighs, kilograms: the parts' trees' masses summed in bone order, the same
    /// bits in every pose (no pose touches a leaf).
    ///
    /// # Errors
    /// As [`Self::trees`].
    pub fn mass(&self, materials: &[MaterialSpec]) -> Result<f64, String> {
        let mut total = 0.0;
        for tree in self.trees(materials)? {
            total += tree.body().mass;
        }
        Ok(total)
    }

    /// Checks the numbers: finite and inside their ranges, names that are unique, parents that
    /// come before their children, axes of length 1, a gait that exists.
    ///
    /// # Errors
    /// The first field that fails, by its path under `at` (such as `bodies[0].rig`).
    pub fn validate(&self, at: &str, materials: &[MaterialSpec]) -> Result<(), String> {
        let vec3 = |name: &str, v: [f64; 3]| {
            let reach = Vec3::from_array(v).length();
            (v.iter().all(|c| c.is_finite()) && reach <= MAX_REACH).then_some(()).ok_or_else(|| {
                format!("{at}.{name}: {v:?} m must be finite and within {MAX_REACH} m of the body's origin")
            })
        };
        if self.bones.is_empty() || self.bones.len() > MAX_BONES {
            return Err(format!("{at}.bones: {} bones; a rig has from 1 to {MAX_BONES}", self.bones.len()));
        }
        for (i, bone) in self.bones.iter().enumerate() {
            let here = format!("{at}.bones[{i}]");
            if bone.name.trim().is_empty() || bone.name.chars().count() > 200 {
                return Err(format!("{here}.name: from 1 to 200 characters"));
            }
            if self.bones[..i].iter().any(|b| b.name == bone.name) {
                return Err(format!("{here}.name: `{}` is used twice", bone.name));
            }
            match (&bone.parent, i) {
                (Some(p), 0) => {
                    return Err(format!(
                        "{here}.parent: `{p}`; the first bone is the root and has no parent"
                    ));
                }
                (None, k) if k > 0 => {
                    return Err(format!(
                        "{here}.parent: bone `{}` needs a parent (only the first bone is the root)",
                        bone.name
                    ));
                }
                (Some(p), _) => {
                    if !self.bones[..i].iter().any(|b| &b.name == p) {
                        return Err(format!(
                            "{here}.parent: `{p}` is not a bone before `{}` (parents are written before their children)",
                            bone.name
                        ));
                    }
                }
                (None, _) => {}
            }
            vec3(&format!("bones[{i}].head"), bone.head)?;
            vec3(&format!("bones[{i}].centre"), bone.centre)?;
            if !(bone.mass.is_finite() && bone.mass > 0.0 && bone.mass <= 1.0e12)
                && bone.part.material.is_none()
            {
                return Err(format!("{here}.mass: {} kg must be above 0 and at most 1e12", bone.mass));
            }
            bone.part.validate(&format!("{here}.part"))?;
            bone.part.materials(materials, &format!("{here}.part.material"))?;
            if bone.part.representation == Representation::Exact {
                return Err(format!(
                    "{here}.part.representation: a bone's part is read by its voxels; `Exact` is for a body's own shape"
                ));
            }
        }
        match &self.gait {
            Gait::Still => {}
            Gait::Clip { name } => {
                return Err(format!(
                    "{at}.gait.Clip: clip `{name}`; clips come with the glTF import (TASK-S6-17) and are not read yet"
                ));
            }
            Gait::Walk { step_frequency, stride, swing } => {
                if !(step_frequency.is_finite()
                    && *step_frequency > 0.0
                    && *step_frequency <= MAX_STEP_FREQUENCY)
                {
                    return Err(format!(
                        "{at}.gait.Walk.step_frequency: {step_frequency} Hz must be above 0 and at most {MAX_STEP_FREQUENCY}"
                    ));
                }
                if !(stride.is_finite() && *stride > 0.0 && *stride <= 5.0) {
                    return Err(format!("{at}.gait.Walk.stride: {stride} m must be above 0 and at most 5"));
                }
                if swing.len() > MAX_SWINGS {
                    return Err(format!(
                        "{at}.gait.Walk.swing: {} swings is more than {MAX_SWINGS}",
                        swing.len()
                    ));
                }
                for (k, s) in swing.iter().enumerate() {
                    let here = format!("{at}.gait.Walk.swing[{k}]");
                    if self.bone(&s.bone).is_none() {
                        return Err(format!("{here}.bone: no bone is named `{}`", s.bone));
                    }
                    let length = Vec3::from_array(s.axis).length();
                    if !(s.axis.iter().all(|c| c.is_finite())
                        && (length - 1.0).abs() <= crate::orientation::AXIS_LENGTH_TOLERANCE)
                    {
                        return Err(format!(
                            "{here}.axis: {:?} must be a unit vector; its length is {length}",
                            s.axis
                        ));
                    }
                    if !(s.amplitude.is_finite() && (0.0..=180.0).contains(&s.amplitude)) {
                        return Err(format!("{here}.amplitude: {}° must be from 0 to 180", s.amplitude));
                    }
                    if !(s.phase.is_finite() && s.phase.abs() <= 3.6e5) {
                        return Err(format!("{here}.phase: {}° must be finite and within ±360000", s.phase));
                    }
                    if !(1..=MAX_HARMONIC).contains(&s.harmonic) {
                        return Err(format!(
                            "{here}.harmonic: {} must be from 1 to {MAX_HARMONIC}",
                            s.harmonic
                        ));
                    }
                }
            }
            Gait::Sway(sway) => {
                let sway_at = format!("{at}.gait.Sway");
                sway.validate(&sway_at, &self.bones)?;
                let parents = self.parents();
                sway::CompiledSway::build_validated(&self.bones, &parents, sway, &sway_at)?;
            }
        }
        Ok(())
    }
}

fn walk_local_turn(name: &str, step_frequency: f64, swing: &[Swing], t: Time) -> Quat {
    let mut out = Quat::IDENTITY;
    for s in swing.iter().filter(|s| s.bone == name) {
        // sin(2π·(h·f/2)·t + φ): the frequency's phase is reduced exactly from the instant.
        let cycle = turns(0.5 * f64::from(s.harmonic) * step_frequency, t) + in_turns(s.phase);
        let angle = in_turns(s.amplitude) * sin_turns(cycle);
        let q = Quat::from_axis_turns(Vec3::from_array(s.axis), angle);
        out = if out.is_identity() { q } else { out.mul(q) };
    }
    out
}

#[derive(Clone, Debug)]
enum CompiledGait {
    Still,
    Walk { step_frequency: f64, swing: Vec<Swing> },
    Sway(Box<sway::CompiledSway>),
}

/// A [`RigSpec`] with its parent indices and any [`Gait::Sway`] modal beam response precompiled
/// once (`TASK-S6-30`), evaluating poses at any [`Time`] without allocations or matrix solves.
#[derive(Clone, Debug)]
pub struct CompiledRig {
    bones: Vec<BoneSpec>,
    parents: Vec<Option<usize>>,
    gait: CompiledGait,
}

impl CompiledRig {
    fn new(rig: &RigSpec) -> Result<Self, String> {
        if rig.bones.is_empty() || rig.bones.len() > MAX_BONES {
            return Err(format!("rig.bones: {} bones; a rig has from 1 to {MAX_BONES}", rig.bones.len()));
        }
        let parents = rig.parents();
        for (i, bone) in rig.bones.iter().enumerate() {
            if i == 0 && bone.parent.is_some() {
                return Err("rig.bones[0].parent: the first bone is the root and has no parent".into());
            }
            if i > 0 && parents[i].is_none() {
                return Err(format!(
                    "rig.bones[{i}].parent: bone `{}` needs a valid earlier parent",
                    bone.name
                ));
            }
        }
        let gait = match &rig.gait {
            Gait::Still => CompiledGait::Still,
            Gait::Clip { name } => {
                return Err(format!(
                    "rig.gait.Clip: clip `{name}`; clips come with the glTF import (TASK-S6-17) and are not read yet"
                ));
            }
            Gait::Walk { step_frequency, swing, .. } => {
                CompiledGait::Walk { step_frequency: *step_frequency, swing: swing.clone() }
            }
            Gait::Sway(sway) => {
                CompiledGait::Sway(Box::new(sway::CompiledSway::build(&rig.bones, &parents, sway)?))
            }
        };
        Ok(Self { bones: rig.bones.clone(), parents, gait })
    }

    /// Whether any bone ever departs from its rest pose.
    #[must_use]
    pub fn is_moving(&self) -> bool {
        match &self.gait {
            CompiledGait::Still => false,
            CompiledGait::Walk { swing, .. } => !swing.is_empty(),
            CompiledGait::Sway(sway) => sway.is_moving(),
        }
    }

    /// Highest driving frequency in hertz (`0.0` when still).
    #[must_use]
    pub fn frequency(&self) -> f64 {
        match &self.gait {
            CompiledGait::Still => 0.0,
            CompiledGait::Walk { step_frequency, swing } => {
                swing.iter().map(|s| f64::from(s.harmonic)).fold(0.0, f64::max) * 0.5 * step_frequency
            }
            CompiledGait::Sway(sway) => sway.highest_frequency_hz(),
        }
    }

    /// Precomputed along-wind natural bending modes (sorted ascending by frequency), or `None` when
    /// the gait is not [`Gait::Sway`].
    #[must_use]
    pub fn sway_modes(&self) -> Option<&[BendingMode]> {
        match &self.gait {
            CompiledGait::Sway(sway) => Some(sway.along_wind_modes()),
            _ => None,
        }
    }

    /// Precomputed cross-wind natural bending modes (sorted ascending by frequency), or `None` when
    /// the gait is not [`Gait::Sway`].
    #[must_use]
    pub fn sway_cross_modes(&self) -> Option<&[BendingMode]> {
        match &self.gait {
            CompiledGait::Sway(sway) => Some(sway.cross_wind_modes()),
            _ => None,
        }
    }

    /// Bone `i`'s own relative turn at `t`, before composition with its ancestors.
    ///
    /// # Panics
    /// When there is no bone `i`.
    #[must_use]
    pub fn local_turn(&self, i: usize, t: Time) -> Quat {
        let name = &self.bones[i].name;
        match &self.gait {
            CompiledGait::Still => Quat::IDENTITY,
            CompiledGait::Walk { step_frequency, swing } => walk_local_turn(name, *step_frequency, swing, t),
            CompiledGait::Sway(sway) => sway.local_turn(i, t),
        }
    }

    /// Every bone's own relative turn at `t`, bit-identical to [`RigSpec::local_turns`].
    #[must_use]
    pub fn local_turns(&self, t: impl Into<Time>) -> Vec<Quat> {
        let t = t.into();
        match &self.gait {
            CompiledGait::Still => vec![Quat::IDENTITY; self.bones.len()],
            CompiledGait::Walk { .. } => (0..self.bones.len()).map(|i| self.local_turn(i, t)).collect(),
            CompiledGait::Sway(sway) => sway.local_turns(t),
        }
    }

    /// Forward kinematics of all bones at `t`, bit-identical to [`RigSpec::transforms`].
    #[must_use]
    pub fn transforms(&self, t: impl Into<Time>) -> Vec<Pose> {
        let local = self.local_turns(t);
        let mut poses: Vec<Pose> = Vec::with_capacity(self.bones.len());
        for (i, bone) in self.bones.iter().enumerate() {
            let head = Vec3::from_array(bone.head);
            poses.push(compose(self.parents[i].map(|p| poses[p]), local[i], head));
        }
        poses
    }

    /// Bone `i`'s pose at `t` from its ancestors alone, bit-identical to [`RigSpec::bone_pose`].
    ///
    /// # Panics
    /// When there is no bone `i`.
    #[must_use]
    pub fn bone_pose(&self, i: usize, t: impl Into<Time>) -> Pose {
        let t = t.into();
        let mut chain = [0usize; MAX_BONES];
        let mut depth = 1usize;
        chain[0] = i;
        while let Some(p) = self.parents[chain[depth - 1]] {
            chain[depth] = p;
            depth += 1;
        }
        let mut pose: Option<Pose> = None;
        for &k in chain[..depth].iter().rev() {
            pose = Some(compose(pose, self.local_turn(k, t), Vec3::from_array(self.bones[k].head)));
        }
        pose.expect("a root")
    }

    /// Where bone `i`'s part's centre sits at `t`, in the body's frame, metres.
    ///
    /// # Panics
    /// When there is no bone `i`.
    #[must_use]
    pub fn centre_at(&self, i: usize, t: impl Into<Time>) -> Vec3 {
        let pose = self.bone_pose(i, t);
        place(&pose, Vec3::from_array(self.bones[i].centre))
    }

    /// Projected radial-vertical sway samples `(world_rest_pos, mass_kg, u_rz_m)` per bone
    /// against a vertical tower at `tower` (`TASK-S6-35`). Empty unless the gait is [`Gait::Sway`].
    pub(crate) fn sway_projected_samples(
        &self,
        bone_masses: &[f64],
        body_pose: Pose,
        tower: Vec3,
    ) -> Vec<(Vec3, f64, f64)> {
        match &self.gait {
            CompiledGait::Sway(sway) => {
                sway.projected_samples(&self.bones, &self.parents, bone_masses, body_pose, tower)
            }
            CompiledGait::Still | CompiledGait::Walk { .. } => Vec::new(),
        }
    }

    /// Second-moment far-merge ledgers `(ledger_rigid_lean, ledger_point_mass, max_com_shift_m)`
    /// at `tower` (`TASK-S6-36`). Returns `(0.0, 0.0, 0.0)` unless the gait is [`Gait::Sway`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sway_far_merge_ledgers(
        &self,
        bone_masses: &[f64],
        bone_local_coms: &[Vec3],
        bone_tensor_norms: &[f64],
        body_pose: Pose,
        tower: Vec3,
        reader: &cav_core::forward::Reader,
    ) -> (f64, f64, f64) {
        match &self.gait {
            CompiledGait::Sway(sway) => sway.far_merge_ledgers(
                &self.bones,
                &self.parents,
                bone_masses,
                bone_local_coms,
                bone_tensor_norms,
                body_pose,
                tower,
                reader,
            ),
            CompiledGait::Still | CompiledGait::Walk { .. } => (0.0, 0.0, 0.0),
        }
    }
}

/// A bone's pose from its parent's (`None` for the root) and its own swing about its head: the
/// map `x ↦ c + R x` with `R = R_parent · swing` and `c = c_parent + R_parent head − R head`,
/// which keeps the head on the parent's image of it. A swing that is exactly nothing under a
/// parent that is exactly nothing is exactly nothing (no rounding at rest).
fn compose(parent: Option<Pose>, swing: Quat, head: Vec3) -> Pose {
    let (c_parent, r_parent) = parent.map_or((Vec3::ZERO, Quat::IDENTITY), |p| (p.position, p.rotation));
    let rotation = if swing.is_identity() {
        r_parent
    } else if r_parent.is_identity() {
        swing
    } else {
        r_parent.mul(swing)
    };
    if rotation.is_identity() && r_parent.is_identity() {
        // No turn anywhere above or here: the parent's offset stands, the head cancels exactly.
        return Pose { position: c_parent, rotation: Quat::IDENTITY };
    }
    let carried = if r_parent.is_identity() { head } else { r_parent.rotate(head) };
    let own = if rotation.is_identity() { head } else { rotation.rotate(head) };
    Pose { position: (c_parent + carried) - own, rotation }
}

/// The image of `x` under `pose` (`c + R x`), with no rounding for a pose that is exactly the
/// identity turn.
fn place(pose: &Pose, x: Vec3) -> Vec3 {
    if pose.rotation.is_identity() { pose.position + x } else { pose.position + pose.rotation.rotate(x) }
}

/// Where a bone's tree is at a time, metres in the world's frame: the body's pose composed with
/// the bone's. The body's turn about the body's position, then the bone's about its head.
type Place = Box<dyn Fn(Time) -> Vec3 + Sync>;

/// A walker as the forward model sees it: every bone's tree read at the bone's pose, summed in
/// bone order. One [`cav_core::forward::Source`].
pub struct Rigged {
    bones: Vec<TreeBody<Place>>,
    /// Leaves in all bones' trees (for the read's work budget).
    cubes: usize,
    /// Each bone's tree's mass, kilograms, made once at rest.
    masses: Vec<f64>,
}

impl Rigged {
    /// The walker of `rig` carried by body `n` of `poses`: each bone's tree made once (at rest),
    /// placed at the bone's pose composed with the body's, turned the same, present `exists`, with
    /// `breaks` the times its body's motion is not smooth.
    ///
    /// # Errors
    /// When a bone's tree cannot be made, in words naming the bone.
    pub fn new(
        rig: &RigSpec,
        materials: &[MaterialSpec],
        poses: &Arc<Poses>,
        n: usize,
        exists: (Time, Time),
        breaks: &[Time],
    ) -> Result<Self, String> {
        let compiled = Arc::new(rig.compiled()?);
        let trees = rig.trees(materials)?;
        Self::from_compiled_trees(rig, compiled, trees, poses, n, exists, breaks)
    }

    /// Builds a [`Rigged`] from an already-compiled rig and pre-voxelised per-bone trees, avoiding
    /// redundant voxelisation when promotion already built the trees (`TASK-S6-35`).
    pub(crate) fn from_compiled_trees(
        rig: &RigSpec,
        compiled: Arc<CompiledRig>,
        trees: Vec<cav_core::voxel::VoxTree>,
        poses: &Arc<Poses>,
        n: usize,
        exists: (Time, Time),
        breaks: &[Time],
    ) -> Result<Self, String> {
        let mut bones = Vec::with_capacity(rig.bones.len());
        let mut cubes = 0;
        let mut masses = Vec::with_capacity(rig.bones.len());
        for (i, tree) in trees.into_iter().enumerate() {
            let bone = &rig.bones[i];
            masses.push(tree.body().mass);
            let (c, p) = (Arc::clone(&compiled), Arc::clone(poses));
            let position: Place = Box::new(move |t| {
                let at = c.centre_at(i, t);
                let body = p.pose(n, t);
                if body.rotation.is_identity() {
                    body.position + at
                } else {
                    body.position + body.rotation.rotate(at)
                }
            });
            let mut source = if bone.part.representation == Representation::Pieces {
                let solid = bone.part.kind.solid().map_err(|e| format!("bone `{}`: {e}", bone.name))?;
                let solids = cav_core::voxel::cut::piece_solids(solid.as_ref(), &tree)
                    .map_err(|e| format!("bone `{}`: {}", bone.name, e.0))?;
                TreeBody::with_pieces(&tree, solids, position)
            } else {
                TreeBody::read_as(&tree, bone.part.representation.core(), position)
            };
            let (c, p) = (Arc::clone(&compiled), Arc::clone(poses));
            source = source.turned(move |t| {
                let body = p.rotation(n, t);
                let own = c.bone_pose(i, t).rotation;
                if own.is_identity() {
                    body
                } else if body.is_identity() {
                    own
                } else {
                    body.mul(own)
                }
            });
            source.exists = exists;
            source.breaks = breaks.to_vec();
            cubes += source.cubes();
            bones.push(source);
        }
        Ok(Self { bones, cubes, masses })
    }

    /// How many leaves the walker's trees have in all, which sets the work of a read.
    #[must_use]
    pub const fn cubes(&self) -> usize {
        self.cubes
    }

    /// What the walker weighs, kilograms: the bones' trees' masses summed in bone order. Made once,
    /// when the trees were: no pose touches it ([`RigSpec::mass`] is the same bits).
    #[must_use]
    pub fn mass(&self) -> f64 {
        let mut total = 0.0;
        for m in &self.masses {
            total += m;
        }
        total
    }

    /// What the bones' leaves weigh in all, kilograms, summed bone by bone from the `TreeBody`s the
    /// read sums ([`TreeBody::leaf_mass`]): what the read can see of the mass, which a cut-cell
    /// representation could lose (it matches [`Self::mass`] to rounding).
    #[must_use]
    pub fn leaf_mass(&self) -> f64 {
        let mut total = 0.0;
        for bone in &self.bones {
            total += bone.leaf_mass();
        }
        total
    }

    /// Each bone's tree's mass, kilograms, in bone order.
    #[must_use]
    pub fn bone_masses(&self) -> &[f64] {
        &self.masses
    }

    /// The number of bones.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bones.len()
    }

    /// Whether the walker has no bones (never, for a valid rig).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bones.is_empty()
    }

    /// Bone `i` on its own, read as the bone's pose says: one part of the walker's sum.
    #[must_use]
    pub fn bone(&self, i: usize) -> &TreeBody<Place> {
        &self.bones[i]
    }

    /// Combined graded-density curvature residual ledger across any graded bones of `self`
    /// (`TASK-S6-31`, `None` when every bone is uniform or linearly graded).
    #[must_use]
    pub fn graded_ledger(&self) -> Option<RiggedGradedLedger<'_>> {
        self.bones.iter().any(|b| b.graded_ledger().is_some()).then_some(RiggedGradedLedger { rigged: self })
    }
}

/// The graded-density residual ledger of a [`Rigged`] body (`TASK-S6-31`), summing each graded
/// bone's [`TreeBody::graded_ledger`] in bone order (`kg/m`, never negative).
pub struct RiggedGradedLedger<'a> {
    rigged: &'a Rigged,
}

impl cav_core::forward::Source for RiggedGradedLedger<'_> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let mut sum = [0.0; 2];
        for bone in &self.rigged.bones {
            if let Some(ledger) = bone.graded_ledger() {
                let d = ledger.difference(tower, heights, lower, upper, time);
                sum[0] += d[0];
                sum[1] += d[1];
            }
        }
        sum
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        self.rigged.breaks(from, to, out);
    }
}

impl cav_core::forward::Source for Rigged {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let mut sum = [0.0; 2];
        for bone in &self.bones {
            let d = bone.difference(tower, heights, lower, upper, time);
            sum[0] += d[0];
            sum[1] += d[1];
        }
        sum
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        // Every bone carries the same kinks (its body's motion and lifetime); the gait's sinusoids
        // are smooth, so the first bone's list is the walker's.
        if let Some(first) = self.bones.first() {
            first.breaks(from, to, out);
        }
    }
}
