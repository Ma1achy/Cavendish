//! The poses of a scene's bodies (TASK-S6-09; `docs/slices/S6.md` §2).
//!
//! A body's pose is its position and its turn at a time ([`cav_core::Pose`]). [`Poses`] is how a
//! scene's bodies are asked for theirs: one place, so that the read, the drawing, the camera and
//! the bundle all put a body where the read does. For a body with no orientation the pose is its
//! motion's position, the same bits, and no turn.
//!
//! **S6-10 will extend this.** Motion trees add `In { frame, motion }`, a motion in another body's
//! frame; [`Poses`] is where those frames are resolved, once per read, and cycles refused. Until
//! then each body's pose depends on that body alone.

use cav_core::time::Time;
use cav_core::{Pose, Quat, Vec3};

use crate::spec::{BodySpec, SceneSpec};

/// The poses of a scene's bodies, by index, as functions of time (instants on the scene's clock).
///
/// A scene with live bodies ([`crate::live`]) makes their tracks once, here, and shares them
/// (`Arc`) between clones, so a read, a drawing and a bundle that ask the same `Poses` run each
/// body's law once.
#[derive(Clone, Debug)]
pub struct Poses<'a> {
    bodies: &'a [BodySpec],
    /// The site's gravity, metres per second squared (a pendulum's motion and a live body read it).
    gravity: f64,
    /// The live bodies' tracks; `None` when no body is live.
    live: Option<std::sync::Arc<crate::live::Tracks>>,
}

impl<'a> Poses<'a> {
    /// The poses of `scene`'s bodies.
    #[must_use]
    pub fn new(scene: &'a SceneSpec) -> Self {
        let gravity = scene.array.instrument.gravity;
        let live = crate::live::Tracks::new(
            &scene.bodies,
            gravity,
            // The mass a law acts on: the body's materials' weight when it has them, else its
            // field. Only a stepped law needs it, so a voxel body is made only for those.
            &|n| {
                let body = &scene.bodies[n];
                if body.weighs_its_materials() { body.mass_in(scene).unwrap_or(body.mass) } else { body.mass }
            },
            &|n| crate::starters::reach(&scene.bodies[n]).max(scene.bodies[n].radius),
        )
        .map(std::sync::Arc::new);
        Self { bodies: &scene.bodies, gravity, live }
    }

    /// The tracks of the scene's live bodies, if there are any: what the read's ledger asks for
    /// each one's error.
    #[must_use]
    pub fn tracks(&self) -> Option<&std::sync::Arc<crate::live::Tracks>> {
        self.live.as_ref()
    }

    /// How many bodies there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    /// Whether the scene has no bodies.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    /// Body `n`'s pose at `t`.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn pose(&self, n: usize, t: impl Into<Time>) -> Pose {
        let t = t.into();
        if let Some(sample) = self.live.as_ref().and_then(|tracks| tracks.sample(n, t)) {
            return Pose { position: sample.position, rotation: sample.rotation };
        }
        self.bodies[n].pose(t, self.gravity)
    }

    /// Where body `n`'s centre is at `t`, metres, the world's frame.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn position(&self, n: usize, t: impl Into<Time>) -> Vec3 {
        self.pose(n, t).position
    }

    /// Body `n`'s turn at `t`: body frame to world frame. [`Quat::IDENTITY`] for a body
    /// with no orientation.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn rotation(&self, n: usize, t: impl Into<Time>) -> Quat {
        self.pose(n, t).rotation
    }

    /// Whether body `n` is turned at all: it has an orientation.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn is_turned(&self, n: usize) -> bool {
        self.bodies[n].orientation.is_some() || self.live.as_ref().is_some_and(|t| t.is_live(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Motion, Orientation};

    fn scene() -> SceneSpec {
        let mut scene = crate::dev::point();
        scene.bodies.clear();
        let motion = Motion::Static { position: [1.0, 2.0, 3.0] };
        scene.bodies.push(BodySpec::moving("plain", 1.0, motion.clone()));
        let mut turned = BodySpec::moving("turned", 1.0, motion);
        turned.orientation = Some(Orientation::Spin {
            axis: [0.0, 0.0, 1.0],
            frequency: 0.25,
            phase: 0.0,
            pivot: [0.5, 0.0, 0.0],
        });
        scene.bodies.push(turned);
        scene
    }

    #[test]
    fn an_unturned_body_is_its_motion_and_a_turned_one_its_pose() {
        let scene = scene();
        let poses = Poses::new(&scene);
        let g = scene.array.instrument.gravity;
        for t in [0.0, 0.7, 5.3] {
            let plain = poses.pose(0, t);
            assert_eq!(
                plain.position.to_array().map(f64::to_bits),
                scene.bodies[0].motion.position(t, g).map(f64::to_bits)
            );
            assert!(plain.rotation.is_identity() && !poses.is_turned(0));
        }
        // The turned body's pivot stays where its motion says; its centre does not.
        let pose = poses.pose(1, 1.0);
        assert!((pose.apply(Vec3::new(0.5, 0.0, 0.0)) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-15);
        assert!(poses.is_turned(1) && !pose.rotation.is_identity());
        assert_eq!(poses.len(), 2);
    }
}
