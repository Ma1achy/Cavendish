//! The poses of a scene's bodies (TASK-S6-09 and TASK-S6-10; `docs/slices/S6.md` §2).
//!
//! A body's pose is its position and its turn at a time ([`cav_core::Pose`]). [`Poses`] is how a
//! scene's bodies are asked for theirs: one place, so that the read, the drawing, the camera and
//! the bundle all put a body where the read does. For a body with no orientation, and no `In` in
//! its motion, the pose is its motion's position, the same bits, and no turn.
//!
//! **Compiled once.** [`Poses::try_new`] compiles every body's motion tree (path tables built,
//! `In` frames turned into body indices) and refuses, in words, a frame that names no body, a
//! circle of frames, and a sequence or repeat that jumps. Everything derived through the trees
//! (the kinks, the period, the quickest part) is asked here too, because a frame's are part of
//! the body's own: a person walking in a train has a kink wherever the train does.
//!
//! **A body in a frame.** The frame body's pose is composed with the local motion's: the position
//! is the frame's position plus the frame's turn applied to the local position, and the body's
//! turn is the frame's turn composed with its own orientation's. A frame with no turn adds the
//! position as it is (the same bits as the local motion's, shifted).

use std::collections::HashMap;
use std::sync::Mutex;

use cav_core::time::Time;
use cav_core::{Pose, Quat, Vec3};

use crate::Orientation;
use crate::motion_tree::{Cycle, Frames, Node};
use crate::spec::SceneSpec;

/// The index a frame has when it names no body, or is in a circle: a frame at rest at the origin,
/// unturned (only in [`Poses::new`]'s lenient bodies).
const NO_FRAME: usize = usize::MAX;

/// What a frame is asked for more than once while a body's tree is derived (a frame may be in
/// many trees, and a tree may name a frame in many places): kept, so that deriving through a
/// chain of frames is a polynomial amount of work and not a walk of every path.
#[derive(Clone, Debug, Default)]
struct Memo {
    breaks: HashMap<(usize, i64, u64, i64, u64), Vec<Time>>,
    cycle: HashMap<usize, Cycle>,
    fastest: HashMap<usize, f64>,
    turned: HashMap<usize, bool>,
}

/// The poses of a scene's bodies, by index, as functions of time (seconds on the scene's clock).
#[derive(Debug)]
pub struct Poses {
    /// Each body's label and orientation (for the words of a refusal, and the turn).
    labels: Vec<String>,
    orientations: Vec<Option<Orientation>>,
    nodes: Vec<Node>,
    /// The bodies whose frames each body's tree is in, each once.
    uses: Vec<Vec<usize>>,
    /// The site's gravity, metres per second squared (only a pendulum's motion reads it).
    gravity: f64,
    memo: Mutex<Memo>,
}

impl Clone for Poses {
    fn clone(&self) -> Self {
        Self {
            labels: self.labels.clone(),
            orientations: self.orientations.clone(),
            nodes: self.nodes.clone(),
            uses: self.uses.clone(),
            gravity: self.gravity,
            memo: Mutex::new(self.lock().clone()),
        }
    }
}

/// What assembling a scene's poses found wrong, in words.
struct Assembled {
    poses: Poses,
    problems: Vec<String>,
}

impl Poses {
    /// The poses of `scene`'s bodies. A scene that is valid has them all; for one that is not
    /// ([`Self::try_new`] says what), only the bodies that are wrong are taken alone, with their
    /// frames at rest at the origin (a body whose `In` names nothing, or is in a circle of frames);
    /// the rest keep their frames, so that nothing panics, and nothing else moves, while a scene is
    /// being mended.
    #[must_use]
    pub fn new(scene: &SceneSpec) -> Self {
        Self::assemble(scene, None).poses
    }

    /// The poses of body `n` and of the frames it is in, and no other body's: what to ask for one
    /// body (the read of it, its place in a view). Another body's is a body at rest at the origin
    /// here; ask [`Self::new`] for a loop over the scene.
    #[must_use]
    pub fn of(scene: &SceneSpec, n: usize) -> Self {
        Self::assemble(scene, Some(n)).poses
    }

    /// The poses of `scene`'s bodies, with every `In` frame resolved.
    ///
    /// # Errors
    /// In words, naming the body and the field: an `In` that names no body, frames that make a
    /// circle (a body in its own frame included), and a motion that does not compile (a path
    /// whose corners do not fit).
    pub fn try_new(scene: &SceneSpec) -> Result<Self, String> {
        let Assembled { poses, mut problems } = Self::assemble(scene, None);
        if problems.is_empty() { Ok(poses) } else { Err(problems.swap_remove(0)) }
    }

    fn assemble(scene: &SceneSpec, only: Option<usize>) -> Assembled {
        let bodies = &scene.bodies[..];
        let count = bodies.len();
        let resolve = |label: &str| bodies.iter().position(|b| b.label == label);
        let at_rest = || Node::Plain(crate::Motion::Static { position: [0.0; 3] });
        let mut nodes: Vec<Node> = (0..count).map(|_| at_rest()).collect();
        let mut uses: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut problems = Vec::new();
        let mut done = vec![false; count];
        // Compile each body wanted, and the bodies whose frames it is in, and so on.
        let mut queue: Vec<usize> = match only {
            Some(n) if n < count => vec![n],
            Some(_) => Vec::new(),
            None => (0..count).rev().collect(),
        };
        while let Some(n) = queue.pop() {
            if std::mem::replace(&mut done[n], true) {
                continue;
            }
            let at = format!("bodies[{n}].motion");
            let node = match Node::compile_at(&bodies[n].motion, &resolve, &at) {
                Ok(node) => node,
                Err(why) => {
                    problems.push(format!("{why} (body `{}`)", bodies[n].label));
                    // Taken alone: its frames at the origin.
                    Node::compile_at(&bodies[n].motion, &|_| Some(NO_FRAME), &at)
                        .unwrap_or_else(|_| at_rest())
                }
            };
            let mut used = Vec::new();
            node.frames_used(&mut used);
            used.retain(|&f| f != NO_FRAME);
            used.sort_unstable();
            used.dedup();
            queue.extend(used.iter().copied());
            uses[n] = used;
            nodes[n] = node;
        }
        // Frames that go round in a circle: a three-colour depth-first walk (each body is entered
        // once, so the walk is as long as the frames are many, not as the ways through them).
        let mut colour = vec![0_u8; count];
        let mut broken = vec![false; count];
        let mut circles = Vec::new();
        for start in 0..count {
            if colour[start] == 0 && done[start] {
                let mut way = Vec::new();
                Self::walk(start, &uses, &mut colour, &mut way, &mut broken, &mut circles);
            }
        }
        for circle in &circles {
            let names: Vec<String> = circle.iter().map(|&n| format!("`{}`", bodies[n].label)).collect();
            problems.push(format!(
                "bodies[{}].motion: the frames go round in a circle: {} (each is in the next one's frame); \
                 a body cannot be in its own frame, even through others",
                circle[0],
                names.join(" in the frame of ")
            ));
        }
        // A body in a circle is taken alone, so that what is left has none.
        for n in (0..count).filter(|&n| broken[n]) {
            let at = format!("bodies[{n}].motion");
            nodes[n] =
                Node::compile_at(&bodies[n].motion, &|_| Some(NO_FRAME), &at).unwrap_or_else(|_| at_rest());
            uses[n].clear();
        }
        let poses = Self {
            labels: bodies.iter().map(|b| b.label.clone()).collect(),
            orientations: bodies.iter().map(|b| b.orientation.clone()).collect(),
            nodes,
            uses,
            gravity: scene.array.instrument.gravity,
            memo: Mutex::new(Memo::default()),
        };
        Assembled { poses, problems }
    }

    /// Visits body `at` and the bodies whose frames it is in; a frame met again while it is being
    /// visited is a circle, which is recorded, with every body in it marked.
    fn walk(
        at: usize,
        uses: &[Vec<usize>],
        colour: &mut [u8],
        way: &mut Vec<usize>,
        broken: &mut [bool],
        circles: &mut Vec<Vec<usize>>,
    ) {
        colour[at] = 1;
        way.push(at);
        for &next in &uses[at] {
            match colour[next] {
                0 => Self::walk(next, uses, colour, way, broken, circles),
                1 => {
                    let k = way.iter().position(|&n| n == next).unwrap_or(0);
                    let mut circle = way[k..].to_vec();
                    circle.iter().for_each(|&n| broken[n] = true);
                    circle.push(next);
                    circles.push(circle);
                }
                _ => {}
            }
        }
        way.pop();
        colour[at] = 2;
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Memo> {
        self.memo.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Checks what only a scene can: that every sequence meets where its pieces join, and every
    /// repeat closes, with the frames in place; and that no body has more kinks than the read can
    /// cut at ([`crate::motion_tree::MAX_BREAKS`]) over `duration` seconds (a repeat of a very
    /// short period saturates the count, so it is over the bound and refused).
    ///
    /// # Errors
    /// In words, naming the body, the joint and the gap in metres.
    pub fn check(&self, duration: f64) -> Result<(), String> {
        for (n, node) in self.nodes.iter().enumerate() {
            let at = format!("bodies[{n}].motion");
            node.check_joints(&at, self.gravity, self)
                .map_err(|why| format!("{why} (body `{}`)", self.labels[n]))?;
            let (from, to) = Self::window(duration);
            let kinks = self.breaks(n, from, to).len();
            if kinks > crate::motion_tree::MAX_BREAKS {
                return Err(format!(
                    "{at}: more than {} kinks in the {duration} s timeline ({kinks} counted before it stopped \
                     counting); at most {} (a repeat of a very short period?) (body `{}`)",
                    crate::motion_tree::MAX_BREAKS,
                    crate::motion_tree::MAX_BREAKS,
                    self.labels[n]
                ));
            }
        }
        Ok(())
    }

    /// The stretch of time a read of a scene of `duration` seconds looks at, `(from, to)`: the
    /// shots' flights reach past the ends of the timeline by at most the longest half-sequence.
    /// The kinks the read cuts at are those inside it.
    #[must_use]
    pub fn window(duration: f64) -> (f64, f64) {
        (
            -2.0 * crate::spec::limits::HALF_SEQUENCE_MAX,
            duration + 2.0 * crate::spec::limits::HALF_SEQUENCE_MAX,
        )
    }

    /// How many bodies there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the scene has no bodies.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Body `n`'s pose at `t`.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn pose(&self, n: usize, t: impl Into<Time>) -> Pose {
        let t = t.into();
        // Where the motion puts the body, and the turn of the frame it is in (none, unless `In`).
        let at = self.nodes[n].eval(t, self.gravity, self);
        match &self.orientations[n] {
            None => at,
            Some(orientation) => {
                let own = orientation.rotation(t);
                let rotation = if at.rotation.is_identity() { own } else { at.rotation.mul(own) };
                let pivot = orientation.pivot();
                let position =
                    if pivot == Vec3::ZERO { at.position } else { at.position - rotation.rotate(pivot) };
                Pose { position, rotation }
            }
        }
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

    /// Whether body `n` can be turned: it has an orientation, or it is in the frame of a body that
    /// can be.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn is_turned(&self, n: usize) -> bool {
        if self.orientations[n].is_some() {
            return true;
        }
        if let Some(known) = self.lock().turned.get(&n) {
            return *known;
        }
        let turned = self.uses[n].iter().any(|&frame| self.is_turned(frame));
        self.lock().turned.insert(n, turned);
        turned
    }

    /// How many frames body `n`'s motion is in (each frame once).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn frames_of(&self, n: usize) -> usize {
        self.uses[n].len()
    }

    /// The times in `[from, to]` at which body `n`'s position has a kink, seconds, rising, each
    /// once: its motion's, the kinks of the motions of every frame it is in, and the ends of
    /// every part of every tree (`docs/slices/S6.md` M2).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn breaks(&self, n: usize, from: impl Into<Time>, to: impl Into<Time>) -> Vec<Time> {
        self.nodes[n].breaks(from.into(), to.into(), self)
    }

    /// Whether body `n`'s position repeats: its motion's [`Cycle`], with its frames'.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn cycle(&self, n: usize) -> Cycle {
        self.nodes[n].cycle(self.gravity, self)
    }

    /// The period of body `n`'s position, seconds, if it repeats (see [`crate::Motion::period`]).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn period(&self, n: usize) -> Option<f64> {
        match self.cycle(n) {
            Cycle::Every(period) => Some(period),
            Cycle::Still | Cycle::Never => None,
        }
    }

    /// The fundamental frequency of body `n`'s position, hertz, if it repeats: what its comb of
    /// harmonics is drawn from (see [`crate::Motion::frequency`]).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn frequency(&self, n: usize) -> Option<f64> {
        if let Node::Plain(motion) = &self.nodes[n] {
            return motion.frequency(self.gravity);
        }
        self.period(n).map(|period| 1.0 / period)
    }

    /// The quickest oscillation in body `n`'s position, hertz (see [`crate::Motion::fastest`]).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn fastest(&self, n: usize) -> f64 {
        self.nodes[n].fastest(self.gravity, self)
    }
}

impl Frames for Poses {
    fn pose(&self, body: usize, t: Time) -> Pose {
        if body >= self.nodes.len() {
            return Pose::at(Vec3::ZERO);
        }
        Poses::pose(self, body, t)
    }

    fn breaks(&self, body: usize, lo: Time, hi: Time, out: &mut Vec<Time>) {
        if body >= self.nodes.len() {
            return;
        }
        let key = (body, lo.span(), lo.offset().to_bits(), hi.span(), hi.offset().to_bits());
        if let Some(known) = self.lock().breaks.get(&key) {
            out.extend_from_slice(known);
            return;
        }
        let mut found = Vec::new();
        self.nodes[body].breaks_into(lo, hi, self, &mut found);
        out.extend_from_slice(&found);
        self.lock().breaks.insert(key, found);
    }

    fn cycle(&self, body: usize) -> Cycle {
        if body >= self.nodes.len() {
            return Cycle::Still;
        }
        if let Some(known) = self.lock().cycle.get(&body) {
            return *known;
        }
        let own = Poses::cycle(self, body);
        let cycle = match &self.orientations[body] {
            Some(orientation) if !orientation.is_constant() => Cycle::Never,
            _ => own,
        };
        self.lock().cycle.insert(body, cycle);
        cycle
    }

    fn fastest(&self, body: usize) -> f64 {
        if body >= self.nodes.len() {
            return 0.0;
        }
        if let Some(known) = self.lock().fastest.get(&body) {
            return *known;
        }
        let turning = self.orientations[body].as_ref().and_then(Orientation::frequency).unwrap_or(0.0);
        let fastest = Poses::fastest(self, body) + turning;
        self.lock().fastest.insert(body, fastest);
        fastest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BodySpec, Motion, Orientation};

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
