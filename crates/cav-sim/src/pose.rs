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
use std::sync::{Arc, Mutex};

use cav_core::time::Time;
use cav_core::{Pose, Quat, Vec3};

use crate::Orientation;
use crate::motion_tree::{BREAKS_RAW_CAP, Cycle, Frames, NoFrames, Node};
use crate::spec::SceneSpec;

/// The index a frame has when it names no body, or is in a circle: a frame at rest at the origin,
/// unturned (only in [`Poses::new`]'s lenient bodies).
const NO_FRAME: usize = usize::MAX;

/// Safety valve on per-call `(body, time)` evaluations when an unvalidated [`Poses::new`] scene has
/// `In` under nested time maps; no valid scene (`<= 1,000` bodies) approaches this.
const MAX_POSE_TABLE: usize = 1_048_576;
/// Safety valve on non-root window entries in `Memo::breaks` for unvalidated scenes.
const MAX_MEMO_WINDOWS: usize = 8_192;

type TimeKey = (i64, u64, u64);
type WindowKey = (i64, u64, i64, u64);

fn bits_norm(x: f64) -> u64 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

fn time_key(t: Time) -> TimeKey {
    (t.span(), bits_norm(t.offset()), bits_norm(t.low()))
}

fn window_key(lo: Time, hi: Time) -> WindowKey {
    (lo.span(), bits_norm(lo.offset()), hi.span(), bits_norm(hi.offset()))
}

/// What a frame is asked for more than once while a body's tree is derived (a frame may be in
/// many trees, and a tree may name a frame in many places): kept, so that deriving through a
/// chain or DAG of frames is linear in the bodies and bounded in memory.
#[derive(Clone, Debug, Default)]
struct Memo {
    breaks: HashMap<(usize, WindowKey), Arc<Vec<Time>>>,
    cycle: HashMap<usize, Cycle>,
    fastest: HashMap<usize, f64>,
    turned: HashMap<usize, bool>,
}

/// The poses of a scene's bodies, by index, as functions of time (instants on the scene's clock).
///
/// A scene with live bodies ([`crate::live`]) makes their tracks once, here, and shares them
/// (`Arc`) between clones, so a read, a drawing and a bundle that ask the same `Poses` run each
/// body's law once.
#[derive(Debug)]
pub struct Poses {
    /// Each body's label and orientation (for the words of a refusal, and the turn).
    labels: Vec<String>,
    orientations: Vec<Option<Orientation>>,
    nodes: Vec<Node>,
    /// The bodies whose frames each body's tree is in, each once.
    uses: Vec<Vec<usize>>,
    /// The site's gravity, metres per second squared (a pendulum's motion and a live body read it).
    gravity: f64,
    /// The live bodies' tracks; `None` when no body asked for is live.
    live: Option<Arc<crate::live::Tracks>>,
    /// Each live body's quickest oscillation (`Live::fastest(mass)`), hertz; `0` when not live.
    live_fastest: Vec<f64>,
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
            live: self.live.clone(),
            live_fastest: self.live_fastest.clone(),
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

    /// The tracks of the scene's live bodies, if there are any: what the read's ledger asks for
    /// each one's error.
    #[must_use]
    pub fn tracks(&self) -> Option<&Arc<crate::live::Tracks>> {
        self.live.as_ref()
    }

    fn assemble(scene: &SceneSpec, only: Option<usize>) -> Assembled {
        let bodies = &scene.bodies[..];
        let count = bodies.len();
        let gravity = scene.array.instrument.gravity;
        let resolve = |label: &str| bodies.iter().position(|b| b.label == label);
        let at_rest = || Node::Plain(Box::new(crate::Motion::Static { position: [0.0; 3] }));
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
        let any_live = (0..count).any(|n| done[n] && bodies[n].motion.as_live().is_some());
        let (live, live_fastest) = if any_live {
            let cached = std::cell::RefCell::new(vec![None::<f64>; count]);
            let mass_of = |n: usize| -> f64 {
                if let Some(m) = cached.borrow()[n] {
                    return m;
                }
                let body = &bodies[n];
                // The mass a law acts on: the body's materials' weight when it has them, else its
                // field. Only a stepped law asks this, so a voxel body is made at most once.
                let m = if body.weighs_its_materials() {
                    body.mass_in(scene).unwrap_or(body.mass)
                } else {
                    body.mass
                };
                cached.borrow_mut()[n] = Some(m);
                m
            };
            let tracks = crate::live::Tracks::new(bodies, gravity, &mass_of, &|n| {
                crate::starters::reach(&bodies[n]).max(bodies[n].radius)
            })
            .map(Arc::new);
            let fastest = (0..count)
                .map(|n| match bodies[n].motion.as_live().filter(|_| done[n]) {
                    Some(l) if !l.is_flight() => {
                        let m = mass_of(n);
                        if m.is_finite() && m > 0.0 { l.fastest(m) } else { 0.0 }
                    }
                    _ => 0.0,
                })
                .collect();
            (tracks, fastest)
        } else {
            (None, vec![0.0; count])
        };
        let mut poses = Self {
            labels: bodies.iter().map(|b| b.label.clone()).collect(),
            orientations: bodies.iter().map(|b| b.orientation.clone()).collect(),
            nodes,
            uses,
            gravity,
            live,
            live_fastest,
            memo: Mutex::new(Memo::default()),
        };
        let needs_wind = bodies
            .iter()
            .any(|b| matches!(b.orientation, Some(Orientation::WindSpin { wind_speed: None, .. })));
        if needs_wind {
            let analytic =
                scene.wind.as_ref().and_then(|w| cav_core::wind::AnalyticWind::new(w.to_core_spec()).ok());
            let wind: &dyn cav_core::wind::WindField = match &analytic {
                Some(w) => w,
                None => &cav_core::wind::CalmWind,
            };
            for n in (0..count).filter(|&i| done[i]) {
                if let Some(o @ Orientation::WindSpin { wind_speed: None, .. }) = &poses.orientations[n] {
                    let anchor = poses.pose(n, Time::ZERO).position;
                    poses.orientations[n] = Some(o.coupled_to_wind(wind, anchor, Time::ZERO));
                }
            }
            let mut memo = poses.lock();
            memo.cycle.clear();
            memo.fastest.clear();
        }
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
        if self.uses[n].is_empty() {
            return self.pose_with(n, t, &NoFrames);
        }
        // Evaluate reachable `(body, time)` pairs iteratively bottom-up so a DAG of `In` frames
        // visits each body once per query instant and a 1,000-body chain never recurses down the
        // call stack.
        let mut table = TableFrames(HashMap::new());
        let mut stack: Vec<(usize, Time, bool)> = vec![(n, t, false)];
        let mut queries = Vec::new();
        while let Some((body, tb, ready)) = stack.pop() {
            if body >= self.nodes.len() || table.0.len() >= MAX_POSE_TABLE {
                continue;
            }
            let key = (body, time_key(tb));
            if table.0.contains_key(&key) {
                continue;
            }
            if ready || self.uses[body].is_empty() {
                let p = self.pose_with(body, tb, &table);
                table.0.insert(key, p);
                continue;
            }
            stack.push((body, tb, true));
            queries.clear();
            self.nodes[body].frame_queries(tb, &mut queries);
            for &(frame, tf) in queries.iter().rev() {
                if frame < self.nodes.len() && !table.0.contains_key(&(frame, time_key(tf))) {
                    stack.push((frame, tf, false));
                }
            }
        }
        table.0.get(&(n, time_key(t))).copied().unwrap_or_else(|| Pose::at(Vec3::ZERO))
    }

    fn pose_with(&self, n: usize, t: Time, frames: &dyn Frames) -> Pose {
        if let Some(sample) = self.live.as_ref().and_then(|tracks| tracks.sample(n, t)) {
            return Pose { position: sample.position, rotation: sample.rotation };
        }
        // Where the motion puts the body, and the turn of the frame it is in (none, unless `In`).
        let at = self.nodes[n].eval(t, self.gravity, frames);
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

    /// Body `n`'s pose, world-frame velocity (m/s), and world-frame angular velocity (rad/s) at
    /// `t` (right-hand derivative at kinks).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn kinematics(&self, n: usize, t: impl Into<Time>) -> (Pose, Vec3, Vec3) {
        let t = t.into();
        if self.uses[n].is_empty() {
            return self.kinematics_with(n, t, &NoFrames);
        }
        let mut table = KinematicsFrames(HashMap::new());
        let mut stack: Vec<(usize, Time, bool)> = vec![(n, t, false)];
        let mut queries = Vec::new();
        while let Some((body, tb, ready)) = stack.pop() {
            if body >= self.nodes.len() || table.0.len() >= MAX_POSE_TABLE {
                continue;
            }
            let key = (body, time_key(tb));
            if table.0.contains_key(&key) {
                continue;
            }
            if ready || self.uses[body].is_empty() {
                let k = self.kinematics_with(body, tb, &table);
                table.0.insert(key, k);
                continue;
            }
            stack.push((body, tb, true));
            queries.clear();
            self.nodes[body].frame_queries(tb, &mut queries);
            for &(frame, tf) in queries.iter().rev() {
                if frame < self.nodes.len() && !table.0.contains_key(&(frame, time_key(tf))) {
                    stack.push((frame, tf, false));
                }
            }
        }
        table
            .0
            .get(&(n, time_key(t)))
            .copied()
            .unwrap_or_else(|| (Pose::at(Vec3::ZERO), Vec3::ZERO, Vec3::ZERO))
    }

    fn kinematics_with(&self, n: usize, t: Time, frames: &dyn Frames) -> (Pose, Vec3, Vec3) {
        if let Some(tracks) = &self.live
            && let Some(sample) = tracks.sample(n, t)
        {
            let spin = tracks.spin(n, t).unwrap_or([0.0; 3]);
            // Before `live.at` `Tracks::sample` holds the pre-spawn pose constant (`spin == 0`).
            let active = self.nodes.get(n).is_none_or(|node| match node {
                Node::Plain(m) => m.as_live().is_none_or(|l| t >= l.at),
                _ => true,
            });
            let velocity = if active { sample.velocity } else { Vec3::ZERO };
            return (
                Pose { position: sample.position, rotation: sample.rotation },
                velocity,
                Vec3::from_array(spin),
            );
        }
        let at = self.nodes[n].eval(t, self.gravity, frames);
        let v_at = Vec3::from_array(self.nodes[n].velocity(t, self.gravity, frames));
        let w_at = Vec3::from_array(self.nodes[n].spin(t, frames));
        match &self.orientations[n] {
            None => (at, v_at, w_at),
            Some(orientation) => {
                let own = orientation.rotation(t);
                let rotation = if at.rotation.is_identity() { own } else { at.rotation.mul(own) };
                let w_own = orientation.angular_velocity(t);
                let spin = w_at + if at.rotation.is_identity() { w_own } else { at.rotation.rotate(w_own) };
                let pivot = orientation.pivot();
                let (position, velocity) = if pivot == Vec3::ZERO {
                    (at.position, v_at)
                } else {
                    let r_piv = rotation.rotate(pivot);
                    (at.position - r_piv, v_at - spin.cross(r_piv))
                };
                (Pose { position, rotation }, velocity, spin)
            }
        }
    }

    /// Evaluates an arbitrary [`crate::Motion`] at `t` with this scene's frames in place (for the
    /// editor's `+` on a `Sequence` whose last piece uses `In`).
    #[must_use]
    pub fn eval_motion(&self, motion: &crate::Motion, t: impl Into<Time>) -> [f64; 3] {
        let t = t.into();
        let resolve = |label: &str| self.labels.iter().position(|l| l == label);
        match Node::compile(motion, &resolve) {
            Ok(node) => node.eval(t, self.gravity, self).position.to_array(),
            Err(_) => motion.position(t, self.gravity),
        }
    }

    /// Reachable bodies from `root` in bottom-up post-order (`root` last).
    fn post_order(&self, root: usize) -> Vec<usize> {
        let mut order = Vec::new();
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![(root, false)];
        while let Some((u, done)) = stack.pop() {
            if u >= self.nodes.len() {
                continue;
            }
            if done {
                order.push(u);
                continue;
            }
            if std::mem::replace(&mut seen[u], true) {
                continue;
            }
            stack.push((u, true));
            for &v in self.uses[u].iter().rev() {
                if v < self.nodes.len() && !seen[v] {
                    stack.push((v, false));
                }
            }
        }
        order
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

    /// How fast body `n`'s centre moves at `t`, metres per second, the world's frame (including
    /// any `In` frames' velocities and spins, and any `Spin` orientation's pivot).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn velocity(&self, n: usize, t: impl Into<Time>) -> Vec3 {
        self.kinematics(n, t).1
    }

    /// Body `n`'s angular velocity at `t`, radians per second, the world's frame.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn spin(&self, n: usize, t: impl Into<Time>) -> Vec3 {
        self.kinematics(n, t).2
    }

    /// Every body whose motion or orientation can move body `n` (`n` itself and its reachable `In`
    /// frames, bottom-up with `n` last).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn reachable_bodies(&self, n: usize) -> Vec<usize> {
        if self.uses[n].is_empty() { vec![n] } else { self.post_order(n) }
    }

    /// The stepped live bodies (`Tracks::is_stepped`) whose tracks place or turn body `n`: `[n]`
    /// for a stepped live body itself, and any stepped live `In` frame ancestors for a rider.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn stepped_sources(&self, n: usize) -> Vec<usize> {
        let Some(tracks) = &self.live else { return Vec::new() };
        if self.uses[n].is_empty() {
            return if tracks.is_stepped(n) { vec![n] } else { Vec::new() };
        }
        self.post_order(n).into_iter().filter(|&u| tracks.is_stepped(u)).collect()
    }

    /// Body `n`'s resolved orientation (with [`Orientation::WindSpin`] already coupled to
    /// `scene.wind`), or `None` when body `n` has no orientation or `n` is out of range.
    #[must_use]
    pub fn orientation(&self, n: usize) -> Option<&Orientation> {
        self.orientations.get(n).and_then(Option::as_ref)
    }

    /// Whether body `n` can be turned: it has an orientation, or it is in the frame of a body that
    /// can be.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn is_turned(&self, n: usize) -> bool {
        let own_turned = |u: usize| {
            self.orientations[u].is_some() || self.live.as_ref().is_some_and(|tracks| tracks.is_live(u))
        };
        if own_turned(n) {
            return true;
        }
        if self.uses[n].is_empty() {
            return false;
        }
        if let Some(&known) = self.lock().turned.get(&n) {
            return known;
        }
        let order = self.post_order(n);
        let mut memo = self.lock();
        for u in order {
            if memo.turned.contains_key(&u) {
                continue;
            }
            let t =
                own_turned(u) || self.uses[u].iter().any(|f| memo.turned.get(f).copied().unwrap_or(false));
            memo.turned.insert(u, t);
        }
        memo.turned.get(&n).copied().unwrap_or(false)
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
        let (from, to) = (from.into(), to.into());
        if from.partial_cmp(&to).is_none_or(std::cmp::Ordering::is_gt) {
            return Vec::new();
        }
        if self.uses[n].is_empty() {
            return self.nodes[n].breaks(from, to, &NoFrames);
        }
        let wkey = window_key(from, to);
        if let Some(known) = self.lock().breaks.get(&(n, wkey)).cloned() {
            return (*known).clone();
        }
        let windowed = WindowedFrames { poses: self, root_lo: from, root_hi: to, root_key: wkey };
        windowed.warm(n);
        if let Some(known) = self.lock().breaks.get(&(n, wkey)).cloned() {
            (*known).clone()
        } else {
            self.nodes[n].breaks(from, to, &windowed)
        }
    }

    /// Whether body `n`'s position repeats: its motion's [`Cycle`], with its frames'.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn cycle(&self, n: usize) -> Cycle {
        if self.uses[n].is_empty() {
            return self.nodes[n].cycle(self.gravity, &NoFrames);
        }
        self.warm_cycles_and_fastest(n);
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
        self.period(n).map(|period| (1.0 / period).min(f64::MAX))
    }

    /// A bound on body `n`'s speed over `[from, to]`, metres per second, in the world's frame:
    /// what [`crate::events`]'s scan steps by. A live body's is [`crate::live::Tracks::speed_bound`]
    /// (exact for a flight, a guard for a stepped law); a body of a tree is
    /// [`crate::Motion::speed_bound`]. `None` where there is none: a body in another body's frame
    /// (`In`), `Step` keys, and a pendulum swung to its pivot's height.
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn speed_bound(&self, n: usize, from: impl Into<Time>, to: impl Into<Time>) -> Option<f64> {
        if let Some(bound) = self.live.as_ref().and_then(|t| t.speed_bound(n, from.into(), to.into())) {
            return Some(bound);
        }
        if !self.uses[n].is_empty() {
            return None;
        }
        self.nodes[n].speed_bound(self.gravity)
    }

    /// [`Self::speed_bound`] from `from`, valid up to an instant `until ≤ limit`: `(bound, until)`.
    /// A body that waits to start, or has stopped, is bounded by zero for as long (a live body's
    /// is valid for 16 s of its track at most).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn speed_until(&self, n: usize, from: Time, limit: Time) -> Option<(f64, Time)> {
        if self.live.as_ref().is_some_and(|t| t.is_live(n)) {
            let until = if from + 16.0 < limit { from + 16.0 } else { limit };
            return self.speed_bound(n, from, until).map(|s| (s, until));
        }
        if !self.uses[n].is_empty() {
            return None;
        }
        self.nodes[n].speed_until(self.gravity, from, limit)
    }

    /// The quickest oscillation in body `n`'s position, hertz (see [`crate::Motion::fastest`]).
    ///
    /// # Panics
    /// When there is no body `n`.
    #[must_use]
    pub fn fastest(&self, n: usize) -> f64 {
        let own = if self.uses[n].is_empty() {
            self.nodes[n].fastest(self.gravity, &NoFrames)
        } else {
            self.warm_cycles_and_fastest(n);
            self.nodes[n].fastest(self.gravity, self)
        };
        own.max(self.live_fastest[n])
    }

    /// Populates `Memo::cycle` and `Memo::fastest` for `root`'s frame dependencies bottom-up so
    /// deep frame chains never recurse down the call stack.
    fn warm_cycles_and_fastest(&self, root: usize) {
        let need = {
            let memo = self.lock();
            self.uses[root].iter().any(|f| !memo.cycle.contains_key(f) || !memo.fastest.contains_key(f))
        };
        if !need {
            return;
        }
        let order = self.post_order(root);
        for u in order {
            if u == root {
                continue;
            }
            if !self.lock().cycle.contains_key(&u) {
                let own = self.nodes[u].cycle(self.gravity, self);
                let cycle = match &self.orientations[u] {
                    Some(orientation) if !orientation.is_constant() => Cycle::Never,
                    _ if self.live.as_ref().is_some_and(|t| t.is_live(u)) => Cycle::Never,
                    _ => own,
                };
                self.lock().cycle.insert(u, cycle);
            }
            if !self.lock().fastest.contains_key(&u) {
                let turning = self.orientations[u].as_ref().and_then(Orientation::frequency).unwrap_or(0.0);
                let fastest = (self.nodes[u].fastest(self.gravity, self).max(self.live_fastest[u]) + turning)
                    .min(f64::MAX);
                self.lock().fastest.insert(u, fastest);
            }
        }
    }
}

/// Per-call flat lookup table for [`Poses::pose`].
struct TableFrames(HashMap<(usize, TimeKey), Pose>);

impl Frames for TableFrames {
    fn pose(&self, body: usize, t: Time) -> Pose {
        self.0.get(&(body, time_key(t))).copied().unwrap_or_else(|| Pose::at(Vec3::ZERO))
    }
    fn breaks(&self, _: usize, _: Time, _: Time, _: &mut Vec<Time>) {}
    fn cycle(&self, _: usize) -> Cycle {
        Cycle::Still
    }
    fn fastest(&self, _: usize) -> f64 {
        0.0
    }
}

/// Per-call flat lookup table for [`Poses::kinematics`].
struct KinematicsFrames(HashMap<(usize, TimeKey), (Pose, Vec3, Vec3)>);

impl Frames for KinematicsFrames {
    fn pose(&self, body: usize, t: Time) -> Pose {
        self.0.get(&(body, time_key(t))).map_or_else(|| Pose::at(Vec3::ZERO), |(p, _, _)| *p)
    }
    fn velocity(&self, body: usize, t: Time) -> [f64; 3] {
        self.0.get(&(body, time_key(t))).map_or([0.0; 3], |(_, v, _)| v.to_array())
    }
    fn spin(&self, body: usize, t: Time) -> [f64; 3] {
        self.0.get(&(body, time_key(t))).map_or([0.0; 3], |(_, _, w)| w.to_array())
    }
    fn breaks(&self, _: usize, _: Time, _: Time, _: &mut Vec<Time>) {}
    fn cycle(&self, _: usize) -> Cycle {
        Cycle::Still
    }
    fn fastest(&self, _: usize) -> f64 {
        0.0
    }
}

/// Evaluates `breaks` over one root window `[root_lo, root_hi]`: each reachable frame body's
/// sorted, 1-ns-deduped, capped kinks over `[root_lo, root_hi]` are computed once bottom-up and
/// sliced by binary search for any `Sequence` sub-window, keeping `Memo::breaks` `O(bodies)` rather
/// than `O(bodies³)`.
struct WindowedFrames<'a> {
    poses: &'a Poses,
    root_lo: Time,
    root_hi: Time,
    root_key: WindowKey,
}

impl WindowedFrames<'_> {
    fn warm(&self, root: usize) {
        if self.poses.lock().breaks.contains_key(&(root, self.root_key)) {
            return;
        }
        let order = self.poses.post_order(root);
        for u in order {
            if self.poses.lock().breaks.contains_key(&(u, self.root_key)) {
                continue;
            }
            let kinks = Arc::new(self.poses.nodes[u].breaks(self.root_lo, self.root_hi, self));
            let mut memo = self.poses.lock();
            if memo.breaks.len() < MAX_MEMO_WINDOWS {
                memo.breaks.insert((u, self.root_key), kinks);
            }
        }
    }
}

impl Frames for WindowedFrames<'_> {
    fn pose(&self, body: usize, t: Time) -> Pose {
        self.poses.pose(body, t)
    }
    fn velocity(&self, body: usize, t: Time) -> [f64; 3] {
        self.poses.velocity(body, t).to_array()
    }
    fn spin(&self, body: usize, t: Time) -> [f64; 3] {
        self.poses.spin(body, t).to_array()
    }

    fn breaks(&self, body: usize, lo: Time, hi: Time, out: &mut Vec<Time>) {
        if body >= self.poses.nodes.len()
            || lo.partial_cmp(&hi).is_none_or(std::cmp::Ordering::is_gt)
            || out.len() >= BREAKS_RAW_CAP
        {
            return;
        }
        if lo >= self.root_lo && hi <= self.root_hi {
            let full = if let Some(known) = self.poses.lock().breaks.get(&(body, self.root_key)).cloned() {
                known
            } else {
                self.warm(body);
                self.poses.lock().breaks.get(&(body, self.root_key)).cloned().unwrap_or_else(|| {
                    Arc::new(self.poses.nodes[body].breaks(self.root_lo, self.root_hi, self))
                })
            };
            let a = full.partition_point(|&t| t < lo);
            let b = full[a..].partition_point(|&t| t <= hi) + a;
            let room = BREAKS_RAW_CAP.saturating_sub(out.len());
            out.extend_from_slice(&full[a..b.min(a + room)]);
            return;
        }
        // Only reachable in an unvalidated scene with `In` under a time-mapping combinator.
        let sub_key = window_key(lo, hi);
        if let Some(known) = self.poses.lock().breaks.get(&(body, sub_key)).cloned() {
            let room = BREAKS_RAW_CAP.saturating_sub(out.len());
            out.extend_from_slice(&known[..known.len().min(room)]);
            return;
        }
        let sub = WindowedFrames { poses: self.poses, root_lo: lo, root_hi: hi, root_key: sub_key };
        sub.warm(body);
        let found = self
            .poses
            .lock()
            .breaks
            .get(&(body, sub_key))
            .cloned()
            .unwrap_or_else(|| Arc::new(self.poses.nodes[body].breaks(lo, hi, &sub)));
        let room = BREAKS_RAW_CAP.saturating_sub(out.len());
        out.extend_from_slice(&found[..found.len().min(room)]);
    }

    fn cycle(&self, body: usize) -> Cycle {
        Frames::cycle(self.poses, body)
    }

    fn fastest(&self, body: usize) -> f64 {
        Frames::fastest(self.poses, body)
    }
}

impl Frames for Poses {
    fn pose(&self, body: usize, t: Time) -> Pose {
        if body >= self.nodes.len() {
            return Pose::at(Vec3::ZERO);
        }
        Poses::pose(self, body, t)
    }

    fn velocity(&self, body: usize, t: Time) -> [f64; 3] {
        if body >= self.nodes.len() {
            return [0.0; 3];
        }
        Poses::velocity(self, body, t).to_array()
    }

    fn spin(&self, body: usize, t: Time) -> [f64; 3] {
        if body >= self.nodes.len() {
            return [0.0; 3];
        }
        Poses::spin(self, body, t).to_array()
    }

    fn breaks(&self, body: usize, lo: Time, hi: Time, out: &mut Vec<Time>) {
        if body >= self.nodes.len()
            || lo.partial_cmp(&hi).is_none_or(std::cmp::Ordering::is_gt)
            || out.len() >= BREAKS_RAW_CAP
        {
            return;
        }
        let found = Poses::breaks(self, body, lo, hi);
        let room = BREAKS_RAW_CAP.saturating_sub(out.len());
        out.extend_from_slice(&found[..found.len().min(room)]);
    }

    fn cycle(&self, body: usize) -> Cycle {
        if body >= self.nodes.len() {
            return Cycle::Still;
        }
        if let Some(&known) = self.lock().cycle.get(&body) {
            return known;
        }
        let own = Poses::cycle(self, body);
        let cycle = match &self.orientations[body] {
            Some(orientation) if !orientation.is_constant() => Cycle::Never,
            _ if self.live.as_ref().is_some_and(|t| t.is_live(body)) => Cycle::Never,
            _ => own,
        };
        self.lock().cycle.insert(body, cycle);
        cycle
    }

    fn fastest(&self, body: usize) -> f64 {
        if body >= self.nodes.len() {
            return 0.0;
        }
        if let Some(&known) = self.lock().fastest.get(&body) {
            return known;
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

    #[test]
    fn poses_couple_wind_spin_rotor_to_scene_wind() {
        use crate::rig::sway::{SwayWindProfile, SwayWindSpec};

        let mut s = scene();
        s.bodies.clear();
        let mut rotor = BodySpec::moving("rotor", 1.0, Motion::Static { position: [0.0, 0.0, 12.0] });
        rotor.orientation = Some(Orientation::WindSpin {
            axis: [1.0, 0.0, 0.0],
            radius: 4.0,
            tip_speed_ratio: 5.0,
            wind_speed: None,
            phase: 0.0,
            pivot: [0.0; 3],
        });
        s.bodies.push(rotor);

        // Without scene wind: calm (ω = 0 rad/s), stays at rest.
        s.wind = None;
        let calm_poses = Poses::new(&s);
        assert!(calm_poses.pose(0, 3.0).rotation.is_identity());

        // With 8 m/s scene wind along +X: ω = λ * v / R = 10 rad/s.
        s.wind = Some(SwayWindSpec {
            direction: [1.0, 0.0],
            u_star: 0.0,
            profile: SwayWindProfile::PowerLaw { reference_speed: 8.0, exponent: 0.0, displacement: 0.0 },
            ..SwayWindSpec::default()
        });
        let wind_poses = Poses::new(&s);
        let q = wind_poses.pose(0, std::f64::consts::FRAC_PI_2 / 10.0).rotation;
        assert!((q.rotate(Vec3::Y) - Vec3::Z).length() < 1e-12);
    }
}
