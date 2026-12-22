//! The physical camera (`docs/slices/S20.md` §2, "The walker"; the owner's ruling of 25 Nov
//! 2026): a player-sized box that walks, jumps, steps up, slides along walls and flies, against
//! whatever is solid. Pure arithmetic: nothing here knows the engine, the scene or the window.
//! What is solid is asked of an [`Occupancy`]; the scene's is `crate::occupancy`. The world's voxels
//! are not boxes: they are the shared ray query's occupancy ([`cav_core::voxel::ray::Occupancy`]),
//! and the box is swept through them by its [`sweep`](cav_core::voxel::ray::Occupancy::sweep)
//! (TASK-S25-31); only what is not voxels of the world (a floor, a wall, a body) is asked as boxes.
//!
//! Frames and units: metres in the world's frame (x east, y north, z up), seconds, metres per
//! second. The box has its faces along the axes and never turns.
//!
//! **How a step moves.** The velocity is brought up to date for the frame's time (the horizontal
//! part eases toward the wanted one, [`crate::camera::ease`]; walking, the vertical part falls
//! under gravity, integrated exactly; flying, it eases too). The move is then made one axis at a
//! time, up-and-down first, each axis *swept*: the solid boxes in the whole region the move
//! covers are asked for once, and the move along an axis is cut short at the nearest face in its
//! way. So the box ends touching what stopped it (within [`EPS`]), never inside it, at any
//! speed: nothing is skipped between frames. A move longer than [`MAX_SWEEP`] is made in parts,
//! which bounds the region asked for and changes nothing else.
//!
//! **Choices recorded.**
//! - *Starting inside matter* (walk mode entered with the eye in a wall, noclip turned off in
//!   one, a body moved onto the camera): the box is lifted to the nearest free place straight
//!   above ([`Walker::lift`]). Out of a building that is its roof; out of the ground, the
//!   surface.
//! - *Stepping up*: walking on the ground into something no higher than one voxel of what it
//!   stands on or of what is in the way (the larger, at most [`Settings::step_cap`]) climbs it.
//! - *Sneaking* walks slower and does not walk off an edge more than one step high.
//! - *Landing while flying down* (Shift held) is walking again, as a creative-mode game has it.
//! - *Noclip* is no collision at all, and so no ground to walk on: it implies flying.

use cav_core::Vec3;
use cav_core::voxel::ray;
use serde::Deserialize;

pub use cav_audio::FootstepSurface;

use crate::camera::{MAX_DT, ease};

/// Nominal walking single-step stride length, metres.
pub const WALK_STRIDE_LENGTH_M: f64 = 0.72;

/// Nominal sprinting single-step stride length, metres.
pub const SPRINT_STRIDE_LENGTH_M: f64 = 1.05;

/// Lateral foot placement offset `±0.14 m` perpendicular to heading.
pub const FOOT_LATERAL_OFFSET_M: f64 = 0.14;

/// Minimum downward landing speed `|v_z|` required to trigger a landing thud, metres per second.
pub const LANDING_SPEED_THRESHOLD_MPS: f64 = 0.5;

/// How close two faces are to count as touching, metres. A box rests *on* a face, to rounding;
/// tests of "inside" allow this much.
pub const EPS: f64 = 1e-9;

/// The longest move swept in one part, metres: longer moves are made as several, so that the
/// region whose solids are asked for stays small. (At 1000 m/s and a 0.1 s frame: 50 parts.)
pub const MAX_SWEEP: f64 = 2.0;

/// The greatest speed of a fall, metres per second.
pub const TERMINAL: f64 = 100.0;

/// A box with its faces along the axes, metres in the world's frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    /// The corner with the least x, y and z.
    pub min: [f64; 3],
    /// The corner with the greatest.
    pub max: [f64; 3],
}

impl Aabb {
    /// Whether the two boxes share more than a face: they overlap by more than [`EPS`] on every
    /// axis.
    #[must_use]
    pub fn overlaps(&self, other: &Self) -> bool {
        (0..3).all(|a| self.min[a] < other.max[a] - EPS && self.max[a] > other.min[a] + EPS)
    }

    /// The box moved by `by` metres.
    #[must_use]
    pub fn moved(&self, by: [f64; 3]) -> Self {
        Self {
            min: [self.min[0] + by[0], self.min[1] + by[1], self.min[2] + by[2]],
            max: [self.max[0] + by[0], self.max[1] + by[1], self.max[2] + by[2]],
        }
    }

    /// The box moved `by` metres along `axis` (0 x, 1 y, 2 z).
    #[must_use]
    pub fn along(&self, axis: usize, by: f64) -> Self {
        let mut step = [0.0; 3];
        step[axis] = by;
        self.moved(step)
    }

    /// The least box holding both.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: [0, 1, 2].map(|a| self.min[a].min(other.min[a])),
            max: [0, 1, 2].map(|a| self.max[a].max(other.max[a])),
        }
    }

    /// The box grown by `by[a]` metres on both sides of each axis.
    #[must_use]
    pub fn grown(&self, by: [f64; 3]) -> Self {
        Self { min: [0, 1, 2].map(|a| self.min[a] - by[a]), max: [0, 1, 2].map(|a| self.max[a] + by[a]) }
    }
}

/// One solid box, and what it is made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    /// Where it is, metres in the world's frame.
    pub bounds: Aabb,
    /// The side of a voxel of the matter it is part of, metres: what "a step of one voxel" is
    /// for it. Zero for matter not made of voxels (a floor, a wall).
    pub voxel: f64,
}

/// What is solid: the walker's only knowledge of the scene.
pub trait Occupancy {
    /// Adds to `out` every solid box that overlaps `region` (metres, the world's frame). Boxes
    /// may reach outside it, and may overlap one another; one that does not touch the region
    /// may be added too (it costs time, not correctness). All matter in the region must be
    /// covered.
    fn solids(&self, region: &Aabb, out: &mut Vec<Solid>);

    /// The world's voxels that may overlap `region` (metres, the world's frame), as the shared
    /// ray query's occupancy: every occupied cell in the region must be in it (more may be).
    /// `None` for a scene whose matter is all boxes (the default).
    fn voxels(&self, _region: &Aabb) -> Option<ray::Occupancy> {
        None
    }
}

/// What is solid near one move: the boxes and the world's voxels asked of an [`Occupancy`] for a
/// region, and the questions the walker puts to them.
#[derive(Default)]
struct Near {
    solids: Vec<Solid>,
    voxels: Option<ray::Occupancy>,
}

/// The most sub-sweeps [`Near::clip_voxels`] runs when a single sweep hits
/// [`ray::MAX_SWEEP_CELLS`], before halting safely at the furthest verified empty distance.
const MAX_SUB_SWEEPS: u32 = 64;

fn vec3(v: [f64; 3]) -> Vec3 {
    Vec3::new(v[0], v[1], v[2])
}

impl Near {
    /// Asks `world` for its matter in `region`.
    fn fill(&mut self, world: &dyn Occupancy, region: &Aabb) {
        self.solids.clear();
        world.solids(region, &mut self.solids);
        self.voxels = world.voxels(region);
    }

    /// Whether `b` overlaps any matter by more than [`EPS`] (the same test as
    /// [`Aabb::overlaps`], for boxes and voxels alike).
    fn overlaps(&self, b: &Aabb) -> bool {
        self.solids.iter().any(|s| s.bounds.overlaps(b)) || self.top(b).is_some()
    }

    /// The highest top of the matter `b` overlaps by more than [`EPS`], if any.
    fn top(&self, b: &Aabb) -> Option<f64> {
        let boxes = self.solids.iter().filter(|s| s.bounds.overlaps(b)).map(|s| s.bounds.max[2]);
        let cells = self.voxels.iter().filter_map(|occupancy| {
            let inner = b.grown([-EPS; 3]);
            let z = occupancy.highest_overlapping(vec3(inner.min), vec3(inner.max))?;
            Some(ray::plane(occupancy.grid(), 2, z + 1))
        });
        boxes.chain(cells).fold(None, |top, z| Some(top.map_or(z, |t: f64| t.max(z))))
    }

    /// How far of `d` metres along `axis` the box `b` can move before matter is in its way, and
    /// the voxel size of what stopped it (if something did).
    fn clip(&self, b: &Aabb, axis: usize, d: f64) -> (f64, Option<f64>) {
        let (mut best, by) = clip(b, axis, d, &self.solids);
        let mut by = by.map(|n| self.solids[n].voxel);
        if let Some((moved, pitch)) = self.clip_voxels(b, axis, d) {
            if moved.abs() < best.abs() {
                (best, by) = (moved, Some(pitch));
            } else if moved == best && by.is_some() {
                // A tie: the larger voxel is the step one may climb.
                by = by.map(|v| v.max(pitch));
            }
        }
        (best, by)
    }

    /// The world's voxels' part of [`Self::clip`]: the move cut short at the first cell the
    /// leading face of `b` meets (`docs/slices/S25.md` §2), and the cell's side. Across the move
    /// `b` is shrunk by [`EPS`] so that what it overlaps by no more is beside it (as [`clip`] has
    /// it); along the move only the leading face (`half[axis] = 0`) is swept, starting `back`
    /// ([`EPS`], or one ulp far from the origin where [`EPS`] is below half an ulp) behind the
    /// leading face so a resting overlap up to [`EPS`] ahead stops at 0 while trailing cells
    /// behind the box are never touched. When a sweep hits [`ray::MAX_SWEEP_CELLS`], its reach is
    /// subdivided and never treated as clear.
    fn clip_voxels(&self, b: &Aabb, axis: usize, d: f64) -> Option<(f64, f64)> {
        let occupancy = self.voxels.as_ref()?;
        if d == 0.0 {
            return None;
        }
        let sign = d.signum();
        let mut origin = [0.0; 3];
        let mut half = [0.0; 3];
        for a in 0..3 {
            if a == axis {
                continue;
            }
            let lo = b.min[a] + EPS;
            let hi = (b.max[a] - EPS).min(b.max[a].next_down());
            if lo >= hi {
                return None;
            }
            origin[a] = 0.5 * (lo + hi);
            half[a] = (origin[a] - lo).min(hi - origin[a]).max(0.0);
        }
        let lead = if d > 0.0 { b.max[axis] } else { b.min[axis] };
        let step_back = EPS.min(0.25 * (b.max[axis] - b.min[axis]).max(0.0));
        origin[axis] = if d > 0.0 {
            (lead - step_back).min(lead.next_down())
        } else {
            (lead + step_back).max(lead.next_up())
        };
        let back = (lead - origin[axis]).abs();
        let mut direction = [0.0; 3];
        direction[axis] = sign;
        let reach = d.abs() + 2.0 * back;
        let pitch = occupancy.grid().pitch;
        let finish = |t: f64| {
            let moved = (t - back).max(0.0).min(d.abs());
            (moved < d.abs()).then_some((sign * moved, pitch))
        };
        let first = occupancy.sweep(vec3(origin), vec3(direction), half, reach);
        if !first.stopped {
            return first.hit.and_then(|hit| finish(hit.t));
        }
        // `MAX_SWEEP_CELLS` reached: walk `reach` in adaptive parts; if even a sub-cell slice or
        // the call budget is exhausted, halt safely at the furthest verified empty distance.
        let mut cursor = 0.0;
        let mut seg = 0.5 * reach;
        let mut calls = 0u32;
        while cursor < reach {
            if calls >= MAX_SUB_SWEEPS {
                return finish(cursor);
            }
            let step = seg.min(reach - cursor);
            let mut sub_origin = origin;
            sub_origin[axis] += sign * cursor;
            calls += 1;
            let cast = occupancy.sweep(vec3(sub_origin), vec3(direction), half, step);
            if cast.stopped {
                let next_seg = 0.5 * step;
                if step <= 0.5 * pitch || next_seg == 0.0 || next_seg == step {
                    return finish(cursor);
                }
                seg = next_seg;
                continue;
            }
            if let Some(hit) = cast.hit {
                return finish(cursor + hit.t);
            }
            cursor += step;
            if cursor + step == cursor {
                break;
            }
            if cast.steps < ray::MAX_SWEEP_CELLS / 4 {
                seg = (seg * 2.0).min(reach - cursor);
            }
        }
        None
    }
}

/// Nothing solid anywhere.
pub struct Void;

impl Occupancy for Void {
    fn solids(&self, _region: &Aabb, _out: &mut Vec<Solid>) {}
}

/// The walker's settings (`ui/camera.ron`, under `walk`; `camera-set` changes one).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// The box's side along x and along y, metres.
    pub width: f64,
    /// The box's height, metres.
    pub height: f64,
    /// How far above its feet the eye is, metres; below `height`.
    pub eye_height: f64,
    /// The walking speed, metres per second.
    pub speed: f64,
    /// What sprinting multiplies the walking speed by.
    pub sprint: f64,
    /// What sneaking multiplies the walking speed by.
    pub sneak: f64,
    /// How high a jump lifts the feet, metres.
    pub jump_height: f64,
    /// The highest step climbed, metres, whatever the voxels' size.
    pub step_cap: f64,
}

/// What the keys ask of the walker for one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wish {
    /// The horizontal velocity wanted, `[x, y]` metres per second (sprint and sneak already in
    /// it).
    pub along: [f64; 2],
    /// Flying: the vertical velocity wanted, metres per second, up positive. Not read walking.
    pub up: f64,
    /// Walking: jump, if on the ground.
    pub jump: bool,
    /// Walking: sneak (do not walk off an edge).
    pub sneak: bool,
}

/// What a step needs of its surroundings besides the matter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Env {
    /// The acceleration of gravity, metres per second squared, down positive (the scene's
    /// `array.instrument.gravity`).
    pub gravity: f64,
    /// The time constant with which the velocity eases toward the wanted one, seconds.
    pub easing: f64,
}

/// The physical camera: a box that stands on its feet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Walker {
    /// The middle of the box's underside, metres in the world's frame.
    pub feet: [f64; 3],
    /// Its velocity, metres per second.
    pub velocity: [f64; 3],
    /// Whether the last step ended standing on something.
    pub on_ground: bool,
    /// Whether it flies (no gravity; Space and Shift go up and down) rather than walks.
    pub flying: bool,
    /// Whether nothing stops it (which implies flying).
    pub noclip: bool,
    /// The voxel size of what it last stood on, metres (0 for none).
    pub stood_on: f64,
}

impl Default for Walker {
    /// At the origin, at rest, flying, colliding.
    fn default() -> Self {
        Self {
            feet: [0.0; 3],
            velocity: [0.0; 3],
            on_ground: false,
            flying: true,
            noclip: false,
            stood_on: 0.0,
        }
    }
}

fn horizontal(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1])
}

/// How far of `d` metres along `axis` the box `b` can move before a face of `solids` is in its
/// way, and which solid stopped it (if one did).
fn clip(b: &Aabb, axis: usize, d: f64, solids: &[Solid]) -> (f64, Option<usize>) {
    if d == 0.0 {
        return (0.0, None);
    }
    let (o1, o2) = ((axis + 1) % 3, (axis + 2) % 3);
    let (mut best, mut by) = (d, None);
    for (n, solid) in solids.iter().enumerate() {
        let x = &solid.bounds;
        let beside = |o: usize| b.min[o] < x.max[o] - EPS && b.max[o] > x.min[o] + EPS;
        if !(beside(o1) && beside(o2)) {
            continue;
        }
        if d > 0.0 && x.min[axis] >= b.max[axis] - EPS {
            let gap = (x.min[axis] - b.max[axis]).max(0.0);
            if gap < best {
                (best, by) = (gap, Some(n));
            }
        } else if d < 0.0 && x.max[axis] <= b.min[axis] + EPS {
            let gap = (x.max[axis] - b.min[axis]).min(0.0);
            if gap > best {
                (best, by) = (gap, Some(n));
            }
        }
    }
    (best, by)
}

impl Walker {
    /// A walker whose eye is at `eye` (metres, the world's frame), at rest.
    #[must_use]
    pub fn at_eye(eye: [f64; 3], settings: &Settings) -> Self {
        Self { feet: [eye[0], eye[1], eye[2] - settings.eye_height], ..Self::default() }
    }

    /// Where its eye is, metres in the world's frame.
    #[must_use]
    pub fn eye(&self, settings: &Settings) -> [f64; 3] {
        [self.feet[0], self.feet[1], self.feet[2] + settings.eye_height]
    }

    /// Its box.
    #[must_use]
    pub fn bounds(&self, settings: &Settings) -> Aabb {
        let half = 0.5 * settings.width;
        Aabb {
            min: [self.feet[0] - half, self.feet[1] - half, self.feet[2]],
            max: [self.feet[0] + half, self.feet[1] + half, self.feet[2] + settings.height],
        }
    }

    /// Whether its box is inside matter of `world` (by more than [`EPS`]).
    #[must_use]
    pub fn inside(&self, world: &dyn Occupancy, settings: &Settings) -> bool {
        let (b, mut near) = (self.bounds(settings), Near::default());
        near.fill(world, &b);
        near.overlaps(&b)
    }

    /// Lifts the box straight up until it is in no matter of `world`: onto the highest top of
    /// what it is in, again and again (at most 256 times; a box still inside matter then stays
    /// where that left it). Its fall is stopped.
    pub fn lift(&mut self, world: &dyn Occupancy, settings: &Settings) {
        let mut near = Near::default();
        self.lift_through(world, settings, &mut near);
    }

    fn lift_through(&mut self, world: &dyn Occupancy, settings: &Settings, near: &mut Near) {
        for _ in 0..256 {
            let b = self.bounds(settings);
            near.fill(world, &b);
            let Some(top) = near.top(&b) else { break };
            self.feet[2] = top;
            self.velocity[2] = 0.0;
        }
    }

    /// One step of `dt` seconds (at most [`MAX_DT`] of them): the velocity brought toward what
    /// `wish` asks, and the box moved through `world` (see the module's notes). With
    /// [`Self::noclip`] nothing stops it.
    pub fn step(&mut self, dt: f64, wish: &Wish, world: &dyn Occupancy, settings: &Settings, env: Env) {
        let _ = self.step_tracked(dt, wish, world, settings, env);
    }

    /// Like [`Self::step`], also returning the downward impact speed `|v_z|` (`m/s`) if the
    /// walker transitioned onto ground during this step (`None` when already grounded, airborne,
    /// flying, or in `noclip`).
    pub fn step_tracked(
        &mut self,
        dt: f64,
        wish: &Wish,
        world: &dyn Occupancy,
        settings: &Settings,
        env: Env,
    ) -> Option<f64> {
        let was_on_ground = self.on_ground && !self.flying && !self.noclip;
        let dt = dt.clamp(0.0, MAX_DT);
        self.flying |= self.noclip;
        let mut d = [0.0; 3];
        for axis in 0..2 {
            (self.velocity[axis], d[axis]) = ease(self.velocity[axis], wish.along[axis], dt, env.easing);
        }
        if self.flying {
            (self.velocity[2], d[2]) = ease(self.velocity[2], wish.up, dt, env.easing);
        } else {
            let gravity = env.gravity.max(0.0);
            if wish.jump && self.on_ground {
                self.velocity[2] = (2.0 * gravity * settings.jump_height).sqrt();
                self.on_ground = false;
            }
            // Constant acceleration, integrated exactly: the mean of the speeds times the time.
            let before = self.velocity[2];
            self.velocity[2] = (before - gravity * dt).max(-TERMINAL);
            d[2] = 0.5 * (before + self.velocity[2]) * dt;
        }
        if wish.along == [0.0; 2] && horizontal(self.velocity) < 1e-4 {
            self.velocity[0] = 0.0;
            self.velocity[1] = 0.0;
        }
        if self.flying && wish.up == 0.0 && self.velocity[2].abs() < 1e-4 {
            self.velocity[2] = 0.0;
        }
        if self.noclip {
            for axis in 0..3 {
                self.feet[axis] += d[axis];
            }
            self.on_ground = false;
            return None;
        }
        let length = d[0].hypot(d[1]).hypot(d[2]);
        let parts = (length / MAX_SWEEP).ceil().max(1.0);
        let part = d.map(|x| x / parts);
        let mut near = Near::default();
        let mut landing_speed = None;
        for _ in 0..parts as usize {
            if let Some(vz) = self.sweep(part, wish, world, settings, &mut near) {
                landing_speed = Some(landing_speed.map_or(vz, |prev: f64| prev.max(vz)));
            }
        }
        if !was_on_ground && self.on_ground && !self.flying { landing_speed } else { None }
    }

    /// One swept move of `d` metres (no longer than [`MAX_SWEEP`]), axis by axis.
    fn sweep(
        &mut self,
        d: [f64; 3],
        wish: &Wish,
        world: &dyn Occupancy,
        settings: &Settings,
        near: &mut Near,
    ) -> Option<f64> {
        let start = self.bounds(settings);
        // Everything the move could touch: the box here and there, a step's height above (to
        // climb) and below (to know an edge), and a hair round.
        let reach = settings.step_cap + 0.1;
        let region = start.union(&start.moved(d)).grown([1e-6, 1e-6, reach]);
        near.fill(world, &region);
        if near.overlaps(&start) {
            // Inside matter: out of it first, upward; the move waits for the next step.
            self.lift_through(world, settings, near);
            self.on_ground = false;
            return None;
        }
        let mut b = start;
        // Up and down first, so that a landing is known before the walk along the ground.
        let pre_clip_vz = self.velocity[2];
        let (dz, under) = near.clip(&b, 2, d[2]);
        b = b.along(2, dz);
        if dz != d[2] {
            self.velocity[2] = 0.0;
        }
        let landed = d[2] < 0.0 && dz != d[2];
        let mut impact_vz = None;
        if landed {
            self.stood_on = under.unwrap_or(0.0);
            if self.flying && wish.up < 0.0 {
                self.flying = false;
            }
            if !self.flying {
                impact_vz = Some(pre_clip_vz.abs());
            }
        }
        if !self.flying || d[2] != 0.0 {
            self.on_ground = landed;
        }
        let walking = !self.flying && self.on_ground;
        let (mut dx, mut dy) = (d[0], d[1]);
        if walking && wish.sneak {
            (dx, dy) = Self::held_back(&b, dx, dy, self.stood_on.min(settings.step_cap), near);
        }
        let ground = b;
        let (mx, by_x) = near.clip(&b, 0, dx);
        b = b.along(0, mx);
        let (my, by_y) = near.clip(&b, 1, dy);
        b = b.along(1, my);
        let (mut mx, mut my) = (mx, my);
        if walking && (mx != dx || my != dy) {
            // In the way: one voxel of what is stood on, or of what is in the way, is climbed.
            let in_the_way = [by_x, by_y].into_iter().flatten().fold(0.0, f64::max);
            let height = self.stood_on.max(in_the_way).min(settings.step_cap);
            if height > 0.0 {
                let (up, _) = near.clip(&ground, 2, height);
                let mut c = ground.along(2, up);
                let (ux, _) = near.clip(&c, 0, dx);
                c = c.along(0, ux);
                let (uy, _) = near.clip(&c, 1, dy);
                c = c.along(1, uy);
                let (down, onto) = near.clip(&c, 2, -up);
                c = c.along(2, down);
                if ux.hypot(uy) > mx.hypot(my) + EPS {
                    (b, mx, my) = (c, ux, uy);
                    if let Some(voxel) = onto {
                        self.stood_on = voxel;
                    }
                }
            }
        }
        if mx != dx {
            self.velocity[0] = 0.0;
        }
        if my != dy {
            self.velocity[1] = 0.0;
        }
        let half = 0.5 * settings.width;
        self.feet = [b.min[0] + half, b.min[1] + half, b.min[2]];
        impact_vz
    }

    /// Sneaking: how much of a walk of `(dx, dy)` metres keeps something under the box `b`
    /// within a step of `step` metres below it. Each part is shortened 5 cm at a time, as far as
    /// nothing, until what is left ends over ground.
    fn held_back(b: &Aabb, dx: f64, dy: f64, step: f64, near: &Near) -> (f64, f64) {
        let drop = step.max(0.05) + 2.0 * EPS;
        let held = |x: f64, y: f64| near.overlaps(&b.moved([x, y, -drop]));
        let shorter = |v: f64| if v.abs() <= 0.05 { 0.0 } else { v - 0.05 * v.signum() };
        let (mut dx, mut dy) = (dx, dy);
        while dx != 0.0 && !held(dx, 0.0) {
            dx = shorter(dx);
        }
        while dy != 0.0 && !held(0.0, dy) {
            dy = shorter(dy);
        }
        while dx != 0.0 && dy != 0.0 && !held(dx, dy) {
            (dx, dy) = (shorter(dx), shorter(dy));
        }
        (dx, dy)
    }
}

/// Structured discrete event emitted on a heel-strike walking/sprinting step or jump landing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootstepEvent {
    /// World-frame position of the foot contact `[x, y, z]` metres (`±0.14 m` lateral offset).
    pub position_m: [f64; 3],
    /// Ground surface material category directly under the foot.
    pub surface: FootstepSurface,
    /// Horizontal speed during gait steps or downward impact speed `|v_z|` on landing, `m/s`.
    pub impact_speed_mps: f64,
    /// Ground wetness fraction in `[0.0, 1.0]` (`0.0` dry, `1.0` wet/puddled).
    pub wetness: f32,
    /// `true` on jump/fall landing, `false` on regular alternating stride steps.
    pub is_landing: bool,
    /// `true` for left foot, `false` for right foot.
    pub is_left: bool,
    /// Monotonic step index for seeded deterministic timbral variation.
    pub step_index: u64,
}

/// Frame inputs for [`FootstepTracker::advance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootstepStep {
    /// Walker foot position before [`Walker::step_tracked`], metres.
    pub prev_feet: [f64; 3],
    /// Downward vertical impact speed `|v_z|` if a landing occurred this step, `m/s`.
    pub landing_vz: Option<f64>,
    /// Elapsed frame time, seconds.
    pub dt: f64,
    /// Whether sprint gait stride length is active.
    pub sprinting: bool,
    /// Horizontal heading forward vector `[x, y]` used to orient `±0.14 m` left/right foot offsets.
    pub forward_xy: [f64; 2],
}

/// Deterministic gait-phase and landing-event accumulator for [`Walker`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootstepTracker {
    stride_phase: f64,
    next_is_left: bool,
    step_index: u64,
}

impl Default for FootstepTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl FootstepTracker {
    /// Creates a fresh gait tracker starting cleanly on left-foot stride phase `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self { stride_phase: 0.0, next_is_left: true, step_index: 0 }
    }

    /// Current normalised stride phase in `[0.0, 1.0)`.
    #[must_use]
    pub const fn stride_phase(&self) -> f64 {
        self.stride_phase
    }

    /// Advances the gait tracker from `step.prev_feet` to `next` over `step.dt` seconds and emits
    /// any resulting [`FootstepEvent`]s into `out`. Silent when stationary, airborne, flying, or
    /// `noclip`.
    pub fn advance(
        &mut self,
        step: FootstepStep,
        next: &Walker,
        mut classify: impl FnMut([f64; 3]) -> (FootstepSurface, f32),
        out: &mut Vec<FootstepEvent>,
    ) {
        let FootstepStep { prev_feet, landing_vz, dt, sprinting, forward_xy } = step;
        out.clear();
        if next.noclip || next.flying || dt <= 0.0 {
            self.stride_phase = 0.0;
            return;
        }
        let len_xy = forward_xy[0].hypot(forward_xy[1]);
        let right =
            if len_xy > 1.0e-9 { [forward_xy[1] / len_xy, -forward_xy[0] / len_xy] } else { [1.0, 0.0] };

        if let Some(vz) = landing_vz {
            if vz >= LANDING_SPEED_THRESHOLD_MPS && vz.is_finite() {
                let is_left = self.next_is_left;
                let sign = if is_left { -1.0 } else { 1.0 };
                let foot_pos = [
                    next.feet[0] + sign * FOOT_LATERAL_OFFSET_M * right[0],
                    next.feet[1] + sign * FOOT_LATERAL_OFFSET_M * right[1],
                    next.feet[2],
                ];
                let (surface, wetness) = classify(foot_pos);
                let step_index = self.step_index;
                self.next_is_left = !self.next_is_left;
                self.step_index = self.step_index.saturating_add(1);
                self.stride_phase = 0.0;
                out.push(FootstepEvent {
                    position_m: foot_pos,
                    surface,
                    impact_speed_mps: vz,
                    wetness,
                    is_landing: true,
                    is_left,
                    step_index,
                });
            }
            return;
        }

        if !next.on_ground {
            return;
        }

        let dist = (next.feet[0] - prev_feet[0]).hypot(next.feet[1] - prev_feet[1]);
        if dist <= 1.0e-6 || !dist.is_finite() {
            return;
        }
        let stride_len = if sprinting { SPRINT_STRIDE_LENGTH_M } else { WALK_STRIDE_LENGTH_M };
        let speed_mps = dist / dt;
        self.stride_phase += dist / stride_len;

        let mut emitted = 0usize;
        while self.stride_phase >= 1.0 && emitted < 4 {
            self.stride_phase -= 1.0;
            let is_left = self.next_is_left;
            let sign = if is_left { -1.0 } else { 1.0 };
            let foot_pos = [
                next.feet[0] + sign * FOOT_LATERAL_OFFSET_M * right[0],
                next.feet[1] + sign * FOOT_LATERAL_OFFSET_M * right[1],
                next.feet[2],
            ];
            let (surface, wetness) = classify(foot_pos);
            let step_index = self.step_index;
            self.next_is_left = !self.next_is_left;
            self.step_index = self.step_index.saturating_add(1);
            out.push(FootstepEvent {
                position_m: foot_pos,
                surface,
                impact_speed_mps: speed_mps,
                wetness,
                is_landing: false,
                is_left,
                step_index,
            });
            emitted += 1;
        }
        if self.stride_phase >= 1.0 {
            self.stride_phase = self.stride_phase.fract();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A handful of boxes.
    struct Blocks(Vec<Solid>);

    impl Occupancy for Blocks {
        fn solids(&self, region: &Aabb, out: &mut Vec<Solid>) {
            out.extend(self.0.iter().filter(|s| s.bounds.grown([EPS; 3]).overlaps(region)));
        }
    }

    const VOXEL: f64 = 0.25;

    fn solid(min: [f64; 3], max: [f64; 3]) -> Solid {
        Solid { bounds: Aabb { min, max }, voxel: VOXEL }
    }

    /// A floor whose top is z = 0, 200 m square.
    fn floor() -> Solid {
        solid([-100.0, -100.0, -1.0], [100.0, 100.0, 0.0])
    }

    fn settings() -> Settings {
        crate::camera::Settings::from_data().walk
    }

    const ENV: Env = Env { gravity: 9.81, easing: 0.08 };
    const DT: f64 = 1.0 / 60.0;

    fn standing(at: [f64; 3]) -> Walker {
        Walker { feet: at, flying: false, on_ground: true, ..Walker::default() }
    }

    /// Steps `walker` for `seconds` with `wish`, checking after every frame that it is in no
    /// matter. Returns the highest its feet were.
    fn run(walker: &mut Walker, world: &dyn Occupancy, wish: Wish, seconds: f64, dt: f64) -> f64 {
        let s = settings();
        let mut highest = walker.feet[2];
        for frame in 0..(seconds / dt).round() as usize {
            walker.step(dt, &wish, world, &s, ENV);
            assert!(walker.noclip || !walker.inside(world, &s), "inside matter at frame {frame}: {walker:?}");
            highest = highest.max(walker.feet[2]);
        }
        highest
    }

    #[test]
    fn the_walker_obeys_its_box() {
        // W1. Criteria (written before measuring): on a floor it rests with its eye at eye height
        // to 1e-9 m; walking into a wall it stops with its box 0 to 1 mm clear and slides along
        // it at the tangential speed; a step of one voxel is climbed, one of two is not; a jump
        // peaks at the stated height within 2 %; it is inside matter at no frame. Controls: with
        // nothing solid it falls for ever; with noclip it passes the wall.
        let s = settings();
        assert_eq!((s.width, s.height, s.eye_height), (0.6, 1.8, 1.62), "the brief's player");
        assert_eq!((s.speed, s.sprint, s.jump_height, s.step_cap), (4.3, 1.3, 1.25, 0.6));
        let still = Wish::default();

        // Dropped from half a metre, it rests on the floor, its eye at eye height.
        let world = Blocks(vec![floor()]);
        let mut walker = Walker { feet: [0.0, 0.0, 0.5], flying: false, ..Walker::default() };
        run(&mut walker, &world, still, 2.0, DT);
        assert!(walker.on_ground && walker.velocity == [0.0; 3], "{walker:?}");
        assert!((walker.eye(&s)[2] - s.eye_height).abs() < 1e-9, "the eye rests at {}", walker.eye(&s)[2]);
        // Control: with nothing solid it falls for ever (to the terminal speed, and on).
        let mut falling = Walker { feet: [0.0, 0.0, 0.5], flying: false, ..Walker::default() };
        run(&mut falling, &Void, still, 30.0, DT);
        assert!(!falling.on_ground && falling.feet[2] < -2000.0, "{falling:?}");
        assert!((falling.velocity[2] + TERMINAL).abs() < 1e-9);

        // A wall across x = 3: walking north-east into it stops the box at its face and slides
        // north at the wanted northward speed.
        let wall = solid([3.0, -100.0, 0.0], [4.0, 100.0, 5.0]);
        let world = Blocks(vec![floor(), wall]);
        let wish = Wish { along: [s.speed, 1.5], ..Wish::default() };
        let mut walker = standing([0.0, 0.0, 0.0]);
        run(&mut walker, &world, wish, 3.0, DT);
        let clear = 3.0 - walker.bounds(&s).max[0];
        assert!((-EPS..=1e-3).contains(&clear), "the box is {clear} m from the wall");
        assert!(
            walker.velocity[0] == 0.0 && (walker.velocity[1] - 1.5).abs() < 1e-9,
            "{:?}",
            walker.velocity
        );
        let y = walker.feet[1];
        run(&mut walker, &world, wish, 1.0, DT);
        assert!((walker.feet[1] - y - 1.5).abs() < 1e-9, "it slides at the tangential speed");
        assert!(walker.on_ground && walker.feet[2].abs() < 1e-9);
        // Control: with noclip the same walk passes through the wall.
        let mut ghost = Walker { noclip: true, ..standing([0.0, 0.0, 0.0]) };
        run(&mut ghost, &world, wish, 3.0, DT);
        assert!(ghost.feet[0] > 5.0 && ghost.flying, "noclip passes, flying: {ghost:?}");

        // A step of one voxel is climbed; of two, not.
        let east = Wish { along: [s.speed, 0.0], ..Wish::default() };
        for (voxels, climbed) in [(1.0, true), (2.0, false)] {
            let step = solid([2.0, -100.0, 0.0], [100.0, 100.0, voxels * VOXEL]);
            let world = Blocks(vec![floor(), step]);
            let mut walker = standing([0.0, 0.0, 0.0]);
            run(&mut walker, &world, east, 2.0, DT);
            if climbed {
                assert!(walker.feet[0] > 4.0 && (walker.feet[2] - VOXEL).abs() < 1e-9, "{walker:?}");
            } else {
                let clear = 2.0 - walker.bounds(&s).max[0];
                assert!((-EPS..=1e-3).contains(&clear) && walker.feet[2].abs() < 1e-9, "{walker:?}");
            }
        }
        // (A step higher than the cap is not climbed, whatever the voxel's size.)
        let tall = Solid { voxel: 1.0, ..solid([2.0, -100.0, 0.0], [100.0, 100.0, 1.0]) };
        let mut walker = standing([0.0, 0.0, 0.0]);
        run(&mut walker, &Blocks(vec![Solid { voxel: 1.0, ..floor() }, tall]), east, 2.0, DT);
        assert!(walker.feet[0] < 2.0 && walker.feet[2].abs() < 1e-9, "{walker:?}");

        // A jump peaks at the stated height, and only from the ground.
        let world = Blocks(vec![floor()]);
        let jump = Wish { jump: true, ..Wish::default() };
        let mut walker = standing([0.0, 0.0, 0.0]);
        walker.step(DT, &jump, &world, &s, ENV);
        let peak = run(&mut walker, &world, still, 2.0, DT);
        assert!((peak / s.jump_height - 1.0).abs() < 0.02, "the jump peaked at {peak} m");
        assert!(walker.on_ground && walker.feet[2].abs() < 1e-9, "and came down");
        let mut airborne = Walker { feet: [0.0, 0.0, 3.0], flying: false, ..Walker::default() };
        airborne.step(DT, &jump, &world, &s, ENV);
        assert!(airborne.velocity[2] < 0.0, "no jump from the air");
    }

    #[test]
    fn nothing_is_skipped_at_any_speed() {
        // The sweep's bound: flying at 1000 m/s, in frames of 0.1 s (100 m a frame), a wall 1 cm
        // thick still stops the box at its face. Control: a walker that only tests where it
        // ends (the same move with nothing between) is past the wall.
        let s = settings();
        let wall = solid([500.0, -100.0, -100.0], [500.01, 100.0, 100.0]);
        let world = Blocks(vec![wall]);
        let wish = Wish { along: [1000.0, 0.0], ..Wish::default() };
        let mut walker = Walker { feet: [0.0, 0.0, 0.0], ..Walker::default() };
        run(&mut walker, &world, wish, 2.0, MAX_DT);
        let clear = 500.0 - walker.bounds(&s).max[0];
        assert!((-EPS..=1e-3).contains(&clear), "stopped {clear} m from the wall");
        let mut naive = Walker { noclip: true, ..Walker::default() };
        let mut found = false;
        for _ in 0..20 {
            naive.step(MAX_DT, &wish, &world, &s, ENV);
            found |= naive.inside(&world, &s);
        }
        assert!(!found && naive.feet[0] > 501.0, "control: testing only where a frame ends skips the wall");
    }

    #[test]
    fn flying_collides_lands_and_sneaking_keeps_the_edge() {
        let s = settings();
        // Flying: no gravity; Space and Shift go up and down; a ceiling and a wall stop it.
        let ceiling = solid([-100.0, -100.0, 5.0], [100.0, 100.0, 6.0]);
        let wall = solid([3.0, -100.0, 0.0], [4.0, 100.0, 5.0]);
        let world = Blocks(vec![floor(), ceiling, wall]);
        let mut walker = Walker { feet: [0.0, 0.0, 2.0], ..Walker::default() };
        run(&mut walker, &world, Wish::default(), 1.0, DT);
        assert!((walker.feet[2] - 2.0).abs() < 1e-12 && walker.flying, "it hovers");
        run(&mut walker, &world, Wish { up: 4.0, along: [4.0, 0.0], ..Wish::default() }, 2.0, DT);
        assert!((5.0 - walker.bounds(&s).max[2]).abs() < 1e-9, "the ceiling stops it");
        assert!((3.0 - walker.bounds(&s).max[0]).abs() < 1e-9, "and the wall");
        // Flying down onto the ground is walking again.
        run(&mut walker, &world, Wish { up: -4.0, ..Wish::default() }, 2.0, DT);
        assert!(!walker.flying && walker.on_ground && walker.feet[2].abs() < 1e-9, "{walker:?}");
        // Control: drifting onto the ground without asking to go down does not land.
        let mut hovering = Walker { feet: [0.0, 0.0, 0.0], ..Walker::default() };
        run(&mut hovering, &world, Wish { along: [-1.0, 0.0], ..Wish::default() }, 1.0, DT);
        assert!(hovering.flying);

        // Sneaking does not walk off the edge of a platform 2 m up; walking does.
        let platform = solid([-1.0, -1.0, 0.0], [2.0, 1.0, 2.0]);
        let world = Blocks(vec![floor(), platform]);
        let east = [s.speed * s.sneak, 0.0];
        let mut sneaking = standing([0.0, 0.0, 2.0]);
        run(&mut sneaking, &world, Wish { along: east, sneak: true, ..Wish::default() }, 6.0, DT);
        assert!((sneaking.feet[2] - 2.0).abs() < 1e-9 && sneaking.on_ground, "{sneaking:?}");
        assert!(
            sneaking.feet[0] > 1.9 && sneaking.bounds(&s).min[0] < 2.0,
            "at the edge: {:?}",
            sneaking.feet
        );
        let mut walking = standing([0.0, 0.0, 2.0]);
        run(&mut walking, &world, Wish { along: east, ..Wish::default() }, 6.0, DT);
        assert!(walking.feet[2].abs() < 1e-9 && walking.feet[0] > 2.3, "control: walking falls off");

        // Starting inside matter, it is lifted to the nearest free place above: the top.
        let block = solid([-2.0, -2.0, 0.0], [2.0, 2.0, 7.0]);
        let world = Blocks(vec![floor(), block]);
        let mut buried = standing([0.0, 0.0, 1.0]);
        assert!(buried.inside(&world, &s));
        buried.step(DT, &Wish::default(), &world, &s, ENV);
        assert!(!buried.inside(&world, &s) && (buried.feet[2] - 7.0).abs() < 1e-9, "{buried:?}");
    }

    // ----- the world's voxels, swept through the shared ray query (TASK-S25-31) -----

    /// The same boxes as cells of the shared ray query's occupancy (the boxes' faces on the
    /// lattice of [`VOXEL`]).
    struct Cells(ray::Occupancy);

    impl Cells {
        fn of(boxes: &[Solid]) -> Self {
            use cav_core::voxel::world::{BRICK_SIDE, Brick, ChunkKey, WorldGrid};
            let grid = WorldGrid { origin: Vec3::ZERO, pitch: VOXEL, supersample: 1 };
            let side = i64::from(BRICK_SIDE);
            let mut bricks: std::collections::HashMap<ChunkKey, Brick> = std::collections::HashMap::new();
            for solid in boxes {
                let lo = solid.bounds.min.map(|v| (v / VOXEL).round() as i64);
                let hi = solid.bounds.max.map(|v| (v / VOXEL).round() as i64);
                for z in lo[2]..hi[2] {
                    for y in lo[1]..hi[1] {
                        for x in lo[0]..hi[0] {
                            let key =
                                ChunkKey::new(x.div_euclid(side), y.div_euclid(side), z.div_euclid(side));
                            bricks.entry(key).or_insert_with(|| Brick::empty(0, key)).set([
                                x.rem_euclid(side) as u32,
                                y.rem_euclid(side) as u32,
                                z.rem_euclid(side) as u32,
                            ]);
                        }
                    }
                }
            }
            Self(ray::Occupancy::new(grid, bricks.into_values()))
        }
    }

    impl Occupancy for Cells {
        fn solids(&self, _region: &Aabb, _out: &mut Vec<Solid>) {}

        fn voxels(&self, _region: &Aabb) -> Option<ray::Occupancy> {
            Some(self.0.clone())
        }
    }

    /// A floor whose top is z = 0, 24 m square (cells of [`VOXEL`] all of it).
    fn small_floor() -> Solid {
        solid([-12.0, -12.0, -1.0], [12.0, 12.0, 0.0])
    }

    /// Every frame of `walker` stepped with `wish` for `seconds` through `world`.
    fn trace(mut walker: Walker, world: &dyn Occupancy, wish: Wish, seconds: f64) -> Vec<Walker> {
        let s = settings();
        (0..(seconds / DT).round() as usize)
            .map(|_| {
                walker.step(DT, &wish, world, &s, ENV);
                walker
            })
            .collect()
    }

    /// The walker's scripted tasks of `the_walker_obeys_its_box` and its neighbours: each is the
    /// boxes, where it starts, what it is asked, and for how long.
    fn tasks() -> Vec<(&'static str, Vec<Solid>, Walker, Wish, f64)> {
        let s = settings();
        let wall = solid([3.0, -12.0, 0.0], [4.0, 12.0, 5.0]);
        let platform = solid([-1.0, -1.0, 0.0], [2.0, 1.0, 2.0]);
        let ceiling = solid([-12.0, -12.0, 5.0], [12.0, 12.0, 6.0]);
        let block = solid([-2.0, -2.0, 0.0], [2.0, 2.0, 7.0]);
        let east = Wish { along: [s.speed, 0.0], ..Wish::default() };
        let fall = Walker { feet: [0.0, 0.0, 0.5], flying: false, ..Walker::default() };
        vec![
            ("rests on the floor", vec![small_floor()], fall, Wish::default(), 2.0),
            (
                "slides along a wall",
                vec![small_floor(), wall],
                standing([0.0, 0.0, 0.0]),
                Wish { along: [s.speed, 1.5], ..Wish::default() },
                4.0,
            ),
            (
                "climbs a step of one voxel",
                vec![small_floor(), solid([2.0, -12.0, 0.0], [12.0, 12.0, VOXEL])],
                standing([0.0, 0.0, 0.0]),
                east,
                2.0,
            ),
            (
                "stops at a step of two",
                vec![small_floor(), solid([2.0, -12.0, 0.0], [12.0, 12.0, 2.0 * VOXEL])],
                standing([0.0, 0.0, 0.0]),
                east,
                2.0,
            ),
            (
                "jumps",
                vec![small_floor()],
                standing([0.0, 0.0, 0.0]),
                Wish { jump: true, ..Wish::default() },
                2.0,
            ),
            (
                "flies into a ceiling and a wall",
                vec![small_floor(), ceiling, wall],
                Walker { feet: [0.0, 0.0, 2.0], ..Walker::default() },
                Wish { up: 4.0, along: [4.0, 0.0], ..Wish::default() },
                2.0,
            ),
            (
                "flies down and lands",
                vec![small_floor(), ceiling, wall],
                Walker { feet: [0.0, 0.0, 3.0], ..Walker::default() },
                Wish { up: -4.0, ..Wish::default() },
                2.0,
            ),
            (
                "sneaks at an edge",
                vec![small_floor(), platform],
                standing([0.0, 0.0, 2.0]),
                Wish { along: [s.speed * s.sneak, 0.0], sneak: true, ..Wish::default() },
                6.0,
            ),
            (
                "walks off an edge",
                vec![small_floor(), platform],
                standing([0.0, 0.0, 2.0]),
                Wish { along: [s.speed * s.sneak, 0.0], ..Wish::default() },
                6.0,
            ),
            (
                "is lifted out of a block",
                vec![small_floor(), block],
                standing([0.0, 0.0, 1.0]),
                Wish::default(),
                1.0,
            ),
        ]
    }

    #[test]
    fn the_voxel_world_walks_as_the_boxes_do() {
        // TASK-S25-31, E8b's second clause. Criterion (written before measuring): every task of
        // the walker's, run once with the matter as boxes (the walker's own clip) and once as
        // cells of the shared ray query (the walker sweeping its box through them), is the same
        // walk: every frame's feet within 1e-9 m, its velocity within 1e-9 m/s, and the same
        // on_ground, flying and stood_on. Controls: the same tasks with the cells cleared or one
        // cell's width moved are not the same walk (the property is the walk, not a loose bound).
        let task = tasks();
        let mut worst = 0.0_f64;
        for (name, boxes, walker, wish, seconds) in &task {
            let by_boxes = trace(*walker, &Blocks(boxes.clone()), *wish, *seconds);
            let by_cells = trace(*walker, &Cells::of(boxes), *wish, *seconds);
            for (frame, (a, b)) in by_boxes.iter().zip(&by_cells).enumerate() {
                let apart =
                    (0..3).map(|k| (a.feet[k] - b.feet[k]).abs().max((a.velocity[k] - b.velocity[k]).abs()));
                let apart = apart.fold(0.0, f64::max);
                worst = worst.max(apart);
                assert!(
                    apart < 1e-9
                        && a.on_ground == b.on_ground
                        && a.flying == b.flying
                        && a.stood_on == b.stood_on,
                    "{name}, frame {frame}: boxes {a:?}, cells {b:?}"
                );
            }
        }
        println!("the cells walk as the boxes do: the worst frame differs by {worst:.2e}");

        // Control 1: cleared cells (the world made empty) are not the walk: the first task falls
        // for ever instead of resting.
        let (_, boxes, walker, wish, seconds) = &task[0];
        let rested = trace(*walker, &Cells::of(boxes), *wish, *seconds);
        let emptied = trace(*walker, &Cells::of(&[]), *wish, *seconds);
        assert!(rested.last().unwrap().on_ground && !emptied.last().unwrap().on_ground);
        assert!(emptied.last().unwrap().feet[2] < -10.0, "{:?}", emptied.last());
        // Control 2: the wall one cell further on stops the slide a cell later.
        let (_, boxes, walker, wish, seconds) = &task[1];
        let mut moved = boxes.clone();
        moved[1].bounds = moved[1].bounds.along(0, VOXEL);
        let at = |boxes: &[Solid]| trace(*walker, &Cells::of(boxes), *wish, *seconds).last().unwrap().feet[0];
        assert!((at(&moved) - at(boxes) - VOXEL).abs() < 1e-9, "{} against {}", at(&moved), at(boxes));
    }

    #[test]
    fn a_walker_inside_voxels_is_lifted_and_held_by_them() {
        // The questions put to the voxels beside the sweep: whether the box is inside them
        // (`inside`) and the highest top it is in (`lift`). Criterion: a walker 1 m up in a block
        // of cells 7 m tall is inside, and is lifted to 7 m exactly; one standing on its top is
        // not inside (touching is not overlapping). Control: the same with the cells cleared is
        // inside nothing.
        let s = settings();
        let boxes = vec![small_floor(), solid([-2.0, -2.0, 0.0], [2.0, 2.0, 7.0])];
        let world = Cells::of(&boxes);
        let mut walker = standing([0.0, 0.0, 1.0]);
        assert!(walker.inside(&world, &s));
        walker.lift(&world, &s);
        assert_eq!(walker.feet[2], 7.0);
        assert!(!walker.inside(&world, &s), "on the top, touching");
        assert!(!standing([0.0, 0.0, 1.0]).inside(&Cells::of(&[]), &s), "control: nothing to be inside");
    }

    #[test]
    fn coasting_and_grazing_against_voxel_walls_never_climb_roofs() {
        // Blocking 2a: an exponentially easing velocity (`wish.along = [0, 1.5]` after releasing W
        // near a wall, so the `< 1e-4` snap does not fire) or a grazing velocity (`<= 3e-8` m/s)
        // takes sub-`0.5 * EPS` steps toward a voxel wall. Every non-zero move must still clip to
        // 0 against the wall so `b.max` never drifts past `wall + EPS` and triggers `lift_through`
        // onto the roof. Control: leaving moves with `|dx| <= 0.5 * EPS` unclipped pushes `b.max`
        // past `3.0 + EPS` and lifts the walker to `z = 5.0` m.
        let s = settings();
        let wall = solid([3.0, -12.0, 0.0], [4.0, 12.0, 5.0]);
        let world = Cells::of(&[small_floor(), wall]);
        let half_w = 0.5 * s.width;

        // Releasing W `v₀·τ − 2·EPS` before the wall while strafing north (`wish.along = [0, 1.5]`):
        // the easing tail reaches the wall with `dx ≤ 0.5 * EPS` and would coast to `3.0 + 2·EPS`.
        let start_x = 3.0 - half_w - s.speed * ENV.easing + 2.0 * EPS;
        let mut coasting = Walker {
            feet: [start_x, 0.0, 0.0],
            velocity: [s.speed, 1.5, 0.0],
            flying: false,
            on_ground: true,
            stood_on: VOXEL,
            noclip: false,
        };
        let strafe = Wish { along: [0.0, 1.5], ..Wish::default() };
        run(&mut coasting, &world, strafe, 5.0, DT);
        assert!(coasting.feet[2].abs() < 1e-9 && coasting.bounds(&s).max[0] <= 3.0 + EPS, "{coasting:?}");
        assert_eq!(coasting.velocity[0], 0.0);

        // Grazing walk right at the wall face (`vx = 2e-8` m/s -> `dx ≈ 3.3e-10 < 0.5 * EPS`).
        let mut grazing = standing([3.0 - half_w, 0.0, 0.0]);
        run(&mut grazing, &world, Wish { along: [2.0e-8, 1.5], ..Wish::default() }, 5.0, DT);
        assert!(grazing.feet[2].abs() < 1e-9 && grazing.bounds(&s).max[0] <= 3.0 + EPS, "{grazing:?}");
        assert_eq!(grazing.velocity[0], 0.0);

        // Control: the old `|dx| <= 0.5 * EPS` bypass lets the coasting tail cross `3.0 + EPS`,
        // putting the box inside the wall so `lift` teleports it onto the 5 m roof.
        let mut bypassed = Walker {
            feet: [start_x, 0.0, 0.0],
            velocity: [s.speed, 1.5, 0.0],
            flying: false,
            on_ground: true,
            stood_on: VOXEL,
            noclip: false,
        };
        let mut near = Near::default();
        near.fill(&world, &Aabb { min: [-2.0, -2.0, -1.0], max: [5.0, 10.0, 6.0] });
        for _ in 0..300 {
            let (vx, dx) = ease(bypassed.velocity[0], 0.0, DT, ENV.easing);
            bypassed.velocity[0] = vx;
            if dx.abs() <= 0.5 * EPS {
                bypassed.feet[0] += dx;
            } else {
                let (mx, _) = near.clip(&bypassed.bounds(&s), 0, dx);
                bypassed.feet[0] += mx;
                if mx != dx {
                    bypassed.velocity[0] = 0.0;
                }
            }
            if bypassed.inside(&world, &s) {
                bypassed.lift(&world, &s);
                break;
            }
        }
        assert_eq!(bypassed.feet[2], 5.0, "control: sub-AHEAD bypass teleports onto the roof");
    }

    #[test]
    fn leading_face_sweep_walks_away_from_resting_walls_and_far_from_origin() {
        // Blocking 2b: (1) a box resting against a trailing voxel wall within `(0.5 * EPS, EPS]`
        // walks away cleanly on the first step because only its leading face is swept; (2) the
        // same walk at K2's `2²⁴` m (`16,777,216` m) offset agrees with the origin walk, neither
        // sticking to trailing walls nor catching on perpendicular floors or ceilings where `EPS`
        // is below half an ulp (`1 ulp = 3.73e-9` m). Control: sweeping the full box depth from
        // `0.5 * EPS` ahead hits the trailing wall cell at `t = 0`.
        use cav_core::voxel::world::{BRICK_SIDE, Brick, ChunkKey, WorldGrid};
        let s = settings();
        let half_w = 0.5 * s.width;
        let west_wall = solid([-1.0, -4.0, 0.0], [0.0, 4.0, 5.0]);
        let east_wall = solid([3.0, -4.0, 0.0], [4.0, 4.0, 5.0]);
        let ceiling = solid([-4.0, -4.0, 3.0], [4.0, 4.0, 4.0]);
        let floor = solid([-4.0, -4.0, -1.0], [4.0, 4.0, 0.0]);
        let boxes = [floor, west_wall, east_wall, ceiling];
        let world = Cells::of(&boxes);

        // Resting overlap of `0.8 * EPS` (`> 0.5 * EPS`, `<= EPS`) against `west_wall` (`x = 0`).
        let mut resting = standing([half_w - 0.8 * EPS, 0.0, 0.0]);
        assert!(!resting.inside(&world, &s), "within EPS is touching, not inside");
        resting.step(DT, &Wish { along: [s.speed, 0.0], ..Wish::default() }, &world, &s, ENV);
        assert!(resting.feet[0] > half_w + 1.0e-3, "walked away on the first step: {resting:?}");

        // Control: a full-box sweep starting `0.5 * EPS` ahead hits `west_wall` at `t = 0`.
        let b = standing([half_w - 0.8 * EPS, 0.0, 0.0]).bounds(&s);
        let full_half = [0, 1, 2].map(|a| 0.5 * (b.max[a] - b.min[a]) - if a == 0 { 0.0 } else { EPS });
        let full_origin = Vec3::new(0.5 * (b.min[0] + b.max[0]) + 0.5 * EPS, 0.0, 0.9);
        let pinned = world.0.sweep(full_origin, Vec3::X, full_half, 0.1).hit;
        assert_eq!(pinned.map(|h| h.t), Some(0.0), "control: full-box sweep hits trailing wall at t = 0");

        // At `2²⁴` m (`16,777,216` m) on every axis: walk into west wall, walk away to east wall,
        // and fly up into the ceiling while sliding east.
        let shift = 16_777_216.0_f64;
        let side = i64::from(BRICK_SIDE);
        let mut far_bricks: std::collections::HashMap<ChunkKey, Brick> = std::collections::HashMap::new();
        for bx in &boxes {
            let lo = bx.bounds.min.map(|v| (v / VOXEL).round() as i64);
            let hi = bx.bounds.max.map(|v| (v / VOXEL).round() as i64);
            for z in lo[2]..hi[2] {
                for y in lo[1]..hi[1] {
                    for x in lo[0]..hi[0] {
                        let key = ChunkKey::new(x.div_euclid(side), y.div_euclid(side), z.div_euclid(side));
                        far_bricks.entry(key).or_insert_with(|| Brick::empty(0, key)).set([
                            x.rem_euclid(side) as u32,
                            y.rem_euclid(side) as u32,
                            z.rem_euclid(side) as u32,
                        ]);
                    }
                }
            }
        }
        let far_grid = WorldGrid { origin: Vec3::from_array([shift; 3]), pitch: VOXEL, supersample: 1 };
        let far_world = Cells(ray::Occupancy::new(far_grid, far_bricks.into_values()));

        let mut near_w = standing([1.0, 0.0, 0.0]);
        let mut far_w = standing([shift + 1.0, shift, shift]);
        for (wish, secs) in [
            (Wish { along: [-s.speed, 0.0], ..Wish::default() }, 1.0),
            (Wish { along: [s.speed, 0.5], ..Wish::default() }, 1.5),
        ] {
            run(&mut near_w, &world, wish, secs, DT);
            run(&mut far_w, &far_world, wish, secs, DT);
            for a in 0..3 {
                assert!(
                    ((far_w.feet[a] - shift) - near_w.feet[a]).abs() < 1e-6,
                    "axis {a}: far {:?} vs near {:?}",
                    far_w.feet,
                    near_w.feet
                );
            }
        }
        // Flying up into the ceiling at `shift + 3.0` while sliding north must not snag on the
        // ceiling face once `b.max[2] == shift + 3.0`.
        let mut flyer = Walker { feet: [shift + 1.0, shift, shift + 1.0], ..Walker::default() };
        run(&mut flyer, &far_world, Wish { up: 4.0, along: [0.0, 2.0], ..Wish::default() }, 1.5, DT);
        assert!(((flyer.bounds(&s).max[2] - shift) - 3.0).abs() < 1e-6, "{flyer:?}");
        assert!((flyer.feet[1] - shift) > 2.0, "slid along the ceiling at 2^24 m: {flyer:?}");
    }

    #[test]
    fn dense_fine_pitch_sweeps_and_mixed_solids_and_voxels_hold() {
        // Blocking 1 (`walk.rs`) & Non-blocking 2: (1) when a single `sweep` exceeds
        // `MAX_SWEEP_CELLS` (`stopped == true`, `hit == None`), `Near::clip_voxels` subdivides the
        // reach and lands on the floor instead of passing through it; (2) when `solids` and
        // `voxels` coexist at different pitches, `Near::clip` takes the nearer stop and breaks a
        // tie in favour of the larger voxel height.
        use cav_core::voxel::world::{Brick, ChunkKey, WorldGrid};
        let s = settings();

        // 5 mm pitch solid floor `z = -1.60..0.0` (`[0..0.64, 0..0.64, -1.60..0.0]` = 4 × 4 × 10
        // full bricks = 5,242,880 > MAX_SWEEP_CELLS cells): a 2.0 m downward sweep from `z = 0.4`
        // saturates `MAX_SWEEP_CELLS` in one call, so subdivision must catch `z = 0.0`.
        let pitch = 0.005;
        let grid = WorldGrid { origin: Vec3::new(-0.32, -0.32, 0.0), pitch, supersample: 1 };
        let mut bricks = Vec::new();
        for kz in -10..0 {
            for ky in 0..4 {
                for kx in 0..4 {
                    let key = ChunkKey::new(kx, ky, kz);
                    bricks.push(Brick {
                        level: 0,
                        key,
                        bits: vec![u32::MAX; Brick::WORDS],
                        mask: u64::MAX,
                        materials: [1; 64],
                        cells: cav_core::voxel::world::ChunkCells::empty(key),
                    });
                }
            }
        }
        let dense = Cells(ray::Occupancy::new(grid, bricks));
        // Confirm a raw 2.0 m sweep genuinely hits `MAX_SWEEP_CELLS` (`stopped == true`, `hit == None`).
        let raw = dense.0.sweep(
            Vec3::new(0.0, 0.0, 0.4),
            Vec3::new(0.0, 0.0, -1.0),
            [0.3 - EPS, 0.3 - EPS, 0.0],
            2.0,
        );
        assert!(raw.stopped && raw.hit.is_none(), "precondition: single sweep saturates cap: {raw:?}");

        let mut falling = Walker {
            feet: [0.0, 0.0, 0.4],
            velocity: [0.0, 0.0, -50.0],
            flying: false,
            on_ground: false,
            stood_on: 0.0,
            noclip: false,
        };
        falling.step(0.04, &Wish::default(), &dense, &s, ENV);
        assert!(
            falling.on_ground && falling.feet[2].abs() < 1e-9 && falling.stood_on == pitch,
            "landed on z = 0 instead of passing through on Cast::stopped: {falling:?}"
        );

        // Mixed `solids` + `voxels`: a 0.5 m step at `x = 2.0` shared at the exact same face by a
        // 0.25 m voxel block (2 voxels tall alone: unclimbed) and a 0.5 m `Solid` (1 voxel tall:
        // climbed via `Near::clip`'s tie-break `voxel.max(pitch)`), followed by a voxel wall at
        // `x = 4.0`. Control: without the `Solid`, the 0.5 m voxel ledge is not climbed.
        struct Mixed {
            solids: Vec<Solid>,
            voxels: ray::Occupancy,
        }
        impl Occupancy for Mixed {
            fn solids(&self, region: &Aabb, out: &mut Vec<Solid>) {
                out.extend(self.solids.iter().filter(|s| s.bounds.grown([EPS; 3]).overlaps(region)));
            }
            fn voxels(&self, _region: &Aabb) -> Option<ray::Occupancy> {
                Some(self.voxels.clone())
            }
        }
        let ledge_vox = solid([2.0, -4.0, 0.0], [5.0, 4.0, 0.5]);
        let wall_vox = solid([4.0, -4.0, 0.0], [5.0, 4.0, 3.0]);
        let vox_only = Cells::of(&[small_floor(), ledge_vox, wall_vox]);
        let mixed = Mixed {
            solids: vec![Solid { bounds: Aabb { min: [2.0, -4.0, 0.0], max: [3.5, 4.0, 0.5] }, voxel: 0.5 }],
            voxels: vox_only.0.clone(),
        };
        let east = Wish { along: [s.speed, 0.0], ..Wish::default() };
        let mut on_mixed = standing([0.0, 0.0, 0.0]);
        run(&mut on_mixed, &mixed, east, 2.0, DT);
        assert!(
            (on_mixed.feet[2] - 0.5).abs() < 1e-9 && (4.0 - on_mixed.bounds(&s).max[0]).abs() < 1e-3,
            "climbed the tied 0.5 m step and stopped at the voxel wall: {on_mixed:?}"
        );
        let mut on_vox_only = standing([0.0, 0.0, 0.0]);
        run(&mut on_vox_only, &vox_only, east, 2.0, DT);
        assert!(
            on_vox_only.feet[2].abs() < 1e-9 && (2.0 - on_vox_only.bounds(&s).max[0]).abs() < 1e-3,
            "control: 0.5 m of 0.25 m voxels alone is 2 voxels tall and not climbed: {on_vox_only:?}"
        );
    }

    #[test]
    fn footstep_cadence_stride_invariance_left_right_and_landing_thresholds() {
        let s = settings();
        let world = Blocks(vec![floor()]);
        let forward = [1.0, 0.0];

        // 1. Stationary grounded walker emits zero footsteps.
        let mut tracker = FootstepTracker::new();
        let mut walker = standing([0.0, 0.0, 0.0]);
        let mut events = Vec::new();
        for _ in 0..60 {
            let prev_feet = walker.feet;
            let landing_vz = walker.step_tracked(DT, &Wish::default(), &world, &s, ENV);
            tracker.advance(
                FootstepStep { prev_feet, landing_vz, dt: DT, sprinting: false, forward_xy: forward },
                &walker,
                |_| (FootstepSurface::Stone, 0.0),
                &mut events,
            );
            assert!(events.is_empty(), "stationary walker must emit zero steps");
        }

        // 2. Walking vs sprinting stride-distance invariance & left/right ±0.14 m alternation.
        let mut walk_events = Vec::new();
        let mut walk_tracker = FootstepTracker::new();
        let mut walk_w = standing([0.0, 0.0, 0.0]);
        let walk_wish = Wish { along: [s.speed, 0.0], ..Wish::default() };
        for _ in 0..180 {
            let prev_feet = walk_w.feet;
            let landing_vz = walk_w.step_tracked(DT, &walk_wish, &world, &s, ENV);
            walk_tracker.advance(
                FootstepStep { prev_feet, landing_vz, dt: DT, sprinting: false, forward_xy: forward },
                &walk_w,
                |_| (FootstepSurface::Wood, 0.25),
                &mut events,
            );
            walk_events.extend_from_slice(&events);
        }
        let walk_dist = walk_w.feet[0];
        let expected_walk = (walk_dist / WALK_STRIDE_LENGTH_M).floor() as usize;
        assert!(
            walk_events.len().abs_diff(expected_walk) <= 1 && walk_events.len() >= 10,
            "walk steps {} vs expected ~{expected_walk} over {walk_dist} m",
            walk_events.len()
        );
        for (i, ev) in walk_events.iter().enumerate() {
            let expect_left = i % 2 == 0;
            assert_eq!(ev.is_left, expect_left, "step {i} must alternate left/right");
            assert!(!ev.is_landing);
            assert_eq!(ev.surface, FootstepSurface::Wood);
            assert!((ev.wetness - 0.25).abs() < 1e-6);
            // Walking along +X => right = [0, -1], so left foot has y = +0.14, right foot y = -0.14.
            let expected_y = if expect_left { FOOT_LATERAL_OFFSET_M } else { -FOOT_LATERAL_OFFSET_M };
            assert!(
                (ev.position_m[1] - expected_y).abs() < 1e-9,
                "foot lateral offset y={}",
                ev.position_m[1]
            );
        }

        // Sprinting: larger stride (1.05 m vs 0.72 m) -> fewer steps per metre over same distance!
        let mut sprint_events = Vec::new();
        let mut sprint_tracker = FootstepTracker::new();
        let mut sprint_w = standing([0.0, 0.0, 0.0]);
        let sprint_wish = Wish { along: [s.speed * s.sprint, 0.0], ..Wish::default() };
        while sprint_w.feet[0] < walk_dist {
            let prev_feet = sprint_w.feet;
            let landing_vz = sprint_w.step_tracked(DT, &sprint_wish, &world, &s, ENV);
            sprint_tracker.advance(
                FootstepStep { prev_feet, landing_vz, dt: DT, sprinting: true, forward_xy: forward },
                &sprint_w,
                |_| (FootstepSurface::Stone, 0.0),
                &mut events,
            );
            sprint_events.extend_from_slice(&events);
        }
        let expected_sprint = (sprint_w.feet[0] / SPRINT_STRIDE_LENGTH_M).floor() as usize;
        assert!(
            sprint_events.len().abs_diff(expected_sprint) <= 1,
            "sprint steps {} vs expected ~{expected_sprint}",
            sprint_events.len()
        );
        assert!(
            sprint_events.len() < walk_events.len(),
            "same distance must take fewer sprinting steps ({}) than walking ({})",
            sprint_events.len(),
            walk_events.len()
        );

        // 3. Landing threshold: micro-drop < 0.5 m/s stays silent; jump landing >= 0.5 m/s fires once.
        let mut tiny_drop =
            Walker { feet: [0.0, 0.0, 0.005], flying: false, on_ground: false, ..Walker::default() };
        let mut drop_tracker = FootstepTracker::new();
        let mut tiny_landed = Vec::new();
        for _ in 0..20 {
            let prev_feet = tiny_drop.feet;
            let landing_vz = tiny_drop.step_tracked(DT, &Wish::default(), &world, &s, ENV);
            drop_tracker.advance(
                FootstepStep { prev_feet, landing_vz, dt: DT, sprinting: false, forward_xy: forward },
                &tiny_drop,
                |_| (FootstepSurface::Stone, 0.0),
                &mut events,
            );
            tiny_landed.extend_from_slice(&events);
        }
        assert!(tiny_drop.on_ground && tiny_landed.is_empty(), "micro-jitter < 0.5 m/s must stay silent");

        let mut jumper = standing([0.0, 0.0, 0.0]);
        let mut jump_tracker = FootstepTracker::new();
        let mut jump_events = Vec::new();
        let prev_feet = jumper.feet;
        let landing_vz = jumper.step_tracked(DT, &Wish { jump: true, ..Wish::default() }, &world, &s, ENV);
        jump_tracker.advance(
            FootstepStep { prev_feet, landing_vz, dt: DT, sprinting: false, forward_xy: forward },
            &jumper,
            |_| (FootstepSurface::GravelDirt, 0.0),
            &mut events,
        );
        jump_events.extend_from_slice(&events);
        for _ in 0..120 {
            let prev_feet = jumper.feet;
            let landing_vz = jumper.step_tracked(DT, &Wish::default(), &world, &s, ENV);
            jump_tracker.advance(
                FootstepStep { prev_feet, landing_vz, dt: DT, sprinting: false, forward_xy: forward },
                &jumper,
                |_| (FootstepSurface::GravelDirt, 0.0),
                &mut events,
            );
            jump_events.extend_from_slice(&events);
        }
        assert_eq!(jump_events.len(), 1, "single jump must produce one landing thud");
        assert!(jump_events[0].is_landing && jump_events[0].impact_speed_mps > 3.0);

        // 4. Flying and noclip emit zero footsteps even while moving fast.
        for (flying, noclip) in [(true, false), (false, true)] {
            let mut ghost = Walker { feet: [0.0, 0.0, 2.0], flying, noclip, ..Walker::default() };
            let mut g_tracker = FootstepTracker::new();
            for _ in 0..60 {
                let prev_feet = ghost.feet;
                let landing_vz = ghost.step_tracked(DT, &walk_wish, &world, &s, ENV);
                g_tracker.advance(
                    FootstepStep { prev_feet, landing_vz, dt: DT, sprinting: false, forward_xy: forward },
                    &ghost,
                    |_| (FootstepSurface::Stone, 0.0),
                    &mut events,
                );
                assert!(events.is_empty(), "flying={flying}/noclip={noclip} must emit zero footsteps");
            }
        }
    }
}
