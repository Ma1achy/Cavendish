//! The rigid world of the analytic colliders (TASK-S7-01): bodies in flight into contact, the
//! time of impact, restitution and Coulomb friction, and the soft step for what rests, slides and
//! stacks (`docs/slices/S7.md` §2, "The body and its states").
//!
//! **How a frame goes.** The clock is a frame of 2⁻ᶠ s cut into substeps of `h` (powers of two, so
//! `t = n·h` is exact). A body in **flight** is never stepped: its centre is
//! `x₀ + v₀τ + ½gτ²`, evaluated at the instant asked ([`closed_flight`](super::body)), the same bits as
//! S29's live body. Before each chunk of the frame the earliest **time of impact** of any flight
//! body with anything is found by conservative advancement on the closed form (the separation
//! bound by the relative speed), and the chunk is cut there. At the cut the bodies are exactly
//! where the closed form says; an **impact pass** then solves the velocity-level problem of the
//! touching pairs at that instant (Coulomb friction clamped by `μ λₙ`, the approach driven to zero,
//! then Poisson's restitution: `e` times the compression impulse again along the normal, for the
//! rows that approached faster than the threshold `2|g|h`), and every body it
//! touched either leaves in a new flight segment or goes into **contact**.
//!
//! A body in contact is stepped in substeps by the soft step ([`solver`](super::solver)): gravity, warm start,
//! one soft Gauss–Seidel sweep, positions (rotation by S29's closed form or its Yoshida–Cayley
//! splitting), relax sweeps with no bias until the impulses stop changing (at most 32), then
//! restitution at velocity level above the threshold: **Newton's** (the normal speed lifted to
//! `−e vₙ`), unlike the impact pass's Poisson, because a contact already at rest has no
//! compression impulse to scale, and it is only for a contact body meeting a fixed one or another
//! contact body inside a substep. A
//! contact body whose contacts are all gone, or all separating faster than the threshold, returns
//! to flight with its present state. Contacts are regenerated each substep (the colliders are
//! closed forms) and impulses are warm started by feature id, kept per second so a short substep
//! at a cut warms with the right size.
//!
//! **Not here.** Islands and sleeping (TASK-S7-10: a body at rest stays in contact and is stepped),
//! voxel colliders (TASK-S7-02), the exact island solve (TASK-S7-11) and tracks (TASK-S7-12). The
//! broad phase is a bounding-sphere test over all pairs, right for the tens of bodies the analytic
//! path is the oracle of.
//!
//! Frames and units as [`body`]. No platform maths, no `mul_add`; no hash map is ever iterated.

use std::collections::BTreeMap;

use cav_core::Vec3;

use super::analytic::{ContactPoint, Manifold, collide};
use super::body::{Kind, RigidBody, Segment, Shape, State, closed_flight};
use super::solver::{
    PositionBias, Row, Sweep, apply, make_rows, prepare, refresh, relative_velocity, soft, solve_friction,
    solve_normal, solve_restitution,
};
use super::spec::{Tier, pair_friction, pair_restitution};

/// A pair is "touching" for an impact when its separation is at most this, metres. Time-of-impact
/// cuts leave the pair within 1e-12 m, a body at rest sits at a few micrometres of overlap.
const TOUCH: f64 = 1.0e-9;
/// The time of impact is found when the separation falls to this, metres.
const TOI_TOLERANCE: f64 = 1.0e-13;
/// The most conservative-advancement steps a pair takes before the search calls it a hit.
const TOI_ITERATIONS: usize = 400;
/// A relax stops when no impulse changed by more than this fraction of the largest.
const RELAX_CONVERGED: f64 = 1.0e-10;
/// The most impact cuts in one frame; past it the frame is stepped through (and counted).
const MAX_CUTS_PER_FRAME: usize = 512;
/// The most sweeps of an impact pass.
const IMPACT_SWEEPS: usize = 400;
/// An impact pass stops when no impulse component changes by more than this fraction of the
/// largest impulse of the pass.
const IMPACT_CONVERGED: f64 = 4.0e-15;
/// The restitution threshold never falls below this approach speed, m s⁻¹: in zero gravity a
/// contact closing slower than a micrometre a second does not bounce.
const THRESHOLD_FLOOR: f64 = 1.0e-6;
/// The most bodies a world holds (the brief's `MAX_CONTACT_BODIES`).
pub const MAX_BODIES: usize = super::spec::MAX_CONTACT_BODIES;

/// How the world is stepped: the clock, gravity and the soft step's numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// The frame is 2⁻`frame_log2` seconds.
    pub frame_log2: u32,
    /// Substeps in a frame (a power of two).
    pub substeps: u32,
    /// Gravity, m s⁻², world frame (down is −z at the site's g).
    pub gravity: Vec3,
    /// The contact margin, metres: a body this close to another is in contact, and a pair this
    /// close is presented to the solver (a speculative contact when apart).
    pub margin: f64,
    /// The contact stiffness as a fraction of the substep rate (0.25).
    pub stiffness: f64,
    /// The contact's damping ratio (10).
    pub damping_ratio: f64,
    /// The fastest the bias pushes bodies out of overlap, m s⁻¹ (3).
    pub push_out: f64,
    /// Cut frames at the time of impact; off, the control that lets a fast body tunnel (F5).
    pub toi: bool,
    /// The relax sweep after the positions move (on); off, the control.
    pub relax: bool,
    /// The most relax sweeps a substep runs: they stop earlier when no impulse changes by more
    /// than a part in 10¹⁰ of the largest (a settled contact stops after a few). One sweep leaves
    /// a box at 99 % of its friction angle creeping at 1 mm in 3 s; sixteen hold it to 1e-19
    /// m s⁻¹.
    pub relax_sweeps: u32,
    /// What the bias is (soft by default; Baumgarte is Q1's control).
    pub bias: PositionBias,
}

impl Params {
    /// The parameters of a tier under `gravity` (m s⁻², world frame), with the brief's contact
    /// numbers: stiffness a quarter of the substep rate, damping ratio 10, push-out 3 m s⁻¹, a
    /// margin of 2⁻¹⁰ m.
    #[must_use]
    pub fn from_tier(tier: Tier, gravity: [f64; 3]) -> Self {
        Self {
            frame_log2: tier.frame_log2(),
            substeps: tier.substeps(),
            gravity: Vec3::from_array(gravity),
            margin: 1.0 / 1024.0,
            stiffness: 0.25,
            damping_ratio: 10.0,
            push_out: 3.0,
            toi: true,
            relax: true,
            relax_sweeps: 32,
            bias: PositionBias::Soft,
        }
    }

    /// The frame, seconds: exactly 2⁻ⁿ.
    #[must_use]
    pub fn frame(&self) -> f64 {
        1.0 / f64::from(1_u32 << self.frame_log2)
    }

    /// The substep `h`, seconds.
    #[must_use]
    pub fn substep(&self) -> f64 {
        self.frame() / f64::from(self.substeps)
    }

    /// The restitution threshold and the speed above which a contact leaves: `2|g|h`, never under
    /// a micrometre a second.
    #[must_use]
    pub fn threshold(&self) -> f64 {
        (2.0 * self.gravity.length() * self.substep()).max(THRESHOLD_FLOOR)
    }
}

/// An impact the world resolved at its instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    /// Seconds on the world's clock.
    pub t: f64,
    /// The bodies (the first is the lower index).
    pub a: usize,
    /// The second body.
    pub b: usize,
    /// The fastest approach along the normal before, m s⁻¹.
    pub speed_in: f64,
    /// The fastest separation along the normal after, m s⁻¹.
    pub speed_out: f64,
    /// The sum of the normal impulses, N s.
    pub impulse: f64,
}

/// A sliding contact that comes to rest, found by cutting the substep at the instant (the last step
/// split, `docs/research/rigid-bodies.md` B5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stick {
    /// Seconds on the world's clock.
    pub t: f64,
    /// The bodies (the first is the lower index).
    pub a: usize,
    /// The second body.
    pub b: usize,
}

/// What the world has counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Frames stepped.
    pub frames: u64,
    /// Chunks cut at an impact.
    pub cuts: u64,
    /// Soft substeps run.
    pub substeps: u64,
    /// Relax sweeps run.
    pub relax_sweeps: u64,
    /// Frames in which the cut limit was reached.
    pub cut_limits: u64,
}

/// What a contact point carried last substep, per second.
#[derive(Clone, Copy, Debug)]
struct Cached {
    n: f64,
    t: [f64; 2],
}

struct Pair {
    a: usize,
    b: usize,
    manifold: Manifold,
    friction: f64,
    restitution: f64,
}

/// A world of rigid bodies with analytic colliders.
#[derive(Clone, Debug)]
pub struct World {
    /// The bodies, in the order they were added: that is each one's id.
    pub bodies: Vec<RigidBody>,
    params: Params,
    t: f64,
    frame: u64,
    cache: BTreeMap<(u32, u32, u32), Cached>,
    events: Vec<Impact>,
    sticks: Vec<Stick>,
    stats: Stats,
}

impl World {
    /// An empty world at t = 0.
    ///
    /// # Panics
    /// When the substep count is not a power of two from 1 to 64 or the frame is not 2⁻² to 2⁻¹² s.
    #[must_use]
    pub fn new(params: Params) -> Self {
        assert!(
            params.substeps.is_power_of_two() && params.substeps <= 64,
            "the substeps of a frame are a power of two from 1 to 64"
        );
        assert!((2..=12).contains(&params.frame_log2), "the frame is 2^-2 to 2^-12 s");
        Self {
            bodies: Vec::new(),
            params,
            t: 0.0,
            frame: 0,
            cache: BTreeMap::new(),
            events: Vec::new(),
            sticks: Vec::new(),
            stats: Stats::default(),
        }
    }

    /// The parameters.
    #[must_use]
    pub const fn params(&self) -> &Params {
        &self.params
    }

    /// The clock, seconds.
    #[must_use]
    pub const fn time(&self) -> f64 {
        self.t
    }

    /// What has been counted.
    #[must_use]
    pub const fn stats(&self) -> Stats {
        self.stats
    }

    /// Changes gravity (m s⁻², world frame) from now on: the dynamics' test device (a tilted
    /// gravity gives an incline without tilting the floor). Flight segments restart from the
    /// present state, so nothing jumps.
    pub fn set_gravity(&mut self, gravity: Vec3) {
        self.params.gravity = gravity;
        for i in 0..self.bodies.len() {
            if self.bodies[i].is_flight() {
                self.release(i);
            }
        }
    }

    /// The impacts resolved so far, in time order.
    #[must_use]
    pub fn impacts(&self) -> &[Impact] {
        &self.events
    }

    /// The instants at which a sliding contact came to rest, in time order.
    #[must_use]
    pub fn sticks(&self) -> &[Stick] {
        &self.sticks
    }

    /// Adds a body (in flight, from its present state, at the clock's instant) and returns its id.
    ///
    /// # Panics
    /// Past [`MAX_BODIES`]; or for a dynamic body whose mass or principal moments are not finite
    /// and positive, or whose position or velocity is not finite (a scene's spec refuses these in
    /// words before a world is built: this is for the callers that build one directly).
    pub fn add(&mut self, mut body: RigidBody) -> usize {
        assert!(self.bodies.len() < MAX_BODIES, "a world holds at most {MAX_BODIES} bodies");
        if body.kind == Kind::Dynamic {
            let positive = |x: f64| x.is_finite() && x > 0.0;
            assert!(
                positive(body.mass) && body.inertia.iter().all(|&i| positive(i)),
                "a dynamic body needs a finite, positive mass and principal moments"
            );
            assert!(
                [body.x, body.v, body.w]
                    .iter()
                    .all(|v| v.x.is_finite() && v.y.is_finite() && v.z.is_finite()),
                "a dynamic body needs a finite position and velocity"
            );
        }
        if body.kind == Kind::Dynamic {
            body.state = State::Flight(Segment { t0: self.t, x0: body.x, v0: body.v });
        }
        self.bodies.push(body);
        self.bodies.len() - 1
    }

    /// Steps one frame.
    pub fn step_frame(&mut self) {
        let frame = self.params.frame();
        let end = (self.frame + 1) as f64 * frame;
        let h = self.params.substep();
        let mut cuts = 0;
        // Pairs already cut at their stop this frame: a pile's contacts stick and slip again at
        // once, and cutting at each would never end; the rest of the frame takes the substeps.
        let mut stopped: Vec<(usize, usize)> = Vec::new();
        while self.t < end {
            let remaining = end - self.t;
            let any_contact = self.bodies.iter().any(RigidBody::is_contact);
            let mut dt = if any_contact { remaining.min(h) } else { remaining };
            let mut cut = false;
            if self.params.toi {
                if cuts < MAX_CUTS_PER_FRAME {
                    if let Some(tau) = self.first_impact(dt) {
                        if tau < dt {
                            dt = tau;
                        }
                        cut = true;
                    }
                } else {
                    self.stats.cut_limits += 1;
                }
            }
            let mut stop = None;
            let stopping = if any_contact && cuts < MAX_CUTS_PER_FRAME {
                self.first_stop(dt, &stopped).filter(|&(tau, ..)| tau < dt)
            } else {
                None
            };
            if let Some((tau, a, b)) = stopping {
                dt = tau;
                cut = false;
                stop = Some((a, b));
            }
            let t_new = if dt >= remaining { end } else { self.t + dt };
            self.advance(dt, t_new);
            self.t = t_new;
            if let Some((a, b)) = stop {
                cuts += 1;
                self.sticks.push(Stick { t: self.t, a, b });
                stopped.push((a, b));
            }
            if cut {
                cuts += 1;
                self.stats.cuts += 1;
                self.impact_pass();
            }
        }
        self.t = end;
        self.frame += 1;
        self.stats.frames += 1;
    }

    /// Steps whole frames until the clock reaches `t` seconds (to the next frame at or past it).
    pub fn run_until(&mut self, t: f64) {
        while self.t < t {
            self.step_frame();
        }
    }

    /// The total linear momentum, kg m s⁻¹.
    #[must_use]
    pub fn momentum(&self) -> Vec3 {
        self.dynamic().fold(Vec3::ZERO, |s, b| s + b.momentum())
    }

    /// The total angular momentum about the origin, kg m² s⁻¹.
    #[must_use]
    pub fn angular_momentum(&self) -> Vec3 {
        self.dynamic().fold(Vec3::ZERO, |s, b| s + b.angular_momentum())
    }

    /// The total kinetic energy, J.
    #[must_use]
    pub fn kinetic_energy(&self) -> f64 {
        self.dynamic().map(RigidBody::kinetic_energy).sum()
    }

    /// The total potential energy in the dynamics' gravity, `−m g · x`, J.
    #[must_use]
    pub fn potential_energy(&self) -> f64 {
        self.dynamic().map(|b| -b.mass * self.params.gravity.dot(b.x)).sum()
    }

    fn dynamic(&self) -> impl Iterator<Item = &RigidBody> {
        self.bodies.iter().filter(|b| b.kind == Kind::Dynamic)
    }

    // ---- the time of impact -------------------------------------------------------------------

    /// The earliest time `τ ∈ [0, dt]` from now at which a flight body meets anything, if any.
    fn first_impact(&self, dt: f64) -> Option<f64> {
        let mut best: Option<f64> = None;
        for i in 0..self.bodies.len() {
            if !self.bodies[i].is_flight() {
                continue;
            }
            for j in 0..self.bodies.len() {
                if j == i || (j < i && self.bodies[j].is_flight()) {
                    continue;
                }
                let limit = best.map_or(dt, |b: f64| b.min(dt));
                if let Some(tau) = self.pair_impact(i, j, limit) {
                    best = Some(best.map_or(tau, |b| b.min(tau)));
                }
            }
        }
        best
    }

    /// A copy of body `i` moved `tau` seconds on: flight in closed form, contact bodies at their
    /// present velocity, static ones where they are.
    fn at(&self, i: usize, tau: f64) -> RigidBody {
        let b = &self.bodies[i];
        let mut c = b.clone();
        match b.state {
            State::Flight(seg) if b.kind == Kind::Dynamic => {
                let (x, v) = closed_flight(seg.x0, seg.v0, self.params.gravity, self.t + tau - seg.t0);
                c.x = x;
                c.v = v;
                let (q, w) = b.turned_after(tau, self.params.substep());
                c.q = q;
                c.w = w;
            }
            State::Contact if b.kind == Kind::Dynamic => c.x = b.x + b.v * tau,
            _ => {}
        }
        c
    }

    fn acceleration(&self, i: usize) -> Vec3 {
        if self.bodies[i].is_flight() { self.params.gravity } else { Vec3::ZERO }
    }

    /// Conservative advancement of flight body `i` against `j` over `[0, dt]`.
    fn pair_impact(&self, i: usize, j: usize, dt: f64) -> Option<f64> {
        let (a, b) = (&self.bodies[i], &self.bodies[j]);
        if b.kind == Kind::Static && !matches!(b.shape, Shape::Plane { .. }) && a.kind == Kind::Static {
            return None;
        }
        let rel_acc = (self.acceleration(j) - self.acceleration(i)).length();
        let rel_speed = (b.v - a.v).length() + rel_acc * dt;
        let spin = |x: &RigidBody| {
            if matches!(x.shape, Shape::Cuboid { .. }) { x.spin_bound() * x.shape.bound() } else { 0.0 }
        };
        let bound = rel_speed + spin(a) + spin(b);
        // A quick reject: the bodies' bounding spheres cannot meet in the window.
        let far = match (a.shape, b.shape) {
            (_, Shape::Plane { normal, offset }) => normal.dot(a.x) - offset - a.shape.bound(),
            (Shape::Plane { normal, offset }, _) => normal.dot(b.x) - offset - b.shape.bound(),
            _ => (b.x - a.x).length() - a.shape.bound() - b.shape.bound(),
        };
        if far > bound * dt + self.params.margin {
            return None;
        }
        let mut tau = 0.0;
        for _ in 0..TOI_ITERATIONS {
            let (pa, pb) = (self.at(i, tau), self.at(j, tau));
            let m = collide(&pa, &pb, f64::MAX)?;
            if m.gap <= TOI_TOLERANCE {
                return if closing(&pa, &pb, &m, self.acceleration(j) - self.acceleration(i)) {
                    Some(tau)
                } else {
                    None
                };
            }
            if bound <= 0.0 {
                return None;
            }
            tau += m.gap / bound;
            if tau > dt {
                return None;
            }
        }
        Some(tau.min(dt))
    }

    /// The earliest instant within `dt` at which a sliding contact (one whose friction held at its
    /// limit last substep) comes to rest, with its bodies: the substep is cut there so the stop is
    /// at its instant and not the step's end. The prediction takes the friction at its limit and
    /// the bodies' gravity as constant over the rest of the substep.
    fn first_stop(&self, dt: f64, done: &[(usize, usize)]) -> Option<(f64, usize, usize)> {
        let margin = self.params.margin;
        let is_contact = |s: &State| matches!(s, State::Contact);
        let pairs = self.pairs(
            |_, _| margin,
            |a, b| is_contact(&self.bodies[a].state) || is_contact(&self.bodies[b].state),
        );
        let iinv = self.inverse_inertias();
        let moved = |i: usize| self.bodies[i].kind == Kind::Static || is_contact(&self.bodies[i].state);
        let mut best: Option<(f64, usize, usize)> = None;
        for pair in &pairs {
            if !(moved(pair.a) && moved(pair.b)) || done.contains(&(pair.a, pair.b)) {
                continue;
            }
            let rows = make_rows(
                &self.bodies,
                pair.a,
                pair.b,
                pair.manifold.normal,
                &pair.manifold.points,
                pair.friction,
                pair.restitution,
            );
            let gravity = |i: usize| {
                if self.bodies[i].kind == Kind::Dynamic { self.params.gravity } else { Vec3::ZERO }
            };
            let mut sliding = Vec::new();
            let mut total = 0.0;
            for mut row in rows {
                let Some(c) = self.cache.get(&(row.a as u32, row.b as u32, row.id)) else { continue };
                let limit = row.friction * c.n;
                let held = (c.t[0] * c.t[0] + c.t[1] * c.t[1]).sqrt();
                if c.n <= 0.0 || held < 0.999 * limit {
                    continue;
                }
                prepare(&mut row, &self.bodies, &iinv);
                total += limit;
                sliding.push((row, limit));
            }
            let Some((first, first_limit)) = sliding.first() else { continue };
            let (speed, dir, net);
            let along_of = |d: Vec3| (gravity(first.b) - gravity(first.a)).dot(d);
            if sliding.len() == 1 {
                let dv = relative_velocity(first, &self.bodies);
                let vt = dv - first.normal * dv.dot(first.normal);
                speed = vt.length();
                if speed <= 1.0e-9 {
                    continue;
                }
                dir = vt * (1.0 / speed);
                let (c1, c2) = (dir.dot(first.t1), dir.dot(first.t2));
                let kt =
                    first.t_k[0][0] * c1 * c1 + 2.0 * first.t_k[0][1] * c1 * c2 + first.t_k[1][1] * c2 * c2;
                net = first_limit * kt - along_of(dir);
            } else {
                // Several points: the body slides as a whole, its centre slowed by their sum.
                let (ba, bb) = (&self.bodies[pair.a], &self.bodies[pair.b]);
                let dv = bb.v - ba.v;
                let vt = dv - pair.manifold.normal * dv.dot(pair.manifold.normal);
                speed = vt.length();
                if speed <= 1.0e-9 {
                    continue;
                }
                dir = vt * (1.0 / speed);
                net = total * (ba.inv_mass() + bb.inv_mass()) - along_of(dir);
            }
            if net <= 0.0 {
                continue;
            }
            let tau = speed / net;
            if tau < dt && best.is_none_or(|(b, _, _)| tau < b) {
                best = Some((tau, pair.a, pair.b));
            }
        }
        best
    }

    // ---- advancing ------------------------------------------------------------------------------

    /// Advances every body by `dt` seconds to the instant `t_new`: the contact bodies by one soft
    /// substep, the flight bodies in closed form.
    fn advance(&mut self, dt: f64, t_new: f64) {
        if dt <= 0.0 {
            return;
        }
        if self.bodies.iter().any(RigidBody::is_contact) {
            self.soft_substep(dt);
        }
        let g = self.params.gravity;
        let h = self.params.substep();
        for b in &mut self.bodies {
            if let (State::Flight(seg), Kind::Dynamic) = (b.state, b.kind) {
                let (x, v) = closed_flight(seg.x0, seg.v0, g, t_new - seg.t0);
                b.x = x;
                b.v = v;
                b.turn(dt, h);
            }
        }
    }

    /// The pairs within `range`, with the filter `want(a, b)`; ordered by `(a, b)`.
    fn pairs(
        &self,
        range_of: impl Fn(&RigidBody, &RigidBody) -> f64,
        want: impl Fn(usize, usize) -> bool,
    ) -> Vec<Pair> {
        let mut out = Vec::new();
        for a in 0..self.bodies.len() {
            for b in (a + 1)..self.bodies.len() {
                let (ba, bb) = (&self.bodies[a], &self.bodies[b]);
                if (ba.kind == Kind::Static && bb.kind == Kind::Static) || !want(a, b) {
                    continue;
                }
                let range = range_of(ba, bb);
                let far = match (ba.shape, bb.shape) {
                    (_, Shape::Plane { normal, offset }) => normal.dot(ba.x) - offset - ba.shape.bound(),
                    (Shape::Plane { normal, offset }, _) => normal.dot(bb.x) - offset - bb.shape.bound(),
                    _ => (bb.x - ba.x).length() - ba.shape.bound() - bb.shape.bound(),
                };
                if far > range {
                    continue;
                }
                if let Some(manifold) = collide(ba, bb, range) {
                    out.push(Pair {
                        a,
                        b,
                        manifold,
                        friction: pair_friction(Some(ba.friction), Some(bb.friction)),
                        restitution: pair_restitution(Some(ba.restitution), Some(bb.restitution)),
                    });
                }
            }
        }
        out
    }

    fn inverse_inertias(&self) -> Vec<[[f64; 3]; 3]> {
        self.bodies.iter().map(RigidBody::inv_inertia_world).collect()
    }

    fn point_normal_speed(&self, pair: &Pair, p: &ContactPoint) -> f64 {
        let va = self.bodies[pair.a].point_velocity(p.pa);
        let vb = self.bodies[pair.b].point_velocity(p.pb);
        (vb - va).dot(pair.manifold.normal)
    }

    /// Which dynamic bodies are held in contact by `pairs`: some point within the margin that is
    /// not separating faster than the threshold.
    fn engaged(&self, pairs: &[Pair]) -> Vec<bool> {
        let leave = self.params.threshold();
        let mut held = vec![false; self.bodies.len()];
        for pair in pairs {
            for p in &pair.manifold.points {
                if p.sep <= self.params.margin && self.point_normal_speed(pair, p) <= leave {
                    held[pair.a] = true;
                    held[pair.b] = true;
                }
            }
        }
        held
    }

    /// Sends body `i` into flight from its present state at the clock's instant.
    fn release(&mut self, i: usize) {
        let b = &mut self.bodies[i];
        b.state = State::Flight(Segment { t0: self.t, x0: b.x, v0: b.v });
    }

    // ---- the impact pass ---------------------------------------------------------------------

    /// Newton's impact law at the instant of an impact: every touching pair, solved together at
    /// velocity level with restitution from the pre-impact approach speed, friction by Coulomb.
    fn impact_pass(&mut self) {
        let margin = self.params.margin;
        let pairs = self.pairs(|_, _| margin, |_, _| true);
        let threshold = self.params.threshold();
        let iinv = self.inverse_inertias();
        let mut rows: Vec<Row> = Vec::new();
        let mut owner: Vec<usize> = Vec::new();
        for (pi, pair) in pairs.iter().enumerate() {
            let touching: Vec<ContactPoint> =
                pair.manifold.points.iter().copied().filter(|p| p.sep <= TOUCH).collect();
            let made = make_rows(
                &self.bodies,
                pair.a,
                pair.b,
                pair.manifold.normal,
                &touching,
                pair.friction,
                pair.restitution,
            );
            owner.extend(std::iter::repeat_n(pi, made.len()));
            rows.extend(made);
        }
        if rows.is_empty() {
            return;
        }
        let mut bounce = Vec::with_capacity(rows.len());
        let mut speed_in = vec![0.0_f64; pairs.len()];
        for (row, &pi) in rows.iter_mut().zip(&owner) {
            prepare(row, &self.bodies, &iinv);
            row.vn_pre = relative_velocity(row, &self.bodies).dot(row.normal);
            bounce.push(row.vn_pre < -threshold && row.restitution > 0.0);
            speed_in[pi] = speed_in[pi].max(-row.vn_pre);
        }
        // Compression: every touching row driven to no approach, friction by Coulomb, swept
        // until the impulses stop changing.
        let mut biggest = 0.0_f64;
        for _ in 0..IMPACT_SWEEPS {
            let mut worst = 0.0_f64;
            for row in &mut rows {
                worst = worst.max(solve_friction(row, &mut self.bodies, &iinv));
                let vn = relative_velocity(row, &self.bodies).dot(row.normal);
                let new = (row.n_imp - row.n_mass * vn).max(0.0);
                let change = new - row.n_imp;
                row.n_imp = new;
                apply(row, &mut self.bodies, &iinv, row.normal * change);
                worst = worst.max(change.abs());
                biggest = biggest.max(new);
            }
            if worst <= IMPACT_CONVERGED * biggest {
                break;
            }
        }
        // Restitution, Poisson's: `e` times the normal impulse of the compression, again along
        // the normal alone. (Newton's law, a target speed `−e vₙ` at the point, gained 1 % of the
        // kinetic energy at e = 1 with friction and spin: it does not know what friction did.)
        for (row, &bounces) in rows.iter_mut().zip(&bounce) {
            if bounces {
                let extra = row.restitution * row.n_imp;
                row.n_imp += extra;
                apply(row, &mut self.bodies, &iinv, row.normal * extra);
            }
        }
        // Log the impacts that were approaches above the threshold.
        let mut speed_out = vec![f64::NEG_INFINITY; pairs.len()];
        let mut impulse = vec![0.0_f64; pairs.len()];
        for (row, &pi) in rows.iter().zip(&owner) {
            speed_out[pi] = speed_out[pi].max(relative_velocity(row, &self.bodies).dot(row.normal));
            impulse[pi] += row.n_imp;
        }
        for (pi, pair) in pairs.iter().enumerate() {
            if speed_in[pi] > threshold {
                self.events.push(Impact {
                    t: self.t,
                    a: pair.a,
                    b: pair.b,
                    speed_in: speed_in[pi],
                    speed_out: speed_out[pi],
                    impulse: impulse[pi],
                });
            }
        }
        // Who stays in contact and who leaves.
        let held = self.engaged(&pairs);
        let mut touched = vec![false; self.bodies.len()];
        for pair in &pairs {
            touched[pair.a] = true;
            touched[pair.b] = true;
        }
        for i in 0..self.bodies.len() {
            if self.bodies[i].kind != Kind::Dynamic || !touched[i] {
                continue;
            }
            if held[i] {
                self.bodies[i].state = State::Contact;
            } else {
                self.release(i);
            }
        }
    }

    // ---- the soft step -------------------------------------------------------------------------

    /// One substep of `dt` seconds for the bodies in contact (Box2D v3's soft step).
    fn soft_substep(&mut self, dt: f64) {
        self.stats.substeps += 1;
        let p = self.params;
        let h = p.substep();
        let speculative = |a: &RigidBody, b: &RigidBody| p.margin.max((a.v - b.v).length() * dt);
        let is_contact = |s: &State| matches!(s, State::Contact);
        // Who is still held; the rest go back to flight.
        let near = {
            let bodies = &self.bodies;
            self.pairs(speculative, |a, b| is_contact(&bodies[a].state) || is_contact(&bodies[b].state))
        };
        let held = self.engaged(&near);
        for i in 0..self.bodies.len() {
            if is_contact(&self.bodies[i].state) && !held[i] {
                self.release(i);
            }
        }
        // The rows are between bodies the solver moves (contact or static).
        let mut rows: Vec<Row> = Vec::new();
        for pair in &near {
            let ok = |i: usize| self.bodies[i].kind == Kind::Static || is_contact(&self.bodies[i].state);
            if !(ok(pair.a) && ok(pair.b)) {
                continue;
            }
            rows.extend(make_rows(
                &self.bodies,
                pair.a,
                pair.b,
                pair.manifold.normal,
                &pair.manifold.points,
                pair.friction,
                pair.restitution,
            ));
        }
        // The velocities the substep starts with, for the positions' mean velocity.
        let start: Vec<(Vec3, Vec3)> = self.bodies.iter().map(|b| (b.v, b.w)).collect();
        // Gravity.
        for b in &mut self.bodies {
            if b.kind == Kind::Dynamic && is_contact(&b.state) {
                b.v = b.v + p.gravity * dt;
            }
        }
        let mut iinv = self.inverse_inertias();
        let rate = 1.0 / h;
        let (bias_rate, mass_scale, impulse_scale) = soft(p.stiffness * rate, p.damping_ratio, dt);
        let sweep = Sweep { h: dt, bias_rate, mass_scale, impulse_scale, push_out: p.push_out, bias: p.bias };
        let threshold = p.threshold();
        for row in &mut rows {
            prepare(row, &self.bodies, &iinv);
            row.vn_pre = relative_velocity(row, &self.bodies).dot(row.normal);
            // Warm start.
            if let Some(c) = self.cache.get(&(row.a as u32, row.b as u32, row.id)) {
                row.n_imp = c.n * dt;
                row.t_imp = [c.t[0] * dt, c.t[1] * dt];
                let imp = row.normal * row.n_imp + row.t1 * row.t_imp[0] + row.t2 * row.t_imp[1];
                apply(row, &mut self.bodies, &iinv, imp);
            }
        }
        // Solve with the bias.
        for row in &mut rows {
            solve_friction(row, &mut self.bodies, &iinv);
            solve_normal(row, &mut self.bodies, &iinv, &sweep, true);
        }
        // The positions.
        // Positions move at the mean of the substep's first and solved velocity: a constant
        // deceleration (a slide under friction) then moves the body its exact distance, where the
        // solved velocity alone is short by `½ a h` of speed (B5's semi-implicit miss).
        // Only a body that touches something fixed takes it: between two moving bodies the
        // semi-implicit update (`x += v dt`) is the one that keeps the sum of angular momentum
        // exact (`v × v = 0`), and the mean would leave `½ h (v_b − v_a) × P` of it per contact.
        let mut grounded = vec![false; self.bodies.len()];
        for row in &rows {
            if self.bodies[row.a].kind == Kind::Static {
                grounded[row.b] = true;
            }
            if self.bodies[row.b].kind == Kind::Static {
                grounded[row.a] = true;
            }
        }
        for ((b, (v0, w0)), grounded) in self.bodies.iter_mut().zip(&start).zip(&grounded) {
            if b.kind == Kind::Dynamic && is_contact(&b.state) {
                if *grounded {
                    b.x = b.x + (*v0 + b.v) * (0.5 * dt);
                    b.turn_at((*w0 + b.w) * 0.5, dt, h);
                } else {
                    b.x = b.x + b.v * dt;
                    b.turn(dt, h);
                }
            }
        }
        iinv = self.inverse_inertias();
        for row in &mut rows {
            refresh(row, &self.bodies);
        }
        // Relax, then restitution.
        if p.relax && p.bias == PositionBias::Soft {
            for _ in 0..p.relax_sweeps {
                let mut worst = 0.0_f64;
                let mut biggest = 0.0_f64;
                for row in &mut rows {
                    let before = row.n_imp;
                    worst = worst.max(solve_friction(row, &mut self.bodies, &iinv));
                    worst = worst.max(solve_normal(row, &mut self.bodies, &iinv, &sweep, false));
                    biggest = biggest.max(before).max(row.n_imp);
                }
                self.stats.relax_sweeps += 1;
                if worst <= RELAX_CONVERGED * biggest {
                    break;
                }
            }
        }
        for row in &mut rows {
            solve_restitution(row, &mut self.bodies, &iinv, threshold);
        }
        // Remember the impulses per second, from a substep long enough to say: the push-out and the
        // softness make an impulse that does not scale with the time (a cut of 1e-8 s that pushed
        // a body out at 3 m/s would be 3e8 per second, and the next whole substep would apply it).
        // After a short one the older rates stand.
        if dt < 0.5 * h {
            return;
        }
        self.cache.clear();
        for row in &rows {
            self.cache.insert(
                (row.a as u32, row.b as u32, row.id),
                Cached { n: row.n_imp / dt, t: [row.t_imp[0] / dt, row.t_imp[1] / dt] },
            );
        }
    }
}

/// Whether `a` and `b`, touching at the manifold, are closing: the normal speed of the nearest
/// point is negative, or zero with the bodies' accelerations pressing them together.
fn closing(a: &RigidBody, b: &RigidBody, m: &Manifold, rel_acc: Vec3) -> bool {
    let Some(p) = m.points.iter().min_by(|x, y| x.sep.total_cmp(&y.sep)) else { return false };
    let vn = (b.point_velocity(p.pb) - a.point_velocity(p.pa)).dot(m.normal);
    if vn < -1.0e-12 {
        return true;
    }
    vn.abs() <= 1.0e-12 && rel_acc.dot(m.normal) < 0.0
}
