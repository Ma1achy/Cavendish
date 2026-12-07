//! The recorded tracks of a scene's live bodies, and the quintic dense output between their steps.
//!
//! A [`Tracks`] holds, for every live body of a scene, what its law needs: nothing (a flight and a
//! constant spin are closed forms), a translation track (RK4, all the bodies a spring joins in
//! one [`Group`]) and/or a rotation track (a [`Rotor`]). A track records `(x, v, a)` and
//! `(q, q̇, q̈)` at each step's end and is **extended on demand** under a lock: the instants it is
//! asked for decide only how far it has been run, never what it holds, so the bits are the same
//! whichever thread asks first and in whatever order (`live_and_events_are_the_same_on_any_thread_count`).
//!
//! Each track is also run at **half the step** (step doubling): the difference at a node is the
//! integration error recorded beside it, doubled for Richardson's `16/15` and a margin. The
//! interpolation error of a step is the quintic's distance from the cubic Hermite at the step's
//! middle, `(h/32)(v₀ − v₁) + (h²/64)(a₀ + a₁)`.

use std::sync::RwLock;

use cav_core::time::Time;
use cav_core::{Quat, Vec3};

use super::integrate::{Group, Member, Rotor};
use super::{Live, MAX_TRACK_STEPS, Sample, SpringEnd, closed_rotation, flight};
use crate::spec::BodySpec;

type V3 = [f64; 3];

/// How many nodes a track is run past what was asked, so that a read walking forward does not take
/// the lock at every step.
const CHUNK: usize = 1024;

/// The factor on step doubling's difference: Richardson's `16/15` for RK4, rounded up to 2.
const DOUBLING_FACTOR: f64 = 2.0;

#[derive(Clone, Copy, Debug)]
struct Node {
    x: V3,
    v: V3,
    a: V3,
}

#[derive(Clone, Copy, Debug)]
struct RotNode {
    q: [f64; 4],
    qd: [f64; 4],
    qdd: [f64; 4],
}

/// Sorted positive keyframe times (`τ > 0`) across `forces`, without duplicates.
fn collect_knots<'a>(forces: impl Iterator<Item = &'a super::Force>) -> Vec<f64> {
    let mut knots: Vec<f64> = forces
        .filter_map(|f| match &f.law {
            super::TimeFunction::Keyframes { points } => Some(points.as_slice()),
            _ => None,
        })
        .flatten()
        .map(|p| p.0[0])
        .filter(|t| t.is_finite() && *t > 0.0)
        .collect();
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| a.to_bits() == b.to_bits());
    knots
}

/// Sub-stepped nodes inside one coarse step `[k·h, (k+1)·h]` that holds interior keyframe kinks.
struct TransKink {
    times: Vec<f64>,
    /// `nodes[member][sub_index]`, matching `times`.
    nodes: Vec<Vec<Node>>,
    /// `error[member][sub_index]`, metres.
    error: Vec<Vec<f64>>,
    /// Total extra sub-steps taken up to the end of this step, for the rounding floor.
    extra_steps: usize,
}

/// The translation track of one group of bodies.
struct TransTrack {
    h: f64,
    valid_mass: Vec<bool>,
    knots: Vec<f64>,
    next_knot: usize,
    extra_steps: usize,
    coarse: Group,
    fine: Group,
    /// `nodes[member][n]`.
    nodes: Vec<Vec<Node>>,
    /// The integration error at node `n` of each member, metres.
    error: Vec<Vec<f64>>,
    /// Sorted `(step_k, sub_segments)` for coarse steps split at interior keyframe kinks.
    kinks: Vec<(usize, TransKink)>,
}

impl TransTrack {
    fn new(members: Vec<Member>, gravity: f64, h: f64) -> Self {
        let valid_mass: Vec<bool> = members.iter().map(|m| m.mass.is_finite() && m.mass > 0.0).collect();
        let knots = collect_knots(members.iter().flat_map(|m| m.forces.iter()));
        let coarse = Group::new(members, gravity);
        let fine = coarse.clone();
        let a = coarse.acceleration_now();
        let nodes =
            (0..coarse.len()).map(|i| vec![Node { x: coarse.x[i], v: coarse.v[i], a: a[i] }]).collect();
        let error = (0..coarse.len()).map(|_| vec![0.0]).collect();
        Self {
            h,
            valid_mass,
            knots,
            next_knot: 0,
            extra_steps: 0,
            coarse,
            fine,
            nodes,
            error,
            kinks: Vec::new(),
        }
    }

    fn built(&self) -> usize {
        self.nodes.first().map_or(usize::MAX, Vec::len)
    }

    fn member_error(&self, i: usize) -> f64 {
        if !self.valid_mass[i] {
            return f64::INFINITY;
        }
        let d = [
            self.coarse.x[i][0] - self.fine.x[i][0],
            self.coarse.x[i][1] - self.fine.x[i][1],
            self.coarse.x[i][2] - self.fine.x[i][2],
        ];
        DOUBLING_FACTOR * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    }

    fn extend_to(&mut self, count: usize) {
        let count = count.min(MAX_TRACK_STEPS + 1);
        let n = self.coarse.len();
        while self.built() < count {
            let k = self.built() - 1;
            let (t0, t1) = (k as f64 * self.h, (k + 1) as f64 * self.h);
            while self.next_knot < self.knots.len() && self.knots[self.next_knot] <= t0 {
                self.next_knot += 1;
            }
            if self.next_knot >= self.knots.len() || self.knots[self.next_knot] >= t1 {
                self.coarse.step(self.h);
                self.fine.step(0.5 * self.h);
                self.fine.step(0.5 * self.h);
                let a = self.coarse.acceleration_now();
                for i in 0..n {
                    let err = self.member_error(i);
                    self.nodes[i].push(Node { x: self.coarse.x[i], v: self.coarse.v[i], a: a[i] });
                    self.error[i].push(err);
                }
            } else {
                let mut cuts = vec![t0];
                while self.next_knot < self.knots.len() && self.knots[self.next_knot] < t1 {
                    let knot = self.knots[self.next_knot];
                    self.next_knot += 1;
                    if knot > *cuts.last().unwrap() {
                        cuts.push(knot);
                    }
                }
                if t1 > *cuts.last().unwrap() {
                    cuts.push(t1);
                }
                let mut sub_nodes: Vec<Vec<Node>> = (0..n).map(|i| vec![self.nodes[i][k]]).collect();
                let mut sub_err: Vec<Vec<f64>> = (0..n).map(|i| vec![self.error[i][k]]).collect();
                for w in cuts.windows(2) {
                    let (u0, u1) = (w[0], w[1]);
                    let mid = u0 + 0.5 * (u1 - u0);
                    self.coarse.step_to(u1);
                    if mid > u0 && mid < u1 {
                        self.fine.step_to(mid);
                    }
                    self.fine.step_to(u1);
                    let a = self.coarse.acceleration_now();
                    for i in 0..n {
                        sub_nodes[i].push(Node { x: self.coarse.x[i], v: self.coarse.v[i], a: a[i] });
                        sub_err[i].push(self.member_error(i));
                    }
                }
                for i in 0..n {
                    self.nodes[i].push(*sub_nodes[i].last().unwrap());
                    self.error[i].push(*sub_err[i].last().unwrap());
                }
                self.extra_steps += cuts.len().saturating_sub(2);
                if cuts.len() > 2 {
                    self.kinks.push((
                        k,
                        TransKink {
                            times: cuts,
                            nodes: sub_nodes,
                            error: sub_err,
                            extra_steps: self.extra_steps,
                        },
                    ));
                }
            }
        }
    }
}

/// Sub-stepped nodes inside one coarse rotation step `[k·h, (k+1)·h]` holding interior torque kinks.
struct RotKink {
    times: Vec<f64>,
    nodes: Vec<RotNode>,
    error: Vec<f64>,
    extra_steps: usize,
}

/// The rotation track of one body.
struct RotTrack {
    h: f64,
    knots: Vec<f64>,
    next_knot: usize,
    extra_steps: usize,
    coarse: Rotor,
    fine: Rotor,
    nodes: Vec<RotNode>,
    /// The integration error at node `n`, radians.
    error: Vec<f64>,
    kinks: Vec<(usize, RotKink)>,
}

fn rot_node(rotor: &Rotor) -> RotNode {
    let q = [rotor.q.w, rotor.q.x, rotor.q.y, rotor.q.z];
    let (w, al) = (rotor.spin(), rotor.acceleration());
    // q̇ = ½ (0, ω) ⊗ q, q̈ = ½ (0, α) ⊗ q − ¼ |ω|² q.
    let half = |v: V3| Quat { w: 0.0, x: 0.5 * v[0], y: 0.5 * v[1], z: 0.5 * v[2] }.mul(rotor.q);
    let (d, dd) = (half(w), half(al));
    let w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let qd = [d.w, d.x, d.y, d.z];
    let qdd =
        [dd.w - 0.25 * w2 * q[0], dd.x - 0.25 * w2 * q[1], dd.y - 0.25 * w2 * q[2], dd.z - 0.25 * w2 * q[3]];
    RotNode { q, qd, qdd }
}

impl RotTrack {
    fn new(live: &Live) -> Self {
        let knots = collect_knots(live.law.torques.iter());
        let coarse = Rotor::new(live);
        let fine = coarse.clone();
        let nodes = vec![rot_node(&coarse)];
        Self {
            h: live.step,
            knots,
            next_knot: 0,
            extra_steps: 0,
            coarse,
            fine,
            nodes,
            error: vec![0.0],
            kinks: Vec::new(),
        }
    }

    fn angle_error(&self) -> f64 {
        // The angle between the two: 2 |vector part| of q_fine ⊗ q_coarse⁻¹, the short way.
        let d = self.fine.q.mul(self.coarse.q.conjugate());
        let v = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
        DOUBLING_FACTOR * 2.0 * v
    }

    fn extend_to(&mut self, count: usize) {
        let count = count.min(MAX_TRACK_STEPS + 1);
        while self.nodes.len() < count {
            let k = self.nodes.len() - 1;
            let (t0, t1) = (k as f64 * self.h, (k + 1) as f64 * self.h);
            while self.next_knot < self.knots.len() && self.knots[self.next_knot] <= t0 {
                self.next_knot += 1;
            }
            if self.next_knot >= self.knots.len() || self.knots[self.next_knot] >= t1 {
                self.coarse.step(self.h);
                self.fine.step(0.5 * self.h);
                self.fine.step(0.5 * self.h);
                let err = self.angle_error();
                self.nodes.push(rot_node(&self.coarse));
                self.error.push(err);
            } else {
                let mut cuts = vec![t0];
                while self.next_knot < self.knots.len() && self.knots[self.next_knot] < t1 {
                    let knot = self.knots[self.next_knot];
                    self.next_knot += 1;
                    if knot > *cuts.last().unwrap() {
                        cuts.push(knot);
                    }
                }
                if t1 > *cuts.last().unwrap() {
                    cuts.push(t1);
                }
                let mut sub_nodes = vec![self.nodes[k]];
                let mut sub_err = vec![self.error[k]];
                for w in cuts.windows(2) {
                    let (u0, u1) = (w[0], w[1]);
                    let mid = u0 + 0.5 * (u1 - u0);
                    self.coarse.step_to(u1);
                    if mid > u0 && mid < u1 {
                        self.fine.step_to(mid);
                    }
                    self.fine.step_to(u1);
                    sub_nodes.push(rot_node(&self.coarse));
                    sub_err.push(self.angle_error());
                }
                self.nodes.push(*sub_nodes.last().unwrap());
                self.error.push(*sub_err.last().unwrap());
                self.extra_steps += cuts.len().saturating_sub(2);
                if cuts.len() > 2 {
                    self.kinks.push((
                        k,
                        RotKink {
                            times: cuts,
                            nodes: sub_nodes,
                            error: sub_err,
                            extra_steps: self.extra_steps,
                        },
                    ));
                }
            }
        }
    }
}

/// The quintic Hermite basis at `s` in `[0, 1]`: weights of `(p₀, h v₀, h² a₀, p₁, h v₁, h² a₁)`.
pub fn basis(s: f64) -> [f64; 6] {
    let (s2, s3) = (s * s, s * s * s);
    let (s4, s5) = (s3 * s, s3 * s2);
    [
        1.0 - 10.0 * s3 + 15.0 * s4 - 6.0 * s5,
        s - 6.0 * s3 + 8.0 * s4 - 3.0 * s5,
        0.5 * s2 - 1.5 * s3 + 1.5 * s4 - 0.5 * s5,
        10.0 * s3 - 15.0 * s4 + 6.0 * s5,
        -4.0 * s3 + 7.0 * s4 - 3.0 * s5,
        0.5 * s3 - s4 + 0.5 * s5,
    ]
}

/// The first derivative of [`basis`] with respect to `s`.
fn basis_rate(s: f64) -> [f64; 6] {
    let (s2, s3) = (s * s, s * s * s);
    let s4 = s3 * s;
    [
        -30.0 * s2 + 60.0 * s3 - 30.0 * s4,
        1.0 - 18.0 * s2 + 32.0 * s3 - 15.0 * s4,
        s - 4.5 * s2 + 6.0 * s3 - 2.5 * s4,
        30.0 * s2 - 60.0 * s3 + 30.0 * s4,
        -12.0 * s2 + 28.0 * s3 - 15.0 * s4,
        1.5 * s2 - 4.0 * s3 + 2.5 * s4,
    ]
}

/// The quintic through `(p₀, d₀, dd₀)` and `(p₁, d₁, dd₁)` at `s`, over a step of `h` seconds.
pub fn hermite(w: &[f64; 6], h: f64, p: [f64; 2], d: [f64; 2], dd: [f64; 2]) -> f64 {
    w[0] * p[0]
        + w[1] * (h * d[0])
        + w[2] * (h * h * dd[0])
        + w[3] * p[1]
        + w[4] * (h * d[1])
        + w[5] * (h * h * dd[1])
}

/// The cubic-to-quintic gap at the step's middle for one component: the interpolation error
/// estimate, `|(h/32)(d₀ − d₁) + (h²/64)(dd₀ + dd₁)|`.
pub fn middle_gap(h: f64, d: [f64; 2], dd: [f64; 2]) -> f64 {
    ((h / 32.0) * (d[0] - d[1]) + (h * h / 64.0) * (dd[0] + dd[1])).abs()
}

/// Where a step's time falls: `(n, s)`, the node before it and the fraction of the step past
/// that node. `None` before the spawn.
fn locate(tau: f64, h: f64) -> Option<(usize, f64)> {
    if tau < 0.0 || tau.is_nan() {
        return None;
    }
    let x = tau / h;
    let n = x.floor();
    Some((n as usize, x - n))
}

struct Entry {
    live: Live,
    gravity: f64,
    /// Which translation track and which member of it.
    translation: Option<(usize, usize)>,
    /// Which rotation track.
    rotation: Option<usize>,
    /// The bounding radius of the body, metres.
    reach: f64,
}

/// The pieces of a live body's ledger line at an instant ([`Tracks::error_parts`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorParts {
    /// The translation's integration error: step doubling's difference × 2, metres.
    pub integration: f64,
    /// The translation's interpolation error: the quintic's distance from the cubic at the
    /// step's middle (the largest component, times √3), metres.
    pub interpolation: f64,
    /// The rounding floor, linear in the steps, metres.
    pub rounding: f64,
    /// The rotation's error, radians: step doubling's angle × 2 plus the quintic's gap in the
    /// quaternion (an angle of twice it). Times the body's reach it is metres.
    pub rotation: f64,
}

impl ErrorParts {
    /// The translation's three parts together, metres.
    #[must_use]
    pub fn translation(&self) -> f64 {
        self.integration + self.interpolation + self.rounding
    }
}

/// The tracks of a scene's live bodies. Shared by reference across the read's threads.
pub struct Tracks {
    entries: Vec<Option<Entry>>,
    trans: Vec<RwLock<TransTrack>>,
    rots: Vec<RwLock<RotTrack>>,
}

impl std::fmt::Debug for Tracks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let live = self.entries.iter().filter(|e| e.is_some()).count();
        write!(
            f,
            "Tracks {{ live: {live}, translating: {}, turning: {} }}",
            self.trans.len(),
            self.rots.len()
        )
    }
}

impl Tracks {
    /// The tracks of `bodies` (the scene's, in order): `mass` is each body's, kg; `gravity` the
    /// site's, m/s²; `reach` each body's bounding radius, metres. `None` when no body is live.
    #[must_use]
    pub fn new(
        bodies: &[BodySpec],
        gravity: f64,
        mass: &dyn Fn(usize) -> f64,
        reach: &dyn Fn(usize) -> f64,
    ) -> Option<Self> {
        let live: Vec<Option<&Live>> = bodies.iter().map(|b| b.motion.as_live()).collect();
        if live.iter().all(Option::is_none) {
            return None;
        }
        // Which bodies a spring joins: a body is in a group when it has a spring to a live body
        // or one has a spring to it. Groups are found by union, lowest index first.
        let n = bodies.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let mut coupled = vec![false; n];
        for (i, l) in live.iter().enumerate() {
            let Some(l) = l else { continue };
            for spring in &l.law.springs {
                if let SpringEnd::Body { body: j } = spring.to
                    && let Some(Some(other)) = live.get(j)
                    && j != i
                    && other.at == l.at
                    && other.step == l.step
                {
                    coupled[i] = true;
                    coupled[j] = true;
                    let (a, b) = (root(&mut parent, i), root(&mut parent, j));
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
        let mut entries: Vec<Option<Entry>> = (0..n).map(|_| None).collect();
        let mut trans: Vec<RwLock<TransTrack>> = Vec::new();
        let mut rots: Vec<RwLock<RotTrack>> = Vec::new();
        let mut group_of: Vec<Option<(usize, usize)>> = vec![None; n];
        // Groups, in the order of their lowest member.
        for i in 0..n {
            let Some(l) = live[i] else { continue };
            if l.is_flight() && !coupled[i] {
                continue;
            }
            let r = root(&mut parent, i);
            if group_of[i].is_some() {
                continue;
            }
            let members: Vec<usize> = (0..n)
                .filter(|&j| live[j].is_some() && (j == i || (coupled[j] && root(&mut parent, j) == r)))
                .collect();
            let index = trans.len();
            let built: Vec<Member> = members
                .iter()
                .map(|&j| {
                    let lj = live[j].expect("a member is live");
                    Member::new(lj, mass(j), &|body| members.iter().position(|m| *m == body))
                })
                .collect();
            for (k, &j) in members.iter().enumerate() {
                group_of[j] = Some((index, k));
            }
            trans.push(RwLock::new(TransTrack::new(built, gravity, l.step)));
        }
        for (i, l) in live.iter().enumerate() {
            let Some(l) = l else { continue };
            let rotation = if l.is_constant_spin() {
                None
            } else {
                rots.push(RwLock::new(RotTrack::new(l)));
                Some(rots.len() - 1)
            };
            entries[i] = Some(Entry {
                live: (*l).clone(),
                gravity,
                translation: group_of[i],
                rotation,
                reach: reach(i),
            });
        }
        Some(Self { entries, trans, rots })
    }

    /// The tracks of one live body alone (a spring to another body left out): `Some` only if the
    /// body is stepped. The body is index 0.
    #[must_use]
    pub fn solo(live: &Live, gravity: f64, mass: f64) -> Option<Self> {
        if !live.is_stepped() {
            return None;
        }
        let mut trans = Vec::new();
        let mut translation = None;
        if !live.is_flight() {
            let member = Member::new(live, mass, &|_| None);
            trans.push(RwLock::new(TransTrack::new(vec![member], gravity, live.step)));
            translation = Some((0, 0));
        }
        let mut rots = Vec::new();
        let mut rotation = None;
        if !live.is_constant_spin() {
            rots.push(RwLock::new(RotTrack::new(live)));
            rotation = Some(0);
        }
        let entry = Entry { live: live.clone(), gravity, translation, rotation, reach: 0.0 };
        Some(Self { entries: vec![Some(entry)], trans, rots })
    }

    /// Whether body `n` of the scene is live.
    #[must_use]
    pub fn is_live(&self, n: usize) -> bool {
        self.entries.get(n).is_some_and(Option::is_some)
    }

    fn entry(&self, n: usize) -> Option<&Entry> {
        self.entries.get(n)?.as_ref()
    }

    /// Runs track `index` to `count` nodes, if it has fewer: the lock's write side, taken only
    /// when the nodes are not there.
    fn ensure_trans(&self, index: usize, count: usize) {
        let track = &self.trans[index];
        if track.read().unwrap_or_else(std::sync::PoisonError::into_inner).built() >= count {
            return;
        }
        let mut write = track.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        write.extend_to(count + CHUNK);
    }

    fn ensure_rot(&self, index: usize, count: usize) {
        let track = &self.rots[index];
        if track.read().unwrap_or_else(std::sync::PoisonError::into_inner).nodes.len() >= count {
            return;
        }
        let mut write = track.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        write.extend_to(count + CHUNK);
    }

    /// The pose and velocity of live body `n` at `t`; `None` for a body that is not live.
    #[must_use]
    pub fn sample(&self, n: usize, t: Time) -> Option<Sample> {
        let entry = self.entry(n)?;
        let live = &entry.live;
        let tau = t.since(live.at);
        let Some((k, s)) = locate(tau, live.step) else {
            return Some(live.sample_closed(live.at, entry.gravity));
        };
        let (position, velocity) = match entry.translation {
            None => flight(&live.state, entry.gravity, tau),
            Some((index, member)) if k >= MAX_TRACK_STEPS => {
                // Past the track: the last node, its velocity held (the ledger says infinity).
                self.ensure_trans(index, MAX_TRACK_STEPS + 1);
                let track = self.trans[index].read().unwrap_or_else(std::sync::PoisonError::into_inner);
                let last = track.nodes[member][MAX_TRACK_STEPS];
                let dt = tau - MAX_TRACK_STEPS as f64 * track.h;
                (std::array::from_fn(|d| last.x[d] + last.v[d] * dt), last.v)
            }
            Some((index, member)) => {
                self.ensure_trans(index, k + 2);
                let track = self.trans[index].read().unwrap_or_else(std::sync::PoisonError::into_inner);
                let (a, b, h, frac) = if let Ok(pos) = track.kinks.binary_search_by_key(&k, |(step, _)| *step)
                {
                    let kink = &track.kinks[pos].1;
                    let j =
                        kink.times.partition_point(|&u| u <= tau).saturating_sub(1).min(kink.times.len() - 2);
                    let (u0, u1) = (kink.times[j], kink.times[j + 1]);
                    let dh = u1 - u0;
                    (kink.nodes[member][j], kink.nodes[member][j + 1], dh, ((tau - u0) / dh).clamp(0.0, 1.0))
                } else {
                    (track.nodes[member][k], track.nodes[member][k + 1], track.h, s)
                };
                let (w, r) = (basis(frac), basis_rate(frac));
                let (mut x, mut v) = ([0.0; 3], [0.0; 3]);
                for d in 0..3 {
                    let args = ([a.x[d], b.x[d]], [a.v[d], b.v[d]], [a.a[d], b.a[d]]);
                    x[d] = hermite(&w, h, args.0, args.1, args.2);
                    v[d] = hermite(&r, h, args.0, args.1, args.2) / h;
                }
                (x, v)
            }
        };
        let rotation = match entry.rotation {
            None => closed_rotation(&live.state, tau),
            Some(index) if k >= MAX_TRACK_STEPS => {
                self.ensure_rot(index, MAX_TRACK_STEPS + 1);
                let track = self.rots[index].read().unwrap_or_else(std::sync::PoisonError::into_inner);
                let q = track.nodes[MAX_TRACK_STEPS].q;
                Quat { w: q[0], x: q[1], y: q[2], z: q[3] }
            }
            Some(index) => {
                self.ensure_rot(index, k + 2);
                let track = self.rots[index].read().unwrap_or_else(std::sync::PoisonError::into_inner);
                let (a, b, h, frac) = if let Ok(pos) = track.kinks.binary_search_by_key(&k, |(step, _)| *step)
                {
                    let kink = &track.kinks[pos].1;
                    let j =
                        kink.times.partition_point(|&u| u <= tau).saturating_sub(1).min(kink.times.len() - 2);
                    let (u0, u1) = (kink.times[j], kink.times[j + 1]);
                    let dh = u1 - u0;
                    (kink.nodes[j], kink.nodes[j + 1], dh, ((tau - u0) / dh).clamp(0.0, 1.0))
                } else {
                    (track.nodes[k], track.nodes[k + 1], track.h, s)
                };
                let w = basis(frac);
                let mut q = [0.0; 4];
                for d in 0..4 {
                    q[d] = hermite(&w, h, [a.q[d], b.q[d]], [a.qd[d], b.qd[d]], [a.qdd[d], b.qdd[d]]);
                }
                Quat { w: q[0], x: q[1], y: q[2], z: q[3] }.normalised()
            }
        };
        Some(Sample { position: Vec3::from_array(position), velocity: Vec3::from_array(velocity), rotation })
    }

    /// The world-frame angular velocity `ω(t)` (rad/s) of live body `n`'s rotation at `t`, or
    /// `None` if body `n` is not live. Zero before `live.at` (where the pose is held at its spawn
    /// orientation) and past [`MAX_TRACK_STEPS`] on a stepped rotation track.
    #[must_use]
    pub fn spin(&self, n: usize, t: Time) -> Option<[f64; 3]> {
        let entry = self.entry(n)?;
        let live = &entry.live;
        let tau = t.since(live.at);
        let Some((k, s)) = locate(tau, live.step) else {
            return Some([0.0; 3]);
        };
        match entry.rotation {
            None => Some(live.state.spin),
            Some(_) if k >= MAX_TRACK_STEPS => Some([0.0; 3]),
            Some(index) => {
                self.ensure_rot(index, k + 2);
                let track = self.rots[index].read().unwrap_or_else(std::sync::PoisonError::into_inner);
                let (a, b, h, frac) = if let Ok(pos) = track.kinks.binary_search_by_key(&k, |(step, _)| *step)
                {
                    let kink = &track.kinks[pos].1;
                    let j =
                        kink.times.partition_point(|&u| u <= tau).saturating_sub(1).min(kink.times.len() - 2);
                    let (u0, u1) = (kink.times[j], kink.times[j + 1]);
                    let dh = u1 - u0;
                    (kink.nodes[j], kink.nodes[j + 1], dh, ((tau - u0) / dh).clamp(0.0, 1.0))
                } else {
                    (track.nodes[k], track.nodes[k + 1], track.h, s)
                };
                let (w, r) = (basis(frac), basis_rate(frac));
                let (mut q, mut qd) = ([0.0; 4], [0.0; 4]);
                for d in 0..4 {
                    q[d] = hermite(&w, h, [a.q[d], b.q[d]], [a.qd[d], b.qd[d]], [a.qdd[d], b.qdd[d]]);
                    qd[d] = hermite(&r, h, [a.q[d], b.q[d]], [a.qd[d], b.qd[d]], [a.qdd[d], b.qdd[d]]) / h;
                }
                let r2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
                if r2 == 0.0 {
                    return Some([0.0; 3]);
                }
                let raw = Quat { w: q[0], x: q[1], y: q[2], z: q[3] };
                let draw = Quat { w: qd[0], x: qd[1], y: qd[2], z: qd[3] };
                // (0, ω) = 2 q̇ ⊗ q⁻¹; any radial component along `raw` is real in `draw ⊗ raw*`.
                let prod = draw.mul(raw.conjugate());
                let scale = 2.0 / r2;
                Some([scale * prod.x, scale * prod.y, scale * prod.z])
            }
        }
    }

    /// What the pose of live body `n` at `t` may be wrong by, metres: the translation's
    /// integration error (step doubling) and interpolation error, plus the body's bounding radius
    /// times the rotation's. Zero for a flight and a constant spin (their line is rounding);
    /// infinite past [`MAX_TRACK_STEPS`] steps, where the track does not reach. `None` for a body
    /// that is not live. The parts are [`Self::error_parts`].
    #[must_use]
    pub fn error(&self, n: usize, t: Time) -> Option<f64> {
        let parts = self.error_parts(n, t)?;
        // A body with no reach turns nothing the read can see (and 0 × ∞ is not a number).
        let reach = self.entry(n)?.reach;
        Some(parts.translation() + if reach > 0.0 { reach * parts.rotation } else { 0.0 })
    }

    /// The pieces of [`Self::error`] at `t`, so that a test can hold each to its own truth.
    #[must_use]
    pub fn error_parts(&self, n: usize, t: Time) -> Option<ErrorParts> {
        let entry = self.entry(n)?;
        let live = &entry.live;
        let tau = t.since(live.at);
        let none = ErrorParts { integration: 0.0, interpolation: 0.0, rounding: 0.0, rotation: 0.0 };
        let Some((k, _)) = locate(tau, live.step) else { return Some(none) };
        if k >= MAX_TRACK_STEPS && (entry.translation.is_some() || entry.rotation.is_some()) {
            let all = f64::INFINITY;
            return Some(ErrorParts { integration: all, interpolation: all, rounding: all, rotation: all });
        }
        let mut parts = none;
        if let Some((index, member)) = entry.translation {
            self.ensure_trans(index, k + 2);
            let track = self.trans[index].read().unwrap_or_else(std::sync::PoisonError::into_inner);
            let (a, b, h, integration, extra) = if let Ok(pos) =
                track.kinks.binary_search_by_key(&k, |(step, _)| *step)
            {
                let kink = &track.kinks[pos].1;
                let j = kink.times.partition_point(|&u| u <= tau).saturating_sub(1).min(kink.times.len() - 2);
                let dh = kink.times[j + 1] - kink.times[j];
                (
                    kink.nodes[member][j],
                    kink.nodes[member][j + 1],
                    dh,
                    kink.error[member][j].max(kink.error[member][j + 1]),
                    kink.extra_steps,
                )
            } else {
                let extra = match track.kinks.binary_search_by_key(&k, |(step, _)| *step) {
                    Ok(pos) => track.kinks[pos].1.extra_steps,
                    Err(0) => 0,
                    Err(pos) => track.kinks[pos - 1].1.extra_steps,
                };
                (
                    track.nodes[member][k],
                    track.nodes[member][k + 1],
                    track.h,
                    track.error[member][k].max(track.error[member][k + 1]),
                    extra,
                )
            };
            parts.integration = integration;
            parts.interpolation =
                (0..3).map(|d| middle_gap(h, [a.v[d], b.v[d]], [a.a[d], b.a[d]])).fold(0.0, f64::max)
                    * 3.0_f64.sqrt();
            // The rounding of the additions, linear in the steps: each adds at most half an ulp of
            // the position, and the velocity's, carried over the time since the spawn. (A
            // statistical `√steps` floor was the first form, and the ledger test caught it
            // 0.05 % optimistic on a fall from 10 km, where the same fraction is added at every
            // step and the rounding does not average out: B1's secular drift.)
            let size = |p: V3| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            let x_scale = size(a.x).max(size(b.x));
            let v_scale = size(a.v).max(size(b.v));
            parts.rounding = f64::EPSILON * ((k + 1 + extra) as f64) * (x_scale + tau.max(h) * v_scale);
        }
        if let Some(index) = entry.rotation {
            self.ensure_rot(index, k + 2);
            let track = self.rots[index].read().unwrap_or_else(std::sync::PoisonError::into_inner);
            let (a, b, h, integration, extra) = if let Ok(pos) =
                track.kinks.binary_search_by_key(&k, |(step, _)| *step)
            {
                let kink = &track.kinks[pos].1;
                let j = kink.times.partition_point(|&u| u <= tau).saturating_sub(1).min(kink.times.len() - 2);
                (
                    kink.nodes[j],
                    kink.nodes[j + 1],
                    kink.times[j + 1] - kink.times[j],
                    kink.error[j].max(kink.error[j + 1]),
                    kink.extra_steps,
                )
            } else {
                let extra = match track.kinks.binary_search_by_key(&k, |(step, _)| *step) {
                    Ok(pos) => track.kinks[pos].1.extra_steps,
                    Err(0) => 0,
                    Err(pos) => track.kinks[pos - 1].1.extra_steps,
                };
                (track.nodes[k], track.nodes[k + 1], track.h, track.error[k].max(track.error[k + 1]), extra)
            };
            let gap =
                (0..4).map(|d| middle_gap(h, [a.qd[d], b.qd[d]], [a.qdd[d], b.qdd[d]]).powi(2)).sum::<f64>();
            // A gap of `g` in the quaternion is an angle of 2 g; each step also normalises the
            // unit quaternion, adding an ulp-level angle floor linear in the steps.
            parts.rotation = integration + 2.0 * gap.sqrt() + f64::EPSILON * ((k + 1 + extra) as f64);
        }
        Some(parts)
    }

    /// The largest `error` over the track's own nodes, metres: for tests and the ledger line
    /// (the track must have been run).
    #[must_use]
    pub fn built_steps(&self, n: usize) -> usize {
        let Some(entry) = self.entry(n) else { return 0 };
        match (entry.translation, entry.rotation) {
            (Some((index, _)), _) => {
                self.trans[index].read().unwrap_or_else(std::sync::PoisonError::into_inner).built() - 1
            }
            (None, Some(index)) => {
                self.rots[index].read().unwrap_or_else(std::sync::PoisonError::into_inner).nodes.len() - 1
            }
            (None, None) => 0,
        }
    }

    /// Whether body `n` needs a bound in the read: it has a stepped track.
    #[must_use]
    pub fn is_stepped(&self, n: usize) -> bool {
        self.entry(n).is_some_and(|e| e.translation.is_some() || e.rotation.is_some())
    }

    /// A bound on live body `n`'s speed over `[from, to]`, metres per second; `None` for a body
    /// that is not live. A flight is exact: `|v₀| + g (to − at)`. A stepped body's is **a guard,
    /// not a proof**: `1.5 ×` the largest `|v| + h |a|` at the nodes the window touches (a node's
    /// speed, and what its acceleration adds in a step), since the quintic between nodes is not
    /// bounded by its ends alone. [`crate::events`]'s scan steps by it; the crossing it finds is
    /// then bisected exactly, and a test (E2) holds a live ball's crossing to its analytic time.
    #[must_use]
    pub fn speed_bound(&self, n: usize, from: Time, to: Time) -> Option<f64> {
        let entry = self.entry(n)?;
        let live = &entry.live;
        let norm = |v: V3| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if entry.translation.is_none() {
            let span = to.since(live.at).max(0.0);
            return Some(norm(live.state.velocity) + entry.gravity * span);
        }
        let h = live.step;
        let first = (from.since(live.at) / h).floor().max(0.0) as usize;
        let last = ((to.since(live.at) / h).ceil().max(0.0) as usize + 1).min(MAX_TRACK_STEPS);
        let mut most = norm(live.state.velocity);
        for k in first.min(last)..=last {
            if let Some((_, v, a)) = self.node(n, k) {
                most = most.max(norm(v) + h * norm(a));
            }
        }
        Some(1.5 * most)
    }

    /// The body's mass-independent bounding radius as the tracks hold it, metres.
    #[must_use]
    pub fn reach(&self, n: usize) -> f64 {
        self.entry(n).map_or(0.0, |e| e.reach)
    }

    /// `(x, v, a)` of member `member` of the translation track of live body `n` at node `k`, for
    /// tests: the state as recorded.
    #[must_use]
    pub fn node(&self, n: usize, k: usize) -> Option<(V3, V3, V3)> {
        let (index, member) = self.entry(n)?.translation?;
        self.ensure_trans(index, k + 1);
        let track = self.trans[index].read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let node = track.nodes[member][k];
        Some((node.x, node.v, node.a))
    }

    /// The same body's recorded integration error at node `k`, metres (step doubling's).
    #[must_use]
    pub fn node_error(&self, n: usize, k: usize) -> Option<f64> {
        let (index, member) = self.entry(n)?.translation?;
        self.ensure_trans(index, k + 1);
        let track = self.trans[index].read().unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(track.error[member][k])
    }
}
