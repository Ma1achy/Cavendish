//! The forward stage's worker lane in a page, as a plain state machine: which Web Worker holds
//! which job, which jobs wait, when a failed worker is started again, and when the page runs a job
//! itself. The page (`platform/web.rs`) turns each [`Action`] into a call on a `Worker`; nothing
//! here touches a browser, so the native tests hold it (S4's review, I11).
//!
//! **Rules.**
//! - Jobs go to a free worker that has said it is ready, first come first served.
//! - A worker that fails is terminated; the job it held is answered with nothing (the engine's
//!   lane is free again; that scene's numbers stay stale until an edit asks again); the failure is
//!   said, with the panic's own message when the worker sent one before it trapped. It is started
//!   again after [`FIRST_BACKOFF_MS`], then four times longer each time, at most [`MAX_RESPAWNS`]
//!   times in a row; a worker in the slot that answers a job starts the count again. Past it the
//!   slot stays empty, and that is said; with every slot empty after a worker died in a job, the
//!   jobs are answered with nothing (with workers that never loaded, the page runs them).
//! - When no worker is ready **now**, the oldest waiting job has waited [`READY_WITHIN_MS`] and
//!   no worker has ever failed while holding a job (the workers did not load: offline, a refused
//!   script), the page runs waiting jobs itself, at most one a frame ([`LOCAL_GAP_MS`] apart):
//!   slow, not wrong. Workers that come back (ready again) take the jobs again.
//! - A request that a worker failed on is never run on the page (S4's second review, J2): in a
//!   page a panic aborts the module, so the page would trap where the worker did. Nor is it
//!   handed to another worker: it is answered with nothing (as is a request that could not be
//!   posted).
//!
//! Times are milliseconds on the page's clock, as the caller reads it.

use std::collections::{HashMap, VecDeque};

/// How many Web Workers the forward stage defaults to: two, like the native stage's two
/// threads (the series and the reading under the playhead). Browser world streaming scales the
/// pool dynamically to `navigator.hardwareConcurrency.clamp(2, 6)` via [`Lane::with_workers`].
pub const WORKERS: usize = 2;
/// How many worlds each worker slot keeps cached at once (matching `world::wire::MAX_WORKER_WORLDS`).
const MAX_SLOT_WORLDS: usize = 1;

/// Which engine subsystem a queued worker job belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    /// Forward gravity signal/reading job (`cav_engine::forward::wire`).
    Forward,
    /// World chunk/brick/surface or auto-light emitter-tree job (`cav_engine::world::wire`).
    World,
    /// Voxel chunk/brick greedy+AO+sway meshing job (`cav_render::world::mesh_wire`).
    Mesh,
}
/// How long a job may wait with no worker ready before the page runs it itself, milliseconds.
pub const READY_WITHIN_MS: f64 = 15_000.0;
/// The most times one worker's slot is started again after failures.
pub const MAX_RESPAWNS: u32 = 3;
/// How long after its first failure a worker is started again, milliseconds; each later wait is
/// four times the one before.
pub const FIRST_BACKOFF_MS: f64 = 1_000.0;
/// The least time between the end of one job the page ran itself and the start of the next,
/// milliseconds: longer than a pump's calls within one frame, so at most one such job a frame.
pub const LOCAL_GAP_MS: f64 = 50.0;

/// What the page is to do.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Start a new worker in slot `0`, sending it the module.
    Spawn(usize),
    /// Terminate the worker in this slot.
    Terminate(usize),
    /// Hand job `ticket`'s request to the worker in `slot`.
    Post {
        /// The worker's slot.
        slot: usize,
        /// The job.
        ticket: u64,
        /// Which subsystem handles this request.
        kind: JobKind,
        /// Its request (`cav_engine::forward::wire` or `cav_engine::world::wire`).
        request: Vec<u8>,
        /// The held meshes (by hash) the job needs that the page holds and this worker has not
        /// been sent: the page sends them before the job (`wire::with_assets`), each to each
        /// worker once.
        assets: Vec<String>,
        /// World hash whose `WorldSpec` JSON must be sent to `slot` before this world job, if
        /// this worker slot has not cached it yet.
        world_hash: Option<u64>,
    },
    /// Run job `ticket` on the page's own thread now, and report it with [`Lane::ran_here`].
    RunHere {
        /// The job.
        ticket: u64,
        /// Which subsystem handles this request.
        kind: JobKind,
        /// Its request.
        request: Vec<u8>,
    },
    /// Say this on the page and in the console.
    Say(String),
}

#[derive(Clone, Debug, Default)]
struct Slot {
    /// Whether the worker now in the slot has said it is ready.
    ready: bool,
    /// The job it holds, its subsystem kind, and its request's fingerprint.
    busy: Option<(u64, JobKind, u64)>,
    /// How many times the slot has been started again.
    respawns: u32,
    /// When it is to be started again, after a failure.
    respawn_at: Option<f64>,
    /// Whether it has failed past [`MAX_RESPAWNS`] and stays empty.
    dead: bool,
    /// The panic message the worker sent before it trapped, for its failure's words.
    panic: Option<String>,
    /// The held meshes (by hash) the worker now in the slot has been sent: none for a new one.
    holds: std::collections::HashSet<String>,
    /// World hashes whose `WorldSpec` has already been sent to this worker slot (FIFO capped).
    worlds: VecDeque<u64>,
}

/// Live summary counters for the browser Web Worker pool ([`Lane::stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneStats {
    /// Total worker slots configured in the pool.
    pub workers: usize,
    /// Worker slots currently ready and alive.
    pub active_workers: usize,
    /// Jobs currently executing on workers.
    pub in_flight_jobs: usize,
    /// Jobs waiting in the forward or world queues.
    pub queued_jobs: usize,
    /// Total jobs completed across workers or local fallback.
    pub completed_jobs: u64,
}

#[derive(Debug)]
struct QueuedJob {
    ticket: u64,
    queued_at: f64,
    request: Vec<u8>,
    affinity: Option<u64>,
}

/// The lane's state.
#[derive(Debug)]
pub struct Lane {
    slots: Vec<Slot>,
    /// Waiting forward-stage jobs.
    queue: VecDeque<QueuedJob>,
    /// Waiting world streaming / auto-light jobs.
    world_queue: VecDeque<QueuedJob>,
    /// Waiting chunk/brick meshing jobs.
    mesh_queue: VecDeque<QueuedJob>,
    answers: HashMap<u64, Vec<u8>>,
    cancelled: std::collections::HashSet<u64>,
    next_ticket: u64,
    completed_jobs: u64,
    /// The page may run a job itself from this time on.
    local_after: f64,
    /// The fingerprints of requests a worker failed on: never run on the page.
    poisoned: std::collections::HashSet<u64>,
    /// Whether a worker has ever failed while holding a job: then the page runs no job itself.
    died_in_job: bool,
    /// Whether the lane has said that every slot is empty.
    said_empty: bool,
    /// Alternates background worker priority between `World` and `Mesh` so neither starves.
    prefer_world_next: bool,
}

/// A request's fingerprint, to know it again.
fn fingerprint(request: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    request.hash(&mut hasher);
    hasher.finish()
}

impl Lane {
    /// A lane of [`WORKERS`] slots, and the actions that start their workers.
    #[must_use]
    pub fn new() -> (Self, Vec<Action>) {
        Self::with_workers(WORKERS)
    }

    /// A lane of `workers` slots (at least 1), and the actions that start their workers.
    #[must_use]
    pub fn with_workers(workers: usize) -> (Self, Vec<Action>) {
        let count = workers.max(1);
        let lane = Self {
            slots: vec![Slot::default(); count],
            queue: VecDeque::new(),
            world_queue: VecDeque::new(),
            mesh_queue: VecDeque::new(),
            answers: HashMap::new(),
            cancelled: std::collections::HashSet::new(),
            next_ticket: 0,
            completed_jobs: 0,
            local_after: f64::NEG_INFINITY,
            poisoned: std::collections::HashSet::new(),
            died_in_job: false,
            said_empty: false,
            prefer_world_next: true,
        };
        (lane, (0..count).map(Action::Spawn).collect())
    }

    /// How many worker slots this pool holds.
    #[must_use]
    pub fn workers(&self) -> usize {
        self.slots.len()
    }

    /// Snapshot of active workers, in-flight jobs, queued jobs, and completed jobs.
    #[must_use]
    pub fn stats(&self) -> LaneStats {
        LaneStats {
            workers: self.slots.len(),
            active_workers: self.slots.iter().filter(|s| s.ready && !s.dead).count(),
            in_flight_jobs: self.slots.iter().filter(|s| s.busy.is_some()).count(),
            queued_jobs: self.queue.len() + self.world_queue.len() + self.mesh_queue.len(),
            completed_jobs: self.completed_jobs,
        }
    }

    /// Queues a forward job's request at `now`; returns its ticket.
    pub fn send(&mut self, request: Vec<u8>, now: f64) -> u64 {
        self.send_kind(JobKind::Forward, request, now)
    }

    /// Queues a job of `kind` at `now`; returns its ticket.
    pub fn send_kind(&mut self, kind: JobKind, request: Vec<u8>, now: f64) -> u64 {
        self.send_kind_with_affinity(kind, request, now, None)
    }

    /// Queues a job of `kind` at `now` with an optional spatial `affinity` key preferring
    /// `(affinity as usize) % self.workers()` when that worker slot is idle; returns its ticket.
    pub fn send_kind_with_affinity(
        &mut self,
        kind: JobKind,
        request: Vec<u8>,
        now: f64,
        affinity: Option<u64>,
    ) -> u64 {
        self.next_ticket += 1;
        let job = QueuedJob { ticket: self.next_ticket, queued_at: now, request, affinity };
        match kind {
            JobKind::Forward => self.queue.push_back(job),
            JobKind::World => self.world_queue.push_back(job),
            JobKind::Mesh => self.mesh_queue.push_back(job),
        }
        self.next_ticket
    }

    /// Cancels `ticket`, discarding any queued or completed answer.
    pub fn cancel(&mut self, ticket: u64) {
        self.answers.remove(&ticket);
        self.queue.retain(|j| j.ticket != ticket);
        self.world_queue.retain(|j| j.ticket != ticket);
        self.mesh_queue.retain(|j| j.ticket != ticket);
        if self.slots.iter().any(|s| s.busy.is_some_and(|(t, _, _)| t == ticket)) {
            self.cancelled.insert(ticket);
        }
    }

    /// Job `ticket`'s answer, when it has one (empty: the job was lost with its worker).
    pub fn take(&mut self, ticket: u64) -> Option<Vec<u8>> {
        self.answers.remove(&ticket)
    }

    /// The worker in `slot` says it is ready. A panic message left from before is dropped: it
    /// belongs to the worker that was in the slot.
    pub fn ready(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.ready = true;
            s.panic = None;
        }
    }

    /// The worker in `slot` answered job `ticket`: the slot's count of failures in a row starts
    /// again.
    pub fn answered(&mut self, slot: usize, ticket: u64, answer: Vec<u8>) {
        if let Some(s) = self.slots.get_mut(slot)
            && s.busy.is_some_and(|(t, _, _)| t == ticket)
        {
            s.busy = None;
            s.respawns = 0;
        }
        if !self.cancelled.remove(&ticket) {
            self.answers.insert(ticket, answer);
        }
        self.completed_jobs = self.completed_jobs.saturating_add(1);
    }

    /// The worker in `slot` says it is panicking, with the panic's message (it traps next).
    pub fn panicked(&mut self, slot: usize, message: String) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.panic = Some(message);
        }
    }

    /// The worker in `slot` failed at `now` with the browser's `message`: it is terminated, its
    /// job answered with nothing, the failure said, and the slot started again later or left
    /// empty past [`MAX_RESPAWNS`].
    pub fn failed(&mut self, slot: usize, message: &str, now: f64) -> Vec<Action> {
        let Some(s) = self.slots.get_mut(slot) else { return Vec::new() };
        let mut actions = vec![Action::Terminate(slot)];
        s.ready = false;
        s.holds.clear();
        s.worlds.clear();
        let lost = s.busy.take();
        let why = s.panic.take().unwrap_or_else(|| message.to_owned());
        let lost_kind = lost.map(|(_, kind, _)| kind);
        if let Some((ticket, _, request)) = lost {
            if !self.cancelled.remove(&ticket) {
                self.answers.insert(ticket, Vec::new());
            }
            self.poisoned.insert(request);
            self.died_in_job = true;
        }
        let what = if lost.is_some() { "the job it was computing is dropped" } else { "it held no job" };
        let then = if s.respawns < MAX_RESPAWNS {
            let wait = FIRST_BACKOFF_MS * 4f64.powi(s.respawns as i32);
            s.respawn_at = Some(now + wait);
            format!("a new worker takes its place in {:.0} s", wait / 1000.0)
        } else {
            s.dead = true;
            s.respawn_at = None;
            format!("it has failed {} times in a row and is not started again", MAX_RESPAWNS + 1)
        };
        let line = match lost_kind {
            Some(JobKind::World) => format!(
                "The world streaming worker {slot} failed ({why}): {what}; {then}. Chunks or lighting \
                 may stay stale; panning or reloading asks for them again."
            ),
            Some(JobKind::Mesh) => format!(
                "The world meshing worker {slot} failed ({why}): {what}; {then}. Some chunks may stay \
                 unmeshed until edited or reloaded."
            ),
            _ => format!(
                "The forward stage's worker {slot} failed ({why}): {what}; {then}. That scene's numbers \
                 stay stale; an edit asks for them again."
            ),
        };
        actions.push(Action::Say(line));
        actions
    }

    /// What to do at `now`: start again the workers whose wait is over, hand waiting jobs to
    /// ready workers, and, when the page may run jobs itself (the module's rules), run one here
    /// (at most one a frame). With every slot empty for good, the waiting jobs are answered with
    /// nothing.
    ///
    /// `held` says whether the page holds the mesh of a hash now (`cav_sim::assets::held`): a
    /// post carries, and the slot is recorded as sent, only the meshes the page has to send. One
    /// it lacks is asked for again with the next job that names it, so a mesh imported after a
    /// job that read its body as nothing still reaches the worker (S19's second review, J1).
    ///
    /// `has_world` says whether the caller currently holds serialized `WorldSpec` bytes for a world
    /// key (`cav_engine::world::wire::has_world`), ensuring `slot.worlds` only records cached
    /// worlds when the setup payload can actually be prepended.
    pub fn pump(
        &mut self,
        now: f64,
        held: &dyn Fn(&str) -> bool,
        has_world: &dyn Fn(u64) -> bool,
    ) -> Vec<Action> {
        let mut actions = Vec::new();
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if slot.respawn_at.is_some_and(|at| now >= at) {
                slot.respawn_at = None;
                slot.respawns += 1;
                slot.panic = None;
                actions.push(Action::Spawn(index));
            }
        }
        // A request a worker failed on is answered with nothing, not handed to the next worker
        // to fail on too (S4's third review, minor 1).
        let poisoned = &self.poisoned;
        let answers = &mut self.answers;
        let mut retain_unpoisoned = |queue: &mut VecDeque<QueuedJob>| {
            queue.retain(|job| {
                let keep = !poisoned.contains(&fingerprint(&job.request));
                if !keep {
                    answers.insert(job.ticket, Vec::new());
                }
                keep
            });
        };
        retain_unpoisoned(&mut self.queue);
        retain_unpoisoned(&mut self.mesh_queue);
        retain_unpoisoned(&mut self.world_queue);
        if !self.queue.is_empty() || !self.mesh_queue.is_empty() || !self.world_queue.is_empty() {
            let ready_slots = self.slots.iter().filter(|s| s.ready).count();
            let mut busy_ready = self.slots.iter().filter(|s| s.ready && s.busy.is_some()).count();
            let mut idle_slots: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| (s.ready && s.busy.is_none()).then_some(i))
                .collect();
            let slot_count = self.slots.len();
            while !idle_slots.is_empty() {
                let (kind, job, index) = if let Some(job) = self.queue.pop_front() {
                    busy_ready += 1;
                    (JobKind::Forward, job, idle_slots.remove(0))
                } else if ready_slots < 2 || busy_ready < ready_slots - 1 {
                    let first_world = self.prefer_world_next;
                    let picked = if first_world {
                        self.world_queue
                            .pop_front()
                            .map(|j| (JobKind::World, j))
                            .or_else(|| self.mesh_queue.pop_front().map(|j| (JobKind::Mesh, j)))
                    } else {
                        self.mesh_queue
                            .pop_front()
                            .map(|j| (JobKind::Mesh, j))
                            .or_else(|| self.world_queue.pop_front().map(|j| (JobKind::World, j)))
                    };
                    if let Some((kind, job)) = picked {
                        busy_ready += 1;
                        self.prefer_world_next = matches!(kind, JobKind::Mesh);
                        let slot_pos = job
                            .affinity
                            .map(|key| (key as usize) % slot_count)
                            .and_then(|pref| idle_slots.iter().position(|&s| s == pref))
                            .unwrap_or(0);
                        (kind, job, idle_slots.remove(slot_pos))
                    } else {
                        break;
                    }
                } else {
                    break;
                };
                let QueuedJob { ticket, request, .. } = job;
                let slot = &mut self.slots[index];
                slot.busy = Some((ticket, kind, fingerprint(&request)));
                let (assets, world_hash) = match kind {
                    JobKind::Forward => {
                        let assets: Vec<String> = cav_engine::forward::wire::needs(&request)
                            .into_iter()
                            .filter(|hash| !slot.holds.contains(hash) && held(hash))
                            .collect();
                        slot.holds.extend(assets.iter().cloned());
                        (assets, None)
                    }
                    JobKind::World => {
                        let world_hash = cav_engine::world::wire::needs_world(&request).filter(|hash| {
                            if let Some(pos) = slot.worlds.iter().position(|h| h == hash) {
                                let hit = slot.worlds.remove(pos).expect("valid index");
                                slot.worlds.push_back(hit);
                                false
                            } else if has_world(*hash) {
                                while slot.worlds.len() >= MAX_SLOT_WORLDS {
                                    slot.worlds.pop_front();
                                }
                                slot.worlds.push_back(*hash);
                                true
                            } else {
                                false
                            }
                        });
                        (Vec::new(), world_hash)
                    }
                    JobKind::Mesh => (Vec::new(), None),
                };
                actions.push(Action::Post { slot: index, ticket, kind, request, assets, world_hash });
            }
        }
        // Every slot empty for good after a worker died in a job: no worker will come and the
        // page may not run jobs itself, so every waiting job is answered with nothing. (Workers
        // that never loaded leave the page's own fallback below: S4's third review, K1.)
        if self.died_in_job && self.slots.iter().all(|s| s.dead) {
            if (!self.queue.is_empty() || !self.mesh_queue.is_empty() || !self.world_queue.is_empty())
                && !self.said_empty
            {
                self.said_empty = true;
                actions.push(Action::Say(
                    "Every forward worker has failed: the scene's numbers are not computed in this page. Reload \
                     the page to start again."
                        .into(),
                ));
            }
            for job in self.queue.drain(..).chain(self.mesh_queue.drain(..)).chain(self.world_queue.drain(..))
            {
                self.answers.insert(job.ticket, Vec::new());
            }
            return actions;
        }
        let none_ready = self.slots.iter().all(|s| !s.ready);
        let oldest_since = [self.queue.front(), self.mesh_queue.front(), self.world_queue.front()]
            .into_iter()
            .flatten()
            .map(|j| j.queued_at)
            .min_by(f64::total_cmp);
        let waited = oldest_since.is_some_and(|since| now - since >= READY_WITHIN_MS);
        if none_ready && waited && !self.died_in_job && now >= self.local_after {
            let (kind, job) = if let Some(j) = self.queue.pop_front() {
                (JobKind::Forward, j)
            } else if let Some(j) = self.mesh_queue.pop_front() {
                (JobKind::Mesh, j)
            } else {
                let j = self.world_queue.pop_front().expect("a job waits");
                (JobKind::World, j)
            };
            if self.poisoned.contains(&fingerprint(&job.request)) {
                // (Not reached while no worker has died in a job; kept as the rule's own guard.)
                self.answers.insert(job.ticket, Vec::new());
            } else {
                // Until it is reported done, no other: a pump within the job's own frame runs none.
                self.local_after = f64::INFINITY;
                actions.push(Action::RunHere { ticket: job.ticket, kind, request: job.request });
            }
        }
        actions
    }

    /// The page ran job `ticket` itself and it ended at `now` with `answer`.
    pub fn ran_here(&mut self, ticket: u64, answer: Vec<u8>, now: f64) {
        if !self.cancelled.remove(&ticket) {
            self.answers.insert(ticket, answer);
        }
        self.completed_jobs = self.completed_jobs.saturating_add(1);
        self.local_after = now + LOCAL_GAP_MS;
    }

    /// A post to the worker in `slot` failed at `now`: the job goes back to the front of the
    /// queue, and the worker is taken as failed (terminated and started again later), so that a
    /// post that always fails is not tried once a frame (S4's second review, minor 11).
    pub fn not_posted(&mut self, slot: usize, ticket: u64, request: Vec<u8>, now: f64) -> Vec<Action> {
        self.not_posted_kind(slot, ticket, JobKind::Forward, request, now)
    }

    /// Same as [`Self::not_posted`] for an explicit [`JobKind`].
    pub fn not_posted_kind(
        &mut self,
        slot: usize,
        ticket: u64,
        kind: JobKind,
        request: Vec<u8>,
        now: f64,
    ) -> Vec<Action> {
        if let Some(s) = self.slots.get_mut(slot)
            && s.busy.is_some_and(|(t, _, _)| t == ticket)
        {
            s.busy = None;
        }
        // Not tried again: a request that cannot be posted is answered with nothing next pump
        // (S4's third review, minor 2).
        self.poisoned.insert(fingerprint(&request));
        let job = QueuedJob { ticket, queued_at: now, request, affinity: None };
        match kind {
            JobKind::Forward => self.queue.push_front(job),
            JobKind::World => self.world_queue.push_front(job),
            JobKind::Mesh => self.mesh_queue.push_front(job),
        }
        self.failed(slot, "a job could not be posted to it", now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the page's side of `actions` as a page would: each worker started, nothing more.
    fn spawns(actions: &[Action]) -> Vec<usize> {
        actions.iter().filter_map(|a| if let Action::Spawn(s) = a { Some(*s) } else { None }).collect()
    }

    #[test]
    fn a_failing_worker_is_started_again_a_bounded_number_of_times() {
        let (mut lane, start) = Lane::new();
        assert_eq!(spawns(&start), [0, 1]);
        // Worker 0 fails as soon as it is started (its script will not load), again and again.
        let mut now = 0.0;
        let mut started_again = Vec::new();
        for _ in 0..20 {
            let said = lane.failed(0, "Script error", now);
            assert_eq!(said[0], Action::Terminate(0));
            // The page is pumped every frame for a minute: the slot is started at most once.
            let mut spawned = Vec::new();
            for _ in 0..3600 {
                now += 1000.0 / 60.0;
                spawned.extend(spawns(&lane.pump(now, &any, &any_world)));
                if !spawned.is_empty() {
                    break;
                }
            }
            if spawned.is_empty() {
                break;
            }
            started_again.push(now);
        }
        assert_eq!(started_again.len(), MAX_RESPAWNS as usize, "{started_again:?}");
        // Each wait four times the one before (1, 4, 16 s, to a frame).
        let gaps: Vec<f64> = started_again.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.iter().zip([4000.0, 16000.0]).all(|(g, want)| (g - want).abs() < 40.0), "{gaps:?}");
        // Its last failure says it is not started again; worker 1 was never touched.
        let last = lane.failed(0, "Script error", now);
        assert!(matches!(&last[1], Action::Say(text) if text.contains("is not started again")), "{last:?}");
        assert!(spawns(&lane.pump(now + 1e7, &any, &any_world)).is_empty());
        // Control: a slot that has not failed is never started again.
        assert!(!started_again.is_empty() && lane.slots[1].respawns == 0);
    }

    /// A page that holds every mesh a job names (the tests that are not about meshes).
    fn any(_: &str) -> bool {
        true
    }

    /// A page that holds every serialized world spec (for tests that are not about absent specs).
    fn any_world(_: u64) -> bool {
        true
    }

    /// Whether `actions` run anything on the page.
    fn runs_here(actions: &[Action]) -> bool {
        actions.iter().any(|x| matches!(x, Action::RunHere { .. }))
    }

    /// The held meshes a pump's posts send first, by slot.
    fn sent(actions: &[Action]) -> Vec<(usize, Vec<String>)> {
        actions
            .iter()
            .filter_map(|a| {
                if let Action::Post { slot, assets, .. } = a { Some((*slot, assets.clone())) } else { None }
            })
            .collect()
    }

    #[test]
    fn a_held_mesh_goes_to_each_worker_once() {
        // S19's review, I4: a job whose scene names a held mesh is posted with it to a worker that
        // has not been sent it; the next such job to the same worker without it; a worker started
        // again after a failure gets it again. Control: a job naming no mesh sends none.
        use cav_core::voxel::mesh::{box_mesh, to_stl};
        use cav_engine::forward::wire;
        let (v, t) = box_mesh(cav_core::Vec3::ZERO, cav_core::Vec3::new(0.5, 0.5, 1.0));
        let (hash, _) = cav_sim::assets::hold("lane.stl", &to_stl(&v, &t)).unwrap();
        let mut spec = cav_sim::dev::point();
        let mut shape = cav_sim::ShapeSpec::new(
            cav_sim::ShapeKind::Mesh { file: "lane.stl".into(), scale: 1.0, hash: Some(hash.clone()) },
            0.25,
            1,
        );
        shape.material = Some("steel".into());
        spec.bodies.push(cav_sim::BodySpec::shaped(
            "lane",
            1.0,
            shape,
            cav_sim::Motion::Static { position: [2.0; 3] },
        ));
        let job = || wire::reading_request(&spec, cav_core::time::Time::from_seconds(1.0));
        // The page's own answer: what its store holds.
        let held = |hash: &str| cav_sim::assets::held(hash).is_some();
        let (mut lane, _) = Lane::new();
        lane.ready(0);
        let first = lane.send(job(), 0.0);
        assert_eq!(sent(&lane.pump(0.0, &held, &any_world)), [(0, vec![hash.clone()])]);
        lane.answered(0, first, vec![]);
        let second = lane.send(job(), 1.0);
        assert_eq!(sent(&lane.pump(1.0, &held, &any_world)), [(0, vec![])], "worker 0 holds it already");
        lane.answered(0, second, vec![]);
        let plain = lane.send(
            wire::reading_request(&cav_sim::dev::point(), cav_core::time::Time::from_seconds(1.0)),
            2.0,
        );
        assert_eq!(
            sent(&lane.pump(2.0, &held, &any_world)),
            [(0, vec![])],
            "the control: nothing named, nothing sent"
        );
        lane.answered(0, plain, vec![]);
        // Worker 0 fails and is started again: the new one has nothing.
        lane.failed(0, "RuntimeError: unreachable", 3.0);
        let _ = lane.pump(3.0 + FIRST_BACKOFF_MS, &held, &any_world);
        lane.ready(0);
        lane.send(job(), 5000.0);
        assert_eq!(sent(&lane.pump(5000.0, &held, &any_world)), [(0, vec![hash])]);
    }

    #[test]
    fn a_mesh_the_page_lacks_is_not_recorded_as_sent() {
        // S19's second review, J1(b): a scene names a mesh the page does not hold (a body added
        // by a command, a link, a journal from another session). The job is posted with nothing
        // before it and the worker is NOT recorded as holding the mesh; once the page holds it
        // (the file dropped or imported again), the next job carries it. Control: recorded on
        // posting whatever was sent (the code before), the second post carried nothing and the
        // towers never read the body.
        use cav_engine::forward::wire;
        let hash = "0123456789abcdef".to_owned();
        let mut spec = cav_sim::dev::point();
        let mut shape = cav_sim::ShapeSpec::new(
            cav_sim::ShapeKind::Mesh { file: "absent.stl".into(), scale: 1.0, hash: Some(hash.clone()) },
            0.25,
            1,
        );
        shape.material = Some("steel".into());
        spec.bodies.push(cav_sim::BodySpec::shaped(
            "absent",
            1.0,
            shape,
            cav_sim::Motion::Static { position: [2.0; 3] },
        ));
        let job = || wire::reading_request(&spec, cav_core::time::Time::from_seconds(1.0));
        assert_eq!(wire::needs(&job()), std::slice::from_ref(&hash));
        let (mut lane, _) = Lane::new();
        lane.ready(0);
        let first = lane.send(job(), 0.0);
        assert_eq!(sent(&lane.pump(0.0, &|_| false, &any_world)), [(0, vec![])], "nothing to send");
        assert!(lane.slots[0].holds.is_empty(), "and nothing recorded as sent");
        lane.answered(0, first, vec![]);
        let second = lane.send(job(), 1.0);
        assert_eq!(
            sent(&lane.pump(1.0, &any, &any_world)),
            [(0, vec![hash.clone()])],
            "held now: it is sent"
        );
        lane.answered(0, second, vec![]);
        // And then once only, as any mesh.
        lane.send(job(), 2.0);
        assert_eq!(sent(&lane.pump(2.0, &any, &any_world)), [(0, vec![])]);
        assert!(lane.slots[0].holds.contains(&hash));
    }

    #[test]
    fn a_request_that_failed_a_worker_is_never_run_on_the_page() {
        // S4's second review, J2: a request that panics fails worker 0; asked again, worker 1;
        // then neither is ready (backing off). In a page a panic aborts the module, so the page
        // must not run it itself, however long it waits.
        let (mut lane, _) = Lane::new();
        lane.ready(0);
        lane.ready(1);
        let poison = vec![7, 7, 7];
        let first = lane.send(poison.clone(), 0.0);
        assert!(matches!(lane.pump(0.0, &any, &any_world)[..], [Action::Post { slot: 0, .. }]));
        lane.failed(0, "RuntimeError: unreachable", 1.0);
        assert_eq!(lane.take(first), Some(Vec::new()));
        // Asked again, it is not handed to worker 1 either (the third review's minor 1): it is
        // answered with nothing. Worker 1 then fails on its own (holding no job).
        let again = lane.send(poison.clone(), 2.0);
        assert!(!lane.pump(2.0, &any, &any_world).iter().any(|a| matches!(a, Action::Post { .. })));
        assert_eq!(lane.take(again), Some(Vec::new()));
        lane.failed(1, "RuntimeError: unreachable", 3.0);
        let third = lane.send(poison, 4.0);
        let other = lane.send(vec![1], 4.0);
        // A minute of frames, the workers started again but never ready: nothing runs here.
        let mut now = 4.0;
        for _ in 0..3600 {
            now += 1000.0 / 60.0;
            assert!(!runs_here(&lane.pump(now, &any, &any_world)), "at {now} ms");
        }
        assert_eq!(lane.take(third), Some(Vec::new()), "the poisoned request is answered with nothing");
        assert_eq!(lane.take(other), None, "the other waits for a worker");
        // Control: in a page whose workers never loaded, a request is run here once it has waited.
        let (mut fresh, _) = Lane::new();
        fresh.failed(0, "Script error", 0.0);
        fresh.failed(1, "Script error", 0.0);
        fresh.send(vec![1], 0.0);
        assert!(runs_here(&fresh.pump(READY_WITHIN_MS, &any, &any_world)));
    }

    #[test]
    fn a_worker_that_answers_starts_its_count_again_and_empty_slots_answer_nothing() {
        // S4's second review, J2(b): failures spread over a long session, each slot answering
        // between them, never leave the slot empty for good.
        let (mut lane, _) = Lane::new();
        let mut now = 0.0;
        for round in 0..10u8 {
            lane.ready(0);
            let job = lane.send(vec![round], now);
            lane.pump(now, &any, &any_world);
            lane.answered(0, job, vec![1]);
            lane.failed(0, "Script error", now);
            now += 20_000.0;
            assert_eq!(spawns(&lane.pump(now, &any, &any_world)), [0], "round {round}: started again");
        }
        // Control: failing in a row with no answer between empties the slot after MAX_RESPAWNS.
        for _ in 0..=MAX_RESPAWNS {
            lane.failed(1, "Script error", now);
            now += 20_000.0;
            lane.pump(now, &any, &any_world);
        }
        assert!(lane.slots[1].dead && !lane.slots[0].dead);
        // With every slot empty for good after a worker died holding a job, a waiting job is
        // answered with nothing, and that is said.
        lane.ready(0);
        let held = lane.send(vec![9], now);
        lane.pump(now, &any, &any_world);
        for _ in 0..=MAX_RESPAWNS {
            lane.failed(0, "RuntimeError: unreachable", now);
            now += 20_000.0;
            lane.pump(now, &any, &any_world);
        }
        assert_eq!(lane.take(held), Some(Vec::new()));
        let job = lane.send(vec![5], now);
        let said = lane.pump(now, &any, &any_world);
        assert_eq!(lane.take(job), Some(Vec::new()));
        assert!(
            said.iter().any(|a| matches!(a, Action::Say(t) if t.contains("Every forward worker has failed")))
        );
    }

    #[test]
    fn workers_that_never_load_leave_the_page_computing() {
        // S4's third review, K1: both slots fail MAX_RESPAWNS + 1 times holding no job (the
        // worker's script never loads): every slot is empty for good, and the page still runs the
        // jobs itself.
        let run = |held_a_job: bool| {
            let (mut lane, _) = Lane::new();
            let mut now = 0.0;
            if held_a_job {
                lane.ready(1);
                lane.send(vec![1], now);
                lane.pump(now, &any, &any_world);
            }
            for _ in 0..=MAX_RESPAWNS {
                for slot in 0..WORKERS {
                    lane.failed(slot, "Script error", now);
                }
                now += 20_000.0;
                lane.pump(now, &any, &any_world);
            }
            assert!(lane.slots.iter().all(|s| s.dead));
            let job = lane.send(vec![2], now);
            let ran = runs_here(&lane.pump(now + READY_WITHIN_MS, &any, &any_world));
            (ran, lane.take(job))
        };
        assert_eq!(run(false), (true, None), "the page runs it (its answer comes from `ran_here`)");
        // Control: one failure holding a job, and nothing is run here: the job is answered with
        // nothing.
        assert_eq!(run(true), (false, Some(Vec::new())));
    }

    #[test]
    fn a_failed_request_is_not_handed_to_the_next_worker() {
        // S4's third review, minors 1 and 2: asked again, a request that killed worker 0 is
        // answered with nothing, not posted to worker 1; nor is one that could not be posted.
        let (mut lane, _) = Lane::new();
        lane.ready(0);
        lane.ready(1);
        let first = lane.send(vec![7], 0.0);
        lane.pump(0.0, &any, &any_world);
        lane.failed(0, "RuntimeError: unreachable", 1.0);
        assert_eq!(lane.take(first), Some(Vec::new()));
        let again = lane.send(vec![7], 2.0);
        let other = lane.send(vec![8], 2.0);
        let posted = lane.pump(2.0, &any, &any_world);
        assert!(
            matches!(posted[..], [Action::Post { slot: 1, ticket, .. }] if ticket == other),
            "{posted:?}"
        );
        assert_eq!(lane.take(again), Some(Vec::new()));
        // A post that fails: the request is not tried again.
        let lost = lane.send(vec![6], 3.0);
        lane.ready(0);
        let posted = lane.pump(3.0, &any, &any_world);
        assert!(matches!(posted[..], [Action::Post { slot: 0, ticket, .. }] if ticket == lost));
        lane.not_posted(0, lost, vec![6], 3.0);
        lane.pump(4.0, &any, &any_world);
        assert_eq!(lane.take(lost), Some(Vec::new()));
    }

    #[test]
    fn the_page_runs_jobs_when_no_worker_has_loaded_and_takes_them_back() {
        let (mut lane, _) = Lane::new();
        // Neither worker loads (offline, a refused script): they fail holding no job.
        lane.failed(0, "Script error", 10.0);
        lane.failed(1, "Script error", 10.0);
        let b = lane.send(vec![2], 20.0);
        let c = lane.send(vec![3], 20.0);
        // Control: before the wait is over, nothing runs here.
        assert!(
            !lane
                .pump(20.0 + READY_WITHIN_MS - 1.0, &any, &any_world)
                .iter()
                .any(|x| matches!(x, Action::RunHere { .. }))
        );
        // Past it (the new workers were started but have not said ready): the page runs one, and
        // only one in its frame (S4's review, minor 9).
        let now = 20.0 + READY_WITHIN_MS;
        let first = lane.pump(now, &any, &any_world);
        let ran: Vec<u64> = first
            .iter()
            .filter_map(|x| if let Action::RunHere { ticket, .. } = x { Some(*ticket) } else { None })
            .collect();
        assert_eq!(ran, [b]);
        assert!(
            !lane.pump(now + 1.0, &any, &any_world).iter().any(|x| matches!(x, Action::RunHere { .. })),
            "one a frame"
        );
        lane.ran_here(b, vec![9], now + 5.0);
        assert!(
            !lane.pump(now + 6.0, &any, &any_world).iter().any(|x| matches!(x, Action::RunHere { .. })),
            "not in the same frame"
        );
        assert_eq!(lane.take(b), Some(vec![9]));
        // A worker that comes back takes the jobs again: the page runs no more.
        lane.ready(1);
        let back = lane.pump(now + 100.0, &any, &any_world);
        assert!(matches!(back[..], [Action::Post { slot: 1, ticket, .. }] if ticket == c), "{back:?}");
    }

    #[test]
    fn a_worker_s_panic_message_is_said() {
        let (mut lane, _) = Lane::new();
        lane.ready(0);
        let job = lane.send(vec![1], 0.0);
        lane.pump(0.0, &any, &any_world);
        // The worker posts its panic's message, then traps; the trap's words are not the news.
        lane.panicked(0, "index out of bounds at crates/cav-sim/src/read.rs:12".into());
        let said = lane.failed(0, "RuntimeError: unreachable", 1.0);
        let Action::Say(text) = &said[1] else { panic!("{said:?}") };
        assert!(text.contains("index out of bounds") && !text.contains("unreachable"), "{text}");
        assert!(text.contains("the job it was computing is dropped"));
        assert_eq!(lane.take(job), Some(Vec::new()));
        // Control: with no panic sent, the browser's own message is said.
        let said = lane.failed(1, "Script error", 2.0);
        assert!(
            matches!(&said[1], Action::Say(t) if t.contains("Script error") && t.contains("it held no job"))
        );
    }

    #[test]
    fn multi_worker_lane_scales_slots_prioritizes_forward_and_caches_world_once() {
        let (mut lane, spawns) = Lane::with_workers(4);
        assert_eq!(spawns, vec![Action::Spawn(0), Action::Spawn(1), Action::Spawn(2), Action::Spawn(3)]);
        assert_eq!(lane.workers(), 4);
        for slot in 0..4 {
            lane.ready(slot);
        }

        // Build real `cav_engine::world::wire` requests so `needs_world` extracts `0xCAFE` / `0xBEEF`.
        let key0 = cav_core::voxel::world::ChunkKey::new(0, 0, 0);
        let req_world = |hash| cav_engine::world::wire::make_request(hash, true, 3, (0, key0));

        // Queue world jobs first, then forward job; forward jobs take priority when dispatching.
        let w1 = lane.send_kind(JobKind::World, req_world(0xCAFE), 0.0);
        let w2 = lane.send_kind(JobKind::World, req_world(0xCAFE), 0.0);
        let fwd = lane.send(vec![1], 0.0);
        let actions = lane.pump(0.0, &any, &any_world);
        assert_eq!(actions.len(), 3);
        assert!(matches!(
            actions[0],
            Action::Post { slot: 0, kind: JobKind::Forward, ticket, .. } if ticket == fwd
        ));
        assert!(matches!(
            actions[1],
            Action::Post { slot: 1, kind: JobKind::World, ticket, world_hash: Some(0xCAFE), .. }
                if ticket == w1
        ));
        assert!(matches!(
            actions[2],
            Action::Post { slot: 2, kind: JobKind::World, ticket, world_hash: Some(0xCAFE), .. }
                if ticket == w2
        ));

        // Slot 1 completes its first world job, so its LRU caches `0xCAFE` and doesn't re-ask!
        lane.answered(1, w1, vec![42]);
        assert_eq!(lane.take(w1), Some(vec![42]));
        let w3 = lane.send_kind(JobKind::World, req_world(0xCAFE), 1.0);
        let next = lane.pump(1.0, &any, &any_world);
        assert!(
            matches!(
                next[..],
                [Action::Post { slot: 1, kind: JobKind::World, ticket, world_hash: None, .. }]
                    if ticket == w3
            ),
            "{next:?}"
        );

        // Cancelling an already queued world job drops it cleanly before dispatch.
        let cancelled = lane.send_kind(JobKind::World, req_world(0xBEEF), 2.0);
        lane.cancel(cancelled);
        assert!(lane.take(cancelled).is_none());
        let after_cancel = lane.pump(2.0, &any, &any_world);
        assert!(
            !after_cancel.iter().any(|a| matches!(a, Action::Post { ticket, .. } if *ticket == cancelled))
        );
        lane.answered(0, fwd, vec![]);
        lane.answered(1, w3, vec![]);
        lane.answered(2, w2, vec![]);

        // `has_world == false` must NOT record `0xBEEF` in `slot.worlds` or set `world_hash: Some(...)`.
        let absent = lane.send_kind(JobKind::World, req_world(0xBEEF), 3.0);
        let p_absent = lane.pump(3.0, &any, &|_| false);
        assert!(
            matches!(p_absent[..], [Action::Post { slot: 0, ticket, world_hash: None, .. }] if ticket == absent),
            "{p_absent:?}"
        );
        lane.answered(0, absent, vec![]);
        let now_present = lane.send_kind(JobKind::World, req_world(0xBEEF), 4.0);
        let p_present = lane.pump(4.0, &any, &any_world);
        assert!(
            matches!(
                p_present[..],
                [Action::Post { slot: 0, ticket, world_hash: Some(0xBEEF), .. }] if ticket == now_present
            ),
            "{p_present:?}"
        );
        lane.answered(0, now_present, vec![]);

        // When 4 workers are ready, at most `4 - 1 = 3` concurrent World jobs are dispatched so
        // at least 1 slot remains free for a latency-sensitive Forward job.
        let mut w_burst = Vec::new();
        for i in 0..4u8 {
            w_burst.push(lane.send_kind(JobKind::World, req_world(0xBEEF), 5.0 + f64::from(i)));
        }
        let burst_actions = lane.pump(5.0, &any, &any_world);
        assert_eq!(burst_actions.len(), 3, "at least 1 ready worker must stay free for Forward");
        let urgent_fwd = lane.send(vec![99], 6.0);
        let fwd_actions = lane.pump(6.0, &any, &any_world);
        assert!(
            matches!(
                fwd_actions[..],
                [Action::Post { slot: 3, kind: JobKind::Forward, ticket, .. }] if ticket == urgent_fwd
            ),
            "{fwd_actions:?}"
        );

        // A worker failing on a World job emits world-specific wording (still keeping "dropped").
        let failed_world = lane.failed(0, "worker trap", 7.0);
        let Action::Say(msg) = &failed_world[1] else { panic!("{failed_world:?}") };
        assert!(msg.contains("world streaming worker"), "{msg}");
        assert!(msg.contains("the job it was computing is dropped"), "{msg}");
    }

    #[test]
    fn mesh_jobs_respect_forward_priority_and_reserve_slot() {
        let (mut lane, _) = Lane::with_workers(4);
        for slot in 0..4 {
            lane.ready(slot);
        }
        // Queue world, mesh, and forward jobs together:
        // Forward takes priority, then World and Mesh alternate fairly while reserving 1 slot for Forward.
        let w0 = lane.send_kind(JobKind::World, vec![10], 0.0);
        let m0 = lane.send_kind(JobKind::Mesh, vec![20], 0.0);
        let m1 = lane.send_kind(JobKind::Mesh, vec![21], 0.0);
        let m2 = lane.send_kind(JobKind::Mesh, vec![22], 0.0);
        let fwd = lane.send(vec![1], 0.0);
        let actions = lane.pump(0.0, &any, &any_world);
        assert_eq!(actions.len(), 3, "1 Forward + 2 bg jobs (slot 3 reserved for urgent Forward)");
        assert!(matches!(
            actions[0],
            Action::Post { slot: 0, kind: JobKind::Forward, ticket, world_hash: None, .. } if ticket == fwd
        ));
        assert!(matches!(
            actions[1],
            Action::Post { slot: 1, kind: JobKind::World, ticket, world_hash: None, .. } if ticket == w0
        ));
        assert!(matches!(
            actions[2],
            Action::Post { slot: 2, kind: JobKind::Mesh, ticket, world_hash: None, .. } if ticket == m0
        ));

        // Urgent Forward job claims reserved slot 3 immediately.
        let urgent = lane.send(vec![2], 1.0);
        let next = lane.pump(1.0, &any, &any_world);
        assert!(matches!(
            next[..],
            [Action::Post { slot: 3, kind: JobKind::Forward, ticket, .. }] if ticket == urgent
        ));

        // Cancelling a queued Mesh job drops it before dispatch; once slot 0 (`fwd`) and slot 2
        // (`m0`) finish, slot 0 takes `m1` while slot 2 stays reserved for urgent `Forward`.
        lane.cancel(m2);
        lane.answered(0, fwd, vec![]);
        lane.answered(2, m0, vec![99]);
        assert_eq!(lane.take(m0), Some(vec![99]));
        let after_cancel = lane.pump(2.0, &any, &any_world);
        assert!(matches!(
            after_cancel[..],
            [Action::Post { slot: 0, kind: JobKind::Mesh, ticket, .. }] if ticket == m1
        ));

        // Neither World nor Mesh can starve under heavy backlog of the other.
        lane.answered(1, w0, vec![]);
        lane.answered(3, urgent, vec![]);
        let heavy_mesh_0 = lane.send_kind(JobKind::Mesh, vec![30], 3.0);
        let heavy_mesh_1 = lane.send_kind(JobKind::Mesh, vec![31], 3.0);
        let heavy_mesh_2 = lane.send_kind(JobKind::Mesh, vec![32], 3.0);
        let world_under_load = lane.send_kind(JobKind::World, vec![40], 3.0);
        let world_under_load_2 = lane.send_kind(JobKind::World, vec![41], 3.0);
        let balanced = lane.pump(3.0, &any, &any_world);
        let world_dispatched =
            balanced.iter().filter(|a| matches!(a, Action::Post { kind: JobKind::World, .. })).count();
        let mesh_dispatched =
            balanced.iter().filter(|a| matches!(a, Action::Post { kind: JobKind::Mesh, .. })).count();
        assert!(world_dispatched >= 1 && mesh_dispatched >= 1, "{balanced:?}");
        for (slot, t) in [
            (1, heavy_mesh_0),
            (3, heavy_mesh_1),
            (1, heavy_mesh_2),
            (2, world_under_load),
            (3, world_under_load_2),
        ] {
            let _ = (slot, t);
        }

        // Worker failure during a Mesh job emits meshing wording and drops the job cleanly.
        let failed_mesh = lane.failed(0, "oom", 4.0);
        assert_eq!(lane.take(m1), Some(Vec::new()));
        let Action::Say(msg) = &failed_mesh[1] else { panic!("{failed_mesh:?}") };
        assert!(msg.contains("world meshing worker"), "{msg}");
        assert!(msg.contains("the job it was computing is dropped"), "{msg}");
    }

    #[test]
    fn lane_stats_track_workers_in_flight_queued_and_completed() {
        let (mut lane, _) = Lane::with_workers(3);
        assert_eq!(
            lane.stats(),
            LaneStats { workers: 3, active_workers: 0, in_flight_jobs: 0, queued_jobs: 0, completed_jobs: 0 }
        );
        lane.ready(0);
        lane.ready(1);
        let j1 = lane.send(vec![1], 0.0);
        let j2 = lane.send(vec![2], 0.0);
        let _j3 = lane.send(vec![3], 0.0);
        assert_eq!(lane.stats().queued_jobs, 3);
        lane.pump(0.0, &any, &any_world);
        assert_eq!(
            lane.stats(),
            LaneStats { workers: 3, active_workers: 2, in_flight_jobs: 2, queued_jobs: 1, completed_jobs: 0 }
        );
        lane.answered(0, j1, vec![9]);
        lane.answered(1, j2, vec![8]);
        assert_eq!(
            lane.stats(),
            LaneStats { workers: 3, active_workers: 2, in_flight_jobs: 0, queued_jobs: 1, completed_jobs: 2 }
        );
    }

    #[test]
    fn spatial_affinity_routes_to_warm_worker_and_falls_back_when_busy() {
        use cav_core::voxel::world::ChunkKey;
        use cav_engine::world::wire;

        let (mut lane, _) = Lane::with_workers(4);
        for slot in 0..4 {
            lane.ready(slot);
        }

        // An L2 brick and its L1/L0 descendants share the exact same spatial affinity key.
        let l2_key = ChunkKey::new(1, -2, 0);
        let l1_child = ChunkKey::new(2, -4, 0);
        let l0_child = ChunkKey::new(5, -7, 1);
        let req_l2 = wire::cut_error_with_brick_request(0xABCD, 4, (2, l2_key));
        let req_l1 = wire::cut_error_with_brick_request(0xABCD, 4, (1, l1_child));
        let req_l0 = wire::make_request(0xABCD, true, 4, (0, l0_child));

        let aff_l2 = wire::request_affinity(&req_l2).expect("L2 affinity");
        let aff_l1 = wire::request_affinity(&req_l1).expect("L1 affinity");
        let aff_l0 = wire::request_affinity(&req_l0).expect("L0 affinity");
        assert_eq!(aff_l2, aff_l1, "L1 child must share L2 ancestor affinity");
        assert_eq!(aff_l2, aff_l0, "L0 child must share L2 ancestor affinity");

        // Pick an explicit affinity targeting slot 2 (not slot 0!) so we prove routing isn't index-0 default.
        let preferred_slot = 2usize;
        let t1 = lane.send_kind_with_affinity(JobKind::World, vec![1], 0.0, Some(preferred_slot as u64));
        let first = lane.pump(0.0, &any, &any_world);
        assert!(
            matches!(first[..], [Action::Post { slot, ticket, .. }] if slot == preferred_slot && ticket == t1),
            "idle preferred worker {preferred_slot} must be chosen: {first:?}"
        );

        // Second job with the SAME affinity while slot 2 is still busy must immediately fall back to
        // an idle worker (`slot 0`) so workers never sit idle.
        let t2 = lane.send_kind_with_affinity(JobKind::World, vec![2], 1.0, Some(preferred_slot as u64));
        let fallback = lane.pump(1.0, &any, &any_world);
        assert!(
            matches!(fallback[..], [Action::Post { slot, ticket, .. }] if slot != preferred_slot && ticket == t2),
            "busy preferred worker must fall back to an idle worker: {fallback:?}"
        );

        // Once slot 2 finishes `t1`, a third sibling job routes right back to warm slot 2.
        lane.answered(preferred_slot, t1, vec![99]);
        let t3 = lane.send_kind_with_affinity(JobKind::World, vec![3], 2.0, Some(preferred_slot as u64));
        let warm_hit = lane.pump(2.0, &any, &any_world);
        assert!(
            matches!(warm_hit[..], [Action::Post { slot, ticket, .. }] if slot == preferred_slot && ticket == t3),
            "warm preferred worker must reclaim affinity once idle: {warm_hit:?}"
        );
    }
}
