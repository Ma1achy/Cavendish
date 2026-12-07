//! The dynamics stage: the engine's cache of what [`cav_sim::dynamics`] made of the scene (S7,
//! `docs/slices/S7.md` §2).
//!
//! The stage is **keyed**, not scheduled: [`Dynamics::refresh`] asks [`cav_sim::dynamics::key_of`]
//! for the hash of everything that can change the run, and runs it again only when that hash is
//! not the one the kept run was made under. An edit that cannot move a body with `contact` (a
//! tower, a name, a body without `contact`) therefore costs the stage nothing, and a scene with
//! no `contact` at all never runs it: [`Dynamics::runs`] stays 0, which row U3 tests.
//!
//! Until TASK-S7-01 adds the solver the run is [`cav_sim::dynamics::run`]'s report with no
//! tracks, so a body with `contact` reads as it did without; the stage says so in the log when it
//! runs. It is computed on the calling thread, because it computes nothing yet; the solver's run
//! is long and moves onto the workers the way the forward stage's did (TASK-S7-12), with this
//! struct's key and counter unchanged.

use std::sync::Arc;

use cav_sim::SceneSpec;
use cav_sim::dynamics::{ContactRole, DynKey, DynTracks};

/// What the engine holds of the dynamics: the key and report of the last run, and how many runs
/// there have been since the engine started.
#[derive(Clone, Debug, Default)]
pub struct Dynamics {
    key: Option<DynKey>,
    tracks: Option<Arc<DynTracks>>,
    runs: u64,
}

impl Dynamics {
    /// A stage that has run nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// How many times the dynamics have run since the engine started. A scene with no `contact`
    /// leaves it as it was.
    #[must_use]
    pub const fn runs(&self) -> u64 {
        self.runs
    }

    /// The key of the kept run: `None` while no body has `contact`.
    #[must_use]
    pub const fn key(&self) -> Option<DynKey> {
        self.key
    }

    /// The kept run's report, if the scene has bodies with `contact`.
    #[must_use]
    pub fn tracks(&self) -> Option<&Arc<DynTracks>> {
        self.tracks.as_ref()
    }

    /// Brings the stage up to date with `spec`: runs the dynamics if their key changed, forgets
    /// the run if the last `contact` is gone, does nothing if the key is as it was. Returns the
    /// line for the log when something happened (the engine writes it as
    /// [`Subsystem::Dynamics`](crate::Subsystem::Dynamics)).
    pub fn refresh(&mut self, spec: &SceneSpec) -> Option<String> {
        let key = cav_sim::dynamics::key_of(spec);
        if key == self.key {
            return None;
        }
        self.key = key;
        let Some(_) = key else {
            self.tracks = None;
            return Some("no body has `contact`: nothing to simulate".into());
        };
        // No profiler span or counter yet: the run computes nothing. The solver's run (S7-12) adds
        // its spans and their catalogue lines (`docs/profile/spans.md`) with the solver.
        let tracks = cav_sim::dynamics::run(spec)?;
        self.runs += 1;
        let count = |role| tracks.bodies.iter().filter(|(_, r)| *r == role).count();
        let line = format!(
            "run {}: {} dynamic, {} kinematic, {} static; {} tier, frame 2^-{} s, {} substeps; key {} · \
             no solver yet (TASK-S7-01): the bodies read as without `contact`",
            self.runs,
            count(ContactRole::Dynamic),
            count(ContactRole::Kinematic),
            count(ContactRole::Static),
            tracks.tier.name(),
            tracks.tier.frame_log2(),
            tracks.tier.substeps(),
            tracks.key,
        );
        self.tracks = Some(Arc::new(tracks));
        Some(line)
    }
}
