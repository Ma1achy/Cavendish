//! The ledger of failed scenes (TASK-S11-13, `docs/slices/S11.md` §2 and row D8).
//!
//! A scene that cannot be made (a draw outside its bounds, a scene the read refuses, a read that
//! did not settle) is not an error of the build: it is one [`Entry`] here, counted by code, and
//! the build goes on ([`plan/ML-AND-API.md`] §3). The ledger keeps the first
//! [`MAX_ENTRIES`] entries whole and counts every one by code, so a dataset of 10⁷ scenes with a
//! bad law is a short ledger and a large count (X5).

use std::collections::BTreeMap;

use serde_json::{Value, json};

/// How many entries the ledger keeps whole; the rest are only counted (X5).
pub const MAX_ENTRIES: usize = 1000;

/// Where in the making of a window a failure happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Drawing a varied value.
    Vary,
    /// Making the scene from its draws (the scene's own validation).
    Scene,
    /// Reading the window.
    Read,
}

impl Stage {
    /// The stage's name as written in a manifest.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Vary => "vary",
            Self::Scene => "scene",
            Self::Read => "read",
        }
    }
}

/// One scene that was not made, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    /// The scene's number in the dataset (or the window's, for a long run).
    pub index: u64,
    /// Where it failed.
    pub stage: Stage,
    /// The path or source it failed at (`bodies[0].mass`, `body 2`, `scene`).
    pub subject: String,
    /// A stable code, snake case: `out_of_bounds`, `law_unsatisfiable`, `invalid_scene`,
    /// `read_refused`, `unsettled`, `inside_the_atoms_path`.
    pub code: &'static str,
    /// The value that was refused, as JSON text, where there is one.
    pub value: Option<String>,
    /// The bound it broke, in words (`at most 1e12 kg`), where there is one.
    pub bound: Option<String>,
    /// What went wrong, in the words of whatever refused it.
    pub message: String,
}

impl Entry {
    /// The entry as the manifest holds it: `detail` is `{ stage, path or source, code, value }`.
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "index": self.index,
            "detail": {
                "stage": self.stage.name(),
                "subject": self.subject,
                "code": self.code,
                "value": self.value,
                "bound": self.bound,
            },
            "message": self.message,
        })
    }
}

/// Every failure of a build: counts by code, and the first entries whole.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ledger {
    /// How many failures there are of each code.
    pub counts: BTreeMap<&'static str, u64>,
    /// The first [`MAX_ENTRIES`] failures, in the order they were pushed.
    pub entries: Vec<Entry>,
}

impl Ledger {
    /// An empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a failure.
    pub fn push(&mut self, entry: Entry) {
        *self.counts.entry(entry.code).or_insert(0) += 1;
        if self.entries.len() < MAX_ENTRIES {
            self.entries.push(entry);
        }
    }

    /// How many failures there are.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.counts.values().sum()
    }

    /// The ledger as the manifest holds it: counts by code, then the entries kept.
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "total": self.total(),
            "counts": self.counts,
            "entries": self.entries.iter().map(Entry::to_json).collect::<Vec<_>>(),
        })
    }
}
