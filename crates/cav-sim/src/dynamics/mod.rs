//! Rigid dynamics: what a body with `contact` is, how a scene says how to simulate it, and the
//! key that tells the engine when the simulation must be done again (S7, `docs/slices/S7.md`).
//!
//! ## What this module is for
//! The **spec** ([`spec`]): [`ContactSpec`] on a body, [`DynamicsSpec`] on a scene with its
//! [`Tier`]s, [`SleepSpec`], and the friction and restitution numbers of materials and the floor
//! with the rules that combine them ([`pair_friction`], [`pair_restitution`]). The **key** ([`key`]):
//! the hash of everything that can change what the dynamics make, and nothing else, so an edit
//! that cannot move a body does not run them again. The **limits** every one of those is held to.
//!
//! No solver is here yet: TASK-S7-01 (the soft step on analytic colliders) and the tasks after it
//! add `body`, `analytic`, `broad`, `mid`, `world_contact`, `solver`, `island` and `sleep` beside
//! these files. [`run`] is the stage's one entry point; until a solver exists it says so in its
//! report and makes no tracks, so a body with `contact` reads as it did without.
//!
//! ## What it may depend on
//! `cav-core` only, through [`crate`]'s own types. Nothing here touches the GPU, a thread or a
//! clock. The numbers it will compute are `f64` and use `+ − × ÷ √` and S29's portable trig, so
//! that they are the same bits in the page (`docs/slices/S7.md` §2, D3); nothing in this module
//! uses `mul_add` or a platform `sin`, `cos`, `exp`, `ln` or `atan2`.

pub mod key;
pub mod spec;

pub use key::{DynKey, key_of};
pub use spec::{
    Collider, ContactRole, ContactSpec, DEFAULT_EXACT_RATIO, DEFAULT_FRICTION, DEFAULT_RESTITUTION,
    DynamicsSpec, MAX_CONTACT_BODIES, MAX_FRICTION, MAX_SUBSTEPS, SleepSpec, Tier, pair_friction,
    pair_restitution,
};

use crate::spec::SceneSpec;

/// What one run of the dynamics stage made.
///
/// Until TASK-S7-01 adds the solver this holds the run's inputs only: which bodies were handed to
/// it and under what tier, so that the log can say what ran and a test can count runs.
#[derive(Clone, Debug, PartialEq)]
pub struct DynTracks {
    /// The key the run was made under ([`key_of`]).
    pub key: DynKey,
    /// The bodies handed to it, in spec order: index into `SceneSpec::bodies`, and the role each
    /// plays in contact.
    pub bodies: Vec<(usize, ContactRole)>,
    /// The tier it ran at, resolved.
    pub tier: Tier,
    /// Gravity of the dynamics, m s⁻², world frame (x east, y north, z up).
    pub gravity: [f64; 3],
    /// Whether a solver made anything: false until TASK-S7-01 lands.
    pub solved: bool,
}

/// Runs the dynamics of `scene`: `None` when no body has `contact` (the stage does not run), else
/// the run's report. Pure: the same scene gives the same value, on any thread count.
#[must_use]
pub fn run(scene: &SceneSpec) -> Option<DynTracks> {
    let key = key_of(scene)?;
    let dynamics = scene.dynamics.clone().unwrap_or_default();
    Some(DynTracks {
        key,
        bodies: scene.contact_bodies(),
        tier: dynamics.tier,
        gravity: dynamics.gravity_in(scene),
        solved: false,
    })
}
