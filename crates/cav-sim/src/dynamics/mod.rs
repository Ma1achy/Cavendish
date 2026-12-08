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
//! The **soft step on the analytic colliders** (TASK-S7-01): [`body`] (a [`RigidBody`]: a sphere,
//! a cuboid or a plane, its [`State`] of flight or contact), [`analytic`] (the contact manifold of
//! each pair of shapes), [`solver`] (the rows and the sweeps: friction cone, soft normal, restitution)
//! and [`world`] (the [`World`] that steps a frame: flight in closed form, the time of impact, an
//! impact pass at it, the soft substeps for what stays in contact, exact rest by the stop cuts).
//! The voxel colliders, islands, sleep and the exact-solve fallback are later S7 tasks and join
//! beside these files. [`run`] is the stage's one entry point; until the stage feeds the [`World`]
//! from a scene it says so in its report and makes no tracks, so a body with `contact` reads as it
//! did without.
//!
//! ## What it may depend on
//! `cav-core` only, through [`crate`]'s own types. Nothing here touches the GPU, a thread or a
//! clock. The numbers it will compute are `f64` and use `+ − × ÷ √` and S29's portable trig, so
//! that they are the same bits in the page (`docs/slices/S7.md` §2, D3); nothing in this module
//! uses `mul_add` or a platform `sin`, `cos`, `exp`, `ln` or `atan2`.

pub mod analytic;
pub mod body;
pub mod key;
pub mod solver;
pub mod spec;
pub mod world;

pub use body::{Kind, RigidBody, Shape, State};
pub use key::{DynKey, key_of};
pub use spec::{
    Collider, ContactRef, ContactRole, ContactSpec, DEFAULT_EXACT_RATIO, DEFAULT_FRICTION,
    DEFAULT_RESTITUTION, DynamicsSpec, MAX_CONTACT_BODIES, MAX_FRICTION, MAX_SUBSTEPS, SleepSpec, Tier,
    pair_friction, pair_restitution,
};
pub use world::{Impact, Params, World};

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

/// What `spawn … contact` adds: [`crate::live::spawn`]'s body with `contact` on it, the same
/// bytes from the console, the command line, the panel and MCP. `analytic` makes the collider the
/// exact solid ([`Collider::Analytic`]), refused later (when the scene is validated) for a shape
/// that is not a sphere or a cuboid.
///
/// # Errors
/// As [`crate::live::spawn`].
pub fn spawn_with_contact(
    spec: &SceneSpec,
    starter: &str,
    at: [f64; 3],
    velocity: [f64; 3],
    spin: [f64; 3],
    time: cav_core::time::Time,
    analytic: bool,
) -> Result<(&'static str, serde_json::Value), String> {
    let (list, mut value) = crate::live::spawn(spec, starter, at, velocity, spin, time)?;
    let contact = ContactSpec {
        collider: if analytic { Collider::Analytic } else { Collider::Voxel },
        ..ContactSpec::default()
    };
    value
        .as_object_mut()
        .ok_or("a spawned body is a JSON object")?
        .insert("contact".into(), serde_json::to_value(contact).map_err(|e| e.to_string())?);
    Ok((list, value))
}

/// What `push` does: gives the body labelled `body` an impulse `impulse` (N s, world frame) at
/// `time`, through its centre, as [`crate::live::impulse_in`] does (a pre-baked body becomes live
/// there with the state it had). Returns the body's path and its new spec, to be set as one edit.
///
/// The brief writes the push as one `At` rule holding an `Impulse` action; the rules (S6-14,
/// S29-06) are not built on this branch, so the push is S6-13's form: the body, re-made live from
/// the instant. It is still one edit and one undo.
///
/// # Errors
/// No body of that label, a body that weighs nothing, or [`crate::live::impulse_in`]'s refusals.
pub fn push(
    spec: &SceneSpec,
    body: &str,
    impulse: [f64; 3],
    time: cav_core::time::Time,
) -> Result<(String, serde_json::Value), String> {
    let n = spec.bodies.iter().position(|b| b.label == body).ok_or_else(|| {
        let labels: Vec<&str> = spec.bodies.iter().map(|b| b.label.as_str()).collect();
        format!("no body is called `{body}`; the bodies are {labels:?}")
    })?;
    if !impulse.iter().all(|c| c.is_finite() && c.abs() <= 1.0e12) {
        return Err(format!("push: {impulse:?} N s must be finite, each at most 1e12"));
    }
    // A body with `contact` that is not `Live` is kinematic or a static collider: its pose is
    // prescribed, so it feels no push (and `impulse_in` would make it `Live`, changing its part).
    if spec.bodies[n].contact.is_some() && spec.bodies[n].contact_role() != ContactRole::Dynamic {
        return Err(format!(
            "`{body}` is not dynamic (it is a {}): its pose is prescribed and it does not feel a push; \
             give it a `Live` motion first",
            spec.bodies[n].contact_role().name()
        ));
    }
    let point = spec.body_position(n, time);
    let pushed =
        crate::live::impulse_in(spec, &spec.bodies[n], time, impulse, point, crate::live::Law::default())?;
    Ok((format!("bodies[{n}]"), serde_json::to_value(&pushed).map_err(|e| e.to_string())?))
}
