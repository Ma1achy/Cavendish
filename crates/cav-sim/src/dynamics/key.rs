//! The dynamics stage's cache key: a hash of everything that can change what the dynamics make,
//! and nothing else (S7, `docs/slices/S7.md` §2 "Tracks and the read", row T4).
//!
//! An edit that cannot move a body with `contact` (a tower's place, a name, a body without
//! `contact`, a material no contact body is made of) leaves the key as it was, so the engine does
//! not run the dynamics again; an edit that can (a contact body, the floor's friction, gravity,
//! the tier, the world) changes it.
//!
//! **What is in it.** The resolved dynamics group (tier, gravity, sleep thresholds, exact-solve
//! ratio, so that writing a default and leaving it out are the same key); every body with
//! `contact`; the bodies they move in the frame of or are sprung to; the materials those bodies
//! are made of; the floor's height, friction and restitution; and the world's spec, whole (the
//! world matter a body's swept bounds touch is not known until the broad phase exists, TASK-S7-02;
//! until then any edit of the world re-runs the dynamics, which is the safe answer).
//!
//! **What is not.** A body's label, folder and channel (they do not move it); the scene's
//! duration (the tracks are of the past of the run, which a longer timeline does not change); the
//! array and the instrument, bar the site's `g` that a scene with no `dynamics.gravity` uses (it
//! is in the resolved gravity).

use std::fmt;

use crate::spec::{BodySpec, SceneSpec};

/// A dynamics run's key: FNV-1a (64 bits) over the canonical text of what the run depends on.
/// Two scenes with the same key make the same tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DynKey(pub u64);

impl fmt::Display for DynKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// FNV-1a over text.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Indices of the bodies the run reads: the bodies with `contact`, then every body one of them is
/// placed in the frame of or sprung to (and so on), in spec order.
fn reach(scene: &SceneSpec) -> Vec<usize> {
    let mut wanted = vec![false; scene.bodies.len()];
    let mut stack: Vec<usize> = scene.contact_bodies().into_iter().map(|(n, _)| n).collect();
    while let Some(n) = stack.pop() {
        if std::mem::replace(&mut wanted[n], true) {
            continue;
        }
        let body = &scene.bodies[n];
        for label in body.motion.frame_labels() {
            stack.extend(scene.bodies.iter().position(|b| b.label == label));
        }
        if let Some(live) = body.motion.as_live() {
            for spring in &live.law.springs {
                if let crate::live::SpringEnd::Body { body } = spring.to
                    && body < wanted.len()
                {
                    stack.push(body);
                }
            }
        }
    }
    (0..wanted.len()).filter(|&n| wanted[n]).collect()
}

/// `body` as the dynamics see it: its name, folder and channel are not part of what moves it.
fn as_moved(body: &BodySpec) -> BodySpec {
    BodySpec { label: String::new(), folder: None, channel: crate::SourceChannel::Target, ..body.clone() }
}

/// The key of the dynamics run of `scene`, or `None` when no body has `contact` (the stage does
/// not run, and costs nothing).
#[must_use]
pub fn key_of(scene: &SceneSpec) -> Option<DynKey> {
    if scene.bodies.iter().all(|b| b.contact.is_none()) {
        return None;
    }
    // serde_json writes the shortest text that reads back to the same number, so distinct values
    // have distinct text.
    let json = |value: &dyn erased::Json| value.text();
    let dynamics = scene.dynamics_or_default();
    // The tier is its two numbers, so `Preview` and a `Custom` of the same frame and substeps are
    // one run.
    let mut text = format!(
        "dynamics {} {} {:?} {:?} {:?}",
        dynamics.tier.frame_log2(),
        dynamics.tier.substeps(),
        dynamics.gravity_in(scene),
        dynamics.sleep_or_default(),
        dynamics.exact_ratio_or_default(),
    );
    match &scene.floor {
        Some(floor) => {
            text.push_str(&format!(" floor {:?} {:?} {:?}", floor.height, floor.friction, floor.restitution))
        }
        None => text.push_str(" nofloor"),
    }
    text.push_str(&format!(" world {}", json(&scene.world)));
    for n in reach(scene) {
        let body = &scene.bodies[n];
        // In the order of the spec: the index is part of the text, so that swapping two bodies is
        // an edit. (A body that is not among the contact bodies is there as another's frame.)
        text.push_str(&format!(" body {n} {}", json(&as_moved(body))));
        // A shape whose materials do not resolve (a scene `validate` refuses) still gets a key,
        // and one that holds the reason, so that it never reads as a scene that has no materials.
        match body.shape.as_ref().map(|s| s.materials(&scene.materials, "")) {
            Some(Ok(materials)) if !materials.is_empty() => {
                text.push_str(&format!(" materials {}", json(&materials)));
            }
            Some(Err(why)) => text.push_str(&format!(" materials-error {why:?}")),
            _ => {}
        }
    }
    Some(DynKey(fnv(&text)))
}

/// JSON text of anything serialisable, behind a trait object so that one closure serves every type.
mod erased {
    pub trait Json {
        fn text(&self) -> String;
    }
    impl<T: serde::Serialize> Json for T {
        fn text(&self) -> String {
            serde_json::to_string(self).expect("a spec is JSON")
        }
    }
}
