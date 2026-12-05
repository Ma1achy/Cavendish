//! A dataset, checked against its scene, and scene k made from it (TASK-S11-13,
//! `docs/slices/S11.md` §2 "The dataset spec").
//!
//! [`Dataset::new`] loads the base scene, checks every `Vary` path against the scene's schema
//! (a path that is not there is refused naming the nearest), the fields, the window and
//! `UnitMass`. [`Dataset::scene`] then makes scene k:
//! - `scene_seed(k) = keyed(root_seed, STREAM_DATASET_SCENE, 0, k)`;
//! - the scene's own seeds ([`SEED_PATHS`]) are set from it, unless a `Vary` fixes them;
//! - each law draws from `keyed(scene_seed, STREAM_DATASET_VARY, path index, draw)`;
//! - the draws are set in path order and the scene is checked once.
//!
//! So scene k depends on the spec and on k alone: not on the count, the order, or the threads.
//! A draw outside the path's bounds, or a scene the spec refuses, is a ledger [`Entry`], not a
//! panic and not a stop.

use cav_core::cadence::keyed;
use cav_core::time::Time;
use cav_sim::SceneSpec;
use cav_sim::paths::{self, Kind, Seg};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::fields::{self, Selection};
use crate::law::Law;
use crate::ledger::{Entry, Stage};
use crate::spec::{
    DatasetSpec, SEED_PATHS, STREAM_DATASET_SCENE, STREAM_DATASET_SEED, Source, SpecError, SplitBy,
    StoreSpec, WINDOW_START,
};

/// The most leaf paths searched for the nearest to a wrong `Vary` path.
const NEAREST_SEARCH: usize = 200_000;

/// The SHA-256 of `bytes` as lower-case hexadecimal.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    Sha256::digest(bytes).iter().fold(String::with_capacity(64), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

/// Scene `k`'s seed: `keyed(root_seed, STREAM_DATASET_SCENE, 0, k)`.
#[must_use]
pub const fn scene_seed(root_seed: u64, k: u64) -> u64 {
    keyed(root_seed, STREAM_DATASET_SCENE, 0, k)
}

/// What a numeric path allows, from the scene's schema.
#[derive(Clone, Debug)]
struct Bounds {
    /// Its least value and whether that value itself is excluded.
    minimum: Option<(f64, bool)>,
    /// Its greatest value.
    maximum: Option<f64>,
    /// Its unit, for the words of a refusal.
    unit: String,
}

impl Bounds {
    fn broken_by(&self, x: f64) -> Option<String> {
        let unit =
            if self.unit.is_empty() || self.unit == "1" { String::new() } else { format!(" {}", self.unit) };
        if let Some((m, excluded)) = self.minimum
            && (x < m || (excluded && x <= m))
        {
            return Some(format!("{} {m}{unit}", if excluded { "above" } else { "at least" }));
        }
        if let Some(m) = self.maximum
            && x > m
        {
            return Some(format!("at most {m}{unit}"));
        }
        None
    }
}

/// One `Vary` row, prepared.
#[derive(Clone, Debug)]
struct Prepared {
    path: String,
    law: Law,
    bounds: Option<Bounds>,
    /// The special [`WINDOW_START`] path: moves the window, not the scene.
    window_start: bool,
}

/// A scene made from a dataset's spec, with how it was made.
#[derive(Clone, Debug, PartialEq)]
pub struct Made {
    /// Its number in the dataset.
    pub index: u64,
    /// Its seed, [`scene_seed`].
    pub seed: u64,
    /// The scene, after every draw.
    pub spec: SceneSpec,
    /// The SHA-256 of the scene's JSON (`meta.scene_hash`), lower-case hexadecimal.
    pub hash: String,
    /// The drawn values, `(path, value)` in path order (the window start included).
    pub draws: Vec<(String, Value)>,
    /// Where the window starts, when [`WINDOW_START`] is varied.
    pub window_start: Option<Time>,
    /// The family a [`SplitBy::Family`] split keys on: the value at its path, as JSON text.
    pub family: Option<String>,
}

/// A dataset spec checked against its scene.
#[derive(Clone, Debug)]
pub struct Dataset {
    /// The spec, as it was given.
    pub spec: DatasetSpec,
    /// The base scene (`None` for a `Runs` source: the scenes are in the bundles).
    pub base: Option<SceneSpec>,
    base_value: Value,
    vary: Vec<Prepared>,
    /// The fields chosen, with the reason for any leak let through.
    pub selection: Selection,
    /// The body a `UnitMass` store names, as its index in the scene.
    pub unit_body: Option<usize>,
    /// The scene of a `Long` source, made once (`Dataset::window`).
    pub(crate) long: std::sync::OnceLock<Result<Made, Entry>>,
    /// The bundles of a `Runs` source, with their extents.
    pub(crate) runs: Vec<crate::source::RunInfo>,
}

/// Loads the scene a source names: a library name or a file.
fn load_scene(name: &str) -> Result<SceneSpec, SpecError> {
    cav_sim::load(name).map_err(|e| SpecError::Scene(format!("scene `{name}`: {}", e.0)))
}

impl Dataset {
    /// Checks `spec` and the scene it names.
    ///
    /// # Errors
    /// [`SpecError`]: the spec past a bound ([`DatasetSpec::check_shape`]); a scene that does not
    /// load; a `Vary` path the scene does not have ([`SpecError::UnknownPath`], naming the
    /// nearest); a field that is not in the reference or leaks; a `UnitMass` where the phase is
    /// not linear in the body's mass ([`SpecError::UnitMass`]).
    pub fn new(spec: DatasetSpec) -> Result<Self, SpecError> {
        spec.check_shape()?;
        let selection = {
            let inputs: Vec<&str> = spec.fields.inputs.iter().map(String::as_str).collect();
            let targets: Vec<&str> = spec.fields.targets.iter().map(String::as_str).collect();
            fields::select(&inputs, &targets, spec.fields.allow_leak.as_deref())?
        };
        for name in &spec.fields.meta {
            let field = fields::resolve(name)?;
            if field.table != fields::Table::Meta {
                return Err(SpecError::Invalid {
                    field: "fields.meta".into(),
                    why: format!("`{name}` is in `{}`, not `meta`", field.table.name()),
                });
            }
        }
        let scene = match &spec.source {
            Source::Scenes { scene, .. } | Source::Long { scene, .. } => Some(load_scene(scene)?),
            Source::Runs { .. } => None,
        };
        let runs = Self::read_runs(&spec)?;
        let mut dataset = Self {
            spec,
            base_value: scene.as_ref().map_or(Value::Null, SceneSpec::to_value),
            base: scene,
            vary: Vec::new(),
            selection,
            unit_body: None,
            long: std::sync::OnceLock::new(),
            runs,
        };
        dataset.prepare()?;
        Ok(dataset)
    }

    fn prepare(&mut self) -> Result<(), SpecError> {
        let Some(base) = &self.base else { return Ok(()) };
        if let Source::Scenes { vary, .. } = &self.spec.source {
            let mut leaves = None;
            for row in vary {
                if row.path == WINDOW_START {
                    self.vary.push(Prepared {
                        path: row.path.clone(),
                        law: row.law.clone(),
                        bounds: Some(Bounds { minimum: Some((0.0, false)), maximum: None, unit: "s".into() }),
                        window_start: true,
                    });
                    continue;
                }
                let entry = match paths::entry(base, &row.path) {
                    Ok(entry) => entry,
                    Err(_) => {
                        let leaves = leaves.get_or_insert_with(|| {
                            paths::leaves(base, "", NEAREST_SEARCH)
                                .map(|l| l.into_iter().map(|e| e.path).collect::<Vec<_>>())
                                .unwrap_or_default()
                        });
                        return Err(unknown_path(&row.path, leaves));
                    }
                };
                let numeric = matches!(entry.kind, Kind::Number | Kind::Integer);
                self.vary.push(Prepared {
                    path: row.path.clone(),
                    law: row.law.clone(),
                    bounds: numeric.then(|| Bounds {
                        minimum: entry.minimum,
                        maximum: entry.maximum,
                        unit: entry.unit.clone().unwrap_or_default(),
                    }),
                    window_start: false,
                });
            }
        }
        if let SplitBy::Family(path) = &self.spec.split.by {
            paths::get(&self.base_value, path)
                .map_err(|why| SpecError::Invalid { field: "split.by".into(), why })?;
        }
        if let StoreSpec::UnitMass { body } = self.spec.store.clone() {
            self.unit_body = Some(self.check_unit_mass(&body)?);
        }
        let cycle = base.array.instrument.cycle;
        self.spec.window_seconds(Some(cycle))?;
        if let Source::Long { guard, .. } = &self.spec.source {
            let length = self.window_length()?;
            if *guard < length {
                return Err(SpecError::Invalid {
                    field: "source.guard".into(),
                    why: format!("{guard} s is under one window ({length} s)"),
                });
            }
            if matches!(self.spec.split.by, SplitBy::Block) && self.spec.split.block < length {
                return Err(SpecError::Invalid {
                    field: "split.block".into(),
                    why: format!("{} s is under one window ({length} s)", self.spec.split.block),
                });
            }
        }
        Ok(())
    }

    /// `UnitMass`'s refusals: the phase must be linear in the one mass the loader scales.
    fn check_unit_mass(&self, label: &str) -> Result<usize, SpecError> {
        let refused = |why: String| SpecError::UnitMass { body: label.to_owned(), why };
        let base = self.base.as_ref().ok_or_else(|| refused("a recorded run has no body to scale".into()))?;
        let Some(n) = base.bodies.iter().position(|b| b.label == label) else {
            return Err(refused("the scene has no such body".into()));
        };
        let body = &base.bodies[n];
        if body.weighs_its_materials() {
            return Err(refused(
                "it weighs its materials (a skinned body): its mass is its density times its volume, \
                 which no single factor scales"
                    .into(),
            ));
        }
        if body.motion.as_live().is_some() {
            return Err(refused(
                "it is a live body: its law moves under its own mass, so the signal is not linear in it"
                    .into(),
            ));
        }
        // What changes what the body weighs, other than its own `mass` field: its shape (a density
        // field or a size) and the scene's materials.
        let weighs = format!("bodies[{n}].shape");
        if let Source::Scenes { vary, .. } = &self.spec.source {
            for row in vary {
                if row.path.starts_with(&weighs) || row.path.starts_with("materials") {
                    return Err(refused(format!(
                        "`{}` is varied as well as the mass: what the body weighs would be varied elsewhere, \
                         and the stored signal is only scaled by the one mass",
                        row.path
                    )));
                }
            }
        }
        Ok(n)
    }

    /// The window's length, seconds, for this dataset's scene.
    ///
    /// # Errors
    /// As [`DatasetSpec::window_seconds`].
    pub fn window_length(&self) -> Result<f64, SpecError> {
        self.spec.window_seconds(self.base.as_ref().map(|s| s.array.instrument.cycle))
    }

    /// The law of the `Vary` row for `path`, where there is one (the loader's mass law for a
    /// `UnitMass` store is the body's `…mass` row).
    #[must_use]
    pub fn law_of(&self, path: &str) -> Option<&Law> {
        self.vary.iter().find(|row| row.path == path).map(|row| &row.law)
    }

    /// How many `Vary` rows there are.
    #[must_use]
    pub fn vary_count(&self) -> usize {
        self.vary.len()
    }

    /// Makes scene `k`.
    ///
    /// # Errors
    /// An [`Entry`] for the ledger: a draw outside its path's bounds (`out_of_bounds`, with the
    /// path, the value and the bound), a law that cannot be drawn (`law_unsatisfiable`), or a scene
    /// that the spec refuses (`invalid_scene`).
    ///
    /// # Panics
    /// When the dataset's source is `Runs`, which has no base scene to make scenes from.
    pub fn scene(&self, k: u64) -> Result<Made, Entry> {
        assert!(self.base.is_some(), "a scene source has a base scene");
        let seed = scene_seed(self.spec.root_seed, k);
        let mut whole = self.base_value.clone();
        let mut draws: Vec<(String, Value)> = Vec::new();
        let failed = |stage, subject: &str, code, value: Option<&Value>, bound, message: String| Entry {
            index: k,
            stage,
            subject: subject.to_owned(),
            code,
            value: value.map(Value::to_string),
            bound,
            message,
        };
        for (n, path) in SEED_PATHS.iter().enumerate() {
            if self.vary.iter().any(|row| row.path == *path) {
                continue;
            }
            let value = Value::Number((keyed(seed, STREAM_DATASET_SEED, n as u64, 0) >> 11).into());
            put(&mut whole, path, value).map_err(|why| {
                failed(
                    Stage::Scene,
                    path,
                    "invalid_scene",
                    None,
                    None,
                    format!("the scene's own seed: {why}"),
                )
            })?;
        }
        let mut window_start = None;
        for (n, row) in self.vary.iter().enumerate() {
            let value = match row.law.draw(seed, n as u64) {
                Ok(value) => value,
                Err(e) => {
                    return Err(failed(
                        Stage::Vary,
                        &row.path,
                        "law_unsatisfiable",
                        None,
                        None,
                        e.to_string(),
                    ));
                }
            };
            if let (Some(bounds), Some(x)) = (&row.bounds, value.as_f64())
                && let Some(bound) = bounds.broken_by(x)
            {
                return Err(failed(
                    Stage::Vary,
                    &row.path,
                    "out_of_bounds",
                    Some(&value),
                    Some(bound.clone()),
                    format!("{} is {x}: the scene allows {bound}", row.path),
                ));
            }
            if row.window_start {
                window_start = value.as_f64().map(Time::from_seconds);
            } else if let Err(why) = put(&mut whole, &row.path, value.clone()) {
                return Err(failed(Stage::Vary, &row.path, "invalid_scene", Some(&value), None, why));
            }
            draws.push((row.path.clone(), value));
        }
        let family = match &self.spec.split.by {
            SplitBy::Family(path) => paths::get(&whole, path).ok().map(Value::to_string),
            _ => None,
        };
        let spec: SceneSpec = serde_json::from_value(whole).map_err(|e| {
            failed(
                Stage::Scene,
                "scene",
                "invalid_scene",
                None,
                None,
                format!("the drawn scene does not parse: {e}"),
            )
        })?;
        spec.validate().map_err(|e| failed(Stage::Scene, "scene", "invalid_scene", None, None, e.0))?;
        // The hash is of the scene as drawn (with its mass), so two scenes that differ only in the
        // drawn mass hash differently; the unit-mass store then sets that one mass to 1 kg.
        let hash = sha256_hex(spec.to_json().as_bytes());
        let mut spec = spec;
        if let Some(n) = self.unit_body {
            spec.bodies[n].mass = 1.0;
        }
        Ok(Made { index: k, seed, spec, hash, draws, window_start, family })
    }
}

/// The error for a path the scene does not have: the nearest by edit distance, then the next.
fn unknown_path(path: &str, leaves: &[String]) -> SpecError {
    let mut ranked: Vec<(usize, &String)> = leaves.iter().map(|l| (fields::distance(path, l), l)).collect();
    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    let mut names = ranked.into_iter().map(|(_, l)| l.clone());
    SpecError::UnknownPath {
        path: path.to_owned(),
        nearest: names.next().unwrap_or_default(),
        others: names.take(3).collect(),
    }
}

/// Sets the value at `path`, making the place where the scene leaves a defaulted field out of its
/// JSON (a field written only when it differs from its default).
fn put(whole: &mut Value, path: &str, value: Value) -> Result<(), String> {
    match paths::set(whole, path, value.clone()) {
        Ok(_) => Ok(()),
        Err(first) => {
            let segs = paths::parse(path)?;
            let Some((Seg::Field(name), parent)) = segs.split_last() else { return Err(first) };
            let mut at = &mut *whole;
            for seg in parent {
                at = match seg {
                    Seg::Field(f) => at.get_mut(f.as_str()),
                    Seg::Index(i) => at.get_mut(*i),
                }
                .ok_or_else(|| first.clone())?;
            }
            match at.as_object_mut() {
                Some(map) if !map.contains_key(name) => {
                    map.insert(name.clone(), value);
                    Ok(())
                }
                _ => Err(first),
            }
        }
    }
}
