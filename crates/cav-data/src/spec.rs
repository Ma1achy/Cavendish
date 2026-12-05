//! The dataset spec: what a dataset is made from and how (TASK-S11-13, `docs/slices/S11.md` §2).
//!
//! A [`DatasetSpec`] is data, written as RON (a `.dataset.ron` file) or JSON, and is the whole of
//! what `cav batch`, MCP's `dataset_build`, the panel and Python build from: the same spec gives
//! the same bytes. It names a source of scenes ([`Source`]), the window cut from each
//! ([`WindowSpec`]), the fields chosen ([`FieldsSpec`]), the noise ([`NoiseSpec`]), how the signal
//! is stored ([`StoreSpec`]), the split ([`SplitSpec`]) and the shard size ([`ShardSpec`]).
//!
//! Every number a spec holds is bounded (the `MAX_*` constants, `docs/slices/S11.md` §3.1 rows X1
//! and X2): [`DatasetSpec::check_shape`] refuses a spec past any bound before anything is read.
//! The checks that need the scene (does each `Vary` path exist, is a stored body linear in its
//! mass) are [`crate::Dataset::new`]'s.
//!
//! Units and frames: seconds on the scene's clock for times and lengths; every `Vary` path is in
//! the unit the scene's own schema gives it.

use cav_core::time::Time;
use serde::{Deserialize, Serialize};

use crate::law::Law;

/// Most scenes a dataset may have (X1).
pub const MAX_DATASET_SCENES: u64 = 10_000_000;
/// Most windows a long run is sampled into (X1).
pub const MAX_LONG_WINDOWS: u64 = 10_000_000;
/// Most `Vary` rows (X2).
pub const MAX_VARY: usize = 64;
/// Most values in a `Choice` (X2).
pub const MAX_CHOICES: usize = 256;
/// Most bundles a `Runs` source names.
pub const MAX_BUNDLES: usize = 100_000;
/// Most windows a shard holds (X4).
pub const MAX_SHARD_WINDOWS: u32 = 65_536;
/// Most shots a window may be asked for by `shots` (the array's cycles); a window is also bounded
/// by [`cav_sim::read::MAX_SHOTS`] when it is read.
pub const MAX_WINDOW_SHOTS: u32 = 1_000_000;
/// The longest a window may be, seconds (the scene's own longest timeline).
pub const MAX_WINDOW_SECONDS: f64 = 1.0e12;

/// The stream of keyed numbers a scene's seed is drawn from: `keyed(root, STREAM_DATASET_SCENE,
/// 0, k)` is scene k's seed.
pub const STREAM_DATASET_SCENE: u64 = 0x11_0001;
/// The stream a `Vary` law draws from: `keyed(scene seed, STREAM_DATASET_VARY, path index, draw)`.
pub const STREAM_DATASET_VARY: u64 = 0x11_0002;
/// The stream a long run's window starts are drawn from: `keyed(root, STREAM_DATASET_WINDOW, 0, i)`.
pub const STREAM_DATASET_WINDOW: u64 = 0x11_0003;
/// The stream a scene's own seeds (jitter, loss, noise) are set from, unless a `Vary` fixes them.
pub const STREAM_DATASET_SEED: u64 = 0x11_0004;
/// The stream the split of a unit is decided by: `keyed(hash(salt), STREAM_DATASET_SPLIT, 0, hash(key))`.
pub const STREAM_DATASET_SPLIT: u64 = 0x11_0005;

/// The scene's own seeds that a dataset sets from the scene's seed, as `(path, index)`: the index
/// is the number of the stream the seed is drawn from. Seeds of populations and noise are added
/// as those arrive (S6, S11-08); a `Vary` on one of these paths fixes it instead.
pub const SEED_PATHS: &[&str] = &["array.schedule.seed"];

/// The special `Vary` path that moves a window's start (seconds on the scene's clock), where the
/// source is `Scenes`: the window is otherwise at the scene's start.
pub const WINDOW_START: &str = "window.start";

/// A dataset, as a file says it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetSpec {
    /// A name for the dataset (at most [`crate::fields::MAX_NAME_LEN`] characters).
    pub name: String,
    /// The seed every scene's seed and every long run's window start is drawn from.
    pub root_seed: u64,
    /// Where the scenes come from.
    pub source: Source,
    /// The window cut from each scene.
    pub window: WindowSpec,
    /// Which fields are inputs and targets.
    #[serde(default)]
    pub fields: FieldsSpec,
    /// Whether and when noise is added.
    #[serde(default)]
    pub noise: NoiseSpec,
    /// How the signal is stored.
    #[serde(default)]
    pub store: StoreSpec,
    /// How the dataset is split.
    #[serde(default)]
    pub split: SplitSpec,
    /// The shard size.
    #[serde(default)]
    pub shard: ShardSpec,
}

/// One path of the scene that varies, and its law.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vary {
    /// Any path `cav set` accepts (`bodies[0].mass`, `array.towers[2].position[0]`), or
    /// [`WINDOW_START`].
    pub path: String,
    /// How its value is drawn for each scene.
    pub law: Law,
}

/// Where a dataset's scenes (and so its windows) come from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Source {
    /// `count` scenes made from one scene by drawing its varied paths, one window each.
    Scenes {
        /// A library name or the path of a scene file.
        scene: String,
        /// The paths that vary and their laws, in the order they are applied.
        vary: Vec<Vary>,
        /// How many scenes.
        count: u64,
    },
    /// Windows of recorded runs: the bundles `cav run` wrote, windowed in order.
    Runs {
        /// The bundle directories.
        bundles: Vec<String>,
    },
    /// Windows cut at keyed starts from one long run (S29's, of decades).
    Long {
        /// A library name or the path of a scene file.
        scene: String,
        /// The first start allowed.
        #[serde(with = "cav_sim::time_serde")]
        from: Time,
        /// The end of the run sampled (every window lies inside `[from, to)`).
        #[serde(with = "cav_sim::time_serde")]
        to: Time,
        /// How many windows.
        windows: u64,
        /// The guard, seconds: windows this near a block edge on the other side are dropped. At
        /// least one window length.
        guard: f64,
    },
}

/// How long a window is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Extent {
    /// A length of time, seconds.
    Seconds(f64),
    /// A number of the array's cycles (the instrument's `cycle`, seconds each).
    Shots(u32),
}

/// Which instant of a window the targets `@ref` are taken at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Reference {
    /// The window's centre ([G] §7.1: the default).
    #[default]
    Centre,
    /// The window's start.
    Start,
}

/// The window cut from each scene: `[start, start + length)` on the scene's clock, of launch
/// times ([`cav_sim::read::Shots::window`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowSpec {
    /// How long.
    pub length: Extent,
    /// Which instant is the reference of the `@ref` fields.
    #[serde(default)]
    pub reference: Reference,
}

/// The fields a dataset's reader selects. Names are `table.name` or a bare name held by one table
/// ([`crate::fields::resolve`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldsSpec {
    /// What a model is shown (observables unless `allow_leak` says why not).
    pub inputs: Vec<String>,
    /// What it predicts.
    pub targets: Vec<String>,
    /// Which `meta` fields are written beside the arrays, besides the ones every window has.
    pub meta: Vec<String>,
    /// The reason an input that is not an observable is let through; written to the manifest.
    pub allow_leak: Option<String>,
}

impl Default for FieldsSpec {
    fn default() -> Self {
        Self {
            inputs: ["phase", "readout_time", "mask"].map(String::from).to_vec(),
            targets: Vec::new(),
            meta: Vec::new(),
            allow_leak: None,
        }
    }
}

/// When noise is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NoiseDraw {
    /// Added to the stored `phase` when the dataset is built.
    AtBuild,
    /// The noise-free phase is stored; the loader draws noise keyed by
    /// `(noise seed, epoch, window id)`.
    AtBatch,
    /// No noise: the read's own phase (the default).
    #[default]
    None,
}

/// The dataset's noise: when it is drawn, and the seed it is keyed by. The noise model is the
/// scene's own (`TowerSpec.noise`, TASK-S11-08).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoiseSpec {
    /// When noise is drawn.
    #[serde(default)]
    pub draw: NoiseDraw,
    /// The seed noise is keyed by.
    #[serde(default)]
    pub seed: u64,
}

/// How the signal is stored.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StoreSpec {
    /// The scene's whole signal, as read.
    #[default]
    Full,
    /// The signal of the one named body at 1 kg, which the loader scales by a mass drawn from the
    /// body's `Vary` law. Refused where the phase is not linear in that mass.
    UnitMass {
        /// The body's label.
        body: String,
    },
}

/// What a unit of the split is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SplitBy {
    /// Each scene's seed (the default for `Scenes`).
    SceneSeed,
    /// The value of a scene path (whole populations, shared seeds and families move together).
    Family(String),
    /// A block of a long run ([`SplitSpec::block`] seconds).
    Block,
}

/// How the dataset is split into train, validation and test.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitSpec {
    /// What a unit of the split is.
    pub by: SplitBy,
    /// Mixed into every unit's hash: another salt, another split.
    pub salt: String,
    /// The fraction of units in validation, from 0 to under 1.
    pub val: f64,
    /// The fraction in test; `val + test` is under 1.
    pub test: f64,
    /// The length of a block of a long run, seconds (`SplitBy::Block`).
    pub block: f64,
}

/// The default block of a long run: a day.
pub const DEFAULT_BLOCK: f64 = 86_400.0;

impl Default for SplitSpec {
    fn default() -> Self {
        Self { by: SplitBy::SceneSeed, salt: String::new(), val: 0.1, test: 0.1, block: DEFAULT_BLOCK }
    }
}

/// How many windows a shard holds at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardSpec {
    /// Windows a shard holds, 1 to [`MAX_SHARD_WINDOWS`].
    pub windows: u32,
}

impl Default for ShardSpec {
    fn default() -> Self {
        Self { windows: 1024 }
    }
}

/// Why a dataset spec, or the dataset it names, was refused. Each variant has a stable
/// [`code`](Self::code).
#[derive(Clone, Debug, PartialEq)]
pub enum SpecError {
    /// The text is not a dataset spec.
    Parse(String),
    /// A count is past its bound.
    TooMany {
        /// What there are too many of.
        what: &'static str,
        /// How many there are.
        count: u64,
        /// The most allowed.
        max: u64,
    },
    /// A value is out of range or inconsistent; `field` says where.
    Invalid {
        /// The field, as a path into the spec.
        field: String,
        /// What is wrong, in words.
        why: String,
    },
    /// A `Vary` path leads nowhere in the scene.
    UnknownPath {
        /// The path as written.
        path: String,
        /// The nearest path the scene has, by edit distance.
        nearest: String,
        /// The next nearest.
        others: Vec<String>,
    },
    /// The scene could not be loaded.
    Scene(String),
    /// A field name or choice of fields was refused.
    Fields(crate::fields::DatasetError),
    /// `UnitMass` was asked where the phase is not linear in the body's mass.
    UnitMass {
        /// The body.
        body: String,
        /// Why it is refused, naming the path or the cause.
        why: String,
    },
    /// A recorded run could not be read.
    Run {
        /// The bundle directory.
        bundle: String,
        /// What went wrong.
        why: String,
    },
}

impl SpecError {
    /// The stable code of the error, snake case, the same in every surface.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Parse(_) => "spec_parse",
            Self::TooMany { .. } => "spec_too_many",
            Self::Invalid { .. } => "spec_invalid",
            Self::UnknownPath { .. } => "unknown_path",
            Self::Scene(_) => "spec_scene",
            Self::Fields(_) => "spec_fields",
            Self::UnitMass { .. } => "unit_mass_refused",
            Self::Run { .. } => "run_unreadable",
        }
    }
}

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parse(why) | Self::Scene(why) => write!(f, "{why}"),
            Self::TooMany { what, count, max } => write!(f, "{count} {what}: at most {max}"),
            Self::Invalid { field, why } => write!(f, "{field}: {why}"),
            Self::UnknownPath { path, nearest, others } => {
                write!(f, "`{path}` is not a path of the scene; the nearest is `{nearest}`")?;
                if !others.is_empty() {
                    write!(f, " (then {})", others.join(", "))?;
                }
                Ok(())
            }
            Self::Fields(e) => write!(f, "{e:?}"),
            Self::UnitMass { body, why } => write!(f, "unit mass for `{body}` is refused: {why}"),
            Self::Run { bundle, why } => write!(f, "run `{bundle}`: {why}"),
        }
    }
}

impl std::error::Error for SpecError {}

impl From<crate::fields::DatasetError> for SpecError {
    fn from(e: crate::fields::DatasetError) -> Self {
        Self::Fields(e)
    }
}

impl DatasetSpec {
    /// A spec from RON.
    ///
    /// # Errors
    /// [`SpecError::Parse`] with the parser's words and position.
    pub fn from_ron(text: &str) -> Result<Self, SpecError> {
        ron::from_str(text).map_err(|e| SpecError::Parse(e.to_string()))
    }

    /// A spec from JSON.
    ///
    /// # Errors
    /// [`SpecError::Parse`].
    pub fn from_json(text: &str) -> Result<Self, SpecError> {
        serde_json::from_str(text).map_err(|e| SpecError::Parse(e.to_string()))
    }

    /// The spec as RON: what `spec.ron` in a dataset holds.
    #[must_use]
    pub fn to_ron(&self) -> String {
        ron::ser::to_string_pretty(self, ron::ser::PrettyConfig::default().struct_names(false))
            .expect("a dataset spec is RON")
    }

    /// The spec as JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a dataset spec is JSON")
    }

    /// How many windows the source makes before any are dropped (a `Runs` source's count is
    /// known only when its bundles are read, so it is `None`).
    #[must_use]
    pub const fn windows(&self) -> Option<u64> {
        match &self.source {
            Source::Scenes { count, .. } => Some(*count),
            Source::Long { windows, .. } => Some(*windows),
            Source::Runs { .. } => None,
        }
    }

    /// Checks everything the spec can say about itself with no scene: every bound, every law, the
    /// window, the split and the shard. Nothing is read or reserved before this passes.
    ///
    /// # Errors
    /// The first thing wrong, as a [`SpecError`] naming the field.
    pub fn check_shape(&self) -> Result<(), SpecError> {
        let bad = |field: &str, why: String| SpecError::Invalid { field: field.to_owned(), why };
        if self.name.chars().count() > crate::fields::MAX_NAME_LEN || self.name.is_empty() {
            return Err(bad(
                "name",
                format!("1 to {} characters, not {}", crate::fields::MAX_NAME_LEN, self.name.chars().count()),
            ));
        }
        match &self.source {
            Source::Scenes { vary, count, .. } => {
                if *count == 0 || *count > MAX_DATASET_SCENES {
                    return Err(SpecError::TooMany {
                        what: "scenes",
                        count: *count,
                        max: MAX_DATASET_SCENES,
                    });
                }
                if vary.len() > MAX_VARY {
                    return Err(SpecError::TooMany {
                        what: "vary rows",
                        count: vary.len() as u64,
                        max: MAX_VARY as u64,
                    });
                }
                for (n, v) in vary.iter().enumerate() {
                    v.law.check().map_err(|e| bad(&format!("source.vary[{n}].law"), e.to_string()))?;
                    if vary[..n].iter().any(|w| w.path == v.path) {
                        return Err(bad(
                            &format!("source.vary[{n}].path"),
                            format!("`{}` is varied twice", v.path),
                        ));
                    }
                }
            }
            Source::Runs { bundles } => {
                if bundles.is_empty() || bundles.len() > MAX_BUNDLES {
                    return Err(SpecError::TooMany {
                        what: "bundles",
                        count: bundles.len() as u64,
                        max: MAX_BUNDLES as u64,
                    });
                }
            }
            Source::Long { from, to, windows, guard, .. } => {
                if *windows == 0 || *windows > MAX_LONG_WINDOWS {
                    return Err(SpecError::TooMany {
                        what: "windows",
                        count: *windows,
                        max: MAX_LONG_WINDOWS,
                    });
                }
                if from.partial_cmp(to) != Some(std::cmp::Ordering::Less) {
                    return Err(bad("source.to", "the run's end must be after its start".into()));
                }
                if !guard.is_finite() || *guard < 0.0 {
                    return Err(bad("source.guard", format!("{guard} s: not a length")));
                }
            }
        }
        let length = self.window_seconds(None)?;
        if let Source::Long { guard, .. } = &self.source
            && *guard < length
        {
            return Err(bad(
                "source.guard",
                format!(
                    "{guard} s is under one window ({length} s): a window could overlap its neighbour's block"
                ),
            ));
        }
        if let (SplitBy::Block, Source::Long { .. }) = (&self.split.by, &self.source)
            && self.split.block < length
        {
            return Err(bad(
                "split.block",
                format!(
                    "{} s is under one window ({length} s): a window could reach across a whole block \
                     into one of the other side",
                    self.split.block
                ),
            ));
        }
        let SplitSpec { val, test, block, .. } = &self.split;
        if !(val.is_finite() && test.is_finite() && *val >= 0.0 && *test >= 0.0 && val + test < 1.0) {
            return Err(bad("split", format!("val {val} and test {test}: fractions with a sum under 1")));
        }
        if !(block.is_finite() && *block > 0.0) {
            return Err(bad("split.block", format!("{block} s: a block must be longer than 0")));
        }
        if self.shard.windows == 0 || self.shard.windows > MAX_SHARD_WINDOWS {
            return Err(SpecError::TooMany {
                what: "windows in a shard",
                count: u64::from(self.shard.windows),
                max: u64::from(MAX_SHARD_WINDOWS),
            });
        }
        if let StoreSpec::UnitMass { body } = &self.store
            && body.is_empty()
        {
            return Err(bad("store.signal", "a unit-mass store names its body".into()));
        }
        Ok(())
    }

    /// The window's length, seconds: its `Seconds`, or `Shots` times `cycle` (the scene's, given
    /// by the caller; when `None`, a `Shots` window is only checked for its count).
    ///
    /// # Errors
    /// [`SpecError::Invalid`] for a length that is not above 0 and at most
    /// [`MAX_WINDOW_SECONDS`], or a count of shots outside `1..=`[`MAX_WINDOW_SHOTS`].
    pub fn window_seconds(&self, cycle: Option<f64>) -> Result<f64, SpecError> {
        let bad = |why: String| SpecError::Invalid { field: "window.length".into(), why };
        match self.window.length {
            Extent::Seconds(s) if s.is_finite() && s > 0.0 && s <= MAX_WINDOW_SECONDS => Ok(s),
            Extent::Seconds(s) => {
                Err(bad(format!("{s} s is not from 0 (exclusive) to {MAX_WINDOW_SECONDS:e}")))
            }
            Extent::Shots(n) if (1..=MAX_WINDOW_SHOTS).contains(&n) => {
                Ok(cycle.map_or(0.0, |c| f64::from(n) * c))
            }
            Extent::Shots(n) => Err(bad(format!("{n} shots is not from 1 to {MAX_WINDOW_SHOTS}"))),
        }
    }
}
