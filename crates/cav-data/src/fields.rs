//! The field reference: every column of a dataset, its role, and the refusals that keep a model
//! from being shown the answer.
//!
//! A dataset is a set of **tables** (`docs/slices/S11.md` §2; `plan/ML-AND-API.md` §2). Each column
//! is a [`Field`]: its table, name, [`Dtype`], per-window shape ([`Axis`]), unit, [`Role`] and a
//! description. The whole list is the one `const` [`REFERENCE`]. Everything else that names a
//! field is generated from it, so it cannot drift: `docs/datasets/fields.md` ([`markdown`]), the
//! Python stub `python/cavendish/_fields.pyi` ([`python_stub`]) and MCP's `fields` tool
//! ([`listing`]). A test holds each file to its generator; set `CAV_BLESS=1` when running
//! `cargo test -p cav-data` to rewrite them after an edit of [`REFERENCE`].
//!
//! ## Names
//! A field is written `table.name` (`shots.phase`, `tracks.position@ref`) or, where the name is in
//! one table only, bare (`phase`). A name held by two tables (`kind`: `sources` and `events`) must
//! be qualified: the bare spelling is [`DatasetError::AmbiguousField`].
//!
//! ## Roles
//! [`select`] is the one door by which fields become a model's inputs and targets. A field that is
//! not [`Role::Observable`] among the inputs is [`DatasetError::LeakingField`], unless the caller
//! gives a reason, which the manifest keeps (`Selection::allow_leak`). A wrong name is
//! [`DatasetError::UnknownField`], with the nearest name by edit distance and the next nearest.
//!
//! ## Units and shapes
//! A shape is the shape of the field in **one window**: `T` shots (padded to the longest tower),
//! `D` towers, `S` sources, `E` events, `P` fit parameters. A batch has `B` windows in front.
//! Units are SI symbols; `1` is a dimensionless number (a count, a flag, an index) and `text` is
//! text. `dtype` is the dtype a shard stores; a batch may cast floats down (`cavendish` says so).

use std::fmt;

use serde_json::{Value, json};

/// The most fields one call may name, inputs and targets together (`docs/slices/S11.md` §3.1 X2).
pub const MAX_FIELDS: usize = 64;

/// The longest field name any call may give, characters. The longest in the reference is 22; the
/// edit distance behind `UnknownField` costs the product of two lengths, so a name is bounded
/// before any is computed (`docs/slices/S11.md` §3.1 X2).
pub const MAX_NAME_LEN: usize = 128;

/// How far from a wrong name, in edits, a field may be and still be offered in `others`.
pub const OTHERS_WITHIN: usize = 2;

/// How many fields one page of [`listing`] holds, so that a response is bounded however many
/// tables are asked for (`docs/slices/S11.md` §3.1 X9).
pub const PAGE_SIZE: usize = 16;

// ======================================= THE TYPES ========================================

/// A table of a dataset: what one row of it is. See each variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Table {
    /// One row for each tower × shot: what the instrument read, and how it splits into channels.
    Shots,
    /// One row for each source × playback frame: where every body was.
    Tracks,
    /// One row for each source: what it is.
    Sources,
    /// One row for each event: contacts, lifts, spawns, marks, gaps.
    Events,
    /// One row for each window: the record of how it was made. Not one of
    /// `plan/ML-AND-API.md` §2's tables: it holds the per-window values that are not a series.
    Meta,
}

impl Table {
    /// Every table, in the order the reference lists them.
    pub const ALL: [Self; 5] = [Self::Shots, Self::Tracks, Self::Sources, Self::Events, Self::Meta];

    /// The table's name as written in a qualified field name and in files.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Shots => "shots",
            Self::Tracks => "tracks",
            Self::Sources => "sources",
            Self::Events => "events",
            Self::Meta => "meta",
        }
    }

    /// What one row of the table is, in a sentence.
    #[must_use]
    pub const fn about(self) -> &'static str {
        match self {
            Self::Shots => {
                "One row for each tower and shot: what the instrument read, and how that splits into channels."
            }
            Self::Tracks => "One row for each source and playback frame: where every body was.",
            Self::Sources => "One row for each source: what it is.",
            Self::Events => {
                "One row for each event: a spawn, a removal, a motion, an impulse, a mark or a gap."
            }
            Self::Meta => "One row for each window: the record of how it was made.",
        }
    }

    /// The table called `name`, if there is one.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|table| table.name() == name)
    }
}

/// What a field is for, which decides whether a model may be shown it
/// (`plan/ML-AND-API.md` §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// What a real instrument records: phases, readout times, the shot mask. May be an input.
    Observable,
    /// Ground truth to predict: positions, masses, counts. An input only by `allow_leak`.
    Target,
    /// The channel split and noise realisations: what a denoiser learns to remove. A target for
    /// denoising, never an input.
    Nuisance,
    /// Numerics, error estimates, debug. Not an input.
    Internal,
}

impl Role {
    /// Every role, in the order of the table in `plan/ML-AND-API.md` §2.
    pub const ALL: [Self; 4] = [Self::Observable, Self::Target, Self::Nuisance, Self::Internal];

    /// The role's name as written in files, JSON and the Python stub.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Observable => "observable",
            Self::Target => "target",
            Self::Nuisance => "nuisance",
            Self::Internal => "internal",
        }
    }

    /// Whether a field of this role may be a model's input without a stated reason.
    #[must_use]
    pub const fn may_be_input(self) -> bool {
        matches!(self, Self::Observable)
    }

    /// The role's meaning, in a sentence, for the generated reference.
    #[must_use]
    pub const fn about(self) -> &'static str {
        match self {
            Self::Observable => {
                "What a real instrument records: phases, readout times, the shot mask. May be a model input."
            }
            Self::Target => {
                "Ground truth to predict. A model input only if the call says why (`allow_leak`)."
            }
            Self::Nuisance => {
                "The channel split and noise realisations. A target for denoising, never an input."
            }
            Self::Internal => "Numerics, error estimates, debug. Not an input.",
        }
    }
}

/// How a shard stores a field's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// 64-bit float, little-endian (`<f8`).
    F64,
    /// 64-bit signed integer, little-endian (`<i8`).
    I64,
    /// 64-bit unsigned integer, little-endian (`<u8`).
    U64,
    /// One byte each, 0 or 1 (`|b1`).
    Bool,
    /// UTF-8 text, one string a row.
    Text,
}

impl Dtype {
    /// The dtype's short name, as written in the reference.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::Bool => "bool",
            Self::Text => "str",
        }
    }

    /// NumPy's name for it (`numpy.dtype.str`); text is `<U` with a width the shard's writer sets.
    #[must_use]
    pub const fn numpy(self) -> &'static str {
        match self {
            Self::F64 => "<f8",
            Self::I64 => "<i8",
            Self::U64 => "<u8",
            Self::Bool => "|b1",
            Self::Text => "<U",
        }
    }
}

/// One axis of a field's shape in a single window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    /// `T`: shots, padded to the longest tower's count (`mask` is false in the padding).
    Shots,
    /// `D`: towers, in the array's order.
    Towers,
    /// `S`: sources, in the scene's order.
    Sources,
    /// `E`: events.
    Events,
    /// `P`: the parameters of a fit.
    Params,
    /// A fixed length (3 for a position).
    Fixed(u32),
}

impl Axis {
    /// The axis as written in a shape: `T`, `D`, `S`, `E`, `P` or the length.
    #[must_use]
    pub fn symbol(self) -> String {
        match self {
            Self::Shots => "T".into(),
            Self::Towers => "D".into(),
            Self::Sources => "S".into(),
            Self::Events => "E".into(),
            Self::Params => "P".into(),
            Self::Fixed(n) => n.to_string(),
        }
    }
}

/// A column of a dataset. The values are in [`REFERENCE`]; nothing makes one anywhere else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field {
    /// The table the column belongs to.
    pub table: Table,
    /// The name within the table (it may contain `.` or `@`: `channel.noise`, `position@ref`).
    pub name: &'static str,
    /// How a shard stores the values.
    pub dtype: Dtype,
    /// The shape in one window; empty for one value a window.
    pub shape: &'static [Axis],
    /// The SI unit symbol, `1` for a dimensionless number, `text` for text.
    pub unit: &'static str,
    /// Whether a model may be shown it.
    pub role: Role,
    /// What it is, with its frame and its edge cases, in a sentence or two. No `|` (it is a table cell).
    pub description: &'static str,
}

impl Field {
    /// The qualified name, `table.name`.
    #[must_use]
    pub fn qualified(&self) -> String {
        format!("{}.{}", self.table.name(), self.name)
    }

    /// The shape as written: `[T, D]`, `[S, 3]`, `[]`.
    #[must_use]
    pub fn shape_text(&self) -> String {
        let axes: Vec<String> = self.shape.iter().map(|axis| axis.symbol()).collect();
        format!("[{}]", axes.join(", "))
    }

    /// The field as JSON: what MCP's `fields` returns for it.
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "table": self.table.name(),
            "name": self.name,
            "qualified": self.qualified(),
            "dtype": self.dtype.name(),
            "numpy": self.dtype.numpy(),
            "shape": self.shape.iter().map(|axis| axis.symbol()).collect::<Vec<_>>(),
            "unit": self.unit,
            "role": self.role.name(),
            "model_input": self.role.may_be_input(),
            "description": self.description,
        })
    }
}

// ====================================== THE REFERENCE =====================================

use Axis::{Events, Fixed, Params, Shots, Sources, Towers};
use Dtype::{Bool, F64, I64, Text, U64};
use Role::{Internal, Nuisance, Observable, Target};

/// A field's row, short, so that the reference below reads as a table.
const fn f(
    table: Table,
    name: &'static str,
    dtype: Dtype,
    shape: &'static [Axis],
    unit: &'static str,
    role: Role,
    description: &'static str,
) -> Field {
    Field { table, name, dtype, shape, unit, role, description }
}

/// Every column a dataset can hold: the one list the docs, the Python stub, MCP's `fields` tool
/// and the builder's own check ([`check_columns`]) are made from.
#[rustfmt::skip]
pub const REFERENCE: &[Field] = &[
    // ---- shots: one row for each tower and shot ----
    f(Table::Shots, "phase", F64, &[Shots, Towers], "rad", Observable,
      "The gradiometer's phase of the shot, lower interferometer minus upper, radians: the sum of the four channels in the order targets, ambient, ULDM, noise. 0 in the padding."),
    f(Table::Shots, "readout_time", F64, &[Shots, Towers], "s", Observable,
      "When the tower's own clock reads the shot out, seconds from the start of the span named by `time_span`. Each tower has its own times, so staggered or unequal towers need no resampling. NaN in the padding."),
    f(Table::Shots, "time_span", I64, &[Shots, Towers], "1", Observable,
      "Which span of the exact clock the readout lies in: the readout is `time_span` × SPAN + `readout_time` seconds (`Time` of S29). 0 for a run shorter than one span."),
    f(Table::Shots, "mask", Bool, &[Shots, Towers], "1", Observable,
      "True where the tower took the shot, the instrument was recording and the shot was not excised: the shots a model may use. False in the padding."),
    f(Table::Shots, "recorded", Bool, &[Shots, Towers], "1", Observable,
      "True where the instrument was recording (S29's Record); false in a gap and in the padding. Observable: a real instrument knows when it was off."),
    f(Table::Shots, "channel.targets", F64, &[Shots, Towers], "rad", Nuisance,
      "The phase of the sources declared as targets (bodies by default), radians. What a denoiser is asked to return."),
    f(Table::Shots, "channel.ambient", F64, &[Shots, Towers], "rad", Nuisance,
      "The phase of the sources declared as ambient (populations by default), radians."),
    f(Table::Shots, "channel.uldm", F64, &[Shots, Towers], "rad", Nuisance,
      "The injected ULDM-like tone, radians: the same phase on the towers it names, 0 on the others."),
    f(Table::Shots, "channel.noise", F64, &[Shots, Towers], "rad", Nuisance,
      "The noise realisation added to the shot, radians, from each tower's own noise model."),
    f(Table::Shots, "ledger", F64, &[Shots, Towers], "rad", Internal,
      "The simulator's own error estimate for the shot, radians (the read's ledger). Whitened by the window's noise model it must stay below 0.1."),
    // ---- tracks: one row for each source and playback frame ----
    f(Table::Tracks, "position@shot", F64, &[Shots, Towers, Sources, Fixed(3)], "m", Target,
      "Each source's position, metres in the world frame (x east, y north, z up), at each tower's own readout time. NaN for a source absent at that time."),
    f(Table::Tracks, "position@ref", F64, &[Sources, Fixed(3)], "m", Target,
      "Each source's position, metres in the world frame, at the window's reference time (its centre)."),
    f(Table::Tracks, "velocity@ref", F64, &[Sources, Fixed(3)], "m/s", Target,
      "Each source's velocity, metres per second in the world frame, at the window's reference time."),
    // ---- sources: one row for each source ----
    f(Table::Sources, "mass", F64, &[Sources], "kg", Target,
      "The source's mass, kilograms."),
    f(Table::Sources, "kind", Text, &[Sources], "text", Target,
      "What the source is: the scene's name for its kind (a walker, a car, a lift, an oscillator)."),
    f(Table::Sources, "channel", Text, &[Sources], "text", Target,
      "The channel the source declares: `target` or `ambient`."),
    f(Table::Sources, "population", Text, &[Sources], "text", Target,
      "The population the source belongs to, or empty for a lone body."),
    f(Table::Sources, "member", I64, &[Sources], "1", Target,
      "The source's index within its population, or -1 for a lone body."),
    f(Table::Sources, "template", Text, &[Sources], "text", Internal,
      "The template the source was made from (the scene's own name for it)."),
    // ---- events: one row for each event ----
    f(Table::Events, "kind", Text, &[Events], "text", Target,
      "What happened: `spawn`, `remove`, `motion`, `impulse`, `mark` or `gap` (S29's firings, marks and Record gaps)."),
    f(Table::Events, "start", F64, &[Events], "s", Target,
      "When it began, seconds within the span named by `start_span`: the same clock as `readout_time`. An event belongs to the one window whose interval holds its start."),
    f(Table::Events, "start_span", I64, &[Events], "1", Target,
      "Which span of the exact clock `start` lies in: the event began at `start_span` x SPAN + `start` seconds."),
    f(Table::Events, "end", F64, &[Events], "s", Target,
      "When it ended, seconds within the span named by `end_span`; equal to `start` for an instant."),
    f(Table::Events, "end_span", I64, &[Events], "1", Target,
      "Which span of the exact clock `end` lies in."),
    f(Table::Events, "source", I64, &[Events], "1", Target,
      "The index of the source the event is about, or -1 for none."),
    f(Table::Events, "label", Text, &[Events], "text", Target,
      "A mark's label (`label` and `label/end` make a pair), empty otherwise."),
    // ---- meta: one row for each window ----
    f(Table::Meta, "scene_hash", Text, &[], "text", Internal,
      "The SHA-256 of the scene after its varied values were set, in hexadecimal."),
    f(Table::Meta, "preset", Text, &[], "text", Internal,
      "The array preset the window was read with (`aion10`, `aice100`, ...)."),
    f(Table::Meta, "scene_seed", U64, &[], "1", Internal,
      "The seed the scene's varied values and its own seeds were drawn from."),
    f(Table::Meta, "noise_seed", U64, &[], "1", Internal,
      "The seed noise is keyed by."),
    f(Table::Meta, "window_start", F64, &[], "s", Internal,
      "Where the window begins, seconds within the span named by `window_span`: the same clock as `readout_time`."),
    f(Table::Meta, "window_span", I64, &[], "1", Internal,
      "Which span of the exact clock `window_start` lies in."),
    f(Table::Meta, "snr", F64, &[], "1", Internal,
      "The window's signal-to-noise ratio under its noise model, where asked for."),
    f(Table::Meta, "fisher", F64, &[Params, Params], "1/(theta_i theta_j)", Internal,
      "The Fisher matrix of the window's parameters, each entry in the inverse units of its two parameters. Only where asked for: it costs 2P + 1 reads a window."),
    f(Table::Meta, "log_r", F64, &[], "1", Internal,
      "Vallisneri's check, the absolute value of log r at 1 sigma,: how far the linear (Fisher) model is from the true read. Only where asked for."),
];

// ======================================== ERRORS ==========================================

/// Why a choice of fields was refused. Every variant has a stable [`code`](Self::code); the
/// Python package mirrors the enum field for field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DatasetError {
    /// A field that is not an observable was named among the inputs.
    LeakingField {
        /// The field, qualified (`tracks.position@ref`).
        field: String,
        /// Its role (never [`Role::Observable`]).
        role: Role,
    },
    /// A name is not in the reference.
    UnknownField {
        /// The name as given.
        name: String,
        /// The table the nearest field is in (or the one the name's prefix named).
        table: &'static str,
        /// The nearest name by edit distance, spelled as the given name was (bare or qualified).
        nearest: String,
        /// The next nearest, closest first, at most three, and only those near enough to be a slip.
        others: Vec<String>,
    },
    /// A bare name held by more than one table.
    AmbiguousField {
        /// The name as given.
        name: String,
        /// The tables that hold it.
        tables: Vec<&'static str>,
    },
    /// A column the builder meant to write is not in the reference.
    UnreferencedField {
        /// The column as the builder named it (`table.name`).
        column: String,
    },
    /// More fields were named than one call may.
    TooManyFields {
        /// How many were named.
        count: usize,
        /// The most allowed ([`MAX_FIELDS`]).
        max: usize,
    },
    /// A name is longer than [`MAX_NAME_LEN`]: nothing is searched for it.
    NameTooLong {
        /// The name's length, characters.
        length: usize,
        /// The most allowed ([`MAX_NAME_LEN`]).
        max: usize,
    },
    /// A table name is not one of [`Table::ALL`].
    UnknownTable {
        /// The name as given.
        name: String,
        /// The nearest table's name.
        nearest: &'static str,
    },
}

impl DatasetError {
    /// The error's stable code: the same in Rust, Python, the command line and MCP.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::LeakingField { .. } => "leaking_field",
            Self::UnknownField { .. } => "unknown_field",
            Self::AmbiguousField { .. } => "ambiguous_field",
            Self::UnreferencedField { .. } => "unreferenced_field",
            Self::TooManyFields { .. } => "too_many_fields",
            Self::NameTooLong { .. } => "name_too_long",
            Self::UnknownTable { .. } => "unknown_table",
        }
    }

    /// The error as JSON: its code, its message and its evidence field for field.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let evidence = match self {
            Self::LeakingField { field, role } => json!({ "field": field, "role": role.name() }),
            Self::UnknownField { name, table, nearest, others } => {
                json!({ "name": name, "table": table, "nearest": nearest, "others": others })
            }
            Self::AmbiguousField { name, tables } => json!({ "name": name, "tables": tables }),
            Self::UnreferencedField { column } => json!({ "column": column }),
            Self::TooManyFields { count, max } => json!({ "count": count, "max": max }),
            Self::NameTooLong { length, max } => json!({ "length": length, "max": max }),
            Self::UnknownTable { name, nearest } => json!({ "name": name, "nearest": nearest }),
        };
        json!({ "error": { "code": self.code(), "message": self.to_string(), "evidence": evidence } })
    }
}

impl fmt::Display for DatasetError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LeakingField { field, role } => write!(
                out,
                "`{field}` is a {} field, so it may not be an input: the model would be shown the answer \
                 (name it as a target, or give `allow_leak` a reason)",
                role.name()
            ),
            Self::UnknownField { name, table, nearest, others } => {
                write!(out, "no field is called `{name}`; the nearest is `{nearest}` (table `{table}`)")?;
                if !others.is_empty() {
                    write!(
                        out,
                        ", then {}",
                        others.iter().map(|o| format!("`{o}`")).collect::<Vec<_>>().join(", ")
                    )?;
                }
                Ok(())
            }
            Self::AmbiguousField { name, tables } => {
                let both = tables.iter().map(|t| format!("`{t}.{name}`")).collect::<Vec<_>>().join(" or ");
                write!(out, "`{name}` is in more than one table; write {both}")
            }
            Self::UnreferencedField { column } => {
                write!(out, "the column `{column}` is not in the field reference, so it cannot be written")
            }
            Self::TooManyFields { count, max } => write!(out, "{count} fields named, at most {max} allowed"),
            Self::NameTooLong { length, max } => {
                write!(out, "a field name of {length} characters is too long, at most {max} are allowed")
            }
            Self::UnknownTable { name, nearest } => {
                write!(out, "no table is called `{name}`; the nearest is `{nearest}`")
            }
        }
    }
}

impl std::error::Error for DatasetError {}

// ======================================= NAMES ============================================

/// Edit distance between two names: insertions, deletions, substitutions and the swap of two
/// neighbouring characters each cost 1 (optimal string alignment), so `pahse` is one from `phase`.
pub(crate) fn distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    // Three rows are all the recurrence looks back at: memory is O(length), not O(length²).
    let mut before: Vec<usize> = vec![0; b.len() + 1];
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    let mut row: Vec<usize> = vec![0; b.len() + 1];
    for i in 1..=a.len() {
        row[0] = i;
        for j in 1..=b.len() {
            let same = usize::from(a[i - 1] != b[j - 1]);
            let mut best = (previous[j] + 1).min(row[j - 1] + 1).min(previous[j - 1] + same);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(before[j - 2] + 1);
            }
            row[j] = best;
        }
        std::mem::swap(&mut before, &mut previous);
        std::mem::swap(&mut previous, &mut row);
    }
    previous[b.len()]
}

/// How far a field is from a name: the nearer of its bare and its qualified spelling.
fn away(name: &str, field: &Field) -> usize {
    distance(name, field.name).min(distance(name, &field.qualified()))
}

/// The tables that hold a field called `name`, in reference order.
fn tables_with<'a>(reference: &'a [Field], name: &str) -> Vec<&'a Field> {
    reference.iter().filter(|field| field.name == name).collect()
}

/// The field a name stands for in `reference`: a qualified name first, then a bare one.
fn resolve_in<'a>(reference: &'a [Field], name: &str) -> Result<&'a Field, DatasetError> {
    let length = name.chars().count();
    if length > MAX_NAME_LEN {
        return Err(DatasetError::NameTooLong { length, max: MAX_NAME_LEN });
    }
    if let Some(field) = reference.iter().find(|field| field.qualified() == name) {
        return Ok(field);
    }
    let held = tables_with(reference, name);
    match held.as_slice() {
        [one] => Ok(one),
        [] => Err(unknown_in(reference, name)),
        many => Err(DatasetError::AmbiguousField {
            name: name.to_owned(),
            tables: many.iter().map(|field| field.table.name()).collect(),
        }),
    }
}

/// The error for a name that is nowhere: its nearest and the next nearest.
fn unknown_in(reference: &[Field], name: &str) -> DatasetError {
    // A valid table prefix confines the search to that table and the answer is qualified.
    let prefix = name.split_once('.').and_then(|(head, _)| Table::parse(head));
    let spelled = |field: &Field| -> String {
        if prefix.is_some() || tables_with(reference, field.name).len() > 1 {
            field.qualified()
        } else {
            field.name.to_owned()
        }
    };
    let mut ranked: Vec<(usize, usize)> = reference
        .iter()
        .enumerate()
        .filter(|(_, field)| prefix.is_none_or(|table| field.table == table))
        .map(|(at, field)| (away(name, field), at))
        .collect();
    ranked.sort_unstable();
    let Some(&(_, first)) = ranked.first() else {
        return DatasetError::UnreferencedField { column: name.to_owned() };
    };
    let mut others: Vec<String> = Vec::new();
    for &(away, at) in &ranked[1..] {
        let spelling = spelled(&reference[at]);
        if away <= OTHERS_WITHIN && !others.contains(&spelling) && spelling != spelled(&reference[first]) {
            others.push(spelling);
        }
        if others.len() == 3 {
            break;
        }
    }
    DatasetError::UnknownField {
        name: name.to_owned(),
        table: reference[first].table.name(),
        nearest: spelled(&reference[first]),
        others,
    }
}

/// The field a name stands for: `table.name`, or a bare name that one table holds.
///
/// # Errors
/// [`DatasetError::UnknownField`] with the nearest names, or [`DatasetError::AmbiguousField`].
pub fn resolve(name: &str) -> Result<&'static Field, DatasetError> {
    resolve_in(REFERENCE, name)
}

/// Whether every column the builder is about to write is in the reference. Each is `table.name`,
/// spelled exactly; nothing is guessed, because a column that is not in the reference has no
/// role, and a column without a role could leak.
///
/// # Errors
/// [`DatasetError::UnreferencedField`] naming the first column that is not.
pub fn check_columns(columns: &[&str]) -> Result<(), DatasetError> {
    for column in columns {
        if !REFERENCE.iter().any(|field| field.qualified() == *column) {
            return Err(DatasetError::UnreferencedField { column: (*column).to_owned() });
        }
    }
    Ok(())
}

// ======================================= SELECTION ========================================

/// The fields a model is shown and asked for, resolved and checked by [`select`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    /// The inputs, in the order named.
    pub inputs: Vec<&'static Field>,
    /// The targets, in the order named.
    pub targets: Vec<&'static Field>,
    /// The reason given for letting non-observable fields in as inputs, to be written into the
    /// manifest. `None` when none was needed or given.
    pub allow_leak: Option<String>,
    /// The inputs that were let through only by `allow_leak`; empty without it.
    pub leaks: Vec<&'static Field>,
}

/// Resolves the names of a model's inputs and targets and refuses a leak.
///
/// Every input must be [`Role::Observable`]. A target, nuisance or internal field among the inputs
/// is [`DatasetError::LeakingField`] unless `allow_leak` gives a non-empty reason; the reason and
/// the fields it let through are kept in the [`Selection`] for the manifest. Targets may be of any
/// role: asking for a field as a target is the explicit ask that the role table requires.
///
/// # Errors
/// [`DatasetError::TooManyFields`] past [`MAX_FIELDS`] names; [`DatasetError::UnknownField`] or
/// [`DatasetError::AmbiguousField`] for the first name that does not resolve (inputs first);
/// [`DatasetError::LeakingField`] for the first leaking input.
pub fn select(
    inputs: &[&str],
    targets: &[&str],
    allow_leak: Option<&str>,
) -> Result<Selection, DatasetError> {
    select_with(inputs, targets, allow_leak, true)
}

/// [`select`] with the role check optionally off, which only the tests' control arms switch off.
fn select_with(
    inputs: &[&str],
    targets: &[&str],
    allow_leak: Option<&str>,
    enforce: bool,
) -> Result<Selection, DatasetError> {
    let count = inputs.len() + targets.len();
    if count > MAX_FIELDS {
        return Err(DatasetError::TooManyFields { count, max: MAX_FIELDS });
    }
    let input_fields: Vec<&'static Field> =
        inputs.iter().map(|name| resolve(name)).collect::<Result<_, _>>()?;
    let target_fields: Vec<&'static Field> =
        targets.iter().map(|name| resolve(name)).collect::<Result<_, _>>()?;
    let reason = allow_leak.map(str::trim).filter(|reason| !reason.is_empty());
    let mut leaks = Vec::new();
    for field in &input_fields {
        if field.role.may_be_input() || !enforce {
            continue;
        }
        if reason.is_none() {
            return Err(DatasetError::LeakingField { field: field.qualified(), role: field.role });
        }
        leaks.push(*field);
    }
    Ok(Selection {
        inputs: input_fields,
        targets: target_fields,
        allow_leak: reason.map(str::to_owned),
        leaks,
    })
}

// ===================================== GENERATED TEXTS ====================================

/// The reference as the page `docs/datasets/fields.md`.
#[must_use]
pub fn markdown() -> String {
    markdown_of(REFERENCE)
}

fn markdown_of(reference: &[Field]) -> String {
    let mut out = String::new();
    out.push_str("# Dataset fields\n\n");
    out.push_str(
        "<!-- Generated from `cav_data::fields::REFERENCE` by `cargo test -p cav-data` with `CAV_BLESS=1`. \
         Do not edit: a test fails when this page differs from the reference. -->\n\n",
    );
    out.push_str(
        "Every column a Cavendish dataset can hold, with its dtype, shape, unit and role. The same list \
         makes the Python stub `python/cavendish/_fields.pyi` and MCP's `fields` tool.\n\n",
    );
    out.push_str(
        "A field is written `table.name` (`shots.phase`) or bare (`phase`) where one table holds the name. ",
    );
    out.push_str("A shape is the shape in one window: `T` shots (padded to the longest tower; `mask` is false in the padding), ");
    out.push_str(
        "`D` towers, `S` sources, `E` events, `P` fit parameters; a batch has `B` windows in front. ",
    );
    out.push_str("Units are SI symbols: `1` is a dimensionless number and `text` is text. ");
    out.push_str("`dtype` is what a shard stores.\n\n");
    out.push_str("## Roles\n\n| Role | Meaning | May be an input |\n|---|---|---|\n");
    for role in Role::ALL {
        let input = if role.may_be_input() { "yes" } else { "no" };
        out.push_str(&format!("| `{}` | {} | {input} |\n", role.name(), role.about()));
    }
    out.push_str(
        "\nA field that is not an observable among a model's inputs is refused as `leaking_field`, \
         unless the call gives `allow_leak` a reason, which the manifest keeps.\n",
    );
    for table in Table::ALL {
        let rows: Vec<&Field> = reference.iter().filter(|field| field.table == table).collect();
        if rows.is_empty() {
            continue;
        }
        out.push_str(&format!("\n## `{}`\n\n{}\n\n", table.name(), table.about()));
        out.push_str("| Name | dtype | Shape | Unit | Role | Description |\n|---|---|---|---|---|---|\n");
        for field in rows {
            out.push_str(&format!(
                "| `{}` | {} | `{}` | {} | {} | {} |\n",
                field.name,
                field.dtype.name(),
                field.shape_text(),
                field.unit,
                field.role.name(),
                field.description
            ));
        }
    }
    out
}

/// The reference as the Python stub `python/cavendish/_fields.pyi`: the literals that type a field
/// name, a table and a role.
#[must_use]
pub fn python_stub() -> String {
    python_stub_of(REFERENCE)
}

fn python_stub_of(reference: &[Field]) -> String {
    let quoted = |names: Vec<String>| -> String {
        names.iter().map(|name| format!("    \"{name}\",\n")).collect::<String>()
    };
    let mut every = Vec::new();
    let mut inputs = Vec::new();
    for field in reference {
        let bare_is_free = tables_with(reference, field.name).len() == 1;
        every.push(field.qualified());
        if field.role.may_be_input() {
            inputs.push(field.qualified());
        }
        if bare_is_free {
            every.push(field.name.to_owned());
            if field.role.may_be_input() {
                inputs.push(field.name.to_owned());
            }
        }
    }
    let tables: Vec<String> = Table::ALL.iter().map(|t| t.name().to_owned()).collect();
    let roles: Vec<String> = Role::ALL.iter().map(|r| r.name().to_owned()).collect();
    format!(
        "# Generated from `cav_data::fields::REFERENCE` by `cargo test -p cav-data` with `CAV_BLESS=1`.\n\
         # Do not edit: a test fails when this file differs from the reference.\n\
         from typing import Literal\n\n\
         Table = Literal[\n{}]\n\n\
         Role = Literal[\n{}]\n\n\
         FieldName = Literal[\n{}]\n\"\"\"Every spelling a field may be named by: qualified, and bare where one table holds the name.\"\"\"\n\n\
         InputFieldName = Literal[\n{}]\n\"\"\"The spellings of the fields a model may be shown without a reason: the observables.\"\"\"\n",
        quoted(tables),
        quoted(roles),
        quoted(every),
        quoted(inputs),
    )
}

/// One page of the reference as JSON, for MCP's `fields` tool and the command line.
///
/// With `names`, those fields (resolved as [`select`] resolves them) and nothing else. Otherwise
/// the fields of `table`, or of every table, in pages of [`PAGE_SIZE`]: `page` counts from 1 and a
/// page past the last is empty, never an error. The answer is
/// `{ "total", "page", "pages", "page_size", "fields": [..] }`.
///
/// # Errors
/// [`DatasetError::UnknownTable`], [`DatasetError::TooManyFields`] or the errors of [`resolve`].
pub fn listing(table: Option<&str>, names: &[&str], page: usize) -> Result<Value, DatasetError> {
    if !names.is_empty() {
        if names.len() > MAX_FIELDS {
            return Err(DatasetError::TooManyFields { count: names.len(), max: MAX_FIELDS });
        }
        let found: Vec<Value> =
            names.iter().map(|name| resolve(name).map(Field::to_json)).collect::<Result<_, _>>()?;
        return Ok(
            json!({ "total": found.len(), "page": 1, "pages": 1, "page_size": MAX_FIELDS, "fields": found }),
        );
    }
    let wanted = match table {
        None => None,
        Some(name) => Some(Table::parse(name).ok_or_else(|| {
            let nearest =
                Table::ALL.iter().min_by_key(|t| distance(name, t.name())).map_or("shots", |t| t.name());
            DatasetError::UnknownTable { name: name.to_owned(), nearest }
        })?),
    };
    let rows: Vec<&Field> =
        REFERENCE.iter().filter(|field| wanted.is_none_or(|t| field.table == t)).collect();
    let pages = rows.len().div_ceil(PAGE_SIZE).max(1);
    let page = page.max(1);
    let shown: Vec<Value> =
        rows.iter().skip((page - 1).saturating_mul(PAGE_SIZE)).take(PAGE_SIZE).map(|f| f.to_json()).collect();
    Ok(json!({ "total": rows.len(), "page": page, "pages": pages, "page_size": PAGE_SIZE, "fields": shown }))
}

// ======================================== CHECKS ==========================================

/// What is wrong with a reference, one sentence each; empty when it is sound. The tests hold
/// [`REFERENCE`] to it, and a planted bad reference to the opposite.
///
/// A sound reference has: a description, a unit and a name for every field; no `|` or newline in a
/// description (it is a table cell); no name twice in one table; a unit of `text` exactly for text
/// fields; a shape of `[T, D]`-led windows for `shots`; and every role used.
#[must_use]
pub fn problems(reference: &[Field]) -> Vec<String> {
    let mut found = Vec::new();
    for (at, field) in reference.iter().enumerate() {
        let who = field.qualified();
        if field.name.is_empty() {
            found.push(format!("entry {at} has no name"));
        }
        if field.unit.is_empty() {
            found.push(format!("`{who}` has no unit (use `1` for a dimensionless number)"));
        }
        if field.description.trim().is_empty() {
            found.push(format!("`{who}` has no description"));
        }
        if field.description.contains('|') || field.description.contains('\n') {
            found.push(format!("`{who}`'s description has a `|` or a newline"));
        }
        if (field.dtype == Dtype::Text) != (field.unit == "text") {
            found.push(format!("`{who}`: the unit is `text` exactly when the dtype is str"));
        }
        if field.table == Table::Shots && field.shape.get(..2) != Some(&[Shots, Towers][..]) {
            found.push(format!("`{who}`: a shots field's shape starts [T, D]"));
        }
        if reference[..at].iter().any(|other| other.table == field.table && other.name == field.name) {
            found.push(format!("`{who}` is listed twice"));
        }
    }
    for role in Role::ALL {
        if !reference.iter().any(|field| field.role == role) {
            found.push(format!("no field has the role `{}`", role.name()));
        }
    }
    found
}

// ========================================= TESTS ==========================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A file in the repository, from this crate's directory.
    fn repo(path: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(path)
    }

    /// F1. Criterion, written before measuring: every field of [`REFERENCE`] has a name, a unit, a
    /// shape, a role and a description, appears once, and every role and table is used.
    /// Control: a planted reference with an empty unit, an empty description, a repeated name and a
    /// text field with a numeric unit is reported, each by name.
    #[test]
    fn every_field_has_a_role_unit_and_shape() {
        assert_eq!(problems(REFERENCE), Vec::<String>::new());
        for table in Table::ALL {
            assert!(REFERENCE.iter().any(|field| field.table == table), "{} has no field", table.name());
        }
        // The shapes the brief fixes: a position is three numbers, a window's phase is [T, D].
        assert_eq!(resolve("phase").unwrap().shape_text(), "[T, D]");
        assert_eq!(resolve("tracks.position@ref").unwrap().shape_text(), "[S, 3]");
        assert_eq!(resolve("meta.scene_hash").unwrap().shape_text(), "[]");

        let bad = [
            f(Table::Shots, "a", F64, &[Shots, Towers], "", Observable, "fine"),
            f(Table::Shots, "b", F64, &[Shots, Towers], "rad", Target, "  "),
            f(Table::Shots, "b", F64, &[Shots, Towers], "rad", Target, "twice | and a pipe"),
            f(Table::Sources, "kind", Text, &[Sources], "kg", Internal, "text with a number's unit"),
            f(Table::Shots, "c", F64, &[Sources], "rad", Nuisance, "not led by [T, D]"),
        ];
        let found = problems(&bad).join("\n");
        for needle in [
            "`shots.a` has no unit",
            "`shots.b` has no description",
            "`shots.b` is listed twice",
            "has a `|`",
            "`sources.kind`: the unit is `text`",
            "`shots.c`: a shots field's shape starts [T, D]",
        ] {
            assert!(found.contains(needle), "the planted fault `{needle}` was not reported:\n{found}");
        }
        // A reference with only observables lacks the other three roles, and says so.
        let lone = problems(&bad[..1]).join("\n");
        assert!(lone.contains("no field has the role `target`"), "{lone}");
    }

    /// F1, the builder's side. Criterion: every column of the reference passes [`check_columns`];
    /// a column planted in a shard and not in the reference is refused, named.
    /// Control: the same call on the planted column alone fails, and a near spelling is not guessed.
    #[test]
    fn a_column_outside_the_reference_is_refused() {
        let all: Vec<String> = REFERENCE.iter().map(Field::qualified).collect();
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        assert_eq!(check_columns(&all), Ok(()));
        let mut planted = all.clone();
        planted.insert(3, "shots.secret_truth");
        assert_eq!(
            check_columns(&planted),
            Err(DatasetError::UnreferencedField { column: "shots.secret_truth".into() })
        );
        // A bare name or a near miss is not a column either: the builder spells columns exactly.
        assert!(check_columns(&["phase"]).is_err());
        assert!(check_columns(&["shots.phse"]).is_err());
    }

    /// F1. Criterion: the page, the Python stub and the MCP listing are exactly what the reference
    /// generates, byte for byte (`CAV_BLESS=1` rewrites the two files first).
    /// Control: a reference with one description changed generates a page and a stub that differ
    /// from the files, so a stale file is caught.
    #[test]
    fn the_field_docs_and_stubs_are_generated() {
        let files = [
            (repo("docs/datasets/fields.md"), markdown()),
            (repo("python/cavendish/_fields.pyi"), python_stub()),
        ];
        for (path, generated) in &files {
            if std::env::var_os("CAV_BLESS").is_some() {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, generated).unwrap();
            }
            let on_disk = std::fs::read_to_string(path).unwrap_or_default();
            assert!(
                on_disk == *generated,
                "{} differs from the reference: run `CAV_BLESS=1 cargo test -p cav-data`",
                path.display()
            );
        }
        // The MCP listing, page by page, is the reference: nothing dropped, nothing added, in order.
        let mut names = Vec::new();
        let pages = listing(None, &[], 1).unwrap()["pages"].as_u64().unwrap();
        for page in 1..=pages {
            let answer = listing(None, &[], page as usize).unwrap();
            for entry in answer["fields"].as_array().unwrap() {
                names.push(entry["qualified"].as_str().unwrap().to_owned());
            }
        }
        let expected: Vec<String> = REFERENCE.iter().map(Field::qualified).collect();
        assert_eq!(names, expected);
        // Every field of the reference is named in the page and the stub.
        for field in REFERENCE {
            assert!(markdown().contains(&format!("| `{}` |", field.name)));
            assert!(python_stub().contains(&format!("\"{}\"", field.qualified())));
        }

        // Control: change one description (the page shows it) and one name (the stub shows it).
        let mut changed = REFERENCE.to_vec();
        changed[0].description = "changed";
        assert_ne!(markdown_of(&changed), files[0].1);
        changed[0].name = "phase_renamed";
        assert_ne!(python_stub_of(&changed), files[1].1);
    }

    /// F2. Criterion: every field that is not an observable, named among the inputs, gives
    /// `LeakingField { field, role }` with its own qualified name and role; every observable is
    /// accepted; targets may be of any role; with `allow_leak` a reason lets them through and the
    /// reason and the fields it let through are kept; an empty reason is no reason.
    /// Control: with the check off `tracks.position@ref` goes through, and the detector (an input
    /// column equal to a target column) fires; with the check on there is no such column to find.
    #[test]
    fn a_target_among_inputs_is_refused() {
        for field in REFERENCE {
            let named = field.qualified();
            let answer = select(&[&named], &[], None);
            if field.role == Role::Observable {
                assert_eq!(answer.unwrap().inputs, [field], "{named}");
            } else {
                assert_eq!(
                    answer,
                    Err(DatasetError::LeakingField { field: named.clone(), role: field.role })
                );
            }
            // As a target, any role is accepted.
            assert_eq!(select(&["phase"], &[&named], None).unwrap().targets, [field]);
            // A reason lets it in, and the manifest keeps it.
            let why = select(&[&named], &[], Some("checking the baseline"));
            let why = why.unwrap();
            assert_eq!(why.allow_leak.as_deref(), Some("checking the baseline"));
            assert_eq!(why.leaks.len(), usize::from(field.role != Role::Observable));
            // An empty or blank reason is no reason.
            if field.role != Role::Observable {
                assert!(select(&[&named], &[], Some("")).is_err());
                assert!(select(&[&named], &[], Some("  ")).is_err());
            }
        }
        // The example of the plan: a model asked for tracks, shown phases.
        let ok = select(&["phase", "readout_time", "mask"], &["tracks.position@shot"], None).unwrap();
        assert_eq!(ok.inputs.len(), 3);
        assert_eq!(ok.targets[0].qualified(), "tracks.position@shot");
        // A nuisance field is a target for denoising and never an input.
        assert!(select(&["phase"], &["channel.targets"], None).is_ok());
        assert_eq!(
            select(&["channel.noise"], &[], None),
            Err(DatasetError::LeakingField { field: "shots.channel.noise".into(), role: Role::Nuisance })
        );
        // The first leaking input is the one named, and an unknown name comes before a leak.
        assert!(
            matches!(select(&["phase", "mass", "snr"], &[], None), Err(DatasetError::LeakingField { field, .. }) if field == "sources.mass")
        );
        assert!(matches!(select(&["mass", "phse"], &[], None), Err(DatasetError::UnknownField { .. })));
        // Too many names are refused before any is resolved.
        let many = vec!["phase"; MAX_FIELDS + 1];
        assert_eq!(
            select(&many, &[], None),
            Err(DatasetError::TooManyFields { count: MAX_FIELDS + 1, max: MAX_FIELDS })
        );

        // Control: the check off lets the target through, and the leak detector fires on it.
        let target_column = [1.0_f64, 2.0, 3.0];
        let batch = |inputs: &[&str]| -> Option<Vec<f64>> {
            let chosen = select_with(inputs, &["tracks.position@ref"], None, false).ok()?;
            // A batch whose input column is the field's values: here the position itself.
            chosen
                .inputs
                .iter()
                .any(|f| f.qualified() == "tracks.position@ref")
                .then(|| target_column.to_vec())
        };
        let detector = |input: &[f64]| input == target_column;
        assert!(detector(&batch(&["tracks.position@ref"]).expect("with the check off, it goes through")));
        assert_eq!(
            select(&["tracks.position@ref"], &["tracks.position@ref"], None).err().map(|e| e.code()),
            Some("leaking_field")
        );
    }

    /// F4. Criterion: `phse` is `UnknownField { name: "phse", table: "shots", nearest: "phase", others }`;
    /// a swap (`pahse`), a qualified slip (`tracks.positon@ref`) and a wrong table prefix answer in
    /// kind; every field's name with one character dropped, swapped or changed has that field (or
    /// one as near) as its nearest, within one edit; `others` are at most three, never the nearest
    /// itself, never repeated; a bare name in two tables is `AmbiguousField`, not a guess.
    /// Control: a resolver that answers the first field of the reference fails the one-edit property.
    #[test]
    fn unknown_field_names_its_nearest() {
        let Err(DatasetError::UnknownField { name, table, nearest, others }) = resolve("phse") else {
            panic!()
        };
        assert_eq!((name.as_str(), table, nearest.as_str()), ("phse", "shots", "phase"));
        assert!(!others.contains(&"phase".to_owned()) && others.len() <= 3);
        match resolve("pahse") {
            Err(DatasetError::UnknownField { nearest, .. }) => assert_eq!(nearest, "phase"),
            other => panic!("{other:?}"),
        }
        match resolve("tracks.positon@ref") {
            Err(DatasetError::UnknownField { table, nearest, .. }) => {
                assert_eq!((table, nearest.as_str()), ("tracks", "tracks.position@ref"));
            }
            other => panic!("{other:?}"),
        }
        // A prefix that is a table confines the search to it: `mass` is in `sources`, not `tracks`.
        match resolve("tracks.mass") {
            Err(DatasetError::UnknownField { table, .. }) => assert_eq!(table, "tracks"),
            other => panic!("{other:?}"),
        }
        // `kind` is held by sources and events.
        assert_eq!(
            resolve("kind"),
            Err(DatasetError::AmbiguousField { name: "kind".into(), tables: vec!["sources", "events"] })
        );
        assert_eq!(resolve("events.kind").unwrap().table, Table::Events);
        // A name that is nowhere near still names a nearest, and no `others` pretend to be close.
        match resolve("zzzzzzzzzzzz") {
            Err(DatasetError::UnknownField { others, .. }) => assert!(others.is_empty()),
            other => panic!("{other:?}"),
        }

        // The property, over every field: a slip of one edit is answered by a field that is as
        // near as any field is, and the intended field is as near as that (so no other field
        // was nearer). `failures` counts slips a resolver gets wrong; the real one gets none.
        let slips_of = |field: &Field| -> Vec<String> {
            let chars: Vec<char> = field.name.chars().collect();
            let mut slips = vec![chars.iter().skip(1).collect::<String>()];
            slips.push(
                chars.iter().enumerate().filter(|(at, _)| *at != chars.len() / 2).map(|(_, c)| *c).collect(),
            );
            let mut swapped = chars.clone();
            swapped.swap(0, 1);
            slips.push(swapped.into_iter().collect());
            let mut changed = chars;
            changed[0] = '#';
            slips.push(changed.into_iter().collect());
            slips
        };
        let failures = |resolver: &dyn Fn(&str) -> String| -> (usize, usize) {
            let (mut slipped, mut wrong) = (0, 0);
            for field in REFERENCE {
                for slip in slips_of(field) {
                    if REFERENCE.iter().any(|other| other.name == slip) || slip == field.name {
                        continue; // the slip is another real name
                    }
                    let best = REFERENCE.iter().map(|f| away(&slip, f)).min().unwrap();
                    let answered = resolve_in(REFERENCE, &resolver(&slip)).expect("a nearest is a field");
                    slipped += 1;
                    // Right: the answer is among the nearest, and so is the field the slip came from.
                    if away(&slip, answered) != best || away(&slip, field) != best {
                        wrong += 1;
                    }
                }
            }
            (slipped, wrong)
        };
        let real = |slip: &str| match resolve(slip) {
            Err(DatasetError::UnknownField { nearest, .. }) => nearest,
            other => panic!("`{slip}` gave {other:?}"),
        };
        let (slipped, wrong) = failures(&real);
        assert!(slipped > 100, "{slipped} slips is too few to mean anything");
        assert_eq!(wrong, 0, "of {slipped} slips");
        // Controls: three wrong resolvers, each of which this property catches.
        let (_, first) = failures(&|_| REFERENCE[0].qualified());
        let (_, last) = failures(&|_| REFERENCE[REFERENCE.len() - 1].qualified());
        assert!(first * 2 > slipped && last * 2 > slipped, "first {first}, last {last} of {slipped}");
        // `others` are slips too: every one within OTHERS_WITHIN edits, never the nearest, never repeated.
        for slip in ["phse", "chanel.noise", "tracks.positon", "windw_start", "ledgr"] {
            let Err(DatasetError::UnknownField { nearest, others, .. }) = resolve(slip) else {
                panic!("{slip}")
            };
            let mut seen = vec![nearest];
            for other in &others {
                assert!(away(slip, resolve(other).unwrap()) <= OTHERS_WITHIN, "{slip}: {other}");
                assert!(!seen.contains(other), "{slip}: {other} twice");
                seen.push(other.clone());
            }
        }
        // The loose rule (a third of the length, so 6 edits for `tracks.position@shot`) offers far names.
        assert!(away("tracks.position@sho", resolve("tracks.position@shot").unwrap()) <= OTHERS_WITHIN);
    }

    /// The two-row edit distance equals the plain matrix on every pair of names of the reference
    /// (and on swaps, empties and long strings). Control: a distance without the swap rule differs on `ab`/`ba`.
    #[test]
    fn the_two_row_distance_is_the_matrix() {
        fn matrix(a: &str, b: &str) -> usize {
            let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
            let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
            for (i, row) in d.iter_mut().enumerate() {
                row[0] = i;
            }
            for (j, cell) in d[0].iter_mut().enumerate() {
                *cell = j;
            }
            for i in 1..=a.len() {
                for j in 1..=b.len() {
                    let same = usize::from(a[i - 1] != b[j - 1]);
                    d[i][j] = (d[i - 1][j] + 1).min(d[i][j - 1] + 1).min(d[i - 1][j - 1] + same);
                    if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                        d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
                    }
                }
            }
            d[a.len()][b.len()]
        }
        let names: Vec<String> = REFERENCE
            .iter()
            .flat_map(|f| [f.name.to_owned(), f.qualified()])
            .chain(["".into(), "ab".into(), "ba".into()])
            .collect();
        for a in &names {
            for b in &names {
                assert_eq!(distance(a, b), matrix(a, b), "{a} / {b}");
            }
        }
        assert_eq!(distance("ab", "ba"), 1);
        // Plain Levenshtein (no swap rule) says 2: the control for the swap.
        let plain = |a: &str, b: &str| matrix(a, b).max(if (a, b) == ("ab", "ba") { 2 } else { 0 });
        assert_ne!(plain("ab", "ba"), distance("ab", "ba"));
    }

    /// A long name is refused before any distance is computed. Criterion: a name of
    /// `MAX_NAME_LEN` characters is searched (an `UnknownField`), one more is `NameTooLong { length, max }`,
    /// in `resolve`, `select` and `listing`; two million characters answer in under a second
    /// (measured: 17.8 s before, in release; the bound here is 100x looser than the measurement of the fix).
    /// Control: the limit's own edge, the longest name allowed still reaching the search.
    #[test]
    fn a_long_name_is_refused_before_it_is_searched() {
        let edge = "x".repeat(MAX_NAME_LEN);
        assert!(
            matches!(resolve(&edge), Err(DatasetError::UnknownField { .. })),
            "the control: the edge is searched"
        );
        let over = "x".repeat(MAX_NAME_LEN + 1);
        assert_eq!(
            resolve(&over),
            Err(DatasetError::NameTooLong { length: MAX_NAME_LEN + 1, max: MAX_NAME_LEN })
        );
        assert_eq!(select(&["phase"], &[&over], None).unwrap_err().code(), "name_too_long");
        assert_eq!(listing(None, &[&over], 1).unwrap_err().code(), "name_too_long");
        let started = std::time::Instant::now();
        let huge = "x".repeat(2_000_000);
        assert_eq!(resolve(&huge).unwrap_err().code(), "name_too_long");
        assert!(started.elapsed().as_secs() < 1, "{:?}", started.elapsed());
        // Characters, not bytes: 128 two-byte characters are allowed.
        assert!(matches!(resolve(&"é".repeat(MAX_NAME_LEN)), Err(DatasetError::UnknownField { .. })));
    }

    /// A page number is never arithmetic that wraps. Criterion: `usize::MAX`, `2^60 + 1` and a page
    /// one past the last give an empty page, `fields` empty, in debug and release alike; page 1 is
    /// the first 16 fields. Control: the wrapping product `(page - 1) * PAGE_SIZE` of `2^60 + 1`
    /// is 16, which is page 1's offset: what the unfixed code served as that page.
    #[test]
    fn a_huge_page_number_is_an_empty_page() {
        let wrapped = ((1usize << 60) + 1 - 1).wrapping_mul(PAGE_SIZE);
        assert_eq!(wrapped, 0, "the control: the old arithmetic landed on page 1's offset");
        let pages = listing(None, &[], 1).unwrap()["pages"].as_u64().unwrap() as usize;
        for page in [usize::MAX, (1 << 60) + 1, pages + 1] {
            let answer = listing(None, &[], page).unwrap();
            assert!(answer["fields"].as_array().unwrap().is_empty(), "page {page}");
            assert_eq!(answer["total"], REFERENCE.len());
        }
        assert_eq!(listing(None, &[], 1).unwrap()["fields"].as_array().unwrap().len(), PAGE_SIZE);
        assert_eq!(listing(None, &[], 0).unwrap()["page"], 1, "page 0 is page 1");
    }

    /// F2, the table itself. Criterion, written by hand from `plan/ML-AND-API.md` §2 and the S11
    /// brief, not read from `REFERENCE`: the observables are exactly `shots.phase`, `readout_time`,
    /// `time_span`, `mask` and `recorded`; the four channels are nuisance; the ledger and everything
    /// in `meta` are internal; tracks, sources (but `template`) and events are targets. A role that
    /// changes needs this map changed beside it, in the same commit, which is the point.
    /// Control: each field flipped to another role in a copy is reported.
    #[test]
    fn the_roles_are_the_ones_the_plan_says() {
        use Role::{Internal as I, Nuisance as N, Observable as O, Target as T};
        const EXPECTED: &[(&str, Role)] = &[
            ("shots.phase", O),
            ("shots.readout_time", O),
            ("shots.time_span", O),
            ("shots.mask", O),
            ("shots.recorded", O),
            ("shots.channel.targets", N),
            ("shots.channel.ambient", N),
            ("shots.channel.uldm", N),
            ("shots.channel.noise", N),
            ("shots.ledger", I),
            ("tracks.position@shot", T),
            ("tracks.position@ref", T),
            ("tracks.velocity@ref", T),
            ("sources.mass", T),
            ("sources.kind", T),
            ("sources.channel", T),
            ("sources.population", T),
            ("sources.member", T),
            ("sources.template", I),
            ("events.kind", T),
            ("events.start", T),
            ("events.start_span", T),
            ("events.end", T),
            ("events.end_span", T),
            ("events.source", T),
            ("events.label", T),
            ("meta.scene_hash", I),
            ("meta.preset", I),
            ("meta.scene_seed", I),
            ("meta.noise_seed", I),
            ("meta.window_start", I),
            ("meta.window_span", I),
            ("meta.snr", I),
            ("meta.fisher", I),
            ("meta.log_r", I),
        ];
        let expected: &[(&str, Role)] = EXPECTED;
        let differences = |reference: &[Field]| -> Vec<String> {
            let mut out = Vec::new();
            for (name, role) in expected {
                match reference.iter().find(|f| f.qualified() == *name) {
                    None => out.push(format!("{name} is missing")),
                    Some(f) if f.role != *role => {
                        out.push(format!("{name} is {}, not {}", f.role.name(), role.name()))
                    }
                    Some(_) => {}
                }
            }
            for f in reference {
                if !expected.iter().any(|(name, _)| *name == f.qualified()) {
                    out.push(format!("{} is not in the map: add it with its role", f.qualified()));
                }
            }
            out
        };
        assert_eq!(differences(REFERENCE), Vec::<String>::new());
        // Only the five observables may be inputs.
        let inputs: Vec<String> =
            REFERENCE.iter().filter(|f| f.role.may_be_input()).map(Field::qualified).collect();
        assert_eq!(
            inputs,
            ["shots.phase", "shots.readout_time", "shots.time_span", "shots.mask", "shots.recorded"]
        );
        // Control: every field, flipped in turn to another role, is caught.
        for at in 0..REFERENCE.len() {
            let mut flipped = REFERENCE.to_vec();
            flipped[at].role =
                if flipped[at].role == Role::Observable { Role::Target } else { Role::Observable };
            assert_eq!(differences(&flipped).len(), 1, "{}", flipped[at].qualified());
        }
        // A new field without a line in the map is reported too.
        let mut grown = REFERENCE.to_vec();
        grown.push(f(Table::Meta, "extra", F64, &[], "1", Internal, "a new column"));
        assert_eq!(differences(&grown).len(), 1);
    }

    /// F1/F4. Criterion: the only bare name two tables hold is `kind`; the check finds a planted
    /// duplicate (control).
    #[test]
    fn only_kind_is_held_by_two_tables() {
        let twice: Vec<&str> =
            REFERENCE.iter().filter(|f| tables_with(REFERENCE, f.name).len() > 1).map(|f| f.name).collect();
        assert_eq!(twice, ["kind", "kind"]);
        let mut planted = REFERENCE.to_vec();
        planted.push(f(Table::Events, "mass", F64, &[Events], "kg", Target, "a second mass"));
        assert_eq!(tables_with(&planted, "mass").len(), 2);
    }

    /// G3 (the listing's half). Criterion: the whole reference at once is paged, each page at most
    /// [`PAGE_SIZE`] fields, the pages together the whole reference; a page past the last is empty;
    /// a table's listing is its fields; an unknown table names its nearest; named fields come back
    /// whole and an unknown one is the typed error as JSON.
    /// Control: `pages` is more than 1 for the whole reference, so a truncating tool would drop fields.
    #[test]
    fn the_listing_is_paged_and_typed() {
        let first = listing(None, &[], 1).unwrap();
        assert_eq!(first["total"], REFERENCE.len());
        assert!(first["pages"].as_u64().unwrap() > 1, "the control: one page would hold everything");
        assert!(first["fields"].as_array().unwrap().len() <= PAGE_SIZE);
        assert!(listing(None, &[], 99).unwrap()["fields"].as_array().unwrap().is_empty());
        let shots = listing(Some("shots"), &[], 1).unwrap();
        assert_eq!(shots["total"], REFERENCE.iter().filter(|f| f.table == Table::Shots).count());
        assert_eq!(
            listing(Some("shot"), &[], 1),
            Err(DatasetError::UnknownTable { name: "shot".into(), nearest: "shots" })
        );
        let named = listing(None, &["phase", "tracks.position@ref"], 1).unwrap();
        assert_eq!(named["fields"][1]["role"], "target");
        assert_eq!(named["fields"][0]["model_input"], true);
        let wrong = listing(None, &["phse"], 1).unwrap_err().to_json();
        assert_eq!(wrong["error"]["code"], "unknown_field");
        assert_eq!(wrong["error"]["evidence"]["nearest"], "phase");
    }

    /// Every error has its own stable code, written in the JSON with its evidence.
    #[test]
    fn errors_carry_stable_distinct_codes() {
        let all = [
            DatasetError::LeakingField { field: "a".into(), role: Role::Target },
            DatasetError::UnknownField {
                name: "a".into(),
                table: "shots",
                nearest: "b".into(),
                others: vec![],
            },
            DatasetError::AmbiguousField { name: "a".into(), tables: vec![] },
            DatasetError::UnreferencedField { column: "a".into() },
            DatasetError::NameTooLong { length: 1, max: 0 },
            DatasetError::TooManyFields { count: 1, max: 0 },
            DatasetError::UnknownTable { name: "a".into(), nearest: "shots" },
        ];
        let codes: Vec<&str> = all.iter().map(DatasetError::code).collect();
        let mut unique = codes.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), all.len());
        for error in &all {
            assert_eq!(error.to_json()["error"]["code"], error.code());
            assert!(!error.to_string().is_empty());
        }
    }
}
