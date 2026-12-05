//! A window, read: the arrays of one window of one scene (TASK-S11-13, `docs/slices/S11.md` §2
//! "Windows", rows F3, D2, D6 and D7).
//!
//! A window is a time interval `[from, to)` on the scene's clock. Each tower contributes the shots
//! its clock puts in it ([`cav_sim::read::Shots::window`]), padded to `T_max` with `mask = false`,
//! so every `[T, D]` array carries each tower's own times and staggered or unequal towers need no
//! resampling. The signal is read by [`cav_sim::read::signal_of`] on those shots, exactly as
//! `cav run --from --to` reads it: **this module adds no arithmetic of its own to a phase** (D2).
//! What it adds is layout (CSR to `[T, D]`), the mask, the tracks at each tower's readout time,
//! the sources and the events.
//!
//! The columns are those of [`crate::fields::REFERENCE`] and no others
//! ([`crate::fields::check_columns`] holds that at the end of every window). Shapes are per window:
//! a batch puts `B` in front.
//!
//! Units: radians for phases; seconds for times (`readout_time` within its `time_span`); metres
//! and metres per second in the world frame (x east, y north, z up) for tracks.

use cav_core::time::Time;
use cav_sim::SceneSpec;
use cav_sim::channels::Part;
use cav_sim::read::{self, Shots, Signal};

use crate::events::EventLog;
use crate::fields::{self, Dtype};
use crate::spec::Reference;

/// Most values `tracks.position@shot` may hold in one window (X3): 16 Mi values, 128 MiB.
pub const MAX_TRACK_VALUES: usize = 16 << 20;

/// What a column holds, one flat row-major vector.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    /// Real numbers (`f64`).
    F64(Vec<f64>),
    /// Signed integers (`i64`).
    I64(Vec<i64>),
    /// Unsigned integers (`u64`).
    U64(Vec<u64>),
    /// Flags.
    Bool(Vec<bool>),
    /// Text.
    Text(Vec<String>),
}

impl Data {
    /// How many values there are.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Text(v) => v.len(),
        }
    }

    /// Whether it holds no value.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The dtype the data is.
    #[must_use]
    pub const fn dtype(&self) -> Dtype {
        match self {
            Self::F64(_) => Dtype::F64,
            Self::I64(_) => Dtype::I64,
            Self::U64(_) => Dtype::U64,
            Self::Bool(_) => Dtype::Bool,
            Self::Text(_) => Dtype::Text,
        }
    }

    /// The index of the first value that differs from `other`'s, **by bits** (a NaN equals the
    /// NaN of the same bits; 0.0 and -0.0 differ), or `None` when every value is the same.
    /// Different lengths or kinds differ at 0 (or at the shorter length).
    #[must_use]
    pub fn first_difference(&self, other: &Self) -> Option<usize> {
        fn first<T>(a: &[T], b: &[T], same: impl Fn(&T, &T) -> bool) -> Option<usize> {
            a.iter()
                .zip(b)
                .position(|(x, y)| !same(x, y))
                .or_else(|| (a.len() != b.len()).then(|| a.len().min(b.len())))
        }
        match (self, other) {
            (Self::F64(a), Self::F64(b)) => first(a, b, |x, y| x.to_bits() == y.to_bits()),
            (Self::I64(a), Self::I64(b)) => first(a, b, |x, y| x == y),
            (Self::U64(a), Self::U64(b)) => first(a, b, |x, y| x == y),
            (Self::Bool(a), Self::Bool(b)) => first(a, b, |x, y| x == y),
            (Self::Text(a), Self::Text(b)) => first(a, b, |x, y| x == y),
            _ => Some(0),
        }
    }

    /// The bytes a shard writes for it: little-endian numbers, flags as one byte, text as its
    /// UTF-8 with a zero after each value.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        match self {
            Self::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::U64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::Bool(v) => v.iter().map(|b| u8::from(*b)).collect(),
            Self::Text(v) => v.iter().flat_map(|t| t.bytes().chain(std::iter::once(0))).collect(),
        }
    }
}

/// One column of a window: a qualified field name, its shape and its values.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    /// `table.name`, as in the reference (`shots.phase`, `tracks.position@ref`).
    pub name: String,
    /// The extent of each axis; the product is the number of values. Empty for a single value.
    pub shape: Vec<usize>,
    /// The values, row-major.
    pub data: Data,
}

/// Every column of a window, in the order the reference lists them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Arrays {
    /// The columns.
    pub columns: Vec<Column>,
}

/// Where two windows' arrays first differ.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Difference {
    /// The column (qualified name) that differs, or is missing from one side.
    pub column: String,
    /// The index of the first differing value (row-major) in it.
    pub index: usize,
}

impl Arrays {
    /// The column called `name` (qualified, or bare where one table holds it).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|c| c.name == name).or_else(|| {
            let field = fields::resolve(name).ok()?;
            let qualified = field.qualified();
            self.columns.iter().find(|c| c.name == qualified)
        })
    }

    /// The real values of the column `name`.
    ///
    /// # Panics
    /// When there is no such column or it is not `f64`.
    #[must_use]
    pub fn f64(&self, name: &str) -> &[f64] {
        match self.get(name).map(|c| &c.data) {
            Some(Data::F64(v)) => v,
            _ => panic!("no f64 column `{name}`"),
        }
    }

    /// The first value, by bits, where `self` and `other` differ; `None` when they are the same
    /// arrays to the bit (names, shapes and values).
    #[must_use]
    pub fn first_difference(&self, other: &Self) -> Option<Difference> {
        for a in &self.columns {
            let Some(b) = other.columns.iter().find(|c| c.name == a.name) else {
                return Some(Difference { column: a.name.clone(), index: 0 });
            };
            if a.shape != b.shape {
                return Some(Difference { column: a.name.clone(), index: 0 });
            }
            if let Some(index) = a.data.first_difference(&b.data) {
                return Some(Difference { column: a.name.clone(), index });
            }
        }
        other
            .columns
            .iter()
            .find(|b| !self.columns.iter().any(|a| a.name == b.name))
            .map(|b| Difference { column: b.name.clone(), index: 0 })
    }

    /// The SHA-256 of every column's name, shape and bytes: one word for "these arrays".
    #[must_use]
    pub fn digest(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for c in &self.columns {
            hash.update(c.name.as_bytes());
            hash.update([0]);
            for n in &c.shape {
                hash.update((*n as u64).to_le_bytes());
            }
            hash.update(c.data.bytes());
        }
        crate::scene::sha256_hex(&hash.finalize())
    }

    /// The size of the arrays in bytes, as a shard would hold them.
    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.columns.iter().map(|c| c.data.bytes().len()).sum()
    }
}

/// Why a window could not be made, for the ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    /// A stable code: `read_refused`, `unsettled`, `read_warning`, `window_too_large`.
    pub code: &'static str,
    /// The source or tower it is about.
    pub subject: String,
    /// In words.
    pub message: String,
}

/// What a window is read from.
pub struct Request<'a> {
    /// The scene, after every draw.
    pub scene: &'a SceneSpec,
    /// The window `[from, to)` of launch times on the scene's clock.
    pub window: [Time; 2],
    /// Which instant the `@ref` fields are taken at.
    pub reference: Reference,
    /// The events and recording of the run.
    pub log: &'a EventLog,
    /// The body whose signal is stored at 1 kg, if the store is `UnitMass` (the window is then
    /// the scene reduced to that body).
    pub unit_body: Option<usize>,
    /// `meta.scene_hash`.
    pub scene_hash: &'a str,
    /// `meta.scene_seed`.
    pub scene_seed: u64,
    /// `meta.noise_seed`.
    pub noise_seed: u64,
}

/// The scene reduced to one body alone: no other body, no floor, no world, no tone.
#[must_use]
pub fn reduced_to(scene: &SceneSpec, body: usize) -> SceneSpec {
    let mut only = read::only(scene, &[body]);
    only.floor = None;
    only.world = None;
    only.injections.clear();
    only
}

/// The window as `cav run --from --to` reads it: the shots, then the signal.
///
/// # Errors
/// [`Failure`] when the window holds more than the read bounds allow, the read refuses, it does
/// not settle, or it warns about a tower (a body through the atoms' path).
pub fn read_signal(scene: &SceneSpec, window: [Time; 2]) -> Result<(Shots, Signal), Failure> {
    let shots = Shots::window(scene, window).map_err(|why| Failure {
        code: "read_refused",
        subject: "shots".into(),
        message: why,
    })?;
    let signal = read::signal_of(scene, &shots).map_err(|why| Failure {
        code: "read_refused",
        subject: "signal".into(),
        message: why,
    })?;
    if !signal.settled {
        return Err(Failure {
            code: "unsettled",
            subject: "signal".into(),
            message: signal
                .warnings
                .first()
                .map_or_else(|| "a read did not settle to its tolerance".into(), |w| w.text.clone()),
        });
    }
    // A warning about a tower that the schedule does not already carry: a body through the atoms'
    // path, say. The window is not a measurement of anything.
    if let Some(w) = signal.warnings.iter().find(|w| w.tower.is_some() && !shots.warnings.contains(w)) {
        return Err(Failure {
            code: "read_warning",
            subject: format!("tower {}", w.tower.unwrap_or(0) + 1),
            message: w.text.clone(),
        });
    }
    Ok((shots, signal))
}

/// Reads one window into its arrays.
///
/// # Errors
/// [`Failure`], as [`read_signal`], or `window_too_large` when the tracks would hold more than
/// [`MAX_TRACK_VALUES`] values.
///
/// # Panics
/// When the arrays hold a column that is not in the reference (a fault of this module, which its
/// own test guards).
pub fn read_window(req: &Request) -> Result<Arrays, Failure> {
    let reduced;
    let scene = match req.unit_body {
        Some(n) => {
            reduced = reduced_to(req.scene, n);
            &reduced
        }
        None => req.scene,
    };
    let [from, to] = req.window;
    let (shots, signal) = read_signal(scene, req.window)?;
    let (towers, rows) = (shots.towers(), shots.most());
    let bodies = scene.bodies.len();
    if rows.saturating_mul(towers).saturating_mul(bodies).saturating_mul(3) > MAX_TRACK_VALUES {
        return Err(Failure {
            code: "window_too_large",
            subject: "tracks.position@shot".into(),
            message: format!(
                "{rows} shots x {towers} towers x {bodies} bodies x 3 is more than {MAX_TRACK_VALUES} values; \
                 a shorter window or fewer bodies"
            ),
        });
    }
    let cells = rows * towers;
    let at = |t: usize, d: usize| t * towers + d;
    let mut out = Arrays::default();
    let mut push = |name: &str, shape: &[usize], data: Data| {
        out.columns.push(Column { name: name.to_owned(), shape: shape.to_vec(), data });
    };

    // ---- shots ----
    let mut phase = vec![0.0; cells];
    let mut time = vec![f64::NAN; cells];
    let mut span = vec![0_i64; cells];
    let mut mask = vec![false; cells];
    let mut recorded = vec![false; cells];
    let mut ledger = vec![0.0; cells];
    let mut channels = [vec![0.0; cells], vec![0.0; cells], vec![0.0; cells], vec![0.0; cells]];
    let parts = [Part::Targets, Part::Ambient, Part::Uldm, Part::Noise].map(|p| signal.part(p));
    for d in 0..towers {
        for k in 0..shots.count(d) {
            let (cell, flat) = (at(k, d), shots.starts[d] + k);
            let readout = shots.readout(d, k);
            (time[cell], span[cell]) = (readout.offset(), readout.span());
            let on = req.log.recording(readout);
            recorded[cell] = on;
            let taken = shots.taken(d, k);
            mask[cell] = taken && on;
            phase[cell] = signal.gradiometer[flat];
            ledger[cell] = if taken { signal.estimates[d] } else { 0.0 };
            for (channel, part) in channels.iter_mut().zip(&parts) {
                channel[cell] = part[flat];
            }
        }
    }
    let [targets, ambient, uldm, noise] = channels;
    let shape = [rows, towers];
    push("shots.phase", &shape, Data::F64(phase));
    push("shots.readout_time", &shape, Data::F64(time));
    push("shots.time_span", &shape, Data::I64(span));
    push("shots.mask", &shape, Data::Bool(mask));
    push("shots.recorded", &shape, Data::Bool(recorded));
    push("shots.channel.targets", &shape, Data::F64(targets));
    push("shots.channel.ambient", &shape, Data::F64(ambient));
    push("shots.channel.uldm", &shape, Data::F64(uldm));
    push("shots.channel.noise", &shape, Data::F64(noise));
    push("shots.ledger", &shape, Data::F64(ledger));

    // ---- tracks ----
    let poses = cav_sim::Poses::try_new(scene).map_err(|why| Failure {
        code: "read_refused",
        subject: "poses".into(),
        message: why,
    })?;
    let reference = match req.reference {
        Reference::Centre => from.midpoint(to),
        Reference::Start => from,
    };
    let exists: Vec<(Time, Time)> = scene.bodies.iter().map(cav_sim::BodySpec::exists).collect();
    let present = |n: usize, t: Time| t >= exists[n].0 && t <= exists[n].1;
    let mut at_shot = vec![f64::NAN; cells * bodies * 3];
    for d in 0..towers {
        for k in 0..shots.count(d) {
            for n in 0..bodies {
                let readout = shots.readout(d, k);
                if present(n, readout) {
                    let base = ((at(k, d)) * bodies + n) * 3;
                    at_shot[base..base + 3].copy_from_slice(&poses.position(n, readout).to_array());
                }
            }
        }
    }
    push("tracks.position@shot", &[rows, towers, bodies, 3], Data::F64(at_shot));
    let (mut position, mut velocity) = (vec![f64::NAN; bodies * 3], vec![f64::NAN; bodies * 3]);
    for n in 0..bodies {
        if present(n, reference) {
            position[n * 3..n * 3 + 3].copy_from_slice(&poses.position(n, reference).to_array());
            velocity[n * 3..n * 3 + 3].copy_from_slice(&poses.velocity(n, reference).to_array());
        }
    }
    push("tracks.position@ref", &[bodies, 3], Data::F64(position));
    push("tracks.velocity@ref", &[bodies, 3], Data::F64(velocity));

    // ---- sources ----
    let mut mass = Vec::with_capacity(bodies);
    for (n, body) in scene.bodies.iter().enumerate() {
        mass.push(if req.unit_body.is_some() {
            1.0
        } else {
            body.mass_in(scene).map_err(|why| Failure {
                code: "read_refused",
                subject: format!("bodies[{n}]"),
                message: why,
            })?
        });
    }
    let text = |f: &dyn Fn(&cav_sim::BodySpec) -> String| scene.bodies.iter().map(f).collect::<Vec<_>>();
    push("sources.mass", &[bodies], Data::F64(mass));
    push(
        "sources.kind",
        &[bodies],
        Data::Text(text(&|b| {
            if b.shape.is_some() {
                "shape"
            } else if b.radius > 0.0 {
                "sphere"
            } else {
                "point"
            }
            .to_owned()
        })),
    );
    push(
        "sources.channel",
        &[bodies],
        Data::Text(text(&|b| {
            match b.channel {
                cav_sim::SourceChannel::Target => "target",
                cav_sim::SourceChannel::Ambient => "ambient",
            }
            .to_owned()
        })),
    );
    push("sources.population", &[bodies], Data::Text(vec![String::new(); bodies]));
    push("sources.member", &[bodies], Data::I64(vec![-1; bodies]));
    push("sources.template", &[bodies], Data::Text(text(&|b| b.label.clone())));

    // ---- events ----
    let rows_in = req.log.in_window(req.window);
    let count = rows_in.len();
    push("events.kind", &[count], Data::Text(rows_in.iter().map(|r| r.kind.name().to_owned()).collect()));
    push("events.start", &[count], Data::F64(rows_in.iter().map(|r| r.start.offset()).collect()));
    push("events.start_span", &[count], Data::I64(rows_in.iter().map(|r| r.start.span()).collect()));
    push("events.end", &[count], Data::F64(rows_in.iter().map(|r| r.end.offset()).collect()));
    push("events.end_span", &[count], Data::I64(rows_in.iter().map(|r| r.end.span()).collect()));
    push("events.source", &[count], Data::I64(rows_in.iter().map(|r| r.source).collect()));
    push("events.label", &[count], Data::Text(rows_in.iter().map(|r| r.label.clone()).collect()));

    // ---- meta ----
    push("meta.scene_hash", &[], Data::Text(vec![req.scene_hash.to_owned()]));
    push(
        "meta.preset",
        &[],
        Data::Text(vec![cav_sim::presets::name_of(&scene.array.instrument).unwrap_or("custom").to_owned()]),
    );
    push("meta.scene_seed", &[], Data::U64(vec![req.scene_seed]));
    push("meta.noise_seed", &[], Data::U64(vec![req.noise_seed]));
    push("meta.window_start", &[], Data::F64(vec![from.offset()]));
    push("meta.window_span", &[], Data::I64(vec![from.span()]));

    let names: Vec<&str> = out.columns.iter().map(|c| c.name.as_str()).collect();
    fields::check_columns(&names).expect("every column a window writes is in the reference");
    Ok(out)
}

/// Scales a window stored at 1 kg to the mass `mass` (kilograms): the phase, the channel the body
/// is in, and the ledger are multiplied by it; everything else is the window as stored. This is
/// what the loader does with a `UnitMass` window, and it holds only because the phase is linear in
/// the body's mass ([`crate::Dataset::new`] refuses the body where it is not).
///
/// # Panics
/// When `arrays` is not a window read by [`read_window`].
#[must_use]
pub fn scaled_to(arrays: &Arrays, mass: f64) -> Arrays {
    let mut out = arrays.clone();
    for c in &mut out.columns {
        let scaled = matches!(
            c.name.as_str(),
            "shots.phase" | "shots.channel.targets" | "shots.channel.ambient" | "shots.ledger"
        );
        if let (true, Data::F64(values)) = (scaled, &mut c.data) {
            values.iter_mut().for_each(|v| *v *= mass);
        }
        if c.name == "sources.mass" {
            c.data = Data::F64(vec![mass; c.data.len()]);
        }
    }
    out
}
