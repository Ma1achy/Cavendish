//! The bundle: what a run hands on, as a directory of `.npy` arrays and a manifest.
//!
//! Names and shapes are v1's `StateBundle` (`design/state.md` at tag `v1-final`): measurement
//! first, `(T_max, D)` for a value of each of up to `T_max` shots at each of `D` towers. Each tower
//! has its own shots (its own cycle and 2T, S3), so the signal is **ragged**: the `(T_max, D)`
//! arrays are a padded view, `mask` saying where a tower has a shot at all; the `_flat` arrays are
//! the same values stored tower after tower with `tower_offsets` (CSR), which is how the engine
//! holds them. When every tower flies the array's instrument, `T_max` is every tower's count,
//! `mask` is all true and the padded arrays are S2's, bit for bit. Everything is `f64` (`<f8`),
//! the engine's own precision until the GPU path of S5, counts included (whole numbers, exact);
//! `valid` and `mask` are `bool` (`|b1`).
//!
//! | File | Shape | What |
//! |---|---|---|
//! | `time.npy` | `(T,)` | each shot's readout on the array's clock at the array's own instrument, seconds: the nominal axis of the tracks |
//! | `detector_time.npy` | `(T_max, D)` | each tower's own readout time, the nearest seconds; NaN where `mask` is false |
//! | `time_span.npy` | `(T_max, D)` | `i64`: the readout's whole spans of 2²⁰ s; 0 where `mask` is false (bundle version 5) |
//! | `time_offset.npy` | `(T_max, D)` | the readout's seconds within its span, `\|offset\| < 2²⁰`; the exact time is `time_span · 2²⁰ + time_offset`; NaN where `mask` is false (bundle version 5) |
//! | `mask.npy` | `(T_max, D)` | whether the tower has that shot at all |
//! | `n_shots.npy` | `(D,)` | how many shots each tower has |
//! | `valid.npy` | `(T_max, D)` | whether the tower took the shot (false in the padding) |
//! | `signal.npy` | `(T_max, D)` | the gradiometer's ΔΦ, radians: the sum over sources of each source's own difference, so it is `signal_per_ifo`'s difference to rounding, not to the bit; 0 in the padding |
//! | `signal_per_ifo.npy` | `(T_max, D, 2)` | δφ₁ (the lower interferometer), δφ₂ (the upper), radians |
//! | `channel.npy` | `(T_max, D, 4)` | the gradiometer's ΔΦ split into its channels, radians, in the order of [`crate::channels::NAMES`]: `targets`, `ambient`, `uldm`, `noise`; `signal` is their sum, `((targets + ambient) + uldm) + noise`, bit for bit; 0 in the padding (bundle version 6) |
//! | `tower_offsets.npy` | `(D + 1,)` | where each tower's shots begin in the `_flat` arrays, and the end |
//! | `t_flat.npy`, `valid_flat.npy`, `phase_flat.npy` | `(N,)` | each tower's own readout times (nearest seconds), taken flags and ΔΦ, tower after tower |
//! | `t_span_flat.npy`, `t_offset_flat.npy` | `(N,)` | `i64` spans and `f64` offsets of those readout times, tower after tower (bundle version 5) |
//! | `phase_per_ifo_flat.npy` | `(N, 2)` | δφ₁, δφ₂, tower after tower |
//! | `detector_placement.npy` | `(D, 7)` | each tower's base x, y, z (metres), then the quaternion w, x, y, z of its axis (upright: 1, 0, 0, 0) |
//! | `source_position.npy` | `(S, T, 3)` | each body's position at `time`, metres; `S` is the manifest's `bodies` (the floor and the world have no position) |
//! | `source_orientation.npy` | `(S, T, 4)` | each body's turn at `time`, the unit quaternion `w, x, y, z` from its frame to the world's; `1, 0, 0, 0` for a body that does not turn (bundle version 4) |
//! | `source_mass.npy` | `(S,)` | each body's mass, kilograms |
//! | `error_estimate.npy` | `(D,)` | the largest quadrature estimate of any shot of the tower, radians |
//! | `scene.ron` | | the scene, as `load` reads it |
//! | `manifest.json` | | the arrays' names, shapes, dtypes and units; the numerics; the scene; the sign; `settled`, `truncated` and `world` |
//!
//! **Versions.** `cavendish_bundle` 1 counted the bodies as `sources` and had no `truncated`;
//! 2 (S4) counts every source (floor, world, bodies) as `sources`, the bodies as `bodies`, and says
//! `truncated` (null, or the metres within which the world was read). 3 (S5, TASK-S5-04) adds
//! `world`: how the world was read at each tower (its walk's ledger, its cut's nodes by level,
//! chunks opened, blocks by level, leaves read, its local expansion's degree, nodes and audit;
//! [`crate::read::WorldLedger`]), null for a scene with no world or a world not read.
//! 4 (S6, TASK-S6-09) adds `source_orientation.npy`.
//! 5 (S29, TASK-S29-03) holds time without limit: `time_span.npy` (`i64`) and `time_offset.npy`
//! beside `detector_time.npy`, whose `f64` is the nearest seconds, their `_flat` forms, and the
//! manifest's `first_shot`, so a window of a long run (`cav run --from --to`) says which shots
//! of the run it holds. 6 (S11, TASK-S11-11) adds `channel.npy` and the manifest's `channels`;
//! the scene's `injections` are in the manifest's `spec`.
//!
//! **Sign.** ΔΦ is lower minus upper (δφ₁ − δφ₂) unless the scene's instrument says otherwise;
//! v1's bundles were upper minus lower. The manifest says which this one is.
//!
//! **What a bundle never holds.** A NaN where there is a shot: its bits are not the same from run
//! to run, so a bundle with one could not be compared with its own regeneration; [`write()`]
//! refuses, naming the place. The one exception is the padding of `detector_time`, which is NaN
//! where `mask` is false (and only there), so that a consumer that forgets the mask fails loudly
//! rather than reading a time of zero; it is written as Rust's one quiet NaN, the same bits every
//! run. The manifest's `instruments` lists each distinct instrument once and `tower_instrument`
//! each tower's row. A value for a shot that was not taken: those hold 0 and `valid` says so. An infinity
//! is allowed and is exact in `.npy`: over a half-space floor each interferometer's own phase is
//! infinite (the gradiometer's is not), and the manifest carries the warning.
//!
//! Arrays are written through a buffer, value by value: writing a bundle holds no second copy of
//! the signal.
//!
//! Frame: metres, x east, y north, z up; seconds on the scene's clock.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use cav_core::forward::{
    DEFAULT_QUADRATURE, MAX_HALVINGS, MAX_NODES, PHASE_TOLERANCE, PHASE_TOLERANCE_RELATIVE,
};
use cav_core::npy;
use cav_core::time::Time;

use crate::read::Signal;
use crate::{SceneSpec, SignSpec};

/// The version of the bundle's layout this build writes. 2 (S4's second review, minor 8): the
/// manifest says `truncated` (and what it means), and `sources` counts every source (the floor,
/// the world and the bodies), with `bodies` the bodies alone. 3 (S5): the manifest says `world`,
/// each tower's ledger of the world's read (and what it means). 4 adds the bodies' orientations;
/// 5 (S29) adds `time_span.npy`, `time_offset.npy`, their `_flat` forms and `first_shot`;
/// 6 (S11): the channels, `channel.npy`.
pub const BUNDLE_VERSION: u32 = 6;

/// Who made a bundle: the engine's version and the revision of its source. These are the
/// build's, fixed when the engine was compiled (`cav_engine::build`); nothing here is found out
/// when a file is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Build {
    /// The engine's version, as `cav doctor` reports it.
    pub version: String,
    /// The git revision that was checked out when the engine was compiled, or `unknown`.
    pub revision: String,
    /// Whether the engine's sources then had changes that were not committed; `None` when it is
    /// not known.
    pub dirty: Option<bool>,
}

/// What a manifest and a figure's provenance say `revision` and `dirty` are.
pub const BUILT_FROM: &str = "revision is the commit checked out when the engine was compiled; dirty is whether \
     the engine's sources (cav-core, cav-sim, cav-engine, the built-in scenes, the workspace's manifest, lock file \
     and toolchain) then differed from that commit: a tracked file changed or an untracked one present. Both are \
     the build's, fixed at compile time: git is not asked when this file is written. Either is `unknown` when \
     the engine was built outside a git repository";

impl Build {
    /// The build as a manifest and a figure's provenance carry it: `version`, `revision`, `dirty`
    /// (`true`, `false` or `"unknown"`) and `built_from`, which says what the two are.
    #[must_use]
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "version": self.version,
            "revision": self.revision,
            "dirty": self.dirty.map_or_else(|| serde_json::json!("unknown"), serde_json::Value::Bool),
            "built_from": BUILT_FROM,
        })
    }
}

/// One array of a bundle, as the manifest lists it.
struct Listed {
    name: &'static str,
    shape: Vec<usize>,
    dtype: &'static str,
    unit: &'static str,
    about: &'static str,
}

fn create(dir: &Path, name: &str) -> Result<std::io::BufWriter<std::fs::File>, String> {
    let path = dir.join(name);
    std::fs::File::create(&path).map(std::io::BufWriter::new).map_err(|e| format!("{}: {e}", path.display()))
}

fn finish(
    dir: &Path,
    name: &str,
    written: std::io::Result<()>,
    mut file: std::io::BufWriter<std::fs::File>,
) -> Result<(), String> {
    written.and_then(|()| file.flush()).map_err(|e| format!("{}: {e}", dir.join(name).display()))
}

/// A per-shot array of the signal (laid out tower after tower, each its own number of shots) in
/// the padded order of a `(T_max, D)` array: shots first, then towers; a tower with fewer shots
/// than `T_max` gives `pad` for each it lacks.
///
/// `value` is asked for tower `d`'s shot `k` and gives what is written there; nothing is gathered
/// first, so writing costs no second copy.
fn padded<'a, T: Copy + 'a>(
    signal: &'a Signal,
    value: impl Fn(usize, usize) -> T + Copy + 'a,
    pad: T,
) -> impl Iterator<Item = T> + 'a {
    let (most, towers) = (signal.most(), signal.towers);
    (0..most).flat_map(move |k| (0..towers).map(move |d| if k < signal.count(d) { value(d, k) } else { pad }))
}

/// Every shot of every tower, tower after tower: `(tower, shot)`, the order of the `_flat` arrays.
fn flat(signal: &Signal) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..signal.towers).flat_map(move |d| (0..signal.count(d)).map(move |k| (d, k)))
}

/// The first value of the signal that is not a valid finite number (or `+∞` where a half-space
/// floor or a capped walk allows it), as a place a person can find.
fn first_bad(spec: &SceneSpec, signal: &Signal) -> Option<String> {
    let half_space = spec.floor.as_ref().is_some_and(|f| f.kind == crate::FloorKind::HalfSpace);
    for (name, values, allow_pos_inf) in [
        ("ΔΦ", &signal.gradiometer, false),
        ("δφ₁", &signal.lower, half_space),
        ("δφ₂", &signal.upper, half_space),
    ] {
        let bad = values
            .iter()
            .position(|v| if allow_pos_inf { v.is_nan() || *v == f64::NEG_INFINITY } else { !v.is_finite() });
        if let Some(at) = bad {
            // The tower whose stretch holds it, and the shot within that tower's.
            let tower = signal.starts.partition_point(|start| *start <= at) - 1;
            let k = at - signal.starts[tower];
            let why = if values[at].is_nan() { "is not a number" } else { "is infinite" };
            return Some(format!(
                "{name} of tower {} at shot {} (read out at {} s) {why}",
                tower + 1,
                k + 1,
                signal.readout(tower, k)
            ));
        }
    }
    if signal.estimate.is_nan() || signal.estimate < 0.0 {
        return Some("the signal's error estimate is not a number".into());
    }
    if let Some(d) = signal.estimates.iter().position(|e| e.is_nan() || *e < 0.0) {
        return Some(format!("the error estimate of tower {} is not a number", d + 1));
    }
    None
}

/// Writes the bundle of `spec` and its `signal` into `dir` (made if it is not there), and gives
/// the files written. The signal must be the scene's own, whole: the caller (the engine) writes
/// only from a refined one.
///
/// A bundle is of the scene's own instruments and nothing else. `compared_with` names the
/// instrument the session was also reading the scene on, if it was: the manifest then says, under
/// `comparison`, that that reading is not in the bundle (and `null` otherwise).
///
/// # Errors
/// When the signal is not this scene's (another number of towers), holds a NaN, the scene's
/// timeline has too many shots, or a file cannot be written. Files already written stay; the
/// manifest is written last, so a directory with a manifest is a whole bundle.
pub fn write(
    dir: &Path,
    spec: &SceneSpec,
    signal: &Signal,
    build: &Build,
    compared_with: Option<&str>,
) -> Result<Vec<PathBuf>, String> {
    write_with(dir, spec, signal, build, compared_with, &[])
}

/// [`write`], lent the voxel trees the caller has already made of `spec`'s bodies (`trees[n]`
/// body `n`'s, in its own frame; `None`, or a slice too short, for one not made): a body of
/// materials is then weighed from its tree and not voxelised a second time for `source_mass`
/// (S19's second review, minor 14: a doubling for runs of many bundles with large bodies). The
/// trees must be of `spec` as it is (the engine's are kept so by every command); a body with no
/// tree given is voxelised here, as [`write`] does for all.
///
/// # Errors
/// As [`write`].
pub fn write_with(
    dir: &Path,
    spec: &SceneSpec,
    signal: &Signal,
    build: &Build,
    compared_with: Option<&str>,
    trees: &[Option<std::sync::Arc<cav_core::voxel::VoxTree>>],
) -> Result<Vec<PathBuf>, String> {
    // The scene the rules make (TASK-S6-14): bodies spawned and split by events are sources too,
    // after the scene's own; the bundle's `scene.ron` is what was authored, rules and all.
    let authored = spec;
    let resolved = spec.resolved()?;
    let spec = &*resolved;
    let (towers, most, total, bodies) = (signal.towers, signal.most(), signal.clock.len(), spec.bodies.len());
    if towers != spec.array.towers.len() {
        return Err(format!(
            "the signal is of {towers} tower(s) and the scene has {}: it is not this scene's signal",
            spec.array.towers.len()
        ));
    }
    if let Some(place) = first_bad(spec, signal) {
        return Err(format!(
            "{place}; a bundle is never written with one (its bits would differ from run to run, or a law blew up)"
        ));
    }
    // The nominal clock: the array's own instrument's readouts, on which the tracks are given. A
    // tower that flies the array's cycle and 2T has exactly those times (its clock, before its
    // offset), so they are read from it; only an array with no such tower makes them afresh
    // (at most MAX_SHOTS of them, 16 MB).
    let own = (0..towers).find(|&d| {
        let i = spec.array.instrument_of(d);
        i.cycle.to_bits() == spec.array.instrument.cycle.to_bits()
            && i.half_sequence.to_bits() == spec.array.instrument.half_sequence.to_bits()
            // ... and the array's own schedule: a tower's own start, count or jitter is its clock, not the array's.
            && spec.array.schedule_of(d) == spec.array.schedule
            && spec.array.schedule_pieces(d).is_empty()
    });
    let time: std::borrow::Cow<'_, [Time]> = match own {
        Some(d) => std::borrow::Cow::Borrowed(signal.times(d)),
        None => std::borrow::Cow::Owned(crate::read::readouts(spec)?),
    };
    let nominal = time.len();
    // What each body weighs, before any file is written: from its tree when the caller lent it,
    // else a body of materials is voxelised for it.
    let masses = spec
        .bodies
        .iter()
        .enumerate()
        .map(|(n, body)| {
            let lent = trees.get(n).and_then(Option::as_ref).map(std::sync::Arc::as_ref);
            body.mass_with(lent).map_or_else(|| body.mass_in(spec), Ok)
        })
        .collect::<Result<Vec<f64>, String>>()?;
    if let Some(n) = masses.iter().position(|m| !m.is_finite()) {
        return Err(format!("`{}`: mass is not a finite number", spec.bodies[n].label));
    }
    let poses = crate::Poses::new(spec);
    if poses.tracks().is_some() {
        for (n, body) in spec.bodies.iter().enumerate() {
            if body.motion.as_live().is_none() && poses.frames_of(n) == 0 {
                continue;
            }
            for &t in time.iter() {
                let pose = poses.pose(n, t);
                let pos = pose.position.to_array();
                let rot = [pose.rotation.w, pose.rotation.x, pose.rotation.y, pose.rotation.z];
                if !pos.iter().all(|v| v.is_finite()) || !rot.iter().all(|v| v.is_finite()) {
                    return Err(format!(
                        "`{}` at {} s: pose is not a finite number (an unstable live law)",
                        body.label, t
                    ));
                }
            }
        }
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut listed: Vec<Listed> = Vec::new();
    let mut list = |name, shape: &[usize], dtype, unit, about| {
        listed.push(Listed { name, shape: shape.to_vec(), dtype, unit, about });
    };
    // Shots first, then towers: (T_max, D), padded where a tower has fewer shots than T_max. The
    // signal itself is held tower by tower, each its own length: the `_flat` arrays are that.

    let mut file = create(dir, "time.npy")?;
    let written = npy::write_f64(&mut file, &[nominal], time.iter().map(|t| t.seconds()));
    finish(dir, "time.npy", written, file)?;
    list(
        "time",
        &[nominal],
        npy::F64,
        "s",
        "each shot's readout on the array's clock at the array's own instrument: the nominal axis of the tracks",
    );

    let mut file = create(dir, "detector_time.npy")?;
    let readout = |d: usize, k: usize| signal.readout(d, k);
    let seconds = move |d: usize, k: usize| readout(d, k).seconds();
    let written = npy::write_f64(&mut file, &[most, towers], padded(signal, seconds, f64::NAN));
    finish(dir, "detector_time.npy", written, file)?;
    list(
        "detector_time",
        &[most, towers],
        npy::F64,
        "s",
        "each tower's own readout time, the nearest seconds (to 6e-8 s at thirty years): its clock and its offset; NaN where `mask` is false (no such shot). The exact time is `time_span` and `time_offset`",
    );

    let mut file = create(dir, "time_span.npy")?;
    let spans = move |d: usize, k: usize| readout(d, k).span();
    let written = npy::write_i64(&mut file, &[most, towers], padded(signal, spans, 0));
    finish(dir, "time_span.npy", written, file)?;
    list(
        "time_span",
        &[most, towers],
        npy::I64,
        "1",
        "each tower's readout time as whole spans of 2^20 s (1048576 s): the time is `time_span * 1048576 + time_offset` seconds; 0 where `mask` is false",
    );

    let mut file = create(dir, "time_offset.npy")?;
    let offsets = move |d: usize, k: usize| readout(d, k).offset();
    let written = npy::write_f64(&mut file, &[most, towers], padded(signal, offsets, f64::NAN));
    finish(dir, "time_offset.npy", written, file)?;
    list(
        "time_offset",
        &[most, towers],
        npy::F64,
        "s",
        "each tower's readout time within its span, seconds, `|offset| < 1048576` (exact to 1.2e-10 s at any instant); NaN where `mask` is false",
    );

    let mut file = create(dir, "mask.npy")?;
    let written = npy::write_bool(&mut file, &[most, towers], padded(signal, |_, _| true, false));
    finish(dir, "mask.npy", written, file)?;
    list(
        "mask",
        &[most, towers],
        npy::BOOL,
        "",
        "whether the tower has that shot at all: false in the padding of a tower with fewer than T_max shots",
    );

    let mut file = create(dir, "n_shots.npy")?;
    let written = npy::write_f64(&mut file, &[towers], (0..towers).map(|d| signal.count(d) as f64));
    finish(dir, "n_shots.npy", written, file)?;
    list("n_shots", &[towers], npy::F64, "1", "how many shots each tower has (a whole number, as f8)");

    let mut file = create(dir, "valid.npy")?;
    let written = npy::write_bool(
        &mut file,
        &[most, towers],
        padded(signal, |d, k| signal.valid[signal.starts[d] + k], false),
    );
    finish(dir, "valid.npy", written, file)?;
    list(
        "valid",
        &[most, towers],
        npy::BOOL,
        "",
        "whether the tower took the shot; where false the signal holds 0, which is not a measurement",
    );

    // What the scene's rules recorded (TASK-S29-06): which shots were read out while the array was
    // recording, and the marks. Only for a scene whose rules wrote any, so that every other bundle
    // keeps its files and its bytes.
    let mut extra: Vec<PathBuf> = Vec::new();
    if spec.array.has_record() {
        let mut file = create(dir, "recorded.npy")?;
        let written = npy::write_bool(
            &mut file,
            &[most, towers],
            padded(signal, |d, k| spec.array.records_at(signal.readout(d, k)), false),
        );
        finish(dir, "recorded.npy", written, file)?;
        list(
            "recorded",
            &[most, towers],
            npy::BOOL,
            "",
            "whether the array was recording when the tower read the shot out (a rule's `Record` action; it records until one says otherwise); false in the padding",
        );
        let marks: Vec<serde_json::Value> = spec
            .array
            .pieces
            .iter()
            .flat_map(|p| p.marks.iter())
            .map(|m| {
                serde_json::json!({
                    "label": m.label,
                    "time": m.at.seconds(),
                    "time_span": m.at.span(),
                    "time_offset": m.at.offset(),
                })
            })
            .collect();
        let path = dir.join("marks.json");
        let text = serde_json::to_string_pretty(&serde_json::json!({
            "marks_means": "the instants a rule's `Mark` action labelled, in time order: `time` is the nearest seconds, and `time_span` · 1048576 + `time_offset` the exact instant",
            "marks": marks,
        }))
        .expect("marks are JSON");
        std::fs::write(&path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))?;
        extra.push(path);
    }

    let mut file = create(dir, "signal.npy")?;
    let written = npy::write_f64(
        &mut file,
        &[most, towers],
        padded(signal, |d, k| signal.gradiometer[signal.starts[d] + k], 0.0),
    );
    finish(dir, "signal.npy", written, file)?;
    list(
        "signal",
        &[most, towers],
        npy::F64,
        "rad",
        "the gradiometer's differential phase, with each tower's sign as the manifest states; 0 where `valid` is false",
    );

    let mut file = create(dir, "signal_per_ifo.npy")?;
    let pair = |d: usize, k: usize| {
        let at = signal.starts[d] + k;
        [signal.lower[at], signal.upper[at]]
    };
    let both = padded(signal, pair, [0.0, 0.0]).flatten();
    let written = npy::write_f64(&mut file, &[most, towers, 2], both);
    finish(dir, "signal_per_ifo.npy", written, file)?;
    list(
        "signal_per_ifo",
        &[most, towers, 2],
        npy::F64,
        "rad",
        "the two interferometers' own phases: [..., 0] the lower (δφ₁), [..., 1] the upper (δφ₂)",
    );

    // The four channels of ΔΦ (TASK-S11-11): the sum of which, in this order, is `signal`.
    let mut file = create(dir, "channel.npy")?;
    let parts = |d: usize, k: usize| {
        let at = signal.starts[d] + k;
        signal.parts(at)
    };
    let written = npy::write_f64(&mut file, &[most, towers, 4], padded(signal, parts, [0.0; 4]).flatten());
    finish(dir, "channel.npy", written, file)?;
    list(
        "channel",
        &[most, towers, 4],
        npy::F64,
        "rad",
        "the gradiometer's ΔΦ by channel: [..., 0] targets, [..., 1] ambient, [..., 2] uldm (the scene's injected tones), [..., 3] noise; `signal` is ((targets + ambient) + uldm) + noise, bit for bit; 0 where `valid` is false",
    );

    let mut file = create(dir, "tower_offsets.npy")?;
    let written = npy::write_f64(&mut file, &[towers + 1], signal.starts.iter().map(|s| *s as f64));
    finish(dir, "tower_offsets.npy", written, file)?;
    list(
        "tower_offsets",
        &[towers + 1],
        npy::F64,
        "1",
        "where each tower's shots begin in the `_flat` arrays, and the end: D + 1 whole numbers, as f8",
    );

    let mut file = create(dir, "t_flat.npy")?;
    let written =
        npy::write_f64(&mut file, &[total], flat(signal).map(|(d, k)| signal.readout(d, k).seconds()));
    finish(dir, "t_flat.npy", written, file)?;
    list(
        "t_flat",
        &[total],
        npy::F64,
        "s",
        "each tower's own readout times, the nearest seconds, tower after tower (CSR)",
    );

    let mut file = create(dir, "t_span_flat.npy")?;
    let written = npy::write_i64(&mut file, &[total], flat(signal).map(|(d, k)| signal.readout(d, k).span()));
    finish(dir, "t_span_flat.npy", written, file)?;
    list(
        "t_span_flat",
        &[total],
        npy::I64,
        "1",
        "each readout's whole spans of 2^20 s, tower after tower (CSR): `time_span`'s",
    );

    let mut file = create(dir, "t_offset_flat.npy")?;
    let written =
        npy::write_f64(&mut file, &[total], flat(signal).map(|(d, k)| signal.readout(d, k).offset()));
    finish(dir, "t_offset_flat.npy", written, file)?;
    list(
        "t_offset_flat",
        &[total],
        npy::F64,
        "s",
        "each readout's offset within its span, tower after tower (CSR): `time_offset`'s",
    );

    let mut file = create(dir, "valid_flat.npy")?;
    let written = npy::write_bool(&mut file, &[total], signal.valid.iter().copied());
    finish(dir, "valid_flat.npy", written, file)?;
    list("valid_flat", &[total], npy::BOOL, "", "whether each shot was taken, tower after tower (CSR)");

    let mut file = create(dir, "phase_flat.npy")?;
    let written = npy::write_f64(&mut file, &[total], signal.gradiometer.iter().copied());
    finish(dir, "phase_flat.npy", written, file)?;
    list("phase_flat", &[total], npy::F64, "rad", "the gradiometer's ΔΦ, tower after tower (CSR)");

    let mut file = create(dir, "phase_per_ifo_flat.npy")?;
    let written = npy::write_f64(
        &mut file,
        &[total, 2],
        signal.lower.iter().zip(&signal.upper).flat_map(|(l, u)| [*l, *u]),
    );
    finish(dir, "phase_per_ifo_flat.npy", written, file)?;
    list("phase_per_ifo_flat", &[total, 2], npy::F64, "rad", "δφ₁ and δφ₂, tower after tower (CSR)");

    let mut file = create(dir, "detector_placement.npy")?;
    let placed = spec.array.towers.iter().flat_map(|tower| {
        let [x, y, z] = tower.position;
        [x, y, z, 1.0, 0.0, 0.0, 0.0]
    });
    let written = npy::write_f64(&mut file, &[towers, 7], placed);
    finish(dir, "detector_placement.npy", written, file)?;
    list(
        "detector_placement",
        &[towers, 7],
        npy::F64,
        "m, then 1",
        "each tower's base x, y, z, then the quaternion w, x, y, z of its axis (upright)",
    );

    let mut file = create(dir, "source_position.npy")?;
    let positions = (0..bodies).flat_map(|n| {
        let poses = &poses;
        time.iter().flat_map(move |time| poses.position(n, *time).to_array())
    });
    let written = npy::write_f64(&mut file, &[bodies, nominal, 3], positions);
    finish(dir, "source_position.npy", written, file)?;
    list(
        "source_position",
        &[bodies, nominal, 3],
        npy::F64,
        "m",
        "each body's position at `time` (the array's nominal clock), whether or not it exists then",
    );

    // How each body is turned at each of those times, a unit quaternion w, x, y, z (body frame to
    // world frame): the identity for a body that does not turn (TASK-S6-09).
    let mut file = create(dir, "source_orientation.npy")?;
    let rotations = (0..bodies).flat_map(|n| {
        let poses = &poses;
        time.iter().flat_map(move |time| {
            let q = poses.rotation(n, *time);
            [q.w, q.x, q.y, q.z]
        })
    });
    let written = npy::write_f64(&mut file, &[bodies, nominal, 4], rotations);
    finish(dir, "source_orientation.npy", written, file)?;
    list(
        "source_orientation",
        &[bodies, nominal, 4],
        npy::F64,
        "1",
        "each body's turn at `time`, the unit quaternion w, x, y, z that takes its own frame to the world's (1, 0, 0, 0 for a body that does not turn), whether or not it exists then",
    );

    let mut file = create(dir, "source_mass.npy")?;
    let written = npy::write_f64(&mut file, &[bodies], masses.iter().copied());
    finish(dir, "source_mass.npy", written, file)?;
    list(
        "source_mass",
        &[bodies],
        npy::F64,
        "kg",
        "what each body weighs, in the scene's order: its `mass`, or for a voxel body of materials its densities times its volumes as voxelised",
    );

    let mut file = create(dir, "error_estimate.npy")?;
    let written = npy::write_f64(&mut file, &[towers], signal.estimates.iter().copied());
    finish(dir, "error_estimate.npy", written, file)?;
    list(
        "error_estimate",
        &[towers],
        npy::F64,
        "rad",
        "the largest quadrature estimate of any shot of any source at the tower: measured, by reading until two rules agree",
    );

    let scene = dir.join("scene.ron");
    std::fs::write(&scene, authored.to_ron()).map_err(|e| format!("{}: {e}", scene.display()))?;

    let manifest = dir.join("manifest.json");
    let comparison = compared_with.map(|name| {
        format!(
            "this bundle is of the scene's own instruments alone (`spec.array.instrument` and each tower's \
             override). The session was also reading the scene on {name}: none of that reading is in this bundle"
        )
    });
    let text = serde_json::to_string_pretty(&manifest_of(spec, signal, build, &listed, comparison, trees))
        .expect("a manifest is JSON");
    std::fs::write(&manifest, text + "\n").map_err(|e| format!("{}: {e}", manifest.display()))?;

    let mut files: Vec<PathBuf> =
        listed.iter().map(|array| dir.join(format!("{}.npy", array.name))).collect();
    files.extend(extra);
    files.extend([scene, manifest]);
    Ok(files)
}

/// The instruments of the array, each once, and which each tower flies: `(table, column)`. The
/// table lists the distinct resolved instruments in the order of the first tower that flies each
/// (the array's own first, whether or not a tower flies it), as the spec writes an instrument;
/// the column gives each tower's row.
#[must_use]
pub fn instrument_table(spec: &SceneSpec) -> (Vec<crate::InstrumentSpec>, Vec<usize>) {
    let mut table = vec![spec.array.instrument.clone()];
    let mut column = Vec::with_capacity(spec.array.towers.len());
    for own in spec.array.instruments() {
        let key = crate::read::instrument_key(&own.instrument());
        let row = table.iter().position(|row| {
            crate::read::instrument_key(&row.instrument()) == key
                && row.tower_height.to_bits() == own.tower_height.to_bits()
                && row.cycle.to_bits() == own.cycle.to_bits()
        });
        let row = row.unwrap_or_else(|| {
            table.push(own.clone());
            table.len() - 1
        });
        column.push(row);
    }
    (table, column)
}
/// The platform the numbers were made on, `arch-os`: `x86_64-windows`, or `wasm32-unknown` in a
/// browser page (the target has no OS of its own, and std names none).
#[must_use]
pub fn platform() -> String {
    let os = if std::env::consts::OS.is_empty() { "unknown" } else { std::env::consts::OS };
    format!("{}-{os}", std::env::consts::ARCH)
}

/// The numerics block: what made the numbers, so that they can be made again or doubted.
#[must_use]
pub fn numerics(spec: &SceneSpec, build: &Build) -> serde_json::Value {
    let instrument = spec.array.instrument.instrument();
    serde_json::json!({
        "engine": build.json(),
        "platform": platform(),
        "precision": "f64 on the CPU",
        "quadrature": format!("{DEFAULT_QUADRATURE:?}, panels halved until two rules agree"),
        "phase_tolerance_rad": PHASE_TOLERANCE,
        "phase_tolerance_relative": PHASE_TOLERANCE_RELATIVE,
        "max_halvings": MAX_HALVINGS,
        "max_nodes_per_read": MAX_NODES,
        "constants": {
            "big_g": instrument.big_g,
            "hbar": instrument.hbar,
            "atom_mass_kg": instrument.atom_mass,
            "kick_velocity_m_per_s": instrument.kick_velocity(),
            "gravity_m_per_s2": instrument.gravity,
        },
        "replay": "bit-identical with the same binary on the same platform (sin and cos are the platform's)",
    })
}

fn manifest_of(
    spec: &SceneSpec,
    signal: &Signal,
    build: &Build,
    listed: &[Listed],
    comparison: Option<String>,
    trees: &[Option<std::sync::Arc<cav_core::voxel::VoxTree>>],
) -> serde_json::Value {
    let arrays: Vec<serde_json::Value> = listed
        .iter()
        .map(|array| {
            serde_json::json!({
                "name": array.name,
                "file": format!("{}.npy", array.name),
                "shape": array.shape,
                "dtype": array.dtype,
                "unit": array.unit,
                "about": array.about,
            })
        })
        .collect();
    let words = |sign: SignSpec| match sign {
        SignSpec::LowerMinusUpper => {
            "lower minus upper (δφ₁ − δφ₂): George's convention. v1's bundles are upper minus lower: the opposite sign"
        }
        SignSpec::UpperMinusLower => {
            "upper minus lower (δφ₂ − δφ₁): v1's convention, set by this scene's instrument"
        }
    };
    let (table, column) = instrument_table(spec);
    // One sign for the whole array when every tower has it; else each tower's in its row.
    let signs: Vec<SignSpec> = column.iter().map(|row| table[*row].sign).collect();
    let sign = match signs.first() {
        Some(first) if signs.iter().any(|s| s != first) => {
            "each tower's own: see `instruments` and `tower_instrument`".to_owned()
        }
        Some(first) => words(*first).to_owned(),
        None => words(spec.array.instrument.sign).to_owned(),
    };
    serde_json::json!({
        "cavendish_bundle": BUNDLE_VERSION,
        "scene": spec.name,
        "shots": signal.most(),
        "shots_per_tower": (0..signal.towers).map(|d| signal.count(d)).collect::<Vec<_>>(),
        "first_shot": signal.first,
        "first_shot_means": "the run's shot that is each tower's first in these arrays, from 0: all 0 for a whole run, and for a window (`cav run --from --to`) the shot the window starts at, so shot k here is shot first_shot[d] + k of the run (jitter, loss and noise are keyed by the run's number)",
        "ragged": "each tower has its own shots: the (T_max, D) arrays are padded where a tower has fewer \
                   (`mask` false: `detector_time` NaN, the values 0, `valid` false), and the `_flat` arrays hold \
                   every tower's shots one after another, tower d's at tower_offsets[d]..tower_offsets[d + 1]. \
                   NaN appears only where `mask` is false",
        "instruments": table,
        "tower_instrument": column,
        "towers": signal.towers,
        "channels": crate::channels::NAMES,
        "channels_means": "the last axis of channel.npy, in order; `signal` is their sum in that order. A body is in `targets` \
                           unless its `channel` says `Ambient`; the floor and the world are targets; `uldm` is the scene's \
                           `injections`; `noise` is the readout's noise (zero until the scene has any)",
        "sources": crate::read::sources(spec).len(),
        "bodies": spec.bodies.len(),
        "sign": sign,
        "settled": signal.settled,
        "truncated": signal.truncated,
        "truncated_means": "null when every source's matter was read; a number r (metres) when the world was read only \
                            within r of each tower's atoms' path: the arrays are of that matter alone, and `settled` is false \
                            (since S5 the world is read whole, so r is 0: a world past its octree's caps, not read at all)",
        "world": signal.world,
        "world_means": "null when the scene has no world or its world was not read; else world.read.tolerance (radians) \
                        and for each tower in order: ledger, the walk's bound on what its accepted nodes leave out read \
                        through the flight (radians, both interferometers added; \"inf\" when a cap stopped the walk); \
                        accepted and per_level, the octree's nodes read by their expansion, from the chunks (level 0) \
                        up; opened, the chunks opened; blocks and blocks_per_level, the blocks of 2, 4, 8 and 16 cells \
                        of opened chunks read by their expansion; leaves, read one by one; degree, far and near, the \
                        local expansion along the tower's line (degree 0: none) and the accepted nodes in it and \
                        beside it; audit, the expansion's audit (radians, not a bound); settled, whether the walk \
                        reached the tolerance. The tower's estimate (error_estimate.npy) includes ledger and audit",
        "sway": signal.sway,
        "sway_means": "null when the scene holds no swaying objects; else tolerance (radians, 1e-6 by default) \
                       and for each tower in order: ledger, the sum of B = sum m|U_rz|G across all visual-only \
                       swaying objects left at rest in physics (radians, included in error_estimate.npy); \
                       visual_objects, swaying objects kept on the visual rung; physical_objects, swaying \
                       objects promoted because B > tolerance at any tower",
        "density": density_ledgers(spec, trees),
        "density_means": "one entry for each body, in order: null for a body whose material has no density field; else how its voxels' moments were integrated (TASK-S6-07): worst, the worst cell's estimated error over its mass (0 when every cell is exact); at, that cell's Morton key and level; estimated, the cells read by the adaptive rule; capped, those that hit its bisection cap; cells, every graded cell; or error, why it was not graded",
        "warnings": signal.warnings.iter().map(|warning| warning.text.clone()).collect::<Vec<_>>(),
        "comparison": comparison,
        "numerics": numerics(spec, build),
        "arrays": arrays,
        "spec": spec,
    })
}

/// The density line of each body's ledger (the manifest's `density`): `null` for a body without a
/// density field.
fn density_ledgers(
    spec: &SceneSpec,
    trees: &[Option<std::sync::Arc<cav_core::voxel::VoxTree>>],
) -> serde_json::Value {
    spec.bodies
        .iter()
        .enumerate()
        .map(|(n, body)| {
            let Some(shape) = &body.shape else { return serde_json::Value::Null };
            // The grading that made the tree the caller lent, kept on it; a body with no lent tree
            // is made (and graded) here.
            let ledger = match trees.get(n).and_then(Option::as_ref) {
                Some(tree) if tree.graded.is_empty() || tree.density_ledger.is_some() => {
                    Ok(tree.density_ledger)
                }
                _ => shape.density_ledger(&spec.materials),
            };
            match ledger {
                Ok(None) => serde_json::Value::Null,
                Ok(Some(l)) => serde_json::json!({
                    "worst": l.worst,
                    "at": l.at.map(|(key, level)| [u64::from(key), u64::from(level)]),
                    "estimated": l.estimated,
                    "capped": l.capped,
                    "cells": l.cells,
                }),
                Err(why) => serde_json::json!({ "error": why }),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dev, read};
    use cav_core::forward::Channel;
    use cav_validate::Measured;

    fn build() -> Build {
        Build { version: "0.0.0".into(), revision: "0123abc".into(), dirty: Some(false) }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/bundles").join(name);
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// The staggered scene, short, with a schedule that leaves shots out: every kind of array
    /// has something in it.
    fn scene() -> SceneSpec {
        let mut scene = dev::staggered();
        scene.duration = 60.0;
        scene.array.schedule.loss = 0.2;
        scene.bodies.push(crate::BodySpec::point("still", 3.0, [1.0, -2.0, 0.5]));
        assert_eq!(scene.validate(), Ok(()));
        scene
    }

    fn array(dir: &Path, name: &str) -> npy::Array {
        npy::parse(&std::fs::read(dir.join(format!("{name}.npy"))).unwrap())
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// An `i64` array of the bundle: the shape and the values. [`npy::parse`] does not read
    /// `'<i8'` (it refuses it by name), so the header is read as `'<f8'`, which has the same
    /// width, and the values' bits are taken as `i64`.
    fn i64s(dir: &Path, name: &str) -> (Vec<usize>, Vec<i64>) {
        let mut bytes = std::fs::read(dir.join(format!("{name}.npy"))).unwrap();
        let at = bytes.windows(3).position(|w| w == b"<i8").unwrap_or_else(|| panic!("{name} is not '<i8'"));
        bytes[at..at + 3].copy_from_slice(b"<f8");
        let (shape, values) = npy::parse(&bytes).unwrap().into_f64().unwrap();
        (shape, values.into_iter().map(|v| v.to_bits() as i64).collect())
    }

    cav_validate::case! {
        test: validation_bundle_round_trips,
        name: "bundle.round_trip",
        subsystem: "bundle",
        slice: "S2",
        reference: Exact,
        against: "a bundle of the staggered scene (five towers on their own clocks, a fifth of the shots lost, two bodies) written and read back; values of any array that differ in any bit from what the engine holds, and shapes that are not the stated ones",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let scene = scene();
            let signal = read::signal(&scene).unwrap();
            let dir = scratch("round trip");
            let files = write(&dir, &scene, &signal, &build(), None).unwrap();
            // S2's eleven, since S3 the mask, the counts and the four flat arrays with their offsets,
            // since version 5 the span and the offset of each time (padded and flat), and since
            // version 6 `channel.npy`.
            assert_eq!(files.len(), 24);
            let (shots, towers) = (signal.times(0).len(), 5);
            let mut wrong = 0usize;
            let mut check = |name: &str, shape: &[usize], expected: Vec<f64>| {
                let (found, values) = array(&dir, name).into_f64().unwrap();
                wrong += usize::from(found != shape);
                wrong += usize::from(values.len() != expected.len());
                wrong += values.iter().zip(&expected).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            };
            let by_shot = |values: &[f64]| -> Vec<f64> {
                (0..shots).flat_map(|k| (0..towers).map(move |d| (d, k))).map(|(d, k)| values[d * shots + k]).collect()
            };
            check("time", &[shots], signal.times(0).iter().map(|t| t.seconds()).collect());
            check("detector_time", &[shots, towers], (0..shots).flat_map(|k| (0..towers).map(move |d| (d, k))).map(|(d, k)| signal.readout(d, k).seconds()).collect());
            check("signal", &[shots, towers], by_shot(&signal.gradiometer));
            let per_ifo: Vec<f64> = (0..shots)
                .flat_map(|k| (0..towers).map(move |d| (d, k)))
                .flat_map(|(d, k)| [signal.lower[d * shots + k], signal.upper[d * shots + k]])
                .collect();
            check("signal_per_ifo", &[shots, towers, 2], per_ifo);
            check("error_estimate", &[towers], signal.estimates.clone());
            // Every tower has every shot: the flat arrays are the signal as the engine holds it.
            check("n_shots", &[towers], vec![shots as f64; towers]);
            check("tower_offsets", &[towers + 1], (0..=towers).map(|d| (d * shots) as f64).collect());
            check("phase_flat", &[towers * shots], signal.gradiometer.clone());
            check("t_flat", &[towers * shots], (0..towers).flat_map(|d| signal.readouts(d)).map(|t| t.seconds()).collect());
            let (shape, mask) = array(&dir, "mask").into_bool().unwrap();
            let masked = usize::from(shape != [shots, towers]) + mask.iter().filter(|m| !**m).count();
            check("source_mass", &[2], vec![scene.bodies[0].mass, 3.0]);
            let placement: Vec<f64> = scene.array.towers.iter().flat_map(|t| [t.position[0], t.position[1], t.position[2], 1.0, 0.0, 0.0, 0.0]).collect();
            check("detector_placement", &[towers, 7], placement);
            let positions: Vec<f64> = scene.bodies.iter().flat_map(|body| signal.times(0).iter().flat_map(|t| body.position(*t, 9.81))).collect();
            check("source_position", &[2, shots, 3], positions);
            // Neither body turns: every orientation is the identity quaternion.
            check("source_orientation", &[2, shots, 4], (0..2 * shots).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect());
            wrong += masked;
            let (shape, taken) = array(&dir, "valid").into_bool().unwrap();
            let expected: Vec<bool> = (0..shots).flat_map(|k| (0..towers).map(move |d| (d, k))).map(|(d, k)| signal.valid[d * shots + k]).collect();
            wrong += usize::from(shape != [shots, towers]) + taken.iter().zip(&expected).filter(|(a, b)| a != b).count();
            // The scene in the bundle is the scene.
            assert_eq!(crate::load(dir.join("scene.ron").to_str().unwrap()).unwrap(), scene);
            // What the arrays say is what was read: the gradiometer is lower minus upper, a shot
            // not taken is exactly zero, and some shots were not taken.
            let (_, signal_values) = array(&dir, "signal").into_f64().unwrap();
            let (_, pair) = array(&dir, "signal_per_ifo").into_f64().unwrap();
            // (To rounding and not to the bit: ΔΦ is the sum over sources of each source's own
            // difference, which is how the difference is kept free of cancellation.)
            let peak = signal_values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!((0..shots * towers).all(|n| (signal_values[n] - (pair[2 * n] - pair[2 * n + 1])).abs() <= 1e-12 * peak));
            let untaken = taken.iter().filter(|t| !**t).count();
            assert!(untaken >= 15 && taken.iter().zip(&signal_values).all(|(t, v)| *t || v.to_bits() == 0), "{untaken} not taken");
            // Control: one bit of one value changed in a file is one value that differs.
            let path = dir.join("signal.npy");
            let mut bytes = std::fs::read(&path).unwrap();
            let last = bytes.len() - 8;
            bytes[last] ^= 1;
            std::fs::write(&path, &bytes).unwrap();
            let (_, nudged) = array(&dir, "signal").into_f64().unwrap();
            assert_eq!(nudged.iter().zip(&signal_values).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), 1);
            Measured::Error(wrong as f64)
        },
    }

    #[test]
    fn source_mass_is_what_each_body_weighs() {
        // S19 review I1: a voxel body of steel weighs ρ·V (a 0.4 m box whose faces lie on cell
        // faces, so its voxelised volume is its volume), not the placeholder in its `mass` field.
        // Control: the uniform bodies write their `mass` to the bit, and the placeholder is far
        // from ρ·V, so writing the field would fail the first check.
        let mut scene = dev::staggered();
        scene.duration = 10.0;
        let mut shape =
            crate::shape::ShapeSpec::new(crate::shape::ShapeKind::Cuboid { size: [0.4; 3] }, 0.1, 2);
        shape.material = Some("steel".into());
        let placeholder = 1.0;
        scene.bodies.push(crate::BodySpec::shaped(
            "steel box",
            placeholder,
            shape,
            crate::Motion::Static { position: [3.0, 3.0, 1.0] },
        ));
        assert_eq!(scene.validate(), Ok(()));
        let signal = read::signal(&scene).unwrap();
        let dir = scratch("source mass");
        write(&dir, &scene, &signal, &build(), None).unwrap();
        let (shape, masses) = array(&dir, "source_mass").into_f64().unwrap();
        assert_eq!(shape, [scene.bodies.len()]);
        let rho = crate::materials::find(&[], "steel").unwrap().density;
        let expected = rho * 0.4 * 0.4 * 0.4;
        let steel = masses[scene.bodies.len() - 1];
        assert!((steel - expected).abs() <= 1e-12 * expected, "{steel} kg against ρV = {expected} kg");
        for (n, body) in scene.bodies.iter().enumerate().take(scene.bodies.len() - 1) {
            assert_eq!(masses[n].to_bits(), body.mass.to_bits(), "a uniform body writes its mass");
        }
        assert!((placeholder - expected).abs() > 1e-3 * expected, "the control: the field is not ρV");
        // The one rule: `mass_in` is what the bundle wrote, and a body of materials needs no
        // positive `mass` to be valid.
        assert_eq!(scene.bodies.last().unwrap().mass_in(&scene).unwrap().to_bits(), steel.to_bits());
        // Lent the body's tree, the bundle weighs it from the tree and writes the same bits (the
        // second review, minor 14). Control: lent another tree (a box twice as wide), it writes
        // that tree's mass, so the tree lent is the one read, not a second voxelisation.
        let last = scene.bodies.len() - 1;
        let tree_of = |size: f64| {
            let mut shape = scene.bodies[last].shape.clone().unwrap();
            shape.kind = crate::shape::ShapeKind::Cuboid { size: [size, 0.4, 0.4] };
            Some(std::sync::Arc::new(shape.tree(1.0, &scene.materials).unwrap()))
        };
        let lent = |tree| {
            let mut trees = vec![None; last];
            trees.push(tree);
            let dir = scratch("source mass lent");
            write_with(&dir, &scene, &signal, &build(), None, &trees).unwrap();
            array(&dir, "source_mass").into_f64().unwrap().1[last]
        };
        assert_eq!(lent(tree_of(0.4)).to_bits(), steel.to_bits());
        assert!((lent(tree_of(0.8)) - 2.0 * expected).abs() <= 1e-12 * expected, "the tree lent is read");
        scene.bodies.last_mut().unwrap().mass = 0.0;
        assert_eq!(scene.validate(), Ok(()));
        scene.bodies.last_mut().unwrap().shape.as_mut().unwrap().material = None;
        let why = scene.validate().unwrap_err().0;
        assert!(
            why.starts_with(&format!("bodies[{}].mass", scene.bodies.len() - 1)),
            "a uniform body must weigh: {why}"
        );
    }

    #[test]
    fn a_bundle_with_a_nan_is_refused() {
        let scene = scene();
        let mut signal = read::signal(&scene).unwrap();
        let shots = signal.times(0).len();
        let dir = scratch("not a number");
        // One value that is not a number, in the upper interferometer of tower 3 at shot 5.
        signal.upper[2 * shots + 4] = f64::NAN;
        let why = write(&dir, &scene, &signal, &build(), None).unwrap_err();
        assert!(why.contains("δφ₂ of tower 3 at shot 5") && why.contains("is not a number"), "{why}");
        assert!(!dir.exists(), "nothing was written, not even the directory");
        // An infinity is exact and is allowed: the half-space's own channels.
        let floor = dev::infinite_floor();
        let infinite = read::signal(&floor).unwrap();
        let dir = scratch("half space");
        write(&dir, &floor, &infinite, &build(), None).unwrap();
        let (_, pair) = array(&dir, "signal_per_ifo").into_f64().unwrap();
        assert!(pair.iter().all(|value| *value == f64::INFINITY));
        let (_, null) = array(&dir, "signal").into_f64().unwrap();
        assert!(null.iter().all(|value| value.to_bits() == 0));
        let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
        assert!(manifest.contains("the floor is a half-space"), "the manifest carries the warning");
        // A signal that is another scene's is refused too. Control: the whole one is written.
        let other = read::signal(&dev::point()).unwrap();
        let mut fewer = scene.clone();
        fewer.array.towers.truncate(3);
        assert!(write(&dir, &fewer, &other, &build(), None).unwrap_err().contains("not this scene's signal"));
        signal.upper[2 * shots + 4] = 0.0;
        assert!(write(&scratch("whole"), &scene, &signal, &build(), None).is_ok());
    }

    #[test]
    fn the_manifest_says_what_made_it() {
        let scene = scene();
        let signal = read::signal(&scene).unwrap();
        let dir = scratch("manifest");
        write(&dir, &scene, &signal, &build(), None).unwrap();
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["cavendish_bundle"], 6);
        assert_eq!(
            (&manifest["scene"], &manifest["towers"], &manifest["bodies"]),
            (&"staggered".into(), &5.into(), &2.into())
        );
        assert_eq!(manifest["sources"], crate::read::sources(&scene).len());
        // The sign, in words, and that it is not v1's.
        let sign = manifest["sign"].as_str().unwrap();
        assert!(
            sign.starts_with("lower minus upper") && sign.contains("v1's bundles are upper minus lower"),
            "{sign}"
        );
        // The numerics: precision, quadrature, tolerances, the engine's revision, the platform.
        let numerics = &manifest["numerics"];
        // With what the two are: the build's, not the tree's at the time of writing.
        assert_eq!(
            numerics["engine"],
            serde_json::json!({"version": "0.0.0", "revision": "0123abc", "dirty": false, "built_from": BUILT_FROM})
        );
        assert!(BUILT_FROM.contains("fixed at compile time") && BUILT_FROM.contains("git is not asked"));
        // A build that does not know says so in a word, not with a null; a dirty one says true.
        let unknown = Build { version: "0.0.0".into(), revision: "unknown".into(), dirty: None };
        assert_eq!(
            (&unknown.json()["revision"], &unknown.json()["dirty"]),
            (&"unknown".into(), &"unknown".into())
        );
        assert_eq!(Build { dirty: Some(true), ..build() }.json()["dirty"], true);
        assert_eq!(numerics["precision"], "f64 on the CPU");
        assert_eq!(numerics["phase_tolerance_rad"], 1e-10);
        assert!(numerics["quadrature"].as_str().unwrap().contains("Gauss"));
        assert_eq!(numerics["constants"]["atom_mass_kg"], cav_core::constants::SR87_MASS);
        assert!(numerics["replay"].as_str().unwrap().contains("same platform"));
        // Every array is listed with its shape, dtype and unit, and the file is there.
        let arrays = manifest["arrays"].as_array().unwrap();
        assert_eq!(arrays.len(), 22);
        for listed in arrays {
            let name = listed["name"].as_str().unwrap();
            let shape: Vec<usize> =
                listed["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
            if listed["dtype"] == "<i8" {
                assert_eq!(i64s(&dir, name).0, shape, "{name}");
                continue;
            }
            let found = array(&dir, name);
            assert_eq!(found.shape, shape, "{name}");
            assert_eq!(found.descr(), listed["dtype"].as_str().unwrap());
        }
        let signal_entry = arrays.iter().find(|a| a["name"] == "signal").unwrap();
        assert_eq!((&signal_entry["unit"], &signal_entry["dtype"]), (&"rad".into(), &"<f8".into()));
        // The scene, verbatim: the manifest alone regenerates the bundle.
        assert_eq!(SceneSpec::from_json(&manifest["spec"].to_string()).unwrap(), scene);
        // No comparison was on: the manifest says so with a null. With one on it says, in
        // words, that the bundle is of the scene's own instrument and what is not in it.
        assert!(manifest["comparison"].is_null());
        write(&dir, &scene, &signal, &build(), Some("AICE")).unwrap();
        let compared = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
        assert!(compared.contains("of the scene's own instruments alone") && compared.contains("on AICE"));
        // Control: v1's sign is said as v1's when the scene asks for it.
        let mut flipped = scene.clone();
        flipped.array.instrument.sign = SignSpec::UpperMinusLower;
        let signal = read::signal(&flipped).unwrap();
        write(&dir, &flipped, &signal, &build(), None).unwrap();
        let again = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
        assert!(again.contains("upper minus lower (δφ₂ − δφ₁): v1's convention"));
    }

    #[test]
    fn a_ragged_bundle_round_trips() {
        // AION-10 and AICE in one array: 2 s against 5 s cycles, 1.46 s against 5 s flights.
        let mut scene = dev::mixed_array();
        scene.duration = 41.0;
        let signal = read::signal(&scene).unwrap();
        let counts: Vec<usize> = (0..signal.towers).map(|d| signal.count(d)).collect();
        assert!(
            counts.iter().any(|c| *c != counts[0]),
            "the towers have different numbers of shots: {counts:?}"
        );
        let (most, towers, total) = (signal.most(), signal.towers, signal.clock.len());
        let dir = scratch("ragged");
        write(&dir, &scene, &signal, &build(), None).unwrap();
        let f64s = |name: &str| array(&dir, name).into_f64().unwrap();
        let bools = |name: &str| array(&dir, name).into_bool().unwrap();
        let mut wrong = 0usize;
        // The flat arrays are the engine's, bit for bit, with their offsets.
        let (shape, offsets) = f64s("tower_offsets");
        wrong += usize::from(shape != [towers + 1]);
        wrong += offsets.iter().zip(&signal.starts).filter(|(a, b)| **a != **b as f64).count();
        let (shape, flat) = f64s("phase_flat");
        wrong += usize::from(shape != [total]);
        wrong += flat.iter().zip(&signal.gradiometer).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let (_, t) = f64s("t_flat");
        let readouts: Vec<f64> = (0..towers).flat_map(|d| signal.readouts(d)).map(|t| t.seconds()).collect();
        wrong += t.iter().zip(&readouts).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let (_, pair) = f64s("phase_per_ifo_flat");
        wrong += (0..total).filter(|n| pair[2 * n].to_bits() != signal.lower[*n].to_bits()).count();
        // The padded view: each tower's values in its column, the padding masked, NaN in the
        // readout times and nowhere else, zeros in the values, and the counts.
        let (shape, padded) = f64s("signal");
        wrong += usize::from(shape != [most, towers]);
        let (_, times) = f64s("detector_time");
        let (_, mask) = bools("mask");
        let (_, valid) = bools("valid");
        let (_, n) = f64s("n_shots");
        for d in 0..towers {
            wrong += usize::from(n[d] != counts[d] as f64);
            for k in 0..most {
                let at = k * towers + d;
                if k < counts[d] {
                    wrong += usize::from(
                        !mask[at]
                            || padded[at].to_bits() != signal.channel(d, Channel::Gradiometer)[k].to_bits(),
                    );
                    wrong += usize::from(
                        times[at].to_bits() != signal.readout(d, k).seconds().to_bits()
                            || valid[at] != signal.taken(d)[k],
                    );
                } else {
                    wrong += usize::from(
                        mask[at] || valid[at] || padded[at].to_bits() != 0 || !times[at].is_nan(),
                    );
                }
            }
        }
        assert_eq!(wrong, 0);
        assert!(mask.iter().any(|m| !m), "the control: there is padding to check");
        // The instruments are listed once each, and each tower names its row.
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
        let rows = manifest["instruments"].as_array().unwrap();
        let column: Vec<usize> = manifest["tower_instrument"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(column.len(), towers);
        for (d, row) in column.iter().enumerate() {
            assert_eq!(rows[*row]["half_sequence"], scene.array.instrument_of(d).half_sequence);
        }
        assert!(rows.len() >= 2 && column.iter().any(|r| *r != column[0]));
        assert!(manifest["ragged"].as_str().unwrap().contains("NaN appears only where `mask` is false"));
        // Control: an even array is not ragged: no padding at all.
        let even = read::signal(&dev::comb()).unwrap();
        assert!((0..even.towers).all(|d| even.count(d) == even.most()));
    }

    #[test]
    fn slow_a_world_bundle_round_trips_and_says_what_it_read() {
        // `world-box`: the world is a source like a body, so its bundle is the signal bit for bit,
        // and the scene in it (with its world) is the scene.
        let scene = dev::world_box();
        let signal = read::signal(&scene).unwrap();
        assert!(signal.gradiometer.iter().any(|v| *v != 0.0), "the world is read");
        let dir = scratch("world");
        write(&dir, &scene, &signal, &build(), None).unwrap();
        let (_, flat) = array(&dir, "phase_flat").into_f64().unwrap();
        assert!(flat.iter().zip(&signal.gradiometer).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(crate::load(dir.join("scene.ron").to_str().unwrap()).unwrap(), scene);
        let manifest = |dir: &Path| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap()
        };
        let whole = manifest(&dir);
        assert!(whole["truncated"].is_null() && whole["settled"] == true, "{}", whole["truncated"]);
        assert_eq!(SceneSpec::from_json(&whole["spec"].to_string()).unwrap(), scene);
        // Control: a world past the octree's caps (stress-1e10's kilometre) is not read: a
        // reading of none of its matter, and the bundle says so as a fact, not only in words.
        let mut part = scene.clone();
        part.world = crate::dev::stress_1e10().world;
        let partial = read::signal(&part).unwrap();
        assert_eq!(partial.truncated, Some(0.0));
        assert!(!partial.settled);
        let dir = scratch("world, part");
        write(&dir, &part, &partial, &build(), None).unwrap();
        let said = manifest(&dir);
        assert_eq!((&said["truncated"], &said["settled"]), (&0.0.into(), &false.into()));
        assert!(said["truncated_means"].as_str().unwrap().contains("of that matter alone"));
    }

    #[test]
    fn the_ledger_is_in_the_bundle() {
        // W8 (TASK-S5-04): each tower's ledger of the world's read (the walk's ledger, its nodes
        // by level, its blocks, its leaves, the local expansion's degree and audit) is in the
        // manifest, the same as the signal has it, and each tower's estimate covers its ledger and
        // its audit. Two blocks at a 0.5 m pitch (chunks of 16 m) held to 1e-4 rad.
        use crate::world::tests::{boxed, scene, world_of};
        let mut world = world_of(
            0.5,
            vec![boxed([30.0, 2.0, -1.0], [40.0, 8.0, 3.0]), boxed([-12.0, -30.0, -2.0], [-4.0, -20.0, 6.0])],
        );
        world.read.tolerance = 1e-4;
        let scene = scene(world);
        let signal = read::signal(&scene).unwrap();
        let ledger = signal.world.clone().expect("the world's ledger");
        let dir = scratch("ledger");
        write(&dir, &scene, &signal, &build(), None).unwrap();
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
        let back: read::WorldLedger = serde_json::from_value(manifest["world"].clone()).unwrap();
        assert_eq!(back, ledger);
        assert_eq!(back.towers.len(), scene.array.towers.len());
        assert!(manifest["world_means"].as_str().unwrap().contains("audit"));
        let (_, estimates) = array(&dir, "error_estimate").into_f64().unwrap();
        for (tower, estimate) in back.towers.iter().zip(estimates) {
            assert_eq!(tower.per_level.iter().sum::<usize>(), tower.accepted);
            assert_eq!(tower.blocks_per_level.iter().sum::<usize>(), tower.blocks);
            assert!(tower.settled && tower.ledger + tower.audit <= back.tolerance);
            assert!(estimate >= tower.ledger + tower.audit, "{estimate} {tower:?}");
            assert_eq!(
                tower.far + tower.near,
                if tower.degree > 0 { tower.accepted + tower.blocks } else { 0 }
            );
        }
        // Something was read through the expansion, by a series, and leaf by leaf.
        assert!(back.towers.iter().any(|t| t.degree > 0 && t.audit > 0.0 && t.leaves > 0), "{back:?}");
        // Control: a scene with no world says null, and its words say what null means.
        let point = dev::point();
        let dir = scratch("ledger, none");
        write(&dir, &point, &read::signal(&point).unwrap(), &build(), None).unwrap();
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
        assert!(manifest["world"].is_null());
        assert!(manifest["world_means"].as_str().unwrap().starts_with("null when the scene has no world"));
    }

    #[test]
    fn bundles_carry_the_density_line() {
        // D10 (TASK-S6-07): the manifest's `density` has one entry a body: null for a body whose
        // material has no density field, else how its cells were integrated (here every one
        // exactly), and `density_means` says so. Control: a field the cells cannot all be
        // integrated exactly on (value noise far finer than the pitch) is estimated, and says it.
        let mut scene = dev::void();
        scene.array.towers = vec![crate::TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
        scene.duration = 3.0;
        let mut graded = crate::MaterialSpec::plain("graded", 2000.0, "#887766");
        graded.field = Some(crate::materials::DensityFieldSpec::linear([0.0, 0.0, 300.0]));
        scene.materials = vec![graded];
        let mut shape = crate::ShapeSpec::new(crate::ShapeKind::Cuboid { size: [0.4, 0.4, 0.4] }, 0.1, 2);
        shape.material = Some("graded".into());
        scene.bodies = vec![
            crate::BodySpec::point("plain", 10.0, [1.0, 0.0, 2.0]),
            crate::BodySpec::shaped("block", 1.0, shape, crate::Motion::Static { position: [2.0, 0.0, 3.0] }),
        ];
        assert_eq!(scene.validate(), Ok(()));
        let signal = read::signal(&scene).unwrap();
        let dir = scratch("density");
        write(&dir, &scene, &signal, &build(), None).unwrap();
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
        let density = manifest["density"].as_array().unwrap();
        assert_eq!(density.len(), 2);
        assert!(density[0].is_null());
        assert_eq!(density[1]["worst"], 0.0);
        assert_eq!(density[1]["estimated"], 0);
        assert!(density[1]["cells"].as_u64().unwrap() >= 1);
        assert!(manifest["density_means"].as_str().unwrap().contains("worst"));
        // M9: lent the body's tree, the manifest takes the ledger of that tree's own grading (kept
        // on it), the same line. Control: a tree whose grading kept none is graded again here.
        let tree = scene.bodies[1].shape.as_ref().unwrap().tree(1.0, &scene.materials).unwrap();
        assert!(tree.density_ledger.is_some());
        let lent = [None, Some(std::sync::Arc::new(tree.clone()))];
        let dir2 = scratch("density lent");
        write_with(&dir2, &scene, &signal, &build(), None, &lent).unwrap();
        let again: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir2.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(again["density"], manifest["density"]);
        let mut forgot = tree;
        forgot.density_ledger = None;
        let lent = [None, Some(std::sync::Arc::new(forgot))];
        write_with(&dir2, &scene, &signal, &build(), None, &lent).unwrap();
        let regraded: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir2.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(regraded["density"], manifest["density"]);
        // Control: an estimated field is reported, with the cell.
        scene.materials[0].field = Some(crate::materials::DensityFieldSpec::Noise {
            kind: crate::materials::NoiseKindSpec::Value,
            wavelength: 0.0015,
            amplitude: 100.0,
            seed: 1,
        });
        let ledger =
            scene.bodies[1].shape.as_ref().unwrap().density_ledger(&scene.materials).unwrap().unwrap();
        assert!(ledger.estimated > 0 && ledger.worst > 0.0 && ledger.at.is_some(), "{ledger:?}");
    }

    /// Criterion, written first (TASK-S11-11): a bundle of the staggered scene with one body ambient
    /// and a tone on towers 1 and 3 has `channel.npy` of shape (T_max, D, 4), whose four channels
    /// summed as ((targets + ambient) + uldm) + noise are `signal.npy` bit for bit in every cell
    /// (the padding included, which is 0); the manifest says version 6 and names the channels; the
    /// tone is in `uldm` of the two towers and nowhere else. Control: the sum in another order
    /// (targets + (ambient + uldm)) differs from `signal` in some cell, so the check can see a
    /// wrong order.
    #[test]
    fn a_bundle_holds_the_channels() {
        let mut scene = scene();
        scene.bodies[0].channel = crate::SourceChannel::Ambient;
        scene.injections = vec![crate::Injection::Tone {
            amplitude: 1.0e-2,
            frequency: 0.0213,
            phase: 0.2,
            towers: crate::Towers::List(vec![0, 2]),
        }];
        assert_eq!(scene.validate(), Ok(()));
        let signal = read::signal(&scene).unwrap();
        let dir = scratch("channels");
        write(&dir, &scene, &signal, &build(), None).unwrap();
        let (shape, parts) = array(&dir, "channel").into_f64().unwrap();
        let (shape_signal, whole) = array(&dir, "signal").into_f64().unwrap();
        let (most, towers) = (shape_signal[0], shape_signal[1]);
        assert_eq!(shape, [most, towers, 4]);
        let (mut reordered, mut tone_towers) = (false, [false; 5]);
        for cell in 0..most * towers {
            let [t, a, u, n] = [0, 1, 2, 3].map(|c| parts[cell * 4 + c]);
            assert_eq!((((t + a) + u) + n).to_bits(), whole[cell].to_bits(), "cell {cell}");
            reordered |= (t + (a + u) + n).to_bits() != whole[cell].to_bits();
            tone_towers[cell % towers] |= u != 0.0;
        }
        assert!(reordered, "the control: another order of summing is another number somewhere");
        assert_eq!(tone_towers, [true, false, true, false, false], "the tone is on the towers named");
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["cavendish_bundle"], 6);
        assert_eq!(manifest["channels"], serde_json::json!(["targets", "ambient", "uldm", "noise"]));
        assert!(
            manifest["arrays"]
                .as_array()
                .unwrap()
                .iter()
                .any(|a| a["name"] == "channel" && a["shape"] == serde_json::json!([most, towers, 4]))
        );
    }

    #[test]
    fn a_bundle_of_no_towers_is_written() {
        let mut scene = dev::no_towers();
        scene.duration = 10.0;
        let signal = read::signal(&scene).unwrap();
        let dir = scratch("no towers");
        let files = write(&dir, &scene, &signal, &build(), None).unwrap();
        assert_eq!(files.len(), 24);
        let (shape, _) = array(&dir, "signal").into_f64().unwrap();
        assert_eq!(shape, [0, 0]);
        let (shape, offsets) = array(&dir, "tower_offsets").into_f64().unwrap();
        assert_eq!((shape, offsets), (vec![1], vec![0.0]));
        // The tracks are still on the array's clock: the bodies move whether or not anyone reads them.
        let (shape, _) = array(&dir, "source_position").into_f64().unwrap();
        assert_eq!(shape[0], scene.bodies.len());
        assert!(shape[1] > 0);
    }
}
