//! `cav bench flythrough`: a scripted camera over `stress-1e10` (REBUILD §9.1 `flythrough`), or
//! over another scene with a world (`--scene town`, the loop scaled to its world),
//! drawn offscreen frame by frame as a window draws it (the world streamed a step a frame, its
//! meshes made a few a frame), with a frame-time trace. What this card holds is measured here:
//! the owner's ruling makes 60 fps and 10¹⁰ cells targets for a faster GPU, recorded, not gated.
//!
//! Each frame: the camera moves (three view commands), the engine polls (which streams), the
//! renderer draws one pane and the GPU is waited for, so a frame's time is CPU and GPU together.
//! The trace's columns are written in its header.

use std::fmt::Write as _;
use std::time::Instant;

use cav_engine::{Command, Engine, ViewCommand};
use cav_gpu::{Gpu, wgpu};
use cav_render::{PaneTarget, Renderer};

/// Where the camera is at `s` from 0 to 1 along the flythrough: its target (on the ground) and
/// its yaw, pitch (degrees) and distance (metres). A loop out from the array over the town and
/// back, low over the ground, looking along the way it goes; `scale` shrinks the loop for a smaller
/// world (1 for `stress-1e10`'s kilometre).
#[must_use]
pub fn path(s: f64, scale: f64) -> ([f64; 3], f64, f64, f64) {
    let angle = std::f64::consts::TAU * s;
    // An ellipse 480 m by 800 m through the array's neighbourhood at s = 0 (scaled).
    let (a, b) = (240.0 * scale, 400.0 * scale);
    let x = a * (angle.cos() - 1.0) + 20.0 * scale;
    let y = b * angle.sin();
    // Facing along the path: the camera behind the target, so its yaw points back along it.
    let (dx, dy) = (-a * angle.sin(), b * angle.cos());
    let heading = dy.atan2(dx).to_degrees();
    ([x, y, 0.0], heading + 180.0, 14.0, 24.0)
}

/// The loop's length, metres, at `scale`: Ramanujan's perimeter of the path's ellipse.
#[must_use]
pub fn loop_length(scale: f64) -> f64 {
    let (a, b) = (240.0 * scale, 400.0 * scale);
    std::f64::consts::PI * (3.0 * (a + b) - ((3.0 * a + b) * (a + 3.0 * b)).sqrt())
}

/// The GPU columns of a frame's row (ms: cull, ground and bodies, chunks, bricks, lines), from the
/// timing ring's newest numbers. They are read back two to three frames after the frame they
/// time (`cav_render::gpu_time`), so a row's GPU columns belong to an earlier frame; `NaN` where
/// the device has no timestamp queries or the scope has no inner marks (`CAV_GPU_TIMING`).
fn gpu_columns(renderer: &Renderer) -> [f64; 5] {
    let Some(times) = renderer.gpu_timing() else { return [f64::NAN; 5] };
    let at = |name: &str| times.scope_ms(name).unwrap_or(f64::NAN);
    [
        at("gpu.cull"),
        at("gpu.scene.ground_bodies"),
        at("gpu.scene.chunks"),
        at("gpu.scene.bricks"),
        at("gpu.scene.lines"),
    ]
}

/// The trace's summary: the mean, the median, the 99th percentile and the worst frame, ms.
fn summary(times: &[f64]) -> [f64; 4] {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
    [times.iter().sum::<f64>() / times.len() as f64, at(0.5), at(0.99), sorted[sorted.len() - 1]]
}

/// `cav bench schedule --years N` (T5): a tower's shot clock over `years` Julian years at a 2 s
/// cycle, timed: for the grid kinds (the plain schedule, alternating, jitter about a grid) the
/// count and the last shot, which cost a bisection (budget: 1 ms); for walk jitter the same, which
/// costs a running sum of one addition a shot, made once and kept at a checkpoint every 2¹⁶ shots
/// (budget: 60 s for thirty years, 4.7 × 10⁸ exact additions); then a seek to the middle of the run
/// through the checkpoints, and one window's shots. Each count and last shot is checked against
/// the closed form for the grid kinds, and for the walk the last shot is before the end and the
/// next is not. Written as text, for a person to read and the report to quote.
///
/// # Errors
/// When `years` is not above 0 and at most the longest timeline.
pub fn schedule(years: f64) -> Result<String, String> {
    use cav_core::time::Time;
    use cav_sim::timing::TowerClock;
    use cav_sim::{JitterKind, JitterModel, JitterSpec, ScheduleSpec};
    const YEAR: f64 = 365.25 * 86_400.0;
    let duration = years * YEAR;
    if !(duration > 0.0 && duration <= cav_sim::spec::limits::DURATION) {
        return Err(format!(
            "--years {years}: more than 0 and at most {} years",
            cav_sim::spec::limits::DURATION / YEAR
        ));
    }
    let jitter = |model, kind, delta| Some(JitterSpec { model, kind, delta });
    let kinds = [
        ("plain", ScheduleSpec::default(), false),
        ("alternating", ScheduleSpec { alternate: Some(2.5), ..ScheduleSpec::default() }, false),
        (
            "grid jitter",
            ScheduleSpec {
                jitter: jitter(JitterModel::Grid, JitterKind::Symmetric, 0.25),
                seed: 3,
                ..ScheduleSpec::default()
            },
            false,
        ),
        (
            "walk jitter",
            ScheduleSpec {
                jitter: jitter(JitterModel::Walk, JitterKind::Positive, 0.3),
                seed: 3,
                ..ScheduleSpec::default()
            },
            true,
        ),
    ];
    let mut out = format!("# a tower's shot clock over {years} Julian years ({duration} s) at a 2 s cycle\n");
    out +=
        "# kind          shots          last shot (s)     count+last   seek to the middle   a 1 h window\n";
    for (name, schedule, walk) in kinds {
        let clock = TowerClock::new(&schedule, 2.0, duration);
        let started = Instant::now();
        let count = clock.count()?;
        let last = clock.launch(count - 1);
        let counted = started.elapsed();
        let before =
            last < Time::from_seconds(duration) && clock.launch(count) >= Time::from_seconds(duration);
        let started = Instant::now();
        let middle = clock.launch(count / 2);
        let seek = started.elapsed();
        let started = Instant::now();
        let window = clock.range(middle, middle + 3_600.0)?;
        let windowed = started.elapsed();
        let budget = if walk { 60.0 } else { 1.0e-3 };
        let _ = writeln!(
            out,
            "{name:<14} {count:>12} {:>20.6}   {:>9.3?}{}   {seek:>10.3?}   {:>9.3?} ({} shots)",
            last.seconds(),
            counted,
            if counted.as_secs_f64() <= budget && before { " ok" } else { " OVER" },
            windowed,
            window.end - window.start
        );
    }
    out += "# budget (T5): count and last shot of a grid kind <= 1 ms; walk jitter <= 60 s for 30 years\n";
    Ok(out)
}

/// The median and the 99th percentile of the finite values of `values`, or `None` when none is.
fn p50_p99(values: &[f64]) -> Option<[f64; 2]> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return None;
    }
    let [_, median, p99, _] = summary(&finite);
    Some([median, p99])
}

/// Whether the flythrough's engine reads the world's gravity while it flies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadMode {
    /// The engine's forward workers are held before their first job: the frame is measured
    /// alone, with no read competing for the cores.
    Off,
    /// The read runs beside the frame, as in the application (it starts on load).
    Beside,
}

/// Extra options for [`flythrough_with_options`] (`docs/research/profiler.md` §5, `TASK-S25-36`).
#[derive(Clone, Copy, Debug, Default)]
pub struct FlythroughOptions {
    /// Synchronous drain (`flythrough --drain`): drains streaming and meshing queues before each
    /// scripted frame so `stream.*`, `mesh.*`, and `gpu.*` counters are exact (`work.*`).
    pub drain: bool,
    /// Resets [`cav_prof`] after the initial first-view load (`settle_world`) so profiler
    /// snapshots cover solely the `frames` flythrough loop.
    pub reset_prof_after_load: bool,
    /// Called once the first view is resident and before the first scripted frame, so that a
    /// profile run (`cav profile run`) can start its own collection there; runs after
    /// `reset_prof_after_load`'s reset.
    pub on_loaded: Option<fn()>,
}

/// Flies `frames` frames (stopping at the first that takes over `max_frame_ms`) at `size` pixels and `speed` metres a second (taking a frame as a
/// sixtieth of a second), the world cached under `cache` when given, the gravity read held off
/// or beside it (`read`), and returns the trace as CSV with the summary in its last lines.
///
/// # Errors
/// When there is no GPU or the scene cannot be loaded.
pub fn flythrough(
    scene: &str,
    frames: usize,
    size: [u32; 2],
    speed: f64,
    cache: Option<std::path::PathBuf>,
    max_frame_ms: f64,
    read: ReadMode,
) -> Result<String, String> {
    flythrough_with_options(
        scene,
        frames,
        size,
        speed,
        cache,
        max_frame_ms,
        read,
        FlythroughOptions::default(),
    )
}

/// [`flythrough`] with explicit [`FlythroughOptions`] (`--drain`, `reset_prof_after_load`).
///
/// # Errors
/// As [`flythrough`].
#[allow(clippy::too_many_arguments)]
pub fn flythrough_with_options(
    scene: &str,
    frames: usize,
    size: [u32; 2],
    speed: f64,
    cache: Option<std::path::PathBuf>,
    max_frame_ms: f64,
    read: ReadMode,
    options: FlythroughOptions,
) -> Result<String, String> {
    let mut engine = Engine::new();
    let has_cache = cache.is_some();
    engine.set_world_cache(cache);
    if options.drain {
        engine.set_background_streaming(false);
    }
    // Held before the load schedules the read: the workers never start it. Nothing else of the
    // engine changes, so the frame's own work is the same either way.
    let effective_read = if options.drain { ReadMode::Off } else { read };
    engine.hold_workers(effective_read == ReadMode::Off);
    let spec = cav_sim::load(scene).map_err(|e| e.0)?;
    let world = spec.world.as_ref().ok_or_else(|| format!("{scene} has no world to fly over"))?;
    let built = cav_sim::world::World::new(world);
    let cells = built.cells(world);
    // The loop fits a kilometre; a smaller world's is scaled to its own half-width.
    let scale = built.extent().map_or(1.0, |e| {
        let half = 0.5 * (e.hi.x - e.lo.x).min(e.hi.y - e.lo.y);
        (half / 500.0).clamp(0.01, 1.0)
    });
    engine.apply(Command::load(spec)).map_err(|e| e.to_string())?;
    let gpu = Gpu::new()?;
    let renderer = Renderer::new(&gpu);
    renderer.set_background_meshing(!options.drain);
    let target = PaneTarget::new(&gpu, size);
    let wait = |gpu: &Gpu| {
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).map(|_| ()).map_err(|e| e.to_string())
    };
    // The start: everything the first camera and the towers want, made at once (a load).
    let place = |engine: &mut Engine, s: f64| -> Result<(), String> {
        let (target, yaw, pitch, distance) = path(s, scale);
        engine
            .apply_batch([
                Command::View(ViewCommand::Pan { pane: 0, target }),
                Command::View(ViewCommand::Orbit { pane: 0, yaw, pitch }),
                Command::View(ViewCommand::Zoom { pane: 0, distance }),
            ])
            .map_err(|e| e.to_string())
    };
    place(&mut engine, 0.0)?;
    let started = Instant::now();
    let whole = engine.settle_world(std::time::Duration::from_secs(600));
    if options.drain {
        let view0 = engine.frame(0)?;
        renderer.draw_complete(&gpu, &target, view0)?;
        wait(&gpu)?;
    }
    let load = started.elapsed().as_secs_f64();
    if options.reset_prof_after_load {
        cav_prof::reset();
    }
    if let Some(hook) = options.on_loaded {
        hook();
    }
    cav_prof::tag!("scene", scene);
    cav_prof::tag!("script", if options.drain { "flythrough --drain" } else { "flythrough" });
    let made = (engine.streaming().made, engine.streaming().cached);
    let mut out = String::from(
        "frame,ms,poll_ms,draw_ms,mesh_ms,meshed,made,chunks,bricks,pending,meshes,bricks_on_gpu,vertices,resident_mb,marched,encode_ms,gpu_cull_ms,gpu_bodies_ms,gpu_chunks_ms,gpu_bricks_ms,gpu_lines_ms,cpu_ms\n",
    );
    let mut times = Vec::with_capacity(frames);
    // The columns summarised at the end, by name: each frame's value.
    let mut columns: [(&str, Vec<f64>); 10] = [
        ("cpu_ms", vec![]),
        ("poll_ms", vec![]),
        ("mesh_ms", vec![]),
        ("encode_ms", vec![]),
        ("gpu_cull_ms", vec![]),
        ("gpu_bodies_ms", vec![]),
        ("gpu_chunks_ms", vec![]),
        ("gpu_bricks_ms", vec![]),
        ("gpu_lines_ms", vec![]),
        ("resident_mb", vec![]),
    ];
    let (mut meshed_before, mut made_before) = (0u64, made.0 + made.1);
    // What the renderer left out, by kind (the words before the colon), and in how many frames.
    let mut cuts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let (mut lod_tau_milli, mut max_tau_eff_milli, mut max_tau_app_milli, mut max_world_bytes) =
        (0u64, 0u64, 0u64, 0usize);
    for frame in 0..frames {
        let s = frame as f64 * speed / 60.0 / loop_length(scale);
        cav_prof::begin_frame();
        let frame_outcome: Result<(f64, f64, f64), String> = (|| {
            cav_prof::span!(L0, "frame", frame as u32);
            let began = Instant::now();
            let polled = {
                cav_prof::span!(L1, "frame.poll");
                place(&mut engine, s)?;
                if options.drain {
                    engine.settle_world(std::time::Duration::from_secs(600));
                } else {
                    engine.poll();
                }
                began.elapsed().as_secs_f64() * 1e3
            };
            let view = engine.frame(0)?;
            if options.drain {
                renderer.draw_complete(&gpu, &target, view)?;
            } else {
                renderer.draw(&gpu, &target, view)?;
            }
            let encoded = began.elapsed().as_secs_f64() * 1e3;
            let ms = {
                cav_prof::span!(L1, "frame.submit");
                wait(&gpu)?;
                began.elapsed().as_secs_f64() * 1e3
            };
            Ok((polled, encoded, ms))
        })();
        cav_prof::end_frame();
        let (polled, encoded, ms) = frame_outcome?;
        let g = gpu_columns(&renderer);
        let world = engine.frame(0)?.world.cloned().unwrap_or_default();
        let ([meshes, bricks_on_gpu, vertices], notes) = renderer.world_counts();
        let (meshed, mesh_ms) = renderer.world_meshing();
        let new_meshes = meshed - meshed_before;
        meshed_before = meshed;
        let streamed = engine.streaming().made + engine.streaming().cached;
        let new_made = streamed - made_before;
        made_before = streamed;
        for note in &notes {
            *cuts.entry(note.split(':').next().unwrap_or_default().to_owned()).or_default() += 1;
        }
        let (tau_m, tau_eff_m, tau_app_m, _) = engine.streaming().cut_tau_detail();
        lod_tau_milli = lod_tau_milli.max(tau_m);
        max_tau_eff_milli = max_tau_eff_milli.max(tau_eff_m);
        max_tau_app_milli = max_tau_app_milli.max(tau_app_m);
        max_world_bytes = max_world_bytes.max(engine.streaming().bytes() + renderer.world_gpu_bytes());
        let resident_mb = engine.streaming().bytes() as f64 / 1048576.0;
        let _ = writeln!(
            out,
            "{frame},{ms:.3},{polled:.3},{:.3},{mesh_ms:.3},{new_meshes},{new_made},{},{},{},{meshes},{bricks_on_gpu},{vertices},{resident_mb:.1},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{encoded:.3}",
            ms - polled,
            world.chunks.len(),
            world.bricks.len(),
            world.pending,
            renderer.world_marched(),
            encoded - polled,
            g[0],
            g[1],
            g[2],
            g[3],
            g[4]
        );
        for (column, value) in columns.iter_mut().zip([
            encoded,
            polled,
            mesh_ms,
            encoded - polled,
            g[0],
            g[1],
            g[2],
            g[3],
            g[4],
            resident_mb,
        ]) {
            column.1.push(value);
        }
        times.push(ms);
        // A frame this long would hold the owner's desktop (Windows stops answering a busy GPU
        // long before its 2 s reset): stop here, cleanly, and say so.
        if ms > max_frame_ms {
            let _ = writeln!(
                out,
                "# stopped at frame {frame}: {ms:.0} ms is over the {max_frame_ms} ms a frame may take"
            );
            break;
        }
    }
    let [mean, median, p99, worst] = summary(&times);
    let _ = writeln!(
        out,
        "# {scene}: about {cells:.2e} finest cells; the loop {:.0} m; {}x{} px at {speed} m/s; first view resident in {load:.2} s ({} made, {} from the cache{}); \
         {} frames of the {frames} asked: mean {mean:.1} ms ({:.0} fps), median {median:.1} ms, 99th percentile {p99:.1} ms, worst {worst:.1} ms",
        loop_length(scale),
        size[0],
        size[1],
        made.0,
        made.1,
        if whole { "" } else { ", NOT WHOLE in 600 s" },
        times.len(),
        1000.0 / mean
    );
    for (kind, count) in &cuts {
        let _ = writeln!(out, "# not drawn in {count} of {} frames: {kind}", times.len());
    }
    let _ = writeln!(
        out,
        "# lod: tau {:.3} px, max tau_eff {:.3} px, max tau_app_eff {:.3} px, max world bytes {}",
        lod_tau_milli as f64 / 1000.0,
        max_tau_eff_milli as f64 / 1000.0,
        max_tau_app_milli as f64 / 1000.0,
        max_world_bytes,
    );
    let _ = writeln!(
        out,
        "# the gravity read {}; columns over the trace, p50 and p99:",
        match effective_read {
            ReadMode::Off => "held off (the frame alone)",
            ReadMode::Beside => "beside the frame",
        }
    );
    for (name, values) in std::iter::once(("ms", &times)).chain(columns.iter().map(|(n, v)| (*n, v))) {
        if let Some([p50, p99]) = p50_p99(values) {
            let _ = writeln!(out, "#   {name:14} {p50:9.3} {p99:9.3}");
        }
    }
    if has_cache {
        let saved = engine.flush_world_cache();
        let _ = writeln!(
            out,
            "# region cache (off the frame): {} region(s) written, {} unchanged not rewritten ({} bytes)",
            saved.regions_written, saved.regions_skipped, saved.bytes_written
        );
    }
    Ok(out)
}

/// FNV-1a over the bits of the signal's three channels: two reads give the same number exactly
/// when they give the same bits.
#[must_use]
pub fn signal_hash(signal: &cav_sim::read::Signal) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in signal.lower.iter().chain(&signal.upper).chain(&signal.gradiometer) {
        for byte in value.to_bits().to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

/// How `cav bench read` reads: once fresh, then optionally again unchanged (`twice`) and after
/// moving the piece labelled `edit` 2 m along x.
pub struct ReadBench<'a> {
    pub scene: &'a str,
    pub twice: bool,
    pub edit: Option<&'a str>,
}

/// `cav bench read`: the world read as `cav run` reads it, in one engine: the scene loaded and
/// waited for until its signal (the whole contribution) and the playhead's reading are the
/// current scene's; each read's wall time and its signal's hash ([`signal_hash`]). `--twice`
/// loads the same scene again into the same engine and waits again (what a kept world would make
/// cheap); `--edit <label>` moves that piece (a box) 2 m along x, one edit as the console's `set`
/// makes it, and waits again. Threads are the read's (`CAV_THREADS`, [`cav_sim::read::threads`]).
///
/// # Errors
/// When the scene does not load, the piece is not found or not a box, or a read is not whole
/// within an hour.
pub fn read(asked: &ReadBench) -> Result<String, String> {
    use cav_engine::Command;
    let patience = std::time::Duration::from_secs(3600);
    let spec = cav_sim::load(asked.scene).map_err(|e| e.0)?;
    // The edit is found before anything is read, so that a wrong label costs no read.
    let edit = asked.edit.map(|label| edit_of(&spec, label).map(|command| (label, command))).transpose()?;
    let mut engine = Engine::new();
    engine.set_patience(patience);
    let mut out = format!("# {}: the read on {} thread(s)\n", asked.scene, cav_sim::read::threads());
    let timed =
        |engine: &mut Engine, out: &mut String, what: &str, command: Command| -> Result<f64, String> {
            let started = Instant::now();
            engine.apply(command).map_err(|e| e.to_string())?;
            if !engine.settle(patience) {
                return Err(format!("{what}: not whole within {} s", patience.as_secs()));
            }
            let seconds = started.elapsed().as_secs_f64();
            let (_, signal) = engine.signal();
            let signal = signal.ok_or_else(|| format!("{what}: no signal"))?;
            let _ = writeln!(
                out,
                "{what:8} {seconds:9.3} s  signal {:016x}  settled {}  {} contribution(s) finished in all",
                signal_hash(signal),
                signal.settled,
                engine.contributions_finished()
            );
            Ok(seconds)
        };
    let first = timed(&mut engine, &mut out, "fresh", Command::load(spec.clone()))?;
    if asked.twice {
        let again = timed(&mut engine, &mut out, "again", Command::load(spec.clone()))?;
        let _ = writeln!(out, "# again / fresh = {:.3}", again / first);
    }
    if let Some((label, command)) = edit {
        let edited = timed(&mut engine, &mut out, "edited", command)?;
        let _ = writeln!(out, "# edited / fresh = {:.3} (`{label}` moved 2 m along x)", edited / first);
    }
    Ok(out)
}

/// The edit `cav bench read --edit` makes: the world piece labelled `label`, a box, moved 2 m
/// along x, as the console's `set` of its centre.
fn edit_of(spec: &cav_sim::SceneSpec, label: &str) -> Result<cav_engine::Command, String> {
    let pieces = &spec.world.as_ref().ok_or_else(|| format!("`{}` has no world", spec.name))?.pieces;
    let at = pieces
        .iter()
        .position(|p| p.label == label)
        .ok_or_else(|| format!("no world piece is labelled `{label}`"))?;
    let cav_sim::world::PieceKind::Box { centre, .. } = &pieces[at].kind else {
        return Err(format!("`{label}` is not a box; only a box is moved"));
    };
    let moved = serde_json::json!([centre[0] + 2.0, centre[1], centre[2]]);
    Ok(cav_engine::Command::set(&format!("world.pieces[{at}].kind.Box.centre"), moved))
}

/// `cav bench tower`: one tower's read of the world as the forward model makes it (`read_world`'s
/// aim: its bubble, the read's work share, the local expansion's share of τ), at `tolerance`
/// radians and readout 0: the octree's build, the walk into the chunks' trees (the chunks made
/// included), the read, the leaves read one by one, and whether the walk and the quadrature
/// settled. The columns of `docs/slices/S5.md` §7.9's table (`town_s_walk_measured`).
///
/// # Errors
/// When the scene does not load, has no world, has no tower `tower` (from 1), or the read is
/// refused.
pub fn tower(scene: &str, tower: usize, tolerance: f64) -> Result<String, String> {
    Ok(tower_text(scene, tower, tolerance, &tower_read(scene, tower, tolerance)?))
}

/// The lines [`tower`] prints for a measured [`TowerRead`].
#[must_use]
pub fn tower_text(scene: &str, tower: usize, tolerance: f64, t: &TowerRead) -> String {
    format!(
        "# {scene} tower {tower} at {tolerance:.0e} rad on {} thread(s)\n\
         octree {:.3} s; walk and chunks made {:.3} s (the walk alone {:.3} s); read {:.3} s; {} chunks opened; \
         {} leaves read; walk settled {}; read settled {} ({} nodes); ledger {:.2e}, estimate {:.2e}\n",
        cav_sim::read::threads(),
        t.octree_s,
        t.walk_s,
        t.walk_alone_s,
        t.read_s,
        t.opened,
        t.leaves,
        t.walk_settled,
        t.read_settled,
        t.nodes,
        t.ledger,
        t.estimate,
    )
}

/// CPU seconds this process has used, where the operating system tells (Linux), else `None`.
#[cfg(feature = "prof")]
fn process_cpu_seconds() -> Option<f64> {
    crate::profile::load::process_cpu_seconds()
}

/// Without the profiler's module there is no reader of the CPU time.
#[cfg(not(feature = "prof"))]
fn process_cpu_seconds() -> Option<f64> {
    None
}

/// What [`tower_read`] measured.
#[derive(Clone, Copy, Debug)]
pub struct TowerRead {
    /// The octree's build, seconds.
    pub octree_s: f64,
    /// The walk, chunks made included, seconds.
    pub walk_s: f64,
    /// The walk again over the chunks made, seconds.
    pub walk_alone_s: f64,
    /// The read of the cut (`read_tower`), seconds: what `read.tower` spans.
    pub read_s: f64,
    /// Chunks the walk opened.
    pub opened: usize,
    /// Leaves read.
    pub leaves: u64,
    /// Whether the walk settled.
    pub walk_settled: bool,
    /// Whether the read settled.
    pub read_settled: bool,
    /// Nodes the read's audit visited.
    pub nodes: u64,
    /// The ledger's bound, radians.
    pub ledger: f64,
    /// The audited estimate, radians.
    pub estimate: f64,
    /// CPU seconds the whole process used during the read (user plus system, every thread), where
    /// the operating system says so (Linux): the work, as against `read_s`, the wall.
    pub read_cpu_s: Option<f64>,
}

/// [`tower`]'s measurement as numbers: see there.
///
/// # Errors
/// As [`tower`].
pub fn tower_read(scene: &str, tower: usize, tolerance: f64) -> Result<TowerRead, String> {
    use cav_core::Vec3;
    use cav_sim::world::{self, local, octree::Octree, walk};
    let spec = cav_sim::load(scene).map_err(|e| e.0)?;
    let world_spec = spec.world.as_ref().ok_or_else(|| format!("{scene} has no world to read"))?;
    let n = tower.checked_sub(1).filter(|n| *n < spec.array.towers.len()).ok_or_else(|| {
        format!("{scene} has towers 1 to {}; there is no tower {tower}", spec.array.towers.len())
    })?;
    let w = world::World::new(world_spec);
    let started = Instant::now();
    let octree = Octree::build(&w, &|| false)?.ok_or("cancelled")?;
    let built = started.elapsed().as_secs_f64();
    let readers = cav_sim::read::Readers::new(&spec);
    let reader = readers.of(n);
    let share = world::work_share(&spec);
    let base = Vec3::from_array(spec.array.towers[n].position);
    let aim = walk::Aim {
        base,
        height: spec.array.instrument_of(n).tower_height,
        per: world::radians_per_kg_m(reader, base, 0.0),
        tolerance: (1.0 - local::LOCAL_SHARE) * tolerance,
        bubble: world_spec.read.radius,
        max_work: world::max_work(reader, share),
        max_nodes: walk::MAX_CUT_NODES,
        rule: walk::Rule::Multipole,
    };
    let started = Instant::now();
    let mut trees = Vec::new();
    let cut = walk::walk_into(&octree, &aim, &w, &mut trees, &|| false)?.ok_or("cancelled")?;
    let walked = started.elapsed().as_secs_f64();
    let (opened, leaves, cut_settled) = (cut.opened.len(), cut.leaves, cut.settled);
    // The walk alone, its chunks' trees made (what the walk's own order and layout can buy).
    let started = Instant::now();
    let again = walk::walk_with(&octree, &aim, &trees);
    let walk_alone = started.elapsed().as_secs_f64();
    debug_assert_eq!(again.leaves, cut.leaves);
    let cpu_before = process_cpu_seconds();
    let started = Instant::now();
    let read = world::read_tower(&octree, &trees, reader, &aim, 0.0, tolerance, cut, share)?;
    let reading = started.elapsed().as_secs_f64();
    let read_cpu_s = cpu_before.zip(process_cpu_seconds()).map(|(a, b)| b - a);
    Ok(TowerRead {
        octree_s: built,
        walk_s: walked,
        walk_alone_s: walk_alone,
        read_s: reading,
        opened,
        leaves,
        walk_settled: cut_settled,
        read_settled: read.audited.settled,
        nodes: read.audited.nodes as u64,
        ledger: read.ledger[0] + read.ledger[1],
        estimate: read.audited.estimate.unwrap_or(0.0),
        read_cpu_s,
    })
}

/// The tolerances `cav bench lod-radii` measures at, radians: the stored table's
/// (`cav_sim::world::rings::RINGS`).
pub const RADII_TOLERANCES: [f64; 3] = [1e-2, 1e-4, 1e-6];

/// `cav bench lod-radii --scene <s>` (`docs/slices/S5.md` §2 "Measured radii", §7.11): the world's
/// octree and every chunk's tree; at each of the scene's towers and at eight points round the
/// world's middle (a quarter and a half of its half-width out, on the first tower's height), the
/// ledger walk at each tolerance, and each level's nearest acceptance in its own sides, the least
/// over the positions; then the rings at those radii and at the stored table's (when it has the
/// tolerance), each with its worst error against the leaf-exact read of what it accepts (through
/// Gauss order 3 on 0.5 s panels, as W2) and its leaves read beside the ledger walk's. A text
/// table; times are the machine's.
///
/// # Errors
/// When the scene does not load, has no world or no tower, or its octree is refused.
pub fn lod_radii(scene: &str) -> Result<String, String> {
    use cav_core::forward::{Instrument, Quadrature, Reader};
    use cav_sim::world::{octree::Octree, rings, walk};
    let spec = cav_sim::load(scene).map_err(|e| e.0)?;
    let world_spec = spec.world.as_ref().ok_or_else(|| format!("{scene} has no world to read"))?;
    let first = spec.array.towers.first().ok_or_else(|| format!("{scene} has no tower"))?;
    let world = cav_sim::world::World::new(world_spec);
    let started = Instant::now();
    let octree = Octree::build(&world, &|| false)?.ok_or("cancelled")?;
    let keys: Vec<_> = octree.level(0).map(|id| octree.chunk(id).expect("a chunk")).collect();
    let trees = cav_sim::world::open(&world, &keys, &|| false)?.ok_or("cancelled")?;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# {scene}: octree {:?} nodes per level, every chunk's tree made in {:.1} s",
        octree.per_level(),
        started.elapsed().as_secs_f64()
    );
    let mut bases: Vec<cav_core::Vec3> =
        spec.array.towers.iter().map(|t| cav_core::Vec3::from_array(t.position)).collect();
    if let Some(extent) = world.extent() {
        let (middle, half) =
            (extent.centre(), 0.5 * (extent.hi.x - extent.lo.x).min(extent.hi.y - extent.lo.y));
        for k in 0..8 {
            let (r, angle) =
                (if k % 2 == 0 { 0.25 } else { 0.5 } * half, f64::from(k) * std::f64::consts::FRAC_PI_4);
            bases.push(cav_core::Vec3::new(
                middle.x + r * angle.cos(),
                middle.y + r * angle.sin(),
                first.position[2],
            ));
        }
    }
    let readers = cav_sim::read::Readers::new(&spec);
    let coarse = Reader::new(Instrument {
        quadrature: Quadrature::Gauss { order: 3, panel: 0.5 },
        ..*readers.of(0).instrument()
    });
    let height = spec.array.instrument_of(0).tower_height;
    let aims: Vec<walk::Aim> = bases
        .iter()
        .map(|&base| walk::Aim {
            base,
            height,
            per: cav_sim::world::radians_per_kg_m(&coarse, base, 0.0),
            tolerance: 1.0,
            bubble: 0.0,
            max_work: u64::MAX,
            max_nodes: walk::MAX_CUT_NODES,
            rule: walk::Rule::Multipole,
        })
        .collect();
    let _ = writeln!(
        out,
        "# {} positions; radii in each level's own sides, levels -4 (blocks of 2 cells) up",
        aims.len()
    );
    for tolerance in RADII_TOLERANCES {
        let radii = rings::measured(&octree, &trees, &aims, tolerance);
        let shown: Vec<String> = (0..rings::LEVELS)
            .filter(|&i| radii.sides[i].is_finite())
            .map(|i| format!("{}: {:.1}", i as i64 + i64::from(rings::LOWEST), radii.sides[i]))
            .collect();
        let _ = writeln!(out, "{tolerance:.0e} radii  {}", shown.join(", "));
        let stored = rings::RINGS.iter().find(|r| r.tolerance == tolerance);
        for (name, table) in [("measured", Some(&radii)), ("stored", stored)] {
            let Some(table) = table else { continue };
            let (mut error, mut ledger, mut leaves, mut walked) = (0f64, 0f64, 0u64, 0u64);
            for aim in &aims {
                let cut = rings::rings_with(&octree, aim, &trees, table);
                error = error.max(rings::cut_error(&octree, &trees, &cut, &coarse, aim.base));
                ledger = ledger.max(cut.ledger);
                leaves = leaves.max(cut.leaves);
                walked =
                    walked.max(walk::walk_with(&octree, &walk::Aim { tolerance, ..*aim }, &trees).leaves);
            }
            let _ = writeln!(
                out,
                "{tolerance:.0e} rings at the {name} radii: worst error {error:.2e} rad ({:.3} of τ), ledger {ledger:.2e}, \
                 leaves {leaves} (the ledger walk's {walked}), the most at any position",
                error / tolerance
            );
        }
    }
    let _ = writeln!(out, "# {:.1} s in all", started.elapsed().as_secs_f64());
    Ok(out)
}

/// `cav bench live --bodies N [--seconds S]` (S29 row T2): `N` live bodies on RK4 at the default
/// step 2⁻⁸ s for `S` seconds (an hour by default), with step doubling as the ledger takes it
/// (the coarse run and the run at half the step), on one thread, nothing recorded. One body is
/// a mass on a damped spring with drag and a periodic force; with more, each is joined to its
/// neighbours by springs (both listing each other), a chain of `N` bodies.
///
/// # Errors
/// A count that is not 1 to 256, or a duration that is not a number of seconds.
pub fn live(bodies: usize, seconds: f64) -> Result<String, String> {
    use cav_sim::live::integrate::{Group, Member};
    use cav_sim::live::{Drag, Force, Law, Live, LiveState, Spring, SpringEnd, TimeFunction};
    if !(1..=cav_sim::live::MAX_LIVE_BODIES).contains(&bodies) {
        return Err(format!("--bodies {bodies}: from 1 to {}", cav_sim::live::MAX_LIVE_BODIES));
    }
    if !(seconds.is_finite() && seconds > 0.0) {
        return Err(format!("--seconds {seconds}: more than 0"));
    }
    let h = cav_sim::live::STEP_DEFAULT;
    let spring = |to: SpringEnd| Spring { to, stiffness: 40.0, rest: 0.5, damping: 0.4 };
    let members: Vec<Member> = (0..bodies)
        .map(|n| {
            let mut springs = vec![spring(SpringEnd::Point { position: [0.0, 0.0, 6.0] })];
            for neighbour in [n.checked_sub(1), (n + 1 < bodies).then_some(n + 1)].into_iter().flatten() {
                springs.push(spring(SpringEnd::Body { body: neighbour }));
            }
            let live = Live {
                at: cav_core::time::Time::ZERO,
                state: LiveState {
                    velocity: [0.0, 0.1, 0.0],
                    ..LiveState::at_rest([0.5 * n as f64, 0.0, 5.0])
                },
                law: Law {
                    drag: Some(Drag::Quadratic { c: 0.01 }),
                    springs,
                    forces: vec![Force {
                        vector: [0.1, 0.0, 0.0],
                        law: TimeFunction::Periodic { frequency: 0.3, phase: 0.0 },
                    }],
                    ..Law::default()
                },
                step: h,
            };
            Member::new(&live, 1.0, &|body| (body < bodies).then_some(body))
        })
        .collect();
    let (mut coarse, mut fine) = (Group::new(members.clone(), 9.81), Group::new(members, 9.81));
    let steps = (seconds / h).round() as u64;
    let start = Instant::now();
    for _ in 0..steps {
        coarse.step(h);
        fine.step(0.5 * h);
        fine.step(0.5 * h);
    }
    let wall = start.elapsed().as_secs_f64();
    let sum: f64 = coarse.x.iter().map(|x| x[0] + x[1] + x[2]).sum();
    let mut out = String::new();
    writeln!(
        out,
        "live bench: {bodies} body(ies), {seconds} s at {h} s = {steps} steps, with step doubling, one thread"
    )
    .unwrap();
    writeln!(
        out,
        "wall {wall:.3} s ({:.0} ns a step of the system, {:.0} ns a body-step); checksum {sum:.12e}",
        1e9 * wall / steps as f64,
        1e9 * wall / (steps as f64 * bodies as f64)
    )
    .unwrap();
    Ok(out)
}

/// The five walker distances of B4's study (`docs/slices/S11.md` §3 row B4, `gradar-inference.md` §8), metres.
pub const CRB_DISTANCES: [f64; 5] = [8.0, 15.0, 30.0, 45.0, 60.0];

/// What `cav bench crb` runs (`docs/slices/S11.md` §3 row T6).
pub struct CrbBench {
    /// Noise draws per row (500 in B4/T6).
    pub draws: usize,
    /// Instrument presets (`aion10`, `aice`).
    pub presets: Vec<cav_infer::report::Preset>,
    /// Closest-approach distances `y0`, metres.
    pub distances: Vec<f64>,
    /// Worker threads for the template bank and draws.
    pub threads: usize,
    /// Optional bank decimation factor (1 = the full bank; > 1 = `BankSpec::coarser`).
    pub coarse: usize,
}

/// Parses `--preset` for `cav bench crb`: `both` (default), `aion10` or `aice`.
pub fn parse_crb_presets(given: Option<&str>) -> Result<Vec<cav_infer::report::Preset>, String> {
    use cav_infer::report::Preset;
    match given {
        None | Some("both") => Ok(vec![Preset::Aion10, Preset::Aice]),
        Some("aion10") => Ok(vec![Preset::Aion10]),
        Some("aice") => Ok(vec![Preset::Aice]),
        Some(other) => Err(format!("--preset {other}: aion10, aice or both")),
    }
}

/// Parses `--y0` for `cav bench crb`: comma-separated positive distances in metres.
pub fn parse_crb_distances(given: Option<&str>) -> Result<Vec<f64>, String> {
    let Some(text) = given else {
        return Ok(CRB_DISTANCES.to_vec());
    };
    let values: Option<Vec<f64>> = text
        .split(',')
        .map(|part| part.trim().parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0 && *v <= 10_000.0))
        .collect();
    values.filter(|v| !v.is_empty()).ok_or_else(|| {
        format!("--y0 {text}: positive distances in metres (up to 10000), separated by commas")
    })
}

/// `cav bench crb`: B4's Cramér–Rao bound and matched-filter + Gauss–Newton study over the asked
/// presets and distances (`docs/slices/S11.md` §3 row T6, §5). Prints the Markdown CRB table
/// followed by `#` timing and share lines (bank, Fisher + `|log r|`, matched filter +
/// Gauss–Newton, templates/s, reads/window, reads/draw and the `σ/2` control ratios).
///
/// # Errors
/// When any study scene or bank cannot be read.
pub fn crb(asked: &CrbBench) -> Result<String, String> {
    let started = Instant::now();
    let mut rows = Vec::with_capacity(asked.presets.len() * asked.distances.len());
    for &preset in &asked.presets {
        for &y0 in &asked.distances {
            let mut study = cav_infer::report::Study::walker(preset, y0);
            study.draws = asked.draws;
            study.threads = asked.threads;
            if asked.coarse > 1 {
                study.bank = Some(study.default_bank().coarser(asked.coarse));
            }
            rows.push(study.run().map_err(|e| e.to_string())?);
        }
    }
    let wall = started.elapsed().as_secs_f64();
    let mut out = cav_infer::report::markdown(&rows);
    let bank_s: f64 = rows.iter().map(|r| r.seconds.bank).sum();
    let fisher_s: f64 = rows.iter().map(|r| r.seconds.fisher).sum();
    let fit_s: f64 = rows.iter().map(|r| r.seconds.fit).sum();
    let accounted = (bank_s + fisher_s + fit_s).max(1e-12);
    let templates_total: usize = rows.iter().map(|r| r.templates).sum();
    let templates_per_s = templates_total as f64 / bank_s.max(1e-9);
    // Fisher takes 2(P - 1) + 1 reads and |log r| takes another 2(P - 1) + 1 + 1 + 2P reads.
    // Wait: in Study::run, jacobian is 2(P - 1) + 1 reads, log_r_max does jacobian + phase + 2P
    // reads = 4P reads; together 6P - 1 reads (29 at P = 5; 9 for Fisher alone).
    let p = rows.first().map_or(5, |r| r.parameters.len());
    let fisher_only_reads = 2 * p.saturating_sub(1) + 1;
    let fisher_and_logr_reads = fisher_only_reads + (2 * p.saturating_sub(1) + 1 + 1 + 2 * p);
    let total_draws: usize = rows.iter().map(|r| r.draws).sum();
    let mean_reads_per_draw = if total_draws > 0 {
        rows.iter().map(|r| r.reads_per_draw * r.draws as f64).sum::<f64>() / total_draws as f64
    } else {
        0.0
    };
    let _ = writeln!(
        out,
        "# crb: {} draw(s) a row on {} thread(s), {} row(s) in {wall:.2} s",
        asked.draws,
        asked.threads,
        rows.len()
    );
    let _ = writeln!(
        out,
        "# shares: bank {bank_s:.2} s ({:.1}%, {templates_per_s:.0} templates/s), Fisher+|log r| {fisher_s:.3} s ({:.1}%, {fisher_only_reads} Fisher reads/window, {fisher_and_logr_reads} with |log r|), MF+Gauss-Newton {fit_s:.2} s ({:.1}%, {mean_reads_per_draw:.1} reads/draw)",
        100.0 * bank_s / accounted,
        100.0 * fisher_s / accounted,
        100.0 * fit_s / accounted,
    );
    for r in &rows {
        let gate = if cav_infer::report::gated(r) { "gated" } else { "reported" };
        let half: Vec<String> = r.ratio_half_sigma().into_iter().map(|x| format!("{x:.2}")).collect();
        let _ = writeln!(
            out,
            "#   {:6} y0={:>2.0} m  SNR {:>6.0}  |log r| {:>8.2e}  {gate:8}  bank {:.2}s ({} tpl)  fisher {:.3}s  fit {:.2}s  conv {}/{}  box {}  reads/draw {:.1}  sigma/2 [{}]",
            r.preset.name(),
            r.y0,
            r.snr,
            r.log_r,
            r.seconds.bank,
            r.templates,
            r.seconds.fisher,
            r.seconds.fit,
            r.converged,
            r.draws,
            r.on_the_box,
            r.reads_per_draw,
            half.join(", ")
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flythrough_path_loops_and_looks_ahead() {
        let (start, ..) = path(0.0, 1.0);
        let (end, ..) = path(1.0, 1.0);
        assert!((start[0] - end[0]).abs() < 1e-6 && (start[1] - end[1]).abs() < 1e-6);
        // It starts by the array and goes out over the town, within the kilometre.
        assert!(start[0].abs() < 30.0 && start[1].abs() < 30.0);
        let (far, ..) = path(0.5, 1.0);
        assert!(far[0] < -400.0 && far[0] > -500.0);
        for i in 0..100 {
            let (t, yaw, pitch, distance) = path(f64::from(i) / 100.0, 1.0);
            assert!(t[0].abs() <= 500.0 && t[1].abs() <= 500.0, "{t:?}");
            assert!(pitch > 0.0 && distance > 0.0 && yaw.is_finite());
            // The camera is behind the target: the next target is ahead, away from the eye.
            let (next, ..) = path(f64::from(i) / 100.0 + 0.001, 1.0);
            let eye = [t[0] + yaw.to_radians().cos(), t[1] + yaw.to_radians().sin()];
            let ahead = (next[0] - t[0]) * (t[0] - eye[0]) + (next[1] - t[1]) * (t[1] - eye[1]);
            assert!(ahead > 0.0, "at {i} the camera looks back");
        }
        // Scaled for town's 200 m: within ±100 m, and its length scales with it.
        for i in 0..100 {
            let (t, ..) = path(f64::from(i) / 100.0, 0.2);
            assert!(t[0].abs() <= 100.0 && t[1].abs() <= 100.0, "{t:?}");
        }
        assert!((loop_length(0.2) - 0.2 * loop_length(1.0)).abs() < 1e-9);
        assert_eq!(summary(&[1.0, 2.0, 3.0, 10.0]), [4.0, 3.0, 10.0, 10.0]);
        // NaN (a GPU column with no timing) is left out of the percentiles; none at all is None.
        assert_eq!(p50_p99(&[f64::NAN, 1.0, 2.0, 3.0]), Some([2.0, 3.0]));
        assert_eq!(p50_p99(&[f64::NAN]), None);
    }

    #[test]
    fn the_read_bench_s_edit_moves_the_named_box_two_metres() {
        let spec = cav_sim::load("town").unwrap();
        let command = edit_of(&spec, "building 3").unwrap();
        let mut engine = Engine::new();
        engine.hold_workers(true);
        engine.apply(cav_engine::Command::load(spec.clone())).unwrap();
        engine.apply(command).unwrap();
        let at = spec.world.as_ref().unwrap().pieces.iter().position(|p| p.label == "building 3").unwrap();
        let centre = |s: &cav_sim::SceneSpec| match &s.world.as_ref().unwrap().pieces[at].kind {
            cav_sim::world::PieceKind::Box { centre, .. } => *centre,
            _ => unreachable!("a box"),
        };
        let (before, after) = (centre(&spec), centre(engine.spec()));
        assert_eq!([after[0] - before[0], after[1] - before[1], after[2] - before[2]], [2.0, 0.0, 0.0]);
        // Control: a label that is not there, and a piece that is not a box, are refused.
        assert!(edit_of(&spec, "building 99").unwrap_err().contains("no world piece"));
        assert!(edit_of(&spec, "ground").unwrap_err().contains("not a box"));
    }

    #[test]
    fn the_tower_bench_names_the_towers_there_are() {
        let why = tower("town", 9, 1e-2).unwrap_err();
        assert!(why.contains("towers 1 to 5"), "{why}");
        assert!(tower("town", 0, 1e-2).is_err());
    }

    #[test]
    fn crb_bench_options_parse_and_refuse_bad_values() {
        use cav_infer::report::Preset;
        assert_eq!(parse_crb_presets(None).unwrap(), [Preset::Aion10, Preset::Aice]);
        assert_eq!(parse_crb_presets(Some("both")).unwrap(), [Preset::Aion10, Preset::Aice]);
        assert_eq!(parse_crb_presets(Some("aion10")).unwrap(), [Preset::Aion10]);
        assert_eq!(parse_crb_presets(Some("aice")).unwrap(), [Preset::Aice]);
        assert_eq!(parse_crb_distances(None).unwrap(), CRB_DISTANCES);
        assert_eq!(parse_crb_distances(Some("8, 15")).unwrap(), [8.0, 15.0]);
        // Controls: unknown presets and non-positive or malformed distances are refused.
        assert!(parse_crb_presets(Some("ligo")).unwrap_err().contains("aion10, aice or both"));
        for bad in ["", "0", "-5", "8,nan", "20000", "abc"] {
            assert!(parse_crb_distances(Some(bad)).is_err(), "{bad} was accepted");
        }
    }
}
