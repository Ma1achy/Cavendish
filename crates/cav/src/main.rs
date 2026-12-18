//! `cav`: Cavendish without a window. Every subcommand drives the same engine API as the app.

mod args;
mod audio_cli;
mod bench;
mod debug_cli;
mod doctor;
mod mcp;
#[cfg(all(test, feature = "prof"))]
mod prof_tests;
#[cfg(feature = "prof")]
mod profile;
mod session;

use std::process::ExitCode;

// The counting allocator (`prof-alloc`), the viewer's memory view (`tracy`), both, or neither.
#[cfg(feature = "prof-alloc")]
#[global_allocator]
static ALLOCATOR: cav_prof::live::Allocator<cav_prof_alloc::Counting> =
    cav_prof::live::allocator(cav_prof_alloc::Counting);
#[cfg(all(feature = "tracy", not(feature = "prof-alloc")))]
#[global_allocator]
static ALLOCATOR: cav_prof::live::Allocator<std::alloc::System> =
    cav_prof::live::allocator(std::alloc::System);

use args::Args;
use session::Session;

const USAGE: &str = "\
cav <command>

  doctor                         the GPU adapters, the device, and a render self-test
  render <scene> --out <file.png> [--view iso|top|bottom|north|south|east|west]
         [--proj persp|ortho] [--style shaded|flat|xray|wireframe|paper]
         [--size 1280x720] [--tod sunrise|midday|sunset|dusk|night]
         [--sun-alt <deg>] [--sun-az <deg>] [--exec \"<commands>\"]
                                 draw a scene to a PNG, with no window
  audio render <scene> --out <file.wav> [--duration <s>] [--from <time>]
         [--temperature <C>] [--humidity <%>] [--pressure <kPa>]
         [--panning woodworth|equal-power|hrtf|hrtf-nearest]
         [--hrtf <file.cavhrtf>] [--threads <n>] [--exec \"<commands>\"]
                                 render R1 direct sound to a deterministic 24-bit stereo WAV,
                                 with no window or audio device (`cav audio --help`)
  bench flythrough [--scene stress-1e10] [--frames 600] [--size 1280x720] [--speed 15] [--cache <dir>]
                   [--out <trace.csv>] [--max-frame-ms 250] [--read off|beside] [--drain]
                                 fly a scripted camera over a world (stress-1e10, or e.g. town, the loop
                                 scaled to it) offscreen and print (or write) the frame-time trace and
                                 each column's p50 and p99; --read off holds the gravity read off, so
                                 the frame is measured alone (beside it by default); CAV_GPU_TIMING=1
                                 times the GPU's passes
  bench read [--scene town] [--twice] [--edit <piece label>] [--threads 1,8]
                                 read the world as `cav run` does (the signal and the playhead's
                                 reading): the wall time and the signal's hash; --twice loads it again
                                 in the same engine, --edit moves that piece 2 m and reads again;
                                 --threads runs it once a count (CAV_THREADS), each in its own process
  bench tower [--scene town] [--tower 1] [--tolerance 1e-2]
                                 one tower's world read: the octree's, the walk's and the read's times,
                                 the chunks opened, the leaves read one by one, and whether it settled
  bench schedule [--years 30]   a tower's shot clock over that many years at a 2 s cycle: the count and
                                 last shot, a seek and a window, timed for each kind of schedule (T5)
  bench live [--bodies 1,100] [--seconds 3600]
                                 RK4 live integration with step doubling on one thread (T2)
  bench lod-radii [--scene town]  measure each octree level's nearest acceptance by the ledger walk at
                                 1e-2, 1e-4, 1e-6 rad, and check the rings tier at those radii and the
                                 stored ones against the leaf-exact read
  bench crb [--draws 500] [--preset aion10|aice|both] [--y0 8,15,30,45,60] [--threads <n>]
            [--coarse <n>] [--out <table.md>]
                                 B4's Cramér–Rao bound and matched-filter + Gauss–Newton study on the
                                 walker family: prints the Markdown CRB table and the time shares
                                 (bank, Fisher + |log r|, Gauss–Newton)
  profile run <scene> --script flythrough|read|bake|exec:<file> [--frames 600] [--drain] [--tower n]
          [--tolerance t] [--threads n] [--detail] [--budget-ms ms] [--budget-s s] [--out dir]
                                 run a script under the profiler: a Perfetto trace, summary.json
                                 (cav-profile/1) and a 40-line summary.txt, a hot-spot report and a
                                 one-line verdict last (exit 0 ran, 2 an enforced budget exceeded)
  profile show <summary.json> [--top 8] [--json] [--span <name>]
                                 a summary as text or JSON, or one span in full
  profile schema                 the JSON Schema of cav-profile/1
  profile compare --a <cav> --b <cav> [--pairs 12] [--resolution 5%] -- <the run's arguments>
                                 alternate two builds over pairs of one run and judge them by one
                                 noise-aware rule (exit 0 nothing to stop for, 2 slower, 4 inconclusive)
  profile diff <a> <b>           the same rule over runs already made
  profile calibrate [--pairs 10] this machine's noise floor, load and canary, stored for compare
                                 (all three: `cav profile` lists their options)
  scenes                         list the built-in scene library
  schema [path]                  print the JSON Schema of the scene spec, or of the field at a path
  get <scene> [path]             print a scene, or the value at a path of it, as JSON
  ls <scene> [path]              list what is inside a path: each field's value, unit, kind and range
  set <scene> <path> <value> [--out <file.ron>]
                                 set the value at a path (JSON, or a bare word for text) and save the
                                 scene: over the file it came from, or to --out (needed for a library scene)
  spawn <scene> \"<starter> at x y z [v vx vy vz] [spin wx wy wz]\" [--time <s>] [--out <file.ron>]
                                 throw a live body at --time (0 by default) and save the scene
  exec \"<commands>\"              run console commands (separated by `;`) and print what each answers;
                                 `cav exec help` lists them
  run <scene> --out <dir> [--preset aion10|aice|file.ron] [--exec \"<commands>\"] [--patience <seconds>]
      [--from <time>] [--to <time>]
                                 compute the scene's signal and write its bundle: .npy arrays, each tower's
                                 readout times, the numerics and the error estimate (see the manifest).
                                 --from and --to read a window of a long run: the shots launched from <from>
                                 up to <to>, numbered as the whole run numbers them (`first_shot` in the
                                 manifest, which is the record of the window: a journal does not hold
                                 it); a time is seconds, or a number and s, h, d or y (365.25 days):
                                 `--from 29y --to 29y12h`
  figure <scene> <signal|periodogram|cadence|flight|view|paper> --out <file.svg|.pdf|.png>
         [--preset paper-column|paper-full|slide|poster|screen] [--tower <n>]
         [--channel gradiometer|lower|upper] [--span <from>,<to>] [--size <W>x<H>] [--dpi <n>]
         [--section <x|y>,<m>] [--no-title] [--exec \"<commands>\"] [--patience <seconds>]
                                 write a figure in a preset's style and size (size in mm; dpi for a PNG),
                                 with its data (.csv or .npy) and a .json of axes, units and provenance;
                                 --no-title leaves the title out; paper is a technical drawing of
                                 the scene, a plan or (--section) a vertical cut at x or y = m metres
  replay <journal.json> [--out <dir>] [--patience <seconds>]
                                 run a saved session again (`journal save <file>` writes one); what it
                                 exported is written inside --out (a relative path with its folders, any
                                 other under its file name), or not at all; an export waits for its signal,
                                 an hour unless --patience says otherwise; nothing else is waited for
  debug <list|dump|show|profile> the debug views and counter sets, and a one-shot profile (`cav debug --help`)
  mcp                            serve the engine to an agent: an MCP server on stdin and stdout
  licences                       the licences of what is built into the binaries (the two fonts and the SADIE II HRTF)
  fonts --out <dir>              write the two faces built into the binaries and their licence, for
                                 redrawing a figure in them (python: redraw(figure, out, fonts = dir))
  help                          this text

<scene> is a library name (see `cav scenes`) or the path of a .ron file.
";

fn main() -> ExitCode {
    cav_prof::live::init_from_env();
    cav_prof::register_thread("main");
    let raw: Vec<String> = std::env::args().skip(1).collect();
    match run(&raw) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("cav: {why}");
            ExitCode::FAILURE
        }
    }
}

fn run(raw: &[String]) -> Result<(), String> {
    let Some((command, rest)) = raw.split_first() else {
        print!("{USAGE}");
        return Ok(());
    };
    match command.as_str() {
        "help" | "--help" | "-h" => {
            print!("{USAGE}");
            Ok(())
        }
        "doctor" => {
            cav_prof::span!(L1, "cli.doctor");
            Args::parse(rest, &[])?.finish(0)?;
            doctor::run()
        }
        "scenes" => {
            Args::parse(rest, &[])?.finish(0)?;
            println!("{}", Session::new().engine.run_line("scenes")?);
            Ok(())
        }
        "schema" => {
            let words = Args::parse(rest, &[])?.finish_up_to(1)?;
            let query = cav_engine::Query::Schema(words.first().cloned());
            println!("{}", cav_engine::render(&Session::new().engine.query(&query)?));
            Ok(())
        }
        "get" | "ls" => {
            let words = Args::parse(rest, &[])?.finish_up_to(2)?;
            let Some(scene) = words.first() else {
                return Err(format!("`cav {command}` needs a scene: a library name or a .ron file"));
            };
            let mut session = Session::new();
            session.load(scene)?;
            let path = words.get(1).cloned();
            let query =
                if command == "get" { cav_engine::Query::Spec(path) } else { cav_engine::Query::Ls(path) };
            println!("{}", cav_engine::render(&session.engine.query(&query)?));
            Ok(())
        }
        "set" => set(rest),
        "spawn" => spawn(rest),
        "replay" => {
            cav_prof::span!(L1, "cli.replay");
            replay(rest)
        }
        "run" => {
            cav_prof::span!(L1, "cli.run");
            run_scene(rest)
        }
        "figure" => {
            cav_prof::span!(L1, "cli.figure");
            figure(rest)
        }
        "exec" => {
            cav_prof::span!(L1, "cli.exec");
            let args = Args::parse(rest, &[])?;
            let [script]: [String; 1] = args.finish(1)?.try_into().map_err(|_| "exec takes one argument")?;
            let mut session = Session::new();
            // Print what ran before reporting a failure, so the output shows how far the script got.
            let mut failure = None;
            // The engine's own splitting: quotes keep a `;` together, a `#` line is a comment.
            for line in cav_engine::console::statements(&script) {
                // While `profile start` has a recording going, each line is a frame of it.
                match cav_debug::frame(|| session.engine.run_line(line)) {
                    Ok(answer) => println!("{answer}"),
                    Err(why) => {
                        failure = Some(format!("`{line}`: {why}"));
                        break;
                    }
                }
            }
            failure.map_or(Ok(()), Err)
        }
        "render" => {
            cav_prof::span!(L1, "cli.render");
            render(rest)
        }
        "audio" => audio_cli::run(rest, time_of),
        "bench" => {
            cav_prof::span!(L1, "cli.bench");
            bench(rest)
        }
        "profile" => profile_command(rest),
        "debug" => {
            cav_prof::span!(L1, "cli.debug");
            debug_cli::run(rest)
        }
        "mcp" => {
            Args::parse(rest, &[])?.finish(0)?;
            mcp::serve()
        }
        "licences" | "licenses" => {
            Args::parse(rest, &[])?.finish(0)?;
            println!(
                "{} (from the file in this repository) and Ubuntu Light (the copy egui carries) are built into \
                 cav and cav-app, unmodified, under the Ubuntu Font Licence 1.0. A figure written as SVG or \
                 PDF holds its text as outlines of their glyphs: a document created using the fonts, which \
                 the licence's clause 4 leaves under no obligation.\n",
                cav_plot::fonts::MONO_FONT_NAME
            );
            println!("{}", cav_plot::fonts::MONO_FONT_LICENCE);
            println!(
                "\n{}\nBuilt into cav-audio (`sadie2_d2_48k.cavhrtf`) under the Apache License, Version 2.0:\n",
                cav_audio::DEFAULT_HRTF_CITATION
            );
            println!("{}", cav_audio::DEFAULT_HRTF_LICENCE_TEXT);
            Ok(())
        }
        "fonts" => fonts(rest),
        other => Err(format!("`{other}` is not a command\n\n{USAGE}")),
    }
}

/// `cav profile`: see `profile/mod.rs`. A nonzero exit code that is not an error (an enforced
/// budget exceeded, 2) is returned by exiting the process once the verdict is printed.
#[cfg(feature = "prof")]
fn profile_command(rest: &[String]) -> Result<(), String> {
    let code = profile::main(rest)?;
    if code != 0 {
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        std::process::exit(code);
    }
    Ok(())
}

/// Without the `prof` feature there is nothing to profile with.
#[cfg(not(feature = "prof"))]
fn profile_command(_rest: &[String]) -> Result<(), String> {
    Err("this binary was built without the `prof` feature: `cav profile` has nothing to profile".into())
}

/// `cav fonts`: the two faces the binaries carry, unmodified, and their licence beside them, so
/// that a figure can be redrawn in them (`cavendish_figures.redraw(figure, out, fonts = dir)`).
fn fonts(rest: &[String]) -> Result<(), String> {
    use cav_plot::fonts::{Face, MONO_FONT, MONO_FONT_LICENCE, bytes};
    let mut args = Args::parse(rest, &["out"])?;
    let out = args.option("out").ok_or("fonts needs --out <directory> for the font files")?;
    args.finish(0)?;
    let dir = std::path::Path::new(&out);
    std::fs::create_dir_all(dir).map_err(|e| format!("{out}: {e}"))?;
    let files: [(&str, &[u8]); 3] = [
        ("Ubuntu-Light.ttf", bytes(Face::Sans)),
        ("UbuntuMono-Regular.ttf", MONO_FONT),
        ("UFL.txt", MONO_FONT_LICENCE.as_bytes()),
    ];
    for (name, content) in files {
        let path = dir.join(name);
        std::fs::write(&path, content).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("{}", path.display());
    }
    Ok(())
}

/// `cav run`: load, any edits asked for, wait for the signal, write the bundle. Each step is the
/// console command a person would type, so the run is a short session like any other.
fn run_scene(rest: &[String]) -> Result<(), String> {
    let mut args = Args::parse(rest, &["out", "preset", "exec", "patience", "from", "to"])?;
    let out = args.option("out").ok_or("run needs --out <directory> for the bundle")?;
    let (from, to) = (args.option("from"), args.option("to"));
    let window = (from.is_some() || to.is_some())
        .then(|| {
            Ok::<_, String>((
                from.as_deref().map(time_of).transpose()?,
                to.as_deref().map(time_of).transpose()?,
            ))
        })
        .transpose()?;
    let preset = args.option("preset");
    let exec = args.option("exec");
    let patience = patience_of(args.option("patience"))?;
    let [scene]: [String; 1] = args.finish(1)?.try_into().map_err(|_| "run takes one scene")?;
    let started = std::time::Instant::now();
    let mut session = Session::new();
    session.engine.set_patience(std::time::Duration::from_secs_f64(patience));
    session.load(&scene)?;
    if let Some(preset) = preset {
        session.engine.run_line(&format!("preset {preset}"))?;
    }
    if let Some(script) = exec {
        session.engine.run_script(&script)?;
    }
    if let Some((from, to)) = window {
        // A missing end is the run's: from its start, or to the timeline's end.
        let end = cav_core::time::Time::from_seconds(session.engine.spec().duration);
        let (from, to) = (from.unwrap_or(cav_core::time::Time::ZERO), to.unwrap_or(end));
        if from.partial_cmp(&to) != Some(std::cmp::Ordering::Less) {
            return Err(format!("--from {from} s must be before --to {to} s"));
        }
        session.engine.set_window(Some([from, to]));
    }
    session
        .engine
        .apply(cav_engine::Command::Export { what: cav_engine::ExportKind::Bundle, to: out.clone() })?;
    let (_, signal) = session.engine.signal();
    let signal = signal.ok_or("the bundle was written from no signal")?;
    println!(
        "{out}: scene `{}`, {} tower(s), {} shot(s) in all, quadrature {}, {:.2} s",
        session.engine.spec().name,
        signal.towers,
        signal.clock.len(),
        cav_engine::estimate_text(signal.estimate, signal.settled, signal.truncated),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// A time as `--from` and `--to` give it: seconds, or a number and `s`, `h` (3,600 s), `d`
/// (86,400 s) or `y` (a Julian year of 365.25 days, 31,557,600 s). A decade is
/// 3.2 × 10⁸ s, so it is held to `f64`'s own resolution there (6e-8 s): a window's ends are
/// not shots.
fn time_of(text: &str) -> Result<cav_core::time::Time, String> {
    let (number, unit) = match text.char_indices().last() {
        Some((at, 's')) => (&text[..at], 1.0),
        Some((at, 'h')) => (&text[..at], 3_600.0),
        Some((at, 'd')) => (&text[..at], 86_400.0),
        Some((at, 'y')) => (&text[..at], 31_557_600.0),
        _ => (text, 1.0),
    };
    number
        .trim()
        .parse::<f64>()
        .ok()
        .map(|n| n * unit)
        .filter(|seconds| seconds.is_finite() && seconds.abs() <= 1.0e12)
        .map(cav_core::time::Time::from_seconds)
        .ok_or_else(|| {
            format!("`{text}` is not a time: seconds, or a number and s, h, d or y (up to 1e12 s)")
        })
}

/// A patience as `--patience` gives it: seconds, from 0 to a day; ten minutes if not given.
fn patience_of(given: Option<String>) -> Result<f64, String> {
    match given {
        None => Ok(600.0),
        Some(text) => text
            .parse::<f64>()
            .ok()
            .filter(|seconds| seconds.is_finite() && *seconds >= 0.0 && *seconds <= 86_400.0)
            .ok_or_else(|| format!("`{text}` is not a patience: seconds, from 0 to 86400")),
    }
}

/// `cav figure`: load, any edits asked for, and one export of a figure: the command the
/// console's `figure` line issues.
fn figure(rest: &[String]) -> Result<(), String> {
    use cav_engine::{ChannelName, Figure, FigureFormat, FigureKind};
    let options = ["out", "preset", "tower", "channel", "span", "size", "dpi", "section", "exec", "patience"];
    let mut args = Args::parse_with_flags(rest, &options, &["no-title"])?;
    let titled = !args.flag("no-title");
    let out = args.option("out").ok_or("figure needs --out <file.svg|.pdf|.png>")?;
    let format = FigureFormat::of_file(&out)
        .ok_or_else(|| format!("`{out}` does not end in .svg, .pdf or .png, so it names no format"))?;
    let preset = args.option("preset");
    let tower = args
        .option("tower")
        .map(|text| text.parse::<usize>().map_err(|_| format!("`{text}` is not a tower number")))
        .transpose()?;
    let channel = args
        .option("channel")
        .map(|text| {
            ChannelName::parse(&text)
                .ok_or_else(|| format!("`{text}` is not a channel: gradiometer, lower or upper"))
        })
        .transpose()?;
    let pair = |text: &str, between: &[char], what: &str| -> Result<[f64; 2], String> {
        text.split_once(between)
            .and_then(|(a, b)| Some([a.trim().parse::<f64>().ok()?, b.trim().parse::<f64>().ok()?]))
            .ok_or_else(|| format!("`{text}` is not {what}"))
    };
    let span =
        args.option("span").map(|text| pair(&text, &[','], "a span; write it as 0,200")).transpose()?;
    let size_mm = args
        .option("size")
        .map(|text| pair(&text, &['x', '×'], "a size; write it as 85x60 (millimetres)"))
        .transpose()?;
    let dpi = args
        .option("dpi")
        .map(|text| text.parse::<f64>().map_err(|_| format!("`{text}` is not a resolution: pixels per inch")))
        .transpose()?;
    let section = args
        .option("section")
        .map(|text| {
            cav_engine::PaperView::parse(&text)
                .filter(|view| *view != cav_engine::PaperView::Plan)
                .ok_or_else(|| format!("`{text}` is not a section; write it as x,12 or y,-40 (metres)"))
        })
        .transpose()?;
    let exec = args.option("exec");
    let patience = patience_of(args.option("patience"))?;
    let [scene, what]: [String; 2] =
        args.finish(2)?.try_into().map_err(|_| "figure takes a scene and what to draw")?;
    let what = FigureKind::parse(&what).ok_or_else(|| {
        format!(
            "`{what}` is not something a figure shows: signal, periodogram, cadence, flight, view or paper"
        )
    })?;
    let started = std::time::Instant::now();
    let mut session = Session::new();
    session.engine.set_patience(std::time::Duration::from_secs_f64(patience));
    session.load(&scene)?;
    if let Some(script) = exec {
        session.engine.run_script(&script)?;
    }
    let mut figure = Figure::new(what, format);
    figure.preset = preset.unwrap_or(figure.preset);
    // A periodogram and a window are one tower's: the first unless another is named.
    figure.tower = tower.or(matches!(what, FigureKind::Periodogram | FigureKind::Cadence).then_some(1));
    figure.channel = channel.unwrap_or_default();
    (figure.span, figure.size_mm, figure.dpi) = (span, size_mm, dpi);
    figure.title = titled;
    figure.pane = if what == FigureKind::View { session.engine.active_pane() } else { 0 };
    if what == FigureKind::Paper {
        figure.paper = Some(section.unwrap_or_default());
    } else if section.is_some() {
        return Err("--section is for a paper drawing".into());
    }
    let preset = figure.preset.clone();
    session.engine.apply(cav_engine::Command::Export {
        what: cav_engine::ExportKind::Figure(Box::new(figure)),
        to: out.clone(),
    })?;
    let path = std::path::Path::new(&out);
    let beside: Vec<String> = ["csv", "npy", "json"]
        .iter()
        .map(|extension| path.with_extension(extension))
        .filter(|file| file.exists())
        .map(|file| file.display().to_string())
        .collect();
    println!(
        "{out}: {} of scene `{}`, preset {preset}, {:.2} s\nbeside it: {}",
        what.name(),
        session.engine.spec().name,
        started.elapsed().as_secs_f64(),
        beside.join(", ")
    );
    Ok(())
}

/// `cav replay`: a journal run again on a fresh engine. Exports go inside `--out`
/// (`cav_engine::Exports::Into` has the rule); a journal is never allowed to write where it says.
fn replay(rest: &[String]) -> Result<(), String> {
    let mut args = Args::parse(rest, &["out", "patience"])?;
    let out = args.option("out");
    let patience = match args.option("patience") {
        None => cav_engine::REPLAY_PATIENCE,
        Some(text) => text
            .parse::<f64>()
            .ok()
            .filter(|seconds| (0.0..=86400.0).contains(seconds))
            .map(std::time::Duration::from_secs_f64)
            .ok_or_else(|| format!("`{text}` is not a patience: seconds, from 0 to 86400"))?,
    };
    let [file]: [String; 1] = args.finish(1)?.try_into().map_err(|_| "replay takes one journal file")?;
    let journal = cav_engine::journal::read(&file)?;
    // The journal is applied to an engine that can draw, so that the figures a session exported
    // are written again too (`Engine::replay_into` makes an engine of its own, which cannot).
    let mut engine = cav_engine::Engine::new();
    cav_plot::figure::install(&mut engine);
    match &out {
        Some(directory) => {
            std::fs::create_dir_all(directory).map_err(|e| format!("{directory}: {e}"))?;
            engine.set_exports(cav_engine::Exports::Into(std::path::PathBuf::from(directory)));
            engine.set_patience(patience);
        }
        None => engine.set_exports(cav_engine::Exports::Skipped),
    }
    for (n, command) in journal.iter().enumerate() {
        engine.apply(command.clone()).map_err(|why| format!("replay: command {n}: {why}"))?;
    }
    // Nothing is waited for here. Each export waited for the signal it was written from, and
    // the state's digest is of the scene, the playhead, the views and the history, none of
    // which is the signal: a replay that writes nothing computes no series to say what it
    // says. Where the signal stands as the replay ends is said, since it is what was skipped.
    let exports =
        journal.iter().filter(|command| matches!(command, cav_engine::Command::Export { .. })).count();
    let signal = match engine.signal().0 {
        cav_engine::SignalState::Stale => "signal stale, not waited for: nothing written needed it",
        cav_engine::SignalState::Refined => "signal refined",
        cav_engine::SignalState::None => "signal none",
    };
    println!(
        "replayed {} command(s) · scene `{}` · state {} · {exports} export(s) {} · {signal}",
        journal.len(),
        engine.spec().name,
        engine.digest(),
        out.map_or_else(
            || "not written (no --out)".to_owned(),
            |directory| format!("written into {directory}")
        )
    );
    Ok(())
}

/// `cav set`: load, one `Set` through the engine (the same command a panel or an agent issues,
/// with the same checks), save.
fn set(rest: &[String]) -> Result<(), String> {
    let mut args = Args::parse(rest, &["out"])?;
    let out = args.option("out");
    let [scene, path, value]: [String; 3] =
        args.finish(3)?.try_into().map_err(|_| "set takes a scene, a path and a value")?;
    let is_library = cav_sim::LIBRARY.iter().any(|known| known.name == scene);
    let Some(target) = out.or_else(|| (!is_library).then(|| scene.clone())) else {
        return Err(format!(
            "`{scene}` is a library scene, built into the binary: say where the edited scene goes with --out <file.ron>"
        ));
    };
    let mut session = Session::new();
    session.load(&scene)?;
    // The value as the console takes it: JSON, or a bare word for text.
    let value = cav_engine::value_of(&value)?;
    let command = cav_engine::Command::set(&path, value);
    let described = cav_engine::describe(&command, 0);
    session.engine.apply(command)?;
    session.engine.spec().save(&target).map_err(|e| e.0)?;
    println!("{described}\nsaved {target}");
    Ok(())
}

/// `cav spawn <scene> "<starter> at x y z [v vx vy vz] [spin wx wy wz]" [--time s] [--out file]`:
/// load, move the playhead to `--time` (0 by default), throw the body as the console's `spawn`
/// does (the same `Insert`, with the same checks), save.
fn spawn(rest: &[String]) -> Result<(), String> {
    let mut args = Args::parse(rest, &["out", "time"])?;
    let out = args.option("out");
    let time = args.option("time").map_or(Ok(0.0), |t| {
        t.parse::<f64>().map_err(|_| format!("--time {t} is not a number of seconds"))
    })?;
    let [scene, what]: [String; 2] =
        args.finish(2)?.try_into().map_err(|_| "spawn takes a scene and what to throw, in quotes")?;
    let is_library = cav_sim::LIBRARY.iter().any(|known| known.name == scene);
    let Some(target) = out.or_else(|| (!is_library).then(|| scene.clone())) else {
        return Err(format!(
            "`{scene}` is a library scene, built into the binary: say where the edited scene goes with --out <file.ron>"
        ));
    };
    let mut session = Session::new();
    session.load(&scene)?;
    session.engine.apply(cav_engine::Command::Seek(cav_core::time::Time::from_seconds(time)))?;
    let answer = session.engine.run_line(&format!("spawn {what}"))?;
    session.engine.spec().save(&target).map_err(|e| e.0)?;
    println!("{answer}\nsaved {target}");
    Ok(())
}

/// `cav bench flythrough`, `read`, `tower`, `schedule`, `live`, `lod-radii` and `crb`: see `bench.rs`.
fn bench(rest: &[String]) -> Result<(), String> {
    let options = [
        "scene",
        "frames",
        "size",
        "cache",
        "out",
        "speed",
        "max-frame-ms",
        "read",
        "threads",
        "edit",
        "tower",
        "tolerance",
        "bodies",
        "seconds",
        "years",
        "draws",
        "preset",
        "y0",
        "coarse",
    ];
    let mut args = Args::parse_with_flags(rest, &options, &["twice", "drain"])?;
    let twice = args.flag("twice");
    let drain = args.flag("drain");
    let asked = args.option("scene");
    let frames = args
        .option("frames")
        .map_or(Ok(600), |f| f.parse::<usize>().map_err(|_| format!("--frames {f} is not a count")))?;
    if !(1..=100_000).contains(&frames) {
        return Err(format!("--frames {frames}: from 1 to 100000"));
    }
    let size = args.option("size").map_or(Ok([1280, 720]), |s| parse_size(&s))?;
    let cache = args.option("cache").map(std::path::PathBuf::from);
    let speed = args
        .option("speed")
        .map_or(Ok(15.0), |v| v.parse::<f64>().map_err(|_| format!("--speed {v} is not a number")))?;
    if !(speed > 0.0 && speed <= 1000.0) {
        return Err(format!("--speed {speed}: metres a second, more than 0 and at most 1000"));
    }
    let max_frame_ms = args
        .option("max-frame-ms")
        .map_or(Ok(250.0), |v| v.parse::<f64>().map_err(|_| format!("--max-frame-ms {v} is not a number")))?;
    let read = match args.option("read").as_deref() {
        None | Some("beside") => bench::ReadMode::Beside,
        Some("off") => bench::ReadMode::Off,
        Some(other) => return Err(format!("--read {other}: off (the frame alone) or beside")),
    };
    let threads = args.option("threads");
    let edit = args.option("edit");
    let tower = args
        .option("tower")
        .map_or(Ok(1), |t| t.parse::<usize>().map_err(|_| format!("--tower {t} is not a tower number")))?;
    let tolerance = args
        .option("tolerance")
        .map(|t| {
            t.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| format!("--tolerance {t}: radians, more than 0"))
        })
        .transpose()?;
    let (bodies, seconds) = (args.option("bodies"), args.option("seconds"));
    let years = args
        .option("years")
        .map_or(Ok(30.0), |y| y.parse::<f64>().map_err(|_| format!("--years {y} is not a number")))?;
    let draws = args
        .option("draws")
        .map_or(Ok(500), |d| d.parse::<usize>().map_err(|_| format!("--draws {d} is not a count")))?;
    if !(1..=100_000).contains(&draws) {
        return Err(format!("--draws {draws}: from 1 to 100000"));
    }
    let preset = args.option("preset");
    let y0 = args.option("y0");
    let coarse = args
        .option("coarse")
        .map_or(Ok(1), |c| c.parse::<usize>().map_err(|_| format!("--coarse {c} is not a factor")))?;
    if !(1..=64).contains(&coarse) {
        return Err(format!("--coarse {coarse}: from 1 to 64"));
    }
    let out = args.option("out");
    let [what] = args
        .finish(1)?
        .try_into()
        .map_err(|_| "bench takes what to run: flythrough, read, tower, schedule, live, lod-radii or crb")?;
    match what.as_str() {
        "schedule" => {
            print!("{}", bench::schedule(years)?);
            return Ok(());
        }
        "crb" => {
            let presets = bench::parse_crb_presets(preset.as_deref())?;
            let distances = bench::parse_crb_distances(y0.as_deref())?;
            let threads = match threads.as_deref() {
                None => cav_sim::read::threads(),
                Some(t) => t
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=64).contains(n))
                    .ok_or_else(|| format!("--threads {t}: from 1 to 64"))?,
            };
            let table = bench::crb(&bench::CrbBench { draws, presets, distances, threads, coarse })?;
            match out {
                Some(path) => {
                    std::fs::write(&path, &table).map_err(|e| format!("writing {path}: {e}"))?;
                    for line in table.lines().filter(|l| l.starts_with("# ")) {
                        println!("{line}");
                    }
                }
                None => print!("{table}"),
            }
            return Ok(());
        }
        "lod-radii" => {
            print!("{}", bench::lod_radii(asked.as_deref().unwrap_or("town"))?);
            return Ok(());
        }
        "read" => {
            let scene = asked.unwrap_or_else(|| "town".to_owned());
            return match threads {
                // Each count in a process of its own, as `cav run` would be, with CAV_THREADS set.
                Some(list) => bench_read_on(&scene, twice, edit.as_deref(), &list),
                None => {
                    let asked = bench::ReadBench { scene: &scene, twice, edit: edit.as_deref() };
                    print!("{}", bench::read(&asked)?);
                    Ok(())
                }
            };
        }
        "live" => {
            // `--bodies 1,100`: each count in turn (an hour of each by default).
            let seconds = seconds.map_or(Ok(3600.0), |s| {
                s.parse::<f64>().map_err(|_| format!("--seconds {s} is not a number of seconds"))
            })?;
            for count in bodies.as_deref().unwrap_or("1").split(',') {
                let count =
                    count.trim().parse::<usize>().map_err(|_| format!("--bodies {count} is not a count"))?;
                print!("{}", bench::live(count, seconds)?);
            }
            return Ok(());
        }
        "tower" => {
            let scene = asked.unwrap_or_else(|| "town".to_owned());
            print!("{}", bench::tower(&scene, tower, tolerance.unwrap_or(1e-2))?);
            return Ok(());
        }
        "flythrough" => {}
        _ => {
            return Err(format!(
                "`{what}` is not a bench; there are `flythrough`, `read`, `tower`, `schedule`, `live`, `lod-radii` and `crb`"
            ));
        }
    }
    let scene = asked.unwrap_or_else(|| "stress-1e10".to_owned());
    let trace = if drain {
        bench::flythrough_with_options(
            &scene,
            frames,
            size,
            speed,
            cache,
            max_frame_ms,
            read,
            bench::FlythroughOptions { drain: true, reset_prof_after_load: false, on_loaded: None },
        )?
    } else {
        bench::flythrough(&scene, frames, size, speed, cache, max_frame_ms, read)?
    };
    match out {
        Some(path) => {
            std::fs::write(&path, &trace).map_err(|e| format!("writing {path}: {e}"))?;
            print!(
                "{}",
                trace
                    .lines()
                    .filter(|l| l.starts_with('#'))
                    .map(|l| format!(
                        "{l}
"
                    ))
                    .collect::<String>()
            );
        }
        None => print!("{trace}"),
    }
    Ok(())
}

/// `cav bench read --threads 1,8`: the read bench once a thread count, each in a fresh process of
/// this binary with `CAV_THREADS` set (the read takes its thread count from it), its output
/// printed as it finishes, then each count's speed-up on the first's.
fn bench_read_on(scene: &str, twice: bool, edit: Option<&str>, list: &str) -> Result<(), String> {
    let counts: Vec<usize> = list
        .split(',')
        .map(|t| t.trim().parse::<usize>().ok().filter(|n| (1..=64).contains(n)))
        .collect::<Option<_>>()
        .ok_or_else(|| format!("--threads {list}: counts from 1 to 64, separated by commas"))?;
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut walls = Vec::new();
    for count in counts {
        let mut command = std::process::Command::new(&me);
        command.args(["bench", "read", "--scene", scene]).env("CAV_THREADS", count.to_string());
        if twice {
            command.arg("--twice");
        }
        if let Some(label) = edit {
            command.args(["--edit", label]);
        }
        let output = command.output().map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&output.stdout);
        print!("{text}");
        if !output.status.success() {
            return Err(format!("on {count} thread(s): {}", String::from_utf8_lossy(&output.stderr).trim()));
        }
        // The fresh read's wall: the second word of its line.
        let fresh = text.lines().find(|l| l.starts_with("fresh"));
        if let Some(seconds) = fresh.and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()) {
            walls.push((count, seconds));
        }
    }
    if let Some((&(one, first), rest)) = walls.split_first() {
        for &(count, seconds) in rest {
            println!("# fresh on {count} thread(s): {:.2}x the speed on {one}", first / seconds);
        }
    }
    Ok(())
}

fn render(rest: &[String]) -> Result<(), String> {
    let mut args =
        Args::parse(rest, &["out", "view", "proj", "style", "size", "tod", "sun-alt", "sun-az", "exec"])?;
    let out = args.option("out").ok_or("render needs --out <file.png>")?;
    let size = args.option("size").map_or(Ok([1280, 720]), |s| parse_size(&s))?;
    let tod = args.option("tod");
    let sun_alt = args
        .option("sun-alt")
        .map(|s| {
            s.parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("--sun-alt `{s}` is not a finite angle in degrees"))
        })
        .transpose()?;
    let sun_az = args
        .option("sun-az")
        .map(|s| {
            s.parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("--sun-az `{s}` is not a finite angle in degrees"))
        })
        .transpose()?;
    let mut script = Vec::new();
    for (option, command) in [("view", "view"), ("proj", "proj"), ("style", "style")] {
        if let Some(value) = args.option(option) {
            script.push(format!("{command} {value}"));
        }
    }
    if let Some(extra) = args.option("exec") {
        script.push(extra);
    }
    let [scene] = args.finish(1)?.try_into().map_err(|_| "render takes one scene")?;
    let started = std::time::Instant::now();
    let mut session = Session::new();
    session.engine.set_forward_enabled(false);
    if tod.is_some() || sun_alt.is_some() || sun_az.is_some() {
        let mut spec = cav_sim::load(&scene).map_err(|e| e.0)?;
        apply_solar_override(&mut spec, tod.as_deref(), sun_alt, sun_az)?;
        session.engine.apply(cav_engine::Command::load(spec))?;
    } else {
        session.load(&scene)?;
    }
    session.engine.run_script(&script.join("; "))?;
    let pane = session.engine.active_pane();
    let png = session.render_png(pane, size)?;
    std::fs::write(&out, &png).map_err(|e| format!("writing {out}: {e}"))?;
    for note in cav_render::decimation(session.engine.spec()) {
        println!("note: {note} (the scene is too large to mark every metre)");
    }
    // What the pane's view of the voxel bodies left out to stay within its budgets, and why.
    if let Some(voxels) = session.engine.frame(pane)?.voxels {
        for note in &voxels.notes {
            println!("note: {note}");
        }
    }
    println!(
        "{out}: {} × {} px, {} bytes, scene `{}`, {:.2} s",
        size[0],
        size[1],
        png.len(),
        session.engine.spec().name,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Applies CLI `--tod`, `--sun-alt`, and `--sun-az` overrides onto `spec.look` (promoting a
/// default data look to beauty so time-of-day lighting actually takes effect) and any beauty
/// pane looks on `spec.views`.
fn apply_solar_override(
    spec: &mut cav_sim::SceneSpec,
    tod: Option<&str>,
    sun_alt: Option<f32>,
    sun_az: Option<f32>,
) -> Result<(), String> {
    let mut solar = match tod {
        Some(name) => cav_sim::look::SolarSpec::from_tod(name).ok_or_else(|| {
            format!("unknown --tod `{name}` (expected sunrise, midday, sunset, dusk, or night)")
        })?,
        None => spec.look.solar.unwrap_or_else(cav_sim::look::SolarSpec::midday),
    };
    if let Some(alt) = sun_alt {
        solar.sun_altitude_deg = alt;
    }
    if let Some(az) = sun_az {
        solar.sun_azimuth_deg = az;
    }
    solar.validate().map_err(|e| format!("solar: {e}"))?;
    if spec.look.is_data_layers() {
        spec.look = cav_sim::look::LookSpec::beauty();
    }
    spec.look.solar = Some(solar);
    spec.validate().map_err(|e| format!("scene after solar override: {e}"))
}

/// `1280x720` → `[1280, 720]`; each side from 1 to 8192.
fn parse_size(text: &str) -> Result<[u32; 2], String> {
    let wrong = || format!("`{text}` is not a size; write it as 1280x720 (each side 1 to 8192)");
    let (w, h) = text.split_once(['x', '×']).ok_or_else(wrong)?;
    let side = |s: &str| s.parse::<u32>().ok().filter(|n| (1..=8192).contains(n)).ok_or_else(wrong);
    Ok([side(w)?, side(h)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_parse_and_bad_ones_are_refused() {
        assert_eq!(parse_size("1280x720"), Ok([1280, 720]));
        assert_eq!(parse_size("1×8192"), Ok([1, 8192]));
        for bad in ["1280", "0x720", "1280x", "axb", "1280x720x3", "9000x10", "-5x5"] {
            let why = parse_size(bad).unwrap_err();
            assert!(why.contains("1280x720"), "`{bad}`: {why}");
        }
    }

    #[test]
    fn solar_override_applies_tod_presets_and_sun_angles() {
        let mut spec = cav_sim::dev::void();
        apply_solar_override(&mut spec, Some("night"), None, None).expect("night tod");
        assert!(!spec.look.is_data_layers());
        let solar = spec.look.solar.expect("solar attached");
        assert_eq!(solar.sun_altitude_deg, -24.0);
        assert!(solar.moon_enabled);
        assert_eq!(solar.moon_phase_deg, 35.0);

        apply_solar_override(&mut spec, Some("sunset"), Some(5.0), Some(240.0)).expect("sun overrides");
        let solar = spec.look.solar.unwrap();
        assert_eq!(solar.sun_altitude_deg, 5.0);
        assert_eq!(solar.sun_azimuth_deg, 240.0);

        assert!(apply_solar_override(&mut spec, Some("noonish"), None, None).is_err());
        assert!(apply_solar_override(&mut spec, None, Some(120.0), None).is_err());
    }
}
