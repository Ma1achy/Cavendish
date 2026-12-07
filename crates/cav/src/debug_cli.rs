//! `cav debug`: the debug views and counter sets from the command line, and a one-shot profile.
//!
//! Each verb is a short session of console lines, as every subcommand is: the table is
//! `cav_engine::debug`'s, the lines are the console's, and the answers are `cav-debug/1` (or, for
//! a recording, `cav-profile/1`) JSON or their short text. A process has one session, so what
//! the console keeps between lines (`profile start`, `profile stop`) a one-shot command wraps:
//! `cav debug profile` starts, loads the scene (one frame) and runs each script line (one frame each), stops and prints.

use crate::args::Args;
use crate::session::Session;

/// What `cav debug --help` prints: the verbs, then every row of the table with the console line
/// that does it (so that each one is findable from the command line).
pub fn usage() -> String {
    format!(
        "\
cav debug <verb>

  list [--json]                  the table of debug views, counter sets and profile commands
  dump <counters-id> [--scene <s>] [--exec \"<commands>\"] [--json] [--limit <bytes>]
                                 load the scene, run the commands while counters record, and read a
                                 counter set (at most 10 lines, or cav-debug/1 JSON up to 8 KiB)
  show <view-id> [on|off] [--scene <s>] [--exec \"<commands>\"]
                                 switch a view in this session's first pane (or say whether it is on);
                                 to see it drawn: cav render <scene> --out f.png --exec \"debug show <view-id> on\"
  profile [--scene <s>] [--exec \"<commands>\"] [--level counters|spans|detail] [--top <n>]
          [--span <name> [--frame <n>]] [--save <file>] [--json] [--limit <bytes>]
                                 start a profile, load the scene (one frame) and run each command (one frame each),
                                 stop, and print the summary (cav-profile/1: at most 40 lines, or JSON
                                 up to 16 KiB), or one span's tree with --span (at most 200 nodes);
                                 --save writes the whole summary as JSON

The table (every row is also a console line, `cav exec \"<line>\"`, and an MCP tool or argument):
{}
",
        cav_engine::debug::help_text()
    )
}

/// Runs `cav debug`.
pub fn run(rest: &[String]) -> Result<(), String> {
    let Some((verb, rest)) = rest.split_first() else {
        print!("{}", usage());
        return Ok(());
    };
    let options = ["scene", "exec", "level", "top", "span", "frame", "save", "limit"];
    match verb.as_str() {
        "help" | "--help" | "-h" => {
            print!("{}", usage());
            Ok(())
        }
        "list" => {
            let args = Args::parse_with_flags(rest, &[], &["json"])?;
            let line = if args.flag("json") { "debug list --json" } else { "debug list" };
            args.finish(0)?;
            println!("{}", Session::new().engine.run_line(line)?);
            Ok(())
        }
        "dump" | "show" => {
            let mut args = Args::parse_with_flags(rest, &options, &["json"])?;
            let (scene, exec, limit, json) =
                (args.option("scene"), args.option("exec"), args.option("limit"), args.flag("json"));
            let words = args.finish_up_to(2)?;
            let Some(id) = words.first() else {
                return Err(format!("`cav debug {verb}` needs the id of a row; `cav debug list` has them"));
            };
            let mut session = Session::new();
            let mut line = format!("debug {verb} {id}");
            if verb == "show" {
                if let Some(state) = words.get(1) {
                    line.push_str(&format!(" {state}"));
                }
            } else {
                // A counter set reads what was recorded since counters were switched on.
                session.engine.run_line("profile start counters")?;
            }
            prepare(&mut session, scene.as_deref(), exec.as_deref())?;
            if verb == "dump" {
                if json {
                    line.push_str(" --json");
                }
                if let Some(limit) = limit {
                    line.push_str(&format!(" --limit {limit}"));
                }
            }
            println!("{}", session.engine.run_line(&line)?);
            Ok(())
        }
        "profile" => profile(rest, &options),
        other => Err(format!("`{other}` is not a debug verb (list, dump, show, profile)\n\n{}", usage())),
    }
}

/// Loads the scene and runs the commands, each as a frame of any recording.
fn prepare(session: &mut Session, scene: Option<&str>, exec: Option<&str>) -> Result<(), String> {
    if let Some(scene) = scene {
        cav_debug::frame(|| session.load(scene))?;
    }
    if let Some(script) = exec {
        for line in cav_engine::console::statements(script) {
            cav_debug::frame(|| session.engine.run_line(line)).map_err(|why| format!("`{line}`: {why}"))?;
        }
    }
    Ok(())
}

fn profile(rest: &[String], options: &[&str]) -> Result<(), String> {
    let mut args = Args::parse_with_flags(rest, options, &["json"])?;
    let (scene, exec) = (args.option("scene"), args.option("exec"));
    let (level, top, span, frame) =
        (args.option("level"), args.option("top"), args.option("span"), args.option("frame"));
    let (save, limit, json) = (args.option("save"), args.option("limit"), args.flag("json"));
    args.finish(0)?;
    let mut session = Session::new();
    session.engine.run_line(&format!("profile start {}", level.as_deref().unwrap_or("spans")))?;
    let ran = prepare(&mut session, scene.as_deref(), exec.as_deref());
    // Stop even when a command failed, so that what ran is reported with the failure.
    let stop_line = match &save {
        Some(file) => cav_engine::console::word(file).map(|f| format!("profile stop save {f}")),
        None => Ok("profile stop".to_owned()),
    };
    let stopped = stop_line.and_then(|line| session.engine.run_line(&line));
    ran?;
    eprintln!("{}", stopped?);
    let mut line = match &span {
        Some(name) => {
            let mut line = format!("profile span {}", cav_engine::console::word(name)?);
            if let Some(frame) = &frame {
                line.push_str(&format!(" frame {frame}"));
            }
            line
        }
        None => match &top {
            Some(top) => format!("profile summary top {top}"),
            None => "profile summary".to_owned(),
        },
    };
    if json {
        line.push_str(" --json");
        if let Some(limit) = &limit {
            line.push_str(&format!(" --limit {limit}"));
        }
    }
    println!("{}", session.engine.run_line(&line)?);
    Ok(())
}
