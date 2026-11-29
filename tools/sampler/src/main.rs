//! A small out-of-process sampling profiler for Windows that needs no administrator rights
//! (`cargo xtask profile`; docs/research/performance-plan.md §1 says why one was written).
//!
//! Every `interval` ms it suspends each thread of the child that used CPU since its last sample
//! (`QueryThreadCycleTime`, more than 200,000 cycles), walks its stack with DbgHelp's
//! `StackWalk64`, and resumes it. A thread that waits is not sampled, so the shares are of busy
//! CPU. Windows' timer makes it about 64 Hz a thread: coarse but unbiased for anything over a few
//! per cent. It misses threads that live under about 20 ms (the snapshot of threads is taken
//! every 20 ms), so a profile of short-lived worker threads is taken on one thread.
//!
//! Writes folded stacks (`root;...;leaf count`, the format of flame-graph tools) to `--out`, and
//! the shares (self and inclusive, by function with generic arguments stripped: the job of
//! docs/research/performance-plan/fold.py) to `<out>.shares.txt` and to stderr. The child's own
//! output passes through; the sampler exits with the child's exit code.
//!
//! Symbols come from the program's PDB beside it: build with
//! `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only` (or `--profile profiling`) for names.
//!
//! Usage: `sampler --out <file.folded> [--interval <ms>] [--top <n>] -- <program> [args...]`

use std::collections::HashMap;

mod fold;
#[cfg(windows)]
mod sample;

/// What the command line asks for.
struct Asked {
    out: std::path::PathBuf,
    interval_ms: u64,
    top: usize,
    program: String,
    args: Vec<String>,
}

const USAGE: &str =
    "usage: sampler --out <file.folded> [--interval <ms, default 1>] [--top <n, default 30>] -- <program> [args...]";

fn parse(args: &[String]) -> Result<Asked, String> {
    let sep = args.iter().position(|a| a == "--").ok_or("no `--` before the program")?;
    let (mine, theirs) = (&args[..sep], &args[sep + 1..]);
    let (program, rest) = theirs.split_first().ok_or("no program after `--`")?;
    let mut asked = Asked {
        out: "profile.folded".into(),
        interval_ms: 1,
        top: 30,
        program: program.clone(),
        args: rest.to_vec(),
    };
    let mut it = mine.iter();
    while let Some(word) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{word} needs a value"));
        match word.as_str() {
            "--out" => asked.out = value()?.into(),
            "--interval" => {
                let v = value()?;
                asked.interval_ms = v
                    .parse()
                    .ok()
                    .filter(|n| (1..=1000).contains(n))
                    .ok_or(format!("--interval {v}: 1 to 1000 ms"))?;
            }
            "--top" => {
                let v = value()?;
                asked.top = v.parse().ok().filter(|n| *n >= 1).ok_or(format!("--top {v}: a count"))?;
            }
            other => return Err(format!("`{other}` is not an option")),
        }
    }
    Ok(asked)
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let asked = match parse(&args) {
        Ok(asked) => asked,
        Err(why) => {
            eprintln!("sampler: {why}\n{USAGE}");
            return std::process::ExitCode::from(2);
        }
    };
    match run(&asked) {
        Ok(code) => std::process::ExitCode::from(u8::try_from(code.clamp(0, 255)).unwrap_or(1)),
        Err(why) => {
            eprintln!("sampler: {why}");
            std::process::ExitCode::from(2)
        }
    }
}

#[cfg(windows)]
fn run(asked: &Asked) -> Result<i32, String> {
    let profile = sample::sample(&asked.program, &asked.args, asked.interval_ms)?;
    write(asked, &profile.stacks)?;
    eprintln!(
        "sampler: {} samples over {} thread(s) ({} idle thread-ticks skipped) in {:.1} s",
        profile.samples, profile.threads, profile.idle_skipped, profile.seconds
    );
    Ok(profile.exit_code)
}

#[cfg(not(windows))]
fn run(_: &Asked) -> Result<i32, String> {
    Err("the sampler is Windows' (Suspend/GetThreadContext/DbgHelp); elsewhere use perf or samply".into())
}

/// Writes the folded stacks and the shares beside them, and prints the shares.
#[cfg_attr(not(windows), allow(dead_code))]
fn write(asked: &Asked, stacks: &HashMap<Vec<String>, u64>) -> Result<(), String> {
    use std::io::Write as _;
    if let Some(dir) = asked.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut lines: Vec<String> = stacks.iter().map(|(stack, n)| format!("{} {n}", stack.join(";"))).collect();
    lines.sort();
    let mut file = std::fs::File::create(&asked.out).map_err(|e| format!("{}: {e}", asked.out.display()))?;
    for line in &lines {
        writeln!(file, "{line}").map_err(|e| e.to_string())?;
    }
    let shares = fold::shares(lines.iter().map(String::as_str), asked.top);
    let mut beside = asked.out.clone().into_os_string();
    beside.push(".shares.txt");
    std::fs::write(&beside, &shares).map_err(|e| format!("{}: {e}", beside.to_string_lossy()))?;
    eprint!("{shares}");
    eprintln!("sampler: wrote {} and {}", asked.out.display(), beside.to_string_lossy());
    Ok(())
}
