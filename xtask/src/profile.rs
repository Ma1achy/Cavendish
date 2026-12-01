//! `cargo xtask profile`: the sampling profiler (`tools/sampler`, a workspace of its own because
//! it needs `unsafe` and `windows-sys`) built into `target/sampler` and run on a program, writing
//! folded stacks and their self and inclusive shares.

use std::path::Path;

/// The sampler's manifest, outside the main workspace (like the oracle's).
pub const SAMPLER_MANIFEST: &str = "tools/sampler/Cargo.toml";
/// Its artefacts, under the main `target/` (the folder excluded from virus scanning).
pub const SAMPLER_TARGET: &str = "target/sampler";

/// Builds the sampler and runs it with `args`: the sampler's options (`--out`, `--interval`,
/// `--top`), then `--` and the program with its arguments. With no `--out`, the stacks go to
/// `target/profile/<program's stem>.folded`.
pub fn run(root: &Path, args: &[&str]) -> Result<(), String> {
    let sep = args.iter().position(|a| *a == "--").ok_or("profile needs `-- <program> [args]`")?;
    let program = args.get(sep + 1).ok_or("profile needs a program after `--`")?;
    let mut options: Vec<String> = args[..sep].iter().map(|a| (*a).to_owned()).collect();
    if !options.iter().any(|o| o == "--out") {
        let stem =
            Path::new(program).file_stem().map_or("profile".into(), |s| s.to_string_lossy().into_owned());
        options.push("--out".into());
        options
            .push(root.join("target").join("profile").join(format!("{stem}.folded")).display().to_string());
    }
    crate::step(
        "build the sampler",
        crate::cargo(
            root,
            &[
                "build",
                "--release",
                "--quiet",
                "--manifest-path",
                SAMPLER_MANIFEST,
                "--target-dir",
                SAMPLER_TARGET,
            ],
        ),
    )?;
    let exe =
        root.join(SAMPLER_TARGET).join("release").join(if cfg!(windows) { "sampler.exe" } else { "sampler" });
    // The program is named as the caller typed it, from the caller's folder (not the root).
    let mut command = crate::gentle(exe);
    command.args(&options).args(&args[sep..]);
    crate::step("profile", command)
}

#[cfg(test)]
mod tests {
    #[test]
    fn profile_wants_a_program() {
        let root = std::path::Path::new(".");
        assert!(super::run(root, &["--top", "5"]).unwrap_err().contains("-- <program>"));
        assert!(super::run(root, &["--"]).unwrap_err().contains("a program"));
    }
}
