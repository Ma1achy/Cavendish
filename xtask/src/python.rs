//! The Python side of the tiers. The quick tier checks the owner's style (`scripts/style_check.py`,
//! with its planted-violation control) and runs pyright, strict, over `python/`. The oracle tier
//! also runs the package's tests, on figures that `cav figure` has just written as well as on
//! their own.
//!
//! Nothing here is skipped: an interpreter, a module or a checker that is not there fails the
//! step, saying what is missing.

use std::path::Path;
use std::process::{Command, Stdio};

use crate::{cargo, step};

/// The step's name, in every message it gives.
pub const STEP: &str = "python_is_typed_and_its_tests_pass";

/// The checker of the owner's Python style (`.claude/skills/python-style`): spacing, banners,
/// aligned columns, private methods, the future import and the line length.
pub const CHECKER: &str = "scripts/style_check.py";

/// The environment variable that names the interpreter, in place of `python` on the path.
pub const INTERPRETER: &str = "CAV_PYTHON";

/// What the Python side needs of the interpreter, each as the module to import.
pub const NEEDS: [&str; 3] = ["numpy", "matplotlib", "pyright"];

/// The figures the tests read back: what to draw, of which scene, in which preset.
const FIGURES: [(&str, &str, &str, &str); 4] = [
    ("comb", "periodogram", "paper-column", "periodogram.pdf"),
    ("pass", "signal", "slide", "signal.svg"),
    ("cadence-lab", "cadence", "paper-full", "cadence.pdf"),
    ("staggered", "flight", "paper-full", "flight.svg"),
];

/// Whether `interpreter` runs `code` to a clean exit, saying nothing.
fn runs(interpreter: &str, code: &str) -> bool {
    crate::gentle(interpreter)
        .args(["-c", code])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// What `interpreter` lacks of what the step needs, in words; `None` when it has everything.
pub fn missing(interpreter: &str) -> Option<String> {
    if !runs(interpreter, "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)") {
        return Some(format!(
            "{STEP}: `{interpreter}` is not a Python of 3.10 or later that can be run; install one, or name \
             it in {INTERPRETER}"
        ));
    }
    // One interpreter for every module when all are there (the usual case; each start imports
    // matplotlib or pyright, a second or more apiece), and one each only to say which is not.
    if runs(interpreter, &format!("import {}", NEEDS.join(", "))) {
        return None;
    }
    let absent: Vec<&str> =
        NEEDS.into_iter().filter(|module| !runs(interpreter, &format!("import {module}"))).collect();
    (!absent.is_empty()).then(|| {
        format!(
            "{STEP}: `{interpreter}` has no {}; install with `{interpreter} -m pip install {}`",
            absent.join(", "),
            absent.join(" ")
        )
    })
}

/// The quick tier's Python steps, ready to run beside clippy: the style check, the checker held to
/// its planted violations (its control arm), pyright strict (covering `python/` and
/// `scripts/hrtf_convert.py`), and `scripts/hrtf_convert.py --self-test`.
///
/// Fails, naming what is missing, when there is no interpreter or no module to run them.
pub fn quick_steps(root: &Path) -> Result<Vec<(&'static str, Command)>, String> {
    let interpreter = std::env::var(INTERPRETER).unwrap_or_else(|_| "python".to_owned());
    if let Some(why) = missing(&interpreter) {
        return Err(why);
    }
    let checker = root.join(CHECKER);
    let mut style = crate::gentle(&interpreter);
    style.current_dir(root).arg(&checker);
    let mut control = crate::gentle(&interpreter);
    control.current_dir(root).arg(&checker).arg("--self-test");
    let mut pyright = crate::gentle(&interpreter);
    pyright.current_dir(root.join("python")).args(["-m", "pyright"]);
    let mut pyright_scripts = crate::gentle(&interpreter);
    pyright_scripts.current_dir(root).args(["-m", "pyright", "scripts/hrtf_convert.py"]);
    let mut hrtf = crate::gentle(&interpreter);
    hrtf.current_dir(root).args(["scripts/hrtf_convert.py", "--self-test"]);
    Ok(vec![
        ("python style", style),
        ("python style (control)", control),
        ("pyright", pyright),
        ("pyright (scripts)", pyright_scripts),
        ("hrtf converter", hrtf),
    ])
}

/// Runs pyright over `python/` and then the package's tests, with real figures to read.
pub fn run(root: &Path) -> Result<(), String> {
    let interpreter = std::env::var(INTERPRETER).unwrap_or_else(|_| "python".to_owned());
    if let Some(why) = missing(&interpreter) {
        return Err(why);
    }
    // Figures written by this build, for the tests to read back and redraw.
    let figures = root.join("target").join("tmp").join("python figures");
    let _ = std::fs::remove_dir_all(&figures);
    std::fs::create_dir_all(&figures).map_err(|e| format!("{STEP}: {}: {e}", figures.display()))?;
    for (scene, what, preset, file) in FIGURES {
        let out = figures.join(file);
        let out = out.to_string_lossy();
        let arguments =
            ["run", "--quiet", "-p", "cav", "--", "figure", scene, what, "--preset", preset, "--out"];
        let mut command = cargo(root, &arguments);
        command.arg(out.as_ref()).stdout(Stdio::null());
        step(&format!("{STEP}: cav figure {scene} {what}"), command)?;
    }
    let python = root.join("python");
    let mut pyright = crate::gentle(&interpreter);
    pyright.current_dir(&python).args(["-m", "pyright"]);
    step(&format!("{STEP}: pyright"), pyright)?;
    let mut pyright_scripts = crate::gentle(&interpreter);
    pyright_scripts.current_dir(root).args(["-m", "pyright", "scripts/hrtf_convert.py"]);
    step(&format!("{STEP}: pyright (scripts)"), pyright_scripts)?;
    let mut hrtf = crate::gentle(&interpreter);
    hrtf.current_dir(root).args(["scripts/hrtf_convert.py", "--self-test"]);
    step(&format!("{STEP}: hrtf_convert"), hrtf)?;
    let mut tests = crate::gentle(&interpreter);
    tests.current_dir(&python).arg("tests/test_figures.py").env("CAVENDISH_FIGURES", &figures);
    step(&format!("{STEP}: tests"), tests)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_a_missing_interpreter_or_module_fails_the_python_step_by_name() {
        // An interpreter that is not there is said to be missing, not skipped.
        let why = missing("no-such-python-anywhere").expect("a missing interpreter is found missing");
        assert!(why.starts_with(STEP) && why.contains("`no-such-python-anywhere` is not a Python"), "{why}");
        assert!(why.contains(INTERPRETER));
        // Something that runs but is not Python (cargo itself) is not taken for one.
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        assert!(missing(&cargo).is_some_and(|why| why.contains("is not a Python")));
        // The step is part of the oracle tier, under its name, and not behind a condition.
        let tiers = include_str!("tiers.rs");
        let oracle = tiers.split("pub fn oracle").nth(1).expect("the oracle tier");
        let body = oracle.split("\n}\n").next().unwrap();
        assert!(body.contains("crate::python::run(root)?"), "the oracle tier does not run the Python step");
        assert_eq!(STEP, "python_is_typed_and_its_tests_pass");
        // Control: where this machine has a Python with everything, nothing is missing. (Where
        // it has not, the oracle tier fails with the message above; this test does not need one.)
        let here = std::env::var(INTERPRETER).unwrap_or_else(|_| "python".to_owned());
        if runs(&here, "import numpy, matplotlib, pyright") {
            assert_eq!(missing(&here), None);
        }
    }

    #[test]
    fn the_quick_tier_checks_the_python_style_and_its_types() {
        // The step is in `quick`, beside clippy, and not behind a condition.
        let tiers = include_str!("tiers.rs");
        let quick = tiers.split("pub fn quick").nth(1).expect("the quick tier");
        let body = quick.split("\n}\n").next().unwrap();
        assert!(body.contains("crate::python::quick_steps(root)?"), "the quick tier lacks the Python steps");
        // It holds the checker, and the checker's own control, and pyright.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        assert!(root.join(CHECKER).is_file(), "{CHECKER} is not there");
        let here = std::env::var(INTERPRETER).unwrap_or_else(|_| "python".to_owned());
        if missing(&here).is_none() {
            let steps = quick_steps(root).expect("an interpreter with everything has the steps");
            let names: Vec<&str> = steps.iter().map(|(name, _)| *name).collect();
            assert_eq!(
                names,
                ["python style", "python style (control)", "pyright", "pyright (scripts)", "hrtf converter",]
            );
        }
    }
}
