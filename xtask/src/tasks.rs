//! `plan/tasks.yaml`, the README's progress grid, held to the shape its generator
//! (`scripts/progress_banner.py`, PyYAML) can read, in the quick tier (S5's review, minor 7: seven
//! titles with an unquoted `: ` made the file unparseable for three days and nothing local said so).
//!
//! The file is a list of tasks, each three or four lines:
//!
//! ```text
//! - id: TASK-S5-31
//!   milestone: S5
//!   title: "words, quoted when they hold ': ' or ' #' or start with a YAML indicator"
//!   status: done   # optional, `done` only, a comment after it allowed
//! ```
//!
//! This is not a YAML parser: it checks that every line is one of those, that a plain (unquoted)
//! value is one YAML reads as plain text, that a quoted one is closed, that ids are new, and that
//! every milestone is a slice of the plan (or PAPER). No dependency is added for it (xtask must not gain
//! one). It is a test only: `the_progress_grid_s_tasks_are_readable`, in the quick tier.

use std::collections::BTreeSet;

/// Ids that are in the file twice from before this check, kept because ids never change: the
/// owner's to decide (`plan/PROGRESS.md`). No other id may repeat.
const KNOWN_REPEATS: &[&str] = &["TASK-S3-20"];

/// What is wrong with `text` (the file's contents), one line each with its line number; empty when
/// nothing is.
pub fn problems(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut ids = BTreeSet::new();
    let mut fields: Vec<&str> = Vec::new();
    let finish = |fields: &mut Vec<&str>, at: usize, out: &mut Vec<String>| {
        if !fields.is_empty() && !(fields.contains(&"milestone") && fields.contains(&"title")) {
            out.push(format!("line {at}: the task before has no milestone or no title"));
        }
        fields.clear();
    };
    for (n, line) in text.lines().enumerate() {
        let at = n + 1;
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, value) = if let Some(rest) = line.strip_prefix("- id: ") {
            finish(&mut fields, at, &mut out);
            ("id", rest)
        } else if let Some(rest) = line.strip_prefix("  ") {
            match rest.split_once(": ") {
                Some((key, value)) => (key, value),
                None => {
                    out.push(format!("line {at}: not `key: value`"));
                    continue;
                }
            }
        } else {
            out.push(format!("line {at}: neither a task (`- id: …`) nor one of its fields"));
            continue;
        };
        fields.push(key);
        match key {
            "id" => {
                let good = value.starts_with("TASK-")
                    && value[5..].chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
                if !good {
                    out.push(format!("line {at}: `{value}` is not a task id"));
                }
                if !ids.insert(value.to_owned()) && !KNOWN_REPEATS.contains(&value) {
                    out.push(format!(
                        "line {at}: `{value}` is used twice; ids never change, so take a new one"
                    ));
                }
            }
            "milestone" => {
                // A slice (S0, S5, …), or PAPER, the milestone of the polyhedral-gravity paper's tasks.
                let a_slice = value.starts_with('S')
                    && value[1..].chars().all(|c| c.is_ascii_digit())
                    && value.len() > 1;
                if !(a_slice || value == "PAPER") {
                    out.push(format!("line {at}: milestone `{value}` is not a slice (S0, S5, …) or PAPER"));
                }
            }
            "title" => {
                if let Some(why) = scalar_problem(value) {
                    out.push(format!("line {at}: the title {why}"));
                }
            }
            "status" => {
                let word = value.split(" #").next().unwrap_or("").trim();
                if word != "done" {
                    out.push(format!("line {at}: status `{word}`: only `done` (or no status) is read"));
                }
            }
            other => out.push(format!("line {at}: `{other}` is not a field of a task")),
        }
    }
    finish(&mut fields, text.lines().count(), &mut out);
    out
}

/// Why `value` is not a scalar YAML reads as the text it looks like, or `None`.
fn scalar_problem(value: &str) -> Option<String> {
    if let Some(inner) = value.strip_prefix('"') {
        let Some(body) = inner.strip_suffix('"') else {
            return Some("opens a `\"` it does not close".into());
        };
        // Inside double quotes a `"` must be escaped.
        let mut escaped = false;
        for c in body.chars() {
            match (escaped, c) {
                (true, _) => escaped = false,
                (false, '\\') => escaped = true,
                (false, '"') => return Some("has a `\"` inside its double quotes".into()),
                _ => {}
            }
        }
        return None;
    }
    if let Some(inner) = value.strip_prefix('\'') {
        let Some(body) = inner.strip_suffix('\'') else {
            return Some("opens a `'` it does not close".into());
        };
        // Inside single quotes a `'` is written twice.
        if body.replace("''", "").contains('\'') {
            return Some("has a lone `'` inside its single quotes (write it twice)".into());
        }
        return None;
    }
    if value.contains(": ") || value.ends_with(':') {
        return Some("holds `: ` unquoted: put it in double quotes".into());
    }
    if value.contains(" #") {
        return Some("holds ` #` unquoted (YAML starts a comment there): put it in double quotes".into());
    }
    let first = value.chars().next()?;
    if "[]{},&*!|>%@`\"'".contains(first) || (matches!(first, '-' | '?' | ':') && value[1..].starts_with(' '))
    {
        return Some(format!(
            "starts with `{first}`, which YAML reads as more than text: put it in double quotes"
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_progress_grid_s_tasks_are_readable() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let text = std::fs::read_to_string(root.join("plan").join("tasks.yaml")).unwrap();
        assert_eq!(problems(&text), Vec::<String>::new());
        assert!(text.lines().filter(|l| l.starts_with("- id: ")).count() > 100, "the check is not empty");
        // Controls: each mistake that broke the grid, or would, is found.
        let good = "- id: TASK-S9-01\n  milestone: S9\n  title: \"a: b\"\n";
        assert!(problems(good).is_empty(), "{:?}", problems(good));
        let paper = "- id: TASK-PAPER-01\n  milestone: PAPER\n  title: x\n";
        assert!(problems(paper).is_empty(), "{:?}", problems(paper));
        for (bad, says) in [
            ("- id: TASK-S9-01\n  milestone: S9\n  title: The walk: one ledger\n", "`: `"),
            ("- id: TASK-S9-01\n  milestone: S9\n  title: a #1 b\n", "` #`"),
            ("- id: TASK-S9-01\n  milestone: S9\n  title: \"open\n", "does not close"),
            ("- id: TASK-S9-01\n  milestone: S9\n  title: 'it's'\n", "lone"),
            ("- id: TASK-S9-01\n  milestone: S9\n  title: [x] y\n", "starts with"),
            ("- id: TASK-S9-01\n  milestone: S9\n  title: x\n  status: open\n", "only `done`"),
            (
                "- id: TASK-S9-01\n  milestone: S9\n  title: x\n- id: TASK-S9-01\n  milestone: S9\n  title: y\n",
                "twice",
            ),
            ("- id: TASK-S9-01\n  milestone: S9\n", "no milestone or no title"),
            ("- id: TASK-S9-01\n  milestone: slice 9\n  title: x\n", "not a slice"),
            ("- id: TASK-S9-01\n  milestone: S9\n  titel: x\n", "not a field"),
            ("- id: TASK-PAPER-01\n  milestone: PAPERS\n  title: x\n", "not a slice"),
        ] {
            let found = problems(bad);
            assert!(found.iter().any(|p| p.contains(says)), "{bad:?}: {found:?}");
        }
    }
}
