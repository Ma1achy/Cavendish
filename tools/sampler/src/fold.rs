//! The shares of folded stacks: the self and inclusive share of each function, its generic
//! arguments stripped so that one function's instances count as one (what
//! docs/research/performance-plan/fold.py did; the numbers are the same).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// A frame's name without its generic arguments (`a::b<T>::c<U>` → `a::b::c`), closures shortened.
pub fn clean(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut depth = 0usize;
    for ch in name.chars() {
        match ch {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out.replace("::{{closure}}", "::{closure}")
}

/// The table of `lines` (folded stacks, `root;…;leaf count`): the samples in all, then the `top`
/// functions by self share and by inclusive share (a function counted once a sample however
/// often it is on the stack), in per cent of the samples. Lines that are not folded stacks are
/// skipped.
pub fn shares<'a>(lines: impl Iterator<Item = &'a str>, top: usize) -> String {
    let mut own: HashMap<String, u64> = HashMap::new();
    let mut inclusive: HashMap<String, u64> = HashMap::new();
    let mut total = 0u64;
    for line in lines {
        let Some((stack, count)) = line.trim_end().rsplit_once(' ') else { continue };
        let Ok(count) = count.parse::<u64>() else { continue };
        let frames: Vec<String> = stack.split(';').map(clean).collect();
        let Some(leaf) = frames.last() else { continue };
        total += count;
        *own.entry(leaf.clone()).or_default() += count;
        for frame in frames.iter().collect::<HashSet<_>>() {
            *inclusive.entry(frame.clone()).or_default() += count;
        }
    }
    let mut out = format!("samples {total}\n");
    for (title, table) in [("self", own), ("inclusive", inclusive)] {
        let _ = writeln!(out, "--- {title} ---");
        let mut rows: Vec<(String, u64)> = table.into_iter().collect();
        // Largest first; ties by name, so that the table is the same from run to run.
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (name, count) in rows.into_iter().take(top) {
            let share = 100.0 * count as f64 / total.max(1) as f64;
            let shown: String = name.chars().take(150).collect();
            let _ = writeln!(out, "{share:6.2}%  {shown}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_arguments_are_stripped() {
        assert_eq!(clean("a::b<T, c::D<E>>::f"), "a::b::f");
        assert_eq!(clean("x::{{closure}}"), "x::{closure}");
        // Control: a name with no generics is unchanged.
        assert_eq!(clean("cav_core::voxel::kernel::q"), "cav_core::voxel::kernel::q");
    }

    #[test]
    fn shares_count_self_once_and_inclusive_once_a_sample() {
        // main→read→q 3 samples; main→read 1; main→read→read (recursion) 1.
        let folded = ["main;read;q 3", "main;read 1", "main;read;read 1", "not a stack", ""];
        let table = shares(folded.into_iter(), 10);
        assert!(table.starts_with("samples 5\n"), "{table}");
        let (own, inclusive) = table.split_once("--- inclusive ---").unwrap();
        assert!(own.contains(" 60.00%  q"), "{own}");
        assert!(own.contains(" 40.00%  read"), "{own}");
        // Recursion counts once: `read` is on every stack, 100 %, not 120 %.
        assert!(inclusive.contains("100.00%  read"), "{inclusive}");
        assert!(inclusive.contains("100.00%  main"), "{inclusive}");
        // Control: counted per frame instead of per sample, `read` would pass 100 %.
        let per_frame: u64 = folded
            .iter()
            .filter_map(|l| l.rsplit_once(' ').and_then(|(s, n)| Some((s, n.parse::<u64>().ok()?))))
            .map(|(s, n)| n * s.split(';').filter(|f| *f == "read").count() as u64)
            .sum();
        assert_eq!(per_frame, 6, "the control counts the recursive sample twice");
    }
}
