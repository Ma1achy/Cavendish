//! `summary.txt` and `cav profile show`: the summary in at most 40 lines, written by one function
//! from the same [`Summary`] the JSON is, so that the two cannot disagree (a test reads every
//! number in the text back out of the JSON).

use std::fmt::Write as _;

use super::model::{SpanEntry, Summary};

/// The text's line limit.
pub const MAX_LINES: usize = 40;

fn ms(ns: u64) -> f64 {
    ns as f64 * 1e-6
}

fn percent(x: Option<f64>) -> String {
    x.map_or_else(|| "n/a".to_owned(), |v| format!("{:.0} %", 100.0 * v))
}

fn span_line(s: &SpanEntry) -> String {
    format!(
        "{:<22} n={:<8} self {:>5.1} % {:>9.2} ms  total {:>9.2} ms  p50 {:.3} p99 {:.3} ms  {}:{}",
        s.name,
        s.count,
        s.self_pct,
        ms(s.self_ns),
        ms(s.total_ns),
        ms(s.p50_ns),
        ms(s.p99_ns),
        s.file.rsplit('/').next().unwrap_or(&s.file),
        s.line
    )
}

/// The summary as text, at most [`MAX_LINES`] lines (the last says how many were left out).
#[must_use]
pub fn render(s: &Summary) -> String {
    let mut l: Vec<String> = Vec::new();
    l.push(s.verdict.text.clone());
    l.push(format!(
        "run: {} {} on {}, {} cores, {} threads; wall {:.2} s; git {}{}",
        s.run.scene,
        s.run.script,
        s.host.cpu,
        s.host.cores,
        s.host.threads_used,
        s.run.wall_s,
        s.build.git,
        if s.build.dirty == Some(true) { " (dirty)" } else { "" }
    ));
    let ld = &s.host.load;
    l.push(format!(
        "load ({}): before {}, during mean {} max {} from {} samples; canary {:.2} ms (after {:.2} ms)",
        ld.basis,
        percent(ld.before),
        percent(ld.during_mean),
        percent(ld.during_max),
        ld.samples,
        ld.canary_ms,
        ld.canary_after_ms
    ));
    let f = &s.frames;
    if f.n > 0 {
        l.push(format!(
            "frames: {} mean {:.2} ms, p50 {:.2}, p90 {:.2}, p99 {:.2}, max {:.2} ms; bound {}; read share {:.0} %",
            f.n,
            f.mean_ms,
            f.p50_ms,
            f.p90_ms,
            f.p99_ms,
            f.max_ms,
            f.bound.as_str(),
            100.0 * f.read_share
        ));
        let worst: Vec<String> = f
            .over_budget
            .worst
            .iter()
            .take(3)
            .map(|w| format!("#{} {:.1} ms ({})", w.frame, w.ms, w.top_span))
            .collect();
        l.push(format!(
            "over the {:.1} ms budget ({}): {} frames, {:.1} %; worst {}",
            f.budget_ms,
            if f.budget_enforced { "enforced" } else { "info" },
            f.over_budget.n,
            100.0 * f.over_budget.fraction,
            if worst.is_empty() { "none".to_owned() } else { worst.join(", ") }
        ));
    } else {
        l.push("frames: none (this script draws none)".to_owned());
    }
    l.push("top spans by self time (name, calls, share, self, total, p50/p99, where):".to_owned());
    l.extend(s.spans.iter().take(8).map(span_line));
    let mut by_count: Vec<&SpanEntry> = s.spans.iter().collect();
    by_count.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.name.cmp(&b.name)));
    l.push("top spans by count:".to_owned());
    l.extend(by_count.into_iter().take(5).map(span_line));
    if s.hotspots.is_empty() {
        l.push(
            "hot spots: none (no span holds 3 % of self time, no serial section, no recurring slow frame)"
                .to_owned(),
        );
    } else {
        l.push("hot spots:".to_owned());
        for h in s.hotspots.iter().take(4) {
            let per: Vec<String> =
                h.counters_per_call.iter().take(2).map(|(k, v)| format!("{k}/call {v:.1}")).collect();
            l.push(format!(
                "  {}. [{}] {}: {}; {}{}",
                h.rank,
                h.rule,
                h.name,
                h.why,
                h.path,
                if per.is_empty() { String::new() } else { format!("; {}", per.join(", ")) }
            ));
        }
    }
    let sf = &s.slow_frames;
    l.push(format!("slow frames: {}", sf.status));
    for e in sf.entries.iter().take(2) {
        l.push(format!(
            "  {} +{:.2} ms ({:.0} % of the {:.2} ms excess), led {} of {}",
            e.name,
            e.extra_ms,
            100.0 * e.share_of_excess,
            sf.excess_ms,
            e.slow_frames_led,
            sf.n_slow
        ));
    }
    if let Some(h) = sf.isolated_hitches.first() {
        l.push(format!(
            "  worst isolated hitch: {} {:.2} ms in frame {} ({:.1}x its median)",
            h.span, h.ms, h.frame, h.ratio_to_p50
        ));
    }
    let work: Vec<_> = s.counters.iter().filter(|c| c.class == "work").collect();
    let shown: Vec<String> = work.iter().take(6).map(|c| format!("{} {}", c.name, c.value)).collect();
    l.push(format!(
        "work counters ({}, exact{}): {}",
        work.len(),
        if work.len() > 6 { ", first 6" } else { "" },
        if shown.is_empty() { "none".to_owned() } else { shown.join(", ") }
    ));
    l.push(format!(
        "trace: {} {} events, {} bytes, {} dropped{}",
        s.trace.file.as_deref().unwrap_or("none"),
        s.trace.events,
        s.trace.bytes,
        s.trace.dropped,
        if s.trace.truncated { " (TRUNCATED)" } else { "" }
    ));
    if l.len() > MAX_LINES {
        let left = l.len() - (MAX_LINES - 1);
        l.truncate(MAX_LINES - 1);
        l.push(format!("... {left} more lines: cav profile show"));
    }
    let mut out = String::new();
    for line in l {
        let _ = writeln!(out, "{line}");
    }
    out
}

/// One span in full, for `cav profile show --span <name>`.
#[must_use]
pub fn render_span(s: &Summary, name: &str) -> Option<String> {
    let e = s.spans.iter().find(|x| x.name == name)?;
    let mut out = span_line(e);
    out.push('\n');
    let _ = writeln!(
        out,
        "level {}  module {}  work {:.2} ms  wall {:.2} ms  parallelism {}  p90 {:.3} ms  max {:.3} ms",
        e.level,
        e.module,
        ms(e.work_ns),
        ms(e.wall_ns),
        e.parallelism.map_or_else(|| "n/a".to_owned(), |p| format!("{p:.2}")),
        ms(e.p90_ns),
        ms(e.max_ns)
    );
    for p in &e.paths {
        let _ = writeln!(out, "  path {} : self {:.2} ms in {} calls", p.path, ms(p.self_ns), p.count);
    }
    for (k, v) in &e.counters_per_call {
        let _ = writeln!(out, "  {k} per call {v:.2}");
    }
    Some(out)
}
