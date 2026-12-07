//! Two saved summaries compared: the work counters exactly, the spans' times as single-run
//! changes. A single run each carries no interval, so no time change is called significant here;
//! `cav profile compare` (alternated pairs, intervals) is the noise-aware answer. What this does
//! say exactly is whether the *work* changed: a `work` counter is the same at any thread count and
//! load, so a rise is a rise.

use std::collections::BTreeMap;

use cav_engine::debug::{SCHEMA, cap_json, cap_text};
use serde_json::{Value, json};

use crate::{MAX_SUMMARY_FILE_BYTES, MAX_SUMMARY_JSON_BYTES, MAX_SUMMARY_LINES};

/// The most spans and counters a diff lists.
pub const MAX_ROWS: usize = 20;

/// Reads one summary file, at most [`MAX_SUMMARY_FILE_BYTES`], and only a regular file: a device
/// or a FIFO reports a length of 0, so the length alone would not bound the read.
fn read(path: &str) -> Result<Value, String> {
    use std::io::Read;
    let meta = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("{path}: not a regular file"));
    }
    let file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut bytes = Vec::new();
    file.take(MAX_SUMMARY_FILE_BYTES + 1).read_to_end(&mut bytes).map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() as u64 > MAX_SUMMARY_FILE_BYTES {
        return Err(format!("{path}: over {MAX_SUMMARY_FILE_BYTES} bytes; a summary is read up to that"));
    }
    let text = String::from_utf8(bytes).map_err(|_| format!("{path}: not UTF-8 text"))?;
    let value: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: not JSON ({e})"))?;
    match value["schema"].as_str() {
        Some(s) if s.starts_with("cav-profile/") => Ok(value),
        other => Err(format!("{path}: schema is {other:?}, not a cav-profile summary")),
    }
}

/// Compares the summaries in two files.
///
/// # Errors
/// A file that cannot be read, is too large or is not a `cav-profile` summary.
pub fn files(a: &str, b: &str, json: bool, limit: Option<usize>) -> Result<String, String> {
    let result = compare(&read(a)?, &read(b)?);
    Ok(if json {
        cap_json(
            result,
            limit.unwrap_or(MAX_SUMMARY_JSON_BYTES).min(MAX_SUMMARY_JSON_BYTES),
            &["work", "spans"],
        )
    } else {
        cap_text(&text(&result), MAX_SUMMARY_LINES, 16 * 1024)
    })
}

/// The comparison of two summaries as JSON.
#[must_use]
pub fn compare(a: &Value, b: &Value) -> Value {
    let table = |v: &Value, key: &str, field: &str| -> BTreeMap<String, f64> {
        v[key]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|e| Some((e["name"].as_str()?.to_owned(), e[field].as_f64()?)))
            .collect()
    };
    let class: BTreeMap<String, bool> = a["counters"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(b["counters"].as_array().into_iter().flatten())
        .filter_map(|c| Some((c["name"].as_str()?.to_owned(), c["class"] == "work")))
        .collect();
    let (ca, cb) = (table(a, "counters", "value"), table(b, "counters", "value"));
    let names: std::collections::BTreeSet<&String> = ca.keys().chain(cb.keys()).collect();
    let mut work: Vec<Value> = names
        .into_iter()
        .filter(|n| class.get(*n).copied().unwrap_or(false))
        .filter_map(|n| {
            let (x, y) = (ca.get(n).copied().unwrap_or(0.0), cb.get(n).copied().unwrap_or(0.0));
            ((x - y).abs() > 0.0)
                .then(|| json!({"name": n, "a": x as u64, "b": y as u64, "delta": (y - x) as i64}))
        })
        .collect();
    work.sort_by(|p, q| {
        q["delta"].as_f64().unwrap_or(0.0).abs().total_cmp(&p["delta"].as_f64().unwrap_or(0.0).abs())
    });
    let rose = work.iter().filter(|w| w["delta"].as_f64().unwrap_or(0.0) > 0.0).count();
    let fell = work.len() - rose;
    let (sa, sb) = (table(a, "spans", "self_ns"), table(b, "spans", "self_ns"));
    let mut spans: Vec<Value> = sa
        .iter()
        .filter_map(|(n, x)| {
            let y = sb.get(n)?;
            (*x > 0.0).then(
                || json!({"name": n, "a_self_ns": x, "b_self_ns": y, "change_pct": 100.0 * (y - x) / x}),
            )
        })
        .collect();
    spans.sort_by(|p, q| {
        q["change_pct"]
            .as_f64()
            .unwrap_or(0.0)
            .abs()
            .total_cmp(&p["change_pct"].as_f64().unwrap_or(0.0).abs())
    });
    spans.truncate(MAX_ROWS);
    work.truncate(MAX_ROWS);
    let verdict = if rose > 0 {
        "work-rose"
    } else if fell > 0 {
        "work-fell"
    } else {
        "work-unchanged"
    };
    json!({
        "schema": SCHEMA,
        "what": "profile-diff",
        "verdict": verdict,
        "work_changed": {"rose": rose, "fell": fell},
        "work": work,
        "spans": spans,
        "note": "one run each: the times carry no interval, so none is called significant; `cav profile compare` rules on time",
    })
}

/// The text form of a comparison.
#[must_use]
pub fn text(result: &Value) -> String {
    let mut lines = vec![format!(
        "DIFF {}: {} work counter(s) rose, {} fell; times are single-run changes (no interval)",
        result["verdict"].as_str().unwrap_or("?"),
        result["work_changed"]["rose"],
        result["work_changed"]["fell"]
    )];
    for w in result["work"].as_array().into_iter().flatten().take(8) {
        lines.push(format!(
            "  work {} {} -> {} ({:+})",
            w["name"].as_str().unwrap_or("?"),
            w["a"],
            w["b"],
            w["delta"].as_i64().unwrap_or(0)
        ));
    }
    for s in result["spans"].as_array().into_iter().flatten().take(8) {
        lines.push(format!(
            "  time {} self {:+.1}%",
            s["name"].as_str().unwrap_or("?"),
            s["change_pct"].as_f64().unwrap_or(0.0)
        ));
    }
    lines.join("\n")
}
