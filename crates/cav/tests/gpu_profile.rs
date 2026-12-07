//! `cav profile run --script flythrough` on the local adapter (`cargo xtask gpu`; the owner's PC).
//! `PR-P8` on the real flythrough: the mean of the `frame` span against the bench CSV's `ms`
//! column within 1 %; and the drained script's work counters, which must not change from one run to
//! the next.

use std::path::PathBuf;
use std::process::Command;

fn run(dir: &std::path::Path, extra: &[&str]) -> (i32, serde_json::Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_cav"))
        .args(["profile", "run", "town", "--script", "flythrough", "--frames", "60", "--size", "640x360"])
        .args(extra)
        .args(["--out", dir.to_str().unwrap()])
        .output()
        .expect("cav runs");
    let code = out.status.code().unwrap_or(-1);
    assert!(code == 0 || code == 2, "{}", String::from_utf8_lossy(&out.stderr));
    let summary = std::fs::read_to_string(dir.join("summary.json")).unwrap();
    (code, serde_json::from_str(&summary).unwrap())
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("gpu-profile-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The mean of the `ms` column (the second) of the bench's CSV.
fn csv_mean(dir: &std::path::Path) -> (usize, f64) {
    let text = std::fs::read_to_string(dir.join("frames.csv")).unwrap();
    let values: Vec<f64> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("frame"))
        .filter_map(|l| l.split(',').nth(1)?.parse().ok())
        .collect();
    (values.len(), values.iter().sum::<f64>() / values.len() as f64)
}

/// **PR-P8 (frames, 1 %), on the GPU.** Criterion: the summary's mean frame time is within 1 % of
/// the CSV's `ms` mean, over the same frames. Control: 5 % off is not within 1 %.
#[test]
fn gpu_pr_p8_the_frame_span_mean_is_the_csv_ms_mean_within_one_percent() {
    let dir = scratch("p8");
    let (_, summary) = run(&dir, &["--drain"]);
    let (n, mean) = csv_mean(&dir);
    assert_eq!(summary["frames"]["n"].as_u64(), Some(n as u64));
    let span = summary["frames"]["mean_ms"].as_f64().unwrap();
    assert!((span / mean - 1.0).abs() <= 0.01, "frame span mean {span} ms against the CSV's {mean} ms");
    assert!((span * 1.05 / mean - 1.0).abs() > 0.01, "the control: 5 % off is seen");
    assert!(matches!(summary["frames"]["bound"].as_str(), Some("CPU" | "GPU")));
    assert!(summary["host"]["gpu"]["name"].is_string());
}

/// **The drained script's work counters are exact; the asynchronous one's draw counters are state.**
/// Criterion: two drained runs give the same `work` counters (all of them); the asynchronous
/// flythrough lists `gpu.draw_calls` as `state`, the drained one as `work`. Control: the two scripts
/// disagree about the class of `gpu.draw_calls`.
#[test]
fn gpu_the_drained_flythrough_s_work_counters_repeat_and_the_async_one_s_draws_are_state() {
    let work = |s: &serde_json::Value| -> Vec<(String, u64)> {
        s["counters"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["class"] == "work")
            .map(|c| (c["name"].as_str().unwrap().to_owned(), c["value"].as_u64().unwrap()))
            .collect()
    };
    let (_, a) = run(&scratch("drain-a"), &["--drain"]);
    let (_, b) = run(&scratch("drain-b"), &["--drain"]);
    assert_eq!(work(&a), work(&b));
    let class = |s: &serde_json::Value| {
        s["counters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "gpu.draw_calls")
            .map(|c| c["class"].as_str().unwrap().to_owned())
    };
    assert_eq!(class(&a).as_deref(), Some("work"));
    let (_, async_run) = run(&scratch("async"), &[]);
    assert_eq!(class(&async_run).as_deref(), Some("state"));
}
