//! `gpu.blocking_polls` is exact only if every blocking wait for the GPU goes through
//! `Gpu::wait_idle` (TASK-S25-38). Criterion: outside `cav-gpu/src/native.rs` (the choke point
//! itself) and `cav/src/bench.rs` (the bench's own once-a-frame wall-time wait, documented there),
//! no source under `crates/` calls `PollType::wait_indefinitely` or `Maintain::Wait`.
//! Control: the same scan of a planted file with such a call names it.

use std::path::{Path, PathBuf};

const ALLOWED: [&str; 2] = ["crates/cav-gpu/src/native.rs", "crates/cav/src/bench.rs"];

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("readable").flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().is_some_and(|n| n != "target") {
                sources(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn offenders(files: &[(String, String)]) -> Vec<String> {
    files
        .iter()
        .filter(|(path, _)| !ALLOWED.iter().any(|a| path.ends_with(a)))
        .filter(|(path, _)| !path.ends_with("tests/blocking_poll_choke_point.rs"))
        .filter(|(_, text)| text.contains("wait_indefinitely") || text.contains("Maintain::Wait"))
        .map(|(path, _)| path.clone())
        .collect()
}

#[test]
fn every_blocking_wait_goes_through_wait_idle() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("crates/");
    let mut paths = Vec::new();
    sources(root, &mut paths);
    let files: Vec<(String, String)> = paths
        .iter()
        .map(|p| {
            let rel = p.strip_prefix(root.parent().unwrap()).unwrap().to_string_lossy().replace('\\', "/");
            (rel, std::fs::read_to_string(p).unwrap_or_default())
        })
        .collect();
    assert!(files.len() > 50, "the scan found only {} files", files.len());
    assert_eq!(offenders(&files), Vec::<String>::new(), "a direct blocking poll is not counted");
    // Control: a planted call outside the allowed files is named.
    let planted = vec![(
        "crates/cav-render/src/planted.rs".to_owned(),
        "device.poll(wgpu::PollType::wait_indefinitely());".to_owned(),
    )];
    assert_eq!(offenders(&planted), vec!["crates/cav-render/src/planted.rs".to_owned()]);
}
