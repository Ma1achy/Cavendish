//! `PR-T1` (`TASK-S25-44`): without the feature `tracy` the crate graph has no live back-end, and
//! with it the graph shows it (the control: a check that cannot see the feature on is no check).
//!
//! Pass criterion, written before the first run: `cargo tree` for `cav-prof` and for the binaries
//! `cav` and `cav-app` with their default features lists neither `tracy-client` nor
//! `tracy-client-sys`; with `--features tracy` the same command lists both. The whole workspace's
//! default graph is checked too, so no crate can switch the feature on for the rest.

use std::process::Command;

/// The text of `cargo tree` with `args` (the host's target, normal and build edges).
fn tree(args: &[&str]) -> String {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = Command::new(cargo)
        .current_dir(root)
        .args(["tree", "--edges", "normal,build", "--prefix", "none", "--color", "never"])
        .args(args)
        .output()
        .expect("run cargo tree");
    assert!(out.status.success(), "cargo tree {args:?} failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).expect("utf-8 tree")
}

fn names_the_backend(tree: &str) -> bool {
    tree.lines().any(|l| l.starts_with("tracy-client"))
}

#[test]
fn the_default_crate_graph_has_no_live_backend_and_the_feature_shows_it() {
    for package in ["cav-prof", "cav", "cav-app"] {
        let off = tree(&["-p", package]);
        assert!(!names_the_backend(&off), "{package} default graph names the live back-end:\n{off}");
    }
    let workspace = tree(&["--workspace"]);
    assert!(!names_the_backend(&workspace), "the workspace's default graph names the live back-end");
    // Every other prof feature on (the allocator too) still does not bring it in.
    let alloc = tree(&["-p", "cav", "--features", "prof-alloc"]);
    assert!(!names_the_backend(&alloc), "prof-alloc brought in the live back-end");

    // Control arm: the feature on shows both crates, for the facade and for the binaries.
    for package in ["cav-prof", "cav", "cav-app"] {
        let on = tree(&["-p", package, "--features", "tracy"]);
        assert!(
            on.lines().any(|l| l.starts_with("tracy-client v")),
            "{package} + tracy lacks tracy-client:\n{on}"
        );
        assert!(
            on.lines().any(|l| l.starts_with("tracy-client-sys v")),
            "{package} + tracy lacks tracy-client-sys"
        );
    }
}
