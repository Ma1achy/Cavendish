//! One pool of threads for the read (TASK-S25-08, `docs/slices/S25.md` §2): the only place in
//! `cav-sim` where a read thread is made. Workers are made once, the first time a read asks for
//! more than one thread, and kept for the process; every parallel step of a read hands them
//! numbered blocks of work.
//!
//! **The same bits on any number of threads.** The pool runs `f(0) … f(n − 1)` in any order on
//! any threads; it never combines anything. A caller that sums keeps each block's result apart
//! and adds them in block order afterwards, so the bits do not depend on the threads
//! (`the_read_is_the_same_on_any_thread_count`).
//!
//! **Never stuck, however it nests.** A step is a `rayon` scope: `threads` loops over one counter
//! of blocks, and a worker that waits for its scope's loops to finish runs other queued work
//! meanwhile, so a step started inside another (towers read side by side, each splitting its own
//! pieces) finishes even when every worker is busy. `rayon` is used here only, and only for that:
//! a pool whose work borrows from its caller cannot be written without `unsafe`, which the
//! workspace forbids.
//!
//! **Bounded.** At most [`MAX_WORKERS`] workers, made once; a step asks for `threads` (from
//! [`crate::read::threads`]) and runs at most that many loops. In a page, where no thread can be
//! made, every step runs on its caller.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

thread_local! {
    /// The thread count asked for on this thread ([`on_threads`]), and on a worker while it helps
    /// a step, the count its caller had: so a step nested in another asks for what the outer
    /// one was asked for.
    static ASKED: Cell<Option<usize>> = const { Cell::new(None) };
}

/// The thread count asked for on this thread by [`on_threads`] (or, on a worker helping a step,
/// by its caller), if any: what [`crate::read::threads`] answers before `CAV_THREADS`.
#[must_use]
pub fn asked() -> Option<usize> {
    ASKED.with(Cell::get)
}

/// Runs `f` with [`crate::read::threads`] answering `threads` (at least 1, at most 64) on this
/// thread and on every worker that helps a step it starts: how a test reads the same world on 1,
/// 2 and 8 threads in one process (`the_read_is_the_same_on_any_thread_count`).
pub fn on_threads<T>(threads: usize, f: impl FnOnce() -> T) -> T {
    let before = ASKED.with(|a| a.replace(Some(threads.clamp(1, 64))));
    let out = f();
    ASKED.with(|a| a.set(before));
    out
}

/// Runs `f` with [`asked`] answering `value` on this thread.
fn with_asked<T>(value: Option<usize>, f: impl FnOnce() -> T) -> T {
    let before = ASKED.with(|a| a.replace(value));
    let out = f();
    ASKED.with(|a| a.set(before));
    out
}

/// The most worker threads the pool makes.
pub const MAX_WORKERS: usize = 64;

// The workers: natively `rayon`'s pool; in a page none (every step runs on its caller).
#[cfg(not(target_arch = "wasm32"))]
#[path = "pool/workers_native.rs"]
mod workers;
#[cfg(target_arch = "wasm32")]
#[path = "pool/workers_web.rs"]
mod workers;

/// Runs `work(0)`, …, `work(blocks − 1)`, each once, on at most `threads` threads, and returns
/// when all are done. The order and the threads are not fixed: a caller combining the blocks'
/// results keeps them apart and combines them in block order ([`map`]).
///
/// # Panics
/// When `work` panics: the panic, on the caller's thread, once every block taken has finished.
pub fn run(threads: usize, blocks: usize, work: &(dyn Fn(usize) + Sync)) {
    let lanes = threads.min(blocks).min(MAX_WORKERS);
    let next = AtomicUsize::new(0);
    let asked = asked();
    let lane = || {
        with_asked(asked, || {
            loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                if at >= blocks {
                    break;
                }
                work(at);
            }
        });
    };
    // `lanes` loops over one counter: a loop that starts late finds the blocks taken and ends.
    if lanes < 2 || !workers::lanes(lanes, &lane) {
        lane();
    }
}

/// `f(0)`, …, `f(blocks − 1)` on at most `threads` threads ([`run`]), the results in block
/// order whatever the threads.
pub fn map<T: Send>(threads: usize, blocks: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let slots: Vec<Mutex<Option<T>>> = (0..blocks).map(|_| Mutex::new(None)).collect();
    run(threads, blocks, &|i| {
        let value = f(i);
        *slots[i].lock().unwrap_or_else(PoisonError::into_inner) = Some(value);
    });
    slots
        .into_iter()
        .map(|slot| slot.into_inner().unwrap_or_else(PoisonError::into_inner).expect("every block ran"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::catch_unwind;

    #[test]
    fn every_block_runs_once_on_several_threads() {
        // Each block once, the results in block order, and (the control that the threads are
        // real) more than one thread taking blocks when eight are asked for.
        let ran: Vec<AtomicUsize> = (0..200).map(|_| AtomicUsize::new(0)).collect();
        let ids = map(8, 200, &|i| {
            ran[i].fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_micros(200));
            (i, std::thread::current().id())
        });
        assert!(ran.iter().all(|n| n.load(Ordering::Relaxed) == 1), "each block once");
        assert!(ids.iter().enumerate().all(|(i, (j, _))| i == *j), "in block order");
        let threads: std::collections::HashSet<_> = ids.iter().map(|(_, id)| *id).collect();
        assert!(threads.len() > 1, "more than one thread took blocks");
        // On one thread, only the caller.
        let alone = map(1, 50, &|_| std::thread::current().id());
        assert!(alone.iter().all(|id| *id == std::thread::current().id()));
    }

    #[test]
    fn steps_nested_on_every_worker_finish() {
        // Every worker busy with an outer step whose blocks each start an inner one: the callers
        // work their own blocks, so nothing waits on a worker that never comes.
        let sums = map(8, 16, &|i| map(8, 16, &|j| (i * 16 + j) as u64).iter().sum::<u64>());
        assert_eq!(sums.iter().sum::<u64>(), (0..256).sum::<u64>());
    }

    #[test]
    fn the_asked_count_reaches_the_helpers() {
        let seen = on_threads(3, || map(8, 64, &|_| crate::read::threads()));
        assert!(seen.iter().all(|n| *n == 3), "{seen:?}");
        // Control: outside `on_threads` the count is the environment's or the machine's.
        assert_eq!(asked(), None);
    }

    #[test]
    fn a_panic_in_a_block_reaches_the_caller() {
        let caught = catch_unwind(|| run(4, 64, &|i| assert!(i != 37, "block 37")));
        assert!(caught.is_err());
        // The pool still works after it.
        assert_eq!(map(4, 8, &|i| i), (0..8).collect::<Vec<_>>());
    }

    /// The read's sources outside this module and outside tests: no thread is made there
    /// (E4's source check, `docs/slices/S25.md` §3).
    fn threads_made_outside_the_pool(files: &[(String, String)]) -> Vec<String> {
        let mut found = Vec::new();
        for (name, text) in files {
            // Inline test modules come last in a file: what follows them is not the read.
            let code = text.split("#[cfg(test)]\nmod tests").next().unwrap_or(text);
            for needle in ["thread::spawn", "thread::scope", "thread::Builder"] {
                if code.contains(needle) {
                    found.push(format!("{name}: {needle}"));
                }
            }
        }
        found
    }

    #[test]
    fn no_thread_is_made_in_the_read_outside_the_pool() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        let mut dirs = vec![root];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                if path.is_dir() {
                    if name != "tests" {
                        dirs.push(path);
                    }
                } else if path.extension().is_some_and(|e| e == "rs")
                    && !name.ends_with("tests.rs")
                    && name != "pool.rs"
                {
                    files.push((path.display().to_string(), std::fs::read_to_string(&path).unwrap()));
                }
            }
        }
        assert!(files.len() > 20, "the sources were found: {}", files.len());
        assert_eq!(threads_made_outside_the_pool(&files), Vec::<String>::new());
        // Control: a planted spawn is found.
        files.push(("planted.rs".into(), "fn f() { std::thread::spawn(|| ()); }".into()));
        assert_eq!(threads_made_outside_the_pool(&files).len(), 1);
    }
}
