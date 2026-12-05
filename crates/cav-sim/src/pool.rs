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

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// The lanes a step and every step nested in it may still take: made by a step started on a
/// thread that is in no step (a *top* step) with its `threads` less the caller's own lane, and
/// handed to every lane it runs, so that a step inside a step takes only lanes that are free.
/// Without it a nested step took lanes of its own, and two threads asked for ran four
/// (S25's second interim review, I2: `nested_steps_run_on_at_most_the_asked_threads`).
#[derive(Debug)]
struct Budget {
    free: AtomicUsize,
}

impl Budget {
    /// Takes up to `wanted` lanes; how many were taken.
    fn take(&self, wanted: usize) -> usize {
        let mut free = self.free.load(Ordering::Acquire);
        loop {
            let taken = wanted.min(free);
            if taken == 0 {
                return 0;
            }
            match self.free.compare_exchange_weak(free, free - taken, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return taken,
                Err(now) => free = now,
            }
        }
    }

    fn give(&self, lanes: usize) {
        self.free.fetch_add(lanes, Ordering::AcqRel);
    }
}

/// What a thread carries into the steps it starts.
#[derive(Clone, Debug, Default)]
struct Context {
    /// The thread count asked for ([`on_threads`]), or on a worker helping a step, its caller's.
    asked: Option<usize>,
    /// The budget of the step this thread is a lane of, if it is one.
    budget: Option<Arc<Budget>>,
    /// For tests: a fault to make, carried to every worker that helps (`fault`, TASK-S25-28).
    #[cfg(test)]
    fault: u8,
}

thread_local! {
    static CONTEXT: RefCell<Context> = RefCell::new(Context::default());
}

/// Puts the thread's context back when dropped, a panic included.
struct Restore(Option<Context>);

impl Drop for Restore {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            CONTEXT.with(|c| *c.borrow_mut() = before);
        }
    }
}

/// Runs `f` with this thread's context `context`, the old one put back after (a panic included).
fn within<T>(context: Context, f: impl FnOnce() -> T) -> T {
    let _restore = Restore(Some(CONTEXT.with(|c| std::mem::replace(&mut *c.borrow_mut(), context))));
    f()
}

/// Gives a lane back to its budget when dropped, a panic included.
struct Lane<'a>(&'a Budget);

impl Drop for Lane<'_> {
    fn drop(&mut self) {
        self.0.give(1);
    }
}

/// The thread count asked for on this thread by [`on_threads`] (or, on a worker helping a step,
/// by its caller), if any: what [`crate::read::threads`] answers before `CAV_THREADS`.
#[must_use]
pub fn asked() -> Option<usize> {
    CONTEXT.with(|c| c.borrow().asked)
}

/// Runs `f` with [`crate::read::threads`] answering `threads` (at least 1, at most 64) on this
/// thread and on every worker that helps a step it starts: how a test reads the same world on 1,
/// 2 and 8 threads in one process (`the_read_is_the_same_on_any_thread_count`).
pub fn on_threads<T>(threads: usize, f: impl FnOnce() -> T) -> T {
    let mut context = CONTEXT.with(|c| c.borrow().clone());
    context.asked = Some(threads.clamp(1, 64));
    within(context, f)
}

/// For tests: runs `f` with [`fault`] answering `fault` on this thread and on every worker that
/// helps a step it starts (how a control plants a fault in a read made on many threads).
#[cfg(test)]
pub(crate) fn with_fault<T>(fault: u8, f: impl FnOnce() -> T) -> T {
    let here = CONTEXT.with(|c| c.borrow().clone());
    within(Context { fault, ..here }, f)
}

/// For tests: the fault asked for by [`with_fault`] on this thread or its step's caller, 0 for none.
#[cfg(test)]
pub(crate) fn fault() -> u8 {
    CONTEXT.with(|c| c.borrow().fault)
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

/// Set once a window draws in this process ([`share_with_window`]).
static WINDOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Says that a window draws in this process (§3.1 X3 of `docs/slices/S25.md`): from now on
/// [`crate::read::threads`] answers at most the machine's cores less two (one for the window's
/// frame, one for the rest of the desktop), and the workers, when they are made, are that many.
/// The application calls it before its window opens and before any read. `false` when the
/// workers were already made, whose number then stays as it was.
pub fn share_with_window() -> bool {
    WINDOW.store(true, Ordering::Relaxed);
    !workers::made()
}

/// Whether a window draws in this process ([`share_with_window`]).
#[must_use]
pub fn window_draws() -> bool {
    WINDOW.load(Ordering::Relaxed)
}

/// How many workers the pool has, once made (`None` before, and in a page).
#[must_use]
pub fn worker_threads() -> Option<usize> {
    workers::count()
}

/// How many workers to make on a machine of `cores` cores: while a window draws, the cores less
/// two (at least one: X3, a read never takes the window's core); otherwise `threads` and at
/// least 8, so that a test asking for 8 has them; at most [`MAX_WORKERS`].
#[must_use]
pub fn worker_count(cores: usize, window: bool, threads: usize) -> usize {
    if window { cores.saturating_sub(2).clamp(1, MAX_WORKERS) } else { threads.clamp(8, MAX_WORKERS) }
}

#[cfg(test)]
static UNBUDGETED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A test's fault, for this process: every step takes lanes of its own, as before the budget
/// (the control of `nested_steps_run_on_at_most_the_asked_threads`).
#[cfg(test)]
fn unbudgeted() -> bool {
    UNBUDGETED.load(Ordering::Relaxed)
}

/// Runs `work(0)`, …, `work(blocks − 1)`, each once, on at most `threads` threads, and returns
/// when all are done. The order and the threads are not fixed: a caller combining the blocks'
/// results keeps them apart and combines them in block order ([`map`]).
///
/// **Nested steps share the outer step's threads.** A step started inside another takes only
/// lanes its outermost step has left free (the [`Budget`]), and a lane gives its place back as
/// soon as it runs out of blocks: however steps nest, at most the outermost step's `threads`
/// lanes run blocks at once.
///
/// # Panics
/// When `work` panics: the panic, on the caller's thread, once every block taken has finished.
pub fn run(threads: usize, blocks: usize, work: &(dyn Fn(usize) + Sync)) {
    let lanes = threads.min(blocks).min(MAX_WORKERS);
    let next = AtomicUsize::new(0);
    let here = CONTEXT.with(|c| c.borrow().clone());
    #[cfg(test)]
    let here = if unbudgeted() { Context { budget: None, ..here } } else { here };
    // A top step's budget is the read's threads (`read::threads`, at least this step's) less the
    // caller's lane, so that a small outer step leaves the rest to the steps nested in it; a
    // nested step's budget is its top's.
    let budget = here.budget.clone().unwrap_or_else(|| {
        let all = crate::read::threads().max(threads).min(MAX_WORKERS);
        Arc::new(Budget { free: AtomicUsize::new(all.saturating_sub(1)) })
    });
    let mut context = here;
    context.budget = Some(budget.clone());
    let prof_context = cav_prof::context();
    let run_lane = |is_helper: bool| {
        let _adopted = cav_prof::adopt(prof_context);
        let mut stolen = 0u64;
        within(context.clone(), || {
            loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                if at >= blocks {
                    break;
                }
                if is_helper {
                    stolen += 1;
                }
                work(at);
            }
        });
        if stolen > 0 {
            cav_prof::count!(state, "pool.steals", stolen);
        }
    };
    let lane = || run_lane(false);
    // A lane taken from the budget gives its place back as soon as it has run out of blocks.
    let helper = || {
        let _lane = Lane(&budget);
        run_lane(true);
    };
    // The lanes loop over one counter: a loop that starts late finds the blocks taken and ends.
    let taken = budget.take(lanes.saturating_sub(1));
    if taken == 0 || !workers::lanes(taken, &helper, &lane) {
        budget.give(taken);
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

    /// The most blocks running at once in an outer step of 8 blocks on `n` threads whose blocks
    /// each run an inner step of 8 sleeps of 20 ms (the second interim review's probe, I2).
    fn most_at_once_nested(n: usize) -> usize {
        let now = AtomicUsize::new(0);
        let most = AtomicUsize::new(0);
        on_threads(n, || {
            map(crate::read::threads(), 8, &|_| {
                map(crate::read::threads(), 8, &|_| {
                    let at = now.fetch_add(1, Ordering::SeqCst) + 1;
                    most.fetch_max(at, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    now.fetch_sub(1, Ordering::SeqCst);
                })
            })
        });
        most.load(Ordering::SeqCst)
    }

    #[test]
    fn nested_steps_run_on_at_most_the_asked_threads() {
        // Criterion: never more blocks at once than threads asked for, and (that the threads are
        // used) exactly that many at some time. Before the budget: 4 on 2, 8 on 3 (measured).
        for n in [2, 3, 5] {
            assert_eq!(most_at_once_nested(n), n, "on {n} threads");
        }
        // Control: nested steps taking lanes of their own, as before, run more than asked.
        UNBUDGETED.store(true, Ordering::Relaxed);
        let unbounded = most_at_once_nested(2);
        UNBUDGETED.store(false, Ordering::Relaxed);
        assert!(unbounded > 2, "the control ran {unbounded} at once on 2 threads");
    }

    #[test]
    #[ignore = "a measurement (the second interim review's M4, docs/slices/S25.md 7.20): run by hand"]
    fn measure_a_short_step_beside_a_long_one() {
        // A playhead reading (a short step) started while a series read (a long one: five towers
        // of nested steps) runs on the same pool: its wall time alone and beside the long one.
        let sleep = |ms| std::thread::sleep(std::time::Duration::from_millis(ms));
        let short = || {
            let started = std::time::Instant::now();
            map(4, 16, &|_| sleep(5));
            started.elapsed().as_secs_f64() * 1e3
        };
        let alone: Vec<f64> = (0..5).map(|_| short()).collect();
        let beside = std::thread::scope(|scope| {
            let long = scope.spawn(|| map(8, 5, &|_| map(8, 200, &|_| sleep(10)).len()));
            sleep(50);
            let beside: Vec<f64> = (0..5).map(|_| short()).collect();
            long.join().unwrap();
            beside
        });
        println!(
            "MEASURE a short step (16 x 5 ms on 4): alone {alone:.1?} ms, beside a long step {beside:.1?} ms"
        );
    }

    #[test]
    fn a_window_keeps_two_cores() {
        // X3: while a window draws, the workers are the cores less two, whatever is asked.
        for (cores, wanted) in [(12, 10), (8, 6), (4, 2), (3, 1), (2, 1), (1, 1)] {
            assert_eq!(worker_count(cores, true, 64), wanted, "{cores} cores");
            assert_eq!(worker_count(cores, true, 1), wanted, "{cores} cores");
        }
        // Control: without a window the pool is made for the read's count, 8 at least, which on
        // twelve cores takes all but one of them.
        assert_eq!(worker_count(12, false, 11), 11);
        assert!(worker_count(12, false, 11) > 12 - 2);
        // The read's own count the same: the window's cores kept, `CAV_THREADS` included.
        use crate::read::threads_for;
        assert_eq!(threads_for(12, true, None), 8);
        assert_eq!(threads_for(4, true, None), 2);
        assert_eq!(threads_for(12, true, Some(12)), 10);
        assert_eq!(threads_for(2, true, Some(4)), 1);
        // Control: without a window, the cores less one, and `CAV_THREADS` as asked.
        assert_eq!(threads_for(4, false, None), 3);
        assert_eq!(threads_for(12, false, Some(12)), 12);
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
