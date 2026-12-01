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
//! **Never stuck, however it nests.** The calling thread works through the blocks itself; helpers
//! queued to the workers join if they start before the blocks run out and otherwise do nothing.
//! The caller waits only for the helpers that joined, so a step started on a worker (towers read
//! side by side, each splitting its own pieces) finishes even when every worker is busy.
//!
//! **Bounded.** At most [`MAX_WORKERS`] workers; a step asks for `threads` (from
//! [`crate::read::threads`]) and gets at most that many, the caller included.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::cell::Cell;
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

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

/// The most worker threads the pool makes: [`crate::read::threads`]' largest answer less the
/// caller, which always works too.
pub const MAX_WORKERS: usize = 63;

/// A step's shared state: the next block to take, and who is still working on it.
struct Step {
    /// The next block index to hand out.
    next: AtomicUsize,
    /// How many blocks there are.
    blocks: usize,
    /// Set by the caller when it has taken its last block: a helper that starts after this does
    /// nothing (and never touches the work).
    closed: Mutex<bool>,
    /// Helpers that joined and have not yet finished.
    joined: Mutex<usize>,
    /// Signalled when a joined helper finishes.
    done: Condvar,
    /// The first panic a helper met, handed to the caller.
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    /// Set when a helper panicked, so that the others stop taking blocks.
    stop: AtomicBool,
    /// The thread count the caller was asked for ([`asked`]), set on each helper while it helps.
    asked: Option<usize>,
    /// The work, its lifetime erased; valid while the caller is inside [`run`], which does not
    /// return until every helper that joined has finished.
    work: *const (dyn Fn(usize) + Sync),
}

// SAFETY: `work` points at a `Sync` closure that outlives every use (see `run`); the rest is
// atomics and mutexes.
unsafe impl Send for Step {}
// SAFETY: as above.
unsafe impl Sync for Step {}

impl Step {
    /// Takes blocks until they run out (or a helper panicked).
    fn take_blocks(&self, work: &(dyn Fn(usize) + Sync)) {
        while !self.stop.load(Ordering::Relaxed) {
            let at = self.next.fetch_add(1, Ordering::Relaxed);
            if at >= self.blocks {
                break;
            }
            work(at);
        }
    }

    /// What a helper does: joins if the step is still open, takes blocks, says it is done.
    fn help(&self) {
        {
            let closed = self.closed.lock().unwrap_or_else(PoisonError::into_inner);
            if *closed {
                return;
            }
            *self.joined.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        }
        // SAFETY: joined before the step closed, so the caller waits for this helper before
        // `run` returns and the closure it points at goes.
        let work = unsafe { &*self.work };
        let before = ASKED.with(|a| a.replace(self.asked));
        let ran = catch_unwind(AssertUnwindSafe(|| self.take_blocks(work)));
        ASKED.with(|a| a.set(before));
        if let Err(panic) = ran {
            self.stop.store(true, Ordering::Relaxed);
            self.panic.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(panic);
        }
        let mut joined = self.joined.lock().unwrap_or_else(PoisonError::into_inner);
        *joined -= 1;
        if *joined == 0 {
            self.done.notify_all();
        }
    }
}

/// The workers and the queue they take helpers from.
struct Pool {
    queue: Mutex<Sender<Arc<Step>>>,
    made: AtomicUsize,
    receiver: Arc<Mutex<Receiver<Arc<Step>>>>,
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let (sender, receiver) = channel();
        Pool { queue: Mutex::new(sender), made: AtomicUsize::new(0), receiver: Arc::new(Mutex::new(receiver)) }
    })
}

impl Pool {
    /// Makes workers until there are `count` (at most [`MAX_WORKERS`]).
    fn grow(&self, count: usize) {
        let count = count.min(MAX_WORKERS);
        while self.made.load(Ordering::Acquire) < count {
            let n = self.made.fetch_add(1, Ordering::AcqRel);
            if n >= count {
                self.made.fetch_sub(1, Ordering::AcqRel);
                break;
            }
            let receiver = Arc::clone(&self.receiver);
            let spawned = std::thread::Builder::new().name(format!("cav-read-{n}")).spawn(move || {
                loop {
                    let step = receiver.lock().unwrap_or_else(PoisonError::into_inner).recv();
                    match step {
                        Ok(step) => step.help(),
                        Err(_) => break,
                    }
                }
            });
            if spawned.is_err() {
                self.made.fetch_sub(1, Ordering::AcqRel);
                break;
            }
        }
    }
}

/// Runs `work(0)`, …, `work(blocks − 1)`, each once, on at most `threads` threads (the caller
/// one of them), and returns when all are done. The order and the threads are not fixed: a
/// caller combining the blocks' results keeps them apart and combines them in block order.
///
/// # Panics
/// When `work` panics: the first panic, on the caller's thread, after every block taken has
/// finished.
pub fn run(threads: usize, blocks: usize, work: &(dyn Fn(usize) + Sync)) {
    let helpers = threads.saturating_sub(1).min(blocks.saturating_sub(1)).min(MAX_WORKERS);
    if helpers == 0 {
        (0..blocks).for_each(work);
        return;
    }
    let pool = pool();
    pool.grow(helpers);
    // SAFETY: the lifetime is erased so the step can be shared with the workers; it is only
    // dereferenced by helpers that joined before the step closed, and this function waits for
    // every one of them below, so `work` outlives each use.
    let erased: *const (dyn Fn(usize) + Sync + '_) = work;
    let erased: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(erased) };
    let step = Arc::new(Step {
        next: AtomicUsize::new(0),
        blocks,
        closed: Mutex::new(false),
        joined: Mutex::new(0),
        done: Condvar::new(),
        panic: Mutex::new(None),
        stop: AtomicBool::new(false),
        asked: asked(),
        work: erased,
    });
    {
        let queue = pool.queue.lock().unwrap_or_else(PoisonError::into_inner);
        for _ in 0..helpers {
            // The workers live as long as the process, so the queue is never closed.
            let _ = queue.send(Arc::clone(&step));
        }
    }
    let mine = catch_unwind(AssertUnwindSafe(|| step.take_blocks(work)));
    if mine.is_err() {
        step.stop.store(true, Ordering::Relaxed);
    }
    *step.closed.lock().unwrap_or_else(PoisonError::into_inner) = true;
    let mut joined = step.joined.lock().unwrap_or_else(PoisonError::into_inner);
    while *joined > 0 {
        joined = step.done.wait(joined).unwrap_or_else(PoisonError::into_inner);
    }
    drop(joined);
    if let Err(panic) = mine {
        resume_unwind(panic);
    }
    if let Some(panic) = step.panic.lock().unwrap_or_else(PoisonError::into_inner).take() {
        resume_unwind(panic);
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
