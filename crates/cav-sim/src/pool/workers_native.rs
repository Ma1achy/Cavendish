//! The pool's workers natively (`crate::pool`'s seam): `rayon`'s pool, made once.

use std::sync::OnceLock;

/// The workers: made the first time a step asks for more than one thread, as many as
/// [`super::worker_count`] says then, at most [`super::MAX_WORKERS`]. `None` where threads cannot
/// be made.
fn workers() -> Option<&'static rayon::ThreadPool> {
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        rayon::ThreadPoolBuilder::new()
            .num_threads(super::worker_count(cores, super::window_draws(), crate::read::threads()))
            .thread_name(|n| format!("cav-read-{n}"))
            .start_handler(|n| {
                cav_prof::register_thread(&format!("cav-read-{n}"));
            })
            .build()
            .ok()
    })
    .as_ref()
}

static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();

/// Whether the workers have been made (after which their number is fixed).
pub(super) fn made() -> bool {
    POOL.get().is_some()
}

/// How many workers were made, if they were.
pub(super) fn count() -> Option<usize> {
    POOL.get().and_then(|p| p.as_ref().map(rayon::ThreadPool::current_num_threads))
}

/// Runs `helper` `helpers` times on the workers and `own` once on the scope's own thread, at
/// once, and returns when all have finished: `true`; `false`, having run nothing, where there are
/// no workers. A worker waiting for its scope runs other queued work meanwhile, so steps nest.
pub(super) fn lanes(helpers: usize, helper: &(dyn Fn() + Sync), own: &(dyn Fn() + Sync)) -> bool {
    let Some(pool) = workers() else { return false };
    pool.scope(|scope| {
        for _ in 0..helpers {
            scope.spawn(|_| helper());
        }
        own();
    });
    true
}
