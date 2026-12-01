//! The pool's workers natively (`crate::pool`'s seam): `rayon`'s pool, made once.

use std::sync::OnceLock;

/// The workers: made the first time a step asks for more than one thread, as many as
/// [`crate::read::threads`] answers then and at least 8 (so that a test asking for 8 has them),
/// at most [`super::MAX_WORKERS`]. `None` where threads cannot be made.
fn workers() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(crate::read::threads().clamp(8, super::MAX_WORKERS))
            .thread_name(|n| format!("cav-read-{n}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// Runs `lane` `count` times at once on the workers (one of them on the scope's own thread) and
/// returns when all have finished: `true`; `false`, having run nothing, where there are no
/// workers. A worker waiting for its scope runs other queued work meanwhile, so steps nest.
pub(super) fn lanes(count: usize, lane: &(dyn Fn() + Sync)) -> bool {
    let Some(pool) = workers() else { return false };
    pool.scope(|scope| {
        for _ in 1..count {
            scope.spawn(|_| lane());
        }
        lane();
    });
    true
}
