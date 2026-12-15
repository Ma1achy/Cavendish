//! Native multi-threaded work distribution for `cav-audio` (`std::thread::scope`).

/// Processes mutable slices of `items` of length `chunk_len`, spawning worker threads via
/// `std::thread::scope` when `threads > 1` and more than one chunk exists.
pub(crate) fn for_each_mut_chunk<T: Send>(
    items: &mut [T],
    threads: usize,
    chunk_len: usize,
    f: impl Fn(&mut [T]) + Sync,
) {
    let chunk_len = chunk_len.max(1);
    if threads <= 1 || items.len() <= chunk_len {
        f(items);
        return;
    }
    let f_ref = &f;
    std::thread::scope(|scope| {
        for chunk in items.chunks_mut(chunk_len) {
            scope.spawn(move || f_ref(chunk));
        }
    });
}

/// Runs `workers` indexed tasks via `std::thread::scope` when `workers > 1`.
pub(crate) fn run_indexed(workers: usize, f: impl Fn(usize) + Sync) {
    if workers <= 1 {
        if workers == 1 {
            f(0);
        }
        return;
    }
    let f_ref = &f;
    std::thread::scope(|scope| {
        for idx in 0..workers {
            scope.spawn(move || f_ref(idx));
        }
    });
}
