//! Single-threaded WebAssembly work distribution for `cav-audio` (`wasm32-unknown-unknown` has
//! no `std::thread::spawn`).

/// Processes `items` sequentially on the calling Wasm thread.
pub(crate) fn for_each_mut_chunk<T: Send>(
    items: &mut [T],
    _threads: usize,
    chunk_len: usize,
    f: impl Fn(&mut [T]) + Sync,
) {
    let chunk_len = chunk_len.max(1);
    for chunk in items.chunks_mut(chunk_len) {
        f(chunk);
    }
}

/// Runs `0..workers` sequentially on the calling Wasm thread.
pub(crate) fn run_indexed(workers: usize, f: impl Fn(usize) + Sync) {
    for idx in 0..workers {
        f(idx);
    }
}
