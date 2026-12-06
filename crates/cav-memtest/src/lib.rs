//! Test support: re-exports the workspace's single counting allocator ([`cav_prof_alloc`]).
//!
//! A test binary installs [`Counting`] as its global allocator and asks [`peak_during`] how many
//! bytes more than at the start were ever live while a closure ran. That is how "this read's
//! memory does not grow with the length of the flight" is measured rather than argued.
//!
//! ## What this crate is for
//! Test support: measuring how much memory a computation takes, so that a bound on it is a test
//! and not an argument, sharing the one counting allocator ([`cav_prof_alloc`]) used by profiling
//! builds (`docs/research/profiler.md` §4.2).
//!
//! ## What it may depend on
//! Only `cav-prof-alloc` in `[dependencies]`; its own tests (in `tests/`) take the crates they
//! measure as dev-dependencies. `#![forbid(unsafe_code)]` is inherited from the workspace (`unsafe`
//! is confined strictly to `cav-prof-alloc`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub use cav_prof_alloc::{
    AllocSnapshot, Counting, LARGE_BLOCK_BYTES, ThreadAllocCounters, bench_record_pair, live, peak,
    peak_during, reset_peak, sample_peak, snapshot, thread_counters, thread_counters_and_sample_peak,
    thread_full_counters, with_counting_bypassed, with_planted_contention,
};
