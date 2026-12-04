//! Cavendish's counting global allocator (`docs/research/profiler.md` §§4.1, 4.2; `TASK-S25-39`).
//!
//! Holds the workspace's single [`GlobalAlloc`] wrapper ([`Counting`]), passing [`GlobalAlloc::alloc`],
//! [`GlobalAlloc::dealloc`], [`GlobalAlloc::alloc_zeroed`], and [`GlobalAlloc::realloc`] straight
//! through to [`std::alloc::System`].
//!
//! ## Design and contention properties
//! - **Per-thread cache-line-isolated shards (`128 B` alignment).** Each thread claims an exclusive
//!   slot in a static shard table (`0..EXCLUSIVE_SHARDS`, with a shared atomic fallback slot beyond
//!   that) and updates its own `alloc_bytes`, `alloc_count`, `free_bytes`, and `free_count` via
//!   relaxed loads and stores with zero `lock`-prefixed instructions and zero cross-core cache
//!   contention on small (`< 4 KiB`) allocations. Because shards live in static memory rather than
//!   thread-local destructors, bytes allocated on short-lived worker threads and freed later on
//!   another thread remain exact to the byte after thread exit.
//! - **Peak tracking (`>= 4 KiB` exact + span-end sampling).** Allocations of at least
//!   [`LARGE_BLOCK_BYTES`] (`4 KiB`) and net per-thread `±4 KiB` batches fold into the global live
//!   counter immediately via a telescoping compare-and-exchange step and update global peak; small
//!   allocations are additionally folded at span ends via [`sample_peak`]. Test scopes entered via
//!   [`peak_during`] temporarily enable byte-exact peak updates on every allocation regardless of
//!   size.
//!
//! ## What this crate is for
//! Exact heap live, peak, total, and per-thread/per-span allocation accounting when linked under the
//! opt-in `prof-alloc` feature of `cav` and `cav-app` (off by default and off in shipped release
//! builds) and re-exported by `cav-memtest` for bounded-memory tests.
//!
//! Units: counts are dimensionless integers; all sizes are bytes (`usize` / `u64`).
//!
//! ## What it may depend on
//! Nothing (`std` only). This is the **only** crate in the workspace permitted to contain `unsafe`
//! code (checked by `xtask`), and `#![deny(unsafe_code)]` holds everywhere outside the single
//! `impl GlobalAlloc for Counting` block.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicU8, AtomicU64, AtomicUsize, Ordering};

/// Block size threshold (`4 KiB`) at and above which every allocation immediately updates the
/// global atomic live and peak counters (`docs/research/profiler.md` §4.1).
pub const LARGE_BLOCK_BYTES: usize = 4096;

/// Total number of cache-line-isolated shards (`2047` exclusive per-thread slots + `1` shared
/// overflow slot = `256 KiB` in `.bss`).
const TOTAL_SHARDS: usize = 2048;
const EXCLUSIVE_SHARDS: usize = TOTAL_SHARDS - 1;
const SHARED_SHARD: usize = TOTAL_SHARDS - 1;
const UNASSIGNED_SLOT: u16 = u16::MAX;

/// Mode bit in [`ALLOC_FLAGS`]: flush every allocation regardless of size (active during
/// [`peak_during`]).
const FLAG_EXACT_PEAK: u8 = 0x01;
/// Mode bit in [`ALLOC_FLAGS`]: `PR-M1` failing control arm adding contended atomic RMW work per
/// allocation (`docs/research/profiler.md` §§4.2, 11).
const FLAG_PLANTED_CONTENTION: u8 = 0x02;
/// Mode bit in [`ALLOC_FLAGS`]: `PR-M1` paired-run baseline arm bypassing shard/global updates
/// inside a self-contained `Copy`-returning scope.
const FLAG_BYPASS_COUNTING: u8 = 0x04;

/// Fast single-byte mode flags read with `Ordering::Relaxed` (`0` in normal operation).
static ALLOC_FLAGS: AtomicU8 = AtomicU8::new(0);
static EXACT_PEAK_DEPTH: AtomicUsize = AtomicUsize::new(0);
static PLANTED_CONTENTION_COUNTER: AtomicU64 = AtomicU64::new(0);
static PEAK_DURING_LOCK: Mutex<()> = Mutex::new(());

/// Next exclusive shard index handed out to a newly allocating thread (`AtomicU64` so short-lived
/// threads can never wrap `NEXT_SLOT` back onto `0..EXCLUSIVE_SHARDS` or reset active shard count).
static NEXT_SLOT: AtomicU64 = AtomicU64::new(0);

/// Sum of `flushed_net` across all shards (exact up to `< 4 KiB` per unflushed thread, and exact to
/// the byte after [`flush_all_shards`]).
static GLOBAL_LIVE: AtomicI64 = AtomicI64::new(0);

/// High-water mark of [`GLOBAL_LIVE`] since process start or last [`reset_peak`].
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

/// High-water mark used by [`peak_during`] so concurrent [`reset_peak`] calls never clobber a test
/// scope's measurement.
static PEAK_DURING_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Cache-line-padded (`128 B` = two 64-byte lines to defeat spatial-prefetcher false sharing)
/// per-thread allocation shard.
#[repr(align(128))]
struct Shard {
    alloc_bytes: AtomicU64,
    alloc_count: AtomicU64,
    free_bytes: AtomicU64,
    free_count: AtomicU64,
    /// Net bytes (`alloc_bytes - free_bytes`) already folded into [`GLOBAL_LIVE`].
    flushed_net: AtomicI64,
}

impl Shard {
    const fn new() -> Self {
        Self {
            alloc_bytes: AtomicU64::new(0),
            alloc_count: AtomicU64::new(0),
            free_bytes: AtomicU64::new(0),
            free_count: AtomicU64::new(0),
            flushed_net: AtomicI64::new(0),
        }
    }

    #[inline(always)]
    fn net(&self) -> i64 {
        let a = self.alloc_bytes.load(Ordering::Relaxed);
        let f = self.free_bytes.load(Ordering::Relaxed);
        (a as i64).wrapping_sub(f as i64)
    }
}

static SHARDS: [Shard; TOTAL_SHARDS] = [const { Shard::new() }; TOTAL_SHARDS];

thread_local! {
    /// Exclusive shard index (`0..EXCLUSIVE_SHARDS`), or `SHARED_SHARD` on overflow, initialised
    /// `const` with no heap allocation and no TLS destructor.
    static TLS_SHARD: Cell<u16> = const { Cell::new(UNASSIGNED_SLOT) };
    /// Per-thread `0`-based cumulative counters (`const`-initialised, zero heap allocation, zero
    /// TLS destructor) so [`thread_counters`] and [`thread_full_counters`] remain strictly exact
    /// and isolated for every thread even past `2,048` threads (`SHARED_SHARD`).
    static TLS_COUNTERS: Cell<ThreadAllocCounters> = const {
        Cell::new(ThreadAllocCounters {
            alloc_bytes: 0,
            alloc_count: 0,
            free_bytes: 0,
            free_count: 0,
        })
    };
}

#[cold]
#[inline(never)]
fn assign_thread_slot() -> usize {
    let raw = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let slot = if raw < (EXCLUSIVE_SHARDS as u64) { raw as usize } else { SHARED_SHARD };
    let _ = TLS_SHARD.try_with(|c| c.set(slot as u16));
    slot
}

#[inline(always)]
fn current_slot() -> usize {
    match TLS_SHARD.try_with(Cell::get) {
        Ok(UNASSIGNED_SLOT) => assign_thread_slot(),
        Ok(slot) => slot as usize,
        Err(_) => SHARED_SHARD,
    }
}

#[inline(never)]
fn flush_shard_slow(shard: &Shard, mut target_net: i64, mut old_flushed: i64) {
    loop {
        if target_net == old_flushed {
            return;
        }
        match shard.flushed_net.compare_exchange_weak(
            old_flushed,
            target_net,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                let delta = target_net.wrapping_sub(old_flushed);
                let live_now = GLOBAL_LIVE.fetch_add(delta, Ordering::Relaxed).wrapping_add(delta);
                if delta > 0 && live_now > 0 {
                    let live_u = live_now as usize;
                    PEAK_BYTES.fetch_max(live_u, Ordering::Relaxed);
                    PEAK_DURING_BYTES.fetch_max(live_u, Ordering::Relaxed);
                }
                return;
            }
            Err(actual) => {
                old_flushed = actual;
                target_net = shard.net();
            }
        }
    }
}

#[cold]
#[inline(never)]
fn run_planted_contention() {
    // Deliberate contended SeqCst atomic RMW loop (~2.5 us on x86_64) for `PR-M1`'s control arm.
    for _ in 0..384 {
        PLANTED_CONTENTION_COUNTER.fetch_add(1, Ordering::SeqCst);
        std::hint::spin_loop();
    }
}

#[inline(always)]
fn record_alloc(size: usize) {
    let flags = ALLOC_FLAGS.load(Ordering::Relaxed);
    if (flags & FLAG_BYPASS_COUNTING) != 0 {
        return;
    }
    if (flags & FLAG_PLANTED_CONTENTION) != 0 {
        run_planted_contention();
    }
    let slot = current_slot();
    let shard = &SHARDS[slot];
    let size_u64 = size as u64;
    let _ = TLS_COUNTERS.try_with(|c| {
        let mut t = c.get();
        t.alloc_bytes = t.alloc_bytes.wrapping_add(size_u64);
        t.alloc_count = t.alloc_count.wrapping_add(1);
        c.set(t);
    });
    let net = if slot < EXCLUSIVE_SHARDS {
        // Exclusive shard: single writer (`this` thread), so relaxed load + store emits plain `mov`
        // / `add` instructions without any `lock` bus prefix.
        let new_alloc = shard.alloc_bytes.load(Ordering::Relaxed).wrapping_add(size_u64);
        shard.alloc_bytes.store(new_alloc, Ordering::Relaxed);
        let new_count = shard.alloc_count.load(Ordering::Relaxed).wrapping_add(1);
        shard.alloc_count.store(new_count, Ordering::Relaxed);
        let cur_free = shard.free_bytes.load(Ordering::Relaxed);
        (new_alloc as i64).wrapping_sub(cur_free as i64)
    } else {
        let new_alloc = shard.alloc_bytes.fetch_add(size_u64, Ordering::Relaxed).wrapping_add(size_u64);
        shard.alloc_count.fetch_add(1, Ordering::Relaxed);
        let cur_free = shard.free_bytes.load(Ordering::Relaxed);
        (new_alloc as i64).wrapping_sub(cur_free as i64)
    };

    let old_flushed = shard.flushed_net.load(Ordering::Relaxed);
    let unflushed = net.wrapping_sub(old_flushed);
    if size >= LARGE_BLOCK_BYTES
        || (flags & FLAG_EXACT_PEAK) != 0
        || unflushed.unsigned_abs() as usize >= LARGE_BLOCK_BYTES
    {
        flush_shard_slow(shard, net, old_flushed);
    }
}

#[inline(always)]
fn record_dealloc(size: usize) {
    let flags = ALLOC_FLAGS.load(Ordering::Relaxed);
    if (flags & FLAG_BYPASS_COUNTING) != 0 {
        return;
    }
    let slot = current_slot();
    let shard = &SHARDS[slot];
    let size_u64 = size as u64;
    let _ = TLS_COUNTERS.try_with(|c| {
        let mut t = c.get();
        t.free_bytes = t.free_bytes.wrapping_add(size_u64);
        t.free_count = t.free_count.wrapping_add(1);
        c.set(t);
    });
    let net = if slot < EXCLUSIVE_SHARDS {
        let new_free = shard.free_bytes.load(Ordering::Relaxed).wrapping_add(size_u64);
        shard.free_bytes.store(new_free, Ordering::Relaxed);
        let new_count = shard.free_count.load(Ordering::Relaxed).wrapping_add(1);
        shard.free_count.store(new_count, Ordering::Relaxed);
        let cur_alloc = shard.alloc_bytes.load(Ordering::Relaxed);
        (cur_alloc as i64).wrapping_sub(new_free as i64)
    } else {
        let new_free = shard.free_bytes.fetch_add(size_u64, Ordering::Relaxed).wrapping_add(size_u64);
        shard.free_count.fetch_add(1, Ordering::Relaxed);
        let cur_alloc = shard.alloc_bytes.load(Ordering::Relaxed);
        (cur_alloc as i64).wrapping_sub(new_free as i64)
    };

    let old_flushed = shard.flushed_net.load(Ordering::Relaxed);
    let unflushed = net.wrapping_sub(old_flushed);
    if size >= LARGE_BLOCK_BYTES
        || (flags & FLAG_EXACT_PEAK) != 0
        || unflushed.unsigned_abs() as usize >= LARGE_BLOCK_BYTES
    {
        flush_shard_slow(shard, net, old_flushed);
    }
}

/// Folds all active shards' unflushed small-block deltas into [`GLOBAL_LIVE`] and updates peak.
fn flush_all_shards() -> usize {
    let active = NEXT_SLOT.load(Ordering::Relaxed).min(EXCLUSIVE_SHARDS as u64) as usize;
    for shard in &SHARDS[..active] {
        let old_f = shard.flushed_net.load(Ordering::Relaxed);
        let net = shard.net();
        if net != old_f {
            flush_shard_slow(shard, net, old_f);
        }
    }
    let shared = &SHARDS[SHARED_SHARD];
    let old_f = shared.flushed_net.load(Ordering::Relaxed);
    let net = shared.net();
    if net != old_f {
        flush_shard_slow(shared, net, old_f);
    }
    let now = GLOBAL_LIVE.load(Ordering::Relaxed).max(0) as usize;
    PEAK_BYTES.fetch_max(now, Ordering::Relaxed);
    PEAK_DURING_BYTES.fetch_max(now, Ordering::Relaxed);
    now
}

/// The system allocator wrapped with lock-free sharded byte and count tracking.
pub struct Counting;

#[allow(unsafe_code)]
// SAFETY: all four `GlobalAlloc` entry points forward layout and pointer arguments unchanged to
// `std::alloc::System`, which upholds every alignment, initialisation, and lifetime invariant;
// counter updates touch only static atomics/cells and never inspect or alias the allocated region.
unsafe impl GlobalAlloc for Counting {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged to `System::alloc` under the caller's `GlobalAlloc` contract.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    #[inline]
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        record_dealloc(layout.size());
        // SAFETY: forwarded unchanged to `System::dealloc` under the caller's `GlobalAlloc` contract.
        unsafe { System.dealloc(pointer, layout) };
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged to `System::alloc_zeroed` under the caller's contract.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    #[inline]
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged to `System::realloc` under the caller's contract.
        let ptr = unsafe { System.realloc(pointer, layout, new_size) };
        if !ptr.is_null() {
            if new_size <= layout.size() {
                record_dealloc(layout.size());
                record_alloc(new_size);
            } else {
                record_alloc(new_size);
                record_dealloc(layout.size());
            }
        }
        ptr
    }
}

/// Per-thread cumulative allocation and deallocation counters on the calling thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThreadAllocCounters {
    /// Cumulative bytes allocated on this thread.
    pub alloc_bytes: u64,
    /// Cumulative allocation count (`alloc`, `alloc_zeroed`, `realloc`) on this thread.
    pub alloc_count: u64,
    /// Cumulative bytes freed on this thread.
    pub free_bytes: u64,
    /// Cumulative deallocation count (`dealloc`, `realloc`) on this thread.
    pub free_count: u64,
}

/// Point-in-time process-wide allocator statistics (`docs/research/profiler.md` §§4.1, 6.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocSnapshot {
    /// Bytes currently live across all threads (`total_allocated_bytes - total_freed_bytes`).
    pub live_bytes: u64,
    /// Peak live bytes observed (exact for blocks `>= 4 KiB` and sampled at span ends for smaller
    /// blocks).
    pub peak_bytes: u64,
    /// Total allocation calls across all threads.
    pub alloc_count: u64,
    /// Cumulative bytes allocated across all threads.
    pub total_allocated_bytes: u64,
    /// Total deallocation calls across all threads.
    pub free_count: u64,
    /// Cumulative bytes freed across all threads.
    pub total_freed_bytes: u64,
    /// Block byte threshold at and above which global peak updates on every allocation (`4096`).
    pub large_block_bytes: usize,
}

/// Fast read of `(alloc_bytes, alloc_count)` on the calling thread for `cav-prof` span entry/exit
/// (`docs/research/profiler.md` §4.1). Never allocates.
#[inline(always)]
#[must_use]
pub fn thread_counters() -> (u64, u64) {
    TLS_COUNTERS
        .try_with(|c| {
            let t = c.get();
            (t.alloc_bytes, t.alloc_count)
        })
        .unwrap_or((0, 0))
}

/// Reads the calling thread's full allocation and deallocation counters without allocating.
#[inline]
#[must_use]
pub fn thread_full_counters() -> ThreadAllocCounters {
    TLS_COUNTERS.try_with(Cell::get).unwrap_or_default()
}

/// Samples the calling thread's unflushed small-block delta into the global peak counter at a span's
/// end (`docs/research/profiler.md` §4.1) and returns `(alloc_bytes, alloc_count)` on this thread.
#[inline]
#[must_use]
pub fn thread_counters_and_sample_peak() -> (u64, u64) {
    let counts = thread_counters();
    let slot = match TLS_SHARD.try_with(Cell::get) {
        Ok(UNASSIGNED_SLOT) | Err(_) => return counts,
        Ok(slot) => slot as usize,
    };
    let shard = &SHARDS[slot];
    let net = shard.net();
    let old_f = shard.flushed_net.load(Ordering::Relaxed);
    if net != old_f {
        flush_shard_slow(shard, net, old_f);
    } else {
        let cur = GLOBAL_LIVE.load(Ordering::Relaxed).max(0) as usize;
        PEAK_BYTES.fetch_max(cur, Ordering::Relaxed);
    }
    counts
}

/// Exact bytes currently live across all shards. Meaningful in a binary whose `#[global_allocator]`
/// is [`Counting`].
#[must_use]
pub fn live() -> usize {
    flush_all_shards()
}

/// Samples exact live bytes across all shards into the peak high-water mark and returns the updated
/// peak in bytes.
#[must_use]
pub fn sample_peak() -> usize {
    let _ = flush_all_shards();
    PEAK_BYTES.load(Ordering::Relaxed)
}

/// Peak live bytes observed since process start or the last [`reset_peak`].
#[must_use]
pub fn peak() -> usize {
    sample_peak()
}

/// Resets the global peak high-water mark to the current [`live()`] byte count and returns that
/// baseline.
pub fn reset_peak() -> usize {
    let now = flush_all_shards();
    PEAK_BYTES.store(now, Ordering::Relaxed);
    now
}

/// Takes a full process-wide [`AllocSnapshot`], folding all active shards first so `live_bytes` and
/// `peak_bytes` reflect every thread's latest small allocations.
#[must_use]
pub fn snapshot() -> AllocSnapshot {
    let _ = flush_all_shards();
    let active = NEXT_SLOT.load(Ordering::Relaxed).min(EXCLUSIVE_SHARDS as u64) as usize;
    let mut alloc_bytes = 0u64;
    let mut alloc_count = 0u64;
    let mut free_bytes = 0u64;
    let mut free_count = 0u64;
    for shard in SHARDS[..active].iter().chain(std::iter::once(&SHARDS[SHARED_SHARD])) {
        alloc_bytes = alloc_bytes.saturating_add(shard.alloc_bytes.load(Ordering::Relaxed));
        alloc_count = alloc_count.saturating_add(shard.alloc_count.load(Ordering::Relaxed));
        free_bytes = free_bytes.saturating_add(shard.free_bytes.load(Ordering::Relaxed));
        free_count = free_count.saturating_add(shard.free_count.load(Ordering::Relaxed));
    }
    let live_bytes = alloc_bytes.saturating_sub(free_bytes);
    let peak_u = PEAK_BYTES.fetch_max(live_bytes as usize, Ordering::Relaxed).max(live_bytes as usize);
    AllocSnapshot {
        live_bytes,
        peak_bytes: peak_u as u64,
        alloc_count,
        total_allocated_bytes: alloc_bytes,
        free_count,
        total_freed_bytes: free_bytes,
        large_block_bytes: LARGE_BLOCK_BYTES,
    }
}

/// Runs `work` with byte-exact peak tracking enabled on every allocation (including blocks below
/// [`LARGE_BLOCK_BYTES`]) and returns `(result, peak_bytes_above_start)`.
///
/// Meaningful only in a binary whose global allocator is [`Counting`].
pub fn peak_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    struct ExactGuard;
    impl Drop for ExactGuard {
        fn drop(&mut self) {
            if EXACT_PEAK_DEPTH.fetch_sub(1, Ordering::AcqRel) == 1 {
                ALLOC_FLAGS.fetch_and(!FLAG_EXACT_PEAK, Ordering::Release);
            }
        }
    }

    let _serial = PEAK_DURING_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if EXACT_PEAK_DEPTH.fetch_add(1, Ordering::AcqRel) == 0 {
        ALLOC_FLAGS.fetch_or(FLAG_EXACT_PEAK, Ordering::Release);
    }
    let _guard = ExactGuard;
    let before = flush_all_shards();
    PEAK_DURING_BYTES.store(before, Ordering::Relaxed);
    let result = work();
    let _ = flush_all_shards();
    let peak_above = PEAK_DURING_BYTES.load(Ordering::Relaxed).saturating_sub(before);
    (result, peak_above)
}

/// Arms or disarms the `PR-M1` failing-control contention hook (adding a deliberate contended
/// `SeqCst` atomic loop to every allocation) for the duration of `work`, restoring the previous
/// state on return or unwind.
pub fn with_planted_contention<T>(armed: bool, work: impl FnOnce() -> T) -> T {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            if (self.0 & FLAG_PLANTED_CONTENTION) != 0 {
                ALLOC_FLAGS.fetch_or(FLAG_PLANTED_CONTENTION, Ordering::Relaxed);
            } else {
                ALLOC_FLAGS.fetch_and(!FLAG_PLANTED_CONTENTION, Ordering::Relaxed);
            }
        }
    }
    let prev = if armed {
        ALLOC_FLAGS.fetch_or(FLAG_PLANTED_CONTENTION, Ordering::Relaxed)
    } else {
        ALLOC_FLAGS.fetch_and(!FLAG_PLANTED_CONTENTION, Ordering::Relaxed)
    };
    let _restore = Restore(prev);
    work()
}

/// Microbenchmark helper used by `PR-M1` to time `iters` sharded counter record pairs (`alloc` +
/// `dealloc` accounting) in isolation or on real heap allocations.
#[doc(hidden)]
#[inline(never)]
pub fn bench_record_pair(size: usize) {
    record_alloc(size);
    record_dealloc(size);
}

/// Runs a self-contained `Copy`-returning closure `work` with `Counting` shard updates bypassed
/// (`bypass == true`), used as the `A` arm of `PR-M1`'s paired end-to-end check.
///
/// Requires `T: Copy` so all heap allocations created inside `work` drop before `FLAG_BYPASS_COUNTING`
/// is cleared, keeping `GLOBAL_LIVE` balanced.
#[doc(hidden)]
pub fn with_counting_bypassed<T: Copy>(bypass: bool, work: impl FnOnce() -> T) -> T {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            if (self.0 & FLAG_BYPASS_COUNTING) != 0 {
                ALLOC_FLAGS.fetch_or(FLAG_BYPASS_COUNTING, Ordering::Relaxed);
            } else {
                ALLOC_FLAGS.fetch_and(!FLAG_BYPASS_COUNTING, Ordering::Relaxed);
            }
        }
    }
    let _ = flush_all_shards();
    let prev = if bypass {
        ALLOC_FLAGS.fetch_or(FLAG_BYPASS_COUNTING, Ordering::Relaxed)
    } else {
        ALLOC_FLAGS.fetch_and(!FLAG_BYPASS_COUNTING, Ordering::Relaxed)
    };
    let _restore = Restore(prev);
    work()
}

/// Test-only inspection of the calling thread's raw shard cumulative `(alloc_bytes, alloc_count)`
/// (as opposed to [`thread_counters`]'s isolated `TLS_COUNTERS`) and `NEXT_SLOT` progression, used
/// by `allocator_behaviour`'s `> 2,048`-thread and `> 65,536`-slot control arms.
#[doc(hidden)]
#[must_use]
pub fn __raw_shard_counters_for_test() -> (usize, u64, u64) {
    let slot = current_slot();
    let shard = &SHARDS[slot];
    (slot, shard.alloc_bytes.load(Ordering::Relaxed), shard.alloc_count.load(Ordering::Relaxed))
}

/// Test-only helper to advance `NEXT_SLOT` past `u16::MAX` (`65,536`) without spawning 65,536 OS
/// threads, verifying `NEXT_SLOT` never wraps onto `0..EXCLUSIVE_SHARDS`.
#[doc(hidden)]
pub fn __advance_next_slot_for_test(delta: u64) -> u64 {
    NEXT_SLOT.fetch_add(delta, Ordering::Relaxed).wrapping_add(delta)
}
