//! Behavioural and control tests for `cav-prof-alloc` (`docs/research/profiler.md` §§4.1, 4.2):
//! `alloc`, `dealloc`, `alloc_zeroed`, `realloc`, per-thread shard counters, cross-thread
//! allocation and deallocation after worker thread exit, `>= 4 KiB` immediate peak vs `< 4 KiB`
//! span-end sampling, and `peak_during`.

use std::sync::Mutex;

use cav_prof_alloc::{
    __advance_next_slot_for_test, __raw_shard_counters_for_test, Counting, LARGE_BLOCK_BYTES, live, peak,
    peak_during, reset_peak, sample_peak, snapshot, thread_counters, thread_full_counters,
};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn alloc_zeroed_realloc_and_per_thread_counters_are_exact() {
    let _g = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // Warm up thread-local CRT/std structures (`std::thread::current`, formatting, snapshot,
    // initial Vec shard) inside a dedicated thread and defer formatted assertions until after the
    // outer `after.live_bytes == before.live_bytes` snapshot so lazy 144-byte Windows TLS init
    // never contaminates the live-byte delta.
    std::thread::spawn(|| {
        let _ = std::thread::current();
        let _ = std::hint::black_box(format!("{:?}", snapshot()));
        drop(std::hint::black_box(vec![0u8; 64]));

        let before = snapshot();
        let baseline_live = before.live_bytes as usize;
        let full_before = thread_full_counters();
        let (b0, c0) = thread_counters();

        // 1. `alloc` + `realloc` via `Vec::with_capacity` + `reserve_exact`.
        let mut buf: Vec<u8> = Vec::with_capacity(8_192);
        buf.extend(std::iter::repeat_n(0x5au8, 8_192));
        let (b1, c1) = thread_counters();
        let live_after_alloc = live();

        // Grow via `realloc` (`8 KiB` -> `32 KiB`).
        buf.reserve_exact(24_576);
        let cap_after_grow = buf.capacity();
        let live_after_grow = live();
        let full = thread_full_counters();

        // 2. `alloc_zeroed` via `vec![0u8; n]`.
        let zeroed = std::hint::black_box(vec![0u8; 16_384]);
        let all_zero = zeroed.iter().all(|&x| x == 0);
        let live_after_zeroed = live();

        drop(zeroed);
        drop(buf);
        let after = snapshot();
        let full_after = thread_full_counters();

        assert_eq!(b1 - b0, 8_192);
        assert_eq!(c1 - c0, 1);
        assert_eq!(live_after_alloc - baseline_live, 8_192);
        assert!(cap_after_grow >= 32_768);
        assert_eq!(live_after_grow - baseline_live, cap_after_grow);
        assert!(full.alloc_count >= c0 + 2 && full.free_count >= 1);
        assert!(all_zero);
        assert_eq!(live_after_zeroed - baseline_live, cap_after_grow + 16_384);
        assert_eq!(
            full_after.alloc_bytes - full_before.alloc_bytes,
            full_after.free_bytes - full_before.free_bytes
        );
        assert_eq!(after.live_bytes, before.live_bytes, "all live bytes returned after dealloc");
    })
    .join()
    .expect("allocator_behaviour worker thread");
}

#[test]
fn cross_thread_dealloc_and_short_lived_thread_exit_preserve_exact_live_bytes() {
    let _g = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let before = live();

    // Allocate both `< 4 KiB` (small-shard path) and `>= 4 KiB` blocks on 8 short-lived OS threads,
    // send ownership to the main thread, wait for all 8 worker threads to exit completely, and
    // verify `live()` is exact before and after freeing on the main thread.
    let mut transferred: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(8);
    let cap_base = live();
    let handles: Vec<_> = (0..8)
        .map(|i| {
            std::thread::spawn(move || {
                let mut small = Vec::with_capacity(512);
                small.resize(512, i as u8);
                let mut large = Vec::with_capacity(12_288);
                large.resize(12_288, (i + 1) as u8);
                (small, large)
            })
        })
        .collect();

    for h in handles {
        transferred.push(h.join().expect("worker joined"));
    }

    let expected_held: usize = transferred.iter().map(|(s, l)| s.capacity() + l.capacity()).sum();
    assert_eq!(expected_held, 8 * (512 + 12_288));
    assert_eq!(
        live() - cap_base,
        expected_held,
        "short-lived worker shards must retain exact bytes after thread exit"
    );

    // Free on the main thread (different shard from every exited worker!).
    drop(transferred);
    assert_eq!(live(), before, "cross-thread dealloc must cancel worker allocs to the byte");

    // Control: keeping one worker's 12 KiB buffer shows +12,288 live bytes.
    let leaked_ctrl = std::thread::spawn(|| vec![7u8; 12_288]).join().unwrap();
    assert_eq!(live() - before, 12_288);
    drop(leaked_ctrl);
    assert_eq!(live(), before);
}

#[test]
fn large_blocks_update_peak_immediately_and_small_blocks_sample_at_span_end_or_peak_during() {
    let _g = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let base = reset_peak();
    assert_eq!(LARGE_BLOCK_BYTES, 4096);

    // Large block (`64 KiB >= 4 KiB`) updates peak even if freed before `peak()` is read.
    {
        let big = std::hint::black_box(vec![1u8; 65_536]);
        assert_eq!(big.len(), 65_536);
    }
    let observed_peak = peak().saturating_sub(base);
    assert!(observed_peak >= 65_536, "64 KiB block must update global peak immediately: {observed_peak}");

    // Small block (`1,024 B < 4 KiB`) sampled explicitly via `sample_peak()` while open is seen.
    let base2 = reset_peak();
    {
        let small = std::hint::black_box(vec![2u8; 1_024]);
        let sampled = sample_peak().saturating_sub(base2);
        assert!(sampled >= 1_024, "sample_peak() while small block is live must record it: {sampled}");
        drop(small);
    }
    assert_eq!(live(), base2);

    // And `peak_during` captures transient `< 4 KiB` blocks even without an explicit `sample_peak()`.
    let (sum, transient_small_peak) = peak_during(|| {
        let tiny = std::hint::black_box(vec![3u8; 1_536]);
        tiny.iter().map(|&b| usize::from(b)).sum::<usize>()
    });
    assert_eq!(sum, 3 * 1_536);
    assert!(
        transient_small_peak >= 1_536,
        "peak_during must catch < 4 KiB transient: {transient_small_peak}"
    );

    let snap = snapshot();
    assert!(snap.total_allocated_bytes >= snap.live_bytes);
    assert!(snap.peak_bytes >= snap.live_bytes);
    assert_eq!(snap.large_block_bytes, 4096);

    // M2: shrinking `realloc` (`shrink_to_fit`) must dealloc old size before allocing new size so
    // `peak()` does NOT jump to `old_cap + new_cap`.
    let mut shrinkable: Vec<u8> = Vec::with_capacity(65_536);
    shrinkable.extend(std::iter::repeat_n(0x11u8, 8_192));
    let peak_before_shrink = reset_peak();
    shrinkable.shrink_to_fit();
    assert_eq!(shrinkable.capacity(), 8_192);
    let peak_after_shrink = peak();
    assert_eq!(
        peak_after_shrink, peak_before_shrink,
        "shrinking realloc must not spike peak above pre-shrink live ({peak_after_shrink} vs {peak_before_shrink})"
    );
    drop(shrinkable);
}

#[test]
fn overflow_past_2048_threads_and_65536_slots_keeps_per_thread_counters_isolated() {
    let _g = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let live_before = live();

    // Spawn 2,112 real short-lived OS threads (> 2,048 shard table size) in bounded batches of 64.
    // Every thread, including those that land on `SHARED_SHARD`, must see exactly its own
    // `(2_048 B, 1)` delta around the measured `Vec`. Deltas, not absolutes: the runtime may
    // allocate on a new thread (std does on Linux), and `Counting` rightly counts that.
    let mut overflow_threads_seen = 0usize;
    let mut control_raw_shard_contaminated = 0usize;
    for _batch in 0..33 {
        let handles: Vec<_> = (0..64)
            .map(|_| {
                std::thread::spawn(|| {
                    let before = thread_full_counters();
                    let v: Vec<u8> = std::hint::black_box(Vec::with_capacity(2_048));
                    let after = thread_full_counters();
                    let (slot, raw_shard_bytes, _) = __raw_shard_counters_for_test();
                    drop(v);
                    let after_drop = thread_full_counters();
                    (before, after, after_drop, slot, raw_shard_bytes)
                })
            })
            .collect();
        for h in handles {
            let (before, after, after_drop, slot, raw_b) = h.join().expect("joined");
            assert_eq!(after.alloc_bytes - before.alloc_bytes, 2_048, "alloc_bytes delta on slot {slot}");
            assert_eq!(after.alloc_count - before.alloc_count, 1, "alloc_count delta on slot {slot}");
            assert_eq!(after_drop.free_bytes - after.free_bytes, 2_048, "free_bytes delta on slot {slot}");
            assert_eq!(after_drop.free_count - after.free_count, 1, "free_count delta on slot {slot}");
            if slot == 2047 {
                overflow_threads_seen += 1;
                // Control: the shared shard has accumulated far more than this thread's own
                // 2,048 B plus whatever the runtime allocated, so reading it raw (the old
                // behaviour) would mis-attribute other threads' bytes.
                if raw_b >= 2 * 2_048 + after.alloc_bytes {
                    control_raw_shard_contaminated += 1;
                }
            }
        }
    }
    assert!(
        overflow_threads_seen >= 60,
        "expected >= 60 threads on SHARED_SHARD (slot 2047), got {overflow_threads_seen}"
    );
    assert!(
        control_raw_shard_contaminated >= 50,
        "control arm: raw SHARED_SHARD must accumulate across overflow threads, got {control_raw_shard_contaminated}"
    );
    assert_eq!(live(), live_before, "all 2,112 threads' allocations freed cleanly");

    // B2(a): put `NEXT_SLOT` at an exact value just past a 16-bit wrap, so that a `u16` counter
    // would hand the next thread a low exclusive slot (`5`), which belongs to a long-lived thread.
    // Mutant used to check this arm: masking `NEXT_SLOT` with `& 0xFFFF` in `assign_thread_slot`,
    // `flush_all_shards` and `snapshot` turns the slot assertion below red.
    let held_on_early_shard: Vec<u8> = std::hint::black_box(vec![0x42u8; 16_384]);
    let expected_live = live();
    let current = __advance_next_slot_for_test(0);
    let to_wrap = 65_536 - (current % 65_536);
    let new_next = __advance_next_slot_for_test(to_wrap + 5);
    assert_eq!(new_next % 65_536, 5, "the next thread's raw index is 5 modulo 65,536");
    assert!(new_next >= 65_536, "counter is past the 16-bit range");

    let (post_wrap_slot, post_wrap_tb) = std::thread::spawn(|| {
        let b: Vec<u8> = std::hint::black_box(vec![9u8; 1_024]);
        let (tb, tc) = thread_counters();
        let (slot, _, _) = __raw_shard_counters_for_test();
        drop(b);
        assert_eq!(tc, 1);
        (slot, tb)
    })
    .join()
    .unwrap();
    assert_eq!(post_wrap_slot, 2047, "threads after 65,536 must stay on SHARED_SHARD, never wrap to 0..2046");
    assert_eq!(post_wrap_tb, 1_024);
    assert_eq!(live(), expected_live, "flush_all_shards must still scan all 2,047 exclusive shards");
    assert_eq!(snapshot().live_bytes as usize, expected_live);
    drop(held_on_early_shard);
    assert_eq!(live(), live_before);
}
