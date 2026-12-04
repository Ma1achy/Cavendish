//! Verifies per-span `alloc_bytes` and `alloc_count` tracking (`docs/research/profiler.md` §4.1)
//! across nested spans, worker threads, and the 512-frame ring, with control arms.

use cav_memtest::{
    Counting, snapshot as raw_alloc_snapshot, thread_counters, thread_counters_and_sample_peak,
};
use cav_prof::{AllocHooks, AllocatorSnapshot, State};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn ensure_hooks_installed() {
    cav_prof::install_alloc_hooks(AllocHooks {
        thread_enter: thread_counters,
        thread_exit: thread_counters_and_sample_peak,
        snapshot: || {
            let s = raw_alloc_snapshot();
            AllocatorSnapshot {
                live_bytes: s.live_bytes,
                peak_bytes: s.peak_bytes,
                alloc_count: s.alloc_count,
                total_allocated_bytes: s.total_allocated_bytes,
                free_count: s.free_count,
                total_freed_bytes: s.total_freed_bytes,
            }
        },
    });
}

#[cfg(feature = "prof")]
#[test]
fn spans_capture_per_thread_alloc_bytes_and_counts_and_sample_small_peak() {
    use cav_memtest::{live, peak, reset_peak};
    use std::sync::Mutex;

    static SERIAL: Mutex<()> = Mutex::new(());
    let _g = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    ensure_hooks_installed();

    let run_once = |held_small: &mut Option<Vec<u8>>| {
        cav_prof::with_state(State::Detail, || {
            cav_prof::begin_frame();
            {
                cav_prof::span!(L0, "test_alloc.outer");
                let a: Vec<u8> = std::hint::black_box(Vec::with_capacity(4_096));
                {
                    cav_prof::span!(L1, "test_alloc.inner");
                    let b: Vec<u8> = std::hint::black_box(Vec::with_capacity(2_048));
                    // Keep `b` (`2 KiB < 4 KiB`) alive across `inner` span exit so span-end sampling
                    // folds it into `PEAK_BYTES`.
                    *held_small = Some(b);
                }
                // Worker thread allocations must be attributed to the worker's own span, NOT added to
                // the main thread's `test_alloc.outer`!
                let ctx = cav_prof::context();
                std::thread::spawn(move || {
                    let _adopt = cav_prof::adopt(ctx);
                    cav_prof::span!(L1, "test_alloc.worker");
                    let w: Vec<u8> = std::hint::black_box(Vec::with_capacity(16_384));
                    assert_eq!(w.capacity(), 16_384);
                })
                .join()
                .unwrap();
                assert_eq!(a.capacity(), 4_096);
            }
            cav_prof::end_frame();
        });
    };

    // Warm callsite histograms and frame-ring slots once, then reset so `baseline` measures a
    // steady-state run with zero new static registry growth (except the spawned thread's name entry).
    let mut warm_hold = None;
    run_once(&mut warm_hold);
    drop(warm_hold);

    cav_prof::reset();
    let reg_before = cav_prof::registry_resident_bytes();
    let baseline = reset_peak();

    let mut held_small = None;
    run_once(&mut held_small);

    // Span-end sampling folded the 2 KiB small block into global peak while `held_small` was live.
    assert!(peak().saturating_sub(baseline) >= 2_048);
    drop(held_small);
    let reg_growth = cav_prof::registry_resident_bytes().saturating_sub(reg_before);
    assert!(
        live().abs_diff(baseline + reg_growth) <= 128,
        "live={} vs baseline={} + reg_growth={}",
        live(),
        baseline,
        reg_growth
    );

    let snap = cav_prof::snapshot();
    let alloc_snap = snap.allocator.expect("allocator snapshot populated");
    assert!(alloc_snap.total_allocated_bytes >= 4_096 + 2_048 + 16_384);

    let find = |name: &str| {
        snap.spans.iter().find(|s| s.meta.name == name).unwrap_or_else(|| panic!("missing span {name}"))
    };
    let inner = find("test_alloc.inner");
    let outer = find("test_alloc.outer");
    let worker = find("test_alloc.worker");

    assert_eq!(inner.alloc_bytes, 2_048, "inner span allocated exactly 2,048 B: {inner:?}");
    assert_eq!(inner.alloc_count, 1, "inner span made 1 allocation: {inner:?}");

    // `outer` encloses `inner` on the same thread (`4,096 + 2,048 = 6,144` plus any tiny thread
    // spawn descriptor, strictly `< 16,384`, proving worker's 16 KiB was isolated to its own thread).
    assert!(
        outer.alloc_bytes >= 6_144 && outer.alloc_bytes < 16_384,
        "outer span must include same-thread children and exclude worker's 16 KiB: {outer:?}"
    );
    assert!(outer.alloc_count >= 2);
    assert_eq!(worker.alloc_bytes, 16_384, "worker span allocated 16,384 B: {worker:?}");
    assert_eq!(worker.alloc_count, 1);

    // Frame ring sidecar `span_allocs` aligns 1:1 with `spans`.
    assert_eq!(snap.frames.len(), 1);
    let f = &snap.frames[0];
    assert_eq!(f.spans.len(), f.span_allocs.len());
    assert!(f.span_allocs.iter().any(|sa| sa.alloc_bytes == 2_048 && sa.alloc_count == 1));
    assert!(f.span_allocs.iter().any(|sa| sa.alloc_bytes == 16_384 && sa.alloc_count == 1));

    // Control arm: a span that performs zero heap allocations records `0` bytes and `0` count.
    cav_prof::with_state(State::Spans, || {
        cav_prof::span!(L1, "test_alloc.zero_control");
        let mut stack_acc = 0u64;
        for i in 0..64 {
            stack_acc = stack_acc.wrapping_add(std::hint::black_box(i));
        }
        assert!(stack_acc > 0);
    });
    let snap2 = cav_prof::snapshot();
    let zero_ctrl =
        snap2.spans.iter().find(|s| s.meta.name == "test_alloc.zero_control").expect("zero_control span");
    assert_eq!(zero_ctrl.alloc_bytes, 0);
    assert_eq!(zero_ctrl.alloc_count, 0);
}

#[cfg(not(feature = "prof"))]
#[test]
fn spans_and_allocator_compile_to_empty_noops_without_prof_feature() {
    ensure_hooks_installed();
    cav_prof::with_state(State::Detail, || {
        cav_prof::begin_frame();
        {
            cav_prof::span!(L0, "disabled_prof.span");
            let v: Vec<u8> = std::hint::black_box(vec![1u8; 4_096]);
            assert_eq!(v.len(), 4_096);
        }
        cav_prof::end_frame();
    });
    let snap = cav_prof::snapshot();
    assert!(snap.allocator.is_none(), "snapshot().allocator must be None when `prof` is disabled");
    assert!(snap.spans.is_empty(), "snapshot().spans must be empty when `prof` is disabled");
    assert!(snap.frames.is_empty(), "snapshot().frames must be empty when `prof` is disabled");
}
