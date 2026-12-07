//! Pre-written memory profiler exits `PR-M1`, `PR-M2a`, `PR-M2b`, and `PR-M4` with failing and
//! non-tripping control arms (`docs/research/profiler.md` §§4.1–4.3, 11).

use std::hint::black_box;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use cav_core::Vec3;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_engine::Engine;
use cav_engine::forward::Forward;
use cav_engine::history::{Edit, History, Step};
use cav_engine::voxels::Voxels;
use cav_engine::world::{Caps, Streaming, WorldSave};
use cav_memtest::{
    Counting, bench_record_pair, live, reset_peak, snapshot, with_counting_bypassed, with_planted_contention,
};
use cav_prof::memory::{
    BUDGETS_RON, BudgetState, BudgetTable, CapSpec, LeakCycleSample, MemoryLedger, check_owner_honesty,
    evaluate_leak_cycles, planted_leak_bytes_per_cycle, sub_threshold_leak_bytes_per_cycle,
};
use cav_prof::overhead::{ArithmeticBound, PairedVerdict, evaluate_paired_runs};
use cav_render::scene::{body_mesh_cache_memory, drawables_with, reset_body_mesh_cache_heap};
use cav_render::world::WorldGpu;
use cav_sim::voxel_view::{BodyDraw, Colouring, LeafField, Look, Overlay, voxel_frame_drawn};
use cav_sim::world::World;
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::world::octree::Octree;
use cav_sim::world::store::WorldStore;
use cav_sim::{BodySpec, DrawStyle, Motion, PaneContent, SceneSpec, ShapeKind, ShapeSpec, ViewSpec, dev};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

static SERIAL: Mutex<()> = Mutex::new(());

fn lock_serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Builds a fast, deterministic scene whose resident `Engine` heap is `~90–115 MiB` (`>= 45 MiB`
/// so `1/3 * Gate B` = `~85 KiB / cycle` lies strictly below both Gate A `0.25 % * live_1` and
/// Gate B `256 KiB / cycle` per `docs/research/profiler.md` §4.3).
///
/// Static floor + static world read once per tower and populate `2 × 650,000 = 1,300,000` shots in
/// `< 20 ms`.
fn neutral_large_scene() -> SceneSpec {
    let mut spec = dev::world_box();
    spec.array.towers.truncate(2);
    // Default `cycle = 2.0 s > 2T = 1.46 s`: `1_300_000 s / 2.0 s = 650,000` shots/tower * 2 towers
    // = `1,300,000` values (`~100 MiB` across `Shots` + `Contribution` + `Signal`, well within
    // `MAX_SHOTS` and `FORWARD_STORE_BYTES`).
    spec.duration = 1_300_000.0;
    if let Some(world) = &mut spec.world {
        world.read.tolerance = 5e-2;
    }
    spec
}

// ============================================================================
// PR-M1: Counting allocator overhead (`<= 1 %`) + extra-atomic contention control
// ============================================================================

fn paired_record_ns(iters: u64, trials: usize, size: usize, planted: bool) -> f64 {
    let mut diffs = Vec::with_capacity(trials);
    for t in 0..trials {
        let run_bare = || {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                acc ^= black_box((i as usize).wrapping_add(size));
            }
            black_box(acc);
            (t0.elapsed().as_nanos() as f64) / (iters as f64)
        };
        let run_counted = || {
            with_planted_contention(planted, || {
                let t0 = Instant::now();
                let mut acc = 0usize;
                for i in 0..iters {
                    bench_record_pair(black_box(size));
                    acc ^= black_box((i as usize).wrapping_add(size));
                }
                black_box(acc);
                (t0.elapsed().as_nanos() as f64) / (iters as f64)
            })
        };
        let (b, c) = if t.is_multiple_of(2) {
            (run_bare(), run_counted())
        } else {
            let c = run_counted();
            (run_bare(), c)
        };
        diffs.push(c - b);
    }
    diffs.sort_by(f64::total_cmp);
    diffs[trials / 2]
}

#[test]
fn pr_m1_allocator_overhead_arithmetic_and_paired_with_contention_control() {
    let _g = lock_serial();
    let strict_wall_clock = std::env::var("CAV_PERF_STRICT").as_deref() == Ok("1");

    // Warm up a scene read once so static worker pools and lazy tables are initialised.
    let mut scene = dev::world_box();
    scene.duration = 20.0;
    if let Some(w) = &mut scene.world {
        w.read.tolerance = 1e-2;
    }
    let _ = cav_sim::read::signal(&scene).expect("warm signal");

    // 1. Count exact allocations and wall time of one uncached scene run (`cav_sim::read::signal`).
    let snap_before = snapshot();
    let t_run = Instant::now();
    let sig = cav_sim::read::signal(&scene).expect("counted signal");
    let run_wall_ns = t_run.elapsed().as_nanos() as f64;
    let snap_after = snapshot();
    black_box(sig.gradiometer.len());
    let allocs_per_run = snap_after.alloc_count.saturating_sub(snap_before.alloc_count);
    assert!(allocs_per_run >= 100, "expected real allocations during scene run, got {allocs_per_run}");

    // 2. Measure marginal `ns_per_alloc` of `Counting` (`85 %` small blocks + `15 %` large >= 4 KiB
    // blocks, matching typical engine traffic).
    let small_ns = paired_record_ns(50_000, 7, 256, false);
    let large_ns = paired_record_ns(20_000, 7, 8_192, false);
    let weighted_ns_per_alloc = 0.85 * small_ns.max(0.0) + 0.15 * large_ns.max(0.0);
    let arith = ArithmeticBound::evaluate(weighted_ns_per_alloc, allocs_per_run, run_wall_ns, 0.01);
    eprintln!(
        "PR-M1 arithmetic: small={small_ns:.2} ns, large={large_ns:.2} ns, weighted={weighted_ns_per_alloc:.2} ns * \
         {allocs_per_run} allocs / {:.2} ms = {:.4} % (bound <= 1.0 %)",
        run_wall_ns / 1e6,
        arith.share * 100.0
    );
    if strict_wall_clock {
        assert!(arith.pass, "PR-M1 arithmetic bound exceeded on strict machine: {arith:?}");
    } else {
        // Even on a noisy shared CI/dev host, uncontended sharded loads/stores stay well below 5 %.
        assert!(arith.share <= 0.05, "PR-M1 unexpectedly high even with host noise: {arith:?}");
    }

    // 3. Paired 12-pair end-to-end check on the scene run (`bypass` vs `Counting`), failing ONLY if
    // `ConfidentlyOver` (`docs/research/profiler.md` §§4.2, 6.4, 11).
    let run_scene_workload = || -> usize {
        let s = cav_sim::read::signal(&scene).expect("scene signal");
        black_box(s.gradiometer.len())
    };
    let mut clean_pairs = Vec::with_capacity(12);
    for p in 0..12usize {
        let time_a = || {
            let t0 = Instant::now();
            let c = with_counting_bypassed(true, run_scene_workload);
            black_box(c);
            t0.elapsed().as_nanos() as f64
        };
        let time_b = || {
            let t0 = Instant::now();
            let c = with_counting_bypassed(false, run_scene_workload);
            black_box(c);
            t0.elapsed().as_nanos() as f64
        };
        let pair = if p.is_multiple_of(2) {
            (time_a(), time_b())
        } else {
            let b = time_b();
            (time_a(), b)
        };
        clean_pairs.push(pair);
    }
    let clean_verdict = evaluate_paired_runs(&clean_pairs, 0.01);
    eprintln!("PR-M1 paired verdict: {clean_verdict:?}");
    if strict_wall_clock {
        assert!(
            !clean_verdict.fails_pr_p2e(),
            "PR-M1 paired end-to-end check confidently exceeded 1 %: {clean_verdict:?}"
        );
    }

    // 4. Failing control arm: deliberate extra atomic contention per allocation MUST fail `PR-M1`
    // both by arithmetic and by paired end-to-end scene comparison!
    let planted_ns = paired_record_ns(4_000, 5, 256, true);
    let planted_arith = ArithmeticBound::evaluate(planted_ns, allocs_per_run, run_wall_ns, 0.01);
    assert!(
        !planted_arith.pass,
        "PR-M1 failing control (extra atomic contention) must exceed 1 % arithmetic bound: {planted_arith:?}"
    );

    let mut planted_pairs = Vec::with_capacity(20);
    let sample_planted_pair = |p: usize| {
        let time_clean = || {
            let t0 = Instant::now();
            black_box(run_scene_workload());
            t0.elapsed().as_nanos() as f64
        };
        let time_contended = || {
            let t0 = Instant::now();
            black_box(with_planted_contention(true, run_scene_workload));
            t0.elapsed().as_nanos() as f64
        };
        if p.is_multiple_of(2) {
            (time_clean(), time_contended())
        } else {
            let b = time_contended();
            (time_clean(), b)
        }
    };
    for p in 0..12usize {
        planted_pairs.push(sample_planted_pair(p));
    }
    let mut planted_verdict = evaluate_paired_runs(&planted_pairs, 0.01);
    while matches!(planted_verdict, PairedVerdict::Unresolved { .. }) && planted_pairs.len() < 20 {
        let p = planted_pairs.len();
        planted_pairs.push(sample_planted_pair(p));
        planted_verdict = evaluate_paired_runs(&planted_pairs, 0.01);
    }
    if matches!(planted_verdict, PairedVerdict::Unresolved { .. }) && !strict_wall_clock {
        planted_pairs.clear();
        for p in 0..20 {
            planted_pairs.push(sample_planted_pair(p));
        }
        planted_verdict = evaluate_paired_runs(&planted_pairs, 0.01);
    }
    assert!(
        planted_verdict.fails_pr_p2e(),
        "PR-M1 failing control must be ConfidentlyOver 1 % in paired runs: {planted_verdict:?}"
    );
}

// ============================================================================
// PR-M2a: 8-cycle neutral leak detector (Gate A + Gate B + dynamic controls)
// ============================================================================

fn run_eight_edit_undo_cycles(
    spec: &SceneSpec,
    leak_per_cycle: impl Fn(usize, u64) -> usize,
) -> (Vec<LeakCycleSample>, u64) {
    let mut engine = Engine::new();
    engine.apply(cav_engine::Command::load(spec.clone())).unwrap();
    engine.settle(Duration::from_secs(60));

    let mut planted_hold: Vec<Vec<u8>> = Vec::new();
    let mut samples = Vec::with_capacity(8);
    let mut cycle_1_live = 0u64;

    for cycle in 1..=8 {
        // Neutral edit + undo cycle on the loaded engine: move a tower's offset slightly, settle,
        // then `Undo` back to the exact original scene and settle to quiescence.
        engine.run_line("set array.towers[0].timing.offset 0.0005").unwrap();
        engine.settle(Duration::from_secs(60));
        engine.apply(cav_engine::Command::Undo).unwrap();
        engine.settle(Duration::from_secs(60));

        if cycle == 1 {
            cycle_1_live = live() as u64;
        }
        let extra = leak_per_cycle(cycle, cycle_1_live);
        if extra > 0 {
            let mut leaked = vec![0xA5u8; extra];
            leaked[0] = cycle as u8;
            planted_hold.push(black_box(leaked));
        }

        let live_now = live() as u64;
        let mut ledger = MemoryLedger::empty();
        ledger.set_allocator(live_now, reset_peak() as u64);
        engine.memory(&mut ledger);
        samples.push(LeakCycleSample::from_ledger(cycle, live_now, &ledger));
    }
    drop(planted_hold);
    (samples, cycle_1_live)
}

#[test]
fn pr_m2a_eight_cycle_leak_detector_clean_planted_and_sub_threshold_controls() {
    let _g = lock_serial();
    let spec = neutral_large_scene();

    // 1. Clean 8-cycle edit/undo run on >= 45 MiB resident engine heap.
    let (clean_samples, live_1) = run_eight_edit_undo_cycles(&spec, |_, _| 0);
    assert!(
        live_1 >= 45 * 1024 * 1024,
        "neutral scene must have live_1 >= 45 MiB so 1/3 Gate B < Gate A; got {} MiB",
        live_1 / (1024 * 1024)
    );
    let clean_report = evaluate_leak_cycles(&clean_samples, live_1);
    eprintln!("PR-M2a clean edit/undo: {clean_report:?}");
    assert!(
        clean_report.passed,
        "clean 8-cycle neutral edit/undo must pass both Gate A and Gate B: {clean_report:?}\nsamples={clean_samples:?}"
    );

    // Also verify 8-cycle full scene load -> settle -> unload (`load void`) returns cleanly inside
    // both gates!
    let mut load_unload_samples = Vec::with_capacity(8);
    let mut load_unload_live_1 = 0u64;
    {
        let mut engine = Engine::new();
        for cycle in 1..=8 {
            engine.apply(cav_engine::Command::load(spec.clone())).unwrap();
            engine.settle(Duration::from_secs(60));
            if cycle == 1 {
                load_unload_live_1 = live() as u64;
            }
            engine.run_line("load void").unwrap();
            engine.settle(Duration::from_secs(60));
            let live_now = live() as u64;
            let mut ledger = MemoryLedger::empty();
            ledger.set_allocator(live_now, reset_peak() as u64);
            engine.memory(&mut ledger);
            load_unload_samples.push(LeakCycleSample::from_ledger(cycle, live_now, &ledger));
        }
    }
    let load_unload_report = evaluate_leak_cycles(&load_unload_samples, load_unload_live_1);
    assert!(
        load_unload_report.passed,
        "clean 8-cycle load/settle/unload must pass both gates: {load_unload_report:?}"
    );

    // 2. Failing control: planted leak sized dynamically from measured `live_1` as
    // `max(3 * 0.0025 * live_1, 768 KiB)` per cycle MUST trip BOTH Gate A and Gate B!
    let (planted_samples, planted_live_1) =
        run_eight_edit_undo_cycles(&spec, |_, l1| planted_leak_bytes_per_cycle(l1));
    let planted_report = evaluate_leak_cycles(&planted_samples, planted_live_1);
    assert!(
        !planted_report.gate_a_passed,
        "planted leak must trip Gate A (total live slope): {planted_report:?}"
    );
    assert!(
        !planted_report.gate_b_passed,
        "planted leak must trip Gate B (unaccounted slope): {planted_report:?}"
    );
    assert!(!planted_report.passed);

    // 3. Non-tripping control: planted leak of 1/3 Gate B (`~85 KiB / cycle`) must NOT trip either
    // gate (confirming the detector is not hair-trigger).
    let sub_bytes = sub_threshold_leak_bytes_per_cycle();
    let (sub_samples, sub_live_1) = run_eight_edit_undo_cycles(&spec, |_, _| sub_bytes);
    let sub_report = evaluate_leak_cycles(&sub_samples, sub_live_1);
    assert!(
        sub_report.gate_a_passed && sub_report.gate_b_passed && sub_report.passed,
        "1/3 Gate B (~85 KiB/cycle) control must NOT trip: {sub_report:?}"
    );
}

// ============================================================================
// PR-M2b: Independent owner honesty (`<= 10 %` vs `Counting`) + 20 % omission control
// ============================================================================

fn build_multi_chunk_world() -> SceneSpec {
    let mut spec = dev::world_box();
    if let Some(w) = &mut spec.world {
        w.pitch = 0.125;
        w.pieces.push(cav_sim::world::PieceSpec {
            label: "annex".into(),
            material: 0,
            kind: cav_sim::world::PieceKind::Box { centre: [12.0, -8.0, -4.0], size: [16.0, 16.0, 8.0] },
        });
        w.pieces.push(cav_sim::world::PieceSpec {
            label: "plinth".into(),
            material: 0,
            kind: cav_sim::world::PieceKind::Box { centre: [-14.0, 10.0, -3.0], size: [14.0, 14.0, 6.0] },
        });
    }
    spec
}

#[test]
fn pr_m2b_independent_owner_honesty_within_ten_percent_and_twenty_percent_control() {
    let _g = lock_serial();
    let world_scene = build_multi_chunk_world();
    let world_spec = world_scene.world.as_ref().unwrap().clone();
    let compiled_world = World::new(&world_spec);

    // Warm both the global rayon pool (`read_world_in`) and main-thread 1-worker path (`build_on(1)`)
    // once before measuring isolated single-owner heap deltas in Nextest's fresh per-test process.
    let warm_readers = cav_sim::read::Readers::new(&world_scene);
    let warm_readouts = vec![0.0; world_scene.array.towers.len()];
    drop(
        cav_sim::world::read_world_in(
            &WorldStore::new(0),
            &world_scene,
            &warm_readers,
            &warm_readouts,
            &|| false,
        )
        .unwrap(),
    );
    drop(Octree::build_on(1, &compiled_world, &|| false).unwrap());

    // 1. Octree built alone.
    {
        let before = live();
        let octree =
            Octree::build_on(1, &compiled_world, &|| false).expect("octree build").expect("non-empty octree");
        let after = live();
        let actual = after.saturating_sub(before) as u64;
        let mut ledger = MemoryLedger::empty();
        octree.memory(&mut ledger);
        let check = check_owner_honesty("octree", actual, ledger.owners_total_bytes());
        eprintln!("PR-M2b {check:?}");
        assert!(check.allocator_bytes > 50_000 && check.passed, "PR-M2b octree failed: {check:?}");
    }

    // 2. WorldStore (`Octree` + `ChunkTree`s + `TowerRead`s) built alone.
    {
        let mut read_scene = world_scene.clone();
        read_scene.world.as_mut().unwrap().read.tolerance = 1e-3;
        let readers = cav_sim::read::Readers::new(&read_scene);
        let readouts = vec![0.0; read_scene.array.towers.len()];
        let before = live();
        let store = WorldStore::new(128 << 20);
        let _ = cav_sim::world::read_world_in(&store, &read_scene, &readers, &readouts, &|| false)
            .expect("world read");
        let after = live();
        let actual = after.saturating_sub(before) as u64;
        let mut ledger = MemoryLedger::empty();
        store.memory(&mut ledger);
        let check = check_owner_honesty("world_store", actual, ledger.owners_total_bytes());
        eprintln!("PR-M2b {check:?}");
        assert!(check.allocator_bytes > 100_000 && check.passed, "PR-M2b world_store failed: {check:?}");
    }

    // 3. Streaming resident chunks + bricks built alone.
    {
        let views = [ViewSpec::home(&world_scene)];
        let contents = [PaneContent::Scene];
        let before = live();
        let mut streaming = Streaming::with_caps(Caps { resident: 8_192, bytes: 64 << 20 });
        streaming.refresh(&world_scene, &views, &contents);
        while streaming.pending() > 0 {
            let _ = streaming.step(256, 1_000.0);
        }
        let after = live();
        let actual = after.saturating_sub(before) as u64;
        let mut ledger = MemoryLedger::empty();
        streaming.memory(&mut ledger);
        let check = check_owner_honesty("streaming", actual, ledger.owners_total_bytes());
        eprintln!("PR-M2b {check:?}");
        assert!(check.allocator_bytes > 16_000 && check.passed, "PR-M2b streaming failed: {check:?}");
    }

    // 4. BodyMeshCache built alone (`mesh_cache.body`).
    {
        let mut sphere_scene = dev::void();
        let shape = ShapeSpec::new(ShapeKind::Sphere { radius: 0.45 }, 0.015, 2);
        sphere_scene.bodies.push(BodySpec::shaped(
            "dense_ball",
            40.0,
            shape.clone(),
            Motion::Static { position: [2.0, 0.0, 2.0] },
        ));
        let tree = Arc::new(shape.tree(40.0, &sphere_scene.materials).unwrap());
        let trees = vec![Some(tree)];
        let look = Look {
            colouring: Colouring { field: LeafField::Material, tower: 0 },
            overlay: Overlay::default(),
            cutting: None,
            draw: BodyDraw::Voxels,
        };
        let vf = voxel_frame_drawn(&sphere_scene, &trees, &[], look, 0.0);
        // Warm thread-local `BodyMesherScratch` once, then drop the cache heap completely before
        // measuring `BODY_MESH_CACHE` construction alone.
        drop(drawables_with(&sphere_scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&vf)));
        reset_body_mesh_cache_heap();
        let before = live();
        let d = drawables_with(&sphere_scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&vf));
        drop(d);
        let after = live();
        let actual = after.saturating_sub(before) as u64;
        let mut ledger = MemoryLedger::empty();
        body_mesh_cache_memory(&mut ledger);
        let check = check_owner_honesty("mesh_cache.body", actual, ledger.owners_total_bytes());
        eprintln!("PR-M2b {check:?}");
        assert!(check.allocator_bytes > 8_000 && check.passed, "PR-M2b mesh_cache.body failed: {check:?}");
        reset_body_mesh_cache_heap();
    }

    // 5. Signal / Forward arrays built alone (`forward`).
    {
        let mut sig_scene = dev::point();
        sig_scene.duration = 400_000.0; // 5 towers * 200,000 shots at 2.0 s cycle = 1,000,000 values
        let before = live();
        let signal = cav_sim::read::signal(&sig_scene).expect("signal");
        let after = live();
        let actual = after.saturating_sub(before) as u64;
        let mut ledger = MemoryLedger::empty();
        signal.memory(&mut ledger);
        let check = check_owner_honesty("forward.signal", actual, ledger.owners_total_bytes());
        eprintln!("PR-M2b {check:?}");
        assert!(
            check.allocator_bytes > 10_000_000 && check.passed,
            "PR-M2b forward.signal failed: {check:?}"
        );
    }

    // 6. WorldSave packed region store built alone (`world_save`).
    {
        let before = live();
        let saved = WorldSave::from_world(&compiled_world).expect("world_save");
        let after = live();
        let actual = after.saturating_sub(before) as u64;
        let mut ledger = MemoryLedger::empty();
        saved.memory(&mut ledger);
        let check = check_owner_honesty("world_save", actual, ledger.owners_total_bytes());
        eprintln!("PR-M2b {check:?}");
        assert!(check.allocator_bytes > 8_000 && check.passed, "PR-M2b world_save failed: {check:?}");
    }

    // 7. Voxels (`voxels.trees` + `voxels.occupancy`) built alone.
    {
        let mut vox_scene = dev::void();
        let shape = ShapeSpec::new(ShapeKind::Sphere { radius: 0.4 }, 0.02, 2);
        vox_scene.bodies.push(BodySpec::shaped(
            "vox_body",
            25.0,
            shape,
            Motion::Static { position: [2.0, 0.0, 2.0] },
        ));
        let views = [ViewSpec::home(&vox_scene)];
        let before = live();
        let mut voxels = Voxels::default();
        let _ = voxels.refresh(&vox_scene, 0.0, &views);
        let _ = voxels.occupancy(0);
        let after = live();
        let actual = after.saturating_sub(before) as u64;
        let mut ledger = MemoryLedger::empty();
        voxels.memory(&mut ledger);
        let check = check_owner_honesty("voxels", actual, ledger.owners_total_bytes());
        eprintln!("PR-M2b {check:?}");
        assert!(check.allocator_bytes > 8_000 && check.passed, "PR-M2b voxels failed: {check:?}");
    }

    // 8. Failing control: an owner report omitting a `Vec` of >= 20 % of the structure MUST fail!
    {
        let before = live();
        let part_a: Vec<u64> = black_box(vec![1u64; 100_000]); // 800 KB (80 %)
        let omitted_part_b: Vec<u64> = black_box(vec![2u64; 25_000]); // 200 KB (20 %)
        let after = live();
        let actual = after.saturating_sub(before) as u64;
        let dishonest_report = (part_a.capacity() * size_of::<u64>()) as u64;
        let dishonest_check = check_owner_honesty("dishonest_20pct_omitted", actual, dishonest_report);
        assert!(
            !dishonest_check.passed && dishonest_check.rel_error >= 0.19,
            "PR-M2b control omitting a 20 % Vec must fail: {dishonest_check:?}"
        );
        drop((part_a, omitted_part_b));
    }

    // Touch WorldGpu::memory on empty CPU state to ensure zero-GPU construction reports cleanly too.
    let mut wg_ledger = MemoryLedger::empty();
    let wg = WorldGpu::default();
    wg.memory(&mut wg_ledger);
    assert_eq!(wg_ledger.owner("mesh_cache.world").unwrap().resident_bytes, 0);

    // Ensure unused helper imports stay exercised cleanly.
    let _ = (
        WorldGrid { origin: Vec3::ZERO, pitch: 1.0, supersample: 1 },
        ChunkKey::new(0, 0, 0),
        Brick::WORDS,
        size_of::<ChunkCells>(),
        size_of::<WorldFrame>(),
    );
}

// ============================================================================
// PR-M4: Single-source-of-truth `Caps` + `budgets.ron` round-trip + 1 B control
// ============================================================================

#[derive(Debug, serde::Deserialize)]
enum RonCapSpec {
    Owner,
    Fixed(u64),
}

#[derive(Debug, serde::Deserialize)]
struct RonBudgetEntry {
    name: String,
    cap: RonCapSpec,
    warn_fraction: f64,
}

#[derive(Debug, serde::Deserialize)]
struct RonBudgetFile {
    entries: Vec<RonBudgetEntry>,
}

#[test]
fn pr_m4_caps_are_single_source_of_truth_and_budgets_ron_flags_over_warn_ok() {
    let _g = lock_serial();

    // 1. Verify `crates/cav-prof/budgets.ron` parses identically through canonical `ron::from_str`
    // and `BudgetTable::builtin()`.
    let ron_parsed: RonBudgetFile =
        ron::from_str(BUDGETS_RON).expect("budgets.ron must deserialise with ron::from_str");
    let builtin = BudgetTable::builtin();
    assert_eq!(ron_parsed.entries.len(), builtin.entries().len());
    for (r, b) in ron_parsed.entries.iter().zip(builtin.entries()) {
        assert_eq!(r.name, b.name);
        assert!((r.warn_fraction - b.warn_fraction).abs() < 1e-12);
        match (&r.cap, b.cap) {
            (RonCapSpec::Owner, CapSpec::Owner) => {}
            (RonCapSpec::Fixed(a), CapSpec::Fixed(c)) => assert_eq!(*a, c),
            other => panic!("cap mismatch for {}: {other:?}", r.name),
        }
    }

    // 2. Construct owners with distinct custom `Caps` / byte budgets; `BudgetTable::builtin()` must
    // surface those exact caps without modifying `budgets.ron` (`CapSpec::Owner` = single source).
    let custom_stream = Streaming::with_caps(Caps { resident: 512, bytes: 12_345_678 });
    let custom_ws = WorldStore::new(23_456_789);
    let custom_save =
        WorldSave::with_cap(WorldGrid { origin: Vec3::ZERO, pitch: 1.0, supersample: 1 }, 34_567_890);
    let custom_voxels = Voxels::with_budgets(45_678_901, 5_678_901);
    let mut custom_history = History::with_budget(6_789_012);
    custom_history.edited(Step {
        undo: Edit::Put { path: "duration".into(), value: serde_json::json!(10.0) },
        redo: Edit::Put { path: "duration".into(), value: serde_json::json!(20.0) },
    });
    let forward = Forward::new();

    let mut ledger = MemoryLedger::empty();
    custom_stream.memory(&mut ledger);
    custom_ws.memory(&mut ledger);
    custom_save.memory(&mut ledger);
    custom_voxels.memory(&mut ledger);
    custom_history.memory(&mut ledger);
    forward.memory(&mut ledger);

    let statuses = builtin.check(&ledger);
    let cap_of = |name: &str| {
        statuses.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("missing status {name}"))
    };
    assert_eq!(cap_of("streaming").cap_bytes, Some(12_345_678));
    assert_eq!(cap_of("world_store").cap_bytes, Some(23_456_789));
    assert_eq!(cap_of("world_save").cap_bytes, Some(34_567_890));
    assert_eq!(cap_of("voxels.trees").cap_bytes, Some(45_678_901));
    assert_eq!(cap_of("voxels.occupancy").cap_bytes, Some(5_678_901));
    assert_eq!(cap_of("history").cap_bytes, Some(6_789_012));
    assert_eq!(cap_of("history").state, BudgetState::Ok);

    // 3. Control arm (`PR-M4`): setting a cap to `1` byte (both via `History::with_budget(1)` AND
    // via `BudgetTable::with_cap_override("history", 1)`) reports `BudgetState::Over`!
    let mut tiny_history = History::with_budget(1);
    tiny_history.edited(Step {
        undo: Edit::Put { path: "duration".into(), value: serde_json::json!(10.0) },
        redo: Edit::Put { path: "duration".into(), value: serde_json::json!(20.0) },
    });
    let mut tiny_ledger = MemoryLedger::empty();
    tiny_history.memory(&mut tiny_ledger);
    let tiny_statuses = builtin.check(&tiny_ledger);
    let st_tiny = tiny_statuses.iter().find(|s| s.name == "history").unwrap();
    assert_eq!(st_tiny.cap_bytes, Some(1));
    assert_eq!(st_tiny.state, BudgetState::Over, "1-byte owner cap must report Over: {st_tiny:?}");

    let overridden = builtin.with_cap_override("forward", 1).check(&ledger);
    let st_fwd = overridden.iter().find(|s| s.name == "forward").unwrap();
    assert_eq!(st_fwd.state, BudgetState::Over, "1-byte budget override must report Over: {st_fwd:?}");
}
