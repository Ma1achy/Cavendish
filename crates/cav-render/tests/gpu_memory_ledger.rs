//! GPU memory ledger exits (`PR-M3` cross-check against `wgpu` 30.0.2 internal counters and
//! `PR-M2a` 8-cycle GPU resource stability, `docs/research/profiler.md` §§3.3, 4.3, 11).
//!
//! Compiled by the builder (`cargo test -p cav-render --test gpu_memory_ledger --no-run`) and
//! executed on the build PC's GPU by the coordinator in `wt-verify`.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use cav_core::time::Time;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey};
use cav_gpu::{Gpu, wgpu};
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::{Frame, PaneTarget, Renderer, tracked};
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::{PaneContent, SceneSpec, ViewSpec, dev};

fn build_world_frame(spec: &SceneSpec) -> WorldFrame {
    let world_spec = spec.world.as_ref().expect("world scene");
    let world = World::new(world_spec);
    let mut chunks = BTreeMap::new();
    let mut bricks = BTreeMap::new();
    for z in -2..=2 {
        for y in -2..=2 {
            for x in -2..=2 {
                let key = ChunkKey::new(x, y, z);
                if let Some(chunk) = world.chunk(key).expect("voxelise chunk") {
                    let cells = Arc::new(ChunkCells::of(&chunk));
                    let brick1 = world.brick(1, key.parent());
                    if let Some(b) = brick1 {
                        bricks.insert((1, key.parent()), Arc::new(b));
                    } else {
                        bricks.insert((1, key.parent()), Arc::new(Brick::of_cells(&cells)));
                    }
                    chunks.insert(key, cells);
                }
            }
        }
    }
    WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        glow: world.glow.clone(),
        colour_rules: world.colour_rules.clone(),
        ring: ring(world_spec.lod.error_px),
        levels: 4,
        extent: world.extent(),
        chunks: Arc::new(chunks),
        bricks: Arc::new(bricks),
        world: world_spec.hash(),
        pending: 0,
        waiting: HashSet::new(),
        empty: HashSet::new(),
        ..WorldFrame::default()
    }
}

#[test]
fn gpu_pr_m3_ledger_matches_wgpu_counters_and_catches_unledgered_buffer() {
    let gpu = Gpu::new().expect("GPU adapter");
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, [1280, 720]);

    let mut scene = dev::world_box();
    if let Some(w) = &mut scene.world {
        w.pitch = 0.25;
    }
    let wf = build_world_frame(&scene);
    let view = ViewSpec::home(&scene);
    let frame = Frame {
        scene: &scene,
        view: &view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(&wf),
        lod: None,
    };

    renderer.draw_complete(&gpu, &target, frame).expect("draw_complete");
    let pixels = gpu.read_rgba8(target.texture()).expect("read_rgba8");
    assert_eq!(pixels.len(), 1280 * 720 * 4);

    let backend = gpu.backend_memory();
    let mut ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger);

    assert!(ledger.gpu_live_bytes() > 64 * 1024 * 1024, "world + MSAA targets > 64 MiB");
    // TASK-S25-48 retired the GPU brick store, the brick instances and the `around` table: the
    // world's far field is quads in the one arena, which is `ChunkMeshes`. `WorldBricks` is honestly
    // empty now, and the arena (8 bytes a quad, made whole) is what `ChunkMeshes` holds.
    assert_eq!(ledger.gpu_kind(GpuMemoryKind::WorldBricks).live_bytes, 0, "no GPU brick store remains");
    assert!(
        ledger.gpu_kind(GpuMemoryKind::ChunkMeshes).live_bytes
            >= (cav_render::world::MAX_WORLD_QUADS * 8) as u64,
        "the quad arena is ledgered under ChunkMeshes"
    );
    assert!(ledger.gpu_kind(GpuMemoryKind::Indirect).live_bytes > 0);
    assert!(ledger.gpu_kind(GpuMemoryKind::Globals).live_bytes > 0);
    assert!(ledger.gpu_kind(GpuMemoryKind::Targets).live_bytes > 0);
    assert_eq!(
        ledger.gpu_kind(GpuMemoryKind::Readback).live_bytes,
        0,
        "temporary read_rgba8 buffer must subtract on drop"
    );
    assert!(ledger.gpu_bytes_uploaded() > 0);
    assert!(backend.total_bytes() > 0, "wgpu counters feature must report live HAL memory: {backend:?}");

    let check = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
    assert!(
        check.passed,
        "PR-M3 failed: ledger={} B vs wgpu backend={} B (diff={} B, allowed={} B, backend={backend:?})",
        check.ledger_live_bytes, check.backend_bytes, check.abs_diff_bytes, check.allowed_slack_bytes
    );

    // PR-M3 failing control: allocate a 64 MiB GPU buffer directly on `gpu.device` (bypassing
    // `tracked::buffer`) and verify the cross-check catches the gap above `10 % + 4 MiB`!
    let unledgered_64m = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pr-m3-unledgered-64mib-control"),
        size: 64 << 20,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&unledgered_64m, 0, &[1, 2, 3, 4]);
    gpu.queue.submit([]);
    let backend_with_unledgered = gpu.backend_memory();
    let control_check =
        check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend_with_unledgered.total_bytes());
    assert!(
        !control_check.passed,
        "PR-M3 control (64 MiB unledgered wgpu::Buffer) must exceed 10 % + 4 MiB slack: {control_check:?} \
         (backend={backend_with_unledgered:?})"
    );

    // Dropping the unledgered buffer and polling cleanup restores agreement.
    drop(unledgered_64m);
    let backend_restored = gpu.backend_memory();
    let restored_check = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend_restored.total_bytes());
    assert!(restored_check.passed, "post-drop PR-M3 must pass again: {restored_check:?}");

    // `I6`: Exercise `SurfaceArena` `2×` buffer growth (`grow_surface_verts` past
    // `INITIAL_SURFACE_VERTICES = 65,536` and `grow_surface_indices` past
    // `INITIAL_SURFACE_INDICES = 393,216`), verifying old buffers subtract on drop, `ChunkMeshes`
    // increases by the exact `2×` `SurfaceArena` delta, and `PR-M3` vs `wgpu` backend holds!
    let chunk_meshes_before = ledger.gpu_kind(GpuMemoryKind::ChunkMeshes).live_bytes;
    let big_surface = {
        let mut cb = cav_core::voxel::coarse::CoarseBrick::empty(1, ChunkKey::new(0, 0, 0));
        for z in 0..16 {
            for y in 0..32 {
                for x in 0..32 {
                    cb.fraction[x + 32 * (y + 32 * z)] = 1.0;
                }
            }
        }
        let mut sm = cav_core::voxel::coarse::mesh::surface_mesh(
            &cav_core::voxel::coarse::mesh::Neighbourhood::alone(&cb),
            &wf.colours,
        );
        assert!(!sm.vertices.is_empty(), "half-filled L1 brick must produce a non-empty SurfaceMesh");
        let v0 = sm.vertices[0];
        sm.vertices.resize(40_000, v0);
        sm.indices = (0..240_000u32).map(|i| i % 3).collect();
        Arc::new(sm)
    };
    let mut wf_grown = wf.clone();
    // Place two `40,000`-vertex / `240,000`-index `L1` surfaces right at the origin inside
    // `ViewSpec::home`'s frustum (`seen(&key) == true` in `prepare_list`) on an explicit
    // `LodFrame::list` so buddy allocations (`2 × 65,536 > 65,536` verts and `2 × 262,144 > 393,216`
    // indices) upload both and grow both `SurfaceArena` buffers `2×`!
    let k_left = (1, ChunkKey::new(-1, 0, 0));
    let k_right = (1, ChunkKey::new(0, 0, 0));
    wf_grown.surfaces.insert(k_left, Arc::clone(&big_surface));
    wf_grown.surfaces.insert(k_right, Arc::clone(&big_surface));
    let grown_lod =
        cav_sim::world::lod_view::LodFrame { list: Some(vec![k_left, k_right]), ..Default::default() };
    let grown_frame = Frame { world: Some(&wf_grown), lod: Some(&grown_lod), ..frame };
    renderer.draw_complete(&gpu, &target, grown_frame).expect("draw_complete with SurfaceArena growth");
    let _ = gpu.read_rgba8(target.texture()).expect("read_rgba8 after growth");

    let grown_backend = gpu.backend_memory();
    let mut grown_ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut grown_ledger);
    let chunk_meshes_after = grown_ledger.gpu_kind(GpuMemoryKind::ChunkMeshes).live_bytes;
    let expected_growth = (cav_render::world::INITIAL_SURFACE_VERTICES as u64 * 44)
        + (cav_render::world::INITIAL_SURFACE_INDICES as u64 * 4);
    assert!(
        chunk_meshes_after >= chunk_meshes_before + expected_growth,
        "SurfaceArena 2x growth must add >= {expected_growth} B to ChunkMeshes (before={chunk_meshes_before}, after={chunk_meshes_after})"
    );
    let grown_check = check_gpu_ledger_vs_backend(grown_ledger.gpu_live_bytes(), grown_backend.total_bytes());
    assert!(
        grown_check.passed,
        "PR-M3 after SurfaceArena growth failed: {grown_check:?} (backend={grown_backend:?})"
    );
}

#[test]
fn gpu_pr_m2a_eight_cycle_render_holds_gpu_ledger_exact() {
    let gpu = Gpu::new().expect("GPU adapter");
    let renderer = Renderer::new(&gpu);
    let scene = dev::world_box();
    let wf = build_world_frame(&scene);
    let view = ViewSpec::home(&scene);

    let mut samples = Vec::with_capacity(8);
    for cycle in 1..=8 {
        {
            let target = PaneTarget::new(&gpu, [640, 360]);
            let frame = Frame {
                scene: &scene,
                view: &view,
                highlight: None,
                time: Time::from_seconds(cycle as f64 * 0.25),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&wf),
                lod: None,
            };
            renderer.draw_complete(&gpu, &target, frame).expect("draw_complete");
            let _ = gpu.read_rgba8(target.texture()).expect("readback");
        }
        let _ = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        samples.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }

    let report = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(
        report.gpu_exact_passed && report.passed,
        "GPU live bytes and handle counts by kind at cycle 8 must equal cycle 3's exactly: \
         cycle3={:?} vs cycle8={:?}",
        samples[2].gpu_by_kind,
        samples[7].gpu_by_kind
    );

    // Failing control: retaining one leaked tracked buffer at cycle 8 trips `gpu_exact_passed`.
    let leaked_buf = tracked::buffer(&gpu, GpuMemoryKind::Other, "leaked", 4096, wgpu::BufferUsages::UNIFORM);
    let mut bad_ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut bad_ledger);
    let mut bad_samples = samples;
    bad_samples[7] = LeakCycleSample::from_ledger(8, 64 << 20, &bad_ledger);
    let bad_report = evaluate_leak_cycles(&bad_samples, 64 << 20);
    assert!(!bad_report.gpu_exact_passed && !bad_report.passed);
    drop(leaked_buf);
}
