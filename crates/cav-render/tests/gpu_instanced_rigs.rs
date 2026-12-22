//! GPU-tier exit tests for `TASK-S6-32`: instanced drawing of per-bone voxel grids across a
//! 200-tree town (`sway.md` §9, `RIG-1 .. RIG-4`).
//!
//! Compiled locally (`cargo test -p cav-render --test gpu_instanced_rigs --no-run`) and executed
//! on the GTX 1660 SUPER by `cargo xtask gpu`.

use std::time::Instant;

use cav_core::time::Time;
use cav_gpu::{Gpu, wgpu};
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::rig::test_support::build_tree_town;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::rig::TreeRigSpec;
use cav_sim::{
    BodySpec, DrawStyle, Motion, NamedView, PaneContent, Projection, TowerSpec, ViewSpec, dev, read,
};

const SIZE_TOWN: [u32; 2] = [1280, 720];
const SIZE_UNIT: [u32; 2] = [640, 480];

fn hash_rgba8(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn differ(a: &[u8], b: &[u8], tol: u8) -> f64 {
    let n = a.len() / 4;
    let count = (0..n).filter(|i| (0..3).any(|c| a[4 * i + c].abs_diff(b[4 * i + c]) > tol)).count();
    count as f64 / n as f64
}

fn render_rgba_at(
    gpu: &Gpu,
    renderer: &Renderer,
    scene: &cav_sim::SceneSpec,
    view: &ViewSpec,
    size: [u32; 2],
    time: Time,
) -> Vec<u8> {
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: None,
        lod: None,
    };
    renderer.render_rgba(gpu, frame, size).expect("render_rgba")
}

#[test]
fn gpu_rig_1_sway_off_bit_identical_to_rest_and_stale_control_changes_hash() {
    let gpu = Gpu::new().expect("GPU adapter");
    let r_off = Renderer::new(&gpu);
    let r_still = Renderer::new(&gpu);

    // 1. Single near-tower graded oak: sway-off (`scale = 0`, `u_star = 0`) vs `Gait::Still`.
    let mut spec = TreeRigSpec::sway_oak();
    spec.stem_pieces = 3;
    spec.branch_count = 2;
    spec.branch_pieces = 2;
    spec.foliage_mass_kg = 11.0;
    spec.pitch_m = 0.5;
    spec.foliage_pitch_m = 0.4;
    spec.near_radius_m = 30.0;
    if let Some(w) = spec.wind.as_mut() {
        w.gust_harmonics = 16;
    }
    let mut off_spec = spec.clone();
    if let Some(w) = off_spec.wind.as_mut() {
        w.u_star = 0.0;
    }
    let mut built_off = off_spec.generate(&[], &[[0.0, 0.0, 0.0]]).expect("oak off");
    if let cav_sim::Gait::Sway(sw) = &mut built_off.rig.gait {
        sw.scale = 0.0;
    }

    let mut off_scene = dev::void();
    off_scene.array.towers.push(TowerSpec::at("t1", [15.0, 0.0, 0.0]));
    off_scene.array.towers.push(TowerSpec::at("t2", [-12.0, 8.0, 0.0]));
    for m in &built_off.materials {
        if !off_scene.materials.iter().any(|x| x.label == m.label) {
            off_scene.materials.push(m.clone());
        }
    }
    let mass = built_off.rig.mass(&off_scene.materials).expect("mass");
    let mut body = BodySpec::moving("oak", mass, Motion::Static { position: [0.0, 0.0, 0.0] });
    body.rig = Some(Box::new(built_off.rig));
    off_scene.bodies.push(body);

    let mut still_scene = off_scene.clone();
    still_scene.bodies[0].rig.as_mut().unwrap().gait = cav_sim::Gait::Still;

    let mut view = ViewSpec::framing(&off_scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.0, 0.0, 4.5];
    view.distance = 18.0;
    let t = Time::from_seconds(4.25);

    let px_off = render_rgba_at(&gpu, &r_off, &off_scene, &view, SIZE_UNIT, t);
    let px_still = render_rgba_at(&gpu, &r_still, &still_scene, &view, SIZE_UNIT, t);
    assert_eq!(hash_rgba8(&px_off), hash_rgba8(&px_still), "RIG-1 single oak: hash != rest");
    assert_eq!(px_off, px_still, "RIG-1 single oak: pixels != rest");

    let sig_off = read::signal_at(&off_scene, vec![t]).expect("sig off");
    let sig_still = read::signal_at(&still_scene, vec![t]).expect("sig still");
    let phase_bits = |s: &read::Signal| -> Vec<u64> {
        s.gradiometer.iter().chain(&s.lower).chain(&s.upper).map(|v| v.to_bits()).collect()
    };
    assert_eq!(phase_bits(&sig_off), phase_bits(&sig_still));

    // 2. 200-tree 4-species town at 1280x720: sway-off vs rest frame hashes must be bit-identical.
    let (town_off, _) = build_tree_town(200, Some(0.0), 17.0).expect("town off");
    let (town_still, _) = build_tree_town(200, None, 17.0).expect("town still");
    let mut town_view =
        ViewSpec::framing(&town_off, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    town_view.target = [0.0, 54.0, 4.0];
    town_view.distance = 110.0;

    let r_town_off = Renderer::new(&gpu);
    let r_town_still = Renderer::new(&gpu);
    let town_px_off = render_rgba_at(&gpu, &r_town_off, &town_off, &town_view, SIZE_TOWN, t);
    let town_px_still = render_rgba_at(&gpu, &r_town_still, &town_still, &town_view, SIZE_TOWN, t);
    let h_off = hash_rgba8(&town_px_off);
    let h_still = hash_rgba8(&town_px_still);
    assert_eq!(h_off, h_still, "RIG-1 200-tree town: sway-off hash != rest hash");

    // Control 1 (plan/tasks.yaml): deliberately stale transform changes the frame hash.
    r_town_off.set_rig_stale_transform_for_test(true);
    let town_px_stale = render_rgba_at(&gpu, &r_town_off, &town_off, &town_view, SIZE_TOWN, t);
    let h_stale = hash_rgba8(&town_px_stale);
    assert_ne!(h_stale, h_still, "RIG-1 control: deliberately stale transform must change hash");
    assert!(differ(&town_px_stale, &town_px_still, 0) > 0.0);
    r_town_off.set_rig_stale_transform_for_test(false);

    // Control 2: active storm sway diverges from rest pixels and tower ΔΦ.
    let (town_storm, _) = build_tree_town(200, Some(1.0), 17.0).expect("town storm");
    let r_town_storm = Renderer::new(&gpu);
    let town_px_storm = render_rgba_at(&gpu, &r_town_storm, &town_storm, &town_view, SIZE_TOWN, t);
    assert_ne!(hash_rgba8(&town_px_storm), h_still, "RIG-1 control: active storm sway == rest");

    // Non-rig parity: `dev::sphere()` allocates 0 rig GPU resources.
    let r_nonrig = Renderer::new(&gpu);
    let s = dev::sphere();
    let sv = ViewSpec::home(&s);
    let _ = render_rgba_at(&gpu, &r_nonrig, &s, &sv, SIZE_UNIT, Time::ZERO);
    let nr_stats = r_nonrig.rig_stats();
    assert_eq!(nr_stats.quad_allocs, 0);
    assert_eq!(nr_stats.last_frame_instances, 0);
}

#[test]
fn gpu_rig_2_material_colours_ccw_and_coplanar_z_fighting() {
    let gpu = Gpu::new().expect("GPU adapter");
    let r = Renderer::with_samples(&gpu, 1);

    let mut spec = TreeRigSpec::from_library_tree();
    spec.pitch_m = 0.20;
    spec.near_radius_m = 30.0;
    let built = spec.generate(&[], &[[0.0, 0.0, 0.0]]).expect("lib oak");
    let mut scene = dev::void();
    for m in &built.materials {
        if !scene.materials.iter().any(|x| x.label == m.label) {
            scene.materials.push(m.clone());
        }
    }
    let mass = built.rig.mass(&scene.materials).expect("mass");
    let mut body = BodySpec::moving("oak", mass, Motion::Static { position: [0.0, 0.0, 0.0] });
    body.rig = Some(Box::new(built.rig));
    scene.bodies.push(body);

    // Render `Flat` and verify distinct green foliage (`g > r`) and amber trunk (`r > b`) pixels,
    // NOT uniform beige fallback boxes.
    let mut flat = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Flat);
    flat.target = [0.0, 0.0, 5.0];
    flat.distance = 13.0;
    let px_flat = render_rgba_at(&gpu, &r, &scene, &flat, SIZE_UNIT, Time::from_seconds(0.5));
    let px_flat_2 = render_rgba_at(&gpu, &r, &scene, &flat, SIZE_UNIT, Time::from_seconds(0.5));
    assert_eq!(px_flat, px_flat_2, "RIG-2: deterministic single-sample rig rasterisation");

    let foliage_px = px_flat
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|c| c[1] > c[0].saturating_add(25) && c[1] > c[2].saturating_add(25))
        .count();
    let bark_px = px_flat
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|c| c[0] > 140 && c[1] > 100 && c[0] > c[2].saturating_add(60))
        .count();
    assert!(
        foliage_px > 500 && bark_px > 100,
        "RIG-2: missing material hues (fol={foliage_px}, bark={bark_px})"
    );

    // Paired coplanar control (`RIG-2b`): two distinct-material bones sharing the exact `z = 0.0`
    // top plane (`stem-0` amber `"green oak"` and `stem-1` green `"oak foliage"`).
    // With `Face::Back` + Reversed-Z `CompareFunction::Greater`, equal-depth coplanar triangles are
    // deterministic (first-drawn bone wins with 0 interference); switching to `GreaterEqual` +
    // `cull_mode = None` via `set_rig_coplanar_control_for_test(true)` causes the second coplanar
    // bone to overwrite the shared region, changing pixels.
    let make_bone = |name: &str, parent: Option<&str>, centre: [f64; 3], size: [f64; 3], mat: &str| {
        cav_sim::rig::BoneSpec {
            name: name.into(),
            parent: parent.map(str::to_owned),
            head: centre,
            centre,
            part: cav_sim::ShapeSpec {
                kind: cav_sim::ShapeKind::Cuboid { size },
                pitch: 0.25,
                supersample: 2,
                material: Some(mat.into()),
                parts: Vec::new(),
                representation: cav_sim::Representation::Pieces,
            },
            mass: 500.0,
        }
    };
    let coplanar_rig = cav_sim::rig::RigSpec {
        bones: vec![
            make_bone("lower", None, [0.0, 0.0, -0.5], [2.0, 2.0, 1.0], "green oak"),
            make_bone("upper", Some("lower"), [0.4, 0.0, -0.5], [1.6, 1.6, 1.0], "oak foliage"),
        ],
        gait: cav_sim::Gait::Still,
        skin: Default::default(),
    };
    let mut cscene = dev::void();
    let cmass = coplanar_rig.mass(&cscene.materials).expect("coplanar mass");
    let mut cbody = BodySpec::moving("coplanar", cmass, Motion::Static { position: [0.0, 0.0, 0.0] });
    cbody.rig = Some(Box::new(coplanar_rig));
    cscene.bodies.push(cbody);
    let mut cview = ViewSpec::framing(&cscene, NamedView::Top, Projection::Orthographic, DrawStyle::Flat);
    cview.target = [0.2, 0.0, 0.0];
    cview.distance = 6.0;
    let r_c = Renderer::with_samples(&gpu, 1);
    let clean_c1 = render_rgba_at(&gpu, &r_c, &cscene, &cview, SIZE_UNIT, Time::ZERO);
    let clean_c2 = render_rgba_at(&gpu, &r_c, &cscene, &cview, SIZE_UNIT, Time::ZERO);
    assert_eq!(clean_c1, clean_c2, "RIG-2: Greater depth test on coplanar bones must be deterministic");
    r_c.set_rig_coplanar_control_for_test(true);
    let ge_c = render_rgba_at(&gpu, &r_c, &cscene, &cview, SIZE_UNIT, Time::ZERO);
    assert!(
        differ(&clean_c1, &ge_c, 0) > 0.01,
        "RIG-2 control: GreaterEqual / unculled must flip overlapping coplanar bone pixels"
    );
}

#[test]
fn gpu_rig_3_and_4_tree_town_200_trees_s25_budget_and_warm_sharing() {
    let gpu = Gpu::new().expect("GPU adapter");
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, SIZE_TOWN);

    let (scene, expected_species_bones) = build_tree_town(200, Some(1.0), 17.0).expect("200-tree town");
    let mut view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.0, 72.0, 4.0];
    view.distance = 85.0;

    let draw_at = |t_sec: f64| {
        let f = Frame {
            scene: &scene,
            view: &view,
            highlight: None,
            time: Time::from_seconds(t_sec),
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: None,
            lod: None,
        };
        let t0 = Instant::now();
        renderer.draw_complete(&gpu, &target, f).expect("draw_complete");
        t0.elapsed().as_secs_f64() * 1e3
    };

    // Warm up caches and timing ring.
    for i in 0..4 {
        let _ = draw_at(i as f64 * 0.1);
    }
    let _ = gpu.read_rgba8(target.texture()).expect("sync");
    let after_warm = renderer.rig_stats();

    let mut frame_ms = Vec::with_capacity(20);
    for i in 0..20 {
        frame_ms.push(draw_at(1.0 + i as f64 * 0.05));
    }
    let _ = gpu.read_rgba8(target.texture()).expect("sync final");
    let end_stats = renderer.rig_stats();

    // RIG-3: strict per-species sharing and zero warm-frame rebuilds or buffer reallocs.
    assert!(
        end_stats.unique_meshes <= expected_species_bones,
        "unique_meshes={} > {expected_species_bones}",
        end_stats.unique_meshes
    );
    assert_eq!(end_stats.mesh_builds, after_warm.mesh_builds, "warm frames rebuilt bone meshes");
    assert_eq!(end_stats.compiled_rig_misses, after_warm.compiled_rig_misses, "warm frames recompiled rigs");
    assert_eq!(
        (end_stats.quad_allocs, end_stats.mesh_allocs, end_stats.instance_allocs),
        (1, 1, 1),
        "warm frames reallocated GPU buffers: {end_stats:?}"
    );
    assert!(
        end_stats.last_frame_instances > 7_000 && end_stats.last_frame_batches <= expected_species_bones,
        "unexpected batching/instances: {end_stats:?}"
    );

    frame_ms.sort_by(f64::total_cmp);
    let p50 = frame_ms[frame_ms.len() / 2];
    let p99 = frame_ms[(frame_ms.len() * 99) / 100];
    let gpu_times = renderer.gpu_timing();
    eprintln!(
        "200-tree town ({} insts, {} unique meshes, {} batches, {} quads): submit p50={p50:.2} ms p99={p99:.2} ms gpu={gpu_times:?}",
        end_stats.last_frame_instances,
        end_stats.unique_meshes,
        end_stats.last_frame_batches,
        end_stats.last_frame_quads_drawn
    );

    // Budget checks (release asserts strict S25/T4 <= 16.96 ms; debug verifies non-pathological speed + GPU timing).
    if !cfg!(debug_assertions) {
        assert!(p99 <= 16.96, "200-tree town CPU+submit p99={p99:.2} ms > 16.96 ms S25/T4 budget");
    }
    if let Some(gt) = gpu_times {
        assert!(gt.frame_ms <= 16.96, "200-tree town GPU frame_ms={:.2} ms > 16.96 ms", gt.frame_ms);
    }

    // VRAM bounded well under 32 MiB rig cap and 2 GiB overall S25 budget.
    let mut ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger);
    let rig_vram = ledger.gpu_kind(GpuMemoryKind::ChunkMeshes).live_bytes
        + ledger.gpu_kind(GpuMemoryKind::Other).live_bytes;
    assert!(rig_vram <= 32 << 20, "rig+scene VRAM {rig_vram} B exceeded 32 MiB");
    assert!(ledger.gpu_live_bytes() < (2u64 << 30), "GPU total exceeded 2 GiB");
}

#[test]
fn gpu_rig_4_pr_m3_and_pr_m2a_ledger_stability() {
    let gpu = Gpu::new().expect("GPU adapter");
    let renderer = Renderer::new(&gpu);
    let (scene, _) = build_tree_town(40, Some(1.0), 17.0).expect("40-tree town");
    let mut view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.0, 26.0, 4.0];
    view.distance = 45.0;

    // 8-cycle PR-M2a leak check + PR-M3 backend agreement on rigged frames.
    let mut samples = Vec::with_capacity(8);
    for cycle in 1..=8 {
        {
            let target = PaneTarget::new(&gpu, [640, 360]);
            let frame = Frame {
                scene: &scene,
                view: &view,
                highlight: None,
                time: Time::from_seconds(cycle as f64 * 0.2),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: None,
                lod: None,
            };
            renderer.draw_complete(&gpu, &target, frame).expect("draw");
            let _ = gpu.read_rgba8(target.texture()).expect("readback");
        }
        let backend = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        let check = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
        assert!(
            check.passed,
            "PR-M3 on rigged cycle {cycle}: ledger={} vs backend={} (diff={} > allowed={})",
            check.ledger_live_bytes, check.backend_bytes, check.abs_diff_bytes, check.allowed_slack_bytes
        );
        samples.push(LeakCycleSample::from_ledger(cycle, 32 << 20, &ledger));
    }

    let report = evaluate_leak_cycles(&samples, 32 << 20);
    assert!(
        report.gpu_exact_passed && report.passed,
        "PR-M2a rigged cycle 8 ({:?}) != cycle 3 ({:?})",
        samples[7].gpu_by_kind,
        samples[2].gpu_by_kind
    );

    // Control 1 (PR-M3): unledgered 64 MiB wgpu buffer must trip `check_gpu_ledger_vs_backend`.
    let unledgered = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rig-pr-m3-unledgered-64mib"),
        size: 64 << 20,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&unledgered, 0, &[1, 2, 3, 4]);
    gpu.queue.submit([]);
    let backend_bad = gpu.backend_memory();
    let mut ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger);
    let bad_pr_m3 = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend_bad.total_bytes());
    assert!(!bad_pr_m3.passed, "PR-M3 control: unledgered 64 MiB buffer must fail");
    drop(unledgered);
}

#[test]
fn gpu_rig_lighting_parity_emitter_ao_and_sun_shadows() {
    use cav_core::voxel::world::{ChunkCells, ChunkKey};
    use cav_sim::look::{LookSpec, SolarSpec};
    use cav_sim::world::clipmap::WorldFrame;
    use cav_sim::world::{MaterialSpec as WorldMaterialSpec, PieceKind, PieceSpec, World, WorldSpec};
    use cav_sim::{GlowMode, GlowSpec};
    use std::sync::Arc;

    let gpu = Gpu::new().expect("GPU adapter");
    let renderer = Renderer::new(&gpu);

    // Real 1-chunk WorldSpec with a floor, tall western shadow-casting wall, and a glowing street lantern beside an articulated oak.
    let stone = WorldMaterialSpec::plain("stone", 2400.0, "#a0a0a0");
    let mut lantern = WorldMaterialSpec::plain("lantern", 2200.0, "#ffdc8c");
    lantern.glow = Some(GlowSpec { colour: "#ffbe4f".into(), radiance: 24.0, mode: GlowMode::Surface });
    let world_spec = WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![stone, lantern],
        pieces: vec![
            PieceSpec {
                label: "floor".into(),
                material: 0,
                kind: PieceKind::Box { centre: [8.0, 8.0, 0.25], size: [16.0, 16.0, 0.5] },
            },
            PieceSpec {
                label: "west_wall".into(),
                material: 0,
                kind: PieceKind::Box { centre: [6.0, 10.0, 4.25], size: [1.0, 6.0, 7.5] },
            },
            PieceSpec {
                label: "lantern".into(),
                material: 1,
                kind: PieceKind::Box { centre: [9.75, 10.5, 3.0], size: [0.5, 1.0, 3.0] },
            },
        ],
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 32.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let sim_world = World::new(&world_spec);
    let key = ChunkKey::new(0, 0, 0);
    let mut wf = WorldFrame {
        grid: Some(sim_world.grid),
        colours: sim_world.colours.clone(),
        glow: sim_world.glow.clone(),
        ring: 16,
        levels: 1,
        extent: sim_world.extent(),
        world: world_spec.hash(),
        ..WorldFrame::default()
    };
    if let Some(chunk) = sim_world.chunk(key).expect("chunk") {
        wf.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
    }

    let mut spec = TreeRigSpec::sway_oak();
    spec.stem_pieces = 3;
    spec.branch_count = 4;
    spec.branch_pieces = 2;
    spec.pitch_m = 0.25;
    spec.foliage_pitch_m = 0.25;
    spec.wind = None;
    let built = spec.generate(&[], &[]).expect("oak rig");

    let mut scene = dev::void();
    scene.world = Some(world_spec);
    for m in &built.materials {
        if !scene.materials.iter().any(|x| x.label == m.label) {
            scene.materials.push(m.clone());
        }
    }
    let mass = built.rig.mass(&scene.materials).expect("mass");
    let mut body = BodySpec::moving("oak", mass, Motion::Static { position: [8.0, 10.0, 0.5] });
    body.rig = Some(Box::new(built.rig));
    scene.bodies.push(body);

    let mut empty_scene = scene.clone();
    empty_scene.bodies.clear();

    let mut view_night_emit =
        ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view_night_emit.target = [8.0, 10.0, 3.0];
    view_night_emit.distance = 9.0;
    let night_solar = SolarSpec {
        sun_altitude_deg: -18.0,
        sun_azimuth_deg: 270.0,
        moon_enabled: false,
        moon_altitude_deg: 0.0,
        moon_azimuth_deg: 0.0,
        moon_phase_deg: 0.0,
    };
    view_night_emit.look = Some(LookSpec {
        daylight: true,
        sky: true,
        sun_shadows: false,
        emitter_light: true,
        ambient_occlusion: true,
        solar: Some(night_solar),
        ..LookSpec::data()
    });
    let mut view_night_dark = view_night_emit.clone();
    view_night_dark.look.as_mut().unwrap().emitter_light = false;

    let day_solar = SolarSpec { sun_altitude_deg: 22.0, sun_azimuth_deg: 270.0, ..night_solar };
    let mut view_sun_shadow = view_night_emit.clone();
    view_sun_shadow.look = Some(LookSpec {
        daylight: true,
        sky: true,
        sun_shadows: true,
        emitter_light: false,
        ambient_occlusion: true,
        solar: Some(day_solar),
        ..LookSpec::data()
    });
    let mut view_unshadowed = view_sun_shadow.clone();
    view_unshadowed.look.as_mut().unwrap().sun_shadows = false;

    // Exact unoccluded oak-rig pixel masks (`with_oak != empty_scene`) isolating rig pixels from wall/floor/sky.
    let frame_unsh = Frame {
        scene: &scene,
        view: &view_unshadowed,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(&wf),
        lod: None,
    };
    let px_unsh = renderer.render_rgba(&gpu, frame_unsh, SIZE_UNIT).expect("unshadowed");
    let px_world_only = renderer
        .render_rgba(&gpu, Frame { scene: &empty_scene, ..frame_unsh }, SIZE_UNIT)
        .expect("world only");
    let oak_mask_world: Vec<bool> = px_unsh
        .as_chunks::<4>()
        .0
        .iter()
        .zip(px_world_only.as_chunks::<4>().0.iter())
        .map(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 2))
        .collect();
    let oak_px_world = oak_mask_world.iter().filter(|&&m| m).count();
    assert!(oak_px_world >= 500, "expected >= 500 visible oak pixels against world, got {oak_px_world}");

    let masked_stats = |a: &[u8], b: &[u8], mask: &[bool], tol: u8| -> (f64, f64, f64) {
        let mut count = 0usize;
        let mut changed = 0usize;
        let mut sum_a = 0.0f64;
        let mut sum_b = 0.0f64;
        for (i, &in_mask) in mask.iter().enumerate() {
            if !in_mask {
                continue;
            }
            count += 1;
            let idx = i * 4;
            if (0..3).any(|c| a[idx + c].abs_diff(b[idx + c]) > tol) {
                changed += 1;
            }
            let luma = |s: &[u8]| {
                0.2126 * f64::from(s[idx]) + 0.7152 * f64::from(s[idx + 1]) + 0.0722 * f64::from(s[idx + 2])
            };
            sum_a += luma(a);
            sum_b += luma(b);
        }
        let n = count.max(1) as f64;
        (changed as f64 / n, sum_a / n, sum_b / n)
    };

    let px_emit =
        renderer.render_rgba(&gpu, Frame { view: &view_night_emit, ..frame_unsh }, SIZE_UNIT).expect("emit");
    let px_dark =
        renderer.render_rgba(&gpu, Frame { view: &view_night_dark, ..frame_unsh }, SIZE_UNIT).expect("dark");
    let (frac_emit, luma_emit, luma_dark) = masked_stats(&px_emit, &px_dark, &oak_mask_world, 2);
    assert!(
        frac_emit > 0.05 && luma_emit > luma_dark + 1.0,
        "RIG emitter parity: masked oak pixels must brighten with LightVolume (frac={frac_emit:.3}, emit={luma_emit:.2}, dark={luma_dark:.2})"
    );

    // Afternoon low west sun cast onto oak through `x = 11..13` stone blocker: `sun_shadows: true` vs `false`.
    let px_sh =
        renderer.render_rgba(&gpu, Frame { view: &view_sun_shadow, ..frame_unsh }, SIZE_UNIT).expect("sh");
    let (frac_sh, luma_sh, luma_unsh) = masked_stats(&px_sh, &px_unsh, &oak_mask_world, 2);
    assert!(
        frac_sh > 0.05 && luma_sh + 1.0 < luma_unsh,
        "RIG shadow parity: masked oak pixels must darken in stone wall shadow (frac={frac_sh:.3}, sh={luma_sh:.2}, unsh={luma_unsh:.2})"
    );

    // Voxel AO parity (isolating per-bone tree AO corners without world blockers).
    let mut view_ao = ViewSpec::framing(&scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    view_ao.target = [8.0, 10.0, 3.0];
    view_ao.distance = 8.0;
    view_ao.look = Some(LookSpec { daylight: false, ambient_occlusion: true, ..LookSpec::data() });
    let mut view_no_ao = view_ao.clone();
    view_no_ao.look.as_mut().unwrap().ambient_occlusion = false;
    let frame_no_ao = Frame { view: &view_no_ao, world: None, ..frame_unsh };
    let px_ao = renderer.render_rgba(&gpu, Frame { view: &view_ao, ..frame_no_ao }, SIZE_UNIT).expect("ao");
    let px_no_ao = renderer.render_rgba(&gpu, frame_no_ao, SIZE_UNIT).expect("no ao");
    let px_bg_only =
        renderer.render_rgba(&gpu, Frame { scene: &empty_scene, ..frame_no_ao }, SIZE_UNIT).expect("bg only");
    let oak_mask_noworld: Vec<bool> = px_no_ao
        .as_chunks::<4>()
        .0
        .iter()
        .zip(px_bg_only.as_chunks::<4>().0.iter())
        .map(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 2))
        .collect();
    let oak_px_noworld = oak_mask_noworld.iter().filter(|&&m| m).count();
    assert!(oak_px_noworld >= 500, "expected >= 500 oak pixels without world, got {oak_px_noworld}");
    let (frac_ao, luma_ao, luma_no_ao) = masked_stats(&px_ao, &px_no_ao, &oak_mask_noworld, 1);
    assert!(
        frac_ao > 0.02 && luma_ao + 0.5 < luma_no_ao,
        "RIG AO parity: masked oak pixels must darken with per-vertex AO (frac={frac_ao:.3}, ao={luma_ao:.2}, no_ao={luma_no_ao:.2})"
    );
}
