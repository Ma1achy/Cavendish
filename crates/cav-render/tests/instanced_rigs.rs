//! CPU-tier exit tests for `TASK-S6-32`: articulated voxel rig instancing through
//! `BODY_MESH_CACHE`, buddy `QuadArena`, resolved per-bone materials (`scenes/materials.ron`),
//! sway-off bit-identity, and WebGPU WGSL validation (`rig.wgsl`).

use std::collections::HashSet;
use std::mem::size_of;

use cav_core::Vec3;
use cav_core::time::Time;
use cav_render::rig::test_support::{CpuRigHarness, build_tree_town};
use cav_render::rig::{GpuRigQuad, MAX_RIG_QUADS};
use cav_render::scene::{BODY_SRGB, MAX_BODY_MESH_CACHE_BYTES, body_mesh_cache_stats, clear_body_mesh_cache};
use cav_sim::rig::TreeRigSpec;
use cav_sim::voxel_view::Colouring;
use cav_sim::{BodySpec, DrawStyle, Motion, TowerSpec, dev, read};

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn srgb_to_linear_approx(rgb: [u8; 3]) -> [f32; 3] {
    rgb.map(|v| {
        let c = f32::from(v) / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    })
}

#[test]
fn rig_1_sway_off_matches_rest_bits_and_stale_control_changes_digest() {
    clear_body_mesh_cache();
    // 1. Articulated near-tower graded-foliage oak: Sway(scale=0, calm) vs Gait::Still.
    let mut spec = TreeRigSpec::sway_oak();
    spec.stem_pieces = 3;
    spec.branch_count = 2;
    spec.branch_pieces = 2;
    spec.foliage_mass_kg = 11.0;
    spec.pitch_m = 1.0;
    spec.foliage_pitch_m = 0.4;
    spec.near_radius_m = 30.0;
    if let Some(w) = spec.wind.as_mut() {
        w.gust_harmonics = 16;
    }
    let towers = vec![[0.0, 0.0, 0.0]];

    let mut off_spec = spec.clone();
    if let Some(wind) = off_spec.wind.as_mut() {
        wind.u_star = 0.0;
    }
    let mut off_built = off_spec.generate(&[], &towers).expect("off rig");
    if let cav_sim::Gait::Sway(sway) = &mut off_built.rig.gait {
        sway.scale = 0.0;
    }
    let mut still_built = spec.clone().generate(&[], &towers).expect("still rig");
    still_built.rig.gait = cav_sim::Gait::Still;

    let mut off_scene = dev::void();
    off_scene.array.towers.push(TowerSpec::at("t1", [15.0, 0.0, 0.0]));
    off_scene.array.towers.push(TowerSpec::at("t2", [-12.0, 8.0, 0.0]));
    for m in &off_built.materials {
        if !off_scene.materials.iter().any(|x| x.label == m.label) {
            off_scene.materials.push(m.clone());
        }
    }
    let mass = off_built.rig.mass(&off_scene.materials).expect("mass");
    let mut off_body = BodySpec::moving("oak", mass, Motion::Static { position: [0.0, 0.0, 0.0] });
    off_body.rig = Some(Box::new(off_built.rig));
    off_scene.bodies.push(off_body);

    let mut still_scene = off_scene.clone();
    still_scene.bodies[0].rig.as_mut().unwrap().gait = cav_sim::Gait::Still;

    let mut harness_off = CpuRigHarness::new();
    let mut harness_still = CpuRigHarness::new();
    let t = Time::from_seconds(12.345);
    let prep_off = harness_off
        .prepare(&off_scene, t, Vec3::ZERO, None, DrawStyle::Shaded)
        .expect("prep off")
        .expect("non-empty");
    let prep_still = harness_still
        .prepare(&still_scene, t, Vec3::ZERO, None, DrawStyle::Shaded)
        .expect("prep still")
        .expect("non-empty");

    let bytes_off: &[u8] = bytemuck::cast_slice(&prep_off.instances);
    let bytes_still: &[u8] = bytemuck::cast_slice(&prep_still.instances);
    assert_eq!(bytes_off, bytes_still, "RIG-1: sway-off RigInstances must equal Gait::Still");

    // Bit-identical forward gravity read at every tower (`read::signal_at`).
    let sig_off = read::signal_at(&off_scene, vec![t]).expect("signal off");
    let sig_still = read::signal_at(&still_scene, vec![t]).expect("signal still");
    let phase_bits = |s: &read::Signal| -> Vec<u64> {
        s.gradiometer.iter().chain(&s.lower).chain(&s.upper).map(|v| v.to_bits()).collect()
    };
    assert_eq!(phase_bits(&sig_off), phase_bits(&sig_still), "RIG-1: sway-off ΔΦ != Gait::Still");

    // 2. 200-tree 4-species town: Sway(scale=0) vs Gait::Still bit-identical instance digest.
    let (town_off, _) = build_tree_town(200, Some(0.0), 17.0).expect("town off");
    let (town_still, _) = build_tree_town(200, None, 17.0).expect("town still");
    let mut h_t_off = CpuRigHarness::new();
    let mut h_t_still = CpuRigHarness::new();
    let frame_t_off = h_t_off.prepare(&town_off, t, Vec3::ZERO, None, DrawStyle::Shaded).unwrap().unwrap();
    let frame_t_still =
        h_t_still.prepare(&town_still, t, Vec3::ZERO, None, DrawStyle::Shaded).unwrap().unwrap();
    let d_off = hash_bytes(bytemuck::cast_slice(&frame_t_off.instances));
    let d_still = hash_bytes(bytemuck::cast_slice(&frame_t_still.instances));
    assert_eq!(d_off, d_still, "RIG-1: 200-tree sway-off digest != Gait::Still");

    // Paired failing control 1: deliberately stale transform changes the digest.
    h_t_off.set_stale_transform(true);
    let frame_stale = h_t_off.prepare(&town_off, t, Vec3::ZERO, None, DrawStyle::Shaded).unwrap().unwrap();
    let d_stale = hash_bytes(bytemuck::cast_slice(&frame_stale.instances));
    assert_ne!(d_stale, d_still, "RIG-1 control: stale transform must change the instance digest");

    // Paired failing control 2: active storm sway diverges in both instances and tower phase.
    let mut storm_spec = spec;
    storm_spec.wind.as_mut().unwrap().u_star = 1.15;
    let storm_built = storm_spec.generate(&[], &towers).expect("storm rig");
    let mut storm_scene = off_scene;
    storm_scene.bodies[0].rig = Some(Box::new(storm_built.rig));
    let sig_storm = read::signal_at(&storm_scene, vec![t]).expect("signal storm");
    assert_ne!(phase_bits(&sig_storm), phase_bits(&sig_still));
    let mut h_storm = CpuRigHarness::new();
    let frame_storm = h_storm.prepare(&storm_scene, t, Vec3::ZERO, None, DrawStyle::Shaded).unwrap().unwrap();
    assert_ne!(
        bytemuck::cast_slice::<_, u8>(&frame_storm.instances),
        bytes_still,
        "RIG-1 control: active storm sway must alter RigInstances"
    );
}

#[test]
fn rig_2_and_3_tree_town_shares_species_meshes_and_material_colours() {
    clear_body_mesh_cache();
    let (scene, expected_species_bones) = build_tree_town(200, Some(1.0), 17.0).expect("200-tree town");
    let mut harness = CpuRigHarness::new();

    // Cold frame 0: builds at most `expected_species_bones` unique bone meshes for all 200 trees.
    let cold = harness
        .prepare(&scene, Time::from_seconds(0.0), Vec3::ZERO, None, DrawStyle::Shaded)
        .expect("cold prepare")
        .expect("instances");
    let cold_stats = harness.stats();
    let cache_after_cold = body_mesh_cache_stats();
    assert!(
        cold_stats.last_frame_instances > 7_000,
        "200 trees should emit > 7000 bone instances, got {}",
        cold_stats.last_frame_instances
    );
    assert!(
        cold_stats.unique_meshes <= expected_species_bones,
        "RIG-3: unique meshes ({}) exceeded species total ({expected_species_bones})",
        cold_stats.unique_meshes
    );
    assert_eq!(
        cold_stats.last_frame_batches, cold_stats.unique_meshes,
        "batches must match unique active bone meshes"
    );
    assert!(
        cold_stats.compiled_rig_misses <= 4,
        "4 shared species rigs should compile at most 4 times, got {}",
        cold_stats.compiled_rig_misses
    );

    // Warm frames 1..=3 advancing sway time: ZERO mesh rebuilds, ZERO solver recompiles!
    let t_warm0 = std::time::Instant::now();
    for step in 1..=3 {
        let t = Time::from_seconds(step as f64 * 0.25);
        let warm = harness
            .prepare(&scene, t, Vec3::ZERO, None, DrawStyle::Shaded)
            .expect("warm prepare")
            .expect("instances");
        assert_eq!(warm.instances.len(), cold.instances.len());
    }
    let warm_each_ms = (t_warm0.elapsed().as_secs_f64() * 1e3) / 3.0;
    let warm_stats = harness.stats();
    let cache_after_warm = body_mesh_cache_stats();
    eprintln!(
        "RIG-3 200-tree CPU prepare: {} instances across {} unique meshes ({} batches, {} quads, {} B/frame), \
         warm hits={}, rebuilds={}, compiled_misses={}, BODY_MESH_CACHE=(entries={}, bytes={} B, hits={}, misses={}), warm_cpu={warm_each_ms:.2} ms",
        warm_stats.last_frame_instances,
        warm_stats.unique_meshes,
        warm_stats.last_frame_batches,
        warm_stats.last_frame_quads_drawn,
        warm_stats.last_instance_bytes,
        warm_stats.mesh_hits,
        warm_stats.mesh_builds,
        warm_stats.compiled_rig_misses,
        cache_after_warm.entries,
        cache_after_warm.bytes,
        cache_after_warm.hits,
        cache_after_warm.misses,
    );
    assert_eq!(warm_stats.mesh_builds, cold_stats.mesh_builds, "RIG-3: warm frames rebuilt meshes");
    assert_eq!(
        warm_stats.compiled_rig_misses, cold_stats.compiled_rig_misses,
        "RIG-3: warm frames recompiled rigs"
    );
    assert_eq!(cache_after_warm.misses, cache_after_cold.misses, "RIG-3: warm frames missed BODY_MESH_CACHE");
    assert!(
        cache_after_cold.bytes <= MAX_BODY_MESH_CACHE_BYTES,
        "BODY_MESH_CACHE exceeded byte cap: {} > {MAX_BODY_MESH_CACHE_BYTES}",
        cache_after_cold.bytes
    );

    // Verify per-bone voxel meshes actually carry `scenes/materials.ron` material colours (not beige fallback).
    let colours = harness.all_resident_quad_colours();
    let beige = srgb_to_linear_approx(BODY_SRGB);
    let expected_srgb = [
        cav_sim::materials::find(&scene.materials, "green oak").unwrap().rgb(),
        cav_sim::materials::find(&scene.materials, "oak branch").unwrap().rgb(),
        cav_sim::materials::find(&scene.materials, "oak foliage (graded crown)").unwrap().rgb(),
    ];
    for rgb in expected_srgb {
        let lin = srgb_to_linear_approx(rgb);
        let found = colours.iter().any(|c| {
            (c[0] - lin[0]).abs() < 1e-4 && (c[1] - lin[1]).abs() < 1e-4 && (c[2] - lin[2]).abs() < 1e-4
        });
        assert!(found, "RIG-2: missing linear material colour {lin:?} (sRGB {rgb:?}) in resident rig quads");
    }
    assert!(
        !colours.iter().any(|c| (c[0] - beige[0]).abs() < 1e-4
            && (c[1] - beige[1]).abs() < 1e-4
            && (c[2] - beige[2]).abs() < 1e-4),
        "RIG-2 control: multi-material oaks must not use beige fallback BODY_SRGB"
    );
}

#[test]
fn rig_4_quad_arena_reclaims_blocks_cleanly() {
    let mut harness = CpuRigHarness::new();
    let initial_top = harness.stats().arena_top;
    let (peak, restored) = harness.churn_quad_arena_roundtrip(256, 250);
    assert!(peak > initial_top && peak >= 256 * 256, "peak={peak}");
    assert_eq!(restored, initial_top, "QuadArena must coalesce and shrink `top` back on give-back");
    assert_eq!(
        usize::try_from(MAX_RIG_QUADS).unwrap() * size_of::<GpuRigQuad>(),
        32 << 20,
        "RIG-4: quad arena ceiling must match 32 MiB"
    );
}

#[test]
fn rig_5_wgsl_parses_cleanly_in_naga_and_is_listed_in_web() {
    let source = include_str!("../src/rig.wgsl");
    let module = naga::front::wgsl::parse_str(source).expect("rig.wgsl failed naga WGSL parse");
    let info =
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("rig.wgsl failed naga WebGPU core validation");
    let _ = info;
    let entry_names: HashSet<&str> = module.entry_points.iter().map(|e| e.name.as_str()).collect();
    assert!(entry_names.contains("vs_rig"), "missing vs_rig entry point");
    assert!(entry_names.contains("fs_rig"), "missing fs_rig entry point");

    // Verify `xtask/src/web.rs` registers `rig.wgsl` inside `WGSL_MODULES`.
    let web_rs = include_str!("../../../xtask/src/web.rs");
    assert!(web_rs.contains("rig.wgsl"), "RIG-5: rig.wgsl must be listed in WGSL_MODULES");

    // Paired failing control: invalid WGSL fails `naga::front::wgsl::parse_str`.
    let broken = format!("{source}\nfn broken_entry() -> DoesNotExist {{ return 0; }}\n");
    assert!(naga::front::wgsl::parse_str(&broken).is_err(), "RIG-5 control: broken WGSL must fail parse");

    // Silence unused Colouring import check if not needed here.
    let _ = Colouring::default();
}
