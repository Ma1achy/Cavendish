//! CPU-tier exit tests for `TASK-S6-34` (The visual-only sway rung, `docs/research/sway.md`
//! §§3–4): per-voxel sidecars, zero-bloat packing, crack-free shared corners, `data` look
//! bit-identity, `1 + L <= 1.25` modal bend Lipschitz bound with `L >= 1.14` random-phase
//! control, `1 px` per-leaf flutter fade, inflated culling bounds, 600-frame zero light-volume
//! flicker, and WebGPU core WGSL validation.

use std::mem::size_of;

use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::emitter::Emission;
use cav_core::voxel::world::{ChunkCells, ChunkKey};
use cav_render::light_volume::Clipmap;
use cav_render::look::ResolvedLook;
use cav_render::rig::GpuRigQuad;
use cav_render::sway::{
    SwayKind, SwayRule, SwaySidecar, SwaySidecarEntry, WindFrameState, angular_size_px, flutter_fade,
    lipschitz_swap_multiplier, modal_bend_only, one_px_distance_m, pack_corner_sway_byte, pack_sway_byte,
    random_phase_flutter_control, sway_displace, sway_rules_table, unpack_sway_byte,
};
use cav_render::world::{
    ChunkVertex, Mesh, compute_chunk_sway_bytes, frustum_planes, greedy_mesh_chunk,
    greedy_mesh_chunk_with_sway, inflate_brick_bounds, pack_quads, pack_quads_with_sway, render_source,
    sway_kinds_from_rules, unpack_quad_sway, visible, visible_inflated,
};
use cav_sim::look::LookSpec;
use cav_sim::materials::{MaterialSpec, SwayRuleSpec, sway_rules};
use cav_sim::rig::SwayWindSpec;
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell};
use cav_sim::world::light::{LightParams, LightScene};
use cav_sim::{DrawStyle, Projection, SceneSpec, ViewSpec};

struct Lamps(Vec<EmittingCell>);

impl EmitterField for Lamps {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        Ok(self
            .0
            .iter()
            .copied()
            .filter(|e| (0..3).all(|a| lo[a] <= e.cell[a] && e.cell[a] < lo[a] + 32))
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.0.iter().any(|e| e.cell == cell))
    }
}

fn active_wind(time_s: f64) -> WindFrameState {
    let mut scene = SceneSpec::room();
    scene.wind = Some(SwayWindSpec::default());
    WindFrameState::resolve(&scene, Time::from_seconds(time_s), Vec3::ZERO, true, 0.25)
}

#[test]
fn vsw_1_sidecar_packing_zero_bloat_crack_free_and_pins() {
    assert_eq!(size_of::<SwaySidecarEntry>(), 2, "sidecar must be <= 2 B/voxel");
    assert_eq!(size_of::<[u32; 2]>(), 8, "QuadArena quad stride must stay 8 B");
    assert_eq!(size_of::<GpuRigQuad>(), 32, "GpuRigQuad stride must stay 32 B");

    let mats = vec![
        MaterialSpec::plain("stone", 2600.0, "#707070"),
        MaterialSpec {
            sway: Some(SwayRuleSpec::oak_foliage()),
            ..MaterialSpec::plain("oak foliage", 500.0, "#3a5a28")
        },
    ];
    let raw_rules = sway_rules(&mats);
    let table = sway_rules_table(&raw_rules);
    let rules = vec![SwayRule::of(&table, 0), SwayRule::of(&table, 1)];
    assert_eq!(rules[0].kind(), SwayKind::None);
    assert_eq!(rules[1].kind(), SwayKind::Foliage);

    let rigid_chunk = ChunkCells {
        key: ChunkKey::new(0, 0, 0),
        leaves: vec![Leaf { key: 0, level: 0, count: 1, material: 0 }],
        palette: vec![0],
    };
    let rigid_sidecar = SwaySidecar::for_chunk(&rigid_chunk, &rules);
    assert!(rigid_sidecar.is_empty(), "rigid chunks must carry 0 sidecar bytes");
    assert_eq!(rigid_sidecar.byte_len(), 0);

    let foliage_chunk = ChunkCells {
        key: ChunkKey::new(0, 0, 0),
        leaves: vec![
            Leaf { key: 0, level: 0, count: 1, material: 0 },
            Leaf { key: 1, level: 0, count: 1, material: 1 },
        ],
        palette: vec![0, 1],
    };
    let sway_sidecar = SwaySidecar::for_chunk(&foliage_chunk, &rules);
    assert_eq!(sway_sidecar.byte_len(), 2 * foliage_chunk.leaves.len());
    assert_eq!(sway_sidecar.entries[0].kind(), SwayKind::None);
    assert_eq!(sway_sidecar.entries[1].kind(), SwayKind::Foliage);
    assert!((sway_sidecar.entries[1].weight() - 1.0).abs() < 1e-6);

    // Every 8-bit sidecar payload round-trips cleanly through `QuadArena` `word.y` bits 16..23
    // without touching material, AO, glow, or `word.x`.
    let q_verts = [
        ChunkVertex { cell: [3, 4, 5, 0], attributes: [2, 17, 9, 211] },
        ChunkVertex { cell: [5, 4, 5, 0], attributes: [2, 17, 9, 211] },
        ChunkVertex { cell: [5, 4, 8, 0], attributes: [2, 17, 9, 211] },
        ChunkVertex { cell: [3, 4, 8, 0], attributes: [2, 17, 9, 211] },
    ];
    let mesh = Mesh { vertices: q_verts.to_vec(), indices: vec![0, 1, 2, 0, 2, 3], ao: false };
    let base_packed = pack_quads_with_sway(&mesh, &[])[0];
    for byte in 0u8..=u8::MAX {
        let packed = pack_quads_with_sway(&mesh, &[byte])[0];
        assert_eq!(packed[0], base_packed[0], "word.x must remain unchanged");
        assert_eq!(packed[1] & 0xFF00_FFFF, base_packed[1] & 0xFF00_FFFF, "non-sway word.y bits mutated");
        assert_eq!(unpack_quad_sway(packed), byte, "sway byte round-trip failed for {byte}");
    }

    // Shared corner crack-free invariance across orthogonal cube faces (`+X` and `+Z` corners sharing rest pos).
    let wind = active_wind(2.35);
    let corner_pos = [4.0, 2.5, 9.0];
    let eye = [0.0, 0.0, 1.5];
    for &(kind, spec) in &[
        (SwayKind::Foliage, SwayRuleSpec::oak_foliage()),
        (
            SwayKind::Grass,
            SwayRuleSpec { kind: SwayKind::Grass, amplitude_m: 0.14, ..SwayRuleSpec::oak_foliage() },
        ),
        (
            SwayKind::ClothSail,
            SwayRuleSpec { kind: SwayKind::ClothSail, amplitude_m: 0.18, ..SwayRuleSpec::oak_foliage() },
        ),
        (
            SwayKind::RopeCable,
            SwayRuleSpec { kind: SwayKind::RopeCable, amplitude_m: 0.12, ..SwayRuleSpec::oak_foliage() },
        ),
    ] {
        let rule = SwayRule::from_spec(&spec);
        let sb = pack_sway_byte(kind, 0.75);
        assert_eq!(sb & 0x80, 0, "legacy pack_sway_byte must never set bit 7");
        let d_face_x = sway_displace(corner_pos, 0, sb, rule, &wind, eye, [0, 0]);
        let d_face_z = sway_displace(corner_pos, 0, sb, rule, &wind, eye, [1, 1]);
        assert_eq!(d_face_x.map(f32::to_bits), d_face_z.map(f32::to_bits));
        assert!(
            d_face_x.iter().map(|v| v * v).sum::<f32>().sqrt() > 1e-4,
            "expected non-zero displacement for {kind:?}"
        );

        // Failing control: offsetting along orthogonal face normals splits shared corners.
        let split_x = [d_face_x[0] + 0.05, d_face_x[1], d_face_x[2]];
        let split_z = [d_face_z[0], d_face_z[1], d_face_z[2] + 0.05];
        let gap = ((split_x[0] - split_z[0]).powi(2)
            + (split_x[1] - split_z[1]).powi(2)
            + (split_x[2] - split_z[2]).powi(2))
        .sqrt();
        assert!(gap > 0.07, "face-normal split control should separate corners");
    }

    // Pin invariants for Grass (base w=0), ClothSail (edge w=0), and RopeCable (ends w=0 and w=1).
    let grass_rule =
        SwayRule::from_spec(&SwayRuleSpec { kind: SwayKind::Grass, ..SwayRuleSpec::oak_foliage() });
    let cloth_rule =
        SwayRule::from_spec(&SwayRuleSpec { kind: SwayKind::ClothSail, ..SwayRuleSpec::oak_foliage() });
    let rope_rule =
        SwayRule::from_spec(&SwayRuleSpec { kind: SwayKind::RopeCable, ..SwayRuleSpec::oak_foliage() });

    let (k_none, _) = unpack_sway_byte(0);
    assert_eq!(k_none, SwayKind::None);
    assert_eq!(
        sway_displace(corner_pos, 0, pack_sway_byte(SwayKind::Grass, 0.0), grass_rule, &wind, eye, [0, 0]),
        [0.0; 3]
    );
    assert_eq!(
        sway_displace(
            corner_pos,
            0,
            pack_sway_byte(SwayKind::ClothSail, 0.0),
            cloth_rule,
            &wind,
            eye,
            [0, 0]
        ),
        [0.0; 3]
    );
    assert_eq!(
        sway_displace(corner_pos, 0, pack_sway_byte(SwayKind::RopeCable, 0.0), rope_rule, &wind, eye, [0, 0]),
        [0.0; 3]
    );
    // w=1 -> sin(pi * 1.0) should stay <= 1e-6 at pinned far endpoint.
    let rope_end =
        sway_displace(corner_pos, 0, pack_sway_byte(SwayKind::RopeCable, 1.0), rope_rule, &wind, eye, [0, 0]);
    let end_mag = (rope_end[0] * rope_end[0] + rope_end[1] * rope_end[1] + rope_end[2] * rope_end[2]).sqrt();
    assert!(end_mag < 1e-6, "rope far pin at w=1 moved by {end_mag}");
    let rope_mid =
        sway_displace(corner_pos, 0, pack_sway_byte(SwayKind::RopeCable, 0.5), rope_rule, &wind, eye, [0, 0]);
    let mid_mag = (rope_mid[0] * rope_mid[0] + rope_mid[1] * rope_mid[1] + rope_mid[2] * rope_mid[2]).sqrt();
    assert!(mid_mag > 1e-3, "control: rope midpoint should sway");
}

#[test]
fn vsw_2_data_look_zero_and_beauty_sway_active() {
    assert!(!LookSpec::data().visual_sway);
    assert!(LookSpec::beauty().visual_sway);

    let scene = SceneSpec::room();
    for style in [DrawStyle::Shaded, DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper]
    {
        let v_data = ViewSpec { look: Some(LookSpec::data()), style, ..ViewSpec::home(&scene) };
        let v_beauty = ViewSpec { look: Some(LookSpec::beauty()), style, ..ViewSpec::home(&scene) };
        assert!(!ResolvedLook::of(&v_data).visual_sway);
        assert!(ResolvedLook::of(&v_beauty).visual_sway);
    }

    let mut wind_scene = scene;
    wind_scene.wind = Some(SwayWindSpec::default());
    let wind_off = WindFrameState::resolve(&wind_scene, Time::from_seconds(3.5), Vec3::ZERO, false, 0.2);
    assert_eq!(wind_off, WindFrameState::OFF);

    let rule = SwayRule::from_spec(&SwayRuleSpec::oak_foliage());
    let sb = pack_sway_byte(SwayKind::Foliage, 1.0);
    let disp_data = sway_displace([2.0, 3.0, 9.0], 0, sb, rule, &wind_off, [0.0; 3], [0, 0]);
    assert_eq!(disp_data.map(f32::to_bits), [0, 0, 0], "data look must emit +0.0 displacement");

    // Failing control: resolving with `visual_sway = true` must move the leaf vertex.
    let wind_on = WindFrameState::resolve(&wind_scene, Time::from_seconds(3.5), Vec3::ZERO, true, 0.2);
    let disp_beauty = sway_displace([2.0, 3.0, 9.0], 0, sb, rule, &wind_on, [0.0; 3], [0, 0]);
    let beauty_mag =
        (disp_beauty[0] * disp_beauty[0] + disp_beauty[1] * disp_beauty[1] + disp_beauty[2] * disp_beauty[2])
            .sqrt();
    assert!(beauty_mag > 1e-3, "beauty sway control must produce visible displacement, got {beauty_mag}");

    // Vertical shift invariance (`REBUILD §3.4` / PR #469 blocking fix): shifted ground_z & origin.z
    // must keep `pos_rel.z - pivot_z_rel` unchanged at arbitrary altitudes (both >= 256 m and < 0 m).
    let modal_disp = sway_displace([2.0, 3.0, 6.0], 1, sb, rule, &wind_on, [0.0; 3], [0, 0]);
    for z_shift in [512.0, -50.0] {
        let mut shifted_scene = wind_scene.clone();
        shifted_scene.wind.as_mut().unwrap().ground_z = z_shift;
        let wind_shifted = WindFrameState::resolve(
            &shifted_scene,
            Time::from_seconds(3.5),
            Vec3::new(0.0, 0.0, z_shift),
            true,
            0.2,
        );
        let shifted_modal = sway_displace([2.0, 3.0, 6.0], 1, sb, rule, &wind_shifted, [0.0; 3], [0, 0]);
        assert_eq!(
            shifted_modal.map(f32::to_bits),
            modal_disp.map(f32::to_bits),
            "modal bend must be invariant to vertical shift z={z_shift}"
        );
    }
    let mut high_scene = wind_scene;
    high_scene.wind.as_mut().unwrap().ground_z = 512.0;
    let wind_512 =
        WindFrameState::resolve(&high_scene, Time::from_seconds(3.5), Vec3::new(0.0, 0.0, 512.0), true, 0.2);
    assert_eq!(
        sway_displace([2.0, 3.0, 9.0], 0, sb, rule, &wind_512, [0.0; 3], [0, 0]).map(f32::to_bits),
        disp_beauty.map(f32::to_bits),
        "origin.z = 512 / ground_z = 512 must match origin.z = 0 / ground_z = 0 bit-for-bit"
    );
}

fn splitmix_unit(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / ((1u32 << 24) as f32)
}

#[test]
fn vsw_3_modal_lipschitz_bound_one_px_flutter_fade_and_inflated_bounds() {
    // Build a 40,000-point canopy crown matching `docs/research/sway/visible.py` D2.
    let mut points = Vec::with_capacity(40_000);
    let mut rng = 812_2026u64;
    while points.len() < 40_000 {
        let q0 = splitmix_unit(&mut rng) * 2.0 - 1.0;
        let q1 = splitmix_unit(&mut rng) * 2.0 - 1.0;
        let q2 = splitmix_unit(&mut rng) * 2.0 - 1.0;
        if q0 * q0 + q1 * q1 + q2 * q2 <= 1.0 {
            points.push([3.2 * q0, 3.2 * q1, 9.5 + 2.6 * q2]);
        }
    }

    let (lip_modal, mult_modal) =
        lipschitz_swap_multiplier(&points, 0.8, 0.05, &|p| modal_bend_only(p, 0.5, 12.0, 0.0));
    eprintln!("VSW-3 modal bend: L={lip_modal:.4}, 1+L={mult_modal:.4} (limit <= 1.25)");
    assert!(mult_modal <= 1.25, "modal swap multiplier 1+L={mult_modal:.4} > 1.25");

    // Failing control (`visible.py` D2): per-leaf random phase across 0.15 m cells breaks 1+L <= 1.25.
    let (lip_rand, mult_rand) =
        lipschitz_swap_multiplier(&points, 0.8, 0.05, &|p| random_phase_flutter_control(p, 0.03, 0.15));
    eprintln!("VSW-3 random-phase control: L={lip_rand:.4}, 1+L={mult_rand:.4}");
    assert!(lip_rand >= 1.14 && mult_rand >= 2.14, "control failed: 1+L={mult_rand:.4}");

    // `sway_displace` at far distance (>= 72.0 m) retains only smooth modal bend (`<= 1.25`) and zeros flutter.
    let rule = SwayRule::from_spec(&SwayRuleSpec::oak_foliage());
    let wind = active_wind(4.1);
    let sb = pack_sway_byte(SwayKind::Foliage, 1.0);
    let far_eye = [0.0, -85.0, 4.0];
    let (_, mult_far) = lipschitz_swap_multiplier(&points, 0.8, 0.05, &|p| {
        sway_displace(p, 0, sb, rule, &wind, far_eye, [0, 0])
    });
    assert!(mult_far <= 1.25, "far sway_displace multiplier 1+L={mult_far:.4} > 1.25");

    // 1 px angular size distance check (`κ · A · s` = 72.46 m for A = 0.03 m).
    let d_1px = one_px_distance_m(0.03);
    assert!((d_1px - 72.46).abs() < 0.1, "expected 72.46 m, got {d_1px:.2}");
    assert!(angular_size_px(0.03, 72.5) < 1.0);
    assert_eq!(flutter_fade(72.0, 0, 72.0), 0.0);
    assert_eq!(flutter_fade(120.0, 0, 72.0), 0.0);
    assert_eq!(flutter_fade(8.0, 1, 72.0), 0.0, "coarse LOD level 1 must show zero flutter");
    assert_eq!(flutter_fade(8.0, 2, 72.0), 0.0, "coarse LOD level 2 must show zero flutter");
    let d_far = sway_displace([0.0, 0.0, 8.0], 0, sb, rule, &wind, [0.0, -80.0, 8.0], [0, 0]);
    assert_eq!(d_far[2], 0.0, "far level-0 vertex must have zero vertical flutter");
    let d_coarse = sway_displace([0.0, 0.0, 8.0], 1, sb, rule, &wind, [0.0, -5.0, 8.0], [0, 0]);
    assert_eq!(d_coarse[2], 0.0, "coarse level-1 vertex must have zero vertical flutter");

    // Near vertex (`dist = 5 m, level = 0`) has active flutter (`z != 0`), confirming the fade is not identically 0.
    let d_near = sway_displace([1.3, 2.7, 8.1], 0, sb, rule, &wind, [0.0, -4.0, 8.0], [0, 0]);
    assert!(d_near[2].abs() > 1e-4, "near control must flutter vertically, got {}", d_near[2]);

    // Frustum bounds inflation retains boundary boxes within sway amplitude `A = 0.11 m`.
    let mut v = ViewSpec::home(&SceneSpec::room());
    v.projection = Projection::Perspective;
    v.target = [0.0, 0.0, 0.0];
    v.yaw = 0.0;
    v.pitch = 0.0;
    v.distance = 20.0;
    let cam = cav_render::Camera::new(&v, 1.0);
    let planes = frustum_planes(&cam.view_proj).map(|p| p.map(|x| x as f32));
    // Step along +X until the 2 m box exits the uninflated frustum by <= 0.02 m.
    let mut lo_edge = [0.0f32, -1.0, -1.0];
    assert!(visible(&planes, lo_edge, 2.0), "origin box should start inside frustum");
    for step in 1..2000u32 {
        lo_edge[0] = step as f32 * 0.02;
        if !visible(&planes, lo_edge, 2.0) {
            break;
        }
    }
    assert!(!visible(&planes, lo_edge, 2.0), "uninflated boundary box must exit frustum");
    assert!(
        visible_inflated(&planes, lo_edge, 2.0, 0.11),
        "inflated box by 0.11 m at x={} must stay visible so swaying corners do not pop",
        lo_edge[0]
    );
    let (inf_lo, inf_hi) = inflate_brick_bounds([0.0, 0.0, 0.0], [8.0, 8.0, 8.0], 0.11);
    assert_eq!(inf_lo, [-0.11, -0.11, -0.11]);
    assert_eq!(inf_hi, [8.11, 8.11, 8.11]);
}

#[test]
fn vsw_4_light_volume_zero_flicker_600_frames() {
    // Emissive lamp beside stationary foliage chunk (`emissive-light.md` rules, 600 frames).
    let field = Lamps(vec![EmittingCell {
        cell: [10, 10, 10],
        emission: Emission::from_linear_rgb([6.0, 4.0, 2.0], false).expect("emission"),
    }]);
    let emitters = EmitterTree::build(&field, &[ChunkKey::new(0, 0, 0)], 4, 1).expect("emitter tree");
    let light_scene = LightScene::new(
        &field,
        &emitters,
        None,
        LightParams { shadows: false, ..LightParams::new(0.25, [0.0; 3]) },
    )
    .expect("light scene");
    let flat = light_scene.flatten();

    let mut clipmap = Clipmap::new(0.25);
    let static_eye = [2.5, 2.5, 2.5];
    // Drain initial clipmap fills.
    while !clipmap.plan(static_eye, 65_536).is_empty() {}

    // Probe in half-voxels on the lit side (`face 1 = -x`) adjacent to emitting lamp cell [10, 10, 10].
    let probe_rest_hv = [23i32, 21, 21];
    let baseline = flat.ambient_cube(probe_rest_hv).faces;
    assert!(
        baseline[1].iter().all(|&c| c > 0.0),
        "probe face -x must receive non-zero lamp irradiance, got {:?}",
        baseline[1]
    );
    let baseline_bits = baseline.map(|f| f.map(f32::to_bits));

    let rule = SwayRule::from_spec(&SwayRuleSpec { amplitude_m: 0.30, ..SwayRuleSpec::oak_foliage() });
    let sb = pack_sway_byte(SwayKind::Foliage, 1.0);

    let mut unstable_control = 0usize;
    for frame in 0..600u32 {
        let t = f64::from(frame) / 60.0;
        let wind = active_wind(t);
        // 1. Real system: light volume reads rest coordinates and static camera snap -> zero fills, zero change.
        let fills = clipmap.plan(static_eye, u64::MAX);
        assert!(fills.is_empty(), "frame {frame}: light volume clipmap must never recompute");
        let eval_rest = flat.ambient_cube(probe_rest_hv).faces.map(|f| f.map(f32::to_bits));
        assert_eq!(eval_rest, baseline_bits, "frame {frame}: rest-locked light volume flickered");

        // 2. Failing control: shifting light sample coordinate by vertex sway creates temporal flicker.
        let disp = sway_displace([12.0, 12.0, 9.5], 0, sb, rule, &wind, [0.0, -5.0, 2.0], [0, 0]);
        let perturbed_x = probe_rest_hv[0] + (disp[0] / 0.125).round() as i32;
        let perturbed_y = probe_rest_hv[1] + (disp[1] / 0.125).round() as i32;
        let eval_swayed = flat
            .ambient_cube([perturbed_x, perturbed_y, probe_rest_hv[2]])
            .faces
            .map(|f| f.map(f32::to_bits));
        if eval_swayed != baseline_bits {
            unstable_control += 1;
        }
    }
    assert!(unstable_control > 0, "control: swaying the light sample must flicker over 600 frames");
}

#[test]
fn vsw_5_wgsl_parses_cleanly_in_naga_and_wgsl_modules() {
    for (name, src) in [
        ("world_render+sway", render_source()),
        ("world_cull", include_str!("../src/world_cull.wgsl").to_string()),
        ("rig", cav_render::rig::render_source()),
    ] {
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{name} failed naga WGSL parse:\n{e}"));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} failed naga WebGPU core validation: {e:?}"));
    }
    let web_rs = include_str!("../../../xtask/src/web.rs");
    assert!(web_rs.contains("sway.wgsl"), "VSW-5: sway.wgsl must be listed in WGSL_MODULES");
    assert!(web_rs.contains("rig.wgsl"), "VSW-5: rig.wgsl must be listed in WGSL_MODULES");

    // Failing control: invalid WGSL fails parse.
    assert!(naga::front::wgsl::parse_str("fn bad() -> MissingType { return 0; }").is_err());
}

#[test]
fn vsw_6_world_chunk_sway_weight_packing_and_rope_pendulum() {
    use cav_core::voxel::morton::encode;
    let cell_idx = |x: u32, y: u32, z: u32| -> usize { ((z * 32 + y) * 32 + x) as usize };

    // Material palette:
    // 0: stone (rigid)
    // 1: grass
    // 2: foliage
    // 3: cloth sail
    // 4: rope cable
    // 5: hanging rope
    let mats = vec![
        MaterialSpec::plain("stone", 2600.0, "#707070"),
        MaterialSpec {
            sway: Some(SwayRuleSpec { kind: SwayKind::Grass, ..SwayRuleSpec::oak_foliage() }),
            ..MaterialSpec::plain("grass", 400.0, "#4b7f32")
        },
        MaterialSpec {
            sway: Some(SwayRuleSpec::oak_foliage()),
            ..MaterialSpec::plain("oak foliage", 500.0, "#3a5a28")
        },
        MaterialSpec {
            sway: Some(SwayRuleSpec { kind: SwayKind::ClothSail, ..SwayRuleSpec::oak_foliage() }),
            ..MaterialSpec::plain("cloth", 300.0, "#d8d0c0")
        },
        MaterialSpec {
            sway: Some(SwayRuleSpec { kind: SwayKind::RopeCable, ..SwayRuleSpec::oak_foliage() }),
            ..MaterialSpec::plain("rope cable", 900.0, "#8a6d48")
        },
        MaterialSpec {
            sway: Some(SwayRuleSpec { kind: SwayKind::RopeHanging, ..SwayRuleSpec::oak_foliage() }),
            ..MaterialSpec::plain("hanging chain", 7800.0, "#3a3a3a")
        },
    ];
    let kinds = sway_kinds_from_rules(&sway_rules(&mats));

    // Rigid chunk returns None and identical greedy-merged quads.
    let rigid = ChunkCells {
        key: ChunkKey::new(0, 0, 0),
        leaves: vec![
            Leaf { key: encode([4, 4, 4]), level: 0, count: 1, material: 0 },
            Leaf { key: encode([5, 4, 4]), level: 0, count: 1, material: 0 },
        ],
        palette: vec![0],
    };
    assert!(compute_chunk_sway_bytes(&rigid, [None; 6], &kinds).is_none());
    let (m_sway, sb_sway) = greedy_mesh_chunk_with_sway(&rigid, [None; 6], 0, None);
    let m_plain = greedy_mesh_chunk(&rigid, [None; 6], 0);
    assert_eq!(pack_quads(&m_plain), pack_quads_with_sway(&m_sway, &sb_sway));

    // Build combined showcase chunk testing all 5 sway kinds + anchoring rules.
    let mut leaves = Vec::new();
    // 1) ClothSail: mast along z=2..=5 at (2, 10), flag flying +x for x=3..=8 at z=4, y=10.
    for z in 2..=5u32 {
        leaves.push(Leaf { key: encode([2, 10, z]), level: 0, count: 1, material: 0 });
    }
    for x in 3..=8u32 {
        leaves.push(Leaf { key: encode([x, 10, 4]), level: 0, count: 1, material: 3 });
    }
    // 2) RopeCable: anchors at (2, 16, 6) and (10, 16, 6), span x=3..=9.
    leaves.push(Leaf { key: encode([2, 16, 6]), level: 0, count: 1, material: 0 });
    leaves.push(Leaf { key: encode([10, 16, 6]), level: 0, count: 1, material: 0 });
    for x in 3..=9u32 {
        leaves.push(Leaf { key: encode([x, 16, 6]), level: 0, count: 1, material: 4 });
    }
    // 3) RopeHanging: upper bracket at (14, 16, 12), chain z=11..=7, solid lantern bob at z=6.
    leaves.push(Leaf { key: encode([14, 16, 12]), level: 0, count: 1, material: 0 });
    for z in 7..=11u32 {
        leaves.push(Leaf { key: encode([14, 16, z]), level: 0, count: 1, material: 5 });
    }
    leaves.push(Leaf { key: encode([14, 16, 6]), level: 0, count: 1, material: 0 });
    // 4) Grass: stone ground at (20, 4, 1), blade z=2..=4.
    leaves.push(Leaf { key: encode([20, 4, 1]), level: 0, count: 1, material: 0 });
    for z in 2..=4u32 {
        leaves.push(Leaf { key: encode([20, 4, z]), level: 0, count: 1, material: 1 });
    }
    // 5) Foliage: trunk at (24, 24, 5), leaves stretching x=25..=29.
    leaves.push(Leaf { key: encode([24, 24, 5]), level: 0, count: 1, material: 0 });
    for x in 25..=29u32 {
        leaves.push(Leaf { key: encode([x, 24, 5]), level: 0, count: 1, material: 2 });
    }

    let chunk = ChunkCells { key: ChunkKey::new(0, 0, 0), leaves, palette: vec![0, 1, 2, 3, 4, 5] };
    let grid = compute_chunk_sway_bytes(&chunk, [None; 6], &kinds).expect("sway bytes");

    // Verify ClothSail weights (0 at mast x=3, ~1.0 at tip x=8).
    let (k_cloth_pin, w_cloth_pin) = unpack_sway_byte(grid[cell_idx(3, 10, 4)]);
    let (k_cloth_tip, w_cloth_tip) = unpack_sway_byte(grid[cell_idx(8, 10, 4)]);
    assert_eq!(k_cloth_pin, SwayKind::ClothSail);
    assert_eq!(k_cloth_tip, SwayKind::ClothSail);
    assert!(w_cloth_pin < 0.05, "mast contact must stay pinned, got {w_cloth_pin}");
    assert!(w_cloth_tip > 0.9, "free cloth tip must reach full weight, got {w_cloth_tip}");

    // Verify RopeCable weights (0 at x=3, ~0.5 at midspan x=6, 1 at x=9).
    let (k_r0, w_r0) = unpack_sway_byte(grid[cell_idx(3, 16, 6)]);
    let (k_rmid, w_rmid) = unpack_sway_byte(grid[cell_idx(6, 16, 6)]);
    let (k_r1, w_r1) = unpack_sway_byte(grid[cell_idx(9, 16, 6)]);
    assert_eq!((k_r0, k_rmid, k_r1), (SwayKind::RopeCable, SwayKind::RopeCable, SwayKind::RopeCable));
    assert!(w_r0 < 0.05 && w_r1 > 0.95, "endpoints must encode span edges: w0={w_r0} w1={w_r1}");
    assert!((w_rmid - 0.5).abs() < 0.1, "midspan should be near 0.5, got {w_rmid}");

    // Verify RopeHanging weights (0 at top z=11 touching bracket, ~1.0 at bottom z=7 above lantern bob).
    let (k_htop, w_htop) = unpack_sway_byte(grid[cell_idx(14, 16, 11)]);
    let (k_hmid, w_hmid) = unpack_sway_byte(grid[cell_idx(14, 16, 9)]);
    let (k_hbot, w_hbot) = unpack_sway_byte(grid[cell_idx(14, 16, 7)]);
    assert_eq!(
        (k_htop, k_hmid, k_hbot),
        (SwayKind::RopeHanging, SwayKind::RopeHanging, SwayKind::RopeHanging)
    );
    assert!(w_htop < 0.05, "upper bracket pin must stay anchored, got {w_htop}");
    assert!(
        w_hmid > w_htop && w_hbot > w_hmid && w_hbot > 0.9,
        "monotone hang: {w_htop} < {w_hmid} < {w_hbot}"
    );

    // Verify Grass (0 at z=2 -> 1 at z=4) and Foliage (0.35 near wood -> 1.0 outer).
    assert!(unpack_sway_byte(grid[cell_idx(20, 4, 2)]).1 < 0.05);
    assert!(unpack_sway_byte(grid[cell_idx(20, 4, 4)]).1 > 0.95);
    let w_fol_near = unpack_sway_byte(grid[cell_idx(25, 24, 5)]).1;
    let w_fol_outer = unpack_sway_byte(grid[cell_idx(29, 24, 5)]).1;
    assert!((w_fol_near - 0.35).abs() < 0.06, "foliage joint weight={w_fol_near}");
    assert!(w_fol_outer > 0.9, "foliage tip weight={w_fol_outer}");

    // Greedy meshing with sway preserves multiple distinct quantized weights in QuadArena packed output!
    let (mesh, quad_sway) = greedy_mesh_chunk_with_sway(&chunk, [None; 6], 0, Some(&grid));
    assert_eq!(quad_sway.len(), mesh.vertices.len() / 4);
    let packed = pack_quads_with_sway(&mesh, &quad_sway);
    let mut distinct_cloth_weights = std::collections::BTreeSet::new();
    for p in packed {
        let sb = unpack_quad_sway(p);
        let (k, w) = unpack_sway_byte(sb);
        if k == SwayKind::ClothSail {
            distinct_cloth_weights.insert((w * 31.0).round() as u8);
        }
    }
    assert!(
        distinct_cloth_weights.len() >= 4,
        "sway-split greedy meshing must emit multiple cloth weights, got {distinct_cloth_weights:?}"
    );

    // Coherent pendulum test for RopeHanging: vertical chain segments share sway direction (positive dot product).
    let hang_rule = SwayRule::from_spec(&SwayRuleSpec {
        kind: SwayKind::RopeHanging,
        amplitude_m: 0.25,
        ..SwayRuleSpec::oak_foliage()
    });
    let wind = active_wind(1.8);
    let eye = [0.0, 0.0, 1.5];
    let d_mid = sway_displace([14.0, 16.0, 9.0], 0, grid[cell_idx(14, 16, 9)], hang_rule, &wind, eye, [0, 0]);
    let d_bot = sway_displace([14.0, 16.0, 7.0], 0, grid[cell_idx(14, 16, 7)], hang_rule, &wind, eye, [0, 0]);
    let dot_xy = d_mid[0] * d_bot[0] + d_mid[1] * d_bot[1];
    let mag_mid = (d_mid[0] * d_mid[0] + d_mid[1] * d_mid[1]).sqrt();
    let mag_bot = (d_bot[0] * d_bot[0] + d_bot[1] * d_bot[1]).sqrt();
    assert!(mag_bot > mag_mid && dot_xy > 0.0, "pendulum must swing coherently: mid={d_mid:?} bot={d_bot:?}");
}

#[test]
fn vsw_7_watertight_corner_pins_canonical_rules_and_chunk_boundary() {
    use std::collections::BTreeMap;

    use cav_core::voxel::morton::encode;
    use cav_render::world::{canonical_sway_rules, mesh_with_world_sway_into};

    let mats = vec![
        MaterialSpec::plain("stone", 2600.0, "#707070"),
        MaterialSpec {
            sway: Some(SwayRuleSpec {
                kind: SwayKind::ClothSail,
                amplitude_m: 0.28,
                frequency_hz: 1.4,
                ..SwayRuleSpec::oak_foliage()
            }),
            ..MaterialSpec::plain("cloth-red", 320.0, "#c83228")
        },
        MaterialSpec {
            sway: Some(SwayRuleSpec {
                kind: SwayKind::ClothSail,
                amplitude_m: 0.16,
                frequency_hz: 0.9,
                ..SwayRuleSpec::oak_foliage()
            }),
            ..MaterialSpec::plain("cloth-gold", 320.0, "#e2b238")
        },
    ];
    let raw_rules = sway_rules(&mats);
    let canon = canonical_sway_rules(&raw_rules);
    assert_eq!(canon[2], canon[4], "same SwayKind materials must share canonical row0");
    assert_eq!(canon[3], canon[5], "same SwayKind materials must share canonical row1");
    let kinds = sway_kinds_from_rules(&canon);

    // Build a rigid mast at x=28 in chunk (0,0,0) with a striped red/gold flag spanning across the
    // chunk boundary (x=29..31 in chunk 0 and x=0..3 in chunk 1), y=10, z=4..7.
    let mut leaves0 = Vec::new();
    for z in 2..=9u32 {
        leaves0.push(Leaf { key: encode([28, 10, z]), level: 0, count: 1, material: 0 });
    }
    for z in 4..=7u32 {
        let mat = if z % 2 == 0 { 1 } else { 2 };
        for x in 29..=31u32 {
            leaves0.push(Leaf { key: encode([x, 10, z]), level: 0, count: 1, material: mat });
        }
    }
    let mut leaves1 = Vec::new();
    for z in 4..=7u32 {
        let mat = if z % 2 == 0 { 1 } else { 2 };
        for x in 0..=3u32 {
            leaves1.push(Leaf { key: encode([x, 10, z]), level: 0, count: 1, material: mat });
        }
    }
    let c0 = ChunkCells { key: ChunkKey::new(0, 0, 0), leaves: leaves0, palette: vec![0, 1, 2] };
    let c1 = ChunkCells { key: ChunkKey::new(1, 0, 0), leaves: leaves1, palette: vec![0, 1, 2] };

    for want_ao in [false, true] {
        let (mut m0, mut s0) = (Mesh::default(), Vec::new());
        let (mut m1, mut s1) = (Mesh::default(), Vec::new());
        mesh_with_world_sway_into(
            &c0,
            [None, Some(&c1), None, None, None, None],
            want_ao,
            &kinds,
            &mut m0,
            &mut s0,
        );
        mesh_with_world_sway_into(
            &c1,
            [Some(&c0), None, None, None, None, None],
            want_ao,
            &kinds,
            &mut m1,
            &mut s1,
        );

        let mut vertex_pins: BTreeMap<[i32; 3], u8> = BTreeMap::new();
        for (x_off, mesh, sway) in [(0i32, &m0, &s0), (32i32, &m1, &s1)] {
            for (quad, &sb) in mesh.vertices.as_chunks::<4>().0.iter().zip(sway) {
                let mat = quad[0].attributes[1];
                if mat == 0 {
                    assert_eq!(sb, 0, "rigid mast quad must have sway_byte == 0");
                    continue;
                }
                assert_ne!(sb & 0x80, 0, "swaying world quad must use per-corner pin mask");
                assert_eq!(sb & 7, SwayKind::ClothSail.as_u8());
                let face = usize::from(quad[0].attributes[0]);
                let axis = face / 2;
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let plane = quad[0].cell[axis];
                let a = quad[0].cell[u];
                let b = quad[0].cell[v];
                let w = quad[2].cell[u] - a;
                let h = quad[2].cell[v] - b;
                assert_eq!((w, h), (1, 1), "ClothSail quad must stay 1x1 to prevent bowing cracks");
                for (ci, (du, dv)) in [(0, 0), (w, 0), (0, h), (w, h)].into_iter().enumerate() {
                    let mut c = [0i32; 3];
                    c[axis] = i32::from(plane);
                    c[u] = i32::from(a + du);
                    c[v] = i32::from(b + dv);
                    c[0] += x_off;
                    let pin = (sb >> (3 + ci)) & 1;
                    // Every corner touching the mast (x=29) must be pinned (0); all further corners free (1).
                    let expect_pin = u8::from(c[0] > 29);
                    assert_eq!(pin, expect_pin, "wrong corner pin at global vertex {c:?} (ao={want_ao})");
                    if let Some(&prev) = vertex_pins.get(&c) {
                        assert_eq!(prev, pin, "shared vertex {c:?} pin mismatch across adjacent quads");
                    } else {
                        vertex_pins.insert(c, pin);
                    }
                }
            }
        }
        // Verify boundary vertices at x=32 are shared seamlessly across chunk 0 and chunk 1.
        assert!(vertex_pins.contains_key(&[32, 10, 5]));
    }

    // Verify bit-7 separation: legacy `pack_sway_byte` never sets bit 7 (`0x80`), and `0x80`-tagged
    // `pack_corner_sway_byte` decodes each corner `(0,0),(1,0),(0,1),(1,1)` identically across
    // all 5 SwayKinds in `sway_displace` (zero when pinned, matching free displacement when free).
    let wind = active_wind(2.1);
    let eye = [0.0, 0.0, 1.5];
    let p = [7.25, 2.5, 6.0];
    for kind in
        [SwayKind::Foliage, SwayKind::Grass, SwayKind::ClothSail, SwayKind::RopeCable, SwayKind::RopeHanging]
    {
        for w in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let legacy = pack_sway_byte(kind, w);
            assert_eq!(legacy & 0x80, 0, "legacy pack_sway_byte({kind:?}, {w}) set bit 7");
            assert_eq!(unpack_sway_byte(legacy).0, kind);
        }
        let rule = SwayRule::from_spec(&SwayRuleSpec { kind, ..SwayRuleSpec::oak_foliage() });
        // Corner (0,0)=0, (1,0)=1, (0,1)=0, (1,1)=1 -> mask = 0b1010 = 10.
        let sb = pack_corner_sway_byte(kind, 0b1010);
        assert_ne!(sb & 0x80, 0);
        assert_eq!(sway_displace(p, 0, sb, rule, &wind, eye, [0, 0]), [0.0; 3]);
        assert_eq!(sway_displace(p, 0, sb, rule, &wind, eye, [0, 1]), [0.0; 3]);
        let d10 = sway_displace(p, 0, sb, rule, &wind, eye, [1, 0]);
        let d11 = sway_displace(p, 0, sb, rule, &wind, eye, [1, 1]);
        let d_untagged = sway_displace(p, 0, 0, rule, &wind, eye, [0, 0]);
        assert_eq!(d10.map(f32::to_bits), d11.map(f32::to_bits));
        assert_eq!(d10.map(f32::to_bits), d_untagged.map(f32::to_bits));
        let mag = (d10[0] * d10[0] + d10[1] * d10[1] + d10[2] * d10[2]).sqrt();
        assert!(mag > 1e-4, "free corner for {kind:?} must move, got {mag}");
    }
}

#[test]
fn vsw_7_library_forest_foliage_sway_is_visible_and_lipschitz_safe() {
    for scene_name in ["alpine-valley", "aegean-village", "tree-arboretum", "lighting-plaza"] {
        let scene = cav_sim::load(scene_name).unwrap_or_else(|e| panic!("load {scene_name}: {e}"));
        let world = scene.world.as_ref().expect("world");
        let wind =
            WindFrameState::resolve(&scene, Time::from_seconds(1.5), Vec3::ZERO, scene.look.visual_sway, 1.0);
        let rules =
            cav_render::world::canonical_sway_rules(&cav_sim::materials::sway_rules(&world.materials));
        let foliage_idx = world
            .materials
            .iter()
            .position(|m| m.sway.as_ref().is_some_and(|s| s.kind == SwayKind::Foliage))
            .unwrap_or_else(|| panic!("{scene_name} missing Foliage material"));
        let rule = SwayRule::of(&rules, foliage_idx);
        let sb = pack_sway_byte(SwayKind::Foliage, 1.0);
        let disp_top = sway_displace([10.0, 12.0, 7.5], 1, sb, rule, &wind, [0.0, -40.0, 5.0], [0, 0]);
        let disp_mag = (disp_top[0] * disp_top[0] + disp_top[1] * disp_top[1]).sqrt();
        let min_disp = if scene_name == "lighting-plaza" { 0.05 } else { 0.08 };
        assert!(
            disp_mag >= min_disp,
            "{scene_name}: static forest LOD foliage at 7.5 m should visibly sway (>= {min_disp} m), got {disp_mag:.4} m"
        );
        let (_, swap_mult) = cav_render::sway::sway_lipschitz_bound(rule, &wind, 250.0);
        assert!(
            swap_mult <= 1.25,
            "{scene_name}: foliage Lipschitz swap multiplier {swap_mult:.3} exceeded 1.25"
        );
    }
}
