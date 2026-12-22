//! TASK-S21-13 (`T10`): GPU integration tests for incremental relighting, cut-off bounded
//! dirtying (`E_min = 2^-10 * pi`), 6-neighbour cover/uncover rule, short `RelightFade` blend,
//! chunk streaming, and paired failing controls (`SkipDirtyControl`, `IgnoreSixNeighboursControl`).
//!
//! Run on GPU hardware via `cargo nextest run -p cav-render --test gpu_relight`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, RwLock};

use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::emitter::{Emission, Lobe};
use cav_core::voxel::ray::Occupancy;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_render::light_volume::{
    DEFAULT_RELIGHT_FADE_SECS, LEVELS, LightVolume, RelightFade, SIDE, cell_voxels, texel_of,
};
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::{EmissiveQuality, LookSpec};
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::relight::{DEFAULT_SHADOW_PAD_VOXELS, RelightControl, RelightEdit};
use cav_sim::world::light::{LightParams, LightScene};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection};

const PITCH: f64 = 0.25;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn between(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo) as u64) as i64
    }
}

#[derive(Clone, Default)]
struct TestWorld {
    emit: BTreeMap<[i64; 3], Emission>,
    block: BTreeSet<[i64; 3]>,
}

impl TestWorld {
    fn lamp(&mut self, cell: [i64; 3], rgb: [f64; 3], volume: bool) {
        self.emit.insert(cell, Emission::from_linear_rgb(rgb, volume).expect("valid emission"));
    }

    fn is_solid(&self, cell: [i64; 3]) -> bool {
        self.block.contains(&cell) || self.emit.contains_key(&cell)
    }

    fn collect_in(&self, lo: [i64; 3], hi: [i64; 3]) -> Vec<[i64; 3]> {
        let mut out = Vec::new();
        for &c in self.block.iter().chain(self.emit.keys()) {
            if (0..3).all(|a| lo[a] <= c[a] && c[a] < hi[a]) {
                out.push(c);
            }
        }
        out
    }
}

impl EmitterField for TestWorld {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        Ok(self
            .emit
            .iter()
            .filter(|(c, _)| (0..3).all(|a| lo[a] <= c[a] && c[a] < lo[a] + 32))
            .map(|(&cell, &emission)| EmittingCell { cell, emission })
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.is_solid(cell))
    }
}

fn build_tree(field: &TestWorld, top: u8) -> EmitterTree {
    let chunks: Vec<ChunkKey> =
        field.emit.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    if chunks.is_empty() {
        EmitterTree::from_chunks(Vec::new(), top).expect("empty tree")
    } else {
        EmitterTree::build(field, &chunks, top, 1).expect("tree build")
    }
}

fn build_occupancy(field: &TestWorld) -> Occupancy {
    let mut bricks: BTreeMap<ChunkKey, Brick> = BTreeMap::new();
    for &c in field.block.iter().chain(field.emit.keys()) {
        let key = chunk_of(c);
        let b = bricks.entry(key).or_insert_with(|| Brick::empty(0, key));
        b.set([0, 1, 2].map(|a| c[a].rem_euclid(32) as u32));
    }
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    Occupancy::new(grid, bricks.into_values())
}

fn half(bits: u16) -> f32 {
    let (sign, exp, frac) = ((bits >> 15) & 1, i32::from((bits >> 10) & 31), u32::from(bits & 1023));
    let v = match exp {
        0 => frac as f32 * 2.0f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + frac as f32 / 1024.0) * 2.0f32.powi(exp - 15),
    };
    if sign == 1 { -v } else { v }
}

fn texel_raw(bytes: &[u8], t: [u32; 3], face: usize) -> [u16; 4] {
    let at = ((face as u32 * 64 + t[2]) * 64 + t[1]) * 64 + t[0];
    let o = at as usize * 8;
    std::array::from_fn(|c| u16::from_le_bytes([bytes[o + 2 * c], bytes[o + 2 * c + 1]]))
}

fn texel(bytes: &[u8], t: [u32; 3], face: usize) -> [f32; 4] {
    texel_raw(bytes, t, face).map(half)
}

fn filled(
    gpu: &Gpu,
    volume: &mut LightVolume,
    eye: [f64; 3],
    solid: &dyn Fn(usize, [i64; 3]) -> bool,
) -> [Vec<u8>; 3] {
    for frame in 0..2_000 {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let fills = volume.update(gpu, &mut encoder, eye, 1 << 22, solid);
        gpu.queue.submit([encoder.finish()]);
        gpu.wait_idle().expect("gpu idle");
        if fills.is_empty() {
            break;
        }
        assert!(frame < 1_999, "the fill never finishes");
    }
    std::array::from_fn(|k| volume.read_level(gpu, k).expect("read level"))
}

fn solid_for_field(field: &TestWorld) -> impl Fn(usize, [i64; 3]) -> bool + '_ {
    move |level: usize, cell: [i64; 3]| {
        let s = cell_voxels(level);
        let lo = cell.map(|v| v * s);
        let hi = lo.map(|v| v + s);
        !field.collect_in(lo, hi).is_empty()
    }
}

fn diff_resident_texels(vol: &LightVolume, a: &[Vec<u8>; 3], b: &[Vec<u8>; 3]) -> usize {
    let mut diffs = 0usize;
    for k in 0..LEVELS {
        let box_k = vol.clipmap().resident(k).expect("resident box");
        for cz in box_k.lo[2]..box_k.hi[2] {
            for cy in box_k.lo[1]..box_k.hi[1] {
                for cx in box_k.lo[0]..box_k.hi[0] {
                    let t = texel_of([cx, cy, cz], SIDE);
                    for f in 0..6 {
                        if texel_raw(&a[k], t, f) != texel_raw(&b[k], t, f) {
                            diffs += 1;
                        }
                    }
                }
            }
        }
    }
    diffs
}

fn build_fresh_volume(
    gpu: &Gpu,
    field: &TestWorld,
    top: u8,
    params: LightParams,
    extent: i64,
    eye: [f64; 3],
) -> (LightVolume, [Vec<u8>; 3]) {
    let tree = build_tree(field, top);
    let occ = build_occupancy(field);
    let scene = LightScene::new(field, &tree, Some(&occ), params).expect("fresh scene");
    let flat = scene.flatten();
    let mut vol = LightVolume::new(gpu, PITCH);
    vol.set_extent(extent);
    vol.set_scene(gpu, &flat).expect("fresh set_scene");
    if params.shadows {
        let snap = field.clone();
        vol.set_shadows(Some(Box::new(move |lo, hi| snap.collect_in(lo, hi))));
    }
    let bytes = filled(gpu, &mut vol, eye, &solid_for_field(field));
    (vol, bytes)
}

#[test]
fn gpu_t10_100_random_edits_match_fresh_volume_bit_for_bit_and_controls_fail() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let top = 3u8;
    let params = LightParams::new(PITCH, [0.0; 3]);
    let eye = [8.0, 4.0, 4.0];

    let mut field = TestWorld::default();
    // Bright emitters (`radiance >= 20`, `r_cut >= 20.1 m`) so all resident texels of the 8^3
    // test clipmap fall inside `r_cut`, verifying 0-differing-byte identity across 100 edits.
    field.lamp([31, 14, 14], [30.0, 22.0, 20.0], false);
    field.lamp([15, 16, 16], [24.0, 24.0, 28.0], false);
    field.lamp([36, 18, 16], [20.0, 32.0, 24.0], true);
    field.block.insert([22, 16, 16]);

    let shared_world = Arc::new(RwLock::new(field.clone()));
    let shadow_reader = Arc::clone(&shared_world);
    let mut inc_tree = build_tree(&field, top);
    let mut inc_occ = build_occupancy(&field);
    let mut inc_scene = LightScene::new(&field, &inc_tree, Some(&inc_occ), params).expect("scene");
    let init_flat = inc_scene.flatten();

    let mut inc_vol = LightVolume::new(&gpu, PITCH);
    inc_vol.set_extent(8);
    inc_vol.set_scene(&gpu, &init_flat).expect("set_scene");
    inc_vol.set_shadows(Some(Box::new(move |lo, hi| shadow_reader.read().expect("lock").collect_in(lo, hi))));
    let _ = filled(&gpu, &mut inc_vol, eye, &solid_for_field(&field));

    let mut rng = Rng(0x2026_1221_5211_3010);
    for step in 0..100u32 {
        let edit = match step {
            0 => {
                field.block.insert([32, 14, 14]);
                RelightEdit::occluder([32, 14, 14])
            }
            1 => {
                field.block.remove(&[32, 14, 14]);
                RelightEdit::occluder([32, 14, 14])
            }
            _ => match rng.below(5) {
                0 => {
                    let cell = [rng.between(12, 44), rng.between(8, 24), rng.between(8, 24)];
                    let rgb = [0, 1, 2].map(|_| 20.0 + (rng.below(300) as f64) / 10.0);
                    field.block.remove(&cell);
                    field.lamp(cell, rgb, rng.below(6) == 0);
                    RelightEdit::emitter(cell)
                }
                1 => {
                    if field.emit.len() > 2
                        && let Some(&cell) =
                            field.emit.keys().nth(rng.below(field.emit.len() as u64) as usize)
                    {
                        field.emit.remove(&cell);
                        RelightEdit::emitter(cell)
                    } else {
                        let cell = [rng.between(12, 44), rng.between(8, 24), rng.between(8, 24)];
                        field.lamp(cell, [24.0, 20.0, 20.0], false);
                        RelightEdit::emitter(cell)
                    }
                }
                2 => {
                    let cell = *field
                        .emit
                        .keys()
                        .nth(rng.below(field.emit.len().max(1) as u64) as usize)
                        .expect("at least one emitter");
                    let rgb = [0, 1, 2].map(|_| 20.0 + (rng.below(250) as f64) / 10.0);
                    let vol = field.emit.get(&cell).is_some_and(|e| e.volume);
                    field.lamp(cell, rgb, vol);
                    RelightEdit::emitter(cell)
                }
                3 => {
                    let cell = if rng.below(2) == 0 {
                        let &lamp = field
                            .emit
                            .keys()
                            .nth(rng.below(field.emit.len() as u64) as usize)
                            .expect("emitter");
                        let dir = Lobe::FACES[rng.below(6) as usize].normal();
                        [0, 1, 2].map(|a| lamp[a] + dir[a])
                    } else {
                        [rng.between(12, 44), rng.between(8, 24), rng.between(8, 24)]
                    };
                    if !field.emit.contains_key(&cell) {
                        field.block.insert(cell);
                    }
                    RelightEdit::occluder(cell)
                }
                _ => {
                    if let Some(&cell) =
                        field.block.iter().nth(rng.below(field.block.len().max(1) as u64) as usize)
                    {
                        field.block.remove(&cell);
                        RelightEdit::occluder(cell)
                    } else {
                        let cell = [rng.between(12, 44), rng.between(8, 24), rng.between(8, 24)];
                        field.block.insert(cell);
                        RelightEdit::occluder(cell)
                    }
                }
            },
        };

        *shared_world.write().expect("lock") = field.clone();
        let (staged, report) = inc_scene
            .prepare_relight(
                &field,
                &[edit],
                RelightControl::None,
                DEFAULT_SHADOW_PAD_VOXELS,
                inc_vol.outer_shift() as u8,
            )
            .expect("relight");
        inc_tree = staged.update_tree(&inc_tree, &field, RelightControl::None, 1).expect("tree");
        inc_occ = build_occupancy(&field);
        inc_scene = staged.finish(&inc_tree, Some(&inc_occ)).expect("finish");
        let inc_flat = inc_scene.flatten();

        let dirty_boxes = report.voxel_boxes();
        let occ_box = (edit.cell, edit.cell.map(|v| v + 1));
        inc_vol.update_scene_incremental(&gpu, &inc_flat, &[]).expect("inc scene");
        inc_vol.invalidate_occupancy_with_light_boxes(&[occ_box], &dirty_boxes, |lo, hi| {
            field.collect_in(lo, hi)
        });

        if matches!(step, 0 | 1 | 10 | 25 | 50 | 75 | 99) {
            let inc_bytes = filled(&gpu, &mut inc_vol, eye, &solid_for_field(&field));
            let (_fresh_vol, fresh_bytes) = build_fresh_volume(&gpu, &field, top, params, 8, eye);
            let diffs = diff_resident_texels(&inc_vol, &inc_bytes, &fresh_bytes);
            assert_eq!(
                diffs, 0,
                "GPU step {step}: incremental LightVolume must equal fresh build bit-for-bit ({diffs} diffs)"
            );
        }
    }

    // Paired failing control 1 (SkipDirtyControl): skipping dirty invalidation leaves stale shadow
    // and stale irradiance on the GPU.
    let mut skip_field = TestWorld::default();
    skip_field.lamp([16, 16, 16], [30.0, 30.0, 30.0], false);
    let skip_shared = Arc::new(RwLock::new(skip_field.clone()));
    let skip_reader = Arc::clone(&skip_shared);
    let mut skip_tree = build_tree(&skip_field, top);
    let mut skip_occ = build_occupancy(&skip_field);
    let skip_scene = LightScene::new(&skip_field, &skip_tree, Some(&skip_occ), params).expect("scene");
    let mut skip_vol = LightVolume::new(&gpu, PITCH);
    skip_vol.set_extent(8);
    skip_vol.set_scene(&gpu, &skip_scene.flatten()).expect("set_scene");
    skip_vol.set_shadows(Some(Box::new(move |lo, hi| skip_reader.read().expect("lock").collect_in(lo, hi))));
    let _ = filled(&gpu, &mut skip_vol, eye, &solid_for_field(&skip_field));

    let occ_cell = [20, 16, 16];
    skip_field.block.insert(occ_cell);
    *skip_shared.write().expect("lock") = skip_field.clone();
    let (staged_skip, rep_skip) = skip_scene
        .prepare_relight(
            &skip_field,
            &[RelightEdit::occluder(occ_cell)],
            RelightControl::SkipDirtyControl,
            DEFAULT_SHADOW_PAD_VOXELS,
            skip_vol.outer_shift() as u8,
        )
        .expect("skip relight");
    assert!(rep_skip.dirty_regions.is_empty());
    skip_tree =
        staged_skip.update_tree(&skip_tree, &skip_field, RelightControl::SkipDirtyControl, 1).expect("tree");
    skip_occ = build_occupancy(&skip_field);
    let skip_scene1 = staged_skip.finish(&skip_tree, Some(&skip_occ)).expect("finish");
    skip_vol.update_scene_incremental(&gpu, &skip_scene1.flatten(), &[]).expect("inc");
    skip_vol.invalidate_occupancy_with_light_boxes(
        &[(occ_cell, occ_cell.map(|v| v + 1))],
        &rep_skip.voxel_boxes(),
        |lo, hi| skip_field.collect_in(lo, hi),
    );
    let skip_bytes = filled(&gpu, &mut skip_vol, eye, &solid_for_field(&skip_field));
    let (_fresh_skip_vol, fresh_skip_bytes) = build_fresh_volume(&gpu, &skip_field, top, params, 8, eye);
    assert!(
        diff_resident_texels(&skip_vol, &skip_bytes, &fresh_skip_bytes) > 0,
        "control SkipDirtyControl must diverge from fresh build with stale irradiance"
    );

    // Paired failing control 2 (IgnoreSixNeighboursControl): covering a lamp face across a chunk
    // border without updating its 6 neighbours leaves the covered face lit on the GPU.
    let mut nb_field = TestWorld::default();
    nb_field.lamp([31, 16, 16], [40.0, 20.0, 10.0], false);
    let nb_shared = Arc::new(RwLock::new(nb_field.clone()));
    let nb_reader = Arc::clone(&nb_shared);
    let mut nb_tree = build_tree(&nb_field, top);
    let mut nb_occ = build_occupancy(&nb_field);
    let nb_scene = LightScene::new(&nb_field, &nb_tree, Some(&nb_occ), params).expect("scene");
    let mut nb_vol = LightVolume::new(&gpu, PITCH);
    nb_vol.set_extent(8);
    nb_vol.set_scene(&gpu, &nb_scene.flatten()).expect("set_scene");
    nb_vol.set_shadows(Some(Box::new(move |lo, hi| nb_reader.read().expect("lock").collect_in(lo, hi))));
    let _ = filled(&gpu, &mut nb_vol, eye, &solid_for_field(&nb_field));

    let cover_cell = [32, 16, 16];
    nb_field.block.insert(cover_cell);
    *nb_shared.write().expect("lock") = nb_field.clone();
    let (staged_nb, rep_nb) = nb_scene
        .prepare_relight(
            &nb_field,
            &[RelightEdit::occluder(cover_cell)],
            RelightControl::IgnoreSixNeighboursControl,
            DEFAULT_SHADOW_PAD_VOXELS,
            nb_vol.outer_shift() as u8,
        )
        .expect("nb relight");
    nb_tree = staged_nb
        .update_tree(&nb_tree, &nb_field, RelightControl::IgnoreSixNeighboursControl, 1)
        .expect("tree");
    nb_occ = build_occupancy(&nb_field);
    let nb_scene1 = staged_nb.finish(&nb_tree, Some(&nb_occ)).expect("finish");
    nb_vol.update_scene_incremental(&gpu, &nb_scene1.flatten(), &[]).expect("inc");
    nb_vol.invalidate_occupancy_with_light_boxes(
        &[(cover_cell, cover_cell.map(|v| v + 1))],
        &rep_nb.voxel_boxes(),
        |lo, hi| nb_field.collect_in(lo, hi),
    );
    let nb_bytes = filled(&gpu, &mut nb_vol, eye, &solid_for_field(&nb_field));
    let (_fresh_nb_vol, fresh_nb_bytes) = build_fresh_volume(&gpu, &nb_field, top, params, 8, eye);
    assert!(
        diff_resident_texels(&nb_vol, &nb_bytes, &fresh_nb_bytes) > 0,
        "control IgnoreSixNeighboursControl must diverge from fresh build with covered face still lit"
    );
    // Receiver cell [18, 8, 8] at level 0 sits on the +x side of the covered lamp [31, 16, 16].
    let probe_cell = [18, 8, 8];
    let probe_t = texel_of(probe_cell, SIDE);
    let fresh_val = texel(&fresh_nb_bytes[0], probe_t, Lobe::NegX.index())[0];
    let bad_val = texel(&nb_bytes[0], probe_t, Lobe::NegX.index())[0];
    assert_eq!(fresh_val, 0.0, "fresh covered +x lamp face must leave [18,8,8] dark");
    assert!(bad_val > 0.05, "IgnoreSixNeighboursControl must leave covered face lit ({bad_val})");
}

#[test]
fn gpu_t10_dirty_bounded_by_r_cut_fade_converges_and_streaming_partial() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let top = 4u8;
    let params = LightParams { shadows: false, ..LightParams::new(PITCH, [0.0; 3]) };
    let eye = [4.0, 4.0, 4.0];

    // 1. Bounded dirtying by r_cut on a full 64^3 volume + RelightFade blend convergence.
    let mut field = TestWorld::default();
    field.lamp([16, 16, 16], [4.0, 4.0, 4.0], false); // r_cut = 9.03 m
    let mut tree = build_tree(&field, top);
    let scene0 = LightScene::new(&field, &tree, None, params).expect("scene0");

    let mut vol = LightVolume::new(&gpu, PITCH);
    vol.set_scene(&gpu, &scene0.flatten()).expect("set_scene");
    let prev_bytes = filled(&gpu, &mut vol, eye, &solid_for_field(&field));
    let base_vram = vol.vram_bytes();

    {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        vol.begin_fade(&gpu, &mut encoder);
        gpu.queue.submit([encoder.finish()]);
        gpu.wait_idle().expect("idle");
    }
    assert!(vol.relight_fade().is_active());
    assert!(vol.vram_bytes() > base_vram, "active fade must allocate temporary fade textures");

    field.lamp([24, 16, 16], [4.0, 1.0, 0.5], false);
    let (staged, report) = scene0
        .prepare_relight(
            &field,
            &[RelightEdit::emitter([24, 16, 16])],
            RelightControl::None,
            DEFAULT_SHADOW_PAD_VOXELS,
            vol.outer_shift() as u8,
        )
        .expect("relight");
    tree = staged.update_tree(&tree, &field, RelightControl::None, 1).expect("tree");
    let scene1 = staged.finish(&tree, None).expect("finish");
    vol.update_scene_incremental(&gpu, &scene1.flatten(), &report.voxel_boxes()).expect("inc");

    let total_l2 = (SIDE * SIDE * SIDE) as u64;
    let pending_l2 = vol.clipmap().pending(2);
    assert!(
        pending_l2 > 0 && pending_l2 < total_l2 / 4,
        "level-2 dirty cells ({pending_l2}) must be strictly < 25% of {total_l2}"
    );

    let settled_bytes = filled(&gpu, &mut vol, eye, &solid_for_field(&field));
    {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let alpha = vol.step_fade(&gpu, &mut encoder, DEFAULT_RELIGHT_FADE_SECS * 0.5);
        gpu.queue.submit([encoder.finish()]);
        gpu.wait_idle().expect("idle");
        assert!((alpha - 0.5).abs() < 1e-4, "expected mid-fade alpha ~0.5, got {alpha}");
    }
    let mid_bytes = vol.read_display_level(&gpu, 0).expect("display level 0");
    let probe_t = texel_of([10, 8, 8], SIDE);
    let prev_r = texel(&prev_bytes[0], probe_t, Lobe::PosX.index())[0];
    let mid_r = texel(&mid_bytes, probe_t, Lobe::PosX.index())[0];
    let settled_r = texel(&settled_bytes[0], probe_t, Lobe::PosX.index())[0];
    assert!(
        prev_r < mid_r && mid_r < settled_r,
        "mid-fade display irradiance ({mid_r}) must lie strictly between prev ({prev_r}) and settled ({settled_r})"
    );

    // Double-edit while fade is still active (`fetch_uses_fade == true`): second begin_fade must
    // snapshot `fade_display` (`mid_bytes`) so the visible image never pops straight to `settled_bytes`.
    {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        vol.begin_fade(&gpu, &mut encoder);
        gpu.queue.submit([encoder.finish()]);
        gpu.wait_idle().expect("idle");
    }
    field.lamp([28, 16, 16], [2.0, 2.0, 2.0], false);
    let (staged2, report2) = scene1
        .prepare_relight(
            &field,
            &[RelightEdit::emitter([28, 16, 16])],
            RelightControl::None,
            DEFAULT_SHADOW_PAD_VOXELS,
            vol.outer_shift() as u8,
        )
        .expect("relight2");
    tree = staged2.update_tree(&tree, &field, RelightControl::None, 1).expect("tree2");
    let scene2 = staged2.finish(&tree, None).expect("finish2");
    vol.update_scene_incremental(&gpu, &scene2.flatten(), &report2.voxel_boxes()).expect("inc2");
    let settled2_bytes = filled(&gpu, &mut vol, eye, &solid_for_field(&field));
    let start2_display = vol.read_display_level(&gpu, 0).expect("display after second begin_fade");
    assert_eq!(
        start2_display, mid_bytes,
        "double-edit begin_fade must preserve active mid-fade blend instead of popping to previous target"
    );

    // Natural step_fade completion (`dt_s >= duration_s`) settles bit-identically and releases all
    // 6 temporary fade textures (`6 * 64 * 64 * 384 * 8 = 75_497_472 B = 72 MiB`).
    const FADE_TEXTURES_BYTES: u64 = 6 * 64 * 64 * 384 * 8;
    let active2_vram = vol.vram_bytes();
    assert!(active2_vram >= base_vram + FADE_TEXTURES_BYTES);
    {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let done_alpha = vol.step_fade(&gpu, &mut encoder, DEFAULT_RELIGHT_FADE_SECS + 0.05);
        gpu.queue.submit([encoder.finish()]);
        gpu.wait_idle().expect("idle");
        assert!((done_alpha - 1.0).abs() < 1e-6);
    }
    assert!(!vol.relight_fade().is_active());
    let settled_vram = vol.vram_bytes();
    assert_eq!(
        active2_vram - settled_vram,
        FADE_TEXTURES_BYTES,
        "settled fade must release all 72 MiB of temporary fade textures"
    );
    let final_display = vol.read_display_level(&gpu, 0).expect("settled display");
    assert_eq!(final_display, settled2_bytes[0]);

    // Disabling fade mid-flight settles `fetch_group` back to `&self.views` immediately.
    {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        vol.begin_fade(&gpu, &mut encoder);
        gpu.queue.submit([encoder.finish()]);
        gpu.wait_idle().expect("idle");
    }
    assert_eq!(vol.vram_bytes(), settled_vram + FADE_TEXTURES_BYTES);
    vol.set_relight_fade(&gpu, RelightFade::disabled());
    assert!(!vol.relight_fade().is_active());
    assert_eq!(vol.vram_bytes(), settled_vram);
    assert_eq!(vol.read_display_level(&gpu, 0).expect("disabled display"), settled2_bytes[0]);
    vol.set_relight_fade(&gpu, RelightFade::default());

    // 2. Chunk streaming via Renderer / AutoLightVolume updates minimal dirty region + Data/Off/GlowOnly 0 B.
    let mut stone = cav_sim::world::MaterialSpec::plain("stone", 2400.0, "#888888");
    stone.glow = None;
    let mut lamp = cav_sim::world::MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
    lamp.glow = Some(cav_sim::GlowSpec {
        colour: "#ffb84d".into(),
        radiance: 20.0,
        mode: cav_sim::GlowMode::Surface,
    });
    let world_spec = cav_sim::world::WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![stone, lamp],
        pieces: vec![cav_sim::world::PieceSpec {
            label: "lamp".into(),
            material: 1,
            kind: cav_sim::world::PieceKind::Box { centre: [0.0, 0.0, 1.0], size: [1.0, 1.0, 1.0] },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: Default::default(),
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let sim_world = cav_sim::world::World::new(&world_spec);
    let mut scene = cav_sim::SceneSpec::room();
    scene.room = None;
    scene.floor = None;
    scene.array.towers.clear();
    scene.world = Some(world_spec);
    let mut view =
        cav_sim::ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    view.look = Some(LookSpec {
        emissive_quality: Some(EmissiveQuality::LightVolume),
        emitter_light: true,
        ..LookSpec::data()
    });
    let wf = cav_sim::world::clipmap::WorldFrame {
        grid: Some(sim_world.grid),
        colours: sim_world.colours.clone(),
        glow: sim_world.glow.clone(),
        ring: 8,
        levels: 1,
        world: 13,
        ..Default::default()
    };
    let mut wf = wf;
    let renderer = Renderer::with_samples(&gpu, 1);
    let target = PaneTarget::with_samples(&gpu, [128, 96], 1);

    renderer.draw_complete(&gpu, &target, mk_frame(&scene, &view, &wf)).expect("draw_complete");
    assert!(!renderer.has_pending_light_volume());
    assert!(renderer.emissive_light_vram_bytes() > 10_000_000);

    let key = ChunkKey::new(0, 0, 0);
    if let Some(chunk) = sim_world.chunk(key).expect("chunk") {
        wf.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
    }
    renderer.draw(&gpu, &target, mk_frame(&scene, &view, &wf)).expect("interactive stream draw");
    let pending_after_stream = renderer.pending_light_volume_cells();
    let total_cells = LEVELS as u64 * (SIDE * SIDE * SIDE) as u64;
    assert!(renderer.has_pending_light_volume());
    assert!(
        pending_after_stream > 0 && pending_after_stream < total_cells,
        "chunk streaming must dirty strictly fewer cells ({pending_after_stream}) than full clipmap ({total_cells})"
    );
    renderer.draw_complete(&gpu, &target, mk_frame(&scene, &view, &wf)).expect("complete after stream");
    assert!(!renderer.has_pending_light_volume());
    assert_eq!(renderer.pending_light_volume_cells(), 0);

    for (label, look) in [
        ("Data", LookSpec::data()),
        (
            "Off",
            LookSpec {
                emissive_quality: Some(EmissiveQuality::Off),
                emitter_light: true,
                ..LookSpec::data()
            },
        ),
        (
            "GlowOnly",
            LookSpec {
                emissive_quality: Some(EmissiveQuality::GlowOnly),
                emitter_light: true,
                ..LookSpec::data()
            },
        ),
    ] {
        let mut alt_view =
            cav_sim::ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
        alt_view.look = Some(look);
        renderer.draw_complete(&gpu, &target, mk_frame(&scene, &alt_view, &wf)).expect("non-volume draw");
        assert_eq!(renderer.emissive_light_vram_bytes(), 0, "{label} must allocate 0 B light-volume VRAM");
        assert!(renderer.world_counts().1.iter().all(|n| !n.contains("emitter")));
    }
}

fn mk_frame<'a>(
    scene: &'a cav_sim::SceneSpec,
    view: &'a cav_sim::ViewSpec,
    world: &'a cav_sim::world::clipmap::WorldFrame,
) -> Frame<'a> {
    Frame {
        scene,
        view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(world),
        lod: None,
    }
}
