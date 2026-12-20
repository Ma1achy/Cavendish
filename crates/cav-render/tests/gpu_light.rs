//! TASK-S21-10 (T6, T6b, T13 of `docs/research/emissive-light.md` §8), the GPU half: the light
//! volume the compute pass fills is the CPU reference's, a cell's bytes depend on the world and the
//! cell alone, and the shader's fetch is its Rust twin. The GPU tier: `cargo xtask gpu`; every test
//! has `gpu_` in its name. Pass criteria, written before the first run:
//!
//! 1. **T13.** On a random scene of 40 lamps (a seventh Volume cells) in 40 m cubed, unshadowed, a
//!    level of each of the three is filled, and 1 500 random cells of each (plus every cell of a
//!    6 × 6 × 6 box around the lamps' nearest) are read back: every face, every colour is within
//!    **2⁻¹⁰ relative** of `LightScene::ambient_cube` (`f64`) **plus 1e-4 of the largest value
//!    compared**, and the alpha is the solid flag. *Control:* the same fill with a wrong cosine on
//!    the +x face (`FlatLight::fault = 1`) must break the bound.
//! 2. **T6, scrolling.** (a) A level filled at one eye, the eye moved 70 cells (more than the 64
//!    the level holds) and back, filled each time: the level's bytes are **identical** to the first
//!    fill's, every texel. (b) The eye moved three cells and filled (only the slabs that entered):
//!    the level's bytes are identical to a fresh volume filled at the new eye. *Controls:* a
//!    per-frame dither of the point (fault 2) gives two fills of one eye different bytes; a volume
//!    shifted by a fraction of a cell (not snapped to the world) differs from the unshifted one at
//!    the same cells.
//! 3. **T6, 60 frames.** A fixed eye, `update` called 60 times: no fill after the first frame, and
//!    the level's bytes after the 60th are those after the first.
//! 4. **The fetch.** The shader's `light_irradiance` at 600 random points of the three levels'
//!    blend zones and interiors, on the four faces, is within **1e-4 relative** (plus 1e-6
//!    absolute) of `Fetch::irradiance` reading the same stored texels. *Control:* the hard switch
//!    (`Fetch::hard_switch`) differs from the blend at a point in the ramp.
//!
//! These tests were also run, by the builder, on a software adapter (llvmpipe) since the cloud box
//! has no GPU; the coordinator runs them on the owner's PC.

use std::collections::{BTreeMap, BTreeSet};

use cav_core::Vec3;
use cav_core::voxel::emitter::{Emission, Lobe};
use cav_core::voxel::world::ChunkKey;
use cav_gpu::Gpu;
use cav_render::light_volume::{
    DEFAULT_OUTER_SHIFT, Fetch, LEVELS, LightVolume, MAX_OUTER_SHIFT, SIDE, cell_metres, cell_voxels,
    fetch_layout, fetch_source, texel_of,
};
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::flat::{FlatLight, NODE_VECS};
use cav_sim::world::light::{LightParams, LightScene};

const PITCH: f64 = 0.25;

/// SplitMix64.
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

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Glowing cells in a map; each is solid.
struct Lamps(BTreeMap<[i64; 3], Emission>);

impl EmitterField for Lamps {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        Ok(self
            .0
            .iter()
            .filter(|(c, _)| (0..3).all(|a| lo[a] <= c[a] && c[a] < lo[a] + 32))
            .map(|(&cell, &emission)| EmittingCell { cell, emission })
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.0.contains_key(&cell))
    }
}

/// 40 random lamps in 160 finest cells (40 m) cubed.
fn lamps(seed: u64) -> Lamps {
    let mut rng = Rng(seed);
    let mut map = BTreeMap::new();
    for i in 0..40 {
        let cell = [0, 1, 2].map(|_| rng.below(160) as i64);
        let rgb = [0, 1, 2].map(|_| rng.below(3000) as f64 / 1000.0);
        map.insert(cell, Emission::from_linear_rgb(rgb, i % 7 == 3).unwrap());
    }
    Lamps(map)
}

fn params() -> LightParams {
    LightParams { shadows: false, ..LightParams::new(PITCH, [0.0; 3]) }
}

fn tree_of(field: &Lamps) -> EmitterTree {
    let chunks: Vec<ChunkKey> =
        field.0.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    EmitterTree::build(field, &chunks, 4, 1).unwrap()
}

/// The half-float `bits` as an `f32`.
fn half(bits: u16) -> f32 {
    let (sign, exp, frac) = ((bits >> 15) & 1, i32::from((bits >> 10) & 31), u32::from(bits & 1023));
    let v = match exp {
        0 => frac as f32 * 2.0f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + frac as f32 / 1024.0) * 2.0f32.powi(exp - 15),
    };
    if sign == 1 { -v } else { v }
}

/// The texel of face `face` at toroidal `(x, y, z)` of a level's bytes, as `[r, g, b, a]`.
fn texel(bytes: &[u8], t: [u32; 3], face: usize) -> [f32; 4] {
    let at = ((face as u32 * 64 + t[2]) * 64 + t[1]) * 64 + t[0];
    let o = at as usize * 8;
    std::array::from_fn(|c| half(u16::from_le_bytes([bytes[o + 2 * c], bytes[o + 2 * c + 1]])))
}

/// Fills every cell the clipmap wants at `eye` and returns the three levels' bytes.
fn filled(
    gpu: &Gpu,
    volume: &mut LightVolume,
    eye: [f64; 3],
    solid: &dyn Fn(usize, [i64; 3]) -> bool,
) -> [Vec<u8>; 3] {
    // A frame is bounded (the volume plans at most so many cells), and each is waited for, so no
    // one submission runs long enough for the driver to reset the device.
    for frame in 0..2_000 {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let fills = volume.update(gpu, &mut encoder, eye, 1 << 22, solid);
        gpu.queue.submit([encoder.finish()]);
        gpu.wait_idle().unwrap();
        if fills.is_empty() {
            break;
        }
        assert!(frame < 1_999, "the fill never finishes");
    }
    std::array::from_fn(|k| volume.read_level(gpu, k).unwrap())
}

fn no_solid(_: usize, _: [i64; 3]) -> bool {
    false
}

fn volume_with(gpu: &Gpu, flat: &FlatLight) -> LightVolume {
    let mut v = LightVolume::new(gpu, PITCH);
    v.set_scene(gpu, flat).unwrap();
    v
}

#[test]
fn gpu_the_volume_is_the_cpu_reference_within_two_to_the_minus_ten() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let field = lamps(31);
    let tree = tree_of(&field);
    let scene = LightScene::new(&field, &tree, None, params()).unwrap();
    let flat = scene.flatten();
    let eye = [20.0, 20.0, 20.0];
    // Cells the "solid" rule marks: a lamp's own cell at each level.
    let lamp_cells: BTreeSet<[i64; 3]> = field.0.keys().copied().collect();
    let solid = |level: usize, cell: [i64; 3]| {
        let side = cell_voxels(level);
        lamp_cells.iter().any(|l| (0..3).all(|a| l[a].div_euclid(side) == cell[a]))
    };
    let mut volume = volume_with(&gpu, &flat);
    let levels = filled(&gpu, &mut volume, eye, &solid);
    let compare = |levels: &[Vec<u8>; 3]| {
        let mut rng = Rng(5);
        let mut pairs = Vec::new();
        let mut alpha_ok = true;
        for (k, level) in levels.iter().enumerate() {
            let b = volume.clipmap().resident(k).unwrap();
            let mut cells: Vec<[i64; 3]> =
                (0..1500).map(|_| [0, 1, 2].map(|a| b.lo[a] + rng.below(SIDE as u64) as i64)).collect();
            // Every cell of a box around the lamp nearest the eye, where the field is steepest.
            let near = field.0.keys().min_by(|a, b| {
                let d = |c: &&[i64; 3]| (0..3).map(|i| (c[i] as f64 * PITCH - eye[i]).powi(2)).sum::<f64>();
                d(a).total_cmp(&d(b))
            });
            if let Some(l) = near {
                let side = cell_voxels(k);
                let c0 = l.map(|v| v.div_euclid(side) - 3);
                for z in 0..6 {
                    for y in 0..6 {
                        for x in 0..6 {
                            let c = [c0[0] + x, c0[1] + y, c0[2] + z];
                            if b.contains(c) {
                                cells.push(c);
                            }
                        }
                    }
                }
            }
            for cell in cells {
                let cs = cell_metres(PITCH, k);
                let want = scene.ambient_cube(cell.map(|c| (c as f64 + 0.5) * cs));
                let t = texel_of(cell, SIDE);
                for (f, wanted) in want.faces.iter().enumerate() {
                    let got = texel(level, t, f);
                    alpha_ok &= (got[3] > 0.5) == solid(k, cell);
                    for c in 0..3 {
                        pairs.push((wanted[c], f64::from(got[c])));
                    }
                }
            }
        }
        let peak = pairs.iter().map(|p| p.0).fold(0.0, f64::max);
        let excess =
            pairs.iter().map(|&(w, g)| ((g - w).abs() - w.abs() / 1024.0) / peak).fold(f64::MIN, f64::max);
        let rel =
            pairs.iter().filter(|p| p.0 > 1e-3 * peak).map(|&(w, g)| (g - w).abs() / w).fold(0.0, f64::max);
        (excess, rel, alpha_ok, pairs.len())
    };
    let (excess, rel, alpha_ok, n) = compare(&levels);
    eprintln!(
        "volume: {n} values, worst excess over 2^-10 {excess:.3e} of the peak, largest relative error {rel:.3e}"
    );
    assert!(alpha_ok, "the alpha must be the solid flag");
    assert!(excess <= 1e-4, "the volume leaves the bound by {excess:.3e} of the peak");
    // Control: a wrong cosine on the +x face.
    let mut faulty = flat.clone();
    faulty.fault = 1;
    let mut bad = volume_with(&gpu, &faulty);
    let levels = filled(&gpu, &mut bad, eye, &solid);
    let (excess, ..) = compare(&levels);
    assert!(excess > 1e-4, "control: the wrong cosine must break the bound, excess {excess:.3e}");
}

#[test]
fn gpu_scrolling_gives_a_cell_the_same_bytes_whichever_way_it_came() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let field = lamps(32);
    let tree = tree_of(&field);
    let flat = LightScene::new(&field, &tree, None, params()).unwrap().flatten();
    let eye = [20.0, 20.0, 20.0];
    let cell = cell_metres(PITCH, 0);
    // (a) Out and back: 70 cells is more than the level holds.
    let mut volume = volume_with(&gpu, &flat);
    let first = filled(&gpu, &mut volume, eye, &no_solid);
    let away = [eye[0] + 70.0 * cell, eye[1], eye[2]];
    let there = filled(&gpu, &mut volume, away, &no_solid);
    assert_ne!(first[0], there[0], "the volume must change when the eye leaves");
    let back = filled(&gpu, &mut volume, eye, &no_solid);
    for k in 0..LEVELS {
        assert!(
            first[k] == back[k],
            "level {k}: the bytes after going out and back are not the first fill's"
        );
    }
    // (b) A step of three cells: only the slabs that entered are computed, and the bytes are a
    // fresh volume's.
    let near = [eye[0] + 3.0 * cell, eye[1] - 2.0 * cell, eye[2] + cell];
    let stepped = filled(&gpu, &mut volume, near, &no_solid);
    let mut fresh = volume_with(&gpu, &flat);
    let direct = filled(&gpu, &mut fresh, near, &no_solid);
    for k in 0..LEVELS {
        assert!(stepped[k] == direct[k], "level {k}: a scrolled volume differs from a fresh one");
    }
    assert_ne!(first[0], stepped[0]);
    // Controls: a dither of the point gives two fills of one eye on *different frames* different
    // bytes (two fresh volumes both at frame 0 would dither alike on a deterministic GPU, so the
    // control is one volume filled twice: the second `set_scene` invalidates every cell and the frame
    // counter has moved on) ...
    let mut dither = volume_with(&gpu, &flat);
    dither.set_fault(2);
    let a = filled(&gpu, &mut dither, eye, &no_solid);
    let mut dithered = flat.clone();
    dithered.fault = 2;
    dither.set_scene(&gpu, &dithered).unwrap();
    let b = filled(&gpu, &mut dither, eye, &no_solid);
    assert!(a[0] != b[0], "control: a per-frame dither must change the bytes");
    // ... and, so that the control above is the dither and not a refill, the same refill without the
    // fault gives the same bytes.
    let mut plain = volume_with(&gpu, &flat);
    let p0 = filled(&gpu, &mut plain, eye, &no_solid);
    plain.set_scene(&gpu, &flat).unwrap();
    let p1 = filled(&gpu, &mut plain, eye, &no_solid);
    assert!(p0[0] == p1[0], "a refill at a later frame without the fault must give the same bytes");
    // ... and a volume not snapped to the world (every point moved by a fraction of a cell) differs
    // from the snapped one at the same cells.
    let mut shifted = volume_with(&gpu, &flat);
    shifted.set_shift([0.3 * cell as f32, 0.0, 0.0]);
    let c = filled(&gpu, &mut shifted, eye, &no_solid);
    assert!(c[0] != first[0], "control: an unsnapped volume must change the bytes");
}

#[test]
fn gpu_sixty_frames_at_a_fixed_camera_are_identical() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let field = lamps(33);
    let tree = tree_of(&field);
    let flat = LightScene::new(&field, &tree, None, params()).unwrap().flatten();
    let eye = [18.0, 22.0, 19.0];
    let mut volume = volume_with(&gpu, &flat);
    let first = filled(&gpu, &mut volume, eye, &no_solid);
    for frame in 0..60 {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let fills = volume.update(&gpu, &mut encoder, eye, 1 << 22, &no_solid);
        gpu.queue.submit([encoder.finish()]);
        assert!(fills.is_empty(), "frame {frame} filled cells at a fixed camera");
    }
    gpu.wait_idle().unwrap();
    for (k, was) in first.iter().enumerate() {
        assert!(*was == volume.read_level(&gpu, k).unwrap(), "level {k} changed over 60 frames");
    }
    // Control: with the dither, every frame's fill of the same cells would differ (two fills of one
    // volume: the second invalidates and fills again).
    let mut dither = volume_with(&gpu, &flat);
    dither.set_fault(2);
    let a = filled(&gpu, &mut dither, eye, &no_solid);
    dither
        .set_scene(&gpu, &{
            let mut f = flat.clone();
            f.fault = 2;
            f
        })
        .unwrap();
    let b = filled(&gpu, &mut dither, eye, &no_solid);
    assert!(a[0] != b[0], "control: the dithered volume changes between frames");
}

const HARNESS: &str = r#"
@group(0) @binding(0) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> results: array<vec4<f32>>;

@compute @workgroup_size(64)
fn cs_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&points) {
        return;
    }
    let p = points[gid.x];
    let face = u32(p.w);
    var n = vec3<f32>(0.0);
    n[face / 2u] = select(-1.0, 1.0, face % 2u == 0u);
    results[gid.x] = vec4<f32>(light_irradiance(p.xyz, n, face), 0.0);
}
"#;

#[test]
fn gpu_the_fetch_is_its_rust_twin() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let field = lamps(34);
    let tree = tree_of(&field);
    let flat = LightScene::new(&field, &tree, None, params()).unwrap().flatten();
    let eye = [20.0, 20.0, 20.0];
    let mut volume = volume_with(&gpu, &flat);
    let levels = filled(&gpu, &mut volume, eye, &no_solid);
    let mut fetch: Fetch = volume.fetch_for(eye);
    volume.set_fetch(&gpu, &fetch);
    // The harness: the fetch source and a compute entry point.
    let source = format!("{}\n{HARNESS}", fetch_source());
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fetch probe"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout0 = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("probe"),
        entries: &[storage(0, true), storage(1, false)],
    });
    let layout1 = fetch_layout(&gpu.device);
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("probe"),
        layout: Some(&gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("probe"),
            bind_group_layouts: &[Some(&layout0), Some(&layout1)],
            immediate_size: 0,
        })),
        module: &module,
        entry_point: Some("cs_probe"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    // Points from the target out to 70 m (past the middle level's blend), on four faces.
    let mut rng = Rng(9);
    let points: Vec<[f32; 4]> = (0..600)
        .map(|i| {
            let r = 70.0 * rng.unit();
            let dir = [rng.unit() - 0.5, rng.unit() - 0.5, 0.2 * (rng.unit() - 0.5)];
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            [0, 1, 2]
                .map(|a| (r * dir[a] / len) as f32)
                .into_iter()
                .chain([(i % 4 + 2) as f32 - 2.0])
                .collect::<Vec<f32>>()
                .try_into()
                .unwrap()
        })
        .collect();
    let run = |fetch: &Fetch| -> Vec<[f32; 4]> {
        volume.set_fetch(&gpu, fetch);
        let input = cav_render::tracked::buffer_init(
            &gpu,
            cav_render::tracked::GpuMemoryKind::Other,
            "probe in",
            bytemuck::cast_slice(&points),
            wgpu::BufferUsages::STORAGE,
        );
        let output = cav_render::tracked::buffer(
            &gpu,
            cav_render::tracked::GpuMemoryKind::Other,
            "probe out",
            points.len() as u64 * 16,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let group0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe"),
            layout: &layout0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
            ],
        });
        let read = cav_render::tracked::buffer(
            &gpu,
            cav_render::tracked::GpuMemoryKind::Readback,
            "probe read",
            points.len() as u64 * 16,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group0, &[]);
            pass.set_bind_group(1, volume.fetch_group(), &[]);
            pass.dispatch_workgroups((points.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &read, 0, points.len() as u64 * 16);
        gpu.queue.submit([encoder.finish()]);
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.wait_idle().unwrap();
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let out: Vec<[f32; 4]> = data
            .as_chunks::<16>()
            .0
            .iter()
            .map(|c| {
                std::array::from_fn(|i| {
                    f32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]])
                })
            })
            .collect();
        drop(data);
        out
    };
    let texel_of_bytes =
        |level: usize, cell: [i64; 3], face: usize| texel(&levels[level], texel_of(cell, SIDE), face);
    let normals = [[1.0f32, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]];
    // The excess over 1e-6 absolute and 1e-4 relative, as a fraction of the point's value.
    let compare = |fetch: &Fetch, got: &[[f32; 4]]| -> f32 {
        let mut worst = f32::MIN;
        for (p, g) in points.iter().zip(got) {
            let face = p[3] as usize;
            let want = fetch.irradiance([p[0], p[1], p[2]], normals[face], face, &texel_of_bytes);
            for c in 0..3 {
                worst = worst.max((g[c] - want[c]).abs() - 1e-6 - 1e-4 * want[c].abs());
            }
        }
        worst
    };
    let got = run(&fetch);
    let worst = compare(&fetch, &got);
    eprintln!("fetch: largest excess over the twin's bound {worst:.3e}");
    assert!(worst <= 0.0, "the shader's fetch leaves its twin's bound by {worst:.3e}");
    // Control: the hard switch is a different function; the twin of the blend must not match it.
    fetch.hard_switch = true;
    let hard = run(&fetch);
    fetch.hard_switch = false;
    let differs = compare(&fetch, &hard);
    assert!(differs > 0.0, "control: the hard switch must differ from the blend, difference {differs:.3e}");
}

// ---- S21-12: T7 flux conservation, T8 rigorous gate & path independence, unloaded & far clip ----

#[test]
fn gpu_t7_flux_conserved_through_levels_and_any_cover_fails() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let mut map = BTreeMap::new();
    map.insert([2, 3, 4], Emission::from_linear_rgb([1.0, 0.5, 0.25], false).unwrap());
    map.insert([6, 6, 6], Emission::from_linear_rgb([1.0, 0.5, 0.25], false).unwrap());
    map.insert([35, 3, 4], Emission::from_linear_rgb([0.5, 1.0, 0.5], false).unwrap());
    map.insert([38, 6, 6], Emission::from_linear_rgb([0.5, 1.0, 0.5], false).unwrap());
    map.insert([67, 5, 6], Emission::from_linear_rgb([0.25, 0.25, 1.0], true).unwrap());
    map.insert([98, 5, 6], Emission::from_linear_rgb([0.5, 0.5, 0.25], false).unwrap());
    let field = Lamps(map);
    let tree = tree_of(&field);
    // Exact integer u128 flux conservation across every hierarchy level 0..=top, plus coarse_glow.
    let flux0 = tree.level_flux(0).unwrap();
    let top = tree.levels() - 1;
    assert!(top >= 2, "expected at least 3 tree levels, got {top}");
    for lvl in 0..=top {
        assert_eq!(tree.level_flux(lvl).unwrap(), flux0, "level {lvl} flux mismatch");
        let k = lvl as u32 + u32::from(cav_core::voxel::world::CHUNK_DEPTH);
        let face_area = (1u64 << (2 * k)) as f64;
        let vol_six = 6.0 * (1u64 << (3 * k)) as f64;
        let mut power = [0.0f64; 3];
        for (node, _) in tree.level(lvl) {
            for lobe in Lobe::FACES {
                let g = tree.coarse_glow(node, lobe);
                for (c, slot) in power.iter_mut().enumerate() {
                    *slot += g[c] * face_area;
                }
            }
            let iso = tree.coarse_glow(node, Lobe::Isotropic);
            for (c, slot) in power.iter_mut().enumerate() {
                *slot += iso[c] * vol_six;
            }
        }
        for (c, &p_got) in power.iter().enumerate() {
            let expected: f64 =
                (0..7).map(|l| (flux0[l][c] as f64) / (cav_core::voxel::emitter::FLUX_ONE as f64)).sum();
            assert!(
                (p_got - expected).abs() <= 1e-9 * expected.max(1.0),
                "coarse_glow ch {c}: {p_got} vs {expected}"
            );
        }
    }

    let scene = LightScene::new(&field, &tree, None, params()).unwrap();
    let flat = scene.flatten();
    // Verify FlatLight parent node W_COUNTS exact u32 child sum and weights <= 1e-5 relative.
    let mut checked_parents = 0usize;
    let w = |g: usize, word: usize| flat.nodes[g * NODE_VECS + word / 4][word % 4];
    let wf = |g: usize, word: usize| f32::from_bits(w(g, word));
    for g in 0..flat.nodes.len() / NODE_VECS {
        let (total, first_child, kids, flags) = (w(g, 33), w(g, 39) as usize, w(g, 43) as usize, w(g, 53));
        if flags == 0 && total > 4 && kids > 0 {
            checked_parents += 1;
            for l in 0..7 {
                let parent_cnt = w(g, 44 + l);
                let child_cnt: u32 = (first_child..first_child + kids).map(|k| w(k, 44 + l)).sum();
                assert_eq!(parent_cnt, child_cnt, "FlatLight node {g} lobe {l} W_COUNTS mismatch");
                let parent_w = wf(g, 4 + 4 * l + 3);
                let a2 = (flat.pitch * flat.pitch) as f32;
                let child_w: f32 = (first_child..first_child + kids)
                    .map(|k| {
                        let (ct, cf) = (w(k, 33), w(k, 53));
                        if cf == 0 && ct <= 4 {
                            let f0 = w(k, 34) as usize;
                            (f0..f0 + ct as usize)
                                .filter(|&f| flat.faces[f * 2][3] as usize == l)
                                .map(|f| f32::from_bits(flat.faces[f * 2 + 1][0]) * a2)
                                .sum()
                        } else {
                            wf(k, 4 + 4 * l + 3)
                        }
                    })
                    .sum();
                assert!(
                    (parent_w - child_w).abs() <= 1e-5 * parent_w.abs().max(1e-6),
                    "FlatLight node {g} lobe {l} weight {parent_w} vs {child_w}"
                );
            }
        }
    }
    assert!(checked_parents > 0, "expected interior FlatLight parents");

    let any_cover = flat.with_any_cover_coarse_nodes();
    let eye = [80.0, 48.0, 48.0];
    let mut vol_exact = volume_with(&gpu, &flat);
    vol_exact.set_extent(8);
    let exact_bytes = filled(&gpu, &mut vol_exact, eye, &no_solid);
    let mut vol_any = volume_with(&gpu, &any_cover);
    vol_any.set_extent(8);
    let any_bytes = filled(&gpu, &mut vol_any, eye, &no_solid);

    let box2 = vol_exact.clipmap().resident(2).unwrap();
    let cell2 = cell_metres(PITCH, 2);
    let mut checked = 0usize;
    let mut inflated = 0usize;
    for bz in box2.lo[2]..box2.hi[2] {
        for by in box2.lo[1]..box2.hi[1] {
            for bx in box2.lo[0]..box2.hi[0] {
                let c = [bx, by, bz];
                let p = c.map(|v| (v as f64 + 0.5) * cell2);
                let norm = scene.normal_incidence(p);
                let t = texel_of(c, SIDE);
                let mut e_exact = 0.0f32;
                let mut e_any = 0.0f32;
                for f in 0..6 {
                    let n = Lobe::FACES[f].normal().map(|v| v as f64);
                    let brute = scene.brute_force(p, n, false);
                    let got = texel(&exact_bytes[2], t, f);
                    let bad = texel(&any_bytes[2], t, f);
                    e_exact += got[0];
                    e_any += bad[0];
                    for ch in 0..3 {
                        assert!(
                            (f64::from(got[ch]) - brute[ch]).abs() <= 0.055 * norm[ch] + 1e-4,
                            "T7 GPU exact mismatch at {c:?}: {} vs {}",
                            got[ch],
                            brute[ch]
                        );
                    }
                }
                checked += 1;
                if e_exact > 1e-5 && e_any > 1.4 * e_exact {
                    inflated += 1;
                }
            }
        }
    }
    assert!(
        checked > 0 && inflated > 0,
        "control: any-cover never inflated coarse cells past 1.4x ({inflated}/{checked})"
    );
}

#[test]
fn gpu_t8_rigorous_gate_opposite_corners_cap_and_fit_control() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    // EL-2(a): 80-lamp multi-lamp scene (1/8 Volume, pitch = 0.25 m, eps = 5 %) across all 3 levels.
    let mut rng80 = Rng(82);
    let mut map80 = BTreeMap::new();
    for i in 0..80 {
        let cell = [0, 1, 2].map(|_| rng80.below(192) as i64);
        let rgb = [0, 1, 2].map(|_| 0.2 + 2.8 * rng80.unit());
        map80.insert(cell, Emission::from_linear_rgb(rgb, i % 8 == 0).unwrap());
    }
    let field80 = Lamps(map80);
    let tree80 = tree_of(&field80);
    let scene80 = LightScene::new(&field80, &tree80, None, params()).unwrap();
    let flat80 = scene80.flatten();
    let eye80 = [24.0, 24.0, 24.0];
    let mut vol80 = volume_with(&gpu, &flat80);
    vol80.set_extent(8);
    let bytes80 = filled(&gpu, &mut vol80, eye80, &no_solid);
    let mut rng_sample = Rng(83);
    for (k, level_bytes) in bytes80.iter().enumerate() {
        let bk = vol80.clipmap().resident(k).unwrap();
        let ck = cell_metres(PITCH, k);
        for _ in 0..64 {
            let c = [0, 1, 2].map(|a| bk.lo[a] + rng_sample.below(8) as i64);
            let p = c.map(|v| (v as f64 + 0.5) * ck);
            let norm = scene80.normal_incidence(p);
            let t = texel_of(c, SIDE);
            for f in 0..6 {
                let n = Lobe::FACES[f].normal().map(|v| v as f64);
                let brute = scene80.brute_force(p, n, false);
                let got = texel(level_bytes, t, f);
                for ch in 0..3 {
                    assert!(
                        (f64::from(got[ch]) - brute[ch]).abs()
                            <= 0.05 * norm[ch] + norm[ch].abs() / 1024.0 + 1e-4,
                        "EL-2(a) lvl {k} cell {c:?} face {f} ch {ch}: {} vs {}",
                        got[ch],
                        brute[ch]
                    );
                }
            }
        }
    }

    // EL-2(b): Opposite corners of chunk (0,0,0) (s = 32 * 0.25 = 8 m) at 3s, 4s, and 8s.
    let mut map = BTreeMap::new();
    map.insert([1, 1, 1], Emission::from_linear_rgb([1.0, 1.0, 1.0], false).unwrap());
    map.insert([30, 30, 30], Emission::from_linear_rgb([1.0, 1.0, 1.0], false).unwrap());
    let field = Lamps(map);
    let tree = tree_of(&field);
    let scene = LightScene::new(&field, &tree, None, params()).unwrap();
    let flat_gate = scene.flatten();
    let mut flat_fit = flat_gate.clone();
    flat_fit.fault = 3;

    let mut worst_gate = 0.0f64;
    let mut worst_fit_near = 0.0f64;
    let mut descended_near = 0usize;
    let mut fit_coarse_near = 0usize;
    for (idx, eye) in [[22.0, 16.0, 16.0], [42.0, 40.0, 40.0]].into_iter().enumerate() {
        let mut vol_gate = volume_with(&gpu, &flat_gate);
        vol_gate.set_extent(8);
        let gate_bytes = filled(&gpu, &mut vol_gate, eye, &no_solid);
        let mut vol_fit = volume_with(&gpu, &flat_fit);
        vol_fit.set_extent(8);
        let fit_bytes = filled(&gpu, &mut vol_fit, eye, &no_solid);

        let box2 = vol_gate.clipmap().resident(2).unwrap();
        let cell2 = cell_metres(PITCH, 2);
        let sv2 = cell_voxels(2);
        for bz in box2.lo[2]..box2.hi[2] {
            for by in box2.lo[1]..box2.hi[1] {
                for bx in box2.lo[0]..box2.hi[0] {
                    let c = [bx, by, bz];
                    let p = c.map(|v| (v as f64 + 0.5) * cell2);
                    let ph = c.map(|v| ((2 * v + 1) * sv2) as i32);
                    let norm = scene.normal_incidence(p)[0];
                    let t = texel_of(c, SIDE);
                    if idx == 0 {
                        if flat_gate.ambient_cube(ph).nodes == 0 {
                            descended_near += 1;
                        }
                        if flat_fit.ambient_cube(ph).nodes > 0 {
                            fit_coarse_near += 1;
                        }
                    }
                    for f in 0..6 {
                        let n = Lobe::FACES[f].normal().map(|v| v as f64);
                        let all = scene.brute_force(p, n, false)[0];
                        let g = f64::from(texel(&gate_bytes[2], t, f)[0]);
                        let ft = f64::from(texel(&fit_bytes[2], t, f)[0]);
                        if all >= 0.2 * norm {
                            worst_gate = worst_gate.max((g - all).abs() / all);
                            if idx == 0 {
                                worst_fit_near = worst_fit_near.max((ft - all).abs() / all);
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(descended_near > 0 && fit_coarse_near > 0, "gate must descend near while fit accepts coarse");
    assert!(worst_gate <= 0.055, "GPU rigorous gate worst relative error {worst_gate}");
    assert!(
        worst_fit_near > 0.15,
        "control: GPU fit rule worst relative error {worst_fit_near} must exceed 15% (~21x fit)"
    );

    // EL-2(c): Over-cap scene — raising eps holds every cell within its reported epsilon; DropOverCap fails.
    // 40 isotropic (volume) lamps across 8 adjacent chunks straddling [32, 32, 32] (5 > DIRECT
    // faces per chunk) exceed max_nodes = 1 at eps = 0.05 and collapse into 1 L1 node cleanly at
    // eps = 0.1..0.4, while DropOverCap (fault = 5) drops 7 of 8 chunks (~87.5 % flux lost) and
    // violates the reported-epsilon bound.
    let mut many = BTreeMap::new();
    for cz in 0..2i64 {
        for cy in 0..2i64 {
            for cx in 0..2i64 {
                for i in 0..5i64 {
                    many.insert(
                        [
                            28 + cx * 4 + (i & 1) * 3,
                            28 + cy * 4 + ((i >> 1) & 1) * 3,
                            28 + cz * 4 + ((i >> 2) & 1) * 3,
                        ],
                        Emission::from_linear_rgb([1.0, 1.0, 1.0], true).unwrap(),
                    );
                }
            }
        }
    }
    let multi_field = Lamps(many);
    let multi_tree = tree_of(&multi_field);
    let cap_scene =
        LightScene::new(&multi_field, &multi_tree, None, LightParams { max_nodes: 1, ..params() }).unwrap();
    let flat_cap = cap_scene.flatten();
    let mut flat_drop = flat_cap.clone();
    flat_drop.fault = 5;
    let cap_eye = [18.0, 8.0, 8.0];
    let mut vol_cap = volume_with(&gpu, &flat_cap);
    vol_cap.set_extent(8);
    let cap_bytes = filled(&gpu, &mut vol_cap, cap_eye, &no_solid);
    let mut vol_drop = volume_with(&gpu, &flat_drop);
    vol_drop.set_extent(8);
    let drop_bytes = filled(&gpu, &mut vol_drop, cap_eye, &no_solid);
    let cap_box = vol_cap.clipmap().resident(1).unwrap();
    let cap_cell1 = cell_metres(PITCH, 1);
    let sv1 = cell_voxels(1);
    let mut sum_cap = 0.0f64;
    let mut sum_drop = 0.0f64;
    let mut raised_cells = 0usize;
    let mut drop_exceeded_eps = false;
    for bz in cap_box.lo[2]..cap_box.hi[2] {
        for by in cap_box.lo[1]..cap_box.hi[1] {
            for bx in cap_box.lo[0]..cap_box.hi[0] {
                let c = [bx, by, bz];
                let t = texel_of(c, SIDE);
                let p = c.map(|v| (v as f64 + 0.5) * cap_cell1);
                let ph = c.map(|v| ((2 * v + 1) * sv1) as i32);
                let fc = flat_cap.ambient_cube(ph);
                let eps = f64::from(fc.epsilon);
                if eps > 0.05 && eps <= 0.45 {
                    raised_cells += 1;
                }
                let norm = cap_scene.normal_incidence(p)[0];
                for f in 0..6 {
                    let g = f64::from(texel(&cap_bytes[1], t, f)[0]);
                    let d = f64::from(texel(&drop_bytes[1], t, f)[0]);
                    sum_cap += g;
                    sum_drop += d;
                    if (bx + by + bz) % 4 == 0 {
                        let n = Lobe::FACES[f].normal().map(|v| v as f64);
                        let all = cap_scene.brute_force(p, n, false)[0];
                        assert!(
                            (g - all).abs() <= eps * norm + norm / 1024.0 + 1e-4,
                            "EL-2(c) GPU cap cell {c:?} exceeded reported eps={eps}: {} vs {all} (norm {norm})",
                            (g - all).abs()
                        );
                        if (d - all).abs() > eps * norm + norm / 1024.0 + 1e-4 {
                            drop_exceeded_eps = true;
                        }
                    }
                }
            }
        }
    }
    assert!(
        raised_cells > 0 && drop_exceeded_eps,
        "expected raised eps cells ({raised_cells}) and DropOverCap control failure ({drop_exceeded_eps})"
    );
    assert!(sum_cap > 0.0 && sum_drop < 0.85 * sum_cap, "GPU drop-cap {sum_drop} vs raised eps {sum_cap}");
}

#[test]
fn gpu_t8_path_independence_matches_and_history_cut_differs() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let mut map = BTreeMap::new();
    map.insert([1, 1, 1], Emission::from_linear_rgb([1.0, 0.8, 0.6], false).unwrap());
    map.insert([30, 30, 30], Emission::from_linear_rgb([1.0, 0.8, 0.6], false).unwrap());
    let field = Lamps(map);
    let tree = tree_of(&field);
    let flat_pure = LightScene::new(&field, &tree, None, params()).unwrap().flatten();

    let near_start = [36.0, 20.0, 20.0];
    let far_start = [200.0, 20.0, 20.0];
    let arrive = [40.0, 20.0, 20.0];

    let run_path =
        |flat: &FlatLight, start: [f64; 3]| -> ([Vec<u8>; 3], [cav_render::light_volume::Box3; 3]) {
            let mut vol = volume_with(&gpu, flat);
            vol.set_extent(8);
            let _ = filled(&gpu, &mut vol, start, &no_solid);
            let out = filled(&gpu, &mut vol, arrive, &no_solid);
            let boxes = std::array::from_fn(|k| vol.clipmap().resident(k).unwrap());
            (out, boxes)
        };

    let (bytes_a, boxes_a) = run_path(&flat_pure, near_start);
    let (bytes_b, boxes_b) = run_path(&flat_pure, far_start);
    assert_eq!(boxes_a, boxes_b);
    for k in 0..LEVELS {
        let b = boxes_a[k];
        for cz in b.lo[2]..b.hi[2] {
            for cy in b.lo[1]..b.hi[1] {
                for cx in b.lo[0]..b.hi[0] {
                    let t = texel_of([cx, cy, cz], SIDE);
                    for f in 0..6 {
                        assert_eq!(
                            texel(&bytes_a[k], t, f),
                            texel(&bytes_b[k], t, f),
                            "level {k} cell [{cx}, {cy}, {cz}] face {f}: pure cut must be bit-identical regardless of path"
                        );
                    }
                }
            }
        }
    }

    let mut flat_hist = flat_pure;
    flat_hist.fault = 4;
    let (hist_a, hist_boxes) = run_path(&flat_hist, near_start);
    let (hist_b, _) = run_path(&flat_hist, far_start);
    let mut hist_differs = false;
    let hb = hist_boxes[2];
    'hist: for cz in hb.lo[2]..hb.hi[2] {
        for cy in hb.lo[1]..hb.hi[1] {
            for cx in hb.lo[0]..hb.hi[0] {
                let t = texel_of([cx, cy, cz], SIDE);
                for f in 0..6 {
                    if texel(&hist_a[2], t, f) != texel(&hist_b[2], t, f) {
                        hist_differs = true;
                        break 'hist;
                    }
                }
            }
        }
    }
    assert!(hist_differs, "control: camera-history cut must differ between two camera paths");
}

#[test]
fn gpu_coarse_unloaded_emitters_and_far_clip_rule_with_badge() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    // Unloaded far chunk still lights scene seamlessly within gate.
    let mut map = BTreeMap::new();
    let far_chunk = ChunkKey::new(3, 0, 0);
    map.insert([4, 16, 16], Emission::from_linear_rgb([0.5, 0.5, 0.5], false).unwrap());
    for dy in 0..2 {
        for dz in 0..2 {
            map.insert([98, 15 + dy, 15 + dz], Emission::from_linear_rgb([2.0, 1.5, 1.0], false).unwrap());
        }
    }
    let field = Lamps(map);
    let tree = tree_of(&field);
    let full = LightScene::new(&field, &tree, None, params()).unwrap();
    let partial = LightScene::new_with_loaded(&field, &tree, None, params(), &|k| k != far_chunk).unwrap();
    let flat_partial = partial.flatten();
    let eye = [12.0, 4.0, 4.0];
    let mut vol_partial = volume_with(&gpu, &flat_partial);
    vol_partial.set_extent(8);
    let partial_bytes = filled(&gpu, &mut vol_partial, eye, &no_solid);
    let c2 = [6, 2, 2];
    let p2 = c2.map(|v| (v as f64 + 0.5) * cell_metres(PITCH, 2));
    let t2 = texel_of(c2, SIDE);
    let norm = full.normal_incidence(p2);
    let mut total_unloaded = 0.0f32;
    for f in 0..6 {
        let n = Lobe::FACES[f].normal().map(|v| v as f64);
        let brute = full.brute_force(p2, n, false);
        let got = texel(&partial_bytes[2], t2, f);
        total_unloaded += got[0];
        for ch in 0..3 {
            assert!(
                (f64::from(got[ch]) - brute[ch]).abs() <= 0.055 * norm[ch] + 1e-4,
                "unloaded GPU texel delta at face {f} ch {ch}: {} vs {}",
                got[ch],
                brute[ch]
            );
        }
    }
    assert!(total_unloaded > 0.0, "unloaded coarse node must illuminate scene");
    // Shadowed unloaded coarse node: solid wall blocks coarse lobe-centroid rays on GPU.
    let mut wall_map = BTreeMap::new();
    for dy in 0..2 {
        for dz in 0..2 {
            wall_map
                .insert([98, 15 + dy, 15 + dz], Emission::from_linear_rgb([4.0, 2.0, 1.0], false).unwrap());
        }
    }
    let wall_field = Lamps(wall_map);
    let wall_tree = tree_of(&wall_field);
    let flat_wall = LightScene::new_with_loaded(&wall_field, &wall_tree, None, params(), &|k| k != far_chunk)
        .unwrap()
        .flatten();
    let mut vol_wall_unsh = volume_with(&gpu, &flat_wall);
    vol_wall_unsh.set_extent(8);
    let wall_unsh = filled(&gpu, &mut vol_wall_unsh, eye, &no_solid);
    let mut vol_wall_sh = volume_with(&gpu, &flat_wall);
    vol_wall_sh.set_extent(8);
    vol_wall_sh.set_shadows(Some(Box::new(|lo, hi| {
        let mut out = Vec::new();
        let x0 = 60.max(lo[0]);
        let x1 = 62.min(hi[0]);
        let y0 = 0.max(lo[1]);
        let y1 = 32.min(hi[1]);
        let z0 = 0.max(lo[2]);
        let z1 = 32.min(hi[2]);
        for z in z0..z1 {
            for y in y0..y1 {
                for x in x0..x1 {
                    out.push([x, y, z]);
                }
            }
        }
        out
    })));
    let wall_sh = filled(&gpu, &mut vol_wall_sh, eye, &|lvl, cell| {
        let s = cell_voxels(lvl);
        let vx = cell[0] * s;
        let vy = cell[1] * s;
        let vz = cell[2] * s;
        vx < 62 && vx + s > 60 && vy < 32 && vy + s > 0 && vz < 32 && vz + s > 0
    });
    let blocked_c = [4, 2, 2];
    let blocked_t = texel_of(blocked_c, SIDE);
    let unsh_val = texel(&wall_unsh[2], blocked_t, 0)[0];
    let sh_val = texel(&wall_sh[2], blocked_t, 0)[0];
    assert!(unsh_val > 1e-4, "unshadowed unloaded emitter must reach {blocked_c:?}");
    assert!(
        sh_val <= 0.05 * unsh_val,
        "shadowed unloaded emitter behind solid wall must be blocked: {sh_val} vs {unsh_val}"
    );
    // Control A (no coarse fallback on the same populated tree): stripping FLAG_UNLOADED_NODE leaves cell dark.
    let flat_no_fallback = flat_wall.without_unloaded_coarse_nodes();
    let mut vol_no_fb = volume_with(&gpu, &flat_no_fallback);
    vol_no_fb.set_extent(8);
    let no_fb_bytes = filled(&gpu, &mut vol_no_fb, eye, &no_solid);
    assert_eq!(
        texel(&no_fb_bytes[2], blocked_t, 0)[0],
        0.0,
        "control A: same tree without unloaded coarse fallback produces zero"
    );

    // Far-emitter clip rule: bright emitter r_cut ~ 142.7 m (> default 60 m outer radius) raises outer_shift cleanly.
    let mut bright = BTreeMap::new();
    bright.insert([16, 16, 16], Emission::from_linear_rgb([1000.0, 1000.0, 1000.0], false).unwrap());
    let bright_field = Lamps(bright);
    let bright_tree = tree_of(&bright_field);
    let bright_flat = LightScene::new(&bright_field, &bright_tree, None, params()).unwrap().flatten();
    let mut vol_raised = volume_with(&gpu, &bright_flat);
    assert!(
        vol_raised.outer_shift() > DEFAULT_OUTER_SHIFT && vol_raised.outer_shift() <= MAX_OUTER_SHIFT,
        "expected raised outer shift, got {}",
        vol_raised.outer_shift()
    );
    assert!(!vol_raised.is_far_clipped(), "r_cut ~ 142.7 m must fit within MAX_OUTER_SHIFT");
    assert!(!vol_raised.notes().iter().any(|n| n.contains("emitter light clipped")));
    vol_raised.set_extent(8);
    let raised_eye = [90.0, 4.0, 4.0];
    let raised_bytes = filled(&gpu, &mut vol_raised, raised_eye, &no_solid);
    let raised_cell = vol_raised.clipmap().resident(2).unwrap().lo.map(|v| v + 4);
    let raised_val = texel(&raised_bytes[2], texel_of(raised_cell, SIDE), 1)[0];
    assert!(raised_val > 0.0, "raised outer clipmap must light at 90 m, got {raised_val}");
    // Control: capping max_outer_shift at default (2 -> 60 m) clips and surfaces badge.
    let mut vol_no_raise = LightVolume::new(&gpu, PITCH);
    vol_no_raise.set_max_outer_shift(DEFAULT_OUTER_SHIFT);
    vol_no_raise.set_scene(&gpu, &bright_flat).unwrap();
    assert_eq!(vol_no_raise.outer_shift(), DEFAULT_OUTER_SHIFT);
    assert!(vol_no_raise.is_far_clipped());
    assert!(vol_no_raise.notes().iter().any(|n| n.contains("emitter light clipped")));

    // Ultra-bright emitter exceeding MAX_OUTER_SHIFT (480 m) clips with badge wired through WorldGpu.
    let mut ultra = BTreeMap::new();
    for dy in 0..4 {
        for dz in 0..4 {
            ultra.insert(
                [16, 16 + dy, 16 + dz],
                Emission::from_linear_rgb([9000.0, 9000.0, 9000.0], false).unwrap(),
            );
        }
    }
    let ultra_field = Lamps(ultra);
    let ultra_tree = tree_of(&ultra_field);
    let ultra_flat = LightScene::new(&ultra_field, &ultra_tree, None, params()).unwrap().flatten();
    let vol_clipped = volume_with(&gpu, &ultra_flat);
    assert_eq!(vol_clipped.outer_shift(), MAX_OUTER_SHIFT);
    assert!(vol_clipped.is_far_clipped());
    assert!(vol_clipped.notes().iter().any(|n| n.contains("emitter light clipped")));

    let mut world = cav_render::world::WorldGpu::default();
    world.set_light_volume(Some(&vol_clipped), Vec3::ZERO);
    assert!(
        world.light_notes.iter().any(|n| n.contains("emitter light clipped")),
        "WorldGpu::light_notes must surface far-emitter clip badge: {:?}",
        world.light_notes
    );
    // Data look / unlit clears light_notes cleanly.
    world.set_light(None);
    assert!(world.light_notes.is_empty());
}
