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

use cav_core::voxel::emitter::Emission;
use cav_core::voxel::world::ChunkKey;
use cav_gpu::Gpu;
use cav_render::light_volume::{
    Fetch, LEVELS, LightVolume, SIDE, cell_metres, cell_voxels, fetch_layout, fetch_source, texel_of,
};
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::flat::FlatLight;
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
