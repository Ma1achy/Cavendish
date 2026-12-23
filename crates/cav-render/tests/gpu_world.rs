//! The world's GPU kernels against their CPU twins, and a world drawn near and far
//! (`docs/slices/S4.md` R10, R11, R15). The GPU tier: `cargo xtask gpu`.

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey};
use cav_gpu::Gpu;
use cav_gpu::wgpu::{self, util::DeviceExt};
use cav_render::world::{
    BRICK_WORDS, GpuCaps, MAX_MARCH_STEPS, WorldGpu, brick_words, frustum_planes, march, march_source,
    visible,
};
use cav_render::{Camera, Frame, Renderer};
use cav_sim::world::clipmap::{WorldFrame, level_count, levels, lod_centre, ring};
use cav_sim::world::{MaterialSpec, PieceKind, PieceSpec, World, WorldSpec};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

fn unit(seed: u64, n: u64) -> f64 {
    let mut z = seed.wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

fn gpu() -> Gpu {
    Gpu::new().expect("the GPU tier needs an adapter")
}

fn view(target: [f64; 3], yaw: f64, pitch: f64, distance: f64) -> ViewSpec {
    let mut v =
        ViewSpec::framing(&SceneSpec::room(), NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    v.target = target;
    v.yaw = yaw;
    v.pitch = pitch;
    v.distance = distance;
    v
}

#[test]
fn gpu_world_culling_matches_the_cpu() {
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    let grid = cav_core::voxel::world::WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let cells = Arc::new(ChunkCells {
        key: ChunkKey::new(0, 0, 0),
        leaves: vec![cav_core::voxel::Leaf { key: 0, level: 0, count: 1, material: 0 }],
        palette: vec![0],
    });
    let (pipelines, store) = renderer.world_parts();
    let mut compared = 0;
    let (mut seen, mut hidden) = (0, 0);
    // Control: the twin with one plane turned round disagrees with the GPU, so the comparison
    // can fail.
    let mut disagree = 0;
    for camera_n in 0..20u64 {
        let v = view(
            [40.0 * (unit(camera_n, 0) - 0.5), 40.0 * (unit(camera_n, 1) - 0.5), 2.0],
            360.0 * unit(camera_n, 2),
            -10.0 + 60.0 * unit(camera_n, 3),
            5.0 + 20.0 * unit(camera_n, 4),
        );
        let camera = Camera::new(&v, 1.6);
        // About a hundred chunks a camera within its level-0 box: 2000 boxes in all.
        let centre = lod_centre(&v);
        let level = levels(&grid, centre, 16, 1)[0];
        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[200, 100, 50]],
            ring: 16,
            levels: 1,
            world: 7 + camera_n,
            ..WorldFrame::default()
        };
        for i in 0..100u64 {
            let k = [0, 1, 2].map(|a| level.lo[a] + (unit(camera_n * 1000 + i, 5 + a as u64) * 32.0) as i64);
            let key = ChunkKey::new(k[0], k[1], k[2]);
            frame.chunks_mut().insert(key, Arc::new(ChunkCells { key, ..(*cells).clone() }));
        }
        let mut world = store.lock().unwrap();
        let draw =
            world.prepare(&gpu, pipelines, &frame, &v, &camera, [1600, 1000], true).expect("a frame to draw");
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        world.cull(pipelines, &mut encoder, &draw, None);
        gpu.queue.submit([encoder.finish()]);
        let (indirect, chunks) = world.indirect(&draw);
        let bytes = gpu.read_buffer(indirect.expect("draws")).unwrap();
        let words: Vec<u32> = bytemuck::cast_slice(&bytes).to_vec();
        let planes = frustum_planes(&camera.view_proj).map(|p| p.map(|x| x as f32));
        for (i, key) in chunks.iter().enumerate() {
            let lo = grid.chunk_box(*key).lo - camera.origin;
            let cpu = visible(&planes, [lo.x as f32, lo.y as f32, lo.z as f32], grid.chunk_side() as f32);
            let on_gpu = words[i * 5 + 1] == 1;
            assert_eq!(on_gpu, cpu, "camera {camera_n}, chunk {key:?}");
            let mut turned = planes;
            turned[0] = turned[0].map(|v| -v);
            let wrong = visible(&turned, [lo.x as f32, lo.y as f32, lo.z as f32], grid.chunk_side() as f32);
            disagree += usize::from(wrong != on_gpu);
            assert_eq!(words[i * 5], 36, "one cell: six faces, six indices each");
            compared += 1;
            if cpu { seen += 1 } else { hidden += 1 }
        }
    }
    eprintln!(
        "{compared} boxes compared: {seen} seen, {hidden} culled; a turned plane disagrees on {disagree}"
    );
    assert!(compared >= 1900 && seen > 100 && hidden > 100, "{compared} {seen} {hidden}");
    assert!(disagree > 100, "{disagree}");
}

#[test]
fn gpu_brick_march_matches_the_cpu() {
    let gpu = gpu();
    // Eight bricks of random cells at different fills.
    let bricks: Vec<Vec<u32>> = (0..8u64)
        .map(|b| {
            let mut brick = Brick::empty(1, ChunkKey::new(0, 0, 0));
            let fill = [0.0005, 0.002, 0.01, 0.03, 0.1, 0.3, 0.001, 0.05][b as usize];
            for i in 0..32 * 32 * 32u64 {
                if unit(100 + b, i) < fill {
                    brick.set([(i % 32) as u32, (i / 32 % 32) as u32, (i / 1024) as u32]);
                }
            }
            brick_words(&brick)
        })
        .collect();
    // Rays from every face, inward, at random angles.
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    #[repr(C)]
    struct Ray {
        start: [f32; 4],
        dir: [f32; 4],
        info: [u32; 4],
    }
    let mut rays = Vec::new();
    for r in 0..4096u64 {
        let face = (r % 6) as usize;
        let axis = face / 2;
        let positive = face % 2 == 1;
        let mut start = [(32.0 * unit(r, 1)) as f32, (32.0 * unit(r, 2)) as f32, (32.0 * unit(r, 3)) as f32];
        start[axis] = if positive { 32.0 } else { 0.0 };
        let mut dir = [(unit(r, 4) - 0.5) as f32, (unit(r, 5) - 0.5) as f32, (unit(r, 6) - 0.5) as f32];
        dir[axis] = (0.3 + unit(r, 7) as f32) * if positive { -1.0 } else { 1.0 };
        // Entering through the face it starts on: stepping into −x from +x comes in through +x.
        let entry = (axis * 2) as u32 + u32::from(positive);
        rays.push(Ray {
            start: [start[0], start[1], start[2], 0.0],
            dir: [dir[0], dir[1], dir[2], 0.0],
            info: [(r % 8) as u32, entry, 0, 0],
        });
    }
    // Rays along an axis or in an axis plane (an orthographic named view: components exactly
    // zero, the review's I9), half of them starting on a sub-block's plane or a cell's.
    let along = rays.len();
    for r in 0..1024u64 {
        let face = (r % 6) as usize;
        let axis = face / 2;
        let positive = face % 2 == 1;
        let on_plane =
            |v: f64| if r % 2 == 0 { (8.0 * (v * 4.0).floor()).min(24.0) } else { (32.0 * v).floor() };
        let mut start =
            [on_plane(unit(r, 11)) as f32, on_plane(unit(r, 12)) as f32, on_plane(unit(r, 13)) as f32];
        if r % 4 >= 2 {
            start = start.map(|v| v + 0.5);
        }
        start[axis] = if positive { 32.0 } else { 0.0 };
        let mut dir = [0.0f32; 3];
        dir[axis] = if positive { -1.0 } else { 1.0 };
        // A quarter in a plane: one other component not zero.
        if r % 8 >= 6 {
            dir[(axis + 1) % 3] = (unit(r, 14) - 0.5) as f32;
        }
        let entry = (axis * 2) as u32 + u32::from(positive);
        rays.push(Ray {
            start: [start[0], start[1], start[2], 0.0],
            dir: [dir[0], dir[1], dir[2], 0.0],
            info: [(r % 8) as u32, entry, 0, 0],
        });
    }
    let device = &gpu.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("march"),
        source: wgpu::ShaderSource::Wgsl(march_source().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("march"),
        layout: None,
        module: &module,
        entry_point: Some("cs_march"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let init = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
    };
    let all: Vec<u32> = bricks.concat();
    assert_eq!(all.len(), 8 * BRICK_WORDS);
    let ray_buffer = init(bytemuck::cast_slice(&rays), wgpu::BufferUsages::STORAGE);
    let brick_buffer = init(bytemuck::cast_slice(&all), wgpu::BufferUsages::STORAGE);
    let found = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (rays.len() * 32) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ray_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: found.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: brick_buffer.as_entire_binding() },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((rays.len() as u32).div_ceil(64), 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);
    let bytes = gpu.read_buffer(&found).unwrap();
    let words: Vec<u32> = bytemuck::cast_slice(&bytes).to_vec();
    let (mut hits, mut worst_t, mut most_steps, mut different) = (0, 0f32, 0, Vec::new());
    let mut axis_hits = 0;
    for (i, ray) in rays.iter().enumerate() {
        let w = &words[i * 8..i * 8 + 8];
        let cpu = march(
            &bricks[ray.info[0] as usize],
            [ray.start[0], ray.start[1], ray.start[2]],
            [ray.dir[0], ray.dir[1], ray.dir[2]],
            ray.info[1],
        );
        let gpu_hit = w[0] == 1;
        let gpu_cell = [w[4] as i32, w[5] as i32, w[6] as i32];
        most_steps = most_steps.max(w[3]).max(cpu.steps);
        if gpu_hit != cpu.hit || (cpu.hit && (gpu_cell != cpu.cell || w[2] != cpu.face)) {
            different.push((i, cpu, gpu_hit, gpu_cell, f32::from_bits(w[1])));
            continue;
        }
        if cpu.hit {
            hits += 1;
            axis_hits += usize::from(i >= along);
            worst_t = worst_t.max((f32::from_bits(w[1]) - cpu.t).abs());
        }
        // Every number the GPU gave back is finite.
        assert!(f32::from_bits(w[1]).is_finite(), "ray {i}: t {}", f32::from_bits(w[1]));
    }
    eprintln!(
        "{} rays ({} along an axis or in its plane): {hits} hits ({axis_hits} of those); t within {worst_t:e} \
         cells; at most {most_steps} steps; {} differ",
        rays.len(),
        rays.len() - along,
        different.len()
    );
    assert!(different.is_empty(), "{:?}", &different[..different.len().min(5)]);
    // Within 1e-4 of the brick's side (32 cells), and within the step cap.
    assert!(worst_t <= 1e-4 * 32.0, "{worst_t}");
    assert!(most_steps <= MAX_MARCH_STEPS);
    assert!(hits > 1000 && hits < 5000, "{hits}");
    assert!(axis_hits > 100 && axis_hits < 1024, "{axis_hits}");
}

/// A world of hills at 50 cm, 240 m across, its frame made resident for `v` as the engine's
/// streaming would make it.
fn hills_frame(v: &ViewSpec) -> WorldFrame {
    let spec = WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![MaterialSpec::plain("grass", 1800.0, "#40c040")],
        pieces: vec![PieceSpec {
            label: "hills".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-120.0, -120.0],
                hi: [120.0, 120.0],
                bottom: -3.0,
                level: -1.0,
                relief: 1.5,
                wavelength: 60.0,
                seed: 3,
            },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 32.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let world = World::new(&spec);
    let grid = world.grid;
    let extent = world.extent().unwrap();
    let n = ring(spec.lod.error_px);
    let centre = lod_centre(v);
    let count = level_count(&grid, &extent, centre, n);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: world.colours.clone(),
        ring: n,
        levels: count,
        extent: Some(extent),
        world: spec.hash(),
        ..WorldFrame::default()
    };
    for level in levels(&grid, centre, n, count) {
        for key in level.keys(grid.bricks_of(level.level, &extent)) {
            if level.level == 0 {
                if let Some(chunk) = world.chunk(key).unwrap() {
                    frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
                }
            } else if let Some(brick) = world.brick(level.level, key) {
                frame.bricks_mut().insert((level.level, key), Arc::new(brick));
            }
        }
    }
    frame
}

/// Prepares `frame` for `v` on `world` (a picture taken once: every mesh wanted is made).
fn prepare(gpu: &Gpu, renderer: &Renderer, world: &mut WorldGpu, frame: &WorldFrame, v: &ViewSpec) {
    let (pipelines, _) = renderer.world_parts();
    let camera = Camera::new(v, 480.0 / 270.0);
    world.prepare(gpu, pipelines, frame, v, &camera, [480, 270], true).expect("a frame to draw");
}

#[test]
fn gpu_a_mesh_made_from_old_neighbours_is_made_again() {
    // The S25 interim review's M3: off the frame, a mesh made before a neighbour arrived is not
    // taken in (its buried face would be drawn), and is made again. A full chunk A alone is
    // handed to the meshing threads (six faces); before it is taken in, B arrives beside it: the
    // frame that takes A's mesh in rejects it (nothing drawn of A yet). Control: taking in
    // whatever comes back draws A's six faces that frame, the one against B among them.
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    let v = view([4.0, 4.0, 4.0], 30.0, 20.0, 30.0);
    let (pipelines, _) = renderer.world_parts();
    let camera = Camera::new(&v, 480.0 / 270.0);
    for (stale, want) in [(false, [0, 0, 0]), (true, [1, 0, 24])] {
        let mut world = WorldGpu::default();
        world.set_background(true);
        world.accept_stale_meshes = stale;
        let mut frame = full_frame(&[[0, 0, 0]]);
        // A handed out; its mesh (six faces) made while we wait.
        world.prepare(&gpu, pipelines, &frame, &v, &camera, [480, 270], false);
        std::thread::sleep(std::time::Duration::from_millis(300));
        // B arrives; the next frame takes in what is done: A's mesh, made without B.
        frame.chunks_mut().insert(ChunkKey::new(1, 0, 0), full(ChunkKey::new(1, 0, 0)));
        world.prepare(&gpu, pipelines, &frame, &v, &camera, [480, 270], false);
        assert_eq!(world.counts(), want, "stale meshes accepted: {stale}");
        // And once nothing waits, A and B are ten faces either way (a stale mesh is made again).
        for _ in 0..400 {
            if !world.incomplete {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            world.prepare(&gpu, pipelines, &frame, &v, &camera, [480, 270], false);
        }
        assert_eq!(world.counts(), [2, 0, 40]);
    }
}

#[test]
fn gpu_meshes_past_the_vertex_cap_are_not_drawn() {
    // W7: the near field's caps reached with small ones; the nearest meshes are kept, the cap is
    // said, and a frame at the cap makes no meshes (the review's I5, I7).
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    let v = view([0.0, 0.0, 2.0], 200.0, 8.0, 6.0);
    let frame = hills_frame(&v);
    let mut whole = WorldGpu::default();
    prepare(&gpu, &renderer, &mut whole, &frame, &v);
    let [meshes, bricks, vertices] = whole.counts();
    assert!(whole.notes.iter().all(|n| !n.contains("not drawn (the nearest are)")), "{:?}", whole.notes);
    // More of each than the small caps below, so each binds: the brick cap below is 7, and more
    // than 7 bricks are wanted (only those in the frustum are uploaded since S4's second review,
    // minor 15; this view holds 16).
    assert!(meshes > 20 && vertices > 10_000 && bricks > 7, "{meshes} {vertices} {bricks}");
    // The vertex cap: a third of what this view wants.
    let cap = vertices / 3;
    let mut capped = WorldGpu::with_caps(GpuCaps { vertices: cap, ..GpuCaps::default() });
    prepare(&gpu, &renderer, &mut capped, &frame, &v);
    let [held, _, held_vertices] = capped.counts();
    assert!(held_vertices <= cap && held < meshes && held > 0, "{held_vertices} of {cap}");
    assert!(capped.notes.iter().any(|n| n.contains(&format!("meshes past {cap} vertices are not drawn"))));
    // The next frame at the cap meshes nothing, and says the cap again.
    let made = capped.meshed;
    prepare(&gpu, &renderer, &mut capped, &frame, &v);
    assert_eq!(capped.meshed, made, "no meshes are made and thrown away at the cap");
    assert!(capped.notes.iter().any(|n| n.contains("vertices are not drawn")));
    // Nor a frame with the eye nudged round, which lists the waiting chunks in another order
    // (S4's second review, J3).
    let mut nudged = v.clone();
    nudged.yaw += 7.0;
    nudged.distance += 0.3;
    let camera = |view: &ViewSpec| Camera::new(view, 480.0 / 270.0);
    let before = capped.waiting(&frame, &v, &camera(&v));
    let after = capped.waiting(&frame, &nudged, &camera(&nudged));
    let sorted = |mut keys: Vec<ChunkKey>| {
        keys.sort_unstable();
        keys
    };
    // (The third review's minor 5: the nudge does reorder the same waiting chunks.)
    assert!(before != after && sorted(before.clone()) == sorted(after.clone()), "{} waiting", before.len());
    prepare(&gpu, &renderer, &mut capped, &frame, &nudged);
    assert_eq!(capped.meshed, made, "a camera moving at the cap makes no meshes");
    // Control: the capped frame made more meshes than it kept (which the next frame would make
    // and throw away again, but for the fingerprint), and a camera moved starts it again.
    assert!(made > held as u64, "{made} made, {held} kept");
    let moved = view([30.0, 10.0, 2.0], 120.0, 8.0, 6.0);
    prepare(&gpu, &renderer, &mut capped, &hills_frame(&moved), &moved);
    assert!(capped.meshed > made);
    // The slot cap: at most that many meshes.
    let mut few = WorldGpu::with_caps(GpuCaps { meshes: 5, ..GpuCaps::default() });
    prepare(&gpu, &renderer, &mut few, &frame, &v);
    assert!(few.counts()[0] <= 5 && few.notes.iter().any(|n| n.contains("chunks past 5 are not drawn")));
    // The brick cap: at most that many bricks, the nearest.
    let mut store = WorldGpu::with_caps(GpuCaps { bricks: 7, ..GpuCaps::default() });
    prepare(&gpu, &renderer, &mut store, &frame, &v);
    assert!(store.counts()[1] == 7 && store.notes.iter().any(|n| n.contains("bricks past 7 are not drawn")));
    // A cap is never raised past its constant.
    let asked = GpuCaps { meshes: usize::MAX, vertices: usize::MAX, bricks: usize::MAX };
    let mut most = WorldGpu::with_caps(asked);
    prepare(&gpu, &renderer, &mut most, &frame, &v);
    assert_eq!(most.counts(), whole.counts());
}

/// A chunk full of one material: six faces of four vertices when alone.
fn full(key: ChunkKey) -> Arc<ChunkCells> {
    Arc::new(ChunkCells {
        key,
        leaves: vec![cav_core::voxel::Leaf { key: 0, level: 5, count: 1, material: 0 }],
        palette: vec![0],
    })
}

/// A frame of full chunks at `keys`, on a grid of 25 cm (chunks of 8 m), seen from `view`'s
/// camera (within its level 0).
fn full_frame(keys: &[[i64; 3]]) -> WorldFrame {
    let grid = cav_core::voxel::world::WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: vec![[200, 100, 50]],
        ring: 16,
        levels: 1,
        world: 99,
        ..WorldFrame::default()
    };
    for k in keys {
        let key = ChunkKey::new(k[0], k[1], k[2]);
        frame.chunks_mut().insert(key, full(key));
    }
    frame
}

#[test]
fn gpu_at_a_mesh_cap_no_drawn_chunk_disappears() {
    // S4's second review, J3. Chunks A (0,0,0) and B (1,0,0) side by side: 20 vertices each.
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    let v = view([4.0, 4.0, 4.0], 30.0, 20.0, 30.0);
    // (a) B leaves and N (far from A) arrives at a cap of 44: N (missing, first) takes 24, and
    // A's new mesh (24, a face no longer buried) does not fit: A keeps its old mesh, still drawn.
    // (The same frame changed in place: A's cells stay the same, as streaming keeps them.)
    let moved = |frame: &mut WorldFrame| {
        frame.chunks_mut().remove(&ChunkKey::new(1, 0, 0));
        frame.chunks_mut().insert(ChunkKey::new(0, 3, 0), full(ChunkKey::new(0, 3, 0)));
    };
    for (cap, after) in [(44, [2, 0, 44]), (48, [2, 0, 48])] {
        let mut world = WorldGpu::with_caps(GpuCaps { vertices: cap, ..GpuCaps::default() });
        let mut frame = full_frame(&[[0, 0, 0], [1, 0, 0]]);
        prepare(&gpu, &renderer, &mut world, &frame, &v);
        assert_eq!(world.counts(), [2, 0, 40]);
        moved(&mut frame);
        prepare(&gpu, &renderer, &mut world, &frame, &v);
        // At 44, A and N drawn, A with its old mesh; control, at 48, A meshed again with its
        // sixth face.
        assert_eq!(world.counts(), after, "cap {cap}");
    }
    // (b) A alone (24) at a cap of 30; B arrives. B (missing, first) needs 20 and does not fit;
    // A's new mesh (20: its face against B buried) does, and is made: the loop goes on past B.
    let mut tight = WorldGpu::with_caps(GpuCaps { vertices: 30, ..GpuCaps::default() });
    let mut frame = full_frame(&[[0, 0, 0]]);
    prepare(&gpu, &renderer, &mut tight, &frame, &v);
    assert_eq!(tight.counts(), [1, 0, 24]);
    frame.chunks_mut().insert(ChunkKey::new(1, 0, 0), full(ChunkKey::new(1, 0, 0)));
    prepare(&gpu, &renderer, &mut tight, &frame, &v);
    assert_eq!(tight.counts(), [1, 0, 20], "B left out, A meshed again past it");
}

#[test]
fn gpu_a_neighbour_arriving_buries_faces() {
    // Minor 13: two full chunks side by side are ten faces, five each; the first, meshed alone,
    // had six, and is meshed again when its neighbour arrives.
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    let v = view([4.0, 4.0, 4.0], 30.0, 20.0, 30.0);
    let mut frame = full_frame(&[[0, 0, 0]]);
    let mut world = WorldGpu::default();
    prepare(&gpu, &renderer, &mut world, &frame, &v);
    assert_eq!(world.counts()[2], 6 * 4, "one full chunk: six faces of four vertices");
    frame.chunks_mut().insert(ChunkKey::new(1, 0, 0), full(ChunkKey::new(1, 0, 0)));
    prepare(&gpu, &renderer, &mut world, &frame, &v);
    assert_eq!(world.counts(), [2, 0, 10 * 4], "the face between them is buried on both sides");
    // And when the neighbour goes, the face is drawn again: A is meshed again with six faces, and
    // B's mesh is let go at once (retired stand-ins removed in TASK-S25-64).
    frame.chunks_mut().remove(&ChunkKey::new(1, 0, 0));
    prepare(&gpu, &renderer, &mut world, &frame, &v);
    assert_eq!(world.counts(), [1, 0, 6 * 4], "A's six faces; B is let go at once");
    assert_eq!(world.drawn, vec![(0, ChunkKey::new(0, 0, 0))], "B is not drawn");
}

#[test]
fn gpu_a_world_is_drawn_near_and_far() {
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.array.towers.clear();
    // Low over the hills, looking along them to the horizon.
    let v = view([0.0, 0.0, 2.0], 200.0, 8.0, 6.0);
    let size = [480, 270];
    let draw = |world: Option<&WorldFrame>, bands: bool| {
        let mut v = v.clone();
        v.overlay.bands = bands;
        let frame = Frame {
            scene: &scene,
            view: &v,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world,
            lod: None,
        };
        renderer.render_rgba(&gpu, frame, size).unwrap()
    };
    // With the LOD bands: level 0 (meshes) orange, level 1 blue, level 2 green (ray-marched).
    let banded = hills_frame(&v);
    assert!(!banded.chunks.is_empty() && !banded.bricks.is_empty());
    let pixels = draw(Some(&banded), true);
    let plain = draw(Some(&banded), false);
    std::fs::create_dir_all(concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/gpu-world")).unwrap();
    for (name, p) in [("hills.png", &plain), ("hills-bands.png", &pixels)] {
        let png = cav_render::encode_png(p, size).unwrap();
        std::fs::write(format!("{}/../../target/gpu-world/{name}", env!("CARGO_MANIFEST_DIR")), png).unwrap();
    }
    let count = |pixels: &[u8], rows: std::ops::Range<u32>, test: &dyn Fn([u8; 3]) -> bool| {
        rows.flat_map(|y| (0..size[0]).map(move |x| ((y * size[0] + x) * 4) as usize))
            .filter(|&i| test([pixels[i], pixels[i + 1], pixels[i + 2]]))
            .count()
    };
    let orange = |c: [u8; 3]| {
        let [r, g, b] = c.map(i32::from);
        r > g + 20 && g > b + 40
    };
    let coarser = |c: [u8; 3]| {
        let [r, g, b] = c.map(i32::from);
        b > r + 40 || (g > r + 30 && g > b + 10)
    };
    let (near, far) = (count(&pixels, 200..270, &orange), count(&pixels, 0..200, &coarser));
    let (meshes, bricks, vertices) = {
        let (c, _) = renderer.world_counts();
        (c[0], c[1], c[2])
    };
    eprintln!(
        "near (meshes) {near} px, far (bricks) {far} px; {meshes} meshes of {vertices} vertices, {bricks} bricks"
    );
    assert!(near > 2000, "the near field is drawn by meshes: {near}");
    assert!(far > 500, "the far field is drawn by bricks: {far}");
    // In its own colours, the ground is green near and far.
    let green = |c: [u8; 3]| {
        let [r, g, b] = c.map(i32::from);
        g > r + 30 && g > b + 30
    };
    assert!(count(&plain, 200..270, &green) > 2000 && count(&plain, 0..200, &green) > 500);
    // Control: no world, no green.
    let none = draw(None, false);
    assert_eq!(count(&none, 0..270, &green), 0);
}

#[test]
fn gpu_the_world_near_the_eye_and_at_the_ring_is_drawn() {
    // The owner's question (TASK-S4-26): do the near or far planes, or the culling, take the world
    // away? A full chunk (8 m) between an orthographic camera and its target, close to the eye;
    // one at the near ring's edge, 120 m ahead of a perspective eye; each drawn alone, and one
    // beside the frustum, not drawn (the control: the test can see "not drawn").
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.array.towers.clear();
    let size = [320u32, 240];
    let draw = |v: &ViewSpec, world: Option<&WorldFrame>| {
        let frame = Frame {
            scene: &scene,
            view: v,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world,
            lod: None,
        };
        renderer.render_rgba(&gpu, frame, size).unwrap()
    };
    // The chunk (of `full_frame`'s 8 m grid) holding `p`, and a frame of it alone.
    let chunk_at = |p: Vec3| {
        let k = [p.x, p.y, p.z].map(|v| (v / 8.0).floor() as i64);
        (full_frame(&[k]), Vec3::new(k[0] as f64 + 0.5, k[1] as f64 + 0.5, k[2] as f64 + 0.5) * 8.0)
    };
    // Whether the pixel where `p` lands differs from the empty picture's there.
    let drawn_at = |v: &ViewSpec, frame: &WorldFrame, p: Vec3| {
        let camera = Camera::new(v, f64::from(size[0]) / f64::from(size[1]));
        let [x, y] = camera.pixel(p, size).expect("in front of the camera");
        let (x, y) = (x as u32, y as u32);
        assert!(x < size[0] && y < size[1], "the point is in the picture");
        let i = ((y * size[0] + x) * 4) as usize;
        let (with, without) = (draw(v, Some(frame)), draw(v, None));
        with[i..i + 3] != without[i..i + 3]
    };
    // (a) Orthographic, 100 m from the target: a chunk 90 m along the way to the eye, 10 m from it.
    let mut ortho = view([0.0, 0.0, 0.0], 30.0, 25.0, 100.0);
    ortho.projection = Projection::Orthographic;
    let to_eye = Vec3::from_array(ortho.basis().0);
    let (near_eye, centre) = chunk_at(to_eye * 90.0);
    assert!(drawn_at(&ortho, &near_eye, centre), "a chunk 10 m in front of an orthographic eye is drawn");
    // Behind the eye too (the slab reaches behind: `Camera::new`), within the near ring.
    let (behind, centre_behind) = chunk_at(to_eye * 104.0);
    let mut nearer = ortho.clone();
    nearer.distance = 96.0;
    assert!(drawn_at(&nearer, &behind, centre_behind), "a chunk just behind an orthographic eye is drawn");
    // (b) Perspective, the eye 6 m behind the target: a chunk 120 m ahead, at the ring's edge (16
    // chunks of 8 m from the eye's).
    let persp = view([0.0, 0.0, 0.0], 30.0, 2.0, 6.0);
    let eye = Vec3::from_array(persp.basis().0) * 6.0;
    let (far, centre) = chunk_at(eye - Vec3::from_array(persp.basis().0) * 120.0);
    assert!(drawn_at(&persp, &far, centre), "a chunk 120 m ahead is drawn");
    // (c) Control: a chunk 40 m to the side of the perspective camera is outside its frustum, and
    // the picture is the empty one.
    let side = Vec3::from_array(persp.basis().1) * 40.0;
    let (beside, _) = chunk_at(eye + side);
    assert_eq!(draw(&persp, Some(&beside)), draw(&persp, None), "a chunk outside the frustum is not drawn");
}

#[test]
fn gpu_a_tower_s_lod_view_draws_its_list() {
    // L1's drawing (`docs/slices/S5.md` §7.15): given a LOD view's list (chunks at level 0, bricks
    // above) the renderer draws exactly its entries, none of the camera's clipmap, and an entry not
    // resident (nor on its way) by its nearest resident ancestor, said. Control: drawn by the
    // camera, what is drawn is not the list.
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    let mut v = view([0.0, 0.0, 0.0], 0.0, 90.0, 400.0);
    v.projection = Projection::Orthographic;
    let source = hills_frame(&v);
    let spec_world = {
        let spec = WorldSpec {
            pitch: 0.5,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![MaterialSpec::plain("grass", 1800.0, "#40c040")],
            pieces: vec![PieceSpec {
                label: "hills".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [-120.0, -120.0],
                    hi: [120.0, 120.0],
                    bottom: -3.0,
                    level: -1.0,
                    relief: 1.5,
                    wavelength: 60.0,
                    seed: 3,
                },
            }],
            stream: Default::default(),
            read: Default::default(),
            lod: cav_sim::world::LodSpec { error_px: 32.0, cut_error_px: None },
            base: Default::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        };
        World::new(&spec)
    };
    let grid = source.grid.unwrap();
    let extent = spec_world.extent().unwrap();
    // A list: the world's level-2 bricks, but the one holding the origin opened into its level-1
    // bricks, and one of those into its chunks.
    let (lo, hi) = grid.bricks_of(2, &extent);
    let mut list: Vec<(u8, ChunkKey)> = Vec::new();
    let mut frame = WorldFrame { chunks: Default::default(), bricks: Default::default(), ..source.clone() };
    let add = |level: u8, key: ChunkKey, list: &mut Vec<(u8, ChunkKey)>, frame: &mut WorldFrame| {
        if level == 0 {
            if let Some(chunk) = spec_world.chunk(key).unwrap() {
                frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
                list.push((0, key));
            }
        } else if let Some(brick) = spec_world.brick(level, key) {
            frame.bricks_mut().insert((level, key), Arc::new(brick));
            list.push((level, key));
        }
    };
    for x in lo.x..=hi.x {
        for y in lo.y..=hi.y {
            for z in lo.z..=hi.z {
                let key = ChunkKey::new(x, y, z);
                if key != ChunkKey::new(0, 0, -1) && key != ChunkKey::new(0, 0, 0) {
                    add(2, key, &mut list, &mut frame);
                }
            }
        }
    }
    for z in [-1, 0] {
        for octant in 0..8 {
            let child = ChunkKey::new(octant & 1, (octant >> 1) & 1, 2 * z + (octant >> 2));
            if child == ChunkKey::new(0, 0, -1) {
                for c in 0..8 {
                    add(0, ChunkKey::new(c & 1, (c >> 1) & 1, -2 + (c >> 2)), &mut list, &mut frame);
                }
            } else {
                add(1, child, &mut list, &mut frame);
            }
        }
    }
    list.sort_unstable();
    assert!(list.iter().any(|e| e.0 == 0) && list.iter().any(|e| e.0 == 1) && list.iter().any(|e| e.0 == 2));
    let (pipelines, store) = renderer.world_parts();
    let camera = Camera::new(&v, 480.0 / 270.0);
    let mut world = store.lock().unwrap();
    let drawn = |world: &mut WorldGpu, frame: &WorldFrame, list: Option<&[(u8, ChunkKey)]>| {
        world.prepare_list(&gpu, pipelines, frame, &v, &camera, [480, 270], true, list).expect("a frame");
        let mut d = world.drawn.clone();
        d.sort_unstable();
        d
    };
    assert_eq!(drawn(&mut world, &frame, Some(&list)), list, "the list, no more and no fewer");
    // An entry gone from the resident world and not waiting: its nearest resident ancestor.
    let gone = *list.iter().find(|e| e.0 == 1).unwrap();
    let mut missing = frame.clone();
    missing.bricks_mut().remove(&gone);
    let parent = (2, cav_sim::world::clipmap::ancestor(1, gone.1, 2));
    missing.bricks_mut().insert(parent, Arc::new(spec_world.brick(2, parent.1).unwrap()));
    let d = drawn(&mut world, &missing, Some(&list));
    assert!(d.contains(&parent) && !d.contains(&gone));
    assert!(world.notes.iter().any(|n| n.contains("1 nodes not resident")), "{:?}", world.notes);
    // Control: the camera's own clipmap of the same resident world is not the list.
    assert_ne!(drawn(&mut world, &frame, None), list);
}

/// The world of the seams' test: rolling ground of 16 m chunks (`L1` 32 m smooth surfaces, `L2`
/// 64 m smooth surfaces), wide enough for its path across 25 `L1 <-> L2` swaps.
fn seam_world() -> (World, u64) {
    let spec = WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![MaterialSpec::plain("grass", 1800.0, "#40c040")],
        pieces: vec![PieceSpec {
            label: "hills".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-700.0, -700.0],
                hi: [2300.0, 700.0],
                bottom: -8.0,
                level: -1.0,
                relief: 3.0,
                wavelength: 24.0,
                seed: 5,
            },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 4.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    (World::new(&spec), spec.hash())
}

/// What a coarse brick of the seams' test was made as (`None` when it holds no surface).
type Made = Option<Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>>;

fn seam_partition_keys(v: &ViewSpec) -> (Vec<ChunkKey>, Vec<ChunkKey>) {
    let centre = lod_centre(v);
    let snapped_l1_x = 2 * ((centre.x / 32.0).floor() as i64).div_euclid(2);
    let mut l1 = Vec::new();
    for kx in (snapped_l1_x - 1)..(snapped_l1_x + 4) {
        for ky in -2..2 {
            for kz in -1..1 {
                l1.push(ChunkKey::new(kx, ky, kz));
            }
        }
    }
    // Keep the outer `L2` frustum cone (`D <= 448 m > 15 m / tan(2.5°) = 343.5 m`, `|y| <= 256 m >
    // 192.5 m`) anchored to `(centre.x / 64).round()` so 100 % of the `320 × 180` viewport stays
    // covered by terrain and the far `L2` boundary never jumps across the `x = 64 * j` swap.
    let l2_eye_x = (centre.x / 64.0).round() as i64;
    let l2_lo_x = (snapped_l1_x - 1).div_euclid(2) - 1;
    let l2_hi_x = l2_eye_x + 7;
    let l1_covered = |l2_k: ChunkKey| {
        let x0 = l2_k.x * 2;
        let y0 = l2_k.y * 2;
        ((snapped_l1_x - 1)..(snapped_l1_x + 4)).contains(&x0)
            && ((snapped_l1_x - 1)..(snapped_l1_x + 4)).contains(&(x0 + 1))
            && (-2..2).contains(&y0)
            && (-2..2).contains(&(y0 + 1))
    };
    let mut l2 = Vec::new();
    for kx in l2_lo_x..l2_hi_x {
        let y_rad = if kx - l2_eye_x >= 5 {
            4
        } else if kx - l2_eye_x >= 3 {
            3
        } else {
            2
        };
        for ky in -y_rad..y_rad {
            for kz in -1..1 {
                let key = ChunkKey::new(kx, ky, kz);
                if !l1_covered(key) {
                    l2.push(key);
                }
            }
        }
    }
    (l1, l2)
}

/// Builds a `2:1`-balanced `L1` (`32 m` bricks) + `L2` (`64 m` bricks) smooth-surface partition
/// around `v`'s eye from pre-built `made` surfaces, snapping the `L1 <-> L2` boundary every `64 m`
/// (`x = 64 * j`) at `64 m..128 m` east of the camera (`d_end(L1) = 64 m`).
fn seam_frame(
    world: &World,
    hash: u64,
    v: &ViewSpec,
    made: &std::collections::HashMap<(u8, ChunkKey), Made>,
) -> (WorldFrame, Vec<(u8, ChunkKey)>) {
    let grid = world.grid;
    let extent = world.extent().unwrap();
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: world.colours.clone(),
        ring: 4,
        levels: 3,
        extent: Some(extent),
        world: hash,
        ..WorldFrame::default()
    };
    let (l1_keys, l2_keys) = seam_partition_keys(v);
    let mut list = Vec::with_capacity(l1_keys.len() + l2_keys.len());
    for key in l1_keys {
        if let Some(Some(surface)) = made.get(&(1, key)) {
            frame.surfaces.insert((1, key), Arc::clone(surface));
        } else {
            frame.empty.insert((1, key));
        }
        list.push((1, key));
    }
    for key in l2_keys {
        if let Some(Some(surface)) = made.get(&(2, key)) {
            frame.surfaces.insert((2, key), Arc::clone(surface));
        } else {
            frame.empty.insert((2, key));
        }
        list.push((2, key));
    }
    (frame, list)
}

/// The seams' test camera: its eye at `x` east, 14 m up, looking east 20° down (the `L1 <-> L2`
/// swap band, 64 m to 128 m ahead, in the middle of the picture; the horizon not).
fn seam_view(x: f64, seams: cav_sim::world::clipmap::Seams, style: DrawStyle) -> ViewSpec {
    let (y, p) = (180f64.to_radians(), 20f64.to_radians());
    let dir = Vec3::new(p.cos() * y.cos(), p.cos() * y.sin(), p.sin());
    let eye = Vec3::new(x, 0.3, 14.0);
    let mut v = view((eye - dir * 60.0).to_array(), 180.0, 20.0, 60.0);
    v.style = style;
    v.seams = seams;
    v
}

/// Marks every pixel within 6 of one whose colour differs from its left or upper neighbour in
/// `picture` (`size` pixels).
fn near_changes(picture: &[u8], size: [u32; 2], mask: &mut [bool]) {
    let (w, h) = (i64::from(size[0]), i64::from(size[1]));
    let at = |x: i64, y: i64| {
        let i = 4 * (y * w + x) as usize;
        [picture[i], picture[i + 1], picture[i + 2]]
    };
    for y in 0..h {
        for x in 1..w {
            if at(x, y) != at(x - 1, y) || (y > 0 && at(x, y) != at(x, y - 1)) {
                for dy in -6..=6 {
                    for dx in -6..=6 {
                        let (u, v) = (x + dx, y + dy);
                        if u >= 0 && v >= 0 && u < w && v < h {
                            mask[(v * w + u) as usize] = true;
                        }
                    }
                }
            }
        }
    }
}

/// The mean over `mask` of the channels' absolute difference between two pictures, 0 to 255.
fn masked_difference(a: &[u8], b: &[u8], mask: &[bool]) -> f64 {
    let (mut sum, mut count) = (0.0, 0usize);
    for i in (0..mask.len()).filter(|&i| mask[i]) {
        sum += (0..3).map(|c| f64::from(a[4 * i + c].abs_diff(b[4 * i + c]))).sum::<f64>() / 3.0;
        count += 1;
    }
    if count == 0 { 0.0 } else { sum / count as f64 }
}

#[test]
fn gpu_ring_seams_are_hidden() {
    // SE1 / LT-6 (`docs/research/lod-transitions.md` §4.2, §6): over a path across 25 `L1 <-> L2`
    // swaps (the eye 1 mm before and 1 mm after each `x = 64 * j` transition), the mean frame
    // difference in the seam bands (pixels within 6 of a change of level) with CDLOD per-vertex
    // geomorph (`morph_scale = 64.0`, reaching `m_1 == 1.0` across `[64 m, 128 m]`) is at most half
    // of it with geomorph off (`Seams::Off`); control: mis-calibrating `morph_scale = 256.0` so the
    // morph band starts past the swap edge (`d_start = 179.2 m > 128 m`) leaves the swap pop at
    // least 0.8 of the unmorphed cut.
    use cav_sim::world::clipmap::Seams;
    use cav_sim::world::lod_view::LodFrame;
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    let (world, hash) = seam_world();
    let scene = SceneSpec { world: None, ..SceneSpec::room() };
    let size = [320u32, 180u32];
    let target = cav_render::PaneTarget::new(&gpu, size);
    let steps = 25u32;
    let mut made: std::collections::HashMap<(u8, ChunkKey), Made> = std::collections::HashMap::new();
    {
        let mut l1_set = std::collections::BTreeSet::new();
        let mut l2_set = std::collections::BTreeSet::new();
        for j in 1..=steps {
            let x = 64.0 * f64::from(j);
            for e in [x - 1e-3, x + 1e-3] {
                let (l1, l2) = seam_partition_keys(&seam_view(e, Seams::Dither, DrawStyle::Shaded));
                l1_set.extend(l1);
                l2_set.extend(l2);
            }
        }
        let mut l2_mesh_set = l2_set.clone();
        for &k1 in &l1_set {
            l2_mesh_set.extend(World::adjacent_parent_keys(k1));
        }
        let mut l1_brick_set = std::collections::BTreeSet::new();
        for &k1 in &l1_set {
            for dz in -1..=1i64 {
                for dy in -1..=1i64 {
                    for dx in -1..=1i64 {
                        l1_brick_set.insert(ChunkKey::new(k1.x + dx, k1.y + dy, k1.z + dz));
                    }
                }
            }
        }
        let mut l2_brick_set = std::collections::BTreeSet::new();
        for &k2 in &l2_mesh_set {
            for dz in -1..=1i64 {
                for dy in -1..=1i64 {
                    for dx in -1..=1i64 {
                        l2_brick_set.insert(ChunkKey::new(k2.x + dx, k2.y + dy, k2.z + dz));
                    }
                }
            }
        }

        type BuiltBrick = Option<Arc<cav_core::voxel::coarse::CoarseBrick>>;
        type BuiltParent = Option<(f32, Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>)>;

        let n_threads = cav_sim::read::threads().clamp(1, 6);
        let l1_brick_vec: Vec<ChunkKey> = l1_brick_set.into_iter().collect();
        let l1_b_chunk = l1_brick_vec.len().div_ceil(n_threads).max(1);
        let mut brick_map: std::collections::HashMap<(u8, ChunkKey), BuiltBrick> =
            std::collections::HashMap::with_capacity(l1_brick_vec.len() + l2_brick_set.len());
        let l1_bricks_built: Vec<Vec<(ChunkKey, BuiltBrick)>> = std::thread::scope(|s| {
            let handles: Vec<_> = l1_brick_vec
                .chunks(l1_b_chunk)
                .map(|slice| {
                    let world_ref = &world;
                    s.spawn(move || {
                        slice
                            .iter()
                            .map(|&k| {
                                let mut local = cav_core::voxel::coarse::CoarseCache::new();
                                (k, world_ref.coarse_brick(1, k, &mut local).unwrap())
                            })
                            .collect()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for batch in l1_bricks_built {
            for (k, b) in batch {
                brick_map.insert((1, k), b);
            }
        }

        let l2_brick_vec: Vec<ChunkKey> = l2_brick_set.into_iter().collect();
        let l2_b_chunk = l2_brick_vec.len().div_ceil(n_threads).max(1);
        let l2_bricks_built: Vec<Vec<(ChunkKey, BuiltBrick)>> = std::thread::scope(|s| {
            let brick_map_ref = &brick_map;
            let handles: Vec<_> = l2_brick_vec
                .chunks(l2_b_chunk)
                .map(|slice| {
                    let world_ref = &world;
                    s.spawn(move || {
                        slice
                            .iter()
                            .map(|&k| {
                                let mut local = cav_core::voxel::coarse::CoarseCache::new();
                                for oct in 0..8i64 {
                                    let ck = ChunkKey::new(
                                        2 * k.x + (oct & 1),
                                        2 * k.y + ((oct >> 1) & 1),
                                        2 * k.z + ((oct >> 2) & 1),
                                    );
                                    if let Some(cb) = brick_map_ref.get(&(1, ck)) {
                                        local.insert((1, ck), cb.clone());
                                    }
                                }
                                (k, world_ref.coarse_brick(2, k, &mut local).unwrap())
                            })
                            .collect()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for batch in l2_bricks_built {
            for (k, b) in batch {
                brick_map.insert((2, k), b);
            }
        }

        let l2_mesh_vec: Vec<ChunkKey> = l2_mesh_set.into_iter().collect();
        let l2_m_chunk = l2_mesh_vec.len().div_ceil(n_threads).max(1);
        let l2_meshes_built: Vec<Vec<(ChunkKey, BuiltParent)>> = std::thread::scope(|s| {
            let brick_map_ref = &brick_map;
            let handles: Vec<_> = l2_mesh_vec
                .chunks(l2_m_chunk)
                .map(|slice| {
                    let world_ref = &world;
                    s.spawn(move || {
                        let mut mesher = cav_core::voxel::coarse::mesh::Mesher::default();
                        slice
                            .iter()
                            .map(|&k| {
                                let built = world_ref
                                    .build_unlinked_surface_with(2, k, &mut mesher, &mut |lvl, bk| {
                                        Ok(brick_map_ref.get(&(lvl, bk)).cloned().flatten())
                                    })
                                    .unwrap()
                                    .map(|(pb, sm)| (world_ref.parent_error_cells(1, &pb), Arc::new(sm)));
                                (k, built)
                            })
                            .collect()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut l2_surface_map: std::collections::HashMap<ChunkKey, BuiltParent> =
            std::collections::HashMap::with_capacity(l2_mesh_vec.len());
        for batch in l2_meshes_built {
            for (k, entry) in batch {
                if l2_set.contains(&k) {
                    made.insert((2, k), entry.as_ref().map(|(_, sm)| Arc::clone(sm)));
                }
                l2_surface_map.insert(k, entry);
            }
        }

        let l1_all: Vec<ChunkKey> = l1_set.into_iter().collect();
        let l1_m_chunk = l1_all.len().div_ceil(n_threads).max(1);
        let top_level = cav_sim::world::cut::WorldCut::new(&world)
            .map_or(0, |w| cav_sim::world::cut::CutSource::top_level(&w));
        let l1_meshes_built: Vec<Vec<((u8, ChunkKey), Made)>> = std::thread::scope(|s| {
            let brick_map_ref = &brick_map;
            let l2_map_ref = &l2_surface_map;
            let handles: Vec<_> = l1_all
                .chunks(l1_m_chunk)
                .map(|slice| {
                    let world_ref = &world;
                    s.spawn(move || {
                        let mut mesher = cav_core::voxel::coarse::mesh::Mesher::default();
                        slice
                            .iter()
                            .map(|&key| {
                                let built = world_ref
                                    .build_linked_surface_with(
                                        1,
                                        key,
                                        top_level,
                                        &mut mesher,
                                        &mut |lvl, bk| Ok(brick_map_ref.get(&(lvl, bk)).cloned().flatten()),
                                        &mut |_pl, pk, _m, _fb| Ok(l2_map_ref.get(&pk).cloned().flatten()),
                                    )
                                    .unwrap()
                                    .map(|(_, sm)| Arc::new(sm));
                                ((1u8, key), built)
                            })
                            .collect()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for batch in l1_meshes_built {
            for (k, v) in batch {
                made.insert(k, v);
            }
        }
    }
    let (_, store) = renderer.world_parts();
    let render =
        |v: &ViewSpec, frame: &WorldFrame, list: &[(u8, ChunkKey)], morph_scale: f32, bands: bool| {
            store.lock().unwrap().morph_scale_override = Some(morph_scale);
            let mut v = v.clone();
            v.overlay.bands = bands;
            let lod = LodFrame { list: Some(list.to_vec()), ..LodFrame::default() };
            let f = Frame {
                scene: &scene,
                view: &v,
                highlight: None,
                time: cav_core::time::Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(frame),
                lod: Some(&lod),
            };
            renderer.draw_complete(&gpu, &target, f).unwrap();
            gpu.read_rgba8(target.texture()).unwrap()
        };
    let (mut cut, mut morphed, mut control) = (0.0, 0.0, 0.0);
    let (mut cut_ms, mut morph_ms) = (0.0, 0.0);
    let started = std::time::Instant::now();
    for j in 1..=steps {
        let x = 64.0 * f64::from(j);
        let eyes = [x - 1e-3, x + 1e-3];
        let frames: Vec<(WorldFrame, Vec<(u8, ChunkKey)>)> = eyes
            .iter()
            .map(|&e| seam_frame(&world, hash, &seam_view(e, Seams::Dither, DrawStyle::Shaded), &made))
            .collect();
        // Calibrate the ring test's `morph_scale` so every `L1` vertex in the `[64 m, 128 m]` swap
        // strip reaches `b(v) <= 64 m` (`m_1 == 1.0`), while the mis-calibrated control starts its
        // morph band past `128 m` (`a(v) >= 144 m`, `m_1 == 0.0`).
        let mut max_end = 1.0f32;
        let mut min_end = f32::MAX;
        for f in &frames {
            for (&(lvl, _), surf) in &f.0.surfaces {
                if lvl == 1 {
                    for vert in &surf.vertices {
                        if vert.morph_end_cells > 0.0 {
                            max_end = max_end.max(vert.morph_end_cells);
                            min_end = min_end.min(vert.morph_end_cells);
                        }
                    }
                }
            }
        }
        if min_end == f32::MAX {
            min_end = 1.0;
        }
        let morphed_scale = 64.0 / max_end;
        let control_scale = 256.0 / min_end;
        // The bands: near where the flat, level-tinted picture changes colour, before or after.
        let mut mask = vec![false; (size[0] * size[1]) as usize];
        for (k, &e) in eyes.iter().enumerate() {
            let tinted = render(
                &seam_view(e, Seams::Off, DrawStyle::Flat),
                &frames[k].0,
                &frames[k].1,
                morphed_scale,
                true,
            );
            near_changes(&tinted, size, &mut mask);
        }
        let pair = |seams: Seams, morph_scale: f32, ms: &mut f64| {
            let timed = std::time::Instant::now();
            let a = render(
                &seam_view(eyes[0], seams, DrawStyle::Shaded),
                &frames[0].0,
                &frames[0].1,
                morph_scale,
                false,
            );
            let b = render(
                &seam_view(eyes[1], seams, DrawStyle::Shaded),
                &frames[1].0,
                &frames[1].1,
                morph_scale,
                false,
            );
            *ms += timed.elapsed().as_secs_f64() * 1e3 / 2.0;
            masked_difference(&a, &b, &mask)
        };
        cut += pair(Seams::Off, morphed_scale, &mut cut_ms);
        morphed += pair(Seams::Dither, morphed_scale, &mut morph_ms);
        control += pair(Seams::Dither, control_scale, &mut 0.0);
    }
    store.lock().unwrap().morph_scale_override = None;
    let n = f64::from(steps);
    let (cut, morphed, control) = (cut / n, morphed / n, control / n);
    eprintln!(
        "SE1/LT-6: mean difference in the bands over {steps} L1<->L2 swaps: cut {cut:.3}, morphed {morphed:.3} ({:.3} of cut), \
         control {control:.3} ({:.3} of cut); a frame (render and read back, 320x180): cut {:.1} ms, morphed {:.1} ms; {:.1} s",
        morphed / cut,
        control / cut,
        cut_ms / n,
        morph_ms / n,
        started.elapsed().as_secs_f64()
    );
    assert!(cut > 0.0, "the unmorphed swaps pop at their transitions");
    assert!(morphed <= 0.5 * cut, "morphed {morphed} against cut {cut}");
    assert!(control >= 0.8 * cut, "the control {control} against cut {cut}");
}

#[test]
fn gpu_wl_m1_bitwise_greedy_mesh_six_axis_views() {
    // WL-M1 GPU check (`docs/research/world-lod-and-town.md` §2.3, §6):
    // 1. Render a multi-material L0 world chunk assembly across all 6 axis-aligned orthographic
    //    views (`Top`, `Bottom`, `North`, `South`, `East`, `West`) at 1 sample/pixel and verify
    //    0 differing bytes between:
    //    (a) bitwise `greedy_mesh_chunk` drawn from one `QuadArena` (`vs_quad`),
    //    (b) the cell-by-cell reference `greedy_mesh_by_cells` (`WorldGpu::cell_mesher_reference`),
    //    (c) bitwise `greedy_mesh_chunk` drawn per chunk (`WorldGpu::per_chunk_draw`, `vs_chunk`).
    // 2. Assert every axis view draws substantial non-background world coverage.
    // 3. Deterministic pixel controls: shifting `QuadArena` offsets by 1 quad
    //    (`draw_offsets_off_by_one`) and comparing distinct axis views both fail pixel equality.
    let gpu = gpu();
    let spec = WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![
            MaterialSpec::plain("stone", 2400.0, "#888890"),
            MaterialSpec::plain("brick", 1900.0, "#b85c44"),
            MaterialSpec::plain("turf", 1600.0, "#48a048"),
        ],
        pieces: vec![
            PieceSpec {
                label: "slab".into(),
                material: 0,
                kind: PieceKind::Box { centre: [0.0, 0.0, -1.0], size: [12.0, 12.0, 2.0] },
            },
            PieceSpec {
                label: "house".into(),
                material: 1,
                kind: PieceKind::Box { centre: [1.5, -1.0, 1.5], size: [5.0, 4.0, 3.0] },
            },
            PieceSpec {
                label: "lawn".into(),
                material: 2,
                kind: PieceKind::Box { centre: [-2.5, 2.0, 0.25], size: [4.0, 4.0, 0.5] },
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
    let world = World::new(&spec);
    let mut wframe = WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        ring: 16,
        levels: 1,
        world: 99,
        ..WorldFrame::default()
    };
    for kz in -1..=1 {
        for ky in -2..=2 {
            for kx in -2..=2 {
                let key = ChunkKey::new(kx, ky, kz);
                if let Some(c) = world.chunk(key).unwrap() {
                    wframe
                        .chunks_mut()
                        .insert(key, Arc::new(ChunkCells { key, leaves: c.tree.leaves, palette: c.palette }));
                }
            }
        }
    }

    // Clear the room's floor and towers so `Bottom` and all 4 horizontal views see the world
    // chunks directly without floor-grid occlusion.
    let mut scene = SceneSpec::room();
    scene.floor = None;
    scene.array.towers.clear();

    let size = [320, 240];
    let target = cav_render::PaneTarget::with_samples(&gpu, size, 1);

    let make_renderer = |per_chunk: bool, cell_ref: bool, offset_fault: bool| {
        let r = Renderer::with_samples(&gpu, 1);
        {
            let mut wg = r.world_parts().1.lock().unwrap();
            wg.per_chunk_draw = per_chunk;
            wg.cell_mesher_reference = cell_ref;
            wg.draw_offsets_off_by_one = offset_fault;
            // The per-chunk path has no thin-face widening (`vs_chunk` sees one vertex of a quad), so
            // this comparison of the paths is made with it off in all of them; the widening has its
            // own checks (`a_face_seen_nearly_edge_on_covers_a_pixel_centre_in_every_column`).
            wg.thin_faces_unwidened = true;
        }
        r
    };
    let r_bitwise_quads = make_renderer(false, false, false);
    let r_cell_ref = make_renderer(false, true, false);
    let r_per_chunk = make_renderer(true, false, false);
    let r_fault = make_renderer(false, false, true);
    // The widening of faces seen edge-on, on (the default).
    let r_widened = Renderer::with_samples(&gpu, 1);
    let mut widened_pixels = 0usize;
    let mut overpainted = 0usize;

    let render_on = |r: &Renderer, view: &ViewSpec, wf: Option<&WorldFrame>| -> Vec<u8> {
        let f = Frame {
            scene: &scene,
            view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: wf,
            lod: None,
        };
        r.draw_complete(&gpu, &target, f).unwrap();
        gpu.read_rgba8(target.texture()).unwrap()
    };

    let mut top_picture = Vec::new();
    let mut north_picture = Vec::new();
    let mut offset_fault_diff_views = 0usize;
    for named in [
        NamedView::Top,
        NamedView::Bottom,
        NamedView::North,
        NamedView::South,
        NamedView::East,
        NamedView::West,
    ] {
        let mut v = ViewSpec::framing(&scene, named, Projection::Orthographic, DrawStyle::Shaded);
        v.target = [0.0, 0.0, 0.5];
        v.distance = 18.0;

        let empty_bg = render_on(&r_bitwise_quads, &v, None);
        let got_quads = render_on(&r_bitwise_quads, &v, Some(&wframe));
        let got_cell_ref = render_on(&r_cell_ref, &v, Some(&wframe));
        let got_per_chunk = render_on(&r_per_chunk, &v, Some(&wframe));

        let non_bg = got_quads
            .as_chunks::<4>()
            .0
            .iter()
            .zip(empty_bg.as_chunks::<4>().0.iter())
            .filter(|(px, bg)| px != bg)
            .count();
        assert!(non_bg >= 2_000, "6-axis view {named:?} drew only {non_bg} world pixels");
        assert_eq!(got_quads, got_cell_ref, "6-axis view {named:?}: bitwise mesher != by_cells reference");
        assert_eq!(got_quads, got_per_chunk, "6-axis view {named:?}: vs_quad != per-chunk vs_chunk");

        // The thin-face widening mostly adds pixels where nothing was drawn; a few it paints over a
        // surface farther away than the edge-on wall (the wall's own line), counted at the end.
        let got_widened = render_on(&r_widened, &v, Some(&wframe));
        for ((wide, plain), bg) in got_widened
            .as_chunks::<4>()
            .0
            .iter()
            .zip(got_quads.as_chunks::<4>().0)
            .zip(empty_bg.as_chunks::<4>().0)
        {
            if wide != plain {
                if plain == bg {
                    widened_pixels += 1;
                } else {
                    overpainted += 1;
                }
            }
        }

        // Control 1: `draw_offsets_off_by_one` skips quad 0 (`-X` vertical wall, edge-on in `Top`/
        // `Bottom`) and must fail pixel equality on the horizontal views where `-X` faces show.
        let broken = render_on(&r_fault, &v, Some(&wframe));
        offset_fault_diff_views += usize::from(broken != got_quads);

        if named == NamedView::Top {
            top_picture = got_quads;
        } else if named == NamedView::North {
            north_picture = got_quads;
        }
    }
    assert!(
        offset_fault_diff_views >= 2,
        "offset fault control differed on only {offset_fault_diff_views} of 6 axis views"
    );
    // Control 2: distinct axis views of the asymmetric multi-material scene produce distinct images.
    assert_ne!(top_picture, north_picture, "Top and North views must differ");
    // Control 3: the widening does something on these views (the walls seen exactly edge-on).
    assert!(widened_pixels > 0, "the thin-face widening drew no pixel on the six axis views");
    assert!(
        overpainted * 10 <= widened_pixels,
        "widening painted over {overpainted} drawn pixels against {widened_pixels} filled"
    );
}

/// A drawn depth at or below this fraction of the reference's (reversed-Z, so "below" is "farther
/// away": `z = near / distance`) is a hole: the picture shows a surface at least 1 % farther than
/// the finer reference does, or the sky. A hole opened by a missing wall at the review's distances
/// (6 to 20 m, a quarter-metre step) reveals something at least 1.2 % farther; float noise on a
/// coplanar surface is some 1e-6.
const HOLE_DEPTH_RATIO: f32 = 0.99;

/// How many pixels `drawn` shows farther than `reference` (reversed-Z depths, `0` is the sky), where
/// the reference shows a surface at all. No fill, no enclosure test: a hole that opens to the
/// silhouette, or to the sky, counts as much as one inside a wall.
fn depth_holes(drawn: &[f32], reference: &[f32]) -> usize {
    assert_eq!(drawn.len(), reference.len());
    drawn.iter().zip(reference).filter(|&(&d, &r)| r > 0.0 && d < r * HOLE_DEPTH_RATIO).count()
}

/// How often the colour changes between neighbouring world pixels (those unlike `background`) along
/// pixel row `row` of an RGBA8 picture `width` pixels wide.
fn colour_changes_on_row(picture: &[u8], background: &[u8], width: usize, row: usize) -> usize {
    let px = |x: usize| {
        let i = (row * width + x) * 4;
        (&picture[i..i + 4], &background[i..i + 4])
    };
    (1..width)
        .filter(|&x| {
            let ((a, ba), (b, bb)) = (px(x - 1), px(x));
            a != ba && b != bb && a != b
        })
        .count()
}

/// Sixteen one-material stripes (materials 3 and 4 alternating), each 0.72 m wide on a 0.8 m pitch,
/// making a wall `y in [3.24, 6.36]`, `z in [0.04, 6.36]` in the L2 brick `(0, 0, 0)` (12.8 m,
/// 0.4 m cells, `8^3`-cell sub-blocks of 3.2 m). Each stripe covers two cells of the grid and no
/// cell is reached by two stripes, so no cell's material depends on piece order; the margins keep
/// the cell edges clear of float fuzz in the pieces' bounds.
fn smear_wall_spec() -> WorldSpec {
    let pieces = (0..16_u32)
        .map(|i| {
            let x0 = 0.8 * f64::from(i) + 0.04;
            PieceSpec {
                label: format!("stripe-{i}"),
                material: 3 + (i % 2) as usize,
                kind: PieceKind::Box { centre: [x0 + 0.36, 4.8, 3.2], size: [0.72, 3.12, 6.32] },
            }
        })
        .collect();
    WorldSpec {
        pitch: 0.1,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![
            MaterialSpec::plain("turf", 1600.0, "#40a048"),
            MaterialSpec::plain("asphalt", 2300.0, "#484c54"),
            MaterialSpec::plain("brick", 1900.0, "#c8543c"),
            MaterialSpec::plain("concrete", 2400.0, "#c8ccd0"),
            MaterialSpec::plain("glass", 2500.0, "#3898e8"),
        ],
        pieces,
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 32.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    }
}

#[test]
fn wl_m2_the_hole_counter_sees_what_an_open_sky_fill_hid() {
    // The counter that failed review: sky pixels flood-filled from the top border were excused as
    // "open sky", and a hole needed geometry on all four sides. A seam crack that reaches the
    // silhouette is both. `depth_holes` compares with a finer reference instead, so it counts it.
    // Control: the old counter, kept here, reads zero on the same crack.
    let (w, h) = (40usize, 30usize);
    let reference = vec![0.5f32; w * h];
    let mut cracked = reference.clone();
    for y in 0..h {
        cracked[y * w + 20] = 0.0; // a one-pixel crack from the top border to the bottom
    }
    let legacy = |depth: &[f32]| -> usize {
        let mut open_sky = vec![false; w * h];
        let mut stack: Vec<(usize, usize)> = (0..w).filter(|&x| depth[x] <= 0.0).map(|x| (x, 0)).collect();
        for &(x, y) in &stack {
            open_sky[y * w + x] = true;
        }
        while let Some((x, y)) = stack.pop() {
            for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                if nx < w && ny < h && !open_sky[ny * w + nx] && depth[ny * w + nx] <= 0.0 {
                    open_sky[ny * w + nx] = true;
                    stack.push((nx, ny));
                }
            }
        }
        let mut holes = 0;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                if depth[y * w + x] <= 0.0 && !open_sky[y * w + x] {
                    let l = (0..x).any(|xx| depth[y * w + xx] > 0.0);
                    let r = (x + 1..w).any(|xx| depth[y * w + xx] > 0.0);
                    let u = (0..y).any(|yy| depth[yy * w + x] > 0.0);
                    let d = (y + 1..h).any(|yy| depth[yy * w + x] > 0.0);
                    holes += usize::from(l && r && u && d);
                }
            }
        }
        holes
    };
    assert_eq!(legacy(&cracked), 0, "the old counter was blind to a crack open to the border");
    assert_eq!(depth_holes(&cracked, &reference), h, "the new counter counts every pixel of the crack");

    // A gap that shows a farther surface (not the sky) counts; a nearer one, equal depth and the
    // sky where the reference has none do not.
    let mut farther = reference.clone();
    farther[5 * w + 5] = 0.4; // 20 % farther
    farther[6 * w + 6] = 0.6; // nearer
    farther[7 * w + 7] = 0.5 * 0.995; // within the tolerance
    assert_eq!(depth_holes(&farther, &reference), 1);
    let mut sky_in_reference = reference.clone();
    sky_in_reference[3 * w + 3] = 0.0;
    assert_eq!(
        depth_holes(&sky_in_reference, &sky_in_reference),
        0,
        "sky where the reference is sky is not a hole"
    );
    assert_eq!(depth_holes(&sky_in_reference, &reference), 1, "sky where the reference has a surface is");
}

#[test]
fn wl_m3_the_smear_wall_shows_a_smear_and_the_exact_bricks_do_not() {
    // The scene of the GPU smear control, on the CPU: the exact L2 brick keeps every stripe's
    // material on the wall's front face, the smeared one does not, and so a view of the face
    // (what the GPU test draws) has something to show. The scene it replaces had none.
    let world = World::new(&smear_wall_spec());
    let brick = world.brick(2, ChunkKey::new(0, 0, 0)).expect("the wall's L2 brick");
    let exact = brick.effective_cells().materials();
    let smeared = brick.smeared_subblock_cells().materials();
    let at = |m: &[u8], c: [u32; 3]| m[cav_core::voxel::world::cell_index(c)];
    let (mut front, mut changed) = (0usize, 0usize);
    for z in 0..16 {
        for x in 0..32u32 {
            let stripe = x / 2;
            let want = 3 + (stripe % 2) as u8 + 1; // materials are stored plus one
            assert_eq!(at(&exact, [x, 8, z]), want, "exact cell ({x}, 8, {z}) is its stripe's material");
            front += 1;
            changed += usize::from(at(&smeared, [x, 8, z]) != want);
        }
    }
    assert_eq!(front, 32 * 16);
    assert!(changed * 10 >= front * 4, "smearing changed only {changed} of {front} front cells");
    // Control: the exact cells against themselves change nothing, so the count above is the smear's.
    let none = (0..16u32)
        .flat_map(|z| (0..32u32).map(move |x| [x, 8, z]))
        .filter(|&c| at(&exact, c) != at(&exact, c));
    assert_eq!(none.count(), 0);
}

#[test]
fn gpu_wl_m2_wl_m3_unified_lod_quads_and_exact_coarse_materials() {
    // WL-M2 & WL-M3 GPU exit checks (`docs/research/world-lod-and-town.md` §2.1, §2.2, §6):
    // 1. `WorldPipelines::world_cull_mode()` is `Some(Face::Back)` and `brick_store_bytes() == 0`.
    // 2. Unified L0 + L1 + L2 multi-material world renders identically byte-for-byte across
    //    `vs_quad` (`QuadArena`), `per_chunk_draw` (`vs_chunk` + `cs_cull` indirect draws), and
    //    `cell_mesher_reference` across all 6 axis views; Control A (`cw_negative_faces = true`)
    //    culls `-X, -Y, -Z` walls and fails on `West, South, Bottom` views.
    // 3. Across an `L0 | L1` LOD step where `L1` `(0, 0, 0)` is resident in `frame.bricks` (not
    //    drawn because `L0` children are drawn), same-level-drawn neighbour culling produces `0`
    //    interior depth holes, whereas Control B (`cull_against_undrawn_resident = true`) leaks
    //    interior T-junction depth holes (`> 0`).
    // 4. Multi-material L2 coarse bricks render with `0` smeared pixels vs exact per-cell
    //    reference, whereas Control C (`smear_coarse_subblock_materials = true`) smears `>= 15%`
    //    of coarse multi-material pixels.
    let gpu = gpu();
    let base_renderer = Renderer::with_samples(&gpu, 1);
    // As in the 6-axis test: the per-chunk reference path has no thin-face widening.
    base_renderer.world_parts().1.lock().unwrap().thin_faces_unwidened = true;
    assert_eq!(base_renderer.world_parts().0.world_cull_mode(), Some(wgpu::Face::Back));
    assert_eq!(base_renderer.world_parts().1.lock().unwrap().brick_store_bytes(), 0);

    // Part A: 6-axis multi-LOD (`L0 + L1 + L2`) parity + `cw_negative_faces` control.
    let mut pieces = vec![
        PieceSpec {
            label: "ground".into(),
            material: 0,
            kind: PieceKind::Box { centre: [0.0, 0.0, -2.0], size: [28.0, 28.0, 4.0] },
        },
        PieceSpec {
            label: "road".into(),
            material: 1,
            kind: PieceKind::Box { centre: [0.0, 0.0, 0.15], size: [28.0, 5.6, 0.3] },
        },
        PieceSpec {
            label: "hall".into(),
            material: 2,
            kind: PieceKind::Box { centre: [-4.0, 7.2, 4.4], size: [9.6, 7.2, 8.8] },
        },
    ];
    for z in [1.2, 4.0, 6.8] {
        pieces.push(PieceSpec {
            label: format!("band-{z}"),
            material: 3,
            kind: PieceKind::Box { centre: [-4.0, 7.2, z], size: [9.8, 7.4, 0.6] },
        });
    }
    for x in [-7.0, -4.0, -1.0] {
        for z in [2.4, 5.2] {
            pieces.push(PieceSpec {
                label: format!("win-{x}-{z}"),
                material: 4,
                kind: PieceKind::Box { centre: [x, 7.2, z], size: [1.6, 7.5, 1.2] },
            });
        }
    }
    let spec = WorldSpec {
        pitch: 0.1,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![
            MaterialSpec::plain("turf", 1600.0, "#40a048"),
            MaterialSpec::plain("asphalt", 2300.0, "#484c54"),
            MaterialSpec::plain("brick", 1900.0, "#c8543c"),
            MaterialSpec::plain("concrete", 2400.0, "#c8ccd0"),
            MaterialSpec::plain("glass", 2500.0, "#3898e8"),
        ],
        pieces,
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 32.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let world = World::new(&spec);
    let mut mixed_lod_frame = WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        ring: 2,
        levels: 3,
        world: 401,
        ..WorldFrame::default()
    };
    for level in levels(&world.grid, Vec3::ZERO, 2, 3) {
        let ext = world.extent().unwrap();
        for key in level.keys(world.grid.bricks_of(level.level, &ext)) {
            if level.level == 0 {
                if let Some(c) = world.chunk(key).unwrap() {
                    mixed_lod_frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&c)));
                }
            } else if let Some(b) = world.brick(level.level, key) {
                mixed_lod_frame.bricks_mut().insert((level.level, key), Arc::new(b));
            }
        }
    }
    assert!(!mixed_lod_frame.chunks.is_empty() && !mixed_lod_frame.bricks.is_empty());

    let mut scene = SceneSpec::room();
    scene.floor = None;
    scene.room = None;
    scene.array.towers.clear();
    let size = [320, 240];
    let target = cav_render::PaneTarget::with_samples(&gpu, size, 1);
    let draw_rgba = |r: &Renderer, v: &ViewSpec, wf: Option<&WorldFrame>| -> Vec<u8> {
        let f = Frame {
            scene: &scene,
            view: v,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: wf,
            lod: None,
        };
        r.draw_complete(&gpu, &target, f).unwrap();
        gpu.read_rgba8(target.texture()).unwrap()
    };

    let r_per_chunk = Renderer::with_samples(&gpu, 1);
    r_per_chunk.world_parts().1.lock().unwrap().per_chunk_draw = true;
    r_per_chunk.world_parts().1.lock().unwrap().thin_faces_unwidened = true;
    let r_cell_ref = Renderer::with_samples(&gpu, 1);
    r_cell_ref.world_parts().1.lock().unwrap().cell_mesher_reference = true;
    r_cell_ref.world_parts().1.lock().unwrap().thin_faces_unwidened = true;
    let r_cw_fault = Renderer::with_samples(&gpu, 1);
    r_cw_fault.world_parts().1.lock().unwrap().cw_negative_faces = true;
    r_cw_fault.world_parts().1.lock().unwrap().thin_faces_unwidened = true;

    for named in [
        NamedView::Top,
        NamedView::Bottom,
        NamedView::North,
        NamedView::South,
        NamedView::East,
        NamedView::West,
    ] {
        let mut v = ViewSpec::framing(&scene, named, Projection::Orthographic, DrawStyle::Shaded);
        v.target = [0.0, 0.0, 2.0];
        v.distance = 36.0;
        v.seams = cav_sim::world::clipmap::Seams::Off;
        let bg = draw_rgba(&base_renderer, &v, None);
        let got_quads = draw_rgba(&base_renderer, &v, Some(&mixed_lod_frame));
        let got_per_chunk = draw_rgba(&r_per_chunk, &v, Some(&mixed_lod_frame));
        let got_cell_ref = draw_rgba(&r_cell_ref, &v, Some(&mixed_lod_frame));
        let got_cw = draw_rgba(&r_cw_fault, &v, Some(&mixed_lod_frame));

        let world_px = got_quads
            .as_chunks::<4>()
            .0
            .iter()
            .zip(bg.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(world_px >= 1_500, "{named:?} drew only {world_px} multi-LOD pixels");
        assert_eq!(got_quads, got_per_chunk, "{named:?}: vs_quad != per_chunk_draw across L0..L2");
        assert_eq!(got_quads, got_cell_ref, "{named:?}: bitwise mesher != cell_mesher_reference");
        if matches!(named, NamedView::West | NamedView::South | NamedView::Bottom) {
            let cw_px = got_cw
                .as_chunks::<4>()
                .0
                .iter()
                .zip(bg.as_chunks::<4>().0.iter())
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                cw_px * 2 < world_px,
                "WL-M2 control A ({named:?}): CW negative faces were not culled ({cw_px} vs {world_px})"
            );
        }
    }

    // Part B: Watertight same-level-drawn neighbour culling vs resident-undrawn LOD step control.
    let mut step_pieces = Vec::new();
    for s in -32..32i32 {
        let y0 = f64::from(s) * 0.5;
        let h_even = 2.5 + 0.25 * f64::from(s.rem_euclid(5));
        step_pieces.push(PieceSpec {
            label: format!("r0-{s}"),
            material: 0,
            kind: PieceKind::Box { centre: [0.0, y0 + 0.125, 0.5 * h_even], size: [32.0, 0.25, h_even] },
        });
        step_pieces.push(PieceSpec {
            label: format!("r1-{s}"),
            material: 0,
            kind: PieceKind::Box {
                centre: [0.0, y0 + 0.375, 0.5 * (h_even - 0.25)],
                size: [32.0, 0.25, h_even - 0.25],
            },
        });
    }
    let step_spec = WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![MaterialSpec::plain("stone", 2400.0, "#889098")],
        pieces: step_pieces,
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec { error_px: 32.0, cut_error_px: None },
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let step_world = World::new(&step_spec);
    let mut step_frame = WorldFrame {
        grid: Some(step_world.grid),
        colours: step_world.colours.clone(),
        ring: 1,
        levels: 2,
        world: 402,
        ..WorldFrame::default()
    };
    // Populate L0 around `x >= 0` (`kx in 0..=1, ky in -1..=0`) and L1 everywhere INCLUDING the
    // resident-but-undrawn `L1` `(0, 0, 0)` and `(0, -1, 0)` bricks!
    for ky in -2..=1 {
        for kx in -2..=1 {
            let key = ChunkKey::new(kx, ky, 0);
            if let Some(c) = step_world.chunk(key).unwrap() {
                step_frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&c)));
            }
            if let Some(b) = step_world.brick(1, key) {
                step_frame.bricks_mut().insert((1, key), Arc::new(b));
            }
        }
    }
    let mut step_view_across = view([0.0, 0.0, 2.8], 0.0, 6.0, 6.0);
    step_view_across.seams = cav_sim::world::clipmap::Seams::Off;
    // Also test a camera with `eye.x == 0.0` coplanar with the `x = 0.0` `L1 | L0` seam plane!
    let mut step_view_coplanar = view([0.0, -5.0, 2.2], 90.0, 18.0, 6.0);
    step_view_coplanar.seams = cav_sim::world::clipmap::Seams::Off;
    // Draw explicit LOD step list (`x < 0` at L1, `x >= 0` at L0) while `L1` `(0, y, 0)` remains
    // resident in `step_frame.bricks`!
    let step_list = vec![
        (1u8, ChunkKey::new(-1, -1, 0)),
        (1u8, ChunkKey::new(-1, 0, 0)),
        (0u8, ChunkKey::new(0, -2, 0)),
        (0u8, ChunkKey::new(0, -1, 0)),
        (0u8, ChunkKey::new(0, 0, 0)),
        (0u8, ChunkKey::new(0, 1, 0)),
        (0u8, ChunkKey::new(1, -2, 0)),
        (0u8, ChunkKey::new(1, -1, 0)),
        (0u8, ChunkKey::new(1, 0, 0)),
        (0u8, ChunkKey::new(1, 1, 0)),
    ];
    let lod_override = cav_sim::world::lod_view::LodFrame { list: Some(step_list), ..Default::default() };
    // The reference: the same area drawn wholly at L0 (every L0 chunk of `step_frame`, no LOD
    // step), same views. L1 is a conservative superset of the L0 cells it replaces, so its
    // first-hit depth along any pixel's ray is never farther than the reference's: a pixel drawn
    // farther (or as sky) is a hole, and nothing is excused (`depth_holes`).
    let reference_list = {
        let mut list = Vec::new();
        for ky in -2..=1 {
            for kx in -2..=1 {
                list.push((0u8, ChunkKey::new(kx, ky, 0)));
            }
        }
        cav_sim::world::lod_view::LodFrame { list: Some(list), ..Default::default() }
    };
    let draw_depth =
        |v: &ViewSpec, lod: &cav_sim::world::lod_view::LodFrame, cull_undrawn: bool| -> Vec<f32> {
            let r = Renderer::with_samples(&gpu, 1);
            r.world_parts().1.lock().unwrap().cull_against_undrawn_resident = cull_undrawn;
            let f = Frame {
                scene: &scene,
                view: v,
                highlight: None,
                time: cav_core::time::Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&step_frame),
                lod: Some(lod),
            };
            r.draw_complete(&gpu, &target, f).unwrap();
            r.resolve_depth(&gpu, &target);
            gpu.read_r32float(target.resolved_depth()).unwrap()
        };
    let count_holes = |v: &ViewSpec, cull_undrawn: bool| -> usize {
        let reference = draw_depth(v, &reference_list, false);
        let covered = reference.iter().filter(|&&d| d > 0.0).count();
        assert!(covered >= 8_000, "the L0 reference covers only {covered} pixels: the view misses the step");
        depth_holes(&draw_depth(v, &lod_override, cull_undrawn), &reference)
    };
    assert_eq!(
        count_holes(&step_view_across, false),
        0,
        "watertight LOD step (across seam) drew pixels farther than the L0 reference (holes)"
    );
    assert_eq!(
        count_holes(&step_view_coplanar, false),
        0,
        "watertight LOD step (eye.x == 0 coplanar with seam) drew pixels farther than the L0 reference (holes)"
    );
    // Control B (mutant: faces culled against a resident-but-undrawn neighbour). The L1 brick
    // `(-1, y, 0)` is taller than the L0 ridge beside it, so its `+X` step wall is real surface;
    // `cull_against_undrawn_resident` culls it against the undrawn L1 `(0, y, 0)`, leaving a gap
    // that shows the interior or the sky. The reference counts it (a gap reveals a farther or
    // empty pixel), and no flood fill or enclosure test excuses it.
    let control_holes = count_holes(&step_view_across, true);
    assert!(
        control_holes > 0,
        "WL-M2 control B (cull_against_undrawn_resident) opened no hole against the L0 reference"
    );

    // Part C: WL-M3 on the GPU. A wall of alternating one-material stripes, each two L2 cells
    // (0.8 m) wide, so every `8^3`-cell sub-block (3.2 m) holds both materials in equal parts:
    // the exact per-cell bricks draw the stripes (colour changes along a row), and smearing each
    // sub-block to its commonest material (control C) draws one colour. Written before measuring:
    // exact image >= 12 colour changes on the row (16 stripes), smeared image <= 2, and >= 30 %
    // of the wall's pixels differ (half the stripes change material). The earlier scene (a hall
    // whose bands and windows are narrower than an L2 cell, so the first-listed hall takes every
    // mixed cell) showed no smear at all: `smear_wall_cpu_twin_*` guards the scene itself.
    let wall_world = World::new(&smear_wall_spec());
    let mut l2_only_frame = WorldFrame {
        grid: Some(wall_world.grid),
        colours: wall_world.colours.clone(),
        ring: 4,
        levels: 3,
        world: 403,
        ..WorldFrame::default()
    };
    let wall_key = ChunkKey::new(0, 0, 0);
    let wall_brick = wall_world.brick(2, wall_key).expect("the wall's L2 brick");
    l2_only_frame.bricks_mut().insert((2, wall_key), Arc::new(wall_brick));
    let l2_lod =
        cav_sim::world::lod_view::LodFrame { list: Some(vec![(2u8, wall_key)]), ..Default::default() };
    let mut facade_view =
        ViewSpec::framing(&scene, NamedView::South, Projection::Orthographic, DrawStyle::Flat);
    facade_view.target = [6.4, 4.8, 3.2];
    facade_view.distance = 24.0;
    facade_view.seams = cav_sim::world::clipmap::Seams::Off;
    let render_l2 = |smear: bool, wf: Option<&WorldFrame>| -> Vec<u8> {
        let r = Renderer::with_samples(&gpu, 1);
        r.world_parts().1.lock().unwrap().smear_coarse_subblock_materials = smear;
        let f = Frame {
            scene: &scene,
            view: &facade_view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: wf,
            lod: Some(&l2_lod),
        };
        r.draw_complete(&gpu, &target, f).unwrap();
        gpu.read_rgba8(target.texture()).unwrap()
    };
    let l2_bg = render_l2(false, None);
    let l2_exact = render_l2(false, Some(&l2_only_frame));
    let l2_smeared = render_l2(true, Some(&l2_only_frame));
    let mut world_pixels = 0usize;
    let mut smeared_pixels = 0usize;
    for ((px_exact, px_smear), px_bg) in l2_exact
        .as_chunks::<4>()
        .0
        .iter()
        .zip(l2_smeared.as_chunks::<4>().0.iter())
        .zip(l2_bg.as_chunks::<4>().0.iter())
    {
        if px_exact != px_bg {
            world_pixels += 1;
            if px_smear != px_exact {
                smeared_pixels += 1;
            }
        }
    }
    assert!(world_pixels >= 2_000, "L2 wall view drew only {world_pixels} pixels");
    let row = size[1] as usize / 2;
    let changes_exact = colour_changes_on_row(&l2_exact, &l2_bg, size[0] as usize, row);
    let changes_smeared = colour_changes_on_row(&l2_smeared, &l2_bg, size[0] as usize, row);
    assert!(
        changes_exact >= 12,
        "WL-M3: exact L2 bricks show only {changes_exact} stripe edges on the middle row (16 stripes)"
    );
    assert!(
        changes_smeared <= 2,
        "WL-M3 control C: smeared L2 bricks still show {changes_smeared} stripe edges; the smear flag does not reach the coarse quads"
    );
    let gpu_smear_ratio = smeared_pixels as f64 / world_pixels as f64;
    assert!(
        gpu_smear_ratio >= 0.3,
        "WL-M3 GPU control C smeared only {:.1}% ({smeared_pixels}/{world_pixels})",
        gpu_smear_ratio * 100.0
    );
}

cav_validate::case! {
    test: validation_gpu_lt10_rendered_switch,
    name: "render.gpu_lt10_rendered_switch",
    subsystem: "render",
    slice: "S25",
    reference: Exact,
    against: "LT-10 (ii) interior pixels differing by > 2/255 farther than 1 px from silhouette or depth edges across an L2<->L1 SurfaceArena switch at d* (epsilon = 1 px)",
    unit: Count,
    tolerance: 0.0,
    measure: {
        use cav_core::voxel::coarse::CoarseCache;
        use cav_core::voxel::coarse::mesh::Mesher;

        let gpu = Gpu::new().expect("a GPU");
        let renderer = Renderer::with_samples(&gpu, 1);
        renderer.set_surface_min_level(1);
        let size = [1280u32, 720];
        let target = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        let world_spec = WorldSpec {
            pitch: 0.25,
            supersample: 1,
            origin: [0.0; 3],
            hills_frame: [0.0; 2],
            materials: vec![MaterialSpec::plain("stone", 2400.0, "#889098")],
            pieces: vec![
                PieceSpec {
                    label: "hills".into(),
                    material: 0,
                    kind: PieceKind::Terrain {
                        lo: [-32.0, -32.0],
                        hi: [32.0, 32.0],
                        bottom: -4.0,
                        level: 0.5,
                        relief: 1.5,
                        wavelength: 20.0,
                        seed: 3,
                    },
                },
            ],
            stream: Default::default(),
            read: Default::default(),
            lod: cav_sim::world::LodSpec { error_px: 4.0, cut_error_px: Some(1.0) },
            base: Default::default(),
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        };
        let scene = SceneSpec {
            name: "lt10-validate".into(),
            world: Some(world_spec.clone()),
            ..cav_sim::dev::world_box()
        };
        let world = World::new(&world_spec);
        let mut cache = CoarseCache::new();
        let mut parents = std::collections::BTreeMap::new();
        let mut mesher = Mesher::new();

        let parent_key = ChunkKey::new(0, 0, 0);
        let (p_brick, p_mesh) = world
            .coarse_surface_linked_cached(2, parent_key, &mut cache, &mut parents, &mut mesher)
            .unwrap()
            .expect("parent surface");
        let mut frame = WorldFrame {
            grid: Some(world.grid),
            colours: world.colours.clone(),
            ring: 1,
            levels: 3,
            extent: world.extent(),
            world: 910,
            ..WorldFrame::default()
        };
        frame.surfaces.insert((2, parent_key), std::sync::Arc::new(p_mesh));
        let mut children_list = Vec::new();
        for o in 0..8i64 {
            let ck = ChunkKey::new(o & 1, (o >> 1) & 1, (o >> 2) & 1);
            if let Some((_, cm)) =
                world.coarse_surface_linked_cached(1, ck, &mut cache, &mut parents, &mut mesher).unwrap()
            {
                frame.surfaces.insert((1, ck), std::sync::Arc::new(cm));
                children_list.push((1u8, ck));
            }
        }
        let parent_list = vec![(2u8, parent_key)];
        let p_err_m = f64::from(p_brick.error.total()).max(world.grid.pitch);
        let cut_view = cav_sim::world::cut::View::perspective(
            &world.grid,
            cav_core::Vec3::ZERO,
            1080.0,
            cav_sim::FOV_Y_DEGREES,
            16.0 / 9.0,
            1.0,
        );
        let (kappa, s) = match cut_view.projection {
            cav_sim::world::cut::Projection::Perspective { focal_16, kappa_milli } => {
                (kappa_milli as f64 / 1000.0, focal_16 as f64 / 16.0)
            }
            _ => unreachable!(),
        };
        let d_star = kappa * p_err_m * s;
        let box_center = world.grid.brick_box(2, parent_key).centre();
        let eye = box_center + cav_core::Vec3::new(0.7, -0.6, 0.4).normalised() * d_star;
        let mut v = view(box_center.to_array(), 0.0, 0.0, d_star);
        let to_eye = (eye - box_center).normalised();
        v.yaw = to_eye.y.atan2(to_eye.x).to_degrees();
        v.pitch = to_eye.z.clamp(-1.0, 1.0).asin().to_degrees();
        v.distance = (eye - box_center).length();

        let draw_list = |list: Vec<(u8, ChunkKey)>| -> (Vec<u8>, Vec<f32>) {
            let lod = cav_sim::world::lod_view::LodFrame { list: Some(list), ..Default::default() };
            let f = Frame {
                scene: &scene,
                view: &v,
                highlight: None,
                time: cav_core::time::Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&frame),
                lod: Some(&lod),
            };
            renderer.draw_complete(&gpu, &target, f).unwrap();
            renderer.resolve_depth(&gpu, &target);
            (gpu.read_rgba8(target.texture()).unwrap(), gpu.read_r32float(target.resolved_depth()).unwrap())
        };

        let (rgba_a, depth_a) = draw_list(parent_list);
        let (rgba_b, depth_b) = draw_list(children_list);
        let is_edge = |depth: &[f32], x: u32, y: u32| -> bool {
            let d = depth[(y * size[0] + x) as usize];
            (-1i32..=1).any(|dy| {
                (-1i32..=1).any(|dx| {
                    let nx = (x as i32 + dx).clamp(0, size[0] as i32 - 1) as u32;
                    let ny = (y as i32 + dy).clamp(0, size[1] as i32 - 1) as u32;
                    let nd = depth[(ny * size[0] + nx) as usize];
                    (d == 0.0) != (nd == 0.0) || (d - nd).abs() > 0.08 * d.max(nd)
                })
            })
        };
        let mut interior = 0usize;
        for y in 1..size[1] - 1 {
            for x in 1..size[0] - 1 {
                let b = ((y * size[0] + x) as usize) * 4;
                let delta = (0..3).map(|c| rgba_a[b + c].abs_diff(rgba_b[b + c])).max().unwrap_or(0);
                if delta <= 2 {
                    continue;
                }
                let near_edge = (-1i32..=1).any(|dy| {
                    (-1i32..=1).any(|dx| {
                        let nx = (x as i32 + dx) as u32;
                        let ny = (y as i32 + dy) as u32;
                        is_edge(&depth_a, nx, ny) || is_edge(&depth_b, nx, ny)
                    })
                });
                if !near_edge {
                    interior += 1;
                }
            }
        }
        cav_validate::Measured::Error(interior as f64)
    },
}

fn filled_slab_chunk(key: ChunkKey, max_z: u32, mat: u8) -> Arc<ChunkCells> {
    let mut leaves = Vec::new();
    for z in 0..max_z {
        for y in 0..32 {
            for x in 0..32 {
                if (x + y + z) % 2 == 0 {
                    let morton = cav_core::voxel::morton::encode([x, y, z]);
                    leaves.push(cav_core::voxel::Leaf { key: morton, level: 0, count: 1, material: mat });
                }
            }
        }
    }
    leaves.sort_by_key(|l| l.key);
    Arc::new(ChunkCells { key, leaves, palette: vec![mat] })
}

fn solid_slab_chunk(
    key: ChunkKey,
    x_range: std::ops::Range<u32>,
    y_range: std::ops::Range<u32>,
    z_range: std::ops::Range<u32>,
    mat: u8,
) -> Arc<ChunkCells> {
    let mut leaves = Vec::new();
    for z in z_range {
        for y in y_range.clone() {
            for x in x_range.clone() {
                let morton = cav_core::voxel::morton::encode([x, y, z]);
                leaves.push(cav_core::voxel::Leaf { key: morton, level: 0, count: 1, material: mat });
            }
        }
    }
    leaves.sort_by_key(|l| l.key);
    Arc::new(ChunkCells { key, leaves, palette: vec![mat] })
}

fn make_world_frame<'a>(scene: &'a SceneSpec, view: &'a ViewSpec, world: &'a WorldFrame) -> Frame<'a> {
    Frame {
        scene,
        view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(world),
        lod: None,
    }
}

fn make_world_frame_lod<'a>(
    scene: &'a SceneSpec,
    view: &'a ViewSpec,
    world: &'a WorldFrame,
    lod: &'a cav_sim::world::lod_view::LodFrame,
) -> Frame<'a> {
    Frame { lod: Some(lod), ..make_world_frame(scene, view, world) }
}

fn read_hiz_mip_r32float(
    gpu: &Gpu,
    texture: &wgpu::Texture,
    size: [u32; 2],
    mip: u32,
) -> ([u32; 2], Vec<f32>) {
    let mip_size = cav_render::world::hiz_mip_size(size, mip);
    let [mw, mh] = mip_size;
    let unpadded = mw * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hiz mip readback"),
        size: u64::from(padded) * u64::from(mh),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: mip,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(mh),
            },
        },
        wgpu::Extent3d { width: mw, height: mh, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);
    let raw = gpu.read_buffer(&staging).expect("map hiz staging");
    let mut out = Vec::with_capacity((mw * mh) as usize);
    for y in 0..mh as usize {
        let row = &raw[y * padded as usize..y * padded as usize + unpadded as usize];
        for px in row.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*px));
        }
    }
    (mip_size, out)
}

#[test]
fn gpu_wl_o1_cluster_compaction_cuts_vs_quad_vertices() {
    use cav_core::voxel::coarse::CoarseCache;
    use cav_core::voxel::coarse::mesh::Mesher;

    let gpu = gpu();
    let renderer = Renderer::with_samples(&gpu, 1);
    renderer.set_surface_min_level(1);
    let size = [640u32, 360];
    let target = cav_render::PaneTarget::with_samples(&gpu, size, 1);
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.floor = None;
    scene.array.towers.clear();

    // Camera at (4, 0, 4) looking +Y (`yaw = 270`, `pitch = 0`) so chunks/surfaces at `cy >= 1` are
    // in front while the `96` L0 chunks and `40` L1 surfaces at `cy <= -2` are strictly behind.
    let v = view([4.0, 20.0, 4.0], 270.0, 0.0, 20.0);
    let world_spec = WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![MaterialSpec::plain("stone", 2400.0, "#889098")],
        pieces: vec![PieceSpec {
            label: "slab".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-256.0, -256.0],
                hi: [256.0, 256.0],
                bottom: -8.0,
                level: 4.0,
                relief: 0.5,
                wavelength: 24.0,
                seed: 7,
            },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: cav_sim::world::LodSpec::default(),
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let sim_world = World::new(&world_spec);
    let mut cache = CoarseCache::new();
    let mut parents = std::collections::BTreeMap::new();
    let mut mesher = Mesher::new();

    let mut frame = WorldFrame {
        grid: Some(sim_world.grid),
        colours: vec![[180, 120, 70]],
        ring: 32,
        levels: 2,
        world: 5101,
        ..WorldFrame::default()
    };
    let mut list: Vec<(u8, ChunkKey)> = Vec::new();
    // 4 visible L0 chunks (`cy = 1..=2`, `cx = 0..=1`) + 96 culled L0 chunks behind (`cy = -13..=-2`).
    for cx in 0..=1i64 {
        for cy in 1..=2i64 {
            let key = ChunkKey::new(cx, cy, 0);
            frame.chunks_mut().insert(key, filled_slab_chunk(key, 4, 0));
            list.push((0, key));
        }
    }
    for cx in -3..=4i64 {
        for cy in -13..=-2i64 {
            let key = ChunkKey::new(cx, cy, 0);
            frame.chunks_mut().insert(key, filled_slab_chunk(key, 4, 0));
            list.push((0, key));
        }
    }
    // 4 visible L1 SurfaceArena bricks (`cy = 2..=3`, `cx = 0..=1`) + 40 culled L1 surfaces behind.
    let mut insert_surface = |cx: i64, cy: i64| {
        let key = ChunkKey::new(cx, cy, 0);
        let (_, mesh) = sim_world
            .coarse_surface_linked_cached(1, key, &mut cache, &mut parents, &mut mesher)
            .unwrap()
            .expect("surface mesh");
        frame.surfaces.insert((1, key), Arc::new(mesh));
        list.push((1, key));
    };
    for cx in 0..=1i64 {
        for cy in 2..=3i64 {
            insert_surface(cx, cy);
        }
    }
    for cx in -2..=1i64 {
        for cy in -11..=-2i64 {
            insert_surface(cx, cy);
        }
    }

    let lod = cav_sim::world::lod_view::LodFrame { list: Some(list), ..Default::default() };
    let render_frame = Frame {
        scene: &scene,
        view: &v,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(&frame),
        lod: Some(&lod),
    };
    // Execute the full GPU cull + compact + indirect RenderPass draw end-to-end.
    renderer.draw_complete(&gpu, &target, render_frame).unwrap();
    let rgba = gpu.read_rgba8(target.texture()).unwrap();
    let first_px = [rgba[0], rgba[1], rgba[2], rgba[3]];
    assert!(
        rgba.as_chunks::<4>().0.iter().any(|&px| px != first_px),
        "WL-O1: indirect RenderPass must rasterise visible clusters onto the target"
    );

    let camera = Camera::new(&v, f64::from(size[0]) / f64::from(size[1]));
    let (pipelines, store) = renderer.world_parts();
    let mut world = store.lock().unwrap();
    let draw = world
        .prepare_list(&gpu, pipelines, &frame, &v, &camera, size, true, lod.list.as_deref())
        .expect("draw");
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    world.cull(pipelines, &mut encoder, &draw, None);
    gpu.queue.submit([encoder.finish()]);

    let ci_bytes = gpu.read_buffer(world.compact_indirect_buffer().expect("compact_indirect")).unwrap();
    let ci_words: &[u32] = bytemuck::cast_slice(&ci_bytes);
    let vs_quad_verts = ci_words[1] * 256;
    let n_chunk_clusters = ci_words[19];
    let vs_surf_verts = ci_words[10];
    let n_surf_clusters = ci_words[21];
    let frustum_vis_slots = ci_words[24];
    assert!(vs_quad_verts > 0 && vs_surf_verts > 0, "expected both QuadArena and SurfaceArena clusters");
    assert_eq!(ci_words[0], 384, "WL-O1: indexed 64-quad cluster draw must pull 384 indices per cluster");
    assert_eq!(
        vs_quad_verts,
        256 * n_chunk_clusters,
        "WL-O1: vs_quad verts must equal 256 * visible_quad_clusters"
    );
    assert_eq!(
        vs_surf_verts,
        192 * n_surf_clusters,
        "WL-O1: vs_surface verts must equal 192 * visible_surface_clusters"
    );
    assert!(frustum_vis_slots <= 8, "expected <= 8 frustum-visible slots, got {frustum_vis_slots}");

    let (ind_buf, _) = world.indirect(&draw);
    let ind_words: Vec<u32> = bytemuck::cast_slice(&gpu.read_buffer(ind_buf.unwrap()).unwrap()).to_vec();
    drop(world);
    let mut full_quad_verts = 0u32;
    let mut full_surf_verts = 0u32;
    let mut culled_slots = 0u32;
    let total_draws = renderer.world_drawn().len();
    assert_eq!(total_draws, 104, "expected 100 L0 chunks + 4 L1 surfaces, got {total_draws}");
    for i in 0..total_draws {
        let index_count = ind_words[i * 5];
        let inst_count = ind_words[i * 5 + 1];
        if i < 100 {
            full_quad_verts += index_count;
        } else {
            full_surf_verts += index_count;
        }
        if inst_count == 0 {
            culled_slots += 1;
        }
    }
    assert!(culled_slots >= 90, "expected >= 90 culled chunks, got {culled_slots}");
    assert!(
        full_quad_verts >= vs_quad_verts * 10,
        "WL-O1: expected >= 10x vs_quad vertex cut (compacted={vs_quad_verts}, full_arena={full_quad_verts})"
    );
    assert!(
        vs_surf_verts >= full_surf_verts && vs_surf_verts < full_surf_verts + 4 * 192,
        "all 4 visible L1 surfaces are compacted to 192-vert clusters with < 1 cluster pad per surface (vs={vs_surf_verts}, full={full_surf_verts})"
    );
}

#[test]
fn gpu_wl_o2_two_phase_hiz_culls_occluded_town_and_rescues_disocclusions() {
    let gpu = gpu();
    let grid = cav_core::voxel::world::WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.floor = None;
    scene.array.towers.clear();
    let base_view = view([4.0, 20.0, 4.0], 270.0, 0.0, 20.0);

    // Part A: Odd-mip R32Float Hi-Z pyramid matches CPU twin (`127x75`, both 1x and 4x MSAA).
    for samples in [1u32, 4u32] {
        let odd_size = [127u32, 75];
        let renderer = Renderer::with_samples(&gpu, samples);
        let target = cav_render::PaneTarget::with_samples(&gpu, odd_size, samples);
        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[120, 170, 200]],
            ring: 16,
            levels: 1,
            world: 5102 + u64::from(samples),
            ..WorldFrame::default()
        };
        let ck = ChunkKey::new(0, 1, 0);
        frame.chunks_mut().insert(ck, solid_slab_chunk(ck, 0..32, 0..4, 0..32, 0));
        renderer.draw_complete(&gpu, &target, make_world_frame(&scene, &base_view, &frame)).unwrap();
        let mips = cav_render::world::hiz_mip_count(odd_size);
        let (mut prev_sz, mut prev_data) = read_hiz_mip_r32float(&gpu, target.resolved_depth(), odd_size, 0);
        assert!(prev_data.iter().any(|&d| d > 0.0) && prev_data.contains(&0.0));
        for m in 1..mips {
            let (gpu_sz, gpu_data) = read_hiz_mip_r32float(&gpu, target.resolved_depth(), odd_size, m);
            let (cpu_sz, cpu_data) = cav_render::world::hiz_downsample_cpu(&prev_data, prev_sz);
            assert_eq!(gpu_sz, cpu_sz, "samples={samples} mip {m} size mismatch");
            assert_eq!(gpu_data, cpu_data, "samples={samples} mip {m} odd-border Hi-Z downsample mismatch");
            prev_sz = gpu_sz;
            prev_data = gpu_data;
        }
        assert_eq!(prev_sz, [1, 1]);
        assert_eq!(prev_data[0], 0.0, "sky on odd border must propagate conservatively to 1x1 mip");
    }

    // Part B1: >= 40% occluded-slot cull on an occluded 4x MSAA 3D scene with 0 pixel/depth holes.
    {
        let size = [480u32, 270];
        let renderer = Renderer::new(&gpu);
        let target = cav_render::PaneTarget::new(&gpu, size);
        let ref_renderer = Renderer::new(&gpu);
        let ref_target = cav_render::PaneTarget::new(&gpu, size);
        ref_renderer.world_parts().1.lock().unwrap().hiz_culling_disabled = true;

        let cam_view = view([4.0, 20.0, 4.0], 270.0, 0.0, 20.0); // eye at (4, 0, 4) looking +Y
        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[150, 140, 130], [210, 80, 60]],
            ring: 32,
            levels: 1,
            world: 5103,
            ..WorldFrame::default()
        };
        // Foreground solid wall at `cy = 1` (`y in [8, 16]`) covering the whole viewport (`cx in -3..=3`, `cz in -2..=2`).
        for cz in -2..=2i64 {
            for cx in -3..=3i64 {
                let ck = ChunkKey::new(cx, 1, cz);
                frame.chunks_mut().insert(ck, solid_slab_chunk(ck, 0..32, 0..4, 0..32, 0));
            }
        }
        // 45 occluded back-block / subterranean chunks behind the wall (`cy = 3..=7`, `cx in -1..=1`, `cz in -1..=1`).
        for cy in 3..=7i64 {
            for cz in -1..=1i64 {
                for cx in -1..=1i64 {
                    let ck = ChunkKey::new(cx, cy, cz);
                    frame.chunks_mut().insert(ck, solid_slab_chunk(ck, 0..32, 0..4, 0..32, 1));
                }
            }
        }
        // Frame 0 (cold) populates Hi-Z, Frame 1 exercises Two-Phase Hi-Z culling.
        renderer.draw_complete(&gpu, &target, make_world_frame(&scene, &cam_view, &frame)).unwrap();
        let (_, m0) = read_hiz_mip_r32float(&gpu, target.resolved_depth(), size, 0);
        let m0_min = m0.iter().copied().fold(f32::INFINITY, f32::min);
        renderer.draw_complete(&gpu, &target, make_world_frame(&scene, &cam_view, &frame)).unwrap();
        ref_renderer.draw_complete(&gpu, &ref_target, make_world_frame(&scene, &cam_view, &frame)).unwrap();

        let stats =
            renderer.world_parts().1.lock().unwrap().read_hiz_cull_stats(&gpu).unwrap().expect("stats");
        assert!(stats.frustum_visible_slots >= 40, "expected >= 40 frustum-visible slots, got {stats:?}");
        assert!(
            stats.occluded_culled_slots * 100 >= stats.frustum_visible_slots * 40,
            "WL-O2: expected >= 40% occluded-slot cull, got {stats:?} (m0_min={m0_min})"
        );
        let rgba = gpu.read_rgba8(target.texture()).unwrap();
        let ref_rgba = gpu.read_rgba8(ref_target.texture()).unwrap();
        assert_eq!(rgba, ref_rgba, "WL-O2: Two-Phase Hi-Z picture must match frustum-only reference");
        let depth = gpu.read_r32float(target.resolved_depth()).unwrap();
        assert!(depth.iter().all(|&d| d > 0.0), "wall fills viewport with 0 depth holes");
    }

    // Part B2: Real `town` scene (`cav_sim::load("town")`, cut down to +/-50 m): eye outside building 3
    // looking through its concrete wall at trailing town terrain/building slots -> occluded cull > 0 and 0 holes.
    {
        let whole = cav_sim::load("town").expect("town scene");
        let mut bare = cav_sim::dev::cut_down(&whole, 50.0);
        bare.array.towers.clear();
        let town_spec = bare.world.as_ref().expect("town has a world");
        let sim_world = World::new(town_spec);
        let mut town_frame = WorldFrame {
            grid: Some(sim_world.grid),
            colours: sim_world.colours.clone(),
            ring: 32,
            levels: 1,
            extent: sim_world.extent(),
            world: 5108,
            ..WorldFrame::default()
        };
        let mut list = Vec::new();
        for cx in 10..=15i64 {
            for cy in -16..=-13i64 {
                for cz in -1..=3i64 {
                    let key = ChunkKey::new(cx, cy, cz);
                    if let Some(chunk) = sim_world.chunk(key).unwrap() {
                        town_frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
                        list.push((0, key));
                    }
                }
            }
        }
        let lod = cav_sim::world::lod_view::LodFrame { list: Some(list), ..Default::default() };
        let town_view = view([35.0, -45.0, 2.5], 180.0, 0.0, 7.0); // eye = (28, -45, 2.5) facing +X wall
        let mk_town = || Frame {
            scene: &bare,
            view: &town_view,
            highlight: None,
            time: cav_core::time::Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: Some(&town_frame),
            lod: Some(&lod),
        };
        let size = [480u32, 270];
        let renderer = Renderer::new(&gpu);
        let target = cav_render::PaneTarget::new(&gpu, size);
        let ref_renderer = Renderer::new(&gpu);
        ref_renderer.world_parts().1.lock().unwrap().hiz_culling_disabled = true;
        let ref_target = cav_render::PaneTarget::new(&gpu, size);

        renderer.draw_complete(&gpu, &target, mk_town()).unwrap();
        renderer.draw_complete(&gpu, &target, mk_town()).unwrap();
        ref_renderer.draw_complete(&gpu, &ref_target, mk_town()).unwrap();

        let stats = renderer.world_parts().1.lock().unwrap().read_hiz_cull_stats(&gpu).unwrap().unwrap();
        assert!(
            stats.occluded_culled_slots > 0,
            "WL-O2: expected Two-Phase Hi-Z to cull occluded slots on real `town`, got {stats:?}"
        );
        assert_eq!(
            gpu.read_rgba8(target.texture()).unwrap(),
            gpu.read_rgba8(ref_target.texture()).unwrap(),
            "WL-O2: real `town` Two-Phase Hi-Z picture must match frustum-only reference with 0 holes"
        );
    }

    // Part C: Phase-2 disocclusion rescue + paired 1-phase failing control.
    {
        let size = [480u32, 270];
        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[110, 120, 130], [240, 40, 40]],
            ring: 32,
            levels: 1,
            world: 5104,
            ..WorldFrame::default()
        };
        // Foreground wall (`cx in -2..=1`, `cy = 0`, `cz in -1..=1`, x in [-16, 16], y in [0, 8]).
        for cz in -1..=1i64 {
            for cx in -2..=1i64 {
                let ck = ChunkKey::new(cx, 0, cz);
                frame.chunks_mut().insert(ck, solid_slab_chunk(ck, 0..32, 0..4, 0..32, 0));
            }
        }
        // Back target chunk (`cx = 1`, `cy = 3`, `cz = 0`, x in [8, 16], y in [24, 32], z in [0, 8])
        // sits 8 m inside the wall edge from `v0` (`x = 4`), then clears `x = 16` into viewport center at `v1` (`x = 24`).
        let back = ChunkKey::new(1, 3, 0);
        frame.chunks_mut().insert(back, solid_slab_chunk(back, 0..32, 0..4, 0..32, 1));

        let v0 = view([4.0, 10.0, 4.0], 270.0, 0.0, 22.0); // eye = (4, -12, 4)
        let v1 = view([24.0, 10.0, 4.0], 270.0, 0.0, 22.0); // eye = (24, -12, 4), looks past wall edge x=16

        let ref_r = Renderer::with_samples(&gpu, 1);
        let ref_t = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        ref_r.world_parts().1.lock().unwrap().hiz_culling_disabled = true;
        ref_r.draw_complete(&gpu, &ref_t, make_world_frame(&scene, &v1, &frame)).unwrap();
        let ref_rgba = gpu.read_rgba8(ref_t.texture()).unwrap();

        let r_ok = Renderer::with_samples(&gpu, 1);
        let t_ok = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        r_ok.draw_complete(&gpu, &t_ok, make_world_frame(&scene, &v0, &frame)).unwrap();
        r_ok.draw_complete(&gpu, &t_ok, make_world_frame(&scene, &v1, &frame)).unwrap();
        let stats_ok = r_ok.world_parts().1.lock().unwrap().read_hiz_cull_stats(&gpu).unwrap().unwrap();
        assert!(
            stats_ok.phase1_hiz_culled_slots >= 1,
            "expected Phase-1 rejection before rescue: {stats_ok:?}"
        );
        assert!(stats_ok.phase2_rescued_slots >= 1, "expected Phase-2 rescue on pan: {stats_ok:?}");
        assert_eq!(
            gpu.read_rgba8(t_ok.texture()).unwrap(),
            ref_rgba,
            "WL-O2: Two-Phase Hi-Z must rescue disoccluded chunk with 0 holes"
        );

        // Paired failing control: 1-phase Hi-Z (`hiz_disable_phase2_rescue = true`) leaves holes.
        let r_ctrl = Renderer::with_samples(&gpu, 1);
        let t_ctrl = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        r_ctrl.world_parts().1.lock().unwrap().hiz_disable_phase2_rescue = true;
        r_ctrl.draw_complete(&gpu, &t_ctrl, make_world_frame(&scene, &v0, &frame)).unwrap();
        r_ctrl.draw_complete(&gpu, &t_ctrl, make_world_frame(&scene, &v1, &frame)).unwrap();
        let ctrl_rgba = gpu.read_rgba8(t_ctrl.texture()).unwrap();
        let diff_px = ctrl_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(ref_rgba.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            diff_px > 100,
            "WL-O2 control: 1-phase Hi-Z without rescue must leave holes (diff_px={diff_px})"
        );
    }

    // Part D: Unconfounded behind-near-plane bypass (`cs_cull_phase2` with `offscreen_bypass = false`):
    // Frame 0 (`v0`) hides `l1_brick` (`y in [16, 32]`) behind `wall_0` (`y in [10, 11]`), sending
    // `l1_brick` into the Phase-2 queue cleanly even with `offscreen_bypass` enabled. Frame 1 (`v1`,
    // eye inside `l1_brick` at `(8, 17, 8)`) draws a foreground `SceneSpec` sphere (`r = 30` at `(8, 50, 8)`,
    // `y >= 20`) in Pass 1a behind `l1_brick`'s bright green voxels at `y in [18, 19]`. Disabling ONLY
    // `hiz_disable_behind_near_bypass` leaves measurable pixel holes while production Two-Phase Hi-Z draws 0 holes.
    {
        let size = [320u32, 320];
        let mut near_scene = scene.clone();
        near_scene.bodies.push(cav_sim::BodySpec {
            radius: 30.0,
            ..cav_sim::BodySpec::point("p1_sphere_wall", 1.0, [8.0, 50.0, 8.0])
        });
        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[130, 140, 150], [40, 220, 80]],
            ring: 32,
            levels: 2,
            world: 5105,
            ..WorldFrame::default()
        };
        let mut list: Vec<(u8, ChunkKey)> = Vec::new();
        for cz in -1..=2i64 {
            for cx in -1..=2i64 {
                let wk = ChunkKey::new(cx, 1, cz);
                frame.chunks_mut().insert(wk, solid_slab_chunk(wk, 0..32, 8..12, 0..32, 0));
                list.push((0, wk));
            }
        }
        let mut l1_brick = Brick::empty(1, ChunkKey::new(0, 1, 0));
        for z in 12..20u32 {
            for y in 4..6u32 {
                for x in 12..20u32 {
                    l1_brick.set([x, y, z]);
                }
            }
        }
        frame.bricks_mut().insert((1, ChunkKey::new(0, 1, 0)), Arc::new(l1_brick));
        list.push((1, ChunkKey::new(0, 1, 0)));

        let lod = cav_sim::world::lod_view::LodFrame { list: Some(list), ..Default::default() };
        let v0 = view([8.0, -10.0, 8.0], 270.0, 0.0, 20.0); // eye = (8, -30, 8): `l1_brick` strictly inside [0,1]^2 behind `wall_0`
        let v1 = view([8.0, 37.0, 8.0], 270.0, 0.0, 20.0); // eye = (8, 17, 8): straddles `l1_brick`, sees y=[18,19] before sphere
        let ref_r = Renderer::with_samples(&gpu, 1);
        ref_r.set_surface_min_level(4);
        ref_r.world_parts().1.lock().unwrap().hiz_culling_disabled = true;
        let ref_t = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        ref_r.draw_complete(&gpu, &ref_t, make_world_frame_lod(&near_scene, &v1, &frame, &lod)).unwrap();
        let ref_rgba = gpu.read_rgba8(ref_t.texture()).unwrap();

        let r_bypass = Renderer::with_samples(&gpu, 1);
        r_bypass.set_surface_min_level(4);
        let t_bypass = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        r_bypass
            .draw_complete(&gpu, &t_bypass, make_world_frame_lod(&near_scene, &v0, &frame, &lod))
            .unwrap();
        r_bypass
            .draw_complete(&gpu, &t_bypass, make_world_frame_lod(&near_scene, &v1, &frame, &lod))
            .unwrap();
        let stats_bypass =
            r_bypass.world_parts().1.lock().unwrap().read_hiz_cull_stats(&gpu).unwrap().unwrap();
        assert!(
            stats_bypass.phase2_rescued_slots >= 1,
            "WL-O2: behind-near straddling brick must be rescued in Phase 2: {stats_bypass:?}"
        );
        assert_eq!(
            gpu.read_rgba8(t_bypass.texture()).unwrap(),
            ref_rgba,
            "WL-O2: behind-near rescue must produce 0 pixel holes"
        );

        // Paired failing control: toggle ONLY `hiz_disable_behind_near_bypass = true` (offscreen_bypass
        // and phase2_rescue remain ON cleanly with zero confounding toggles).
        let r_no_bypass = Renderer::with_samples(&gpu, 1);
        r_no_bypass.set_surface_min_level(4);
        r_no_bypass.world_parts().1.lock().unwrap().hiz_disable_behind_near_bypass = true;
        let t_no_bypass = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        r_no_bypass
            .draw_complete(&gpu, &t_no_bypass, make_world_frame_lod(&near_scene, &v0, &frame, &lod))
            .unwrap();
        r_no_bypass
            .draw_complete(&gpu, &t_no_bypass, make_world_frame_lod(&near_scene, &v1, &frame, &lod))
            .unwrap();
        let stats_no_bypass =
            r_no_bypass.world_parts().1.lock().unwrap().read_hiz_cull_stats(&gpu).unwrap().unwrap();
        let no_bypass_rgba = gpu.read_rgba8(t_no_bypass.texture()).unwrap();
        let diff_px = no_bypass_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(ref_rgba.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            stats_no_bypass.occluded_culled_slots >= 1 && diff_px > 100,
            "WL-O2 control: disabling behind-near bypass alone must leave holes (stats={stats_no_bypass:?}, diff_px={diff_px})"
        );
    }

    // Part E: Unconfounded offscreen_bypass control (pure `hiz_disable_offscreen_bypass` toggle):
    // Target chunk `(2, 2, 0)` sits in front of `near_plane`, straddling the right edge of `v0` (`uv_max.x > 1`),
    // with its onscreen left edge hidden by `wall`. On pan right to `v1`, `offscreen_bypass` keeps it
    // Phase-1 visible even with Phase 2 off; disabling ONLY `offscreen_bypass` drops it and leaves holes.
    {
        let size = [320u32, 256];
        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[130, 140, 150], [230, 190, 40]],
            ring: 32,
            levels: 1,
            world: 5106,
            ..WorldFrame::default()
        };
        for cx in -1..=1i64 {
            for cz in -1..=1i64 {
                let wk = ChunkKey::new(cx, 0, cz);
                frame.chunks_mut().insert(wk, solid_slab_chunk(wk, 0..32, 16..20, 0..32, 0));
            }
        }
        let target_ck = ChunkKey::new(2, 2, 0);
        frame.chunks_mut().insert(target_ck, solid_slab_chunk(target_ck, 0..32, 0..8, 0..32, 1));

        let v0 = view([-2.0, 0.0, 4.0], 270.0, 0.0, 20.0); // eye = (-2, -20, 4): right edge x=16..24 offscreen & clamped uv covered by wall
        let v1 = view([18.0, 0.0, 4.0], 270.0, 0.0, 20.0); // eye = (18, -20, 4): x=16..24 uncovered past wall edge x=16

        let ref_r = Renderer::with_samples(&gpu, 1);
        ref_r.world_parts().1.lock().unwrap().hiz_culling_disabled = true;
        let ref_t = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        ref_r.draw_complete(&gpu, &ref_t, make_world_frame(&scene, &v1, &frame)).unwrap();
        let ref_rgba = gpu.read_rgba8(ref_t.texture()).unwrap();

        let r_off_ok = Renderer::with_samples(&gpu, 1);
        r_off_ok.world_parts().1.lock().unwrap().hiz_disable_phase2_rescue = true;
        let t_off_ok = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        r_off_ok.draw_complete(&gpu, &t_off_ok, make_world_frame(&scene, &v0, &frame)).unwrap();
        r_off_ok.draw_complete(&gpu, &t_off_ok, make_world_frame(&scene, &v1, &frame)).unwrap();
        assert_eq!(
            gpu.read_rgba8(t_off_ok.texture()).unwrap(),
            ref_rgba,
            "WL-O2: offscreen_bypass must keep offscreen-straddling chunks Phase-1 visible"
        );

        let r_off_ctrl = Renderer::with_samples(&gpu, 1);
        {
            let mut wg = r_off_ctrl.world_parts().1.lock().unwrap();
            wg.hiz_disable_phase2_rescue = true;
            wg.hiz_disable_offscreen_bypass = true;
        }
        let t_off_ctrl = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        r_off_ctrl.draw_complete(&gpu, &t_off_ctrl, make_world_frame(&scene, &v0, &frame)).unwrap();
        r_off_ctrl.draw_complete(&gpu, &t_off_ctrl, make_world_frame(&scene, &v1, &frame)).unwrap();
        let off_ctrl_rgba = gpu.read_rgba8(t_off_ctrl.texture()).unwrap();
        let diff_px = off_ctrl_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(ref_rgba.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            diff_px > 50,
            "WL-O2 control: disabling offscreen_bypass alone must leave holes (diff_px={diff_px})"
        );
    }

    // Part F: Multi-viewport / multi-PaneTarget isolation (switching panes never leaks Hi-Z history).
    {
        let size = [320u32, 180];
        let renderer = Renderer::with_samples(&gpu, 1);
        let pane_sky = cav_render::PaneTarget::with_samples(&gpu, size, 1);
        let pane_wall = cav_render::PaneTarget::with_samples(&gpu, size, 1);

        let mut frame = WorldFrame {
            grid: Some(grid),
            colours: vec![[150, 150, 150], [220, 60, 60]],
            ring: 32,
            levels: 1,
            world: 5107,
            ..WorldFrame::default()
        };
        for cz in -1..=1i64 {
            for cx in -2..=2i64 {
                let wk = ChunkKey::new(cx, 1, cz);
                frame.chunks_mut().insert(wk, solid_slab_chunk(wk, 0..32, 0..4, 0..32, 0));
            }
        }
        for cy in 3..=6i64 {
            for cx in -1..=1i64 {
                let bk = ChunkKey::new(cx, cy, 0);
                frame.chunks_mut().insert(bk, solid_slab_chunk(bk, 0..32, 0..4, 0..32, 1));
            }
        }
        let v_wall = view([4.0, 20.0, 4.0], 270.0, 0.0, 20.0);
        let v_sky = view([4.0, -50.0, 4.0], 90.0, 0.0, 20.0); // looks -Y away from scene
        // Prime pane_wall (Frame 0), draw pane_sky (different camera!), then draw pane_wall (Frame 1):
        // pane_wall must retain its own Hi-Z history and cull the occluded back chunks.
        renderer.draw_complete(&gpu, &pane_wall, make_world_frame(&scene, &v_wall, &frame)).unwrap();
        renderer.draw_complete(&gpu, &pane_sky, make_world_frame(&scene, &v_sky, &frame)).unwrap();
        renderer.draw_complete(&gpu, &pane_wall, make_world_frame(&scene, &v_wall, &frame)).unwrap();
        let stats = renderer.world_parts().1.lock().unwrap().read_hiz_cull_stats(&gpu).unwrap().unwrap();
        assert!(
            stats.occluded_culled_slots * 100 >= stats.frustum_visible_slots * 40,
            "multi-pane switch must preserve pane_wall's own Hi-Z history: {stats:?}"
        );
    }
}
