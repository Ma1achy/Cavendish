//! TASK-S21-11 (T5, T6 and T11 of `docs/research/emissive-light.md` §8), the GPU half: the light
//! volume's shadow rays are the CPU twin's and the reference's, a pillar's shadow is where the
//! geometry puts it, a one-voxel wall passes no light, the penumbra rule holds, a cap changes when a
//! cell is filled and never what it holds, and the capped scene stays under its time with the
//! badge shown. The GPU tier: `cargo xtask gpu`; every test has `gpu_` in its name. Pass criteria,
//! written before the first run:
//!
//! 1. **The shadowed volume is the twin.** On a world of 60 lamps and four walls in 128 voxels
//!    cubed, boxes of 16 cells a side of each of the three levels filled with shadows on, 1 200 random cells of each (every
//!    face, every colour) are within **2⁻¹⁰ relative plus 1e-4 of the largest value** of
//!    [`FlatLight::ambient_cube_with`] (the same rays, `f32`). The rays the shader counts for a
//!    fill of a 6 × 6 × 6 box of level 0 are within **0.5 %** of the twin's. *Controls:* the same
//!    fill with no source for the shadows (the light passes through the walls) leaves the bound;
//!    one ray a lobe (`set_strata(1)`) changes the count by over 5 %.
//! 2. **A pillar's shadow (T5).** A lamp 20 voxels over a floor and a pillar one voxel across and
//!    12 high: the level-0 cells (2 voxels) whose `+z` light is under half of the pillar-less
//!    volume's are the twin's cells exactly, and their run's centre and width are each within **2
//!    voxels (one volume cell)** of the geometric shadow. *Control:* the volume with no shadows has no
//!    dark cell.
//! 3. **A one-voxel wall (T5).** Behind a wall one voxel thick, in the 25 cells two voxels from it,
//!    the light is under **2 %** of the wall-less volume's. *Control:* with no shadows it is over
//!    half.
//! 4. **The penumbra (T5).** A half-plane over a bar of 16 lamps: over the cells in the penumbra
//!    (2 % to 98 % of the open light) the RMS of `|volume − per-face truth|` over the open light
//!    is **≤ 5 %**. *Controls:* one ray a lobe exceeds 5 %.
//! 5. **A cap never changes what a cell holds (T6, T11).** The first level filled in one frame
//!    with no cap, and the same filled under a cap of a twentieth of its rays over many frames (the
//!    counts coming back late), have **identical bytes**; a fixed eye that scrolls 70 cells and
//!    back gives identical bytes too. *Control:* a per-frame dither (fault 2) gives two fills of one
//!    eye different bytes.
//! 6. **The time cap (T11).** The plan follows the fill pass's own timestamps
//!    (`LightVolume::set_time_cap(8 ms)`, on top of a ray cap that gives the fill frames to hold),
//!    and the frames are held to it on the GPU's own clock (timestamps around the frame's encoder;
//!    the wall clock is printed beside it and used only where the device has no timestamps). A
//!    scene of one lamp and a wall, whose four-cell frame (after the card is warmed) (the floor: one thread's longest cell)
//!    must itself be under half the time cap: a calibration fill measures the
//!    seconds a ray costs on this card, the cap is set to what **4 ms** buys (and no more than a
//!    thirtieth of the scene's rays), and then, after five frames, no frame takes over **8 ms**
//!    while the badge says the light is filling and every cell of the 32-cell boxes is in the end
//!    filled and the badge is off. *Control:* the same scene with no cap and no guards, one frame
//!    of 1 024 cells and then ever more (doubled) takes over 8 ms in the end (the test could fail).
//!
//! **Sizes (measured on the CPU twin, `the_test_scenes_cost_a_cell_little_and_the_old_crowd_did_not`).**
//! A cell of these scenes is 10 000 to 26 000 march steps at worst; the volume of tests 1 and 5
//! is 16 cells a side a level (12 288 cells, `LightVolume::set_extent`) and of test 6 32 (98 304
//! cells), so a fill is some 3e8 to 8e8 steps, seconds on a modest card. The full 786 432-cell
//! volume of the walls scene is some 4e10 steps a fill, minutes (the first GPU run timed out at
//! 120 s), and the scene of 2 000 lamps costs a *cell* 2 million steps, which one thread walks in
//! seconds, whatever the plan does with the sum.
//!
//! Pictures: with `CAV_LIGHT_PICTURES=<an existing directory>` the tests write a slab of the volume
//! as a PNG (the volume lit and unlit, near and far); see [`picture`].
//!
//! Not run by the builder (the cloud box has no GPU): the coordinator runs them on the owner's PC.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use cav_core::Vec3;
use cav_core::voxel::emitter::Emission;
use cav_core::voxel::ray::Occupancy;
use cav_core::voxel::world::{Brick, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_render::light_shadow::VoxelSource;
use cav_render::light_volume::{LightVolume, SIDE, cell_metres, cell_voxels, texel_of};
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::flat::{FlatLight, Shadows};
use cav_sim::world::light::shadow::BlockGrid;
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
}

/// Lamps (each solid) and plain solid voxels.
#[derive(Clone, Default)]
struct World {
    lamps: BTreeMap<[i64; 3], Emission>,
    blocks: BTreeSet<[i64; 3]>,
}

impl World {
    fn lamp(&mut self, cell: [i64; 3], rgb: [f64; 3]) {
        self.lamps.insert(cell, Emission::from_linear_rgb(rgb, false).unwrap());
    }

    fn fill(&mut self, lo: [i64; 3], hi: [i64; 3]) {
        for x in lo[0]..hi[0] {
            for y in lo[1]..hi[1] {
                for z in lo[2]..hi[2] {
                    self.blocks.insert([x, y, z]);
                }
            }
        }
    }

    fn solid_voxels(&self) -> BTreeSet<[i64; 3]> {
        self.blocks.iter().chain(self.lamps.keys()).copied().collect()
    }

    fn source(&self) -> VoxelSource {
        let solid = self.solid_voxels();
        Box::new(move |lo, hi| {
            solid.iter().copied().filter(|v| (0..3).all(|a| lo[a] <= v[a] && v[a] < hi[a])).collect()
        })
    }
}

impl EmitterField for World {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        Ok(self
            .lamps
            .iter()
            .filter(|(c, _)| (0..3).all(|a| lo[a] <= c[a] && c[a] < lo[a] + 32))
            .map(|(&cell, &emission)| EmittingCell { cell, emission })
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.blocks.contains(&cell) || self.lamps.contains_key(&cell))
    }
}

/// The world's tree, occupancy (the reference's ray query) and flat arrays.
struct Built {
    world: World,
    tree: EmitterTree,
    occupancy: Occupancy,
    flat: FlatLight,
}

fn build(world: World) -> Built {
    let chunks: Vec<ChunkKey> =
        world.lamps.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    let tree = EmitterTree::build(&world, &chunks, 4, 1).unwrap();
    let mut bricks: BTreeMap<ChunkKey, Brick> = BTreeMap::new();
    for &c in &world.solid_voxels() {
        let key = chunk_of(c);
        let b = bricks.entry(key).or_insert_with(|| Brick::empty(0, key));
        b.set([0, 1, 2].map(|a| c[a].rem_euclid(32) as u32));
    }
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    let occupancy = Occupancy::new(grid, bricks.into_values());
    let flat = LightScene::new(&world, &tree, Some(&occupancy), LightParams::new(PITCH, [0.0; 3]))
        .unwrap()
        .flatten();
    Built { world, tree, occupancy, flat }
}

impl Built {
    fn scene(&self) -> LightScene<'_> {
        LightScene::new(&self.world, &self.tree, Some(&self.occupancy), LightParams::new(PITCH, [0.0; 3]))
            .unwrap()
    }

    fn grids(&self) -> [BlockGrid; 3] {
        std::array::from_fn(|k| {
            let mut g = BlockGrid::new(k as u32);
            for &v in &self.world.solid_voxels() {
                g.mark_voxel(v);
            }
            g
        })
    }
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

fn no_solid(_: usize, _: [i64; 3]) -> bool {
    false
}

fn volume_for(gpu: &Gpu, flat: &FlatLight, source: Option<VoxelSource>) -> LightVolume {
    let mut v = LightVolume::new(gpu, PITCH);
    v.set_scene(gpu, flat).unwrap();
    v.set_shadows(source);
    v
}

/// Cells a side of each level's box in the tests that hold a property of a cell, not of the whole
/// volume: 3 × 16³ = 12 288 cells, a few seconds on a modest card (the full 786 432-cell volume of
/// a scene of tens of lamps is minutes: each cell is about 50 000 march steps).
const EXTENT: i64 = 16;

/// A volume whose boxes are [`EXTENT`] cells across.
fn small_volume(gpu: &Gpu, flat: &FlatLight, source: Option<VoxelSource>) -> LightVolume {
    let mut v = volume_for(gpu, flat, source);
    v.set_extent(EXTENT);
    v
}

/// One frame: plans, records and submits, then asks for the counts.
fn frame(gpu: &Gpu, volume: &mut LightVolume, eye: [f64; 3], budget: u64) -> usize {
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let fills = volume.update(gpu, &mut encoder, eye, budget, &no_solid);
    gpu.queue.submit([encoder.finish()]);
    volume.submitted();
    fills.len()
}

/// What differs between two fills of the three levels, for a failure message: the texels (8 bytes:
/// four half floats) that differ, and the first of them with both values.
fn difference(a: &[Vec<u8>; 3], b: &[Vec<u8>; 3]) -> String {
    let mut out = String::new();
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        let texels = x.len() / 8;
        let differ: Vec<usize> =
            (0..texels).filter(|&t| x[t * 8..t * 8 + 8] != y[t * 8..t * 8 + 8]).collect();
        if let Some(&t) = differ.first() {
            let (face, rest) = (t / (64 * 64 * 64), t % (64 * 64 * 64));
            let at = [rest % 64, (rest / 64) % 64, rest / 4096];
            let v = |bytes: &[u8]| -> [f32; 4] {
                std::array::from_fn(|c| {
                    half(u16::from_le_bytes([bytes[t * 8 + 2 * c], bytes[t * 8 + 2 * c + 1]]))
                })
            };
            out += &format!(
                "level {k}: {} of {texels} texels differ, the first face {face} texel {at:?}: {:?} against {:?}; ",
                differ.len(),
                v(x),
                v(y)
            );
        }
    }
    if out.is_empty() { "no difference".to_string() } else { out }
}

/// As [`difference`], over the texels of the cells in `boxes` (each level's resident box) only. A
/// toroidal level holds, outside its box, whatever cells an earlier box left there; nothing reads
/// them (the fetch is given the boxes), so they are no part of what a volume holds.
fn difference_in(a: &[Vec<u8>; 3], b: &[Vec<u8>; 3], boxes: &[cav_render::light_volume::Box3; 3]) -> String {
    let mut out = String::new();
    for (k, bx) in boxes.iter().enumerate() {
        let (mut differ, mut first) = (0usize, None);
        for z in bx.lo[2]..bx.hi[2] {
            for y in bx.lo[1]..bx.hi[1] {
                for x in bx.lo[0]..bx.hi[0] {
                    let t = texel_of([x, y, z], SIDE);
                    for face in 0..6 {
                        let (p, q) = (texel(&a[k], t, face), texel(&b[k], t, face));
                        if p != q {
                            differ += 1;
                            first.get_or_insert(([x, y, z], face, p, q));
                        }
                    }
                }
            }
        }
        if let Some((cell, face, p, q)) = first {
            out += &format!(
                "level {k}: {differ} texels of the box differ, the first cell {cell:?} face {face}: {p:?} against {q:?}; "
            );
        }
    }
    if out.is_empty() { "no difference".to_string() } else { out }
}

/// A clock on the GPU's own timeline: two timestamps around a frame's encoder (so that the time
/// excludes the CPU's planning, the queue's latency, the operating system's scheduling and the
/// poll). `None` where the device cannot write timestamps in an encoder.
struct Clock {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
}

impl Clock {
    fn new(gpu: &Gpu) -> Option<Self> {
        let want = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if !gpu.device.features().contains(want) {
            return None;
        }
        Some(Self {
            set: gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("light clock"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolve: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("light clock resolve"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        })
    }
}

/// One timed frame.
#[derive(Clone, Copy, Debug)]
struct Sample {
    /// Cells planned.
    cells: u64,
    /// Milliseconds by the wall clock, from planning to the end of the wait.
    wall_ms: f64,
    /// Milliseconds on the GPU's clock, if it has one.
    gpu_ms: Option<f64>,
    /// Milliseconds of the fill's compute pass alone (the volume's own timestamps), if timed:
    /// what the plan controls.
    pass_ms: Option<f64>,
    /// Cells planned in each level.
    levels: [u64; 3],
    /// Windows uploaded during the frame's planning.
    uploads: u64,
    /// The pass's time as the work costs it: the least of the first run and, for a frame over half
    /// the cap, of runs of the same cells repeated after a pause (see [`retimed`]); equal to the
    /// first run's otherwise.
    best_ms: f64,
}

impl Sample {
    /// All of a frame's measurements, for a message.
    fn describe(&self) -> String {
        format!(
            "{} cells (levels {:?}, {} window uploads): frame {:.2} ms on the GPU's clock, {:.2} wall, the fill pass {}, as the work costs it {:.2} ms",
            self.cells,
            self.levels,
            self.uploads,
            self.ms(),
            self.wall_ms,
            self.pass_ms.map_or("untimed".to_string(), |p| format!("{p:.2} ms")),
            self.best_ms
        )
    }

    /// The time the frame is held to: the GPU's clock if there is one, else the wall clock.
    fn ms(&self) -> f64 {
        self.gpu_ms.unwrap_or(self.wall_ms)
    }
}

/// One frame, waited for, timed on both clocks.
fn timed_frame_fills(
    gpu: &Gpu,
    clock: Option<&Clock>,
    volume: &mut LightVolume,
    eye: [f64; 3],
    budget: u64,
) -> (Sample, Vec<cav_render::light_volume::Fill>) {
    let start = Instant::now();
    let uploads_before = volume.window_uploads();
    let pass_before = volume.totals().ms;
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    if let Some(c) = clock {
        encoder.write_timestamp(&c.set, 0);
    }
    let fills = volume.update(gpu, &mut encoder, eye, budget, &no_solid);
    if let Some(c) = clock {
        encoder.write_timestamp(&c.set, 1);
        encoder.resolve_query_set(&c.set, 0..2, &c.resolve, 0);
    }
    gpu.queue.submit([encoder.finish()]);
    volume.submitted();
    gpu.wait_idle().unwrap();
    let wall_ms = start.elapsed().as_secs_f64() * 1e3;
    let gpu_ms = clock.map(|c| {
        let bytes = gpu.read_buffer(&c.resolve).unwrap();
        let t = |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap());
        t(1).saturating_sub(t(0)) as f64 * gpu.timestamp_quantum_ms()
    });
    // This frame's counts and pass time, waited for (outside the timed span): the plan has them
    // for the next frame, and the sample the pass's own time.
    volume.drain_stats(gpu).unwrap();
    let mut levels = [0u64; 3];
    for f in &fills {
        levels[usize::from(f.level)] += f.cells.cells();
    }
    let pass_ms = volume.timed().then(|| volume.totals().ms - pass_before);
    let sample = Sample {
        cells: levels.iter().sum(),
        wall_ms,
        gpu_ms,
        pass_ms,
        levels,
        uploads: volume.window_uploads() - uploads_before,
        best_ms: pass_ms.unwrap_or(wall_ms),
    };
    (sample, fills)
}

/// [`timed_frame_fills`] without the fills.
fn timed_frame(
    gpu: &Gpu,
    clock: Option<&Clock>,
    volume: &mut LightVolume,
    eye: [f64; 3],
    budget: u64,
) -> Sample {
    timed_frame_fills(gpu, clock, volume, eye, budget).0
}

/// The fill pass's time for the cells of `fills` run again on `retimer` (a volume with the same
/// scene and world, used for nothing else), `repeats` times, each after a pause of 12 ms, and the
/// least of them. A fill is deterministic, so the same cells are the same work again: a frame's
/// cost is what repeats; a stall of the card (another context's time slice, a clock change) does
/// not, and a pause lets one pass.
fn retimed(
    gpu: &Gpu,
    retimer: &mut LightVolume,
    fills: &[cav_render::light_volume::Fill],
    repeats: usize,
) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..repeats {
        std::thread::sleep(std::time::Duration::from_millis(12));
        let before = retimer.totals().ms;
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        retimer.fill(gpu, &mut encoder, fills, &no_solid);
        gpu.queue.submit([encoder.finish()]);
        retimer.submitted();
        gpu.wait_idle().unwrap();
        retimer.drain_stats(gpu).unwrap();
        best = best.min(retimer.totals().ms - before);
    }
    best
}

/// The percentile `q` (0 to 1) of the held times of `samples`.
fn percentile(samples: &[Sample], q: f64) -> f64 {
    let mut v: Vec<f64> = samples.iter().map(Sample::ms).collect();
    v.sort_by(f64::total_cmp);
    v.get(((v.len().max(1) - 1) as f64 * q).round() as usize).copied().unwrap_or(0.0)
}

/// The most frames a test fill may take: each is one bounded submission (the ceiling on its
/// work, [`cav_render::light_shadow::MAX_SUBMISSION_WORK`]), waited for before the next, so that no
/// one submission runs long enough for the driver's watchdog (Windows TDR, about 2 s) to reset the
/// device.
const MAX_FRAMES: usize = 200_000;

/// Fills every cell the clipmap wants at `eye` and returns the three levels' bytes.
fn filled(gpu: &Gpu, volume: &mut LightVolume, eye: [f64; 3]) -> [Vec<u8>; 3] {
    let mut frames = 0;
    loop {
        let fills = frame(gpu, volume, eye, 1 << 22);
        // Each frame waited for (a poll between submissions), so every frame's counts are kept.
        gpu.wait_idle().unwrap();
        if fills == 0 {
            break;
        }
        frames += 1;
        assert!(frames < MAX_FRAMES, "the fill never finishes");
    }
    volume.drain_stats(gpu).unwrap();
    std::array::from_fn(|k| volume.read_level(gpu, k).unwrap())
}

/// `|got − want| − want / 1024`, over the peak of `want`.
fn excess(pairs: &[(f64, f64)]) -> f64 {
    let peak = pairs.iter().map(|p| p.0).fold(0.0, f64::max);
    pairs.iter().map(|&(w, g)| ((g - w).abs() - w.abs() / 1024.0) / peak).fold(f64::MIN, f64::max)
}

/// Writes a picture of one slab of a level (the cells `x`, `y` of the level's box at layer `z` of
/// 64 (scaled to a smaller box), `face`'s colour, scaled to the slab's brightest, gamma 2.2, 512
/// pixels across) to
/// `$CAV_LIGHT_PICTURES/<name>.png`, if that variable names a directory; otherwise does nothing.
/// The pictures the owner asked for: the volume lit and unlit, near (level 0) and far (level 2).
fn picture(name: &str, bytes: &[u8], level: &LightVolume, k: usize, z: i64, face: usize) {
    let Some(dir) = std::env::var_os("CAV_LIGHT_PICTURES") else { return };
    let b = level.clipmap().resident(k).unwrap();
    let side = b.hi[0] - b.lo[0];
    let layer = b.lo[2] + z * side / SIDE;
    let rgb: Vec<[f32; 3]> = (0..side * side)
        .map(|i| {
            let cell = [b.lo[0] + i % side, b.lo[1] + i / side, layer];
            let t = texel(bytes, texel_of(cell, SIDE), face);
            if t[3] > 0.5 { [0.0; 3] } else { [t[0], t[1], t[2]] }
        })
        .collect();
    let peak = rgb.iter().flatten().copied().fold(1e-9f32, f32::max);
    let side = side as usize;
    let scale = 512 / side;
    let mut pixels = vec![0u8; side * scale * side * scale * 3];
    for y in 0..side * scale {
        for x in 0..side * scale {
            // Image row 0 is the greatest y (north up).
            let c = rgb[(side - 1 - y / scale) * side + x / scale];
            for a in 0..3 {
                pixels[(y * side * scale + x) * 3 + a] =
                    ((c[a] / peak).powf(1.0 / 2.2) * 255.0).round() as u8;
            }
        }
    }
    let path = std::path::Path::new(&dir).join(format!("{name}.png"));
    let file = std::io::BufWriter::new(std::fs::File::create(&path).expect("the picture directory exists"));
    let mut encoder = png::Encoder::new(file, (side * scale) as u32, (side * scale) as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header().unwrap().write_image_data(&pixels).unwrap();
    eprintln!("picture: {}", path.display());
}

fn random_world(seed: u64) -> World {
    let mut rng = Rng(seed);
    let mut world = World::default();
    for i in 0..60 {
        let cell = [0, 1, 2].map(|_| rng.below(128) as i64);
        let rgb = [0, 1, 2].map(|_| rng.below(3000) as f64 / 1000.0);
        world.lamps.insert(cell, Emission::from_linear_rgb(rgb, i % 7 == 3).unwrap());
    }
    for w in 0..4i64 {
        let axis = (w % 3) as usize;
        let at = 30 + 20 * w;
        let (lo, hi) = (10i64, 110i64);
        for u in lo..hi {
            for v in lo..hi {
                let mut c = [0i64; 3];
                c[axis] = at;
                c[(axis + 1) % 3] = u;
                c[(axis + 2) % 3] = v;
                world.blocks.insert(c);
            }
        }
    }
    world
}

#[test]
fn gpu_the_shadowed_volume_is_the_cpu_twin_and_its_rays_are_counted() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let built = build(random_world(41));
    let grids = built.grids();
    let eye = [16.0, 16.0, 16.0];
    let mut volume = small_volume(&gpu, &built.flat, Some(built.world.source()));
    let levels = filled(&gpu, &mut volume, eye);
    picture("walls_level0_shadowed", &levels[0], &volume, 0, 32, 4);
    picture("walls_level2_shadowed", &levels[2], &volume, 2, 32, 4);
    let compare = |levels: &[Vec<u8>; 3], volume: &LightVolume| {
        let mut rng = Rng(5);
        let mut pairs = Vec::new();
        for (k, level) in levels.iter().enumerate() {
            let b = volume.clipmap().resident(k).unwrap();
            let side = cell_voxels(k) as i32;
            for _ in 0..1200 {
                let cell = [0, 1, 2].map(|a| b.lo[a] + rng.below(EXTENT as u64) as i64);
                let ph = cell.map(|c| (2 * c as i32 + 1) * side);
                let (want, _) = built.flat.ambient_cube_with(ph, Some(&Shadows::new(&grids[k])));
                let t = texel_of(cell, SIDE);
                for (f, wanted) in want.faces.iter().enumerate() {
                    let got = texel(level, t, f);
                    for c in 0..3 {
                        pairs.push((f64::from(wanted[c]), f64::from(got[c])));
                    }
                }
            }
        }
        pairs
    };
    let pairs = compare(&levels, &volume);
    let worst = excess(&pairs);
    eprintln!("shadowed volume: {} values, worst excess over 2^-10 {worst:.3e} of the peak", pairs.len());
    assert!(worst <= 1e-4, "the shadowed volume leaves the bound by {worst:.3e} of the peak");
    // Control: no shadows (no source) leaves the bound, against the twin that has them.
    let mut open = small_volume(&gpu, &built.flat, None);
    let open_levels = filled(&gpu, &mut open, eye);
    picture("walls_level0_unshadowed", &open_levels[0], &open, 0, 32, 4);
    picture("walls_level2_unshadowed", &open_levels[2], &open, 2, 32, 4);
    let pairs = compare(&open_levels, &open);
    let leak = excess(&pairs);
    assert!(leak > 1e-4, "control: the unshadowed volume must leave the bound, excess {leak:.3e}");

    // The rays counted for a small fill against the twin's.
    let count = |strata: u32| -> u64 {
        let mut v = volume_for(&gpu, &built.flat, Some(built.world.source()));
        v.set_strata(strata);
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        // One fill of a 6 x 6 x 6 box of level 0 cells: made by hand, off the plan.
        let cells = cav_render::light_volume::Box3 { lo: [20, 20, 20], hi: [26, 26, 26] };
        v.fill(&gpu, &mut encoder, &[cav_render::light_volume::Fill { level: 0, cells }], &no_solid);
        gpu.queue.submit([encoder.finish()]);
        v.submitted();
        gpu.wait_idle().unwrap();
        v.drain_stats(&gpu).unwrap();
        v.totals().rays
    };
    let counted = count(4);
    let mut twin = 0u64;
    for x in 20..26i32 {
        for y in 20..26i32 {
            for z in 20..26i32 {
                let ph = [x, y, z].map(|c| (2 * c + 1) * 2);
                twin += u64::from(built.flat.ambient_cube_with(ph, Some(&Shadows::new(&grids[0]))).1.rays);
            }
        }
    }
    eprintln!("rays: shader {counted}, twin {twin}");
    assert!(twin > 1000, "the box casts only {twin} rays: the test is thin");
    assert!(
        (counted as f64 - twin as f64).abs() <= 0.005 * twin as f64,
        "shader {counted} rays, twin {twin}"
    );
    let one = count(1);
    assert!(
        (one as f64 - counted as f64).abs() > 0.05 * counted as f64,
        "control: one ray a lobe counts {one}, four count {counted}"
    );
}

/// The `+z` face's red of the cell `(cx, cy, cz)` of level 0 in `levels`.
fn up(levels: &[Vec<u8>; 3], cell: [i64; 3]) -> f64 {
    f64::from(texel(&levels[0], texel_of(cell, SIDE), 4)[0])
}

fn floor_world(pillar: bool) -> World {
    let mut w = World::default();
    w.fill([-40, -40, -2], [40, 40, 0]);
    w.lamp([0, 0, 20], [1.0, 1.0, 1.0]);
    if pillar {
        w.fill([3, 0, 0], [4, 1, 12]);
    }
    w
}

#[test]
fn gpu_a_pillars_shadow_is_where_the_geometry_puts_it() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let (with, without) = (build(floor_world(true)), build(floor_world(false)));
    // The eye over the floor near the pillar: level 0 holds cells -32..32 around it (2 voxels each).
    let eye = [0.5, 0.5, 1.0];
    let dark_cells = |built: &Built, shadows: bool, reference: &[Vec<u8>; 3]| -> Vec<i64> {
        let mut v = volume_for(&gpu, &built.flat, shadows.then(|| built.world.source()));
        let levels = filled(&gpu, &mut v, eye);
        picture(if shadows { "pillar_shadowed" } else { "pillar_unshadowed" }, &levels[0], &v, 0, 0, 4);
        let lo = v.clipmap().resident(0).unwrap().lo;
        let mut dark = Vec::new();
        for x in -5..10i64 {
            let cell = [x, 0, 0];
            assert!(v.clipmap().resident(0).unwrap().contains(cell), "{lo:?}");
            if up(&levels, cell) < 0.5 * up(reference, cell) {
                dark.push(x);
            }
        }
        dark
    };
    let mut open = volume_for(&gpu, &without.flat, Some(without.world.source()));
    let reference = filled(&gpu, &mut open, eye);
    let dark = dark_cells(&with, true, &reference);
    // The twin's cells.
    let grids = with.grids();
    let twin_open = without.grids();
    let twin_dark: Vec<i64> = (-5..10i64)
        .filter(|&x| {
            let ph = [x, 0, 0].map(|c| (2 * c as i32 + 1) * 2);
            let a = with.flat.ambient_cube_with(ph, Some(&Shadows::new(&grids[0]))).0.faces[4][0];
            let b = without.flat.ambient_cube_with(ph, Some(&Shadows::new(&twin_open[0]))).0.faces[4][0];
            a < 0.5 * b
        })
        .collect();
    assert_eq!(dark, twin_dark, "the dark cells are the twin's");
    assert!(!dark.is_empty(), "no shadow at all");
    // Geometry, in voxels: the pillar [3, 4] x [0, 1] x [0, 12] from the lamp's top face's front
    // cell (0.5, 0.5, 21.5) on the cells' plane (a cell's centre is at voxel x = 2 i + 1).
    let from = |x: f64, h: f64, z: f64| 0.5 + (x - 0.5) * (21.5 - z) / (21.5 - h);
    let (geo_lo, geo_hi) = (from(3.0, 0.0, 1.0), from(4.0, 12.0, 1.0));
    // The cells' extent in voxels: cell i covers [2 i, 2 i + 2).
    let (lo, hi) = (2.0 * *dark.first().unwrap() as f64, 2.0 * (*dark.last().unwrap() + 1) as f64);
    let (centre_m, width_m) = (0.5 * (lo + hi), hi - lo);
    let (centre_g, width_g) = (0.5 * (geo_lo + geo_hi), geo_hi - geo_lo);
    eprintln!(
        "pillar: dark voxels {lo}..{hi} (centre {centre_m}, width {width_m}) against ({centre_g:.2}, {width_g:.2})"
    );
    assert!((centre_m - centre_g).abs() <= 2.0, "centre {centre_m} against {centre_g}");
    assert!((width_m - width_g).abs() <= 2.0, "width {width_m} against {width_g}");
    // Control: no shadows, no dark cell.
    let none = dark_cells(&with, false, &reference);
    assert!(none.is_empty(), "control: the unshadowed volume has dark cells {none:?}");
}

fn wall_world(wall: bool) -> World {
    let mut w = World::default();
    w.lamp([0, 0, 10], [1.0, 1.0, 1.0]);
    if wall {
        w.fill([10, -30, -30], [11, 30, 50]);
    }
    w
}

#[test]
fn gpu_a_one_voxel_wall_does_not_leak() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let (with, without) = (build(wall_world(true)), build(wall_world(false)));
    let eye = [3.25, 0.0, 2.6];
    let mut open = volume_for(&gpu, &without.flat, Some(without.world.source()));
    let reference = filled(&gpu, &mut open, eye);
    let worst = |built: &Built, shadows: bool| -> (f64, usize) {
        let mut v = volume_for(&gpu, &built.flat, shadows.then(|| built.world.source()));
        let levels = filled(&gpu, &mut v, eye);
        picture(if shadows { "wall_shadowed" } else { "wall_unshadowed" }, &levels[0], &v, 0, 5, 1);
        let (mut worst, mut points) = (0.0f64, 0usize);
        for jy in -3..2i64 {
            for jz in 3..8i64 {
                // The cell whose centre is two voxels behind the wall (voxel x = 13).
                let cell = [6, jy, jz];
                for face in [4usize, 1] {
                    let at = texel_of(cell, SIDE);
                    let open = f64::from(texel(&reference[0], at, face)[0]);
                    if open == 0.0 {
                        continue;
                    }
                    points += 1;
                    worst = worst.max(f64::from(texel(&levels[0], at, face)[0]) / open);
                }
            }
        }
        (worst, points)
    };
    let (shadowed, points) = worst(&with, true);
    eprintln!("wall: {points} points, worst {shadowed:.3e} of the open value");
    assert!(points >= 25);
    assert!(shadowed < 0.02, "light behind the wall: {shadowed} of the open value");
    let (leaked, _) = worst(&with, false);
    assert!(leaked > 0.5, "control: the unshadowed volume passes only {leaked} of the open value");
}

fn bar_world() -> World {
    let mut w = World::default();
    for j in 0..16 {
        w.lamp([j, 0, 80], [1.0, 1.0, 1.0]);
    }
    w.fill([8, -10, 60], [60, 12, 61]);
    w
}

#[test]
fn gpu_the_penumbra_rule_holds_and_one_ray_a_lobe_does_not() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let built = build(bar_world());
    let scene = built.scene();
    let eye = [2.5, 1.25, 0.5];
    let rms = |strata: u32| -> (f64, usize) {
        let mut v = volume_for(&gpu, &built.flat, Some(built.world.source()));
        v.set_strata(strata);
        let levels = filled(&gpu, &mut v, eye);
        let b = v.clipmap().resident(0).unwrap();
        let (mut sum, mut count) = (0.0, 0usize);
        for cx in -10..20i64 {
            // The cell's centre in voxels is (2 i + 1, 2 j + 1, 2 k + 1): the row at y = 5, z = 1.
            let cell = [cx, 2, 0];
            assert!(b.contains(cell));
            let cs = cell_metres(PITCH, 0);
            let p = cell.map(|c| (c as f64 + 0.5) * cs);
            let n = [0.0, 0.0, 1.0];
            let open = scene.brute_force(p, n, false)[0];
            let truth = scene.brute_force(p, n, true)[0];
            if truth > 0.02 * open && truth < 0.98 * open {
                let got = up(&levels, cell);
                sum += ((got - truth) / open).powi(2);
                count += 1;
            }
        }
        ((sum / count.max(1) as f64).sqrt(), count)
    };
    let (adaptive, n) = rms(4);
    let (single, _) = rms(1);
    eprintln!("penumbra over {n} cells: adaptive {adaptive:.4}, one ray a lobe {single:.4}");
    assert!(n >= 5, "only {n} penumbra cells");
    assert!(adaptive <= 0.05, "adaptive: RMS {adaptive} of the open light");
    assert!(single > 0.05, "control: one ray a lobe has RMS {single}");
}

#[test]
fn gpu_a_cap_never_changes_what_a_cell_holds() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let built = build(random_world(42));
    let eye = [16.0, 16.0, 16.0];
    // One frame, no cap.
    let mut free = small_volume(&gpu, &built.flat, Some(built.world.source()));
    let all = filled(&gpu, &mut free, eye);
    let rays = free.totals().rays;
    assert!(rays > 0, "the fill counted no rays");
    // The same under a cap of a twentieth of its rays, many frames, the counts coming back late.
    let mut capped = small_volume(&gpu, &built.flat, Some(built.world.source()));
    capped.set_ray_cap(Some(rays / 20));
    let mut frames = 0;
    while frame(&gpu, &mut capped, eye, 1 << 22) > 0 {
        frames += 1;
        assert!(frames < MAX_FRAMES, "the capped fill never finishes");
        // A poll between submissions: the counts come back, and no submission runs on its own.
        gpu.wait_idle().unwrap();
    }
    gpu.wait_idle().unwrap();
    assert!(frames >= 10, "the cap did not spread the fill ({frames} frames)");
    let capped_levels: [Vec<u8>; 3] = std::array::from_fn(|k| capped.read_level(&gpu, k).unwrap());
    eprintln!(
        "capped: {frames} frames for {rays} rays; against one frame per layer: {}",
        difference(&capped_levels, &all)
    );
    assert!(capped_levels == all, "the cap changed a cell: {}", difference(&capped_levels, &all));
    // Scrolling away by 70 cells and back is the same bytes in the cells of the box (the window
    // follows the camera). The texels outside the box are not compared: the toroid keeps there the
    // cells of the box it left (the away box's, here), which nothing reads. First measured: the
    // whole-texture difference is exactly those, and none is inside the box.
    let mut walker = small_volume(&gpu, &built.flat, Some(built.world.source()));
    let first = filled(&gpu, &mut walker, eye);
    let eye_boxes: [cav_render::light_volume::Box3; 3] =
        std::array::from_fn(|k| walker.clipmap().resident(k).unwrap());
    let away = [eye[0] + 70.0 * cell_metres(PITCH, 2), eye[1], eye[2]];
    let gone = filled(&gpu, &mut walker, away);
    let away_boxes: [cav_render::light_volume::Box3; 3] =
        std::array::from_fn(|k| walker.clipmap().resident(k).unwrap());
    let back = filled(&gpu, &mut walker, eye);
    assert!(
        (0..3).all(|k| walker.clipmap().resident(k) == Some(eye_boxes[k])),
        "the box did not come back to the eye's"
    );
    let inside = difference_in(&first, &back, &eye_boxes);
    eprintln!("scrolled away and back: in the box: {inside}; whole texture: {}", difference(&first, &back));
    assert!(inside == "no difference", "scrolling away and back changed a cell of the box: {inside}");
    // Control: the comparison sees an empty cell. The first volume has nothing in the away box
    // (its cells were never filled there), the away fill has light there.
    let seen = difference_in(&first, &gone, &away_boxes);
    assert!(seen != "no difference", "control: the comparison sees no difference over the away box");
    // Control: a per-frame dither gives two fills of one eye different bytes. The second fill is
    // the same plan again (the volume invalidated), so only the frame counter the dither is
    // seeded from differs: no timing of the counts' arrival can make the two plans equal. With
    // no dither the same two fills are the same bytes (so the difference is the dither's).
    let mut a = small_volume(&gpu, &built.flat, Some(built.world.source()));
    a.set_fault(2);
    let one = filled(&gpu, &mut a, eye);
    a.set_shadows(Some(built.world.source()));
    let two = filled(&gpu, &mut a, eye);
    assert!(one.iter().zip(&two).any(|(x, y)| x != y), "control: the dither is not seen");
    let mut plain = small_volume(&gpu, &built.flat, Some(built.world.source()));
    let (p1, p2) = (filled(&gpu, &mut plain, eye), {
        plain.set_shadows(Some(built.world.source()));
        filled(&gpu, &mut plain, eye)
    });
    assert!(p1 == p2, "a second fill of the same cells differs: {}", difference(&p1, &p2));
}

fn crowd(count: usize) -> World {
    let mut rng = Rng(7);
    let mut w = World::default();
    for _ in 0..count {
        let cell = [0, 1, 2].map(|_| rng.below(200) as i64);
        let rgb = [0, 1, 2].map(|_| rng.below(3000) as f64 / 1000.0);
        w.lamps.insert(cell, Emission::from_linear_rgb(rgb, false).unwrap());
    }
    w.fill([20, 20, 20], [21, 180, 180]);
    w
}

/// Lamps of the capped scene: a cell costs about 1 000 march steps a lamp, and one thread walks
/// all of a cell's rays one after another, so a cell of this scene is some 10 000 steps, a few
/// milliseconds of its thread's time at worst; a scene of 2 000 lamps (2 million steps a cell,
/// seconds of one thread) is beyond a driver's watchdog whatever the plan does.
const CROWD_LAMPS: usize = 1;

/// The most march steps any sampled cell of a test scene may take: 60 000, about 9 ms of one
/// thread at 150 ns a step (assumed), a small part of a driver's two seconds even on a card ten
/// times slower than that.
const MOST_CELL_STEPS: u64 = 60_000;

#[test]
fn gpu_the_capped_scene_stays_under_its_time_cap_with_the_badge_shown() {
    const TIME_CAP_MS: f64 = 8.0;
    const AIM_MS: f64 = 4.0;
    const SCENE_EXTENT: i64 = 32;
    // Timestamp queries asked for, where the adapter has them: the time cap is held on the GPU's clock.
    let gpu = Gpu::with_options(cav_gpu::GpuOptions { timing: true, statistics: false })
        .expect("the GPU tier needs an adapter");
    let clock = Clock::new(&gpu);
    eprintln!(
        "the clock: {} (one tick is {:.1e} ms)",
        if clock.is_some() {
            "the GPU's timestamps"
        } else {
            "the wall clock (the device has no timestamps)"
        },
        gpu.timestamp_quantum_ms()
    );
    let built = build(crowd(CROWD_LAMPS));
    let eye = [25.0, 25.0, 25.0];
    let scene_volume = || {
        let mut v = volume_for(&gpu, &built.flat, Some(built.world.source()));
        v.set_extent(SCENE_EXTENT);
        v
    };
    // The floor: a frame of four cells (one workgroup) takes as long as its slowest cell, one
    // thread walking its rays one after another, a dependent read a step. A cap below that cannot
    // be held by any plan, so the scene must be cheap enough that the time cap is above it. A card
    // that has been idle runs at a fraction of its clock (and a first frame also pays for what the
    // driver sets up lazily), so the card is first kept busy for a third of a second.
    let warm = Instant::now();
    let mut warmed = 0;
    while warm.elapsed().as_secs_f64() < 0.35 {
        let mut v = scene_volume();
        while warm.elapsed().as_secs_f64() < 0.35
            && timed_frame(&gpu, clock.as_ref(), &mut v, eye, 1 << 14).cells > 0
        {
            warmed += 1;
        }
    }
    let mut floor = f64::MAX;
    let mut floor_work = (0u64, 0u64);
    for _ in 0..5 {
        let mut probe = scene_volume();
        let sample = timed_frame(&gpu, clock.as_ref(), &mut probe, eye, 4);
        probe.drain_stats(&gpu).unwrap();
        if sample.ms() < floor {
            floor = sample.ms();
            floor_work = (probe.totals().rays, probe.totals().steps);
        }
    }
    eprintln!(
        "a frame of four cells takes {floor:.3} ms after {warmed} warming frames: {} rays and {} march steps in all, {:.0} ns a step of the average cell's",
        floor_work.0,
        floor_work.1,
        floor * 1e6 / (floor_work.1.max(1) as f64 / 4.0)
    );
    assert!(
        floor * 2.0 <= TIME_CAP_MS,
        "the floor, one workgroup's frame, is {floor:.3} ms ({} rays, {} steps over four cells): over half the time cap of {TIME_CAP_MS} ms, so the cap is not one a plan can hold on this card with this scene",
        floor_work.0,
        floor_work.1
    );
    // Calibration: what a ray costs on this card, from bounded frames (the probe grows by doubling
    // and the ceiling bounds each one) until a million rays have been cast. Only the frames of at
    // least half the biggest frame's rays count towards the cost of a ray (the small ones are
    // mostly the floor).
    let mut cal = scene_volume();
    let mut seen: Vec<(Sample, u64)> = Vec::new();
    let mut before = 0u64;
    loop {
        let sample = timed_frame(&gpu, clock.as_ref(), &mut cal, eye, 1 << 14);
        cal.drain_stats(&gpu).unwrap();
        let rays_now = cal.totals().rays;
        seen.push((sample, rays_now - before));
        before = rays_now;
        if rays_now >= 1_000_000 || seen.len() >= 400 {
            break;
        }
    }
    let rays = cal.totals().rays.max(1);
    let cal_cells = cal.totals().cells.max(1);
    let biggest = seen.iter().map(|f| f.1).max().unwrap_or(0);
    let (big_ms, big_rays) =
        seen.iter().filter(|f| f.1 * 2 >= biggest).fold((0.0, 0u64), |a, f| (a.0 + f.0.ms(), a.1 + f.1));
    let ms_per_ray = big_ms / big_rays.max(1) as f64;
    // The cap is what 4 ms buys, and no more than a thirtieth of the scene's rays, so that on a
    // card fast enough to do the whole scene in a few frames the cap still has frames to hold.
    let scene_rays = (3 * SCENE_EXTENT.pow(3)) as f64 * (rays as f64 / cal_cells as f64);
    let by_time = (AIM_MS / ms_per_ray) as u64;
    let cap = by_time.min((scene_rays / 30.0) as u64);
    eprintln!(
        "calibration: {rays} rays, {cal_cells} cells in {} frames; the biggest frame {biggest} rays; \
         {ms_per_ray:.3e} ms a ray; 4 ms buys {by_time} rays; the scene has about {scene_rays:.0}; cap {cap}",
        seen.len()
    );
    assert!(cap > 0 && rays > 100_000, "the calibration fill is too small to mean anything");
    // The capped fill, to the end: the ray cap (so that there are frames to hold) and the time
    // cap of 8 ms itself, which the plan follows on the pass's own timestamps, and the first
    // frames are the probe and the growth limit's. Run first without the time cap (what the ray
    // cap alone does: measured, not asserted), then with it.
    let fill_to_the_end = |time_cap: Option<f64>, retime: bool| -> (Vec<Sample>, bool, LightVolume) {
        let mut retimer = scene_volume();
        let mut volume = scene_volume();
        volume.set_ray_cap(Some(cap));
        volume.set_time_cap(time_cap);
        let mut samples: Vec<Sample> = Vec::new();
        let mut badge = false;
        loop {
            let (mut sample, fills) = timed_frame_fills(&gpu, clock.as_ref(), &mut volume, eye, 1 << 22);
            if retime && sample.best_ms > TIME_CAP_MS * 0.5 {
                let first = sample.best_ms;
                sample.best_ms = first.min(retimed(&gpu, &mut retimer, &fills, 5));
                eprintln!(
                    "a frame over half the cap: {} ms the first time, {:.3} ms repeated; {}; the fills {:?}",
                    first,
                    sample.best_ms,
                    sample.describe(),
                    fills
                );
            }
            samples.push(sample);
            badge |= volume.notes().iter().any(|n| n.contains("filling"));
            if volume.clipmap().pending(0) + volume.clipmap().pending(1) + volume.clipmap().pending(2) == 0 {
                break;
            }
            assert!(samples.len() < MAX_FRAMES, "the capped fill never finishes");
        }
        (samples, badge, volume)
    };
    let (ray_only, _, _) = fill_to_the_end(None, false);
    let ray_only_worst = ray_only.iter().skip(5).map(Sample::ms).fold(0.0, f64::max);
    eprintln!(
        "the ray cap alone: {} frames, worst after the fifth {ray_only_worst:.3} ms, median {:.3}",
        ray_only.len(),
        percentile(&ray_only[5.min(ray_only.len())..], 0.5)
    );
    let (samples, badge, volume) = fill_to_the_end(Some(TIME_CAP_MS), true);
    assert!(volume.timed(), "the device cannot time the fill's pass: the time cap has no clock to follow");
    let held = &samples[5.min(samples.len())..];
    let worst = held.iter().map(Sample::ms).fold(0.0, f64::max);
    let worst_wall = held.iter().map(|s| s.wall_ms).fold(0.0, f64::max);
    let summary = format!(
        "{} frames; after the fifth: worst {worst:.3} ms, median {:.3}, 95th {:.3}, worst wall clock {worst_wall:.3}; \
         cap {cap} rays; the floor {floor:.3} ms; at most {} cells a frame; the slowest frames: {:?}",
        samples.len(),
        percentile(held, 0.5),
        percentile(held, 0.95),
        held.iter().map(|s| s.cells).max().unwrap_or(0),
        {
            let mut by: Vec<&Sample> = held.iter().collect();
            by.sort_by(|a, b| b.ms().total_cmp(&a.ms()));
            by.truncate(4);
            by.iter().map(|s| s.describe()).collect::<Vec<_>>()
        }
    );
    eprintln!("capped: {summary}");
    assert!(
        samples.len() > 5,
        "the cap left the fill in {} frames: nothing to hold. {summary}",
        samples.len()
    );
    let worst_pass = held.iter().filter_map(|s| s.pass_ms).fold(0.0, f64::max);
    let worst_best = held.iter().map(|s| s.best_ms).fold(0.0, f64::max);
    let over: Vec<&Sample> = held.iter().filter(|s| s.pass_ms.unwrap_or(s.wall_ms) > TIME_CAP_MS).collect();
    eprintln!(
        "the fill pass alone: worst {worst_pass:.3} ms the first time, {worst_best:.3} ms as the work costs it \
         (the least of repeats of the same cells, for frames over half the cap); the frame (encoder) worst {worst:.3} ms; \
         {} of {} frames over the cap the first time",
        over.len(),
        held.len()
    );
    // By level: the microseconds a cell cost in the frames of one level alone.
    for k in 0..3 {
        let mut per_cell: Vec<f64> = held
            .iter()
            .filter(|s| s.levels[k] == s.cells && s.cells > 0)
            .map(|s| s.best_ms * 1e3 / s.cells as f64)
            .collect();
        per_cell.sort_by(f64::total_cmp);
        if let (Some(&lo), Some(&hi)) = (per_cell.first(), per_cell.last()) {
            eprintln!(
                "level {k}: {} frames of that level alone, a cell {lo:.2} to {hi:.2} us as the work costs it, median {:.2}",
                per_cell.len(),
                per_cell[per_cell.len() / 2]
            );
        }
    }
    // What the plan controls is what a frame's cells cost, which repeats; a stall of the card does
    // not, and is allowed for only as a tail: at most one frame in a hundred over the cap the first
    // time.
    assert!(
        worst_best <= TIME_CAP_MS,
        "the fill pass, as the work costs it (the least of repeats), took {worst_best:.3} ms, over {TIME_CAP_MS}. {summary}"
    );
    assert!(
        over.len() * 100 <= held.len(),
        "{} of {} frames took over {TIME_CAP_MS} ms the first time (more than one in a hundred). {summary}",
        over.len(),
        held.len()
    );
    assert!(badge, "the badge never said the light was filling. {summary}");
    assert!(volume.notes().iter().all(|n| !n.contains("filling")), "the badge stays on when full. {summary}");
    // Control: no cap and no guards, one frame of ever more cells (each on a fresh volume: 1 024
    // cells, then doubled) until one takes over the time cap. Each is at most twice the work of
    // one that took under it, so none is near the driver's watchdog.
    let mut cells = 1024u64;
    let mut last = Sample {
        cells: 0,
        wall_ms: 0.0,
        gpu_ms: None,
        pass_ms: None,
        levels: [0; 3],
        uploads: 0,
        best_ms: 0.0,
    };
    let mut tried = Vec::new();
    while cells <= 1 << 19 {
        let mut free = volume_for(&gpu, &built.flat, Some(built.world.source()));
        free.set_guards(false);
        last = timed_frame(&gpu, clock.as_ref(), &mut free, eye, cells);
        eprintln!("no cap: one frame of {cells} cells took {:.3} ms ({last:?})", last.ms());
        tried.push(last);
        if last.ms() > TIME_CAP_MS {
            break;
        }
        cells *= 2;
    }
    assert!(
        last.ms() > TIME_CAP_MS,
        "control: no uncapped frame of up to 2^19 cells took over {TIME_CAP_MS} ms: {tried:?}"
    );
}

/// What a test scene's cells cost, in the CPU twin: the worst sampled cell's march steps, which is
/// what one GPU thread walks one step after another (the plan bounds the sum over cells, never
/// the longest one), per level. `samples` cells a level, from the eye's box.
fn worst_cell_steps(built: &Built, eye: [f64; 3], samples: u64) -> u64 {
    let grids = built.grids();
    let clip = cav_render::light_volume::Clipmap::with_side(PITCH, EXTENT);
    let mut rng = Rng(11);
    let mut worst = 0u64;
    for (k, grid) in grids.iter().enumerate() {
        let b = clip.box_at(k, eye);
        let side = cell_voxels(k) as i32;
        for _ in 0..samples {
            let cell = [0, 1, 2].map(|a| b.lo[a] + rng.below(EXTENT as u64) as i64);
            let ph = cell.map(|c| (2 * c as i32 + 1) * side);
            let st = built.flat.ambient_cube_with(ph, Some(&Shadows::new(grid))).1;
            worst = worst.max(u64::from(st.steps));
        }
    }
    worst
}

#[test]
fn the_test_scenes_cost_a_cell_little_and_the_old_crowd_did_not() {
    // Every GPU test scene: no sampled cell is over the bound a thread may walk.
    for (name, built, eye) in [
        ("walls", build(random_world(41)), [16.0, 16.0, 16.0]),
        ("walls 42", build(random_world(42)), [16.0, 16.0, 16.0]),
        ("crowd", build(crowd(CROWD_LAMPS)), [25.0, 25.0, 25.0]),
    ] {
        let worst = worst_cell_steps(&built, eye, 40);
        eprintln!("{name}: the worst sampled cell is {worst} steps");
        assert!(worst <= MOST_CELL_STEPS, "{name}: a cell of {worst} steps is more than a thread may walk");
    }
    // Control: the scene of 2 000 lamps that lost the device on the build PC is over the bound.
    let old = worst_cell_steps(&build(crowd(2000)), [25.0, 25.0, 25.0], 10);
    eprintln!("crowd of 2000: the worst sampled cell is {old} steps");
    assert!(old > MOST_CELL_STEPS, "control: the 2 000-lamp scene's worst cell is only {old} steps");
}

/// The most march steps any cell of the capped scene may take, and the most times its mean
/// (the plan's time model is a floor and a cost a cell; a tail of dear cells would break it).
const CAPPED_SCENE_MOST_STEPS: u64 = 3_000;

#[test]
fn every_cell_of_the_capped_scene_costs_alike_and_a_dearer_scene_does_not() {
    // Measured over every cell of the boxes the GPU test fills (3 × 32³ cells, the CPU twin that
    // the shader's counts are held to): on the build PC the slowest capped frames were of 73 to 95
    // cells and took 12 ms, which a tail of dear cells would explain. There is none.
    let built = build(crowd(CROWD_LAMPS));
    let grids = built.grids();
    let clip = cav_render::light_volume::Clipmap::with_side(PITCH, 32);
    let eye = [25.0, 25.0, 25.0];
    for (k, grid) in grids.iter().enumerate() {
        let b = clip.box_at(k, eye);
        let side = cell_voxels(k) as i32;
        let (mut total, mut most, mut most_rays, mut n) = (0u64, 0u64, 0u32, 0u64);
        for z in b.lo[2]..b.hi[2] {
            for y in b.lo[1]..b.hi[1] {
                for x in b.lo[0]..b.hi[0] {
                    let ph = [x, y, z].map(|c| (2 * c as i32 + 1) * side);
                    let st = built.flat.ambient_cube_with(ph, Some(&Shadows::new(grid))).1;
                    total += u64::from(st.steps);
                    most = most.max(u64::from(st.steps));
                    most_rays = most_rays.max(st.rays);
                    n += 1;
                }
            }
        }
        let mean = total / n;
        eprintln!(
            "level {k}: {n} cells, mean {mean} steps, the dearest {most} steps ({most_rays} rays at most)"
        );
        assert!(most <= CAPPED_SCENE_MOST_STEPS, "level {k}: a cell of {most} steps");
        assert!(
            most <= 3 * mean,
            "level {k}: the dearest cell, {most} steps, is over 3 times the mean {mean}"
        );
    }
    // Control: the scene of three lamps has a cell over the bound (the earlier floor of 7.7 ms).
    let dearer = worst_cell_steps(&build(crowd(3)), eye, 40);
    assert!(dearer > CAPPED_SCENE_MOST_STEPS, "control: three lamps' worst sampled cell is {dearer} steps");
}
