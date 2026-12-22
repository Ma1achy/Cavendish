//! TASK-S21-06, the GPU half: a pane's look decides whether the world's emitters light it. The GPU
//! tier: `cargo xtask gpu`; the test has `gpu_` in its name. Not run in the cloud (no adapter): the
//! coordinator runs it on the owner's PC. Pass criteria, written before any run:
//!
//! 1. **The data look ignores the emitters.** A lit cube beside a lamp, the light volume filled and
//!    attached to the world, drawn (a) with no look chosen, (b) in the data look, (c) with the
//!    volume never attached: the three pictures are **byte for byte equal**.
//! 2. **A look with the emitter layer shows them.** The same scene in that look (the beauty look less its
//!    daylight layer, TASK-S21-02) differs from (a) in at
//!    least 200 pixels, none of them darker (light only adds), and the difference is on the face
//!    the lamp is beside (the left half of the picture holds all of it). *Control:* a draw that
//!    ignored the look (criterion 1 failing) or a beauty look that did nothing (criterion 2's count
//!    of zero) fails these two.
//! 3. **The scene's look is the pane's default, and a pane's own wins.** A scene in that
//!    look with a pane that chose nothing is byte for byte the beauty picture of 2; the same scene
//!    with the pane in the data look is the picture of 1.
//! 4. **A flat draw has no light to add to.** The flat style in the beauty look equals the flat
//!    style in the data look, byte for byte.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::voxel::emitter::Emission;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_render::light_volume::LightVolume;
use cav_render::{Frame, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::{LightParams, LightScene};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

const PITCH: f64 = 0.25;
const SIZE: [u32; 2] = [320, 180];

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

/// One full chunk (8 m across at 25 cm) at the grid's origin.
fn cube_frame() -> WorldFrame {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: vec![[200, 100, 50]],
        ring: 16,
        levels: 1,
        world: 99,
        ..WorldFrame::default()
    };
    let cells = ChunkCells {
        key,
        leaves: vec![cav_core::voxel::Leaf { key: 0, level: 5, count: 1, material: 0 }],
        palette: vec![0],
    };
    frame.chunks_mut().insert(key, Arc::new(cells));
    frame
}

fn view(style: DrawStyle, look: Option<LookSpec>) -> ViewSpec {
    let mut v = ViewSpec::framing(&SceneSpec::room(), NamedView::Iso, Projection::Perspective, style);
    v.target = [0.0; 3];
    v.yaw = 225.0;
    v.pitch = 25.0;
    v.distance = 14.0;
    v.look = look;
    v
}

fn eye_of(v: &ViewSpec) -> [f64; 3] {
    let (to_eye, _, _) = v.basis();
    [0, 1, 2].map(|a| v.target[a] + v.distance * to_eye[a])
}

/// The picture of `view` over the cube, with the light volume attached or not.
fn picture(
    gpu: &Gpu,
    renderer: &Renderer,
    volume: Option<&LightVolume>,
    scene: &SceneSpec,
    view: &ViewSpec,
) -> Vec<u8> {
    {
        let (_, world) = renderer.world_parts();
        let mut world = world.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        world.set_light(volume.map(|v| v.fetch_group().clone()));
    }
    let frame = cube_frame();
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(&frame),
        lod: None,
    };
    renderer.render_rgba(gpu, frame, SIZE).unwrap()
}

#[test]
fn gpu_the_look_decides_whether_the_emitters_light_the_world() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.array.towers.clear();
    // A lamp 1 m west of the cube, 2 m north and 2 m up: it lights the cube's west face.
    let mut cells = BTreeMap::new();
    cells.insert([-4, 8, 8], Emission::from_linear_rgb([60.0, 60.0, 60.0], false).unwrap());
    let field = Lamps(cells);
    let chunks: Vec<ChunkKey> =
        field.0.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    let tree = EmitterTree::build(&field, &chunks, 4, 1).unwrap();
    let light = LightScene::new(
        &field,
        &tree,
        None,
        LightParams { shadows: false, ..LightParams::new(PITCH, [0.0; 3]) },
    )
    .unwrap();
    let mut volume = LightVolume::new(&gpu, PITCH);
    volume.set_scene(&gpu, &light.flatten()).unwrap();
    let eye = eye_of(&view(DrawStyle::Shaded, None));
    let mut settled = false;
    for _ in 0..64 {
        let mut encoder =
            gpu.device.create_command_encoder(&cav_gpu::wgpu::CommandEncoderDescriptor::default());
        let fills = volume.update(&gpu, &mut encoder, eye, 1 << 22, &|_, _| false);
        gpu.queue.submit([encoder.finish()]);
        if fills.is_empty() {
            settled = true;
            break;
        }
    }
    assert!(settled, "the light volume must finish filling all three levels");
    volume.set_fetch(&gpu, &volume.fetch_for([0.0; 3]));
    gpu.wait_idle().unwrap();

    // 1. The data look ignores the emitters.
    let chosen_nothing = picture(&gpu, &renderer, Some(&volume), &scene, &view(DrawStyle::Shaded, None));
    let data =
        picture(&gpu, &renderer, Some(&volume), &scene, &view(DrawStyle::Shaded, Some(LookSpec::data())));
    let never_attached = picture(&gpu, &renderer, None, &scene, &view(DrawStyle::Shaded, None));
    assert_eq!(chosen_nothing, never_attached, "no look chosen: the volume must not light the world");
    assert_eq!(data, never_attached, "the data look must be the picture of a world without emitters");

    // 2. A look with the emitter layer shows them, and only adds. (The emitter layer alone: the
    // beauty look also has the daylight layer of TASK-S21-02, which shifts every colour and is
    // held by `gpu_daylight.rs`.)
    let emitters = LookSpec { emitter_light: true, ..LookSpec::data() };
    let beauty = picture(&gpu, &renderer, Some(&volume), &scene, &view(DrawStyle::Shaded, Some(emitters)));
    let (mut changed, mut darker, mut right_half) = (0, 0, 0);
    for (i, (b, a)) in
        beauty.as_chunks::<4>().0.iter().zip(chosen_nothing.as_chunks::<4>().0.iter()).enumerate()
    {
        if b[..3] != a[..3] {
            changed += 1;
            right_half += usize::from(i % SIZE[0] as usize >= SIZE[0] as usize / 2);
        }
        darker += usize::from((0..3).any(|c| b[c] < a[c]));
    }
    eprintln!(
        "beauty differs from the data look in {changed} pixels ({right_half} in the right half), {darker} darker"
    );
    assert_eq!(right_half, 0, "the lamp is on the left; no pixel on the right half should change");
    assert!(changed >= 200, "the beauty look must show the lamp's light: {changed} pixels differ");
    assert_eq!(darker, 0, "light only adds");

    // 3. The scene's look is the pane's default; a pane's own look wins.
    let mut lit_scene = scene.clone();
    lit_scene.look = emitters;
    let follows = picture(&gpu, &renderer, Some(&volume), &lit_scene, &view(DrawStyle::Shaded, None));
    assert_eq!(follows, beauty, "a pane with no look follows the scene's");
    let own =
        picture(&gpu, &renderer, Some(&volume), &lit_scene, &view(DrawStyle::Shaded, Some(LookSpec::data())));
    assert_eq!(own, never_attached, "a pane's own look wins over the scene's");

    // 4. A flat draw has no light to add to.
    let flat_beauty =
        picture(&gpu, &renderer, Some(&volume), &scene, &view(DrawStyle::Flat, Some(LookSpec::beauty())));
    let flat_data =
        picture(&gpu, &renderer, Some(&volume), &scene, &view(DrawStyle::Flat, Some(LookSpec::data())));
    assert_eq!(flat_beauty, flat_data);
}
