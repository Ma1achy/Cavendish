//! TASK-S21-02, the GPU half: the beauty look's daylight layer (sun and sky light in linear light,
//! the neutral tone curve, distance fog to the sky colour) is drawn as `cav_render::daylight` says,
//! and the data look is the picture it was. The GPU tier: `cargo xtask gpu`; each test has `gpu_`
//! in its name. Not run in the cloud (no adapter): the coordinator runs it on the owner's PC.
//!
//! One cube, 8 m across, seen from five sides by a camera 10 m from its middle, so the middle
//! pixel is the middle of one face and 6 m from the eye. Pass criteria, written before any run:
//!
//! 1. **The data look is today's picture.** The middle pixel of each face in the data look, and in
//!    no look at all, is the old key light `base · (0.38 + 0.62 max(n·l, 0))` encoded to sRGB,
//!    to ±1 of 255; the two pictures are byte for byte equal; the sky row is the style's own
//!    background. *Control:* the beauty look's pixel is more than 8 levels from it in a channel.
//! 2. **The beauty look is the CPU twin.** Each face's middle pixel equals
//!    `Daylight::BEAUTY.shade(albedo, n, 6 m)` encoded, to ±2 of 255, and no two of the five faces
//!    share a pixel but the two the sun does not reach (east and north, the ambient alone). *Control:* a beauty look with the layer
//!    off (`emitter_light` alone) is the data picture, byte for byte.
//! 3. **The fog is the twin's.** With the density raised to 0.1 per metre the middle pixel of a
//!    face is the twin's at that density, to ±2; *control:* with density 0 it is not (more than
//!    10 levels apart in a channel).
//! 4. **The far end is the sky.** With the density at 5 per metre the face's middle pixel is the
//!    sky row's pixel to ±2, and the sky row is the horizon colour encoded to ±1.
//! 5. **A flat draw has no light to add to.** The flat style in the beauty look equals the flat
//!    style in the data look, byte for byte.

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_render::daylight::Daylight;
use cav_render::{Frame, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

const PITCH: f64 = 0.25;
const SIZE: [u32; 2] = [320, 180];
/// The cube's palette colour, sRGB bytes.
const ALBEDO: [u8; 3] = [200, 100, 50];
/// From the camera to the face's middle: 10 m to the cube's middle less half its side.
const DISTANCE: f32 = 6.0;

/// One full chunk (8 m across at 25 cm) at the grid's origin.
fn cube_frame() -> WorldFrame {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: vec![ALBEDO],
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
    frame.chunks.insert(key, Arc::new(cells));
    frame
}

/// The five faces, each seen from outside by its named view: `(view, the face's normal)`.
const FACES: [(NamedView, [f32; 3]); 5] = [
    (NamedView::Top, [0.0, 0.0, 1.0]),
    (NamedView::East, [1.0, 0.0, 0.0]),
    (NamedView::West, [-1.0, 0.0, 0.0]),
    (NamedView::North, [0.0, 1.0, 0.0]),
    (NamedView::South, [0.0, -1.0, 0.0]),
];

fn view(face: NamedView, style: DrawStyle, look: Option<LookSpec>) -> ViewSpec {
    let mut v = ViewSpec::framing(&SceneSpec::room(), face, Projection::Perspective, style);
    v.target = [4.0, 4.0, 4.0];
    v.distance = 10.0;
    v.look = look;
    v
}

fn picture(gpu: &Gpu, renderer: &Renderer, view: &ViewSpec) -> Vec<u8> {
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.array.towers.clear();
    let world = cube_frame();
    let frame = Frame {
        scene: &scene,
        view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(&world),
        lod: None,
    };
    renderer.render_rgba(gpu, frame, SIZE).unwrap()
}

/// The pixel at `(x, y)` as three bytes.
fn pixel(picture: &[u8], x: u32, y: u32) -> [u8; 3] {
    let i = ((y * SIZE[0] + x) * 4) as usize;
    [picture[i], picture[i + 1], picture[i + 2]]
}

fn middle(picture: &[u8]) -> [u8; 3] {
    pixel(picture, SIZE[0] / 2, SIZE[1] / 2)
}

/// A pixel in the top row, far above the horizon: sky, never the cube or the ground.
fn sky(picture: &[u8]) -> [u8; 3] {
    pixel(picture, 2, 2)
}

fn decode(byte: u8) -> f32 {
    let v = f32::from(byte) / 255.0;
    if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn encode(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

fn encode3(c: [f32; 3]) -> [u8; 3] {
    c.map(encode)
}

fn within(a: [u8; 3], b: [u8; 3], tolerance: u8) -> bool {
    (0..3).all(|i| a[i].abs_diff(b[i]) <= tolerance)
}

fn farthest(a: [u8; 3], b: [u8; 3]) -> u8 {
    (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap()
}

fn set_daylight(renderer: &Renderer, daylight: Daylight) {
    let (_, world) = renderer.world_parts();
    world.lock().unwrap_or_else(std::sync::PoisonError::into_inner).daylight = daylight;
}

#[test]
fn gpu_the_data_look_is_the_picture_it_was() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let albedo = ALBEDO.map(decode);
    for (named, normal) in FACES {
        let none = picture(&gpu, &renderer, &view(named, DrawStyle::Shaded, None));
        let data = picture(&gpu, &renderer, &view(named, DrawStyle::Shaded, Some(LookSpec::data())));
        assert_eq!(none, data, "{named:?}: no look and the data look are one picture");
        // The old key light, on the CPU: the criterion's anchor.
        let key = [-0.45f32, -0.55, 0.70];
        let len = key.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cos = (0..3).map(|i| normal[i] * key[i] / len).sum::<f32>().max(0.0);
        let want = encode3(albedo.map(|a| a * (0.38 + 0.62 * cos)));
        assert!(
            within(middle(&data), want, 1),
            "{named:?}: {:?} against the old key light {want:?}",
            middle(&data)
        );
        // Control: the beauty look is not that.
        let beauty = picture(&gpu, &renderer, &view(named, DrawStyle::Shaded, Some(LookSpec::beauty())));
        assert!(farthest(middle(&beauty), want) > 8, "{named:?}: the beauty look must move the colour");
    }
    // The sky row of the data look is the style's background, not the horizon.
    let side = picture(&gpu, &renderer, &view(NamedView::East, DrawStyle::Shaded, Some(LookSpec::data())));
    assert!(farthest(sky(&side), encode3(Daylight::BEAUTY.horizon)) > 8, "{:?}", sky(&side));
}

#[test]
fn gpu_the_beauty_look_is_the_cpu_twin() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    set_daylight(&renderer, Daylight::BEAUTY);
    let albedo = ALBEDO.map(decode);
    let mut seen = Vec::new();
    for (named, normal) in FACES {
        let beauty = picture(&gpu, &renderer, &view(named, DrawStyle::Shaded, Some(LookSpec::beauty())));
        let want = encode3(Daylight::BEAUTY.shade(albedo, normal, DISTANCE));
        assert!(
            within(middle(&beauty), want, 2),
            "{named:?}: {:?} against the twin {want:?}",
            middle(&beauty)
        );
        seen.push(middle(&beauty));
        // Control: the layer off (the emitters alone) is the data picture, byte for byte.
        let emitters = LookSpec { emitter_light: true, ..LookSpec::data() };
        let off = picture(&gpu, &renderer, &view(named, DrawStyle::Shaded, Some(emitters)));
        let data = picture(&gpu, &renderer, &view(named, DrawStyle::Shaded, Some(LookSpec::data())));
        assert_eq!(off, data, "{named:?}: without the layer the picture is the data look's");
    }
    // The faces tell apart by the sun and the sky, except the two the sun does not reach (east,
    // +x, and north, +y: both turned from it and level), which have the ambient alone, equal.
    for i in 0..seen.len() {
        for j in i + 1..seen.len() {
            let ambient_pair = (i, j) == (1, 3);
            assert_eq!(seen[i] == seen[j], ambient_pair, "faces {i} and {j}: {:?} {:?}", seen[i], seen[j]);
        }
    }
    // 5. A flat draw has no light to add to.
    let flat_beauty =
        picture(&gpu, &renderer, &view(NamedView::Iso, DrawStyle::Flat, Some(LookSpec::beauty())));
    let flat_data = picture(&gpu, &renderer, &view(NamedView::Iso, DrawStyle::Flat, Some(LookSpec::data())));
    assert_eq!(flat_beauty, flat_data);
}

#[test]
fn gpu_the_fog_fades_to_the_sky() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let albedo = ALBEDO.map(decode);
    let normal = [1.0, 0.0, 0.0];
    let east = view(NamedView::East, DrawStyle::Shaded, Some(LookSpec::beauty()));

    // 3. The twin's fog; control: none.
    let misty = Daylight { fog_density: 0.1, ..Daylight::BEAUTY };
    set_daylight(&renderer, misty);
    let fogged = picture(&gpu, &renderer, &east);
    let want = encode3(misty.shade(albedo, normal, DISTANCE));
    assert!(within(middle(&fogged), want, 2), "{:?} against the twin {want:?}", middle(&fogged));
    set_daylight(&renderer, Daylight { fog_density: 0.0, ..Daylight::BEAUTY });
    let clear = picture(&gpu, &renderer, &east);
    assert!(farthest(middle(&clear), middle(&fogged)) > 10, "the fog must change the colour");

    // 4. The far end is the sky: a face in a thick fog is the sky row's colour, which is the
    // horizon's.
    set_daylight(&renderer, Daylight { fog_density: 5.0, ..Daylight::BEAUTY });
    let thick = picture(&gpu, &renderer, &east);
    assert!(within(sky(&thick), encode3(Daylight::BEAUTY.horizon), 1), "{:?}", sky(&thick));
    assert!(within(middle(&thick), sky(&thick), 2), "{:?} against the sky {:?}", middle(&thick), sky(&thick));
}

/// The pixel's tangent from the middle, horizontally, in a 320 × 180 picture of the camera
/// (`FOV_Y_DEGREES` high, `FRAMING_ASPECT` or wider): `ndc · slope · aspect`.
fn horizontal_tangent(x: u32) -> f32 {
    let ndc = (x as f32 + 0.5) / (SIZE[0] as f32 / 2.0) - 1.0;
    let slope = (0.5 * cav_sim::FOV_Y_DEGREES).to_radians().tan() as f32;
    ndc * slope * (SIZE[0] as f32 / SIZE[1] as f32)
}

/// The fog's distance is the eye's in perspective and the depth in an orthographic view
/// (TASK-S21-02 review, M2). Pass criterion, before any run: at density 0.2 an off-centre pixel
/// of the east face (x = 288 in perspective, 240 in orthographic, both on the 8 m face) is the
/// twin's at `6 √(1 + tan²θ)` metres in perspective and at 6 m in orthographic, to ±2 of 255.
/// *Controls:* in each, the other distance's twin is more than 3 levels off (about 6 and 5 by
/// arithmetic), so a shader that took the wrong distance for either projection fails.
#[test]
fn gpu_the_fog_distance_is_the_eyes_in_perspective_and_the_depth_in_orthographic() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let misty = Daylight { fog_density: 0.2, ..Daylight::BEAUTY };
    set_daylight(&renderer, misty);
    let albedo = ALBEDO.map(decode);
    let normal = [1.0, 0.0, 0.0];
    let twin = |distance: f32| encode3(misty.shade(albedo, normal, distance));

    let east = view(NamedView::East, DrawStyle::Shaded, Some(LookSpec::beauty()));
    let persp = picture(&gpu, &renderer, &east);
    let x = 288;
    let tangent = horizontal_tangent(x);
    let along_the_ray = DISTANCE * (1.0 + tangent * tangent).sqrt();
    let got = pixel(&persp, x, SIZE[1] / 2);
    assert!(
        within(got, twin(along_the_ray), 2),
        "{got:?} against the twin at {along_the_ray} m {:?}",
        twin(along_the_ray)
    );
    assert!(farthest(got, twin(DISTANCE)) > 3, "{got:?}: the depth's twin must be told apart");

    let mut ortho = view(NamedView::East, DrawStyle::Shaded, Some(LookSpec::beauty()));
    ortho.projection = Projection::Orthographic;
    let flat = picture(&gpu, &renderer, &ortho);
    let x = 240;
    let got = pixel(&flat, x, SIZE[1] / 2);
    assert!(within(got, twin(DISTANCE), 2), "{got:?} against the twin at the depth {:?}", twin(DISTANCE));
    // The control distance: the eye's, from the lateral offset of an orthographic pixel (the
    // half-width of the view is `distance · slope · aspect`).
    let slope = (0.5 * cav_sim::FOV_Y_DEGREES).to_radians().tan() as f32;
    let ndc = (x as f32 + 0.5) / (SIZE[0] as f32 / 2.0) - 1.0;
    let lateral = ndc * 10.0 * slope * (SIZE[0] as f32 / SIZE[1] as f32);
    let eyes = (DISTANCE * DISTANCE + lateral * lateral).sqrt();
    assert!(farthest(got, twin(eyes)) > 3, "{got:?}: the eye's twin ({eyes} m) must be told apart");
}
