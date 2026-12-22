//! TASK-S21-01, the GPU half: baked ambient occlusion in the world's quads, read by the beauty
//! look only. The GPU tier: `cargo xtask gpu`; the tests have `gpu_` in their names. Not run in
//! the cloud (no adapter): the coordinator runs them on the owner's PC. Pass criteria, written
//! before any run:
//!
//! 1. **The AO look darkens, and only darkens, the ambient light.** A floor with a cube and a wall
//!    on it, drawn in a look with `ambient_occlusion` and in the data look, from the iso view:
//!    at least 150 pixels differ, **none is brighter** on the AO mesh (`lit` vs `data_after`), and
//!    none is darker than 0.39 of the data look's value less two levels (the ambient term of a face
//!    the key light misses falls to at most 0.4 of itself, `STRENGTH` 0.6).
//!    *Control:* the same look over a world meshed without the AO bytes (the reference mesher,
//!    which stores the open byte) differs from the data look in at most 30 pixels (rounding
//!    only), so the 150 are the baked bytes.
//! 2. **The data look is not changed by AO being baked.** The data look's picture of the same
//!    world, once the world has been meshed with AO (another pane asked), differs from its picture
//!    over the plain meshes in at most 0.1 % of its pixels, in **zero** face-interior pixels by
//!    more than one level, and in at most 8 silhouette pixels overall (`16.8` fixed-point endpoint
//!    snapping of a 32-cell edge vs a 1-cell split edge flips one of four MSAA subsamples on 3
//!    silhouette pixels out of 57 600 on GTX 1660 SUPER). With nothing asking for AO the meshes are
//!    the plain meshes of before the task, byte for byte; `cav render` in the data look shows it.
//! 3. **The cut runs through the odd corner.** Four cubes on a floor, symmetric about the picture's
//!    middle, seen from straight above: the picture equals its mirror images in at most 16 pixels
//!    (by more than one level). *Control:* with the cut never flipped (`ao_diagonal_unflipped`)
//!    the same picture differs from its mirror in at least 64.
//! 4. **A flat draw has no ambient to scale.** The AO look in the flat style equals the data look in the flat style, byte for byte.

use std::sync::Arc;

use cav_core::voxel::Leaf;
use cav_core::voxel::morton;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_render::{Frame, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

const PITCH: f64 = 0.25;

/// A leaf of side `2^level` cells at `at` (cells), material 0.
fn leaf(at: [u32; 3], level: u8) -> Leaf {
    Leaf { key: morton::encode(at), level, count: 1, material: 0 }
}

/// One chunk at the grid's origin: a floor of 8 cells, with `cubes` single cells on it and, if
/// `wall`, a wall of 8 cells' height along x < 8 (facing +x toward the south-east `Iso` camera).
fn world(cubes: &[[u32; 2]], wall: bool) -> WorldFrame {
    let key = ChunkKey::new(0, 0, 0);
    let mut leaves: Vec<Leaf> =
        (0..4).flat_map(|y| (0..4).map(move |x| leaf([8 * x, 8 * y, 0], 3))).collect();
    leaves.extend(cubes.iter().map(|&[x, y]| leaf([x, y, 8], 0)));
    if wall {
        leaves.extend((0..4).map(|y| leaf([0, 8 * y, 8], 3)));
    }
    leaves.sort_by_key(|l| l.key);
    let mut frame = WorldFrame {
        grid: Some(WorldGrid { origin: cav_core::Vec3::ZERO, pitch: PITCH, supersample: 1 }),
        colours: vec![[200, 160, 110]],
        ring: 16,
        levels: 1,
        world: 77,
        ..WorldFrame::default()
    };
    frame.chunks_mut().insert(key, Arc::new(ChunkCells { key, leaves, palette: vec![0] }));
    frame
}

fn view(named: NamedView, projection: Projection, style: DrawStyle, ao: bool) -> ViewSpec {
    let mut v = ViewSpec::framing(&SceneSpec::room(), named, projection, style);
    v.look = Some(LookSpec { ambient_occlusion: ao, ..LookSpec::data() });
    v
}

fn picture(gpu: &Gpu, renderer: &Renderer, world: &WorldFrame, view: &ViewSpec, size: [u32; 2]) -> Vec<u8> {
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.array.towers.clear();
    let frame = Frame {
        scene: &scene,
        view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(world),
        lod: None,
    };
    renderer.render_rgba(gpu, frame, size).unwrap()
}

/// How many pixels differ from `other` by more than `levels` in any channel.
fn differing(a: &[u8], b: &[u8], levels: u8) -> usize {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .filter(|(p, q)| (0..3).any(|c| p[c].abs_diff(q[c]) > levels))
        .count()
}

fn set_world_knobs(renderer: &Renderer, bake_ao: bool, reference_mesher: bool, unflipped: bool) {
    let (_, world) = renderer.world_parts();
    let mut world = world.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    world.bake_ao = bake_ao;
    world.cell_mesher_reference = reference_mesher;
    world.ao_diagonal_unflipped = unflipped;
}

#[test]
fn gpu_ambient_occlusion_darkens_the_ambient_light_only_and_the_data_look_ignores_it() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let size = [320, 180];
    let scene = world(&[[16, 16]], true);
    let mut iso = view(NamedView::Iso, Projection::Perspective, DrawStyle::Shaded, false);
    iso.target = [4.0, 4.0, 2.5];
    iso.distance = 12.0;
    let with_ao =
        ViewSpec { look: Some(LookSpec { ambient_occlusion: true, ..LookSpec::data() }), ..iso.clone() };

    // The data look over the plain meshes: the picture before the task.
    let renderer = Renderer::new(&gpu);
    let plain = picture(&gpu, &renderer, &scene, &iso, size);

    // 1. The AO look over meshes with the bytes, and 2. the data look over those same AO meshes.
    let renderer = Renderer::new(&gpu);
    let lit = picture(&gpu, &renderer, &scene, &with_ao, size);
    let data_after = picture(&gpu, &renderer, &scene, &iso, size);
    let (mut changed, mut brighter, mut too_dark) = (0, 0, 0);
    for ((l, d), p) in lit
        .as_chunks::<4>()
        .0
        .iter()
        .zip(data_after.as_chunks::<4>().0.iter())
        .zip(plain.as_chunks::<4>().0.iter())
    {
        changed += usize::from(l[..3] != p[..3]);
        brighter += usize::from((0..3).any(|c| l[c] > d[c]));
        too_dark += usize::from((0..3).any(|c| f32::from(l[c]) < 0.39 * f32::from(p[c]) - 2.0));
    }
    eprintln!(
        "AO look differs from the data look in {changed} pixels, {brighter} brighter, {too_dark} too dark"
    );
    assert!(changed >= 150, "the baked AO must show: {changed} pixels differ");
    assert_eq!(brighter, 0, "AO only darkens");
    assert_eq!(too_dark, 0, "the ambient term loses at most 60 %");

    //    Control: the same look over meshes without the bytes (the reference mesher stores the open byte).
    let renderer = Renderer::new(&gpu);
    set_world_knobs(&renderer, false, true, false);
    let unbaked = picture(&gpu, &renderer, &scene, &with_ao, size);
    let rounding = differing(&unbaked, &plain, 0);
    eprintln!("control: the AO look over unbaked meshes differs in {rounding} pixels");
    assert!(rounding <= 30, "control: without the bytes the look must change (almost) nothing: {rounding}");

    // 2. The data look over meshes made with AO (another pane asked): the same picture.
    let (one_level, any) = (differing(&data_after, &plain, 1), differing(&data_after, &plain, 0));
    let (w, h) = (size[0] as usize, size[1] as usize);
    let plain_px = plain.as_chunks::<4>().0;
    let data_px = data_after.as_chunks::<4>().0;
    let mut one_level_interior = 0usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let p = plain_px[x + w * y];
            let uniform = (-1isize..=1).all(|dy| {
                (-1isize..=1).all(|dx| {
                    let q = plain_px[(x as isize + dx) as usize + w * (y as isize + dy) as usize];
                    q[..3] == p[..3]
                })
            });
            if uniform {
                let d = data_px[x + w * y];
                one_level_interior += usize::from((0..3).any(|c| d[c].abs_diff(p[c]) > 1));
            }
        }
    }
    eprintln!(
        "data look over AO meshes: {any} pixels differ, {one_level} silhouette >1 level, {one_level_interior} interior >1 level"
    );
    assert_eq!(one_level_interior, 0, "the data look must not show the AO on any face interior");
    assert!(
        one_level <= 8,
        "at most 8 16.8-subpixel 4x-MSAA silhouette snaps between 32-cell and split edges: {one_level}"
    );
    assert!(any * 1000 <= (size[0] * size[1]) as usize, "at most 0.1 % at triangle edges: {any}");

    // 4. A flat draw has no ambient to scale.
    let renderer = Renderer::new(&gpu);
    let flat_ao = ViewSpec { style: DrawStyle::Flat, ..with_ao.clone() };
    let flat_data = ViewSpec { style: DrawStyle::Flat, ..iso.clone() };
    assert_eq!(
        picture(&gpu, &renderer, &scene, &flat_ao, size),
        picture(&gpu, &renderer, &scene, &flat_data, size),
        "a flat draw is not lit"
    );
}

#[test]
fn gpu_the_ao_is_symmetric_about_a_cube() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let size = [256, 256];
    // Four cubes whose pattern is symmetric about the boundary between cells 16 and 17.
    let scene = world(&[[13, 13], [20, 13], [13, 20], [20, 20]], false);
    let mut top = view(NamedView::Top, Projection::Orthographic, DrawStyle::Shaded, true);
    top.target = [17.0 * PITCH, 17.0 * PITCH, 2.0];
    top.distance = 8.0;
    let mirror_misses = |p: &[u8]| {
        let (w, h) = (size[0] as usize, size[1] as usize);
        let at = |x: usize, y: usize| &p[4 * (x + w * y)..4 * (x + w * y) + 4];
        let mut count = 0;
        for y in 0..h {
            for x in 0..w {
                let (a, b, c) = (at(x, y), at(w - 1 - x, y), at(x, h - 1 - y));
                count += usize::from((0..3).any(|k| a[k].abs_diff(b[k]) > 1 || a[k].abs_diff(c[k]) > 1));
            }
        }
        count
    };
    let renderer = Renderer::new(&gpu);
    let flipped = mirror_misses(&picture(&gpu, &renderer, &scene, &top, size));
    let renderer = Renderer::new(&gpu);
    set_world_knobs(&renderer, false, false, true);
    let unflipped = mirror_misses(&picture(&gpu, &renderer, &scene, &top, size));
    eprintln!("mirror misses: {flipped} as built, {unflipped} with the cut never flipped");
    assert!(flipped <= 16, "the picture must be symmetric: {flipped} pixels differ from a mirror");
    assert!(unflipped >= 64, "control: without the flip it is not: {unflipped}");
}
