//! TASK-S21-05, the GPU half: voxel colour (a cell's lightness jitter by a hash of its place and a
//! blend towards another material by height and face), drawn by the world's shader and held to its
//! Rust twin (`cav_render::voxel_colour`). The GPU tier: `cargo xtask gpu`; the tests have `gpu_` in
//! their names. Not run in the cloud (no adapter): the coordinator runs them on the owner's PC.
//! Pass criteria, written before any run:
//!
//! 1. **The shader is the twin, cell by cell.** One full chunk (key `[1, 2, 0]`, 32³ cells of
//!    25 cm) of a material with jitter 0.4, drawn flat from above in an orthographic view with
//!    only the voxel-colour layer on: the pixel at the centre of each of the 1024 top cells is the
//!    twin's colour for that cell (the brick's `slot_brick_hash` and the cell's index), within 3 of
//!    255 a channel (the sRGB round trip). *Controls:* the same world with no rule is one colour in
//!    every cell; the twin with another brick hash disagrees with at least a third of the cells.
//! 2. **The blend follows the height and the face.** The east wall of the same chunk, drawn flat
//!    from the east with a blend to rock over heights 2 to 6 m above the origin plane, the target
//!    raised 5 m so that heights are not the picture's: each row of cells is the twin's colour for
//!    its height, the rows below 2 m are the material's own and those above 6 m the rock's. A
//!    `Steep` blend with no heights makes the wall rock and leaves the top alone; `Flat` the reverse.
//!    *Controls:* the two face sets differ from each other on the same view, and a blend with the
//!    heights shifted 5 m (the target's height forgotten) disagrees with the twin on the rows.
//! 3. **The data look is what it was.** The world with its rules drawn in the data look, and in no
//!    look at all, is **byte for byte** the world with no rules; the beauty look differs from them
//!    in at least 200 pixels (*control:* a beauty look that ignored the rules would not).
//! 4. **A new world hash changes nothing.** The picture of 1 drawn again after the renderer was
//!    handed a different world hash is byte for byte the same. (This does not evict and re-mesh
//!    the bricks: the colour comes from the cell and the brick's key, not from mesh order, which
//!    `the_hash_is_pure_even_and_depends_on_every_axis_and_the_brick` checks on the CPU.)

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_render::voxel_colour::{CellAt, Rule, voxel_colour};
use cav_render::world::{colour_palette, slot_brick_hash};
use cav_render::{Camera, Frame, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::materials::{BlendFaces, BlendSpec, ColourRuleSpec, MaterialSpec, colour_rules};
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

const PITCH: f64 = 0.25;
const SIZE: [u32; 2] = [640, 640];
/// The chunk drawn: its key, and so its lower corner (8 m a chunk) at `[8, 16, 0]`.
const KEY: [i64; 3] = [1, 2, 0];
/// The height the picture's target is raised to: heights in the shader are the world's, not the
/// picture's.
const TARGET_Z: f64 = 5.0;

fn materials(rule: Option<ColourRuleSpec>) -> Vec<MaterialSpec> {
    vec![
        MaterialSpec { colour_rule: rule, ..MaterialSpec::plain("grass", 1500.0, "#4a7a3a") },
        MaterialSpec::plain("rock", 2700.0, "#a09080"),
    ]
}

fn world_frame(materials: &[MaterialSpec], hash: u64) -> WorldFrame {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    let key = ChunkKey::new(KEY[0], KEY[1], KEY[2]);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: materials.iter().map(MaterialSpec::rgb).collect(),
        colour_rules: colour_rules(materials),
        ring: 16,
        levels: 1,
        world: hash,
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

/// An orthographic flat view of the chunk from `named` (top or east), looking at the middle of
/// the face it shows, the target raised to `TARGET_Z`.
fn view(named: NamedView, look: Option<LookSpec>) -> ViewSpec {
    let mut v = ViewSpec::framing(&SceneSpec::room(), named, Projection::Orthographic, DrawStyle::Flat);
    let corner = [8.0 * KEY[0] as f64, 8.0 * KEY[1] as f64, 8.0 * KEY[2] as f64];
    v.target = [corner[0] + 4.0, corner[1] + 4.0, TARGET_Z];
    // An orthographic picture's scale follows the distance: set it so that the chunk (0..8 m in z,
    // with `TARGET_Z = 5.0` offset by 1 m above the chunk's middle, so `[-0.5, 10.5]` m vertically)
    // fills the picture with a margin of two cells, its cells ~ 14.5 pixels.
    v.distance = 14.0;
    let camera = Camera::new(&v, 1.0);
    v.distance *= 5.5 / camera.half_height;
    v.look = look;
    v
}

fn picture(
    materials: &[MaterialSpec],
    hash: u64,
    view: &ViewSpec,
    gpu: &Gpu,
    renderer: &Renderer,
) -> Vec<u8> {
    let scene = SceneSpec::room();
    let world = world_frame(materials, hash);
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

/// The layer alone: a custom look with voxel colour on and everything else off.
fn only_voxel_colour() -> Option<LookSpec> {
    Some(LookSpec { voxel_colour: true, ..LookSpec::data() })
}

fn pixel(rgba: &[u8], at: [f64; 2]) -> [u8; 3] {
    let (x, y) = (at[0].floor() as usize, at[1].floor() as usize);
    assert!(x < SIZE[0] as usize && y < SIZE[1] as usize, "the cell is off the picture: {at:?}");
    let i = 4 * (y * SIZE[0] as usize + x);
    [rgba[i], rgba[i + 1], rgba[i + 2]]
}

/// A linear channel as the sRGB byte the framebuffer holds.
fn srgb8(linear: f32) -> u8 {
    let l = linear.clamp(0.0, 1.0);
    let v = if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    (v * 255.0).round() as u8
}

fn close(got: [u8; 3], want: [f32; 3]) -> bool {
    (0..3).all(|c| (i16::from(got[c]) - i16::from(srgb8(want[c]))).abs() <= 3)
}

/// The world's point at the centre of the face of cell `[x, y, z]` that `named` sees.
fn face_point(named: NamedView, cell: [u32; 3]) -> Vec3 {
    let corner = |a: usize| 8.0 * KEY[a] as f64;
    let centre = |a: usize| corner(a) + (f64::from(cell[a]) + 0.5) * PITCH;
    match named {
        NamedView::Top => Vec3::new(centre(0), centre(1), corner(2) + 8.0),
        _ => Vec3::new(corner(0) + 8.0, centre(1), centre(2)),
    }
}

/// The twin's colour of `cell` on face `face`, for a rule in the list `materials`.
fn expected(materials: &[MaterialSpec], face: u32, cell: [u32; 3], brick: u32) -> [f32; 3] {
    let palette = colour_palette(&materials.iter().map(MaterialSpec::rgb).collect::<Vec<_>>());
    let table = colour_rules(materials);
    let height = (8.0 * KEY[2] as f64 + (f64::from(cell[2]) + 0.5) * PITCH) as f32;
    let [br, bg, bb, _] = palette[0];
    let [tr, tg, tb, _] = palette[1];
    voxel_colour(
        [br, bg, bb],
        [tr, tg, tb],
        Rule::of(&table, 0),
        CellAt { face, level: 0, brick, cell, height },
    )
}

fn brick() -> u32 {
    slot_brick_hash(0, ChunkKey::new(KEY[0], KEY[1], KEY[2]))
}

#[test]
fn gpu_the_shader_is_the_twin_cell_by_cell() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let list = materials(Some(ColourRuleSpec { jitter: 0.4, blend: None }));
    let v = view(NamedView::Top, only_voxel_colour());
    let camera = Camera::new(&v, f64::from(SIZE[0]) / f64::from(SIZE[1]));
    let image = picture(&list, 1, &v, &gpu, &renderer);
    let (mut wrong, mut other_brick_wrong) = (0, 0);
    let mut seen = std::collections::BTreeSet::new();
    let mut twin_seen = std::collections::BTreeSet::new();
    for y in 0..32 {
        for x in 0..32 {
            let cell = [x, y, 31];
            let at = camera.pixel(face_point(NamedView::Top, cell), SIZE).unwrap();
            let got = pixel(&image, at);
            let want = expected(&list, 5, cell, brick());
            seen.insert(got);
            twin_seen.insert(want.map(srgb8));
            wrong += usize::from(!close(got, want));
            other_brick_wrong += usize::from(!close(got, expected(&list, 5, cell, brick() ^ 0x5555_aaaa)));
        }
    }
    eprintln!(
        "{wrong} of 1024 cells off the twin; {} distinct colours (twin: {})",
        seen.len(),
        twin_seen.len()
    );
    assert_eq!(wrong, 0, "every cell must be the twin's colour");
    // Along a 1D lightness ray `colour * [0.8, 1.2]` of `#4a7a3a` ([74, 122, 58]), 8-bit sRGB
    // spans (ΔR, ΔG, ΔB) ≈ (14, 22, 11), visiting at most ΔR + ΔG + ΔB + 1 ≈ 48 lattice points.
    assert!(
        seen.len() >= 32 && seen.len() + 4 >= twin_seen.len(),
        "jitter 0.4 must visit the twin's sRGB lattice points: got {}, twin {}",
        seen.len(),
        twin_seen.len()
    );
    // Controls: a world with no rule is one colour in every cell, and the twin with another
    // brick's hash is not this picture.
    let plain = picture(&materials(None), 1, &v, &gpu, &renderer);
    let mut flat = std::collections::BTreeSet::new();
    for y in 0..32 {
        for x in 0..32 {
            flat.insert(pixel(&plain, camera.pixel(face_point(NamedView::Top, [x, y, 31]), SIZE).unwrap()));
        }
    }
    assert_eq!(flat.len(), 1, "no rule: one colour");
    assert!(other_brick_wrong >= 1024 / 3, "another brick's hash must disagree: {other_brick_wrong}");
}

#[test]
fn gpu_the_blend_follows_the_height_and_the_face() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let blend = |height, faces| ColourRuleSpec {
        jitter: 0.0,
        blend: Some(BlendSpec { to: "rock".into(), height, faces }),
    };
    // Height: the east wall, rows from the bottom, the blend over 2 to 6 m.
    let list = materials(Some(blend(Some([2.0, 6.0]), BlendFaces::All)));
    let east = view(NamedView::East, only_voxel_colour());
    let camera = Camera::new(&east, f64::from(SIZE[0]) / f64::from(SIZE[1]));
    let image = picture(&list, 2, &east, &gpu, &renderer);
    let shifted = materials(Some(blend(Some([7.0, 11.0]), BlendFaces::All)));
    let (mut wrong, mut wrong_if_shifted) = (0, 0);
    for z in 0..32 {
        let cell = [31, 16, z];
        let got = pixel(&image, camera.pixel(face_point(NamedView::East, cell), SIZE).unwrap());
        wrong += usize::from(!close(got, expected(&list, 1, cell, brick())));
        wrong_if_shifted += usize::from(!close(got, expected(&shifted, 1, cell, brick())));
        let height = (f64::from(z) + 0.5) * PITCH;
        if height < 2.0 {
            assert!(close(got, expected(&materials(None), 1, cell, brick())), "row {z}: the material's own");
        }
        if height > 6.0 {
            assert!(
                close(
                    got,
                    colour_palette(&list.iter().map(MaterialSpec::rgb).collect::<Vec<_>>())[1][..3]
                        .try_into()
                        .unwrap()
                ),
                "row {z}: the rock's"
            );
        }
    }
    assert_eq!(wrong, 0, "every row must be the twin's colour for its height");
    assert!(
        wrong_if_shifted >= 8,
        "heights shifted 5 m must disagree on the blend's rows: {wrong_if_shifted}"
    );

    // Faces: steep faces (walls) take the rock, flat (tops) keep their own, and the reverse.
    let top = view(NamedView::Top, only_voxel_colour());
    let top_camera = Camera::new(&top, 1.0);
    let sample = |list: &[MaterialSpec], named: NamedView, v: &ViewSpec, c: &Camera, hash| {
        let image = picture(list, hash, v, &gpu, &renderer);
        pixel(&image, c.pixel(face_point(named, [16, 16, 16]), SIZE).unwrap())
    };
    let steep = materials(Some(blend(None, BlendFaces::Steep)));
    let flat = materials(Some(blend(None, BlendFaces::Flat)));
    let rock = colour_palette(&steep.iter().map(MaterialSpec::rgb).collect::<Vec<_>>())[1];
    let own = colour_palette(&steep.iter().map(MaterialSpec::rgb).collect::<Vec<_>>())[0];
    let (rock, own) = ([rock[0], rock[1], rock[2]], [own[0], own[1], own[2]]);
    let wall = sample(&steep, NamedView::East, &east, &camera, 3);
    let roof = sample(&steep, NamedView::Top, &top, &top_camera, 3);
    assert!(close(wall, rock) && close(roof, own), "steep: walls rock {wall:?}, tops own {roof:?}");
    let wall = sample(&flat, NamedView::East, &east, &camera, 4);
    let roof = sample(&flat, NamedView::Top, &top, &top_camera, 4);
    assert!(close(wall, own) && close(roof, rock), "flat: walls own {wall:?}, tops rock {roof:?}");
}

#[test]
fn gpu_the_data_look_is_what_it_was_and_a_new_world_hash_changes_nothing() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let ruled = materials(Some(ColourRuleSpec {
        jitter: 0.4,
        blend: Some(BlendSpec { to: "rock".into(), height: Some([2.0, 6.0]), faces: BlendFaces::All }),
    }));
    let bare = materials(None);
    for named in [NamedView::Top, NamedView::East] {
        let none = picture(&bare, 5, &view(named, None), &gpu, &renderer);
        let in_none = picture(&ruled, 5, &view(named, None), &gpu, &renderer);
        let data = picture(&ruled, 5, &view(named, Some(LookSpec::data())), &gpu, &renderer);
        assert_eq!(in_none, none, "{named:?}: no look chosen must ignore the rules");
        assert_eq!(data, none, "{named:?}: the data look must be the picture of a world with no rules");
        // The beauty look shows them, and a new world hash draws the same bytes.
        let beauty = picture(&ruled, 5, &view(named, Some(LookSpec::beauty())), &gpu, &renderer);
        let changed =
            (0..beauty.len() / 4).filter(|i| beauty[4 * i..4 * i + 3] != none[4 * i..4 * i + 3]).count();
        assert!(changed >= 200, "{named:?}: the beauty look must show the rules: {changed} pixels");
        let again = picture(&ruled, 6, &view(named, Some(LookSpec::beauty())), &gpu, &renderer);
        assert_eq!(again, beauty, "{named:?}: a new world hash must draw the same bytes");
    }
}
