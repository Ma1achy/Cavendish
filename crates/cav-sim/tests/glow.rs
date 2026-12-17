//! Glow as material data (TASK-S21-07, `docs/research/emissive-light.md` §2): what the view's
//! cubes carry, what the world's frame holds and what a saved world keeps. The data look's
//! pixels are the GPU tier's (`docs/research/emissive-light/TASK-S21-07-report.md`).

use std::sync::Arc;

use cav_core::voxel::VoxTree;
use cav_core::voxel::glow::{FULL, GlowSidecar};
use cav_sim::body_draw::BodyDraw;
use cav_sim::voxel_view::{Colouring, Extras, LeafField, Look, Overlay, voxel_frame_drawn};
use cav_sim::world::{
    BaseSpec, LodSpec, RecipeSpec, SavedWorld, StreamSpec, World, WorldReadSpec, WorldSpec,
};
use cav_sim::{GlowMode, GlowSpec, MaterialSpec, SceneSpec, dev};

fn glowing(radiance: f64) -> MaterialSpec {
    MaterialSpec {
        glow: Some(GlowSpec { colour: "#ffb060".into(), radiance, mode: GlowMode::Surface }),
        ..MaterialSpec::plain("lamp", 1000.0, "#cccccc")
    }
}

/// `dev::cut_cells` with body 0 made of `lamp` (glowing or not, as asked) and body 1 of plain `rock`.
fn scene(glow: bool) -> (SceneSpec, Vec<Option<Arc<VoxTree>>>) {
    let mut scene = dev::cut_cells();
    let mut lamp = glowing(40.0);
    if !glow {
        lamp.glow = None;
    }
    scene.materials = vec![lamp, MaterialSpec::plain("rock", 2600.0, "#7c7c7c")];
    scene.bodies[0].shape.as_mut().unwrap().material = Some("lamp".into());
    scene.bodies[1].shape.as_mut().unwrap().material = Some("rock".into());
    let trees = scene
        .bodies
        .iter()
        .map(|b| b.shape.as_ref().map(|s| Arc::new(s.tree(b.mass, &scene.materials).unwrap())))
        .collect();
    (scene, trees)
}

/// A world of one material and no pieces.
fn one_material_world() -> WorldSpec {
    WorldSpec {
        pitch: 0.25,
        supersample: 2,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![MaterialSpec::plain("stone", 2600.0, "#7c7c7c")],
        pieces: Vec::new(),
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::Patch,
        recipe: Some(RecipeSpec { version: 1, seed: 1, layers: Vec::new() }),
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    }
}

fn look() -> Look {
    Look {
        colouring: Colouring { field: LeafField::Material, tower: 0 },
        overlay: Overlay::default(),
        cutting: None,
        draw: BodyDraw::Voxels,
    }
}

#[test]
fn a_cube_carries_its_glow_scale_and_the_data_is_unchanged() {
    // Criteria (written first): (1) every cube of the glowing body has scale FULL, every cube of
    // the plain body 0; (2) a sidecar entry dims exactly that cube, and an entry on the plain
    // body's cell changes nothing (matter that does not shine has scale 0); (3) with the `glow`
    // field removed from the material the frame is the same in every field but `glow` (position,
    // value, colour: the data look reads none of it). Control: a sidecar read for a cell with no
    // entry is FULL, so (2) would fail if the sidecar were ignored.
    let (lit, trees) = scene(true);
    let frame = voxel_frame_drawn(&lit, &trees, &[], look(), 0.0);
    assert!(frame.bodies[0].cubes.iter().all(|c| c.glow == FULL));
    assert!(frame.bodies[1].cubes.iter().all(|c| c.glow == 0));

    let first = frame.bodies[0].cubes[3];
    let mut dim = GlowSidecar::default();
    dim.set(first.key, first.level, 90);
    let plain_cell = frame.bodies[1].cubes[0];
    dim.set(plain_cell.key, plain_cell.level, 90);
    let extras = vec![
        Extras { glow: Some(Arc::new(dim.clone())), ..Extras::default() },
        Extras { glow: Some(Arc::new(dim)), ..Extras::default() },
    ];
    let dimmed = voxel_frame_drawn(&lit, &trees, &extras, look(), 0.0);
    let got: Vec<u8> = dimmed.bodies[0].cubes.iter().map(|c| c.glow).collect();
    assert_eq!(got[3], 90);
    assert!(got.iter().enumerate().all(|(i, g)| i == 3 || *g == FULL));
    assert!(dimmed.bodies[1].cubes.iter().all(|c| c.glow == 0), "a cell that does not shine stays 0");

    let (plain, plain_trees) = scene(false);
    let off = voxel_frame_drawn(&plain, &plain_trees, &[], look(), 0.0);
    assert!(off.bodies[0].cubes.iter().all(|c| c.glow == 0), "control: no glow field, no scale");
    for (a, b) in frame.bodies.iter().zip(&off.bodies) {
        assert_eq!(a.cubes.len(), b.cubes.len());
        for (x, y) in a.cubes.iter().zip(&b.cubes) {
            assert_eq!(cav_sim::voxel_view::Cube { glow: 0, ..*x }, *y, "only the glow differs");
        }
    }
}

#[test]
fn a_saved_world_keeps_its_glow_and_a_world_without_keeps_its_bytes() {
    // Criteria: a world whose material glows saves and reloads with the same glow (colour,
    // radiance, mode); a world without glow encodes to the bytes it did before the field existed
    // (mask bit 6 clear: the same bytes as the glowing world's with the glow stripped from the
    // spec); a file whose glow mode byte is unknown is refused. Control: the glowing world's bytes
    // differ from the plain one's.
    let mut spec = one_material_world();
    spec.materials[0].glow =
        Some(GlowSpec { colour: "#ff6a20".into(), radiance: 40.0, mode: GlowMode::Volume });
    let with = SavedWorld::new(spec.clone()).unwrap().to_bytes().unwrap();
    let back = SavedWorld::from_bytes(&with).unwrap();
    assert_eq!(back.spec().materials[0].glow, spec.materials[0].glow);
    let mut bare = spec.clone();
    bare.materials[0].glow = None;
    let without = SavedWorld::new(bare).unwrap().to_bytes().unwrap();
    assert_ne!(with, without, "control: the glow is saved");
    assert!(SavedWorld::from_bytes(&without).unwrap().spec().materials[0].glow.is_none());
    // The glow is the last thing of the material's record: colour (2 + 7), radiance (8), mode (1).
    // Flip the mode byte to an unknown value: refused, not misread.
    let mode_at = with.windows(8).position(|w| w == 40.0f64.to_bits().to_le_bytes()).unwrap() + 8;
    let mut bad = with.clone();
    bad[mode_at] = 9;
    assert!(SavedWorld::from_bytes(&bad).is_err());
}

#[test]
fn the_world_s_frame_holds_glow_beside_the_colours() {
    // The compiled world: colours are the same with and without glow; the glow palette is empty
    // without and has the material's row with. Control: the row is not all zero.
    let mut spec = one_material_world();
    let plain = World::new(&spec);
    assert!(plain.glow.is_empty());
    spec.materials[0].glow =
        Some(GlowSpec { colour: "#ff6a20".into(), radiance: 40.0, mode: GlowMode::Surface });
    let lit = World::new(&spec);
    assert_eq!(plain.colours, lit.colours);
    assert_eq!(lit.glow.len(), 1);
    assert!(lit.glow[0][..3].iter().any(|v| *v > 1.0) && lit.glow[0][3] == 1.0);
}
