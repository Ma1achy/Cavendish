//! S25's editor tests (`docs/slices/S25.md` §3): E8b, picking the world through the shared ray
//! query (TASK-S25-13), driven through the same input events a window delivers, with controls.

use super::Rig;
use cav_engine::Target;

/// The corners of the world's box piece called `label`, metres.
fn piece_box(rig: &Rig, label: &str) -> ([f64; 3], [f64; 3]) {
    let world = rig.shell.engine.spec().world.as_ref().expect("the scene has a world");
    let piece = world.pieces.iter().find(|p| p.label == label).unwrap_or_else(|| panic!("no piece {label}"));
    match &piece.kind {
        cav_sim::world::PieceKind::Box { centre, size } => {
            ([0, 1, 2].map(|a| centre[a] - 0.5 * size[a]), [0, 1, 2].map(|a| centre[a] + 0.5 * size[a]))
        }
        cav_sim::world::PieceKind::Terrain { .. } => panic!("{label} is terrain"),
    }
}

/// Looks from `eye` along a heading (degrees anticlockwise from east) and a pitch (degrees up),
/// makes everything the panes want resident, clicks the middle of viewport 0, and returns the
/// world's pick the click left (cell and piece).
fn click_the_world_from(
    rig: &mut Rig,
    eye: [f64; 3],
    heading: f64,
    pitch: f64,
) -> Option<([i64; 3], Option<usize>)> {
    rig.shell.run("select none").unwrap();
    rig.shell.run(&format!("eye {} {} {} {heading} {pitch}", eye[0], eye[1], eye[2])).unwrap();
    rig.frames(vec![vec![]; 2]);
    assert!(rig.shell.engine.settle_world(std::time::Duration::from_secs(120)), "the world is resident");
    rig.frames(vec![vec![]; 2]);
    let centre = rig.shell.layout().canvases[0].center();
    rig.click(centre);
    rig.shell.world_pick
}

#[test]
fn picking_finds_the_world() {
    // E8b. Criterion (written before measuring): in `town`, a click in the middle of a view
    // looking east at building 3's west face, from 6 m west of it at 2 m up, selects the world;
    // the pick names the piece `building 3` and a cell whose west plane is the face to within one
    // finest cell (0.1 m) and whose y and z span the eye's (the ray is the view's axis). Control:
    // the same click with the eye 5 cm over the roof, the ray grazing above it, does not name
    // building 3 (a pick that ignored where the ray goes would); and a click at the sky names no
    // cell and selects nothing.
    let mut rig = Rig::new();
    rig.shell.run("load town").unwrap();
    let (lo, hi) = piece_box(&rig, "building 3");
    let (face, y) = (lo[0], 0.5 * (lo[1] + hi[1]));
    let world = rig.shell.engine.spec().world.clone().expect("town has a world");
    let building = world.pieces.iter().position(|p| p.label == "building 3").unwrap();
    let grid = *cav_sim::world::World::new(&world).grid();
    let plane = |a: usize, i: i64| cav_core::voxel::ray::plane(&grid, a, i);

    let picked = click_the_world_from(&mut rig, [face - 6.0, y, 2.0], 0.0, 0.0);
    let (cell, piece) = picked.expect("the click picked the world");
    assert_eq!(rig.shell.engine.selection(), Some(Target::World), "the world is selected");
    assert_eq!(piece, Some(building), "the piece picked is building 3 (got {piece:?})");
    let pitch = plane(0, 1) - plane(0, 0);
    assert!(
        (plane(0, cell[0]) - face).abs() <= pitch + 1e-9,
        "the cell's west plane {} against the face {face}",
        plane(0, cell[0])
    );
    assert!(plane(1, cell[1]) <= y && y < plane(1, cell[1] + 1), "the cell spans y = {y}: {cell:?}");
    assert!(plane(2, cell[2]) <= 2.0 && 2.0 < plane(2, cell[2] + 1), "the cell spans z = 2: {cell:?}");

    // Control: 5 cm over the roof, looking level, the ray misses building 3.
    let over = click_the_world_from(&mut rig, [face - 6.0, y, hi[2] + 0.05], 0.0, 0.0);
    assert!(over.is_none_or(|(_, p)| p != Some(building)), "over the roof it named building 3: {over:?}");
    // Control: and just under the roof's edge it names it again (the miss above is the roof's).
    let under = click_the_world_from(&mut rig, [face - 6.0, y, hi[2] - 0.05], 0.0, 0.0);
    assert_eq!(under.and_then(|(_, p)| p), Some(building), "under the roof's edge: {under:?}");
    // Control: the sky.
    let sky = click_the_world_from(&mut rig, [face - 6.0, y, 2.0], 180.0, 60.0);
    assert_eq!(sky, None, "the sky names no cell");
    assert_ne!(rig.shell.engine.selection(), Some(Target::World), "the sky selects nothing of the world");
    println!(
        "E8b: building 3 picked at cell {cell:?} (face at x = {face} m); over the roof {over:?}; under it {under:?}"
    );
}
