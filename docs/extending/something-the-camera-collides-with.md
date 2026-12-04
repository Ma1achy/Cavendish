# Something the camera collides with

The first-person camera is physical (`docs/slices/S20.md` §2, "The walker"): a player-sized box
that matter stops, walking or flying, unless `noclip` is on. A new kind of matter in a scene (a
new piece of the world, a new kind of body, a new surrounding) is solid to the camera only when
it says where it is solid. This recipe adds that.

**Example to read:** `Matter::sphere` in `crates/cav-app/src/occupancy.rs`: a point mass with a
radius, as square columns (boxes); `Matter::cover` is the world's, as cells.

## How it fits together

- `crates/cav-app/src/walk.rs` is the camera's box and knows nothing of the scene. It asks an
  `Occupancy` (its own trait, not the ray query's struct of the same name) two questions for a
  region: `solids(region, out)` — every solid box (`Solid`: an `Aabb` in metres, the world's
  frame, and the side of a voxel of that matter, 0 if it is not made of voxels) that overlaps it
  — and `voxels(region)` — the world's voxels there, as `cav_core::voxel::ray::Occupancy` (the
  shared ray query; `None` for a scene with none). `Walker::step` asks once for the region a move
  covers and moves the box one axis at a time: through the boxes by its own clip, through the
  voxels by `ray::Occupancy::sweep` of the box's leading face (shrunk by `EPS` across the move and
  started `EPS` behind the leading face so trailing walls are never touched while sub-`EPS`
  coasting still stops; subdivided if `MAX_SWEEP_CELLS` is reached), and takes the nearer stop, so
  nothing is skipped at any speed. What it is inside, and what lifts it out, are asked of
  `ray::Occupancy::highest_overlapping`.
- `crates/cav-app/src/occupancy.rs` is the scene's answer, `Matter` (S20's `SceneOccupancy`,
  retired by TASK-S25-31), made anew each frame by borrowing the engine (`Matter::new`, given
  the camera's box). It reads the scene and never writes it: the camera has no mass and is in no
  scene, edit or reading.
- Matter that is **drawn as an outline** (the room) must not keep the camera out of it: the
  room is solid only to a camera wholly inside it (`Matter::in_room`). Matter that is drawn
  solid is solid from both sides. Pick one of the two for a new kind, by how it is drawn.

## Steps

Two kinds of answer. **Matter on the world's lattice** (a new kind of world piece) is cells: add
it to `Matter::cover`. **Anything else** (a body, a surrounding) is boxes: add it to
`Matter::solids`.

1. *Boxes:* in `crates/cav-app/src/occupancy.rs`, add a function beside `Matter::sphere` that
   pushes your matter's boxes that touch `region` onto `out`, and call it from `solids`.
   *Cells:* in `Matter::world_region`, make the cells of the piece that are in `region`
   (`Cells::fill` takes a block of finest-cell indices; keep to the cells of the region, as
   `Matter::terrain` does, and hand any piece past `MAX_COVER_CELLS` to `solids` on the finest
   lattice so millimetre pitches stay fast). Rules, for both:
   - **Cover all of it** inside the region: a gap is a hole the camera walks through. Boxes may
     overlap one another and reach outside the region.
   - **Read, never generate.** The function runs on the frame's thread, perhaps several times a
     frame: use what the spec says analytically (as `Matter::cover` does for the world's
     pieces) or what the engine already holds (as `Matter::tree` does for a voxel body's tree,
     `Engine::body_tree`). Do not voxelise, stream or wait.
   - **Bound the answer**: the number of boxes or cells for a region the size of the camera's
     sweep (`MAX_SWEEP` and the box) must not grow with the scene's size or inversely with a fine
     pitch without bound. `Matter::terrain` caps its columns at `MAX_COLUMNS` by making them
     several cells across, and `Matter::world_region` caps filled cells at `MAX_COVER_CELLS`,
     answering finer pieces as boxes on the finest lattice.
   - **Say the voxel's side** if the matter is made of voxels, so that a step of one voxel is
     climbed: boxes carry `Solid::voxel`; cells are the grid's pitch; 0 for no voxels.
   - A body moves: place it where it is at the playhead (`Matter::new` collects each body's
     `position` once a frame; `pose.rotation` is not applied yet, nor are `WorldSpec::base` or
     zero-density `"air"` carvings — state any such limit in `occupancy.rs`).
2. If your matter can lie below everything else in the scene, lower the net with it
   (`Matter::net`: what holds the camera up where the scene has nothing below).
3. Say what is solid, and how exactly (including any drawn feature left out), in the list at the
   top of `occupancy.rs`.

## Tests that then hold it

- A unit test beside `a_world_box_is_the_cells_the_voxeliser_fills`: the boxes or cells match the
  stated solid volume, with a control (a place just outside is free).
- `the_walk_is_what_s20_s_was_on_its_scripted_tasks` (`occupancy.rs`) must still pass: ten walks
  through town, a world box and the room end where S20's did (a fixture made from S20's code).
  A new kind of matter does not change it unless a scene of the walks has it: then say why.
- A walk into it: add an arm to `slow_walk_through_town_hits_a_wall_and_noclip_passes` — the
  camera stops at it with noclip off and passes with noclip on.
- `the_camera_never_enters_the_scene_or_the_read` must still pass: nothing about the camera is
  in the scene, the journal's edits, the undo history or a reading.
- `the_walker_obeys_its_box` and `the_voxel_world_walks_as_the_boxes_do` are the walker's own
  (standing, sliding, stepping, jumping; boxes and cells alike); a new kind of matter does not
  change them.
