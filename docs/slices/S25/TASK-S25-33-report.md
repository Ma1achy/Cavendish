# TASK-S25-33 report: picking matter not resident; a world piece as its own selection target

Branch `task/TASK-S25-33`. Full record: `docs/slices/S25.md` §7.40.

## Done
- **`cav-core::voxel::ray` (`cast_world`, `ChunkLookup`)**:
  - Generalised `Walk` over `RaySource` so `Occupancy::cast` and `cast_world` share the exact
    plane-crossing hierarchical Amanatides & Woo DDA and `MAX_RAY_STEPS` bound.
  - `WorldCover` keeps a single-chunk cursor (`current: Option<(ChunkKey, ChunkCover)>`, O(1)
    memory) consulting `ChunkLookup::{Occupied, Empty, Missing}`: resident chunks build
    `Brick::of_cells` only when visited, chunks voxelised empty return `false` (suppressing
    conservative `cover` above sloped terrain), and non-resident chunks evaluate the pieces'
    conservative `cover` on `Grid::sample_box` (`32³` → `8³` → `1³`, matching `voxelise_chunk`).
- **`cav-sim` (`Target::WorldPiece`, `PieceSpec::bounds`, `World::cast`, `World::piece_at`,
  `starters::duplicate`)**:
  - Added `Target::WorldPiece(usize)` (1-based, matching `Body` and `Tower`), `PieceSpec::bounds`,
    `World::cast`, sample-majority + `sample_box` `World::piece_at`, and `duplicate world.pieces[i]`.
- **`cav-engine`, `cav-render`, and `cav-app`**:
  - `Streaming::chunk_lookup` and `Streaming::world` expose resident/empty/missing chunk state for
    the active world hash; `Engine::check_target` validates `Target::WorldPiece(1..=pieces.len())`;
    `console.rs` parses `select piece N` (and `select world piece N`) and formats `select piece N`.
  - `cav-render::scene::drawables_hiding` draws 12 selection-coloured box edges around a highlighted
    `Target::WorldPiece`.
  - `cav-app`: `tools::world_hit` and `tools::pick` pick both resident and non-resident world
    matter; viewport clicks select `Target::WorldPiece(p + 1)` and display `<piece> · cell x y z` in
    the status bar; `outliner.rs` lists each piece as `Target::WorldPiece(i + 1)` under a foldable
    `"world"` row (`tree-fold world`) in `Surroundings`; `inspector.rs`, `editors.rs`, `dialogs.rs`,
    `camera.rs` (`frame`, `cage_of`), and `shell.rs` (`rename`, `duplicate`, `remove`) treat world
    pieces as first-class items across native and `wasm32`.
- **Tests (criteria written before measuring, every property paired with a failing control)**:
  - `cast_world_respects_resident_chunks_and_falls_back_to_cover` (`cav-core`): 4,000 rays over
    off-origin boxes bit-equal to voxelised `Occupancy::cast` (1,008 hits; no-cover control misses
    all 1,008); carved hole in resident chunk `[0, 0, 0]` passes through to non-resident chunk
    `[20, 0, 0]` at `t = 167.5` m (resident-only control `None`, cover-only control `t = 7.5` m);
    `ChunkLookup::Empty` suppresses conservative terrain `cover` above hills.
  - `world_cast_and_piece_at_name_distant_and_overlapping_pieces` (`cav-sim`): flush box on road
    names the box (`Some(1)` vs naive plane-box control `Some(0)`), hits a distant piece 498 m
    away (`Some(2)`), and matches `voxelise_chunk`'s 6-of-8 sample majority on an overlapping cell.
  - `world_pieces_select_round_trip_and_refuse_invalid_targets` (`cav-engine`) and
    `styles_and_selection_change_what_is_built` (`cav-render`).
  - `picking_a_distant_non_resident_piece_hits_cover_while_resident_chunks_govern` and
    `world_pieces_are_selectable_in_outliner_inspector_console_and_replay` (`cav-app`,
    `tests/editor/s25.rs`), plus updated `E8b` assertions in `picking_finds_the_world` and
    `the_nearer_of_a_body_and_the_world_is_picked`.
- Updated `docs/ARCHITECTURE.md`, `docs/slices/S25.md` (§7.40, §8), and `xtask/floors.txt` (`quick 1234`).
