# Adding a kind of world piece or a world material

**Example to read:** `PieceKind::Terrain` in `crates/cav-sim/src/world.rs`, built as
`cav_core::voxel::world::Terrain` in `crates/cav-core/src/voxel/world.rs`; the scene that uses
it is `stress_1e10()` in `crates/cav-sim/src/dev.rs`.

The world volume (S4) holds a scene's static matter: terrain, buildings, roads, slabs. It is a
list of pieces, each a solid of one material, voxelised into chunks of 32³ cells when they are
wanted. Moving matter is not a world piece: it is a body (`a-voxel-body.md`).

**A world made by a recipe** (a seed and layers of noise and hills, the same chunk bits on every
platform) is [a world recipe](a-world-recipe.md); `Terrain` is that format's first layer.

## A material

A material is data, not code: add an entry to `world.materials` of the scene (its `label`, its
`density` in kg/m³, its `colour` as `#rrggbb`) and name it by index from a piece. Nothing else
changes. A world holds at most 255 (`MAX_MATERIALS`).

## A kind of piece

1. **The solid.** In `crates/cav-core/src/voxel/world.rs` (or `shape.rs`, if it has closed-form
   moments and could also be a body's shape), a type that implements `Solid`: `bounds`,
   `contains`, and a **conservative** `cover` (when it says `Inside` every point of the box is
   inside; `Outside`, none is; unsure is `Mixed`). Every `Shape` is a `Solid` already. Its frame
   is the world's, metres.
2. **Its test.** A test that `cover` is conservative on thousands of boxes of many sizes, with a
   control that a cover without its slack term would be wrong (see
   `terrain_cover_is_conservative`). The chunk oracle then holds it for free: add it to
   `a_chunk_is_the_raster_of_its_pieces`, which compares the voxelised chunk with the raster of
   the same pieces, cell by cell, material by material.
3. **The spec.** A variant of `PieceKind` in `crates/cav-sim/src/world.rs`, every field documented
   with its unit (`x-unit`); its ranges in `WorldSpec::validate`, each refusal naming its path,
   and a line for it in `the_world_is_bounded_in_the_spec`.
4. **Build it.** A match arm in `World::new` that makes the solid from the variant, and one in
   `World::cells` (its volume, for saying how big a world is).
5. **The paper drawing** draws pieces from their chunks and bricks, so a new kind needs nothing
   there. The far field draws it as **coarse matter** (S25, `TASK-S25-56`,
   `cav_core::voxel::coarse`): a block no piece reaches or one wholly inside the first piece is
   found from `cover` without making a chunk (`probe_pieces`), every other block is the mean of
   its eight children down to the chunks the voxeliser makes, so `cover` must be cheap as well as
   conservative, and a new kind needs nothing else: its fractions, masses, normals and `E` come
   from its chunks. Its mass is then the octree node's `Summary.mass` (`LT-5`, `LT-12`). Where a
   brick would need more than `COARSE_CHUNK_BUDGET` chunks the brick is sampled from `contains`,
   so `contains` too must be cheap. (`brick_of_pieces`, the any-cover rule, is the control arm.)
6. **The cache.** A new kind makes no old chunk differ, so the region cache needs nothing. But a
   change to how an existing kind (or the voxeliser, or the precedence of pieces) makes its
   chunks must bump `VOXELISER_VERSION` in `crates/cav-core/src/voxel/world.rs`: cached chunks
   are keyed by it, and a warm cache would otherwise serve the old ones with no warning. The
   same holds for saved chunks in the packed format (`cav_core::voxel::packed`, sealed by
   `cav_engine::sealed`): they are the voxeliser's bytes, so a change to the voxeliser's output
   changes what a saved world holds. Region files (`cav_core::voxel::region`, format 3) hold
   these compressed records and a saved world's `Manifest` hashes the 512 slots' canonical `packed`
   bytes so unchanged regions are skipped on save (`cav_engine::world::RegionSaver`). A change to
   the *format* (a column, a mode, a cap) is a new `PACKED_VERSION` (or region `VERSION`), never an
   edit of version 1: its test (`compressed_chunks_round_trip`) and the fuzz (`cav-memtest`'s
   `packed_memory`) say what must still hold.
7. **The world store** (S25, `crates/cav-sim/src/world/store.rs`). A piece is in the store's keys
   by its kind's JSON and its material (`WorldKeys`): a new kind needs nothing there, but its
   solid's `bounds` must hold every cell it fills, since a chunk's tree is keyed by the pieces
   whose bounds reach the chunk (the voxeliser's own filter). A change to how an existing kind
   is read (its chunks, or the read's arithmetic) changes no key: the store lives in one
   process, so a new build starts empty, but a change made within a session (a test) must not
   read through a store warmed before it. Bump `KEYS_VERSION` there if a key's coverage changes.

## Tests that then hold it

- `a_chunk_is_the_raster_of_its_pieces` and `a_coarse_brick_holds_its_children` (`cav-core`).
- `mass_is_the_summary_and_any_cover_is_not` (`cav-core`) and `a_coarse_brick_has_the_octree_nodes_mass`
  (`cav-sim`): add the new piece to their scene and the brick's mass must still be the octree's.
- `the_world_is_bounded_in_the_spec` and `paths::tests::every_leaf_has_a_unit_or_is_dimensionless_and_a_stage`
  (`cav-sim`): a field without a unit fails.
- The read: `world.box_reads_as_a_voxel_body` holds the world's read to a voxel body's; a piece
  whose matter can be written as a box can be checked the same way.

## Things that go wrong

- A `cover` that says `Inside` for a box only touching the solid: the chunk then holds matter the
  raster does not, and the chunk oracle fails at that cell.
- **A position is an offset, never an absolute number** (TASK-S24-03, K2). A piece that has a
  function of position (a terrain's hills) takes it of `p − frame`, where `frame` is the world's
  `hills_frame` (`Terrain::frame`; zero for every scene that does not say, so older worlds are
  unchanged, and `SceneSpec::shifted` moves it), so the same world moved
  far from the origin (`SceneSpec::shifted`) is the same world. A piece whose solid uses `sin` of
  an absolute coordinate reads differently 10⁷ m out, and fails
  `town_is_the_same_far_from_the_origin` (`cav-sim/tests/far_town.rs`). Anything handed to the
  GPU is formed in `f64` as an offset from the camera's origin and rounded after
  (`WorldGrid::brick_lo_from`); never cast a world position to `f32`.
- Overlapping pieces: the earlier in `world.pieces` holds the shared matter. A cell two materials
  share takes the one with more of its sample points.
- The whole world is read (S5): far matter through the octree's nodes, within the walk's ledger,
  so a piece needs nothing for the read beyond its chunks. A world whose chunks are past the
  octree's cap (`MAX_READ_CHUNKS_WHOLE`) is not read at all; the read says so.

## A kind of base (`world.base`)

**Example to read:** `BaseSpec::Sphere` in `crates/cav-sim/src/world/base.rs`; the scenes
`plane()` and `planet()` in `crates/cav-sim/src/dev.rs`.

A base is matter under the pieces that the read takes in closed form, never as cells; the pieces
are departures from it (S5, TASK-S5-13). A new kind needs:

1. **The spec.** A variant of `BaseSpec`, its fields with units, its ranges in
   `BaseSpec::validate`, and any rule on the pieces (a planet's may not reach below its top
   layer: the overlap is taken at one density).
2. **The solid and the density.** A `BaseSolid` variant (a conservative `cover`, with no
   cancellation near the surface: `ball_excess` is the example) and `Base::density`, the density
   the pieces' overlap with it is taken at, with a minus sign. `World::read_leaves` then makes the
   departures with no new code (`merge`).
3. **The closed form.** A `BaseSource` variant, read for every tower beside the departures
   (`read_world`), valid where `Base::stands_above` says; towers below are refused in words by
   `SceneSpec::validate`.
4. **The drawing.** A match arm in `drawables_hiding` (`cav-render/src/scene.rs`).
5. **Tests.** Its closed form against an independent one (B1, B3), departures against prisms
   (B2), `the_merge_is_the_cells_added` with it as a base, and the signed walk test.

## Addressing a surface by tiles

A chunk is always a `ChunkKey`. For something that works over a planet's surface (a generator, an
elevation tile, a cache page, what to stream next) use the tiles of `cav-core/src/voxel/surface.rs`:

1. A `TileKey` is `(face, level, i, j)` in one `u64`; `Surface::CubeSphere` or `Surface::Plane`
   maps a chunk to its tile at any level (`tile_of_chunk`), a tile to its chunks in the layers you
   ask for (`chunks_under`, refused above a limit), and a tile to its four neighbours (`neighbour`),
   across the cube's face edges too.
2. Key a cache or a region file by the tile at a coarse level (`TileKey::file_stem`), not by a
   chunk. The stem's hex sorts as the `u64` does (face, level, i, j), which is not contiguous in
   space: it names a page, it does not order a scan (that would need a Morton or Hilbert order). Put nothing in a tile's content that depends on which face it is on: two tiles that share
   an edge share its points exactly (`TileKey::corner`), and a generator must make the same values
   on both sides from them.
3. The plane is the one face (`PLANE_FACE`, `u = x`, `v = y`): code written against `Surface` works
   on a plane and on a planet. Its tile key reaches ±2²⁷ chunks; beyond that use the `ChunkKey`.
4. Keep it integer: a tile's membership is decided by `i128` comparisons (`tile_of_point`); a `f64`
   assignment misplaces points one step from a boundary (the test `a_float_assignment_misplaces…`).

