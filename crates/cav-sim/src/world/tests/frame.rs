//! `hills_frame` (TASK-S24-03): a world that does not say it keeps the hills it always had, and a
//! frame moves them. Criterion, written first: for a terrain world whose origin is not zero
//! (`terrain_world`, origin `(0.137, −0.291, 0.053)`), the chunks `World::new` makes equal the
//! chunks of a `Terrain` with a zero frame (the hills of the world's axes, S5's) for every chunk
//! under the ground; the hash of the spec equals the one written from S25's formula before the
//! field existed; a file does not write the field. Controls: the same chunks with the frame at
//! the origin (what an earlier draft of this change did) differ in some chunk; a moved frame
//! changes the hash. Mutants that fail it: `frame: [spec.origin[0], spec.origin[1]]` in
//! `World::new`; `hills_frame` hashed when zero.

use cav_core::voxel::world::{Piece, Terrain, voxelise_chunk};

use crate::world::walk::tests::terrain_world;
use crate::world::{PieceKind, World};

/// The ground's chunks of `spec`, made by `World::new`, and by hand from a zero-frame terrain.
fn chunks(
    spec: &crate::world::WorldSpec,
) -> (Vec<Option<cav_core::voxel::world::Chunk>>, Vec<Option<cav_core::voxel::world::Chunk>>) {
    let mut spec = spec.clone();
    spec.pieces.retain(|p| matches!(p.kind, PieceKind::Terrain { .. }));
    let PieceKind::Terrain { lo, hi, bottom, level, relief, wavelength, seed } = spec.pieces[0].kind.clone()
    else {
        panic!("a terrain")
    };
    let by_world = World::new(&spec);
    let by_hand =
        Terrain { lo, hi, bottom, level, relief, wavelength, seed: u64::from(seed), frame: [0.0; 2] };
    let grid = by_world.grid;
    let (a, b) = grid.bricks_of(0, &by_world.extent().unwrap());
    let mut made = (Vec::new(), Vec::new());
    for x in a.x..=b.x {
        for y in a.y..=b.y {
            for z in a.z..=b.z {
                let key = cav_core::voxel::world::ChunkKey::new(x, y, z);
                made.0.push(by_world.chunk(key).unwrap());
                made.1.push(
                    voxelise_chunk(
                        &[Piece { solid: &by_hand, material: spec.pieces[0].material as u8 }],
                        &grid,
                        key,
                    )
                    .unwrap(),
                );
            }
        }
    }
    made
}

#[test]
fn a_world_that_does_not_say_its_frame_keeps_its_hills() {
    let spec = terrain_world();
    assert!(spec.origin[0] != 0.0 && spec.hills_frame == [0.0; 2]);
    let (world, hand) = chunks(&spec);
    assert!(world.iter().any(Option::is_some));
    assert!(world == hand, "the hills of the world's axes, as before");
    // Control: the frame at the origin (the first draft) is other hills.
    let mut at_origin = spec.clone();
    at_origin.hills_frame = [spec.origin[0], spec.origin[1]];
    let (moved, _) = chunks(&at_origin);
    assert_ne!(moved, hand, "control: a frame at the origin changes some chunk");
    // The hash is the formula of before the field; a moved frame is another world.
    let densities: Vec<u64> = spec.materials.iter().map(|m| m.density.to_bits()).collect();
    let legacy =
        serde_json::to_string(&(spec.pitch, spec.supersample, spec.origin, densities, &spec.pieces)).unwrap();
    let legacy_hash = legacy
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    assert_eq!(spec.hash(), legacy_hash);
    assert_ne!(at_origin.hash(), spec.hash(), "control: a moved frame is another world");
    assert!(!serde_json::to_string(&spec).unwrap().contains("hills_frame"), "a zero frame is not written");
    assert!(serde_json::to_string(&at_origin).unwrap().contains("hills_frame"));
}
