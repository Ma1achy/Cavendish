//! A body's occupancy for the shared ray query (TASK-S25-32, `docs/slices/S25.md` §7.34).
//!
//! A body's [`VoxTree`] is on its own [`Grid`](crate::voxel::Grid) in the body's frame, and its
//! leaves are aligned cubes of `2^level` finest cells. [`Occupancy::of_tree`] marks every finest
//! cell of every leaf (the tree's matter, whatever its material or sample count), on a
//! [`WorldGrid`] with the tree's origin and pitch, so the body's chunks are keyed from zero:
//! leaves smaller than a chunk fill a [`Brick`] a `u32` row mask at a time, and leaves of a chunk
//! or larger (`level ≥ 5`) record one wholly occupied block without allocating 4 KiB bricks. A
//! posed body is then asked through [`Occupancy::cast_posed`]: the ray is taken into the body's
//! frame (translated by the body's position and turned back by its rotation), where the query is
//! exactly the one the world is asked. A body with no turn is only translated, so its ray is
//! the world ray less the position, without a turn's rounding.
//!
//! **What is one hit.** The hit's cell is a finest cell of the tree; [`leaf_of`] names the leaf
//! that holds it. The distance `t` is in the direction's units, the same for the body's frame and
//! the world's (a turn and a translation do not scale a ray).

use std::collections::{HashMap, HashSet};

use crate::voxel::VoxTree;
use crate::voxel::morton::{SIDE, decode, encode};
use crate::voxel::tree::Leaf;
use crate::voxel::world::{BRICK_SIDE, Brick, ChunkKey, SUB_SIDE, WorldGrid};
use crate::{Quat, Vec3};

use super::{CHUNK_SHIFT, Cast, Occupancy};

/// Marks cells `lo` to `hi` inclusive (each within `0..32`) of `brick`: one `u32` word mask per
/// `(y, z)` row, and the sub-blocks they touch.
fn fill(brick: &mut Brick, lo: [u32; 3], hi: [u32; 3]) {
    if lo == [0; 3] && hi == [BRICK_SIDE - 1; 3] {
        brick.bits.fill(u32::MAX);
        brick.mask = u64::MAX;
        return;
    }
    let word = (u32::MAX >> (BRICK_SIDE - 1 - (hi[0] - lo[0]))) << lo[0];
    for z in lo[2]..=hi[2] {
        for y in lo[1]..=hi[1] {
            brick.bits[(y + BRICK_SIDE * z) as usize] |= word;
        }
    }
    for c in lo[2] / SUB_SIDE..=hi[2] / SUB_SIDE {
        for b in lo[1] / SUB_SIDE..=hi[1] / SUB_SIDE {
            for a in lo[0] / SUB_SIDE..=hi[0] / SUB_SIDE {
                brick.mask |= 1 << (a + 4 * b + 16 * c);
            }
        }
    }
}

impl Occupancy {
    /// The occupancy of a body's tree: every finest cell of every leaf, on a grid with the tree's
    /// origin and pitch (the body's frame, metres). A sub-chunk leaf is filled a row word at a
    /// time; a leaf of a chunk or larger (`level ≥ 5`) is kept as one wholly occupied block.
    #[must_use]
    pub fn of_tree(tree: &VoxTree) -> Self {
        let grid = WorldGrid {
            origin: tree.grid.origin,
            pitch: tree.grid.pitch,
            supersample: tree.grid.supersample,
        };
        let side = i64::from(BRICK_SIDE);
        let chunk_shift = CHUNK_SHIFT as u8;
        let mut bricks: HashMap<ChunkKey, Brick> = HashMap::new();
        let mut full: Vec<HashSet<ChunkKey>> = Vec::new();
        for leaf in &tree.leaves {
            let first = decode(leaf.key).map(i64::from);
            let span = 1i64 << leaf.level;
            if leaf.level >= chunk_shift && first.iter().all(|&v| v & (span - 1) == 0) {
                let u = (leaf.level - chunk_shift) as usize;
                if full.len() <= u {
                    full.resize_with(u + 1, HashSet::new);
                }
                full[u].insert(ChunkKey::new(
                    first[0] >> leaf.level,
                    first[1] >> leaf.level,
                    first[2] >> leaf.level,
                ));
                continue;
            }
            let (lo, hi) = (first, first.map(|c| c + span - 1));
            // The chunks the leaf touches (one, for a leaf under a chunk's side).
            let chunk = |c: [i64; 3]| c.map(|v| v.div_euclid(side));
            let (klo, khi) = (chunk(lo), chunk(hi));
            for kz in klo[2]..=khi[2] {
                for ky in klo[1]..=khi[1] {
                    for kx in klo[0]..=khi[0] {
                        let k = [kx, ky, kz];
                        let part_lo: [u32; 3] =
                            std::array::from_fn(|a| (lo[a].max(k[a] * side) - k[a] * side) as u32);
                        let part_hi: [u32; 3] =
                            std::array::from_fn(|a| (hi[a].min(k[a] * side + side - 1) - k[a] * side) as u32);
                        let key = ChunkKey::new(kx, ky, kz);
                        fill(bricks.entry(key).or_insert_with(|| Brick::empty(0, key)), part_lo, part_hi);
                    }
                }
            }
        }
        Self::from_parts(grid, bricks, full)
    }

    /// The first cell a ray meets in a body at `position` turned by `rotation` (body frame to
    /// world frame), the ray given in the world's frame: [`Self::cast`] of the ray taken into the
    /// body's frame, `origin − position` turned back by `rotation`, the direction turned back.
    /// The hit's cell is the tree's, and its `t` is in the direction's units as for any ray. An
    /// identity rotation is not applied (so an unturned body's ray is only translated).
    #[must_use]
    pub fn cast_posed(
        &self,
        position: Vec3,
        rotation: Quat,
        origin: Vec3,
        direction: Vec3,
        max_t: f64,
    ) -> Cast {
        let (o, d) = (origin - position, direction);
        if rotation.is_identity() {
            self.cast(o, d, max_t)
        } else {
            self.cast(rotation.rotate_inverse(o), rotation.rotate_inverse(d), max_t)
        }
    }
}

/// The leaf of `tree` that holds finest cell `cell` (indices from the tree's origin), if any.
#[must_use]
pub fn leaf_of(tree: &VoxTree, cell: [i64; 3]) -> Option<Leaf> {
    let side = i64::from(SIDE);
    if cell.iter().any(|&v| v < 0 || v >= side) {
        return None;
    }
    let key = encode(cell.map(|v| v as u32));
    // Leaves are sorted by key and do not overlap: the one that holds the cell is the last whose
    // first cell is not past it.
    let n = tree.leaves.partition_point(|l| l.key <= key);
    let leaf = *tree.leaves.get(n.checked_sub(1)?)?;
    (u64::from(key) < leaf.end()).then_some(leaf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::layers::{Layer, Mode, Stroke, Whole, voxelise_layers};
    use crate::voxel::ray::{Hit, first_contact, plane};
    use crate::voxel::shape::{Cuboid, Sphere};
    use crate::voxel::{Aabb, Budget, Grid, voxelise};

    /// A small random generator (xorshift), the same every run.
    struct Rng(u64);

    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn signed(&mut self) -> f64 {
            2.0 * self.unit() - 1.0
        }
    }

    fn grid(lo: [f64; 3], hi: [f64; 3], pitch: f64, k: u8) -> Grid {
        Grid::around(Aabb::new(Vec3::from_array(lo), Vec3::from_array(hi)), pitch, k).unwrap()
    }

    /// A body of three materials (a steel ball, a lead block off its centre, a copper stroke,
    /// a hole): leaves of several levels, lopsided so that a turn changes what a ray meets.
    fn body() -> VoxTree {
        let ball = Sphere { centre: Vec3::ZERO, radius: 0.3 };
        let block = Cuboid { centre: Vec3::new(0.25, 0.0, 0.0), half: Vec3::new(0.12, 0.2, 0.17) };
        let stroke =
            Stroke { points: vec![Vec3::new(-0.3, -0.2, 0.1), Vec3::new(0.3, 0.1, 0.15)], radius: 0.07 };
        let hole = crate::voxel::layers::Moved { inner: Whole(&ball), by: Vec3::new(0.0, 0.0, -0.32) };
        let (ball_r, block_r) = (Whole(&ball), Whole(&block));
        let layers = [
            Layer { region: &ball_r, material: 0, mode: Mode::Add },
            Layer { region: &block_r, material: 1, mode: Mode::Add },
            Layer { region: &stroke, material: 2, mode: Mode::Paint },
            Layer { region: &hole, material: 0, mode: Mode::Erase },
        ];
        let g = grid([-0.31, -0.31, -0.31], [0.38, 0.31, 0.31], 0.02, 3);
        voxelise_layers(&layers, &g, &[7850.0, 11340.0, 8960.0], Budget::DEFAULT).unwrap()
    }

    /// Every finest cell of every leaf, as indices from the tree's origin: the reference the
    /// occupancy is checked against (made a cell at a time, with none of `fill`'s arithmetic).
    fn leaf_cells(tree: &VoxTree) -> Vec<[i64; 3]> {
        let mut cells = Vec::new();
        for leaf in &tree.leaves {
            let first = decode(leaf.key).map(i64::from);
            for k in 0..leaf.cells() {
                let c = decode(leaf.key + k).map(i64::from);
                assert!((0..3).all(|a| c[a] >= first[a]));
                cells.push(c);
            }
        }
        cells.sort_unstable();
        cells
    }

    #[test]
    fn a_body_s_occupancy_is_its_leaves_cells() {
        // Criterion (written first): the occupied cells of `of_tree` are exactly the finest cells
        // of the tree's leaves, for a body of leaves of several levels and for one leaf of level 6
        // that spans eight chunks; `leaf_of` names, for every cell, the leaf that holds it, and
        // none for a cell outside. Controls: a tree one leaf short differs; a cell beside the
        // body, or at a negative index, has no leaf.
        let tree = body();
        let levels: std::collections::BTreeSet<u8> = tree.leaves.iter().map(|l| l.level).collect();
        assert!(levels.len() >= 3, "the body's leaves are of several levels: {levels:?}");
        let materials: std::collections::BTreeSet<u8> = tree.leaves.iter().map(|l| l.material).collect();
        assert!(materials.len() >= 2, "and of several materials: {materials:?}");
        let o = Occupancy::of_tree(&tree);
        let mut cells = o.cells();
        cells.sort_unstable();
        assert_eq!(cells, leaf_cells(&tree), "the cells are the leaves' cells");
        let mut short = tree.clone();
        short.leaves.remove(short.leaves.len() / 2);
        assert_ne!(cells, leaf_cells(&short), "control: a leaf fewer is another set of cells");
        for leaf in &tree.leaves {
            for k in 0..leaf.cells() {
                let c = decode(leaf.key + k).map(i64::from);
                assert_eq!(leaf_of(&tree, c), Some(*leaf), "the leaf of cell {c:?}");
            }
        }
        assert_eq!(leaf_of(&tree, [-1, 0, 0]), None, "a negative index has no leaf");
        assert_eq!(leaf_of(&tree, [0, -1, 0]), None, "a negative y index has no leaf");
        assert_eq!(leaf_of(&tree, [0, 0, -1]), None, "a negative z index has no leaf");
        let outside = [1023, 1023, 1023];
        assert_eq!(leaf_of(&tree, outside), None, "a cell past the body has no leaf");
        // I1: `morton::encode` masks each axis with `0x3ff` (`SIDE = 1024`), so without a range
        // check `[1024 + 15, 15, 15]` aliases the occupied centre cell `[15, 15, 15]`.
        assert!(leaf_of(&tree, [15, 15, 15]).is_some(), "cell [15, 15, 15] is occupied");
        assert_eq!(
            encode([1024 + 15, 15, 15]),
            encode([15, 15, 15]),
            "control: morton::encode wraps modulo 1024 without leaf_of's guard"
        );
        assert_eq!(leaf_of(&tree, [1024 + 15, 15, 15]), None, "x >= SIDE does not wrap onto [15, 15, 15]");
        assert_eq!(leaf_of(&tree, [15, 1024 + 15, 15]), None, "y >= SIDE does not wrap onto [15, 15, 15]");
        assert_eq!(leaf_of(&tree, [15, 15, 1024 + 15]), None, "z >= SIDE does not wrap onto [15, 15, 15]");
        // One leaf across eight chunks: a cube of 64 cells a side.
        let cube = Cuboid { centre: Vec3::ZERO, half: Vec3::new(0.64, 0.64, 0.64) };
        let g = grid([-0.64; 3], [0.64; 3], 0.02, 1);
        let big = voxelise(&cube, &g, 1.0, 0).unwrap();
        assert!(big.leaves.iter().any(|l| l.level >= 6), "a leaf of 2³ chunks: {:?}", big.leaves.len());
        let o = Occupancy::of_tree(&big);
        assert_eq!(o.cells().len(), 64 * 64 * 64);
        let mut cells = o.cells();
        cells.sort_unstable();
        assert_eq!(cells, leaf_cells(&big));
        // A 1024³ root-leaf tree (`level = 10`): `leaf_of` holds at the boundary `1023` vs `1024`
        // on every axis, and `of_tree` keeps the leaf as one coarse block (< 4 KiB, not 138 MiB).
        let root_leaf = Leaf { key: 0, level: 10, count: 1, material: 0 };
        let root_grid = Grid { origin: Vec3::ZERO, pitch: 0.01, depth: 10, cells: [SIDE; 3], supersample: 1 };
        let root_tree = VoxTree::build_within(root_grid, vec![root_leaf], 1.0, Budget::DEFAULT).unwrap();
        assert_eq!(leaf_of(&root_tree, [0, 0, 0]), Some(root_leaf));
        assert_eq!(leaf_of(&root_tree, [1023, 1023, 1023]), Some(root_leaf));
        assert_eq!(leaf_of(&root_tree, [1024, 0, 0]), None);
        assert_eq!(leaf_of(&root_tree, [0, 1024, 0]), None);
        assert_eq!(leaf_of(&root_tree, [0, 0, 1024]), None);
        let root_occ = Occupancy::of_tree(&root_tree);
        assert!(
            root_occ.bytes() < 4_096,
            "a 1024³ root leaf stays compact ({} bytes, not 138 MiB)",
            root_occ.bytes()
        );
        let hit =
            root_occ.cast_posed(Vec3::ZERO, Quat::IDENTITY, Vec3::new(-1.0, 5.005, 5.005), Vec3::X, 2.0);
        assert_eq!(hit.hit, Some(Hit { cell: [0, 500, 500], t: 1.0 }));
        let miss =
            root_occ.cast_posed(Vec3::ZERO, Quat::IDENTITY, Vec3::new(-1.0, 10.25, 5.005), Vec3::X, 20.0);
        assert_eq!(miss.hit, None);
        let swept = root_occ.sweep(Vec3::new(-0.5, 5.005, 5.005), Vec3::X, [0.005; 3], 2.0);
        assert_eq!(swept.hit.map(|h| h.cell), Some([0, 500, 500]));
        assert_eq!(
            root_occ.highest_overlapping(Vec3::new(5.0, 5.0, 10.20), Vec3::new(5.02, 5.02, 10.30)),
            Some(1023)
        );
        assert_eq!(
            root_occ.overlapping(Vec3::new(5.001, 5.001, 5.001), Vec3::new(5.009, 5.009, 5.009)),
            vec![[500, 500, 500]]
        );
    }

    /// The brute force: every finest cell of every leaf (or of the leaves that the ray meets at
    /// all), each tested by its own slabs ([`first_contact`]), the least entry, ties to the least
    /// cell, in the body's frame. `skip` leaves one cell out.
    fn brute(
        tree: &VoxTree,
        o: &Occupancy,
        origin: Vec3,
        direction: Vec3,
        max_t: f64,
        skip: Option<[i64; 3]>,
    ) -> Option<Hit> {
        let g = *o.grid();
        let mut best: Option<Hit> = None;
        for leaf in &tree.leaves {
            let lo = decode(leaf.key).map(i64::from);
            let hi = lo.map(|c| c + (1i64 << leaf.level) - 1);
            let (n, f) = first_contact(&g, origin, direction, lo, hi, [0.0; 3], max_t);
            if n >= f {
                continue;
            }
            for k in 0..leaf.cells() {
                let cell = decode(leaf.key + k).map(i64::from);
                if Some(cell) == skip {
                    continue;
                }
                let (n, f) = first_contact(&g, origin, direction, cell, cell, [0.0; 3], max_t);
                if n < f && best.is_none_or(|b| (n, cell) < (b.t, b.cell)) {
                    best = Some(Hit { cell, t: n });
                }
            }
        }
        best
    }

    /// A ray in the world's frame aimed at the body (kind 0), along an axis of the body's frame
    /// (1), or through a lattice point of the tree along a small integer direction (2: edges and
    /// corners exactly): `(origin, direction, max_t)`, the body's frame mapped by `pose`.
    fn ray(rng: &mut Rng, kind: u32, tree: &VoxTree, pose: crate::Pose) -> (Vec3, Vec3, f64) {
        let to_world = |p: Vec3| pose.position + pose.rotation.rotate(p);
        let turn = |d: Vec3| pose.rotation.rotate(d);
        let (g, cells) = (tree.grid, tree.grid.cells.map(f64::from));
        let inside = |rng: &mut Rng| {
            Vec3::new(
                g.origin.x + g.pitch * cells[0] * rng.unit(),
                g.origin.y + g.pitch * cells[1] * rng.unit(),
                g.origin.z + g.pitch * cells[2] * rng.unit(),
            )
        };
        match kind {
            0 => {
                let from = Vec3::new(rng.signed(), rng.signed(), rng.signed()) * 1.2;
                let at = to_world(inside(rng));
                let span = at - (pose.position + from);
                let dist = span.length();
                let unit = span * (1.0 / dist);
                // Half unit, half non-unit speed; a third cut off near `at` (before or mid-body).
                let speed = if rng.unit() < 0.5 { 1.0 } else { 0.25 + 3.0 * rng.unit() };
                let reach = if rng.unit() < 0.35 { dist * (0.65 + 0.5 * rng.unit()) } else { 3.0 };
                (pose.position + from, unit * speed, reach / speed)
            }
            1 => {
                let mut d = [0.0; 3];
                d[(rng.unit() * 3.0) as usize % 3] = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
                let at = to_world(inside(rng));
                let speed = if rng.unit() < 0.5 { 1.0 } else { 0.25 + 3.0 * rng.unit() };
                let reach = if rng.unit() < 0.35 { 1.5 * (0.75 + 0.4 * rng.unit()) } else { 3.0 };
                // An origin on a line through a point of the body, parallel to the axis.
                (at - turn(Vec3::from_array(d)) * 1.5, turn(Vec3::from_array(d)) * speed, reach / speed)
            }
            _ => {
                let lattice = |a: usize, rng: &mut Rng| {
                    g.origin.to_array()[a] + g.pitch * (rng.unit() * (cells[a] + 4.0)).floor() - 2.0 * g.pitch
                };
                let p = Vec3::new(lattice(0, rng), lattice(1, rng), lattice(2, rng));
                let step = |rng: &mut Rng| (rng.unit() * 5.0).floor() - 2.0;
                let d = loop {
                    let v = Vec3::new(step(rng), step(rng), step(rng));
                    if v != Vec3::ZERO {
                        break v;
                    }
                };
                (to_world(p), turn(d), 1.0)
            }
        }
    }

    /// The poses the test uses: translated only, a quarter turn about z, an awkward turn.
    fn poses() -> [crate::Pose; 3] {
        let at = Vec3::new(3.0, -2.0, 1.5);
        [
            crate::Pose::at(at),
            crate::Pose { position: at, rotation: Quat::from_axis_turns(Vec3::Z, 0.25) },
            crate::Pose {
                position: at,
                rotation: Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0) * (1.0 / 14f64.sqrt()), 0.64),
            },
        ]
    }

    /// The ray as the body sees it: `cast_posed`'s own taking-into-the-frame, restated.
    fn local(pose: crate::Pose, origin: Vec3, direction: Vec3) -> (Vec3, Vec3) {
        let o = origin - pose.position;
        if pose.rotation.is_identity() {
            (o, direction)
        } else {
            (pose.rotation.rotate_inverse(o), pose.rotation.rotate_inverse(direction))
        }
    }

    #[test]
    fn a_body_s_rays_are_brute_force() {
        // E8 for bodies (TASK-S25-32). Criterion (written first): for 3 poses (translated; a
        // quarter turn about z; an awkward turn) and 12,000 rays each (aimed at the body, along
        // its axes, through its lattice points along small integer directions), the first hit of
        // `cast_posed` is the same cell and the same distance bits as the brute force over every
        // cell of every leaf, in the body's frame, or none where it finds none; and the hit
        // point, put back by the pose, lies on its cell's box. Each kind of ray hits in at least
        // 10 % of the cases (so that "none" is not what is being compared).
        let tree = body();
        let o = Occupancy::of_tree(&tree);
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for (p, pose) in poses().into_iter().enumerate() {
            let mut hits = [0usize; 3];
            for k in 0..12_000u32 {
                let kind = k % 3;
                let (origin, direction, max_t) = ray(&mut rng, kind, &tree, pose);
                let got = o.cast_posed(pose.position, pose.rotation, origin, direction, max_t);
                assert!(!got.stopped);
                let (lo, ld) = local(pose, origin, direction);
                let want = brute(&tree, &o, lo, ld, max_t, None);
                assert_eq!(
                    got.hit.map(|h| (h.cell, h.t.to_bits())),
                    want.map(|h| (h.cell, h.t.to_bits())),
                    "pose {p} ray {k} (kind {kind}) from {origin:?} along {direction:?} to {max_t}"
                );
                if let Some(h) = got.hit {
                    hits[kind as usize] += 1;
                    let point = origin + direction * h.t;
                    let back = pose.rotation.rotate_inverse(point - pose.position).to_array();
                    let g = o.grid();
                    for a in 0..3 {
                        let (lo, hi) = (plane(g, a, h.cell[a]), plane(g, a, h.cell[a] + 1));
                        assert!(back[a] >= lo - 1e-9 && back[a] <= hi + 1e-9, "pose {p} ray {k}: axis {a}");
                    }
                    // The hit is in a leaf of the tree, whatever its material.
                    assert!(leaf_of(&tree, h.cell).is_some());
                }
            }
            println!(
                "pose {p}: rays that hit, by kind (aimed, along an axis, lattice): {hits:?} of 4,000 each"
            );
            assert!(hits.iter().all(|h| *h >= 400), "pose {p}: each kind hits often enough: {hits:?}");
        }
    }

    #[test]
    fn a_body_s_rays_are_brute_force_control() {
        // Controls of the above. (1) One occupancy bit cleared (the first hit's cell) changes
        // that ray's hit, and the query follows the brute force with that cell left out. (2) A
        // turn that is not applied (the identity in its place) differs from the brute force on
        // many rays of the awkward pose; the quarter turn about z too. (3) Another body's
        // occupancy answers differently for the same rays: an occupancy kept for the wrong tree
        // (a cache that missed an edit) would be caught.
        let tree = body();
        let mut o = Occupancy::of_tree(&tree);
        let mut rng = Rng(7);
        let pose = poses()[2];
        let (origin, direction, max_t, first) = loop {
            let (origin, direction, max_t) = ray(&mut rng, 0, &tree, pose);
            let got = o.cast_posed(pose.position, pose.rotation, origin, direction, max_t);
            if let Some(h) = got.hit {
                break (origin, direction, max_t, h);
            }
        };
        let local_cell = first.in_chunk();
        let brick = o.brick_mut(first.chunk()).expect("the hit's chunk");
        let i = local_cell[0] + 32 * (local_cell[1] + 32 * local_cell[2]);
        brick.bits[(i / 32) as usize] &= !(1 << (i % 32));
        let after = o.cast_posed(pose.position, pose.rotation, origin, direction, max_t).hit;
        assert_ne!(after.map(|h| h.cell), Some(first.cell), "the cleared bit's cell is not hit");
        let (lo, ld) = local(pose, origin, direction);
        assert_eq!(
            after.map(|h| (h.cell, h.t.to_bits())),
            brute(&tree, &o, lo, ld, max_t, Some(first.cell)).map(|h| (h.cell, h.t.to_bits()))
        );
        let o = Occupancy::of_tree(&tree);
        for (p, pose) in poses().into_iter().enumerate().skip(1) {
            let mut rng = Rng(11);
            let mut differ = 0;
            for _ in 0..3_000 {
                let (origin, direction, max_t) = ray(&mut rng, 0, &tree, pose);
                let ignored =
                    o.cast_posed(pose.position, crate::Quat::IDENTITY, origin, direction, max_t).hit;
                let (lo, ld) = local(pose, origin, direction);
                let want = brute(&tree, &o, lo, ld, max_t, None);
                differ += usize::from(
                    ignored.map(|h| (h.cell, h.t.to_bits())) != want.map(|h| (h.cell, h.t.to_bits())),
                );
            }
            println!("pose {p}: a turn ignored differs on {differ} of 3,000 rays");
            assert!(differ > 300, "pose {p}: ignoring the turn is caught: {differ}");
        }
        // (3) Another body's occupancy answers differently for the same ray.
        let ball = Sphere { centre: Vec3::ZERO, radius: 0.3 };
        let g = grid([-0.31; 3], [0.31; 3], 0.02, 1);
        let other = Occupancy::of_tree(&voxelise(&ball, &g, 1.0, 0).unwrap());
        let mut rng = Rng(13);
        let mut differ = 0;
        for _ in 0..1_000 {
            let (origin, direction, max_t) = ray(&mut rng, 0, &tree, poses()[0]);
            let (a, b) = (
                o.cast_posed(poses()[0].position, Quat::IDENTITY, origin, direction, max_t).hit,
                other.cast_posed(poses()[0].position, Quat::IDENTITY, origin, direction, max_t).hit,
            );
            differ += usize::from(a.map(|h| (h.cell, h.t.to_bits())) != b.map(|h| (h.cell, h.t.to_bits())));
        }
        assert!(differ > 100, "{differ}");
    }

    #[test]
    fn cast_posed_respects_rotation_sign_and_non_unit_max_t() {
        // M3: (1) Direct world-space handedness check on `poses()[1]` (a +0.25-turn about +z),
        // independent of `rotate_inverse`: the +x lead block (material 1) in body space stands at
        // +y in world space (`at + [0, 0.35, 0]`), while `+x` (`[0.35, 0, 0]`) and `-y`
        // (`[0, -0.35, 0]`) are empty air. Control: turning by the inverse rotation hits `-y` and
        // misses `+y`. (2) Non-unit ray directions (`|d| = 0.4` and `|d| = 2.5`) cut off at
        // `max_t` in `direction`'s units: just short of `hit.t` misses, just past hits with the
        // same cell and `t` bits. Control: passing unscaled metres when `|d| = 0.4` misses.
        let tree = body();
        let o = Occupancy::of_tree(&tree);
        let pose = poses()[1];
        let at = pose.position;
        let down = Vec3::new(0.0, 0.0, -1.0);
        let plus_y = o.cast_posed(at, pose.rotation, at + Vec3::new(0.0, 0.35, 1.0), down, 3.0).hit;
        let hit = plus_y.expect("the +x lead block turned +90° about +z stands at +y");
        assert_eq!(leaf_of(&tree, hit.cell).map(|l| l.material), Some(1), "hit the lead block");
        assert_eq!(
            o.cast_posed(at, pose.rotation, at + Vec3::new(0.35, 0.0, 1.0), down, 3.0).hit,
            None,
            "the unturned +x place is empty after the quarter turn"
        );
        assert_eq!(
            o.cast_posed(at, pose.rotation, at + Vec3::new(0.0, -0.35, 1.0), down, 3.0).hit,
            None,
            "-y is empty (a reversed rotation sign would put the +x block there)"
        );
        let wrong_sign = pose.rotation.conjugate();
        assert_eq!(o.cast_posed(at, wrong_sign, at + Vec3::new(0.0, 0.35, 1.0), down, 3.0).hit, None);
        assert!(
            o.cast_posed(at, wrong_sign, at + Vec3::new(0.0, -0.35, 1.0), down, 3.0).hit.is_some(),
            "control: the opposite rotation sign hits -y instead"
        );

        let awkward = poses()[2];
        let from = awkward.position + Vec3::new(-1.2, 0.4, -0.3);
        let unit = (awkward.position - from).normalised();
        for speed in [0.4, 2.5] {
            let dir = unit * speed;
            let full = o
                .cast_posed(awkward.position, awkward.rotation, from, dir, 10.0)
                .hit
                .expect("aimed at the body's centre");
            let short = o.cast_posed(awkward.position, awkward.rotation, from, dir, full.t - 1e-9).hit;
            assert_eq!(short, None, "speed {speed}: max_t just before hit.t misses");
            let reach = o
                .cast_posed(awkward.position, awkward.rotation, from, dir, full.t + 1e-9)
                .hit
                .expect("speed {speed}: max_t just past hit.t hits");
            assert_eq!((reach.cell, reach.t.to_bits()), (full.cell, full.t.to_bits()));
            if speed < 1.0 {
                let metres = full.t * speed;
                assert_eq!(
                    o.cast_posed(awkward.position, awkward.rotation, from, dir, metres).hit,
                    None,
                    "control: unscaled metres ({metres}) is short of hit.t ({}) when |d| = {speed}",
                    full.t
                );
            }
        }
    }
}
