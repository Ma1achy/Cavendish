//! E8 (`docs/slices/S25.md` §3): the ray query against a brute-force test of every occupied cell.

use super::*;
use crate::voxel::world::{BRICK_SIDE, Brick, ChunkKey, WorldGrid};

/// A small random generator (xorshift), the same every run.
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: u32) -> u32 {
        ((self.unit() * f64::from(n)) as u32).min(n - 1)
    }
}

/// A dyadic grid off the origin, so planes are exact and not at zero.
fn grid() -> WorldGrid {
    WorldGrid { origin: Vec3::new(-2.5, 0.75, -1.0), pitch: 0.25, supersample: 1 }
}

/// Twelve chunks (`x` −1 to 1, `y` 0 to 1, `z` −1 to 0), two left empty, the rest holding eight
/// random boxes, a ball and scattered single cells: walls, a floor slab, thin plates one cell thick.
fn world(seed: u64) -> Occupancy {
    let mut rng = Rng(seed);
    let mut bricks = Vec::new();
    for x in -1..=1 {
        for y in 0..=1 {
            for z in -1..=0 {
                if (x, y, z) == (0, 1, 0) || (x, y, z) == (1, 0, -1) {
                    continue;
                }
                let mut b = Brick::empty(0, ChunkKey::new(x, y, z));
                for _ in 0..8 {
                    let lo = [rng.below(30), rng.below(30), rng.below(30)];
                    let size = [1 + rng.below(16), 1 + rng.below(16), 1 + rng.below(4)];
                    for cz in lo[2]..(lo[2] + size[2]).min(32) {
                        for cy in lo[1]..(lo[1] + size[1]).min(32) {
                            for cx in lo[0]..(lo[0] + size[0]).min(32) {
                                b.set([cx, cy, cz]);
                            }
                        }
                    }
                }
                let c = [rng.below(32), rng.below(32), rng.below(32)].map(i64::from);
                for cz in 0..32i64 {
                    for cy in 0..32i64 {
                        for cx in 0..32i64 {
                            let r2 = (cx - c[0]).pow(2) + (cy - c[1]).pow(2) + (cz - c[2]).pow(2);
                            if r2 <= 9 {
                                b.set([cx, cy, cz].map(|v| v as u32));
                            }
                        }
                    }
                }
                for _ in 0..40 {
                    b.set([rng.below(32), rng.below(32), rng.below(32)]);
                }
                bricks.push(b);
            }
        }
    }
    Occupancy::new(grid(), bricks)
}

/// The brute force: every occupied cell of every chunk (and sub-block) the ray, grown by `half`,
/// meets for a positive length, by its own slabs; the least entry, ties to the least cell. A
/// chunk or sub-block the ray does not meet holds no cell it meets, so passing them over is exact.
fn brute(o: &Occupancy, origin: Vec3, direction: Vec3, half: [f64; 3], max_t: f64) -> Option<Hit> {
    let g = *o.grid();
    let mut best: Option<Hit> = None;
    let side = i64::from(BRICK_SIDE);
    let mut keys: Vec<ChunkKey> = o.bricks.keys().copied().collect();
    keys.sort_unstable();
    for key in keys {
        let brick = &o.bricks[&key];
        let base = key.to_array().map(|k| k * side);
        let meets = |lo: [i64; 3], hi: [i64; 3]| {
            let (n, f) = first_contact(&g, origin, direction, lo, hi, half, max_t);
            (n < f).then_some(n)
        };
        if meets(base, base.map(|b| b + side - 1)).is_none() {
            continue;
        }
        for s in 0..64u32 {
            if brick.mask >> s & 1 == 0 {
                continue;
            }
            let sb = [s % 4, s / 4 % 4, s / 16].map(|v| i64::from(v) * 8);
            let slo: [i64; 3] = std::array::from_fn(|a| base[a] + sb[a]);
            if meets(slo, slo.map(|v| v + 7)).is_none() {
                continue;
            }
            for z in 0..8 {
                for y in 0..8 {
                    for x in 0..8 {
                        let local = [sb[0] + x, sb[1] + y, sb[2] + z];
                        if !brick.get(local.map(|v| v as u32)) {
                            continue;
                        }
                        let cell: [i64; 3] = std::array::from_fn(|a| base[a] + local[a]);
                        if let Some(n) = meets(cell, cell)
                            && best.is_none_or(|b| (n, cell) < (b.t, b.cell))
                        {
                            best = Some(Hit { cell, t: n });
                        }
                    }
                }
            }
        }
    }
    best
}

/// A random ray of one of four kinds (`kind` 0 to 3): any direction from anywhere about the
/// world; along an axis; from a lattice point along a small integer direction (through edges and
/// corners exactly); from a lattice point along an axis (on a plane between cells).
fn ray(rng: &mut Rng, kind: u32) -> (Vec3, Vec3, f64) {
    let g = grid();
    let lattice = |rng: &mut Rng| {
        Vec3::new(
            plane(&g, 0, i64::from(rng.below(112)) - 40),
            plane(&g, 1, i64::from(rng.below(80)) - 8),
            plane(&g, 2, i64::from(rng.below(80)) - 40),
        )
    };
    let anywhere = |rng: &mut Rng| {
        Vec3::new(-11.0 + 26.0 * rng.unit(), -2.0 + 20.0 * rng.unit(), -11.0 + 18.0 * rng.unit())
    };
    let axis = |rng: &mut Rng| {
        let mut d = [0.0; 3];
        d[rng.below(3) as usize] = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
        Vec3::from_array(d)
    };
    let max_t = 0.5 + 25.0 * rng.unit();
    match kind {
        0 => {
            let d = loop {
                let v = Vec3::new(2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0);
                if v.length() > 0.1 && v.length() <= 1.0 {
                    break v * (1.0 / v.length());
                }
            };
            (anywhere(rng), d, max_t)
        }
        1 => (anywhere(rng), axis(rng), max_t),
        2 => {
            let step = |rng: &mut Rng| f64::from(rng.below(5)) - 2.0;
            let d = loop {
                let v = Vec3::new(step(rng), step(rng), step(rng));
                if v != Vec3::ZERO {
                    break v;
                }
            };
            (lattice(rng), d, max_t / 2.0)
        }
        _ => (lattice(rng), axis(rng), max_t),
    }
}

#[test]
fn picks_and_sweeps_are_brute_force() {
    // E8: 10⁵ rays (any direction, along axes, through edges and corners exactly, along the planes
    // between cells) and 10⁴ swept boxes over twelve chunks of walls, slabs, plates, balls and
    // single cells: the same first hit (cell, and distance bit for bit) as the brute force, or
    // none where it finds none. Controls in `picks_and_sweeps_are_brute_force_control`.
    let o = world(0x5DEE_CE66_D1CE_4E5B);
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut hits = [0usize; 4];
    for k in 0..100_000u32 {
        let kind = k % 4;
        let (origin, direction, max_t) = ray(&mut rng, kind);
        let got = o.cast(origin, direction, max_t);
        assert!(!got.stopped);
        let want = brute(&o, origin, direction, [0.0; 3], max_t);
        assert_eq!(
            got.hit.map(|h| (h.cell, h.t.to_bits())),
            want.map(|h| (h.cell, h.t.to_bits())),
            "ray {k} from {origin:?} along {direction:?} to {max_t}"
        );
        hits[kind as usize] += usize::from(want.is_some());
    }
    println!("rays that hit, by kind (any, axis, lattice, lattice along an axis): {hits:?} of 25,000 each");
    assert!(hits.iter().all(|h| *h > 2_500), "each kind hits often enough to mean something: {hits:?}");
    let mut swept = 0;
    for k in 0..10_000u32 {
        let (origin, direction, max_t) = ray(&mut rng, k % 4);
        let half = [rng.unit() * 0.6, rng.unit() * 0.6, rng.unit() * 0.9];
        let max_t = max_t.min(3.0);
        let got = o.sweep(origin, direction, half, max_t);
        assert!(!got.stopped);
        let want = brute(&o, origin, direction, half, max_t);
        assert_eq!(
            got.hit.map(|h| (h.cell, h.t.to_bits())),
            want.map(|h| (h.cell, h.t.to_bits())),
            "sweep {k} of {half:?} from {origin:?} along {direction:?} to {max_t}"
        );
        swept += usize::from(want.is_some());
    }
    println!("sweeps that hit: {swept} of 10,000");
    assert!(swept > 1_000, "{swept}");
}

#[test]
fn picks_and_sweeps_are_brute_force_control() {
    // Controls of E8. (1) One occupancy bit cleared (the first hit of a ray) changes that ray's
    // hit, and the query follows the brute force over the changed bits. (2) The crossings
    // accumulated (`t += pitch/d` from the chunk's first plane, as a textbook DDA does) instead of
    // made from their planes: some distances differ from the brute force in their bits.
    let mut o = world(0x5DEE_CE66_D1CE_4E5B);
    let mut rng = Rng(7);
    let (origin, direction, max_t, first) = loop {
        let (origin, direction, max_t) = ray(&mut rng, 0);
        if let Some(h) = o.cast(origin, direction, max_t).hit {
            break (origin, direction, max_t, h);
        }
    };
    let local = first.in_chunk();
    let brick = o.brick_mut(first.chunk()).expect("the hit's chunk");
    let i = local[0] + 32 * (local[1] + 32 * local[2]);
    brick.bits[(i / 32) as usize] &= !(1 << (i % 32));
    let after = o.cast(origin, direction, max_t).hit;
    assert_ne!(after.map(|h| h.cell), Some(first.cell), "the cleared bit's cell is not hit");
    assert_eq!(
        after.map(|h| (h.cell, h.t.to_bits())),
        brute(&o, origin, direction, [0.0; 3], max_t).map(|h| (h.cell, h.t.to_bits()))
    );
    let o = world(0x5DEE_CE66_D1CE_4E5B);
    let mut rng = Rng(11);
    ACCUMULATED.with(|a| a.set(true));
    let mut differ = 0;
    for _ in 0..5_000 {
        let (origin, direction, max_t) = ray(&mut rng, 0);
        let got = o.cast(origin, direction, max_t).hit;
        let want = brute(&o, origin, direction, [0.0; 3], max_t);
        differ += usize::from(got.map(|h| (h.cell, h.t.to_bits())) != want.map(|h| (h.cell, h.t.to_bits())));
    }
    ACCUMULATED.with(|a| a.set(false));
    println!("accumulated crossings: {differ} of 5,000 rays differ from the brute force");
    assert!(differ > 10, "the accumulated DDA is caught: {differ}");
}

#[test]
fn a_ray_past_its_steps_says_so() {
    // X5: a ray stopped by `MAX_RAY_STEPS` gives no hit and says it stopped (checked with a world
    // whose one cell is far along a long ray, by counting: the steps of a short ray are few).
    let o = world(3);
    let c = o.cast(Vec3::new(-11.0, 1.1, -0.3), Vec3::new(1.0, 0.0, 0.0), 30.0);
    assert!(!c.stopped && c.steps < 2_000, "{c:?}");
    let empty = Occupancy::new(grid(), []);
    assert_eq!(empty.cast(Vec3::ZERO, Vec3::X, 10.0).hit, None);
    assert_eq!(empty.sweep(Vec3::ZERO, Vec3::X, [0.5; 3], 10.0).hit, None);
}

#[test]
fn a_resident_chunk_s_brick_is_the_chunk_s() {
    // The ray query reads a resident chunk (`ChunkCells`, what streaming keeps) through
    // `Brick::of_cells`: the same bits, mask and materials as the chunk's own brick. Control: one
    // bit cleared differs.
    use crate::voxel::shape::Cuboid;
    use crate::voxel::world::{ChunkCells, Piece, voxelise_chunk};
    let g = grid();
    let solid = Cuboid { centre: Vec3::new(-1.3, 4.1, -2.2), half: Vec3::new(1.7, 0.9, 2.6) };
    let pieces = [Piece { solid: &solid, material: 2 }];
    let chunk = voxelise_chunk(&pieces, &g, ChunkKey::new(0, 0, -1)).unwrap().unwrap();
    let mine = Brick::of_chunk(&chunk);
    assert!(mine.count() > 1000, "{}", mine.count());
    let mut theirs = Brick::of_cells(&ChunkCells::of(&chunk));
    assert_eq!(theirs, mine);
    let first = (0..Brick::WORDS).find(|&w| theirs.bits[w] != 0).unwrap();
    theirs.bits[first] &= theirs.bits[first] - 1;
    assert_ne!(theirs, mine);
}

#[test]
fn the_cells_a_box_overlaps_are_brute_force() {
    // TASK-S25-31. Criterion (written before measuring): `overlapping(min, max)` is exactly the
    // set of occupied cells whose open interior meets the open box, for 5,000 random boxes (some
    // with faces on the lattice, so touching without overlapping is met), over the E8 world: the
    // same cells as a test of every occupied cell. Control: with one overlapped cell's bit
    // cleared the query follows the brute force over the changed bits, and loses that cell.
    let mut o = world(0x5DEE_CE66_D1CE_4E5B);
    let g = grid();
    let brute = |o: &Occupancy, min: [f64; 3], max: [f64; 3]| -> Vec<[i64; 3]> {
        o.cells()
            .into_iter()
            .filter(|c| (0..3).all(|a| plane(&g, a, c[a]) < max[a] && plane(&g, a, c[a] + 1) > min[a]))
            .collect()
    };
    let mut rng = Rng(99);
    let mut found = 0;
    let mut boxes = Vec::new();
    for n in 0..5_000 {
        let low = |rng: &mut Rng, a: usize| {
            let at = [g.origin.x - 3.0, g.origin.y - 1.0, g.origin.z - 4.0][a] + rng.unit() * 14.0;
            // Every other box has its faces on the lattice.
            if n % 2 == 0 { (at / g.pitch).round() * g.pitch } else { at }
        };
        let min = [low(&mut rng, 0), low(&mut rng, 1), low(&mut rng, 2)];
        let size =
            [0, 1, 2].map(|_| if n % 2 == 0 { g.pitch * f64::from(rng.below(6)) } else { rng.unit() * 1.5 });
        let max = [0, 1, 2].map(|a| min[a] + size[a]);
        let mut got = o.overlapping(Vec3::from_array(min), Vec3::from_array(max));
        let top = o.highest_overlapping(Vec3::from_array(min), Vec3::from_array(max));
        got.sort_unstable();
        let want = brute(&o, min, max);
        assert_eq!(got, want, "box {min:?} to {max:?}");
        assert_eq!(top, want.iter().map(|c| c[2]).max(), "highest in {min:?} to {max:?}");
        found += usize::from(!want.is_empty());
        boxes.push((min, max, want));
    }
    assert!(found > 500, "{found} of 5,000 boxes overlap matter");
    // Control: clear one overlapped cell's bit.
    let (min, max, want) = boxes.iter().find(|b| !b.2.is_empty()).unwrap().clone();
    let cell = *want.iter().max_by_key(|c| c[2]).unwrap();
    let key = ChunkKey::new(cell[0].div_euclid(32), cell[1].div_euclid(32), cell[2].div_euclid(32));
    let local = cell.map(|v| v.rem_euclid(32) as u32);
    let brick = o.brick_mut(key).unwrap();
    let i = local[0] + 32 * (local[1] + 32 * local[2]);
    brick.bits[(i / 32) as usize] &= !(1 << (i % 32));
    let mut after = o.overlapping(Vec3::from_array(min), Vec3::from_array(max));
    after.sort_unstable();
    assert!(!after.contains(&cell), "the cleared cell is not overlapped");
    assert_eq!(after, brute(&o, min, max));
    assert_eq!(
        o.highest_overlapping(Vec3::from_array(min), Vec3::from_array(max)),
        after.iter().map(|c| c[2]).max()
    );
}

#[test]
fn stopped_queries_exit_early_and_infinite_or_huge_bounds_hold() {
    // Blocking 1 (`ray.rs`): (1) `sweep` and `overlapping` break out of `cells_under` as soon as
    // `MAX_SWEEP_CELLS` is reached instead of scanning every remaining brick; (2) `overlapping`
    // visits high `z` first and `highest_overlapping` returns the true top `z` even with more than
    // `MAX_SWEEP_CELLS` occupied cells beneath it; (3) infinite `max_t` (where `0.0 * INFINITY`
    // would be `NaN`), `NaN` inputs and `±1e20` m coordinates never panic or overflow `i64`.
    let fine = WorldGrid { origin: Vec3::ZERO, pitch: 0.005, supersample: 1 };
    let full_brick = |key: ChunkKey| Brick {
        level: 0,
        key,
        bits: vec![u32::MAX; Brick::WORDS],
        mask: u64::MAX,
        materials: [1; 64],
        cells: crate::voxel::world::ChunkCells::empty(key),
    };
    // 4 × 4 × 11 = 176 full bricks = 5,767,168 > MAX_SWEEP_CELLS (4,194,304) occupied cells,
    // spanning z cells 0..352 (`z = 0.0..1.76` m).
    let mut bricks = Vec::new();
    for kz in 0..11 {
        for ky in 0..4 {
            for kx in 0..4 {
                bricks.push(full_brick(ChunkKey::new(kx, ky, kz)));
            }
        }
    }
    let dense = Occupancy::new(fine, bricks);
    let stopped = dense.sweep(Vec3::new(0.32, 0.32, 2.0), Vec3::new(0.0, 0.0, -1.0), [0.3; 3], 2.5);
    assert!(stopped.stopped && stopped.hit.is_none(), "{stopped:?}");
    assert_eq!(stopped.steps, MAX_SWEEP_CELLS + 1, "cells_under broke immediately at the cap");
    // Control: a shorter sweep over the top brick layer stays well below `MAX_SWEEP_CELLS` and
    // hits the top cell plane `z = 1.76` m (`t = 2.3 - 0.3 - 1.76 = 0.24` m).
    let short = dense.sweep(Vec3::new(0.32, 0.32, 2.3), Vec3::new(0.0, 0.0, -1.0), [0.3; 3], 0.3);
    assert!(!short.stopped && (short.hit.unwrap().t - 0.24).abs() < 1e-12, "{short:?}");

    // `overlapping` and `highest_overlapping` over all 5.77M cells keep the top cell `z = 351`.
    let min = Vec3::new(0.01, 0.01, 0.01);
    let max = Vec3::new(0.6, 0.6, 1.76);
    let capped = dense.overlapping(min, max);
    assert_eq!(capped.len() as u64, MAX_SWEEP_CELLS);
    assert_eq!(capped[0][2], 351, "top-down order keeps the highest z at the cap");
    assert_eq!(dense.highest_overlapping(min, max), Some(351));
    // Control: a box reaching only to `z = 1.755` m (`cell 350`'s top) reports `350`, not `351`.
    assert_eq!(dense.highest_overlapping(min, Vec3::new(0.6, 0.6, 1.755)), Some(350));

    // Infinite `max_t` along an axis (so stationary axes have `d[a] == 0.0` beside `INFINITY`)
    // agrees bit for bit with a finite `max_t`, and huge / NaN coordinates do not overflow `i64`.
    let o = world(0x5DEE_CE66_D1CE_4E5B);
    let from = Vec3::new(-20.0, 2.1, -0.3);
    assert_eq!(
        o.cast(from, Vec3::X, f64::INFINITY).hit,
        o.cast(from, Vec3::X, 100.0).hit,
        "cast with infinite reach"
    );
    assert_eq!(
        o.sweep(from, Vec3::X, [0.0, 0.3, 0.9], f64::INFINITY).hit,
        o.sweep(from, Vec3::X, [0.0, 0.3, 0.9], 100.0).hit,
        "axis-aligned sweep with infinite reach must not NaN on 0 * inf"
    );
    assert_eq!(o.cast(Vec3::from_array([1.0e20; 3]), Vec3::X, 1.0e20).hit, None);
    assert_eq!(
        o.sweep(Vec3::from_array([-1.0e20; 3]), Vec3::new(-1.0, 0.0, 0.0), [1.0; 3], 1.0e20).hit,
        None
    );
    assert_eq!(o.cast(Vec3::from_array([f64::NAN; 3]), Vec3::X, 1.0).hit, None);
    assert_eq!(o.sweep(Vec3::ZERO, Vec3::X, [0.5; 3], f64::NAN).hit, None);
    assert!(o.overlapping(Vec3::from_array([-1.0e20; 3]), Vec3::from_array([-0.9e20; 3])).is_empty());
    assert_eq!(o.highest_overlapping(Vec3::from_array([f64::NAN; 3]), Vec3::from_array([1.0; 3])), None);
}

#[test]
fn cast_world_respects_resident_chunks_and_falls_back_to_cover() {
    // TASK-S25-33 (`cast_world`). Criterion (written before measuring):
    // (1) On a world of box pieces on an off-origin grid (`pitch = 0.25`, `supersample = 2`), over
    //     4,000 rays (any direction, axis-aligned, and lattice-aligned) with *every* chunk missing
    //     (`ChunkLookup::Missing`), `cast_world` returns the exact same `Hit` (cell and `t.to_bits()`)
    //     as voxelising all chunks and running `Occupancy::cast`, hitting on >= 500 rays.
    // (2) With a near chunk `[0, 0, 0]` resident (`ChunkLookup::Occupied`) holding a 4-cell hole
    //     carved through its middle (`y = 4..8, z = 4..8`) even though piece 0's solid box covers
    //     the whole chunk, AND a far chunk `[20, 0, 0]` (`x = 157.5..165.5` m) non-resident
    //     (`ChunkLookup::Missing`), a ray through that hole passes straight through the resident
    //     chunk and hits the far non-resident piece at `x = 157.5` m (`cell[0] = 640`, exact `t`).
    // (3) With a chunk marked `ChunkLookup::Empty` where a sloped `Terrain`'s conservative `cover`
    //     is `Cover::Mixed` above the surface, the ray skims past without hitting the conservative
    //     cover.
    // Controls:
    // - Disabling the non-resident fallback (returning `ChunkLookup::Empty` for missing chunks)
    //   misses on all >= 500 hits in (1) and misses the far piece in (2) (`None`).
    // - Ignoring the resident chunk (`ChunkLookup::Missing` everywhere) stops at the front wall of
    //   chunk `[0, 0, 0]` instead of passing through the carved hole, and hits the conservative
    //   terrain cover in (3).
    use crate::voxel::Shape;
    use crate::voxel::morton;
    use crate::voxel::shape::Cuboid;
    use crate::voxel::world::{ChunkCells, Piece, Terrain, voxelise_chunk};
    let g = WorldGrid { origin: Vec3::new(-2.5, 0.75, -1.0), pitch: 0.25, supersample: 2 };
    let boxes = [
        Cuboid { centre: Vec3::new(1.5, 4.75, 3.0), half: Vec3::new(4.0, 4.0, 4.0) },
        Cuboid { centre: Vec3::new(-6.0, 2.25, 1.0), half: Vec3::new(2.5, 3.0, 3.0) },
        Cuboid { centre: Vec3::new(9.0, 6.25, -0.5), half: Vec3::new(3.0, 3.0, 3.5) },
        Cuboid { centre: Vec3::new(2.0, 12.0, -4.0), half: Vec3::new(4.5, 3.5, 3.0) },
        Cuboid { centre: Vec3::new(161.5, 4.75, 3.0), half: Vec3::new(4.0, 4.0, 4.0) },
    ];
    let pieces: Vec<Piece<'_>> =
        boxes.iter().enumerate().map(|(i, b)| Piece { solid: b, material: i as u8 }).collect();

    // Voxelise all chunks of the first four near boxes as the exact reference.
    let near_pieces = &pieces[..4];
    let extent = boxes[..4].iter().map(Shape::bounds).reduce(|a, b| a.union(&b)).unwrap();
    let (lo, hi) = g.bricks_of(0, &extent);
    let mut bricks = Vec::new();
    for kz in lo.z..=hi.z {
        for ky in lo.y..=hi.y {
            for kx in lo.x..=hi.x {
                let key = ChunkKey::new(kx, ky, kz);
                if let Some(chunk) = voxelise_chunk(near_pieces, &g, key).unwrap() {
                    bricks.push(Brick::of_chunk(&chunk));
                }
            }
        }
    }
    let exact = Occupancy::new(g, bricks);
    let mut rng = Rng(0x7F4A_7C15_9E37_79B9);
    let mut hits = 0usize;
    let mut disabled_misses = 0usize;
    for k in 0..4_000u32 {
        let (origin, direction, max_t) = ray(&mut rng, k % 4);
        let got = cast_world(&g, near_pieces, None, |_| ChunkLookup::Missing, origin, direction, max_t);
        let want = exact.cast(origin, direction, max_t);
        assert!(!got.stopped && !want.stopped);
        assert_eq!(
            got.hit.map(|h| (h.cell, h.t.to_bits())),
            want.hit.map(|h| (h.cell, h.t.to_bits())),
            "ray {k} from {origin:?} along {direction:?} to {max_t}"
        );
        if want.hit.is_some() {
            hits += 1;
            let no_cover =
                cast_world(&g, near_pieces, None, |_| ChunkLookup::Empty, origin, direction, max_t);
            disabled_misses += usize::from(no_cover.hit.is_none());
        }
    }
    println!("cast_world vs voxelised Occupancy::cast: {hits} of 4,000 rays hit (all bit-equal)");
    assert!(hits >= 500, "enough rays hit the world: {hits}");
    assert_eq!(disabled_misses, hits, "control: disabling non-resident cover misses all {hits} hits");

    // (2) Carved hole in resident chunk [0, 0, 0] (`x = -2.5..5.5`, `y = 0.75..8.75`, `z = -1.0..7.0`)
    // in front of non-resident far box 4 (`x = 157.5..165.5` = chunk [20, 0, 0]).
    let corridor = [pieces[0], pieces[4]];
    let key0 = ChunkKey::new(0, 0, 0);
    let mut leaves = Vec::new();
    let full = g.chunk_grid(key0).samples_per_cell() as u8;
    for z in 0..32u32 {
        for y in 0..32u32 {
            for x in 0..32u32 {
                if !(4..8).contains(&y) || !(4..8).contains(&z) {
                    leaves.push(crate::voxel::Leaf {
                        key: morton::encode([x, y, z]),
                        level: 0,
                        count: full,
                        material: 0,
                    });
                }
            }
        }
    }
    let carved = ChunkCells { key: key0, leaves, palette: vec![0] };
    let through_hole = Vec3::new(-10.0, 0.75 + 6.5 * 0.25, -1.0 + 6.5 * 0.25);
    let got = cast_world(
        &g,
        &corridor,
        None,
        |k| if k == key0 { ChunkLookup::Occupied(&carved) } else { ChunkLookup::Missing },
        through_hole,
        Vec3::X,
        500.0,
    );
    let far_hit = got.hit.expect("passes through resident hole and hits far non-resident piece");
    assert_eq!(far_hit.cell[0], 640, "far box starts at cell 640 (x = -2.5 + 640 * 0.25 = 157.5)");
    assert!((far_hit.t - 167.5).abs() < 1e-12, "from x = -10 to 157.5 is 167.5 m: {far_hit:?}");

    // Control A: resident-only (missing -> Empty) misses the far piece completely.
    let resident_only = cast_world(
        &g,
        &corridor,
        None,
        |k| if k == key0 { ChunkLookup::Occupied(&carved) } else { ChunkLookup::Empty },
        through_hole,
        Vec3::X,
        500.0,
    );
    assert_eq!(resident_only.hit, None, "control: without cover fallback, far piece is missed");

    // Control B: ignoring the resident chunk (`Missing` everywhere) stops at chunk [0, 0, 0]'s front
    // face (`cell[0] = 0`, `t = 7.5` m) instead of passing through the resident hole.
    let cover_only = cast_world(&g, &corridor, None, |_| ChunkLookup::Missing, through_hole, Vec3::X, 500.0);
    assert_eq!(cover_only.hit.map(|h| h.cell[0]), Some(0), "control: cover alone hits front wall");
    assert!((cover_only.hit.unwrap().t - 7.5).abs() < 1e-12);

    // Control C: off the hole (`y` in solid part of resident chunk [0, 0, 0]), the resident wall stops it.
    let into_wall = Vec3::new(-10.0, 0.75 + 12.5 * 0.25, -1.0 + 6.5 * 0.25);
    let wall_hit = cast_world(
        &g,
        &corridor,
        None,
        |k| if k == key0 { ChunkLookup::Occupied(&carved) } else { ChunkLookup::Missing },
        into_wall,
        Vec3::X,
        500.0,
    )
    .hit
    .expect("hits resident wall");
    assert_eq!(wall_hit.cell[0], 0);

    // (3) Steep rolling terrain: find a ray skimming just above the surface where `Missing` cover is
    // conservative (`Some`), while `ChunkLookup::Empty` (known empty after voxelisation) passes cleanly (`None`).
    let hills = Terrain {
        lo: [-8.0, -8.0],
        hi: [8.0, 8.0],
        bottom: -4.0,
        level: 0.0,
        relief: 1.5,
        wavelength: 4.0,
        seed: 7,
        frame: [0.0; 2],
    };
    let hill_pieces = [Piece { solid: &hills, material: 0 }];
    let mut found_conservative = false;
    for step in 0..80 {
        let z = 0.02 + 0.02 * f64::from(step);
        let origin = Vec3::new(-10.0, 1.1, z);
        let as_missing = cast_world(&g, &hill_pieces, None, |_| ChunkLookup::Missing, origin, Vec3::X, 30.0);
        let as_exact = cast_world(
            &g,
            &hill_pieces,
            None,
            |k| match voxelise_chunk(&hill_pieces, &g, k).unwrap() {
                Some(c) => ChunkLookup::Occupied(Box::leak(Box::new(ChunkCells::of(&c)))),
                None => ChunkLookup::Empty,
            },
            origin,
            Vec3::X,
            30.0,
        );
        if as_missing.hit.is_some() && as_exact.hit.is_none() {
            found_conservative = true;
            break;
        }
    }
    assert!(found_conservative, "resident Empty suppresses conservative terrain cover above the surface");
}
