//! `LT-11` on the surface mesh (`TASK-S25-57`): the 3D structure fixtures of `TASK-S25-62` drawn by
//! [`cav_core::voxel::coarse::mesh`] instead of by the fraction field's cells.
//!
//! A fixture's finest matter is pooled to coarse bricks (a cell's fraction is the mean of the `s³`
//! finest cells under it, which is what the bottom-up build gives), every brick with matter is meshed with
//! its neighbours, and the meshes are **rasterised** back to the finest cells: a cell is drawn when its
//! centre is inside the closed surface (counted along its column by the sign of each crossing's
//! facing). The result is a [`Grid`] like [`coarsen`]'s, so `Fixture::air_kept`, `recall` and `own_e` read it unchanged.
//!
//! **Pass criteria, written before measuring** (`LT-11`'s, the task's words and the review of PR 394):
//! at **lift 0** (the audit's alignment) the mesh passes `LT-11` at every applicable level of every structure,
//! as the fraction field's cells do (`FRACTION`): the gap kept at least 95 % **and** the feature present
//! (recall ≥ 0.5) or its own `E` ≥ 0.8 × its thickness. At the other fifteen lifts the failing set is
//! **recorded** (the cells' set is bridge at 0.8 m lifts 3 and 11, tree at 0.8 m lifts 5, 6, 7, 13, 14, 15): the task
//! said QEF placement has to empty it **or** the criterion has to say "at the audit's alignment" with a reason,
//! which is the owner's call; what is asserted here is only what was measured, the set pinned, with its
//! controls. Controls: the same scene with its feature deleted fails the present check; a height field (the
//! cells' control) fails the gap at 0 %; the rasteriser draws the volume the meshes enclose
//! (`the_rasteriser_draws_the_volume_the_mesh_encloses`: within 2 % of the sum of `signed_volume`; counting every
//! crossing the same is off by far more).

use cav_core::voxel::coarse::mesh::{Mesher, Neighbourhood, SurfaceMesh};
use cav_core::voxel::coarse::{CoarseBrick, SIDE, index};
use cav_core::voxel::world::ChunkKey;

use super::{FACTORS, Fixture, Grid, PITCH, Rule, Structure};

/// The bricks of `level` (cells of `s = 2^level` finest cells) that pool `grid`: `(key, brick)` for each one with matter.
fn pool(grid: &Grid, level: u8) -> Vec<(ChunkKey, CoarseBrick)> {
    let s = 1usize << level;
    let cells = grid.n.map(|n| n.div_ceil(s));
    let bricks = cells.map(|c| c.div_ceil(SIDE));
    let mut out = Vec::new();
    for kz in 0..bricks[2] {
        for ky in 0..bricks[1] {
            for kx in 0..bricks[0] {
                let key = ChunkKey::new(kx as i64, ky as i64, kz as i64);
                let mut brick = CoarseBrick::empty(level, key);
                let mut any = false;
                for z in 0..SIDE {
                    for y in 0..SIDE {
                        for x in 0..SIDE {
                            let c = [kx * SIDE + x, ky * SIDE + y, kz * SIDE + z];
                            let mut count = 0usize;
                            for dz in 0..s {
                                for dy in 0..s {
                                    for dx in 0..s {
                                        let f = [c[0] * s + dx, c[1] * s + dy, c[2] * s + dz];
                                        if f[0] < grid.n[0]
                                            && f[1] < grid.n[1]
                                            && f[2] < grid.n[2]
                                            && grid.get(f)
                                        {
                                            count += 1;
                                        }
                                    }
                                }
                            }
                            if count > 0 {
                                any = true;
                                let i = index([x, y, z]);
                                brick.fraction[i] = (count as f64 / (s * s * s) as f64) as f32;
                                brick.mass[i] = f64::from(brick.fraction[i]);
                            }
                        }
                    }
                }
                if any {
                    out.push((key, brick));
                }
            }
        }
    }
    out
}

/// The meshes of every pooled brick, each with the neighbours that exist.
fn meshes(bricks: &[(ChunkKey, CoarseBrick)]) -> Vec<SurfaceMesh> {
    let find = |k: ChunkKey| bricks.iter().find(|(key, _)| *key == k).map(|(_, b)| b);
    let mut mesher = Mesher::new();
    bricks
        .iter()
        .map(|(key, brick)| {
            let mut hood = Neighbourhood::alone(brick);
            for dz in -1..=1i32 {
                for dy in -1..=1i32 {
                    for dx in -1..=1i32 {
                        if (dx, dy, dz) == (0, 0, 0) {
                            continue;
                        }
                        let k = ChunkKey::new(
                            key.x + i64::from(dx),
                            key.y + i64::from(dy),
                            key.z + i64::from(dz),
                        );
                        if let Some(b) = find(k) {
                            hood = hood.with([dx, dy, dz], b);
                        }
                    }
                }
            }
            mesher.mesh(&hood, &[[128; 3]])
        })
        .collect()
}

/// The finest cells whose centres are inside the closed surface of `meshes`.
fn rasterise(meshes: &[SurfaceMesh], n: [usize; 3], s: usize) -> Grid {
    rasterise_with(meshes, n, s, true)
}

/// As [`rasterise`]; with `facing` false every crossing counts the same (the control of
/// `the_rasteriser_draws_the_volume_the_mesh_encloses`).
fn rasterise_with(meshes: &[SurfaceMesh], n: [usize; 3], s: usize, facing: bool) -> Grid {
    // Per column of finest cells: the crossings of a vertical line through its centre, `(z, +1 facing up)`.
    let mut columns: Vec<Vec<(f64, i8)>> = vec![Vec::new(); n[0] * n[1]];
    // An offset that no vertex lies on, so a column through a shared edge falls to one triangle.
    let (ox, oy) = (0.5 + 1.1e-6, 0.5 + 2.3e-6);
    for mesh in meshes {
        let origin = [mesh.key.x, mesh.key.y, mesh.key.z].map(|k| (k * SIDE as i64) as f64);
        let at = |i: u32| {
            let p = mesh.vertices[i as usize].position;
            [0, 1, 2].map(|a| (origin[a] + f64::from(p[a])) * s as f64)
        };
        for t in mesh.indices.as_chunks::<3>().0 {
            let (a, b, c) = (at(t[0]), at(t[1]), at(t[2]));
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if area == 0.0 {
                continue;
            }
            let up: i8 = if area > 0.0 || !facing { 1 } else { -1 };
            let lo = [a[0].min(b[0]).min(c[0]), a[1].min(b[1]).min(c[1])];
            let hi = [a[0].max(b[0]).max(c[0]), a[1].max(b[1]).max(c[1])];
            let (x0, x1) = ((lo[0] - ox).ceil().max(0.0) as usize, (hi[0] - ox).floor().max(-1.0) as i64);
            let (y0, y1) = ((lo[1] - oy).ceil().max(0.0) as usize, (hi[1] - oy).floor().max(-1.0) as i64);
            for x in x0..=usize::try_from(x1).unwrap_or(0).min(n[0] - 1) {
                if x1 < 0 || (x as f64 + ox) > hi[0] {
                    continue;
                }
                for y in y0..=usize::try_from(y1).unwrap_or(0).min(n[1] - 1) {
                    if y1 < 0 {
                        continue;
                    }
                    let p = [x as f64 + ox, y as f64 + oy];
                    let w0 = ((b[0] - p[0]) * (c[1] - p[1]) - (b[1] - p[1]) * (c[0] - p[0])) / area;
                    let w1 = ((c[0] - p[0]) * (a[1] - p[1]) - (c[1] - p[1]) * (a[0] - p[0])) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                        columns[x * n[1] + y].push((w0 * a[2] + w1 * b[2] + w2 * c[2], up));
                    }
                }
            }
        }
    }
    let mut grid = Grid::new(n);
    for x in 0..n[0] {
        for y in 0..n[1] {
            let col = &mut columns[x * n[1] + y];
            if col.is_empty() {
                continue;
            }
            col.sort_by(|p, q| q.0.total_cmp(&p.0));
            // Sweeping down from the top: `depth` is the sum of the facings above the point.
            let mut depth = 0i32;
            let mut next = 0;
            for z in (0..n[2]).rev() {
                let zc = z as f64 + 0.5;
                while next < col.len() && col[next].0 >= zc {
                    depth += i32::from(col[next].1);
                    next += 1;
                }
                if depth > 0 {
                    grid.set([x, y, z], true);
                }
            }
        }
    }
    grid
}

/// What `LT-11` reads of `fixture` drawn by the surface mesh at cells of `s` finest cells.
fn drawn(fixture: &Fixture, s: usize) -> Grid {
    let level = s.trailing_zeros() as u8;
    let bricks = pool(&fixture.grid, level);
    rasterise(&meshes(&bricks), fixture.grid.n, s)
}

/// The level of `fixture` as `LT-11` measures it, for the grid `coarse`.
fn level_of(fixture: &Fixture, coarse: &Grid, s: usize) -> super::Level {
    super::Level {
        cell: s as f64 * PITCH,
        e: fixture.e(coarse),
        own_e: fixture.own_e(coarse, s),
        air_kept: fixture.air_kept(coarse),
        recall: fixture.recall(coarse),
        volume_ratio: coarse.count() as f64 / fixture.grid.count().max(1) as f64,
        applies: fixture.applies(s),
    }
}

#[test]
fn slow_the_mesh_passes_lt11_at_the_audits_alignment_and_its_controls_fail() {
    use cav_core::recipe::ALL_STRUCTURES;
    let mut applied = 0;
    for kind in ALL_STRUCTURES {
        let f = Fixture::build(kind);
        for s in FACTORS {
            let coarse = drawn(&f, s);
            let l = level_of(&f, &coarse, s);
            let v = f.lt11(&l, l.own_e);
            println!(
                "{} {:.1} m: air kept {:?} recall {:.2} own E {:.2} volume {:.2} applies {} -> {v:?}",
                kind.name(),
                l.cell,
                l.air_kept,
                l.recall,
                l.own_e,
                l.volume_ratio,
                l.applies
            );
            assert!(
                v.feature_kept,
                "{} at {} m: the feature is neither present nor held by E",
                kind.name(),
                l.cell
            );
            if l.applies {
                applied += 1;
                assert!(v.pass(), "{} at {} m: {v:?}", kind.name(), l.cell);
            }
        }
        // Control (a): the feature deleted passes the gap and fails the present check.
        if f.gap.is_some() {
            let gone = f.without_feature();
            let coarse = drawn(&gone, 2);
            let l = level_of(&gone, &coarse, 2);
            assert!(
                gone.lt11(&l, l.own_e).gap_kept && !gone.lt11(&l, l.own_e).feature_kept,
                "control: {} without its feature: recall {}",
                kind.name(),
                l.recall
            );
        }
    }
    assert_eq!(applied, 3 + 2 + 3 + 4 * 4);
    // Control (b): a height field fails the gap at every level (the cells' control, on the bridge).
    let bridge = Fixture::build(Structure::Bridge);
    let flat = super::coarsen(&bridge.grid, 4, Rule::HeightField);
    assert!(bridge.air_kept(&flat).unwrap() < 0.05, "control: a height field keeps the bridge's gap");
}

/// Criterion (written before measuring): the mesh's failing set over the sixteen lifts is **empty** (QEF placement empties the
/// cells' set); if it is not, the set is pinned below and the owner decides between a better mesh and the words "at the
/// audit's alignment".
#[test]
fn slow_the_mesh_alignment_sweep_is_recorded() {
    use cav_core::recipe::ALL_STRUCTURES;
    let mut failing = Vec::new();
    for kind in ALL_STRUCTURES {
        for lift in 0..16 {
            let f = Fixture::build_lifted(kind, lift);
            for s in FACTORS {
                let coarse = drawn(&f, s);
                let l = level_of(&f, &coarse, s);
                if (l.applies || f.gap.is_none()) && !f.lt11(&l, l.own_e).pass() {
                    failing.push((kind.name(), lift, s));
                }
            }
        }
    }
    println!("mesh failing set: {failing:?}");
    assert!(failing.is_empty(), "{failing:?}");
}

/// Criterion (written before measuring; review of PR 410, I3): on a hollow ball (radius 22 finest cells, a cavity
/// of radius 9, in a grid of 64³ with air all round, so its meshes are closed) the cells the rasteriser draws
/// hold the volume the meshes enclose, to **2 %** (the sum of `signed_volume` about each brick's corner,
/// in finest cells³), at cells of 2 and of 4 finest cells. Control: with every crossing counted alike the drawn
/// count is more than 20 % off (the cavity is drawn as matter). The first draft measured the bridge and the tree
/// instead; their meshes are open at the fixtures' floor and sides (the ground runs to the grid's edge), where
/// the divergence theorem has no closed surface to sum, and the 2 % failed (2.7 %) for that reason, not the
/// rasteriser's; the ball has no such edge.
#[test]
fn the_rasteriser_draws_the_volume_the_mesh_encloses() {
    let mut grid = Grid::new([64; 3]);
    for z in 0..64 {
        for y in 0..64 {
            for x in 0..64 {
                let r2 = [x, y, z].map(|c| (c as f64 + 0.5 - 32.0).powi(2)).iter().sum::<f64>();
                if (9.0 * 9.0..22.0 * 22.0).contains(&r2) {
                    grid.set([x, y, z], true);
                }
            }
        }
    }
    for level in [1u8, 2] {
        let s = 1usize << level;
        let meshes = meshes(&pool(&grid, level));
        let enclosed: f64 = meshes
            .iter()
            .map(|m| m.signed_volume([m.key.x, m.key.y, m.key.z].map(|k| (k * SIDE as i64) as f64)))
            .sum::<f64>()
            * (s * s * s) as f64;
        let drawn = rasterise(&meshes, grid.n, s).count() as f64;
        let alike = rasterise_with(&meshes, grid.n, s, false).count() as f64;
        println!("level {level}: drawn {drawn}, enclosed {enclosed:.0}, crossings alike {alike}");
        assert!((drawn / enclosed - 1.0).abs() < 0.02, "level {level}: drawn {drawn} against {enclosed}");
        assert!((alike / enclosed - 1.0).abs() > 0.2, "control: crossings alike give {alike}");
    }
}
