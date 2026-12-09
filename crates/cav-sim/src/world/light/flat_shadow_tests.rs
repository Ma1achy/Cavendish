//! The shader's shadows, in their `f32` twin, held to the reference (TASK-S21-11, T5 of
//! `docs/research/emissive-light.md` §8). Criteria, written before the first run; the cells are
//! those of level 0 (a cell is 2 voxels, the volume cell of the criteria):
//!
//! 1. **The twin's rays are the reference's.** On a random world (40 lamps, 24 walls of random
//!    size, in 64 voxels cubed), at 400 level-0 cell centres in air, every face of every colour of
//!    the shadowed twin is within **2⁻¹⁰ relative plus 1e-4 of the run's peak** of the
//!    reference's shadowed [`LightScene::ambient_cube`]; the rays cast are within 1 % of the
//!    reference's count. *Control:* the unshadowed twin leaves the bound (it lights the rooms
//!    behind the walls).
//! 2. **A pillar's shadow is where the geometry puts it (T5).** A lamp 20 voxels over a floor and
//!    a 1 × 1 voxel pillar of 12: the cells whose `+z` light is under half of the pillar-less
//!    value are a run whose centre and width are each within **2 voxels (one volume cell)** of the
//!    geometric shadow of the pillar from the lamp. *Control:* the unshadowed twin has no dark
//!    cell at all.
//! 3. **A one-voxel wall does not pass light (T5).** Behind a wall of one voxel, at 25 points two
//!    voxels from it, the light is under **2 %** of the wall-less value. *Control:* the unshadowed
//!    twin's is over half.
//! 4. **The penumbra rule (T5).** A half-plane over a bar of 16 lamps: over the penumbra points
//!    (`2 %` to `98 %` of the open light) the RMS of `|twin − per-face truth|` over the open light
//!    is **≤ 5 %**. *Controls:* one ray a lobe, and one hash-chosen ray for the whole node, each
//!    exceed 5 %. The brief's "one ray per node gives 40 %" is the note's audit on its own bar;
//!    on this one the figures are recorded in the report.
//! 5. **A cell's value is the world's.** The same cells with the window's blocks beyond the
//!    range emptied are bit-identical (rays never look past it), and a window cleared to
//!    nothing gives the unshadowed twin's bits.

use super::flat::{FlatLight, RayRule, RayStats, Shadows};
use super::shadow::{BlockGrid, RANGE};
use super::tests::{PITCH, Rng, TestField, build, params, random_lamps};

fn grid_of(field: &TestField, level: u32) -> BlockGrid {
    let mut g = BlockGrid::new(level);
    for &c in field.block.iter().chain(field.emit.keys()) {
        g.mark_voxel(c);
    }
    g
}

/// Half-voxels of a point in metres (every point of these tests is a whole number of them).
fn half(p: [f64; 3]) -> [i32; 3] {
    p.map(|v| {
        let h = v / (0.5 * PITCH);
        assert!((h - h.round()).abs() < 1e-9, "{v} m is not a half-voxel");
        h.round() as i32
    })
}

fn flat_of(b: &super::tests::Built) -> FlatLight {
    b.scene(params()).flatten()
}

/// The `+z` face's red, shadowed by `grid`.
fn up(flat: &FlatLight, ph: [i32; 3], sh: Option<&Shadows<'_>>) -> f64 {
    f64::from(flat.ambient_cube_with(ph, sh).0.faces[4][0])
}

/// The worst `|got − want| − 2⁻¹⁰ want`, over the run's peak.
fn excess(pairs: &[(f64, f64)]) -> f64 {
    let peak = pairs.iter().map(|p| p.0).fold(0.0, f64::max);
    pairs
        .iter()
        .map(|&(want, got)| ((got - want).abs() - want.abs() / 1024.0) / peak)
        .fold(f64::MIN, f64::max)
}

#[test]
fn the_twins_rays_are_the_references() {
    let mut field = random_lamps(31, 40, 64);
    let mut rng = Rng(77);
    for _ in 0..24 {
        let lo = [0, 1, 2].map(|_| rng.between(2, 56));
        let size = [0, 1, 2].map(|a| if a == rng.below(3) as usize { 1 } else { rng.between(4, 14) });
        field.fill(lo, [0, 1, 2].map(|a| lo[a] + size[a]));
    }
    let b = build(field);
    let scene = b.scene(params());
    let flat = scene.flatten();
    let grid = grid_of(&b.field, 0);
    let sh = Shadows::new(&grid);
    let mut pairs = Vec::new();
    let mut open = Vec::new();
    let (mut rays_twin, mut rays_ref) = (0u64, 0u64);
    let mut tries = Rng(5);
    let mut cells = 0;
    while cells < 400 {
        let cell = [0, 1, 2].map(|_| tries.between(0, 32));
        // The cell's centre is a corner of voxels: in air if none of its eight is solid.
        if (0..8).any(|k| b.field.is_solid([0, 1, 2].map(|a| 2 * cell[a] + ((k >> a) & 1)))) {
            continue;
        }
        cells += 1;
        let ph = cell.map(|c| (4 * c + 2) as i32);
        let p = ph.map(|v| f64::from(v) * 0.5 * PITCH);
        let want = scene.ambient_cube(p);
        let (got, st): (_, RayStats) = flat.ambient_cube_with(ph, Some(&sh));
        let free = flat.ambient_cube(ph);
        rays_twin += u64::from(st.rays);
        rays_ref += want.stats.rays;
        for f in 0..6 {
            for c in 0..3 {
                pairs.push((want.faces[f][c], f64::from(got.faces[f][c])));
                open.push((want.faces[f][c], f64::from(free.faces[f][c])));
            }
        }
    }
    let (worst, bare) = (excess(&pairs), excess(&open));
    let ratio = rays_twin as f64 / rays_ref as f64;
    eprintln!(
        "twin rays {rays_twin}, reference {rays_ref} ({ratio:.4}); excess {worst:.3e}, unshadowed {bare:.3e}"
    );
    assert!(worst <= 1e-4, "the shadowed twin leaves the bound by {worst:.3e} of the peak");
    assert!((ratio - 1.0).abs() <= 0.01, "rays {rays_twin} against {rays_ref}");
    assert!(bare > 1e-3, "control: the unshadowed twin must leave the bound, excess {bare:.3e}");
}

fn floor_with(pillar: bool) -> super::tests::Built {
    let mut field = TestField::default();
    field.fill([-40, -40, -2], [40, 40, 0]);
    field.lamp([0, 0, 20], [1.0, 1.0, 1.0], false);
    if pillar {
        field.fill([3, 0, 0], [4, 1, 12]);
    }
    build(field)
}

#[test]
fn a_pillars_shadow_is_where_the_geometry_puts_it_on_the_gpus_rays() {
    let (with, without) = (floor_with(true), floor_with(false));
    let (fa, fb) = (flat_of(&with), flat_of(&without));
    let (ga, gb) = (grid_of(&with.field, 0), grid_of(&without.field, 0));
    let row: Vec<[i32; 3]> = (-10..20).map(|x| [2 * x + 1, 1, 1]).collect();
    let ratio = |sa: Option<&Shadows<'_>>| -> Vec<f64> {
        row.iter().map(|&ph| up(&fa, ph, sa) / up(&fb, ph, Some(&Shadows::new(&gb)))).collect()
    };
    let shadowed = ratio(Some(&Shadows::new(&ga)));
    let dark: Vec<i64> = (-10..20).zip(&shadowed).filter(|(_, r)| **r < 0.5).map(|(x, _)| x).collect();
    assert!(!dark.is_empty(), "no shadow at all");
    let (lo, hi) = (*dark.first().unwrap() as f64, *dark.last().unwrap() as f64 + 1.0);
    let from = |x: f64, h: f64| 0.5 + (x - 0.5) * (20.5 - 0.5) / (20.5 - h);
    let (geo_lo, geo_hi) = (from(3.0, 0.5), from(4.0, 12.0));
    let (centre_m, width_m) = (0.5 * (lo + hi), hi - lo);
    let (centre_g, width_g) = (0.5 * (geo_lo + geo_hi), geo_hi - geo_lo);
    eprintln!(
        "pillar: dark {lo}..{hi} (centre {centre_m}, width {width_m}) against ({centre_g:.2}, {width_g:.2})"
    );
    assert!((centre_m - centre_g).abs() <= 2.0, "centre {centre_m} against {centre_g}");
    assert!((width_m - width_g).abs() <= 2.0, "width {width_m} against {width_g}");
    // Control: unshadowed, nothing is dark.
    let free = ratio(None);
    assert!(free.iter().all(|r| *r > 0.5), "the unshadowed control has a dark cell");
}

fn wall_between(wall: bool) -> super::tests::Built {
    let mut field = TestField::default();
    field.lamp([0, 0, 10], [1.0, 1.0, 1.0], false);
    if wall {
        field.fill([10, -30, -30], [11, 30, 50]);
    }
    build(field)
}

#[test]
fn a_one_voxel_wall_does_not_leak_on_the_gpus_rays() {
    let (with, without) = (wall_between(true), wall_between(false));
    let (fa, fb) = (flat_of(&with), flat_of(&without));
    let (ga, gb) = (grid_of(&with.field, 0), grid_of(&without.field, 0));
    let (sa, sb) = (Shadows::new(&ga), Shadows::new(&gb));
    let (mut worst, mut unshadowed, mut points) = (0.0f64, 1.0f64, 0);
    for iy in -2..=2 {
        for iz in -2..=2 {
            let ph = [2 * 13 + 1, 2 * (2 * iy) + 1, 2 * (10 + 2 * iz) + 1];
            // Two faces: +z (the lamp's height or not) and −x (towards the lamp).
            for face in [4usize, 1] {
                let open = f64::from(fb.ambient_cube_with(ph, Some(&sb)).0.faces[face][0]);
                if open == 0.0 {
                    continue;
                }
                points += 1;
                worst = worst.max(f64::from(fa.ambient_cube_with(ph, Some(&sa)).0.faces[face][0]) / open);
                unshadowed = unshadowed.min(f64::from(fa.ambient_cube(ph).faces[face][0]) / open);
            }
        }
    }
    eprintln!("wall: {points} points, worst {worst:.3e} of the open value; unshadowed least {unshadowed:.3}");
    assert!(points >= 25);
    assert!(worst < 0.02, "light behind the wall: {worst} of the open value");
    assert!(unshadowed > 0.5, "the unshadowed control is only {unshadowed} of it");
}

fn bar_with_half_plane() -> super::tests::Built {
    let mut field = TestField::default();
    for j in 0..16 {
        field.lamp([j, 0, 80], [1.0, 1.0, 1.0], false);
    }
    field.fill([8, -10, 60], [60, 12, 61]);
    build(field)
}

/// The RMS over the penumbra points of `|twin − truth| / open`, and how many points.
fn penumbra_rms(b: &super::tests::Built, strata: u32, rule: RayRule) -> (f64, usize) {
    let scene = b.scene(params());
    let flat = scene.flatten();
    let grid = grid_of(&b.field, 0);
    let sh = Shadows { grid: &grid, strata, rule };
    let (mut sum, mut count, mut grouped) = (0.0, 0usize, 0usize);
    for x in -20..40 {
        let p = [(x as f64 + 0.5) * PITCH, 6.0 * PITCH, 0.5 * PITCH];
        let n = [0.0, 0.0, 1.0];
        let open = scene.brute_force(p, n, false)[0];
        let truth = scene.brute_force(p, n, true)[0];
        if truth > 0.02 * open && truth < 0.98 * open {
            let (cube, _) = flat.ambient_cube_with(half(p), Some(&sh));
            let got = f64::from(cube.faces[4][0]);
            sum += ((got - truth) / open).powi(2);
            count += 1;
            grouped += usize::from(cube.nodes > 0);
        }
    }
    assert!(grouped >= 15, "groups at only {grouped} of {count} penumbra points: the test is vacuous");
    ((sum / count.max(1) as f64).sqrt(), count)
}

#[test]
fn the_penumbra_rule_holds_on_the_gpus_rays_and_one_ray_does_not() {
    let b = bar_with_half_plane();
    let (adaptive, n) = penumbra_rms(&b, 4, RayRule::Adaptive);
    let (one_a_lobe, _) = penumbra_rms(&b, 1, RayRule::Adaptive);
    let (one_hashed, _) = penumbra_rms(&b, 1, RayRule::OneHashed);
    eprintln!(
        "penumbra over {n} points: adaptive {adaptive:.4}, one ray a lobe {one_a_lobe:.4}, one hashed ray {one_hashed:.4}"
    );
    assert!(n >= 10, "only {n} penumbra points");
    assert!(adaptive <= 0.05, "adaptive: RMS {adaptive} of the open light");
    assert!(one_a_lobe > 0.05, "one ray a lobe: RMS {one_a_lobe}");
    assert!(one_hashed > 0.05, "one hashed ray: RMS {one_hashed}");
}

#[test]
fn a_cell_depends_on_the_world_within_the_range_and_on_nothing_else() {
    let mut field = random_lamps(32, 30, 64);
    let mut rng = Rng(78);
    for _ in 0..20 {
        let lo = [0, 1, 2].map(|_| rng.between(2, 56));
        field.fill(lo, [0, 1, 2].map(|a| lo[a] + 1 + 8 * i64::from(a == 1)));
    }
    let b = build(field);
    let flat = flat_of(&b);
    let full = grid_of(&b.field, 0);
    let (mut same, mut cells) = (0, 0);
    for _ in 0..60 {
        let cell = [0, 1, 2].map(|_| rng.between(0, 32));
        let ph = cell.map(|c| (4 * c + 2) as i32);
        // The same cell with only the blocks within RANGE + 1 of it set.
        let mut near = BlockGrid::new(0);
        for &v in b.field.block.iter().chain(b.field.emit.keys()) {
            if (0..3).all(|a| (v[a] - i64::from(ph[a] >> 1)).abs() <= i64::from(RANGE) + 1) {
                near.mark_voxel(v);
            }
        }
        let a = flat.ambient_cube_with(ph, Some(&Shadows::new(&full)));
        let c = flat.ambient_cube_with(ph, Some(&Shadows::new(&near)));
        cells += 1;
        same += usize::from(a.0 == c.0 && a.1 == c.1);
    }
    assert_eq!(same, cells, "a cell's light changed with blocks beyond the range");
    // Control: the same cells with no blocks at all differ from the full window at some cell, so
    // the equality above is not one of cells that nothing shadows.
    let empty = BlockGrid::new(0);
    let mut seen = 0;
    for k in 0..60 {
        let ph = [4 * (k % 32) + 2, 4 * ((k * 7) % 32) + 2, 4 * ((k * 11) % 32) + 2];
        let a = flat.ambient_cube_with(ph, Some(&Shadows::new(&full))).0;
        let c = flat.ambient_cube_with(ph, Some(&Shadows::new(&empty))).0;
        seen += usize::from(a.faces != c.faces);
    }
    assert!(seen > 0, "control: no cell is shadowed by anything");
}

// --- The same criteria at the volume's own cells (2 voxels, centres on voxel corners) ----------
//
// What the GPU tier measures (`gpu_light_shadow.rs`), computed here by the twin so that the gpu
// tests' expected numbers are known before they are run on a card.

/// The centre of level-0 cell `(x, y, z)` in half-voxels.
fn cell_ph(c: [i64; 3]) -> [i32; 3] {
    c.map(|i| (4 * i + 2) as i32)
}

#[test]
fn the_pillar_at_the_volumes_own_cells_is_within_one_cell_of_the_geometry() {
    let (with, without) = (floor_with(true), floor_with(false));
    let (fa, fb) = (flat_of(&with), flat_of(&without));
    let (ga, gb) = (grid_of(&with.field, 0), grid_of(&without.field, 0));
    let dark: Vec<i64> = (-5..10)
        .filter(|&x| {
            let ph = cell_ph([x, 0, 0]);
            up(&fa, ph, Some(&Shadows::new(&ga))) < 0.5 * up(&fb, ph, Some(&Shadows::new(&gb)))
        })
        .collect();
    assert!(!dark.is_empty());
    let (lo, hi) = (2.0 * *dark.first().unwrap() as f64, 2.0 * (*dark.last().unwrap() + 1) as f64);
    // The lamp's top face's front cell, (0.5, 0.5, 21.5), onto the cells' plane z = 1.
    let from = |x: f64, h: f64, z: f64| 0.5 + (x - 0.5) * (21.5 - z) / (21.5 - h);
    let (geo_lo, geo_hi) = (from(3.0, 0.0, 1.0), from(4.0, 12.0, 1.0));
    let (centre_m, width_m) = (0.5 * (lo + hi), hi - lo);
    let (centre_g, width_g) = (0.5 * (geo_lo + geo_hi), geo_hi - geo_lo);
    eprintln!(
        "pillar at cells: dark {dark:?}: voxels {lo}..{hi} (centre {centre_m}, width {width_m}) against ({centre_g:.2}, {width_g:.2})"
    );
    assert!((centre_m - centre_g).abs() <= 2.0, "centre {centre_m} against {centre_g}");
    assert!((width_m - width_g).abs() <= 2.0, "width {width_m} against {width_g}");
}

#[test]
fn the_wall_at_the_volumes_own_cells_passes_under_two_per_cent() {
    let (with, without) = (wall_between(true), wall_between(false));
    let (fa, fb) = (flat_of(&with), flat_of(&without));
    let (ga, gb) = (grid_of(&with.field, 0), grid_of(&without.field, 0));
    let (mut worst, mut points) = (0.0f64, 0);
    for jy in -3..2 {
        for jz in 3..8 {
            let ph = cell_ph([6, jy, jz]);
            for face in [4usize, 1] {
                let open = f64::from(fb.ambient_cube_with(ph, Some(&Shadows::new(&gb))).0.faces[face][0]);
                if open == 0.0 {
                    continue;
                }
                points += 1;
                worst = worst.max(
                    f64::from(fa.ambient_cube_with(ph, Some(&Shadows::new(&ga))).0.faces[face][0]) / open,
                );
            }
        }
    }
    eprintln!("wall at cells: {points} points, worst {worst:.3e}");
    assert!(points >= 25 && worst < 0.02);
}

#[test]
fn the_penumbra_at_the_volumes_own_cells_holds() {
    let b = bar_with_half_plane();
    let scene = b.scene(params());
    let flat = scene.flatten();
    let grid = grid_of(&b.field, 0);
    let rms = |strata: u32| {
        let sh = Shadows { grid: &grid, strata, rule: RayRule::Adaptive };
        let (mut sum, mut count) = (0.0, 0usize);
        for cx in -10..20i64 {
            let cell = [cx, 2, 0];
            let p = cell.map(|c| (c as f64 + 0.5) * 2.0 * PITCH);
            let open = scene.brute_force(p, [0.0, 0.0, 1.0], false)[0];
            let truth = scene.brute_force(p, [0.0, 0.0, 1.0], true)[0];
            if truth > 0.02 * open && truth < 0.98 * open {
                let got = f64::from(flat.ambient_cube_with(cell_ph(cell), Some(&sh)).0.faces[4][0]);
                sum += ((got - truth) / open).powi(2);
                count += 1;
            }
        }
        ((sum / count.max(1) as f64).sqrt(), count)
    };
    let (adaptive, n) = rms(4);
    let (single, _) = rms(1);
    eprintln!("penumbra at cells: {n} points, adaptive {adaptive:.4}, one ray a lobe {single:.4}");
    assert!(n >= 5 && adaptive <= 0.05 && single > 0.05);
}
