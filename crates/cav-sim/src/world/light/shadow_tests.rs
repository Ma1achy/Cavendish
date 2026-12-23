//! The integer march held to the reference ray query (TASK-S21-11). Criteria, written before the
//! first run:
//!
//! 1. **The march is the shared ray query.** On a random world of solid voxels (3 %, in a 48-voxel
//!    cube) 20 000 rays, each from a half-voxel point to the centre of a voxel, 5 000 of them
//!    through the lattice's edges and corners (equal steps on two or three axes: ties), the
//!    level-0 march's `blocked` equals [`Occupancy::cast`]'s answer (a hit anywhere but the
//!    target's own cell blocks) at **every** ray. *Control:* the march that steps one axis of a tie
//!    at a time (`set_fault(1)`) disagrees at some ray.
//! 2. **A coarser level is the reference over grown voxels.** At levels 1 and 2 every voxel of a
//!    block that holds a solid one is made solid for the reference, and the answers equal the
//!    march's at every ray, the target's block left out. *Control:* the level-0 grid asked with
//!    the level-1 rays differs (the marks are not the voxels').
//! 3. **A ray stays in its window.** 3 000 long rays (some past the range) on a world the window
//!    holds are answered the same by a window with only the blocks within `RANGE + 1` of the
//!    start; and the ones past the range say so (`clipped`) and see nothing beyond it. *Control:*
//!    a window kept ten blocks narrower answers some ray differently.
//! 4. **The window is a toroid.** The world moved by a whole number of windows (256 blocks) on
//!    each axis, with the rays, gives the same answers and steps; a ray over an index below zero
//!    is answered as one above.

use std::collections::BTreeMap;

use super::super::tests::{Rng, TestField, build};
use super::*;

const SPAN: i64 = 48;

fn random_world(seed: u64, density: u64) -> TestField {
    let mut rng = Rng(seed);
    let mut field = TestField::default();
    for x in 0..SPAN {
        for y in 0..SPAN {
            for z in 0..SPAN {
                if rng.below(1000) < density {
                    field.block.insert([x, y, z]);
                }
            }
        }
    }
    field
}

/// A ray of the test: from a half-voxel point to the centre of voxel `cell`.
struct Probe {
    o: [i32; 3],
    cell: [i64; 3],
}

impl Probe {
    fn target(&self) -> [i32; 3] {
        self.cell.map(|c| (2 * c + 1) as i32)
    }
}

fn probes(seed: u64, random: usize, lattice: usize) -> Vec<Probe> {
    let mut rng = Rng(seed);
    let mut out = Vec::new();
    for _ in 0..random {
        let cell = [0, 1, 2].map(|_| rng.between(0, SPAN));
        let o = [0, 1, 2].map(|_| rng.between(-6, 2 * SPAN + 6) as i32);
        out.push(Probe { o, cell });
    }
    for _ in 0..lattice {
        // A ray whose vector is (m, m, m') or (m, m, 0) with m odd: an even origin (a corner of
        // voxels) and an odd target (a voxel's centre), so two or three axes tie at every plane.
        let cell = [0, 1, 2].map(|_| rng.between(8, SPAN - 8));
        let m = (2 * rng.between(1, 6) + 1) as i32 * if rng.below(2) == 0 { 1 } else { -1 };
        let third = [m, 0, -m, 2 * m][rng.below(4) as usize];
        let t = [0, 1, 2].map(|a| (2 * cell[a] + 1) as i32);
        let mut d = [m, m, third];
        d.rotate_left(rng.below(3) as usize);
        // An even origin needs an odd vector on each axis; a zero is made one by a plain step.
        let d = d.map(|v| if v % 2 == 0 { v + 1 } else { v });
        out.push(Probe { o: [t[0] - d[0], t[1] - d[1], t[2] - d[2]], cell });
    }
    out
}

fn grid_of(field: &TestField, level: u32) -> BlockGrid {
    let mut g = BlockGrid::new(level);
    for &c in &field.block {
        g.mark_voxel(c);
    }
    g
}

/// What the reference says: blocked by a hit anywhere but the target's cell(s) in `in_target`.
fn reference_blocked(
    b: &super::super::tests::Built,
    p: &Probe,
    in_target: &dyn Fn([i64; 3]) -> bool,
) -> bool {
    let o = p.o.map(|v| f64::from(v) * 0.125);
    let t = p.target().map(|v| f64::from(v) * 0.125);
    let cast = b.occupancy.cast(
        cav_core::Vec3::new(o[0], o[1], o[2]),
        cav_core::Vec3::new(t[0] - o[0], t[1] - o[1], t[2] - o[2]),
        1.0,
    );
    assert!(!cast.stopped);
    cast.hit.is_some_and(|h| !in_target(h.cell))
}

#[test]
fn the_march_is_the_shared_ray_query_and_a_tie_that_steps_by_halves_is_not() {
    let field = random_world(5, 30);
    let grid = grid_of(&field, 0);
    let b = build(field);
    let rays = probes(11, 15_000, 5_000);
    let mut bad = 0;
    for p in &rays {
        let got = grid.cast(p.o, p.target());
        let want = reference_blocked(&b, p, &|c| c == p.cell);
        assert!(!got.clipped, "a ray of under 100 voxels is not clipped");
        bad += usize::from(got.blocked != want);
    }
    assert_eq!(bad, 0, "{bad} of {} rays disagree with the shared ray query", rays.len());

    let mut faulty = grid.clone();
    faulty.set_fault(1);
    let differ = rays
        .iter()
        .filter(|p| faulty.cast(p.o, p.target()).blocked != reference_blocked(&b, p, &|c| c == p.cell))
        .count();
    assert!(differ > 0, "the control (an edge's touch counted) agrees everywhere: the test sees no ties");
}

#[test]
fn a_coarser_level_is_the_reference_over_grown_voxels() {
    let field = random_world(6, 8);
    let rays = probes(12, 6_000, 2_000);
    for level in [1u32, 2] {
        let grid = grid_of(&field, level);
        // Every voxel of a marked block is solid for the reference.
        let mut grown = TestField::default();
        let mut blocks: BTreeMap<[i64; 3], ()> = BTreeMap::new();
        for &c in &field.block {
            blocks.insert(c.map(|v| v >> level), ());
        }
        for &blk in blocks.keys() {
            for dx in 0..(1i64 << level) {
                for dy in 0..(1i64 << level) {
                    for dz in 0..(1i64 << level) {
                        grown.block.insert([
                            (blk[0] << level) + dx,
                            (blk[1] << level) + dy,
                            (blk[2] << level) + dz,
                        ]);
                    }
                }
            }
        }
        let b = build(grown);
        let mut bad = 0;
        let mut blocked = 0;
        for p in &rays {
            let got = grid.cast(p.o, p.target());
            let want = reference_blocked(&b, p, &|c| c.map(|v| v >> level) == p.cell.map(|v| v >> level));
            bad += usize::from(got.blocked != want);
            blocked += usize::from(want);
        }
        assert_eq!(bad, 0, "level {level}: {bad} rays disagree with the reference over grown voxels");
        assert!(blocked > 300, "level {level}: only {blocked} blocked rays: the test is thin");
        // Control: the level-0 marks of the same world answer differently.
        let fine = grid_of(&field, 0);
        let differ = rays
            .iter()
            .filter(|p| fine.cast(p.o, p.target()).blocked != grid.cast(p.o, p.target()).blocked)
            .count();
        assert!(differ > 0, "level {level}: the voxels' marks equal the blocks': the control is blind");
    }
}

#[test]
fn a_ray_needs_no_more_of_the_window_than_the_range_and_says_when_it_stopped_there() {
    // A world of matter on the far side of a 300-voxel run along x, and some within it.
    let mut rng = Rng(9);
    let mut full = BlockGrid::new(0);
    let mut narrow = BlockGrid::new(0);
    let starts: Vec<[i32; 3]> = (0..40)
        .map(|_| [rng.between(60, 80) as i32, rng.between(60, 80) as i32, rng.between(60, 80) as i32])
        .collect();
    let mut voxels = Vec::new();
    for _ in 0..4000 {
        voxels.push([rng.between(0, 230), rng.between(0, 230), rng.between(0, 230)]);
    }
    for &v in &voxels {
        full.mark_voxel(v);
    }
    // The blocks within RANGE + 1 of a start (a start's block: half-voxels / 2).
    let within = |v: [i64; 3], margin: i64, s: &[i32; 3]| {
        (0..3).all(|a| (v[a] - i64::from(s[a] >> 1)).abs() <= margin)
    };
    let mut checked = 0;
    let mut clipped = 0;
    for s in &starts {
        let mut k = BlockGrid::new(0);
        let mut nw = BlockGrid::new(0);
        for &v in &voxels {
            if within(v, i64::from(RANGE) + 1, s) {
                k.mark_voxel(v);
            }
            if within(v, i64::from(RANGE) - 10, s) {
                nw.mark_voxel(v);
            }
        }
        let kept = k;
        narrow = nw;
        for _ in 0..75 {
            let target = [0, 1, 2].map(|_| (2 * rng.between(0, 230) + 1) as i32);
            let a = full.cast(*s, target);
            let b = kept.cast(*s, target);
            assert_eq!(
                (a.blocked, a.clipped, a.steps),
                (b.blocked, b.clipped, b.steps),
                "from {s:?} to {target:?}"
            );
            checked += 1;
            clipped += usize::from(a.clipped);
            // A clipped ray stopped at the range: no block it could have met past it counts.
            if a.clipped {
                assert!(!a.blocked);
            }
        }
    }
    assert!(clipped > 500 && checked == 3000, "{clipped} of {checked} rays clipped: the test is thin");
    // Control: a window ten blocks short answers some ray differently from the full one.
    let mut differ = 0;
    if let Some(s) = starts.last() {
        for _ in 0..2000 {
            let target = [0, 1, 2].map(|_| (2 * rng.between(0, 230) + 1) as i32);
            let (a, b) = (full.cast(*s, target), narrow.cast(*s, target));
            differ += usize::from(a.blocked != b.blocked);
        }
    }
    assert!(differ > 0, "a window ten blocks short is not seen to differ");
}

#[test]
fn a_wall_beyond_the_range_is_not_seen_and_one_within_it_is() {
    let mut g = BlockGrid::new(0);
    // A wall at x = 40 blocks and another at x = 100.
    for y in -5..5 {
        for z in -5..5 {
            g.set([40, y, z], true);
            g.set([100, y, z], true);
        }
    }
    let o = [1, 1, 1];
    let near = g.cast(o, [2 * 60 + 1, 1, 1]);
    assert!(near.blocked && !near.clipped, "{near:?}");
    // Only the far wall: the ray is clipped at the range and clear.
    let mut far = BlockGrid::new(0);
    for y in -5..5 {
        for z in -5..5 {
            far.set([100, y, z], true);
        }
    }
    let r = far.cast(o, [2 * 200 + 1, 1, 1]);
    assert!(!r.blocked && r.clipped, "{r:?}");
    // The range is in blocks: at level 1 a block is two voxels, so the same 126 voxels
    // run is 63 blocks and not clipped, 127 voxels are.
    let g1 = BlockGrid::new(1);
    assert!(!g1.cast([1, 1, 1], [2 * 120 + 1, 1, 1]).clipped);
    assert!(g1.cast([1, 1, 1], [2 * 140 + 1, 1, 1]).clipped);
}

#[test]
fn the_window_is_a_toroid() {
    let field = random_world(8, 30);
    let grid = grid_of(&field, 0);
    // The same world, a window away on each axis (256 voxels = 256 level-0 blocks).
    let mut moved = BlockGrid::new(0);
    for &c in &field.block {
        moved.mark_voxel([c[0] + 256, c[1] - 512, c[2] + 768]);
    }
    assert_eq!(grid.words(), moved.words(), "the bits are where the world is modulo the window");
    let rays = probes(13, 2_000, 500);
    for p in &rays {
        let a = grid.cast(p.o, p.target());
        let shifted = |v: [i32; 3]| [v[0] + 512, v[1] - 1024, v[2] + 1536];
        let b = moved.cast(shifted(p.o), shifted(p.target()));
        assert_eq!(a, b);
    }
    // Control: a window moved by a fraction of one differs.
    let mut off = BlockGrid::new(0);
    for &c in &field.block {
        off.mark_voxel([c[0] + 255, c[1], c[2]]);
    }
    assert_ne!(grid.words(), off.words());
}

#[test]
fn set_box_and_clear_box_match_per_block_set_across_toroidal_wrap() {
    let mut boxed = BlockGrid::new(0);
    let mut naive = BlockGrid::new(0);
    let boxes = [
        ([245i64, -10, 127], [268i64, 15, 134]), // wraps across x = 256, negative y, and byte/word boundaries
        ([0, 31, 0], [33, 33, 2]),
        ([-5, 250, -3], [5, 260, 4]),
    ];
    for &(lo, hi) in &boxes {
        boxed.set_box(lo, hi);
        for z in lo[2]..hi[2] {
            for y in lo[1]..hi[1] {
                for x in lo[0]..hi[0] {
                    naive.set([x, y, z], true);
                }
            }
        }
    }
    assert_eq!(boxed.words(), naive.words());

    let clear = ([250i64, -4, 128], [260i64, 6, 132]);
    boxed.clear_box(clear.0, clear.1);
    for z in clear.0[2]..clear.1[2] {
        for y in clear.0[1]..clear.1[1] {
            for x in clear.0[0]..clear.1[0] {
                naive.set([x, y, z], false);
            }
        }
    }
    assert_eq!(boxed.words(), naive.words());
}

#[test]
fn macro_skip_is_bit_identical_to_fine_dda_across_randomized_and_edge_rays() {
    let mut rng = Rng(0x5EED_81A2_4C11_9901);

    // Verify incremental `set`, `set_word_mask`, `set_box`, `clear_box`, and `sync_macro`
    // across levels 0, 1, 2, and 4 with sparse clusters, macro-boundary pillars, and clears.
    for &level in &[0u32, 1, 2, 4] {
        let mut grid = BlockGrid::new(level);
        // Sparse walls & single-voxel pillars right on macro boundaries (4k - 1, 4k).
        for k in [-8i64, -4, 0, 3, 4, 7, 8, 63, 64, 255, 256] {
            grid.set([k, 3, 3], true);
            grid.set([4, k, -4], true);
        }
        grid.set_box([20, 20, 20], [28, 28, 28]);
        grid.clear_box([22, 22, 22], [26, 26, 26]);
        grid.set_box([-12, -12, -12], [-3, -3, -3]);
        grid.clear_box([-10, -10, -10], [-5, -5, -5]);
        grid.set_word_mask(0, 15, 16, 0xA55A_0013);
        // Clear a single block that was set.
        grid.set([3, 3, 3], false);
        let (_, dirty_mz) = grid.sync_macro();
        assert_ne!(dirty_mz, 0);

        // Verify `macro_words` equals brute-force OR of every 4x4x4 fine block.
        for mz in 0..64 {
            for my in 0..64 {
                for mx in 0..64 {
                    let mut any_fine = false;
                    for dz in 0..4 {
                        for dy in 0..4 {
                            for dx in 0..4 {
                                any_fine |= grid.get([mx * 4 + dx, my * 4 + dy, mz * 4 + dz]);
                            }
                        }
                    }
                    assert_eq!(
                        grid.macro_get([mx * 4, my * 4, mz * 4]),
                        any_fine,
                        "level {level} macro mismatch at ({mx}, {my}, {mz})"
                    );
                }
            }
        }

        // Cast 2,000 randomized + targeted edge rays per level (8,000 total).
        let s = level + 1;
        let b = 1i32 << s;
        let mut fine_steps_sum = 0u64;
        let mut macro_steps_sum = 0u64;
        for i in 0..2_000 {
            let (o, target) = match i % 5 {
                // Axis-aligned along X/Y/Z across macro boundaries and negative coords.
                0 => {
                    let axis = (i / 5) % 3;
                    let base = [0, 1, 2].map(|_| (rng.between(-120, 120) as i32) * b + 1);
                    let mut t = base;
                    t[axis] += (rng.between(-70, 70) as i32) * b;
                    (base, t)
                }
                // Rays starting and ending in the same 4^3 macro block.
                1 => {
                    let m_base = [0, 1, 2].map(|_| (rng.between(-40, 40) as i32) * 4 * b);
                    let o = m_base.map(|v| v + rng.between(0, 4 * i64::from(b)) as i32);
                    let t = m_base.map(|v| v + rng.between(0, 4 * i64::from(b)) as i32);
                    (o, t)
                }
                // Rays grazing exact corners / edges / macro-boundary pillars.
                2 => {
                    let o = [0, 1, 2].map(|_| (rng.between(-16, 16) as i32) * b);
                    let d = [0, 1, 2].map(|_| (rng.between(-32, 32) as i32) * b);
                    (o, [o[0] + d[0], o[1] + d[1], o[2] + d[2]])
                }
                // Long diagonal rays crossing toroidal wrap and range clipping.
                3 => {
                    let o = [0, 1, 2].map(|_| rng.between(-300, 300) as i32 * b + 1);
                    let t = [0, 1, 2].map(|_| rng.between(-300, 300) as i32 * b + 1);
                    (o, t)
                }
                // General random half-voxel endpoints inside +-80 blocks.
                _ => {
                    let o = [0, 1, 2].map(|_| rng.between(-80 * i64::from(b), 80 * i64::from(b)) as i32);
                    let t = [0, 1, 2].map(|_| rng.between(-80 * i64::from(b), 80 * i64::from(b)) as i32);
                    (o, t)
                }
            };
            let fine = grid.cast(o, target);
            let mac = grid.cast_macro(o, target);
            assert_eq!(
                (mac.blocked, mac.clipped),
                (fine.blocked, fine.clipped),
                "level {level} ray {i} mismatch: o={o:?} target={target:?} fine={fine:?} macro={mac:?}"
            );
            fine_steps_sum += u64::from(fine.steps);
            macro_steps_sum += u64::from(mac.steps);
        }
        assert!(
            macro_steps_sum < fine_steps_sum,
            "level {level} macro-skip must reduce steps ({macro_steps_sum} vs {fine_steps_sum})"
        );
        eprintln!(
            "OPT-8I macro-skip level={level}: rays=2000 mismatches=0 fine_steps={fine_steps_sum} macro_steps={macro_steps_sum} ratio={:.2}x",
            fine_steps_sum as f64 / macro_steps_sum.max(1) as f64
        );
    }
}

#[test]
fn incremental_sync_macro_matches_full_recompute_across_xy_scrolls_and_edits() {
    let mut rng = Rng(0x8E_0123_4567_89AB);
    let mut grid = BlockGrid::new(0);
    // Seed sparse occupancy across the full 256^3 toroidal window including negative/wrapping bounds.
    for _ in 0..2500 {
        let p = [0, 1, 2].map(|_| rng.between(-300, 300));
        grid.set(p, true);
    }
    grid.set_box([-10, 60, -20], [35, 72, 18]);
    let _ = grid.sync_macro();
    grid.clear_dirty_z();

    // Simulate 1-block X, Y, Z toroidal scroll clears + sparse refills + single-block clears.
    let ops = [
        ([-128i64, -128, -128], [-127i64, 128, 128]), // 1-block X scroll slab
        ([31i64, -128, -128], [32i64, 128, 128]),     // X word-boundary slab
        ([-128i64, 63, -128], [128i64, 64, 128]),     // 1-block Y scroll slab
        ([-128i64, -128, 12], [128i64, 128, 13]),     // 1-block Z scroll slab
        ([248i64, 248, 248], [264i64, 264, 264]),     // wrapping multi-word box
    ];
    for (step, &(clo, chi)) in ops.iter().enumerate() {
        grid.clear_box(clo, chi);
        // Re-populate a few blocks inside the cleared slice, then clear one of them individually.
        let sample = [clo[0], (clo[1] + chi[1]) / 2, (clo[2] + chi[2]) / 2];
        grid.set(sample, true);
        if step % 2 == 1 {
            grid.set(sample, false);
        }
        grid.set_word_mask(clo[0] & !31, sample[1], sample[2], 0x0101_0001);
        let mut fresh = grid.clone();
        fresh.mark_all_z_dirty();
        let full_macro = fresh.sync_macro().0.to_vec();
        let (inc_macro, dirty_mz) = grid.sync_macro();
        assert_eq!(
            inc_macro,
            full_macro.as_slice(),
            "step {step}: incremental sync_macro diverged from full recompute"
        );
        assert_ne!(dirty_mz, 0, "step {step}: expected non-zero dirty_macro_z");
        grid.clear_dirty_z();
    }
}
