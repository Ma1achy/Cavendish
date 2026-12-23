//! The host half of the light volume's shadows, on the CPU (TASK-S21-11). Criteria, written
//! before the first run:
//!
//! 1. **The cap holds the fill's rays (T11).** A scene of 150 lamps and six walls, a clipmap of 8
//!    cells a side (1 536 cells in three levels) drained from empty, each cell's rays counted by
//!    the shader's twin ([`FlatLight::ambient_cube_with`]), the counts coming back **three frames
//!    late**: with the cap at 1/25 of the whole drain's rays, **no frame after the fifth casts
//!    more than 1.5 × the cap**, every cell is filled in the end, and the badge says the light is
//!    filling while cells wait and says nothing when the clipmap is full. *Control:* the same
//!    drain with the cap off casts **over 3 × the cap** in one frame (the test could fail), and
//!    its badge is silent.
//! 2. **A cap changes when a cell is filled, never what it holds.** A cell planned under the
//!    cap and the same cell planned with no cap are the same cell at the same index (the plan's
//!    boxes cover the same set of cells whatever the cap); the twin is a function of the cell
//!    alone, so the bytes are the same. (The fill's bytes are held by the gpu tier.)
//! 3. **The window follows the world.** A window moved by three cells holds, at every block of its
//!    new extent, what a window made fresh at the new place holds. *Control:* the window not
//!    brought up to date (the old one) differs from the fresh one at some block. Only the slabs
//!    that entered are asked of the source: under a tenth of the window's blocks.
//! 4. **The range badge.** Counts with clipped rays show the range note; counts with none do not.

use std::collections::BTreeSet;

use cav_core::voxel::emitter::Emission;
use cav_core::voxel::world::ChunkKey;
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::flat::{FlatLight, Shadows};
use cav_sim::world::light::shadow::{BlockGrid, WINDOW};
use cav_sim::world::light::{LightParams, LightScene};

use super::*;
use crate::light_volume::{Clipmap, cell_voxels};

/// Voxels of a set, as a source.
fn source_of(voxels: BTreeSet<[i64; 3]>) -> VoxelSource {
    Box::new(move |lo, hi| {
        voxels.iter().copied().filter(|v| (0..3).all(|a| lo[a] <= v[a] && v[a] < hi[a])).collect()
    })
}

#[test]
fn the_window_follows_the_world_and_asks_only_for_what_entered() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |n: u64| {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) % n
    };
    let voxels: BTreeSet<[i64; 3]> = (0..3000).map(|_| [0, 1, 2].map(|_| next(400) as i64 - 100)).collect();
    let level = 0usize;
    let first = Box3 { lo: [0, 0, 0], hi: [64, 64, 64] };
    let moved = Box3 { lo: [3, 0, 0], hi: [67, 64, 64] };
    let voxels2 = voxels.clone();
    let mut w = ShadowWindows::new();
    w.set_source(Some(source_of(voxels.clone())));
    assert!(w.sync(level, &first));
    let _ = w.take_asked();
    assert!(w.sync(level, &moved));
    let asked = w.take_asked();
    assert!(asked < u64::from(WINDOW as u32).pow(3) / 10, "{asked} blocks asked for a three-cell step");
    assert!(!w.sync(level, &moved), "nothing changes when the box does not");
    let mut fresh = ShadowWindows::new();
    fresh.set_source(Some(source_of(voxels)));
    fresh.sync(level, &moved);
    let region = window_of(&moved);
    let mut stale = ShadowWindows::new();
    stale.set_source(Some(source_of(voxels2)));
    stale.sync(level, &first);
    let (mut bad, mut stale_bad, mut set) = (0, 0, 0);
    let (lo, hi) = (region.lo, region.hi);
    for z in lo[2]..hi[2] {
        for y in lo[1]..hi[1] {
            for x in lo[0]..hi[0] {
                let b = [x as i32, y as i32, z as i32];
                bad += usize::from(w.grid(level).get(b) != fresh.grid(level).get(b));
                stale_bad += usize::from(stale.grid(level).get(b) != fresh.grid(level).get(b));
                set += usize::from(fresh.grid(level).get(b));
            }
        }
    }
    assert!(set > 100, "only {set} blocks set: the test is thin");
    assert_eq!(bad, 0, "{bad} blocks of the moved window differ from a fresh one");
    assert!(stale_bad > 0, "control: a window not brought up to date is not seen to differ");
}

#[test]
fn the_range_badge_follows_the_counts() {
    let mut cap = RayCap::new(Some(1000));
    assert!(notes(&cap, 5).is_empty());
    cap.observe(&Measured { rays: 100, steps: 900, clipped: 0, cells: 10, ms: 0.0 });
    assert!(notes(&cap, 0).is_empty());
    cap.observe(&Measured { rays: 100, steps: 900, clipped: 3, cells: 10, ms: 0.0 });
    assert!(notes(&cap, 0).iter().any(|n| n.contains("clipped at the range")));
    // It lapses after HISTORY clear frames.
    for _ in 0..HISTORY {
        cap.observe(&Measured { rays: 100, steps: 900, clipped: 0, cells: 10, ms: 0.0 });
    }
    assert!(notes(&cap, 0).is_empty());
}

/// Lamps (each solid) and plain walls.
struct World {
    lamps: std::collections::BTreeMap<[i64; 3], Emission>,
    walls: BTreeSet<[i64; 3]>,
}

impl EmitterField for World {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        Ok(self
            .lamps
            .iter()
            .filter(|(c, _)| (0..3).all(|a| lo[a] <= c[a] && c[a] < lo[a] + 32))
            .map(|(&cell, &emission)| EmittingCell { cell, emission })
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.walls.contains(&cell) || self.lamps.contains_key(&cell))
    }
}

/// 150 lamps and six walls in 64 voxels cubed, flattened with the shadows on, and the solid voxels.
fn scene() -> (FlatLight, BTreeSet<[i64; 3]>) {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let mut world = World { lamps: Default::default(), walls: BTreeSet::new() };
    for i in 0..150 {
        let cell = [0, 1, 2].map(|_| next(64) as i64);
        let rgb = [0, 1, 2].map(|_| next(3000) as f64 / 1000.0);
        world.lamps.insert(cell, Emission::from_linear_rgb(rgb, i % 7 == 3).unwrap());
    }
    for w in 0..6 {
        let axis = w % 3;
        let at = 12 + 8 * w as i64;
        for u in 0..64 {
            for v in 0..64 {
                let mut c = [0i64; 3];
                c[axis] = at;
                c[(axis + 1) % 3] = u;
                c[(axis + 2) % 3] = v;
                world.walls.insert(c);
            }
        }
    }
    let chunks: Vec<ChunkKey> =
        world.lamps.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    let tree = EmitterTree::build(&world, &chunks, 4, 1).unwrap();
    let flat = LightScene::new(&world, &tree, None, LightParams::new(0.25, [0.0; 3])).unwrap().flatten();
    let solid = world.walls.iter().chain(world.lamps.keys()).copied().collect();
    (flat, solid)
}

struct Drain {
    rays_per_frame: Vec<u64>,
    work_per_frame: Vec<u64>,
    filled: u64,
    filling_badge_seen: bool,
    badge_at_end: bool,
    frames: usize,
    cells_first: u64,
}

/// Drains an 8-cell clipmap from empty at a fixed eye, the counts coming back three frames late.
fn drain(cap: Option<u64>, ceiling: Option<u64>, flat: &FlatLight, voxels: &BTreeSet<[i64; 3]>) -> Drain {
    let pitch = flat.pitch;
    let mut grids: Vec<BlockGrid> = (0..3).map(BlockGrid::new).collect();
    for &v in voxels {
        for g in &mut grids {
            g.mark_voxel(v);
        }
    }
    let mut clip = Clipmap::with_side(pitch, 8);
    let mut ray_cap = RayCap::new(cap);
    match ceiling {
        Some(c) => ray_cap.set_ceiling(c),
        None => ray_cap.set_guards(false),
    }
    let eye = [8.0, 8.0, 8.0];
    let mut in_flight: Vec<(usize, Measured)> = Vec::new();
    let mut out = Drain {
        rays_per_frame: Vec::new(),
        work_per_frame: Vec::new(),
        filled: 0,
        filling_badge_seen: false,
        badge_at_end: false,
        frames: 0,
        cells_first: 0,
    };
    for frame in 0..4000 {
        for (_, m) in in_flight.iter().filter(|(due, _)| *due == frame) {
            ray_cap.observe(m);
        }
        in_flight.retain(|(due, _)| *due > frame);
        let allowed = ray_cap.cells_allowed(1 << 40);
        let fills = clip.plan(eye, allowed);
        if fills.is_empty() {
            out.frames = frame;
            break;
        }
        let mut m = Measured::default();
        for f in &fills {
            let k = usize::from(f.level);
            let side = cell_voxels(k) as i32;
            for z in f.cells.lo[2]..f.cells.hi[2] {
                for y in f.cells.lo[1]..f.cells.hi[1] {
                    for x in f.cells.lo[0]..f.cells.hi[0] {
                        let ph = [x, y, z].map(|i| (2 * i as i32 + 1) * side);
                        let (_, st) = flat.ambient_cube_with(ph, Some(&Shadows::new(&grids[k])));
                        m.rays += u64::from(st.rays);
                        m.steps += u64::from(st.steps);
                        m.clipped += u64::from(st.clipped);
                        m.cells += 1;
                    }
                }
            }
        }
        out.filled += m.cells;
        if frame == 0 {
            out.cells_first = m.cells;
        }
        out.rays_per_frame.push(m.rays);
        out.work_per_frame.push(m.work());
        in_flight.push((frame + 3, m));
        let pending: u64 = (0..3).map(|k| clip.pending(k)).sum();
        out.filling_badge_seen |= notes(&ray_cap, pending).iter().any(|n| n.contains("filling"));
    }
    out.badge_at_end =
        !notes(&ray_cap, 0).is_empty() && notes(&ray_cap, 0).iter().any(|n| n.contains("filling"));
    out
}

#[test]
fn the_cap_holds_the_rays_of_a_frame_and_without_it_they_exceed_it() {
    let (flat, voxels) = scene();
    let free = drain(None, None, &flat, &voxels);
    let total: u64 = free.rays_per_frame.iter().sum();
    let cap = total / 25;
    let capped = drain(Some(cap), Some(MAX_SUBMISSION_WORK), &flat, &voxels);
    let worst = capped.rays_per_frame.iter().skip(5).copied().max().unwrap_or(0);
    let worst_free = free.rays_per_frame.iter().copied().max().unwrap_or(0);
    eprintln!(
        "total {total} rays, cap {cap}: capped frames {} (worst after the fifth {worst} = {:.2} x cap, first {}); \
         no cap: {} frames, worst {worst_free} = {:.2} x cap",
        capped.frames,
        worst as f64 / cap as f64,
        capped.rays_per_frame.first().copied().unwrap_or(0),
        free.frames,
        worst_free as f64 / cap as f64,
    );
    assert!(total > 100_000, "the scene casts only {total} rays: the test is thin");
    assert!(worst as f64 <= 1.5 * cap as f64, "a frame cast {worst} rays under a cap of {cap}");
    assert_eq!(capped.filled, free.filled, "every cell is filled in the end");
    assert!(capped.filling_badge_seen, "the badge never said the light was filling");
    assert!(!capped.badge_at_end, "the badge stays on after the clipmap is full");
    // Control: no cap exceeds it, and says nothing.
    assert!(worst_free as f64 > 3.0 * cap as f64, "the uncapped worst frame is only {worst_free}");
    assert!(!free.filling_badge_seen);
}

#[test]
fn no_submission_exceeds_the_ceiling_whatever_the_cap() {
    let (flat, voxels) = scene();
    let free = drain(None, None, &flat, &voxels);
    let total: u64 = free.work_per_frame.iter().sum();
    let ceiling = total / 25;
    // No cap at all: only the ceiling (and the probe and growth) bound a submission.
    let bounded = drain(None, Some(ceiling), &flat, &voxels);
    let worst = bounded.work_per_frame.iter().copied().max().unwrap_or(0);
    eprintln!(
        "ceiling {ceiling} units: worst submission {worst} = {:.2} x ceiling",
        worst as f64 / ceiling as f64
    );
    assert!(worst <= ceiling, "a submission did {worst} units of work under a ceiling of {ceiling}");
    assert_eq!(bounded.filled, free.filled, "every cell is still filled");
    // A cap far above the ceiling changes nothing: the ceiling is the harder of the two.
    let both = drain(Some(total), Some(ceiling), &flat, &voxels);
    assert!(both.work_per_frame.iter().all(|&w| w <= ceiling));
    // The first frame, before any count, is a probe whatever the scene costs.
    assert_eq!(bounded.work_per_frame.len(), bounded.rays_per_frame.len());
    assert!(bounded.cells_first <= PROBE_CELLS.max(4), "the first frame was {} cells", bounded.cells_first);
    // Control: with the guards off the same scene's worst frame is over the ceiling.
    let worst_free = free.work_per_frame.iter().copied().max().unwrap_or(0);
    assert!(
        worst_free > ceiling,
        "the unbounded worst frame {worst_free} is within {ceiling}: the test is thin"
    );
    // The shipped ceiling is what the app runs with, and is a tenth of the driver's limit on a
    // card ten times slower than assumed: 50 M units a second for two seconds is 100 M.
    assert_eq!(RayCap::new(None).ceiling(), MAX_SUBMISSION_WORK);
    const { assert!(MAX_SUBMISSION_WORK * 3 <= 100_000_000) };
}

#[test]
fn a_frame_after_the_probe_grows_by_at_most_the_growth_factor() {
    let mut cap = RayCap::new(None);
    assert_eq!(cap.cells_allowed(1 << 40), PROBE_CELLS);
    cap.observe(&Measured { rays: 40, steps: 400, clipped: 0, cells: 4, ms: 0.0 });
    assert_eq!(cap.cells_allowed(1 << 40), GROWTH * 4);
    cap.observe(&Measured { rays: 80, steps: 800, clipped: 0, cells: 8, ms: 0.0 });
    assert_eq!(cap.cells_allowed(1 << 40), GROWTH * 8);
    // Control: with the guards off the plan is the requested cells.
    cap.set_guards(false);
    assert_eq!(cap.cells_allowed(1 << 20), 1 << 20);
}

/// The most blocks a ray visits: it is cut at the range on every axis.
const MOST_STEPS: u32 = 3 * RANGE as u32 + 1;

#[test]
fn every_loop_of_the_shader_has_a_hard_bound_and_the_march_fits_its_own() {
    let src = include_str!("light_volume.wgsl");
    let constant = |name: &str| -> usize {
        let at = src.find(&format!("const {name}: u32 = ")).unwrap_or_else(|| panic!("no {name}"));
        let rest = &src[at + format!("const {name}: u32 = ").len()..];
        rest[..rest.find('u').unwrap()].parse().unwrap()
    };
    // No unbounded loop: every loop is a `for` whose condition compares its own counter.
    assert!(!src.contains("loop {"), "an unbounded loop in the shader");
    assert!(!src.contains("while"), "a while in the shader");
    for line in src.lines().filter(|l| l.trim_start().starts_with("for (")) {
        let cond = line.split(';').nth(1).unwrap_or("").trim();
        assert!(cond.contains('<'), "a loop without a bound: {line}");
    }
    // The march's bound is above what a ray can need; the cut's above the tree's size.
    assert!(constant("MAX_MARCH") as u32 >= MOST_STEPS, "MAX_MARCH is below {MOST_STEPS}");
    let (flat, voxels) = scene();
    assert!(flat.nodes.len() / cav_sim::world::light::flat::NODE_VECS < constant("MAX_VISITS"));
    // Rays across the world, from anywhere to anywhere, never take more steps than that.
    let mut grid = BlockGrid::new(0);
    for &v in &voxels {
        grid.mark_voxel(v);
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move |n: i64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as i64
    };
    let mut most = 0;
    for _ in 0..20_000 {
        let o = [0, 1, 2].map(|_| (next(400) - 100) as i32);
        let g = [0, 1, 2].map(|_| (next(400) - 100) as i32);
        most = most.max(grid.cast(o, g).steps);
    }
    eprintln!("the most steps of 20 000 rays: {most} (bound {MOST_STEPS})");
    assert!(most <= MOST_STEPS);
    assert!(most > 100, "the rays are too short to test the bound");
}

#[test]
fn a_plan_of_any_budget_covers_each_cell_exactly_once() {
    // A cap splits a layer into rows and runs of cells over frames: every cell of every level
    // must still be planned once and only once, whatever the budgets (a cell planned twice or
    // never would differ from an uncapped fill).
    let eye = [8.0, 8.0, 8.0];
    for budgets in [vec![1u64], vec![3], vec![4], vec![5, 9, 2], vec![7], vec![100], vec![1 << 20]] {
        let mut clip = Clipmap::with_side(0.25, 16);
        let mut seen: std::collections::BTreeMap<(u8, [i64; 3]), u32> = Default::default();
        let mut i = 0;
        loop {
            let budget = budgets[i % budgets.len()];
            i += 1;
            let fills = clip.plan(eye, budget);
            if fills.is_empty() {
                break;
            }
            for f in &fills {
                for z in f.cells.lo[2]..f.cells.hi[2] {
                    for y in f.cells.lo[1]..f.cells.hi[1] {
                        for x in f.cells.lo[0]..f.cells.hi[0] {
                            *seen.entry((f.level, [x, y, z])).or_default() += 1;
                        }
                    }
                }
            }
            assert!(i < 100_000, "the plan never ends for budgets {budgets:?}");
        }
        assert_eq!(seen.len(), 3 * 16 * 16 * 16, "budgets {budgets:?}: cells planned");
        let twice = seen.iter().find(|(_, n)| **n != 1);
        assert!(twice.is_none(), "budgets {budgets:?}: a cell planned {twice:?} times");
    }
}

/// A frame's milliseconds in a model of the card: a floor, and a time a cell, which is 3 times
/// dearer from frame 40 (a dearer region) and 2.8 times for two frames from frame 15 (a burst of
/// other work on the GPU: the build PC's equal frames varied by that).
fn model_ms(frame: usize, cells: u64) -> f64 {
    let region = if frame >= 40 { 3.0 } else { 1.0 };
    let burst = if (15..17).contains(&frame) { 2.8 } else { 1.0 };
    0.8 + cells as f64 * 0.002 * region * burst
}

/// Runs the plan's `cells_allowed` for 120 frames against the model, the times coming back
/// `late` frames late, and returns each frame's modelled milliseconds.
fn run_model(time_cap: Option<f64>, late: usize) -> Vec<f64> {
    let mut cap = RayCap::new(None);
    cap.set_time_cap(time_cap);
    let mut in_flight: Vec<(usize, Measured)> = Vec::new();
    let mut out = Vec::new();
    for frame in 0..120 {
        for (_, m) in in_flight.iter().filter(|(due, _)| *due == frame) {
            cap.observe(m);
        }
        in_flight.retain(|(due, _)| *due > frame);
        let cells = cap.cells_allowed(1 << 40);
        let ms = model_ms(frame, cells);
        // Rays and steps scale with the cells and are far under the other limits here.
        in_flight
            .push((frame + late, Measured { rays: cells * 10, steps: cells * 1000, clipped: 0, cells, ms }));
        out.push(ms);
    }
    out
}

#[test]
fn the_time_cap_holds_when_the_cost_of_a_cell_changes_and_does_not_without_it() {
    for late in [1usize, 3] {
        let held = run_model(Some(8.0), late);
        let worst = held.iter().skip(5).copied().fold(0.0, f64::max);
        let cells_late = held.last().copied().unwrap_or(0.0);
        eprintln!("late {late}: worst {worst:.2} ms after the fifth frame, the last {cells_late:.2} ms");
        assert!(worst <= 8.0, "late {late}: a frame took {worst} ms under a time cap of 8: {held:?}");
        // Not a hollow pass: the frames use a good part of the cap once the cost is known.
        assert!(held.iter().skip(5).copied().fold(0.0, f64::max) > 1.5, "the frames never grew: {held:?}");
        // Control: with no time cap the growth limit alone lets a frame run far over.
        let free = run_model(None, late);
        let worst_free = free.iter().skip(5).copied().fold(0.0, f64::max);
        assert!(
            worst_free > 8.0,
            "late {late}: control: no time cap, yet the worst frame is {worst_free} ms"
        );
    }
}

#[test]
fn disabling_ramp_skips_probe_while_preserving_cap_and_ceiling() {
    let mut cap = RayCap::new(Some(500_000));
    assert_eq!(cap.cells_allowed(1 << 20), PROBE_CELLS, "default cap starts at probe");

    cap.set_ramp(false);
    cap.set_prior_rays_per_cell(64.0);
    let first = cap.cells_allowed(1 << 20);
    assert!(
        first > PROBE_CELLS * 100,
        "without ramp, first frame ({first}) must not stall at PROBE_CELLS={PROBE_CELLS}"
    );
    let expected_ceiling =
        (MAX_SUBMISSION_WORK as f64 / (CEILING_MARGIN * 64.0 * (WORK_PER_RAY + 64) as f64)).floor() as u64;
    assert_eq!(first, expected_ceiling, "ceiling still bounds the first frame");
}

#[test]
fn shadow_windows_sync_honours_raised_outer_shift() {
    let mut win = ShadowWindows::with_levels([0, 1, 4]);
    let target = [32, 32, 32];
    win.set_source(Some(Box::new(move |lo, hi| {
        if (0..3).all(|a| lo[a] <= target[a] && target[a] < hi[a]) { vec![target] } else { Vec::new() }
    })));
    let box2 = crate::light_volume::Box3 { lo: [-16, -16, -16], hi: [16, 16, 16] };
    assert!(win.sync(2, &box2));
    assert_eq!(win.grid(2).level(), 4);
    assert!(
        win.grid(2).cast([1, 1, 1], [129, 129, 129]).blocked,
        "level-4 window must receive target {target:?} shifted by level 4"
    );
    assert!(!win.grid(2).cast([1, 1, 1], [31, 31, 31]).blocked);
}

#[test]
fn ray_cap_decayed_slope_prevents_ninth_frame_explosion() {
    let mut cap = RayCap::new(None);
    cap.set_guards(false);
    cap.set_time_cap(Some(16.0));
    // Heavy slab observed before any cheap sample lowers `floor_ms`.
    cap.observe(&Measured { rays: 200_000, steps: 2_000_000, clipped: 0, cells: 2_000, ms: 1_200.0 });
    // Evict the heavy frame from the 8-sample FIFO using large (1,000-cell) cheap batches so
    // `by_ramp` (2,000) / `by_cap` / `by_ceiling` cannot mask `decayed_slope_ms`.
    for _ in 0..(TIME_HISTORY + 2) {
        cap.observe(&Measured { rays: 32, steps: 128, clipped: 0, cells: 1_000, ms: 0.5 });
    }
    let after_eviction = cap.cells_allowed(2_048);
    assert!(
        after_eviction < 128,
        "decayed slope must prevent immediate 2048-cell spike after eviction (got {after_eviction})"
    );
    assert!(
        cap.expected_ms(2_048).is_some_and(|ms| ms > 50.0),
        "expected_ms for 2,048 cells must remain conservative after eviction: {:?}",
        cap.expected_ms(2_048)
    );
}

#[test]
fn solid_only_batches_never_poison_ray_cap() {
    let mut cap = RayCap::new(Some(8_000));
    cap.set_time_cap(Some(2.0));
    cap.observe(&Measured { rays: 4_000, steps: 40_000, clipped: 0, cells: 8, ms: 1.5 });
    let rpc_before = cap.rays_per_cell();
    let wpc_before = cap.work_per_cell();
    let expected_before = cap.expected_ms(64);
    let allowed_before = cap.cells_allowed(64);

    // 100%-solid early-out dispatches emit `cells == 0` (no air cells shaded).
    for _ in 0..16 {
        cap.observe(&Measured { rays: 0, steps: 0, clipped: 0, cells: 0, ms: 0.05 });
    }
    assert_eq!(cap.rays_per_cell(), rpc_before);
    assert_eq!(cap.work_per_cell(), wpc_before);
    assert_eq!(cap.expected_ms(64), expected_before);
    assert_eq!(cap.cells_allowed(64), allowed_before);
}

#[test]
fn interactive_backpressure_gates_until_readback_lands_and_caps_in_flight() {
    let mut cap = RayCap::new(Some(8_000));
    cap.set_time_cap(Some(2.0));

    // Frame 0: nothing in flight -> allowed to dispatch.
    assert!(!cap.should_wait_for_readback(0));
    // Uncalibrated with 1 probe in flight -> wait so blind probes do not stack.
    assert!(cap.should_wait_for_readback(1));

    // Fast calibrated readback lands (1.0 ms <= 2.0 ms cap).
    cap.observe(&Measured { rays: 800, steps: 4_000, clipped: 0, cells: 4, ms: 1.0 });
    assert!(!cap.should_wait_for_readback(0));
    assert!(!cap.should_wait_for_readback(1));
    // Hard cap at 2 in-flight slots even when fast.
    assert!(cap.should_wait_for_readback(2));

    // Slow calibrated readback lands (3.5 ms > 2.0 ms cap): wait while 1 is in flight, resume at 0.
    cap.observe(&Measured { rays: 6_000, steps: 30_000, clipped: 0, cells: 16, ms: 3.5 });
    assert!(cap.should_wait_for_readback(1));
    assert!(!cap.should_wait_for_readback(0));
}

#[test]
fn interactive_probe_starts_at_probe_cells_and_solid_only_keeps_probe_pace() {
    let mut cap = RayCap::new(Some(8_000));
    cap.set_ceiling(600_000);
    cap.set_prior_rays_per_cell(512.0);
    cap.set_time_cap(Some(3.0));
    cap.set_ramp(true);

    // Frame 0 probe matches PROBE_CELLS = 4 (by_ceiling = floor(600_000 / (3 * 512 * 96)) = 4,
    // by_cap = floor(8_000 / 512) = 15).
    assert_eq!(cap.cells_allowed(64), PROBE_CELLS);

    // 100%-solid batches (`cells == 0`) keep probing at PROBE_CELLS = 4 rather than 1-cell crawls.
    for _ in 0..8 {
        cap.observe(&Measured { rays: 0, steps: 0, clipped: 0, cells: 0, ms: 0.05 });
        assert_eq!(cap.cells_allowed(64), PROBE_CELLS);
    }

    // As soon as the first air-cell batch calibrates, growth/time caps take over cleanly.
    cap.observe(&Measured { rays: 2_048, steps: 10_240, clipped: 0, cells: 4, ms: 0.25 });
    assert!(cap.cells_allowed(64) >= PROBE_CELLS);
}

#[test]
fn occ_patch_shader_validates_in_core_web_and_shadow_windows_tracks_touched_boxes() {
    let module =
        naga::front::wgsl::parse_str(crate::light_volume::OCC_PATCH_WGSL).expect("parse OCC_PATCH_WGSL");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .expect("OCC_PATCH_WGSL must validate in WebGPU core");

    let mut win = ShadowWindows::with_levels([0, 1, 2]);
    let box0 = Box3 { lo: [-16, -16, -16], hi: [16, 16, 16] };
    win.sync_box_with(0, box0, |_, _| {});
    // Initial sync requires full scan; after clean, 1-block X scroll tracks only entering box.
    assert!(win.touched_boxes(0).is_none());
    win.clean(0);

    let box1 = Box3 { lo: [-15, -16, -16], hi: [17, 16, 16] };
    assert!(win.sync_box_with(0, box1, |_, _| {}));
    let touched = win.touched_boxes(0).expect("incremental scroll must preserve touched_boxes");
    assert_eq!(touched.len(), 1);
    assert_eq!(touched[0], Box3 { lo: [16, -16, -16], hi: [17, 16, 16] });

    // Scoped box mutation appends without forcing full scan; clean resets.
    let edit_box = Box3 { lo: [0, 0, 0], hi: [4, 4, 4] };
    win.grid_mut_dirty_box(0, edit_box).set([1, 1, 1], true);
    assert_eq!(win.touched_boxes(0).expect("still scoped").len(), 2);
    win.clean(0);
    assert_eq!(win.touched_boxes(0).expect("clean empty").len(), 0);
}
