//! `TASK-S25-55`: the **before** numbers of the LOD transitions' criteria (`LT-1`, `LT-2`, `LT-7`,
//! `LT-10`; `docs/research/lod-transitions.md` §6), measured on today's clipmap with the CPU cut
//! simulator ([`cav_sim::world::lod_audit`]) and set beside two reference rules that are not in
//! the engine: the raw distance rule and the distance rule with a 25 % dead band.
//!
//! Each criterion is written here, before it was measured, as the bound a rule must meet; each
//! has a **control arm**: a rule that must fail it, and does on today's build. A test fails if the
//! reference rule misses its bound or if the control meets it (the criterion would then guard
//! nothing). Numbers are printed (`cargo test -p cav-sim --test lod_transitions_before --
//! --nocapture`) and recorded in `docs/slices/S25.md` §7.50.
//!
//! Criteria, written first:
//!
//! * `LT-1 (a)`: on 1,000 approaches (150 for today's boxes) with a slow sway of 5 % of the distance, and a backward
//!   excursion under 25 %, no point's level rises again (0 of them). Passes: the dead band.
//!   Controls: today's snapped boxes and the raw rule (more than 0 each).
//! * `LT-1 (b)`: in a hover of ±10 % of the distance across the switch, for 400 steps, 0 level
//!   changes, once the camera has come within the hover's reach, at each of levels 1 to 3. Passes: the dead band. Controls: the raw rule and today's
//!   boxes (more than 0 each).
//! * `LT-2`: the distance at which a level begins varies at most 1.15× across 1,000 directions.
//!   Control: today's boxes (more than 1.15× at some level). The real reference cut misses it
//!   (1.27×; its geometry bounds it by 1.30×): measured and reported, the bound not moved.
//! * `LT-7` (the part a CPU run can show: what the *cut* changes, without any streaming): in
//!   a 600-frame climb, dive and sweep with a ±4 m wobble, no region is refined and made coarse
//!   again (or the reverse) with the camera's distance to it changed by less than 25 %, over the
//!   bricks with matter (the first run listed air bricks too and was re-measured)
//!   (`FlightReport::chatter`, 0). Passes: the dead band. Control: the raw rule and today's boxes
//!   (more than 0 in some flight). A node that is refined on the way in and made coarse on the
//!   way out is not chatter: it is the one swap each way the rule allows.
//! * `LT-10` (the error at the switch): at today's switch an any-cover coarse surface is more than
//!   1 px wrong (the criterion's bound is 1 px). Control of a criterion that the smooth surface
//!   must meet in `TASK-S25-56`..`58`; here only the control is measured, and it must fail.

use cav_core::Vec3;
use cav_core::voxel::Aabb;
use cav_core::voxel::world::{Terrain, WorldGrid};
use cav_sim::world::lod_audit::{
    Flight, Matter, PointRule, Rule, any_cover_error, approaches, band_error_px, corner_factor, fly_cut,
    hover, pixels_per_radian, start_distances,
};

const PITCH: f64 = 0.1;
const DEAD_BAND: PointRule = PointRule::Hysteresis { margin: 0.8 };

/// The town's extent for the flights: its terrain's 200 m square and its height from the tunnel
/// to the tallest building.
fn extent() -> Aabb {
    Aabb::new(Vec3::new(-100.0, -100.0, -6.0), Vec3::new(100.0, 100.0, 24.0))
}

fn grid() -> WorldGrid {
    WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch: PITCH, supersample: 1 }
}

#[test]
fn the_pixel_arithmetic_is_the_notes() {
    // §10.1: s = 1,713 px (a pixel at the centre is 5.84e-4 rad), kappa = 1.41 for 16:9.
    assert!((pixels_per_radian(1080.0) - 1713.0).abs() < 1.0, "{}", pixels_per_radian(1080.0));
    assert!((corner_factor() - 1.41).abs() < 0.01, "{}", corner_factor());
}

/// `LT-1 (a)`. The first measurement (150 approaches a row) could not separate the dead band from
/// the raw rule: both had 0. At 1,000 approaches, at a sway of 15 %, the raw rule re-coarsens on a
/// few approaches whose backward excursion is under 25 % (10 of 550), so it is a control too; the
/// dead band has none at any sway. Today's boxes (150 approaches, as before: each costs a clipmap
/// per step) fail at 5 % and above.
#[test]
fn the_approach_criterion_lt1a_passes_the_dead_band_and_fails_the_raw_rule_and_todays_boxes() {
    for sway in [0.0, 0.05, 0.15] {
        let today = approaches(Rule::Today, sway, 150, PITCH, 11);
        let raw = approaches(Rule::Point(PointRule::Raw), sway, 1000, PITCH, 11);
        let dead = approaches(Rule::Point(DEAD_BAND), sway, 1000, PITCH, 11);
        println!("LT-1a sway {sway}: today {today:?}\n   raw {raw:?}\n   dead band {dead:?}");
        assert_eq!(
            dead.rises_small_excursion, 0,
            "the dead band re-coarsens on a small excursion at sway {sway}"
        );
        if sway >= 0.05 {
            assert!(
                today.rises_small_excursion > 0,
                "the control (today's boxes) meets LT-1 (a) at sway {sway}"
            );
        }
        if sway >= 0.15 {
            assert!(
                raw.rises_small_excursion > 0,
                "the control (raw distance) meets LT-1 (a) at sway {sway}"
            );
        }
    }
}

#[test]
fn the_hover_criterion_lt1b_passes_the_dead_band_and_fails_the_raw_rule_and_the_boxes() {
    for k in 1..=3u8 {
        let today = hover(Rule::Today, k, PITCH, 3);
        let raw = hover(Rule::Point(PointRule::Raw), k, PITCH, 3);
        let dead = hover(Rule::Point(DEAD_BAND), k, PITCH, 3);
        println!("LT-1b level {k}: level changes in 400 steps: today {today}, raw {raw}, dead band {dead}");
        assert_eq!(dead, 0, "the dead band changes level in a hover at level {k}");
        assert!(raw > 0, "the control (raw distance) holds still in a hover at level {k}");
        assert!(today > 0, "the control (today's boxes) holds still in a hover at level {k}");
    }
}

/// `LT-2` as worded (at most 1.15x, on the point's distance). Three arms: today's boxes (the
/// control, over 2x); the idealised distance rule, a function of the distance alone, which is 1.00
/// by construction and so **no evidence** (kept to show the metric); and the **real** reference
/// cut, whose node boxes are what a drawn cut is made of. Measured: the real cut halves today's
/// spread but does **not** meet 1.15, and cannot with cube nodes: a point in a node of level `k`
/// is up to the node's diagonal beyond the box distance that decides the level, and that is
/// `sqrt(3) * 2^k / (d0 * 2^(k-1))` = 0.30 of the switch at every level, so the spread is bounded by 1.30 and, as measured, sits near 1.27 (not
/// near 1.15) on the point metric. The criterion is not moved here (see §7.50 and the report: the
/// owner's call is whether `LT-2` is stated on the node box's distance, where the cut is 1.00, or
/// the cut is dithered over a node's width); what is asserted is the geometric bound and the gain.
#[test]
fn the_order_criterion_lt2_todays_boxes_fail_it_and_the_real_cut_is_bounded_by_its_geometry() {
    let today = start_distances(Rule::Today, 1000, 12, PITCH, 5);
    let ideal = start_distances(Rule::Point(PointRule::Raw), 1000, 12, PITCH, 5);
    let cut = start_distances(Rule::Cut, 1000, 12, PITCH, 5);
    for (name, rows) in [("today", &today), ("idealised distance rule", &ideal), ("real reference cut", &cut)]
    {
        for s in rows {
            println!(
                "LT-2 {name} level {}: starts {:.1}..{:.1} bricks, ratio {:.2}",
                s.level,
                s.nearest,
                s.farthest,
                s.ratio()
            );
        }
    }
    // The control of the criterion: today's boxes miss 1.15 by far.
    assert!(today.iter().any(|s| s.ratio() > 1.15), "the control (today's boxes) meets LT-2");
    // The idealised rule is 1.00; that it passes says nothing about a cut.
    assert!(ideal.iter().all(|s| s.ratio() <= 1.0 + 1e-9));
    // The real cut: bounded by its geometry (sqrt(3) * 2 / d0 = 0.304, a little slack for the
    // bisection), and far better than today's.
    let geometric = 1.0 + 3f64.sqrt() * 2.0 / 11.4 + 0.01;
    for (c, t) in cut.iter().zip(&today) {
        assert!(
            c.ratio() <= geometric,
            "level {}: the real cut spreads {:.2}x, over its geometry",
            c.level,
            c.ratio()
        );
        assert!(
            c.ratio() < 0.75 * t.ratio(),
            "level {}: the real cut is not better than today's boxes",
            c.level
        );
    }
}

/// The town's matter, for the flights: the real pieces of the `town` scene, on its own grid.
fn town_world() -> World {
    World::new(dev::town().world.as_ref().expect("a world"))
}

#[test]
fn the_change_criterion_lt7_passes_the_dead_band_and_fails_the_raw_rule_and_the_boxes() {
    let world = town_world();
    let grid = world.grid;
    let extent = extent();
    let mut matter = Matter::new(world.all_pieces(), grid);
    let mut today_fails = false;
    let mut raw_fails = false;
    for flight in Flight::ALL {
        let today = fly_cut(flight, &grid, &extent, 4.0, None, Some(&mut matter));
        let raw = fly_cut(flight, &grid, &extent, 4.0, Some(None), Some(&mut matter));
        let dead = fly_cut(flight, &grid, &extent, 4.0, Some(Some(0.8)), Some(&mut matter));
        println!(
            "LT-7 {flight:?} (bricks with matter): today {today:?}\n   raw {raw:?}\n   dead band {dead:?}"
        );
        assert_eq!(dead.chatter, 0, "the dead band chatters in {flight:?}");
        today_fails |= today.chatter > 0;
        raw_fails |= raw.chatter > 0;
    }
    assert!(today_fails, "the control (today's boxes) meets LT-7 in every flight");
    assert!(raw_fails, "the control (the raw rule) meets LT-7 in every flight");
}

/// The first measurement listed every brick of the extent, air included; the renderer draws only
/// bricks with matter. The control of that filter: the unfiltered list is far longer than the
/// filtered one (so the unfiltered chatter counted air), and the filtered list is the one the
/// criterion is measured on.
#[test]
fn the_drawn_lists_hold_only_bricks_with_matter_and_the_unfiltered_control_is_far_longer() {
    let world = town_world();
    let grid = world.grid;
    let extent = extent();
    let mut matter = Matter::new(world.all_pieces(), grid);
    for flight in Flight::ALL {
        let with = fly_cut(flight, &grid, &extent, 4.0, None, Some(&mut matter));
        let all = fly_cut(flight, &grid, &extent, 4.0, None, None);
        println!(
            "{flight:?}: most items per frame, all bricks {} / with matter {}",
            all.most_items, with.most_items
        );
        assert!(with.most_items > 0, "{flight:?}: nothing drawn");
        assert!(
            with.most_items * 2 < all.most_items,
            "{flight:?}: the matter filter removes too little ({} of {})",
            with.most_items,
            all.most_items
        );
    }
}

#[test]
fn the_switch_error_lt10_is_far_over_a_pixel_at_todays_band() {
    // Any-cover matter on the town's own terrain and on a 10 m hill, from the real voxeliser.
    let town = Terrain {
        lo: [-100.0, -100.0],
        hi: [100.0, 100.0],
        bottom: -5.0,
        level: -0.3,
        relief: 0.25,
        wavelength: 60.0,
        seed: 1,
        frame: [0.0; 2],
    };
    let hill = Terrain { relief: 10.0, level: 0.0, ..town };
    let grid = grid();
    for (name, terrain) in [("town relief", town), ("10 m hill", hill)] {
        for k in 1..=3u8 {
            let e = any_cover_error(&terrain, &grid, k);
            let px = band_error_px(&grid, k, e.max);
            println!(
                "LT-10 {name} level {k}: any-cover mean {:+.2} max {:.2} cell over {} samples; error at today's switch {px:.1} px",
                e.mean, e.max, e.samples
            );
            // The criterion's bound is 1 px; the control must be over it.
            assert!(px > 1.0, "the control meets LT-10 on {name} at level {k}: {px:.2} px");
        }
    }
    // The note's 13.8 px is the arithmetic for a 1.04-cell error, at every level.
    for k in 1..=3u8 {
        let px = band_error_px(&grid, k, 1.04);
        assert!((px - 13.8).abs() < 0.5, "level {k}: {px}");
    }
}

// ---- The cost counts (`LT-9`, `LT-13`; note §10.4) ----------------------------------------------
//
// Criteria, written first. The caps of the renderer are 8,192 bricks and 12.6 M vertices
// (`cav_render::world`), the byte budget of `LT-9` 60 MB at 28 bytes a vertex (16 of vertex, 12 of
// indices, note §5.6).
//
// * `COST-1`: counts fall (never rise) as `tau` or `tau_app` rises, on both worlds.
// * `COST-2` (the note's claim, to be confirmed or refuted): at `tau` 1, `tau_app` 1 `stress-1e10`
//   needs more than the caps; at `tau` 2, `tau_app` 2 it fits both caps. Control of the claim: the
//   same count at `tau` 4, `tau_app` 4 must be far below it (the counts are not constant).
// * `COST-3`: what the town needs in bytes against the 60 MB of `LT-9`. First written as "some
//   `(tau, tau_app)` meets it", which 4/4 meets trivially; after review: the town is over 60 MB at
//   1/1 and 1/2 and under it at 2/2 (the measured finding, so that a change in the model moves it).

use cav_core::voxel::world::Piece;
use cav_sim::dev;
use cav_sim::world::World;
use cav_sim::world::lod_audit::{Cost, CostModel, structure_cost, structure_features};

const CAP_BRICKS: u64 = 8192;
const CAP_VERTICES: u64 = 12_600_000;
const BUDGET_BYTES: u64 = 60_000_000;

fn extent_of(pieces: &[Piece<'_>]) -> Aabb {
    let mut b = pieces[0].solid.bounds();
    for p in pieces {
        let q = p.solid.bounds();
        b = Aabb::new(
            Vec3::new(b.lo.x.min(q.lo.x), b.lo.y.min(q.lo.y), b.lo.z.min(q.lo.z)),
            Vec3::new(b.hi.x.max(q.hi.x), b.hi.y.max(q.hi.y), b.hi.z.max(q.hi.z)),
        );
    }
    b
}

fn table(name: &str, spec: &cav_sim::SceneSpec, eye: Vec3) -> Vec<((f64, f64), Cost)> {
    let world = World::new(spec.world.as_ref().expect("a world"));
    let pieces = world.all_pieces();
    let extent = extent_of(&pieces);
    let mut model = CostModel::new(pieces, world.grid, extent);
    let features = structure_features();
    let mut out = Vec::new();
    for tau in [1.0, 2.0, 4.0] {
        for tau_app in [1.0, 2.0, 4.0] {
            let cost = model.count(eye, tau, tau_app);
            let (sb, sv) = structure_cost(&model, &features, 25.0, tau, tau_app);
            println!(
                "{name} tau {tau} tau_app {tau_app}: {} bricks {:.2} M vertices {:.0} MB (levels {:?}); the seven 3D scenes add {sb} bricks {:.2} M vertices [estimate]",
                cost.bricks(),
                cost.vertices() as f64 / 1e6,
                cost.bytes() as f64 / 1e6,
                cost.bricks_by_level,
                sv as f64 / 1e6,
            );
            out.push(((tau, tau_app), cost));
        }
    }
    out
}

#[test]
fn slow_the_cost_counts_per_tau_and_tau_app_on_the_town_and_stress_1e10() {
    let town = table("town", &dev::town(), Vec3::new(0.0, 0.0, 2.0));
    let stress = table("stress-1e10", &dev::stress_1e10(), Vec3::new(0.0, 0.0, 2.0));
    for counts in [&town, &stress] {
        for ((t1, a1), c1) in counts {
            for ((t2, a2), c2) in counts {
                if t2 >= t1 && a2 >= a1 {
                    assert!(
                        c2.vertices() <= c1.vertices(),
                        "COST-1: ({t2}, {a2}) costs more than ({t1}, {a1})"
                    );
                }
            }
        }
    }
    let at = |counts: &Vec<((f64, f64), Cost)>, t: f64, a: f64| {
        counts.iter().find(|(k, _)| *k == (t, a)).unwrap().1.clone()
    };
    let over = |c: &Cost| c.bricks() > CAP_BRICKS || c.vertices() > CAP_VERTICES;
    assert!(over(&at(&stress, 1.0, 1.0)), "COST-2: stress-1e10 at 1 px, 1 px fits the caps");
    assert!(!over(&at(&stress, 2.0, 2.0)), "COST-2: stress-1e10 at 2 px, 2 px does not fit the caps");
    assert!(
        at(&stress, 4.0, 4.0).vertices() * 4 < at(&stress, 1.0, 1.0).vertices(),
        "COST-2 control: counts are constant"
    );
    // COST-3 (re-stated after review: "some pair fits" was near-vacuous at 4/4). The finding is
    // where the line falls: the town does not fit 60 MB at the default 1 px / 1 px, nor at 1 px
    // with tau_app 2 px, and does at 2 px / 2 px. The control: the comparison is made on bytes
    // that change (131 MB against 41 MB), so a model that returned one constant would fail it.
    let bytes = |t: f64, a: f64| at(&town, t, a).bytes();
    assert!(bytes(1.0, 1.0) > BUDGET_BYTES, "COST-3: the town fits 60 MB at 1 px, 1 px");
    assert!(bytes(1.0, 2.0) > BUDGET_BYTES, "COST-3: the town fits 60 MB at 1 px, 2 px");
    assert!(bytes(2.0, 2.0) <= BUDGET_BYTES, "COST-3: the town does not fit 60 MB at 2 px, 2 px");
    assert!(
        bytes(1.0, 1.0) > 2 * bytes(2.0, 2.0),
        "COST-3 control: the bytes do not change with the settings"
    );
}

/// MINOR 7 (review): the cost model counts a face cell as a surface cell only if its empty
/// neighbour is inside the brick. Looked at exactly over the town's bricks around the camera
/// (levels 0 and 1), the undercount is `exact / counted - 1`. Measured: 0 % at level 0, 15.7 % at level 1
/// (a flat slab cut by a brick face); bounded here at 20 %, which leaves the finding stand (the town at
/// 2 px / 2 px is 41 MB, 49 MB with 20 % more; the 60 MB line is not crossed). The control is the
/// level-1 gain: the exact count is not simply equal.
#[test]
fn the_surface_cell_count_undercounts_brick_faces_by_a_bounded_amount() {
    use cav_core::voxel::world::ChunkKey;
    use cav_sim::world::lod_audit::surface_cells_exact;
    let world = town_world();
    let pieces = world.all_pieces();
    for level in [0u8, 1] {
        let (mut counted, mut exact) = (0u64, 0u64);
        for z in -2..=1 {
            for y in -6..=5 {
                for x in -6..=5 {
                    let (c, e) = surface_cells_exact(&pieces, &world.grid, level, ChunkKey::new(x, y, z));
                    counted += u64::from(c);
                    exact += u64::from(e);
                }
            }
        }
        let extra = exact as f64 / counted as f64 - 1.0;
        println!(
            "level {level}: counted {counted}, exact {exact}: the model undercounts by {:.2} %",
            100.0 * extra
        );
        assert!(counted > 0);
        assert!(exact >= counted);
        if level == 1 {
            assert!(exact > counted, "control: the faces add nothing at level 1");
        }
        assert!(extra < 0.20, "level {level}: the undercount is {:.2} %", 100.0 * extra);
    }
}
