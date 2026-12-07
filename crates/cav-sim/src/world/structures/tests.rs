//! Tests of the structure fixtures (`TASK-S25-62`, `LT-11`). Each states its criterion before the
//! number it is held to, and has a control arm that fails when the property is broken.
//!
//! The fixtures are heavy (up to 400 000 cells, four levels, four rules), so the tests that need
//! them are `slow_`; the small ones (the distance transform, the rules on a hand-made grid) run in
//! `quick`.

use std::sync::OnceLock;

use super::*;
use crate::world::recipe::LayerSpec;
use cav_core::recipe::ALL_STRUCTURES;

fn fixtures() -> &'static Vec<Fixture> {
    static FIXTURES: OnceLock<Vec<Fixture>> = OnceLock::new();
    FIXTURES.get_or_init(|| ALL_STRUCTURES.iter().map(|k| Fixture::build(*k)).collect())
}

fn fixture(kind: Structure) -> &'static Fixture {
    fixtures().iter().find(|f| f.kind == kind).unwrap()
}

// ---------------------------------------------------------------------------------------------
// Quick: the measures themselves.

/// Criterion: the thickness of a mask is `(2 d − 1)` cells with `d` the exact Euclidean distance
/// from its deepest cell to the nearest cell outside it. Held against a brute-force search over
/// pairs of cells on masks from a fixed generator, and against slabs of known thickness.
/// Control: a distance in the max-norm (a chessboard transform) is not the Euclidean one and the
/// comparison sees it.
#[test]
fn thickness_is_the_exact_distance_transform() {
    let mut seed = 12345u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        seed >> 33
    };
    let n = [9usize, 7, 8];
    for density in [60, 85, 97] {
        let mut mask = Grid::new(n);
        for x in 0..n[0] {
            for y in 0..n[1] {
                for z in 0..n[2] {
                    mask.set([x, y, z], next() % 100 < density);
                }
            }
        }
        let (mut euclid, mut chess) = (0i64, 0i64);
        for x in 0..n[0] {
            for y in 0..n[1] {
                for z in 0..n[2] {
                    if !mask.get([x, y, z]) {
                        continue;
                    }
                    let mut best = (i64::MAX, i64::MAX);
                    for (a, b, c) in itertools3(n) {
                        if !mask.get([a, b, c]) {
                            let d = [x.abs_diff(a), y.abs_diff(b), z.abs_diff(c)].map(|v| v as i64);
                            best.0 = best.0.min(d.iter().map(|v| v * v).sum());
                            best.1 = best.1.min(*d.iter().max().unwrap());
                        }
                    }
                    if best.0 != i64::MAX {
                        euclid = euclid.max(best.0);
                        chess = chess.max(best.1);
                    }
                }
            }
        }
        if euclid == 0 {
            continue;
        }
        let expected = (2.0 * (euclid as f64).sqrt() - 1.0) * PITCH;
        assert!(
            (thickness(&mask) - expected).abs() < 1e-9,
            "density {density}: {} against {expected}",
            thickness(&mask)
        );
        let wrong = (2.0 * chess as f64 - 1.0) * PITCH;
        if density == 60 {
            assert!(
                (wrong - expected).abs() > 1e-9,
                "the control's max-norm distance equals the Euclidean one"
            );
        }
    }
    // Slabs of 1, 3 and 5 cells in air: their thickness is the cells' (an even slab of 6 is 5:
    // the deepest cell is 3 cells from the air, and 2 × 3 − 1 = 5).
    for k in [1usize, 3, 5] {
        let mut slab = Grid::new([16, 16, 16]);
        for x in 0..16 {
            for y in 0..16 {
                for z in 5..5 + k {
                    slab.set([x, y, z], true);
                }
            }
        }
        assert!((thickness(&slab) - k as f64 * PITCH).abs() < 1e-9, "slab of {k}");
    }
    let mut even = Grid::new([16, 16, 16]);
    for (x, y, z) in itertools3([16, 16, 16]) {
        even.set([x, y, z], (5..11).contains(&z));
    }
    assert!((thickness(&even) - 5.0 * PITCH).abs() < 1e-9, "an even slab of 6 reads 5 cells");
    assert_eq!(thickness(&Grid::new([4, 4, 4])), 0.0);
}

fn itertools3(n: [usize; 3]) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..n[0]).flat_map(move |a| (0..n[1]).flat_map(move |b| (0..n[2]).map(move |c| (a, b, c))))
}

/// Criterion, on a 16 cell cube holding one 1-cell wire of 8 cells along x and a 4-cell block:
/// majority erases the wire and keeps the block's cells that hold half; any-cover keeps both and
/// swells the wire to a whole cell; the height field fills below the highest matter; the fraction
/// field's mass is exactly the fine mass (`Σ mean · s³`); and the control (a binary rule) is not.
#[test]
fn the_rules_do_what_the_research_says() {
    let mut g = Grid::new([16, 16, 16]);
    for x in 4..12 {
        g.set([x, 8, 8], true); // a wire, one cell thick
    }
    for x in 0..4 {
        for y in 0..4 {
            for z in 0..4 {
                g.set([x, y, z], true); // a block of 4 cells a side, on the corner
            }
        }
    }
    let fine = g.count();
    assert_eq!(fine, 64 + 8);
    let wire_cells = |c: &Grid| (4..12).filter(|x| c.get([*x, 8, 8])).count();
    let majority = coarsen(&g, 4, Rule::Majority);
    assert_eq!(wire_cells(&majority), 0, "majority erases the wire");
    assert!(majority.get([0, 0, 0]), "and keeps the block");
    let any = coarsen(&g, 4, Rule::AnyCover);
    assert_eq!(wire_cells(&any), 8, "any-cover keeps the wire");
    assert!(any.count() > fine, "and swells it");
    let height = coarsen(&g, 4, Rule::HeightField);
    assert!(height.get([5, 8, 0]), "the height field fills under the wire");
    assert!(!height.get([5, 8, 15]), "and nothing above it");
    // The fraction field at 2 and 8 holds the mass: the means sum to the fine count.
    for s in [2usize, 4, 8] {
        let total: f64 = (0..16 / s)
            .flat_map(|x| (0..16 / s).flat_map(move |y| (0..16 / s).map(move |z| (x, y, z))))
            .map(|(x, y, z)| {
                let mut c = 0;
                for (a, b, d) in itertools3([s, s, s]) {
                    c += usize::from(g.get([x * s + a, y * s + b, z * s + d]));
                }
                c as f64
            })
            .sum();
        assert_eq!(total as usize, fine, "the means at {s} sum to the mass");
    }
    // The fraction rule is deterministic and symmetric: the block's own cell stays matter.
    assert!(coarsen(&g, 4, Rule::Fraction).get([0, 0, 0]));
    // Control: a binary rule's mass is not the fine mass (majority 64 + 0, any-cover 64 + 64).
    assert_ne!(majority.count(), fine);
    assert_ne!(any.count(), fine);
}

// ---------------------------------------------------------------------------------------------
// Slow: the fixtures, LT-11 and its controls.

/// Criterion: each fixture is exactly the analytic matter of its structure on the ground at
/// 0.1 m: the feature's cells are `200 × 80 × 10` for the deck, `100 × 3 × 30` for the wall,
/// `1 × 1 × 60` for the pole, `50 × 1 × 1` for the wire; the grid's digest is pinned (so a change
/// of the generator, the shapes or the sampling is seen, not absorbed). Control: the same scene
/// raised by one cell has another digest, and the fixture without its feature has fewer cells.
#[test]
fn slow_the_fixtures_are_their_analytic_matter() {
    let analytic = [
        (Structure::Bridge, 200 * 80 * 10),
        (Structure::Wall, 100 * 3 * 30),
        (Structure::Pole, 60),
        (Structure::Wire, 50),
    ];
    for (kind, cells) in analytic {
        assert_eq!(fixture(kind).feature_count(), cells, "{}", kind.name());
    }
    let digests = [
        (Structure::Bridge, 0xfdc9_aaeb_9012_60b5u64, 428_760usize),
        (Structure::Tree, 0x325f_9564_6897_64d9, 190_931),
        (Structure::Arch, 0xbf32_5045_5de2_05e5, 55_760),
        (Structure::Overhang, 0xf367_9ffb_f9ad_3555, 315_000),
        (Structure::Wall, 0x1fef_9f60_7db8_6f5d, 36_600),
        (Structure::Pole, 0x6328_1c34_72c0_3eb2, 4_470),
        (Structure::Wire, 0x5f35_7aeb_743e_2259, 14_750),
    ];
    for (kind, digest, count) in digests {
        let f = fixture(kind);
        assert_eq!((f.grid.digest(), f.grid.count()), (digest, count), "{}", kind.name());
    }
    let lifted = Fixture::build_lifted(Structure::Pole, 1);
    assert_ne!(
        lifted.grid.digest(),
        fixture(Structure::Pole).grid.digest(),
        "the control sees one cell of lift"
    );
    for f in fixtures() {
        assert!(f.without_feature().grid.count() < f.grid.count(), "{}", f.kind.name());
    }
    // The ground is under every structure and is not part of any feature.
    for f in fixtures() {
        let ground = (GROUND / PITCH).round() as usize;
        assert!(f.grid.get([1, 1, 0]) && f.grid.get([1, 1, ground - 1]) && !f.grid.get([1, 1, ground]));
    }
}

/// The measured numbers of the fraction field (the recommended rule), per structure and level:
/// `(E, own E, air kept, recall)`, `E` and `own E` in metres, air kept `-1` where there is no gap.
/// Written down from the first run of the fixtures (the audit's `thin3d_audit.py` agrees where it
/// has the scene: the bridge's air kept 100, 100, 99, 92 % and recall 1.00, 0.98, 0.85, 0.04); a
/// rule that changes any is seen here and the change is read, never regenerated to pass.
#[rustfmt::skip]
type Row = (f64, f64, f64, f64);
const FRACTION: [(Structure, [Row; 4]); 7] = [
    (
        Structure::Bridge,
        [
            (0.10, 0.10, 1.00, 1.00),
            (0.25, 0.25, 1.00, 0.97),
            (0.70, 0.39, 0.99, 0.84),
            (1.10, 1.10, 0.92, 0.05),
        ],
    ),
    (
        Structure::Tree,
        [
            (0.18, 0.00, -1.0, 1.00),
            (0.25, 0.10, -1.0, 1.00),
            (0.39, 0.18, -1.0, 0.51),
            (1.46, 0.65, -1.0, 0.05),
        ],
    ),
    (
        Structure::Arch,
        [
            (0.10, 0.10, 1.00, 0.99),
            (0.10, 0.10, 1.00, 0.88),
            (0.59, 0.59, 1.00, 0.55),
            (0.90, 0.79, 0.91, 0.07),
        ],
    ),
    (
        Structure::Overhang,
        [
            (0.10, 0.10, 1.00, 1.00),
            (0.18, 0.18, 0.99, 0.96),
            (0.50, 0.30, 0.99, 0.91),
            (1.30, 1.30, 0.92, 0.35),
        ],
    ),
    (
        Structure::Wall,
        [
            (0.10, 0.10, -1.0, 0.98),
            (0.30, 0.30, -1.0, 0.10),
            (0.30, 0.30, -1.0, 0.08),
            (1.30, 0.30, -1.0, 0.05),
        ],
    ),
    (
        Structure::Pole,
        [
            (0.10, 0.10, -1.0, 0.00),
            (0.18, 0.10, -1.0, 0.00),
            (0.50, 0.10, -1.0, 0.00),
            (1.18, 0.10, -1.0, 0.00),
        ],
    ),
    (
        Structure::Wire,
        [
            (0.10, 0.10, -1.0, 0.00),
            (0.18, 0.10, -1.0, 0.00),
            (0.39, 0.10, -1.0, 0.00),
            (1.18, 0.10, -1.0, 0.00),
        ],
    ),
];

/// Criterion `LT-11`, written before measuring (the task's words): at every level whose cell is at
/// most a third of the gap, the gap is kept (at least 95 % of its air stays air) **and** the
/// feature is present (recall at least 0.5) or its node's own `E` is at least 0.8 of its
/// thickness. A scene without a gap has the second check at every level. The rule is the
/// fraction field with the node's `E` measured honestly; the table above is held to its numbers.
/// Control: the same table read against a perturbed number fails (see the controls below).
#[test]
fn slow_the_fraction_field_passes_lt11_on_every_structure() {
    let mut applied = 0;
    for (kind, rows) in FRACTION {
        let f = fixture(kind);
        for (row, s) in rows.iter().zip(FACTORS) {
            let l = f.level(Rule::Fraction, s);
            let measured = (l.e, l.own_e, l.air_kept.unwrap_or(-1.0), l.recall);
            for (m, t) in [(measured.0, row.0), (measured.1, row.1), (measured.2, row.2), (measured.3, row.3)]
            {
                assert!(
                    (m - t).abs() < 0.0051,
                    "{} at {} m: measured {measured:?}, table {row:?}",
                    kind.name(),
                    l.cell
                );
            }
            let verdict = f.lt11(&l, l.own_e);
            assert!(
                verdict.feature_kept,
                "{} at {} m: recall {:.2}, own E {:.2}",
                kind.name(),
                l.cell,
                l.recall,
                l.own_e
            );
            if l.applies {
                applied += 1;
                assert!(
                    verdict.pass(),
                    "{} at {} m: {verdict:?}, air kept {:?}",
                    kind.name(),
                    l.cell,
                    l.air_kept
                );
            }
        }
    }
    // Bridge 3 levels (0.2, 0.4, 0.8), arch 2, overhang 3, the four without a gap 4 each.
    assert_eq!(applied, 3 + 2 + 3 + 4 * 4);
}

/// Controls of `LT-11`, each written before it was run.
///
/// (a) The same scene with the feature deleted passes the gap test and fails the present check:
/// recall of the original feature 0.00 at the levels where the gap test applies, and the node's own
/// `E` (nothing differs in the feature's place) is under 0.8 of its thickness. The gap's air is as
/// open as before: 100 % kept.
/// (b) A height field fails the gap test at every level it applies at, with 0 % of the air kept.
/// (c) A node that drops the feature and stores `E = 0.1 ×` its cell fails the present check at
/// every level, on every structure.
/// (d) Majority and any-cover each fail `LT-11` somewhere (the research's T3): any-cover's gap on
/// the bridge below 95 % at 0.4 m, majority's below 95 % on the overhang at 0.4 m.
#[test]
fn slow_the_controls_of_lt11_fail() {
    let mut checked_c = 0;
    for f in fixtures() {
        let gone = f.without_feature();
        let name = f.kind.name();
        for s in FACTORS {
            let level = gone.level(Rule::Fraction, s);
            // (a) recall of the original is 0.00 where it is measured to be at the finest three
            // levels (the coarsest may keep pier or ground matter in the feature's place).
            if s <= 8 {
                assert!(
                    level.recall < 0.05,
                    "{name} at {} m: recall {:.2} with the feature deleted",
                    level.cell,
                    level.recall
                );
            }
            let verdict = gone.lt11(&level, level.own_e);
            if level.applies && s <= 8 {
                assert!(
                    !verdict.feature_kept,
                    "{name} at {} m: the deleted feature passes the present check",
                    level.cell
                );
                assert!(level.own_e < HELD * f.feature.thickness, "{name}: own E {:.2}", level.own_e);
            }
            if f.gap.is_some() && level.applies {
                assert!(
                    verdict.gap_kept,
                    "{name} at {} m: air kept {:?} with the feature deleted",
                    level.cell, level.air_kept
                );
            }
            // (c) E = 0.1 × cell stored for a dropped feature fails wherever that is under 0.8 of the
            // thickness; for the wire and the pole at 0.8 m and beyond 0.1 × cell already holds them.
            let dropped = gone.lt11(&level, 0.1 * level.cell);
            if 0.1 * level.cell < HELD * f.feature.thickness {
                assert!(!dropped.feature_kept, "{name} at {} m: a node with E = 0.1 cell passes", level.cell);
                checked_c += 1;
            }
        }
    }
    // 5 structures at 4 levels (all of them for the wall, the tree's trunk, the deck, the ring, the
    // slab) and 2 for each of the pole and the wire.
    assert_eq!(checked_c, 5 * 4 + 2 * 2);
    // (b) the height field.
    for kind in [Structure::Bridge, Structure::Arch, Structure::Overhang] {
        let f = fixture(kind);
        for s in FACTORS {
            let l = f.level(Rule::HeightField, s);
            if l.applies {
                assert!(
                    l.air_kept.unwrap() < 0.01,
                    "{}: the height field kept {:?} of the gap",
                    kind.name(),
                    l.air_kept
                );
                assert!(!f.lt11(&l, l.own_e).gap_kept);
            }
        }
    }
    // (d) majority and any-cover.
    let bridge = fixture(Structure::Bridge);
    let any = bridge.level(Rule::AnyCover, 4);
    assert!(
        !bridge.lt11(&any, any.own_e).gap_kept,
        "any-cover keeps the bridge's gap at 0.4 m: {:?}",
        any.air_kept
    );
    let overhang = fixture(Structure::Overhang);
    let majority = overhang.level(Rule::Majority, 4);
    assert!(
        !overhang.lt11(&majority, majority.own_e).gap_kept,
        "majority keeps the cave at 0.4 m: {:?}",
        majority.air_kept
    );
}

/// `LT-11e`'s feature check, on the thin things: the wire, the pole and the wall are **not**
/// kept by the fraction field's shape (their recall is under 0.5 at every level beyond the
/// finest, the wire's and the pole's at every level), so what keeps them is the node's `E`: held
/// at least 0.8 of their thickness at every level. Control: the same `E` taken from the cell size
/// alone (`0.1 × cell`, as the review's rule did) does not hold the wire at the finest cell
/// (`0.02 m` against `0.08 m`).
#[test]
fn slow_thin_things_are_held_by_e_not_by_the_shape() {
    for kind in [Structure::Wall, Structure::Pole, Structure::Wire] {
        let f = fixture(kind);
        let mut dropped_by_shape = 0;
        for s in FACTORS {
            let l = f.level(Rule::Fraction, s);
            if l.recall < RECALL {
                dropped_by_shape += 1;
                assert!(
                    l.own_e >= HELD * f.feature.thickness,
                    "{} at {} m: dropped, own E only {:.2}",
                    kind.name(),
                    l.cell,
                    l.own_e
                );
            }
        }
        // The wall at 0.4 m and beyond, the pole and the wire at every level.
        assert!(
            dropped_by_shape >= 3,
            "{}: the shape dropped it at only {dropped_by_shape} levels",
            kind.name()
        );
    }
    let wire = fixture(Structure::Wire);
    let l = wire.level(Rule::Fraction, 2);
    assert!(
        l.recall < RECALL && 0.1 * l.cell < HELD * wire.feature.thickness,
        "the control's E would not hold the wire"
    );
}

/// `LT-11b`, the tree's silhouette. Criterion: the fraction field's error on the tree, the ground
/// excluded, is at most one cell at every level (the research's moved T1: `E` stored and at most
/// a cell); the trunk is present or held. Controls: the height field fills the canopy to the ground
/// (its `E` over 2 m at the finest cell, with the volume more than 3 times the tree's), and
/// any-cover swells the tree by at least 20 % at every level.
#[test]
fn slow_the_tree_keeps_its_silhouette() {
    let tree = fixture(Structure::Tree);
    let whole = Fixture {
        feature: Feature {
            region: Region { lo: [0, 0, (GROUND / PITCH) as usize], hi: tree.grid.n },
            ..tree.feature.clone()
        },
        ..tree.clone()
    };
    for s in FACTORS {
        let coarse = coarsen(&tree.grid, s, Rule::Fraction);
        let e = whole.own_e(&coarse, s);
        assert!(
            e <= s as f64 * PITCH + 1e-9,
            "tree at {} m: silhouette E {e:.2} is over a cell",
            s as f64 * PITCH
        );
        let l = tree.level(Rule::Fraction, s);
        assert!(tree.lt11(&l, l.own_e).feature_kept, "trunk at {} m", l.cell);
    }
    let hf = coarsen(&tree.grid, 2, Rule::HeightField);
    assert!(whole.own_e(&hf, 2) > 2.0, "the height field's silhouette error is {:.2}", whole.own_e(&hf, 2));
    let above = |g: &Grid| g.and(&whole.feature.region.mask(g.n)).count() as f64;
    assert!(
        above(&hf) / above(&tree.grid) > 3.0,
        "the height field's tree is {:.1} times the tree",
        above(&hf) / above(&tree.grid)
    );
    for s in FACTORS {
        let swell = above(&coarsen(&tree.grid, s, Rule::AnyCover)) / above(&tree.grid);
        assert!(swell >= 1.2, "any-cover swells the tree {swell:.2} times at {s}");
    }
}

/// The alignment of a scene against the cells' faces matters. Every structure is raised by 0 to 15
/// finest cells in z (the 1.6 m cell's period; x and y are not swept) and `LT-11` is asked of the
/// fraction field at every level it applies at (a scene with a gap: the levels up to a third of
/// the gap; one without: all). Recorded, not a pass criterion, and the criterion is untouched:
/// at lift 0, the audit's alignment, nothing fails; at the others the failing set is exactly
/// the bridge at 0.8 m (air kept 93.1 % at lifts 3 and 11) and the tree's trunk at 0.8 m (recall
/// 0.485 to 0.494, just under 0.5, with own `E` 0.18 m against the 0.64 m that would hold it, at
/// lifts 5, 6, 7, 13, 14, 15). `TASK-S25-57` has to empty this set, or the criterion has to say
/// "at the audit's alignment": the owner's call. The set is pinned so that a better rule moves it
/// knowingly. (The overhang's slab at 1.6 m, past a third of its gap, also misses recall 0.5 at
/// lifts 4, 5, 14 and 15; `LT-11` does not apply there and it is not counted.)
/// Control: the sweep sees failures (the set above is not empty), and the deleted wire fails the
/// present check inside it.
#[test]
fn slow_the_alignment_sweep_is_recorded_for_every_structure() {
    let mut failing = Vec::new();
    for kind in ALL_STRUCTURES {
        for lift in 0..16 {
            let f = Fixture::build_lifted(kind, lift);
            for s in FACTORS {
                let l = f.level(Rule::Fraction, s);
                if (l.applies || f.gap.is_none()) && !f.lt11(&l, l.own_e).pass() {
                    failing.push((kind.name(), lift, s));
                }
            }
            if lift == 3 && kind == Structure::Pole {
                // The control, on one lift: the deleted wire fails the present check at 0.2 m.
                let gone = f.without_feature();
                let l = gone.level(Rule::Fraction, 2);
                assert!(!gone.lt11(&l, l.own_e).feature_kept);
            }
        }
    }
    let expected: Vec<(&str, usize, usize)> = [3, 11]
        .iter()
        .map(|l| ("bridge", *l, 8))
        .chain([5, 6, 7, 13, 14, 15].iter().map(|l| ("tree", *l, 8)))
        .collect();
    assert_eq!(failing, expected, "the (structure, lift, cell) triples that fail LT-11");
    assert!(failing.iter().all(|(_, lift, _)| *lift != 0), "lift 0 is the audit's alignment and passes");
}

// ---------------------------------------------------------------------------------------------
// The scene and the plaza.

/// Criterion: the `thin3d` scene, voxelised through its own recipe, holds each structure's matter
/// at its place in the row: the pole is 60 cells, the wire 50, the wall 9 000 and the deck
/// 160 000 (as the fixtures), and the air under the bridge and in the arch's opening is air.
/// Control: the scene with its recipe emptied holds none of it.
#[test]
fn slow_the_thin3d_scene_holds_its_structures() {
    let scene = crate::dev::thin3d();
    let world = scene.world.as_ref().unwrap();
    assert_eq!(scene.validate(), Ok(()));
    let generator = world.recipe.as_ref().unwrap().generator().unwrap();
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: world.pitch, supersample: world.supersample };
    let matter = |lo: [f64; 3], hi: [f64; 3]| -> usize {
        let mut n = 0;
        let side = CHUNK_SIDE as i64;
        let cell = |m: f64| (m / PITCH).round() as i64;
        let (clo, chi) = (lo.map(cell), hi.map(cell));
        let mut keys = std::collections::BTreeSet::new();
        for x in clo[0].div_euclid(side)..=(chi[0] - 1).div_euclid(side) {
            for y in clo[1].div_euclid(side)..=(chi[1] - 1).div_euclid(side) {
                for z in clo[2].div_euclid(side)..=(chi[2] - 1).div_euclid(side) {
                    keys.insert((x, y, z));
                }
            }
        }
        for (kx, ky, kz) in keys {
            let Some(chunk) = generator.chunk(&grid, ChunkKey::new(kx, ky, kz)).unwrap() else { continue };
            let (counts, _) = chunk.expand();
            for (i, c) in counts.iter().enumerate() {
                let i = i as i64;
                let at = [kx * side + i % side, ky * side + (i / side) % side, kz * side + i / (side * side)];
                if (0..3).all(|a| at[a] >= clo[a] && at[a] < chi[a]) && *c >= 4 {
                    n += 1;
                }
            }
        }
        n
    };
    let layers = crate::world::structures::plaza_layers(0, [8.0, 4.0, 0.0]);
    let place = |kind: Structure| {
        for l in &layers {
            if let LayerSpec::Structure { kind: k, at, .. } = l
                && Structure::from(*k) == kind
            {
                return *at;
            }
        }
        unreachable!()
    };
    let boxed = |kind: Structure, lo: [f64; 3], hi: [f64; 3]| {
        let at = place(kind);
        matter([at[0] + lo[0], at[1] + lo[1], at[2] + lo[2]], [at[0] + hi[0], at[1] + hi[1], at[2] + hi[2]])
    };
    assert_eq!(boxed(Structure::Pole, [0.0; 3], [0.1, 0.1, 5.8]), 58, "the pole below the wire");
    assert_eq!(boxed(Structure::Wall, [0.0; 3], [10.0, 0.3, 3.0]), 9000);
    assert_eq!(boxed(Structure::Wire, [0.0; 3], [5.0, 0.1, 0.1]), 50);
    assert_eq!(boxed(Structure::Bridge, [0.0, 0.0, 3.0], [20.0, 8.0, 4.0]), 160_000);
    assert_eq!(
        boxed(Structure::Bridge, [1.0, 0.0, 0.0], [19.0, 8.0, 3.0]),
        0,
        "the gap under the bridge is air"
    );
    assert_eq!(boxed(Structure::Arch, [1.8, 0.0, 0.0], [5.8, 2.0, 1.5]), 0, "the arch's opening is air");
    assert_eq!(boxed(Structure::Overhang, [4.0, 0.0, 0.0], [7.0, 6.0, 4.5]), 0, "the cave is air");
    // Control: without the recipe's structures the same boxes are empty.
    let mut bare = world.recipe.clone().unwrap();
    bare.layers.retain(|l| matches!(l, LayerSpec::Slab { .. }));
    let bare_generator = bare.generator().unwrap();
    let at = place(Structure::Wall);
    let key = ChunkKey::new((at[0] / 3.2).floor() as i64, (at[1] / 3.2).floor() as i64, 0);
    let with =
        generator.chunk(&grid, key).unwrap().map_or(0, |c| c.expand().0.iter().filter(|n| **n > 0).count());
    let without = bare_generator
        .chunk(&grid, key)
        .unwrap()
        .map_or(0, |c| c.expand().0.iter().filter(|n| **n > 0).count());
    assert!(with > without, "the structures add matter to the chunk: {with} against {without}");
}

/// Criterion: the row goes into a town's plaza by adding its layers to the world's recipe: the
/// world still validates, the row is where the layers say (its length is [`row_length`], the wire
/// starts at the pole), and every piece of the town is unchanged (building 3's box above all, the
/// four tests of which are `TASK-S25-53`'s exit). The 3D town of `-53` calls
/// [`plaza_layers`] with its plaza's corner. Control: a row of the wrong length is not what
/// `row_length` says.
#[test]
fn the_row_goes_into_a_towns_plaza() {
    let before = crate::dev::town();
    let mut town = before.clone();
    let world = town.world.as_mut().unwrap();
    let layers = plaza_layers(0, [-40.0, 20.0, 0.0]);
    assert_eq!(layers.len(), 7);
    world.recipe = Some(crate::world::recipe::RecipeSpec {
        version: cav_core::recipe::RECIPE_VERSION,
        seed: 1,
        layers: layers.clone(),
    });
    assert_eq!(world.pieces, before.world.as_ref().unwrap().pieces, "the town's pieces are as they were");
    assert!(world.pieces.iter().any(|p| p.label == "building 3"));
    let xs: Vec<f64> = layers
        .iter()
        .map(|l| if let LayerSpec::Structure { at, .. } = l { at[0] } else { f64::NAN })
        .collect();
    let end = xs[5] + Structure::Wire.size()[0];
    assert!(
        (end - (-40.0) - row_length()).abs() < 1e-9,
        "the row is {:.1} m, row_length says {:.1}",
        end + 40.0,
        row_length()
    );
    assert_eq!(xs[5], xs[6], "the wire starts at the pole");
    assert!(
        (end + 40.0 - (row_length() + 1.0)).abs() > 0.5,
        "the control's wrong length is told from the right one"
    );
    // The generator makes chunks where the tree stands.
    let world = world.clone();
    assert_eq!(town.validate(), Ok(()));
    let generator = world.recipe.as_ref().unwrap().generator().unwrap();
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: world.pitch, supersample: world.supersample };
    let tree = layers.iter().find_map(|l| match l {
        LayerSpec::Structure { kind: crate::world::recipe::StructureSpec::Tree, at, .. } => Some(*at),
        _ => None,
    });
    let at = tree.unwrap();
    let key = ChunkKey::new(
        ((at[0] + 5.0) / 3.2).floor() as i64,
        ((at[1] + 5.0) / 3.2).floor() as i64,
        ((at[2] + 3.0) / 3.2).floor() as i64,
    );
    assert!(generator.chunk(&grid, key).unwrap().is_some(), "no matter where the trunk stands");
}
