//! The world's read held to a voxel body, to the closed form of a box, to the infinite floor's
//! null and to its own bound; the world's spec held to its caps (`docs/slices/S4.md` §3). Since
//! S5 every one of them goes through the octree and the walk (`docs/slices/S5.md` W7).

use super::*;
use crate::read::{self, SourceId};
use crate::{BodySpec, SceneSpec, ShapeKind, ShapeSpec};
use cav_core::forward::Reading;
use cav_core::time::Time;
use cav_core::voxel::kernel::prism_potential;
use cav_core::voxel::summary::Summary;
use octree::Octree;
use walk::{Aim, Far, LedgerSource, Rule};

/// Tower `n` of `spec` reading `tree` (the octree of `world`) by the walk at `tolerance` radians
/// with `rule`, no bubble and no cap on the work, at readout 0: the walk into the chunks' trees,
/// the chunks it opened made, and the read.
pub(crate) fn read_tree(
    spec: &SceneSpec,
    world: &World,
    tree: &Octree,
    n: usize,
    base: Vec3,
    tolerance: f64,
    rule: Rule,
) -> TowerRead {
    let readers = read::Readers::new(spec);
    let reader = readers.of(n);
    let aim = aim(spec, n, base, tolerance, rule);
    let mut trees = Vec::new();
    let cut = walk::walk_into(tree, &aim, world, &mut trees, &|| false).unwrap().unwrap();
    read_tower(tree, &trees, reader, &aim, 0.0, tolerance, cut, u64::MAX).unwrap()
}

/// The walk's aim for tower `n` of `spec` at `base`: its height, its flight's radians per kg/m
/// at readout 0, `tolerance`, no bubble and no cap on the work.
pub(crate) fn aim(spec: &SceneSpec, n: usize, base: Vec3, tolerance: f64, rule: Rule) -> Aim {
    let readers = read::Readers::new(spec);
    Aim {
        base,
        height: spec.array.instrument_of(n).tower_height,
        per: radians_per_kg_m(readers.of(n), base, 0.0),
        tolerance,
        bubble: 0.0,
        max_work: u64::MAX,
        max_nodes: walk::MAX_CUT_NODES,
        rule,
    }
}

/// Every leaf of every chunk of `tree` (the octree of `world`), made on [`crate::read::threads`]
/// threads, in chunk order.
pub(crate) fn all_leaves(world: &World, tree: &Octree) -> Vec<Cube> {
    let keys: Vec<ChunkKey> = tree.level(0).map(|id| tree.chunk(id).unwrap()).collect();
    open(world, &keys, &|| false).unwrap().unwrap().into_iter().flat_map(|t| t.cubes).collect()
}

/// `leaves` read with the exact kernel by `reader` at `base`, with the first rule of its
/// quadrature (no audit, so that a read of the same instant by another source differs from it
/// only by what that source is): the reference of the walk's ledger. Read on
/// [`crate::read::threads`] threads, a share of the leaves each, and the readings added in order
/// (linear, so the same as one read of them all but for rounding).
pub(crate) fn leaf_exact(reader: &Reader, base: Vec3, leaves: &[Cube]) -> Reading {
    let threads = crate::read::threads().max(1);
    let per = leaves.len().div_ceil(threads).max(1);
    let parts: Vec<Reading> = std::thread::scope(|scope| {
        let handles: Vec<_> = leaves
            .chunks(per)
            .map(|share| {
                scope.spawn(move || {
                    let far = Far { nodes: Vec::new(), rule: Rule::Multipole }.into();
                    reader.read(base, &WorldSource::new(share.to_vec(), far, Vec::new()), 0.0)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    parts.into_iter().fold(Reading { lower: 0.0, upper: 0.0 }, |a, b| Reading {
        lower: a.lower + b.lower,
        upper: a.upper + b.upper,
    })
}
/// Tower `n` of `spec` at `base` reading `tree` (of `world`) by its walk at `tolerance` with
/// `rule` (into the chunks' trees), with the first rule of its quadrature as [`leaf_exact`] does:
/// the reading, the ledger
/// of each interferometer (read through the same rule) and the cut.
pub(crate) fn walked(
    spec: &SceneSpec,
    world: &World,
    tree: &Octree,
    n: usize,
    base: Vec3,
    tolerance: f64,
    rule: Rule,
) -> (Reading, [f64; 2], walk::Cut) {
    let readers = read::Readers::new(spec);
    let reader = readers.of(n);
    let mut trees = Vec::new();
    let cut = walk::walk_into(tree, &aim(spec, n, base, tolerance, rule), world, &mut trees, &|| false)
        .unwrap()
        .unwrap();
    let mut cubes = Vec::new();
    for (key, run) in &cut.runs {
        let t = &trees[trees.binary_search_by_key(key, |t| t.key).unwrap()];
        cubes.extend_from_slice(&t.cubes[run.start as usize..run.end as usize]);
    }
    let source = WorldSource::new(cubes, walk::far_field(tree, &trees, &cut, rule).into(), Vec::new());
    let reading = reader.read(base, &source, 0.0);
    let ledger = reader.read(base, &LedgerSource { nodes: &source.far.near.nodes, rule }, 0.0);
    (reading, [ledger.lower.abs(), ledger.upper.abs()], cut)
}

/// An open scene of the default five towers, a short timeline, and `world`.
pub(crate) fn scene(world: WorldSpec) -> SceneSpec {
    SceneSpec { room: None, floor: None, duration: 3.0, world: Some(world), ..SceneSpec::room() }
}

fn concrete() -> MaterialSpec {
    MaterialSpec::plain("concrete", 2400.0, "#b4b4aa")
}

pub(crate) fn boxed(lo: [f64; 3], hi: [f64; 3]) -> PieceSpec {
    PieceSpec {
        label: "box".into(),
        material: 0,
        kind: PieceKind::Box {
            centre: [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])],
            size: [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
        },
    }
}

pub(crate) fn world_of(pitch: f64, pieces: Vec<PieceSpec>) -> WorldSpec {
    WorldSpec {
        pitch,
        supersample: 2,
        origin: [0.0; 3],
        materials: vec![concrete()],
        pieces,
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: crate::world::BaseSpec::Patch,
        hills_frame: [0.0; 2],
        recipe: None,
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    }
}

/// Every tower's phases from one source of `spec`: `(lower, upper, gradiometer)` of each tower's
/// first shot.
fn first_shots(spec: &SceneSpec, source: SourceId) -> Vec<[f64; 3]> {
    let (phases, truncated) = first_shots_of_part(spec, source);
    assert!(truncated.is_none());
    phases
}

/// [`first_shots`] of a read that may leave matter out, with its truncation; settled apart from
/// that.
fn first_shots_of_part(spec: &SceneSpec, source: SourceId) -> (Vec<[f64; 3]>, Option<f64>) {
    let shots = read::shots(spec).unwrap();
    let c = read::contribution(spec, source, &shots, &|| false).unwrap();
    assert!(c.settled || c.truncated.is_some(), "{:?}", c.warnings);
    let phases = (0..spec.array.towers.len())
        .map(|d| {
            let at = shots.starts[d];
            [c.lower[at], c.upper[at], c.gradiometer[at]]
        })
        .collect();
    (phases, c.truncated)
}

/// The worst difference of two towers' phases, each relative to the larger of the two values.
fn worst(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| (0..3).map(move |i| (x[i] - y[i]).abs() / x[i].abs().max(y[i].abs())))
        .fold(0.0, f64::max)
}

/// The box of R4 and R5: concrete over four chunks (x and y cross 8 m), on the world's lattice.
const BOX: ([f64; 3], [f64; 3]) = ([6.0, 5.0, 0.25], [10.0, 9.0, 2.25]);

cav_validate::case! {
    test: validation_slow_world_box_reads_as_a_voxel_body,
    name: "world.box_reads_as_a_voxel_body",
    subsystem: "world",
    slice: "S4",
    reference: Exact,
    against: "a box of concrete over four chunks of the world against the same box made a voxel body: the worst relative difference of any channel of any tower",
    unit: Relative,
    tolerance: 1e-12,
    measure: {
        let (lo, hi) = BOX;
        let world = world_of(0.25, vec![boxed(lo, hi)]);
        let spec = scene(world.clone());
        let as_world = first_shots(&spec, SourceId::World);
        // The same matter as a voxel body: its grid is centred on its box, which puts it on the
        // world's lattice; its mass is the box's.
        let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let centre = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
        let mut body = BodySpec::point("box", 2400.0 * size[0] * size[1] * size[2], centre);
        body.shape = Some(ShapeSpec::new(ShapeKind::Cuboid { size }, 0.25, 2));
        let as_body_spec = SceneSpec { world: None, bodies: vec![body], ..spec.clone() };
        let as_body = first_shots(&as_body_spec, SourceId::Body(0));
        assert!(as_world.iter().all(|t| t[2] != 0.0));
        // Control: the world with one of its four chunks left out is far from it.
        let w = World::new(&world);
        let tree = Octree::build(&w, &|| false).unwrap().unwrap();
        assert_eq!(tree.level(0).len(), 4);
        let chunks: Vec<(ChunkKey, Summary, u64)> = tree
            .level(0)
            .filter(|&id| id != 1)
            .map(|id| (tree.chunk(id).unwrap(), *tree.summary(id), tree.node(id).leaves))
            .collect();
        let short_tree = Octree::from_chunks(w.grid, chunks).unwrap();
        let base = Vec3::from_array(spec.array.towers[0].position);
        let short = read_tree(&spec, &w, &short_tree, 0, base, PHASE_TOLERANCE, Rule::Multipole);
        let r = short.audited.reading;
        assert!(worst(&[[r.lower, r.upper, r.lower - r.upper]], &as_world[..1]) > 1e-3);
        cav_validate::Measured::Error(worst(&as_world, &as_body))
    },
}

/// A uniform box as its closed form: `(V(upper) − V(lower))/G` from the prism.
struct Prism {
    density: f64,
    lo: Vec3,
    hi: Vec3,
}

impl Source for Prism {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _: Time) -> [f64; 2] {
        heights.map(|h| {
            let at = |rise: f64| {
                let p = tower + Vec3::new(0.0, 0.0, h + rise);
                prism_potential(self.density, self.lo - p, self.hi - p)
            };
            at(upper) - at(lower)
        })
    }
}

/// The gradiometer of tower `n` of `spec` reading the prism `lo..hi` of concrete.
fn prism_reading(spec: &SceneSpec, n: usize, lo: [f64; 3], hi: [f64; 3]) -> Reading {
    let readers = read::Readers::new(spec);
    let source = Prism { density: 2400.0, lo: Vec3::from_array(lo), hi: Vec3::from_array(hi) };
    readers
        .of(n)
        .read_to(Vec3::from_array(spec.array.towers[n].position), &source, 0.0, PHASE_TOLERANCE)
        .reading
}

cav_validate::case! {
    test: validation_slow_world_box_reads_as_the_prism,
    name: "world.box_reads_as_the_prism",
    subsystem: "world",
    slice: "S4",
    reference: ClosedForm,
    against: "a box of concrete on the world's cells: each tower's gradiometer against the closed form of the prism, the worst relative difference",
    unit: Relative,
    tolerance: 1e-9,
    measure: {
        let (lo, hi) = BOX;
        let spec = scene(world_of(0.25, vec![boxed(lo, hi)]));
        let got = first_shots(&spec, SourceId::World);
        let mut error = 0f64;
        for (n, tower) in got.iter().enumerate() {
            let want = prism_reading(&spec, n, lo, hi);
            error = error.max((tower[2] - (want.lower - want.upper)).abs() / tower[2].abs());
        }
        // Control: the prism a cell longer is not it.
        let want = prism_reading(&spec, 0, lo, [hi[0] + 0.25, hi[1], hi[2]]);
        assert!((got[0][2] - (want.lower - want.upper)).abs() / got[0][2].abs() > 1e-6);
        cav_validate::Measured::Error(error)
    },
}

/// The slab series of R6: a square slab 32 m thick (two cells of 16 m) whose top is 1 m under the bases, of
/// half-widths 160, 320, 640 and 1280 m about the centre tower, read alone. Returns the worst
/// relative difference from the prism's closed form, and each width's gradiometer, radians.
fn slab_series() -> &'static (f64, Vec<f64>) {
    static SERIES: std::sync::OnceLock<(f64, Vec<f64>)> = std::sync::OnceLock::new();
    SERIES.get_or_init(|| slab_readings(&[160.0, 320.0, 640.0, 1280.0], None))
}

/// The slabs of half-widths `halves`, read whole by the walk; or, when `clip` is given, each cut
/// to the square within `clip` metres of the centre (the control: what a read that stopped at a
/// fixed radius read, which S4's did and S5's no longer can, stops converging).
fn slab_readings(halves: &[f64], clip: Option<f64>) -> (f64, Vec<f64>) {
    let towers = SceneSpec::room().array.towers;
    let centre = towers.iter().position(|t| t.position == [0.0, 0.0, 0.0]).expect("a tower at the origin");
    let mut against_prism = 0f64;
    let mut readings = Vec::new();
    for &half in halves {
        let cut = clip.map_or(half, |c| c.min(half));
        let (lo, hi) = ([-cut, -cut, -33.0], [cut, cut, -1.0]);
        let mut world = world_of(16.0, vec![boxed(lo, hi)]);
        world.origin = [0.0, 0.0, -1.0];
        let mut spec = scene(world);
        spec.array.towers = vec![towers[centre].clone()];
        let got = first_shots(&spec, SourceId::World)[0][2];
        let want = prism_reading(&spec, 0, lo, hi);
        against_prism = against_prism.max((got - (want.lower - want.upper)).abs() / got.abs());
        readings.push(got);
    }
    (against_prism, readings)
}

/// The worst of the slab series' successive ratios, as its relative distance from 2.
fn worst_ratio(readings: &[f64]) -> f64 {
    readings.windows(2).map(|w| (w[0] / w[1] / 2.0 - 1.0).abs()).fold(0.0, f64::max)
}

cav_validate::case! {
    test: validation_slow_world_slab_equals_the_prism,
    name: "world.slab_equals_the_prism",
    subsystem: "world",
    slice: "S4",
    reference: ClosedForm,
    against: "a square slab of the world, 320 m to 2560 m across and 32 m thick, read at the centre tower: its gradiometer against the prism's closed form, the worst relative difference",
    unit: Relative,
    tolerance: 1e-9,
    measure: cav_validate::Measured::Error(slab_series().0),
}

cav_validate::case! {
    test: validation_slow_world_slab_converges_to_the_null,
    name: "world.slab_converges_to_the_null",
    subsystem: "world",
    slice: "S4",
    reference: ClosedForm,
    against: "the same slab: its gradiometer halves as its width doubles (a finite floor's edge term falls as 1/L, to the infinite floor's null); the worst ratio's relative distance from 2",
    unit: Relative,
    tolerance: 0.05,
    measure: {
        let readings = &slab_series().1;
        assert!(readings.windows(2).all(|w| w[1].abs() < w[0].abs()), "{readings:?}");
        // Control: the two widest slabs read only within 320 m stop converging (both read the
        // same matter), so their ratio is far from 2.
        let (_, stopped) = slab_readings(&[640.0, 1280.0], Some(320.0));
        assert!(worst_ratio(&stopped) > 0.05, "{stopped:?}");
        cav_validate::Measured::Error(worst_ratio(readings))
    },
}

/// The q = a/R R7 is measured at: from near (0.45) to far (0.002), where far chunks are read.
const MOMENT_QS: [f64; 10] = [0.45, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001];

/// R7's measurement over every q of [`MOMENT_QS`]: the worst error over the bound, and the
/// loosest bound over the error (where the error is above rounding).
fn moments_against_bound() -> &'static (f64, f64) {
    static FOUND: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    FOUND.get_or_init(|| {
        // One chunk of hilly terrain and a house (two materials), read through its moments against
        // its leaves, from near to far, on the centre tower.
        let mut world = world_of(0.25, Vec::new());
        world.materials.push(MaterialSpec::plain("brick", 1900.0, "#a0503c"));
        world.pieces = vec![
            PieceSpec {
                label: "house".into(),
                material: 1,
                kind: PieceKind::Box { centre: [3.0, 4.0, 2.0], size: [2.5, 3.0, 3.5] },
            },
            PieceSpec {
                label: "hill".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [0.0, 0.0],
                    hi: [8.0, 8.0],
                    bottom: 0.0,
                    level: 1.5,
                    relief: 1.0,
                    wavelength: 6.0,
                    seed: 4,
                },
            },
        ];
        let spec = scene(world.clone());
        let w = World::new(&world);
        let key = ChunkKey::new(0, 0, 0);
        let chunk = w.chunk(key).unwrap().unwrap();
        assert_eq!(chunk.palette, [0, 1]);
        // S4's chunk through its moments about its centre of mass (`s4`), as S4 measured it; the
        // walk's summaries about each chunk's centre are measured in `r7_looseness_by_q`.
        let multipole = s4::Multipole::of(&chunk, &w.grid, &w.densities);
        let leaves = WorldSource::new(
            chunk.cubes(&w.grid, &w.densities),
            Far { nodes: Vec::new(), rule: Rule::Multipole }.into(),
            Vec::new(),
        );
        let readers = read::Readers::new(&spec);
        let reader = readers.of(0);
        let (mut worst_over, mut loosest) = (0f64, 0f64);
        // The (q, arm) pairs whose error is at rounding, so not in the looseness: named, not counted.
        let mut under_rounding: Vec<(f64, &str)> = Vec::new();
        for q in MOMENT_QS {
            // The tower placed so that the chunk's centre is a/q from its atoms' path, to the side.
            let distance = multipole.radius / q;
            let c = multipole.moments.centre;
            let base = Vec3::new(c.x + distance, c.y, 0.0);
            let exact = reader.read_to(base, &leaves, 0.0, 1e-14).reading;
            let read_as = |m: s4::Multipole| reader.read_to(base, &s4::Moments4(vec![m]), 0.0, 1e-14).reading;
            let approx = read_as(multipole);
            let bound = reader.read(base, &s4::Bound4(&[multipole]), 0.0);
            for (arm, e, a, b) in [
                ("lower", exact.lower, approx.lower, bound.lower),
                ("upper", exact.upper, approx.upper, bound.upper),
            ] {
                let error = (e - a).abs();
                worst_over = worst_over.max(error / b.abs());
                if error > 1e-13 * e.abs() {
                    loosest = loosest.max(b.abs() / error);
                } else {
                    under_rounding.push((q, arm));
                }
            }
            // Controls, each a fault of the expansion that the bound must not cover where it is
            // used: the quadrupole left out (from q = 0.1 in), the octupole's sign wrong (from
            // 0.05) and the octupole left out (from 0.02). Nearer, the bound (Σ m s^l with
            // |P_l| ≤ 1, a hundred times this chunk's true remainder) is above an octupole-sized
            // fault: S4.md §7.6.
            let mut no_quadrupole = multipole;
            no_quadrupole.moments.second = [0.0; 6];
            let mut flipped = multipole;
            flipped.moments.third = multipole.moments.third.map(|t| -t);
            let mut no_octupole = multipole;
            no_octupole.moments.third = [0.0; 10];
            for (name, broken, from) in [
                ("quadrupole left out", no_quadrupole, 0.1),
                ("octupole flipped", flipped, 0.05),
                ("octupole left out", no_octupole, 0.02),
            ] {
                if q <= from {
                    let cut = read_as(broken);
                    let over = (exact.lower - cut.lower).abs().max((exact.upper - cut.upper).abs());
                    assert!(over > bound.lower.abs().max(bound.upper.abs()), "{name} at q = {q}");
                }
            }
        }
        // Every q tried is in the looseness (S4's second review, minor 2): none is at rounding.
        assert!(under_rounding.is_empty(), "at rounding, so not measured: {under_rounding:?}");
        (worst_over, loosest)
    })
}

cav_validate::case! {
    test: validation_slow_world_moments_within_their_bound,
    name: "world.moments_within_their_bound",
    subsystem: "world",
    slice: "S4",
    reference: Exact,
    against: "a chunk of terrain and a house (two materials) read through its moments to the octupole, against its leaves: the worst error over the stated bound, q = a/R from 0.45 to 0.001 (controls: the quadrupole left out breaks the bound from q = 0.1 in, the octupole flipped from 0.05, the octupole left out from 0.02)",
    unit: Relative,
    tolerance: 1.0,
    measure: cav_validate::Measured::Error(moments_against_bound().0),
}

cav_validate::case! {
    test: validation_slow_world_moments_bound_is_not_vacuous,
    name: "world.moments_bound_is_not_vacuous",
    subsystem: "world",
    slice: "S4",
    reference: Exact,
    against: "the same: the bound over the error, the loosest over every q tried (0.45 to 0.001) where the error is above rounding",
    unit: Relative,
    tolerance: 1000.0,
    measure: cav_validate::Measured::Error(moments_against_bound().1),
}

/// `P_l(x)` and `P_l'(x)` by the three-term recurrence.
fn legendre(l: u32, x: f64) -> (f64, f64) {
    let (mut p0, mut p1) = (1.0, x);
    if l == 0 {
        return (1.0, 0.0);
    }
    for n in 1..l {
        let n = f64::from(n);
        (p0, p1) = (p1, ((2.0 * n + 1.0) * x * p1 - n * p0) / (n + 1.0));
    }
    // (1 − x²) P_l' = l (P_{l−1} − x P_l).
    let derivative =
        if (1.0 - x * x).abs() < 1e-300 { 0.0 } else { f64::from(l) * (p0 - x * p1) / (1.0 - x * x) };
    (p1, derivative)
}

mod frame;
mod recipe;
mod s4;

#[test]
fn the_legendre_gradient_bound_holds() {
    // `Summary::bound` (and S4's `s4::Multipole::bound`) takes `|∇(P_l(cos γ)/R^{l+1})| ≤ (l+1)/R^{l+2}`: its square over
    // `1/R^{2l+4}` is `(l+1)² P_l² + (1 − x²) P_l'²`. Held on a fine grid of x for l = 4 to 40;
    // it is reached on the axis.
    for l in 4..=40u32 {
        let lf = f64::from(l);
        let mut most = 0f64;
        for i in 0..=20_000 {
            let x = -1.0 + 2.0 * f64::from(i) / 20_000.0;
            let (p, dp) = legendre(l, x);
            most = most.max(((lf + 1.0).powi(2) * p * p + (1.0 - x * x) * dp * dp).sqrt());
        }
        assert!(most <= (lf + 1.0) * (1.0 + 1e-12), "l = {l}: {most}");
        assert!(most >= (lf + 1.0) * (1.0 - 1e-12), "l = {l}: {most}");
        // Control: the factor without its tangential part (√l(l+1)) is below the gradient.
        assert!(most > (lf * (lf + 1.0)).sqrt() * 1.01, "l = {l}");
    }
    // The recurrence itself: P_4(x) = (35x⁴ − 30x² + 3)/8.
    let x = 0.3f64;
    assert!((legendre(4, x).0 - (35.0 * x.powi(4) - 30.0 * x * x + 3.0) / 8.0).abs() < 1e-15);
    assert!((legendre(4, x).1 - (140.0 * x.powi(3) - 60.0 * x) / 8.0).abs() < 1e-14);
}

#[test]
fn a_leafs_fourth_moment_is_exact() {
    // `Summary::add_cube` takes a uniform cube's `∫ s⁴ dm = m (d⁴ + 5d²h²/6 + 19h⁴/240)`:
    // held to a midpoint sum over the cube, for an offset off every axis.
    let (d, h) = (Vec3::new(0.7, -0.4, 1.1), 0.9);
    let n = 120;
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let at = |c: u32| ((f64::from(c) + 0.5) / f64::from(n) - 0.5) * h;
                let s = d + Vec3::new(at(i), at(j), at(k));
                sum += s.dot(s).powi(2);
            }
        }
    }
    let numeric = sum / f64::from(n).powi(3);
    let (d2, h2) = (d.dot(d), h * h);
    let closed = d2 * d2 + 5.0 * d2 * h2 / 6.0 + 19.0 * h2 * h2 / 240.0;
    assert!((numeric - closed).abs() < 1e-4 * closed, "{numeric} {closed}");
    // Control: the farthest point's s⁴ (the old bound) is well above it.
    assert!((d2.sqrt() + 0.5 * h * 3f64.sqrt()).powi(4) > 1.5 * closed);
}

#[test]
fn the_world_is_a_source_like_any_other() {
    let mut spec = scene(world_of(0.5, vec![boxed([4.0, 4.0, 0.0], [6.0, 6.0, 2.0])]));
    spec.bodies.push(BodySpec::point("mass", 50.0, [-3.0, 2.0, 1.0]));
    spec.floor = Some(crate::FloorSpec {
        friction: None,
        restitution: None,
        height: -1.0,
        kind: crate::FloorKind::Slab { thickness: 0.5 },
        density: 2400.0,
        gradient: None,
    });
    // Floor, world, then bodies: the order contributions are summed in.
    assert_eq!(read::sources(&spec), [SourceId::Floor, SourceId::World, SourceId::Body(0)]);
    let shots = read::shots(&spec).unwrap();
    let c = read::contribution(&spec, SourceId::World, &shots, &|| false).unwrap();
    // Static: every shot a tower takes reads the same; and the estimate is said per tower.
    for d in 0..spec.array.towers.len() {
        let at = shots.starts[d];
        let n = shots.count(d);
        assert!(n > 1 && (at..at + n).all(|k| c.gradiometer[k] == c.gradiometer[at]));
    }
    assert!(c.estimates.iter().all(|e| e.is_finite()));
    // Superposition (R8): the reading under a playhead is floor + world + body, each read alone,
    // to 1e-15 of the largest (to the bit, as the sum is in the same order).
    let shot = read::Shots::together(&spec, vec![1.0]);
    let parts: Vec<read::Contribution> = read::sources(&spec)
        .into_iter()
        .map(|s| read::contribution(&spec, s, &shot, &|| false).unwrap())
        .collect();
    let together = read::reading(&spec, 1.0, &|| false).unwrap();
    let sum_of = |parts: &[&read::Contribution]| -> Vec<f64> {
        (0..spec.array.towers.len()).map(|t| parts.iter().fold(0.0, |s, p| s + p.gradiometer[t])).collect()
    };
    let scale = together.towers.iter().fold(0.0f64, |m, p| m.max(p.gradiometer.abs()));
    let off = |sum: &[f64]| {
        together.towers.iter().zip(sum).fold(0.0f64, |m, (p, s)| m.max((p.gradiometer - s).abs())) / scale
    };
    assert!(off(&sum_of(&parts.iter().collect::<Vec<_>>())) <= 1e-15);
    // Control: the world left out of the sum is not the reading.
    assert!(off(&sum_of(&[&parts[0], &parts[2]])) > 1e-6);
    // A world of nothing reads nothing; and a scene without a world has no such source.
    let empty = scene(world_of(0.5, Vec::new()));
    let none = read::contribution(&empty, SourceId::World, &read::shots(&empty).unwrap(), &|| false).unwrap();
    assert!(none.gradiometer.iter().all(|v| *v == 0.0));
    assert!(!read::sources(&SceneSpec::room()).contains(&SourceId::World));
    // Control: the box moved a metre reads otherwise.
    let mut moved = spec.clone();
    moved.world = Some(world_of(0.5, vec![boxed([5.0, 4.0, 0.0], [7.0, 6.0, 2.0])]));
    let other = read::contribution(&moved, SourceId::World, &shots, &|| false).unwrap();
    assert_ne!(other.gradiometer, c.gradiometer);
}

#[test]
fn the_world_is_bounded_in_the_spec() {
    let good = scene(world_of(0.5, vec![boxed([1.0, 1.0, 0.0], [2.0, 2.0, 1.0])]));
    assert_eq!(good.validate(), Ok(()));
    type Break = Box<dyn Fn(&mut WorldSpec)>;
    let cases: Vec<(&str, Break)> = vec![
        ("world.pitch", Box::new(|w| w.pitch = 1e-4)),
        ("world.pitch", Box::new(|w| w.pitch = f64::NAN)),
        ("world.supersample", Box::new(|w| w.supersample = 7)),
        ("world.materials", Box::new(|w| w.materials.clear())),
        ("world.materials", Box::new(|w| w.materials = vec![concrete(); 256])),
        ("world.materials[0].density", Box::new(|w| w.materials[0].density = -1.0)),
        ("world.pieces", Box::new(|w| w.pieces = vec![w.pieces[0].clone(); MAX_PIECES + 1])),
        ("world.pieces[0].material", Box::new(|w| w.pieces[0].material = 1)),
        (
            "world.pieces[0].kind.Box.size[1]",
            Box::new(|w| w.pieces[0].kind = PieceKind::Box { centre: [0.0; 3], size: [1.0, 0.0, 1.0] }),
        ),
        (
            "world.pieces[0].kind.Terrain",
            Box::new(|w| {
                w.pieces[0].kind = PieceKind::Terrain {
                    lo: [1.0, 0.0],
                    hi: [0.0, 1.0],
                    bottom: -1.0,
                    level: 0.0,
                    relief: 0.1,
                    wavelength: 1.0,
                    seed: 0,
                }
            }),
        ),
        (
            "world.pieces[0].kind.Terrain.bottom",
            Box::new(|w| {
                w.pieces[0].kind = PieceKind::Terrain {
                    lo: [0.0, 0.0],
                    hi: [1.0, 1.0],
                    bottom: -0.05,
                    level: 0.0,
                    relief: 0.1,
                    wavelength: 1.0,
                    seed: 0,
                }
            }),
        ),
        ("world.read.radius", Box::new(|w| w.read.radius = 2e4)),
        ("world.read.tolerance", Box::new(|w| w.read.tolerance = -1.0)),
        ("world.lod.error_px", Box::new(|w| w.lod.error_px = 0.1)),
        ("world.stream.tower_radius", Box::new(|w| w.stream.tower_radius = 1e4)),
        ("world.origin", Box::new(|w| w.origin = [2e6, 0.0, 0.0])),
    ];
    for (path, break_it) in cases {
        let mut spec = good.clone();
        break_it(spec.world.as_mut().unwrap());
        let why = spec.validate().unwrap_err().0;
        assert!(why.starts_with(path), "{path}: {why}");
    }
    // A world survives RON and JSON, and a scene without one writes no `world` at all.
    assert_eq!(SceneSpec::from_ron(&good.to_ron()).unwrap(), good);
    assert!(!SceneSpec::room().to_ron().contains("world"));
}

#[test]
fn the_world_read_is_bounded() {
    // A plate at the finest pitch has more chunks than the octree takes: the read is refused, in
    // words that name the cap, reads nothing, and says so (`truncated` 0: nothing of the world).
    let world = world_of(0.001, vec![boxed([-10.0, -10.0, -1.002], [10.0, 10.0, -1.0])]);
    let spec = scene(world);
    let shots = read::shots(&spec).unwrap();
    let c = read::contribution(&spec, SourceId::World, &shots, &|| false).unwrap();
    let said = c.warnings.iter().find(|w| w.text.starts_with("the world is not read")).expect("said");
    assert!(said.text.contains(&octree::MAX_READ_CHUNKS_WHOLE.to_string()), "{said}");
    assert!(!c.settled && c.world.is_none());
    assert_eq!(c.truncated, Some(0.0), "a refused read read nothing of the world");
    assert!(c.gradiometer.iter().all(|v| *v == 0.0));
    // Control: a small world is read whole and settled, with its ledger, and nothing is said.
    let world = world_of(0.5, vec![boxed([1.0, 1.0, 0.0], [3.0, 3.0, 1.0])]);
    let spec = scene(world.clone());
    let c = read::contribution(&spec, SourceId::World, &shots, &|| false).unwrap();
    assert!(c.settled && c.truncated.is_none() && c.warnings.is_empty(), "{:?}", c.warnings);
    let ledger = c.world.expect("a world read has a ledger");
    assert_eq!(ledger.towers.len(), spec.array.towers.len());
    assert!(ledger.settled() && ledger.worst() <= ledger.tolerance);
    // The kernel's work: a read past its share is refused, with the numbers.
    let w = World::new(&world);
    let tree = Octree::build(&w, &|| false).unwrap().unwrap();
    let readers = read::Readers::new(&spec);
    let probe = aim(&spec, 0, Vec3::ZERO, 0.0, Rule::Multipole);
    let cut = walk::walk(&tree, &probe);
    let opened = open(&w, &cut.opened, &|| false).unwrap().unwrap();
    let why = read_tower(&tree, &opened, readers.of(0), &probe, 0.0, 0.0, cut, 1000).err().unwrap();
    assert!(why.contains("more than the 1000"), "{why}");
}
#[test]
#[ignore = "a diagnostic for docs/slices/S5.md §7.3: R7's looseness by q, about the chunk's centre and its centre of mass"]
fn r7_looseness_by_q() {
    let mut world = world_of(0.25, Vec::new());
    world.materials.push(MaterialSpec::plain("brick", 1900.0, "#a0503c"));
    world.pieces = vec![
        PieceSpec {
            label: "house".into(),
            material: 1,
            kind: PieceKind::Box { centre: [3.0, 4.0, 2.0], size: [2.5, 3.0, 3.5] },
        },
        PieceSpec {
            label: "hill".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [0.0, 0.0],
                hi: [8.0, 8.0],
                bottom: 0.0,
                level: 1.5,
                relief: 1.0,
                wavelength: 6.0,
                seed: 4,
            },
        },
    ];
    let spec = scene(world.clone());
    let w = World::new(&world);
    let key = ChunkKey::new(0, 0, 0);
    let cubes = w.chunk(key).unwrap().unwrap().cubes(&w.grid, &w.densities);
    let centre = w.grid.chunk_box(key).centre();
    let mass: f64 = cubes.iter().map(|c| c.1).sum();
    let com = cubes.iter().fold(Vec3::ZERO, |s, c| s + c.0 * c.1) * (1.0 / mass);
    let about = |c: Vec3| Summary::of_cubes(c, cubes.iter().copied());
    let mut exact = about(centre);
    exact.absolute = cav_core::voxel::summary::cubes_absolute(centre, cubes.iter().copied());
    let readers = read::Readers::new(&spec);
    let reader = readers.of(0);
    let leaves =
        WorldSource::new(cubes.clone(), Far { nodes: Vec::new(), rule: Rule::Multipole }.into(), Vec::new());
    println!("centre {centre:?}, centre of mass {com:?}");
    // The signed error of each interferometer about the centre, finely in q around 0.05.
    for k in 0..=24 {
        let q = 0.03 + 0.002 * f64::from(k);
        let s = about(centre);
        let base = Vec3::new(centre.x + s.reach / q, centre.y, 0.0);
        let truth = reader.read_to(base, &leaves, 0.0, 1e-14).reading;
        let far =
            WorldSource::new(Vec::new(), Far { nodes: vec![s], rule: Rule::Multipole }.into(), Vec::new());
        let got = reader.read_to(base, &far, 0.0, 1e-14).reading;
        let bound = reader.read(base, &LedgerSource { nodes: &[s], rule: Rule::Multipole }, 0.0);
        println!(
            "  fine q {q:.3}: signed error {:+.3e} {:+.3e}, bound/error {:.0} {:.0}",
            got.lower - truth.lower,
            got.upper - truth.upper,
            bound.lower / (got.lower - truth.lower).abs(),
            bound.upper / (got.upper - truth.upper).abs()
        );
    }
    for (name, s) in [("centre", about(centre)), ("mass", about(com)), ("centre, exact A", exact)] {
        println!("{name}: reach {:.3}", s.reach);
        for q in MOMENT_QS {
            // As R7: the base a/q from the expansion centre, to the side; a from the centre's own
            // summary, so the three are at the same bases.
            let distance = about(centre).reach / q;
            let base = Vec3::new(centre.x + distance, centre.y, 0.0);
            let truth = reader.read_to(base, &leaves, 0.0, 1e-14).reading;
            let far = WorldSource::new(
                Vec::new(),
                Far { nodes: vec![s], rule: Rule::Multipole }.into(),
                Vec::new(),
            );
            let got = reader.read_to(base, &far, 0.0, 1e-14).reading;
            let bound = reader.read(base, &LedgerSource { nodes: &[s], rule: Rule::Multipole }, 0.0);
            let (el, eu) = ((truth.lower - got.lower).abs(), (truth.upper - got.upper).abs());
            println!(
                "  q {q:.3}: error {el:.2e} {eu:.2e}, bound {:.2e} {:.2e}, bound/error {:.0} {:.0}, error/phase {:.1e}",
                bound.lower,
                bound.upper,
                bound.lower / el,
                bound.upper / eu,
                el / truth.lower.abs()
            );
        }
    }
}

/// E3b (TASK-S25-07): the leaves of the terrain world read at their budgeted series orders
/// ([`budgeted_orders`]) against the same leaves each the kernel's own way, at three tower bases
/// and three budgets: the worst error over the bound the orders report, each interferometer.
/// Returns `(worst error / bound, worst bound / budget, the share of leaves on a budgeted order)`;
/// with `below` each budgeted order is taken one order lower than its bound asked (the control).
fn series_within_its_ledger(below: bool) -> (f64, f64, f64) {
    let world_spec = walk::tests::terrain_world();
    let spec = scene(world_spec.clone());
    let world = World::new(&world_spec);
    let tree = Octree::build(&world, &|| false).unwrap().unwrap();
    let keys: Vec<ChunkKey> = tree.level(0).filter_map(|id| tree.chunk(id)).collect();
    let made = open(&world, &keys, &|| false).unwrap().unwrap();
    let cubes: Vec<Cube> = made.iter().flat_map(|t| t.cubes.iter().copied()).collect();
    let readers = read::Readers::new(&spec);
    let reader = readers.of(0);
    let (mut worst, mut used, mut budgeted, mut all) = (0f64, 0f64, 0usize, 0usize);
    for base in [Vec3::new(0.0, 0.0, 12.0), Vec3::new(30.0, -20.0, 2.0), Vec3::new(-60.0, 40.0, 1.0)] {
        for budget in [1e-2, 1e-4, 1e-6] {
            let aim = aim(&spec, 0, base, budget, Rule::Multipole);
            let (mut orders, bound) = budgeted_orders(&cubes, &aim, budget);
            assert!(bound <= budget * (1.0 + 1e-12), "the orders' bound {bound} within {budget}");
            if below {
                for o in &mut orders {
                    if *o != EXACT_ORDER {
                        *o = o.saturating_sub(2).max(if *o > 4 { 4 } else { 0 });
                    }
                }
            }
            budgeted += orders.iter().filter(|o| **o != EXACT_ORDER).count();
            all += cubes.len();
            let far = || Far { nodes: Vec::new(), rule: Rule::Multipole }.into();
            let exact = reader.read(base, &WorldSource::new(cubes.clone(), far(), Vec::new()), 0.0);
            let got = reader.read(base, &WorldSource::new(cubes.clone(), far(), orders), 0.0);
            for (e, g) in [(exact.lower, got.lower), (exact.upper, got.upper)] {
                worst = worst.max((g - e).abs() / (bound + 1e-13 * e.abs()));
            }
            used = used.max(bound / budget);
        }
    }
    (worst, used, budgeted as f64 / all as f64)
}

cav_validate::case! {
    test: validation_the_series_order_is_within_its_ledger,
    name: "world.series_order_within_its_ledger",
    subsystem: "world",
    slice: "S25",
    reference: Exact,
    against: "the terrain world's leaves at their budgeted series orders against the same leaves each by the kernel's own order (to the rounding of one f64), at three tower bases and budgets of 1e-2, 1e-4 and 1e-6 rad: the worst error over the bound the orders report, each interferometer (control: each order one lower)",
    unit: Relative,
    tolerance: 1.0,
    measure: cav_validate::Measured::Error(series_within_its_ledger(false).0),
}

#[test]
fn the_series_order_from_the_budget_needs_its_order() {
    let (worst, used, share) = series_within_its_ledger(false);
    println!(
        "budgeted: worst error {worst:.3e} of the bound, the bound {used:.3e} of the budget, {share:.3} of the leaves budgeted"
    );
    assert!(worst <= 1.0 && share > 0.5, "{worst} {share}");
    let (control, _, _) = series_within_its_ledger(true);
    println!("control (each order one lower): {control:.3e} of the bound");
    assert!(control > 1.0, "the control (one order lower) breaks the bound: {control}");
}

/// E3c (TASK-S25-06): every near leaf of the terrain world (one [`budgeted_orders`] leaves to
/// the kernel) read as [`split_near`]'s pieces against the same leaf the kernel's own way, at
/// five pairs of points along the atoms' path, at three tower bases and budgets of 1e-2, 1e-4
/// and 1e-6 rad. Returns `(worst error over the leaf's bound, worst bound over the budget, the
/// share of near leaves split, near leaves)`. The error is allowed the kernel's own rounding
/// beside the bound: `1e-12` of the difference's scale `|m| min(|gap|/ρ², 1/ρ)`, `ρ` the nearer
/// point's distance or the side if larger ([`cav_core::voxel::kernel::DIFFERENCE_EPSILON`]'s
/// scale). With `below` each piece on a series is read by its monopole alone (the control: the
/// series bound is loose, about `3^{L/2}` at order `L`, so one order lower stays within it).
fn split_within_its_budget(below: bool) -> (f64, f64, f64, usize) {
    let world_spec = walk::tests::terrain_world();
    let spec = scene(world_spec.clone());
    let world = World::new(&world_spec);
    let tree = Octree::build(&world, &|| false).unwrap().unwrap();
    let cubes = all_leaves(&world, &tree);
    let (mut worst, mut used, mut split, mut near) = (0f64, 0f64, 0usize, 0usize);
    for base in [Vec3::new(0.0, 0.0, 12.0), Vec3::new(30.0, -20.0, 2.0), Vec3::new(-60.0, 40.0, 1.0)] {
        for budget in [1e-2, 1e-4, 1e-6] {
            let aim = aim(&spec, 0, base, budget, Rule::Multipole);
            let (orders, _) = budgeted_orders(&cubes, &aim, budget);
            let found = split_near(&cubes, &orders, &aim, budget, MAX_BUDGET_SPLIT);
            assert!(found.bound <= budget, "the split's bound {} within {budget}", found.bound);
            used = used.max(found.bound / budget);
            let h = aim.height;
            let pairs = [(0.0, 0.1 * h), (0.0, h), (0.3 * h, 0.4 * h), (0.5 * h, 0.9 * h), (0.95 * h, h)];
            for (i, &leaf) in cubes.iter().enumerate() {
                if orders.get(i).is_some_and(|&o| o != EXACT_ORDER) {
                    continue;
                }
                near += 1;
                let mut pieces = Vec::new();
                near_pieces(leaf, found.epsilon, &aim, MAX_BUDGET_SPLIT, &mut |c, o, b| {
                    pieces.push((c, o, b))
                });
                if pieces.len() > 1 {
                    split += 1;
                }
                let bound: f64 = pieces.iter().map(|p| p.2).sum();
                let (cs, mut os): (Vec<Cube>, Vec<u8>) = pieces.iter().map(|p| (p.0, p.1)).unzip();
                if below {
                    for o in &mut os {
                        if *o != EXACT_ORDER {
                            *o = 0;
                        }
                    }
                }
                for (lower, upper) in pairs {
                    let exact = leaves_at(&[leaf], &[], base, 0.0, lower, upper);
                    let got = leaves_at(&cs, &os, base, 0.0, lower, upper);
                    let (c, mass, side) = leaf;
                    let rho = to_segment(c, base + Vec3::new(0.0, 0.0, lower), upper - lower).max(side);
                    let scale = mass.abs() * ((upper - lower) / (rho * rho)).min(1.0 / rho);
                    worst = worst.max((got - exact).abs() / (bound + 1e-12 * scale));
                }
            }
        }
    }
    (worst, used, split as f64 / near.max(1) as f64, near)
}

cav_validate::case! {
    test: validation_the_split_is_within_its_budget,
    name: "world.near_split_within_its_budget",
    subsystem: "world",
    slice: "S25",
    reference: Exact,
    against: "every near leaf of the terrain world read as its budgeted split's pieces against the same leaf by the kernel's own split (to the rounding of one f64), at five point pairs on the atoms' path, three tower bases and budgets of 1e-2, 1e-4 and 1e-6 rad: the worst error over the leaf's bound (control: each piece by its monopole alone)",
    unit: Relative,
    tolerance: 1.0,
    measure: cav_validate::Measured::Error(split_within_its_budget(false).0),
}

#[test]
fn the_split_stops_within_its_budget() {
    let (worst, used, share, near) = split_within_its_budget(false);
    println!(
        "split: worst error {worst:.3e} of the leaf's bound, the bound {used:.3e} of the budget, {share:.3} of {near} near leaves split"
    );
    // Not vacuous: a quarter of the near leaves at least are split (measured 30 of 61).
    assert!(worst <= 1.0 && used <= 1.0 && share >= 0.25, "{worst} {used} {share}");
    let (control, _, _, _) = split_within_its_budget(true);
    println!("control (each piece by its monopole alone): {control:.3e} of the bound");
    assert!(control > 1.0, "the control (the monopole alone) breaks the bound: {control}");
}

/// TASK-S25-06's measurement (`docs/slices/S25.md` §7.24): town's tower 1 at 1e-2, 1e-4 and
/// 1e-6 rad, as the forward model reads it: the near leaves (those [`budgeted_orders`] leaves to
/// the kernel), by their distance from the path in sides, and the time a near leaf costs at five
/// point pairs read the kernel's own way and split by [`split_near`] to each depth 0 to 4, with
/// the pieces and the bound at each; then the read's time and ledger. Release, ignored.
#[test]
#[ignore = "a measurement (release, about a minute)"]
fn near_leaves_measured() {
    // One leaf of side 1 m beside a 10 m path, its centre level with the path's middle, `d`
    // sides from it, and the read's ε as the town's three tolerances found it (below): the time
    // a point pair (the arms 1 m apart, about the leaf's level) the kernel's own way and split.
    let path = Aim {
        base: Vec3::ZERO,
        height: 10.0,
        per: 1.0,
        ..aim(&scene(walk::tests::terrain_world()), 0, Vec3::ZERO, 1.0, Rule::Multipole)
    };
    for d in [1.0, 1.5, 2.0, 3.0, 5.0] {
        let leaf: Cube = (Vec3::new(d, 0.0, 5.0), 1.0, 1.0);
        let pair = |cs: &[Cube], os: &[u8]| {
            let start = std::time::Instant::now();
            let mut sum = 0.0;
            for k in 0..2000 {
                let z = 4.0 + 1e-3 * f64::from(k % 1000);
                sum += leaves_at(cs, os, Vec3::ZERO, 0.0, z, z + 1.0);
            }
            (start.elapsed().as_secs_f64() / 2000.0, sum)
        };
        let (own, exact) = pair(&[leaf], &[]);
        let mut line = format!("leaf {d} sides from the path: own {:.2} us;", 1e6 * own);
        for epsilon in [3e-7, 2e-9, 1e-11] {
            for depth in 0..=4 {
                let mut pieces = Vec::new();
                near_pieces(leaf, epsilon, &path, depth, &mut |c, o, b| pieces.push((c, o, b)));
                let (cs, os): (Vec<Cube>, Vec<u8>) = pieces.iter().map(|p| (p.0, p.1)).unzip();
                let (t, got) = pair(&cs, &os);
                line += &format!(
                    " eps {epsilon:.0e} depth {depth}: {:.2} us, {} pieces, error {:.1e};",
                    1e6 * t,
                    pieces.len(),
                    ((got - exact) / exact).abs()
                );
            }
        }
        println!("{line}");
    }
    let spec = crate::dev::town();
    let world_spec = spec.world.as_ref().unwrap();
    let world = World::new(world_spec);
    let tree = Octree::build(&world, &|| false).unwrap().unwrap();
    let readers = read::Readers::new(&spec);
    let share = work_share(&spec);
    let base = Vec3::from_array(spec.array.towers[0].position);
    for tolerance in [1e-2, 1e-4, 1e-6] {
        let mut aim = aim(&spec, 0, base, (1.0 - local::LOCAL_SHARE) * tolerance, Rule::Multipole);
        aim.bubble = world_spec.read.radius;
        aim.max_work = max_work(readers.of(0), share);
        let mut trees = Vec::new();
        let cut = walk::walk_into(&tree, &aim, &world, &mut trees, &|| false).unwrap().unwrap();
        let cubes = cut_cubes(&trees, &cut).unwrap();
        let start = std::time::Instant::now();
        let read = read_tower(&tree, &trees, readers.of(0), &aim, 0.0, tolerance, cut, share).unwrap();
        let wall = start.elapsed().as_secs_f64();
        let ledger = read.ledger[0] + read.ledger[1];
        let left = tolerance - (ledger - 2.0 * (read.series + read.split)) - read.local.audit;
        let (orders, _) = budgeted_orders(&cubes, &aim, SERIES_SHARE * left);
        let near: Vec<Cube> =
            cubes.iter().zip(&orders).filter(|(_, o)| **o == EXACT_ORDER).map(|(c, _)| *c).collect();
        let mut bands = [0usize; 5];
        for &(c, _, side) in &near {
            let r = to_segment(c, aim.base, aim.height) / side;
            bands[[0.87, 3.0, 6.7, 20.0].iter().filter(|&&b| r >= b).count()] += 1;
        }
        println!(
            "{tolerance:.0e}: {} leaves, {} near (by distance in sides: <0.87 {}, 0.87-3 {}, 3-6.7 {}, 6.7-20 {}, >20 {});              read {wall:.3} s, ledger {ledger:.3e} (series {:.2e}, split {:.2e} each), left {left:.3e}",
            cubes.len(),
            near.len(),
            bands[0],
            bands[1],
            bands[2],
            bands[3],
            bands[4],
            read.series,
            read.split,
        );
        let h = aim.height;
        let pairs = [(0.0, 0.1 * h), (0.0, h), (0.3 * h, 0.4 * h), (0.5 * h, 0.9 * h), (0.95 * h, h)];
        let time = |cs: &[Cube], os: &[u8]| {
            let start = std::time::Instant::now();
            let mut sum = 0.0;
            for _ in 0..4 {
                for (lower, upper) in pairs {
                    sum += leaves_at(cs, os, base, 0.0, lower, upper);
                }
            }
            (start.elapsed().as_secs_f64() / (4.0 * pairs.len() as f64 * near.len().max(1) as f64), sum)
        };
        let (own, _) = time(&near, &[]);
        println!("  the kernel's own way: {:.2} us a near leaf a point pair", 1e6 * own);
        for depth in 0..=4 {
            let found = split_near(&near, &[], &aim, SPLIT_SHARE * left, depth);
            let (t, _) = time(&found.cubes, &found.orders);
            println!(
                "  split to depth {depth}: {:.2} us a near leaf ({:.2}x), {} pieces, {} split, {} left to the kernel, bound {:.2e} rad, eps {:.1e}",
                1e6 * t,
                own / t,
                found.cubes.len(),
                found.split,
                found.exact,
                found.bound,
                found.epsilon
            );
        }
    }
}

/// The leaves' sum of a [`WorldSource`] with more than one block ([`LEAF_BLOCK`]), at points
/// along three towers, on `threads` threads, with `fault` planted ([`SumFault`]): every value's
/// bits.
fn leaf_sums(threads: usize, fault: SumFault) -> Vec<u64> {
    // 8½ blocks of cubes over a 200 m square, their masses and sides varied, the same every run.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let cubes: Vec<Cube> = (0..LEAF_BLOCK * 8 + LEAF_BLOCK / 2)
        .map(|_| {
            let centre = Vec3::new(200.0 * next() - 100.0, 200.0 * next() - 100.0, -30.0 * next());
            (centre, 1e3 + 1e5 * next(), 0.5 + next())
        })
        .collect();
    let rule = walk::Rule::Multipole;
    let source = WorldSource::new(cubes, walk::Far { nodes: Vec::new(), rule }.into(), Vec::new());
    let source = &source;
    let towers = [Vec3::new(0.0, 0.0, 1.0), Vec3::new(150.0, -20.0, 1.0), Vec3::new(-40.0, 90.0, 3.0)];
    crate::pool::with_fault(fault as u8, || {
        crate::pool::on_threads(threads, || {
            towers
                .iter()
                .flat_map(|&tower| {
                    (0..4).flat_map(move |k| {
                        let h = 2.0 + 2.5 * f64::from(k);
                        source.difference(tower, [h, h + 1.0], 0.0, 10.0, Time::ZERO)
                    })
                })
                .map(f64::to_bits)
                .collect()
        })
    })
}

#[test]
fn the_leaves_sum_the_same_on_any_thread_count() {
    // E4 at the leaves' sums themselves (TASK-S25-28): the read's bits do not see the order the
    // blocks are added in (an ulp of a leaf sum is below the read's last bit), so the sums are
    // held here: on 2 and 8 threads, every bit as on one.
    let one = leaf_sums(1, SumFault::None);
    for threads in [2, 8] {
        let got = leaf_sums(threads, SumFault::None);
        let differ = one.iter().zip(&got).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "on {threads} threads {differ} of {} sums differ from one", one.len());
    }
}

#[test]
fn the_leaves_sum_the_same_on_any_thread_count_control() {
    // The blocks dealt to the workers in turn and added worker by worker (`SumFault::ByWorker`,
    // deterministic for a thread count): on 2 and 8 threads some sums differ from one's.
    let one = leaf_sums(1, SumFault::ByWorker);
    assert_eq!(one, leaf_sums(1, SumFault::None), "on one thread the fault is the sum in order");
    for threads in [2, 8] {
        let got = leaf_sums(threads, SumFault::ByWorker);
        let differ = one.iter().zip(&got).filter(|(a, b)| a != b).count();
        println!("by worker on {threads} threads: {differ} of {} sums differ from one", one.len());
        assert!(differ > 0, "the sum by worker on {threads} threads is caught");
    }
}

#[test]
fn world_cast_and_piece_at_name_distant_and_overlapping_pieces() {
    // TASK-S25-33 (`World::cast` and `World::piece_at`). Criterion (written before measuring):
    // In a world with piece 0 = road (`z ∈ [-0.5, 0.0]`), piece 1 = near building sitting flush on
    // the road (`z ∈ [0.0, 8.0]`), and piece 2 = distant building 500 m east (`x ∈ [498, 502]`),
    // `World::cast` with all chunks non-resident (`ChunkLookup::Missing`) hits the bottom cell
    // (`z = 0..0.1`) of piece 1 and `piece_at` names piece 1 (not piece 0 touching `z = 0` from
    // below), and a ray past piece 1 hits piece 2 at `x = 498.0` m naming piece 2. Where two
    // overlapping pieces share one boundary cell unequally (piece 0 holds 2 of 8 samples, piece 1
    // holds 6 of 8), `piece_at` names piece 1 (matching `voxelise_chunk`'s majority rule).
    // Control: testing full cell-plane boxes `plane(cell)..plane(cell+1)` instead of `sample_box`
    // misnames the bottom cell `z = 0` of piece 1 as piece 0 (the road underneath).
    use cav_core::voxel::ray::{ChunkLookup, plane};
    let spec = WorldSpec {
        pitch: 0.1,
        supersample: 2,
        origin: [0.0, 0.0, 0.0],
        materials: vec![
            MaterialSpec::plain("asphalt", 2300.0, "#333333"),
            MaterialSpec::plain("brick", 1800.0, "#aa5533"),
            MaterialSpec::plain("stone", 2600.0, "#888888"),
        ],
        pieces: vec![
            PieceSpec {
                label: "road".into(),
                material: 0,
                kind: PieceKind::Box { centre: [0.0, 0.0, -0.25], size: [40.0, 20.0, 0.5] },
            },
            PieceSpec {
                label: "hall".into(),
                material: 1,
                kind: PieceKind::Box { centre: [10.0, 0.0, 4.0], size: [4.0, 4.0, 8.0] },
            },
            PieceSpec {
                label: "far keep".into(),
                material: 2,
                kind: PieceKind::Box { centre: [500.0, 0.0, 5.0], size: [4.0, 4.0, 10.0] },
            },
        ],
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::Patch,
        hills_frame: [0.0; 2],
        recipe: None,
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    };
    spec.validate().unwrap();
    let world = World::new(&spec);

    // Hit the very bottom cell (`z = 0.05` -> `cell[2] = 0`) of `hall` sitting flush on `road`.
    let near = world
        .cast(None, |_| ChunkLookup::Missing, Vec3::new(0.0, 0.0, 0.05), Vec3::X, 1000.0)
        .hit
        .expect("hits hall");
    assert_eq!(near.cell, [80, 0, 0], "hall west face at x = 8.0 m -> cell 80");
    assert!((near.t - 8.0).abs() < 1e-12);
    assert_eq!(world.piece_at(near.cell), Some(1), "names `hall` (1), not `road` (0) touching z = 0");

    // Control: full cell-plane box `[8.0..8.1, 0.0..0.1, 0.0..0.1]` touches `road` (`hi.z = 0.0`),
    // so `road.cover` is `Mixed` and a naive plane-box check wrongly returns `Some(0)`.
    let plane_box = Aabb::new(
        Vec3::from_array(std::array::from_fn(|a| plane(&world.grid, a, near.cell[a]))),
        Vec3::from_array(std::array::from_fn(|a| plane(&world.grid, a, near.cell[a] + 1))),
    );
    let naive =
        world.pieces().iter().position(|p| p.solid.cover(&plane_box) != cav_core::voxel::Cover::Outside);
    assert_eq!(naive, Some(0), "control: full plane-box check misnames the flush bottom cell as `road`");

    // Aim above `hall` (`z = 9.0` m) at `far keep` 500 m away (`x = 498.0` m).
    let far = world
        .cast(None, |_| ChunkLookup::Missing, Vec3::new(0.0, 0.0, 9.0), Vec3::X, 1000.0)
        .hit
        .expect("hits far keep");
    assert_eq!(far.cell, [4980, 0, 90]);
    assert!((far.t - 498.0).abs() < 1e-12);
    assert_eq!(world.piece_at(far.cell), Some(2));

    // Unequal overlap on cell `[0, 0, 0]` (`{0.025, 0.075}³`): piece 0 holds 2 of 8 samples
    // (`x = 0.025, y = 0.025`), piece 1 holds the remaining 6 of 8; majority names piece 1.
    let mut overlap_spec = spec;
    overlap_spec.pieces = vec![
        PieceSpec {
            label: "corner".into(),
            material: 0,
            kind: PieceKind::Box { centre: [-0.48, -0.48, 0.5], size: [1.04, 1.04, 1.0] },
        },
        PieceSpec {
            label: "main".into(),
            material: 1,
            kind: PieceKind::Box { centre: [0.5, 0.5, 0.5], size: [1.0, 1.0, 1.0] },
        },
    ];
    overlap_spec.validate().unwrap();
    let overlap_world = World::new(&overlap_spec);
    let chunk0 = overlap_world.chunk(ChunkKey::new(0, 0, 0)).unwrap().expect("occupied chunk");
    assert_eq!(chunk0.expand().1[0], 1, "voxeliser assigns majority material 1");
    assert_eq!(overlap_world.piece_at([0, 0, 0]), Some(1), "piece_at matches voxeliser majority");
}

/// Hashes of `(signal, bundle, ledger)` produced by reading and bundling `spec` (`PR-P1`,
/// `docs/research/profiler.md` §2.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrP1Hashes {
    signal: u64,
    bundle: u64,
    ledger: u64,
    leaves: u64,
}

fn fnv64(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn compute_pr_p1_hashes(spec: &SceneSpec, tag: &str) -> PrP1Hashes {
    let signal = crate::read::signal(spec).expect("PR-P1 scene reads");
    // 1. Signal hash (`59fc4145077f10b7` style: FNV-1a over lower, upper, gradiometer, estimate).
    let mut sig_h = 0xcbf2_9ce4_8422_2325_u64;
    for v in signal.lower.iter().chain(&signal.upper).chain(&signal.gradiometer) {
        sig_h = fnv64(&v.to_bits().to_le_bytes(), sig_h);
    }
    sig_h = fnv64(&signal.estimate.to_bits().to_le_bytes(), sig_h);

    // 2. Ledger hash (every tower's ledger f64 bits, audit bits, leaves, accepted, opened, blocks).
    let world_ledger = signal.world.as_ref().expect("PR-P1 scene has a world ledger");
    let mut led_h = fnv64(&world_ledger.tolerance.to_bits().to_le_bytes(), 0xcbf2_9ce4_8422_2325);
    let mut total_leaves = 0u64;
    for t in &world_ledger.towers {
        led_h = fnv64(&t.ledger.to_bits().to_le_bytes(), led_h);
        led_h = fnv64(&t.audit.to_bits().to_le_bytes(), led_h);
        led_h = fnv64(&t.leaves.to_le_bytes(), led_h);
        led_h = fnv64(&(t.accepted as u64).to_le_bytes(), led_h);
        led_h = fnv64(&(t.opened as u64).to_le_bytes(), led_h);
        led_h = fnv64(&(t.blocks as u64).to_le_bytes(), led_h);
        total_leaves += t.leaves;
    }

    // 3. Bundle hash (every `.npy` file and `manifest.json` written by `bundle::write`).
    let nonce =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("pr-p1-{tag}-{}-{nonce}", std::process::id()));
    let build =
        crate::bundle::Build { version: "pr-p1".into(), revision: "pr-p1".into(), dirty: Some(false) };
    let files = crate::bundle::write(&dir, spec, &signal, &build, None).expect("bundle writes");
    let mut sorted_files: Vec<_> = files
        .into_iter()
        .filter(|p| p.extension().is_some_and(|ext| ext == "npy" || ext == "json"))
        .collect();
    sorted_files.sort();
    assert!(!sorted_files.is_empty(), "bundle produced files");
    let mut bun_h = 0xcbf2_9ce4_8422_2325_u64;
    for path in &sorted_files {
        bun_h = fnv64(&std::fs::read(path).expect("bundle file readable"), bun_h);
    }
    let _ = std::fs::remove_dir_all(&dir);

    PrP1Hashes { signal: sig_h, bundle: bun_h, ledger: led_h, leaves: total_leaves }
}

/// Multi-block world scene (`> LEAF_BLOCK` leaves opened at tower 0, plus a distant box accepted
/// by the walk so `ledger > 0`), fast enough for `quick`.
fn multi_block_world_scene() -> SceneSpec {
    let terrain = PieceSpec {
        label: "hills".into(),
        material: 0,
        kind: PieceKind::Terrain {
            lo: [-4.0, -4.0],
            hi: [4.0, 4.0],
            bottom: -2.0,
            level: -0.5,
            relief: 0.4,
            wavelength: 1.4,
            seed: 7,
        },
    };
    let far_box = PieceSpec {
        label: "far".into(),
        material: 0,
        kind: PieceKind::Box { centre: [45.0, 0.0, -1.0], size: [4.0, 4.0, 2.0] },
    };
    let mut world = world_of(0.05, vec![terrain, far_box]);
    world.read.radius = 6.0;
    world.read.tolerance = 1e-2;
    let mut spec = scene(world);
    spec.duration = 2.5;
    spec.array.towers.truncate(1);
    spec
}

/// Runs the `PR-P1` bit-identity check on `spec` across `State::{Off, Counters, Spans, Detail}` at
/// 1 and 8 threads, returning `Err` naming every hash component that moved.
fn check_pr_p1_scene(spec: &SceneSpec, label: &str) -> Result<PrP1Hashes, String> {
    let baseline = cav_prof::with_state(cav_prof::State::Off, || {
        crate::pool::on_threads(1, || compute_pr_p1_hashes(spec, &format!("{label}-base")))
    });
    for state in
        [cav_prof::State::Off, cav_prof::State::Counters, cav_prof::State::Spans, cav_prof::State::Detail]
    {
        for threads in [1usize, 8] {
            if state == cav_prof::State::Off && threads == 1 {
                continue;
            }
            cav_prof::reset();
            let got = cav_prof::with_state(state, || {
                crate::pool::on_threads(threads, || {
                    compute_pr_p1_hashes(spec, &format!("{label}-{state:?}-{threads}t"))
                })
            });
            #[cfg(feature = "prof")]
            if state != cav_prof::State::Off {
                let snap = cav_prof::snapshot();
                let leaves_cnt =
                    snap.counters.iter().find(|c| c.name == "read.leaves_read").unwrap_or_else(|| {
                        panic!("{label} {state:?}/{threads}t: read.leaves_read did not fire")
                    });
                let expected_towers = spec.array.towers.len() as u64;
                if leaves_cnt.adds == expected_towers {
                    // Isolated process (`cargo nextest` / `cargo xtask quick`) or uncontended window:
                    // `read.leaves_read` equals `WorldLedger` `t.leaves` to the exact integer.
                    assert_eq!(
                        leaves_cnt.value, baseline.leaves,
                        "{label} {state:?}/{threads}t: read.leaves_read must equal WorldLedger leaves"
                    );
                } else {
                    // Under unfiltered `cargo test` (single-process multi-threaded libtest), a sibling
                    // test thread may concurrently call `read_tower` while global `PROF_STATE` is on.
                    assert!(
                        leaves_cnt.adds > expected_towers && leaves_cnt.value >= baseline.leaves,
                        "{label} {state:?}/{threads}t: unexpected leaves counter {leaves_cnt:?} vs {}",
                        baseline.leaves
                    );
                }
                assert!(
                    snap.counters.iter().any(|c| c.name == "read.kernel_calls" && c.value > 0),
                    "{label} {state:?}/{threads}t: read.kernel_calls counter did not fire"
                );
                if state >= cav_prof::State::Spans {
                    assert!(
                        snap.spans.iter().any(|s| s.meta.name == "read.tower" && s.count > 0),
                        "{label} {state:?}/{threads}t: read.tower L1 span did not fire"
                    );
                }
                if state >= cav_prof::State::Detail {
                    assert!(
                        snap.spans.iter().any(|s| s.meta.name == "read.leaf_block" && s.count > 0),
                        "{label} {state:?}/{threads}t: read.leaf_block L2 span did not fire"
                    );
                }
            }
            let mut moved = Vec::new();
            if got.signal != baseline.signal {
                moved.push("signal");
            }
            if got.bundle != baseline.bundle {
                moved.push("bundle");
            }
            if got.ledger != baseline.ledger {
                moved.push("ledger");
            }
            if !moved.is_empty() {
                return Err(format!(
                    "{label} at {state:?} on {threads} threads moved {}: baseline={baseline:x?}, got={got:x?}",
                    moved.join("+")
                ));
            }
        }
    }
    Ok(baseline)
}

static PROF_STATE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn pr_p1_profiling_changes_no_bit_of_signal_bundle_or_ledger() {
    let _guard = PROF_STATE_TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);

    // 1. `<= LEAF_BLOCK` path (`world-box`: 5 towers, world + body, < 4,096 leaves per tower).
    let small = crate::load("world-box").expect("world-box loads");
    let small_base = check_pr_p1_scene(&small, "world-box")
        .unwrap_or_else(|why| panic!("PR-P1 failed on world-box (<= LEAF_BLOCK): {why}"));
    assert!(small_base.leaves > 0 && small_base.leaves <= (LEAF_BLOCK as u64) * 5);

    // 2. `> LEAF_BLOCK` chunked path (`multi_block_world_scene`: > 4,096 leaves on 1 tower).
    let multi = multi_block_world_scene();
    let multi_base = check_pr_p1_scene(&multi, "multi-block")
        .unwrap_or_else(|why| panic!("PR-P1 failed on multi-block (> LEAF_BLOCK): {why}"));
    assert!(
        multi_base.leaves > LEAF_BLOCK as u64,
        "multi-block scene must exceed LEAF_BLOCK ({LEAF_BLOCK}), got {}",
        multi_base.leaves
    );

    // 3. Control arm A (poison): adding 1 ulp to leaf-block sums and tower ledgers when profiling
    // is active MUST turn PR-P1 red on BOTH `<= LEAF_BLOCK` and `> LEAF_BLOCK`, moving signal,
    // bundle, AND ledger hashes.
    #[cfg(not(feature = "prof-poison"))]
    for (name, spec) in [("world-box", &small), ("multi-block", &multi)] {
        let poisoned = crate::pool::with_fault(SumFault::ProfPoison as u8, || {
            check_pr_p1_scene(spec, &format!("{name}-poisoned"))
        });
        let err = poisoned.expect_err("PR-P1 must go red under 1-ulp profiler poison");
        assert!(
            err.contains("signal") && err.contains("bundle") && err.contains("ledger"),
            "{name} poison control must move signal, bundle, and ledger: {err}"
        );
    }

    // 4. Control arm B (scene sensitivity): moving a world piece changes signal, bundle, and ledger.
    let mut shifted = small.clone();
    if let PieceKind::Box { centre, .. } = &mut shifted.world.as_mut().unwrap().pieces[0].kind {
        centre[0] += 1.5;
    }
    let shifted_hashes = cav_prof::with_state(cav_prof::State::Off, || {
        crate::pool::on_threads(1, || compute_pr_p1_hashes(&shifted, "shifted"))
    });
    assert_ne!(shifted_hashes.signal, small_base.signal, "scene control: signal hash must differ");
    assert_ne!(shifted_hashes.bundle, small_base.bundle, "scene control: bundle hash must differ");
    assert_ne!(shifted_hashes.ledger, small_base.ledger, "scene control: ledger hash must differ");
}

fn scan_engine_source_for_prof_leaks(raw_text: &str) -> Vec<String> {
    let text = raw_text.replace("\r\n", "\n");
    let prod = if text.starts_with("#[cfg(test)]\nmod ") {
        ""
    } else {
        text.split("\n#[cfg(test)]\nmod ").next().unwrap_or(&text)
    };

    let mut faults = Vec::new();
    let mut pending_cfg_test = false;
    let mut cfg_test_brace_depth: Option<i32> = None;
    let mut pending_cfg_poison = false;
    let mut cfg_poison_brace_depth: Option<i32> = None;
    let mut brace_depth: i32 = 0;

    for (idx, raw_line) in prod.lines().enumerate() {
        let line_no = idx + 1;
        let code = raw_line.split("//").next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        if code.starts_with("#[cfg(test)]") || code.starts_with("#[cfg(all(test,") {
            pending_cfg_test = true;
            continue;
        }
        if code.starts_with("#[cfg(feature = \"prof-poison\")]") {
            pending_cfg_poison = true;
            continue;
        }

        let opens = code.chars().filter(|&c| c == '{').count() as i32;
        let closes = code.chars().filter(|&c| c == '}').count() as i32;

        // Track multi-line `#[cfg(test)]` item/expression blocks.
        if pending_cfg_test {
            if opens > closes {
                cfg_test_brace_depth = Some(brace_depth);
                pending_cfg_test = false;
            } else if code.ends_with(';') || (opens > 0 && opens == closes) {
                pending_cfg_test = false;
            }
            brace_depth += opens - closes;
            continue;
        }
        if let Some(entry_depth) = cfg_test_brace_depth {
            brace_depth += opens - closes;
            if brace_depth <= entry_depth {
                cfg_test_brace_depth = None;
            }
            continue;
        }

        // Track `#[cfg(feature = "prof-poison")]` statement or `{ ... }` block.
        let poison_guarded_here = pending_cfg_poison || cfg_poison_brace_depth.is_some();
        if pending_cfg_poison {
            if opens > closes {
                cfg_poison_brace_depth = Some(brace_depth);
                pending_cfg_poison = false;
            } else if code.ends_with(';') || (opens > 0 && opens == closes) {
                pending_cfg_poison = false;
            }
        }
        brace_depth += opens - closes;
        if let Some(entry_depth) = cfg_poison_brace_depth
            && brace_depth <= entry_depth
        {
            cfg_poison_brace_depth = None;
        }

        let imports_from_cav_prof = |sym: &str| code.contains("use cav_prof") && code.contains(sym);

        if code.contains("cav_prof::snapshot") || imports_from_cav_prof("snapshot") {
            faults.push(format!("line {line_no}: reads profiler snapshot (`{code}`)"));
        }
        if code.contains("cav_prof::state(") || imports_from_cav_prof("state") {
            faults.push(format!("line {line_no}: reads profiler state (`{code}`)"));
        }
        if code.contains("__private") {
            faults.push(format!("line {line_no}: accesses cav_prof::__private (`{code}`)"));
        }
        if code.contains("with_planted_fault")
            || code.contains("with_muted_callsites")
            || code.contains("enter_manual_span_for_test")
        {
            faults
                .push(format!("line {line_no}: calls test-only cav_prof control in engine code (`{code}`)"));
        }
        if (code.contains("cav_prof::poison(") || imports_from_cav_prof("poison")) && !poison_guarded_here {
            faults.push(format!(
                "line {line_no}: unguarded cav_prof::poison outside #[cfg(feature = \"prof-poison\")] (`{code}`)"
            ));
        }
    }
    faults
}

#[test]
fn pr_p1_engine_sources_never_read_profiler_values() {
    // `docs/research/profiler.md` §2.6 point 1: no engine source reads a counter, state, or
    // snapshot back, touches `__private` / `with_planted_fault`, or calls `cav_prof::poison`
    // outside `#[cfg(feature = "prof-poison")]`.
    let crates_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let engine_crates =
        ["cav-core", "cav-sim", "cav-infer", "cav-data", "cav-gpu", "cav-render", "cav-plot", "cav-engine"];
    let mut checked = 0usize;
    let mut violations = Vec::new();
    for krate in engine_crates {
        let mut stack = vec![crates_dir.join(krate).join("src")];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                if path.is_dir() {
                    if name != "tests" {
                        stack.push(path);
                    }
                } else if path.extension().is_some_and(|e| e == "rs") && !name.ends_with("tests.rs") {
                    let text = std::fs::read_to_string(&path).unwrap();
                    for v in scan_engine_source_for_prof_leaks(&text) {
                        violations.push(format!("{}: {v}", path.display()));
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked >= 70, "engine sources scanned across 8 crates: {checked}");
    assert!(violations.is_empty(), "PR-P1 source scan violations:\n{}", violations.join("\n"));

    // Positive control: guarded `prof-poison`, `count!(state, ...)`, and CRLF `#[cfg(test)]` pass.
    let valid_crlf = "fn ok(x: f64) -> f64 {\r\n    cav_prof::count!(state, \"s.hit\", 1);\r\n    #[cfg(feature = \"prof-poison\")]\r\n    let x = cav_prof::poison(x);\r\n    x\r\n}\r\n#[cfg(test)]\r\nmod tests {\r\n    fn t() { let _ = cav_prof::snapshot(); }\r\n}\r\n";
    assert!(scan_engine_source_for_prof_leaks(valid_crlf).is_empty());

    // Failing control arms: every forbidden pattern is caught.
    for bad in [
        "fn bad() { let _ = cav_prof::snapshot(); }",
        "use cav_prof::{State, snapshot};\r\nfn bad() {}\r\n",
        "fn bad() { let _ = cav_prof::state(); }",
        "use cav_prof::state;\nfn bad() {}",
        "fn bad() { let _ = &cav_prof::__private::PROF_STATE; }",
        "fn bad() { cav_prof::with_planted_fault(cav_prof::PlantedFault::None, || {}); }",
        "fn bad(x: f64) -> f64 { cav_prof::poison(x) }",
        "use cav_prof::poison;\nfn bad(x: f64) -> f64 { poison(x) }",
    ] {
        assert!(
            !scan_engine_source_for_prof_leaks(bad).is_empty(),
            "control failed to flag forbidden snippet: {bad}"
        );
    }
}

fn recipe_terrain_world_spec() -> WorldSpec {
    use cav_core::recipe::{Expr, Layer, Recipe};
    let core = Recipe {
        seed: 0x0524_0007_CAFE_BEEF,
        layers: vec![
            Layer::Slab { material: 0, lo: [-80.0, -80.0, -8.0], hi: [80.0, 80.0, -2.0] },
            Layer::HeightField {
                material: 1,
                lo: [-80.0, -80.0],
                hi: [80.0, 80.0],
                bottom: -2.0,
                height: Expr::Add(
                    Box::new(Expr::Const(1.25)),
                    Box::new(Expr::Value { spacing_log2: 3, amplitude: 1.5, salt: 11 }),
                ),
            },
        ],
    };
    WorldSpec {
        pitch: 0.5,
        supersample: 2,
        origin: [0.0, 0.0, 0.0],
        materials: vec![
            MaterialSpec::plain("bedrock", 2700.0, "#6e6e76"),
            MaterialSpec::plain("regolith", 1950.0, "#988466"),
            MaterialSpec::plain("masonry", 2400.0, "#bc624c"),
        ],
        pieces: Vec::new(),
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::Patch,
        recipe: Some(super::RecipeSpec::from(&core)),
        hills_frame: [0.0; 2],
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    }
}

#[test]
fn world_spec_wires_recipe_validation_paths_and_incremental_store() {
    // Backward compatibility: existing scenes with `recipe: None` keep their exact S5/S25 hash.
    let wb = crate::dev::world_box().world.unwrap();
    assert!(wb.recipe.is_none());
    assert_eq!(wb.hash(), 0x0609_dcfa_06c1_2c93);

    // Recipe validation inside `WorldSpec::validate`: version, layer material bounds, and planet
    // crust depth.
    let mut spec = recipe_terrain_world_spec();
    spec.validate().expect("valid recipe world");

    let mut bad_ver = spec.clone();
    bad_ver.recipe.as_mut().unwrap().version = 99;
    let err = bad_ver.validate().unwrap_err().0;
    assert!(err.contains("world.recipe.version"), "{err}");

    let mut bad_mat = spec.clone();
    if let super::recipe::LayerSpec::Slab { material, .. } = &mut bad_mat.recipe.as_mut().unwrap().layers[0] {
        *material = 9;
    }
    let err = bad_mat.validate().unwrap_err().0;
    assert!(err.contains("world.recipe.layers[0].material"), "{err}");

    let mut bad_planet = spec.clone();
    bad_planet.base = BaseSpec::Sphere {
        radius: 50.0,
        layers: vec![
            super::base::LayerSpec { thickness: 10.0, density: 2800.0 },
            super::base::LayerSpec { thickness: 40.0, density: 3400.0 },
        ],
    };
    if let super::recipe::LayerSpec::Slab { lo, .. } = &mut bad_planet.recipe.as_mut().unwrap().layers[0] {
        lo[2] = -25.0; // reaches below the 10 m top layer of the planet
    }
    let err = bad_planet.validate().unwrap_err().0;
    assert!(err.starts_with("world.recipe.layers[0]:"), "{err}");
    assert!(err.contains("top layer") || err.contains("below"), "{err}");

    // `paths` reaches `world.recipe.seed` AND nested `ExprSpec` tuple elements (`Add[0]`) cleanly,
    // refusing out-of-bounds tuple indices in `schema_at`, and moving the seed moves `WorldSpec::hash`.
    spec.pieces.push(PieceSpec {
        label: "building 1".into(),
        material: 2,
        kind: PieceKind::Box { centre: [4.0, 4.0, 3.0], size: [3.0, 3.0, 4.0] },
    });
    let sc = scene(spec.clone());
    let listed = crate::paths::ls(&sc, "world.recipe").expect("ls world.recipe");
    assert!(listed.iter().any(|e| e.path == "world.recipe.seed"), "{listed:?}");
    let add_path = "world.recipe.layers[1].HeightField.height.Add";
    let add_ls = crate::paths::ls(&sc, add_path).expect("ls ExprSpec::Add tuple");
    assert_eq!(add_ls.len(), 2, "{add_ls:?}");
    let elem0 = format!("{add_path}[0]");
    let schema0 = crate::paths::schema_at(&elem0).expect("schema_at Add[0]");
    assert!(schema0.is_object(), "{schema0}");
    assert!(crate::paths::schema_at(&format!("{add_path}[2]")).is_err(), "tuple index 2 out of bounds");
    let h0 = sc.world.as_ref().unwrap().hash();
    let mut root = serde_json::to_value(&sc).unwrap();
    assert_eq!(crate::paths::get(&root, &elem0).unwrap(), &serde_json::json!({ "Const": 1.25 }));
    crate::paths::set(&mut root, &format!("{elem0}.Const"), serde_json::json!(2.0)).expect("set Add[0]");
    assert_eq!(crate::paths::get(&root, &elem0).unwrap(), &serde_json::json!({ "Const": 2.0 }));
    crate::paths::set(&mut root, "world.recipe.seed", serde_json::json!(42u64)).expect("set seed");
    assert_eq!(crate::paths::get(&root, "world.recipe.seed").unwrap(), &serde_json::json!(42u64));
    let sc_after: crate::SceneSpec = serde_json::from_value(root).unwrap();
    let h1 = sc_after.world.as_ref().unwrap().hash();
    assert_ne!(h0, h1, "changing recipe.seed changes WorldSpec::hash");

    // Incremental `WorldStore` update on a recipe + piece world: moving `building 1` remakes only
    // the chunks the building reaches, not all 256+ recipe terrain chunks, and matches a fresh
    // octree bit for bit.
    let store = super::store::WorldStore::new(64 << 20);
    let keys_before = super::store::WorldKeys::of(&spec);
    let world_before = World::new(&spec);
    let (oct_before, _) = store.octree_of(&world_before, &keys_before, &|| false).unwrap().unwrap();
    let total_chunks = oct_before.level(0).count();
    assert!(total_chunks >= 200, "terrain spans {total_chunks} chunks");

    let mut moved = spec.clone();
    if let PieceKind::Box { centre, .. } = &mut moved.pieces[0].kind {
        centre[0] += 2.0;
    }
    let keys_after = super::store::WorldKeys::of(&moved);
    let world_after = World::new(&moved);
    let (oct_inc, _) = store.octree_of(&world_after, &keys_after, &|| false).unwrap().unwrap();
    let remade = store.remade().expect("incremental update used");
    assert!(
        remade.chunks > 0 && remade.chunks <= 16,
        "only building chunks remade: {} of {total_chunks}",
        remade.chunks
    );
    let oct_fresh = Octree::build(&world_after, &|| false).unwrap().unwrap();
    assert_eq!(&*oct_inc, &oct_fresh);
}

#[test]
fn a_saved_world_reloads_its_bytes() {
    use super::saved::{DecodeControl, EncodeControl, SavedWorld};

    let spec = recipe_terrain_world_spec();
    // 1. Unedited recipe world saves as its recipe alone (`0` delta chunks; tiny fixed-size file).
    let unedited = SavedWorld::new(spec.clone()).expect("valid SavedWorld");
    assert_eq!(unedited.delta_chunk_count(), 0);
    let bytes_0 = unedited.to_bytes().expect("encode unedited");
    assert!(bytes_0.len() < 300, "unedited world file is {} B (expected < 300 B)", bytes_0.len());
    let reloaded_0 = SavedWorld::from_bytes(&bytes_0).expect("decode unedited");
    assert_eq!(reloaded_0.delta_chunk_count(), 0);
    assert_eq!(reloaded_0.recipe().recipe().hash(), unedited.recipe().recipe().hash());
    assert_eq!(reloaded_0.to_bytes().unwrap(), bytes_0);

    // 2. Editing cells/chunks and reverting them back to what the recipe generates elides every
    //    reverted chunk and produces the exact same bytes as the unedited world.
    let mut reverted = SavedWorld::new(spec.clone()).unwrap();
    let probe_cell = [5_i64, -7_i64, 0_i64];
    let probe_key = ChunkKey::new(0, -1, 0);
    let orig_cells = reverted.generated_cells(probe_key).unwrap();
    reverted.set_cell(probe_cell, Some((8, 2))).unwrap();
    reverted.fill_cells([40, 40, 2], [43, 43, 5], Some((8, 2))).unwrap();
    let other_key = ChunkKey::new(2, -2, 0);
    reverted.edit_cells(other_key, None).unwrap();
    assert!(reverted.delta_chunk_count() >= 3);

    reverted.edit_cells(probe_key, orig_cells.as_ref()).unwrap();
    assert!(reverted.revert_chunk(ChunkKey::new(1, 1, 0)));
    assert!(reverted.revert_chunk(other_key));
    assert_eq!(reverted.delta_chunk_count(), 0, "all reverted chunks omitted from delta");
    assert_eq!(reverted.to_bytes().unwrap(), bytes_0, "reverted world saves identically to unedited");

    // 3. Canonicality: applying the same net edits in two different orders produces byte-for-byte
    //    identical saved bytes.
    let mut order_a = SavedWorld::new(spec.clone()).unwrap();
    order_a.set_cell([2, 3, 1], Some((8, 2))).unwrap();
    order_a.fill_cells([-20, 12, 0], [-18, 14, 2], Some((8, 2))).unwrap();
    order_a.set_cell([70, -50, -1], None).unwrap();
    order_a.set_cell([2, 3, 1], Some((5, 1))).unwrap(); // overwrite same cell
    order_a.set_cell([100, 100, 12], Some((8, 2))).unwrap();
    order_a.set_cell([100, 100, 12], None).unwrap(); // revert air cell back to air

    let mut order_b = SavedWorld::new(spec.clone()).unwrap();
    order_b.set_cell([70, -50, -1], None).unwrap();
    order_b.fill_cells([-20, 12, 0], [-18, 14, 2], Some((8, 2))).unwrap();
    order_b.set_cell([2, 3, 1], Some((5, 1))).unwrap();
    assert_eq!(order_a.delta_keys(), order_b.delta_keys());
    let bytes_a = order_a.to_bytes().unwrap();
    let bytes_b = order_b.to_bytes().unwrap();
    assert_eq!(bytes_a, bytes_b, "same net edits in two orders produce identical bytes");

    // 4. Reload = the edited world's chunks, octree moments, and tower gravity read bit for bit
    //    (covering both `CELL_DELTA_VERSION` sparse edits and `PACKED_VERSION` whole-chunk edits).
    let mut edited = order_a.clone();
    // Replace an entire chunk (`ChunkKey(0, 0, 0)`) with uniform masonry so `PACKED_VERSION` wins
    // there while the other chunks use `CELL_DELTA_VERSION`.
    let full_chunk_key = ChunkKey::new(0, 0, 0);
    edited.fill_cells([0, 0, 0], [31, 31, 31], Some((8, 2))).unwrap();
    let saved_bytes = edited.to_bytes().unwrap();
    let reloaded = SavedWorld::from_bytes(&saved_bytes).expect("reload edited world");
    assert_eq!(reloaded.content_hash(), edited.content_hash());
    assert_eq!(reloaded.delta_keys(), edited.delta_keys());
    assert!(reloaded.delta_keys().contains(&full_chunk_key));

    let world_edited = edited.to_world();
    let world_reloaded = reloaded.to_world();
    let keys_e = octree::chunk_keys(&world_edited, &|| false).unwrap().unwrap();
    let keys_r = octree::chunk_keys(&world_reloaded, &|| false).unwrap().unwrap();
    assert_eq!(keys_e, keys_r);
    assert!(keys_e.len() >= 200);
    for &k in &keys_e {
        let ce = world_edited.chunk(k).unwrap().map(|c| ChunkCells::of(&c));
        let cr = world_reloaded.chunk(k).unwrap().map(|c| ChunkCells::of(&c));
        assert_eq!(cr, ce, "chunk {k:?} reloaded bit for bit");
    }

    let oct_e = Octree::build(&world_edited, &|| false).unwrap().unwrap();
    let oct_r = Octree::build(&world_reloaded, &|| false).unwrap().unwrap();
    assert_eq!(oct_r, oct_e, "octree moments identical");
    for id in 0..oct_e.len() {
        assert_eq!(oct_r.summary(id).mass.to_bits(), oct_e.summary(id).mass.to_bits());
    }

    let mut read_scene = scene(spec.clone());
    read_scene.world.as_mut().unwrap().read.radius = 4.0;
    read_scene.array.towers[0].position = [6.0, 6.0, 18.0];
    let readers = crate::read::Readers::new(&read_scene);
    let read_e =
        super::read_world_of(&world_edited, &read_scene, &readers, &[0.0], &|| false).unwrap().unwrap();
    let read_r =
        super::read_world_of(&world_reloaded, &read_scene, &readers, &[0.0], &|| false).unwrap().unwrap();
    assert_eq!(
        read_r.towers[0].audited.reading.lower.to_bits(),
        read_e.towers[0].audited.reading.lower.to_bits()
    );
    assert_eq!(
        read_r.towers[0].audited.reading.upper.to_bits(),
        read_e.towers[0].audited.reading.upper.to_bits()
    );
    assert_eq!(read_r.towers[0].gradiometer.to_bits(), read_e.towers[0].gradiometer.to_bits());
    assert_eq!(read_r.towers[0].ledger[0].to_bits(), read_e.towers[0].ledger[0].to_bits());

    // 5. Delta size proportional to the edit at 0, 1, 10, and 100 edited chunks.
    let mut sizes = [0usize; 4];
    for (slot, count) in [0usize, 1, 10, 100].into_iter().enumerate() {
        let mut w = SavedWorld::new(spec.clone()).unwrap();
        for idx in 0..count {
            let cx = (idx as i64 % 10) - 5;
            let cy = (idx as i64 / 10) - 5;
            let cell = [cx * 32 + 9, cy * 32 + 9, 4];
            w.fill_cells(cell, [cell[0] + 1, cell[1] + 1, cell[2] + 1], Some((8, 2))).unwrap();
        }
        assert_eq!(w.delta_chunk_count(), count);
        sizes[slot] = w.to_bytes().unwrap().len();
    }
    let [s0, s1, s10, s100] = sizes;
    let d1 = s1 - s0;
    let d10 = s10 - s0;
    let d100 = s100 - s0;
    println!("cav-sim K6 saved sizes (B): 0={s0}, 1={s1} (+{d1}), 10={s10} (+{d10}), 100={s100} (+{d100})");
    assert!(s0 < s1 && s1 < s10 && s10 < s100, "{sizes:?}");
    assert!((7 * d1..=13 * d1).contains(&d10), "d10={d10} vs 10*d1={}", 10 * d1);
    assert!((70 * d1..=130 * d1).contains(&d100), "d100={d100} vs 100*d1={}", 100 * d1);

    // 6. Failing controls (`K6`):
    //    Control 1: saving all resident chunks instead of recipe-diffing fails the unedited 0-delta
    //    size check and proportionality.
    let all_chunks_bytes = unedited
        .encode_with(&|p| p.to_vec(), EncodeControl { save_all_chunks: true, uncanonical_log: false })
        .unwrap();
    assert!(
        all_chunks_bytes.len() > 20_000 && all_chunks_bytes.len() > 50 * s0,
        "save_all_chunks control wrote {} B for an unedited world (canonical was {s0} B)",
        all_chunks_bytes.len()
    );
    assert!(SavedWorld::from_bytes(&all_chunks_bytes).is_err());

    //    Control 2: recording edits as an un-canonicalised append log fails order-independence and
    //    revert-to-recipe elision.
    let raw_ctrl = EncodeControl { save_all_chunks: false, uncanonical_log: true };
    let raw_a = order_a.encode_with(&|p| p.to_vec(), raw_ctrl).unwrap();
    let raw_b = order_b.encode_with(&|p| p.to_vec(), raw_ctrl).unwrap();
    assert_ne!(raw_a, raw_b, "uncanonical_log control depends on edit arrival order");
    let raw_reverted = reverted.encode_with(&|p| p.to_vec(), raw_ctrl).unwrap();
    assert!(
        raw_reverted.len() > bytes_0.len() + 100,
        "uncanonical_log control failed to elide reverted edits ({} B vs {} B)",
        raw_reverted.len(),
        bytes_0.len()
    );
    assert!(SavedWorld::from_bytes(&raw_a).is_err());

    //    Control 3: skipping delta application on load fails chunk and gravity bit-identity.
    let skipped = SavedWorld::decode_with(
        &saved_bytes,
        super::saved::MAX_WORLD_FILE_BYTES,
        &|raw| Ok(std::borrow::Cow::Borrowed(raw)),
        DecodeControl { skip_delta: true },
    )
    .unwrap();
    assert_ne!(
        skipped.cells(full_chunk_key).unwrap(),
        edited.cells(full_chunk_key).unwrap(),
        "skip_delta control misses edited chunk"
    );
    let read_skipped =
        super::read_world_of(&skipped.to_world(), &read_scene, &readers, &[0.0], &|| false).unwrap().unwrap();
    assert_ne!(
        read_skipped.towers[0].gradiometer.to_bits(),
        read_e.towers[0].gradiometer.to_bits(),
        "skip_delta control misses gravity change of edited chunk"
    );
}

#[test]
fn non_dyadic_store_keys_distinguish_recipe_presence_bit_for_bit() {
    use cav_core::recipe::{Layer, Recipe};

    // At non-dyadic `pitch = 0.1` m, `World::generated_chunk` switches explicit `pieces` between
    // chunk-local `voxelise_chunk` (`recipe: None`) and global-index `Generator::chunk_with_pieces`
    // (`recipe: Some`), so `WorldKeys::ground` must hash `spec.recipe.is_some()` lest `WorldStore`
    // reuse stale chunk trees across `None <-> Some`.
    let spec_none = WorldSpec {
        pitch: 0.1,
        supersample: 2,
        origin: [0.3, -0.7, 0.1],
        materials: vec![
            MaterialSpec::plain("stone", 2600.0, "#777777"),
            MaterialSpec::plain("brick", 2200.0, "#aa5544"),
        ],
        pieces: vec![PieceSpec {
            label: "boundary-box".into(),
            material: 1,
            // Faces placed directly on 0.025 m sample coordinates (`origin + (gi + 0.5) * 0.05`) in
            // non-zero chunks so chunk-local vs global IEEE-754 rounding differs by 1 ULP on at
            // least one boundary sample.
            kind: PieceKind::Box { centre: [7.525, -4.475, 2.0], size: [3.2, 3.2, 2.4] },
        }],
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::Patch,
        recipe: None,
        hills_frame: [0.0; 2],
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    };
    spec_none.validate().unwrap();

    let mut spec_empty_recipe = spec_none.clone();
    spec_empty_recipe.recipe = Some(super::RecipeSpec::from(&Recipe { seed: 1, layers: Vec::new() }));
    spec_empty_recipe.validate().unwrap();

    let mut spec_far_recipe = spec_none.clone();
    spec_far_recipe.recipe = Some(super::RecipeSpec::from(&Recipe {
        seed: 1,
        layers: vec![Layer::Slab { material: 0, lo: [90.0, 90.0, 0.0], hi: [96.0, 96.0, 2.0] }],
    }));
    spec_far_recipe.validate().unwrap();

    assert_ne!(
        super::store::WorldKeys::of(&spec_none).octree(),
        super::store::WorldKeys::of(&spec_empty_recipe).octree(),
        "WorldKeys must distinguish recipe: None from recipe: Some(empty)"
    );

    let store = super::store::WorldStore::new(64 << 20);
    for candidate in [&spec_none, &spec_empty_recipe, &spec_far_recipe, &spec_none] {
        let keys = super::store::WorldKeys::of(candidate);
        let world = World::new(candidate);
        let (oct_store, _) = store.octree_of(&world, &keys, &|| false).unwrap().unwrap();
        let oct_fresh = Octree::build(&world, &|| false).unwrap().unwrap();
        assert_eq!(&*oct_store, &oct_fresh, "store octree must match fresh build bit for bit");
        for id in 0..oct_fresh.len() {
            assert_eq!(oct_store.summary(id).mass.to_bits(), oct_fresh.summary(id).mass.to_bits());
        }
    }
}

#[test]
fn world_brick_and_cast_respect_air_carvings_repaints_and_max_key() {
    use super::saved::SavedWorld;
    use cav_core::recipe::{Layer, Recipe};
    use cav_core::voxel::ray::ChunkLookup;
    use cav_core::voxel::world::{MAX_KEY, sub_index};

    // A single chunk `(0, 0, 0)` holding an interior recipe slab (`material = 0`, `[1, 15]³` m
    // strictly inside `[0, 16]³` m at `pitch = 0.5` m so no neighbouring chunk's box grazes its face).
    let recipe = Recipe {
        seed: 7,
        layers: vec![Layer::Slab { material: 0, lo: [1.0, 1.0, 1.0], hi: [15.0, 15.0, 15.0] }],
    };
    let spec = WorldSpec {
        pitch: 0.5,
        supersample: 2,
        origin: [0.0, 0.0, 0.0],
        materials: vec![
            MaterialSpec::plain("stone", 2700.0, "#707070"),
            MaterialSpec::plain("copper", 8900.0, "#c87533"),
        ],
        pieces: Vec::new(),
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::Patch,
        recipe: Some(super::RecipeSpec::from(&recipe)),
        hills_frame: [0.0; 2],
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    };

    // Unedited: chunk `(0, 0, 0)` and coarse bricks at levels `1..=6` hold matter, and `World::cast`
    // hits the non-resident recipe slab at cell `[0, 16, 16]`.
    let base_world = World::new(&spec);
    assert!(base_world.chunk(ChunkKey::new(0, 0, 0)).unwrap().is_some());
    for lvl in 1..=6 {
        assert!(base_world.brick(lvl, ChunkKey::new(0, 0, 0)).is_some(), "unedited level {lvl}");
    }
    let hit0 = base_world
        .cast(None, |_| ChunkLookup::Missing, Vec3::new(-4.0, 8.25, 8.25), Vec3::new(1.0, 0.0, 0.0), 50.0)
        .hit
        .expect("cast hits non-resident recipe slab");
    assert_eq!(hit0.cell, [2, 16, 16]);
    assert_eq!(base_world.piece_at(hit0.cell), None, "recipe layer is not an explicit piece index");

    // 1. Whole-chunk air carving (`override = None`): `World::chunk`, `World::brick` (`1..=6`), and
    //    `World::cast` all see empty air, preserved across `SavedWorld` reload!
    let mut carved_all = SavedWorld::new(spec.clone()).unwrap();
    carved_all.edit_cells(ChunkKey::new(0, 0, 0), None).unwrap();
    let carved_all_reloaded = SavedWorld::from_bytes(&carved_all.to_bytes().unwrap()).unwrap();
    for w in [carved_all.to_world(), carved_all_reloaded.to_world()] {
        assert_eq!(w.chunk(ChunkKey::new(0, 0, 0)).unwrap(), None);
        for lvl in 1..=6 {
            assert_eq!(w.brick(lvl, ChunkKey::new(0, 0, 0)), None, "carved level {lvl} must be None");
        }
        let miss = w.cast(
            None,
            |_| ChunkLookup::Missing,
            Vec3::new(-4.0, 8.25, 8.25),
            Vec3::new(1.0, 0.0, 0.0),
            50.0,
        );
        assert_eq!(miss.hit, None, "cast passes straight through chunk carved to None");

        // Signed `i64` overflow regression at `±MAX_KEY` across all coarse levels `1..=30`.
        for lvl in 1..=30 {
            assert_eq!(w.brick(lvl, ChunkKey::new(MAX_KEY, -MAX_KEY, MAX_KEY)), None);
            assert_eq!(w.brick(lvl, ChunkKey::new(-MAX_KEY, MAX_KEY, -MAX_KEY)), None);
        }
    }

    // 2. Partial tunnel carving + material repaint (`0 -> 1`) + airborne override chunk `(4, 0, 0)`
    //    preserved across reload in both `World::brick` and `World::cast`.
    let mut tunnel_and_repaint = SavedWorld::new(spec).unwrap();
    // Repaint the whole chunk `(0, 0, 0)` to copper (`material = 1`), then carve an `8×8×32` tunnel
    // along `x = 0..31, y = 0..7, z = 0..7` (clearing sub-blocks `[0..2, 0, 0]` at level 1!).
    tunnel_and_repaint.fill_cells([0, 0, 0], [31, 31, 31], Some((8, 1))).unwrap();
    tunnel_and_repaint.fill_cells([0, 0, 0], [31, 7, 7], None).unwrap();
    // Paint an airborne copper block in chunk `(4, 0, 0)` (`x = 128..131, y = 2..5, z = 2..5`) right
    // behind the carved tunnel!
    tunnel_and_repaint.fill_cells([128, 2, 2], [131, 5, 5], Some((8, 1))).unwrap();

    let reloaded = SavedWorld::from_bytes(&tunnel_and_repaint.to_bytes().unwrap()).unwrap();
    let w_edit = tunnel_and_repaint.to_world();
    let w_load = reloaded.to_world();
    for lvl in 1..=6 {
        assert_eq!(w_load.brick(lvl, ChunkKey::new(0, 0, 0)), w_edit.brick(lvl, ChunkKey::new(0, 0, 0)));
    }
    let b1 = w_load.brick(1, ChunkKey::new(0, 0, 0)).expect("level-1 brick");
    // At level 1 (`2` finest cells per brick cell), `y = 0..3, z = 0..3, x = 0..15` was carved to air:
    for bx in 0..16 {
        assert!(!b1.get([bx, 0, 0]), "tunnel cell [{bx}, 0, 0] must be cleared in level-1 brick");
    }
    // Occupied cells at `[0, 8, 8]` (`finest [0, 16, 16]`) were repainted to `material = 1`:
    assert!(b1.get([0, 8, 8]));
    assert_eq!(b1.materials[sub_index([0, 8, 8])], 1, "sub-block material updated from 0 to 1");

    // Ray along the carved tunnel (`y = 2.25` m -> cell `4`, `z = 2.25` m -> cell `4`) passes right
    // through chunk `(0, 0, 0)` and hits the airborne override block in chunk `(4, 0, 0)` at `x = 128`!
    let through = w_load
        .cast(None, |_| ChunkLookup::Missing, Vec3::new(-4.0, 2.25, 2.25), Vec3::new(1.0, 0.0, 0.0), 200.0)
        .hit
        .expect("ray passes through carved tunnel to hit airborne override chunk");
    assert_eq!(through.cell, [128, 4, 4]);
}

#[test]
fn voxelise_for_occupancy_builds_static_ray_world_and_enforces_chunk_cap() {
    use cav_core::voxel::Aabb;
    let spec = WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![concrete()],
        pieces: vec![PieceSpec {
            label: "wall".into(),
            material: 0,
            kind: PieceKind::Box { centre: [0.0, 0.0, 0.0], size: [4.0, 0.5, 4.0] },
        }],
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::default(),
        recipe: None,
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    };
    let w = World::new(&spec);
    let (occ, chunks) = w.voxelise_for_occupancy(None, MAX_ACOUSTIC_CHUNKS).unwrap();
    assert!(!chunks.is_empty());
    let hit = occ.cast(Vec3::new(0.0, -3.0, 0.0), Vec3::Y, 10.0).hit;
    assert!(hit.is_some(), "voxelised wall must block beam along +Y");

    let empty_focus = Aabb::new(Vec3::new(20.0, 20.0, 20.0), Vec3::new(25.0, 25.0, 25.0));
    let (_, empty_chunks) = w.voxelise_for_occupancy(Some(&empty_focus), MAX_ACOUSTIC_CHUNKS).unwrap();
    assert!(empty_chunks.is_empty());

    assert!(w.voxelise_for_occupancy(None, 0).is_err(), "max_chunks = 0 must refuse non-empty world");
}

#[test]
fn cut_tau_px_defaults_to_one_pixel_and_honours_controls() {
    let default_lod = LodSpec::default();
    assert_eq!(default_lod.error_px, 4.0, "legacy RON error_px field remains 4.0");
    assert_eq!(default_lod.cut_error_px, None);
    assert_eq!(default_lod.cut_tau_px(), DEFAULT_CUT_ERROR_PX);
    assert_eq!(default_lod.cut_tau_px(), 1.0);

    for scene_name in ["town", "stress-1e10", "thin3d"] {
        let scene = crate::load(scene_name).expect(scene_name);
        let lod = scene.world.as_ref().expect("world").lod;
        assert_eq!(lod.cut_tau_px(), 1.0, "{scene_name}: cut_tau_px must default to 1.0 px");
        assert!(
            scene.to_ron().contains("error_px: 4.0") && !scene.to_ron().contains("cut_error_px"),
            "{scene_name}: serialized RON must stay untouched when cut_error_px is None"
        );
    }

    // Explicit `error_px` override away from 4.0 (legacy test overrides) and explicit `cut_error_px`.
    assert_eq!(LodSpec { error_px: 16.0, cut_error_px: None }.cut_tau_px(), 16.0);
    let four_px = LodSpec { error_px: 4.0, cut_error_px: Some(4.0) };
    assert_eq!(four_px.cut_tau_px(), 4.0);
    assert!(four_px.cut_tau_px() > 1.0, "control: 4 px override exceeds 1.0 px ceiling");

    // Validation rejects out-of-range `cut_error_px`.
    for bad in [0.25, 100.0, f64::NAN] {
        let mut s = crate::dev::world_box();
        s.world.as_mut().unwrap().lod.cut_error_px = Some(bad);
        let err = s.validate().expect_err("out-of-range cut_error_px must fail").0;
        assert!(err.starts_with("world.lod.cut_error_px"), "{err}");
    }
}

#[test]
fn sway_cache_and_world_hash_are_bit_identical() {
    use cav_core::time::Time;

    for scene_name in ["alpine-valley", "town"] {
        let scene = crate::load(scene_name).expect(scene_name);
        let w = scene.world.as_ref().expect("world");
        let ref_text = {
            let densities: Vec<u64> = w.materials.iter().map(|m| m.density.to_bits()).collect();
            let frame = (w.hills_frame != [0.0; 2]).then_some(w.hills_frame);
            if w.prefabs.is_empty() && w.instances.is_empty() {
                match (&w.recipe, frame) {
                    (None, None) => {
                        serde_json::to_string(&(w.pitch, w.supersample, w.origin, densities, &w.pieces))
                    }
                    (Some(r), None) => serde_json::to_string(&(
                        w.pitch,
                        w.supersample,
                        w.origin,
                        densities,
                        &w.pieces,
                        r.recipe().to_bytes(),
                    )),
                    (None, Some(f)) => {
                        serde_json::to_string(&(w.pitch, w.supersample, w.origin, densities, &w.pieces, f))
                    }
                    (Some(r), Some(f)) => serde_json::to_string(&(
                        w.pitch,
                        w.supersample,
                        w.origin,
                        densities,
                        &w.pieces,
                        r.recipe().to_bytes(),
                        f,
                    )),
                }
            } else {
                let mat_labels: Vec<&str> = w.materials.iter().map(|m| m.label.as_str()).collect();
                let resolved_prefabs: std::collections::BTreeMap<&str, super::PrefabSpec> = w
                    .instances
                    .iter()
                    .filter_map(|inst| {
                        super::prefab::load_prefab(&inst.prefab, &w.prefabs)
                            .ok()
                            .map(|spec| (inst.prefab.as_str(), spec))
                    })
                    .collect();
                let recipe_bytes = w.recipe.as_ref().map(|r| r.recipe().to_bytes());
                serde_json::to_string(&(
                    w.pitch,
                    w.supersample,
                    w.origin,
                    densities,
                    mat_labels,
                    &w.pieces,
                    recipe_bytes,
                    frame,
                    &w.prefabs,
                    resolved_prefabs,
                    &w.instances,
                ))
            }
            .unwrap()
        };
        let expected_hash = ref_text
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        assert_eq!(
            w.hash(),
            expected_hash,
            "{scene_name}: streaming FnvWriter hash must match String JSON hash"
        );
    }

    let alpine = crate::load("alpine-valley").expect("alpine-valley");
    let rig = alpine.bodies.iter().find_map(|b| b.rig.as_ref()).expect("alpine swaying tree rig");
    let c1 = rig.compiled().expect("first compiled");
    let c2 = rig.compiled().expect("cached compiled");
    let t = Time::from_seconds(1.25);
    for (p1, p2) in c1.transforms(t).into_iter().zip(c2.transforms(t)) {
        assert_eq!(p1.position.to_array().map(f64::to_bits), p2.position.to_array().map(f64::to_bits));
        assert_eq!(
            [p1.rotation.x, p1.rotation.y, p1.rotation.z, p1.rotation.w].map(f64::to_bits),
            [p2.rotation.x, p2.rotation.y, p2.rotation.z, p2.rotation.w].map(f64::to_bits),
        );
    }
}

fn fnv1a_bytes(h: &mut u64, bytes: &[u8]) {
    const PRIME: u64 = 0x0100_0000_01b3;
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(PRIME);
    }
}

fn hash_chunk_cells(h: &mut u64, cells: &ChunkCells) {
    fnv1a_bytes(h, &cells.key.x.to_le_bytes());
    fnv1a_bytes(h, &cells.key.y.to_le_bytes());
    fnv1a_bytes(h, &cells.key.z.to_le_bytes());
    fnv1a_bytes(h, &(cells.palette.len() as u64).to_le_bytes());
    fnv1a_bytes(h, &cells.palette);
    fnv1a_bytes(h, &(cells.leaves.len() as u64).to_le_bytes());
    for leaf in &cells.leaves {
        fnv1a_bytes(h, &leaf.key.to_le_bytes());
        fnv1a_bytes(h, &[leaf.level, leaf.count, leaf.material]);
    }
}

fn hash_brick(h: &mut u64, brick: &Brick) {
    fnv1a_bytes(h, &[brick.level]);
    fnv1a_bytes(h, &brick.key.x.to_le_bytes());
    fnv1a_bytes(h, &brick.key.y.to_le_bytes());
    fnv1a_bytes(h, &brick.key.z.to_le_bytes());
    fnv1a_bytes(h, &brick.mask.to_le_bytes());
    fnv1a_bytes(h, &brick.materials);
    fnv1a_bytes(h, &(brick.bits.len() as u64).to_le_bytes());
    for &w in &brick.bits {
        fnv1a_bytes(h, &w.to_le_bytes());
    }
    hash_chunk_cells(h, &brick.cells);
}

fn unique_parent_keys(keys: &[ChunkKey], shift: u32, max_len: usize) -> Vec<ChunkKey> {
    let div = 1i64 << shift;
    let mut out = Vec::new();
    for &k in keys {
        let pk = ChunkKey::new(k.x.div_euclid(div), k.y.div_euclid(div), k.z.div_euclid(div));
        if !out.contains(&pk) {
            out.push(pk);
            if out.len() >= max_len {
                break;
            }
        }
    }
    out
}

#[test]
#[ignore = "paired Wave 8A release CPU microbenchmark"]
fn bench_opt_wave8a_world_voxelisation() {
    use std::hint::black_box;
    use std::time::Instant;

    for scene_name in ["alpine-valley", "aegean-village"] {
        let scene = crate::load(scene_name).expect(scene_name);
        let world_spec = scene.world.as_ref().expect("world");

        // 1. validate() + World::new()
        let iters = 5usize;
        let mut val_times_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            world_spec.validate().expect("valid world");
            val_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        val_times_ms.sort_by(f64::total_cmp);

        let mut new_times_ms = Vec::with_capacity(iters);
        let mut world_opt = None;
        for _ in 0..iters {
            let t0 = Instant::now();
            let w = World::new(black_box(world_spec));
            new_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            world_opt = Some(w);
        }
        new_times_ms.sort_by(f64::total_cmp);
        let world = world_opt.unwrap();

        // 2. Pick representative building-rich L0 keys (overlapping prefab instances)
        let mut bld_l0 = Vec::new();
        if let Some(pidx) = world.prefab_index() {
            for inst in pidx.instances() {
                let b = inst.bounds();
                let (lo, hi) = world.grid().bricks_of(0, &b);
                let mid = ChunkKey::new((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z);
                if !bld_l0.contains(&mid)
                    && world.chunk(mid).ok().flatten().is_some_and(|c| !c.tree.leaves.is_empty())
                {
                    bld_l0.push(mid);
                    if bld_l0.len() >= 8 {
                        break;
                    }
                }
            }
        }
        let bld_l1 = unique_parent_keys(&bld_l0, 1, 4);
        let bld_l2 = unique_parent_keys(&bld_l0, 2, 4);

        // 3. Pick representative forest-rich L0 keys (from Forest layers, outside prefabs)
        let mut for_l0 = Vec::new();
        if let (Some(recipe_spec), Some(generator)) = (&world_spec.recipe, world.generator()) {
            let mut candidates = Vec::new();
            for (layer, solid) in recipe_spec.recipe().layers.iter().zip(generator.solids()) {
                if !matches!(layer, CoreLayer::Forest { .. }) {
                    continue;
                }
                let sb = solid.bounds();
                let (lo, hi) = world.grid().bricks_of(0, &sb);
                let step_x = ((hi.x - lo.x) / 4).max(1);
                let step_y = ((hi.y - lo.y) / 4).max(1);
                let mid_z = (lo.z + hi.z) / 2;
                let mut y = lo.y + step_y;
                while y <= hi.y && candidates.len() < 64 {
                    let mut x = lo.x + step_x;
                    while x <= hi.x && candidates.len() < 64 {
                        for z in (lo.z.max(mid_z - 1))..=(hi.z.min(mid_z + 2)) {
                            let k = ChunkKey::new(x, y, z);
                            let cbox = world.grid().chunk_box(k);
                            let has_prefab =
                                world.prefab_index().is_some_and(|p| p.any_overlapping(&cbox, None));
                            if !has_prefab && !candidates.contains(&k) {
                                candidates.push(k);
                            }
                        }
                        x += step_x;
                    }
                    y += step_y;
                }
            }
            for k in candidates {
                if let Ok(Some(c)) = world.chunk(k)
                    && c.tree.leaves.len() > 64
                    && c.palette.len() >= 3
                {
                    for_l0.push(k);
                    if for_l0.len() >= 8 {
                        break;
                    }
                }
            }
        }
        let for_l1 = unique_parent_keys(&for_l0, 1, 4);
        let for_l2 = unique_parent_keys(&for_l0, 2, 4);

        // Warmup TreeCache & measure L0 / L1 / L2 + compute exact FNV-1a digests
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        let mut bld_digest = FNV_OFFSET;
        let mut for_digest = FNV_OFFSET;

        let reps = 3usize;

        let t_bld0 = Instant::now();
        for r in 0..reps {
            for &k in &bld_l0 {
                if let Some(c) = world.chunk(black_box(k)).unwrap() {
                    let cells = ChunkCells::of(&c);
                    if r == 0 {
                        hash_chunk_cells(&mut bld_digest, &cells);
                    }
                    black_box(cells);
                }
            }
        }
        let bld_l0_ms = (t_bld0.elapsed().as_secs_f64() * 1000.0) / (reps * bld_l0.len().max(1)) as f64;

        let t_bld1 = Instant::now();
        for r in 0..reps {
            for &k in &bld_l1 {
                if let Some(b) = world.brick(1, black_box(k)) {
                    if r == 0 {
                        hash_brick(&mut bld_digest, &b);
                    }
                    black_box(b);
                }
            }
        }
        let bld_l1_ms = (t_bld1.elapsed().as_secs_f64() * 1000.0) / (reps * bld_l1.len().max(1)) as f64;

        let t_bld2 = Instant::now();
        for r in 0..reps {
            for &k in &bld_l2 {
                if let Some(b) = world.brick(2, black_box(k)) {
                    if r == 0 {
                        hash_brick(&mut bld_digest, &b);
                    }
                    black_box(b);
                }
            }
        }
        let bld_l2_ms = (t_bld2.elapsed().as_secs_f64() * 1000.0) / (reps * bld_l2.len().max(1)) as f64;

        let t_for0 = Instant::now();
        for r in 0..reps {
            for &k in &for_l0 {
                if let Some(c) = world.chunk(black_box(k)).unwrap() {
                    let cells = ChunkCells::of(&c);
                    if r == 0 {
                        hash_chunk_cells(&mut for_digest, &cells);
                    }
                    black_box(cells);
                }
            }
        }
        let for_l0_ms = (t_for0.elapsed().as_secs_f64() * 1000.0) / (reps * for_l0.len().max(1)) as f64;

        let t_for1 = Instant::now();
        for r in 0..reps {
            for &k in &for_l1 {
                if let Some(b) = world.brick(1, black_box(k)) {
                    if r == 0 {
                        hash_brick(&mut for_digest, &b);
                    }
                    black_box(b);
                }
            }
        }
        let for_l1_ms = (t_for1.elapsed().as_secs_f64() * 1000.0) / (reps * for_l1.len().max(1)) as f64;

        let t_for2 = Instant::now();
        for r in 0..reps {
            for &k in &for_l2 {
                if let Some(b) = world.brick(2, black_box(k)) {
                    if r == 0 {
                        hash_brick(&mut for_digest, &b);
                    }
                    black_box(b);
                }
            }
        }
        let for_l2_ms = (t_for2.elapsed().as_secs_f64() * 1000.0) / (reps * for_l2.len().max(1)) as f64;

        eprintln!(
            "WAVE8A_BENCH scene={scene_name} validate_med_ms={:.3} world_new_med_ms={:.3} \
             bld_n=({},{},{}) bld_ms=({:.3},{:.3},{:.3}) bld_fnv1a=0x{bld_digest:016x} \
             for_n=({},{},{}) for_ms=({:.3},{:.3},{:.3}) for_fnv1a=0x{for_digest:016x}",
            val_times_ms[iters / 2],
            new_times_ms[iters / 2],
            bld_l0.len(),
            bld_l1.len(),
            bld_l2.len(),
            bld_l0_ms,
            bld_l1_ms,
            bld_l2_ms,
            for_l0.len(),
            for_l1.len(),
            for_l2.len(),
            for_l0_ms,
            for_l1_ms,
            for_l2_ms,
        );
        eprintln!("WAVE8A_KEYS scene={scene_name} bld_l0={bld_l0:?} for_l0={for_l0:?}");
    }
}

#[test]
fn prefab_deduplication_shares_compiled_arc_across_identical_palettes() {
    use std::collections::{BTreeMap, HashSet};

    for (scene_name, min_instances) in [("alpine-valley", 100usize), ("aegean-village", 100)] {
        let scene = crate::load(scene_name).expect(scene_name);
        let world_spec = scene.world.as_ref().expect("world");
        let world = World::new(world_spec);
        let pidx = world.prefab_index().expect("prefab index");
        let instances = pidx.instances();
        assert!(instances.len() >= min_instances, "{scene_name}: expected >= {min_instances} instances");

        let expected_unique: HashSet<(&str, &BTreeMap<String, String>)> =
            world_spec.instances.iter().map(|i| (i.prefab.as_str(), &i.palette)).collect();
        let unique_ptrs: HashSet<usize> =
            instances.iter().map(|i| Arc::as_ptr(i.compiled()) as usize).collect();
        assert_eq!(
            unique_ptrs.len(),
            expected_unique.len(),
            "{scene_name}: expected 1 CompiledPrefab per unique (prefab, palette) across {} instances",
            instances.len(),
        );
    }

    // Identical palette shares Arc::ptr_eq; distinct palette allocates distinct CompiledPrefab.
    let alpine = crate::load("alpine-valley").unwrap();
    let alpine_ws = alpine.world.as_ref().unwrap();
    let alpine_w = World::new(alpine_ws);
    let a_idx = alpine_w.prefab_index().unwrap().instances();
    let sw = alpine_ws.instances.iter().position(|i| i.label == "castle_bastion_sw").unwrap();
    let nw = alpine_ws.instances.iter().position(|i| i.label == "castle_bastion_nw").unwrap();
    assert!(Arc::ptr_eq(a_idx[sw].compiled(), a_idx[nw].compiled()));

    let aegean = crate::load("aegean-village").unwrap();
    let aegean_ws = aegean.world.as_ref().unwrap();
    let aegean_w = World::new(aegean_ws);
    let g_idx = aegean_w.prefab_index().unwrap().instances();
    let tw = aegean_ws.instances.iter().position(|i| i.label == "taverna west").unwrap();
    let te = aegean_ws.instances.iter().position(|i| i.label == "taverna east").unwrap();
    let tp = aegean_ws.instances.iter().position(|i| i.label == "taverna platia").unwrap();
    assert!(Arc::ptr_eq(g_idx[tw].compiled(), g_idx[te].compiled()));
    assert!(!Arc::ptr_eq(g_idx[tw].compiled(), g_idx[tp].compiled()));
}

#[test]
fn alpine_and_aegean_building_and_forest_chunks_match_brute_force_and_tone_parity() {
    use cav_core::recipe::sample_coordinate;

    for (scene_name, bld_key, for_key) in [
        ("alpine-valley", ChunkKey::new(-3, 4, 0), ChunkKey::new(-12, -12, 3)),
        ("aegean-village", ChunkKey::new(0, 3, 2), ChunkKey::new(-7, -1, 2)),
    ] {
        let scene = crate::load(scene_name).expect(scene_name);
        let world_spec = scene.world.as_ref().expect("world");
        let world = World::new(world_spec);

        // Building chunk: verify generated_chunk (PrefabLocalMaterialSolid + Cover::Inside + TLS cache)
        // matches uncached per-cell evaluation across all_pieces().
        let bld_chunk = world.generated_chunk(bld_key).unwrap().expect("non-empty building chunk");
        let got_cells = ChunkCells::of(&bld_chunk).materials();
        let grid = world.grid();
        let cbox = grid.chunk_box(bld_key).grown(grid.pitch * 2.0);
        let all_pieces = world.all_pieces();
        let near_pieces: Vec<_> =
            all_pieces.into_iter().filter(|pc| pc.solid.bounds().overlaps(&cbox)).collect();
        let mut expected_cells = vec![0u8; cav_core::voxel::world::CHUNK_CELLS];
        for z in 0..cav_core::voxel::world::CHUNK_SIDE {
            for y in 0..cav_core::voxel::world::CHUNK_SIDE {
                for x in 0..cav_core::voxel::world::CHUNK_SIDE {
                    let p = Vec3::new(
                        sample_coordinate(grid.origin.x, grid.pitch, bld_key.x * 32 + i64::from(x), 0, 1),
                        sample_coordinate(grid.origin.y, grid.pitch, bld_key.y * 32 + i64::from(y), 0, 1),
                        sample_coordinate(grid.origin.z, grid.pitch, bld_key.z * 32 + i64::from(z), 0, 1),
                    );
                    if let Some(piece) = near_pieces.iter().find(|pc| pc.solid.contains(p)) {
                        expected_cells[cav_core::voxel::world::cell_index([x, y, z])] =
                            piece.material.saturating_add(1);
                    }
                }
            }
        }
        assert_eq!(got_cells, expected_cells, "{scene_name}: building L0 chunk parity failed");

        // Forest chunk: verify Generator::chunk matches Generator::raster_chunk (3-tone point cache parity).
        let generator = world.generator().expect("generator");
        let fast_for = generator.chunk(grid, for_key).unwrap().expect("non-empty forest chunk");
        let (raster_counts, raster_mats) = generator.raster_chunk(grid, for_key).unwrap();
        let fast_cells = ChunkCells::of(&fast_for).materials();
        let expected_for: Vec<u8> = raster_counts
            .into_iter()
            .zip(raster_mats)
            .map(|(c, m)| if c > 0 { m.saturating_add(1) } else { 0 })
            .collect();
        assert_eq!(fast_cells, expected_for, "{scene_name}: forest L0 chunk parity failed");
    }

    // Smoke-check tree-arboretum and lighting-plaza world construction + chunk parity.
    for extra in ["tree-arboretum", "lighting-plaza"] {
        let scene = crate::load(extra).expect(extra);
        let ws = scene.world.as_ref().expect("world");
        ws.validate().expect("valid world");
        let w = World::new(ws);
        let k = ChunkKey::new(0, 0, 0);
        if let Some(g) = w.generator()
            && let Some(c) = g.chunk(w.grid(), k).unwrap()
        {
            let (rc, rm) = g.raster_chunk(w.grid(), k).unwrap();
            let expected: Vec<u8> = rc
                .into_iter()
                .zip(rm)
                .map(|(cnt, m)| if cnt > 0 { m.saturating_add(1) } else { 0 })
                .collect();
            assert_eq!(ChunkCells::of(&c).materials(), expected, "{extra}: L0 chunk parity");
        }
    }
}
