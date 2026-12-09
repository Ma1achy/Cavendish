//! The layered read of one body, measured end to end (`docs/research/paper-worldread.md`; the
//! criteria are `docs/research/paper-worldread/CRITERIA.md`, committed before anything was
//! measured).
//!
//! A body is voxelised as cut cells (`voxelise_cut`) and read through AION-10's flight
//! (`cav_core::forward::Reader`, Gauss order 6 on panels of at most 0.4 s, the benchmark's rule, so
//! the quadrature's own error cancels in a difference) in these ways, each against the same flight's
//! read of the polyhedral closed form of the same mesh:
//!
//! - `Second` and `Centroid`, the budget table's rows;
//! - `Pieces`: each cut cell within `reach` cells of an arm point by its exact clipped piece,
//!   beyond it by its moments, with the piece's octupole (`oct`) or without it, and the ledger of
//!   what that leaves out (`TreeBody::ledger`);
//! - **root moments**: the whole body as one point with the tree's root moments to the monopole, the
//!   quadrupole or the octupole, and the omitted-order bound (`moments_bound`, `A_l = M r^l` with `r`
//!   the farthest vertex from the centre of mass, the rule of `cav-sim`'s `ExactBody`);
//! - the **layered read** `layered(tau)`: root octupole where its bound is at most `tau`, else the
//!   `Pieces` read (with octupole) at the least reach of the ladder whose ledger is at most `tau`,
//!   else every cell exact.
//!
//! Frames: metres, the body's frame is the world's, centred on the middle of the body's box (the
//! paper's five bodies: the origin of their fixtures; the ten shapes: the study's frame, largest
//! extent 1 m, centred), the towers' lower launch point level with the origin at the horizontal
//! distances asked. Phases in radians; the gradiometer is `lower − upper`.
//!
//! The data-writing test is ignored (minutes to an hour): it writes one JSON line a record to
//! `docs/research/paper-worldread/data/<name>.jsonl`. Environment: `CAV_WORLDREAD_BODIES` (comma
//! list, default the paper's five), `CAV_WORLDREAD_MESHES` (a directory of
//! `<name>/triangles.npy`, from `docs/research/paper-worldread/export_meshes.py`; the meshes are
//! never committed), `CAV_WORLDREAD_OUT` (the file's name stem), `CAV_WORLDREAD_THREADS` (workers; one for a body
//! whose pieces are large, else memory runs out).

use cav_core::Vec3;
use cav_core::forward::{Instrument, Quadrature, Reader, Reading, Sign, Source};
use cav_core::polyhedral::Faceted;
use cav_core::time::Time;
use cav_core::voxel::cut::{PieceSolid, Representation, Weight, piece_solids, voxelise_cut};
use cav_core::voxel::kernel::{TreeBody, moments_bound, octupole_difference, quadrupole_difference};
use cav_core::voxel::mesh::Mesh;
use cav_core::voxel::shape::Shape;
use cav_core::voxel::{Budget, Grid, Moments, VoxTree};
use oracle::fixture;
use std::fmt::Write as _;

/// Kilograms per cubic metre, every body.
const DENSITY: f64 = 2700.0;
/// The paper's five bodies (fixtures), then the ten shapes (meshes from `CAV_WORLDREAD_MESHES`).
const PAPER: [&str; 5] = ["cube_aligned", "cube", "icosahedron", "plate", "sphere"];
/// The benchmark's three directions, made horizontal.
const DIRECTIONS: [[f64; 3]; 3] = [[1.0, 0.2, -0.3], [-0.4, 1.0, 0.1], [0.3, -0.5, -1.0]];
/// The benchmark's four lattice placements (fractions of a cell along x, y, z).
const PLACEMENTS: [[f64; 3]; 4] =
    [[0.85, 0.39, 0.15], [0.96, 0.39, 0.85], [0.15, 0.21, 0.25], [0.16, 0.62, 0.41]];
/// The reaches tried, in cells; `f64::INFINITY` is every cut cell exact.
const REACHES: [f64; 6] = [0.0, 3.0, 6.0, 12.0, 24.0, f64::INFINITY];
/// The tolerances the layered read is asked for, radians.
const TAUS: [f64; 4] = [1e-4, 1e-6, 1e-8, 1e-10];

type Zero = fn(Time) -> Vec3;
fn zero(_: Time) -> Vec3 {
    Vec3::ZERO
}

/// One body: its closed form, its mesh and the numbers the read needs.
struct Body {
    name: String,
    faceted: Faceted,
    mesh: Mesh,
    triangles: usize,
    /// The mesh's vertices, metres.
    vertices: Vec<Vec3>,
    /// Its mass, kg.
    mass: f64,
    /// Farthest vertex from the origin, metres: arms 5 m or more from it stay outside.
    radius: f64,
    /// Farthest vertex from the centre of mass, metres.
    reach: f64,
    /// The body's largest extent, metres.
    extent: f64,
}

fn soup(flat: &[f64]) -> Vec<[Vec3; 3]> {
    flat.chunks(9).map(|t| [0, 3, 6].map(|k| Vec3::new(t[k], t[k + 1], t[k + 2]))).collect()
}

fn load(name: &str) -> Body {
    let flat = if PAPER.contains(&name) {
        fixture(&format!("paper/polyhedral/{name}/triangles.npy"))
    } else {
        let dir = std::env::var("CAV_WORLDREAD_MESHES")
            .unwrap_or_else(|_| panic!("{name}: set CAV_WORLDREAD_MESHES to the exported meshes"));
        cav_core::npy::read(&std::path::Path::new(&dir).join(name).join("triangles.npy"))
            .unwrap_or_else(|why| panic!("mesh {name}: {why}"))
    };
    let soup = soup(&flat);
    let mut vertices: Vec<Vec3> = Vec::new();
    let mut index = std::collections::HashMap::new();
    let triangles: Vec<[u32; 3]> = soup
        .iter()
        .map(|t| {
            t.map(|v| {
                *index.entry(v.to_array().map(f64::to_bits)).or_insert_with(|| {
                    vertices.push(v);
                    (vertices.len() - 1) as u32
                })
            })
        })
        .collect();
    let faceted = Faceted::new(&soup).expect("a closed solid");
    let moments = faceted.moments(DENSITY);
    let (mut lo, mut hi) = (
        Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for v in &vertices {
        lo = Vec3::new(lo.x.min(v.x), lo.y.min(v.y), lo.z.min(v.z));
        hi = Vec3::new(hi.x.max(v.x), hi.y.max(v.y), hi.z.max(v.z));
    }
    let extent = (hi - lo).to_array().into_iter().fold(0.0, f64::max);
    let radius = vertices.iter().map(|v| v.length()).fold(0.0, f64::max);
    let reach = vertices.iter().map(|v| (*v - moments.centre).length()).fold(0.0, f64::max)
        * (1.0 + 4.0 * f64::EPSILON);
    Body {
        name: name.to_string(),
        faceted,
        vertices: vertices.clone(),
        mesh: Mesh::new(vertices, triangles).expect("a mesh"),
        triangles: soup.len(),
        mass: moments.mass,
        radius,
        reach,
        extent,
    }
}

/// The lattice of pitch `h` about `shape`, its origin `placement` cells into a cell, two cells more
/// on every side, sampled 4 times a cell.
fn lattice(shape: &dyn Shape, h: f64, placement: [f64; 3]) -> Grid {
    let mut grid = Grid::around(shape.bounds().grown(2.0 * h), h, 4).unwrap();
    let o = grid.origin;
    let snap = |x: f64, f: f64| ((x / h).floor() + f) * h;
    grid.origin = Vec3::new(snap(o.x, placement[0]), snap(o.y, placement[1]), snap(o.z, placement[2]));
    grid
}

/// The comparison's rule: the benchmark's.
fn reader() -> Reader {
    Reader::new(Instrument { quadrature: Quadrature::Gauss { order: 6, panel: 0.4 }, ..Instrument::aion10() })
}

fn gradiometer(r: Reading) -> f64 {
    r.gradiometer(Sign::LowerMinusUpper)
}

/// The closed form of the whole mesh as a source.
struct Whole<'a>(&'a Faceted);

impl Source for Whole<'_> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _time: Time) -> [f64; 2] {
        let at = Vec3::ZERO - tower;
        heights.map(|h| {
            self.0.difference(DENSITY, [-at.x, -at.y], h + lower - at.z, h + upper - at.z, lower - upper)
        })
    }
}

/// The whole body as one point with its root moments to `order` (0: the monopole at the centre of
/// mass; 2: and the quadrupole; 3: and the octupole), or the bound on what the orders past it leave
/// out (`bound`; `late` counts the first omitted order that many too high: a control).
struct Root {
    moments: Moments,
    order: usize,
    reach: f64,
    bound: bool,
    late: usize,
}

impl Source for Root {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _time: Time) -> [f64; 2] {
        let at = self.moments.centre - tower;
        let m = &self.moments;
        heights.map(|h| {
            let (below, above) = (h + lower - at.z, h + upper - at.z);
            let across = [-at.x, -at.y];
            if self.bound {
                let first = match self.order {
                    0 | 1 => 2,
                    2 => 3,
                    _ => 4,
                } + self.late;
                return moments_bound(m.mass, self.reach, first, across, below, above);
            }
            let second = if self.order >= 2 { m.second } else { [0.0; 6] };
            let mut sum = quadrupole_difference(m.mass, &second, across, below, above, lower - upper);
            if self.order >= 3 {
                sum += octupole_difference(&m.third, across, below, above);
            }
            sum
        })
    }
}

/// Everything about one body on one lattice that a read needs.
struct Lattice {
    tree: VoxTree,
    /// The cut cells' exact pieces; `None` where the engine declines them (more than
    /// `MAX_PIECE_TRIANGLES` triangles at this pitch), when only `Second`, `Centroid` and the root read.
    solids: Option<Vec<PieceSolid>>,
}

fn build(body: &Body, h: f64, placement: [f64; 3]) -> Lattice {
    let unbounded = Budget { work: u64::MAX, ..Budget::DEFAULT };
    let tree =
        voxelise_cut(&body.mesh, &lattice(&body.mesh, h, placement), Weight::Density(DENSITY), 0, unbounded)
            .expect("voxelised");
    let solids = match piece_solids(&body.mesh, &tree) {
        Ok(solids) => Some(solids),
        Err(e) if e.0.contains("more than") => None,
        Err(e) => panic!("pieces: {e:?}"),
    };
    Lattice { tree, solids }
}

fn pieces(l: &Lattice, reach: f64, octupole: bool) -> TreeBody<Zero> {
    TreeBody::with_pieces_within(&l.tree, l.solids.clone().expect("pieces"), reach, octupole, zero as Zero)
}

fn root(l: &Lattice, body: &Body, order: usize, bound: bool, late: usize) -> Root {
    Root { moments: l.tree.body(), order, reach: body.reach, bound, late }
}

/// The gradiometer's bound from a ledger or bound source: the two interferometers' added.
fn bound_of(reader: &Reader, tower: Vec3, ledger: &dyn Source) -> f64 {
    let r = reader.read(tower, ledger, 10.0);
    r.lower.abs() + r.upper.abs()
}

/// What the layered read chose and what it read.
struct Layered {
    /// 0 root octupole, 1 `Pieces`.
    kind: u8,
    /// The gradiometer phase, rad.
    phase: f64,
}

/// One rung of the ladder: the `Pieces` read (with octupole) at one reach.
type Ladder = Vec<(f64, TreeBody<Zero>)>;

fn ladder(l: &Lattice) -> Ladder {
    REACHES.iter().map(|&r| (r, pieces(l, r, true))).collect()
}

/// The layered read for `tolerance` at `tower`: the root octupole where its bound is at most the
/// tolerance, else the least reach of [`REACHES`] whose ledger is, else every cell exact. The
/// bounds are read as they are needed, so this is the read's whole cost.
fn layered(
    reader: &Reader,
    l: &Lattice,
    ladder: &Ladder,
    body: &Body,
    tower: Vec3,
    tolerance: f64,
) -> Layered {
    let bound = bound_of(reader, tower, &root(l, body, 3, true, 0));
    if bound <= tolerance {
        let phase = gradiometer(reader.read(tower, &root(l, body, 3, false, 0), 10.0));
        return Layered { kind: 0, phase };
    }
    for (_, tree_body) in &ladder[..ladder.len() - 1] {
        let ledger = bound_of(reader, tower, &tree_body.ledger().expect("a Pieces body has a ledger"));
        if ledger <= tolerance {
            let phase = gradiometer(reader.read(tower, tree_body, 10.0));
            return Layered { kind: 1, phase };
        }
    }
    let (_, all) = ladder.last().expect("a ladder");
    Layered { kind: 1, phase: gradiometer(reader.read(tower, all, 10.0)) }
}

/// A tower's lower launch point: horizontal distance `d` from the origin along direction
/// `direction`.
fn tower(d: f64, direction: usize) -> Vec3 {
    let h = Vec3::new(DIRECTIONS[direction][0], DIRECTIONS[direction][1], 0.0);
    h * (d / h.length())
}

/// The body's horizontal extent along `direction` from the origin: the arm at that distance plus
/// the clearance asked has the body's nearest surface point that far from it.
fn support(body: &Body, direction: usize) -> f64 {
    let u = tower(1.0, direction);
    body.vertices.iter().map(|v| v.x * u.x + v.y * u.y).fold(f64::NEG_INFINITY, f64::max)
}

/// One record, as a JSON line.
fn record(fields: &[(&str, String)]) -> String {
    let mut out = String::from("{");
    for (i, (k, v)) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{k}\":{v}");
    }
    out.push('}');
    out
}

fn text(s: &str) -> String {
    format!("\"{s}\"")
}

fn num(x: f64) -> String {
    if x.is_infinite() { "\"inf\"".into() } else { format!("{x:e}") }
}

/// The clearances of the near family, metres: how far the arms pass from the body's surface
/// (measured along the tower's direction from the origin, so the body's horizontal extent in that
/// direction), from within a few cells of it to a metre.
const CLEARANCES: [f64; 4] = [0.03, 0.1, 0.3, 1.0];
/// The distances of the far family, metres from the origin.
const FAR: [f64; 3] = [5.0, 10.0, 30.0];

/// A tower of the study: `(label, family, horizontal distance from the origin, m, clearance, m)`.
/// Family `"budget"` is the benchmark's 1.5 m (the paper's five bodies only), `"near"` the
/// clearances, `"far"` the distances; the distance and clearance depend on the direction.
fn towers(body: &Body, direction: usize) -> Vec<(&'static str, f64, f64)> {
    let mut out = Vec::new();
    if PAPER.contains(&body.name.as_str()) {
        out.push(("budget", 1.5, 1.5 - support(body, direction)));
    }
    for c in CLEARANCES {
        out.push(("near", support(body, direction) + c, c));
    }
    for d in FAR {
        out.push(("far", d, d - support(body, direction)));
    }
    out
}

/// Accuracy: every variant at every tower on one lattice, as JSON lines. The layered read's
/// choices and phases are taken from the bounds and phases read for the rest (the same numbers the
/// read itself would find: [`layered`] is timed separately).
fn accuracy(body: &Body, h: f64, p: usize, directions: usize) -> Vec<String> {
    let reader = reader();
    let l = build(body, h, PLACEMENTS[p]);
    let (cuts, leaves) = (l.tree.cuts.len(), l.tree.leaves.len());
    let mut out = Vec::new();
    let second = TreeBody::read_as(&l.tree, Representation::Second, zero as Zero);
    let centroid = TreeBody::read_as(&l.tree, Representation::Centroid, zero as Zero);
    let have = l.solids.is_some();
    let rungs: Vec<(f64, TreeBody<Zero>, TreeBody<Zero>)> = if have {
        REACHES.iter().map(|&r| (r, pieces(&l, r, false), pieces(&l, r, true))).collect()
    } else {
        out.push(record(&[
            ("body", text(&body.name)),
            ("h", num(h)),
            ("p", p.to_string()),
            ("variant", text("nopieces")),
            ("cuts", cuts.to_string()),
        ]));
        Vec::new()
    };
    for direction in 0..directions {
        for (family, d, clearance) in towers(body, direction) {
            let t = tower(d, direction);
            let want = gradiometer(reader.read(t, &Whole(&body.faceted), 10.0));
            let common = |variant: &str, extra: &[(&str, String)], got: f64, bound: Option<f64>| {
                let mut f = vec![
                    ("body", text(&body.name)),
                    ("h", num(h)),
                    ("p", p.to_string()),
                    ("family", text(family)),
                    ("d", num(d)),
                    ("clearance", num(clearance)),
                    ("dir", direction.to_string()),
                    ("variant", text(variant)),
                    ("signal", num(want)),
                    ("err", num(got - want)),
                    ("cuts", cuts.to_string()),
                    ("leaves", leaves.to_string()),
                ];
                f.extend(extra.iter().map(|(k, v)| (*k, v.clone())));
                if let Some(b) = bound {
                    f.push(("bound", num(b)));
                }
                record(&f)
            };
            out.push(common("second", &[], gradiometer(reader.read(t, &second, 10.0)), None));
            out.push(common("centroid", &[], gradiometer(reader.read(t, &centroid, 10.0)), None));
            // (reach, phase and ledger with the octupole), for the layered read below.
            let mut with: Vec<(f64, f64, f64)> = Vec::new();
            for (reach, plain, third) in &rungs {
                let every = reach.is_infinite();
                let got1 = gradiometer(reader.read(t, third, 10.0));
                let b1 = third.ledger().map(|led| bound_of(&reader, t, &led));
                with.push((*reach, got1, b1.unwrap_or(0.0)));
                // Every cell exact has no cell read by moments: with and without the octupole
                // is one read.
                let (got0, b0) = if every {
                    (got1, b1)
                } else {
                    (
                        gradiometer(reader.read(t, plain, 10.0)),
                        plain.ledger().map(|led| bound_of(&reader, t, &led)),
                    )
                };
                out.push(common("pieces", &[("reach", num(*reach)), ("oct", "0".into())], got0, b0));
                out.push(common("pieces", &[("reach", num(*reach)), ("oct", "1".into())], got1, b1));
            }
            let mut root3 = (0.0, 0.0);
            for order in [0, 2, 3] {
                let got = gradiometer(reader.read(t, &root(&l, body, order, false, 0), 10.0));
                let b = bound_of(&reader, t, &root(&l, body, order, true, 0));
                if order == 3 {
                    root3 = (got, b);
                }
                out.push(common("root", &[("order", order.to_string())], got, Some(b)));
            }
            for tau in TAUS {
                if !have && root3.1 > tau {
                    continue;
                }
                let (kind, reach, phase, bound) = if root3.1 <= tau {
                    (0, 0.0, root3.0, root3.1)
                } else {
                    let rung = with[..with.len() - 1]
                        .iter()
                        .find(|(_, _, b)| *b <= tau)
                        .unwrap_or(&with[with.len() - 1]);
                    (1, rung.0, rung.1, rung.2)
                };
                out.push(common(
                    "layered",
                    &[("tau", num(tau)), ("kind", kind.to_string()), ("reach", num(reach))],
                    phase,
                    Some(bound),
                ));
            }
        }
    }
    out
}

/// Cost: the least of three reads' wall time, microseconds, one thread, on the first lattice, the
/// first direction.
fn cost(body: &Body, h: f64) -> Vec<String> {
    use std::time::Instant;
    let reader = reader();
    let l = build(body, h, PLACEMENTS[0]);
    let time = |f: &dyn Fn() -> f64| {
        (0..3)
            .map(|_| {
                let start = Instant::now();
                std::hint::black_box(f());
                start.elapsed().as_secs_f64() * 1e6
            })
            .fold(f64::INFINITY, f64::min)
    };
    let mut out = Vec::new();
    let second = TreeBody::read_as(&l.tree, Representation::Second, zero as Zero);
    let exact = cav_sim::exact::ExactBody::new(
        body.faceted.clone(),
        DENSITY,
        reader.instrument().kick_velocity().abs() * reader.instrument().half_sequence,
        zero as Zero,
    );
    let rungs = if l.solids.is_some() { ladder(&l) } else { Vec::new() };
    for (family, d, clearance) in towers(body, 0) {
        let t = tower(d, 0);
        let mut row = |variant: &str, extra: &[(&str, String)], us: f64| {
            let mut f = vec![
                ("body", text(&body.name)),
                ("h", num(h)),
                ("family", text(family)),
                ("d", num(d)),
                ("clearance", num(clearance)),
                ("variant", text(variant)),
                ("us", num(us)),
                ("triangles", body.triangles.to_string()),
                ("cuts", l.tree.cuts.len().to_string()),
                ("leaves", l.tree.leaves.len().to_string()),
            ];
            f.extend(extra.iter().map(|(k, v)| (*k, v.clone())));
            out.push(record(&f));
        };
        row("whole", &[], time(&|| gradiometer(reader.read(t, &Whole(&body.faceted), 10.0))));
        row("exactbody", &[], time(&|| gradiometer(reader.read(t, &exact, 10.0))));
        row("second", &[], time(&|| gradiometer(reader.read(t, &second, 10.0))));
        for (reach, tb) in &rungs {
            row(
                "pieces",
                &[("reach", num(*reach)), ("oct", "1".into())],
                time(&|| gradiometer(reader.read(t, tb, 10.0))),
            );
        }
        // The octupole's cost: the same reads without it, at the reaches that matter.
        for reach in [0.0, 3.0, 12.0].into_iter().filter(|_| !rungs.is_empty()) {
            let plain = pieces(&l, reach, false);
            row(
                "pieces",
                &[("reach", num(reach)), ("oct", "0".into())],
                time(&|| gradiometer(reader.read(t, &plain, 10.0))),
            );
        }
        row(
            "root",
            &[("order", "3".into())],
            time(&|| gradiometer(reader.read(t, &root(&l, body, 3, false, 0), 10.0))),
        );
        for tau in TAUS.into_iter().filter(|_| !rungs.is_empty()) {
            row("layered", &[("tau", num(tau))], time(&|| layered(&reader, &l, &rungs, body, t, tau).phase));
        }
    }
    out
}

/// The `[body]` names asked for.
fn asked() -> Vec<String> {
    std::env::var("CAV_WORLDREAD_BODIES").map_or_else(
        |_| PAPER.iter().map(|s| (*s).to_string()).collect(),
        |s| s.split(',').map(str::to_string).collect(),
    )
}

/// The pitches of a body, metres: the benchmark's 1/16, 1/32 and 1/64 m for the paper's five, and
/// 32 and 64 cells across the largest extent for a shape from a mesh.
fn pitches(body: &Body) -> Vec<f64> {
    if PAPER.contains(&body.name.as_str()) {
        vec![1.0 / 16.0, 1.0 / 32.0, 1.0 / 64.0]
    } else {
        vec![body.extent / 32.0, body.extent / 64.0]
    }
}

#[test]
#[ignore = "writes the paper's data (minutes to an hour): cargo test --release --manifest-path oracle/Cargo.toml --test worldread -- --ignored --nocapture"]
fn the_layered_read_for_the_paper() {
    let stem = std::env::var("CAV_WORLDREAD_OUT").unwrap_or_else(|_| "worldread".into());
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/research/paper-worldread/data");
    std::fs::create_dir_all(&dir).unwrap();
    let threads = std::env::var("CAV_WORLDREAD_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get()));
    for name in asked() {
        let started = std::time::Instant::now();
        let body = load(&name);
        let paper = PAPER.contains(&name.as_str());
        let directions = if paper { 3 } else { 2 };
        let placements = if paper { 4 } else { 2 };
        let jobs: Vec<(f64, usize)> =
            pitches(&body).into_iter().flat_map(|h| (0..placements).map(move |p| (h, p))).collect();
        let modes = std::env::var("CAV_WORLDREAD_MODES").unwrap_or_else(|_| "accuracy,cost".into());
        let jobs = if modes.contains("accuracy") { jobs } else { Vec::new() };
        let mut lines: Vec<String> = std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .chunks(jobs.len().div_ceil(threads).max(1))
                .map(|chunk| {
                    let body = &body;
                    scope.spawn(move || {
                        chunk.iter().flat_map(|&(h, p)| accuracy(body, h, p, directions)).collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        if modes.contains("cost") {
            for h in pitches(&body) {
                lines.extend(cost(&body, h));
            }
        }
        lines.push(record(&[
            ("body", text(&body.name)),
            ("variant", text("body")),
            ("triangles", body.triangles.to_string()),
            ("mass", num(body.mass)),
            ("radius", num(body.radius)),
            ("reach", num(body.reach)),
            ("extent", num(body.extent)),
        ]));
        std::fs::write(dir.join(format!("{stem}-{name}.jsonl")), lines.join("\n") + "\n").unwrap();
        eprintln!("{name}: {} records in {:.0} s", lines.len(), started.elapsed().as_secs_f64());
    }
}

/// The harness's own checks, fast (the icosahedron at 1/16 m, one tower), each with its control arm.
#[test]
fn the_harness_reads_what_it_says() {
    let body = load("icosahedron");
    let reader = reader();
    let l = build(&body, 1.0 / 16.0, PLACEMENTS[0]);
    let t = tower(1.5, 0);
    let want = gradiometer(reader.read(t, &Whole(&body.faceted), 10.0));
    // The tree's root moments are the mesh's (cut-cell moments are exact to the mesh).
    let tree = l.tree.body();
    let exact = body.faceted.moments(DENSITY);
    assert!((tree.mass - exact.mass).abs() < 1e-9 * exact.mass, "mass {} against {}", tree.mass, exact.mass);
    // The layered read at 1e-6 is within its bound, and every cell exact is at rounding.
    let all = gradiometer(reader.read(t, &pieces(&l, f64::INFINITY, true), 10.0));
    assert!((all - want).abs() < 1e-11 * want.abs(), "every cell exact: {:e}", all - want);
    let three = pieces(&l, 3.0, true);
    let err = (gradiometer(reader.read(t, &three, 10.0)) - want).abs();
    let ledger = bound_of(&reader, t, &three.ledger().unwrap());
    assert!(err <= ledger, "ledger {ledger:e} below error {err:e}");
    // Control: the second moment alone (the quadrupole's reach 0 read) is not at rounding.
    let none = gradiometer(reader.read(t, &pieces(&l, 0.0, false), 10.0));
    assert!((none - want).abs() > 1e-9 * want.abs(), "the control must fail: {:e}", none - want);
    // The root read is inside its bound at 30 m for each order. The control is on the plate, whose
    // quadrupole is not zero (the icosahedron's is, by its symmetry, so it cannot show it).
    let far = tower(30.0, 0);
    let want = gradiometer(reader.read(far, &Whole(&body.faceted), 10.0));
    for order in [0, 2, 3] {
        let err = (gradiometer(reader.read(far, &root(&l, &body, order, false, 0), 10.0)) - want).abs();
        let bound = bound_of(&reader, far, &root(&l, &body, order, true, 0));
        assert!(err <= bound, "order {order}: error {err:e} above bound {bound:e}");
    }
    let plate = load("plate");
    let flat = build(&plate, 1.0 / 16.0, PLACEMENTS[0]);
    // At each distance the sound bound holds; at some the one that starts two orders late (a read
    // that leaves out the quadrupole, claimed to keep it) is below the error.
    let mut broken = 0;
    for d in [5.0, 10.0, 20.0, 30.0] {
        let at = tower(d, 0);
        let truth = gradiometer(reader.read(at, &Whole(&plate.faceted), 10.0));
        let mono = (gradiometer(reader.read(at, &root(&flat, &plate, 0, false, 0), 10.0)) - truth).abs();
        let sound = bound_of(&reader, at, &root(&flat, &plate, 0, true, 0));
        let late = bound_of(&reader, at, &root(&flat, &plate, 0, true, 2));
        eprintln!("plate at {d} m: monopole read error {mono:.3e}, bound {sound:.3e}, late bound {late:.3e}");
        assert!(mono <= sound, "the plate's monopole read {mono:e} is above its bound {sound:e}");
        broken += usize::from(late < mono);
    }
    assert!(
        broken > 0,
        "the control (the bound started two orders late) must fall below the error somewhere"
    );
    // The layered read at tau is within tau + rounding of the closed form, and costs a different
    // branch at 30 m (root) from 1.5 m (pieces).
    let rungs = ladder(&l);
    let nearer = layered(&reader, &l, &rungs, &body, t, 1e-6);
    assert_eq!(nearer.kind, 1);
    assert!((nearer.phase - gradiometer(reader.read(t, &Whole(&body.faceted), 10.0))).abs() <= 1e-6);
    let far_read = layered(&reader, &l, &rungs, &body, far, 1e-6);
    assert_eq!(far_read.kind, 0);
    assert!((far_read.phase - want).abs() <= 1e-6);
}

/// W7: the harness's reads of the scenes `cav run` reads (`docs/research/paper-worldread/scenes.py`),
/// by the scene's own instrument, tree and towers, in the same representations: the gradiometer
/// phase of each tower in each scene, written beside `cav_runs.py`'s. Set `CAV_WORLDREAD_SCENES`.
#[test]
#[ignore = "needs the scenes: python3 -I docs/research/paper-worldread/scenes.py <dir> <meshes>"]
fn the_scenes_agree() {
    let dir = std::path::PathBuf::from(std::env::var("CAV_WORLDREAD_SCENES").expect("CAV_WORLDREAD_SCENES"));
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/research/paper-worldread/data");
    std::fs::create_dir_all(&out).unwrap();
    let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
    let mut lines = Vec::new();
    // The manifest is a JSON list written by scenes.py: take its scene names in order.
    for name in manifest.split("\"scene\": \"").skip(1).map(|s| s.split('"').next().unwrap().to_string()) {
        let spec = cav_sim::SceneSpec::from_ron(&std::fs::read_to_string(dir.join(&name)).unwrap()).unwrap();
        let body = &spec.bodies[0];
        let shape = body.shape.as_ref().unwrap();
        let tree = shape.tree(body.mass, &spec.materials).unwrap();
        let reader = Reader::new(Instrument {
            quadrature: Quadrature::Gauss { order: 6, panel: 0.4 },
            ..spec.array.instrument.instrument()
        });
        let position = Vec3::from_array(match body.motion {
            cav_sim::Motion::Static { position } => position,
            _ => panic!("a static body"),
        });
        let phases: Vec<f64> = spec
            .array
            .towers
            .iter()
            .map(|t| {
                let base = Vec3::from_array(t.position) - position;
                let tower = base;
                use cav_sim::Representation as R;
                match shape.representation {
                    R::Exact => {
                        let faceted = shape.kind.faceted().unwrap();
                        let density = body.mass / faceted.volume();
                        struct Dense<'a>(&'a Faceted, f64);
                        impl Source for Dense<'_> {
                            fn difference(
                                &self,
                                tower: Vec3,
                                heights: [f64; 2],
                                lower: f64,
                                upper: f64,
                                _t: Time,
                            ) -> [f64; 2] {
                                let at = Vec3::ZERO - tower;
                                heights.map(|h| {
                                    self.0.difference(
                                        self.1,
                                        [-at.x, -at.y],
                                        h + lower - at.z,
                                        h + upper - at.z,
                                        lower - upper,
                                    )
                                })
                            }
                        }
                        gradiometer(reader.read(tower, &Dense(&faceted, density), 10.0))
                    }
                    R::Pieces => {
                        let solid = shape.kind.solid().unwrap();
                        let solids = piece_solids(solid.as_ref(), &tree).unwrap();
                        gradiometer(reader.read(
                            tower,
                            &TreeBody::with_pieces(&tree, solids, zero as Zero),
                            10.0,
                        ))
                    }
                    other => gradiometer(reader.read(
                        tower,
                        &TreeBody::read_as(&tree, other.core(), zero as Zero),
                        10.0,
                    )),
                }
            })
            .collect();
        lines.push(record(&[
            ("scene", text(&name)),
            ("phase", format!("[{}]", phases.iter().map(|p| format!("{p:e}")).collect::<Vec<_>>().join(","))),
        ]));
    }
    std::fs::write(out.join("harness-scenes.jsonl"), lines.join("\n") + "\n").unwrap();
}

/// The root read alone, on a fine grid of distances: for each body, the whole body as one point
/// with its exact moments (`Faceted::moments`, equal to the tree's root to rounding: the harness's
/// own test) to the monopole, the quadrupole and the octupole, each with the omitted-order bound
/// (and the bound started two orders late, the control), against the closed form of the whole
/// mesh. Writes `<stem>-root-<name>.jsonl`.
#[test]
#[ignore = "writes the paper's data (minutes): cargo test --manifest-path oracle/Cargo.toml --test worldread the_root_read_for_the_paper -- --ignored"]
fn the_root_read_for_the_paper() {
    const DISTANCES: [f64; 17] =
        [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 50.0, 70.0, 100.0];
    let stem = std::env::var("CAV_WORLDREAD_OUT").unwrap_or_else(|_| "worldread".into());
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/research/paper-worldread/data");
    std::fs::create_dir_all(&dir).unwrap();
    let reader = reader();
    for name in asked() {
        let body = load(&name);
        let moments = body.faceted.moments(DENSITY);
        let mut lines = Vec::new();
        for direction in 0..3 {
            for d in DISTANCES {
                let t = tower(d + support(&body, direction), direction);
                let want = gradiometer(reader.read(t, &Whole(&body.faceted), 10.0));
                for order in [0, 2, 3] {
                    let at =
                        |bound: bool, late: usize| Root { moments, order, reach: body.reach, bound, late };
                    let got = gradiometer(reader.read(t, &at(false, 0), 10.0));
                    lines.push(record(&[
                        ("body", text(&name)),
                        ("dir", direction.to_string()),
                        ("clearance", num(d)),
                        ("d", num(d + support(&body, direction))),
                        ("order", order.to_string()),
                        ("signal", num(want)),
                        ("err", num(got - want)),
                        ("bound", num(bound_of(&reader, t, &at(true, 0)))),
                        ("late2", num(bound_of(&reader, t, &at(true, 2)))),
                    ]));
                }
            }
        }
        lines.push(record(&[
            ("body", text(&name)),
            ("variant", text("body")),
            ("triangles", body.triangles.to_string()),
            ("mass", num(body.mass)),
            ("radius", num(body.radius)),
            ("reach", num(body.reach)),
            ("extent", num(body.extent)),
            ("third", num(moments.third.iter().fold(0.0, |m: f64, x| m.max(x.abs())))),
            ("second", num(moments.second.iter().fold(0.0, |m: f64, x| m.max(x.abs())))),
        ]));
        std::fs::write(dir.join(format!("{stem}-root-{name}.jsonl")), lines.join("\n") + "\n").unwrap();
        eprintln!("{name}: root read written");
    }
}
