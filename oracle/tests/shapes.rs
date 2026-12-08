//! The paper's ten shapes read by Cavendish (`docs/papers/polyhedral-gravity`, Table "sweep", Figure
//! "phase error against cells across", the crossover distances and the decimation table;
//! `docs/slices/S5.md` §7.23, TASK-S5-29).
//!
//! The ten shapes are the shapes study's (`docs/research/exact-skin-and-partial-fill/shapes`): a
//! sphere, a torus, the Utah teapot, Suzanne, the Stanford bunny, Spot, the dragon, the Armadillo,
//! the Happy Buddha and a CAD part. Seven are other people's, so their meshes are downloaded and
//! prepared in the session (`scripts/shapes_meshes.py`, which records each source, licence and
//! checksum in `data/shapes/meshes.json`) and never committed; the files are read from
//! `target/paper-meshes/`, or the directory `CAV_PAPER_MESHES` names. Without them these tests do
//! nothing and say so.
//!
//! Each shape, stood up with its box centred on the origin and its largest extent `size`, is
//! voxelised by `cav_core` at `size / n` for n = 4 … 128 cells across on four lattices (the
//! benchmark's placements), its boundary cells read five ways — (a) the count of cell centres, (b)
//! the sampled count (k = 4), (c) `Centroid`, (d) `Second`, (e) `Pieces` — and each read through
//! AION-10's flight (`Reader`, Gauss order 6 on panels of 0.4 s) against the same flight's read of
//! the mesh as one polyhedron (the closed form). The towers' lower launch points are 1.5, 5 and 20
//! m from the surface along (1, 0.2, -0.3) from the box's centre (`data/shapes/towers.txt`). For
//! the sphere (c*) and (d*) read the analytic ball's own clipped cells against its point mass.
//!
//! Frames: metres, the body's frame is the world's (the body's box centred on the origin, x east,
//! y north, z up). Phases are the gradiometer's, radians.

use std::path::PathBuf;

use cav_core::Vec3;
use cav_core::forward::{DEFAULT_QUADRATURE, Instrument, Mass, Quadrature, Reader, Reading, Sign, Source};
use cav_core::polyhedral::Faceted;
use cav_core::voxel::cut::{Representation, Weight, piece_solids, voxelise_cut};
use cav_core::voxel::kernel::TreeBody;
use cav_core::voxel::mesh::Mesh;
use cav_core::voxel::shape::{Shape, Sphere};
use cav_core::voxel::{Budget, Grid, VoxTree, voxelise};

/// The ten shapes, in the paper's table's order (the files' names).
const SHAPES: [&str; 10] =
    ["sphere", "torus", "teapot", "suzanne", "bunny", "spot", "dragon", "armadillo", "buddha", "bracket"];
/// Their density, kg/m³.
const DENSITY: f64 = 2700.0;
/// Cells across the largest extent.
const NS: [u32; 6] = [4, 8, 16, 32, 64, 128];
/// The towers' distances from the surface, metres.
const DISTANCES: [f64; 3] = [1.5, 5.0, 20.0];
/// The benchmark's four lattices (`benchmark.rs`'s `PLACEMENTS`): each origin at these fractions
/// of a cell along x, y and z, the same at every pitch.
const PLACEMENTS: [[f64; 3]; 4] =
    [[0.85, 0.39, 0.15], [0.96, 0.39, 0.85], [0.15, 0.21, 0.25], [0.16, 0.62, 0.41]];
/// The techniques, with the key the data files give each.
const TECHNIQUES: [&str; 8] = ["a", "b", "c", "d", "e", "cs", "ds", "ep"];

/// Where the prepared meshes are.
fn meshes() -> PathBuf {
    std::env::var_os("CAV_PAPER_MESHES").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/paper-meshes"),
        PathBuf::from,
    )
}

/// Where the paper's data goes.
fn data() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../docs/papers/polyhedral-gravity/data")
}

/// A Wavefront `.obj`'s vertices and triangles (the paper's prepared files: `v x y z`, `f a b c`).
fn read_obj(path: &std::path::Path) -> Option<(Vec<Vec3>, Vec<[u32; 3]>)> {
    let text = std::fs::read_to_string(path).ok()?;
    let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => {
                let p: Vec<f64> = words.map(|w| w.parse().unwrap()).collect();
                vertices.push(Vec3::new(p[0], p[1], p[2]));
            }
            Some("f") => {
                let f: Vec<u32> = words.map(|w| w.parse::<u32>().unwrap() - 1).collect();
                triangles.push([f[0], f[1], f[2]]);
            }
            _ => {}
        }
    }
    Some((vertices, triangles))
}

/// One shape: the mesh as the voxeliser reads it and as the closed form does.
struct Shapely {
    name: &'static str,
    faceted: Faceted,
    mesh: Mesh,
    /// The largest extent of the box, metres.
    size: f64,
    /// The lower launch points, one per distance in [`DISTANCES`].
    towers: Vec<Vec3>,
}

/// `name`'s prepared mesh and towers, or `None` (and a line saying so) when the files are absent.
fn shape(name: &'static str) -> Option<Shapely> {
    let path = meshes().join(format!("{name}.obj"));
    let Some((vertices, triangles)) = read_obj(&path) else {
        eprintln!("{name}: {} is absent: run `python scripts/shapes_meshes.py prepare`", path.display());
        return None;
    };
    let soup: Vec<[Vec3; 3]> = triangles.iter().map(|t| t.map(|i| vertices[i as usize])).collect();
    let faceted = Faceted::new(&soup).unwrap_or_else(|why| panic!("{name}: {}", why.0));
    let mesh = Mesh::new(vertices, triangles).unwrap_or_else(|why| panic!("{name}: {}", why.0));
    let b = mesh.bounds();
    let extent = b.size();
    let text = std::fs::read_to_string(data().join("shapes/towers.txt")).expect("data/shapes/towers.txt");
    let towers: Vec<Vec3> = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            (w[0] == name)
                .then(|| Vec3::new(w[2].parse().unwrap(), w[3].parse().unwrap(), w[4].parse().unwrap()))
        })
        .collect();
    assert_eq!(towers.len(), DISTANCES.len(), "{name}: towers.txt");
    Some(Shapely { name, faceted, mesh, size: extent.x.max(extent.y).max(extent.z), towers })
}

/// A uniform polyhedron as a source, by the closed form: the reference read (as `benchmark.rs`).
struct Exact<'a>(&'a Faceted);

impl Source for Exact<'_> {
    fn difference(
        &self,
        tower: Vec3,
        heights: [f64; 2],
        lower: f64,
        upper: f64,
        _time: cav_core::time::Time,
    ) -> [f64; 2] {
        let at = Vec3::ZERO - tower;
        heights.map(|h| {
            self.0.difference(DENSITY, [-at.x, -at.y], h + lower - at.z, h + upper - at.z, lower - upper)
        })
    }
}

/// The lattice of pitch `h` about `shape` with its origin at `placement` cells of the body's frame
/// (`origin = h·(⌊o/h⌋ + placement)`), two cells more on every side, sampled `k` times a cell.
fn lattice(shape: &dyn Shape, h: f64, placement: [f64; 3], k: u8) -> Grid {
    let mut grid = Grid::around(shape.bounds().grown(2.0 * h), h, k).unwrap();
    let o = grid.origin;
    let snap = |x: f64, f: f64| ((x / h).floor() + f) * h;
    grid.origin = Vec3::new(snap(o.x, placement[0]), snap(o.y, placement[1]), snap(o.z, placement[2]));
    grid
}

fn gradiometer(reading: Reading) -> f64 {
    reading.gradiometer(Sign::LowerMinusUpper)
}

/// The comparison's rule (B1–B3's): Gauss order 6 on panels of at most 0.4 s, the same nodes for the
/// representation and the reference, so the rule's own error cancels in their difference.
fn comparison_reader() -> Reader {
    Reader::new(Instrument { quadrature: Quadrature::Gauss { order: 6, panel: 0.4 }, ..Instrument::aion10() })
}

/// What one lattice of one shape gives: per technique and per tower, the phase error, rad, and
/// the number of leaves and cut cells of the cut tree.
struct Lattice {
    errors: Vec<Vec<f64>>,
    /// Leaves of the (a) count's tree, the (b) sampled tree and the cut tree (c, d, e); the cut
    /// tree's cut cells; the triangles of the exact pieces (e), 0 where they were refused.
    leaves: [usize; 3],
    cuts: usize,
    piece_triangles: usize,
}

/// One lattice's error for each of [`TECHNIQUES`] at each tower; (c*) and (d*) are zero unless the
/// shape is the sphere.
/// The git revision the data were made at (with `-dirty` if the tree differs), written into every
/// sweep file so that `shapes_tables.py` can refuse a mixture of engines.
fn revision() -> &'static str {
    static REVISION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    REVISION.get_or_init(revision_now)
}

/// [`revision`], asked of git once a run, so that a commit made while the sweep runs does not split it.
fn revision_now() -> String {
    let git = |args: &[&str]| {
        std::process::Command::new("git").args(args).output().ok().filter(|o| o.status.success())
    };
    let head = git(&["rev-parse", "--short=12", "HEAD"])
        .map_or_else(|| "unknown".to_owned(), |o| String::from_utf8_lossy(&o.stdout).trim().to_owned());
    let dirty = git(&["status", "--porcelain", "--", "../crates"]).is_some_and(|o| !o.stdout.is_empty());
    if dirty { format!("{head}-dirty") } else { head }
}

fn one_lattice(s: &Shapely, n: u32, placement: [f64; 3], reference: &[f64], analytic: &[f64]) -> Lattice {
    let reader = comparison_reader();
    let h = s.size / f64::from(n);
    let mass = DENSITY * s.faceted.volume();
    let unbounded = Budget { work: u64::MAX, ..Budget::DEFAULT };
    let one = lattice(&s.mesh, h, placement, 1);
    let counted = voxelise(&s.mesh, &one, mass, 0).unwrap();
    let raw = DENSITY * h.powi(3) * counted.samples as f64 / mass;
    let sampled = voxelise(&s.mesh, &lattice(&s.mesh, h, placement, 4), mass, 0).unwrap();
    let cut =
        voxelise_cut(&s.mesh, &lattice(&s.mesh, h, placement, 4), Weight::Density(DENSITY), 0, unbounded)
            .unwrap();
    let read = |tree: &VoxTree, representation: Representation, t: Vec3| {
        gradiometer(reader.read(t, &TreeBody::read_as(tree, representation, |_| Vec3::ZERO), 10.0))
    };
    // (e): every cut cell as its exact piece (the research's meaning: `with_pieces_within` with an
    // infinite reach); (ep): the engine's `Pieces`, exact only within `PIECE_WITHIN` cells of an arm
    // and `Second` plus the octupole beyond (the owner's ruling C3). None if the pieces are refused.
    let solids = piece_solids(&s.mesh, &cut).ok();
    let piece_triangles =
        solids.as_ref().map_or(0, |v| v.iter().flat_map(|p| &p.parts).map(|(_, f)| f.faces().len()).sum());
    let at_rest = |_: cav_core::time::Time| Vec3::ZERO;
    let engine_pieces = solids.clone().map(|solids| TreeBody::with_pieces(&cut, solids, at_rest));
    let all_pieces =
        solids.map(|solids| TreeBody::with_pieces_within(&cut, solids, f64::INFINITY, true, at_rest));
    let exact =
        |t: Vec3| all_pieces.as_ref().map_or(f64::NAN, |body| gradiometer(reader.read(t, body, 10.0)));
    let engine =
        |t: Vec3| engine_pieces.as_ref().map_or(f64::NAN, |body| gradiometer(reader.read(t, body, 10.0)));
    let ball = (s.name == "sphere").then(|| {
        let ball = Sphere { centre: Vec3::ZERO, radius: 1.0 };
        voxelise_cut(&ball, &lattice(&ball, h, placement, 4), Weight::Density(DENSITY), 0, unbounded).unwrap()
    });
    let errors = TECHNIQUES
        .iter()
        .map(|key| {
            s.towers
                .iter()
                .enumerate()
                .map(|(i, t)| match *key {
                    "a" => raw * read(&counted, Representation::Sampled, *t) - reference[i],
                    "b" => read(&sampled, Representation::Sampled, *t) - reference[i],
                    "c" => read(&cut, Representation::Centroid, *t) - reference[i],
                    "d" => read(&cut, Representation::Second, *t) - reference[i],
                    "e" => exact(*t) - reference[i],
                    "ep" => engine(*t) - reference[i],
                    "cs" => {
                        ball.as_ref().map_or(0.0, |b| read(b, Representation::Centroid, *t) - analytic[i])
                    }
                    _ => ball.as_ref().map_or(0.0, |b| read(b, Representation::Second, *t) - analytic[i]),
                })
                .collect()
        })
        .collect();
    Lattice {
        errors,
        leaves: [counted.leaves.len(), sampled.leaves.len(), cut.leaves.len()],
        cuts: cut.cuts.len(),
        piece_triangles,
    }
}

/// The sphere's analytic read at each tower (the ball's mass as a point mass at its centre).
fn analytic_sphere(towers: &[Vec3]) -> Vec<f64> {
    let reader = comparison_reader();
    let mass = DENSITY * 4.0 / 3.0 * std::f64::consts::PI;
    let source = Mass::point(mass, |_| Vec3::ZERO);
    towers.iter().map(|t| gradiometer(reader.read(*t, &source, 10.0))).collect()
}

/// The paper's data for one shape at one pitch, written as `data/cavendish/sweep/<shape>-n<N>.json`
/// (one file a pitch, so that a long run resumes).
fn sweep_one(s: &Shapely, n: u32) {
    let out = data().join("cavendish/sweep");
    let path = out.join(format!("{}-n{n}.json", s.name));
    if path.exists() {
        println!("{} n = {n}: done already", s.name);
        return;
    }
    let started = std::time::Instant::now();
    let reader = comparison_reader();
    let engine = Reader::new(Instrument { quadrature: DEFAULT_QUADRATURE, ..Instrument::aion10() });
    let signal: Vec<f64> =
        s.towers.iter().map(|t| gradiometer(engine.read(*t, &Exact(&s.faceted), 10.0))).collect();
    let reference: Vec<f64> =
        s.towers.iter().map(|t| gradiometer(reader.read(*t, &Exact(&s.faceted), 10.0))).collect();
    let analytic = if s.name == "sphere" { analytic_sphere(&s.towers) } else { vec![0.0; 3] };
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(1).max(1));
    let work = std::sync::Mutex::new((0..PLACEMENTS.len()).collect::<Vec<_>>());
    let results: Vec<Lattice> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads.min(PLACEMENTS.len()))
            .map(|_| {
                let (work, reference, analytic) = (&work, &reference, &analytic);
                scope.spawn(move || {
                    let mut mine = Vec::new();
                    loop {
                        let Some(j) = work.lock().unwrap().pop() else { break };
                        mine.push((j, one_lattice(s, n, PLACEMENTS[j], reference, analytic)));
                    }
                    mine
                })
            })
            .collect();
        let mut all: Vec<(usize, Lattice)> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
        all.sort_by_key(|(j, _)| *j);
        all.into_iter().map(|(_, l)| l).collect()
    });
    let list = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(", ");
    let mut json = format!(
        "{{\"shape\": \"{}\", \"revision\": \"{}\", \"n\": {n}, \"size\": {:e}, \"pitch\": {:e}, \"triangles\": {}, \"distances\": [{}], \
         \"signal\": [{}], \"reference\": [{}], \"analytic\": [{}], \"leaves\": [{}], \"cuts\": [{}], \"piece_triangles\": [{}], \"errors\": {{",
        s.name,
        revision(),
        s.size,
        s.size / f64::from(n),
        s.mesh.triangles.len(),
        list(&DISTANCES),
        list(&signal),
        list(&reference),
        list(&analytic),
        results
            .iter()
            .map(|l| format!("[{}, {}, {}]", l.leaves[0], l.leaves[1], l.leaves[2]))
            .collect::<Vec<_>>()
            .join(", "),
        results.iter().map(|l| l.cuts.to_string()).collect::<Vec<_>>().join(", "),
        results.iter().map(|l| l.piece_triangles.to_string()).collect::<Vec<_>>().join(", "),
    );
    for (k, key) in TECHNIQUES.iter().enumerate() {
        // [tower][placement]
        let per_tower: Vec<String> = (0..DISTANCES.len())
            .map(|i| format!("[{}]", list(&results.iter().map(|l| l.errors[k][i]).collect::<Vec<_>>())))
            .collect();
        json += &format!("{}\"{key}\": [{}]", if k == 0 { "" } else { ", " }, per_tower.join(", "));
    }
    json += &format!("}}, \"seconds\": {:.1}}}\n", started.elapsed().as_secs_f64());
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(&path, json).unwrap();
    println!("{} n = {n}: {:.1} s", s.name, started.elapsed().as_secs_f64());
}

/// For the paper (`make.py sweep`): the shapes and pitches named by `CAV_PAPER_SHAPES` and
/// `CAV_PAPER_NS` (comma lists; every one when unset), each to `data/cavendish/sweep/`.
#[test]
#[ignore = "writes the paper's data and needs the prepared meshes: cargo test --manifest-path oracle/Cargo.toml --test shapes -- --ignored --nocapture"]
fn the_shapes_for_the_paper() {
    let pick =
        |var: &str| std::env::var(var).ok().map(|v| v.split(',').map(str::to_owned).collect::<Vec<_>>());
    let (names, ns) = (pick("CAV_PAPER_SHAPES"), pick("CAV_PAPER_NS"));
    for name in SHAPES {
        if names.as_ref().is_some_and(|l| !l.iter().any(|x| x == name)) {
            continue;
        }
        let Some(s) = shape(name) else { continue };
        for n in NS {
            if ns.as_ref().is_some_and(|l| !l.iter().any(|x| *x == n.to_string())) {
                continue;
            }
            sweep_one(&s, n);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The crossover distances (Table "crossover distances"): each technique's error against distance

/// The shapes of the distance table and the pitch each is read at, metres (the study's
/// `regimes.DIST_SHAPES`; Suzanne is not among them).
const REGIME_SHAPES: [(&str, f64); 9] = [
    ("sphere", 0.0625),
    ("torus", 0.05),
    ("teapot", 0.03125),
    ("bunny", 0.03125),
    ("spot", 0.03125),
    ("dragon", 0.03125),
    ("armadillo", 0.03125),
    ("buddha", 0.03125),
    ("bracket", 0.03125),
];

/// A body's mass, centroid, second and third central moments as a source: the potential of its
/// multipole series to `l = 3` (`mass`, `second`, `third` as `cav_core::voxel::tree::Moments`).
struct Series {
    mass: f64,
    centre: Vec3,
    second: [f64; 6],
    third: [f64; 10],
}

impl Series {
    /// `V / G` at `point`, kg/m (negative): −[M/r + ½ S_ab ∂_ab(1/r) − ⅙ T_abc ∂_abc(1/r)], with
    /// ∂_ab(1/r) = (3 r_a r_b − r² δ_ab)/r⁵ and ∂_abc(1/r) = −(15 r_a r_b r_c − 3 r² (δ_ab r_c +
    /// δ_ac r_b + δ_bc r_a))/r⁷, `r` from the centroid (the first moments vanish there).
    fn potential(&self, point: Vec3) -> f64 {
        let d = (point - self.centre).to_array();
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let r = r2.sqrt();
        let delta = |a: usize, b: usize| f64::from(u8::from(a == b));
        let second = |a: usize, b: usize| {
            let (lo, hi) = (a.min(b), a.max(b));
            self.second[match (lo, hi) {
                (0, 0) => 0,
                (1, 1) => 1,
                (2, 2) => 2,
                (0, 1) => 3,
                (0, 2) => 4,
                _ => 5,
            }]
        };
        let third = |a: usize, b: usize, c: usize| {
            let mut k = [a, b, c];
            k.sort_unstable();
            self.third[match k {
                [0, 0, 0] => 0,
                [1, 1, 1] => 1,
                [2, 2, 2] => 2,
                [0, 0, 1] => 3,
                [0, 0, 2] => 4,
                [0, 1, 1] => 5,
                [1, 1, 2] => 6,
                [0, 2, 2] => 7,
                [1, 2, 2] => 8,
                _ => 9,
            }]
        };
        let (mut s2, mut s3) = (0.0, 0.0);
        for a in 0..3 {
            for b in 0..3 {
                s2 += second(a, b) * (3.0 * d[a] * d[b] - r2 * delta(a, b));
                for c in 0..3 {
                    s3 -= third(a, b, c)
                        * (15.0 * d[a] * d[b] * d[c]
                            - 3.0 * r2 * (delta(a, b) * d[c] + delta(a, c) * d[b] + delta(b, c) * d[a]));
                }
            }
        }
        -(self.mass / r + 0.5 * s2 / r.powi(5) - s3 / (6.0 * r.powi(7)))
    }
}

impl Source for Series {
    fn difference(
        &self,
        tower: Vec3,
        heights: [f64; 2],
        lower: f64,
        upper: f64,
        _time: cav_core::time::Time,
    ) -> [f64; 2] {
        heights.map(|h| {
            self.potential(tower + Vec3::new(0.0, 0.0, h + upper))
                - self.potential(tower + Vec3::new(0.0, 0.0, h + lower))
        })
    }
}

/// The 18 distance towers of `name` (`regime` lines of `data/shapes/towers.txt`).
fn regime_towers(name: &str) -> Vec<(f64, Vec3)> {
    let text = std::fs::read_to_string(data().join("shapes/towers.txt")).expect("data/shapes/towers.txt");
    text.lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            (w.first() == Some(&"regime") && w[1] == name).then(|| {
                (
                    w[2].parse().unwrap(),
                    Vec3::new(w[3].parse().unwrap(), w[4].parse().unwrap(), w[5].parse().unwrap()),
                )
            })
        })
        .collect()
}

/// One shape's errors against distance at its pitch on the first lattice: for each of (a) the count,
/// (b) the sampled fill, (c) `Centroid`, (d) `Second`, (f) the body's multipole series to l = 3 and
/// (g) a point mass at its centroid, the phase error at each distance, rad.
fn regimes_of(s: &Shapely, h: f64) -> (Vec<f64>, Vec<f64>, Vec<[f64; 6]>) {
    let towers = regime_towers(s.name);
    let reader = comparison_reader();
    let mass = DENSITY * s.faceted.volume();
    let unbounded = Budget { work: u64::MAX, ..Budget::DEFAULT };
    let placement = PLACEMENTS[0];
    let counted = voxelise(&s.mesh, &lattice(&s.mesh, h, placement, 1), mass, 0).unwrap();
    let raw = DENSITY * h.powi(3) * counted.samples as f64 / mass;
    let sampled = voxelise(&s.mesh, &lattice(&s.mesh, h, placement, 4), mass, 0).unwrap();
    let cut =
        voxelise_cut(&s.mesh, &lattice(&s.mesh, h, placement, 4), Weight::Density(DENSITY), 0, unbounded)
            .unwrap();
    let m = s.faceted.moments(DENSITY);
    let series = Series { mass: m.mass, centre: m.centre, second: m.second, third: m.third };
    let point = Mass::point(m.mass, move |_| m.centre);
    let read = |tree: &VoxTree, r: Representation, t: Vec3| {
        gradiometer(reader.read(t, &TreeBody::read_as(tree, r, |_| Vec3::ZERO), 10.0))
    };
    let mut signal = Vec::new();
    let mut errors = Vec::new();
    for (_, t) in &towers {
        let want = gradiometer(reader.read(*t, &Exact(&s.faceted), 10.0));
        signal.push(want);
        errors.push([
            raw * read(&counted, Representation::Sampled, *t) - want,
            read(&sampled, Representation::Sampled, *t) - want,
            read(&cut, Representation::Centroid, *t) - want,
            read(&cut, Representation::Second, *t) - want,
            gradiometer(reader.read(*t, &series, 10.0)) - want,
            gradiometer(reader.read(*t, &point, 10.0)) - want,
        ]);
    }
    (towers.iter().map(|(d, _)| *d).collect(), signal, errors)
}

/// For the paper (`make.py regimes`): `data/cavendish/regimes.json`, each shape's six techniques'
/// phase error at 18 distances from 0.5 to 1000 m. `CAV_PAPER_SHAPES` picks shapes as above.
#[test]
#[ignore = "writes the paper's data and needs the prepared meshes: cargo test --manifest-path oracle/Cargo.toml --test shapes the_regimes -- --ignored --nocapture"]
fn the_regimes_for_the_paper() {
    let names =
        std::env::var("CAV_PAPER_SHAPES").ok().map(|v| v.split(',').map(str::to_owned).collect::<Vec<_>>());
    let list = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(", ");
    let mut entries = Vec::new();
    for (name, h) in REGIME_SHAPES {
        if names.as_ref().is_some_and(|l| !l.iter().any(|x| x == name)) {
            continue;
        }
        let Some(s) = shape(name) else { continue };
        let started = std::time::Instant::now();
        let (d, signal, errors) = regimes_of(&s, h);
        let per: Vec<String> = ["a", "b", "c", "d", "f", "g"]
            .iter()
            .enumerate()
            .map(|(k, key)| {
                format!("\"{key}\": [{}]", list(&errors.iter().map(|e| e[k]).collect::<Vec<_>>()))
            })
            .collect();
        entries.push(format!(
            "\"{name}\": {{\"pitch\": {h:e}, \"distances\": [{}], \"signal\": [{}], \"errors\": {{{}}}}}",
            list(&d),
            list(&signal),
            per.join(", ")
        ));
        println!("{name}: {:.1} s", started.elapsed().as_secs_f64());
    }
    let out = data().join("cavendish");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("regimes.json"), format!("{{{}}}\n", entries.join(",\n"))).unwrap();
}

// ---------------------------------------------------------------------------------------------
// Each mesh as one polyhedron (the table of whole meshes and the decimation table)

/// The most triangles `Faceted::new` takes (the engine's limit on a closed polyhedron).
const MAX_FACETED_TRIANGLES: usize = 500_000;

/// The meshes of the whole-mesh table and, with `-original`, the three scans before decimation.
const WHOLE: [&str; 9] = [
    "bunny",
    "spot",
    "dragon",
    "armadillo",
    "buddha",
    "bracket",
    "dragon-original",
    "armadillo-original",
    "buddha-original",
];

/// For the paper (`make.py whole`): `data/cavendish/whole.json`. Each mesh summed whole by the
/// closed form, centred on its centre of mass, a tower's lower launch point 1.5, 5 and 20 m from
/// the centre horizontally (level with it): the read of the mesh, of its point mass, of its mass
/// and second moments (l ≤ 2) and of its series to l = 3, phase, rad.
#[test]
#[ignore = "writes the paper's data and needs the prepared meshes (and the originals): cargo test --manifest-path oracle/Cargo.toml --test shapes the_whole -- --ignored --nocapture"]
fn the_whole_meshes_for_the_paper() {
    let list = |v: &[f64]| v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(", ");
    let names =
        std::env::var("CAV_PAPER_SHAPES").ok().map(|v| v.split(',').map(str::to_owned).collect::<Vec<_>>());
    let reader = comparison_reader();
    let mut entries = Vec::new();
    for name in WHOLE {
        if names.as_ref().is_some_and(|l| !l.iter().any(|x| x == name)) {
            continue;
        }
        let Some((vertices, triangles)) = read_obj(&meshes().join(format!("{name}.obj"))) else {
            eprintln!("{name}: absent: run `python scripts/shapes_meshes.py prepare` (and `originals`)");
            continue;
        };
        let started = std::time::Instant::now();
        // The engine's own limit on a closed polyhedron: the dragon (871,414 triangles) and the
        // Buddha (1,087,716) are beyond it, so their rows stay the research harness's (recorded).
        if triangles.len() > MAX_FACETED_TRIANGLES {
            println!(
                "{name}: {} triangles are more than the engine's {MAX_FACETED_TRIANGLES}: not read",
                triangles.len()
            );
            continue;
        }
        let soup: Vec<[Vec3; 3]> = triangles.iter().map(|t| t.map(|i| vertices[i as usize])).collect();
        let first = Faceted::new(&soup).unwrap_or_else(|why| panic!("{name}: {}", why.0));
        let centre = first.moments(DENSITY).centre;
        let soup: Vec<[Vec3; 3]> = soup.iter().map(|t| t.map(|v| v - centre)).collect();
        let faceted = Faceted::new(&soup).unwrap();
        let m = faceted.moments(DENSITY);
        let point = Mass::point(m.mass, |_| Vec3::ZERO);
        let l2 = Series { mass: m.mass, centre: Vec3::ZERO, second: m.second, third: [0.0; 10] };
        let l3 = Series { mass: m.mass, centre: Vec3::ZERO, second: m.second, third: m.third };
        let towers: Vec<Vec3> = DISTANCES.iter().map(|d| Vec3::new(-d, 0.0, 0.0)).collect();
        let read = |s: &dyn Source| -> Vec<f64> {
            towers.iter().map(|t| gradiometer(reader.read(*t, s, 10.0))).collect()
        };
        let radius = soup.iter().flatten().map(|v| v.length()).fold(0.0, f64::max);
        entries.push(format!(
            "\"{name}\": {{\"triangles\": {}, \"mass\": {:e}, \"radius\": {radius:e}, \"distances\": [{}], \"exact\": [{}], \"point\": [{}], \"l2\": [{}], \"l3\": [{}]}}",
            triangles.len(),
            m.mass,
            list(&DISTANCES),
            list(&read(&Exact(&faceted))),
            list(&read(&point)),
            list(&read(&l2)),
            list(&read(&l3)),
        ));
        println!("{name}: {} triangles, {:.1} s", triangles.len(), started.elapsed().as_secs_f64());
    }
    let out = data().join("cavendish");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("whole.json"), format!("{{{}}}\n", entries.join(",\n"))).unwrap();
}
