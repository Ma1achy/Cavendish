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
const TECHNIQUES: [&str; 7] = ["a", "b", "c", "d", "e", "cs", "ds"];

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
            (w[0] == name).then(|| Vec3::new(w[2].parse().unwrap(), w[3].parse().unwrap(), w[4].parse().unwrap()))
        })
        .collect();
    assert_eq!(towers.len(), DISTANCES.len(), "{name}: towers.txt");
    Some(Shapely { name, faceted, mesh, size: extent.x.max(extent.y).max(extent.z), towers })
}

/// A uniform polyhedron as a source, by the closed form: the reference read (as `benchmark.rs`).
struct Exact<'a>(&'a Faceted);

impl Source for Exact<'_> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _time: cav_core::time::Time) -> [f64; 2] {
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
fn one_lattice(s: &Shapely, n: u32, placement: [f64; 3], reference: &[f64], analytic: &[f64]) -> Lattice {
    let reader = comparison_reader();
    let h = s.size / f64::from(n);
    let mass = DENSITY * s.faceted.volume();
    let unbounded = Budget { work: u64::MAX, ..Budget::DEFAULT };
    let one = lattice(&s.mesh, h, placement, 1);
    let counted = voxelise(&s.mesh, &one, mass, 0).unwrap();
    let raw = DENSITY * h.powi(3) * counted.samples as f64 / mass;
    let sampled = voxelise(&s.mesh, &lattice(&s.mesh, h, placement, 4), mass, 0).unwrap();
    let cut = voxelise_cut(&s.mesh, &lattice(&s.mesh, h, placement, 4), Weight::Density(DENSITY), 0, unbounded).unwrap();
    let read = |tree: &VoxTree, representation: Representation, t: Vec3| {
        gradiometer(reader.read(t, &TreeBody::read_as(tree, representation, |_| Vec3::ZERO), 10.0))
    };
    // (e): the exact pieces within three cells of an arm; none if they would pass the pieces' budget.
    let solids = piece_solids(&s.mesh, &cut).ok();
    let piece_triangles =
        solids.as_ref().map_or(0, |v| v.iter().flat_map(|p| &p.parts).map(|(_, f)| f.faces().len()).sum());
    let pieces =
        solids.map(|solids| TreeBody::with_pieces(&cut, solids, |_: cav_core::time::Time| Vec3::ZERO));
    let exact = |t: Vec3| pieces.as_ref().map_or(f64::NAN, |body| gradiometer(reader.read(t, body, 10.0)));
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
                    "cs" => ball.as_ref().map_or(0.0, |b| read(b, Representation::Centroid, *t) - analytic[i]),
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
    let signal: Vec<f64> = s.towers.iter().map(|t| gradiometer(engine.read(*t, &Exact(&s.faceted), 10.0))).collect();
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
        "{{\"shape\": \"{}\", \"n\": {n}, \"size\": {:e}, \"pitch\": {:e}, \"triangles\": {}, \"distances\": [{}], \
         \"signal\": [{}], \"reference\": [{}], \"analytic\": [{}], \"leaves\": [{}], \"cuts\": [{}], \"piece_triangles\": [{}], \"errors\": {{",
        s.name,
        s.size,
        s.size / f64::from(n),
        s.mesh.triangles.len(),
        list(&DISTANCES),
        list(&signal),
        list(&reference),
        list(&analytic),
        results.iter().map(|l| format!("[{}, {}, {}]", l.leaves[0], l.leaves[1], l.leaves[2])).collect::<Vec<_>>().join(", "),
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
    let pick = |var: &str| std::env::var(var).ok().map(|v| v.split(',').map(str::to_owned).collect::<Vec<_>>());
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
