//! The leaf evaluator held to its criteria (TASK-S21-09; T3 and T14 of
//! `docs/research/emissive-light.md` §8). Written before the first run:
//!
//! - **Leaf error.** For a cube of side `a` (radiance 1) and receivers at `r / a` of 3, 4, 6, 8,
//!   8.01 and 12 from its centre, in 300 directions over the whole sphere (so every face
//!   presentation), the receiver's normal being toward the cube (normal incidence), each of the six
//!   axes, and two tilted ones: the worst absolute error of the leaf rule is at most **1 %** of the
//!   normal-incidence irradiance `a² / r²`. The reference is an independent quadrature (16 × 16
//!   points a face, each clipped at the horizon) where the cube is wholly above the receiver's
//!   plane, and a seeded stratified Monte Carlo (10⁴ points a face) where it straddles it (grazing).
//!   *Controls:* one point per face fails at 3a; the one point at the cube's centre fails at 6a.
//! - **Flux.** A cube of side 0.5 m at the centre of a closed 8 m room: the irradiance of each
//!   wall (100 × 100 midpoints) times its area, summed over the six walls, is the cube's flux
//!   `6 π a²` within **0.5 %**, for the leaf rule, for a node's six lobes at its centroid and for
//!   a Volume cell. *Control:* a sum that leaves out one wall is 16.6 % short.
//! - **Volume.** A Volume cell's irradiance on a sphere of 200 directions at 4 m is within **1 %**
//!   of a uniformly glowing cube (16³ isotropic points) of the same flux. *Control:* six Lambert
//!   lobes of the same total flux at its centre are, by `Σ max(d̂·ω, 0) = |ω|₁` against the mean
//!   `3/2`, 33 % too dim on an axis (`1/1.5`) and 15 % too bright on a body diagonal (`√3/1.5`):
//!   the worst over the sphere differs by at least 30 %. (The note's 73 % is `√3` against `1`, the
//!   same brightness on an axis rather than the same flux.)
//! - **Portable.** `atan_portable` is within `3·10⁻¹⁵` relative of the platform's `atan` over
//!   10⁴ arguments up to 10¹². *Control:* the series without the argument halving is off by more
//!   than 10⁻⁹ at 1.
//! - **Gate.** Its formula is the note's; it is monotone in `d`, `ε` and `A₂`; a gap `d ≤ e` fails
//!   it whatever `ε`.

use super::*;

/// SplitMix64, as a seeded source of floats in `[0, 1)`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `count` directions spread over the sphere (a Fibonacci lattice).
fn fibonacci(count: usize) -> Vec<[f64; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    (0..count)
        .map(|i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
            let r = (1.0 - z * z).sqrt();
            let a = golden * i as f64;
            [r * a.cos(), r * a.sin(), z]
        })
        .collect()
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let l = dot(v, v).sqrt();
    v.map(|c| c / l)
}

fn cube(side: f64) -> Cube {
    Cube { centre: [0.0; 3], side }
}

/// The receiver normals tried at the point `p`: toward the cube, each axis, two tilted ones.
fn normals(p: [f64; 3]) -> Vec<[f64; 3]> {
    let toward = unit(p.map(|v| -v));
    let mut out = vec![toward];
    for l in Lobe::FACES {
        out.push(l.normal().map(|v| v as f64));
    }
    out.push(unit([1.0, 1.0, 1.0]));
    out.push(unit([1.0, -2.0, 0.5]));
    out
}

/// Whether the whole cube is on the receiver's side of its horizon plane.
fn wholly_above(p: [f64; 3], n: [f64; 3], c: &Cube) -> bool {
    let h = 0.5 * c.side;
    (0..8).all(|i| {
        let corner = [0, 1, 2].map(|a| c.centre[a] + if i >> a & 1 == 1 { h } else { -h });
        dot(n, sub(corner, p)) > 0.0
    })
}

/// The cube's irradiance by a seeded Monte Carlo: on each face a `side × side` lattice of cells
/// with one uniformly random point in each (about `samples` points a face), each with its
/// `cosθ_e cosθ_r / ρ²` (clipped at both horizons).
fn monte_carlo(p: [f64; 3], n: [f64; 3], c: &Cube, samples: usize, seed: u64) -> f64 {
    let mut rng = Rng(seed);
    let g = (samples as f64).sqrt() as usize;
    let mut sum = 0.0;
    for lobe in Lobe::FACES {
        let axis = lobe.index() / 2;
        let (b, d) = ((axis + 1) % 3, (axis + 2) % 3);
        let nf = lobe.normal().map(|v| v as f64);
        let at = c.face_centre(lobe);
        let mut face = 0.0;
        for i in 0..g {
            for j in 0..g {
                let mut x = at;
                x[b] += ((i as f64 + rng.next()) / g as f64 - 0.5) * c.side;
                x[d] += ((j as f64 + rng.next()) / g as f64 - 0.5) * c.side;
                face += lambert_point(p, n, x, nf, 1.0);
            }
        }
        sum += face / (g * g) as f64 * c.side * c.side;
    }
    sum
}

/// The reference: quadrature where the cube is wholly above the plane, Monte Carlo where not.
fn reference(p: [f64; 3], n: [f64; 3], c: &Cube, seed: u64) -> (f64, bool) {
    if wholly_above(p, n, c) {
        (Lobe::FACES.iter().map(|&l| grid_points(p, n, c, l, 16)).sum(), false)
    } else {
        (monte_carlo(p, n, c, 10_000, seed), true)
    }
}

fn leaf(p: [f64; 3], n: [f64; 3], c: &Cube) -> f64 {
    let mode = LeafMode::for_distance(dot(sub(p, c.centre), sub(p, c.centre)).sqrt(), c.side);
    Lobe::FACES.iter().map(|&l| face_irradiance(p, n, c, l, mode)).sum()
}

/// One receiver case: the point, its normal, the reference irradiance and whether the reference is
/// a Monte Carlo (the cube straddles the horizon).
struct Case {
    p: [f64; 3],
    n: [f64; 3],
    truth: f64,
    grazing: bool,
}

/// The `r / a` the criteria are held at.
const RATIOS: [f64; 6] = [3.0, 4.0, 6.0, 8.0, 8.01, 12.0];

/// The references of every case at each `r / a` in [`RATIOS`], made once for the tests that share
/// them.
fn cases() -> &'static Vec<(f64, Vec<Case>)> {
    static CASES: std::sync::OnceLock<Vec<(f64, Vec<Case>)>> = std::sync::OnceLock::new();
    CASES.get_or_init(|| {
        let c = cube(0.5);
        RATIOS
            .iter()
            .map(|&ratio| {
                let r = ratio * c.side;
                let mut out = Vec::new();
                for (i, dir) in fibonacci(300).into_iter().enumerate() {
                    let p = dir.map(|v| v * r);
                    for (j, n) in normals(p).into_iter().enumerate() {
                        let (truth, grazing) = reference(p, n, &c, (i * 16 + j) as u64);
                        out.push(Case { p, n, truth, grazing });
                    }
                }
                (ratio, out)
            })
            .collect()
    })
}

/// Worst `|rule − reference| / (a²/r²)` over the directions and normals at `r / a`, and how many
/// of the cases straddled the horizon.
fn worst_leaf_error(ratio: f64, rule: impl Fn([f64; 3], [f64; 3], &Cube) -> f64) -> (f64, usize) {
    let c = cube(0.5);
    let r = ratio * c.side;
    let normal_incidence = c.side * c.side / (r * r);
    let (_, list) = cases().iter().find(|(q, _)| *q == ratio).expect("a ratio of the list");
    let worst =
        list.iter().map(|k| (rule(k.p, k.n, &c) - k.truth).abs() / normal_incidence).fold(0.0, f64::max);
    (worst, list.iter().filter(|k| k.grazing).count())
}

#[test]
fn the_leaf_rule_is_within_one_per_cent_of_the_normal_incidence_irradiance() {
    let mut any_straddled = 0;
    for ratio in RATIOS {
        let (worst, straddled) = worst_leaf_error(ratio, leaf);
        any_straddled += straddled;
        assert!(worst <= 0.01, "r = {ratio} a: worst error {worst:.5} of normal incidence");
    }
    // The grazing cases are in the sweep (the comparison with Monte Carlo is not vacuous).
    assert!(any_straddled > 100, "only {any_straddled} straddling cases");
}

#[test]
fn one_point_per_face_fails_at_three_sides_and_one_point_at_the_centre_at_six() {
    let one_point_per_face = |p, n, c: &Cube| -> f64 {
        Lobe::FACES.iter().map(|&l| face_irradiance(p, n, c, l, LeafMode::Point)).sum()
    };
    let (at_3, _) = worst_leaf_error(3.0, one_point_per_face);
    assert!(at_3 > 0.01, "one point per face at 3a: {at_3}");
    let centre_only = |p, n, c: &Cube| -> f64 {
        let w: [f64; 7] = [0, 1, 2, 3, 4, 5, 6].map(|i| if i < 6 { c.side * c.side } else { 0.0 });
        node_irradiance(p, n, &[c.centre; 7], &w)
    };
    let (at_6, _) = worst_leaf_error(6.0, centre_only);
    assert!(at_6 > 0.01, "the one point at the centre at 6a: {at_6}");
}

#[test]
fn the_exact_rectangle_equals_a_fine_quadrature_and_has_the_right_sign() {
    let c = cube(0.5);
    // Normal incidence on the +z face at 2 m: a²/r² to the first order.
    let p = [0.0, 0.0, 2.0];
    let e = face_irradiance(p, [0.0, 0.0, -1.0], &c, Lobe::PosZ, LeafMode::Exact);
    let q = grid_points(p, [0.0, 0.0, -1.0], &c, Lobe::PosZ, 128);
    assert!(e > 0.0 && (e - q).abs() < 1e-5 * q, "exact {e} against quadrature {q}");
    // Behind the face or the receiver's surface: nothing.
    assert_eq!(face_irradiance(p, [0.0, 0.0, 1.0], &c, Lobe::PosZ, LeafMode::Exact), 0.0);
    assert_eq!(face_irradiance(p, [0.0, 0.0, -1.0], &c, Lobe::NegZ, LeafMode::Exact), 0.0);
}

/// Σ E · A over the six walls of an 8 m room around the origin, `walls` of them counted.
fn wall_sum(irradiance: impl Fn([f64; 3], [f64; 3]) -> f64, skip: Option<usize>) -> f64 {
    let half = 4.0;
    let m = 100;
    let step = 2.0 * half / f64::from(m);
    let mut total = 0.0;
    for (w, lobe) in Lobe::FACES.iter().enumerate() {
        if Some(w) == skip {
            continue;
        }
        let nw = lobe.normal().map(|v| v as f64); // the wall's outward normal
        let axis = lobe.index() / 2;
        let (b, d) = ((axis + 1) % 3, (axis + 2) % 3);
        for i in 0..m {
            for j in 0..m {
                let mut p = [0.0; 3];
                p[axis] = half * nw[axis];
                p[b] = -half + (f64::from(i) + 0.5) * step;
                p[d] = -half + (f64::from(j) + 0.5) * step;
                total += irradiance(p, nw.map(|v| -v)) * step * step;
            }
        }
    }
    total
}

#[test]
fn a_closed_rooms_walls_sum_to_the_cubes_flux() {
    let c = cube(0.5);
    let flux = 6.0 * std::f64::consts::PI * c.side * c.side;
    let leaf_rule = |p, n| leaf(p, n, &c);
    let leaf_sum = wall_sum(leaf_rule, None);
    assert!((leaf_sum / flux - 1.0).abs() <= 0.005, "leaf rule: {}", leaf_sum / flux);
    let w6 = [
        c.side * c.side,
        c.side * c.side,
        c.side * c.side,
        c.side * c.side,
        c.side * c.side,
        c.side * c.side,
        0.0,
    ];
    let node_sum = wall_sum(|p, n| node_irradiance(p, n, &[c.centre; 7], &w6), None);
    assert!((node_sum / flux - 1.0).abs() <= 0.005, "node lobes: {}", node_sum / flux);
    let volume_sum = wall_sum(|p, n| volume_irradiance(p, n, &c), None);
    assert!((volume_sum / flux - 1.0).abs() <= 0.005, "volume: {}", volume_sum / flux);
    // Control: a wall dropped misses a sixth of it.
    for skip in 0..6 {
        let short = wall_sum(leaf_rule, Some(skip));
        let miss = 1.0 - short / flux;
        assert!((miss - 1.0 / 6.0).abs() < 0.01 && miss > 0.15, "wall {skip} dropped: {miss}");
    }
}

#[test]
fn a_volume_cell_is_isotropic_and_six_lambert_lobes_are_not() {
    let c = cube(0.5);
    let r = 4.0;
    let sub_n: i32 = 16;
    let step = c.side / f64::from(sub_n);
    let mut worst = 0.0f64;
    let mut worst_lobes = 0.0f64;
    let w6 = [
        c.side * c.side,
        c.side * c.side,
        c.side * c.side,
        c.side * c.side,
        c.side * c.side,
        c.side * c.side,
        0.0,
    ];
    // 200 directions over the sphere, the six axes and the eight body diagonals.
    let mut dirs = fibonacci(200);
    dirs.extend(Lobe::FACES.iter().map(|l| l.normal().map(|v| v as f64)));
    dirs.extend((0..8).map(|i| unit([0, 1, 2].map(|a| if i >> a & 1 == 1 { 1.0 } else { -1.0 }))));
    for dir in dirs {
        let p = dir.map(|v| v * r);
        let n = unit(p.map(|v| -v));
        let mut truth = 0.0;
        // A uniformly glowing cube of the cell's flux: weight 6 a² shared over sub_n³ points.
        for i in 0..sub_n {
            for j in 0..sub_n {
                for k in 0..sub_n {
                    let x = [i, j, k].map(|q| (f64::from(q) + 0.5) * step - 0.5 * c.side);
                    truth += isotropic_point(p, n, x, 6.0 * c.side * c.side / f64::from(sub_n.pow(3)));
                }
            }
        }
        worst = worst.max((volume_irradiance(p, n, &c) / truth - 1.0).abs());
        worst_lobes = worst_lobes.max((node_irradiance(p, n, &[c.centre; 7], &w6) / truth - 1.0).abs());
    }
    assert!(worst <= 0.01, "a volume cell against the glowing cube: {worst}");
    assert!(worst_lobes >= 0.3, "six Lambert lobes differ by only {worst_lobes}");
}

#[test]
fn the_portable_arctangent_matches_the_platforms() {
    let mut rng = Rng(7);
    let mut worst = 0.0f64;
    for i in 0..10_000 {
        let x = (rng.next() - 0.5) * 2.0 * 10f64.powf(rng.next() * 12.0 - 6.0);
        let x = if i % 7 == 0 { f64::from(i % 100) * 0.01 - 0.5 } else { x };
        let (mine, theirs) = (atan_portable(x), x.atan());
        let err = if theirs == 0.0 { mine.abs() } else { ((mine - theirs) / theirs).abs() };
        worst = worst.max(err);
    }
    assert!(worst <= 3e-15, "worst relative error {worst}");
    assert!(atan_portable(f64::NAN).is_nan());
    assert!((atan2_nonneg(0.0, -1.0) - std::f64::consts::PI).abs() < 1e-15);
    assert_eq!(atan2_nonneg(1.0, 0.0), FRAC_PI_2);
    // Control: the series without the halving is wrong at 1.
    let unhalved = series(1.0);
    assert!((unhalved - std::f64::consts::FRAC_PI_4).abs() > 1e-9);
}

#[test]
fn the_gate_is_the_notes_formula() {
    // 3 A₂ / (d − e)⁴ ≤ ε Φ / d²: A₂ = 2, Φ = 1000, d = 10, e = 2: 6 / 4096 = 1.46e-3 against ε·10.
    assert!(gate_passes(2.0, 1000.0, 10.0, 2.0, 1.5e-4));
    assert!(!gate_passes(2.0, 1000.0, 10.0, 2.0, 1.4e-4));
    // Monotone: closer fails sooner, more spread fails sooner, a looser ε passes sooner.
    assert!(!gate_passes(2.0, 1000.0, 9.0, 2.0, 1.5e-4) || gate_passes(2.0, 1000.0, 10.0, 2.0, 1.5e-4));
    assert!(!gate_passes(4.0, 1000.0, 10.0, 2.0, 1.5e-4));
    assert!(gate_passes(4.0, 1000.0, 10.0, 2.0, 3.0e-4));
    // Inside the reach nothing passes, whatever ε.
    assert!(!gate_passes(0.0, 1000.0, 2.0, 2.0, 1e9));
    assert!(!gate_passes(0.0, 1000.0, 1.0, 2.0, 1e9));
    assert!(!gate_passes(f64::NAN, 1000.0, 10.0, 2.0, 1.0));
    // The fit rule it is compared against.
    assert!(fit_passes(1.0, 10.0, 0.05) && !fit_passes(1.0, 1.0, 0.05));
}

/// Criterion (review of PR 413, MINOR 3), written before the run: the Monte Carlo reference of the
/// straddling cases at `r = 4 a` (where the leaf error is greatest) has a standard error well under
/// the tolerance it checks: the 10⁴-point reference differs from one of 9 × 10⁴ points, seeded
/// otherwise, by at most **0.1 %** of normal incidence over 40 directions and every normal.
/// *Control:* a reference of 25 points a face differs by more than that.
#[test]
fn the_monte_carlo_reference_is_finer_than_the_tolerance_it_checks() {
    let c = cube(0.5);
    let r = 4.0 * c.side;
    let normal_incidence = c.side * c.side / (r * r);
    let (mut fine, mut coarse, mut straddling) = (0.0f64, 0.0f64, 0);
    for (i, dir) in fibonacci(40).into_iter().enumerate() {
        let p = dir.map(|v| v * r);
        for (j, n) in normals(p).into_iter().enumerate() {
            if wholly_above(p, n, &c) {
                continue;
            }
            straddling += 1;
            let seed = (i * 16 + j) as u64;
            let base = monte_carlo(p, n, &c, 10_000, seed);
            let big = monte_carlo(p, n, &c, 90_000, seed + 1000);
            fine = fine.max((base - big).abs() / normal_incidence);
            coarse = coarse.max((monte_carlo(p, n, &c, 25, seed) - big).abs() / normal_incidence);
        }
    }
    println!("monte carlo: {straddling} cases, 10^4 vs 9e4: {fine:.5}, 25 vs 9e4: {coarse:.5}");
    assert!(straddling > 40, "only {straddling} straddling cases");
    assert!(fine <= 0.001, "the reference moves {fine} of normal incidence between 10^4 and 9e4 points");
    assert!(coarse > 0.001, "a coarse reference moves only {coarse}: the test cannot tell");
}
