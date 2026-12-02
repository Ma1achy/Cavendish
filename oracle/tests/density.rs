//! D'Urso & Trotta 2017's cubic depth-law prism (TASK-S6-07, `docs/slices/S6.md` §3 row D4):
//! `g_z` of the voxelised prism from its cells' exact moments, against their Table 1.
//!
//! The fixture `fixtures/paper/durso_trotta_2017_table_1.txt` is Table 1's analytical column
//! (p. 816), read from the page image; its header quotes the prism, the law (Eq. 162), the sign and
//! G. The prism `[10, 20] × [10, 20] × [0, 8]` km, z positive down (the paper's frame, kept here),
//! density `Δρ(z) = −747.7 + 203.435z − 26.764z² + 1.4247z³` kg/m³ with z in km.
//!
//! **The read.** The prism is cut into cells 40 m on a side (250 × 250 × 200; at 25 m the worst
//! gated error was 6.6e-12 and the run 500 s, at 50 m 1.05e-10; TASK-S6-07.md §4.1). The density depends
//! on z alone, so every cell of a layer has the same moments about its own centre: one
//! `cav_core::density::box_moments` call a layer gives them exactly (a cubic, by its exact rule).
//! Each cell's `g_z` is then summed to third order (monopole, quadrupole, octupole about its centre
//! of mass), with compensation. At the gated points (off the top face, 5 km or more from the prism)
//! a cell is at most `s/R = 0.008` of its distance, where the fourth order a uniform cube leaves out
//! is about `(s/2)⁴ Q₄/R⁴ ≈ 1e-10` of its field, and less summed (the cells' terms partly cancel):
//! the measurement says (the row asks 1e-10 of `g_z` for the left-out orders; a miss there shows
//! as an error past 1e-9 here).
//!
//! The law is negative everywhere in the prism (a density contrast); the core's integrator refuses
//! matter that weighs less than nothing, so the cells are integrated at `−Δρ` and the sum negated.

use cav_core::Vec3;
use cav_core::density::{DensityField, box_moments};
use cav_core::voxel::Aabb;

/// G as the paper used it (p. 813), m³ kg⁻¹ s⁻².
const G_PAPER: f64 = 6.67259e-11;

/// One row of the fixture: the point (km) and `g_z` (mGal), and whether it is on the top face.
struct Row {
    point: [f64; 3],
    gz: f64,
    top: bool,
}

fn rows() -> Vec<Row> {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/paper/durso_trotta_2017_table_1.txt");
    let text = std::fs::read_to_string(path).expect("the fixture");
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f64> = l.split_whitespace().map(|w| w.parse().expect("a number")).collect();
            Row { point: [v[0], v[1], v[2]], gz: v[3], top: v[4] == 1.0 }
        })
        .collect()
}

/// Eq. (162)'s coefficients, kg/m³ per km^k, k = 0 to 3.
const EQ_162: [f64; 4] = [-747.7, 203.435, -26.764, 1.4247];

/// Zhang & Jiang 2017 Eq. (54)'s, g/cm³ per m^k.
const EQ_54: [f64; 4] = [-0.7477, 2.03435e-4, -2.6764e-8, 1.4247e-12];

#[test]
fn the_two_printings_of_the_law_agree() {
    // The fixture's first check ([D] §1.3 item 7): Eq. (54) in g/cm³ with ζ in metres is Eq. (162)
    // in kg/m³ with z in km: ×1000 for the density, ×1000^k for the length. Control: the length's
    // factor left out disagrees.
    for (k, (a, b)) in EQ_54.iter().zip(EQ_162).enumerate() {
        let converted = a * 1000.0 * 1000f64.powi(k as i32);
        assert!((converted - b).abs() <= 1e-12 * b.abs(), "term {k}: {converted} against {b}");
    }
    assert!((EQ_54[1] * 1000.0 - EQ_162[1]).abs() > 1.0);
}

/// `g_z / G` (kg/m²; the paper's sign: positive down, toward a positive mass below) at `p`
/// (metres, the paper's frame) of a cell of moments `(mass, centre, second, third)` read to third
/// order.
fn cell_gz(mass: f64, c: Vec3, second: &[f64; 6], third: &[f64; 10], p: Vec3) -> f64 {
    // V/G = −M/r − (3 d·S·d − r² tr S)/(2r⁵) − (5 C − 3 r² L)/(2 r⁷), d = p − c; a_z = −∂V/∂p_z.
    let d = p - c;
    let d = [d.x, d.y, d.z];
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let r = r2.sqrt();
    let s = |a: usize, b: usize| {
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        second[match (a, b) {
            (0, 0) => 0,
            (1, 1) => 1,
            (2, 2) => 2,
            (0, 1) => 3,
            (0, 2) => 4,
            _ => 5,
        }]
    };
    let t = |a: usize, b: usize, c: usize| {
        let mut x = [a, b, c];
        x.sort_unstable();
        third[match (x[0], x[1], x[2]) {
            (0, 0, 0) => 0,
            (1, 1, 1) => 1,
            (2, 2, 2) => 2,
            (0, 0, 1) => 3,
            (0, 0, 2) => 4,
            (0, 1, 1) => 5,
            (1, 1, 2) => 6,
            (0, 2, 2) => 7,
            (1, 2, 2) => 8,
            _ => 9,
        }]
    };
    let trace = s(0, 0) + s(1, 1) + s(2, 2);
    let sd: Vec<f64> = (0..3).map(|a| (0..3).map(|b| s(a, b) * d[b]).sum()).collect();
    let dsd: f64 = (0..3).map(|a| d[a] * sd[a]).sum();
    let mut c3 = 0.0;
    let mut dc3 = 0.0; // ∂C/∂d_z
    for a in 0..3 {
        for b in 0..3 {
            dc3 += 3.0 * t(a, b, 2) * d[a] * d[b];
            for c in 0..3 {
                c3 += t(a, b, c) * d[a] * d[b] * d[c];
            }
        }
    }
    let l: f64 = (0..3).map(|a| (0..3).map(|c| t(a, a, c) * d[c]).sum::<f64>()).sum();
    let dl: f64 = (0..3).map(|a| t(a, a, 2)).sum();
    let (r3, r5, r7, r9) = (r2 * r, r2 * r2 * r, r2 * r2 * r2 * r, r2 * r2 * r2 * r2 * r);
    let dz = d[2];
    let dv_mono = mass * dz / r3;
    let dv_quad =
        -((6.0 * sd[2] - 2.0 * dz * trace) / (2.0 * r5) - 5.0 * dz * (3.0 * dsd - r2 * trace) / (2.0 * r7));
    let dv_oct = -((5.0 * dc3 - 6.0 * dz * l - 3.0 * r2 * dl) / (2.0 * r7)
        - 7.0 * dz * (5.0 * c3 - 3.0 * r2 * l) / (2.0 * r9));
    -(dv_mono + dv_quad + dv_oct)
}

/// Table 1's points' `g_z` (mGal) from the voxelised prism, cells `side` metres, the law's
/// coefficients `law` (Eq. 162's units).
fn voxel_gz(points: &[Vec3], side: f64, law: [f64; 4]) -> Vec<f64> {
    let (nx, nz) = ((10_000.0 / side).round() as usize, (8_000.0 / side).round() as usize);
    let negated = DensityField::Polynomial(vec![
        ([0, 0, 1], -law[1] / 1e3),
        ([0, 0, 2], -law[2] / 1e6),
        ([0, 0, 3], -law[3] / 1e9),
    ]);
    // Neumaier sums, one a point, each thread its own layers (k ≡ thread mod threads), then the
    // threads' sums added in order: the same bits on any machine with the same thread count.
    let threads = 4;
    let half = 0.5 * side;
    let partial: Vec<Vec<(f64, f64)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|thread| {
                let negated = &negated;
                scope.spawn(move || {
                    let mut sums = vec![(0.0f64, 0.0f64); points.len()];
                    for k in (thread..nz).step_by(threads) {
                        let (z0, z1) = (k as f64 * side, (k + 1) as f64 * side);
                        let cell = Aabb::new(Vec3::new(-half, -half, z0), Vec3::new(half, half, z1));
                        let (m, _) = box_moments(-law[0], negated, &cell).expect("the layer's cell");
                        for i in 0..nx {
                            let x = 10_000.0 + (i as f64 + 0.5) * side;
                            for j in 0..nx {
                                let y = 10_000.0 + (j as f64 + 0.5) * side;
                                let c = m.centre + Vec3::new(x, y, 0.0);
                                for (p, (sum, carry)) in points.iter().zip(sums.iter_mut()) {
                                    let term = cell_gz(m.mass, c, &m.second, &m.third, *p);
                                    let t = *sum + term;
                                    *carry += if sum.abs() >= term.abs() {
                                        (*sum - t) + term
                                    } else {
                                        (term - t) + *sum
                                    };
                                    *sum = t;
                                }
                            }
                        }
                    }
                    sums
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a thread of the sum")).collect()
    });
    let mut sums = vec![(0.0f64, 0.0f64); points.len()];
    for part in partial {
        for ((sum, carry), (s, c)) in sums.iter_mut().zip(part) {
            for term in [s, c] {
                let t = *sum + term;
                *carry += if sum.abs() >= term.abs() { (*sum - t) + term } else { (term - t) + *sum };
                *sum = t;
            }
        }
    }
    // Negated back (the contrast is −(the integrated law)); G; m/s² to mGal.
    sums.into_iter().map(|(s, c)| -(s + c) * G_PAPER * 1e5).collect()
}

#[test]
fn durso_trotta_2017_table_1() {
    // D4: g_z at Table 1's points off the top face (16 of 28) within 1e-9 relative of the printed
    // analytical values; the 12 on the top face (or its edge) recorded, not gated. Control: the
    // law's cubic term dropped misses by ≥ 1e-6.
    let rows = rows();
    assert_eq!(rows.len(), 28);
    let points: Vec<Vec3> = rows.iter().map(|r| Vec3::from_array(r.point.map(|c| c * 1e3))).collect();
    let got = voxel_gz(&points, 40.0, EQ_162);
    let mut worst = 0f64;
    for (row, g) in rows.iter().zip(&got) {
        let error = (g - row.gz).abs() / row.gz.abs();
        eprintln!(
            "({:>4}, {:>4}, 0) km: {g:+.15e} against {:+.15e} mGal: {error:.2e}{}",
            row.point[0],
            row.point[1],
            row.gz,
            if row.top { " (top face: recorded)" } else { "" }
        );
        if !row.top {
            worst = worst.max(error);
        }
    }
    eprintln!("worst off the top face: {worst:.2e}");
    assert!(worst <= 1e-9, "{worst:e}");
    // Control, at the first gated point on coarser cells: the cubic term dropped misses.
    let first = rows.iter().position(|r| !r.top).unwrap();
    let dropped = voxel_gz(&points[first..=first], 100.0, [EQ_162[0], EQ_162[1], EQ_162[2], 0.0])[0];
    let miss = (dropped - rows[first].gz).abs() / rows[first].gz.abs();
    assert!(miss >= 1e-6, "{miss:e}");
}
