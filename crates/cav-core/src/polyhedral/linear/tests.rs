//! The linear-density kernel's tests (TASK-S6-16): rows L1–L8 of `docs/slices/S6/TASK-S6-16.md`
//! §3, each with its control; L8's slope test is the S6 brief's D9 (`docs/slices/S6.md`).
//!
//! The fixture is Holstein et al. 1999's target (App. A), with Holstein 2003's linear density
//! (App. C), in units of the target scale `α = 24` and with `Gρ̄ = 1`, exactly as both papers
//! print their tables (`docs/research/s6-density-and-skinning.md` §1.4).

use super::*;
use crate::voxel::mesh::box_mesh;

use std::f64::consts::PI;

/// Holstein 1999 App. A: the vertices (x, y, z), z up, in the paper's length units.
const VERTICES: [[i32; 3]; 10] = [
    [10, 10, -12],
    [10, -10, -12],
    [-10, -10, -12],
    [-10, 10, -12],
    [-20, 30, -12],
    [30, 30, -12],
    [20, 20, -22],
    [20, -30, -22],
    [-20, -30, -22],
    [-20, 20, -22],
];

/// Holstein 1999 App. A: the facets, 1-based vertex numbers, right-handed about the outward normal.
const FACETS: [&[u32]; 8] = [
    &[1, 6, 5, 4, 3, 2],
    &[1, 2, 8, 7],
    &[2, 3, 9, 8],
    &[3, 4, 10, 9],
    &[4, 5, 10],
    &[5, 6, 7, 10],
    &[1, 7, 6],
    &[7, 8, 9, 10],
];

/// The target's length scale, in the paper's units.
const ALPHA: f64 = 24.0;

/// The target in units of `α`, its facets fanned from their first vertex (the hexagon's first
/// vertex is its reflex one, from which the fan stays inside it). `moved` is added to vertex 7
/// (a control's perturbation; zero for the target itself).
fn target_with(moved: Vec3) -> Faceted {
    let mut vertices: Vec<Vec3> = VERTICES
        .iter()
        .map(|v| Vec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])) * (1.0 / ALPHA))
        .collect();
    vertices[6] = vertices[6] + moved;
    let mut triangles = Vec::new();
    for facet in FACETS {
        for k in 1..facet.len() - 1 {
            triangles.push([facet[0] - 1, facet[k] - 1, facet[k + 1] - 1]);
        }
    }
    Faceted::indexed(vertices, &triangles).unwrap()
}

/// The kernel with the density as a [`LinearDensity`].
fn linear(solid: &Faceted, d: LinearDensity, p: Vec3) -> LinearField {
    solid.field_linear(d.at_origin, d.gradient, p)
}

fn target() -> Faceted {
    target_with(Vec3::ZERO)
}

/// Holstein 2003 eq. (C-5): `ρ/ρ̄ = A + (αB)·(R/α)`, `A = −80/645`, `αB = (24·4/645)(1, 2, −10)`.
fn holstein_density() -> LinearDensity {
    let b = 24.0 * 4.0 / 645.0;
    LinearDensity { at_origin: -80.0 / 645.0, gradient: Vec3::new(b, 2.0 * b, -10.0 * b) }
}

/// Holstein 2003 eq. (C-3): the centroid, in units of `α`.
const CENTROID: Vec3 = Vec3::new(40.0 / 2112.0, 250.0 / 2112.0, -1541.0 / 2112.0);

/// Holstein's dimensionless potential `V̂ = V/α²` (positive: `G∫ρ/r`), from the kernel's `V/G`.
fn v_hat(solid: &Faceted, density: LinearDensity, p: Vec3) -> f64 {
    -linear(solid, density, p).potential
}

// ---------------------------------------------------------------------------------------------
// L1: Holstein 2003 Tables 2-3, the 54 printed potentials.

/// Holstein 2003 Table 2 (about the origin, exterior) and Table 3 (about the centroid,
/// interior): `V̂` on a grid of step 0.001 α, keyed `(i, j, k)` in {−1, 0, 1}, 10 figures. Table
/// 2's last block prints `V0−+` where the grid needs `V+−+`; it is placed by position.
const TABLE_2: [((i8, i8, i8), f64); 27] = [
    ((-1, 1, 1), 1.063_371_956_0),
    ((-1, 0, 1), 1.063_223_432_2),
    ((-1, -1, 1), 1.063_074_455_6),
    ((-1, 1, 0), 1.064_246_150_5),
    ((-1, 0, 0), 1.064_097_361_9),
    ((-1, -1, 0), 1.063_948_119_7),
    ((-1, 1, -1), 1.065_121_568_0),
    ((-1, 0, -1), 1.064_972_514_0),
    ((-1, -1, -1), 1.064_823_005_8),
    ((0, 1, 1), 1.063_402_847_5),
    ((0, 0, 1), 1.063_254_306_5),
    ((0, -1, 1), 1.063_105_312_7),
    ((0, 1, 0), 1.064_277_103_4),
    ((0, 0, 0), 1.064_128_297_6),
    ((0, -1, 0), 1.063_979_038_2),
    ((0, 1, -1), 1.065_152_582_5),
    ((0, 0, -1), 1.065_003_511_2),
    ((0, -1, -1), 1.064_853_985_8),
    ((1, 1, 1), 1.063_432_971_2),
    ((1, 0, 1), 1.063_284_413_3),
    ((1, -1, 1), 1.063_135_402_5),
    ((1, 1, 0), 1.064_307_287_1),
    ((1, 0, 0), 1.064_158_464_2),
    ((1, -1, 0), 1.064_009_187_9),
    ((1, 1, -1), 1.065_182_826_2),
    ((1, 0, -1), 1.065_033_737_9),
    ((1, -1, -1), 1.064_884_195_4),
];

const TABLE_3: [((i8, i8, i8), f64); 27] = [
    ((-1, 1, 1), 2.003_808_984_0),
    ((-1, 0, 1), 2.003_513_518_6),
    ((-1, -1, 1), 2.003_217_101_0),
    ((-1, 1, 0), 2.003_989_975_1),
    ((-1, 0, 0), 2.003_694_630_4),
    ((-1, -1, 0), 2.003_398_333_5),
    ((-1, 1, -1), 2.004_161_355_7),
    ((-1, 0, -1), 2.003_866_134_4),
    ((-1, -1, -1), 2.003_569_960_7),
    ((0, 1, 1), 2.003_900_401_4),
    ((0, 0, 1), 2.003_604_907_5),
    ((0, -1, 1), 2.003_308_461_5),
    ((0, 1, 0), 2.004_081_392_8),
    ((0, 0, 0), 2.003_786_019_7),
    ((0, -1, 0), 2.003_489_694_4),
    ((0, 1, -1), 2.004_252_772_9),
    ((0, 0, -1), 2.003_957_523_1),
    ((0, -1, -1), 2.003_661_321_0),
    ((1, 1, 1), 2.003_989_812_5),
    ((1, 0, 1), 2.003_694_290_4),
    ((1, -1, 1), 2.003_397_816_2),
    ((1, 1, 0), 2.004_170_805_1),
    ((1, 0, 0), 2.003_875_403_8),
    ((1, -1, 0), 2.003_579_050_3),
    ((1, 1, -1), 2.004_342_185_3),
    ((1, 0, -1), 2.004_046_907_3),
    ((1, -1, -1), 2.003_750_677_1),
];

/// Half a unit in the tenth figure of the tables' values (all between 1 and 10).
const HALF_TENTH_FIGURE: f64 = 5e-11;

/// The grid point `(i, j, k)` about `centre`, step 0.001 α.
fn grid(centre: Vec3, (i, j, k): (i8, i8, i8)) -> Vec3 {
    centre + Vec3::new(f64::from(i), f64::from(j), f64::from(k)) * 1e-3
}

/// Over both tables: the number of the 54 potentials not within half a unit of their last
/// printed figure, and the worst `|ours − printed|`.
fn against_the_tables(solid: &Faceted, density: LinearDensity) -> (usize, f64) {
    let (mut misses, mut worst) = (0, 0f64);
    for (centre, table) in [(Vec3::ZERO, &TABLE_2), (CENTROID, &TABLE_3)] {
        for &(at, printed) in table {
            let d = (v_hat(solid, density, grid(centre, at)) - printed).abs();
            worst = worst.max(d);
            if d > HALF_TENTH_FIGURE {
                misses += 1;
            }
        }
    }
    (misses, worst)
}

cav_validate::case! {
    test: validation_linear_holstein_2003_potentials,
    name: "polyhedral.linear_holstein_2003_potentials",
    subsystem: "polyhedral",
    slice: "S6",
    reference: Paper,
    against: "Holstein 2003 Tables 2-3: the 54 ten-figure potentials V/alpha^2 of Holstein 1999's target with the linear density of eq. (C-5), on grids of step 0.001 alpha about the origin (outside) and the centroid (inside): how many miss half a unit in their last printed figure",
    unit: Count,
    tolerance: 0.0,
    measure: cav_validate::Measured::Error(against_the_tables(&target(), holstein_density()).0 as f64),
}

#[test]
fn holstein_2003_tables() {
    let (misses, worst) = against_the_tables(&target(), holstein_density());
    println!("L1: worst |V - printed| = {worst:e} (half a unit in the last figure: 5e-11)");
    assert_eq!(misses, 0);
    // Controls: the gradient's sign flipped, one vertex moved by 1e-6 α, and the same mass made
    // uniform each miss (nearly) every value.
    let d = holstein_density();
    let flipped = LinearDensity { at_origin: d.at_origin, gradient: -d.gradient };
    let uniform = LinearDensity::uniform(1.0);
    let moved = target_with(Vec3::new(1e-6, 0.0, 0.0));
    for (what, misses) in [
        ("flipped gradient", against_the_tables(&target(), flipped).0),
        ("uniform density", against_the_tables(&target(), uniform).0),
        ("vertex 7 moved by 1e-6 alpha", against_the_tables(&moved, d).0),
    ] {
        assert!(misses >= 50, "{what}: only {misses} of 54 potentials miss");
    }
}

// ---------------------------------------------------------------------------------------------
// L1b: Holstein 2003's exact derivatives at the two centres.

/// Holstein 2003 Tables 2-3, the "exact (∂)" field and tensor at the origin and at the centroid
/// (his closed form in double precision, 11 figures): `[∂x, ∂y, ∂z]` and the tensor's rows.
const ORIGIN_FIELD: [f64; 3] = [3.055_119_730_7e-2, 1.490_326_535_7e-1, -8.746_019_878_3e-1];
const ORIGIN_TENSOR: [[f64; 3]; 3] = [
    [-7.690_853_136_9e-1, 1.710_512_112_5e-2, -6.070_441_060_9e-2],
    [1.710_512_112_5e-2, -4.535_014_443_5e-1, -2.654_931_300_9e-1],
    [-6.070_441_060_9e-2, -2.654_931_300_9e-1, 1.222_586_758_0],
];
const CENTROID_FIELD: [f64; 3] = [9.038_682_447_7e-2, 2.958_493_763_3e-1, -1.763_110_517_3e-1];
const CENTROID_TENSOR: [[f64; 3]; 3] = [
    [-2.005_285_898_4, 2.831_924_342_8e-2, -2.786_584_431_9e-4],
    [2.831_924_342_8e-2, -9.522_260_594_9e-1, 1.219_983_547_4e-1],
    [-2.786_584_431_9e-4, 1.219_983_547_4e-1, -9.608_858_656_4],
];

/// Half a unit in the 11th significant figure of `x`.
fn half_eleventh(x: f64) -> f64 {
    0.5 * 10f64.powf(x.abs().log10().floor() - 10.0)
}

/// The number of Holstein's 24 printed derivatives (two fields, two tensors) not within half a
/// unit of their 11th figure, and the worst miss in those units.
fn against_the_derivatives(solid: &Faceted, density: LinearDensity) -> (usize, f64) {
    let (mut misses, mut worst) = (0, 0f64);
    for (p, field, tensor) in
        [(Vec3::ZERO, ORIGIN_FIELD, ORIGIN_TENSOR), (CENTROID, CENTROID_FIELD, CENTROID_TENSOR)]
    {
        let ours = linear(solid, density, p);
        let a = ours.attraction.to_array();
        let mut check = |got: f64, printed: f64| {
            let units = (got - printed).abs() / half_eleventh(printed);
            worst = worst.max(units);
            if units > 1.0 {
                misses += 1;
            }
        };
        for i in 0..3 {
            check(a[i], field[i]);
        }
        for i in 0..3 {
            for k in i..3 {
                check(ours.tensor[i][k], tensor[i][k]);
            }
        }
    }
    (misses, worst)
}

cav_validate::case! {
    test: validation_linear_holstein_2003_derivatives,
    name: "polyhedral.linear_holstein_2003_derivatives",
    subsystem: "polyhedral",
    slice: "S6",
    reference: Paper,
    against: "Holstein 2003 Tables 2-3: his exact field (3) and tensor (6) at the origin and at the centroid of Holstein 1999's target with the linear density, 11 printed figures: how many of the 18 miss half a unit in their last figure",
    unit: Count,
    tolerance: 0.0,
    measure: cav_validate::Measured::Error(against_the_derivatives(&target(), holstein_density()).0 as f64),
}

#[test]
fn the_derivatives_catch_a_flipped_gradient() {
    let (misses, worst) = against_the_derivatives(&target(), holstein_density());
    println!("L1b: worst miss {worst:.3} half-units of the 11th figure");
    assert_eq!(misses, 0);
    let d = holstein_density();
    let flipped = LinearDensity { at_origin: d.at_origin, gradient: -d.gradient };
    assert!(against_the_derivatives(&target(), flipped).0 >= 16);
}

// ---------------------------------------------------------------------------------------------
// L2: Holstein 1999 Table 2, the uniform target far out.

/// Holstein 1999 Table 2: `g_z(P)/g_z(0)` at `(±d, ±d, 0)`, `d = α/(γ√2)`, `γ = (100ε)^{1/ν}`,
/// `ε = 2⁻²³`; per row `ν` and the tracks `(d, d)`, `(−d, d)`, `(−d, −d)`, `(d, −d)`. Six figures.
const H99_TABLE_2: [(f64, [f64; 4]); 23] = [
    (8.2, [0.143850e-1, 0.138744e-1, 0.127866e-1, 0.128775e-1]),
    (8.0, [0.129110e-1, 0.124792e-1, 0.115341e-1, 0.116157e-1]),
    (6.0, [0.300636e-2, 0.295847e-2, 0.281636e-2, 0.283351e-2]),
    (5.8, [0.246391e-2, 0.242816e-2, 0.231851e-2, 0.233218e-2]),
    (5.6, [0.199156e-2, 0.196537e-2, 0.188229e-2, 0.189299e-2]),
    (5.4, [0.158518e-2, 0.156637e-2, 0.150470e-2, 0.151290e-2]),
    (5.2, [0.124023e-2, 0.122703e-2, 0.118228e-2, 0.118842e-2]),
    (5.0, [0.951840e-3, 0.942820e-3, 0.911163e-3, 0.915638e-3]),
    (4.8, [0.714855e-3, 0.708862e-3, 0.687103e-3, 0.690272e-3]),
    (4.6, [0.523877e-3, 0.520022e-3, 0.505547e-3, 0.507717e-3]),
    (4.4, [0.373372e-3, 0.370982e-3, 0.361704e-3, 0.363134e-3]),
    (4.2, [0.257763e-3, 0.256342e-3, 0.250642e-3, 0.251544e-3]),
    (4.0, [0.171547e-3, 0.170742e-3, 0.167407e-3, 0.167949e-3]),
    (3.8, [0.109423e-3, 0.108991e-3, 0.107148e-3, 0.107455e-3]),
    (3.6, [0.664217e-4, 0.662050e-4, 0.652516e-4, 0.654139e-4]),
    (3.4, [0.380350e-4, 0.379342e-4, 0.374780e-4, 0.375573e-4]),
    (3.2, [0.203220e-4, 0.202791e-4, 0.200802e-4, 0.201155e-4]),
    (3.0, [0.999136e-5, 0.997505e-5, 0.989745e-5, 0.991144e-5]),
    (2.8, [0.444021e-5, 0.443477e-5, 0.440833e-5, 0.441317e-5]),
    (2.6, [0.174244e-5, 0.174090e-5, 0.173327e-5, 0.173469e-5]),
    (2.4, [0.585275e-6, 0.584920e-6, 0.583132e-6, 0.583467e-6]),
    (2.2, [0.161273e-6, 0.161210e-6, 0.160889e-6, 0.160950e-6]),
    (2.0, [0.343509e-7, 0.343429e-7, 0.343019e-7, 0.343097e-7]),
];

/// Half a unit in the sixth significant figure of `x`.
fn half_sixth(x: f64) -> f64 {
    0.5 * 10f64.powf(x.abs().log10().floor() - 5.0)
}

/// `g_z` of the uniform target at `p` (units `Gρ = 1`, lengths in `α`), by the kernel named.
fn g_z(solid: &Faceted, linear: bool, p: Vec3) -> f64 {
    if linear {
        solid.field_linear(1.0, Vec3::ZERO, p).attraction.z
    } else {
        solid.field(1.0, p).attraction.z
    }
}

/// The number of Holstein 1999 Table 2's 92 values not within half a unit of their sixth figure,
/// for the uniform kernel (`linear` false) or the linear one with no gradient (true).
fn against_holstein_1999(solid: &Faceted, linear: bool) -> (usize, f64) {
    let epsilon = 2f64.powi(-23);
    let at_origin = g_z(solid, linear, Vec3::ZERO);
    let (mut misses, mut worst) = (0, 0f64);
    for (nu, row) in H99_TABLE_2 {
        let d = 1.0 / ((100.0 * epsilon).powf(1.0 / nu) * 2f64.sqrt());
        for ((sx, sy), printed) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)].into_iter().zip(row) {
            let ratio = g_z(solid, linear, Vec3::new(sx * d, sy * d, 0.0)) / at_origin;
            let units = (ratio - printed).abs() / half_sixth(printed);
            worst = worst.max(units);
            if units > 1.0 {
                misses += 1;
            }
        }
    }
    (misses, worst)
}

cav_validate::case! {
    test: validation_holstein_1999_uniform_table,
    name: "polyhedral.holstein_1999_uniform_table",
    subsystem: "polyhedral",
    slice: "S6",
    reference: Paper,
    against: "Holstein 1999 Table 2: g_z(P)/g_z(0) of the uniform target on four horizontal tracks out to d = 205 alpha (nu = 8.2 to 2.0), six figures, by the uniform kernel and by the linear kernel with no gradient: how many of the 2 x 92 miss half a unit in their last figure",
    unit: Count,
    tolerance: 0.0,
    measure: cav_validate::Measured::Error(
        (against_holstein_1999(&target(), false).0 + against_holstein_1999(&target(), true).0) as f64
    ),
}

#[test]
fn holstein_1999_catches_a_moved_vertex() {
    let (uniform, worst_uniform) = against_holstein_1999(&target(), false);
    let (linear, worst_linear) = against_holstein_1999(&target(), true);
    println!(
        "L2: worst miss {worst_uniform:.3} (uniform), {worst_linear:.3} (linear) half-units of the 6th figure"
    );
    assert_eq!((uniform, linear), (0, 0));
    // Control: vertex 7 moved by 1e-3 α (0.024 of the paper's units) breaks the table.
    let moved = target_with(Vec3::new(1e-3, 0.0, 0.0));
    let (misses, _) = against_holstein_1999(&moved, false);
    assert!(misses >= 46, "a moved vertex misses only {misses} of 92");
}

// ---------------------------------------------------------------------------------------------
// L3: no gradient is the uniform kernel.

/// Points about the target: outside, inside, on a face's plane and far.
fn probe_points() -> Vec<Vec3> {
    let mut points = vec![Vec3::ZERO, CENTROID, Vec3::new(0.1, 0.2, -0.5), Vec3::new(0.3, -0.4, -0.7)];
    for k in 0..40 {
        let t = f64::from(k);
        let dir = Vec3::new((1.3 * t).sin(), (0.7 * t + 0.4).cos(), (2.1 * t).sin()).normalised();
        points.push(CENTROID + dir * (0.05 + 0.1 * t));
    }
    points
}

/// The number of points where the linear kernel with no gradient differs from the uniform one,
/// in any bit of `V` or `g` (±0 taken as equal), and the worst relative difference.
fn uniform_limit(solid: &Faceted, density: LinearDensity) -> (usize, f64) {
    let (mut differ, mut worst) = (0, 0f64);
    for p in probe_points() {
        let a = solid.field(density.at_origin, p);
        let b = linear(solid, density, p);
        if a.potential != b.potential || a.attraction != b.attraction || a.solid_angle != b.solid_angle {
            differ += 1;
        }
        worst = worst
            .max((a.potential - b.potential).abs() / a.potential.abs())
            .max((a.attraction - b.attraction).length() / a.attraction.length());
    }
    (differ, worst)
}

cav_validate::case! {
    test: validation_linear_uniform_limit,
    name: "polyhedral.linear_uniform_limit",
    subsystem: "polyhedral",
    slice: "S6",
    reference: Exact,
    against: "the linear kernel with no gradient against the uniform kernel on Holstein's target at 44 points outside, inside and far: the number of points where V, g or the solid-angle sum differ in any bit",
    unit: Count,
    tolerance: 0.0,
    measure: cav_validate::Measured::Error(uniform_limit(&target(), LinearDensity::uniform(2650.0)).0 as f64),
}

#[test]
fn a_tiny_gradient_is_seen_by_the_uniform_limit() {
    // Control: a gradient of 1e-12 of the density per unit length is no longer bit for bit.
    let density = LinearDensity { at_origin: 2650.0, gradient: Vec3::new(0.0, 0.0, 2650.0 * 1e-12) };
    let (differ, worst) = uniform_limit(&target(), density);
    assert!(differ > 30 && worst > 0.0, "{differ} {worst:e}");
}

// ---------------------------------------------------------------------------------------------
// L4: Laplace and Poisson on the trace, and the tensor's symmetry.

/// Over the probe points: the worst `|tr T + Σω ρ(p)|` against `|T|` (Frobenius), and the worst
/// asymmetry `|T_ik − T_ki|` against `|T|`. `Σω` is 0 outside and 4π inside, so the first is
/// Laplace outside and Poisson (`−4πρ(p)`) inside; it is checked that both kinds occur.
fn traces(solid: &Faceted, density: LinearDensity, broken: bool) -> (f64, f64) {
    let (mut trace, mut symmetry) = (0f64, 0f64);
    let (mut inside, mut outside) = (0, 0);
    for p in probe_points() {
        let mut field = linear(solid, density, p);
        if broken {
            // The control: ∇∇(g·W) left out of the tensor.
            let parts = solid.linear_parts(density.gradient, p);
            for i in 0..3 {
                for k in 0..3 {
                    field.tensor[i][k] -= parts.hw[i][k];
                }
            }
        }
        let t = field.tensor;
        let norm = t.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
        let want = -field.solid_angle * density.at(p);
        if field.solid_angle > 6.0 {
            inside += 1;
        } else {
            outside += 1;
        }
        trace = trace.max((t[0][0] + t[1][1] + t[2][2] - want).abs() / norm);
        for (i, k) in [(0, 1), (0, 2), (1, 2)] {
            symmetry = symmetry.max((t[i][k] - t[k][i]).abs() / norm);
        }
    }
    assert!(inside >= 5 && outside >= 5, "{inside} inside, {outside} outside");
    (trace, symmetry)
}

cav_validate::case! {
    test: validation_linear_laplace_and_poisson,
    name: "polyhedral.linear_laplace_and_poisson",
    subsystem: "polyhedral",
    slice: "S6",
    reference: ClosedForm,
    against: "the trace of the linear kernel's tensor on Holstein's target at 44 points: 0 outside (Laplace), -4 pi rho(p) inside with the local density (Poisson); the worst |tr T - want| and the worst asymmetry, against |T|",
    unit: Relative,
    tolerance: 1e-13,
    measure: {
        let (trace, symmetry) = traces(&target(), holstein_density(), false);
        cav_validate::Measured::Error(trace.max(symmetry))
    },
}

#[test]
fn poisson_catches_a_missing_term_and_the_wrong_density() {
    let (trace, _) = traces(&target(), holstein_density(), true);
    assert!(trace > 1e-3, "the tensor without its gradient term still has the right trace: {trace:e}");
    // Holstein 2003 Table 3: −4π at the centroid, where ρ = ρ̄ = 1.
    let t = linear(&target(), holstein_density(), CENTROID).tensor;
    let tr = t[0][0] + t[1][1] + t[2][2];
    assert!((tr + 4.0 * PI).abs() < 1e-13, "{tr}");
    // Along the vertical through the centroid the trace is −4πρ(z) inside: linear in z.
    let d = holstein_density();
    for z in [-0.55, -0.6, -0.7, -0.8, -0.88] {
        let p = Vec3::new(CENTROID.x, CENTROID.y, z);
        let t = linear(&target(), d, p).tensor;
        let tr = t[0][0] + t[1][1] + t[2][2];
        assert!((tr + 4.0 * PI * d.at(p)).abs() < 1e-12, "z {z}: {tr} against {}", -4.0 * PI * d.at(p));
        // Control: the density at the centroid in place of the local one is wrong off it.
        assert!((tr + 4.0 * PI * d.at(CENTROID)).abs() > 1e-3 || (z - CENTROID.z).abs() < 0.02);
    }
}

// ---------------------------------------------------------------------------------------------
// L5: mass and centre of mass, exactly.

cav_validate::case! {
    test: validation_linear_mass_and_centre,
    name: "polyhedral.linear_mass_and_centre",
    subsystem: "polyhedral",
    slice: "S6",
    reference: ClosedForm,
    against: "the mass and centre of mass of Holstein's target under eq. (C-5), against the exact fractions: M = 1375/1296 (Gρ̄ = 1, alpha = 1: rho(centroid) = 1 makes it the volume of eq. (C-2)) and centre (389, 1607, -6323)/8514 (rationals, docs/research/s6-density-and-skinning/ fixture); the worst relative error",
    unit: Relative,
    tolerance: 1e-15,
    measure: {
        let (mass, centre) = target().linear_mass_and_centre(holstein_density());
        let want = Vec3::new(389.0, 1607.0, -6323.0) * (1.0 / 8514.0);
        cav_validate::Measured::Error(
            ((mass - 1375.0 / 1296.0).abs() / (1375.0 / 1296.0)).max((centre - want).length() / want.length())
        )
    },
}

#[test]
fn the_centre_of_mass_is_not_the_centroid_and_a_flipped_gradient_is_wrong() {
    let solid = target();
    let d = holstein_density();
    // The fixture's facts: ρ at the centroid is ρ̄ = 1 (eq. C-5), and the centroid is (C-3).
    assert!((d.at(CENTROID) - 1.0).abs() < 1e-15);
    let m = solid.moments(1.0);
    assert!((m.centre - CENTROID).length() < 1e-15, "{:?}", m.centre);
    // Controls: the uniform body's centre is the centroid, not the graded one's; a flipped
    // gradient gives the wrong mass.
    let want = Vec3::new(389.0, 1607.0, -6323.0) * (1.0 / 8514.0);
    let (_, centre) = solid.linear_mass_and_centre(LinearDensity::uniform(1.0));
    assert!((centre - want).length() > 1e-2);
    let (mass, _) =
        solid.linear_mass_and_centre(LinearDensity { at_origin: d.at_origin, gradient: -d.gradient });
    assert!((mass - 1375.0 / 1296.0).abs() > 0.1);
}

// ---------------------------------------------------------------------------------------------
// L6: the far field is a point mass plus a dipole.

/// `V/G` of a point mass `mass` at `centre` with dipole `dipole` (about `centre`), at `p`.
fn mass_and_dipole(mass: f64, centre: Vec3, dipole: Vec3, p: Vec3) -> f64 {
    let d = p - centre;
    let r = d.length();
    -(mass / r + dipole.dot(d) / (r * r * r))
}

/// The relative residual of `V` against a point mass plus dipole about the centroid, at
/// distances `ratio × size` from the centroid along a general direction, per ratio. With
/// `dipole_sign` −1 the dipole is reversed (the control).
fn far_residuals(dipole_sign: f64) -> Vec<(f64, f64)> {
    let solid = target();
    let d = holstein_density();
    let m = solid.moments(1.0);
    let mass = m.mass * d.at(m.centre);
    let [xx, yy, zz, xy, xz, yz] = m.second;
    let g = d.gradient;
    let dipole = Vec3::new(
        xx * g.x + xy * g.y + xz * g.z,
        xy * g.x + yy * g.y + yz * g.z,
        xz * g.x + yz * g.y + zz * g.z,
    ) * dipole_sign;
    let dir = Vec3::new(0.48, -0.31, 0.82).normalised();
    [4.0, 8.0, 16.0, 32.0]
        .into_iter()
        .map(|ratio| {
            let p = m.centre + dir * (ratio * solid.size());
            let v = linear(&solid, d, p).potential;
            (1.0 / ratio, (v - mass_and_dipole(mass, m.centre, dipole, p)).abs() / v.abs())
        })
        .collect()
}

cav_validate::case! {
    test: validation_linear_far_field_mass_and_dipole,
    name: "polyhedral.linear_far_field_mass_and_dipole",
    subsystem: "polyhedral",
    slice: "S6",
    reference: ClosedForm,
    against: "the linear kernel's V on Holstein's target against a point mass plus dipole (from the exact moments) at 4 to 32 sizes from the centroid: the relative residual is the quadrupole's, falling as (s/R)^2 (order 2 in s/R)",
    unit: Relative,
    tolerance: 1e-3,
    order: (2.0, 0.15),
    measure: cav_validate::Measured::Convergence(far_residuals(1.0)),
}

#[test]
fn a_reversed_dipole_falls_only_as_s_over_r() {
    let order = cav_validate::fitted_order(&far_residuals(-1.0)).unwrap();
    assert!((order - 1.0).abs() < 0.15, "a reversed dipole's residual falls as order {order}");
}

// ---------------------------------------------------------------------------------------------
// L7: the derivatives are the derivatives, and the far-field error's growth.

/// The worst relative difference, over the probe points off the surface, between the
/// attraction and the five-point gradient of `−V`, and between the tensor and the five-point
/// gradient of the attraction (step 1e-3 α, Holstein's own; 1e-4 is already rounding bound).
fn against_differences(solid: &Faceted, density: LinearDensity) -> (f64, f64) {
    let h = 1e-3;
    let (mut worst_g, mut worst_t) = (0f64, 0f64);
    for p in probe_points().into_iter().skip(1).step_by(3) {
        let field = linear(solid, density, p);
        let five = |f: &dyn Fn(Vec3) -> Vec3, axis: Vec3| {
            (f(p - axis * (2.0 * h)) - f(p - axis * h) * 8.0 + f(p + axis * h) * 8.0
                - f(p + axis * (2.0 * h)))
                * (1.0 / (12.0 * h))
        };
        let v = |q: Vec3| Vec3::new(-linear(solid, density, q).potential, 0.0, 0.0);
        let a = |q: Vec3| linear(solid, density, q).attraction;
        let numeric_g = Vec3::new(
            five(&v, Vec3::X).x,
            five(&v, Vec3::new(0.0, 1.0, 0.0)).x,
            five(&v, Vec3::new(0.0, 0.0, 1.0)).x,
        );
        worst_g = worst_g.max((numeric_g - field.attraction).length() / field.attraction.length());
        let norm = field.tensor.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
        for (i, axis) in [Vec3::X, Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)].into_iter().enumerate()
        {
            let row = five(&a, axis).to_array();
            for k in 0..3 {
                worst_t = worst_t.max((row[k] - field.tensor[i][k]).abs() / norm);
            }
        }
    }
    (worst_g, worst_t)
}

#[test]
fn the_attraction_and_tensor_are_the_potential_s_derivatives() {
    let (g, t) = against_differences(&target(), holstein_density());
    println!("L7: five-point differences: g {g:e}, T {t:e}");
    assert!(g < 1e-8 && t < 1e-8, "g {g:e} T {t:e}");
    // Control: the tensor without ∇∇(g·W) is not the attraction's gradient.
    let solid = target();
    let d = holstein_density();
    let p = Vec3::new(0.1, 0.2, -0.5);
    let parts = solid.linear_parts(d.gradient, p);
    let field = linear(&solid, d, p);
    let five = |axis: Vec3| {
        let a = |q: Vec3| linear(&solid, d, q).attraction;
        let h = 1e-3;
        (a(p - axis * (2.0 * h)) - a(p - axis * h) * 8.0 + a(p + axis * h) * 8.0 - a(p + axis * (2.0 * h)))
            * (1.0 / (12.0 * h))
    };
    let row = five(Vec3::X).to_array();
    let broken: f64 = (0..3).map(|k| (row[k] - (field.tensor[0][k] - parts.hw[0][k])).abs()).sum();
    assert!(broken > 1e-3, "{broken:e}");
}

/// `V/G`, `g/G` and `T/G` of `solid` with `density` at `p` by volume quadrature: each triangle
/// and the centroid make a signed tetrahedron, mapped from the unit cube by Duffy's collapse
/// (Jacobian `6V u² v`) with an `n`-point Gauss-Legendre rule per axis. The integrands
/// `ρ/r`, `ρ r⃗/r³`, `ρ(3r⃗r⃗ − r²I)/r⁵` are smooth far from the body, with nothing that
/// cancels as `R/s` grows, so there this is a reference to rounding.
fn quadrature(solid: &Faceted, density: LinearDensity, p: Vec3, n: u32) -> (f64, Vec3, Tensor) {
    let (x, w) = gauss_legendre(n);
    let x: Vec<f64> = x.iter().map(|x| 0.5 * (x + 1.0)).collect();
    let w: Vec<f64> = w.iter().map(|w| 0.5 * w).collect();
    let c = solid.moments(1.0).centre;
    let (mut v, mut g, mut t) = (0.0, Vec3::ZERO, [[0.0; 3]; 3]);
    for f in solid.faces() {
        let [a, b, d] = f.corners.map(|i| solid.vertices()[i as usize]);
        let six_v = (a - c).dot((b - c).cross(d - c));
        for (i, u) in x.iter().enumerate() {
            for (j, s) in x.iter().enumerate() {
                for (k, q) in x.iter().enumerate() {
                    let point = c + ((a - c) + ((b - a) + (d - b) * *q) * *s) * *u;
                    let weight = w[i] * w[j] * w[k] * six_v * u * u * s * density.at(point);
                    let r = point - p;
                    let rr = r.dot(r);
                    let len = rr.sqrt();
                    v += weight / len;
                    g = g + r * (weight / (rr * len));
                    let ra = r.to_array();
                    let w5 = weight / (rr * rr * len);
                    for m in 0..3 {
                        for l in 0..3 {
                            t[m][l] += w5 * (3.0 * ra[m] * ra[l] - if m == l { rr } else { 0.0 });
                        }
                    }
                }
            }
        }
    }
    (-v, g, t)
}

fn norm(t: &Tensor) -> f64 {
    t.iter().flatten().map(|x| x * x).sum::<f64>().sqrt()
}

/// The linear kernel's relative errors against [`quadrature`] at `p`: the worst of `V`, `g` and
/// `T` (vector and Frobenius norms), and per component `[V, g_x, g_y, g_z, T_xx, T_yy, T_zz,
/// T_xy, T_xz, T_yz]`, each against its own value (Holstein 2003's measure, App. C).
fn errors_at(p: Vec3) -> (f64, [f64; 10]) {
    errors_by(p, holstein_density(), crate::polyhedral::edge_log)
}

/// [`errors_at`] for any linear `d`, with each edge's `L_e` by `log`.
fn errors_by(p: Vec3, d: LinearDensity, log: crate::polyhedral::EdgeLog) -> (f64, [f64; 10]) {
    let solid = target();
    let a = Faceted::combine(d, p, &solid.linear_parts_by(d.gradient, p, log));
    let (v, g, t) = quadrature(&solid, d, p, 10);
    let mut dt = [[0.0; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            dt[i][k] = a.tensor[i][k] - t[i][k];
        }
    }
    let worst = ((a.potential - v).abs() / v.abs())
        .max((a.attraction - g).length() / g.length())
        .max(norm(&dt) / norm(&t));
    let rel = |x: f64, y: f64| (x - y).abs() / y.abs();
    let (ga, gq) = (a.attraction.to_array(), g.to_array());
    let mut each = [rel(a.potential, v), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for i in 0..3 {
        each[1 + i] = rel(ga[i], gq[i]);
    }
    for (slot, (i, k)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        each[4 + slot] = rel(a.tensor[i][k], t[i][k]);
    }
    (worst, each)
}

/// Holstein's horizontal diagonal track `(1, 1, 0)/√2` (App. C), at `ratio` sizes.
fn on_the_diagonal(ratio: f64) -> Vec3 {
    Vec3::new(1.0, 1.0, 0.0).normalised() * (ratio * target().size())
}

/// The worst relative error in `V`, `g` and `T` within `ratio` sizes: over 16 general
/// directions from the centroid at 1.5, 3, 10 sizes and `ratio`.
fn near_field_error(ratio: f64) -> f64 {
    let solid = target();
    let c = solid.moments(1.0).centre;
    let golden = PI * (3.0 - 5f64.sqrt());
    let mut worst = 0f64;
    for k in 0..16 {
        let z = 1.0 - 2.0 * (f64::from(k) + 0.37) / 16.0;
        let r = (1.0 - z * z).sqrt();
        let a = golden * (f64::from(k) + 0.21);
        let dir = Vec3::new(r * a.cos(), r * a.sin(), z);
        for distance in [1.5, 3.0, 10.0, ratio] {
            worst = worst.max(errors_at(c + dir * (distance * solid.size())).0);
        }
    }
    worst
}

cav_validate::case! {
    test: validation_linear_near_field,
    name: "polyhedral.linear_near_field",
    subsystem: "polyhedral",
    slice: "S6",
    reference: ClosedForm,
    against: "the linear kernel on Holstein's target against volume quadrature (Duffy-mapped tetrahedra, 10^3 Gauss points each) at 16 directions and 1.5, 3, 10 and LINEAR_EXACT_WITHIN = 20 sizes from the centroid: the worst relative error of V, g and T",
    unit: Relative,
    tolerance: 1e-9,
    measure: cav_validate::Measured::Error(near_field_error(LINEAR_EXACT_WITHIN)),
}

#[test]
fn the_near_field_bound_is_where_the_error_reaches_it() {
    // Control: ten times further out the same check fails, so the hand-over distance matters.
    let beyond = near_field_error(10.0 * LINEAR_EXACT_WITHIN);
    assert!(beyond > 1e-9, "{beyond:e} at {} sizes", 10.0 * LINEAR_EXACT_WITHIN);
}

/// Holstein 2003 eq. (D-1)'s vertex form of the edge logarithm, `ln((b + l₂)/(a + l₁))`: the
/// control of the slope test (arguments as `edge_log`'s).
fn vertex_log(ra: Vec3, rb: Vec3, a: f64, b: f64, direction: Vec3, _length: f64) -> f64 {
    ((b + rb.dot(direction)) / (a + ra.dot(direction))).ln()
}

/// The components' names, in [`errors_at`]'s order.
const COMPONENTS: [&str; 10] = ["V", "gx", "gy", "gz", "Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"];

/// The distances (sizes) the slopes are fitted over: 24 log-spaced from 50 to 5000, where
/// rounding is well above the floor (about 1e-12 at 50 sizes) and below saturation. A rounding
/// error swings by orders of magnitude from one distance to the next (at 100 sizes `T_zz`'s is
/// 1.2e-10, against 3.6e-8 for `T_xx`), so a fit over five points scatters by ±0.5 or more;
/// over these 24 the standard errors are 0.1–0.2 (`slope_study`).
fn slope_ratios() -> Vec<f64> {
    log_spaced(50.0, 5000.0, 24)
}

/// Each component's fitted log-log slope of relative error on Holstein's diagonal and its
/// standard error, over [`slope_ratios`], for density `d` with each edge's `L_e` by `log`.
fn slopes(d: LinearDensity, log: crate::polyhedral::EdgeLog) -> [(f64, f64); 10] {
    let ratios = slope_ratios();
    let rows: Vec<[f64; 10]> = ratios.iter().map(|r| errors_by(on_the_diagonal(*r), d, log).1).collect();
    std::array::from_fn(|c| {
        let points: Vec<(f64, f64)> = ratios.iter().zip(&rows).map(|(r, e)| (*r, e[c])).collect();
        slope_with_error(&points)
    })
}

/// D9's groups: `(U, g_x, g_y, T_zz)` and the foreshortened `(g_z, T_xz, T_yz)`, each as its
/// `(least, greatest)` slope.
fn slope_groups(s: &[(f64, f64); 10]) -> ((f64, f64), (f64, f64)) {
    let range = |cs: &[usize]| {
        cs.iter().map(|&c| s[c].0).fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)))
    };
    (range(&[0, 1, 2, 6]), range(&[3, 8, 9]))
}

#[test]
fn the_linear_kernel_s_far_slope() {
    // docs/slices/S6.md D9 (the S6 brief): on Holstein's diagonal track the fitted slope of the
    // relative error is ≤ 3.3 for U, g_x, g_y, T_zz and ≤ 4.3 for g_z, T_xz, T_yz (his line
    // class: Holstein 2003 eq. 28 and Table 1, p. 159-160; the groups by eq. 40-44 and Fig. 2,
    // p. 163); the vertex form of eq. (D-1) shows ≥ 3.8 and ≥ 4.8 (his Fig. 1).
    let line = slopes(holstein_density(), crate::polyhedral::edge_log);
    let vertex = slopes(holstein_density(), vertex_log);
    let show = |s: &[(f64, f64); 10]| {
        COMPONENTS
            .iter()
            .zip(s)
            .map(|(n, (v, e))| format!("{n} {v:.2}±{e:.2}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    println!("line form: {}\nvertex form: {}", show(&line), show(&vertex));
    // The fits must be good enough to judge a 0.3 margin.
    assert!(line.iter().chain(&vertex).all(|(_, e)| *e < 0.3), "fits too loose: {}", show(&line));
    // Every component of a group: the line form's greatest slope within the bound, the vertex
    // form's least slope beyond it.
    let (line_plain, line_foreshortened) = slope_groups(&line);
    let (vertex_plain, vertex_foreshortened) = slope_groups(&vertex);
    assert!(vertex_plain.0 >= 3.8 && vertex_foreshortened.0 >= 4.8, "the control: {}", show(&vertex));
    assert!(line_plain.1 <= 3.3 && line_foreshortened.1 <= 4.3, "the line form: {}", show(&line));
}

#[test]
#[ignore = "a measurement for docs/slices/S6/TASK-S6-16.md, not a test"]
fn the_far_field_error_grows() {
    for ratio in [3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0] {
        let (worst, each) = errors_at(on_the_diagonal(ratio));
        println!("R/s = {ratio}: worst {worst:.2e}  {}", each.map(|e| format!("{e:.1e}")).join(" "));
    }
    println!("near-field worst within 30: {:e}; 20: {:e}", near_field_error(30.0), near_field_error(20.0));
}

#[test]
fn a_box_with_a_gradient_matches_its_quadrature() {
    // An independent check on a second body: a unit box graded in z, against a 16-point
    // Gauss-Legendre product rule of ∫ρ/r dV at points well outside (where it converges).
    let (vertices, triangles) = box_mesh(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5));
    let solid = Faceted::indexed(vertices, &triangles).unwrap();
    let density = LinearDensity { at_origin: 2.0, gradient: Vec3::new(0.3, -0.2, 1.1) };
    let (x, w) = gauss_legendre(16);
    for p in [Vec3::new(1.7, 0.4, -0.3), Vec3::new(-0.2, 2.1, 0.9), Vec3::new(0.1, 0.2, -3.0)] {
        let mut u = 0.0;
        for (i, xi) in x.iter().enumerate() {
            for (j, xj) in x.iter().enumerate() {
                for (k, xk) in x.iter().enumerate() {
                    let q = Vec3::new(*xi, *xj, *xk) * 0.5;
                    u += w[i] * w[j] * w[k] * 0.125 * density.at(q) / (q - p).length();
                }
            }
        }
        let ours = -linear(&solid, density, p).potential;
        assert!((ours - u).abs() / u < 1e-9, "{p:?}: {ours} against {u}");
    }
}

/// The `n`-point Gauss-Legendre rule on [−1, 1] (Newton on the Legendre recurrence).
fn gauss_legendre(n: u32) -> (Vec<f64>, Vec<f64>) {
    let (mut xs, mut ws) = (Vec::new(), Vec::new());
    for i in 1..=n {
        let mut x = (PI * (f64::from(i) - 0.25) / (f64::from(n) + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let kf = f64::from(k);
                (p0, p1) = (p1, ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf);
            }
            dp = f64::from(n) * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        xs.push(x);
        ws.push(2.0 / ((1.0 - x * x) * dp * dp));
    }
    (xs, ws)
}

#[test]
#[ignore = "a measurement: the linear kernel's time per face per point against the uniform kernel's"]
fn timing_against_the_uniform_kernel() {
    let (v, t) = crate::voxel::mesh::torus_mesh(0.7, 0.25, 64, 32);
    let solid = Faceted::indexed(v, &t).unwrap();
    let faces = solid.faces().len() as f64;
    let density = LinearDensity { at_origin: 2650.0, gradient: Vec3::new(10.0, -20.0, 30.0) };
    let points: Vec<Vec3> = (0..400)
        .map(|k| CENTROID + Vec3::new((0.37 * f64::from(k)).sin(), (0.73 * f64::from(k)).cos(), 0.5) * 2.5)
        .collect();
    let mut sink = 0.0;
    for _ in 0..3 {
        let start = std::time::Instant::now();
        for p in &points {
            sink += solid.field(2650.0, *p).potential;
        }
        let uniform = start.elapsed().as_secs_f64() * 1e9 / (faces * points.len() as f64);
        let start = std::time::Instant::now();
        for p in &points {
            sink += linear(&solid, density, *p).tensor[2][2];
        }
        let linear = start.elapsed().as_secs_f64() * 1e9 / (faces * points.len() as f64);
        println!(
            "{faces} faces: uniform V and g {uniform:.1} ns per face per point, linear V, g and T {linear:.1} ({:.2}x)",
            linear / uniform
        );
    }
    assert!(sink.is_finite());
}

// ---------------------------------------------------------------------------------------------
// The slope study (docs/slices/S6/TASK-S6-16.md §4): slopes with standard errors, by direction,
// and T_zz's error split by term.

/// The least-squares slope of `ln y` on `ln x` and its standard error (dimensionless).
fn slope_with_error(points: &[(f64, f64)]) -> (f64, f64) {
    let logs: Vec<(f64, f64)> = points.iter().map(|(x, y)| (x.ln(), y.ln())).collect();
    let n = logs.len() as f64;
    let (mx, my) = (logs.iter().map(|p| p.0).sum::<f64>() / n, logs.iter().map(|p| p.1).sum::<f64>() / n);
    let sxx: f64 = logs.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let slope = logs.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>() / sxx;
    let residual: f64 = logs.iter().map(|p| (p.1 - my - slope * (p.0 - mx)).powi(2)).sum();
    (slope, (residual / (n - 2.0) / sxx).sqrt())
}

/// `count` log-spaced distances (sizes) from `lo` to `hi`.
fn log_spaced(lo: f64, hi: f64, count: usize) -> Vec<f64> {
    (0..count).map(|k| lo * (hi / lo).powf(k as f64 / (count - 1) as f64)).collect()
}

/// Per component, the relative error of `field` against the quadrature `(v, g, t)`.
fn component_errors(field: &LinearField, (v, g, t): (f64, Vec3, Tensor)) -> [f64; 10] {
    let rel = |x: f64, y: f64| (x - y).abs() / y.abs();
    let (ga, gq) = (field.attraction.to_array(), g.to_array());
    let mut each = [rel(field.potential, v), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for i in 0..3 {
        each[1 + i] = rel(ga[i], gq[i]);
    }
    for (slot, (i, k)) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        each[4 + slot] = rel(field.tensor[i][k], t[i][k]);
    }
    each
}

#[test]
#[ignore = "a measurement for docs/slices/S6/TASK-S6-16.md §4, not a test"]
fn slope_study() {
    let solid = target();
    let d = holstein_density();
    let uniform = LinearDensity::uniform(1.0);
    let ratios = log_spaced(50.0, 5000.0, 24);
    let directions = [
        ("Holstein's diagonal (1, 1, 0)", Vec3::new(1.0, 1.0, 0.0).normalised()),
        ("horizontal (1, -0.4, 0)", Vec3::new(1.0, -0.4, 0.0).normalised()),
        ("elevated (0.48, -0.31, 0.82)", Vec3::new(0.48, -0.31, 0.82).normalised()),
    ];
    for (name, dir) in directions {
        let mut rows: Vec<[[f64; 10]; 3]> = Vec::new();
        let mut terms: Vec<[f64; 4]> = Vec::new();
        for &ratio in &ratios {
            let p = dir * (ratio * solid.size());
            let reference = quadrature(&solid, d, p, 10);
            let reference_uniform = quadrature(&solid, uniform, p, 10);
            let parts = solid.linear_parts(d.gradient, p);
            let line = Faceted::combine(d, p, &parts);
            let vertex = Faceted::combine(d, p, &solid.linear_parts_by(d.gradient, p, vertex_log));
            let flat = Faceted::combine(uniform, p, &solid.linear_parts(Vec3::ZERO, p));
            rows.push([
                component_errors(&line, reference),
                component_errors(&vertex, reference),
                component_errors(&flat, reference_uniform),
            ]);
            // T_zz = ρ(p)·T0_zz + 2 g_z A0_z + hw_zz: each term's error against its quadrature
            // value, over |T_zz|. The references: T0 and A0 from the uniform quadrature (V/G =
            // −I), hw as the rest of the full tensor's.
            let (_, a0_ref, t0_ref) = reference_uniform;
            let rho = d.at(p);
            let tzz = reference.2[2][2];
            let g = d.gradient;
            let hw_ref = tzz - rho * t0_ref[2][2] - 2.0 * g.z * a0_ref.z;
            terms.push([
                (rho * (parts.t0[2][2] - t0_ref[2][2])).abs() / tzz.abs(),
                (2.0 * g.z * (parts.a0.z - a0_ref.z)).abs() / tzz.abs(),
                (parts.hw[2][2] - hw_ref).abs() / tzz.abs(),
                // The sizes of the three terms against |T_zz|, at this distance.
                (rho * t0_ref[2][2]).abs().max(hw_ref.abs()) / tzz.abs(),
            ]);
        }
        println!(
            "\n== {name}: {} distances, {} to {} sizes",
            ratios.len(),
            ratios[0],
            ratios[ratios.len() - 1]
        );
        for (v, kernel) in ["line (the kernel)", "vertex (D-1)", "uniform (b = 0)"].iter().enumerate() {
            let cells: Vec<String> = (0..10)
                .map(|c| {
                    let pts: Vec<(f64, f64)> = ratios.iter().zip(&rows).map(|(r, e)| (*r, e[v][c])).collect();
                    let (s, se) = slope_with_error(&pts);
                    format!("{} {s:.2}±{se:.2}", COMPONENTS[c])
                })
                .collect();
            println!("{kernel}: {}", cells.join(", "));
        }
        for (t, what) in ["rho(p)·T0_zz", "2 g_z A0_z", "hw_zz"].iter().enumerate() {
            let pts: Vec<(f64, f64)> = ratios.iter().zip(&terms).map(|(r, e)| (*r, e[t])).collect();
            let (s, se) = slope_with_error(&pts);
            println!("T_zz term {what}: error/|T_zz| slope {s:.2}±{se:.2}");
        }
        let last = terms[terms.len() - 1];
        println!("largest term/|T_zz| at {} sizes: {:.2e}", ratios[ratios.len() - 1], last[3]);
    }
}
