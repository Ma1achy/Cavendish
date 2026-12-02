//! TASK-S6-09's tests of `cav-core`: the kernels along any line (P2) and the moments turned as
//! tensors (P3). Each has a control arm that fails when the property is broken.

use super::kernel::{
    DIFFERENCE_EPSILON, cube_by_quadrature, cube_difference, cube_difference_along, cube_potential,
    moments_bound, moments_bound_along, octupole_difference, octupole_difference_along,
    quadrupole_difference, quadrupole_difference_along,
};
use super::tree::{Leaf, Moments, VoxTree};
use super::{Grid, morton};
use crate::polyhedral::{EXACT_WITHIN, Faceted};
use crate::voxel::mesh::box_mesh;
use crate::{Quat, Vec3};

/// SplitMix64 as uniform numbers in [0, 1).
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A uniform unit vector.
    fn direction(&mut self) -> Vec3 {
        let z = 2.0 * self.next() - 1.0;
        let phi = std::f64::consts::TAU * self.next();
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * phi.cos(), r * phi.sin(), z)
    }

    /// Log-uniform from `lo` to `hi`.
    fn log(&mut self, lo: f64, hi: f64) -> f64 {
        lo * (hi / lo).powf(self.next())
    }

    /// A uniformly random turn.
    fn turn(&mut self) -> Quat {
        Quat::from_axis_angle(self.direction(), std::f64::consts::TAU * self.next())
    }
}

/// The difference's scale `S = |M| min(|gap|/ρ², 1/ρ)`, `ρ = max(r, side)`, `r` the nearer
/// point's distance from the centre: what [`DIFFERENCE_EPSILON`] is a fraction of.
fn scale(mass: f64, side: f64, nearer: f64, gap: f64) -> f64 {
    let rho = nearer.max(side);
    mass.abs() * (gap.abs() / (rho * rho)).min(1.0 / rho)
}

/// One random pair of arm points: the upper at a log-uniform distance from the cube's centre
/// (in sides) in a random direction, the line in a random direction, the gap log-uniform from
/// 0.02 to 2 sides of either sign.
fn pair(numbers: &mut Numbers, side: f64, from: f64) -> (Vec3, Vec3, f64) {
    let upper = numbers.direction() * (numbers.log(from, 100.0) * side);
    let direction = numbers.direction();
    let gap = numbers.log(0.02, 2.0) * side * if numbers.next() < 0.5 { -1.0 } else { 1.0 };
    (upper, direction, gap)
}

// ---------------------------------------------------------------------------------------------
// P2: the kernel along any line.

/// The 48 symmetries of the cube as signed permutations of the axes: `(permutation, signs)`.
fn cube_symmetries() -> Vec<([usize; 3], [f64; 3])> {
    let mut out = Vec::new();
    for p in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        for signs in 0..8u8 {
            out.push((p, [0, 1, 2].map(|k| if signs >> k & 1 == 0 { 1.0 } else { -1.0 })));
        }
    }
    out
}

fn symmetric(v: Vec3, (p, signs): &([usize; 3], [f64; 3])) -> Vec3 {
    let a = v.to_array();
    Vec3::new(signs[0] * a[p[0]], signs[1] * a[p[1]], signs[2] * a[p[2]])
}

/// P2 for the cube kernel. Criteria, written before measuring (`S` the difference's scale,
/// `ε₁₂ = DIFFERENCE_EPSILON`):
/// 1. 1e5 random pairs with the nearer point 6 to 100 sides out (the series' zone, where the
///    difference of two `cube_potential`s keeps its digits to 4ε of the potentials): the kernel
///    along the line is within `ε₁₂ S + 4ε(|V_u| + |V_l|)` of it;
/// 2. up to 1e3 pairs, both points 1.3 to 10 sides out, with a gap of at least half a side, against
///    `cube_by_quadrature` (24 points per axis), by the same rule with the quadrature's own
///    accuracy, 1e-13 of the potential (S3's `voxel.cube_kernel_exact`), in place of 4ε (a
///    quadrature cannot resolve a difference below that, which is why this is not the whole
///    range);
/// 3. 1e5 pairs from 0.1 to 100 sides (inside the cube, on it, beside it and far): the kernel
///    reads a line and its image under each of a random one of the cube's 48 symmetries alike,
///    within `2 ε₁₂ S`; and the swapped pair (lower as upper, the direction reversed) is the
///    negative, within `2 ε₁₂ S`;
/// 4. direction ẑ is `cube_difference` within `ε₁₂ S` at 1e4 pairs from 0.1 to 100 sides;
/// 5. control: the direction taken as vertical misses by at least 1e-6 of `S` in some pair of (1).
#[test]
fn the_cube_difference_along_any_line() {
    let (mass, side) = (3.7, 0.4);
    let mut numbers = Numbers(11);
    let potential = |p: Vec3| cube_potential(mass, side, p);
    let (mut far, mut quadrature, mut symmetry, mut swapped, mut vertical_kernel) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut control = 0.0f64;
    let symmetries = cube_symmetries();
    for k in 0..100_000 {
        let (upper, direction, gap) = pair(&mut numbers, side, 6.0);
        let lower = upper + direction * gap;
        let nearer = upper.length().min(lower.length());
        let along = cube_difference_along(mass, side, upper, direction, gap);
        let reference = potential(upper) - potential(lower);
        let allowed = DIFFERENCE_EPSILON * scale(mass, side, nearer, gap)
            + 4.0 * f64::EPSILON * (potential(upper).abs() + potential(lower).abs());
        far = far.max((along - reference).abs() / allowed);
        let ignored = cube_difference_along(mass, side, upper, Vec3::Z, gap);
        control = control.max((ignored - reference).abs() / scale(mass, side, nearer, gap));
        // (3) over the whole range, from 0.1 sides.
        let (upper, direction, gap) = pair(&mut numbers, side, 0.1);
        let lower = upper + direction * gap;
        let s = scale(mass, side, upper.length().min(lower.length()), gap);
        let along = cube_difference_along(mass, side, upper, direction, gap);
        let image = &symmetries[k % 48];
        let mirrored =
            cube_difference_along(mass, side, symmetric(upper, image), symmetric(direction, image), gap);
        symmetry = symmetry.max((along - mirrored).abs() / (2.0 * DIFFERENCE_EPSILON * s));
        let back = cube_difference_along(mass, side, lower, -direction, gap);
        swapped = swapped.max((along + back).abs() / (2.0 * DIFFERENCE_EPSILON * s));
    }
    for _ in 0..1_000 {
        let upper = numbers.direction() * (numbers.log(1.3, 10.0) * side);
        let direction = numbers.direction();
        let gap = numbers.log(0.5, 2.0) * side;
        let lower = upper + direction * gap;
        if lower.length() < 1.3 * side {
            continue; // 24 points do not converge nearer than this
        }
        let along = cube_difference_along(mass, side, upper, direction, gap);
        let (qu, ql) = (cube_by_quadrature(mass, side, upper, 24), cube_by_quadrature(mass, side, lower, 24));
        let allowed = DIFFERENCE_EPSILON * scale(mass, side, upper.length().min(lower.length()), gap)
            + 1e-13 * (qu.abs() + ql.abs());
        quadrature = quadrature.max((along - (qu - ql)).abs() / allowed);
    }
    for _ in 0..10_000 {
        let across = [numbers.next() - 0.5, numbers.next() - 0.5].map(|c| c * 30.0 * side);
        let above = numbers.log(0.1, 100.0) * side;
        let gap = numbers.log(0.02, 2.0) * side;
        let below = above + gap;
        let vertical = cube_difference(mass, side, across, below, above, gap);
        let along = cube_difference_along(mass, side, Vec3::new(-across[0], -across[1], above), Vec3::Z, gap);
        let r = Vec3::new(across[0], across[1], above)
            .length()
            .min(Vec3::new(across[0], across[1], below).length());
        vertical_kernel =
            vertical_kernel.max((along - vertical).abs() / (DIFFERENCE_EPSILON * scale(mass, side, r, gap)));
    }
    eprintln!(
        "P2 cube (error over its allowance): series zone {far:.3}, quadrature {quadrature:.3}, symmetry {symmetry:.3}, \
         swapped {swapped:.3}, ẑ against cube_difference {vertical_kernel:.3}; the control misses by {control:.1e} of S"
    );
    assert!(far <= 1.0 && quadrature <= 1.0 && symmetry <= 1.0 && swapped <= 1.0 && vertical_kernel <= 1.0);
    assert!(control >= 1e-6, "ignoring the direction should miss: {control:e}");
}

/// A turned box: the vertices of `box_mesh(-half, half)` turned by `turn`, as a solid.
fn turned_box(half: Vec3, turn: Quat) -> Faceted {
    let (vertices, triangles) = box_mesh(-half, half);
    Faceted::indexed(vertices.iter().map(|v| turn.rotate(*v)).collect(), &triangles).unwrap()
}

/// P2 for `Faceted`. The reference is the existing vertical `difference` (held to the prism by the
/// polyhedral tests) of the same box turned by `R`, read at the world points: the potential of a
/// turned solid at `p` is the solid's at `Rᵀp`, so `difference_along` of the unturned box at the
/// body-frame points must agree. Criterion, written before measuring: within `P8`'s law for the
/// closed form's difference, `200 ε (R/s)² (R/|gap|)` of the scale `S` (`R` the nearer point's
/// distance from the centre, `s` the box's size), for 20,000 random lines with the nearer point
/// from 0.6 sides out to [`EXACT_WITHIN`] (the closed form's range). Control: the direction taken
/// as vertical misses by more than that.
#[test]
fn the_faceted_difference_along_any_line() {
    let half = Vec3::new(0.2, 0.15, 0.1);
    let (side, density) = (0.4, 2700.0);
    let mass = density * 8.0 * half.x * half.y * half.z;
    let plain = Faceted::indexed(box_mesh(-half, half).0, &box_mesh(-half, half).1).unwrap();
    let mut numbers = Numbers(5);
    let (mut worst, mut controlled) = (0.0f64, 0.0f64);
    for _ in 0..20_000 {
        let turn = numbers.turn();
        // The world's points: the upper in a random direction, the line vertical (the arm line).
        let upper_world = numbers.direction() * (numbers.log(0.6, 30.0) * side);
        let gap = numbers.log(0.02, 2.0) * side * if numbers.next() < 0.5 { -1.0 } else { 1.0 };
        let (upper, direction) = (turn.rotate_inverse(upper_world), turn.rotate_inverse(Vec3::Z));
        let turned = turned_box(half, turn);
        let (below, above) = (upper_world.z + gap, upper_world.z);
        let across = [upper_world.x, upper_world.y];
        let reference = turned.difference(density, across, below, above, gap);
        let along = plain.difference_along(density, upper, direction, gap);
        let nearer = upper.length().min((upper + direction * gap).length());
        if nearer > EXACT_WITHIN * side {
            continue;
        }
        let allowed = 200.0
            * f64::EPSILON
            * (nearer / side).max(1.0).powi(2)
            * (nearer / gap.abs()).max(1.0)
            * scale(mass, side, nearer, gap);
        worst = worst.max((along - reference).abs() / allowed);
        let vertical_assumed = plain.difference_along(density, upper, Vec3::Z, gap);
        controlled = controlled.max((vertical_assumed - reference).abs() / allowed);
    }
    eprintln!(
        "P2 faceted: worst error over P8's allowance {worst:.3}; the vertical-assumed control {controlled:.1e}"
    );
    assert!(worst <= 1.0, "{worst}");
    assert!(controlled > 100.0, "the control must miss by far more than the law allows: {controlled}");
}

/// The cube kernel and the faceted cuboid, both along random lines, agree: two independent
/// closed forms (Nagy's prism with the series; Werner and Scheeres' face form) through the same
/// frame change, to 1e-9 of the scale where the prism's rounding allows (≤ 6 sides).
#[test]
fn the_cube_and_the_faceted_cuboid_agree_along_any_line() {
    let (side, density) = (0.4, 2700.0);
    let half = Vec3::new(0.5 * side, 0.5 * side, 0.5 * side);
    let cube = Faceted::indexed(box_mesh(-half, half).0, &box_mesh(-half, half).1).unwrap();
    let mass = density * side * side * side;
    let mut numbers = Numbers(23);
    let mut worst = 0.0f64;
    for _ in 0..5_000 {
        let upper = numbers.direction() * (numbers.log(0.9, 6.0) * side);
        let direction = numbers.direction();
        let gap = numbers.log(0.1, 2.0) * side;
        let a = cube_difference_along(mass, side, upper, direction, gap);
        let b = cube.difference_along(density, upper, direction, gap);
        worst = worst.max(
            (a - b).abs() / scale(mass, side, upper.length().min((upper + direction * gap).length()), gap),
        );
    }
    eprintln!("P2: the cube kernel against the faceted cuboid along random lines: {worst:.2e} of the scale");
    assert!(worst <= 1e-9, "{worst}");
}

/// The point and its quadrupole and octupole, and their bound, along a line, against the vertical
/// forms for a line that is vertical, and turned: a point mass with moments read at turned points
/// equals the same moments turned and read at the world points (the identity P7 rests on).
#[test]
fn the_moments_are_read_along_any_line_as_they_are_read_turned() {
    let mut numbers = Numbers(3);
    let second = [0.03, 0.05, 0.02, 0.004, -0.003, 0.002];
    let third = [0.001, -0.002, 0.0015, 0.0004, -0.0003, 0.0002, 0.0005, -0.0006, 0.0001, 0.0007];
    let mut worst = 0.0f64;
    for _ in 0..2_000 {
        let turn = numbers.turn();
        let upper_world = numbers.direction() * numbers.log(1.5, 40.0);
        let gap = numbers.log(0.05, 1.0);
        let (below, above) = (upper_world.z + gap, upper_world.z);
        let across = [upper_world.x, upper_world.y];
        let vertical =
            quadrupole_difference(2.0, &turn_second_world(&second, turn), across, below, above, gap)
                + octupole_difference(&turn_third_world(&third, turn), across, below, above);
        let along = quadrupole_difference_along(
            2.0,
            &second,
            turn.rotate_inverse(upper_world),
            turn.rotate_inverse(Vec3::Z),
            gap,
        ) + octupole_difference_along(
            &third,
            turn.rotate_inverse(upper_world),
            turn.rotate_inverse(Vec3::Z),
            gap,
        );
        worst = worst.max((along - vertical).abs() / vertical.abs().max(1e-300).max(1e-12));
        // The bound depends on distances only.
        let bound_v = moments_bound(2.0, 0.3, 4, across, below, above);
        let bound_a = moments_bound_along(
            2.0,
            0.3,
            4,
            turn.rotate_inverse(upper_world),
            turn.rotate_inverse(Vec3::Z),
            gap,
        );
        assert!((bound_v - bound_a).abs() <= 1e-12 * bound_v.max(1e-300), "{bound_v} {bound_a}");
    }
    eprintln!("P2: quadrupole and octupole along a turned line against the turned moments: {worst:.2e}");
    assert!(worst <= 1e-9, "{worst}");
}

fn turn_second_world(second: &[f64; 6], turn: Quat) -> [f64; 6] {
    super::turn::turn_second(second, turn)
}

fn turn_third_world(third: &[f64; 10], turn: Quat) -> [f64; 10] {
    super::turn::turn_third(third, turn)
}

// ---------------------------------------------------------------------------------------------
// P3: moments turn as tensors.

/// An L of five finest cells (pitch 0.1 m): three along x and three along y sharing the corner.
fn l_shaped_tree() -> VoxTree {
    let grid = Grid { origin: Vec3::ZERO, pitch: 0.1, depth: 2, cells: [3, 3, 1], supersample: 1 };
    let leaves = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 2, 0]]
        .into_iter()
        .map(|c| Leaf { key: morton::encode(c), level: 0, count: 1, material: 0 })
        .collect();
    VoxTree::build(grid, leaves, 12.0).unwrap()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn relative_difference(a: &[f64], b: &[f64]) -> f64 {
    let scale = largest(a).max(largest(b));
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max) / scale
}

/// Criterion, written before measuring: for 1,000 random turns `R`, the root's moments turned by
/// `R` have the root's mass bit for bit, and their second and third moments and centre are those
/// combined from the turned leaves within 1e-14 of the largest element (the mass of the combined
/// leaves within 4 ε, which sums in another order). Control: `Rᵀ` for `R` misses by more than
/// 1e-3 for some turn.
#[test]
fn moments_turn_as_tensors() {
    let tree = l_shaped_tree();
    let root = tree.moments.first().copied().unwrap_or_else(|| tree.leaf_moments(&tree.leaves[0]));
    let leaves: Vec<Moments> = tree.leaves.iter().map(|l| tree.leaf_moments(l)).collect();
    let mut numbers = Numbers(17);
    let (mut worst_second, mut worst_third, mut worst_centre, mut worst_mass, mut control) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for _ in 0..1_000 {
        let turn = numbers.turn();
        let turned = root.turned(turn);
        assert_eq!(turned.mass.to_bits(), root.mass.to_bits(), "the mass is not touched");
        let combined = Moments::combine(&leaves.iter().map(|m| m.turned(turn)).collect::<Vec<_>>());
        worst_mass = worst_mass.max((combined.mass - turned.mass).abs() / turned.mass);
        worst_second = worst_second.max(relative_difference(&turned.second, &combined.second));
        worst_third = worst_third.max(relative_difference(&turned.third, &combined.third));
        worst_centre =
            worst_centre.max((turned.centre - combined.centre).length() / (combined.centre.length() + 0.01));
        // Control: the opposite turn.
        let wrong = root.turned(turn.conjugate());
        control = control.max(relative_difference(&wrong.second, &combined.second));
    }
    eprintln!(
        "P3: second {worst_second:.2e}, third {worst_third:.2e}, centre {worst_centre:.2e}, mass {worst_mass:.2e}; Rᵀ control {control:.2e}"
    );
    assert!(
        worst_second <= 1e-14 && worst_third <= 1e-14 && worst_centre <= 1e-14,
        "{worst_second} {worst_third} {worst_centre}"
    );
    assert!(worst_mass <= 4.0 * f64::EPSILON, "{worst_mass}");
    assert!(control > 1e-3, "Rᵀ for R must fail: {control}");
    // The identity turn is exactly the moments.
    assert_eq!(root.turned(Quat::IDENTITY), root);
}
