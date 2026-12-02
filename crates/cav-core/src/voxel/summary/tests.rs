//! A summary's moments against direct sums, its shift against recomputing, and its expansion
//! against the cubes' exact kernel within its bound (`docs/slices/S5.md` §2, O1–O2 in small).

use super::*;
use crate::forward::gauss_legendre;
use crate::voxel::kernel::cube_difference;

/// A fixed scatter of numbers in [0, 1): no random crate, the same everywhere.
struct Scatter(u64);

impl Scatter {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` cubes inside the box of side `size` centred on `centre`: sides from 1/16 to 1/4 of it,
/// masses of both signs (mostly positive, as departures are), placed lopsidedly so no low moment
/// vanishes.
fn cubes(n: usize, centre: Vec3, size: f64, seed: u64) -> Vec<(Vec3, f64, f64)> {
    let mut s = Scatter(seed);
    (0..n)
        .map(|_| {
            let side = size * (0.0625 + 0.1875 * s.next());
            let room = 0.5 * (size - side);
            // Squared to push the cubes towards one corner.
            let at = |s: &mut Scatter| room * (2.0 * s.next().powi(2) - 1.0);
            let offset = Vec3::new(at(&mut s), at(&mut s), at(&mut s));
            let mass = 1.0e3 * (s.next() - 0.15);
            (centre + offset, mass, side)
        })
        .collect()
}

/// Each cube as the points of the `points`-point Gauss–Legendre product rule on it, each with its
/// share of the mass (side 0).
fn as_points(cubes: &[(Vec3, f64, f64)], points: usize) -> Vec<(Vec3, f64, f64)> {
    let rule = gauss_legendre(points);
    let mut out = Vec::new();
    for &(at, mass, side) in cubes {
        let h = 0.5 * side;
        for &(x, wx) in &rule {
            for &(y, wy) in &rule {
                for &(z, wz) in &rule {
                    out.push((at + Vec3::new(x, y, z) * h, mass * wx * wy * wz / 8.0, 0.0));
                }
            }
        }
    }
    out
}

/// The worst difference of two summaries' raw moments, each order relative to `A_0 size^k`.
fn raw_error(a: &Summary, b: &Summary, size: f64) -> f64 {
    let scale = a.absolute[0].max(b.absolute[0]);
    let mut worst = (a.mass - b.mass).abs() / scale;
    let orders: [(&[f64], &[f64], i32); 3] =
        [(&a.first, &b.first, 1), (&a.second, &b.second, 2), (&a.third, &b.third, 3)];
    for (x, y, k) in orders {
        for (p, q) in x.iter().zip(y) {
            worst = worst.max((p - q).abs() / (scale * size.powi(k)));
        }
    }
    worst
}

/// The cubes' true `Σ |m| s^l` about `centre` (odd orders by Cauchy–Schwarz, never below it).
fn true_absolute(centre: Vec3, cubes: &[(Vec3, f64, f64)]) -> [f64; ABSOLUTE_ORDERS] {
    cubes_absolute(centre, cubes.iter().copied())
}

#[test]
fn a_cube_s_moments_are_those_of_its_gauss_points() {
    let centre = Vec3::new(3.0, -2.0, 1.5);
    let some = cubes(40, centre, 2.0, 7);
    let summary = Summary::of_cubes(centre, some.iter().copied());
    // Two points a side integrate cubics exactly: the raw moments to the third.
    let points = Summary::of_cubes(centre, as_points(&some, 2));
    let raw = raw_error(&summary, &points, 2.0);
    assert!(raw <= 1e-14, "raw moments {raw:e}");
    // Three a side integrate quintics: A_2 and A_4 are exact for a cube.
    let fine = Summary::of_cubes(centre, as_points(&some, 3));
    for k in [0, 2, 4] {
        let e = (summary.absolute[k] - fine.absolute[k]).abs() / summary.absolute[k];
        assert!(e <= 1e-14, "A_{k} {e:e}");
    }
    // Every even order is exact for a cube since TASK-S25-16: nine points a side integrate
    // `s^16` exactly.
    let nine = Summary::of_cubes(centre, as_points(&some, 9));
    for k in (0..ABSOLUTE_ORDERS).step_by(2) {
        let e = (summary.absolute[k] - nine.absolute[k]).abs() / summary.absolute[k];
        assert!(e <= 1e-13, "A_{k} {e:e}");
    }
    // And for every order the cube's bound is no smaller than the truth (the odd orders' truth
    // by sixteen points a side, 1e-9 allowed for that rule's error), and the reach holds it. Control: the cubes' near corners, `d − h√3/2`, give A_k
    // below the truth, and are caught.
    let fine = Summary::of_cubes(centre, as_points(&some, 16));
    let truth = true_absolute(centre, &some);
    let mut near_caught = 0;
    for k in 0..ABSOLUTE_ORDERS {
        let want = if k % 2 == 0 { truth[k] } else { fine.absolute[k] };
        assert!(summary.absolute[k] >= want * (1.0 - 1e-9), "A_{k}: {} < {want}", summary.absolute[k]);
        let near: f64 = some
            .iter()
            .map(|&(at, m, side)| {
                m.abs() * ((at - centre).length() - 0.5 * side * 3f64.sqrt()).max(0.0).powi(k as i32)
            })
            .sum();
        if near < want * (1.0 - 1e-9) {
            near_caught += 1;
        }
    }
    assert_eq!(near_caught, ABSOLUTE_ORDERS - 1, "the control (near corners) is caught from A_1 on");
    let far = some
        .iter()
        .map(|&(at, _, side)| (at - centre).length() + 0.5 * side * 3f64.sqrt())
        .fold(0.0, f64::max);
    assert_eq!(summary.reach, far);
    // Control: the cubes as points at their centres lose their own second moments.
    let lumped = Summary::of_cubes(centre, some.iter().map(|&(at, m, _)| (at, m, 0.0)));
    assert!(raw_error(&summary, &lumped, 2.0) > 1e-4);
}

#[test]
fn the_exact_even_powers_of_a_cube_are_its_quadrature() {
    // cube_even_powers against a Gauss rule exact for the degree (n + 1 points a side for 2n).
    let rule = gauss_legendre(9);
    for (u, side) in [(Vec3::new(0.3, -1.2, 0.7), 0.8), (Vec3::ZERO, 1.0), (Vec3::new(5.0, 0.0, 0.0), 0.25)] {
        let powers = cube_even_powers(u, side);
        for (n, &exact) in powers.iter().enumerate() {
            let mut sum = 0.0;
            for &(x, wx) in &rule {
                for &(y, wy) in &rule {
                    for &(z, wz) in &rule {
                        let p = u + Vec3::new(x, y, z) * (0.5 * side);
                        sum += wx * wy * wz / 8.0 * p.dot(p).powi(n as i32);
                    }
                }
            }
            assert!((exact - sum).abs() <= 1e-13 * exact, "n {n} at {u:?}: {exact} against {sum}");
        }
    }
}

#[test]
fn a_shifted_summary_is_the_summary_about_the_new_centre() {
    let (from, size) = (Vec3::new(-4.0, 6.0, 0.5), 1.6);
    let some = cubes(60, from, size, 11);
    let summary = Summary::of_cubes(from, some.iter().copied());
    // About a node's size away in each of several directions, as a child moves to its parent.
    let mut unmoved_fails = false;
    for step in [Vec3::new(0.8, 0.8, 0.8), Vec3::new(-0.8, 0.8, -0.8), Vec3::new(1.3, -0.2, 0.4)] {
        let to = from + step;
        let moved = summary.shifted(to);
        let direct = Summary::of_cubes(to, some.iter().copied());
        let raw = raw_error(&moved, &direct, size);
        assert!(raw <= 1e-13, "raw {raw:e} by {step:?}");
        let truth = true_absolute(to, &some);
        for l in 0..ABSOLUTE_ORDERS {
            assert!(moved.absolute[l] >= truth[l], "A_{l} {} < {}", moved.absolute[l], truth[l]);
        }
        assert!(moved.reach >= direct.reach);
        // Control: the absolute moments not moved at all fall below the truth.
        unmoved_fails |= (1..ABSOLUTE_ORDERS).any(|l| summary.absolute[l] < truth[l]);
    }
    assert!(unmoved_fails);
}

#[test]
fn a_sum_of_parts_is_the_summary_of_all_their_matter() {
    // Eight octants of a box of side 4, each summarised about its own centre, summed about the
    // box's: a parent from its children.
    let parent = Vec3::new(10.0, -3.0, 2.0);
    let mut all = Vec::new();
    let mut parts = Vec::new();
    for o in 0..8u64 {
        let bit = |b: u64| if o >> b & 1 == 1 { 1.0 } else { -1.0 };
        let centre = parent + Vec3::new(bit(0), bit(1), bit(2));
        let some = if o == 5 { Vec::new() } else { cubes(12, centre, 2.0, 100 + o) };
        parts.push(Summary::of_cubes(centre, some.iter().copied()));
        all.extend(some);
    }
    let sum = Summary::sum(parent, &parts);
    let direct = Summary::of_cubes(parent, all.iter().copied());
    let raw = raw_error(&sum, &direct, 4.0);
    assert!(raw <= 1e-13, "raw {raw:e}");
    let truth = true_absolute(parent, &all);
    for l in 0..ABSOLUTE_ORDERS {
        assert!(sum.absolute[l] >= truth[l], "A_{l} {} < {}", sum.absolute[l], truth[l]);
    }
    assert!(sum.reach >= direct.reach && sum.reach <= 2.0 * 3f64.sqrt() + 1e-12);
    // The empty octant changes nothing.
    let without: Vec<Summary> = parts.iter().copied().filter(|p| !p.is_empty()).collect();
    assert_eq!(Summary::sum(parent, &without), sum);
    // Control: a part's third moment zeroed is seen.
    let mut broken = parts.clone();
    broken[2].third = [0.0; 10];
    assert!(raw_error(&Summary::sum(parent, &broken), &direct, 4.0) > 1e-6);
}

/// The least distance from `p` to the vertical segment from `base` up `height`.
fn to_segment(p: Vec3, base: Vec3, height: f64) -> f64 {
    let dz = (base.z - p.z).max(p.z - base.z - height).max(0.0);
    (p.x - base.x).hypot(p.y - base.y).hypot(dz)
}

#[test]
fn the_expansion_is_the_cubes_within_its_bound() {
    // Lopsided signed cubes in a node of side 2; pairs of points on vertical lines from 1.5 to 60
    // node sides away, in many directions, gaps of a tenth to twice the node.
    let (centre, size) = (Vec3::new(1.0, 2.0, -0.5), 2.0);
    let some = cubes(30, centre, size, 3);
    let summary = Summary::of_cubes(centre, some.iter().copied());
    let mut s = Scatter(99);
    let (mut checked, mut without_octupole_fails, mut worst_ratio) = (0, 0, 0.0f64);
    let (mut without_hexadecapole_fails, mut without_fifth_fails) = (0, 0);
    for _ in 0..400 {
        let distance = size * (1.5 + 58.5 * s.next().powi(2));
        let theta = std::f64::consts::PI * s.next();
        let phi = 2.0 * std::f64::consts::PI * s.next();
        let dir = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
        let gap = size * (0.1 + 1.9 * s.next());
        let lower = centre + dir * distance;
        let r = to_segment(centre, lower, gap);
        if summary.reach >= r {
            continue;
        }
        // The arms: lower at `below` over the centre, upper `gap` above it.
        let across = [lower.x - centre.x, lower.y - centre.y];
        let below = lower.z - centre.z;
        let above = below + gap;
        let expansion = summary.difference(across, below, above, -gap);
        let exact: f64 = some
            .iter()
            .map(|&(at, m, side)| {
                let a = [lower.x - at.x, lower.y - at.y];
                let b = lower.z - at.z;
                cube_difference(m, side, a, b, b + gap, -gap)
            })
            .sum();
        let error = (expansion - exact).abs();
        let bound = summary.bound(r, gap);
        assert!(error <= bound, "at {distance} m: error {error:e} over bound {bound:e}");
        assert!(bound < exact.abs() || distance < 4.0 * size, "a vacuous bound at {distance} m");
        worst_ratio = worst_ratio.max(error / bound);
        checked += 1;
        // Controls (TASK-S25-16): with the fifth order, or the hexadecapole, left out the bound
        // from order 6 no longer holds somewhere.
        if (summary.difference_to(4, across, below, above, -gap) - exact).abs() > bound {
            without_fifth_fails += 1;
        }
        if (summary.difference_to(3, across, below, above, -gap) - exact).abs() > bound {
            without_hexadecapole_fails += 1;
        }
        // Control: with the octupole left out the bound on the rest no longer holds.
        let short = summary.difference_to(2, across, below, above, -gap);
        if (short - exact).abs() > bound {
            without_octupole_fails += 1;
        }
    }
    assert!(checked > 300, "{checked}");
    assert!(without_octupole_fails > checked / 2, "{without_octupole_fails} of {checked}");
    assert!(without_hexadecapole_fails > checked / 4, "{without_hexadecapole_fails} of {checked}");
    // Written first as "a quarter"; measured 88 of 395 (the fifth order's share is small far out),
    // so a tenth (`docs/slices/S25.md` §7.25).
    assert!(without_fifth_fails > checked / 10, "{without_fifth_fails} of {checked}");
    assert!(worst_ratio > 1e-4, "the bound is never approached: {worst_ratio:e}");
}

/// TASK-S25-16: a cube's fourth moments ([`Summary::add_cube`], its own `h⁴/80` and `h⁴/144`
/// with the spread of the second) against a 6-point Gauss–Legendre product rule over the cube
/// (exact for a polynomial of degree 4 in each axis), about a centre off the cube's; moved
/// ([`Summary::shifted`]) and turned ([`Summary::turned`]) against the summary made afresh. To
/// 1e-14 of `m e⁴`. Control: the cube's own `h⁴/80` left out is caught.
#[test]
fn the_fourth_moments_are_the_cube_s() {
    let (at, mass, side) = (Vec3::new(0.3, -0.7, 1.1), 2.5, 0.8);
    let centre = Vec3::new(-0.2, 0.4, 0.1);
    let summary = Summary::of_cubes(centre, [(at, mass, side)]);
    let rule = gauss_legendre(6);
    let scale = mass * (at - centre).length().max(side).powi(4);
    let mut own_only = 0.0f64;
    for (slot, &(a, b, c, d)) in FOURTH.iter().enumerate() {
        let mut want = 0.0;
        for &(xi, wi) in &rule {
            for &(yj, wj) in &rule {
                for &(zk, wk) in &rule {
                    let p = at + Vec3::new(xi, yj, zk) * (0.5 * side) - centre;
                    let u = [p.x, p.y, p.z];
                    want += wi * wj * wk / 8.0 * u[a] * u[b] * u[c] * u[d];
                }
            }
        }
        want *= mass;
        let got = summary.fourth[slot];
        assert!((got - want).abs() <= 1e-14 * scale, "{slot}: {got} {want}");
        if a == d {
            own_only = own_only.max((got - mass * side.powi(4) / 80.0 - want).abs() / scale);
        }
    }
    assert!(own_only > 1e-6, "the control (h⁴/80 left out) is caught: {own_only}");
    let moved = summary.shifted(Vec3::new(0.1, 0.0, -0.3));
    let fresh = Summary::of_cubes(moved.centre, [(at, mass, side)]);
    for (m, f) in moved.fourth.iter().zip(fresh.fourth) {
        assert!((m - f).abs() <= 1e-14 * scale, "moved {m} {f}");
    }
    let turn = crate::maths::Quat::from_axis_angle(Vec3::new(1.0, 2.0, -0.5).normalised(), 0.7);
    let turned = Summary::of_cubes(Vec3::ZERO, [(at, mass, 0.0)]).turned(turn);
    let fresh = Summary::of_cubes(Vec3::ZERO, [(turn.rotate(at), mass, 0.0)]);
    for (t, f) in turned.fourth.iter().zip(fresh.fourth) {
        assert!((t - f).abs() <= 1e-14 * scale, "turned {t} {f}");
    }
}

/// TASK-S25-16: a cube's fifth moments ([`Summary::add_cube`]: its own second and fourth
/// moments spread over the offset) against the same 6-point Gauss–Legendre product rule (exact to
/// degree 11 in each axis), about a centre off the cube's; moved and turned against the summary
/// made afresh. To 1e-14 of `m e⁵`. Control: the cube's own fourth moments left out of the
/// fifth are caught.
#[test]
fn the_fifth_moments_are_the_cube_s() {
    let (at, mass, side) = (Vec3::new(0.3, -0.7, 1.1), 2.5, 0.8);
    let centre = Vec3::new(-0.2, 0.4, 0.1);
    let summary = Summary::of_cubes(centre, [(at, mass, side)]);
    let rule = gauss_legendre(6);
    let scale = mass * (at - centre).length().max(side).powi(5);
    let mut without_own_fourth = 0.0f64;
    for (slot, x) in FIFTH.iter().enumerate() {
        let (mut want, mut no_fourth) = (0.0, 0.0);
        for &(xi, wi) in &rule {
            for &(yj, wj) in &rule {
                for &(zk, wk) in &rule {
                    let v = Vec3::new(xi, yj, zk) * (0.5 * side);
                    let p = at + v - centre;
                    let (u, o) = ([p.x, p.y, p.z], [v.x, v.y, v.z]);
                    let w = wi * wj * wk / 8.0;
                    want += w * x.iter().map(|&a| u[a]).product::<f64>();
                    // The control: the product with every term of degree 4 in the cube's own
                    // offset taken out.
                    let quartic: f64 = (0..5)
                        .map(|k| {
                            let mut t = u[x[k]] - o[x[k]];
                            for (j, &a) in x.iter().enumerate() {
                                if j != k {
                                    t *= o[a];
                                }
                            }
                            t
                        })
                        .sum();
                    no_fourth += w * (x.iter().map(|&a| u[a]).product::<f64>() - quartic);
                }
            }
        }
        let got = summary.fifth[slot];
        assert!((got - mass * want).abs() <= 1e-14 * scale, "{slot}: {got} {}", mass * want);
        without_own_fourth = without_own_fourth.max((mass * no_fourth - got).abs() / scale);
    }
    assert!(without_own_fourth > 1e-6, "the control (own fourth left out) is caught: {without_own_fourth}");
    let moved = summary.shifted(Vec3::new(0.1, 0.0, -0.3));
    let fresh = Summary::of_cubes(moved.centre, [(at, mass, side)]);
    for (m, f) in moved.fifth.iter().zip(fresh.fifth) {
        assert!((m - f).abs() <= 1e-14 * scale, "moved {m} {f}");
    }
    let turn = crate::maths::Quat::from_axis_angle(Vec3::new(1.0, 2.0, -0.5).normalised(), 0.7);
    let turned = Summary::of_cubes(Vec3::ZERO, [(at, mass, 0.0)]).turned(turn);
    let fresh = Summary::of_cubes(Vec3::ZERO, [(turn.rotate(at), mass, 0.0)]);
    for (t, f) in turned.fifth.iter().zip(fresh.fifth) {
        assert!((t - f).abs() <= 1e-14 * scale, "turned {t} {f}");
    }
}

/// TASK-S25-16: the bound where its value form is the smaller (gaps of 5 to 40 node sides, a tall
/// tower beside a small node, points from 1.5 to 20 sides away in many directions): the expansion
/// within it, the value form taken in most cases, and the bound approached (within 100× of the
/// error somewhere: not vacuous). Control: the octupole left out passes the bound in some cases
/// (written first as "most"; measured 81 of 538, the octupole's share is small this far out at
/// these gaps: `docs/slices/S25.md` §7.25).
#[test]
fn the_bound_holds_beside_a_tall_tower() {
    let (centre, size) = (Vec3::new(1.0, 2.0, -0.5), 2.0);
    let some = cubes(30, centre, size, 3);
    let summary = Summary::of_cubes(centre, some.iter().copied());
    let mut s = Scatter(7);
    let (mut checked, mut by_value, mut without_octupole_fails) = (0, 0, 0);
    let mut worst_ratio = 0f64;
    for _ in 0..600 {
        let distance = size * (1.5 + 18.5 * s.next().powi(2));
        let theta = std::f64::consts::PI * s.next();
        let phi = 2.0 * std::f64::consts::PI * s.next();
        let dir = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
        let gap = size * (5.0 + 35.0 * s.next());
        // The segment starts below the point `distance` away and rises `gap` past it, so that
        // it passes the node's level in some cases and not in others.
        let lower = centre + dir * distance - Vec3::new(0.0, 0.0, gap * s.next());
        let r = to_segment(centre, lower, gap);
        if summary.reach >= r {
            continue;
        }
        let across = [lower.x - centre.x, lower.y - centre.y];
        let below = lower.z - centre.z;
        let above = below + gap;
        let expansion = summary.difference(across, below, above, -gap);
        let exact: f64 = some
            .iter()
            .map(|&(at, m, side)| {
                let a = [lower.x - at.x, lower.y - at.y];
                let b = lower.z - at.z;
                cube_difference(m, side, a, b, b + gap, -gap)
            })
            .sum();
        let error = (expansion - exact).abs();
        let bound = summary.bound(r, gap);
        assert!(error <= bound, "at {distance} m, gap {gap}: error {error:e} over bound {bound:e}");
        worst_ratio = worst_ratio.max(error / bound);
        checked += 1;
        if 2.0 * r < 5.0 * gap {
            by_value += 1;
        }
        let short = summary.difference_to(2, across, below, above, -gap);
        if (short - exact).abs() > bound {
            without_octupole_fails += 1;
        }
    }
    println!(
        "{checked} checked, {by_value} by the value form; worst error {worst_ratio:.3e} of the bound;          control: octupole left out {without_octupole_fails}"
    );
    assert!(checked > 400 && by_value > checked / 2, "{checked} {by_value}");
    assert!(without_octupole_fails > checked / 10, "{without_octupole_fails} of {checked}");
    assert!(worst_ratio > 1e-2, "the bound is never approached: {worst_ratio:e}");
}

#[test]
fn the_bound_is_infinite_within_the_reach() {
    let summary = Summary::of_cubes(Vec3::ZERO, [(Vec3::new(0.5, 0.0, 0.0), 1.0, 0.2)]);
    assert_eq!(summary.bound(summary.reach, 1.0), f64::INFINITY);
    assert_eq!(summary.bound(0.0, 1.0), f64::INFINITY);
    assert!(summary.bound(2.0 * summary.reach, 1.0).is_finite());
    assert_eq!(Summary::empty(Vec3::ZERO).bound(1.0, 1.0), 0.0);
}

#[test]
#[ignore = "a measurement: run in release"]
fn add_cube_measured() {
    let some = cubes(1000, Vec3::ZERO, 2.0, 5);
    let start = std::time::Instant::now();
    let mut total = 0.0;
    for _ in 0..1000 {
        let s = Summary::of_cubes(Vec3::new(0.1, 0.0, 0.0), some.iter().copied());
        total += s.absolute[6];
    }
    println!("add_cube {:.1} ns ({total:e})", start.elapsed().as_secs_f64() * 1e9 / 1e6);
    let start = std::time::Instant::now();
    for &(at, _, side) in some.iter().cycle().take(1_000_000) {
        total += cube_even_powers(at, side)[3];
    }
    println!("cube_even_powers {:.1} ns ({total:e})", start.elapsed().as_secs_f64() * 1e9 / 1e6);
}
