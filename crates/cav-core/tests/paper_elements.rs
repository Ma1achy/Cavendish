//! The rod, the polygon sheet and the linear-density tetrahedron against 40-digit references, from the
//! surface to 1e6 lengths (`docs/research/paper-elements.md`; criteria in
//! `docs/research/paper-elements/criteria.md`, written before the measurement).
//!
//! The references are in `tests/fixtures/elements.txt`, written by
//! `docs/research/paper-elements/make_fixtures.py` (mpmath, 80 digits; the sheet's potential by a
//! different reduction from the engine's, the rod's gradient and Hessian differentiated, the
//! tetrahedron's by the divergence-theorem form at 140 digits). Python is not run here. Every test
//! that guards a property has a control arm: the same check on the textbook form (or on a plain
//! mistake) must fail, so the check can tell the forms apart.

use std::collections::HashMap;

use cav_core::Vec3;
use cav_core::analytic::rod::{
    Polygon, rod_attraction, rod_hessian, rod_potential, rod_potential_naive, rod_potential_or_infinite,
    sheet_attraction, sheet_potential,
};
use cav_core::polyhedral::Faceted;

const FIXTURES: &str = include_str!("fixtures/elements.txt");
/// FNV-1a of `elements.txt` as `make_fixtures.py` printed it. A hand edit, or a regeneration that
/// moved a value, fails `the_fixture_file_is_the_one_the_script_wrote`.
const FIXTURES_FNV1A: u64 = 0x1e24_3ef1_8780_db12;
/// Unit roundoff.
const EPS: f64 = f64::EPSILON / 2.0;

struct Record {
    label: String,
    inputs: HashMap<String, Vec<f64>>,
    outputs: HashMap<String, Vec<f64>>,
}

impl Record {
    fn input(&self, key: &str) -> &[f64] {
        &self.inputs[key]
    }

    fn triple(&self, key: &str) -> [f64; 3] {
        let v = self.input(key);
        [v[0], v[1], v[2]]
    }

    fn output(&self, key: &str) -> Option<&[f64]> {
        self.outputs.get(key).map(Vec::as_slice)
    }
}

fn records(kind: &str) -> Vec<Record> {
    let pairs = |text: &str| -> HashMap<String, Vec<f64>> {
        text.split_whitespace()
            .map(|kv| {
                let (k, v) = kv.split_once('=').expect("key=value");
                (k.to_owned(), v.split(',').map(|x| x.parse::<f64>().expect("a number")).collect())
            })
            .collect()
    };
    FIXTURES
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(|line| {
            let mut parts = line.split(" | ");
            let head: Vec<&str> = parts.next()?.split_whitespace().collect();
            (head[0] == kind).then(|| Record {
                label: head[1].to_owned(),
                inputs: pairs(parts.next().expect("inputs")),
                outputs: pairs(parts.next().expect("outputs")),
            })
        })
        .collect()
}

fn rel(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs()
}

fn rel_vec(got: &[f64], want: &[f64]) -> f64 {
    let d = got.iter().zip(want).map(|(g, w)| (g - w) * (g - w)).sum::<f64>().sqrt();
    let n = want.iter().map(|w| w * w).sum::<f64>().sqrt();
    if n == 0.0 { d } else { d / n }
}

#[test]
fn the_fixture_file_is_the_one_the_script_wrote() {
    let hash = |text: &str| {
        text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
    };
    assert_eq!(hash(FIXTURES), FIXTURES_FNV1A, "elements.txt is not what make_fixtures.py wrote");
    let n = FIXTURES.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).count();
    assert_eq!(n, 175);
    // Control: one digit changed is another hash.
    assert_ne!(hash(&FIXTURES.replacen("U=", "V=", 1)), FIXTURES_FNV1A);
}

// ---- the rod -----------------------------------------------------------------------------------------

/// `g` and `T` of the rod as the engine gives them, in the fixture's order xx, yy, zz, xy, xz, yz.
fn rod_values(r: &Record) -> (f64, [f64; 3], [f64; 6]) {
    let (a, b, p) = (r.triple("a"), r.triple("b"), r.triple("p"));
    let t = rod_hessian(a, b, p);
    (rod_potential(a, b, p), rod_attraction(a, b, p), [t[0][0], t[1][1], t[2][2], t[0][1], t[0][2], t[1][2]])
}

#[test]
fn the_rod_is_flat_from_a_million_lengths_to_1e_12_of_it() {
    // R1: a rod with an exact direction, every digit at every distance: 16 ε. R2: a rod whose direction is
    // rounded carries `ε r/d` (the nearer end's distance over the line's) in the cross product; held to
    // 16 ε max(1, r/d). Both for U, g and T.
    let (mut worst_axis, mut worst_generic) = (0.0_f64, 0.0_f64);
    let mut n = 0;
    for r in records("rod") {
        let (u, g, t) = rod_values(&r);
        let cond = r.input("cond")[0];
        let allowed = if r.label.starts_with("axis") { 16.0 * EPS } else { 16.0 * EPS * cond.max(1.0) };
        let errs = [
            rel(u, r.output("U").unwrap()[0]),
            rel_vec(&g, r.output("g").unwrap()),
            rel_vec(&t, r.output("T").unwrap()),
        ];
        for e in errs {
            assert!(e <= allowed, "{}: {e:e} > {allowed:e}", r.label);
            if r.label.starts_with("axis") {
                worst_axis = worst_axis.max(e / allowed);
            } else {
                worst_generic = worst_generic.max(e / allowed);
            }
        }
        n += 1;
    }
    assert_eq!(n, 80);
    eprintln!("rod: worst error over allowed: axis {worst_axis:.2}, generic {worst_generic:.2}");
}

#[test]
fn the_textbook_logarithm_is_not_the_rod() {
    // Control for R1: `ln((r₁+r₂+L)/(r₁+r₂−L))` as written. It loses every digit beside the rod and ε s/L far
    // from it (the criteria's far-distance number, 1e-10, was derived wrongly: measured 3.8e-11; the check
    // here is 1e-12, still 1e4 times the engine's 16 ε).
    let by_label = |label: &str| records("rod").into_iter().find(|r| r.label == label).unwrap();
    let (axis_a, axis_b) = ([-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]);
    let beside = by_label("axis_broadside_1e-08");
    let e_near = rel(rod_potential_naive(axis_a, axis_b, beside.triple("p")), beside.output("U").unwrap()[0]);
    let far = by_label("axis_generic_1e+06");
    let e_far = rel(rod_potential_naive(axis_a, axis_b, far.triple("p")), far.output("U").unwrap()[0]);
    assert!(e_near >= 1e-4, "{e_near:e}");
    assert!(e_far >= 1e-12, "{e_far:e}");
    // And the engine is where it should be on the same two points.
    assert!(
        rel(rod_potential(axis_a, axis_b, beside.triple("p")), beside.output("U").unwrap()[0]) < 16.0 * EPS
    );
    assert!(rel(rod_potential(axis_a, axis_b, far.triple("p")), far.output("U").unwrap()[0]) < 16.0 * EPS);
}

#[test]
fn the_attraction_between_the_ends_does_not_cancel_the_unit_vectors() {
    // `g = −2L (e₁ + e₂)/D`: between the ends the two unit vectors' components along the rod nearly cancel. Written
    // as the sum (the control) the error is `ε r/d` even for an axis rod; the engine's sum of the small parts is not.
    let r = records("rod").into_iter().find(|r| r.label == "axis_generic_1e-08").unwrap();
    let want = r.output("g").unwrap();
    let (a, b, p) = ([-0.5_f64, 0.0, 0.0], [0.5_f64, 0.0, 0.0], r.triple("p"));
    let (pa, pb) = ([p[0] - a[0], p[1] - a[1], p[2] - a[2]], [p[0] - b[0], p[1] - b[1], p[2] - b[2]]);
    let (r1, r2) = (
        (pa[0] * pa[0] + pa[1] * pa[1] + pa[2] * pa[2]).sqrt(),
        (pb[0] * pb[0] + pb[1] * pb[1] + pb[2] * pb[2]).sqrt(),
    );
    let d2 = p[1] * p[1] + p[2] * p[2];
    let s_minus = d2 / (r1 + pa[0]) + d2 / (r2 - pb[0]);
    let big_d = s_minus * (r1 + r2 + 1.0);
    let naive: Vec<f64> = (0..3).map(|k| -2.0 / big_d * (pa[k] / r1 + pb[k] / r2)).collect();
    let control = rel_vec(&naive, want);
    let engine = rel_vec(&rod_attraction(a, b, p), want);
    assert!(control > 1e-10, "the control must lose digits: {control:e}");
    assert!(engine < 16.0 * EPS, "{engine:e}");
}

#[test]
fn a_point_on_the_rod_is_not_a_finite_wrong_number() {
    // R4. On the segment the potential is infinite. `rod_potential` returns a huge finite value (the step limit of
    // R_C(x, 0)); `rod_potential_or_infinite` says so. At an end it is NaN. None of them is an ordinary number.
    let (a, b) = ([-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]);
    for p in [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]] {
        let u = rod_potential(a, b, p);
        assert!(!u.is_finite() || u > 1e18, "{u:e}");
        assert!(rod_potential_or_infinite(a, b, p).is_none());
    }
    assert!(rod_potential_or_infinite(a, b, [0.5, 0.0, 0.0]).is_none());
    // Control: one machine step off the rod the value is the ordinary logarithm.
    let off = rod_potential(a, b, [0.0, 1e-100, 0.0]);
    // U = ln((s+L)/(s−L)) = ln(2/(2 d²)) = −2 ln d at the middle.
    assert!((off - 200.0 * std::f64::consts::LN_10).abs() < 1e-9 * off, "{off}");
    assert!(rod_potential_or_infinite(a, b, [0.0, 1e-100, 0.0]).is_some());
}

// ---- the sheet -------------------------------------------------------------------------------------

fn polygon(r: &Record) -> Polygon {
    let v = r.input("verts");
    let corners: Vec<Vec3> = v.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
    Polygon::new(&corners).unwrap()
}

/// The distance in polygon diameters encoded in a label such as `square_above_edge_0.0001` (0 for `on_`).
fn label_distance(label: &str) -> f64 {
    label.rsplit('_').next().unwrap().parse::<f64>().unwrap_or(0.0)
}

#[test]
fn the_sheet_is_right_on_it_beside_it_and_far_from_it() {
    // S1 near and on the sheet: U and g within 200 ε (g within 200 ε max(1, 1/d) beside an edge: the edge is a
    // generic rod). S2 far: the engine's error grows as ε R/s, not the documented ε (R/s)²; held to 200 ε R/s.
    let mut n = 0;
    for r in records("sheet") {
        let poly = polygon(&r);
        let p = r.triple("p");
        let d = label_distance(&r.label);
        let far = !r.label.contains("_on_") && d > 1.0;
        let allowed = if far { 200.0 * EPS * d } else { 200.0 * EPS };
        let eu = rel(sheet_potential(&poly, p), r.output("U").unwrap()[0]);
        assert!(eu <= allowed, "{} U {eu:e} > {allowed:e}", r.label);
        if let Some(g) = r.output("g") {
            let allowed_g = if far { allowed } else { 200.0 * EPS * (1.0 / d.max(1e-12)).clamp(1.0, 1e6) };
            let eg = rel_vec(&sheet_attraction(&poly, p), g);
            assert!(eg <= allowed_g, "{} g {eg:e} > {allowed_g:e}", r.label);
        }
        n += 1;
    }
    assert_eq!(n, 60);
}

#[test]
fn on_the_sheet_the_normal_attraction_is_the_mean_not_a_limit() {
    // The sheet's field jumps by 4π σ through it. On it the engine takes the mean of the two limits: 0 along the
    // normal (as `Faceted` does for a face). Control: a hair above the sheet the normal part is the limit, ≈ 2π, so
    // the zero is not what any evaluation gives.
    let r = records("sheet").into_iter().find(|r| r.label == "square_on_near_edge_1e-9_0").unwrap();
    let poly = polygon(&r);
    let p = r.triple("p");
    assert_eq!(sheet_attraction(&poly, p)[2], 0.0);
    let above = [p[0], p[1], 1e-6];
    let below = [p[0], p[1], -1e-6];
    let up = sheet_attraction(&poly, above)[2];
    let down = sheet_attraction(&poly, below)[2];
    assert!((up + down).abs() < 1e-9 && up.abs() > 3.0, "{up} {down}");
}

#[test]
fn on_an_edge_or_a_corner_the_sheet_is_finite_and_right() {
    // The potential is continuous across the boundary. The edge's own term has a vanishing factor times an infinite
    // logarithm, which the engine leaves out; the rod's potential there (the control) is huge or NaN, so a sheet that
    // added it would be wrong by a factor of hundreds (measured −1687 for 3.07 before the rule).
    let mut checked = 0;
    for r in records("sheet") {
        if !(r.label.contains("on_edge_midpoint") || r.label.contains("on_vertex")) {
            continue;
        }
        let poly = polygon(&r);
        let p = r.triple("p");
        let e = rel(sheet_potential(&poly, p), r.output("U").unwrap()[0]);
        assert!(e < 200.0 * EPS, "{} {e:e}", r.label);
        let v = poly.vertices();
        let edge_term = rod_potential(v[0], v[1], p);
        assert!(
            !edge_term.is_finite()
                || edge_term > 1e10
                || r.label.contains("on_vertex")
                || r.label.contains("square"),
            "{}",
            r.label
        );
        checked += 1;
    }
    assert_eq!(checked, 4);
}

/// The corner fan's solid angle (`ω` from the first corner) at a point of a sheet in the plane `z = 0`: the form
/// the engine used within 0.25 sizes of the plane before the foot fan.
fn corner_fan_normal_attraction(verts: &[[f64; 3]], p: [f64; 3]) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let h = -p[2] * 1.0;
    let r0 = sub(verts[0], p);
    let l0 = dot(r0, r0).sqrt();
    let mut omega = 0.0;
    for k in 1..verts.len() - 1 {
        let (ra, rb) = (sub(verts[k], p), sub(verts[k + 1], p));
        let (la, lb) = (dot(ra, ra).sqrt(), dot(rb, rb).sqrt());
        let a2 = (verts[k][0] - verts[0][0]) * (verts[k + 1][1] - verts[0][1])
            - (verts[k][1] - verts[0][1]) * (verts[k + 1][0] - verts[0][0]);
        omega += 2.0 * (h * a2).atan2(l0 * la * lb + l0 * dot(ra, rb) + la * dot(rb, r0) + lb * dot(r0, ra));
    }
    omega
}

#[test]
fn beside_a_fan_diagonal_just_above_the_sheet_the_foot_fan_keeps_its_digits() {
    // A point 1e-12 above the square's centre sits on its fan diagonal: the corner fan's arctangent denominator
    // cancels to h/s of its terms (error ε s/h = 1e-4). The foot fan does not. Control: the corner fan, as written.
    let r = records("sheet").into_iter().find(|r| r.label == "square_generic_1e-12").unwrap();
    let poly = polygon(&r);
    let p = r.triple("p");
    let want = r.output("g").unwrap();
    let engine = rel_vec(&sheet_attraction(&poly, p), want);
    assert!(engine < 200.0 * EPS, "{engine:e}");
    let verts: Vec<[f64; 3]> = poly.vertices().to_vec();
    let control = (corner_fan_normal_attraction(&verts, p) + want[2]).abs() / want[2].abs();
    assert!(control > 1e-6, "the control must lose digits: {control:e}");
}

// ---- the linear-density tetrahedron --------------------------------------------------------------------

fn tetrahedron(v: &[f64]) -> Faceted {
    let p: Vec<Vec3> = v.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
    let tris = [[p[0], p[2], p[1]], [p[0], p[1], p[3]], [p[0], p[3], p[2]], [p[1], p[2], p[3]]];
    let solid = Faceted::new(&tris).expect("a tetrahedron");
    assert!(solid.volume() > 0.0);
    solid
}

#[test]
fn the_linear_kernel_loses_digits_as_epsilon_times_the_cube_of_the_distance() {
    // D3: measured κ ≈ 3 (2.65 … 3.24 over 12 directions) and a constant ≈ 2; held to 30 ε (R/s)³ for U and 60 ε (R/s)³
    // for g, R/s ≥ 3 (s = the largest centroid–corner distance), over R/s = 1.5 … 1e4.
    let mut worst = 0.0_f64;
    for r in records("linear") {
        let solid = tetrahedron(r.input("verts"));
        let ratio = r.input("ratio")[0];
        let b = r.input("b");
        let p = r.triple("p");
        let f = solid.field_linear(r.input("c0")[0], Vec3::new(b[0], b[1], b[2]), Vec3::from_array(p));
        let scale = EPS * ratio.max(3.0).powi(3);
        let eu = rel(-f.potential, r.output("U").unwrap()[0]);
        let eg = rel_vec(&f.attraction.to_array(), r.output("g").unwrap());
        assert!(eu <= 30.0 * scale, "{} U {eu:e} > {:e}", r.label, 30.0 * scale);
        assert!(eg <= 60.0 * scale, "{} g {eg:e} > {:e}", r.label, 60.0 * scale);
        worst = worst.max(eu / scale).max(eg / scale);
    }
    eprintln!("linear kernel: worst error / (ε max(R/s,3)³) = {worst:.2}");
}

#[test]
fn the_gradient_matters_and_the_kernel_is_not_stable_far_out() {
    // Control for the test above: the uniform kernel at the density at the origin (no gradient) is wrong by far
    // more than the bound (so the reference sees the gradient). And beyond ~300 sizes the linear kernel is worse than 1e-9
    // (measured 1.9e-4 at 1e4): the reason the far field is read through moments, not from this form.
    let mut seen = 0;
    for r in records("linear") {
        let ratio = r.input("ratio")[0];
        let solid = tetrahedron(r.input("verts"));
        let b = r.input("b");
        let p = Vec3::from_array(r.triple("p"));
        let want = r.output("U").unwrap()[0];
        if (ratio - 10.0).abs() < 1e-9 {
            let uniform = rel(-solid.field(r.input("c0")[0], p).potential, want);
            assert!(uniform > 1e-3, "{uniform:e}");
        }
        if (ratio - 1e4).abs() < 1e-3 {
            let got =
                rel(-solid.field_linear(r.input("c0")[0], Vec3::new(b[0], b[1], b[2]), p).potential, want);
            assert!(got > 1e-7, "{} {got:e}", r.label);
            seen += 1;
        }
    }
    assert_eq!(seen, 5);
}
