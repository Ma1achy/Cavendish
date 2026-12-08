//! Reads points on stdin, writes what the engine's rod, sheet and linear-density kernels give at
//! each, for the stability study in `docs/research/paper-elements/` (`sweep.py` calls it and
//! compares with 40-digit references). Not part of the app; `cargo run -p cav-core --release
//! --example element_sweep < points.txt`.
//!
//! One line in, one line out. Numbers are written with `{:e}`, which Rust prints with the fewest
//! digits that read back to the same `f64`, so Python and Rust see identical inputs and outputs.
//!
//! ```text
//! rod   ax ay az bx by bz  px py pz        -> U gx gy gz txx tyy tzz txy txz tyz U_naive
//! sheet n x0 y0 z0 … (n corners)  px py pz -> U gx gy gz U_without_face
//! linear a gx gy gz  v0 v1 v2 v3 (12 numbers)  px py pz
//!                                          -> V ax ay az  (the kernel's own signs, per G)
//! ```
//!
//! `rod` and `sheet` give `U` positive per unit density and `g = ∇U` (the analytic module's own
//! convention, metres). `linear` is `Faceted::field_linear` on the tetrahedron `v0..v3` (corners
//! ordered so that the solid is outward-facing; the example reorders them if not).

use std::io::BufRead;

use cav_core::Vec3;
use cav_core::analytic::rod::{
    Polygon, rod_attraction, rod_hessian, rod_potential, rod_potential_naive, sheet_attraction,
    sheet_potential,
};
use cav_core::polyhedral::Faceted;

fn parse(tokens: &[&str]) -> Vec<f64> {
    tokens.iter().map(|t| t.parse::<f64>().expect("a number")).collect()
}

fn three(v: &[f64]) -> [f64; 3] {
    [v[0], v[1], v[2]]
}

fn tetrahedron(v: &[f64]) -> Faceted {
    let mut p: Vec<Vec3> = v.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
    // Anticlockwise seen from outside needs a positive orientation: swap two corners if not.
    if (p[1] - p[0]).dot((p[2] - p[0]).cross(p[3] - p[0])) < 0.0 {
        p.swap(1, 2);
    }
    let tris = [[p[0], p[2], p[1]], [p[0], p[1], p[3]], [p[0], p[3], p[2]], [p[1], p[2], p[3]]];
    let solid = Faceted::new(&tris).expect("a tetrahedron");
    assert!(solid.volume() > 0.0, "faces point inwards");
    solid
}

fn main() {
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line.expect("a line");
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some((&kind, rest)) = tokens.split_first() else { continue };
        let out: Vec<f64> = match kind {
            "rod" => {
                let v = parse(rest);
                let (a, b, p) = (three(&v[0..3]), three(&v[3..6]), three(&v[6..9]));
                let g = rod_attraction(a, b, p);
                let t = rod_hessian(a, b, p);
                vec![
                    rod_potential(a, b, p),
                    g[0],
                    g[1],
                    g[2],
                    t[0][0],
                    t[1][1],
                    t[2][2],
                    t[0][1],
                    t[0][2],
                    t[1][2],
                    rod_potential_naive(a, b, p),
                ]
            }
            "sheet" => {
                let n = rest[0].parse::<usize>().expect("a corner count");
                let v = parse(&rest[1..]);
                let corners: Vec<Vec3> = v[..3 * n].chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
                let p = three(&v[3 * n..3 * n + 3]);
                let poly = Polygon::new(&corners).expect("a polygon");
                let g = sheet_attraction(&poly, p);
                vec![sheet_potential(&poly, p), g[0], g[1], g[2]]
            }
            "linear" => {
                let v = parse(rest);
                let solid = tetrahedron(&v[4..16]);
                let p = Vec3::new(v[16], v[17], v[18]);
                let f = solid.field_linear(v[0], Vec3::new(v[1], v[2], v[3]), p);
                vec![f.potential, f.attraction.x, f.attraction.y, f.attraction.z]
            }
            other => panic!("unknown kind {other}"),
        };
        let text: Vec<String> = out.iter().map(|x| format!("{x:e}")).collect();
        println!("{}", text.join(" "));
    }
}
