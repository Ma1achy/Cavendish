//! The engine's own read of a vehicle, for `docs/research/vehicles.md` §5. NOT part of the build: `vehicle_sizes.py`
//! copies this file to `crates/cav-core/tests/vehicle_probe.rs`, runs it with `cargo test -p cav-core --test vehicle_probe`
//! and deletes the copy. Input: the file named by `VEHICLE_SCENARIOS`; output: the file named by `VEHICLE_RESULTS`.
//!
//! Input, plain text. A scenario is a header line `scenario <name> <points> <phases> <readout>` followed by that many
//! point lines `<x> <y> <z> <kg> <motion>`, metres in the TOWER'S frame (base at the origin, z up from the base).
//! Motion is `s` (static); `o <ax> <ay> <az> <amp> <hz> <phase>` (a displacement `amp sin(2 pi hz t + phase) a`); or
//! `c <radius> <hz> <phase>` (a circle in the x-z plane about the given point as its centre, angle from +x towards +z). The scenario is read
//! at `phases` offsets `2 pi k / phases` added to every motion phase, and the line out is `<name> r0 r1 ...` (radians,
//! the gradiometer channel, lower minus upper). A header `pass <name> <kg> <d> <z> <speed> <stop_x> <decel>` reads a
//! point mass passing at `speed` along x at lateral distance `d` and height `z` (tower frame), optionally braking to
//! rest at `stop_x` at `decel` m/s^2 (0 = constant speed), and gives the peak |reading| over readout times and the
//! largest difference from the constant-speed pass.
use cav_core::forward::{Instrument, Mass, Reader, Sign, Source};
use cav_core::maths::Vec3;
use cav_core::time::Time;
use std::io::Write;

struct Cloud {
    pts: Vec<(f64, f64, f64, f64, Vec<f64>)>, // x y z kg motion
    phase: f64,
}

impl Cloud {
    fn at(&self, p: &(f64, f64, f64, f64, Vec<f64>), t: f64) -> Vec3 {
        let (x, y, z, _, m) = p;
        let tau = std::f64::consts::TAU;
        match m.len() {
            6 => {
                let s = m[3] * (tau * m[4] * t + m[5] + self.phase).sin();
                Vec3::new(x + m[0] * s, y + m[1] * s, z + m[2] * s)
            }
            3 => {
                let a = tau * m[1] * t + m[2] + self.phase;
                Vec3::new(x + m[0] * a.cos(), *y, z + m[0] * a.sin())
            }
            _ => Vec3::new(*x, *y, *z),
        }
    }
}

impl Source for Cloud {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let t = time.since(Time::default());
        let mut out = [0.0; 2];
        for p in &self.pts {
            let m = Mass::point(p.3, |_tm: Time| self.at(p, t));
            let d = m.difference(tower, heights, lower, upper, time);
            out[0] += d[0];
            out[1] += d[1];
        }
        out
    }
}

#[test]
fn probe() {
    let (Ok(inp), Ok(outp)) = (std::env::var("VEHICLE_SCENARIOS"), std::env::var("VEHICLE_RESULTS")) else {
        return;
    };
    let text = std::fs::read_to_string(inp).unwrap();
    let mut lines = text.lines().peekable();
    let reader = Reader::new(Instrument::aion10());
    let tower = Vec3::new(0.0, 0.0, 0.0);
    let mut out = std::fs::File::create(outp).unwrap();
    while let Some(h) = lines.next() {
        let f: Vec<&str> = h.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        if f[0] == "pass" {
            let (name, kg, d, z, v, stop, a): (&str, f64, f64, f64, f64, f64, f64) = (
                f[1], f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap(), f[5].parse().unwrap(),
                f[6].parse().unwrap(), f[7].parse().unwrap(),
            );
            let pos = |s: f64, brake: bool| -> f64 {
                let t = s - 10.0;
                if !brake || a <= 0.0 {
                    return v * t;
                }
                let ts = v / a;
                if t < -ts { stop - 0.5 * a * ts * ts + v * (t + ts) } else if t < 0.0 { stop - 0.5 * a * t * t } else { stop }
            };
            let rd = |brake: bool, t: f64| {
                let src = Mass::point(kg, move |tm: Time| Vec3::new(pos(tm.since(Time::default()), brake), d, z));
                reader.read(tower, &src, 10.0 + t).gradiometer(Sign::LowerMinusUpper)
            };
            let (mut peak, mut diff) = (0.0f64, 0.0f64);
            let mut t = -6.0;
            while t <= 6.0 {
                let c = rd(false, t);
                peak = peak.max(c.abs());
                if a > 0.0 {
                    diff = diff.max((c - rd(true, t)).abs());
                }
                t += 0.05;
            }
            writeln!(out, "{name} peak {peak:.9e} diff {diff:.9e}").unwrap();
            continue;
        }
        assert_eq!(f[0], "scenario");
        let (name, n, k, readout): (&str, usize, usize, f64) = (f[1], f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap());
        let mut pts = Vec::with_capacity(n);
        for _ in 0..n {
            let l: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
            let v: Vec<f64> = l[..4].iter().map(|s| s.parse().unwrap()).collect();
            let m: Vec<f64> = match l[4] {
                "o" => l[5..11].iter().map(|s| s.parse().unwrap()).collect(),
                "c" => l[5..8].iter().map(|s| s.parse().unwrap()).collect(),
                _ => vec![],
            };
            pts.push((v[0], v[1], v[2], v[3], m));
        }
        let mut res = Vec::new();
        for i in 0..k {
            let cloud = Cloud { pts: pts.clone(), phase: std::f64::consts::TAU * i as f64 / k as f64 };
            res.push(reader.read(tower, &cloud, readout).gradiometer(Sign::LowerMinusUpper));
        }
        write!(out, "{name}").unwrap();
        for r in res {
            write!(out, " {r:.9e}").unwrap();
        }
        writeln!(out).unwrap();
    }
}
