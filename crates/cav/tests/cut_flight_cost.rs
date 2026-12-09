//! A diagnostic, not a test: where the CPU time of a cut flight goes (no GPU; Linux only for the resident-set figure). Ignored; set `CAV_COST_SCENE`, `CAV_COST_SPEED`, `CAV_COST_FRAMES`, `CAV_COST_HALF`, `CAV_COST_ROUNDS` and `CAV_COST_CLIPMAP` (the clipmap, not the cut) and run `cargo test -p cav --test cut_flight_cost --release -- --ignored --nocapture`.
use cav_engine::world::Streaming;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, ViewSpec};
use std::time::Instant;

fn cam(t: &ViewSpec, radius: f64, pitch: f64, distance: f64, along: f64) -> ViewSpec {
    let angle = along / radius;
    let mut v = t.clone();
    v.target = [radius * angle.cos(), radius * angle.sin(), 0.0];
    v.yaw = (angle + std::f64::consts::FRAC_PI_2).to_degrees() + 180.0;
    v.pitch = pitch;
    v.distance = distance;
    v
}

/// Peak and current resident set of this process, MB (`/proc/self/status`).
fn rss() -> String {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        status
            .lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
            .map_or(0.0, |kb| kb / 1024.0)
    };
    format!("peak {:.0} MB, now {:.0} MB", field("VmHWM:"), field("VmRSS:"))
}

#[test]
#[ignore]
fn cost() {
    let scene = std::env::var("CAV_COST_SCENE").unwrap_or("town".into());
    let speed: f64 = std::env::var("CAV_COST_SPEED").ok().and_then(|s| s.parse().ok()).unwrap_or(40.0);
    let frames: usize = std::env::var("CAV_COST_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(240);
    let mut spec = cav_sim::load(&scene).unwrap();
    if let Some(half) = std::env::var("CAV_COST_HALF").ok().and_then(|s| s.parse::<f64>().ok()) {
        spec = cav_sim::dev::cut_down(&spec, half);
    }
    println!("after scene: {}", rss());
    let rounds: usize = std::env::var("CAV_COST_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    for round in 0..rounds {
        println!("round {round}");
        flight(&spec, speed, frames);
    }
}

/// One load and one flight of `spec` on a fresh streaming, as a gpu flight test does.
fn flight(spec: &cav_sim::SceneSpec, speed: f64, frames: usize) {
    let mut bare = spec.clone();
    bare.array.towers.clear();
    let template = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let contents = [PaneContent::Scene];
    let mut s = Streaming::default();
    s.use_cut = std::env::var_os("CAV_COST_CLIPMAP").is_none();
    let first = cam(&template, 30.0, 30.0, 24.0, 0.0);
    let t = Instant::now();
    s.refresh(&bare, std::slice::from_ref(&first), &contents);
    let mut steps = 0usize;
    while s.pending() > 0 {
        s.step(usize::MAX, f64::INFINITY);
        if s.take_cut_dirty() {
            s.refresh(&bare, std::slice::from_ref(&first), &contents);
        }
        steps += 1;
        if steps.is_multiple_of(5) {
            println!(
                "settling: {steps} steps, {} pending, {:.0} s, {}",
                s.pending(),
                t.elapsed().as_secs_f64(),
                rss()
            );
        }
    }
    println!("load {:.2}s, cut {} nodes", t.elapsed().as_secs_f64(), s.cut_list(0).map_or(0, <[_]>::len));
    println!("after load: {}", rss());
    println!("key bytes {}", format!("{:?}{:?}", spec.world, first).len());
    let (mut tr, mut ts, mut td) = (0.0, 0.0, 0.0);
    let mut prev = first.clone();
    for f in 1..=frames {
        let v = cam(&template, 30.0, 30.0, 24.0, f as f64 * speed / 60.0);
        let mut p = prev.clone();
        p.target = v.target;
        let t = Instant::now();
        s.refresh(&bare, std::slice::from_ref(&p), &contents);
        s.refresh(&bare, std::slice::from_ref(&v), &contents);
        tr += t.elapsed().as_secs_f64();
        prev = v.clone();
        let t = Instant::now();
        s.step(cav_engine::world::MAX_BUILDS_PER_POLL, f64::INFINITY);
        ts += t.elapsed().as_secs_f64();
        let t = Instant::now();
        if s.take_cut_dirty() {
            s.refresh(&bare, std::slice::from_ref(&v), &contents);
        }
        td += t.elapsed().as_secs_f64();
        if f % 20 == 0 {
            println!(
                "f{f}: refresh {tr:.2}s step {ts:.2}s re-ask {td:.2}s  cut {} resident {}",
                s.cut_list(0).map_or(0, <[_]>::len),
                s.frame().map_or(0, |w| w.chunks.len() + w.bricks.len())
            );
        }
    }
    println!("after flight: {}", rss());
    println!("total refresh {tr:.2}s step {ts:.2}s re-ask {td:.2}s");
}
