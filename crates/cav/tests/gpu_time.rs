//! GPU time without a stall (`TASK-S25-38`, `docs/research/profiler.md` §11: PR-G1 to PR-G3).
//! The GPU tier: `cargo xtask gpu` on a machine with a GPU whose adapter has timestamp queries.
//!
//! Criteria, written before the first measurement:
//!
//! - **PR-G1.** With GPU timing on, a frame drawn with `Renderer::draw` makes no blocking poll:
//!   `cav_gpu::blocking_polls()` (the count `gpu.blocking_polls` reports) does not change over
//!   any of 120 frames, and the numbers still arrive (at least half of the frames' results are
//!   read back). Control: the old behaviour (`GpuTimer::set_legacy_blocking`, a wait for the GPU
//!   after every submit) makes at least one blocking poll in every frame, so the same check fails
//!   on it; and the counter, run with the profiler on, reports exactly what the frames made (30 of 30).
//! - **PR-G2.** Natively, the sum of the passes' GPU times over the whole-frame pair lies in
//!   0.85 to 1.02 at the median over at least 100 frames of the town. Control: the same ratio
//!   with the hottest pass (`gpu.scene`, the bricks' pass) left out is below 0.85.
//! - **PR-G3.** The `gpu.*` work counters of two runs of the same drained views are equal, and
//!   the passes and dispatches they count equal what the timing ring itself recorded for the
//!   frames (an independent count). Control: a run of other views counts differently.

use std::sync::{Mutex, PoisonError};

use cav_engine::world::Streaming;
use cav_gpu::{Gpu, GpuOptions};
use cav_render::gpu_time::{FrameSource, GpuFrameTimes, ScopeLevel};
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, ViewSpec};

/// The profiler's state is process-wide: tests that read its counters take turns.
static PROF: Mutex<()> = Mutex::new(());

// 720p target so sub-millisecond cluster-compacted + Two-Phase Hi-Z passes aren't dominated
// solely by fixed ~31 us `Compute -> DrawIndirect` hardware barriers (~10% at 640x360 / 0.30 ms).
const SIZE: [u32; 2] = [1280, 720];

struct Town {
    spec: cav_sim::SceneSpec,
    streaming: Streaming,
}

fn town(views: &[ViewSpec]) -> Town {
    let mut spec = cav_sim::load("town").expect("town");
    spec.array.towers.clear();
    let mut streaming = Streaming::default();
    let contents = vec![PaneContent::Scene; views.len()];
    streaming.refresh(&spec, views, &contents);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    Town { spec, streaming }
}

/// A view over the town: `s` in 0 to 1 sweeps the camera round the scene.
fn view(spec: &cav_sim::SceneSpec, s: f64) -> ViewSpec {
    let mut v = ViewSpec::framing(spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    v.target = [
        20.0 + 10.0 * (std::f64::consts::TAU * s).sin(),
        10.0 + 10.0 * (std::f64::consts::TAU * s).cos(),
        0.0,
    ];
    v.yaw = 210.0 + 360.0 * s;
    v.pitch = 30.0;
    v.distance = 40.0;
    v
}

fn frame<'a>(town: &'a Town, view: &'a ViewSpec) -> Frame<'a> {
    Frame {
        scene: &town.spec,
        view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: town.streaming.frame(),
        lod: None,
    }
}

fn timed_gpu() -> Gpu {
    let gpu = Gpu::with_options(GpuOptions { timing: true, statistics: false }).expect("a GPU");
    assert!(
        gpu.device.features().contains(cav_gpu::wgpu::Features::TIMESTAMP_QUERY),
        "the adapter has no timestamp queries: PR-G needs them"
    );
    gpu
}

/// Draws `frames` frames with `draw` (never waiting) and returns each frame's blocking polls,
/// the ring's results and what it skipped. A short sleep gives the GPU time to finish: the
/// numbers are read at the next frames' polls, which never wait.
fn run_undrained(gpu: &Gpu, legacy: bool, frames: usize) -> (Vec<u64>, u64, u64) {
    let view0 = view(&cav_sim::load("town").unwrap(), 0.0);
    let town = town(std::slice::from_ref(&view0));
    let renderer = Renderer::new(gpu);
    assert!(renderer.gpu_timer().available());
    renderer.gpu_timer().set_legacy_blocking(legacy);
    let target = PaneTarget::new(gpu, SIZE);
    let mut polls = Vec::new();
    for i in 0..frames {
        let v = view(&town.spec, i as f64 / frames as f64);
        let before = cav_gpu::blocking_polls();
        renderer.draw(gpu, &target, frame(&town, &v)).unwrap();
        polls.push(cav_gpu::blocking_polls() - before);
        std::thread::sleep(std::time::Duration::from_millis(3));
    }
    let timer = renderer.gpu_timer();
    (polls, timer.results(), timer.overflow().0)
}

fn no_blocking_poll_in_any_frame(polls: &[u64]) -> bool {
    polls.iter().all(|&p| p == 0)
}

#[test]
fn gpu_timing_makes_no_blocking_poll_a_frame() {
    let _lock = PROF.lock().unwrap_or_else(PoisonError::into_inner);
    let gpu = timed_gpu();
    let frames = 120;
    let (polls, results, skipped) = run_undrained(&gpu, false, frames);
    println!("PR-G1: blocking polls per frame {polls:?}; {results} results, {skipped} frames untimed");
    assert!(no_blocking_poll_in_any_frame(&polls), "a frame made a blocking poll: {polls:?}");
    assert!(results as usize >= frames / 2, "only {results} of {frames} frames' numbers came back");

    // Control: the old blocking read-back makes one in every frame, so the same check fails.
    cav_prof::reset();
    let (legacy, _, _) = cav_prof::with_state(cav_prof::State::Counters, || run_undrained(&gpu, true, 30));
    assert!(legacy.iter().all(|&p| p >= 1), "the control did not block: {legacy:?}");
    assert!(!no_blocking_poll_in_any_frame(&legacy), "the check passed on the blocking control");
    // The counter reports them exactly: each frame's wait is counted in its own frame, after
    // the submit (the delta is taken at the frame's end).
    let snapshot = cav_prof::snapshot();
    let counted = snapshot.counters.iter().find(|c| c.name == "gpu.blocking_polls").map_or(0, |c| c.value);
    assert_eq!(counted, 30, "the counter saw {counted} of the control's 30 blocking polls");
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The share of the frame the passes take when `without` is left out of the sum.
fn share_without(times: &GpuFrameTimes, without: Option<&str>) -> f64 {
    let sum: f64 = times
        .scopes
        .iter()
        .filter(|s| s.level == ScopeLevel::Pass && Some(s.name) != without)
        .map(|s| s.ms)
        .sum();
    sum / times.frame_ms
}

#[test]
fn gpu_scopes_sum_to_the_frame() {
    let _lock = PROF.lock().unwrap_or_else(PoisonError::into_inner);
    let gpu = timed_gpu();
    let view0 = view(&cav_sim::load("town").unwrap(), 0.0);
    let town = town(std::slice::from_ref(&view0));
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, SIZE);
    assert!(renderer.gpu_timer().has_inner_marks(), "native timing should have inner marks");
    let mut seen = std::collections::BTreeMap::new();
    for i in 0..400 {
        let v = view(&town.spec, f64::from(i) / 400.0);
        renderer.draw(&gpu, &target, frame(&town, &v)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(3));
        if let Some(t) = renderer.gpu_timing() {
            seen.insert(t.frame, t);
        }
    }
    let frames: Vec<&GpuFrameTimes> = seen.values().collect();
    assert!(frames.len() >= 100, "only {} frames' numbers read", frames.len());
    assert!(frames.iter().all(|t| t.frame_source == FrameSource::Encoder));
    let share = median(frames.iter().map(|t| share_without(t, None)).collect());
    let without = median(frames.iter().map(|t| share_without(t, Some("gpu.scene"))).collect());
    println!(
        "PR-G2: median pass share {share:.3} over {} frames (without the scene pass {without:.3}); \
         frame p50 {:.3} ms; alignment of the last: {:?}",
        frames.len(),
        median(frames.iter().map(|t| t.frame_ms).collect()),
        frames.last().map(|t| t.alignment),
    );
    assert!((0.85..=1.02).contains(&share), "the passes take {share:.3} of the frame");
    // Control: the hottest scope dropped from the sum falls out of the band.
    assert!(without < 0.85, "leaving out the scene pass left {without:.3}: the band cannot fail");
    // The inner scopes lie within their pass, and the world's are there.
    for t in &frames {
        let scene = t.scope_ms("gpu.scene").expect("the scene pass is timed");
        let inner: f64 = t.scopes.iter().filter(|s| s.level == ScopeLevel::Inner).map(|s| s.ms).sum();
        assert!(inner <= scene * 1.02 + 0.01, "inner scopes {inner} exceed the pass {scene}");
    }
    assert!(frames.iter().any(|t| t.scope_ms("gpu.scene.bricks").is_some()));
}

/// What the ring recorded for frames `0..n` (by the timer's frame number): the pass scopes and
/// the cull dispatches.
fn ring_counts(seen: &std::collections::BTreeMap<u64, GpuFrameTimes>, n: u64) -> (u64, u64) {
    let mut passes = 0;
    let mut dispatches = 0;
    for f in 0..n {
        let t = seen.get(&f).unwrap_or_else(|| panic!("frame {f}'s numbers never came back"));
        passes += t.scopes.iter().filter(|s| s.level == ScopeLevel::Pass).count() as u64;
        dispatches += t
            .scopes
            .iter()
            .filter(|s| {
                s.level == ScopeLevel::Pass
                    && matches!(s.name, "gpu.cull" | "gpu.cull_phase2" | "gpu.hiz" | "gpu.hiz_phase1")
            })
            .count() as u64;
    }
    (passes, dispatches)
}

/// Waits (non-blocking polls, no fixed sleep) until the frame just drawn has had its numbers
/// read back, so the ring is empty for the next: a full ring means an untimed frame, and on a
/// slow or shared GPU no chosen sleep is long enough (the build PC's flake, two GPU tests at once).
fn settled(renderer: &Renderer, gpu: &Gpu) {
    let timeout = std::time::Duration::from_secs(30);
    assert!(
        renderer.gpu_timer().settle(gpu, timeout),
        "the GPU's timestamps did not come back in {timeout:?}"
    );
}

/// Draws `views` (drained: every mesh made now) with the profiler counting, then a few more
/// frames, uncounted, to read every frame's numbers back. Returns the `gpu.*` work counters of
/// the first draws and every frame's numbers from the ring (all of them: the ring's history is
/// drained after each draw, not just its newest result).
fn drained(
    gpu: &Gpu,
    offsets: &[f64],
) -> (std::collections::BTreeMap<&'static str, u64>, std::collections::BTreeMap<u64, GpuFrameTimes>) {
    let views: Vec<ViewSpec> = {
        let spec = cav_sim::load("town").unwrap();
        offsets.iter().map(|&s| view(&spec, s)).collect()
    };
    let town = town(&views);
    let renderer = Renderer::new(gpu);
    let target = PaneTarget::new(gpu, SIZE);
    let mut seen = std::collections::BTreeMap::new();
    let mut take = |renderer: &Renderer| {
        for t in renderer.gpu_timer().drain_results() {
            seen.insert(t.frame, t);
        }
    };
    cav_prof::reset();
    cav_prof::with_state(cav_prof::State::Counters, || {
        for v in &views {
            renderer.draw_complete(gpu, &target, frame(&town, v)).unwrap();
            settled(&renderer, gpu);
            take(&renderer);
        }
    });
    let counters: std::collections::BTreeMap<&'static str, u64> = cav_prof::scripts::work_counters(
        &cav_prof::snapshot(),
        cav_prof::scripts::ScriptMode::FlythroughDrain,
    )
    .into_iter()
    .filter(|(name, _)| name.starts_with("gpu."))
    .collect();
    // Uncounted frames of the last view read the numbers of the counted ones back.
    let last = views.last().expect("a view");
    for _ in 0..12 {
        renderer.draw_complete(gpu, &target, frame(&town, last)).unwrap();
        settled(&renderer, gpu);
        take(&renderer);
    }
    let (skipped, dropped, lost) = renderer.gpu_timer().overflow();
    assert_eq!((skipped, dropped, lost), (0, 0, 0), "a frame went untimed or a scope was lost");
    (counters, seen)
}

#[test]
fn gpu_counters_equal_across_runs_and_the_rings_own_count() {
    let _lock = PROF.lock().unwrap_or_else(PoisonError::into_inner);
    let gpu = timed_gpu();
    let offsets: Vec<f64> = (0..8).map(|i| f64::from(i) / 8.0).collect();
    let (a, seen) = drained(&gpu, &offsets);
    let n = offsets.len() as u64;
    let (a_passes, a_dispatches) = ring_counts(&seen, n);
    let (b, _) = drained(&gpu, &offsets);
    println!("PR-G3: {a:?}; the ring counted {a_passes} passes, {a_dispatches} dispatches");
    assert_eq!(a, b, "the gpu.* work counters of two runs of the same drained views differ");
    assert!(a["gpu.draw_calls"] > 0 && a["gpu.bytes_uploaded"] > 0);
    assert_eq!(a.get("gpu.blocking_polls").copied().unwrap_or(0), 0, "a drained frame blocked");
    assert_eq!(a["gpu.passes"], a_passes, "the counter's passes are not the passes the ring timed");
    assert_eq!(a.get("gpu.dispatches").copied().unwrap_or(0), a_dispatches);
    // Control for the ring-count half: tallying one frame fewer from the ring disagrees with
    // the counter, so the equality above can fail.
    let (short_passes, _) = ring_counts(&seen, n - 1);
    assert_ne!(a["gpu.passes"], short_passes, "the ring's tally cannot tell a missing frame");
    // Control: other views count differently, so the equality can fail.
    let other: Vec<f64> = (0..8).map(|i| 0.5 + f64::from(i) / 16.0).collect();
    let (c, _) = drained(&gpu, &other);
    assert_ne!(a, c, "views of other places counted the same: the counters see nothing");
}

#[test]
fn gpu_pipeline_statistics_are_opt_in_and_count_the_scene_pass() {
    let _lock = PROF.lock().unwrap_or_else(PoisonError::into_inner);
    // Criterion: with statistics asked for (and the adapter having them) the scene pass's
    // fragment invocations are at least the pixels it covers (the ground and the world fill the
    // 640 x 360 view), and vertex invocations are non-zero; without them the numbers are `None`
    // (control: the default device never pays for them).
    let view0 = view(&cav_sim::load("town").unwrap(), 0.0);
    let town = town(std::slice::from_ref(&view0));
    let read = |options: GpuOptions| {
        let gpu = Gpu::with_options(options).expect("a GPU");
        let renderer = Renderer::new(&gpu);
        let target = PaneTarget::new(&gpu, SIZE);
        let mut last = None;
        for _ in 0..12 {
            renderer.draw(&gpu, &target, frame(&town, &view0)).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(5));
            last = renderer.gpu_timing().or(last);
        }
        (renderer.gpu_timer().has_statistics(), last)
    };
    let (has, with) = read(GpuOptions { timing: true, statistics: true });
    let (control_has, without) = read(GpuOptions { timing: true, statistics: false });
    assert!(!control_has && without.expect("timed").fragment_invocations.is_none());
    if has {
        let t = with.expect("numbers came back");
        let fragments = t.fragment_invocations.expect("statistics were asked for");
        println!("pipeline statistics: {fragments} fragment, {:?} vertex invocations", t.vertex_invocations);
        assert!(fragments >= u64::from(SIZE[0] * SIZE[1]) / 2, "{fragments} fragments for the pane");
        assert!(t.vertex_invocations.is_some_and(|v| v > 0));
    } else {
        println!("this adapter has no PIPELINE_STATISTICS_QUERY: the statistics path is not exercised");
    }
}
