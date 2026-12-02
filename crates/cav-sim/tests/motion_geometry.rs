//! Motion geometry: what the harmonic ratio of an orbit says about its direction, and the
//! symmetries it must keep (TASK-S6-04; `docs/slices/S6.md` §3 row G2; `plan/VALIDATION-AND-RESEARCH.md`
//! §2.2). Today's motions only: `Circular` and `Linear`. A test that needs a body to *turn*
//! belongs to the pose (TASK-S6-09) and is at the bottom, ignored, with the interface it waits for.
//!
//! # The set-up
//!
//! One AION-10 tower at the origin (x east, y north, z up; metres). A point mass of 100 kg orbits
//! a centre `(D, 0, h)` = `(3, 0, 2)` m with radius `r` = 1 m at `f₀` = 0.05 Hz. The orbit's tilt `θ`
//! is the angle of its plane from the horizontal about the axis `x̂` (the line from the tower to
//! the centre, D), so the plane always contains D:
//!
//! ```text
//! u = r·(1, 0, 0)            v = r·(0, cos θ, sin θ)          p(t) = centre + u cos φ + v sin φ
//! ```
//!
//! θ = 0° is the horizontal orbit, θ = 90° the vertical orbit in the (D, h) plane. The gradiometer
//! phase of the tower is read for 1000 shots, 2 s apart (2000 s = 100 periods, so the lines at
//! `n·f₀` are on bins 100·n); the *height* of a harmonic is its periodogram power, rad²/Hz, with
//! the scripts' mean-removed classical periodogram; the *ratio* `R = S(2f₀)/S(f₀)`.
//!
//! # Why the symmetries must hold (derived before measuring)
//!
//! The tower sits on the line `x = y = 0` and the orbit's centre in the plane `y = 0`, so the
//! scene is mirror-symmetric under `y → −y`, and a point mass's phase depends on the source only
//! through `(x, |y|, z)`.
//!
//! 1. **θ → 180° − θ.** `v(180° − θ) = r·(0, −cos θ, sin θ)` is `v(θ)` with its y flipped, and `u`
//!    has no y: the whole orbit is the mirror image, every shot reads the same number (to rounding).
//!    The ratio is therefore unchanged, ≤ 1e-12 relative.
//! 2. **Reversing the circulation** (`v → −v`): `p(t_m + s)` becomes `p(t_m − s)` when the orbit's
//!    phase is zero at `t_m`, the middle of the series' shot windows. With the launch that closes
//!    the arms (`symmetric_launch`, u₀ = gT − v_kick/2) each arm is its own mirror image about T,
//!    so a shot reads the original orbit's mirror-image shot about `t_m`; the grid of windows is
//!    symmetric about `t_m`, so the reversed series is the original *reversed in order* and its
//!    periodogram is the same at every bin, ≤ 1e-12 relative. The phase has to be set so: with
//!    the orbit at phase 0 at t = 0 the mirror shot falls 1.46 s off the grid, the series is the
//!    same orbit sampled at another offset, and the harmonics above Nyquist (9f₀, 11f₀, …) fold
//!    onto the lines with other phases: a difference of a few 1e-4 (recorded by the control).
//! 3. **The w-motion of a horizontal orbit.** Call `w` the horizontal displacement across D (here
//!    y). The phase is even in `w`, so an oscillation along y at `f₀` makes a signal with period
//!    `1/(2f₀)`: only even lines. Half a period is 10 shots, so the shot grid keeps the symmetry
//!    and the `f₀` line is rounding only: its amplitude ≤ 1e-12 of the `2f₀` line's.
//!
//! # Criteria, written before measuring
//!
//! | | Property | Pass | Control arm (must fail the pass criterion) |
//! |---|---|---|---|
//! | S1 | `R(θ) = R(180° − θ)` at θ = 15°, 30°, 60°, 75° | ≤ 1e-12 relative | the orbit's centre 0.5 m off the tower's plane (y = 0.5) breaks the mirror: difference ≥ 1e-6 |
//! | S2 | `R` the same for the reversed orbit with the phase set to zero at `t_m`, θ = 0°, 30°, 60°, 90° | ≤ 1e-12 relative, symmetric launch | the default launch, which does not close the arms: difference ≥ 1e-6; the phase left at zero (the series sampled off the mirror grid): difference ≥ 1e-5 at θ = 30° |
//! | S3 | y-oscillation: line at `f₀` ≤ 1e-12 of line at `2f₀` (amplitude) | as stated | the same oscillation inclined 30° out of the horizontal (towards z): ratio ≥ 1e-2 |
//! | S4 | the ratio depends on θ (so S1 and S2 are not vacuous) | `R(0°)`, `R(30°)`, `R(60°)`, `R(90°)` pairwise differ by ≥ 1e-3 relative | — (it is its own control) |
//!
//! Recorded, not gated (measured at θ = 0°, 30°, 60°, 90°, D = 3, h = 2, r = 1): `R` = 0.0207, 0.1104,
//! 0.1235, 0.1263 for the tilt about D, the geometry above. So here the *horizontal* orbit has the
//! smallest ratio, the opposite of the plan's reading of the paper (maximal at 0°); for the tilt
//! about the horizontal axis across D, at h = 0 and D = 3 or 5, `R` falls from the horizontal to
//! the vertical orbit, but at h = 2 it does not (0.0207, 0.0740, 0.00065 at 0°, 45°, 90°). Which
//! axis, D and h the paper's figure uses is for the reference scripts' fixtures (G1) to say.
//!
//! Where the oracle row G1 (the paper's maximum at 0° and 180°, minimum at 90° and 270°, against
//! the reference scripts' fixtures) is not reached from here, see `docs/slices/S6.md` §7.

use cav_core::forward::Channel;
use cav_core::spectrum::{Classical, periodogram};
use cav_sim::read::signal;
use cav_sim::{BodySpec, Motion, SceneSpec, TowerSpec, dev};

/// The orbit's frequency, hertz.
const F0: f64 = 0.05;
/// Shots in the series; at 2 s apart, 100 periods of `F0`.
const SHOTS: usize = 1000;
/// The tower's cycle, seconds.
const CYCLE: f64 = 2.0;
/// The orbit's radius, metres.
const RADIUS: f64 = 1.0;
/// Where the orbit is centred, metres: D = 3 east of the tower, h = 2 up.
const CENTRE: [f64; 3] = [3.0, 0.0, 2.0];

/// One tower at the origin and one 100 kg point mass on `motion`, with the launch that closes
/// the arms.
fn scene(motion: Motion) -> SceneSpec {
    scene_launched(motion, true)
}

/// As [`scene`]; with `closed` false the instrument keeps its default launch velocity, which does
/// not close the arms at 2T.
fn scene_launched(motion: Motion, closed: bool) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.duration = SHOTS as f64 * CYCLE;
    if closed {
        scene.array.instrument.launch_velocity = scene.array.instrument.instrument().symmetric_launch();
    }
    scene.bodies = vec![BodySpec::moving("orbiter", 100.0, motion)];
    assert_eq!(scene.validate(), Ok(()));
    scene
}

/// The time in the middle of the shots' windows, seconds: shot `k` flies from `2k` to `2k + 2T`
/// (T = 0.73 s), so the first window's middle is at `T` and the last's at `2(N − 1) + T`.
const MIDDLE: f64 = (SHOTS - 1) as f64 * CYCLE / 2.0 + 0.73;

/// The orbit of tilt `tilt` degrees about D, turning `sense` (+1 or −1), its centre `centre`,
/// at phase 0 at t = 0.
fn orbit(tilt: f64, sense: f64, centre: [f64; 3]) -> Motion {
    orbit_from(tilt, sense, centre, 0.0)
}

/// As [`orbit`], with the phase `phase` degrees at t = 0.
fn orbit_from(tilt: f64, sense: f64, centre: [f64; 3], phase: f64) -> Motion {
    let (sin, cos) = tilt.to_radians().sin_cos();
    Motion::Circular {
        centre,
        u: [RADIUS, 0.0, 0.0],
        v: [0.0, sense * RADIUS * cos, sense * RADIUS * sin],
        frequency: F0,
        phase,
    }
}

/// The periodogram of the tower's gradiometer phase for `motion`: heights (rad²/Hz) at the lines
/// `n·F0`, n = 1…=4, read off bins `100·n`.
fn lines(motion: Motion) -> [f64; 4] {
    lines_of(&scene(motion))
}

/// As [`lines`], for a scene already made.
fn lines_of(scene: &SceneSpec) -> [f64; 4] {
    let read = signal(scene).expect("a short timeline");
    let series = read.channel(0, Channel::Gradiometer);
    assert_eq!(series.len(), SHOTS, "every shot is taken");
    let spectrum = periodogram(series, CYCLE, Classical::SCRIPTS);
    let line = |n: usize| {
        let bin = spectrum.bin_of(n as f64 * F0).expect("a spectrum");
        assert!((spectrum.frequencies[bin] - n as f64 * F0).abs() < 1e-12, "line {n} is on a bin");
        spectrum.power[bin]
    };
    [line(1), line(2), line(3), line(4)]
}

/// The second-to-first harmonic height ratio of `motion`.
fn ratio(motion: Motion) -> f64 {
    let heights = lines(motion);
    heights[1] / heights[0]
}

/// As [`ratio`], for a scene already made.
fn ratio_of(scene: &SceneSpec) -> f64 {
    let heights = lines_of(scene);
    heights[1] / heights[0]
}

/// `|a − b| / |a|`.
fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs()
}

#[test]
fn ratio_symmetries() {
    // S1: the reflection θ → 180° − θ.
    let off_plane = [CENTRE[0], 0.5, CENTRE[2]];
    for tilt in [15.0, 30.0, 60.0, 75.0] {
        let (a, b) = (ratio(orbit(tilt, 1.0, CENTRE)), ratio(orbit(180.0 - tilt, 1.0, CENTRE)));
        assert!(relative(a, b) <= 1e-12, "S1 at θ = {tilt}°: R = {a:e} against {b:e}");
        println!("S1 θ = {tilt}°: R = {a:e}, residual {:e}", relative(a, b));
        // Control: off the tower's plane the mirror is not a symmetry.
        let (a, b) = (ratio(orbit(tilt, 1.0, off_plane)), ratio(orbit(180.0 - tilt, 1.0, off_plane)));
        assert!(relative(a, b) >= 1e-6, "S1 control at θ = {tilt}°: {a:e} against {b:e}");
    }

    // S2: reversing the circulation.
    let at_middle = -360.0 * F0 * MIDDLE;
    for tilt in [0.0, 30.0, 60.0, 90.0] {
        let (a, b) = (
            ratio(orbit_from(tilt, 1.0, CENTRE, at_middle)),
            ratio(orbit_from(tilt, -1.0, CENTRE, at_middle)),
        );
        assert!(relative(a, b) <= 1e-12, "S2 at θ = {tilt}°: R = {a:e} against {b:e}");
    }
    // Control: with the launch that does not close the arms, the shot is not its own mirror image
    // about T and the reversed orbit is read differently.
    let open = |sense: f64| ratio_of(&scene_launched(orbit_from(30.0, sense, CENTRE, at_middle), false));
    let (a, b) = (open(1.0), open(-1.0));
    assert!(relative(a, b) >= 1e-6, "S2 control (open arms): {a:e} against {b:e}");
    // Control: the phase left at zero, the mirror shots are off the grid (aliasing, see above).
    let (a, b) = (ratio(orbit(30.0, 1.0, CENTRE)), ratio(orbit(30.0, -1.0, CENTRE)));
    assert!(relative(a, b) >= 1e-5, "S2 control (off the grid): {a:e} against {b:e}");

    // S3: the w-motion (here y) of a horizontal orbit reaches the phase only from 2f₀ up.
    let swing = |tilt: f64| {
        let (sin, cos) = tilt.to_radians().sin_cos();
        Motion::Linear {
            centre: CENTRE,
            amplitude: [0.0, RADIUS * cos, RADIUS * sin],
            frequency: F0,
            phase: 0.0,
        }
    };
    let across = lines(swing(0.0));
    assert!(across[1] > 0.0, "the 2f₀ line is there");
    let leak = (across[0] / across[1]).sqrt();
    assert!(leak <= 1e-12, "S3: the f₀ line is {leak:e} of the 2f₀ line");
    println!("S3 f₀ line over 2f₀ line: {leak:e}");
    // Control: tilted 30° out of the horizontal, the z-part drives f₀.
    let tilted = lines(swing(30.0));
    let leak = (tilted[0] / tilted[1]).sqrt();
    assert!(leak >= 1e-2, "S3 control: the f₀ line is only {leak:e} of the 2f₀ line");

    // S4: the ratio depends on the tilt.
    let tilts: Vec<f64> = [0.0, 30.0, 60.0, 90.0].iter().map(|&t| ratio(orbit(t, 1.0, CENTRE))).collect();
    println!("R at θ = 0°, 30°, 60°, 90°: {tilts:?}");
    for i in 0..tilts.len() {
        for j in i + 1..tilts.len() {
            assert!(relative(tilts[i], tilts[j]) >= 1e-3, "S4: R at tilt {i} and {j}: {tilts:?}");
        }
    }
}

/// G3 (written against an interface note, to be enabled when TASK-S6-09 merges): an orbit made by
/// *turning* a body (a body on `Circular` whose arm points are carried round by an `Orientation`)
/// must read the same ratio as the orbit written with `u`, `v` directly.
///
/// The interface it waits for: `BodySpec::orientation: Orientation` with `Orientation::Fixed
/// { axis, angle }` (degrees about a unit axis in the world's frame), applied to a body's own
/// geometry about its pivot. A point mass at `p` turned about the pivot by angle θ about `x̂`
/// reads as the same mass at the turned point; so `Circular` with `u = r·x̂, v = r·ŷ` about the
/// centre, and `Fixed { x̂, θ }` about the centre, must have the ratio of `orbit(θ, …)`, to 1e-12.
/// Control: the angle −θ gives θ's mirror image, equal by S1 only when θ → 180° − θ, so the test
/// uses θ = 30° against 150°, which differ by the mirror and agree, and 30° against 60°, which
/// does not.
#[test]
#[ignore = "TASK-S6-09 has merged, but `Orientation::Fixed` has no pivot, so a turned point mass does not move: to be written with `Spin { axis, pivot }` (its centre goes round a circle across `axis`), not yet done"]
fn a_turned_orbit_has_the_ratio_of_the_tilted_one() {
    unreachable!("no `Orientation` yet: see the doc above for what to write here");
}
