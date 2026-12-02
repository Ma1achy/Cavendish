//! G1 (`docs/slices/S6.md` §3, TASK-S6-04): what the direction of a source's motion does to the
//! harmonic ratio, against George's `fig2_final.py`, `fig2_circle_summary.py`,
//! `fig2_directions_1d.py` and `fig2_multi_directional.py` (`fixtures/scripts/PROVENANCE.md`).
//!
//! The scripts sweep their sweeps in `__main__` blocks; the harness ran each sweep with the
//! script's own `compute_phases`, `periodogram`, `fold_frequency` and `peak_at` (`peak_near` for the
//! pendulum), with no ULDM tone and no noise, so a ratio is the geometry's alone. Each case checks
//! three things, written before anything was measured:
//!
//! 1. **The spectrum.** `cav_core::spectrum::periodogram` of each fixture series, read at the bin
//!    nearest each folded harmonic as the scripts read it, gives the fixture's peaks to 4e-15 of
//!    the row's f0 peak: the tolerance S1 used for the same scripts' spectra (`spectra.rs`), on the
//!    same cadence.
//! 2. **The engine.** The engine with the scripts' constants and the rule that copies their sampling
//!    (`Quadrature::ScriptTrapezoid { lag: 1 }`, S1's R9) makes each series to 1e-9 of its peak (S1's
//!    bar), and its peaks to 1e-8 of the sweep's largest f0 peak (the series' error carried through
//!    a line, which is linear in the series, with a factor ten for the f0 line being smaller than
//!    the series' peak). The case's measure is the peaks'.
//! 3. **The geometry.** What the figure says: the shape of the curve (where its extremes are), and a
//!    control that fails: the same sweep with every angle 10° off does not match.
//!
//! The engine's own model (its audited Gauss rule, not the scripts' trapezoid) is printed beside
//! each sweep for the record: the scripts' rule error moves the peaks by a few parts in 1e4 (S1).

use std::f64::consts::TAU;

use cav_core::Vec3;
use cav_core::forward::{Instrument, Mass, PHASE_TOLERANCE, Quadrature, Reader};
use cav_core::spectrum::{Classical, fold_frequency, periodogram};
use oracle::{fixture, fixtures, worst_of_peak};

/// The scripts' cycle time, seconds: every one of the four runs the 100 m instrument at 5 s.
const CYCLE: f64 = 5.0;
/// Their Nyquist frequency, hertz.
const NYQUIST: f64 = 0.5 / CYCLE;
/// The scripts' source: 1 kg, 3 m from the axis along D, about 1 m up, 0.5 m amplitude.
const MASS: f64 = 1.0;
const D: f64 = 3.0;
const H0: f64 = 1.0;
const AMP: f64 = 0.5;
/// The scripts' super-Nyquist fundamental for every sweep but `fig2_final.py`'s, hertz.
const F_CIRC: f64 = 0.131;

/// The 100 m instrument with the scripts' constants and launch (S1, `scripts.rs`).
fn script_instrument() -> Instrument {
    let mut instrument = Instrument::aice().with_script_constants();
    instrument.launch_velocity = instrument.symmetric_launch();
    instrument
}

/// A two-dimensional fixture as its rows.
fn rows(relative: &str) -> Vec<Vec<f64>> {
    let path = fixtures().join(relative);
    let bytes = std::fs::read(&path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    let (shape, values) = cav_core::npy::parse(&bytes)
        .and_then(cav_core::npy::Array::into_f64)
        .unwrap_or_else(|why| panic!("{relative}: {why}"));
    assert_eq!(shape.len(), 2, "{relative} has shape {shape:?}");
    values.chunks(shape[1]).map(<[f64]>::to_vec).collect()
}

/// The peaks of a series at its first `harmonics` folded harmonics of `f0`, in µrad/√Hz, read as
/// the scripts read them: the periodogram with the mean off and the zero bin dropped, at the bin
/// nearest the folded frequency, or (`split` above zero, the pendulum's `peak_near`) the largest
/// bin within `3·k·split` of it, if there is one.
fn peaks(series: &[f64], f0: f64, harmonics: usize, split: f64) -> Vec<f64> {
    let spectrum = periodogram(series, CYCLE, Classical::SCRIPTS);
    (1..=harmonics)
        .map(|k| {
            let target = fold_frequency(k as f64 * f0, NYQUIST);
            let width = 3.0 * k as f64 * split;
            let near: Vec<usize> = (0..spectrum.frequencies.len())
                .filter(|&i| split > 0.0 && (spectrum.frequencies[i] - target).abs() <= width)
                .collect();
            let bin = if near.is_empty() {
                spectrum.bin_of(target).expect("a spectrum")
            } else {
                // numpy's argmax: the first of equals.
                near.iter()
                    .copied()
                    .fold(near[0], |best, i| if spectrum.power[i] > spectrum.power[best] { i } else { best })
            };
            spectrum.power[bin].sqrt() * 1e6
        })
        .collect()
}

/// `fig2_final.py`'s and `fig2_circle_summary.py`'s `traj_inclined_circle`, made three-dimensional
/// with the tower at the origin and D along x (the scripts keep only the height and the horizontal
/// distance, which is all the potential sees). `fig2_final.py` tilts the circle about D: at θ the
/// across-D component is `cos θ` and the height `sin θ`, both in phase with `sin ωt`.
fn tilted_about_d(f: f64) -> impl Fn(f64, f64) -> Vec3 + Copy + Send + Sync + 'static {
    move |theta, t| {
        let (phase, alpha) = (TAU * f * t, theta.to_radians());
        Vec3::new(
            D + AMP * phase.cos(),
            AMP * alpha.cos() * phase.sin(),
            H0 + AMP * alpha.sin() * phase.sin(),
        )
    }
}

/// `fig2_circle_summary.py`'s and `fig2_multi_directional.py`'s `traj_inclined_circle`: the circle
/// tilted about the horizontal axis across D, so that the height and the D component share `cos ωt`.
fn tilted_across_d(f: f64) -> impl Fn(f64, f64) -> Vec3 + Copy + Send + Sync + 'static {
    move |alpha, t| {
        let (phase, alpha) = (TAU * f * t, alpha.to_radians());
        Vec3::new(
            D + AMP * alpha.cos() * phase.cos(),
            AMP * phase.sin(),
            H0 + AMP * alpha.sin() * phase.cos(),
        )
    }
}

/// `fig2_directions_1d.py`'s `traj_linear_angle`: along a line `beta` from vertical.
fn line_from_vertical(f: f64) -> impl Fn(f64, f64) -> Vec3 + Copy + Send + Sync + 'static {
    move |beta, t| {
        let (swing, beta) = (AMP * (TAU * f * t).cos(), beta.to_radians());
        Vec3::new(D + swing * beta.sin(), 0.0, H0 + swing * beta.cos())
    }
}

/// The series of a point source on `at(t)` at `times`: by the rule that copies the scripts'
/// sampling (`own` false), or by the engine's own audited model.
fn series(at: impl Fn(f64) -> Vec3 + Clone + Send + Sync + 'static, times: &[f64], own: bool) -> Vec<f64> {
    let instrument = script_instrument();
    let source = Mass::point(MASS, move |t: cav_core::time::Time| at(t.seconds()));
    if own {
        let reader = Reader::new(instrument);
        return times
            .iter()
            .map(|&t| {
                reader.read_to(Vec3::ZERO, &source, t, PHASE_TOLERANCE).reading.gradiometer(instrument.sign)
            })
            .collect();
    }
    let quadrature = Quadrature::ScriptTrapezoid { step: 0.01, nodes: 500, lag: 1 };
    let reader = Reader::new(Instrument { quadrature, ..instrument });
    times.iter().map(|&t| reader.phase(Vec3::ZERO, &source, t)).collect()
}

/// The largest difference between two tables of peaks, over the largest f0 peak of the second.
fn worst_peak(ours: &[Vec<f64>], theirs: &[Vec<f64>]) -> f64 {
    let largest = theirs.iter().fold(0.0f64, |m, row| m.max(row[0]));
    ours.iter().zip(theirs).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold(0.0, f64::max)
        / largest
}

/// What one sweep measured.
struct Sweep {
    /// The fixture's angles, degrees.
    angles: Vec<f64>,
    /// The fixture's f0 and 2f0 peaks at each angle, µrad/√Hz.
    theirs: Vec<Vec<f64>>,
    /// The engine's (the scripts' sampling), the same.
    ours: Vec<Vec<f64>>,
    /// The engine's own model's, the same.
    own: Vec<Vec<f64>>,
    /// Worst of point 2's series check, as a fraction of each series' peak.
    series: f64,
}

/// Runs one sweep of `dir` (points 1 and 2 of the header), with `shape(angle, t)` the source.
fn sweep(dir: &str, f0: f64, shape: impl Fn(f64, f64) -> Vec3 + Copy + Send + Sync + 'static) -> Sweep {
    let times = fixture(&format!("scripts/{dir}/t.npy"));
    let angles = fixture(&format!("scripts/{dir}/angle_deg.npy"));
    let published = rows(&format!("scripts/{dir}/phase_published.npy"));
    let theirs = rows(&format!("scripts/{dir}/peaks_urad.npy"));
    let ratio = fixture(&format!("scripts/{dir}/ratio.npy"));
    assert_eq!(
        (published.len(), theirs.len(), ratio.len()),
        (angles.len(), angles.len(), angles.len()),
        "{dir}"
    );
    // The fixture is of the instrument and cadence this file thinks it is.
    let instrument = script_instrument();
    assert_eq!(meta_number(dir, "delta_r"), instrument.ifo_separation, "{dir}");
    assert_eq!(meta_number(dir, "T_cyc"), CYCLE, "{dir}");
    assert_eq!(meta_number(dir, "f0"), f0, "{dir}");
    // 1. The spectrum, on the fixture's own series.
    let mut spectrum = 0.0f64;
    for (row, peak) in published.iter().zip(&theirs) {
        let read = peaks(row, f0, 2, 0.0);
        spectrum =
            spectrum.max(read.iter().zip(peak).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / peak[0]);
    }
    for (peak, r) in theirs.iter().zip(&ratio) {
        assert_eq!((peak[1] / peak[0]).to_bits(), r.to_bits(), "{dir}: the ratio is the peaks'");
    }
    eprintln!(
        "{dir}: our periodogram of the fixture's series against its peaks: {spectrum:e} of the f0 peak"
    );
    assert!(spectrum <= 4e-15, "{dir}: the spectrum is {spectrum:e} of the f0 peak");
    // 2. The engine, by the scripts' sampling and by its own model.
    let (mut ours, mut own, mut worst) = (Vec::new(), Vec::new(), 0.0f64);
    for (angle, reference) in angles.iter().zip(&published) {
        let angle = *angle;
        let made = series(move |t| shape(angle, t), &times, false);
        worst = worst.max(worst_of_peak(&made, reference));
        ours.push(peaks(&made, f0, 2, 0.0));
        own.push(peaks(&series(move |t| shape(angle, t), &times, true), f0, 2, 0.0));
    }
    assert!(worst <= 1e-9, "{dir}: a series is {worst:e} of its peak from the fixture");
    eprintln!(
        "{dir}: series {worst:e} of the peak; peaks {:e} of the largest f0 peak; the engine's own model's peaks {:e}",
        worst_peak(&ours, &theirs),
        worst_peak(&own, &theirs)
    );
    Sweep { angles, theirs, ours, own, series: worst }
}

/// Point 3's control: the engine's sweep with every angle `shift` degrees off, against the fixture.
fn shifted(
    dir: &str,
    f0: f64,
    shape: impl Fn(f64, f64) -> Vec3 + Copy + Send + Sync + 'static,
    shift: f64,
) -> f64 {
    let times = fixture(&format!("scripts/{dir}/t.npy"));
    let theirs = rows(&format!("scripts/{dir}/peaks_urad.npy"));
    let ours: Vec<Vec<f64>> = fixture(&format!("scripts/{dir}/angle_deg.npy"))
        .iter()
        .map(|&angle| peaks(&series(move |t| shape(angle + shift, t), &times, false), f0, 2, 0.0))
        .collect();
    worst_peak(&ours, &theirs)
}

/// The ratio 2f0/f0 of a table of peaks.
fn ratios(table: &[Vec<f64>]) -> Vec<f64> {
    table.iter().map(|p| p[1] / p[0]).collect()
}

/// The angles (degrees) where `values` is largest, to within `1e-9` relative (several angles may
/// be the same orbit), and the angles of its strict local minima inside the sweep.
fn extremes(angles: &[f64], values: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let high = values.iter().fold(f64::MIN, |h, v| h.max(*v));
    let largest = angles
        .iter()
        .zip(values)
        .filter(|(_, v)| (high - **v).abs() <= 1e-9 * high)
        .map(|(a, _)| *a)
        .collect();
    let minima = (1..values.len() - 1)
        .filter(|&i| values[i] < values[i - 1] && values[i] < values[i + 1])
        .map(|i| angles[i])
        .collect();
    (largest, minima)
}

/// A number of a fixture's `meta.json`, by its key (the first match).
fn meta_number(dir: &str, key: &str) -> f64 {
    let path = fixtures().join("scripts").join(dir).join("meta.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    let key = format!("\"{key}\":");
    let at = text.find(&key).unwrap_or_else(|| panic!("{dir}/meta.json has no {key}"));
    let rest = text[at + key.len()..].trim_start();
    let end = rest.find([',', '\n', '}']).expect("the number ends");
    rest[..end].trim().parse().unwrap_or_else(|why| panic!("{dir}/meta.json {key} {why}"))
}

/// G1, the circle: `fig2_final.py` (tilted about D, 0.092 Hz, every 5° round) and
/// `fig2_circle_summary.py` (tilted across D, 0.131 Hz, nine angles). Criteria, written first: points
/// 1 and 2 of the header; `fig2_final.py`'s ratio is mirrored about 90° to 1e-12 (θ → 180° − θ
/// flips only the across-D component, which the potential sees squared), its largest value is at
/// 0°, 180° and 360° (the same orbit) and its only local minima are at 90° and 270° (not the same
/// orbit: the height then leads or lags the distance), in the fixture and in the engine both (the
/// plan's reading of the paper, which G2's note left for G1 to settle); control: every angle 10°
/// off is at least 1e-3 of the largest f0 peak away.
fn circle_ratio_vs_tilt() -> f64 {
    let fin = sweep("fig2_final", 0.092, tilted_about_d(0.092));
    let summary = sweep("fig2_circle_summary", F_CIRC, tilted_across_d(F_CIRC));
    for table in [&fin.theirs, &fin.ours, &fin.own] {
        let (largest, minima) = extremes(&fin.angles, &ratios(table));
        assert_eq!(largest, [0.0, 180.0, 360.0], "where the ratio is largest");
        assert_eq!(minima, [90.0, 270.0], "where it has its minima");
    }
    // The mirror about 90°, in the fixture: θ and 180° − θ.
    let r = ratios(&fin.theirs);
    for (i, a) in fin.angles.iter().enumerate().filter(|(_, a)| **a <= 180.0) {
        let j = fin
            .angles
            .iter()
            .position(|b| (b - (180.0 - a)).abs() < 1e-9)
            .expect("the mirror angle is swept");
        assert!((r[i] - r[j]).abs() <= 1e-12 * r[i], "θ = {a}: {} against {}", r[i], r[j]);
    }
    let control = shifted("fig2_final", 0.092, tilted_about_d(0.092), 10.0);
    eprintln!(
        "circle: every angle 10° off is {control:e} of the largest f0 peak away; series {:e}, {:e}",
        fin.series, summary.series
    );
    assert!(control >= 1e-3, "the control must fail: {control:e}");
    worst_peak(&fin.ours, &fin.theirs).max(worst_peak(&summary.ours, &summary.theirs))
}

cav_validate::case! {
    test: validation_circle_ratio_vs_tilt,
    name: "oracle.circle_ratio_vs_tilt",
    subsystem: "oracle",
    slice: "S6",
    reference: Script,
    against: "the folded 2f0 and f0 peaks of a 1 kg circle (0.5 m, 3 m from the 100 m tower) at every tilt of fig2_final.py's sweep (about D, 0.092 Hz, every 5°) and fig2_circle_summary.py's (across D, 0.131 Hz, nine angles), by the rule that copies the scripts' sampling; largest difference over the largest f0 peak",
    unit: Relative,
    tolerance: 1e-8,
    measure: cav_validate::Measured::Error(circle_ratio_vs_tilt()),
}

/// G1, the line: `fig2_directions_1d.py`, a line oscillator at nine directions from vertical at
/// 0.131 Hz. Criteria, written first: points 1 and 2 of the header; the sweep retraces itself, 180°
/// the same as 0° (a line has no direction of travel) to 1e-12, in the fixture and the engine;
/// control: every angle 10° off is at least 1e-3 of the largest f0 peak away.
fn linear_direction_sweep() -> f64 {
    let dir = "fig2_directions_1d";
    let line = sweep(dir, F_CIRC, line_from_vertical(F_CIRC));
    for table in [&line.theirs, &line.ours] {
        let r = ratios(table);
        let (first, last) = (r[0], r[r.len() - 1]);
        assert!((first - last).abs() <= 1e-12 * first, "0° and 180°: {first} against {last}");
    }
    let control = shifted(dir, F_CIRC, line_from_vertical(F_CIRC), 10.0);
    eprintln!(
        "line: every angle 10° off is {control:e} of the largest f0 peak away; ratios {:?}",
        ratios(&line.theirs)
    );
    assert!(control >= 1e-3, "the control must fail: {control:e}");
    worst_peak(&line.ours, &line.theirs)
}

cav_validate::case! {
    test: validation_linear_direction_sweep,
    name: "oracle.linear_direction_sweep",
    subsystem: "oracle",
    slice: "S6",
    reference: Script,
    against: "the folded 2f0 and f0 peaks of a 1 kg line oscillator (0.5 m, 3 m from the 100 m tower, 0.131 Hz) at fig2_directions_1d.py's nine directions from vertical, by the rule that copies the scripts' sampling; largest difference over the largest f0 peak",
    unit: Relative,
    tolerance: 1e-8,
    measure: cav_validate::Measured::Error(linear_direction_sweep()),
}

/// A source's place at a time, seconds in, metres out (the tower at the origin).
type Place = Box<dyn Fn(f64) -> Vec3 + Send + Sync>;

/// `fig2_multi_directional.py`'s `traj_pendulum`: the small-amplitude spherical pendulum (length
/// `l`, semi-axes `a`, `b`) whose ellipse precesses at `Ω = (3/8)·ω₀·a·b/l²`, hanging from `l` above
/// the source's height.
fn pendulum(g: f64, l: f64, a: f64, b: f64) -> impl Fn(f64) -> Vec3 + Clone + Send + Sync + 'static {
    move |t| {
        let w0 = (g / l).sqrt();
        let omega = 0.375 * w0 * a * b / (l * l);
        let (x0, y0) = (a * (w0 * t).cos(), b * (w0 * t).sin());
        let (c, s) = ((omega * t).cos(), (omega * t).sin());
        let (x, y) = (x0 * c - y0 * s, x0 * s + y0 * c);
        Vec3::new(D + x, y, H0 + l - (l * l - x * x - y * y).sqrt())
    }
}

/// G1, the pendulum and the other panels of `fig2_multi_directional.py`: a vertical line (0.02 Hz),
/// a horizontal, a vertical and a 45° circle (0.131 Hz, tilted across D) and the precessing
/// spherical pendulum (14.5 m, so f0 ≈ 0.1309 Hz). Criteria, written first: points 1 and 2 of the
/// header for each panel's five folded harmonics (the pendulum's read by `peak_near` with the
/// script's window); control: the pendulum 10 % longer is at least 1e-3 of its f0 peak away.
/// A third criterion written first, that the pendulum's 2f0/f0 exceeds the horizontal circle's
/// (its height runs at 2f0), was refuted by the fixture and the engine alike (0.293 against
/// 0.309): the circle's distance modulation puts as much into 2f0. It was replaced by a check of
/// the scripts' own consistency (panels c and e are `fig2_circle_summary.py`'s 0° and 45° orbits,
/// and their peaks agree to 1e-14), recorded in `docs/slices/S6.md` §7.
fn pendulum_and_sphere() -> f64 {
    let dir = "fig2_multi_directional";
    let times = fixture(&format!("scripts/{dir}/t.npy"));
    let g = script_instrument().gravity;
    assert_eq!(meta_number(dir, "g"), g);
    let (l, a, b) = (meta_number(dir, "L"), meta_number(dir, "A"), meta_number(dir, "B"));
    let precession = meta_number(dir, "precession_hz");
    let f_pend = (g / l).sqrt() / TAU;
    let vertical_line = |t: f64| Vec3::new(D, 0.0, H0 + AMP * (TAU * 0.02 * t).cos());
    let across = tilted_across_d(F_CIRC);
    let panels: [(&str, f64, f64, Place); 5] = [
        ("b", 0.02, 0.0, Box::new(vertical_line)),
        ("c", F_CIRC, 0.0, Box::new(move |t| across(0.0, t))),
        (
            "d",
            F_CIRC,
            0.0,
            Box::new(move |t| {
                let phase = TAU * F_CIRC * t;
                Vec3::new(D + AMP * phase.cos(), 0.0, H0 + AMP * phase.sin())
            }),
        ),
        ("e", F_CIRC, 0.0, Box::new(move |t| across(45.0, t))),
        ("f", f_pend, precession, Box::new(pendulum(g, l, a, b))),
    ];
    let (mut worst, mut spectrum, mut series_worst, mut own_worst) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut second_over_first = Vec::new();
    for (panel, f0, split, at) in panels {
        let reference = fixture(&format!("scripts/{dir}/phase_{panel}_published.npy"));
        let theirs = fixture(&format!("scripts/{dir}/peaks_{panel}_urad.npy"));
        let at = std::sync::Arc::new(at);
        let shared = at.clone();
        let made = series(move |t| shared(t), &times, false);
        let shared = at.clone();
        let own = series(move |t| shared(t), &times, true);
        let read = peaks(&reference, f0, 5, split);
        let ours = peaks(&made, f0, 5, split);
        let own = peaks(&own, f0, 5, split);
        let off =
            |x: &[f64]| x.iter().zip(&theirs).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) / theirs[0];
        spectrum = spectrum.max(off(&read));
        worst = worst.max(off(&ours));
        own_worst = own_worst.max(off(&own));
        series_worst = series_worst.max(worst_of_peak(&made, &reference));
        second_over_first.push((panel, theirs[1] / theirs[0], ours[1] / ours[0]));
    }
    eprintln!(
        "multi-directional: spectrum {spectrum:e}; series {series_worst:e}; peaks {worst:e}; the engine's own model's peaks {own_worst:e}; 2f0/f0 {second_over_first:?}"
    );
    assert!(spectrum <= 4e-15, "the spectrum is {spectrum:e} of the f0 peak");
    assert!(series_worst <= 1e-9, "a series is {series_worst:e} of its peak from the fixture");
    // The scripts' own consistency: panels c and e are fig2_circle_summary.py's orbits at 0° and
    // 45° (the same trajectory function, cadence and shots), so the two fixtures' peaks agree.
    let summary = rows("scripts/fig2_circle_summary/peaks_urad.npy");
    let angles = fixture("scripts/fig2_circle_summary/angle_deg.npy");
    for (panel, angle) in [("c", 0.0), ("e", 45.0)] {
        let i = angles.iter().position(|a| *a == angle).expect("the angle is swept");
        let theirs = fixture(&format!("scripts/{dir}/peaks_{panel}_urad.npy"));
        for k in 0..2 {
            let off = (theirs[k] - summary[i][k]).abs() / summary[i][0];
            assert!(off <= 1e-14, "panel {panel} against the summary's {angle}°: {off:e}");
        }
    }
    // Control: a pendulum 10 % longer is another pendulum.
    let longer = series(pendulum(g, 1.1 * l, a, b), &times, false);
    let theirs = fixture(&format!("scripts/{dir}/peaks_f_urad.npy"));
    let read = peaks(&longer, f_pend, 5, precession);
    let control = read.iter().zip(&theirs).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) / theirs[0];
    eprintln!("pendulum 10 % longer: {control:e} of its f0 peak away");
    assert!(control >= 1e-3, "the control must fail: {control:e}");
    worst
}

cav_validate::case! {
    test: validation_pendulum_and_sphere,
    name: "oracle.pendulum_and_sphere",
    subsystem: "oracle",
    slice: "S6",
    reference: Script,
    against: "the first five folded harmonics of fig2_multi_directional.py's panels b to f (a vertical line, a horizontal, a vertical and a 45° circle, and the precessing spherical pendulum of 14.5 m) on the 100 m tower, by the rule that copies the scripts' sampling; largest difference over each panel's f0 peak",
    unit: Relative,
    tolerance: 1e-8,
    measure: cav_validate::Measured::Error(pendulum_and_sphere()),
}
