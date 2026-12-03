//! TASK-S11-11: the signal's channels and the ULDM tone (`docs/slices/S11.md` §2, rows N6 and N7).
//! Every test has a control arm that fails when the property is broken; each criterion is written
//! in its doc comment before anything was measured.

use cav_core::spectrum::{fit_tone, lomb_scargle};
use cav_core::time::Time;
use cav_sim::channels::Part;
use cav_sim::read::{self, Signal};
use cav_sim::{BodySpec, Injection, SceneSpec, SourceChannel, TowerSpec, Towers, dev};

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A tone for the tests: 3 mrad at 0.0137 Hz (not a harmonic of anything the scenes do), phase 0.3 turns.
fn tone(towers: Towers) -> Injection {
    Injection::Tone { amplitude: 3.0e-3, frequency: 0.0137, phase: 0.3, towers }
}

/// Library scenes whose read takes seconds in a debug build, or has a world: left to the slow tier.
const SLOW: [&str; 1] = ["scaffold"];

fn short(name: &str) -> SceneSpec {
    let mut scene = cav_sim::load(name).unwrap();
    scene.duration = scene.duration.min(3.0);
    scene
}

/// A deterministic stand-in for noise (S11-08 is not in yet): one number per shot, of both signs.
fn stand_in_noise(signal: &Signal) -> Vec<f64> {
    (0..signal.gradiometer.len())
        .map(|i| {
            let x = (i as f64 + 1.0) * 0.618_033_988_749_894_8;
            1.0e-4 * (x - x.floor() - 0.5)
        })
        .collect()
}

/// Criterion, written first (N6): for every library scene without a world (and not `SLOW`), with a
/// tone on the towers named, every second body declared `Ambient` and a stand-in noise added:
/// 1. `gradiometer` = `((targets + ambient) + uldm) + noise`, formed here by the written-out
///    expression, bit for bit at every shot of every tower;
/// 2. `targets` is, bit for bit, the signal of the scene with its ambient bodies taken out and
///    `ambient` the signal of the ambient bodies alone (each source in the channel it declares);
/// 3. `uldm` is the tone's own formula at each taken shot and zero at every other, and on a tower
///    not named;
/// 4. `lower` and `upper` are untouched by the channels (the tone is on ΔΦ alone).
///
/// Control: the same scene with its ambient bodies declared `Target` has a different `targets`
/// and an all-zero `ambient`, for every scene that has an ambient body: a declared channel moves
/// the signal between channels.
#[test]
fn channels_sum_to_the_phase() {
    let (mut checked, mut with_ambient) = (0, 0);
    for entry in cav_sim::LIBRARY {
        let mut scene = short(entry.name);
        if scene.world.is_some() || SLOW.contains(&entry.name) {
            continue;
        }
        let towers = scene.array.towers.len();
        scene.injections = vec![tone(if towers > 2 { Towers::List(vec![0, 2]) } else { Towers::All })];
        let plain = scene.clone();
        for (n, body) in scene.bodies.iter_mut().enumerate() {
            if n % 2 == 1 {
                body.channel = SourceChannel::Ambient;
            }
        }
        assert_eq!(scene.validate(), Ok(()), "{}", entry.name);
        let mut signal = read::signal(&scene).unwrap();
        let noise = stand_in_noise(&signal);
        signal.add_noise(&noise);

        // 1. The sum, written out.
        for at in 0..signal.gradiometer.len() {
            let sum = ((signal.part(Part::Targets)[at] + signal.part(Part::Ambient)[at])
                + signal.part(Part::Uldm)[at])
                + signal.part(Part::Noise)[at];
            assert_eq!(signal.gradiometer[at].to_bits(), sum.to_bits(), "{}: shot {at}", entry.name);
        }
        // 2. Each source in its channel.
        let mut targets_only = scene.clone();
        targets_only.bodies.retain(|b| b.channel == SourceChannel::Target);
        targets_only.injections.clear();
        let mut ambient_only = scene.clone();
        ambient_only.floor = None;
        ambient_only.bodies.retain(|b| b.channel == SourceChannel::Ambient);
        ambient_only.injections.clear();
        let [t, a] = [&targets_only, &ambient_only].map(|s| read::signal(s).unwrap());
        assert_eq!(
            bits(&signal.part(Part::Targets)),
            bits(&t.gradiometer),
            "{}: the targets channel",
            entry.name
        );
        if ambient_only.bodies.is_empty() {
            assert!(
                signal.part(Part::Ambient).iter().all(|v| *v == 0.0),
                "{}: no ambient body, no ambient",
                entry.name
            );
        } else {
            assert_eq!(
                bits(&signal.part(Part::Ambient)),
                bits(&a.gradiometer),
                "{}: the ambient channel",
                entry.name
            );
            with_ambient += 1;
            // Control: declared a target, the same body is in another channel.
            let mut declared = plain.clone();
            declared.injections.clear();
            let moved = read::signal(&declared).unwrap();
            assert!(moved.part(Part::Ambient).iter().all(|v| *v == 0.0), "{}", entry.name);
            assert_ne!(
                bits(&moved.part(Part::Targets)),
                bits(&signal.part(Part::Targets)),
                "{}: declaring the bodies ambient must move them out of `targets`",
                entry.name
            );
        }
        // 3. The tone, at each taken shot of each tower named.
        for tower in 0..towers {
            for k in 0..signal.count(tower) {
                let at = signal.starts[tower] + k;
                let expected = if signal.valid[at] {
                    scene.injections[0].phase(tower, signal.readout(tower, k))
                } else {
                    0.0
                };
                assert_eq!(
                    signal.part(Part::Uldm)[at].to_bits(),
                    expected.to_bits(),
                    "{} tower {tower} shot {k}",
                    entry.name
                );
                if towers > 2 && tower == 1 {
                    assert_eq!(signal.part(Part::Uldm)[at], 0.0, "{}: tower 2 is not named", entry.name);
                }
            }
        }
        // 4. The interferometers' own phases are matter alone.
        let matter = read::signal(&{
            let mut s = scene.clone();
            s.injections.clear();
            s
        })
        .unwrap();
        assert_eq!(bits(&signal.lower), bits(&matter.lower), "{}", entry.name);
        assert_eq!(bits(&signal.upper), bits(&matter.upper), "{}", entry.name);
        checked += 1;
    }
    assert!(checked >= 24, "{checked} scenes");
    assert!(with_ambient >= 8, "{with_ambient} scenes with an ambient body");
}

/// The old way of summing, written out here: every source's contribution added in the order of
/// `sources`, from zero, into one running sum.
fn the_old_sum(spec: &SceneSpec) -> Vec<f64> {
    let shots = read::shots(spec).unwrap();
    let mut sum = vec![0.0; shots.total()];
    for source in read::sources(spec) {
        let part = read::contribution(spec, source, &shots, &|| false).unwrap();
        sum.iter_mut().zip(&part.gradiometer).for_each(|(s, p)| *s += p);
    }
    sum
}

/// Criterion, written first (V1's form: the gravity read unchanged): every library scene without a
/// world, with no tone, no noise and no body declared ambient, reads its gradiometer with the very
/// bits the old running sum gives, and its `targets` channel is that sum while `ambient`, `uldm`
/// and `noise` are zero; the scene's text has neither `channel` nor `injections`. Control: the same
/// scene with one body ambient, or one more source the other way, is not that sum for some scene
/// that has two bodies and a floor (the order of rounding is the point), so the check can fail.
#[test]
fn scenes_with_no_tone_or_ambient_keep_their_bits() {
    let mut checked = 0;
    let mut reordered_differs = false;
    for entry in cav_sim::LIBRARY {
        let scene = short(entry.name);
        if scene.world.is_some() || SLOW.contains(&entry.name) {
            continue;
        }
        let text = scene.to_ron();
        assert!(!text.contains("channel:") && !text.contains("injections:"), "{}", entry.name);
        let signal = read::signal(&scene).unwrap();
        let old = the_old_sum(&scene);
        assert_eq!(bits(&signal.gradiometer), bits(&old), "{}", entry.name);
        assert_eq!(bits(&signal.part(Part::Targets)), bits(&old), "{}", entry.name);
        for part in [&signal.part(Part::Ambient), &signal.part(Part::Uldm), &signal.part(Part::Noise)] {
            assert!(part.iter().all(|v| v.to_bits() == 0), "{}", entry.name);
        }
        // Control: one body ambient reorders the rounding; the old sum is no longer the signal for
        // some scene.
        if scene.bodies.len() >= 2 {
            let mut declared = scene.clone();
            declared.bodies[0].channel = SourceChannel::Ambient;
            let moved = read::signal(&declared).unwrap();
            reordered_differs |= bits(&moved.gradiometer) != bits(&old);
            assert_ne!(
                bits(&moved.part(Part::Targets)),
                bits(&old),
                "{}: the ambient body left the targets",
                entry.name
            );
        }
        checked += 1;
    }
    assert!(checked >= 24, "{checked} scenes");
    assert!(reordered_differs, "declaring a body ambient must change some scene's bits (the control)");
}

/// A scene of one tower, no matter, a uniform 2 s cycle over `shots` shots and the given tone.
fn tone_scene(shots: usize, injection: Injection) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.array.instrument.cycle = 2.0;
    scene.duration = 2.0 * shots as f64;
    scene.injections = vec![injection];
    assert_eq!(scene.validate(), Ok(()));
    scene
}

/// The amplitude of the least-squares line at `frequency` (hertz), radians.
fn line(times: &[f64], values: &[f64], frequency: f64) -> f64 {
    let (a, b) = fit_tone(times, values, frequency);
    a.hypot(b)
}

/// Criterion, written first (N7, the spectral half): a tone of 2 mrad at 100/4096 Hz on 2048 uniform
/// shots (a whole number of periods, so the lines are orthogonal) read through the engine's own
/// path has one Lomb–Scargle line: at every other bin of the grid `k/4096 Hz`, `k = 1…1023`, the
/// amplitude (the square root of the power ratio) is at most 1e-9 of the line's; and the
/// least-squares amplitude at each of the harmonics 2f₀ … 8f₀ (all below Nyquist) is at most 1e-9 of
/// the fundamental's; the line's own amplitude is the tone's within 1e-12 relative.
///
/// Control: the same series squared (`v²/amplitude`, which is `amplitude·sin²`, with a second harmonic
/// of half the tone's amplitude) has a harmonic above 1e-9, so the detector can see a comb when
/// there is one.
#[test]
fn uldm_has_no_comb() {
    let (f0, amplitude) = (100.0 / 4096.0, 2.0e-3);
    let scene =
        tone_scene(2048, Injection::Tone { amplitude, frequency: f0, phase: 0.125, towers: Towers::All });
    let signal = read::signal(&scene).unwrap();
    let times: Vec<f64> = signal.readouts(0).iter().map(|t| t.seconds()).collect();
    let values = signal.channel(0, cav_core::forward::Channel::Gradiometer).to_vec();
    assert_eq!(values.len(), 2048);
    assert!(bits(&values) == bits(&signal.part(Part::Uldm)), "the tone is the whole signal of a void");

    let fundamental = line(&times, &values, f0);
    assert!(
        (fundamental / amplitude - 1.0).abs() < 1e-12,
        "the line is the tone: {fundamental} against {amplitude}"
    );

    let bins: Vec<f64> = (1..1024).map(|k| f64::from(k) / 4096.0).collect();
    let power = lomb_scargle(&times, &values, &bins);
    let peak = power.iter().copied().fold(0.0, f64::max);
    assert_eq!(power.iter().position(|p| *p == peak), Some(99), "the line is bin 100");
    for (k, p) in power.iter().enumerate() {
        if k != 99 {
            assert!((p / peak).sqrt() <= 1e-9, "bin {}: amplitude ratio {:e}", k + 1, (p / peak).sqrt());
        }
    }
    for n in 2..=8 {
        let ratio = line(&times, &values, f64::from(n) * f0) / fundamental;
        assert!(ratio <= 1e-9, "harmonic {n}: {ratio:e}");
    }

    // Control: a nonlinearity makes a comb, and the detector sees it.
    let squared: Vec<f64> = values.iter().map(|v| v * v / amplitude).collect();
    let second = line(&times, &squared, 2.0 * f0) / fundamental;
    assert!(second > 0.4 && second < 0.6, "a squared tone has a second harmonic of half the tone: {second}");
    assert!(second > 1e-9, "the detector sees a comb when there is one");
}

/// The exact phase of a tone: `amplitude · sin(2π(f·t + phase))` with `f`, `t` and `phase` taken
/// as the exact rationals they are (every f64 is one), whole turns dropped in integer arithmetic.
/// `t` is `whole + eighths/8` seconds, a dyadic rational, so `f·t` is an integer times a power of
/// two. Only the final conversion of the fraction rounds (1e-16 turns).
fn exact_tone(amplitude: f64, f: f64, whole: u64, eighths: u64, phase_sixteenths: i64) -> f64 {
    // f = m 2^e exactly.
    let bits = f.to_bits();
    let (biased, fraction) = (((bits >> 52) & 0x7ff) as i64, bits & ((1 << 52) - 1));
    let (m, e) = (u128::from(fraction | (1 << 52)), biased - 1075);
    let t_eighths = u128::from(whole) * 8 + u128::from(eighths);
    // f·t = m · t_eighths · 2^(e − 3) turns; e − 3 < 0 for the frequencies used.
    let shift = u32::try_from(3 - e).expect("a frequency below 1e6 Hz with 53 bits");
    assert!(shift < 120);
    let numerator = m * t_eighths;
    let one = 1u128 << shift;
    // The phase in turns is `phase_sixteenths / 16`: scaled to the same denominator.
    let phase = (phase_sixteenths.rem_euclid(16) as u128) * (one / 16);
    let fractional = (numerator % one + phase) % one;
    let turns = fractional as f64 / one as f64;
    amplitude * (std::f64::consts::TAU * turns).sin()
}

/// Criterion, written first (N7, the exact half): at `t` = 1e9 s (thirty-one years) and at eight
/// other instants from 1e6 s to 4e9 s, each a whole number of seconds and an eighth, the tone of
/// 0.5 rad at 0.0137 Hz (and at 1 Hz, and at 1/3 Hz as an f64) with phase 0.25 turns is within
/// 1e-12 rad of [`exact_tone`]'s exact-rational form; the same instant carried as one `Time` and as
/// a different `(span, offset)` of the same instant gives the same bits.
///
/// Control: the tone formed through `f64` seconds (`sin(2π f t + 2π phase)` with `t` a double of
/// seconds) misses by more than 1e-12 rad at 1e9 s, at all of those frequencies that have more
/// than a few bits.
#[test]
fn a_tone_at_a_billion_seconds_is_its_closed_form() {
    let times: [(u64, u64); 9] = [
        (1_000_000_000, 0),
        (1_000_000_000, 3),
        (1_000_000, 5),
        (86_400_000, 1),
        (315_576_000, 7),
        (999_999_999, 4),
        (2_000_000_000, 2),
        (3_999_999_999, 6),
        (1_234_567_891, 1),
    ];
    let mut naive_misses = 0;
    for f in [0.0137, 1.0, 1.0 / 3.0] {
        let tone = Injection::Tone { amplitude: 0.5, frequency: f, phase: 0.25, towers: Towers::All };
        for (whole, eighths) in times {
            // The instant as a Time: whole spans and an exact offset.
            let seconds = whole as f64 + eighths as f64 / 8.0;
            let span = (whole / 1_048_576) as i64;
            let offset = (whole % 1_048_576) as f64 + eighths as f64 / 8.0;
            let time = Time::new(span, offset);
            let got = tone.phase(0, time);
            let want = exact_tone(0.5, f, whole, eighths, 4);
            assert!((got - want).abs() <= 1e-12, "f = {f}, t = {whole} + {eighths}/8: {got} against {want}");
            // The same instant, written with another span.
            let other = Time::new(span - 1, offset + 1_048_576.0);
            assert_eq!(tone.phase(0, other).to_bits(), got.to_bits(), "one instant, one tone");
            // The control: a double of seconds in the angle.
            let naive = 0.5 * (std::f64::consts::TAU * f * seconds + std::f64::consts::TAU * 0.25).sin();
            if (naive - want).abs() > 1e-12 {
                naive_misses += 1;
            }
        }
    }
    // At 1 Hz the product is exact in a double, so the naive form loses little; at the other two
    // frequencies it loses its digits at every instant of more than 1e6 s.
    // The bar (12 of 27) was written before measuring; measured: 23 of 27 (on Linux, x86-64): the
    // four that agree are 1 Hz at instants whose product is exact in a double.
    assert!(naive_misses >= 12, "the f64-seconds control missed only {naive_misses} of 27");
}

/// Criterion, written first: `Injection::validate` refuses what it should, naming the field, and a
/// scene's file carries `injections` and `channel` only when they are not the default; a scene
/// that carries them round-trips through RON and JSON as itself. Control: a refusal that is not
/// reached (a valid tone) says nothing.
#[test]
fn injections_and_channels_are_validated_and_round_trip() {
    let mut scene = tone_scene(8, tone(Towers::All));
    scene.bodies.push(BodySpec::point("b", 2.0, [1.0, 0.0, 0.0]));
    scene.bodies[0].channel = SourceChannel::Ambient;
    assert_eq!(scene.validate(), Ok(()));
    let text = scene.to_ron();
    assert!(text.contains("injections:") && text.contains("channel: Ambient"));
    assert_eq!(cav_sim::SceneSpec::from_ron(&text).unwrap(), scene);
    let json = serde_json::to_string(&scene).unwrap();
    assert_eq!(serde_json::from_str::<SceneSpec>(&json).unwrap(), scene);
    let bad = |injection: Injection| {
        let mut s = scene.clone();
        s.injections = vec![injection];
        s.validate().unwrap_err().to_string()
    };
    let tone_with = |amplitude: f64, frequency: f64, phase: f64, towers: Towers| Injection::Tone {
        amplitude,
        frequency,
        phase,
        towers,
    };
    assert!(bad(tone_with(-1.0, 1.0, 0.0, Towers::All)).contains("injections[0].amplitude"));
    assert!(bad(tone_with(f64::NAN, 1.0, 0.0, Towers::All)).contains("amplitude"));
    assert!(bad(tone_with(1.0, 0.0, 0.0, Towers::All)).contains("injections[0].frequency"));
    assert!(bad(tone_with(1.0, 1.0e7, 0.0, Towers::All)).contains("frequency"));
    assert!(bad(tone_with(1.0, 1.0, 1.0e4, Towers::All)).contains("injections[0].phase"));
    assert!(bad(tone_with(1.0, 1.0, 0.0, Towers::List(vec![5]))).contains("tower 5 is not in an array of 1"));
    assert!(bad(tone_with(1.0, 1.0, 0.0, Towers::List(vec![0, 0]))).contains("listed twice"));
    let many = vec![tone(Towers::All); 65];
    let mut s = scene.clone();
    s.injections = many;
    assert!(s.validate().unwrap_err().to_string().contains("injections: 65"));
    // A scene with neither writes neither.
    let plain = SceneSpec::room().to_ron();
    assert!(!plain.contains("injections:") && !plain.contains("channel:"));
}

/// Criterion, written first (N6 and V1 for the scenes with a world, which the quick tests above
/// leave out, with `scaffold`, for their time): at two seconds, every library scene that has a world
/// or is `SLOW` (a) with no tone and no ambient body reads its gradiometer with the old running
/// sum's bits and its `targets` channel is that sum; (b) with a tone, every second body ambient and
/// a stand-in noise, has `gradiometer` equal to the written-out `((targets + ambient) + uldm) +
/// noise` at every shot and `targets` equal to the read of the scene without its ambient bodies.
/// Control: a mutated sum order (`targets + (ambient + uldm)`) differs somewhere over the scenes
/// that have an ambient body.
#[test]
fn slow_scenes_with_a_world_keep_their_bits_and_sum_their_channels() {
    let (mut checked, mut reordered) = (0, false);
    for entry in cav_sim::LIBRARY {
        let mut scene = cav_sim::load(entry.name).unwrap();
        if scene.world.is_none() && !SLOW.contains(&entry.name) {
            continue;
        }
        scene.duration = 2.0;
        let signal = read::signal(&scene).unwrap();
        let old = the_old_sum(&scene);
        assert_eq!(bits(&signal.gradiometer), bits(&old), "{}", entry.name);
        assert_eq!(bits(&signal.part(Part::Targets)), bits(&old), "{}", entry.name);

        scene.injections = vec![tone(Towers::All)];
        // An ambient body of its own, so that every scene has something in `ambient`.
        let mut extra = BodySpec::point("extra", 40.0, [2.0, 1.0, 1.5]);
        extra.channel = SourceChannel::Ambient;
        scene.bodies.push(extra);
        let mut signal = read::signal(&scene).unwrap();
        let noise = stand_in_noise(&signal);
        signal.add_noise(&noise);
        let mut targets_only = scene.clone();
        targets_only.bodies.retain(|b| b.channel == SourceChannel::Target);
        targets_only.injections.clear();
        assert_eq!(
            bits(&signal.part(Part::Targets)),
            bits(&read::signal(&targets_only).unwrap().gradiometer),
            "{}",
            entry.name
        );
        for at in 0..signal.gradiometer.len() {
            let sum = ((signal.part(Part::Targets)[at] + signal.part(Part::Ambient)[at])
                + signal.part(Part::Uldm)[at])
                + signal.part(Part::Noise)[at];
            assert_eq!(signal.gradiometer[at].to_bits(), sum.to_bits(), "{}: shot {at}", entry.name);
            let other = signal.part(Part::Targets)[at]
                + (signal.part(Part::Ambient)[at] + signal.part(Part::Uldm)[at])
                + signal.part(Part::Noise)[at];
            reordered |= other.to_bits() != signal.gradiometer[at].to_bits();
        }
        checked += 1;
    }
    assert!(checked >= 5, "{checked} scenes with a world");
    assert!(reordered, "the control: another order of summing is another number somewhere");
}
