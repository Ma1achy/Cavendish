//! The unit, the pre-exposure, the cap and the night tone against the criteria U1 to M1 of
//! `docs/slices/S21/TASK-S21-27-report.md` §1, each with its control arm (a broken variant that
//! must fail the same property). The criteria and their numbers were written before the module;
//! nothing here moves one to pass.

use super::chain::{f16_from_bits, f16_round, final_pass, neutral_curve, srgb_encode, store, to_code};
use super::*;
use crate::sky::{JulianDate, Site, SkyClock};

const P: Photometry = Photometry::DEFAULT;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// A sky state from the Sun's altitude in degrees (the Moon down).
fn sun_at(altitude_deg: f64) -> SkyLight {
    SkyLight { sun_sin_altitude: altitude_deg.to_radians().sin(), ..SkyLight::MOONLESS_NIGHT }
}

// ---------------------------------------------------------------- U1, U2

/// U1. The unit is defined in lux; a Lambertian white lit by `E` has radiance `E/π`.
#[test]
fn u1_the_unit_white_is_defined_in_lux() {
    assert_eq!(P.unit_white_lux, 1.0e5);
    assert_eq!(P.from_lux(1.0e5), 1.0, "the sun at normal incidence is exactly one unit white");
    let cd = P.unit_white_cd_m2();
    assert!(rel(cd, 1.0e5 / std::f64::consts::PI) < 1e-15);
    assert!(rel(P.from_cd_m2(cd), 1.0) < 1e-12 && rel(P.to_cd_m2(P.from_cd_m2(123.4)), 123.4) < 1e-12);
    // A unit of 2e5 lx halves every ratio exactly.
    let two = Photometry::new(2.0e5, 1.0e5).unwrap();
    for lux in [0.26, 1.0, 3.4e3, 1.0e5] {
        assert_eq!(two.from_lux(lux), P.from_lux(lux) / 2.0);
    }
    // Control: reading lux as cd/m² (no 1/π) is out by π.
    let wrong = 1.0e5 / P.unit_white_lux;
    assert!(P.from_cd_m2(1.0e5) / wrong > 3.0, "lux read as cd/m² must differ by 3.14x");
    // The two illuminances are validated.
    assert_eq!(Photometry::new(0.0, 1.0), Err(ExposureError::NotPositive("unit_white_lux", 0.0)));
    assert!(Photometry::new(1.0, f64::NAN).is_err() && Photometry::new(-1.0, 1.0).is_err());
}

/// U2. The ladder of the note's `m4_ladder.out`, from this module's functions.
#[test]
fn u2_the_ladder_is_the_notes() {
    // The mean diameter gives the note's routes' mean (4.57e4 and 4.62e4); the ends of the
    // diameter range give the note's own solid angles 6.645e-5 and 7.106e-5 sr (4.73e4 and 4.42e4).
    let mean = P.disc_radiance(disc_solid_angle(0.536));
    assert!((4.55e4..4.65e4).contains(&mean), "sun disc at 0.536 deg: {mean}");
    for diameter in [0.527, 0.545] {
        let l = P.disc_radiance(disc_solid_angle(diameter));
        assert!((4.40e4..4.75e4).contains(&l), "sun disc at {diameter} deg: {l}");
    }
    assert!(rel(disc_solid_angle(0.527), 6.645e-5) < 1e-3 && rel(disc_solid_angle(0.545), 7.106e-5) < 1e-3);
    assert!(rel(P.from_lux(FULL_MOON_LUX), 2.60e-6) < 0.005);
    assert!(rel(P.from_lux(MOONLESS_NIGHT_LUX), 1.0e-8) < 0.005);
    let span = (P.from_lux(P.unit_white_lux) / P.from_lux(FULL_MOON_LUX)).log2();
    assert!((span - 18.6).abs() < 0.05, "a sunlit street to a moonlit one: {span} stops");
    // Control: a diameter 10 % larger moves the disc by more than 5 %.
    let l0 = P.disc_radiance(disc_solid_angle(0.536));
    let l1 = P.disc_radiance(disc_solid_angle(0.536 * 1.1));
    assert!(rel(l1, l0) > 0.05, "{}", rel(l1, l0));
}

// ---------------------------------------------------------------- F1, F2

/// A truncating conversion to binary16 (the control): drops the bits the rounding would look at.
fn f16_truncate(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & !0x1fff)
}

/// F1. `f16_round` is IEEE binary16 round-to-nearest-even.
#[test]
fn f1_f16_round_is_ieee_binary16() {
    // Every pattern survives widening and rounding back.
    for bits in 0..=u16::MAX {
        let v = f16_from_bits(bits);
        if v.is_nan() {
            assert!(f16_round(v).is_nan(), "{bits:#06x}");
        } else {
            assert_eq!(f16_round(v).to_bits(), v.to_bits(), "{bits:#06x}");
        }
    }
    // The midpoint of every adjacent positive pair goes to the even pattern; one f32 ulp above to
    // the upper, one below to the lower.
    let mut truncated_wrong = 0u32;
    let mut midpoints = 0u32;
    for n in 0..0x7bffu16 {
        let (a, b) = (f16_from_bits(n), f16_from_bits(n + 1));
        let mid = (a + b) / 2.0;
        assert_eq!(f32::midpoint(a, b), mid);
        let even = if n % 2 == 0 { a } else { b };
        assert_eq!(f16_round(mid), even, "midpoint of {n:#06x}");
        assert_eq!(f16_round(f32::from_bits(mid.to_bits() + 1)), b, "above {n:#06x}");
        assert_eq!(f16_round(f32::from_bits(mid.to_bits() - 1)), a, "below {n:#06x}");
        assert_eq!(f16_round(-mid), -even, "the sign is kept");
        if n >= 0x0400 {
            midpoints += 1;
            if f16_truncate(mid) != even {
                truncated_wrong += 1;
            }
        }
    }
    // The top of the range: 65 520 is the midpoint to infinity and rounds to it.
    assert_eq!(f16_round(65_519.99), 65_504.0);
    assert_eq!(f16_round(65_520.0), f32::INFINITY);
    assert_eq!(f16_round(f32::MAX), f32::INFINITY);
    assert_eq!(f16_round(-1.0e6), f32::NEG_INFINITY);
    // Below the smallest subnormal's half is 0.
    assert_eq!(f16_round(2.9e-8), 0.0);
    assert_eq!(f16_round(1.0e-30), 0.0);
    assert_eq!(f16_round(-1.0e-9).to_bits(), (-0.0f32).to_bits());
    assert!(f16_round(f32::NAN).is_nan());
    // Control: a truncating conversion fails about half the midpoints.
    assert!(f64::from(truncated_wrong) > 0.4 * f64::from(midpoints), "{truncated_wrong} of {midpoints}");
}

/// F2. The format's limits the note quotes.
#[test]
fn f2_the_formats_limits() {
    assert_eq!(f16_from_bits(0x7bff), F16_MAX);
    assert_eq!(f16_from_bits(0x0400), F16_SMALLEST_NORMAL);
    assert_eq!(f16_from_bits(0x0001), F16_SMALLEST_SUBNORMAL);
    let moonlit = P.from_lux(FULL_MOON_LUX) as f32;
    let step = F16_SMALLEST_SUBNORMAL / moonlit;
    assert!((0.0229..0.0231).contains(&step), "the moonlit white's relative step {step}");
    assert!(moonlit < F16_SMALLEST_NORMAL, "the moonlit white is a subnormal");
    assert_eq!(f16_round(P.from_lux(MOONLESS_NIGHT_LUX) as f32), 0.0, "the moonless sky stores as 0");
    assert!(rel(f64::from(f16_round(5.4e4)), 5.4e4) < 5e-4);
    assert_eq!(f16_round(1.08e5), f32::INFINITY);
}

// ---------------------------------------------------------------- E1 to E5

/// The 8-bit codes of a 256-pixel grey sky ramp (a quarter of `level` up to `level`), pre-exposed
/// by `pre` and stored in `f16`, with a lamp of 40 unit whites over a quarter of the frame if
/// asked. `metered` replaces the sky-state exposure with the frame's own (the broken variant).
fn sky_bytes(light: SkyLight, level: f32, lamp: bool, metered: bool) -> Vec<[u8; 3]> {
    let ramp: Vec<f32> = (0..256).map(|i| level * (0.25 + 0.75 * i as f32 / 255.0)).collect();
    let lamps = if lamp { vec![40.0f32; 64] } else { vec![] };
    let pre = if metered {
        let all: Vec<f32> = ramp.iter().copied().chain(lamps.iter().copied()).collect();
        let mean = all.iter().sum::<f32>() / all.len() as f32;
        PreExposure { ev: f64::from((0.5 / mean).log2()) }
    } else {
        PreExposure::of(light, P)
    };
    ramp.iter().map(|&v| final_pass(store(pre.apply([v, v, v])), 1.0)).collect()
}

/// E1. Pre-exposure is a pure function of the sky state.
#[test]
fn e1_pre_exposure_is_a_pure_function_of_the_sky_state() {
    let clock = SkyClock::new(Site::BEECROFT, JulianDate::from_utc(2026, 10, 14, 19, 30, 0.0));
    let a = PreExposure::of(SkyLight::of(&clock.state()), P);
    let b = PreExposure::of(SkyLight::of(&clock.state()), P);
    assert_eq!(a.ev.to_bits(), b.ev.to_bits());
    assert_eq!(a.scale().to_bits(), b.scale().to_bits());
    // The same instant from a differently split clock.
    let split = JulianDate::from_utc(2026, 10, 13, 19, 30, 0.0).plus_seconds(86_400.0);
    let c = PreExposure::of(SkyLight::of(&SkyClock::new(Site::BEECROFT, split).state()), P);
    assert_eq!(a.ev.to_bits(), c.ev.to_bits());
    // The sky's bytes do not depend on a lamp in the frame; a pixel-metered exposure's do.
    let level = 2.6e-6;
    let night = SkyLight::FULL_MOON_NIGHT;
    assert_eq!(sky_bytes(night, level, false, false), sky_bytes(night, level, true, false));
    let (without, with) = (sky_bytes(night, level, false, true), sky_bytes(night, level, true, true));
    let worst = without.iter().zip(&with).map(|(x, y)| x[1].abs_diff(y[1])).max().unwrap();
    assert!(worst > 8, "a metered exposure moved the sky by {worst} codes");
}

/// E2. The meaning of the number.
#[test]
fn e2_the_key_and_the_ends() {
    // Every sun of 30 degrees or more: no pre-exposure, the day is the EV 0 look.
    for i in 0..=600 {
        let h = 30.0 + 60.0 * f64::from(i) / 600.0;
        assert_eq!(PreExposure::of(sun_at(h), P).ev, 0.0, "sun at {h} deg");
    }
    // Between there and the floor the reference white is the key, exactly.
    for i in 0..=2000 {
        let h = 29.9 - 59.9 * f64::from(i) / 2000.0;
        let light = sun_at(h);
        let pre = PreExposure::of(light, P);
        if pre.ev > 0.0 && pre.ev < PRE_EXPOSURE_MAX_EV {
            assert!(
                (pre.reference_white(light, P) - 0.5).abs() < 1e-9,
                "sun at {h}: {}",
                pre.reference_white(light, P)
            );
        }
    }
    // The bright end's reference white is between 0.5 and 1.09.
    let noon = PreExposure::of(SkyLight::NOON, P);
    assert_eq!(noon.ev, 0.0);
    let w = noon.reference_white(SkyLight::NOON, P);
    assert!((0.5..1.09).contains(&w), "{w}");
    // The ends.
    let moon = PreExposure::of(SkyLight::FULL_MOON_NIGHT, P).ev;
    println!("E2: full Moon e_p {moon:.3}, moonless {:.3}", PreExposure::of(SkyLight::MOONLESS_NIGHT, P).ev);
    assert!((17.5..17.6).contains(&moon), "{moon}");
    let dark = PreExposure::of(SkyLight::MOONLESS_NIGHT, P).ev;
    assert!((25.5..25.7).contains(&dark), "{dark}");
    // The range.
    for i in 0..=400 {
        let z = -1.0 + 2.0 * f64::from(i) / 400.0;
        for m in [-1.0, 0.0, 0.7] {
            for phase in [0.0, 90.0, 180.0] {
                let ev = PreExposure::of(
                    SkyLight { sun_sin_altitude: z, moon_sin_altitude: m, moon_phase_angle_deg: phase },
                    P,
                )
                .ev;
                assert!((0.0..=PRE_EXPOSURE_MAX_EV).contains(&ev) && ev.is_finite());
            }
        }
    }
    // The Moon's phase law: a quarter is about a tenth of a full Moon, a new Moon almost nothing.
    let quarter = SkyLight { moon_phase_angle_deg: 90.0, ..SkyLight::FULL_MOON_NIGHT }.moon_phase_law();
    println!("E2: quarter Moon / full Moon {quarter:.4}");
    assert!((0.07..0.12).contains(&quarter), "{quarter}");
    assert!(SkyLight::MOONLESS_NIGHT.moon_phase_law() < 1e-3);
    // Control: a constant exposure leaves the moonlit white at 2.6e-6, 13.7 stops under the key.
    let constant = PreExposure::IDENTITY.reference_white(SkyLight::FULL_MOON_NIGHT, P);
    assert!((0.5f64 / constant).log2() > 13.0, "{constant}");
}

/// The stops of the pre-exposure over one UTC day by minutes at the default site.
fn day_of_pre_exposure(month: u32, day: u32) -> Vec<f64> {
    let start = JulianDate::from_utc(2026, month, day, 0, 0, 0.0);
    (0..=1440)
        .map(|m| {
            let clock = SkyClock::new(Site::BEECROFT, start.plus_seconds(60.0 * f64::from(m)));
            PreExposure::of(SkyLight::of(&clock.state()), P).ev
        })
        .collect()
}

/// E3. No pop at the horizon, over a year of days.
#[test]
fn e3_the_pre_exposure_is_continuous() {
    let mut worst = 0.0f64;
    for month in 1..=12 {
        for day in [6, 21] {
            let evs = day_of_pre_exposure(month, day);
            worst = evs.windows(2).map(|w| (w[1] - w[0]).abs()).fold(worst, f64::max);
        }
    }
    println!("E3: the largest step of the pre-exposure in a minute over 24 days is {worst:.4} EV");
    assert!(worst <= 0.35, "the largest step in a minute is {worst} EV");
    // Control: a hard switch between the day's terms and the night's jumps at the horizon.
    let hard = |z: f64, moon_z: f64| {
        let light = SkyLight { sun_sin_altitude: z, moon_sin_altitude: moon_z, moon_phase_angle_deg: 0.0 };
        let e = if z > 0.0 {
            light.sun_lux(P) + light.twilight_lux()
        } else {
            light.moon_lux() + MOONLESS_NIGHT_LUX
        };
        (0.5 * P.unit_white_lux / e).log2().clamp(0.0, PRE_EXPOSURE_MAX_EV)
    };
    assert!((hard(1e-4, 0.5) - hard(-1e-4, 0.5)).abs() > 3.0, "the control must jump");
    let soft = |z: f64| {
        PreExposure::of(
            SkyLight { sun_sin_altitude: z, moon_sin_altitude: 0.5, moon_phase_angle_deg: 0.0 },
            P,
        )
        .ev
    };
    assert!((soft(1e-4) - soft(-1e-4)).abs() < 0.01);
}

/// E4. Lowering the Sun never lowers the exposure.
#[test]
fn e4_lowering_the_sun_never_lowers_the_pre_exposure() {
    let ev_of = |h: f64| PreExposure::of(sun_at(h), P).ev;
    let altitudes: Vec<f64> = (0..2000).map(|i| 90.0 - 180.0 * f64::from(i) / 1999.0).collect();
    assert!(altitudes.windows(2).all(|w| ev_of(w[1]) >= ev_of(w[0])), "must not decrease as the Sun falls");
    // Control: the sign of the altitude dropped (|sin h|) turns the exposure back down below -18.
    let signless = |h: f64| {
        let light = SkyLight { sun_sin_altitude: h.to_radians().sin().abs(), ..SkyLight::MOONLESS_NIGHT };
        PreExposure::of(light, P).ev
    };
    assert!(
        altitudes.windows(2).any(|w| signless(w[1]) < signless(w[0])),
        "the control must decrease somewhere"
    );
}

/// E5. The pre-exposed ladder lands in the format's good range.
#[test]
fn e5_the_ladder_lands_in_the_format() {
    // The state's brightest quantity.
    for (name, light) in [
        ("noon", SkyLight::NOON),
        ("civil twilight", sun_at(-6.0)),
        ("full Moon", SkyLight::FULL_MOON_NIGHT),
        ("moonless", SkyLight::MOONLESS_NIGHT),
    ] {
        let pre = PreExposure::of(light, P);
        let white = pre.reference_white(light, P);
        assert!((0.25..=1.1).contains(&white), "{name}: {white}");
    }
    // What the note says is lost without it.
    let moonlit_pre = PreExposure::of(SkyLight::FULL_MOON_NIGHT, P);
    let moonlit = moonlit_pre.apply([P.from_lux(FULL_MOON_LUX) as f32; 3])[0];
    let moonless_pre = PreExposure::of(SkyLight::MOONLESS_NIGHT, P);
    let moonless = moonless_pre.apply([P.from_lux(MOONLESS_NIGHT_LUX) as f32; 3])[0];
    for (name, v) in [("moonlit white", moonlit), ("moonless sky", moonless)] {
        assert!((F16_SMALLEST_NORMAL..=F16_MAX).contains(&v), "{name}: {v}");
        assert!(f64::from((f16_round(v) - v).abs() / v) < 5e-4, "{name} stores to 11 bits");
    }
    // Control: at EV 0 the moonless sky stores 0 and the moonlit white steps over 2 %.
    assert_eq!(f16_round(P.from_lux(MOONLESS_NIGHT_LUX) as f32), 0.0);
    assert!(F16_SMALLEST_SUBNORMAL / (P.from_lux(FULL_MOON_LUX) as f32) > 0.02);
}

// ---------------------------------------------------------------- X1

/// X1. The range and its named errors.
#[test]
fn x1_the_exposure_range_and_its_errors() {
    assert_eq!((*EXPOSURE_EV_RANGE.start(), *EXPOSURE_EV_RANGE.end()), (-24.0, 24.0));
    for ok in [-24.0, 0.0, 24.0, 18.6, -18.6] {
        assert_eq!(validate_ev(ok), Ok(ok));
    }
    assert_eq!(validate_ev(f32::NAN), Err(ExposureError::NotFinite));
    assert_eq!(validate_ev(f32::INFINITY), Err(ExposureError::NotFinite));
    assert_eq!(validate_ev(f32::NEG_INFINITY), Err(ExposureError::NotFinite));
    assert_eq!(
        validate_ev(1.0e30),
        Err(ExposureError::NotFinite).or(Err(ExposureError::TooHigh { ev: 1.0e30, max: 24.0 }))
    );
    assert_eq!(validate_ev(-24.01), Err(ExposureError::TooLow { ev: -24.01, min: -24.0 }));
    assert_eq!(validate_ev(24.01), Err(ExposureError::TooHigh { ev: 24.01, max: 24.0 }));
    assert!(validate_ev(24.01).unwrap_err().to_string().contains("above the most"));
    assert_eq!(scale_for_ev(0.0).to_bits(), 1.0f32.to_bits());
    for k in -24..=24 {
        assert_eq!(scale_for_ev(k as f32), 2.0f32.powi(k), "whole stops are exact");
    }
    assert!(rel(f64::from(scale_for_ev(0.5)), std::f64::consts::SQRT_2) < 1e-7);
    // Control: S21-18's first range, ±8, refuses the 18.6 stops of a night.
    assert!(validate_ev_in(&(-8.0..=8.0), 18.6).is_err());
}

// ---------------------------------------------------------------- C1, C2

/// The sun's centre radiance, linear, per channel (the look's sun colour times 5.7e4).
const SUN_CENTRE: [f32; 3] = [5.7e4, 5.244e4, 4.446e4];

fn finite(rgb: [f32; 3]) -> bool {
    rgb.iter().all(|v| v.is_finite())
}

/// C1. No `inf` and no `NaN` anywhere in the chain, EV 0 to +3, with the sun in frame.
#[test]
fn c1_the_chain_is_finite_from_ev_0_to_3_with_the_sun_in_frame() {
    let area = disc_area_px(0.536f64.to_radians() / 2.0, 35.0f64.to_radians(), 1080.0) as f32;
    println!("C1: the sun's disc at 35 degrees and 1080 lines covers {area:.1} px^2");
    assert!((150.0..250.0).contains(&area), "the disc at 35 degrees and 1080 lines is 16 px across: {area}");
    for step in 0..=6 {
        let e = step as f32 * 0.5;
        // (a) the exposure as pre-exposure, (b) as the final pass's EV.
        for (name, pre, ev_scale) in [
            ("pre-exposure", PreExposure { ev: f64::from(e) }, 1.0),
            ("final EV", PreExposure::IDENTITY, scale_for_ev(e)),
        ] {
            let disc = disc_emission(SUN_CENTRE, pre, area);
            assert!(finite(disc.framebuffer) && finite(disc.flux), "{name} {e}");
            assert!(disc.framebuffer.iter().all(|&v| v <= FRAMEBUFFER_CAP));
            let stored = store(disc.framebuffer);
            assert!(finite(stored), "{name} {e}: the f16 store");
            // A pixel of four samples: three of the sun and one of a 0.5 sky, averaged in f16.
            let mean: [f32; 3] =
                std::array::from_fn(|c| f16_round((3.0 * stored[c] + pre.apply([0.5; 3])[c]) / 4.0));
            assert!(finite(mean), "{name} {e}: the resolve");
            let lit = mean.map(|v| v * ev_scale);
            assert!(finite(lit) && finite(neutral_curve(lit)), "{name} {e}: the final pass");
            assert_eq!(final_pass(stored, ev_scale)[1], 255, "{name} {e}: the centre of the sun is white");
            // The bloom's splat: the flux times a sun_glare of 0.003, spread, in f16.
            let glare = disc.flux[1] * 0.003;
            let side = splat_footprint(glare);
            let texel = f16_round(glare / (side * side) as f32);
            assert!(texel.is_finite() && texel <= FRAMEBUFFER_CAP, "{name} {e}: the splat texel {texel}");
        }
    }
    // Controls: with no cap the sun stores infinity from +1 stop; an unspread splat does too.
    for e in [1.0f32, 1.5, 2.0, 3.0] {
        let pre = PreExposure { ev: f64::from(e) };
        assert!(!finite(store(pre.apply(SUN_CENTRE))), "no cap: +{e} stops must overflow");
    }
    // The splat: 5.2e4 x 201 px x 0.003 is 3.2e4, so at +1 it is 6.3e4 (96 % of the largest
    // finite value) and from +2 an unspread splat is infinity.
    for e in [2.0f32, 2.5, 3.0] {
        let pre = PreExposure { ev: f64::from(e) };
        assert!(
            f16_round(disc_emission(SUN_CENTRE, pre, area).flux[1] * 0.003).is_infinite(),
            "no spread: +{e} stops"
        );
    }
    assert!(finite(store(PreExposure { ev: 0.0 }.apply(SUN_CENTRE))), "at EV 0 the uncapped sun still fits");
}

/// C2. The cap loses no energy where it matters.
#[test]
fn c2_the_cap_keeps_the_flux_and_the_hue() {
    let area = 201.06f32;
    for e in [0.0f64, 1.0, 2.0, 3.0] {
        let pre = PreExposure { ev: e };
        let uncapped = pre.apply(SUN_CENTRE);
        let disc = disc_emission(SUN_CENTRE, pre, area);
        assert!(disc.framebuffer.iter().all(|&v| v <= FRAMEBUFFER_CAP));
        // Hue kept.
        for c in 1..3 {
            let (a, b) = (disc.framebuffer[c] / disc.framebuffer[0], SUN_CENTRE[c] / SUN_CENTRE[0]);
            assert!(rel(f64::from(a), f64::from(b)) < 1e-6, "channel {c} at +{e}");
        }
        // The flux is the uncapped radiance times the area.
        for c in 0..3 {
            assert!(rel(f64::from(disc.flux[c]), f64::from(uncapped[c]) * f64::from(area)) < 1e-6);
        }
        // The splat's texels sum to the flux and none overflows.
        let glare = disc.flux[1] * 0.003;
        let side = splat_footprint(glare);
        assert!(side.is_power_of_two() && side <= SPLAT_SIDE_MAX);
        assert!(glare / (side * side) as f32 <= FRAMEBUFFER_CAP);
        assert!(
            rel(f64::from(glare / (side * side) as f32) * f64::from(side * side), f64::from(glare)) < 1e-6
        );
        if side > 1 {
            assert!(
                glare / ((side / 2) * (side / 2)) as f32 > FRAMEBUFFER_CAP,
                "the footprint is the least that fits"
            );
        }
        // Control: the raster's capped flux alone loses the excess (47 % at +1 stop).
        let lost = 1.0 - f64::from(disc.framebuffer[0] * area) / f64::from(disc.flux[0]);
        if e >= 1.0 {
            println!("C2: +{e} stops: capped raster loses {:.1} %, splat side {side}", 100.0 * lost);
            assert!(lost > 0.4, "+{e} stops: {lost}");
        } else {
            assert!(lost.abs() < 1e-6);
        }
    }
    // The cap's edge cases.
    assert_eq!(cap_rgb([f32::NAN, -1.0, 5.0]), [0.0, 0.0, 5.0]);
    assert_eq!(cap_rgb([f32::INFINITY, 0.0, 0.0])[0], FRAMEBUFFER_CAP);
    assert_eq!(cap_rgb([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
    assert_eq!(splat_footprint(1.0), 1);
    assert_eq!(splat_footprint(1.0e30), SPLAT_SIDE_MAX);
}

// ---------------------------------------------------------------- G1, G2

/// The codes of a 1 024-sample ramp of `colour × level × (0.25 to 1)`, by the S21-27 route (the
/// pre-exposure of the sky state, then an `f16` store, then the final pass at EV 0).
fn ramp_codes(light: SkyLight, level: f64, colour: [f32; 3], pre_exposed: bool) -> Vec<[u8; 3]> {
    let pre = PreExposure::of(light, P);
    (0..1024)
        .map(|i| {
            let t = 0.25 + 0.75 * f64::from(i) / 1023.0;
            let radiance = colour.map(|c| (f64::from(c) * level * t) as f32);
            if pre_exposed {
                final_pass(store(pre.apply(radiance)), 1.0)
            } else {
                // The S21-18 route: the radiance is stored as it is and the final pass multiplies.
                final_pass(store(radiance), pre.scale())
            }
        })
        .collect()
}

fn distinct(codes: &[[u8; 3]], channel: usize) -> usize {
    let mut seen: Vec<u8> = codes.iter().map(|c| c[channel]).collect();
    seen.sort_unstable();
    seen.dedup();
    seen.len()
}

/// G1. The sky gradient reaches the 8-bit encode with at least 64 distinct codes.
#[test]
fn g1_a_sky_gradient_keeps_at_least_64_codes() {
    let states = [
        ("noon", SkyLight::NOON, P.from_lux(P.unit_white_lux)),
        ("moonlit", SkyLight::FULL_MOON_NIGHT, P.from_lux(FULL_MOON_LUX)),
        ("moonless", SkyLight::MOONLESS_NIGHT, P.from_lux(MOONLESS_NIGHT_LUX)),
    ];
    for (name, light, level) in states {
        for (cname, colour) in [("grey", [1.0, 1.0, 1.0]), ("sky", [0.4, 0.6, 1.0])] {
            let codes = ramp_codes(light, level, colour, true);
            let n = distinct(&codes, 1);
            println!("G1: {name} {cname}: {n} codes in green, {} in blue", distinct(&codes, 2));
            assert!(n >= 64, "{name} {cname}: {n} codes in green");
            assert!(codes.windows(2).all(|w| w[1][1] >= w[0][1]), "{name} {cname}: the codes never decrease");
        }
    }
    // Controls: the multiply-only route keeps at most 40 codes at the moonlit level and 1 at the
    // moonless (all zero).
    let moonlit = ramp_codes(SkyLight::FULL_MOON_NIGHT, P.from_lux(FULL_MOON_LUX), [1.0; 3], false);
    println!("G1 control: multiply-only moonlit {} codes", distinct(&moonlit, 1));
    assert!(distinct(&moonlit, 1) <= 40, "{}", distinct(&moonlit, 1));
    let moonless = ramp_codes(SkyLight::MOONLESS_NIGHT, P.from_lux(MOONLESS_NIGHT_LUX), [1.0; 3], false);
    assert_eq!(distinct(&moonless, 1), 1);
    assert_eq!(moonless[0][1], 0);
}

/// G2. The same sky state gives the same bytes on two runs, whatever else is in the frame.
#[test]
fn g2_the_same_sky_state_gives_the_same_bytes() {
    for light in [SkyLight::NOON, sun_at(-3.0), SkyLight::FULL_MOON_NIGHT, SkyLight::MOONLESS_NIGHT] {
        let level = P.from_lux(light.illuminance_lux(P)) as f32;
        let a = sky_bytes(light, level, false, false);
        let b = sky_bytes(light, level, false, false);
        assert_eq!(a, b);
        assert_eq!(a, sky_bytes(light, level, true, false), "a lamp in the frame must not move the sky");
        assert!(a.iter().map(|c| c[1]).max() > a.iter().map(|c| c[1]).min(), "the ramp is not flat");
    }
}

// ---------------------------------------------------------------- N1

/// N1. The night tone.
#[test]
fn n1_the_night_tone() {
    let luma_of_tint = luminance(NIGHT_TINT);
    assert!((luma_of_tint - 1.0).abs() < 1e-4, "{luma_of_tint}");
    let samples = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.8, 0.3, 0.1],
        [1e-6, 0.0, 2e-3],
        [40.0, 1.0, 0.0],
        [3.0e4, 2.0e4, 1.0e4],
    ];
    for rgb in samples {
        // Off is the identity at every luminance.
        for cd in [0.0, 0.005, 0.5, 3.0, 1.0e4] {
            assert_eq!(night_tone(NightTone::Off, rgb, cd).map(f32::to_bits), rgb.map(f32::to_bits));
        }
        // Above the ceiling the shift is the identity bit for bit.
        for cd in [3.0, 3.001, 50.0, 3.0e4] {
            assert_eq!(night_tone(NightTone::BlueShift, rgb, cd).map(f32::to_bits), rgb.map(f32::to_bits));
        }
        // Below the floor: luminance times the tint, the luminance kept.
        let dark = night_tone(NightTone::BlueShift, rgb, 0.005);
        let y = luminance(rgb);
        for c in 0..3 {
            assert!((dark[c] - y * NIGHT_TINT[c]).abs() <= 1e-6 * y.max(1e-30) + 1e-30, "{rgb:?}");
        }
        // Finite, non-negative and the luminance kept for every scene luminance.
        for i in 0..=1000 {
            let cd = SCOTOPIC_CD_M2 * (MESOPIC_CD_M2 / SCOTOPIC_CD_M2 * 4.0).powf(i as f32 / 1000.0) / 2.0;
            let out = night_tone(NightTone::BlueShift, rgb, cd);
            assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0), "{rgb:?} at {cd}");
            assert!(
                (luminance(out) - y).abs() <= 1e-5 * y.max(1e-30),
                "{rgb:?} at {cd}: {} against {y}",
                luminance(out)
            );
        }
    }
    // The weight never increases with luminance.
    let weights: Vec<f32> =
        (0..=1000).map(|i| night_weight(0.001 * 1.0e4f32.powf(i as f32 / 1000.0))).collect();
    assert!(weights.windows(2).all(|w| w[1] <= w[0]));
    assert_eq!((weights[0], *weights.last().unwrap()), (1.0, 0.0));
    // A grey becomes bluer.
    let grey = night_tone(NightTone::BlueShift, [0.5; 3], 0.01);
    assert!(grey[2] > grey[0], "{grey:?}");
    // The scene luminance is read through the pre-exposure: one scene, two exposures, one answer.
    let scene = [0.02, 0.03, 0.05];
    let (p1, p2) = (PreExposure { ev: 3.0 }, PreExposure { ev: 17.0 });
    let l1 = scene_luminance_cd_m2(p1.apply(scene), p1, P);
    let l2 = scene_luminance_cd_m2(p2.apply(scene), p2, P);
    assert!(rel(f64::from(l1), f64::from(l2)) < 1e-6, "{l1} {l2}");
    // Controls: a shift with no luminance gate changes a daylight colour by more than 1 %; one that
    // reads the exposed value as the scene's differs between the two exposures.
    let day = [0.5, 0.4, 0.3];
    let ungated = {
        let y = luminance(day);
        std::array::from_fn::<f32, 3, _>(|i| day[i] + (y * NIGHT_TINT[i] - day[i]))
    };
    assert!(rel(f64::from(ungated[2]), f64::from(day[2])) > 0.01);
    let read_stored = |p: PreExposure| luminance(p.apply(scene)) * P.unit_white_cd_m2() as f32;
    assert!(read_stored(p2) / read_stored(p1) > 100.0);
}

// ---------------------------------------------------------------- D1

/// D1. The identity is the identity, bit for bit, over every class of `f32`.
#[test]
fn d1_the_identity_changes_no_bit() {
    let classes = [0.0f32, -0.0, 1.0e-40, 1.0e-20, 6.1e-5, 0.5, 1.0, 3.0e4, 65_504.0, 1.0e20, f32::MAX];
    for v in classes {
        assert_eq!(PreExposure::IDENTITY.apply([v, v, v]).map(f32::to_bits), [v.to_bits(); 3]);
        assert_eq!((v * scale_for_ev(0.0)).to_bits(), v.to_bits());
        assert_eq!(night_tone(NightTone::default(), [v, v, v], 0.0).map(f32::to_bits), [v.to_bits(); 3]);
    }
    assert_eq!(PreExposure::IDENTITY.scale().to_bits(), 1.0f32.to_bits());
    assert_eq!(NightTone::default(), NightTone::Off);
    // The curve's own codes are not changed by the module (a spot check of the reference chain).
    assert_eq!(to_code(srgb_encode(0.5)), 188);
    assert_eq!(to_code(srgb_encode(0.0)), 0);
}

#[test]
fn s21_40_white_balance_sends_zenith_neutral_and_preserves_luma() {
    let illum = [1.06_f32, 1.01, 0.94];
    let wb = sun_zenith_white_balance(illum);
    let balanced = [illum[0] * wb[0], illum[1] * wb[1], illum[2] * wb[2]];
    let spread =
        balanced[0].max(balanced[1]).max(balanced[2]) - balanced[0].min(balanced[1]).min(balanced[2]);
    assert!(spread < 1.0e-5, "balanced illuminant must be neutral: {balanced:?}");
    assert!((luminance(balanced) - luminance(illum)).abs() < 1.0e-5);
    assert_eq!(sun_zenith_white_balance([0.0, 0.0, 0.0]), [1.0, 1.0, 1.0]);
    assert_eq!(sun_zenith_white_balance([f32::NAN, 1.0, 1.0]), [1.0, 1.0, 1.0]);
}

#[test]
fn s21_40_histogram_50_to_95_rejects_under_5_percent_emitters_and_geometric_control_fails() {
    let total = 4096usize;
    let emitter_px = 41usize; // ~1.0 % of frame (< 5 %)
    let mut bins_base = [0u32; HISTOGRAM_BINS];
    let mut bins_lamp = [0u32; HISTOGRAM_BINS];

    for i in 0..total {
        // Realistic dark sky (lower 50%) + uniform mid-tone road (upper 50%): emitter replaces 1% at
        // the top of the frame while leaving the 50%..95% metering road band invariant.
        let road = if i < total / 2 { 0.005_f32 } else { 0.045_f32 };
        bins_base[histogram_bin(road) as usize] += 1;
        let luma = if i >= total - emitter_px { 2000.0_f32 } else { road };
        bins_lamp[histogram_bin(luma) as usize] += 1;
    }

    let ev_base = reduce_luminance_histogram(&bins_base, AutoExposureControl::Percentile50To95);
    let ev_lamp = reduce_luminance_histogram(&bins_lamp, AutoExposureControl::Percentile50To95);
    let shift = (ev_lamp - ev_base).abs();
    assert!(shift < 0.01, "50%..95% window must reject <5% emitter within 0.01 EV (got {shift:.4})");

    // Paired failing control (`GeometricMeanNoRejection`): full-frame geometric mean shifts >= 0.10 EV.
    let ctrl_base = reduce_luminance_histogram(&bins_base, AutoExposureControl::GeometricMeanNoRejection);
    let ctrl_lamp = reduce_luminance_histogram(&bins_lamp, AutoExposureControl::GeometricMeanNoRejection);
    let ctrl_shift = (ctrl_lamp - ctrl_base).abs();
    assert!(ctrl_shift >= 0.10, "GeometricMeanNoRejection control shift={ctrl_shift:.4} must >= 0.10 EV");

    // Adaptive smoothing step is deterministic, monotonic toward target, and clamped.
    let step1 = adaptive_ev_step(0.0, 2.0, AUTO_EXPOSURE_VIRTUAL_DT_S, AUTO_EXPOSURE_TAU_S);
    assert!(step1 > 0.0 && step1 < 2.0);
    assert_eq!(
        step1.to_bits(),
        adaptive_ev_step(0.0, 2.0, AUTO_EXPOSURE_VIRTUAL_DT_S, AUTO_EXPOSURE_TAU_S).to_bits()
    );
}

#[test]
fn s21_40_fixed_spatial_dither_64_codes_deterministic_and_temporal_fails() {
    let mut grad_f0 = Vec::with_capacity(1024);
    let mut grad_f1 = Vec::with_capacity(1024);
    let mut grad_temp0 = Vec::with_capacity(1024);
    let mut grad_temp1 = Vec::with_capacity(1024);
    let mut undithered = Vec::with_capacity(1024);
    for i in 0..1024u32 {
        let lin = 0.06 + 0.50 * (i as f32 / 1023.0);
        let px = i % 64;
        let py = i / 64;
        let rgb = chain::neutral_curve([lin; 3]);
        grad_f0.push(chain::to_code_dithered(rgb, px, py, 0, DitherControl::FixedSpatial));
        grad_f1.push(chain::to_code_dithered(rgb, px, py, 1, DitherControl::FixedSpatial));
        grad_temp0.push(chain::to_code_dithered(rgb, px, py, 0, DitherControl::Temporal));
        grad_temp1.push(chain::to_code_dithered(rgb, px, py, 1, DitherControl::Temporal));
        undithered.push(rgb.map(|c| chain::to_code(chain::srgb_encode(c))));
    }

    assert_eq!(grad_f0, grad_f1, "fixed spatial dither must produce bit-identical repeated frames");
    let codes = distinct(&grad_f0, 1);
    assert!(codes >= 64, "dithered sky gradient must keep >= 64 distinct codes (got {codes})");

    let worst_diff = grad_f0.iter().zip(&undithered).map(|(a, b)| a[1].abs_diff(b[1])).max().unwrap();
    assert!(worst_diff <= 1, "±0.5 LSB dither stays within 1 code of undithered curve (got {worst_diff})");

    // Grey pixels remain neutral because scalar offset is shared across RGB.
    assert!(grad_f0.iter().all(|c| c[0] == c[1] && c[1] == c[2]));
    // Black & white endpoints stay exact.
    assert_eq!(chain::to_code_dithered([0.0; 3], 5, 7, 0, DitherControl::FixedSpatial), [0; 3]);
    assert_eq!(chain::to_code_dithered([1.0; 3], 5, 7, 0, DitherControl::FixedSpatial), [255; 3]);

    // Paired failing control: temporal dither changes bytes between frame 0 and frame 1.
    assert_ne!(grad_temp0, grad_temp1, "temporal dither control must change bytes across frames");
}
